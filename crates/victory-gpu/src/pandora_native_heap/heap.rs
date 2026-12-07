//! [`NativeHeap`]: the identity-slot view heap, the sampler heap, the side tables, the typed
//! nulls, the snapshot arena and the retire lists.

use super::arena::Arena;
use super::directory::{Allocation, Directory, Generation, PublishedAllocation, PublishedTables, TablePool, ViewSlot};
use victory_shader::emit::{NATIVE_INDEX_BASE, NATIVE_INDEX_WORDS};
use super::meta::{BufferKind, BufferWindow, MetaRecord, WindowError, host_window, stride_word};
use super::retire::RetireLists;
use super::*;
use crate::pandora_native_rec::{Subs, TrackedResource};
use std::collections::{BTreeMap, BTreeSet};
use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::sync::{Arc, Mutex, MutexGuard, RwLock, Weak};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;
use victory_shader::emit::{NATIVE_NULL_BANK, NATIVE_NULL_KINDS, NATIVE_NULL_TYPES, null_view_slot};

/// The D3D12 view a slot holds.
#[derive(Clone, Copy)]
pub enum ViewDesc {
    Srv(D3D12_SHADER_RESOURCE_VIEW_DESC),
    Uav(D3D12_UNORDERED_ACCESS_VIEW_DESC),
    ByteOffsetBuffer { format: DXGI_FORMAT, offset: u64, bytes: u64, unordered: bool },
    DefaultSrv(NullKind),
    DefaultUav(NullKind),
    /// `BufferLocation` is the host GPU address (inside the backing).
    Cbv(D3D12_CONSTANT_BUFFER_VIEW_DESC),
    Null(NullKind),
}

impl ViewDesc {
    /// The typed null a release of this view leaves in its slot.
    pub fn null_kind(&self) -> NullKind {
        match self {
            ViewDesc::Srv(d) => match d.ViewDimension {
                D3D12_SRV_DIMENSION_BUFFER => NullKind::SrvBuffer,
                D3D12_SRV_DIMENSION_TEXTURE2DARRAY | D3D12_SRV_DIMENSION_TEXTURE1DARRAY => NullKind::SrvTexture2DArray,
                D3D12_SRV_DIMENSION_TEXTURE3D => NullKind::SrvTexture3D,
                D3D12_SRV_DIMENSION_TEXTURECUBE | D3D12_SRV_DIMENSION_TEXTURECUBEARRAY => NullKind::SrvTextureCube,
                _ => NullKind::SrvTexture2D,
            },
            ViewDesc::Uav(d) => match d.ViewDimension {
                D3D12_UAV_DIMENSION_BUFFER => NullKind::UavBuffer,
                D3D12_UAV_DIMENSION_TEXTURE2DARRAY | D3D12_UAV_DIMENSION_TEXTURE1DARRAY => NullKind::UavTexture2DArray,
                D3D12_UAV_DIMENSION_TEXTURE3D => NullKind::UavTexture3D,
                _ => NullKind::UavTexture2D,
            },
            ViewDesc::ByteOffsetBuffer { unordered, .. } => if *unordered { NullKind::UavBuffer } else { NullKind::SrvBuffer },
            ViewDesc::Cbv(_) => NullKind::Cbv,
            ViewDesc::Null(k) | ViewDesc::DefaultSrv(k) | ViewDesc::DefaultUav(k) => *k,
        }
    }
}

/// How a bound slot is accessed (the state R1 tracks for it).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum AccessKind {
    Srv,
    Uav,
    Cbv,
}

/// A resource range one slot reaches.
#[derive(Clone)]
pub struct SlotAccess {
    pub resource: Arc<TrackedResource>,
    pub subs: Subs,
    pub kind: AccessKind,
}

/// What a device method writes into an identity slot: the view, the backing it keeps alive and
/// the side-table words that go with it.
#[derive(Clone)]
pub struct SlotView {
    pub desc: ViewDesc,
    pub backing: Option<Arc<TrackedResource>>,
    /// Subresources the view reaches (barrier tracking).
    pub subs: Subs,
    pub meta: MetaRecord,
    /// `t255`/`t252` word.
    pub stride_word: u32,
    /// `t250` title address.
    pub address: u64,
    /// The engine COPY ticket selected when this view was published.
    pub(super) copy_ticket: u64,
}

impl SlotView {
    pub fn null(kind: NullKind) -> Self {
        Self { desc: ViewDesc::Null(kind), backing: None, subs: Subs::All, meta: MetaRecord::NONE, stride_word: 0, address: 0, copy_ticket: 0 }
    }

    pub(super) fn gpu_meta(&self) -> MetaRecord {
        if self.backing.is_some() {
            self.meta
        } else {
            MetaRecord { stride_high: self.meta.stride_high | victory_shader::emit::NATIVE_UNBOUND, ..self.meta }
        }
    }

    fn cleared(&self) -> Self {
        let desc = match self.desc {
            ViewDesc::Srv(mut d) => {
                if d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER {
                    // SAFETY: the buffer dimension selects this union member.
                    let mut buffer = unsafe { d.Anonymous.Buffer };
                    buffer.FirstElement = 0;
                    buffer.NumElements = 1;
                    d.Anonymous.Buffer = buffer;
                } else if d.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE {
                    d.Anonymous.RaytracingAccelerationStructure = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: 0 };
                }
                ViewDesc::Srv(d)
            }
            ViewDesc::Uav(mut d) => {
                if d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER {
                    // SAFETY: the buffer dimension selects this union member.
                    let mut buffer = unsafe { d.Anonymous.Buffer };
                    buffer.FirstElement = 0;
                    buffer.NumElements = 1;
                    buffer.CounterOffsetInBytes = 0;
                    d.Anonymous.Buffer = buffer;
                }
                ViewDesc::Uav(d)
            }
            _ => ViewDesc::Null(self.desc.null_kind()),
        };
        Self { desc, ..Self::null(self.desc.null_kind()) }
    }

    /// A texture SRV (`desc` as D3D12 takes it) of `subs` of `backing`.
    pub fn texture_srv(backing: &Arc<TrackedResource>, desc: D3D12_SHADER_RESOURCE_VIEW_DESC, subs: Subs) -> Self {
        Self { desc: ViewDesc::Srv(desc), backing: Some(backing.clone()), subs, meta: MetaRecord::NONE, stride_word: 0, address: 0, copy_ticket: 0 }
    }

    /// An acceleration structure SRV addresses the AS by GPU VA. Its
    /// backing still owns the AS and its dependencies through the snapshot.
    pub(crate) fn acceleration_structure(backing: &Arc<TrackedResource>, address: u64) -> Self {
        Self {
            desc: ViewDesc::Srv(D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: address },
                },
            }),
            backing: Some(backing.clone()),
            ..Self::null(NullKind::SrvBuffer)
        }
    }

    pub fn texture_uav(backing: &Arc<TrackedResource>, desc: D3D12_UNORDERED_ACCESS_VIEW_DESC, subs: Subs) -> Self {
        Self { desc: ViewDesc::Uav(desc), backing: Some(backing.clone()), subs, meta: MetaRecord::NONE, stride_word: 0, address: 0, copy_ticket: 0 }
    }

    /// A title buffer view on `backing` (a buffer): the host view from [`host_window`] with its
    /// meta record and stride word. `uav` makes a UAV (ignored for constant views).
    pub fn buffer(backing: &Arc<TrackedResource>, window: &BufferWindow, uav: bool) -> Result<Self, WindowError> {
        let (host, meta) = host_window(window)?;
        let raw = |first: u64, count: u32| (DXGI_FORMAT_R32_TYPELESS, first, count);
        let (desc, word) = match window.kind {
            BufferKind::Constant => (
                ViewDesc::Cbv(D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: backing.gpu_va + host.start, SizeInBytes: host.count }),
                stride_word(meta.stride(), false, false),
            ),
            kind => {
                let (format, first, count, flags_raw, word) = match kind {
                    BufferKind::Typed { format, integer, signed, .. } => {
                        (format, host.first, host.count, false, stride_word(meta.stride(), integer, signed))
                    }
                    _ => {
                        let (f, first, count) = raw(host.first, host.count);
                        (f, first, count, true, stride_word(meta.stride(), false, false))
                    }
                };
                let desc = if host.start != first * u64::from(host.unit) {
                    ViewDesc::ByteOffsetBuffer {
                        format, offset: host.start, bytes: u64::from(count) * u64::from(host.unit), unordered: uav,
                    }
                } else if uav {
                    ViewDesc::Uav(D3D12_UNORDERED_ACCESS_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
                        Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_UAV {
                                FirstElement: first,
                                NumElements: count,
                                StructureByteStride: 0,
                                CounterOffsetInBytes: 0,
                                Flags: if flags_raw { D3D12_BUFFER_UAV_FLAG_RAW } else { D3D12_BUFFER_UAV_FLAG_NONE },
                            },
                        },
                    })
                } else {
                    ViewDesc::Srv(D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: format,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV {
                                FirstElement: first,
                                NumElements: count,
                                StructureByteStride: 0,
                                Flags: if flags_raw { D3D12_BUFFER_SRV_FLAG_RAW } else { D3D12_BUFFER_SRV_FLAG_NONE },
                            },
                        },
                    })
                };
                (desc, word)
            }
        };
        Ok(Self { desc, backing: Some(backing.clone()), subs: Subs::All, meta, stride_word: word, address: window.address, copy_ticket: 0 })
    }

    /// Record the COPY dependency instead of waiting to expose the view.
    /// The submit owner must issue a GPU queue wait covering this ticket.
    pub fn after_copy(mut self, ticket: u64) -> Self {
        self.copy_ticket = ticket;
        self
    }

    pub fn access(&self) -> Option<AccessKind> {
        self.backing.as_ref()?;
        match self.desc {
            ViewDesc::Srv(_) | ViewDesc::DefaultSrv(_) => Some(AccessKind::Srv),
            ViewDesc::Uav(_) | ViewDesc::DefaultUav(_) => Some(AccessKind::Uav),
            ViewDesc::ByteOffsetBuffer { unordered, .. } => Some(if unordered { AccessKind::Uav } else { AccessKind::Srv }),
            ViewDesc::Cbv(_) => Some(AccessKind::Cbv),
            ViewDesc::Null(_) => None,
        }
    }
}

/// Where a snapshot table entry comes from.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Source {
    /// An identity slot (the descriptor and side-table words it holds now).
    Slot(u32),
    Null(NullKind),
}

/// The result of [`NativeHeap::write_slot`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Published {
    /// Written into the slot now.
    Now,
    /// Available for table snapshots. The identity slot still belongs to old readers.
    Deferred,
    /// Waiting for its backing's upload fence ([`NativeHeap::uploads_completed`]).
    Parked,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct HeapStats {
    pub frame: u64,
    /// Identity slot writes published (immediately or after their upload).
    pub writes: u64,
    /// Writes that waited for an upload fence, and how many of those were published.
    pub parked: u64,
    pub published_parked: u64,
    /// Parked writes replaced by a newer write to the same slot before their upload finished.
    pub superseded: u64,
    pub copies: u64,
    pub clears: u64,
    pub sampler_writes: u64,
    /// Snapshot tables made, slots in them, and requests the arena could not hold.
    pub tables: u64,
    pub table_slots: u64,
    pub exhausted: u64,
    /// Table sources outside the identity window (read as the default null).
    pub outside_window: u64,
    pub retired_backings: u64,
    pub retired_chunks: u64,
    pub late_frames: u64,
    pub versions: usize,
    pub version_reuses: u64,
    pub version_limit_hits: u64,
    pub directory_exhausted: u64,
    pub sampler_versions: usize,
    pub visible_bytes: u64,
    #[cfg(feature = "diagnostics")]
    pub(super) identity_entry_bytes: usize,
    pub chunks: u32,
    pub free_chunks: u32,
    /// Side tables live in `GPU_UPLOAD` memory (else an upload heap).
    pub card_memory: bool,
}

enum Retired {
    Backing(#[allow(dead_code)] Arc<TrackedResource>),
    Chunk(u32),
}

struct Slot {
    view: SlotView,
    capture: super::publication::CapturedSlot,
    generation: u32,
}

struct Version {
    visible: Arc<Visible>,
    identity: Weak<IdentityRead>,
    tables: Weak<IdentityRead>,
    sampler_read: Weak<()>,
    /// The first displaced owner is the one this heap can still read.
    dirty: BTreeMap<u32, Option<Arc<TrackedResource>>>,
    sampler_dirty: BTreeSet<u32>,
    retire: RetireLists<Retired>,
    arena: Arena,
}

impl Version {
    fn new(visible: Arc<Visible>) -> Self {
        Self {
            visible,
            identity: Weak::new(),
            tables: Weak::new(),
            sampler_read: Weak::new(),
            dirty: BTreeMap::new(),
            sampler_dirty: BTreeSet::new(),
            retire: RetireLists::default(),
            arena: Arena::new(IDENTITY_SLOTS, NATIVE_NULL_BANK, CHUNK_SLOTS),
        }
    }

    fn idle(&self) -> bool {
        self.identity.strong_count() == 0
    }

    fn samplers_idle(&self) -> bool {
        self.idle() && self.tables.strong_count() == 0 && self.sampler_read.strong_count() == 0
    }

    fn can_bind(&self, identity: bool) -> bool {
        (!identity || self.dirty.is_empty() || self.idle())
            && (self.sampler_dirty.is_empty() || self.samplers_idle())
    }
}

struct State {
    slots: Vec<Slot>,
    raw_windows: Vec<SlotView>,
    /// slot -> (upload fence value, view)
    parked: BTreeMap<u32, (u64, SlotView)>,
    upload_done: u64,
    copy_ticket: u64,
    directory_ticket: u64,
    versions: Vec<Version>,
    directory: Option<Directory>,
    active: usize,
    frame: u64,
    stats: HeapStats,
}

/// CPU-written GPU memory holding one side table.
pub(super) struct Mapped {
    resource: ID3D12Resource,
    ptr: *mut u8,
    bytes: usize,
}

// SAFETY: the mapping lives with `resource`. Writers hold the state lock or
// an exclusive lease for the descriptor range they are filling.
unsafe impl Send for Mapped {}
// SAFETY: as above.
unsafe impl Sync for Mapped {}

impl Mapped {
    pub(super) fn new(device: &ID3D12Device, bytes: usize, card: bool) -> windows::core::Result<Self> {
        let (heap, state) = if card {
            (D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_RESOURCE_STATE_COMMON)
        } else {
            (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes as u64,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        let mut ptr = std::ptr::null_mut();
        // SAFETY: plain committed buffer creation and a whole-buffer mapping kept for its life.
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                state,
                None,
                &mut resource,
            )?;
            let resource = resource.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
            resource.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut ptr))?;
            #[cfg(feature = "diagnostics")]
            {
                use crate::procmem::pandora_owners::{self as owners, GpuOwner};
                let owner = if card { GpuOwner::NativeTableBar } else { GpuOwner::NativeTableUpload };
                owners::buffer(&resource, owner, bytes as u64);
            }
            let m = Self { resource, ptr: ptr.cast(), bytes };
            std::ptr::write_bytes(m.ptr, 0, bytes);
            Ok(m)
        }
    }

    pub(super) fn va(&self) -> u64 {
        // SAFETY: a plain query on a live buffer.
        unsafe { self.resource.GetGPUVirtualAddress() }
    }

    pub(super) fn write<T: Copy>(&self, at: usize, value: T) {
        assert!(at + size_of::<T>() <= self.bytes);
        // SAFETY: inside the checked mapping and in the caller's write range.
        unsafe { self.ptr.add(at).cast::<T>().write_unaligned(value) }
    }

    pub(super) fn write_u32_slice(&self, at: usize, values: &[u32]) {
        let byte_len = values.len() * size_of::<u32>();
        assert!(at + byte_len <= self.bytes);
        // SAFETY: inside the checked mapping and in the caller's exclusive write range.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr().cast::<u8>(), self.ptr.add(at), byte_len) }
    }

    fn read<T: Copy>(&self, at: usize) -> T {
        assert!(at + size_of::<T>() <= self.bytes);
        // SAFETY: inside the mapping (checked).
        unsafe { self.ptr.add(at).cast::<T>().read_unaligned() }
    }
}

struct Side {
    meta: Mapped,
    strides: Mapped,
    addresses: Mapped,
    card: bool,
}

/// All GPU-visible members of a single version. A recording takes one
/// reference and uses it for the heap pair, table handles and side SRVs.
struct Visible {
    views: ID3D12DescriptorHeap,
    samplers: ID3D12DescriptorHeap,
    view_cpu: usize,
    view_gpu: u64,
    sampler_cpu: usize,
    view_step: usize,
    side: Arc<Side>,
}

impl Visible {
    fn new(device: &ID3D12Device, view_step: usize, paged: bool) -> windows::core::Result<Self> {
        let views = descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, VIEW_SLOTS, true)?;
        let samplers = descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, SAMPLER_SLOTS, true)?;
        let side = Arc::new(Side::new(device, paged)?);
        // SAFETY: handles queried from both live heaps.
        Ok(unsafe {
            Self {
                view_cpu: views.GetCPUDescriptorHandleForHeapStart().ptr,
                view_gpu: views.GetGPUDescriptorHandleForHeapStart().ptr,
                sampler_cpu: samplers.GetCPUDescriptorHandleForHeapStart().ptr,
                views, samplers, view_step, side,
            }
        })
    }

    fn with_new_samplers(&self, device: &ID3D12Device) -> windows::core::Result<Self> {
        let samplers = descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, SAMPLER_SLOTS, true)?;
        // SAFETY: the CPU handle belongs to the new sampler heap.
        let sampler_cpu = unsafe { samplers.GetCPUDescriptorHandleForHeapStart().ptr };
        Ok(Self {
            views: self.views.clone(), view_cpu: self.view_cpu, view_gpu: self.view_gpu,
            view_step: self.view_step, side: self.side.clone(), samplers, sampler_cpu,
        })
    }

    fn view(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        cpu(self.view_cpu + self.view_step * slot as usize)
    }

    fn gpu_handle(&self, slot: u32) -> u64 {
        self.view_gpu + (self.view_step * slot as usize) as u64
    }

    fn sides(&self, table: SideTable) -> u64 {
        match table {
            SideTable::Meta => self.side.meta.va(),
            SideTable::Strides | SideTable::TableStrides => self.side.strides.va(),
            SideTable::Addresses => self.side.addresses.va(),
        }
    }

    fn heaps(&self) -> [ID3D12DescriptorHeap; 2] {
        [self.views.clone(), self.samplers.clone()]
    }
}

impl Side {
    fn new(device: &ID3D12Device, paged: bool) -> windows::core::Result<Self> {
        let card = crate::adapter::gpu_upload_heap_supported(device);
        let meta_bytes = if paged { NATIVE_INDEX_BASE + NATIVE_INDEX_WORDS * 4 } else { VIEW_SLOTS * META_BYTES };
        let meta = Mapped::new(device, meta_bytes as usize, card)?;
        let strides = Mapped::new(device, STRIDE_WORDS as usize * 4, card)?;
        let addresses = Mapped::new(device, (VIEW_SLOTS as usize + 2) * 8, card)?;
        // Every slot starts as "no buffer"; t250's first entry is the slot count, the entry
        // past the last slot stays zero (the translator's fallback).
        for s in 0..VIEW_SLOTS {
            meta.write((s * META_BYTES) as usize, MetaRecord::UNBOUND);
        }
        if paged {
            meta.write(NATIVE_INDEX_BASE as usize, NULL_SLOT);
        }
        addresses.write(0, u64::from(VIEW_SLOTS));
        Ok(Self { meta, strides, addresses, card })
    }

    fn put(&self, slot: u32, meta: MetaRecord, stride: u32, address: u64) {
        self.meta.write((slot * META_BYTES) as usize, meta);
        self.strides.write(slot as usize * 4, stride);
        self.addresses.write((slot as usize + 1) * 8, address);
    }
}

/// The identity-slot native view heap (see the module documentation). Shared by every recorder
/// and the device-method hooks (`Arc`, internally locked).
pub struct NativeHeap {
    device: ID3D12Device,
    /// CPU-only copies: the identity window then one descriptor per [`NullKind`] (copy sources
    /// must not be shader-visible). Held for the CPU handles below.
    #[allow(dead_code)]
    mirror: ID3D12DescriptorHeap,
    #[allow(dead_code)]
    sampler_mirror: ID3D12DescriptorHeap,
    view_step: usize,
    sampler_step: usize,
    mirror_cpu: usize,
    sampler_mirror_cpu: usize,
    templates: NullTemplates,
    version_limit: usize,
    view_epoch: AtomicU64,
    sampler_epoch: AtomicU64,
    directory_dirty: AtomicBool,
    ready_directory: RwLock<Option<ReadyDirectory>>,
    table_pool: Option<TablePool>,
    published_heap: Option<PublishedHeap>,
    snapshot_frame: AtomicU64,
    snapshot_tables: AtomicU64,
    snapshot_slots: AtomicU64,
    snapshot_exhausted: AtomicU64,
    state: Mutex<State>,
}

struct ReadyDirectory {
    root: Arc<Generation>,
    ticket: u64,
    epoch: u64,
}

const CPU_TEMPLATE_SLOTS: u32 = 131_072;

struct CpuTemplates {
    heap: ID3D12DescriptorHeap,
    start: usize,
    step: usize,
    slots: TablePool,
}

impl CpuTemplates {
    fn new(device: &ID3D12Device, step: usize) -> windows::core::Result<Self> {
        let heap = descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, CPU_TEMPLATE_SLOTS, false)?;
        crate::host::name(&heap, || "victory native CPU view templates".into());
        // SAFETY: plain query on the live CPU-only descriptor heap.
        let start = unsafe { heap.GetCPUDescriptorHandleForHeapStart().ptr };
        Ok(Self { heap, start, step, slots: TablePool::new(0..CPU_TEMPLATE_SLOTS) })
    }

    fn handle(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        cpu(self.start + slot as usize * self.step)
    }
}

/// One immutable CPU-only D3D12 descriptor prepared once per buffer-window
/// generation, copied via `CopyDescriptorsSimple` into shader-visible slots.
pub(super) struct CpuTemplate {
    _allocation: ViewSlot,
    _heap: ID3D12DescriptorHeap,
    handle: D3D12_CPU_DESCRIPTOR_HANDLE,
}

type RootMap = std::collections::HashMap<
    RawRootKey, Weak<PersistentView>, std::hash::BuildHasherDefault<crate::host::AddressHash>,
>;

struct PublishedHeap {
    views: Arc<Visible>,
    slots: TablePool,
    indices: PublishedTables,
    roots: [RwLock<RootMap>; ROOT_SHARDS],
    templates: Option<CpuTemplates>,
}

const ROOT_SHARDS: usize = 64;
const RAW_ROOT_CACHE_LEN: usize = 64;

struct RawRootCacheEntry {
    heap: usize,
    key: RawRootKey,
    view: Weak<PersistentView>,
}

thread_local! {
    static RAW_ROOT_CACHE: std::cell::RefCell<Vec<Option<RawRootCacheEntry>>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

fn descriptor_heap(device: &ID3D12Device, kind: D3D12_DESCRIPTOR_HEAP_TYPE, n: u32, visible: bool) -> windows::core::Result<ID3D12DescriptorHeap> {
    let flags = if visible { D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE } else { D3D12_DESCRIPTOR_HEAP_FLAG_NONE };
    // SAFETY: plain heap creation.
    unsafe { device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: kind, NumDescriptors: n, Flags: flags, NodeMask: 0 }) }
}

fn cpu(at: usize) -> D3D12_CPU_DESCRIPTOR_HANDLE {
    D3D12_CPU_DESCRIPTOR_HANDLE { ptr: at }
}

// CPU-only pages are filled sequentially by their publishing thread. A
// captured view pins its page so a concurrent table install can read it.
impl NativeHeap {
    /// Creates the heaps (every view slot a typed null of `templates.fill`, every sampler slot a
    /// point sampler) and the side tables. Needs resource binding tier 3 and shader model 6.6
    /// for the translated shaders' direct heap indexing.
    pub fn new(device: &ID3D12Device, templates: NullTemplates) -> windows::core::Result<Arc<Self>> {
        Self::with_version_limit(device, templates, usize::MAX)
    }

    pub(crate) fn with_version_limit(device: &ID3D12Device, templates: NullTemplates, version_limit: usize) -> windows::core::Result<Arc<Self>> {
        Self::create(device, templates, version_limit, false)
    }

    pub(crate) fn with_directory(device: &ID3D12Device, templates: NullTemplates, sampler_versions: usize) -> windows::core::Result<Arc<Self>> {
        Self::create(device, templates, sampler_versions, true)
    }

    fn create(device: &ID3D12Device, templates: NullTemplates, version_limit: usize, paged: bool) -> windows::core::Result<Arc<Self>> {
        let mirror = descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, IDENTITY_SLOTS + NullKind::ALL.len() as u32, false)?;
        let sampler_mirror = descriptor_heap(device, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, SAMPLER_IDENTITY + 1, false)?;
        // SAFETY: plain query on the live device.
        let view_step = unsafe { device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) } as usize;
        let visible = Arc::new(Visible::new(device, view_step, paged)?);
        let directory = if paged { Some(Directory::new(device, visible.side.card, &visible.side.meta)?) } else { None };
        let table_pool = directory.as_ref().map(Directory::table_pool);
        // SAFETY: plain queries on live heaps.
        let heap = unsafe {
            NativeHeap {
                device: device.clone(),
                view_step,
                sampler_step: device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize,
                mirror_cpu: mirror.GetCPUDescriptorHandleForHeapStart().ptr,
                sampler_mirror_cpu: sampler_mirror.GetCPUDescriptorHandleForHeapStart().ptr,
                mirror,
                sampler_mirror,
                templates,
                version_limit,
                view_epoch: AtomicU64::new(0),
                sampler_epoch: AtomicU64::new(0),
                directory_dirty: AtomicBool::new(false),
                ready_directory: RwLock::new(directory.as_ref().and_then(Directory::current)
                    .map(|root| ReadyDirectory { root, ticket: 0, epoch: 0 })),
                published_heap: table_pool.as_ref().map(|pool| PublishedHeap {
                    views: visible.clone(), slots: pool.clone(),
                    indices: PublishedTables::new(TablePool::new(1..NATIVE_INDEX_WORDS)),
                    roots: std::array::from_fn(|_| RwLock::default()),
                    templates: CpuTemplates::new(device, view_step).ok(),
                }),
                table_pool,
                snapshot_frame: AtomicU64::new(0),
                snapshot_tables: AtomicU64::new(0),
                snapshot_slots: AtomicU64::new(0),
                snapshot_exhausted: AtomicU64::new(0),
                state: Mutex::new(State {
                    slots: (0..IDENTITY_SLOTS).map(|_| Slot { view: SlotView::null(templates.fill), capture: None, generation: 0 }).collect(),
                    raw_windows: Vec::new(),
                    parked: BTreeMap::new(),
                    upload_done: 0,
                    copy_ticket: 0,
                    directory_ticket: 0,
                    versions: vec![Version::new(visible)],
                    directory,
                    active: 0,
                    frame: 0,
                    stats: HeapStats::default(),
                }),
            }
        };
        heap.init();
        Ok(Arc::new(heap))
    }

    fn init(&self) {
        let st = self.lock();
        let visible = &st.versions[0].visible;
        let views = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
        // SAFETY: descriptor writes inside our own heaps; copies between non-overlapping ranges.
        unsafe {
            for kind in NullKind::ALL {
                self.create_null(kind, self.template(kind));
            }
            // The identity mirror: the fill null, doubled.
            self.device.CopyDescriptorsSimple(1, self.mirror(0), self.template(self.templates.fill), views);
            let mut n = 1;
            while n < IDENTITY_SLOTS {
                let k = n.min(IDENTITY_SLOTS - n);
                self.device.CopyDescriptorsSimple(k, self.mirror(n), self.mirror(0), views);
                n += k;
            }
            // The whole shader-visible heap from it.
            let mut at = 0;
            while at < VIEW_SLOTS {
                let k = IDENTITY_SLOTS.min(VIEW_SLOTS - at);
                self.device.CopyDescriptorsSimple(k, visible.view(at), self.mirror(0), views);
                at += k;
            }
            self.device.CopyDescriptorsSimple(1, visible.view(RAW_WINDOW_BASE), self.template(NullKind::UavBuffer), views);
            self.init_null_bank(visible);
            // Samplers: a point sampler everywhere.
            let sampler = D3D12_SAMPLER_DESC {
                Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MaxAnisotropy: 1,
                ComparisonFunc: D3D12_COMPARISON_FUNC_NEVER,
                MaxLOD: f32::MAX,
                ..Default::default()
            };
            let st = D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER;
            let template = cpu(self.sampler_mirror_cpu + self.sampler_step * SAMPLER_IDENTITY as usize);
            self.device.CreateSampler(&sampler, template);
            for s in 0..SAMPLER_IDENTITY {
                self.device.CopyDescriptorsSimple(1, cpu(self.sampler_mirror_cpu + self.sampler_step * s as usize), template, st);
            }
            for s in 0..SAMPLER_SLOTS {
                self.device.CopyDescriptorsSimple(1, cpu(visible.sampler_cpu + self.sampler_step * s as usize), template, st);
            }
        }
    }

    /// Creates the typed null `kind` at `at`.
    unsafe fn create_null(&self, kind: NullKind, at: D3D12_CPU_DESCRIPTOR_HANDLE) {
        let none = None::<&ID3D12Resource>;
        let tex = DXGI_FORMAT_R8G8B8A8_UNORM;
        let srv = |dim, anon| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: if dim == D3D12_SRV_DIMENSION_BUFFER { DXGI_FORMAT_R32_TYPELESS } else { tex },
            ViewDimension: dim,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: anon,
        };
        let uav = |dim, anon| D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: if dim == D3D12_UAV_DIMENSION_BUFFER { DXGI_FORMAT_R32_TYPELESS } else { tex },
            ViewDimension: dim,
            Anonymous: anon,
        };
        // SAFETY (all arms): null views at a CPU handle of our heap.
        unsafe {
            match kind {
                NullKind::SrvBuffer => {
                    let d = srv(
                        D3D12_SRV_DIMENSION_BUFFER,
                        D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Buffer: D3D12_BUFFER_SRV { NumElements: 1, Flags: D3D12_BUFFER_SRV_FLAG_RAW, ..Default::default() } },
                    );
                    self.device.CreateShaderResourceView(none, Some(&d), at)
                }
                NullKind::SrvTexture2D => {
                    let d = srv(D3D12_SRV_DIMENSION_TEXTURE2D, D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() } });
                    self.device.CreateShaderResourceView(none, Some(&d), at)
                }
                NullKind::SrvTexture2DArray => {
                    let d = srv(
                        D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                        D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() } },
                    );
                    self.device.CreateShaderResourceView(none, Some(&d), at)
                }
                NullKind::SrvTexture3D => {
                    let d = srv(D3D12_SRV_DIMENSION_TEXTURE3D, D3D12_SHADER_RESOURCE_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() } });
                    self.device.CreateShaderResourceView(none, Some(&d), at)
                }
                NullKind::SrvTextureCube => {
                    let d = srv(D3D12_SRV_DIMENSION_TEXTURECUBE, D3D12_SHADER_RESOURCE_VIEW_DESC_0 { TextureCube: D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() } });
                    self.device.CreateShaderResourceView(none, Some(&d), at)
                }
                NullKind::UavBuffer => {
                    let d = uav(
                        D3D12_UAV_DIMENSION_BUFFER,
                        D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { NumElements: 1, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() } },
                    );
                    self.device.CreateUnorderedAccessView(none, none, Some(&d), at)
                }
                NullKind::UavTexture2D => {
                    let d = uav(D3D12_UAV_DIMENSION_TEXTURE2D, D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2D: D3D12_TEX2D_UAV::default() });
                    self.device.CreateUnorderedAccessView(none, none, Some(&d), at)
                }
                NullKind::UavTexture2DArray => {
                    let d = uav(
                        D3D12_UAV_DIMENSION_TEXTURE2DARRAY,
                        D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture2DArray: D3D12_TEX2D_ARRAY_UAV { ArraySize: 1, ..Default::default() } },
                    );
                    self.device.CreateUnorderedAccessView(none, none, Some(&d), at)
                }
                NullKind::UavTexture3D => {
                    let d = uav(D3D12_UAV_DIMENSION_TEXTURE3D, D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Texture3D: D3D12_TEX3D_UAV { WSize: 1, ..Default::default() } });
                    self.device.CreateUnorderedAccessView(none, none, Some(&d), at)
                }
                NullKind::Cbv => self.device.CreateConstantBufferView(Some(&D3D12_CONSTANT_BUFFER_VIEW_DESC { BufferLocation: 0, SizeInBytes: 256 }), at),
            }
        }
    }

    fn init_null_bank(&self, visible: &Visible) {
        for kind in 1..NATIVE_NULL_KINDS {
            for scalar in 0..NATIVE_NULL_TYPES {
                let format = match scalar {
                    1 => DXGI_FORMAT_R32G32B32A32_UINT,
                    2 => DXGI_FORMAT_R32G32B32A32_SINT,
                    _ => DXGI_FORMAT_R32G32B32A32_FLOAT,
                };
                let at = |uav| visible.view(null_view_slot(kind, scalar, uav));
                let none = None::<&ID3D12Resource>;
                if matches!(kind, 11 | 12) {
                    // SAFETY: the destinations are fresh slots of the same device.
                    unsafe {
                        for (uav, template) in [(false, NullKind::SrvBuffer), (true, NullKind::UavBuffer)] {
                            self.device.CopyDescriptorsSimple(1, at(uav), self.template(template), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                        }
                    }
                    continue;
                }
                let mut srv = D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: format, Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING, ..Default::default()
                };
                srv.ViewDimension = match kind {
                    1 => { srv.Anonymous.Texture1D = D3D12_TEX1D_SRV { MipLevels: 1, ..Default::default() }; D3D12_SRV_DIMENSION_TEXTURE1D }
                    2 => { srv.Anonymous.Texture2D = D3D12_TEX2D_SRV { MipLevels: 1, ..Default::default() }; D3D12_SRV_DIMENSION_TEXTURE2D }
                    3 => D3D12_SRV_DIMENSION_TEXTURE2DMS,
                    4 => { srv.Anonymous.Texture3D = D3D12_TEX3D_SRV { MipLevels: 1, ..Default::default() }; D3D12_SRV_DIMENSION_TEXTURE3D }
                    5 => { srv.Anonymous.TextureCube = D3D12_TEXCUBE_SRV { MipLevels: 1, ..Default::default() }; D3D12_SRV_DIMENSION_TEXTURECUBE }
                    6 => { srv.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() }; D3D12_SRV_DIMENSION_TEXTURE1DARRAY }
                    7 => { srv.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_SRV { MipLevels: 1, ArraySize: 1, ..Default::default() }; D3D12_SRV_DIMENSION_TEXTURE2DARRAY }
                    8 => { srv.Anonymous.Texture2DMSArray = D3D12_TEX2DMS_ARRAY_SRV { ArraySize: 1, ..Default::default() }; D3D12_SRV_DIMENSION_TEXTURE2DMSARRAY }
                    9 => { srv.Anonymous.TextureCubeArray = D3D12_TEXCUBE_ARRAY_SRV { MipLevels: 1, NumCubes: 1, ..Default::default() }; D3D12_SRV_DIMENSION_TEXTURECUBEARRAY }
                    10 => { srv.Anonymous.Buffer = D3D12_BUFFER_SRV { NumElements: 1, ..Default::default() }; D3D12_SRV_DIMENSION_BUFFER }
                    _ => continue,
                };
                // SAFETY: the descriptor has the union member selected by its dimension.
                unsafe { self.device.CreateShaderResourceView(none, Some(&srv), at(false)) };
                let mut uav = D3D12_UNORDERED_ACCESS_VIEW_DESC { Format: format, ..Default::default() };
                uav.ViewDimension = match kind {
                    1 => D3D12_UAV_DIMENSION_TEXTURE1D,
                    2 => D3D12_UAV_DIMENSION_TEXTURE2D,
                    4 => { uav.Anonymous.Texture3D = D3D12_TEX3D_UAV { WSize: 1, ..Default::default() }; D3D12_UAV_DIMENSION_TEXTURE3D }
                    6 => { uav.Anonymous.Texture1DArray = D3D12_TEX1D_ARRAY_UAV { ArraySize: 1, ..Default::default() }; D3D12_UAV_DIMENSION_TEXTURE1DARRAY }
                    7 => { uav.Anonymous.Texture2DArray = D3D12_TEX2D_ARRAY_UAV { ArraySize: 1, ..Default::default() }; D3D12_UAV_DIMENSION_TEXTURE2DARRAY }
                    10 => { uav.Anonymous.Buffer = D3D12_BUFFER_UAV { NumElements: 1, ..Default::default() }; D3D12_UAV_DIMENSION_BUFFER }
                    _ => continue,
                };
                // SAFETY: the descriptor has the union member selected by its dimension.
                unsafe { self.device.CreateUnorderedAccessView(none, none, Some(&uav), at(true)) };
            }
        }
    }

    fn mirror(&self, slot: u32) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        cpu(self.mirror_cpu + self.view_step * slot as usize)
    }

    fn template(&self, kind: NullKind) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        self.mirror(IDENTITY_SLOTS + kind.index())
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    // ---- what the recorder and the binding source use ----

    /// The shader-visible heaps for `SetDescriptorHeaps` (views, samplers).
    /// A recorder reading identity slots must also retain an identity lease.
    pub fn heaps(&self) -> [ID3D12DescriptorHeap; 2] {
        let st = self.lock();
        st.versions[st.active].visible.heaps()
    }

    /// Pin the current identity generation for a recording through its last submission.
    /// Rotate if an earlier recording owns the stale identity window.
    pub fn pin_identity(self: &Arc<Self>) -> Option<Arc<IdentityRead>> {
        self.pin(true)
    }

    /// Roots and immutable snapshots occupy the arena. Lists that only
    /// name those slots leave the identity views available to publishers.
    /// They still need a stable sampler heap.
    pub(crate) fn pin_tables(self: &Arc<Self>) -> Option<Arc<IdentityRead>> {
        self.pin(false)
    }

    pub(super) fn cached_read(self: &Arc<Self>, identity: bool, cached: &Weak<IdentityRead>) -> Option<Arc<IdentityRead>> {
        if identity && self.directory_dirty.load(Acquire) {
            return None;
        }
        // The recording owns this lease. A publication only writes a new
        // directory or an idle sampler heap, so a matching lease is readable
        // while the publisher is working on the next generation.
        cached.upgrade().filter(|lease| Arc::ptr_eq(self, &lease.heap) && lease.identity == identity
            && lease.sampler_epoch == self.sampler_epoch.load(Acquire)
            && (!identity || lease.view_epoch == self.view_epoch.load(Acquire)))
    }

    pub(super) fn pin_current(self: &Arc<Self>, identity: bool, cached: &mut Weak<IdentityRead>) -> Option<Arc<IdentityRead>> {
        if identity && self.directory_dirty.load(Acquire) {
            self.commit_directory();
        }
        if let Some(lease) = self.cached_read(identity, cached) {
            #[cfg(feature = "diagnostics")]
            crate::copystat::tally("bind.native_pin_cached");
            return Some(lease);
        }
        if identity && let Some(previous) = cached.upgrade()
            && Arc::ptr_eq(self, &previous.heap)
            && previous.sampler_epoch == self.sampler_epoch.load(Acquire)
            && let Some(ready) = self.ready_directory.read().unwrap_or_else(|e| e.into_inner()).as_ref()
        {
            // The previous lease still pins these samplers. A new page
            // root uses the same physical view heap and side buffers.
            let lease = Arc::new(IdentityRead {
                visible: previous.visible.clone(), heap: self.clone(), version: previous.version,
                copy_ticket: ready.ticket, identity, generation: Some(ready.root.clone()),
                _samplers: previous._samplers.clone(), view_epoch: ready.epoch, sampler_epoch: previous.sampler_epoch,
            });
            *cached = Arc::downgrade(&lease);
            return Some(lease);
        }
        let lease = self.pin(identity)?;
        *cached = Arc::downgrade(&lease);
        Some(lease)
    }

    /// Seal the writes of one publisher transaction before exposing its
    /// directory to recorders. The previous root stays live through the
    /// lists and flights that selected it.
    pub(super) fn commit_directory(&self) {
        crate::host::settle_for(&self.device);
        let mut st = self.lock();
        let visible = st.versions[0].visible.clone();
        let State { directory, slots, stats, .. } = &mut *st;
        let Some(directory) = directory else {
            self.directory_dirty.store(false, Release);
            return;
        };
        if !directory.pending() {
            self.directory_dirty.store(false, Release);
            return;
        }
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let committed = directory.commit(&self.device, visible.side.card, &visible.side.meta, |slot| {
            let slot = &slots[slot as usize];
            (&slot.view, &slot.capture)
        },
            |physical, logical, view| self.copy_view(&visible, physical, logical, view));
        if let Err(pool) = committed {
            stats.directory_exhausted += 1;
            if stats.directory_exhausted == 1 {
                tracing::warn!(?pool, "native descriptor directory could not publish");
            }
        } else {
            st.directory_ticket = st.copy_ticket;
        }
        let epoch = self.view_epoch.load(Relaxed).wrapping_add(1);
        let mut published = self.ready_directory.write().unwrap_or_else(|e| e.into_inner());
        *published = st.directory.as_ref().and_then(Directory::current)
            .map(|root| ReadyDirectory { root, ticket: st.directory_ticket, epoch });
        self.view_epoch.store(epoch, Release);
        if !st.directory.as_ref().is_some_and(Directory::pending) {
            self.directory_dirty.store(false, Release);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("native.directory_commit", &mut mark);
    }

    fn pin(self: &Arc<Self>, identity: bool) -> Option<Arc<IdentityRead>> {
        if identity && self.directory_dirty.load(Acquire) {
            self.commit_directory();
        }
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let mut st = self.lock();
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.native_heap_wait", &mut mark);
        let paged = st.directory.is_some();
        let whole = identity && !paged;
        if !st.versions[st.active].can_bind(whole) {
            if let Some(i) = st.versions.iter().position(|version| version.can_bind(whole)) {
                st.active = i;
                st.stats.version_reuses += 1;
            } else {
                if st.versions.len() >= self.version_limit {
                    st.stats.version_limit_hits += 1;
                    #[cfg(feature = "diagnostics")]
                    if super::trace::enabled() && st.stats.version_limit_hits == 1 {
                        super::trace::limit();
                    }
                    return None;
                }
                let visible = match self.new_visible(&st) {
                    Ok(visible) => visible,
                    Err(error) => {
                        tracing::warn!(%error, "native descriptor heap could not rotate");
                        return None;
                    }
                };
                st.active = st.versions.len();
                st.versions.push(Version::new(Arc::new(visible)));
            }
        }
        let version = st.active;
        self.publish_pending(&mut st, version);
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.native_sampler_select", &mut mark);
        let visible = st.versions[version].visible.clone();
        let generation = if let Some(directory) = &st.directory {
            if identity {
                Some(directory.current()?)
            } else {
                Some(directory.empty())
            }
        } else {
            None
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.native_directory", &mut mark);
        let copy_ticket = if identity {
            if paged { st.directory_ticket } else { st.copy_ticket }
        } else {
            0
        };
        let view_epoch = self.view_epoch.load(Relaxed);
        let sampler_epoch = self.sampler_epoch.load(Relaxed);
        let target = &mut st.versions[version];
        let existing = if identity { &mut target.identity } else { &mut target.tables };
        if let Some(lease) = existing.upgrade()
            && lease.directory_va() == generation.as_ref().map_or(0, |directory| directory.va)
            && lease.sampler_epoch == sampler_epoch
            && (!identity || lease.view_epoch == view_epoch)
        {
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("bind.native_pin_reuse", &mut mark);
            return Some(lease);
        }
        let samplers = target.sampler_read.upgrade().unwrap_or_else(|| {
            let guard = Arc::new(());
            target.sampler_read = Arc::downgrade(&guard);
            guard
        });
        let lease = Arc::new(IdentityRead {
            visible, heap: self.clone(), version, copy_ticket, identity, generation, _samplers: samplers,
            view_epoch, sampler_epoch,
        });
        *existing = Arc::downgrade(&lease);
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.native_pin_new", &mut mark);
        Some(lease)
    }

    /// Bind the native heaps and retain their identity generation on this recording.
    /// Returns false if the recording is closed or a new heap could not be allocated.
    pub fn bind_identity<S: crate::pandora_native_rec::Sink>(
        self: &Arc<Self>,
        recorder: &mut crate::pandora_native_rec::Recorder<S>,
    ) -> bool {
        if !recorder.is_recording() {
            return false;
        }
        let Some(lease) = self.pin_identity() else { return false };
        recorder.set_descriptor_heaps(&lease.heaps());
        recorder.retain(lease);
        true
    }

    fn new_visible(&self, st: &State) -> windows::core::Result<Visible> {
        let paged = st.directory.is_some();
        let visible = if paged {
            st.versions[0].visible.with_new_samplers(&self.device)?
        } else {
            Visible::new(&self.device, self.view_step, false)?
        };
        // SAFETY: the source mirror is CPU-only, the destinations have never
        // been bound, and future arena allocations initialise their own slots.
        unsafe {
            if !paged {
                self.device.CopyDescriptorsSimple(IDENTITY_SLOTS, visible.view(0), self.mirror(0), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                self.device.CopyDescriptorsSimple(1, visible.view(NULL_SLOT), self.template(self.templates.fill), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
                self.device.CopyDescriptorsSimple(1, visible.view(RAW_WINDOW_BASE), self.template(NullKind::UavBuffer), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            }
            self.device.CopyDescriptorsSimple(SAMPLER_IDENTITY, cpu(visible.sampler_cpu), cpu(self.sampler_mirror_cpu), D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
            let sampler = cpu(self.sampler_mirror_cpu + self.sampler_step * SAMPLER_IDENTITY as usize);
            for slot in SAMPLER_IDENTITY..SAMPLER_SLOTS {
                let dst = cpu(visible.sampler_cpu + self.sampler_step * slot as usize);
                self.device.CopyDescriptorsSimple(1, dst, sampler, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER);
            }
        }
        if paged {
            return Ok(visible);
        }
        self.init_null_bank(&visible);
        for (slot, entry) in st.slots.iter().enumerate() {
            if entry.generation != 0 {
                let view = &entry.view;
                visible.side.put(slot as u32, view.gpu_meta(), view.stride_word, view.address);
            }
        }
        for (i, view) in st.raw_windows.iter().enumerate() {
            self.write_descriptor(visible.view(RAW_WINDOW_BASE + 1 + i as u32), view)?;
        }
        Ok(visible)
    }

    /// Publish an append-only memory copy before its number can appear in the
    /// page directory. Earlier recordings can read that directory, so every
    /// physical version needs the new, previously unreachable slot.
    pub(crate) fn append_raw_window(&self, number: u32, view: SlotView) -> bool {
        let mut st = self.lock();
        if number == 0 || number >= NULL_SLOT - RAW_WINDOW_BASE {
            return false;
        }
        if number <= st.raw_windows.len() as u32 {
            return true;
        }
        if number != st.raw_windows.len() as u32 + 1 {
            return false;
        }
        let count = if st.directory.is_some() { 1 } else { st.versions.len() };
        for version in &st.versions[..count] {
            if self.write_descriptor(version.visible.view(RAW_WINDOW_BASE + number), &view).is_err() {
                return false;
            }
        }
        st.raw_windows.push(view);
        true
    }

    fn publish_pending(&self, st: &mut State, i: usize) {
        let version = &mut st.versions[i];
        if version.idle() {
            for (slot, old) in std::mem::take(&mut version.dirty) {
                self.copy_visible(&version.visible, slot, &st.slots[slot as usize].view);
                if let Some(old) = old {
                    version.retire.push(Retired::Backing(old));
                }
            }
        }
        if version.samplers_idle() {
            for slot in std::mem::take(&mut version.sampler_dirty) {
                self.copy_sampler(&version.visible, slot);
            }
        }
    }

    /// GPU descriptor handle of view slot `slot` (a descriptor table base).
    pub fn gpu_handle(&self, slot: u32) -> u64 {
        let st = self.lock();
        st.versions[st.active].visible.gpu_handle(slot)
    }

    /// GPU address of a side table (the raw root SRV argument).
    pub fn side_va(&self, table: SideTable) -> u64 {
        let st = self.lock();
        st.versions[st.active].visible.sides(table)
    }

    pub fn templates(&self) -> &NullTemplates {
        &self.templates
    }

    /// Frames ended so far ([`NativeHeap::end_frame`]).
    pub fn frame(&self) -> u64 {
        self.lock().frame
    }

    pub fn stats(&self) -> HeapStats {
        let st = self.lock();
        let version = &st.versions[st.active];
        let paged = st.directory.is_some();
        let versions = if paged { 1 } else { st.versions.len() };
        HeapStats {
            frame: st.frame,
            tables: st.stats.tables + self.snapshot_tables.load(Relaxed),
            table_slots: st.stats.table_slots + self.snapshot_slots.load(Relaxed),
            exhausted: st.stats.exhausted + self.snapshot_exhausted.load(Relaxed),
            late_frames: version.retire.late_frames,
            versions,
            sampler_versions: st.versions.len(),
            visible_bytes: versions as u64 * (
                u64::from(VIEW_SLOTS) * (self.view_step as u64 + u64::from(META_BYTES) + 8)
                + u64::from(STRIDE_WORDS) * 4 + 16
            ) + st.versions.len() as u64 * u64::from(SAMPLER_SLOTS) * self.sampler_step as u64
                + st.directory.as_ref().map_or(0, |directory| directory.bytes() + u64::from(NATIVE_INDEX_WORDS) * 4),
            chunks: version.arena.chunks(),
            free_chunks: version.arena.free_chunks(),
            card_memory: version.visible.side.card,
            #[cfg(feature = "diagnostics")]
            identity_entry_bytes: st.slots.capacity() * size_of::<Slot>(),
            ..st.stats
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn copy_audit(&self) -> Option<(u64, u64)> {
        self.lock().directory.as_ref()?.copy_audit()
    }

    /// Generation of identity slot `slot` (bumped by every publication into it).
    pub fn generation(&self, slot: u32) -> u32 {
        self.lock().slots.get(slot as usize).map_or(0, |s| s.generation)
    }

    /// The backing identity slot `slot` keeps alive now.
    pub fn backing(&self, slot: u32) -> Option<Arc<TrackedResource>> {
        self.lock().slots.get(slot as usize).and_then(|s| s.view.backing.clone())
    }

    /// The meta record in the side table at `slot` (identity or arena), read back from GPU memory.
    pub fn side_meta(&self, slot: u32) -> MetaRecord {
        let st = self.lock();
        st.versions[st.active].visible.side.meta.read((slot * META_BYTES) as usize)
    }

    /// The stride word and address in the side tables at `slot`.
    pub fn side_words(&self, slot: u32) -> (u32, u64) {
        let st = self.lock();
        let side = &st.versions[st.active].visible.side;
        (side.strides.read(slot as usize * 4), side.addresses.read((slot as usize + 1) * 8))
    }

    // ---- device methods (the identity window) ----

    /// The console device method wrote `view` into console slot `slot`: publish it into native
    /// slot `slot` (descriptor, meta record, stride word, address) and retire the previous
    /// backing. With `upload` (the fence value of the backing's upload on the upload timeline)
    /// not yet reached, the write waits for [`NativeHeap::uploads_completed`]; the slot keeps
    /// its previous view meanwhile. A later write to the slot replaces a waiting one.
    pub fn write_slot(&self, slot: u32, view: SlotView, upload: Option<u64>) -> Result<Published, String> {
        if slot >= IDENTITY_SLOTS {
            return Err(format!("slot {slot:#x} is outside the identity window"));
        }
        let mut st = self.lock();
        if let Some(fence) = upload.filter(|f| *f > st.upload_done) {
            st.stats.parked += 1;
            if st.parked.insert(slot, (fence, view)).is_some() {
                st.stats.superseded += 1;
            }
            return Ok(Published::Parked);
        }
        if st.parked.remove(&slot).is_some() {
            st.stats.superseded += 1;
        }
        self.publish(&mut st, slot, view).map_err(|error| error.to_string())
    }

    pub(super) fn write_capture(&self, slot: u32, capture: super::publication::CapturedView) -> bool {
        let view = capture.for_directory();
        let mut st = self.lock();
        self.write_capture_locked(&mut st, slot, view, capture)
    }

    fn write_capture_locked(
        &self, st: &mut State, slot: u32, view: SlotView, capture: super::publication::CapturedView,
    ) -> bool {
        // When the paged directory consumes the capture's `PersistentView`
        // directly, the CPU mirror slot is never read. Keep populating it only
        // for fallback captures or non-paged heaps.
        let has_persistent = st.directory.is_some() && capture.persistent().is_some();
        if !has_persistent && self.write_descriptor(self.mirror(slot), &view).is_err() {
            return false;
        }
        st.stats.writes += 1;
        self.place(st, slot, view);
        st.slots[slot as usize].capture = Some(capture);
        true
    }

    fn clear_slot_locked(&self, st: &mut State, slot: u32) -> Result<(), String> {
        if slot >= IDENTITY_SLOTS {
            return Err(format!("slot {slot:#x} is outside the identity window"));
        }
        st.parked.remove(&slot);
        let old = &st.slots[slot as usize].view;
        if old.backing.is_some() || old.address != 0 {
            let empty = old.cleared();
            self.publish(st, slot, empty).map_err(|error| error.to_string())?;
        }
        st.stats.clears += 1;
        Ok(())
    }

    /// Apply a transaction of persistent slot updates atomically under the heap
    /// lock and defer `commit_directory` until the next identity bind.
    pub(super) fn write_capture_batch(
        &self,
        updates: &mut Vec<(u32, Option<super::publication::CapturedView>, Option<super::publication::Kind>)>,
    ) -> (u64, u64, [u64; 3]) {
        if updates.is_empty() {
            return (0, 0, [0; 3]);
        }
        let mut written = 0u64;
        let mut unsupported = 0u64;
        let mut owners = [0u64; 3];
        let mut st = self.lock();
        for (slot, capture, kind) in updates.drain(..) {
            let ok = if let Some(capture) = capture {
                let view = capture.for_directory();
                self.write_capture_locked(&mut st, slot, view, capture)
            } else {
                false
            };
            if ok {
                if let Some(kind) = kind {
                    match kind {
                        super::publication::Kind::EngineTexture => owners[0] += 1,
                        super::publication::Kind::Geometry => owners[1] += 1,
                        super::publication::Kind::Placed => owners[2] += 1,
                        super::publication::Kind::Shared
                        | super::publication::Kind::Unified
                        | super::publication::Kind::Texture
                        | super::publication::Kind::Address => {}
                    }
                }
                written += 1;
            } else {
                let _ = self.clear_slot_locked(&mut st, slot);
                unsupported += 1;
            }
        }
        if st.directory.as_ref().is_some_and(Directory::pending) {
            self.directory_dirty.store(true, Release);
        }
        (written, unsupported, owners)
    }

    pub(super) fn clear_slot_deferred(&self, slot: u32) {
        let mut st = self.lock();
        let _ = self.clear_slot_locked(&mut st, slot);
        if st.directory.as_ref().is_some_and(Directory::pending) {
            self.directory_dirty.store(true, Release);
        }
    }

    pub(super) fn clear_directory(&self) {
        let mut st = self.lock();
        for slot in 0..IDENTITY_SLOTS {
            let entry = &st.slots[slot as usize];
            if entry.capture.is_some() || entry.view.backing.is_some() || entry.view.meta != MetaRecord::NONE
                || entry.view.address != 0 || entry.view.stride_word != 0
            {
                let _ = self.publish(&mut st, slot, SlotView::null(self.templates.fill));
            }
        }
        drop(st);
        self.commit_directory();
    }

    /// The console copied `count` descriptors from slot `src` to slot `dst` (both identity).
    pub fn copy_slots(&self, dst: u32, src: u32, count: u32) -> Result<(), String> {
        if dst.max(src).saturating_add(count) > IDENTITY_SLOTS {
            return Err(format!("copy {src:#x} -> {dst:#x} x {count} leaves the identity window"));
        }
        let mut st = self.lock();
        if dst == src {
            return Ok(());
        }
        for i in 0..count {
            let i = if dst > src { count - i - 1 } else { i };
            let (d, s) = (dst + i, src + i);
            // Copy records as they are at the API call, including an unpublished upload.
            if let Some(pending) = st.parked.get(&s).cloned() {
                if st.parked.insert(d, pending).is_some() {
                    st.stats.superseded += 1;
                }
                st.stats.copies += 1;
                continue;
            }
            if st.parked.remove(&d).is_some() {
                st.stats.superseded += 1;
            }
            let view = st.slots[s as usize].view.clone();
            let capture = st.slots[s as usize].capture.clone();
            // SAFETY: a copy inside our CPU-only heap (distinct slots).
            unsafe { self.device.CopyDescriptorsSimple(1, self.mirror(d), self.mirror(s), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
            self.place(&mut st, d, view);
            st.slots[d as usize].capture = capture;
            st.stats.copies += 1;
        }
        Ok(())
    }

    /// The console released slot `slot`: a typed null of its view's kind, previous backing retired.
    pub fn clear_slot(&self, slot: u32) -> Result<(), String> {
        let mut st = self.lock();
        self.clear_slot_locked(&mut st, slot)
    }

    /// The console wrote sampler `slot` (identity part of the sampler heap).
    pub fn write_sampler(&self, slot: u32, desc: &D3D12_SAMPLER_DESC) -> Result<(), String> {
        if slot >= SAMPLER_IDENTITY {
            return Err(format!("sampler slot {slot} is outside the identity part"));
        }
        let mut st = self.lock();
        let m = cpu(self.sampler_mirror_cpu + self.sampler_step * slot as usize);
        // SAFETY: the CPU-only sampler mirror is not read by recorded work.
        unsafe { self.device.CreateSampler(desc, m) };
        let active = st.active;
        for (i, version) in st.versions.iter_mut().enumerate() {
            if i == active && version.samplers_idle() {
                self.copy_sampler(&version.visible, slot);
            } else {
                version.sampler_dirty.insert(slot);
            }
        }
        st.stats.sampler_writes += 1;
        self.sampler_epoch.fetch_add(1, Release);
        Ok(())
    }

    /// The upload timeline reached `value`: publishes the writes that waited for it (in slot
    /// order); returns how many.
    pub fn uploads_completed(&self, value: u64) -> usize {
        let mut st = self.lock();
        st.upload_done = st.upload_done.max(value);
        let ready: Vec<u32> = st.parked.iter().filter(|(_, (f, _))| *f <= value).map(|(s, _)| *s).collect();
        let mut published = 0;
        for &slot in &ready {
            let (_, view) = st.parked.remove(&slot).unwrap();
            if self.publish(&mut st, slot, view).is_ok() {
                published += 1;
            }
        }
        st.stats.published_parked += published as u64;
        published
    }

    fn publish(&self, st: &mut State, slot: u32, view: SlotView) -> windows::core::Result<Published> {
        self.write_descriptor(self.mirror(slot), &view)?;
        st.stats.writes += 1;
        Ok(self.place(st, slot, view))
    }

    fn write_descriptor(&self, at: D3D12_CPU_DESCRIPTOR_HANDLE, view: &SlotView) -> windows::core::Result<()> {
        if let ViewDesc::Null(kind) = view.desc {
            // SAFETY: the null template and the reserved destination are both live.
            unsafe { self.device.CopyDescriptorsSimple(1, at, self.template(kind), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
            Ok(())
        } else {
            write_descriptor(&self.device, at, view)
        }
    }


}

fn write_descriptor(device: &ID3D12Device, at: D3D12_CPU_DESCRIPTOR_HANDLE, view: &SlotView) -> windows::core::Result<()> {
        let res = view.backing.as_ref().map(|b| &b.resource);
        // SAFETY: a view of a live backing (or a null) at an unused destination.
        unsafe {
            match &view.desc {
                ViewDesc::Srv(d) if d.ViewDimension == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE => {
                    device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(d), at);
                }
                ViewDesc::Srv(d) => device.CreateShaderResourceView(res, Some(d), at),
                ViewDesc::Uav(d) => device.CreateUnorderedAccessView(res, None::<&ID3D12Resource>, Some(d), at),
                ViewDesc::ByteOffsetBuffer { format, offset, bytes, unordered } => {
                    let res = res.ok_or(windows::Win32::Foundation::E_INVALIDARG)?;
                    return crate::descriptor::byte_view::write(device, res, at, *format, *offset, *bytes, *unordered);
                }
                ViewDesc::DefaultSrv(_) => device.CreateShaderResourceView(res, None, at),
                ViewDesc::DefaultUav(_) => device.CreateUnorderedAccessView(res, None::<&ID3D12Resource>, None, at),
                ViewDesc::Cbv(d) => device.CreateConstantBufferView(Some(d), at),
                ViewDesc::Null(_) => {}
            }
        }
        Ok(())
}

impl NativeHeap {
    /// If this slot was already dirty, its first displaced view is the one
    /// the GPU can still reach.
    fn place(&self, st: &mut State, slot: u32, view: SlotView) -> Published {
        #[cfg(feature = "diagnostics")]
        super::trace::write(slot);
        st.copy_ticket = st.copy_ticket.max(view.copy_ticket);
        let entry = &mut st.slots[slot as usize];
        entry.generation = entry.generation.wrapping_add(1);
        entry.capture = None;
        let old = std::mem::replace(&mut entry.view, view);
        if let Some(directory) = &mut st.directory {
            directory.dirty(slot);
            // Previous readers own the physical view and its backing through
            // their directory. The CPU mirror can move to the new generation.
            return Published::Deferred;
        }
        let active = st.active;
        for (i, version) in st.versions.iter_mut().enumerate() {
            if i == active && version.idle() && version.dirty.is_empty() {
                self.copy_visible(&version.visible, slot, &entry.view);
                if let Some(old) = &old.backing
                    && entry.view.backing.as_ref().is_none_or(|new| !Arc::ptr_eq(old, new))
                {
                    version.retire.push(Retired::Backing(old.clone()));
                }
            } else {
                version.dirty.entry(slot).or_insert_with(|| old.backing.clone());
            }
        }
        if st.versions[active].idle() {
            self.publish_pending(st, active);
        }
        if st.versions[active].dirty.is_empty() { Published::Now } else { Published::Deferred }
    }

    fn copy_visible(&self, visible: &Visible, slot: u32, view: &SlotView) {
        crate::host::settle_for(&self.device);
        self.copy_view(visible, slot, slot, view);
    }

    fn copy_view(&self, visible: &Visible, physical: u32, logical: u32, view: &SlotView) {
        // SAFETY: the caller holds the state lock and has reserved an unread
        // destination, either via the directory allocator or an idle heap.
        unsafe { self.device.CopyDescriptorsSimple(1, visible.view(physical), self.mirror(logical), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
        visible.side.put(physical, view.gpu_meta(), view.stride_word, view.address);
    }

    fn copy_sampler(&self, visible: &Visible, slot: u32) {
        let from = cpu(self.sampler_mirror_cpu + self.sampler_step * slot as usize);
        let to = cpu(visible.sampler_cpu + self.sampler_step * slot as usize);
        // SAFETY: no list has a lease on this sampler heap; both slots are ours.
        unsafe { self.device.CopyDescriptorsSimple(1, to, from, D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) };
    }

    // ---- frames and retirement ----

    /// The frame's last submission signals `submit_fence` on the host submit timeline: what was
    /// retired during the frame waits for it; the open arena chunk is sealed.
    pub fn end_frame(&self, submit_fence: u64) {
        let mut st = self.lock();
        for version in &mut st.versions {
            if let Some(c) = version.arena.seal() {
                version.retire.push(Retired::Chunk(c));
            }
            version.retire.end_frame(submit_fence);
        }
        st.frame += 1;
        self.snapshot_frame.store(st.frame, Relaxed);
    }

    /// The host submit timeline reached `completed`: drops retired backings and frees retired
    /// arena chunks of finished frames; returns how many items were retired.
    pub fn retire(&self, completed: u64) -> usize {
        if let Some(heap) = &self.published_heap {
            let shard = self.snapshot_frame.load(Relaxed) as usize % ROOT_SHARDS;
            heap.roots[shard].write().unwrap_or_else(|e| e.into_inner())
                .retain(|_, view| view.strong_count() != 0);
        }
        let mut done = Vec::new();
        {
            let mut st = self.lock();
            if let Some(directory) = &mut st.directory {
                directory.retire_roots();
            }
            for i in 0..st.versions.len() {
                let start = done.len();
                if st.versions[i].idle() {
                    if i == st.active {
                        self.publish_pending(&mut st, i);
                    } else {
                        // Nobody can read the stale identity window. Release
                        // its owners now and catch the slots up at the next
                        // identity bind that actually selects this version.
                        done.extend(st.versions[i].dirty.values_mut().filter_map(Option::take).map(Retired::Backing));
                    }
                }
                st.versions[i].retire.retire(completed, &mut done);
                for item in &done[start..] {
                    match item {
                        Retired::Chunk(c) => {
                            st.versions[i].arena.recycle(*c);
                            st.stats.retired_chunks += 1;
                        }
                        Retired::Backing(_) => st.stats.retired_backings += 1,
                    }
                }
            }
        }
        // Backings are released here, outside the lock.
        done.len()
    }

    // ---- snapshot tables (the arena) ----

    /// The content key of a table of `len` entries filled from `sources` (`(entry, source)`):
    /// equal keys mean equal descriptors and side-table words (slot generations included).
    pub fn table_key(&self, seed: u64, len: u32, sources: &[(u32, Source)]) -> u64 {
        let st = self.lock();
        Self::key_locked(&st, seed, len, sources)
    }

    fn key_locked(st: &State, seed: u64, len: u32, sources: &[(u32, Source)]) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        (seed, len).hash(&mut h);
        for (entry, src) in sources {
            (entry, src).hash(&mut h);
            if let Source::Slot(n) = src {
                st.slots.get(*n as usize).map_or(u32::MAX, |s| s.generation).hash(&mut h);
            }
        }
        h.finish()
    }

    /// Allocates an immutable table of `len` slots in the arena and fills it from `sources`
    /// with one `CopyDescriptors` call (entries no source names get the hole null), with the
    /// side-table words of each source slot. Returns the table, its content key (as
    /// [`NativeHeap::table_key`]) and the accesses of the slots it copied. `None` when `len`
    /// exceeds a chunk or the arena is full.
    pub fn make_table(self: &Arc<Self>, seed: u64, len: u32, sources: &[(u32, Source)]) -> Option<(TableAlloc, u64, Vec<SlotAccess>)> {
        let mut st = self.lock();
        let version = st.active;
        self.make_table_locked(&mut st, version, seed, len, sources)
    }

    fn make_table_locked(self: &Arc<Self>, st: &mut State, version: usize, seed: u64, len: u32, sources: &[(u32, Source)]) -> Option<(TableAlloc, u64, Vec<SlotAccess>)> {
        let key = Self::key_locked(st, seed, len, sources);
        let (storage, first) = Self::table_space(st, version, len)?;
        let target = &mut st.versions[version];
        let hole = self.template(self.templates.hole);
        let mut src = vec![hole; len as usize];
        let mut side = vec![(MetaRecord::UNBOUND, 0u32, 0u64); len as usize];
        let mut accesses = Vec::new();
        let mut copy_ticket = 0;
        for &(entry, source) in sources {
            let Some(i) = (entry < len).then_some(entry as usize) else { continue };
            match source {
                Source::Slot(n) if n < IDENTITY_SLOTS => {
                    let v = &st.slots[n as usize].view;
                    src[i] = self.mirror(n);
                    side[i] = (v.gpu_meta(), v.stride_word, v.address);
                    copy_ticket = copy_ticket.max(v.copy_ticket);
                    if let (Some(kind), Some(b)) = (v.access(), &v.backing) {
                        accesses.push(SlotAccess { resource: b.clone(), subs: v.subs, kind });
                    }
                }
                Source::Slot(_) => {
                    src[i] = self.template(self.templates.fill);
                    st.stats.outside_window += 1;
                }
                Source::Null(k) => src[i] = self.template(k),
            }
        }
        let dst = target.visible.view(first);
        let sizes = vec![1u32; len as usize];
        crate::host::settle_for(&self.device);
        // SAFETY: `len` fresh slots of the arena (their chunk's earlier tables retired by fence)
        // from CPU-only descriptors; the arrays outlive the call.
        unsafe {
            self.device.CopyDescriptors(1, &dst, Some(&len), len, src.as_ptr(), Some(sizes.as_ptr()), D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
        }
        for (i, (meta, stride, address)) in side.into_iter().enumerate() {
            target.visible.side.put(first + i as u32, meta, stride, address);
        }
        let backings = accesses.iter().map(|access| access.resource.clone()).collect();
        let table = TableAlloc {
            heap: self.clone(), visible: target.visible.clone(), storage, first,
            len, frame: st.frame, copy_ticket, _owners: TableOwners::Resources { _backings: backings },
        };
        Some((table, key, accesses))
    }

    fn table_space(st: &mut State, version: usize, len: u32) -> Option<(TableStorage, u32)> {
        let range = if let Some(directory) = &st.directory {
            directory.table(len).map(|allocation| {
                let first = allocation.first();
                (TableStorage::Range { _allocation: allocation }, first)
            })
        } else {
            let target = &mut st.versions[version];
            let mut sealed = None;
            let range = target.arena.alloc(len, &mut sealed);
            if let Some(chunk) = sealed {
                target.retire.push(Retired::Chunk(chunk));
            }
            range.map(|(chunk, first)| (TableStorage::Chunk { version, chunk }, first))
        };
        if range.is_some() {
            st.stats.tables += 1;
            st.stats.table_slots += u64::from(len);
        } else {
            st.stats.exhausted += 1;
        }
        range
    }

    fn release_table(&self, version: usize, chunk: u32) {
        let mut st = self.lock();
        let version = &mut st.versions[version];
        if let Some(c) = version.arena.release(chunk) {
            version.retire.push(Retired::Chunk(c));
        }
    }
}

/// An identity heap read from an open or submitted recording.
pub struct IdentityRead {
    visible: Arc<Visible>,
    heap: Arc<NativeHeap>,
    version: usize,
    copy_ticket: u64,
    identity: bool,
    generation: Option<Arc<Generation>>,
    _samplers: Arc<()>,
    view_epoch: u64,
    sampler_epoch: u64,
}

impl IdentityRead {
    pub(crate) fn device(&self) -> &ID3D12Device {
        &self.heap.device
    }

    pub(crate) fn heap(&self) -> &Arc<NativeHeap> {
        &self.heap
    }

    pub(crate) fn reads_identity(&self) -> bool {
        self.identity
    }
    pub(crate) fn key(&self) -> usize {
        self.visible.samplers.as_raw() as usize
    }
    pub(crate) fn view_key(&self) -> usize {
        self.visible.views.as_raw() as usize
    }
    pub(crate) fn directory_va(&self) -> u64 {
        self.generation.as_ref().map_or(0, |directory| directory.va)
    }
    pub fn heaps(&self) -> [ID3D12DescriptorHeap; 2] {
        self.visible.heaps()
    }

    pub fn side_va(&self, side: SideTable) -> u64 {
        self.visible.sides(side)
    }

    pub fn gpu_handle(&self, slot: u32) -> u64 {
        self.visible.gpu_handle(slot)
    }

    /// The latest COPY ticket this whole-heap recording can see.
    pub fn copy_ticket(&self) -> u64 {
        self.copy_ticket
    }

    fn resolve_table_slot(&self, slot: u32) -> Option<u32> {
        let flag = victory_shader::emit::NATIVE_LOGICAL_TABLE_BIT / 32;
        let slot = if slot & flag != 0 {
            self.generation.as_ref()?.physical(slot & !flag)
        } else if self.generation.is_some() {
            let word = if slot < NATIVE_INDEX_WORDS { slot } else { 0 };
            self.visible.side.meta.read((NATIVE_INDEX_BASE + word * 4) as usize)
        } else {
            slot
        };
        (slot < VIEW_SLOTS).then_some(slot)
    }

    pub(crate) fn logical_metadata(&self, slot: u32) -> Option<MetaRecord> {
        let slot = self.resolve_table_slot(slot)?;
        Some(self.visible.side.meta.read((slot * META_BYTES) as usize))
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn captured_view(&self, slot: u32) -> Option<SlotView> {
        self.generation.as_ref()?.captured_view(slot)
    }

    pub(crate) fn logical_address(&self, slot: u32) -> Option<u64> {
        let address = self.logical_metadata(slot)?.address();
        (address != 0).then_some(address)
    }

    #[cfg(test)]
    pub(crate) fn bound_view(&self, offset: u32) -> Option<D3D12_GPU_DESCRIPTOR_HANDLE> {
        let slot = self.resolve_table_slot(offset / 32)?;
        let record: MetaRecord = self.visible.side.meta.read((slot * META_BYTES) as usize);
        (record.stride_high & victory_shader::emit::NATIVE_UNBOUND == 0)
            .then(|| D3D12_GPU_DESCRIPTOR_HANDLE { ptr: self.gpu_handle(slot) })
    }

    #[cfg(test)]
    pub fn side_meta(&self, slot: u32) -> MetaRecord {
        self.visible.side.meta.read((slot * META_BYTES) as usize)
    }

    #[cfg(test)]
    pub(crate) fn physical_slot(&self, slot: u32) -> u32 {
        self.generation.as_ref().map_or(slot, |generation| generation.physical(slot))
    }

    pub fn make_table(&self, seed: u64, len: u32, sources: &[(u32, Source)]) -> Option<(TableAlloc, u64, Vec<SlotAccess>)> {
        let mut st = self.heap.lock();
        self.heap.make_table_locked(&mut st, self.version, seed, len, sources)
    }

    /// Install an already captured table in this physical heap. Each
    /// entry owns its resource and its producer's COPY ticket, and no
    /// entry is reconstructed by reading the current identity mirror.
    pub fn make_snapshot(&self, slots: &[SlotView]) -> Option<TableAlloc> {
        let backings = slots.iter().filter_map(|view| view.backing.clone()).collect();
        let copy_ticket = slots.iter().map(|view| view.copy_ticket).max().unwrap_or(0);
        self.fill_snapshot(slots.len(), copy_ticket, TableOwners::Resources { _backings: backings }, false, |first| {
            for (i, view) in slots.iter().enumerate() {
                let slot = first + i as u32;
                self.heap.write_descriptor(self.visible.view(slot), view).ok()?;
                self.visible.side.put(slot, view.gpu_meta(), view.stride_word, view.address);
            }
            Some(())
        })
    }

    /// Install a long-lived or mixed-lifetime table using exact slots instead of
    /// a shared `CHUNK_SLOTS` ring chunk, so one cached entry cannot pin dead
    /// transient snapshots in the same chunk.
    pub fn make_persistent_snapshot(&self, slots: &[SlotView]) -> Option<TableAlloc> {
        let backings = slots.iter().filter_map(|view| view.backing.clone()).collect();
        let copy_ticket = slots.iter().map(|view| view.copy_ticket).max().unwrap_or(0);
        self.fill_snapshot(slots.len(), copy_ticket, TableOwners::Resources { _backings: backings }, true, |first| {
            for (i, view) in slots.iter().enumerate() {
                let slot = first + i as u32;
                self.heap.write_descriptor(self.visible.view(slot), view).ok()?;
                self.visible.side.put(slot, view.gpu_meta(), view.stride_word, view.address);
            }
            Some(())
        })
    }

    fn fill_snapshot(
        &self, slots: usize, copy_ticket: u64, owners: TableOwners, exact: bool,
        fill: impl FnOnce(u32) -> Option<()>,
    ) -> Option<TableAlloc> {
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let len = u32::try_from(slots).ok()?;
        let (storage, first, frame) = if let Some(pool) = &self.heap.table_pool {
            let (storage, first) = if exact {
                if len == 1 {
                    let Some(slot) = pool.view_slot() else {
                        self.heap.snapshot_exhausted.fetch_add(1, Relaxed);
                        return None;
                    };
                    let first = slot.index();
                    (TableStorage::Slot { _slot: slot }, first)
                } else {
                    let Some(allocation) = pool.published_table(len) else {
                        self.heap.snapshot_exhausted.fetch_add(1, Relaxed);
                        return None;
                    };
                    let first = allocation.first();
                    (TableStorage::Range { _allocation: allocation }, first)
                }
            } else {
                let Some((first, allocation)) = pool.snapshot(len) else {
                    self.heap.snapshot_exhausted.fetch_add(1, Relaxed);
                    return None;
                };
                (TableStorage::Ring { _allocation: allocation }, first)
            };
            self.heap.snapshot_tables.fetch_add(1, Relaxed);
            self.heap.snapshot_slots.fetch_add(u64::from(len), Relaxed);
            (storage, first, self.heap.snapshot_frame.load(Relaxed))
        } else {
            let mut state = self.heap.lock();
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("bind.native_snapshot_wait", &mut mark);
            let (storage, first) = NativeHeap::table_space(&mut state, self.version, len)?;
            (storage, first, state.frame)
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.native_snapshot_alloc", &mut mark);
        // The range is exclusively owned by `storage` and has not been
        // published to a command list. Other recorders can fill their ranges
        // while this one materialises its immutable table.
        let allocation = TableAlloc {
            heap: self.heap.clone(), visible: self.visible.clone(), storage,
            first, len, frame, copy_ticket, _owners: owners,
        };
        fill(first)?;
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.native_snapshot_fill", &mut mark);
        Some(allocation)
    }
}

/// One immutable descriptor and metadata revision. A view, its console
/// aliases, and every capture that reads it share this lease.
pub(crate) struct PersistentView {
    allocation: ViewSlot,
    visible: Arc<Visible>,
    _backing: Option<Arc<TrackedResource>>,
}

impl PersistentView {
    pub(crate) fn slot(&self) -> u32 {
        self.allocation.index()
    }

    fn belongs_to(&self, visible: &Visible) -> bool {
        self.visible.views.as_raw() == visible.views.as_raw()
    }
}

impl PartialEq for PersistentView {
    fn eq(&self, other: &Self) -> bool {
        self.slot() == other.slot() && self.belongs_to(&other.visible)
    }
}

impl Eq for PersistentView {}

/// A naked root address selects a raw descriptor of an exact backing and
/// extent. Recorders share the descriptor while any flight retains it.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub(crate) struct RawRootKey {
    resource: usize,
    first: u64,
    count: u32,
    unordered: bool,
}

impl RawRootKey {
    pub(crate) fn raw_buffer(
        resource: &ID3D12Resource, offset: u64, bytes: u64, backing_bytes: u64, unordered: bool,
    ) -> Option<Self> {
        if bytes == 0 || offset >= backing_bytes {
            return None;
        }
        let bytes = bytes.min(backing_bytes - offset);
        let start = offset & !15;
        let end = (offset + bytes).next_multiple_of(4).min(backing_bytes & !3);
        let count = ((end - start) / 4) as u32;
        Some(Self { resource: resource.as_raw() as usize, first: start / 4, count, unordered })
    }

    pub(crate) fn of(view: &SlotView) -> Option<Self> {
        let resource = view.backing.as_ref()?.resource.as_raw() as usize;
        let (first, count, unordered) = match view.desc {
            // SAFETY: this selects the buffer member only for raw buffer views.
            ViewDesc::Srv(d) if d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER => unsafe {
                let buf = d.Anonymous.Buffer;
                (buf.FirstElement, buf.NumElements, false)
            },
            // SAFETY: this selects the buffer member only for raw buffer views.
            ViewDesc::Uav(d) if d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER => unsafe {
                let buf = d.Anonymous.Buffer;
                (buf.FirstElement, buf.NumElements, true)
            },
            _ => return None,
        };
        Some(Self { resource, first, count, unordered })
    }
}

/// An immutable array of dword indices, retained beside the selected views.
pub(super) struct IndexSpan {
    allocation: PublishedAllocation,
    visible: Arc<Visible>,
}

impl IndexSpan {
    pub(super) fn first(&self) -> u32 {
        self.allocation.first()
    }

    pub(super) fn belongs_to(&self, identity: &IdentityRead) -> bool {
        self.visible.views.as_raw() == identity.visible.views.as_raw()
    }

    #[cfg(any(test, feature = "diagnostics"))]
    pub(super) fn slot(&self, entry: usize) -> u32 {
        self.visible.side.meta.read(NATIVE_INDEX_BASE as usize + (self.first() as usize + entry) * 4)
    }
}

impl NativeHeap {
    pub(crate) fn raw_root_lazy(
        &self, key: RawRootKey, make: impl FnOnce() -> Option<SlotView>,
    ) -> Option<Arc<PersistentView>> {
        let heap_id = std::ptr::from_ref(self) as usize;
        let cache_idx = ((key.resource >> 5) ^ (key.first as usize)
            ^ ((key.count as usize) << 3) ^ usize::from(key.unordered))
            & (RAW_ROOT_CACHE_LEN - 1);
        if let Ok(Some(view)) = RAW_ROOT_CACHE.try_with(|cache| {
            let cache = cache.borrow();
            let entry = cache.get(cache_idx)?.as_ref()?;
            (entry.heap == heap_id && entry.key == key).then(|| entry.view.upgrade()).flatten()
        }) {
            return Some(view);
        }
        let heap = self.published_heap.as_ref()?;
        let shard = (key.resource >> 5 ^ key.first as usize) % ROOT_SHARDS;
        let roots = &heap.roots[shard];
        let owner = if let Some(view) = roots.read().unwrap_or_else(|e| e.into_inner()).get(&key).and_then(Weak::upgrade) {
            view
        } else {
            let mut roots = roots.write().unwrap_or_else(|e| e.into_inner());
            if let Some(view) = roots.get(&key).and_then(Weak::upgrade) {
                view
            } else {
                let view = make()?;
                let owner = self.persistent_view(&view, (view.gpu_meta(), view.stride_word, view.address))?;
                roots.insert(key, Arc::downgrade(&owner));
                owner
            }
        };
        let _ = RAW_ROOT_CACHE.try_with(|cache| {
            let mut cache = cache.borrow_mut();
            if cache.is_empty() {
                cache.resize_with(RAW_ROOT_CACHE_LEN, || None);
            }
            cache[cache_idx] = Some(RawRootCacheEntry { heap: heap_id, key, view: Arc::downgrade(&owner) });
        });
        Some(owner)
    }

    pub(crate) fn raw_root(&self, key: RawRootKey, view: &SlotView) -> Option<Arc<PersistentView>> {
        self.raw_root_lazy(key, || Some(view.clone()))
    }

    pub(super) fn cpu_template(&self, view: &SlotView) -> Option<CpuTemplate> {
        let templates = self.published_heap.as_ref()?.templates.as_ref()?;
        let allocation = templates.slots.view_slot()?;
        let handle = templates.handle(allocation.index());
        self.write_descriptor(handle, view).ok()?;
        Some(CpuTemplate { _allocation: allocation, _heap: templates.heap.clone(), handle })
    }

    pub(super) fn persistent_view_from_template(
        &self, template: &CpuTemplate, view: &SlotView, metadata: (MetaRecord, u32, u64),
    ) -> Option<Arc<PersistentView>> {
        let heap = self.published_heap.as_ref()?;
        let Some(allocation) = heap.slots.view_slot() else {
            self.snapshot_exhausted.fetch_add(1, Relaxed);
            return None;
        };
        let slot = allocation.index();
        let owner = Arc::new(PersistentView {
            allocation, visible: heap.views.clone(), _backing: view.backing.clone(),
        });
        #[cfg(feature = "diagnostics")]
        if crate::asked_for!("VICTORY_NATIVE_SHADOW") {
            super::publication::audit_producer_copy(&owner, view.copy_ticket);
        }
        crate::host::settle_for(&self.device);
        // SAFETY: `template.handle` is a live non-shader-visible descriptor pinned by
        // `&CpuTemplate`, and `heap.views.view(slot)` is exclusively owned by this thread.
        unsafe {
            self.device.CopyDescriptorsSimple(
                1, heap.views.view(slot), template.handle, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            );
        }
        heap.views.side.put(slot, metadata.0, metadata.1, metadata.2);
        Some(owner)
    }

    pub(super) fn persistent_view(&self, view: &SlotView, metadata: (MetaRecord, u32, u64)) -> Option<Arc<PersistentView>> {
        let heap = self.published_heap.as_ref()?;
        let Some(allocation) = heap.slots.view_slot() else {
            self.snapshot_exhausted.fetch_add(1, Relaxed);
            return None;
        };
        let slot = allocation.index();
        let owner = Arc::new(PersistentView {
            allocation, visible: heap.views.clone(), _backing: view.backing.clone(),
        });
        #[cfg(feature = "diagnostics")]
        if crate::asked_for!("VICTORY_NATIVE_SHADOW") {
            super::publication::audit_producer_copy(&owner, view.copy_ticket);
        }
        crate::host::settle_for(&self.device);
        self.write_descriptor(heap.views.view(slot), view).ok()?;
        heap.views.side.put(slot, metadata.0, metadata.1, metadata.2);
        Some(owner)
    }

    /// Consume slots in table order. On exhaustion or an incompatible view
    /// the caller can still finish collecting leases from the remaining slots.
    pub(super) fn publish_indices<'a>(
        &self, slots: &mut impl ExactSizeIterator<Item = &'a super::publication::CaptureEntry>,
    ) -> Option<IndexSpan> {
        let heap = self.published_heap.as_ref()?;
        let len = u32::try_from(slots.len()).ok()?;
        #[cfg(feature = "diagnostics")]
        let allocate = super::profile::Stage::SlabAllocate.sample();
        let Some(allocation) = heap.indices.allocate(len) else {
            self.snapshot_exhausted.fetch_add(1, Relaxed);
            return None;
        };
        #[cfg(feature = "diagnostics")]
        drop(allocate);
        #[cfg(feature = "diagnostics")]
        let _fill = super::profile::Stage::SlabFill.sample();
        let offset = (NATIVE_INDEX_BASE + allocation.first() * 4) as usize;
        let mut chunk = [0u32; 64];
        let mut base = 0usize;
        while slots.len() != 0 {
            let n = slots.len().min(chunk.len());
            for (dst, captured) in chunk[..n].iter_mut().zip(&mut *slots) {
                *dst = if captured.is_empty() {
                    NULL_SLOT
                } else {
                    captured.persistent().filter(|view| view.belongs_to(&heap.views))?.slot()
                };
            }
            heap.views.side.meta.write_u32_slice(offset + base * 4, &chunk[..n]);
            base += n;
        }
        Some(IndexSpan { allocation, visible: heap.views.clone() })
    }
}

/// Slots of one snapshot table in the arena; dropped when the last list and cache entry using
/// it are gone, after which its chunk can be retired.
pub struct TableAlloc {
    heap: Arc<NativeHeap>,
    visible: Arc<Visible>,
    storage: TableStorage,
    /// First slot (the table base: descriptor handle [`NativeHeap::gpu_handle`], user data
    /// `32 * first`).
    pub first: u32,
    pub len: u32,
    /// Frame it was made in.
    pub frame: u64,
    copy_ticket: u64,
    _owners: TableOwners,
}

enum TableOwners {
    Resources { _backings: Vec<Arc<TrackedResource>> },
}

enum TableStorage {
    Chunk { version: usize, chunk: u32 },
    Range { _allocation: Allocation },
    Ring { _allocation: Arc<Allocation> },
    Slot { _slot: ViewSlot },
}

impl TableAlloc {
    pub fn gpu_handle(&self) -> u64 {
        self.visible.gpu_handle(self.first)
    }

    pub fn copy_ticket(&self) -> u64 {
        self.copy_ticket
    }
}

impl Drop for TableAlloc {
    fn drop(&mut self) {
        if let TableStorage::Chunk { version, chunk } = self.storage {
            self.heap.release_table(version, chunk);
        }
    }
}
