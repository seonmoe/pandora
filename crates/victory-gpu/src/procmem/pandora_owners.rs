//! Live D3D12 allocation capacity by owner. Count physical heaps once, even
//! when placed resources alias them, and keep the charge until the last COM
//! reference goes. DXGI reports usage by segment, which can differ from our
//! allocation capacity because of residency, page rounding and driver work.

use super::{HEAP_BLOCKS, SECTION_MEMORY, TITLE_VIRTUAL};
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use windows::Win32::Graphics::Direct3D::ID3DDestructionNotifier;
use windows::Win32::Graphics::Direct3D12::ID3D12Object;
use windows::core::Interface;

#[derive(Clone, Copy)]
pub(crate) enum GpuOwner {
    H2,
    SharedNativeBar,
    SharedNativeWb,
    SharedNativeWc,
    Tr,
    TrPrivate,
    PageTiles,
    LevelTiles,
    TexturePool,
    Textures,
    DepthTwins,
    LocalBuffers,
    BarBuffers,
    SharedBuffers,
    SharedPool,
    Upload,
    UploadPool,
    WbUpload,
    Readback,
    TileUpload,
    TileLinear,
    /// Also counted as shared capacity. This identifies the buffer's use.
    Landing,
    EngineImages,
    EngineGeometry,
    EngineStaging,
    NativeTableBar,
    NativeTableUpload,
    NativeGraphicsWb,
    NativeGraphicsWc,
    NativeUav,
    NativeAs,
    NativeRtGeometry,
    NativeRtScratch,
}

const OWNERS: usize = GpuOwner::NativeRtScratch as usize + 1;

static BYTES: [AtomicU64; OWNERS] = [const { AtomicU64::new(0) }; OWNERS];
static MISSED: AtomicU64 = AtomicU64::new(0);

/// Exact live spans inside the RT pools. Count their bytes separately
/// from the COM-backed capacity, which includes placement and reuse slack.
#[derive(Clone, Copy)]
pub(crate) enum RtPayload {
    Blas,
    Tlas,
    Index,
    Position,
    Instances,
    SceneMetadata,
    GeometryTable,
    Transform,
}

static RT_PAYLOAD: [AtomicU64; RtPayload::Transform as usize + 1] = [const { AtomicU64::new(0) }; RtPayload::Transform as usize + 1];

pub(crate) struct Payload {
    kind: RtPayload,
    bytes: u64,
}

impl Payload {
    pub(crate) fn new(kind: RtPayload, bytes: u64) -> Self {
        RT_PAYLOAD[kind as usize].fetch_add(bytes, Relaxed);
        Self { kind, bytes }
    }
}

impl Drop for Payload {
    fn drop(&mut self) {
        RT_PAYLOAD[self.kind as usize].fetch_sub(self.bytes, Relaxed);
    }
}
pub(crate) static LANDING_RELEASED: AtomicU64 = AtomicU64::new(0);

/// The live allocations by their bytes (in multiples of 64 KiB, as Windows
/// lays out the memory behind one) and owner: [`census`] finds the memory
/// behind the larger ones by its size.
static SIZES: Mutex<BTreeMap<u64, [u32; OWNERS]>> = Mutex::new(BTreeMap::new());

fn sizes() -> std::sync::MutexGuard<'static, BTreeMap<u64, [u32; OWNERS]>> {
    SIZES.lock().unwrap_or_else(|e| e.into_inner())
}

/// The size [`SIZES`] keeps an allocation of `bytes` under. `None`: not kept
/// (the title's GPU_UPLOAD heap is found by its mapping, and a landing
/// buffer is counted as a shared buffer already).
fn size_key(owner: GpuOwner, bytes: u64) -> Option<u64> {
    (!matches!(owner, GpuOwner::H2 | GpuOwner::Landing | GpuOwner::NativeGraphicsWb | GpuOwner::NativeGraphicsWc)).then(|| bytes.next_multiple_of(64 << 10))
}

struct Charge {
    owner: GpuOwner,
    bytes: u64,
}

impl Drop for Charge {
    fn drop(&mut self) {
        BYTES[self.owner as usize].fetch_sub(self.bytes, Relaxed);
        if let Some(key) = size_key(self.owner, self.bytes) {
            let mut sizes = sizes();
            if let Some(counts) = sizes.get_mut(&key) {
                counts[self.owner as usize] = counts[self.owner as usize].saturating_sub(1);
                if counts.iter().all(|&n| n == 0) {
                    sizes.remove(&key);
                }
            }
        }
    }
}

unsafe extern "system" fn destroyed(data: *mut c_void) {
    // SAFETY: this callback owns the box passed at registration, called once.
    drop(unsafe { Box::from_raw(data.cast::<Charge>()) });
}

pub(crate) fn track(object: &ID3D12Object, owner: GpuOwner, bytes: u64) {
    if bytes == 0 || bytes == u64::MAX {
        return;
    }
    let Ok(notifier) = object.cast::<ID3DDestructionNotifier>() else {
        MISSED.fetch_add(1, Relaxed);
        return;
    };
    BYTES[owner as usize].fetch_add(bytes, Relaxed);
    if let Some(key) = size_key(owner, bytes) {
        sizes().entry(key).or_insert([0; OWNERS])[owner as usize] += 1;
    }
    let charge = Box::into_raw(Box::new(Charge { owner, bytes }));
    // SAFETY: the live local COM reference prevents destruction during
    // registration. The callback owns the charge only on success.
    if unsafe { notifier.RegisterDestructionCallback(Some(destroyed), charge.cast()) }.is_err() {
        // SAFETY: registration failed, so we still own the box.
        drop(unsafe { Box::from_raw(charge) });
        MISSED.fetch_add(1, Relaxed);
    }
}

pub(crate) fn buffer(object: &ID3D12Object, owner: GpuOwner, bytes: u64) {
    use windows::Win32::Graphics::Direct3D12::D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT;
    if let Some(size) = bytes.max(1).checked_next_multiple_of(u64::from(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT)) {
        track(object, owner, size);
    }
}

pub(crate) fn log(private: u64, video: Option<[u64; 4]>, rust: u64, views: u64) {
    let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    let [section_reserved, section_committed, section_file] = SECTION_MEMORY.each_ref().map(|n| n.load(Relaxed));
    let title = TITLE_VIRTUAL.load(Relaxed);
    let mirror = crate::shadow::PRIVATE_CPU_BYTES.load(Relaxed);
    let [_, containers, _, translations, library, ..] = crate::pipeline::kept();
    tracing::info!(
        private_mb = mb(private), title_virtual_mb = mb(title), rust_live_mb = mb(rust),
        rust_descriptor_views_mb = mb(views),
        rust_descriptor_heap_arrays_mb = mb(crate::descriptor::host::CPU_HEAP_BYTES.load(Relaxed)),
        rust_published_tables_mb = mb(crate::pandora_desc_publish::CPU_TABLE_BYTES.load(Relaxed)),
        rust_shader_containers_mb = mb(containers),
        rust_translations_mb = mb(translations), rust_xmem_blocks_mb = mb(HEAP_BLOCKS[1].load(Relaxed)),
        private_shadow_mirrors_mb = mb(mirror),
        private_unattributed_mb = mb(private.saturating_sub(title + rust + mirror)),
        physical_sections_reserved_mb = mb(section_reserved), physical_sections_pagefile_mb = mb(section_committed),
        physical_sections_disk_mb = mb(section_file), pipeline_library_file_mb = mb(library),
        "memory owners: process private commit and section backing"
    );

    use GpuOwner::*;
    let bytes = BYTES.each_ref().map(|n| n.load(Relaxed));
    let b = |owner: GpuOwner| bytes[owner as usize];
    let bar = b(H2) + b(SharedNativeBar) + b(BarBuffers) + b(NativeTableBar);
    let aliased = crate::alias_rt::allocated_bytes();
    let local = bar + aliased + b(Tr) + b(TrPrivate) + b(Textures) + b(TexturePool)
        + b(DepthTwins) + b(PageTiles) + b(LevelTiles) + b(LocalBuffers) + b(TileLinear)
        + b(EngineImages) + b(EngineGeometry) + b(NativeUav) + b(NativeAs) + b(NativeRtGeometry) + b(NativeRtScratch);
    let nonlocal = b(SharedNativeWb) + b(SharedNativeWc) + b(SharedBuffers) + b(SharedPool)
        + b(Upload) + b(UploadPool) + b(WbUpload) + b(Readback) + b(TileUpload)
        + b(EngineStaging) + b(NativeTableUpload) + b(NativeGraphicsWb) + b(NativeGraphicsWc);
    let [_, local_used, _, nonlocal_used] = video.unwrap_or_default();
    let gap = |used: u64, tracked: u64| mb(used) - mb(tracked);
    tracing::info!(
        dxgi_available = video.is_some(), dxgi_local_mb = mb(local_used), tracked_local_mb = mb(local),
        local_gap_mb = gap(local_used, local), h2_bar_mb = mb(b(H2)), shared_native_bar_mb = mb(b(SharedNativeBar)),
        other_bar_mb = mb(b(BarBuffers)), tr_mb = mb(b(Tr)), tr_private_mb = mb(b(TrPrivate)),
        page_tiles_mb = mb(b(PageTiles)), level_tiles_mb = mb(b(LevelTiles)), aliased_rt_mb = mb(aliased),
        committed_textures_mb = mb(b(Textures)), texture_pool_mb = mb(b(TexturePool)), depth_twins_mb = mb(b(DepthTwins)),
        local_buffers_mb = mb(b(LocalBuffers)), tile_conversion_linear_mb = mb(b(TileLinear)),
        engine_images_mb = mb(b(EngineImages)), engine_geometry_mb = mb(b(EngineGeometry)),
        native_tables_bar_mb = mb(b(NativeTableBar)),
        native_uav_mb = mb(b(NativeUav)), native_as_mb = mb(b(NativeAs)),
        native_rt_conversion_mb = mb(b(NativeRtGeometry)), native_rt_scratch_mb = mb(b(NativeRtScratch)),
        local_shadow_span_mb = mb(crate::shadow::local_copy_bytes()),
        "memory owners: local GPU allocation capacity"
    );
    let [blas, tlas, indices, positions, instances, scene_metadata, geometry_tables, transforms] =
        RT_PAYLOAD.each_ref().map(|value| mb(value.load(Relaxed)));
    tracing::info!(
        blas, tlas, indices, positions, instances, scene_metadata, geometry_tables, transforms,
        "memory owners: native RT live payload in MiB"
    );
    crate::pandora_engine_alloc::log_rt();
    let alive = &crate::host::ALIVE;
    let staging_saved = crate::texture::NATIVE_STAGING_SAVED.each_ref().map(|n| mb(n.load(Relaxed)));
    tracing::info!(
        dxgi_available = video.is_some(), dxgi_nonlocal_mb = mb(nonlocal_used), tracked_nonlocal_mb = mb(nonlocal),
        nonlocal_gap_mb = gap(nonlocal_used, nonlocal), notifier_misses = MISSED.load(Relaxed),
        shared_native_wb_mb = mb(b(SharedNativeWb)), shared_native_wc_mb = mb(b(SharedNativeWc)),
        shared_buffers_wb_mb = mb(b(SharedBuffers)), shared_pool_wb_mb = mb(b(SharedPool)),
        upload_wc_mb = mb(b(Upload)), upload_pool_wc_mb = mb(b(UploadPool)), upload_wb_mb = mb(b(WbUpload)),
        readback_mb = mb(b(Readback)), tile_conversion_upload_mb = mb(b(TileUpload)),
        engine_staging_mb = mb(b(EngineStaging)), native_tables_upload_mb = mb(b(NativeTableUpload)),
        native_graphics_wb_mb = mb(b(NativeGraphicsWb)), native_graphics_wc_mb = mb(b(NativeGraphicsWc)),
        staging_payload_mb = mb(crate::texture::live_staging_bytes()), scratch_mb = mb(alive[2].load(Relaxed)),
        spare_scratch_mb = mb(alive[4].load(Relaxed)), list_upload_payload_mb = mb(alive[7].load(Relaxed)),
        legacy_system_shadow_span_mb = mb(crate::shadow::system_copy_span()),
        shared_landing_capacity_mb = mb(b(Landing)),
        "memory owners: non-local GPU allocation capacity"
    );
    // A host list is a command allocator and a list of the host's (and, once
    // it needed one, the same again for its prelude). On the RTX 5090 a pair
    // costs 0.77 MB of the process's commit when the allocator first
    // records: 0.48 MB of the process heap and 0.27 MB of command memory
    // shared with the card (`tests::what_d3d12_objects_cost_in_private_commit`).
    tracing::info!(
        host_lists_alive = alive[0].load(Relaxed), preludes_alive = crate::host::PRELUDES_ALIVE.load(Relaxed),
        idle_in_the_pool = crate::list::idle().0,
        never_reset = crate::host::LISTS[3].load(Relaxed), made = crate::host::LISTS[0].load(Relaxed),
        "memory owners: host command lists"
    );
    let ([textures, small, staging, staging_kept, uploads, shared], held) = crate::pool::usage();
    tracing::info!(
        texture_blocks_mb = mb(textures[0]), texture_blocks_taken_mb = mb(textures[1]),
        small_texture_blocks_mb = mb(small[0]), small_texture_blocks_taken_mb = mb(small[1]),
        textures_held_mb = mb(held),
        list_staging_blocks_mb = mb(staging[0]), list_staging_blocks_taken_mb = mb(staging[1]),
        list_staging_blocks_made = crate::pool::staging_blocks_made()[0],
        kept_staging_blocks_mb = mb(staging_kept[0]), kept_staging_blocks_taken_mb = mb(staging_kept[1]),
        kept_staging_blocks_made = crate::pool::staging_blocks_made()[1],
        staging_payload_mb = mb(crate::texture::live_staging_bytes()),
        upload_blocks_mb = mb(uploads[0]), upload_blocks_taken_mb = mb(uploads[1]),
        shared_blocks_mb = mb(shared[0]), shared_blocks_taken_mb = mb(shared[1]),
        "memory owners: blocks of 64 MiB, capacity and what is taken of it"
    );
    tracing::info!(
        cached_staging_detached_mb = staging_saved[0], staging_compacted_mb = staging_saved[1],
        tiled_raw_upload_omitted_mb = staging_saved[2], native_table_padding_avoided_mb = staging_saved[3],
        scratch_released_mb = mb(crate::host::NATIVE_SCRATCH_RELEASED.load(Relaxed)),
        landing_capacity_released_mb = mb(LANDING_RELEASED.load(Relaxed)),
        "memory owners: native savings since startup"
    );
}

// The process's private commit by who made each allocation.
//
// The line above takes the system's count of private bytes and what the
// title and our own code say they hold; the rest was "unattributed"
// (26,192 of 30,510 MB in run N290-I18D). [`census`] sorts every private
// allocation of the address space instead, as `copystat`'s memory map walks
// them, by what its address says of its maker:
//
// - the title's: its base is in the runtime's ledger of `XMemVirtualAlloc`
//   commits ([`super::title_ledger`]);
// - a segment of a Windows heap: its header names the heap ([`heap_of`]);
//   the process heap holds our blocks, the title's `HeapAlloc`s and the
//   driver's and graphics runtime's alike;
// - a block of ours too large for a heap segment (`copystat`'s allocator
//   keeps their addresses);
// - the CPU mapping of the title's GPU_UPLOAD heap;
// - the memory behind a D3D12 allocation: Windows keeps the pages every
//   heap and committed resource may be paged out to in the process's own
//   address space and charges them to its commit, the card's own memory as
//   well as upload memory (write-combined: 17.6 GB of the 24.6 GB "others"
//   of N290-I18D's memory map, in the sizes of our heaps). The larger ones
//   are an allocation each, of the heap's size: matched to our allocations
//   by that ([`SIZES`]). The smaller ones share ranges of 32 MiB, and the
//   driver's own are among them: "write-combined, not matched";
// - a thread's stack (a guard page in it);
// - arenas of ours that are write-watched and not the title's.
// What is left is listed by size and protection.

/// One region of an address-space walk, as `copystat`'s memory map makes
/// them: allocation base, start, bytes, committed, type, protection.
pub(crate) type Walked = (usize, usize, usize, bool, u32, u32);

const MEM_PRIVATE: u32 = 0x2_0000;
const PAGE_GUARD: u32 = 0x100;
const PAGE_WRITECOMBINE: u32 = 0x400;

/// Who made a private allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Maker {
    Title,
    Heap,
    OwnLarge,
    Gpu,
    WriteCombined,
    Stack,
    Watched,
    Other,
}

const MAKERS: usize = Maker::Other as usize + 1;

/// A private allocation of the walk.
#[derive(Clone, Copy, Debug, Default)]
struct Allocation {
    /// All of it, reserved parts too.
    whole: u64,
    /// Committed, without what shows the title's GPU_UPLOAD heap.
    committed: u64,
    /// The first committed region and its protection.
    first: usize,
    protect: u32,
    write_combined: bool,
    guard: bool,
}

/// What the walk cannot see.
struct Known<'a> {
    /// The title's `XMemVirtualAlloc` allocations by base.
    title: &'a HashMap<usize, u64>,
    /// Our blocks too large for a heap segment: address and bytes.
    large: &'a [(usize, usize)],
    /// [`SIZES`].
    sizes: &'a BTreeMap<u64, [u32; OWNERS]>,
}

/// [`census`]'s sums. Counts are allocations, bytes are committed.
#[derive(Debug)]
struct Sorted {
    makers: [(u64, u64); MAKERS],
    /// The CPU mapping of the title's GPU_UPLOAD heaps.
    gpu_upload: u64,
    /// Segments and bytes by heap.
    heaps: BTreeMap<usize, (u64, u64)>,
    /// Memory behind our D3D12 allocations, by owner.
    gpu: [(u64, u64); OWNERS],
    /// Write-combined and matched to none, and the others the makers do not
    /// name: by whole size and protection.
    write_combined: HashMap<(u64, u32), (u64, u64)>,
    other: HashMap<(u64, u32), (u64, u64)>,
    /// The largest of the others: base, committed, whole, protection.
    biggest: Vec<(usize, u64, u64, u32)>,
}

impl Default for Sorted {
    fn default() -> Self {
        Self {
            gpu_upload: 0,
            makers: [(0, 0); MAKERS],
            gpu: [(0, 0); OWNERS],
            heaps: BTreeMap::new(),
            write_combined: HashMap::new(),
            other: HashMap::new(),
            biggest: Vec::new(),
        }
    }
}

impl Sorted {
    fn private(&self) -> u64 {
        self.gpu_upload + self.makers.iter().map(|m| m.1).sum::<u64>()
    }
}

/// Whether allocations of `owner` are kept in [`SIZES`] ([`size_key`]).
fn size_key_of(owner: usize) -> bool {
    use GpuOwner::*;
    [H2, Landing, NativeGraphicsWb, NativeGraphicsWc].iter().all(|&o| o as usize != owner)
}

/// Whether the memory behind an allocation of `owner` is cached (the
/// write-back heaps and read-back buffers); the others are write-combined.
fn cached(owner: usize) -> bool {
    use GpuOwner::*;
    [SharedNativeWb, SharedBuffers, SharedPool, WbUpload, Readback, Landing].iter().any(|&o| o as usize == owner)
}

/// Sorts the private allocations of `regions` by maker. `heap_of`: the heap
/// an allocation is a segment of; `watched`: whether memory is
/// write-watched; `pandora_unified`: the bytes of a range that show the title's
/// GPU_UPLOAD heap.
fn sort(
    regions: &[Walked],
    known: &Known,
    heap_of: impl Fn(usize) -> Option<usize>,
    watched: impl Fn(usize) -> bool,
    unified: impl Fn(usize, usize) -> u64,
) -> Sorted {
    let mut sorted = Sorted::default();
    let mut allocations: BTreeMap<usize, Allocation> = BTreeMap::new();
    for &(base, start, len, committed, kind, protect) in regions {
        if kind != MEM_PRIVATE {
            continue;
        }
        let a = allocations.entry(base).or_default();
        a.whole += len as u64;
        if committed {
            let shown = unified(start, len);
            sorted.gpu_upload += shown;
            a.committed += len as u64 - shown;
            if a.first == 0 {
                (a.first, a.protect) = (start, protect);
            }
            a.write_combined |= protect & PAGE_WRITECOMBINE != 0;
            a.guard |= protect & PAGE_GUARD != 0;
        }
    }
    let mut large: Vec<usize> = known
        .large
        .iter()
        .filter_map(|&(at, _)| {
            let (&base, a) = allocations.range(..=at).next_back()?;
            (at < base + a.whole as usize).then_some(base)
        })
        .collect();
    large.sort_unstable();
    // What is left of each size's allocations of ours to match, cached ones apart.
    let mut left: HashMap<(u64, bool), Vec<(usize, u32)>> = HashMap::new();
    for (&size, counts) in known.sizes {
        for (owner, &n) in counts.iter().enumerate().filter(|c| *c.1 > 0) {
            left.entry((size, cached(owner))).or_default().push((owner, n));
        }
    }
    for (&base, a) in allocations.iter().filter(|a| a.1.committed > 0) {
        let group = (a.whole, a.protect);
        let maker = if known.title.contains_key(&base) {
            Maker::Title
        } else if let Some(heap) = heap_of(base) {
            let h = sorted.heaps.entry(heap).or_default();
            *h = (h.0 + 1, h.1 + a.committed);
            Maker::Heap
        } else if large.binary_search(&base).is_ok() {
            Maker::OwnLarge
        } else if a.guard {
            Maker::Stack
        } else if let Some(owner) = left.get_mut(&(a.whole, !a.write_combined)).and_then(|owners| {
            let (owner, n) = owners.iter_mut().find(|o| o.1 > 0)?;
            *n -= 1;
            Some(*owner)
        }) {
            sorted.gpu[owner] = (sorted.gpu[owner].0 + 1, sorted.gpu[owner].1 + a.committed);
            Maker::Gpu
        } else if a.write_combined {
            let g = sorted.write_combined.entry(group).or_default();
            *g = (g.0 + 1, g.1 + a.committed);
            Maker::WriteCombined
        } else if watched(a.first) {
            Maker::Watched
        } else {
            let g = sorted.other.entry(group).or_default();
            *g = (g.0 + 1, g.1 + a.committed);
            sorted.biggest.push((base, a.committed, a.whole, a.protect));
            Maker::Other
        };
        let m = &mut sorted.makers[maker as usize];
        *m = (m.0 + 1, m.1 + a.committed);
    }
    sorted.biggest.sort_by_key(|b| std::cmp::Reverse(b.1));
    sorted.biggest.truncate(8);
    sorted
}

/// The heap a private allocation at `base` is a segment of: a segment of a
/// Windows heap begins with a header that has the mark 0xffeeffee at 0x10
/// and the heap's address (its handle) at 0x28. Read through the kernel:
/// the allocation may go while we look.
fn heap_of(base: usize) -> Option<usize> {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut header = [0u8; 0x30];
    let mut read = 0usize;
    // SAFETY: a copy into our own buffer of its size; fails on memory that
    // is not there.
    let ok = unsafe { ReadProcessMemory(GetCurrentProcess(), base as *const c_void, header.as_mut_ptr().cast(), header.len(), &mut read) };
    if ok == 0 || read != header.len() {
        return None;
    }
    let mark = u32::from_le_bytes(header[0x10..0x14].try_into().ok()?);
    let heap = u64::from_le_bytes(header[0x28..0x30].try_into().ok()?) as usize;
    (mark == 0xffee_ffee && heap != 0).then_some(heap)
}

/// Whether the page at `at` is write-watched.
fn watched(at: usize) -> bool {
    use windows_sys::Win32::System::Memory::GetWriteWatch;
    let mut address = std::ptr::null_mut();
    let mut count = 1usize;
    let mut granularity = 0u32;
    // SAFETY: a read of one page's state, without a reset (flags 0); fails
    // on memory that is not write-watched.
    unsafe { GetWriteWatch(0, at as *const c_void, 4096, &mut address, &mut count, &mut granularity) == 0 }
}

/// What a heap holds in blocks and has committed (`HeapSummary`, which
/// takes the heap's lock for its walk: asked with `VICTORY_PROCESS_HEAPS=1`).
fn heap_summary(heap: usize) -> Option<(u64, u64)> {
    use windows_sys::Win32::System::Memory::{HEAP_SUMMARY, HeapSummary};
    // SAFETY: plain data the call fills in, for a heap of this process.
    unsafe {
        let mut s: HEAP_SUMMARY = std::mem::zeroed();
        s.cb = size_of::<HEAP_SUMMARY>() as u32;
        (HeapSummary(heap as _, 0, &mut s) != 0).then_some((s.cbAllocated as u64, s.cbCommitted as u64))
    }
}

/// The blocks of `heap` in use by size: for each power of two the blocks
/// under it (and not under the one before) and their bytes. A walk of every
/// block under the heap's lock, which every thread that allocates waits
/// for: asked with `VICTORY_PROCESS_HEAPS=2`, once in a run.
fn heap_blocks(heap: usize) -> Option<[(u64, u64); 33]> {
    use windows_sys::Win32::System::Memory::{HeapLock, HeapUnlock, HeapWalk, PROCESS_HEAP_ENTRY};
    const BUSY: u16 = 4;
    let mut by = [(0u64, 0u64); 33];
    // SAFETY: a heap of this process, locked for the walk; the entry is the
    // walk's own state, zeroed for its first step. Nothing here allocates.
    unsafe {
        if HeapLock(heap as _) == 0 {
            return None;
        }
        let mut entry: PROCESS_HEAP_ENTRY = std::mem::zeroed();
        while HeapWalk(heap as _, &mut entry) != 0 {
            if entry.wFlags & BUSY != 0 {
                let class = (u32::BITS - entry.cbData.leading_zeros()) as usize;
                by[class] = (by[class].0 + 1, by[class].1 + u64::from(entry.cbData));
            }
        }
        HeapUnlock(heap as _);
    }
    Some(by)
}

/// The groups of `by` (whole size, protection: allocations, committed
/// bytes), the `most` largest first.
fn groups(by: &HashMap<(u64, u32), (u64, u64)>, most: usize) -> String {
    let mut all: Vec<_> = by.iter().collect();
    all.sort_by_key(|g| (std::cmp::Reverse(g.1.1), g.0.0, g.0.1));
    let text: Vec<String> = all
        .iter()
        .take(most)
        .map(|&(&(size, protect), &(n, bytes))| {
            format!("{n} of {:.2} MB protection {protect:#x}: {} MB", size as f64 / (1 << 20) as f64, bytes >> 20)
        })
        .collect();
    if text.is_empty() { "none".into() } else { format!("{} (the {} largest of {} groups)", text.join("; "), text.len(), all.len()) }
}

const OWNER_NAMES: [&str; OWNERS] = [
    "h2", "shared_native_bar", "shared_native_wb", "shared_native_wc", "tr", "tr_private", "page_tiles", "level_tiles",
    "texture_pool", "committed_textures", "depth_twins", "local_buffers", "bar_buffers", "shared_buffers_wb",
    "shared_pool_wb", "upload_wc", "upload_pool_wc", "upload_wb", "readback", "tile_conversion_upload",
    "tile_conversion_linear", "landing", "engine_images", "engine_geometry", "engine_staging",
    "native_tables_bar", "native_tables_upload", "native_graphics_wb", "native_graphics_wc",
    "native_uav", "native_as", "native_rt_geometry", "native_rt_scratch",
];

/// Logs the process's private commit by maker, from the memory map's walk
/// (`regions`). `own`: our blocks alive by size (under 4 KiB, to 64 KiB, to
/// 1 MiB, larger: bytes, then blocks; those under 1 MiB lie in heap
/// segments); `large`: our larger blocks.
pub(crate) fn census(regions: &[Walked], private: u64, own: [u64; 8], large: &[(usize, usize)]) {
    static CENSUSES: AtomicU64 = AtomicU64::new(0);
    let nth = CENSUSES.fetch_add(1, Relaxed) + 1;
    let own_small: u64 = own[..3].iter().sum();
    let started = std::time::Instant::now();
    let title = super::title_ledger_now();
    let sizes = sizes().clone();
    let known = Known { title: &title, large, sizes: &sizes };
    let sorted = sort(regions, &known, heap_of, watched, crate::pandora_unified::overlap_bytes);
    let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
    let of = |maker: Maker| sorted.makers[maker as usize];
    let found = sorted.private();
    tracing::info!(
        private_mb = mb(private), found_by_address_mb = mb(found), not_found_mb = mb(private) - mb(found),
        title_virtual_mb = mb(of(Maker::Title).1), title_allocations = of(Maker::Title).0,
        title_ledger_mb = mb(title.values().sum::<u64>()),
        heap_segments_mb = mb(of(Maker::Heap).1), heap_segments = of(Maker::Heap).0,
        own_blocks_in_heaps_mb = mb(own_small),
        own_large_blocks_mb = mb(of(Maker::OwnLarge).1), own_large_blocks = of(Maker::OwnLarge).0,
        gpu_upload_mapping_mb = mb(sorted.gpu_upload),
        gpu_backing_matched_mb = mb(of(Maker::Gpu).1), gpu_backing_matched = of(Maker::Gpu).0,
        write_combined_not_matched_mb = mb(of(Maker::WriteCombined).1),
        write_combined_not_matched = of(Maker::WriteCombined).0,
        stacks_mb = mb(of(Maker::Stack).1), stacks = of(Maker::Stack).0,
        watched_arenas_mb = mb(of(Maker::Watched).1), watched_arenas = of(Maker::Watched).0,
        other_mb = mb(of(Maker::Other).1), other = of(Maker::Other).0,
        sort_ms = started.elapsed().as_millis() as u64,
        "memory owners: private commit by the maker of each allocation"
    );
    // What of our allocations the sizes did not match lies in the shared
    // ranges: the rest of those is the driver's and the graphics runtime's
    // own (command memory, descriptor heaps, what the upscaler holds).
    let tracked = BYTES.each_ref().map(|n| n.load(Relaxed));
    let in_shared_ranges = |cached_ones: bool| -> u64 {
        (0..OWNERS)
            .filter(|&o| cached(o) == cached_ones && size_key_of(o))
            .map(|o| tracked[o].saturating_sub(sorted.gpu[o].1))
            .sum()
    };
    tracing::info!(
        ours_write_combined_not_matched_mb = mb(in_shared_ranges(false)),
        not_ours_write_combined_mb = mb(of(Maker::WriteCombined).1) - mb(in_shared_ranges(false)),
        ours_cached_not_matched_mb = mb(in_shared_ranges(true)),
        "memory owners: D3D12 allocations of ours too small to match by size, and what is left of the write-combined \
         memory not matched: the driver's and the graphics runtime's own"
    );
    // The process heap first, then the others by what they hold.
    // SAFETY: a plain query.
    let process = unsafe { windows_sys::Win32::System::Memory::GetProcessHeap() } as usize;
    let asked = std::env::var("VICTORY_PROCESS_HEAPS").ok();
    let summaries = asked.as_deref().is_some_and(|v| v != "0");
    // Once, when the world is in: the process heap's blocks by size.
    if asked.as_deref() == Some("2") && nth == 2 {
        let began = std::time::Instant::now();
        if let Some(by) = heap_blocks(process) {
            let classes: Vec<String> = (0..by.len())
                .filter(|&c| by[c].1 >= 8 << 20)
                .map(|c| format!("under {} KiB: {} blocks {} MB", (1u64 << c) >> 10, by[c].0, by[c].1 >> 20))
                .collect();
            let (blocks, bytes) = by.iter().fold((0, 0), |sum, b| (sum.0 + b.0, sum.1 + b.1));
            tracing::info!(
                blocks, mb = mb(bytes), walk_ms = began.elapsed().as_millis() as u64,
                ours_under_4k_mb = mb(own[0]), ours_under_4k = own[4], ours_to_64k_mb = mb(own[1]), ours_to_64k = own[5],
                ours_to_1m_mb = mb(own[2]), ours_to_1m = own[6], ours_larger_mb = mb(own[3]), ours_larger = own[7],
                "memory owners: the process heap's blocks in use by size (each class from half its bound; the classes \
                 of 8 MB and more): {}",
                classes.join("; ")
            );
        }
    }
    let names = super::heap_names_now();
    let mut heaps: Vec<(&usize, &(u64, u64))> = sorted.heaps.iter().collect();
    heaps.sort_by_key(|h| (*h.0 != process, std::cmp::Reverse(h.1.1)));
    let heaps: Vec<String> = heaps
        .iter()
        .take(12)
        .map(|&(&heap, &(segments, bytes))| {
            let whose = match names.get(&heap) {
                _ if heap == process => " (the process heap: our blocks, the title's, the driver's)".to_owned(),
                Some(name) => format!(" (the title's, \"{name}\")"),
                None => String::new(),
            };
            let summary = summaries.then(|| heap_summary(heap)).flatten().map_or(String::new(), |(blocks, committed)| {
                format!(", {} MB in blocks of {} MB committed", blocks >> 20, committed >> 20)
            });
            format!("{heap:#x}{whose}: {segments} segments {} MB{summary}", bytes >> 20)
        })
        .collect();
    tracing::info!(
        heaps = sorted.heaps.len(),
        "memory owners: heap segments by heap (VICTORY_PROCESS_HEAPS=1: with what each holds in blocks): {}",
        if heaps.is_empty() { "none".to_owned() } else { heaps.join("; ") }
    );
    let matched: Vec<String> = (0..OWNERS)
        .filter(|&o| sorted.gpu[o].0 > 0)
        .map(|o| format!("{} {} allocations {} MB", OWNER_NAMES[o], sorted.gpu[o].0, sorted.gpu[o].1 >> 20))
        .collect();
    tracing::info!(
        "memory owners: memory behind D3D12 allocations, matched by size: {}; write-combined and not matched (smaller \
         allocations in shared ranges, the driver's own): {}",
        if matched.is_empty() { "none".to_owned() } else { matched.join("; ") },
        groups(&sorted.write_combined, 10)
    );
    let biggest: Vec<String> = sorted
        .biggest
        .iter()
        .map(|&(base, bytes, whole, protect)| format!("{base:#x}: {} of {} MB, protection {protect:#x}", bytes >> 20, whole >> 20))
        .collect();
    tracing::info!(
        "memory owners: other private allocations: {}; the biggest: {}",
        groups(&sorted.other, 12),
        if biggest.is_empty() { "none".to_owned() } else { biggest.join("; ") }
    );
}

#[cfg(test)]
mod census_tests {
    use super::*;

    const MIB: usize = 1 << 20;
    const RW: u32 = 4;

    fn private(base: usize, start: usize, len: usize, committed: bool, protect: u32) -> Walked {
        (base, start, len, committed, MEM_PRIVATE, protect)
    }

    /// Every private allocation goes to one maker, and the makers' bytes
    /// are the committed private bytes of the walk.
    #[test]
    fn private_allocations_are_sorted_by_maker() {
        let regions = [
            // The title's, part of it reserved only.
            private(0x1000_0000, 0x1000_0000, 4 * MIB, true, RW),
            private(0x1000_0000, 0x1040_0000, 4 * MIB, false, 0),
            // Two heap segments of one heap, a third of another.
            private(0x2000_0000, 0x2000_0000, 15 * MIB, true, RW),
            private(0x3000_0000, 0x3000_0000, 10 * MIB, true, RW),
            private(0x3100_0000, 0x3100_0000, MIB, true, RW),
            // A large block of ours.
            private(0x4000_0000, 0x4000_0000, 3 * MIB, true, RW),
            // The card's memory behind two texture blocks and an upload block
            // of the same size, and a write-back heap of that size.
            private(0x5000_0000, 0x5000_0000, 64 * MIB, true, RW | PAGE_WRITECOMBINE),
            private(0x6000_0000, 0x6000_0000, 64 * MIB, true, RW | PAGE_WRITECOMBINE),
            private(0x7000_0000, 0x7000_0000, 64 * MIB, true, RW | PAGE_WRITECOMBINE),
            private(0x8000_0000, 0x8000_0000, 64 * MIB, true, RW),
            // A fourth write-combined one of that size nobody of ours made,
            // and a shared range half committed.
            private(0x9000_0000, 0x9000_0000, 64 * MIB, true, RW | PAGE_WRITECOMBINE),
            private(0xa000_0000, 0xa000_0000, 16 * MIB, true, RW | PAGE_WRITECOMBINE),
            private(0xa000_0000, 0xa100_0000, 16 * MIB, false, 0),
            // A stack: reserved, guard page, committed.
            private(0xb000_0000, 0xb000_0000, MIB - 0x3000, false, 0),
            private(0xb000_0000, 0xb00f_d000, 0x1000, true, RW | PAGE_GUARD),
            private(0xb000_0000, 0xb00f_e000, 0x2000, true, RW),
            // A write-watched arena, an allocation nobody names, and the
            // title's GPU_UPLOAD mapping.
            private(0xc000_0000, 0xc000_0000, 2 * MIB, true, RW),
            private(0xd000_0000, 0xd000_0000, 5 * MIB, true, RW),
            private(0xe000_0000, 0xe000_0000, 8 * MIB, true, RW | PAGE_WRITECOMBINE),
            // Not private: a view and an image.
            (0xf000_0000, 0xf000_0000, 32 * MIB, true, 0x4_0000, RW),
            (0xf800_0000, 0xf800_0000, MIB, true, 0x100_0000, 2),
        ];
        let title = HashMap::from([(0x1000_0000usize, 4 * MIB as u64)]);
        let mut sizes = BTreeMap::new();
        let mut counts = [0u32; OWNERS];
        counts[GpuOwner::TexturePool as usize] = 2;
        counts[GpuOwner::Upload as usize] = 1;
        counts[GpuOwner::SharedPool as usize] = 1;
        sizes.insert(64 * MIB as u64, counts);
        let large = [(0x4000_0040usize, 3 * MIB - 0x1000)];
        let known = Known { title: &title, large: &large, sizes: &sizes };
        let heap_of = |base: usize| match base {
            0x2000_0000 | 0x3000_0000 => Some(0x2000_0000),
            0x3100_0000 => Some(0x3100_0000),
            _ => None,
        };
        let s = sort(&regions, &known, heap_of, |at| at == 0xc000_0000, |at, len| if at == 0xe000_0000 { len as u64 } else { 0 });
        let of = |maker: Maker| s.makers[maker as usize];
        let mib = |n: usize| (n * MIB) as u64;
        assert_eq!(of(Maker::Title), (1, mib(4)));
        assert_eq!(of(Maker::Heap), (3, mib(26)));
        assert_eq!(s.heaps, BTreeMap::from([(0x2000_0000, (2, mib(25))), (0x3100_0000, (1, mib(1)))]));
        assert_eq!(of(Maker::OwnLarge), (1, mib(3)));
        assert_eq!(of(Maker::Gpu), (4, mib(256)));
        assert_eq!(s.gpu[GpuOwner::TexturePool as usize], (2, mib(128)));
        assert_eq!(s.gpu[GpuOwner::Upload as usize], (1, mib(64)));
        assert_eq!(s.gpu[GpuOwner::SharedPool as usize], (1, mib(64)), "a cached heap is no write-combined one's match");
        assert_eq!(of(Maker::WriteCombined), (2, mib(80)));
        assert_eq!(s.write_combined[&(mib(64), RW | PAGE_WRITECOMBINE)], (1, mib(64)));
        assert_eq!(s.write_combined[&(mib(32), RW | PAGE_WRITECOMBINE)], (1, mib(16)));
        assert_eq!(of(Maker::Stack), (1, 0x3000));
        assert_eq!(of(Maker::Watched), (1, mib(2)));
        assert_eq!(of(Maker::Other), (1, mib(5)));
        assert_eq!(s.biggest, vec![(0xd000_0000, mib(5), mib(5), RW)]);
        assert_eq!(s.gpu_upload, mib(8));
        let committed: u64 = regions.iter().filter(|r| r.3 && r.4 == MEM_PRIVATE).map(|r| r.2 as u64).sum();
        assert_eq!(s.private(), committed, "every committed private byte has a maker");
    }

    /// A heap's blocks in use are counted under the power of two above
    /// their size.
    #[test]
    fn a_heaps_blocks_are_counted_by_size() {
        use windows_sys::Win32::System::Memory::{HeapAlloc, HeapCreate, HeapDestroy, HeapFree};
        // SAFETY: a heap of our own and blocks in it.
        unsafe {
            let heap = HeapCreate(0, 0, 0);
            assert!(!heap.is_null());
            let before = heap_blocks(heap as usize).expect("a walk");
            let small: Vec<_> = (0..10).map(|_| HeapAlloc(heap, 0, 3000)).collect();
            let large: Vec<_> = (0..3).map(|_| HeapAlloc(heap, 0, 100_000)).collect();
            assert!(small.iter().chain(&large).all(|block| !block.is_null()));
            let grown = |by: [(u64, u64); 33], class: usize| (by[class].0 - before[class].0, by[class].1 - before[class].1);
            let by = heap_blocks(heap as usize).expect("a walk");
            // 2048 <= 3000 < 4096, and 65536 <= 100000 < 131072.
            assert_eq!(grown(by, 12).0, 10);
            assert!((30_000..41_000).contains(&grown(by, 12).1), "{:?}", grown(by, 12));
            assert_eq!(grown(by, 17).0, 3);
            assert!((300_000..394_000).contains(&grown(by, 17).1), "{:?}", grown(by, 17));
            // A block freed is counted no more.
            HeapFree(heap, 0, large[0]);
            assert_eq!(grown(heap_blocks(heap as usize).expect("a walk"), 17).0, 2);
            HeapDestroy(heap);
        }
    }

    /// The header of a heap's segments names the heap: its first segment
    /// (the handle is its address) and the ones it grows by.
    #[test]
    fn a_heap_segment_names_its_heap() {
        use windows_sys::Win32::System::Memory::{
            GetProcessHeap, HeapAlloc, HeapCreate, HeapDestroy, MEMORY_BASIC_INFORMATION, VirtualQuery,
        };
        // SAFETY: a heap of our own, blocks in it, and queries of our address space.
        unsafe {
            assert_eq!(heap_of(GetProcessHeap() as usize), Some(GetProcessHeap() as usize));
            let heap = HeapCreate(0, 0, 0);
            assert!(!heap.is_null());
            assert_eq!(heap_of(heap as usize), Some(heap as usize));
            // Blocks under the size a heap gives an allocation of its own,
            // more of them than its first segments hold.
            let mut bases = std::collections::BTreeSet::new();
            for _ in 0..256 {
                let block = HeapAlloc(heap, 0, 256 << 10);
                assert!(!block.is_null());
                let mut info: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
                assert_ne!(VirtualQuery(block, &mut info, size_of_val(&info)), 0);
                bases.insert(info.AllocationBase as usize);
            }
            assert!(bases.len() > 1, "the heap grew by segments");
            for &base in &bases {
                assert_eq!(heap_of(base), Some(heap as usize), "segment {base:#x}");
            }
            // Memory that is no segment, and memory that is not there.
            let own = vec![0u8; 4 << 20];
            assert_eq!(heap_of(own.as_ptr() as usize & !0xffff), None);
            assert_eq!(heap_of(0x10), None);
            HeapDestroy(heap);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4};

    #[test]
    fn allocation_charge_follows_the_last_com_reference() {
        // SAFETY: fresh WARP device and one small upload buffer of our own.
        let allocation = unsafe {
            let Ok(factory): windows::core::Result<IDXGIFactory4> = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)) else { return };
            let Ok(adapter): windows::core::Result<IDXGIAdapter> = factory.EnumWarpAdapter() else { return };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).is_err() {
                return;
            }
            let mut resource: Option<ID3D12Resource> = None;
            device.expect("WARP device").CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_UPLOAD, ..Default::default() }, D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 512, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                    SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
                }, D3D12_RESOURCE_STATE_GENERIC_READ, None, &mut resource,
            ).expect("upload buffer");
            resource.expect("resource on success")
        };
        let owner = GpuOwner::TileUpload;
        let bytes = &BYTES[owner as usize];
        let before = bytes.load(Relaxed);
        buffer(&allocation, owner, 512);
        let kept = allocation.clone();
        drop(allocation);
        assert_eq!(bytes.load(Relaxed), before + (64 << 10));
        drop(kept);
        assert_eq!(bytes.load(Relaxed), before);
    }

    /// The regions of this process (allocation, start, bytes, committed,
    /// type, protection).
    fn walk() -> Vec<Walked> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_FREE, MEMORY_BASIC_INFORMATION, VirtualQuery};
        let mut regions = Vec::new();
        let mut at = 0usize;
        loop {
            // SAFETY: plain data filled in by a query of our address space.
            let mut m: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
            // SAFETY: a valid out pointer of the right size.
            if unsafe { VirtualQuery(at as *const _, &mut m, size_of_val(&m)) } == 0 {
                break;
            }
            if m.State != MEM_FREE {
                regions.push((m.AllocationBase as usize, m.BaseAddress as usize, m.RegionSize, m.State == MEM_COMMIT, m.Type, m.Protect));
            }
            let next = (m.BaseAddress as usize).saturating_add(m.RegionSize);
            if next <= at {
                break;
            }
            at = next;
        }
        regions
    }

    /// The private allocations of `regions`: whole size, committed bytes,
    /// protection.
    fn private_allocations(regions: &[Walked]) -> BTreeMap<usize, (u64, u64, u32)> {
        let mut all: BTreeMap<usize, (u64, u64, u32)> = BTreeMap::new();
        for r in regions.iter().filter(|r| r.4 == MEM_PRIVATE) {
            let a = all.entry(r.0).or_default();
            a.0 += r.2 as u64;
            if r.3 {
                a.1 += r.2 as u64;
                a.2 |= r.5;
            }
        }
        all
    }

    /// A measurement, not a check (`VICTORY_MEMORY_PROBE=1`, with
    /// `--nocapture --test-threads=1`; does nothing otherwise): what D3D12
    /// objects of the kinds we make cost the process in private commit on
    /// this card, and where in the address space that commit lies.
    #[test]
    fn what_d3d12_objects_cost_in_private_commit() {
        use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_BC7_UNORM, DXGI_FORMAT_R8G8B8A8_UNORM, DXGI_SAMPLE_DESC};
        use windows::core::IUnknown;
        if std::env::var_os("VICTORY_MEMORY_PROBE").is_none_or(|v| v != "1") {
            return;
        }
        let Some(host) = crate::host::host() else { return };
        let device = &host.device;
        let mb = |bytes: u64| bytes as f64 / (1 << 20) as f64;
        let measure = |what: &str, make: &mut dyn FnMut() -> Vec<IUnknown>| {
            let before_regions = private_allocations(&walk());
            let before = crate::procmem::process_memory().1;
            let video = host.video_memory().unwrap_or_default();
            let made = make();
            let after = crate::procmem::process_memory().1;
            let now = host.video_memory().unwrap_or_default();
            let after_regions = private_allocations(&walk());
            let mut grown: HashMap<(u64, u32), (u64, u64)> = HashMap::new();
            for (base, &(whole, committed, protect)) in &after_regions {
                let was = before_regions.get(base).map_or(0, |b| b.1);
                if committed > was {
                    let g = grown.entry((whole, protect)).or_default();
                    *g = (g.0 + 1, g.1 + committed - was);
                }
            }
            println!(
                "{what}: {} objects, private commit {:+.2} MB, the card's own {:+.2} MB, shared {:+.2} MB; grown: {}",
                made.len(),
                mb(after) - mb(before),
                mb(now[1]) - mb(video[1]),
                mb(now[3]) - mb(video[3]),
                groups(&grown, 8)
            );
            made
        };
        let texture = |width: u64, height: u32, mips: u16, format: DXGI_FORMAT, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: width, Height: height, DepthOrArraySize: 1, MipLevels: mips,
            Format: format, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Flags: flags, ..Default::default()
        };
        let buffer = |bytes: u64| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
        };
        let heap = |bytes: u64, kind, flags| -> ID3D12Heap {
            let desc = D3D12_HEAP_DESC {
                SizeInBytes: bytes, Properties: D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }, Alignment: 0, Flags: flags,
            };
            let mut made: Option<ID3D12Heap> = None;
            // SAFETY: plain creation.
            unsafe { device.CreateHeap(&desc, &mut made) }.expect("a heap");
            made.expect("a heap")
        };
        let committed = |kind, desc: &D3D12_RESOURCE_DESC, state| -> ID3D12Resource {
            let mut made: Option<ID3D12Resource> = None;
            // SAFETY: plain creation.
            unsafe {
                device.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made)
            }
            .expect("a committed resource");
            made.expect("a committed resource")
        };
        fn unknown(object: &impl Interface) -> IUnknown {
            object.cast().expect("an object")
        }
        let mut kept = Vec::new();
        kept.push(measure("4 heaps of the card's memory, 64 MiB each", &mut || {
            (0..4).map(|_| unknown(&heap(64 << 20, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES))).collect()
        }));
        kept.push(measure("1 heap of the card's memory, 256 MiB, buffers", &mut || {
            vec![unknown(&heap(256 << 20, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS))]
        }));
        kept.push(measure("4 upload buffers, 64 MiB each", &mut || {
            (0..4).map(|_| unknown(&committed(D3D12_HEAP_TYPE_UPLOAD, &buffer(64 << 20), D3D12_RESOURCE_STATE_GENERIC_READ))).collect()
        }));
        kept.push(measure("4 upload buffers of 64 MiB as the layer makes a staging block (resident, mapped)", &mut || {
            (0..4).map(|_| unknown(&host.upload_buffer(64 << 20).expect("an upload buffer").0)).collect()
        }));
        kept.push(measure("64 upload buffers, 1 MiB each", &mut || {
            (0..64).map(|_| unknown(&committed(D3D12_HEAP_TYPE_UPLOAD, &buffer(1 << 20), D3D12_RESOURCE_STATE_GENERIC_READ))).collect()
        }));
        kept.push(measure("256 committed textures 256x256 BC7 with 9 levels", &mut || {
            (0..256)
                .map(|_| {
                    unknown(&committed(
                        D3D12_HEAP_TYPE_DEFAULT,
                        &texture(256, 256, 9, DXGI_FORMAT_BC7_UNORM, D3D12_RESOURCE_FLAG_NONE),
                        D3D12_RESOURCE_STATE_COMMON,
                    ))
                })
                .collect()
        }));
        kept.push(measure("8 committed render targets 2560x1440 RGBA8", &mut || {
            (0..8)
                .map(|_| {
                    unknown(&committed(
                        D3D12_HEAP_TYPE_DEFAULT,
                        &texture(2560, 1440, 1, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET),
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                    ))
                })
                .collect()
        }));
        kept.push(measure("a heap of 64 MiB and 256 textures 256x256 BC7 placed in it", &mut || {
            let block = heap(64 << 20, D3D12_HEAP_TYPE_DEFAULT, D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES);
            let desc = texture(256, 256, 9, DXGI_FORMAT_BC7_UNORM, D3D12_RESOURCE_FLAG_NONE);
            let mut made = vec![unknown(&block)];
            for i in 0..256u64 {
                let mut placed: Option<ID3D12Resource> = None;
                // SAFETY: pieces 128 KiB apart in a heap of our own.
                unsafe { device.CreatePlacedResource(&block, i * (128 << 10), &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut placed) }
                    .expect("a placed texture");
                made.push(unknown(&placed.expect("a placed texture")));
            }
            made
        }));
        kept.push(measure("8 reserved textures 4096x4096 BC7, no tile mapped", &mut || {
            (0..8)
                .map(|_| {
                    let mut desc = texture(4096, 4096, 13, DXGI_FORMAT_BC7_UNORM, D3D12_RESOURCE_FLAG_NONE);
                    desc.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE;
                    let mut made: Option<ID3D12Resource> = None;
                    // SAFETY: plain creation.
                    unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut made) }.expect("a reserved texture");
                    unknown(&made.expect("a reserved texture"))
                })
                .collect()
        }));
        kept.push(measure("256 command allocators with a list each, nothing recorded", &mut || {
            (0..256)
                .flat_map(|_| {
                    // SAFETY: plain creation.
                    unsafe {
                        let allocator: ID3D12CommandAllocator =
                            device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
                        let list: ID3D12GraphicsCommandList =
                            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("a list");
                        list.Close().expect("closed");
                        [unknown(&allocator), unknown(&list)]
                    }
                })
                .collect()
        }));
        kept.push(measure("256 command allocators alone", &mut || {
            (0..256)
                .map(|_| {
                    // SAFETY: plain creation.
                    let allocator: ID3D12CommandAllocator =
                        unsafe { device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT) }.expect("an allocator");
                    unknown(&allocator)
                })
                .collect()
        }));
        kept.push(measure("256 lists on one command allocator, each closed before the next", &mut || {
            // SAFETY: plain creation; one list records on the allocator at a time.
            unsafe {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).expect("an allocator");
                let mut made = vec![unknown(&allocator)];
                for _ in 0..256 {
                    let list: ID3D12GraphicsCommandList =
                        device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).expect("a list");
                    list.Close().expect("closed");
                    made.push(unknown(&list));
                }
                made
            }
        }));
        kept.push(measure("256 host lists as the layer makes them", &mut || {
            // Kept past the measurement.
            std::mem::forget((0..256).map(|_| host.new_list().expect("a host list")).collect::<Vec<_>>());
            Vec::new()
        }));
        kept.push(measure("1 shader-visible descriptor heap of 1,000,000 views", &mut || {
            let desc = D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: 1_000_000,
                Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, NodeMask: 0,
            };
            // SAFETY: plain creation.
            let made: ID3D12DescriptorHeap = unsafe { device.CreateDescriptorHeap(&desc) }.expect("a descriptor heap");
            vec![unknown(&made)]
        }));
        // What making a block of staging takes, and letting one go.
        let mut made_ms = Vec::new();
        let blocks: Vec<_> = (0..8)
            .map(|_| {
                let began = std::time::Instant::now();
                let block = host.upload_buffer(64 << 20).expect("an upload buffer");
                made_ms.push(began.elapsed().as_secs_f64() * 1e3);
                block
            })
            .collect();
        let began = std::time::Instant::now();
        drop(blocks);
        println!(
            "8 staging blocks (upload buffers of 64 MiB, resident and mapped) made in {made_ms:.2?} ms each, released in {:.2} ms together",
            began.elapsed().as_secs_f64() * 1e3
        );
        let before = crate::procmem::process_memory().1;
        drop(kept);
        std::thread::sleep(std::time::Duration::from_millis(500));
        println!("all but the host lists released: private commit {:+.2} MB", mb(crate::procmem::process_memory().1) - mb(before));
    }
}
