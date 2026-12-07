//! The title assigns 64 KiB pages to transient resources by pass lifetime
//! (console build RE, 2026-11-29). Distinct VAs can show the same physical page
//! throughout a build. Match those aliases with reserved resources on fresh
//! DEFAULT heap chunks keyed by physical page identity and native tile layout.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, RwLock, Weak};
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R11G11B10_FLOAT, DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP};
use windows::core::Interface;

use crate::host::{Host, TileMappingQueue};
use crate::inplace::{PhysicalPage, physical_pages};
use crate::resource::HostTexture;

const PAGE: u64 = 64 << 10;
const CHUNK_TILES: u32 = 256;

/// Row-major buffers and textures with driver-defined tiling cannot inherit
/// each other's bytes through a D3D12 tile mapping. Keep packed float colour
/// separate too: sparse writes leave neighbouring texels untouched and an
/// unrelated tile can supply extreme exponents to a reconstruction filter.
/// Console overlap tracking still uses the original physical pages.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum TileLayout {
    Linear,
    Swizzled,
    PackedFloat,
}

impl TileLayout {
    fn chunk_tiles(self) -> u32 {
        // Packed float targets touch sparse regions of the transient pool.
        // Allocate them in 2 MiB units instead of duplicating whole 16 MiB chunks.
        if self == Self::PackedFloat { 32 } else { CHUNK_TILES }
    }

    fn for_resource(desc: &D3D12_RESOURCE_DESC) -> Self {
        if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
            Self::Linear
        } else if desc.Format == DXGI_FORMAT_R11G11B10_FLOAT {
            Self::PackedFloat
        } else {
            Self::Swizzled
        }
    }
}

type Chunk = (u64, u32, TileLayout);
static GROUPS: RwLock<BTreeMap<u64, Arc<Group>>> = RwLock::new(BTreeMap::new());
static CHUNKS: Mutex<BTreeMap<Chunk, Weak<Heap>>> = Mutex::new(BTreeMap::new());
static REMAP_EPOCH: AtomicU64 = AtomicU64::new(0);
static NEXT_GROUP: AtomicU64 = AtomicU64::new(0);
static HEAP_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) fn heap_active() -> bool {
    HEAP_BYTES.load(Relaxed) != 0
}
static RESERVED_MAPPED: AtomicU64 = AtomicU64::new(0);
static TILES_MAPPED: AtomicU64 = AtomicU64::new(0);
static TILES_REMAPPED: AtomicU64 = AtomicU64::new(0);
static PRIVATE: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
static PRIVATE_BYTES: AtomicU64 = AtomicU64::new(0);
static PRIVATE_TILES: AtomicU64 = AtomicU64::new(0);
static HANDOFF_COPIES: AtomicU64 = AtomicU64::new(0);
// In order: incomplete or multiple owners, differing console byte
// layouts, and incompatible host copy descriptions.
static HANDOFF_UNSUPPORTED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
static BARRIERS: AtomicU64 = AtomicU64::new(0);
static DISCARDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static TITLE_ACTIVATIONS: AtomicU64 = AtomicU64::new(0);
static UNMATCHED_VIEWS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static REINTERPRET_VIEWS: AtomicU64 = AtomicU64::new(0);
static COPIED_VIEWS: AtomicU64 = AtomicU64::new(0);

pub fn enabled() -> bool {
    crate::asked_for!("VICTORY_TR_HEAP", crate::asked_for!("VICTORY_NATIVE"))
}

fn chunk(page: PhysicalPage, layout: TileLayout) -> Chunk {
    // Store the first physical page so mapping and ownership use the same
    // relative index independently of the layout's allocation granularity.
    (page.section, page.index & !(layout.chunk_tiles() - 1), layout)
}

struct Heap {
    raw: ID3D12Heap,
    bytes: u64,
    owners: Mutex<[u64; CHUNK_TILES as usize]>,
}

// SAFETY: D3D12 heaps are free-threaded and ownership records are locked.
unsafe impl Send for Heap {}
// SAFETY: as for Send.
unsafe impl Sync for Heap {}

impl Drop for Heap {
    fn drop(&mut self) {
        HEAP_BYTES.fetch_sub(self.bytes, Relaxed);
    }
}

#[derive(Clone, Copy, Eq, Ord, PartialEq, PartialOrd)]
struct Coverage {
    page: PhysicalPage,
    begin: u32,
    end: u32,
}

type Owners = Mutex<BTreeMap<PhysicalPage, Vec<Owner>>>;
struct Owner {
    begin: u32,
    end: u32,
    copy: Arc<HostTexture>,
}

struct Tiles {
    layout: TileLayout,
    console_pages: Vec<Option<PhysicalPage>>,
    pages: Vec<Option<PhysicalPage>>,
    heaps: BTreeMap<Chunk, Arc<Heap>>,
    shared: Vec<PhysicalPage>,
    footprint: Arc<[Coverage]>,
}

impl Tiles {
    fn new(
        device: &ID3D12Device, console_pages: Vec<Option<PhysicalPage>>, plan: &Plan, address: u64, bytes: u64,
        layout: TileLayout,
    ) -> Result<Self, Fallback> {
        let pages: Vec<_> = plan.pages.iter().map(|i| i.and_then(|i| console_pages[i])).collect();
        let skew = address % PAGE;
        let mut footprint: Vec<_> = console_pages.iter().enumerate().filter_map(|(i, &page)| {
            let page = page?;
            let at = i as u64 * PAGE;
            Some(Coverage {
                page, begin: skew.saturating_sub(at) as u32, end: (skew + bytes - at).min(PAGE) as u32,
            })
        }).collect();
        footprint.sort_unstable();
        footprint.dedup();
        let mut shared: Vec<_> = pages.iter().flatten().copied().collect();
        shared.sort_unstable();
        shared.dedup();
        let mut pool = CHUNKS.lock().unwrap_or_else(|e| e.into_inner());
        pool.retain(|_, heap| heap.strong_count() != 0);
        let mut heaps = BTreeMap::new();
        for key in shared.iter().map(|&page| chunk(page, layout)).collect::<BTreeSet<_>>() {
            let slot = pool.entry(key).or_default();
            let heap = match slot.upgrade() {
                Some(heap) => heap,
                None => {
                    let bytes = u64::from(layout.chunk_tiles()) * PAGE;
                    let raw = crate::alias_rt::create_tier2_heap(device, bytes).ok_or(Fallback::Heap)?;
                    #[cfg(feature = "diagnostics")]
                    crate::procmem::pandora_owners::track(&raw, crate::procmem::pandora_owners::GpuOwner::Tr, bytes);
                    HEAP_BYTES.fetch_add(bytes, Relaxed);
                    let heap = Arc::new(Heap { raw, bytes, owners: Mutex::new([0; CHUNK_TILES as usize]) });
                    *slot = Arc::downgrade(&heap);
                    heap
                }
            };
            heaps.insert(key, heap);
        }
        Ok(Self { layout, console_pages, pages, heaps, shared, footprint: footprint.into() })
    }

    fn update(&self, queue: &ID3D12CommandQueue, resource: &ID3D12Resource, before: &[Option<PhysicalPage>]) {
        let changes: Vec<_> = self.pages.iter().enumerate().map(|(i, &page)| {
            (before.get(i).copied().flatten() != page).then_some(page)
        }).collect();
        for (&key, heap) in &self.heaps {
            let ranges = tile_ranges(changes.iter().map(|change| match change {
                Some(Some(page)) if chunk(*page, self.layout) == key => (D3D12_TILE_RANGE_FLAG_NONE, page.index - key.1),
                _ => (D3D12_TILE_RANGE_FLAG_SKIP, 0),
            }));
            if ranges.iter().any(|r| r.0 != D3D12_TILE_RANGE_FLAG_SKIP) {
                crate::tiles::map_linear(queue, resource, Some(&heap.raw), &ranges);
            }
        }
        if changes.contains(&Some(None)) {
            let ranges = tile_ranges(changes.iter().map(|change| {
                let flag = if *change == Some(None) { D3D12_TILE_RANGE_FLAG_NULL } else { D3D12_TILE_RANGE_FLAG_SKIP };
                (flag, 0)
            }));
            crate::tiles::map_linear(queue, resource, None, &ranges);
        }
    }

    /// The pool can back more than one TR reservation. Track shared GPU
    /// tiles in the heap so a use in either group orders the other.
    fn activate_shared(&self, serial: u64) -> bool {
        let mut changed = false;
        for (&key, heap) in &self.heaps {
            let start = PhysicalPage { section: key.0, index: key.1 };
            let first = self.shared.partition_point(|&page| page < start);
            let mut owners = heap.owners.lock().unwrap_or_else(|e| e.into_inner());
            for page in self.shared[first..].iter().take_while(|&&page| chunk(page, self.layout) == key) {
                let owner = &mut owners[(page.index - key.1) as usize];
                changed |= *owner != serial;
                *owner = serial;
            }
        }
        changed
    }
}

fn tile_ranges(
    tiles: impl Iterator<Item = (D3D12_TILE_RANGE_FLAGS, u32)>,
) -> Vec<(D3D12_TILE_RANGE_FLAGS, u32, u32)> {
    let mut ranges = Vec::<(D3D12_TILE_RANGE_FLAGS, u32, u32)>::new();
    for (flag, tile) in tiles {
        match ranges.last_mut() {
            Some((prev, start, count)) if *prev == flag
                && (flag != D3D12_TILE_RANGE_FLAG_NONE || *start + *count == tile) => *count += 1,
            _ => ranges.push((flag, tile, 1)),
        }
    }
    ranges
}

/// Driver tile order is not console memory order. Addrlib puts the tail
/// first and lays standard levels out in reverse mip order in each slice.
#[derive(Default)]
struct Plan {
    pages: Vec<Option<usize>>,
    private_subresources: Vec<bool>,
}

impl Plan {
    fn texture(
        count: u32, shape: D3D12_TILE_SHAPE, tilings: &[D3D12_SUBRESOURCE_TILING],
        layout: &victory_formats::texture::Layout, volume: bool, console_pages: usize,
    ) -> Self {
        let mut plan = Self {
            pages: vec![None; count as usize],
            private_subresources: vec![true; tilings.len()],
        };
        let block = layout.desc.block;
        let [bw, bh, bd] = layout.block;
        if [shape.WidthInTexels, shape.HeightInTexels, shape.DepthInTexels] != [bw * block, bh * block, bd] {
            return plan;
        }
        for (sub, t) in tilings.iter().enumerate() {
            let mip = &layout.mips[sub % layout.mips.len()];
            let slice = sub / layout.mips.len();
            let (w, h, d) = (t.WidthInTiles, u32::from(t.HeightInTiles), u32::from(t.DepthInTiles));
            if mip.tail.is_some() || w == 0 || h == 0 || d == 0
                || (w, h, d) != (mip.pitch / bw, mip.rows / bh, mip.depth_pitch / bd)
            {
                continue;
            }
            let start = t.StartTileIndexInOverallResource as usize;
            let stride = (w * h) as usize;
            let Some(dst) = start.checked_add(stride * d as usize).and_then(|end| plan.pages.get_mut(start..end)) else {
                continue;
            };
            let base = mip.offset + if volume { 0 } else { slice as u64 * layout.slice_size };
            if !base.is_multiple_of(PAGE) || !layout.slice_size.is_multiple_of(PAGE) {
                continue;
            }
            let base = (base / PAGE) as usize;
            let pitch = if volume { (layout.slice_size / PAGE) as usize } else { stride };
            if base + (d as usize - 1) * pitch + stride > console_pages {
                continue;
            }
            for (i, slot) in dst.iter_mut().enumerate() {
                *slot = Some(base + (i / stride) * pitch + i % stride);
            }
            plan.private_subresources[sub] = false;
        }
        plan
    }
}

struct Mapped {
    resource: ID3D12Resource,
    address: u64,
    bytes: u64,
    plan: Plan,
    layout: Option<victory_formats::texture::Texture>,
    desc: D3D12_RESOURCE_DESC,
    reserved: bool,
    hdr_cast: bool,
    tail_heap: Option<ID3D12Heap>,
    tiles: Mutex<Tiles>,
}

// SAFETY: D3D12 resources are free-threaded. Tiles and owners are locked.
unsafe impl Send for Mapped {}
// SAFETY: as for Send.
unsafe impl Sync for Mapped {}

pub(crate) struct Group {
    base: u64,
    pub(crate) id: u64,
    size: u64,
    mapped: Mutex<GroupTiles>,
    owners: Arc<Owners>,
    pub(crate) views: Mutex<BTreeMap<(u64, [u32; 14]), usize>>,
}

#[derive(Default)]
struct GroupTiles {
    resources: Vec<Weak<Mapped>>,
    // A console page keeps its backing even if its last resource is released
    // and a different resource takes its place later in the build.
    heaps: BTreeMap<Chunk, Arc<Heap>>,
}

impl Group {
    fn contains_span(&self, address: u64, bytes: u64) -> bool {
        bytes != 0 && address.checked_sub(self.base)
            .and_then(|offset| offset.checked_add(bytes)).is_some_and(|end| end <= self.size)
    }

    pub(crate) fn create(
        &self,
        host: &Host,
        address: u64,
        console_bytes: u64,
        layout: Option<&victory_formats::texture::Texture>,
        desc: &D3D12_RESOURCE_DESC,
        clear: Option<&D3D12_CLEAR_VALUE>,
    ) -> Result<(ID3D12Resource, Placement), Fallback> {
        if !self.contains_span(address, console_bytes) {
            return Err(Fallback::Range);
        }
        let offset = address - self.base;
        let buffer = desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER;
        let volume = desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D;
        let surface = if buffer {
            None
        } else {
            let [plane] = layout.ok_or(Fallback::Description)?.planes.as_slice() else {
                return Err(Fallback::Planes);
            };
            match plane.layout.desc.swizzle.block_log2() {
                Some(16) => {}
                Some(0) => return Err(Fallback::Linear),
                _ => return Err(Fallback::Subpage),
            }
            let (element, block) = crate::resource::element(desc.Format.0 as u32).ok_or(Fallback::Format)?;
            if (element, block) != (u64::from(plane.layout.desc.element_bytes), u64::from(plane.layout.desc.block)) {
                return Err(Fallback::Format);
            }
            if volume && !plane.layout.thick {
                return Err(Fallback::TileShape);
            }
            Some(&plane.layout)
        };
        if !offset.is_multiple_of(PAGE) {
            return Err(Fallback::Alignment);
        }
        let device = &host.device;
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
        // SAFETY: the options structure matches the feature.
        unsafe {
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(),
                size_of_val(&options) as u32)
        }.map_err(|_| Fallback::Device)?;
        if options.ResourceHeapTier.0 < D3D12_RESOURCE_HEAP_TIER_2.0
            || options.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0
        {
            return Err(Fallback::Device);
        }
        let mut d = *desc;
        d.Alignment = 0;
        match d.Dimension {
            D3D12_RESOURCE_DIMENSION_BUFFER => {}
            D3D12_RESOURCE_DIMENSION_TEXTURE2D if d.SampleDesc.Count == 1 =>
                d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            D3D12_RESOURCE_DIMENSION_TEXTURE3D if options.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_3.0 =>
                d.Layout = D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
            _ => return Err(Fallback::Description),
        }
        let mut queue = host.tile_mapping_queue();
        // The placement exists before its pages do. XMem's mapping transaction
        // attaches each physical page when the engine maps it into this range.
        let pages = physical_pages(address as usize, console_bytes.div_ceil(PAGE) as usize);
        let mut resource = None;
        let clear = clear.map(std::ptr::from_ref);
        let cast = hdr_device(device, &d);
        // SAFETY: the descriptor, cast list and clear value live through creation.
        let hdr_cast = cast.is_some_and(|device| unsafe {
            device.CreateReservedResource2(&d, D3D12_BARRIER_LAYOUT_COMMON, clear,
                None::<&ID3D12ProtectedResourceSession>, Some(&HDR_CAST), &mut resource).is_ok()
        });
        if !hdr_cast {
            // SAFETY: supported dimension, layout and clear value lifetime.
            unsafe { device.CreateReservedResource(&d, D3D12_RESOURCE_STATE_COMMON, clear, &mut resource) }
                .map_err(|error| {
                    tracing::debug!(%error, offset, "TR reserved resource creation failed");
                    Fallback::Description
                })?;
        }
        let resource: ID3D12Resource = resource.ok_or(Fallback::Description)?;
        let mut count = 0;
        let mut shape = D3D12_TILE_SHAPE::default();
        let mut packed = D3D12_PACKED_MIP_INFO::default();
        let mut tilings = Vec::new();
        if let Some(layout) = surface {
            let slices = if volume { 1 } else { layout.slices as usize };
            tilings.resize(layout.mips.len() * slices, D3D12_SUBRESOURCE_TILING::default());
        }
        let mut subresources = tilings.len() as u32;
        // SAFETY: the output array holds the requested number of subresource tilings.
        unsafe {
            device.GetResourceTiling(&resource, Some(&mut count), Some(&mut packed), Some(&mut shape),
                Some(&mut subresources), 0, tilings.as_mut_ptr())
        };
        if count == 0 || subresources as usize != tilings.len() {
            return Err(Fallback::TileShape);
        }
        let plan = if let Some(surface) = surface {
            Plan::texture(count, shape, &tilings, surface, volume, pages.len())
        } else {
            if count as usize != pages.len() {
                return Err(Fallback::Size);
            }
            Plan { pages: (0..pages.len()).map(Some).collect(), private_subresources: Vec::new() }
        };
        let shared = plan.pages.iter().flatten().count() as u32;
        if shared == 0 {
            return Err(if packed.NumPackedMips != 0 { Fallback::Size } else { Fallback::TileShape });
        }
        let private_count = count - shared;
        // The legacy uploader still supplies CPU-filled tails. A private
        // GPU-only tile would have no producer in that path.
        if private_count != 0 && d.Flags.0 & 7 == 0 {
            return Err(Fallback::Size);
        }
        let private = if private_count == 0 {
            None
        } else {
            let size = u64::from(private_count) * PAGE;
            let heap = crate::alias_rt::create_tier2_heap(device, size).ok_or(Fallback::Heap)?;
            #[cfg(feature = "diagnostics")]
            crate::procmem::pandora_owners::track(&heap, crate::procmem::pandora_owners::GpuOwner::TrPrivate, size);
            Some(heap)
        };
        let tile_layout = TileLayout::for_resource(&d);
        let tiles = Tiles::new(device, pages, &plan, address, console_bytes, tile_layout)?;
        if let Some(heap) = &private {
            let mut at = 0;
            let ranges = tile_ranges(plan.pages.iter().map(|tile| {
                if tile.is_some() {
                    (D3D12_TILE_RANGE_FLAG_SKIP, 0)
                } else {
                    let start = at;
                    at += 1;
                    (D3D12_TILE_RANGE_FLAG_NONE, start)
                }
            }));
            crate::tiles::map_linear(queue.queue(), &resource, Some(heap), &ranges);
        }
        tiles.update(queue.queue(), &resource, &[]);
        if private.is_some() || !tiles.shared.is_empty() {
            queue.finish();
        }
        RESERVED_MAPPED.fetch_add(1, Relaxed);
        TILES_MAPPED.fetch_add(tiles.pages.iter().flatten().count() as u64, Relaxed);
        PRIVATE_TILES.fetch_add(u64::from(private_count), Relaxed);
        Ok(self.track(resource, address, console_bytes, d, tiles, plan, layout.cloned(), private, true, hdr_cast))
    }

    pub(crate) fn private(
        &self, host: &Host, address: u64, bytes: u64, desc: D3D12_RESOURCE_DESC,
        layout: &victory_formats::texture::Texture, clear: Option<&D3D12_CLEAR_VALUE>, reason: Fallback,
    ) -> Result<(ID3D12Resource, Placement), Fallback> {
        if !self.contains_span(address, bytes) {
            return Err(Fallback::Range);
        }
        // The engine gives this GPU-written surface a VA in the group. When
        // its layout needs private GPU backing, holes still belong to XMem.
        let _mapping = host.tile_mapping_queue();
        let mut resource = None;
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let d = D3D12_RESOURCE_DESC1 {
            Dimension: desc.Dimension, Alignment: desc.Alignment, Width: desc.Width, Height: desc.Height,
            DepthOrArraySize: desc.DepthOrArraySize, MipLevels: desc.MipLevels, Format: desc.Format,
            SampleDesc: desc.SampleDesc, Layout: desc.Layout, Flags: desc.Flags, ..Default::default()
        };
        let clear = clear.map(std::ptr::from_ref);
        // SAFETY: a committed texture on fresh DEFAULT memory and a valid cast list.
        let hdr_cast = hdr_device(&host.device, &desc).is_some_and(|device| unsafe {
            device.CreateCommittedResource3(&heap, D3D12_HEAP_FLAG_NONE, &d, D3D12_BARRIER_LAYOUT_COMMON,
                clear, None::<&ID3D12ProtectedResourceSession>, Some(&HDR_CAST), &mut resource).is_ok()
        });
        if !hdr_cast {
            // SAFETY: ordinary committed GPU texture over freshly allocated memory.
            unsafe {
                host.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc,
                    D3D12_RESOURCE_STATE_COMMON, clear, &mut resource)
            }.map_err(|_| Fallback::Description)?;
        }
        let resource: ID3D12Resource = resource.ok_or(Fallback::Description)?;
        let start = address & !(PAGE - 1);
        let pages = physical_pages(start as usize, (address - start + bytes).div_ceil(PAGE) as usize);
        let plan = Plan::default();
        let tiles = Tiles::new(&host.device, pages, &plan, address, bytes, TileLayout::for_resource(&desc))?;
        PRIVATE[reason as usize].fetch_add(1, Relaxed);
        // SAFETY: query on a live device with a supported committed description.
        let gpu_bytes = unsafe { host.device.GetResourceAllocationInfo(0, &[desc]) }.SizeInBytes;
        #[cfg(feature = "diagnostics")]
        crate::procmem::pandora_owners::track(&resource, crate::procmem::pandora_owners::GpuOwner::TrPrivate, gpu_bytes);
        PRIVATE_BYTES.fetch_add(gpu_bytes, Relaxed);
        Ok(self.track(resource, address, bytes, desc, tiles, plan, Some(layout.clone()), None, false, hdr_cast))
    }

    #[allow(clippy::too_many_arguments)]
    fn track(
        &self, resource: ID3D12Resource, address: u64, bytes: u64, desc: D3D12_RESOURCE_DESC, tiles: Tiles,
        plan: Plan, layout: Option<victory_formats::texture::Texture>, private: Option<ID3D12Heap>, reserved: bool, hdr_cast: bool,
    ) -> (ID3D12Resource, Placement) {
        let mut live = self.mapped.lock().unwrap_or_else(|e| e.into_inner());
        live.heaps.extend(tiles.heaps.iter().map(|(&key, heap)| (key, heap.clone())));
        // SAFETY: fetch the canonical description (including an expanded mip count).
        let actual = unsafe { resource.GetDesc() };
        let mapped = Arc::new(Mapped {
            resource: resource.clone(), address, bytes, plan, layout, desc: actual, reserved, hdr_cast, tail_heap: private,
            tiles: Mutex::new(tiles),
        });
        live.resources.retain(|r| r.strong_count() != 0);
        live.resources.push(Arc::downgrade(&mapped));
        let buffer_width = (desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER).then_some(desc.Width);
        (resource, Placement {
            mapped, address, console_end: address + bytes, group: self.id, buffer_width, owners: Arc::downgrade(&self.owners),
        })
    }
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum Fallback {
    Device, Heap, Description, Size, Alignment, Range, Linear, Subpage, Format, Planes, TileShape,
}

/// Monotonic version of `GROUPS` membership (incremented inside `GROUPS.write()`).
static GROUPS_GEN: AtomicU64 = AtomicU64::new(1);

thread_local! {
    /// Per-thread sorted `(base, end)` snapshot of TR reservation ranges,
    /// avoiding `GROUPS.read()` atomic contention on every buffer/CBV lookup.
    static GROUP_RANGES_TLS: std::cell::RefCell<(u64, Vec<(u64, u64)>)> =
        const { std::cell::RefCell::new((0, Vec::new())) };
}

#[inline]
fn with_group_ranges<R>(f: impl FnOnce(&[(u64, u64)]) -> R) -> R {
    let version = GROUPS_GEN.load(Acquire);
    GROUP_RANGES_TLS.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.0 != version {
            let groups = GROUPS.read().unwrap_or_else(|e| e.into_inner());
            let snap_version = GROUPS_GEN.load(Acquire);
            guard.1.clear();
            guard.1.extend(groups.iter().map(|(&base, g)| (base, base + g.size)));
            guard.0 = snap_version;
        }
        f(&guard.1)
    })
}

#[inline]
fn ranges_contain(ranges: &[(u64, u64)], address: u64) -> bool {
    let idx = ranges.partition_point(|&(base, _)| base <= address);
    idx != 0 && address < ranges[idx - 1].1
}

#[inline]
fn ranges_overlap(ranges: &[(u64, u64)], address: u64, end: u64) -> bool {
    let idx = ranges.partition_point(|&(base, _)| base < end);
    idx != 0 && address < ranges[idx - 1].1
}

/// Called while the successful XMem placeholder is still private to its caller.
pub fn reserved(base: usize, size: usize) {
    let group = Arc::new(Group {
        base: base as u64, id: NEXT_GROUP.fetch_add(1, Relaxed) + 1, size: size as u64,
        mapped: Mutex::default(), owners: Arc::default(), views: Mutex::default(),
    });
    tracing::info!(base = format_args!("{base:#x}"), bytes = size, "TR group reserved");
    {
        let mut groups = GROUPS.write().unwrap_or_else(|e| e.into_inner());
        groups.insert(base as u64, group);
        GROUPS_GEN.fetch_add(1, Release);
    }
    changed();
}

pub fn reservation_size(base: usize) -> Option<usize> {
    if !enabled() {
        return None;
    }
    GROUPS.read().unwrap_or_else(|e| e.into_inner()).get(&(base as u64)).map(|g| g.size as usize)
}

pub fn contains(address: usize) -> bool {
    enabled() && with_group_ranges(|ranges| ranges_contain(ranges, address as u64))
}

/// The XMem reservation has no CPU backing for buffer shadow copies.
pub(crate) fn overlaps(address: u64, len: u64) -> bool {
    if !enabled() {
        return false;
    }
    let end = address.saturating_add(len.max(1));
    with_group_ranges(|ranges| ranges_overlap(ranges, address, end))
}

/// Serialize address reuse with removal of the old group. Lists keep the old
/// resources and heaps alive through their HostTexture references.
pub fn releasing(base: usize, release: impl FnOnce() -> bool) -> bool {
    let mut groups = GROUPS.write().unwrap_or_else(|e| e.into_inner());
    if !release() {
        return false;
    }
    let removed = groups.remove(&(base as u64));
    if removed.is_some() {
        GROUPS_GEN.fetch_add(1, Release);
    }
    drop(groups);
    changed();
    if let Some(group) = removed {
        crate::resource::release_tr_views(&group);
        tracing::info!(base = format_args!("{base:#x}"), bytes = group.size, "TR group released");
        #[cfg(feature = "diagnostics")]
        log();
    }
    true
}

pub(crate) fn group(address: u64) -> Option<Arc<Group>> {
    if !with_group_ranges(|ranges| ranges_contain(ranges, address)) {
        return None;
    }
    GROUPS.read().unwrap_or_else(|e| e.into_inner()).range(..=address).next_back()
        .filter(|&(base, g)| address - base < g.size).map(|(_, g)| g.clone())
}

/// An XMem mapping transaction. Mirror completed CPU views before releasing
/// the submission lock. Before a resource is created, only XMem's view
/// bookkeeping needs updating.
pub struct Mapping<'a> {
    host: &'static Host,
    queue: TileMappingQueue<'static>,
    ranges: &'a [(usize, usize)],
}

pub fn mapping(ranges: &[(usize, usize)]) -> Option<Mapping<'_>> {
    if !enabled() {
        return None;
    }
    let groups = GROUPS.read().unwrap_or_else(|e| e.into_inner());
    let relevant = groups.values().any(|g| ranges.iter().any(|&(at, len)| intersects(g.base, g.size, at, len)));
    drop(groups);
    if !relevant {
        return None;
    }
    let host = crate::host::host_made()?;
    Some(Mapping { host, queue: host.tile_mapping_queue(), ranges })
}

fn intersects(base: u64, bytes: u64, at: usize, len: usize) -> bool {
    len != 0 && base < at.saturating_add(len) as u64 && (at as u64) < base + bytes
}

impl Drop for Mapping<'_> {
    fn drop(&mut self) {
        let groups: Vec<_> = GROUPS.read().unwrap_or_else(|e| e.into_inner()).values().cloned().collect();
        let mut updates = Vec::new();
        for group in groups {
            if !self.ranges.iter().any(|&(at, len)| intersects(group.base, group.size, at, len)) {
                continue;
            }
            let mut live = group.mapped.lock().unwrap_or_else(|e| e.into_inner());
            live.resources.retain(|r| r.strong_count() != 0);
            let GroupTiles { resources, heaps } = &mut *live;
            for mapped in resources.iter().filter_map(Weak::upgrade) {
                if !self.ranges.iter().any(|&(at, len)| intersects(mapped.address, mapped.bytes, at, len)) {
                    continue;
                }
                let before = mapped.tiles.lock().unwrap_or_else(|e| e.into_inner());
                let start = mapped.address & !(PAGE - 1);
                let pages = physical_pages(start as usize, before.console_pages.len());
                if pages != before.console_pages {
                    let tiles = Tiles::new(&self.host.device, pages, &mapped.plan, mapped.address, mapped.bytes, before.layout).unwrap_or_else(|reason| {
                        crate::host::fail(format_args!("TR physical page remap failed: {reason:?}"))
                    });
                    let changed = tiles.pages.iter().zip(&before.pages).filter(|(a, b)| a != b).count();
                    if changed != 0 {
                        tiles.update(self.queue.queue(), &mapped.resource, &before.pages);
                    }
                    // A private tile retains the bytes of the old mapping.
                    // Stop treating it as a source for either page identity.
                    let mut owners = group.owners.lock().unwrap_or_else(|e| e.into_inner());
                    owners.retain(|_, spans| {
                        spans.retain(|owner| owner.copy.tr.as_ref().is_none_or(|p| !Arc::ptr_eq(&p.mapped, &mapped)));
                        !spans.is_empty()
                    });
                    heaps.extend(tiles.heaps.iter().map(|(&key, heap)| (key, heap.clone())));
                    updates.push((mapped.clone(), tiles, changed));
                }
            }
        }
        if updates.iter().any(|(_, _, changed)| *changed != 0) {
            self.queue.finish();
        }
        let any_updated = !updates.is_empty();
        for (mapped, tiles, changed) in updates {
            *mapped.tiles.lock().unwrap_or_else(|e| e.into_inner()) = tiles;
            TILES_REMAPPED.fetch_add(changed as u64, Relaxed);
        }
        if any_updated {
            REMAP_EPOCH.fetch_add(1, Release);
        }
    }
}

pub(crate) struct Placement {
    mapped: Arc<Mapped>,
    pub(crate) address: u64,
    console_end: u64,
    group: u64,
    pub(crate) buffer_width: Option<u64>,
    owners: Weak<Owners>,
}

impl Placement {
    pub(crate) fn offset(&self, address: u64) -> u64 {
        address - self.address
    }

    pub(crate) fn buffer_bytes_from(&self, address: u64) -> Option<u64> {
        let end = self.address.checked_add(self.buffer_width?)?.min(self.console_end);
        end.checked_sub(address)
    }

    fn footprint(&self) -> Arc<[Coverage]> {
        self.mapped.tiles.lock().unwrap_or_else(|e| e.into_inner()).footprint.clone()
    }

    pub(crate) fn overlaps(&self, other: &Self) -> bool {
        let a = self.footprint();
        let b = other.footprint();
        footprints_overlap(&a, &b)
    }

    fn latest(&self, copy: &Arc<HostTexture>, preserve: bool) -> (bool, Vec<Arc<HostTexture>>) {
        let pages = self.footprint();
        let Some(owners) = self.owners.upgrade() else { return (true, Vec::new()) };
        let mut owners = owners.lock().unwrap_or_else(|e| e.into_inner());
        let mut changed = pages.is_empty();
        let mut sources = Vec::new();
        let mut fully_inherited = true;
        for &range in pages.iter() {
            let spans = owners.entry(range.page).or_default();
            let already = spans.iter().any(|owner| owner.begin <= range.begin && range.end <= owner.end
                && Arc::ptr_eq(&owner.copy, copy));
            // A whole-subresource copy must not overwrite another alias's
            // bytes, or a portion this resource already owns.
            fully_inherited &= !already && spans.iter().any(|owner| owner.begin <= range.begin && range.end <= owner.end);
            if already {
                continue;
            }
            changed = true;
            let mut right = None;
            spans.retain_mut(|owner| {
                if range.begin >= owner.end || owner.begin >= range.end {
                    return true;
                }
                if preserve && !Arc::ptr_eq(&owner.copy, copy)
                    && !sources.iter().any(|src| Arc::ptr_eq(src, &owner.copy))
                {
                    sources.push(owner.copy.clone());
                }
                if range.end < owner.end {
                    right = Some(Owner { begin: range.end, end: owner.end, copy: owner.copy.clone() });
                }
                owner.end = range.begin;
                owner.begin < owner.end
            });
            spans.extend(right);
            spans.push(Owner { begin: range.begin, end: range.end, copy: copy.clone() });
            if spans.len() > 1 {
                // A previous owner can acquire a page in pieces. When its
                // adjacent pieces cover the whole range it can provide a
                // preserved handoff just as if it acquired it in one use.
                spans.sort_unstable_by_key(|owner| owner.begin);
                spans.dedup_by(|next, prev| {
                    if prev.end == next.begin && Arc::ptr_eq(&prev.copy, &next.copy) {
                        prev.end = next.end;
                        true
                    } else {
                        false
                    }
                });
            }
        }
        if !fully_inherited && !sources.is_empty() {
            sources.push(copy.clone());
        }
        (changed, sources)
    }

    pub(crate) fn hdr_cast(&self) -> bool {
        self.mapped.hdr_cast
    }

    pub(crate) fn is_private(&self) -> bool {
        !self.mapped.reserved || self.mapped.tail_heap.is_some()
    }

    /// Only shared host tiles can be overwritten through another resource.
    /// Console byte overlap alone also includes privately backed subresources.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn capture_tile_owners(&self) -> BTreeMap<u64, usize> {
        let tiles = self.mapped.tiles.lock().unwrap_or_else(|e| e.into_inner());
        let mut counts = BTreeMap::new();
        for (&key, heap) in &tiles.heaps {
            let owners = heap.owners.lock().unwrap_or_else(|e| e.into_inner());
            for page in tiles.shared.iter().filter(|&&page| chunk(page, tiles.layout) == key) {
                *counts.entry(owners[(page.index - key.1) as usize]).or_default() += 1;
            }
        }
        counts
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn capture_aliases(&self, serials: &BTreeMap<u64, usize>) -> BTreeSet<(u64, u64, u64, u32, i32)> {
        let Some(owners) = self.owners.upgrade() else { return BTreeSet::new() };
        let owners = owners.lock().unwrap_or_else(|e| e.into_inner());
        owners.values().flatten().filter_map(|owner| {
            let serial = owner.copy.serial;
            let p = owner.copy.tr.as_ref()?;
            let d = &p.mapped.desc;
            serials.contains_key(&serial)
                .then_some((serial, p.address, d.Width, d.Height, d.Format.0))
        }).collect()
    }

    fn same_console_bytes(&self, source: &Self) -> bool {
        if self.mapped.bytes != source.mapped.bytes || self.address % PAGE != source.address % PAGE
            || self.mapped.layout.is_none() || self.mapped.layout != source.mapped.layout
        {
            return false;
        }
        let pages = |p: &Self| p.mapped.tiles.lock().unwrap_or_else(|e| e.into_inner()).console_pages.clone();
        let a = pages(self);
        let b = pages(source);
        !a.contains(&None) && a == b
    }
}


type Buffers = BTreeMap<(u64, u64), Weak<HostTexture>>;
static BUFFERS: RwLock<Buffers> = RwLock::new(BTreeMap::new());

/// [nv-draw] Changes of [`BUFFERS`] and the groups: what [`buffer`]
/// answers holds while it stays (`crate::pandora_draw_fast`). Moved after the
/// change, so an answer found before it is never taken for one after.
static GENERATION: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// [nv-draw] See [`GENERATION`].
pub(crate) fn generation() -> u64 {
    GENERATION.load(std::sync::atomic::Ordering::SeqCst)
}

fn changed() {
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
}

pub(crate) fn register_buffer(copy: &Arc<HostTexture>) {
    let Some(p) = &copy.tr else { return };
    BUFFERS.write().unwrap_or_else(|e| e.into_inner()).insert((p.address, copy.serial), Arc::downgrade(copy));
    changed();
    crate::pandora_desc_publish::backing_changed();
}

pub(crate) fn unregister_buffer(copy: &HostTexture) {
    let Some(p) = &copy.tr else { return };
    BUFFERS.write().unwrap_or_else(|e| e.into_inner()).remove(&(p.address, copy.serial));
    changed();
    crate::pandora_desc_publish::backing_changed();
}

pub(crate) fn buffer(address: u64, len: u64) -> Option<Arc<HostTexture>> {
    if !enabled() {
        return None;
    }
    let end = address.checked_add(len.max(1))?;
    let group = group(address)?;
    BUFFERS.read().unwrap_or_else(|e| e.into_inner()).range((group.base, 0)..=(address, u64::MAX)).rev()
        .filter_map(|(_, buffer)| buffer.upgrade())
        .find(|copy| {
            let Some(p) = &copy.tr else { return false };
            p.group == group.id && end <= p.console_end
                && p.buffer_width.is_some_and(|width| end - p.address <= width)
        })
}

fn footprints_overlap(a: &[Coverage], b: &[Coverage]) -> bool {
    let (Some(a_first), Some(a_last)) = (a.first(), a.last()) else { return false };
    let (Some(b_first), Some(b_last)) = (b.first(), b.last()) else { return false };
    if a_last.page < b_first.page || b_last.page < a_first.page {
        return false;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let mut lo = large.partition_point(|c| c.page < small[0].page);
    for s in small {
        if lo >= large.len() {
            return false;
        }
        if large[lo].page < s.page {
            lo += large[lo..].partition_point(|c| c.page < s.page);
            if lo >= large.len() {
                return false;
            }
        }
        let mut j = lo;
        while j < large.len() && large[j].page == s.page {
            if s.begin < large[j].end && large[j].begin < s.end {
                return true;
            }
            j += 1;
        }
    }
    false
}

struct Active {
    copy: Arc<HostTexture>,
    footprint: Arc<[Coverage]>,
}

struct Use {
    copy: Arc<HostTexture>,
    footprint: Arc<[Coverage]>,
    first_on_list: bool,
    preserve: bool,
}

pub(crate) struct Handoff {
    pub(crate) to: Arc<HostTexture>,
    pub(crate) from: Vec<Arc<HostTexture>>,
}

/// Recording order for intra-list handoffs. First touches are resolved at
/// submission, when the owner left by the previous list is known.
#[derive(Default)]
pub(crate) struct Tracker {
    epoch: u64,
    active: Vec<Active>,
    uses: Vec<Use>,
}

impl Tracker {
    fn sync_epoch(&mut self) {
        let now = REMAP_EPOCH.load(Acquire);
        if self.epoch == now {
            return;
        }
        for entry in &mut self.active {
            if let Some(p) = entry.copy.tr.as_ref() {
                entry.footprint = p.footprint();
            }
        }
        for entry in &mut self.uses {
            if let Some(p) = entry.copy.tr.as_ref() {
                entry.footprint = p.footprint();
            }
        }
        self.epoch = now;
    }

    /// Returns the aliases to put back in COMMON before activating this one
    /// in the body of the list. First touches go through the prelude.
    pub(crate) fn record(&mut self, copy: &Arc<HostTexture>, preserve: bool) -> Option<Vec<Arc<HostTexture>>> {
        let p = copy.tr.as_ref()?;
        if self.active.iter().any(|other| Arc::ptr_eq(&other.copy, copy)) {
            return None;
        }
        self.sync_epoch();
        let footprint = p.footprint();
        let first_on_list = !self.uses.iter().any(|old| footprints_overlap(&footprint, &old.footprint));
        let mut outgoing = Vec::new();
        self.active.retain(|other| {
            if footprints_overlap(&footprint, &other.footprint) {
                outgoing.push(other.copy.clone());
                false
            } else {
                true
            }
        });
        self.active.push(Active { copy: copy.clone(), footprint: footprint.clone() });
        self.uses.push(Use { copy: copy.clone(), footprint, first_on_list, preserve });
        (!first_on_list).then_some(outgoing)
    }

    pub(crate) fn prelude(&self) -> Vec<Handoff> {
        self.uses.iter().filter_map(|u| {
            let p = u.copy.tr.as_ref()?;
            let (changed, from) = p.latest(&u.copy, u.first_on_list && u.preserve);
            let shared_changed = p.mapped.tiles.lock().unwrap_or_else(|e| e.into_inner()).activate_shared(u.copy.serial);
            (u.first_on_list && (changed || shared_changed)).then(|| Handoff { to: u.copy.clone(), from })
        }).collect()
    }
}

pub(crate) fn title_activation() {
    TITLE_ACTIVATIONS.fetch_add(1, Relaxed);
}

const HDR_CAST: [windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT; 2] =
    [DXGI_FORMAT_R32_UINT, DXGI_FORMAT_R9G9B9E5_SHAREDEXP];

fn hdr_device(device: &ID3D12Device, desc: &D3D12_RESOURCE_DESC) -> Option<ID3D12Device10> {
    (desc.Format == DXGI_FORMAT_R32_UINT
        && desc.SampleDesc.Count == 1
        && (desc.Flags.0 & (D3D12_RESOURCE_FLAG_ALLOW_DEPTH_STENCIL.0 | D3D12_RESOURCE_FLAG_DENY_SHADER_RESOURCE.0)) == 0
        && crate::resource::casting_support().1)
        .then(|| device.cast().ok()).flatten()
}

#[derive(Clone, Copy, Debug)]
pub(crate) enum ViewMiss {
    NoResource, Shape, Format, Access, BufferOnTexture, NoBuffer,
}

pub(crate) fn unmatched_view(why: ViewMiss) {
    UNMATCHED_VIEWS[why as usize].fetch_add(1, Relaxed);
}

pub(crate) fn note_buffer_view(address: u64, len: u64) {
    let Some(group) = enabled().then(|| group(address)).flatten() else { return };
    let base = address & !(PAGE - 1);
    let bytes = len.min(group.base + group.size - address);
    let pages = physical_pages(base as usize, (address - base + bytes).div_ceil(PAGE) as usize);
    let live = group.mapped.lock().unwrap_or_else(|e| e.into_inner());
    let texture = live.resources.iter().filter_map(Weak::upgrade).any(|m| {
        m.desc.Dimension != D3D12_RESOURCE_DIMENSION_BUFFER
            && (intersects(m.address, m.bytes, address as usize, bytes as usize) || {
                let tiles = m.tiles.lock().unwrap_or_else(|e| e.into_inner());
                pages.iter().flatten().any(|&page| {
                    tiles.footprint.get(tiles.footprint.partition_point(|entry| entry.page < page))
                        .is_some_and(|entry| entry.page == page)
                })
            })
    });
    unmatched_view(if texture { ViewMiss::BufferOnTexture } else { ViewMiss::NoBuffer });
}

pub(crate) fn resolved_hdr_view(copied: bool) {
    (if copied { &COPIED_VIEWS } else { &REINTERPRET_VIEWS }).fetch_add(1, Relaxed);
}

pub(crate) fn activate(
    list: &ID3D12GraphicsCommandList, copy: &HostTexture, from: &[Arc<HostTexture>], preserve: bool,
) {
    let Some(p) = &copy.tr else { return };
    if p.mapped.reserved {
        // SAFETY: open direct list and a live reserved resource in COMMON.
        unsafe { crate::barstat::rb(list, &[crate::alias_rt::aliasing_barrier(&copy.texture)]) };
        BARRIERS.fetch_add(1, Relaxed);
    }
    if !preserve || !from.iter().any(|src| src.tr.as_ref().is_some_and(|q| p.is_private() || q.is_private())) {
        return;
    }
    let reason = if let [src] = from && let Some(q) = &src.tr {
        if !p.same_console_bytes(q) {
            1
        } else if copy_private(list, src, copy, &q.mapped, &p.mapped) {
            HANDOFF_COPIES.fetch_add(1, Relaxed);
            return;
        } else {
            2
        }
    } else {
        0
    };
    HANDOFF_UNSUPPORTED[reason].fetch_add(1, Relaxed);
}

/// A preserved handoff between two views of the same console surface.
/// Subresources that already share standard tiles need no copy. The rest
/// can be copied as whole PC subresources, which also initialises metadata.
fn copy_private(
    list: &ID3D12GraphicsCommandList, from: &HostTexture, to: &HostTexture, src: &Mapped, dst: &Mapped,
) -> bool {
    let (a, b) = (&src.desc, &dst.desc);
    if a.Dimension != b.Dimension || a.Width != b.Width || a.Height != b.Height
        || a.DepthOrArraySize != b.DepthOrArraySize || a.MipLevels != b.MipLevels
        || a.SampleDesc != b.SampleDesc
        || crate::resource::family(a.Format.0 as u32) != crate::resource::family(b.Format.0 as u32)
    {
        return false;
    }
    let common = D3D12_RESOURCE_STATE_COMMON;
    let read = D3D12_RESOURCE_STATE_COPY_SOURCE;
    let write = D3D12_RESOURCE_STATE_COPY_DEST;
    // SAFETY: live resources, both in COMMON, whose descriptions were checked.
    unsafe {
        if !src.reserved || !dst.reserved {
            crate::barstat::rb(list, &[
                crate::host::transition(&from.texture, common, read),
                crate::host::transition(&to.texture, common, write),
            ]);
            gpu_mark!(list, Ours, "TR alias propagation");
            gpu_command!(list, Copy, CopyResource(&to.texture, &from.texture));
            crate::barstat::rb(list, &[
                crate::host::transition(&from.texture, read, common),
                crate::host::transition(&to.texture, write, common),
            ]);
        } else {
            for (i, (&a, &b)) in src.plan.private_subresources.iter().zip(&dst.plan.private_subresources).enumerate() {
                if a || b {
                    let subresource = i as u32;
                    let location = |texture: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::ManuallyDrop::new(std::mem::transmute_copy(texture)),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                    };
                    let barrier = |texture: &ID3D12Resource, before, after| D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(std::mem::transmute_copy(texture)),
                                Subresource: subresource, StateBefore: before, StateAfter: after,
                            }),
                        },
                    };
                    crate::barstat::rb(list, &[barrier(&from.texture, common, read), barrier(&to.texture, common, write)]);
                    gpu_mark!(list, Ours, "TR alias propagation");
                    gpu_command!(list, Copy, CopyTextureRegion(&location(&to.texture), 0, 0, 0, &location(&from.texture), None));
                    crate::barstat::rb(list, &[barrier(&from.texture, read, common), barrier(&to.texture, write, common)]);
                }
            }
        }
    }
    true
}

#[derive(Clone, Copy)]
pub(crate) enum Discard {
    Undefined,
    Flag,
}

impl Discard {
    pub(crate) fn from_barrier(before: u32, after: u32, flags: u32) -> Option<Self> {
        if after == u32::MAX {
            return None;
        }
        if flags & 1 != 0 {
            Some(Self::Flag)
        } else {
            (before == u32::MAX).then_some(Self::Undefined)
        }
    }
}

/// Runs at the title's barrier, with the copy in COMMON. The six words
/// name a single subresource (or all), or a mip/array/plane range.
pub(crate) fn discard(list: &ID3D12GraphicsCommandList, copy: &HostTexture, why: Discard, range: [u32; 6]) {
    let target = match copy.flags() & 7 {
        flags if flags & 2 != 0 => D3D12_RESOURCE_STATE_DEPTH_WRITE.0 as u32,
        flags if flags & 1 != 0 => D3D12_RESOURCE_STATE_RENDER_TARGET.0 as u32,
        _ => return,
    };
    let target = D3D12_RESOURCE_STATES(target as i32);
    let [first, mips, slice, slices, plane, planes] = range;
    // SAFETY: live resource. Subresource dimensions are those of the full PC copy.
    let desc = unsafe { copy.texture.GetDesc() };
    let levels = u32::from(desc.MipLevels);
    let layers = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
        1
    } else {
        u32::from(desc.DepthOrArraySize)
    };
    let mut format = D3D12_FEATURE_DATA_FORMAT_INFO { Format: desc.Format, PlaneCount: 0 };
    let Some(host) = crate::host::host_made() else { return };
    // SAFETY: the format info structure matches the feature.
    if unsafe {
        host.device.CheckFeatureSupport(D3D12_FEATURE_FORMAT_INFO, (&raw mut format).cast(), size_of_val(&format) as u32)
    }.is_err() {
        return;
    }
    let plane_count = u32::from(format.PlaneCount);
    let mut regions = Vec::new();
    if mips == 0 {
        if first != u32::MAX {
            if first >= levels * layers * plane_count { return; }
            regions.push((first, 1));
        }
    } else {
        if slices == 0 || planes == 0
            || first.saturating_add(mips) > levels
            || slice.saturating_add(slices) > layers
            || plane.saturating_add(planes) > plane_count
        {
            return;
        }
        for p in plane..plane + planes {
            for s in slice..slice + slices {
                regions.push((first + (p * layers + s) * levels, mips));
            }
        }
    }
    // SAFETY: open direct list, live copy, checked ranges, and a transition
    // to the state required by DiscardResource.
    unsafe {
        let common = D3D12_RESOURCE_STATE_COMMON;
        crate::barstat::rb(list, &[crate::host::transition(&copy.texture, common, target)]);
        if regions.is_empty() {
            list.DiscardResource(&copy.texture, None);
        }
        for (first, count) in regions {
            let region = D3D12_DISCARD_REGION { FirstSubresource: first, NumSubresources: count, ..Default::default() };
            list.DiscardResource(&copy.texture, Some(&region));
        }
        crate::barstat::rb(list, &[crate::host::transition(&copy.texture, target, common)]);
    }
    DISCARDS[why as usize].fetch_add(1, Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn log() {
    if !enabled() {
        return;
    }
    let [_, _, private_description, private_size, private_alignment, _,
        private_linear, private_subpage, private_format, private_planes, private_shape] =
        PRIVATE.each_ref().map(|n| n.load(Relaxed));
    let [view_no_resource, view_shape, view_format, view_access, view_buffer_on_texture, view_no_buffer] =
        UNMATCHED_VIEWS.each_ref().map(|n| n.load(Relaxed));
    let [owners, layout, host_desc] = HANDOFF_UNSUPPORTED.each_ref().map(|count| count.load(Relaxed));
    tracing::info!(
        groups = GROUPS.read().unwrap_or_else(|e| e.into_inner()).len(),
        heap_bytes = HEAP_BYTES.load(Relaxed),
        placed = 0, placed_bytes = 0,
        reserved_mapped = RESERVED_MAPPED.load(Relaxed), tiles_mapped = TILES_MAPPED.load(Relaxed),
        tiles_remapped = TILES_REMAPPED.load(Relaxed),
        private_bytes = PRIVATE_BYTES.load(Relaxed), private_tiles = PRIVATE_TILES.load(Relaxed),
        private_description, private_size, private_alignment, private_linear, private_subpage,
        private_format, private_planes, private_shape,
        handoff_copies = HANDOFF_COPIES.load(Relaxed), handoff_unsupported = owners + layout + host_desc,
        handoff_mixed_owners = owners, handoff_console_layout = layout, handoff_host_desc = host_desc,
        aliasing_barriers = BARRIERS.load(Relaxed), discards = discard_total(),
        discards_undefined = DISCARDS[Discard::Undefined as usize].load(Relaxed),
        discards_flag = DISCARDS[Discard::Flag as usize].load(Relaxed),
        title_activations = TITLE_ACTIVATIONS.load(Relaxed),
        unmatched_views = view_no_resource + view_shape + view_format + view_access + view_buffer_on_texture + view_no_buffer,
        view_no_resource, view_shape, view_format, view_access, view_buffer_on_texture, view_no_buffer,
        view_hdr_direct = REINTERPRET_VIEWS.load(Relaxed), view_hdr_copy = COPIED_VIEWS.load(Relaxed),
        "TR heap totals"
    );
}

#[cfg(any(test, feature = "diagnostics"))]
fn discard_total() -> u64 {
    DISCARDS.iter().map(|count| count.load(Relaxed)).sum()
}

#[cfg(test)]
pub(crate) fn test_totals() -> [u64; 3] {
    [RESERVED_MAPPED.load(Relaxed), BARRIERS.load(Relaxed), discard_total()]
}


#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{Desc, Dimension, Layout, Swizzle};

    #[test]
    fn tile_backing_matches_physical_page_and_native_layout() {
        let page = PhysicalPage { section: 2, index: CHUNK_TILES + 4 };
        let next = PhysicalPage { index: page.index + 1, ..page };
        // Two different title views over the same physical page have their
        // own bytes when one uses the driver's swizzle.
        let location = |page: PhysicalPage, layout| {
            let key = chunk(page, layout);
            (key, page.index - key.1)
        };
        let linear = location(page, TileLayout::Linear);
        let swizzled = location(page, TileLayout::Swizzled);
        let mut contents = BTreeMap::from([(linear, 4), (swizzled, 8)]);
        contents.insert(location(page, TileLayout::Linear), 16);
        assert_eq!(contents[&linear], 16);
        assert_eq!(contents[&swizzled], 8);
        assert_ne!(swizzled, location(next, TileLayout::Swizzled));
    }

    #[test]
    fn packed_float_tiles_keep_compatible_aliases_and_bound_the_heap_offset() {
        let mut desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Format: DXGI_FORMAT_R11G11B10_FLOAT,
            ..Default::default()
        };
        let colour = TileLayout::for_resource(&desc);
        assert_eq!(colour, TileLayout::PackedFloat);
        desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS;
        assert_eq!(TileLayout::for_resource(&desc), colour);
        desc.Format = DXGI_FORMAT_R32_UINT;
        let other = TileLayout::for_resource(&desc);
        assert_eq!(other, TileLayout::Swizzled);
        let mut slots = BTreeSet::new();
        for index in 0..=CHUNK_TILES * 2 {
            let page = PhysicalPage { section: 1, index };
            for layout in [colour, other, TileLayout::Linear] {
                let key = chunk(page, layout);
                let offset = index - key.1;
                assert!(offset < layout.chunk_tiles());
                assert!(slots.insert((key, offset)));
                assert_ne!(key, chunk(PhysicalPage { section: 2, index }, layout));
            }
        }
    }

    #[test]
    fn maps_standard_mips_in_driver_order_with_private_tail_tiles() {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d, width: 256, height: 256, depth: 1, mips: 5,
            element_bytes: 4, block: 1, samples: 1, swizzle: Swizzle::SW_64KB_S,
        }).unwrap();
        assert_eq!(layout.first_tail_mip, 2);
        let mut tilings = [D3D12_SUBRESOURCE_TILING::default(); 5];
        tilings[0] = D3D12_SUBRESOURCE_TILING {
            WidthInTiles: 2, HeightInTiles: 2, DepthInTiles: 1, StartTileIndexInOverallResource: 0,
        };
        tilings[1] = D3D12_SUBRESOURCE_TILING {
            WidthInTiles: 1, HeightInTiles: 1, DepthInTiles: 1, StartTileIndexInOverallResource: 4,
        };
        let shape = D3D12_TILE_SHAPE { WidthInTexels: 128, HeightInTexels: 128, DepthInTexels: 1 };
        let plan = Plan::texture(7, shape, &tilings, &layout, false, (layout.size / PAGE) as usize);
        assert_eq!(plan.pages, [Some(2), Some(3), Some(4), Some(5), Some(1), None, None]);
        assert_eq!(plan.private_subresources, [false, false, true, true, true]);
    }

    #[test]
    fn discards_only_undefined_or_explicitly_discarded_content() {
        assert!(Discard::from_barrier(0, 1, 0).is_none());
        assert!(Discard::from_barrier(0, u32::MAX, 1).is_none());
        assert!(matches!(Discard::from_barrier(u32::MAX, 1, 0), Some(Discard::Undefined)));
        assert!(matches!(Discard::from_barrier(0, 1, 1), Some(Discard::Flag)));
    }
}
