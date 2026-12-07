//! Engine resources use aligned first-fit ranges in 16 MiB device-local
//! blocks and 32 MiB upload blocks. A live allocation owns its range until
//! the last copy or graphics reader releases it. Larger requests own their
//! entire block and leave the allocator when they retire. RT buffers use
//! slices with the binding alignment inside a committed D3D12 buffer.
//! A recording owns each backing's write lease until list retirement.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Arc, Mutex, Weak};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows::Win32::Foundation::E_INVALIDARG;

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{Error, Interface, Result};

/// Ask the host device to make a newly created DEFAULT engine pool block
/// resident (non-blocking `EnqueueMakeResident` when deferred residency is
/// active) so descriptors and queues wait on it without stalling every block
/// creation inline.
fn ensure_block_resident(device: &ID3D12Device, object: &impl Interface) -> Result<()> {
    if crate::host::host_made().is_some_and(|h| h.device.as_raw() == device.as_raw()) {
        crate::host::resident_soon(device, object, true)
    } else {
        crate::host::resident(device, object)
    }
}

#[cfg(feature = "diagnostics")]
use crate::procmem::pandora_owners::{self as owners, GpuOwner};
#[cfg(feature = "diagnostics")]
use crate::host::memory_trace_enabled;

pub(super) const LOCAL_BYTES: u64 = 16 << 20;
pub(super) const UPLOAD_BYTES: u64 = 32 << 20;

/// A command list may still be recorded when another queue wants the
/// same backing. D3D12 permits concurrent readers of disjoint ranges
/// together with one writer, so admission is by recording until retirement.
#[derive(Default)]
pub(super) struct RtWriter(AtomicBool);

impl RtWriter {
    pub(super) fn retire(&self) {
        self.0.store(true, Ordering::Release);
    }
}

struct Free {
    ranges: BTreeMap<u64, u64>,
    by_size: BTreeSet<(u64, u64)>,
    writer: Weak<RtWriter>,
    #[cfg(feature = "diagnostics")]
    rt: BTreeMap<u64, (u64, u64)>,
}

impl Free {
    fn new(bytes: u64) -> Self {
        Self {
            ranges: BTreeMap::from([(0, bytes)]),
            by_size: BTreeSet::from([(bytes, 0)]),
            writer: Weak::new(),
            #[cfg(feature = "diagnostics")]
            rt: BTreeMap::new(),
        }
    }

    fn largest(&self) -> u64 {
        self.by_size.last().map_or(0, |&(len, _)| len)
    }

    fn insert_range(&mut self, start: u64, end: u64) {
        self.ranges.insert(start, end);
        self.by_size.insert((end - start, start));
    }

    fn remove_range(&mut self, start: u64) -> Option<u64> {
        let end = self.ranges.remove(&start)?;
        self.by_size.remove(&(end - start, start));
        Some(end)
    }

    fn take(&mut self, bytes: u64, align: u64) -> Option<u64> {
        let &(len, start) = self.by_size.range((bytes, 0)..).find(|&&(len, start)| {
            (start + len).saturating_sub(start.next_multiple_of(align)) >= bytes
        })?;
        let offset = start.next_multiple_of(align);
        self.split(start, start + len, offset, bytes);
        Some(offset)
    }

    fn split(&mut self, start: u64, end: u64, offset: u64, bytes: u64) {
        self.remove_range(start);
        if start < offset {
            self.insert_range(start, offset);
        }
        if offset + bytes < end {
            self.insert_range(offset + bytes, end);
        }
    }

    fn best_rt_range(&self, bytes: u64, align: u64) -> Option<(u64, u64)> {
        let mut best: Option<(u64, u64)> = None;
        let pad = align.saturating_sub(1);
        for &(len, start) in self.by_size.range((bytes, 0)..) {
            if let Some((_, best_slack)) = best
                && len.saturating_sub(bytes) >= best_slack.saturating_add(pad)
            {
                break;
            }
            let end = start + len;
            let at = start.next_multiple_of(align);
            if let Some(slack) = end.checked_sub(at).and_then(|avail| avail.checked_sub(bytes)) {
                if best.is_none_or(|(_, b)| slack < b) {
                    best = Some((at, slack));
                    if slack == 0 {
                        break;
                    }
                }
            }
        }
        best
    }

    fn put(&mut self, mut start: u64, mut end: u64) {
        #[cfg(feature = "diagnostics")]
        self.rt.remove(&start);
        if let Some((&previous, &until)) = self.ranges.range(..start).next_back()
            && until == start
        {
            self.remove_range(previous);
            start = previous;
        }
        if let Some(next) = self.remove_range(end) {
            end = next;
        }
        self.insert_range(start, end);
    }
}

pub(super) struct Block<T> {
    pub(super) value: T,
    free: Mutex<Free>,
    largest: AtomicU64,
}

pub(super) struct Allocation<T> {
    pub(super) block: Arc<Block<T>>,
    pub(super) offset: u64,
    bytes: u64,
    #[cfg(feature = "diagnostics")]
    payload: Option<owners::Payload>,
}

impl<T> Allocation<T> {
    fn new(block: Arc<Block<T>>, offset: u64, bytes: u64) -> Self {
        Self { block, offset, bytes, #[cfg(feature = "diagnostics")] payload: None }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn rt_key(&self) -> (usize, u64) {
        (Arc::as_ptr(&self.block) as usize, self.offset)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn note_rt_payload(&mut self, kind: owners::RtPayload, bytes: u64) {
        self.note_payload(kind, bytes);
        if memory_trace_enabled() {
            self.block.free.lock().unwrap_or_else(|e| e.into_inner()).rt.insert(self.offset, (self.bytes, bytes));
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn note_payload(&mut self, kind: owners::RtPayload, bytes: u64) {
        self.payload = Some(owners::Payload::new(kind, bytes));
    }
}

impl<T> Drop for Allocation<T> {
    fn drop(&mut self) {
        let mut free = self.block.free.lock().unwrap_or_else(|e| e.into_inner());
        free.put(self.offset, self.offset + self.bytes);
        self.block.largest.store(free.largest(), Ordering::Release);
    }
}

pub(super) struct Pool<T> {
    bytes: u64,
    blocks: Mutex<Vec<Arc<Block<T>>>>,
    #[cfg(feature = "diagnostics")]
    dedicated_rt: Mutex<Vec<(std::sync::Weak<Block<T>>, u64)>>,
}

impl<T> Pool<T> {
    pub(super) const fn new(bytes: u64) -> Self {
        Self { bytes, blocks: Mutex::new(Vec::new()),
            #[cfg(feature = "diagnostics")] dedicated_rt: Mutex::new(Vec::new()) }
    }

    pub(super) fn allocate(&self, bytes: u64, align: u64, create: impl FnOnce(u64) -> Result<T>)
        -> Result<Allocation<T>>
    {
        self.allocate_inner(bytes, align, None, create)
    }

    fn allocate_inner(&self, bytes: u64, align: u64, writer: Option<&Arc<RtWriter>>, create: impl FnOnce(u64) -> Result<T>)
        -> Result<Allocation<T>>
    {
        debug_assert!(bytes > 0 && align.is_power_of_two());
        let mut blocks = self.blocks.lock().unwrap_or_else(|e| e.into_inner());
        if bytes <= self.bytes {
            if let Some(writer) = writer {
                if let Some(allocation) = Self::reuse_rt(&blocks, bytes, align, writer) {
                    return Ok(allocation);
                }
            } else {
                for block in blocks.iter() {
                    if block.largest.load(Ordering::Acquire) < bytes {
                        continue;
                    }
                    let mut free = block.free.lock().unwrap_or_else(|e| e.into_inner());
                    if let Some(offset) = free.take(bytes, align) {
                        block.largest.store(free.largest(), Ordering::Release);
                        return Ok(Allocation::new(block.clone(), offset, bytes));
                    }
                }
            }
        }
        let mut size = self.bytes.max(bytes);
        let mut free = if let Some(writer) = writer {
            size = size.checked_next_multiple_of(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64)
                .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
            let mut free = Free::new(size);
            free.writer = Arc::downgrade(writer);
            free
        } else {
            Free::new(size)
        };
        let offset = free.take(bytes, align).expect("a new block fits the requested range");
        let largest = free.largest();
        let block = Arc::new(Block { value: create(size)?, free: Mutex::new(free), largest: AtomicU64::new(largest) });
        if bytes <= self.bytes {
            blocks.push(block.clone());
        }
        #[cfg(feature = "diagnostics")]
        if writer.is_some() && memory_trace_enabled() && bytes > self.bytes {
            self.dedicated_rt.lock().unwrap_or_else(|e| e.into_inner()).push((Arc::downgrade(&block), size));
        }
        Ok(Allocation::new(block, offset, bytes))
    }

    fn reuse_rt(blocks: &[Arc<Block<T>>], bytes: u64, align: u64, writer: &Arc<RtWriter>) -> Option<Allocation<T>> {
        let mut best = None;
        let mut best_slack = u64::MAX;
        for block in blocks {
            if block.largest.load(Ordering::Acquire) < bytes {
                continue;
            }
            let free = block.free.lock().unwrap_or_else(|e| e.into_inner());
            if free.writer.as_ptr() != Arc::as_ptr(writer)
                && free.writer.upgrade().is_some_and(|last| !last.0.load(Ordering::Acquire))
            {
                continue;
            }
            if let Some((at, slack)) = free.best_rt_range(bytes, align) && slack < best_slack {
                best = Some((block, at));
                best_slack = slack;
                if slack == 0 {
                    break;
                }
            }
        }
        let (block, at) = best?;
        let mut free = block.free.lock().unwrap_or_else(|e| e.into_inner());
        // The pool lock excludes another allocator. Retirement can only
        // widen the free interval that was selected above.
        let (&start, &end) = free.ranges.range(..=at).next_back()?;
        debug_assert!(end - at >= bytes);
        free.split(start, end, at, bytes);
        block.largest.store(free.largest(), Ordering::Release);
        if free.writer.as_ptr() != Arc::as_ptr(writer) {
            free.writer = Arc::downgrade(writer);
        }
        Some(Allocation::new(block.clone(), at, bytes))
    }

    /// Keep up to `keep` spare empty blocks for reuse so recently freed VRAM
    /// blocks are not immediately destroyed (`D3DKMTDestroyAllocation2`) while
    /// GPU readers may still be in flight or on the next streaming burst.
    fn trim_keeping(&self, keep: usize) {
        let mut kept = 0usize;
        let gone: Vec<_> = self.blocks.lock().unwrap_or_else(|e| e.into_inner())
            .extract_if(.., |block| {
                if Arc::strong_count(block) != 1 {
                    return false;
                }
                if kept < keep {
                    kept += 1;
                    false
                } else {
                    true
                }
            })
            .collect();
        drop(gone);
    }

    #[cfg(test)]
    fn trim(&self) {
        self.trim_keeping(1);
    }

    fn trim_with_spare(&self, spare: &mut bool) {
        let gone: Vec<_> = self.blocks.lock().unwrap_or_else(|e| e.into_inner())
            .extract_if(.., |block| Arc::strong_count(block) == 1 && std::mem::replace(spare, true))
            .collect();
        drop(gone);
    }

    #[cfg(feature = "diagnostics")]
    fn rt_blocks(&self, current: &std::collections::HashSet<(usize, u64)>, per_block: &mut Vec<[u64; 9]>) {
        let blocks = self.blocks.lock().unwrap_or_else(|e| e.into_inner());
        let mut dedicated = self.dedicated_rt.lock().unwrap_or_else(|e| e.into_inner());
        dedicated.retain(|(block, _)| block.strong_count() != 0);
        for (block, capacity, exclusive) in blocks.iter().map(|block| (block.clone(), self.bytes, false))
            .chain(dedicated.iter().filter_map(|(block, size)| Some((block.upgrade()?, *size, true))))
        {
            let addr = Arc::as_ptr(&block) as usize;
            let free = block.free.lock().unwrap_or_else(|e| e.into_inner());
            let mut placed = 0;
            let mut payload = 0;
            let mut current_bytes = 0;
            for (&offset, &(reserved, bytes)) in &free.rt {
                placed += reserved;
                payload += bytes;
                if current.contains(&(addr, offset)) {
                    current_bytes += bytes;
                }
            }
            let free_bytes = free.ranges.iter().map(|(start, end)| end - start).sum::<u64>();
            let spare = if free_bytes == capacity { capacity } else { 0 };
            // A dedicated backing has no reusable slices. Charge its
            // trailing D3D12 allocation alignment to this live placement.
            let tail_alignment = if exclusive && placed != 0 { free_bytes } else { 0 };
            let (ranges, largest) = if tail_alignment != 0 { (0, 0) } else {
                (free.ranges.len() as u64, free.ranges.iter().map(|(start, end)| end - start).max().unwrap_or(0))
            };
            // A placement may be between allocation and payload registration.
            let unclassified = capacity - free_bytes - placed;
            let padding = placed - payload + tail_alignment;
            let retained = payload - current_bytes;
            per_block.push([capacity, current_bytes, retained, padding, free_bytes - tail_alignment, spare,
                unclassified, ranges, largest]);
        }
    }

    #[cfg(feature = "diagnostics")]
    fn reserved(&self) -> u64 {
        self.blocks.lock().unwrap_or_else(|e| e.into_inner()).len() as u64 * self.bytes
    }
}

pub(super) struct Buffer {
    pub(super) resource: ID3D12Resource,
    pub(super) gpu: u64,
    mapped: usize,
}

impl Buffer {
    fn new(device: &ID3D12Device, bytes: u64, upload: bool) -> Result<Self> {
        let (kind, state) = if upload {
            (D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)
        } else {
            (D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON)
        };
        let buffer = Self::create(device, bytes, kind, state, D3D12_RESOURCE_FLAG_NONE, !upload)?;
        crate::host::name(&buffer.resource, || format!(
            "engine {} {bytes:#x}", if upload { "staging" } else { "geometry" }
        ));
        #[cfg(feature = "diagnostics")]
        owners::buffer(&buffer.resource, if upload { GpuOwner::EngineStaging } else { GpuOwner::EngineGeometry }, bytes);
        Ok(buffer)
    }

    fn create(device: &ID3D12Device, bytes: u64, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES,
        flags: D3D12_RESOURCE_FLAGS, wait_resident: bool,
    ) -> Result<Self> {
        let mut resource = None;
        let heap_flags = if wait_resident {
            crate::host::not_resident()
        } else {
            D3D12_HEAP_FLAG_NONE
        };
        // SAFETY: fresh allocations belong to this device. Upload mappings
        // stay valid while the resource is alive and are never CPU-read.
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() }, heap_flags,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1,
                    DepthOrArraySize: 1, MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default()
                }, state, None, &mut resource,
            )?;
            let resource: ID3D12Resource = resource.ok_or_else(Error::empty)?;
            if wait_resident {
                ensure_block_resident(device, &resource)?;
            }
            let mut mapped = std::ptr::null_mut();
            if kind == D3D12_HEAP_TYPE_UPLOAD {
                resource.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut mapped))?;
            }
            Ok(Self { gpu: resource.GetGPUVirtualAddress(), resource, mapped: mapped as usize })
        }
    }
}

pub(super) type Geometry = Allocation<Buffer>;
pub(super) type GeometryPool = Pool<Buffer>;
static GEOMETRY: GeometryPool = Pool::new(LOCAL_BYTES);
static STAGING: Pool<Buffer> = Pool::new(UPLOAD_BYTES);
static IMAGES: Pool<ImageBlock> = Pool::new(LOCAL_BYTES);
pub(super) type RtAllocation = Allocation<Buffer>;
pub(super) type RtPool = Pool<Buffer>;

// Small blocks limit the tail pinned by sparse current generations.
pub(super) const RT_BLOCK_BYTES: u64 = 512 << 10;
static RT_GEOMETRY: [RtPool; 3] = [const { Pool::new(RT_BLOCK_BYTES) }; 3];
static RT_RESULTS: [RtPool; 5] = [
    Pool::new(1 << 20),           // TLAS generations turn over together.
    // Rare refit-compatible originals can pin a block with one tiny result.
    Pool::new(D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64),
    Pool::new(RT_BLOCK_BYTES),    // Uncompacted BLAS.
    Pool::new(RT_BLOCK_BYTES),    // Original BLAS results awaiting compaction.
    Pool::new(2 << 20),           // Compact copies mostly remain published.
];

#[derive(Clone, Copy)]
pub(super) enum RtGeometryLife {
    Build,
    Refit,
    Scene,
}

impl RtGeometryLife {
    #[cfg(not(test))]
    pub(super) fn pool(self) -> &'static RtPool {
        &RT_GEOMETRY[self as usize]
    }
}

#[derive(Clone, Copy)]
pub(super) enum RtResultLife {
    Top,
    Refit,
    Build,
    Precompact,
    Compact,
}

impl RtResultLife {
    #[cfg(not(test))]
    pub(super) fn pool(self) -> &'static RtPool {
        &RT_RESULTS[self as usize]
    }
}

pub(super) fn rt_buffer(pool: &RtPool, device: &ID3D12Device, bytes: u64, writer: &Arc<RtWriter>, as_result: bool)
    -> Result<RtAllocation>
{
    let (align, state) = if as_result {
        (D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT, D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE)
    } else {
        (D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT, D3D12_RESOURCE_STATE_COMMON)
    };
    let align = u64::from(align);
    let slice_bytes = bytes.checked_next_multiple_of(align).filter(|&size| size != 0)
        .ok_or_else(|| Error::from_hresult(E_INVALIDARG))?;
    let wait_resident = std::ptr::eq(pool, &RT_RESULTS[RtResultLife::Top as usize]);
    pool.allocate_inner(slice_bytes, align, Some(writer), |size| {
        let buffer = Buffer::create(device, size, D3D12_HEAP_TYPE_DEFAULT, state, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, wait_resident)?;
        crate::host::name(&buffer.resource, || format!(
            "engine RT {} {size:#x}", if as_result { if wait_resident { "TLAS" } else { "BLAS" } } else { "geometry" }
        ));
        #[cfg(feature = "diagnostics")]
        owners::track(&buffer.resource, if as_result { GpuOwner::NativeAs } else { GpuOwner::NativeRtGeometry }, size);
        Ok(buffer)
    })
}

pub(super) fn geometry(device: &ID3D12Device, bytes: u64) -> Result<Geometry> {
    geometry_in(&GEOMETRY, device, bytes)
}

pub(super) fn geometry_in(pool: &GeometryPool, device: &ID3D12Device, bytes: u64) -> Result<Geometry> {
    pool.allocate(bytes, 16, |size| Buffer::new(device, size, false))
}

pub(super) struct Staging(Allocation<Buffer>);

impl Staging {
    pub(super) fn new(device: &ID3D12Device, bytes: u64, align: u64) -> Result<Self> {
        Self::in_pool(&STAGING, device, bytes, align)
    }

    pub(super) fn in_pool(pool: &Pool<Buffer>, device: &ID3D12Device, bytes: u64, align: u64) -> Result<Self> {
        pool.allocate(bytes, align, |size| Buffer::new(device, size, true)).map(Self)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn note_payload(&mut self, kind: owners::RtPayload) {
        self.0.note_payload(kind, self.0.bytes);
    }

    pub(super) fn resource(&self) -> &ID3D12Resource {
        &self.0.block.value.resource
    }

    pub(super) fn offset(&self) -> u64 {
        self.0.offset
    }

    pub(super) fn backing_bytes(&self) -> u64 {
        // SAFETY: this live allocation holds the upload buffer.
        unsafe { self.resource().GetDesc() }.Width
    }

    pub(super) fn address(&self) -> u64 {
        self.0.block.value.gpu + self.0.offset
    }

    pub(super) fn write_words(&mut self, words: &[u32]) {
        // SAFETY: u32 words have no padding, and the immutable slice
        // keeps the source live for the byte copy.
        let bytes = unsafe { std::slice::from_raw_parts(words.as_ptr().cast(), size_of_val(words)) };
        self.bytes_mut().copy_from_slice(bytes);
    }

    pub(super) fn bytes_mut(&mut self) -> &mut [u8] {
        let at = self.0.block.value.mapped + self.0.offset as usize;
        // SAFETY: this live allocation exclusively owns this mapped range.
        unsafe { std::slice::from_raw_parts_mut(at as *mut u8, self.0.bytes as usize) }
    }
}

pub(super) struct ImageBlock {
    heap: ID3D12Heap,
    residency: u64,
}

pub(super) type Image = Allocation<ImageBlock>;

impl Image {
    pub(super) fn settle_residency(&self) -> Result<()> {
        crate::host::settle_through(self.block.value.residency)
    }
}

pub(super) fn image(device: &ID3D12Device, mut desc: D3D12_RESOURCE_DESC)
    -> Result<(ID3D12Resource, Option<Image>, u64)>
{
    const SMALL: u64 = D3D12_SMALL_RESOURCE_PLACEMENT_ALIGNMENT as u64;
    const DEFAULT: u64 = D3D12_DEFAULT_RESOURCE_PLACEMENT_ALIGNMENT as u64;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default()
    };
    // SAFETY: one valid sampled image description, live through the query.
    let mut info = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
    if info.SizeInBytes <= DEFAULT {
        desc.Alignment = SMALL;
        // SAFETY: one description with the optional small alignment. The
        // runtime reports UINT64_MAX when the layout cannot use it.
        let small = unsafe { device.GetResourceAllocationInfo(0, &[desc]) };
        if small.Alignment == SMALL && small.SizeInBytes != u64::MAX {
            info = small;
        } else {
            desc.Alignment = 0;
        }
    }
    let bytes = info.SizeInBytes;
    let state = D3D12_RESOURCE_STATE_COMMON;
    let mut texture: Option<ID3D12Resource> = None;
    // SAFETY: both allocation paths create fresh memory or own a disjoint
    // heap interval with the alignment and extent required by this device.
    let placement = unsafe {
        if bytes <= LOCAL_BYTES {
            let allocation = IMAGES.allocate(bytes, info.Alignment, |size| {
                let mut block = None;
                device.CreateHeap(&D3D12_HEAP_DESC {
                    SizeInBytes: size, Properties: heap, Alignment: DEFAULT,
                    Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES | crate::host::not_resident(),
                }, &mut block)?;
                let block: ID3D12Heap = block.ok_or_else(Error::empty)?;
                // No descriptor or copy can name this private image before
                // its upload. Keep the dependency with the whole block so
                // a second thread using another range observes it too.
                let residency = if crate::host::host_made().is_some_and(|h| h.device.as_raw() == device.as_raw()) {
                    crate::host::enqueue_residency(device, &block, true)?
                } else {
                    crate::host::resident(device, &block)?;
                    0
                };
                crate::host::name(&block, || format!("engine images heap {size:#x}"));
                // Charge the heap once regardless of how many placed images share it.
                #[cfg(feature = "diagnostics")]
                owners::track(&block, GpuOwner::EngineImages, size);
                Ok(ImageBlock { heap: block, residency })
            })?;
            device.CreatePlacedResource(&allocation.block.value.heap, allocation.offset, &desc, state, None, &mut texture)?;
            Some(allocation)
        } else {
            device.CreateCommittedResource(&heap, crate::host::not_resident(), &desc, state, None, &mut texture)?;
            if let Some(ref tex) = texture {
                ensure_block_resident(device, tex)?;
                crate::host::name(tex, || format!("engine committed image {bytes:#x}"));
            }
            None
        }
    };
    let texture = texture.ok_or_else(Error::empty)?;
    #[cfg(feature = "diagnostics")]
    if placement.is_none() {
        owners::track(&texture, GpuOwner::EngineImages, bytes);
    }
    Ok((texture, placement, bytes))
}

pub(crate) fn keep_vram_blocks() -> bool {
    if !crate::host::keep_freed() || crate::residency::critical_commit() {
        return false;
    }
    static LAST_FRAME: AtomicU64 = AtomicU64::new(0);
    static UNDER_BUDGET: AtomicBool = AtomicBool::new(true);
    let frame = crate::frame::current();
    let prev = LAST_FRAME.load(Ordering::Relaxed);
    if frame.saturating_sub(prev) >= 60 && LAST_FRAME.compare_exchange(prev, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
        let ok = crate::host::host_made()
            .and_then(crate::host::Host::video_memory_groups)
            .is_none_or(|[local, _]| local[0] == 0 || local[1].saturating_mul(100) < local[0].saturating_mul(85));
        UNDER_BUDGET.store(ok, Ordering::Relaxed);
    }
    UNDER_BUDGET.load(Ordering::Relaxed)
}

pub(super) fn trim() {
    let keep = keep_vram_blocks();
    let staging_keep = if !crate::host::keep_freed() || crate::residency::critical_commit() {
        0
    } else if crate::residency::pressured() {
        1
    } else if crate::residency::host_room_low() {
        2
    } else {
        4
    };
    STAGING.trim_keeping(staging_keep);
    if keep {
        // Respect VICTORY_KEEP_FREED while VRAM is below 85% of budget: retain
        // idle pool blocks (bounded) to avoid both premature D3D12 allocation
        // destruction page faults and per-frame RT buffer churn.
        GEOMETRY.trim_keeping(32);
        IMAGES.trim_keeping(32);
        for pools in [&RT_GEOMETRY[..], &RT_RESULTS[..]] {
            for pool in pools {
                pool.trim_keeping(64);
            }
        }
        return;
    }
    GEOMETRY.trim_keeping(1);
    IMAGES.trim_keeping(1);
    for pools in [&RT_GEOMETRY[..], &RT_RESULTS[..]] {
        let mut spare = false;
        for pool in pools {
            pool.trim_with_spare(&mut spare);
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn log_rt() {
    if memory_trace_enabled() {
        let current = crate::dxr::native::engine::current_rt_allocations();
        for (pool, pools) in [("converted", &RT_GEOMETRY[..]), ("as", &RT_RESULTS[..])] {
            let mut per_block = Vec::new();
            let mut class_blocks = Vec::new();
            for class in pools {
                let before = per_block.len();
                class.rt_blocks(&current, &mut per_block);
                class_blocks.push(per_block.len() - before);
            }
            let mut summary = [0; 7];
            for block in &per_block {
                for (sum, bytes) in summary.iter_mut().zip(block) {
                    *sum += bytes;
                }
            }
            let [capacity, current_bytes, retained, padding, free_bytes, spare, unclassified] = summary;
            tracing::info!(pool, capacity, current_bytes, retained, padding, free_bytes, spare, unclassified,
                blocks = per_block.len(), "memory owners: RT pool placement in bytes");
            // Rows follow summary order and append the free-range count and largest interval.
            tracing::info!(pool, classes = ?class_blocks, ranges = ?per_block, "memory owners: RT pool blocks in bytes");
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn reserved() -> (u64, u64, u64) {
    (STAGING.reserved(), GEOMETRY.reserved(), IMAGES.reserved())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rt_writers_reuse_live_backing_only_after_the_previous_recording_retires() {
        let pool = Pool::new(RT_BLOCK_BYTES);
        let first = Arc::new(RtWriter::default());
        let next = Arc::new(RtWriter::default());
        let take = |writer| pool.allocate_inner(256, 256, Some(writer), |_| Ok(())).unwrap();
        let a = take(&first);
        let b = take(&first);
        assert!(Arc::ptr_eq(&a.block, &b.block));
        assert_eq!((a.offset, b.offset), (0, 256));
        let c = take(&next);
        assert!(!Arc::ptr_eq(&a.block, &c.block));
        first.retire();
        drop(b);
        let d = take(&next);
        assert!(Arc::ptr_eq(&a.block, &d.block));
        assert_eq!(d.offset, 256);
        drop((a, c, d));
        pool.trim();
        assert_eq!(pool.blocks.lock().unwrap().len(), 1);
    }

    #[test]
    fn first_fit_splits_both_sides_and_coalesces_neighbours() {
        let mut free = Free::new(1024);
        assert_eq!(free.take(40, 16), Some(0));
        assert_eq!(free.take(100, 64), Some(64));
        assert_eq!(free.take(24, 8), Some(40));
        free.put(0, 40);
        free.put(64, 164);
        free.put(40, 64);
        assert_eq!(free.take(1024, 512), Some(0));
        assert!(free.take(1, 1).is_none());
    }
}
