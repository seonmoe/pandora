//! Title-owned, persistently mapped GPU_UPLOAD buffers (VICTORY_UNIFIED=1).
//! Start with the independently committed WC graphics heap (H2). Its
//! overlapping buffer views can share one native resource. The RTX 5090
//! put an unrestricted H2 CPU mapping above 2 TiB. N101/N102 later got
//! below 1 TiB, but H2's allocator returned null during startup. Keep the
//! mapping in the same window as XMem's RAM path so native and shader code
//! can use the same address, and give it the same zero-on-commit guarantee.

use std::collections::BTreeMap;
use std::ffi::c_void;
use std::sync::{Arc, RwLock};
use std::sync::atomic::{AtomicU64, Ordering::{Acquire, Relaxed, Release}};
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows_sys::Win32::System::Memory::{
    MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS,
    VirtualAlloc, VirtualFree, VirtualQuery,
};
use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};

use crate::shadow::Shadow;

const ALIGNMENT: u64 = 64 << 10;
/// H2's CPU pointer can also be packed by native title code into a 40-bit
/// console address, before a D3D12.X call can translate it.
pub const H2_CPU_ADDRESS_MAX: usize = (1 << 40) - 1;
/// The directory's final page is the null entry for out-of-range addresses.
pub const GPU_ADDRESS_MAX: usize = (victory_shader::emit::MEMORY_PAGES as usize - 1) * ALIGNMENT as usize - 1;

struct Ranges {
    cpu: BTreeMap<u64, Arc<Shadow>>,
    gpu: BTreeMap<u64, Arc<Shadow>>,
}

impl Ranges {
    fn overlaps(&self, at: u64, len: u64) -> bool {
        let end = at.saturating_add(len.max(1));
        [&self.cpu, &self.gpu].into_iter().any(|map| {
            map.range(..end).next_back().is_some_and(|(&start, s)| start + s.span().1 > at)
        })
    }
}

static RANGES: RwLock<Ranges> = RwLock::new(Ranges { cpu: BTreeMap::new(), gpu: BTreeMap::new() });
/// [nv-draw] Changes of [`RANGES`], moved after each (`crate::pandora_draw_fast`).
static GENERATION: AtomicU64 = AtomicU64::new(1);

/// [nv-draw] See [`GENERATION`].
pub(crate) fn generation() -> u64 {
    GENERATION.load(std::sync::atomic::Ordering::SeqCst)
}
static BYTES: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);
static CPU_READS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub fn enabled() -> bool {
    victory_shader::emit::constants_primary()
}

pub(crate) fn active() -> bool {
    BYTES.load(Acquire) != 0
}

/// Publish write-combined stores on the thread handing off title work.
pub(crate) fn publish() {
    if active() {
        fence_wc();
    }
}

pub(crate) fn fence_wc() {
    // SAFETY: SFENCE is available on x86-64.
    unsafe { std::arch::x86_64::_mm_sfence() };
}

pub(crate) fn fits(at: u64, len: u64, low: u64, high: u64, alignment: u64) -> bool {
    at != 0 && at >= low && at.is_multiple_of(alignment) && len != 0
        && at.checked_add(len - 1).is_some_and(|last| last <= high)
}

fn system_info() -> SYSTEM_INFO {
    let mut info = SYSTEM_INFO::default();
    // SAFETY: GetSystemInfo fills the local structure.
    unsafe { GetSystemInfo(&mut info) };
    info
}

fn virtual_region(at: usize) -> windows::core::Result<MEMORY_BASIC_INFORMATION> {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: queries the address without dereferencing it and fills the local structure.
    let read = unsafe { VirtualQuery(at as *const _, &mut info, size_of_val(&info)) };
    if read == 0 { Err(windows::core::Error::from_thread()) } else { Ok(info) }
}

/// VA reservations held through native heap creation and mapping.
struct MappingReservations(Vec<*mut c_void>);

impl MappingReservations {
    fn reserve(&mut self, mut at: usize, top: usize) -> windows::core::Result<()> {
        let system = system_info();
        let granularity = system.dwAllocationGranularity as usize;
        let mut retries = 32u32;
        while at < top {
            let info = virtual_region(at)?;
            let end = (info.BaseAddress as usize + info.RegionSize).min(top);
            if info.State == MEM_FREE {
                // VirtualAlloc rounds the address down. Round up here to
                // keep clear of any allocation before this free region.
                let start = at.next_multiple_of(granularity);
                if start < end {
                    // SAFETY: requests a fresh VA reservation at an aligned address.
                    let base = unsafe { VirtualAlloc(start as *const _, end - start, MEM_RESERVE, PAGE_NOACCESS) };
                    if base.is_null() {
                        // Concurrent pipeline compilation threads may split free regions repeatedly.
                        if retries > 0 {
                            retries -= 1;
                            continue;
                        }
                        return Err(windows::core::Error::from_thread());
                    }
                    self.0.push(base);
                }
            }
            retries = 32;
            at = end;
        }
        Ok(())
    }
}

impl Drop for MappingReservations {
    fn drop(&mut self) {
        for &base in &self.0 {
            // SAFETY: base is the address returned by our reservation.
            if unsafe { VirtualFree(base, 0, MEM_RELEASE) } == 0 {
                let error = windows::core::Error::from_thread();
                tracing::warn!(address = format_args!("{:#x}", base as usize), %error,
                    "could not release native CPU address reservation");
            }
        }
    }
}

/// On the RTX 5090, starting at CreatePlacedResource or Map still gave a
/// high CPU address. Start at CreateHeap and release as soon as Map returns.
pub(crate) fn steer_h2_mapping(
    high: usize,
    map: impl FnOnce() -> windows::core::Result<*mut c_void>,
) -> windows::core::Result<*mut c_void> {
    let started = Instant::now();
    let mut reservations = MappingReservations(Vec::with_capacity(64));
    let top = system_info().lpMaximumApplicationAddress as usize + 1;
    let reserved = reservations.reserve(high + 1, top);
    let reserve_time = started.elapsed();
    let mapped = reserved.and_then(|()| map());
    let release_started = Instant::now();
    let regions = reservations.0.len();
    drop(reservations);
    let steering_us = (reserve_time + release_started.elapsed()).as_micros() as u64;
    let window_us = started.elapsed().as_micros() as u64;
    let cpu = mapped.as_ref().map_or(0, |&at| at as usize);
    tracing::info!(cpu = format_args!("{cpu:#x}"), limit = format_args!("{high:#x}"),
        regions, steering_us, window_us,
        "H2 GPU_UPLOAD CPU address steering");
    #[cfg(test)]
    eprintln!("H2 GPU_UPLOAD Map {cpu:#x}, {regions} reservations, steering {steering_us} us, window {window_us} us");
    mapped
}

/// A request without a fixed base can leave its whole requested VA range
/// free. Restrict mappings outside it while leaving room inside it for
/// concurrent process allocations, including driver pipeline compilation.
pub(crate) fn steer_graphics_mapping(
    low: usize, high: usize,
    map: &mut dyn FnMut() -> windows::core::Result<*mut c_void>,
) -> windows::core::Result<*mut c_void> {
    let system = system_info();
    let mut reservations = MappingReservations(Vec::with_capacity(64));
    reservations.reserve(system.lpMinimumApplicationAddress as usize, low)?;
    reservations.reserve(high.saturating_add(1), system.lpMaximumApplicationAddress as usize + 1)?;
    map()
}

/// A reserved CPU VA range that keeps the console GPU addresses distinct
/// from all CPU mappings. Its bytes live in the GPU_UPLOAD buffer.
pub(crate) struct GpuAddress(u64, pub(crate) Arc<crate::recording_slots::ObjectSlot>);

impl GpuAddress {
    fn reserve(size: u64, low: u64, high: u64, alignment: u64) -> Option<Self> {
        use windows_sys::Win32::System::Memory::{
            MEM_ADDRESS_REQUIREMENTS, MEM_EXTENDED_PARAMETER, MEM_RESERVE, MemExtendedParameterAddressRequirements,
            PAGE_NOACCESS, VirtualAlloc2,
        };
        const MEM_TOP_DOWN: u32 = 0x10_0000;
        let mut requirements = MEM_ADDRESS_REQUIREMENTS {
            LowestStartingAddress: low as *mut _,
            HighestEndingAddress: high as *mut _,
            Alignment: alignment as usize,
        };
        let mut parameter = MEM_EXTENDED_PARAMETER::default();
        parameter.Anonymous1._bitfield = MemExtendedParameterAddressRequirements as u64;
        parameter.Anonymous2.Pointer = (&raw mut requirements).cast();
        // Keep the low console windows available for physical page views.
        // SAFETY: reserves a fresh uncommitted range in this process.
        let at = unsafe {
            VirtualAlloc2(std::ptr::null_mut(), std::ptr::null_mut(), size as usize,
                MEM_RESERVE | MEM_TOP_DOWN, PAGE_NOACCESS, &mut parameter, 1)
        };
        (!at.is_null()).then(|| Self(at as u64, crate::recording_slots::ObjectSlot::unique()))
    }

    pub(crate) fn start(&self) -> u64 {
        self.0
    }
}

impl Drop for GpuAddress {
    fn drop(&mut self) {
        use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
        // SAFETY: this is the base of our uncommitted reservation.
        unsafe { VirtualFree(self.0 as *mut _, 0, MEM_RELEASE) };
    }
}

/// Reserve a fully committed graphics heap. The CPU pointer is the
/// aligned driver mapping. The GPU address fits in the title VA window.
pub fn allocate(bytes: usize, low: usize, high: usize, alignment: usize) -> Option<usize> {
    if !enabled() {
        return None;
    }
    allocate_in(bytes, low, high, alignment, cpu_limit(high))
}

fn cpu_limit(high: usize) -> usize {
    // Reproduce the round-5 CPU address policy with the same zeroing below.
    if cfg!(feature = "diagnostics") && high > u32::MAX as usize
        && crate::asked_for!("VICTORY_UNIFIED_H2_WIDE_VA")
    {
        H2_CPU_ADDRESS_MAX
    } else {
        high.min(GPU_ADDRESS_MAX)
    }
}

pub(crate) fn allocate_in(bytes: usize, low: usize, high: usize, alignment: usize, cpu_high: usize) -> Option<usize> {
    let Some(host) = crate::host::host() else {
        fallback(bytes, "no host device");
        return None;
    };
    if !supported_on(host) {
        fallback(bytes, "GPU_UPLOAD or enhanced buffer barriers unavailable");
        return None;
    }
    let alignment = (alignment as u64).max(ALIGNMENT);
    let Some(size) = (bytes as u64).checked_next_multiple_of(ALIGNMENT).filter(|&n| n != 0) else {
        fallback(bytes, "invalid buffer size");
        return None;
    };
    let Some(capacity) = size.checked_add(alignment - ALIGNMENT) else {
        fallback(bytes, "invalid buffer alignment");
        return None;
    };
    if capacity > 1 << 32 {
        fallback(bytes, "native buffer exceeds the shader directory's byte offset range");
        return None;
    }
    if host.video_memory().is_some_and(|[budget, used, ..]| capacity > budget.saturating_sub(used)) {
        fallback(bytes, "insufficient local video memory budget");
        return None;
    }
    let steer_h2_cpu = (cpu_high > u32::MAX as usize && cpu_high <= H2_CPU_ADDRESS_MAX && enabled())
        .then_some(cpu_high);
    let Some((heap, buffer, at)) = host.unified_buffer(capacity, steer_h2_cpu) else {
        fallback(bytes, "heap creation, residency or mapping failed");
        return None;
    };
    let reject = |reason| {
        // SAFETY: this buffer was mapped successfully and no bytes were written.
        unsafe { buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        fallback(bytes, reason);
        None
    };
    let Some((start, offset)) = mapping(at as u64, size, low as u64, u64::MAX, alignment) else {
        return reject("driver mapping cannot satisfy title alignment");
    };
    if !fits(start, size, low as u64, cpu_high as u64, alignment) {
        tracing::debug!(cpu = format_args!("{start:#x}"), size, limit = format_args!("{cpu_high:#x}"),
            "GPU_UPLOAD CPU mapping outside the XMem address window");
        return reject("driver mapping exceeds the title CPU address window");
    }
    let high = high.min(GPU_ADDRESS_MAX) as u64;
    let address = if fits(start, size, low as u64, high, alignment) {
        None
    } else {
        let Some(address) = GpuAddress::reserve(size, low as u64, high, alignment) else {
            return reject("no title GPU address range for the driver mapping");
        };
        Some(address)
    };
    #[cfg(feature = "diagnostics")]
    crate::procmem::pandora_owners::track(&heap, crate::procmem::pandora_owners::GpuOwner::H2, capacity);
    let (gpu, zero_us) = install(heap, buffer, at, offset, start, size, address);
    tracing::info!(heap = "H2", cpu = format_args!("{start:#x}"), gpu = format_args!("{gpu:#x}"),
        bytes = size, heap_bytes = capacity, zero_us, "XMem reservation backed by GPU_UPLOAD");
    Some(start as usize)
}

/// The engine chooses its CPU-visible heap at committed buffer creation.
/// A custom heap exposes the shared bytes to both processors. The retail
/// UPLOAD and READBACK heaps impose fixed states, whereas the console can
/// also name these bytes in GPU address views and copies.
pub(crate) fn committed_buffer(
    device: &ID3D12Device, size: u64, alignment: u64, readback: bool, unordered: bool,
) -> windows::core::Result<usize> {
    use windows::core::Error;
    use crate::object::{E_INVALIDARG, E_OUTOFMEMORY};

    let no_memory = || Error::from_hresult(windows::core::HRESULT(E_OUTOFMEMORY));
    let buffer_alignment = u64::from(D3D12_CONSTANT_BUFFER_DATA_PLACEMENT_ALIGNMENT);
    // A committed write-back allocation can map on a smaller CPU boundary
    // than a placed heap. Preserve console alignment inside the backing.
    let capacity = size.checked_add(alignment - buffer_alignment)
        .filter(|&bytes| bytes <= 1 << 32)
        .ok_or_else(|| Error::from_hresult(windows::core::HRESULT(E_INVALIDARG)))?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_CUSTOM,
        CPUPageProperty: if readback { D3D12_CPU_PAGE_PROPERTY_WRITE_BACK } else { D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE },
        MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: capacity,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: if unordered { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE },
        ..Default::default()
    };
    let address = GpuAddress::reserve(size, 1 << 32, GPU_ADDRESS_MAX as u64, alignment).ok_or_else(no_memory)?;
    let mut buffer: Option<ID3D12Resource> = None;
    let mut data = std::ptr::null_mut();
    // SAFETY: fresh committed allocation with an output slot for the resource.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)? };
    let buffer = buffer.ok_or_else(no_memory)?;
    // SAFETY: the live CPU-visible buffer has one subresource. No reads precede publication.
    unsafe { buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut data))? };
    let mapped = data as u64;
    let Some(start) = mapped.checked_next_multiple_of(alignment)
        .filter(|_| mapped != 0 && mapped.is_multiple_of(buffer_alignment))
    else {
        // SAFETY: this mapping was opened above and was never published.
        unsafe { buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        return Err(no_memory());
    };
    let offset = start - mapped;
    // SAFETY: the aligned span fits inside the mapped capacity and has no readers yet.
    unsafe { data.cast::<u8>().add(offset as usize).write_bytes(0, size as usize) };
    fence_wc();
    #[cfg(feature = "diagnostics")]
    {
        use crate::procmem::pandora_owners::{self as owners, GpuOwner};
        let owner = if readback { GpuOwner::NativeGraphicsWb } else { GpuOwner::NativeGraphicsWc };
        owners::buffer(&buffer, owner, capacity);
    }
    let binding = Shadow::unified(None, buffer, offset, start, size, Some(address), readback);
    publish_binding(binding);
    Ok(start as usize)
}

/// The console VA is a resource-relative address for GPU callers. Reserve
/// that address independently of the D3D12 allocation's GPU virtual address.
pub(crate) fn committed_uav_buffer(
    device: &ID3D12Device, width: u64, alignment: u64,
) -> windows::core::Result<usize> {
    use crate::object::{E_INVALIDARG, E_OUTOFMEMORY};
    use windows::core::{Error, HRESULT};

    if width == 0 || width > 1 << 32 {
        return Err(Error::from_hresult(HRESULT(E_INVALIDARG)));
    }
    let no_memory = || Error::from_hresult(HRESULT(E_OUTOFMEMORY));
    let address = GpuAddress::reserve(width, 1 << 32, GPU_ADDRESS_MAX as u64, alignment)
        .ok_or_else(no_memory)?;
    let heap = D3D12_HEAP_PROPERTIES {
        Type: D3D12_HEAP_TYPE_DEFAULT,
        CreationNodeMask: 1,
        VisibleNodeMask: 1,
        ..Default::default()
    };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: width,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: the descriptions select a fresh DEFAULT UAV buffer, and the
    // output slot belongs to this call.
    unsafe {
        device.CreateCommittedResource(
            &heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, None, &mut buffer,
        )?;
    }
    let buffer = buffer.ok_or_else(no_memory)?;
    #[cfg(feature = "diagnostics")]
    crate::procmem::pandora_owners::buffer(&buffer, crate::procmem::pandora_owners::GpuOwner::NativeUav, width);
    let binding = Shadow::committed_uav(buffer, address, width);
    Ok(publish_binding(binding) as usize)
}

/// The engine gives both processors the same address for these committed
/// graphics allocations. Only the requested allocation is published.
pub fn allocate_graphics_pool(bytes: usize, low: usize, high: usize, alignment: usize, cached: bool) -> Option<usize> {
    use crate::pandora_shared_native::HeapKind;

    let host = crate::host::host()?;
    let size = bytes.checked_next_multiple_of(ALIGNMENT as usize).filter(|&size| size != 0 && size as u64 <= 1 << 32)?;
    let alignment = alignment.max(ALIGNMENT as usize);
    if !alignment.is_power_of_two() {
        return None;
    }
    // The driver can map small heaps outside the selected VA window. Use
    // a size that lands in the window, while keeping the XMem extent
    // independent of the driver allocation size.
    const MIN_MAPPING: usize = 8 << 20;
    let capacity = size.max(MIN_MAPPING).checked_add(alignment - ALIGNMENT as usize)?;
    if capacity as u64 > 1 << 32 {
        return None;
    }
    let kind = if cached { HeapKind::WriteBack } else { HeapKind::WriteCombine };
    let high = high.min(GPU_ADDRESS_MAX);
    let (heap, buffer, data) = crate::pandora_shared_native::map_graphics_pool(host, capacity, low, high, kind)?;
    let Some((start, offset)) = mapping(data as u64, size as u64, low as u64, high as u64, alignment as u64) else {
        // SAFETY: this mapping has no readers and has not been published.
        unsafe { buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        return None;
    };
    // SAFETY: the aligned bytes are within the fresh mapping and have no readers yet.
    unsafe { data.add(offset as usize).write_bytes(0, size) };
    fence_wc();
    #[cfg(feature = "diagnostics")]
    {
        use crate::procmem::pandora_owners::{self as owners, GpuOwner};
        let owner = if cached { GpuOwner::NativeGraphicsWb } else { GpuOwner::NativeGraphicsWc };
        owners::track(&heap, owner, capacity as u64);
    }
    let binding = Shadow::unified(Some(heap), buffer, offset, start, size as u64, None, cached);
    publish_binding(binding);
    Some(start as usize)
}

/// Publish a fresh mapped heap's buffer as the direct backing of
/// `[start, start + size)`, cleared as XMem's reserve+commit path owes.
/// Returns the title GPU address and the clearing time in microseconds.
pub(crate) fn install(
    heap: windows::Win32::Graphics::Direct3D12::ID3D12Heap,
    buffer: windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    at: *mut u8,
    offset: u64,
    start: u64,
    size: u64,
    address: Option<GpuAddress>,
) -> (u64, u64) {
    let zero_started = Instant::now();
    // SAFETY: the aligned span is inside the new, resident, writable
    // mapping. It has not been published to the CPU or GPU callers yet.
    // XMem's reserve+commit path owes the same contents as VirtualAlloc.
    unsafe { at.add(offset as usize).write_bytes(0, size as usize) };
    fence_wc();
    let zero_us = zero_started.elapsed().as_micros() as u64;
    let binding = Shadow::unified(Some(heap), buffer, offset, start, size, address, false);
    (publish_binding(binding), zero_us)
}

fn publish_binding(binding: Shadow) -> u64 {
    let (start, size) = binding.span();
    let gpu = binding.title_gpu_base();
    let binding = Arc::new(binding);
    let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
    if binding.has_cpu_mapping() {
        if gpu != start {
            ranges.gpu.insert(gpu, binding.clone());
        }
        ranges.cpu.insert(start, binding);
    } else {
        ranges.gpu.insert(gpu, binding);
    }
    GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    BYTES.fetch_add(size, Release);
    crate::pandora_desc_publish::backing_changed();
    gpu
}

/// Whether the host can use GPU_UPLOAD for the unified heap.
pub fn supported() -> bool {
    crate::host::host().is_some_and(supported_on)
}

fn supported_on(host: &crate::host::Host) -> bool {
    // WARP can advertise GPU_UPLOAD through UMA. This path is for a
    // hardware mapping with the native copy and UAV semantics we use.
    !host.software_adapter() && host.mapped_card_memory() && crate::host::place::enhanced_barriers(host)
}

fn mapping(at: u64, size: u64, low: u64, high: u64, alignment: u64) -> Option<(u64, u64)> {
    if at == 0 || !at.is_multiple_of(ALIGNMENT) {
        return None;
    }
    let start = at.checked_next_multiple_of(alignment)?;
    fits(start, size, low, high, alignment).then_some((start, start - at))
}

pub fn fallback(bytes: usize, reason: &'static str) {
    let n = FALLBACKS.fetch_add(1, Relaxed) + 1;
    if n.is_power_of_two() {
        tracing::info!(bytes, reason, fallbacks = n, "unified memory fallback");
    }
}

/// Direct backing for a wholly contained range. A zero-length inquiry
/// resolves a point. Never allow a window to span a backing boundary.
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if !active() {
        return None;
    }
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    let end = address.checked_add(len.max(1))?;
    [&ranges.cpu, &ranges.gpu].into_iter().find_map(|map| {
        let (&start, binding) = map.range(..=address).next_back()?;
        (end <= start + binding.span().1).then(|| binding.clone())
    })
}

pub(crate) fn gpu_address(address: u64) -> u64 {
    find(address, 1).map_or(address, |s| s.title_gpu_base() + s.offset_in(address).unwrap_or(0))
}

pub(crate) fn cpu_address(address: u64) -> u64 {
    find(address, 1).map_or(address, |s| s.span().0 + s.offset_in(address).unwrap_or(0))
}

pub(crate) fn bindings() -> Vec<Arc<Shadow>> {
    if !active() {
        return Vec::new();
    }
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    ranges.cpu.values().chain(ranges.gpu.values().filter(|binding| !binding.has_cpu_mapping()))
        .cloned().collect()
}

pub fn overlaps(address: usize, len: usize) -> bool {
    if !active() {
        return false;
    }
    RANGES.read().unwrap_or_else(|e| e.into_inner()).overlaps(address as u64, len as u64)
}

/// The mapped CPU allocation. The console GPU reservation is only an
/// address for the shader directory and cannot be queried as committed.
pub fn cpu_span(address: usize) -> Option<(usize, usize)> {
    if !active() {
        return None;
    }
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    let (&start, binding) = ranges.cpu.range(..=address as u64).next_back()?;
    let len = binding.span().1;
    (address as u64 - start < len).then_some((start as usize, len as usize))
}

/// The exception handler can run on a thread already holding a range lock.
pub(crate) fn fault_address(address: usize) -> bool {
    active() && RANGES.try_read().is_ok_and(|ranges| ranges.overlaps(address as u64, 1))
}

pub(crate) fn bindings_overlapping(start: u64, end: u64) -> Vec<Arc<Shadow>> {
    if !active() {
        return Vec::new();
    }
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    [&ranges.cpu, &ranges.gpu].into_iter().flat_map(|map| {
        let previous = map.range(..start).next_back().into_iter()
            .filter(|&(at, binding)| at + binding.span().1 > start);
        previous.chain(map.range(start..end)).map(|(_, binding)| binding.clone())
    }).collect()
}

pub(crate) fn overlap_bytes(address: usize, len: usize) -> u64 {
    if len == 0 || !active() {
        return 0;
    }
    let at = address as u64;
    let end = at.saturating_add(len as u64);
    let ranges = RANGES.read().unwrap_or_else(|e| e.into_inner());
    let first = ranges.cpu.range(..=at).next_back().map_or(at, |(&start, _)| start);
    ranges.cpu.range(first..end).map(|(&start, binding)| {
        (start + binding.span().1).min(end).saturating_sub(start.max(at))
    }).sum()
}

/// Owner release. D3D12 lists and descriptors can still hold the resource;
/// the heap and its mapping last until the resource's final reference.
pub fn release(address: usize) -> bool {
    if !active() {
        return false;
    }
    let mut ranges = RANGES.write().unwrap_or_else(|e| e.into_inner());
    let address = address as u64;
    let old = ranges.cpu.remove(&address).or_else(|| {
        if ranges.gpu.get(&address).is_some_and(|binding| !binding.has_cpu_mapping()) {
            ranges.gpu.remove(&address)
        } else {
            None
        }
    });
    if let Some(old) = old {
        ranges.gpu.remove(&old.title_gpu_base());
        GENERATION.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        BYTES.fetch_sub(old.span().1, Relaxed);
        drop(ranges);
        if old.has_cpu_mapping() {
            crate::watch::title_memory_freed(address as usize, old.span().1 as usize);
        }
        crate::pandora_desc_publish::backing_changed();
        crate::host::retire(old);
        return true;
    }
    false
}

#[track_caller]
pub(crate) fn cpu_read(address: u64, len: u64) -> CpuRead {
    let overlap = overlap_bytes(address as usize, len as usize);
    if overlap != 0 {
        CPU_READS[0].fetch_add(1, Relaxed);
        CPU_READS[1].fetch_add(overlap, Relaxed);
    }
    CpuRead {
        #[cfg(feature = "diagnostics")]
        read: (overlap != 0).then(|| (std::time::Instant::now(), std::panic::Location::caller(), overlap)),
    }
}

pub(crate) struct CpuRead {
    #[cfg(feature = "diagnostics")]
    read: Option<(std::time::Instant, &'static std::panic::Location<'static>, u64)>,
}

#[cfg(feature = "diagnostics")]
impl Drop for CpuRead {
    fn drop(&mut self) {
        if let Some((start, at, bytes)) = self.read {
            site_at("H2 CPU read", at, start.elapsed().as_micros() as u64, bytes);
        }
    }
}

#[cfg(feature = "diagnostics")]
type Site = (&'static str, &'static str, u32);
#[cfg(feature = "diagnostics")]
static SITES: std::sync::Mutex<BTreeMap<Site, [u64; 3]>> =
    std::sync::Mutex::new(BTreeMap::new());

/// Count actual waits and H2 transfers over the same interval as the FPS meter.
#[cfg(feature = "diagnostics")]
#[track_caller]
pub(crate) fn site(kind: &'static str, us: u64, bytes: u64) {
    site_at(kind, std::panic::Location::caller(), us, bytes);
}

#[cfg(feature = "diagnostics")]
fn site_at(kind: &'static str, at: &std::panic::Location<'static>, us: u64, bytes: u64) {
    let mut sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
    let [count, time, size] = sites.entry((kind, at.file(), at.line())).or_default();
    *count += 1;
    *time += us;
    *size += bytes;
}

#[cfg(feature = "diagnostics")]
pub(crate) fn log_sites(frames: f64) {
    let sites = std::mem::take(&mut *SITES.lock().unwrap_or_else(|e| e.into_inner()));
    for ((kind, file, line), [count, us, bytes]) in sites {
        tracing::info!(kind, file, line, count, us, bytes, frames,
            per_frame = count as f64 / frames,
            ms_per_frame = us as f64 / 1000.0 / frames,
            mb_per_frame = bytes as f64 / 1e6 / frames,
            "GPU completion and unified memory per site");
    }
}

pub(crate) fn log() {
    if enabled() {
        let bytes = BYTES.load(Relaxed).saturating_sub(crate::pandora_shared_native::bytes());
        let shadow_bytes = crate::shadow::unified_shadow_bytes();
        let watch_bytes: u64 = RANGES.read().unwrap_or_else(|e| e.into_inner()).cpu.values()
            .map(|binding| {
                let (at, len) = binding.span();
                crate::watch::unified_guard_bytes(at as usize, len as usize)
            }).sum();
        tracing::info!(h2_gpu_upload_bytes = bytes, shadow_bytes,
            watch_bytes,
            guard_attempt_bytes = WATCH_BYTES.swap(0, Relaxed),
            landing_bytes = LANDING_BYTES.swap(0, Relaxed),
            observed_cpu_reads = CPU_READS[0].swap(0, Relaxed),
            observed_cpu_read_bytes = CPU_READS[1].swap(0, Relaxed),
            fallbacks = FALLBACKS.load(Relaxed), "unified memory");
    }
}

pub(crate) static WATCH_BYTES: AtomicU64 = AtomicU64::new(0);
pub(crate) static LANDING_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;
    use windows_sys::Win32::System::Memory::MEM_PRIVATE;

    #[test]
    fn committed_cpu_buffers_copy_between_their_published_mappings() {
        let host = crate::host::host().expect("D3D12 host");
        let upload = committed_buffer(&host.device, ALIGNMENT, ALIGNMENT, false, false).unwrap();
        let readback = committed_buffer(&host.device, ALIGNMENT, ALIGNMENT * 2, true, false).unwrap();
        let from = gpu_address(upload as u64);
        let to = gpu_address(readback as u64);
        assert_eq!(cpu_address(from), upload as u64);
        assert_eq!(cpu_address(to), readback as u64);
        assert!(to.is_multiple_of(ALIGNMENT * 2));
        assert!(find(from, ALIGNMENT).unwrap().is_unified());
        assert!(find(to, ALIGNMENT).unwrap().is_unified());

        let payload = [0x12u8, 0x34, 0x56, 0x78];
        // SAFETY: this subrange of the upload is mapped and has no GPU users yet.
        unsafe { std::ptr::copy_nonoverlapping(payload.as_ptr(), (upload + 4) as *mut u8, payload.len()) };
        publish();
        let list = host.new_list().unwrap();
        assert!(list.place_copy(to as usize + 8, from as usize + 4, payload.len()));
        list.close();
        host.execute_sync_internal(&list);
        let mut contents = [0xff; 16];
        assert!(crate::host::read_into(readback as *const u8, &mut contents));
        assert_eq!(&contents[..8], &[0; 8]);
        assert_eq!(&contents[8..12], &payload);
        assert_eq!(&contents[12..], &[0; 4]);

        assert!(release(upload));
        assert!(release(readback));
        assert!(find(from, 1).is_none());
        assert!(find(to, 1).is_none());
    }

    #[test]
    fn cached_pool_exposes_the_same_cpu_and_console_gpu_addresses() {
        let _turn = crate::pandora_shared_native::test_turn();
        let high = GPU_ADDRESS_MAX;
        let bytes = 128 << 20;
        let alignment = 2 << 20;
        let at = allocate_graphics_pool(bytes, 1 << 32, high, alignment, true).expect("mapped cached pool");
        assert!(at >= 1 << 32 && at + bytes - 1 <= high);
        assert!(at.is_multiple_of(alignment));
        assert_eq!(gpu_address(at as u64), at as u64);
        assert_eq!(cpu_span(at), Some((at, bytes)));
        assert!(release(at));
    }

    #[test]
    fn standalone_graphics_pages_keep_their_requested_extent() {
        let _turn = crate::pandora_shared_native::test_turn();
        let bytes = ALIGNMENT as usize;
        for cached in [true, false] {
            let at = allocate_graphics_pool(bytes, 1 << 32, GPU_ADDRESS_MAX, bytes, cached)
                .expect("map a 64 KiB graphics allocation");
            assert!(at >= 1 << 32 && at + bytes - 1 <= GPU_ADDRESS_MAX);
            assert!(at.is_multiple_of(bytes));
            assert_eq!(gpu_address(at as u64), at as u64);
            assert_eq!(cpu_span(at), Some((at, bytes)));
            assert!(find((at + bytes) as u64, 1).is_none());
            assert!(release(at));
        }
    }

    #[test]
    fn unified_requires_a_whole_mapping_in_the_requested_window() {
        assert!(fits(ALIGNMENT, ALIGNMENT, 0, 2 * ALIGNMENT - 1, ALIGNMENT));
        assert!(!fits(ALIGNMENT + 4, 4, 0, u64::MAX, ALIGNMENT));
        assert!(!fits(ALIGNMENT, ALIGNMENT, 0, 2 * ALIGNMENT - 2, ALIGNMENT));
        assert!(!fits(1 << 32, ALIGNMENT, 0, u32::MAX.into(), ALIGNMENT));
        assert!(!fits(u64::MAX - ALIGNMENT + 1, ALIGNMENT + 1, 0, u64::MAX, ALIGNMENT));
        assert_eq!(mapping(ALIGNMENT, ALIGNMENT, 0, u64::MAX, 2 * ALIGNMENT),
            Some((2 * ALIGNMENT, ALIGNMENT)));
        assert_eq!(mapping(1 << 32, ALIGNMENT, 0, u32::MAX.into(), ALIGNMENT), None);
        assert_eq!(mapping(1 << 41, ALIGNMENT, 1 << 32, H2_CPU_ADDRESS_MAX as u64, ALIGNMENT), None);
        assert!(!fits((1 << 40) - ALIGNMENT, 2 * ALIGNMENT, 1 << 32,
            H2_CPU_ADDRESS_MAX as u64, ALIGNMENT));
    }

    #[test]
    fn unified_allocation_on_an_unsupported_device_falls_back() {
        let Some(host) = crate::host::host() else {
            assert!(allocate_in(ALIGNMENT as usize, 0, usize::MAX, 0, H2_CPU_ADDRESS_MAX).is_none());
            return;
        };
        if supported_on(host) {
            return;
        }
        assert!(allocate_in(ALIGNMENT as usize, 0, usize::MAX, 0, H2_CPU_ADDRESS_MAX).is_none());
    }

    #[test]
    fn unified_low_cpu_request_preserves_the_32_bit_limit() {
        let len = ALIGNMENT as usize;
        if let Some(at) = allocate_in(len, 0, u32::MAX as usize, len, u32::MAX as usize) {
            assert!(at + len - 1 <= u32::MAX as usize);
            assert_eq!(gpu_address(at as u64), at as u64);
            assert!(release(at));
        } else {
            eprintln!("GPU_UPLOAD could not back a low 32-bit CPU allocation");
        }
    }

    fn high_no_access_reservations(high: usize) -> BTreeSet<(usize, usize)> {
        let mut at = high + 1;
        let top = system_info().lpMaximumApplicationAddress as usize + 1;
        let mut ranges = BTreeSet::new();
        while at < top {
            let info = virtual_region(at).unwrap();
            let base = info.BaseAddress as usize;
            if info.State == MEM_RESERVE && info.Type == MEM_PRIVATE && info.AllocationProtect == PAGE_NOACCESS {
                ranges.insert((base, info.RegionSize));
            }
            at = base + info.RegionSize;
        }
        ranges
    }

    #[test]
    #[ignore = "requires VICTORY_UNIFIED=1, a GPU_UPLOAD adapter and an isolated test process"]
    fn unified_h2_size_maps_below_40_bits_and_copies() {
        const H2_BYTES: usize = 1_339_031_552;
        const H2_ALIGNMENT: usize = 2 << 20;
        let host = crate::host::host().expect("D3D12 host");
        assert!(enabled() && supported_on(host));
        let limit = cpu_limit(GPU_ADDRESS_MAX);
        let before = high_no_access_reservations(limit);
        let at = allocate(H2_BYTES, 1 << 32, GPU_ADDRESS_MAX, H2_ALIGNMENT).expect("H2 GPU_UPLOAD");
        let after = high_no_access_reservations(limit);
        assert!(after.is_subset(&before), "high reservations left behind: {:?}",
            after.difference(&before).collect::<Vec<_>>());
        assert!(at >= 1 << 32 && at.is_multiple_of(H2_ALIGNMENT));
        assert!(at + H2_BYTES - 1 <= limit);
        assert_eq!(cpu_span(at), Some((at, H2_BYTES)));
        let gpu = gpu_address(at as u64);
        assert!(gpu + H2_BYTES as u64 - 1 <= GPU_ADDRESS_MAX as u64);
        if limit == GPU_ADDRESS_MAX {
            assert_eq!(gpu, at as u64);
        }
        for offset in [0, H2_BYTES / 2, H2_BYTES - 64] {
            let mut sample = [0xff; 64];
            assert!(crate::host::read_into((at + offset) as *const u8, &mut sample));
            assert_eq!(sample, [0; 64], "new H2 mapping at offset {offset:#x}");
        }
        eprintln!("H2 GPU_UPLOAD {H2_BYTES} bytes at aligned CPU address {at:#x}, GPU alias {gpu:#x}");
        copy_round_trip(host, at, gpu as usize, 16, H2_BYTES - 64);
        assert!(release(at));
        assert!(cpu_span(at).is_none());
        if let Some(error) = host.log_messages() {
            panic!("{error}");
        }
    }

    fn copy_round_trip(host: &crate::host::Host, at: usize, gpu: usize, src: usize, dst: usize) {
        let payload = [0xab, 0x01, 0xfe, 0x34, 0x88, 0xcd, 0x62, 0x05];
        // SAFETY: the CPU owns these mapped bytes before submission.
        unsafe { std::ptr::copy_nonoverlapping(payload.as_ptr(), (at + src) as *mut u8, payload.len()) };
        publish();
        let list = host.new_list().unwrap();
        let mut back = [0u8; 8];
        assert!(list.place_copy(gpu + dst, at + src, payload.len()));
        assert!(list.place_copy(back.as_mut_ptr() as usize, gpu + dst, payload.len()));
        list.close();
        host.execute_sync_internal(&list);
        assert_eq!(back, payload);
        let mut mapped = [0u8; 8];
        crate::host::copy_mapped(mapped.as_mut_ptr(), (at + dst) as *const u8, mapped.len(), false);
        assert_eq!(mapped, payload);
    }

    #[test]
    fn unified_gpu_upload_is_visible_to_both_processors() {
        let Some(host) = crate::host::host() else { return };
        if !supported_on(host) {
            eprintln!("GPU_UPLOAD or enhanced barriers unavailable; hardware test skipped");
            return;
        }
        let len = ALIGNMENT as usize;
        // Exercise the runtime's CPU/GPU aliasing even on adapters whose
        // mappings cannot be handed to the title's H2 allocator.
        let at = allocate_in(len, 1 << 32, GPU_ADDRESS_MAX, 2 << 20, usize::MAX)
            .expect("GPU_UPLOAD on a supported host");
        let gpu = gpu_address(at as u64);
        eprintln!("GPU_UPLOAD CPU address {at:#x}, console GPU address {gpu:#x}");
        assert!(gpu + len as u64 - 1 <= GPU_ADDRESS_MAX as u64);
        assert_eq!(cpu_address(gpu), at as u64);
        assert_eq!(gpu_address(at as u64 + 16), gpu + 16);
        assert_eq!(cpu_span(at + 16), Some((at, len)));
        assert!(fault_address(at) && fault_address(gpu as usize));
        if gpu != at as u64 {
            assert!(cpu_span(gpu as usize).is_none());
        }
        let shadow = find(at as u64, 64).unwrap();
        assert!(Arc::ptr_eq(&shadow, &crate::shadow::find((at + 16) as u64, 16).unwrap()));
        assert!(find((at + len - 4) as u64, 8).is_none());
        assert!(crate::shadow::find((at + len - 4) as u64, 8).is_none());
        assert_eq!(shadow.gpu((at + 16) as u64), shadow.gpu(at as u64) + 16);
        assert_eq!(shadow.gpu(gpu + 16), shadow.gpu(at as u64) + 16);
        assert_eq!(shadow.offset((at + 16) as u64), shadow.offset(at as u64) + 16);
        copy_round_trip(host, at, gpu as usize, 16, 48);
        assert_eq!(crate::shadow::unified_shadow_bytes(), 0);
        assert!(!crate::watch::guards_any(at, len));
        assert!(crate::watch::writes(at, at + len, true).is_none());
        assert!(release(at));
        assert!(find(at as u64, 1).is_none());
        assert!(find(gpu, 1).is_none());
        assert!(!fault_address(at) && !fault_address(gpu as usize));
        if let Some(error) = host.log_messages() {
            panic!("{error}");
        }
    }
}
