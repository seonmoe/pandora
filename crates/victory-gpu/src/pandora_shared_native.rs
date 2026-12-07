//! Native backing for the title's shared graphics reservation
//! (`VICTORY_SHARED_NATIVE=1`, included in `VICTORY_NATIVE=1`).
//!
//! console build 1.0.2.1 reserves 185 MiB with `ADDRESS_32BIT` (`+0x1E86440`),
//! maps physical pages into five spans and exposes the last three (27 MiB
//! command/constant ring, 47 MiB WC arena, 100 MiB cached arena) as one
//! 174 MiB buffer through device method 0x428. GPU-resolved descriptors
//! use a native mapping for the whole reservation. With CPU-resolved
//! descriptors, the metadata prefix remains a RAM placeholder.
//!
//! D3D12 Map takes no address. Before the heap is created, every free VA
//! region large enough for the mapping is reserved except one window of
//! exactly the native span's size below 4 GiB.
//! The driver's mapping can then only land in
//! that window. Smaller holes stay free for allocations the driver makes
//! meanwhile. A mapping elsewhere is unmapped and XMem falls back.
//! Measured on the RTX 5090 and WARP (2026-11-30): all three heap kinds
//! land exactly in the window. The first steered heap of a process spends
//! 5-13 s in CreateHeap (H2's steering, which runs just before in the game,
//! shows the same 5-8 s); later ones take 20-100 ms.
//!
//! Misses: the driver keeps the CPU pages of a freed heap committed at
//! their address (MEM_PRIVATE, no longer free) and gives them to the next
//! heap of about the same size (178 MiB served 174 MiB, 256 MiB did not;
//! blocks are shared between heap kinds). N123-SH missed that way. Each
//! missed heap is kept until the window is hit, so the driver cannot offer
//! that block again; a window another thread took meanwhile is chosen anew.
//!
//! Never a heap opened on existing memory: the heap is created fresh.

use std::ffi::c_void;
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::Instant;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK, D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE, D3D12_HEAP_PROPERTIES,
    D3D12_HEAP_TYPE_CUSTOM, D3D12_HEAP_TYPE_GPU_UPLOAD, D3D12_MEMORY_POOL_L0, D3D12_RANGE,
    ID3D12Heap, ID3D12Resource,
};
use windows_sys::Win32::System::Memory::{
    MEM_FREE, MEM_RELEASE, MEM_RESERVE, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualAlloc, VirtualFree,
    VirtualQuery,
};

const GRANULARITY: usize = 64 << 10;
/// The window's alignment: large-page friendly, and the RTX 5090 put H2's
/// steered mapping on a 2 MiB boundary.
const WINDOW_ALIGNMENT: usize = 2 << 20;
/// Heaps made before giving up on the window; each miss holds one of the
/// driver's recycled blocks.
const MAX_ATTEMPTS: usize = 8;

/// On by `VICTORY_SHARED_NATIVE=1` or `VICTORY_NATIVE=1`; an explicit `0`
/// wins. It needs the unified descriptor ABI (raw constant views in the
/// primary slot), so `VICTORY_UNIFIED=0` turns it off too.
pub fn enabled() -> bool {
    crate::pandora_unified::enabled()
        && crate::asked_for!("VICTORY_SHARED_NATIVE", crate::asked_for!("VICTORY_NATIVE"))
}

/// Where the heap's pages live (`VICTORY_SHARED_NATIVE_HEAP`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeapKind {
    /// `wb` (default): a custom heap in system memory with write-back CPU
    /// pages. CPU reads stay cached: the title reads its own records, pool
    /// links and ring bookkeeping there, and the runtime reads transient
    /// descriptor tables written into the ring. The GPU reads over PCIe,
    /// as from an upload heap.
    WriteBack,
    /// `wc`: system memory, write-combined CPU pages (an upload heap).
    WriteCombine,
    /// `upload`: GPU_UPLOAD, as H2. GPU reads from local memory; every CPU
    /// read crosses the bus.
    GpuUpload,
}

impl HeapKind {
    fn from_env(value: Option<&str>) -> Self {
        match value.map(str::trim) {
            Some("upload") | Some("gpu_upload") => Self::GpuUpload,
            Some("wc") => Self::WriteCombine,
            _ => Self::WriteBack,
        }
    }

    fn current() -> Self {
        static KIND: std::sync::OnceLock<HeapKind> = std::sync::OnceLock::new();
        *KIND.get_or_init(|| Self::from_env(std::env::var("VICTORY_SHARED_NATIVE_HEAP").ok().as_deref()))
    }

    fn properties(self) -> D3D12_HEAP_PROPERTIES {
        match self {
            Self::GpuUpload => D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() },
            Self::WriteBack | Self::WriteCombine => D3D12_HEAP_PROPERTIES {
                Type: D3D12_HEAP_TYPE_CUSTOM,
                CPUPageProperty: if self == Self::WriteBack {
                    D3D12_CPU_PAGE_PROPERTY_WRITE_BACK
                } else {
                    D3D12_CPU_PAGE_PROPERTY_WRITE_COMBINE
                },
                MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
                ..Default::default()
            },
        }
    }

    fn name(self) -> &'static str {
        match self {
            Self::WriteBack => "wb",
            Self::WriteCombine => "wc",
            Self::GpuUpload => "upload",
        }
    }
}

/// The native span, once published: start and length.
static NATIVE: Mutex<Option<(usize, usize)>> = Mutex::new(None);
const MIB: usize = 1 << 20;
pub const PREFIX_BYTES: usize = 11 * MIB;
pub const RING_BYTES: usize = 27 * MIB;
pub const ARENA_BYTES: usize = 147 * MIB;
pub const TOTAL_BYTES: usize = PREFIX_BYTES + RING_BYTES + ARENA_BYTES;

static BYTES: AtomicU64 = AtomicU64::new(0);
/// The steering result, said again with the periodic meters.
static STEERING: Mutex<Option<String>> = Mutex::new(None);

/// The bytes of the native span (0 when it fell back or was released).
pub fn bytes() -> u64 {
    BYTES.load(Relaxed)
}

/// Whether `[at, at + len)` lies wholly in the native span.
pub fn contains(at: usize, len: usize) -> bool {
    NATIVE.lock().unwrap_or_else(|e| e.into_inner())
        .is_some_and(|(start, size)| at >= start && at.saturating_add(len) <= start + size)
}

/// The native span now: its start and length.
#[cfg(feature = "diagnostics")]
#[cfg_attr(test, allow(dead_code))]
pub(crate) fn span() -> Option<(usize, usize)> {
    *NATIVE.lock().unwrap_or_else(|e| e.into_inner())
}

fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    let mut info = MEMORY_BASIC_INFORMATION::default();
    // SAFETY: queries the address without dereferencing it.
    let read = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
    (read != 0).then_some(info)
}

fn user_space() -> (usize, usize) {
    use windows_sys::Win32::System::SystemInformation::{GetSystemInfo, SYSTEM_INFO};
    let mut info: SYSTEM_INFO = unsafe { std::mem::zeroed() };
    // SAFETY: fills the local structure.
    unsafe { GetSystemInfo(&mut info) };
    (info.lpMinimumApplicationAddress as usize, info.lpMaximumApplicationAddress as usize + 1)
}

/// Free regions of the address space, clipped to `[low, high)`.
fn free_regions(low: usize, high: usize) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    let mut at = low;
    while at < high {
        let Some(info) = query(at) else { break };
        let end = (info.BaseAddress as usize + info.RegionSize).min(high);
        if info.State == MEM_FREE {
            out.push((at.max(info.BaseAddress as usize), end));
        }
        if end <= at {
            break;
        }
        at = end;
    }
    out
}

/// The highest window of `size` bytes below `high` (inclusive) with
/// `prefix` free bytes directly before it.
fn choose_window(regions: &[(usize, usize)], prefix: usize, size: usize, high: usize, alignment: usize) -> Option<usize> {
    regions.iter().rev().find_map(|&(start, end)| {
        let end = end.min(high.checked_add(1)?);
        let window = end.checked_sub(size)? & !(alignment - 1);
        let base = window.checked_sub(prefix)?;
        (base >= start.next_multiple_of(GRANULARITY) && window + size <= end).then_some(window)
    })
}

/// The parts of `regions` outside `[window, window + size)` that could hold
/// `size` bytes at the allocation granularity.
fn blocking(regions: &[(usize, usize)], window: usize, size: usize) -> Vec<(usize, usize)> {
    let window_end = window + size;
    regions.iter().flat_map(|&(start, end)| {
        if end <= window || start >= window_end {
            [Some((start, end)), None]
        } else {
            [Some((start, window)), Some((window_end, end))]
        }
    }).flatten().filter_map(|(start, end)| {
        let start = start.next_multiple_of(GRANULARITY);
        (end > start && end - start >= size).then_some((start, end))
    }).collect()
}

/// VA reservations held while the heap is created and mapped.
struct Held(Vec<usize>);

impl Drop for Held {
    fn drop(&mut self) {
        for &at in &self.0 {
            // SAFETY: our own reservation's base.
            unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) };
        }
    }
}

struct Steered {
    regions: usize,
    steering_us: u64,
    window_us: u64,
    /// Reservations refused (another thread took part of a region).
    refused: usize,
    /// Allocated (not free) regions that could hold the mapping, as they
    /// were before the heap was made: where a miss can have come from.
    taken: Vec<MEMORY_BASIC_INFORMATION>,
}

/// Regions of `[low, high)` that are not free and span at least `size` bytes.
fn taken_regions(low: usize, high: usize, size: usize) -> Vec<MEMORY_BASIC_INFORMATION> {
    let mut out = Vec::new();
    let mut at = low;
    while at < high {
        let Some(info) = query(at) else { break };
        let end = info.BaseAddress as usize + info.RegionSize;
        if info.State != MEM_FREE && info.RegionSize >= size {
            out.push(info);
        }
        if end <= at {
            break;
        }
        at = end;
    }
    out
}

/// Where a missed mapping came from: the region that held `cpu` before.
fn miss_source(steered: &Steered, cpu: usize) -> String {
    let before = steered.taken.iter().find(|i| {
        let base = i.BaseAddress as usize;
        cpu >= base && cpu < base + i.RegionSize
    });
    match before {
        Some(i) => format!("inside an allocated region before: base={:#x} size={:#x} state={:#x} type={:#x} \
            allocation={:#x} protect={:#x}", i.BaseAddress as usize, i.RegionSize, i.State, i.Type,
            i.AllocationBase as usize, i.AllocationProtect),
        None => "in a region that was free or smaller than the mapping before".into(),
    }
}

/// Run `map` while the window is the only free region that fits `size`.
fn steer_into(
    window: usize,
    size: usize,
    steered: &mut Steered,
    map: &mut dyn FnMut() -> windows::core::Result<*mut c_void>,
) -> windows::core::Result<*mut c_void> {
    let started = Instant::now();
    let (low, high) = user_space();
    steered.taken = taken_regions(low, high, size);
    let mut held = Held(Vec::with_capacity(64));
    let mut retried = false;
    loop {
        let mut split = false;
        for (start, end) in blocking(&free_regions(low, high), window, size) {
            // SAFETY: a fresh VA-only reservation of a free region.
            let at = unsafe { VirtualAlloc(start as *const c_void, end - start, MEM_RESERVE, PAGE_NOACCESS) };
            if at.is_null() {
                split = true;
                steered.refused += 1;
            } else {
                held.0.push(at as usize);
            }
        }
        // Another thread may have split a region meanwhile: look again once.
        if !split || retried {
            break;
        }
        retried = true;
    }
    let reserve_time = started.elapsed();
    let mapped = map();
    let release_started = Instant::now();
    steered.regions = held.0.len();
    drop(held);
    steered.steering_us = (reserve_time + release_started.elapsed()).as_micros() as u64;
    steered.window_us = started.elapsed().as_micros() as u64;
    mapped
}

/// A placeholder the caller owns afterwards.
fn reserve_placeholder(at: usize, size: usize) -> bool {
    use windows_sys::Win32::System::Memory::{MEM_RESERVE_PLACEHOLDER, VirtualAlloc2};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    // SAFETY: a fresh reservation at a free address.
    let got = unsafe {
        VirtualAlloc2(GetCurrentProcess(), at as *const c_void, size, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
            PAGE_NOACCESS, std::ptr::null_mut(), 0)
    };
    if !got.is_null() && got as usize != at {
        // SAFETY: the reservation just made.
        unsafe { VirtualFree(got, 0, MEM_RELEASE) };
        return false;
    }
    !got.is_null()
}

fn fallback(total: usize, reason: &'static str) {
    tracing::info!(bytes = total, reason, "shared buffer stays on the RAM path (VICTORY_SHARED_NATIVE)");
    let mut steering = STEERING.lock().unwrap_or_else(|e| e.into_inner());
    let last = steering.take().map_or_else(String::new, |line| format!(" (last: {line})"));
    *steering = Some(format!("fallback: {reason}{last}"));
}

fn supported(host: &crate::host::Host, kind: HeapKind) -> bool {
    match kind {
        HeapKind::GpuUpload => crate::pandora_unified::supported(),
        HeapKind::WriteBack | HeapKind::WriteCombine =>
            (cfg!(test) || !host.software_adapter()) && crate::host::place::enhanced_barriers(host),
    }
}

/// Map a fresh graphics allocation inside the engine's address range.
pub(crate) fn map_graphics_pool(
    host: &crate::host::Host, bytes: usize, low: usize, high: usize, kind: HeapKind,
) -> Option<(ID3D12Heap, ID3D12Resource, *mut u8)> {
    let mut missed = Vec::new();
    for _ in 0..MAX_ATTEMPTS {
        let Some((heap, buffer, data)) = host.mapped_heap_buffer(bytes as u64, kind.properties(),
            |map| crate::pandora_unified::steer_graphics_mapping(low, high, map)) else {
            continue;
        };
        if crate::pandora_unified::fits(data as u64, bytes as u64, low as u64, high as u64, GRANULARITY as u64) {
            return Some((heap, buffer, data));
        }
        // SAFETY: this mapped buffer has not been published or written.
        unsafe { buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        // Keep the missed heap live so the driver cannot recycle its VA.
        missed.push((heap, buffer));
    }
    None
}

/// Reserve the title's shared layout below `high`. Return its base and the
/// extent of the native heap within it.
pub fn allocate(high: usize) -> Option<(usize, usize, usize)> {
    if !enabled() {
        return None;
    }
    let Some(host) = crate::host::host() else {
        fallback(TOTAL_BYTES, "no host device");
        return None;
    };
    let kind = HeapKind::current();
    if !supported(host, kind) {
        fallback(TOTAL_BYTES, "heap type or enhanced barriers unavailable");
        return None;
    }
    let prefix = if crate::pandora_gpu_desc::asked() { 0 } else { PREFIX_BYTES };
    let native = TOTAL_BYTES - prefix;
    let base = allocate_layout(host, prefix, native, high, kind)
        .map_err(|reason| fallback(TOTAL_BYTES, reason)).ok()?;
    Some((base, base + prefix, native))
}

#[cfg(test)]
fn allocate_on(host: &crate::host::Host, total: usize, native: usize, high: usize, kind: HeapKind)
    -> Result<usize, &'static str>
{
    let prefix = total.checked_sub(native).ok_or("unexpected reservation layout")?;
    allocate_layout(host, prefix, native, high, kind)
}

fn allocate_layout(
    host: &crate::host::Host, prefix: usize, native: usize, high: usize, kind: HeapKind,
) -> Result<usize, &'static str> {
    let total = prefix + native;
    if native == 0 || native > total || !native.is_multiple_of(GRANULARITY) || !total.is_multiple_of(GRANULARITY) {
        return Err("unexpected reservation layout");
    }
    if NATIVE.lock().unwrap_or_else(|e| e.into_inner()).is_some() {
        return Err("a native shared span exists already");
    }
    let (low, top) = user_space();
    // A window and the prefix placeholder before it; chosen again when
    // another thread took part of the window.
    let place = || -> Result<usize, &'static str> {
        let window = choose_window(&free_regions(low, top.min(high.saturating_add(1))), prefix, native, high, WINDOW_ALIGNMENT)
            .ok_or("no free window below the address limit")?;
        if prefix != 0 && !reserve_placeholder(window - prefix, prefix) {
            return Err("shared prefix reservation refused");
        }
        Ok(window)
    };
    let release_prefix = |window: usize| {
        if prefix != 0 {
            // SAFETY: the reservation made by `place`, never handed out.
            unsafe { VirtualFree((window - prefix) as *mut c_void, 0, MEM_RELEASE) };
        }
    };
    let mut window = place()?;
    // The driver keeps the memory of freed heaps committed at their old
    // address and hands a block of about the same size to the next heap
    // (N123-SH: a block next to H2; reproduced in the tests). Keep each
    // missed heap until the window is hit, so the driver cannot offer the
    // same block again, then give them all back.
    let mut missed = Vec::new();
    let mut misses = Vec::new();
    let mut failures = 0;
    let (heap, buffer, data, line) = loop {
        let mut steered = Steered { regions: 0, steering_us: 0, window_us: 0, refused: 0, taken: Vec::new() };
        let made = host.mapped_heap_buffer(native as u64, kind.properties(),
            |map| steer_into(window, native, &mut steered, map));
        let Some((heap, buffer, data)) = made else {
            // Another thread can take part of the window meanwhile; then
            // nothing fits and the mapping fails. Try again while it is free.
            failures += 1;
            let free = query(window).is_some_and(|i| i.State == MEM_FREE
                && i.BaseAddress as usize + i.RegionSize >= window + native);
            tracing::info!(attempt = missed.len() + failures, window = format_args!("{window:#x}"),
                window_free = free, "shared buffer heap creation or mapping failed in the steered window");
            #[cfg(test)]
            eprintln!("shared buffer heap creation or mapping failed, window {window:#x} free: {free}");
            if missed.len() + failures >= MAX_ATTEMPTS {
                drop(missed);
                release_prefix(window);
                return Err("heap creation, residency or mapping failed");
            }
            if !free {
                release_prefix(window);
                window = place()?;
            }
            continue;
        };
        let cpu = data as usize;
        let line = format!("heap={} window={window:#x} cpu={cpu:#x} bytes={native:#x} prefix={prefix:#x} \
            attempt={} regions={} refused={} steering_us={} window_us={}", kind.name(), missed.len() + failures + 1,
            steered.regions, steered.refused, steered.steering_us, steered.window_us);
        let source = (cpu != window).then(|| miss_source(&steered, cpu));
        tracing::info!(heap = kind.name(), window = format_args!("{window:#x}"), cpu = format_args!("{cpu:#x}"),
            bytes = native, prefix, attempt = missed.len() + failures + 1, regions = steered.regions,
            refused = steered.refused, steering_us = steered.steering_us, window_us = steered.window_us,
            hit = cpu == window, miss = source.as_deref().unwrap_or(""), "shared buffer CPU address steering");
        #[cfg(test)]
        eprintln!("shared buffer steering: {line} hit={} {}", cpu == window, source.as_deref().unwrap_or(""));
        if cpu == window {
            break (heap, buffer, data, line);
        }
        // SAFETY: mapped above; nothing was written or published.
        unsafe { buffer.Unmap(0, Some(&D3D12_RANGE::default())) };
        misses.push(format!("{cpu:#x}"));
        missed.push((heap, buffer));
        if missed.len() + failures >= MAX_ATTEMPTS {
            drop(missed);
            release_prefix(window);
            *STEERING.lock().unwrap_or_else(|e| e.into_inner()) =
                Some(format!("{line} misses={}", misses.join(",")));
            return Err("driver mapping missed the steered window");
        }
    };
    drop(missed);
    let base = window - prefix;
    let line = if misses.is_empty() { line } else { format!("{line} earlier_misses={}", misses.join(",")) };
    #[cfg(feature = "diagnostics")]
    {
        use crate::procmem::pandora_owners::{self as owners, GpuOwner};
        let owner = match kind {
            HeapKind::WriteBack => GpuOwner::SharedNativeWb,
            HeapKind::WriteCombine => GpuOwner::SharedNativeWc,
            HeapKind::GpuUpload => GpuOwner::SharedNativeBar,
        };
        owners::track(&heap, owner, native as u64);
    }
    let (gpu, zero_us) = crate::pandora_unified::install(heap, buffer, data, 0, window as u64, native as u64, None);
    *NATIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some((window, native));
    crate::pandora_engine_dynamic::start(base, native);
    BYTES.store(native as u64, Relaxed);
    *STEERING.lock().unwrap_or_else(|e| e.into_inner()) = Some(line);
    tracing::info!(heap = kind.name(), base = format_args!("{base:#x}"), cpu = format_args!("{window:#x}"),
        gpu = format_args!("{gpu:#x}"), bytes = native, zero_us, "shared buffer backed by a fresh mapped heap");
    Ok(base)
}

/// The title's layout in the write-back heap, for tests elsewhere in the
/// crate; `None` when the device cannot.
#[cfg(test)]
pub(crate) fn allocate_for_test(host: &crate::host::Host) -> Option<usize> {
    if !supported(host, HeapKind::WriteBack) {
        return None;
    }
    allocate_on(host, 0x0B90_0000, 0x0AE0_0000, u32::MAX as usize, HeapKind::WriteBack).ok()
}

/// One native span at a time across the crate's tests.
#[cfg(test)]
pub(crate) fn test_turn() -> std::sync::MutexGuard<'static, ()> {
    static TURN: Mutex<()> = Mutex::new(());
    TURN.lock().unwrap_or_else(|e| e.into_inner())
}

/// The title released the native span. Lists and descriptors can still hold
/// the heap until their last reference.
pub fn release(at: usize) -> bool {
    let mut native = NATIVE.lock().unwrap_or_else(|e| e.into_inner());
    if native.is_none_or(|(start, _)| start != at) {
        return false;
    }
    *native = None;
    BYTES.store(0, Relaxed);
    drop(native);
    crate::pandora_engine_dynamic::end(at);
    crate::pandora_unified::release(at)
}

pub(crate) fn log() {
    if !enabled() {
        return;
    }
    let steering = STEERING.lock().unwrap_or_else(|e| e.into_inner()).clone();
    tracing::info!(shared_native_bytes = bytes(), steering = steering.as_deref().unwrap_or("not asked"),
        "shared buffer below 4 GiB (VICTORY_SHARED_NATIVE)");
}

#[cfg(test)]
mod tests {
    use super::*;

    const MIB: usize = 1 << 20;

    #[test]
    fn shared_native_heap_kind_defaults_to_write_back() {
        assert_eq!(HeapKind::from_env(None), HeapKind::WriteBack);
        assert_eq!(HeapKind::from_env(Some("wb")), HeapKind::WriteBack);
        assert_eq!(HeapKind::from_env(Some(" upload ")), HeapKind::GpuUpload);
        assert_eq!(HeapKind::from_env(Some("wc")), HeapKind::WriteCombine);
        assert_eq!(HeapKind::WriteBack.properties().CPUPageProperty, D3D12_CPU_PAGE_PROPERTY_WRITE_BACK);
        assert_eq!(HeapKind::GpuUpload.properties().Type, D3D12_HEAP_TYPE_GPU_UPLOAD);
    }

    #[test]
    fn shared_native_window_is_the_highest_with_room_for_the_prefix() {
        let regions = [(0x10000, 0x100000), (0x2000_0000, 0x3000_0000), (0x8000_0000, 0x8100_0000)];
        // The highest region is too small; the window ends at its region's
        // end, on the alignment, with the prefix inside the region.
        let window = choose_window(&regions, 11 * MIB, 174 * MIB, u32::MAX as usize, WINDOW_ALIGNMENT).unwrap();
        assert_eq!(window % WINDOW_ALIGNMENT, 0);
        assert!(window - 11 * MIB >= 0x2000_0000 && window + 174 * MIB <= 0x3000_0000);
        assert_eq!(window, (0x3000_0000 - 174 * MIB) & !(WINDOW_ALIGNMENT - 1));
        // The limit is inclusive and clips a region.
        assert_eq!(choose_window(&[(0x1_0000_0000 - 4 * MIB, 0x1_0000_0000 + 64 * MIB)], MIB, 2 * MIB,
            u32::MAX as usize, WINDOW_ALIGNMENT), Some(0x1_0000_0000 - 2 * MIB));
        assert_eq!(choose_window(&[(0x1_0000_0000, 0x2_0000_0000)], 0, 2 * MIB, u32::MAX as usize, WINDOW_ALIGNMENT), None);
        assert_eq!(choose_window(&regions[..1], 0, 2 * MIB, u32::MAX as usize, WINDOW_ALIGNMENT), None);
        assert_eq!(choose_window(&[(8 * MIB, 15 * MIB)], 0, 2 * MIB, 15 * MIB - 1, 4 * MIB), Some(12 * MIB));
    }

    #[test]
    fn shared_native_steering_leaves_only_the_window_and_small_holes() {
        let size = 8 * MIB;
        let window = 0x4000_0000;
        let regions = [
            (0x10000, 0x10000 + 4 * MIB),          // too small: stays free
            (window - 9 * MIB, window + 20 * MIB), // around the window
            (0x7_0000_0000, 0x8_0000_0000),        // large: reserved
            (0x9_0000_1000, 0x9_0080_0000 + 0x1000), // size only before granularity rounding
        ];
        let blocked = blocking(&regions, window, size);
        assert_eq!(blocked, vec![(window - 9 * MIB, window), (window + size, window + 20 * MIB),
            (0x7_0000_0000, 0x8_0000_0000)]);
        assert!(blocked.iter().all(|&(s, e)| e <= window || s >= window + size));
        // A region exactly the window leaves nothing to reserve.
        assert!(blocking(&[(window, window + size)], window, size).is_empty());
    }

    /// N123-SH missed the window: the driver gave the shared heap the still
    /// committed block of a freed heap of about its size. Reproduce that
    /// with a freed 178 MiB heap of each kind; the retry, holding the
    /// recycled block, must land in the window.
    #[test]
    fn shared_native_steering_survives_a_recycled_driver_block() {
        let Some(host) = crate::host::host() else { return };
        let _turn = test_turn();
        for kind in [HeapKind::WriteBack, HeapKind::WriteCombine, HeapKind::GpuUpload] {
            if !supported(host, kind) || kind == HeapKind::GpuUpload && !crate::pandora_unified::supported() {
                eprintln!("{kind:?} unavailable; skipped");
                continue;
            }
            let freed = host.mapped_heap_buffer(178 << 20, kind.properties(), |map| map())
                .map(|made| made.2 as usize).expect("a plain heap");
            let (total, native) = (0x0B90_0000, 0x0AE0_0000);
            let base = allocate_on(host, total, native, u32::MAX as usize, kind)
                .unwrap_or_else(|reason| panic!("{kind:?}: {reason}"));
            let line = STEERING.lock().unwrap().clone().unwrap();
            eprintln!("{kind:?}: freed block {freed:#x}; {line}");
            assert!(contains(base + total - native, native));
            assert!(release(base + total - native));
            // SAFETY: the test's prefix placeholder.
            unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
        }
    }

    /// The driver honours the window: a fresh heap's mapping lands exactly
    /// in it, below 4 GiB, after the prefix placeholder, and both processors
    /// see the same bytes. Run on the card and on WARP.
    #[test]
    fn shared_native_mapping_lands_in_the_steered_window_below_4_gib() {
        let Some(host) = crate::host::host() else { return };
        let _turn = test_turn();
        for kind in [HeapKind::WriteBack, HeapKind::WriteCombine, HeapKind::GpuUpload] {
            if kind == HeapKind::GpuUpload && !crate::pandora_unified::supported() {
                eprintln!("GPU_UPLOAD unavailable; that kind skipped");
                continue;
            }
            if !supported(host, kind) {
                eprintln!("{kind:?} unavailable; skipped");
                continue;
            }
            // The title's sizes: the driver may allocate smaller VA meanwhile.
            let (total, native) = (0x0B90_0000, 0x0AE0_0000);
            let base = allocate_on(host, total, native, u32::MAX as usize, kind)
                .unwrap_or_else(|reason| panic!("{kind:?}: {reason}"));
            let window = base + total - native;
            assert!(window + native - 1 <= u32::MAX as usize);
            assert!(contains(window, native) && !contains(base, 1));
            let prefix = query(base).unwrap();
            assert_eq!((prefix.BaseAddress as usize, prefix.RegionSize, prefix.State),
                (base, total - native, MEM_RESERVE));
            let shadow = crate::pandora_unified::find(window as u64, native as u64).expect("direct backing");
            assert!(shadow.gpu_resident);
            assert_eq!(crate::pandora_unified::gpu_address(window as u64), window as u64);
            let mut sample = [0xffu8; 64];
            assert!(crate::host::read_into((window + native - 64) as *const u8, &mut sample));
            assert_eq!(sample, [0; 64]);
            // Title CPU stores, then a GPU copy inside the span and back.
            let payload = [0x5a_u8, 0x11, 0xc3, 0x7e, 0x00, 0x99, 0x42, 0xee];
            // SAFETY: the mapping is ours and nothing is in flight.
            unsafe { std::ptr::copy_nonoverlapping(payload.as_ptr(), (window + 256) as *mut u8, payload.len()) };
            crate::pandora_unified::publish();
            let list = host.new_list().unwrap();
            let mut back = [0u8; 8];
            assert!(list.place_copy(window + native - 512, window + 256, payload.len()));
            assert!(list.place_copy(back.as_mut_ptr() as usize, window + native - 512, payload.len()));
            list.close();
            host.execute_sync_internal(&list);
            assert_eq!(back, payload, "{kind:?}");
            let mut seen = [0u8; 8];
            assert!(crate::host::read_into((window + native - 512) as *const u8, &mut seen));
            assert_eq!(seen, payload, "{kind:?}: the GPU's copy seen through the title's pointer");
            assert!(release(window));
            assert!(crate::pandora_unified::find(window as u64, 1).is_none());
            // SAFETY: the test's own placeholder.
            unsafe { VirtualFree(base as *mut c_void, 0, MEM_RELEASE) };
            if let Some(error) = host.log_messages() {
                panic!("{kind:?}: {error}");
            }
        }
    }
}
