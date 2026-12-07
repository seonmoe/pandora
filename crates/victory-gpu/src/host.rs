//! The host GPU: one D3D12 device and direct queue (decision 0007), and a
//! window to present on.
//!
//! shortcut: every submission is waited for, so CPU and GPU never overlap
//! (unless `VICTORY_LATE_WAIT=1`, see [`late`]);
//! overlap them with per-submission fences once more than clears run.

use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use anyhow::Context;
use windows::Win32::Foundation::{HANDLE, HWND, LPARAM, LRESULT, RECT, WAIT_OBJECT_0, WPARAM};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::Win32::System::LibraryLoader::GetModuleHandleW;
use windows::Win32::System::Threading::{CreateEventW, INFINITE, WaitForSingleObject};
use windows::Win32::UI::WindowsAndMessaging::*;
use windows::core::{Interface, PCWSTR, w};

/// Resource states without the console's own bits (compression hints from
/// bit 25 up), which the host rejects.
pub(crate) fn pc_state(state: u32) -> u32 {
    state & 0x01ff_ffff
}

/// A console state as a host texture state: PC bits only, and none of the
/// buffer-only ones the console allows on textures (vertex, constant and
/// index buffer, stream out, indirect arguments, as in "generic read").
pub(crate) fn texture_state(state: u32) -> u32 {
    const BUFFER_ONLY: u32 = 0x1 | 0x2 | 0x100 | 0x200;
    pc_state(state) & !BUFFER_ONLY
}

/// Render target views live only until their command is recorded, so a
/// ring of host descriptors is enough.
const RTV_RING: u32 = 1024;

/// Reusable submit-thread scratch buffers, cleared before `Host::submit`
/// returns so command-list COM references are never retained past submission.
#[derive(Default)]
struct SubmitScratch {
    lists: Vec<Option<ID3D12CommandList>>,
    firsts: Vec<usize>,
    planned: Vec<PreludeWork>,
}

/// Only runs with a prelude need a slot. Workers finish out of order,
/// but the submitter consumes slots in their original run order.
struct PreludeWork {
    run: usize,
    plan: Mutex<Option<pandora_submitwork::SendPreludePlan>>,
    recorded: Mutex<Option<pandora_submitwork::SendRecordedPrelude>>,
}

struct SubmitScratchGuard<'a>(std::sync::MutexGuard<'a, SubmitScratch>);

impl Drop for SubmitScratchGuard<'_> {
    fn drop(&mut self) {
        self.0.lists.clear();
        self.0.firsts.clear();
        self.0.planned.clear();
    }
}

pub(crate) struct Host {
    pub(crate) device: ID3D12Device,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// The last reserved value on `fence`, including published sends.
    submitted: Mutex<u64>,
    submit_scratch: Mutex<SubmitScratch>,
    tile_flights: pandora_submitwork::TileFlights,
    event: HANDLE,
    // Kept alive so `rtv_start` remains valid.
    #[allow(dead_code)]
    rtvs: ID3D12DescriptorHeap,
    rtv_start: usize,
    rtv_size: u32,
    /// A ring of depth views, used as `rtvs`.
    #[allow(dead_code)]
    dsvs: ID3D12DescriptorHeap,
    dsv_start: usize,
    dsv_size: u32,
    next_dsv: AtomicU32,
    /// With `VICTORY_D3D12_DEBUG` set (diagnostics builds): the debug
    /// layer's messages.
    messages: Option<ID3D12InfoQueue>,
    next_rtv: AtomicU32,
    presenter: Mutex<Presentation>,
    /// The adapter the device is on, for its memory budget
    /// ([`Host::video_memory`]); `None` if the system does not name it.
    adapter: Option<IDXGIAdapter3>,
    /// 1-descriptor shader-visible fallback heaps bound when a command list
    /// omits a view or sampler heap while using directly-indexed root signatures.
    fallback_view: OnceLock<Option<ID3D12DescriptorHeap>>,
    fallback_sampler: OnceLock<Option<ID3D12DescriptorHeap>>,
    /// With [`relay_copy`]: the card's copy queue and the list for it, made
    /// once ([`Host::relay_copying`]); `None` inside if they could not be.
    relay_copying: OnceLock<Option<(Prelude, ID3D12CommandQueue)>>,
}

// SAFETY: D3D12 devices, queues, fences and descriptor heaps are
// free-threaded; the event handle is only waited on under `submitted`.
unsafe impl Send for Host {}
// SAFETY: as above.
unsafe impl Sync for Host {}

/// Host objects the title let go of while a submission may still use them
/// (a texture its descriptors name, a descriptor slot's old resource), by
/// the submission count they wait for. The title's descriptor writes and
/// releases reach the host at once, from its own threads, while the host
/// runs a submission: freeing there is a GPU page fault on the freed
/// texture (a device hang).
const RETIRED_SHARDS: usize = 16;
static RETIRED: [Mutex<std::collections::VecDeque<(u64, Retired)>>; RETIRED_SHARDS] =
    [const { Mutex::new(std::collections::VecDeque::new()) }; RETIRED_SHARDS];

fn retired_shard() -> &'static Mutex<std::collections::VecDeque<(u64, Retired)>> {
    static NEXT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);
    thread_local! {
        static INDEX: usize = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) & (RETIRED_SHARDS - 1);
    }
    &RETIRED[INDEX.with(|&i| i)]
}
/// Submissions started and finished (waited for).
static STARTED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static FINISHED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A retired object, dropped on whatever thread finishes the submission.
#[allow(dead_code)]
enum Retired {
    Any(Box<dyn std::any::Any>),
    /// What a descriptor slot showed: 20,000 a frame, without a box each.
    Resource(ID3D12Resource),
}
// SAFETY: what is retired is D3D12 objects (free-threaded) and the
// reference-counted wrappers holding them, dropped once.
unsafe impl Send for Retired {}

/// Milliseconds since the first call.
pub(crate) fn now_ms() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64
}

/// [`now_ms`] to the system's tick (16 ms): a few nanoseconds, where the
/// performance counter's are 25. For what is noted tens of thousands of
/// times a frame and read in tenths of a second.
pub(crate) fn coarse_ms() -> u64 {
    use windows_sys::Win32::System::SystemInformation::GetTickCount64;
    // The same beginning as `now_ms`.
    static BEGAN: OnceLock<u64> = OnceLock::new();
    // SAFETY: a plain query.
    let now = unsafe { GetTickCount64() };
    now.saturating_sub(*BEGAN.get_or_init(|| now.saturating_sub(now_ms())))
}

/// This moment, for telling later how long ago it was ([`long_ago`]): the
/// frames begun so far (high half, `crate::frame::current`) and tenths of a
/// second since the start. Host copies of title memory, staging buffers and
/// host textures note when they were last used with it.
pub(crate) fn moment() -> u64 {
    (crate::frame::current() << 32) | ((coarse_ms() / 100) & 0xffff_ffff)
}

/// Whether `moment` lies at least `ms` milliseconds and `frames` frames
/// back. Both: at seconds per frame, what every frame uses is not touched
/// for seconds, and at many frames per second not for many frames. (A title
/// that never waits for frames has no frame count: nothing is then idle.)
pub(crate) fn long_ago(moment: u64, ms: u64, frames: u64) -> bool {
    let now = self::moment();
    let tenths = (now & 0xffff_ffff).saturating_sub(moment & 0xffff_ffff);
    (now >> 32).saturating_sub(moment >> 32) >= frames && tenths * 100 >= ms
}

/// For tests (the memory bench, `membench`): the free physical RAM that
/// [`available_physical_ram`] and the pressure of [`crate::residency`] tell,
/// plus one; 0 (the default): the system's. What is kept by free RAM
/// (`ram_idle_ms`) is looked at with it.
#[cfg(test)]
pub(crate) static FREE_RAM_SAID: std::sync::atomic::AtomicU64 =
    std::sync::atomic::AtomicU64::new(0);

/// Available physical RAM on the host in bytes, from `GlobalMemoryStatusEx`.
pub(crate) fn available_physical_ram() -> Option<u64> {
    #[cfg(test)]
    if let Some(said) = FREE_RAM_SAID.load(Ordering::Relaxed).checked_sub(1) {
        return Some(said);
    }
    use windows_sys::Win32::System::SystemInformation::{GlobalMemoryStatusEx, MEMORYSTATUSEX};
    // SAFETY: plain data the call fills in.
    let mut m: MEMORYSTATUSEX = unsafe { std::mem::zeroed() };
    m.dwLength = std::mem::size_of::<MEMORYSTATUSEX>() as u32;
    // SAFETY: a sized structure.
    let ok = unsafe { GlobalMemoryStatusEx(&mut m) } != 0;
    ok.then_some(m.ullAvailPhys)
}

/// Whether new memory is made resident, and waited for, before anything can
/// name it (on by default; `VICTORY_WAIT_RESIDENT=0`: as before). A heap or
/// resource of the default kind is resident once it is made, but its
/// mapping into the card's address space is work of the system's that runs
/// later: only lists sent after it wait for it. Lists sent before run on,
/// and read our descriptor heaps as they are: a slot that shows a texture
/// in a new block is a page fault for them until the block is mapped. The
/// device losses of the night of 2026-11-25 were that (run n08: the fault
/// lay in a texture made in the same tenth of a second, in a new block).
fn wait_resident() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0"))
}

/// Whether plain buffers are waited for as well ([`wait_resident`]).
/// `VICTORY_WAIT_RESIDENT=textures` waits for texture blocks and textures
/// only: the device losses above lay in texture blocks, and the waits for
/// buffers are most of them (an RTX 4090 run: 59,000 waits, 18.1 s, the
/// longest 1.2 s; on an RTX 3080, 212,000 waits, 60.8 s, Belobug issue #346).
fn wait_resident_buffers() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WAIT_RESIDENT").is_none_or(|v| v != "0" && v != "textures"))
}

/// The flag memory is made with that [`resident`] waits for.
pub(crate) fn not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident() { D3D12_HEAP_FLAG_CREATE_NOT_RESIDENT } else { D3D12_HEAP_FLAG_NONE }
}

/// [`not_resident`], [`resident`] and [`mapped`] for a plain buffer
/// ([`wait_resident_buffers`]).
fn buffer_not_resident() -> D3D12_HEAP_FLAGS {
    if wait_resident_buffers() { not_resident() } else { D3D12_HEAP_FLAG_NONE }
}

fn buffer_resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    if wait_resident_buffers() { resident(device, object) } else { Ok(()) }
}

fn buffer_mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    if wait_resident_buffers() { mapped(device) } else { Ok(()) }
}

/// How much new memory is made without zeros (`VICTORY_NOT_ZEROED`, default
/// 0: all of it zeroed). 1: texture blocks and committed textures the title
/// fills, whose every texel is uploaded before anything reads it. 2: render
/// targets and depth buffers too, which the title clears before use. Never
/// unordered-access textures or buffers. The system zeroes memory it hands
/// to a process unless it was that process's own before; in a play
/// run of 2026-11-27 making new memory resident took 2.4 s of the first
/// world frame (29k calls, 23.9 s over the run).
fn zero_level() -> u8 {
    static LEVEL: OnceLock<u8> = OnceLock::new();
    *LEVEL.get_or_init(|| std::env::var("VICTORY_NOT_ZEROED").ok().and_then(|v| v.parse().ok()).unwrap_or(0))
}

/// [`not_resident`], plus not zeroed for memory of `level` (see
/// [`zero_level`]: 1 title-filled textures and their blocks, 2 targets and
/// depth).
pub(crate) fn fresh(level: u8) -> D3D12_HEAP_FLAGS {
    if level != 0 && zero_level() >= level {
        not_resident() | D3D12_HEAP_FLAG_CREATE_NOT_ZEROED
    } else {
        not_resident()
    }
}

/// A queue of its own that new memory is waited for with ([`mapped`]).
struct Aside {
    owner: ID3D12Device,
    queue: ID3D12CommandQueue,
    list: ID3D12CommandList,
    fence: ID3D12Fence,
    event: windows::Win32::Foundation::HANDLE,
    value: u64,
    _keep: (ID3D12CommandAllocator, [ID3D12Resource; 2]),
}
// SAFETY: D3D12 objects are free-threaded, the event is waited on by one
// thread at a time (the lock).
unsafe impl Send for Aside {}

static ASIDE: Mutex<Option<Aside>> = Mutex::new(None);

/// New memory of the card is mapped into its address space when this
/// returns: a copy of a few bytes is sent to a queue of ours after the
/// memory was made, which the system starts only when all mappings asked
/// for so far are done, and waited for. (`MakeResident` came back before
/// that: run n11 was lost as n08 was with it alone.) Best done off a hot
/// path: a tenth of a millisecond to some.
pub(crate) fn mapped(device: &ID3D12Device) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    with_aside_sync(device, |a| {
        // SAFETY: the queue, closed list and its resources belong to this device.
        unsafe { gpu_execute!(a.queue, &[Some(a.list.clone())]) };
    })?;
    let us = started.elapsed().as_micros() as u64;
    MAPPED[0].fetch_add(1, Ordering::Relaxed);
    MAPPED[1].fetch_add(us, Ordering::Relaxed);
    MAPPED[2].fetch_max(us, Ordering::Relaxed);
    let n = MAPPED[0].load(Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        tracing::info!(
            "new card memory waited for until it is mapped (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            MAPPED[1].load(Ordering::Relaxed) as f64 / 1000.0,
            MAPPED[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    Ok(())
}

/// Times, microseconds and the longest of [`mapped`].
static MAPPED: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Runs `f` on the dedicated `COPY` queue under `ASIDE`'s lock, then signals
/// and waits for completion so GPU page-table updates (`UpdateTileMappings`)
/// are visible to every queue before returning.
pub(crate) fn with_copy_queue_sync(
    device: &ID3D12Device,
    f: impl FnOnce(&ID3D12CommandQueue),
) -> windows::core::Result<()> {
    with_aside_sync(device, |a| f(&a.queue))
}

impl Drop for Aside {
    fn drop(&mut self) {
        // SAFETY: this instance owns the event. The queue lock excludes waiters.
        unsafe { let _ = windows::Win32::Foundation::CloseHandle(self.event); }
    }
}

/// Mapping probes and tile updates share one checked completion path.
/// A queue and its fence can only cover work on their original device.
fn with_aside_sync(device: &ID3D12Device, send: impl FnOnce(&Aside)) -> windows::core::Result<()> {
    let mut aside = ASIDE.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: plain object creation; the objects the list names are kept.
    unsafe {
        if aside.as_ref().is_none_or(|a| a.owner.as_raw() != device.as_raw()) {
            let buffer = |kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES| -> windows::core::Result<ID3D12Resource> {
                let mut made: Option<ID3D12Resource> = None;
                device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: 256,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    state,
                    None,
                    &mut made,
                )?;
                made.ok_or_else(windows::core::Error::empty)
            };
            let from = buffer(D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let to = buffer(D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_COPY,
                ..Default::default()
            })?;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
            list.CopyBufferRegion(&to, 0, &from, 0, 16);
            list.Close()?;
            *aside = Some(Aside {
                owner: device.clone(),
                queue,
                list: list.cast()?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                event: CreateEventW(None, false, false, None)?,
                value: 0,
                _keep: (allocator, [from, to]),
            });
        }
        let Some(a) = aside.as_mut() else { return Ok(()) };
        send(a);
        a.value += 1;
        a.queue.Signal(&a.fence, a.value)?;
        let mut done = a.fence.GetCompletedValue();
        if done < a.value {
            a.fence.SetEventOnCompletion(a.value, a.event)?;
            if WaitForSingleObject(a.event, INFINITE) != WAIT_OBJECT_0 {
                return Err(windows::core::Error::from_thread());
            }
            done = a.fence.GetCompletedValue();
        }
        checked_completion(done, a.value)?;
    }
    Ok(())
}

/// New memory (made with [`not_resident`]) is resident when this returns.
pub(crate) fn resident(device: &ID3D12Device, object: &impl Interface) -> windows::core::Result<()> {
    if !wait_resident() {
        return Ok(());
    }
    let started = std::time::Instant::now();
    let object: ID3D12Pageable = object.cast()?;
    // SAFETY: a live heap or resource of the device's.
    let made = unsafe { device.MakeResident(&[Some(object)]) };
    let us = started.elapsed().as_micros() as u64;
    RESIDENT[0].fetch_add(1, Ordering::Relaxed);
    RESIDENT[1].fetch_add(us, Ordering::Relaxed);
    RESIDENT[2].fetch_max(us, Ordering::Relaxed);
    static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let n = RESIDENT[0].load(Ordering::Relaxed);
    if n >= 1000 * (SAID.load(Ordering::Relaxed) + 1) {
        SAID.store(n / 1000, Ordering::Relaxed);
        tracing::info!(
            "new memory waited for (VICTORY_WAIT_RESIDENT=0: not), since the start: {n} times, {:.1} ms, the longest {:.1} ms",
            RESIDENT[1].load(Ordering::Relaxed) as f64 / 1000.0,
            RESIDENT[2].load(Ordering::Relaxed) as f64 / 1000.0
        );
    }
    made
}

/// Whether memory of the card that shaders use every frame is made with the
/// highest residency priority (`VICTORY_RESIDENCY_HIGH=1`; off by default):
/// card buffers (card sides of title buffers and windows, hash buffers) and
/// render targets, depth, and unordered-access textures and their twins.
/// Plain textures keep the normal priority. When the card's budget runs short
/// the system moves memory into the PC's, and with this it moves plain
/// textures first. Same-settings runs step once into frames 40% slower at
/// 167-240 s and stay there, the card busy at low power, as if something it
/// reads every frame went to the PC's memory.
fn residency_high() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESIDENCY_HIGH").is_some_and(|v| v == "1"))
}

/// Gives new card memory shaders use every frame the highest residency
/// priority, with [`residency_high`].
pub(crate) fn hot(device: &ID3D12Device, object: &impl Interface) {
    if !residency_high() {
        return;
    }
    let (Ok(device), Ok(object)) = (device.cast::<ID3D12Device1>(), object.cast::<ID3D12Pageable>()) else {
        return;
    };
    // SAFETY: a live heap or resource of the device's, one object and one priority.
    let set = unsafe { device.SetResidencyPriority(1, &Some(object), &D3D12_RESIDENCY_PRIORITY_MAXIMUM) };
    let n = HOT[0].fetch_add(1, Ordering::Relaxed) + 1;
    if set.is_err() {
        HOT[1].fetch_add(1, Ordering::Relaxed);
    }
    if n == 1 || n.is_multiple_of(1000) {
        tracing::info!(
            "card memory shaders use every frame kept on the card before textures (VICTORY_RESIDENCY_HIGH), since the start: {n} allocations, {} refused",
            HOT[1].load(Ordering::Relaxed)
        );
    }
}

/// Allocations [`hot`] gave the highest priority, and those the system refused.
static HOT: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];
/// Whether new memory is only asked to be made resident where it is made
/// (`VICTORY_RESIDENT_LATER`; on by default, `0` waits inline), with
/// `EnqueueMakeResident`: the system pages it in while we go on and signals
/// a fence of ours. What could name it waits then: a slot of our descriptor
/// heap before it is written ([`settle`]: on the CPU, then [`mapped`] once for
/// all asked so far, since lists already sent read the heap as it is), and a
/// queue before lists are sent to it ([`before_send`]: on the card). Memory the
/// CPU maps where it is made is still waited for there.
fn resident_later() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_RESIDENT_LATER").is_none_or(|v| v != "0"))
}

/// The fence [`resident_soon`] asks with, and the device that asks.
struct ResidencyQueue {
    owner: ID3D12Device,
    asker: ID3D12Device3,
    fence: ID3D12Fence,
}
static LATER: OnceLock<Option<ResidencyQueue>> = OnceLock::new();
/// Highest fence point visible to arbitrary descriptor writers. Private
/// image blocks keep their own point until the producer finishes staging.
static ASKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static SETTLED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
/// Asked, microseconds asking, settles that waited, microseconds of them
/// (with [`mapped`]), the longest, queue waits.
static LATER_STATS: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// New memory (made with [`not_resident`]) is resident when this returns,
/// and mapped too with `map`; with [`resident_later`], asked to be.
pub(crate) fn resident_soon(device: &ID3D12Device, object: &impl Interface, map: bool) -> windows::core::Result<()> {
    let point = enqueue_residency(device, object, map)?;
    // Two publishers can return from EnqueueMakeResident in either order.
    if point != 0 {
        ASKED.fetch_max(point, Ordering::Release);
    }
    Ok(())
}

/// The caller owns the dependency until it calls settle_through. Only use
/// this for private resources that cannot escape before that boundary.
pub(crate) fn enqueue_residency(device: &ID3D12Device, object: &impl Interface, map: bool) -> windows::core::Result<u64> {
    if !wait_resident() {
        return Ok(0);
    }
    if resident_later()
        && let Some(ResidencyQueue { owner, asker, fence }) = LATER
            .get_or_init(|| {
                // SAFETY: plain creation.
                let made = device.cast::<ID3D12Device3>().and_then(|asker| Ok(ResidencyQueue {
                    owner: device.clone(), asker,
                    fence: unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? },
                }));
                made.inspect_err(|e| tracing::warn!(error = %e, "no EnqueueMakeResident: new memory is waited for where it is made")).ok()
            })
            .as_ref()
        && owner.as_raw() == device.as_raw()
    {
        static ASKING: Mutex<u64> = Mutex::new(0);
        let started = std::time::Instant::now();
        let object: ID3D12Pageable = object.cast()?;
        let mut last = ASKING.lock().unwrap_or_else(|e| e.into_inner());
        let value = *last + 1;
        // SAFETY: a live heap or resource of the device's, our fence.
        unsafe { asker.EnqueueMakeResident(D3D12_RESIDENCY_FLAG_NONE, &[Some(object)], fence, value)? };
        *last = value;
        LATER_STATS[0].fetch_add(1, Ordering::Relaxed);
        LATER_STATS[1].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
        return Ok(value);
    }
    resident(device, object)?;
    if map { mapped(device)?; }
    Ok(0)
}

/// What [`resident_soon`] asked for is resident and mapped when this
/// returns. Called before a slot of our descriptor heap is written.
pub(crate) fn settle() {
    if let Err(error) = settle_through(ASKED.load(Ordering::Acquire)) {
        fail(format_args!("descriptor residency failed: {error}"));
    }
}

/// Independent descriptor heaps (for example, software-device replays)
/// cannot reference memory or fence points from the primary device.
pub(crate) fn settle_for(device: &ID3D12Device) {
    let asked = ASKED.load(Ordering::Acquire);
    if asked > SETTLED.load(Ordering::Acquire)
        && let Some(Some(queue)) = LATER.get()
        && queue.owner.as_raw() == device.as_raw()
        && let Err(error) = wait_asked(asked)
    {
        fail(format_args!("descriptor residency failed: {error}"));
    }
}

pub(crate) fn settle_through(asked: u64) -> windows::core::Result<()> {
    if asked > SETTLED.load(Ordering::Acquire) {
        wait_asked(asked)?;
    }
    Ok(())
}

fn checked_completion(done: u64, requested: u64) -> windows::core::Result<u64> {
    if done == u64::MAX {
        Err(windows::core::Error::from_hresult(windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED))
    } else if done < requested {
        Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_FAIL))
    } else {
        Ok(done)
    }
}

#[cold]
fn wait_asked(asked: u64) -> windows::core::Result<()> {
    // (The event's handle as a number: a handle is not Send.)
    static WAITING: Mutex<Option<usize>> = Mutex::new(None);
    let ResidencyQueue { owner, fence, .. } = LATER.get().and_then(Option::as_ref).ok_or_else(windows::core::Error::empty)?;
    let started = std::time::Instant::now();
    let mut event = WAITING.lock().unwrap_or_else(|e| e.into_inner());
    if SETTLED.load(Ordering::Acquire) >= asked {
        return Ok(());
    }
    // SAFETY: our fence, an event only this lock's holder waits on.
    let covered = unsafe {
        if fence.GetCompletedValue() < asked {
            if event.is_none() {
                *event = CreateEventW(None, false, false, None).ok().map(|e| e.0 as usize);
            }
            match event.map(|e| HANDLE(e as *mut _)) {
                Some(e) if fence.SetEventOnCompletion(asked, e).is_ok() => {
                    if WaitForSingleObject(e, INFINITE) != WAIT_OBJECT_0 {
                        return Err(windows::core::Error::from_thread());
                    }
                }
                _ => {
                    while fence.GetCompletedValue() < asked {
                        std::thread::yield_now();
                    }
                }
            }
        }
        checked_completion(fence.GetCompletedValue(), asked)?
    };
    // The mapping probe is issued after this snapshot. One probe covers
    // every earlier completed allocation, including other private blocks.
    mapped(owner)?;
    SETTLED.fetch_max(covered, Ordering::Release);
    let us = started.elapsed().as_micros() as u64;
    let n = LATER_STATS[2].fetch_add(1, Ordering::Relaxed) + 1;
    LATER_STATS[3].fetch_add(us, Ordering::Relaxed);
    LATER_STATS[4].fetch_max(us, Ordering::Relaxed);
    if n == 1 || n.is_multiple_of(200) {
        let ms = |i: usize| LATER_STATS[i].load(Ordering::Relaxed) as f64 / 1000.0;
        tracing::info!(
            "new memory asked to be resident where it is made (VICTORY_RESIDENT_LATER=0: wait inline), since the start: {} times, {:.1} ms asking; waited for before a descriptor slot {n} times, {:.1} ms with the mapping, the longest {:.1} ms; queues waited on the card {} times",
            LATER_STATS[0].load(Ordering::Relaxed),
            ms(1),
            ms(3),
            ms(4),
            LATER_STATS[5].load(Ordering::Relaxed)
        );
    }
    Ok(())
}

#[cfg(test)]
#[test]
fn residency_completion_rejects_early_wakes_and_device_loss() {
    assert_eq!(checked_completion(12, 9).unwrap(), 12);
    assert_eq!(checked_completion(9, 9).unwrap(), 9);
    assert!(checked_completion(8, 9).is_err());
    assert_eq!(checked_completion(u64::MAX, 9).unwrap_err().code(),
        windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED);
}

/// Lists sent to `queue` after this wait on the card for what
/// [`resident_soon`] asked for.
pub(crate) fn before_send(queue: &ID3D12CommandQueue) {
    before_send_point(queue, ASKED.load(Ordering::Acquire));
}

/// Lists sent to `queue` after this wait on the card for `asked` from
/// [`enqueue_residency`] without publishing `asked` to unrelated threads.
pub(crate) fn before_send_point(queue: &ID3D12CommandQueue, asked: u64) {
    if asked == 0 || asked <= SETTLED.load(Ordering::Acquire) {
        return;
    }
    let Some(Some(ResidencyQueue { fence, .. })) = LATER.get() else { return };
    // SAFETY: our fence and a live queue.
    unsafe {
        let done = fence.GetCompletedValue();
        if done == u64::MAX {
            fail(format_args!("device removed before queue residency wait"));
        } else if done < asked {
            if let Err(error) = queue.Wait(fence, asked) {
                fail(format_args!("queue residency wait failed ({error})"));
            }
            LATER_STATS[5].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Times, microseconds and the longest of [`resident`].
static RESIDENT: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether memory the card was given stays with it while there is room (on
/// by default; `VICTORY_KEEP_FREED=0`: it is given back as before). A shader
/// that reads past a view (a raw load through a typed, structured or
/// constant buffer view has no end on AMD: `indirect::tests::raw_loads_past_views`)
/// or through a slot that shows wrong data reads whatever lies there, and
/// nothing happens; where memory was given back it is a page fault, and the
/// device is lost. Both losses of 2026-11-25 were reads in memory given back
/// seconds before (a block of textures; a list's scratch and a window of
/// title memory). Kept are: empty blocks of textures ([`crate::pool`]) below
/// 85 % of the card's budget, windows of title memory and staging buffers
/// for five minutes with 12 GiB of the PC's memory free, and 1 GiB of
/// scratch chunks.
pub(crate) fn keep_freed() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_KEEP_FREED").is_none_or(|v| v != "0"))
}

/// Effective idle timeout (in milliseconds) for system-RAM caches (staging
/// buffers, loose shadows, and the mapped pipeline library), scaled down
/// when free physical RAM is low. Never returns less than 2,000 ms.
/// With plenty of it five minutes ([`keep_freed`]).
pub(crate) fn ram_idle_ms(avail_phys: Option<u64>) -> u64 {
    let effective = match (avail_phys, crate::residency::headroom()) {
        (Some(a), Some(b)) => Some(a.min(b)),
        (a, b) => a.or(b),
    };
    ram_idle_for(effective, keep_freed() && !crate::residency::limited_host_ram())
}

fn ram_idle_for(avail_phys: Option<u64>, keep: bool) -> u64 {
    const GIB: u64 = 1024 * 1024 * 1024;
    const KEPT_MS: u64 = 300_000;
    if keep && avail_phys.is_some_and(|avail| avail >= 12 * GIB) {
        return KEPT_MS;
    }
    const NORMAL_MS: u64 = 10_000;
    const MODERATE_MS: u64 = 5_000;
    const HIGH_MS: u64 = 2_000;
    let Some(avail) = avail_phys else {
        return NORMAL_MS;
    };
    if avail < 2 * GIB {
        HIGH_MS
    } else if avail < 4 * GIB {
        MODERATE_MS
    } else {
        NORMAL_MS
    }
}

/// How many references are held on a host object (its COM count): ours
/// all, since the host's views and commands hold none. A buffer or texture
/// with one is held by its owner alone: no descriptor slot keeps it
/// (`HostHeap::kept`) and no list (`HostList::keep`).
pub(crate) fn references(object: &impl Interface) -> u32 {
    type Method = unsafe extern "system" fn(*mut std::ffi::c_void) -> u32;
    let raw = object.as_raw();
    // SAFETY: a live COM object, whose first three methods are those of
    // `IUnknown` (query, add a reference, release one); the pair leaves the
    // count as it was, and the release returns it. The first is not called.
    unsafe {
        let methods = *raw.cast::<*const [Method; 3]>();
        ((*methods)[1])(raw);
        ((*methods)[2])(raw)
    }
}

/// Pressure-only retirement of idle host lists and oversized fetch buffers.
/// A process-wide opt-out for matched measurements and compatibility diagnosis.
fn idle_reclaim() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_IDLE_RECLAIM").is_none_or(|v| v != "0"))
}

/// Once a second, before a submission starts: lets go of what nothing
/// names any more (copies of buffer windows and spare allocations).
/// `VICTORY_SWEEP=0` keeps everything, as before.
fn sweep() {
    // The in-place probe and census, if asked for (`VICTORY_INPLACE_PROBE`).
    crate::inplace::tick();
    static ON: OnceLock<bool> = OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_SWEEP").is_none_or(|v| v != "0")) {
        return;
    }
    static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    let now = now_ms();
    let last = LAST.load(Ordering::Relaxed);
    if now < last + 1000
        || LAST
            .compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed)
            .is_err()
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    crate::book::check();
    crate::residency::refresh();
    if crate::residency::pressured() {
        if idle_reclaim() {
            crate::list::trim_idle(now);
        }
        trim_spare_uploads();
        trim_spare_chunks();
        crate::texback::trim_read_backs();
        send::trim();
    }
    if native_backing_active() && ALIVE[4].load(Ordering::Relaxed) > SPARE_MOST {
        let _bytes = trim_scratch_to(SPARE_MOST);
        #[cfg(feature = "diagnostics")]
        NATIVE_SCRATCH_RELEASED.fetch_add(_bytes, Ordering::Relaxed);
    }
    uav_pool::sweep_uav_spare();
    sample_memory();
    let mut stage = crate::timeline::span("sweep: pipeline library trim");
    crate::pipeline::trim_library();
    stage.next("sweep: idle buffer windows");
    crate::shadow::let_go_idle();
}

/// Budget sampling and reclaiming empty allocator blocks have no guest
/// queue dependencies. In N283 a 515 ms Present gap ended as the sweep's
/// memory sample completed. Keep driver and process queries out of the
/// submission lock. The pool already serialises reclaim with allocation.
fn sample_memory() {
    static SAMPLE: OnceLock<Option<std::sync::mpsc::SyncSender<()>>> = OnceLock::new();
    if let Some(request) = SAMPLE.get_or_init(|| {
        let (request, work) = std::sync::mpsc::sync_channel(1);
        std::thread::Builder::new().name("victory-memory-sample".into()).spawn(move || {
            while work.recv().is_ok() {
                let video = host().and_then(|h| h.video_memory());
                crate::pool::room(video);
                memory_now(video);
            }
        }).ok()?;
        Some(request)
    }) {
        let _ = request.try_send(());
    }
}

/// Once a second at info: the process's committed memory and the card's
/// memory in use (for the scene-change benchmark's table): whether they
/// climb at scene changes, where residency waits pile up.
fn memory_now(video: Option<[u64; 4]>) {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS { cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32, ..Default::default() };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    let [budget, used, _, shared] = video.unwrap_or_default();
    tracing::info!(
        "memory now: committed {} MB, the card's own {} MB in use of a budget of {} MB, the PC's shared with the card {} MB in use",
        c.PagefileUsage >> 20,
        used >> 20,
        budget >> 20,
        shared >> 20
    );
}

/// The number of the newest submission begun, and of the newest of which all
/// before it have finished too.
pub(crate) fn submissions() -> (u64, u64) {
    (STARTED.load(Ordering::Acquire), FINISHED.load(Ordering::Acquire))
}

/// The latest recorded submission relevant to resource retirement.
pub(crate) fn retirement_watermark() -> u64 {
    STARTED.load(Ordering::Acquire)
}

/// The tile calls of a submission's runs (`crate::pandora_pagetiles`) by the place
/// in its lists of each run's first list (`firsts`, as the lists are sent).
fn tile_places(
    tiles: pandora_submitwork::TileBatches,
    firsts: &[usize],
) -> Vec<(usize, Vec<crate::pandora_pagetiles::TileCall>)> {
    tiles.into_iter().filter_map(|(run, calls)| Some((*firsts.get(run)?, calls))).collect()
}

/// Drops `object` once every submission running now has finished: at once
/// if none is.
pub(crate) fn retire<T: 'static>(object: T) {
    let started = retirement_watermark();
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    queue_retirement(started, object);
}

fn queue_retirement<T: 'static>(started: u64, object: T) {
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    retired_shard()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((started, Retired::Any(Box::new(object))));
}

/// [`retire`] for a resource.
pub(crate) fn retire_resource(object: ID3D12Resource) {
    let started = STARTED.load(Ordering::Acquire);
    if bury_lag() == 0 && started <= FINISHED.load(Ordering::Acquire) {
        RETIREMENTS[0].fetch_add(1, Ordering::Relaxed);
        drop(object);
        return;
    }
    RETIREMENTS[1].fetch_add(1, Ordering::Relaxed);
    retired_shard()
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .push_back((started, Retired::Resource(object)));
}

/// How many submissions later than it could (the last one that may use it
/// has finished) an object let go is dropped, and a host list that has run
/// is reset, about two frames: the device losses of the night of 2026-11-25
/// were page faults in memory nothing of ours named any more, at no command
/// in particular. Objects let go while nothing runs wait as well: lists
/// recorded and not yet sent may name them. `VICTORY_BURY_LAG=0`: not.
fn bury_lag() -> u64 {
    static LAG: OnceLock<u64> = OnceLock::new();
    *LAG.get_or_init(|| {
        let default = if crate::residency::limited_host_ram() { 16 } else { 64 };
        std::env::var("VICTORY_BURY_LAG").ok().and_then(|v| v.parse().ok()).unwrap_or(default)
    })
}

/// Drops what waited for submissions up to `finished` ([`bury_lag`]). The
/// numbers come in order within each thread's shard.
fn bury(finished: u64) {
    uav_pool::drain_retired_uavs(finished);
    crate::pandora_texlife::reclaim(finished);
    crate::pandora_pagetiles::reclaim_initial_mappings();
    if let Some(host) = host_made() {
        host.tile_flights.reclaim();
    }
    let finished = finished.saturating_sub(bury_lag());
    let timing = relay_timing().then(Instant::now);
    let mut done: Vec<(u64, Retired)> = Vec::new();
    let mut lock_time = timing.map(|_| Duration::ZERO);
    for shard in &RETIRED {
        let asked = timing.map(|_| Instant::now());
        let mut retired = shard.lock().unwrap_or_else(|e| e.into_inner());
        if let (Some(asked), Some(total)) = (asked, lock_time.as_mut()) {
            *total += asked.elapsed();
        }
        let n = retired.iter().take_while(|(at, _)| *at <= finished).count();
        if n > 0 {
            done.extend(retired.drain(..n));
        }
    }
    if done.is_empty() && timing.is_none() {
        return;
    }
    let count = done.len();
    let drained = timing.map(|_| Instant::now());
    drop(done);
    if let (Some(start), Some(lock_time), Some(drained)) = (timing, lock_time, drained) {
        let total = start.elapsed();
        if total >= Duration::from_millis(5) {
            tracing::info!(
                finished,
                objects = count,
                thread = std::thread::current().name().unwrap_or("unnamed"),
                total_us = total.as_micros() as u64,
                lock_us = lock_time.as_micros() as u64,
                drain_us = drained.duration_since(start).saturating_sub(lock_time).as_micros() as u64,
                release_us = total.saturating_sub(drained.duration_since(start)).as_micros() as u64,
                "slow retirement"
            );
        }
    }
}

/// Objects [`retire`] dropped at once (no submission was running) and
/// kept until a running submission finished, since the start.
static RETIREMENTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// What the layer did to the host's objects lately, newest last (sweeps
/// that let host copies go, pipeline library calls, saves and trims): said
/// once when the host device is removed ([`log_removal_context`]), with
/// what the submitting thread and the pipeline workers were doing at that
/// moment. A device the driver removes "internally" names no command, and
/// the pass that happens to notice first names only the view it was at:
/// the three such losses of runs 72, 73 and 82 each came within 5 ms of a
/// pipeline library call that no line of the log tied to them.
/// `VICTORY_TRAIL=0`: nothing is kept and nothing is said.
static TRAIL: Mutex<std::collections::VecDeque<(u64, u32, String)>> = Mutex::new(std::collections::VecDeque::new());
/// The entries kept.
const TRAIL_MOST: usize = 96;

fn trail_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TRAIL").is_none_or(|v| v != "0"))
}

/// Microseconds since the first call.
pub(crate) fn now_us() -> u64 {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    EPOCH.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

/// The calling thread, as the log's other lines name threads.
pub(crate) fn thread_id() -> u32 {
    // SAFETY: a plain query.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

/// Notes something done to the host's objects ([`TRAIL`]); `what` is only
/// run when the trail is kept.
pub(crate) fn trail(what: impl FnOnce() -> String) {
    if !trail_on() {
        return;
    }
    let entry = (now_us(), thread_id(), what());
    let mut trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    if trail.len() >= TRAIL_MOST {
        trail.pop_front();
    }
    trail.push_back(entry);
}

/// What the submitting thread is doing (0 nothing: between submissions,
/// 1 preparing one, 2 waiting for the card to run it, 3 copying back what
/// it wrote), the lists of that submission, and since when ([`now_us`]).
static SUBMITTING: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

fn submitting(phase: u64, lists: usize) {
    SUBMITTING[1].store(lists as u64, Ordering::Relaxed);
    SUBMITTING[2].store(now_us(), Ordering::Relaxed);
    SUBMITTING[0].store(phase, Ordering::Relaxed);
}

/// What was going on when the host device went: whether a submission was
/// on the card, the pipeline library's state and the calls running in it,
/// and the trail.
pub(crate) fn removal_context() -> String {
    use std::fmt::Write;
    let now = now_us();
    let ms = |at: u64| now.saturating_sub(at) as f64 / 1000.0;
    let phase = match SUBMITTING[0].load(Ordering::Relaxed) {
        0 => "between submissions (nothing of ours was running on the card)",
        1 => "preparing a submission (nothing of ours was running on the card)",
        2 => "waiting for the card to run a submission",
        _ => "copying back what a submission wrote (nothing of ours was running on the card)",
    };
    let mut text = format!(
        "the submitting thread was {phase}, of {} lists, for {:.1} ms; {}; objects let go at once {} and after a running submission {}; submissions started {} finished {}",
        SUBMITTING[1].load(Ordering::Relaxed),
        ms(SUBMITTING[2].load(Ordering::Relaxed)),
        crate::pipeline::library_removal_note(),
        RETIREMENTS[0].load(Ordering::Relaxed),
        RETIREMENTS[1].load(Ordering::Relaxed),
        STARTED.load(Ordering::Relaxed),
        FINISHED.load(Ordering::Relaxed),
    );
    let trail = TRAIL.lock().unwrap_or_else(|e| e.into_inner());
    let _ = write!(text, "; the last {} things done, newest last:", trail.len());
    for (at, thread, what) in trail.iter() {
        let _ = write!(text, "\n  {:.1} ms before, thread {thread}: {what}", ms(*at));
    }
    text
}

/// Says [`removal_context`] in the log, once: called by whoever finds the
/// host device removed.
pub(crate) fn log_removal_context() {
    static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    if !(trail_on() || dred_any()) || SAID.swap(true, Ordering::Relaxed) {
        return;
    }
    tracing::error!("when the host device went: {}", removal_context());
    if dred_any() {
        let data = host().map(|h| h.removal_data(&[])).unwrap_or_default();
        tracing::error!("device-removed data{}", if data.is_empty() { "; none" } else { &data });
    }
}

/// Time spent in submissions since the last frame-rate line, in
/// microseconds: preparing them on the CPU (title memory copies, texture
/// detiling), then waiting for the GPU.
static SUBMISSION_US: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// After submissions: shader-written ranges compared and copied back into
/// title memory (microseconds, bytes that differed), since the last
/// frame-rate line.
static COPY_BACK: [std::sync::atomic::AtomicU64; 2] =
    [std::sync::atomic::AtomicU64::new(0), std::sync::atomic::AtomicU64::new(0)];

/// The card's clock, for the frame line of every run, in microseconds since
/// the last one: how long the card had nothing of ours queued; how much of
/// that while the thread that holds the submission lock was working (the
/// card idle behind us: preparing and copying back are done with the card
/// standing); and how long that thread stood waiting for the card.
///
/// Every send of lists to the queue is followed by a signal on a fence of
/// the clock's own ([`Host::card_sent`]). A thread of the clock waits for
/// the newest signal and notes the moment the card reached it with nothing
/// newer sent; the next send ends that idle stretch.
static CARD_CLOCK_US: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Of the thread that holds the submission lock: the microseconds it has
/// worked so far (preparing, copying back; not its waits for the card), and
/// since when it works now ([`now_us`] plus one; 0: it does not).
static WORKING: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// The thread that holds the submission lock starts (`on`) or stops
/// working; whether it worked until now.
fn working(on: bool) -> bool {
    gaps::change(gaps::Change::Work(on));
    let now = now_us() + 1;
    let since = WORKING[1].swap(if on { now } else { 0 }, Ordering::Relaxed);
    if since != 0 {
        WORKING[0].fetch_add(now.saturating_sub(since), Ordering::Relaxed);
    }
    since != 0
}

/// [`WORKING`] as of now: microseconds worked so far.
fn worked() -> u64 {
    let since = WORKING[1].load(Ordering::Relaxed);
    let now = if since != 0 { (now_us() + 1).saturating_sub(since) } else { 0 };
    WORKING[0].load(Ordering::Relaxed) + now
}

/// The thread that holds the submission lock stood waiting for the card
/// from `since` until now ([`CARD_CLOCK_US`]).
fn stood(since: std::time::Instant) {
    CARD_CLOCK_US[2].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
}

/// What [`CARD_CLOCK_US`] is measured with.
struct CardClock {
    fence: ID3D12Fence,
    /// Signals sent so far; and, while the card has reached the last of
    /// them, since when and what [`worked`] said then.
    state: Mutex<(u64, Option<(std::time::Instant, u64)>)>,
    sent: std::sync::Condvar,
}

// SAFETY: a fence (free-threaded) behind a lock.
unsafe impl Send for CardClock {}
// SAFETY: as above.
unsafe impl Sync for CardClock {}

/// The clock's thread: waits for the newest signal sent and notes when the
/// card got there with nothing newer behind it.
fn card_clock_watch(clock: &'static CardClock) {
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        return;
    };
    let mut seen = 0;
    loop {
        let target = {
            let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
            while state.0 == seen {
                state = clock.sent.wait(state).unwrap_or_else(|e| e.into_inner());
            }
            state.0
        };
        // SAFETY: the clock's fence and this thread's event.
        seen = target;
        if unsafe {
            clock.fence.SetEventOnCompletion(target, event).is_err()
                || WaitForSingleObject(event, INFINITE) != WAIT_OBJECT_0
                || !(target..u64::MAX).contains(&clock.fence.GetCompletedValue())
        } {
            continue;
        }
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.0 == target && state.1.is_none() {
            state.1 = Some((std::time::Instant::now(), worked()));
            gaps::change(gaps::Change::Empty(true));
            crate::timeline::point("queue observed empty", target);
        }
    }
}

/// For the frame-rate line: [`CARD_CLOCK_US`] per frame, `ms` being the
/// frame's time.
fn card_clock_line(frames: f64, ms: f64) {
    gaps::report();
    let [idle, behind, stood] = [0, 1, 2].map(|i| CARD_CLOCK_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
    tracing::info!(
        "the card's clock per frame: nothing of ours queued {idle:.1} ms (the card about {:.0}% busy by this count), \
         {behind:.1} ms of that while the submitting thread was working (the card idle behind us), the rest outside marked submit work; the submitting thread stood waiting for the card {stood:.1} ms",
        if ms > 0.0 { (100.0 * (1.0 - idle / ms)).clamp(0.0, 100.0) } else { 0.0 }
    );
}

/// Of the preparing: title memory copies (microseconds, bytes) and texture
/// refreshes (microseconds, bytes hashed), since the last frame-rate line.
pub(crate) static PREPARING: [std::sync::atomic::AtomicU64; 4] = [
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
    std::sync::atomic::AtomicU64::new(0),
];

/// Host buffers made since the start, as (count, bytes): in the upload heap
/// (staging, list scratch), shared with the processor (host copies of title
/// memory) and the graphics card's own (indirect arguments, twins' copies).
/// For the memory line: against what is alive, they show what was let go.
pub(crate) static MADE: [std::sync::atomic::AtomicU64; 6] = [const { std::sync::atomic::AtomicU64::new(0) }; 6];

/// What of that is alive now, for the memory line (`MADE` counts what was
/// ever made: 42,607 upload buffers, 77.9 GB, in five minutes of run 60,
/// and nothing said how many were alive): host lists; the lists' scratch
/// chunks and their bytes; of those, the chunks no list holds (kept for the
/// next list, [`Spare`]) and their bytes; chunks taken from those kept
/// instead of made, since the start; and the lists' other upload buffers
/// (texture data copied from buffers, scratch too big for a chunk) and
/// their bytes.
pub(crate) static ALIVE: [std::sync::atomic::AtomicU64; 8] = [const { std::sync::atomic::AtomicU64::new(0) }; 8];

/// About host lists, for the memory line: lists made by the host since the
/// start; preludes made (a list's second allocator and list, made when it
/// first needs one, [`lazy_prelude`]); and, in diagnostics builds, the
/// bytes the process's private memory grew by while lists were being made
/// (what a list costs: host objects with the driver's command memory; 631
/// lists were alive in run 65, each with a prelude it may never use).
/// Then the lists alive that were never reset since they were made: the
/// host sides of title lists the title made and has not used (a host list
/// cost 0.68 MB of private memory in run 69: 431 MB for the 632 the title
/// makes at its start).
pub(crate) static LISTS: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// The process's private bytes (diagnostics: around the making of lists).
#[cfg(feature = "diagnostics")]
fn private_bytes() -> u64 {
    use windows_sys::Win32::System::ProcessStatus::{K32GetProcessMemoryInfo, PROCESS_MEMORY_COUNTERS};
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    let mut c = PROCESS_MEMORY_COUNTERS {
        cb: size_of::<PROCESS_MEMORY_COUNTERS>() as u32,
        ..Default::default()
    };
    // SAFETY: our own process and a sized structure.
    unsafe { K32GetProcessMemoryInfo(GetCurrentProcess(), &mut c, c.cb) };
    c.PagefileUsage as u64
}

/// What the runtime does when the host GPU fails for good: report it like a
/// crash and end the run. The console has no such state, and carrying on
/// draws nothing at seconds per frame.
static ON_FAILURE: OnceLock<fn(&str) -> !> = OnceLock::new();

/// Sets what a host GPU failure does (the runtime's crash report).
pub fn on_failure(report: fn(&str) -> !) {
    let _ = ON_FAILURE.set(report);
}

/// Ends the run on a host GPU failure: what failed, the removal reason and
/// the debug layer's first error, if any (`VICTORY_D3D12_DEBUG=1` in a
/// diagnostics build names the command).
pub(crate) fn fail(what: std::fmt::Arguments) -> ! {
    let mut text = what.to_string();
    if let Some(host) = host() {
        // SAFETY: a plain query.
        if let Err(e) = unsafe { host.device.GetDeviceRemovedReason() } {
            text.push_str(&format!("; device removed: {e}"));
            log_removal_context();
        }
        match host.log_messages() {
            Some(first) => text.push_str(&format!("; debug layer: {first}")),
            None if host.messages.is_none() => text.push_str(
                "; a diagnostics build with VICTORY_D3D12_DEBUG=1 names the command",
            ),
            None => {}
        }
    }
    tracing::error!("{text}");
    // Tests have no log: the reason goes to their output.
    #[cfg(test)]
    eprintln!("host GPU failure: {text}");
    match ON_FAILURE.get() {
        Some(report) => report(&text),
        None => std::process::abort(),
    }
}

static HOST: OnceLock<Option<Host>> = OnceLock::new();

/// The host GPU if it is made already.
pub(crate) fn made_host() -> Option<&'static Host> {
    HOST.get()?.as_ref()
}

/// Capture the budgets at the failing reset; an earlier periodic sample may
/// describe a different frame. The original error survives unavailable counters.
fn reset_error(part: &str, error: &windows::core::Error) -> String {
    use std::fmt::Write;

    let mut text = format!("a host command {part} did not reset ({error})");
    if error.code() == windows::Win32::Foundation::E_OUTOFMEMORY {
        if let Some(m) = crate::residency::memory_status() {
            let _ = write!(
                text, "; available RAM {} MiB, available commit {} MiB",
                m.ullAvailPhys >> 20, m.ullAvailPageFile >> 20
            );
        }
        if let Some([local, shared]) = made_host().and_then(Host::video_memory_groups) {
            let _ = write!(
                text, "; DXGI usage/budget: local {}/{} MiB, non-local {}/{} MiB",
                local[1] >> 20, local[0] >> 20, shared[1] >> 20, shared[0] >> 20
            );
        }
    }
    text
}

/// The host GPU, created on first use; `None` without one (a run then
/// behaves as before: nothing executes).
/// The most of the card's memory taken as this process's budget, in bytes, whatever the system
/// gives (`VICTORY_VRAM_BUDGET_MB=<n>`, 2048 at least; not given: the system's budget). The
/// texture queue's line, the card copies of title buffers and what is kept for render targets
/// are all sized from the budget, so a smaller one leaves the rest of the card to other
/// programs, and keeps a card with little memory from being filled to the point where the
/// system moves its memory into the PC's.
fn vram_budget_cap() -> Option<u64> {
    static CAP: OnceLock<Option<u64>> = OnceLock::new();
    *CAP.get_or_init(|| {
        let mb = std::env::var("VICTORY_VRAM_BUDGET_MB").ok()?.trim().parse::<u64>().ok()?;
        let mb = mb.max(2048);
        tracing::info!(mb, "the card's memory: no more than this is taken as the budget (VICTORY_VRAM_BUDGET_MB)");
        Some(mb << 20)
    })
}

/// The host if it has been made (never makes it).
pub(crate) fn host_made() -> Option<&'static Host> {
    HOST.get().and_then(|h| h.as_ref())
}

pub(crate) fn host() -> Option<&'static Host> {
    HOST.get_or_init(|| match create() {
        Ok(host) => Some(host),
        Err(e) => {
            tracing::warn!(error = %format_args!("{e:#}"), "no host D3D12 device; command lists will not run");
            None
        }
    })
    .as_ref()
}

/// What `make` makes, made on a thread of ours (`name`) at the first ask
/// and `None` until then, so the thread asking (a list thread, the
/// submission) never waits in the driver for it: a list thread that made
/// pipelines inline waited in the driver cache behind the pipeline threads,
/// and the title's watchdog killed the run. `VICTORY_MADE_ASIDE=1`; off by
/// default: made by the thread that asks, as before.
pub(crate) fn made_aside<T: Send + Sync>(
    cell: &'static OnceLock<Option<T>>,
    asked: &'static std::sync::Once,
    name: &'static str,
    make: fn() -> Option<T>,
) -> Option<&'static T> {
    static ON: OnceLock<bool> = OnceLock::new();
    // Tests check what is made, at once.
    if cfg!(test) || !*ON.get_or_init(|| std::env::var_os("VICTORY_MADE_ASIDE").is_some_and(|v| v == "1")) {
        return cell.get_or_init(make).as_ref();
    }
    asked.call_once(|| {
        let spawned = std::thread::Builder::new().name(name.into()).spawn(move || {
            let began = std::time::Instant::now();
            cell.get_or_init(make);
            tracing::info!(ms = began.elapsed().as_millis() as u64, name, "made aside");
        });
        if spawned.is_err() {
            let _ = cell.set(None);
        }
    });
    cell.get()?.as_ref()
}

fn create() -> anyhow::Result<Host> {
    // SAFETY: plain D3D12 object creation with valid descriptions.
    unsafe {
        // The debug layer only in builds with diagnostics.
        let debug = cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DEBUG");
        if debug {
            let mut layer: Option<ID3D12Debug> = None;
            match D3D12GetDebugInterface(&mut layer) {
                Ok(()) => layer.iter().for_each(|l| l.EnableDebugLayer()),
                Err(e) => tracing::warn!(error = %e, "no D3D12 debug layer"),
            }
            // GPU-based validation (`VICTORY_D3D12_GBV`): out-of-range
            // descriptor heap indices and the like become messages naming
            // the command instead of page faults. Without state tracking
            // (directly indexed textures are not transitioned).
            if crate::switch::on("VICTORY_D3D12_GBV")
                && let Some(l) = &layer
            {
                if let Ok(d1) = l.cast::<ID3D12Debug1>() {
                    d1.SetEnableGPUBasedValidation(true);
                }
                if let Ok(d2) = l.cast::<ID3D12Debug2>() {
                    d2.SetGPUBasedValidationFlags(
                        D3D12_GPU_BASED_VALIDATION_FLAGS_DISABLE_STATE_TRACKING,
                    );
                }
                tracing::info!("GPU-based validation on");
            }
        }
        // Diagnostics: device-removed data (the command that faulted, the
        // faulting address), read when the device is removed.
        if dred_any() {
            let mut dred: Option<ID3D12DeviceRemovedExtendedDataSettings> = None;
            if D3D12GetDebugInterface(&mut dred).is_ok()
                && let Some(dred) = dred
            {
                if dred_on() || dred_light() {
                    dred.SetAutoBreadcrumbsEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                }
                dred.SetPageFaultEnablement(D3D12_DRED_ENABLEMENT_FORCED_ON);
                tracing::info!(
                    breadcrumbs = dred_on() || dred_light(),
                    markers = dred_on(),
                    "crash tracing on (device-removed data)"
                );
            } else {
                tracing::warn!("crash tracing asked for and not there: no device-removed data settings");
            }
        }
        let mut device: Option<ID3D12Device> = None;
        // Diagnostics: the software adapter, on which a shader's wild access
        // is an access violation in this process (a crash report with the
        // address and instruction) instead of a GPU fault and driver reset.
        if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
            let adapter = warp_adapter().context("selecting the WARP adapter")?;
            D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                .context("D3D12CreateDevice(WARP, FL 12_0, ID3D12Device)")?;
            tracing::info!("host device on the software adapter (WARP)");
        } else {
            // The card the monitor is on, else the one with the most memory (or the one
            // VICTORY_ADAPTER names), not Windows' first adapter, which is
            // often an integrated GPU.
            if let Some((adapter, name, own)) = victory_shader::emit::host::hardware_adapter()
                && D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device)
                    .inspect_err(|e| tracing::warn!(adapter = %name, error = %e, "D3D12CreateDevice(selected adapter, FL 12_0, ID3D12Device) failed"))
                    .is_ok()
            {
                tracing::info!(adapter = %name, own_memory_mb = own >> 20, "host device on the card the monitor is on, else the one with the most memory of its own (VICTORY_ADAPTER names another)");
            }
            if device.is_none() {
                D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device)
                    .context("D3D12CreateDevice(default adapter, FL 12_0, ID3D12Device)")?;
            }
            // Whether a GPU hang ends the run or freezes the PC (#1054).
            crate::tdr::log();
        }
        let device = device
            .ok_or_else(windows::core::Error::empty)
            .context("D3D12CreateDevice returned an empty device")?;
        require_direct_heaps(&device);
        // Before anything is made with it (`VICTORY_RECORD`).
        #[cfg(feature = "diagnostics")]
        crate::replay::record::from_env(&device);
        // Before anything else has a static sampler (`pipeline::samplers`): the
        // first thing made with the device, in the run as in the tools. Made
        // after Streamline had the device (DLSS loaded, in the run only), the
        // run drew a white-painted material black with the pipelines `victory
        // warm` had compiled (launcher run rel4, 2026-11-27).
        crate::pipeline::samplers::prime(&device);
        // `VICTORY_D3D12_BACKGROUND=0`: the runtime's background work (the
        // driver compiling shaders again on the "D3D Background Thread"s,
        // for minutes after pipelines were made or loaded) is switched off.
        // An experiment: while those threads ran, the same shot took
        // 1,000-1,200 ms a frame, and 830-950 ms from the moment they
        // stopped (run 54, 08:32:01 to 08:32:06). Left as it is by default:
        // whether the card is slower with the shaders it then keeps is not
        // known.
        if std::env::var_os("VICTORY_D3D12_BACKGROUND").is_some_and(|v| v == "0")
            && let Ok(device6) = device.cast::<ID3D12Device6>()
        {
            let set = device6.SetBackgroundProcessingMode(
                D3D12_BACKGROUND_PROCESSING_MODE_DISABLE_BACKGROUND_WORK,
                D3D12_MEASUREMENTS_ACTION_KEEP_ALL,
                None,
                None,
            );
            tracing::info!(ok = set.is_ok(), "the host's background shader work is switched off (VICTORY_D3D12_BACKGROUND=0)");
        }
        // `VICTORY_DRIVER_CACHE=0`: the driver's own shader cache (and the
        // runtime's, for a driver without one) is not used by this run, so a
        // run with an empty `VICTORY_LIBRARY_DIR` makes its pipelines really
        // cold. Needs Windows developer mode. Switched off for this process
        // only, never cleared.
        if std::env::var_os("VICTORY_DRIVER_CACHE").is_some_and(|v| v == "0") {
            let off = device.cast::<ID3D12Device9>().and_then(|device9| {
                device9.ShaderCacheControl(
                    D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_DRIVER_MANAGED | D3D12_SHADER_CACHE_KIND_FLAG_IMPLICIT_D3D_CACHE_FOR_DRIVER,
                    D3D12_SHADER_CACHE_CONTROL_FLAG_DISABLE,
                )
            });
            match off {
                Ok(()) => tracing::info!("the driver's shader cache is off for this run (VICTORY_DRIVER_CACHE=0)"),
                Err(e) => tracing::warn!(error = %e, "the driver's shader cache could not be switched off"),
            }
        }
        // the widest wave the GPU runs: 32 (NVIDIA) gets console wave64 compute programs whose
        // cross-lane code stays in 32-lane halves translated for waves of 32
        let mut o1 = D3D12_FEATURE_DATA_D3D12_OPTIONS1::default();
        if device
            .CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS1, (&raw mut o1).cast(), size_of_val(&o1) as u32)
            .is_ok()
        {
            tracing::info!(min = o1.WaveLaneCountMin, max = o1.WaveLaneCountMax, "host wave lanes");
            victory_shader::emit::set_host_max_wave(o1.WaveLaneCountMax);
            // (RDNA has waves of 32 and 64, the vendor's older cards of 64 alone.)
            // `VICTORY_HOST_RDNA=1` takes any card for one, to time `VICTORY_RDNA_FLOAT`'s
            // host-neutral bits (2, the legacy products) elsewhere.
            let amd = crate::indirect::amd(&device);
            let forced = std::env::var_os("VICTORY_HOST_RDNA").is_some_and(|v| v == "1");
            victory_shader::emit::set_host_rdna(forced || amd && o1.WaveLaneCountMin == 32 && o1.WaveLaneCountMax == 64);
        }
        // Every translated shader is SM 6.6: below it each pipeline is refused (E_INVALIDARG),
        // and the title falls over within seconds (Windows 10's own D3D12, 2026-11-27).
        match crate::streamline::device_shader_model(&device) {
            Some(sm) if sm >= crate::streamline::SHADER_MODEL_NEEDED => {
                let runtime = crate::streamline::d3d12_core_path().map(|p| p.display().to_string());
                tracing::info!(model = %format!("{}.{}", sm.0, sm.1), ?runtime, "host shader model");
            }
            sm => tracing::error!(
                model = %sm.map_or("unknown".to_owned(), |sm| format!("{}.{}", sm.0, sm.1)),
                "host shader model below 6.6: no translated shader can run here. On Windows 10, \
                 `pandora play` fetches Microsoft's newer Direct3D 12 runtime (D3D12\\D3D12Core.dll \
                 beside pandora.exe); otherwise update the graphics driver"
            ),
        }
        crate::pipeline::refused::read_caps(&device);
        let messages = debug
            .then(|| device.cast::<ID3D12InfoQueue>().ok())
            .flatten();
        // Streamline is given the device (DLSS, `VICTORY_DLSS`); for frame
        // generation (`VICTORY_FRAMEGEN`) the direct queue is made through
        // its device proxy.
        let queue: ID3D12CommandQueue = match crate::streamline::device_made(&device) {
            Some(queue) => queue,
            None => device
                .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                    ..Default::default()
                })
                .context("CreateCommandQueue(DIRECT)")?,
        };
        let fence: ID3D12Fence = device
            .CreateFence(0, D3D12_FENCE_FLAG_NONE)
            .context("CreateFence")?;
        let event = CreateEventW(None, false, false, None).context("CreateEventW")?;
        let rtvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })
            .context("CreateDescriptorHeap(RTV)")?;
        let rtv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV);
        let dsvs: ID3D12DescriptorHeap = device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV,
                NumDescriptors: RTV_RING,
                ..Default::default()
            })
            .context("CreateDescriptorHeap(DSV)")?;
        let dsv_size = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_DSV);
        let adapter = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            .and_then(|factory| factory.EnumAdapterByLuid::<IDXGIAdapter3>(device.GetAdapterLuid()))
            .ok();
        let rtv_start = rtvs.GetCPUDescriptorHandleForHeapStart().ptr;
        let dsv_start = dsvs.GetCPUDescriptorHandleForHeapStart().ptr;
        tracing::info!("host D3D12 device ready");
        Ok(Host {
            device,
            queue,
            fence,
            tile_flights: Default::default(),
            submitted: Mutex::new(0),
            submit_scratch: Mutex::new(SubmitScratch::default()),
            event,
            rtvs,
            rtv_start,
            rtv_size,
            dsvs,
            dsv_start,
            dsv_size,
            next_dsv: AtomicU32::new(0),
            messages,
            next_rtv: AtomicU32::new(0),
            presenter: Mutex::new(Presentation::default()),
            adapter,
            fallback_view: OnceLock::new(),
            fallback_sampler: OnceLock::new(),
            relay_copying: OnceLock::new(),
        })
    }
}

impl Host {
    /// Stable hardware IDs for the adapter bound to this device.
    pub(crate) fn adapter_identity(&self) -> Option<[u32; 4]> {
        // SAFETY: this is a read-only query on the adapter bound to the host device.
        let desc = unsafe { self.adapter.as_ref()?.GetDesc1().ok()? };
        Some([desc.VendorId, desc.DeviceId, desc.SubSysId, desc.Revision])
    }

    pub(crate) fn software_adapter(&self) -> bool {
        self.adapter.as_ref().is_some_and(|adapter| {
            // SAFETY: a plain query on this device's adapter.
            unsafe { adapter.GetDesc1() }.is_ok_and(|d| d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0)
        })
    }

    /// The driver's version, as the system counts it (0: not known).
    pub(crate) fn driver(&self) -> i64 {
        self.adapter.as_ref().map_or(0, |adapter| crate::adapter::driver_version(adapter))
    }
}

/// DXGI may return hardware for `EnumWarpAdapter` (notably under Proton).
/// Reject it before creating a device in diagnostics' software-only mode.
pub(crate) fn warp_adapter() -> windows::core::Result<IDXGIAdapter> {
    // SAFETY: plain DXGI adapter queries.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter()?;
        let desc = adapter.cast::<IDXGIAdapter1>()?.GetDesc1()?;
        if desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 == 0 {
            tracing::warn!(
                vendor = format_args!("{:#x}", desc.VendorId),
                flags = format_args!("{:#x}", desc.Flags),
                "DXGI did not identify the WARP adapter as software; refusing device"
            );
            return Err(windows::core::Error::from_hresult(
                windows::Win32::Foundation::E_FAIL,
            ));
        }
        Ok(adapter)
    }
}

#[cfg(test)]
mod tests {
    /// A failed call waits a second; a success clears the wait.
    #[test]
    fn swap_chain_failures_retry_once_per_second_and_success_clears_the_wait() {
        use super::{Duration, Instant, SwapChainRetry};

        let start = Instant::now();
        let mut retry = SwapChainRetry::default();
        let mut attempts = 0;
        // Two seconds at 60 Hz, with a failure on every eligible attempt.
        for frame in 0..120 {
            retry.attempt(start + Duration::from_millis(frame * 1000 / 60), || {
                attempts += 1;
                Err::<(), _>("desktop unavailable")
            });
        }
        assert_eq!(attempts, 2);
        let recovered = start + Duration::from_secs(2);
        assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(42)), Some(Ok(42)));
        assert_eq!(retry.attempt(recovered, || Ok::<_, ()>(43)), Some(Ok(43)));
    }

    /// A list of ours is found by its name, with the debug layer's note or not.
    #[cfg(feature = "diagnostics")]
    #[test]
    fn a_list_is_found_by_the_number_in_its_name() {
        assert_eq!(super::list_number("victory host list 7"), Some(7));
        assert_eq!(super::list_number("victory host list 158 (debug layer indirect)"), Some(158));
        assert_eq!(super::list_number("victory host list 7x"), None);
        assert_eq!(super::list_number("victory host list 7 x"), None);
        assert_eq!(super::list_number("another list 7"), None);
        assert_eq!(super::list_number(""), None);
    }

    /// What is there of a range some of whose pages are not: those bytes,
    /// counted, and zeros for the rest, whatever the buffer held.
    #[test]
    fn what_is_there_is_read_and_the_rest_is_zeros() {
        use windows_sys::Win32::System::Memory::*;
        const SIZE: usize = 0x8_0000;
        // SAFETY: a reservation of ours; only committed pages are written.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), SIZE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            // 0-0x1_1000 and 0x3_0000-0x4_0000 are there.
            for (from, len) in [(0, 0x1_1000), (0x3_0000, 0x1_0000)] {
                assert!(!VirtualAlloc(at.add(from).cast(), len, MEM_COMMIT, PAGE_READWRITE).is_null());
                at.add(from).write_bytes(0x5a, len);
            }
            // From an address inside a page, as textures are packed.
            let mut out = vec![0x77u8; SIZE - 0x300];
            assert_eq!(super::read_there(at.add(0x300), &mut out), 0x1_1000 - 0x300 + 0x1_0000);
            for (i, &b) in out.iter().enumerate() {
                let from = i + 0x300;
                let there = from < 0x1_1000 || (0x3_0000..0x4_0000).contains(&from);
                assert_eq!(b, if there { 0x5a } else { 0 }, "byte {from:#x}");
            }
            // All there: one read.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x1000), &mut out), 0x1_0000);
            assert!(out.iter().all(|&b| b == 0x5a));
            // Nothing there.
            let mut out = vec![0x77u8; 0x1_0000];
            assert_eq!(super::read_there(at.add(0x5_0000), &mut out), 0);
            assert!(out.iter().all(|&b| b == 0));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    #[test]
    fn read_there_zeroes_uncovered_runs_and_failed_pages() {
        use windows_sys::Win32::System::Memory::*;
        const PAGE: usize = 0x1000;
        // SAFETY: this test owns the reservation and writes only the committed prefix.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 6 * PAGE, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            assert!(!VirtualAlloc(at.cast(), 4 * PAGE, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(0x5a, 4 * PAGE);
            let start = at as usize;
            let mut out = vec![0x77; 6 * PAGE];
            let runs = [(start + PAGE, PAGE), (start + 3 * PAGE, 2 * PAGE)];
            assert_eq!(super::read_there_in_runs(start, &mut out, runs), 2 * PAGE);
            for (page, bytes) in out.chunks_exact(PAGE).enumerate() {
                assert!(bytes.iter().all(|&b| b == if page == 1 || page == 3 { 0x5a } else { 0 }));
            }
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    /// placeholders to the host: their bytes are read from their pages,
    /// beside memory read as before and memory that is not there (zeros),
    /// and they count as committed.
    #[test]
    fn views_in_the_books_alone_are_read_from_their_pages() {
        use crate::watch::test_books::{IN_BOOKS, books};
        use windows_sys::Win32::System::Memory::*;
        const K: usize = 64 << 10;
        books();
        let (pages, more) = (vec![0x22u8; K], vec![0x33u8; K]);
        // SAFETY: a reservation of ours, of which the first block is
        // committed and written; the second and the fourth are views in the
        // books, the third is not there.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 4 * K, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!at.is_null());
            assert!(!VirtualAlloc(at.cast(), K, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(0x11, K);
            let views = [(at as usize + K, K, pages.as_ptr() as usize), (at as usize + 3 * K, K, more.as_ptr() as usize)];
            IN_BOOKS.lock().unwrap().extend(views);
            let expected = |from: usize| match from / K {
                0 => 0x11,
                1 => 0x22,
                3 => 0x33,
                _ => 0,
            };
            // All there, from inside a page into the view in the books.
            let mut out = vec![0xeeu8; 2 * K - 0x300];
            assert!(super::read_into(at.add(0x300), &mut out));
            assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i + 0x300)));
            // Over the block that is not there: no whole read; the copy has
            // zeros there and the bytes around it, the views' from the pages.
            let mut out = vec![0xeeu8; 4 * K];
            assert!(!super::read_into(at, &mut out));
            let mut out = vec![0xeeu8; 4 * K - 54];
            super::copy_mapped(out.as_mut_ptr(), at.add(27), 4 * K - 54, false);
            for (i, &b) in out.iter().enumerate() {
                assert_eq!(b, expected(i + 27), "byte {:#x}", i + 27);
            }
            let mut out = vec![0xeeu8; 4 * K];
            assert_eq!(super::read_there(at, &mut out), 3 * K);
            assert!(out.iter().enumerate().all(|(i, &b)| b == expected(i)));
            // Committed, as far as the title goes; the hole is not.
            assert!(crate::texture::committed(at, 2 * K));
            assert!(crate::texture::committed(at.add(K + 5), K - 5));
            assert!(!crate::texture::committed(at, 3 * K));
            assert!(crate::texture::committed(at.add(3 * K), K));
            IN_BOOKS.lock().unwrap().retain(|view| !views.contains(view));
            assert_ne!(VirtualFree(at.cast(), 0, MEM_RELEASE), 0);
        }
    }

    /// Zeros for a title destination that went meanwhile are no fault.
    #[test]
    fn zeros_where_nothing_is_are_lost() {
        use windows_sys::Win32::System::Memory::*;
        // SAFETY: a reservation of ours, its first page committed.
        unsafe {
            let at = VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE).is_null());
            at.write_bytes(7, 4096);
            super::zero(at, 4096);
            assert!(std::slice::from_raw_parts(at, 4096).iter().all(|&b| b == 0));
            super::zero(at.add(4096), 4096);
            VirtualFree(at.cast(), 0, MEM_RELEASE);
        }
    }

    #[test]
    fn sparse_copies_preserve_islands_and_observe_remaps() {
        use windows_sys::Win32::System::Memory::*;
        const N: usize = 5 << 16;
        // SAFETY: we reserve a private region, commit selected pages inside it,
        // and only directly access the pages while they are writable.
        unsafe {
            let base = VirtualAlloc(std::ptr::null(), N, MEM_RESERVE, PAGE_NOACCESS).cast::<u8>();
            assert!(!base.is_null());
            let mut expected = vec![0; N];
            for (offset, value) in [(0, 9), (2 << 16, 37), (N - 4096, 85)] {
                let at = base.add(offset);
                assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                at.write_bytes(value, 4096);
                expected[offset..offset + 4096].fill(value);
            }
            for remap in [false, true] {
                if remap {
                    let mut old = 0;
                    assert_ne!(VirtualProtect(base.cast(), 4096, PAGE_NOACCESS, &mut old), 0);
                    expected[..4096].fill(0);
                    let at = base.add(1 << 16);
                    assert_eq!(VirtualAlloc(at.cast(), 4096, MEM_COMMIT, PAGE_READWRITE), at.cast());
                    at.write_bytes(0xc7, 4096);
                    expected[1 << 16..(1 << 16) + 4096].fill(0xc7);
                }
                let mut out = vec![0xee; N];
                super::copy_mapped(out.as_mut_ptr().add(27), base.add(27), N - 54, false);
                assert_eq!(out[27..N - 27], expected[27..N - 27]);
                assert!(out[..27].iter().chain(&out[N - 27..]).all(|&v| v == 0xee));
            }
            assert_ne!(VirtualFree(base.cast(), 0, MEM_RELEASE), 0);
        }
    }

    use super::*;

    #[test]
    fn reset_error_preserves_the_operation_and_hresult() {
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
        use windows::core::Error;
        let oom = reset_error("allocator", &Error::from_hresult(E_OUTOFMEMORY));
        assert!(oom.starts_with("a host command allocator did not reset"));
        assert!(oom.contains("0x8007000E"));
        let invalid = Error::from_hresult(E_INVALIDARG);
        assert_eq!(reset_error("list", &invalid), format!("a host command list did not reset ({invalid})"));
    }

    #[test]
    #[ignore = "requires a D3D12 adapter with DXGI memory budgets"]
    fn reset_error_reports_live_memory_budgets() {
        let device = host().expect("D3D12 adapter");
        // SAFETY: the adapter belongs to the live device.
        let desc = unsafe { device.adapter.as_ref().expect("DXGI adapter").GetDesc1() }.unwrap();
        let n = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        eprintln!("D3D12 adapter: {}", String::from_utf16_lossy(&desc.Description[..n]));
        let error = windows::core::Error::from_hresult(windows::Win32::Foundation::E_OUTOFMEMORY);
        let report = reset_error("list", &error);
        eprintln!("{report}");
        for field in ["available RAM ", "available commit ", "DXGI usage/budget: local ", "non-local "] {
            assert!(report.contains(field), "{report}");
        }
    }

    #[test]
    fn warp_adapter_accepts_only_software() {
        // This probes DXGI without creating a D3D12 device or running a title.
        // SAFETY: plain DXGI adapter queries.
        let raw = unsafe {
            let Ok(factory) = CreateDXGIFactory2::<IDXGIFactory4>(DXGI_CREATE_FACTORY_FLAGS(0))
            else {
                return;
            };
            factory.EnumWarpAdapter::<IDXGIAdapter>()
        };
        let Ok(raw) = raw else { return };
        // SAFETY: EnumWarpAdapter returns a DXGI adapter, which implements
        // IDXGIAdapter1; `raw` owns that interface.
        let desc = unsafe { raw.cast::<IDXGIAdapter1>().unwrap().GetDesc1().unwrap() };
        eprintln!(
            "EnumWarpAdapter: vendor={:#x}, flags={:#x}",
            desc.VendorId, desc.Flags
        );
        assert_eq!(
            warp_adapter().is_ok(),
            desc.Flags & DXGI_ADAPTER_FLAG_SOFTWARE.0 as u32 != 0,
        );
    }

    /// Write-combined callers never get write-back chunks, while write-back
    /// callers prefer write-back chunks and reuse write-combined fallback ones.
    #[test]
    fn spare_pool_separates_streaming_and_reuses_wb_fallbacks() {
        let mut spare: Spare<(u32, bool)> = Spare::new();
        assert!(spare.give((1, false), 4096, 65536).is_none());
        assert!(spare.give((2, true), 4096, 65536).is_none());
        // Write-combined request skips the newer write-back entry.
        assert_eq!(take_spare_wb(&mut spare, 4096, false, |x| x.1), Some((1, false)));
        // Write-combined request never receives the remaining write-back entry.
        assert_eq!(take_spare_wb(&mut spare, 4096, false, |x| x.1), None);
        // Write-back request prefers write-back when both exist.
        assert!(spare.give((3, false), 4096, 65536).is_none());
        assert_eq!(take_spare_wb(&mut spare, 4096, true, |x| x.1), Some((2, true)));
        // After a fallback, write-back still reuses the kept write-combined chunk.
        assert_eq!(take_spare_wb(&mut spare, 4096, true, |x| x.1), Some((3, false)));
    }
}

/// Scratch buffers of batched clamps that lists which have run gave back
/// ([`HostList::reset`]), in the common state, for the next list to batch.
static BATCH_SPARES: Mutex<Vec<ID3D12Resource>> = Mutex::new(Vec::new());
/// How many of them are kept (64 KiB each; the system counts 256 KiB).
const BATCH_SPARES_KEPT: usize = 512;

/// The batches of clamped records in one scratch buffer
/// ([`HostList::batch_place`]).
const BATCHES: u32 = 8;

enum EngineRecording {
    Open(Box<crate::pandora_native_rec::Recorder<crate::pandora_native_rec::ListSink>>),
    Closed(Box<crate::pandora_native_rec::ClosedList<crate::pandora_native_rec::NativeList>>),
}

/// A host command list and its allocator, always used together.
pub(crate) struct HostList {
    /// Its command allocator and when it was made ([`now_ms`]): with
    /// [`allocator_trim`] a reset now and then takes a new one, and the old
    /// one, which keeps the most memory its list ever recorded into it, goes.
    allocator: Mutex<(ID3D12CommandAllocator, u64)>,
    pub(crate) list: ID3D12GraphicsCommandList,
    command_list: Option<ID3D12CommandList>,
    pub(crate) kind: D3D12_COMMAND_LIST_TYPE,
    /// Close publishes the title recorder's writes to submission and retirement.
    recording_closed: std::sync::atomic::AtomicBool,
    /// Explicit engine commands share this list, including its wait cuts and flight.
    engine_recording: recording::Data<Option<EngineRecording>>,
    /// Work for submission time, in recorded order.
    deferred: recording::Data<Deferred>,
    /// Upload memory for data the list's draws make (expanded vertices),
    /// reused after a reset.
    scratch: Mutex<Scratch>,
    /// Shared memory for root constant buffers (`fill_scratch`) that the card
    /// may fill too ([`card_steps`]), reused after a reset.
    shared_scratch: Mutex<Scratch>,
    /// Host texture states the list assumes, by host copy: at its start and
    /// at its end. Lists are recorded on many threads and run in submission
    /// order, so the transitions from a texture's real state are made at
    /// submission, in `prelude`. Holding the copies keeps every texture the
    /// list names alive until it is reset, even if the title releases the
    /// resource first.
    states: Mutex<States>,
    /// What the list does with depth textures that have a colour twin, by
    /// twin ([`TwinUse`]).
    twins: Mutex<std::collections::HashMap<usize, TwinUse>>,
    /// Physical-page ownership tracker for aliased transient RTs (`crate::alias_rt`),
    /// so aliasing barriers are emitted only on cross-resource write handoffs.
    alias_tracker: Mutex<crate::alias_rt::ListAliasTracker>,
    tr_tracker: Mutex<crate::pandora_tr::Tracker>,
    /// Set once `deferred.prelude_uploads` is non-empty so `prelude_uploads`
    /// skips locking `deferred` on lists with none.
    has_prelude_uploads: std::sync::atomic::AtomicBool,
    /// Set once `twins` is non-empty so `twins_written` skips locking on
    /// lists with no depth twins.
    has_twins: std::sync::atomic::AtomicBool,
    /// The list that runs those transitions just before this one: taken
    /// from [`PRELUDES`] when a submission of the list first needs one, given
    /// back when the list is reset (every submission of it has run).
    /// With it, when its allocator was made ([`allocator_trim`]).
    prelude: Arc<Mutex<pandora_submitwork::PreludeState>>,
    /// The pipelines the list binds, for reports of slow submissions.
    pipelines: std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>,
    /// What its indirect executions ran, for the report of a removed device.
    #[cfg(feature = "diagnostics")]
    indirects: indirects::Shared,
    /// The work its indirect executions may still do (`indirect`): a
    /// shader-writable word, zeroed when the list is submitted, and after
    /// it what the clamp notes about mesh records. In memory the CPU maps:
    /// a buffer of its own, or with [`budget_pack`] a slot of a shared one.
    #[cfg(test)]
    budget: OnceLock<Option<Budget>>,
    /// The same words in the card's own memory ([`card_budget`]), which the
    /// clamp uses instead when there is one: zeroed in the list before its
    /// first clamp, its notes copied to `budget` when the list closes.
    #[cfg(test)]
    card_budget: OnceLock<Option<ID3D12Resource>>,
    /// Device-local scratch buffer for clamped indirect arguments (`indirect`),
    /// grown to the largest indirect execution recorded on the list.
    indirect_args: Mutex<Option<(ID3D12Resource, u64)>>,
    /// Scratch buffers of the batched clamps (`crate::indirect::batch`), and
    /// how many batches of this recording have a place in them.
    batch_args: Mutex<(Vec<ID3D12Resource>, u32)>,
    /// Refreshes of host copies that a thread of ours is still finding, and
    /// where among the list's steps they belong ([`aside`]).
    coming: Mutex<Option<std::sync::Arc<aside::Coming>>>,
    /// Another number each time something changes that what a draw reads
    /// depends on ([`HostList::changed_something`]); no two lists have the
    /// same.
    epoch: std::sync::atomic::AtomicU64,
    /// The title calls that may record into the list ([`HostList::title_call`]).
    title_calls: std::sync::atomic::AtomicU64,
    /// The run of indirect executions the list's last one belongs to
    /// ([`crate::indirect::merge`]), and its execution if it is held back.
    #[cfg(test)]
    indirect_run: Mutex<Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>>,
    /// Whether an execution is held back.
    #[cfg(test)]
    holding: std::sync::atomic::AtomicBool,
    /// Whether this recording has any `Step::Placed` copy (`place::HostList::place_constant`).
    has_placed: std::sync::atomic::AtomicBool,
    /// The upscaling (`crate::streamline`) recorded in the list, noted for
    /// the present after its submission; 0 for none.
    upscale: std::sync::atomic::AtomicU64,
    /// The copy of the colour without the interface (`crate::streamline`)
    /// recorded in the list, noted likewise; 0 for none.
    hudless: std::sync::atomic::AtomicU64,
    /// Left open and empty, as made or reset, for the title's next reset
    /// ([`HostList::leave_open`]): that reset finds nothing to undo. The
    /// list's title calls and epoch then, each plus one (0: not left open).
    left_open: [std::sync::atomic::AtomicU64; 2],
    /// A mesh pipeline is bound on the list ([`HostList::leave_mesh`]).
    mesh_bound: std::sync::atomic::AtomicBool,
    /// The times the rest pipeline was bound in place of a mesh pipeline
    /// ([`crate::mesh_rest`]): a draw state that saw another number binds
    /// its pipeline and root signature again.
    rests: std::sync::atomic::AtomicU64,
    /// Changes of what readiness established in the list, not counting a
    /// resource's first use there ([`HostList::moves`]).
    moves: std::sync::atomic::AtomicU64,
    /// Counts the list in [`ALIVE`] while it lives.
    _alive: Counted,
    /// The pair of timestamps its run is timed with since its last reset
    /// (`crate::cardmeter`), or none.
    meter: AtomicU32,
    /// With `crate::cardmeter::pipelines`: the pair of the pipeline bound
    /// last, open until the next one is bound or the list closes.
    pipeline_meter: AtomicU32,
    /// The texts of the markers `note_op` set, in order (for device-removed
    /// data without marker texts), with the host GPU range a copy reads.
    #[cfg(feature = "diagnostics")]
    notes: std::sync::Arc<Mutex<Vec<Note>>>,
    /// With `VICTORY_GPU_TIMING`: a GPU timestamp before each noted command
    /// and at the end, and where they are read back.
    #[cfg(feature = "diagnostics")]
    stamps: OnceLock<Option<(ID3D12QueryHeap, ID3D12Resource)>>,
}

/// A list's prelude: an allocator and a closed list.
type Prelude = (ID3D12CommandAllocator, ID3D12GraphicsCommandList);

/// Preludes no list holds. Each host list kept its own from its first
/// submission that needed one until the list went: 1,140 alive in a
/// 25-minute run (leak3), beside 1,526 lists, each pair of an allocator and
/// a list costing the driver about 2.9 MB of the PC's memory at creation. A
/// prelude is used only while its list's submission runs, so a list takes
/// one then and gives it back at its reset; the lists in the air hold
/// theirs. `VICTORY_PRELUDE_POOL=0`: each list keeps its own, as before.
/// (Each with when its allocator was made, for [`allocator_trim`].)
static PRELUDES: Mutex<Vec<(Prelude, u64)>> = Mutex::new(Vec::new());

impl Drop for HostList {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        crate::record_census::end(&self.list);
        if self.prelude.lock().unwrap_or_else(|e| e.into_inner()).list.is_some() {
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
        let mut uavs = Vec::new();
        #[cfg(test)]
        if let Some(card) = self.card_budget.take().flatten() {
            uavs.push((card, uav_pool::CARD_BUDGET_BYTES));
        }
        if let Some(ind) = self.indirect_args.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
            uavs.push(ind);
        }
        let batches = std::mem::take(&mut self.batch_args.get_mut().unwrap_or_else(|e| e.into_inner()).0);
        uavs.extend(batches.into_iter().map(|b| (b, uav_pool::BATCH_ARGS_BYTES)));
        uav_pool::retire_uavs(uavs);
    }
}

/// The most preludes [`PRELUDES`] keeps.
const PRELUDES_KEPT: usize = 256;

fn prelude_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PRELUDE_POOL").is_none_or(|v| v != "0"))
}

/// Preludes alive (held by a list or kept), for the memory line.
pub(crate) static PRELUDES_ALIVE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether the new host list each of the title's lists gets when it is
/// submitted is left open for the title's next reset ([`HostList::leave_open`];
/// `VICTORY_FRESH_OPEN=0`: closed at once and reset again, as before). What
/// runs on the card is the same: those lists are empty either way.
fn fresh_open() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_FRESH_OPEN").is_none_or(|v| v != "0"))
}

/// Since the last frame line: host lists left open ([`fresh_open`]), the
/// title's resets that found one so and did nothing to it, and those closed
/// after all (submitted again without a reset, or recorded into before it).
static FRESH_OPEN: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// [`FRESH_OPEN`], for the frame-rate line.
fn fresh_open_line(frames: f64) {
    let [open, kept, closed] = [0, 1, 2].map(|i| FRESH_OPEN[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if open + kept + closed > 0.0 {
        tracing::info!(
            "new host lists for the title's lists left open per frame (VICTORY_FRESH_OPEN=0: closed at once): {open:.1}, \
             {kept:.1} resets of the title found them so and had nothing to undo, {closed:.2} closed after all"
        );
    }
}

/// Whether a host list's prelude is made when the list first needs one. A
/// prelude runs the texture transitions and twin copies a list needs before
/// it; lists that name no texture never have one, and every host list was
/// made with one all the same: twice the host objects per list, for the
/// title's 630 lists and for every list made anew.
/// `VICTORY_LAZY_PRELUDE=0`: made with the list, as before.
fn lazy_prelude() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAZY_PRELUDE").is_none_or(|v| v != "0"))
}

// Allocator trim: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patches 13 and 17.

/// Whether host command allocators are taken anew now and then
/// (`VICTORY_ALLOCATOR_TRIM=1`; off by default), and after how many
/// seconds. A D3D12 command allocator never gives back the memory of the
/// most its list ever recorded into it: a list that once took a loading
/// frame's commands keeps that for the run, and upstream 1,600 of them
/// (host lists and their preludes) held about 2.3 GB of private memory
/// beside the card's own. With the switch a list's reset (and a prelude's,
/// before it records again: the only moments its allocator holds nothing
/// that runs) takes a new allocator when the one it has is
/// `VICTORY_ALLOCATOR_TRIM_S` seconds old (30, 5 to 3600), and the old one
/// goes behind the submissions still running ([`retire`]). Idle pooled
/// lists not taken for that long go too (`crate::list`), and every ten
/// seconds the spare scratch chunks nobody took all that while
/// ([`Spare::trim`]). A title list executed again without a reset keeps
/// its allocator: only resets swap.
pub(crate) fn allocator_trim() -> Option<u64> {
    static S: OnceLock<Option<u64>> = OnceLock::new();
    *S.get_or_init(|| {
        std::env::var_os("VICTORY_ALLOCATOR_TRIM").is_some_and(|v| v == "1").then(|| {
            std::env::var("VICTORY_ALLOCATOR_TRIM_S")
                .ok()
                .and_then(|v| v.trim().parse().ok())
                .unwrap_or(30u64)
                .clamp(5, 3600)
        })
    })
}

/// Since the start: host list allocators and prelude allocators taken anew
/// ([`allocator_trim`]).
pub(crate) static ALLOCATOR_TRIMS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// With [`allocator_trim`]: `allocator`, made at `made`, is replaced by a
/// new one if it is old enough, and the old one is retired. Whether it was
/// (the new one needs no reset). To be called only where the allocator's
/// last commands have run. Without the switch: nothing, false.
fn allocator_refresh(allocator: &mut ID3D12CommandAllocator, made: &mut u64, count: &std::sync::atomic::AtomicU64, kind: D3D12_COMMAND_LIST_TYPE) -> bool {
    let Some(secs) = allocator_trim() else {
        return false;
    };
    let now = now_ms();
    if now.saturating_sub(*made) < secs * 1000 {
        return false;
    }
    let Some(host) = host() else {
        return false;
    };
    // SAFETY: plain object creation.
    let fresh: windows::core::Result<ID3D12CommandAllocator> =
        unsafe { host.device.CreateCommandAllocator(kind) };
    match fresh {
        Ok(fresh) => {
            retire(std::mem::replace(allocator, fresh));
            *made = now;
            count.fetch_add(1, Ordering::Relaxed);
            true
        }
        Err(_) => {
            // No new one now: the old one serves on, and is asked again later.
            *made = now;
            false
        }
    }
}

/// Timestamps per list (diagnostics); commands past them are not timed.
#[cfg(feature = "diagnostics")]
const STAMPS: u32 = 4096;

/// A marker's text and the host range its command reads (diagnostics).
#[cfg(feature = "diagnostics")]
type Note = (String, Option<(u64, u64)>);

type States = std::collections::HashMap<
    usize,
    (u32, u32, std::sync::Arc<crate::resource::HostTexture>),
>;

/// What a list does with a depth texture that has a colour twin
/// ([`crate::resource::Twin`]). Lists are recorded on many threads and run
/// in submission order, so a list cannot know which side an earlier list
/// leaves behind: it notes which sides it uses as it finds them, and its
/// prelude copies one side into the other at submission if that side is
/// behind then. From its first use of a side on, the list knows.
struct TwinUse {
    /// The depth texture (the title resource's host copy) and its twin.
    depth: std::sync::Arc<crate::resource::HostTexture>,
    twin: std::sync::Arc<crate::resource::Twin>,
    /// The sides (depth texture, twin) the list uses as it finds them.
    needs: [bool; 2],
    /// Whether each side lacks what the other was written last, where the
    /// list is now; `None`: as the list found it.
    behind: [Option<bool>; 2],
    /// The draw or dispatch being prepared writes the twin.
    writing: bool,
    /// The depth plane's twin holds what the plane lacks although the list
    /// copied the twins since: the plane's pass waits for the list's close.
    late: bool,
}

/// GPU-resolved descriptors: unordered accesses to a depth texture that the
/// title's barrier ended after the list had drawn into the texture itself
/// (`HostList::twin_declared`): its twin was not copied back.
pub(crate) static TWIN_DRAWN: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The pass that draws the twin of a depth plane into the plane: one
/// triangle over each mip of each slice, its pixel shader writing the
/// twin's texel as the depth, with the depth test "always" and no stencil
/// (the stencil plane is copied through a buffer and not touched here).
///
/// A 16-bit twin holds whole steps of 1/65535, and the depth written is
/// the step times the float nearest 1/65535 (0x37800080). That is how
/// The title's tiled lighting computes the depth of the
/// rectangles it then draws with the test "equal", one class of materials
/// a draw (all six of its vertex shaders multiply the class number by that
/// constant), so the pass and the draw give the host the same float, and
/// the host turns the same float into the same 24 bits. The step divided
/// by 65535 is another float for 512 of the 65,536 steps (none under 257),
/// and lands in another 24-bit step for 127 of them (none under 385).
const PLANE_CORNERS: &str = r#"
float4 corner(uint i : SV_VertexID) : SV_Position {
    return float4(float(i & 1) * 4.0 - 1.0, float(i >> 1) * 4.0 - 1.0, 0.0, 1.0);
}
"#;
const PLANE_STEPS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<uint> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return float(twin.Load(int4(int2(p.xy), 0, 0))) * asfloat(0x37800080);
}
"#;
const PLANE_FLOATS: &str = r#"
#define RS "DescriptorTable(SRV(t0), visibility = SHADER_VISIBILITY_PIXEL)"
Texture2DArray<float> twin : register(t0);
[RootSignature(RS)]
float plane(float4 p : SV_Position) : SV_Depth {
    return twin.Load(int4(int2(p.xy), 0, 0));
}
"#;

/// Per kind of twin and depth format, the root signature and pipeline
/// made when first needed (`None` if the host refused).
struct PlanePass {
    made: Mutex<Vec<(bool, i32, Option<PlanePipeline>)>>,
}

/// The pass's root signature and pipeline for one kind of twin and one
/// depth format.
type PlanePipeline = (ID3D12RootSignature, ID3D12PipelineState);

// SAFETY: D3D12 objects are free-threaded.
unsafe impl Send for PlanePass {}
// SAFETY: as above.
unsafe impl Sync for PlanePass {}

/// A shader-visible heap owned by this twin. Each draw may still read its
/// descriptor when another list records a pass, so populate each (slice,
/// mip) exactly once. Lists retain the twin through their last execution.
fn plane_views(
    device: &ID3D12Device,
    plane: &ID3D12Resource,
    desc: &D3D12_RESOURCE_DESC,
    step: u32,
) -> windows::core::Result<ID3D12DescriptorHeap> {
    let mips = u32::from(desc.MipLevels);
    let count = u32::from(desc.DepthOrArraySize) * mips;
    // SAFETY: the live plane supplies the mip and array bounds. Each write
    // goes to its own slot before the heap is published.
    unsafe {
        let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: count,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })?;
        let mut cpu = heap.GetCPUDescriptorHandleForHeapStart();
        for slot in 0..count {
            let view = D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: if desc.Format == DXGI_FORMAT_R16_TYPELESS { DXGI_FORMAT_R16_UINT } else { DXGI_FORMAT_R32_FLOAT },
                ViewDimension: D3D12_SRV_DIMENSION_TEXTURE2DARRAY,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_SRV {
                        MostDetailedMip: slot % mips,
                        MipLevels: 1,
                        FirstArraySlice: slot / mips,
                        ArraySize: 1,
                        ..Default::default()
                    },
                },
            };
            device.CreateShaderResourceView(plane, Some(&view), cpu);
            cpu.ptr += step as usize;
        }
        Ok(heap)
    }
}

/// Compiles function `entry` of `source` for `target`: the system's
/// compiler, then DXC ([`crate::hlsl::compile_for`]; Wine's builtin compiler
/// refuses many of these helpers), as the indirect-argument clamp is.
pub(crate) fn compile(
    source: &str,
    entry: windows::core::PCSTR,
    target: windows::core::PCSTR,
) -> windows::core::Result<Vec<u8>> {
    // SAFETY: both are NUL-terminated literals of our own.
    let (entry, target) = unsafe { (entry.to_string().unwrap_or_default(), target.to_string().unwrap_or_default()) };
    crate::hlsl::compile_for("a shader of ours", source, &entry, &target)
}

/// `VICTORY_COMPOSER_ASIDE=1` (off without it): the composer for two planes
/// in `format` is made on a thread of ours, so the present thread never
/// waits in the driver for it: `None` while it is being made (the first
/// plane is shown alone meanwhile), then what was made, once.
fn composer_aside(format: DXGI_FORMAT) -> Option<Result<crate::compose::Composer, String>> {
    type Slot = Option<(i32, Option<Result<crate::compose::Composer, String>>)>;
    static SLOT: Mutex<Slot> = Mutex::new(None);
    let make = move || {
        let made = host()
            .ok_or_else(|| "no host".to_string())
            .and_then(|host| crate::compose::Composer::new(host, format).map_err(|e| e.to_string()));
        let mut slot = SLOT.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((f, kept)) = slot.as_mut()
            && *f == format.0
            && kept.is_none()
        {
            *kept = Some(made);
        }
    };
    let mut slot = SLOT.lock().unwrap_or_else(|e| e.into_inner());
    match slot.as_mut() {
        Some((f, kept)) if *f == format.0 => {
            let made = kept.take();
            if made.is_some() {
                *slot = None;
            }
            made
        }
        _ => {
            *slot = Some((format.0, None));
            drop(slot);
            let _ = std::thread::Builder::new().name("victory-composer".into()).spawn(make);
            None
        }
    }
}

fn composer_aside_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMPOSER_ASIDE").is_some_and(|v| v == "1"))
}

impl PlanePass {
    /// The root signature and pipeline for a twin of 16-bit steps (`steps`)
    /// or of floats and the depth format `format`.
    fn pipeline(&self, steps: bool, format: DXGI_FORMAT) -> Option<PlanePipeline> {
        let mut made = self.made.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, _, pipeline)) = made.iter().find(|m| (m.0, m.1) == (steps, format.0)) {
            return pipeline.clone();
        }
        let pipeline = match Self::make(steps, format) {
            Ok(pipeline) => Some(pipeline),
            Err(e) => {
                tracing::warn!(
                    error = %e,
                    steps,
                    format = format.0,
                    "no pipeline to draw a depth plane from its twin: such planes stay as they are"
                );
                None
            }
        };
        made.push((steps, format.0, pipeline.clone()));
        pipeline
    }

    fn make(steps: bool, format: DXGI_FORMAT) -> windows::core::Result<PlanePipeline> {
        use windows::core::s;
        let device = &host().ok_or_else(windows::core::Error::empty)?.device;
        let source = if steps { PLANE_STEPS } else { PLANE_FLOATS };
        let ps = compile(source, s!("plane"), s!("ps_5_1"))?;
        // Both stages of one kind: when DXC made the pixel shader (Wine's
        // own compiler leaves out its root signature), it makes this too.
        let vs = if crate::hlsl::is_dxil(&ps) {
            crate::hlsl::dxc_compile_for("the depth planes' corners", PLANE_CORNERS, "corner", "vs_6_0")?
        } else {
            compile(PLANE_CORNERS, s!("corner"), s!("vs_5_1"))?
        };
        let code = |bytes: &[u8]| D3D12_SHADER_BYTECODE {
            pShaderBytecode: bytes.as_ptr().cast(),
            BytecodeLength: bytes.len(),
        };
        // SAFETY: the root signature is inside the pixel shader; the
        // description points at live data and never releases its pointer.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &ps[..])?;
            let desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                VS: code(&vs[..]),
                PS: code(&ps[..]),
                SampleMask: u32::MAX,
                RasterizerState: D3D12_RASTERIZER_DESC {
                    FillMode: D3D12_FILL_MODE_SOLID,
                    CullMode: D3D12_CULL_MODE_NONE,
                    DepthClipEnable: true.into(),
                    ..Default::default()
                },
                // Every texel is written; stencil stays off.
                DepthStencilState: D3D12_DEPTH_STENCIL_DESC {
                    DepthEnable: true.into(),
                    DepthWriteMask: D3D12_DEPTH_WRITE_MASK_ALL,
                    DepthFunc: D3D12_COMPARISON_FUNC_ALWAYS,
                    ..Default::default()
                },
                PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
                DSVFormat: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                ..Default::default()
            };
            let pipeline: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc)?;
            Ok((root, pipeline))
        }
    }
}

/// Draws a readable twin into a writable depth plane.
/// A caller that continues recording must restore the guest's bindings.
fn record_plane_pass(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    plane: &ID3D12Resource,
    views: &Mutex<Option<ID3D12DescriptorHeap>>,
) {
    static PASS: PlanePass = PlanePass { made: Mutex::new(Vec::new()) };
    let Some(host) = host() else { return };
    // SAFETY: live resources.
    let (of, twin) = unsafe { (depth.GetDesc(), plane.GetDesc()) };
    // An R16 typeless twin (53) holds steps, read as R16_UINT (57); an R32
    // typeless one floats, read as R32_FLOAT (41). The depth view names
    // the depth-stencil format of the texture's family (44: 45, 19: 20).
    let steps = twin.Format.0 == 53;
    let format = DXGI_FORMAT(match of.Format.0 {
        44 => 45,
        19 => 20,
        typed => typed,
    });
    let Some((root, pipeline)) = PASS.pipeline(steps, format) else {
        return;
    };
    // SAFETY: a plain query on the device that owns the plane and heap.
    let step = unsafe { host.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) };
    let heap = {
        let mut views = views.lock().unwrap_or_else(|e| e.into_inner());
        match views.as_ref() {
            Some(heap) => heap.clone(),
            None => match plane_views(&host.device, plane, &twin, step) {
                Ok(heap) => views.insert(heap).clone(),
                Err(e) => {
                    tracing::warn!(error = %e, "no descriptor heap for a depth-plane twin");
                    return;
                }
            },
        }
    };
    // SAFETY: the list holds this twin and its immutable heap until reset.
    let base = unsafe {
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        heap.GetGPUDescriptorHandleForHeapStart()
    };
    for slice in 0..u32::from(of.DepthOrArraySize) {
        for mip in 0..u32::from(of.MipLevels) {
            let slot = slice * u32::from(of.MipLevels) + mip;
            let target = D3D12_DEPTH_STENCIL_VIEW_DESC {
                Format: format,
                ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2DARRAY,
                Anonymous: D3D12_DEPTH_STENCIL_VIEW_DESC_0 {
                    Texture2DArray: D3D12_TEX2D_ARRAY_DSV {
                        MipSlice: mip,
                        FirstArraySlice: slice,
                        ArraySize: 1,
                    },
                },
                ..Default::default()
            };
            let target = host.dsv(depth, Some(&target));
            let (width, height) = ((of.Width >> mip).max(1) as u32, (of.Height >> mip).max(1));
            let gpu = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: base.ptr + u64::from(slot) * u64::from(step) };
            // SAFETY: an open list, immutable SRV and live resources.
            unsafe {
                list.SetGraphicsRootSignature(&root);
                list.SetPipelineState(&pipeline);
                list.SetGraphicsRootDescriptorTable(0, gpu);
                list.OMSetRenderTargets(0, None, false, Some(&target));
                list.RSSetViewports(&[D3D12_VIEWPORT {
                    TopLeftX: 0.0,
                    TopLeftY: 0.0,
                    Width: width as f32,
                    Height: height as f32,
                    MinDepth: 0.0,
                    MaxDepth: 1.0,
                }]);
                list.RSSetScissorRects(&[RECT {
                    left: 0,
                    top: 0,
                    right: width as i32,
                    bottom: height as i32,
                }]);
                list.IASetPrimitiveTopology(
                    windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY(4),
                );
                gpu_mark!(list, Ours, "depth plane draw");
                list.DrawInstanced(3, 1, 0, 0);
            }
            crate::resource::PLANES[0].fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Records into `list` the copy of a depth texture into its colour twin
/// (`colour`) or of the twin into the depth texture, both already in their
/// copy states: whole textures of one size in one format family, which the
/// host copies as they are; or, for the twin of a stencil plane, that plane
/// alone, through the twin's buffer.
fn record_twin_copy(
    list: &ID3D12GraphicsCommandList,
    depth: &ID3D12Resource,
    twin: &crate::resource::Twin,
    colour: bool,
) {
    let (from, to) = if colour {
        (depth, &twin.colour.texture)
    } else {
        (&twin.colour.texture, depth)
    };
    crate::resource::TWINS[2 + usize::from(colour)].fetch_add(1, Ordering::Relaxed);
    // shortcut: the depth plane's twin is not given the plane (that is a
    // pass the other way: the plane read by a shader, the twin as its
    // target). The twin then lacks what draws and clears wrote to the
    // plane since shaders last wrote the twin. In the title
    // nothing writes that plane but the twin's pass (its 192 draws against
    // it only test, run 29), so the twin lacks nothing. Counted.
    if colour && twin.plane.is_some() {
        crate::resource::PLANES[1].fetch_add(1, Ordering::Relaxed);
    }
    let Some(through) = &twin.through else {
        // SAFETY: an open list and two live textures.
        gpu_mark!(list, Ours, "depth twin copy");
        unsafe { gpu_command!(list, Copy, CopyResource(to, from)) };
        return;
    };
    // A stencil plane and its twin: each mip and slice of the plane goes
    // into the buffer, laid out as the host lays the plane out for copies,
    // and from the buffer into the other texture, whole subresources both
    // times. In the depth texture the stencil plane's subresources follow
    // the depth plane's; the twin has the one plane.
    let Some(host) = host() else { return };
    // SAFETY: a live texture.
    let of = unsafe { depth.GetDesc() };
    let planes = u32::from(of.MipLevels) * u32::from(of.DepthOrArraySize);
    let mut rows = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); planes as usize];
    // SAFETY: a plain query writing `planes` footprints.
    unsafe {
        host.device.GetCopyableFootprints(
            &of,
            planes,
            planes,
            0,
            Some(rows.as_mut_ptr()),
            None,
            None,
            None,
        );
    }
    let (first_from, first_to) = if colour { (planes, 0) } else { (0, planes) };
    let subresource = |texture: &ID3D12Resource, index: u32| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: a borrowed pointer the location never releases.
        pResource: unsafe { std::mem::transmute_copy(texture) },
        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            SubresourceIndex: index,
        },
    };
    let placed = |row: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| D3D12_TEXTURE_COPY_LOCATION {
        // SAFETY: as above.
        pResource: unsafe { std::mem::transmute_copy(through) },
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
            PlacedFootprint: *row,
        },
    };
    let (common, source, dest) = (
        D3D12_RESOURCE_STATE_COMMON,
        D3D12_RESOURCE_STATE_COPY_SOURCE,
        D3D12_RESOURCE_STATE_COPY_DEST,
    );
    // SAFETY: an open list and live resources; the buffer was made as big
    // as these footprints, and rests in the common state between copies.
    unsafe {
        crate::barstat::rb(list, &[transition(through, common, dest)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_from + i as u32;
            gpu_mark!(list, Ours, "depth twin copy");
            gpu_command!(list, Copy, CopyTextureRegion(&placed(row), 0, 0, 0, &subresource(from, index), None));
        }
        crate::barstat::rb(list, &[transition(through, dest, source)]);
        for (i, row) in rows.iter().enumerate() {
            let index = first_to + i as u32;
            gpu_mark!(list, Ours, "depth twin copy");
            gpu_command!(list, Copy, CopyTextureRegion(&subresource(to, index), 0, 0, 0, &placed(row), None));
        }
        crate::barstat::rb(list, &[transition(through, source, common)]);
    }
}

/// Whether device-removed data is on (`VICTORY_D3D12_DRED`, diagnostics
/// builds).
pub(crate) fn dred_on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_DRED") && !dred_faults() && !dred_light())
}

/// Breadcrumbs and the faulting address, but no markers and no texts
/// (`VICTORY_D3D12_DRED=light`): which list a removed device stopped in, at
/// which of its commands, and the pipelines the list binds; formatting a text
/// for every command is what makes the whole of it slow. Available in release
/// builds too so device-removed crashes report exact GPU VA and command ops.
pub(crate) fn dred_light() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "light")
    })
}

/// Any of the three.
pub(crate) fn dred_any() -> bool {
    dred_on() || dred_light() || dred_faults()
}

/// Whether only the faulting address of a removed device is kept
/// (`VICTORY_D3D12_DRED=faults`): no breadcrumbs, no markers and no texts, so
/// it costs next to nothing and can stay on while the title is played.
pub(crate) fn dred_faults() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        std::env::var_os("VICTORY_D3D12_DRED").is_some_and(|v| v == "faults")
    })
}

/// The lists alive while device-removed data is on, by the number their name
/// ends in, with their marker texts and the pipelines they bind: a report made
/// on another thread than the one that submits has no lists of its own.
#[cfg(feature = "diagnostics")]
#[allow(clippy::type_complexity)]
static LIST_NOTES: Mutex<
    std::collections::BTreeMap<
        u32,
        (
            std::sync::Weak<Mutex<Vec<Note>>>,
            std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>,
            std::sync::Weak<Mutex<indirects::Indirects>>,
        ),
    >,
> = Mutex::new(std::collections::BTreeMap::new());

#[cfg(not(feature = "diagnostics"))]
static LIST_PIPELINES: Mutex<
    std::collections::BTreeMap<u32, std::sync::Weak<Mutex<std::collections::BTreeSet<String>>>>,
> = Mutex::new(std::collections::BTreeMap::new());

/// The number in the name of a list of ours ("victory host list 7", which the
/// debug layer ends with a note of its own in brackets).
fn list_number(name: &str) -> Option<u32> {
    let rest = name.strip_prefix("victory host list ")?;
    let digits = rest.split(' ').next()?;
    (rest.len() == digits.len() || rest[digits.len()..].starts_with(" (")).then(|| digits.parse().ok()).flatten()
}

/// Indirect mesh dispatches since the last frame line: the largest group
/// count a record asked for, and the groups asked in all (from the lists'
/// budget buffers, a run late).
#[cfg(test)]
static MESH_GROUPS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Indirect records that ran empty for want of their list's budget, and the
/// largest cost of one (told from 2^22 on), likewise.
#[cfg(test)]
static BUDGET_NOTES: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether a list's indirect-work budget lives in the card's own memory
/// (`VICTORY_INDIRECT_CARD_BUDGET=0` keeps it in memory the CPU maps, as
/// before). The clamp charges it with atomics, at least two in a row for
/// every clamp; in mapped memory on a card of its own each of them
/// crosses the bus.
#[cfg(test)]
fn card_budget() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_INDIRECT_CARD_BUDGET").is_none_or(|v| v != "0"))
}

// Indirect budgets packed: memory stack by skornuta (skornuta/victory-memory-stack 57fb136,
// GPL-3.0), patch 23.

/// Whether host lists' indirect-work budgets in memory the CPU maps share
/// buffers (`VICTORY_BUDGET_PACK=1`; off by default). Those words are 256
/// bytes, and each list made a shared buffer of its own for them: a
/// committed buffer takes 64 KiB, and 602 of them held 37 MB in the first
/// area upstream. With the switch a list's mapped budget is a 256-byte slot
/// of a 64 KiB buffer of [`BUDGET_SLABS`], zeroed when taken, given back
/// behind the submissions running when its list goes ([`retire`]).
///
/// Only the mapped words are packed. Shaders reach them through their
/// address (a root view: no barrier names the buffer), and with the card's
/// copy ([`card_budget`], on by default) the list only copies its notes
/// into them at its end, with the buffer promoted from common as every
/// buffer is, never moved between states by a barrier of ours. The card's
/// copy is moved between states by the list's own barriers, so it stays a
/// buffer of its own: other lists sharing it would see those barriers.
#[cfg(test)]
fn budget_pack() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BUDGET_PACK").is_some_and(|v| v == "1"))
}

/// The bytes of one budget, and of one buffer of [`BUDGET_SLABS`].
#[cfg(test)]
const BUDGET_SLOT: u64 = 256;
#[cfg(test)]
const BUDGET_SLAB: u64 = 64 << 10;

/// The packed budgets' buffers (buffer, mapping), and the free slots
/// (buffer by its place, offset), taken from the end.
#[allow(clippy::type_complexity)]
#[cfg(test)]
static BUDGET_SLABS: Mutex<(Vec<(ID3D12Resource, usize)>, Vec<(usize, u64)>)> = Mutex::new((Vec::new(), Vec::new()));

/// A host list's indirect-work budget in memory the CPU maps: a buffer of
/// its own (as without [`budget_pack`]), or a slot of a shared one.
#[cfg(test)]
enum Budget {
    Own(ID3D12Resource, usize),
    Packed(BudgetSlot),
}

/// A slot of [`BUDGET_SLABS`]: its buffer (held, for the copy of the
/// card's notes into it), where in it, and the slot's mapped address. Given
/// back when dropped, behind the submissions running then.
#[cfg(test)]
struct BudgetSlot {
    buffer: ID3D12Resource,
    slab: usize,
    offset: u64,
    data: usize,
}

/// Gives a slot back when dropped ([`retire`] drops it once the
/// submissions running at its list's end have finished).
#[cfg(test)]
struct BudgetFree(usize, u64);

#[cfg(test)]
impl Drop for BudgetFree {
    fn drop(&mut self) {
        BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner()).1.push((self.0, self.1));
    }
}

#[cfg(test)]
impl Drop for BudgetSlot {
    fn drop(&mut self) {
        retire(BudgetFree(self.slab, self.offset));
    }
}

#[cfg(test)]
impl Budget {
    fn new() -> Option<Budget> {
        if !budget_pack() {
            let (b, d) = host()?.shared_buffer(BUDGET_SLOT)?;
            return Some(Budget::Own(b, d as usize));
        }
        let mut slabs = BUDGET_SLABS.lock().unwrap_or_else(|e| e.into_inner());
        if slabs.1.is_empty() {
            let (buffer, data) = host()?.shared_buffer(BUDGET_SLAB)?;
            name(&buffer, || "indirect budgets".into());
            let at = slabs.0.len();
            slabs.0.push((buffer, data as usize));
            // Taken from the end: the buffer's first slot first.
            slabs.1.extend((0..BUDGET_SLAB / BUDGET_SLOT).rev().map(|k| (at, k * BUDGET_SLOT)));
        }
        let (slab, offset) = slabs.1.pop()?;
        let (buffer, data) = &slabs.0[slab];
        let (buffer, data) = (buffer.clone(), data + offset as usize);
        drop(slabs);
        // A slot given back holds its last list's words: zeroed, as a new
        // buffer is.
        // SAFETY: the slot's 256 mapped bytes, ours alone now (its last
        // list's submissions have run).
        unsafe { std::ptr::write_bytes(data as *mut u8, 0, BUDGET_SLOT as usize) };
        Some(Budget::Packed(BudgetSlot { buffer, slab, offset, data }))
    }

    /// The mapped address of the budget's first word.
    fn data(&self) -> usize {
        match self {
            Budget::Own(_, data) => *data,
            Budget::Packed(slot) => slot.data,
        }
    }

    /// The buffer that holds the budget, and where in it.
    fn place(&self) -> (&ID3D12Resource, u64) {
        match self {
            Budget::Own(buffer, _) => (buffer, 0),
            Budget::Packed(slot) => (&slot.buffer, slot.offset),
        }
    }
}

/// What a list leaves out when it closes (`VICTORY_CLOSE_LEAN`): `notes` 1,
/// the copy of the clamp's notes out of the card's budget and the barriers
/// around it (the notes only feed the log: largest mesh group count,
/// records refused); any other value but `0`, 2, also the moves of the
/// list's indirect scratch buffers back to common. Each of these buffers
/// is the list's own and decays to common when the submission finishes,
/// as every buffer does, so the next recording finds it there anyway.
fn close_lean() -> u8 {
    static LEAN: OnceLock<u8> = OnceLock::new();
    *LEAN.get_or_init(|| match std::env::var("VICTORY_CLOSE_LEAN").as_deref() {
        Err(_) | Ok("0") => 0,
        Ok("notes") => 1,
        Ok(_) => 2,
    })
}

/// Whether each list of a submission runs and is timed on its own, slow
/// ones logged with their commands and every command's time summed by
/// pipeline (`VICTORY_GPU_TIMING`, diagnostics builds).
#[cfg(feature = "diagnostics")]
fn timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMING"))
}

/// Whether every noted command is timed on the card with the submissions
/// left as they are, summed by pipeline for the five-second report
/// (`VICTORY_GPU_TIMES`, diagnostics builds). `VICTORY_GPU_TIMING` reads
/// about ten times the real frame, as the card stands between its lists.
#[cfg(feature = "diagnostics")]
fn gpu_times() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_GPU_TIMES"))
}

/// Names a host object for the device-removed report, which names the
/// allocations a page fault hit (only with device-removed data on), or for
/// the frame recorder (`VICTORY_RECORD`).
pub(crate) fn name(object: &impl Interface, text: impl FnOnce() -> String) {
    #[cfg(feature = "diagnostics")]
    if crate::book::on()
        && let Ok(resource) = object.cast::<ID3D12Resource>()
    {
        let text = text();
        crate::book::made(&resource, || text.clone());
        return name_it(object, || text);
    }
    name_it(object, text);
}

fn name_it(object: &impl Interface, text: impl FnOnce() -> String) {
    let names = dred_any() || (cfg!(feature = "diagnostics") && crate::asked_for!("VICTORY_D3D12_NAMES"));
    #[cfg(feature = "diagnostics")]
    if crate::replay::record::on() {
        let text = text();
        crate::replay::record::name(object, &text);
        if names
            && let Ok(object) = object.cast::<ID3D12Object>()
        {
            // SAFETY: a plain call on a live object.
            let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text)) };
        }
        return;
    }
    if names
        && let Ok(object) = object.cast::<ID3D12Object>()
    {
        // SAFETY: a plain call on a live object.
        let _ = unsafe { object.SetName(&windows::core::HSTRING::from(text())) };
    }
}

/// One in [`ALIVE`]`[0]` while it lives (a host list), and one in
/// [`LISTS`]`[3]` until it is first reset.
struct Counted {
    /// Not reset since it was made.
    fresh: std::sync::atomic::AtomicBool,
}

impl Counted {
    fn new() -> Counted {
        ALIVE[0].fetch_add(1, Ordering::Relaxed);
        LISTS[3].fetch_add(1, Ordering::Relaxed);
        Counted {
            fresh: std::sync::atomic::AtomicBool::new(true),
        }
    }

    /// The list is reset: it is in use.
    fn used(&self) {
        if self.fresh.swap(false, Ordering::Relaxed) {
            LISTS[3].fetch_sub(1, Ordering::Relaxed);
        }
    }
}

impl Drop for Counted {
    fn drop(&mut self) {
        ALIVE[0].fetch_sub(1, Ordering::Relaxed);
        self.used();
    }
}

/// A chunk of scratch/upload memory for lists: the buffer, its mapping, its
/// cached GPU virtual address, and whether it uses CPU write-back (`L0`) memory.
struct Chunk {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    wb: bool,
}

/// An upload page whose ranges are reserved when a table is published and
/// filled in the consuming list's submission order.
pub(crate) struct PublishedUpload {
    buffer: ID3D12Resource,
    data: usize,
    gpu: u64,
    size: u64,
}

impl PublishedUpload {
    pub(crate) fn allocate(bytes: u64) -> Option<(std::sync::Arc<Self>, u64)> {
        thread_local! {
            static CURRENT: std::cell::RefCell<Option<(std::sync::Arc<PublishedUpload>, u64)>> =
                const { std::cell::RefCell::new(None) };
        }
        CURRENT.with_borrow_mut(|current| {
            if let Some((page, used)) = current
                && *used + bytes <= page.size
            {
                let offset = *used;
                *used += bytes;
                return Some((page.clone(), offset));
            }
            let size = bytes.max(1 << 20);
            let (buffer, data) = host()?.upload_buffer(size)?;
            // SAFETY: a live upload resource with persistent CPU mapping.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let page = std::sync::Arc::new(Self { buffer, data: data as usize, gpu, size });
            name(&page.buffer, || "published descriptor constants".into());
            *current = Some((page.clone(), bytes));
            Some((page, 0))
        })
    }

    pub(crate) fn buffer(&self) -> &ID3D12Resource {
        &self.buffer
    }

    pub(crate) fn gpu(&self, offset: u64) -> u64 {
        self.gpu + offset
    }

    pub(crate) fn cpu(&self, offset: u64) -> usize {
        self.data + offset as usize
    }
}

// SAFETY: a D3D12 resource (free-threaded) and its persistent mapping,
// written only by the list that holds the chunk.
unsafe impl Send for Chunk {}

/// Scratch chunks handed out front to back: the chunks (each with its
/// bytes), the one in use, the bytes used in it, and whether the chunks lie
/// in [`Host::shared_buffer`] memory instead of upload memory.
#[derive(Default)]
struct Scratch {
    chunks: Vec<(Chunk, u64)>,
    current: usize,
    used: u64,
    shared: bool,
}

impl Scratch {
    fn shared() -> Self {
        Scratch {
            chunks: Vec::new(),
            current: 0,
            used: 0,
            shared: true,
        }
    }
}

// SAFETY: the chunk pointers are persistent mappings of D3D12 buffers.
unsafe impl Send for Scratch {}

impl Drop for Scratch {
    fn drop(&mut self) {
        give_chunks_to(std::mem::take(&mut self.chunks), self.shared);
    }
}

const SCRATCH_CHUNK: u64 = 4 << 20;
/// A list's first chunk when the chunks are shared ([`scratch_pool`]): most
/// lists put a few constants or a rectangle's corners there, and every
/// list that did took 4 MiB of the PC's memory for it.
const SCRATCH_FIRST: u64 = 256 << 10;
/// The most bytes of chunks kept while no list holds them.
const SPARE_MOST: u64 = 128 << 20;
/// The few bytes of chunks kept even when the PC's memory is short
/// ([`spare_trim_to`]).
const SPARE_FLOOR: u64 = 16 << 20;
/// The same with [`keep_freed`].
const SPARE_KEPT: u64 = 1 << 30;

/// Whether lists share their scratch chunks: a list takes a chunk when it
/// first needs one, a small one first, and gives all of them back when it
/// is reset or dropped, for the next list. Before, a list kept every chunk
/// it ever took (4 MiB each) for as long as it lived, used or not, and the
/// host lists of held submissions, which live for one submission, each
/// made theirs anew: some 57 upload buffers of 4 MiB made, zeroed and
/// freed per frame of gameplay (run 60).
/// `VICTORY_SCRATCH_POOL=0`: chunks of 4 MiB kept by their list, as before.
fn scratch_pool() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_POOL").is_none_or(|v| v != "0"))
}

/// Whether a list gives its scratch chunks back when its submission lands
/// ([`HostList::release_scratch`]; on by default, `VICTORY_SCRATCH_AT_LANDING=0`: at its reset).
fn scratch_at_landing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_AT_LANDING").is_none_or(|v| v != "0"))
}

/// Things of some sizes that nothing holds now, kept for whoever next asks
/// for one of the same size.
struct Spare<T> {
    kept: Vec<(T, u64)>,
    bytes: u64,
    /// The fewest bytes kept since the last [`Spare::trim`]: kept all that
    /// while and never asked for (memory stack by skornuta,
    /// skornuta/victory-memory-stack 57fb136, GPL-3.0).
    low: u64,
}

impl<T> Spare<T> {
    const fn new() -> Self {
        Spare { kept: Vec::new(), bytes: 0, low: 0 }
    }

    /// A kept thing of `size` bytes, the one given last.
    fn take(&mut self, size: u64) -> Option<T> {
        self.take_if(size, |_| true)
    }

    /// A kept thing of `size` bytes matching `pred`, the one given last.
    fn take_if(&mut self, size: u64, pred: impl Fn(&T) -> bool) -> Option<T> {
        let at = self.kept.iter().rposition(|(t, s)| *s == size && pred(t))?;
        self.bytes -= size;
        self.low = self.low.min(self.bytes);
        Some(self.kept.remove(at).0)
    }

    /// With [`allocator_trim`]: takes out the oldest things kept, up to the
    /// fewest bytes kept since the last trim (none of those was asked for in
    /// all that time), to be freed. The first trim knows no window yet and
    /// takes nothing.
    fn trim(&mut self) -> Vec<(T, u64)> {
        self.trim_above(0)
    }

    /// As [`Spare::trim`], keeping at least `floor` bytes warm.
    fn trim_above(&mut self, floor: u64) -> Vec<(T, u64)> {
        let mut out = Vec::new();
        let mut left = self.low.saturating_sub(floor);
        while let Some(at) = self.kept.iter().position(|(_, s)| *s <= left) {
            let (thing, size) = self.kept.remove(at);
            left -= size;
            self.bytes -= size;
            out.push((thing, size));
        }
        self.low = self.bytes;
        out
    }

    /// Release the oldest prefix down to the pressure limit. Preserve the
    /// most recently returned chunks and their order for exact-size reuse.
    fn trim_to(&mut self, most: u64) -> Vec<(T, u64)> {
        if self.bytes <= most { return Vec::new(); }
        if most == 0 {
            self.bytes = 0;
            self.low = 0;
            return std::mem::take(&mut self.kept);
        }
        let mut count = 0;
        for (_, size) in &self.kept {
            self.bytes -= size;
            count += 1;
            if self.bytes <= most { break; }
        }
        self.low = self.low.min(self.bytes);
        self.kept.drain(..count).collect()
    }

    /// Keeps `thing` (`size` bytes) unless that takes the kept bytes past
    /// `most`: then it comes back.
    fn give(&mut self, thing: T, size: u64, most: u64) -> Option<T> {
        if self.bytes + size > most {
            return Some(thing);
        }
        self.bytes += size;
        self.kept.push((thing, size));
        None
    }
}

/// Whether [`HostList::fill_scratch`] uses shared memory so [`card_steps`]
/// can fill root constant buffers on the card (`VICTORY_SCRATCH_SHARED=0`:
/// upload memory, as before).
fn scratch_shared() -> bool {
    crate::toggled!("VICTORY_SCRATCH_SHARED")
}

/// Scratch chunks no list holds: upload memory, then shared memory.
static SPARE: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());
static SPARE_SHARED: Mutex<Spare<Chunk>> = Mutex::new(Spare::new());

/// Whether pooled [`HostList`] scratch chunks (`<= SCRATCH_CHUNK`) use CPU
/// write-back (`L0`) memory: on by default on discrete NVIDIA adapters, or set
/// via `VICTORY_SCRATCH_WB=1`/`0`.
fn scratch_wb(host: &Host) -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| match std::env::var_os("VICTORY_SCRATCH_WB") {
        Some(v) if v == "0" => false,
        Some(_) => true,
        None => host.discrete_nvidia(),
    })
}

/// Picks a kept chunk of `size` bytes from `spare`: write-combined callers
/// (`wb == false`) only take write-combined chunks; write-back callers prefer
/// write-back chunks and reuse write-combined fallback chunks when none exist.
#[cfg(test)]
fn take_spare_wb<T>(spare: &mut Spare<T>, size: u64, wb: bool, is_wb: impl Fn(&T) -> bool) -> Option<T> {
    spare
        .take_if(size, |t| is_wb(t) == wb)
        .or_else(|| wb.then(|| spare.take(size)).flatten())
}

/// A scratch chunk of `size` bytes or more: one kept ([`SPARE`]) or a new
/// one; and its size. `wb` requests CPU write-back (`L0`) memory for hot
/// pooled scratch chunks; streaming callers (`plane_upload`) pass `false` so
/// they stay write-combined and never swap with write-back scratch chunks.
///
/// A small first chunk ([`SCRATCH_FIRST`]) asked for while none of them is
/// kept is a kept 4 MiB one of the same memory. Without that, on an RTX 5080
/// (Jason's balcony, Series S) the spares sat at their bound the whole time,
/// all of them 4 MiB ones, while some 35 small first chunks a frame were made
/// new and as many came back past the bound and were freed (about 1 ms each,
/// a committed upload buffer).
fn take_chunk(host: &Host, size: u64, wb: bool) -> Option<(Chunk, u64)> {
    take_chunk_kind(host, size, wb, false)
}

/// [`take_chunk`], from the shared-memory pool ([`SPARE_SHARED`]) with `shared`.
fn take_chunk_kind(host: &Host, size: u64, wb: bool, shared: bool) -> Option<(Chunk, u64)> {
    let pool = if shared { &SPARE_SHARED } else { &SPARE };
    if scratch_pool() {
        let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
        // A write-back chunk asked for and none kept: a write-combined one
        // serves (`take_spare_wb`).
        let any = scratch_any_size();
        if let Some((chunk, size)) = take_kept(&mut spare, size, any, |c| shared || c.wb == wb)
            .or_else(|| (wb && !shared).then(|| take_kept(&mut spare, size, any, |_| true)).flatten())
        {
            ALIVE[3].fetch_sub(1, Ordering::Relaxed);
            ALIVE[4].fetch_sub(size, Ordering::Relaxed);
            ALIVE[5].fetch_add(1, Ordering::Relaxed);
            return Some((chunk, size));
        }
    }
    let (buffer, data, actual_wb) = if shared {
        let (b, d) = host.shared_buffer(size)?;
        (b, d, false)
    } else {
        host.upload_buffer_maybe_wb(size, wb)?
    };
    name(&buffer, || if shared { "list shared scratch" } else { "list scratch" }.into());
    // SAFETY: a live buffer.
    let gpu = unsafe { buffer.GetGPUVirtualAddress() };
    ALIVE[1].fetch_add(1, Ordering::Relaxed);
    ALIVE[2].fetch_add(size, Ordering::Relaxed);
    let chunk = Chunk {
        buffer,
        data: data as usize,
        gpu,
        wb: actual_wb,
    };
    Some((chunk, size))
}

/// A kept chunk matching `fits` for a list that asks for `size` bytes, and
/// its size: one of that size, else, for a small first chunk with `any`, a
/// kept 4 MiB one.
fn take_kept<T>(spare: &mut Spare<T>, size: u64, any: bool, fits: impl Fn(&T) -> bool) -> Option<(T, u64)> {
    spare.take_if(size, &fits).map(|c| (c, size)).or_else(|| {
        (any && size == SCRATCH_FIRST)
            .then(|| spare.take_if(SCRATCH_CHUNK, &fits).map(|c| (c, SCRATCH_CHUNK)))
            .flatten()
    })
}

/// Whether a list's small first chunk may be a kept 4 MiB one
/// (`VICTORY_SCRATCH_ANY_SIZE`, on; `=0`: only one of its own size).
fn scratch_any_size() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SCRATCH_ANY_SIZE").is_none_or(|v| v != "0"))
}

/// A native backing that bypasses the legacy upload or landing machinery
/// actually made it onto the card.
fn native_backing_active() -> bool {
    crate::pandora_unified::active() || crate::pandora_tr::heap_active() || crate::pandora_pagetiles::pool_bytes() != 0
}

fn scratch_spare_limit() -> u64 {
    // Keep 128 MiB warm once native mappings replace upload snapshots.
    if !native_backing_active() && keep_freed() && !crate::residency::limited_host_ram() {
        SPARE_KEPT
    } else {
        SPARE_MOST
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) static NATIVE_SCRATCH_RELEASED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// A list is done with `chunks` (it was reset after its submissions ran,
/// or dropped): kept for the next list, or freed past [`SPARE_MOST`] and
/// without the pool.
fn give_chunks(chunks: Vec<(Chunk, u64)>) {
    give_chunks_to(chunks, false);
}

fn give_chunks_to(chunks: Vec<(Chunk, u64)>, shared: bool) {
    if chunks.is_empty() {
        return;
    }
    let mut freed = Vec::new();
    {
        let pool = if shared { &SPARE_SHARED } else { &SPARE };
        let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
        for (chunk, size) in chunks {
            let back = if scratch_pool() {
                let limit = scratch_spare_limit();
                let other = ALIVE[4].load(Ordering::Relaxed).saturating_sub(spare.bytes);
                spare.give(chunk, size, limit.saturating_sub(other))
            } else {
                Some(chunk)
            };
            match back {
                None => {
                    ALIVE[3].fetch_add(1, Ordering::Relaxed);
                    ALIVE[4].fetch_add(size, Ordering::Relaxed);
                }
                Some(chunk) => {
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    #[cfg(feature = "diagnostics")]
                    if scratch_pool() && native_backing_active() {
                        NATIVE_SCRATCH_RELEASED.fetch_add(size, Ordering::Relaxed);
                    }
                    freed.push(chunk);
                }
            }
        }
    }
    // With `VICTORY_ALLOCATOR_TRIM=1`, every ten seconds: the chunks kept all
    // that while and never taken go too (memory stack by skornuta,
    // skornuta/victory-memory-stack 57fb136, GPL-3.0). No list holds them.
    if allocator_trim().is_some() {
        static LAST: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let now = now_ms();
        let last = LAST.load(Ordering::Relaxed);
        if now >= last + 10_000 && LAST.compare_exchange(last, now, Ordering::Relaxed, Ordering::Relaxed).is_ok() {
            for pool in [&SPARE, &SPARE_SHARED] {
                let trimmed = pool.lock().unwrap_or_else(|e| e.into_inner()).trim();
                for (chunk, size) in trimmed {
                    ALIVE[3].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[4].fetch_sub(size, Ordering::Relaxed);
                    ALIVE[1].fetch_sub(1, Ordering::Relaxed);
                    ALIVE[2].fetch_sub(size, Ordering::Relaxed);
                    SPARE_TRIMMED.fetch_add(size, Ordering::Relaxed);
                    freed.push(chunk);
                }
            }
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// [`give_chunks`] for a list whose submission has landed but which is reset only after the
/// bury lag ([`HostList::release_scratch`]): the chunks the spare pool takes go there, and
/// the others are handed back, to be freed at that reset as before (nothing is freed earlier
/// than it was).
fn spare_what_fits(chunks: Vec<(Chunk, u64)>) -> Vec<(Chunk, u64)> {
    let mut kept = Vec::new();
    let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
    let mut limit = scratch_spare_limit();
    if native_backing_active() {
        let other = ALIVE[4].load(Ordering::Relaxed).saturating_sub(spare.bytes);
        limit = limit.saturating_sub(other);
    }
    for (chunk, size) in chunks {
        match spare.give(chunk, size, limit) {
            None => {
                ALIVE[3].fetch_add(1, Ordering::Relaxed);
                ALIVE[4].fetch_add(size, Ordering::Relaxed);
            }
            Some(chunk) => kept.push((chunk, size)),
        }
    }
    kept
}

/// Bytes of spare scratch chunks freed by the trim ([`allocator_trim`])
/// since the start.
pub(crate) static SPARE_TRIMMED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Copy sources of [`HostList::upload`] no list holds: upload buffers,
/// then shared buffers, by size class.
static UPLOAD_SPARE: [Mutex<Spare<Chunk>>; 2] = [const { Mutex::new(Spare::new()) }; 2];

/// The most bytes [`UPLOAD_SPARE`] keeps of each kind
/// (`VICTORY_UPLOAD_POOL_MB`, 1024, 128 on a small host; 0: no pool, a
/// buffer per copy as before). Every copy a list recorded made a buffer of
/// its own and waited for it to be resident: 19,324 shared buffers and 9.3 s
/// of waits in a 5-minute session (RTX 4090). Two kinds of it sit in L0:
/// with under 24 GiB of RAM they add up past the 8 GiB Windows gives the
/// card (issue #1520).
fn upload_pool_most() -> u64 {
    static MB: OnceLock<u64> = OnceLock::new();
    *MB.get_or_init(|| {
        crate::residency::scaled_default(
            std::env::var("VICTORY_UPLOAD_POOL_MB").ok().and_then(|v| v.trim().parse().ok()),
            128,
            1024,
        )
    }) << 20
}

fn take_upload(shared: bool, class: u64) -> Option<Chunk> {
    UPLOAD_SPARE[usize::from(shared)].lock().unwrap_or_else(|e| e.into_inner()).take_if(class, |c| !c.wb)
}

/// The copy sources of a list whose submissions have run.
fn give_uploads(pooled: Vec<(Chunk, u64, bool)>) {
    if pooled.is_empty() {
        return;
    }
    let most = upload_pool_most();
    let mut freed = Vec::new();
    for (chunk, class, shared) in pooled {
        if let Some(chunk) = UPLOAD_SPARE[usize::from(shared)].lock().unwrap_or_else(|e| e.into_inner()).give(chunk, class, most) {
            freed.push(chunk);
        }
    }
    // Freed outside the lock.
    drop(freed);
}

/// Under memory pressure: the kept copy sources down to [`SPARE_MOST`] of
/// each kind, the ones given last kept, while plenty of the PC's memory is
/// free ([`keeps_under_pressure`]); else down to a hot floor, all of them
/// gone only when commit is critical ([`spare_trim_to`]).
fn trim_spare_uploads() {
    let most = spare_trim_to(keeps_under_pressure(), crate::residency::critical_commit());
    for spare in &UPLOAD_SPARE {
        let freed = spare.lock().unwrap_or_else(|e| e.into_inner()).trim_to(most);
        drop(freed); // Release D3D12 objects outside the lock.
    }
}

/// The bytes spares of copy sources are trimmed to. With plenty of the PC's
/// memory free ([`keeps_under_pressure`]) the usual [`SPARE_MOST`]; with
/// memory short a hot floor, all gone only when commit is critical: on a
/// 16 GB PC the host's memory pressure never clears (recovering needs 5 GiB
/// free), and wiping the spares whole at 1 Hz made each second's first
/// copies wait for fresh allocations (#1520). Every input is a parameter,
/// so a test can replay it.
fn spare_trim_to(keeps: bool, critical: bool) -> u64 {
    if keeps {
        SPARE_MOST
    } else if critical {
        0
    } else {
        SPARE_FLOOR
    }
}

/// Whether spares are kept, down to [`SPARE_MOST`], under memory pressure:
/// with 8 GiB or more of the PC's memory free. The pressure is then the
/// commit limit's, not the memory's: with 64 GB and a system-managed page
/// file the commit headroom stays under 4 GiB while the title runs, with
/// 20 GB of memory free, and the spares freed every second were made again
/// at once (RTX 4090: 12,925 chunks, 13.5 GB and 7.7 s of waits in a
/// 5-minute session). With memory short they all go, as before: on a
/// 16 GB PC keeping them cost some 40 ms a frame of waits for flights
/// (PR #57).
fn keeps_under_pressure() -> bool {
    crate::residency::physical_free() >= 8 << 30
}

/// Drops spare scratch chunks kept idle when host memory is pressured (down
/// to [`spare_trim_to`]'s line, over both pools).
/// Returns the bytes freed; zero if the pools were already empty.
pub fn trim_spare_chunks() -> u64 {
    uav_pool::trim_uav_spare_pressure();
    trim_scratch_to(spare_trim_to(keeps_under_pressure(), crate::residency::critical_commit()))
}

fn trim_scratch_to(mut left: u64) -> u64 {
    let mut freed: Vec<(Chunk, u64)> = Vec::new();
    for pool in [&SPARE, &SPARE_SHARED] {
        let mut spare = pool.lock().unwrap_or_else(|e| e.into_inner());
        if left == 0 {
            spare.bytes = 0;
            spare.low = 0;
            freed.append(&mut spare.kept);
        } else {
            // The chunks given last are kept.
            while spare.bytes > left && !spare.kept.is_empty() {
                let (chunk, size) = spare.kept.remove(0);
                spare.bytes -= size;
                freed.push((chunk, size));
            }
            spare.low = spare.low.min(spare.bytes);
            left = left.saturating_sub(spare.bytes);
        }
    }
    if freed.is_empty() {
        return 0;
    }
    let count = freed.len() as u64;
    let bytes: u64 = freed.iter().map(|(_, s)| *s).sum();
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    drop(freed);
    bytes
}

/// Every spare no list holds, at once: the scratch chunks and the pooled copy sources
/// ([`UPLOAD_SPARE`]), whatever [`keeps_under_pressure`] would keep. For an upload buffer
/// refused for want of memory ([`Host::upload_buffer`]): those spares are upload and shared
/// buffers in the same budget, the PC's memory the card may use, which can run out while the
/// PC still has memory free. The bytes freed.
fn free_all_spares() -> u64 {
    let chunks: Vec<(Chunk, u64)> = {
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        spare.bytes = 0;
        spare.low = 0;
        std::mem::take(&mut spare.kept)
    };
    let count = chunks.len() as u64;
    let mut bytes: u64 = chunks.iter().map(|(_, s)| *s).sum();
    ALIVE[1].fetch_sub(count, Ordering::Relaxed);
    ALIVE[2].fetch_sub(bytes, Ordering::Relaxed);
    ALIVE[3].fetch_sub(count, Ordering::Relaxed);
    ALIVE[4].fetch_sub(bytes, Ordering::Relaxed);
    let mut uploads = Vec::new();
    for spare in &UPLOAD_SPARE {
        let mut spare = spare.lock().unwrap_or_else(|e| e.into_inner());
        bytes += spare.bytes;
        spare.bytes = 0;
        spare.low = 0;
        uploads.extend(std::mem::take(&mut spare.kept));
    }
    // Freed outside the locks.
    drop(chunks);
    drop(uploads);
    bytes
}

/// What `make` gives, and when it failed for want of memory (`E_OUTOFMEMORY`)
/// what it gives once more after `free` gave memory back; with the bytes
/// `free` gave back (0: not asked again).
fn make_or_free_and_retry<T>(
    make: impl Fn() -> windows::core::Result<T>,
    free: impl FnOnce() -> u64,
) -> (windows::core::Result<T>, u64) {
    match make() {
        Err(e) if e.code() == windows::Win32::Foundation::E_OUTOFMEMORY => match free() {
            0 => (Err(e), 0),
            freed => (make(), freed),
        },
        made => (made, 0),
    }
}

/// Upload buffers made on the second try ([`make_or_free_and_retry`]).
static UPLOAD_RETRIED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

struct CardShared {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    /// Batched piece-table variant ([`CARD_COMPARE_BATCH`]): collapses many
    /// scattered spans of one copy into a single dispatch.
    batch_root: ID3D12RootSignature,
    batch_pso: ID3D12PipelineState,
    /// Persistent upload ring of `[piece, out_at_bytes]` job entries read by
    /// [`CARD_COMPARE_BATCH`] (buffer, mapping, bytes). A plan writes only
    /// the entries it took ([`take_card_jobs`]).
    jobs: (ID3D12Resource, usize, u64),
    /// One dword per piece compared, odd where the piece differs: PC
    /// memory, mapped (buffer, mapping, bytes).
    differs: (ID3D12Resource, usize, u64),
}

// SAFETY: D3D12 objects (free-threaded) and persistent readback mapping,
// published once via `OnceLock` and read-only afterward.
unsafe impl Send for CardShared {}
unsafe impl Sync for CardShared {}

static CARD_SHARED: OnceLock<CardShared> = OnceLock::new();

/// What the host keeps for copies in the card's own memory
/// ([`crate::shadow::cards`]): three lists of ours and the compare.
struct CardWork {
    /// Before a submission's lists: what changed on the copies' CPU side
    /// goes to their card side. Those not in use: a plan takes one and
    /// gives it back when its submission has run (`Host::card_done`), so
    /// that submissions sent ahead ([`late`]) each have their own.
    sync: Vec<Prelude>,
    /// After them, in the same submission: the compare of the declared
    /// ranges with their bytes from before. As `sync`.
    check: Vec<Prelude>,
    /// After it ran: the pieces that differ come down.
    fetch: Prelude,
    /// Entries of [`CardShared::jobs`] taken by plans still in flight
    /// ([`take_card_jobs`]).
    jobs_taken: u32,
    /// Where the pieces that differ are fetched to: PC memory, mapped.
    fetched: Option<(ID3D12Resource, usize, u64)>,
    /// Last time this capacity was needed, not merely read from.
    fetched_large_at: u64,
    /// The dwords of `differs` taken by plans whose results were not read
    /// yet.
    taken: u32,
    /// Plans made and not done with (`Host::card_done`).
    out: u32,
}

// SAFETY: D3D12 objects (free-threaded) and persistent mappings, guarded by
// `CARD_WORK`.
unsafe impl Send for CardWork {}

static CARD_WORK: Mutex<Option<CardWork>> = Mutex::new(None);

/// Takes `n` entries of [`CardShared::jobs`] for the plan being made, or
/// `None` when fewer are left. The first a plan takes counts it as out
/// (`counted`, which the plan's compare then does not count again), so
/// that `Host::card_done` of another plan does not start the entries again
/// under it: the lock is not held while a plan records its lists.
fn take_card_jobs(n: u32, cap: u32, counted: &mut bool) -> Option<u32> {
    let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
    let work = work.as_mut()?;
    if n > cap.saturating_sub(work.jobs_taken) {
        return None;
    }
    if !*counted {
        work.out += 1;
        *counted = true;
    }
    let first = work.jobs_taken;
    work.jobs_taken += n;
    Some(first)
}

/// The compare of a declared range of a copy in the card's memory with
/// its bytes from before, one group per 64 KiB piece (cut at multiples of
/// 64 KiB of title memory, as `Shadow::card_piece` cuts them): `differs`
/// gets a dword per piece, odd where a byte differs. The offsets are widened
/// to 16 bytes; buffers are multiples of 64 KiB, and a piece flagged for a
/// byte just outside the range costs a fetch that finds nothing.
///
/// A piece's 64 threads walk it side by side, each every 64th 16 bytes, and
/// one of them hashes their 64 hashes: 64 steps after one another. One thread
/// walked the piece before, 4,096 steps; the passes took 24.8 ms of a frame's
/// 82 on the card (capture replay1, 405 of them), most of it waiting for
/// those steps.
pub(crate) const CARD_COMPARE: &str = r#"
#define RS "RootConstants(num32BitConstants=6, b0), SRV(t0), UAV(u0), UAV(u1)"
cbuffer Span : register(b0) {
    uint first;    // the first piece
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint pieces;
    uint out_at;   // the first piece's dword in `differs`, in bytes
    uint compare;  // 0: the hashes are stored; else compared with those stored (2: and then stored)
};
ByteAddressBuffer now : register(t0);
// 16 bytes per piece of the copy: the hash of its bytes when they were
// last sent up (or hashed whole, the first time).
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint piece = first + id.x;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    // Eight loads at once: one after the other, each waits for memory.
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u) return;
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        // The flag, and above it 31 bits of the hash (`torn`).
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at + id.x * 4u, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        // With the copy-back on its own thread: the next compare of the
        // piece finds what is written from here on.
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// The hash [`CARD_COMPARE`] gives of a piece with its flag.
#[cfg(test)]
pub(crate) fn piece_hash(bytes: &[u8]) -> u32 {
    torn::hash(bytes)
}

/// One pass of [`CARD_COMPARE`] over a span's pieces, into `differs` from
/// dword `at` on (`mode` as the shader's `compare`): a group per piece, in
/// parts a dispatch can hold.
///
/// # Safety
/// The list is open with the compare's root signature, pipeline and buffers
/// set, and the pieces lie in the buffer.
unsafe fn card_pass(list: &ID3D12GraphicsCommandList, span: &crate::shadow::CardSpan, size: u32, at: u32, mode: u32) {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0;
    while done < span.pieces {
        let n = (span.pieces - done).min(MOST);
        let constants = [span.first + done, span.skew, size, n, (at + done) * 4, mode];
        // SAFETY: the caller's.
        unsafe {
            #[cfg(feature = "diagnostics")]
            if mode == 0 {
                gpu_mark!(list, Ours, "card mirror upload and rehash");
            } else {
                gpu_mark!(list, Ours, "card mirror compare and compact");
            }
            list.SetComputeRoot32BitConstants(0, 6, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
    }
}

/// Batched piece-table variant of [`CARD_COMPARE`]: instead of one `Dispatch`
/// per contiguous piece span, one dispatch processes an arbitrary list of
/// `(piece, out_at_bytes)` jobs for a `(copy, hashes, mode)` group. Produces
/// bit-identical hashes and `differs` dwords to [`CARD_COMPARE`].
pub(crate) const CARD_COMPARE_BATCH: &str = r#"
#define RS "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1)"
cbuffer Batch : register(b0) {
    uint skew;     // where the copy starts in its piece 0
    uint size;     // the copy's buffer, in bytes (a multiple of 64 KiB)
    uint job_base; // byte offset of the first uint2(piece, out_at_bytes) job in `jobs`
    uint compare;  // 0: store hashes; 1: compare; 2: compare and store
};
ByteAddressBuffer now : register(t0);
ByteAddressBuffer jobs : register(t1);
RWByteAddressBuffer hashes : register(u0);
RWByteAddressBuffer differs : register(u1);
groupshared uint4 parts[64];
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_GroupID, uint thread : SV_GroupIndex) {
    uint2 job = jobs.Load2(job_base + id.x * 8u);
    uint piece = job.x;
    uint out_at = job.y;
    uint lo = piece * 65536u;
    lo = lo > skew ? lo - skew : 0u;
    uint hi = min((piece + 1u) * 65536u - skew, size);
    lo = lo & ~15u;
    hi = (hi + 15u) & ~15u;
    uint4 h = uint4(0x9E3779B9u, 0x85EBCA6Bu, 0xC2B2AE35u, 0x27D4EB2Fu) + thread;
    uint at = lo + thread * 16u;
    [loop]
    for (; at + 7168u < hi; at += 8192u) {
        uint4 v0 = now.Load4(at + 0u);
        uint4 v1 = now.Load4(at + 1024u);
        uint4 v2 = now.Load4(at + 2048u);
        uint4 v3 = now.Load4(at + 3072u);
        uint4 v4 = now.Load4(at + 4096u);
        uint4 v5 = now.Load4(at + 5120u);
        uint4 v6 = now.Load4(at + 6144u);
        uint4 v7 = now.Load4(at + 7168u);
        h = (h ^ v0) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v1) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v2) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v3) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v4) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v5) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v6) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
        h = (h ^ v7) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    [loop]
    for (; at < hi; at += 1024u) {
        h = (h ^ now.Load4(at)) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    parts[thread] = h;
    GroupMemoryBarrierWithGroupSync();
    if (thread != 0u) return;
    h = parts[0];
    [loop]
    for (uint i = 1u; i < 64u; ++i) {
        h = (h ^ parts[i]) * uint4(0x01000193u, 0x9E3779B1u, 0x85EBCA77u, 0xC2B2AE3Du);
        h = h.yzwx ^ (h >> 15);
    }
    if (compare != 0u) {
        uint folded = h.x ^ (h.y * 3u) ^ (h.z * 5u) ^ (h.w * 7u);
        differs.Store(out_at, (folded << 1u) | (any(h != hashes.Load4(piece * 16u)) ? 1u : 0u));
        if (compare == 2u) hashes.Store4(piece * 16u, h);
    } else {
        hashes.Store4(piece * 16u, h);
    }
}
"#;

/// Whether multi-span rehash and compare passes on a carded copy are batched
/// through [`CARD_COMPARE_BATCH`] (`VICTORY_CARD_BATCH=0`: off, per-span
/// `card_pass` as before).
fn card_batch() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BATCH").is_none_or(|v| v != "0"))
}

/// Dispatches `count` pre-written `[piece, out_at_bytes]` entries starting at
/// job index `first_job` via [`CARD_COMPARE_BATCH`]. Returns the number of
/// `Dispatch` calls emitted.
///
/// # Safety
/// The list is open with `batch_root`, `batch_pso`, `now`, `jobs`, `hashes`,
/// and `differs` bound, and all job entries lie within `now`, `hashes`, and
/// `differs`.
unsafe fn card_batch_pass(
    list: &ID3D12GraphicsCommandList,
    skew: u32,
    size: u32,
    first_job: u32,
    count: u32,
    mode: u32,
) -> u64 {
    const MOST: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
    let mut done = 0u32;
    let mut dispatches = 0u64;
    while done < count {
        let n = (count - done).min(MOST);
        let constants = [skew, size, (first_job + done) * 8, mode];
        // SAFETY: the caller's.
        unsafe {
            #[cfg(feature = "diagnostics")]
            if mode == 0 {
                gpu_mark!(list, Ours, "card mirror upload and rehash");
            } else {
                gpu_mark!(list, Ours, "card mirror compare and compact");
            }
            list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
            list.Dispatch(n, 1, 1);
        }
        done += n;
        dispatches += 1;
    }
    dispatches
}

/// Whether the pieces hashed again after ranges were sent up to a copy in
/// the card's memory are hashed in runs of pieces that touch, each piece
/// once (`VICTORY_CARD_REHASH_RUNS=1`; off by default), and not in a pass
/// per range sent up.
///
/// These passes are ours, they run on the card before every submission's
/// lists: a pass takes the time of one piece however few its pieces are.
/// Run 102 sent up 514 ranges a frame: 514 such passes. The same pieces are hashed either way;
/// a piece hashed when it need not be, or not hashed when it should, costs
/// a fetch that finds nothing and loses no shader write.
fn rehash_runs() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_REHASH_RUNS").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line, of our own passes over copies in the
/// card's memory: hash passes after ranges were sent up, the pieces they
/// hashed, and compare passes after the lists.
static CARD_PASSES: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

/// Whether what shaders wrote to copies in the card's memory is merged
/// into title memory on several threads (`VICTORY_WIDE_MERGE=1`; off by
/// default). The pieces the card's compare found differing come down in
/// one fetch and were then merged one after the other on the thread that
/// settles: about 630 pieces and 40 MB a frame (run 104), each compared
/// with the copy's CPU side byte by byte and put into title memory through
/// the kernel. A piece is its own bytes of its copy and of title memory,
/// so eight threads take an eighth of them each. (Not with [`relay`], whose
/// landings do not come here: `crate::land` has threads of its own.)
fn wide_merge() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_MERGE").is_some_and(|v| v == "1"))
}

/// One declared range of a copy in the card's memory, in a submission.
struct CardRange {
    shadow: std::sync::Arc<crate::shadow::Shadow>,
    /// As declared (title addresses), for the statistics.
    declared: (usize, usize),
    span: crate::shadow::CardSpan,
    /// Its first piece's dword in the compare's results.
    at: u32,
    /// Whether the card compares it; else every piece is fetched.
    compared: bool,
    /// Looked at by `crate::picked`, and not declared: what is found changed
    /// there was written through a view nobody declared. Not landed.
    picked: bool,
    /// Picked by [`lazy`]: compared and stored (mode 2), and what is found
    /// tells `lazy` which pieces were written lately.
    lazy: bool,
}

impl CardPlan {
    /// [`lazy`] is told which of its pieces the compare found written.
    fn lazy_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.lazy && r.compared) {
            lazy::found(&r.shadow, &r.span, |p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
        }
    }

    /// `crate::picked` is told where what it looked at changed, by the
    /// compare's results.
    fn picked_found(&self, differs: &[u32]) {
        for r in self.ranges.iter().filter(|r| r.picked) {
            let changed = (0..r.span.pieces).find(|p| differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)));
            if let Some(p) = changed {
                crate::picked::found(&r.shadow, r.shadow.card_piece(&r.span, p).0);
            }
        }
    }

    /// Verification mode (`VICTORY_GPU_RO_CHECK=1`): warns if any compared
    /// 64 KiB piece that changed on the card overlaps a GPU-read-only region.
    fn check_gpu_ro(&self, differs: &[u32]) {
        if !crate::shadow::gpu_ro_check() {
            return;
        }
        static WARNED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        for r in self.ranges.iter().filter(|r| !r.picked && r.compared) {
            let (base, shadow_len) = r.shadow.span();
            for p in 0..r.span.pieces {
                if !differs.get((r.at + p) as usize).is_some_and(|&d| torn::flagged(d)) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                let at = base + lo as u64;
                let len = (hi - lo) as u64;
                if crate::shadow::overlaps_gpu_readonly(at, len) {
                    let n = WARNED.fetch_add(1, Ordering::Relaxed) + 1;
                    if n <= 16 || n.is_power_of_two() {
                        tracing::warn!(
                            hit = n,
                            piece = format_args!("{at:#x}..{:#x}", at + len),
                            declared = format_args!("{:#x}..{:#x}", r.declared.0, r.declared.1),
                            shadow = format_args!("{base:#x}+{shadow_len:#x}"),
                            "VICTORY_GPU_RO_CHECK: GPU compare saw changed bytes inside a GPU-read-only region"
                        );
                    }
                }
            }
        }
    }
}

/// What a submission does for copies in the card's memory.
struct CardPlan {
    ranges: Vec<CardRange>,
    /// The compare, run after the submission's lists.
    check: Option<ID3D12CommandList>,
    /// The copies whose card side was brought up to date, alive until the
    /// submission has run.
    _synced: Vec<std::sync::Arc<crate::shadow::Shadow>>,
    /// The lists of ours the plan recorded (whether the compare, the
    /// list), given back by `Host::card_done`.
    lists: Vec<(bool, Prelude)>,
    /// With [`relay`]: the number of the send to copies in the card's memory
    /// that the submission ran behind ([`QUEUE_ORDER`]).
    sent_as: u64,
    /// With [`upcheck`]: the look at what it sent up.
    looks: Option<upcheck::Looks>,
    /// With [`send`]: the memory its sends come from.
    sends: Option<send::Memory>,
    /// Per-shadow backups held until the GPU finishes a submission whose packed upload failed.
    _fallback_uploads: Vec<ID3D12Resource>,
    /// Held through completion of the DIRECT commands consuming the copy.
    upload_slot: Option<upq::Slot>,
}

/// One piece of submission-time work, in recorded order.
enum Step {
    /// A copy into title memory (destination, source, bytes): the title's
    /// buffer copies, which subsequent staging reads must see.
    Copy(usize, usize, usize),
    /// A copy of title memory into the list's own upload memory, and how
    /// the card could bring the bytes instead.
    Fill(usize, usize, usize, Option<card_steps::FillTo>),
    /// Work that writes host memory only, and the title memory it reads
    /// (from, to; empty for none).
    Host(Box<dyn Fn() + Send>, (usize, usize)),
    /// Brings a texture's staging buffer up to date: once per submission,
    /// whichever lists sample it, until a `Copy` intervenes.
    Texture(std::sync::Arc<crate::texture::Staging>),
    /// Reads a CPU-written linear movie plane into a per-list upload buffer.
    Plane((usize, usize), Box<dyn Fn() + Send>),
    /// A title buffer copy that the list does on the card ([`place`]): what
    /// is done on the CPU for it.
    Placed(place::Placed),
}

/// A streamed texture a list samples (`crate::pandora_pagetiles`): its host copy,
/// the first level the list's views of it show, and its staging buffer (for
/// the levels the uploads of before fill), once the list has one.
#[derive(Clone)]
struct StreamedUse {
    copy: std::sync::Arc<crate::resource::HostTexture>,
    first: u32,
    staging: Option<std::sync::Arc<crate::texture::Staging>>,
}

/// What a list does on the CPU when it is submitted: copies between host
/// memory regions (title buffers, upload buffers and buffer copies), and
/// the upload buffers its GPU commands read, kept until the list is reset.
#[derive(Default)]
struct Deferred {
    engine_timestamps: Vec<crate::pandora_native_adapt::queries::Timestamp>,
    query_targets: Vec<crate::resource::ReadbackTarget>,
    engine_progress: Vec<crate::pandora_native_adapt::progress::Marker>,
    native_buffer_addresses: crate::recording_slots::Owners<Arc<crate::pandora_unified::GpuAddress>>,
    native_buffer_owners: crate::recording_slots::Owners<ID3D12Resource>,
    indirect_shadows: crate::recording_slots::Owners<Arc<crate::shadow::Shadow>>,
    native_buffers: crate::recording_slots::FirstUses<(usize, bool)>,
    recording_objects: crate::recording_slots::Owners<windows::core::IUnknown>,
    recording_uses: crate::recording_slots::Uses,
    native_readbacks: Vec<(usize, usize)>,
    texture_owners: std::collections::HashMap<usize, Arc<crate::resource::HostTexture>, std::hash::BuildHasherDefault<AddressHash>>,
    framegen_camera: crate::streamline::fsr::camera::Recording,
    /// Destination, source, bytes.
    copies: Vec<Step>,
    uploads: Vec<ID3D12Resource>,
    /// Copy sources from [`HostList::upload`]'s pool: the buffer, its size
    /// class, whether it is a shared buffer. Given back to the pool when the
    /// list is reset.
    pooled: Vec<(Chunk, u64, bool)>,
    /// Standalone upload footprints kept through this list's fence (movie planes).
    plane_uploads: Vec<(Chunk, u64)>,
    /// Title textures whose upload the list's prelude records if the check at
    /// submission finds it due (`crate::texture::prelude_uploads`).
    prelude_uploads: Vec<crate::texture::PreludeUpload>,
    /// Title textures whose staging buffer the list's prelude detiles on the
    /// card before the list copies from it (`crate::gpudetile`).
    detiles: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// Streamed textures the list samples (`crate::pandora_pagetiles`): their host
    /// copies, and the first level the list's view of each shows; once each.
    streamed: Vec<StreamedUse>,
    /// Page-pool buffers (`crate::pandora_pagebuf`): the pages the list's steps
    /// found to copy into their pool tiles, for its prelude; then held until
    /// the list is reset.
    pool_publish: Option<crate::pandora_pagebuf::Published>,
    /// The bytes of `uploads` (counted in [`ALIVE`] while they are held).
    upload_bytes: u64,
    /// Host objects the list's commands name (pipelines, root signatures,
    /// descriptor heaps): the title may release its objects before it
    /// submits the list.
    kept: Vec<windows::core::IUnknown>,
    geometry: std::collections::HashMap<usize, std::sync::Arc<crate::pandora_engine_geo::Generation>, std::hash::BuildHasherDefault<AddressHash>>,
    dynamic_blocks: std::collections::HashMap<usize, Arc<crate::pandora_engine_dynamic::Block>, std::hash::BuildHasherDefault<AddressHash>>,
    native_heaps: std::collections::HashMap<(usize, bool, u64), Arc<crate::pandora_native_heap::IdentityRead>, std::hash::BuildHasherDefault<AddressHash>>,
    #[cfg(feature = "diagnostics")]
    native_heap_uses: Vec<crate::pandora_native_heap::trace::RecordingUse>,
    native_tables: std::collections::HashMap<usize, Arc<crate::pandora_native_heap::publication::Capture>, std::hash::BuildHasherDefault<AddressHash>>,
    native_roots: std::collections::HashMap<
        (usize, crate::pandora_native_heap::RawRootKey), Arc<crate::pandora_native_heap::PersistentView>,
        std::hash::BuildHasherDefault<AddressHash>,
    >,
    engine_ticket: u64,
    #[cfg(feature = "diagnostics")]
    geometry_checks: Vec<crate::pandora_engine_geo::Comparison>,
    #[cfg(feature = "diagnostics")]
    gd_checks: Vec<crate::draw::pandora_gdprobe::Check>,
    #[cfg(feature = "diagnostics")]
    rt_samples: Vec<crate::dxr::audit::Sample>,
    #[cfg(feature = "diagnostics")]
    rt_readiness: Vec<crate::dxr::native::engine::Readiness>,
    #[cfg(feature = "diagnostics")]
    dispatch_readbacks: Vec<crate::draw::dispatch_capture::Readback>,
    engine_rt: Option<Arc<crate::dxr::native::engine::Recording>>,
    engine_rt_builds: Vec<crate::dxr::native::Recorded>,
    engine_rt_conversions: Vec<Arc<crate::dxr::native::ConvertedBuffer>>,
    #[cfg(feature = "diagnostics")]
    engine_rt_surfaces: Vec<crate::dxr::native::engine::SurfaceScenes>,
    /// Immutable descriptor runs named by this recording (and the backing
    /// and deferred-fill destinations of any constant views in them).
    published: std::collections::HashMap<usize, (std::sync::Arc<crate::pandora_desc_publish::Table>, u32), std::hash::BuildHasherDefault<AddressHash>>,
    kept_published: Vec<std::sync::Arc<crate::pandora_desc_publish::Table>>,
    /// Ranges declared written by shaders since the list last wrote title
    /// memory (host copy, address, bytes): declaring them again would
    /// change nothing.
    /// Ranges declared written by shaders since the open batched clamp
    /// ([`HostList::batch_opened`]).
    batch_writes: Option<crate::indirect::batch::WriteLog>,
    /// Scratch memory [`HostList::fill_scratch`] fills since the list last
    /// wrote title memory (source, bytes): its host address.
    filled: std::collections::HashMap<(usize, usize), u64, std::hash::BuildHasherDefault<AddressHash>>,
    /// Scratch memory of constant views since the list last wrote title
    /// memory, with `VICTORY_CBV_ONCE=1` (source, bytes): the buffer, its
    /// GPU address, the CPU address of its fill, and whether more than one
    /// slot shows it ([`HostList::constants_held`]).
    constants: std::collections::HashMap<(usize, usize), (ID3D12Resource, u64, usize, bool), std::hash::BuildHasherDefault<AddressHash>>,
    /// Textures whose contents the list brings up to date.
    textures: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    native_label: Option<crate::pandora_native_adapt::sync::LabelSignal>,
    /// Textures read back (texture to buffer copies), done once the list
    /// has run: the host buffer the list copies the texels into, the title
    /// memory they go to, the bytes of a row, the rows, the title's row
    /// pitch.
    backs: Vec<(crate::texback::ReadBack, usize, [usize; 3], usize)>,
    /// Title textures of the kinds copied back ([`crate::texback`]) that
    /// the list's shaders write, copied when the list closes.
    back_wanted: Vec<crate::texback::Target>,
    /// Those copies, whose texels go to title memory once the list has run.
    texture_backs: Vec<crate::texback::Back>,
    /// Whether the indirect-work budget is zeroed for this recording (a
    /// step on the CPU, or in the list for the card's copy).
    #[cfg(test)]
    budget_zeroed: bool,
    /// The indirect scratch buffer (`HostList::indirect_args`, by its
    /// interface pointer) that a clamp in this recording left readable as
    /// indirect arguments; 0 if none. It stays readable until the next
    /// clamp into it ([`HostList::indirect_state`]).
    indirect_readable: usize,
    /// Ranges `[dst, dst + len)` written on the GPU by `Step::Placed` in
    /// this recording, in order, with the destination host copy.
    placed_written: Vec<(usize, usize, std::sync::Arc<crate::shadow::Shadow>)>,
    /// Current per-recording GPU buffer `(buffer, capacity, used)` for
    /// inline placed constant snapshots ([`place`]).
    placed_cbv: Option<(ID3D12Resource, u64, u64)>,
    /// Device-local buffers of `HostList::between` left in `COPY_SOURCE` until
    /// `HostList::close` returns them to `COMMON`.
    between_uavs: Vec<(ID3D12Resource, u64)>,
    /// Device-local scratch buffers already in `COMMON`, recycled on drop.
    retired_uavs: Vec<(ID3D12Resource, u64)>,
    /// Ranges of the native shared span the recording reads in place
    /// (address, bytes, what named them): for [`pandora_inflight`].
    #[cfg(feature = "diagnostics")]
    native_reads: std::collections::HashSet<(u64, u32, u8), std::hash::BuildHasherDefault<AddressHash>>,
}

impl Deferred {
    fn release_native_descriptors(&mut self) {
        crate::pandora_native_heap::return_batch(|| {
            #[cfg(feature = "diagnostics")]
            self.native_heap_uses.clear();
            self.native_tables.clear();
            self.native_roots.clear();
            self.native_heaps.clear();
        });
    }

    /// Holds `buffer` (`size` bytes of upload memory) until the list is
    /// reset.
    fn hold_upload(&mut self, buffer: ID3D12Resource, size: u64) {
        ALIVE[6].fetch_add(1, Ordering::Relaxed);
        ALIVE[7].fetch_add(size, Ordering::Relaxed);
        self.upload_bytes += size;
        self.uploads.push(buffer);
    }

    /// The steps recorded last write title memory: what was brought up to
    /// date before them is not any more.
    fn title_written(&mut self) {
        self.filled.clear();
        self.constants.clear();
    }

    fn retire_recording_uses(&mut self) {
        self.native_buffer_addresses.clear();
        self.native_buffer_owners.clear();
        self.indirect_shadows.clear();
        self.native_buffers.clear();
        self.recording_objects.clear();
        self.recording_uses.retire();
    }

    fn record_buffer_access(&mut self, resource: usize, slot: &Arc<crate::recording_slots::ObjectSlot>, write: bool) -> bool {
        let usage = self.recording_uses.get_mut(slot);
        Self::note_access(&mut self.native_buffers, usage, resource, write)
    }

    fn note_access(buffers: &mut crate::recording_slots::FirstUses<(usize, bool)>, usage: &mut crate::recording_slots::Use, resource: usize, write: bool) -> bool {
        let entry = if let Some(entry) = usage.access() {
            entry
        } else {
            let entry = buffers.len();
            buffers.push((resource, false));
            usage.set_access(entry);
            entry
        };
        buffers[entry].1 |= write;
        buffers[entry].1
    }
    /// Clears all recorded entries while preserving heap allocations for reuse.
    fn clear(&mut self) {
        self.engine_timestamps.clear();
        self.engine_progress.clear();
        give_chunks(std::mem::take(&mut self.plane_uploads));
        give_uploads(std::mem::take(&mut self.pooled));
        // As on drop: the list's device-local scratch buffers go back to
        // the pool (`uav_pool`).
        let mut uavs = std::mem::take(&mut self.retired_uavs);
        uavs.append(&mut self.between_uavs);
        uav_pool::retire_uavs(uavs);
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
        self.copies.clear();
        self.uploads.clear();
        self.prelude_uploads.clear();
        self.upload_bytes = 0;
        self.kept.clear();
        self.retire_recording_uses();
        self.native_readbacks.clear();
        self.published.clear();
        self.kept_published.clear();
        self.geometry.clear();
        self.dynamic_blocks.clear();
        self.release_native_descriptors();
        self.engine_ticket = 0;
        #[cfg(feature = "diagnostics")]
        self.geometry_checks.clear();
        #[cfg(feature = "diagnostics")]
        self.gd_checks.clear();
        #[cfg(feature = "diagnostics")]
        self.rt_samples.clear();
        #[cfg(feature = "diagnostics")]
        self.rt_readiness.clear();
        #[cfg(feature = "diagnostics")]
        self.dispatch_readbacks.clear();
        if let Some(recording) = self.engine_rt.take() {
            recording.retire_writer();
        }
        self.engine_rt_builds.clear();
        self.engine_rt_conversions.clear();
        #[cfg(feature = "diagnostics")]
        self.engine_rt_surfaces.clear();
        self.filled.clear();
        self.constants.clear();
        self.batch_writes = None;
        self.textures.clear();
        self.native_label = None;
        self.backs.clear();
        self.query_targets.clear();
        self.back_wanted.clear();
        self.texture_backs.clear();
        #[cfg(test)]
        { self.budget_zeroed = false; }
        self.indirect_readable = 0;
        self.framegen_camera = Default::default();
        self.detiles.clear();
        self.streamed.clear();
        self.pool_publish = None;
        self.placed_written.clear();
        self.placed_cbv = None;
        #[cfg(feature = "diagnostics")]
        self.native_reads.clear();
    }
}

impl Drop for Deferred {
    fn drop(&mut self) {
        if let Some(recording) = self.engine_rt.take() {
            recording.retire_writer();
        }
        give_chunks(std::mem::take(&mut self.plane_uploads));
        give_uploads(std::mem::take(&mut self.pooled));
        let mut uavs = std::mem::take(&mut self.retired_uavs);
        uavs.append(&mut self.between_uavs);
        uav_pool::retire_uavs(uavs);
        ALIVE[6].fetch_sub(self.uploads.len() as u64, Ordering::Relaxed);
        ALIVE[7].fetch_sub(self.upload_bytes, Ordering::Relaxed);
    }
}

/// Whether a queue's submissions go to the card without a wait for each
/// (`VICTORY_LATE_WAIT=1` to `3`; stage 3 by default wherever the relay is on, which it is unless `VICTORY_RELAY=0`, [`late_stage`]; off in the timing run, which
/// waits for every list on its own).
///
/// Every submission was prepared, sent, waited for and copied back before
/// the next one was looked at, so the card stood idle while we prepared
/// and we stood idle while it ran: in run 86 a frame of 446 ms is 134 ms of
/// preparing, 194 ms of waiting and 78 ms of copying back, one after the
/// other, on the one thread that submits.
///
/// With the switch a queue's submission is sent and joins a line of
/// "flights" ([`Flight`]); the thread goes on to the next one while the
/// card runs. The flights are settled together ([`Host::settle`]: one wait
/// for the card, what their shaders wrote copied back once per byte, then
/// their bottom-of-pipe writes and the fence signals behind them, in
/// order) at the next point where the title, or our own preparing, can
/// observe what they do. Those points, exactly:
///
/// 1. a synchronous submission of ours ([`Host::execute`]): a present, a
///    read-back or map of a texture, a clear or upload run at once;
/// 2. the next submission reads title memory that a flight's shaders may
///    write: a title buffer copy, a fill of upload memory, a texture's
///    memory, any step that runs code of ours on title memory
///    ([`late_blocked`]);
/// 3. the next submission refreshes a range of a host copy that a flight's
///    shaders may write, and the title wrote a page of it since it was last
///    copied ([`stale_under_flights`]): the refresh leaves such a range
///    alone until the flight's writes are back, as it always did within a
///    submission;
/// 4. a queue stands at a wait for a memory value that no flight's
///    bottom-of-pipe write is known to satisfy, at an address a flight may
///    write ([`late_met`]);
/// 5. the title blocks on a fence without an event;
/// 6. the card has run every flight (a thread of ours waits for that:
///    [`late_helper`]), or the flights hold [`late_most`] host lists.
///
/// What the title is told (bottom-of-pipe writes, fence values) is told
/// when the card has really run the work, later than before and never
/// earlier; a fence signalled on a queue while flights are in the air is
/// set behind them. A wait for a memory value that a flight's
/// bottom-of-pipe write satisfies counts as met: the waiting part goes to
/// the card behind that flight, which is the order the wait asks for.
///
/// What it assumes beyond today: memory the title rewrites between two of
/// its submissions, without waiting for the first, may be seen by the
/// first's shaders (as on the console, where the card reads title memory
/// when it runs, not when the list is submitted).
pub(crate) fn late() -> bool {
    late_stage() > 0
}

/// `VICTORY_LATE_WAIT`: 0 (off), 1, or 2 ([`late_exact`]).
fn late_stage() -> u8 {
    static STAGE: OnceLock<u8> = OnceLock::new();
    *STAGE.get_or_init(|| {
        if std::env::var_os("VICTORY_GPU_TIMING").is_some() {
            return 0;
        }
        match std::env::var("VICTORY_LATE_WAIT").as_deref() {
            Ok("1") => 1,
            Ok("2") => 2,
            Ok("3") => 3,
            // The relay alone: on top of stage 3.
            Err(_) if crate::shadow::relay() => 3,
            _ => 0,
        }
    })
}

/// Stage 2 of [`late`] (`VICTORY_LATE_WAIT=2`): point 3 of its list is no
/// longer a point. Where the title wrote a page that lies in a range a
/// flight's shaders may write, the bytes the title changed are found (the
/// page as it is now against what the copy held when the flight was
/// prepared) and put into the copy, and only those: what the flight's
/// shaders write beside them stays (`Shadow::merge_under_writes`). The
/// flights are settled for it only where that cannot be done: memory that
/// is not write-watched, or a copy in the card's memory with more changed
/// runs than a submission should send up one by one.
///
/// In run 92 (stage 1) this point settled the flights five times a frame
/// of twelve, each time with the card's work still to wait for: 172 ms a
/// frame of waiting were left of 200.
///
/// What differs from settling first: a byte both the title and a flight's
/// shader wrote is the title's if the shader wrote it first, the shader's
/// if it wrote it afterwards; settled first it was always the shader's.
/// The title writing a byte a shader of its own is writing is a race on
/// the console too.
fn late_exact() -> bool {
    late_stage() > 1
}

/// Stage 3 of [`late`] (`VICTORY_LATE_WAIT=3`: stage 2, and the present is
/// no longer a point where flights are settled). The copy to the back
/// buffer is sent as a flight of its own (`Host::execute_own`, a list of
/// its own for each present in the air) and the swap chain is told to
/// present behind it; the queue's call returns, and the card finishes the
/// frame while the title records the next one. What the title is told
/// about the frame (bottom-of-pipe writes, fences) is told when the card
/// has run it, by the settling thread.
///
/// What is left out with it: the look whether the presented frame is black
/// (diagnostics; it reads the frame back at once). A frame that is saved
/// or listed is presented the old way. Once every second and a half a
/// submission settles the flights all the same, for the sweep that lets
/// idle host objects go (it needs nothing in the air).
pub(crate) fn late_free_present() -> bool {
    late_stage() > 2
}

/// The sweep of [`late_free_present`] goes on with flights in the air
/// (on with native backing, or `VICTORY_SWEEP_AHEAD=1`): no forced settle
/// to make a moment with nothing in the air for it.
///
/// That settle stood the submitting thread until the card had run all it
/// was given.
///
/// Why it holds: each part of the sweep lets go only of what no list holds
/// (a list in the air keeps what it names until it is settled and reset)
/// and drops it by [`retire`], which waits for the submissions running.
/// With `VICTORY_UPCOPY_CHECK=1` the settle stays: its look needs the card
/// at rest.
fn sweep_ahead() -> bool {
    crate::asked_for!("VICTORY_SWEEP_AHEAD", native_backing_active())
}

/// The relay's first stage (`VICTORY_RELAY=1`; the relay is on by default, at its second stage, [`relay_exact`]; it turns
/// [`late`] on at stage 3 unless `VICTORY_LATE_WAIT` says another stage,
/// and is off with it, in the timing run and with kept snapshots).
///
/// With [`late`] alone every settle does three things on the thread that
/// holds the submission lock: it waits for everything in the air, copies
/// back with the card standing, and only then goes on preparing. The frame
/// stays a relay: the card works about 242 ms of it and one thread
/// prepares, waits and copies back for about 220.
///
/// With the switch a thread of its own ([`relay_worker`]) lands flights as
/// soon as the card has run them, in the order they were sent and without
/// the submission lock: it fetches and merges what their shaders wrote to
/// copies in the card's memory, compares and merges the other copies,
/// frees the flights' ranges, and then does their read-backs, their
/// bottom-of-pipe writes and the fence signals behind them, in the line's
/// order. The submitting thread meanwhile prepares and sends the next
/// submissions. [`Host::settle`] no longer settles anything: it waits until
/// that thread has landed everything in the air, at the same points as
/// before (the list in [`late`]), so whoever can observe title memory, a
/// fence or a present still does so only after the flights before it are
/// merged.
///
/// What makes that safe is in `crate::shadow::relay` (ranges counted per
/// flight; a merge that never stores into memory the card may be writing;
/// sends to card copies numbered) and here: flights land in the order of
/// [`LINE`] by one thread, so a later flight's results never reach title
/// memory before an earlier flight's; the compare on the card stores the
/// hash it made, so each flight's compare flags exactly what changed since
/// the compare before it, however late the pieces are fetched; the fetch
/// goes to the queue under [`QUEUE_ORDER`], which says which sends of
/// title bytes the card had received when it ran.
pub(crate) fn relay() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| late_stage() > 0 && crate::shadow::relay())
}

/// The relay's second stage (`VICTORY_RELAY=2`): a submission that reads
/// title memory a flight's shaders may write (a title buffer copy, a fill
/// of upload memory, a texture) waits only until the flights that declared
/// that memory have landed, not for everything in the air; and at
/// [`late_most`] lists in the air it waits until there are fewer. At `1`
/// both wait for everything.
fn relay_exact() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    // Stage 2 unless `VICTORY_RELAY=1` asks for the first one (the default
    // since the walls of the first room were found drawn in every run with
    // this set and in fewer than half without it).
    *ON.get_or_init(|| relay() && std::env::var_os("VICTORY_RELAY").is_none_or(|v| v == "2"))
}

/// The relay fetches from the card's copy queue by default with submission
/// workers. This leaves the drawing queue available to the sender.
///
/// On the drawing queue a fetch runs behind whatever was sent meanwhile,
/// and with the relay that is most of a frame: the thread that lands flights
/// stood 48 ms of a 120 ms frame waiting for seven fetches of 94 MB in all,
/// a few milliseconds of copying, and everything that waits for a landing
/// (the title's fences, reads of memory flights may write) waited with it.
///
/// What changes: the fetch runs when its flights are done and beside later
/// submissions, so of the sends of title bytes it is only known to have run
/// behind those its own flights ran behind (`CardPlan::sent_as`). Bytes sent
/// later are left out of the merge (`Shadow::card_merge_relay`): they are
/// the title's, newer than what the flights wrote. A later flight's bytes
/// may be in what is fetched, as before.
fn relay_copy() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::asked_for!("VICTORY_RELAY_COPY", !cfg!(test)))
}

/// Told when something joins [`LINE`], for the thread that lands flights
/// ([`relay`]); [`LINE_MOVED`] stays the word for the thread that looks at
/// what queues hold.
static RELAY_MOVED: std::sync::Condvar = std::sync::Condvar::new();

/// Told when flights have landed ([`relay`]): who waits for that looks
/// again.
static LINE_LANDED: std::sync::Condvar = std::sync::Condvar::new();

/// With [`relay`], the order of what we put on the queue: the number of
/// sends of changed ranges to copies in the card's memory so far
/// (`Host::card_before`). Held from the taking of the ranges until their
/// list is on the queue, and while a fetch of pieces goes to the queue: a
/// fetch sent with the count at N ran behind sends 1..N and ahead of every
/// later one.
static QUEUE_ORDER: Mutex<u64> = Mutex::new(0);

/// Since the last frame-rate line, of the thread that lands flights
/// ([`relay`]): landings, flights landed, microseconds it waited for the
/// card with nothing to land, microseconds it waited for fetches of card
/// copies' pieces, microseconds of landing in all.
static RELAY_STATS: [std::sync::atomic::AtomicU64; 5] = [const { std::sync::atomic::AtomicU64::new(0) }; 5];

/// Waits for landings given up with the line empty ([`relay_wait`]), since
/// the start.
static RELAY_IDLE_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The completed prefix retires in submission order across physical queues.
fn landable(fences: impl IntoIterator<Item = u64>, completed: u64) -> usize {
    fences.into_iter().take_while(|&value| fence_reached(completed, value)).count()
}

/// For one plan of copies in the card's memory, with [`relay`]: `flags`
/// holds, for every piece of every range of the plan, the copy, the
/// piece's number in the copy and whether the compare flagged it there (or
/// did not run). The pieces to fetch, under whichever range, in order: all
/// of them flagged under any. Two ranges of a plan may hold parts of the same
/// 64 KiB piece; the compare hashes the whole piece for each and stores
/// the hash, so the second of them may find it stored already and not
/// flag it.
#[cfg(test)]
fn flagged_pieces(flags: &[(usize, u32, bool)]) -> Vec<(usize, u32)> {
    let mut pieces: Vec<(usize, u32)> = flags.iter().filter(|f| f.2).map(|f| (f.0, f.1)).collect();
    pieces.sort_unstable();
    pieces.dedup();
    pieces
}

struct FlaggedSpan {
    copy: usize,
    id: u64,
    first: u32,
    pieces: u32,
    at: u32,
    compared: bool,
}

fn collect_flagged_range(
    out: &mut Vec<(usize, u32)>,
    span: FlaggedSpan,
    differs: &[u32],
    suspects: Option<&torn::Suspects>,
) {
    if !span.compared {
        out.extend((0..span.pieces).map(|p| (span.copy, span.first + p)));
        return;
    }
    let start = span.at as usize;
    let count = span.pieces as usize;
    if start + count <= differs.len() {
        let slice = &differs[start..start + count];
        match suspects.filter(|s| !s.is_empty()) {
            None => {
                for (p, &d) in slice.iter().enumerate() {
                    if torn::flagged(d) {
                        out.push((span.copy, span.first + p as u32));
                    }
                }
            }
            Some(s) => {
                for (p, &d) in slice.iter().enumerate() {
                    if s.wanted((span.id, span.first + p as u32), torn::flagged(d)) {
                        out.push((span.copy, span.first + p as u32));
                    }
                }
            }
        }
        return;
    }
    for p in 0..span.pieces {
        let flagged = differs.get((span.at + p) as usize).is_none_or(|&d| torn::flagged(d));
        let wanted = suspects.map_or(flagged, |s| s.wanted((span.id, span.first + p), flagged));
        if wanted {
            out.push((span.copy, span.first + p));
        }
    }
}

fn flagged_in_range(fetched: &[(usize, u32)], copy: usize, first: u32, pieces: u32) -> &[(usize, u32)] {
    if fetched.is_empty() || pieces == 0 {
        return &[];
    }
    let end = first.saturating_add(pieces);
    let lo = fetched.partition_point(|&(c, p)| c < copy || (c == copy && p < first));
    let mut hi = lo;
    while hi < fetched.len() && fetched[hi].0 == copy && fetched[hi].1 < end {
        hi += 1;
    }
    &fetched[lo..hi]
}

#[cfg(test)]
mod relay_tests {
    use super::{flagged_pieces, landable};

    #[test]
    fn flights_land_in_the_order_they_were_sent() {
        let line = [5, 6];
        assert_eq!(landable(line, 4), 0);
        assert_eq!(landable(line, 5), 1);
        assert_eq!(landable(line, 6), 2);
        assert_eq!(landable(line, u64::MAX), 0);
        assert_eq!(landable([], 3), 0);
    }

    /// A piece flagged under one range of a plan is fetched under every
    /// range that holds a part of it; pieces of other copies are not.
    #[test]
    fn a_piece_flagged_under_one_range_is_fetched_under_all() {
        let (a, b) = (0x1000usize, 0x2000usize);
        // Copy a: piece 3 under two ranges, flagged under the first only;
        // piece 4 not flagged; copy b: piece 3 not flagged, piece 9 flagged.
        let flags = [(a, 3, true), (a, 4, false), (a, 3, false), (b, 3, false), (b, 9, true)];
        let fetch = flagged_pieces(&flags);
        assert!(fetch.contains(&(a, 3)));
        assert!(!fetch.contains(&(a, 4)));
        assert!(!fetch.contains(&(b, 3)));
        assert!(fetch.contains(&(b, 9)));
        assert_eq!(fetch.len(), 2);
    }

    #[test]
    fn collect_flagged_range_and_slice_lookup_match_flagged_pieces() {
        let (a, b) = (0x1000usize, 0x2000usize);
        let differs = [0u32, 1, 0, 3, 2, 1, 0];
        let mut collected = Vec::new();
        super::collect_flagged_range(
            &mut collected,
            super::FlaggedSpan { copy: a, id: 1, first: 10, pieces: 4, at: 0, compared: true },
            &differs,
            None,
        );
        super::collect_flagged_range(
            &mut collected,
            super::FlaggedSpan { copy: a, id: 1, first: 11, pieces: 3, at: 4, compared: true },
            &differs,
            None,
        );
        super::collect_flagged_range(
            &mut collected,
            super::FlaggedSpan { copy: b, id: 2, first: 0, pieces: 2, at: 99, compared: false },
            &differs,
            None,
        );
        collected.sort_unstable();
        collected.dedup();
        assert_eq!(collected, vec![(a, 11), (a, 12), (a, 13), (b, 0), (b, 1)]);
        assert_eq!(super::flagged_in_range(&collected, a, 10, 3), &[(a, 11), (a, 12)]);
        assert_eq!(super::flagged_in_range(&collected, a, 14, 5), &[]);
        assert_eq!(super::flagged_in_range(&collected, b, 0, 2), &[(b, 0), (b, 1)]);
    }
}

/// The most host lists in the air before the flights are settled
/// (`VICTORY_LATE_WAIT_LISTS`, 256; `=128` is the value before: with the
/// relay it stopped the submitting thread twice a frame for 92-103 ms in
/// all while the card stood idle 64-113 ms a frame, runs 158, 159 and 162;
/// 32 settled the flights three times a
/// frame in run 92 and 64 still 1.3-1.7 times in run 99, with 12,919 tables
/// asked and none refused; watch "tables asked, N refused"): their dynamic
/// descriptor slots, upload
/// memory and scratch chunks are held until then, and a frame's lists held
/// all at once ran the slots out before (run 45).
fn late_most() -> usize {
    static MOST: OnceLock<usize> = OnceLock::new();
    *MOST.get_or_init(|| {
        std::env::var("VICTORY_LATE_WAIT_LISTS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(256).max(1)
    })
}

/// Per host copy, the ranges a submission's shaders may write, as declared
/// (address, end).
type Declared = (std::sync::Arc<crate::shadow::Shadow>, Vec<(usize, usize)>);

/// What [`Host::submit`] hands back for a submission it sent and did not
/// wait for.
struct Sent {
    /// Its number among the submissions started.
    number: u64,
    point: Option<pandora_async_compute::Point>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// What was taken off it to be done on the card.
    own: Option<card_steps::Taken>,
    /// Title-memory ranges written when its shader textures are copied back.
    texture_back_ranges: Vec<(usize, usize)>,
}

/// Record a packed snapshot in its original sparse destination.
///
/// SAFETY: the list is open, the ranges fit the destination and the packed
/// upload, and both buffers stay live through the submission's fence.
unsafe fn record_private_ranges(list: &ID3D12GraphicsCommandList, destination: &ID3D12Resource,
    upload: &ID3D12Resource, ranges: &[(usize, usize)]) {
    let mut offset = 0;
    for &(a, b) in ranges {
        let len = (b - a) as u64;
        // SAFETY: the caller holds the buffers and guarantees the ranges fit.
        unsafe { gpu_command!(list, Copy, CopyBufferRegion(destination, a as u64, upload, offset, len)) };
        offset += len;
    }
}

/// What [`Host::submit`] took for copies in the card's memory, for
/// [`Host::card_record`].
struct CardTake {
    declared: Vec<Declared>,
    looked: Vec<crate::picked::Range>,
    sent_as: u64,
    dirty: Vec<(std::sync::Arc<crate::shadow::Shadow>, std::sync::Arc<Vec<(usize, usize)>>)>,
    own: Option<send::Own>,
}

struct Flight {
    number: u64,
    /// The value signalled on the host's fence behind it.
    fence: u64,
    lists: Vec<crate::list::Detached>,
    order: Vec<usize>,
    card: Option<CardPlan>,
    back: Vec<Declared>,
    /// The list of ours that ran ahead of them ([`card_steps`]).
    own: Option<card_steps::Taken>,
    texture_back_ranges: Vec<(usize, usize)>,
}

struct Line {
    line: Vec<Flight>,
    /// The title memory the flights' shaders and texture readbacks may write
    /// (address, end), in order and joined.
    written: Vec<(usize, usize)>,
    /// `written`, with big card copies' parts only where written lately
    /// ([`lazy::narrow`]; empty when that is off): what steps wait for.
    narrow: Vec<(usize, usize)>,
    /// Host lists in the flights.
    lists: usize,
    /// The value signalled on the host's fence behind the last flight.
    target: u64,
    /// A settle has taken the line and is not done: a signal still goes
    /// behind it.
    settling: bool,
    /// Something was settled away from a queue's own calls: the helper
    /// thread looks at what queues hold.
    poke: bool,
    /// Host lists of settled flights, reset and given back outside the
    /// submission lock ([`land`]: a settle may run under a caller's own
    /// locks).
    landed: Vec<(Vec<crate::list::Detached>, Vec<usize>)>,
    /// With [`card_steps`]: what the flights being landed write.
    landing: Vec<card_steps::Writer>,
    /// With [`relay`]: things of the line landed so far, and how many the
    /// landing under way took ([`settle_unlocked`]).
    landed_items: u64,
    taking: u64,
}

impl Line {
    const fn new() -> Self {
        Self {
            line: Vec::new(),
            written: Vec::new(),
            narrow: Vec::new(),
            lists: 0,
            target: 0,
            settling: false,
            poke: false,
            landed: Vec::new(),
            landing: Vec::new(),
            landed_items: 0,
            taking: 0,
        }
    }

    fn readback_pending(&self, at: usize, len: usize) -> bool {
        touches(&self.written, at, at.saturating_add(len))
    }
}

// SAFETY: D3D12 objects (free-threaded) and host lists nothing records
// into; touched under the lock.
unsafe impl Send for Line {}

static LINE: Mutex<Line> = Mutex::new(Line::new());
/// Told when a flight joins [`LINE`] or it is poked.
static LINE_MOVED: std::sync::Condvar = std::sync::Condvar::new();

fn line() -> std::sync::MutexGuard<'static, Line> {
    LINE.lock().unwrap_or_else(|e| e.into_inner())
}

impl Line {
    /// What steps of a submission wait for (or are done on the card for):
    /// `written`, or with [`lazy::narrow`] its narrowed form.
    fn blocking(&self) -> &Vec<(usize, usize)> {
        if lazy::narrow() { &self.narrow } else { &self.written }
    }

    /// A flight's declared writes and texture read-backs join `written` (and
    /// `narrow`).
    fn joined(&mut self, back: &[Declared], textures: &[(usize, usize)]) {
        join_ranges(&mut self.written, back.iter().flat_map(|(_, r)| r.iter().copied()).chain(textures.iter().copied()));
        if lazy::narrow() {
            let mut more: Vec<(usize, usize)> = textures.to_vec();
            for (shadow, ranges) in back {
                if lazy::on(shadow) {
                    for &(from, to) in ranges {
                        lazy::hot_within(shadow, from, to, &mut more);
                    }
                } else {
                    more.extend(ranges.iter().copied());
                }
            }
            join_ranges(&mut self.narrow, more);
        }
    }
}

/// Why flights were settled ([`LATE_STATS`]' places from 2 on).
pub(crate) const WHY_SYNC: usize = 2;
const WHY_CARD_DONE: usize = 3;
const WHY_VALUE: usize = 4;
const WHY_STALE: usize = 5;
const WHY_READ: usize = 6;
const WHY_MOST: usize = 8;
const WHY_FENCE: usize = 10;

/// Since the last frame-rate line: submissions sent without a wait;
/// settles; settles by reason ([`WHY_SYNC`]..); flights settled;
/// microseconds settles waited for the card; value waits met by a flight's
/// bottom-of-pipe write; fence signals set behind flights.
/// Then: the settles for title memory read, by what read it (a buffer
/// copy, a fill of upload memory, a texture); page remaps that waited for
/// flights which may write the pages ([`land_before_remap`]).
static LATE_STATS: [std::sync::atomic::AtomicU64; 19] = [const { std::sync::atomic::AtomicU64::new(0) }; 19];

/// Since the last frame-rate line: the microseconds settles waited for the
/// card, by why they settled (the `WHY_` places).
static LATE_WAITED: [std::sync::atomic::AtomicU64; 11] = [const { std::sync::atomic::AtomicU64::new(0) }; 11];

/// The kinds of read that make a submission wait for the card ([`READ_WAITED`]): the places
/// a `WHY_READ` settle can come from, in the order [`late_blocked`] tries them.
const READ_BUFFER_COPY: usize = 0;
const READ_COPY_PLACED: usize = 1;
const READ_FILL: usize = 2;
const READ_TEXTURE: usize = 3;
const READ_PLANE: usize = 4;
const READ_KINDS: [&str; 5] = [
    "a buffer copy's memory",
    "a buffer copy at its place",
    "a fill of upload memory",
    "a texture's memory",
    "a movie plane",
];

/// Since the last frame-rate line: microseconds of `title memory read` waits, by what was read.
///
/// `LATE_STATS[13..]` counts how often each kind blocks a submission —about once a frame —while the wait they cause
/// is 226-249 ms a frame, so the count says nothing about which kind owns the time. This does.
static READ_WAITED: [std::sync::atomic::AtomicU64; READ_KINDS.len()] =
    [const { std::sync::atomic::AtomicU64::new(0) }; READ_KINDS.len()];

thread_local! {
    /// Which kind of read the next `WHY_READ` settle is for; set by [`late_blocked`].
    static READ_KIND: std::cell::Cell<usize> = const { std::cell::Cell::new(usize::MAX) };
}

/// Whether `[from, to)` touches one of `ranges` (in order, joined).
fn touches(ranges: &[(usize, usize)], from: usize, to: usize) -> bool {
    if from >= to {
        return false;
    }
    let at = ranges.partition_point(|r| r.1 <= from);
    ranges.get(at).is_some_and(|r| r.0 < to)
}

/// `ranges` with `more`, in order, joined where they overlap or touch.
fn join_ranges(ranges: &mut Vec<(usize, usize)>, more: impl IntoIterator<Item = (usize, usize)>) {
    let old_len = ranges.len();
    ranges.extend(more.into_iter().filter(|r| r.0 < r.1));
    if ranges.len() == old_len {
        return;
    }
    ranges.sort_unstable();
    let mut kept = 0;
    for index in 0..ranges.len() {
        let (from, to) = ranges[index];
        if kept > 0 && from <= ranges[kept - 1].1 {
            ranges[kept - 1].1 = ranges[kept - 1].1.max(to);
        } else {
            ranges[kept] = (from, to);
            kept += 1;
        }
    }
    ranges.truncate(kept);
}

/// Whether anything is in the air.
fn flying() -> bool {
    if !late() {
        return false;
    }
    let line = line();
    // (With the relay: also while flights are being landed.)
    line.settling || !line.line.is_empty()
}

/// With flights in the air ([`late`]): why `runs` cannot be prepared
/// before they are settled, if so. Preparing reads title memory on the
/// CPU (the title's buffer copies, fills of upload memory, textures) and
/// runs steps of ours that may read or write it anywhere; what the
/// flights' shaders write is not there yet.
fn late_blocked(runs: &[&HostList]) -> Option<usize> {
    let (written, copies) = {
        let line = line();
        if line.blocking().is_empty() {
            return None;
        }
        (line.blocking().clone(), card_steps::copies(&line))
    };
    blocked_by(&written, runs, true).or_else(|| card_steps::copied_read(&copies, runs).then_some(WHY_READ))
}

/// Whether a small fill of upload memory, or copy of a title buffer, goes on without waiting for
/// flights when the title itself wrote the memory since they were given it
/// (`VICTORY_FILL_TITLE=1`; off by default).
///
/// The title's 174 MB heap is declared written as a whole (a root view has
/// no size), and the title keeps a ring of constants in it: one fill of 480
/// bytes a frame, at a new place each time, waited for every flight's
/// copy-back, some 30 ms of a 130 ms frame (run blame1: 38 of the 40 waits
/// named). The title writes those bytes just before the draw that reads
/// them, which takes the block's guard off ([`crate::watch::written_since_taken`]).
///
/// Or no shader's write went into that page in the last 600 frames
/// ([`crate::watch::landed_lately`]): the first alone left two thirds of
/// the wait, for constants at the end of a 64 KiB page that the title wrote
/// before the page was taken.
///
/// What can go wrong: a constant a flight's shader really writes, in a
/// block that the title (or an earlier flight's copy-back) also wrote, or
/// for the first time, is read as it was before that flight.
fn fill_is_titles(src: usize, len: usize) -> bool {
    const SMALL: usize = 64 << 10;
    static ON: OnceLock<bool> = OnceLock::new();
    let on = *ON.get_or_init(|| std::env::var_os("VICTORY_FILL_TITLE").is_some_and(|v| v == "1"));
    on && len <= SMALL && (crate::watch::written_since_taken(src, len) || !crate::watch::landed_lately(src, len, 600))
}

/// Diagnostics: the waits for flights, by what waited, why it was not done
/// on the card ([`card_steps`]), its bytes, and the declared write it lies
/// in (start, bytes).
#[cfg(feature = "diagnostics")]
type Blamed = (&'static str, &'static str, usize, usize, usize);
/// How often and how long, and the address the last one read.
#[cfg(feature = "diagnostics")]
static BLAME: Mutex<Option<std::collections::HashMap<Blamed, (u64, u64, usize)>>> = Mutex::new(None);
/// What the wait that comes next is for, and why not on the card.
#[cfg(feature = "diagnostics")]
static BLAMED: Mutex<(Option<(Blamed, usize)>, &'static str)> = Mutex::new((None, ""));

/// Diagnostics: shader writes declared over a megabyte or more: the range
/// (from, to) and what declares it ([`wide_write`]): how often, and its
/// shaders.
#[cfg(feature = "diagnostics")]
static WIDE_WRITES: Mutex<Option<std::collections::HashMap<(usize, usize, usize), (u64, String)>>> = Mutex::new(None);

/// Diagnostics: a draw or dispatch declares that it writes `len` bytes at
/// `address`, through a root view of `pipeline`, a view in a table (0) or a
/// raw address (1).
#[cfg(feature = "diagnostics")]
pub(crate) fn wide_write(address: u64, len: u64, pipeline: usize) {
    if len < 1 << 20 {
        return;
    }
    let mut all = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner());
    let e = all
        .get_or_insert_with(Default::default)
        .entry((address as usize, (address + len) as usize, pipeline))
        .or_insert_with(|| {
            let shaders = match pipeline {
                0 => "a view in a table".into(),
                1 => "a raw address".into(),
                p => crate::pipeline::host_pipeline(p as crate::object::This).map_or_else(String::new, |p| {
                    p.stages.iter().map(|s| s.shader.hash.to_string()).collect::<Vec<_>>().join("+")
                }),
            };
            (0, shaders)
        });
    e.0 += 1;
}

#[cfg(feature = "diagnostics")]
fn blame(kind: &'static str, written: &[(usize, usize)], at: usize, len: usize) {
    let i = written.partition_point(|r| r.1 <= at);
    let (from, to) = written.get(i).copied().unwrap_or((0, 0));
    let mut blamed = BLAMED.lock().unwrap_or_else(|e| e.into_inner());
    let why = blamed.1;
    blamed.0 = Some(((kind, why, len, from, to - from), at));
}

/// Why [`card_steps`] left the submission to the wait that comes next.
#[cfg(feature = "diagnostics")]
fn refused(why: &'static str) {
    *BLAMED.lock().unwrap_or_else(|e| e.into_inner()) = (None, why);
}

/// The wait for what [`blame`] last named, or a wait of another reason than
/// title memory read, took `us`.
#[cfg(feature = "diagnostics")]
fn blamed(why: usize, us: u64) {
    let (named, refused) = std::mem::take(&mut *BLAMED.lock().unwrap_or_else(|e| e.into_inner()));
    let (key, at) = match (why, named) {
        (WHY_READ | WHY_STALE, Some(named)) => named,
        (WHY_READ, None) => (("a host copy of what a copy done on the card wrote", refused, 0, 0, 0), 0),
        _ => {
            let kind = match why {
                WHY_SYNC => "a synchronous submission, a present or the sweep",
                WHY_VALUE => "a memory value",
                WHY_STALE => "title memory changed under shader writes",
                WHY_MOST => "lists in the air",
                WHY_FENCE => "a blocking fence wait",
                _ => "another reason",
            };
            ((kind, "", 0, 0, 0), 0)
        }
    };
    let mut all = BLAME.lock().unwrap_or_else(|e| e.into_inner());
    let e = all.get_or_insert_with(Default::default).entry(key).or_default();
    *e = (e.0 + 1, e.1 + us, at);
}

/// For the frame-rate line: the five that waited longest.
#[cfg(feature = "diagnostics")]
fn log_blame(frames: f64) {
    let all = BLAME.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let wide = WIDE_WRITES.lock().unwrap_or_else(|e| e.into_inner()).take().unwrap_or_default();
    let mut all: Vec<_> = all.into_iter().collect();
    all.sort_unstable_by_key(|(_, (_, us, _))| std::cmp::Reverse(*us));
    for ((kind, why, len, from, size), (n, us, at)) in all.into_iter().take(5) {
        // The passes that declare it written, the ones that do so most.
        let mut passes: std::collections::BTreeMap<&str, u64> = std::collections::BTreeMap::new();
        for ((a, b, _), (n, shaders)) in &wide {
            if *a < at + len && at < *b {
                *passes.entry(shaders).or_default() += n;
            }
        }
        let mut passes: Vec<(&str, u64)> = passes.into_iter().collect();
        passes.sort_unstable_by_key(|p| std::cmp::Reverse(p.1));
        let passes: Vec<String> =
            passes.into_iter().take(5).map(|(shaders, n)| format!("{shaders} {:.1}x", n as f64 / frames)).collect();
        tracing::info!(
            "waited for flights, per frame: {:.1} ms in {:.2} waits for {kind} +{len:#x} (last at {at:#x}), in shader writes declared \
             over {from:#x}+{size:#x} (declared per frame over a megabyte or more there, by shader: {}){}{why}",
            us as f64 / 1e3 / frames,
            n as f64 / frames,
            passes.join(", "),
            match (why.is_empty(), kind) {
                (true, _) => "",
                (_, "title memory changed under shader writes") => "; not put in under them: ",
                _ => "; not done on the card: ",
            },
        );
    }
}

/// Whether flights that write `written` stop a read of `len` bytes at `src`.
fn read_blocked(written: &[(usize, usize)], src: usize, len: usize) -> bool {
    touches(written, src, src + len) && !fill_is_titles(src, len)
}

/// Whether they stop a title buffer copy, and if so whether by its source.
fn copy_blocked(written: &[(usize, usize)], dst: usize, src: usize, len: usize) -> Option<bool> {
    let read = read_blocked(written, src, len);
    (read || touches(written, dst, dst + len)).then_some(read)
}

/// [`late_blocked`] against `written`, the title memory flights' shaders
/// may write (in order, joined); `count` whether the kind of read is
/// counted for the frame line.
fn blocked_by(written: &[(usize, usize)], runs: &[&HostList], count: bool) -> Option<usize> {
    blocked_with(written, runs, count, true)
}

/// [`blocked_by`], with fills of upload memory looked at or not.
fn blocked_with(written: &[(usize, usize)], runs: &[&HostList], count: bool, fills: bool) -> Option<usize> {
    if written.is_empty() {
        return None;
    }
    // Destinations of copies at their place, if a step reads them.
    let mut placed: Vec<(usize, usize)> = Vec::new();
    let forwards = place::forwards(written, runs);
    for (n, list) in runs.iter().enumerate() {
        for (i, step) in list.deferred().copies.iter().enumerate() {
            match step {
                &Step::Copy(dst, src, len) => {
                    if let Some(_read) = copy_blocked(written, dst, src, len) {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            if _read {
                                blame("a buffer copy's source", written, src, len);
                            } else {
                                blame("a buffer copy's destination", written, dst, len);
                            }
                        }
                            READ_KIND.with(|k| k.set(READ_BUFFER_COPY));
                        return Some(WHY_READ);
                    }
                }
                &Step::Fill(_, src, len, _) => {
                    if fills && read_blocked(written, src, len) && !place::forwarded(&forwards, n, i) {
                        if count {
                            LATE_STATS[16].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a fill of upload memory", written, src, len);
                        }
                            READ_KIND.with(|k| k.set(READ_FILL));
                        return Some(WHY_READ);
                    }
                }
                Step::Texture(staging) => {
                    let (at, len) = staging.memory();
                    if touches(written, at, at + len) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a texture", written, at, len);
                        }
                            READ_KIND.with(|k| k.set(READ_TEXTURE));
                        return Some(WHY_READ);
                    }
                }
                &Step::Plane((at, len), _) => {
                    if touches(written, at, at.saturating_add(len)) {
                        if count {
                            LATE_STATS[17].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a movie plane", written, at, len);
                        }
                            READ_KIND.with(|k| k.set(READ_PLANE));
                        return Some(WHY_READ);
                    }
                }
                Step::Placed(p) => match p.waits(written) {
                    place::Waits::No => {}
                    place::Waits::ForReaders => placed.push((p.dst, p.dst + p.len)),
                    place::Waits::Yes => {
                        if count {
                            LATE_STATS[15].fetch_add(1, Ordering::Relaxed);
                            #[cfg(feature = "diagnostics")]
                            blame("a buffer copy at its place", written, p.src, p.len);
                        }
                            READ_KIND.with(|k| k.set(READ_COPY_PLACED));
                        return Some(WHY_READ);
                    }
                },
                Step::Host(..) => {}
            }
        }
    }
    (!placed.is_empty() && place::read_by(runs, placed, &forwards)).then_some(WHY_READ)
}

static GPU_FENCES: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Enable GPU-only completion after verifying the title's CPU read boundaries.
pub fn readback_guards_installed() {
    GPU_FENCES.store(true, Ordering::Release);
}

pub(crate) fn gpu_fences() -> bool {
    GPU_FENCES.load(Ordering::Acquire) && relay()
}

/// CPU consumers of GPU-written title memory. The aged paths normally find
/// their slot already landed. An immediate read may legitimately need it now.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ReadbackReader {
    Visibility,
    Postbuild,
    Rotating,
    Immediate,
}

/// Check the exact bytes admitted by the title's read boundary. The relay
/// makes completed slots visible as it goes. If it missed an age deadline,
/// wait for just the conflicting ranges before giving the caller its data.
pub fn check_readback(at: usize, len: usize, reader: ReadbackReader) {
    if at == 0 || len == 0 || !gpu_fences() {
        return;
    }
    let cpu = crate::pandora_unified::cpu_address(at as u64) as usize;
    let gpu = crate::pandora_unified::gpu_address(at as u64) as usize;
    let pending = |line: &Line| line.readback_pending(cpu, len) || (gpu != cpu && line.readback_pending(gpu, len));
    let mut line = line();
    if !pending(&line) {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let _waiting = match reader {
        ReadbackReader::Immediate => crate::copystat::SubmitStage::ReadbackImmediate.measure(),
        _ => {
            tracing::warn!(?reader, len, frame = crate::queue::presented(), "an aged readback slot reached its CPU reader before landing");
            crate::copystat::SubmitStage::ReadbackAgeMiss.measure()
        }
    };
    let waits = if reader == ReadbackReader::Immediate { &READBACK_IMMEDIATE } else { &READBACK_AGE_MISSES };
    waits.fetch_add(1, Ordering::Relaxed);
    let _span = crate::timeline::span("CPU reader waiting for its readback landing");
    while pending(&line) {
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
}

static READBACK_AGE_MISSES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static READBACK_IMMEDIATE: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

fn readback_waits_line() {
    if GPU_FENCES.load(Ordering::Acquire) {
        let aged = READBACK_AGE_MISSES.swap(0, Ordering::Relaxed);
        let immediate = READBACK_IMMEDIATE.swap(0, Ordering::Relaxed);
        tracing::info!(aged, immediate, "CPU readback waits since the previous frame meter");
    }
}

/// The visibility harvest's Map receiver is a console buffer.
pub fn check_readback_buffer(resource: usize, len: usize, reader: ReadbackReader) {
    let resource = resource as crate::object::This;
    if gpu_fences() && crate::resource::is_resource(resource)
        && let Some((at, capacity)) = crate::resource::buffer_bytes(resource)
    {
        check_readback(at as usize, len.min(capacity as usize), reader);
    }
}

/// Count tile mapping as a host pass when GPU timing is enabled.
pub(crate) fn tiles_mapped_on(_queue: &ID3D12CommandQueue) {
    #[cfg(feature = "gpu-profiling")]
    crate::pandora_gpupasses::tile_mapping(_queue);
}

pub(crate) struct TileMappingQueue<'a> {
    host: &'a Host,
    submitted: std::sync::MutexGuard<'a, u64>,
    #[cfg(feature = "diagnostics")]
    _held: crate::copystat::SubmitStageTimer,
}

impl TileMappingQueue<'_> {
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.host.queue
    }

    /// Keep the reserved resource and its old and new heaps alive until
    /// the page-table writes have run, even if the title releases it next.
    pub(crate) fn finish(&mut self) {
        let host = self.host;
        *self.submitted += 1;
        let value = *self.submitted;
        // SAFETY: this guard owns the submission fence value and event.
        if let Err(error) = pandora_async_compute::direct_signal(host, value) {
            fail(format_args!("TR tile mapping fence failed: {error}"));
        }
        // SAFETY: the guard owns the submission event throughout the wait.
        unsafe { pandora_async_compute::wait_flight(host, value, host.event, "TR tile mapping") };
        // SAFETY: a plain query on a live device.
        if let Err(error) = unsafe { host.device.GetDeviceRemovedReason() } {
            fail(format_args!("TR tile mapping failed: {error}"));
        }
    }
}

impl Host {
    /// Take this before the title's memory-remapping lock: submission may
    /// read title memory while it holds the submission lock.
    pub(crate) fn tile_mapping_queue(&self) -> TileMappingQueue<'_> {
        let submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        let _held = crate::copystat::SubmitStage::TileMapping.measure();
        pandora_async_compute::before_direct_access(self);
        TileMappingQueue {
            host: self,
            submitted,
            #[cfg(feature = "diagnostics")]
            _held,
        }
    }
}

/// Settles the flights in the air, if any ([`Host::settle`]), for reason
/// `why` (one of the `WHY_` places). Not from inside a submission.
#[track_caller]
pub(crate) fn settle_now(why: usize) {
    if !late() {
        return;
    }
    let Some(host) = host() else {
        return;
    };
    if relay() && settle_unlocked() {
        let mark = relay_mark();
        relay_wait(why, |line| line.landed_items >= mark);
        return;
    }
    let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    host.settle(&mut submitted, why);
}

fn relay_mark() -> u64 {
    let line = line();
    line.landed_items + line.taking + line.line.len() as u64
}

/// `VICTORY_SETTLE_UNLOCKED=1` (off by default), with [`relay`]: a
/// [`settle_now`] waits until what was in the line when it was called has
/// landed, without the submission lock, so the submitting thread goes on
/// meanwhile. Under the lock it waited for the line to empty, and for the
/// submissions of other threads that held the lock first; the title cannot
/// count on those being done anyway, as nothing orders them before the
/// present or fence wait that settles.
fn settle_unlocked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SETTLE_UNLOCKED").is_some_and(|v| v == "1"))
}

/// Whether flights that may write pages land before the pages are remapped
/// ([`land_before_remap`]; `VICTORY_LAND_BEFORE_REMAP=0` leaves it out, as
/// before it was there: the remap is made at once and such a flight lands
/// behind it). On by default, as in the fork it comes from; not run in the
/// game here, so the switch is there to tell what it changes.
fn lands_before_remap() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LAND_BEFORE_REMAP").is_none_or(|v| v != "0"))
}

/// Title memory `[address, address + len)` is about to show other physical
/// pages: a queue's page-mapping copy, which the console runs behind the
/// work sent before it. Flights in the air ([`late`]) whose shaders may
/// write that memory land first, so that what they wrote goes to the pages
/// it was written to; landed after the remap, it went to the pages mapped
/// in their place (another resource's, which the title shows at other
/// addresses too). `VICTORY_LAND_BEFORE_REMAP=0` turns it off
/// ([`lands_before_remap`]).
///
/// Ported from Steenax6/VIctory-NVID 20315a5. From a thread of the title's
/// that holds none of our locks, as [`settle_for_fence`] is called; never
/// from the thread that lands flights, which it waits for.
pub(crate) fn land_before_remap(address: u64, len: u64) {
    if !late() || len == 0 || !lands_before_remap() {
        return;
    }
    let (from, to) = (address as usize, address.saturating_add(len) as usize);
    let conflicts = |line: &Line| touches(&line.written, from, to);
    let pending = {
        let line = line();
        if relay() {
            // The relay keeps written ranges for both queued work and the
            // prefix it is landing until the prefix has been published.
            let pending = conflicts(&line);
            #[cfg(feature = "diagnostics")]
            if line.settling && !pending {
                crate::pandora_unified::site("remap passed unrelated landing", 0, len);
            }
            pending
        } else {
            line.settling || touches(&line.written, from, to)
        }
    };
    if !pending {
        return;
    }
    LATE_STATS[18].fetch_add(1, Ordering::Relaxed);
    if relay() {
        // Only until the flights that may write there have landed (the
        // thread that lands them works `written` out anew from those still
        // in the air).
        relay_wait(WHY_SYNC, |line| !conflicts(line));
    } else {
        settle_now(WHY_SYNC);
    }
}

/// [`settle_now`] at a present, and for a fence the title blocks on.
#[track_caller]
pub(crate) fn settle_for_present() {
    settle_now(WHY_SYNC);
}
#[track_caller]
pub(crate) fn settle_for_fence() {
    settle_now(WHY_FENCE);
}

/// Resets the host lists of settled flights and keeps them for reuse, as
/// a queue does for the lists it ran (`crate::list::recycle`).
fn land() {
    let landed: Vec<_> = {
        let mut line = line();
        let n = line.landed.len().saturating_sub(bury_lag() as usize);
        line.landed.drain(..n).collect()
    };
    for (lists, order) in landed {
        crate::list::recycle(lists, &order);
    }
}

#[cfg(test)]
#[test]
fn host_fence_completion_rejects_removed_device() {
    assert!(!fence_reached(u64::MAX, 1));
    assert!(!fence_reached(6, 7));
    assert!(fence_reached(7, 7));
    assert!(fence_reached(8, 7));
}

#[cfg(test)]
#[test]
fn a_lost_device_is_named_not_its_fence_value() {
    let lost = fence_short("relay", u64::MAX, 312_701);
    assert!(lost.starts_with("relay: the device was lost before fence value 312701"), "{lost}");
    assert!(!lost.contains("18446744073709551615"), "{lost}");
    assert_eq!(fence_short("relay", 6, 7), "relay: fence 6 did not reach 7");
}

/// Whether a fence's completed value shows `target` run. `u64::MAX` is not
/// a value the card reaches: it is what `GetCompletedValue` answers when the
/// device is gone.
fn fence_reached(completed: u64, target: u64) -> bool {
    completed != u64::MAX && completed >= target
}

/// What [`wait_host_fence`] says when `target` was not reached. A lost
/// device is named as such: its fences all read `u64::MAX`, and printed as
/// a value (`fence 18446744073709551615 did not reach 312701`) it read as
/// an underflow of ours (#972). Why it was lost, hung or reset, is not asked
/// here: [`fail`] adds the device's removal reason to the same line
/// (`; device removed: ... (0x887A0006)`).
fn fence_short(context: &str, completed: u64, target: u64) -> String {
    if completed == u64::MAX {
        format!("{context}: the device was lost before fence value {target} was reached (once it is, every fence reads u64::MAX)")
    } else {
        format!("{context}: fence {completed} did not reach {target}")
    }
}

/// Waits for `target` on `fence` and reports what went wrong instead of
/// carrying on: a failed wait used to fall through to the landing step with
/// nothing run, settling flights off an unsent fence value, and a lost
/// device (a completed value of `u64::MAX`) made every wait pass at once.
///
/// # Safety
///
/// `event` is the calling thread's own, never closed while it waits.
unsafe fn wait_host_fence(fence: &ID3D12Fence, target: u64, event: HANDLE, context: &str) {
    // SAFETY: the caller's fence and event, alive for the whole wait.
    if let Err(e) = unsafe { fence.SetEventOnCompletion(target, event) } {
        fail(format_args!(
            "{context}: SetEventOnCompletion({target}) failed: {e}"
        ));
    }
    #[cfg(feature = "diagnostics")]
    let waiting = std::time::Instant::now();
    #[cfg(feature = "diagnostics")]
    let trace = crate::cpu_frame::span(crate::cpu_frame::Event::GpuWait, event.0 as u64, target);
    // SAFETY: the caller's event is now armed for this fence value.
    let status = unsafe { WaitForSingleObject(event, INFINITE) };
    #[cfg(feature = "diagnostics")]
    drop(trace);
    #[cfg(feature = "diagnostics")]
    crate::copystat::graphics_fence_wait(waiting.elapsed());
    if status != WAIT_OBJECT_0 {
        fail(format_args!("{context}: fence wait failed: {status:?}"));
    }
    let completed = unsafe { fence.GetCompletedValue() };
    if !fence_reached(completed, target) {
        fail(format_args!("{}", fence_short(context, completed, target)));
    }
}

/// The thread that settles the flights once the card has run them all
/// ([`late`]): without it a bottom-of-pipe write would reach the title only
/// at the next call that settles, and a title thread that polls such a
/// value while the submitting thread waits for that thread would never
/// see it.
fn late_helper() {
    crate::cores::keep_on_fast_cores("victory-late-wait");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        tracing::warn!("no event for the thread that settles submissions sent ahead");
        return;
    };
    loop {
        let target = {
            let mut line = line();
            loop {
                if line.poke || line.landed.len() > bury_lag() as usize {
                    line.poke = false;
                    break None;
                }
                // (With the relay the flights are another thread's.)
                if !relay() && !line.line.is_empty() && !line.settling {
                    break Some(line.target);
                }
                line = LINE_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
            }
        };
        let Some(target) = target else {
            let mut helping = crate::timeline::span("helper: landed lists reset and given back");
            land();
            helping.next("helper: looking at what queues hold");
            continue;
        };
        // The card first, without the submission lock: the submitting
        // thread prepares and sends meanwhile.
        #[cfg(feature = "diagnostics")]
        let _card = crate::timeline::card_wait(Some(target));
        // SAFETY: our fence and event.
        unsafe { pandora_async_compute::wait_through(host, target, event, "late helper") };
        {
            let mut submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            // Something newer went up meanwhile: the card is waited for
            // again, the submitting thread is not held up for it.
            if line().target != target {
                continue;
            }
            host.settle(&mut submitted, WHY_CARD_DONE);
        }
        land();
    }
}

/// Starts the threads of [`late`], once: the one that settles flights when
/// the card has run them and looks at what queues hold, and with [`relay`]
/// the one that lands flights.
fn late_threads() {
    static HELPER: std::sync::Once = std::sync::Once::new();
    HELPER.call_once(|| {
        if let Err(e) = std::thread::Builder::new().name("victory-late-wait".into()).spawn(late_helper) {
            tracing::warn!(error = %e, "no thread to settle submissions sent ahead: they are settled by the calls that follow");
        }
        tracing::info!(
            most = late_most(),
            "submissions are sent to the card without a wait for each (VICTORY_LATE_WAIT=1)"
        );
        if relay() {
            // Without it nothing would ever land.
            if let Err(e) = std::thread::Builder::new().name("victory-relay".into()).spawn(relay_worker) {
                fail(format_args!("no thread to land submissions sent ahead (VICTORY_RELAY=1): {e}"));
            }
            tracing::info!(
                exact = relay_exact(),
                "what shaders wrote is copied back by a thread of its own, beside the submitting thread (VICTORY_RELAY=1)"
            );
        }
    });
}

/// With [`relay`]: waits until `done` says so of the line, looked at each
/// time flights have landed. Counted as a settle for `why`, and its time
/// as waiting for the card. The caller may hold the submission lock: the
/// thread that lands flights never takes it.
#[track_caller]
fn relay_wait(why: usize, done: impl Fn(&Line) -> bool) {
    let mut line = line();
    if done(&line) {
        return;
    }
    LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
    LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
    let was_working = working(false);
    let waiting = std::time::Instant::now();
    let _waiting = crate::timeline::span(match why {
        WHY_SYNC => "waiting for landings: everything (a present, the sweep)",
        WHY_VALUE => "waiting for landings: a memory value",
        WHY_STALE => "waiting for landings: title memory changed under shader writes",
        WHY_READ => "waiting for landings: title memory read",
        WHY_MOST => "waiting for landings: lists in the air",
        WHY_FENCE => "waiting for landings: a blocking fence wait",
        _ => "waiting for landings: another reason",
    });
    while !done(&line) {
        // Nothing left to land: no landing would wake this again (a range
        // still pending that no flight in the line holds). The caller
        // falls back to its own settle.
        if line.line.is_empty() && !line.settling {
            static SAID: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
            RELAY_IDLE_WAITS.fetch_add(1, Ordering::Relaxed);
            if !SAID.swap(true, Ordering::Relaxed) {
                tracing::warn!(why, "a wait for landings found the line empty and its wait not met; given up (counted in idle waits)");
            }
            break;
        }
        line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
    }
    drop(line);
    stood(waiting);
    working(was_working);
    let us = waiting.elapsed().as_micros() as u64;
    #[cfg(feature = "diagnostics")]
    crate::pandora_unified::site(match why {
        WHY_SYNC => "relay wait for landing",
        WHY_VALUE => "relay wait for memory value",
        WHY_STALE => "relay wait for changed shadow",
        WHY_READ => "relay wait for CPU read",
        WHY_MOST => "relay wait for list limit",
        WHY_FENCE => "relay wait for title fence",
        _ => "relay wait for landing",
    }, us, 0);
    LATE_STATS[12].fetch_add(us, Ordering::Relaxed);
    LATE_WAITED[why.min(10)].fetch_add(us, Ordering::Relaxed);
    if why == WHY_READ {
        let kind = READ_KIND.with(std::cell::Cell::take);
        if kind < READ_KINDS.len() {
            READ_WAITED[kind].fetch_add(us, Ordering::Relaxed);
        }
    } else {
        READ_KIND.with(|k| k.set(usize::MAX));
    }
    SUBMISSION_US[1].fetch_add(us, Ordering::Relaxed);
    #[cfg(feature = "diagnostics")]
    blamed(why, us);
}

/// Fills of upload memory that wait only for flights, made beside the
/// submission (`VICTORY_TEAM_FAST=1`; off by default, and only with
/// [`relay_exact`] and [`relay_copy`]).
///
/// A submission whose only reads of memory flights may write are fills
/// waited on the submitting thread until those flights landed. Here the
/// submission is prepared without those fills and sent behind a wait on a
/// fence of ours; a thread of ours waits for the landings, makes the fills
/// and signals the fence. The card
/// still reads them only once made; the title's thread goes on. The
/// fetches that land flights go over the copy queue, not behind that wait.
///
/// What can go wrong: a fill takes the title's bytes as they are once the
/// flights landed, not as they were at the submission, so what the title
/// wrote there in between is read too (a view's constants a frame early).
mod beside {
    use super::*;
    use std::sync::atomic::AtomicU64;

    struct Job {
        fills: Vec<(usize, usize, usize)>,
        value: u64,
    }

    struct Beside {
        fence: ID3D12Fence,
        jobs: Mutex<std::sync::mpsc::Sender<Job>>,
        sent: AtomicU64,
    }

    struct Fence(ID3D12Fence);

    // SAFETY: D3D12 fences are free-threaded.
    unsafe impl Send for Beside {}
    // SAFETY: as above.
    unsafe impl Sync for Beside {}
    // SAFETY: as above.
    unsafe impl Send for Fence {}

    /// Jobs, fills, microseconds waited for landings.
    static STATS: [AtomicU64; 3] = [AtomicU64::new(0), AtomicU64::new(0), AtomicU64::new(0)];

    pub(super) fn on() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| relay_exact() && relay_copy() && std::env::var_os("VICTORY_TEAM_FAST").is_some_and(|v| v == "1"))
    }

    fn get(device: &ID3D12Device) -> Option<&'static Beside> {
        static BESIDE: OnceLock<Option<Beside>> = OnceLock::new();
        BESIDE
            .get_or_init(|| {
                // SAFETY: plain object creation.
                let fence: ID3D12Fence = match unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE) } {
                    Ok(fence) => fence,
                    Err(e) => {
                        tracing::warn!(error = %e, "no fence for fills beside submissions: they wait as before");
                        return None;
                    }
                };
                let (jobs, receiver) = std::sync::mpsc::channel::<Job>();
                let theirs = Fence(fence.clone());
                let spawned = std::thread::Builder::new().name("victory fills beside".into()).spawn(move || {
                    let fence = theirs;
                    for job in receiver {
                        made(&fence.0, job);
                    }
                });
                if let Err(e) = spawned {
                    tracing::warn!(error = %e, "no thread for fills beside submissions: they wait as before");
                    return None;
                }
                tracing::info!("fills of upload memory that wait for flights are made beside the submission (VICTORY_TEAM_FAST=1)");
                Some(Beside {
                    fence,
                    jobs: Mutex::new(jobs),
                    sent: AtomicU64::new(0),
                })
            })
            .as_ref()
    }

    fn made(fence: &ID3D12Fence, job: Job) {
        let waiting = std::time::Instant::now();
        let mut line = line();
        while job.fills.iter().any(|&(_, src, len)| read_blocked(&line.written, src, len)) {
            line = LINE_LANDED.wait(line).unwrap_or_else(|e| e.into_inner());
        }
        drop(line);
        let us = waiting.elapsed().as_micros() as u64;
        for &(dst, src, len) in &job.fills {
            upload_copy(dst as *mut u8, src as *const u8, len);
        }
        // SAFETY: our fence.
        if let Err(e) = unsafe { fence.Signal(job.value) } {
            fail(format_args!("fills made beside a submission could not be signalled ({e})"));
        }
        let jobs = STATS[0].fetch_add(1, Ordering::Relaxed) + 1;
        let fills = STATS[1].fetch_add(job.fills.len() as u64, Ordering::Relaxed) + job.fills.len() as u64;
        let waited = STATS[2].fetch_add(us, Ordering::Relaxed) + us;
        if jobs.is_power_of_two() || jobs.is_multiple_of(1000) {
            tracing::info!(
                submissions = jobs,
                fills,
                waited_ms = waited / 1000,
                last_ms = us / 1000,
                "fills made beside submissions"
            );
        }
    }

    /// The fill steps of `runs` (the list's address, the step) that only
    /// wait for flights, if nothing else read does; sorted.
    pub(super) fn steps(device: &ID3D12Device, runs: &[&HostList]) -> Option<Vec<(usize, usize)>> {
        if !on() || get(device).is_none() {
            return None;
        }
        let line = line();
        if card_steps::copied_read(&card_steps::copies(&line), runs) || blocked_with(&line.written, runs, false, false).is_some() {
            return None;
        }
        let mut steps = Vec::new();
        for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                if let &Step::Fill(_, src, len, _) = step
                    && read_blocked(&line.written, src, len)
                {
                    steps.push((std::ptr::from_ref::<HostList>(list) as usize, i));
                }
            }
        }
        drop(line);
        steps.sort_unstable();
        (!steps.is_empty()).then_some(steps)
    }

    pub(super) fn has(steps: &[(usize, usize)], list: &HostList, i: usize) -> bool {
        !steps.is_empty() && steps.binary_search(&(std::ptr::from_ref(list) as usize, i)).is_ok()
    }

    /// Hands the fills of `steps` to the thread and puts the wait for them
    /// on `queue`, ahead of the submission.
    pub(super) fn send(device: &ID3D12Device, queue: &ID3D12CommandQueue, runs: &[&HostList], steps: &[(usize, usize)]) {
        let Some(beside) = get(device) else {
            return;
        };
        let mut fills = Vec::with_capacity(steps.len());
        for list in runs {
            for (i, step) in list.deferred().copies.iter().enumerate() {
                if let &Step::Fill(dst, src, len, _) = step
                    && has(steps, list, i)
                {
                    fills.push((dst, src, len));
                }
            }
        }
        let value = beside.sent.fetch_add(1, Ordering::Relaxed) + 1;
        let jobs = beside.jobs.lock().unwrap_or_else(|e| e.into_inner());
        if jobs.send(Job { fills, value }).is_err() {
            fail(format_args!("the thread that makes fills beside submissions is gone"));
        }
        drop(jobs);
        // SAFETY: our fence and queue.
        if let Err(e) = unsafe { queue.Wait(&beside.fence, value) } {
            fail(format_args!("a submission could not wait for its fills made beside ({e})"));
        }
    }
}

/// What the thread that lands flights fetches card copies' pieces with
/// ([`relay`]): a list, a fence and an event of its own (the host's are
/// behind the submission lock), and the memory the pieces come down to.
struct RelayFetch {
    list: Prelude,
    /// With [`relay_copy`]: the card's copy queue, which `list` is for.
    queue: Option<ID3D12CommandQueue>,
    fence: ID3D12Fence,
    event: HANDLE,
    /// The last value signalled on `fence`.
    sent: u64,
    /// Buffer, mapping, bytes.
    buffer: Option<(ID3D12Resource, usize, u64)>,
    /// Last time this capacity was needed, not merely read from.
    buffer_large_at: u64,
    /// Pieces caught while a later flight was writing them.
    suspects: torn::Suspects,
    /// What earlier fetches brought of flights not landed yet.
    had: crate::land::Had,
}

fn relay_timing() -> bool {
    static ON: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os("VICTORY_RELAY_TIMING").is_some_and(|v| v == "1")
    });
    *ON
}

/// The thread that lands flights ([`relay`]): as soon as the card has run
/// the first flights of the line it takes them, with what follows them,
/// and does what they left to do ([`Host::relay_land`]); else it waits for
/// the card, or for a flight. It takes neither the submission lock nor
/// anything a caller of [`Host::settle`] may hold: resetting the landed
/// lists and looking at what queues hold are left to [`late_helper`].
fn relay_worker() {
    crate::cores::keep_on_fast_cores("victory-relay");
    let Some(host) = host() else {
        return;
    };
    // SAFETY: a plain event of our own.
    let Ok(event) = (unsafe { CreateEventW(None, false, false, None) }) else {
        fail(format_args!("no event for the thread that lands submissions sent ahead (VICTORY_RELAY=1)"));
    };
    let mut fetch: Option<RelayFetch> = None;
    loop {
        let next = {
            let mut line = line();
            loop {
                if line.line.is_empty() {
                    line = RELAY_MOVED.wait(line).unwrap_or_else(|e| e.into_inner());
                    continue;
                }
                let completed = pandora_async_compute::completed_flights(host);
                let n = landable(line.line.iter().map(|flight| flight.fence), completed);
                if n == 0 {
                    break Err(line.line[0].fence);
                }
                line.settling = true;
                let items: Vec<Flight> = line.line.drain(..n).collect();
                line.taking = n as u64;
                if card_steps::stage() > 0 {
                    line.landing = card_steps::writers(&items);
                }
                break Ok(items);
            }
        };
        match next {
            Ok(items) => host.relay_land(items, &mut fetch),
            Err(target) => {
                let waiting = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(target));
                // SAFETY: the host's fence and this thread's event.
                unsafe { pandora_async_compute::wait_flight(host, target, event, "relay") };
                let fence_us = waiting.elapsed().as_micros() as u64;
                #[cfg(feature = "diagnostics")]
                crate::pandora_unified::site("relay wait for GPU fence", fence_us, 0);
                RELAY_STATS[2].fetch_add(fence_us, Ordering::Relaxed);
                if fence_us >= 5_000 && relay_timing() {
                    tracing::info!(target, fence_us, "slow relay fence wait");
                }
            }
        }
    }
}

/// For the frame-rate line, with [`late`]: what the line of flights did
/// per frame since the last one.
fn late_line(frames: f64) {
    if !late() {
        return;
    }
    let s: Vec<f64> = LATE_STATS.iter().map(|s| s.swap(0, Ordering::Relaxed) as f64 / frames).collect();
    tracing::info!(
        "submissions sent ahead per frame: {:.1} in {:.1} settles ({:.1} flights each time), {:.1} ms waiting for the card in them; \
         settled for: a synchronous submission or present {:.1} (pages remapped under flights' writes {:.1}), the card had run them {:.1}, a wait for a memory value {:.1}, \
         title memory changed under shader writes {:.1}, title memory read {:.1} (by a buffer copy {:.1}, a fill of upload memory {:.1}, \
         a texture {:.1}), {} lists in the air {:.1}, \
         a blocking fence wait {:.1}; \
         {:.1} waits for memory values met by a flight's bottom-of-pipe write, {:.1} fence signals set behind flights",
        s[0],
        s[1],
        if s[1] > 0.0 { s[11] / s[1] } else { 0.0 },
        s[12] / 1000.0,
        s[WHY_SYNC],
        s[18],
        s[WHY_CARD_DONE],
        s[WHY_VALUE],
        s[WHY_STALE],
        s[WHY_READ],
        s[15],
        s[16],
        s[17],
        late_most(),
        s[WHY_MOST],
        s[WHY_FENCE],
        s[13],
        s[14],
    );
    {
        let w: Vec<f64> = LATE_WAITED.iter().map(|w| w.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        tracing::info!(
            "of the waiting for the card in settles, per frame, by what settled: a synchronous submission or present {:.1} ms, \
             the card had run them {:.1}, a wait for a memory value {:.1}, title memory changed under shader writes {:.1}, \
             title memory read {:.1}, lists in the air {:.1}, a blocking fence wait {:.1}, \
             a reason with no place of its own: {:.1} and {:.1} (a wait that landed outside the WHY_ places above; \
             they were counted in the total but never named until now)",
            w[WHY_SYNC],
            w[WHY_CARD_DONE],
            w[WHY_VALUE],
            w[WHY_STALE],
            w[WHY_READ],
            w[WHY_MOST],
            w[WHY_FENCE],
            w[0],
            w[1],
        );
        let reads: Vec<f64> = READ_WAITED.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames).collect();
        let named: f64 = reads.iter().sum();
        tracing::info!(
            "of the title memory read wait, per frame, by what was read: {} ({} in all, against {:.1} ms for why read)",
            READ_KINDS
                .iter()
                .zip(&reads)
                .map(|(name, ms)| format!("{name} {ms:.1} ms"))
                .collect::<Vec<_>>()
                .join(", "),
            format!("{named:.1} ms"),
            w[WHY_READ],
        );
    }
    if relay() {
        let r: Vec<f64> = RELAY_STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        tracing::info!(
            "the relay per frame (VICTORY_RELAY=1): {:.1} flights landed in {:.1} landings by the thread that copies back, \
             beside the submitting thread; that thread waited {:.1} ms for the card with nothing to land and {:.1} ms for \
             fetches of card copies' pieces, and was {:.1} ms landing in all (the frame line's \"copying back\" is its time; \
             \"settles\" above are waits of other threads for it)",
            r[1],
            r[0],
            r[2] / 1000.0,
            r[3] / 1000.0,
            r[4] / 1000.0,
        );
        let idle = RELAY_IDLE_WAITS.load(Ordering::Relaxed);
        if idle > 0 {
            tracing::info!("waits for landings given up with nothing left to land: {idle} since the start");
        }
        if send::own() {
            let private_mib = crate::shadow::PRIVATE_CPU_BYTES.load(Ordering::Relaxed) >> 20;
            if private_mib != 0 {
                tracing::info!(private_mib, "CPU mirrors in pageable process memory");
            }
            let t: Vec<f64> = send::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
            tracing::info!(
                "bytes of submissions' own sent up per frame (VICTORY_SEND_OWN): {:.1} MB in {:.0} runs, {:.0} words in scatters; {:.2} ms \
                 taking them out of the CPU sides",
                t[0] / (1 << 20) as f64,
                t[1],
                t[2],
                t[3] / 1000.0,
            );
        }
        let t: Vec<f64> = torn::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        if t[0] > 0.0 {
            tracing::info!(
                "fetched pieces checked per frame (VICTORY_FETCH_CHECK): {:.1}, of which {:.2} were not what their flight ended                  with (caught while a later flight was at them, or title bytes went up meanwhile); {:.2} were found whole when                  fetched again",
                t[0],
                t[1],
                t[2],
            );
        }
    }
    crate::land::log(frames);
    if place::on() {
        let t: Vec<f64> = place::STATS.iter().map(|r| r.swap(0, Ordering::Relaxed) as f64 / frames).collect();
        let constants = place::CONSTANTS.swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            "title buffer copies at their place in the lists, per frame (VICTORY_COPIES_IN_PLACE): {:.1} of {:.1} KB, {:.1} of them out \
             of what shaders wrote; {:.2} copies into textures out of what shaders wrote; {:.1} constants read in place; {:.2} fills \
             that took a copy's bytes (VICTORY_FORWARD_PLACED={})",
            t[0],
            t[1] / 1024.0,
            t[2],
            t[3],
            constants,
            t[4],
            u8::from(place::forward_on()),
        );
    }
    place::log_narrow(frames);
    card_steps::log(frames);
    crate::barstat::log(frames);
    crate::port_cbv::log(frames);
    crate::pandora_unified::log();
    crate::pandora_shared_native::log();
    #[cfg(feature = "diagnostics")]
    pandora_inflight::log(frames);
    crate::picked::log(frames);
    #[cfg(feature = "diagnostics")]
    log_blame(frames);
    #[cfg(feature = "diagnostics")]
    fill_wait::log(frames);
    if late_exact() {
        let [pages, runs, bytes] = crate::shadow::merged_stats().map(|n| n as f64 / frames);
        tracing::info!(
            "title bytes put in under flights' shader writes per frame (VICTORY_LATE_WAIT=2): {pages:.0} pages looked at, \
             {runs:.0} changed runs, {:.2} MB",
            bytes / (1 << 20) as f64
        );
    }
}

pub(crate) mod aside;
mod frame_log;
pub(crate) mod awake;
#[cfg(test)]
mod bus;
mod card_steps;
#[cfg(feature = "diagnostics")]
pub(crate) mod pandora_inflight;
mod pandora_submitwork;
#[cfg(feature = "diagnostics")]
mod fill_wait;
#[cfg(feature = "diagnostics")]
pub(crate) mod indirects;
mod font;
mod lazy;
#[cfg(test)]
mod membench;
pub(crate) mod gaps;
mod menu;
pub use menu::{settings_pad_capture, settings_pad_key};
mod panel;
pub(crate) mod place;
mod pacing;
mod recording;
mod recycle;

/// A buffer of at least `size` bytes for one recording of a list: taken
/// again from [`recycle`] (`VICTORY_BUFFER_POOL=1`) or made by `make`. Its
/// bytes may be another recording's: for callers that write all they read.
fn recycled(
    kind: recycle::Kind,
    size: u64,
    make: impl FnOnce(u64) -> Option<(ID3D12Resource, *mut u8)>,
) -> Option<(ID3D12Resource, *mut u8)> {
    let Some(class) = recycle::class(size).filter(|_| recycle::on()) else {
        return make(size);
    };
    if let Some(taken) = recycle::take(kind, class) {
        return Some(taken);
    }
    let (buffer, data) = make(class)?;
    recycle::keep(kind, class, &buffer, data);
    Some((buffer, data))
}
mod send;
pub(crate) use send::{goes_as_words, own as own_sends, words_under};
#[cfg(feature = "diagnostics")]
pub(crate) mod spans;
mod torn;
#[cfg(feature = "diagnostics")]
mod traffic;
pub(crate) mod pandora_async_compute;
pub(crate) mod upcheck;
mod uav_pool;
mod upq;
#[cfg(feature = "diagnostics")]
mod stamps;
#[cfg(feature = "diagnostics")]
pub(crate) use stamps::{timeline_ready, timeline_restart, timeline_stamps};

#[cfg(test)]
mod late_tests {
    use super::{continues, join_ranges, touches};

    /// Copies join only when both ends continue and the whole does not
    /// overlap itself.
    #[test]
    fn copies_join_only_end_to_end_and_apart() {
        // (destination, source, bytes)
        assert!(continues((1000, 5000, 16), (1016, 5016, 32)));
        assert!(continues((5000, 1000, 16), (5016, 1016, 32)));
        // A gap, or only one side continues.
        assert!(!continues((1000, 5000, 16), (1020, 5016, 32)));
        assert!(!continues((1000, 5000, 16), (1016, 5020, 32)));
        assert!(!continues((1000, 5000, 16), (1000, 5000, 16)));
        // Together they would overlap: the second reads what the first wrote.
        assert!(!continues((1000, 1016, 16), (1016, 1032, 16)));
        assert!(!continues((1016, 1000, 16), (1032, 1016, 16)));
        // They touch without overlapping.
        assert!(continues((1000, 1032, 16), (1016, 1048, 16)));
        assert!(!continues((usize::MAX - 8, 0, 8), (0, 8, 8)));
    }

    /// Ranges are found by what they hold, not by where they start, and a
    /// range that only touches another's end does not touch it.
    #[test]
    fn ranges_touch_where_they_overlap() {
        let mut ranges = Vec::new();
        join_ranges(&mut ranges, [(40, 50), (10, 20), (20, 25), (45, 60), (7, 7)]);
        assert_eq!(ranges, [(10, 25), (40, 60)]);
        join_ranges(&mut ranges, [(25, 40)]);
        assert_eq!(ranges, [(10, 60)]);
        let ranges = [(10usize, 25usize), (40, 60), (100, 101)];
        for (from, to, hit) in [
            (0, 10, false),
            (0, 11, true),
            (24, 25, true),
            (25, 40, false),
            (25, 41, true),
            (59, 200, true),
            (60, 100, false),
            (100, 101, true),
            (101, 500, false),
            (30, 30, false),
            (50, 50, false),
        ] {
            assert_eq!(touches(&ranges, from, to), hit, "{from}..{to}");
        }
        assert!(!touches(&[], 0, usize::MAX));
    }
}

/// Whether a title buffer copy that continues the one recorded before it
/// in its list becomes one step with it (`VICTORY_JOIN_COPIES=1`; off by
/// default).
///
/// Each copy is done at submission through the kernel, which reports a
/// page that is not there instead of faulting (`copy_mapped`), tells the
/// write watch and the guards, and ends the refreshes gathered so far: a
/// call into the kernel for some 480 bytes, 14,042 times a frame in run 86
/// (6.8 MB; "moves 19 ms" with the refreshes' own reads). How many of them
/// continue the one before is counted either way and said on its own line
/// with the frame rate; the switch is worth that many kernel calls.
///
/// Joined, the same bytes move: [`continues`] joins only copies whose
/// ranges, taken together, do not overlap, and nothing is recorded between
/// two steps that follow each other. What differs: a page that is not
/// mapped now fails the joined copy as a whole (it then goes page by page,
/// zeros for what cannot be read, as a single copy does), where before
/// only the copy that held it did.
fn join_copies() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_JOIN_COPIES").is_some_and(|v| v == "1"))
}

/// Since the last frame-rate line: title buffer copies recorded, and those
/// that continue the one before ([`join_copies`]).
static COPIES_JOINED: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Whether the copy `next` (destination, source, bytes) goes on exactly
/// where `last` ended, source and destination both, and the two as one do
/// not overlap (source over destination): then one copy of both moves the
/// bytes the two would move in turn.
fn continues(last: (usize, usize, usize), next: (usize, usize, usize)) -> bool {
    let ((d, s, n), (dst, src, len)) = (last, next);
    let Some(all) = n.checked_add(len) else {
        return false;
    };
    d.checked_add(n) == Some(dst)
        && s.checked_add(n) == Some(src)
        && (d.checked_add(all).is_some_and(|end| end <= s) || s.checked_add(all).is_some_and(|end| end <= d))
}

/// Whether constant views of the same bytes share a copy
/// ([`HostList::constants_held`], `VICTORY_CBV_ONCE=1`).
fn cbv_once() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_CBV_ONCE"))
}

pub(crate) fn memory_trace_enabled() -> bool {
    static TRACE_MEMORY: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os("VICTORY_MEMORY_TRACE").is_some_and(|v| v == "1")
    });
    *TRACE_MEMORY
}

/// The walls trace (`VICTORY_WALLS_TRACE=1` or `2`; off by default): log
/// lines that say what the title's CPU was given while it decided whether
/// the camera is in a room. The values of the small read-backs
/// ([`read_backs`]), the frame's main pass by scissor rectangle with its
/// culling dispatches (`draw.rs`, `walls_census`), the shader-written
/// buffers merged into title memory (`shadow.rs`, `walls_merged`), host
/// copies found stale after their refresh (`shadow.rs`; only with
/// `VICTORY_REFRESH_CHECK=1` as well: it costs about 100 ms a frame), and, in the
/// runtime, the read requests that fail (with 2: every request).
pub(crate) fn walls_trace() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WALLS_TRACE").is_some_and(|v| v == "1" || v == "2"))
}

/// After `list` has run: the texels its read-backs copied into host
/// buffers of ours go to the title's memory (`HostList::defer_read_back`).
///
/// A submission that is waited for did this itself. One sent ahead
/// ([`late`]) did not, at any stage: the flights' lists were settled
/// without it, so the title read a buffer nobody wrote, as before read-backs
/// were made (the exposure metering's two small float targets, every frame).
fn read_backs(list: &HostList) {
    if let Some(recording) = &list.deferred().engine_rt {
        recording.completed();
    }
    #[cfg(feature = "diagnostics")]
    for sample in &list.deferred().rt_samples {
        sample.report();
    }
    #[cfg(feature = "diagnostics")]
    for sample in &list.deferred().rt_readiness {
        sample.report();
    }
    #[cfg(feature = "diagnostics")]
    {
        let captures = std::mem::take(&mut list.deferred().dispatch_readbacks);
        for capture in captures {
            capture.complete();
        }
    }
    // Textures shaders wrote that the title reads on the CPU
    // ([`crate::texback`]).
    for back in &list.deferred().texture_backs {
        crate::texback::land(back);
    }
    #[cfg(feature = "diagnostics")]
    let started = Instant::now();
    #[cfg(feature = "diagnostics")]
    let mut bytes = 0;
    for (buffer, at, [row, rows, pitch], _source) in &list.deferred().backs {
        let stride = row.next_multiple_of(256);
        let needed = rows.saturating_sub(1) * stride + *row;
        if needed > buffer.capacity() as usize {
            continue;
        }
        let from = buffer.data();
        #[cfg(feature = "diagnostics")]
        {
            bytes += (row * rows) as u64;
            crate::copystat::copied_by_source(*_source, row * rows, true);
        }
        // SAFETY: a persistently mapped read-back buffer of ours, written by
        // the list that has run; the title's destination holds every row
        // (checked when the copy was recorded).
        unsafe {
            for line in 0..*rows {
                std::ptr::copy_nonoverlapping(from.add(line * stride), (*at as *mut u8).add(line * pitch), *row);
            }
            // The walls trace: what the title is handed (one row of at
            // most 24 values: its 5x1 and 1x1 float targets).
            if walls_trace() && *rows == 1 && *row <= 96 {
                let mut values = [0f32; 24];
                std::ptr::copy_nonoverlapping(from, values.as_mut_ptr().cast::<u8>(), *row & !3);
                tracing::info!(
                    frame = crate::frame::current(),
                    to = format_args!("{:#x}", *at),
                    bytes = *row,
                    values = ?&values[..*row / 4],
                    "walls trace: a read-back lands in title memory"
                );
            }
        }
    }
    #[cfg(feature = "diagnostics")]
    if bytes != 0 {
        crate::pandora_unified::site("buffer readback landing", started.elapsed().as_micros() as u64, bytes);
    }
}

/// Retire the write declarations after the card-side landing completed.
fn hand_back(back: &[Declared]) {
    for (buffer, ranges) in back {
        buffer.copy_back_done(ranges);
    }
}

impl Host {
    /// Whether the host runs mesh shaders at shader model 6.6 (translated
    /// mesh shaders need both); logged once.
    pub(crate) fn mesh_shaders(&self) -> bool {
        static MESH: OnceLock<bool> = OnceLock::new();
        *MESH.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS7::default();
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL {
                HighestShaderModel: D3D_SHADER_MODEL_6_6,
            };
            // SAFETY: each query writes its own structure of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS7,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
                    && self
                        .device
                        .CheckFeatureSupport(
                            D3D12_FEATURE_SHADER_MODEL,
                            (&raw mut model).cast(),
                            size_of_val(&model) as u32,
                        )
                        .is_ok()
            };
            let mesh = ok
                && options.MeshShaderTier != D3D12_MESH_SHADER_TIER_NOT_SUPPORTED
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            tracing::info!(mesh, "host mesh shader support");
            mesh
        })
    }

    /// Whether the host GPU supports the depth bounds test; logged once.
    pub(crate) fn depth_bounds(&self) -> bool {
        static BOUNDS: OnceLock<bool> = OnceLock::new();
        *BOUNDS.get_or_init(|| {
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS2::default();
            // SAFETY: writes `options` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_D3D12_OPTIONS2,
                        (&raw mut options).cast(),
                        size_of_val(&options) as u32,
                    )
                    .is_ok()
            };
            let supported = ok && options.DepthBoundsTestSupported.as_bool();
            tracing::info!(supported, "host depth bounds support");
            supported
        })
    }

    /// A new list, open for recording.
    pub(crate) fn new_list(&self) -> windows::core::Result<HostList> {
        self.new_list_of(D3D12_COMMAND_LIST_TYPE_DIRECT)
    }

    pub(crate) fn new_list_of(&self, kind: D3D12_COMMAND_LIST_TYPE) -> windows::core::Result<HostList> {
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let before = private_bytes();
        let list = self.make_list(kind);
        LISTS[0].fetch_add(1, Ordering::Relaxed);
        // (May shrink while a list is made, on another thread's account:
        // added as it is, the sum is what counts.)
        #[cfg(feature = "diagnostics")]
        LISTS[2].fetch_add(private_bytes().wrapping_sub(before), Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            use crate::copystat::{C, add};
            add(C::HostLists, 1);
            add(C::HostListNs, started.elapsed().as_nanos() as u64);
        }
        list
    }

    /// An allocator and a closed list for a prelude.
    fn make_prelude(&self) -> Option<Prelude> {
        // SAFETY: plain object creation.
        let made: windows::core::Result<Prelude> = unsafe {
            (|| {
                let allocator: ID3D12CommandAllocator =
                    self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)?;
                let list: ID3D12GraphicsCommandList =
                    self.device
                        .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)?;
                list.Close()?;
                Ok((allocator, list))
            })()
        };
        LISTS[1].fetch_add(1, Ordering::Relaxed);
        match made {
            Ok(prelude) => {
                PRELUDES_ALIVE.fetch_add(1, Ordering::Relaxed);
                Some(prelude)
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host list for a prelude");
                None
            }
        }
    }

    fn make_list(&self, kind: D3D12_COMMAND_LIST_TYPE) -> windows::core::Result<HostList> {
        // SAFETY: plain object creation.
        unsafe {
            let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(kind)?;
            let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(
                0,
                kind,
                &allocator,
                None,
            )?;
            let prelude = if lazy_prelude() { None } else { self.make_prelude().map(|p| (p, now_ms())) };
            let prelude = Arc::new(Mutex::new(pandora_submitwork::PreludeState::new(prelude)));
            #[cfg(feature = "diagnostics")]
            let notes = std::sync::Arc::<Mutex<Vec<Note>>>::default();
            let pipelines = std::sync::Arc::<Mutex<std::collections::BTreeSet<String>>>::default();
            #[cfg(feature = "diagnostics")]
            let indirects = indirects::Shared::default();
            #[cfg(feature = "diagnostics")]
            if dred_on() || dred_light() {
                static NUMBER: AtomicU32 = AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, l| l.0.strong_count() > 0);
                }
                all.insert(
                    number,
                    (
                        std::sync::Arc::downgrade(&notes),
                        std::sync::Arc::downgrade(&pipelines),
                        std::sync::Arc::downgrade(&indirects),
                    ),
                );
            }
            #[cfg(not(feature = "diagnostics"))]
            if dred_light() {
                static NUMBER: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);
                let number = NUMBER.fetch_add(1, Ordering::Relaxed);
                name(&list, || format!("victory host list {number}"));
                let mut all = LIST_PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
                if number.is_multiple_of(256) {
                    all.retain(|_, p| p.strong_count() > 0);
                }
                all.insert(number, std::sync::Arc::downgrade(&pipelines));
            }
            // The list is open and empty: its run is timed from here.
            gpu_begin!(&list);
            let meter = crate::cardmeter::begin(&list, crate::cardmeter::Kind::Lists).raw();
            #[cfg(feature = "diagnostics")]
            crate::record_census::begin(&list);
            let mut deferred = Deferred::default();
            deferred.recording_uses.begin();
            let command_list = list.cast().ok();
            Ok(HostList {
                allocator: Mutex::new((allocator, now_ms())),
                list,
                command_list,
                kind,
                recording_closed: std::sync::atomic::AtomicBool::new(false),
                engine_recording: Default::default(),
                deferred: recording::Data::new(deferred),
                scratch: Mutex::default(),
                shared_scratch: Mutex::new(Scratch::shared()),
                states: Mutex::default(),
                twins: Mutex::default(),
                alias_tracker: Mutex::default(),
                tr_tracker: Mutex::default(),
                has_prelude_uploads: std::sync::atomic::AtomicBool::new(false),
                has_twins: std::sync::atomic::AtomicBool::new(false),
                prelude,
                pipelines,
                #[cfg(feature = "diagnostics")]
                indirects,
                #[cfg(test)]
                budget: OnceLock::new(),
                #[cfg(test)]
                card_budget: OnceLock::new(),
                indirect_args: Mutex::default(),
                batch_args: Mutex::default(),
                coming: Mutex::default(),
                epoch: std::sync::atomic::AtomicU64::new(next_epoch()),
                title_calls: std::sync::atomic::AtomicU64::new(0),
                #[cfg(test)]
                indirect_run: Mutex::default(),
                #[cfg(test)]
                holding: std::sync::atomic::AtomicBool::new(false),
                has_placed: std::sync::atomic::AtomicBool::new(false),
                upscale: std::sync::atomic::AtomicU64::new(0),
                hudless: std::sync::atomic::AtomicU64::new(0),
                left_open: [const { std::sync::atomic::AtomicU64::new(0) }; 2],
                mesh_bound: std::sync::atomic::AtomicBool::new(false),
                rests: std::sync::atomic::AtomicU64::new(0),
                moves: std::sync::atomic::AtomicU64::new(0),
                _alive: Counted::new(),
                meter: AtomicU32::new(meter),
                pipeline_meter: AtomicU32::new(u32::MAX),
                #[cfg(feature = "diagnostics")]
                notes,
                #[cfg(feature = "diagnostics")]
                stamps: OnceLock::new(),
            })
        }
    }

    /// The card's clock ([`CARD_CLOCK_US`]), made at the first send.
    fn card_clock(&self) -> Option<&'static CardClock> {
        static CLOCK: OnceLock<Option<CardClock>> = OnceLock::new();
        static WATCH: std::sync::Once = std::sync::Once::new();
        let clock = CLOCK
            .get_or_init(|| {
                // SAFETY: a plain fence on our device.
                let fence = unsafe { self.device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE) }.ok()?;
                Some(CardClock {
                    fence,
                    state: Mutex::new((0, None)),
                    sent: std::sync::Condvar::new(),
                })
            })
            .as_ref()?;
        WATCH.call_once(|| {
            if let Err(e) = std::thread::Builder::new().name("victory-card-clock".into()).spawn(move || card_clock_watch(clock)) {
                tracing::warn!(error = %e, "no thread for the card's clock: the frame line's idle times stay 0");
            }
        });
        Some(clock)
    }

    /// Lists of ours just went to the queue: the clock's signal goes
    /// behind them, and an idle stretch of the card, if one was under way,
    /// ends here ([`CARD_CLOCK_US`]).
    fn card_sent(&self) {
        let Some(clock) = self.card_clock() else {
            return;
        };
        let mut state = clock.state.lock().unwrap_or_else(|e| e.into_inner());
        // Invalidate an older observation even if the new signal fails. The watcher can
        // only open the next gap after observing this value with no later send.
        state.0 += 1;
        let target = state.0;
        // SAFETY: our queue and the clock's fence.
        let _ = unsafe { self.queue.Signal(&clock.fence, target) };
        if let Some((since, worked_then)) = state.1.take() {
            gaps::change(gaps::Change::Empty(false));
            crate::timeline::point("queue empty interval ends", target);
            CARD_CLOCK_US[0].fetch_add(since.elapsed().as_micros() as u64, Ordering::Relaxed);
            CARD_CLOCK_US[1].fetch_add(worked().saturating_sub(worked_then), Ordering::Relaxed);
        }
        drop(state);
        clock.sent.notify_one();
    }

    /// Whether the host has what copies in the card's memory need (three
    /// lists and the compare); made aside ([`made_aside`]) at the first ask.
    /// A copy goes to the card's memory only if it has: a buffer made before
    /// then keeps its copy in the PC's memory.
    pub(crate) fn card_ready(&self) -> bool {
        static READY: OnceLock<Option<()>> = OnceLock::new();
        static ASKED: std::sync::Once = std::sync::Once::new();
        let make = || match host()?.make_card_work() {
            Ok((shared, work)) => {
                let _ = CARD_SHARED.set(shared);
                *CARD_WORK.lock().unwrap_or_else(|e| e.into_inner()) = Some(work);
                Some(())
            }
            Err(e) => {
                tracing::warn!(error = %e, "no host copies in the card's memory: the compare could not be made");
                None
            }
        };
        made_aside(&READY, &ASKED, "victory-card-compare", make).is_some()
    }

    fn make_card_work(&self) -> windows::core::Result<(CardShared, CardWork)> {
        // The system's compiler, then DXC (Wine's builtin refuses it).
        let code = crate::hlsl::compile_for("card compare", CARD_COMPARE, "main", "cs_5_1")?;
        let batch_code = crate::hlsl::compile_for("card compare batch", CARD_COMPARE_BATCH, "main", "cs_5_1")?;
        let list = || self.make_prelude().ok_or_else(windows::core::Error::empty);
        // A megabyte of results: 262,144 pieces, 16 GB of declared ranges
        // in one submission. Twice that for `[piece, out_at_bytes]` batch jobs.
        const RESULTS: u64 = 1 << 20;
        const JOBS: u64 = RESULTS * 2;
        let (differs, data) = self.shared_buffer(RESULTS).ok_or_else(windows::core::Error::empty)?;
        name(&differs, || "card compare results".into());
        let (jobs, jobs_data) = self.upload_buffer_own(JOBS).ok_or_else(windows::core::Error::empty)?;
        name(&jobs, || "card compare batch jobs".into());
        // SAFETY: the blobs' own bytes; each root signature is inside its
        // shader.
        unsafe {
            let bytes = code.as_slice();
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, bytes)?;
            let pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: bytes.as_ptr().cast(),
                    BytecodeLength: bytes.len(),
                },
                ..Default::default()
            })?;
            let batch_bytes = batch_code.as_slice();
            let batch_root: ID3D12RootSignature = self.device.CreateRootSignature(0, batch_bytes)?;
            let batch_pso: ID3D12PipelineState = self.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&batch_root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: batch_bytes.as_ptr().cast(),
                    BytecodeLength: batch_bytes.len(),
                },
                ..Default::default()
            })?;
            #[cfg(feature = "diagnostics")]
            name(&pso, || crate::replay::play::COMPARE.into());
            #[cfg(feature = "diagnostics")]
            name(&batch_pso, || crate::replay::play::COMPARE_BATCH.into());
            Ok((
                CardShared {
                    root,
                    pso,
                    batch_root,
                    batch_pso,
                    jobs: (jobs, jobs_data as usize, JOBS),
                    differs: (differs, data as usize, RESULTS),
                },
                CardWork {
                    sync: vec![list()?],
                    check: vec![list()?],
                    fetch: list()?,
                    fetched: None,
                    fetched_large_at: 0,
                    jobs_taken: 0,
                    taken: 0,
                    out: 0,
                },
            ))
        }
    }

    /// Before a submission's lists run, for copies in the card's memory
    /// ([`crate::shadow::cards`]): what changed on their CPU side since
    /// the last submission goes to their card side (a list of ours, run
    /// now; the submission's lists follow it on the queue), and the ranges
    /// this submission's shaders may write get a compare to run after its
    /// lists. `None` if there is nothing to do.
    ///
    /// `flown`: the submission is sent ahead with [`relay`]. Its compare
    /// then stores the hashes it makes (see [`flagged_pieces`] and
    /// `relay`).
    /// `picked`: ranges that may be written too, and ranges to look at
    /// (`crate::picked`).
    fn card_before(&self, declared: &[Declared], picked: &crate::picked::Ranges, flown: bool) -> Option<CardPlan> {
        if !crate::shadow::cards() {
            return None;
        }
        // With the relay: the order of the queue is held from here until
        // what is taken is on the queue, and the taking is numbered.
        let mut order = relay().then(|| QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        let take = self.card_take(declared, picked, order.as_deref_mut())?;
        pandora_async_compute::before_direct_access(self);
        self.card_record(take, order, flown)
    }

    /// [`Host::card_before`]'s first half: what changed on the copies' CPU
    /// sides is taken, numbered with `order` (the order of the queue, which
    /// the caller holds), with its bytes as they are now ([`send`]).
    fn card_take(&self, declared: &[Declared], picked: &crate::picked::Ranges, order: Option<&mut u64>) -> Option<CardTake> {
        use std::sync::Arc;
        #[cfg(feature = "diagnostics")]
        let _capture = crate::copystat::SubmitStage::CardTake.measure();
        // The ranges this submission's shaders may write, per copy.
        let declared: Vec<Declared> = declared.iter().filter(|(shadow, _)| shadow.carded()).cloned().collect();
        let declared = if crate::picked::lands() { crate::picked::with(declared, &picked.written) } else { declared };
        // (Of a copy with a declared range here, that says it.)
        let looked: Vec<crate::picked::Range> =
            picked.looked.iter().filter(|l| !declared.iter().any(|(s, _)| Arc::ptr_eq(s, &l.0))).cloned().collect();
        let sent_as = match order {
            Some(order) => {
                *order += 1;
                *order
            }
            None => 0,
        };
        let gathering = crate::timeline::span("copies in the card's memory: what changed");
        let dirty = crate::shadow::card_dirty(sent_as);
        gathering.end();
        if declared.is_empty() && dirty.is_empty() && looked.is_empty() {
            return None;
        }
        // (Not under CARD_WORK's lock, which the thread that sends holds while
        // it records: the work is made once, before any copy is the card's.)
        if !self.card_ready() {
            return None;
        }
        // The bytes as they are now, whatever later submissions put there.
        let taking = crate::timeline::span("copies in the card's memory: taken");
        let own = if send::own() { send::take(self, &dirty) } else { None };
        taking.end();
        Some(CardTake { declared, looked, sent_as, dirty, own })
    }

    /// [`Host::card_before`]'s second half: the list that sends what was
    /// taken goes to the queue (`order`, if held, is let go once it is
    /// there), and the compare of the declared ranges is recorded.
    fn card_record(
        &self, take: CardTake, order: Option<std::sync::MutexGuard<'_, u64>>, flown: bool,
    ) -> Option<CardPlan> {
        use std::sync::Arc;
        #[cfg(feature = "diagnostics")]
        let _recording = crate::copystat::SubmitStage::InlineCard.measure();
        let CardTake {
            declared,
            looked,
            sent_as,
            mut dirty,
            own,
        } = take;
        let shared = CARD_SHARED.get()?;
        // First-use hash state changes with recording order. An earlier
        // upload must see the old state even if the lane is already preparing
        // the first submission that declares writes to that shadow.
        // A copy whose shader writes are declared for the first time gets
        // its bytes from before, whole.
        let mut whole: Vec<Arc<crate::shadow::Shadow>> = Vec::new();
        for shadow in declared.iter().map(|d| &d.0).chain(looked.iter().map(|l| &l.0)) {
            if shadow.card_make_before(|size| {
                let before = self.uav_buffer(crate::shadow::card_hash_bytes(size))?;
                name(&before, || "title buffer on the card, hashes of its pieces".into());
                Some(before)
            }) {
                whole.push(shadow.clone());
                if !dirty.iter().any(|(s, _)| Arc::ptr_eq(s, shadow)) {
                    dirty.push((shadow.clone(), Arc::new(Vec::new())));
                }
            }
        }
        let mut used: Vec<(bool, Prelude)> = Vec::new();
        let mut looks = None;
        let mut upload_slot = None;
        // Whether this plan is counted out yet (`take_card_jobs`).
        let mut out_counted = false;
        let mut fallback_uploads = Vec::new();
        if !dirty.is_empty() {
            let sync = CARD_WORK
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .as_mut()
                .and_then(|w| w.sync.pop())
                .or_else(|| self.make_prelude());
            let Some(sync) = sync else {
                fail(format_args!("no host list to bring host copies in the card's memory up to date"));
            };
            let _recording = crate::timeline::span("copies in the card's memory: the list");
            let (allocator, list) = &sync;
            // SAFETY: the list's last run finished (it ran ahead of a
            // submission that was waited for, and came back after that);
            // live buffers, and the ranges lie in them.
            let recorded = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    gpu_begin!(list, Ours, "card mirror upload and rehash", false);
                    let timed = crate::cardmeter::begin(list, crate::cardmeter::Kind::Sync);
                    if upcheck::on() {
                        looks = upcheck::record(self, list, &dirty);
                    }
                    // Every copy first, then one barrier call, then every
                    // pass: a wait between each copy and its pass had the
                    // card do them one after the other.
                    let mut sent = Vec::new();
                    let mut transitioned = Vec::new();
                    if let Some(own) = &own {
                        // Only the private snapshot is immutable for the entire
                        // asynchronous transfer. Keep shared staging on DIRECT.
                        if upq::on() && looks.is_none() {
                            let (source, used) = own.source();
                            if upq::wants(used) {
                                upload_slot = upq::send(self, &self.queue, source, used);
                                if upload_slot.is_none() && used != 0 {
                                    upq::fallback();
                                }
                            }
                        }
                        own.record(self, list, &dirty, |shadow| looks.as_ref().is_some_and(|l| l.hold(shadow)),
                            upload_slot.as_ref().and_then(upq::Slot::bounce));
                    }
                    for (shadow, ranges) in &dirty {
                        let Some((staging, before, _)) = shadow.card_sides() else {
                            continue;
                        };
                        if own.is_none() && !ranges.is_empty() {
                            if let Some(staging) = staging {
                                for &(a, b) in ranges.iter() {
                                    gpu_mark!(list, Ours, "card mirror upload and rehash");
                                    gpu_command!(list, Copy, CopyBufferRegion(&shadow.buffer, a as u64, staging, a as u64, (b - a) as u64));
                                }
                            } else {
                                fallback_uploads.push(self.snapshot_private_ranges(shadow.card_data(), ranges));
                                let upload = fallback_uploads.last().expect("upload just captured");
                                record_private_ranges(list, &shadow.buffer, upload, ranges);
                            }
                        }
                        let bytes: u64 = ranges.iter().map(|&(a, b)| (b - a) as u64).sum();
                        crate::shadow::CARD_STATS[0].fetch_add(bytes, Ordering::Relaxed);
                        crate::shadow::CARD_STATS[1].fetch_add(ranges.len() as u64, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        traffic::moved(traffic::UP, shadow.span(), ranges.iter().copied());
                        if before.is_some() && own.is_none() && !ranges.is_empty() {
                            let raw = shadow.buffer.as_raw();
                            if !transitioned.contains(&raw) {
                                transitioned.push(raw);
                                sent.push(transition(
                                    &shadow.buffer,
                                    D3D12_RESOURCE_STATE_COPY_DEST,
                                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                                ));
                            }
                        }
                    }
                    if !sent.is_empty() {
                        crate::barstat::rb(list, &sent);
                    }
                    let mut bound_batch: Option<bool> = None;
                    let batch_enabled = card_batch();
                    let differs_gpu = shared.differs.0.GetGPUVirtualAddress();
                    let jobs_gpu = shared.jobs.0.GetGPUVirtualAddress();
                    let jobs_cap = (shared.jobs.2 / 8) as u32;
                    for (shadow, ranges) in &dirty {
                        let (Some(before_gpu), size) = (shadow.card_before_gpu(), shadow.card_hash_size()) else {
                            continue;
                        };
                        // No twin (it cost the card the copy's size again,
                        // 399 MB in run 75): `before` holds a 128-bit hash
                        // of each 64 KiB piece. The pieces just sent up are
                        // hashed again, all of them the first time; the
                        // compare after the lists hashes the declared
                        // pieces and flags those whose hash is another.
                        let joins = rehash_runs() || own.is_some();
                        let is_whole = whole.iter().any(|s| Arc::ptr_eq(s, shadow));
                        let runs: Vec<crate::shadow::CardSpan> = if is_whole {
                            vec![shadow.card_run(0, usize::MAX)]
                        } else if joins {
                            // (The same pieces in fewer passes, `rehash_runs`: a
                            // bitset of the pieces the ranges touch.)
                            shadow.card_piece_runs(ranges)
                        } else {
                            ranges.iter().map(|&(a, b)| shadow.card_run(a, b)).collect()
                        };
                        // Pending pieces keep their hashes (`lazy`).
                        let runs = if lazy::on(shadow) && !is_whole { lazy::hold_back(shadow, runs) } else { runs };
                        if runs.is_empty() {
                            continue;
                        }
                        let total_pieces_u64: u64 = runs.iter().map(|r| u64::from(r.pieces)).sum();
                        if total_pieces_u64 == 0 {
                            continue;
                        }
                        CARD_PASSES[1].fetch_add(total_pieces_u64, Ordering::Relaxed);
                        let batch_pieces = (batch_enabled && runs.len() > 1)
                            .then(|| u32::try_from(total_pieces_u64).ok())
                            .flatten()
                            .and_then(|t| Some((t, take_card_jobs(t, jobs_cap, &mut out_counted)?)));
                        if let Some((total_pieces, first_job)) = batch_pieces {
                            if bound_batch != Some(true) {
                                list.SetComputeRootSignature(&shared.batch_root);
                                list.SetPipelineState(&shared.batch_pso);
                                list.SetComputeRootShaderResourceView(2, jobs_gpu);
                                list.SetComputeRootUnorderedAccessView(4, differs_gpu);
                                bound_batch = Some(true);
                            }
                            list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                            list.SetComputeRootUnorderedAccessView(3, before_gpu);
                            let mut out = (shared.jobs.1 as *mut [u32; 2]).add(first_job as usize);
                            for run in &runs {
                                for p in 0..run.pieces {
                                    out.write([run.first + p, 0]);
                                    out = out.add(1);
                                }
                            }
                            let dispatches = card_batch_pass(list, runs[0].skew, size as u32, first_job, total_pieces, 0);
                            CARD_PASSES[0].fetch_add(dispatches, Ordering::Relaxed);
                        } else {
                            if bound_batch != Some(false) {
                                list.SetComputeRootSignature(&shared.root);
                                list.SetPipelineState(&shared.pso);
                                list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                                bound_batch = Some(false);
                            }
                            list.SetComputeRootShaderResourceView(1, shadow.buffer_gpu());
                            list.SetComputeRootUnorderedAccessView(2, before_gpu);
                            CARD_PASSES[0].fetch_add(runs.len() as u64, Ordering::Relaxed);
                            for run in runs {
                                card_pass(list, &run, size as u32, 0, 0);
                            }
                        }
                    }
                    crate::cardmeter::end(list, timed);
                    gpu_close!(list)?;
                    if let Some(own) = &own {
                        own.copied();
                    }
                    let closed = list.cast()?;
                    pandora_submitwork::execute(&self.queue, &[Some(closed)], false);
                    Ok(())
                })()
            };
            if let Err(e) = recorded {
                fail(format_args!("host copies in the card's memory could not be brought up to date ({e})"));
            }
            used.push((false, sync));
        }
        drop(order);
        let mut plan = CardPlan {
            ranges: Vec::new(),
            check: None,
            _synced: dirty.into_iter().map(|(shadow, _)| shadow).collect(),
            lists: used,
            sent_as,
            looks,
            sends: own.map(send::Own::memory),
            _fallback_uploads: fallback_uploads,
            upload_slot,
        };
        // Each byte once, as the copy-back joins the declared ranges. Prepare
        // the merged spans outside `CARD_WORK` so the lock is held only to
        // reserve slots in `differs` and pop a pooled compare list.
        let mut prepared_ranges: Vec<(Arc<crate::shadow::Shadow>, usize, usize, crate::shadow::CardSpan, bool, bool, bool)> = Vec::new();
        for (shadow, ranges) in &declared {
            let mut sorted = ranges.clone();
            sorted.sort_unstable();
            let mut spans: Vec<(usize, usize)> = Vec::new();
            for (from, to) in sorted {
                match spans.last_mut() {
                    Some(last) if from <= last.1 => last.1 = last.1.max(to),
                    _ => spans.push((from, to)),
                }
            }
            let twin = shadow.card_has_before();
            let lazy_copy = twin && lazy::on(shadow);
            let start = shadow.span().0 as usize;
            for (from, to) in spans {
                let Some(span) = shadow.card_span(from, to) else {
                    continue;
                };
                if lazy_copy {
                    // Only what `lazy` picks; the rest is left pending.
                    for (i0, i1) in lazy::select(shadow, &span) {
                        let (lo, hi) = (shadow.card_piece(&span, i0).0, shadow.card_piece(&span, i1 - 1).1);
                        if lo >= hi {
                            continue;
                        }
                        let span = shadow.card_run(lo, hi);
                        prepared_ranges.push((shadow.clone(), start + lo, start + hi, span, true, false, true));
                    }
                    continue;
                }
                prepared_ranges.push((shadow.clone(), from, to, span, twin, false, false));
            }
        }
        // `lazy`: the pieces forced by a send and the sweep's next ones, of
        // the copies declared or sent up here.
        if lazy::min().is_some() {
            let mut copies: Vec<&Arc<crate::shadow::Shadow>> = Vec::new();
            for shadow in declared.iter().map(|d| &d.0).chain(plan._synced.iter()) {
                if lazy::on(shadow)
                    && shadow.card_sides().is_some_and(|(_, before, _)| before.is_some())
                    && !copies.iter().any(|s| Arc::ptr_eq(s, shadow))
                {
                    copies.push(shadow);
                }
            }
            for shadow in copies {
                let start = shadow.span().0 as usize;
                for span in lazy::sweep(shadow) {
                    let (from, to) = (start + span.from as usize, start + span.to as usize);
                    prepared_ranges.push((shadow.clone(), from, to, span, true, false, true));
                }
            }
        }
        for (shadow, from, len) in &looked {
            let twin = shadow.card_has_before();
            if twin && let Some(span) = shadow.card_span(*from, from + len) {
                prepared_ranges.push((shadow.clone(), *from, from + len, span, true, true, false));
            }
        }
        let check_prelude = {
            let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
            let work = work.as_mut()?;
            let mut at = work.taken;
            let mut any_compared = false;
            for (shadow, from, to, span, twin, picked_range, lazy) in prepared_ranges {
                let fits = u64::from(at + span.pieces) * 4 <= shared.differs.2;
                if picked_range && !fits {
                    continue;
                }
                let compared = twin && fits;
                plan.ranges.push(CardRange {
                    shadow,
                    declared: (from, to),
                    span,
                    at,
                    compared,
                    picked: picked_range,
                    lazy,
                });
                if compared {
                    at += span.pieces;
                    any_compared = true;
                }
            }
            work.taken = at;
            if !out_counted {
                work.out += 1;
                out_counted = true;
            }
            any_compared.then(|| work.check.pop())
        };
        if let Some(cached_check) = check_prelude {
            let Some(check) = cached_check.or_else(|| self.make_prelude()) else {
                fail(format_args!("no host list for the compare of host copies in the card's memory"));
            };
            let (allocator, list) = &check;
            // SAFETY: the list's last run finished (its submission was
            // waited for, and it came back after that); live buffers; the
            // compare's own root signature.
            let recorded = unsafe {
                (|| -> windows::core::Result<ID3D12CommandList> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    gpu_begin!(list, Ours, "card mirror compare and compact", false);
                    let timed = crate::cardmeter::begin(list, crate::cardmeter::Kind::Check);
                    // What the submission's shaders wrote, first.
                    crate::barstat::rb(list, &[D3D12_RESOURCE_BARRIER {
                        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                        Anonymous: D3D12_RESOURCE_BARRIER_0 {
                            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER {
                                pResource: std::mem::ManuallyDrop::new(None),
                            }),
                        },
                    }]);
                    let differs_gpu = shared.differs.0.GetGPUVirtualAddress();
                    if card_batch() {
                        // Group compared ranges by `(buf_gpu, before_gpu, skew, size, mode)`
                        // for one batched dispatch per copy and mode.
                        #[derive(PartialEq, Eq)]
                        struct BatchKey {
                            buf_gpu: u64,
                            before_gpu: u64,
                            skew: u32,
                            size: u32,
                            mode: u32,
                        }
                        let mut groups: Vec<(BatchKey, u64, Vec<usize>)> = Vec::new();
                        for (idx, r) in plan.ranges.iter().enumerate() {
                            if !r.compared || r.span.pieces == 0 {
                                continue;
                            }
                            let (Some(before_gpu), size) = (r.shadow.card_before_gpu(), r.shadow.card_hash_size()) else {
                                continue;
                            };
                            // (What is only looked at keeps its hashes: what
                            // changed there is the next declared range's to land.)
                            // (`lazy`'s keep what they find: a piece left out
                            // keeps its old hashes, one compared takes new ones.)
                            let mode = if r.lazy || flown && !r.picked { 2 } else { 1 };
                            let key = BatchKey {
                                buf_gpu: r.shadow.buffer_gpu(),
                                before_gpu,
                                skew: r.span.skew,
                                size: size as u32,
                                mode,
                            };
                            if let Some((_, pieces, indices)) = groups.iter_mut().find(|(k, _, _)| *k == key) {
                                *pieces += u64::from(r.span.pieces);
                                indices.push(idx);
                            } else {
                                groups.push((key, u64::from(r.span.pieces), vec![idx]));
                            }
                        }
                        let jobs_gpu = shared.jobs.0.GetGPUVirtualAddress();
                        let jobs_cap = (shared.jobs.2 / 8) as u32;
                        let mut bound_batch: Option<bool> = None;
                        let mut last_bound = (0u64, 0u64);
                        for (key, total_pieces_u64, indices) in groups {
                            let batch_pieces = (indices.len() > 1)
                                .then(|| u32::try_from(total_pieces_u64).ok())
                                .flatten()
                                .and_then(|t| Some((t, take_card_jobs(t, jobs_cap, &mut out_counted)?)));
                            if let Some((total_pieces, first_job)) = batch_pieces {
                                if bound_batch != Some(true) {
                                    list.SetComputeRootSignature(&shared.batch_root);
                                    list.SetPipelineState(&shared.batch_pso);
                                    list.SetComputeRootShaderResourceView(2, jobs_gpu);
                                    list.SetComputeRootUnorderedAccessView(4, differs_gpu);
                                    bound_batch = Some(true);
                                    last_bound = (0, 0);
                                }
                                if last_bound != (key.buf_gpu, key.before_gpu) {
                                    list.SetComputeRootShaderResourceView(1, key.buf_gpu);
                                    list.SetComputeRootUnorderedAccessView(3, key.before_gpu);
                                    last_bound = (key.buf_gpu, key.before_gpu);
                                }
                                let mut out = (shared.jobs.1 as *mut [u32; 2]).add(first_job as usize);
                                for idx in indices {
                                    let r = &plan.ranges[idx];
                                    for p in 0..r.span.pieces {
                                        out.write([r.span.first + p, (r.at + p) * 4]);
                                        out = out.add(1);
                                    }
                                }
                                let dispatches =
                                    card_batch_pass(list, key.skew, key.size, first_job, total_pieces, key.mode);
                                CARD_PASSES[2].fetch_add(dispatches, Ordering::Relaxed);
                            } else {
                                if bound_batch != Some(false) {
                                    list.SetComputeRootSignature(&shared.root);
                                    list.SetPipelineState(&shared.pso);
                                    list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                                    bound_batch = Some(false);
                                    last_bound = (0, 0);
                                }
                                if last_bound != (key.buf_gpu, key.before_gpu) {
                                    list.SetComputeRootShaderResourceView(1, key.buf_gpu);
                                    list.SetComputeRootUnorderedAccessView(2, key.before_gpu);
                                    last_bound = (key.buf_gpu, key.before_gpu);
                                }
                                for idx in indices {
                                    let r = &plan.ranges[idx];
                                    card_pass(list, &r.span, key.size, r.at, key.mode);
                                    CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                                }
                            }
                        }
                    } else {
                        list.SetComputeRootSignature(&shared.root);
                        list.SetPipelineState(&shared.pso);
                        list.SetComputeRootUnorderedAccessView(3, differs_gpu);
                        let mut last_bound = (0u64, 0u64);
                        for r in plan.ranges.iter().filter(|r| r.compared) {
                            let (Some(before_gpu), size) = (r.shadow.card_before_gpu(), r.shadow.card_hash_size()) else {
                                continue;
                            };
                            let buf_gpu = r.shadow.buffer_gpu();
                            if last_bound != (buf_gpu, before_gpu) {
                                list.SetComputeRootShaderResourceView(1, buf_gpu);
                                list.SetComputeRootUnorderedAccessView(2, before_gpu);
                                last_bound = (buf_gpu, before_gpu);
                            }
                            // (`lazy`'s keep what they find: a piece left out
                            // keeps its old hashes, one compared takes new ones.)
                            let mode = if r.lazy || flown && !r.picked { 2 } else { 1 };
                            card_pass(list, &r.span, size as u32, r.at, mode);
                            CARD_PASSES[2].fetch_add(1, Ordering::Relaxed);
                        }
                    }
                    crate::cardmeter::end(list, timed);
                    gpu_close!(list)?;
                    list.cast()
                })()
            };
            match recorded {
                Ok(list) => plan.check = Some(list),
                Err(e) => fail(format_args!("the compare of host copies in the card's memory could not be recorded ({e})")),
            }
            plan.lists.push((true, check));
        }
        Some(plan)
    }

    /// Capture the dirty part of a live CPU mirror when the packed upload
    /// is unavailable. The lane owns the source ranges until capture ends.
    fn snapshot_private_ranges(&self, source: *const u8, ranges: &[(usize, usize)]) -> ID3D12Resource {
        let bytes = ranges.iter().map(|&(a, b)| b - a).sum::<usize>();
        let (upload, mapped) = self.upload_buffer(bytes as u64).unwrap_or_else(|| {
            fail(format_args!("could not snapshot {bytes} dirty bytes from a private CPU mirror"))
        });
        let mut offset = 0;
        for &(a, b) in ranges {
            // SAFETY: callers own the dirty ranges inside the live mirror,
            // and the new upload mapping fits their sum.
            unsafe { std::ptr::copy_nonoverlapping(source.add(a), mapped.add(offset), b - a) };
            offset += b - a;
        }
        upload
    }

    /// With [`relay`]: whether the compare's result area is half taken by
    /// plans in the air. It starts from the beginning only when no plan is
    /// out, so the caller lets the flights land first.
    fn card_results_low(&self) -> bool {
        let Some(shared) = CARD_SHARED.get() else {
            return false;
        };
        CARD_WORK
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .as_ref()
            .is_some_and(|work| u64::from(work.taken) * 8 > shared.differs.2)
    }

    /// The plan's submission has run and its results were read
    /// ([`Host::card_back`]): its lists are free for the next plan. Called
    /// when nothing of ours is on the card, so the compare's results start
    /// from the beginning again.
    fn card_done(&self, plan: CardPlan) {
        if let Some(slot) = plan.upload_slot {
            upq::give_back(slot);
        }
        if let Some(looks) = plan.looks {
            looks.read();
        }
        if let Some(memory) = plan.sends {
            send::give_back(memory);
        }
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        for (check, list) in plan.lists {
            if check { work.check.push(list) } else { work.sync.push(list) }
        }
        work.out = work.out.saturating_sub(1);
        // With the relay other plans may be on the card, their results
        // not read yet: the area starts again only when none is out.
        if !relay() || work.out == 0 {
            work.taken = 0;
            work.jobs_taken = 0;
        }
    }

    /// With [`relay_copy`]: the card's copy queue and the list that goes to
    /// it, for the fetches of [`Host::relay_card_back`]; `None` if they could
    /// not be made (said once), and the fetches go to the drawing queue.
    /// The relay makes this at its first fetch and owns the list.
    fn relay_copying(&self) -> Option<&(Prelude, ID3D12CommandQueue)> {
        self.relay_copying
            .get_or_init(|| {
                // SAFETY: plain object creation.
                let made = unsafe {
                    (|| -> windows::core::Result<(Prelude, ID3D12CommandQueue)> {
                        let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                        let list: ID3D12GraphicsCommandList =
                            self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                        list.Close()?;
                        let queue: ID3D12CommandQueue = self.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                            Type: D3D12_COMMAND_LIST_TYPE_COPY,
                            Priority: D3D12_COMMAND_QUEUE_PRIORITY_HIGH.0,
                            ..Default::default()
                        })?;
                        Ok(((allocator, list), queue))
                    })()
                };
                made.inspect_err(|e| {
                    tracing::warn!(error = %e, "no copy queue: what shaders wrote to the card's memory is fetched on the drawing queue");
                })
                .ok()
            })
            .as_ref()
    }

    /// The relay's own list, fence, event for [`Host::relay_card_back`].
    fn make_relay_fetch(&self) -> Option<RelayFetch> {
        let copying = if relay_copy() { self.relay_copying() } else { None };
        let (list, queue) = match copying {
            Some((list, queue)) => (list.clone(), Some(queue.clone())),
            None => (self.make_prelude()?, None),
        };
        // SAFETY: plain objects of our own.
        unsafe {
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            Some(RelayFetch {
                list,
                queue,
                fence,
                event,
                sent: 0,
                buffer: None,
                buffer_large_at: 0,
                suspects: torn::Suspects::default(),
                had: crate::land::Had::default(),
            })
        }
    }

    /// Reuse ordinary fetch capacity. Under pressure release a peak after
    /// two seconds, or after ten seconds with a native backing, which leaves
    /// much less data to fetch. Called between completed fetch and merge
    /// operations, while neither GPU nor CPU users hold the mapping.
    fn resize_fetch(
        &self,
        buffer: &mut Option<(ID3D12Resource, usize, u64)>,
        large_at: &mut u64,
        needed: u64,
    ) {
        let now = now_ms();
        let capacity = buffer.as_ref().map_or(0, |b| b.2);
        let wanted = needed.next_multiple_of(16 << 20);
        let grow = needed > capacity;
        if wanted >= capacity {
            *large_at = now;
        }
        let below_peak = now.saturating_sub(*large_at);
        let native_shrink = native_backing_active() && below_peak >= 10_000
            && (wanted == 0 || capacity.saturating_sub(wanted) >= 16 << 20);
        let shrink = wanted < capacity && (native_shrink
            || (idle_reclaim() && crate::residency::pressured() && below_peak >= 2_000));
        if grow || shrink {
            if wanted == 0 {
                *buffer = None;
            } else if grow {
                // The old one, too small, is let go first: its memory may be
                // what the new one needs (the last fetch on it was waited
                // for). The new one steps down when refused (`fetchmem`);
                // failed growth keeps the caller's allocation-failure path.
                *buffer = None;
                *buffer = self.fetch_buffer(needed);
            } else if let Some(replacement) = self.shared_buffer(wanted).map(|(b, p)| (b, p as usize, wanted)) {
                // Failed shrinking leaves a usable old allocation.
                *buffer = Some(replacement);
            }
            #[cfg(feature = "diagnostics")]
            {
                use crate::procmem::pandora_owners::{self as owners, GpuOwner};
                let new_size = buffer.as_ref().map_or(0, |b| b.2);
                if new_size != capacity && let Some((resource, _, size)) = buffer {
                    owners::buffer(resource, GpuOwner::Landing, *size);
                }
                if shrink && native_shrink {
                    owners::LANDING_RELEASED.fetch_add(capacity - new_size, Ordering::Relaxed);
                }
            }
            *large_at = now;
        }
    }

    /// [`relay`], on the thread that lands flights: for the plans of the
    /// flights being landed (the card has run them), the pieces their
    /// compares flagged are fetched, once each, with a list and a wait of
    /// this thread's own, and what shaders wrote in them goes into title
    /// memory (`Shadow::card_merge_relay`). As [`Host::card_back`], but:
    /// no submission lock; a piece flagged under one range of a plan is
    /// fetched under all ([`flagged_pieces`]); the fetch runs behind
    /// whatever was sent meanwhile, so it may bring a later flight's
    /// bytes, which that flight's landing then finds merged already; and
    /// nothing is sent back up. `plans` come with the value signalled behind
    /// their flight.
    fn relay_card_back(
        &self,
        plans: &[(&CardPlan, u64)],
        fetch: &mut Option<RelayFetch>,
        fetch_fence_time: Option<&mut Duration>,
    ) {
        use crate::land;
        let gathering = std::time::Instant::now();
        let differs = CARD_SHARED.get().map(|s| (s.differs.1, (s.differs.2 / 4) as usize));
        let mut pieces: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        if let (Some(fetch), Some(first)) = (fetch.as_mut(), plans.iter().map(|p| p.1).min()) {
            fetch.had.landing(first);
        }
        // SAFETY: the mapping of the results. The compares of these plans
        // have run, and their dwords are given to no other plan before these
        // are done with (`card_done`).
        let differs = differs.map(|(differs, dwords)| unsafe { std::slice::from_raw_parts(differs as *const u32, dwords) });
        if let Some(differs) = differs {
            // Pieces caught while a later flight was at them (`torn`).
            let suspects = fetch.as_ref().map(|f| &f.suspects);
            let mut seen = std::collections::HashSet::new();
            let mut fetched: Vec<(usize, u32)> = Vec::new();
            for &(plan, behind) in plans {
                plan.picked_found(differs);
                plan.lazy_found(differs);
                plan.check_gpu_ro(differs);
                fetched.clear();
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    collect_flagged_range(
                        &mut fetched,
                        FlaggedSpan {
                            copy: std::sync::Arc::as_ptr(&r.shadow) as usize,
                            id: r.shadow.id(),
                            first: r.span.first,
                            pieces: r.span.pieces,
                            at: r.at,
                            compared: r.compared,
                        },
                        differs,
                        suspects,
                    );
                }
                fetched.sort_unstable();
                fetched.dedup();
                for r in plan.ranges.iter().filter(|r| !r.picked) {
                    let copy = std::sync::Arc::as_ptr(&r.shadow) as usize;
                    if upcheck::on() {
                        upcheck::declared(r.shadow.id(), r.span.from as usize, r.span.to as usize);
                    }
                    for &(_, piece) in flagged_in_range(&fetched, copy, r.span.first, r.span.pieces) {
                        let p = piece - r.span.first;
                        let (lo, hi) = r.shadow.card_piece(&r.span, p);
                        if lo < hi && !seen.contains(&(copy, lo, hi)) {
                            let key = (r.shadow.id(), r.shadow.span().0 as usize + lo, hi - lo);
                            if fetch.as_ref().is_some_and(|f| f.had.holds(behind, key)) {
                                land::count(land::stat::HAD, 1);
                                land::count(land::stat::HAD_BYTES, (hi - lo) as u64);
                                if land::skip_on() {
                                    continue;
                                }
                            }
                            if land::leave::on() && land::leave::leaves(key.1, key.2) {
                                continue;
                            }
                            if upcheck::on() {
                                upcheck::fetched(r.shadow.id(), lo);
                            }
                            seen.insert((copy, lo, hi));
                            pieces.push((r.shadow.clone(), lo, hi, total));
                            total += (hi - lo) as u64;
                        }
                    }
                    crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
                }
            }
        }
        if land::on() {
            // In the order they are landed, each byte of a copy once.
            let keys: Vec<land::Piece> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)).collect();
            total = 0;
            pieces = land::ordered(&keys)
                .into_iter()
                .map(|(i, title, len)| {
                    let shadow = &pieces[i].0;
                    let lo = title - shadow.span().0 as usize;
                    let at = total;
                    total += len as u64;
                    (shadow.clone(), lo, lo + len, at)
                })
                .collect();
        }
        land::spent(land::stat::GATHER, gathering);
        if fetch.is_none() {
            *fetch = self.make_relay_fetch();
        }
        // On the copy queue a later flight may be at a piece while it is
        // fetched: the pieces come down whole, to be hashed.
        let check = (torn::on() && fetch.as_ref().is_some_and(|f| f.queue.is_some()))
            .then(|| torn::Check::new(plans.iter().map(|p| p.0), differs.unwrap_or_default(), &mut pieces));
        if let Some(check) = &check {
            total = check.total;
        }
        #[cfg(feature = "diagnostics")]
        for (shadow, lo, hi, _) in &pieces {
            traffic::moved(traffic::FETCHED, shadow.span(), std::iter::once((*lo, *hi)));
        }
        // The sends these flights ran behind, all a fetch on the copy queue
        // is known to have run behind.
        let behind = plans.iter().map(|p| p.0.sent_as).max().unwrap_or(0);
        if let Some(f) = fetch.as_mut() {
            // The preceding fetch and its CPU readers finished on this same
            // relay thread before this call; none refers to the old mapping now.
            self.resize_fetch(&mut f.buffer, &mut f.buffer_large_at, total);
            #[cfg(test)]
            membench::RELAY_FETCH.store(f.buffer.as_ref().map_or(0, |b| b.2), Ordering::Relaxed);
        }
        if pieces.is_empty() {
            // Nothing to fetch: every send so far is older than the next
            // fetch, if that goes to the queue the sends went to.
            let after = match fetch.as_ref().is_some_and(|f| f.queue.is_some()) {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        }
        let Some(f) = fetch.as_mut() else {
            fail(format_args!("no list, fence or event to fetch what shaders wrote to the card's memory (VICTORY_RELAY=1)"));
        };
        let Some((buffer, data, _)) = f.buffer.clone() else {
            if !crate::fetchmem::on() {
                fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes, VICTORY_RELAY=1)"));
            }
            // Not fatal: the pieces stay as they
            // were in title memory until a later fetch of them, and the sends
            // so far are older than that fetch, as when there is nothing to
            // fetch.
            crate::fetchmem::skipped("relay", total, pieces.len());
            let after = match f.queue.is_some() {
                true => behind,
                false => *QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()),
            };
            crate::shadow::relay_fetched(after);
            return;
        };
        f.sent += 1;
        let ((allocator, list), fence, event, sent) = (f.list.clone(), f.fence.clone(), f.event, f.sent);
        let copy_queue = f.queue.clone();
        let waiting = std::time::Instant::now();
        // The flights the fetch runs behind: those in the line by now have
        // been given to the queue. On the copy queue, those landed here.
        let ahead = match copy_queue {
            Some(_) => 0,
            None => line().target,
        };
        let wait_for_fetch = || {
            #[cfg(feature = "diagnostics")]
            let started = Instant::now();
            let waiting = fetch_fence_time.is_some().then(Instant::now);
            // SAFETY: this thread owns the event and armed it for this fetch.
            unsafe { WaitForSingleObject(event, INFINITE) };
            #[cfg(feature = "diagnostics")]
            crate::pandora_unified::site("relay readback GPU fence", started.elapsed().as_micros() as u64, 0);
            if let (Some(waiting), Some(elapsed)) = (waiting, fetch_fence_time) {
                *elapsed = waiting.elapsed();
            }
        };
        // SAFETY: the list's last run was waited for by this thread; live
        // buffers (the copies are held by the plans); the fence and the
        // event are this thread's.
        let ran = unsafe {
            (|| -> windows::core::Result<u64> {
                allocator.Reset()?;
                list.Reset(&allocator, None)?;
                gpu_begin!(&list, Ours, "card mirror fetch", false);
                for (shadow, lo, hi, at) in check.as_ref().map_or(&pieces, |c| &c.copies) {
                    gpu_command!(list, Copy, CopyBufferRegion(&buffer, *at, &shadow.buffer, *lo as u64, (*hi - *lo) as u64));
                }
                gpu_close!(list)?;
                let lists = [Some(list.cast::<ID3D12CommandList>()?)];
                let _fetching = crate::timeline::span("landing: fetching pieces");
                if let Some(queue) = &copy_queue {
                    pandora_submitwork::execute(queue, &lists, true);
                    queue.Signal(&fence, sent)?;
                    fence.SetEventOnCompletion(sent, event)?;
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(None);
                    wait_for_fetch();
                    return Ok(behind);
                }
                // In the order of the queue: the sends of title bytes so
                // far are ahead of this fetch, every later one behind it.
                let order = QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner());
                pandora_submitwork::execute(&self.queue, &lists, false);
                let after = *order;
                drop(order);
                self.card_sent();
                self.queue.Signal(&fence, sent)?;
                fence.SetEventOnCompletion(sent, event)?;
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(None);
                wait_for_fetch();
                Ok(after)
            })()
        };
        let after = match ran {
            Ok(after) => after,
            Err(e) => fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e}, VICTORY_RELAY=1)")),
        };
        let us = waiting.elapsed().as_micros() as u64;
        RELAY_STATS[3].fetch_add(us, Ordering::Relaxed);
        {
            use crate::shadow::CARD_STATS;
            CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
            CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
            CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
            CARD_STATS[6].fetch_add(us, Ordering::Relaxed);
        }
        let merging = std::time::Instant::now();
        let _merging = crate::timeline::span("landing: merging fetched pieces");
        let mut written = 0;
        if land::on() {
            let titles: Vec<(usize, usize)> =
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.span().0 as usize + lo, hi - lo)).collect();
            let jobs = land::jobs(&titles);
            let put = std::sync::atomic::AtomicU64::new(0);
            land::each(jobs.len(), &|j| {
                let working = std::time::Instant::now();
                if let Some(check) = &check {
                    for i in jobs[j].clone() {
                        // SAFETY: as below.
                        unsafe { check.look(i, data) };
                    }
                }
                let mut notes = land::Notes::default();
                for run in pieces[jobs[j].clone()].chunk_by(|a, b| std::sync::Arc::ptr_eq(&a.0, &b.0)) {
                    let addressed: Vec<(usize, usize, usize)> =
                        run.iter().map(|(_, lo, hi, at)| (*lo, *hi, data + *at as usize)).collect();
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run, and the next waits
                    // for this call.
                    put.fetch_add(unsafe { run[0].0.land_card(&addressed, after, &mut notes) }, Ordering::Relaxed);
                }
                notes.flush();
                land::spent(land::stat::CARD_ALL, working);
            });
            land::count(land::stat::JOBS, jobs.len() as u64);
            written = put.into_inner();
        } else {
            let mut title = Vec::new();
            for (i, (shadow, lo, hi, at)) in pieces.iter().enumerate() {
                if let Some(check) = &check {
                    // SAFETY: as below.
                    unsafe { check.look(i, data) };
                }
                // SAFETY: the mapping of the fetched bytes, `total` of them;
                // the copy into it has run.
                let gpu = unsafe { std::slice::from_raw_parts((data + *at as usize) as *const u8, hi - lo) };
                let merged = shadow.card_merge_relay(*lo, gpu, after, &mut title);
                shadow.walls_merged(gpu.len(), merged);
                written += merged as u64;
            }
        }
        land::spent(land::stat::CARD, merging);
        COPY_BACK[1].fetch_add(written, Ordering::Relaxed);
        if let Some(f) = fetch.as_mut() {
            if let Some(check) = &check {
                check.done(&mut f.suspects);
            }
            f.had.fetched(
                ahead,
                pieces.iter().map(|(shadow, lo, hi, _)| (shadow.id(), shadow.span().0 as usize + lo, hi - lo)),
            );
        }
        // Sends up to `after` are of no use to any later merge.
        crate::shadow::relay_fetched(after);
    }

    /// [`relay`], on the thread that lands flights: `items` are the first
    /// flights of the line that the card has run.
    /// What their shaders wrote goes into title memory (copies in the
    /// card's memory first, then the others, each byte once whichever
    /// flights declared it); then every flight's ranges are done with;
    /// then each flight's readbacks land in submission order.
    fn relay_land(&self, mut items: Vec<Flight>, fetch: &mut Option<RelayFetch>) {
        let landing = std::time::Instant::now();
        let trace = relay_timing();
        let mut fetch_fence_time = Duration::ZERO;
        let item_count = items.len();
        let mut stage = crate::timeline::span("landing: what is to be looked through");
        {
            if !items.is_empty() {
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items.iter().flat_map(|f| f.order.iter().map(|&i| f.lists[i].host())).collect();
                    fail(format_args!(
                        "host GPU device removed after {} submissions sent ahead (VICTORY_RELAY=1) of {} lists{}{}",
                        items.len(),
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                // relay_worker only hands over flights whose host fences
                // completed. Copy-back uses buffers owned by the flight;
                // its dynamic descriptor slots can already be reused.
                for flight in &mut items {
                    for detached in &mut flight.lists {
                        detached.release_landed_slots();
                    }
                }
                let plans: Vec<(&CardPlan, u64)> = items.iter().filter_map(|f| Some((f.card.as_ref()?, f.fence))).collect();
                stage.next("landing: copies in the card's memory");
                self.relay_card_back(&plans, fetch, trace.then_some(&mut fetch_fence_time));
                stage.next("landing: ranges done with");
                let finishing = std::time::Instant::now();
                // Only now, and flight by flight: a range another flight
                // in the air declared too stays closed to refreshes.
                for flight in &items {
                    for (shadow, ranges) in &flight.back {
                        shadow.copy_back_done(ranges);
                    }
                }
                crate::land::spent(crate::land::stat::DONE, finishing);
                COPY_BACK[0].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
                RELAY_STATS[0].fetch_add(1, Ordering::Relaxed);
                RELAY_STATS[1].fetch_add(items.len() as u64, Ordering::Relaxed);
            }
        }
        // In the order given: what tells the title the card is done.
        stage.next("landing: read-backs, telling the title");
        let mut last = 0;
        let mut landed = Vec::new();
        let mut telling = std::time::Instant::now();
        let copy_back_time = trace.then(|| telling.duration_since(landing));
        crate::pandora_native_heap::return_batch(|| {
            for mut flight in items {
                last = flight.number;
                for &i in &flight.order {
                    read_backs(flight.lists[i].host());
                }
                #[cfg(feature = "diagnostics")]
                let started = Instant::now();
                if let Some(card) = flight.card {
                    self.card_done(card);
                }
                if let Some(own) = flight.own {
                    own.landed();
                }
                for detached in &mut flight.lists {
                    detached.release_tables();
                    detached.release_scratch();
                }
                landed.push((flight.lists, flight.order));
                #[cfg(feature = "diagnostics")]
                crate::pandora_unified::site("retire landed list resources", started.elapsed().as_micros() as u64, 0);
                telling = crate::land::spent(crate::land::stat::READ_BACKS, telling);
            }
        });
        let retire_started = trace.then(Instant::now);
        if last > 0 {
            FINISHED.store(last, Ordering::Release);
            bury(last);
        }
        let retire_time = retire_started.map(|start| start.elapsed());
        stage.next("landing: the rest");
        self.log_messages();
        crate::land::spent(crate::land::stat::REST, telling);
        RELAY_STATS[4].fetch_add(landing.elapsed().as_micros() as u64, Ordering::Relaxed);
        let line_started = trace.then(Instant::now);
        {
            let mut line = line();
            let Line {
                line: items,
                written,
                narrow,
                lists,
                settling,
                poke,
                landed: kept,
                landing,
                landed_items,
                taking,
                ..
            } = &mut *line;
            kept.extend(landed);
            *landed_items += std::mem::take(taking);
            landing.clear();
            // What is still in the air, from the flights that are.
            written.clear();
            narrow.clear();
            *lists = 0;
            let mut ranges = Vec::new();
            let mut narrowed = Vec::new();
            for flight in items.iter() {
                *lists += flight.order.len().max(1);
                ranges.extend(flight.back.iter().flat_map(|(_, r)| r.iter().copied()));
                ranges.extend(flight.texture_back_ranges.iter().copied());
                if lazy::narrow() {
                    narrowed.extend(flight.texture_back_ranges.iter().copied());
                    for (shadow, r) in &flight.back {
                        if lazy::on(shadow) {
                            for &(from, to) in r {
                                lazy::hot_within(shadow, from, to, &mut narrowed);
                            }
                        } else {
                            narrowed.extend(r.iter().copied());
                        }
                    }
                }
            }
            join_ranges(written, ranges);
            join_ranges(narrow, narrowed);
            *settling = false;
            // The landed lists are reset, and what queues hold looked at,
            // by the helper thread (they take locks a waiter may hold).
            *poke = true;
        }
        LINE_MOVED.notify_all();
        LINE_LANDED.notify_all();
        if let (Some(copy_back_time), Some(retire_time), Some(line_started)) =
            (copy_back_time, retire_time, line_started)
        {
            let finished = Instant::now();
            let total = finished.duration_since(landing);
            if total >= Duration::from_millis(5) {
                tracing::info!(
                    items = item_count,
                    last_flight = last,
                    total_us = total.as_micros() as u64,
                    copy_back_cpu_us = copy_back_time.saturating_sub(fetch_fence_time).as_micros() as u64,
                    fetch_fence_us = fetch_fence_time.as_micros() as u64,
                    publish_us = total.saturating_sub(copy_back_time).as_micros() as u64,
                    retire_us = retire_time.as_micros() as u64,
                    line_update_us = finished.duration_since(line_started).as_micros() as u64,
                    "slow relay landing"
                );
            }
        }
    }

    /// After a submission ran, for copies in the card's memory: the pieces
    /// of the declared ranges that the compare found differing (all of a
    /// range it did not compare) are fetched, with one more wait for the
    /// card, and what shaders wrote in them goes into title memory.
    /// `submitted` is the last value signalled on the fence. `seen` holds
    /// the pieces fetched already since the card was last waited for
    /// (several submissions settled together name the same ones).
    fn card_back(
        &self,
        plan: &CardPlan,
        submitted: &mut u64,
        seen: &mut std::collections::HashSet<(usize, usize, usize)>,
    ) {
        if plan.ranges.is_empty() {
            return;
        }
        let Some(shared) = CARD_SHARED.get() else {
            return;
        };
        let mut work = CARD_WORK.lock().unwrap_or_else(|e| e.into_inner());
        let Some(work) = work.as_mut() else {
            return;
        };
        // SAFETY: the mapping of the results, which the compare (it has
        // run) wrote.
        let differs = unsafe { std::slice::from_raw_parts(shared.differs.1 as *const u32, (shared.differs.2 / 4) as usize) };
        // The pieces to fetch: the range, the offsets in its copy, and
        // where the bytes come down.
        let mut pieces: Vec<(usize, usize, usize, u64)> = Vec::new();
        let mut total = 0u64;
        plan.picked_found(differs);
        plan.lazy_found(differs);
        plan.check_gpu_ro(differs);
        for (i, r) in plan.ranges.iter().enumerate().filter(|(_, r)| !r.picked) {
            for p in 0..r.span.pieces {
                if r.compared && !torn::flagged(differs[(r.at + p) as usize]) {
                    continue;
                }
                let (lo, hi) = r.shadow.card_piece(&r.span, p);
                if lo < hi && seen.insert((std::sync::Arc::as_ptr(&r.shadow) as usize, lo, hi)) {
                    pieces.push((i, lo, hi, total));
                    total += (hi - lo) as u64;
                }
            }
            crate::shadow::CARD_STATS[2].fetch_add(u64::from(r.span.pieces), Ordering::Relaxed);
        }
        let mut written = vec![0usize; plan.ranges.len()];
        // Serialized by CARD_WORK and the submission lock; the previous copy
        // fence and CPU merge were waited for before returning.
        self.resize_fetch(&mut work.fetched, &mut work.fetched_large_at, total);
        if !pieces.is_empty() {
            let Some((fetched, data, _)) = &work.fetched else {
                if !crate::fetchmem::on() {
                    fail(format_args!("no memory to fetch what shaders wrote to the card's memory ({total} bytes)"));
                }
                // Not fatal: nothing is merged, and
                // the pieces stay as they were in title memory until a later
                // fetch of them.
                crate::fetchmem::skipped("card back", total, pieces.len());
                return;
            };
            let waiting = std::time::Instant::now();
            let (allocator, list) = &work.fetch;
            // SAFETY: the list's last run was waited for; live buffers; the
            // fence and event are ours, under the submission lock.
            let ran = unsafe {
                (|| -> windows::core::Result<()> {
                    allocator.Reset()?;
                    list.Reset(allocator, None)?;
                    gpu_begin!(list, Ours, "card mirror fetch", false);
                    for &(i, lo, hi, at) in &pieces {
                        gpu_command!(list, Copy, CopyBufferRegion(fetched, at, &plan.ranges[i].shadow.buffer, lo as u64, (hi - lo) as u64));
                    }
                    gpu_close!(list)?;
                    pandora_submitwork::execute(&self.queue, &[Some(list.cast()?)], false);
                    self.card_sent();
                    *submitted += 1;
                    pandora_async_compute::direct_signal(self, *submitted)?;
                    let was_working = working(false);
                    pandora_async_compute::wait_flight(self, *submitted, self.event, "card mirror readback");
                    stood(waiting);
                    working(was_working);
                    Ok(())
                })()
            };
            if let Err(e) = ran {
                fail(format_args!("what shaders wrote to the card's memory could not be fetched ({e})"));
            }
            {
                use crate::shadow::CARD_STATS;
                CARD_STATS[3].fetch_add(pieces.len() as u64, Ordering::Relaxed);
                CARD_STATS[4].fetch_add(total, Ordering::Relaxed);
                CARD_STATS[5].fetch_add(1, Ordering::Relaxed);
                CARD_STATS[6].fetch_add(waiting.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            if wide_merge() && pieces.len() >= 8 {
                // The pieces are apart from one another (each its own bytes
                // of its copy and of title memory): several at a time.
                let fetched = *data;
                let counts: std::sync::Arc<Vec<std::sync::atomic::AtomicUsize>> =
                    std::sync::Arc::new((0..plan.ranges.len()).map(|_| std::sync::atomic::AtomicUsize::new(0)).collect());
                let each = pieces.len().div_ceil(8);
                let jobs: Vec<Box<dyn FnOnce() + Send>> = pieces
                    .chunks(each)
                    .map(|chunk| {
                        let chunk: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, usize, usize, u64)> =
                            chunk.iter().map(|&(i, lo, hi, at)| (plan.ranges[i].shadow.clone(), i, lo, hi, at)).collect();
                        let counts = counts.clone();
                        Box::new(move || {
                            let mut title = Vec::new();
                            for (shadow, i, lo, hi, at) in chunk {
                                // SAFETY: the mapping of the fetched bytes;
                                // the copy into it has run, and the caller
                                // waits for this job.
                                let gpu = unsafe { std::slice::from_raw_parts((fetched + at as usize) as *const u8, hi - lo) };
                                let merged = shadow.card_merge(lo, gpu, &mut title);
                                shadow.walls_merged(gpu.len(), merged);
                                counts[i].fetch_add(merged, Ordering::Relaxed);
                            }
                        }) as Box<dyn FnOnce() + Send>
                    })
                    .collect();
                crate::shadow::wide_run(jobs);
                for (written, count) in written.iter_mut().zip(counts.iter()) {
                    *written += count.load(Ordering::Relaxed);
                }
            } else {
                let mut title = Vec::new();
                for &(i, lo, hi, at) in &pieces {
                    // SAFETY: the mapping of the fetched bytes, `total` of
                    // them; the copy into it has run.
                    let gpu = unsafe { std::slice::from_raw_parts((*data + at as usize) as *const u8, hi - lo) };
                    let merged = plan.ranges[i].shadow.card_merge(lo, gpu, &mut title);
                    plan.ranges[i].shadow.walls_merged(gpu.len(), merged);
                    written[i] += merged;
                }
            }
        }
        for (r, written) in plan.ranges.iter().zip(written) {
            COPY_BACK[1].fetch_add(written as u64, Ordering::Relaxed);
            let (from, to) = r.declared;
            #[cfg(feature = "diagnostics")]
            crate::copystat::compared(from, to - from, written);
            let _ = (from, to);
        }
    }

    /// Runs closed lists and waits for them, and with [`late`] for
    /// everything sent to the card before them, which is settled first.
    pub(crate) fn execute(&self, runs: &[&HostList]) {
        let _ = self.submit(runs, false);
    }

    /// Runs a closed internal upload list and waits for its GPU fence.
    pub(crate) fn execute_sync_internal(&self, list: &HostList) {
        let _ = self.submit(&[list], false);
    }

    /// Probe only (`upscaler-check --combined`, `VICTORY_CHECK_SR_ASYNC=1`):
    /// a closed list of raw barriers and SDK calls goes to the direct queue
    /// behind everything sent before it and is not waited for; `fence` is
    /// signalled with `value` once it has run. No host state tracking or
    /// settling applies: the caller keeps the list's resources alive and
    /// waits for `value` before resetting the list or releasing them. Later
    /// work on the same queue (the compositor's present) runs after it.
    pub(crate) fn execute_unwaited(&self, list: &HostList, fence: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
        // One sender at a time, as for every other submission to this queue.
        let _order = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        pandora_async_compute::before_direct_access(self);
        // SAFETY: a closed list on our queue; the caller keeps it and what it names alive until `value`.
        unsafe {
            gpu_execute!(self.queue, &[Some(list.list.cast()?)]);
            // Execution has already been submitted. Returning an error here
            // would let the caller release resources without a completion
            // marker. Use the host's fatal GPU path; do not unwind teardown.
            if let Err(e) = self.queue.Signal(fence, value) {
                fail(format_args!("combined SR: queue Signal({value}) failed after submission: {e}"));
            }
            Ok(())
        }
    }

    /// Issue the engine worker's packet before its callbacks release it.
    pub(crate) fn execute_engine_packet(
        &self, lists: Vec<crate::list::Detached>, order: Vec<usize>,
    ) -> Option<pandora_async_compute::Point> {
        if order.is_empty() {
            crate::list::recycle(lists, &order);
            return None;
        }
        late_threads();
        let sent = {
            let runs: Vec<&HostList> = order.iter().map(|&i| lists[i].host()).collect();
            self.submit(&runs, true)
        };
        let Some((mut submitted, sent)) = sent else {
            crate::list::recycle(lists, &order);
            return None;
        };
        let target = *submitted;
        let point = sent.point;
        for &index in &order {
            let list = lists[index].host();
            let mut deferred = list.deferred();
            if deferred.engine_timestamps.is_empty() && deferred.engine_progress.is_empty() {
                continue;
            }
            let completion = point.map_or_else(
                || pandora_async_compute::NativeWait { fence: self.fence.clone(), value: target },
                pandora_async_compute::packet_completion,
            );
            if !deferred.engine_timestamps.is_empty() {
                let frequency = pandora_async_compute::timestamp_frequency(self, list.kind);
                for timestamp in &deferred.engine_timestamps {
                    timestamp.publish(Some(completion.clone()), frequency);
                }
            }
            for marker in deferred.engine_progress.drain(..) {
                marker.publish(completion.clone());
            }
        }
        // Where the old way had just copied what the lists read.
        #[cfg(feature = "diagnostics")]
        pandora_inflight::sent(*submitted, order.iter().map(|&i| lists[i].host()));
        #[cfg(feature = "diagnostics")]
        if crate::pandora_native_heap::trace::enabled() {
            for list in &lists {
                for usage in &list.host().deferred().native_heap_uses {
                    usage.flight(sent.number);
                }
            }
        }
        let after = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        let flight = crate::copystat::SubmitStage::Flight.measure();
        let card = sent.card;
        {
            let mut line = line();
            line.joined(&sent.back, &sent.texture_back_ranges);
            let Line { line: items, lists: flying, target, .. } = &mut *line;
            *flying += order.len();
            *target = *submitted;
            items.push(Flight {
                number: sent.number,
                fence: *target,
                lists,
                order,
                card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
            });
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        RELAY_MOVED.notify_one();
        #[cfg(feature = "diagnostics")]
        drop(flight);
        if !relay() {
            LINE_MOVED.notify_one();
        }
        drop(submitted);
        AFTER_SEND.fetch_add(after.elapsed().as_nanos() as u64, Ordering::Relaxed);
        point
    }

    /// Sends `list`, a closed list of ours (the present's copy), as a
    /// flight ([`late_free_present`]): not waited for, settled with the
    /// others. The caller keeps the list and does not reset it before the
    /// submission whose number comes back has finished ([`FINISHED`]). The
    /// second value identifies the GPU packet for readers of its results.
    fn execute_own(&self, list: &HostList) -> (u64, u64) {
        late_threads();
        let Some((submitted, sent)) = self.submit(&[list], true) else {
            return (0, 0);
        };
        let number = sent.number;
        let packet = *submitted;
        {
            let mut line = line();
            line.joined(&sent.back, &sent.texture_back_ranges);
            let Line { line: items, lists: flying, target, .. } = &mut *line;
            *flying += 1;
            *target = *submitted;
            items.push(Flight {
                number,
                fence: *target,
                lists: Vec::new(),
                order: Vec::new(),
                card: sent.card,
                back: sent.back,
                own: sent.own,
                texture_back_ranges: sent.texture_back_ranges,
            });
        }
        LATE_STATS[0].fetch_add(1, Ordering::Relaxed);
        LINE_MOVED.notify_one();
        RELAY_MOVED.notify_one();
        drop(submitted);
        (number, packet)
    }

    /// Waits for the card to run every flight in the air ([`late`]) and
    /// does what they left to do, as [`Host::execute`] does for one
    /// submission after its wait: the pieces their shaders wrote in copies
    /// in the card's memory are fetched and merged (each once), the ranges
    /// they declared in the other copies are compared and copied back
    /// (each byte once, whichever flights declared it), and then, in the
    /// order they were given: their readbacks. The caller supplies the
    /// submission lock and the reason for settling.
    ///
    /// Everything in the air is settled, never the first flights alone:
    /// the merge writes the copies' CPU side, which a flight still on the
    /// card may be writing too.
    #[track_caller]
    fn settle(&self, submitted: &mut u64, why: usize) {
        if !late() {
            return;
        }
        if relay() {
            // Nothing is settled here: the thread that lands flights does
            // it, in order, and this waits until nothing is in the air and
            // nothing is being landed. Every point that settled before
            // comes here, so each still sees title memory, fences and
            // bottom-of-pipe values as after a settle.
            relay_wait(why, |line| line.line.is_empty() && !line.settling);
            return;
        }
        let was_working = working(true);
        let _settling = crate::timeline::span("settling flights");
        let mut counted = false;
        loop {
            let items = {
                let mut line = line();
                if line.line.is_empty() {
                    line.settling = false;
                    break;
                }
                line.settling = true;
                line.written.clear();
                line.narrow.clear();
                line.lists = 0;
                std::mem::take(&mut line.line)
            };
            let flights = items.len();
            if !counted {
                counted = true;
                LATE_STATS[1].fetch_add(1, Ordering::Relaxed);
                LATE_STATS[why].fetch_add(1, Ordering::Relaxed);
            }
            LATE_STATS[11].fetch_add(flights as u64, Ordering::Relaxed);
            if flights > 0 {
                submitting(2, flights);
                let waiting = std::time::Instant::now();
                working(false);
                {
                    #[cfg(feature = "diagnostics")]
                    let _card = crate::timeline::card_wait(Some(*submitted));
                    // SAFETY: the submission lock holds the host event, and
                    // `submitted` is the last fence value signalled.
                    unsafe { pandora_async_compute::wait_through(self, *submitted, self.event, "settling flights") };
                }
                stood(waiting);
                working(true);
                let gpu = waiting.elapsed();
                #[cfg(feature = "diagnostics")]
                crate::pandora_unified::site("non-relay settle for GPU fence", gpu.as_micros() as u64, 0);
                LATE_STATS[12].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                LATE_WAITED[why.min(10)].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::card_waited(gpu.as_micros() as u64, || {
                    format!("{flights} submissions sent ahead, settled together")
                });
                // SAFETY: a plain query.
                if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
                    let runs: Vec<&HostList> = items
                        .iter()
                        .flat_map(|f| f.order.iter().map(|&i| f.lists[i].host()))
                        .collect();
                    fail(format_args!(
                        "host GPU device removed after {flights} submissions sent ahead (VICTORY_LATE_WAIT=1) of {} lists{}{}",
                        runs.len(),
                        self.removal_data(&runs),
                        last_notes(&runs)
                    ));
                }
                submitting(3, flights);
                let copying = std::time::Instant::now();
                let mut seen = std::collections::HashSet::new();
                let mut back: Vec<Declared> = Vec::new();
                for flight in &items {
                    if let Some(card) = flight.card.as_ref() {
                        self.card_back(card, submitted, &mut seen);
                    }
                    for (shadow, ranges) in &flight.back {
                        match back.iter_mut().find(|(s, _)| std::sync::Arc::ptr_eq(s, shadow)) {
                            Some((_, all)) => {
                                for range in ranges {
                                    if !all.contains(range) {
                                        all.push(*range);
                                    }
                                }
                            }
                            None => back.push((shadow.clone(), ranges.clone())),
                        }
                    }
                }
                hand_back(&back);
                COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
            }
            // In the order given: what tells the title the card is done.
            let mut last = 0;
            let mut landed = Vec::new();
            for mut flight in items {
                last = flight.number;
                for &i in &flight.order {
                    read_backs(flight.lists[i].host());
                }
                if let Some(card) = flight.card {
                    self.card_done(card);
                }
                for detached in &mut flight.lists {
                    detached.release_tables();
                    detached.release_scratch();
                }
                landed.push((flight.lists, flight.order));
            }
            if last > 0 {
                FINISHED.store(last, Ordering::Release);
                bury(last);
            }
            line().landed.extend(landed);
        }
        if counted {
            self.log_messages();
            submitting(0, 0);
            // What was settled may be what a queue stands at, and the
            // caller may not be one that looks (a read-back, a present).
            if why != WHY_CARD_DONE {
                line().poke = true;
                LINE_MOVED.notify_one();
            }
        }
        working(was_working);
    }

    /// Record host preparation and issue the closed packet. Work that must
    /// land after GPU completion comes back with the submission lock held.
    fn submit<'a>(&'a self, runs: &[&HostList], late: bool) -> Option<(std::sync::MutexGuard<'a, u64>, Sent)> {
        // With `VICTORY_COMING_AT_SUBMIT=1`, what the heap pass beside the
        // recording finds is waited for here, ahead of the submission lock,
        // and not at the list's close, where a recording thread waited for
        // it with the title's Close call held. The descriptors are read
        // once the list runs.
        if coming_at_submit() {
            for list in runs {
                list.take_coming();
            }
        }
        let called = std::time::Instant::now();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_begins();
        #[cfg(feature = "diagnostics")]
        let _work = crate::copystat::SubmissionWorkScope::begin();
        // Serialize preparation and queue submission.
        let mut stage = crate::timeline::span("submit: the submission lock");
        let mut timing = (late && submission_timing()).then(|| SubmissionTiming::new(called, runs.len()));
        let mut next = |name| {
            stage.next(name);
            if let Some(timing) = &mut timing {
                timing.next(name);
            }
        };
        #[cfg(feature = "diagnostics")]
        let locking = crate::copystat::SubmitStage::Lock.measure();
        let mut submitted = self.submitted.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "diagnostics")]
        drop(locking);
        let engine_packet = pandora_async_compute::engine_packet();
        next("submit: upscaling bookkeeping");
        // Upscalings these lists recorded, in submission order: the next
        // present tags the latest (frame generation).
        for run in runs {
            let id = run.take_upscale();
            if crate::streamline::fsr::ml_active() {
                let camera = std::mem::take(&mut run.deferred().framegen_camera);
                crate::streamline::submitted(id, Some(camera));
            } else if id != 0 {
                crate::streamline::submitted(id, None);
            }
            let id = run.take_hudless();
            if id != 0 {
                crate::streamline::hudless_submitted(id);
            }
        }
        let was_working = working(true);
        submitting(1, runs.len());
        // The round of the heaps' records asked for when the title submitted
        // these lists, if that is known (`crate::heap_marks`, 0: not).
        let heaps_mark = if late { crate::heap_marks::needed() } else { 0 };
        // Else with [`heap_sync_first`]: the heaps' records begun now, beside
        // the planning of steps done on the card and the look at flights.
        let first_heaps = (late && heaps_mark == 0 && heap_sync_first()).then(crate::descriptor::begin_sync_heaps);
        let ahead = Split::begin();
        SPLIT[11].fetch_add(called.elapsed().as_nanos() as u64, Ordering::Relaxed);
        let mut batch = Batch::reused();
        next("submit: steps given to the card");
        // Flights in the air ([`late`]): a submission that is waited for
        // settles them first, one sent ahead only if preparing it reads
        // what they write.
        // Or the reads are done on the card, behind the flights.
        // The engine worker must reach the native signals in future packets.
        // A host-mirror range or housekeeping sweep cannot gate that worker.
        let own = if late { self.card_steps(runs) } else { None };
        ahead.part(12);
        next("submit: waiting for flights it reads from");
        let mut waited_for_flights = false;
        // Fills left to [`beside`].
        let mut put_beside: Vec<(usize, usize)> = Vec::new();
        if !late {
            self.settle(&mut submitted, WHY_SYNC);
        } else if !engine_packet && own.is_none()
            && let Some(why) = late_blocked(runs)
        {
            waited_for_flights = true;
            #[cfg(feature = "diagnostics")]
            let seen = if fill_wait::on() { fill_wait::before(&line().written.clone(), runs) } else { Vec::new() };
            if relay_exact()
                && why == WHY_READ
                && let Some(steps) = beside::steps(&self.device, runs)
            {
                put_beside = steps;
            } else if relay_exact() && why == WHY_READ {
                // Only until the flights that may write what is read have
                // landed: their copy-back's end, not the card's other work.
                relay_wait(why, |line| {
                    blocked_by(line.blocking(), runs, false).is_none() && !card_steps::copied_read(&card_steps::copies(line), runs)
                });
            } else {
                self.settle(&mut submitted, why);
            }
            #[cfg(feature = "diagnostics")]
            fill_wait::after(seen);
        }
        ahead.part(13);
        // Descriptors the title copied into placed heaps directly, before
        // command lists that index those slots are submitted. (Begun first:
        // again after a wait for flights, whose landings wrote title memory,
        // as the round began here saw them; the first is not waited for.)
        // With a mark (`crate::heap_marks`): that round, unless the
        // submission waited for flights, whose landings came after it.
        let heaps_synced = match first_heaps {
            Some(first) if !waited_for_flights => {
                HEAP_SYNC_FIRST[0].fetch_add(1, Ordering::Relaxed);
                first
            }
            first => {
                if let Some(first) = first {
                    HEAP_SYNC_FIRST[1].fetch_add(1, Ordering::Relaxed);
                    std::mem::forget(first);
                }
                if heaps_mark != 0 && !waited_for_flights {
                    crate::descriptor::begin_sync_heaps_after(heaps_mark)
                } else {
                    crate::descriptor::begin_sync_heaps()
                }
            }
        };
        // That list runs first, and is one of the submission's from here on.
        let with: Vec<&HostList>;
        let runs = match &own {
            Some(own) => {
                with = std::iter::once(own.list()).chain(runs.iter().copied()).collect();
                &with[..]
            }
            None => runs,
        };
        // Engine dispatches take the worker's original Execute boundaries,
        // including boundaries that let buffer state decay between parts.
        // Engine packets ignore `exclusive` in `Dependencies::collect`, so skip
        // scanning every command list when `engine_packet()` is already set.
        let mut compute = pandora_async_compute::enabled().then(|| {
            let exclusive = if pandora_async_compute::engine_packet() {
                false
            } else {
                runs.iter().any(|list| list.has_engine_dispatch())
                    || own.is_some()
                    || !late
                    || pandora_async_compute::title_kind().is_none()
            };
            pandora_async_compute::Dependencies::collect(runs, exclusive)
        });
        next("submit: the sweep");
        let behind = late && flying();
        // Before this submission counts as started: what the sweep lets go
        // of is named by no list, and nothing runs now (behind flights the
        // sweep waits for a submission that finds none in the air: there is
        // one at every present).
        static SWEPT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        if !behind {
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if late_free_present()
            && now_ms() > SWEPT.load(Ordering::Relaxed) + self.sweep_every_ms()
            && sweep_ahead()
            && !upcheck::on()
        {
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        } else if !engine_packet && late_free_present() && now_ms() > SWEPT.load(Ordering::Relaxed) + self.sweep_every_ms() {
            // With the present sent ahead nothing else brings a moment
            // with nothing in the air: one is made for the sweep.
            {
                let _wait = crate::timeline::span("sweep: drain flights");
                self.settle(&mut submitted, WHY_SYNC);
            }
            if upcheck::on() {
                upcheck::at_rest(self);
            }
            sweep();
            SWEPT.store(now_ms(), Ordering::Relaxed);
        }
        let behind = late && flying();
        next("submit: gathering what to ask about");
        // The helpers awake from here to the end (`VICTORY_PASSES_HOT`,
        // `crate::shadow::passes_hot_us`): this submission's passes find
        // them so, the waking overlapping the asking below.
        let _hot = crate::shadow::hot();
        let this_submission = STARTED.fetch_add(1, Ordering::AcqRel) + 1;
        #[cfg(feature = "diagnostics")]
        if crate::pandora_texaudit::active() {
            for list in runs {
                for geometry in list.deferred().geometry.values() {
                    geometry.audit_submission(this_submission);
                }
            }
        }
        if crate::pandora_engine_dynamic::enabled() {
            let frame = crate::frame::current();
            for list in runs {
                for block in list.deferred().dynamic_blocks.values() {
                    block.submitted(this_submission, frame);
                }
            }
        }
        // The ranges shaders write are counted for it (with the relay).
        crate::shadow::preparing(this_submission);
        let started = std::time::Instant::now();
        ahead.part(14);
        #[cfg(feature = "diagnostics")]
        let lock = (started - called).as_micros() as u64;
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::Submissions, 1);
        let mut scratch = SubmitScratchGuard(self.submit_scratch.lock().unwrap_or_else(|e| e.into_inner()));
        let SubmitScratch { lists, firsts, planned } = &mut *scratch.0;
        lists.clear();
        lists.reserve(2 * runs.len());
        // Where each run's lists start in `lists`.
        firsts.clear();
        firsts.reserve(runs.len());
        planned.clear();
        // The tile calls of streamed textures, by the run that needs them
        // (`crate::pandora_pagetiles`): made on the queue just before that run.
        let mut tiles = Vec::new();
        let mut page_publications = Vec::new();
        let split = Split::begin();
        // The time a settle of flights takes inside this preparing: the
        // wait for the card and the copy-back have their own places on the
        // frame line (run 92 showed them twice, "preparing" 250 ms for 135).
        let mut settled = std::time::Duration::ZERO;
        // Publish pending CPU descriptor writes before staging consumes them.
        crate::watch::ask_once(&[]);
        if upcheck::on() {
            upcheck::order(runs);
        }
        split.part(1);
        // What flights in the air may write.
        let air = line().written.clone();
        next("submit: refreshes ahead of writes");
        if refresh_front() {
            batch.refresh_front(runs);
        }
        next("submit: the lists' steps");
        batch.forwards = place::forwards(&air, runs);
        for (n, list) in runs.iter().enumerate() {
            #[cfg(feature = "diagnostics")]
            let steps = crate::copystat::SubmitStage::Steps.measure();
            list.run_deferred(&mut batch, &air, n, |i| {
                own.as_ref().is_some_and(|own| own.takes(list, i)) || beside::has(&put_beside, list, i)
            });
            #[cfg(feature = "diagnostics")]
            drop(steps);
            #[cfg(feature = "diagnostics")]
            let streamed = crate::copystat::SubmitStage::Streamed.measure();
            let mut calls = list.sync_streamed();
            #[cfg(feature = "diagnostics")]
            drop(streamed);
            #[cfg(feature = "diagnostics")]
            let pages = crate::copystat::SubmitStage::PagePool.measure();
            if !(late && engine_packet) {
                let (page_calls, _) = list.drain_page_pool(false);
                calls.extend(page_calls);
            } else {
                #[cfg(feature = "diagnostics")]
                list.attach_page_pool_probes();
            }
            #[cfg(feature = "diagnostics")]
            drop(pages);
            if !calls.is_empty() {
                tiles.push((n, calls));
            }
            // (None unless `VICTORY_PRELUDE_UPLOADS=1`.)
            let uploads = list.prelude_uploads(&mut batch);
            #[cfg(feature = "diagnostics")]
            for (upload, _) in &uploads {
                upload.audit_reader(this_submission);
            }
            #[cfg(feature = "diagnostics")]
            let planning = crate::copystat::SubmitStage::PreludePlan.measure();
            let plan = list.prelude_plan(uploads);
            #[cfg(feature = "diagnostics")]
            drop(planning);
            if let Some(plan) = plan {
                if let Some(deps) = &mut compute {
                    deps.exclusive |= !plan.tr.is_empty() || !plan.aliasing.is_empty();
                }
                planned.push(PreludeWork {
                    run: n,
                    plan: Mutex::new(Some(pandora_submitwork::SendPreludePlan(plan))),
                    recorded: Mutex::new(None),
                });
            }
        }
        if late && engine_packet && crate::pandora_pagebuf::enabled() {
            #[cfg(feature = "diagnostics")]
            let _pages = crate::copystat::SubmitStage::PagePool.measure();
            let (page_calls, publication) = crate::pandora_pagebuf::drain();
            if !page_calls.is_empty() || publication.is_some() {
                page_publications.push(pandora_submitwork::PagePublication {
                    tiles: page_calls.into_iter().map(crate::pandora_pagetiles::TilePlan::encode).collect(),
                    data: publication,
                });
            }
        }
        if planned.len() >= 2 && wide_refresh() {
            #[cfg(feature = "diagnostics")]
            let _recording = crate::copystat::SubmitStage::InlinePrelude.measure();
            crate::shadow::wide_each_scoped(planned.len(), 1, &|lo, hi| {
                for work in &planned[lo..hi] {
                    if let Some(plan) = work.plan.lock().unwrap_or_else(|e| e.into_inner()).take() {
                        let done = plan.0.record(this_submission);
                        *work.recorded.lock().unwrap_or_else(|e| e.into_inner()) = Some(pandora_submitwork::SendRecordedPrelude(done));
                    }
                }
            });
        } else {
            for work in planned.iter_mut() {
                if let Some(plan) = work.plan.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
                    #[cfg(feature = "diagnostics")]
                    let _recording = crate::copystat::SubmitStage::InlinePrelude.measure();
                    *work.recorded.get_mut().unwrap_or_else(|e| e.into_inner()) =
                        Some(pandora_submitwork::SendRecordedPrelude(plan.0.record(this_submission)));
                }
            }
        }
        let mut preludes = planned.iter_mut().peekable();
        for (n, list) in runs.iter().enumerate() {
            firsts.push(lists.len());
            let mut after = None;
            if let Some(work) = preludes.next_if(|work| work.run == n)
                && let Some(done) = work.recorded.get_mut().unwrap_or_else(|e| e.into_inner()).take()
            {
                lists.push(Some(done.0.list));
                after = done.0.after;
            }
            lists.push(list.closed_commands());
            if after.is_some() {
                lists.push(after);
            }
        }
        debug_assert!(preludes.next().is_none());
        let tiles: pandora_submitwork::TileBatches = {
            let _packing = crate::timeline::span("packing tile mapping arguments");
            tiles.into_iter()
                .map(|(at, plans)| (at, plans.into_iter().map(crate::pandora_pagetiles::TilePlan::encode).collect()))
                .collect()
        };
        batch.fill();
        next("submit: the last refreshes");
        batch.refresh_textures();
        crate::watch::ask_once_end();
        split.part(2);
        split.part(3);
        next("submit: copies in the card's memory");
        // Copies in the card's memory: what changed on their CPU side goes
        // up ahead of the lists, and a compare of what the shaders may
        // write follows them in the same submission.
        let flown = late && relay();
        if flown && self.card_results_low() {
            let settling = std::time::Instant::now();
            self.settle(&mut submitted, WHY_MOST);
            settled += settling.elapsed();
        }
        // What shaders may write through views they pick: last, so that no
        // refresh of this submission leaves it alone.
        let picked = crate::picked::declare(runs);
        if let Some(deps) = &mut compute {
            for (shadow, ..) in &picked.written {
                deps.buffer_write(&shadow.buffer);
            }
        }
        for (shadow, at, len) in &picked.written {
            shadow.writing(*at, *len);
            crate::pandora_engine_dynamic::gpu_write(*at as u64, *len as u64);
        }
        let declared = Vec::new();
        let card = self.card_before(&declared, &picked, flown);
        // (Before anything writes the copies again.)
        // The sends are taken: from here on the references hold what the
        // copies in the lists put.
        for (shadow, at, bytes) in batch.placed.drain(..) {
            shadow.placed_copy(at, &bytes);
        }
        if let Some(check) = card.as_ref().and_then(|c| c.check.clone()) {
            lists.push(Some(check));
        }
        split.part(4);
        let engine_ticket = if crate::pandora_engine_address::active() || crate::pandora_native_heap::publication::live() {
            runs.iter().map(|list| list.deferred().engine_ticket).max().unwrap_or(0)
        } else {
            0
        };
        next("submit: waiting for the heaps' records");
        let heaps_began = std::time::Instant::now();
        drop(heaps_synced);
        if crate::heap_marks::on() {
            crate::heap_marks::heaps_waited(heaps_began.elapsed().as_nanos() as u64);
        }
        // The slots that waited for a texture's host copy, before the
        // lists that may read them run.
        crate::descriptor::make_waiting();
        split.part(15);
        let prepared = std::time::Instant::now();
        next("submit: sending");
        if compute.is_none() || !late {
            crate::pandora_engine_upload::before_send(&self.device, &self.queue, engine_ticket);
        }
        // When it runs on the card, for the timeline.
        #[cfg(feature = "diagnostics")]
        let stamp = stamps::take();
        #[cfg(feature = "diagnostics")]
        if let Some((ahead, behind)) = stamp.and_then(stamps::lists) {
            lists.insert(0, Some(ahead));
            lists.push(Some(behind));
            firsts.iter_mut().for_each(|first| *first += 1);
        }
        #[cfg(feature = "diagnostics")]
        let sending = crate::timeline::ticks();
        if late {
            *submitted += 1;
            #[cfg(feature = "diagnostics")]
            if let Some([front, behind]) = self.span_lists(*submitted) {
                lists.insert(0, Some(front));
                lists.push(Some(behind));
                firsts.iter_mut().for_each(|first| *first += 1);
            }
            let tiles = tile_places(tiles, &firsts);
            if !put_beside.is_empty() {
                beside::send(&self.device, &self.queue, runs, &put_beside);
            }
            // SAFETY: closed lists; the fence is ours.
            let edges = pandora_submitwork::Edges { cuts: &[], tiles: &tiles, pages: page_publications };
            let signalled = match compute {
                Some(mut deps) => {
                    deps.exclusive |= card.is_some() || !tiles.is_empty();
                    pandora_async_compute::send(self, lists, edges, *submitted, &deps, engine_ticket)
                        .map(|(point, direct)| (Some(point), direct))
                }
                // SAFETY: the flight owns its closed lists and their resources.
                None => unsafe { pandora_submitwork::send(&self.queue, None, lists, edges, &self.fence, *submitted) }
                    .map(|()| (None, true)),
            };
            awake::sent(&self.device);
            #[cfg(feature = "diagnostics")]
            crate::timeline::sent(sending, *submitted, stamp, pandora_async_compute::title_kind() == Some(pandora_async_compute::TITLE_COMPUTE));
            let (point, touched_direct) = signalled.unwrap_or_else(|e| fail(format_args!("a submission sent ahead could not be followed by a signal ({e})")));
            if touched_direct {
                self.card_sent();
            }
            next("submit: noting what is in the air");
            if !tiles.is_empty() {
                self.tile_flights.submitted(pandora_async_compute::completion(self, *submitted), tiles);
            }
            split.part(5);
            let back = crate::picked::with(declared, &picked.written);
            let mut texture_back_ranges = Vec::new();
            for list in runs {
                list.readback_ranges(&mut texture_back_ranges);
            }
            SUBMISSION_US[0].fetch_add((prepared - started).saturating_sub(settled).as_micros() as u64, Ordering::Relaxed);
            submitting(0, 0);
            #[cfg(feature = "diagnostics")]
            crate::copystat::submission_ends(lock);
            let sent = Sent {
                number: this_submission,
                point,
                card,
                back,
                own,
                texture_back_ranges,
            };
            batch.give_back();
            working(was_working);
            return Some((submitted, sent));
        }
        // Diagnostics: each list on its own, timed (`VICTORY_GPU_TIMING`).
        #[cfg(feature = "diagnostics")]
        let groups: Vec<&[Option<ID3D12CommandList>]> = if self::timing() {
            firsts
                .iter()
                .zip(firsts.iter().skip(1).chain([&lists.len()]))
                .map(|(&a, &b)| &lists[a..b])
                .collect()
        } else {
            vec![&lists[..]]
        };
        #[cfg(not(feature = "diagnostics"))]
        let groups = [&lists[..]];
        let tiles = tile_places(tiles, &firsts);
        submitting(2, runs.len());
        for (i, group) in groups.iter().enumerate() {
            *submitted += 1;
            let started = std::time::Instant::now();
            // (Where the group lies in `lists`, for the tile calls.)
            // SAFETY: each group is a part of `lists`.
            let from = unsafe { group.as_ptr().offset_from(lists.as_ptr()) } as usize;
            let to = from + group.len();
            // SAFETY: closed lists; the fence and event are ours.
            unsafe {
                crate::pandora_pagetiles::send_ordered(&self.queue, &lists, from, to, &tiles, &mut |lists| {
                    pandora_submitwork::execute(&self.queue, lists, false);
                });
                self.card_sent();
                if let Err(e) = pandora_async_compute::direct_signal(self, *submitted) {
                    fail(format_args!("host submission fence could not be signalled ({e})"));
                }
                #[cfg(feature = "diagnostics")]
                crate::timeline::sent(sending, *submitted, stamp, pandora_async_compute::title_kind() == Some(pandora_async_compute::TITLE_COMPUTE));
                working(false);
                #[cfg(feature = "diagnostics")]
                let _card = crate::timeline::card_wait(Some(*submitted));
                // Never return the recording's slots on a failed wait.
                pandora_async_compute::wait_flight(self, *submitted, self.event, "synchronous submission");
                #[cfg(feature = "diagnostics")]
                crate::pandora_unified::site("synchronous submission GPU fence", started.elapsed().as_micros() as u64, 0);
                stood(started);
                working(true);
            }
            // With timing on each group is one of `runs` (and the compare
            // of copies in the card's memory, with the last): every
            // command's time on the card goes to the sums by pipeline.
            #[cfg(feature = "diagnostics")]
            if self::timing() {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                for (ms, op) in runs[i].slowest(frequency, usize::MAX) {
                    crate::copystat::command_took(&op, ms);
                }
            }
            // A submission of one list was never named here (`groups.len()
            // > 1` was the test): the two 50 ms lists of the gameplay
            // frame, each a submission of its own, printed nothing.
            #[cfg(feature = "diagnostics")]
            if self::timing() && started.elapsed() > std::time::Duration::from_millis(50) {
                // SAFETY: a plain query.
                let frequency = unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(1);
                let commands = runs[i].notes.lock().unwrap_or_else(|e| e.into_inner()).len();
                tracing::warn!(ms = started.elapsed().as_millis(), commands, "slow host list");
                for (ms, op) in runs[i].slowest(frequency, 6) {
                    tracing::warn!("slow list command, {ms:.1} ms: {op}");
                }
            }
            let _ = (i, started);
        }
        let _ = &firsts;
        FINISHED.store(this_submission, Ordering::Release);
        bury(this_submission);
        let gpu = prepared.elapsed();
        SUBMISSION_US[0].fetch_add((prepared - started).as_micros() as u64, Ordering::Relaxed);
        SUBMISSION_US[1].fetch_add(gpu.as_micros() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        crate::copystat::card_waited(gpu.as_micros() as u64, || {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            let text = format!("{} lists, pipelines {pipelines:?}", runs.len());
            text.chars().take(1200).collect()
        });
        // The host resets a device whose submission runs for about 2 s.
        if gpu > std::time::Duration::from_millis(250) {
            let pipelines: std::collections::BTreeSet<String> = runs
                .iter()
                .flat_map(|l| l.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clone())
                .collect();
            tracing::warn!(ms = gpu.as_millis(), lists = runs.len(), ?pipelines, "slow host submission");
        }
        // SAFETY: a plain query.
        if unsafe { self.device.GetDeviceRemovedReason() }.is_err() {
            fail(format_args!(
                "host GPU device removed after a submission of {} lists{}{}",
                runs.len(),
                self.removal_data(runs),
                last_notes(runs)
            ));
        }
        submitting(3, runs.len());
        next("submit: copying back");
        // Merge each range written by shaders once per submission.
        let copying = std::time::Instant::now();
        // For copies in the card's memory the compare has run there: the
        // pieces that differ are fetched and merged.
        if let Some(card) = &card {
            self.card_back(card, &mut submitted, &mut std::collections::HashSet::new());
        }
        let back = crate::picked::with(declared, &picked.written);
        hand_back(&back);
        if let Some(card) = card {
            self.card_done(card);
        }
        #[cfg(feature = "diagnostics")]
        if !back.is_empty() {
            crate::copystat::add(crate::copystat::C::BackSubmissions, 1);
        }
        // Nothing of this submission goes back to the title: no range of
        // shader writes. The wait for
        // such a one is only for order and for what the card still holds.
        #[cfg(feature = "diagnostics")]
        if back.is_empty() {
            use crate::copystat::{C, add};
            add(C::NothingBack, 1);
            add(C::NothingBackUs, gpu.as_micros() as u64);
        }
        COPY_BACK[0].fetch_add(copying.elapsed().as_micros() as u64, Ordering::Relaxed);
        for list in runs {
            read_backs(list);
        }
        self.log_messages();
        submitting(0, 0);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_ends(lock);
        // With the relay: nothing is in the air now, so no fetch still to
        // be merged is older than the sends to card copies so far, and
        // their notes can go.
        if relay() {
            crate::shadow::relay_fetched(*QUEUE_ORDER.lock().unwrap_or_else(|e| e.into_inner()));
        }
        batch.give_back();
        working(was_working);
        None
    }

    /// With `VICTORY_D3D12_DRED`: the faulting address and the allocations
    /// it lies in (by the names we give them) or the title memory copy just
    /// below it; for each list that did not finish, the command it stopped
    /// at and what the draws and dispatches in flight there run (or, in
    /// lists that never started, the pipelines they bind).
    fn removal_data(&self, runs: &[&HostList]) -> String {
        let Ok(dred) = self.device.cast::<ID3D12DeviceRemovedExtendedData1>() else {
            return String::new();
        };
        let mut text = String::new();
        let mut fault_va = None;
        // SAFETY: the outputs are the runtime's, valid while the device
        // lives; nodes are walked as linked, histories have their counts.
        unsafe {
            if let Ok(fault) = dred.GetPageFaultAllocationOutput1()
                && fault.PageFaultVA != 0
            {
                let va = fault.PageFaultVA;
                fault_va = Some(va);
                text.push_str(&format!("; page fault at {va:#x}"));
                for (what, head) in [
                    ("inside", fault.pHeadExistingAllocationNode),
                    ("inside freed", fault.pHeadRecentFreedAllocationNode),
                ] {
                    let mut names = Vec::new();
                    let mut node = head;
                    while let Some(n) = node.as_ref()
                        && names.len() < 8
                    {
                        let name = if n.ObjectNameW.is_null() {
                            "unnamed".to_owned()
                        } else {
                            n.ObjectNameW.to_string().unwrap_or_default()
                        };
                        names.push(format!("{name} (type {})", n.AllocationType.0));
                        node = n.pNext;
                    }
                    if !names.is_empty() {
                        text.push_str(&format!("; {what} {names:?}"));
                    }
                }
                text.push_str(&crate::shadow::near(va));
                text.push_str(&crate::descriptor::host::near_heaps(va));
                #[cfg(feature = "diagnostics")]
                text.push_str(&crate::book::at_loss(va));
            }
            // The plain output: the extended one (with marker texts) came
            // back without stopped lists on this host.
            if dred_faults() {
                return text;
            }
            let crumbs = match dred.GetAutoBreadcrumbsOutput() {
                Ok(crumbs) => crumbs,
                Err(e) => {
                    text.push_str(&format!("; no breadcrumbs ({e})"));
                    return text;
                }
            };
            // Every list's progress (done/count), in the runtime's order.
            let mut progress = Vec::new();
            let mut node = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = node.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                let ours = p.pCommandList.as_ref().map(|l| l.as_raw());
                let index = runs.iter().position(|r| Some(r.list.as_raw()) == ours);
                progress.push(format!("{done}/{} {index:?}", p.BreadcrumbCount));
                node = p.pNext;
            }
            text.push_str(&format!("; breadcrumbs (done/count, list) {progress:?}"));
            let mut plain = crumbs.pHeadAutoBreadcrumbNode;
            while let Some(p) = plain.as_ref() {
                let done = p.pLastBreadcrumbValue.as_ref().copied().unwrap_or(0);
                if done < p.BreadcrumbCount && !p.pCommandHistory.is_null() {
                    let history =
                        std::slice::from_raw_parts(p.pCommandHistory, p.BreadcrumbCount as usize);
                    text.push_str(&format!(
                        "; a list stopped at command {done} of {} (op {})",
                        p.BreadcrumbCount, history[done as usize].0
                    ));
                    let list = p.pCommandList.as_ref().map(|l| l.as_raw());
                    let run = runs.iter().find(|r| Some(r.list.as_raw()) == list);
                    let named = [
                        (!p.pCommandListDebugNameW.is_null()).then(|| p.pCommandListDebugNameW.to_string().unwrap_or_default()),
                        (!p.pCommandListDebugNameA.is_null()).then(|| {
                            std::ffi::CStr::from_ptr(p.pCommandListDebugNameA.cast()).to_string_lossy().into_owned()
                        }),
                    ]
                    .into_iter()
                    .flatten()
                    .next()
                    .unwrap_or_default();
                    text.push_str(&format!(" of \"{named}\""));
                    // Not one of the caller's: by the name.
                    #[cfg(feature = "diagnostics")]
                    let by_name = list_number(&named).and_then(|n| {
                        let all = LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner());
                        all.get(&n).map(|(notes, pipelines, _)| (notes.upgrade(), pipelines.upgrade()))
                    });
                    #[cfg(feature = "diagnostics")]
                    let indirects = run.map(|r| r.indirects.clone()).or_else(|| {
                        let n = list_number(&named)?;
                        LIST_NOTES.lock().unwrap_or_else(|e| e.into_inner()).get(&n)?.2.upgrade()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    #[allow(clippy::type_complexity)]
                    let by_name: Option<(Option<()>, Option<std::sync::Arc<Mutex<std::collections::BTreeSet<String>>>>)> =
                        list_number(&named).and_then(|n| {
                            let all = LIST_PIPELINES.lock().unwrap_or_else(|e| e.into_inner());
                            Some((None, all.get(&n)?.upgrade()))
                        });
                    #[cfg(feature = "diagnostics")]
                    let noted = run.map(|r| r.notes.clone()).or_else(|| by_name.as_ref().and_then(|b| b.0.clone()));
                    let bound = run.map(|r| r.pipelines.clone()).or_else(|| by_name.as_ref().and_then(|b| b.1.clone()));
                    // The k-th marker command is the k-th note.
                    #[cfg(feature = "diagnostics")]
                    let markers: Vec<(u32, String)> = noted.map_or_else(Vec::new, |notes| {
                        let notes = notes.lock().unwrap_or_else(|e| e.into_inner());
                        history
                            .iter()
                            .enumerate()
                            .filter(|(_, op)| **op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
                            .zip(notes.iter())
                            .map(|((at, _), (note, range))| {
                                let place = fault_va.zip(*range).map(|(va, r)| fault_in(va, r));
                                (at as u32, format!("{note}{}", place.unwrap_or_default()))
                            })
                            .collect()
                    });
                    #[cfg(not(feature = "diagnostics"))]
                    let markers: Vec<(u32, String)> = Vec::new();
                    #[cfg(not(feature = "diagnostics"))]
                    let _ = fault_va;
                    if done > 0 {
                        text.push_str(&in_flight(history, &markers, done as usize));
                    }
                    #[cfg(feature = "diagnostics")]
                    if let Some(indirects) = indirects {
                        text.push_str(&indirects_around(history, done as usize, &indirects));
                    }
                    // (Without markers a list that stopped midway says what
                    // it may have been at only by what it binds.)
                    if (done == 0 || markers.is_empty())
                        && let Some(bound) = bound
                    {
                        let pipelines = bound.lock().unwrap_or_else(|e| e.into_inner());
                        text.push_str(&format!(", its pipelines {pipelines:?}"));
                    }
                }
                plain = p.pNext;
            }
        }
        text
    }

    /// Ticks a second of the queue's timestamps; 0 if it has none
    /// (`crate::cardmeter`).
    pub(crate) fn timestamp_frequency(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.queue.GetTimestampFrequency() }.unwrap_or(0)
    }

    /// Moves the debug layer's messages into our log; returns the first
    /// error among them.
    pub(crate) fn log_messages(&self) -> Option<String> {
        let Some(queue) = &self.messages else {
            return None;
        };
        let mut first_error = None;
        // SAFETY: each message is read into a buffer of the size the queue
        // reports, then the queue is emptied.
        unsafe {
            for i in 0..queue.GetNumStoredMessages() {
                let mut size = 0;
                if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buffer = vec![0u64; size.div_ceil(8)];
                let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                    let m = &*message;
                    let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                    let text = String::from_utf8_lossy(text);
                    let text = text.trim_end_matches('\0');
                    #[cfg(feature = "diagnostics")]
                    if m.ID.0 == 1047
                        && let Some((_, resource)) = text.split_once("Buffer Resource (0x")
                        && let Some((raw, _)) = resource.split_once(':')
                        && let Ok(raw) = usize::from_str_radix(raw, 16)
                        && let Some(owner) = crate::book::recorded_object(raw)
                    {
                        tracing::warn!(raw = format_args!("{raw:#x}"), %owner, "D3D12 cross-queue buffer origin");
                    }
                    tracing::warn!(id = m.ID.0, severity = m.Severity.0, "D3D12: {text}");
                    if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 && first_error.is_none() {
                        first_error = Some(text.to_owned());
                    }
                }
            }
            queue.ClearStoredMessages();
        }
        first_error
    }

    /// A host render target view of `resource`, valid until it is recorded.
    pub(crate) fn rtv(
        &self,
        resource: Option<&ID3D12Resource>,
        desc: Option<&D3D12_RENDER_TARGET_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_rtv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        if let (Some(r), Some(d)) = (resource, desc) {
            // SAFETY: a live resource.
            let own = unsafe { r.GetDesc() }.Format.0 as u32;
            crate::resource::note_cast("render target", own, d.Format.0 as u32);
        }
        // SAFETY: a slot of our heap and a live resource, or none with a
        // description (a typed null view).
        unsafe {
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: self.rtv_start + (slot * self.rtv_size) as usize,
            };
            self.device
                .CreateRenderTargetView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// A host depth view of `resource`, valid until it is recorded.
    pub(crate) fn dsv(
        &self,
        resource: &ID3D12Resource,
        desc: Option<&D3D12_DEPTH_STENCIL_VIEW_DESC>,
    ) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        let slot = self.next_dsv.fetch_add(1, Ordering::Relaxed) % RTV_RING;
        // SAFETY: a slot of our heap and a live resource.
        unsafe {
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: self.dsv_start + (slot * self.dsv_size) as usize,
            };
            self.device
                .CreateDepthStencilView(resource, desc.map(|d| d as *const _), handle);
            handle
        }
    }

    /// 1-descriptor shader-visible CBV/SRV/UAV fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_view_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_view
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible heap + null SRV initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SHADER_RESOURCE_VIEW_DESC {
                        Format: windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT,
                        ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                        Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                        Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                            Buffer: D3D12_BUFFER_SRV::default(),
                        },
                    };
                    self.device.CreateShaderResourceView(
                        None,
                        Some(&desc),
                        heap.GetCPUDescriptorHandleForHeapStart(),
                    );
                    Some(heap)
                }
            })
            .as_ref()
    }

    /// 1-descriptor shader-visible Sampler fallback heap for directly-indexed root signatures.
    pub(crate) fn fallback_sampler_heap(&self) -> Option<&ID3D12DescriptorHeap> {
        self.fallback_sampler
            .get_or_init(|| {
                // SAFETY: plain 1-descriptor shader-visible sampler heap initialization.
                unsafe {
                    let heap: ID3D12DescriptorHeap = self
                        .device
                        .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER,
                            NumDescriptors: 1,
                            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                            NodeMask: 0,
                        })
                        .ok()?;
                    let desc = D3D12_SAMPLER_DESC {
                        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
                        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                        MaxLOD: f32::MAX,
                        ..Default::default()
                    };
                    self.device
                        .CreateSampler(&desc, heap.GetCPUDescriptorHandleForHeapStart());
                    Some(heap)
                }
            })
            .as_ref()
    }
}

impl HostList {
    pub(crate) fn record_engine_breadcrumb(&self, address: u64, value: u32, frame: u32) {
        if let Some(marker) = crate::pandora_native_adapt::progress::Marker::record(address, value, frame) {
            self.deferred().engine_progress.push(marker);
        }
    }

    pub(crate) fn record_engine_timestamp(&self, address: u64) {
        let timestamp = crate::pandora_native_adapt::queries::Timestamp::record(self, address)
            .unwrap_or_else(|| fail(format_args!("could not record an engine timestamp")));
        self.deferred().engine_timestamps.push(timestamp);
    }

    /// The timestamp heap and its read-back buffer (diagnostics, timing on).
    #[cfg(feature = "diagnostics")]
    fn stamps(&self) -> Option<&(ID3D12QueryHeap, ID3D12Resource)> {
        if !timing() && !gpu_times() {
            return None;
        }
        self.stamps
            .get_or_init(|| {
                let device = &host()?.device;
                let mut heap: Option<ID3D12QueryHeap> = None;
                let mut back: Option<ID3D12Resource> = None;
                let readback = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() };
                let desc = D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(STAMPS) * 8,
                    Height: 1,
                    DepthOrArraySize: 1,
                    MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                };
                // SAFETY: plain object creation.
                unsafe {
                    device
                        .CreateQueryHeap(
                            &D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: STAMPS, NodeMask: 0 },
                            &mut heap,
                        )
                        .ok()?;
                    device
                        .CreateCommittedResource(
                            &readback,
                            D3D12_HEAP_FLAG_NONE,
                            &desc,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            None,
                            &mut back,
                        )
                        .ok()?;
                }
                Some((heap?, back?))
            })
            .as_ref()
    }

    /// The noted commands that took longest on the GPU, longest first, as
    /// (milliseconds, text) (diagnostics, timing on, after the list ran).
    #[cfg(feature = "diagnostics")]
    fn slowest(&self, frequency: u64, n: usize) -> Vec<(f64, String)> {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let (Some((_, back)), count) = (self.stamps(), notes.len().min(STAMPS as usize - 1)) else {
            return Vec::new();
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return Vec::new();
            }
            let s = std::slice::from_raw_parts(data.cast::<u64>(), count + 1).to_vec();
            back.Unmap(0, None);
            s
        };
        let mut times: Vec<(f64, String)> = (0..count)
            .map(|i| {
                let ticks = stamps[i + 1].saturating_sub(stamps[i]);
                (ticks as f64 * 1e3 / frequency.max(1) as f64, notes[i].0.chars().take(300).collect())
            })
            .collect();
        times.sort_by(|a, b| b.0.total_cmp(&a.0));
        times.truncate(n);
        times
    }

    /// Every noted command's time on the card to the sums by pipeline, once
    /// the list's last submission ran (`VICTORY_GPU_TIMES`). Of a list sent
    /// twice since its reset only the last run counts, and a list closed
    /// and never sent counts nothing: its first and last stamps are zeroed
    /// once read.
    #[cfg(feature = "diagnostics")]
    fn times_taken(&self) {
        let notes = self.notes.lock().unwrap_or_else(|e| e.into_inner());
        let count = notes.len().min(STAMPS as usize - 1);
        let (Some((_, back)), Some(host), 1..) = (self.stamps(), host(), count) else {
            return;
        };
        let mut data = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: (count + 1) * 8 };
        // SAFETY: a read-back buffer the finished list resolved into; the
        // card writes it again only after the next close.
        let stamps: Vec<u64> = unsafe {
            if back.Map(0, Some(&range), Some(&mut data)).is_err() {
                return;
            }
            let mapped = std::slice::from_raw_parts_mut(data.cast::<u64>(), count + 1);
            let stamps = mapped.to_vec();
            (mapped[0], mapped[count]) = (0, 0);
            back.Unmap(0, Some(&range));
            stamps
        };
        if stamps[0] == 0 || stamps[count] == 0 {
            return;
        }
        // SAFETY: a plain query.
        let frequency = unsafe { host.queue.GetTimestampFrequency() }.unwrap_or(1).max(1);
        for (i, (op, _)) in notes.iter().take(count).enumerate() {
            let ticks = stamps[i + 1].saturating_sub(stamps[i]);
            crate::copystat::command_took(op, ticks as f64 * 1e3 / frequency as f64);
        }
    }

    /// The sink records at the current position in the physical host list.
    /// The engine can interleave these calls with graphics and copies.
    pub(crate) fn record_engine<T>(
        &self, record: impl FnOnce(&mut crate::pandora_native_rec::Recorder<crate::pandora_native_rec::ListSink>)
            -> windows::core::Result<T>,
    ) -> windows::core::Result<T> {
        use crate::pandora_native_rec::{ListSink, Recorder};
        if self.recording_closed.load(Ordering::Acquire) {
            return Err(windows::core::Error::new(
                windows::Win32::Foundation::E_FAIL, "engine command after list close",
            ));
        }
        #[cfg(feature = "diagnostics")]
        crate::record_census::touch(&self.list);
        // SAFETY: this command belongs to the exclusive recording span.
        let mut engine = unsafe { self.engine_recording.recording() };
        let recording = engine.get_or_insert_with(|| {
            #[cfg(feature = "diagnostics")]
            crate::record_census::count("allocation", "HostList.record_engine Box", 1);
            let mut recorder = Box::new(Recorder::new(0, None));
            recorder.begin_shared_engine(ListSink::shared(&self.list));
            EngineRecording::Open(recorder)
        });
        match recording {
            EngineRecording::Open(recorder) => record(recorder),
            EngineRecording::Closed(_) => Err(windows::core::Error::new(
                windows::Win32::Foundation::E_FAIL, "engine command after list close",
            )),
        }
    }

    pub(crate) fn has_engine_dispatch(&self) -> bool {
        use crate::pandora_native_rec::Api;
        match &*self.recording_data(&self.engine_recording) {
            Some(EngineRecording::Closed(list)) => {
                let counts = &list.list.counts;
                counts.get(Api::Dispatch) != 0 || counts.compute_indirect() != 0
            }
            _ => false,
        }
    }

    /// Record a transfer after the list ABI resolved its live operands.
    /// The caller keeps the backing and descriptor generations in this flight.
    pub(crate) fn record_transfer(
        &self,
        record: impl FnOnce(&mut crate::pandora_native_rec::ListSink) -> windows::core::Result<()>,
    ) -> bool {
        let result = self.record_engine(|recorder| record(recorder.engine_commands()?));
        if let Err(error) = result {
            static FIRST: std::sync::Once = std::sync::Once::new();
            FIRST.call_once(|| tracing::warn!(%error, "engine transfer could not be recorded"));
            return false;
        }
        true
    }

    pub(crate) fn transfer_buffer(
        &self,
        dst: &ID3D12Resource,
        dst_offset: u64,
        src: &ID3D12Resource,
        src_offset: u64,
        bytes: u64,
    ) -> bool {
        use crate::pandora_native_rec::Sink;
        let _cost = crate::cardmeter::CommandCost::sample(self, crate::cardmeter::CommandFamily::CopyRecord);
        self.record_transfer(|sink| {
            sink.copy_buffer(dst, dst_offset, src, src_offset, bytes);
            Ok(())
        })
    }

    fn closed_commands(&self) -> Option<ID3D12CommandList> {
        match &*self.recording_data(&self.engine_recording) {
            Some(EngineRecording::Closed(list)) => {
                #[cfg(feature = "diagnostics")]
                crate::pandora_native_adapt::commands::note_submission(&list.list.counts);
                list.list.command_list()
            }
            Some(EngineRecording::Open(_)) => fail(format_args!("engine recording submitted before Close")),
            None => self.command_list.clone(),
        }
    }

    pub(crate) fn close(&self) {
        let _closing = crate::timeline::span("closing a host list");
        #[cfg(feature = "diagnostics")]
        crate::record_census::touch(&self.list);
        self.left_open[0].store(0, Ordering::Release);
        self.flush_indirect();
        self.leave_mesh();
        self.twins_to_depth(false);
        self.textures_back();
        self.rest_textures();
        self.close_tr();
        let scratch = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if let Some((scratch, _)) = scratch {
            if close_lean() >= 2 {
                self.deferred().indirect_readable = 0;
            } else {
                self.indirect_common(&scratch);
            }
        }
        self.batches_common();
        self.between_common();
        #[cfg(test)]
        self.card_budget_out();
        if !coming_at_submit() {
            self.take_coming();
        }
        crate::cardmeter::end(&self.list, crate::cardmeter::Span::from_raw(self.pipeline_meter.swap(u32::MAX, Ordering::Relaxed)));
        crate::cardmeter::end_named(
            &self.list,
            crate::cardmeter::Span::from_raw(self.meter.swap(u32::MAX, Ordering::Relaxed)),
            &self.pipelines.lock().unwrap_or_else(|e| e.into_inner()),
        );
        #[cfg(feature = "diagnostics")]
        if let Some((heap, back)) = self.stamps() {
            let count = (self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32).min(STAMPS - 1);
            // SAFETY: an open list, our heap and read-back buffer.
            unsafe {
                self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, count);
                gpu_command!(self.list, Sync, ResolveQueryData(heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, count + 1, back, 0));
            }
        }
        let mut engine = self.recording_data(&self.engine_recording);
        let result = if let Some(EngineRecording::Open(mut recorder)) = engine.take() {
            recorder.close().map(|list| *engine = Some(EngineRecording::Closed(Box::new(list))))
        } else {
            // SAFETY: our list.
            unsafe { gpu_close!(self.list) }
        };
        if let Err(e) = result {
            fail(format_args!(
                "a host command list did not close ({e}): a command recorded into it was invalid"
            ));
        }
        drop(engine);
        self.recording_closed.store(true, Ordering::Release);
        #[cfg(feature = "diagnostics")]
        crate::record_census::end(&self.list);
    }

    /// Finish building buffer views off the recording thread, then retain
    /// the native ranges when the list closes or before it submits.
    pub(crate) fn refreshes_coming(&self, work: impl FnOnce() -> Vec<aside::Refresh> + Send + 'static) {
        self.take_coming();
        *self.coming.lock().unwrap_or_else(|e| e.into_inner()) = Some(aside::begin(work));
    }

    fn take_coming(&self) {
        let coming = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(coming) = coming {
            for (owner, from, to) in coming.wait() {
                owner.refresh(self, from, to - from);
            }
        }
    }

    /// A new host list for one of the title's lists (`crate::list::detach`),
    /// open and empty as it was made or reset: left so, for the title's next
    /// call on its list, a reset, which then has nothing to undo
    /// ([`fresh_open`]); or closed now, as before.
    ///
    /// Each of the title's lists got a new host list at every submission,
    /// closed at once on the submitting thread (an empty list's close, some
    /// 5 us in the driver, 200 a frame) and reset again by the title's reset
    /// (allocator and list) after the reset that made it ready for reuse.
    pub(crate) fn leave_open(&self) {
        if !fresh_open() {
            self.close();
            return;
        }
        // (The marks first: a reset that sees the list left open sees them.)
        self.left_open[1].store(self.epoch() + 1, Ordering::Relaxed);
        self.left_open[0].store(self.title_calls() + 1, Ordering::Release);
        FRESH_OPEN[0].fetch_add(1, Ordering::Relaxed);
    }

    /// A host list taken from one of the title's lists to run
    /// (`crate::list::detach`): closed first if it was left open
    /// ([`HostList::leave_open`]), as it is when the title submits its list
    /// again without a reset.
    pub(crate) fn close_if_left_open(&self) {
        if self.left_open[0].load(Ordering::Acquire) != 0 {
            FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
            self.close();
        }
    }

    /// Whether the list is as [`HostList::leave_open`] left it: nothing was
    /// recorded into it since, as far as its title calls and its epoch say.
    /// It is no longer marked so; one left open that something was recorded
    /// into is closed here, for the reset that follows.
    fn still_left_open(&self) -> bool {
        let calls = self.left_open[0].swap(0, Ordering::AcqRel);
        let epoch = self.left_open[1].swap(0, Ordering::Relaxed);
        if calls == 0 {
            return false;
        }
        if calls == self.title_calls() + 1 && epoch == self.epoch() + 1 {
            return true;
        }
        FRESH_OPEN[2].fetch_add(1, Ordering::Relaxed);
        // SAFETY: our list, open; what went into it goes with the reset.
        let _ = unsafe { self.list.Close() };
        false
    }

    /// Its submission has landed: the card read its scratch chunks for the last time, so
    /// the next lists may take them now ([`spare_what_fits`]) rather than at its reset,
    /// after the bury lag (16 or 64 submissions, [`bury_lag`]; a list held its chunks all
    /// that time, 130 MB for 42 landed lists in the memory bench at only 8 lists a frame).
    /// Only with shared chunks ([`scratch_pool`]); `VICTORY_SCRATCH_AT_LANDING=0`: at the
    /// reset, as before.
    pub(crate) fn release_scratch(&self) {
        if !scratch_pool() || !scratch_at_landing() {
            return;
        }
        let mut scratch = self.scratch.lock().unwrap_or_else(|e| e.into_inner());
        (scratch.current, scratch.used) = (0, 0);
        let chunks = std::mem::take(&mut scratch.chunks);
        scratch.chunks = spare_what_fits(chunks);
    }

    /// The detached recording's final submit fence has completed and its
    /// results are read back. Its descriptor storage can serve the next list
    /// while the closed command allocator waits out the bury lag.
    pub(crate) fn release_native_descriptors(&self) {
        if crate::pandora_native_heap::publication::live() {
            self.deferred().release_native_descriptors();
        }
    }

    /// Release only the recorder's resource references after the completing fence.
    pub(crate) fn release_recording_uses(&self) {
        self.deferred().retire_recording_uses();
    }

    /// Its prelude to [`PRELUDES`] (or gone, past [`PRELUDES_KEPT`]). Only
    /// after the list's last submission finished.
    pub(crate) fn give_prelude(&self) {
        if !prelude_pool() {
            return;
        }
        let Some(prelude) = self.prelude.lock().unwrap_or_else(|e| e.into_inner()).list.take() else {
            return;
        };
        let mut kept = PRELUDES.lock().unwrap_or_else(|e| e.into_inner());
        if kept.len() < PRELUDES_KEPT {
            kept.push(prelude);
        } else {
            drop(kept);
            drop(prelude);
            PRELUDES_ALIVE.fetch_sub(1, Ordering::Relaxed);
        }
    }

    /// Returns this list's read-back buffers straight to the pool. Call only
    /// after every submission of the list has finished on the card (or if the
    /// list was never submitted).
    pub(crate) fn recycle_read_backs(&self) {
        let (backs, texture_backs) = {
            let mut deferred = self.deferred();
            (
                std::mem::take(&mut deferred.backs),
                std::mem::take(&mut deferred.texture_backs),
            )
        };
        for (buffer, _, _, _) in backs {
            buffer.recycle();
        }
        for back in texture_backs {
            back.recycle();
        }
    }

    /// Only after the list's last submission finished (every one is waited
    /// for).
    pub(crate) fn reset(&self) {
        // [nv-draw] Its parts by time (`VICTORY_CALL_STATS=1`).
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        // Before the epoch moves on below.
        let left_open = self.still_left_open();
        #[cfg(feature = "diagnostics")]
        crate::record_census::end(&self.list);
        self.changed_something();
        #[cfg(test)]
        {
            self.holding.store(false, Ordering::Relaxed);
            *self.indirect_run.lock().unwrap_or_else(|e| e.into_inner()) = None;
        }
        self.has_placed.store(false, Ordering::Relaxed);
        self.mesh_bound.store(false, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        let started = std::time::Instant::now();
        let _resetting = crate::timeline::span("resetting a host list");
        self._alive.used();
        self.upscale.store(0, Ordering::Relaxed);
        self.hudless.store(0, Ordering::Relaxed);
        // A list closed and never submitted: the pass may still be writing
        // its descriptors.
        if let Some(coming) = self.coming.lock().unwrap_or_else(|e| e.into_inner()).take() {
            coming.wait();
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("reset.wait", &mut mark);
        self.recycle_read_backs();
        {
            let mut deferred = self.deferred();
            deferred.clear();
            deferred.recording_uses.begin();
        }
        // Submissions hold the closed recorder and its resource generations
        // in the HostList until the flight completes.
        self.recording_data(&self.engine_recording).take();
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("reset.deferred", &mut mark);
        self.batch_args.lock().unwrap_or_else(|e| e.into_inner()).1 = 0;
        self.states.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.twins.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.alias_tracker.lock().unwrap_or_else(|e| e.into_inner()).clear();
        *self.tr_tracker.lock().unwrap_or_else(|e| e.into_inner()) = Default::default();
        self.prelude.lock().unwrap_or_else(|e| e.into_inner()).clear();
        self.has_prelude_uploads.store(false, Ordering::Relaxed);
        self.has_twins.store(false, Ordering::Relaxed);
        self.pipelines.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        self.indirects.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        if gpu_times() && !timing() {
            self.times_taken();
        }
        #[cfg(feature = "diagnostics")]
        self.notes.lock().unwrap_or_else(|e| e.into_inner()).clear();
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("reset.tracking", &mut mark);
        for scratch in [&self.scratch, &self.shared_scratch] {
            let (chunks, shared) = {
                let mut s = scratch.lock().unwrap_or_else(|e| e.into_inner());
                (s.current, s.used) = (0, 0);
                // Every submission of the list has run: nothing reads its
                // scratch memory any more, and the next list to ask takes it.
                let chunks = if scratch_pool() {
                    std::mem::take(&mut s.chunks)
                } else {
                    Vec::new()
                };
                (chunks, s.shared)
            };
            give_chunks_to(chunks, shared);
        }
        // Nor reads the scratch buffers of its batched clamps, which its
        // last recording left in the common state (`batches_common`): the
        // next list to batch takes them. A list kept its own for good, those
        // of its busiest recording: with some 1,500 lists alive that was
        // 12,719 buffers, 3.2 GB of the card by the system's count (256 KiB
        // each), in eight minutes of play on a 16 GB card (2026-11-27,
        // `VICTORY_INDIRECT_BATCH=1`), past its budget and 200 ms a frame on
        // the card from there. (Letting a list's own go after 128 recordings
        // without use still had the card 1.5 GB over its budget for a minute
        // where every list was busy in turn.)
        {
            let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
            args.1 = 0;
            let mut given = std::mem::take(&mut args.0);
            drop(args);
            let mut spares = BATCH_SPARES.lock().unwrap_or_else(|e| e.into_inner());
            let room = BATCH_SPARES_KEPT.saturating_sub(spares.len());
            let gone = given.split_off(room.min(given.len()));
            spares.append(&mut given);
            drop(spares);
            gone.into_iter().for_each(retire_resource);
        }
        // Nor runs its prelude: the next submission to need one takes it.
        self.give_prelude();
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("reset.scratch", &mut mark);
        // Open and empty since it was made or last reset: the allocator holds
        // nothing, the list nothing recorded (`HostList::leave_open`).
        if left_open {
            FRESH_OPEN[1].fetch_add(1, Ordering::Relaxed);
        } else {
            // (`VICTORY_ALLOCATOR_TRIM=1`: an old allocator is taken anew
            // here, where it holds nothing that runs; memory stack by
            // skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0.)
            let mut allocator = self.allocator.lock().unwrap_or_else(|e| e.into_inner());
            let (allocator, made) = &mut *allocator;
            let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[0], self.kind);
            // SAFETY: the list is not executing; a fresh allocator is new
            // and empty.
            if !fresh && let Err(e) = unsafe { allocator.Reset() } {
                fail(format_args!("{}", reset_error("allocator", &e)));
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("reset.allocator", &mut mark);
            // SAFETY: the list is not executing and its allocator is ready.
            if let Err(e) = unsafe { self.list.Reset(&*allocator, None) } {
                fail(format_args!("{}", reset_error("list", &e)));
            }
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("reset.list", &mut mark);
            gpu_forget!(&self.list);
            gpu_begin!(&self.list);
        }
        // The list is open and empty. One left open was begun when it was reset
        // before (the commands of that reset are still in it); any other has
        // lost the timestamp it was begun with.
        if !left_open || self.meter.load(Ordering::Relaxed) == u32::MAX {
            self.meter
                .store(crate::cardmeter::begin(&self.list, crate::cardmeter::Kind::Lists).raw(), Ordering::Relaxed);
        }
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("reset.meter", &mut mark);
        self.recording_closed.store(false, Ordering::Release);
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::ResetNs, started.elapsed().as_nanos() as u64);
            crate::record_census::begin(&self.list);
        }
    }

    /// Something changed in this list that bringing a draw's textures and
    /// buffers up to date depends on: a texture's state, a twin, what was
    /// refreshed.
    pub(crate) fn changed_something(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
        self.moves.fetch_add(1, Ordering::Relaxed);
    }

    /// See [`HostList::changed_something`].
    pub(crate) fn epoch(&self) -> u64 {
        self.epoch.load(Ordering::Relaxed)
    }

    /// A title call that may record into the list (all but indirect
    /// executions and calls that only change what the next draw or dispatch
    /// binds, `crate::list`): the indirect execution held back, if one is,
    /// is recorded first ([`crate::indirect::merge`]).
    pub(crate) fn title_call(&self) {
        self.title_call_keeping_mesh();
        self.leave_mesh();
    }

    /// As [`HostList::title_call`], for a call that records no work of its
    /// own past a bound mesh pipeline (a mesh dispatch, state that goes
    /// straight onto the list): the mesh pipeline stays bound.
    pub(crate) fn title_call_keeping_mesh(&self) {
        self.title_calls.fetch_add(1, Ordering::Relaxed);
        self.flush_indirect();
    }

    /// A mesh pipeline was just bound on the list.
    pub(crate) fn mesh_bound(&self) {
        crate::mesh_rest::note_mesh_bind();
        if crate::mesh_rest::mode() != crate::mesh_rest::Mode::Off {
            self.mesh_bound.store(true, Ordering::Relaxed);
        }
    }

    /// If a mesh pipeline is bound, the rest pipeline in its place
    /// ([`crate::mesh_rest`]): before anything else is recorded. An indirect
    /// execution held back is recorded first, with the pipeline it was
    /// bound with, and the list's run is no longer one the next execution
    /// joins without binding again ([`crate::indirect::merge`]).
    pub(crate) fn leave_mesh(&self) {
        if !self.mesh_bound.swap(false, Ordering::Relaxed) {
            return;
        }
        self.flush_indirect();
        #[cfg(test)]
        if let Some((run, _)) = self.indirect_run().as_mut() {
            run.settled = false;
        }
        if crate::mesh_rest::record(&self.list) {
            self.rests.fetch_add(1, Ordering::Relaxed);
        }
    }

    /// The times the rest pipeline took a mesh pipeline's place in the list.
    pub(crate) fn rests(&self) -> u64 {
        self.rests.load(Ordering::Relaxed)
    }

    /// The changes so far of what bringing a draw's resources up to date
    /// established: every [`HostList::changed_something`] but a resource's
    /// first use in the list (which changes no other resource's state), and
    /// TR state changes and alias handoffs (which move no epoch). A binding
    /// or table slot held across one would skip moves its resources need
    /// (`crate::indirect::native`).
    pub(crate) fn moves(&self) -> u64 {
        self.moves.load(Ordering::Relaxed)
    }

    /// A resource's first use in the list: as
    /// [`HostList::changed_something`], but no [`HostList::moves`].
    fn first_seen(&self) {
        self.epoch.store(next_epoch(), Ordering::Relaxed);
    }

    /// The title calls recorded into the list so far.
    pub(crate) fn title_calls(&self) -> u64 {
        self.title_calls.load(Ordering::Relaxed)
    }

    /// Records the indirect execution held back, if one is: before
    /// anything else is recorded into the list.
    pub(crate) fn flush_indirect(&self) {
        #[cfg(test)]
        if self.holding.load(Ordering::Relaxed) {
            self.record_held(&mut self.indirect_run());
        }
    }

    /// As [`HostList::flush_indirect`], with the list's run in hand.
    #[cfg(test)]
    pub(crate) fn record_held(
        &self,
        run: &mut Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>,
    ) {
        if let Some((run, held)) = run.as_mut()
            && let Some(held) = held.take()
        {
            self.holding.store(false, Ordering::Relaxed);
            held.record(&self.list, run);
        }
    }

    /// The list's run of indirect executions ([`crate::indirect::merge`]).
    #[cfg(test)]
    pub(crate) fn indirect_run(
        &self,
    ) -> std::sync::MutexGuard<'_, Option<(crate::indirect::merge::Run, Option<crate::indirect::merge::Held>)>> {
        self.indirect_run.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The list's run holds its execution back from here on.
    #[cfg(test)]
    pub(crate) fn hold_indirect(&self) {
        self.holding.store(true, Ordering::Relaxed);
    }

    /// Whether any deferred steps or texture state transitions have been
    /// recorded into this list since creation or its last [`HostList::reset`].
    pub(crate) fn has_recorded_work(&self) -> bool {
        !self.deferred().copies.is_empty()
            || !self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Moves a title texture's host copy to `wanted` (a host state) in this
    /// list: the host texture and the state it leaves, if that is a change.
    /// The list's first use of a texture records nothing: its prelude brings
    /// the texture there at submission.
    pub(crate) fn transition(
        &self,
        resource: crate::object::This,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32, u32)> {
        self.transition_copy(crate::resource::host_copy(resource)?, wanted)
    }

    fn queue_state(&self, state: u32) -> u32 {
        if self.kind != D3D12_COMMAND_LIST_TYPE_COMPUTE {
            return state;
        }
        // The translator widens these reads for eventual graphics users.
        // The DIRECT epilogue restores that broader bindless state.
        let projected = state & !(0x80 | if state & 0x40 != 0 { 0x20 } else { 0 });
        if !pandora_async_compute::compute_state_legal(projected) {
            fail(format_args!("the compute cohort requested graphics resource state {state:#x}"));
        }
        if state == 0x80 { 0x40 } else { projected }
    }

    /// State tracking for an already resolved copy. Work queued across title
    /// calls can hold the copy itself while the title releases its handle.
    pub(crate) fn transition_copy(
        &self,
        copy: std::sync::Arc<crate::resource::HostTexture>,
        wanted: u32,
    ) -> Option<(&'static ID3D12Resource, u32, u32)> {
        if copy.tr.is_some() {
            let _ = self.use_tr(&copy, wanted);
            return None;
        }
        // SAFETY: as in `crate::resource::host_resource`; the list's states
        // hold the copy from here on.
        let texture: &'static ID3D12Resource = unsafe { &*std::ptr::from_ref(&copy.texture) };
        let aliased = copy.aliased_rt.is_some().then(|| copy.clone());
        let wanted = self.queue_state(legal_for(copy.flags(), wanted));
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let out = match states.entry(std::sync::Arc::as_ptr(&copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy));
                self.first_seen();
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                if before != wanted {
                    self.changed_something();
                }
                (before != wanted).then_some((texture, before, wanted))
            }
        };
        drop(states);
        // Track physical-page ownership for aliased transient RTs so an
        // intra-list aliasing barrier is emitted only when a write takes over
        // pages previously touched by a different aliased resource in this list.
        if let Some(copy) = aliased
            && let Some(ref fp) = copy.aliased_rt
            && self
                .alias_tracker
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .record_touch(copy.serial, &copy, fp, wanted)
        {
            let barrier = crate::alias_rt::aliasing_barrier(texture);
            // SAFETY: open command list and live aliased reserved texture.
            unsafe { gpu_barriers!(self.list, ResourceBarrier, &[barrier]) };
        }
        out
    }

    /// TR stays in COMMON across list boundaries and alias handoffs.
    /// Transitions to a use state follow activation on the same queue.
    pub(crate) fn use_tr(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) -> Option<u32> {
        self.touch_tr(copy);
        let wanted = if copy.tr.as_ref().is_some_and(|p| p.buffer_width.is_some())
            && wanted != 0 && wanted & !(D3D12_RESOURCE_STATE_GENERIC_READ.0 as u32) == 0
        {
            D3D12_RESOURCE_STATE_GENERIC_READ.0 as u32
        } else {
            wanted
        };
        let wanted = if self.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE { wanted & !0x2 } else { wanted };
        self.state_tr(copy, self.queue_state(wanted))
    }

    pub(crate) fn touch_tr(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) {
        self.handoff_tr(copy, true);
    }

    fn handoff_tr(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, preserve: bool) {
        let outgoing = self.tr_tracker.lock().unwrap_or_else(|e| e.into_inner()).record(copy, preserve);
        if let Some(outgoing) = outgoing {
            self.moves.fetch_add(1, Ordering::Relaxed);
            for before in &outgoing {
                let _ = self.state_tr(before, 0);
            }
            crate::pandora_tr::activate(&self.list, copy, &outgoing, preserve);
        }
        self.state_tr_if_new(copy);
    }

    pub(crate) fn discard_tr(
        &self, copy: &std::sync::Arc<crate::resource::HostTexture>,
        reason: crate::pandora_tr::Discard, range: [u32; 6],
    ) {
        self.handoff_tr(copy, range[0] != u32::MAX || range[1] != 0);
        let _ = self.state_tr(copy, 0);
        crate::pandora_tr::discard(&self.list, copy, reason, range);
    }

    fn state_tr_if_new(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) {
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        states.entry(std::sync::Arc::as_ptr(copy) as usize).or_insert_with(|| {
            self.first_seen();
            (0, 0, copy.clone())
        });
    }

    fn state_tr(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) -> Option<u32> {
        let wanted = legal_for(copy.flags(), wanted);
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let (_, last, _) = states.entry(std::sync::Arc::as_ptr(copy) as usize).or_insert_with(|| {
            self.changed_something();
            (0, 0, copy.clone())
        });
        let before = std::mem::replace(last, wanted);
        transition_tr(&self.list, copy, before, wanted);
        if before != wanted {
            self.moves.fetch_add(1, Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            if wanted & crate::alias_rt::WRITE_STATES != 0
                && let Some(tr) = &copy.tr
                && crate::capture::selected_frame().is_some()
            {
                drop(states);
                crate::capture::op(std::ptr::from_ref(self) as usize, || {
                    format!("TR write state {wanted:#x} serial {} at {:#x}", copy.serial, tr.address)
                });
            }
        }
        (before != wanted).then_some(before)
    }

    /// GPU-resolved descriptors (`crate::pandora_gpu_desc`): every texture this list
    /// moved leaves it in its rest state, where any shader may read it
    /// through the heap without the CPU knowing which draw does. The next
    /// list's prelude starts from there. (TR copies rest in COMMON:
    /// [`HostList::close_tr`].)
    fn rest_textures(&self) {
        if !crate::pandora_gpu_desc::active() {
            return;
        }
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        for (_, last, copy) in states.values_mut().filter(|(_, _, copy)| copy.tr.is_none()) {
            let rest = self.queue_state(crate::pandora_gpu_desc::rest_state(copy.flags()));
            if *last != rest {
                let barrier = transition(
                    &copy.texture, D3D12_RESOURCE_STATES(*last as i32), D3D12_RESOURCE_STATES(rest as i32),
                );
                // SAFETY: an open list; the states keep the texture.
                unsafe { crate::barstat::rb(&self.list, &[barrier]) };
                *last = rest;
            }
        }
    }

    /// The state this list leaves `copy` in so far (tests, verify).
    #[cfg(any(test, feature = "diagnostics"))]
    pub(crate) fn state_of(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) -> Option<u32> {
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        states.get(&(std::sync::Arc::as_ptr(copy) as usize)).map(|s| s.1)
    }

    fn close_tr(&self) {
        if !crate::pandora_tr::enabled() {
            return;
        }
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        // Alias handoffs have already returned the outgoing textures to
        // COMMON. End the remaining uses at one flush point so the driver
        // can schedule their layout changes together.
        let mut barriers = Vec::new();
        for (_, last, copy) in states.values_mut().filter(|(_, _, copy)| copy.tr.is_some()) {
            if *last != 0 {
                barriers.push(transition(&copy.texture,
                    D3D12_RESOURCE_STATES(std::mem::take(last) as i32), D3D12_RESOURCE_STATE_COMMON));
            }
        }
        if !barriers.is_empty() {
            // SAFETY: the list is open and the state table holds each resource and its heap.
            unsafe { crate::barstat::rb(&self.list, &barriers) };
        }
    }

    /// Moves host texture `copy` to `wanted` (a host state) in this list,
    /// as [`HostList::transition`] does a title resource's host copy, and
    /// records the barrier: for textures that are not a title resource's
    /// host copy (colour twins) and for the copies between the two.
    fn settle(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, wanted: u32) {
        if copy.tr.is_some() {
            // Plane transfers access the placed depth image at the engine's
            // barrier and must acquire its physical alias on this list.
            let _ = self.use_tr(copy, wanted);
            return;
        }
        let wanted = self.queue_state(legal_for(copy.flags(), wanted));
        self.changed_something();
        let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let before = match states.entry(std::sync::Arc::as_ptr(copy) as usize) {
            std::collections::hash_map::Entry::Vacant(v) => {
                v.insert((wanted, wanted, copy.clone()));
                None
            }
            std::collections::hash_map::Entry::Occupied(mut o) => {
                let before = std::mem::replace(&mut o.get_mut().1, wanted);
                (before != wanted).then_some(before)
            }
        };
        drop(states);
        if let Some(before) = before {
            let barrier = transition(
                &copy.texture,
                D3D12_RESOURCE_STATES(before as i32),
                D3D12_RESOURCE_STATES(wanted as i32),
            );
            // SAFETY: an open list and a live texture.
            unsafe { crate::barstat::rb(&self.list, &[barrier]) };
        }
    }

    /// A use of title texture `resource` about to be recorded, if it is a
    /// depth texture with a colour twin (false if it is not): of the twin
    /// (`colour`: unordered access) or of the depth texture (depth target,
    /// clear, shader read, copy, resolve), writing it or only reading. The
    /// side used is first brought up to date: by a copy recorded here if
    /// this list wrote the other side since, by the list's prelude if the
    /// list uses the side as it finds it. The twin is left in the
    /// unordered access state; the caller moves the depth texture to the
    /// state its use needs, as for any texture. A twin still ahead when the
    /// list closes is copied then (`twins_to_depth`).
    /// shortcut: every depth target bound for a draw counts as written
    /// (also when the draw only tests), and every unordered access view a
    /// shader names as written; views a shader picks from the heap by a
    /// computed index are not seen here at all.
    pub(crate) fn twin_use(
        &self,
        resource: crate::object::This,
        colour: bool,
        write: bool,
    ) -> bool {
        const UNORDERED_ACCESS: u32 = 0x8;
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        let side = usize::from(colour);
        self.has_twins.store(true, Ordering::Relaxed);
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let u = twins
            .entry(std::sync::Arc::as_ptr(&twin) as usize)
            .or_insert_with(|| TwinUse {
                depth: depth.clone(),
                twin: twin.clone(),
                needs: [false; 2],
                behind: [None; 2],
                writing: false,
                late: false,
            });
        let was = (u.needs, u.behind, u.writing);
        let copy = match u.behind[side] {
            Some(behind) => behind,
            None => {
                u.needs[side] = true;
                false
            }
        };
        u.behind[side] = Some(false);
        match (write, colour) {
            // Shaders write the twin when the draw or dispatch runs: what
            // the same one reads of the depth texture is prepared before
            // (`twins_written`).
            (true, true) => u.writing = true,
            (true, false) => u.behind[1] = Some(true),
            (false, _) => {}
        }
        if was != (u.needs, u.behind, u.writing) || copy || colour {
            self.changed_something();
        }
        // shortcut: the depth plane's twin is not drawn into the plane
        // here: the pass sets a pipeline and a target of ours, which a list
        // still recording the title's commands cannot take. This use sees
        // the plane as it was; the pass runs when the list closes
        // (`twins_to_depth`). Counted.
        if copy && !colour && twin.plane.is_some() {
            u.late = true;
            crate::resource::PLANES[2].fetch_add(1, Ordering::Relaxed);
        }
        drop(twins);
        if copy {
            self.twin_copy(&depth, &twin, colour);
        } else if colour {
            self.settle(&twin.colour, UNORDERED_ACCESS);
        }
        // The depth plane's twin is written through unordered access too.
        if colour && let Some(plane) = &twin.plane {
            self.settle(plane, UNORDERED_ACCESS);
        }
        true
    }

    /// GPU-resolved descriptors: no draw or dispatch names the views it
    /// writes, so a depth texture's colour twin follows what the title's
    /// barriers say of the texture (`crate::pandora_gpu_desc::declared`): the title
    /// declares every unordered access, as the console's driver needs it to
    /// (a depth texture is expanded before shaders write it).
    ///
    /// `begins`: unordered access begins. The twin is brought up to date as
    /// for any use of it (`twin_use`), and the depth texture counts as
    /// behind from here on: a use of it in this list, or the list's end,
    /// copies the twin back. Else the access ends: the twin is copied into
    /// the depth texture now, and its depth plane drawn, before anything
    /// reads or tests it (the title's tiled lighting writes each pixel's
    /// class into the depth plane and masks into the stencil plane, then
    /// draws each class with the depth test "equal": with the planes stale,
    /// whole tiles of one class were left without light, N210-N220's pale
    /// 128-pixel rectangles). Unconditional: the list that ends an access
    /// need not be the one that began it.
    ///
    /// True if the depth plane's pass changed the list's bindings (the
    /// caller replays the title's).
    pub(crate) fn twin_declared(&self, resource: crate::object::This, begins: bool) -> bool {
        if begins && !self.twin_use(resource, true, false) {
            return false;
        }
        let Some(twin) = crate::resource::twin(resource) else {
            return false;
        };
        let Some(depth) = crate::resource::host_copy(resource) else {
            return false;
        };
        self.has_twins.store(true, Ordering::Relaxed);
        {
            let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
            let u = twins
                .entry(std::sync::Arc::as_ptr(&twin) as usize)
                .or_insert_with(|| TwinUse {
                    depth: depth.clone(),
                    twin: twin.clone(),
                    needs: [false; 2],
                    behind: [None; 2],
                    writing: false,
                    late: false,
                });
            // The depth texture was drawn into since the twin was last brought
            // up to date (in this list): it holds the newer texels, and the
            // twin copied back now would put older ones over them. Counted.
            if !begins && u.behind[1] == Some(true) {
                TWIN_DRAWN.fetch_add(1, Ordering::Relaxed);
                u.behind[0] = Some(false);
                return false;
            }
            u.behind[0] = Some(true);
            u.writing = false;
        }
        self.changed_something();
        if begins {
            return false;
        }
        let planes = twin.plane.is_some();
        if planes {
            self.flush_indirect();
            #[cfg(test)]
            if let Some((run, _)) = self.indirect_run().as_mut() {
                run.settled = false;
            }
        }
        self.twins_to_depth_of(false, Some(std::sync::Arc::as_ptr(&twin) as usize));
        planes
    }

    /// Updates the depth plane and returns its twin to unordered access.
    fn pass_plane(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const DEPTH_WRITE: u32 = 0x10;
        const PIXEL_SHADER_RESOURCE: u32 = 0x80;
        let Some(plane) = &twin.plane else { return };
        if self.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE {
            fail(format_args!("the compute cohort requested a depth-plane draw"));
        }
        self.settle(depth, DEPTH_WRITE);
        self.settle(plane, PIXEL_SHADER_RESOURCE);
        record_plane_pass(&self.list, &depth.texture, &plane.texture, &twin.plane_views);
        self.settle(plane, UNORDERED_ACCESS);
    }

    /// Records the copy of a depth texture into its colour twin (`colour`)
    /// or of the twin into the depth texture, with the moves to the copy
    /// states. The twin is left in the unordered access state.
    fn twin_copy(
        &self,
        depth: &std::sync::Arc<crate::resource::HostTexture>,
        twin: &crate::resource::Twin,
        colour: bool,
    ) {
        const UNORDERED_ACCESS: u32 = 0x8;
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let (from, to) = if colour {
            (depth, &twin.colour)
        } else {
            (&twin.colour, depth)
        };
        self.settle(from, COPY_SOURCE);
        self.settle(to, COPY_DEST);
        record_twin_copy(&self.list, &depth.texture, twin, colour);
        self.settle(&twin.colour, UNORDERED_ACCESS);
    }

    /// Publishes dirty twins to their depth textures for same-list or later reads.
    /// Closing a list also covers readers that index descriptors dynamically.
    fn twins_to_depth(&self, depth_planes_only: bool) {
        self.twins_to_depth_of(depth_planes_only, None);
    }

    /// [`HostList::twins_to_depth`], of the twin with key `only` alone if
    /// one is given (GPU-resolved descriptors: the twin whose unordered
    /// access the title's barrier ends; the others may still be written).
    fn twins_to_depth_of(&self, depth_planes_only: bool, only: Option<usize>) {
        const SHADER_RESOURCE: u32 = 0x40 | 0x80;
        let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        let written: Vec<_> = twins
            .iter_mut()
            .filter(|(key, _)| only.is_none_or(|only| only == **key))
            .map(|(_, u)| u)
            .filter(|u| (!depth_planes_only || u.twin.plane.is_some()) && (u.behind[0] == Some(true) || u.late))
            .map(|u| {
                // Not copied again if the list copied since the last write
                // and only the depth plane's pass is left.
                let copy = u.behind[0] == Some(true);
                u.behind[0] = Some(false);
                u.late = false;
                (u.depth.clone(), u.twin.clone(), copy)
            })
            .collect();
        drop(twins);
        for (depth, twin, copy) in &written {
            if *copy {
                self.twin_copy(depth, twin, false);
            }
            self.pass_plane(depth, twin);
            self.settle(depth, SHADER_RESOURCE);
        }
    }

    /// A draw or dispatch being prepared writes title texture `resource`
    /// through unordered access: if it is of a kind copied back
    /// ([`crate::texback`]), the list copies it when it closes.
    pub(crate) fn texture_written(&self, resource: crate::object::This) {
        if !crate::texback::wanted(resource) {
            return;
        }
        let mut deferred = self.deferred();
        // A target whose ticket went stale (the title reused or remapped the
        // memory it tiles into) must be re-registered, or the read-back
        // would be dropped as one of memory the texture no longer holds.
        let existing = deferred
            .back_wanted
            .iter_mut()
            .find(|target| target.owner() == resource as usize);
        match existing {
            Some(entry) if !entry.fresh() => {
                if let Some(target) = crate::texback::Target::new(resource) {
                    *entry = target;
                }
            }
            None => deferred.back_wanted.extend(crate::texback::Target::new(resource)),
            Some(_) => {}
        }
    }

    /// Before the list closes: the textures its shaders wrote that are copied
    /// back go into read-back buffers ([`crate::texback::record`]).
    fn textures_back(&self) {
        const COPY_SOURCE: u32 = 0x800;
        let wanted = std::mem::take(&mut self.deferred().back_wanted);
        for target in wanted {
            if crate::pandora_gpu_desc::active() && target.copy.tr.is_none() {
                // Under GPU-resolved descriptors, compute passes writing UAV
                // textures rely on their rest state (`UNORDERED_ACCESS`)
                // without entering `self.states`. Seed `first`/`last` at that
                // rest state so `settle(COPY_SOURCE)` emits the barrier *after*
                // the list's writes instead of letting the prelude transition
                // the texture to `COPY_SOURCE` before the list executes.
                let rest = self.queue_state(crate::pandora_gpu_desc::rest_state(target.copy.flags()));
                let mut states = self.states.lock().unwrap_or_else(|e| e.into_inner());
                states
                    .entry(std::sync::Arc::as_ptr(&target.copy) as usize)
                    .or_insert_with(|| (rest, rest, target.copy.clone()));
            }
            self.settle(&target.copy, COPY_SOURCE);
            if let Some(back) = crate::texback::record(self, target) {
                self.deferred().texture_backs.push(back);
            }
        }
    }

    /// For tests: the `(first, last)` host resource states tracked for `copy`
    /// in this list.
    #[cfg(test)]
    pub(crate) fn state_bounds_of(&self, copy: &std::sync::Arc<crate::resource::HostTexture>) -> Option<(u32, u32)> {
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        states.get(&(std::sync::Arc::as_ptr(copy) as usize)).map(|&(first, last, _)| (first, last))
    }

    /// Publish depth-plane changes before a later command in this list reads them.
    /// Returns true when the depth pass changed the list's bindings.
    pub(crate) fn twins_written(&self) -> bool {
        if !self.has_twins.load(Ordering::Relaxed) {
            return false;
        }
        let mut depth_planes = false;
        {
            let mut twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
            for u in twins.values_mut().filter(|u| u.writing) {
                u.writing = false;
                u.behind[0] = Some(true);
                depth_planes |= u.twin.plane.is_some();
                self.changed_something();
            }
        }
        if depth_planes {
            self.flush_indirect();
            #[cfg(test)]
            if let Some((run, _)) = self.indirect_run().as_mut() {
                run.settled = false;
            }
            self.twins_to_depth(true);
        }
        depth_planes
    }

    /// For tests: whether the list's read-back wants a *fresh* target for
    /// `resource` — one whose ticket has not gone stale. A stale target is
    /// one the title's memory reuse invalidated, which the list must
    /// re-register on the next write of `resource`.
    #[cfg(test)]
    pub(crate) fn back_wanted_fresh(&self, resource: crate::object::This) -> bool {
        self.deferred()
            .back_wanted
            .iter()
            .any(|t| t.owner() == resource as usize && t.fresh())
    }

    /// For tests: how many texture read-backs the list recorded at its close.
    #[cfg(test)]
    pub(crate) fn texture_back_count(&self) -> usize {
        self.deferred().texture_backs.len()
    }

    /// At submission: the list that moves each texture this list uses from
    /// its real state to the one the list starts with; the textures' real
    /// states become those the list ends with. For depth textures with a
    /// colour twin it first copies the side the list uses as it finds it
    /// from the other, if a list submitted earlier left it behind. Title
    /// textures whose upload is decided at submission (`uploads`,
    /// `crate::texture::prelude_uploads`) are copied into their host copies
    /// here, right before the list runs (Belobug/VIctory-Belobug-AMD
    /// 5d6bd84).
    fn prelude_plan(
        &self, uploads: Vec<(crate::texture::PreludeUpload, bool)>,
    ) -> Option<pandora_submitwork::PreludePlan> {
        const COPY_DEST: u32 = 0x400;
        const COPY_SOURCE: u32 = 0x800;
        let host_state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
        let mut after = Vec::new();
        let (detiles, streamed, pool) = {
            let mut deferred = self.deferred();
            (deferred.detiles.clone(), deferred.streamed.clone(), deferred.pool_publish.take())
        };
        // Streamed textures (`crate::pandora_pagetiles`): the pages their steps found
        // to convert, read now (before any lock of this list's state).
        let conversions: Vec<(std::sync::Arc<crate::resource::HostTexture>, crate::pandora_pagetiles::Conversions)> = if streamed.is_empty() {
            Vec::new()
        } else {
            streamed
                .iter()
                .filter_map(|s| s.copy.streamed.as_ref()?.conversions().map(|c| (s.copy.clone(), c)))
                .collect()
        };
        let states = self.states.lock().unwrap_or_else(|e| e.into_inner());
        let twins = self.twins.lock().unwrap_or_else(|e| e.into_inner());
        if twins.is_empty() && uploads.is_empty() && states.is_empty() && detiles.is_empty() && conversions.is_empty()
            && !crate::pandora_tr::enabled() && pool.is_none()
        {
            return None;
        }
        // The copies (depth texture, twin, whether into the twin); the
        // sides are then as this list leaves them.
        let mut syncs = Vec::new();
        for u in twins.values() {
            let real = u.twin.behind.load(Ordering::Relaxed);
            let mut behind = [real & 1 != 0, real & 2 != 0];
            for side in [0, 1] {
                if u.needs[side] && behind[side] {
                    syncs.push((u.depth.clone(), u.twin.clone(), side == 1));
                    behind = [false; 2];
                }
            }
            let left = [0, 1].map(|side| u.behind[side].unwrap_or(behind[side]));
            let left = u32::from(left[0]) | (u32::from(left[1]) << 1);
            u.twin.behind.store(left, Ordering::Relaxed);
        }
        drop(twins);
        // A copy runs with its textures in the copy states: each moves
        // there from its real state, and from there to the state the list
        // starts with (back to its real state if the list does not use it).
        let mut to_copy = Vec::new();
        let mut barriers = Vec::new();
        let mut copying = std::collections::HashMap::new();
        for (depth, twin, colour) in &syncs {
            let (from, to) = if *colour {
                (depth, &twin.colour)
            } else {
                (&twin.colour, depth)
            };
            for (texture, state) in [(from, COPY_SOURCE), (to, COPY_DEST)] {
                let key = std::sync::Arc::as_ptr(texture) as usize;
                let real = texture.state.load(Ordering::Relaxed);
                copying.insert(key, state);
                if real != state {
                    to_copy.push(transition(
                        &texture.texture,
                        host_state(real),
                        host_state(state),
                    ));
                    if !states.contains_key(&key) {
                        barriers.push(transition(
                            &texture.texture,
                            host_state(state),
                            host_state(real),
                        ));
                    }
                }
            }
        }
        // The uploads decided at submission: each host copy to the copy
        // destination state, and from there to the state the list starts
        // with (back to its real state if the list does not use it).
        let mut aliasing = Vec::new();
        let mut prepared = Vec::new();
        for (upload, first_upload) in uploads {
            let copy = &upload.copy;
            let key = std::sync::Arc::as_ptr(copy) as usize;
            // A texture cut from a block may lie where another did: what the
            // card holds of that one is done with before the first upload
            // into this one.
            if first_upload && crate::pool::is_pooled(&copy.texture) {
                aliasing.push(D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                            pResourceBefore: std::mem::ManuallyDrop::new(None),
                            // SAFETY: a borrowed pointer the barrier never releases.
                            pResourceAfter: unsafe { std::mem::transmute_copy(&copy.texture) },
                        }),
                    },
                });
            }
            let real = copying.get(&key).copied().unwrap_or_else(|| copy.state.load(Ordering::Relaxed));
            if real != COPY_DEST {
                to_copy.push(transition(&copy.texture, host_state(real), host_state(COPY_DEST)));
                if !states.contains_key(&key) {
                    barriers.push(transition(&copy.texture, host_state(COPY_DEST), host_state(real)));
                }
            }
            copying.insert(key, COPY_DEST);
            prepared.push(upload);
        }
        // The streamed textures whose tiles the prelude converts: to the copy
        // destination state as the uploads' host copies.
        for (copy, _) in &conversions {
            let key = std::sync::Arc::as_ptr(copy) as usize;
            let real = copying.get(&key).copied().unwrap_or_else(|| copy.state.load(Ordering::Relaxed));
            if real != COPY_DEST {
                to_copy.push(transition(&copy.texture, host_state(real), host_state(COPY_DEST)));
                if !states.contains_key(&key) {
                    barriers.push(transition(&copy.texture, host_state(COPY_DEST), host_state(real)));
                }
            }
            copying.insert(key, COPY_DEST);
        }
        let aliased_prelude = {
            let tracker = self.alias_tracker.lock().unwrap_or_else(|e| e.into_inner());
            crate::alias_rt::resolve_prelude(&tracker)
        };
        for copy in &aliased_prelude {
            aliasing.push(crate::alias_rt::aliasing_barrier(&copy.texture));
        }
        let tr_prelude = if crate::pandora_tr::enabled() {
            self.tr_tracker.lock().unwrap_or_else(|e| e.into_inner()).prelude()
        } else {
            Vec::new()
        };
        barriers.extend(states.iter().filter_map(|(key, (first, last, copy))| {
            let mut final_state = *last;
            if self.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE && crate::pandora_gpu_desc::active() && copy.tr.is_none() {
                final_state = crate::pandora_gpu_desc::rest_state(copy.flags());
                if *last != final_state {
                    after.push(transition(&copy.texture, host_state(*last), host_state(final_state)));
                }
            }
            let real = copy.state.swap(final_state, Ordering::Relaxed);
            let real = if copying.is_empty() { real } else { copying.get(key).copied().unwrap_or(real) };
            (real != *first)
                .then(|| transition(&copy.texture, host_state(real), host_state(*first)))
        }));
        if barriers.is_empty() && syncs.is_empty() && prepared.is_empty() && detiles.is_empty()
            && aliasing.is_empty() && tr_prelude.is_empty() && conversions.is_empty() && pool.is_none() && after.is_empty()
        {
            return None;
        }
        Some(pandora_submitwork::PreludePlan {
            state: self.prelude.clone(),
            detiles,
            pool,
            conversions,
            syncs,
            aliasing,
            aliases: aliased_prelude,
            to_copy,
            barriers,
            after,
            uploads: prepared,
            tr: tr_prelude,
        })
    }

    /// Notes what the command about to be recorded does, as a marker
    /// command whose text the list keeps (diagnostics, with device-removed
    /// data on): the report pairs the breadcrumbs' marker commands with the
    /// texts in order and names the commands a fault stopped among.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_op(&self, what: impl FnOnce() -> String) {
        self.note(what, None);
    }

    /// As [`HostList::note_op`], for a copy that reads the host GPU range
    /// `(address, bytes)`: the report places the faulting address in it.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_read(&self, what: impl FnOnce() -> String, range: (u64, u64)) {
        self.note(what, Some(range));
    }

    #[cfg(feature = "diagnostics")]
    fn note(&self, what: impl FnOnce() -> String, range: Option<(u64, u64)>) {
        // A timing run stamps and keeps the texts without the markers, so
        // the sums by pipeline need no device-removed data.
        let dred = dred_on();
        if !dred && !timing() && !gpu_times() {
            crate::capture::op(std::ptr::from_ref(self) as usize, what);
            return;
        }
        {
            let started = std::time::Instant::now();
            let at = self.notes.lock().unwrap_or_else(|e| e.into_inner()).len() as u32;
            if let Some((heap, _)) = self.stamps() && at < STAMPS - 1 {
                // SAFETY: an open list and our query heap.
                unsafe { self.list.EndQuery(heap, D3D12_QUERY_TYPE_TIMESTAMP, at) };
            }
            let what = what();
            crate::capture::op(std::ptr::from_ref(self) as usize, || what.clone());
            if dred {
                let text: Vec<u16> = what.encode_utf16().chain([0]).collect();
                const UNICODE: u32 = 0;
                // SAFETY: an open list; the marker is copied when recorded.
                unsafe {
                    self.list.SetMarker(UNICODE, Some(text.as_ptr().cast()), 2 * text.len() as u32)
                };
            }
            self.notes
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .push((what, range));
            crate::copystat::add(crate::copystat::C::NoteNs, started.elapsed().as_nanos() as u64);
        }
    }

    /// Whether nothing recorded since the list was opened does any work:
    /// no draw or dispatch (the first keeps its pipeline), no copy, clear,
    /// upload or resolve (they defer a step or move a texture's state), no
    /// bottom-of-pipe write. State set on the list does not count.
    pub(crate) fn untouched(&self) -> bool {
        {
            let deferred = self.deferred();
            if !(deferred.copies.is_empty()
                && deferred.uploads.is_empty()
                && deferred.kept.is_empty()
                && deferred.native_buffer_owners.is_empty()
                && deferred.recording_objects.is_empty()
                && deferred.textures.is_empty()
                && deferred.backs.is_empty()
                && deferred.texture_backs.is_empty())
            {
                return false;
            }
        }
        self.states.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
            && self.twins.lock().unwrap_or_else(|e| e.into_inner()).is_empty()
    }

    /// Notes an indirect execution, while device-removed data is kept
    /// ([`indirects`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn ran_indirect(&self, pipeline: usize, name: &str, kind: u32, count: u32, user: &[u32]) {
        if dred_on() || dred_light() {
            self.indirects.lock().unwrap_or_else(|e| e.into_inner()).note(pipeline, name, kind, count, user);
        }
    }

    /// Notes a pipeline the list binds.
    pub(crate) fn used_pipeline(&self, name: &str) {
        {
            let mut pipelines = self.pipelines.lock().unwrap_or_else(|e| e.into_inner());
            if !pipelines.contains(name) {
                pipelines.insert(name.to_owned());
            }
        }
        if crate::cardmeter::pipelines() {
            // The pipeline before it ends here on the card's clock.
            crate::cardmeter::end(&self.list, crate::cardmeter::Span::from_raw(self.pipeline_meter.swap(u32::MAX, Ordering::Relaxed)));
            self.pipeline_meter.store(crate::cardmeter::begin_named(&self.list, name).raw(), Ordering::Relaxed);
        }
    }

    /// The list binds a pipeline: it and its root signature are kept until
    /// the list is reset, and its name noted, the first time only (a kept
    /// object's address names no other).
    pub(crate) fn bind_pipeline(&self, pipeline: &crate::pipeline::host::HostPipeline) {
        #[cfg(feature = "diagnostics")]
        crate::record_census::pipeline_use(&self.list, pipeline.pso.as_raw() as usize, pipeline.root.as_raw() as usize);
        {
            let mut deferred = self.deferred();
            if !deferred.recording_uses.first_retain(&pipeline.pso_slot) {
                return;
            }
            deferred.recording_objects.push(pipeline.pso.clone().into());
            let first_root = deferred.recording_uses.first_retain(&pipeline.root_slot);
            if first_root {
                deferred.recording_objects.push(pipeline.root.clone().into());
            }
            #[cfg(feature = "diagnostics")]
            crate::record_census::pipeline_kept(&self.list, pipeline.pso.as_raw() as usize,
                first_root.then(|| pipeline.root.as_raw() as usize));
        }
        self.used_pipeline(&pipeline.name);
    }

    #[cfg(test)]
    pub(crate) fn kept_len(&self) -> usize {
        let deferred = self.deferred();
        deferred.kept.len() + deferred.native_buffer_owners.len() + deferred.recording_objects.len()
    }

    fn recording_data<'a, T>(&'a self, data: &'a recording::Data<T>) -> recording::Access<'a, T> {
        if self.recording_closed.load(Ordering::Acquire) {
            // SAFETY: Close published the data. A submitted list cannot reset
            // before it retires, and closed readers serialize on this field.
            return unsafe { data.submitted() };
        }
        #[cfg(feature = "diagnostics")]
        crate::record_census::touch(&self.list);
        // SAFETY: the still-open list has an exclusive recording owner. Each
        // caller keeps its field borrow local and releases it before Close.
        unsafe { data.recording() }
    }

    fn deferred(&self) -> recording::Access<'_, Deferred> {
        self.recording_data(&self.deferred)
    }

    pub(crate) fn set_native_label(&self, signal: crate::pandora_native_adapt::sync::LabelSignal) {
        self.deferred().native_label = Some(signal);
    }

    pub(crate) fn native_label(&self) -> Option<crate::pandora_native_adapt::sync::LabelSignal> {
        self.deferred().native_label
    }

    /// Copies `len` bytes from `src` to `dst` when the list is submitted.
    pub(crate) fn defer_copy(&self, dst: *mut u8, src: *const u8, len: usize) {
        let mut deferred = self.deferred();
        let copy_dst = dst as usize;
        deferred.placed_written.retain(|(a, b, _)| *b <= copy_dst || *a >= copy_dst.saturating_add(len));
        COPIES_JOINED[0].fetch_add(1, Ordering::Relaxed);
        // A copy that goes on where the one recorded just before it ended,
        // source and destination both: with `join_copies` the two are one
        // step.
        if let Some(Step::Copy(d, s, n)) = deferred.copies.last_mut()
            && continues((*d, *s, *n), (dst as usize, src as usize, len))
        {
            COPIES_JOINED[1].fetch_add(1, Ordering::Relaxed);
            if join_copies() {
                *n += len;
                return;
            }
        }
        deferred
            .copies
            .push(Step::Copy(dst as usize, src as usize, len));
        deferred.title_written();
        self.changed_something();
    }

    /// Copies `len` bytes of title memory at `src` into the list's upload
    /// memory at `dst` when the list is submitted.
    pub(crate) fn defer_fill(&self, dst: *mut u8, src: *const u8, len: usize) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, None));
    }

    /// The host address of `len` bytes of scratch memory that hold the title
    /// memory at `src` as of the list's submission: one fill for every ask
    /// until the list next writes title memory.
    pub(crate) fn fill_scratch(&self, src: *const u8, len: u64) -> Option<u64> {
        let key = (src as usize, len as usize);
        let known = self.deferred().filled.get(&key).copied();
        if known.is_some() {
            return known;
        }
        if let Some(shadow) = crate::pandora_unified::find(src as u64, len) {
            let copy = self.unified_snapshot(src as u64, len, &shadow)?;
            // SAFETY: the list retains this buffer through its last use.
            let gpu = unsafe { copy.GetGPUVirtualAddress() };
            self.deferred().filled.insert(key, gpu);
            return Some(gpu);
        }
        if let Some(copy) = crate::pandora_tr::buffer(src as u64, len) {
            let buffer = self.copy_scratch(host()?, len.next_multiple_of(256))?;
            let offset = copy.tr.as_ref()?.offset(src as u64);
            let _ = self.use_tr(&copy, D3D12_RESOURCE_STATE_COPY_SOURCE.0 as u32);
            // SAFETY: open list and checked ranges in two non-aliasing buffers.
            let gpu = unsafe {
                crate::barstat::rb(&self.list, &[transition(&buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                gpu_mark!(&self.list, Ours, "layer buffer snapshot");
                gpu_command!(self.list, Copy, CopyBufferRegion(&buffer, 0, &copy.texture, offset, len));
                crate::barstat::rb(&self.list, &[transition(&buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
                buffer.GetGPUVirtualAddress()
            };
            self.deferred().filled.insert(key, gpu);
            return Some(gpu);
        }
        if crate::pandora_unified::overlaps(src as usize, len as usize) {
            return None;
        }
        if card_steps::stage() > 0
            && scratch_shared()
            && let Some(gpu) = self.fill_scratch_shared(key, src, len)
        {
            return Some(gpu);
        }
        let (gpu, to) = self.scratch(len)?;
        self.defer_fill(to, src, len as usize);
        self.deferred().filled.insert(key, gpu);
        Some(gpu)
    }

    fn fill_scratch_shared(&self, key: (usize, usize), src: *const u8, len: u64) -> Option<u64> {
        let (buffer, gpu, at, to) = self.scratch_alloc_from(&self.shared_scratch, len, true)?;
        let fill = card_steps::FillTo::Buffer(buffer.expect("need_buffer"), at);
        let mut deferred = self.deferred();
        deferred.copies.push(Step::Fill(to as usize, src as usize, len as usize, Some(fill)));
        deferred.filled.insert(key, gpu);
        Some(gpu)
    }

    /// Scratch memory that holds the `len` bytes of title memory at `src` as
    /// of the list's submission, for the constant view in `slot` (a title
    /// heap's address, and the slot): the buffer and the GPU address.
    /// `VICTORY_CBV_ONCE=1`: the constant views of the same bytes share one
    /// copy until the list next writes title memory. Without it every view
    /// has a copy of its own, even when many views point at the same bytes.
    /// A shared copy
    /// is filled on the CPU, not by the card ([`card_steps`]), which makes
    /// a slot show its own copy.
    pub(crate) fn constants_held(&self, src: *const u8, len: u64, slot: (usize, u32)) -> Option<(ID3D12Resource, u64)> {
        let key = (src as usize, len as usize);
        if cbv_once() {
            let mut deferred = self.deferred();
            if let Some((buffer, gpu, to, shared)) = deferred.constants.get(&key).cloned() {
                // Its fill, one of the last steps: no longer the card's.
                let left = shared
                    || deferred.copies.iter_mut().rev().take(256).any(|step| match step {
                        Step::Fill(dst, _, _, fill_to) if *dst == to => {
                            *fill_to = None;
                            true
                        }
                        _ => false,
                    });
                if left {
                    if !shared && let Some(known) = deferred.constants.get_mut(&key) {
                        known.3 = true;
                    }
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::CbvShared, 1);
                    return Some((buffer, gpu));
                }
            }
        }
        let (buffer, gpu, to) = self.scratch_held(len)?;
        self.defer_constants(to, src, len as usize, slot);
        if cbv_once() {
            self.deferred().constants.insert(key, (buffer.clone(), gpu, to as usize, false));
        }
        Some((buffer, gpu))
    }

    pub(crate) fn hold_published(
        &self,
        table: &std::sync::Arc<crate::pandora_desc_publish::Table>,
        claimed: &std::sync::atomic::AtomicBool,
        heap: usize,
        fills: &[crate::pandora_desc_publish::Fill],
    ) -> Result<u32, crate::pandora_desc_publish::Miss> {
        use crate::pandora_desc_publish::Miss;
        if !fills.is_empty() && (crate::port_cbv::in_place_on() || self.has_placed.load(Ordering::Relaxed)) {
            // A CBV can be a snapshot of a GPU write earlier in its list.
            return Err(Miss::ConstantOrder);
        }
        let key = std::sync::Arc::as_ptr(table) as usize;
        let mut deferred = self.deferred();
        if let Some((_, offset)) = deferred.published.get(&key) {
            return Ok(*offset);
        }
        // Another list's CBVs take independent submission-time snapshots.
        // The first one uses the writer's descriptors. Later recordings
        // keep their separate run, allocating just once per version/list.
        let local = if !fills.is_empty() && claimed.swap(true, Ordering::AcqRel) {
            let local = table.for_list().ok_or(Miss::ListCapacity)?;
            deferred.kept_published.push(local.clone());
            local
        } else {
            table.clone()
        };
        for fill in local.fills() {
            deferred.copies.push(Step::Fill(
                fill.dst,
                fill.src as usize,
                fill.size as usize,
                Some(card_steps::FillTo::Slot(heap, fill.index)),
            ));
        }
        let offset = local.base_offset();
        deferred.published.insert(key, (table.clone(), offset));
        Ok(offset)
    }

    /// As [`HostList::defer_fill`], for upload memory that only `slot` (a
    /// title heap's address, and the slot) shows.
    fn defer_constants(&self, dst: *mut u8, src: *const u8, len: usize, slot: (usize, u32)) {
        self.deferred()
            .copies
            .push(Step::Fill(dst as usize, src as usize, len, Some(card_steps::FillTo::Slot(slot.0, slot.1))));
    }

    /// As [`HostList::defer_fill`], for the beginning of a buffer
    /// [`HostList::upload`] made.
    pub(crate) fn defer_fill_buffer(&self, buffer: &ID3D12Resource, dst: *mut u8, src: *const u8, len: usize) {
        let to = (card_steps::stage() > 1).then(|| card_steps::FillTo::Buffer(buffer.clone(), 0));
        self.deferred().copies.push(Step::Fill(dst as usize, src as usize, len, to));
    }

    /// The recording reads `[address, address + len)` of title memory where
    /// it lies, if that is the native shared span ([`pandora_inflight`]).
    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_native_read(&self, address: u64, len: u64, kind: u8) {
        if pandora_inflight::inside(address, len) {
            self.deferred().native_reads.insert((address, len.min(u64::from(u32::MAX)) as u32, kind));
        }
    }

    #[cfg(feature = "diagnostics")]
    fn take_native_reads(&self) -> Vec<(u64, u32, u8)> {
        self.deferred().native_reads.drain().collect()
    }

    pub(crate) fn keep_unified(&self, shadow: &crate::shadow::Shadow) {
        let address = shadow.reserved_gpu_address();
        #[cfg(feature = "diagnostics")]
        crate::record_census::requested_keep(&self.list, shadow.buffer.as_raw() as usize,
            address.map(|address| Arc::as_ptr(address) as usize));
        let mut deferred = self.deferred();
        let Deferred { recording_uses, native_buffers, native_buffer_owners, native_buffer_addresses, .. } = &mut *deferred;
        let usage = recording_uses.get_mut(&shadow.record_slot);
        if usage.first_retain() {
            native_buffer_owners.push(shadow.buffer.clone());
            #[cfg(feature = "diagnostics")]
            crate::record_census::retained_keep(&self.list, Some(shadow.buffer.as_raw() as usize), None);
        }
        if pandora_async_compute::enabled() {
            let buffer = shadow.buffer.as_raw() as usize;
            let _actual = Deferred::note_access(native_buffers, usage, buffer, false);
            #[cfg(feature = "diagnostics")]
            crate::record_census::buffer_access(&self.list, buffer, false, _actual);
        }
        if let Some(address) = address
            && recording_uses.first_retain(&address.1)
        {
            native_buffer_addresses.push(address.clone());
            #[cfg(feature = "diagnostics")]
            crate::record_census::retained_keep(&self.list, None, Some(Arc::as_ptr(address) as usize));
        }
    }

    pub(crate) fn note_buffer_access(&self, shadow: &crate::shadow::Shadow, write: bool) {
        self.note_host_buffer_access(&shadow.buffer, &shadow.record_slot, write);
    }

    /// Indirect dispatch used to retain the selected shadow in its argument
    /// wrapper. Keep that mapping owner once until the same list fence.
    pub(crate) fn keep_dispatch_arguments(&self, shadow: &Arc<crate::shadow::Shadow>) {
        let mut deferred = self.deferred();
        let first = deferred.recording_uses.first_retain(shadow.indirect_slot());
        if first {
            deferred.indirect_shadows.push(shadow.clone());
        }
        #[cfg(feature = "diagnostics")]
        crate::record_census::indirect_shadow(&self.list, Arc::as_ptr(shadow) as usize, first);
    }

    pub(crate) fn note_host_buffer_access(&self, buffer: &ID3D12Resource, slot: &Arc<crate::recording_slots::ObjectSlot>, write: bool) {
        if pandora_async_compute::enabled() {
            let buffer = buffer.as_raw() as usize;
            let _actual = self.deferred().record_buffer_access(buffer, slot, write);
            #[cfg(feature = "diagnostics")]
            crate::record_census::buffer_access(&self.list, buffer, write, _actual);
        }
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn note_diagnostic_buffer_access(&self, buffer: &ID3D12Resource, write: bool) {
        let slot = crate::recording_slots::ObjectSlot::for_object(buffer);
        self.note_host_buffer_access(buffer, &slot, write);
    }

    /// A batched clamp was recorded: what shaders are declared to write
    /// from here on is noted for [`HostList::batch_written`]
    /// (`VICTORY_INDIRECT_BATCH=3`).
    pub(crate) fn batch_opened(&self) {
        self.deferred().batch_writes = Some(crate::indirect::batch::WriteLog::default());
    }

    /// Shaders of the list write `len` bytes from title `address` on, in
    /// memory no step is deferred for (title memory itself).
    pub(crate) fn note_batch_write(&self, address: u64, len: u64) {
        crate::pandora_engine_dynamic::gpu_write(address, len);
        crate::pandora_desc_publish::gpu_write(address, len);
        #[cfg(feature = "diagnostics")]
        pandora_inflight::shaders_write(address, len);
        if let Some(log) = &mut self.deferred().batch_writes {
            log.note(address, len);
        }
    }

    /// Whether shaders may have written any of `len` bytes from title
    /// `address` on since the last batched clamp (true if none was noted).
    pub(crate) fn batch_written(&self, address: u64, len: u64) -> bool {
        self.deferred().batch_writes.as_ref().is_none_or(|log| log.touches(address, len))
    }

    /// A read back: once the list has run, `rows` rows of `row` bytes go
    /// from `buffer` (rows 256-byte pitched, see `PlacedFootprint::host_rows`)
    /// to title memory at `dst`, pitched `pitch`. The buffer lives until
    /// the list is reset.
    pub(crate) fn defer_read_back_from(&self, buffer: crate::texback::ReadBack, dst: *mut u8, rows: [usize; 3], source: usize) {
        self.deferred().backs.push((buffer, dst as usize, rows, source));
    }

    pub(crate) fn keep_query_target(&self, target: crate::object::This) {
        self.deferred().query_targets.push(crate::resource::ReadbackTarget::retain(target));
    }

    pub(crate) fn note_native_readback(&self, address: u64, len: u64) {
        self.deferred().native_readbacks.push((address as usize, (address + len) as usize));
    }

    fn readback_ranges(&self, ranges: &mut Vec<(usize, usize)>) {
        let deferred = self.deferred();
        ranges.extend_from_slice(&deferred.native_readbacks);
        ranges.extend(deferred.texture_backs.iter().map(crate::texback::Back::range));
        ranges.extend(deferred.backs.iter().map(|(_, at, [row, rows, pitch], _)| {
            (*at, at + rows.saturating_sub(1) * pitch + row)
        }));
    }

    /// A device-local temporary returned to the UAV pool after this list
    /// lands. Its caller leaves it in COMMON before closing the list.
    pub(crate) fn copy_scratch(&self, host: &Host, len: u64) -> Option<ID3D12Resource> {
        let size = uav_pool::uav_bucket_size(len);
        let buffer = uav_pool::take_uav(host, size)?;
        self.deferred().retired_uavs.push((buffer.clone(), size));
        Some(buffer)
    }

    #[cfg(test)]
    pub(crate) fn defer_texture_back(&self, back: crate::texback::Back) {
        self.deferred().texture_backs.push(back);
    }

    /// A mapped upload buffer of at least `size` bytes, alive until the list
    /// is reset: from a pool by size class ([`UPLOAD_SPARE`]), so that it may
    /// hold what an earlier list wrote. Callers write or zero the bytes they
    /// use and copy by offset, never the whole buffer.
    pub(crate) fn upload(&self, host: &Host, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // With [`card_steps`] the card may be the one that fills it.
        let shared = card_steps::stage() > 1;
        if upload_pool_most() > 0 {
            let class = size.max(64 << 10).next_power_of_two();
            let chunk = match take_upload(shared, class) {
                Some(chunk) => chunk,
                None => {
                    let (buffer, data) = if shared { host.shared_buffer(class)? } else { host.upload_buffer(class)? };
                    name(&buffer, || format!("list upload, pooled {class:#x}"));
                    {
                        // SAFETY: a live buffer.
                        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
                        Chunk { buffer, data: data as usize, gpu, wb: false }
                    }
                }
            };
            let out = (chunk.buffer.clone(), chunk.data as *mut u8);
            self.deferred().pooled.push((chunk, class, shared));
            return Some(out);
        }
        // (Every caller writes all `size` bytes: one taken again may be.)
        let (buffer, data) = if shared {
            recycled(recycle::Kind::Shared, size, |size| host.shared_buffer(size))?
        } else {
            recycled(recycle::Kind::Upload, size, |size| host.upload_buffer(size))?
        };
        name(&buffer, || format!("list upload {size:#x}"));
        self.deferred().hold_upload(buffer.clone(), size);
        Some((buffer, data))
    }

    /// `len` bytes of scratch memory (256-byte aligned; CPU write-back `L0`
    /// when `VICTORY_SCRATCH_WB=1`, otherwise write-combined upload memory)
    /// alive until the list is reset: the host GPU address and the CPU pointer.
    pub(crate) fn scratch(&self, len: u64) -> Option<(u64, *mut u8)> {
        let (_, gpu, _, data) = self.scratch_alloc(len, false)?;
        Some((gpu, data))
    }

    /// [`HostList::scratch`] and the buffer it lies in, for a descriptor
    /// slot to hold: the slot outlives the list's use of it.
    pub(crate) fn scratch_held(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, gpu, _, data) = self.scratch_alloc(len, true)?;
        Some((buffer.expect("need_buffer"), gpu, data))
    }

    /// [`HostList::scratch`]: the buffer, the offset in it and the CPU
    /// pointer.
    pub(crate) fn scratch_at(&self, len: u64) -> Option<(ID3D12Resource, u64, *mut u8)> {
        let (buffer, _, at, data) = self.scratch_alloc(len, true)?;
        Some((buffer.expect("need_buffer"), at, data))
    }

    /// [`HostList::scratch`]: optional cloned buffer (only when `need_buffer`),
    /// GPU virtual address, byte offset in the buffer, and CPU pointer.
    fn scratch_alloc(&self, len: u64, need_buffer: bool) -> Option<(Option<ID3D12Resource>, u64, u64, *mut u8)> {
        self.scratch_alloc_from(&self.scratch, len, need_buffer)
    }

    fn scratch_alloc_from(
        &self,
        scratch: &Mutex<Scratch>,
        len: u64,
        need_buffer: bool,
    ) -> Option<(Option<ID3D12Resource>, u64, u64, *mut u8)> {
        let host = host()?;
        let mut s = scratch.lock().unwrap_or_else(|e| e.into_inner());
        let shared = s.shared;
        let len = len.max(1).next_multiple_of(256);
        if len > SCRATCH_CHUNK {
            drop(s);
            // One-shot streaming allocation (>4 MiB): stay write-combined for upload scratch to avoid L3 eviction.
            let (buffer, data) = if shared { host.shared_buffer(len)? } else { host.upload_buffer(len)? };
            name(&buffer, || format!("list {}scratch {len:#x}", if shared { "shared " } else { "" }));
            // SAFETY: a live buffer.
            let gpu = unsafe { buffer.GetGPUVirtualAddress() };
            let out_buf = need_buffer.then(|| buffer.clone());
            self.deferred().hold_upload(buffer, len);
            return Some((out_buf, gpu, 0, data));
        }
        // The chunk in use while `len` fits in what is left of it, else the
        // next one (a list's first chunk may be a small one).
        while s.current < s.chunks.len() && s.used + len > s.chunks[s.current].1 {
            (s.current, s.used) = (s.current + 1, 0);
        }
        if s.current == s.chunks.len() {
            let size = if scratch_pool() && s.chunks.is_empty() && len <= SCRATCH_FIRST {
                SCRATCH_FIRST
            } else {
                SCRATCH_CHUNK
            };
            let (chunk, size) = take_chunk_kind(host, size, !shared && scratch_wb(host), shared)?;
            s.chunks.push((chunk, size));
            s.used = 0;
        }
        let chunk = &s.chunks[s.current].0;
        let at = s.used;
        let gpu = chunk.gpu + at;
        let ptr = (chunk.data + at as usize) as *mut u8;
        let out_buf = need_buffer.then(|| chunk.buffer.clone());
        s.used += len;
        Some((out_buf, gpu, at, ptr))
    }

    /// The bytes of scratch chunks the list holds now (after a reset:
    /// none while lists share their chunks).
    pub(crate) fn scratch_kept(&self) -> u64 {
        [&self.scratch, &self.shared_scratch]
            .into_iter()
            .map(|m| m.lock().unwrap_or_else(|e| e.into_inner()).chunks.iter().map(|c| c.1).sum::<u64>())
            .sum()
    }

    /// The host address of the list's indirect-work budget, zeroed at each
    /// submission of the list from the first use after a reset on.
    #[cfg(test)]
    pub(crate) fn budget(&self) -> Option<u64> {
        // (`VICTORY_BUDGET_PACK=1`: a slot of a shared buffer; memory stack by skornuta,
        // skornuta/victory-memory-stack 57fb136, GPL-3.0.)
        let budget = self.budget.get_or_init(Budget::new).as_ref()?;
        let (buffer, offset) = budget.place();
        let data = budget.data();
        let card = self.card_budget.get_or_init(|| self.make_card_budget()).as_ref();
        let mut deferred = self.deferred();
        if !deferred.budget_zeroed {
            deferred.budget_zeroed = true;
            let at = data;
            // SAFETY: the list's own mapped words, written before it runs.
            // The words after the budget hold what the clamp noted about the
            // list's last run (mesh dispatches: the largest group count
            // asked for, the groups asked in all; the records refused, the
            // largest cost; with the card's copy, as
            // the list's end copied them here): taken, then zeroed.
            let notes = Box::new(move || unsafe {
                let words = at as *mut u32;
                let (largest, all) = (words.add(1).read_volatile(), words.add(2).read_volatile());
                MESH_GROUPS[0].fetch_max(u64::from(largest), Ordering::Relaxed);
                MESH_GROUPS[1].fetch_add(u64::from(all), Ordering::Relaxed);
                let (refused, biggest) = (words.add(3).read_volatile(), words.add(4).read_volatile());
                BUDGET_NOTES[0].fetch_add(u64::from(refused), Ordering::Relaxed);
                BUDGET_NOTES[1].fetch_max(u64::from(biggest), Ordering::Relaxed);
                for k in 0..5 {
                    words.add(k).write_volatile(0);
                }
            });
            deferred.copies.push(Step::Host(notes, (0, 0)));
            drop(deferred);
            if let Some(card) = card {
                self.zero_card_budget(card);
            }
        }
        // SAFETY: a live buffer; a packed budget lies `offset` into its own.
        Some(unsafe { card.map_or_else(|| buffer.GetGPUVirtualAddress() + offset, |card| card.GetGPUVirtualAddress()) })
    }

    /// The budget's words in the card's own memory ([`card_budget`]), if
    /// the list can zero them itself (`WriteBufferImmediate`).
    #[cfg(test)]
    fn make_card_budget(&self) -> Option<ID3D12Resource> {
        if !card_budget() {
            return None;
        }
        self.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
        let buffer = uav_pool::take_uav(host()?, uav_pool::CARD_BUDGET_BYTES)?;
        name(&buffer, || "indirect budget".to_owned());
        Some(buffer)
    }

    /// Records, before the list's first clamp, the zeroing of the card's
    /// copy of the budget: common, written as a copy, then left for
    /// unordered access until the list closes ([`HostList::card_budget_out`]).
    #[cfg(test)]
    fn zero_card_budget(&self, card: &ID3D12Resource) {
        let Ok(list2) = self.list.cast::<ID3D12GraphicsCommandList2>() else {
            return;
        };
        // SAFETY: a live buffer.
        let at = unsafe { card.GetGPUVirtualAddress() };
        let zeros = [0u64, 4, 8, 12, 16].map(|offset| D3D12_WRITEBUFFERIMMEDIATE_PARAMETER {
            Dest: at + offset,
            Value: 0,
        });
        // SAFETY: an open list; the buffer is the list's own and in the
        // common state at the start of every recording.
        unsafe {
            crate::barstat::rb(&self.list, &[transition(
                card,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_COPY_DEST,
            )]);
            gpu_mark!(&self.list, Ours, "indirect budget zero");
            gpu_command!(list2, Sync, WriteBufferImmediate(zeros.len() as u32, zeros.as_ptr(), None));
            crate::barstat::rb(&self.list, &[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
    }

    /// Before the list closes, if this recording charged the card's copy
    /// of the budget: its notes on mesh records go to the mapped words
    /// (read at the next submission), and it goes back to common.
    #[cfg(test)]
    fn card_budget_out(&self) {
        if !self.deferred().budget_zeroed || close_lean() >= 1 {
            return;
        }
        let (Some(Some(card)), Some(Some(budget))) =
            (self.card_budget.get(), self.budget.get())
        else {
            return;
        };
        let (mapped, offset) = budget.place();
        // SAFETY: an open list; both buffers are the list's own. The
        // mapped one is promoted from common to the copy destination.
        unsafe {
            crate::barstat::rb(&self.list, &[transition(
                card,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            gpu_mark!(&self.list, Ours, "indirect budget readback");
            gpu_command!(self.list, Copy, CopyBufferRegion(mapped, offset + 4, card, 4, 16));
            crate::barstat::rb(&self.list, &[transition(
                card,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    /// A device-local unordered-access buffer of at least `size` bytes for
    /// clamped indirect arguments, reused across executions and resets of the
    /// list. Smaller buffers replaced mid-list stay alive until
    /// [`HostList::reset`].
    pub(crate) fn indirect_scratch(&self, size: u64) -> Option<ID3D12Resource> {
        let needed = size.max(crate::ahead::SIZE);
        let mut slot = self.indirect_args.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((buffer, cap)) = &*slot
            && *cap >= needed
        {
            return Some(buffer.clone());
        }
        let prev = slot.as_ref().map_or(0, |(_, cap)| *cap);
        let alloc = uav_pool::uav_bucket_size(prev.saturating_mul(2).max(needed));
        let buffer = uav_pool::take_uav(host()?, alloc)?;
        name(&buffer, || format!("indirect arguments {alloc:#x}"));
        let old = slot.replace((buffer.clone(), alloc));
        drop(slot);
        if let Some((old_buf, old_cap)) = old {
            // It ends the list common, as every scratch buffer does.
            self.indirect_common(&old_buf);
            self.deferred().retired_uavs.push((old_buf, old_cap));
        }
        Some(buffer)
    }

    /// Where the next batch of clamped records goes: a device-local buffer
    /// the list keeps from recording to recording, the batch's place in it
    /// and the state the buffer is in. Every batch of a recording has a place
    /// of its own: the executions before it may still read theirs.
    pub(crate) fn batch_place(&self) -> Option<(ID3D12Resource, u32, D3D12_RESOURCE_STATES)> {
        use crate::indirect::batch::{JOBS, SLOT};
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let (buffer, i) = ((args.1 / BATCHES) as usize, args.1 % BATCHES);
        if buffer == args.0.len() {
            // One a list that has run gave back ([`HostList::reset`]), else a
            // new one.
            let spare = BATCH_SPARES.lock().unwrap_or_else(|e| e.into_inner()).pop();
            let made = match spare {
                Some(spare) => spare,
                None => {
                    let size = uav_pool::BATCH_ARGS_BYTES;
                    let made = uav_pool::take_uav(host()?, size)?;
                    name(&made, || format!("indirect batches {size:#x}"));
                    made
                }
            };
            args.0.push(made);
        }
        args.1 += 1;
        // (Its first batch finds it as the recording before left it:
        // `batches_common`.)
        let state = if i == 0 { D3D12_RESOURCE_STATE_COMMON } else { D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT };
        Some((args.0[buffer].clone(), i * JOBS * SLOT, state))
    }

    /// Before the list closes: the buffers of `HostList::between` go back to
    /// the common state, so repeated submissions and pool reuse find them so.
    fn between_common(&self) {
        let between = std::mem::take(&mut self.deferred().between_uavs);
        if between.is_empty() {
            return;
        }
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = between
            .iter()
            .map(|(b, _)| transition(b, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        // SAFETY: an open list and live buffers this recording left in
        // `COPY_SOURCE`.
        unsafe { gpu_barriers!(self.list, ResourceBarrier, &barriers) };
        self.deferred().retired_uavs.extend(between);
    }

    /// Before the list closes: the scratch buffers of the batched clamps go
    /// back to the common state, where the next recording expects them.
    fn batches_common(&self) {
        let mut args = self.batch_args.lock().unwrap_or_else(|e| e.into_inner());
        let used = std::mem::take(&mut args.1).div_ceil(BATCHES) as usize;
        if close_lean() >= 2 {
            return;
        }
        let barriers: Vec<D3D12_RESOURCE_BARRIER> = args.0[..used]
            .iter()
            .map(|b| transition(b, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT, D3D12_RESOURCE_STATE_COMMON))
            .collect();
        if !barriers.is_empty() {
            // SAFETY: an open list and live buffers this recording left in
            // `INDIRECT_ARGUMENT`.
            unsafe { crate::barstat::rb(&self.list, &barriers) };
        }
    }

    /// Moves `scratch` back to the common state if a clamp left it readable
    /// as indirect arguments ([`HostList::indirect_readable`]): where the
    /// list's first clamp expects it. Done before the list closes and before
    /// a bigger scratch buffer replaces it: one barrier per list (where
    /// there was one per indirect execution), and the list ends as it
    /// begins however it is submitted.
    fn indirect_common(&self, scratch: &ID3D12Resource) {
        {
            let mut deferred = self.deferred();
            if deferred.indirect_readable != scratch.as_raw() as usize {
                return;
            }
            deferred.indirect_readable = 0;
        }
        let barrier = transition(
            scratch,
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT,
            D3D12_RESOURCE_STATE_COMMON,
        );
        // SAFETY: an open list and a live buffer this recording left in
        // `INDIRECT_ARGUMENT`.
        unsafe { crate::barstat::rb(&self.list, &[barrier]) };
    }

    /// The state the list's indirect scratch buffer `scratch` is in at this
    /// point of the recording: indirect arguments if a clamp in this
    /// recording left it so ([`HostList::indirect_readable`]), otherwise
    /// common: the state a buffer is made in, and the one a recording
    /// leaves it in when it closes or replaces it ([`HostList::indirect_common`]).
    pub(crate) fn indirect_state(&self, scratch: &ID3D12Resource) -> D3D12_RESOURCE_STATES {
        if self.deferred().indirect_readable == scratch.as_raw() as usize {
            D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT
        } else {
            D3D12_RESOURCE_STATE_COMMON
        }
    }

    /// A clamp recorded in this list left `scratch` readable as indirect
    /// arguments. It stays so for every execution that reads it, until the
    /// next clamp moves it back to unordered access.
    pub(crate) fn indirect_readable(&self, scratch: &ID3D12Resource) {
        self.deferred().indirect_readable = scratch.as_raw() as usize;
    }

    /// Keeps `object` alive until the list is reset.
    pub(crate) fn keep(&self, object: &impl Interface) {
        if let Ok(object) = object.cast::<windows::core::IUnknown>() {
            self.deferred().kept.push(object);
        }
    }

    pub(crate) fn keep_native_heap(&self, heap: Arc<crate::pandora_native_heap::IdentityRead>) {
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let mut deferred = self.deferred();
        deferred.engine_ticket = deferred.engine_ticket.max(heap.copy_ticket());
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.native_lease_ticket", &mut mark);
        let key = (heap.key(), heap.reads_identity(), heap.directory_va());
        #[cfg(feature = "diagnostics")]
        if crate::pandora_native_heap::trace::enabled() && !deferred.native_heaps.contains_key(&key) {
            deferred.native_heap_uses.push(crate::pandora_native_heap::trace::RecordingUse::new(
                self.list.as_raw() as usize, key.0, key.1, key.2,
            ));
        }
        deferred.native_heaps.entry(key).or_insert(heap);
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.native_lease_keep", &mut mark);
    }

    pub(crate) fn native_tables(
        &self, binding: &crate::pandora_native_heap::publication::Binding,
    ) -> Option<crate::draw::Few<(u64, u32, u32), 4>> {
        let mut spans = crate::draw::Few::default();
        let mut captures = binding.captures().peekable();
        if captures.peek().is_none() {
            return Some(spans);
        }
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let mut deferred = self.deferred();
        let mut ticket = deferred.engine_ticket;
        // A table selected by more than one stage retains its producer's
        // range once. The capture keeps the range live through the flight.
        let result = captures.try_for_each(|capture| {
            spans.push(capture.span(&binding.identity)?);
            #[cfg(feature = "diagnostics")]
            crate::record_census::count("hash", "HostList.native_tables", 1);
            deferred.native_tables.entry(Arc::as_ptr(capture) as usize).or_insert_with(|| {
                #[cfg(feature = "diagnostics")]
                crate::record_census::count("arc clone", "HostList.native_tables", 1);
                ticket = ticket.max(capture.copy_ticket);
                capture.clone()
            });
            Some(())
        });
        deferred.engine_ticket = ticket;
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("bind.native_table_ticket", &mut mark);
        result.map(|()| spans)
    }

    pub(crate) fn native_root_lazy(
        &self,
        heap: &crate::pandora_native_heap::IdentityRead,
        view_key: crate::pandora_native_heap::RawRootKey,
        make: impl FnOnce() -> Option<crate::pandora_native_heap::SlotView>,
    ) -> Option<u32> {
        let key = (heap.view_key(), view_key);
        let mut deferred = self.deferred();
        if let Some(owner) = deferred.native_roots.get(&key) {
            return Some(owner.slot());
        }
        let owner = heap.heap().raw_root_lazy(view_key, make)?;
        let slot = owner.slot();
        deferred.native_roots.insert(key, owner);
        Some(slot)
    }

    pub(crate) fn native_root(
        &self, heap: &crate::pandora_native_heap::IdentityRead, view: crate::pandora_native_heap::SlotView,
    ) -> Option<u32> {
        let view_key = crate::pandora_native_heap::RawRootKey::of(&view)?;
        self.native_root_lazy(heap, view_key, || Some(view))
    }

    pub(crate) fn keep_texture(&self, copy: Arc<crate::resource::HostTexture>) {
        self.deferred().texture_owners.entry(Arc::as_ptr(&copy) as usize).or_insert(copy);
    }

    /// Keeps the suballocation, as well as the D3D12 block, through reset.
    pub(crate) fn keep_geometry(&self, geometry: std::sync::Arc<crate::pandora_engine_geo::Generation>) {
        let mut deferred = self.deferred();
        deferred.engine_ticket = deferred.engine_ticket.max(geometry.ticket);
        deferred.geometry.entry(std::sync::Arc::as_ptr(&geometry) as usize).or_insert(geometry);
    }

    pub(crate) fn keep_dynamic(&self, block: Arc<crate::pandora_engine_dynamic::Block>) {
        self.deferred().dynamic_blocks.entry(Arc::as_ptr(&block) as usize).or_insert(block);
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn check_geometry(&self, check: crate::pandora_engine_geo::Comparison) {
        self.deferred().geometry_checks.push(check);
    }

    /// Whether this is the first time since the reset that the list asks
    /// about `key` (a texture to bring up to date).
    pub(crate) fn first_use(&self, key: usize) -> bool {
        self.deferred().textures.insert(key)
    }

    /// Whether `key` was asked about ([`HostList::first_use`]) since the
    /// reset.
    pub(crate) fn used(&self, key: usize) -> bool {
        self.deferred().textures.contains(&key)
    }

    /// Record the velocity-pass camera in this list's command order.
    pub(crate) fn record_framegen_camera(
        &self,
        record: impl FnOnce(&mut crate::streamline::fsr::camera::Recording),
    ) {
        record(&mut self.deferred().framegen_camera);
    }

    /// The list recorded upscaling `id` (`crate::streamline`).
    pub(crate) fn mark_upscale(&self, id: u64) {
        if crate::streamline::fsr::ml_active() {
            self.record_framegen_camera(|camera| camera.mark_upscale());
        }
        self.upscale.store(id, Ordering::Relaxed);
    }

    /// The upscaling the list recorded, taken (0 for none).
    pub(crate) fn take_upscale(&self) -> u64 {
        self.upscale.swap(0, Ordering::Relaxed)
    }

    /// The list recorded copy `id` of the colour without the interface
    /// (`crate::streamline`, frame generation).
    pub(crate) fn mark_hudless(&self, id: u64) {
        self.hudless.store(id, Ordering::Relaxed);
    }

    /// The copy the list recorded (0 for none).
    pub(crate) fn hudless(&self) -> u64 {
        self.hudless.load(Ordering::Relaxed)
    }

    /// As [`HostList::hudless`], taken.
    pub(crate) fn take_hudless(&self) -> u64 {
        self.hudless.swap(0, Ordering::Relaxed)
    }

    /// Runs `work` in submission order. It may write host memory.
    pub(crate) fn defer_host(&self, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (0, 0)));
    }

    /// As [`HostList::defer_host`], for work that reads `len` bytes of title
    /// memory at `from`.
    pub(crate) fn defer_host_read(&self, from: usize, len: usize, work: impl Fn() + Send + 'static) {
        self.deferred().copies.push(Step::Host(Box::new(work), (from, from + len)));
    }

    /// Notes a streamed texture the list samples (`crate::pandora_pagetiles`), its
    /// view showing levels from `first` on: at submission, once the list's
    /// steps have run ([`HostList::sync_streamed`]), its tiles are looked
    /// at as the title's pages are then, the calls that change them made on
    /// the queue just before the list, and the list's prelude converts the
    /// pages that need it. Once per list and texture (the lowest level any
    /// of its views shows).
    pub(crate) fn defer_streamed(&self, copy: std::sync::Arc<crate::resource::HostTexture>, first: u32) {
        let mut deferred = self.deferred();
        match deferred.streamed.iter_mut().find(|s| std::sync::Arc::ptr_eq(&s.copy, &copy)) {
            Some(known) => known.first = known.first.min(first),
            None => deferred.streamed.push(StreamedUse { copy, first, staging: None }),
        }
    }

    /// The staging buffer of a streamed texture the list samples
    /// ([`HostList::defer_streamed`]): uploaded again when a tile of the
    /// texture is mapped anew for the levels the uploads fill.
    pub(crate) fn streamed_staging(&self, copy: &std::sync::Arc<crate::resource::HostTexture>, staging: std::sync::Arc<crate::texture::Staging>) {
        if let Some(known) = self.deferred().streamed.iter_mut().find(|s| std::sync::Arc::ptr_eq(&s.copy, copy)) {
            known.staging = Some(staging);
        }
    }

    /// At submission, once the list's steps have run and before its
    /// uploads are decided and its prelude recorded: the streamed textures
    /// it samples looked at ([`crate::pandora_pagetiles::Streamed::sync`]). Returns
    /// the tile calls the list needs, to be made on the queue just before
    /// it is executed (`crate::pandora_pagetiles::send_ordered`).
    fn sync_streamed(&self) -> Vec<crate::pandora_pagetiles::TilePlan> {
        let streamed = self.deferred().streamed.clone();
        if streamed.is_empty() {
            return Vec::new();
        }
        let started = std::time::Instant::now();
        let mut calls = Vec::new();
        for s in &streamed {
            let Some(texture) = &s.copy.streamed else {
                continue;
            };
            // The levels this list's uploads fill: those its staging buffer
            // holds (none without one).
            let staged_from = s.staging.as_deref().map_or(u32::MAX, crate::texture::staged_first);
            calls.extend(texture.sync(s.first, staged_from));
            // A tile mapped anew whose level the uploads fill may not hold its
            // page yet; the staging buffer does: uploaded again by this list.
            if texture.take_remapped()
                && let Some(staging) = &s.staging
            {
                crate::texture::mark_dirty(staging);
            }
        }
        crate::pandora_pagetiles::tile_work(started.elapsed());
        calls
    }

    /// At submission, once the list's steps have run and before its prelude
    /// is recorded: the page-pool buffers with noted tiles looked at
    /// (`crate::pandora_pagebuf::drain`). Returns the tile calls to be made on the
    /// queue just before the list; the prelude copies the pages found.
    fn drain_page_pool(
        &self, engine_packet: bool,
    ) -> (Vec<crate::pandora_pagetiles::TilePlan>, Option<crate::pandora_pagebuf::Published>) {
        if !crate::pandora_pagebuf::enabled() {
            return (Vec::new(), None);
        }
        let (calls, published) = crate::pandora_pagebuf::drain();
        #[cfg(feature = "diagnostics")]
        let published = {
            let (checks, gd) = {
                let mut deferred = self.deferred();
                (std::mem::take(&mut deferred.geometry_checks), std::mem::take(&mut deferred.gd_checks))
            };
            if checks.is_empty() && gd.is_empty() {
                published
            } else {
                // Geometry probes read the consuming packet's resources.
                // They follow its waits even when CPU-supplied pages have
                // already been sent on their own queue.
                let (cpu_publication, mut probe) = if engine_packet {
                    (published, crate::pandora_pagebuf::Published::new(false))
                } else {
                    (None, published.unwrap_or_else(|| crate::pandora_pagebuf::Published::new(false)))
                };
                probe.geometry = checks;
                probe.gd_checks = gd.into_iter().filter_map(crate::draw::pandora_gdprobe::Check::snapshot).collect();
                self.deferred().pool_publish = Some(probe);
                cpu_publication
            }
        };
        if engine_packet {
            return (calls, published);
        }
        if let Some(published) = published {
            let mut deferred = self.deferred();
            // (One per list: its steps run once a submission.)
            deferred.pool_publish = Some(published);
        }
        (calls, None)
    }

    #[cfg(feature = "diagnostics")]
    fn attach_page_pool_probes(&self) {
        if !crate::pandora_pagebuf::enabled() {
            return;
        }
        let (checks, gd) = {
            let mut deferred = self.deferred();
            (std::mem::take(&mut deferred.geometry_checks), std::mem::take(&mut deferred.gd_checks))
        };
        if checks.is_empty() && gd.is_empty() {
            return;
        }
        let mut probe = crate::pandora_pagebuf::Published::new(false);
        probe.geometry = checks;
        probe.gd_checks = gd.into_iter().filter_map(crate::draw::pandora_gdprobe::Check::snapshot).collect();
        self.deferred().pool_publish = Some(probe);
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn defer_gd_check(&self, check: crate::draw::pandora_gdprobe::Check) {
        self.deferred().gd_checks.push(check);
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn defer_rt_sample(&self, sample: crate::dxr::audit::Sample) {
        self.deferred().rt_samples.push(sample);
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn defer_rt_readiness(&self, sample: crate::dxr::native::engine::Readiness) {
        self.deferred().rt_readiness.push(sample);
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn defer_dispatch_readback(&self, capture: crate::draw::dispatch_capture::Readback) {
        self.deferred().dispatch_readbacks.push(capture);
    }

    pub(crate) fn engine_rt(&self) -> Arc<crate::dxr::native::engine::Recording> {
        let mut deferred = self.deferred();
        if let Some(recording) = &deferred.engine_rt {
            return Arc::clone(recording);
        }
        let recording = Arc::new(crate::dxr::native::engine::Recording::default());
        deferred.engine_rt = Some(Arc::clone(&recording));
        let ordered = Arc::clone(&recording);
        deferred.copies.push(Step::Host(Box::new(move || ordered.submitted()), (0, 0)));
        recording
    }

    pub(crate) fn take_rt_compacted_output(&self, address: u64) -> Option<crate::dxr::native::CompactedOutput> {
        self.deferred().engine_rt.as_ref()?.take_compacted_output(address)
    }

    pub(crate) fn keep_engine_rt(&self, recording: crate::dxr::native::Recorded) {
        self.deferred().engine_rt_builds.push(recording);
    }

    pub(crate) fn keep_engine_rt_conversion(&self, output: Arc<crate::dxr::native::ConvertedBuffer>) {
        self.deferred().engine_rt_conversions.push(output);
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn keep_engine_surface(&self, scenes: crate::dxr::native::engine::SurfaceScenes) {
        self.deferred().engine_rt_surfaces.push(scenes);
    }

    /// Brings a texture's staging buffer up to date when the list is
    /// submitted, keeping it alive until the list is reset.
    pub(crate) fn defer_texture(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().copies.push(Step::Texture(staging));
    }

    /// The list's copies of a title texture read what the card detiles
    /// from its staging buffer (`crate::gpudetile`): the list's prelude
    /// records the detiling at submission.
    pub(crate) fn detile_first(&self, staging: std::sync::Arc<crate::texture::Staging>) {
        self.deferred().detiles.push(staging);
    }

    /// [`HostList::defer_texture`] of a texture whose upload the list's
    /// prelude records if the check finds it due
    /// (`crate::texture::prelude_uploads`; [`HostList::prelude_uploads`]).
    pub(crate) fn defer_prelude_upload(&self, upload: crate::texture::PreludeUpload) {
        let mut deferred = self.deferred();
        let staging = upload.staging();
        if staging.native_source().is_none() {
            deferred.copies.push(Step::Texture(staging));
        }
        deferred.prelude_uploads.push(upload);
        self.has_prelude_uploads.store(true, Ordering::Relaxed);
    }

    /// At submission, after the list's steps: the textures whose upload its
    /// prelude records, each with whether it is the first upload into its
    /// host copy. Their staging buffers are refreshed first (those the
    /// submission's steps left pending). Ported from
    /// Belobug/VIctory-Belobug-AMD 5d6bd84.
    fn prelude_uploads(&self, batch: &mut Batch) -> Vec<(crate::texture::PreludeUpload, bool)> {
        if !self.has_prelude_uploads.load(Ordering::Relaxed) {
            return Vec::new();
        }
        let waiting = self.deferred().prelude_uploads.clone();
        if waiting.is_empty() {
            return Vec::new();
        }
        batch.refresh_textures();
        waiting
            .into_iter()
            .filter_map(|upload| upload.finish_refresh().map(|first| (upload, first)))
            .collect()
    }

    /// A copy source owned exclusively by this list until reset after its
    /// last execution. A different list can prepare its movie plane concurrently.
    pub(crate) fn plane_upload(
        &self,
        size: u64,
        read: (usize, usize),
        fill: impl Fn(usize) + Send + 'static,
    ) -> Option<ID3D12Resource> {
        let (chunk, size) = take_chunk(host()?, size, false)?;
        // Hold frame generation off for the presents that show this movie
        // plane; generated frames interpolate the still letterbox edges.
        // Ordinary one-byte UI textures can match Bink's exact `R8_UNORM`
        // luma shape too, so only an open Bink movie may turn this upload into
        // a movie sign; the dedicated upload buffer stays as it was.
        crate::streamline::note_plane_upload();
        let source = chunk.buffer.clone();
        let destination = chunk.data;
        let mut deferred = self.deferred();
        deferred.plane_uploads.push((chunk, size));
        deferred.copies.push(Step::Plane(read, Box::new(move || fill(destination))));
        Some(source)
    }

    /// Runs the list's submission-time steps; refreshes go into `batch`
    /// (the title's big buffers, a 174 MB one among them, are read by most
    /// lists of a submission, through many ranges). Copies and fills that
    /// `taken` names (by their place) are left out: they are done on the
    /// card ([`card_steps`]). `n`: the list's place in the submission.
    fn run_deferred(&self, batch: &mut Batch, air: &[(usize, usize)], n: usize, taken: impl Fn(usize) -> bool) {
        #[cfg(feature = "diagnostics")]
        use crate::copystat::{C, add};
        // The time and the bytes of the copies and fills, some 13,000 a
        // frame between 20,000 refreshes: summed here and added once.
        let (mut us, mut bytes) = (std::time::Duration::ZERO, 0u64);
        #[cfg(feature = "diagnostics")]
        let (mut copies, mut refreshes, mut refreshed) = (0u64, 0u64, 0u64);
        for (i, step) in self.deferred().copies.iter().enumerate() {
            if matches!(step, Step::Copy(..) | Step::Fill(..)) && taken(i) {
                continue;
            }
            let (started, copied) = match step {
                &Step::Copy(dst, src, len) => {
                    let started = std::time::Instant::now();
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    batch.fill();
                    batch.title_written();
                    // Into a heap's records: the rounds asked for earlier
                    // did not see it (`crate::heap_marks`).
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(dst, len) {
                        crate::heap_marks::prep_wrote();
                    }
                    if copy_mapped_all(dst as *mut u8, src as *const u8, len, true) {
                        crate::pandora_engine_geo::copied(dst, len);
                    }
                    // With the submission's one asking: the journal learns it.
                    crate::watch::wrote(dst, len);
                    (started, len)
                }
                &Step::Fill(dst, src, len, _) => {
                    #[cfg(feature = "diagnostics")]
                    {
                        copies += 1;
                    }
                    if let Some(f) = batch.forwards.iter().find(|f| f.fill == (n, i))
                        && let Some((_, from)) = batch.kept.iter().find(|k| k.0 == f.copy)
                    {
                        let started = std::time::Instant::now();
                        // SAFETY: the fill's upload memory, `len` bytes; its
                        // bytes lie inside the copy's.
                        unsafe { std::ptr::copy_nonoverlapping(from[f.at..f.at + len].as_ptr(), dst as *mut u8, len) };
                        place::STATS[4].fetch_add(1, Ordering::Relaxed);
                        #[cfg(feature = "diagnostics")]
                        crate::copystat::copied_by_source(src, len, false);
                        (started, len)
                    } else if wide_fills() {
                        batch.fills.push((dst, src, len));
                        bytes += len as u64;
                        continue;
                    } else {
                        let started = std::time::Instant::now();
                        upload_copy(dst as *mut u8, src as *const u8, len);
                        (started, len)
                    }
                }
                Step::Placed(p) => {
                    let started = std::time::Instant::now();
                    if crate::heap_marks::on() && crate::descriptor::in_shader_heap(p.dst, p.len) {
                        crate::heap_marks::prep_wrote();
                    }
                    let free = !touches(air, p.src, p.src + p.len) && !touches(air, p.dst, p.dst + p.len);
                    batch.fill();
                    if free {
                        batch.title_written();
                    }
                    let kept = batch.forwards.iter().any(|f| f.copy == (n, i));
                    match p.prepare(free, kept) {
                        Some((bytes, true)) => {
                            if kept {
                                batch.kept.push(((n, i), bytes.clone()));
                            }
                            batch.placed.push((p.shadow.clone(), p.dst, bytes));
                        }
                        Some((bytes, false)) if kept => batch.kept.push(((n, i), bytes)),
                        _ => {}
                    }
                    (started, p.len)
                }
                Step::Host(work, _) => {
                    batch.fill();
                    #[cfg(feature = "diagnostics")]
                    let started = std::time::Instant::now();
                    let _step = crate::timeline::span("a step of ours");
                    work();
                    #[cfg(feature = "diagnostics")]
                    {
                        add(C::Runs, 1);
                        add(C::RunUs, started.elapsed().as_micros() as u64);
                    }
                    continue;
                }
                Step::Texture(staging) => {
                    if !staging.detached() && batch.texture_due(staging) {
                        batch.due.push(staging.clone());
                        if !wide_textures() {
                            batch.refresh_textures();
                        }
                    }
                    continue;
                }
                Step::Plane((_, len), fill) => {
                    let started = std::time::Instant::now();
                    fill();
                    PREPARING[2].fetch_add(started.elapsed().as_micros() as u64, Ordering::Relaxed);
                    PREPARING[3].fetch_add(*len as u64, Ordering::Relaxed);
                    continue;
                }
            };
            us += started.elapsed();
            bytes += copied as u64;
        }
        PREPARING[0].fetch_add(us.as_micros() as u64, Ordering::Relaxed);
        PREPARING[1].fetch_add(bytes, Ordering::Relaxed);
        crate::cores::log::note(crate::cores::log::COPIES, us.as_micros() as u64);
        SPLIT[7].fetch_add(us.as_nanos() as u64, Ordering::Relaxed);
        #[cfg(feature = "diagnostics")]
        {
            add(C::Copies, copies);
            add(C::CopyBytes, bytes);
            add(C::Refreshes, refreshes);
            add(C::RefreshBytes, refreshed);
        }
    }
}

/// The numbers of [`HostList::epoch`].
fn next_epoch() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, Ordering::Relaxed)
}

/// A table by a copy's address.
pub(crate) type ByCopy<T> = std::collections::HashMap<usize, T, std::hash::BuildHasherDefault<AddressHash>>;

/// A hash for addresses of ours: the bits that tell them apart, spread. The
/// tables it serves are asked 40,000 times a frame, and hold no one's keys
/// but our own.
#[derive(Default)]
pub(crate) struct AddressHash(u64);

impl std::hash::Hasher for AddressHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.write_usize(usize::from(b));
        }
    }
    fn write_usize(&mut self, n: usize) {
        let h = (self.0.rotate_left(5) ^ n as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = h ^ (h >> 32);
    }
    fn write_u64(&mut self, n: u64) {
        self.write_usize(n as usize);
    }
    fn write_u32(&mut self, n: u32) {
        self.write_usize(n as usize);
    }
    fn write_u8(&mut self, n: u8) {
        self.write_usize(usize::from(n));
    }
}

/// Since the last frame-rate line, of the flushes among the steps with more
/// than a few refreshes ([`flush_sift`]): nanoseconds sifting out those
/// known to copy nothing, asking the write watch ahead, and the threads'
/// copies; and the ranges asked ahead.
static AMONG: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, nanoseconds of the submitting thread's
/// preparing: the write-watch asking for a submission; the title's bytes put
/// in under flights' writes; the lists' steps, the refreshes among them; the
/// snapshots; what goes to copies in the card's memory; the lists sent; and
/// of the steps: the refreshes, and the copies and fills (those with the
/// refreshes a copy of title memory flushes). Of the asking, which ranges it
/// is of. Of the refreshes, those before ranges are given to shaders, one
/// copy at a time: nanoseconds, and how many. Ahead of all that: the wait for
/// the submission lock, the steps done on the card planned ([`card_steps`]),
/// the flights waited for, the heaps' records and what is swept; and, at the
/// end, the wait for the heaps' records. In every build: some forty clock
/// reads a submission, for the frame line's split of the submitting thread
/// ([`submit_split_line`]).
static SPLIT: [std::sync::atomic::AtomicU64; 16] = [const { std::sync::atomic::AtomicU64::new(0) }; 16];

/// Since the last frame-rate line: flushes of refreshes, their refreshes,
/// those known to copy nothing, and those done on several threads.
static FLUSHES: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, of the refreshes in front of submissions
/// ([`refresh_front`]): nanoseconds sifting out those known to copy nothing
/// (with few, or [`front_sift`]), asking the write watch ahead, and the
/// threads' copies; and the ranges asked ahead.
static FRONT: [std::sync::atomic::AtomicU64; 4] = [const { std::sync::atomic::AtomicU64::new(0) }; 4];

/// Since the last frame-rate line, nanoseconds of the submitting thread
/// around its submissions ([`Host::execute_engine_packet`]): after one is sent, its
/// flight noted in the line, what settled meanwhile and the landed lists
/// reset and given back.
static AFTER_SEND: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Whether a submission sent ahead begins the round of the heaps' records
/// (`crate::descriptor::begin_sync_heaps`) as soon as it holds the
/// submission lock, before the steps done on the card are planned and
/// flights are looked at (`VICTORY_HEAP_SYNC_FIRST=1`; off by default: after
/// them, as before).
///
/// The submitting thread waited for those rounds at the end of its
/// preparing, 2.7-5.8 ms a frame in the release run 233354 ("ms waited for"
/// on the heaps' records line, 5% of its samples in profile-y-prof60), while
/// the planning ahead of the round's start took 2-4 ms a frame. What
/// changes: the round reads the heaps' pages earlier, by that planning's
/// time. A record the title writes for this submission after submitting it
/// (which the console's card could miss as well) is left to the next round;
/// a submission that waited for flights to land begins another round after
/// the wait, as the round began there saw what they landed.
fn heap_sync_first() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| crate::switch::on("VICTORY_HEAP_SYNC_FIRST"))
}

/// Since the last frame line, with [`heap_sync_first`]: submissions whose
/// round of the heaps' records was begun first, and those that began
/// another after a wait for flights.
static HEAP_SYNC_FIRST: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

/// Since the last frame line, with `VICTORY_ASK_FIRST` (`crate::watch::first`):
/// submissions whose asking was begun beside their first steps; those that
/// made it again after flights were waited for or settled; and those that
/// asked for more where it was made before.
static ASKED_FIRST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];

pub(crate) fn submission_timing() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_SUBMISSION_TIMING").is_some_and(|v| v == "1"))
}

/// Wall times in microseconds for the existing submission phases. Keep
/// only phases of at least 1 ms and report submissions of at least 10 ms.
struct SubmissionTiming {
    start: Instant,
    phase_start: Instant,
    phase: &'static str,
    lists: usize,
    phases: Vec<(&'static str, u64)>,
}

impl SubmissionTiming {
    fn new(start: Instant, lists: usize) -> Self {
        Self { start, phase_start: start, phase: "submit: the submission lock", lists, phases: Vec::new() }
    }

    fn next(&mut self, phase: &'static str) {
        let now = Instant::now();
        let us = now.duration_since(self.phase_start).as_micros() as u64;
        if us >= 1_000 {
            self.phases.push((self.phase, us));
        }
        self.phase = phase;
        self.phase_start = now;
    }
}

impl Drop for SubmissionTiming {
    fn drop(&mut self) {
        let total_us = self.start.elapsed().as_micros() as u64;
        if total_us >= 10_000 {
            self.next("");
            tracing::info!(lists = self.lists, total_us, phases_us = ?self.phases, "slow host submission");
        }
    }
}

/// Timing of the submit worker's current packet.
struct Split(std::cell::Cell<std::time::Instant>);

impl Split {
    fn begin() -> Split {
        Split(std::cell::Cell::new(std::time::Instant::now()))
    }

    /// Nanoseconds since the last part.
    fn so_far(&self) -> u64 {
        self.0.get().elapsed().as_nanos() as u64
    }

    /// What came since the last part was part `i`.
    fn part(&self, i: usize) {
        let now = std::time::Instant::now();
        SPLIT[i].fetch_add((now - self.0.replace(now)).as_nanos() as u64, Ordering::Relaxed);
    }
}

/// The split of the submitting thread's work, per frame, for the frame-rate
/// line, in every build: what its submissions spent where (the parts add up
/// to the first number; refreshes and copies are inside the lists' steps),
/// and its time after each sending.
fn submit_split_line(frames: f64) {
    let ms: [f64; 16] = std::array::from_fn(|i| SPLIT[i].swap(0, Ordering::Relaxed) as f64 / 1e6 / frames);
    let f: [f64; 4] = std::array::from_fn(|i| FLUSHES[i].swap(0, Ordering::Relaxed) as f64 / frames);
    let after = AFTER_SEND.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
    let all: f64 = [0, 1, 2, 3, 4, 5, 11, 12, 13, 14, 15].iter().map(|&i| ms[i]).sum();
    if all + after <= 0.0 {
        return;
    }
    tracing::info!(
        "preparing per frame, the submitting thread: {all:.1} ms in its submissions: {:.1} asking the write watch ({:.1} of them \
         finding what to ask), {:.1} putting the title's bytes under flights' writes, {:.1} in the lists' steps (refreshes {:.1} \
         in {:.0} flushes of {:.0}, {:.0} of them known to copy nothing, {:.0} on several threads, {:.1} one at a time in {:.0} \
         before shader writes; copies and fills {:.1}, the refreshes before copies among them), {:.1} snapshots, {:.1} for copies \
         in the card's memory, {:.1} sending the lists (VICTORY_LIGHT_REFRESH is {}); ahead of these {:.1} entering the \
         lane (lock and setup), {:.1} planning steps done on the card, {:.1} waiting for flights, {:.1} the heaps' records and what is \
         swept; at the end {:.1} waiting for the heaps' records; after prep/send {after:.1} (flight noted, any limits waited for, landed lists \
         reset and given back)",
        ms[0],
        ms[8],
        ms[1],
        ms[2],
        ms[6],
        f[0],
        f[1],
        f[2],
        f[3],
        ms[9],
        ms[10] * 1e6,
        ms[7],
        ms[3],
        ms[4],
        ms[5],
        if crate::watch::light() { "on" } else { "off" },
        ms[11],
        ms[12],
        ms[13],
        ms[14],
        ms[15],
    );
    let [begun, made_again, more] = [0, 1, 2].map(|i| ASKED_FIRST[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if begun > 0.0 {
        tracing::info!(
            "the submissions' asking begun beside their first steps, per frame (VICTORY_ASK_FIRST=1): {begun:.1}, {made_again:.1} \
             made again after flights were waited for, {more:.1} asked for more where it was made before"
        );
    }
    let [first, again] = [0, 1].map(|i| HEAP_SYNC_FIRST[i].swap(0, Ordering::Relaxed) as f64 / frames);
    if first + again > 0.0 {
        tracing::info!(
            "the heaps' records begun as a submission took the lock, per frame (VICTORY_HEAP_SYNC_FIRST=1): {first:.1}, and \
             {again:.1} begun again after a wait for flights"
        );
    }
}

/// More of the preparing, per frame, for the frame-rate line (diagnostics).
#[cfg(feature = "diagnostics")]
fn split_line(frames: f64) {
    let e: Vec<f64> = crate::watch::early_asks().iter().map(|&n| n as f64 / frames).collect();
    let a: Vec<f64> = crate::watch::asks().iter().map(|&n| n as f64 / frames).collect();
    let h: Vec<f64> = crate::draw::HEAP_SPLIT.iter().map(|n| n.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames).collect();
    let s: Vec<f64> = crate::shadow::send_stats().iter().map(|&n| n as f64 / frames).collect();
    if e[0] > 0.0 {
        tracing::info!(
            "asked early by a thread of its own per frame: {:.0} pieces of 2 MiB, {:.1} ms (VICTORY_ASK_EARLY)",
            e[0],
            e[1] / 1e3
        );
    }
    tracing::info!(
        "asking about title memory per frame, all threads: {:.0} kernel askings over {:.0} MB ({:.1} ms, {:.0} pages of 4 KiB found \
         written, {:.0} askings refused); {:.0} questions about holes; view ranges: {:.0} answered by their \
         bits, {:.0} by the guards whole, {:.0} block by block; {:.0} blocks made read-only, {:.0} opened by ourselves; {:.1} ms \
         waiting for the guards, {:.1} ms changing protections; pages taken for the card: {:.1} MB compared, {:.1} MB of them \
         as they were, {:.1} MB to go up in {:.0} runs (VICTORY_SEND_CHANGED)",
        a[0],
        a[1] / 1024.0,
        a[11] / 1e6,
        a[12],
        a[10],
        a[9],
        a[2],
        a[3],
        a[4],
        a[5],
        a[6],
        a[7] / 1e6,
        a[8] / 1e6,
        s[0] / 1048576.0,
        s[1] / 1048576.0,
        s[2] / 1048576.0,
        s[3],
    );
    tracing::info!(
        "the pass over the heap's views per frame: {:.1} ms looking at slots, {:.1} their copies' spans and refreshes, {:.1} textures; the \
         first two beside the recording (VICTORY_HEAP_PASS_ASIDE), {:.1} ms waited for at the lists' close (or submission)",
        h[0],
        h[1],
        h[2],
        aside::WAITED.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames,
    );
}

/// Whether the heap pass beside a list's recording is waited for at its
/// submission instead of its close (`VICTORY_COMING_AT_SUBMIT=1`; off by
/// default).
fn coming_at_submit() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_COMING_AT_SUBMIT").is_some_and(|v| v == "1"))
}

/// Whether a submission's refreshes of host copies run on several threads,
/// a copy to a thread (`VICTORY_WIDE_REFRESH=0` disables it; `=1` forces it).
///
/// A submission brings some sixty copies up to date, one after the other
/// on the submitting thread: for each, the pages the title wrote are asked
/// for and read through the kernel into the copy. That is the frame line's
/// "copies", 45-50 ms a frame, and the copies have nothing to do with one
/// another: each refresh writes its own copy and its own notes, and reads
/// title memory. With the switch the copies of a flush (four or more) are
/// spread over the threads kept for the snapshots (`crate::shadow::wide`).
/// The write-watch journal and the guards are behind their own locks, as
/// they are for the title's threads.
fn wide_refresh() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        wide_refresh_enabled(
            std::env::var("VICTORY_WIDE_REFRESH").ok().as_deref(),
            std::thread::available_parallelism().ok().map(|n| n.get()),
        )
    })
}

fn wide_refresh_enabled(setting: Option<&str>, logical_cpus: Option<usize>) -> bool {
    match setting {
        Some("1") => true,
        Some("0") => false,
        _ => logical_cpus.is_some_and(|n| n >= 4),
    }
}

#[cfg(test)]
mod wide_refresh_tests {
    use super::wide_refresh_enabled;

    #[test]
    fn parallel_refresh_is_default_on_multicore_and_can_be_overridden() {
        assert!(wide_refresh_enabled(None, Some(4)));
        assert!(wide_refresh_enabled(None, Some(16)));
        assert!(!wide_refresh_enabled(None, Some(2)));
        assert!(!wide_refresh_enabled(None, None));
        assert!(wide_refresh_enabled(Some("1"), Some(1)));
        assert!(!wide_refresh_enabled(Some("0"), Some(16)));
        assert!(wide_refresh_enabled(Some("auto"), Some(4)));
    }
}

/// Staging and texture refreshes for one submission. Most
/// lists of a world submission sample the same textures, and a texture in
/// physical-page memory is hashed whole each time it is checked. Checked
/// once, it is checked again only after a step that writes title memory.
#[derive(Default)]
struct Batch {
    /// Staging buffers (by address) refreshed since the last title write,
    /// or due to be.
    textures: std::collections::HashSet<usize, std::hash::BuildHasherDefault<AddressHash>>,
    /// Those due ([`Batch::refresh_textures`]).
    due: Vec<std::sync::Arc<crate::texture::Staging>>,
    /// What copies at their place in the submission's lists put into title
    /// memory ([`place`]): the host copy, the title address, the bytes.
    placed: Vec<(std::sync::Arc<crate::shadow::Shadow>, usize, Vec<u8>)>,
    /// Fills not done yet (destination, source, bytes): [`wide_fills`].
    fills: Vec<(usize, usize, usize)>,
    /// Fills that take a copy's bytes ([`place::forwards`]), and the bytes
    /// of those copies, by their place.
    forwards: Vec<place::Forward>,
    kept: Vec<((usize, usize), Vec<u8>)>,
}

thread_local! {
    /// The last submission's [`Batch`] on this thread, emptied, with the
    /// room its tables and lists grew to: some 28 submissions a frame
    /// each made them anew, grown from nothing (hash tables rehashed as
    /// they grew, about 2% of the submitting thread in profile-y-prof60).
    static SPARE_BATCH: std::cell::Cell<Option<Batch>> = const { std::cell::Cell::new(None) };
}

/// Whether the copies that a submission's shaders write are brought up to
/// date together, on several threads, ahead of its steps
/// (`VICTORY_REFRESH_AHEAD=0`: each before the step that gives it to them).
///
/// 580 copies a frame, one after the other on the submitting thread, 3.4 to
/// 6.5 ms (session play-1125-0203).
fn ahead_of_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_REFRESH_AHEAD").is_none_or(|v| v != "0") && wide_refresh() && crate::watch::light())
}

/// Whether everything a submission refreshes is brought up to date in one go,
/// on several threads, ahead of its steps (`VICTORY_REFRESH_FRONT=1`, and with
/// `VICTORY_JOIN_PARTS`, which needs it; else in groups where the steps ask
/// for it). Measured on its own at nothing (run submit-1: refreshes 17.1 ms a
/// frame without, 18.3 with).
///
/// A submission's refreshes were done in up to five groups one after the other
/// (the copies its shaders write, those between its steps, what is left),
/// each ending with the threads waiting for the last copy; and the submitting
/// thread went over all the steps once for each question it has (what to ask
/// about, what flights may write too, what shaders write). A refresh may come
/// earlier than its step: the title's bytes are the same until a step writes
/// title memory, and behind such a step everything is asked for again, as it
/// was.
fn refresh_front() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    ahead_of_writes() && *ON.get_or_init(|| crate::switch::on("VICTORY_REFRESH_FRONT"))
}

/// Start the largest texture first in this CPU worker batch, leaving every
/// other job in its original order. The byte count is an estimate: even a
/// large texture may already be current. No GPU command list is reordered.
fn largest_first<T>(jobs: &mut [T], bytes: impl Fn(&T) -> usize) {
    let Some((first, rest)) = jobs.split_first() else { return };
    let (mut best, mut size) = (0, bytes(first));
    for (i, job) in rest.iter().enumerate() {
        let n = bytes(job);
        if n > size {
            best = i + 1;
            size = n;
        }
    }
    jobs[..=best].rotate_right(1);
}

#[test]
fn promote_one_refresh_preserves_ties_and_all_other_jobs() {
    for n in 0..65 {
        let mut jobs: Vec<_> = (0..n).map(|i| (i, (i * 13) % 7)).collect();
        let mut expected = jobs.clone();
        if let Some(max) = expected.iter().map(|x| x.1).max() {
            let at = expected.iter().position(|x| x.1 == max).unwrap();
            let first = expected.remove(at);
            expected.insert(0, first);
        }
        largest_first(&mut jobs, |x| x.1);
        assert_eq!(jobs, expected);
    }
}

/// Per copy what is refreshed in front of a submission's steps, as
/// [`written_spans`]'s but of all copies, up to the copy's first write by
/// shaders. Refreshes after the write stay where the list recorded them.
#[cfg(test)]
fn front_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    let mut at: ByCopy<usize> = ByCopy::default();
    let mut spans: Vec<(usize, usize, usize)> = Vec::new();
    let mut given: Vec<bool> = Vec::new();
    front_spans_into(steps, &mut at, &mut spans, &mut given);
    spans
}

fn front_spans_into(
    steps: impl Iterator<Item = Touch>,
    at: &mut ByCopy<usize>,
    spans: &mut Vec<(usize, usize, usize)>,
    given: &mut Vec<bool>,
) {
    at.clear();
    spans.clear();
    given.clear();
    let mut last = usize::MAX;
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                // (Most come several times on end.)
                let i = if spans.get(last).is_some_and(|s| s.0 == copy) {
                    last
                } else {
                    *at.entry(copy).or_insert_with(|| {
                        spans.push((copy, usize::MAX, 0));
                        given.push(false);
                        spans.len() - 1
                    })
                };
                last = i;
                if !given[i] {
                    let span = &mut spans[i];
                    (span.1, span.2) = (span.1.min(from), span.2.max(to));
                }
            }
            Touch::Write(copy) => {
                let i = *at.entry(copy).or_insert_with(|| {
                    spans.push((copy, usize::MAX, 0));
                    given.push(false);
                    spans.len() - 1
                });
                given[i] = true;
            }
            Touch::Title | Touch::Nothing => {}
        }
    }
    spans.retain(|s| s.1 < s.2);
}

/// What a step is to the copies' refreshes, for [`written_spans`].
enum Touch {
    /// A refresh of a copy (by address), from, to.
    Refresh(usize, usize, usize),
    /// The copy is given to shaders.
    Write(usize),
    /// Title memory is written. The callers stop their walk there instead
    /// (`refresh_ahead`); the tests of [`written_spans`] use it.
    #[cfg_attr(not(test), allow(dead_code))]
    Title,
    Nothing,
}

/// Of `steps`, up to the first that writes title memory: the copies given to
/// shaders, each with the range its refreshes before that cover.
fn written_spans(steps: impl Iterator<Item = Touch>) -> Vec<(usize, usize, usize)> {
    // (From, to, given to shaders.)
    let mut spans: ByCopy<(usize, usize, bool)> = ByCopy::default();
    for step in steps {
        match step {
            Touch::Refresh(copy, from, to) => {
                let span = spans.entry(copy).or_insert((from, to, false));
                if !span.2 {
                    (span.0, span.1) = (span.0.min(from), span.1.max(to));
                }
            }
            // (Not refreshed before: nothing of it is due.)
            Touch::Write(copy) => {
                if let Some(span) = spans.get_mut(&copy) {
                    span.2 = true;
                }
            }
            Touch::Title => break,
            Touch::Nothing => {}
        }
    }
    spans.into_iter().filter(|(_, s)| s.2).map(|(copy, (from, to, _))| (copy, from, to)).collect()
}

#[cfg(test)]
mod written_spans_tests {
    use super::{Touch, front_spans, written_spans};

    #[test]
    fn refreshes_after_a_shader_write_stay_in_place() {
        use Touch::{Nothing, Refresh, Title, Write};
        let found = front_spans(
            [
                Refresh(1, 10, 20),
                Refresh(1, 12, 25),
                Refresh(2, 0, 5),
                Nothing,
                Write(1),
                // (Around what the part's own shaders write.)
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Title,
                Refresh(4, 7, 9),
                Refresh(1, 30, 40),
                Write(4),
                Refresh(4, 0, 9),
            ]
            .into_iter(),
        );
        assert_eq!(found, [(1, 10, 25), (2, 0, 5), (4, 7, 9)]);
    }

    #[test]
    fn what_is_written_is_refreshed_ahead_up_to_its_write_and_to_title_writes() {
        use Touch::{Nothing, Refresh, Title, Write};
        let mut found = written_spans(
            [
                Refresh(1, 10, 20),
                Refresh(2, 0, 5),
                Nothing,
                Refresh(1, 30, 40),
                Write(1),
                Refresh(1, 0, 100),
                Write(3),
                Refresh(3, 1, 2),
                Refresh(4, 7, 9),
                Write(4),
                Title,
                Write(2),
            ]
            .into_iter(),
        );
        found.sort_unstable();
        assert_eq!(found, [(1, 10, 40), (4, 7, 9)]);
    }
}

/// Whether the fills of a submission's upload memory are done together on
/// several threads (`VICTORY_WIDE_FILLS=0`: one after the other, where the
/// lists name them).
///
/// They are 7,000 to 12,000 a frame, some 500 bytes each, 5 ms of the
/// submitting thread. Each reads title memory and writes memory of its own
/// that the card alone reads, when the lists run; they are done before the
/// next step that writes title memory or runs code of ours, and before the
/// submission goes on from its steps.
fn wide_fills() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_FILLS").is_none_or(|v| v != "0") && wide_refresh())
}

/// Whether a submission's textures are brought up to date on several
/// threads (`VICTORY_WIDE_TEXTURES=0`: one after the other, where the lists
/// name them, as before).
///
/// They are read, hashed and, if they changed, detiled into their staging
/// buffers: 5 ms a frame of the submitting thread, for some 16 MB. Each has
/// its own buffer, notes and lock, and is refreshed by the title's own
/// threads as it is. They are done before the next step that writes title
/// memory, as the copies' refreshes are, and before the lists go to the
/// card. What is new: the note of a list that its upload takes what the
/// buffer then holds (`texture.rs`, `dirty`) may come ahead of the refresh
/// an earlier list of the submission asked for, not behind it. The texture
/// is then uploaded by a later list too, once more than needed.
fn wide_textures() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WIDE_TEXTURES").is_none_or(|v| v != "0") && wide_refresh())
}

impl Batch {
    /// This thread's last one, emptied ([`SPARE_BATCH`]), or a new one.
    fn reused() -> Batch {
        SPARE_BATCH.take().unwrap_or_default()
    }

    /// Emptied (the room kept) for the thread's next submission.
    fn give_back(mut self) {
        self.textures.clear();
        self.due.clear();
        self.placed.clear();
        self.forwards.clear();
        self.kept.clear();
        self.fills.clear();
        SPARE_BATCH.set(Some(self));
    }

    /// Whether `staging` is still to be refreshed in this submission (and
    /// notes it refreshed).
    fn texture_due<T>(&mut self, staging: &std::sync::Arc<T>) -> bool {
        self.textures.insert(std::sync::Arc::as_ptr(staging) as *const () as usize)
    }

    /// Before a step that writes title memory: pending refreshes are done
    /// first, and textures are checked again after it.
    fn title_written(&mut self) {
        self.refresh_textures();
        self.textures.clear();
    }

    /// Prepare texture staging before recording the packet's other steps.
    fn refresh_front(&mut self, runs: &[&HostList]) {
        if wide_textures() {
            for list in runs {
                for step in &list.deferred().copies {
                    if let Step::Texture(staging) = step
                        && !staging.detached()
                        && self.texture_due(staging)
                    {
                        self.due.push(staging.clone());
                    }
                }
            }
            if crate::asked_for!("VICTORY_LARGE_TEXTURE_FIRST") {
                largest_first(&mut self.due, |staging| staging.memory().1);
            }
            self.refresh_textures();
        }
    }

    /// The fills noted are done.
    fn fill(&mut self) {
        // Below this many the threads cost more than they save.
        const FEW: usize = 96;
        const PART: usize = 64;
        if self.fills.is_empty() {
            return;
        }
        let started = std::time::Instant::now();
        if self.fills.len() < FEW {
            for (dst, src, len) in self.fills.drain(..) {
                upload_copy(dst as *mut u8, src as *const u8, len);
            }
        } else {
            crate::shadow::wide_each_scoped(self.fills.len(), PART, &|lo, hi| {
                for &(dst, src, len) in &self.fills[lo..hi] {
                    upload_copy(dst as *mut u8, src as *const u8, len);
                }
            });
            self.fills.clear();
        }
        let took = started.elapsed();
        PREPARING[0].fetch_add(took.as_micros() as u64, Ordering::Relaxed);
        SPLIT[7].fetch_add(took.as_nanos() as u64, Ordering::Relaxed);
    }

    /// The textures due are brought up to date.
    fn refresh_textures(&mut self) {
        if self.due.len() < 2 || !wide_textures() {
            self.due.drain(..).for_each(|staging| staging.refresh());
            return;
        }
        let _textures = crate::timeline::span("textures brought up to date");
        // The time counted is the time it took, not the threads' sum.
        let started = std::time::Instant::now();
        let before = PREPARING[2].load(Ordering::Relaxed);
        crate::shadow::wide_each_scoped(self.due.len(), 1, &|lo, hi| {
            for staging in &self.due[lo..hi] {
                staging.refresh();
            }
        });
        self.due.clear();
        let summed = PREPARING[2].load(Ordering::Relaxed).saturating_sub(before);
        let elapsed = started.elapsed();
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_work(crate::copystat::SubmissionWork::ParallelRefresh, elapsed);
        PREPARING[2].fetch_sub(summed.saturating_sub(elapsed.as_micros() as u64), Ordering::Relaxed);
    }

}

/// Copies title memory at submission. The ranges were checked against their
/// resources when recorded, but the title may since have unmapped pages of
/// them (tiled memory, page mappings), which read as zeros here; a title
/// destination (`title_dst`) that is not all mapped is left alone.
///
/// The source is read through the kernel (`ReadProcessMemory`), which
/// reports an unmapped page instead of faulting. Asking `VirtualQuery` first
/// cost about 2 ms per copy in the title's big pools (it walks the page
/// tables to the region's end), which made copies run at 100-200 MB/s.
#[track_caller]
pub(crate) fn upload_copy(dst: *mut u8, src: *const u8, len: usize) {
    #[cfg(feature = "diagnostics")]
    if crate::copystat::mode() != 2 {
        crate::copystat::copied_by_source(src as usize, len, false);
    }
    copy_mapped(dst, src, len, false);
}

#[track_caller]
pub(crate) fn copy_mapped(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) {
    let _ = copy_mapped_all(dst, src, len, title_dst);
}

#[track_caller]
fn copy_mapped_all(dst: *mut u8, src: *const u8, len: usize, title_dst: bool) -> bool {
    let _h2_read = crate::pandora_unified::cpu_read(src as u64, len as u64);
    #[cfg(feature = "diagnostics")]
    match crate::copystat::mode() {
        1 => {
            // SAFETY: timing only: the caller vouches for the source.
            unsafe { std::ptr::copy(src, dst, len) };
            return true;
        }
        2 => return false,
        _ => {}
    }
    if len == 0 {
        return true;
    }
    // A title destination that is not all mapped is left alone. Asking
    // Windows first (`VirtualQuery`) walks the page tables to the end of
    // the destination's region: in the title's big blocks that is
    // milliseconds a copy, and it was a seventh of the submitting thread's
    // time in gameplay (run 60: 71 of 500 looks). The kernel's copy below
    // says the same when it fails, so the question is only asked then.
    // `VICTORY_COPY_ASK=1` asks first, as before.
    static ASK: OnceLock<bool> = OnceLock::new();
    let ask_first = title_dst
        && *ASK.get_or_init(|| std::env::var_os("VICTORY_COPY_ASK").is_some_and(|v| v == "1"));
    if ask_first && !crate::texture::committed(dst, len) {
        return false;
    }
    if title_dst {
        // The kernel writes the destination: it must not be guarded, and it
        // must be a mapping of the host's.
        crate::watch::materialize(dst as usize, len);
        crate::watch::writing(dst as usize, len);
    }
    #[cfg(feature = "diagnostics")]
    let moved = std::time::Instant::now();
    let since = crate::watch::changes();
    // (A title destination that is away only while the runtime changes a
    // mapping beside it is written when that is done.)
    let whole = read(src, dst, len) || title_dst && crate::watch::again_after_change(since, || read(src, dst, len));
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::MoveUs, moved.elapsed().as_micros() as u64);
    if whole {
        return true;
    }
    // The copy failed: a source page is not there, or the destination is
    // not all mapped. Then the destination stays as it is (the kernel may
    // have written its first pages).
    if title_dst && !ask_first && !crate::texture::committed(dst, len) {
        crate::watch::lost("a copy of the title's", dst as usize, len);
        return false;
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::Fallbacks, 1);
    #[cfg(feature = "diagnostics")]
    let sparse = std::time::Instant::now();
    if !title_dst && len >= 64 << 10 {
        read_sparse(src, dst, len);
    } else {
        read_pieces(src, dst, len);
    }
    #[cfg(feature = "diagnostics")]
    crate::copystat::add(crate::copystat::C::SparseUs, sparse.elapsed().as_micros() as u64);
    false
}

/// After a failed bulk read into host memory, skip contiguous holes. Never
/// cache the query across copies: the title may remap the same address.
fn read_sparse(src: *const u8, dst: *mut u8, len: usize) {
    use windows_sys::Win32::System::Memory::{
        MEM_COMMIT, MEMORY_BASIC_INFORMATION, PAGE_NOACCESS, VirtualQuery,
    };
    let mut offset = 0;
    while offset < len {
        let at = src.wrapping_add(offset);
        let to = dst.wrapping_add(offset);
        let remaining = len - offset;
        // A view in the runtime's books alone (`VICTORY_SOFT_VIEWS`) is a
        // placeholder to the host, which would have it read as zeros: its
        // bytes come from the pages, and the host is asked only about what
        // lies before the next such view.
        let mut plain = remaining;
        if let Some(soft) = crate::watch::soft() {
            let (from_pages, n) = (soft.read)(at as usize, to, remaining);
            if from_pages && n != 0 {
                offset += n;
                continue;
            }
            if n != 0 {
                plain = n;
            }
        }
        // SAFETY: the query inspects an address and fills a local structure.
        let mut info: MEMORY_BASIC_INFORMATION = unsafe { std::mem::zeroed() };
        let size = unsafe { VirtualQuery(at.cast(), &mut info, size_of_val(&info)) };
        let n = (info.BaseAddress as usize).saturating_add(info.RegionSize)
            .saturating_sub(at as usize).min(plain);
        if size != size_of_val(&info) || n == 0 {
            read_pieces(at, to, remaining);
            break;
        }
        if info.State != MEM_COMMIT || info.Protect == PAGE_NOACCESS {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
            // SAFETY: this path is only used with a writable host destination.
            unsafe { to.write_bytes(0, n) };
        } else if !read(at, to, n) {
            // A mapping may change between query and read.
            read_pieces(at, to, n);
        }
        offset += n;
    }
}

fn read_pieces(src: *const u8, dst: *mut u8, len: usize) {
    // Something is unmapped: page by page (64 KiB, then 4 KiB in a piece
    // that fails), zeros for what cannot be read.
    for_pieces(src as usize, len, 64 << 10, |at, n| {
        let to = dst.wrapping_add(at - src as usize);
        if !read(at as *const u8, to, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                let to = dst.wrapping_add(at - src as usize);
                if !read(at as *const u8, to, n) {
                    #[cfg(feature = "diagnostics")]
                    crate::copystat::add(crate::copystat::C::Unmapped, n as u64);
                    zero(to, n);
                }
            });
        }
    });
}

/// Zeros at `to`, in one 4 KiB page or two. It may be title memory (the
/// destination of a title's copy), which can go between the question whether
/// it is there and this.
fn zero(to: *mut u8, n: usize) {
    static ZEROS: [u8; 4096] = [0; 4096];
    if n <= ZEROS.len() && crate::safecopy::on() {
        // SAFETY: a destination that is not there fails the copy.
        if !unsafe { crate::safecopy::copy(to, ZEROS.as_ptr(), n) } {
            crate::watch::lost("zeros", to as usize, n);
        }
        return;
    }
    // SAFETY: inside the destination, which is mapped.
    unsafe { to.write_bytes(0, n) };
}

/// Reads title memory at `src` into `dst`; false if a page of it is not
/// readable.
#[track_caller]
pub(crate) fn read_into(src: *const u8, dst: &mut [u8]) -> bool {
    let src = crate::pandora_unified::cpu_address(src as u64) as *const u8;
    let _h2_read = crate::pandora_unified::cpu_read(src as u64, dst.len() as u64);
    read(src, dst.as_mut_ptr(), dst.len())
}

/// Reads what is there of the `dst.len()` bytes of title memory at `src`,
/// zeros for the rest; returns how many bytes were there. Safe while the
/// runtime remaps title memory (the kernel, or a copy that takes the fault,
/// reads). What the runtime's record says is mapped is read in one go each,
/// and by pieces where that fails; memory it has no record of by pieces.
pub(crate) fn read_there(src: *const u8, dst: &mut [u8]) -> usize {
    let (start, len) = (src as usize, dst.len());
    let runs = crate::inplace::shown_runs(start, len);
    let whole = runs.is_empty().then_some((start, len));
    read_there_in_runs(start, dst, whole.into_iter().chain(runs))
}

fn read_there_in_runs(start: usize, dst: &mut [u8], runs: impl IntoIterator<Item = (usize, usize)>) -> usize {
    // The mapping book supplies sorted runs. A successful read overwrites
    // its whole destination, including bytes left by an earlier call.
    // Zero only gaps and terminal read failures. Partial writes from a
    // failed larger read are overwritten by the same ordered smaller reads.
    let mut covered = 0;
    let mut got = 0;
    for (at, n) in runs {
        let from = at - start;
        if covered < from {
            dst[covered..from].fill(0);
        }
        covered = covered.max(from + n);
        let piece = &mut dst[from..from + n];
        if read_into(at as *const u8, piece) {
            got += n;
            continue;
        }
        for_pieces(at, n, 64 << 10, |from, n| {
            let piece = &mut dst[from - start..from - start + n];
            if read_into(from as *const u8, piece) {
                got += n;
                return;
            }
            for_pieces(from, n, 4 << 10, |from, n| {
                let piece = &mut dst[from - start..from - start + n];
                if read_into(from as *const u8, piece) {
                    got += n;
                } else {
                    piece.fill(0);
                }
            });
        });
    }
    dst[covered..].fill(0);
    got
}

/// Copies `len` bytes from `src` to `dst` unless a source page is not
/// readable.
fn read(src: *const u8, dst: *mut u8, len: usize) -> bool {
    // Views the runtime keeps in its books alone (`VICTORY_SOFT_VIEWS`) are
    // read from their pages, and stay as they are: no view of the host's is
    // made for our reading. What lies between them is read as before.
    if let Some(soft) = crate::watch::soft() {
        let mut done = 0;
        while done < len {
            let (at, to) = (src.wrapping_add(done), dst.wrapping_add(done));
            let (mut from_pages, mut n) = (soft.read)(at as usize, to, len - done);
            if !from_pages && n != 0 && !read_plain(at, to, n) {
                // (Mapped so between the question and the read: once more.)
                (from_pages, n) = (soft.read)(at as usize, to, len - done);
                if !from_pages {
                    return false;
                }
            }
            if n == 0 {
                return false;
            }
            done += n;
        }
        return true;
    }
    // (The kernel's read does not fault into the handler that makes lazily
    // mapped title memory real.)
    crate::watch::materialize(src as usize, len);
    read_plain(src, dst, len)
}

/// [`read`] of memory the host has mapped, or has not.
fn read_plain(src: *const u8, dst: *mut u8, len: usize) -> bool {
    use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    if crate::safecopy::on() {
        // SAFETY: the destination is mapped writable memory of `len` bytes;
        // a source page that is not there fails the copy.
        return unsafe { crate::safecopy::copy(dst, src, len) };
    }
    let mut done = 0;
    // SAFETY: the destination is mapped writable memory of `len` bytes; the
    // kernel checks the source.
    unsafe { ReadProcessMemory(GetCurrentProcess(), src.cast(), dst.cast(), len, &mut done) != 0 }
}

#[link(name = "ntdll", kind = "raw-dylib")]
unsafe extern "system" {
    /// The kernel's write into a process's memory, `(process, address,
    /// bytes, length, written out)`: an NTSTATUS, negative when a page of
    /// the range is not there or not writable. It changes no protection.
    fn NtWriteVirtualMemory(
        process: *mut std::ffi::c_void,
        base: *mut std::ffi::c_void,
        buffer: *const std::ffi::c_void,
        size: usize,
        written: *mut usize,
    ) -> i32;
}

/// Whether title memory is written with the kernel's own call
/// (`NtWriteVirtualMemory`) and not `WriteProcessMemory`, which first asks
/// what the pages are (as `VirtualQuery` does: about 2 ms a call in the
/// title's big pools, see [`copy_mapped`]): putting back what shaders wrote
/// cost 1.2-1.9 s a frame for 430-800 pieces, 2 ms each whatever their size
/// (run 24). On by default; `VICTORY_DIRECT_WRITES=0` writes as before.
fn direct_writes() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_DIRECT_WRITES").is_none_or(|v| v != "0"))
}

/// Copies host memory into title memory after a submission (what shaders
/// wrote), leaving pages that are not mapped alone.
pub(crate) fn write_mapped(dst: *mut u8, src: *const u8, len: usize) {
    use windows_sys::Win32::System::Diagnostics::Debug::WriteProcessMemory;
    use windows_sys::Win32::System::Threading::GetCurrentProcess;
    crate::watch::materialize(dst as usize, len);
    let direct = direct_writes();
    let since = crate::watch::changes();
    let write = |at: usize, n: usize| {
        let from = src.wrapping_add(at - dst as usize);
        if crate::safecopy::on() {
            // SAFETY: the source is ours; a destination page that is not
            // there, or not writable, fails the copy.
            return unsafe { crate::safecopy::copy(at as *mut u8, from, n) };
        }
        let mut done = 0;
        if direct {
            // SAFETY: as below; the kernel checks the destination and
            // writes nothing it cannot (the caller opened its guards:
            // `crate::watch::writing`).
            return unsafe {
                NtWriteVirtualMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) >= 0
            };
        }
        // SAFETY: the source is our mapped host copy; the kernel checks the
        // destination.
        unsafe { WriteProcessMemory(GetCurrentProcess(), at as _, from.cast(), n, &mut done) != 0 }
    };
    if len == 0 || write(dst as usize, len) {
        return;
    }
    for_pieces(dst as usize, len, 64 << 10, |at, n| {
        if !write(at, n) {
            for_pieces(at, n, 4 << 10, |at, n| {
                if write(at, n) {
                    return;
                }
                // The kernel's write (`VICTORY_SAFE_COPY=0`) fails where a
                // refresh guarded the block again since the caller opened
                // it; and any where the runtime was changing a mapping.
                crate::watch::writing(at, n);
                if !write(at, n) && !crate::watch::again_after_change(since, || write(at, n)) {
                    crate::watch::lost("a host copy's bytes", at, n);
                }
            });
        }
    });
}

/// Calls `f` with the pieces of `[start, start + len)` cut at multiples of
/// `step`.
fn for_pieces(start: usize, len: usize, step: usize, mut f: impl FnMut(usize, usize)) {
    let end = start + len;
    let mut at = start;
    while at < end {
        let next = ((at / step + 1) * step).min(end);
        f(at, next - at);
        at = next;
    }
}

impl Host {
    /// The queue everything of ours runs on, for a call that must go to it
    /// in order with the lists (`crate::tiles`: a texture's levels are
    /// given memory ahead of the list that uploads them).
    pub(crate) fn queue(&self) -> &ID3D12CommandQueue {
        &self.queue
    }

    /// A pooled, persistently mapped read-back buffer of at least `size`
    /// bytes (`crate::texback::ReadBack`).
    pub(crate) fn read_back(&self, size: u64) -> Option<crate::texback::ReadBack> {
        crate::texback::take_read_back(self, size)
    }

    /// A buffer in the upload heap, mapped for writing.
    /// A buffer of `size` bytes the card writes and we read (a read back),
    /// in the state copies into it need. One made before is given again when
    /// nobody else holds it: every holder keeps its buffer until the list
    /// that copies into it has run (`defer_read_back`, `texback::Back`), so
    /// a buffer only the pool holds is not in use. A capture showed about two
    /// CreateCommittedResource calls a frame here.
    /// Behind `VICTORY_READ_BACK_POOL=1`; off, a new buffer each time, as
    /// before.
    ///
    /// Buffers up to 16 MiB were kept, 32 at most, never let go: in an
    /// open world run 12 a frame were still made against 6 given
    /// again, and the textures-read-back step of the lists' close was slow
    /// for it. Now buffers up to
    /// `LARGEST` are kept, up to `KEPT_BYTES` in all, and one nobody holds
    /// makes room for a new size when the pool is full.
    pub(crate) fn read_back_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        /// Buffers up to this size are kept: up to 16 MiB rounded up to a
        /// power of two from 64 KiB, larger ones to a multiple of 8 MiB.
        const LARGEST: u64 = 256 << 20;
        const KEPT: usize = 48;
        const KEPT_BYTES: u64 = 1 << 30;
        static POOL: Mutex<Vec<(u64, ID3D12Resource)>> = Mutex::new(Vec::new());
        static ON: OnceLock<bool> = OnceLock::new();
        // SAFETY: a live buffer of the pool's; the count before the
        // reference taken here tells whether anyone else holds it, and only
        // the pool hands it out, under its lock.
        let idle = |buffer: &ID3D12Resource| unsafe {
            let vtable = Interface::vtable(buffer);
            let count = (vtable.base__.base__.base__.base__.AddRef)(buffer.as_raw());
            (vtable.base__.base__.base__.base__.Release)(buffer.as_raw());
            count == 2
        };
        let pooled = size <= LARGEST && *ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK_POOL").is_some_and(|v| v == "1"));
        let size = match size {
            _ if !pooled => size,
            0..=0x100_0000 => size.max(64 << 10).next_power_of_two(),
            _ => size.next_multiple_of(8 << 20),
        };
        let mut pool = POOL.lock().unwrap_or_else(|e| e.into_inner());
        if pooled
            && let Some((_, buffer)) = pool.iter().find(|(kept, buffer)| *kept == size && idle(buffer))
        {
            #[cfg(feature = "diagnostics")]
            crate::copystat::add(crate::copystat::C::ReadBacksReused, 1);
            return Some(buffer.clone());
        }
        #[cfg(feature = "diagnostics")]
        {
            crate::copystat::add(crate::copystat::C::ReadBacksMade, 1);
            crate::copystat::add(crate::copystat::C::ReadBacksMadeBytes, size);
        }
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_READBACK,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let create = |buffer: &mut Option<ID3D12Resource>| {
            // SAFETY: plain creation of a read-back buffer.
            unsafe {
                self.device.CreateCommittedResource(
                    &heap,
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    buffer,
                )
            }
        };
        let mut made = create(&mut buffer);
        if made.is_err() && crate::fetchmem::on() {
            // A small buffer must not cost the title its life: one more try after a moment, while the card
            // retires what it holds; the caller goes on without a read back.
            std::thread::sleep(std::time::Duration::from_millis(5));
            buffer = None;
            made = create(&mut buffer);
        }
        match made {
            Ok(()) => {
                #[cfg(feature = "diagnostics")]
                if let Some(b) = &buffer {
                    crate::procmem::pandora_owners::buffer(b, crate::procmem::pandora_owners::GpuOwner::Readback, size);
                }
                if pooled && let Some(buffer) = &buffer {
                    let full = |pool: &Vec<(u64, ID3D12Resource)>| {
                        pool.len() >= KEPT || pool.iter().map(|(kept, _)| kept).sum::<u64>() + size > KEPT_BYTES
                    };
                    while full(&pool) {
                        let Some(i) = pool.iter().position(|(_, b)| idle(b)) else {
                            break;
                        };
                        pool.swap_remove(i);
                    }
                    if !full(&pool) {
                        pool.push((size, buffer.clone()));
                    }
                }
                buffer
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no read-back buffer");
                None
            }
        }
    }

    /// A committed upload buffer of `size` bytes, mapped.
    ///
    /// Refused for want of memory (`0x8007000E`), it is asked again once after every spare no
    /// list holds is freed ([`free_all_spares`]): the scratch chunks and the pooled copy
    /// sources are buffers in the same budget, and while a sweep frees them only once the
    /// PC's own memory is short, and keeps some when plenty of it is free, that budget can
    /// run out first. With 15.7 GB of RAM, 368 buffers of 256 KiB were refused in 4 s at
    /// world load and the run ended there (#944).
    pub(crate) fn upload_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (cut from a block, if it is small enough: `crate::pool::cpu_buffer`)
        if let Some(cut) = crate::pool::cpu_buffer(&self.device, crate::pool::CpuBuffer::Upload, size) {
            return Some(cut);
        }
        self.upload_buffer_own(size)
    }

    /// [`Host::upload_buffer`] as an allocation of its own.
    pub(crate) fn upload_buffer_own(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[0].fetch_add(1, Ordering::Relaxed);
        MADE[1].fetch_add(size, Ordering::Relaxed);
        let (made, freed) = make_or_free_and_retry(|| self.make_upload_buffer(size), free_all_spares);
        if freed > 0 && made.is_ok() {
            let times = UPLOAD_RETRIED.fetch_add(1, Ordering::Relaxed) + 1;
            if times.is_power_of_two() {
                tracing::warn!(
                    size,
                    freed_mb = freed >> 20,
                    times,
                    "an upload buffer refused for want of memory (0x8007000E) was made once the spares were freed"
                );
            }
        }
        match made {
            Ok(made) => Some(made),
            Err(e) => {
                crate::residency::allocation_error(&e);
                tracing::warn!(error = %e, size, "no upload buffer");
                None
            }
        }
    }

    /// [`Host::upload_buffer`]'s one try.
    fn make_upload_buffer(&self, size: u64) -> windows::core::Result<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of an upload buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    buffer_not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_GENERIC_READ,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    buffer_resident(&self.device, b)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::procmem::pandora_owners::buffer(b, crate::procmem::pandora_owners::GpuOwner::Upload, size);
            crate::book::made(b, || "an upload buffer".into());
        }
        made?;
        Ok((buffer.ok_or_else(windows::core::Error::empty)?, data.cast()))
    }

    /// Whether this device is a discrete NVIDIA adapter (`0x10DE`, non-UMA).
    fn discrete_nvidia(&self) -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| {
            let Some(adapter) = self.adapter.as_ref() else {
                return false;
            };
            // SAFETY: plain DXGI adapter query.
            let nvidia = unsafe { adapter.GetDesc1() }.is_ok_and(|d| d.VendorId == 0x10DE);
            if !nvidia {
                return false;
            }
            let mut arch = D3D12_FEATURE_DATA_ARCHITECTURE::default();
            // SAFETY: writes `arch` of the given size.
            let ok = unsafe {
                self.device
                    .CheckFeatureSupport(
                        D3D12_FEATURE_ARCHITECTURE,
                        (&raw mut arch).cast(),
                        size_of_val(&arch) as u32,
                    )
                    .is_ok()
            };
            let discrete = ok && !arch.UMA.as_bool();
            tracing::info!(discrete, "write-back scratch default");
            discrete
        })
    }

    /// CPU-cached (`WRITE_BACK`, `L0`) GPU buffer in `COMMON` state; returns
    /// the raw error so [`Host::upload_buffer_maybe_wb`] can fall back cleanly.
    pub(crate) fn writeback_upload_buffer(&self, size: u64) -> windows::core::Result<(ID3D12Resource, *mut u8)> {
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU write-back L0 buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    buffer_not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    buffer_resident(&self.device, b)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::procmem::pandora_owners::buffer(b, crate::procmem::pandora_owners::GpuOwner::WbUpload, size);
            crate::book::made(b, || "a write-back upload buffer".into());
        }
        match made {
            Ok(()) => {
                MADE[0].fetch_add(1, Ordering::Relaxed);
                MADE[1].fetch_add(size, Ordering::Relaxed);
                Ok((buffer.ok_or_else(windows::core::Error::empty)?, data.cast()))
            }
            Err(e) => {
                tracing::debug!(error = %e, size, "write-back upload buffer failed; falling back to upload heap");
                Err(e)
            }
        }
    }

    /// Allocates a write-back `L0` buffer when `wb` is requested and supported,
    /// otherwise falls back to [`Host::upload_buffer`]. Returns `(buffer, ptr, is_wb)`.
    pub(crate) fn upload_buffer_maybe_wb(&self, size: u64, wb: bool) -> Option<(ID3D12Resource, *mut u8, bool)> {
        use windows::Win32::Foundation::{E_INVALIDARG, E_NOTIMPL};
        static WB_OK: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        if wb && WB_OK.load(Ordering::Relaxed) {
            match self.writeback_upload_buffer(size) {
                Ok((buffer, data)) => return Some((buffer, data, true)),
                Err(e) if matches!(e.code(), E_INVALIDARG | E_NOTIMPL | DXGI_ERROR_UNSUPPORTED) => {
                    tracing::warn!(error = %e, "write-back upload memory unsupported; using upload heap");
                    WB_OK.store(false, Ordering::Relaxed);
                }
                Err(_) => {}
            }
        }
        let (buffer, data) = self.upload_buffer(size)?;
        Some((buffer, data, false))
    }
}

/// The swap chain formats a presented texture can be copied into: its own
/// family's.
pub(crate) fn swap_format(format: DXGI_FORMAT) -> Option<DXGI_FORMAT> {
    Some(match format.0 {
        27..=32 => DXGI_FORMAT_R8G8B8A8_UNORM,
        87 | 90 | 91 => DXGI_FORMAT_B8G8R8A8_UNORM,
        23..=25 => DXGI_FORMAT_R10G10B10A2_UNORM,
        9..=14 => DXGI_FORMAT_R16G16B16A16_FLOAT,
        _ => return None,
    })
}

/// The number of back buffers in the swap chain.
///
/// 8 buffers prevent buffer starvation in DXGI flip-discard mode when
/// multi-frame generation (up to 6X) presents multiple synthesized frames per
/// engine frame.
pub const BUFFERS: u32 = 8;

/// The HWND swap chain scales to the client area. When the aspect differs,
/// give it client-sized buffers and fit the engine's plane inside them.
/// Matching aspects keep the existing whole-plane copy and DXGI scaling.
struct PresentLayout {
    size: (u32, u32),
    content: RECT,
    letterboxed: bool,
}

impl PresentLayout {
    fn new((width, height): (u32, u32), (client_w, client_h): (u32, u32)) -> Self {
        let (w, h) = (u64::from(width), u64::from(height));
        let (cw, ch) = (u64::from(client_w), u64::from(client_h));
        let letterboxed = cw != 0 && ch != 0 && cw * h != ch * w;
        let (size, fitted) = if !letterboxed {
            ((width, height), (width, height))
        } else if cw * h < ch * w {
            ((client_w, client_h), (client_w, ((cw * h + w / 2) / w).max(1) as u32))
        } else {
            ((client_w, client_h), (((ch * w + h / 2) / h).max(1) as u32, client_h))
        };
        let left = ((size.0 - fitted.0) / 2) as i32;
        let top = ((size.1 - fitted.1) / 2) as i32;
        let content = RECT { left, top, right: left + fitted.0 as i32, bottom: top + fitted.1 as i32 };
        Self { size, content, letterboxed }
    }

    fn for_window(hwnd: HWND, source: (u32, u32)) -> Self {
        let mut client = RECT::default();
        // SAFETY: this is the presenter's window, with a writable RECT.
        let client_size = if unsafe { GetClientRect(hwnd, &mut client) }.is_ok() {
            (client.right.max(0) as u32, client.bottom.max(0) as u32)
        } else {
            (0, 0)
        };
        Self::new(source, client_size)
    }

    fn scales(&self, (width, height): (u32, u32)) -> bool {
        ((self.content.right - self.content.left) as u32, (self.content.bottom - self.content.top) as u32) != (width, height)
    }

    /// Blacken the two strips left untouched by the draw or copy. With
    /// flip-discard, the next back buffer's contents are undefined.
    fn clear_bars(&self, host: &Host, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource) {
        let (width, height) = (self.size.0 as i32, self.size.1 as i32);
        let r = self.content;
        let bars = if r.right - r.left == width {
            [
                RECT { bottom: r.top, right: width, ..Default::default() },
                RECT { top: r.bottom, bottom: height, right: width, left: 0 },
            ]
        } else {
            [
                RECT { right: r.left, bottom: height, ..Default::default() },
                RECT { left: r.right, right: width, bottom: height, top: 0 },
            ]
        };
        let start = usize::from(bars[0].left == bars[0].right || bars[0].top == bars[0].bottom);
        let end = 2 - usize::from(bars[1].left == bars[1].right || bars[1].top == bars[1].bottom);
        if start == end {
            return;
        }
        let rtv = host.rtv(Some(back), None);
        // SAFETY: the back buffer is in RENDER_TARGET on the open list.
        unsafe { gpu_command!(list, Clear, ClearRenderTargetView(rtv, &[0.0, 0.0, 0.0, 1.0], Some(&bars[start..end]))) };
    }
}

/// The swap chain and whether making or resizing it may be tried now: a
/// desktop can become presentable again, and DXGI calls during an outage
/// are throttled to one a second.
#[derive(Default)]
struct Presentation {
    presenter: Option<Presenter>,
    retry: SwapChainRetry,
}

#[derive(Default)]
struct SwapChainRetry {
    next_attempt: Option<Instant>,
}

impl SwapChainRetry {
    /// `Some(result)` when the call may be made now (a failed call waits a
    /// second before the next), `None` while it may not.
    fn attempt<T, E>(
        &mut self,
        now: Instant,
        operation: impl FnOnce() -> Result<T, E>,
    ) -> Option<Result<T, E>> {
        if self.next_attempt.is_some_and(|next| now < next) {
            return None;
        }
        let result = operation();
        self.next_attempt = result.is_err().then(|| now + Duration::from_secs(1));
        Some(result)
    }
}

struct Presenter {
    swap_chain: IDXGISwapChain3,
    latency_event: OwnedHandle,
    latency: u32,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    copy: HostList,
    /// With presents sent ahead ([`late_free_present`]): a list for each
    /// present in the air, and the submission it last flew as (it is used
    /// again once that one has finished).
    ahead: Vec<(HostList, u64)>,
    hwnd: HWND,
    meter: Meter,
    composer: Option<crate::compose::Composer>,
    /// Draws a single packed-float plane into the FP16 swap chain
    /// (R11G11B10_FLOAT, R9G9B9E5); made at the first such present.
    single: Option<crate::compose::Composer>,
    /// The numbers panel (F3), in every build.
    panel: panel::Panel,
    /// What the card does for frame generation, for the first seconds.
    notice: panel::Notice,
    advisor: panel::Advisor,
    /// The F1 settings menu.
    menu: menu::Menu,
    /// The swap chain lets a frame be shown at once ([`tearing`]): its flags, kept for
    /// ResizeBuffers, which may not change them.
    tearing: bool,
    /// Presents ask for that; off for the rest of the run once one such present is refused.
    presents_tearing: bool,
    /// A refused present was logged.
    present_refused: bool,
}

/// Whether the swap chain lets a frame be shown as soon as it is presented, not at the screen's
/// next refresh (`DXGI_FEATURE_PRESENT_ALLOW_TEARING`; `VICTORY_TEARING=0`: not). Without it a
/// window in front, which Windows then shows without its compositor ("independent flip"), had
/// each frame wait for a refresh with two buffers: frame times rounded up to whole refreshes,
/// about 2 fps fewer than the same window behind another (2026-11-28). On a G-SYNC or FreeSync
/// screen nothing tears; on others a frame may.
fn tearing(factory: &IDXGIFactory2) -> bool {
    if std::env::var("VICTORY_TEARING").is_ok_and(|v| v.trim() == "0") {
        return false;
    }
    let Ok(factory) = factory.cast::<IDXGIFactory5>() else { return false };
    let mut allowed = windows::core::BOOL(0);
    // SAFETY: a BOOL-sized answer for this feature.
    let asked = unsafe {
        factory.CheckFeatureSupport(
            DXGI_FEATURE_PRESENT_ALLOW_TEARING,
            (&raw mut allowed).cast(),
            size_of_val(&allowed) as u32,
        )
    };
    asked.is_ok() && allowed.as_bool()
}

/// The swap chain's flags for [`tearing`].
fn chain_flags(tearing: bool) -> DXGI_SWAP_CHAIN_FLAG {
    let mut flags = DXGI_SWAP_CHAIN_FLAG_FRAME_LATENCY_WAITABLE_OBJECT;
    if tearing {
        flags |= DXGI_SWAP_CHAIN_FLAG_ALLOW_TEARING;
    }
    flags
}

/// The frame rate, shown in the window's caption every second and logged
/// every few seconds.
/// The frame rate the meter last counted, in tenths of a frame a second (0: none yet): for the
/// line at the top of the picture (`menu.rs`).
pub(crate) static METER_FPS_TENTHS: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(0);

/// Logs how even the frames since the last line were: the median, the 95th
/// and 99th percentile and the longest interval between presents, and how
/// many took over 50 and over 100 ms (a frame rate of 30 with every frame
/// at 33 ms plays smoothly; one with frames of 20 and 80 ms stutters).
fn frame_times_line(intervals: &mut Vec<f32>) {
    if intervals.is_empty() {
        return;
    }
    intervals.sort_unstable_by(f32::total_cmp);
    let at = |q: f32| intervals[((intervals.len() - 1) as f32 * q).round() as usize];
    let over = |ms: f32| intervals.iter().filter(|&&t| t > ms).count();
    tracing::info!(
        target: "victory_gpu::frame_times",
        "frame times: {} frames, median {:.1} ms, p95 {:.1}, p99 {:.1}, longest {:.1}; {} over 50 ms, {} over 100 ms",
        intervals.len(),
        at(0.5),
        at(0.95),
        at(0.99),
        intervals[intervals.len() - 1],
        over(50.0),
        over(100.0)
    );
    intervals.clear();
}

struct Meter {
    frame_log: Option<frame_log::FrameLog>,
    since: std::time::Instant,
    frames: u32,
    #[cfg(feature = "diagnostics")]
    copy_stats_frames: u64,
    /// Every presented frame's length since the last long `frame times` line (diagnostics: for
    /// the percentiles of `scripts\bench.ps1`), taken from [`Meter::intervals`].
    #[cfg(feature = "diagnostics")]
    each: FrameTimes,
    drawn: u64,
    logged: std::time::Instant,
    /// Presents counted over the same reporting window as failed table binds.
    table_slot_frames: u64,
    /// The last present counted, and the intervals between presents since
    /// the last frame-rate line, in ms: what the average hides (stutter).
    last: std::time::Instant,
    seen_present: bool,
    window: u64,
    budget: pacing::Window,
    samples: Option<Vec<u128>>,
    intervals: Vec<f32>,
}

/// The length of each presented frame, in tenths of a millisecond (diagnostics builds):
/// the 5-second line has one second's average, the percentiles need every frame. Frames
/// the title presents, so with frame generation these are the rendered ones. Filled from the
/// intervals the meter measures for [`frame_times_line`], not by a clock of its own.
#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct FrameTimes {
    since: Option<std::time::Instant>,
    each: Vec<u32>,
    /// Frames past [`FrameTimes::MAX`], not kept.
    lost: u64,
}

#[cfg(feature = "diagnostics")]
impl FrameTimes {
    const MAX: usize = 50_000;

    /// The intervals between presents the meter measured (milliseconds), taken before it
    /// sorts and clears them.
    fn add(&mut self, intervals: &[f32]) {
        self.since.get_or_insert_with(std::time::Instant::now);
        for ms in intervals {
            if self.each.len() < Self::MAX {
                // (rounded up to a tenth, as the line says)
                let tenths = (ms * 10.0).ceil().max(0.0);
                self.each.push(tenths as u32);
            } else {
                self.lost += 1;
            }
        }
    }

    /// The `frame times` line of the frames since the last one, and starts again. Read by
    /// `scripts\bench.ps1`: `each (0.1 ms): <lengths in tenths of a millisecond>`.
    fn line(&mut self) {
        let each = std::mem::take(&mut self.each);
        let started = self.since.replace(std::time::Instant::now());
        let seconds = started.map_or(0.0, |s| s.elapsed().as_secs_f64());
        let lost = std::mem::take(&mut self.lost);
        if each.is_empty() {
            return;
        }
        let mut sorted = each.clone();
        sorted.sort_unstable();
        let tenth = |i: usize| f64::from(sorted[i]) / 10.0;
        let list: Vec<String> = each.iter().map(u32::to_string).collect();
        tracing::info!(
            target: "victory_gpu::framelog",
            "frame times: {} frames in {seconds:.1} s ({lost} not kept): shortest {:.1} ms, median {:.1}, longest {:.1}; each (0.1 ms): {}",
            each.len(),
            tenth(0),
            tenth(sorted.len() / 2),
            tenth(sorted.len() - 1),
            list.join(" ")
        );
    }
}

impl Drop for Meter {
    fn drop(&mut self) { self.report_budget(); }
}

impl Meter {
    fn new() -> Self {
        let now = std::time::Instant::now();
        let drawn = crate::draw::drawn();
        Meter {
            frame_log: frame_log::FrameLog::open(now, drawn),
            since: now,
            frames: 0,
            #[cfg(feature = "diagnostics")]
            copy_stats_frames: 0,
            #[cfg(feature = "diagnostics")]
            each: FrameTimes::default(),
            drawn: crate::draw::drawn(),
            logged: now,
            table_slot_frames: 0,
            last: now,
            seen_present: false,
            window: 0,
            budget: pacing::Window::default(),
            samples: std::env::var_os("VICTORY_FRAME_SAMPLES").filter(|v| v == "1").map(|_| Vec::new()),
            intervals: Vec::with_capacity(512),
        }
    }

    fn report_budget(&mut self) {
        let w = std::mem::take(&mut self.budget);
        if w.attempts == 0 { return; }
        self.window += 1;
        let window = self.window;
        tracing::info!("present budget: window={window} intervals={} elapsed_ns={} over_60hz={} over_30hz={} attempts={} refused_attempts={} retried={} accepted={} status={} failed={} occluded={}",
            w.intervals, w.elapsed_ns, w.over_60hz, w.over_30hz, w.attempts, w.refused_attempts,
            w.retried, w.accepted, w.status, w.failed, w.occluded);
        if let Some(samples) = &mut self.samples {
            tracing::info!("present intervals ns: window={window} {samples:?}");
            samples.clear();
        }
    }

    /// Whether the next frame counted makes the frame-rate line.
    fn line_due(&self) -> bool {
        self.since.elapsed() >= std::time::Duration::from_secs(1)
    }

    /// Counts a presented frame.
    fn frame(&mut self, hwnd: HWND, first: i32, retry: Option<i32>) {
        crate::pipeline::presented();
        crate::pandora_engine_upload::frame();
        crate::pandora_engine_dynamic::frame();
        if crate::pandora_native_heap::publication::view_base().is_some() && let Some(host) = host() {
            let submitted = *host.submitted.lock().unwrap_or_else(|e| e.into_inner());
            let completed = pandora_async_compute::completed_flights(host);
            if completed != u64::MAX {
                crate::pandora_native_heap::publication::frame(submitted, completed);
            }
        }
        #[cfg(feature = "diagnostics")]
        crate::pandora_engine_tex::frame_line();
        #[cfg(feature = "diagnostics")]
        crate::pandora_texaudit::frame_line();
        #[cfg(feature = "diagnostics")]
        tracing::info!(
            frame = crate::frame::current(),
            released = crate::resource::KINDS[2].load(Ordering::Relaxed),
            recreated = crate::resource::KINDS[4].load(Ordering::Relaxed),
            recreated_uploads = crate::texture::RECREATED_UPLOADS.load(Ordering::Relaxed),
            "legacy texture lifetime totals"
        );
        #[cfg(feature = "diagnostics")]
        crate::pandora_engine_upload::frame_line();
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "victory_gpu::frame", token = crate::frame::current(), "present");
        #[cfg(feature = "diagnostics")]
        crate::copystat::presented();
        // Launch time as the player sees it: from the process's creation,
        // which is before anything of ours runs.
        static FIRST: std::sync::Once = std::sync::Once::new();
        FIRST.call_once(|| {
            use windows_sys::Win32::Foundation::FILETIME;
            use windows_sys::Win32::System::SystemInformation::GetSystemTimeAsFileTime;
            use windows_sys::Win32::System::Threading::{GetCurrentProcess, GetProcessTimes};
            let zero = FILETIME { dwLowDateTime: 0, dwHighDateTime: 0 };
            let (mut created, mut exited, mut kernel, mut user, mut now) = (zero, zero, zero, zero, zero);
            // SAFETY: our own process and valid out pointers.
            let ok = unsafe {
                GetSystemTimeAsFileTime(&mut now);
                GetProcessTimes(GetCurrentProcess(), &mut created, &mut exited, &mut kernel, &mut user)
            } != 0;
            let ticks = |t: FILETIME| (u64::from(t.dwHighDateTime) << 32) | u64::from(t.dwLowDateTime);
            if ok {
                let ms = ticks(now).saturating_sub(ticks(created)) / 10_000;
                tracing::info!(ms, "first frame presented");
            }
        });
        self.frames += 1;
        crate::cardmeter::collect();
        #[cfg(feature = "gpu-profiling")]
        crate::pandora_gpupasses::presented();
        self.table_slot_frames += 1;
        #[cfg(feature = "diagnostics")]
        {
            self.copy_stats_frames += 1;
        }
        let now = std::time::Instant::now();
        if let Some(log) = &mut self.frame_log
            && let Err(error) = log.present(now, crate::draw::drawn())
        {
            tracing::warn!(%error, "stopped writing frame CSV");
            self.frame_log = None;
        }
        let elapsed_frame = now - self.last;
        let interval = self.seen_present.then_some(elapsed_frame);
        self.seen_present = true;
        self.budget.observe(interval, first, retry);
        if let (Some(dt), Some(samples)) = (interval, &mut self.samples) {
            samples.push(dt.as_nanos());
        }
        self.intervals.push(elapsed_frame.as_secs_f32() * 1000.0);
        crate::hot::presented(elapsed_frame.as_secs_f32() * 1000.0);
        self.last = now;
        let elapsed = self.since.elapsed();
        if elapsed < std::time::Duration::from_secs(1) {
            return;
        }
        #[cfg(feature = "diagnostics")]
        self.each.add(&self.intervals);
        frame_times_line(&mut self.intervals);
        self.report_budget();
        if memory_trace_enabled() {
            let (resident, committed) = panel::process_memory();
            tracing::info!(
                process_resident_mib = resident >> 20,
                process_commit_mib = committed >> 20,
                physical_free_mib = crate::residency::physical_free() >> 20,
                "frame memory sample"
            );
            if let Some(host) = host() {
                host.log_video_memory("with the frame memory sample");
            }
        }
        let drawn = crate::draw::drawn();
        let frames = f64::from(self.frames);
        let fps = frames / elapsed.as_secs_f64();
        #[cfg(feature = "diagnostics")]
        crate::record_census::report(frames);
        let ms = elapsed.as_secs_f64() * 1000.0 / frames;
        METER_FPS_TENTHS.store((fps * 10.0).round() as u32, Ordering::Relaxed);
        let draws = (drawn - self.drawn) as f64 / frames;
        (self.since, self.frames, self.drawn) = (std::time::Instant::now(), 0, drawn);
        // Of a frame, ms preparing submissions and ms waiting for the GPU.
        let [cpu, gpu] = [0, 1].map(|i| {
            SUBMISSION_US[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames
        });
        let [copy_ms, copy_mb, texture_ms, texture_mb] = [0, 1, 2, 3].map(|i| {
            let scale = if i % 2 == 0 { 1e3 } else { 1e6 };
            PREPARING[i].swap(0, Ordering::Relaxed) as f64 / scale / frames
        });
        let [back_ms, back_mb] = [0, 1].map(|i| {
            COPY_BACK[i].swap(0, Ordering::Relaxed) as f64 / [1e3, 1e6][i] / frames
        });
        let dropped = crate::draw::take_dropped() as f64 / frames;
        #[cfg(feature = "diagnostics")]
        crate::pandora_engine_geo::remap_meter::drop_report();
        let indirect = crate::list::take_indirect() as f64 / frames;
        let left_out = crate::pipeline::take_left_out() as f64 / frames;
        crate::indirect::pandora_native::line(frames);
        upq::line(frames);
        pandora_submitwork::line(frames);
        crate::descriptor::sync_line(frames);
        crate::pandora_desc_publish::line(frames);
        crate::pandora_native_heap::publication::line();
        crate::pandora_gpu_desc::line(frames);
        late_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::pandora_unified::log_sites(frames);
        crate::queue::queue_line(frames);
        readback_waits_line();
        crate::streamline::line(frames);
            card_clock_line(frames, ms);
        crate::cardmeter::line(frames);
        pandora_async_compute::line(frames);
        #[cfg(feature = "diagnostics")]
        spans::line(frames);
        submit_split_line(frames);
        #[cfg(feature = "diagnostics")]
        crate::copystat::submission_stages_line(frames);
        fresh_open_line(frames);
        crate::mesh_rest::line(frames);
        crate::heap_marks::line(frames);
        #[cfg(feature = "diagnostics")]
        split_line(frames);
        {
            let [passes, pieces, compares] = [0, 1, 2].map(|i| CARD_PASSES[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let wc_left = crate::shadow::WC_LEFT.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            let gpu_ro_left = crate::shadow::GPU_RO_LEFT.swap(0, Ordering::Relaxed) as f64 / 1e6 / frames;
            if passes + compares + wc_left + gpu_ro_left > 0.0 {
                tracing::info!(
                    "our passes over copies in the card's memory per frame: {passes:.0} hash passes over {pieces:.0} pieces after \
                     ranges were sent up (VICTORY_CARD_REHASH_RUNS=1 joins them: now {}), {compares:.0} compare passes; \
                     {wc_left:.1} MB declared written in write-combined memory left on the card (VICTORY_WC_NO_BACK); \
                     {gpu_ro_left:.1} MB declared written in GPU-read-only memory clipped (VICTORY_GPU_RO_SKIP)",
                    if rehash_runs() { "on" } else { "off" }
                );
            }
        }
        {
            let [own, asking, still, all] =
                [0, 1, 2, 3].map(|i| crate::texture::REFRESH_WAITS[i].swap(0, Ordering::Relaxed) as f64 / 1000.0 / frames);
            if all >= 1.0 {
                tracing::info!(
                    "texture refreshes per frame, all threads: {all:.1} ms, of them {own:.1} ms waiting for a texture another thread \
                     is refreshing, {asking:.1} ms asking the write watch and the guards, {still:.1} ms waiting for title memory to \
                     hold still (the runtime remapping it); the rest is reading, hashing and detiling"
                );
            }
            let [cpu_us, cpu_bytes, cpu_textures] =
                [0, 1, 2].map(|i| crate::texture::DETILED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let [card_textures, card_dispatches, card_bytes, card_us, card_made, card_refused] =
                std::array::from_fn::<f64, 6, _>(|i| crate::gpudetile::STATS[i].swap(0, Ordering::Relaxed) as f64 / frames);
            let modes: Vec<String> = crate::texture::BY_MODE
                .iter()
                .enumerate()
                .filter_map(|(mode, bytes)| {
                    let mb = bytes.swap(0, Ordering::Relaxed) as f64 / frames / 1e6;
                    (mb >= 0.05).then(|| format!("{} {mb:.1}", victory_formats::texture::Swizzle(mode as u32).name()))
                })
                .collect();
            if cpu_bytes + card_bytes > 0.0 {
                tracing::info!(
                    "texture detiling per frame: on the PC {:.2} ms for {:.1} MB ({cpu_textures:.1} textures); on the card \
                     (VICTORY_GPU_DETILE={}) {card_textures:.1} textures in {card_dispatches:.0} dispatches, the PC copying \
                     {:.1} MB as laid out in {:.2} ms, {card_made:.1} stagings made for the card, {card_refused:.1} refused; \
                     MB by swizzle mode: {}",
                    cpu_us / 1e3,
                    cpu_bytes / 1e6,
                    std::env::var("VICTORY_GPU_DETILE").unwrap_or_else(|_| "0".into()),
                    card_bytes / 1e6,
                    card_us / 1e3,
                    modes.join(", ")
                );
            }
            let [read, waited] =
                [0, 1].map(|i| crate::texture::EXACT_UNLOCKED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if read + waited > 0.0 {
                tracing::info!(
                    "exact texture refreshes (uploads before a bake) that found title memory being remapped, per frame: \
                     {read:.1} read whole through the kernel without waiting, {waited:.1} waited (a page was not there) \
                     (VICTORY_EXACT_NO_WAIT=0: all wait)"
                );
            }
        }
        {
            let [copies, joined] = [0, 1].map(|i| COPIES_JOINED[i].swap(0, Ordering::Relaxed) as f64 / frames);
            if copies > 0.0 {
                tracing::info!(
                    "title buffer copies recorded per frame: {copies:.0}, of them {joined:.0} continue the one before \
                     (VICTORY_JOIN_COPIES=1 makes those one copy with it: now {})",
                    if join_copies() { "on" } else { "off" }
                );
            }
        }
        // Passes over the heap's buffer views for shaders that pick them by index.
        let picked = crate::draw::HEAP_BUFFER_PASSES.swap(0, Ordering::Relaxed) as f64 / frames;
        let picked_ms =
            crate::draw::HEAP_BUFFER_MICROS.swap(0, Ordering::Relaxed) as f64 / 1e3 / frames;
        // Copies between depth textures and their colour twins, each way.
        let [twin_to_depth, twin_to_colour] =
            [2, 3].map(|i| crate::resource::TWINS[i].swap(0, Ordering::Relaxed) as f64 / frames);
        // Depth planes drawn from their twins.
        let planes = crate::resource::PLANES[0].swap(0, Ordering::Relaxed) as f64 / frames;
        // Copies in the card's memory (`crate::shadow::cards`).
        let card = crate::shadow::card_stats();
        #[cfg(feature = "diagnostics")]
        let slow = crate::watch::slow_asks();
        // Over the same frames as the counts above.
        #[cfg(feature = "diagnostics")]
        let drops = crate::pipeline::take_drops();
        if self.logged.elapsed() >= std::time::Duration::from_secs(5) {
            self.logged = std::time::Instant::now();
            #[cfg(feature = "diagnostics")]
            self.each.line();
            #[cfg(feature = "diagnostics")]
            {
                crate::pandora_desc_publish::reclaim_line();
                crate::copystat::submission_work_line();
            }
            crate::procmem::line();
            let table_slot_drops = crate::draw::take_table_slot_drops();
            let table_slot_frames = std::mem::take(&mut self.table_slot_frames);
            let table_slot_drops_per_frame = table_slot_drops as f64 / table_slot_frames as f64;
            tracing::info!(
                "placed texture views: {} writes of another view of the texture a slot showed (it kept the old view until the new was made)",
                crate::descriptor::host::KEPT_VIEWS.load(Ordering::Relaxed)
            );
            crate::tiles::status();
            crate::pandora_pagetiles::status();
            {
                let [queued, due, away, partly, oldest, again] =
                    [0, 1, 2, 3, 4, 5].map(|i| crate::draw::HEAP_TEXTURES_QUEUE[i].load(Ordering::Relaxed));
                let [same, parts, tails] =
                    [0, 1, 2].map(|i| crate::draw::HEAP_TEXTURES_PARTLY[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures picked by index, the queue: {queued} slots, {due} of them due (the oldest not uploaded yet written \
                     {oldest} frames ago), {away} waiting for their memory, {partly} uploaded in part, {again} uploaded whole and \
                     waiting to be looked at again; since the start: {} slots found uploaded already by \
                     the draws that read them through tables, {} writes of tables' slots (due some frames later), {} slots taken out \
                     as read through a table, {parts} uploads of textures not all mapped ({tails} of them without their first page), \
                     {same} looks that found no more mapped; {} slots made stale by a newer view of other memory there, \
                     {} ranges of memory mapped, unmapped or written under texture views ({} evicted from history), {} slots made due by them, \
                     {} made slots found unmapped and made null",
                    crate::draw::HEAP_TEXTURES_TABLED.load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[0].load(Ordering::Relaxed),
                    crate::descriptor::host::TABLED_WRITES[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[0].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[1].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[2].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[3].load(Ordering::Relaxed),
                    crate::descriptor::host::STALE[4].load(Ordering::Relaxed)
                );
                // What the queue's room test (`crate::resource::room`) weighs.
                if let Some([budget, used, blocks, buffers, targets, line, effective, filled]) =
                    crate::resource::room_terms(host().and_then(|h| h.video_memory()))
                {
                    let weighed = used.saturating_sub(blocks) + buffers + targets;
                    tracing::info!(
                        "the texture queue's room: {used} MB in use - {blocks} MB free in texture blocks + {buffers} MB kept for \
                         card copies of title buffers + {targets} MB kept for render targets = {weighed} MB against a line of \
                         {line} MB ({:.1} % of a budget of {budget} MB; {effective} MB after face headroom, {filled} MB in texture \
                         copies): {}",
                        line as f64 * 100.0 / budget.max(1) as f64,
                        if weighed < effective { "room" } else { "no room, new textures wait" }
                    );
                }
                let first_full = crate::draw::HEAP_TEXTURES_FIRST_FULL.swap(0, Ordering::Relaxed);
                let [allow, explicit, no_memory, allowance_off, filled, whole] =
                    crate::resource::first_upload_reasons();
                tracing::info!(
                    "first host textures admitted just over the room line in the last 5 seconds: {first_full}; \
                     first-upload room decisions: {allow} allowed, {explicit} refused by an explicit byte limit, {no_memory} without memory info, \
                     {allowance_off} with the allowance off, {filled} at the texture-copy ceiling, {whole} at the whole-card budget"
                );
                let [looks, mapped, same, staged, all, made, views] =
                    [0, 1, 2, 3, 4, 5, 6].map(|i| crate::draw::HEAP_TEXTURE_NANOS[i].swap(0, Ordering::Relaxed) / 1_000_000);
                let rest = all.saturating_sub(looks + mapped + same + staged + made + views);
                let parts = crate::draw::HEAP_TEXTURE_REST.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                let waits = crate::descriptor::LOCK_WAITS.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                let passes = crate::draw::HEAP_TEXTURE_PASSES.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                let slots = crate::draw::HEAP_TEXTURE_SLOTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                if all > 0 {
                    tracing::info!(
                        "the pass over textures picked by index, in the last 5 seconds: {all} ms in all, of them {looks} ms looking \
                         again at slots uploaded whole, {mapped} ms asking what of a texture's memory is mapped, {same} ms asking \
                         whether a host copy holds what memory holds, {made} ms making host copies (creation and residency), \
                         {views} ms making the slots' views, {staged} ms staging uploads, {} ms the rest; uploaded since the start: \
                         {} textures, {} MB",
                        all.saturating_sub(looks + mapped + same + staged + made + views),
                        crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                        crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20
                    );
                }
                let served = crate::descriptor::host::SERVED.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                if served[0] + served[3] > 0 {
                    tracing::info!(
                        "textures picked by index served for the first time in the last 5 seconds: {} at their first look, \
                         {:.1} frames after they were due ({} at most: the pass's own lateness), {} after their memory was \
                         found not there, {:.1} frames after their write ({} at most)",
                        served[0],
                        served[1] as f64 / served[0].max(1) as f64,
                        served[2],
                        served[3],
                        served[4] as f64 / served[3].max(1) as f64,
                        served[5]
                    );
                }
                if all > 0 || parts[6] > 0 {
                    let [queue, records, prints, shown, whole, checks, before] = parts;
                    let [n_frame, n_early, n_bake, t_frame, t_early, t_bake, at_time, at_bytes] = passes;
                    tracing::info!(
                        "the pass over textures picked by index, its rest in the last 5 seconds: {queue} ms telling the queue \
                         what came of each slot, {records} ms reading the slots' records, {prints} ms fingerprints after uploads \
                         and looks that found the host copy the same, \
                         {shown} ms slots shown after their upload, flipped or made at once, {whole} ms asking whether a staged \
                         texture's memory is all there, {checks} ms other checks, {} ms not told apart; waited for locks: the \
                         queue's {} ms by the pass ({} ms by other threads), the views' {} ms by the pass ({} ms by other threads); \
                         {before} ms before the passes' loops (not in the line above); passes: {n_frame} the frame's ({} ms), \
                         {n_early} early ({} ms), {n_bake} before bakes ({} ms), {at_time} stopped at their time, {at_bytes} at their \
                         bytes; slots taken {}: {} looked at again and unchanged, {} memory not there, {} no more of it there, \
                         {} nothing to bring up to date, {} held back for room, {} the same as their host copy, \
                         {} uploaded in the pass's list, {} read through tables",
                        rest.saturating_sub(queue + records + prints + shown + whole + checks),
                        waits[0],
                        waits[1],
                        waits[2],
                        waits[3],
                        t_frame / 1_000_000,
                        t_early / 1_000_000,
                        t_bake / 1_000_000,
                        slots[0],
                        slots[1],
                        slots[2],
                        slots[3],
                        slots[4],
                        slots[5],
                        slots[6],
                        slots[7],
                        slots[8],
                    );
                }
                let shown = crate::draw::HEAP_TEXTURE_SHOWN.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                let nothing = crate::draw::HEAP_TEXTURE_NOTHING.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
                let ahead_of = crate::draw::HEAP_TEXTURE_BEFORE.each_ref().map(|n| n.swap(0, Ordering::Relaxed) / 1_000_000);
                if all > 0 || parts[6] > 0 {
                    let [made_ns, after_ns, flipped_ns, made, after, flipped] = shown;
                    let [due_by_memory, remade, due_list] = ahead_of;
                    tracing::info!(
                        "the pass over textures picked by index, its parts in the last 5 seconds: slots shown: {} ms made at \
                         once ({made}), {} ms shown after their upload ({after}), {} ms flipped ({flipped}); nothing to bring \
                         up to date: {} views of textures the host writes, {} without a texture, {} the host's own texture, {} of \
                         them made at once; before the loops: {due_by_memory} ms making slots due, {remade} ms views made again \
                         and slots flipped, {due_list} ms taking the slots due, {} ms the rest",
                        made_ns / 1_000_000,
                        after_ns / 1_000_000,
                        flipped_ns / 1_000_000,
                        nothing[0],
                        nothing[1],
                        nothing[2],
                        nothing[3],
                        parts[6].saturating_sub(due_by_memory + remade + due_list),
                    );
                }
                let retired_slots = crate::descriptor::host::NEW_LATER.load(Ordering::Relaxed);
                if retired_slots != 0 {
                    tracing::info!(retired_slots, "mutable texture slots held for earlier GPU readers");
                }
                // The queue's lock by place (`crate::descriptor::queue_site`).
                let lock = crate::descriptor::QUEUE_LOCK.each_ref().map(|row| row.each_ref().map(|n| n.swap(0, Ordering::Relaxed)));
                let [taken, waited, held, skipped] = lock;
                if taken.iter().sum::<u64>() + skipped.iter().sum::<u64>() > 0 {
                    let ms = |ns: u64| ns / 1_000_000;
                    tracing::info!(
                        "the texture queue's lock in the last 5 seconds: taken {} times ({} by the pass asking of or telling of a \
                         slot, {} taking the slots due, {} making slots due, {} noting a slot's record, {} by table reads, {} for \
                         stale views, {} else); waited for {} ms ({}, {}, {}, {}, {}, {}, {} ms by the same places); held {} ms \
                         taking the slots due, {} ms making slots due, {} ms for stale views; not taken {} times, as nothing would \
                         have changed ({} noting a slot's record, {} by table reads, {} for stale views); since the start, {} slots \
                         taken out by a table read after the first of their frame (VICTORY_TABLED_REREAD=1), {} records of textures \
                         the host writes left out of the queue (VICTORY_QUEUE_HOST_TEXTURES=0)",
                        taken.iter().sum::<u64>(),
                        taken[0],
                        taken[1],
                        taken[2],
                        taken[3],
                        taken[4],
                        taken[5],
                        taken[6],
                        ms(waited.iter().sum::<u64>()),
                        ms(waited[0]),
                        ms(waited[1]),
                        ms(waited[2]),
                        ms(waited[3]),
                        ms(waited[4]),
                        ms(waited[5]),
                        ms(waited[6]),
                        ms(held[1]),
                        ms(held[2]),
                        ms(held[5]),
                        skipped.iter().sum::<u64>(),
                        skipped[3],
                        skipped[4],
                        skipped[5],
                        crate::descriptor::host::TABLED_WRITES[2].load(Ordering::Relaxed),
                        crate::descriptor::host::HOST_TEXTURES_LEFT_OUT.load(Ordering::Relaxed),
                    );
                }
            }
            if crate::resource::held_only() {
                let [copies, bytes, grown, whole] = [0, 1, 2, 3].map(|i| crate::resource::HELD[i].load(Ordering::Relaxed));
                let [flipped, missed] = [0, 1].map(|i| crate::descriptor::host::FLIPPED[i].load(Ordering::Relaxed));
                tracing::info!(
                    "textures from the first level viewed (VICTORY_HELD_LEVELS=0: whole), since the start: {copies} host copies of the \
                     levels viewed alone ({} MB on the card, {} MB of title memory whole), {grown} replaced by one with more levels, \
                     {flipped} slots made from their new view after its upload had run ({missed} written again first); {} uploads left \
                     out as the host copy held those bytes (VICTORY_TEXTURE_SAME=0: made); {} MB of texture blocks free",
                    bytes >> 20,
                    whole >> 20,
                    crate::draw::HEAP_TEXTURES_SAME.load(Ordering::Relaxed),
                    crate::pool::texture_room() >> 20,
                );
            }
            {
                let mode = crate::watch::page_writes();
                let [writes, bytes, guarded, plain] = [0, 1, 2, 3].map(|i| crate::watch::WRITTEN[i].load(Ordering::Relaxed));
                let [kept, dropped, slots, uploaded] =
                    [0, 1, 2, 3].map(|i| crate::descriptor::host::PAGE_WRITES[i].load(Ordering::Relaxed));
                tracing::info!(
                    "writes behind the guards, since the start: {writes} DirectStorage writes into physical pages at addresses the                      title had mapped ({} MB); {guarded} guarded 64 KiB blocks of host copies lay under them ({}); {plain} reads to                      plain addresses finished ({}); {kept} ranges under texture views kept for the texture pass ({dropped} dropped);                      {slots} slots of placed textures held their bytes, {uploaded} of them uploaded before the write ({})                      (VICTORY_PAGE_WRITES: unset or guards opens the guarded blocks, 0 counts only, 1, slots, all)",
                    bytes >> 20,
                    if mode & 1 != 0 { "opened, taken again" } else { "left as they were" },
                    if mode & 4 != 0 { "told as well" } else { "counted only" },
                    if mode & 2 != 0 { "made due again" } else { "left as they were" }
                );
            }
            #[cfg(feature = "diagnostics")]
            tracing::info!(
                "write-watch askings of a millisecond or more: {:.1} a frame, {:.1} ms a frame; the longest asking {:.1} ms",
                slow[0] as f64 / frames,
                slow[1] as f64 / 1e3 / frames,
                slow[2] as f64 / 1e3
            );
            if crate::shadow::cards() {
                let per_frame = |i: usize| card[i] as f64 / frames;
                tracing::info!(
                    "host copies in the card's memory: {} copies {} MB, their bytes from before {} MB; per frame: \
                     {:.1} MB sent up in {:.0} ranges, {:.0} pieces compared on the card, {:.0} of them fetched \
                     ({:.1} MB) with {:.1} more waits for the card ({:.1} ms)",
                    card[7],
                    card[8] >> 20,
                    card[9] >> 20,
                    per_frame(0) / 1e6,
                    per_frame(1),
                    per_frame(2),
                    per_frame(3),
                    per_frame(4) / 1e6,
                    per_frame(5),
                    per_frame(6) / 1e3
                );
            }
            let [raw_srv, raw_uav] = crate::descriptor::host::raw_view_counts();
            tracing::info!(
                "{fps:.1} fps, {ms:.1} ms/frame ({cpu:.1} preparing: copies {copy_ms:.1} ms \
                 {copy_mb:.1} MB, textures {texture_ms:.1} ms {texture_mb:.1} MB; {gpu:.1} on the \
                 GPU; {back_ms:.1} copying back {back_mb:.1} MB), {draws:.0} draws/frame, \
                 dropped {dropped:.0} draws or dispatches ({making} being made) and \
                 {indirect:.0} indirect ({left_out:.0} of all these left out on purpose: \
                 disabled pipelines); heap buffers {picked:.1} passes {picked_ms:.1} ms;                  texture slots written so far: {placed} placed, {objects} of objects; \
                 textures picked by index: {picked_textures} uploaded so far ({picked_mb} MB), \
                 {picked_waiting} waiting, {picked_away} passed over unmapped; depth textures with                  unordered access: {du0} made, bound as depth {du1}x, cleared as depth {du2}x,                  unordered views refused {du3}x; buffer views left null as the host would refuse them: {refused}; \
                 raw view clamp (past end, shortened, sub-dword, unaligned) since start: SRV {raw_srv:?}, UAV {raw_uav:?}; \
                 binds dropped for lack of contiguous slots for fresh descriptor tables: {table_slot_drops_per_frame:.2}/frame \
                 ({table_slot_drops} direct and indirect in this interval)",
                picked_textures = crate::draw::HEAP_TEXTURES.load(Ordering::Relaxed),
                picked_mb = crate::draw::HEAP_TEXTURE_BYTES.load(Ordering::Relaxed) >> 20,
                picked_waiting = crate::draw::HEAP_TEXTURES_WAITING.load(Ordering::Relaxed),
                picked_away = crate::draw::HEAP_TEXTURES_AWAY.load(Ordering::Relaxed),
                du0 = crate::resource::DEPTH_UNORDERED[0].load(Ordering::Relaxed),
                du1 = crate::resource::DEPTH_UNORDERED[1].load(Ordering::Relaxed),
                du2 = crate::resource::DEPTH_UNORDERED[2].load(Ordering::Relaxed),
                du3 = crate::resource::DEPTH_UNORDERED[3].load(Ordering::Relaxed),
                refused = format!(
                    "{}; depth twins: {} alive, {} depth textures left without one; twin copies per frame: {twin_to_depth:.1} into depth textures, {twin_to_colour:.1} into twins; depth planes: {planes:.1} drawn from their twins per frame, {} times not given back to a twin, {} times used before the pass",
                    crate::descriptor::host::REFUSED_VIEWS.load(Ordering::Relaxed),
                    crate::resource::TWINS[0].load(Ordering::Relaxed),
                    crate::resource::TWINS[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[1].load(Ordering::Relaxed),
                    crate::resource::PLANES[2].load(Ordering::Relaxed)
                ),
                making = crate::pipeline::making(),
                placed = crate::descriptor::host::PLACED_TEXTURE_SLOTS.load(Ordering::Relaxed),
                objects = crate::descriptor::host::OBJECT_TEXTURE_SLOTS.load(Ordering::Relaxed)
            );
            let (defrag_dispatches, defrag_groups, defrag_indirect) = crate::draw::defrag_counts();
            if defrag_dispatches > 0 || defrag_indirect > 0 {
                tracing::info!(
                    dispatches = defrag_dispatches,
                    groups = defrag_groups,
                    indirect = defrag_indirect,
                    sites = victory_shader::emit::defrag_meet_sites(),
                    lds_reads = victory_shader::emit::defrag_lds_sites().0,
                    lds_writes = victory_shader::emit::defrag_lds_sites().1,
                    "mesh relocation since start"
                );
            }
            #[cfg(feature = "diagnostics")]
            {
                let put = [0, 1, 2, 3].map(|i| crate::shadow::PUT[i].swap(0, Ordering::Relaxed) as f64 / frames);
                tracing::info!(
                    "what shaders wrote put into title memory per frame (VICTORY_EXACT_BACK): {:.0} pieces in {:.0} writes, {:.1} MB; {:.0} pieces joined over gaps",
                    put[0],
                    put[1],
                    put[2] / 1e6,
                    put[3]
                );
                traffic::line(self.copy_stats_frames as f64);
                crate::copystat::log(std::mem::take(&mut self.copy_stats_frames) as f64);
                crate::pandora_tr::log();
                for (why, n) in drops.iter().take(40) {
                    tracing::info!(
                        "dropped {:.1}/frame without a host pipeline: {why}",
                        *n as f64 / frames
                    );
                }
            }
        }
        let stats = format!(" {fps:.0} fps {ms:.1} ms/frame {draws:.0} draws/frame");
        // SAFETY: WINDOW_CAPTION points to a static wide string with a NUL terminator.
        let caption = unsafe { WINDOW_CAPTION.as_wide() };
        let text = caption.iter().copied().chain(stats.encode_utf16()).chain([0]).collect();
        // Setting the text waits for the window's thread (a title thread,
        // which may not pump for a while), so a thread of ours does it and
        // presenting never waits; it takes the newest text when free.
        static PENDING: Mutex<Option<(usize, Vec<u16>)>> = Mutex::new(None);
        static SETTER: std::sync::Once = std::sync::Once::new();
        *PENDING.lock().unwrap_or_else(|e| e.into_inner()) = Some((hwnd.0 as usize, text));
        SETTER.call_once(|| {
            let _ = std::thread::Builder::new()
                .name("victory-caption".into())
                .spawn(|| {
                    loop {
                        let next = PENDING.lock().unwrap_or_else(|e| e.into_inner()).take();
                        match next {
                            // SAFETY: a window handle and a NUL-terminated text.
                            Some((hwnd, text)) => unsafe {
                                let _ = SetWindowTextW(HWND(hwnd as *mut _), PCWSTR(text.as_ptr()));
                            },
                            None => std::thread::sleep(std::time::Duration::from_millis(100)),
                        }
                    }
                });
        });
    }
}

impl Host {
    /// Shows `texture`, which is in `state` (a host state) and stays in it,
    /// as frame `frame` (saved if captures are on). `None` if nothing was
    /// shown; else, in diagnostics builds, whether the frame was black.
    #[allow(dead_code)]
    pub(crate) fn present(&self, texture: &ID3D12Resource, state: u32, frame: u64) -> Option<bool> {
        self.present_planes(texture, state, None, frame, false)
    }

    /// Shows `texture`, optionally alpha-compositing a second `overlay` plane
    /// over it (Series S two-plane presentation), and returns them to their
    /// states. Each is shown whole over the whole screen. `video` is the movie
    /// class decided at the title's Present; it travels through composer
    /// fallbacks and frame generation unchanged.
    pub(crate) fn present_planes(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        frame: u64,
        video: bool,
    ) -> Option<bool> {
        self.present_placed(texture, state, overlay, [crate::compose::Placement::WHOLE; 2], frame, video)
    }

    /// [`Host::present_planes`] with each plane's source rectangle and place
    /// on the screen (`placement`: the base plane's, the overlay's). A base
    /// plane shown whole with no overlay is copied as it is; anything else
    /// is drawn by the composer.
    pub(crate) fn present_placed(
        &self,
        texture: &ID3D12Resource,
        state: u32,
        overlay: Option<(&ID3D12Resource, u32)>,
        placement: [crate::compose::Placement; 2],
        frame: u64,
        video: bool,
    ) -> Option<bool> {
        #[cfg(feature = "diagnostics")]
        crate::pandora_engine_geo::frame(frame);
        #[cfg(feature = "diagnostics")]
        crate::pandora_engine_geo::remap_meter::frame(frame);
        // SAFETY: a live resource.
        let desc = unsafe { texture.GetDesc() };
        let base_view = crate::compose::view(&desc);
        let over = overlay.and_then(|(over, over_state)| {
            // SAFETY: a live overlay resource.
            let over_desc = unsafe { over.GetDesc() };
            Some((over, D3D12_RESOURCE_STATES(over_state as i32), crate::compose::view(&over_desc)?))
        });
        // The composer's work: the base plane's view format, and the overlay
        // if there is one (both must be views a shader can read).
        let planes = match (base_view, over) {
            (Some(base_fmt), Some(over)) => Some((base_fmt, Some(over))),
            (Some(base_fmt), None) if !placement[0].is_whole(desc.Width, desc.Height) => Some((base_fmt, None)),
            _ => None,
        };
        // A single plane in a packed float format uses an FP16 swap chain.
        let packed = (planes.is_none() && swap_format(desc.Format).is_none())
            .then(|| crate::compose::view(&desc))
            .flatten();
        // The scene's own format, with or without the interface over it: an
        // 8-bit back buffer under a 10-bit or float scene bands its gradients.
        // A scene the swap chain cannot take as it is (R9G9B9E5) still composes,
        // into half floats.
        let format = swap_format(desc.Format)
            .or((planes.is_some() || packed.is_some()).then_some(DXGI_FORMAT_R16G16B16A16_FLOAT));
        let Some(format) = format else {
            tracing::warn!(format = desc.Format.0, "cannot present this format");
            return None;
        };
        let source_size = (desc.Width as u32, desc.Height);
        let mut presentation = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let Presentation { presenter, retry } = &mut *presentation;
        if presenter.is_none() {
            *presenter = match retry.attempt(Instant::now(), || self.presenter(source_size, format))? {
                Ok(p) => Some(p),
                Err(e) => {
                    tracing::warn!(error = %e, ?source_size, format = format.0, "no swap chain");
                    return None;
                }
            };
        }
        let state_u32 = state;
        let p = presenter.as_mut()?;
        let layout = PresentLayout::for_window(p.hwnd, source_size);
        let (width, height) = layout.size;
        let single = if planes.is_none() && layout.scales(source_size) {
            match base_view {
                Some(view) => Some(view),
                None => {
                    tracing::warn!(format = desc.Format.0, "cannot scale this display plane");
                    return None;
                }
            }
        } else {
            packed
        };
        if planes.is_some() && p.composer.as_ref().is_none_or(|c| c.format() != format) {
            let made = if composer_aside_on() {
                let Some(made) = composer_aside(format) else {
                    drop(presentation);
                    return self.present_planes(texture, state_u32, None, frame, video);
                };
                made
            } else {
                crate::compose::Composer::new(self, format).map_err(|e| e.to_string())
            };
            match made {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made; showing base plane only");
                    // The mutex goes back first: the fallback present locks it again.
                    drop(presentation);
                    return self.present_planes(texture, state_u32, None, frame, video);
                }
            }
        }
        if (p.width, p.height, p.format) != (width, height, format) {
            // Presents sent ahead hold back buffers until they have run.
            settle_now(WHY_SYNC);
            crate::streamline::resizing();
            crate::streamline::fsr::resizing();
            let resized = retry.attempt(Instant::now(), || {
                // SAFETY: no back buffer is held; every submission was waited for.
                unsafe {
                    p.swap_chain
                        .ResizeBuffers(BUFFERS, width, height, format, chain_flags(p.tearing))
                }
            })?;
            match resized {
                Ok(()) => {
                    if p.format != format {
                        p.composer = None;
                    }
                    (p.width, p.height, p.format) = (width, height, format);
                    tracing::info!(
                        width,
                        height,
                        format = format.0,
                        frame,
                        "the swap chain's buffers were made again for another size or format"
                    );
                    self.log_video_memory("right after the swap chain's buffers were made again");
                }
                Err(e) => {
                    tracing::warn!(error = %e, width, height, "swap chain not resized");
                    return None;
                }
            }
        }
        if planes.is_some() && p.composer.is_none() {
            match crate::compose::Composer::new(self, format) {
                Ok(c) => p.composer = Some(c),
                Err(e) => {
                    tracing::warn!(error = %e, "two-plane composer not made after resize; showing base plane only");
                    // The mutex goes back first: the fallback present locks it again.
                    drop(presentation);
                    return self.present_planes(texture, state_u32, None, frame, video);
                }
            }
        }
        if single.is_some() && p.single.as_ref().is_none_or(|c| c.format() != format) {
            match crate::compose::Composer::single(self, format) {
                Ok(c) => p.single = Some(c),
                // The plane cannot be copied into this swap chain.
                Err(e) => {
                    tracing::warn!(error = %e, format = desc.Format.0, "cannot present this format without the compositor");
                    return None;
                }
            }
        }
        let state = D3D12_RESOURCE_STATES(state_u32 as i32);
        // SAFETY: our swap chain, list and live source texture(s).
        unsafe {
            let index = p.swap_chain.GetCurrentBackBufferIndex();
            let Ok(back) = p.swap_chain.GetBuffer::<ID3D12Resource>(index) else {
                return None;
            };
            // Sent ahead ([`late_free_present`]) unless the frame is to be
            // read back at once (a saved or listed frame): then a list of
            // its own, one whose last flight has finished or a new one.
            #[cfg(feature = "diagnostics")]
            let read_now = (crate::capture::wanted(frame) && !crate::capture::ahead()) || crate::capture::listed(frame);
            #[cfg(not(feature = "diagnostics"))]
            let read_now = false;
            #[cfg(test)]
            let read_now = read_now || present_seen::wanted();
            // A screenshot the title asked for (`crate::screenshot`) is read
            // back at once too.
            let shot = crate::screenshot::take();
            let read_now = read_now || shot.is_some();
            let slot = if late_free_present() && !read_now {
                let finished = FINISHED.load(Ordering::Acquire);
                p.ahead.iter().position(|(_, flown)| *flown <= finished).or_else(|| {
                    let list = self.new_list().ok()?;
                    list.close();
                    p.ahead.push((list, 0));
                    Some(p.ahead.len() - 1)
                })
            } else {
                None
            };
            let copy = match slot {
                Some(i) => &p.ahead[i].0,
                None => &p.copy,
            };
            copy.reset();
            copy.keep(texture);
            let list = &copy.list;
            #[cfg(feature = "diagnostics")]
            let present_meter = crate::cardmeter::begin_pass(list, crate::cardmeter::Pass::Present);
            let composed = if let Some((base_fmt, over)) = planes {
                if let Some((over, ..)) = over {
                    copy.keep(over);
                }
                if let Some(composer) = p.composer.as_mut() {
                    let mut pre = Vec::with_capacity(3);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        pre.push(transition(texture, state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                    }
                    if let Some((over, over_state, _)) = over
                        && over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                    {
                        pre.push(transition(over, over_state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                    }
                    pre.push(transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
                    crate::barstat::rb(list, &pre);
                    if layout.letterboxed {
                        layout.clear_bars(self, list, &back);
                    }
                    let compose_slot = slot.map_or(0, |i| i + 1);
                    if let Err(err) = composer.record(
                        self,
                        compose_slot,
                        list,
                        (texture, base_fmt, placement[0]),
                        over.map(|(over, _, over_fmt)| (over, over_fmt, placement[1])),
                        &back,
                        layout.content,
                    ) {
                        #[cfg(feature = "diagnostics")]
                        crate::cardmeter::end(list, present_meter);
                        copy.close();
                        drop(back);
                        // The mutex goes back first: the fallback present locks it again.
                        drop(presentation);
                        tracing::warn!(%err, "could not record display composite; presenting the base plane");
                        return self.present_planes(texture, state_u32, None, frame, video);
                    }
                    // Once for two planes, once for one plane placed.
                    static ONCE: [std::sync::atomic::AtomicBool; 2] = [const { std::sync::atomic::AtomicBool::new(false) }; 2];
                    if !ONCE[usize::from(over.is_none())].swap(true, Ordering::Relaxed) {
                        tracing::info!(
                            frame,
                            width,
                            height,
                            base_format = base_fmt.0,
                            overlay_format = over.map(|(_, _, f)| f.0),
                            ?placement,
                            "display output: compositing the planes (an overlay, or part of a plane or a place on the screen)"
                        );
                    }
                    let mut post = Vec::with_capacity(3);
                    if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                        post.push(transition(texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, state));
                    }
                    if let Some((over, over_state, _)) = over
                        && over_state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE
                    {
                        post.push(transition(over, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, over_state));
                    }
                    post.push(transition(
                        &back,
                        D3D12_RESOURCE_STATE_RENDER_TARGET,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    ));
                    crate::barstat::rb(list, &post);
                    true
                } else {
                    false
                }
            } else if let (Some(view), Some(composer)) = (single, p.single.as_mut()) {
                let mut pre = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                    pre.push(transition(texture, state, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE));
                }
                pre.push(transition(&back, D3D12_RESOURCE_STATE_PRESENT, D3D12_RESOURCE_STATE_RENDER_TARGET));
                gpu_barriers!(list, ResourceBarrier, &pre);
                if layout.letterboxed {
                    layout.clear_bars(self, list, &back);
                }
                if let Err(err) = composer.record(
                    self,
                    slot.map_or(0, |i| i + 1),
                    list,
                    (texture, view, crate::compose::Placement::WHOLE),
                    None,
                    &back,
                    layout.content,
                ) {
                    copy.close();
                    tracing::warn!(%err, format = desc.Format.0, "could not record the single-plane draw; frame not shown");
                    return None;
                }
                let mut post = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE {
                    post.push(transition(texture, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE, state));
                }
                post.push(transition(&back, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_COPY_DEST));
                gpu_barriers!(list, ResourceBarrier, &post);
                true
            } else {
                false
            };
            if !composed {
                let mut pre = Vec::with_capacity(3);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    pre.push(transition(texture, state, D3D12_RESOURCE_STATE_COPY_SOURCE));
                }
                let mut back_state = D3D12_RESOURCE_STATE_PRESENT;
                if layout.letterboxed {
                    pre.push(transition(&back, back_state, D3D12_RESOURCE_STATE_RENDER_TARGET));
                    crate::barstat::rb(list, &pre);
                    pre.clear();
                    layout.clear_bars(self, list, &back);
                    back_state = D3D12_RESOURCE_STATE_RENDER_TARGET;
                }
                pre.push(transition(
                    &back,
                    back_state,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                ));
                crate::barstat::rb(list, &pre);
                gpu_mark!(list, Ours, "present copy");
                if layout.letterboxed {
                    let location = |resource: &ID3D12Resource| D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(resource),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    };
                    gpu_command!(list, Copy, CopyTextureRegion(
                        &location(&back), layout.content.left as u32, layout.content.top as u32, 0,
                        &location(texture), None,
                    ));
                } else {
                    gpu_command!(list, Copy, CopyResource(&back, texture));
                }
            }
            // (`read_now`: asked once per frame; a `now` file landing between two asks
            // must not send a read-back of a list that was sent ahead.)
            #[cfg(feature = "diagnostics")]
            let capture = read_now
                .then(|| {
                    if composed || layout.letterboxed {
                        crate::barstat::rb(&list, &[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                        )]);
                        let res = crate::capture::read_back(&self.device, list, &back);
                        crate::barstat::rb(&list, &[transition(
                            &back,
                            D3D12_RESOURCE_STATE_COPY_SOURCE,
                            D3D12_RESOURCE_STATE_COPY_DEST,
                        )]);
                        res
                    } else {
                        crate::capture::read_back(&self.device, list, texture)
                    }
                })
                .flatten();
            // What is shown: the composed back buffer, or the texture just
            // copied into it whole.
            let shot = shot.and_then(|path| {
                let read = if composed || layout.letterboxed {
                    gpu_barriers!(list, ResourceBarrier, &[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                    )]);
                    let read = crate::screenshot::read_back(&self.device, list, &back, 0);
                    gpu_barriers!(list, ResourceBarrier, &[transition(
                        &back,
                        D3D12_RESOURCE_STATE_COPY_SOURCE,
                        D3D12_RESOURCE_STATE_COPY_DEST,
                    )]);
                    read
                } else {
                    crate::screenshot::read_back(&self.device, list, texture, 0)
                };
                if read.is_none() {
                    tracing::warn!("screenshot not taken: no read-back buffer");
                }
                read.map(|(buffer, footprint)| (path, buffer, footprint))
            });
            #[cfg(feature = "diagnostics")]
            let probe = if slot.is_some() || composed {
                None
            } else {
                crate::capture::probe(&self.device, list, texture)
            };
            #[cfg(feature = "diagnostics")]
            let watched = if composed {
                None
            } else {
                crate::popwatch::take(&self.device, list, texture)
            };
            #[cfg(test)]
            present_seen::read(&self.device, list, &back);
            p.panel.draw(self, copy, &back, (width, height), format);
            p.notice.draw(self, copy, &back, (width, height), format);
            p.advisor.draw(self, copy, &back, (width, height), format, p.notice.showing());
            p.menu.draw(self, copy, &back, (width, height), format);
            #[cfg(not(feature = "diagnostics"))]
            let _ = frame;
            if composed {
                crate::barstat::rb(list, &[transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                )]);
            } else {
                let mut post = Vec::with_capacity(2);
                if state != D3D12_RESOURCE_STATE_COPY_SOURCE {
                    post.push(transition(texture, D3D12_RESOURCE_STATE_COPY_SOURCE, state));
                }
                post.push(transition(
                    &back,
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_PRESENT,
                ));
                crate::barstat::rb(list, &post);
            }
            // Sampled-slot bitmask readback + GPU clear (once every SWEEP_EVERY frames).
            let sampled_copied = crate::sampled::on_present(self, copy, frame);
            // FSR 3 frame generation: this frame's prepare dispatch, last in
            // the list before the Present (its own descriptor heaps). `video`
            // is the class decided at this title present, not one sampled
            // again here or by the async present worker.
            crate::streamline::fsr::before_present(
                &self.device,
                &p.swap_chain,
                list,
                [width, height],
                format,
                (texture, state_u32),
                composed && overlay.is_some(),
                layout.letterboxed,
            );
            #[cfg(feature = "diagnostics")]
            crate::cardmeter::end(list, present_meter);
            copy.close();
            let (flown, packet) = match slot {
                Some(i) => {
                    let (flown, packet) = self.execute_own(copy);
                    p.ahead[i].1 = flown;
                    (flown, packet)
                }
                None => {
                    self.execute(&[copy]);
                    (0, 0)
                }
            };
            if sampled_copied {
                crate::sampled::sent(packet, frame);
            }
            #[cfg(feature = "diagnostics")]
            if let Some(taken) = watched {
                crate::popwatch::sent(taken, flown, frame);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = flown;
            // The list was run and waited for (`read_now`): the rows are there.
            if let Some((path, buffer, footprint)) = shot {
                crate::screenshot::save(path, &buffer, &footprint);
            }
            #[cfg(feature = "diagnostics")]
            if let Some((buffer, footprint)) = capture {
                if slot.is_some() {
                    crate::capture::save_after(frame, buffer, footprint, flown);
                } else {
                    crate::capture::save_read_back(frame, &buffer, &footprint);
                }
            }
            #[cfg(feature = "diagnostics")]
            crate::replay::record::present(texture, state);
            let mut showing = crate::timeline::span("the host's Present");
            // Frame generation: the frame's markers, constants and tags.
            let presenting = crate::streamline::present_begins(
                frame,
                crate::streamline::Planes {
                    base: (texture, state_u32),
                    overlay: overlay.filter(|_| composed),
                    size: [source_size.0, source_size.1],
                },
                video || layout.letterboxed,
            );
            let called = crate::streamline::present_called(&presenting);
            let interval = crate::frame::interval();
            let tearing = p.presents_tearing && interval == 0;
            #[cfg(feature = "diagnostics")]
            let trace = crate::cpu_frame::span(crate::cpu_frame::Event::Dxgi, frame, u64::from(interval));
            let shown = p.swap_chain.Present(interval, if tearing { DXGI_PRESENT_ALLOW_TEARING } else { DXGI_PRESENT(0) });
            #[cfg(feature = "diagnostics")]
            drop(trace);
            let mut retry = None;
            if shown.is_err() && tearing {
                // A white window on an RTX 5070 at 1440p (2026-11-28): presents that may tear
                // were not shown. The rest of the run presents at the next refresh.
                tracing::warn!(code = %shown, frame, "a present shown at once was refused; presenting at the next refresh for the rest of the run");
                p.presents_tearing = false;
                retry = Some(p.swap_chain.Present(0, DXGI_PRESENT(0)).0);
            } else if shown.is_err() && !p.present_refused {
                p.present_refused = true;
                tracing::warn!(code = %shown, frame, "a present was refused (logged once)");
            }
            crate::streamline::present_returned(called);
            crate::streamline::present_ends(presenting);
            crate::streamline::fsr::presented(&p.swap_chain, frame);
            showing.next("the frame meter");
            p.panel.frame(p.meter.line_due());
            p.advisor.frame();
            p.menu.frame();
            p.meter.frame(p.hwnd, shown.0, retry);
            showing.end();
            #[cfg(feature = "diagnostics")]
            let black = probe.is_some_and(|b| crate::capture::black(&b));
            #[cfg(feature = "diagnostics")]
            return Some(black);
            #[cfg(not(feature = "diagnostics"))]
            Some(false)
        }
    }

    /// Wait for the engine's flip on DXGI's available presentation slot.
    pub(crate) fn wait_for_present_slot(&self, timeout_ms: u32) -> crate::object::HRESULT {
        use windows::Win32::Foundation::WAIT_TIMEOUT;
        let mut presentation = {
            #[cfg(feature = "diagnostics")]
            let _lock = crate::cpu_frame::span(crate::cpu_frame::Event::Lock, 0, 0);
            self.presenter.lock().unwrap_or_else(|e| e.into_inner())
        };
        let Some(p) = presentation.presenter.as_mut() else { return crate::object::S_OK };
        let latency = crate::frame::latency();
        if latency != p.latency {
            // SAFETY: this live chain was created with the frame latency flag.
            if let Err(error) = unsafe { p.swap_chain.SetMaximumFrameLatency(latency) } {
                return error.code().0;
            }
            p.latency = latency;
        }
        #[cfg(feature = "diagnostics")]
        let _trace = crate::cpu_frame::span(crate::cpu_frame::Event::FlipWait, 0, 0);
        // SAFETY: the presenter owns the DXGI event throughout the wait.
        match unsafe { WaitForSingleObject(HANDLE(p.latency_event.as_raw_handle()), timeout_ms) } {
            WAIT_OBJECT_0 => crate::object::S_OK,
            WAIT_TIMEOUT => crate::object::S_FALSE,
            _ => windows::core::Error::from_thread().code().0,
        }
    }

    /// Lets the swap chain and what presents with it go, once everything
    /// sent has run (`victory upscaler-check`: before Streamline is shut
    /// down; nothing presents afterwards).
    pub(crate) fn drop_presenter(&self) {
        settle_now(WHY_SYNC);
        *self.presenter.lock().unwrap_or_else(|e| e.into_inner()) = Presentation::default();
    }

    /// DXGI's own present counters for the live swap chain (`victory
    /// upscaler-check --validate-framegen`): `GetLastPresentCount`, and
    /// `GetFrameStatistics`' present and refresh counts when DXGI has them.
    /// Through Streamline's proxy these are the native swap chain's, so they
    /// include presents frame generation made, unlike the SDK's own count.
    pub(crate) fn present_counts(&self) -> Option<(u32, Option<(u32, u32)>)> {
        let presentation = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let p = presentation.presenter.as_ref()?;
        // SAFETY: plain queries on our live swap chain.
        unsafe {
            let last = p.swap_chain.GetLastPresentCount().ok()?;
            let mut stats = DXGI_FRAME_STATISTICS::default();
            let frame = p.swap_chain.GetFrameStatistics(&mut stats).ok().map(|()| (stats.PresentCount, stats.PresentRefreshCount));
            Some((last, frame))
        }
    }

    /// Whether the window we present to is the foreground window. DLSS
    /// Frame Generation makes no frames while it is not ("DLSS-G disabled:
    /// window not focused" in Streamline's log), with status 0.
    pub(crate) fn present_window_focused(&self) -> Option<bool> {
        let presentation = self.presenter.lock().unwrap_or_else(|e| e.into_inner());
        let hwnd = presentation.presenter.as_ref()?.hwnd;
        // SAFETY: a plain query.
        Some(unsafe { GetForegroundWindow() } == hwnd)
    }

    /// The foreground window's process id and class, and ours, for the FG
    /// probe's report of where focus went.
    pub(crate) fn foreground_owner(&self) -> String {
        let ours = self.presenter.lock().unwrap_or_else(|e| e.into_inner()).presenter.as_ref().map(|p| p.hwnd);
        // SAFETY: plain queries; the buffer outlives the call.
        unsafe {
            let front = GetForegroundWindow();
            let mut pid = 0;
            GetWindowThreadProcessId(front, Some(&mut pid));
            let mut class = [0u16; 128];
            let n = GetClassNameW(front, &mut class).max(0) as usize;
            format!(
                "foreground={front:?} pid={pid} class={} ours={ours:?} our_pid={}",
                String::from_utf16_lossy(&class[..n]),
                std::process::id()
            )
        }
    }

    /// Brings the window we present to to the foreground (`victory
    /// upscaler-check --validate-framegen` only). Windows grants this only
    /// to a process allowed the foreground (started from the foreground
    /// window, or after the user's input); otherwise the taskbar button
    /// flashes and the user clicks the window. Says whether it is in front.
    pub(crate) fn focus_present_window(&self) -> Option<bool> {
        let hwnd = self.presenter.lock().unwrap_or_else(|e| e.into_inner()).presenter.as_ref()?.hwnd;
        // SAFETY: plain calls on our own live window.
        unsafe {
            if IsIconic(hwnd).as_bool() {
                let _ = ShowWindow(hwnd, SW_RESTORE);
            }
            let _ = SetForegroundWindow(hwnd);
            Some(GetForegroundWindow() == hwnd)
        }
    }

    fn presenter(
        &self,
        source_size: (u32, u32),
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Presenter> {
        let hwnd = match title_window() {
            Some(hwnd) => hwnd,
            None => window(source_size.0, source_size.1)?,
        };
        let layout = PresentLayout::for_window(hwnd, source_size);
        let (width, height) = layout.size;
        self.log_video_memory("right before the swap chain is made");
        // SAFETY: plain object creation for our window.
        unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            let tearing = tearing(&factory);
            tracing::info!(tearing, "swap chain: frames shown as soon as presented (VICTORY_TEARING=0: at the next refresh)");
            let desc = DXGI_SWAP_CHAIN_DESC1 {
                Width: width,
                Height: height,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC {
                    Count: 1,
                    Quality: 0,
                },
                BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
                BufferCount: BUFFERS,
                SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
                Flags: chain_flags(tearing).0 as u32,
                ..Default::default()
            };
            // FSR 3 frame generation (where DLSS Frame Generation does not
            // run): FidelityFX's frame interpolation swap chain.
            let fsr = crate::streamline::fsr::swap_chain(&factory, &self.device, &self.queue, hwnd, &desc);
            // With frame generation, through Streamline's factory proxy and
            // on its queue proxy: the swap chain is its proxy.
            let proxied = if fsr.is_some() { None } else { crate::streamline::swap_chain_factory(&factory) }.map(|(proxy, queue)| {
                proxy
                    .CreateSwapChainForHwnd(&queue, hwnd, &desc, None, None)
                    .and_then(|s| s.cast::<IDXGISwapChain3>())
            });
            let swap_chain = if let Some(swap_chain) = fsr { swap_chain } else { match proxied {
                Some(Ok(swap_chain)) => {
                    crate::streamline::swap_chain_made(true, None);
                    swap_chain
                }
                Some(Err(e)) => {
                    crate::streamline::swap_chain_made(false, Some(&e));
                    factory.CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?.cast::<IDXGISwapChain3>()?
                }
                // (`VICTORY_STREAMLINE_PRESENT=1`, DLSS without frame
                // generation: Streamline's proxy of it, for its present hook.)
                None => crate::streamline::present_hooked(
                    factory.CreateSwapChainForHwnd(&self.queue, hwnd, &desc, None, None)?.cast::<IDXGISwapChain3>()?,
                ),
            } };
            let latency = crate::frame::latency();
            swap_chain.SetMaximumFrameLatency(latency)?;
            let event = swap_chain.GetFrameLatencyWaitableObject();
            if event.is_invalid() {
                return Err(windows::core::Error::from(windows::Win32::Foundation::E_FAIL));
            }
            // DXGI transfers ownership of this event to its caller.
            let latency_event = OwnedHandle::from_raw_handle(event.0);
            no_alt_enter(&swap_chain, hwnd);
            let copy = self.new_list()?;
            copy.close();
            tracing::info!(width, height, ?source_size, content = ?layout.content, format = format.0, "presenting to a window");
            self.log_video_memory("right after the swap chain is made");
            Ok(Presenter {
                swap_chain,
                latency_event,
                latency,
                width,
                height,
                format,
                copy,
                ahead: Vec::new(),
                hwnd,
                meter: Meter::new(),
                composer: None,
                single: None,
                panel: panel::Panel::new(),
                notice: panel::Notice::new(),
                advisor: panel::Advisor::new(),
                menu: menu::Menu::new(),
                tearing,
                presents_tearing: tearing,
                present_refused: false,
            })
        }
    }
}

/// The system's own Alt+Enter (a switch to exclusive full screen) is not
/// taken for `hwnd`, whichever way its swap chain was made: it hangs the
/// FidelityFX frame interpolation swap chain, and Streamline wants frame
/// generation off across a windowed/full-screen change (guide, 12.0). Our
/// window procedure turns Alt+Enter into borderless full screen instead.
/// `MakeWindowAssociation` goes to the factory that made the swap chain
/// (its parent), after the swap chain exists.
fn no_alt_enter(swap_chain: &IDXGISwapChain3, hwnd: HWND) {
    // SAFETY: the live swap chain's own parent factory.
    unsafe {
        match swap_chain.GetParent::<IDXGIFactory1>() {
            Ok(parent) => {
                if let Err(e) = parent.MakeWindowAssociation(hwnd, DXGI_MWA_NO_ALT_ENTER) {
                    tracing::warn!(error = %e, "MakeWindowAssociation(NO_ALT_ENTER) failed");
                }
            }
            Err(e) => tracing::warn!(error = %e, "swap chain has no parent factory; Alt+Enter not taken from DXGI"),
        }
    }
}

/// The property our hook of the title's window procedure puts on the
/// windows the title makes (`TITLE_PROC` in `victory_hle::modules::lifecycle`).
const TITLE_HOOK: PCWSTR = w!("victory.wndproc");

/// A visible top-level window of this process, as [`title_window`] finds it.
#[derive(Clone, Copy, Debug, PartialEq)]
struct Candidate {
    hwnd: usize,
    /// Carries [`TITLE_HOOK`]: a window the title made.
    hooked: bool,
    /// Its client area is not empty.
    sized: bool,
}

/// Which of `candidates` (in z-order, topmost first) is the title's: the
/// one our hook marked, else the first with a client area. Pure, for testing.
fn pick_title_window(candidates: &[Candidate]) -> Option<usize> {
    candidates
        .iter()
        .find(|c| c.hooked)
        .or_else(|| candidates.iter().find(|c| c.sized))
        .map(|c| c.hwnd)
}

/// A visible top-level window of this process: the one the title made, if
/// it made one. Not simply the first visible one: started under a
/// pseudoconsole (from Windows Terminal, or by a process that has one), this
/// process also owns a visible `PseudoConsoleWindow` of 0x0 pixels. When
/// that one was above the title's window in z-order, the swap chain was made
/// for it, and the title's window stayed white with no frame ever shown.
fn title_window() -> Option<HWND> {
    extern "system" fn visit(hwnd: HWND, found: LPARAM) -> windows::core::BOOL {
        let mut process = 0;
        // SAFETY: a window handle from the enumeration; `found` is ours.
        unsafe {
            GetWindowThreadProcessId(hwnd, Some(&mut process));
            if process == windows::Win32::System::Threading::GetCurrentProcessId()
                && IsWindowVisible(hwnd).as_bool()
            {
                let mut area = RECT::default();
                let sized = GetClientRect(hwnd, &mut area).is_ok() && area.right > area.left && area.bottom > area.top;
                let hooked = !GetPropW(hwnd, TITLE_HOOK).0.is_null();
                (*(found.0 as *mut Vec<Candidate>)).push(Candidate { hwnd: hwnd.0 as usize, hooked, sized });
            }
        }
        true.into()
    }
    let mut found: Vec<Candidate> = Vec::new();
    // SAFETY: the callback only adds to `found`, which outlives the call.
    let _ = unsafe { EnumWindows(Some(visit), LPARAM(&raw mut found as isize)) };
    let picked = pick_title_window(&found);
    if !found.iter().any(|c| c.hooked) {
        tracing::info!(
            windows = found.len(),
            "no window of the title's among ours: presenting to the first with a client area, if any"
        );
    }
    picked.map(|hwnd| HWND(hwnd as *mut _))
}

/// Tests: what a present put into the back buffer, read back before the
/// panel, notice and menu are drawn over it.
#[cfg(test)]
mod present_seen {
    use super::*;

    type Seen = Option<(ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>;

    thread_local! {
        /// `Some` while a test's present is to be read back.
        static SEEN: std::cell::RefCell<Option<Seen>> = const { std::cell::RefCell::new(None) };
    }

    pub(super) fn wanted() -> bool {
        SEEN.with_borrow(Option::is_some)
    }

    /// Records a copy of `back` (in the copy-dest state, and left in it)
    /// into a readback buffer, if a test asked for one.
    pub(super) fn read(device: &ID3D12Device, list: &ID3D12GraphicsCommandList, back: &ID3D12Resource) {
        if !wanted() {
            return;
        }
        // SAFETY: an open list; our live back buffer in the copy-dest state;
        // outputs for its one subresource.
        let seen = unsafe {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut total = 0;
            device.GetCopyableFootprints(&back.GetDesc(), 0, 1, 0, Some(&mut footprint), None, None, Some(&mut total));
            let mut buffer: Option<ID3D12Resource> = None;
            device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES {
                        Type: D3D12_HEAP_TYPE_READBACK,
                        ..Default::default()
                    },
                    D3D12_HEAP_FLAG_NONE,
                    &D3D12_RESOURCE_DESC {
                        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                        Width: total,
                        Height: 1,
                        DepthOrArraySize: 1,
                        MipLevels: 1,
                        SampleDesc: DXGI_SAMPLE_DESC {
                            Count: 1,
                            Quality: 0,
                        },
                        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                        ..Default::default()
                    },
                    D3D12_RESOURCE_STATE_COPY_DEST,
                    None,
                    &mut buffer,
                )
                .ok()
                .and(buffer)
                .map(|buffer| {
                    list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    list.CopyTextureRegion(
                        &D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&buffer),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                        },
                        0,
                        0,
                        0,
                        &D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(back),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                        },
                        None,
                    );
                    list.ResourceBarrier(&[transition(back, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                    (buffer, footprint)
                })
        };
        SEEN.set(Some(seen));
    }

    /// [`Host::present`], and the back buffer as the present left it.
    pub(super) fn present(host: &Host, texture: &ID3D12Resource, state: u32, frame: u64) -> (Option<bool>, Seen) {
        SEEN.set(Some(None));
        let shown = host.present(texture, state, frame);
        (shown, SEEN.take().flatten())
    }
}

#[cfg(test)]
mod packed_present_tests {
    use super::*;

    #[test]
    fn client_aspect_fits_the_engine_plane() {
        let source = (2560, 1440);
        for (client, size, content, letterboxed, scales) in [
            ((2560, 1600), (2560, 1600), [0, 80, 2560, 1520], true, false),
            ((3440, 1440), (3440, 1440), [440, 0, 3000, 1440], true, false),
            ((1920, 1200), (1920, 1200), [0, 60, 1920, 1140], true, true),
            ((1920, 1080), source, [0, 0, 2560, 1440], false, false),
            ((0, 0), source, [0, 0, 2560, 1440], false, false),
        ] {
            let layout = PresentLayout::new(source, client);
            let r = layout.content;
            assert_eq!(layout.size, size);
            assert_eq!([r.left, r.top, r.right, r.bottom], content);
            assert_eq!(layout.letterboxed, letterboxed);
            assert_eq!(layout.scales(source), scales);
        }
    }

    /// A single plane in a sampleable packed RGB format no swap chain has
    /// (R11G11B10_FLOAT, R9G9B9E5_SHAREDEXP) is shown, beside an RGBA8
    /// control, across swap chain format changes. Every channel and
    /// quadrant is checked, values above one included.
    #[test]
    fn packed_float_single_planes_are_presented() {
        let Some(host) = host() else {
            eprintln!("skipping packed-float present: no D3D12 device");
            return;
        };
        // SAFETY: plain adapter queries.
        let on_warp = unsafe {
            let own = host.device.GetAdapterLuid();
            warp_adapter()
                .and_then(|a| a.GetDesc())
                .is_ok_and(|d| (d.AdapterLuid.LowPart, d.AdapterLuid.HighPart) == (own.LowPart, own.HighPart))
        };
        eprintln!("host device on {}", if on_warp { "WARP" } else { "a hardware adapter" });
        const SIDE: u32 = 320;
        const BLACK: u32 = 0;
        const RGB9E5_EXPONENT: u32 = 18 << 27;
        // Four quadrants: (0.5, 2, 4), (4, 0.5, 2), (2, 4, 0.5), and black.
        // R11G11B10 has a five-bit exponent biased by 15; its 11-bit
        // channels have six fraction bits and its 10-bit channel five.
        let r11 = |r: u32, g: u32, b: u32| (r << 6) | (g << 17) | (b << 27);
        let rgb9e5 = |r: u32, g: u32, b: u32| r | (g << 9) | (b << 18) | RGB9E5_EXPONENT;
        // The FP16 swap chain's halves, alpha one.
        let expected: [[u16; 4]; 4] = [
            [0x3800, 0x4000, 0x4400, 0x3c00],
            [0x4400, 0x3800, 0x4000, 0x3c00],
            [0x4000, 0x4400, 0x3800, 0x3c00],
            [0x0000, 0x0000, 0x0000, 0x3c00],
        ];
        let quadrant = |x, y| usize::from(x >= SIDE / 2) + 2 * usize::from(y >= SIDE / 2);
        let list = host.new_list().unwrap();
        let upload = |format, quadrants: [u32; 4]| {
            let pitch = (4 * SIDE).next_multiple_of(D3D12_TEXTURE_DATA_PITCH_ALIGNMENT);
            let (upload, data) = host.upload_buffer(u64::from(pitch * SIDE)).unwrap();
            let mut texture: Option<ID3D12Resource> = None;
            // SAFETY: a mapped upload buffer of pitch * SIDE bytes; a valid
            // single-mip texture; an open list; live resources.
            unsafe {
                for y in 0..SIDE {
                    for x in 0..SIDE {
                        data.add((y * pitch + x * 4) as usize)
                            .cast::<u32>()
                            .write_unaligned(quadrants[quadrant(x, y)]);
                    }
                }
                host.device
                    .CreateCommittedResource(
                        &D3D12_HEAP_PROPERTIES {
                            Type: D3D12_HEAP_TYPE_DEFAULT,
                            ..Default::default()
                        },
                        D3D12_HEAP_FLAG_NONE,
                        &D3D12_RESOURCE_DESC {
                            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                            Width: u64::from(SIDE),
                            Height: SIDE,
                            DepthOrArraySize: 1,
                            MipLevels: 1,
                            Format: format,
                            SampleDesc: DXGI_SAMPLE_DESC {
                                Count: 1,
                                Quality: 0,
                            },
                            // Shader-resource use is allowed (no DENY flag).
                            ..Default::default()
                        },
                        D3D12_RESOURCE_STATE_COPY_DEST,
                        None,
                        &mut texture,
                    )
                    .unwrap();
                let texture = texture.unwrap();
                list.list.CopyTextureRegion(
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&texture),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    },
                    0,
                    0,
                    0,
                    &D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&upload),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                            PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                                Offset: 0,
                                Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                    Format: format,
                                    Width: SIDE,
                                    Height: SIDE,
                                    Depth: 1,
                                    RowPitch: pitch,
                                },
                            },
                        },
                    },
                    None,
                );
                (texture, upload)
            }
        };
        let (rgba8, rgba8_upload) = upload(DXGI_FORMAT_R8G8B8A8_UNORM, [0xff00_00ff; 4]);
        let (r11g11b10, r11_upload) = upload(
            DXGI_FORMAT_R11G11B10_FLOAT,
            [r11(14, 16, 17), r11(17, 14, 16), r11(16, 17, 14), BLACK],
        );
        let (rgb9e5_plane, rgb9e5_upload) = upload(
            DXGI_FORMAT_R9G9B9E5_SHAREDEXP,
            [rgb9e5(32, 128, 256), rgb9e5(256, 32, 128), rgb9e5(128, 256, 32), BLACK],
        );
        list.close();
        host.execute(&[&list]);
        drop((rgba8_upload, r11_upload, rgb9e5_upload));

        let state = D3D12_RESOURCE_STATE_COPY_DEST.0 as u32;
        let mut checked = 0;
        for (frame, (name, texture, output_format)) in [
            ("R8G8B8A8_UNORM", &rgba8, DXGI_FORMAT_R8G8B8A8_UNORM),
            ("R11G11B10_FLOAT", &r11g11b10, DXGI_FORMAT_R16G16B16A16_FLOAT),
            ("R9G9B9E5_SHAREDEXP", &rgb9e5_plane, DXGI_FORMAT_R16G16B16A16_FLOAT),
            ("R8G8B8A8_UNORM", &rgba8, DXGI_FORMAT_R8G8B8A8_UNORM),
            ("R9G9B9E5_SHAREDEXP", &rgb9e5_plane, DXGI_FORMAT_R16G16B16A16_FLOAT),
        ]
        .into_iter()
        .enumerate()
        {
            let (shown, seen) = present_seen::present(host, texture, state, 100 + frame as u64);
            eprintln!("frame {frame} ({name}): presented {shown:?}, read back {}", seen.is_some());
            assert!(shown.is_some(), "frame {frame} ({name}) was not presented");
            let (buffer, footprint) =
                seen.unwrap_or_else(|| panic!("frame {frame} ({name}): nothing reached the back buffer"));
            let layout = footprint.Footprint;
            assert_eq!(
                (layout.Width, layout.Height, layout.Format),
                (SIDE, SIDE, output_format),
                "frame {frame} ({name}): the back buffer's size and format"
            );
            let mut pixels = Vec::with_capacity((SIDE * SIDE) as usize);
            let mut mapped = std::ptr::null_mut();
            // SAFETY: the present's list has run; the footprint gives the row
            // pitch and offset of the RGBA8 or RGBA16F image in the buffer.
            unsafe {
                buffer.Map(0, None, Some(&mut mapped)).unwrap();
                let start = mapped.cast::<u8>().add(footprint.Offset as usize);
                for y in 0..SIDE {
                    let row = start.add((y * layout.RowPitch) as usize);
                    for x in 0..SIDE as usize {
                        pixels.push(if output_format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                            row.cast::<[u16; 4]>().add(x).read_unaligned()
                        } else {
                            row.cast::<[u8; 4]>().add(x).read().map(u16::from)
                        });
                    }
                }
                buffer.Unmap(0, None);
            }
            for (i, pixel) in pixels.into_iter().enumerate() {
                let (x, y) = (i as u32 % SIDE, i as u32 / SIDE);
                let reference = if output_format == DXGI_FORMAT_R16G16B16A16_FLOAT {
                    expected[quadrant(x, y)]
                } else {
                    [255, 0, 0, 255]
                };
                assert_eq!(pixel, reference, "frame {frame} ({name}) at ({x}, {y})");
                checked += 1;
            }
        }
        eprintln!("checked {checked} RGBA8 or FP16 pixels across five swap chain frames");

        // Resize the same window around a fixed, red source. Exercise the
        // centred copy with top/bottom bars and the scaled draw with side bars.
        let hwnd = host.presenter.lock().unwrap_or_else(|e| e.into_inner()).presenter.as_ref().unwrap().hwnd;
        let mut outer = RECT::default();
        // SAFETY: the presenter's window stays live through the test.
        unsafe { GetWindowRect(hwnd, &mut outer).unwrap() };
        let (extra_w, extra_h) = (outer.right - outer.left - SIDE as i32, outer.bottom - outer.top - SIDE as i32);
        for (frame, (width, height, content)) in [
            (SIDE, 400, [0, 40, SIDE, 360]),
            (420, 360, [30, 0, 390, 360]),
        ].into_iter().enumerate() {
            // SAFETY: resize the test window without activating or moving it.
            unsafe {
                SetWindowPos(hwnd, None, 0, 0, width as i32 + extra_w, height as i32 + extra_h,
                    SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE).unwrap();
            }
            let (shown, seen) = present_seen::present(host, &rgba8, state, 105 + frame as u64);
            assert!(shown.is_some());
            let (buffer, footprint) = seen.unwrap();
            let rows = footprint.Footprint;
            assert_eq!((rows.Width, rows.Height, rows.Format), (width, height, DXGI_FORMAT_R8G8B8A8_UNORM));
            let [left, top, right, bottom] = content;
            let mut mapped = std::ptr::null_mut();
            // SAFETY: the present's list has run and the footprint describes
            // the mapped RGBA8 pixels.
            unsafe {
                buffer.Map(0, None, Some(&mut mapped)).unwrap();
                let start = mapped.cast::<u8>().add(footprint.Offset as usize);
                for y in 0..height {
                    let row = start.add((y * rows.RowPitch) as usize).cast::<[u8; 4]>();
                    for x in 0..width {
                        let red = (left..right).contains(&x) && (top..bottom).contains(&y);
                        assert_eq!(row.add(x as usize).read(), [if red { 255 } else { 0 }, 0, 0, 255], "at ({x}, {y})");
                    }
                }
                buffer.Unmap(0, None);
            }
        }
    }
}

#[cfg(test)]
mod title_window_tests {
    use super::{Candidate, pick_title_window};

    fn window(hwnd: usize, hooked: bool, sized: bool) -> Candidate {
        Candidate { hwnd, hooked, sized }
    }

    /// A pseudoconsole's 0x0 window above the title's in z-order.
    #[test]
    fn the_titles_window_wins_over_a_pseudo_console_above_it() {
        let found = [window(1, false, false), window(2, true, true)];
        assert_eq!(pick_title_window(&found), Some(2));
    }

    #[test]
    fn the_titles_window_counts_even_while_its_client_area_is_empty() {
        let found = [window(1, false, true), window(2, true, false)];
        assert_eq!(pick_title_window(&found), Some(2));
    }

    #[test]
    fn without_one_of_the_titles_the_first_with_a_client_area() {
        let found = [window(1, false, false), window(2, false, true), window(3, false, true)];
        assert_eq!(pick_title_window(&found), Some(2));
    }

    #[test]
    fn a_pseudo_console_alone_is_no_window_to_present_to() {
        assert_eq!(pick_title_window(&[window(1, false, false)]), None);
        assert_eq!(pick_title_window(&[]), None);
    }
}

/// `state` without the bits the host texture's flags forbid: the console
/// lets the title name states its own resources allow (unordered access on
/// a depth target, whose host copy cannot have both).
pub(crate) fn legal_state(texture: &ID3D12Resource, state: u32) -> u32 {
    // SAFETY: a plain query.
    legal_for(unsafe { texture.GetDesc() }.Flags.0 as u32, state)
}

fn transition_tr(list: &ID3D12GraphicsCommandList, copy: &crate::resource::HostTexture, before: u32, after: u32) {
    if before != after {
        // SAFETY: open direct list. The tracker keeps both the resource and its heap.
        unsafe {
            crate::barstat::rb(list, &[transition(
                &copy.texture, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(after as i32),
            )]);
        }
    }
}

/// [`legal_state`] for a texture with resource flags `flags`.
pub(crate) fn legal_for(flags: u32, state: u32) -> u32 {
    // (flag, set or clear forbids, state bits): render target, unordered
    // access, depth, denied shader resource.
    const FORBIDDEN: [(u32, bool, u32); 4] = [
        (0x1, false, 0x4),
        (0x4, false, 0x8),
        (0x2, false, 0x10 | 0x20),
        (0x8, true, 0x40 | 0x80),
    ];
    FORBIDDEN
        .iter()
        .filter(|&&(flag, deny, _)| (flags & flag != 0) == deny)
        .fold(state, |s, &(_, _, bits)| s & !bits)
}

impl Host {
    /// The card's memory as the system accounts it to this process, in
    /// bytes: the budget and the use of the card's own memory, then of the
    /// PC's memory shared with the card (where the system moves what does
    /// not fit on the card).
    /// How long between sweeps made behind flights ([`late_free_present`]).
    /// Each settles everything in the air first, and that frame took 36 to
    /// 82 ms instead of ~31 on an RTX 5070 Ti: at every 1.5 s, the 0.7
    /// frames a second over 50 ms that made the prison stutter; without
    /// sweeps, none. So while memory is not pressed they come every
    /// `VICTORY_SWEEP_EVERY_MS` (15,000 by default; 1,500 as before), and
    /// every 1.5 s while it is: the PC's memory under the residency
    /// thresholds ([`crate::residency::pressured`]) or the card's use (less
    /// the texture pool's free part) at the line textures are made up to
    /// ([`crate::resource::room_line`]): textures are held back for room
    /// then, and the sweep is what lets idle ones go (at 97% of the budget
    /// instead, ~150,000 slots were held back a 5 s line for a minute of the
    /// cutscene). Looked at twice a second.
    fn sweep_every_ms(&self) -> u64 {
        const PRESSED_MS: u64 = 1500;
        static EVERY: OnceLock<u64> = OnceLock::new();
        let every = *EVERY.get_or_init(|| {
            std::env::var("VICTORY_SWEEP_EVERY_MS").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(15_000)
        });
        if every <= PRESSED_MS {
            return every;
        }
        static LOOKED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        static PRESSED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(true);
        let now = now_ms();
        if now >= LOOKED.load(Ordering::Relaxed) + 500 {
            LOOKED.store(now, Ordering::Relaxed);
            crate::residency::refresh();
            // The card past the line textures are made up to: textures are
            // held back for room, and it is the sweep that lets idle ones go.
            // Asked as the texture pass asks it (`crate::resource::room`,
            // with what is kept for render targets and buffer copies): by
            // the card's use alone it said "not pressed" for seconds at a
            // time while every pass held new textures back (a cutscene:
            // thousands of slots a second held, served up to 32 s after
            // their write, sweeps every 15 s meanwhile).
            // `VICTORY_SWEEP_PRESS_BY_ROOM=0`: by the use alone, as before.
            static BY_ROOM: OnceLock<bool> = OnceLock::new();
            let by_room = *BY_ROOM.get_or_init(|| std::env::var_os("VICTORY_SWEEP_PRESS_BY_ROOM").is_none_or(|v| v != "0"));
            let memory = self.video_memory();
            let card = if by_room {
                !crate::resource::room(memory)
            } else {
                memory.is_none_or(|[budget, used, ..]| {
                    used.saturating_sub(crate::pool::texture_room()) >= crate::resource::room_line(budget)
                })
            };
            let pressed = crate::residency::pressured() || card;
            if PRESSED.swap(pressed, Ordering::Relaxed) != pressed {
                tracing::info!(pressed, every_ms = if pressed { PRESSED_MS } else { every }, "sweeps behind flights");
            }
        }
        if PRESSED.load(Ordering::Relaxed) { PRESSED_MS } else { every }
    }

    pub(crate) fn video_memory(&self) -> Option<[u64; 4]> {
        let _span = crate::timeline::span("DXGI: QueryVideoMemoryInfo");
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        // The card's budget moved by 256 MB or more since the last look:
        // said at once, with what was in use at the last look, so the log
        // has the moment. (It fell from 11,242 MB to some 10,300 MB with
        // the first world frame in runs 179 to 185, and the memory line,
        // seconds later, was the first to show it. We reserve nothing
        // and make the swap chain once, at the start.)
        static LAST: [std::sync::atomic::AtomicU64; 3] = [const { std::sync::atomic::AtomicU64::new(0) }; 3];
        let now = [own.Budget, own.CurrentUsage, shared.CurrentUsage];
        let last = [0, 1, 2].map(|i| LAST[i].swap(now[i], Ordering::Relaxed));
        if last[0] != 0 && last[0].abs_diff(own.Budget) >= (256u64 << 20) {
            tracing::info!(
                "the system changed the budget of the card's memory from {} MB to {} MB (frame {}); at the last look {} MB of the card's and {} MB of the PC's shared memory were in use",
                last[0] >> 20,
                own.Budget >> 20,
                crate::frame::current(),
                last[1] >> 20,
                last[2] >> 20
            );
            self.log_video_memory("right after that change");
        }
        // (`VICTORY_VRAM_BUDGET_MB`: no more than that is taken as the budget)
        let budget = vram_budget_cap().map_or(own.Budget, |cap| own.Budget.min(cap));
        Some([budget, own.CurrentUsage, shared.Budget, shared.CurrentUsage])
    }

    /// Both of the system's memory groups for this process, in bytes: for
    /// the card's own memory and then for the PC's memory shared with the
    /// card, the budget, the use, what could still be reserved and what
    /// is reserved (the layer reserves none).
    pub(crate) fn video_memory_groups(&self) -> Option<[[u64; 4]; 2]> {
        let adapter = self.adapter.as_ref()?;
        let mut own = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        let mut shared = DXGI_QUERY_VIDEO_MEMORY_INFO::default();
        // SAFETY: plain queries that fill our structures.
        unsafe {
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &mut own)
                .ok()?;
            adapter
                .QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &mut shared)
                .ok()?;
        }
        let all = |m: &DXGI_QUERY_VIDEO_MEMORY_INFO| {
            [m.Budget, m.CurrentUsage, m.AvailableForReservation, m.CurrentReservation]
        };
        Some([all(&own), all(&shared)])
    }

    /// Logs [`Self::video_memory_groups`], with `when` it is said.
    pub(crate) fn log_video_memory(&self, when: &str) {
        let Some([own, shared]) = self.video_memory_groups() else {
            return;
        };
        tracing::info!(
            "video memory as the system counts it, {}: the card's own: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved; the PC's shared with the card: budget {} MB, in use {} MB, {} MB could still be reserved, {} MB reserved (the layer reserves none)",
            when,
            own[0] >> 20,
            own[1] >> 20,
            own[2] >> 20,
            own[3] >> 20,
            shared[0] >> 20,
            shared[1] >> 20,
            shared[2] >> 20,
            shared[3] >> 20
        );
    }

    /// A buffer to fetch `total` bytes into: the usual size (16 MiB steps)
    /// while the PC has room, smaller ones when host memory pressure
    /// is on or the system turns it down, and one more try of the
    /// least after a moment (the card retires what it holds meanwhile).
    /// `None` only when not even the least fits: the caller skips the fetch
    /// (`crate::fetchmem::skipped`). The buffer, its mapping and its size.
    fn fetch_buffer(&self, total: u64) -> Option<(ID3D12Resource, usize, u64)> {
        crate::fetchmem::buffer(
            total,
            crate::residency::pressured(),
            |size| self.shared_buffer(size),
            || std::thread::sleep(std::time::Duration::from_millis(5)),
        )
        .map(|((buffer, data), size)| (buffer, data as usize, size))
    }

    /// A buffer in system memory that the CPU maps (write-back, so reading
    /// it is fast too) and shaders read and write: for host copies of title
    /// memory that shaders write, which upload memory cannot be. Starts in
    /// the common state (buffers move out of it implicitly).
    pub(crate) fn shared_buffer(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (one made ahead, if it is of that size and one is in store: `crate::ahead`)
        if size == crate::ahead::SIZE
            && let Some(made) = crate::ahead::shared()
        {
            return Some(made);
        }
        self.shared_buffer_now(size)
    }

    /// [`Host::shared_buffer`], made now.
    pub(crate) fn shared_buffer_now(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        // (cut from a block, if it is small enough: `crate::pool::cpu_buffer`)
        if let Some(cut) = crate::pool::cpu_buffer(&self.device, crate::pool::CpuBuffer::Shared, size) {
            return Some(cut);
        }
        self.shared_buffer_own(size)
    }

    /// [`Host::shared_buffer_now`] as an allocation of its own.
    pub(crate) fn shared_buffer_own(&self, size: u64) -> Option<(ID3D12Resource, *mut u8)> {
        MADE[2].fetch_add(1, Ordering::Relaxed);
        MADE[3].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_CUSTOM,
            CPUPageProperty: D3D12_CPU_PAGE_PROPERTY_WRITE_BACK,
            MemoryPoolPreference: D3D12_MEMORY_POOL_L0,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    buffer_not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    buffer_resident(&self.device, b)?;
                    buffer_mapped(&self.device)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        #[cfg(feature = "diagnostics")]
        if made.is_ok()
            && let Some(b) = &buffer
        {
            crate::procmem::pandora_owners::buffer(b, crate::procmem::pandora_owners::GpuOwner::SharedBuffers, size);
            crate::book::made(b, || "a shared buffer".into());
        }
        match made {
            Ok(()) => Some((buffer?, data.cast())),
            Err(e) => {
                tracing::warn!(error = %e, size, "no shared buffer");
                None
            }
        }
    }

    /// Whether buffers can lie in the card's memory and be mapped by the CPU
    /// (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, and a system and driver
    /// that offer it); logged once.
    pub(crate) fn mapped_card_memory(&self) -> bool {
        static THERE: OnceLock<bool> = OnceLock::new();
        *THERE.get_or_init(|| {
            let supported = crate::adapter::gpu_upload_heap_supported(&self.device);
            tracing::info!(supported, "card memory the CPU maps");
            supported
        })
    }

    /// One buffer spans the GPU_UPLOAD heap. Overlapping views of the title
    /// reservation share this resource and use offsets from the same base.
    pub(crate) fn unified_buffer(&self, size: u64, steer_h2_cpu: Option<usize>) -> Option<(ID3D12Heap, ID3D12Resource, *mut u8)> {
        let gpu_upload = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_GPU_UPLOAD, ..Default::default() };
        self.mapped_heap_buffer(size, gpu_upload, |map| match steer_h2_cpu {
            Some(high) => crate::pandora_unified::steer_h2_mapping(high, map),
            None => map(),
        })
    }

    /// [`Host::unified_buffer`] in a fresh heap of `properties`. `steer`
    /// runs the creation and mapping, for example inside a CPU address window.
    pub(crate) fn mapped_heap_buffer(
        &self,
        size: u64,
        properties: D3D12_HEAP_PROPERTIES,
        steer: impl FnOnce(&mut dyn FnMut() -> windows::core::Result<*mut std::ffi::c_void>)
            -> windows::core::Result<*mut std::ffi::c_void>,
    ) -> Option<(ID3D12Heap, ID3D12Resource, *mut u8)> {
        let heap_desc = D3D12_HEAP_DESC {
            SizeInBytes: size,
            Properties: D3D12_HEAP_PROPERTIES { CreationNodeMask: 1, VisibleNodeMask: 1, ..properties },
            Alignment: 0,
            Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS | buffer_not_resident(),
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut heap: Option<ID3D12Heap> = None;
        const HEAP_OWNER: windows::core::GUID = windows::core::GUID::from_u128(0xa593f6d6_3d43_4278_b570_5f9e94847519);
        // SAFETY: valid heap and buffer descriptions, and the heap is made
        // resident before the mapped resource can be handed to the title.
        let mut map = || unsafe {
            self.device.CreateHeap(&heap_desc, &mut heap)?;
            let heap = heap.as_ref().ok_or_else(windows::core::Error::empty)?;
            self.device.CreatePlacedResource(heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut buffer)?;
            let buffer = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
            // Placed resources do not keep their heaps alive themselves.
            buffer.SetPrivateDataInterface(&HEAP_OWNER, heap)?;
            buffer_resident(&self.device, heap)?;
            hot(&self.device, heap);
            buffer_mapped(&self.device)?;
            let mut data = std::ptr::null_mut();
            buffer.Map(0, Some(&D3D12_RANGE::default()), Some(&mut data))?;
            Ok(data)
        };
        let result = steer(&mut map);
        match result {
            Ok(data) => Some((heap?, buffer?, data.cast())),
            Err(error) => {
                tracing::debug!(%error, size, heap = properties.Type.0, "mapped placed buffer unavailable");
                None
            }
        }
    }

    /// A buffer in the card's own memory that the CPU maps, shaders read and
    /// (with `written`) may write. The CPU should only write it: a read of the
    /// mapping crosses the bus a few bytes at a time.
    pub(crate) fn mapped_card_buffer(&self, size: u64, written: bool) -> Option<(ID3D12Resource, *mut u8)> {
        if !self.mapped_card_memory() {
            return None;
        }
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_GPU_UPLOAD,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: if written {
                D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
            } else {
                D3D12_RESOURCE_FLAG_NONE
            },
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: plain creation and mapping of a CPU-visible buffer.
        let made = unsafe {
            self.device
                .CreateCommittedResource(
                    &heap,
                    buffer_not_resident(),
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut buffer,
                )
                .and_then(|()| {
                    let b = buffer.as_ref().ok_or_else(windows::core::Error::empty)?;
                    buffer_resident(&self.device, b)?;
                    hot(&self.device, b);
                    buffer_mapped(&self.device)?;
                    b.Map(0, None, Some(&mut data))
                })
        };
        match made {
            Ok(()) => {
                let b = buffer?;
                #[cfg(feature = "diagnostics")]
                crate::procmem::pandora_owners::buffer(&b, crate::procmem::pandora_owners::GpuOwner::BarBuffers, size);
                Some((b, data.cast()))
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no buffer in card memory the CPU maps");
                None
            }
        }
    }

    /// Non-blocking check of the fence for this packet.
    pub(crate) fn fence_reached(&self, value: u64) -> bool {
        value == 0 || pandora_async_compute::completion(self, value).is_none_or(|point| {
            // SAFETY: the completion point retains its queue fence.
            fence_reached(unsafe { point.fence.GetCompletedValue() }, point.value)
        })
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn outstanding_record_reader(&self) -> Option<(u64, u64)> {
        let submitted = *self.submitted.try_lock().ok()?;
        let completed = pandora_async_compute::completed_flights(self);
        (completed < submitted).then_some((submitted, completed))
    }

    /// A device-local buffer shaders may write (unordered access) and indirect
    /// execution may read, starting in the common state.
    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn uav_buffer(&self, size: u64) -> Option<ID3D12Resource> {
        // (one made ahead, if title buffers already want card copies and one is in store)
        if size == crate::ahead::SIZE
            && let Some(made) = crate::ahead::card_if_ready()
        {
            return Some(made);
        }
        self.uav_buffer_now(size)
    }

    /// [`Host::uav_buffer`], made now.
    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn uav_buffer_now(&self, size: u64) -> Option<ID3D12Resource> {
        MADE[4].fetch_add(1, Ordering::Relaxed);
        MADE[5].fetch_add(size, Ordering::Relaxed);
        let heap = D3D12_HEAP_PROPERTIES {
            Type: D3D12_HEAP_TYPE_DEFAULT,
            ..Default::default()
        };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size.max(1),
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC {
                Count: 1,
                Quality: 0,
            },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain creation of a device-local buffer.
        let made = unsafe {
            self.device.CreateCommittedResource(
                &heap,
                buffer_not_resident(),
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut buffer,
            )
        };
        #[cfg(feature = "diagnostics")]
        if let Some(b) = &buffer {
            crate::book::made(b, || "an unordered access buffer".into());
            let caller = std::panic::Location::caller();
            name(b, || format!("unordered access buffer {size:#x} at {}:{}", caller.file(), caller.line()));
        }
        let made = made.and_then(|()| match &buffer {
            Some(b) if wait_resident_buffers() => resident_soon(&self.device, b, true),
            _ => buffer_mapped(&self.device),
        });
        if made.is_ok()
            && let Some(b) = &buffer
        {
            hot(&self.device, b);
        }
        match made {
            Ok(()) => {
                #[cfg(feature = "diagnostics")]
                if let Some(b) = &buffer {
                    crate::procmem::pandora_owners::buffer(b, crate::procmem::pandora_owners::GpuOwner::LocalBuffers, size);
                }
                buffer
            }
            Err(e) => {
                tracing::warn!(error = %e, size, "no unordered-access buffer");
                None
            }
        }
    }
}

/// For adapters without device-removed data (the software one): the last
/// commands each list of the failed submission noted (diagnostics, with
/// `VICTORY_D3D12_DRED`).
fn last_notes(runs: &[&HostList]) -> String {
    #[cfg(feature = "diagnostics")]
    {
        let mut text = String::new();
        for (i, r) in runs.iter().enumerate() {
            let notes = r.notes.lock().unwrap_or_else(|e| e.into_inner());
            for (n, _) in notes.iter().rev().take(6).rev() {
                text.push_str(&format!("; list {i} of {}, of its {}: {n}", runs.len(), notes.len()));
            }
        }
        text
    }
    #[cfg(not(feature = "diagnostics"))]
    {
        let _ = runs;
        String::new()
    }
}

/// Where the faulting address `va` lies against a range `(start, bytes)` a
/// command reads (diagnostics).
#[cfg(feature = "diagnostics")]
fn fault_in(va: u64, (start, bytes): (u64, u64)) -> String {
    let end = start + bytes;
    if va < start {
        format!(" (fault {:#x} below its source)", start - va)
    } else if va < end {
        format!(" (fault at source +{:#x})", va - start)
    } else {
        format!(" (fault {:#x} past its source's end)", va - end)
    }
}

/// The commands that may have been running where a list stopped at
/// command `done`: those between the barriers around it (work between
/// barriers overlaps on the GPU), by kind, and what the markers just
/// before them say (`HostList::note_op`: diagnostics builds with
/// device-removed data on).
/// For a list that stopped at command `done`: what the indirect executions
/// there ran, from the one before it to the next barrier (four at most), and
/// what the heap slots their user data names hold now.
#[cfg(feature = "diagnostics")]
fn indirects_around(history: &[D3D12_AUTO_BREADCRUMB_OP], done: usize, all: &indirects::Shared) -> String {
    let indirect = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_EXECUTEINDIRECT;
    let all = all.lock().unwrap_or_else(|e| e.into_inner());
    let mut text = String::new();
    let mut shown = 0;
    let mesh = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_DISPATCHMESH;
    for (at, op) in history.iter().enumerate().skip(done.saturating_sub(1)) {
        if shown == 4 || (at > done && *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER) {
            break;
        }
        if !indirect(op) && !mesh(op) {
            continue;
        }
        shown += 1;
        let direct = mesh(op);
        let nth = if direct { indirects::before(history, at, mesh) } else { indirects::before(history, at, indirect) };
        let Some((what, words)) = all.nth(nth, direct) else {
            continue;
        };
        text.push_str(&format!("; command {at} ran {what}"));
        for (word, slot, what) in crate::descriptor::host::describe_slots(words) {
            text.push_str(&format!(", word {word} slot {slot}: {what}"));
        }
    }
    text
}

fn in_flight(history: &[D3D12_AUTO_BREADCRUMB_OP], markers: &[(u32, String)], done: usize) -> String {
    let barrier = |op: &D3D12_AUTO_BREADCRUMB_OP| *op == D3D12_AUTO_BREADCRUMB_OP_RESOURCEBARRIER;
    let from = history[..done].iter().rposition(barrier).map_or(0, |b| b + 1);
    let to = history[done..]
        .iter()
        .position(barrier)
        .map_or(history.len(), |b| (done + b).max(done + 1));
    let mut text = format!(", commands {from}..{to} between its barriers:");
    let mut shown = 0;
    // From just before the command the GPU had not finished: the first
    // twelve after the barrier named draws long done when a list of 79
    // mesh draws stopped at its 45th (run 41).
    for i in from.max(done.saturating_sub(4))..to {
        let op = history[i];
        if op == D3D12_AUTO_BREADCRUMB_OP_SETMARKER || shown == 12 {
            continue;
        }
        shown += 1;
        let marker = i
            .checked_sub(1)
            .filter(|&m| history[m] == D3D12_AUTO_BREADCRUMB_OP_SETMARKER)
            .and_then(|m| markers.iter().find(|(at, _)| *at as usize == m))
            .map_or("no marker", |(_, s)| s.as_str());
        text.push_str(&format!("; command {i} (op {}): {marker}", op.0));
    }
    text
}

struct DefragCounter {
    gpu: ID3D12Resource,
    upload: ID3D12Resource,
    readback: ID3D12Resource,
    va: u64,
    /// The zeroing copy has been recorded on some list.
    armed: bool,
}

static DEFRAG_COUNTER: Mutex<Option<DefragCounter>> = Mutex::new(None);

fn defrag_buffer(
    device: &ID3D12Device,
    kind: D3D12_HEAP_TYPE,
    flags: D3D12_RESOURCE_FLAGS,
    state: D3D12_RESOURCE_STATES,
) -> windows::core::Result<ID3D12Resource> {
    let mut made: Option<ID3D12Resource> = None;
    // SAFETY: a 16-byte buffer. The caller keeps it.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                Width: 16,
                Height: 1,
                DepthOrArraySize: 1,
                MipLevels: 1,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                Flags: flags,
                ..Default::default()
            },
            state,
            None,
            &mut made,
        )?;
    }
    made.ok_or_else(windows::core::Error::empty)
}

/// 人脸重定位会合计数的 GPU 缓冲区；第一次绑定前先在当前列表里清零。
/// The face-relocation counter buffer. The first list to bind it copies zeros
/// in before the dispatch, on that same list.
pub(crate) fn bind_defrag_counter(list: &ID3D12GraphicsCommandList) -> Option<u64> {
    let host = host()?;
    let mut slot = DEFRAG_COUNTER.lock().unwrap_or_else(|e| e.into_inner());
    if slot.is_none() {
        let gpu = defrag_buffer(
            &host.device,
            D3D12_HEAP_TYPE_DEFAULT,
            D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .ok()?;
        let upload = defrag_buffer(
            &host.device,
            D3D12_HEAP_TYPE_UPLOAD,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_GENERIC_READ,
        )
        .ok()?;
        let readback = defrag_buffer(
            &host.device,
            D3D12_HEAP_TYPE_READBACK,
            D3D12_RESOURCE_FLAG_NONE,
            D3D12_RESOURCE_STATE_COPY_DEST,
        )
        .ok()?;
        // SAFETY: the upload mapping covers the 16 bytes just created.
        unsafe {
            let mut data = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut data)).ok()?;
            std::ptr::write_bytes(data, 0, 16);
            upload.Unmap(0, None);
        }
        let va = unsafe { gpu.GetGPUVirtualAddress() };
        *slot = Some(DefragCounter { gpu, upload, readback, va, armed: false });
    }
    let counter = slot.as_mut()?;
    if !counter.armed {
        // SAFETY: the list is open and records this before the dispatch that adds.
        unsafe {
            list.CopyBufferRegion(&counter.gpu, 0, &counter.upload, 0, 16);
            crate::barstat::rb(list, &[transition(
                &counter.gpu,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
        }
        counter.armed = true;
    }
    Some(counter.va)
}

/// Reads the face-relocation counters after the queue has finished what it
/// already submitted, and logs them with the host's dispatch counts.
pub fn log_defrag_counters() {
    let (dispatches, groups, indirect) = crate::draw::defrag_counts();
    let sites = victory_shader::emit::defrag_meet_sites();
    let (lds_reads, lds_writes) = victory_shader::emit::defrag_lds_sites();
    let Some(host) = host() else {
        tracing::info!(
            dispatches,
            groups,
            indirect,
            sites,
            lds_reads,
            lds_writes,
            "mesh relocation counters, no device to read the waits"
        );
        return;
    };
    let read = host.read_defrag_counters();
    let (meetings, polls, atomics) = read.unwrap_or((0, 0, 0));
    let per_group = if groups == 0 { 0.0 } else { meetings as f64 / groups as f64 };
    let per_meet = if meetings == 0 { 0.0 } else { polls as f64 / meetings as f64 };
    tracing::info!(
        dispatches,
        groups,
        indirect,
        sites,
        lds_reads,
        lds_writes,
        meetings,
        wait_iterations = polls,
        wait_atomics = atomics,
        meetings_per_group = format!("{per_group:.2}"),
        iterations_per_meeting = format!("{per_meet:.2}"),
        "mesh relocation counters"
    );
}

impl Host {
    fn read_defrag_counters(&self) -> Option<(u64, u64, u64)> {
        let slot = DEFRAG_COUNTER.lock().unwrap_or_else(|e| e.into_inner());
        let counter = slot.as_ref()?;
        if !counter.armed {
            return Some((0, 0, 0));
        }
        // SAFETY: objects this process owns. The fence waits for the copy.
        unsafe {
            let allocator: ID3D12CommandAllocator = self
                .device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .ok()?;
            let list: ID3D12GraphicsCommandList = self
                .device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .ok()?;
            crate::barstat::rb(&list, &[transition(
                &counter.gpu,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            list.CopyBufferRegion(&counter.readback, 0, &counter.gpu, 0, 16);
            list.Close().ok()?;
            gpu_execute!(self.queue, &[Some(list.cast().ok()?)]);
            let fence: ID3D12Fence = self.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            self.queue.Signal(&fence, 1).ok()?;
            if fence.GetCompletedValue() < 1 {
                let event = CreateEventW(None, false, false, None).ok()?;
                fence.SetEventOnCompletion(1, event).ok()?;
                WaitForSingleObject(event, INFINITE);
            }
            let mut data = std::ptr::null_mut();
            counter.readback.Map(0, None, Some(&mut data)).ok()?;
            let words = std::slice::from_raw_parts(data as *const u32, 4);
            let out = (u64::from(words[0]), u64::from(words[1]), u64::from(words[2]));
            counter.readback.Unmap(0, None);
            Some(out)
        }
    }
}

pub(crate) fn transition(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Every translated shader indexes the descriptor heaps directly (Shader
/// Model 6.6). Windows 10's own Direct3D 12 refuses those root signature
/// flags ("Unsupported bit-flag set (root signature flags c00)"): no pipeline
/// could be made, and the title failed a few seconds later with nothing said
/// of why (RTX 2080 Ti and RTX 2070 reports, Windows 10, 2026-11-27). Said
/// plainly here, and the process ends.
fn require_direct_heaps(device: &ID3D12Device) {
    let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
    // SAFETY: the feature query writes the structure of the given size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32)
    };
    let model_ok = asked.is_ok() && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
    let root_ok = root_with_direct_heaps(device);
    if model_ok && root_ok {
        return;
    }
    let text = format!(
        "Error: this PC's Direct3D 12 cannot run the translated shaders: they need Shader Model 6.6 with directly indexed descriptor heaps (highest shader model here {:#x}; such a root signature was {}). Windows 10's built-in Direct3D 12 does not have it, Windows 11 does; a current graphics driver is needed too.",
        model.HighestShaderModel.0,
        if root_ok { "made" } else { "refused" }
    );
    tracing::error!("{text}");
    println!("{text}");
    std::process::exit(3);
}

fn root_with_direct_heaps(device: &ID3D12Device) -> bool {
    let desc = D3D12_VERSIONED_ROOT_SIGNATURE_DESC {
        Version: D3D_ROOT_SIGNATURE_VERSION_1_1,
        Anonymous: D3D12_VERSIONED_ROOT_SIGNATURE_DESC_0 {
            Desc_1_1: D3D12_ROOT_SIGNATURE_DESC1 {
                Flags: D3D12_ROOT_SIGNATURE_FLAG_CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED
                    | D3D12_ROOT_SIGNATURE_FLAG_SAMPLER_HEAP_DIRECTLY_INDEXED,
                ..Default::default()
            },
        },
    };
    // SAFETY: the description lives through the calls; the blob is read in
    // full before it is released.
    unsafe {
        let mut blob: Option<windows::Win32::Graphics::Direct3D::ID3DBlob> = None;
        if D3D12SerializeVersionedRootSignature(&desc, &mut blob, None).is_err() {
            return false;
        }
        let Some(blob) = blob else { return false };
        let bytes = std::slice::from_raw_parts(blob.GetBufferPointer().cast::<u8>(), blob.GetBufferSize());
        device.CreateRootSignature::<ID3D12RootSignature>(0, bytes).is_ok()
    }
}

/// A window of the given client size, owned by its own message thread.
fn window(width: u32, height: u32) -> windows::core::Result<HWND> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("victory-window".into())
        .spawn(move || {
            let made = make_window(width, height);
            let ok = made.is_ok();
            let _ = sender.send(made.map(|h| h.0 as usize));
            if ok {
                pump();
            }
        })
        .map_err(|_| windows::core::Error::empty())?;
    let hwnd = receiver
        .recv()
        .map_err(|_| windows::core::Error::empty())??;
    Ok(HWND(hwnd as *mut _))
}

extern "system" fn window_proc(
    hwnd: HWND,
    message: u32,
    wparam: WPARAM,
    lparam: LPARAM,
) -> LRESULT {
    // SAFETY: the default handling for our window.
    unsafe { DefWindowProcW(hwnd, message, wparam, lparam) }
}

const WINDOW_CAPTION: PCWSTR = w!("Americas | Pandora");

fn make_window(width: u32, height: u32) -> windows::core::Result<HWND> {
    const CLASS: PCWSTR = w!("VIctory");
    // SAFETY: registers our class once and creates a window of it.
    unsafe {
        let instance = GetModuleHandleW(None)?;
        let class = WNDCLASSEXW {
            cbSize: size_of::<WNDCLASSEXW>() as u32,
            lpfnWndProc: Some(window_proc),
            hInstance: instance.into(),
            lpszClassName: CLASS,
            hCursor: LoadCursorW(None, IDC_ARROW)?,
            ..Default::default()
        };
        RegisterClassExW(&class);
        let mut rect = RECT {
            left: 0,
            top: 0,
            right: width as i32,
            bottom: height as i32,
        };
        AdjustWindowRect(&mut rect, WS_OVERLAPPEDWINDOW, false)?;
        // `VICTORY_WINDOW_OFFSCREEN=1` (background test runs): off every
        // screen, no taskbar button, never activated, as the title's window
        // (`victory_hle`'s lifecycle module).
        let off = std::env::var_os("VICTORY_WINDOW_OFFSCREEN").is_some_and(|v| v == "1");
        let (ex, at) = if off {
            (WS_EX_TOOLWINDOW | WS_EX_NOACTIVATE, -32000)
        } else {
            (WINDOW_EX_STYLE(0), CW_USEDEFAULT)
        };
        CreateWindowExW(
            ex,
            CLASS,
            WINDOW_CAPTION,
            WS_OVERLAPPEDWINDOW | WS_VISIBLE,
            at,
            at,
            rect.right - rect.left,
            rect.bottom - rect.top,
            None,
            None,
            Some(instance.into()),
            None,
        )
    }
}

fn pump() {
    let mut message = MSG::default();
    // SAFETY: the standard message loop of this thread's window.
    unsafe {
        while GetMessageW(&mut message, None, 0, 0).as_bool() {
            let _ = TranslateMessage(&message);
            DispatchMessageW(&message);
        }
    }
}

#[cfg(all(test, feature = "diagnostics"))]
mod frame_times {
    use super::FrameTimes;

    /// Each interval the meter measured adds a length in tenths of a millisecond (rounded up),
    /// and the cap counts what it leaves out.
    #[test]
    fn each_interval_adds_a_length() {
        let mut times = FrameTimes::default();
        times.add(&[]);
        assert!(times.each.is_empty());
        times.add(&[2.0, 16.65, 0.04]);
        assert_eq!(times.each, [20, 167, 1]);
        times.each.resize(FrameTimes::MAX, 1);
        times.add(&[3.0]);
        assert_eq!((times.each.len(), times.lost), (FrameTimes::MAX, 1));
    }
}

#[cfg(test)]
mod trail {
    /// The trail keeps the newest things, and the report made when the
    /// host device is removed says them and the pipeline library's state
    /// (no card is asked for any of it).
    #[test]
    fn the_removal_report_says_the_newest_things_done() {
        for n in 0..super::TRAIL_MOST + 5 {
            super::trail(|| format!("thing {n} done"));
        }
        let text = super::removal_context();
        assert!(text.contains("the submitting thread was"));
        assert!(text.contains("pipeline library: no call running"));
        assert!(text.contains(&format!("thing {} done", super::TRAIL_MOST + 4)));
        assert!(!text.contains("thing 4 done"), "the oldest entries are dropped");
    }
}

#[cfg(test)]
mod spare {
    use super::{Spare, make_or_free_and_retry};

    /// Refused for want of memory, a buffer is asked again once memory was
    /// given back; not when none was, nor after another refusal (#944).
    #[test]
    fn an_out_of_memory_refusal_is_tried_again_once_memory_is_given_back() {
        use std::cell::Cell;
        use windows::Win32::Foundation::{E_INVALIDARG, E_OUTOFMEMORY};
        use windows::core::{Error, HRESULT};
        let tries = Cell::new(0);
        // Refused, then made once 4 MiB went.
        let refused_once = || {
            tries.set(tries.get() + 1);
            if tries.get() == 1 { Err(Error::from(E_OUTOFMEMORY)) } else { Ok(7) }
        };
        let (made, freed) = make_or_free_and_retry(refused_once, || 4 << 20);
        assert_eq!((made.ok(), freed, tries.get()), (Some(7), 4 << 20, 2));
        // Refused, with nothing to give back: tried once.
        let refused = |code: HRESULT| {
            tries.set(tries.get() + 1);
            Err::<u32, _>(Error::from(code))
        };
        tries.set(0);
        let (made, freed) = make_or_free_and_retry(|| refused(E_OUTOFMEMORY), || 0);
        assert_eq!((made.map_err(|e| e.code()), freed, tries.get()), (Err(E_OUTOFMEMORY), 0, 1));
        // Another refusal: nothing is freed for it, and it is tried once.
        let asked_to_free = Cell::new(false);
        tries.set(0);
        let (made, freed) = make_or_free_and_retry(
            || refused(E_INVALIDARG),
            || {
                asked_to_free.set(true);
                1
            },
        );
        assert_eq!((made.map_err(|e| e.code()), freed, tries.get()), (Err(E_INVALIDARG), 0, 1));
        assert!(!asked_to_free.get());
    }

    fn legacy<T>(pool: &mut super::Spare<T>, most: u64) -> Vec<(T, u64)> {
        let mut out = Vec::new();
        while pool.bytes > most {
            let entry = pool.kept.remove(0);
            pool.bytes -= entry.1;
            out.push(entry);
        }
        pool.low = pool.low.min(pool.bytes);
        out
    }

    #[test]
    fn pressure_trim_preserves_eviction_order_and_low_watermark() {
        for n in 0..24 {
            for most in 0..80 {
                let make = || {
                    let mut p = super::Spare::new();
                    for i in 0..n { p.give(i, 1 << (i % 4), u64::MAX); }
                    p.low = p.bytes / 2;
                    p
                };
                let (mut a, mut b) = (make(), make());
                assert_eq!(legacy(&mut a, most), b.trim_to(most));
                assert_eq!((a.bytes, a.low, a.kept), (b.bytes, b.low, b.kept));
            }
        }
    }

    #[test]
    #[ignore = "timing comparison of pressure-sweep bookkeeping, not driver release"]
    fn time_pressure_sweep() {
        for n in [64, 1024, 8192] {
            for most in [0, (n/4) << 16] {
                for optimized in [false, true] {
                    let mut timings = Vec::new();
                    for _ in 0..17 {
                        let mut p = super::Spare::new();
                        for i in 0..n { p.give([i;2], 1<<16, u64::MAX); }
                        let now = std::time::Instant::now();
                        let freed = if optimized {p.trim_to(most)} else {legacy(&mut p,most)};
                        std::hint::black_box((&freed,&p));
                        timings.push(now.elapsed().as_nanos());
                    }
                    timings.sort_unstable();
                    eprintln!("n={n} keep={most} optimized={optimized} median_ns={}", timings[8]);
                }
            }
        }
    }


    /// Kept things come back by size, the last given first, and nothing is
    /// kept past the limit.
    #[test]
    fn kept_things_come_back_by_size_within_the_limit() {
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.give(1, 4, 10), None);
        assert_eq!(spare.give(2, 1, 10), None);
        assert_eq!(spare.give(3, 4, 10), None);
        assert_eq!(spare.bytes, 9);
        // Past the limit: handed back, nothing changes.
        assert_eq!(spare.give(4, 4, 10), Some(4));
        assert_eq!(spare.bytes, 9);
        assert_eq!(spare.take(2), None, "no thing of that size");
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.take(4), Some(1));
        assert_eq!(spare.take(4), None);
        assert_eq!(spare.take(1), Some(2));
        assert_eq!(spare.bytes, 0);
        assert!(spare.kept.is_empty());
    }

    /// A trim frees only what stayed kept through the whole window since the
    /// last one (memory stack by skornuta, skornuta/victory-memory-stack
    /// 57fb136, GPL-3.0).
    #[test]
    fn a_trim_frees_only_what_was_never_asked_for_since_the_last() {
        let mut spare: Spare<u32> = Spare::new();
        for (thing, size) in [(1, 4), (2, 4), (3, 4)] {
            assert_eq!(spare.give(thing, size, 100), None);
        }
        // The first trim knows no window yet: nothing goes.
        assert!(spare.trim().is_empty());
        assert_eq!(spare.bytes, 12);
        // One taken and given back: 8 bytes stayed kept all the while.
        assert_eq!(spare.take(4), Some(3));
        assert_eq!(spare.give(3, 4, 100), None);
        let gone = spare.trim();
        assert_eq!(gone.iter().map(|g| g.1).sum::<u64>(), 8);
        assert_eq!(gone.iter().map(|g| g.0).collect::<Vec<_>>(), vec![1, 2], "the oldest go");
        assert_eq!(spare.bytes, 4);
        assert_eq!(spare.take(4), Some(3));
    }

    /// A list's small first chunk takes a kept 4 MiB one of the same memory
    /// when none of its own size is kept (`VICTORY_SCRATCH_ANY_SIZE`), and
    /// says so by its size; a kept small one comes first, other sizes take
    /// only their own, and a chunk of the other memory is never taken.
    #[test]
    fn a_small_first_chunk_takes_a_kept_4_mib_one() {
        use super::{SCRATCH_CHUNK, SCRATCH_FIRST, take_kept};
        let any = |_: &u32| true;
        let mut spare: Spare<u32> = Spare::new();
        assert_eq!(spare.give(1, SCRATCH_CHUNK, u64::MAX), None);
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, false, any), None, "switched off: its own size only");
        assert_eq!(take_kept(&mut spare, 8 << 20, true, any), None, "only the small first chunk");
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, |&c| c != 1), None, "not a chunk of the other memory");
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, any), Some((1, SCRATCH_CHUNK)));
        assert_eq!(spare.bytes, 0);
        // A kept small one is taken before a 4 MiB one.
        assert_eq!(spare.give(2, SCRATCH_CHUNK, u64::MAX), None);
        assert_eq!(spare.give(3, SCRATCH_FIRST, u64::MAX), None);
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, any), Some((3, SCRATCH_FIRST)));
        assert_eq!(take_kept(&mut spare, SCRATCH_CHUNK, true, any), Some((2, SCRATCH_CHUNK)));
        assert_eq!(take_kept(&mut spare, SCRATCH_FIRST, true, any), None);
    }
}

#[cfg(test)]
mod batch {   // Batch::texture_due lives here; `mod tests` is already taken at the top of this file
    use super::Batch;
    use std::sync::Arc;

    #[test]
    fn a_texture_is_checked_once_per_submission() {
        let mut batch = Batch::default();
        let (a, b) = (Arc::new([0u8; 16]), Arc::new([0u8; 16]));
        // The first list sampling each texture checks it ...
        assert!(batch.texture_due(&a));
        assert!(batch.texture_due(&b));
        // ... later lists of the same submission do not.
        assert!(!batch.texture_due(&a));
        assert!(!batch.texture_due(&a.clone()));
        assert!(!batch.texture_due(&b));
    }

    #[test]
    fn title_writes_make_textures_due_again() {
        let mut batch = Batch::default();
        let a = Arc::new(1u32);
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A copy into title memory or work that may write it may have
        // changed the texture's memory.
        batch.title_written();
        assert!(batch.texture_due(&a));
        assert!(!batch.texture_due(&a));
        // A fresh submission starts over.
        let mut next = Batch::default();
        assert!(next.texture_due(&a));
    }

    /// The hashing a submission does for textures in physical-page memory,
    /// with every list checking the textures it samples (before) and with
    /// each checked once (after). Run with
    /// `cargo test --release -p victory-gpu -- --ignored --nocapture texture_checks`.
    #[test]
    #[ignore = "benchmark"]
    fn texture_checks_per_submission() {
        const TEXTURES: usize = 48;
        const SIZE: usize = 4 << 20;
        const LISTS: usize = 12;
        let textures: Vec<Arc<Vec<u8>>> = (0..TEXTURES)
            .map(|t| Arc::new((0..SIZE).map(|i| (i * 31 + t) as u8).collect()))
            .collect();
        let submit = |dedupe: bool| {
            let mut batch = Batch::default();
            let mut hashed = 0usize;
            let started = std::time::Instant::now();
            for _ in 0..LISTS {
                for t in &textures {
                    if !dedupe || batch.texture_due(t) {
                        std::hint::black_box(blake3::hash(t));
                        hashed += 1;
                    }
                }
            }
            (started.elapsed(), hashed)
        };
        submit(false); // warm up
        let (before, n_before) = submit(false);
        let (after, n_after) = submit(true);
        assert_eq!((n_before, n_after), (TEXTURES * LISTS, TEXTURES));
        println!(
            "{LISTS} lists sampling {TEXTURES} textures of {} MiB: \
             before {n_before} hashes in {before:?}, after {n_after} in {after:?} ({:.1}x)",
            SIZE >> 20,
            before.as_secs_f64() / after.as_secs_f64()
        );
    }



    #[test]
    fn ram_idle_ms_scales_with_pressure() {
        let ram_idle_ms = |avail| super::ram_idle_for(avail, false);
        assert_eq!(super::ram_idle_for(Some(12 << 30), true), 300_000);
        assert_eq!(super::ram_idle_for(Some((12 << 30) - 1), true), 10_000);
        assert_eq!(super::ram_idle_for(None, true), 10_000);
        let gib = 1024 * 1024 * 1024;
        // Normal (>= 4 GiB)
        assert_eq!(ram_idle_ms(Some(8 * gib)), 10_000);
        assert_eq!(ram_idle_ms(Some(4 * gib)), 10_000);
        // Moderate (2 GiB..4 GiB)
        assert_eq!(ram_idle_ms(Some(4 * gib - 1)), 5_000);
        assert_eq!(ram_idle_ms(Some(2 * gib)), 5_000);
        // High (< 2 GiB)
        assert_eq!(ram_idle_ms(Some(2 * gib - 1)), 2_000);
        assert_eq!(ram_idle_ms(Some(0)), 2_000);
        // Missing falls back to normal
        assert_eq!(ram_idle_ms(None), 10_000);
    }

    #[test]
    fn spares_are_trimmed_to_a_hot_floor_while_memory_is_short() {
        use crate::host::{SPARE_FLOOR, SPARE_MOST, spare_trim_to};
        // Plenty free: the usual line.
        assert_eq!(spare_trim_to(true, false), SPARE_MOST);
        // Memory short, commit fine: the hot floor stays, so each second's
        // first copies reuse a chunk instead of allocating anew (on a 16 GB
        // PC the memory pressure never clears; wiping whole at 1 Hz, #1520).
        assert_eq!(spare_trim_to(false, false), SPARE_FLOOR);
        // Memory short and commit critical: everything goes, as before.
        assert_eq!(spare_trim_to(false, true), 0);
        // Commit critical wins over plenty free: it is the harder state.
        assert_eq!(spare_trim_to(true, true), SPARE_MOST);
    }
}
