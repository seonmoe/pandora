//! Console queue entry points for the engine worker.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(windows)]
use std::sync::Mutex;

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUEUE, S_OK, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
mod engine;

const QUEUE_IIDS: [Iid; 4] = [
    guid(
        0x0ec870a6,
        0x5d7e,
        0x4c22,
        [0x8c, 0xfc, 0x5b, 0xaa, 0xe0, 0x76, 0x16, 0xed],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDesc {
    kind: u32,
    priority: i32,
    flags: u32,
    nodes: u32,
}

/// The title reads the list type right after the header.
#[repr(C)]
struct Queue {
    object: Object,
    kind: u32,
    desc: QueueDesc,
    /// Physical completion point of the last packet issued by this queue.
    #[cfg(windows)]
    packet: Mutex<Option<crate::host::pandora_async_compute::Point>>,
    #[cfg(windows)]
    native_waits: Mutex<Vec<crate::host::pandora_async_compute::QueueWait>>,
    #[cfg(windows)]
    binding: Option<crate::host::pandora_async_compute::QueueBinding>,
    #[cfg(windows)]
    present_completion: Mutex<Option<crate::pandora_native_adapt::sync::PresentTicket>>,
}
const _: () = assert!(std::mem::offset_of!(Queue, kind) == 0x10);

#[cfg(windows)]
fn lock<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(windows)]
pub(crate) fn queue_line(frames: f64) {
    census_line(frames);
}

/// Whether each queue's submissions are counted for the frame-rate line
/// (`VICTORY_QUEUE_CENSUS=1`).
fn census() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_QUEUE_CENSUS").is_some_and(|v| v == "1"))
}

/// The queues the title submitted to, in the order it first did: address,
/// kind, then submissions and lists since the last line.
/// shortcut: a queue let go of keeps its row, and one made later at the
/// same address is counted in it.
#[cfg(windows)]
static CENSUS: std::sync::Mutex<Vec<(usize, u32, u64, u64)>> = std::sync::Mutex::new(Vec::new());

#[cfg(windows)]
fn count_submission(this: This, lists: u32) {
    let mut rows = lock(&CENSUS);
    let at = this as usize;
    match rows.iter_mut().find(|r| r.0 == at) {
        Some(row) => {
            row.2 += 1;
            row.3 += u64::from(lists);
        }
        None => rows.push((at, queue(this).kind, 1, u64::from(lists))),
    }
}

fn kind_name(kind: u32) -> String {
    match kind {
        0 => "direct".into(),
        2 => "compute".into(),
        3 => "copy".into(),
        k => format!("kind {k}"),
    }
}

#[cfg(windows)]
fn census_line(frames: f64) {
    if !census() {
        return;
    }
    let mut rows = lock(&CENSUS);
    let each: Vec<String> = rows
        .iter_mut()
        .enumerate()
        .map(|(i, r)| {
            let (submissions, lists) = (std::mem::take(&mut r.2), std::mem::take(&mut r.3));
            format!(
                "{} {i} {:.1} submissions {:.1} lists",
                kind_name(r.1),
                submissions as f64 / frames,
                lists as f64 / frames
            )
        })
        .collect();
    tracing::info!("the title's queues per frame (VICTORY_QUEUE_CENSUS=1): {}", each.join(", "));
}

/// Queue state kept by the console receiver.
fn queue<'a>(this: This) -> &'a Queue {
    // SAFETY: called from queue methods only.
    unsafe { &*this.cast::<Queue>() }
}

pub(crate) extern "system" fn create(
    _: This,
    desc: *const QueueDesc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "command queue");
    #[cfg(windows)]
    let kind = desc.kind;
    #[cfg(windows)]
    let binding = if kind == crate::host::pandora_async_compute::TITLE_COMPUTE && crate::host::pandora_async_compute::enabled() {
        let Some(binding) = crate::host::pandora_async_compute::QueueBinding::new() else {
            return E_INVALIDARG;
        };
        Some(binding)
    } else {
        None
    };
    let queue = Box::new(Queue {
        object: if crate::device::newer() {
            Object::new(&NEWER_FUNCTIONS)
        } else {
            Object::new(&FUNCTIONS)
        },
        kind: desc.kind,
        desc,
        #[cfg(windows)]
        packet: Mutex::new(None),
        #[cfg(windows)]
        native_waits: Mutex::new(Vec::new()),
        #[cfg(windows)]
        binding,
        #[cfg(windows)]
        present_completion: Mutex::new(None),
    });
    object::hand_out(QUEUE, queue, iid, &QUEUE_IIDS, out)
}

/// The console's queue description: an engine or pipe and a queue on it
/// in place of PC's priority and node mask.
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct QueueDescX {
    kind: u32,
    flags: u32,
    engine_or_pipe: u32,
    queue: u32,
}

/// Device method `CreateCommandQueueX`. The engine worker selects the queue
/// object from the scheduled packet, which retains its native binding.
pub(crate) extern "system" fn create_x(
    this: This,
    desc: *const QueueDescX,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&x) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if census() {
        tracing::info!(kind = %kind_name(x.kind), engine_or_pipe = x.engine_or_pipe, queue = x.queue, flags = x.flags, "the title makes a queue");
    } else {
        tracing::debug!(desc = ?x, "console command queue");
    }
    let desc = QueueDesc {
        kind: x.kind,
        priority: 0,
        flags: x.flags,
        nodes: 1,
    };
    create(this, &desc, iid, out)
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUEUE,
        iid,
        object::is(iid, &QUEUE_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Queue>(this)
}

extern "system" fn execute(this: This, count: u32, lists: *const This) {
    if this.is_null() || lists.is_null() || count == 0 {
        return;
    }
    #[cfg(windows)]
    {
        #[cfg(feature = "diagnostics")]
        let _submit = crate::cpu_frame::span(crate::cpu_frame::Event::Submit, this as u64, u64::from(count));
        crate::pandora_unified::publish();
        let _called = crate::timeline::span("the title's ExecuteCommandLists");
        if census() {
            count_submission(this, count);
        }
        #[cfg(feature = "diagnostics")]
        crate::timeline::title_thread();
        // SAFETY: the title passes `count` list pointers from its active packet.
        let lists = unsafe { std::slice::from_raw_parts(lists, count as usize) };
        #[cfg(feature = "diagnostics")]
        if crate::cpu_frame::enabled() {
            for &list in lists {
                crate::list::trace_submit(list, this as u64);
            }
        }
        crate::list::check_put(lists, "ExecuteCommandLists");
        engine::submit(this, lists);
    }
}

/// The start of a present plane: frame token, then the plane's resources.
#[repr(C)]
pub(crate) struct Plane {
    token: u64,
    count: u32,
    resources: *const This,
}
/// Retail PresentX adds source-rectangle and destination pointers, a color
/// space and seven option words after the common prefix. Older callers pass
/// only the prefix for single-plane presents.
#[cfg(windows)]
#[repr(C)]
struct RetailPlane {
    prefix: Plane,
    source_rects: *const (),
    destination: *const (),
    color_space: u32,
    options: [u32; 7],
}
#[cfg(windows)]
const _: () = assert!(size_of::<RetailPlane>() == 72);

/// Where plane `index` of a retail PresentX is shown: its first source
/// rectangle (`pSrcViewRects`, a `D3D12_RECT` per resource) and its place
/// (`pDestPlacementBase`, fractions of the screen). Only values that make
/// sense are kept: a source inside the plane's texture, a place inside the
/// screen, each with an area; else that part is the whole (as before, and
/// what a caller passing only the prefix gets for what follows it).
#[cfg(windows)]
fn placement(parameters: *const Plane, index: usize, texture: This) -> crate::compose::Placement {
    let mut whole = crate::compose::Placement::WHOLE;
    let at = parameters.cast::<RetailPlane>().wrapping_add(index).cast::<u8>();
    let mut bytes = [0; size_of::<RetailPlane>()];
    if parameters.is_null() || !crate::host::read_into(at, &mut bytes) {
        return whole;
    }
    // SAFETY: the bytes of a `RetailPlane`, copied.
    let plane = unsafe { bytes.as_ptr().cast::<RetailPlane>().read_unaligned() };
    let size = crate::resource::host_resource(texture).map(|t| {
        // SAFETY: a live host resource.
        let d = unsafe { t.GetDesc() };
        (d.Width, d.Height)
    });
    if !plane.source_rects.is_null()
        && let Some((width, height)) = size
    {
        let mut rect = [0; 16];
        if crate::host::read_into(plane.source_rects.cast(), &mut rect) {
            let r: [i32; 4] = std::array::from_fn(|i| i32::from_ne_bytes(rect[i * 4..i * 4 + 4].try_into().unwrap()));
            whole.source = source_rect(r, width, height);
        }
    }
    if !plane.destination.is_null() {
        let mut rect = [0; 16];
        if crate::host::read_into(plane.destination.cast(), &mut rect) {
            let r: [f32; 4] = std::array::from_fn(|i| f32::from_ne_bytes(rect[i * 4..i * 4 + 4].try_into().unwrap()));
            whole.dest = dest_rect(r);
        }
    }
    whole
}

/// A source rectangle (left, top, right, bottom) inside a `width` by
/// `height` texture, with an area.
fn source_rect([l, t, r, b]: [i32; 4], width: u64, height: u32) -> Option<[i32; 4]> {
    let inside = 0 <= l && l < r && i64::from(r) <= width as i64 && 0 <= t && t < b && b as u32 <= height;
    inside.then_some([l, t, r, b])
}

/// A place on the screen (fractions: left, top, right, bottom) inside it,
/// with an area.
fn dest_rect([l, t, r, b]: [f32; 4]) -> Option<[f32; 4]> {
    let unit = |v: f32| (0.0..=1.0).contains(&v);
    let inside = [l, t, r, b].into_iter().all(unit) && l < r && t < b;
    inside.then_some([l, t, r, b])
}

#[cfg(windows)]
fn overlay_resource(parameters: *const Plane) -> Option<This> {
    // Read only the second prefix at the 72-byte retail PresentX stride. A
    // caller using a different layout can still present its base plane safely.
    let second = parameters.cast::<RetailPlane>().wrapping_add(1).cast::<u8>();
    let mut prefix = [0; size_of::<Plane>()];
    if !crate::host::read_into(second, &mut prefix) {
        return None;
    }
    // SAFETY: the prefix has the C layout above and its bytes were copied.
    let plane = unsafe { prefix.as_ptr().cast::<Plane>().read_unaligned() };
    let mut pointer = [0; size_of::<This>()];
    if plane.count == 0
        || plane.resources.is_null()
        || !crate::host::read_into(plane.resources.cast(), &mut pointer)
    {
        return None;
    }
    let resource = usize::from_ne_bytes(pointer) as This;
    crate::resource::is_resource(resource).then_some(resource)
}
/// Submission tagged with the frame it belongs to `(count, lists, frame
/// token, flags)`; frames are paced elsewhere, so it runs as a plain one.
extern "system" fn execute_x(this: This, count: u32, lists: *const This, _token: u64, _flags: u32) {
    execute(this, count, lists);
}
/// Signal with sync settings for the top and bottom of the pipe. A signal
/// behind the complete packet also honours narrower sync settings.
extern "system" fn signal2_x(
    this: This,
    fence: This,
    value: u64,
    _bottom: *const u8,
    _top: *const u8,
) -> HRESULT {
    signal(this, fence, value)
}
/// Markers and events only matter to profilers.
extern "system" fn marker(_: This) {}
extern "system" fn signal(this: This, fence: This, value: u64) -> HRESULT {
    if this.is_null() || fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Signal");
    #[cfg(windows)]
    { engine::signal(this, fence, value) }
    #[cfg(not(windows))]
    { crate::fence::signal(fence, value) }
}

extern "system" fn wait_x(this: This, fence: This, value: u64, _top_of_pipe: *const ()) -> HRESULT {
    wait(this, fence, value)
}

extern "system" fn wait(this: This, fence: This, value: u64) -> HRESULT {
    if this.is_null() || fence.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's queue Wait");
    #[cfg(windows)]
    { engine::wait(this, fence, value) }
    #[cfg(not(windows))]
    { let _ = value; S_OK }
}

/// The queue frequency and calibration use the same clock as its query results.
extern "system" fn timestamp_frequency(this: This, out: *mut u64) -> HRESULT {
    if this.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        let native = crate::host::pandora_async_compute::clock_queue(host, queue(this).binding.as_ref());
        // SAFETY: the live queue returns a value by copy.
        return match unsafe { native.GetTimestampFrequency() } {
            Ok(frequency) => {
                // SAFETY: the console caller supplies a writable, non-null result.
                unsafe { out.write(frequency) };
                S_OK
            }
            Err(error) => error.code().0,
        };
    }
    object::E_NOTIMPL
}

extern "system" fn clock_calibration(this: This, gpu: *mut u64, cpu: *mut u64) -> HRESULT {
    if this.is_null() || gpu.is_null() || cpu.is_null() {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    if let Some(host) = crate::host::host() {
        let native = crate::host::pandora_async_compute::clock_queue(host, queue(this).binding.as_ref());
        // SAFETY: the console caller supplies both writable result pointers.
        return unsafe { native.GetClockCalibration(gpu, cpu) }.map_or_else(|error| error.code().0, |()| S_OK);
    }
    object::E_NOTIMPL
}

/// `SuspendX(flags)`, which a title calls when the system suspends it:
/// what it gave the queues goes to the card and what was sent there is
/// settled, as before a fence wait, so nothing of it is left in flight.
extern "system" fn suspend_x(_: This, flags: u32) -> HRESULT {
    tracing::info!(flags, "the title suspends a queue");
    #[cfg(windows)]
    {
        if crate::host::late() {
            crate::host::settle_for_fence();
        }
    }
    S_OK
}

/// `ResumeX()`: the queue takes work again; it never stopped taking it.
extern "system" fn resume_x(_: This) -> HRESULT {
    tracing::info!("the title resumes a queue");
    S_OK
}

/// Frames presented so far.
static FRAMES: AtomicU64 = AtomicU64::new(0);

/// Frames presented so far (also for `crate::host::awake`, in every build).
pub(crate) fn presented() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// The frame a list recorded now will be presented with. Used to lease movie
/// frame generation off in presents, not wall-clock milliseconds.
pub(crate) fn frame_count() -> u64 {
    FRAMES.load(Ordering::Relaxed)
}

/// Shows the first plane's first resource in our window, the second plane's
/// over it, each from its source rectangle into its place on the screen.
///
/// shortcut: two planes at most, one resource (view) of each, linear
/// filtering whatever the plane's scale filter, and no colour-space
/// conversion between planes.
extern "system" fn present(
    this: This,
    planes: u32,
    plane_parameters: *const Plane,
    _parameters: *const u8,
) -> HRESULT {
    #[cfg(not(windows))]
    let _ = this;
    #[cfg(windows)]
    let ticket = crate::pandora_native_adapt::sync::take_present_ticket();
    #[cfg(all(windows, feature = "diagnostics"))]
    let trace = ticket.and_then(|ticket| crate::cpu_frame::span(crate::cpu_frame::Event::Present, ticket.pipeline, this as u64));
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::copystat::present_begins();
    let called = crate::timeline::span("the title's Present");
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::timeline::title_thread();
    let frame = FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
    #[cfg(windows)]
    crate::pandora_texlife::presented();
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::capture::poll_request(frame);
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::draw::dispatch_capture::poll(frame);
    #[cfg(windows)]
    crate::world_frame(crate::draw::drawn());
    #[cfg(all(windows, feature = "diagnostics"))]
    planes_seen(frame, planes, plane_parameters);
    if frame.is_power_of_two() {
        let (draws, dispatches) = crate::list::take_counts();
        #[cfg(windows)]
        let (drawn, dispatched) = {
            static DRAWN: AtomicU64 = AtomicU64::new(0);
            static DISPATCHED: AtomicU64 = AtomicU64::new(0);
            let since = |last: &AtomicU64, now: u64| now - last.swap(now, Ordering::Relaxed);
            (
                since(&DRAWN, crate::draw::drawn()),
                since(&DISPATCHED, crate::draw::dispatched()),
            )
        };
        #[cfg(not(windows))]
        let (drawn, dispatched) = (0, 0);
        tracing::info!(
            frame,
            draws,
            drawn,
            dispatches,
            dispatched,
            "frame presented (since the last line: draws and dispatches, and those run on the host)"
        );
        #[cfg(windows)]
        if frame >= 256 {
            let (hits, misses) = crate::shader_cache::counts();
            tracing::info!(hits, misses, "shaders from the cache and translated so far");
            // `VICTORY_EARLY_DEPTH`: what became of the console's early depth
            // test in the pixel programs translated so far.
            let [given, off, exports] = victory_shader::emit::early_depth_counts();
            if given + off + exports > 0 {
                tracing::info!(
                    given,
                    off,
                    exports,
                    "pixel programs translated so far whose console code tests depth before them: given the host's early test (VICTORY_EARLY_DEPTH=1), left with the late test (switch off), left with it as they write depth or stencil"
                );
            }
        }
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        crate::capture::frame_drew(frame, crate::draw::drawn());
        if crate::capture::listed(frame) {
            crate::capture::dump_targets(frame);
        }
    }
    #[cfg(windows)]
    if !this.is_null() && planes > 0
        // SAFETY: the engine passes the expanded plane array for this call.
        && let Some(plane) = unsafe { plane_parameters.as_ref() }
        && plane.count > 0
        && !plane.resources.is_null()
        // SAFETY: the plane supplies at least one resource.
        && let resource = unsafe { *plane.resources }
        && let Some(base) = crate::resource::host_copy(resource)
    {
        let over_res = (planes > 1).then(|| overlay_resource(plane_parameters)).flatten()
            .filter(|&over_res| over_res != resource);
        let overlay = over_res.and_then(crate::resource::host_copy);
        let video = crate::streamline::take_movie_plane(frame);
        let placement = placements(plane_parameters, resource, over_res.filter(|_| overlay.is_some()));
        let state = base.state.load(Ordering::Relaxed);
        let over = overlay.as_ref().map(|copy| (&copy.texture, copy.state.load(Ordering::Relaxed)));
        engine::present(this, ticket, || {
            show_planes(&base.texture, state, over, Shown { frame, resource: resource as usize, video, placement });
        });
    }
    #[cfg(windows)]
    if !this.is_null() && let Some(ticket) = ticket.filter(|ticket| ticket.fence != 0) {
        *lock(&queue(this).present_completion) = Some(ticket);
    }
    #[cfg(not(windows))]
    let _ = (planes, plane_parameters);
    called.end();
    #[cfg(all(windows, feature = "diagnostics"))]
    {
        drop(trace);
        crate::cpu_frame::thread_cpu();
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    frame_ends();
    #[cfg(all(windows, feature = "ab", not(feature = "diagnostics")))]
    ab_frame_ends();
    S_OK
}

/// In a build with `ab` and without diagnostics, the A/B
/// phases move on at the title's presents as [`frame_ends`] does.
#[cfg(all(windows, feature = "ab", not(feature = "diagnostics")))]
fn ab_frame_ends() {
    crate::ab::presented(|_, _, _| {});
}

/// Diagnostics: logs the planes a present passes each time their number
/// changes (only the first plane's first resource is shown): each
/// description's 72 bytes (the retail plane: token, count, resources, then
/// rectangles, color space and options), and the size and format of each
/// plane's first resource where its count is 1 to 8.
#[cfg(all(windows, feature = "diagnostics"))]
fn planes_seen(frame: u64, planes: u32, at: *const Plane) {
    static LAST: std::sync::atomic::AtomicU32 = std::sync::atomic::AtomicU32::new(u32::MAX);
    if LAST.swap(planes, Ordering::Relaxed) == planes || at.is_null() || planes == 0 {
        return;
    }
    let n = planes.min(4) as usize;
    // SAFETY: the title passes `planes` descriptions of 72 bytes each.
    let raw = unsafe { std::slice::from_raw_parts(at.cast::<u64>(), n * 9) };
    let words: Vec<String> = raw.iter().map(|w| format!("{w:x}")).collect();
    let mut seen = Vec::new();
    for i in 0..n {
        let (count, resources) = (raw[i * 9 + 1] as u32, raw[i * 9 + 2] as *const This);
        if !(1..=8).contains(&count) || resources.is_null() || !resources.is_aligned() {
            seen.push(format!("plane {i}: not read"));
            continue;
        }
        // SAFETY: the plane lists `count` resources.
        let first = unsafe { *resources };
        seen.push(match crate::resource::host_resource(first) {
            // SAFETY: a live host resource.
            Some(r) => {
                let d = unsafe { r.GetDesc() };
                format!("plane {i}: {count} resources, the first {}x{} format {}", d.Width, d.Height, d.Format.0)
            }
            None => format!("plane {i}: {count} resources, the first not on the host"),
        });
    }
    tracing::info!(frame, planes, raw = words.join(" "), seen = seen.join("; "), "the title's present passes another number of planes (only the first plane's first resource is shown)");
}

/// Diagnostics: the title's present is over.
#[cfg(all(windows, feature = "diagnostics"))]
fn frame_ends() {
    crate::timeline::presented();
    crate::faultbook::frame();
    crate::ab::presented(|_, _, _| {});
}

/// The frame a present shows, the title's resource it shows, and whether
/// that frame was classed as a movie at the title's Present.
#[cfg(windows)]
#[derive(Clone, Copy)]
struct Shown {
    frame: u64,
    resource: usize,
    video: bool,
    /// Where the base plane and the overlay are shown.
    placement: [crate::compose::Placement; 2],
}

/// Where the base plane (`base`) and the overlay (`overlay`) of a present
/// are shown.
#[cfg(windows)]
fn placements(parameters: *const Plane, base: This, overlay: Option<This>) -> [crate::compose::Placement; 2] {
    [
        placement(parameters, 0, base),
        overlay.map_or(crate::compose::Placement::WHOLE, |o| placement(parameters, 1, o)),
    ]
}

/// Shows `texture` (with optional `overlay` plane blended over it) in our window.
#[cfg(windows)]
fn show_planes(
    texture: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    state: u32,
    overlay: Option<(&windows::Win32::Graphics::Direct3D12::ID3D12Resource, u32)>,
    what: Shown,
) {
    let Some(host) = crate::host::host() else {
        return;
    };
    let shown = host.present_placed(texture, state, overlay, what.placement, what.frame, what.video);
    #[cfg(feature = "diagnostics")]
    blinks(what.frame, what.resource as This, state, shown);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (shown, what.resource);
}

/// Diagnostics: logs a presented frame that is black after one that was
/// not, with what was presented and how many draws ran since.
#[cfg(all(windows, feature = "diagnostics"))]
fn blinks(frame: u64, resource: This, state: u32, shown: Option<bool>) {
    static LAST: std::sync::Mutex<(bool, u64, u64)> = std::sync::Mutex::new((false, 0, 0));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let drawn = crate::draw::drawn();
    let black = shown.unwrap_or(false);
    let draws = crate::draw::take_frame();
    if black && !last.0 {
        last.2 += 1;
        tracing::warn!(
            frame,
            resource = ?resource,
            state = format_args!("{state:#x}"),
            draws = drawn - last.1,
            copied = shown.is_some(),
            black_frames = last.2,
            levels = ?crate::capture::recent_levels(),
            "a black frame after a frame that was not"
        );
        for d in draws {
            tracing::warn!("black frame {frame}: {d}");
        }
        AFTER.store(frame + 6, Ordering::Relaxed);
    }
    // Six frames on: the levels around it (a fade or a single drop).
    static AFTER: AtomicU64 = AtomicU64::new(0);
    if AFTER.load(Ordering::Relaxed) == frame {
        tracing::warn!(frame, levels = ?crate::capture::recent_levels(), "levels after the black frame");
    }
    *last = (black, drawn, last.2);
}

/// A run of destination pages: how they are mapped (0 pool pages from
/// `start` on, 1 pool page `start` each, 2 unmapped, 3 left as they are)
/// and how many.
#[repr(C)]
pub(crate) struct PageRange {
    kind: u32,
    start: u32,
    count: u32,
}

/// The ranges mapped from a destination address on.
#[repr(C)]
pub(crate) struct PageBatch {
    destination: u64,
    count: u32,
    ranges: *const PageRange,
}

/// Bytes per mapped page.
const PAGE: u64 = 64 << 10;

/// Apply the engine's exact destination ranges and pool page indices.
/// Shader-written pages still owned by host readback land before remapping
/// through the page mapper.
extern "system" fn copy_page_mappings(
    _: This,
    count: u32,
    batches: *const PageBatch,
    pool: u64,
    pool_pages: u32,
    _flags: u32,
) -> HRESULT {
    let Some(map) = crate::resource::page_mapper() else {
        return E_INVALIDARG;
    };
    if batches.is_null() && count > 0 {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's CopyPageMappings");
    // Keep the trace useful in a release build without logging fast calls.
    static TRACE_REMAP: std::sync::LazyLock<bool> = std::sync::LazyLock::new(|| {
        std::env::var_os("VICTORY_REMAP_TIMING").is_some_and(|v| v == "1")
    });
    let started = TRACE_REMAP.then(std::time::Instant::now);
    let synced = started.map(|_| std::time::Instant::now());
    let batches = (count > 0).then(|| {
        // SAFETY: the title passes `count` batches.
        unsafe { std::slice::from_raw_parts(batches, count as usize) }
    });
    // And what that work's shaders write must land in the pages mapped
    // now, not in those mapped next (flights sent ahead land after their
    // submission returned). No lock of ours is held here.
    #[cfg(windows)]
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let len: u64 = ranges.iter().map(|r| u64::from(r.count) * PAGE).sum();
        crate::host::land_before_remap(b.destination, len);
    }
    let landed = started.map(|_| std::time::Instant::now());
    let mut ok = true;
    let many = crate::resource::many_page_mapper();
    let mut gathered: Vec<(u64, u64, u64)> = Vec::new();
    let mut map = |to: u64, from: u64, len: u64| match many {
        Some(_) => {
            gathered.push((to, from, len));
            true
        }
        None => map(to, from, len),
    };
    for b in batches.into_iter().flatten() {
        if b.ranges.is_null() {
            continue;
        }
        // SAFETY: each batch holds `count` ranges.
        let ranges = unsafe { std::slice::from_raw_parts(b.ranges, b.count as usize) };
        let mut at = b.destination;
        for r in ranges {
            let len = u64::from(r.count) * PAGE;
            let inside = |pages: u32| r.start.checked_add(pages).is_some_and(|e| e <= pool_pages);
            let source = pool + u64::from(r.start) * PAGE;
            ok &= match r.kind {
                0 if inside(r.count) => map(at, source, len),
                1 if inside(1) => (0..u64::from(r.count)).all(|k| map(at + k * PAGE, source, PAGE)),
                2 => map(at, 0, len),
                3 => true,
                _ => false,
            };
            at += len;
        }
    }
    if let Some(many) = many {
        ok &= many(&gathered);
    }
    if let (Some(started), Some(synced), Some(landed)) = (started, synced, landed) {
        let finished = std::time::Instant::now();
        let total = finished.duration_since(started);
        if total >= std::time::Duration::from_millis(5) {
            tracing::info!(
                batches = count,
                ok,
                total_us = total.as_micros() as u64,
                queue_sync_us = synced.duration_since(started).as_micros() as u64,
                land_us = landed.duration_since(synced).as_micros() as u64,
                map_us = finished.duration_since(landed).as_micros() as u64,
                "slow page-mapping copy"
            );
        }
    }
    if !ok {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(pool = format_args!("{pool:#x}"), "a page mapping failed"));
    }
    S_OK
}

extern "system" fn desc(this: This, out: *mut QueueDesc) {
    if !out.is_null() {
        // SAFETY: checked non-null; the title passes room for a description.
        unsafe { out.write(queue(this).desc) };
    }
}

/// The queue methods by their slot in older titles' queues (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, queue 26 (12 as on PC,
/// then console ones).
const METHODS: [(usize, *const ()); 18] = [
    (17, clock_calibration as *const ()), // 0x88 (newer 0x98)
    (21, suspend_x as *const ()),         // 0xa8 (newer 0xb8)
    (22, resume_x as *const ()),          // 0xb0 (newer 0xc0)
    (0, query as *const ()),
    (2, release as *const ()),
    (7, object::parent_device as *const ()), // 0x38
    (10, execute as *const ()),              // 0x50
    (11, marker as *const ()),               // 0x58 set marker
    (12, marker as *const ()),               // 0x60 begin event
    (13, marker as *const ()),               // 0x68 end event
    (14, signal as *const ()),               // 0x70
    (15, wait as *const ()),                 // 0x78
    (16, timestamp_frequency as *const ()),  // 0x80
    (26, desc as *const ()),                 // 0xd0
    (29, copy_page_mappings as *const ()),   // 0xe8 page mapping batch
    (30, present as *const ()),              // 0xf0
    (33, execute_x as *const ()),            // 0x108
    (32, signal2_x as *const ()),            // 0x100
];

/// Newer titles' queues have two more methods before Signal, which moved
/// from 0x70 to 0x80: every slot from 0x70 on is two later, the methods
/// before it kept in place. First inferred from the title's calls, now as
/// the console's `ID3D12CommandQueue` has it: the two
/// are `InsertGpuMarker` 0x70 and `InsertTimingMarker` 0x78, then Signal
/// 0x80 `(fence, value)`, `GetTimestampFrequency` 0x90 (title+0x24841a6),
/// `SuspendX`/`ResumeX` 0xb8/0xc0, `PresentX` 0x100 and
/// `ExecuteCommandLists2X` 0x118 `(count, lists, token, flags)`
/// (title+0x24821dd).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 14 { slot + 2 } else { slot }
}

/// Newer queues end with `EnableLiveDebuggingX` (0x120, left missing) and
/// `WaitX` (0x128), as d3d12_xs.h has them.
const fn queue_table(newer: bool) -> [*const (); 46] {
    let mut f = object::d3d12_object(object::missing_table::<QUEUE, 46>());
    let mut i = 0;
    while i < METHODS.len() {
        let (slot, method) = METHODS[i];
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    if newer {
        f[23] = suspend_x as *const ();
        f[24] = resume_x as *const ();
        f[37] = wait_x as *const ();
    }
    f
}

static FUNCTIONS: Table<46> = Table(queue_table(false));
static NEWER_FUNCTIONS: Table<46> = Table(queue_table(true));
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::QUEUE);
const _: () = assert!(object::slots(&NEWER_FUNCTIONS) >= object::console_slots::QUEUE);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[test]
    fn the_queue_table_has_room_after_its_last_method() {
        crate::object::assert_room::<QUEUE, 46>(&super::FUNCTIONS, 38);
    }

    #[test]
    fn the_newer_queue_table_has_room_after_its_last_method() {
        crate::object::assert_room::<QUEUE, 46>(&super::NEWER_FUNCTIONS, 38);
    }

    /// Only rectangles inside the texture or the screen, with an area, are
    /// kept: anything else (including what follows a caller's short prefix)
    /// leaves the plane whole.
    #[test]
    fn present_rectangles_are_kept_only_when_they_make_sense() {
        assert_eq!(source_rect([0, 0, 1280, 720], 1920, 1080), Some([0, 0, 1280, 720]));
        assert_eq!(source_rect([0, 0, 1920, 1080], 1920, 1080), Some([0, 0, 1920, 1080]));
        for bad in [[0, 0, 1921, 1080], [0, 0, 1920, 1081], [-1, 0, 10, 10], [10, 0, 10, 10], [0, 10, 10, 5]] {
            assert_eq!(source_rect(bad, 1920, 1080), None, "{bad:?}");
        }
        assert_eq!(dest_rect([0.0, 0.0, 1.0, 1.0]), Some([0.0, 0.0, 1.0, 1.0]));
        assert_eq!(dest_rect([0.125, 0.0, 0.875, 1.0]), Some([0.125, 0.0, 0.875, 1.0]));
        for bad in [[0.0, 0.0, 1.5, 1.0], [-0.1, 0.0, 1.0, 1.0], [0.5, 0.0, 0.5, 1.0], [f32::NAN, 0.0, 1.0, 1.0]] {
            assert_eq!(dest_rect(bad), None, "{bad:?}");
        }
        assert_eq!(size_of::<RetailPlane>(), 72);
        assert_eq!(std::mem::offset_of!(RetailPlane, source_rects), 0x18);
        assert_eq!(std::mem::offset_of!(RetailPlane, destination), 0x20);
        assert_eq!(std::mem::offset_of!(RetailPlane, color_space), 0x28);
    }

    /// Both queue tables reach the console's last slot: `EnableLiveDebuggingX`
    /// 0x120 and `WaitX` 0x128 fail as unwritten slots do instead of
    /// jumping through what follows the table. The methods we answer sit
    /// where the console's `ID3D12CommandQueue` puts them in the
    /// newer layout.
    #[test]
    fn queue_tables_cover_every_console_slot() {
        // The newer table answers `WaitX` at 0x128 (`wait_x`).
        for (table, offsets) in [(&FUNCTIONS, &[0x120, 0x128][..]), (&NEWER_FUNCTIONS, &[0x120][..])] {
            for &offset in offsets {
                // SAFETY: an unwritten slot holds `object::missing`, which
                // takes no arguments.
                let f: extern "system" fn() -> HRESULT =
                    unsafe { std::mem::transmute(table.0[offset / 8]) };
                assert_eq!(f(), object::E_NOTIMPL, "{offset:#x}");
            }
        }
        let at = |offset: usize| NEWER_FUNCTIONS.0[offset / 8];
        #[rustfmt::skip]
        let slots = [
            (0x08, object::add_ref as *const (), "AddRef"),
            (0x10, release as *const (), "Release"),
            (0x50, execute as *const (), "ExecuteCommandLists"),
            (0x80, signal as *const (), "Signal"),
            (0x88, wait as *const (), "Wait"),
            (0x90, timestamp_frequency as *const (), "GetTimestampFrequency"),
            (0xe0, desc as *const (), "GetDesc"),
            (0xf8, copy_page_mappings as *const (), "CopyPageMappingsBatchX"),
            (0x100, present as *const (), "PresentX"),
            (0x110, signal2_x as *const (), "Signal2X"),
            (0x118, execute_x as *const (), "ExecuteCommandLists2X"),
            (0x128, wait_x as *const (), "WaitX"),
        ];
        for (offset, method, name) in slots {
            assert_eq!(at(offset), method, "{name} at {offset:#x}");
        }
    }

    /// Where a queue's signal is: newer layouts have it two slots later.
    /// Another test may switch layouts while this one runs, so the queue's
    /// own table decides.
    fn signal_slot(q: This) -> usize {
        // SAFETY: one of our queues; its first field is the table.
        let table = unsafe { *q.cast::<*const *const ()>() };
        if table == NEWER_FUNCTIONS.0.as_ptr() {
            0x80
        } else {
            0x70
        }
    }

    #[test]
    fn queue_signals_complete_at_once() {
        let null = std::ptr::null();
        let desc = QueueDesc {
            kind: 0,
            priority: 0,
            flags: 0,
            nodes: 0,
        };
        let mut q = null;
        assert_eq!(create(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        // SAFETY: the title reads the type at +0x10.
        assert_eq!(unsafe { q.cast::<u8>().add(0x10).cast::<u32>().read() }, 0);
        let mut fence = null;
        let fence_iid = &crate::fence::FENCE_IIDS[0];
        assert_eq!(
            crate::fence::create(null, 0, 0, fence_iid, &mut fence),
            S_OK
        );
        let signal = slot::<extern "system" fn(This, This, u64) -> HRESULT>(q, signal_slot(q));
        assert_eq!(signal(q, fence, 7), S_OK);
        assert_eq!(
            slot::<extern "system" fn(This) -> u64>(fence, 0x40)(fence),
            7
        );
        assert_eq!(slot::<extern "system" fn(This) -> u32>(q, 0x10)(q), 0);
    }

    /// The title's compute queue: `{COMPUTE, 0, pipe 1, queue 0}`.
    #[test]
    fn console_queues_are_created_as_on_pc() {
        let null = std::ptr::null();
        let desc = QueueDescX {
            kind: 2,
            flags: 0,
            engine_or_pipe: 1,
            queue: 0,
        };
        let mut q = null;
        assert_eq!(create_x(null, &desc, &QUEUE_IIDS[0], &mut q), S_OK);
        assert_eq!(queue(q).desc.kind, 2);
        let none = std::ptr::null();
        assert_eq!(create_x(null, none, &QUEUE_IIDS[0], &mut q), E_INVALIDARG);
    }

    #[test]
    fn newer_queues_have_their_methods_two_slots_later() {
        let (old, new) = (queue_table(false), queue_table(true));
        assert_eq!(old[10], new[10]); // submission stays at 0x50
        assert_eq!(old[14], new[16]); // signal 0x70 → 0x80
        assert_eq!(old[30], new[32]); // present 0xf0 → 0x100
        assert_eq!(new[35], execute_x as *const ()); // 0x118
        // As the console's queue has them.
        assert_eq!(new[0x98 / 8], clock_calibration as *const ()); // GetClockCalibration
        assert_eq!(new[0xb8 / 8], suspend_x as *const ()); // SuspendX
        assert_eq!(new[0xc0 / 8], resume_x as *const ()); // ResumeX
        assert_eq!(new[37], wait_x as *const ()); // 0x128
    }

    /// A calibration reads both clocks; suspending and resuming a queue
    /// succeed (the title calls SuspendX when it is suspended).
    #[test]
    fn calibration_checks_its_arguments() {
        let (mut gpu, mut cpu) = (0, 0);
        assert_eq!(clock_calibration(std::ptr::null(), &mut gpu, &mut cpu), E_INVALIDARG);
        assert_eq!(timestamp_frequency(std::ptr::null(), &mut gpu), E_INVALIDARG);
        assert_eq!(suspend_x(std::ptr::null(), 0), S_OK);
        assert_eq!(resume_x(std::ptr::null()), S_OK);
    }

    #[cfg(windows)]
    #[test]
    fn native_queue_clock_reports_the_host_frequency_and_calibration() {
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device for the native command test");
            return;
        };
        let desc = QueueDesc { kind: 0, priority: 0, flags: 0, nodes: 0 };
        let mut this = std::ptr::null();
        assert_eq!(create(std::ptr::null(), &desc, &QUEUE_IIDS[0], &mut this), S_OK);
        let (mut frequency, mut gpu, mut cpu) = (0, 0, 0);
        assert_eq!(timestamp_frequency(this, &mut frequency), S_OK);
        assert_eq!(frequency, host.timestamp_frequency());
        assert_ne!(frequency, 0);
        assert_eq!(clock_calibration(this, &mut gpu, &mut cpu), S_OK);
        assert_ne!(cpu, 0);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(this, 0x10)(this), 0);
    }

    fn new_fence() -> This {
        let null = std::ptr::null();
        let mut f = null;
        assert_eq!(crate::fence::create(null, 0, 0, &crate::fence::FENCE_IIDS[0], &mut f), S_OK);
        f
    }

    /// The title's own release of an object (slot 2).
    fn title_release(object: This) -> u32 {
        slot::<extern "system" fn(This) -> u32>(object, 0x10)(object)
    }

    /// How many references an object has now.
    fn refs(object: This) -> u32 {
        let counted = crate::object::add_ref(object);
        title_release(object);
        counted - 1
    }

    /// The reference a queued command holds is another reference to the same
    /// fence, which a clone and a place taker follow.
    #[cfg(windows)]
    #[test]
    fn a_fence_reference_is_counted_and_cloned() {
        let f = new_fence();
        let held = crate::fence::FenceRef::retain(f);
        assert_eq!(held.as_this(), f);
        assert_eq!(refs(f), 2);
        let again = held.clone();
        assert_eq!(refs(f), 3);
        drop(again);
        drop(held);
        assert_eq!(refs(f), 1);
        title_release(f);
    }
}
