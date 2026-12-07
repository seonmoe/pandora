//! Command allocators and command lists.
//!
//! The title's inlined code writes packets into a list only while its put
//! pointer is below a limit, and calls the list's method otherwise. Our
//! lists keep the pointer and every limit at zero, so every command reaches
//! the table as a call.
//!
//! Each list records onto a host command list as its methods are called
//! (decision 0007); draw state lives in `crate::draw`. Methods not
//! written yet log once with their caller, so a run lists what to do next.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::mem::offset_of;

use crate::object::{
    self, ALLOCATOR, E_INVALIDARG, HRESULT, Iid, LIST, Object, S_OK, Table, This, guid,
};
use crate::resource::PAGEABLE_IIDS;

#[cfg(windows)]
mod target_copy;

const ALLOCATOR_IIDS: [Iid; 4] = [
    guid(
        0x6102dee4,
        0xaf59,
        0x4b09,
        [0xb9, 0x99, 0xb4, 0x4d, 0x73, 0xf0, 0x9b, 0x24],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

/// The list interfaces up to `ID3D12GraphicsCommandList6` (the table has
/// all their slots): those whose ids are the same as on PC, the console's
/// own List5 and List6 (the title asks for List6), then the
/// device child's.
const LIST_IIDS: [Iid; 10] = [
    guid(
        0x7116d91c,
        0xe7e4,
        0x47ce,
        [0xb8, 0xc6, 0xec, 0x81, 0x68, 0xf4, 0x37, 0xe5],
    ),
    guid(
        0x5b160d0f,
        0xac1b,
        0x4185,
        [0x8b, 0xa8, 0xb3, 0xae, 0x42, 0xa5, 0xa4, 0x55],
    ),
    guid(
        0x553103fb,
        0x1fe7,
        0x4557,
        [0xbb, 0x38, 0x94, 0x6d, 0x7d, 0x0e, 0x7c, 0xa7],
    ),
    guid(
        0x38c3e585,
        0xff17,
        0x412c,
        [0x91, 0x50, 0x4f, 0xc6, 0xf9, 0xd7, 0x2a, 0x28],
    ),
    guid(
        0x6fda83a7,
        0xb84c,
        0x4e38,
        [0x9a, 0xc8, 0xc7, 0xbd, 0x22, 0x01, 0x6b, 0x3d],
    ),
    guid(
        0x8754318e,
        0xd3a9,
        0x4541,
        [0x98, 0xcf, 0x64, 0x5b, 0x50, 0xdc, 0x48, 0x74],
    ),
    guid(
        0x55050859,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    guid(
        0xc3827890,
        0x4024,
        0x474c,
        [0x98, 0xcf, 0x64, 0x5b, 0x51, 0xdc, 0x48, 0x74],
    ),
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
struct Allocator {
    object: Object,
    kind: u32,
}

/// The layout the title's inlined code reads.
#[repr(C)]
struct List {
    object: Object,
    kind: u32,
    /// The put pointer, then the plain, draw, API and unbiased API limits:
    /// all zero, so every inline check fails.
    put: [u64; 5],
    reserved: [u32; 64],
    /// State the inline code keeps for building packets; unused by us.
    graphics_root_headers: [u32; 128],
    compute_root_headers: [u32; 128],
    pipeline_shadow: [u32; 8],
    /// Newer titles' lists are larger: the title's state flush
    /// (title+0x32786) copies a pipeline's 32 bytes to +0x544..+0x564 and
    /// tests +0x548, so its layout runs past 0x560. Its size is unknown;
    /// this keeps our fields clear of whatever the title writes there.
    newer: [u32; 256],
    /// Ours, after the console layout: memory handed out by
    /// [`allocate_upload`], kept until the list is reset; the host list the
    /// calls record into (decision 0007), and the draw state the title set.
    uploads: std::sync::Mutex<Vec<Upload>>,
    #[cfg(windows)]
    host: Option<crate::host::HostList>,
    #[cfg(windows)]
    state: std::cell::UnsafeCell<crate::draw::State>,
    /// The parts of the recording before `host`, in order, each closed: the
    /// list is cut at its waits for memory values ([`cut`]).
    #[cfg(windows)]
    earlier: Vec<Part>,
    /// The waits recorded before the first work of `host`: the queue stands
    /// at them before it runs `host`.
    #[cfg(windows)]
    gate: Vec<ValueWait>,
    #[cfg(windows)]
    host_kind: windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE,
    #[cfg(all(windows, feature = "diagnostics"))]
    recording: crate::cpu_frame::Recording,
}

/// One part of a title list cut at its waits: the waits the queue stands
/// at, then the host list that runs once they are met.
#[cfg(windows)]
struct Part {
    waits: Vec<ValueWait>,
    host: crate::host::HostList,
}
const _: () = assert!(offset_of!(List, put) == 0x18);
const _: () = assert!(offset_of!(List, pipeline_shadow) + 32 == 0x560);

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn trace_recording(this: This) -> u64 {
    if this.is_null() || !crate::cpu_frame::enabled() {
        return 0;
    }
    // SAFETY: the recorder, or a packet retaining this console list, owns it.
    unsafe { (*this.cast::<List>()).recording.id() }
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) unsafe fn trace_packet(this: This, frame: Option<u32>) -> u64 {
    if this.is_null() {
        return 0;
    }
    // SAFETY: the producer packet retains this closed console list.
    unsafe { (*this.cast::<List>()).recording.tag(frame) }
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn trace_submit(this: This, queue: u64) {
    if this.is_null() {
        return;
    }
    use crate::cpu_frame::{self, Event};
    // SAFETY: the worker packet retains this closed console list.
    let recording = unsafe { &(*this.cast::<List>()).recording };
    let id = recording.id();
    cpu_frame::point(Event::SubmitList, id, queue);
    if let Some(frame) = recording.frame() {
        cpu_frame::point(Event::FrameList, id, frame);
    }
}

/// Runs `f` with the host list and draw state of a title list, if there
/// is a host GPU.
#[cfg(windows)]
pub(crate) fn with_state(
    this: This,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    with_state_on(host_list(this), this, std::any::type_name_of_val(&f), f);
}

/// As [`with_state`], for a call that only changes what the next draw or
/// dispatch binds, which records nothing until then: not counted as a title
/// call ([`crate::host::HostList::title_call`]); an indirect execution held
/// back may still be joined if the binding stays as it was
/// ([`crate::indirect::merge`]).
#[cfg(windows)]
fn with_binding(this: This, f: impl FnOnce(&mut crate::draw::State)) {
    with_state_on(host_list_held(this), this, std::any::type_name_of_val(&f), |_, s| f(s));
}

/// As [`with_state`], for a call that sets state straight onto the host
/// list and records no work (viewports, scissors, targets, the topology): a
/// mesh pipeline bound stays bound (`crate::mesh_rest`), so the state set
/// between mesh dispatches binds nothing again.
#[cfg(windows)]
fn with_set_state(this: This, f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State)) {
    let list = host_list_held(this);
    if let Some(list) = list {
        list.title_call_keeping_mesh();
    }
    with_state_on(list, this, std::any::type_name_of_val(&f), f);
}

/// As [`with_state`], with `list`, the host list of `this` as it was taken.
/// `method`: the type name of the call's closure, which names the method
/// (`VICTORY_CALL_STATS=1`, [`crate::copystat::by_method`]).
#[cfg(windows)]
fn with_state_on(
    list: Option<&crate::host::HostList>,
    this: This,
    #[cfg_attr(not(feature = "diagnostics"), allow(unused_variables))] method: &'static str,
    f: impl FnOnce(&crate::host::HostList, &mut crate::draw::State),
) {
    let Some(list) = list else { return };
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // SAFETY: the title passes one of our lists.
    let state = unsafe { &(*this.cast::<List>()).state };
    #[cfg(feature = "diagnostics")]
    let _command = {
        use crate::cpu_frame::{self, Event};
        cpu_frame::span(Event::Command, trace_recording(this), 0)
    };
    // SAFETY: the title's recording hand-off gives this thread exclusive
    // access to the console state until Close. Reset and wait cuts also
    // own the console object, and the submitter takes the state after Close.
    f(list, unsafe { &mut *state.get() });
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::recorded(started);
        crate::copystat::by_method(method, started);
    }
}

/// Set the engine-selected inputs in order with the dispatch that consumes them.
#[cfg(windows)]
pub(crate) fn compute_selection(selection: &crate::pandora_native_adapt::compute::Selection<'_>) {
    let this = selection.epoch.list.get() as This;
    with_state_on(host_list_held(this), this, "engine compute selection", |list, state| {
        if let Err(error) = list.record_engine(|recorder| recorder.identify_engine(selection.epoch)) {
            tracing::error!(%error, "engine compute selection has a different list owner");
            return;
        }
        state.select_compute(selection);
    });
}

/// Work of ours at a place in a title list (DLSS in place of the title's
/// FidelityFX upscaling, `crate::streamline`): it is given the host list
/// there and says whether it recorded into it; if it did, what the title set
/// is set again before the title's next draw or dispatch.
#[cfg(windows)]
pub(crate) type External = Box<dyn FnOnce(&crate::host::HostList) -> bool + Send>;

/// Records the external command at the caller's position in the title list.
#[cfg(windows)]
pub(crate) fn external(this: This, work: External) -> bool {
    external_ordered(this, work)
}

/// Records before the caller publishes the result to other lists.
#[cfg(windows)]
pub(crate) fn external_ordered(this: This, work: impl FnOnce(&crate::host::HostList) -> bool) -> bool {
    if host_list_held(this).is_none() {
        return false;
    }
    with_state(this, |host, state| {
        if work(host) {
            state.copied();
            state.replay(host);
        }
    });
    true
}

/// The host list behind a title list, if there is a host GPU, for a call
/// that records into it: counted as a title call, which records an
/// indirect execution held back first ([`crate::host::HostList::title_call`]).
#[cfg(windows)]
pub(crate) fn host_list<'a>(this: This) -> Option<&'a crate::host::HostList> {
    let list = host_list_held(this)?;
    list.title_call();
    Some(list)
}

/// As [`host_list`], not counted as a title call and recording nothing:
/// for an indirect execution, which may join the one held back
/// ([`crate::indirect::merge`]), and for calls that only change the binding
/// ([`with_binding`]).
#[cfg(windows)]
fn host_list_held<'a>(this: This) -> Option<&'a crate::host::HostList> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the title passes one of our lists.
    let host = unsafe { (*this.cast::<List>()).host.as_ref() };
    #[cfg(feature = "diagnostics")]
    if let Some(host) = host {
        crate::record_census::touch(&host.list);
    }
    host
}

/// The host side of a submitted list, taken from it: a queue that waits
/// for a fence runs it later, and the title may reset the list meanwhile.
/// With it go the upload memory and the dynamic descriptor slots its
/// commands name, kept until it has run.
#[cfg(windows)]
pub(crate) struct Detached {
    host: crate::host::HostList,
    _uploads: Vec<Upload>,
    _state: crate::draw::State,
}

#[cfg(windows)]
impl Detached {
    pub(crate) fn host(&self) -> &crate::host::HostList {
        &self.host
    }

    /// Releases only dynamic descriptor slots after the host fence completes.
    pub(crate) fn release_landed_slots(&mut self) {
        self._state.release_landed_slots();
    }

    /// Releases this list's dynamic descriptor slots once its GPU submission
    /// has completed, without waiting for the full `bury_lag` allocator delay.
    pub(crate) fn release_tables(&mut self) {
        // The submitted host recording was taken from the title list.
        self._state.tables_done(true);
        self.host.release_native_descriptors();
        self.host.release_recording_uses();
    }

    /// Gives the list's scratch chunks to the next lists once its submission has landed
    /// ([`crate::host::HostList::release_scratch`]), like [`Self::release_tables`].
    pub(crate) fn release_scratch(&self) {
        self.host.release_scratch();
    }
}

/// A host list that has run and waits to be used again, the bytes of
/// upload memory it keeps, and when it was put there ([`idle_trim`]).
#[cfg(windows)]
struct Idle(crate::host::HostList, u64, u64);

// SAFETY: D3D12 objects are free-threaded, and an idle list is touched by
// nobody until it is taken out again.
#[cfg(windows)]
unsafe impl Send for Idle {}

/// Host lists that have run, reset and ready to record: the host side of
/// a list a queue held, or of a part of a list cut at a wait, is taken
/// from the title's list at its submission, and the title's list needs
/// another. Each was made new and thrown away after its run: a hundred a
/// frame in gameplay, each two command allocators and two lists, and for
/// four in ten a budget and an argument buffer (run 61: "104 host lists
/// made 21.2 ms" a frame, and the graphics kernel's time to free them).
#[cfg(windows)]
static IDLE: std::sync::Mutex<(Vec<Idle>, u64)> = std::sync::Mutex::new((Vec::new(), 0));

/// The most host lists kept idle (128 were too few: flights land several at
/// a time, so lists were thrown away and others made in the same frame, with
/// their preludes and buffers, 12 % of the submitting thread in the opening,
/// profile cpu-1), and the most upload memory they may keep
/// between them (a list keeps scratch chunks over a reset only while lists
/// do not share them, `VICTORY_SCRATCH_POOL=0`).
#[cfg(windows)]
const IDLE_MOST: (usize, u64) = (512, 256 << 20);

/// For the memory bench (`crate::host::membench`) and the owners' meter:
/// the host lists idle in [`IDLE`] and the scratch bytes they keep.
#[cfg(all(windows, any(test, feature = "diagnostics")))]
pub(crate) fn idle() -> (usize, u64) {
    let idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
    (idle.0.len(), idle.1)
}

/// Drop old excess lists only under pressure. Recent lists and a small warm
/// reserve stay reusable; only reset, GPU-complete lists are in IDLE.
#[cfg(windows)]
pub(crate) fn trim_idle(now: u64) {
    const WARM: usize = 16;
    const REST_MS: u64 = 2_000;
    let retired = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        // Share the upstream age calculation; pressure adds a warm reserve.
        let n = stale(idle.0.iter().map(|entry| entry.2), now, REST_MS)
            .min(idle.0.len().saturating_sub(WARM));
        let retired: Vec<Idle> = idle.0.drain(..n).collect();
        idle.1 -= retired.iter().map(|entry| entry.1).sum::<u64>();
        retired
    };
    TRIMMED_LISTS.fetch_add(retired.len() as u64, std::sync::atomic::Ordering::Relaxed);
    // Releasing D3D12 objects and returning scratch must not hold the pool lock.
    drop(retired);
}

// Idle-list trim: memory stack by skornuta (skornuta/victory-memory-stack 57fb136, GPL-3.0),
// patch 13 (and the idle trim of its base).

/// Idle lists destroyed by [`idle_trim`] since the start.
#[cfg(windows)]
pub(crate) static TRIMMED_LISTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// After how many seconds an idle list nobody took is destroyed, with its
/// command allocators: `VICTORY_LIST_POOL_IDLE_S=<seconds>`, or with
/// `VICTORY_ALLOCATOR_TRIM=1` its time (`crate::host::allocator_trim`);
/// neither: never, as before. The pool is last in, first out, so the
/// oldest entries are the surplus of a spike.
#[cfg(windows)]
fn idle_trim() -> Option<u64> {
    static S: std::sync::OnceLock<Option<u64>> = std::sync::OnceLock::new();
    *S.get_or_init(|| {
        std::env::var("VICTORY_LIST_POOL_IDLE_S")
            .ok()
            .and_then(|v| v.trim().parse().ok())
            .filter(|&s| s > 0)
            .or_else(crate::host::allocator_trim)
    })
}

/// How many of the first of `pushed_at` (oldest first) are older than
/// `max_age` at `now`.
#[cfg(windows)]
fn stale(pushed_at: impl Iterator<Item = u64>, now: u64, max_age: u64) -> usize {
    pushed_at.take_while(|&t| now.saturating_sub(t) > max_age).count()
}

/// Whether host lists that have run are used again (on by default;
/// `VICTORY_LIST_POOL=0`: each is made new and thrown away, as before).
#[cfg(windows)]
fn pools() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_POOL").is_none_or(|v| v != "0"))
}

/// Whether a submitted list is left without a host list until its reset
/// (`VICTORY_LIST_LAZY=0`: it gets a new one at once, as before). Every list
/// held one at all times, recording or not, each with two command allocators
/// that keep their largest recording over a reset. Left without one, the
/// lists that do not record hold nothing, and the pool ([`IDLE_MOST`]) caps
/// the rest.
///
/// A host list exists for a recording, from its reset to the end of its run
/// on the card. With the title's calls written down ([`thin`]) the lists
/// that held one meanwhile are ours, the ones the recordings are translated
/// on: each got a new host list at its submission, open, for a reset that
/// then closed it and reset it anew (218 a frame "closed after all" in run
/// N290-I18D, none found as it was left), and kept it while it waited for
/// its next recording. 2,002 host lists were alive in that run. One costs
/// 0.77 MB of the process's commit from its allocator's first recording on
/// (RTX 5090: 0.48 MB of the process heap, 0.27 MB of command memory shared
/// with the card; `procmem::owners`' measurement), before what it records.
#[cfg(windows)]
fn lazy() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_LIST_LAZY").is_none_or(|v| v != "0"))
}

/// A host list open for recording: one that has run, as a title's list is
/// after its reset, or a new one.
#[cfg(windows)]
fn fresh_list(kind: windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE) -> Option<crate::host::HostList> {
    let idle = {
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        let taken = if crate::host::pandora_async_compute::enabled() {
            idle.0.iter().rposition(|Idle(list, _, _)| list.kind == kind).map(|i| idle.0.remove(i))
        } else {
            idle.0.pop()
        };
        if let Some(Idle(_, bytes, _)) = &taken {
            idle.1 -= bytes;
        }
        taken
    };
    match idle {
        Some(Idle(list, _, _)) => Some(list),
        None => crate::host::host().and_then(|h| h.new_list_of(kind).ok()),
    }
}

/// The host sides of lists whose submission has run (submissions are
/// waited for; `ran` names the ones it ran, by their place in `lists`):
/// what they held is let go, as before, and the host lists are reset and
/// kept for [`fresh_list`].
#[cfg(windows)]
pub(crate) fn recycle(lists: Vec<Detached>, ran: &[usize]) {
    if !pools() {
        for &i in ran {
            if let Some(item) = lists.get(i) {
                item.host.recycle_read_backs();
            }
        }
        return;
    }
    for (i, Detached { host, _uploads, _state }) in lists.into_iter().enumerate() {
        // The descriptor slots and the upload memory its commands named.
        drop(_state);
        drop(_uploads);
        if !ran.contains(&i) {
            continue;
        }
        if IDLE.lock().unwrap_or_else(|e| e.into_inner()).0.len() >= IDLE_MOST.0 {
            // Its submission has run: its prelude and read-backs serve another list.
            host.give_prelude();
            host.recycle_read_backs();
            continue;
        }
        // As the title's reset does: what the list kept for its commands
        // goes, its allocators stay.
        host.reset();
        let bytes = host.scratch_kept();
        let mut idle = IDLE.lock().unwrap_or_else(|e| e.into_inner());
        if idle.0.len() < IDLE_MOST.0 && idle.1 + bytes <= IDLE_MOST.1 {
            let now = crate::host::now_ms();
            idle.0.push(Idle(host, bytes, now));
            idle.1 += bytes;
            // With `VICTORY_ALLOCATOR_TRIM=1` (memory stack by skornuta,
            // skornuta/victory-memory-stack 57fb136, GPL-3.0): lists the
            // frames did not need for that long are destroyed, with their
            // allocators. Their submissions have run, as every idle list's.
            if let Some(secs) = idle_trim() {
                let n = stale(idle.0.iter().map(|i| i.2), now, secs * 1000);
                let gone: Vec<Idle> = idle.0.drain(..n).collect();
                idle.1 -= gone.iter().map(|i| i.1).sum::<u64>();
                TRIMMED_LISTS.fetch_add(n as u64, std::sync::atomic::Ordering::Relaxed);
                drop(idle);
                drop(gone);
            }
        }
    }
}

/// A wait for a memory value recorded into list `this`, with waits cut
/// into host lists. On the console the queue runs the
/// list up to the wait, stands there until the value is in memory, and
/// runs on; the list's bottom-of-pipe writes before the wait are done by
/// then, and other queues may be waiting for exactly those. So the
/// recording is cut here: the host list so far is closed and kept as a
/// part of its own ([`Part`]), the title's calls record into a new host
/// list from here on, and the wait stands before that one. A submission
/// then gives the queue the parts in order ([`detach_parts`]).
///
/// A wait before any work (the first call after a reset, or a wait right
/// after another) cuts nothing: it joins the waits before the current
/// host list.
/// shortcut: a bottom-of-pipe write is done when its part has run, not at
/// its place in the part: a queue waiting for it starts later than on the
/// console, never earlier, and nothing can wait for itself that way (a
/// part has no wait after its first work).
#[cfg(windows)]
fn cut(this: This, wait: ValueWait) {
    if this.is_null() {
        return;
    }
    // SAFETY: the title passes one of our lists; a list is recorded by one
    // thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    if current.untouched() {
        list.gate.push(wait);
        return;
    }
    let Some(fresh) = fresh_list(list.host_kind) else {
        // shortcut: without a new host list the wait stands before the part
        // it was recorded in.
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("no host list for the part after a wait: the wait moves to the part's start"));
        list.gate.push(wait);
        return;
    };
    current.close();
    static CUTS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
    if CUTS.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 4 {
        tracing::info!(parts = list.earlier.len() + 2, "a list is cut at a wait for a memory value");
    }
    if let Some(done) = list.host.replace(fresh) {
        let waits = std::mem::replace(&mut list.gate, vec![wait]);
        list.earlier.push(Part { waits, host: done });
    }
    // What the title set so far, on the new host list.
    if let Some(host) = list.host.as_ref() {
        list.state.get_mut().replay(host);
    }
}

/// What a queue is given for submitted lists that were cut at their waits:
/// the waits it stands at, the host lists it runs once they are met, and
/// the order those run in.
#[cfg(windows)]
pub(crate) type Parts = Vec<(Vec<ValueWait>, Vec<Detached>, Vec<usize>)>;

/// Takes the host sides of the submitted `lists`, part by part ([`cut`]),
/// and leaves each list a new host list for its next reset. What comes
/// back is in the order the queue runs it: a
/// new entry starts at every part that has waits; host lists without
/// waits join the entry before them. The list's upload memory and draw
/// state (its dynamic descriptor slots) go with its last part, which runs
/// last.
/// shortcut: a list the submission names a second time runs again only if
/// it has one part and that part is in the entry being filled; otherwise
/// the second naming is dropped (logged once).
#[cfg(windows)]
pub(crate) fn detach_parts(lists: &[This]) -> Parts {
    let mut parts: Parts = vec![(Vec::new(), Vec::with_capacity(lists.len()), Vec::with_capacity(lists.len()))];
    // The lists taken: where its one host list is (entry, place), or none
    // for a list of several parts.
    let mut seen: Vec<(This, Option<(usize, usize)>)> = Vec::with_capacity(lists.len());
    for &this in lists {
        if this.is_null() {
            continue;
        }
        if let Some(&(_, at)) = seen.iter().find(|(t, _)| *t == this) {
            match at {
                Some((entry, place)) if entry + 1 == parts.len() => parts[entry].2.push(place),
                _ => {
                    static ONCE: std::sync::Once = std::sync::Once::new();
                    ONCE.call_once(|| {
                        tracing::warn!("a list named twice by a submission that waits for memory values runs once")
                    });
                }
            }
            continue;
        }
        let spare = if lazy() {
            None
        } else {
            // SAFETY: one of our submitted lists, exclusively accessed here.
            let kind = unsafe { (*this.cast::<List>()).host_kind };
            let Some(fresh) = fresh_list(kind) else {
                continue;
            };
            // A new host list is open; the title's next call on its list is a
            // reset, which finds it so (or wants it closed).
            fresh.leave_open();
            Some(fresh)
        };
        // SAFETY: one of our lists, closed and submitted: nothing records
        // into it until the title resets it.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        let Some(host) = std::mem::replace(&mut list.host, spare) else {
            continue;
        };
        // (Submitted again without a reset: it runs closed, empty.)
        host.close_if_left_open();
        let earlier = std::mem::take(&mut list.earlier);
        let gate = std::mem::take(&mut list.gate);
        let uploads = std::mem::take(&mut *list.uploads.lock().unwrap_or_else(|e| e.into_inner()));
        let state = std::mem::take(list.state.get_mut());
        let single = earlier.is_empty() && gate.is_empty();
        let mut push_part = |waits: Vec<ValueWait>, detached: Detached| -> (usize, usize) {
            let after_label = parts.last().and_then(|(_, taken, _)| taken.last())
                .is_some_and(|last| last.host().native_label().is_some());
            if !waits.is_empty() || after_label {
                parts.push((waits, Vec::new(), Vec::new()));
            }
            let entry = parts.len() - 1;
            let (_, taken, order) = &mut parts[entry];
            let place = taken.len();
            order.push(place);
            taken.push(detached);
            (entry, place)
        };
        let last = if single {
            Some(push_part(
                gate,
                Detached {
                    host,
                    _uploads: uploads,
                    _state: state,
                },
            ))
        } else {
            for part in earlier {
                push_part(
                    part.waits,
                    Detached {
                        host: part.host,
                        _uploads: Vec::new(),
                        _state: Default::default(),
                    },
                );
            }
            Some(push_part(
                gate,
                Detached {
                    host,
                    _uploads: uploads,
                    _state: state,
                },
            ))
        };
        seen.push((this, if single { last } else { None }));
    }
    // (The first entry is empty if the first list begins with a wait.)
    parts.retain(|(_, taken, _)| !taken.is_empty());
    parts
}

pub(crate) extern "system" fn create_allocator(
    _: This,
    kind: u32,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    let allocator = Box::new(Allocator {
        object: Object::new(&ALLOCATOR_FUNCTIONS),
        kind,
    });
    object::hand_out(ALLOCATOR, allocator, iid, &ALLOCATOR_IIDS, out)
}

/// Lists start open, as in D3D12.
pub(crate) extern "system" fn create_list(
    _: This,
    _nodes: u32,
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    new_list(kind, allocator, pipeline, iid, out)
}

/// The console's list creation: type, flags, node mask and barrier batch
/// size in a description.
#[repr(C)]
#[derive(Debug)]
pub(crate) struct ListDesc {
    kind: u32,
    flags: u32,
    nodes: u32,
    barrier_batch: u32,
}

pub(crate) extern "system" fn create_list_x(
    _: This,
    desc: *const ListDesc,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    tracing::debug!(?desc, "console command list");
    new_list(desc.kind, allocator, pipeline, iid, out)
}

/// `pipeline` is the list's initial pipeline (null: none), bound until the
/// title sets another, as after a reset.
fn new_list(
    kind: u32,
    allocator: This,
    pipeline: This,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    tracing::debug!(kind, "command list");
    #[cfg(windows)]
    crate::pipeline::prepare_bind(pipeline);
    // The checked console creation call carries the engine list kind.
    #[cfg(windows)]
    let compute = crate::host::pandora_async_compute::enabled()
        && kind == crate::host::pandora_async_compute::TITLE_COMPUTE;
    #[cfg(not(windows))]
    let compute = false;
    object::hand_out(LIST, boxed(kind, pipeline, compute), iid, &LIST_IIDS, out)
}

/// Each console list holds the native recording selected at creation.
fn boxed(kind: u32, pipeline: This, compute: bool) -> Box<List> {
    #[cfg(not(windows))]
    let _ = compute;
    #[cfg(windows)]
    let host_kind = if compute {
        windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE
    } else {
        windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_DIRECT
    };
    let list = Box::new(List {
        object: if crate::device::newer() {
            Object::new(&NEWER_LIST_FUNCTIONS)
        } else {
            Object::new(&LIST_FUNCTIONS)
        },
        kind,
        put: [0; 5],
        reserved: [0; 64],
        graphics_root_headers: [0; 128],
        compute_root_headers: [0; 128],
        pipeline_shadow: [0; 8],
        newer: [0; 256],
        uploads: Default::default(),
        #[cfg(windows)]
        host: crate::host::host().and_then(|h| match h.new_list_of(host_kind) {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::warn!(error = %e, "no host command list");
                None
            }
        }),
        #[cfg(windows)]
        state: {
            let mut state = crate::draw::State::default();
            state.set_pipeline(pipeline);
            std::cell::UnsafeCell::new(state)
        },
        #[cfg(windows)]
        earlier: Vec::new(),
        #[cfg(windows)]
        gate: Vec::new(),
        #[cfg(windows)]
        host_kind,
        #[cfg(all(windows, feature = "diagnostics"))]
        recording: Default::default(),
    });
    #[cfg(not(windows))]
    let _ = pipeline;
    list
}

extern "system" fn allocator_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    let found = object::is(iid, &ALLOCATOR_IIDS).then_some(this);
    object::answer(ALLOCATOR, iid, found, out)
}
extern "system" fn allocator_release(this: This) -> u32 {
    object::release_boxed::<Allocator>(this)
}
/// Nothing is recorded, so there is nothing to free.
extern "system" fn allocator_reset(_: This) -> HRESULT {
    S_OK
}

extern "system" fn list_query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(LIST, iid, object::is(iid, &LIST_IIDS).then_some(this), out)
}
extern "system" fn list_release(this: This) -> u32 {
    object::release_boxed::<List>(this)
}
extern "system" fn list_type(this: This) -> u32 {
    // SAFETY: `this` is one of our lists.
    unsafe { (*this.cast::<List>()).kind }
}
/// `VICTORY_LIST_PUT_CHECK=1`: logs the first time a list's put pointer
/// or a limit is not zero at its Close, Reset or submission, with the
/// title's caller; `=2` also sets them back to zero. Off: 0.
fn put_check() -> u8 {
    static ON: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *ON.get_or_init(|| match std::env::var("VICTORY_LIST_PUT_CHECK").as_deref() {
        Ok("1") => 1,
        Ok("2") => 2,
        _ => 0,
    })
}

/// [`put_check`] for each list at `at`, called from the title's own call.
#[inline(never)]
pub(crate) fn check_put(lists: &[This], at: &str) {
    let on = put_check();
    if on == 0 {
        return;
    }
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    for &this in lists {
        if this.is_null() {
            continue;
        }
        let list = this.cast_mut().cast::<List>();
        // SAFETY: one of our lists; the title's inlined code writes these
        // words behind our back, so they are read as memory.
        let put = unsafe { std::ptr::read_volatile(&raw const (*list).put) };
        if put == [0; 5] {
            continue;
        }
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if !seen.contains(&(this as usize)) {
            seen.push(this as usize);
            tracing::warn!(
                at,
                list = ?this,
                // SAFETY: as above.
                kind = unsafe { (*list).kind },
                put = format_args!("{:#x?}", put),
                caller = crate::object::caller(2),
                zeroed = on == 2,
                "a list's put pointer or limit is not zero"
            );
        }
        if on == 2 {
            // SAFETY: as above.
            unsafe { std::ptr::write_volatile(&raw mut (*list).put, [0; 5]) };
        }
    }
}

extern "system" fn close(this: This) -> HRESULT {
    let _called = crate::timeline::span("the title's Close");
    #[cfg(all(windows, feature = "diagnostics"))]
    let trace = {
        use crate::cpu_frame::{self, Event};
        let id = trace_recording(this);
        cpu_frame::point(Event::RecordEnd, id, 0);
        cpu_frame::span(Event::Close, id, 0)
    };
    check_put(&[this], "Close");
    #[cfg(windows)]
    crate::pandora_unified::publish();
    #[cfg(windows)]
    if let Some(host) = host_list(this) {
        host.close();
    }
    #[cfg(all(windows, feature = "diagnostics"))]
    drop(trace);
    S_OK
}
extern "system" fn reset(this: This, allocator: This, pipeline: This) -> HRESULT {
    if allocator.is_null() {
        return E_INVALIDARG;
    }
    let _called = crate::timeline::span("the title's list Reset");
    check_put(&[this], "Reset");
    // Every submission of the list has run (submissions are waited for).
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).clear();
    // The parts of a recording that was cut and never submitted go with it
    // (a submission takes the parts it runs).
    #[cfg(windows)]
    {
        // SAFETY: the title passes one of our lists, and neither records
        // into it nor submits it during its reset.
        let list = unsafe { &mut *this.cast_mut().cast::<List>() };
        #[cfg(feature = "diagnostics")]
        if crate::cpu_frame::enabled() {
            list.recording.begin();
        }
        list.earlier.clear();
        list.gate.clear();
        // Left without a host list at its submission (`lazy`): it takes one
        // now, as a submission would have left it.
        if list.host.is_none()
            && let Some(fresh) = fresh_list(list.host_kind)
        {
            fresh.leave_open();
            list.host = Some(fresh);
        }
    }
    #[cfg(windows)]
    // Reset owns the recorder but emits no title command. Counting it as a
    // recording call marks every fresh host list as used and makes reset
    // close and reopen an empty native list on the engine recorder.
    with_state_on(host_list_held(this), this, "list reset", |host, state| {
        // [nv-draw] The host list's part and ours (`VICTORY_CALL_STATS=1`).
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        host.reset();
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("reset.host", &mut mark);
        state.reset(pipeline);
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("reset.state", &mut mark);
    });
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    crate::pipeline::prepare_bind(pipeline);
    #[cfg(not(windows))]
    let _ = this;
    S_OK
}

/// A resource barrier as titles pass it: type, flags, then a resource and
/// either a subresource and two states (transition) or a second resource
/// (aliasing). The same layout as the host's.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct Barrier {
    kind: u32,
    flags: u32,
    first: This,
    second: u64,
    last: u64,
}

/// The barrier on host resources, or `None` if it names a resource the host
/// GPU does not have (buffers so far).
#[cfg(windows)]
fn host_barrier(list: &crate::host::HostList, b: &Barrier) -> Option<Barrier> {
    use windows::core::Interface;
    let host = |r: This| {
        let copy = crate::resource::host_copy(r)?;
        let raw = copy.texture.as_raw().cast_const().cast();
        list.keep_texture(copy);
        Some(raw)
    };
    match b.kind {
        0 => {
            if crate::resource::native_tr(b.first) {
                // Actual uses determine native TR state. A transition can
                // also describe the alias the title has finished using.
                return None;
            }
            // A split barrier's first half: its second half transitions.
            const BEGIN_ONLY: u32 = 1;
            if b.flags & BEGIN_ONLY != 0 {
                return None;
            }
            // shortcut: whole resources, from the state the list tracked
            // (`HostList::transition`); subresources are not told apart.
            let wanted = crate::host::texture_state(b.last as u32);
            let (texture, before, after) = list.transition(b.first, wanted)?;
            Some(Barrier {
                kind: 0,
                flags: 0,
                first: texture.as_raw().cast_const().cast(),
                second: 0xffff_ffff | (u64::from(before) << 32),
                last: u64::from(after),
            })
        }
        1 if crate::resource::native_tr(b.second as This) => {
            if let Some(copy) = crate::resource::tr_buffer(b.second as This)
                .or_else(|| crate::resource::host_copy(b.second as This))
            {
                crate::pandora_tr::title_activation();
                list.touch_tr(&copy);
            }
            None
        }
        1 if crate::resource::native_tr(b.first) => None,
        1 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                host(b.first)?
            },
            second: if b.second == 0 {
                0
            } else {
                host(b.second as This)? as u64
            },
            ..*b
        }),
        // A native TR buffer has no shadow to stand in for its UAV ordering.
        2 if crate::resource::tr_buffer(b.first).is_some() => Some(UAV_BARRIER),
        2 => Some(Barrier {
            first: if b.first.is_null() {
                b.first
            } else {
                // A depth texture's unordered access is its colour twin's
                // (the host gives the depth texture none): the barrier is
                // on the texture shaders write.
                match crate::resource::twin_resource(b.first) {
                    Some(twin) => twin.as_raw().cast_const().cast(),
                    None => host(b.first)?,
                }
            },
            ..*b
        }),
        _ => None,
    }
}

/// An unordered access barrier on every resource: earlier shader writes
/// finish before later work reads or writes.
const UAV_BARRIER: Barrier = Barrier {
    kind: 2,
    flags: 0,
    first: std::ptr::null(),
    second: 0,
    last: 0,
};

/// Whether a full wait recorded now in the title list `this` has anything
/// to wait for (`crate::draw::State::wait_needed`).
#[cfg(windows)]
fn wait_needed(this: This) -> bool {
    let mut needed = true;
    with_state(this, |list, state| needed = state.wait_needed(list));
    needed
}

/// `VICTORY_BARRIER_STATS`: the title's wait for shader writes just recorded on `this`
/// (`global`: for every resource).
#[cfg(windows)]
fn title_wait(this: This, global: bool) {
    if crate::barstat::on() {
        with_state(this, |_, state| state.bar.wait(global));
    }
}

/// Returns the console's barrier "actions" (none).
extern "system" fn barrier(this: This, count: u32, barriers: *const Barrier) -> u32 {
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::record_census::count("title", "barrier", 1);
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && !barriers.is_null()
    {
        if count > 0 {
            with_state(this, |_, state| state.synced());
        }
        // SAFETY: the title passes `count` barriers.
        let barriers = unsafe { std::slice::from_raw_parts(barriers, count as usize) };
        // GPU-resolved descriptors: the title's declarations of unordered
        // access to textures whose writes are followed, each texture once a
        // call (`crate::pandora_gpu_desc::declared`; a split barrier's second half).
        if crate::pandora_gpu_desc::active() {
            const BEGIN_ONLY: u32 = 1;
            const UNORDERED_ACCESS: u64 = 0x8;
            let told = |b: &Barrier| b.kind == 0 && b.flags & BEGIN_ONLY == 0;
            let mut replay = false;
            for (k, b) in barriers.iter().enumerate().filter(|(_, b)| told(b)) {
                if barriers[..k].iter().any(|e| told(e) && e.first == b.first) || !crate::pandora_gpu_desc::follows_writes(b.first) {
                    continue;
                }
                let same = || barriers[k..].iter().filter(|e| told(e) && e.first == b.first);
                let before = same().any(|e| (e.second >> 32) & UNORDERED_ACCESS != 0);
                let after = same().any(|e| e.last & UNORDERED_ACCESS != 0);
                replay |= crate::pandora_gpu_desc::declared(list, b.first, before, after);
            }
            for b in barriers.iter().filter(|b| b.kind == 2 && !b.first.is_null() && crate::texback::wanted(b.first)) {
                crate::pandora_gpu_desc::declared(list, b.first, true, true);
            }
            if replay {
                with_state(this, |list, state| state.replay(list));
            }
        }
        let needs_uav = barriers.iter().any(|b| {
            b.kind != 1 && !b.first.is_null() && crate::resource::buffer_bytes(b.first).is_some()
                && !crate::resource::native_tr(b.first)
        }) && wait_needed(this);
        let submit = |slice: &[Barrier]| {
            if slice.iter().any(|h| h.kind == 2) {
                title_wait(this, slice.iter().any(|h| h.kind == 2 && h.first.is_null()));
            }
            if slice.is_empty() {
                return;
            }
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            const _: () = assert!(size_of::<Barrier>() == size_of::<D3D12_RESOURCE_BARRIER>());
            // SAFETY: the same layout; borrowed resource pointers, never
            // released through this slice.
            let host = unsafe {
                std::slice::from_raw_parts(
                    slice.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                    slice.len(),
                )
            };
            if crate::pandora_native_adapt::commands::engine_barriers() {
                if let Err(error) = list.record_engine(|recorder| {
                    recorder.engine_commands()?.title_barriers(host);
                    Ok(())
                }) {
                    crate::host::fail(format_args!("could not record explicit engine barriers ({error})"));
                }
            } else {
                // SAFETY: an open list and live resources.
                unsafe { crate::barstat::rb_title(&list.list, host) };
            }
        };
        // With `VICTORY_NARROW_BARRIERS` (`legacy`), skip read-only buffer
        // transitions and split-barrier begins, and scope write-involving
        // buffer barriers to all overlapping host buffer copies.
        if crate::pandora_tr::enabled() && barriers.iter().any(|b| {
            b.kind == 1 && (crate::resource::native_tr(b.first) || crate::resource::native_tr(b.second as This))
        }) {
            for b in barriers {
                if let Some(host) = host_barrier(list, b) {
                    submit(&[host]);
                }
            }
            if needs_uav {
                submit(&[UAV_BARRIER]);
            }
        } else if crate::host::place::narrow_legacy() {
            let mut host: Vec<Barrier> = barriers
                .iter()
                .filter_map(|b| host_barrier(list, b))
                .collect();
            use std::sync::atomic::Ordering::Relaxed;
            use windows::Win32::Graphics::Direct3D12::*;
            use windows::core::Interface;
            const BEGIN_ONLY: u32 = 1;
            let enhanced = crate::host::host().is_some_and(crate::host::place::enhanced_barriers);
            let (mut skipped, mut narrowed, mut need_global) = (0u64, 0u64, false);
            let mut enhanced_bufs: Vec<D3D12_BUFFER_BARRIER> = Vec::new();
            let mut seen_bufs: Vec<This> = Vec::new();
            for b in barriers {
                if b.kind == 1 || b.first.is_null() {
                    continue;
                }
                let Some((data, size)) = crate::resource::buffer_bytes(b.first) else {
                    continue;
                };
                if crate::resource::native_tr(b.first) {
                    need_global |= b.kind == 2 || buffer_transition_needs_uav((b.second >> 32) as u32, b.last as u32);
                    continue;
                }
                if b.kind == 0
                    && (b.flags & BEGIN_ONLY != 0
                        || !buffer_transition_needs_uav((b.second >> 32) as u32, b.last as u32))
                {
                    skipped += 1;
                    continue;
                }
                let shadows = crate::shadow::peek_overlapping(data as u64, size);
                if !shadows.is_empty() {
                    for shadow in shadows {
                        let raw = shadow.buffer.as_raw().cast_const().cast();
                        if enhanced {
                            if !seen_bufs.contains(&raw) {
                                seen_bufs.push(raw);
                                list.keep(&shadow.buffer);
                                enhanced_bufs.push(D3D12_BUFFER_BARRIER {
                                    SyncBefore: D3D12_BARRIER_SYNC_ALL,
                                    SyncAfter: D3D12_BARRIER_SYNC_ALL,
                                    AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                                    AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                                    pResource: std::mem::ManuallyDrop::new(Some(shadow.buffer.clone())),
                                    Offset: 0,
                                    Size: u64::MAX,
                                });
                            }
                        } else if !host.iter().any(|h| h.kind == 2 && h.first == raw) {
                            list.keep(&shadow.buffer);
                            host.push(Barrier {
                                kind: 2,
                                flags: 0,
                                first: raw,
                                second: 0,
                                last: 0,
                            });
                        }
                    }
                    narrowed += 1;
                } else {
                    need_global = true;
                }
            }
            if skipped > 0 {
                crate::host::place::NARROW_STATS[4].fetch_add(skipped, Relaxed);
            }
            if narrowed > 0 {
                crate::host::place::NARROW_STATS[5].fetch_add(narrowed, Relaxed);
            }
            if !enhanced_bufs.is_empty() {
                let emitted = if let Ok(list7) = list.list.cast::<ID3D12GraphicsCommandList7>() {
                    let group = [D3D12_BARRIER_GROUP {
                        Type: D3D12_BARRIER_TYPE_BUFFER,
                        NumBarriers: enhanced_bufs.len() as u32,
                        Anonymous: D3D12_BARRIER_GROUP_0 {
                            pBufferBarriers: enhanced_bufs.as_ptr(),
                        },
                    }];
                    // SAFETY: open list; buffer resources are kept alive on `list` and in `enhanced_bufs`.
                    unsafe { gpu_barriers!(list7, Barrier, &group, true) };
                    true
                } else {
                    false
                };
                for b in &mut enhanced_bufs {
                    // SAFETY: each entry was created with `ManuallyDrop::new(Some(clone))` once.
                    unsafe { std::mem::ManuallyDrop::drop(&mut b.pResource) };
                }
                if !emitted {
                    need_global = true;
                }
            }
            if need_global {
                host.push(UAV_BARRIER);
                crate::host::place::NARROW_STATS[6].fetch_add(1, Relaxed);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
            }
            submit(&host);
        } else {
            // Every other batch goes through one list, short ones too: with
            // the second wave, a stack array for short batches made foliage
            // vanish. Seen in play, not yet understood.
            let mut host: Vec<Barrier> = barriers
                .iter()
                .filter_map(|b| host_barrier(list, b))
                .collect();
            if needs_uav {
                host.push(UAV_BARRIER);
                #[cfg(feature = "diagnostics")]
                crate::copystat::add(crate::copystat::C::WaitsForBuffers, 1);
            }
            submit(&host);
        }
    }
    0
}

/// Moves a title texture's host copy to `state` in the list, if needed.
#[cfg(windows)]
pub(crate) fn ensure_state(list: &crate::host::HostList, resource: This, state: u32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    // Engine SRVs promote for reads and decay before a copy-queue upload.
    if crate::resource::engine_texture(resource) {
        return;
    }
    if let Some((texture, before, state)) = list.transition(resource, state) {
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: an open list and a live texture.
        unsafe { crate::barstat::rb(&list.list, &[barrier]) };
    }
}

#[cfg(windows)]
const COPY_DEST: u32 = 0x400;
#[cfg(windows)]
const COPY_SOURCE: u32 = 0x800;

/// `len` bytes at `offset` of a title buffer, if they are inside it.
#[cfg(windows)]
fn buffer_range(buffer: This, offset: u64, len: u64) -> Option<*mut u8> {
    let (data, size) = crate::resource::buffer_bytes(buffer)?;
    let end = offset.checked_add(len)?;
    if end > size {
        tracing::warn!(offset, len, size, "copy outside its buffer");
        return None;
    }
    // Native TR buffers use an address in a VA-only reservation.
    Some(data.wrapping_add(offset as usize))
}

/// Copies a range with a native TR endpoint. Only the legacy endpoint may
/// need upload, shadow tracking, or an explicit CPU readback.
#[cfg(windows)]
pub(crate) fn copy_tr_buffer(
    list: &crate::host::HostList, to: *mut u8, from: *const u8, len: u64,
    dst: Option<std::sync::Arc<crate::resource::HostTexture>>,
    src: Option<std::sync::Arc<crate::resource::HostTexture>>,
    readback: bool,
) -> Option<()> {
    use windows::Win32::Graphics::Direct3D12::*;
    if len == 0 {
        return Some(());
    }
    let host = crate::host::host()?;
    let mapped_src = if src.is_none() {
        crate::pandora_unified::find(from as u64, len)
    } else {
        None
    };
    let (from_gpu, from_offset) = if let Some(src) = &src {
        (src.texture.clone(), src.tr.as_ref()?.offset(from as u64))
    } else if let Some(native) = &mapped_src {
        (native.buffer.clone(), native.offset(from as u64))
    } else if crate::pandora_unified::overlaps(from as usize, len as usize) {
        return None;
    } else if let Some(buffer) = list.place_source(from as usize, len as usize) {
        (buffer, 0)
    } else {
        let (buffer, map) = list.upload(host, len)?;
        list.defer_fill_buffer(&buffer, map, from, len as usize);
        (buffer, 0)
    };
    if let Some(dst) = &dst {
        let offset = dst.tr.as_ref()?.offset(to as u64);
        let overlaps = src.as_ref().and_then(|src| src.tr.as_ref())
            .is_some_and(|src| dst.tr.as_ref().is_some_and(|dst| dst.overlaps(src)));
        if overlaps {
            let between = list.between(host, len)?;
            let _ = list.use_tr(src.as_ref()?, COPY_SOURCE);
            // SAFETY: open list, live resources and bounds checked by caller.
            unsafe {
                gpu_mark!(&list.list, Ours, "TR copy scratch");
                gpu_command!(list.list, Copy, CopyBufferRegion(&between, 0, &from_gpu, from_offset, len));
                crate::barstat::rb(&list.list, &[crate::host::transition(
                    &between, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
                )]);
            }
            let _ = list.use_tr(dst, COPY_DEST);
            gpu_mark!(&list.list, Title, "copy");
            list.transfer_buffer(&dst.texture, offset, &between, 0, len).then_some(())?;
        } else {
            if let Some(src) = &src {
                let _ = list.use_tr(src, COPY_SOURCE);
            }
            let _ = list.use_tr(dst, COPY_DEST);
            // The mapped source and the TR resource own distinct storage.
            // Copy directly between them with the mapped source's range.
            let sync = D3D12_BARRIER_SYNC_COPY;
            let access = D3D12_BARRIER_ACCESS_COPY_SOURCE;
            if let Some(native) = &mapped_src {
                list.keep_unified(native);
                crate::host::place::unified_barrier(&list.list, &from_gpu, sync, access, true);
            }
            gpu_mark!(&list.list, Title, "copy");
            let copied = list.transfer_buffer(&dst.texture, offset, &from_gpu, from_offset, len);
            if mapped_src.is_some() {
                crate::host::place::unified_barrier(&list.list, &from_gpu, sync, access, false);
            }
            copied.then_some(())?;
        }
    } else {
        let _ = list.use_tr(src.as_ref()?, COPY_SOURCE);
        if let Some(native) = crate::pandora_unified::find(to as u64, len) {
            use crate::host::place::unified_barrier;
            list.keep_unified(&native);
            list.note_buffer_access(&native, true);
            let sync = D3D12_BARRIER_SYNC_COPY;
            let access = D3D12_BARRIER_ACCESS_COPY_DEST;
            unified_barrier(&list.list, &native.buffer, sync, access, true);
            gpu_mark!(&list.list, Title, "copy");
            let copied = list.transfer_buffer(&native.buffer, native.offset(to as u64), &from_gpu, from_offset, len);
            unified_barrier(&list.list, &native.buffer, sync, access, false);
            copied.then_some(())?;
            native.mapped_write(list, to as u64, len);
        } else if crate::pandora_unified::overlaps(to as usize, len as usize) {
            return None;
        } else if !readback
            && let Some(shadow) = crate::shadow::find(to as u64, len).filter(|s| {
                // SAFETY: a live shadow buffer. A DEFAULT GPU copy can receive this copy.
                unsafe { s.buffer.GetDesc() }.Flags.0 & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS.0 != 0
            })
        {
            shadow.refresh(list, to as u64, len);
            // SAFETY: open list and live buffers. Shadow buffers use COMMON and
            // implicit promotion, just as the normal placed buffer-copy path.
            unsafe {
                crate::host::place::wait_for_all(host, &list.list);
            }
            gpu_mark!(&list.list, Ours, "buffer mirror copy");
            let copied = list.transfer_buffer(&shadow.buffer, shadow.offset(to as u64), &from_gpu, from_offset, len);
            // SAFETY: the open list still owns both buffers at this point.
            unsafe { crate::host::place::wait_for_all(host, &list.list) };
            copied.then_some(())?;
            shadow.gpu_writes(list, to as u64, len);
        } else {
            let back = host.read_back(len)?;
            gpu_mark!(&list.list, Ours, "buffer mirror readback");
            list.transfer_buffer(back.resource(), 0, &from_gpu, from_offset, len).then_some(())?;
            let bytes = len as usize;
            list.defer_read_back_from(back, to, [bytes, 1, bytes], from as usize);
        }
    }
    Some(())
}

/// A copy of title memory that `list` records: on the card at its place in
/// the list ([`crate::host::HostList::place_copy`]), or at submission.
#[cfg(windows)]
fn buffer_copy(this: This, list: &crate::host::HostList, to: *mut u8, from: *const u8, len: usize) {
    if len == 0 {
        return;
    }
    if list.place_copy(to as usize, from as usize, len) {
        with_state(this, |_, state| state.copied());
    } else {
        list.defer_copy(to, from, len);
    }
}

/// Buffer to buffer: both are host memory, copied at submission.
extern "system" fn copy_buffer_region(
    this: This,
    dst: This,
    dst_offset: u64,
    src: This,
    src_offset: u64,
    len: u64,
) {
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let Some(to) = buffer_range(dst, dst_offset, len)
        && let Some(from) = buffer_range(src, src_offset, len)
    {
        copy_buffer_resources(this, list, dst, src, to, from, len);
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_offset, src, src_offset, len);
}

#[cfg(windows)]
fn transfer_scope(
    list: &crate::host::HostList,
    family: crate::cardmeter::CommandFamily,
) -> Option<crate::cardmeter::CommandCost<'_>> {
    #[cfg(feature = "diagnostics")]
    crate::pandora_native_adapt::commands::transfer_handoff(family);
    crate::cardmeter::CommandCost::sample(list, family)
}

#[cfg(windows)]
fn copy_buffer_resources(
    this: This, list: &crate::host::HostList, dst: This, src: This, to: *mut u8, from: *const u8, len: u64,
) {
    let _cost = transfer_scope(list, crate::cardmeter::CommandFamily::Copy);
    crate::pandora_engine_geo::invalidate_write(to as usize, len as usize);
    let native_dst = crate::resource::tr_buffer(dst);
    // The engine copies each result slot from the shared postbuild buffer
    // to its readback slot on the same list. Bind the native query output
    // at this copy so the engine retains its original completion protocol.
    if len == size_of::<u64>() as u64
        && let Some(output) = list.take_rt_compacted_output(crate::pandora_unified::gpu_address(from as u64))
    {
        let copied = if let Some(dst) = &native_dst {
            let _ = list.use_tr(dst, COPY_DEST);
            dst.tr.as_ref().is_some_and(|placement| {
                list.transfer_buffer(&dst.texture, placement.offset(to as u64), &output.resource, output.offset, len)
            })
        } else if let Some(back) = crate::host::host().and_then(|host| host.read_back(len)) {
            let copied = list.transfer_buffer(back.resource(), 0, &output.resource, output.offset, len);
            if copied {
                list.defer_read_back_from(back, to, [len as usize, 1, len as usize], from as usize);
            }
            copied
        } else {
            false
        };
        if copied {
            with_state(this, |_, state| state.copied());
        } else {
            tracing::warn!("native acceleration-structure size copy could not be recorded");
        }
        return;
    }
    let native_src = crate::resource::tr_buffer(src);
    if native_dst.is_some() || native_src.is_some() {
        if copy_tr_buffer(list, to, from, len, native_dst, native_src, crate::resource::cpu_readback(dst)).is_some() {
            with_state(this, |_, state| state.copied());
        } else {
            tracing::warn!(len, "TR buffer copy could not be recorded");
        }
    } else {
        buffer_copy(this, list, to, from, len as usize);
    }
}

/// Copies left out because both sides were one host texture
/// ([`copy_resource`], [`copy_texture_region`]), since the start.
#[cfg(windows)]
pub(crate) static SELF_COPIES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// The steps of one [`copy_texture_region`], timed: a read back whole; the
/// source (its upload or the footprint's buffer); the destination's first
/// contents (zeros or its upload); its levels on demand; the states and the
/// copy itself. Seen: 6 such copies a frame at about 10 ms each, with
/// nothing to say which step. A call of 4 ms or more is logged with its
/// steps.
#[cfg(all(windows, feature = "diagnostics"))]
struct CopyLaps {
    began: std::time::Instant,
    at: std::time::Instant,
    us: [u64; 5],
}

#[cfg(all(windows, feature = "diagnostics"))]
impl CopyLaps {
    fn new() -> Self {
        let now = std::time::Instant::now();
        Self { began: now, at: now, us: [0; 5] }
    }

    fn lap(&mut self, step: usize) {
        let now = std::time::Instant::now();
        self.us[step] += (now - self.at).as_micros() as u64;
        self.at = now;
    }

    fn done(&self, what: impl FnOnce() -> String) {
        use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
        let us = self.began.elapsed().as_micros() as u64;
        if us < 4000 {
            return;
        }
        static SLOW: AtomicU64 = AtomicU64::new(0);
        let n = SLOW.fetch_add(1, Relaxed) + 1;
        if n <= 32 || n.is_multiple_of(256) {
            let [back, source, first, levels, record] = self.us;
            tracing::info!(slow = n, us, back, source, first, levels, record, what = %what(), "a slow texture copy");
        }
    }
}

extern "system" fn copy_resource(this: This, dst: This, src: This) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return;
        };
        if let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        ) {
            let _cost = transfer_scope(list, crate::cardmeter::CommandFamily::Copy);
            // Two title textures over the same memory have one host
            // texture between them: the copy would be of that texture onto
            // itself, which the host does not allow, and it would change
            // nothing. It was recorded all the same, with the texture left
            // in the source state as the copy's destination (run 205's
            // debug layer: "CopyResource with its destination in the
            // COPY_SOURCE state", 37 times, a 2560x1440 depth texture).
            // Only the two state changes and the copy are left out: what
            // is noted of the textures stays as it was. After
            // triippywhale 6e502b3b.
            let same = windows::core::Interface::as_raw(&*to) == windows::core::Interface::as_raw(&*from);
            // A source the title fills itself is uploaded first (upstream
            // PR #671): a copy read whatever the host texture held.
            if crate::texture::title_written(&from) {
                crate::texture::upload(list, src, &from);
            }
            // Depth textures shaders also write: what they wrote, first.
            list.twin_use(dst, false, true);
            list.twin_use(src, false, false);
            // A destination made level by level gets its levels' memory
            // ahead of this list (`crate::tiles`).
            crate::texture::card_writes(list, dst, &to, None);
            crate::texture::host_written(dst);
            crate::texture::host_write_listed(list, dst);
            if same {
                SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| {
                    tracing::info!(
                        ?dst,
                        ?src,
                        "a copy between two title textures that share one host texture is left out: the first one"
                    );
                });
                return;
            }
            ensure_state(list, dst, COPY_DEST);
            ensure_state(list, src, COPY_SOURCE);
            list.texture_written(dst);
            #[cfg(feature = "diagnostics")]
            list.note_op(|| format!("copy resource {src:?} to {dst:?}"));
            gpu_mark!(&list.list, Title, "copy");
            let copied = {
                use crate::cardmeter::{CommandCost, CommandFamily};
                let _cost = CommandCost::sample(list, CommandFamily::CopyRecord);
                transfer_resource(this, list, &to, &from)
            };
            if !copied {
                return;
            }
            // As for a region copy (`crate::resource::placed_twins`).
            for (twin, twin_levels) in crate::resource::placed_twins(dst) {
                // A whole copy only into a twin of as many levels and a format
                // of the same family; others get region copies only.
                let same = crate::resource::texture_memory(dst).zip(crate::resource::texture_memory(twin)).is_some_and(|((_, a), (_, b))| {
                    // SAFETY: 56 bytes in the description's layout each.
                    let (a, b) = unsafe {
                        (std::ptr::from_ref(&a).cast::<[u32; 14]>().read_unaligned(), std::ptr::from_ref(&b).cast::<[u32; 14]>().read_unaligned())
                    };
                    a[7] >> 16 == twin_levels
                        && crate::resource::family(crate::resource::pc_format(a[8])) == crate::resource::family(crate::resource::pc_format(b[8]))
                });
                if !same {
                    continue;
                }
                if !crate::texture::host_wrote(twin as usize) {
                    crate::resource::want_level(twin, 0);
                }
                let Some(other) = crate::resource::host_resource(twin) else { continue };
                crate::texture::host_written(twin);
                crate::texture::host_write_listed(list, twin);
                ensure_state(list, twin, COPY_DEST);
                gpu_mark!(&list.list, Ours, "depth twin copy");
                transfer_resource(this, list, &other, &from);
            }
        } else if let (Some((to, a)), Some((from, b))) = (
            crate::resource::buffer_bytes(dst),
            crate::resource::buffer_bytes(src),
        ) {
            copy_buffer_resources(this, list, dst, src, to, from, a.min(b));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src);
}

extern "system" fn copy_resource_x(this: This, dst: This, src: This, _flags: u32) {
    copy_resource(this, dst, src);
}

/// A copy location as titles pass it, laid out as the host's: a resource,
/// then a subresource index (type 0) or a placed footprint (type 1).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CopyLocation {
    resource: This,
    kind: u32,
    footprint: crate::resource::PlacedFootprint,
}

/// Texture to texture on the GPU; buffer to texture through an upload
/// buffer filled at submission. Texture to buffer (read back) is not done
/// yet.
extern "system" fn copy_texture_region(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::{D3D12_BOX, D3D12_TEXTURE_COPY_LOCATION};
        use windows::core::Interface;
        const FOOTPRINT: u32 = 1;
        // SAFETY: the title passes both locations (null is tolerated).
        let (Some(list), Some(&dst), Some(&src)) =
            (host_list(this), unsafe { dst.as_ref() }, unsafe {
                src.as_ref()
            })
        else {
            return;
        };
        let _cost = transfer_scope(list, crate::cardmeter::CommandFamily::Copy);
        #[cfg(feature = "diagnostics")]
        let mut laps = CopyLaps::new();
        let Some(to) = crate::resource::host_resource(dst.resource) else {
            // Texture to buffer: a read back. The list copies the texels
            // into a host buffer of ours; once it has run they go to the
            // title's buffer (`HostList::defer_read_back`).
            // The title reads two tiny float targets back every frame (5x1
            // and 1x1 RGBA32F, 80 and 16 bytes: run 90), and read a buffer
            // nobody wrote. `VICTORY_READ_BACK=0` leaves them unmade, as
            // before.
            static COUNT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            let n = COUNT.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            let made = read_back(this, list, dst, x, y, z, src, source_box);
            if made.is_ok() {
                with_state(this, |_, state| state.copied());
            }
            #[cfg(feature = "diagnostics")]
            {
                laps.lap(0);
                laps.done(|| format!("read back from {:?}, {made:?}", src.resource));
            }
            if n <= 16 || n.is_multiple_of(4096) || made.is_err() {
                static REFUSED: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
                if made.is_err() && REFUSED.fetch_add(1, std::sync::atomic::Ordering::Relaxed) >= 16 {
                    return;
                }
                let source = crate::resource::host_resource(src.resource).map(|r| {
                    // SAFETY: a live resource.
                    let d = unsafe { r.GetDesc() };
                    format!("{}x{} f{} mips {}", d.Width, d.Height, d.Format.0, d.MipLevels)
                });
                tracing::info!(
                    copies = n,
                    made = ?made,
                    source = ?source,
                    source_kind = src.kind,
                    destination_kind = dst.kind,
                    destination_offset = dst.footprint.offset,
                    destination_bytes = ?dst.footprint.bytes(),
                    "a texture to buffer copy (a read back)"
                );
            }
            return;
        };
        let mut from = src;
        // Both sides are the same subresource of one host texture (set below).
        let mut same = false;
        let _upload; // keeps the source alive while this call records it
        #[cfg(feature = "diagnostics")]
        let mut read = None;
        if src.kind == FOOTPRINT {
            let (Some(host), Some(bytes)) = (crate::host::host(), src.footprint.bytes()) else {
                return;
            };
            let Some(data) = buffer_range(src.resource, src.footprint.offset, bytes) else {
                return;
            };
            let (buffer, offset) = if let Some(copy) = crate::resource::tr_buffer(src.resource) {
                let _ = list.use_tr(&copy, COPY_SOURCE);
                (copy.texture.clone(), src.footprint.offset)
            } else if let Some(native) = crate::pandora_unified::find(data as u64, bytes) {
                let Some(buffer) = list.unified_snapshot(data as u64, bytes, &native) else {
                    tracing::warn!(bytes, "no GPU scratch for a texture copy from H2");
                    return;
                };
                (buffer, 0)
            } else if crate::pandora_unified::overlaps(data as usize, bytes as usize) {
                tracing::warn!(bytes, "texture upload crosses the H2 boundary");
                return;
            } else if let Some(buffer) = list.place_source(data as usize, bytes as usize) {
                (buffer, 0)
            } else {
                let Some((buffer, staging)) = list.upload(host, bytes) else {
                    return;
                };
                // The list owns this mapped D3D12 upload buffer. Wine can
                // report its address as MEM_FREE, so use the host-upload path.
                list.defer_fill_buffer(&buffer, staging, data, bytes as usize);
                (buffer, 0)
            };
            from.resource = buffer.as_raw().cast_const().cast();
            from.footprint.offset = offset;
            #[cfg(feature = "diagnostics")]
            {
                // SAFETY: a live buffer.
                read = Some((unsafe { buffer.GetGPUVirtualAddress() }, bytes));
            }
            _upload = buffer;
        } else {
            let Some(texture) = crate::resource::host_resource(src.resource) else {
                return;
            };
            // The same subresource of one host texture on both sides (two
            // title textures over one memory): not a copy the host allows.
            // The states and the copy are left out below; the rest is
            // noted as before.
            same = texture.as_raw() == to.as_raw()
                && src.kind != FOOTPRINT
                && dst.kind != FOOTPRINT
                && src.footprint.offset as u32 == dst.footprint.offset as u32;
            list.twin_use(src.resource, false, false);
            if crate::texture::title_written(&texture) {
                crate::texture::upload(list, src.resource, &texture);
            }
            if !same {
                ensure_state(list, src.resource, COPY_SOURCE);
            }
            from.resource = texture.as_raw().cast_const().cast();
        }
        #[cfg(feature = "diagnostics")]
        laps.lap(1);
        // A depth texture shaders also write: what they wrote, first (the
        // source above too).
        list.twin_use(dst.resource, false, true);
        // The first copy into a texture of the title's: what it does not
        // write is zeros, as in a texture that was an allocation of its own
        // (`VICTORY_COPY_OVER_TITLE=title`: what title memory holds, which
        // may be another texture's: specks on the waitress's forehead were
        // left in run n04). (The host
        // copy is cut from a block and held whatever lay there, and no
        // upload is made once a copy wrote it: the atlas the title copies
        // its baked decorations into, a 2048x2048 BC3 texture of which a
        // bake writes 256x256 at most, was drawn over a character's face
        // with other textures' bytes wherever nothing was baked, runs n01 and
        // textures-1.)
        static OVER: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
        let over = *OVER.get_or_init(|| match std::env::var("VICTORY_COPY_OVER_TITLE").as_deref() {
            Ok("0") => 0,
            Ok("title") => 1,
            _ => 2,
        });
        if over != 0 && crate::texture::title_written(&to) && !crate::texture::host_wrote(dst.resource as usize) {
            // One a list uploaded, or a draw sampled, holds the title's.
            if over == 2 && !list.used(dst.resource as usize) && !crate::texture::is_staged(dst.resource) {
                if let Some(host) = crate::host::host() {
                    ensure_state(list, dst.resource, COPY_DEST);
                    let _ = list.first_use(dst.resource as usize);
                    crate::texture::zeros(list, host, &to);
                }
            } else {
                crate::texture::upload(list, dst.resource, &to);
            }
            // (Done before the title's copy writes over it.)
            if list.used(dst.resource as usize) {
                ensure_state(list, dst.resource, COPY_SOURCE);
            }
        }
        #[cfg(feature = "diagnostics")]
        laps.lap(2);
        // A destination made level by level gets the level's memory ahead
        // of this list (`crate::tiles`): the title's bake copies each level
        // of its result into a block-compressed texture of that kind, and
        // a copy into a level without memory is dropped.
        crate::texture::card_writes(list, dst.resource, &to, Some(dst.footprint.offset as u32));
        crate::texture::host_written(dst.resource);
        #[cfg(feature = "diagnostics")]
        laps.lap(3);
        crate::texture::host_write_listed(list, dst.resource);
        if same {
            SELF_COPIES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            return;
        }
        ensure_state(list, dst.resource, COPY_DEST);
        list.texture_written(dst.resource);
        let mut to_location = dst;
        to_location.resource = to.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        #[cfg(feature = "diagnostics")]
        {
            let text = || {
                // SAFETY: a live texture; the box is the title's or null.
                let (d, b) = unsafe { (to.GetDesc(), host_box.map(|b| *b)) };
                format!(
                    "copy to {:?} {}x{} f{} sub/kind {} at {x},{y},{z} from {:?} kind {} footprint {:?} box {b:?}",
                    dst.resource,
                    d.Width,
                    d.Height,
                    d.Format.0,
                    dst.kind,
                    src.resource,
                    src.kind,
                    (src.kind == FOOTPRINT).then_some(src.footprint)
                )
            };
            match read {
                Some(range) => list.note_read(text, range),
                None => list.note_op(text),
            }
        }
        const _: () =
            assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>());
        gpu_mark!(&list.list, Title, "copy");
        // SAFETY: both locations are in the host's layout and name live
        // resources. The box is the title's and lives for this call.
        if !unsafe { transfer_texture(this, list, &to_location, [x, y, z], &from, host_box) } {
            return;
        }
        // Views placed over the destination before this copy have resources
        // of their own (`crate::resource::placed_twins`): they get the copy too.
        let dst_levels = crate::resource::texture_memory(dst.resource).map_or(1, |(_, d)| {
            // SAFETY: 56 bytes in the description's layout.
            (unsafe { std::ptr::from_ref(&d).cast::<[u32; 14]>().read_unaligned() }[7] >> 16).max(1)
        });
        for (twin, twin_levels) in crate::resource::placed_twins(dst.resource) {
            // The same level and layer in the twin, which may have fewer levels.
            let sub = dst.footprint.offset as u32;
            let (level, layer) = (sub % dst_levels, sub / dst_levels);
            if level >= twin_levels.max(1) {
                continue;
            }
            // All of its levels, as the destination has (a copy made of the
            // levels views showed would take the copy's levels at other indices).
            if !crate::texture::host_wrote(twin as usize) {
                crate::resource::want_level(twin, 0);
            }
            let Some(other) = crate::resource::host_resource(twin) else { continue };
            crate::texture::host_written(twin);
            crate::texture::host_write_listed(list, twin);
            ensure_state(list, twin, COPY_DEST);
            let mut location = dst;
            location.resource = other.as_raw().cast_const().cast();
            location.footprint.offset = u64::from(level + layer * twin_levels.max(1));
            gpu_mark!(&list.list, Ours, "placed texture twin copy");
            // SAFETY: the twin and source are live on this list. The box is the title's.
            unsafe { transfer_texture(this, list, &location, [x, y, z], &from, host_box) };
        }
        #[cfg(feature = "diagnostics")]
        {
            laps.lap(4);
            laps.done(|| format!("copy to {:?} kind {} from {:?} kind {}", dst.resource, dst.kind, src.resource, src.kind));
        }
    }
    #[cfg(not(windows))]
    let _ = (this, dst, x, y, z, src, source_box);
}

/// # Safety
/// Both locations name live host resources and the box, when present, is readable.
#[cfg(windows)]
unsafe fn transfer_texture(
    this: This,
    list: &crate::host::HostList,
    dst: &CopyLocation,
    at: [u32; 3],
    src: &CopyLocation,
    region: Option<*const windows::Win32::Graphics::Direct3D12::D3D12_BOX>,
) -> bool {
    use crate::cardmeter::{CommandCost, CommandFamily};
    use crate::pandora_native_rec::Sink;
    use windows::Win32::Graphics::Direct3D12::D3D12_TEXTURE_COPY_LOCATION;
    let _cost = CommandCost::sample(list, CommandFamily::CopyRecord);
    const _: () = assert!(size_of::<CopyLocation>() == size_of::<D3D12_TEXTURE_COPY_LOCATION>()
        && align_of::<CopyLocation>() == align_of::<D3D12_TEXTURE_COPY_LOCATION>());
    // SAFETY: CopyLocation has the host ABI and all three borrows stay
    // inside the call. The locations' COM fields are never dropped here.
    unsafe {
        let dst = &*std::ptr::from_ref(dst).cast::<D3D12_TEXTURE_COPY_LOCATION>();
        let src = &*std::ptr::from_ref(src).cast::<D3D12_TEXTURE_COPY_LOCATION>();
        if let (Some((from, _, _)), Some((to, _, _))) = (target_copy::shape(src), target_copy::shape(dst))
            && target_copy::pair(from.0 as u32, to.0 as u32)
        {
            if let Err(reason) = target_copy::record(list, dst, at, src, region.map(|region| &*region), (from, to)) {
                tracing::warn!(reason, source = from.0, destination = to.0, "target colour conversion could not be recorded");
                return false;
            }
            with_state(this, |list, state| state.replay(list));
            return true;
        }
        list.record_transfer(|sink| {
            sink.copy_texture(dst, at, src, region.map(|region| &*region));
            Ok(())
        })
    }
}

#[cfg(windows)]
fn transfer_resource(
    this: This,
    list: &crate::host::HostList,
    dst: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
    src: &windows::Win32::Graphics::Direct3D12::ID3D12Resource,
) -> bool {
    use crate::pandora_native_rec::Sink;
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DIMENSION_TEXTURE3D;
    // SAFETY: the caller keeps the two resources alive on this list.
    let (a, b) = unsafe { (dst.GetDesc(), src.GetDesc()) };
    if !target_copy::pair(b.Format.0 as u32, a.Format.0 as u32) {
        return list.record_transfer(|sink| {
            sink.copy_resource(dst, src);
            Ok(())
        });
    }
    let shape = |d: windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_DESC| {
        (d.Dimension, d.Width, d.Height, d.DepthOrArraySize, d.MipLevels, d.SampleDesc.Count)
    };
    if shape(a) != shape(b) || a.SampleDesc.Count != 1 {
        tracing::warn!("packed target CopyResource requires equal single-sample shapes");
        return false;
    }
    let slices = if a.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { u32::from(a.DepthOrArraySize) };
    (0..u32::from(a.MipLevels) * slices).all(|sub| {
        let to = target_copy::subresource(dst, sub);
        let from = target_copy::subresource(src, sub);
        // SAFETY: the checked shapes cover the same subresources in each live texture.
        unsafe { transfer_texture(this, list, &to, [0; 3], &from, None) }
    })
}

/// Records a texture to buffer copy (a read back) of [`copy_texture_region`]
/// into `list`, or says why not.
#[cfg(windows)]
#[allow(clippy::too_many_arguments)] // the method's own arguments
fn read_back(
    this: This,
    list: &crate::host::HostList,
    dst: CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: CopyLocation,
    source_box: *const [u32; 6],
) -> Result<(), &'static str> {
    use crate::cardmeter::{CommandCost, CommandFamily};
    use windows::Win32::Graphics::Direct3D12::D3D12_BOX;
    use windows::core::Interface;
    let _cost = CommandCost::sample(list, CommandFamily::CopyReadback);
    const FOOTPRINT: u32 = 1;
    if let Some(copy) = crate::resource::tr_buffer(dst.resource) {
        if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
            return Err("not a texture subresource into a TR buffer");
        }
        let bytes = dst.footprint.bytes().ok_or("an unknown format")?;
        buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its TR buffer")?;
        let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
        list.twin_use(src.resource, false, false);
        if crate::texture::title_written(&texture) {
            crate::texture::upload(list, src.resource, &texture);
        }
        ensure_state(list, src.resource, COPY_SOURCE);
        let _ = list.use_tr(&copy, COPY_DEST);
        let mut from = src;
        from.resource = texture.as_raw().cast_const().cast();
        let mut to = dst;
        to.resource = copy.texture.as_raw().cast_const().cast();
        let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
        // SAFETY: open list, live resources and both copy locations in the host ABI.
        gpu_mark!(&list.list, Title, "copy");
        return unsafe { transfer_texture(this, list, &to, [x, y, z], &from, host_box) }
            .then_some(()).ok_or("could not record texture copy");
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    if !*ON.get_or_init(|| std::env::var_os("VICTORY_READ_BACK").is_none_or(|v| v != "0")) {
        return Err("switched off");
    }
    if dst.kind != FOOTPRINT || src.kind == FOOTPRINT {
        return Err("not a texture subresource into a placed footprint");
    }
    if (x, y, z) != (0, 0, 0) {
        return Err("a destination corner other than the footprint's");
    }
    let host = crate::host::host().ok_or("no host")?;
    let (footprint, [size, row, rows, pitch]) = dst.footprint.host_rows().ok_or("an unknown format")?;
    // The title's buffer holds every row at its own pitch.
    let bytes = pitch * (rows - 1) + row;
    let data = buffer_range(dst.resource, dst.footprint.offset, bytes).ok_or("a destination outside its buffer")?;
    let texture = crate::resource::host_resource(src.resource).ok_or("no host texture")?;
    // As a texture source of any copy: what shaders wrote to a depth twin
    // and what the title wrote itself first, then the state.
    list.twin_use(src.resource, false, false);
    if crate::texture::title_written(&texture) {
        crate::texture::upload(list, src.resource, &texture);
    }
    ensure_state(list, src.resource, COPY_SOURCE);
    let mut from = src;
    from.resource = texture.as_raw().cast_const().cast();
    let mut to = dst;
    to.footprint = footprint;
    let host_box = (!source_box.is_null()).then(|| source_box.cast::<D3D12_BOX>());
    #[cfg(feature = "diagnostics")]
    list.note_op(|| {
        format!(
            "read back of {:?} sub {} into buffer {:?}+{:#x}: {rows} rows of {row} bytes",
            src.resource, src.footprint.offset as u32, dst.resource, dst.footprint.offset
        )
    });
    if let Some(native) = crate::pandora_unified::find(data as u64, bytes) {
        use crate::host::{place::unified_barrier, transition};
        use windows::Win32::Graphics::Direct3D12::*;
        let temp = list.copy_scratch(host, size).ok_or("no GPU scratch for texture copy into H2")?;
        list.keep_unified(&native);
        list.note_buffer_access(&native, true);
        to.resource = temp.as_raw().cast_const().cast();
        let offset = native.offset(data as u64);
        let stride = row.next_multiple_of(256);
        let sync = D3D12_BARRIER_SYNC_COPY;
        let access = D3D12_BARRIER_ACCESS_COPY_DEST;
        if host_box.is_some() {
            // Preserve the bytes outside the box in the scratch footprint.
            let read = D3D12_BARRIER_ACCESS_COPY_SOURCE;
            unified_barrier(&list.list, &native.buffer, sync, read, true);
            // SAFETY: both buffers cover the checked footprints.
            unsafe {
                crate::barstat::rb(&list.list, &[transition(&temp, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
                for y in 0..rows {
                    gpu_command!(list.list, Copy, CopyBufferRegion(&temp, y * stride, &native.buffer, offset + y * pitch, row));
                }
            }
            unified_barrier(&list.list, &native.buffer, sync, read, false);
        }
        unified_barrier(&list.list, &native.buffer, sync, access, true);
        // SAFETY: the footprints and rows fit their buffers and the open
        // list owns the scratch and retains the native destination.
        unsafe {
            if host_box.is_none() {
                crate::barstat::rb(&list.list, &[transition(&temp, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST)]);
            } else {
                // Order the seed writes before CopyTextureRegion overwrites them.
                crate::host::place::wait_for_all(host, &list.list);
            }
            gpu_mark!(&list.list, Title, "copy");
            let copied = transfer_texture(this, list, &to, [0; 3], &from, host_box);
            if !copied {
                unified_barrier(&list.list, &native.buffer, sync, access, false);
                crate::barstat::rb(&list.list, &[transition(&temp, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON)]);
                return Err("could not record texture copy");
            }
            crate::barstat::rb(&list.list, &[transition(&temp, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            for y in 0..rows {
                gpu_command!(list.list, Copy, CopyBufferRegion(&native.buffer, offset + y * pitch, &temp, y * stride, row));
            }
            crate::barstat::rb(&list.list, &[transition(&temp, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        }
        unified_barrier(&list.list, &native.buffer, sync, access, false);
        native.mapped_write(list, data as u64, bytes);
        list.changed_something();
        #[cfg(feature = "diagnostics")]
        crate::pandora_unified::site("texture footprint writeback on GPU", 0, bytes);
        return Ok(());
    }
    if crate::pandora_unified::overlaps(data as usize, bytes as usize) {
        return Err("read-back crosses the H2 boundary");
    }
    let buffer = host.read_back(size).ok_or("no read-back buffer")?;
    to.resource = buffer.resource().as_raw().cast_const().cast();
    // SAFETY: an open list; both locations in the host's layout (asserted
    // in `copy_texture_region`), naming a live texture and our buffer, which
    // the list keeps until it is reset; the box is the title's.
    unsafe { transfer_texture(this, list, &to, [0; 3], &from, host_box) }
        .then_some(()).ok_or("could not record texture read-back")?;
    let source = crate::resource::texture_memory(src.resource).map_or(0, |(at, _)| at as usize);
    list.defer_read_back_from(buffer, data, [row as usize, rows as usize, pitch as usize], source);
    Ok(())
}

#[allow(clippy::too_many_arguments)] // the method's own arguments
extern "system" fn copy_texture_region_x(
    this: This,
    dst: *const CopyLocation,
    x: u32,
    y: u32,
    z: u32,
    src: *const CopyLocation,
    source_box: *const [u32; 6],
    _flags: u32,
) {
    copy_texture_region(this, dst, x, y, z, src, source_box);
}

extern "system" fn resolve(
    this: This,
    dst: This,
    dst_sub: u32,
    src: This,
    src_sub: u32,
    format: u32,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    if let Some(list) = host_list(this)
        && let (Some(to), Some(from)) = (
            crate::resource::host_resource(dst),
            crate::resource::host_resource(src),
        )
    {
        use crate::pandora_native_rec::Sink;
        use windows::Win32::Foundation::RECT;
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
        const RESOLVE_DEST: u32 = 0x1000;
        const RESOLVE_SOURCE: u32 = 0x2000;
        let _cost = transfer_scope(list, crate::cardmeter::CommandFamily::Resolve);
        // Depth textures shaders also write: what they wrote, first.
        list.twin_use(dst, false, true);
        list.twin_use(src, false, false);
        // As for a copy (`crate::tiles`).
        crate::texture::card_writes(list, dst, &to, Some(dst_sub));
        ensure_state(list, src, RESOLVE_SOURCE);
        crate::texture::host_written(dst);
        crate::texture::host_write_listed(list, dst);
        #[cfg(feature = "diagnostics")]
        list.note_op(|| format!("resolve {src:?} to {dst:?} format {format}"));
        // SAFETY: the title's resources are live and kept by this list.
        let (a, b) = unsafe { (to.GetDesc(), from.GetDesc()) };
        if target_copy::pair(b.Format.0 as u32, a.Format.0 as u32) {
            let mip_extent = |d: D3D12_RESOURCE_DESC, sub: u32| {
                let mip = sub % u32::from(d.MipLevels);
                ((d.Width >> mip).max(1), (d.Height >> mip).max(1))
            };
            let (width, height) = mip_extent(a, dst_sub);
            let (source_width, source_height) = mip_extent(b, src_sub);
            let (width, height) = (width.min(source_width), height.min(source_height));
            let Some(scratch) = target_copy::resolve_image(list, b.Format, width, height) else {
                tracing::warn!("could not create the packed target resolve image");
                return;
            };
            gpu_mark!(&list.list, Title, "resolve");
            let resolved = list.record_transfer(|sink| {
                if (width, height) == (source_width, source_height) {
                    sink.resolve(&scratch, 0, &from, src_sub, b.Format);
                    Ok(())
                } else {
                    let rect = RECT { left: 0, top: 0, right: width as i32, bottom: height as i32 };
                    sink.title_resolve_region((&scratch, 0), (&from, src_sub), &rect, b.Format)
                }
            });
            if resolved {
                ensure_state(list, dst, COPY_DEST);
                let barrier = crate::host::transition(&scratch, D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
                let source = target_copy::subresource(&scratch, 0);
                let destination = target_copy::subresource(&to, dst_sub);
                // SAFETY: the resolve and state transition precede the conversion on this list.
                unsafe {
                    crate::barstat::rb(&list.list, &[barrier]);
                    transfer_texture(this, list, &destination, [0; 3], &source, None);
                }
            }
            return;
        }
        ensure_state(list, dst, RESOLVE_DEST);
        let format = if target_copy::pair(format, a.Format.0 as u32) { a.Format } else { DXGI_FORMAT(format as i32) };
        gpu_mark!(&list.list, Title, "resolve");
        list.record_transfer(|sink| {
            if (a.Width, a.Height) == (b.Width, b.Height) {
                sink.resolve(&to, dst_sub, &from, src_sub, format);
                Ok(())
            } else {
                // The console clips a larger source to the destination.
                let rect = RECT {
                    left: 0,
                    top: 0,
                    right: a.Width.min(b.Width) as i32,
                    bottom: a.Height.min(b.Height) as i32,
                };
                sink.title_resolve_region((&to, dst_sub), (&from, src_sub), &rect, format)
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, dst_sub, src, src_sub, format);
}

#[repr(C)]
pub(crate) struct Rect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

/// A clear the host never did, counted by why: 0 colour clear with no host
/// list, 1 no view recorded at its handle, 2 no host texture, 3 to 5 the same
/// for depth clears. The first of each kind is logged with its handle, then
/// every 4096th.
#[cfg(windows)]
fn clear_lost(why: usize, handle: u64, resource: This) {
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    static LOST: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    const WHY: [&str; 3] = ["no host list", "no view at the handle", "no host texture"];
    let n = LOST[why].fetch_add(1, Relaxed) + 1;
    if n == 1 || n.is_multiple_of(4096) {
        tracing::warn!(
            depth = why >= 3,
            why = WHY[why % 3],
            lost = n,
            handle = format_args!("{handle:#x}"),
            resource = ?resource,
            "a clear the host never did"
        );
    }
}

extern "system" fn clear_rtv(
    this: This,
    handle: u64,
    color: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    {
        let Some(list) = host_list(this) else {
            return clear_lost(0, handle, std::ptr::null());
        };
        let _cost = transfer_scope(list, crate::cardmeter::CommandFamily::Clear);
        let Some(record) = crate::descriptor::rtv_record(handle) else {
            return clear_lost(1, handle, std::ptr::null());
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return clear_lost(2, handle, record.resource);
        };
        // SAFETY: the title passes four floats (null is tolerated).
        let Some(color) = (unsafe { color.as_ref() }) else {
            return;
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const RENDER_TARGET: u32 = 0x4;
        let rtv = host.rtv(Some(&texture), record.desc().as_ref());
        list.texture_written(record.resource);
        if let Some((_, before, _)) = list.transition(record.resource, RENDER_TARGET) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
            // SAFETY: the texture is live and the transition owns its states.
            unsafe {
                crate::barstat::rb(&list.list, &[crate::host::transition(
                    &texture,
                    State(before as i32),
                    State(RENDER_TARGET as i32),
                )]);
            }
        }
        use crate::pandora_native_rec::Sink;
        gpu_mark!(&list.list, Title, "clear");
        list.record_transfer(|sink| {
            sink.clear_rtv(rtv, *color, rects.unwrap_or_default());
            Ok(())
        });
    }
    #[cfg(not(windows))]
    let _ = (this, handle, color, count, rects);
}

/// `ClearDepthStencilView(handle, flags, depth, stencil, count, rects)`;
/// flags: 1 depth, 2 stencil.
extern "system" fn clear_dsv(
    this: This,
    handle: u64,
    flags: u32,
    depth: f32,
    stencil: u8,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    with_state(this, |_, state| state.wrote());
    #[cfg(windows)]
    {
        use windows::Win32::Graphics::Direct3D12::D3D12_CLEAR_FLAGS;
        let Some(list) = host_list(this) else {
            return clear_lost(3, handle, std::ptr::null());
        };
        let _cost = transfer_scope(list, crate::cardmeter::CommandFamily::Clear);
        let Some(record) = crate::descriptor::dsv_record(handle) else {
            return clear_lost(4, handle, std::ptr::null());
        };
        let (Some(texture), Some(host)) = (
            crate::resource::host_resource(record.resource),
            crate::host::host(),
        ) else {
            return clear_lost(5, handle, record.resource);
        };
        let rects = (count > 0 && !rects.is_null()).then(|| {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast(), count as usize) }
        });
        const DEPTH_WRITE: u32 = 0x10;
        // A depth texture shaders also write: what they wrote, first (the
        // clear may be of one slice or of some rectangles).
        list.twin_use(record.resource, false, true);
        ensure_state(list, record.resource, DEPTH_WRITE);
        if crate::resource::depth_and_unordered(record.resource) {
            crate::resource::DEPTH_UNORDERED[2].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
        let dsv = host.dsv(&texture, record.depth_desc().as_ref());
        use crate::pandora_native_rec::Sink;
        gpu_mark!(&list.list, Title, "clear");
        list.record_transfer(|sink| {
            sink.clear_dsv(dsv, D3D12_CLEAR_FLAGS(flags as i32 & 3), depth, stencil, rects.unwrap_or_default());
            Ok(())
        });
    }
    #[cfg(not(windows))]
    let _ = (this, handle, flags, depth, stencil, count, rects);
}

/// What a clear of an unordered access view sets: four integers or four
/// floats.
#[derive(Clone, Copy)]
enum ClearValues {
    Uint([u32; 4]),
    Float([f32; 4]),
}

/// `ClearUnorderedAccessViewUint` (0x1a8) and `…Float` (0x1b0), `(view in
/// the current heap, view's CPU handle, resource, values, rectangle count,
/// rectangles)`: a texture's unordered access view set to
/// `values`, on the host list at its place in the title's. The view is the
/// one the title recorded at its CPU handle. The host takes a clear's views
/// from heaps of ours ([`ClearViews`]), the shader-visible one put on the
/// list for the clear; the title's heaps, root signatures and pipeline go
/// back after, as for any external pass. The texture is the host's from
/// then on (what the title's memory holds is older).
///
/// shortcut: a buffer's view is not cleared (logged once): a buffer's host
/// copy mirrors title memory by address, which this does not reach; add
/// it when a title clears one.
extern "system" fn clear_uav_uint(
    this: This,
    _gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [u32; 4],
    count: u32,
    rects: *const Rect,
) {
    // SAFETY: the title passes four integers (null is tolerated).
    if let Some(&values) = unsafe { values.as_ref() } {
        clear_uav(this, cpu, resource, ClearValues::Uint(values), count, rects);
    }
}

/// See [`clear_uav_uint`].
extern "system" fn clear_uav_float(
    this: This,
    _gpu: u64,
    cpu: u64,
    resource: This,
    values: *const [f32; 4],
    count: u32,
    rects: *const Rect,
) {
    // SAFETY: the title passes four floats (null is tolerated).
    if let Some(&values) = unsafe { values.as_ref() } {
        clear_uav(
            this,
            cpu,
            resource,
            ClearValues::Float(values),
            count,
            rects,
        );
    }
}

fn clear_uav(
    this: This,
    cpu: u64,
    resource: This,
    values: ClearValues,
    count: u32,
    rects: *const Rect,
) {
    #[cfg(windows)]
    {
        use windows::Win32::Foundation::RECT;
        let Some(crate::descriptor::View::Unordered(viewed, _, desc)) =
            crate::descriptor::view(cpu)
        else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| {
                tracing::warn!(
                    cpu,
                    "a clear of an unordered access view not recorded here: not done"
                )
            });
            return;
        };
        let resource = if resource.is_null() {
            viewed
        } else {
            resource as usize
        };
        let rects: Vec<RECT> = if count > 0 && !rects.is_null() {
            // SAFETY: the title passes `count` rectangles, laid out as the host's.
            unsafe { std::slice::from_raw_parts(rects.cast::<RECT>(), count as usize) }.to_vec()
        } else {
            Vec::new()
        };
        external(
            this,
            Box::new(move |list| clear_uav_on_host(list, resource as This, desc, values, &rects)),
        );
    }
    #[cfg(not(windows))]
    let _ = (this, cpu, resource, values, count, rects);
}

/// The views clears take: a ring of slots in a shader-visible heap and the
/// same in a CPU-only one (the host's clear takes both). A slot comes round
/// again after `ClearViews::SLOTS` clears, long after the frames in flight
/// that could read it.
#[cfg(windows)]
struct ClearViews {
    shader: windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap,
    cpu: windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap,
    step: u32,
    next: u32,
}

#[cfg(windows)]
impl ClearViews {
    const SLOTS: u32 = 4096;
}

#[cfg(windows)]
fn clear_uav_on_host(
    list: &crate::host::HostList,
    resource: This,
    desc: Option<[u32; 10]>,
    values: ClearValues,
    rects: &[windows::Win32::Foundation::RECT],
) -> bool {
    use windows::Win32::Graphics::Direct3D12::{
        D3D12_CPU_DESCRIPTOR_HANDLE, D3D12_DESCRIPTOR_HEAP_DESC, D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
        D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
        D3D12_GPU_DESCRIPTOR_HANDLE,
    };
    static VIEWS: std::sync::Mutex<Option<ClearViews>> = std::sync::Mutex::new(None);
    const UNORDERED: u32 = 0x8;
    let _cost = transfer_scope(list, crate::cardmeter::CommandFamily::Clear);
    let Some(host) = crate::host::host() else {
        return false;
    };
    let (texture, state) = if let Some(copy) = crate::resource::tr_buffer(resource) {
        if desc.is_none() || copy.flags() & 4 == 0 {
            return false;
        }
        let _ = list.use_tr(&copy, UNORDERED);
        (copy.texture.clone(), UNORDERED)
    } else {
        if crate::resource::host_resource(resource).is_none() {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("a clear of a buffer's unordered access view: not done"));
            return false;
        }
        // A clear of some rectangles keeps the rest: the texture's contents first.
        if crate::external::prepare_input(list, resource).is_none() {
            return false;
        }
        let Some(texture) = crate::external::host_texture(list, resource, UNORDERED) else {
            return false;
        };
        texture
    };
    if state != UNORDERED {
        return false;
    }
    let mut views = VIEWS.lock().unwrap_or_else(|e| e.into_inner());
    if views.is_none() {
        let heap = |flags| {
            // SAFETY: a plain heap description.
            unsafe {
                host.device.CreateDescriptorHeap::<windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap>(
                    &D3D12_DESCRIPTOR_HEAP_DESC {
                        Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                        NumDescriptors: ClearViews::SLOTS,
                        Flags: flags,
                        NodeMask: 0,
                    },
                )
            }
        };
        match (
            heap(D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE),
            heap(D3D12_DESCRIPTOR_HEAP_FLAG_NONE),
        ) {
            (Ok(shader), Ok(cpu)) => {
                // SAFETY: a plain query.
                let step = unsafe {
                    host.device
                        .GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV)
                };
                *views = Some(ClearViews {
                    shader,
                    cpu,
                    step,
                    next: 0,
                });
            }
            (Err(e), _) | (_, Err(e)) => {
                tracing::warn!(error = %e, "clears of unordered access views: no heap for their views");
                return false;
            }
        }
    }
    let Some(v) = views.as_mut() else {
        return false;
    };
    let offset = (v.next % ClearViews::SLOTS) * v.step;
    v.next = v.next.wrapping_add(1);
    let desc = desc.map(|d| crate::descriptor::host::uav_desc(&d));
    let desc = desc.as_ref().map(std::ptr::from_ref);
    // SAFETY: an open list, a live texture in the unordered access state,
    // slots of our heaps no frame in flight reads.
    let (gpu, cpu) = unsafe {
        let at = |heap: &windows::Win32::Graphics::Direct3D12::ID3D12DescriptorHeap| {
            D3D12_CPU_DESCRIPTOR_HANDLE {
                ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + offset as usize,
            }
        };
        let (shader_cpu, cpu) = (at(&v.shader), at(&v.cpu));
        host.device
            .CreateUnorderedAccessView(&texture, None, desc, shader_cpu);
        host.device
            .CreateUnorderedAccessView(&texture, None, desc, cpu);
        let gpu = D3D12_GPU_DESCRIPTOR_HANDLE {
            ptr: v.shader.GetGPUDescriptorHandleForHeapStart().ptr + u64::from(offset),
        };
        (gpu, cpu)
    };
    use crate::pandora_native_rec::Sink;
    let (values, float) = match values {
        ClearValues::Uint(values) => (values, false),
        ClearValues::Float(values) => (values.map(f32::to_bits), true),
    };
    gpu_mark!(&list.list, Title, "clear");
    if list.record_transfer(|sink| {
        sink.set_heaps(&[Some(v.shader.clone())]);
        sink.clear_uav(gpu, cpu, &texture, values, float, rects);
        Ok(())
    }) {
        crate::external::output_written(resource);
    } else {
        return false;
    }
    true
}

/// A raw console address names the same allocation used by native views.
#[cfg(windows)]
enum AddressBuffer {
    Tr(std::sync::Arc<crate::resource::HostTexture>, u64),
    Native(std::sync::Arc<crate::shadow::Shadow>),
}

#[cfg(windows)]
impl AddressBuffer {
    fn find(address: u64, len: u64) -> Option<Self> {
        if let Some(copy) = crate::pandora_tr::buffer(address, len) {
            let offset = copy.tr.as_ref()?.offset(address);
            return Some(Self::Tr(copy, offset));
        }
        crate::shadow::find_native(address, len).map(Self::Native)
    }

    fn operands(&self, address: u64) -> (&windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64) {
        match self {
            Self::Tr(copy, offset) => (&copy.texture, *offset),
            Self::Native(owner) => (&owner.buffer, owner.offset(address)),
        }
    }

    fn aliased(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Tr(a, _), Self::Tr(b, _)) => a.tr.as_ref().zip(b.tr.as_ref()).is_some_and(|(a, b)| a.overlaps(b)),
            _ => false,
        }
    }

    fn copy_access(&self, list: &crate::host::HostList, host: &crate::host::Host, write: bool, before: bool) {
        use windows::Win32::Graphics::Direct3D12::*;
        match self {
            Self::Tr(copy, _) if before => {
                let _ = list.use_tr(copy, if write { COPY_DEST } else { COPY_SOURCE });
            }
            Self::Tr(..) => {}
            Self::Native(owner) => {
                if before {
                    list.keep_unified(owner);
                    list.note_buffer_access(owner, write);
                }
                if owner.is_unified() || crate::host::place::enhanced_barriers(host) {
                    let access = if write { D3D12_BARRIER_ACCESS_COPY_DEST } else { D3D12_BARRIER_ACCESS_COPY_SOURCE };
                    crate::host::place::unified_barrier(&list.list, &owner.buffer, D3D12_BARRIER_SYNC_COPY, access, before);
                } else {
                    // SAFETY: this native page window promotes from COMMON.
                    unsafe { crate::host::place::wait_for_all(host, &list.list) };
                }
            }
        }
    }

    fn written(&self, list: &crate::host::HostList, address: u64, len: u64) {
        match self {
            Self::Tr(..) => {
                crate::pandora_engine_geo::gpu_write(address as usize, len as usize);
                list.note_batch_write(address, len);
            }
            Self::Native(owner) => owner.gpu_writes(list, address, len),
        }
    }
}

/// Record the GPU-address copy where the engine issued it. A scratch range
/// preserves the source when both addresses name the same or aliased storage.
extern "system" fn copy_memory(this: This, dst: u64, src: u64, len: u64, _flags: u32) {
    #[cfg(windows)]
    if src != 0 && dst != 0 && src != dst && len != 0 {
        with_state(this, |list, state| {
            let _cost = transfer_scope(list, crate::cardmeter::CommandFamily::Copy);
            if copy_address_buffers(list, dst, src, len).is_some() {
                state.copied();
            } else {
                static ONCE: std::sync::Once = std::sync::Once::new();
                ONCE.call_once(|| tracing::warn!(dst, src, len, "native address copy could not be recorded"));
            }
        });
    }
    #[cfg(not(windows))]
    let _ = (this, dst, src, len);
}

#[cfg(windows)]
fn copy_address_buffers(list: &crate::host::HostList, dst: u64, src: u64, len: u64) -> Option<()> {
    use windows::Win32::Graphics::Direct3D12::*;
    let host = crate::host::host_made()?;
    let to = AddressBuffer::find(dst, len)?;
    let from = AddressBuffer::find(src, len)?;
    let (to_gpu, to_offset) = to.operands(dst);
    let (from_gpu, from_offset) = from.operands(src);
    let scratch = if from_gpu == to_gpu || from.aliased(&to)
        || (src < dst + len && dst < src + len)
    {
        Some(list.between(host, len)?)
    } else {
        None
    };
    from.copy_access(list, host, false, true);
    let copied = if let Some(scratch) = scratch {
        let captured = list.transfer_buffer(&scratch, 0, from_gpu, from_offset, len);
        from.copy_access(list, host, false, false);
        captured.then_some(())?;
        // SAFETY: scratch starts in COPY_DEST and stays live with the list.
        unsafe {
            gpu_barriers!(list.list, ResourceBarrier, &[crate::host::transition(
                &scratch, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
        to.copy_access(list, host, true, true);
        list.transfer_buffer(to_gpu, to_offset, &scratch, 0, len)
    } else {
        to.copy_access(list, host, true, true);
        let copied = list.transfer_buffer(to_gpu, to_offset, from_gpu, from_offset, len);
        from.copy_access(list, host, false, false);
        copied
    };
    to.copy_access(list, host, true, false);
    copied.then_some(())?;
    to.written(list, dst, len);
    Some(())
}

/// `DriverHintX(feature, value)`: no hints for the host.
extern "system" fn driver_hint(_: This, _feature: u64, _value: u64) -> u64 {
    0
}

/// `DispatchX(x, y, z, flags)`: a dispatch with console flags, of which the
/// host follows one: the counts are threads, not groups (`draw.rs`
/// `THREAD_DIMENSIONS`; the ray-tracing structure builder dispatches this way).
extern "system" fn dispatch_x(this: This, x: u32, y: u32, z: u32, flags: u32) {
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::record_census::count("title", "dispatch_x", 1);
    count_dispatch();
    #[cfg(windows)]
    with_state(this, |list, s| s.dispatch(list, x, y, z, flags));
    #[cfg(not(windows))]
    let _ = (this, x, y, z, flags);
}

extern "system" fn begin_query(this: This, heap: This, kind: u32, index: u32) {
    #[cfg(windows)]
    mark_query(this, heap, kind, index, true);
    #[cfg(not(windows))]
    let _ = (this, heap, kind, index);
}

extern "system" fn end_query(this: This, heap: This, kind: u32, index: u32) {
    #[cfg(windows)]
    mark_query(this, heap, kind, index, false);
    #[cfg(not(windows))]
    let _ = (this, heap, kind, index);
}

#[cfg(windows)]
fn mark_query(this: This, heap: This, kind: u32, index: u32, begin: bool) {
    use crate::pandora_native_rec::Sink;
    use windows::Win32::Graphics::Direct3D12::D3D12_QUERY_TYPE_TIMESTAMP;
    let Some(list) = host_list(this) else { return };
    let Some((heap, kind, _)) = crate::query::operands(heap, list.kind, kind, index, 1) else { return };
    if begin && kind == D3D12_QUERY_TYPE_TIMESTAMP {
        return;
    }
    if list.record_transfer(|sink| {
        if begin {
            sink.begin_query(&heap, kind, index);
        } else {
            sink.end_query(&heap, kind, index);
        }
        Ok(())
    }) {
        list.keep(&heap);
    }
}

/// Resolve the engine's exact range once on the same host list as its
/// producer. A RAM destination receives the resolved bytes at GPU landing.
extern "system" fn resolve_queries(
    this: This,
    heap: This,
    kind: u32,
    first: u32,
    count: u32,
    buffer: This,
    offset: u64,
) {
    #[cfg(windows)]
    with_state(this, |list, state| {
        use crate::pandora_native_rec::Sink;
        use windows::Win32::Graphics::Direct3D12::*;
        let Some((heap, kind, bytes)) = crate::query::operands(heap, list.kind, kind, first, count) else { return };
        if !offset.is_multiple_of(8) {
            return;
        }
        let Some(to) = buffer_range(buffer, offset, bytes) else { return };
        let address = to as u64;
        let record = |dst: &ID3D12Resource, at: u64| list.record_transfer(|sink| {
            sink.resolve_query(&heap, kind, first, count, dst, at);
            Ok(())
        });
        let Some(host) = crate::host::host_made() else { return };
        let tr = crate::resource::tr_buffer(buffer);
        let unified = tr.is_none().then(|| crate::pandora_unified::find(address, bytes)).flatten();
        let recorded = if let Some(native) = tr {
            let _ = list.use_tr(&native, COPY_DEST);
            record(&native.texture, offset)
        } else if let Some(native) = &unified {
            use crate::host::place::unified_barrier;
            list.keep_unified(native);
            list.note_buffer_access(native, true);
            let sync = D3D12_BARRIER_SYNC_COPY;
            let access = D3D12_BARRIER_ACCESS_COPY_DEST;
            unified_barrier(&list.list, &native.buffer, sync, access, true);
            let recorded = record(&native.buffer, native.offset(address));
            unified_barrier(&list.list, &native.buffer, sync, access, false);
            recorded
        } else if !crate::resource::cpu_readback(buffer)
            && let Some(shadow) = crate::shadow::find(address, bytes).filter(|s| {
                // SAFETY: the live buffer is device-writable if it supports UAVs.
                unsafe { s.buffer.GetDesc() }.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)
            })
        {
            shadow.refresh(list, address, bytes);
            // SAFETY: the open list and its live buffer use the existing
            // COMMON-to-COPY_DEST promotion and shadow write-back path.
            unsafe { crate::host::place::wait_for_all(host, &list.list) };
            let recorded = record(&shadow.buffer, shadow.offset(address));
            // SAFETY: this is the same open list, after its query resolve.
            unsafe { crate::host::place::wait_for_all(host, &list.list) };
            if recorded {
                shadow.gpu_writes(list, address, bytes);
            }
            recorded
        } else {
            let Some(back) = host.read_back(bytes) else { return };
            let recorded = record(back.resource(), 0);
            if recorded {
                list.defer_read_back_from(back, to, [bytes as usize, 1, bytes as usize], 0);
            }
            recorded
        };
        if recorded {
            list.keep(&heap);
            list.keep_query_target(buffer);
            if let Some(native) = unified {
                native.mapped_write(list, address, bytes);
            } else {
                list.note_batch_write(address, bytes);
            }
            state.copied();
        }
    });
    #[cfg(not(windows))]
    let _ = (this, heap, kind, first, count, buffer, offset);
}

/// IUnknown 3, object 4, device child 1, allocator 2.
static ALLOCATOR_FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<ALLOCATOR, 24>());
    f[0] = allocator_query as *const ();
    f[2] = allocator_release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    f[8] = allocator_reset as *const (); // 0x40
    f[9] = object::ignore as *const (); // 0x48 allocation callback
    Table(f)
};
const _: () = assert!(object::slots(&ALLOCATOR_FUNCTIONS) >= object::console_slots::ALLOCATOR);

extern "system" fn set_pipeline(this: This, pipeline: This) {
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::record_census::count("title", "set_pipeline", 1);
    crate::pipeline::bound(pipeline);
    #[cfg(windows)]
    {
        crate::pipeline::prepare_bind(pipeline);
        with_binding(this, |state| state.set_pipeline(pipeline));
    }
    #[cfg(not(windows))]
    let _ = this;
}

/// Pipeline syncs: waits for earlier work and cache flushes, at the top or
/// bottom of the pipe `(flags, control, address, size)`. The host orders
/// nothing between dispatches by itself: what shaders wrote is waited for
/// here as at the title's barriers (the ray-tracing structure builder has
/// no other wait between its stages).
/// (Arguments may be what earlier shaders wrote from here on:
/// `State::synced`.)
extern "system" fn sync(this: This, flags: u32, control: u32, address: u64, size: u64) {
    #[cfg(windows)]
    {
        with_state(this, |_, state| state.synced());
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            #[cfg(feature = "diagnostics")]
            {
                // The shapes of the title's calls, each once.
                static SEEN: std::sync::Mutex<Vec<(u32, u32, bool)>> = std::sync::Mutex::new(Vec::new());
                let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
                let shape = (flags, control, address == 0);
                if seen.len() < 64 && !seen.contains(&shape) {
                    seen.push(shape);
                    tracing::info!(
                        flags = format_args!("{flags:#x}"),
                        control = format_args!("{control:#x}"),
                        address = format_args!("{address:#x}"),
                        size = format_args!("{size:#x}"),
                        "a pipeline sync"
                    );
                }
                crate::copystat::add(crate::copystat::C::WaitsForGroups, 1);
            }
            if crate::host::place::narrow_sync() {
                use std::sync::atomic::Ordering::Relaxed;
                if !sync_flags_need_uav(flags) {
                    crate::host::place::NARROW_STATS[7].fetch_add(1, Relaxed);
                    return;
                }
                crate::host::place::NARROW_STATS[8].fetch_add(1, Relaxed);
            }
            title_wait(this, true);
            if wait_needed(this) {
                // SAFETY: the same layout; no resource named.
                let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
                // SAFETY: an open list.
                unsafe { crate::barstat::rb_sync(&list.list, &[barrier]) };
            }
        }
    }
    let _ = (this, flags, control, address, size);
}

/// Reset with console flags `(allocator, pipeline, flags)`; the flags only
/// tune the console's command memory.
extern "system" fn reset_x(this: This, allocator: This, pipeline: This, _flags: u32) -> HRESULT {
    reset(this, allocator, pipeline)
}

#[cfg(windows)]
use crate::upload::Upload;

/// The memory of [`allocate_upload`] where no host GPU reads it by address.
#[cfg(not(windows))]
struct Upload(Vec<u8>);

#[cfg(not(windows))]
impl Upload {
    fn new(len: usize) -> Option<Upload> {
        Some(Upload(vec![0; len]))
    }
    fn start(&mut self) -> *mut u8 {
        self.0.as_mut_ptr()
    }
}

/// Newer lists' 0x4a0 `(size, alignment) -> pointer`: memory the list
/// owns until it is reset, which the CPU writes and the GPU reads at the
/// same address; null on failure. The title's BVH builder puts
/// its instance descriptions there (and wrote through our old
/// `E_NOTIMPL` as a pointer).
extern "system" fn allocate_upload(this: This, size: u64, alignment: u64) -> *mut u8 {
    let align = usize::try_from(alignment).unwrap_or(0).max(16);
    let Some(len) = usize::try_from(size).ok().and_then(|s| s.checked_add(align)) else {
        return std::ptr::null_mut();
    };
    if this.is_null() || !align.is_power_of_two() {
        return std::ptr::null_mut();
    }
    let Some(mut block) = Upload::new(len) else {
        return std::ptr::null_mut();
    };
    let start = block.start();
    // SAFETY: the offset is below `align`, so `size` bytes fit after it.
    let at = unsafe { start.add(start.align_offset(align)) };
    // SAFETY: the title passes one of our lists.
    let uploads = unsafe { &(*this.cast::<List>()).uploads };
    uploads.lock().unwrap_or_else(|e| e.into_inner()).push(block);
    at
}

/// `OMSetSampleMaskX(mask)`: which samples of a 2x2 quad's pixels draws
/// may write, 16 bits per pixel.
/// Draws with a pixel shader under a mask that leaves pixels out take a
/// pipeline whose pixel shader discards them (`State::pixel_mask`), by each
/// pixel's sample 0 bit: host targets have one sample. The first mask that
/// leaves samples out is logged.
extern "system" fn sample_mask_x(this: This, mask: u64) {
    #[cfg(windows)]
    with_binding(this, |s| s.set_sample_mask(mask));
    #[cfg(not(windows))]
    let _ = this;
    use std::sync::atomic::{AtomicBool, Ordering};
    static SEEN: AtomicBool = AtomicBool::new(false);
    if mask != u64::MAX && !SEEN.swap(true, Ordering::Relaxed) {
        tracing::warn!(
            mask = format_args!("{mask:#018x}"),
            "a sample mask that leaves samples out: masked draws discard those pixels"
        );
    }
}

/// Draw state the host has no use for (root signatures: ours come with
/// the pipeline): any arguments,
/// nothing returned.
extern "system" fn ignored_state(_: This) {}

/// The distinct values a state the host does not apply has been set to,
/// the first eight: the same value again costs two loads.
struct Noted {
    last: std::sync::atomic::AtomicU64,
    any: std::sync::atomic::AtomicBool,
    seen: std::sync::Mutex<Vec<u64>>,
}

impl Noted {
    const fn new() -> Noted {
        Noted {
            last: std::sync::atomic::AtomicU64::new(0),
            any: std::sync::atomic::AtomicBool::new(false),
            seen: std::sync::Mutex::new(Vec::new()),
        }
    }

    /// True the first time `value` is set, for the first eight values.
    fn first(&self, value: u64) -> bool {
        use std::sync::atomic::Ordering::Relaxed;
        if self.any.load(Relaxed) && self.last.load(Relaxed) == value {
            return false;
        }
        self.last.store(value, Relaxed);
        self.any.store(true, Relaxed);
        let mut seen = self.seen.lock().unwrap_or_else(|e| e.into_inner());
        if seen.len() >= 8 || seen.contains(&value) {
            return false;
        }
        seen.push(value);
        true
    }
}

/// `SetPixelShaderDepthForceZOrderX(ForceOrder)` (0x248, newer lists
/// 0x258). The host has no such switch, so it is not
/// applied; each value the title sets is logged once, to show whether it
/// forces the order at all. Which value a list starts with is not
/// known, so both are logged.
// shortcut: not applied.
extern "system" fn depth_force_z_order_x(_: This, force: i32) {
    static NOTED: Noted = Noted::new();
    if NOTED.first(force as u32 as u64) {
        tracing::warn!(
            force,
            "SetPixelShaderDepthForceZOrderX: a depth order the host does not apply"
        );
    }
}

/// `RSSetShadingRate(baseShadingRate, combiners)` (0x3e0, newer lists
/// 0x3f0): `combiners` is null or two
/// `D3D12_SHADING_RATE_COMBINER`s. Not applied; each distinct setting
/// other than 1x1 with pass-through combiners (`D3D12_SHADING_RATE_1X1`,
/// `D3D12_SHADING_RATE_COMBINER_PASSTHROUGH`, both 0), D3D12's reset
/// state, is logged once (the first eight), to show whether the title
/// shades coarsely at all.
// shortcut: not applied; every pixel is shaded at full rate.
extern "system" fn shading_rate(_: This, rate: u32, combiners: *const [u32; 2]) {
    static NOTED: Noted = Noted::new();
    // SAFETY: the title passes null or two combiners.
    let [first, second] = unsafe { combiners.as_ref() }.copied().unwrap_or([0, 0]);
    let setting =
        u64::from(rate) | u64::from(first & 0xffff) << 16 | u64::from(second & 0xffff) << 32;
    if setting != 0 && NOTED.first(setting) {
        tracing::warn!(
            rate = format_args!("{rate:#x}"),
            combiners = ?[first, second],
            "RSSetShadingRate: a shading rate the host does not apply"
        );
    }
}

/// The title's draw state (decision 0007, step 3), kept for its draws or
/// set on the host list at once. Without a host GPU these do nothing.
#[cfg(windows)]
mod state {
    use super::{This, with_binding, with_set_state, with_state};
    use crate::draw::{IndexView, VertexView};
    use windows::Win32::Foundation::RECT;
    use windows::Win32::Graphics::Direct3D12::D3D12_VIEWPORT;

    /// `count` items at `items`, or none.
    fn items<'a, T>(items: *const T, count: u32) -> &'a [T] {
        if items.is_null() || count == 0 {
            return &[];
        }
        // SAFETY: the title passes `count` items.
        unsafe { std::slice::from_raw_parts(items, count as usize) }
    }

    pub(super) extern "system" fn topology(this: This, topology: u32) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "topology", 1);
        with_set_state(this, |list, s| s.set_topology(list, topology));
    }
    pub(super) extern "system" fn viewports(
        this: This,
        count: u32,
        viewports: *const D3D12_VIEWPORT,
    ) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "viewports", 1);
        // (Through the draw state, which keeps them for the host list
        // that continues this one after a cut: `State::replay`.)
        with_set_state(this, |list, s| s.set_viewports(list, items(viewports, count)));
    }
    pub(super) extern "system" fn scissors(this: This, count: u32, rects: *const RECT) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "scissors", 1);
        with_set_state(this, |list, s| s.set_scissors(list, items(rects, count)));
    }
    pub(super) extern "system" fn blend_factor(this: This, factor: *const [f32; 4]) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "blend_factor", 1);
        with_set_state(this, |list, s| {
            // SAFETY: the title passes four floats or null.
            s.set_blend_factor(list, unsafe { factor.as_ref() })
        });
    }
    pub(super) extern "system" fn stencil_ref(this: This, reference: u32) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "stencil_ref", 1);
        with_set_state(this, |list, s| s.set_stencil_ref(list, reference));
    }
    pub(super) extern "system" fn depth_bounds(this: This, min: f32, max: f32) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "depth_bounds", 1);
        with_set_state(this, |list, s| s.set_depth_bounds(list, min, max));
    }
    pub(super) extern "system" fn heaps(this: This, count: u32, heaps: *const This) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "heaps", 1);
        with_binding(this, |s| s.set_heaps(items(heaps, count)));
    }
    pub(super) extern "system" fn compute_table(this: This, slot: u32, handle: u64) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "compute_table", 1);
        with_binding(this, |s| s.set_table(true, slot, handle));
    }
    pub(super) extern "system" fn graphics_table(this: This, slot: u32, handle: u64) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "graphics_table", 1);
        with_binding(this, |s| s.set_table(false, slot, handle));
    }
    pub(super) extern "system" fn compute_constant(this: This, slot: u32, value: u32, offset: u32) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "compute_constant", 1);
        with_binding(this, |s| s.set_constants(true, slot, &[value], offset));
    }
    pub(super) extern "system" fn graphics_constant(
        this: This,
        slot: u32,
        value: u32,
        offset: u32,
    ) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "graphics_constant", 1);
        with_binding(this, |s| s.set_constants(false, slot, &[value], offset));
    }
    pub(super) extern "system" fn compute_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "compute_constants", 1);
        with_binding(this, |s| s.set_constants(true, slot, items(values, count), offset));
    }
    pub(super) extern "system" fn graphics_constants(
        this: This,
        slot: u32,
        count: u32,
        values: *const u32,
        offset: u32,
    ) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "graphics_constants", 1);
        with_binding(this, |s| s.set_constants(false, slot, items(values, count), offset));
    }
    /// Root constant buffer, shader resource and unordered access views.
    pub(super) extern "system" fn compute_view(this: This, slot: u32, address: u64) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "compute_view", 1);
        with_binding(this, |s| s.set_view(true, slot, address));
    }
    pub(super) extern "system" fn graphics_view(this: This, slot: u32, address: u64) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "graphics_view", 1);
        with_binding(this, |s| s.set_view(false, slot, address));
    }
    pub(super) extern "system" fn index_buffer(this: This, view: *const IndexView) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "index_buffer", 1);
        // SAFETY: the title passes a view or null.
        with_binding(this, |s| s.set_index_buffer(unsafe { view.as_ref() }));
    }
    pub(super) extern "system" fn vertex_buffers(
        this: This,
        start: u32,
        count: u32,
        views: *const VertexView,
    ) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "vertex_buffers", 1);
        with_binding(this, |s| {
            if views.is_null() {
                s.clear_vertex_buffers(start, count);
            } else {
                s.set_vertex_buffers(start, items(views, count));
            }
        });
    }
    /// `(count, handles, one range, depth)`: with one range, the handles
    /// follow the first at the render target view size (128 bytes).
    pub(super) extern "system" fn targets(
        this: This,
        count: u32,
        handles: *const u64,
        one_range: i32,
        depth: *const u64,
    ) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "targets", 1);
        let mut range_buf = [0u64; 8];
        let handles_vec: Vec<u64>;
        let handles: &[u64] = if one_range != 0 && !handles.is_null() {
            // SAFETY: the title passes the first handle.
            let first = unsafe { *handles };
            let n = count as usize;
            if n <= range_buf.len() {
                for (i, slot) in range_buf[..n].iter_mut().enumerate() {
                    *slot = first + 128 * i as u64;
                }
                &range_buf[..n]
            } else {
                handles_vec = (0..u64::from(count)).map(|i| first + 128 * i).collect();
                &handles_vec
            }
        } else {
            items(handles, count)
        };
        // SAFETY: the title passes a handle or null.
        let depth = unsafe { depth.as_ref() }.copied().unwrap_or(0);
        with_set_state(this, |list, s| s.set_targets(list, &handles, depth));
    }
    // The verified graphics leaves (0xBFA70, 0x274750, 0x248CE00 and
    // 0x555E640/0x555E800) finish 0x32520/0x32130 before entering these
    // slots. List::put is zeroed, so even the inline-packet arms cross the
    // ABI. Replay sees the setters and work in the producer's order.
    pub(super) extern "system" fn draw(
        this: This,
        vertices: u32,
        instances: u32,
        first: u32,
        first_instance: u32,
    ) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "draw", 1);
        #[cfg(feature = "diagnostics")]
        crate::pandora_native_adapt::commands::graphics_handoff(crate::cardmeter::CommandFamily::Draw);
        super::count_draw();
        with_state(this, |list, s| {
            s.draw(list, vertices, instances, first, first_instance)
        });
    }
    pub(super) extern "system" fn dispatch(this: This, x: u32, y: u32, z: u32) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "dispatch", 1);
        super::count_dispatch();
        with_state(this, |list, s| s.dispatch(list, x, y, z, 0));
    }
    /// `DispatchMesh(x, y, z)` (the PC method of List6).
    pub(super) extern "system" fn dispatch_mesh(this: This, x: u32, y: u32, z: u32) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "dispatch_mesh", 1);
        #[cfg(feature = "diagnostics")]
        crate::pandora_native_adapt::commands::graphics_handoff(crate::cardmeter::CommandFamily::Mesh);
        super::count_draw();
        with_state(this, |list, s| s.dispatch_mesh(list, [x, y, z]));
    }
    /// `DispatchMeshX(x, flags, indirect arguments, payload)`.
    /// shortcut: dispatches whose group count is in GPU memory (indirect)
    /// are dropped; make them ExecuteIndirect when the title uses them.
    pub(super) extern "system" fn dispatch_mesh_x(
        this: This,
        x: u32,
        _flags: u64,
        indirect: u64,
        _payload: u64,
    ) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "dispatch_mesh_x", 1);
        #[cfg(feature = "diagnostics")]
        crate::pandora_native_adapt::commands::graphics_handoff(crate::cardmeter::CommandFamily::Mesh);
        super::count_draw();
        if indirect != 0 {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!("indirect mesh dispatches dropped"));
            return;
        }
        with_state(this, |list, s| s.dispatch_mesh(list, [x, 1, 1]));
    }
    pub(super) extern "system" fn draw_indexed(
        this: This,
        indices: u32,
        instances: u32,
        first: u32,
        base: i32,
        first_instance: u32,
    ) {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::record_census::count("title", "draw_indexed", 1);
        #[cfg(feature = "diagnostics")]
        crate::pandora_native_adapt::commands::graphics_handoff(crate::cardmeter::CommandFamily::Indexed);
        super::count_draw();
        with_state(this, |list, s| {
            s.draw_indexed(list, indices, instances, first, base, first_instance)
        });
    }
}

/// Without a host GPU every draw state call is ignored.
#[cfg(not(windows))]
mod state {
    pub(super) use super::dispatch;
    pub(super) use super::draw;
    pub(super) use super::draw as draw_indexed;
    pub(super) use super::draw as dispatch_mesh;
    pub(super) use super::draw as dispatch_mesh_x;
    pub(super) use super::ignored_state as blend_factor;
    pub(super) use super::ignored_state as compute_constant;
    pub(super) use super::ignored_state as compute_constants;
    pub(super) use super::ignored_state as compute_table;
    pub(super) use super::ignored_state as compute_view;
    pub(super) use super::ignored_state as graphics_constant;
    pub(super) use super::ignored_state as graphics_constants;
    pub(super) use super::ignored_state as graphics_table;
    pub(super) use super::ignored_state as graphics_view;
    pub(super) use super::ignored_state as heaps;
    pub(super) use super::ignored_state as index_buffer;
    pub(super) use super::ignored_state as scissors;
    pub(super) use super::ignored_state as stencil_ref;
    pub(super) use super::ignored_state as depth_bounds;
    pub(super) use super::ignored_state as targets;
    pub(super) use super::ignored_state as topology;
    pub(super) use super::ignored_state as vertex_buffers;
    pub(super) use super::ignored_state as viewports;
}

fn count_draw() {
    DRAWS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    DRAWS_EVER.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}

/// Every draw recorded since the start (the warm-up start watches it).
static DRAWS_EVER: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws recorded since the start, any kind ([`take_counts`] empties its own count).
pub(crate) fn draws_ever() -> u64 {
    DRAWS_EVER.load(std::sync::atomic::Ordering::Relaxed)
}

/// Draws of the kinds the host does not run yet (indirect, mesh), and
/// dispatches, counted per frame for the log.
/// shortcut: dropped until their shaders translate (decision 0007).
#[cfg(not(windows))]
extern "system" fn draw(_: This) {
    count_draw();
}

/// The byte range read by the supported single-argument host signatures.
/// Padded records are allowed, but each record must contain its argument.
fn indirect_record_bytes(args: &[[u32; 4]], stride: u32, max: u32) -> Option<u64> {
    let [[kind, ..]] = args else {
        return None;
    };
    let minimum = match *kind {
        0 => 16, // draw
        1 => 20, // indexed draw
        2 | 10 | 105 => 12, // dispatch, mesh, single-pass dispatch
        _ => return None,
    };
    (max != 0 && stride >= minimum && stride.is_multiple_of(4))
        .then(|| u64::from(stride) * u64::from(max))
}

/// Validate against the resource named by the call, not just a shadow
/// window which may also cover neighboring or overlapping allocations.
fn indirect_buffer_address(base: u64, width: u64, offset: u64, bytes: u64) -> Option<u64> {
    if bytes == 0 || !offset.is_multiple_of(4) || offset.checked_add(bytes)? > width {
        return None;
    }
    let address = base.checked_add(offset)?;
    address.checked_add(bytes)?;
    Some(address)
}

/// `ExecuteIndirect(signature, max count, arguments, offset, count buffer,
/// offset)`. The title's signatures (title+0x2479466, 2026-11-24)
/// hold one argument each: draw (stride 16), indexed draw (20), dispatch
/// (12), mesh dispatch (12), and the console's single-pass dispatch, type
/// 105 (stride 12: the three group counts; its flags live in the
/// signature, the title passes none), run as a plain dispatch. They run
/// through the host's indirect execution (`State::execute_indirect`).
/// shortcut: signatures that change root arguments are dropped (logged
/// once per signature).
extern "system" fn execute_indirect(
    this: This,
    signature: This,
    max: u32,
    arguments: This,
    offset: u64,
    count: This,
    count_offset: u64,
) {
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::record_census::count("title", "execute_indirect", 1);
    count_draw();
    if max == 0 {
        return;
    }
    let Some((stride, args)) = crate::signature::layout(signature) else {
        return;
    };
    #[cfg(all(windows, feature = "diagnostics"))]
    if let [[kind, ..]] = args
        && let Some(family) = crate::cardmeter::CommandFamily::indirect(*kind)
    {
        crate::pandora_native_adapt::commands::graphics_handoff(family);
    }
    let address = indirect_record_bytes(args, stride, max).and_then(|bytes| {
        crate::resource::buffer_bytes(arguments)
            .and_then(|(p, width)| indirect_buffer_address(p as u64, width, offset, bytes))
    });
    let counter = crate::resource::buffer_bytes(count)
        .and_then(|(p, width)| indirect_buffer_address(p as u64, width, count_offset, 4));
    let mut ran = false;
    #[cfg(windows)]
    if let ([[kind, ..]], Some(address)) = (args, address)
        && (count.is_null() || counter.is_some())
    {
        const DISPATCH: u32 = 2;
        const DISPATCH_SINGLE: u32 = 105;
        let kind = if *kind == DISPATCH_SINGLE { DISPATCH } else { *kind };
        with_state_on(host_list_held(this), this, "execute_indirect", |list, s| {
            ran = s.execute_indirect(list, (kind, stride, max), address, counter);
        });
    } else {
        #[cfg(all(windows, feature = "diagnostics"))]
        crate::pipeline::note_why(format!(
            "indirect signature {args:?}: argument range valid {}, count range valid {}",
            address.is_some(),
            count.is_null() || counter.is_some()
        ));
    }
    if ran {
        return;
    }
    INDIRECT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    static SEEN: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(Vec::new());
    let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
    if !seen.contains(&(signature as usize)) {
        seen.push(signature as usize);
        tracing::info!(
            stride,
            ?args,
            max,
            address = ?address.map(|a| format!("{a:#x}")),
            counted = !count.is_null(),
            "indirect execution dropped (first time for this signature)"
        );
    }
}

/// Indirect executions dropped since the last call.
pub(crate) fn take_indirect() -> u64 {
    INDIRECT.swap(0, std::sync::atomic::Ordering::Relaxed)
}
static INDIRECT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
fn count_dispatch() {
    DISPATCHES.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
}
#[cfg(not(windows))]
extern "system" fn dispatch(_: This) {
    count_dispatch();
}
static DRAWS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
static DISPATCHES: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

/// Draws (any kind, mesh and indirect included) and compute dispatches
/// recorded since the last call.
pub(crate) fn take_counts() -> (u64, u64) {
    use std::sync::atomic::Ordering::Relaxed;
    (DRAWS.swap(0, Relaxed), DISPATCHES.swap(0, Relaxed))
}

/// A checked engine label wait before the next physical list.
#[derive(Clone, Copy, Debug)]
pub(crate) struct ValueWait {
    address: u64,
    reference: u64,
    paired: bool,
}

impl ValueWait {
    #[cfg(windows)]
    pub(crate) fn cpu_gate_point(&self) -> Option<crate::host::pandora_async_compute::NativeWait> {
        if self.paired || !crate::pandora_native_adapt::sync::is_cpu_gate(self.address) {
            return None;
        }
        let fence = crate::pandora_native_adapt::sync::cpu_gate_fence(self.address)?;
        Some(crate::host::pandora_async_compute::NativeWait { fence, value: self.reference })
    }

    #[cfg(windows)]
    pub(crate) fn paired_label(&self) -> bool {
        self.paired
    }

    #[cfg(windows)]
    pub(crate) fn paired_label_ready(&self) -> bool {
        crate::pandora_native_adapt::sync::label_signal_ready(self.address, self.reference)
    }

    #[cfg(windows)]
    pub(crate) fn paired_label_point(&self) -> Option<crate::host::pandora_async_compute::NativeWait> {
        if !self.paired_label() {
            return None;
        }
        let fence = crate::pandora_native_adapt::sync::label_fence(self.address)?;
        Some(crate::host::pandora_async_compute::NativeWait { fence, value: self.reference })
    }

}

extern "system" fn wait_value(this: This, address: u64, comparison: u32, reference: u64) {
    let _ = this;
    #[cfg(windows)]
    if address != 0 && crate::host::host_made().is_some() {
        crate::host::fail(format_args!("engine packet names an unclassified wait at {address:#x}, comparison {comparison}, value {reference}"));
    }
    let _ = (address, comparison, reference);
}

extern "system" fn wait_value64(this: This, address: u64, comparison: u32, reference: u64) {
    #[cfg(windows)]
    if crate::pandora_native_adapt::sync::take_list_sync(this as usize, address, crate::pandora_native_adapt::sync::ListSync::Wait)
        || (comparison == 7 && crate::pandora_native_adapt::sync::is_cpu_gate(address))
    {
        wait_engine_label(this, address, reference);
        return;
    }
    wait_value(this, address, comparison, reference);
}

#[cfg(windows)]
fn wait_engine_label(this: This, address: u64, reference: u64) {
    let paired = !crate::pandora_native_adapt::sync::is_cpu_gate(address);
    cut(this, ValueWait { address, reference, paired });
}

/// One of the title's barrier groups, laid out as the PC's
/// `D3D12_BARRIER_GROUP`: the kind of its barriers (0 global, 1 texture,
/// 2 buffer), how many, and where they are.
#[repr(C)]
struct Group {
    kind: u32,
    count: u32,
    barriers: *const u8,
}

/// What the barriers of a call say of unordered access (what shaders write).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum GroupWrites {
    /// A barrier ends an unordered access: what shaders wrote is used next.
    /// Also what is not understood (a kind unknown, no groups given).
    Ended,
    /// Unordered access only begins.
    Begun,
    /// Other accesses and layouts alone.
    Other,
}

/// Each barrier of the groups as `(kind, [sync before, sync after, access
/// before, access after])`: barriers of all kinds begin with those four
/// (16, 64 and 40 bytes a global, texture and buffer barrier). `false` if
/// a group is not one of those kinds, and nothing more is read.
///
/// # Safety
/// `groups` holds `count` groups of the title, live for the call.
unsafe fn group_barriers(groups: *const u8, count: u32, mut each: impl FnMut(u32, [u32; 4])) -> bool {
    const SIZES: [usize; 3] = [16, 64, 40];
    if groups.is_null() {
        return false;
    }
    // SAFETY: the caller's.
    let groups = unsafe { std::slice::from_raw_parts(groups.cast::<Group>(), count as usize) };
    for g in groups {
        let Some(&size) = SIZES.get(g.kind as usize) else { return false };
        if g.count > 0 && g.barriers.is_null() {
            return false;
        }
        for i in 0..g.count as usize {
            // SAFETY: `count` barriers of that size, each beginning with four 32-bit values.
            each(g.kind, unsafe { g.barriers.add(i * size).cast::<[u32; 4]>().read_unaligned() });
        }
    }
    true
}

/// Counts the title's intact groups at either command-list entry, before thin packing.
///
/// # Safety
/// As [`group_barriers`].
#[cfg(all(windows, feature = "diagnostics"))]
unsafe fn audit_native_groups(count: u32, groups: *const u8) {
    use crate::pandora_native_adapt::shadow;
    if !shadow::group_audit_on() || count == 0 || groups.is_null() {
        return;
    }
    let mut tally = [1, 0, 0, 0, 0, 0];
    // SAFETY: the caller's live groups.
    unsafe {
        group_barriers(groups, count, |kind, masks| {
            let before = masks[2] & 0x10 != 0;
            let after = masks[3] & 0x10 != 0;
            let scope = match (before, after) {
                (true, false) => 2,
                (false, true) => 3,
                (true, true) => 4,
                (false, false) => return,
            };
            if kind == 0 {
                tally[1] += 1;
                tally[scope] += 1;
            } else {
                tally[5] += 1;
            }
        });
    }
    shadow::count_groups(tally);
}

/// What the groups say of unordered access ([`GroupWrites`]).
///
/// # Safety
/// As [`group_barriers`].
unsafe fn group_writes(groups: *const u8, count: u32) -> GroupWrites {
    const UNORDERED: u32 = 0x10;
    let mut found = GroupWrites::Other;
    // SAFETY: the caller's.
    let known = unsafe {
        group_barriers(groups, count, |_, [_, _, before, after]| {
            if before & UNORDERED != 0 {
                found = GroupWrites::Ended;
            } else if after & UNORDERED != 0 && found == GroupWrites::Other {
                found = GroupWrites::Begun;
            }
        })
    };
    if known { found } else { GroupWrites::Ended }
}

/// Which of the title's barrier groups record a wait for every earlier
/// shader write (`VICTORY_GROUP_WAITS`): `all` of them (unset: as it was),
/// `named` (the groups that name unordered access, before or after), or
/// `ended` (only the groups that end one). With `VICTORY_AB` naming the
/// switch (diagnostics builds): `all` in its phases on, `ended` in the others.
#[cfg(windows)]
fn group_waits(writes: GroupWrites) -> bool {
    #[cfg(feature = "diagnostics")]
    {
        static BIT: std::sync::OnceLock<Option<u32>> = std::sync::OnceLock::new();
        if let Some(bit) = *BIT.get_or_init(|| crate::ab::bit("VICTORY_GROUP_WAITS")) {
            return crate::ab::on(bit) || writes == GroupWrites::Ended;
        }
    }
    match group_waits_set() {
        0 => true,
        1 => writes != GroupWrites::Other,
        _ => writes == GroupWrites::Ended,
    }
}

/// `VICTORY_GROUP_WAITS`: 0 unset (`all`), 1 `named`, 2 `ended`.
#[cfg(windows)]
fn group_waits_set() -> u8 {
    static SET: std::sync::OnceLock<u8> = std::sync::OnceLock::new();
    *SET.get_or_init(|| match std::env::var("VICTORY_GROUP_WAITS").as_deref() {
        Ok("named") => 1,
        Ok("ended") => 2,
        _ => 0,
    })
}

/// Standard D3D12 Enhanced Barriers group descriptor as passed by the title.
#[repr(C)]
#[derive(Clone, Copy)]
struct TitleBarrierGroup {
    kind: u32,
    num: u32,
    ptr: *const u8,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TitleGlobalBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TitleBufferBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    resource: This,
    offset: u64,
    size: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct TitleTextureBarrier {
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
    layout_before: u32,
    layout_after: u32,
    resource: This,
    subresources: [u32; 6],
    flags: u32,
}

#[cfg(windows)]
const _: () = {
    use windows::Win32::Graphics::Direct3D12::*;
    assert!(size_of::<TitleBarrierGroup>() == size_of::<D3D12_BARRIER_GROUP>());
    assert!(size_of::<TitleGlobalBarrier>() == size_of::<D3D12_GLOBAL_BARRIER>());
    assert!(size_of::<TitleBufferBarrier>() == size_of::<D3D12_BUFFER_BARRIER>());
    assert!(size_of::<TitleTextureBarrier>() == size_of::<D3D12_TEXTURE_BARRIER>());
};

/// Compact record for the host barrier operations carried by a title group.
/// `kind`: 0 = global, 1 = texture UAV, 2 = buffer, 3 = TR discard, 4 = an
/// unordered access to a texture begins or ends (GPU-resolved descriptors).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct CompactBarrier {
    kind: u32,
    sync_before: u32,
    sync_after: u32,
    flags: u32,
    resource: This,
    subresources: [u32; 6],
}

pub(crate) enum PackedGroups {
    Skip,
    Global,
    Narrow(Vec<CompactBarrier>),
}

/// Read activation records from the title's live barrier groups.
/// A transition from UNDEFINED or a DISCARD flag lets the new alias initialise
/// its metadata.
#[cfg(windows)]
pub(crate) fn tr_group_activations(count: u32, groups: *const u8) -> Vec<CompactBarrier> {
    if !(crate::pandora_tr::enabled() || crate::pandora_gpu_desc::active()) || groups.is_null() || count > 256 {
        return Vec::new();
    }
    let mut out = Vec::new();
    for i in 0..count as usize {
        // SAFETY: the title passes count live groups.
        let group = unsafe { groups.cast::<TitleBarrierGroup>().add(i).read_unaligned() };
        if group.kind != 1 || group.ptr.is_null() || group.num > 4096 {
            continue;
        }
        for j in 0..group.num as usize {
            // SAFETY: the group's records have the texture barrier layout.
            let b = unsafe { group.ptr.cast::<TitleTextureBarrier>().add(j).read_unaligned() };
            if b.sync_after != 0x8000_0000
                && crate::pandora_tr::Discard::from_barrier(b.layout_before, b.layout_after, b.flags).is_some()
                && crate::resource::native_tr(b.resource)
            {
                out.push(CompactBarrier {
                    kind: 3, sync_before: b.layout_before, sync_after: b.layout_after,
                    flags: b.flags, resource: b.resource, subresources: b.subresources,
                });
            }
            // GPU-resolved descriptors: where unordered access to a texture
            // begins or ends, for those whose writes are followed
            // (`crate::pandora_gpu_desc::declared`; kind 4: the accesses before and
            // after). A split barrier's first half says the same as its second.
            const UNORDERED: u32 = 0x10;
            if b.sync_after != 0x8000_0000
                && ((b.access_before ^ b.access_after) & UNORDERED != 0
                    || (b.access_before & b.access_after & UNORDERED != 0 && crate::texback::wanted(b.resource)))
            {
                let kind = if crate::resource::native_depth_uav(b.resource).is_some() {
                    5
                } else if crate::pandora_gpu_desc::follows_writes(b.resource) {
                    4
                } else {
                    continue;
                };
                out.push(CompactBarrier { kind, sync_before: b.access_before, sync_after: b.access_after,
                    flags: b.flags, resource: b.resource, subresources: b.subresources });
            }
        }
    }
    out
}

/// Whether a legacy buffer state transition involves a write state or `COMMON`
/// and therefore needs an ordering barrier on the host.
fn buffer_transition_needs_uav(before: u32, after: u32) -> bool {
    // COMMON (0), UNORDERED_ACCESS (0x8), STREAM_OUT (0x100), COPY_DEST (0x400).
    const WRITE_STATES: u32 = 0x8 | 0x100 | 0x400;
    before == 0 || after == 0 || ((before | after) & WRITE_STATES) != 0
}

/// Whether console pipeline-sync flush flags include color/depth block flushes,
/// shader execution waits, full-GPU idle, or shader cache writeback/invalidation
/// that require a host barrier. Pure front-end/PFP/KCache flushes do not.
fn sync_flags_need_uav(flags: u32) -> bool {
    // Color/depth block & metadata flushes (0x3F), shader partial flushes
    // (CS/VS/PS), full idle, and L1/L2 texture/shader cache writeback/invalidate bits.
    const SYNC_MASK: u32 = 0x0000_003F
        | 0x0002_0000
        | 0x0010_0000
        | 0x0100_0000
        | 0x0020_0000
        | 0x0000_0800
        | 0x0000_1000
        | 0x0000_2000
        | 0x0004_0000
        | 0x0040_0000
        | 0x0080_0000;
    flags == 0 || (flags & SYNC_MASK) != 0
}

/// Masks a title `D3D12_BARRIER_SYNC` bitfield to valid non-split PC sync bits,
/// falling back to `SYNC_ALL (1)` if unknown bits remain or the result is empty.
fn safe_sync(bits: u32) -> u32 {
    const KNOWN: u32 = 0x0180_FFFF;
    let masked = bits & KNOWN;
    if masked == 0 || (bits & !KNOWN & !0x8000_0000) != 0 {
        1
    } else {
        masked
    }
}

fn global_barrier_needs_host(sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) -> bool {
    const NO_ACCESS: u32 = 0x8000_0000;
    // Any write access: RTV, UAV, DSV_WRITE, STREAM_OUT, COPY_DEST, RESOLVE_DEST, RT_AS_WRITE.
    const WRITE_ACCESS: u32 = 0x8 | 0x10 | 0x20 | 0x100 | 0x400 | 0x1000 | 0x8000;
    if sync_before == 0 || sync_after == 0 {
        return false;
    }
    // Keep COMMON (0), NO_ACCESS execution/flush barriers, and any RAW/WAR/WAW write access.
    access_before == 0
        || access_after == 0
        || access_before == NO_ACCESS
        || access_after == NO_ACCESS
        || ((access_before | access_after) & WRITE_ACCESS) != 0
}

// Buffer write accesses: UAV, STREAM_OUT, COPY_DEST, RT_AS_WRITE.
const BUFFER_BARRIER_WRITES: u32 = 0x10 | 0x100 | 0x400 | 0x8000;

fn buffer_barrier_needs_host(sync_before: u32, sync_after: u32, access_before: u32, access_after: u32) -> bool {
    const NO_ACCESS: u32 = 0x8000_0000;
    if sync_before == 0 || sync_after == 0 {
        return false;
    }
    // Keep COMMON (0), NO_ACCESS execution/flush barriers, and any RAW/WAR/WAW write access.
    access_before == 0
        || access_after == 0
        || access_before == NO_ACCESS
        || access_after == NO_ACCESS
        || ((access_before | access_after) & BUFFER_BARRIER_WRITES) != 0
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TextureBarrierKind {
    Skip,
    UavOnly,
    ScopedGlobal,
}

fn classify_texture_barrier(
    sync_before: u32,
    sync_after: u32,
    access_before: u32,
    access_after: u32,
) -> TextureBarrierKind {
    const NO_ACCESS: u32 = 0x8000_0000;
    const UAV_ACCESS: u32 = 0x10;
    // Non-UAV texture writes: RTV, DSV_WRITE, COPY_DEST, RESOLVE_DEST.
    const NON_UAV_WRITE: u32 = 0x8 | 0x20 | 0x400 | 0x1000;
    if sync_before == 0 || sync_after == 0 {
        return TextureBarrierKind::Skip;
    }
    if access_before == NO_ACCESS
        || access_after == NO_ACCESS
        || access_before == 0
        || access_after == 0
        || ((access_before | access_after) & NON_UAV_WRITE) != 0
    {
        return TextureBarrierKind::ScopedGlobal;
    }
    if access_before == UAV_ACCESS && access_after == UAV_ACCESS {
        return TextureBarrierKind::UavOnly;
    }
    if ((access_before | access_after) & UAV_ACCESS) != 0 {
        // UAV <-> SRV / other read accesses need a full stage/cache barrier,
        // not a legacy UAV-only barrier (especially for bindless SRV reads).
        return TextureBarrierKind::ScopedGlobal;
    }
    TextureBarrierKind::Skip
}

/// Legacy state for the single allocation at an enhanced depth/UAV hand-off.
/// Both shader stages can index the engine's SRVs. A COMPUTE list leaves
/// graphics-only depth access to the next DIRECT consumer's state prelude.
#[cfg(windows)]
fn depth_uav_state(access: u32, compute: bool) -> u32 {
    use windows::Win32::Graphics::Direct3D12::*;
    let has = |flag: D3D12_BARRIER_ACCESS| access & flag.0 as u32 != 0;
    let mut state = D3D12_RESOURCE_STATE_COMMON;
    for (flag, wanted) in [
        (D3D12_BARRIER_ACCESS_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        (D3D12_BARRIER_ACCESS_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_SOURCE),
        (D3D12_BARRIER_ACCESS_COPY_DEST, D3D12_RESOURCE_STATE_COPY_DEST),
        (D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
    ] {
        if has(flag) {
            state |= wanted;
        }
    }
    if !compute {
        for (flag, wanted) in [
            (D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ, D3D12_RESOURCE_STATE_DEPTH_READ),
            (D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE, D3D12_RESOURCE_STATE_DEPTH_WRITE),
            (D3D12_BARRIER_ACCESS_SHADER_RESOURCE, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE),
            (D3D12_BARRIER_ACCESS_RESOLVE_SOURCE, D3D12_RESOURCE_STATE_RESOLVE_SOURCE),
            (D3D12_BARRIER_ACCESS_RESOLVE_DEST, D3D12_RESOURCE_STATE_RESOLVE_DEST),
        ] {
            if has(flag) {
                state |= wanted;
            }
        }
    }
    state.0 as u32
}

fn push_scoped_global(out: &mut Vec<CompactBarrier>, sync_before: u32, sync_after: u32) {
    let sb = safe_sync(sync_before);
    let sa = safe_sync(sync_after);
    if !out.iter().any(|c| c.kind == 0 && c.sync_before == sb && c.sync_after == sa) {
        out.push(CompactBarrier {
            kind: 0,
            sync_before: sb,
            sync_after: sa,
            flags: 0,
            subresources: [0; 6],
            resource: std::ptr::null(),
        });
    }
}

/// Classifies an enhanced `Barrier()` call while the title's `groups` pointer
/// is live on the calling thread, returning compact records for replay or
/// indicating that the call can be skipped or needs a global fallback.
pub(crate) fn pack_barrier_groups(count: u32, groups: *const u8) -> PackedGroups {
    if count == 0 {
        return PackedGroups::Skip;
    }
    if groups.is_null() || count > 256 {
        return PackedGroups::Global;
    }
    let mut out = Vec::new();
    let group_ptr = groups.cast::<TitleBarrierGroup>();
    for g in 0..count as usize {
        // SAFETY: title passed `count` barrier groups (`count <= 256`, non-null).
        let group = unsafe { group_ptr.add(g).read_unaligned() };
        if group.num == 0 {
            continue;
        }
        if group.ptr.is_null() || group.num > 4096 {
            return PackedGroups::Global;
        }
        match group.kind {
            0 => {
                let p = group.ptr.cast::<TitleGlobalBarrier>();
                for i in 0..group.num as usize {
                    // SAFETY: title passed `group.num` global barriers (`<= 4096`, non-null).
                    let b = unsafe { p.add(i).read_unaligned() };
                    if global_barrier_needs_host(b.sync_before, b.sync_after, b.access_before, b.access_after) {
                        push_scoped_global(&mut out, b.sync_before, b.sync_after);
                    }
                }
            }
            1 => {
                let p = group.ptr.cast::<TitleTextureBarrier>();
                for i in 0..group.num as usize {
                    // SAFETY: title passed `group.num` texture barriers (`<= 4096`, non-null).
                    let b = unsafe { p.add(i).read_unaligned() };
                    match classify_texture_barrier(b.sync_before, b.sync_after, b.access_before, b.access_after) {
                        TextureBarrierKind::Skip => {}
                        TextureBarrierKind::ScopedGlobal => {
                            push_scoped_global(&mut out, b.sync_before, b.sync_after);
                        }
                        TextureBarrierKind::UavOnly => {
                            if b.resource.is_null() {
                                push_scoped_global(&mut out, b.sync_before, b.sync_after);
                            } else {
                                out.push(CompactBarrier {
                                    kind: 1,
                                    sync_before: safe_sync(b.sync_before),
                                    sync_after: safe_sync(b.sync_after),
                                    flags: 0,
                                    subresources: [0; 6],
                                    resource: b.resource,
                                });
                            }
                        }
                    }
                }
            }
            2 => {
                let p = group.ptr.cast::<TitleBufferBarrier>();
                for i in 0..group.num as usize {
                    // SAFETY: title passed `group.num` buffer barriers (`<= 4096`, non-null).
                    let b = unsafe { p.add(i).read_unaligned() };
                    if buffer_barrier_needs_host(b.sync_before, b.sync_after, b.access_before, b.access_after) {
                        if b.resource.is_null() {
                            return PackedGroups::Global;
                        }
                        out.push(CompactBarrier {
                            kind: 2,
                            sync_before: safe_sync(b.sync_before),
                            sync_after: safe_sync(b.sync_after),
                            flags: (b.access_before | b.access_after) & BUFFER_BARRIER_WRITES,
                            subresources: [0; 6],
                            resource: b.resource,
                        });
                    }
                }
            }
            _ => return PackedGroups::Global,
        }
    }
    if out.is_empty() {
        PackedGroups::Skip
    } else {
        PackedGroups::Narrow(out)
    }
}

/// Replays compact narrowed enhanced barriers on `this`.
#[cfg(windows)]
pub(crate) fn replay_narrow_barrier_groups(this: This, count: usize, items: *const CompactBarrier) {
    use std::sync::atomic::Ordering::Relaxed;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;
    with_state(this, |_, state| state.synced());
    if count == 0 || items.is_null() {
        return;
    }
    let Some(list) = host_list(this) else {
        return;
    };
    // SAFETY: caller passes `count` valid `CompactBarrier` records from the thin tape or stack.
    let slice = unsafe { std::slice::from_raw_parts(items, count) };
    for b in slice.iter().filter(|b| b.kind == 3) {
        if let Some(copy) = crate::resource::host_copy(b.resource).filter(|copy| copy.tr.is_some())
            && let Some(reason) = crate::pandora_tr::Discard::from_barrier(b.sync_before, b.sync_after, b.flags)
        {
            crate::pandora_tr::title_activation();
            list.discard_tr(&copy, reason, b.subresources);
        }
    }
    let compute = list.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE;
    let depth_states: Vec<_> = slice.iter().filter(|b| b.kind == 5).filter_map(|b| {
        let image = crate::resource::native_depth_uav(b.resource)?;
        let (texture, before, after) = list.transition_copy(image, depth_uav_state(b.sync_after, compute))?;
        Some(crate::host::transition(texture, D3D12_RESOURCE_STATES(before as i32), D3D12_RESOURCE_STATES(after as i32)))
    }).collect();
    if !depth_states.is_empty() {
        // SAFETY: the open list retains each depth allocation in its state table.
        unsafe { crate::barstat::rb_title(&list.list, &depth_states) };
    }
    // GPU-resolved descriptors: the title's declarations of unordered
    // access, each texture once a call (its planes and levels come as
    // barriers of their own).
    const UNORDERED: u32 = 0x10;
    let mut replay = false;
    for (k, b) in slice.iter().enumerate().filter(|(_, b)| b.kind == 4) {
        // (Diagnostics: the first of these on depth textures, as the title
        // gave them: its planes and levels come as barriers of their own.)
        #[cfg(feature = "diagnostics")]
        if crate::resource::depth_and_unordered(b.resource) {
            static SAID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
            if SAID.fetch_add(1, std::sync::atomic::Ordering::Relaxed) < 160 {
                tracing::info!(list = ?this, resource = ?b.resource, kind = ?crate::resource::texture_kind(b.resource),
                    access_before = format_args!("{:#x}", b.sync_before), access_after = format_args!("{:#x}", b.sync_after),
                    subresources = ?b.subresources, flags = b.flags,
                    "GPU descriptors: a barrier of the title's begins or ends unordered access to a depth texture (the first 160)");
            }
        }
        if slice[..k].iter().any(|e| e.kind == 4 && e.resource == b.resource) {
            continue;
        }
        let of = |pick: fn(&CompactBarrier) -> u32| {
            slice[k..].iter().filter(|e| e.kind == 4 && e.resource == b.resource).any(|e| pick(e) & UNORDERED != 0)
        };
        replay |= crate::pandora_gpu_desc::declared(list, b.resource, of(|e| e.sync_before), of(|e| e.sync_after));
    }
    if replay {
        with_state(this, |list, state| state.replay(list));
    }
    let enhanced = crate::host::host().is_some_and(crate::host::place::enhanced_barriers);
    let engine = enhanced && crate::pandora_native_adapt::sync::engine_labels();
    let sync = |bits: u32| {
        if list.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE {
            const COMPUTE_SYNC: u32 = (D3D12_BARRIER_SYNC_ALL.0 | D3D12_BARRIER_SYNC_COMPUTE_SHADING.0
                | D3D12_BARRIER_SYNC_COPY.0 | D3D12_BARRIER_SYNC_EXECUTE_INDIRECT.0
                | D3D12_BARRIER_SYNC_RAYTRACING.0 | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0
                | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_COPY_RAYTRACING_ACCELERATION_STRUCTURE.0
                | D3D12_BARRIER_SYNC_EMIT_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO.0) as u32;
            if bits & !COMPUTE_SYNC != 0 {
                return D3D12_BARRIER_SYNC_ALL;
            }
        }
        D3D12_BARRIER_SYNC(bits as i32)
    };
    let mut globals: Vec<D3D12_GLOBAL_BARRIER> = Vec::new();
    let mut buffers: Vec<D3D12_BUFFER_BARRIER> = Vec::new();
    let mut seen_bufs: Vec<(This, u32, u32)> = Vec::new();
    let mut legacy_uavs: Vec<Barrier> = Vec::new();
    let mut need_global_uav = false;
    for &b in slice {
        match b.kind {
            0 => {
                if enhanced {
                    globals.push(D3D12_GLOBAL_BARRIER {
                        SyncBefore: sync(b.sync_before),
                        SyncAfter: sync(b.sync_after),
                        AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                        AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                    });
                } else {
                    need_global_uav = true;
                }
            }
            1 => {
                if engine {
                    // This is an execution/cache dependency between UAV
                    // accesses on this list. The engine's queue fences
                    // carry cross-queue ownership. Naming a whole PC texture
                    // in a legacy UAV barrier expands the affected range.
                    let sb = sync(b.sync_before);
                    let sa = sync(b.sync_after);
                    let access = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
                    if !globals.iter().any(|g| g.SyncBefore == sb && g.SyncAfter == sa && g.AccessBefore == access && g.AccessAfter == access) {
                        globals.push(D3D12_GLOBAL_BARRIER {
                            SyncBefore: sb, SyncAfter: sa, AccessBefore: access, AccessAfter: access,
                        });
                    }
                    continue;
                }
                if crate::resource::is_aliased(b.resource) {
                    if enhanced {
                        let sb = sync(b.sync_before);
                        let sa = sync(b.sync_after);
                        if !globals.iter().any(|g| g.SyncBefore == sb && g.SyncAfter == sa) {
                            globals.push(D3D12_GLOBAL_BARRIER {
                                SyncBefore: sb,
                                SyncAfter: sa,
                                AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                                AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                            });
                        }
                    } else {
                        need_global_uav = true;
                    }
                    continue;
                }
                let copy = crate::resource::host_resource(b.resource);
                let target = crate::resource::twin_resource(b.resource).or(copy.as_deref());
                if let Some(tex) = target {
                    let raw = tex.as_raw().cast_const().cast();
                    if !legacy_uavs.iter().any(|h| h.first == raw) {
                        list.keep(tex);
                        if let Some(copy) = copy {
                            list.keep_texture(copy.0);
                        }
                        legacy_uavs.push(Barrier {
                            kind: 2,
                            flags: 0,
                            first: raw,
                            second: 0,
                            last: 0,
                        });
                    }
                } else {
                    need_global_uav = true;
                }
            }
            2 => {
                let shadows = crate::resource::buffer_bytes(b.resource)
                    .map(|(data, size)| crate::shadow::peek_overlapping(data as u64, size))
                    .unwrap_or_default();
                if !shadows.is_empty() {
                    for shadow in shadows {
                        let raw = shadow.buffer.as_raw().cast_const().cast();
                        list.keep(&shadow.buffer);
                        list.note_buffer_access(&shadow, b.flags != 0);
                        if enhanced {
                            let key = (raw, b.sync_before, b.sync_after);
                            if !seen_bufs.contains(&key) {
                                seen_bufs.push(key);
                                buffers.push(D3D12_BUFFER_BARRIER {
                                    SyncBefore: sync(b.sync_before),
                                    SyncAfter: sync(b.sync_after),
                                    AccessBefore: D3D12_BARRIER_ACCESS_COMMON,
                                    AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
                                    pResource: std::mem::ManuallyDrop::new(Some(shadow.buffer.clone())),
                                    Offset: 0,
                                    Size: u64::MAX,
                                });
                            }
                        } else if !legacy_uavs.iter().any(|h| h.first == raw) {
                            legacy_uavs.push(Barrier {
                                kind: 2,
                                flags: 0,
                                first: raw,
                                second: 0,
                                last: 0,
                            });
                        }
                    }
                } else {
                    need_global_uav = true;
                }
            }
            3 | 4 | 5 => {}
            _ => need_global_uav = true,
        }
        if need_global_uav {
            break;
        }
    }
    if need_global_uav {
        for b in &mut buffers {
            // SAFETY: each entry was created with `ManuallyDrop::new(Some(clone))` once.
            unsafe { std::mem::ManuallyDrop::drop(&mut b.pResource) };
        }
        crate::host::place::NARROW_STATS[3].fetch_add(1, Relaxed);
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { gpu_barriers!(list.list, ResourceBarrier, &[barrier], true) };
        return;
    }
    let mut emitted_enhanced = false;
    if !globals.is_empty() || !buffers.is_empty() {
        let mut groups = Vec::with_capacity(2);
        if !globals.is_empty() {
            groups.push(D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_GLOBAL,
                NumBarriers: globals.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pGlobalBarriers: globals.as_ptr(),
                },
            });
        }
        if !buffers.is_empty() {
            groups.push(D3D12_BARRIER_GROUP {
                Type: D3D12_BARRIER_TYPE_BUFFER,
                NumBarriers: buffers.len() as u32,
                Anonymous: D3D12_BARRIER_GROUP_0 {
                    pBufferBarriers: buffers.as_ptr(),
                },
            });
        }
        crate::barstat::enhanced(globals.len(), buffers.len(), 0);
        emitted_enhanced = list.record_engine(|recorder| {
            // SAFETY: the barrier arrays live through the call and the host
            // flight retains their resources with the recording.
            unsafe { recorder.engine_commands()?.enhanced_barriers(&groups, true) }
        }).is_ok();
    }
    for b in &mut buffers {
        // SAFETY: each entry was created with `ManuallyDrop::new(Some(clone))` once.
        unsafe { std::mem::ManuallyDrop::drop(&mut b.pResource) };
    }
    if !emitted_enhanced && (!globals.is_empty() || !buffers.is_empty()) {
        crate::host::place::NARROW_STATS[3].fetch_add(1, Relaxed);
        // SAFETY: the same layout; no resource named.
        let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
        // SAFETY: an open list.
        unsafe { gpu_barriers!(list.list, ResourceBarrier, &[barrier], true) };
        return;
    }
    if !legacy_uavs.is_empty() {
        // SAFETY: same layout as `D3D12_RESOURCE_BARRIER`; resources kept alive on `list`.
        let host = unsafe {
            std::slice::from_raw_parts(
                legacy_uavs.as_ptr().cast::<D3D12_RESOURCE_BARRIER>(),
                legacy_uavs.len(),
            )
        };
        // SAFETY: open list and live resources.
        unsafe { gpu_barriers!(list.list, ResourceBarrier, host, true) };
    }
    crate::host::place::NARROW_STATS[2].fetch_add(1, Relaxed);
}

/// The enhanced barriers `(group count, groups)`: buffer, texture and
/// global barriers with layouts instead of states. Every host use of a
/// title texture (clears, copies) moves its host copy to the state it needs
/// first, so only their ordering matters: one barrier on every shader
/// write (the title's buffer barriers order compute passes).
extern "system" fn barrier_groups(this: This, count: u32, groups: *const u8) {
    #[cfg(all(windows, feature = "diagnostics"))]
    crate::record_census::count("title", "barrier_groups", 1);
    // The groups are read only where what they say is used: in diagnostics
    // builds, or with `VICTORY_GROUP_WAITS` set. Else every call waits, as
    // before, and nothing of them is looked at.
    #[cfg(windows)]
    let writes = if cfg!(feature = "diagnostics") || group_waits_set() != 0 {
        // SAFETY: the title's groups, for this call.
        unsafe { group_writes(groups, count) }
    } else {
        GroupWrites::Ended
    };
    // Diagnostics: counted by what they say, and left out under
    // `VICTORY_BARRIER_TEST=groups`.
    #[cfg(all(windows, feature = "diagnostics"))]
    if count > 0 {
        use crate::copystat::C;
        crate::copystat::add(C::WaitsForGroups, 1);
        crate::copystat::add(
            match writes {
                GroupWrites::Ended => C::GroupsEndWrites,
                GroupWrites::Begun => C::GroupsBeginWrites,
                GroupWrites::Other => C::GroupsOther,
            },
            1,
        );
        // SAFETY: as above.
        unsafe {
            audit_native_groups(count, groups);
            group_barriers(groups, count, crate::copystat::group_barrier);
        }
        if crate::copystat::barrier_test() & 1 != 0 {
            return;
        }
    }
    #[cfg(windows)]
    if count > 0 {
        let activations = tr_group_activations(count, groups);
        if !activations.is_empty() {
            replay_narrow_barrier_groups(this, activations.len(), activations.as_ptr());
        }
        let scoped = crate::host::place::narrow_groups() || crate::pandora_native_adapt::commands::engine_barriers();
        if scoped {
            if !groups.is_null() {
                match pack_barrier_groups(count, groups) {
                    PackedGroups::Skip => {
                        with_state(this, |_, state| state.synced());
                        crate::host::place::NARROW_STATS[1].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                        return;
                    }
                    PackedGroups::Narrow(items) => {
                        replay_narrow_barrier_groups(this, items.len(), items.as_ptr());
                        return;
                    }
                    PackedGroups::Global => {
                        crate::host::place::NARROW_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    }
                }
            } else {
                crate::host::place::NARROW_STATS[3].fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
        }
        if let Some(list) = host_list(this) {
            use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_BARRIER;
            with_state(this, |_, state| state.synced());
            if !scoped && !group_waits(writes) {
                return;
            }
            title_wait(this, true);
            if wait_needed(this) {
                // SAFETY: the same layout; no resource named.
                let barrier = unsafe { std::mem::transmute::<Barrier, D3D12_RESOURCE_BARRIER>(UAV_BARRIER) };
                // SAFETY: an open list.
                unsafe { crate::barstat::rb_title(&list.list, &[barrier]) };
            }
        }
    }
    #[cfg(not(windows))]
    let _ = (this, count, groups);
}

/// Bottom-of-pipe writes retain the engine's tagged synchronization paths.
extern "system" fn write32(this: This, address: u64, value: u32, _flush: u32, _flags: u32) {
    #[cfg(windows)]
    {
        if crate::pandora_native_adapt::sync::take_list_sync(this as usize, address, crate::pandora_native_adapt::sync::ListSync::Breadcrumb)
            && let Some(frame) = crate::pandora_native_adapt::progress::frame(address)
        {
            write_engine_breadcrumb(this, address, value, frame);
            return;
        }
        write_address(this, address, AddressWrite::Value(u64::from(value)), 4);
    }
    #[cfg(not(windows))]
    let _ = (this, address, value);
}

extern "system" fn write64(this: This, address: u64, value: u64, _flush: u32, flags: u32) {
    #[cfg(windows)]
    {
        if crate::pandora_native_adapt::sync::take_list_sync(this as usize, address, crate::pandora_native_adapt::sync::ListSync::Signal) {
            write_engine_label(this, address, value);
            return;
        }
        if crate::pandora_native_adapt::sync::take_list_sync(this as usize, address, crate::pandora_native_adapt::sync::ListSync::Timestamp) {
            write_engine_timestamp(this, address);
            return;
        }
        // Both console timestamp requests sample the host queue at the
        // engine's command boundary. Queue calibration relates it to QPC.
        let what = match flags {
            1 | 2 => AddressWrite::Timestamp,
            _ => AddressWrite::Value(value),
        };
        write_address(this, address, what, 8);
    }
    #[cfg(not(windows))]
    let _ = (this, address, value, flags);
}

#[cfg(windows)]
fn write_engine_breadcrumb(this: This, address: u64, value: u32, frame: u32) {
    if let Some(host) = host_list(this) {
        host.record_engine_breadcrumb(address, value, frame);
    }
}

#[cfg(windows)]
fn write_engine_timestamp(this: This, address: u64) {
    if let Some(host) = host_list(this) {
        host.record_engine_timestamp(address);
    }
}

#[cfg(windows)]
fn write_engine_label(this: This, address: u64, value: u64) {
    if address != 0 && let Some(host) = host_list(this) {
        host.set_native_label(crate::pandora_native_adapt::sync::LabelSignal { address, value });
        cut_after_label_signal(this);
    }
}

/// Close the physical span at the engine signal and reopen the same context.
#[cfg(windows)]
fn cut_after_label_signal(this: This) {
    // SAFETY: the title passes one of our lists; a list is recorded by
    // one thread at a time and is not submitted while it records.
    let list = unsafe { &mut *this.cast_mut().cast::<List>() };
    let Some(current) = list.host.as_ref() else {
        return;
    };
    let Some(fresh) = fresh_list(list.host_kind) else {
        crate::host::fail(format_args!("could not split the host list at an engine label signal"));
    };
    current.close();
    if let Some(done) = list.host.replace(fresh) {
        // The part so far keeps its waits; nothing stands before the
        // next one but this part itself.
        let waits = std::mem::take(&mut list.gate);
        list.earlier.push(Part { waits, host: done });
    }
    if let Some(host) = list.host.as_ref() {
        list.state.get_mut().replay(host);
    }
}

#[cfg(windows)]
enum AddressWrite {
    Value(u64),
    Timestamp,
}

#[cfg(windows)]
fn write_address(this: This, address: u64, what: AddressWrite, bytes: u64) {
    if address == 0 {
        return;
    }
    with_state(this, |list, state| {
        if record_address_write(list, address, what, bytes).is_some() {
            state.copied();
        } else {
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(address, bytes, "native address write could not be recorded"));
        }
    });
}

#[cfg(windows)]
fn record_address_write(list: &crate::host::HostList, address: u64, what: AddressWrite, bytes: u64) -> Option<()> {
    use crate::pandora_native_rec::Sink;
    use windows::Win32::Graphics::Direct3D12::*;
    use windows::core::Interface;

    let host = crate::host::host_made()?;
    let target = AddressBuffer::find(address, bytes)?;
    let (buffer, offset) = target.operands(address);
    let recorded = match what {
        AddressWrite::Value(value) => {
            if !offset.is_multiple_of(4) {
                return None;
            }
            let commands = list.list.cast::<ID3D12GraphicsCommandList2>().ok()?;
            target.copy_access(list, host, true, true);
            // SAFETY: the owner covers both requested words. The open list
            // holds it for execution and gives it COPY_DEST access.
            unsafe {
                let dest = buffer.GetGPUVirtualAddress() + offset;
                let params = [
                    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: dest, Value: value as u32 },
                    D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: dest + 4, Value: (value >> 32) as u32 },
                ];
                let modes = [D3D12_WRITEBUFFERIMMEDIATE_MODE_MARKER_OUT; 2];
                gpu_command!(commands, true, Sync, WriteBufferImmediate((bytes / 4) as u32, params.as_ptr(), Some(modes.as_ptr())));
            }
            true
        }
        AddressWrite::Timestamp => {
            if !offset.is_multiple_of(8) {
                return None;
            }
            let mut heap = None;
            // SAFETY: a timestamp slot for this list and a local output pointer.
            unsafe {
                host.device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC {
                    Type: if list.kind == D3D12_COMMAND_LIST_TYPE_COPY {
                        D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP
                    } else {
                        D3D12_QUERY_HEAP_TYPE_TIMESTAMP
                    },
                    Count: 1,
                    NodeMask: 0,
                }, &mut heap).ok()?;
            }
            let heap = heap?;
            target.copy_access(list, host, true, true);
            let recorded = list.record_transfer(|sink| {
                sink.end_query(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                sink.resolve_query(&heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 1, buffer, offset);
                Ok(())
            });
            if recorded {
                list.keep(&heap);
            }
            recorded
        }
    };
    target.copy_access(list, host, true, false);
    recorded.then_some(())?;
    target.written(list, address, bytes);
    Some(())
}

/// The list methods by their slot in older titles' lists (the 2020-era
/// layout): IUnknown 3, object 4, device child 1, list 1, graphics list 96
/// (59 as on PC, then console ones), then versions 1-6 (6 + 1 + 1 + 11 + 3
/// + 13): 140 slots.
const METHODS: [(usize, *const ()); 54] = [
    (0, list_query as *const ()),
    (2, list_release as *const ()),
    (7, object::parent_device as *const ()),      // 0x38
    (8, list_type as *const ()),                  // 0x40
    (9, close as *const ()),                      // 0x48
    (10, reset as *const ()),                     // 0x50
    (12, state::draw as *const ()),               // 0x60 instanced
    (13, state::draw_indexed as *const ()),       // 0x68 indexed
    (14, state::dispatch as *const ()),           // 0x70
    (15, copy_buffer_region as *const ()),        // 0x78
    (16, copy_texture_region as *const ()),       // 0x80
    (17, copy_resource as *const ()),             // 0x88
    (19, resolve as *const ()),                   // 0x98
    (20, state::topology as *const ()),           // 0xa0
    (21, state::viewports as *const ()),          // 0xa8
    (22, state::scissors as *const ()),           // 0xb0
    (23, state::blend_factor as *const ()),       // 0xb8
    (24, state::stencil_ref as *const ()),        // 0xc0
    (25, set_pipeline as *const ()),              // 0xc8
    (26, barrier as *const ()),                   // 0xd0
    (32, state::heaps as *const ()),              // 0x100
    (33, ignored_state as *const ()),             // 0x108 compute root signature
    (34, ignored_state as *const ()),             // 0x110 graphics root signature
    (35, state::compute_table as *const ()),      // 0x118
    (36, state::graphics_table as *const ()),     // 0x120
    (37, state::compute_constant as *const ()),   // 0x128
    (38, state::graphics_constant as *const ()),  // 0x130
    (39, state::compute_constants as *const ()),  // 0x138
    (40, state::graphics_constants as *const ()), // 0x140
    (41, state::compute_view as *const ()),       // 0x148 CBV
    (42, state::graphics_view as *const ()),      // 0x150 CBV
    (43, state::compute_view as *const ()),       // 0x158 SRV
    (44, state::graphics_view as *const ()),      // 0x160 SRV
    (45, state::compute_view as *const ()),       // 0x168 UAV
    (46, state::graphics_view as *const ()),      // 0x170 UAV
    (47, state::index_buffer as *const ()),       // 0x178
    (48, state::vertex_buffers as *const ()),     // 0x180
    (50, state::targets as *const ()),            // 0x190
    (51, clear_dsv as *const ()),                 // 0x198
    (52, clear_rtv as *const ()),                 // 0x1a0
    (53, clear_uav_uint as *const ()),            // 0x1a8
    (54, clear_uav_float as *const ()),           // 0x1b0
    (59, execute_indirect as *const ()),          // 0x1d8 indirect
    (60, copy_memory as *const ()),               // 0x1e0
    (68, state::depth_bounds as *const ()),       // 0x220 depth bounds
    (69, write32 as *const ()),                   // 0x228
    (70, write64 as *const ()),                   // 0x230
    (71, wait_value as *const ()),                // 0x238, 32 bits
    (72, wait_value64 as *const ()),              // 0x240, 64 bits
    (73, depth_force_z_order_x as *const ()),     // 0x248 pixel shader depth order
    (83, copy_texture_region_x as *const ()),     // 0x298
    (84, copy_resource_x as *const ()),           // 0x2a0
    (124, shading_rate as *const ()),             // 0x3e0 shading rate
    (127, state::dispatch_mesh as *const ()),     // 0x3f8 mesh dispatch
];
/// The rest of [`METHODS`], kept apart only to stay readable.
const MORE_METHODS: [(usize, *const ()); 9] = [
    (28, begin_query as *const ()),             // 0xe0 BeginQuery
    (29, end_query as *const ()),             // 0xe8 EndQuery
    (30, resolve_queries as *const ()),        // 0xf0
    (78, dispatch_x as *const ()),             // 0x270
    (98, state::dispatch_mesh_x as *const ()), // 0x310
    (99, driver_hint as *const ()),            // 0x318
    // Pipeline syncs at the top and bottom of the pipe, 0x408 and 0x410.
    (129, sync as *const ()),
    (130, sync as *const ()),
    (137, reset_x as *const ()), // 0x448
];

/// Newer titles' lists have two more methods in the console part of the
/// base list, after the clears (0x198/0x1a0 as before) and before
/// ExecuteIndirect, which moved from 0x1d8 to 0x1e8: every slot from 0x1d8
/// on is two later. First inferred from the title's call shapes, now as
/// the console's `ID3D12GraphicsCommandList8` has it
/// (the test `newer_list_slots_are_where_the_console_puts_them` names each one
/// we fill): ExecuteIndirect 0x1e8, bottom-of-pipe writes 0x238/0x240,
/// waits 0x248/0x250, depth bounds 0x230, `RSSetShadingRate` 0x3f0
/// (`RSSetShadingRateX` 0x400 is not written), syncs 0x418/0x420, ResetX
/// 0x458 (asserts on failure).
const fn newer_slot(slot: usize) -> usize {
    if slot >= 59 { slot + 2 } else { slot }
}

/// Methods only newer titles' lists have. 0x490: the enhanced barrier
/// `Barrier(group count, groups)`, with 16-byte groups `(type, count,
/// barriers)` and 40-byte buffer barriers (title+0x95e0 builds them).
/// 0x470: `OMSetSampleMaskX(quad sample mask)`, from the title's state
/// flush. 0x4a0: `AllocateFromCommandAllocatorX`.
const NEWER_METHODS: [(usize, *const ()); 3] = [
    (142, sample_mask_x as *const ()),
    (146, barrier_groups as *const ()),
    (148, allocate_upload as *const ()),
];

const fn list_table(newer: bool) -> [*const (); 160] {
    let mut f = object::d3d12_object(object::missing_table::<LIST, 160>());
    let mut i = 0;
    while i < METHODS.len() + MORE_METHODS.len() {
        let (slot, method) = if i < METHODS.len() {
            METHODS[i]
        } else {
            MORE_METHODS[i - METHODS.len()]
        };
        f[if newer { newer_slot(slot) } else { slot }] = method;
        i += 1;
    }
    let mut i = 0;
    while newer && i < NEWER_METHODS.len() {
        f[NEWER_METHODS[i].0] = NEWER_METHODS[i].1;
        i += 1;
    }
    f
}

/// Every slot up to the limit exists and logs, for the methods newer
/// titles add.
static LIST_FUNCTIONS: Table<160> = Table(list_table(false));
static NEWER_LIST_FUNCTIONS: Table<160> = Table(list_table(true));
const _: () = assert!(object::slots(&LIST_FUNCTIONS) >= object::console_slots::LIST);
const _: () = assert!(object::slots(&NEWER_LIST_FUNCTIONS) >= object::console_slots::LIST);
#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::slot;

    #[cfg(all(windows, feature = "diagnostics"))]
    #[test]
    fn checked_compute_lists_record_at_the_console_call() {
        use windows::Win32::Graphics::Direct3D12::D3D12_COMMAND_LIST_TYPE_COMPUTE;

        const CHILD: &str = "PANDORA_TEST_ENGINE_LIST_KIND";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "list::tests::checked_compute_lists_record_at_the_console_call",
                    "--skip",
                    "inplace::tests::warp_",
                ])
                .env(CHILD, "1")
                .env("VICTORY_D3D12_WARP", "1")
                .status()
                .unwrap();
            assert!(status.success());
            return;
        }

        crate::pandora_native_adapt::sync::enable_engine_labels();
        let null = std::ptr::null();
        let kind = crate::host::pandora_async_compute::TITLE_COMPUTE;
        let desc = ListDesc { kind, flags: 0, nodes: 1, barrier_batch: 0 };
        let mut allocator = null;
        assert_eq!(create_allocator(null, kind, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list_x(null, &desc, allocator, null, &LIST_IIDS[0], &mut list), S_OK);
        let host = host_list_held(list).expect("the console list owns its recording immediately");
        // SAFETY: the console list owns the live host command list.
        assert_eq!(unsafe { host.list.GetType() }, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        assert_eq!(close(list), S_OK);
        let parts = detach_parts(&[list]);
        assert_eq!(parts.len(), 1);
        assert_eq!(parts[0].1[0].host().kind, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        assert_eq!(reset(list, allocator, null), S_OK);
        let reset = host_list_held(list).expect("Reset restores the host recording");
        assert_eq!(reset.kind, D3D12_COMMAND_LIST_TYPE_COMPUTE);
        assert_eq!(reset.title_calls(), 0, "Reset leaves the new recording empty");
        assert_eq!(close(list), S_OK);
        assert_eq!(list_release(list), 0);
        assert_eq!(allocator_release(allocator), 0);
    }

    /// Every slot a newer list fills sits where
    /// the console's `ID3D12GraphicsCommandList8` puts
    /// the method it answers, named here by that method's name.
    #[test]
    fn newer_list_slots_are_where_the_console_puts_them() {
        let at = |offset: usize| NEWER_LIST_FUNCTIONS.0[offset / 8];
        #[rustfmt::skip]
        let slots = [
            (0x0, list_query as *const (), "QueryInterface"),
            (0x8, object::add_ref as *const (), "AddRef"),
            (0x10, list_release as *const (), "Release"),
            (0x38, object::parent_device as *const (), "GetDevice"),
            (0x40, list_type as *const (), "GetType"),
            (0x48, close as *const (), "Close"),
            (0x50, reset as *const (), "Reset"),
            (0x60, state::draw as *const (), "DrawInstanced"),
            (0x68, state::draw_indexed as *const (), "DrawIndexedInstanced"),
            (0x70, state::dispatch as *const (), "Dispatch"),
            (0x78, copy_buffer_region as *const (), "CopyBufferRegion"),
            (0x80, copy_texture_region as *const (), "CopyTextureRegion"),
            (0x88, copy_resource as *const (), "CopyResource"),
            (0x98, resolve as *const (), "ResolveSubresource"),
            (0xa0, state::topology as *const (), "IASetPrimitiveTopology"),
            (0xa8, state::viewports as *const (), "RSSetViewports"),
            (0xb0, state::scissors as *const (), "RSSetScissorRects"),
            (0xb8, state::blend_factor as *const (), "OMSetBlendFactor"),
            (0xc0, state::stencil_ref as *const (), "OMSetStencilRef"),
            (0xc8, set_pipeline as *const (), "SetPipelineState"),
            (0xd0, barrier as *const (), "ResourceBarrier"),
            (0xe0, begin_query as *const (), "BeginQuery"),
            (0xe8, end_query as *const (), "EndQuery"),
            (0xf0, resolve_queries as *const (), "ResolveQueryData"),
            (0x100, state::heaps as *const (), "SetDescriptorHeaps"),
            (0x108, ignored_state as *const (), "SetComputeRootSignature"),
            (0x110, ignored_state as *const (), "SetGraphicsRootSignature"),
            (0x118, state::compute_table as *const (), "SetComputeRootDescriptorTable"),
            (0x120, state::graphics_table as *const (), "SetGraphicsRootDescriptorTable"),
            (0x128, state::compute_constant as *const (), "SetComputeRoot32BitConstant"),
            (0x130, state::graphics_constant as *const (), "SetGraphicsRoot32BitConstant"),
            (0x138, state::compute_constants as *const (), "SetComputeRoot32BitConstants"),
            (0x140, state::graphics_constants as *const (), "SetGraphicsRoot32BitConstants"),
            (0x148, state::compute_view as *const (), "SetComputeRootConstantBufferView"),
            (0x150, state::graphics_view as *const (), "SetGraphicsRootConstantBufferView"),
            (0x158, state::compute_view as *const (), "SetComputeRootShaderResourceView"),
            (0x160, state::graphics_view as *const (), "SetGraphicsRootShaderResourceView"),
            (0x168, state::compute_view as *const (), "SetComputeRootUnorderedAccessView"),
            (0x170, state::graphics_view as *const (), "SetGraphicsRootUnorderedAccessView"),
            (0x178, state::index_buffer as *const (), "IASetIndexBuffer"),
            (0x180, state::vertex_buffers as *const (), "IASetVertexBuffers"),
            (0x190, state::targets as *const (), "OMSetRenderTargets"),
            (0x198, clear_dsv as *const (), "ClearDepthStencilView"),
            (0x1a0, clear_rtv as *const (), "ClearRenderTargetView"),
            (0x1a8, clear_uav_uint as *const (), "ClearUnorderedAccessViewUint"),
            (0x1b0, clear_uav_float as *const (), "ClearUnorderedAccessViewFloat"),
            (0x1e8, execute_indirect as *const (), "ExecuteIndirect"),
            (0x1f0, copy_memory as *const (), "CopyMemoryToMemoryX"),
            (0x230, state::depth_bounds as *const (), "OMSetDepthBoundsX"),
            (0x238, write32 as *const (), "Write32BitValueBottomOfPipeX"),
            (0x240, write64 as *const (), "Write64BitValueBottomOfPipeX"),
            (0x248, wait_value as *const (), "Wait32BitValueX"),
            (0x250, wait_value64 as *const (), "Wait64BitValueX"),
            (0x258, depth_force_z_order_x as *const (), "SetPixelShaderDepthForceZOrderX"),
            (0x280, dispatch_x as *const (), "DispatchX"),
            (0x2a8, copy_texture_region_x as *const (), "CopyTextureRegionX"),
            (0x2b0, copy_resource_x as *const (), "CopyResourceX"),
            (0x320, state::dispatch_mesh_x as *const (), "DispatchMeshX"),
            (0x328, driver_hint as *const (), "DriverHintX"),
            (0x3f0, shading_rate as *const (), "RSSetShadingRate"),
            (0x408, state::dispatch_mesh as *const (), "DispatchMesh"),
            (0x418, sync as *const (), "SyncTopOfPipeX"),
            (0x420, sync as *const (), "SyncBottomOfPipeX"),
            (0x458, reset_x as *const (), "ResetX"),
            (0x470, sample_mask_x as *const (), "OMSetSampleMaskX"),
            (0x490, barrier_groups as *const (), "Barrier"),
            (0x4a0, allocate_upload as *const (), "AllocateFromCommandAllocatorX"),
        ];
        for (offset, method, name) in slots {
            assert_eq!(at(offset), method, "{name} at {offset:#x}");
        }
    }

    /// A state value is noted the first time it is set, for the first
    /// eight values; the depth order and shading rate slots take theirs
    /// (null combiners too) without applying them.
    #[test]
    fn unapplied_states_are_noted_once_each() {
        let noted = Noted::new();
        let firsts: Vec<bool> = [3, 3, 4, 3, 4].map(|v| noted.first(v)).into();
        assert_eq!(firsts, [true, false, true, false, false]);
        // Eight in all.
        assert_eq!((10..20).filter(|&v| noted.first(v)).count(), 6);
        let list = std::ptr::null();
        depth_force_z_order_x(list, 1);
        depth_force_z_order_x(list, 0);
        shading_rate(list, 0, std::ptr::null());
        shading_rate(list, 0x5, &[1, 0]);
        shading_rate(list, 0x5, std::ptr::null());
    }

    /// Only the oldest idle lists, those past the age, are stale (memory
    /// stack by skornuta, skornuta/victory-memory-stack 57fb136, GPL-3.0).
    #[cfg(windows)]
    #[test]
    fn only_the_oldest_idle_lists_are_stale() {
        assert_eq!(stale([10, 20, 900, 950].into_iter(), 1000, 100), 2);
        assert_eq!(stale([950u64].into_iter(), 1000, 100), 0);
        assert_eq!(stale(std::iter::empty(), 1000, 100), 0);
        // A clock that reads earlier than a push does not make it stale.
        assert_eq!(stale([2000u64].into_iter(), 1000, 100), 0);
    }

    /// What barrier groups say of unordered access, from the access before
    /// and after of each barrier; groups not understood count as ending one.
    #[test]
    fn barrier_groups_are_read_for_unordered_access() {
        const UNORDERED: u32 = 0x10;
        // Global barriers: sync before, sync after, access before, access after.
        let global = |access: [[u32; 2]; 2]| access.map(|[before, after]| [0u32, 0, before, after]);
        let writes = |kind: u32, barriers: &[[u32; 4]]| {
            let group = Group { kind, count: barriers.len() as u32, barriers: barriers.as_ptr().cast() };
            // SAFETY: one group of that many barriers, alive for the call.
            unsafe { group_writes(std::ptr::from_ref(&group).cast(), 1) }
        };
        assert_eq!(writes(0, &global([[1, 2], [UNORDERED, 2]])), GroupWrites::Ended);
        assert_eq!(writes(0, &global([[1, UNORDERED], [2, 4]])), GroupWrites::Begun);
        assert_eq!(writes(0, &global([[1, 2], [4, 8]])), GroupWrites::Other);
        // A kind unknown, and no groups given.
        assert_eq!(writes(3, &global([[1, 2], [4, 8]])), GroupWrites::Ended);
        // SAFETY: nothing is read.
        assert_eq!(unsafe { group_writes(std::ptr::null(), 2) }, GroupWrites::Ended);
    }

    #[test]
    fn every_inline_command_falls_back_to_the_table() {
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(
            create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator),
            S_OK
        );
        let mut list = null;
        let hr = create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list);
        assert_eq!(hr, S_OK);
        // What the title's inline draw checks: put < draw limit.
        // SAFETY: the list is 0x560 bytes.
        let (put, draw_limit, api_limit) = unsafe {
            let at = |o: usize| list.cast::<u8>().add(o).cast::<u64>().read();
            (at(0x18), at(0x28), at(0x30))
        };
        assert!(put >= draw_limit && put >= api_limit);
        // The console's ID3D12GraphicsCommandList6, as the title asks.
        let mut same = null;
        assert_eq!(list_query(list, &LIST_IIDS[7], &mut same), S_OK);
        assert_eq!(same, list);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x10)(list), 1);
        assert_eq!(slot::<extern "system" fn(This) -> u32>(list, 0x40)(list), 0);
        assert_eq!(
            slot::<extern "system" fn(This) -> HRESULT>(list, 0x48)(list),
            S_OK
        );
        // List-owned upload memory: aligned, writable, gone at reset.
        let p = allocate_upload(list, 40, 0x100);
        assert!(!p.is_null() && (p as usize).is_multiple_of(0x100));
        // SAFETY: 40 bytes were handed out.
        unsafe { p.write_bytes(0xab, 40) };
        assert!(allocate_upload(list, 8, 0x30).is_null(), "not a power of two");
        assert_eq!(reset(list, allocator, null), S_OK);
        // SAFETY: the list is ours.
        assert!(unsafe { &(*list.cast::<List>()).uploads }.lock().unwrap().is_empty());
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    #[test]
    fn indirect_single_argument_records_use_their_declared_stride() {
        for (kind, stride) in [(0, 16), (1, 20), (2, 12), (10, 12), (105, 12)] {
            let args = [[kind, 0, 0, 0]];
            assert_eq!(
                indirect_record_bytes(&args, stride, 1),
                Some(u64::from(stride))
            );
            assert_eq!(
                indirect_record_bytes(&args, stride + 4, 3),
                Some(u64::from(stride + 4) * 3)
            );
            assert_eq!(indirect_record_bytes(&args, stride - 4, 1), None);
            assert_eq!(indirect_record_bytes(&args, stride + 1, 1), None);
            assert_eq!(indirect_record_bytes(&args, stride, 0), None);
        }
        assert_eq!(indirect_record_bytes(&[], 12, 1), None);
        assert_eq!(indirect_record_bytes(&[[999, 0, 0, 0]], 12, 1), None);
        assert_eq!(indirect_record_bytes(&[[2, 0, 0, 0]; 2], 24, 1), None);
        let large = u32::MAX - 3;
        assert_eq!(
            indirect_record_bytes(&[[2, 0, 0, 0]], large, u32::MAX),
            Some(u64::from(large) * u64::from(u32::MAX))
        );
    }

    #[test]
    fn indirect_argument_and_count_ranges_stay_inside_the_named_buffer() {
        let base = 0x1000;
        // Three padded 16-byte records at an offset of 16.
        assert_eq!(indirect_buffer_address(base, 64, 16, 48), Some(0x1010));
        assert_eq!(indirect_buffer_address(base, 64, 20, 48), None);
        // The last dword of a count buffer is valid; the next is not.
        assert_eq!(indirect_buffer_address(base, 64, 60, 4), Some(0x103c));
        assert_eq!(indirect_buffer_address(base, 64, 64, 4), None);
        assert_eq!(indirect_buffer_address(base, 63, 60, 4), None);
        assert_eq!(indirect_buffer_address(base, 64, 1, 4), None);
        assert_eq!(indirect_buffer_address(base, 64, 0, 0), None);
        assert_eq!(
            indirect_buffer_address(base, u64::MAX, u64::MAX - 3, 4),
            None
        );
        assert_eq!(indirect_buffer_address(u64::MAX - 3, 64, 4, 4), None);
        assert_eq!(indirect_buffer_address(u64::MAX - 7, 64, 4, 4), None);
    }

    #[test]
    fn indirect_method_keeps_both_console_list_slots() {
        let method = execute_indirect as *const ();
        assert_eq!(list_table(false)[59], method);
        assert_eq!(list_table(true)[61], method);
    }

    #[cfg(windows)]
    #[test]
    fn native_address_writes_and_copies_follow_list_order() {
        let Some(host) = crate::host::host() else {
            eprintln!("no D3D12 device for the native command test");
            return;
        };
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);

        let gpu = crate::pandora_unified::committed_uav_buffer(&host.device, 64 << 10, 64 << 10).unwrap() as u64;
        let cpu = crate::pandora_unified::committed_buffer(&host.device, 64 << 10, 64 << 10, true, false).unwrap();
        let dst = crate::pandora_unified::gpu_address(cpu as u64);
        let label = 0x0123_4567_89ab_cdef;
        write64(list, gpu, label, 0, 0);
        write32(list, gpu + 8, 0x1020_3040, 0, 0);
        copy_memory(list, gpu + 4, gpu, 12, 0);
        write64(list, gpu + 16, 0, 0, 1);
        write64(list, gpu + 24, 0, 0, 2);
        copy_memory(list, dst + 8, gpu + 4, 28, 0);
        // This later write must not change the bytes that the copy observed.
        write64(list, gpu + 4, 0, 0, 0);
        assert_eq!(close(list), S_OK);

        let queue = crate::host::pandora_async_compute::clock_queue(host, None);
        let sample = || {
            let (mut gpu, mut cpu) = (0, 0);
            // SAFETY: the live DIRECT queue fills two local counters.
            unsafe { queue.GetClockCalibration(&mut gpu, &mut cpu) }.unwrap();
            gpu
        };
        let before = sample();
        host.execute(&[host_list_held(list).unwrap()]);
        let after = sample();
        // SAFETY: the GPU has completed and the test still owns the mapping.
        let words = unsafe { std::slice::from_raw_parts(cpu as *const u32, 10) };
        assert_eq!(&words[..5], &[0, 0, 0x89ab_cdef, 0x0123_4567, 0x1020_3040]);
        for pair in words[5..9].chunks_exact(2) {
            let timestamp = u64::from(pair[0]) | (u64::from(pair[1]) << 32);
            assert!(timestamp != 0 && (before..=after).contains(&timestamp), "{before} <= {timestamp} <= {after}");
        }
        assert_eq!(words[9], 0);
        assert_eq!(list_release(list), 0);
        assert_eq!(allocator_release(allocator), 0);
        assert!(crate::pandora_unified::release(gpu as usize));
        assert!(crate::pandora_unified::release(cpu));
    }

    #[cfg(windows)]
    #[test]
    fn native_occlusion_query_resolves_to_the_title_buffer() {
        let Some(host) = crate::host::host() else { return };
        let null = std::ptr::null();
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
        let mut heap = null;
        let desc = crate::query::Desc { kind: 0, count: 2, nodes: 0 };
        assert_eq!(crate::query::create(null, &desc, &object::IUNKNOWN, &mut heap), S_OK);
        let dst = crate::resource::test_buffer_with_heap(32, 3);
        let (data, _) = crate::resource::buffer_bytes(dst).unwrap();
        // SAFETY: this test owns the mapped 32-byte destination.
        unsafe { data.write_bytes(0xff, 32) };
        let mark = |index| slot::<extern "system" fn(This, This, u32, u32)>(list, index);
        let resolve = slot::<extern "system" fn(This, This, u32, u32, u32, This, u64)>(list, 0xf0);
        // An empty binary occlusion query measures zero samples. Slot zero
        // is deliberately unused and must not enter the resolve.
        mark(0xe0)(list, heap, 1, 1);
        mark(0xe8)(list, heap, 1, 1);
        resolve(list, heap, 1, 1, 1, dst, 8);
        resolve(list, heap, 1, 1, 1, dst, u64::MAX - 7);
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(heap), 0);
        // The list keeps the RAM landing target after its caller releases it.
        assert_eq!(release(dst), 1);
        assert_eq!(close(list), S_OK);
        host.execute(&[host_list_held(list).unwrap()]);
        // SAFETY: the completed list still owns the destination.
        assert_eq!(unsafe { std::slice::from_raw_parts(data, 32) },
            &[&[0xff; 8][..], &[0; 8], &[0xff; 16]].concat());
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
    }

    /// A back-copied texture written, whose memory the title then reuses
    /// (its ticket goes stale), and written again in the same list: the
    /// second write re-registers the read-back. The old dedup stopped at the
    /// stale entry and dropped it, a missed read-back (the title's ocean
    /// height map read back nothing).
    #[cfg(windows)]
    #[test]
    fn a_rewritten_back_texture_after_reuse_is_read_back() {
        use crate::object::guid;
        use crate::resource::{create_committed, readback_test_descriptions};
        let Some(_) = crate::host::host() else {
            return; // no host GPU here
        };
        // Make 256x256 R32_FLOAT a back-copied kind, deterministically,
        // independent of the environment.
        let _test_kinds = ResetTestKinds(crate::texback::TEST_KINDS.replace(Some(&[(256, 256, 41)])));
        struct ResetTestKinds(Option<&'static [(u64, u32, u32)]>);
        impl Drop for ResetTestKinds {
            fn drop(&mut self) {
                crate::texback::TEST_KINDS.set(self.0);
            }
        }
        let null = std::ptr::null();
        let (heap, desc) = readback_test_descriptions();
        let resource = guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut tex = null;
        assert_eq!(
            create_committed(null, &heap, 0, &desc, 0, null.cast(), &resource, &mut tex),
            S_OK
        );
        let (_, at, _) = crate::resource::title_texture(tex).expect("synthetic title texture");
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        let new_list = || {
            let mut allocator = null;
            assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
            let mut list = null;
            assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
            (list, allocator)
        };
        let (list, allocator) = new_list();
        let host = host_list(list).expect("a host list");
        host.texture_written(tex);
        assert!(host.back_wanted_fresh(tex), "the write registered a read-back");
        // The title reuses the texture's memory: the ticket goes stale.
        crate::texback::replaced(at);
        assert!(!host.back_wanted_fresh(tex), "the reuse invalidated the read-back");
        // Written again in the same list: the read-back is re-registered, not
        // dropped (the old dedup saw an entry for this texture and stopped).
        host.texture_written(tex);
        assert!(host.back_wanted_fresh(tex), "the second write re-registered the read-back");
        host.close();
        assert_eq!(host.texture_back_count(), 1, "the rewritten texture was read back");
        eprintln!("texture ticket regression exercised on host device");
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
        assert_eq!(release(tex), 0);
    }

    /// Under GPU-resolved descriptors, compute passes write UAV readback
    /// textures in their rest state (`UNORDERED_ACCESS`) without inserting them
    /// into the list's state map. Closing the list must seed `first_state` at
    /// `UNORDERED_ACCESS` (so the prelude does not transition the texture to
    /// `COPY_SOURCE` before the list executes) and return it to
    /// `UNORDERED_ACCESS` after the copy.
    #[cfg(windows)]
    #[test]
    fn gpu_desc_textures_back_keeps_uav_first_state() {
        const UNORDERED_ACCESS: u32 = 0x8;
        use crate::object::guid;
        use crate::resource::{create_committed, host_copy, readback_test_descriptions};
        let Some(_) = crate::host::host() else {
            return;
        };
        struct ResetGuard {
            kinds: Option<&'static [(u64, u32, u32)]>,
            gpu_desc: Option<bool>,
        }
        impl Drop for ResetGuard {
            fn drop(&mut self) {
                crate::texback::TEST_KINDS.set(self.kinds);
                crate::pandora_gpu_desc::set_test_active(self.gpu_desc);
            }
        }
        let _guard = ResetGuard {
            kinds: crate::texback::TEST_KINDS.replace(Some(&[(256, 256, 41)])),
            gpu_desc: crate::pandora_gpu_desc::set_test_active(Some(true)),
        };
        let null = std::ptr::null();
        let (heap, desc) = readback_test_descriptions();
        let resource = guid(
            0x696442be,
            0xa72e,
            0x4059,
            [0xbc, 0x79, 0x5b, 0x5c, 0x98, 0x04, 0x0f, 0xad],
        );
        let mut tex = null;
        assert_eq!(
            create_committed(null, &heap, 0, &desc, 0, null.cast(), &resource, &mut tex),
            S_OK
        );
        let copy = host_copy(tex).expect("host copy for UAV readback texture");
        let mut allocator = null;
        assert_eq!(create_allocator(null, 0, &ALLOCATOR_IIDS[0], &mut allocator), S_OK);
        let mut list = null;
        assert_eq!(create_list(null, 0, 0, allocator, null, &LIST_IIDS[1], &mut list), S_OK);
        let host = host_list(list).expect("a host list");
        assert_eq!(host.state_bounds_of(&copy), None, "texture has not entered list states before write");
        host.texture_written(tex);
        host.close();
        assert_eq!(
            host.state_bounds_of(&copy),
            Some((UNORDERED_ACCESS, UNORDERED_ACCESS)),
            "textures_back must keep first=UAV (not COPY_SOURCE) and rest at UAV"
        );
        let release = |o: This| slot::<extern "system" fn(This) -> u32>(o, 0x10)(o);
        assert_eq!(release(list), 0);
        assert_eq!(release(allocator), 0);
        assert_eq!(release(tex), 0);
    }

    #[test]
    fn narrow_barrier_classification() {
        // Legacy buffer transitions: read-to-read skipped, write/COMMON kept.
        assert!(!buffer_transition_needs_uav(0x40, 0x80)); // NON_PIXEL_SRV -> PIXEL_SRV
        assert!(!buffer_transition_needs_uav(0x1, 0x200)); // VERTEX_AND_CB -> INDIRECT_ARG
        assert!(buffer_transition_needs_uav(0x8, 0x40)); // UAV -> SRV
        assert!(buffer_transition_needs_uav(0x400, 0x1)); // COPY_DEST -> VERTEX_AND_CB
        assert!(buffer_transition_needs_uav(0, 0x80)); // COMMON -> SRV

        // Console pipeline sync flags: color/depth block flushes, shader partial
        // flushes, idle and L1/L2 flushes kept; pure front-end flushes skipped.
        assert!(sync_flags_need_uav(0));
        assert!(sync_flags_need_uav(0x0002_0000)); // CS partial
        assert!(sync_flags_need_uav(0x0020_0000)); // idle
        assert!(sync_flags_need_uav(0x0000_0800)); // BOP L2 writeback
        assert!(sync_flags_need_uav(0x0000_0004 | 0x0000_0008)); // color/depth block data kept
        assert!(!sync_flags_need_uav(0x4000_0000 | 0x0800_0000)); // PFP/KCache only

        // NO_ACCESS execution barriers (with non-zero syncs) are preserved across all kinds.
        assert!(global_barrier_needs_host(0x80, 0x10, 0x8000_0000, 0x8000_0000));
        assert!(buffer_barrier_needs_host(0x80, 0x800, 0x10, 0x8000_0000));
        assert_eq!(
            classify_texture_barrier(0x40, 0x10, 0x8000_0000, 0x8000_0000),
            TextureBarrierKind::ScopedGlobal
        );
        // SYNC_NONE barriers are skipped.
        assert!(!global_barrier_needs_host(0, 0x10, 0x8000_0000, 0x8000_0000));
        assert!(!buffer_barrier_needs_host(0x80, 0, 0x10, 0x80));
        assert_eq!(classify_texture_barrier(0, 0x10, 0x8, 0x80), TextureBarrierKind::Skip);

        // WAR (read -> write) barriers are preserved; pure read -> read barriers are skipped.
        assert!(global_barrier_needs_host(0x10, 0x40, 0x80, 0x8)); // SRV -> RTV
        assert!(!global_barrier_needs_host(0x10, 0x80, 0x80, 0x80)); // SRV -> SRV
        assert!(buffer_barrier_needs_host(0x10, 0x80, 0x80, 0x10)); // SRV -> UAV
        assert!(!buffer_barrier_needs_host(0x8, 0x10, 0x1, 0x80)); // VB -> SRV

        // Enhanced texture barriers: RTV -> SRV narrows to a deduplicated stage-scoped global
        // barrier (never dropped), pure read -> read is skipped, and UAV -> UAV targets the texture.
        let tex_rt_to_srv = [
            TitleTextureBarrier {
                sync_before: 0x40,   // RENDER_TARGET
                sync_after: 0x10,    // PIXEL_SHADING
                access_before: 0x8,  // RENDER_TARGET
                access_after: 0x80,  // SHADER_RESOURCE
                layout_before: 4,
                layout_after: 5,
                resource: std::ptr::null(),
                subresources: [0; 6],
                flags: 0,
            },
            TitleTextureBarrier {
                sync_before: 0x40,
                sync_after: 0x10,
                access_before: 0x8,
                access_after: 0x80,
                layout_before: 4,
                layout_after: 5,
                resource: std::ptr::null(),
                subresources: [0; 6],
                flags: 0,
            },
        ];
        let group = TitleBarrierGroup {
            kind: 1,
            num: 2,
            ptr: tex_rt_to_srv.as_ptr().cast(),
        };
        match pack_barrier_groups(1, (&raw const group).cast()) {
            PackedGroups::Narrow(items) => {
                assert_eq!(items.len(), 1);
                assert_eq!(items[0].kind, 0);
                assert_eq!(items[0].sync_before, 0x40);
                assert_eq!(items[0].sync_after, 0x10);
            }
            _ => panic!("expected deduplicated scoped global barrier for RTV -> SRV"),
        }

        let tex_read_to_read = TitleTextureBarrier {
            sync_before: 0x10,   // PIXEL_SHADING
            sync_after: 0x200,   // COPY
            access_before: 0x80, // SHADER_RESOURCE
            access_after: 0x800, // COPY_SOURCE
            layout_before: 5,
            layout_after: 6,
            resource: std::ptr::null(),
            subresources: [0; 6],
            flags: 0,
        };
        let group = TitleBarrierGroup {
            kind: 1,
            num: 1,
            ptr: (&raw const tex_read_to_read).cast(),
        };
        assert!(matches!(pack_barrier_groups(1, (&raw const group).cast()), PackedGroups::Skip));

        let fake_res = 0x1234usize as This;
        let tex_uav_to_uav = TitleTextureBarrier {
            sync_before: 0x80,   // COMPUTE_SHADING
            sync_after: 0x80,    // COMPUTE_SHADING
            access_before: 0x10, // UNORDERED_ACCESS
            access_after: 0x10,  // UNORDERED_ACCESS
            layout_before: 7,
            layout_after: 7,
            resource: fake_res,
            subresources: [0; 6],
            flags: 0,
        };
        let group = TitleBarrierGroup {
            kind: 1,
            num: 1,
            ptr: (&raw const tex_uav_to_uav).cast(),
        };
        match pack_barrier_groups(1, (&raw const group).cast()) {
            PackedGroups::Narrow(items) => {
                assert_eq!(items.len(), 1);
                assert_eq!(items[0].kind, 1);
                assert_eq!(items[0].resource, fake_res);
            }
            _ => panic!("expected targeted texture UAV barrier"),
        }

        // Enhanced buffer UAV -> indirect barrier narrows to one CompactBarrier.
        let buf_uav = TitleBufferBarrier {
            sync_before: 0x80,   // COMPUTE_SHADING
            sync_after: 0x800,   // EXECUTE_INDIRECT
            access_before: 0x10, // UNORDERED_ACCESS
            access_after: 0x200, // INDIRECT_ARGUMENT
            resource: fake_res,
            offset: 0,
            size: u64::MAX,
        };
        let group = TitleBarrierGroup {
            kind: 2,
            num: 1,
            ptr: (&raw const buf_uav).cast(),
        };
        match pack_barrier_groups(1, (&raw const group).cast()) {
            PackedGroups::Narrow(items) => {
                assert_eq!(items.len(), 1);
                assert_eq!(items[0].kind, 2);
                assert_eq!(items[0].sync_before, 0x80);
                assert_eq!(items[0].sync_after, 0x800);
                assert_eq!(items[0].resource, fake_res);
            }
            _ => panic!("expected narrowed buffer barrier"),
        }

        // Split sync flag is stripped; unknown bits fall back to SYNC_ALL (1).
        assert_eq!(safe_sync(0x80 | 0x8000_0000), 0x80);
        assert_eq!(safe_sync(0x0001_0000), 1);
    }
}
