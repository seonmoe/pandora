//! Which host slots the title's view records still name.
//!
//! A view record is 32 bytes of title memory; the title copies records as
//! bytes and overwrites them without a call. So a host slot (a view made in
//! the bindless heap for a record's key) is alive for as long as some record
//! in one of the title's view heaps carries its index, and no call says when
//! the last one goes. A thread of ours reads the heaps instead, pass after
//! pass, and notes for each index the pass that last found a record naming
//! it; the record writer notes the indices it writes
//! (`crate::descriptor::record`), after the bytes are in place. A slot no
//! record named during a whole pass is taken out of the book
//! ([`super::collect`]); it is given back only when another whole pass and
//! [`super::RETIRE_FRAMES`] went by without a record naming it either (a
//! copy of the record in a table of the frame, made before its last home
//! was overwritten, lives no longer than the lists of that frame).
//!
//! Before this, a view of placed memory kept its slot, and with it the host
//! copy of its texture, until the title viewed the same address with
//! another shape, and then for 600 frames more; a texture streamed in at
//! another address each time left a view and a host copy behind for good
//! (N212: 213,000 views held, 13 GB of host copies of textures the title
//! fills against 5.3 GB with the views made per draw).
//!
//! The heaps are read through the kernel (`crate::host::read_into`), 256 KiB
//! at a time under the roots' lock: a heap the title releases leaves the
//! roots under that lock first ([`unroot`]), and memory the title unmapped
//! reads as nothing. The record writer does not take that lock: it asks
//! [`rooted`] of a copy of the roots kept in atomics.

use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering::{Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Mutex, OnceLock};

/// The slots of the bindless heap (the host caps it at a million views).
const SLOTS: usize = 1 << 20;
/// A slot named by a record outside every view heap: never given back.
const PINNED: u32 = u32::MAX;
/// Bytes of a heap read under the book's lock at a time.
const CHUNK: u64 = 256 << 10;
/// The least time a pass takes: the sweep is not in a hurry.
const PASS_TIME: std::time::Duration = std::time::Duration::from_millis(250);

/// The pass in which each slot was last named.
static SEEN: OnceLock<Box<[AtomicU32]>> = OnceLock::new();
/// The pass under way.
static PASS: AtomicU32 = AtomicU32::new(1);
/// Since the last line: passes ended, records read that named a slot, bytes
/// read, microseconds reading, records written outside every view heap.
pub(super) static SWEEPS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];

/// The title's view heaps, shader-visible or not: first record and bytes.
static ROOTS: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
/// The first [`SPANS`] of them (start, end), for [`rooted`]; a heap past
/// them counts as outside every heap (its records' slots are kept).
static SPANS: [[AtomicU64; 2]; 32] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; 32];
static SPAN_COUNT: AtomicUsize = AtomicUsize::new(0);

fn publish(roots: &[(u64, u64)]) {
    if roots.len() > SPANS.len() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!(heaps = roots.len(), "GPU descriptors: more view heaps than the sweep keeps apart; the views of records in the others are kept for the run"));
    }
    // (Shrunk first, so that no reader takes an entry half written.)
    SPAN_COUNT.store(0, Relaxed);
    for (span, &(start, bytes)) in SPANS.iter().zip(roots) {
        span[0].store(start, Relaxed);
        span[1].store(start.saturating_add(bytes), Relaxed);
    }
    SPAN_COUNT.store(roots.len().min(SPANS.len()), Relaxed);
}

/// The title made a view heap of `bytes` at `start`: its records are read
/// from now on.
pub(super) fn root(start: u64, bytes: u64) {
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    roots.retain(|&(at, _)| at != start);
    roots.push((start, bytes));
    publish(&roots);
    drop(roots);
    start_sweep();
}

/// The view heap at `start` goes: not read any more when this returns.
pub(super) fn unroot(start: u64) {
    let mut roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
    roots.retain(|&(at, _)| at != start);
    publish(&roots);
}

/// Whether `handle` lies in one of the title's view heaps. (While the roots
/// change it may say no of a record that does: that record's slot is kept,
/// which costs a slot and nothing else.)
pub(super) fn rooted(handle: u64) -> bool {
    SPANS[..SPAN_COUNT.load(Relaxed)]
        .iter()
        .any(|span| handle >= span[0].load(Relaxed) && handle < span[1].load(Relaxed))
}

/// How many view heaps are read.
pub(super) fn roots() -> usize {
    ROOTS.lock().unwrap_or_else(|e| e.into_inner()).len()
}

fn seen() -> &'static [AtomicU32] {
    SEEN.get_or_init(|| (0..SLOTS).map(|_| AtomicU32::new(0)).collect())
}

/// The pass under way.
pub(super) fn pass() -> u32 {
    PASS.load(Acquire)
}

/// The pass in which slot `index` was last named (`u32::MAX`: pinned).
pub(super) fn last(index: u32) -> u32 {
    seen().get(index as usize).map_or(PINNED, |s| s.load(SeqCst))
}

/// Slot `index` was given to a new view: named now, whatever it was before.
pub(super) fn begin(index: u32) {
    if let Some(s) = seen().get(index as usize) {
        s.store(PASS.load(Acquire), SeqCst);
    }
}

fn name(index: u32, pass: u32) {
    if index != 0
        && let Some(s) = seen().get(index as usize)
        && s.load(Acquire) < pass
    {
        s.fetch_max(pass, SeqCst);
    }
}

/// A record writer is about to reuse a cached slot. Name it during its
/// lookup, while the sweep is still excluded from returning that slot.
pub(super) fn looked_up(index: u32) {
    name(index, pass());
}

/// A record naming slot `index` was written at `handle` (its bytes are in
/// place). `rooted`: inside one of the title's view heaps, where the sweep
/// finds it; a record anywhere else keeps its slot for the run.
pub(super) fn written(index: u32, rooted: bool) {
    if rooted {
        name(index, PASS.load(Relaxed));
    } else if index != 0 {
        SWEEPS[4].fetch_add(1, Relaxed);
        name(index, PINNED);
    }
}

/// Starts the sweep, once.
fn start_sweep() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let made = std::thread::Builder::new().name("victory view sweep".into()).spawn(run);
        if let Err(error) = made {
            tracing::error!(%error, "GPU descriptors: no thread for the sweep of view records; views are kept for the run");
        }
    });
}

fn run() {
    let mut bytes = vec![0u8; CHUNK as usize];
    loop {
        let pass = PASS.load(Relaxed);
        let started = std::time::Instant::now();
        // (root, bytes of it read, its start when it was begun)
        let (mut k, mut at, mut begun) = (0usize, 0u64, None);
        loop {
            {
                let roots = ROOTS.lock().unwrap_or_else(|e| e.into_inner());
                let Some(&(start, len)) = roots.get(k) else { break };
                if begun.is_some_and(|b| b != start) {
                    // The roots changed under the pass: from the first again
                    // (what was noted stands).
                    (k, at, begun) = (0, 0, None);
                    continue;
                }
                begun = Some(start);
                let n = CHUNK.min(len.saturating_sub(at)) & !31;
                if n == 0 {
                    (k, at, begun) = (k + 1, 0, None);
                    continue;
                }
                let piece = &mut bytes[..n as usize];
                let reading = std::time::Instant::now();
                #[cfg(feature = "diagnostics")]
                let _trace = crate::cpu_frame::span(crate::cpu_frame::Event::Walker, n, 0);
                if !crate::host::read_into((start + at) as *const u8, piece) {
                    crate::host::read_there((start + at) as *const u8, piece);
                }
                let mut named = 0u64;
                for record in piece.chunks_exact(32) {
                    if record[..4] == *b"vVIE" {
                        name(u32::from_le_bytes([record[12], record[13], record[14], record[15]]), pass);
                        named += 1;
                    }
                }
                SWEEPS[1].fetch_add(named, Relaxed);
                SWEEPS[2].fetch_add(n, Relaxed);
                SWEEPS[3].fetch_add(reading.elapsed().as_micros() as u64, Relaxed);
                at += n;
            }
            std::thread::sleep(std::time::Duration::from_micros(500));
        }
        super::collect(pass);
        PASS.store(pass + 1, Release);
        SWEEPS[0].fetch_add(1, Relaxed);
        if let Some(left) = PASS_TIME.checked_sub(started.elapsed()) {
            std::thread::sleep(left);
        }
    }
}
