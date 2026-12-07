//! Sample descriptor work on the calling thread. The measurements include
//! time blocked on a lock, and parent stages include their child stages.

use std::cell::RefCell;
use std::sync::Mutex;
use std::time::Instant;

#[derive(Clone, Copy, Debug)]
pub(crate) enum Stage {
    Begin,
    EngineLoop,
    Selection,
    InputLookup,
    GenerationsWait,
    GenerationLookup,
    ProducerWrite,
    Assemble,
    IndexLock,
    IndexWrite,
    SlabAllocate,
    SlabFill,
    PersistentCapture,
    ApiCapture,
    RetireEpoch,
    RetireIndexed,
    RetireCapture,
    RetireGeneration,
    RetireView,
    RetirePool,
}

use Stage::*;
const STAGES: [Stage; 20] = [
    Begin, EngineLoop, Selection, InputLookup, GenerationsWait,
    GenerationLookup, ProducerWrite, Assemble, IndexLock, IndexWrite,
    SlabAllocate, SlabFill, PersistentCapture, ApiCapture, RetireEpoch, RetireIndexed,
    RetireCapture, RetireGeneration, RetireView, RetirePool,
];

#[derive(Clone, Copy)]
struct Count {
    calls: u64,
    samples: u64,
    ns: u64,
}

type Counts = [Count; STAGES.len()];
const EMPTY: Count = Count { calls: 0, samples: 0, ns: 0 };
static ALL: Mutex<Vec<(u32, Counts)>> = Mutex::new(Vec::new());

thread_local! {
    static MINE: RefCell<(u64, Counts)> = const { RefCell::new((0, [EMPTY; STAGES.len()])) };
}

pub(crate) struct Timer(Stage, Instant);

impl Stage {
    pub(crate) fn sample(self) -> Option<Timer> {
        if !crate::asked_for!("VICTORY_ENGINE_BINDINGS_PROFILE") {
            return None;
        }
        MINE.with_borrow_mut(|(events, counts)| {
            counts[self as usize].calls += 1;
            *events += 1;
            if events.is_multiple_of(2048) {
                // SAFETY: this reads the ID of the calling Windows thread.
                let id = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
                let mut all = ALL.lock().unwrap_or_else(|e| e.into_inner());
                if let Some((_, totals)) = all.iter_mut().find(|(thread, _)| *thread == id) {
                    for (total, count) in totals.iter_mut().zip(*counts) {
                        total.calls += count.calls;
                        total.samples += count.samples;
                        total.ns += count.ns;
                    }
                } else {
                    all.push((id, *counts));
                }
                *counts = [EMPTY; STAGES.len()];
            }
            // Mix the sequence to avoid always timing the same recipe lane.
            let seed = events.wrapping_mul(0x9E37_79B9_7F4A_7C15);
            (seed >> 58 == 0).then(|| Timer(self, Instant::now()))
        })
    }
}

impl Drop for Timer {
    fn drop(&mut self) {
        let ns = self.1.elapsed().as_nanos() as u64;
        MINE.with_borrow_mut(|(_, counts)| {
            let count = &mut counts[self.0 as usize];
            count.samples += 1;
            count.ns += ns;
        });
    }
}

pub(super) fn line() {
    let rows = std::mem::take(&mut *ALL.lock().unwrap_or_else(|e| e.into_inner()));
    for (thread, counts) in rows {
        for (stage, count) in STAGES.into_iter().zip(counts) {
            if count.calls != 0 || count.samples != 0 {
                tracing::info!(thread, ?stage, calls = count.calls, samples = count.samples,
                    ns = count.ns, "descriptor recording profile");
            }
        }
    }
}
