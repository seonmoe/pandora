//! Binding reuse and argument visibility on a host recording.
//!
//! Bindings shared (`VICTORY_EI_NATIVE_REUSE=0`: off): a bind that finds
//! the host list as the last bind of its kind left it (same pipeline, root
//! signature, heaps; the root signature not set again since), with nothing
//! in the list moved since (its epoch, TR states, the host copies), the
//! title's root arguments the stages read as they were (root constants may
//! differ), every published table still current, and the descriptor records
//! the other tables were made from unchanged, records nothing but the user
//! data that changed (`crate::draw::State::bind`).

#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[cfg(test)]
use windows::Win32::Graphics::Direct3D12::*;
#[cfg(test)]
use windows::core::Interface;

/// Whether `name` is set to 0 (read once per call site).
macro_rules! zero {
    ($name:literal) => {{
        static ZERO: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ZERO.get_or_init(|| std::env::var_os($name).is_some_and(|v| v == "0"))
    }};
}

/// `VICTORY_EI_NATIVE=1`, or `VICTORY_NATIVE=1` without `VICTORY_EI_NATIVE=0`.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    let on = crate::asked_for!("VICTORY_EI_NATIVE", crate::asked_for!("VICTORY_NATIVE"));
    static SAID: std::sync::Once = std::sync::Once::new();
    if on {
        SAID.call_once(|| {
            tracing::info!(
                reuse = !zero!("VICTORY_EI_NATIVE_REUSE"),
                "reuse native bindings (VICTORY_EI_NATIVE)"
            )
        });
    }
    on
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests: [`on`] on this thread whatever the environment says (`None`: as it says).
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCED.set(on);
}

/// Consecutive bindings are shared ([`on`], without `VICTORY_EI_NATIVE_REUSE=0`).
pub(crate) fn reuse() -> bool {
    on() && !zero!("VICTORY_EI_NATIVE_REUSE")
}

#[cfg(test)]
pub(crate) fn record_fence(list: &ID3D12GraphicsCommandList) -> bool {
    let Ok(list7) = list.cast::<ID3D12GraphicsCommandList7>() else {
        return false;
    };
    let barrier = [D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC(
            D3D12_BARRIER_SYNC_ALL_SHADING.0 | D3D12_BARRIER_SYNC_COPY.0 | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW.0,
        ),
        SyncAfter: D3D12_BARRIER_SYNC_EXECUTE_INDIRECT,
        AccessBefore: D3D12_BARRIER_ACCESS(D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0 | D3D12_BARRIER_ACCESS_COPY_DEST.0),
        AccessAfter: D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT,
    }];
    let group = [D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL,
        NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: barrier.as_ptr() },
    }];
    // SAFETY: an open list; a global barrier names no resource.
    gpu_mark!(list, Ours, "native indirect global barrier");
    unsafe { gpu_barriers!(list7, Barrier, &group) };
    true
}

/// Whether the direct path's arguments may have been written since its last
/// fence, as the batched clamp decides when it opens a new batch
/// (`crate::draw::batches`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Fence {
    /// A fence was recorded and nothing that ends a batch came since.
    pub(crate) open: bool,
    /// Dispatches since, which may have written arguments (ending it at the
    /// title's next wait or draw, `VICTORY_INDIRECT_BATCH=2`/`3`).
    pub(crate) wrote: bool,
}

impl Fence {
    /// Shaders that can write buffers were recorded; `deferred`: the batch
    /// ends at the title's next wait (`VICTORY_INDIRECT_BATCH>=2`), else now.
    pub(crate) fn buffers_written(&mut self, deferred: bool) {
        if deferred {
            self.wrote = true;
        } else {
            *self = Fence::default();
        }
    }

    /// Something that ends a batch at once: a draw whose shaders store, a
    /// copy, another host list.
    pub(crate) fn end(&mut self) {
        *self = Fence::default();
    }

    /// The title waits (a barrier, a pipeline sync), or a draw follows
    /// dispatches: what they wrote is read from here on.
    pub(crate) fn synced(&mut self) {
        if self.wrote {
            *self = Fence::default();
        }
    }

    /// Whether an execution now needs a fence first; the fence is then open.
    pub(crate) fn needed(&mut self) -> bool {
        let needed = !self.open;
        *self = Fence { open: true, wrote: false };
        needed
    }
}

/// Why a binding was not shared with the one before it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    /// No earlier binding of this kind in the list (or it was let go).
    None = 0,
    /// Another host pipeline.
    Pipeline,
    /// The root signature was set again (or is another).
    Root,
    /// Other heaps.
    Heaps,
    /// Another host list, or this one after its reset.
    List,
    /// Something in the list changed what readiness established (a
    /// resource state, a TR alias, a twin, title memory written by a step;
    /// `crate::host::HostList::moves`).
    Moves,
    /// A host copy was replaced or grew.
    Copies,
    /// Another depth target tested.
    Depth,
    /// The title changed a root argument the stages read (not only root
    /// constants).
    Roots,
    /// A published table went stale.
    Published,
    /// A table slot the binding reads is not held unchanged.
    Records,
    /// Not shared: title memory by address, a structure builder, the
    /// ambient light's programs, stores picked by index, big tables.
    Ineligible,
}

#[cfg(feature = "diagnostics")]
const MISSES: usize = 12;
#[cfg(feature = "diagnostics")]
const MISS_NAMES: [&str; MISSES] = [
    "first", "pipeline", "root signature", "heaps", "new list", "state moves", "host copies changed", "depth",
    "title roots", "publication stale", "a table slot changed", "not eligible",
];

/// Why a table slot was made again (`crate::draw::State`'s per-slot reuse).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SlotMiss {
    /// The list holds none for this slot and table layout (first use, or
    /// let go when what readiness depends on moved).
    None = 0,
    /// Another title table at the slot.
    Table,
    /// Root constants pick other entries.
    Selected,
    /// Its publication went stale.
    Published,
    /// The descriptor records it was made from changed.
    Records,
}

#[cfg(feature = "diagnostics")]
const SLOT_MISSES: usize = 5;
#[cfg(feature = "diagnostics")]
const SLOT_MISS_NAMES: [&str; SLOT_MISSES] =
    ["none held", "another table", "other entries picked", "publication stale", "records changed"];

#[cfg(feature = "diagnostics")]
const SHARED: usize = 0;
#[cfg(feature = "diagnostics")]
const SHARED_CONSTANTS: usize = SHARED + 1;
#[cfg(feature = "diagnostics")]
const SHARED_NS: usize = SHARED + 2;
#[cfg(feature = "diagnostics")]
const MISSED: usize = SHARED + 3;
/// Table slots reused, made again by reason, and let go.
#[cfg(feature = "diagnostics")]
const SLOT_HITS: usize = MISSED + MISSES;
#[cfg(feature = "diagnostics")]
const SLOT_MISSED: usize = SLOT_HITS + 1;
#[cfg(feature = "diagnostics")]
const SLOTS_DROPPED: usize = SLOT_MISSED + SLOT_MISSES;
#[cfg(feature = "diagnostics")]
static COUNTS: [AtomicU64; SLOTS_DROPPED + 1] = [const { AtomicU64::new(0) }; SLOTS_DROPPED + 1];

/// A binding was shared (`constants`: its root constants were set again),
/// in what began at `started`.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_shared(constants: bool, started: std::time::Instant) {
    COUNTS[if constants { SHARED_CONSTANTS } else { SHARED }].fetch_add(1, Relaxed);
    COUNTS[SHARED_NS].fetch_add(started.elapsed().as_nanos() as u64, Relaxed);
}

/// A binding was made afresh, for `why`.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_missed(why: Miss) {
    COUNTS[MISSED + why as usize].fetch_add(1, Relaxed);
}

/// A table slot was reused (`None`) or made again, for the reason given.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_slot(why: Option<SlotMiss>) {
    COUNTS[why.map_or(SLOT_HITS, |w| SLOT_MISSED + w as usize)].fetch_add(1, Relaxed);
}

/// `n` table slots a list held were let go: what readiness depends on moved.
#[cfg(feature = "diagnostics")]
pub(crate) fn note_slots_dropped(n: u64) {
    COUNTS[SLOTS_DROPPED].fetch_add(n, Relaxed);
}

/// The frame lines, per frame of the last `frames`.
pub(crate) fn line(frames: f64) {
    #[cfg(feature = "diagnostics")]
    {
        if !on() {
            return;
        }
        let take = |i: usize| COUNTS[i].swap(0, Relaxed) as f64;
        let shared = take(SHARED);
        let constants = take(SHARED_CONSTANTS);
        let shared_us = take(SHARED_NS) / 1e3 / (shared + constants).max(1.0);
        let missed: Vec<(usize, f64)> = (0..MISSES).map(|i| (i, take(MISSED + i))).collect();
        let misses: f64 = missed.iter().map(|m| m.1).sum();
        let missed: Vec<String> = missed.iter().map(|&(i, n)| format!("{} {:.0}", MISS_NAMES[i], n / frames)).collect();
        let slot_hits = take(SLOT_HITS);
        let slot_missed: Vec<f64> = (0..SLOT_MISSES).map(|i| take(SLOT_MISSED + i)).collect();
        let slot_misses: f64 = slot_missed.iter().sum();
        let slot_reasons: Vec<String> =
            (0..SLOT_MISSES).map(|i| format!("{} {:.0}", SLOT_MISS_NAMES[i], slot_missed[i] / frames)).collect();
        let dropped = take(SLOTS_DROPPED) / frames;
        tracing::info!(
            "bindings per frame (VICTORY_EI_NATIVE_REUSE): {:.0} shared whole, {:.0} with root constants set again, \
             {shared_us:.1} us each; {:.0} made afresh: {}",
            shared / frames,
            constants / frames,
            misses / frames,
            missed.join(", ")
        );
        tracing::info!(
            "table slots per frame (per-slot reuse): {:.0} reused, {:.0} made again ({:.1} % reused): {}; {dropped:.0} let go",
            slot_hits / frames,
            slot_misses / frames,
            100.0 * slot_hits / (slot_hits + slot_misses).max(1.0),
            slot_reasons.join(", ")
        );
    }
    #[cfg(not(feature = "diagnostics"))]
    let _ = frames;
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The fence opens as the batched clamp opens a batch (`VICTORY_INDIRECT_BATCH=2`).
    #[test]
    fn the_fence_follows_the_batches() {
        let mut f = Fence::default();
        assert!(f.needed(), "the first execution");
        assert!(!f.needed(), "nothing written since");
        f.buffers_written(true);
        assert!(!f.needed(), "a dispatch the title has not waited for");
        f.buffers_written(true);
        f.synced();
        assert!(f.needed(), "the title waited after a dispatch");
        f.synced();
        assert!(!f.needed(), "a wait with nothing written");
        f.buffers_written(false);
        assert!(f.needed(), "with batches that end at the dispatch");
        f.end();
        assert!(f.needed(), "a copy or a storing draw");
    }

    /// Dispatches the title runs side by side share the fence their first
    /// argument fetch opened: a wait before each would run them one at a
    /// time. A host copy between them ends it.
    #[test]
    fn side_by_side_dispatches_share_a_fence() {
        let mut f = Fence::default();
        assert!(f.needed(), "the first fetch");
        for _ in 0..3 {
            f.buffers_written(true);
            assert!(!f.needed(), "no wait of the title's since");
        }
        f.buffers_written(true);
        f.end();
        assert!(f.needed(), "a host copy");
        f.buffers_written(true);
        f.synced();
        assert!(f.needed(), "the title waited for its producer");
    }
}
