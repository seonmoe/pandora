//! Resource state tracking for one list and the per-context barrier batch.
//!
//! States are local to the list being recorded: the first use of a subresource records the state
//! the list expects it in (exported at close, fixed up by the submit owner); later uses that need
//! another state append a transition to the batch. The batch is flushed with a single
//! `ResourceBarrier` call at the next flush point. A subresource has at most one live
//! transition in the batch: a later request folds into it.

use super::{ALL, ListState, Sink, State, Subs, TrackedResource, is_read};
use std::collections::HashMap;
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::*;

/// What is known about UAV writes to a resource in this list.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Uav {
    /// Not seen written in this list (a write of an earlier list is the submit owner's).
    Unknown,
    /// Synchronized since the last write seen.
    Clean,
    /// Written by recorded work with no UAV barrier or transition since.
    Dirty,
}

#[derive(Clone, Copy, Default, Debug)]
struct Slot {
    /// The state the list expects at its start (set by the first use).
    first: Option<State>,
    /// The state after everything recorded so far (`None`: untouched in this list).
    current: Option<State>,
    /// Target of a split transition begun and not yet ended.
    split: Option<State>,
    /// 1 + index of this slot's live transition in the batch (0: none).
    pending: u32,
}

struct Item {
    res: Arc<TrackedResource>,
    /// One slot for the whole resource, or one per subresource after a partial use.
    slots: Vec<Slot>,
    whole: bool,
    uav: Uav,
    /// A UAV barrier in this list precedes every UAV access of the resource: an earlier list's
    /// unsynchronized UAV write needs no handoff barrier from the submit owner.
    first_sync: bool,
}

#[derive(Clone, Copy, Debug)]
enum Pending {
    Dead,
    Transition { item: u32, sub: u32, before: State, after: State, flags: D3D12_RESOURCE_BARRIER_FLAGS },
    Uav { item: Option<u32> },
    Aliasing { before: Option<u32>, after: Option<u32> },
}

/// Counters of the tracker (per list).
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct TrackStats {
    /// Requests that needed nothing (same state, or a read state already included).
    pub elided: u32,
    /// Requests folded into a transition already in the batch.
    pub folded: u32,
    /// Transitions cancelled by folding (A->B->A).
    pub cancelled: u32,
    /// Explicit UAV barriers dropped because nothing was written since the last one.
    pub uav_elided: u32,
    /// UAV barriers recorded at the first UAV use of a resource in the list (the handoff from an
    /// earlier list's write, resolved in the list instead of a submit-time glue list).
    pub first_use_uav: u32,
}

/// Barrier entries after which the batch is flushed even before the next flush point.
pub const BATCH_LIMIT: u32 = 128;

#[derive(Default)]
pub(crate) struct Tracker {
    index: HashMap<super::ResourceId, u32>,
    items: Vec<Item>,
    batch: Vec<Pending>,
    live: u32,
    scratch: Vec<D3D12_RESOURCE_BARRIER>,
    /// Resources the last `flush` transitioned or named in an aliasing barrier (their data or
    /// layout changed: descriptor tables referring to them are set again after the barrier).
    pub flushed: Vec<super::ResourceId>,
    /// Bumped by every state change or new item: lets the recorder skip revalidating bindings.
    pub changes: u64,
    pub stats: TrackStats,
}

impl Tracker {
    /// Forgets the list (items and their references go to the closed list first via `take`).
    pub fn reset(&mut self) {
        self.index.clear();
        self.items.clear();
        self.batch.clear();
        self.live = 0;
        self.changes += 1;
        self.stats = TrackStats::default();
    }

    /// The item of `res`, made on first sight (which retains it for the list).
    pub fn item(&mut self, res: &Arc<TrackedResource>) -> u32 {
        if let Some(&i) = self.index.get(&res.id) {
            return i;
        }
        let i = self.items.len() as u32;
        self.items.push(Item { res: res.clone(), slots: vec![Slot::default()], whole: true, uav: Uav::Unknown, first_sync: false });
        self.index.insert(res.id, i);
        self.changes += 1;
        i
    }

    /// Declares the state `res` is in at the start of this list (an import from a transitional
    /// owner, or a resource the caller knows). Only before its first use.
    pub fn import(&mut self, res: &Arc<TrackedResource>, state: State) {
        let i = self.item(res) as usize;
        let item = &mut self.items[i];
        if item.res.fixed.is_none() && item.whole && item.slots[0].current.is_none() {
            item.slots[0].first = Some(state);
            item.slots[0].current = Some(state);
        }
    }

    /// Makes `subs` of `item` be in `state` before the next flushed work.
    pub fn require(&mut self, item: u32, subs: Subs, state: State) {
        self.require_inner::<false>(item, subs, state);
    }

    #[cfg(any(feature = "diagnostics", test))]
    pub fn require_exact(&mut self, item: u32, subs: Subs, state: State) {
        self.require_inner::<true>(item, subs, state);
    }

    fn require_inner<const EXACT: bool>(&mut self, item: u32, subs: Subs, state: State) {
        let i = item as usize;
        if self.items[i].res.fixed.is_some() {
            return;
        }
        let covers = subs.covers(&self.items[i].res);
        if !covers && self.items[i].whole {
            self.split(item);
        }
        if self.items[i].whole {
            self.require_slot::<EXACT>(item, 0, ALL, state);
        } else {
            let mut subs_list = Vec::new();
            let res = self.items[i].res.clone();
            if covers {
                subs_list.extend(0..res.subresources());
            } else {
                subs.each(&res, |s| subs_list.push(s));
            }
            for s in subs_list {
                self.require_slot::<EXACT>(item, s as usize, s, state);
            }
        }
    }

    fn require_slot<const EXACT: bool>(&mut self, item: u32, slot_index: usize, sub: u32, desired: State) {
        let mut slot = self.items[item as usize].slots[slot_index];
        if let Some(target) = slot.split.take() {
            self.end_split(item, sub, &mut slot, target);
        }
        let before_change = slot.current;
        match slot.current {
            None => {
                if EXACT {
                    slot.first.get_or_insert(desired);
                } else {
                    slot.first = Some(desired);
                }
                slot.current = Some(desired);
                // The first UAV access of the resource in this list: an earlier list may have
                // left a write without a barrier; synchronize here rather than in a glue list.
                if desired == D3D12_RESOURCE_STATE_UNORDERED_ACCESS && self.items[item as usize].uav == Uav::Unknown {
                    self.stats.first_use_uav += 1;
                    self.push_uav(Some(item));
                }
            }
            Some(cur) if cur == desired || (!EXACT && is_read(cur) && is_read(desired) && cur.0 & desired.0 == desired.0) => {
                self.stats.elided += 1;
            }
            Some(cur) => {
                let target = if !EXACT && is_read(cur) && is_read(desired) { cur | desired } else { desired };
                self.push_transition(item, sub, &mut slot, cur, target, D3D12_RESOURCE_BARRIER_FLAG_NONE);
                slot.current = Some(target);
            }
        }
        if slot.current != before_change {
            self.changes += 1;
            let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
            // A transition into or out of UAV synchronizes the UAV accesses before it.
            if before_change.is_some() && (before_change == Some(uav) || slot.current == Some(uav)) {
                let it = &mut self.items[item as usize];
                if it.uav == Uav::Dirty {
                    it.uav = Uav::Clean;
                }
            }
        }
        self.items[item as usize].slots[slot_index] = slot;
    }

    /// Appends (or folds) the transition of `slot` from `before` to `after`.
    fn push_transition(
        &mut self,
        item: u32,
        sub: u32,
        slot: &mut Slot,
        before: State,
        after: State,
        flags: D3D12_RESOURCE_BARRIER_FLAGS,
    ) {
        if slot.pending != 0
            && let Pending::Transition { before: b, after: a, flags: f, .. } = &mut self.batch[slot.pending as usize - 1]
            && *f == D3D12_RESOURCE_BARRIER_FLAG_NONE
            && flags == D3D12_RESOURCE_BARRIER_FLAG_NONE
        {
            self.stats.folded += 1;
            if *b == after {
                self.batch[slot.pending as usize - 1] = Pending::Dead;
                self.live -= 1;
                self.stats.cancelled += 1;
                slot.pending = 0;
            } else {
                *a = after;
            }
            return;
        }
        self.batch.push(Pending::Transition { item, sub, before, after, flags });
        self.live += 1;
        slot.pending = if flags == D3D12_RESOURCE_BARRIER_FLAG_END_ONLY { 0 } else { self.batch.len() as u32 };
    }

    fn end_split(&mut self, item: u32, sub: u32, slot: &mut Slot, target: State) {
        let cur = slot.current.expect("a split transition starts from a known state");
        if slot.pending != 0
            && let Pending::Transition { flags, .. } = &mut self.batch[slot.pending as usize - 1]
            && *flags == D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY
        {
            // Begun and not flushed yet: make it one plain transition.
            *flags = D3D12_RESOURCE_BARRIER_FLAG_NONE;
        } else {
            self.push_transition(item, sub, slot, cur, target, D3D12_RESOURCE_BARRIER_FLAG_END_ONLY);
        }
        slot.current = Some(target);
        self.changes += 1;
    }

    /// Starts a split transition of `subs` to `state`; the next use (or close) ends it.
    pub fn begin_split(&mut self, item: u32, subs: Subs, state: State) {
        let i = item as usize;
        if self.items[i].res.fixed.is_some() {
            return;
        }
        if !subs.covers(&self.items[i].res) && self.items[i].whole {
            self.split(item);
        }
        let mut targets = Vec::new();
        if self.items[i].whole {
            targets.push((0usize, ALL));
        } else {
            let res = self.items[i].res.clone();
            subs.each(&res, |s| targets.push((s as usize, s)));
        }
        for (slot_index, sub) in targets {
            let mut slot = self.items[i].slots[slot_index];
            match (slot.current, slot.split) {
                // Untouched: the list simply expects `state` at its start.
                (None, _) => {
                    slot.first = Some(state);
                    slot.current = Some(state);
                    self.changes += 1;
                }
                (Some(cur), None) if cur != state && slot.pending == 0 => {
                    self.push_transition(item, sub, &mut slot, cur, state, D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY);
                    slot.split = Some(state);
                }
                // Anything else becomes a plain transition at once.
                _ => {
                    self.items[i].slots[slot_index] = slot;
                    self.require_slot::<false>(item, slot_index, sub, state);
                    continue;
                }
            }
            self.items[i].slots[slot_index] = slot;
        }
    }

    /// Ends every open split transition (before close).
    pub fn end_splits(&mut self) {
        for item in 0..self.items.len() {
            for slot_index in 0..self.items[item].slots.len() {
                let mut slot = self.items[item].slots[slot_index];
                if let Some(target) = slot.split.take() {
                    let sub = if self.items[item].whole { ALL } else { slot_index as u32 };
                    self.end_split(item as u32, sub, &mut slot, target);
                    self.items[item].slots[slot_index] = slot;
                }
            }
        }
    }

    /// Expands a whole-resource item to one slot per subresource (and its live batch entry).
    fn split(&mut self, item: u32) {
        let i = item as usize;
        let n = self.items[i].res.subresources() as usize;
        // A split transition begun on the whole resource ends on the whole resource.
        let mut whole = self.items[i].slots[0];
        if let Some(target) = whole.split.take() {
            self.end_split(item, ALL, &mut whole, target);
            self.items[i].slots[0] = whole;
        }
        self.items[i].whole = false;
        self.items[i].slots = vec![Slot { pending: 0, ..whole }; n];
        if whole.pending != 0 {
            let at = whole.pending as usize - 1;
            if let Pending::Transition { before, after, flags, .. } = self.batch[at] {
                self.batch[at] = Pending::Dead;
                self.live -= 1;
                for s in 0..n {
                    self.batch.push(Pending::Transition { item, sub: s as u32, before, after, flags });
                    self.live += 1;
                    self.items[i].slots[s].pending = self.batch.len() as u32;
                }
            }
        }
    }

    /// Records that work just written `item` through a UAV.
    pub fn uav_written(&mut self, item: u32) {
        self.items[item as usize].uav = Uav::Dirty;
    }

    /// A UAV barrier on `item`, dropped when provably unneeded; `None`: on all UAV accesses.
    pub fn uav_barrier(&mut self, item: Option<u32>) {
        if let Some(i) = item
            && self.items[i as usize].uav == Uav::Clean
        {
            self.stats.uav_elided += 1;
            return;
        }
        self.push_uav(item);
    }

    /// Appends a UAV barrier; a resource not written yet in this list is synchronized from its
    /// start on (see `Item::first_sync`).
    fn push_uav(&mut self, item: Option<u32>) {
        let mark = |it: &mut Item| {
            if it.uav == Uav::Unknown {
                it.first_sync = true;
            }
            it.uav = Uav::Clean;
        };
        match item {
            Some(i) => mark(&mut self.items[i as usize]),
            None => self.items.iter_mut().for_each(mark),
        }
        self.batch.push(Pending::Uav { item });
        self.live += 1;
    }

    /// An aliasing barrier between two placed resources.
    pub fn aliasing(&mut self, before: Option<u32>, after: Option<u32>) {
        self.batch.push(Pending::Aliasing { before, after });
        self.live += 1;
    }

    /// Whether the batch reached [`BATCH_LIMIT`].
    pub fn full(&self) -> bool {
        self.live >= BATCH_LIMIT
    }

    /// Records the batch as one `ResourceBarrier` call. Returns the number of elements.
    pub fn flush<S: Sink>(&mut self, sink: &mut S) -> u32 {
        self.flushed.clear();
        if self.live == 0 {
            self.batch.clear();
            return 0;
        }
        self.scratch.clear();
        for p in &self.batch {
            match *p {
                Pending::Dead => {}
                Pending::Transition { item, sub, before, after, flags } => {
                    let it = &mut self.items[item as usize];
                    let slot = if it.whole { &mut it.slots[0] } else { &mut it.slots[sub as usize] };
                    slot.pending = 0;
                    self.scratch.push(super::transition_barrier(&it.res.resource, sub, before, after, flags));
                    self.flushed.push(it.res.id);
                }
                Pending::Uav { item } => {
                    let res = item.map(|i| &self.items[i as usize].res.resource);
                    self.scratch.push(super::uav_barrier(res));
                }
                Pending::Aliasing { before, after } => {
                    let b = before.map(|i| &self.items[i as usize].res.resource);
                    let a = after.map(|i| &self.items[i as usize].res.resource);
                    self.scratch.push(super::aliasing_barrier(b, a));
                    self.flushed.extend([before, after].into_iter().flatten().map(|i| self.items[i as usize].res.id));
                }
            }
        }
        sink.barriers(&self.scratch);
        let n = self.scratch.len() as u32;
        // The elements borrow interface pointers; drop them without releasing.
        self.scratch.clear();
        self.batch.clear();
        self.live = 0;
        n
    }

    /// The states the list expects at its start and leaves at its end, and the resources it keeps.
    pub fn export(&self) -> Vec<ListState> {
        let mut out = Vec::with_capacity(self.items.len());
        for it in &self.items {
            for (s, slot) in it.slots.iter().enumerate() {
                let (Some(first), Some(last)) = (slot.first, slot.current) else {
                    if it.res.fixed.is_some() && s == 0 {
                        // Kept alive, no state.
                        out.push(ListState::kept(it.res.clone()));
                    }
                    continue;
                };
                out.push(ListState {
                    resource: it.res.clone(),
                    subresource: if it.whole { ALL } else { s as u32 },
                    first,
                    last,
                    last_uav_write: it.uav == Uav::Dirty,
                    first_synced: it.first_sync,
                });
            }
            if it.slots.iter().all(|s| s.first.is_none()) && it.res.fixed.is_none() {
                // Retained (e.g. only named by an aliasing barrier) without a state.
                out.push(ListState::kept(it.res.clone()));
            }
        }
        out
    }

    /// Current state of subresource `sub` of `res` in this list (tests and diagnostics).
    pub fn state_of(&self, res: &TrackedResource, sub: u32) -> Option<State> {
        let it = &self.items[*self.index.get(&res.id)? as usize];
        if it.whole { it.slots[0].current } else { it.slots.get(sub as usize)?.current }
    }

    /// Reconciles the null recorder with an externally observed old state at a barrier.
    /// The caller has flushed the shadow batch. A previous list-start declaration is retained.
    #[cfg(any(feature = "diagnostics", test))]
    pub fn adopt_shadow_state(&mut self, res: &Arc<TrackedResource>, subs: Subs, state: Option<State>) {
        let i = self.item(res);
        if self.items[i as usize].whole && !subs.covers(res) {
            self.split(i);
        }
        let item = &mut self.items[i as usize];
        let adopt = |slot: &mut Slot| {
            debug_assert!(slot.pending == 0 && slot.split.is_none());
            if let Some(state) = state {
                slot.first.get_or_insert(state);
            }
            slot.current = state;
        };
        if item.whole {
            adopt(&mut item.slots[0]);
        } else {
            subs.each(res, |s| adopt(&mut item.slots[s as usize]));
        }
        self.changes += 1;
    }
}
