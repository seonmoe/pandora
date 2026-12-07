//! The handoff to the submit owner (phase 4): what a closed list carries, the fixup of its
//! expected incoming states against the committed ones, and retirement by fence.

use super::{ALL, BindingSnapshot, CommandSignature, Pipeline, Readback, RecStats, ResourceId, State, TrackedResource};
use std::collections::{HashMap, VecDeque};
use std::num::NonZeroU64;
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::*;

/// The state of one subresource (or the whole resource, `subresource == ALL`) at the start and
/// end of a list.
#[derive(Clone)]
pub struct ListState {
    pub resource: Arc<TrackedResource>,
    pub subresource: u32,
    /// The state the list expects when it starts.
    pub first: State,
    /// The state it leaves.
    pub last: State,
    /// The list's last UAV write to the resource is not followed by a barrier.
    pub last_uav_write: bool,
    /// The list itself synchronizes UAV accesses before its first one (a UAV barrier at its
    /// first UAV use): no handoff barrier is needed in front of it.
    pub first_synced: bool,
}

impl ListState {
    /// A resource the list keeps alive without tracking a state (fixed-state heaps).
    pub(crate) fn kept(resource: Arc<TrackedResource>) -> Self {
        let state = resource.fixed.unwrap_or(D3D12_RESOURCE_STATE_COMMON);
        Self { resource, subresource: u32::MAX - 1, first: state, last: state, last_uav_write: false, first_synced: false }
    }

    /// Whether this entry carries a state (or only a reference).
    pub fn tracked(&self) -> bool {
        self.subresource != u32::MAX - 1
    }
}

/// Everything a list refers to besides its tracked resources, kept until it retires.
#[derive(Default)]
pub struct Retained {
    pub pipelines: Vec<Arc<Pipeline>>,
    pub signatures: Vec<Arc<CommandSignature>>,
    pub snapshots: Vec<Arc<dyn BindingSnapshot>>,
    pub heaps: Vec<ID3D12DescriptorHeap>,
    pub query_heaps: Vec<ID3D12QueryHeap>,
    /// Anything else retained by [`super::Recorder::retain`].
    pub extra: Vec<Arc<dyn std::any::Any + Send + Sync>>,
}

impl Retained {
    pub fn len(&self) -> usize {
        self.pipelines.len()
            + self.signatures.len()
            + self.snapshots.len()
            + self.heaps.len()
            + self.query_heaps.len()
            + self.extra.len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Identity of a checkout from the engine's list control. The control and
/// its serial locate state-table stores. The list and pool record identify
/// the same recording after the engine detaches it for scheduling.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EngineListEpoch {
    pub control: NonZeroU64,
    pub list: NonZeroU64,
    pub record: NonZeroU64,
    pub serial: u32,
}

/// A closed native list handed to the submit owner.
pub struct ClosedList<L> {
    /// Engine context (recorder) id.
    pub context: u32,
    /// Thread that began the list, and whether every recorded call came from it.
    pub thread: u32,
    pub same_thread: bool,
    /// Per-recorder list number (1 for the first list).
    pub epoch: u64,
    pub engine_epoch: Option<EngineListEpoch>,
    pub list: L,
    /// Expected first and final states of every resource used, which also keeps them alive.
    pub states: Vec<ListState>,
    pub retained: Retained,
    /// GPU -> CPU readbacks the list fills (query resolves): ready once its fence completes.
    pub readbacks: Vec<Arc<Readback>>,
    pub stats: RecStats,
}

impl<L> ClosedList<L> {
    /// The submit owner: the submission carrying this list signals `fence` when it finishes.
    pub fn published(&self, fence: u64) {
        self.readbacks.iter().for_each(|r| r.publish(fence));
    }
}

/// The phase-4 submit owner: one thread owning the queues takes closed lists in the engine's
/// order, records fixup barriers ([`CommittedStates::fixups`]) in front of each list, executes,
/// signals and keeps each list in a [`RetireQueue`] until its fence value completes.
pub trait SubmitOwner<L>: Send + Sync {
    fn enqueue(&self, list: ClosedList<L>);
}

#[derive(Clone)]
struct Committed {
    decays: bool,
    subresources: u32,
    /// One state for the whole resource, or one per subresource.
    whole: Option<State>,
    subs: Vec<State>,
    uav_write: bool,
}

impl Committed {
    fn new(res: &TrackedResource, state: State) -> Self {
        Self { decays: res.decays, subresources: res.subresources(), whole: Some(state), subs: Vec::new(), uav_write: false }
    }

    fn get(&self, sub: u32) -> State {
        match self.whole {
            Some(s) => s,
            None => self.subs[sub as usize],
        }
    }

    fn set(&mut self, sub: u32, state: State) {
        if sub == ALL {
            self.whole = Some(state);
            self.subs.clear();
            return;
        }
        if let Some(w) = self.whole.take() {
            self.subs = vec![w; self.subresources as usize];
        }
        self.subs[sub as usize] = state;
        if self.subs.iter().all(|s| *s == self.subs[0]) {
            self.whole = Some(self.subs[0]);
            self.subs.clear();
        }
    }
}

/// The state every resource is in after the lists submitted so far (submit-thread owned).
#[derive(Default)]
pub struct CommittedStates {
    map: HashMap<ResourceId, Committed>,
}

impl CommittedStates {
    /// Declares the state of a resource the owner created (default COMMON when never declared).
    pub fn declare(&mut self, res: &TrackedResource, state: State) {
        self.map.insert(res.id, Committed::new(res, state));
    }

    /// Forgets a retired resource generation.
    pub fn forget(&mut self, id: ResourceId) {
        self.map.remove(&id);
    }

    pub fn state(&self, res: &TrackedResource, sub: u32) -> Option<State> {
        self.map.get(&res.id).map(|c| c.get(if sub == ALL { 0 } else { sub }))
    }

    /// Appends to `out` the barriers that bring every resource of `states` from its committed
    /// state to the state the list expects, then commits the list's final states. Lists must
    /// pass through here in submission order.
    pub fn fixups(&mut self, states: &[ListState], out: &mut Vec<D3D12_RESOURCE_BARRIER>) {
        let uav = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        for st in states.iter().filter(|s| s.tracked() && s.resource.fixed.is_none()) {
            let res = &st.resource;
            let c = self.map.entry(res.id).or_insert_with(|| Committed::new(res, D3D12_RESOURCE_STATE_COMMON));
            let uav_write = c.uav_write;
            let mut fix = |from: State, sub: u32| {
                if from != st.first && !(res.decays && from == D3D12_RESOURCE_STATE_COMMON) {
                    out.push(super::transition_barrier(&res.resource, sub, from, st.first, D3D12_RESOURCE_BARRIER_FLAG_NONE));
                } else if from == uav && st.first == uav && uav_write && !st.first_synced {
                    out.push(super::uav_barrier(Some(&res.resource)));
                }
            };
            match (st.subresource == ALL, c.whole) {
                (_, Some(from)) => fix(from, st.subresource),
                (true, None) => (0..res.subresources()).for_each(|s| fix(c.subs[s as usize], s)),
                (false, None) => fix(c.subs[st.subresource as usize], st.subresource),
            }
            c.set(st.subresource, st.last);
            c.uav_write = st.last_uav_write;
        }
    }

    /// After an `ExecuteCommandLists` call: decaying resources (buffers, simultaneous-access
    /// textures) are back in COMMON.
    pub fn executed(&mut self) {
        for c in self.map.values_mut().filter(|c| c.decays) {
            c.whole = Some(D3D12_RESOURCE_STATE_COMMON);
            c.subs.clear();
            c.uav_write = false;
        }
    }
}

/// Items waiting for a fence value (closed lists after execution, staging, retired resources).
pub struct RetireQueue<T> {
    entries: VecDeque<(u64, T)>,
}

impl<T> Default for RetireQueue<T> {
    fn default() -> Self {
        Self { entries: VecDeque::new() }
    }
}

impl<T> RetireQueue<T> {
    /// Keeps `item` until the fence reaches `value` (values must not decrease).
    pub fn push(&mut self, value: u64, item: T) {
        debug_assert!(self.entries.back().is_none_or(|(v, _)| *v <= value), "fence values go up");
        self.entries.push_back((value, item));
    }

    /// Drops every item whose value `completed` reached; returns how many.
    pub fn retire(&mut self, completed: u64) -> usize {
        let mut n = 0;
        while self.entries.front().is_some_and(|(v, _)| *v <= completed) {
            self.entries.pop_front();
            n += 1;
        }
        n
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}
