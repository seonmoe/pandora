//! Port phase 4 core: the one submit thread that owns the host queues, fences, labels and
//! presentation. Standalone: nothing in the title path calls it yet (built on the phase-3
//! interfaces of [`crate::pandora_native_rec`]: [`ClosedList`](crate::pandora_native_rec::ClosedList),
//! [`SubmitRing`](crate::pandora_native_rec::SubmitRing), [`CommittedStates`](crate::pandora_native_rec::CommittedStates),
//! [`RetireQueue`](crate::pandora_native_rec::RetireQueue), [`ListPool`](crate::pandora_native_rec::ListPool)).
//!
//! The shape follows both ends we know. The console title has ONE submit thread that does every
//! ExecuteCommandListsX / Signal / PresentX for its DIRECT queue and four compute queues, fed by
//! per-queue rings in the order the recorders appended; its limiter keeps one finished frame
//! queued (frame N waits for present N-1) and the flip waits for present N-2 / N-3. the reference PC
//! backend also has one submit thread, and sends about three queue submissions per frame (two
//! transfer submissions that signal, one graphics submission that waits for them), with the CPU
//! waiting for older frames' fences only.
//!
//! - **Input** ([`SubmitOp`] through a [`SubmitPort`], or the [`TitleSubmit`] facade): the
//!   title's Execute / Signal / Wait / label write / label wait / Present calls, per title queue
//!   ([`TitleQueue`]), in the title's order, plus our own uploads on [`TitleQueue::UPLOAD`].
//!   Lists arrive closed (translated at Close on the title's recording threads).
//! - **Queue jobs** ([`Owner`]): consecutive Executes of one host queue ([`QueueMap`] maps the
//!   title's 1 + 4 queues onto host queues) coalesce into one open job that becomes ONE
//!   `ExecuteCommandLists`. A job is cut at an exact title fence signal, a GPU-waited label, a
//!   queue wait that applies to later work, a present, and when the drained input runs out (the
//!   earliest ready submission is never held back for more work). Each job ends with a signal of
//!   its host queue's fence; the value is the job's completion point.
//! - **Fixups**: lists of several recording contexts in one `ExecuteCommandLists` get small glue
//!   lists of barriers in front of them ([`CommittedStates::fixups`](crate::pandora_native_rec::CommittedStates::fixups),
//!   in submission order). A transition a compute or copy queue cannot do (from or to a
//!   graphics-only state) is handed to the DIRECT queue in front of the job, with a fence wait.
//! - **Cross-queue waits** are host fence values ([`FenceVector`]). Upload dependencies wait for
//!   the latest submitted copy value, so one wait per frame covers every later consumer
//!   (engine: the graphics submission waits for the transfer submissions once). Waits already
//!   satisfied by queue order, by an earlier wait or by completion are dropped. A wait whose
//!   producer is not submitted yet parks only its title queue until the producer arrives (no
//!   wait is ever issued ahead of its producer on a merged queue).
//! - **Labels** ([`Label`]): title-visible 64-bit values written at queue points. CPU-only labels
//!   are written inside the job by `WriteBufferImmediate` (no cut) into a mapped page; GPU-waited
//!   labels cut the job so the consumer's wait is the exact point. Both are published to CPU
//!   waiters when the job's fence completes.
//! - **Completion** ([`Owner::poll`], never blocking): retires lists, glue lists and released
//!   resources by fence ([`RetireQueue`](crate::pandora_native_rec::RetireQueue), per-resource last-use
//!   [`FenceVector`]), publishes labels, readbacks and present tickets.
//! - **Present** ([`Pacing`], [`Presenter`]): the present list (copy into the back buffer, to
//!   PRESENT) is recorded on the submit thread; the flip waits for present N - flip_depth; the
//!   limiter lets frame N start only once present N - latency completed. Resize drains, retires
//!   every back-buffer reference and recreates. [`Owner::drain`] is the teardown.

mod ops;
mod owner;
mod present;

#[cfg(test)]
mod tests;

pub use ops::{FenceUse, GpuPoint, Label, LabelPage, LabelPred, SubmitOp, SubmitPort, TitleFence, TitleSubmit};
pub use owner::{Completion, DrainReport, JobRecord, Owner, OwnerConfig, SubmitStats, SubmitThread};
pub use present::{DxgiPresenter, OffscreenPresenter, Pacing, Presenter};

use crate::pandora_native_rec::State;
use windows::Win32::Graphics::Direct3D12::*;

/// Host compute queues at most (the reference PC backend sees 8 queues in its compute family).
pub const MAX_COMPUTE: usize = 8;
/// Host queues at most: DIRECT, COPY and the compute queues.
pub const MAX_HOST_QUEUES: usize = 2 + MAX_COMPUTE;

/// A host D3D12 queue.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum HostQueue {
    Direct,
    Copy,
    Compute(u8),
}

impl HostQueue {
    pub fn index(self) -> usize {
        match self {
            HostQueue::Direct => 0,
            HostQueue::Copy => 1,
            HostQueue::Compute(k) => 2 + k as usize,
        }
    }

    pub fn from_index(i: usize) -> Self {
        match i {
            0 => HostQueue::Direct,
            1 => HostQueue::Copy,
            k => HostQueue::Compute((k - 2) as u8),
        }
    }

    pub fn kind(self) -> D3D12_COMMAND_LIST_TYPE {
        match self {
            HostQueue::Direct => D3D12_COMMAND_LIST_TYPE_DIRECT,
            HostQueue::Copy => D3D12_COMMAND_LIST_TYPE_COPY,
            HostQueue::Compute(_) => D3D12_COMMAND_LIST_TYPE_COMPUTE,
        }
    }
}

/// One value per host queue fence (a point in each queue's timeline).
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct FenceVector(pub [u64; MAX_HOST_QUEUES]);

impl FenceVector {
    pub fn get(&self, q: HostQueue) -> u64 {
        self.0[q.index()]
    }

    /// Raises the value of `q` to at least `value`.
    pub fn raise(&mut self, q: HostQueue, value: u64) {
        let v = &mut self.0[q.index()];
        *v = (*v).max(value);
    }

    /// Whether every value of `self` is reached by `completed`.
    pub fn reached_by(&self, completed: &FenceVector) -> bool {
        self.0.iter().zip(completed.0.iter()).all(|(need, done)| need <= done)
    }

    pub fn merge(&mut self, other: &FenceVector) {
        for (a, b) in self.0.iter_mut().zip(other.0.iter()) {
            *a = (*a).max(*b);
        }
    }

    pub fn is_zero(&self) -> bool {
        self.0.iter().all(|v| *v == 0)
    }
}

/// A title queue: 0 is the title's DIRECT queue, 1..=4 its four compute queue classes, and
/// [`TitleQueue::UPLOAD`] our own upload (copy) work.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct TitleQueue(pub u8);

impl TitleQueue {
    pub const DIRECT: Self = Self(0);
    pub const UPLOAD: Self = Self(5);
    pub const COUNT: usize = 6;

    /// Title compute queue class `i` (1..=4).
    pub fn compute(i: u8) -> Self {
        assert!((1..=4).contains(&i), "the title has compute queues 1..=4");
        Self(i)
    }
}

/// Which host queue each title queue goes to.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct QueueMap {
    host: [HostQueue; TitleQueue::COUNT],
}

impl QueueMap {
    /// Bring-up: the title's five queues merged on the host DIRECT queue in the order the title
    /// issued them (cross-queue waits become order or parking), uploads on COPY.
    pub fn serial() -> Self {
        let mut host = [HostQueue::Direct; TitleQueue::COUNT];
        host[TitleQueue::UPLOAD.0 as usize] = HostQueue::Copy;
        Self { host }
    }

    /// Title compute queue i on host compute queue (i - 1) % `compute` (0: [`Self::serial`]).
    pub fn native(compute: u8) -> Self {
        let mut map = Self::serial();
        if compute > 0 {
            let compute = compute.min(MAX_COMPUTE as u8);
            for i in 1..=4u8 {
                map.host[i as usize] = HostQueue::Compute((i - 1) % compute);
            }
        }
        map
    }

    /// Puts title queue `title` on `host`.
    pub fn with(mut self, title: TitleQueue, host: HostQueue) -> Self {
        self.host[title.0 as usize] = host;
        self
    }

    pub fn host(&self, q: TitleQueue) -> HostQueue {
        self.host[q.0 as usize]
    }

    /// Host compute queues the map uses.
    pub fn compute_queues(&self) -> u8 {
        self.host
            .iter()
            .filter_map(|h| match h {
                HostQueue::Compute(k) => Some(k + 1),
                _ => None,
            })
            .max()
            .unwrap_or(0)
    }
}

/// Whether a list of queue `q`'s type may use `state` in a barrier.
pub fn legal_on(q: HostQueue, state: State) -> bool {
    let copy = D3D12_RESOURCE_STATE_COPY_DEST.0 | D3D12_RESOURCE_STATE_COPY_SOURCE.0;
    let compute = copy
        | D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
        | D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0
        | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
        | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0
        | D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE.0;
    match q {
        HostQueue::Direct => true,
        HostQueue::Copy => state.0 & !copy == 0,
        HostQueue::Compute(_) => state.0 & !compute == 0,
    }
}
