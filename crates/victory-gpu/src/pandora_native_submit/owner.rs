//! The submit owner: one thread drains the [`SubmitPort`], builds queue jobs, places fixups,
//! executes, signals, waits across queues, presents, and retires by fence (see the module
//! documentation for the rules).

use super::ops::Event;
use super::*;
use crate::pandora_native_rec::{
    ClosedList, CommittedStates, ListPool, ListSink, NativeList, Readback, Recorder, ResourceId, RetireQueue, Sink, Subs, TrackedResource,
    transition_barrier,
};
use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;
use windows::Win32::Foundation::HANDLE;
use windows::Win32::System::Threading::{GetCurrentThreadId, WaitForMultipleObjects, WaitForSingleObject};
use windows::core::Interface;

macro_rules! counters {
    ($($(#[doc = $d:literal])* $f:ident),* $(,)?) => {
        /// Counters of the submit owner (all since creation; [`SubmitStats::since`] for a window).
        #[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
        pub struct SubmitStats { $($(#[doc = $d])* pub $f: u64,)* }

        impl SubmitStats {
            /// The counts between `earlier` and `self`.
            pub fn since(&self, earlier: &Self) -> Self {
                Self { $($f: self.$f - earlier.$f,)* }
            }
        }
    };
}

counters! {
    /// Operations taken from the port.
    title_ops,
    /// The title's Execute operations (uploads included) and the lists they carried.
    title_executes,
    title_lists,
    title_signals,
    /// Title fence waits and label waits.
    title_waits,
    title_labels,
    presents,
    /// `ExecuteCommandLists` calls on the host queues (handoffs included).
    host_executes,
    /// `Signal` calls on the host queues (own fences and title fences).
    queue_signals,
    /// `Wait` calls on the host queues.
    queue_waits,
    /// Waits dropped: satisfied by order on the same host queue, covered by an earlier wait of
    /// the queue, or already complete.
    waits_by_order,
    waits_covered,
    waits_completed,
    /// Submit-thread lists holding fixup barriers and label writes, and their barriers.
    glue_lists,
    fixup_barriers,
    /// Transitions a compute/copy queue cannot do, sent on DIRECT in front of the job.
    handoffs,
    labels_immediate,
    labels_cut,
    /// Labels written while their queue had no open job: their point is the queue's last
    /// submitted value (no job, no signal).
    labels_at_point,
    /// Jobs cut by an exact signal, a queue wait, a present that had to wait for its flip.
    cut_signal,
    cut_wait,
    cut_present,
    /// Operations parked behind a wait whose producer was not submitted yet.
    parked,
    /// CPU waits of the submit thread: flip pacing, resize, teardown, explicit idle.
    flip_waits,
    resize_waits,
    drain_waits,
    idle_waits,
    resizes,
    released,
    retired_jobs,
    pumps,
    /// Pumps from a thread other than the first one (must stay 0: one submit thread).
    foreign_thread_pumps,
}

/// One submitted queue job, for tests and diagnostics ([`OwnerConfig::record_jobs`]).
#[derive(Clone, Debug)]
pub struct JobRecord {
    pub queue: HostQueue,
    /// The host queue fence value the job signals.
    pub value: u64,
    /// (context, epoch) of each title list in order.
    pub lists: Vec<(u32, u64)>,
    pub glue: u32,
    /// Host fence waits issued in front of the job.
    pub waits: Vec<(HostQueue, u64)>,
    pub title_ops: u32,
    pub title_signals: u32,
    pub labels: u32,
    /// Whether it made an `ExecuteCommandLists` call (a job of only signals does not).
    pub executed: bool,
    pub present: bool,
}

/// What a completion poll found.
#[derive(Default)]
pub struct Completion {
    /// Completed value of each host queue fence.
    pub values: FenceVector,
    /// Jobs retired (their lists, glue lists and references released).
    pub retired_jobs: usize,
    /// Frames whose present completed.
    pub presents: Vec<u64>,
    /// Readbacks whose list completed (read them with the completed value of their queue).
    pub readbacks: Vec<(HostQueue, Arc<Readback>)>,
    /// Label writes published to CPU readers.
    pub labels: usize,
    /// Released resources dropped.
    pub released: usize,
}

/// What the teardown found.
#[derive(Debug, Default)]
pub struct DrainReport {
    /// Operations still in the port, processed by the drain.
    pub ops: usize,
    /// Parked operations whose producer never came (dropped without executing).
    pub orphaned: Vec<String>,
    /// Queues that did not finish in time.
    pub hung: Vec<HostQueue>,
    pub in_flight: usize,
    pub releases_pending: usize,
    pub presents_pending: usize,
}

/// Configuration of the owner.
#[derive(Clone, Copy, Debug)]
pub struct OwnerConfig {
    pub map: QueueMap,
    /// The flip of frame N waits for present N - flip_depth (back buffers - 1; console: 2-3).
    pub flip_depth: u64,
    /// The limiter: frame N starts once present N - latency completed (console: 1).
    pub latency: u64,
    /// CPU-only labels written with `WriteBufferImmediate` inside the job (no cut).
    pub immediate_labels: bool,
    /// Upload dependencies wait for the latest submitted copy value (one wait per frame).
    pub wait_latest_upload: bool,
    pub ring: usize,
    pub labels: u32,
    pub record_jobs: bool,
    /// CPU waits of the submit thread give up after this long (device hang).
    pub cpu_wait_timeout: Duration,
}

impl Default for OwnerConfig {
    fn default() -> Self {
        Self {
            map: QueueMap::native(4),
            flip_depth: 2,
            latency: 1,
            immediate_labels: true,
            wait_latest_upload: true,
            ring: 1024,
            labels: 4096,
            record_jobs: false,
            cpu_wait_timeout: Duration::from_secs(10),
        }
    }
}

/// What a job keeps alive until its fence passes.
struct InFlight {
    _lists: Vec<ClosedList<NativeList>>,
    _glue: Vec<NativeList>,
    _keep: Vec<Arc<TrackedResource>>,
}

enum Entry {
    List(Box<ClosedList<NativeList>>),
    /// An immediate label write at this point of the job.
    Label(Arc<Label>, u64),
}

/// A host queue's job being built (not submitted yet).
#[derive(Default)]
struct OpenJob {
    entries: Vec<Entry>,
    waits: FenceVector,
    title_signals: Vec<(Arc<TitleFence>, u64)>,
    points: Vec<Arc<GpuPoint>>,
    labels: Vec<(Arc<Label>, u64)>,
    title_ops: u32,
}

struct Host {
    id: HostQueue,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    /// Woken by the idle loop's registrations / by CPU waits' registrations.
    event: Event,
    wait_event: Event,
    /// Last value signalled / last value seen completed / value the idle event is armed for.
    value: u64,
    completed: u64,
    armed: u64,
    glue: Arc<ListPool>,
    in_flight: RetireQueue<InFlight>,
    open: Option<OpenJob>,
    /// Values of other queues this queue already waited for.
    waited: FenceVector,
    labels: VecDeque<(u64, Arc<Label>, u64)>,
    readbacks: VecDeque<(u64, Arc<Readback>)>,
    immediate: bool,
}

/// Where a title fence's queue signals are: submitted values and values attached to open jobs.
#[derive(Default)]
struct FenceTrack {
    submitted: [u64; MAX_HOST_QUEUES],
    open: [u64; MAX_HOST_QUEUES],
}

/// The submit owner (see the module documentation). Owned by one thread at a time.
pub struct Owner {
    device: ID3D12Device,
    config: OwnerConfig,
    hosts: Vec<Host>,
    port: Arc<SubmitPort>,
    committed: CommittedStates,
    last_use: HashMap<ResourceId, FenceVector>,
    pending_releases: Vec<Arc<TrackedResource>>,
    releases: Vec<(FenceVector, Arc<TrackedResource>)>,
    fences: HashMap<u32, FenceTrack>,
    label_writes: HashMap<u32, VecDeque<(u64, Arc<GpuPoint>)>>,
    page: Arc<LabelPage>,
    parked: [VecDeque<SubmitOp>; TitleQueue::COUNT],
    parked_count: usize,
    presenter: Option<Box<dyn Presenter>>,
    present_pool: Arc<ListPool>,
    present_rec: Recorder<ListSink>,
    /// Presents not completed yet: (frame, DIRECT value after the present).
    tickets: VecDeque<(u64, u64)>,
    pacing: Arc<Pacing>,
    stats: SubmitStats,
    jobs: Vec<JobRecord>,
    thread: u32,
}

fn barrier_legal(q: HostQueue, b: &D3D12_RESOURCE_BARRIER) -> bool {
    if b.Type == D3D12_RESOURCE_BARRIER_TYPE_TRANSITION {
        // SAFETY: a transition barrier's union member.
        let t = unsafe { &b.Anonymous.Transition };
        legal_on(q, t.StateBefore) && legal_on(q, t.StateAfter)
    } else {
        q != HostQueue::Copy
    }
}

const COMMON: State = D3D12_RESOURCE_STATE_COMMON;

impl Owner {
    pub fn new(device: &ID3D12Device, config: OwnerConfig) -> windows::core::Result<Self> {
        let compute = config.map.compute_queues() as usize;
        let mut options3 = D3D12_FEATURE_DATA_D3D12_OPTIONS3::default();
        // SAFETY: the structure matches the feature queried.
        let have_options3 = unsafe {
            device
                .CheckFeatureSupport(
                    D3D12_FEATURE_D3D12_OPTIONS3,
                    (&raw mut options3).cast(),
                    std::mem::size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS3>() as u32,
                )
                .is_ok()
        };
        let mut hosts = Vec::new();
        for i in 0..2 + compute {
            let id = HostQueue::from_index(i);
            // SAFETY: plain object creation.
            let (queue, fence) = unsafe {
                let queue: ID3D12CommandQueue =
                    device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: id.kind(), ..Default::default() })?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?;
                (queue, fence)
            };
            let bit = 1 << id.kind().0;
            hosts.push(Host {
                id,
                queue,
                fence,
                event: Event::new()?,
                wait_event: Event::new()?,
                value: 0,
                completed: 0,
                armed: 0,
                glue: ListPool::new(device, id.kind()),
                in_flight: RetireQueue::default(),
                open: None,
                waited: FenceVector::default(),
                labels: VecDeque::new(),
                readbacks: VecDeque::new(),
                immediate: config.immediate_labels && have_options3 && options3.WriteBufferImmediateSupportFlags.0 & bit != 0,
            });
        }
        Ok(Self {
            device: device.clone(),
            config,
            hosts,
            port: SubmitPort::new(config.ring)?,
            committed: CommittedStates::default(),
            last_use: HashMap::new(),
            pending_releases: Vec::new(),
            releases: Vec::new(),
            fences: HashMap::new(),
            label_writes: HashMap::new(),
            page: LabelPage::new(device, config.labels)?,
            parked: Default::default(),
            parked_count: 0,
            presenter: None,
            present_pool: ListPool::new(device, D3D12_COMMAND_LIST_TYPE_DIRECT),
            present_rec: Recorder::new(0, None),
            tickets: VecDeque::new(),
            pacing: Pacing::new(config.latency),
            stats: SubmitStats::default(),
            jobs: Vec::new(),
            thread: 0,
        })
    }

    // ---- accessors ----

    pub fn device(&self) -> &ID3D12Device {
        &self.device
    }

    pub fn config(&self) -> &OwnerConfig {
        &self.config
    }

    pub fn port(&self) -> Arc<SubmitPort> {
        self.port.clone()
    }

    /// The adaptor facade on this owner's port.
    pub fn title(&self) -> TitleSubmit {
        TitleSubmit::new(self.port.clone())
    }

    pub fn pacing(&self) -> Arc<Pacing> {
        self.pacing.clone()
    }

    pub fn labels(&self) -> Arc<LabelPage> {
        self.page.clone()
    }

    pub fn queue(&self, q: HostQueue) -> &ID3D12CommandQueue {
        &self.hosts[q.index()].queue
    }

    pub fn fence(&self, q: HostQueue) -> &ID3D12Fence {
        &self.hosts[q.index()].fence
    }

    /// Host queues in use (DIRECT, COPY, compute...).
    pub fn host_queues(&self) -> impl Iterator<Item = HostQueue> + '_ {
        self.hosts.iter().map(|h| h.id)
    }

    /// Last value signalled on each host queue.
    pub fn submitted(&self) -> FenceVector {
        let mut v = FenceVector::default();
        self.hosts.iter().for_each(|h| v.raise(h.id, h.value));
        v
    }

    /// Whether `q` writes labels with `WriteBufferImmediate`.
    pub fn immediate_labels(&self, q: HostQueue) -> bool {
        self.hosts[q.index()].immediate
    }

    pub fn stats(&self) -> SubmitStats {
        self.stats
    }

    pub fn jobs(&self) -> &[JobRecord] {
        &self.jobs
    }

    pub fn take_jobs(&mut self) -> Vec<JobRecord> {
        std::mem::take(&mut self.jobs)
    }

    /// Operations parked behind waits.
    pub fn parked(&self) -> usize {
        self.parked_count
    }

    /// Declares the state of a resource made outside the recorders (imported resources).
    pub fn declare(&mut self, resource: &TrackedResource, state: State) {
        self.committed.declare(resource, state);
    }

    pub fn committed_state(&self, resource: &TrackedResource, sub: u32) -> Option<State> {
        self.committed.state(resource, sub)
    }

    /// Sets the display; its back buffers start in PRESENT (COMMON).
    pub fn set_presenter(&mut self, presenter: Box<dyn Presenter>) {
        for b in presenter.back_buffers() {
            self.committed.declare(&b, COMMON);
        }
        self.presenter = Some(presenter);
    }

    pub fn presenter(&self) -> Option<&dyn Presenter> {
        self.presenter.as_deref()
    }

    // ---- the loop ----

    /// Takes every operation available (up to the ring size), submits every job it opened (the
    /// earliest ready submission is not held for more work) and polls completion. Returns the
    /// number of operations taken.
    pub fn pump(&mut self) -> usize {
        // SAFETY: no preconditions.
        let me = unsafe { GetCurrentThreadId() };
        if self.thread == 0 {
            self.thread = me;
        } else if self.thread != me {
            self.stats.foreign_thread_pumps += 1;
        }
        self.stats.pumps += 1;
        let mut n = 0;
        while n < self.config.ring.max(1)
            && let Some(op) = self.port.pop()
        {
            self.process(op);
            n += 1;
        }
        self.flush_all();
        self.poll();
        n
    }

    /// Pumps until `stop`, waiting for new operations or GPU progress when idle.
    pub fn run(&mut self, stop: &AtomicBool) {
        while !stop.load(Ordering::Acquire) {
            if self.pump() == 0 {
                self.idle_wait(2);
            }
        }
    }

    fn idle_wait(&mut self, ms: u32) {
        let mut handles: Vec<HANDLE> = vec![self.port.event.0];
        for h in &mut self.hosts {
            if h.value > h.completed {
                // SAFETY: our fence and event; the event is set at the next completion step
                // (armed once per value: registrations stay until they fire).
                if h.armed == h.completed + 1 || unsafe { h.fence.SetEventOnCompletion(h.completed + 1, h.event.0) }.is_ok() {
                    h.armed = h.completed + 1;
                    handles.push(h.event.0);
                }
            }
        }
        // SAFETY: live handles.
        unsafe {
            WaitForMultipleObjects(&handles, false, ms);
        }
    }

    fn process(&mut self, op: SubmitOp) {
        self.stats.title_ops += 1;
        match &op {
            SubmitOp::Execute { lists, .. } => {
                self.stats.title_executes += 1;
                self.stats.title_lists += lists.len() as u64;
            }
            SubmitOp::Signal { .. } => self.stats.title_signals += 1,
            SubmitOp::Wait { .. } | SubmitOp::WaitLabel { .. } => self.stats.title_waits += 1,
            SubmitOp::WriteLabel { .. } => self.stats.title_labels += 1,
            _ => {}
        }
        if let Some(tq) = op.queue()
            && !self.parked[tq.0 as usize].is_empty()
        {
            self.park(tq, op);
            return;
        }
        match self.try_process(op) {
            Ok(()) => self.unpark(),
            Err(op) => {
                let tq = op.queue().expect("only queue operations park");
                self.park(tq, op);
            }
        }
    }

    fn park(&mut self, tq: TitleQueue, op: SubmitOp) {
        self.parked[tq.0 as usize].push_back(op);
        self.parked_count += 1;
        self.stats.parked += 1;
    }

    /// Retries parked operations in order per title queue until none makes progress.
    fn unpark(&mut self) {
        while self.parked_count > 0 {
            let mut progress = false;
            for tq in 0..TitleQueue::COUNT {
                while let Some(op) = self.parked[tq].pop_front() {
                    match self.try_process(op) {
                        Ok(()) => {
                            self.parked_count -= 1;
                            progress = true;
                        }
                        Err(op) => {
                            self.parked[tq].push_front(op);
                            break;
                        }
                    }
                }
            }
            if !progress {
                break;
            }
        }
    }

    /// Processes one operation, or gives it back (before any side effect) when it waits for a
    /// producer that was not taken yet.
    fn try_process(&mut self, op: SubmitOp) -> Result<(), SubmitOp> {
        match op {
            SubmitOp::Execute { queue, lists, needs, point, engine_batch } => {
                if needs.iter().any(|p| p.queue().is_none()) {
                    return Err(SubmitOp::Execute { queue, lists, needs, point, engine_batch });
                }
                let hq = self.config.map.host(queue);
                if engine_batch {
                    self.flush(hq);
                }
                let mut waits = FenceVector::default();
                for p in &needs {
                    let q = p.queue().expect("checked above");
                    if q == hq {
                        self.stats.waits_by_order += 1;
                        continue;
                    }
                    if p.get().is_none() {
                        self.flush(q);
                    }
                    let (q, v) = p.get().expect("its job was just submitted");
                    let v = if !engine_batch && q == HostQueue::Copy && self.config.wait_latest_upload {
                        v.max(self.hosts[q.index()].value)
                    } else {
                        v
                    };
                    waits.raise(q, v);
                }
                for i in 0..self.hosts.len() {
                    let v = waits.0[i];
                    if v == 0 {
                        continue;
                    }
                    let q = HostQueue::from_index(i);
                    if self.hosts[hq.index()].waited.get(q) >= v {
                        self.stats.waits_covered += 1;
                    } else if self.completed_now(q) >= v {
                        self.stats.waits_completed += 1;
                    } else {
                        // Hoisted to the front of the open job: its producer is submitted, so
                        // nothing it waits for can depend on this unsubmitted job.
                        let host = &mut self.hosts[hq.index()];
                        host.waited.raise(q, v);
                        host.open.get_or_insert_with(OpenJob::default).waits.raise(q, v);
                    }
                }
                let job = self.hosts[hq.index()].open.get_or_insert_with(OpenJob::default);
                job.entries.extend(lists.into_iter().map(|l| Entry::List(Box::new(l))));
                job.title_ops += 1;
                if let Some(p) = point {
                    p.assign(hq);
                    job.points.push(p);
                }
                if engine_batch {
                    self.flush(hq);
                }
                Ok(())
            }
            SubmitOp::Signal { queue, fence, value } => {
                let hq = self.config.map.host(queue);
                let h = hq.index();
                let track = self.fences.entry(fence.id).or_default();
                let mut cut = false;
                match &mut self.hosts[h].open {
                    Some(job) => {
                        job.title_ops += 1;
                        track.open[h] = track.open[h].max(value);
                        cut = fence.usage == FenceUse::Exact;
                        job.title_signals.push((fence, value));
                    }
                    None => {
                        // SAFETY: a signal after the work submitted so far on this queue.
                        unsafe {
                            if let Err(e) = self.hosts[h].queue.Signal(&fence.fence, value) {
                                tracing::error!("native submit: title fence signal failed: {e}");
                            }
                        }
                        self.stats.queue_signals += 1;
                        track.submitted[h] = track.submitted[h].max(value);
                    }
                }
                if cut {
                    self.stats.cut_signal += 1;
                    self.flush(hq);
                }
                Ok(())
            }
            SubmitOp::Wait { queue, fence, value } => {
                let hq = self.config.map.host(queue);
                let h = hq.index();
                let track = self.fences.entry(fence.id).or_default();
                if track.submitted[h] >= value || track.open[h] >= value {
                    self.stats.waits_by_order += 1;
                    return Ok(());
                }
                let open_elsewhere = (0..self.hosts.len()).find(|&q| track.open[q] >= value);
                let submitted = track.submitted.iter().any(|&v| v >= value);
                if open_elsewhere.is_none() && !submitted && !fence.cpu_signaled && fence.completed() < value {
                    return Err(SubmitOp::Wait { queue, fence, value });
                }
                if let Some(q) = open_elsewhere {
                    self.flush(HostQueue::from_index(q));
                }
                if fence.completed() >= value {
                    self.stats.waits_completed += 1;
                    return Ok(());
                }
                if self.hosts[h].open.is_some() {
                    self.stats.cut_wait += 1;
                    self.flush(hq);
                }
                // SAFETY: a queue wait before the work that follows on this queue.
                unsafe {
                    if let Err(e) = self.hosts[h].queue.Wait(&fence.fence, value) {
                        tracing::error!("native submit: title fence wait failed: {e}");
                    }
                }
                self.stats.queue_waits += 1;
                Ok(())
            }
            SubmitOp::WriteLabel { queue, label, value } => {
                let hq = self.config.map.host(queue);
                let h = hq.index();
                let point = GpuPoint::new();
                point.assign(hq);
                let writes = self.label_writes.entry(label.id).or_default();
                writes.push_back((value, point.clone()));
                if writes.len() > 256 {
                    writes.pop_front();
                }
                if self.hosts[h].open.is_none() && self.hosts[h].value > 0 {
                    // Nothing unsubmitted in front of it on this queue: the point is the end of
                    // the last submitted job, exactly.
                    let at = self.hosts[h].value;
                    point.set(hq, at);
                    self.hosts[h].labels.push_back((at, label, value));
                    self.stats.labels_at_point += 1;
                    return Ok(());
                }
                let immediate = !label.gpu_waited && self.hosts[h].immediate;
                let job = self.hosts[h].open.get_or_insert_with(OpenJob::default);
                job.title_ops += 1;
                job.points.push(point);
                job.labels.push((label.clone(), value));
                if immediate {
                    job.entries.push(Entry::Label(label, value));
                    self.stats.labels_immediate += 1;
                } else {
                    // The job ends at the write: its fence value is the label's exact point.
                    self.stats.labels_cut += 1;
                    self.flush(hq);
                }
                Ok(())
            }
            SubmitOp::WaitLabel { queue, label, pred } => {
                let hq = self.config.map.host(queue);
                let found = self
                    .label_writes
                    .get(&label.id)
                    .and_then(|w| w.iter().find(|(v, _)| pred.test(*v)).map(|(_, p)| p.clone()));
                let Some(point) = found else {
                    if pred.test(label.value()) {
                        self.stats.waits_completed += 1;
                        return Ok(());
                    }
                    return Err(SubmitOp::WaitLabel { queue, label, pred });
                };
                let q = point.queue().expect("assigned when the write was taken");
                if q == hq {
                    self.stats.waits_by_order += 1;
                    return Ok(());
                }
                if point.get().is_none() {
                    self.flush(q);
                }
                let (_, v) = point.get().expect("its job was just submitted");
                self.queue_wait(hq, q, v);
                Ok(())
            }
            SubmitOp::Present { frame, source, sync_interval } => {
                self.present(frame, source, sync_interval);
                Ok(())
            }
            SubmitOp::Resize { width, height } => {
                self.resize(width, height);
                Ok(())
            }
            SubmitOp::Release(resource) => {
                self.pending_releases.push(resource);
                Ok(())
            }
            SubmitOp::Flush => {
                self.flush_all();
                Ok(())
            }
        }
    }

    /// A host fence wait of `hq` for `q` reaching `value`, before the work that follows.
    fn queue_wait(&mut self, hq: HostQueue, q: HostQueue, value: u64) {
        if self.hosts[hq.index()].waited.get(q) >= value {
            self.stats.waits_covered += 1;
            return;
        }
        if self.completed_now(q) >= value {
            self.stats.waits_completed += 1;
            return;
        }
        if self.hosts[hq.index()].open.is_some() {
            self.stats.cut_wait += 1;
            self.flush(hq);
        }
        let (waiter, producer) = (&self.hosts[hq.index()], &self.hosts[q.index()]);
        // SAFETY: a wait on another host queue's fence for a value already submitted there.
        unsafe {
            if let Err(e) = waiter.queue.Wait(&producer.fence, value) {
                tracing::error!("native submit: queue wait failed: {e}");
            }
        }
        self.hosts[hq.index()].waited.raise(q, value);
        self.stats.queue_waits += 1;
    }

    fn present(&mut self, frame: u64, source: Option<Arc<TrackedResource>>, sync_interval: u32) {
        let hq = self.config.map.host(TitleQueue::DIRECT);
        // Flip pacing: the back buffer this present reuses was shown by present N - flip_depth.
        // When that has to be waited for, the open work goes to the GPU first (no bubble);
        // otherwise the present list joins the open job (one ExecuteCommandLists).
        let flip = frame.saturating_sub(self.config.flip_depth);
        if let Some(&(_, value)) = self.tickets.iter().rev().find(|(f, _)| *f <= flip)
            && self.completed_now(hq) < value
        {
            if self.hosts[hq.index()].open.is_some() {
                self.stats.cut_present += 1;
                self.flush(hq);
            }
            self.stats.flip_waits += 1;
            self.cpu_wait(hq, value);
        }
        let mut entry = None;
        // Without a source the back buffer stays in PRESENT: no present list at all.
        if let Some(src) = &source
            && let Some(back) = self.presenter.as_ref().map(|p| p.back_buffer())
        {
            match self.present_pool.checkout() {
                Ok(sink) => {
                    self.present_rec.begin(sink);
                    self.present_rec.copy_resource(&back, src);
                    self.present_rec.transition(&back, Subs::All, COMMON);
                    match self.present_rec.close() {
                        Ok(list) => entry = Some(Entry::List(Box::new(list))),
                        Err(e) => tracing::error!("native submit: present list: {e}"),
                    }
                }
                Err(e) => tracing::error!("native submit: present list: {e}"),
            }
        }
        let job = self.hosts[hq.index()].open.get_or_insert_with(OpenJob::default);
        job.title_ops += 1;
        job.entries.extend(entry);
        let value = self.flush_job(hq, Some(sync_interval));
        self.tickets.push_back((frame, value));
        self.pacing.submit(frame);
        self.stats.presents += 1;
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.flush_all();
        for i in 0..self.hosts.len() {
            let v = self.hosts[i].value;
            if self.completed_now(HostQueue::from_index(i)) < v {
                self.stats.resize_waits += 1;
                self.cpu_wait(HostQueue::from_index(i), v);
            }
        }
        self.poll();
        if let Some(mut p) = self.presenter.take() {
            for b in p.back_buffers() {
                self.committed.forget(b.id);
                self.last_use.remove(&b.id);
            }
            if let Err(e) = p.resize(width, height) {
                tracing::error!("native submit: swap chain resize failed: {e}");
            }
            self.set_presenter(p);
        }
        self.stats.resizes += 1;
    }

    /// Submits every open job and turns pending releases into fence-keyed retirements.
    pub fn flush_all(&mut self) {
        for i in 0..self.hosts.len() {
            self.flush(HostQueue::from_index(i));
        }
        // A parked operation may still use a released resource: its last use is not known yet.
        if self.parked_count == 0 {
            for r in std::mem::take(&mut self.pending_releases) {
                let last = self.last_use.get(&r.id).copied().unwrap_or_default();
                self.releases.push((last, r));
            }
        }
    }

    fn flush(&mut self, hq: HostQueue) -> u64 {
        self.flush_job(hq, None)
    }

    /// Whether a list of `hq` needs a transition from a state its queue type cannot use.
    fn needs_handoff(&self, hq: HostQueue, job: &OpenJob) -> bool {
        hq != HostQueue::Direct
            && job.entries.iter().any(|e| match e {
                Entry::List(l) => l.states.iter().filter(|s| s.tracked() && s.resource.fixed.is_none()).any(|s| {
                    let illegal = |sub: u32| !legal_on(hq, self.committed.state(&s.resource, sub).unwrap_or(COMMON));
                    if s.subresource == crate::pandora_native_rec::ALL {
                        (0..s.resource.subresources()).any(illegal)
                    } else {
                        illegal(s.subresource)
                    }
                }),
                Entry::Label(..) => false,
            })
    }

    /// Submits the open job of `hq` (if any) as one `ExecuteCommandLists` with glue lists in
    /// front of lists needing fixups or label writes, then signals; returns the queue's value.
    fn flush_job(&mut self, hq: HostQueue, present: Option<u32>) -> u64 {
        let h = hq.index();
        let Some(job) = self.hosts[h].open.take() else { return self.hosts[h].value };
        let handoff_needed = self.needs_handoff(hq, &job);
        if handoff_needed {
            // The DIRECT work before it goes first, so the handoff follows the last use.
            self.flush(HostQueue::Direct);
        }
        let mut cmds: Vec<Option<ID3D12CommandList>> = Vec::new();
        let mut glue = Vec::new();
        let mut lists: Vec<ClosedList<NativeList>> = Vec::new();
        let mut handoff = Vec::new();
        let mut keep = Vec::new();
        let mut labels_here: Vec<(Arc<Label>, u64)> = Vec::new();
        let mut fixups = Vec::new();
        let mut legal = Vec::new();
        for entry in job.entries {
            match entry {
                Entry::Label(l, v) => labels_here.push((l, v)),
                Entry::List(list) => {
                    fixups.clear();
                    legal.clear();
                    self.committed.fixups(&list.states, &mut fixups);
                    let before = handoff.len();
                    for b in fixups.drain(..) {
                        if barrier_legal(hq, &b) { legal.push(b) } else { handoff.push(b) }
                    }
                    if handoff.len() > before {
                        keep.extend(list.states.iter().map(|s| s.resource.clone()));
                    }
                    if !legal.is_empty() || !labels_here.is_empty() {
                        if let Some(g) = self.record_glue(hq, &legal, &labels_here) {
                            cmds.push(g.command_list());
                            glue.push(g);
                        }
                        labels_here.clear();
                    }
                    cmds.push(list.list.command_list());
                    lists.push(*list);
                }
            }
        }
        // A copy queue leaves what it touched in COMMON (decay); make it explicit for textures.
        let mut trailing = Vec::new();
        if hq == HostQueue::Copy {
            let mut seen = HashSet::new();
            for st in lists.iter().flat_map(|l| l.states.iter()) {
                let r = &st.resource;
                if !st.tracked() || r.fixed.is_some() || r.decays || !seen.insert(r.id) {
                    continue;
                }
                let subs: Vec<State> = (0..r.subresources()).map(|s| self.committed.state(r, s).unwrap_or(COMMON)).collect();
                if subs.iter().all(|s| *s == subs[0]) {
                    if subs[0] != COMMON {
                        trailing.push(transition_barrier(&r.resource, crate::pandora_native_rec::ALL, subs[0], COMMON, D3D12_RESOURCE_BARRIER_FLAG_NONE));
                    }
                } else {
                    for (s, st) in subs.iter().enumerate().filter(|(_, st)| **st != COMMON) {
                        trailing.push(transition_barrier(&r.resource, s as u32, *st, COMMON, D3D12_RESOURCE_BARRIER_FLAG_NONE));
                    }
                }
            }
        }
        if (!trailing.is_empty() || !labels_here.is_empty())
            && let Some(g) = self.record_glue(hq, &trailing, &labels_here)
        {
            cmds.push(g.command_list());
            glue.push(g);
        }
        let mut waits = job.waits;
        if !handoff.is_empty() {
            let d = HostQueue::Direct.index();
            if let Some(g) = self.record_glue(HostQueue::Direct, &handoff, &[]) {
                let direct = &mut self.hosts[d];
                crate::host::before_send(&direct.queue);
                // SAFETY: a closed glue list kept in flight until the DIRECT fence passes.
                unsafe {
                    direct.queue.ExecuteCommandLists(&[g.command_list()]);
                }
                direct.value += 1;
                let v = direct.value;
                // SAFETY: our fence.
                unsafe {
                    let _ = direct.queue.Signal(&direct.fence, v);
                }
                direct.in_flight.push(v, InFlight { _lists: Vec::new(), _glue: vec![g], _keep: keep });
                self.stats.host_executes += 1;
                self.stats.queue_signals += 1;
                self.stats.handoffs += 1;
                waits.raise(HostQueue::Direct, v);
                self.hosts[h].waited.raise(HostQueue::Direct, v);
            }
        }
        let mut issued = Vec::new();
        for i in 0..self.hosts.len() {
            let v = waits.0[i];
            if v == 0 {
                continue;
            }
            let q = HostQueue::from_index(i);
            if self.completed_now(q) >= v {
                self.stats.waits_completed += 1;
                continue;
            }
            // SAFETY: a wait for a value already submitted on queue `q`.
            unsafe {
                if let Err(e) = self.hosts[h].queue.Wait(&self.hosts[i].fence, v) {
                    tracing::error!("native submit: queue wait failed: {e}");
                }
            }
            self.stats.queue_waits += 1;
            issued.push((q, v));
        }
        let executed = !cmds.is_empty();
        if executed {
            crate::host::before_send(&self.hosts[h].queue);
            // SAFETY: closed lists; they and every resource they name stay in flight until the
            // fence value signalled below completes.
            unsafe { self.hosts[h].queue.ExecuteCommandLists(&cmds) };
            self.stats.host_executes += 1;
        }
        self.committed.executed();
        if hq == HostQueue::Copy {
            for st in lists.iter().flat_map(|l| l.states.iter()).filter(|s| s.tracked() && s.resource.fixed.is_none()) {
                self.committed.declare(&st.resource, COMMON);
            }
        }
        if let Some(sync) = present
            && let Some(p) = &mut self.presenter
            && let Err(e) = p.present(sync)
        {
            tracing::error!("native submit: present failed: {e}");
        }
        let host = &mut self.hosts[h];
        host.value += 1;
        let value = host.value;
        // SAFETY: our fence, after the work above.
        unsafe {
            if let Err(e) = host.queue.Signal(&host.fence, value) {
                tracing::error!("native submit: queue signal failed: {e}");
            }
        }
        self.stats.queue_signals += 1;
        let title_signals = job.title_signals.len() as u32;
        for (f, v) in job.title_signals {
            // SAFETY: a title fence signal after the job.
            unsafe {
                if let Err(e) = host.queue.Signal(&f.fence, v) {
                    tracing::error!("native submit: title fence signal failed: {e}");
                }
            }
            self.stats.queue_signals += 1;
            let track = self.fences.entry(f.id).or_default();
            track.submitted[h] = track.submitted[h].max(v);
            track.open[h] = 0;
        }
        for p in job.points {
            p.set(hq, value);
        }
        let labels = job.labels.len() as u32;
        for (l, v) in job.labels {
            host.labels.push_back((value, l, v));
        }
        for list in &lists {
            list.published(value);
            for rb in &list.readbacks {
                host.readbacks.push_back((value, rb.clone()));
            }
            for st in &list.states {
                self.last_use.entry(st.resource.id).or_default().raise(hq, value);
            }
        }
        if self.config.record_jobs {
            self.jobs.push(JobRecord {
                queue: hq,
                value,
                lists: lists.iter().map(|l| (l.context, l.epoch)).collect(),
                glue: glue.len() as u32,
                waits: issued,
                title_ops: job.title_ops,
                title_signals,
                labels,
                executed,
                present: present.is_some(),
            });
        }
        self.hosts[h].in_flight.push(value, InFlight { _lists: lists, _glue: glue, _keep: Vec::new() });
        value
    }

    /// A submit-thread list of `barriers` and label writes (`WriteBufferImmediate`, two 32-bit
    /// stores per label into its page slot).
    fn record_glue(&mut self, hq: HostQueue, barriers: &[D3D12_RESOURCE_BARRIER], labels: &[(Arc<Label>, u64)]) -> Option<NativeList> {
        let mut sink = match self.hosts[hq.index()].glue.checkout() {
            Ok(s) => s,
            Err(e) => {
                tracing::error!("native submit: glue list: {e}");
                return None;
            }
        };
        if !barriers.is_empty() {
            sink.barriers(barriers);
            self.stats.fixup_barriers += barriers.len() as u64;
        }
        if !labels.is_empty() {
            match sink.list().cast::<ID3D12GraphicsCommandList2>() {
                Ok(list2) => {
                    let params: Vec<D3D12_WRITEBUFFERIMMEDIATE_PARAMETER> = labels
                        .iter()
                        .flat_map(|(l, v)| {
                            [
                                D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: l.address(), Value: *v as u32 },
                                D3D12_WRITEBUFFERIMMEDIATE_PARAMETER { Dest: l.address() + 4, Value: (*v >> 32) as u32 },
                            ]
                        })
                        .collect();
                    // SAFETY: slots inside the label page, which lives as long as the labels.
                    unsafe { list2.WriteBufferImmediate(params.len() as u32, params.as_ptr(), None) };
                }
                Err(e) => tracing::error!("native submit: label write needs ID3D12GraphicsCommandList2: {e}"),
            }
        }
        self.stats.glue_lists += 1;
        match sink.finish() {
            Ok(list) => Some(list),
            Err(e) => {
                tracing::error!("native submit: glue list close: {e}");
                None
            }
        }
    }

    fn completed_now(&mut self, q: HostQueue) -> u64 {
        let host = &mut self.hosts[q.index()];
        // SAFETY: a plain query.
        host.completed = unsafe { host.fence.GetCompletedValue() };
        host.completed
    }

    /// A CPU wait of the submit thread for `q` reaching `value`; false on timeout.
    fn cpu_wait(&mut self, q: HostQueue, value: u64) -> bool {
        if self.completed_now(q) >= value {
            return true;
        }
        let end = std::time::Instant::now() + self.config.cpu_wait_timeout;
        while self.completed_now(q) < value {
            let Some(left) = end.checked_duration_since(std::time::Instant::now()) else {
                tracing::error!(queue = ?q, value, "native submit: the GPU did not reach the fence value in time");
                return false;
            };
            let host = &self.hosts[q.index()];
            // SAFETY: our fence and our own wait event (nothing else registers on it).
            unsafe {
                if host.fence.SetEventOnCompletion(value, host.wait_event.0).is_err() {
                    return false;
                }
                let _ = WaitForSingleObject(host.wait_event.0, left.as_millis().clamp(1, u128::from(u32::MAX - 1)) as u32);
            }
        }
        true
    }

    /// Submits everything and waits until every queue finished it (tests, explicit syncs).
    pub fn wait_idle(&mut self) -> bool {
        self.flush_all();
        let mut ok = true;
        for i in 0..self.hosts.len() {
            let v = self.hosts[i].value;
            if self.completed_now(HostQueue::from_index(i)) < v {
                self.stats.idle_waits += 1;
                ok &= self.cpu_wait(HostQueue::from_index(i), v);
            }
        }
        self.poll();
        ok
    }

    /// Completion (never blocks): retires jobs whose fence passed, publishes labels, readbacks
    /// and present tickets, drops released resources every queue finished with.
    pub fn poll(&mut self) -> Completion {
        let mut c = Completion::default();
        for host in &mut self.hosts {
            // SAFETY: a plain query.
            let done = unsafe { host.fence.GetCompletedValue() };
            host.completed = done;
            c.values.raise(host.id, done);
            c.retired_jobs += host.in_flight.retire(done);
            while host.labels.front().is_some_and(|(j, ..)| *j <= done) {
                let (_, label, value) = host.labels.pop_front().expect("checked");
                label.publish(value);
                c.labels += 1;
            }
            while host.readbacks.front().is_some_and(|(j, _)| *j <= done) {
                let (_, rb) = host.readbacks.pop_front().expect("checked");
                c.readbacks.push((host.id, rb));
            }
        }
        let direct = c.values.get(self.config.map.host(TitleQueue::DIRECT));
        while self.tickets.front().is_some_and(|(_, v)| *v <= direct) {
            let (frame, _) = self.tickets.pop_front().expect("checked");
            self.pacing.complete(frame);
            c.presents.push(frame);
        }
        let mut i = 0;
        while i < self.releases.len() {
            if self.releases[i].0.reached_by(&c.values) {
                let (_, r) = self.releases.swap_remove(i);
                self.committed.forget(r.id);
                self.last_use.remove(&r.id);
                c.released += 1;
            } else {
                i += 1;
            }
        }
        self.stats.retired_jobs += c.retired_jobs as u64;
        self.stats.released += c.released as u64;
        c
    }

    /// Teardown: takes what is left in the port, submits it, reports parked operations whose
    /// producer never came (dropped unexecuted), waits for every queue and retires everything.
    pub fn drain(&mut self) -> DrainReport {
        let mut report = DrainReport::default();
        while let Some(op) = self.port.pop() {
            self.process(op);
            report.ops += 1;
        }
        self.flush_all();
        for q in &mut self.parked {
            report.orphaned.extend(q.drain(..).map(|op| op.describe()));
        }
        self.parked_count = 0;
        for i in 0..self.hosts.len() {
            let q = HostQueue::from_index(i);
            let v = self.hosts[i].value;
            if self.completed_now(q) < v {
                self.stats.drain_waits += 1;
                if !self.cpu_wait(q, v) {
                    report.hung.push(q);
                }
            }
        }
        self.poll();
        report.in_flight = self.hosts.iter().map(|h| h.in_flight.len()).sum();
        report.releases_pending = self.releases.len();
        report.presents_pending = self.tickets.len();
        report
    }
}

impl Drop for Owner {
    fn drop(&mut self) {
        // Lists must not go back to their pools while the GPU may still run them.
        if self.hosts.iter().any(|h| !h.in_flight.is_empty() || h.open.is_some()) || self.parked_count > 0 {
            let report = self.drain();
            if !report.hung.is_empty() || !report.orphaned.is_empty() {
                tracing::error!(?report, "native submit: teardown at drop");
            }
        }
    }
}

/// The owner on its own thread (the one submit thread), pumping until stopped.
pub struct SubmitThread {
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<Owner>>,
}

impl SubmitThread {
    pub fn spawn(mut owner: Owner) -> Self {
        let stop = Arc::new(AtomicBool::new(false));
        let flag = stop.clone();
        let handle = std::thread::Builder::new()
            .name("victory-submit".into())
            .spawn(move || {
                owner.run(&flag);
                owner
            })
            .expect("spawn the submit thread");
        Self { stop, handle: Some(handle) }
    }

    /// Stops the thread and gives the owner back (call [`Owner::drain`] next).
    pub fn stop(mut self) -> Owner {
        self.stop.store(true, Ordering::Release);
        self.handle.take().expect("running").join().expect("the submit thread panicked")
    }
}

impl Drop for SubmitThread {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}
