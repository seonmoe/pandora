//! Native queue submission for the engine worker. The recorded label edges
//! become fence operations at the matching physical list boundaries.
//! Each queue signals its own timeline. Host resource reclamation reads
//! those timelines without inserting a GPU wait or a signal on another queue.
//! The native recorder feeds the submit owner in `crate::pandora_native_submit`.

use super::*;
use std::cell::{Cell, RefCell};
use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::AtomicU64;

/// The console's compute queue kind.
pub(crate) const TITLE_COMPUTE: u32 = 2;

thread_local! {
    static TITLE_KIND: Cell<Option<u32>> = const { Cell::new(None) };
    static TITLE_ENGINE: Cell<Engine> = const { Cell::new(Engine::Direct) };
}

/// Associate the current submission with the title queue that made it.
pub(crate) fn for_title<R>(kind: Option<u32>, queue: Option<&QueueBinding>, send: impl FnOnce() -> R) -> R {
    #[cfg(not(feature = "diagnostics"))]
    if !enabled() {
        return send();
    }
    let previous = TITLE_KIND.replace(kind);
    let previous_engine = TITLE_ENGINE.replace(queue.map_or(Engine::Direct, |queue| queue.engine));
    let result = send();
    TITLE_ENGINE.set(previous_engine);
    TITLE_KIND.set(previous);
    result
}

pub(super) fn title_kind() -> Option<u32> {
    TITLE_KIND.get()
}

pub(super) fn engine_packet() -> bool {
    title_kind().is_some() && enabled()
}

pub(crate) fn compute_state_legal(bits: u32) -> bool {
    use crate::pandora_native_submit::{HostQueue, legal_on};
    legal_on(HostQueue::Compute(0), D3D12_RESOURCE_STATES(bits as i32))
}

pub(crate) fn enabled() -> bool {
    crate::pandora_native_adapt::sync::engine_labels()
}

pub(crate) fn running() -> bool {
    RUNTIME.get().is_some()
}

#[derive(Default)]
pub(super) struct Dependencies {
    prior: Option<Point>,
    pub(super) textures: Vec<u64>,
    pub(super) exclusive: bool,
    compute_only: bool,
    engine: Engine,
    engine_packet: bool,
    native_waits: Vec<QueueWait>,
    buffers: HashMap<usize, bool>,
}

thread_local! {
    static PRIOR_PACKET: Cell<Option<Point>> = const { Cell::new(None) };
    static NATIVE_WAITS: RefCell<Vec<QueueWait>> = const { RefCell::new(Vec::new()) };
}

#[derive(Clone)]
pub(crate) struct NativeWait {
    pub(crate) fence: ID3D12Fence,
    pub(crate) value: u64,
}

/// Preserve how each dependency was issued. A packet point names the exact
/// signal already submitted to a runtime-owned physical queue. A fence
/// operand from the engine or CPU supplies only its fence and value.
#[derive(Clone)]
pub(crate) enum QueueWait {
    Packet(Point),
    Fence(NativeWait),
}

impl QueueWait {
    fn into_fence(self) -> Option<ID3D12Fence> {
        match self {
            // Runtime owns packet timeline fences for its entire lifetime.
            Self::Packet(_) => None,
            Self::Fence(wait) => Some(wait.fence),
        }
    }
}

pub(crate) fn with_dependencies<R>(prior: Option<Point>, waits: Vec<QueueWait>, work: impl FnOnce() -> R) -> R {
    let before = PRIOR_PACKET.replace(prior);
    let before_waits = NATIVE_WAITS.replace(waits);
    let result = work();
    NATIVE_WAITS.replace(before_waits);
    PRIOR_PACKET.replace(before);
    result
}

impl Dependencies {
    pub(super) fn collect(runs: &[&HostList], exclusive: bool) -> Self {
        let prior = PRIOR_PACKET.get();
        let native_waits = NATIVE_WAITS.with(|waits| waits.borrow().clone());
        let engine = TITLE_ENGINE.get();
        let engine_packet = engine_packet();
        if engine_packet {
            // GPU barriers are already in the engine's lists. A dependency
            // inferred from another packet's resources can put a producer
            // behind the consumer of its own explicit fence.
            return Self { prior, native_waits, engine, engine_packet, ..Default::default() };
        }
        let mut textures = Vec::new();
        let mut exclusive = exclusive;
        let mut buffers = HashMap::new();
        for list in runs {
            let states = list.states.lock().unwrap_or_else(|e| e.into_inner());
            textures.extend(states.values().map(|(_, _, copy)| copy.serial));
            exclusive |= states.values().any(|(_, _, copy)| copy.aliased_rt.is_some());
            drop(states);
            let deferred = list.deferred();
            textures.extend(deferred.texture_owners.values().map(|copy| copy.serial));
            textures.extend(deferred.streamed.iter().map(|use_| use_.copy.serial));
            textures.extend(deferred.prelude_uploads.iter().map(|upload| upload.copy.serial));
            for &(resource, write) in &deferred.native_buffers {
                *buffers.entry(resource).or_insert(false) |= write;
            }
            for step in &deferred.copies {
                match step {
                    Step::Placed(copy) => { buffers.insert(copy.shadow.buffer.as_raw() as usize, true); }
                    _ => {}
                }
            }
        }
        textures.sort_unstable();
        textures.dedup();
        let compute_only = !runs.is_empty() && runs.iter().all(|list| list.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE);
        Self { prior, textures, exclusive, compute_only, engine, engine_packet, native_waits, buffers }
    }

    pub(super) fn buffer_write(&mut self, resource: &ID3D12Resource) {
        self.buffers.insert(resource.as_raw() as usize, true);
    }
}

#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
enum Engine {
    #[default]
    Direct = 0,
    Compute = 1,
    Compute1 = 2,
    Compute2 = 3,
    Compute3 = 4,
    Glue = 5,
    Glue1 = 6,
    Glue2 = 7,
    Glue3 = 8,
}

const COMPUTE_ENGINES: [Engine; 4] = [Engine::Compute, Engine::Compute1, Engine::Compute2, Engine::Compute3];
const ENGINES: [Engine; 9] = [Engine::Direct, Engine::Compute, Engine::Compute1, Engine::Compute2, Engine::Compute3,
    Engine::Glue, Engine::Glue1, Engine::Glue2, Engine::Glue3];

impl Engine {
    fn direct_companion(self) -> Self {
        match self {
            Self::Compute => Self::Glue,
            Self::Compute1 => Self::Glue1,
            Self::Compute2 => Self::Glue2,
            Self::Compute3 => Self::Glue3,
            direct => direct,
        }
    }
}

/// A live engine queue object owns one physical compute timeline. The submit
/// worker selects it through the queue pointer in its packet, so one worker
/// can issue a wait for a producer on another auxiliary queue.
pub(crate) struct QueueBinding {
    engine: Engine,
}

static COMPUTE_BINDINGS: Mutex<[bool; COMPUTE_ENGINES.len()]> = Mutex::new([false; COMPUTE_ENGINES.len()]);

impl QueueBinding {
    pub(crate) fn new() -> Option<Self> {
        let mut occupied = COMPUTE_BINDINGS.lock().unwrap_or_else(|e| e.into_inner());
        let slot = occupied.iter_mut().position(|used| !*used)?;
        occupied[slot] = true;
        Some(Self { engine: COMPUTE_ENGINES[slot] })
    }
}

impl Drop for QueueBinding {
    fn drop(&mut self) {
        let mut occupied = COMPUTE_BINDINGS.lock().unwrap_or_else(|e| e.into_inner());
        occupied[self.engine as usize - Engine::Compute as usize] = false;
    }
}

/// A point already enqueued on one physical D3D12 queue.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Point {
    engine: Engine,
    value: u64,
}

#[derive(Default)]
struct BufferUse {
    writer: Option<Point>,
    readers: [u64; ENGINES.len()],
}

/// One queue materializes the engine's CPU page publications. Mapping
/// calls and heap-writer copies stay on this timeline, which has no waits
/// on gameplay packets. The engine's consumers can then wait for their
/// backing pages without putting a forward label's producer behind itself.
struct PageFeed {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    sent: u64,
    waited: [u64; ENGINES.len()],
    spares: Vec<Prelude>,
    pending: VecDeque<(u64, Vec<PageFlight>)>,
}

struct PageFlight {
    prelude: Option<Prelude>,
    list: Option<ID3D12CommandList>,
    publication: pandora_submitwork::PagePublication,
}

impl PageFeed {
    fn new(device: &ID3D12Device, startup: &ID3D12Fence, initialized: u64) -> windows::core::Result<Self> {
        // SAFETY: the live device owns this independent DIRECT queue and
        // both fences. Startup points were issued before engine queue activation.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })?;
            name(&queue, || "victory engine page publication".into());
            if initialized != 0 {
                queue.Wait(startup, initialized)?;
            }
            Ok(Self {
                queue,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                sent: 0,
                waited: [0; ENGINES.len()],
                spares: Vec::new(),
                pending: VecDeque::new(),
            })
        }
    }

    fn publish(
        &mut self, device: &ID3D12Device, publications: Vec<pandora_submitwork::PagePublication>,
    ) -> windows::core::Result<()> {
        if self.pending.is_empty() && publications.is_empty() {
            return Ok(());
        }
        // SAFETY: this feed alone signals its fence and owns its pending work.
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX {
            return Err(windows::core::Error::from_hresult(windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED));
        }
        const MAX_SPARES: usize = 64;
        while self.pending.front().is_some_and(|(point, _)| *point <= done) {
            let (_, flights) = self.pending.pop_front().expect("a completed page publication");
            for flight in flights {
                if let Some(prelude) = flight.prelude {
                    if self.spares.len() < MAX_SPARES {
                        self.spares.push(prelude);
                    }
                }
            }
        }
        if publications.is_empty() {
            return Ok(());
        }
        let mut flights = Vec::with_capacity(publications.len());
        for mut publication in publications {
            let (prelude, list) = if let Some(data) = publication.data.as_mut() {
                // SAFETY: the queue's completion returned the spare to
                // this producer. New lists start open on the same device.
                let (allocator, list): Prelude = unsafe {
                    if let Some((allocator, list)) = self.spares.pop() {
                        allocator.Reset()?;
                        list.Reset(&allocator, None)?;
                        (allocator, list)
                    } else {
                        let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
                        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind)?;
                        let list = device.CreateCommandList(0, kind, &allocator, None)?;
                        (allocator, list)
                    }
                };
                // SAFETY: the list is open, and the publication owns its
                // upload slabs, the named writers, and the mapping calls.
                let closed = unsafe {
                    gpu_begin!(&list, Ours, "page publication", false);
                    data.record(device, &list);
                    gpu_close!(list)?;
                    list.cast()?
                };
                (Some((allocator, list)), Some(closed))
            } else {
                (None, None)
            };
            flights.push(PageFlight { prelude, list, publication });
        }
        for flight in &flights {
            for tile in &flight.publication.tiles {
                tile.make(&self.queue);
            }
            if let Some(list) = &flight.list {
                // SAFETY: the reserved windows and upload buffers stay in
                // this flight until the producer fence reaches it.
                unsafe { pandora_submitwork::execute(&self.queue, &[Some(list.clone())], false) };
            }
        }
        self.sent += 1;
        self.pending.push_back((self.sent, flights));
        // SAFETY: the page producer submits and signals this queue in order.
        unsafe { self.queue.Signal(&self.fence, self.sent)? };
        Ok(())
    }

    fn before(&mut self, engine: Engine, queue: &ID3D12CommandQueue) -> windows::core::Result<()> {
        // publish retires a flight only after observing its producer fence.
        // A consumer arriving after a full drain has no dependency left.
        if self.pending.is_empty() {
            return Ok(());
        }
        let waited = &mut self.waited[engine as usize];
        if *waited < self.sent {
            // SAFETY: this point was signalled on the independent producer.
            unsafe { queue.Wait(&self.fence, self.sent)? };
            *waited = self.sent;
        }
        Ok(())
    }
}

struct Runtime {
    queues: [ID3D12CommandQueue; ENGINES.len()],
    fences: [ID3D12Fence; ENGINES.len()],
    startup: ID3D12Fence,
    sent: [u64; ENGINES.len()],
    sync_fences: [VecDeque<(u64, ID3D12Fence)>; ENGINES.len()],
    waited: [[u64; ENGINES.len()]; ENGINES.len()],
    flights: BTreeMap<u64, Point>,
    first_flight: Option<u64>,
    completed_flight: u64,
    textures: HashMap<u64, Point>,
    buffers: HashMap<usize, BufferUse>,
    exclusive: Option<Point>,
    page_feed: Option<PageFeed>,
}

static RUNTIME: OnceLock<Mutex<Runtime>> = OnceLock::new();
static COMPUTE_LISTS: AtomicU64 = AtomicU64::new(0);
static COMPUTE_EXECUTES: AtomicU64 = AtomicU64::new(0);
static CROSS_WAITS: AtomicU64 = AtomicU64::new(0);
static GLUE_LISTS: AtomicU64 = AtomicU64::new(0);
static EXCLUSIVE_PACKETS: AtomicU64 = AtomicU64::new(0);

fn runtime(host: &Host) -> std::sync::MutexGuard<'_, Runtime> {
    RUNTIME.get_or_init(|| {
        let made = Runtime::new(&host.device, host.queue.clone(), host.fence.clone());
        let mut owner = made.unwrap_or_else(|e| fail(format_args!("could not create the async compute queues ({e})")));
        // The direct queue previously signalled the legacy fence. This
        // point covers those signals and any work submitted before AC.
        // Its point remains available to host maintenance on other queues.
        owner.exclusive = Some(owner.signal(Engine::Direct)
            .unwrap_or_else(|e| fail(format_args!("could not mark the direct queue handoff ({e})"))));
        Mutex::new(owner)
    }).lock().unwrap_or_else(|e| e.into_inner())
}

impl Runtime {
    fn new(device: &ID3D12Device, direct: ID3D12CommandQueue, startup: ID3D12Fence) -> windows::core::Result<Self> {
        let queue = |kind| D3D12_COMMAND_QUEUE_DESC { Type: kind, ..Default::default() };
        // SAFETY: object creation on the live host device.
        unsafe {
            let compute = |index| -> windows::core::Result<ID3D12CommandQueue> {
                let queue = device.CreateCommandQueue(&queue(D3D12_COMMAND_LIST_TYPE_COMPUTE))?;
                name(&queue, || format!("victory title compute {index}"));
                Ok(queue)
            };
            let glue = |index| -> windows::core::Result<ID3D12CommandQueue> {
                let queue = device.CreateCommandQueue(&queue(D3D12_COMMAND_LIST_TYPE_DIRECT))?;
                name(&queue, || format!("victory compute state handoffs {index}"));
                Ok(queue)
            };
            let fence = || device.CreateFence(0, D3D12_FENCE_FLAG_NONE);
            name(&direct, || "victory title graphics".into());
            Ok(Self {
                queues: [direct, compute(0)?, compute(1)?, compute(2)?, compute(3)?, glue(0)?, glue(1)?, glue(2)?, glue(3)?],
                fences: [fence()?, fence()?, fence()?, fence()?, fence()?, fence()?, fence()?, fence()?, fence()?],
                startup,
                sent: [0; ENGINES.len()],
                sync_fences: std::array::from_fn(|_| VecDeque::new()),
                waited: [[0; ENGINES.len()]; ENGINES.len()],
                flights: BTreeMap::new(),
                first_flight: None,
                completed_flight: 0,
                textures: HashMap::new(),
                buffers: HashMap::new(),
                exclusive: None,
                page_feed: None,
            })
        }
    }

    fn precede(&mut self, to: Engine, from: Point) -> windows::core::Result<()> {
        let dest = to as usize;
        let src = from.engine as usize;
        if from.engine != to && self.waited[dest][src] < from.value {
            // SAFETY: both queues and fences are live. Points only escape
            // after their Signal has been enqueued.
            unsafe { gpu_queue_wait!(self.queues[dest], &self.fences[src], from.value)? };
            self.waited[dest][src] = from.value;
            CROSS_WAITS.fetch_add(1, Ordering::Relaxed);
        }
        Ok(())
    }

    fn signal(&mut self, engine: Engine) -> windows::core::Result<Point> {
        const INLINE_REAP_LIMIT: usize = 256;
        let i = engine as usize;
        if self.sync_fences[i].len() >= INLINE_REAP_LIMIT {
            // SAFETY: this timeline retains every queued fence until its
            // own marker completes on the same queue.
            let completed = unsafe { self.fences[i].GetCompletedValue() };
            if completed != u64::MAX {
                while self.sync_fences[i].front().is_some_and(|(value, _)| *value <= completed) {
                    self.sync_fences[i].pop_front();
                }
            }
        }
        let value = self.sent[i] + 1;
        // SAFETY: the owner serializes signals on this queue.
        unsafe { self.queues[i].Signal(&self.fences[i], value)? };
        self.sent[i] = value;
        Ok(Point { engine, value })
    }

    fn retain_fences(&mut self, completed_by: Point, fences: impl IntoIterator<Item = ID3D12Fence>) {
        self.sync_fences[completed_by.engine as usize]
            .extend(fences.into_iter().map(|fence| (completed_by.value, fence)));
    }

    fn record_flight(&mut self, flight: u64, point: Point) {
        self.first_flight.get_or_insert(flight);
        self.flights.insert(flight, point);
        if flight.is_multiple_of(256) {
            // SAFETY: these queue timelines live with the runtime.
            let ready = self.fences.each_ref().map(|fence| unsafe { fence.GetCompletedValue() });
            if !ready.contains(&u64::MAX) {
                self.textures.retain(|_, point| point.value > ready[point.engine as usize]);
                self.buffers.retain(|_, uses| {
                    uses.writer.is_some_and(|point| point.value > ready[point.engine as usize])
                        || uses.readers.iter().zip(ready).any(|(&target, done)| target > done)
                });
            }
        }
    }

    fn completion(&self, point: Point) -> NativeWait {
        NativeWait { fence: self.fences[point.engine as usize].clone(), value: point.value }
    }

    fn startup_point(&self, flight: u64) -> bool {
        self.first_flight.is_none_or(|first| flight < first)
    }

    fn reap_sync_fences(&mut self, completed: &mut [Option<u64>; ENGINES.len()], reaped: &mut Vec<ID3D12Fence>) {
        for queue in 0..ENGINES.len() {
            if self.sync_fences[queue].is_empty() {
                continue;
            }
            // SAFETY: this timeline retains every queued fence until its own
            // marker completes on the same queue.
            let ready = *completed[queue].get_or_insert_with(|| unsafe { self.fences[queue].GetCompletedValue() });
            if ready == u64::MAX {
                continue;
            }
            while self.sync_fences[queue].front().is_some_and(|(value, _)| *value <= ready) {
                if let Some((_, fence)) = self.sync_fences[queue].pop_front() {
                    reaped.push(fence);
                }
            }
        }
    }

    fn completed_flights_into(&mut self, reaped: &mut Vec<ID3D12Fence>) -> u64 {
        let mut completed = [None; ENGINES.len()];
        let Some(first) = self.first_flight else {
            self.reap_sync_fences(&mut completed, reaped);
            // SAFETY: before the first native packet DIRECT owns this fence.
            return unsafe { self.startup.GetCompletedValue() };
        };
        if self.completed_flight < first - 1 {
            // SAFETY: this fence covers all packets below `first`.
            let startup = unsafe { self.startup.GetCompletedValue() };
            if startup == u64::MAX || startup < first - 1 {
                self.reap_sync_fences(&mut completed, reaped);
                return startup;
            }
            self.completed_flight = first - 1;
        }
        while let Some((&flight, point)) = self.flights.first_key_value() {
            let queue = point.engine as usize;
            // SAFETY: the queue owns this timeline. One snapshot per queue
            // is sufficient while removing a contiguous completed prefix.
            let ready = *completed[queue].get_or_insert_with(|| unsafe { self.fences[queue].GetCompletedValue() });
            if ready == u64::MAX {
                self.reap_sync_fences(&mut completed, reaped);
                return ready;
            }
            if ready < point.value {
                break;
            }
            self.flights.pop_first();
            self.completed_flight = flight;
        }
        self.reap_sync_fences(&mut completed, reaped);
        self.completed_flight
    }

    #[cfg(test)]
    fn completed_flights(&mut self) -> u64 {
        let mut reaped = Vec::new();
        self.completed_flights_into(&mut reaped)
    }

    fn completion_through(&mut self, target: u64, reaped: &mut Vec<ID3D12Fence>) -> Vec<NativeWait> {
        if fence_reached(self.completed_flights_into(reaped), target) {
            return Vec::new();
        }
        let startup = self.first_flight.map_or(target, |first| target.min(first - 1));
        let mut waits = Vec::new();
        if startup != 0 && startup > self.completed_flight {
            waits.push(NativeWait { fence: self.startup.clone(), value: startup });
        }
        let mut latest = [0; ENGINES.len()];
        for (_, point) in self.flights.range(..=target) {
            latest[point.engine as usize] = point.value;
        }
        waits.extend(ENGINES.into_iter().zip(latest)
            .filter(|&(_, value)| value != 0)
            .map(|(engine, value)| self.completion(Point { engine, value })));
        waits
    }

    fn wait_last(&mut self, on: Engine) -> windows::core::Result<()> {
        for engine in ENGINES {
            self.precede(on, Point { engine, value: self.sent[engine as usize] })?;
        }
        Ok(())
    }

    fn wait_target<'a>(&'a self, on: Engine, wait: &'a QueueWait) -> Option<(&'a ID3D12Fence, u64)> {
        match wait {
            // Packet creation follows Signal under this submission owner.
            // Each packet keeps its own Execute scope, which completes and
            // makes its writes visible before the following Execute here.
            QueueWait::Packet(point) if point.engine == on => None,
            QueueWait::Packet(point) => Some((&self.fences[point.engine as usize], point.value)),
            QueueWait::Fence(wait) => Some((&wait.fence, wait.value)),
        }
    }

    fn queue_wait(&self, on: Engine, wait: &QueueWait) -> windows::core::Result<()> {
        if let Some((fence, value)) = self.wait_target(on, wait) {
            // SAFETY: the runtime or the packet retains the live fence.
            unsafe { gpu_queue_wait!(self.queues[on as usize], fence, value)? };
        }
        Ok(())
    }

    fn dependencies(&mut self, on: Engine, deps: &Dependencies) -> windows::core::Result<()> {
        let mut need = if deps.exclusive && !deps.engine_packet { self.sent } else { [0; ENGINES.len()] };
        let mut add = |point: Point| {
            let target = &mut need[point.engine as usize];
            *target = (*target).max(point.value);
        };
        if !deps.engine_packet && let Some(point) = self.exclusive {
            add(point);
        }
        if let Some(prior) = deps.prior {
            add(prior);
        }
        for id in &deps.textures {
            if let Some(&point) = self.textures.get(id) {
                add(point);
            }
        }
        // D3D12 buffers permit concurrent readers. An ordered handoff is
        // required when either side writes the same host resource.
        for (resource, write) in &deps.buffers {
            if let Some(use_) = self.buffers.get(resource) {
                if let Some(writer) = use_.writer {
                    add(writer);
                }
                if *write {
                    for (engine, value) in ENGINES.into_iter().zip(use_.readers) {
                        add(Point { engine, value });
                    }
                }
            }
        }
        for (engine, value) in ENGINES.into_iter().zip(need) {
            self.precede(on, Point { engine, value })?;
        }
        for wait in &deps.native_waits {
            self.queue_wait(on, wait)?;
        }
        Ok(())
    }
}

/// Look up a packet's own completion. A missing native point has already
/// been reclaimed from the completed prefix.
pub(super) fn completion(host: &Host, flight: u64) -> Option<NativeWait> {
    if let Some(owner) = RUNTIME.get() {
        let owner = owner.lock().unwrap_or_else(|e| e.into_inner());
        if !owner.startup_point(flight) {
            return owner.flights.get(&flight).map(|&point| owner.completion(point));
        }
    }
    Some(NativeWait { fence: host.fence.clone(), value: flight })
}

pub(super) fn packet_completion(point: Point) -> NativeWait {
    let owner = RUNTIME.get().expect("a packet point belongs to the queue runtime");
    owner.lock().unwrap_or_else(|e| e.into_inner()).completion(point)
}

/// The conservative prefix used by host resource pools and readback order.
pub(super) fn completed_flights(host: &Host) -> u64 {
    if let Some(owner) = RUNTIME.get() {
        let mut reaped = Vec::new();
        let done = owner.lock().unwrap_or_else(|e| e.into_inner()).completed_flights_into(&mut reaped);
        drop(reaped);
        done
    } else {
        // SAFETY: before native queue activation, DIRECT owns all flights.
        unsafe { host.fence.GetCompletedValue() }
    }
}

/// The physical timeline selected by this console queue's binding.
pub(crate) fn clock_queue(host: &Host, binding: Option<&QueueBinding>) -> ID3D12CommandQueue {
    if let Some(binding) = binding {
        runtime(host).queues[binding.engine as usize].clone()
    } else {
        host.queue.clone()
    }
}

pub(super) fn timestamp_frequency(host: &Host, kind: D3D12_COMMAND_LIST_TYPE) -> u64 {
    let Some(owner) = RUNTIME.get() else { return host.timestamp_frequency() };
    let owner = owner.lock().unwrap_or_else(|e| e.into_inner());
    let engine = TITLE_ENGINE.get();
    let physical = if kind == D3D12_COMMAND_LIST_TYPE_COMPUTE {
        if engine == Engine::Direct { Engine::Compute } else { engine }
    } else {
        engine.direct_companion()
    };
    // SAFETY: this is the live queue that records timestamps for this list kind.
    unsafe { owner.queues[physical as usize].GetTimestampFrequency() }.unwrap_or(0)
}

/// # Safety
/// The calling thread owns the event for the whole wait.
pub(super) unsafe fn wait_through(host: &Host, target: u64, event: HANDLE, context: &str) {
    let mut reaped = Vec::new();
    let waits = if let Some(owner) = RUNTIME.get() {
        owner.lock().unwrap_or_else(|e| e.into_inner()).completion_through(target, &mut reaped)
    } else {
        vec![NativeWait { fence: host.fence.clone(), value: target }]
    };
    drop(reaped);
    for wait in waits {
        // SAFETY: the caller owns the event and no runtime lock is held.
        unsafe { wait_host_fence(&wait.fence, wait.value, event, context) };
    }
}

/// # Safety
/// The calling thread owns the event for the whole wait.
pub(super) unsafe fn wait_flight(host: &Host, flight: u64, event: HANDLE, context: &str) {
    if let Some(wait) = completion(host, flight) {
        // SAFETY: the caller owns the event and the point retains its fence.
        unsafe { wait_host_fence(&wait.fence, wait.value, event, context) };
    }
}

/// Fence for direct work outside the ordinary submit path. The caller owns
/// the same submission order and has already sent the direct work.
pub(super) fn direct_signal(host: &Host, flight: u64) -> windows::core::Result<()> {
    if running() {
        let mut owner = runtime(host);
        let point = owner.signal(Engine::Direct)?;
        owner.record_flight(flight, point);
        Ok(())
    } else {
        // SAFETY: the single direct queue owns the submission fence.
        unsafe { host.queue.Signal(&host.fence, flight) }
    }
}

pub(super) fn before_direct_access(host: &Host) {
    if running() && let Err(e) = runtime(host).wait_last(Engine::Direct) {
        fail(format_args!("could not order direct maintenance after compute ({e})"));
    }
}

/// A point on the swap chain's DIRECT queue after DXGI accepted a present.
pub(crate) fn present_point(host: &Host) -> windows::core::Result<Point> {
    let _submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    runtime(host).signal(Engine::Direct)
}

/// Signal the engine's queue fence behind its packet and any explicit waits.
/// The queue's PC prelude and epilogue may have used a different queue type.
pub(crate) fn signal_title_fence(
    host: &Host,
    queue: Option<&QueueBinding>,
    prior: Option<Point>,
    waits: Vec<QueueWait>,
    fence: &ID3D12Fence,
    value: u64,
) -> windows::core::Result<Point> {
    let _submitted = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
    let mut runtime = runtime(host);
    let engine = queue.map_or(Engine::Direct, |binding| binding.engine);
    if let Some(prior) = prior {
        runtime.precede(engine, prior)?;
    }
    for wait in &waits {
        runtime.queue_wait(engine, wait)?;
    }
    // SAFETY: this queue owns this signal in the engine's scheduler order.
    unsafe { runtime.queues[engine as usize].Signal(fence, value)? };
    let completed_by = runtime.signal(engine)?;
    runtime.retain_fences(completed_by, waits.into_iter().filter_map(QueueWait::into_fence).chain([fence.clone()]));
    Ok(completed_by)
}

/// Preserve the existing DIRECT operations at the exact positions in the
/// packet where they were prepared. Contiguous COMPUTE lists run together
/// up to the next Execute boundary or DIRECT splice.
pub(super) fn send(
    host: &Host, lists: &[Option<ID3D12CommandList>],
    edges: pandora_submitwork::Edges<'_>, flight: u64, deps: &Dependencies, engine_ticket: u64,
) -> windows::core::Result<(Point, bool)> {
    let is_compute = |list: &Option<ID3D12CommandList>| {
        // SAFETY: a plain query of a closed list owned by the flight.
        list.as_ref().is_some_and(|list| unsafe { list.GetType() } == D3D12_COMMAND_LIST_TYPE_COMPUTE)
    };
    // A checked engine packet already excluded the old startup send.
    // Use this same physical timeline for an untagged host-owned
    // asynchronous packet even when it happens to be the first sender.
    let mut owner = runtime(host);
    // A graphics-visible rest state can follow a compute dispatch. Put
    // its fixup on another DIRECT timeline so an independent title draw
    // can go ahead while that fixup waits for its producer.
    let direct = if deps.engine_packet {
        deps.engine.direct_companion()
    } else if deps.compute_only && !deps.exclusive {
        Engine::Glue
    } else {
        Engine::Direct
    };
    let compute = if deps.engine == Engine::Direct { Engine::Compute } else { deps.engine };
    let kind = |list: &Option<ID3D12CommandList>| {
        if is_compute(list) {
            compute
        } else {
            direct
        }
    };
    let mut engine = if edges.tiles.first().is_some_and(|(at, _)| *at == 0) {
        direct
    } else {
        lists.first().map_or(direct, kind)
    };
    let mut touched_direct = false;
    if !edges.pages.is_empty() && owner.page_feed.is_none() {
        let initialized = owner.first_flight.unwrap_or(flight).saturating_sub(1);
        owner.page_feed = Some(PageFeed::new(&host.device, &owner.startup, initialized)?);
    }
    let Runtime { queues, page_feed, .. } = &mut *owner;
    if let Some(page_feed) = page_feed {
        page_feed.publish(&host.device, edges.pages)?;
        page_feed.before(engine, &queues[engine as usize])?;
    }
    owner.dependencies(engine, deps)?;
    crate::pandora_engine_upload::before_send(&host.device, &owner.queues[engine as usize], engine_ticket);
    // SAFETY: the in-flight packet owns the closed lists through retirement.
    unsafe {
        let mut from = 0;
        let mut tiles = edges.tiles.iter().peekable();
        for to in edges.cuts.iter().copied().chain([lists.len()]) {
            while from < to || tiles.peek().is_some_and(|(at, _)| *at == from) {
                let tile = tiles.peek().is_some_and(|(at, _)| *at == from);
                let next = if tile { direct } else { kind(&lists[from]) };
                if next != engine {
                    let point = owner.signal(engine)?;
                    owner.precede(next, point)?;
                    engine = next;
                }
                if tile && let Some((_, calls)) = tiles.next() {
                    if direct == Engine::Direct {
                        touched_direct = true;
                    }
                    // This batch belongs to the engine packet at this list
                    // boundary. A previous edit to another range of the same
                    // resource may be behind one of this packet's signals.
                    for call in calls {
                        call.make(&owner.queues[direct as usize]);
                    }
                }
                if from == to || engine != kind(&lists[from]) {
                    continue;
                }
                let end = to.min(tiles.peek().map_or(to, |(at, _)| *at));
                let end = (from + 1..end).find(|&at| kind(&lists[at]) != engine).unwrap_or(end);
                if engine == Engine::Direct {
                    touched_direct = true;
                }
                if COMPUTE_ENGINES.contains(&engine) {
                    COMPUTE_EXECUTES.fetch_add(1, Ordering::Relaxed);
                    COMPUTE_LISTS.fetch_add((end - from) as u64, Ordering::Relaxed);
                }
                if matches!(engine, Engine::Glue | Engine::Glue1 | Engine::Glue2 | Engine::Glue3) {
                    GLUE_LISTS.fetch_add((end - from) as u64, Ordering::Relaxed);
                }
                pandora_submitwork::execute(&owner.queues[engine as usize], &lists[from..end], false);
                from = end;
            }
        }
    }
    let point = owner.signal(engine)?;
    owner.retain_fences(point, deps.native_waits.iter().cloned().filter_map(QueueWait::into_fence));
    if deps.exclusive && !deps.engine_packet {
        EXCLUSIVE_PACKETS.fetch_add(1, Ordering::Relaxed);
        owner.exclusive = Some(point);
    }
    for &id in &deps.textures {
        owner.textures.insert(id, point);
    }
    for (&resource, &write) in &deps.buffers {
        let use_ = owner.buffers.entry(resource).or_default();
        if write {
            *use_ = BufferUse { writer: Some(point), ..Default::default() };
        } else {
            use_.readers[point.engine as usize] = point.value;
        }
    }
    owner.record_flight(flight, point);
    Ok((point, touched_direct))
}

pub(super) fn line(frames: f64) {
    if enabled() {
        let read = |value: &AtomicU64| value.swap(0, Ordering::Relaxed) as f64 / frames;
        tracing::info!(
            executes = read(&COMPUTE_EXECUTES), lists = read(&COMPUTE_LISTS),
            glue_lists = read(&GLUE_LISTS), exclusive = read(&EXCLUSIVE_PACKETS),
            waits = read(&CROSS_WAITS), "async compute per frame"
        );
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    pub(in crate::host) fn page_publication_can_precede_a_forward_label(
        device: &ID3D12Device, [first, second]: [Vec<crate::pandora_pagetiles::TileCall>; 2],
    ) {
        // SAFETY: the isolated test owns the resources named by each map,
        // both consumer queues, and their completion fences.
        unsafe {
            let queue = || device.CreateCommandQueue::<ID3D12CommandQueue>(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let fence = || device.CreateFence::<ID3D12Fence>(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let early_consumer = queue();
            let producer = queue();
            let label = fence();
            let retired = fence();
            let mut pages = PageFeed::new(device, &fence(), 0).unwrap();

            early_consumer.Wait(&label, 1).unwrap();
            pages.publish(device, vec![pandora_submitwork::PagePublication { tiles: first, data: None }]).unwrap();
            pages.before(Engine::Glue, &early_consumer).unwrap();
            early_consumer.Signal(&retired, 1).unwrap();

            // The producer needs another map to the same reserved buffer.
            // The first map must be ready even while its consumer waits.
            pages.publish(device, vec![pandora_submitwork::PagePublication { tiles: second, data: None }]).unwrap();
            pages.before(Engine::Direct, &producer).unwrap();
            producer.Signal(&label, 1).unwrap();
            assert!(wait_for(&retired, 1));

            // The label proves that the producer already waited for the
            // second map. A later consumer can skip this completed point.
            pages.publish(device, Vec::new()).unwrap();
            assert!(pages.pending.is_empty());
            assert_eq!(pages.waited[Engine::Glue as usize], 1);
            pages.before(Engine::Glue, &early_consumer).unwrap();
            assert_eq!(pages.waited[Engine::Glue as usize], 1);
        }
    }

    #[test]
    fn recorded_queue_wait_keeps_the_exact_submitted_value() {
        let Ok(warp) = warp_adapter() else {
            eprintln!("SKIPPED: WARP adapter unavailable");
            return;
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: the test owns the adapter and the device output slot.
        if unsafe { D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("SKIPPED: WARP D3D12 feature level 12_0 unavailable");
            return;
        }
        let device = device.unwrap();
        // SAFETY: these are independent objects on the test device.
        let (direct, startup) = unsafe {
            (device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap(),
                device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap())
        };
        let mut owner = Runtime::new(&device, direct, startup).unwrap();
        let first = owner.signal(Engine::Direct).unwrap();
        let second = owner.signal(Engine::Direct).unwrap();
        assert_eq!(second.value, first.value + 1);
        let packet = QueueWait::Packet(first);
        assert!(owner.wait_target(Engine::Direct, &packet).is_none());
        let (fence, value) = owner.wait_target(Engine::Glue, &packet).unwrap();
        assert_eq!(fence.as_raw(), owner.fences[Engine::Direct as usize].as_raw());
        assert_eq!(value, first.value);
        let explicit = QueueWait::Fence(owner.completion(first));
        let (explicit_fence, explicit_value) = owner.wait_target(Engine::Direct, &explicit).unwrap();
        assert_eq!((explicit_fence.as_raw(), explicit_value), (fence.as_raw(), value));
        assert!(wait_for(fence, second.value));
    }

    #[test]
    fn async_compute_orders_dependencies_without_serializing_retirement_onto_direct() {
        const CHILD: &str = "VICTORY_AC_ORDER_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "host::pandora_async_compute::tests::async_compute_orders_dependencies_without_serializing_retirement_onto_direct", "--nocapture"])
                .env(CHILD, "1")
                .env("VICTORY_D3D12_WARP", "1")
                .status().unwrap();
            assert!(status.success());
            return;
        }
        // SAFETY: the isolated test owns the device, queues and fences, and
        // drains the test queue dependencies before releasing the objects.
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_err() || debug.is_none() {
                eprintln!("SKIPPED: D3D12 debug layer unavailable");
                return;
            }
            debug.unwrap().EnableDebugLayer();
            let Ok(warp) = warp_adapter() else {
                eprintln!("SKIPPED: WARP adapter unavailable");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                eprintln!("SKIPPED: WARP D3D12 feature level 12_0 unavailable");
                return;
            }
            let device = device.unwrap();
            let direct = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let startup: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let mut owner = Runtime::new(&device, direct, startup).unwrap();

            owner.queues[Engine::Compute as usize].Wait(&gate, 1).unwrap();
            let compute = owner.signal(Engine::Compute).unwrap();
            owner.record_flight(1, compute);
            owner.dependencies(Engine::Glue, &Dependencies { prior: Some(compute), ..Default::default() }).unwrap();
            assert_eq!(owner.waited[Engine::Glue as usize][Engine::Compute as usize], compute.value);
            let glue = owner.signal(Engine::Glue).unwrap();
            owner.textures.insert(17, glue);

            owner.dependencies(Engine::Direct, &Dependencies::default()).unwrap();
            let independent = owner.signal(Engine::Direct).unwrap();
            owner.record_flight(2, independent);
            assert!(wait_for(&owner.fences[0], independent.value));
            assert_eq!(owner.flights[&1].engine, Engine::Compute);
            assert_eq!(owner.flights[&2].engine, Engine::Direct);
            assert_eq!(owner.fences[1].GetCompletedValue(), 0);
            assert_eq!(owner.fences[Engine::Glue as usize].GetCompletedValue(), 0);
            assert_eq!(owner.completed_flights(), 0, "retired a flight past a blocked producer");
            let mut reaped = Vec::new();
            assert_eq!(owner.completion_through(2, &mut reaped).len(), 2);

            owner.dependencies(Engine::Direct, &Dependencies { textures: vec![17], ..Default::default() }).unwrap();
            assert_eq!(owner.waited[0][Engine::Glue as usize], glue.value);
            let dependent = owner.signal(Engine::Direct).unwrap();
            owner.record_flight(3, dependent);
            assert_eq!(owner.fences[0].GetCompletedValue(), independent.value);
            gate.Signal(1).unwrap();
            assert!(wait_for(&owner.fences[0], dependent.value));
            assert_eq!(owner.completed_flights(), 3);
            assert!(owner.completion_through(3, &mut reaped).is_empty());

            // An engine fence may be consumed on another auxiliary queue.
            // Verify that the consumer stays blocked while DIRECT progresses.
            let title: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let producer = &owner.queues[Engine::Compute1 as usize];
            producer.Wait(&gate, 2).unwrap();
            producer.Signal(&title, 17).unwrap();
            owner.dependencies(Engine::Compute2, &Dependencies {
                native_waits: vec![QueueWait::Fence(NativeWait { fence: title.clone(), value: 17 })],
                ..Default::default()
            }).unwrap();
            let consumer = owner.signal(Engine::Compute2).unwrap();
            let direct = owner.signal(Engine::Direct).unwrap();
            assert!(wait_for(&owner.fences[0], direct.value));
            assert_eq!(title.GetCompletedValue(), 0);
            assert_eq!(owner.fences[Engine::Compute2 as usize].GetCompletedValue(), 0);
            gate.Signal(2).unwrap();
            assert!(wait_for(&owner.fences[Engine::Compute2 as usize], consumer.value));
            assert_eq!(title.GetCompletedValue(), 17);
            assert!(device.GetDeviceRemovedReason().is_ok());
        }

        {
            let host = host().expect("WARP host device for the first engine packet");
            let commands = host.new_list().expect("DIRECT startup command list");
            commands.close();
            let lists = [Some(commands.list.cast::<ID3D12CommandList>().unwrap())];
            assert!(!running());
            let edges = || pandora_submitwork::Edges { cuts: &[], tiles: &[], pages: Vec::new() };
            crate::pandora_native_adapt::sync::enable_engine_labels();
            let own = Dependencies::collect(&[], false);
            assert!(!own.engine_packet);
            let before = pandora_submitwork::direct_execute_calls();
            let (first, first_direct) = {
                let _submission = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
                send(host, &lists, edges(), 1, &own, 0).unwrap()
            };
            assert!(first_direct);
            assert_eq!(pandora_submitwork::direct_execute_calls(), before + 1);

            // SAFETY: an independent fence owned by the synthetic engine packet.
            let title: ID3D12Fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
            let boundary = signal_title_fence(host, None, Some(first), vec![QueueWait::Packet(first)], &title, 4).unwrap();
            assert_eq!(boundary.engine, first.engine);
            assert_eq!(boundary.value, first.value + 1);
            assert_eq!(pandora_submitwork::direct_execute_calls(), before + 1);

            let commands_after = host.new_list().expect("DIRECT list after the engine signal");
            commands_after.close();
            let after = [Some(commands_after.list.cast::<ID3D12CommandList>().unwrap())];
            let deps = with_dependencies(Some(first), vec![QueueWait::Packet(boundary)], || {
                for_title(Some(0), None, || Dependencies::collect(&[], false))
            });
            assert!(deps.engine_packet);
            let (point, point_direct) = {
                let _submission = host.submitted.lock().unwrap_or_else(|e| e.into_inner());
                send(host, &after, edges(), 2, &deps, 0).unwrap()
            };
            assert!(point_direct);
            assert_eq!(pandora_submitwork::direct_execute_calls(), before + 2, "the engine edge keeps separate Executes");
            let ready = packet_completion(point);
            assert!(wait_for(&ready.fence, ready.value));
            // SAFETY: the distinct engine fence remains live through the following packet.
            assert_eq!(unsafe { title.GetCompletedValue() }, 4);
            assert_eq!(completed_flights(host), 2);
            assert!(completion(host, 1).is_none());
            assert!(completion(host, 2).is_none());
            let ready = packet_completion(point);
            assert!(wait_for(&ready.fence, ready.value));
        }
    }

    fn wait_for(fence: &ID3D12Fence, value: u64) -> bool {
        let start = Instant::now();
        while start.elapsed() < Duration::from_secs(5) {
            // SAFETY: live test fence with an enqueued producer.
            if fence_reached(unsafe { fence.GetCompletedValue() }, value) {
                return true;
            }
            std::thread::sleep(Duration::from_millis(1));
        }
        false
    }
}
