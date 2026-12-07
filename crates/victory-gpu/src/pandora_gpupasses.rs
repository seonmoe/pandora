//! Fence-backed GPU timestamps for `VICTORY_GPU_PASSES=1`. Like the card
//! meter, the command list resolves its own timestamps. The queue's fence
//! proves when those bytes are readable, even after a slow frame or reset.
//! Each recording owns its query ranges until both the list and its last
//! flight release them. The original arrays of submitted lists stay intact.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_UNKNOWN, DXGI_SAMPLE_DESC};
use windows::core::Interface;

const BLOCK: u32 = 64;
const QUERIES: u32 = BLOCK * 8192;
const WINDOW: Duration = Duration::from_secs(5);

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Work {
    Pipeline(&'static str, Arc<str>),
    RayTracing(&'static str, Arc<str>),
    AccelerationStructure(&'static str),
    Title(&'static str),
    Ours(&'static str),
    Command { title: bool, kind: Command, name: &'static str },
    Other,
}

#[derive(Clone, Copy, Debug, Eq, Hash, PartialEq)]
pub(crate) enum Command {
    LegacyBarrier,
    EnhancedBarrier,
    Copy,
    Clear,
    Resolve,
    Sync,
}

pub(crate) fn on() -> bool {
    // Recording and submission must agree for the lifetime of a list.
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| crate::asked_for!("VICTORY_GPU_PASSES"))
}

fn rt_only() -> bool {
    // Keep the span policy fixed for the lifetime of timed lists.
    static RT_ONLY: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *RT_ONLY.get_or_init(|| crate::asked_for!("VICTORY_GPU_PASSES_RT_ONLY"))
}

pub(crate) fn commands() -> bool {
    on() && !rt_only()
}

struct Storage {
    heap: ID3D12QueryHeap,
    back: ID3D12Resource,
    mapped: usize,
    free: Mutex<Vec<u32>>,
}

impl Storage {
    fn new(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE) -> windows::core::Result<Self> {
        let mut heap = None;
        let mut back: Option<ID3D12Resource> = None;
        let mut mapped = std::ptr::null_mut();
        // SAFETY: all objects are ours, and the query type matches the list type.
        unsafe {
            let ty = match kind {
                D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE => D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
                D3D12_COMMAND_LIST_TYPE_COPY => D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP,
                _ => return Err(windows::core::Error::empty()),
            };
            device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: ty, Count: QUERIES, NodeMask: 0 }, &mut heap)?;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: D3D12_HEAP_TYPE_READBACK,
                    CreationNodeMask: 1,
                    VisibleNodeMask: 1,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
                    Width: u64::from(QUERIES) * 8,
                    Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                    SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                    Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
                    ..Default::default()
                },
                D3D12_RESOURCE_STATE_COPY_DEST, None, &mut back,
            )?;
            let back = back.ok_or_else(windows::core::Error::empty)?;
            back.Map(0, None, Some(&mut mapped))?;
            let heap = heap.ok_or_else(windows::core::Error::empty)?;
            if mapped.is_null() {
                return Err(windows::core::Error::empty());
            }
            Ok(Self { heap, back, mapped: mapped as usize, free: Mutex::new((0..QUERIES).step_by(BLOCK as usize).rev().collect()) })
        }
    }

    fn block(self: &Arc<Self>) -> Option<Block> {
        let first = held(&self.free).pop()?;
        Some(Block { store: self.clone(), first, used: 0 })
    }
}

fn held<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

struct Block {
    store: Arc<Storage>,
    first: u32,
    used: u32,
}

impl Drop for Block {
    fn drop(&mut self) {
        held(&self.store.free).push(self.first);
    }
}

struct Recording {
    blocks: Vec<Block>,
    work: Vec<(Work, Option<Arc<str>>)>,
    instances: Vec<(usize, u32)>,
    targets: Option<Arc<str>>,
    target_set: u32,
    // Keep room for the final timestamp. If the pool runs out, the rest of
    // the list is a single unclassified span, and coverage reports the loss.
    truncated: bool,
    reusable: bool,
    generation: AtomicU64,
}

impl Recording {
    fn new(block: Block, reusable: bool) -> Self {
        Self {
            blocks: vec![block], work: Vec::new(), instances: Vec::new(), targets: None, target_set: 0,
            truncated: false, reusable, generation: AtomicU64::new(0),
        }
    }

    fn stamp(&mut self, list: &ID3D12GraphicsCommandList) {
        let Some(block) = self.blocks.last_mut() else { return };
        // SAFETY: each used slot belongs exclusively to this recording, and
        // the list is open.
        unsafe { list.EndQuery(&block.store.heap, D3D12_QUERY_TYPE_TIMESTAMP, block.first + block.used) };
        block.used += 1;
    }

    fn mark(&mut self, list: &ID3D12GraphicsCommandList, work: Work, split: bool) {
        let (work, split) = if rt_only() && !matches!(&work,
            Work::AccelerationStructure(_) | Work::RayTracing(..)
            | Work::Ours("AS placement activation" | "AS publication barriers" | "AS compacted size readback"
                | "BLAS index conversion" | "BLAS vertex conversion"))
        {
            // Adjacent ordinary draws keep one query interval. This
            // avoids adding a GPU timestamp between each draw while the
            // RT pass counts and queue spans stay individually measured.
            (Work::Other, false)
        } else {
            (work, split)
        };
        let split = split || matches!(work, Work::RayTracing(..));
        if self.truncated || (!split && self.work.last().is_some_and(|(previous, _)| *previous == work)) {
            return;
        }
        let Some(block) = self.blocks.last() else { return };
        if block.used == BLOCK - 1 {
            let Some(next) = block.store.block() else {
                self.truncated = true;
                if let Some(last) = self.work.last_mut() {
                    *last = (Work::Other, None);
                }
                return;
            };
            self.blocks.push(next);
        }
        self.stamp(list);
        let targets = match work {
            Work::Pipeline("graphics", _) => self.targets.clone(),
            _ => None,
        };
        self.work.push((work, targets));
    }

    fn finish(&mut self, list: &ID3D12GraphicsCommandList) {
        self.stamp(list);
        for b in &self.blocks {
            // SAFETY: every resolved index has a timestamp in this list.
            unsafe {
                list.ResolveQueryData(
                    &b.store.heap, D3D12_QUERY_TYPE_TIMESTAMP, b.first, b.used,
                    &b.store.back, u64::from(b.first) * 8,
                );
            }
        }
    }

    /// Only called after the execution fence has passed and while new sends
    /// and re-executions are excluded by the profiler lock.
    fn stamps(&self) -> impl Iterator<Item = u64> + '_ {
        self.blocks.iter().flat_map(|b| (b.first..b.first + b.used).map(|i| {
            // SAFETY: this recording owns the mapped range and its latest
            // resolve completed. Other recordings write to disjoint ranges.
            unsafe { (b.store.mapped as *const u64).add(i as usize).read_volatile() }
        }))
    }
}

struct Batch {
    fence: u64,
    window: u64,
    lists: Vec<(Arc<Recording>, u64)>,
    unmeasured: usize,
    connected: bool,
    preceded_by_wait: bool,
    enqueue: Option<u64>,
}

struct Queue {
    // Keep its identity from being recycled while it has a report.
    _queue: ID3D12CommandQueue,
    send: Arc<Mutex<()>>,
    fence: ID3D12Fence,
    kind: i32,
    frequency: u64,
    id: usize,
    sent: u64,
    pending: VecDeque<Batch>,
    previous_complete_capture: bool,
    pending_wait: bool,
    last_end: u64,
    calibration: Option<(u64, u64, u64)>,
    disabled: bool,
}

impl Queue {
    fn new(queue: &ID3D12CommandQueue, id: usize) -> windows::core::Result<Self> {
        // SAFETY: plain queries and creation of a profiler-owned fence.
        unsafe {
            let frequency = queue.GetTimestampFrequency()?;
            if frequency == 0 {
                return Err(windows::core::Error::empty());
            }
            let mut device: Option<ID3D12Device> = None;
            queue.GetDevice(&mut device)?;
            let device = device.ok_or_else(windows::core::Error::empty)?;
            let (mut gpu, mut cpu, mut rate) = (0, 0, 0);
            use windows_sys::Win32::System::Performance::QueryPerformanceFrequency;
            let calibration = (QueryPerformanceFrequency(&mut rate) != 0 && rate > 0
                && queue.GetClockCalibration(&mut gpu, &mut cpu).is_ok()).then_some((gpu, cpu, rate as u64));
            Ok(Self {
                _queue: queue.clone(), send: Arc::default(), fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                kind: queue.GetDesc().Type.0, frequency, id, sent: 0,
                pending: VecDeque::new(), previous_complete_capture: false, pending_wait: false, last_end: 0,
                calibration, disabled: false,
            })
        }
    }

    fn enqueue_tick(&self, completed: u64) -> Option<u64> {
        if completed < self.sent || completed == u64::MAX {
            return None;
        }
        let (gpu, cpu, rate) = self.calibration?;
        let now = crate::timeline::ticks();
        let tick = i128::from(gpu) + (i128::from(now) - i128::from(cpu)) * i128::from(self.frequency) / i128::from(rate);
        u64::try_from(tick).ok()
    }
}

type TargetTimes = HashMap<(Arc<str>, Arc<str>), (u64, u64)>;

#[derive(Default)]
struct Totals {
    work: HashMap<Work, (u64, u64)>,
    instances: HashMap<&'static str, u64>,
    targets: TargetTimes,
    busy: u64,
    gaps: u64,
    wait_gaps: u64,
    queue_waits: u64,
    draw_gaps: u64,
    late_enqueue: u64,
    batches: u64,
    measured: usize,
    unmeasured: usize,
    queue_ops: u64,
    overwritten: usize,
    truncated: usize,
    queue_type: i32,
    frequency: u64,
    qpc_frequency: u64,
    qpc_intervals: Vec<(u64, u64)>,
}

impl Totals {
    fn add(&mut self, batch: Batch, last_end: &mut u64, calibration: Option<(u64, u64, u64)>) {
        self.batches += 1;
        self.unmeasured += batch.unmeasured;
        let mut intervals = Vec::with_capacity(batch.lists.len());
        let mut covered = batch.unmeasured == 0;
        for (capture, generation) in batch.lists {
            if capture.generation.load(Relaxed) != generation {
                self.overwritten += 1;
                covered = false;
                continue;
            }
            let mut stamps = capture.stamps();
            let Some(first) = stamps.next().filter(|&t| t != 0) else {
                self.unmeasured += 1;
                covered = false;
                continue;
            };
            let mut prev = first;
            let mut instances = capture.instances.iter().peekable();
            for (span, (end, (work, targets))) in stamps.zip(&capture.work).enumerate() {
                if end >= prev {
                    let elapsed = end - prev;
                    let row = self.work.entry(work.clone()).or_default();
                    row.0 += elapsed;
                    row.1 += 1;
                    if *work == Work::Other && between_draws(&capture.work, span) {
                        self.draw_gaps += elapsed;
                    }
                    if instances.peek().is_some_and(|(index, _)| *index == span) {
                        if let Some((_, count)) = instances.next() && let Work::AccelerationStructure(pass) = work {
                            *self.instances.entry(pass).or_default() += u64::from(*count);
                        }
                    }
                    if let (Work::Pipeline(_, hash), Some(targets)) = (work, targets) {
                        let row = self.targets.entry((targets.clone(), hash.clone())).or_default();
                        row.0 += elapsed;
                        row.1 += 1;
                    }
                    prev = end;
                }
            }
            self.truncated += usize::from(capture.truncated);
            self.measured += 1;
            intervals.push((first, prev));
        }
        if matches!(D3D12_COMMAND_LIST_TYPE(self.queue_type), D3D12_COMMAND_LIST_TYPE_DIRECT | D3D12_COMMAND_LIST_TYPE_COMPUTE)
            && let Some((gpu, cpu, rate)) = calibration
        {
            let qpc = |tick| {
                u64::try_from(i128::from(cpu) + (i128::from(tick) - i128::from(gpu)) * i128::from(rate)
                    / i128::from(self.frequency)).ok()
            };
            self.qpc_frequency = rate;
            self.qpc_intervals.extend(intervals.iter().filter_map(|&(a, b)| Some((qpc(a)?, qpc(b)?))));
        }
        intervals.sort_unstable();
        let mut end = 0;
        for (start, stop) in intervals {
            if end == 0 && *last_end != 0 && covered && batch.connected {
                let gap = start.saturating_sub(*last_end);
                self.gaps += gap;
                if batch.preceded_by_wait {
                    self.wait_gaps += gap;
                }
                if let Some(enqueue) = batch.enqueue {
                    self.late_enqueue += enqueue.saturating_sub(*last_end).min(gap);
                }
            }
            self.busy += stop.saturating_sub(start.max(end));
            end = end.max(stop);
        }
        *last_end = if covered { end } else { 0 };
    }
}

fn between_draws(work: &[(Work, Option<Arc<str>>)], span: usize) -> bool {
    let Some(previous) = span.checked_sub(1).and_then(|i| work.get(i)) else { return false };
    matches!(&previous.0, Work::Pipeline("graphics", _))
        && work.get(span + 1) == Some(previous)
}

#[derive(Default)]
struct Breakdown {
    title: u64,
    ours: u64,
    pipeline: u64,
    legacy: u64,
    enhanced: u64,
    copy: u64,
    clear: u64,
    resolve: u64,
    sync: u64,
}

impl Breakdown {
    fn add(&mut self, work: &Work, ticks: u64) {
        match work {
            Work::Title(_) | Work::Pipeline(..) | Work::RayTracing(..) | Work::AccelerationStructure(_)
            | Work::Command { title: true, .. } => self.title += ticks,
            Work::Ours(_) | Work::Command { title: false, .. } => self.ours += ticks,
            Work::Other => {}
        }
        let total = match work {
            Work::Pipeline(..) | Work::RayTracing(..) | Work::AccelerationStructure(_) => &mut self.pipeline,
            Work::Command { kind: Command::LegacyBarrier, .. } => &mut self.legacy,
            Work::Command { kind: Command::EnhancedBarrier, .. } => &mut self.enhanced,
            Work::Command { kind: Command::Copy, .. } => &mut self.copy,
            Work::Command { kind: Command::Clear, .. } => &mut self.clear,
            Work::Command { kind: Command::Resolve, .. } => &mut self.resolve,
            Work::Command { kind: Command::Sync, .. } => &mut self.sync,
            _ => return,
        };
        *total += ticks;
    }
}

#[derive(Default)]
struct Report {
    frames: u64,
    pending: usize,
    queues: HashMap<usize, Totals>,
    start_qpc: u64,
    end_qpc: u64,
}

impl Report {
    fn for_queue(&mut self, q: &Queue) -> &mut Totals {
        self.queues.entry(q.id).or_insert_with(|| Totals {
            queue_type: q.kind, frequency: q.frequency, ..Totals::default()
        })
    }

    fn log(self) {
        if self.frames == 0 {
            return;
        }
        let mut reports: Vec<_> = self.queues.into_iter().collect();
        reports.sort_by_key(|(id, _)| *id);
        log_overlap(&reports, self.frames);
        for (id, totals) in reports {
            let ms = |ticks| ticks as f64 * 1000.0 / totals.frequency as f64 / self.frames as f64;
            let mut time = Breakdown::default();
            for (work, &(ticks, _)) in &totals.work {
                time.add(work, ticks);
            }
            let other = totals.work.get(&Work::Other).map_or(0, |row| row.0);
            let kind = match D3D12_COMMAND_LIST_TYPE(totals.queue_type) {
                D3D12_COMMAND_LIST_TYPE_DIRECT => "direct",
                D3D12_COMMAND_LIST_TYPE_COMPUTE => "compute",
                D3D12_COMMAND_LIST_TYPE_COPY => "copy",
                _ => "other",
            };
            tracing::info!(
                queue = id, kind, frames = self.frames, start_qpc = self.start_qpc, end_qpc = self.end_qpc,
                batches = totals.batches, measured_lists = totals.measured,
                unmeasured_lists = totals.unmeasured, unmeasured_queue_ops = totals.queue_ops,
                overwritten_lists = totals.overwritten, truncated_lists = totals.truncated,
                title_ms = ms(time.title), ours_ms = ms(time.ours), unattributed_ms = ms(other), list_union_ms = ms(totals.busy),
                queue_gap_ms = ms(totals.gaps), late_enqueue_ms = ms(totals.late_enqueue),
                "GPU passes per presented frame (5 s submission window)"
            );
            let mut ranked: Vec<_> = totals.work.into_iter().collect();
            ranked.sort_by(|(ka, a), (kb, b)| b.0.cmp(&a.0).then_with(|| label(ka).cmp(&label(kb))));
            // The longest passes can crowd a low-cost dispatch out of the report.
            // Watching a shader hash preserves its timing without adding queries.
            let watch = std::env::var("VICTORY_GPU_PASSES_WATCH").unwrap_or_default();
            let watched = watch.split(',').map(str::trim).filter(|hash| {
                hash.len() == 16 && hash.bytes().all(|b| b.is_ascii_hexdigit())
            }).collect::<Vec<_>>();
            let mut pipelines = 0;
            let mut printed_pipeline_ticks = 0;
            for (work, (ticks, groups)) in ranked {
                let (owner, pass, hashes) = label(&work);
                if let Work::Pipeline(..) = work {
                    pipelines += 1;
                    if pipelines > 30 && !hashes.split(',').any(|stage| {
                        stage.split_once('=').is_some_and(|(_, hash)| {
                            watched.iter().any(|wanted| wanted.eq_ignore_ascii_case(hash))
                        })
                    }) {
                        continue;
                    }
                }
                if matches!(work, Work::Pipeline(..) | Work::RayTracing(..) | Work::AccelerationStructure(_)) {
                    printed_pipeline_ticks += ticks;
                }
                if work != Work::Other {
                    let instances = totals.instances.get(pass).copied();
                    tracing::info!(queue = id, owner, pass, shaders = hashes, ms_per_frame = ms(ticks), groups, instances, "GPU pass");
                }
            }
            if !rt_only() {
                tracing::info!(
                    queue = id, frames = self.frames, pipeline_ms = ms(time.pipeline),
                    omitted_pipeline_ms = ms(time.pipeline - printed_pipeline_ticks),
                    legacy_barrier_ms = ms(time.legacy), enhanced_barrier_ms = ms(time.enhanced),
                    clear_ms = ms(time.clear), copy_ms = ms(time.copy), resolve_ms = ms(time.resolve),
                    list_sync_ms = ms(time.sync), same_pass_draw_gap_ms = ms(totals.draw_gaps),
                    remaining_gap_ms = ms(other - totals.draw_gaps), queue_waits = totals.queue_waits,
                    queue_gap_with_wait_ms = ms(totals.wait_gaps), "GPU command breakdown"
                );
            }
            let mut targets: Vec<_> = totals.targets.into_iter().collect();
            targets.sort_by(|(ka, a), (kb, b)| b.0.cmp(&a.0).then_with(|| ka.cmp(kb)));
            for ((targets, hashes), (ticks, groups)) in targets.into_iter().take(30) {
                tracing::info!(
                    queue = id, targets = %targets, shaders = %hashes, ms_per_frame = ms(ticks), groups,
                    "GPU render-target pass"
                );
            }
        }
    }
}

fn union_ticks(intervals: &mut [(u64, u64)]) -> u64 {
    intervals.sort_unstable();
    let mut end = 0;
    let mut sum = 0;
    for &(start, stop) in intervals.iter() {
        sum += stop.saturating_sub(start.max(end));
        end = end.max(stop);
    }
    sum
}

fn log_overlap(reports: &[(usize, Totals)], frames: u64) {
    let kind = |kind| reports.iter().filter(move |(_, t)| t.queue_type == kind)
        .flat_map(|(_, t)| t.qpc_intervals.iter().copied()).collect::<Vec<_>>();
    let mut direct = kind(D3D12_COMMAND_LIST_TYPE_DIRECT.0);
    let mut compute = kind(D3D12_COMMAND_LIST_TYPE_COMPUTE.0);
    if direct.is_empty() || compute.is_empty() {
        return;
    }
    let Some(rate) = reports.iter().find_map(|(_, t)| (t.qpc_frequency != 0).then_some(t.qpc_frequency)) else { return };
    let direct_ticks = union_ticks(&mut direct);
    let compute_ticks = union_ticks(&mut compute);
    direct.extend(compute);
    let either_ticks = union_ticks(&mut direct);
    let ms = |ticks| ticks as f64 * 1000.0 / rate as f64 / frames as f64;
    tracing::info!(
        frames, direct_ms = ms(direct_ticks), compute_ms = ms(compute_ticks),
        combined_union_ms = ms(either_ticks), overlap_ms = ms((direct_ticks + compute_ticks).saturating_sub(either_ticks)),
        "GPU passes DIRECT and COMPUTE overlap per presented frame"
    );
}

fn label(work: &Work) -> (&str, &str, &str) {
    match work {
        Work::Pipeline(pass, key) | Work::RayTracing(pass, key) => ("title", pass, key),
        Work::Title(pass) | Work::AccelerationStructure(pass) => ("title", pass, ""),
        Work::Ours(pass) => ("ours", pass, ""),
        Work::Command { title, name, .. } => (if *title { "title" } else { "ours" }, name, ""),
        Work::Other => ("unattributed", "", ""),
    }
}

#[derive(Default)]
struct Profiler {
    stores: HashMap<(usize, i32), Option<(ID3D12Device, Arc<Storage>)>>,
    open: HashMap<usize, Recording>,
    closed: HashMap<usize, Arc<Recording>>,
    queues: HashMap<usize, Option<Queue>>,
    windows: VecDeque<Report>,
    first: u64,
    since: Option<Instant>,
}

impl Profiler {
    fn window(&mut self) -> u64 {
        let now = Instant::now();
        if self.since.is_none_or(|since| now.duration_since(since) >= WINDOW) {
            self.since = Some(now);
            let start_qpc = crate::timeline::ticks();
            if let Some(previous) = self.windows.back_mut() {
                previous.end_qpc = start_qpc;
            }
            self.windows.push_back(Report { start_qpc, ..Report::default() });
        }
        self.first + self.windows.len() as u64 - 1
    }

    fn collect(&mut self) {
        for q in self.queues.values_mut().flatten() {
            // SAFETY: a nonblocking query of a fence this profiler owns.
            let complete = unsafe { q.fence.GetCompletedValue() };
            while q.pending.front().is_some_and(|b| complete >= b.fence) {
                let Some(batch) = q.pending.pop_front() else { break };
                let report = &mut self.windows[(batch.window - self.first) as usize];
                report.pending -= 1;
                let totals = report.for_queue(q);
                if complete != u64::MAX {
                    totals.add(batch, &mut q.last_end, q.calibration);
                } else {
                    totals.unmeasured += batch.lists.len() + batch.unmeasured;
                }
            }
        }
    }

    fn reports(&mut self) -> Vec<Report> {
        let mut reports = Vec::new();
        while self.windows.len() > 1 && self.windows.front().is_some_and(|r| r.pending == 0) {
            if let Some(done) = self.windows.pop_front() {
                self.first += 1;
                reports.push(done);
            }
        }
        reports
    }
}

static PROFILER: std::sync::LazyLock<Mutex<Profiler>> = std::sync::LazyLock::new(Mutex::default);

pub(crate) fn begin(list: &ID3D12GraphicsCommandList, work: Work, reusable: bool) {
    let mut p = held(&PROFILER);
    // SAFETY: plain getters on a live D3D12 object.
    let (device, kind) = unsafe {
        let mut device: Option<ID3D12Device> = None;
        if list.GetDevice(&mut device).is_err() { return; }
        let Some(device) = device else { return };
        (device, list.GetType())
    };
    let slot = p.stores.entry((device.as_raw() as usize, kind.0)).or_insert_with(|| {
        Storage::new(&device, kind).inspect_err(|e| {
            tracing::warn!(list_type = kind.0, error = %e, "GPU passes could not allocate timestamp queries for this list type");
        }).ok().map(|storage| (device, Arc::new(storage)))
    });
    let Some(block) = slot.as_ref().and_then(|(_, s)| s.block()) else { return };
    let mut capture = Recording::new(block, reusable);
    capture.mark(list, work, false);
    p.open.insert(list.as_raw() as usize, capture);
}

pub(crate) fn mark(list: &ID3D12GraphicsCommandList, work: Work, split: bool) {
    if let Some(capture) = held(&PROFILER).open.get_mut(&(list.as_raw() as usize)) {
        capture.mark(list, work, split);
    }
}

/// Classify a driver batch without changing its grouping. A mixed batch
/// has one interval because its individual transitions can run together.
pub(crate) fn legacy_barriers(list: &ID3D12GraphicsCommandList, barriers: &[D3D12_RESOURCE_BARRIER], title: bool) {
    let classify = |barrier: &D3D12_RESOURCE_BARRIER| match barrier.Type {
        D3D12_RESOURCE_BARRIER_TYPE_TRANSITION if barrier.Flags == D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY => "legacy split begin",
        D3D12_RESOURCE_BARRIER_TYPE_TRANSITION if barrier.Flags == D3D12_RESOURCE_BARRIER_FLAG_END_ONLY => "legacy split end",
        D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => "legacy transitions",
        D3D12_RESOURCE_BARRIER_TYPE_ALIASING => "legacy aliasing",
        D3D12_RESOURCE_BARRIER_TYPE_UAV => {
            // SAFETY: the barrier's type selected the union member.
            if unsafe { &barrier.Anonymous.UAV }.pResource.is_none() { "legacy global UAV" } else { "legacy resource UAV" }
        }
        _ => "legacy unknown barrier type",
    };
    let Some(first) = barriers.first().map(classify) else { return };
    let name = if barriers.iter().skip(1).all(|barrier| classify(barrier) == first) { first } else { "legacy mixed barriers" };
    mark(list, Work::Command { title, kind: Command::LegacyBarrier, name }, false);
}

/// # Safety
/// The group arrays satisfy the requirements of the recorded Barrier call.
pub(crate) unsafe fn enhanced_barriers(list: &ID3D12GraphicsCommandList, groups: &[D3D12_BARRIER_GROUP], title: bool) {
    let Some(first) = groups.first().map(|group| group.Type) else { return };
    let all = |before: D3D12_BARRIER_SYNC, after: D3D12_BARRIER_SYNC| {
        (before.0 | after.0) & D3D12_BARRIER_SYNC_ALL.0 != 0
    };
    let name = if groups.iter().all(|group| group.Type == first) {
        match first {
            D3D12_BARRIER_TYPE_GLOBAL => {
                let full = groups.iter().filter(|group| group.NumBarriers > 0).any(|group| {
                    // SAFETY: this is a nonempty GLOBAL group from the caller.
                    let barriers = unsafe { std::slice::from_raw_parts(group.Anonymous.pGlobalBarriers, group.NumBarriers as usize) };
                    barriers.iter().any(|barrier| all(barrier.SyncBefore, barrier.SyncAfter))
                });
                if full { "enhanced global barriers with ALL sync" } else { "enhanced global barriers" }
            }
            D3D12_BARRIER_TYPE_BUFFER => {
                let full = groups.iter().filter(|group| group.NumBarriers > 0).any(|group| {
                    // SAFETY: this is a nonempty BUFFER group from the caller.
                    let barriers = unsafe { std::slice::from_raw_parts(group.Anonymous.pBufferBarriers, group.NumBarriers as usize) };
                    barriers.iter().any(|barrier| all(barrier.SyncBefore, barrier.SyncAfter))
                });
                if full { "enhanced buffer barriers with ALL sync" } else { "enhanced buffer barriers" }
            }
            D3D12_BARRIER_TYPE_TEXTURE => "enhanced texture barriers",
            _ => "enhanced unknown barrier type",
        }
    } else {
        "enhanced mixed barriers"
    };
    mark(list, Work::Command { title, kind: Command::EnhancedBarrier, name }, false);
}

pub(crate) fn acceleration_structure(list: &ID3D12GraphicsCommandList, pass: &'static str, instances: u32) {
    if let Some(capture) = held(&PROFILER).open.get_mut(&(list.as_raw() as usize)) {
        let span = capture.work.len();
        capture.mark(list, Work::AccelerationStructure(pass), true);
        if instances != 0 && capture.work.len() > span {
            capture.instances.push((span, instances));
        }
    }
}

/// Render-target changes split adjacent graphics work even when it uses the
/// same shaders. Log layout and set ordinal so rotated swap/frame resources
/// with the same attachments still aggregate together.
pub(crate) fn targets<'a>(
    list: &ID3D12GraphicsCommandList,
    colour: impl Iterator<Item = (Option<&'a ID3D12Resource>, Option<DXGI_FORMAT>)>,
    depth: Option<(&ID3D12Resource, Option<DXGI_FORMAT>)>,
) {
    if rt_only() { return; }
    use std::fmt::Write as _;
    let mut p = held(&PROFILER);
    let Some(capture) = p.open.get_mut(&(list.as_raw() as usize)) else { return };
    capture.mark(list, Work::Other, false);
    capture.target_set += 1;
    let mut name = format!("set {}", capture.target_set);
    for (prefix, texture, format) in colour.map(|(texture, format)| ("RT", texture, format))
        .chain(depth.map(|(texture, format)| ("DS", Some(texture), format)))
    {
        if let Some(texture) = texture {
            // SAFETY: the attachment is live and GetDesc reads its metadata.
            let desc = unsafe { texture.GetDesc() };
            let format = format.filter(|&format| format != DXGI_FORMAT_UNKNOWN).unwrap_or(desc.Format);
            let _ = write!(name, " {prefix}:{}@{}x{}x{}", format.0, desc.Width, desc.Height, desc.SampleDesc.Count);
        } else {
            let _ = write!(name, " {prefix}:empty");
        }
    }
    capture.targets = Some(name.into());
}

pub(crate) fn forget(list: &ID3D12GraphicsCommandList) {
    let mut p = held(&PROFILER);
    p.open.remove(&(list.as_raw() as usize));
    if let Ok(base) = list.cast::<ID3D12CommandList>() {
        p.closed.remove(&(base.as_raw() as usize));
    }
}

pub(crate) unsafe fn close(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    if on() {
        // SAFETY: the caller owns this open list.
        return unsafe { close_measured(list) };
    }
    // SAFETY: the caller owns this open list.
    unsafe { list.Close() }
}

unsafe fn close_measured(list: &ID3D12GraphicsCommandList) -> windows::core::Result<()> {
    let capture = held(&PROFILER).open.remove(&(list.as_raw() as usize));
    let capture = capture.map(|mut c| { c.finish(list); c });
    // SAFETY: the caller owns this open list.
    unsafe { list.Close()? };
    if let Some(capture) = capture && let Ok(base) = list.cast::<ID3D12CommandList>() {
        held(&PROFILER).closed.insert(base.as_raw() as usize, Arc::new(capture));
    }
    Ok(())
}

pub(crate) unsafe fn execute(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    if !on() {
        // SAFETY: the caller owns this submission.
        unsafe { queue.ExecuteCommandLists(lists) };
        return;
    }
    // SAFETY: the caller owns this submission.
    unsafe { execute_measured(queue, lists) };
}

unsafe fn execute_measured(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>]) {
    let key = queue.as_raw() as usize;
    let send = {
        let mut p = held(&PROFILER);
        if !p.queues.contains_key(&key) && !lists.iter().flatten().any(|list| p.closed.contains_key(&(list.as_raw() as usize))) {
            drop(p);
            // SAFETY: the caller supplies the same closed lists. This queue
            // has no timestamp resolves to keep alive or gap to account for.
            unsafe { queue.ExecuteCommandLists(lists) };
            return;
        }
        let next_id = p.queues.len();
        p.queues.entry(key).or_insert_with(|| Queue::new(queue, next_id).inspect_err(|e| {
            tracing::warn!(error = %e, "GPU passes could not initialise a queue");
        }).ok()).as_ref().map(|q| q.send.clone())
    };
    // Keep each Execute/Signal pair in order on this queue. Recording
    // threads and sends on other queues can proceed during the driver calls.
    let _sending = send.as_ref().map(|send| held(send));
    let mut p = held(&PROFILER);
    if lists.iter().flatten().any(|list| p.closed.get(&(list.as_raw() as usize))
        .is_some_and(|c| c.generation.load(Relaxed) != 0))
    {
        // A legal re-execution follows completion of the previous resolve.
        // Collect it now before the same readback range can be overwritten.
        p.collect();
    }
    let mut captures = Vec::new();
    for list in lists.iter().flatten() {
        let key = list.as_raw() as usize;
        if let Some(c) = p.closed.get(&key) {
            let c = if c.reusable { c.clone() } else if let Some(c) = p.closed.remove(&key) { c } else { continue };
            let generation = c.generation.fetch_add(1, Relaxed) + 1;
            captures.push((c, generation));
        }
    }
    let window = p.window();
    let i = (window - p.first) as usize;
    let unmeasured = lists.len() - captures.len();
    let Profiler { queues, windows, .. } = &mut *p;
    let report = &mut windows[i];
    let mut signal = None;
    if let Some(q) = queues.get_mut(&key).and_then(Option::as_mut) {
        let preceded_by_wait = std::mem::take(&mut q.pending_wait);
        if q.disabled || captures.is_empty() {
            report.for_queue(q).unmeasured += lists.len();
            q.previous_complete_capture = false;
        } else {
            // SAFETY: reading our fence and sampling QPC never waits for GPU work.
            let complete = unsafe { q.fence.GetCompletedValue() };
            let enqueue = q.enqueue_tick(complete);
            let connected = q.previous_complete_capture;
            q.previous_complete_capture = unmeasured == 0;
            q.sent += 1;
            q.pending.push_back(Batch {
                fence: q.sent, window, lists: std::mem::take(&mut captures), unmeasured, connected, preceded_by_wait, enqueue,
            });
            report.pending += 1;
            signal = Some((q.fence.clone(), q.sent));
        }
    }
    drop(p);
    // SAFETY: same closed lists, in the same order as supplied by the caller.
    unsafe { queue.ExecuteCommandLists(lists) };
    // SAFETY: the profiler's signal follows the submitted lists on this queue.
    if let Some((fence, value)) = signal && let Err(e) = unsafe { queue.Signal(&fence, value) } {
        let mut p = held(&PROFILER);
        let Profiler { queues, windows, first, .. } = &mut *p;
        if let Some(q) = queues.get_mut(&key).and_then(Option::as_mut) {
            tracing::warn!(error = %e, queue = q.id, "GPU passes signal failed, retaining in-flight query ranges");
            q.disabled = true;
            if q.pending.back().is_some_and(|b| b.fence == value)
                && let Some(lost) = q.pending.pop_back()
            {
                let report = &mut windows[(lost.window - *first) as usize];
                report.pending -= 1;
                report.for_queue(q).unmeasured += lost.lists.len() + lost.unmeasured;
                captures = lost.lists;
            }
        }
    }
    // No fence is available. Query commands already recorded must retain
    // their storage even in this diagnostic failure path.
    for (capture, _) in captures { std::mem::forget(capture); }
}

pub(crate) fn tile_mapping(queue: &ID3D12CommandQueue) {
    if on() {
        let key = queue.as_raw() as usize;
        let mut p = held(&PROFILER);
        if p.queues.get(&key).is_some_and(Option::is_some) {
            let i = (p.window() - p.first) as usize;
            let Profiler { queues, windows, .. } = &mut *p;
            if let Some(q) = queues.get_mut(&key).and_then(Option::as_mut) {
                q.previous_complete_capture = false;
                windows[i].for_queue(q).queue_ops += 1;
            }
        }
    }
}

/// The console's value waits split the recording. Keep their queue edges
/// visible using the surrounding measured timestamps. This interval also
/// includes submission delay and any gap between those timestamps.
pub(crate) fn queue_wait(queue: &ID3D12CommandQueue) {
    let key = queue.as_raw() as usize;
    let mut p = held(&PROFILER);
    if p.queues.get(&key).is_some_and(Option::is_some) {
        let i = (p.window() - p.first) as usize;
        let Profiler { queues, windows, .. } = &mut *p;
        if let Some(q) = queues.get_mut(&key).and_then(Option::as_mut) {
            q.pending_wait = true;
            windows[i].for_queue(q).queue_waits += 1;
        }
    }
}

pub(crate) fn presented() {
    if on() {
        let reports = {
            let mut p = held(&PROFILER);
            let i = (p.window() - p.first) as usize;
            p.windows[i].frames += 1;
            p.collect();
            p.reports()
        };
        for report in reports {
            report.log();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;

    #[test]
    fn draw_gap_requires_the_same_pipeline_and_targets_on_both_sides() {
        let draw = Work::Pipeline("graphics", Arc::from("a"));
        let first = (draw.clone(), Some(Arc::from("set 1")));
        let second = (draw, Some(Arc::from("set 2")));
        let gap = (Work::Other, None);
        assert!(between_draws(&[first.clone(), gap.clone(), first.clone()], 1));
        assert!(!between_draws(&[first.clone(), gap.clone(), second], 1));
        assert!(!between_draws(&[first.clone(), gap.clone()], 1));
        assert!(!between_draws(&[gap, first], 0));
    }

    #[test]
    fn async_compute_overlap_counts_intersection_of_queue_unions() {
        let mut direct = [(0, 4), (3, 5), (10, 15)];
        let mut compute = [(2, 8), (12, 16)];
        let direct_ticks = union_ticks(&mut direct);
        let compute_ticks = union_ticks(&mut compute);
        let combined = union_ticks(&mut [direct[0], direct[1], direct[2], compute[0], compute[1]]);
        assert_eq!((direct_ticks, compute_ticks, combined), (10, 10, 14));
        assert_eq!(direct_ticks + compute_ticks - combined, 6);
    }

    #[test]
    fn timestamp_readback_skips_a_blocked_queue_and_resolves_after_its_fence() {
        let Ok(adapter) = crate::host::warp_adapter() else {
            eprintln!("WARP unavailable");
            return;
        };
        // SAFETY: synthetic D3D12 objects, independent of the title host.
        let (device, queue, _allocator, list, gate) = unsafe {
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                eprintln!("WARP D3D12 unavailable");
                return;
            }
            let device = device.unwrap();
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
            let list: ID3D12GraphicsCommandList =
                device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
            let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Wait(&gate, 1).unwrap();
            (device, queue, allocator, list, gate)
        };
        let title = Work::Title("synthetic title");
        let ours = Work::Ours("synthetic helper");
        begin(&list, title.clone(), true);
        for i in 0..BLOCK {
            mark(&list, if i % 2 == 0 { ours.clone() } else { title.clone() }, false);
        }
        // SAFETY: the list is still open, and the objects are kept alive.
        unsafe { close_measured(&list).unwrap() };
        let id = queue.as_raw() as usize;
        let sent_queue = queue.clone();
        let base = list.cast::<ID3D12CommandList>().unwrap();
        let (sent, received) = std::sync::mpsc::channel();
        let sender = std::thread::spawn(move || {
            // SAFETY: a closed list and a queue dedicated to this test.
            unsafe { execute_measured(&sent_queue, &[Some(base)]) };
            let mut p = held(&PROFILER);
            p.collect();
            let q = p.queues[&id].as_ref().unwrap();
            let b = q.pending.front().unwrap();
            sent.send((q.fence.clone(), b.fence)).unwrap();
        });
        let before_gate = received.recv_timeout(Duration::from_secs(3));
        // SAFETY: CPU signalling the independent gate makes the GPU proceed.
        unsafe { gate.Signal(1).unwrap() };
        let (fence, value) = before_gate.expect("profiling waited for the blocked queue");
        sender.join().unwrap();
        let limit = Instant::now() + Duration::from_secs(10);
        loop {
            // SAFETY: nonblocking query of the test submission's meter fence.
            let done = unsafe { fence.GetCompletedValue() };
            assert_ne!(done, u64::MAX);
            if done >= value { break; }
            assert!(Instant::now() < limit, "WARP timestamp resolve timed out");
            std::thread::sleep(Duration::from_millis(1));
        }
        let mut p = held(&PROFILER);
        let q = p.queues[&id].as_ref().unwrap();
        let queue_id = q.id;
        let window = (q.pending.front().unwrap().window - p.first) as usize;
        p.collect();
        let q = p.queues[&id].as_ref().unwrap();
        assert!(q.pending.is_empty());
        assert_ne!(q.last_end, 0);
        let totals = &p.windows[window].queues[&queue_id];
        assert_eq!(totals.measured, 1);
        assert_eq!(totals.work[&title].1, u64::from(BLOCK / 2 + 1));
        assert_eq!(totals.work[&ours].1, u64::from(BLOCK / 2));
        // SAFETY: a plain device check after the resolved work.
        unsafe { device.GetDeviceRemovedReason().unwrap() };
        drop(p);
        forget(&list);
    }
}
