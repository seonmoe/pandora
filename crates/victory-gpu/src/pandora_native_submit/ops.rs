//! What the title adaptor hands the submit thread: queue operations in the title's order, the
//! title's fences, labels, and the GPU points that later operations depend on.

use super::{HostQueue, TitleQueue};
use crate::pandora_native_rec::{ClosedList, NativeList, SubmitRing, TrackedResource};
use std::sync::atomic::{AtomicU32, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::Win32::System::Threading::{CreateEventW, SetEvent, WaitForSingleObject};

/// An auto-reset Win32 event owned by the submit side.
pub(crate) struct Event(pub HANDLE);

// SAFETY: an event handle may be used and closed from any thread.
unsafe impl Send for Event {}
// SAFETY: as above; SetEvent / waits are thread-safe.
unsafe impl Sync for Event {}

impl Event {
    pub fn new() -> windows::core::Result<Self> {
        // SAFETY: plain event creation.
        Ok(Self(unsafe { CreateEventW(None, false, false, None)? }))
    }

    pub fn set(&self) {
        // SAFETY: our live event.
        unsafe {
            let _ = SetEvent(self.0);
        }
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        // SAFETY: closing our own handle once.
        unsafe {
            let _ = CloseHandle(self.0);
        }
    }
}

const UNPROCESSED: u32 = u32::MAX;

/// A point in a host queue's timeline that later operations can depend on. The submit thread
/// assigns the queue when it takes the operation that carries the point and the fence value when
/// that operation's job is submitted.
pub struct GpuPoint {
    queue: AtomicU32,
    value: AtomicU64,
}

impl GpuPoint {
    pub fn new() -> Arc<Self> {
        Arc::new(Self { queue: AtomicU32::new(UNPROCESSED), value: AtomicU64::new(0) })
    }

    /// The host queue, once the submit thread took the producing operation.
    pub fn queue(&self) -> Option<HostQueue> {
        let q = self.queue.load(Ordering::Acquire);
        (q != UNPROCESSED).then(|| HostQueue::from_index(q as usize))
    }

    /// Queue and fence value, once the producing job was submitted.
    pub fn get(&self) -> Option<(HostQueue, u64)> {
        let v = self.value.load(Ordering::Acquire);
        (v != 0).then(|| (self.queue().expect("a submitted point has a queue"), v))
    }

    pub(crate) fn assign(&self, q: HostQueue) {
        self.queue.store(q.index() as u32, Ordering::Release);
    }

    pub(crate) fn set(&self, q: HostQueue, value: u64) {
        self.queue.store(q.index() as u32, Ordering::Release);
        self.value.store(value, Ordering::Release);
    }
}

/// How exactly a title fence's signals must be placed (declared by the adaptor per fence).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FenceUse {
    /// Signalled exactly after the work before it: the job is cut there.
    Exact,
    /// A progress counter whose signal may move to the end of the job it falls into (later, never
    /// earlier): no cut. For fences whose consumers only retire title memory.
    Deferrable,
}

/// A title fence, mapped one to one onto a host fence with the same values. CPU waits and CPU
/// signals of the title go to [`TitleFence::fence`] directly; queue signals and waits go through
/// the submit thread.
pub struct TitleFence {
    pub id: u32,
    pub fence: ID3D12Fence,
    pub usage: FenceUse,
    /// The title signals it from the CPU too (a GPU wait on it never waits for a queue producer).
    pub cpu_signaled: bool,
}

impl TitleFence {
    pub fn new(device: &ID3D12Device, id: u32, usage: FenceUse, cpu_signaled: bool) -> windows::core::Result<Arc<Self>> {
        // SAFETY: plain fence creation.
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        Ok(Arc::new(Self { id, fence, usage, cpu_signaled }))
    }

    pub fn completed(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.fence.GetCompletedValue() }
    }

    /// A CPU signal by the title.
    pub fn signal_cpu(&self, value: u64) -> windows::core::Result<()> {
        // SAFETY: our fence.
        unsafe { self.fence.Signal(value) }
    }

    /// A CPU wait by the title; false on timeout.
    pub fn wait_cpu(&self, value: u64, timeout: Duration) -> bool {
        if self.completed() >= value {
            return true;
        }
        let Ok(event) = Event::new() else { return false };
        // SAFETY: our fence and event.
        unsafe {
            self.fence.SetEventOnCompletion(value, event.0).is_ok()
                && WaitForSingleObject(event.0, timeout.as_millis().min(u128::from(u32::MAX - 1)) as u32) == WAIT_OBJECT_0
        }
    }
}

/// A condition on a label's value (the title's comparison).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LabelPred {
    Ge(u64),
    Eq(u64),
}

impl LabelPred {
    pub fn test(self, value: u64) -> bool {
        match self {
            LabelPred::Ge(v) => value >= v,
            LabelPred::Eq(v) => value == v,
        }
    }
}

/// A mapped readback page holding one 8-byte slot per label (the GPU writes the slots with
/// `WriteBufferImmediate` at queue points).
pub struct LabelPage {
    resource: ID3D12Resource,
    va: u64,
    ptr: usize,
    capacity: u32,
    next: AtomicU32,
}

// SAFETY: the page is a mapped buffer read with volatile loads; the slots are allocated atomically.
unsafe impl Send for LabelPage {}
// SAFETY: as above.
unsafe impl Sync for LabelPage {}

impl LabelPage {
    pub(crate) fn new(device: &ID3D12Device, capacity: u32) -> windows::core::Result<Arc<Self>> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(capacity) * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut resource: Option<ID3D12Resource> = None;
        let mut data = std::ptr::null_mut();
        // SAFETY: a readback buffer (always COPY_DEST, the state `WriteBufferImmediate` needs),
        // mapped for its whole life (allowed for readback heaps).
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut resource,
            )?;
            let resource = resource.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
            resource.Map(0, None, Some(&mut data))?;
            std::ptr::write_bytes(data.cast::<u8>(), 0, capacity as usize * 8);
            let va = resource.GetGPUVirtualAddress();
            Ok(Arc::new(Self { resource, va, ptr: data as usize, capacity, next: AtomicU32::new(0) }))
        }
    }

    /// A new label in the next free slot (`None` when the page is full). `gpu_waited`: some
    /// queue waits for its values (the job is cut at each write).
    pub fn label(self: &Arc<Self>, id: u32, gpu_waited: bool) -> Option<Arc<Label>> {
        let slot = self.next.fetch_add(1, Ordering::Relaxed);
        (slot < self.capacity).then(|| {
            Arc::new(Label { id, gpu_waited, slot, page: self.clone(), published: Mutex::new(0), cv: Condvar::new() })
        })
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }
}

impl Drop for LabelPage {
    fn drop(&mut self) {
        // SAFETY: mapped in `new`.
        unsafe { self.resource.Unmap(0, None) };
    }
}

/// A title-visible 64-bit value written at queue points (the console's label writes).
pub struct Label {
    pub id: u32,
    pub gpu_waited: bool,
    slot: u32,
    page: Arc<LabelPage>,
    published: Mutex<u64>,
    cv: Condvar,
}

impl Label {
    /// The value of the last write whose job completed (exact, 64-bit).
    pub fn value(&self) -> u64 {
        *self.published.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// The page slot as the GPU last wrote it at its queue point (immediate writes only; two
    /// 32-bit stores, low then high: a progress hint, [`Self::value`] is the exact value).
    pub fn peek(&self) -> u64 {
        // SAFETY: a slot inside the mapped page, read with volatile loads.
        unsafe {
            let p = (self.page.ptr as *const u32).add(self.slot as usize * 2);
            u64::from(std::ptr::read_volatile(p)) | u64::from(std::ptr::read_volatile(p.add(1))) << 32
        }
    }

    /// Blocks until a completed write satisfies `pred`; the value, or `None` on timeout.
    pub fn wait(&self, pred: LabelPred, timeout: Duration) -> Option<u64> {
        let end = Instant::now() + timeout;
        let mut v = self.published.lock().unwrap_or_else(|e| e.into_inner());
        while !pred.test(*v) {
            let left = end.checked_duration_since(Instant::now())?;
            v = self.cv.wait_timeout(v, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        Some(*v)
    }

    pub(crate) fn publish(&self, value: u64) {
        *self.published.lock().unwrap_or_else(|e| e.into_inner()) = value;
        self.cv.notify_all();
    }

    /// GPU address of the slot.
    pub(crate) fn address(&self) -> u64 {
        self.page.va + u64::from(self.slot) * 8
    }
}

/// One title queue operation (or our own), in the title's order.
pub enum SubmitOp {
    /// The title's ExecuteCommandLists on `queue`: closed lists in order. `needs`: GPU points
    /// (uploads) the lists read. `point`: filled when the job carrying the lists is submitted.
    Execute {
        queue: TitleQueue,
        lists: Vec<ClosedList<NativeList>>,
        needs: Vec<Arc<GpuPoint>>,
        point: Option<Arc<GpuPoint>>,
        /// Preserve the ExecuteCommandLists boundary chosen by the engine worker.
        engine_batch: bool,
    },
    /// Queue signal of a title fence after the work before it.
    Signal { queue: TitleQueue, fence: Arc<TitleFence>, value: u64 },
    /// Queue wait for a title fence before the work after it.
    Wait { queue: TitleQueue, fence: Arc<TitleFence>, value: u64 },
    /// GPU write of a label value at this queue point.
    WriteLabel { queue: TitleQueue, label: Arc<Label>, value: u64 },
    /// Queue wait until a label write satisfying `pred` passed.
    WaitLabel { queue: TitleQueue, label: Arc<Label>, pred: LabelPred },
    /// PresentX of frame `frame` on the title's DIRECT queue: `source` copied to the back buffer.
    Present { frame: u64, source: Option<Arc<TrackedResource>>, sync_interval: u32 },
    /// Mode change: recreate the swap chain buffers.
    Resize { width: u32, height: u32 },
    /// The title released a resource: drop it after every queue that used it passed its use.
    Release(Arc<TrackedResource>),
    /// The title's forced boundary: submit every open job now.
    Flush,
}

impl SubmitOp {
    /// The title queue whose order the operation belongs to.
    pub fn queue(&self) -> Option<TitleQueue> {
        match self {
            SubmitOp::Execute { queue, .. }
            | SubmitOp::Signal { queue, .. }
            | SubmitOp::Wait { queue, .. }
            | SubmitOp::WriteLabel { queue, .. }
            | SubmitOp::WaitLabel { queue, .. } => Some(*queue),
            SubmitOp::Present { .. } => Some(TitleQueue::DIRECT),
            SubmitOp::Resize { .. } | SubmitOp::Release(_) | SubmitOp::Flush => None,
        }
    }

    pub(crate) fn describe(&self) -> String {
        match self {
            SubmitOp::Execute { queue, lists, .. } => format!("execute q{} ({} lists)", queue.0, lists.len()),
            SubmitOp::Signal { queue, fence, value } => format!("signal q{} fence {} = {value}", queue.0, fence.id),
            SubmitOp::Wait { queue, fence, value } => format!("wait q{} fence {} >= {value}", queue.0, fence.id),
            SubmitOp::WriteLabel { queue, label, value } => format!("label q{} {} = {value}", queue.0, label.id),
            SubmitOp::WaitLabel { queue, label, pred } => format!("wait label q{} {} {pred:?}", queue.0, label.id),
            SubmitOp::Present { frame, .. } => format!("present {frame}"),
            SubmitOp::Resize { width, height } => format!("resize {width}x{height}"),
            SubmitOp::Release(r) => format!("release {:?}", r.id),
            SubmitOp::Flush => "flush".into(),
        }
    }
}

/// The ring from the title's threads to the submit thread (R1's lock-free [`SubmitRing`]) and an
/// event that wakes the submit thread when it idles.
pub struct SubmitPort {
    ring: SubmitRing<SubmitOp>,
    pub(crate) event: Event,
    pushed: AtomicU64,
}

impl SubmitPort {
    pub fn new(capacity: usize) -> windows::core::Result<Arc<Self>> {
        Ok(Arc::new(Self { ring: SubmitRing::new(capacity), event: Event::new()?, pushed: AtomicU64::new(0) }))
    }

    /// Publishes `op` (yields while the ring is full; the submit thread drains it).
    pub fn push(&self, op: SubmitOp) {
        self.ring.publish(op);
        self.pushed.fetch_add(1, Ordering::Relaxed);
        self.event.set();
    }

    pub(crate) fn pop(&self) -> Option<SubmitOp> {
        self.ring.pop()
    }

    /// Operations published so far.
    pub fn pushed(&self) -> u64 {
        self.pushed.load(Ordering::Relaxed)
    }
}

/// The title adaptor's side (define, not wired): one call per title queue operation, made in the
/// title's order per title queue (from the title's submit thread, or from recording threads that
/// own a queue's order). Each returns at once; nothing here waits for the GPU.
#[derive(Clone)]
pub struct TitleSubmit {
    port: Arc<SubmitPort>,
}

impl TitleSubmit {
    pub fn new(port: Arc<SubmitPort>) -> Self {
        Self { port }
    }

    /// ExecuteCommandListsX on `queue`; the returned point is filled when the lists are submitted.
    pub fn execute(&self, queue: TitleQueue, lists: Vec<ClosedList<NativeList>>, needs: &[Arc<GpuPoint>]) -> Arc<GpuPoint> {
        self.push_execute(queue, lists, needs, false)
    }

    /// Submit the engine worker's closed list span as one native execute.
    /// Its barriers are already in the lists. Its point identifies the end
    /// of this span, so a later execute cannot extend the dependency.
    pub fn execute_engine(
        &self, queue: TitleQueue, lists: Vec<ClosedList<NativeList>>, needs: &[Arc<GpuPoint>],
    ) -> windows::core::Result<Arc<GpuPoint>> {
        if lists.iter().any(|list| list.engine_epoch.is_none() || !list.states.is_empty()) {
            return Err(windows::core::Error::new(
                windows::Win32::Foundation::E_INVALIDARG, "engine submission requires checked-out lists with explicit barriers",
            ));
        }
        Ok(self.push_execute(queue, lists, needs, true))
    }

    fn push_execute(
        &self, queue: TitleQueue, lists: Vec<ClosedList<NativeList>>, needs: &[Arc<GpuPoint>], engine_batch: bool,
    ) -> Arc<GpuPoint> {
        let point = GpuPoint::new();
        self.port.push(SubmitOp::Execute { queue, lists, needs: needs.to_vec(), point: Some(point.clone()), engine_batch });
        point
    }

    /// Our own upload (copy lists) at a publication point; consumers pass the point as a need.
    pub fn upload(&self, lists: Vec<ClosedList<NativeList>>) -> Arc<GpuPoint> {
        self.execute(TitleQueue::UPLOAD, lists, &[])
    }

    pub fn signal(&self, queue: TitleQueue, fence: &Arc<TitleFence>, value: u64) {
        self.port.push(SubmitOp::Signal { queue, fence: fence.clone(), value });
    }

    pub fn wait(&self, queue: TitleQueue, fence: &Arc<TitleFence>, value: u64) {
        self.port.push(SubmitOp::Wait { queue, fence: fence.clone(), value });
    }

    pub fn write_label(&self, queue: TitleQueue, label: &Arc<Label>, value: u64) {
        self.port.push(SubmitOp::WriteLabel { queue, label: label.clone(), value });
    }

    pub fn wait_label(&self, queue: TitleQueue, label: &Arc<Label>, pred: LabelPred) {
        self.port.push(SubmitOp::WaitLabel { queue, label: label.clone(), pred });
    }

    pub fn present(&self, frame: u64, source: Option<Arc<TrackedResource>>, sync_interval: u32) {
        self.port.push(SubmitOp::Present { frame, source, sync_interval });
    }

    pub fn resize(&self, width: u32, height: u32) {
        self.port.push(SubmitOp::Resize { width, height });
    }

    pub fn release(&self, resource: Arc<TrackedResource>) {
        self.port.push(SubmitOp::Release(resource));
    }

    pub fn flush(&self) {
        self.port.push(SubmitOp::Flush);
    }
}
