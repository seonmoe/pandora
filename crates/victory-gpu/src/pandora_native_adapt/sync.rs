//! The title's fences and labels, classified for the submit owner (S1), and the mirror of S1's
//! label values into the title's own memory.
//!
//! Fence tokens: a title fence point is one 64-bit token, fence id in the top byte and a 56-bit
//! value below (`+0x4FB0A50`, `+0xCD72B0`). A token is reached when `(completed - value)` has bit
//! 55 clear (`+0x4FB0AD0`, wrap-aware). Ids 5..10 are aggregate fences of the fence manager
//! (`+0x4FB0910`, a 64-entry ring of sub-tokens per id, CPU only); other ids index the fence
//! object table `+0x68929D0` (`+0x4FB0A90` waits on the fence's CPU-visible completion address).
//!
//! Labels (GPU memory written or waited at queue points, list slots `+0x238` write 32 bits bottom
//! of pipe, `+0x240` write 64 bits, `+0x250` wait 64 bits with comparison 7 = greater-or-equal):
//! see [`CLASSES`].

use crate::pandora_native_submit::{FenceUse, LabelPred};

#[cfg(windows)]
use std::sync::{Mutex, OnceLock};
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::{D3D12_FENCE_FLAG_NONE, ID3D12Fence};

/// The worker carries two distinct identities for a present. Its pipeline
/// token names the display event, and its packet fence and exact sequence
/// name the GPU completion consumed by the engine's frame limiter.
#[cfg(windows)]
#[derive(Clone, Copy, Debug)]
pub(crate) struct PresentTicket {
    pub(crate) pipeline: u64,
    pub(crate) fence: usize,
    pub(crate) sequence: u64,
}

#[cfg(windows)]
thread_local! {
    static PRESENT_TICKET: std::cell::Cell<Option<PresentTicket>> = const { std::cell::Cell::new(None) };
}

/// Set immediately before the checked PresentX call on the worker thread.
#[cfg(windows)]
pub fn worker_present_ticket(pipeline: u64, fence: usize, sequence: u64) {
    PRESENT_TICKET.set(Some(PresentTicket { pipeline, fence, sequence }));
}

#[cfg(windows)]
pub(crate) fn take_present_ticket() -> Option<PresentTicket> {
    PRESENT_TICKET.take()
}

#[cfg(windows)]
pub(crate) fn present_signalled(ticket: PresentTicket) {
    super::progress::collect();
    #[cfg(feature = "diagnostics")]
    if PRESENT_OBSERVER.load(std::sync::atomic::Ordering::Relaxed) {
        use std::sync::atomic::{AtomicU64, Ordering};
        static SIGNALS: AtomicU64 = AtomicU64::new(0);
        let count = SIGNALS.fetch_add(1, Ordering::Relaxed) + 1;
        if count.is_multiple_of(600) {
            let [timestamp_writes, timestamp_reads] = super::queries::counts();
            let [progress_calls, progress_tags, progress_writes, progress_visible] = super::progress::counts();
            tracing::info!(count, pipeline = ticket.pipeline, sequence = ticket.sequence,
                label_signals = LABEL_SIGNALS.load(Ordering::Relaxed),
                label_waits = LABEL_WAITS.load(Ordering::Relaxed),
                gate_waits = CPU_GATE_WAITS.load(Ordering::Relaxed),
                timestamp_writes, timestamp_reads, progress_calls, progress_tags, progress_writes, progress_visible,
                "native present fence signals");
        }
    }
    let _ = ticket.pipeline;
}

#[cfg(all(windows, feature = "diagnostics"))]
static PRESENT_OBSERVER: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
#[cfg(all(windows, feature = "diagnostics"))]
static LABEL_SIGNALS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(all(windows, feature = "diagnostics"))]
static LABEL_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(all(windows, feature = "diagnostics"))]
static CPU_GATE_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(all(windows, feature = "diagnostics"))]
pub fn enable_present_observer() {
    PRESENT_OBSERVER.store(true, std::sync::atomic::Ordering::Relaxed);
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(super) fn present_observer_active() -> bool {
    PRESENT_OBSERVER.load(std::sync::atomic::Ordering::Relaxed)
}

/// Wait for a normal engine token after the engine has resolved its fence ID.
///
/// # Safety
/// `fence` is the live console fence object selected by the engine.
#[cfg(windows)]
pub unsafe fn wait_queue_token(fence: usize, token: u64) -> bool {
    // SAFETY: the title owns the receiver throughout the wait.
    unsafe { crate::fence::wait_native_token(fence as crate::object::This, FenceToken(token).value()) }
}

/// A checked CPU producer publishes its existing engine label to this fence.
/// The corresponding list split waits for the same value on the GPU.
#[cfg(windows)]
static CPU_GATE: Mutex<Option<(u64, ID3D12Fence)>> = Mutex::new(None);
#[cfg(windows)]
static GATE_ADDRESS: OnceLock<fn() -> u64> = OnceLock::new();

#[cfg(windows)]
pub fn install_cpu_gate(address: fn() -> u64) {
    let _ = GATE_ADDRESS.set(address);
}

#[cfg(windows)]
pub(crate) fn is_cpu_gate(address: u64) -> bool {
    address != 0 && GATE_ADDRESS.get().is_some_and(|read| read() == address)
}

#[cfg(windows)]
fn cpu_gate(address: u64, event: impl FnOnce(&ID3D12Fence) -> windows::core::Result<()>) {
    let Some(host) = crate::host::host_made() else { return };
    let mut gate = CPU_GATE.lock().unwrap_or_else(|e| e.into_inner());
    if gate.as_ref().is_none_or(|(current, _)| *current != address) {
        // The engine can initialize the label before the first queue packet
        // or the first intercepted store. Seed that generation once from its
        // CPU value so the first native wait sees the established gate.
        let mut initial = [0; size_of::<u64>()];
        if !crate::host::read_into(address as *const u8, &mut initial) {
            crate::host::fail(format_args!("could not read the initial engine CPU gate value"));
        }
        // SAFETY: creates an independent fence on the active host device.
        let fence = unsafe { host.device.CreateFence(u64::from_le_bytes(initial), D3D12_FENCE_FLAG_NONE) }
            .unwrap_or_else(|e| crate::host::fail(format_args!("could not create the engine CPU gate fence ({e})")));
        *gate = Some((address, fence));
    }
    if let Some((_, fence)) = gate.as_ref()
        && let Err(e) = event(fence)
    {
        crate::host::fail(format_args!("engine CPU gate fence failed ({e})"));
    }
}

/// Signal after the engine's CPU store, so its earlier CPU writes are visible
/// before native work behind the matching wait can begin.
#[cfg(windows)]
pub fn cpu_gate_published(address: u64, value: u64) {
    if crate::host::pandora_async_compute::enabled() && is_cpu_gate(address) {
        // SAFETY: the CPU store hook is the sole producer of this fence.
        cpu_gate(address, |fence| unsafe { fence.Signal(value) });
    }
}

#[cfg(windows)]
pub(crate) fn cpu_gate_fence(address: u64) -> Option<ID3D12Fence> {
    let mut result = None;
    cpu_gate(address, |fence| {
        result = Some(fence.clone());
        Ok(())
    });
    result
}

/// The paired-node GPU label is produced by the engine's 64-bit write with
/// flush 0x800 and consumed by the wide greater-or-equal wait. The address
/// is the engine's identity for the node and the value is its frame counter.
#[cfg(windows)]
#[derive(Clone, Copy)]
pub(crate) struct LabelSignal {
    pub(crate) address: u64,
    pub(crate) value: u64,
}

#[cfg(windows)]
struct LabelFence {
    fence: ID3D12Fence,
    issued: u64,
}

#[cfg(windows)]
static LABELS: OnceLock<Mutex<std::collections::HashMap<u64, LabelFence>>> = OnceLock::new();

/// Operations tagged at the engine's checked list calls.
#[cfg(windows)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum ListSync {
    Wait,
    Signal,
    Timestamp,
    Breadcrumb,
}

#[cfg(windows)]
thread_local! {
    static LIST_SYNC: std::cell::Cell<Option<(usize, u64, ListSync)>> = const { std::cell::Cell::new(None) };
}

#[cfg(windows)]
static LABEL_HOOKS: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(windows)]
pub fn enable_engine_labels() {
    LABEL_HOOKS.store(true, std::sync::atomic::Ordering::Release);
}

/// Tag the immediately following ABI call. Both the receiver and the
/// operand must match.
#[cfg(windows)]
pub fn tag_list_sync(list: usize, address: u64, kind: ListSync) {
    if engine_labels() {
        LIST_SYNC.set(Some((list, address, kind)));
    }
}

#[cfg(windows)]
pub(crate) fn take_list_sync(list: usize, address: u64, kind: ListSync) -> bool {
    if LIST_SYNC.get() == Some((list, address, kind)) {
        LIST_SYNC.set(None);
        true
    } else {
        false
    }
}

#[cfg(windows)]
pub fn engine_labels() -> bool {
    LABEL_HOOKS.load(std::sync::atomic::Ordering::Acquire)
}

#[cfg(windows)]
pub(crate) fn label_fence(address: u64) -> Option<ID3D12Fence> {
    let host = crate::host::host_made()?;
    let labels = LABELS.get_or_init(Default::default);
    let mut labels = labels.lock().unwrap_or_else(|e| e.into_inner());
    let label = labels.entry(address).or_insert_with(|| {
        // SAFETY: this allocates a new fence on the host device without
        // asking D3D12 to use the engine's memory.
        let fence = unsafe { host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }
            .unwrap_or_else(|e| crate::host::fail(format_args!("could not create a paired label fence ({e})")));
        LabelFence { fence, issued: 0 }
    });
    Some(label.fence.clone())
}

#[cfg(windows)]
pub(crate) fn label_signal_issued(signal: LabelSignal) {
    if let Some(labels) = LABELS.get()
        && let Some(label) = labels.lock().unwrap_or_else(|e| e.into_inner()).get_mut(&signal.address)
    {
        label.issued = signal.value;
    }
    #[cfg(feature = "diagnostics")]
    if PRESENT_OBSERVER.load(std::sync::atomic::Ordering::Relaxed) {
        LABEL_SIGNALS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn label_wait_issued(paired: bool) {
    use std::sync::atomic::Ordering;
    if PRESENT_OBSERVER.load(Ordering::Relaxed) {
        let count = if paired { &LABEL_WAITS } else { &CPU_GATE_WAITS };
        count.fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
pub(crate) fn observe_forward_label(queue_kind: u32, wait: crate::list::ValueWait) {
    use std::sync::atomic::{AtomicU64, Ordering};
    static FORWARD: AtomicU64 = AtomicU64::new(0);
    if PRESENT_OBSERVER.load(Ordering::Relaxed) && FORWARD.fetch_add(1, Ordering::Relaxed) < 8 {
        tracing::info!(queue_kind, ?wait, "engine label wait submitted before its producer");
    }
}

#[cfg(windows)]
pub(crate) fn label_signal_ready(address: u64, value: u64) -> bool {
    value == 0 || LABELS.get().is_some_and(|labels| {
        labels.lock().unwrap_or_else(|e| e.into_inner())
            .get(&address).is_some_and(|label| label.issued >= value)
    })
}

/// A title fence token.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FenceToken(pub u64);

const VALUE_BITS: u32 = 56;
const VALUE_MASK: u64 = (1 << VALUE_BITS) - 1;

impl FenceToken {
    pub fn new(fence: u8, value: u64) -> Self {
        Self(u64::from(fence) << VALUE_BITS | (value & VALUE_MASK))
    }
    pub fn fence(self) -> u8 {
        (self.0 >> VALUE_BITS) as u8
    }
    pub fn value(self) -> u64 {
        self.0 & VALUE_MASK
    }
    /// Whether `completed` (the fence's 56-bit completed value) reaches this token.
    pub fn reached_by(self, completed: u64) -> bool {
        (completed.wrapping_sub(self.value()) & (1 << (VALUE_BITS - 1))) == 0
    }
    /// Aggregate fence of the fence manager (ids 5..10): CPU bookkeeping, never on a queue.
    pub fn aggregate(self) -> bool {
        (5..=10).contains(&self.fence())
    }
    /// The 56-bit value as S1's 64-bit monotonic host fence value, given the last value seen
    /// (unwraps the 56-bit counter).
    pub fn unwrap_after(self, last: u64) -> u64 {
        let base = last & !VALUE_MASK;
        let v = base | self.value();
        if v + (1 << (VALUE_BITS - 1)) < last { v + (1 << VALUE_BITS) } else { v }
    }
}

/// What S1 does with one class of title synchronization.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum S1Use {
    /// A host fence with the same values: queue signals placed per [`FenceUse`]; `cpu_signaled`
    /// when the title signals it from the CPU (then a GPU wait never waits for a queue producer).
    Fence { usage: FenceUse, cpu_signaled: bool },
    /// A label written at a queue point (`gpu_waited`: some queue waits on it, so the job is cut
    /// at the write) and waited with `pred`.
    Label { gpu_waited: bool, pred: Option<PredKind> },
    /// The present ticket / limiter (S1 `Present` + `Pacing`).
    Present,
    /// CPU bookkeeping only; nothing reaches a queue.
    CpuOnly,
}

/// The title's comparison on a label (list `+0x250` comparison 7 = greater-or-equal).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PredKind {
    Ge,
    Eq,
}

impl PredKind {
    pub fn with(self, value: u64) -> LabelPred {
        match self {
            PredKind::Ge => LabelPred::Ge(value),
            PredKind::Eq => LabelPred::Eq(value),
        }
    }
}

/// One class of the title's fences and labels, with evidence.
#[derive(Clone, Copy, Debug)]
pub struct SyncClass {
    pub name: &'static str,
    /// Producer, consumers (RVAs) and why.
    pub evidence: &'static str,
    pub s1: S1Use,
    /// How a mirror of S1's value into title memory must work (empty: none needed).
    pub mirror: &'static str,
}

/// Every class the static pass found. The first observer run counts each one (see the report).
pub const CLASSES: &[SyncClass] = &[
    SyncClass {
        name: "queue completion fence",
        evidence: "submit thread +0x2481E90: ExecuteCommandListsX (queue +0x118) with fence qword_1475E0E88, per-queue \
                   empty list via +0x2482660 (records type 0 with flag), record type 3 swaps/creates the fence (device \
                   +0x280) and files it in qword_1475DE4B0[18*id+1]; consumers are CPU waits on tokens (+0x4FB0AD0) that \
                   retire ring chunks and allocators (+0x24746D0/+0x24749D0, deferred lists rotated in +0x24846D0)",
        s1: S1Use::Fence { usage: FenceUse::Deferrable, cpu_signaled: false },
        mirror: "the fence's CPU-visible completion address (fence vtable +0x60) is read by +0x4FB0AD0: S1 keeps the \
                 host fence; the adaptor answers GetCompletionAddress with a page it updates by CPU store at each \
                 retired job (never a heap at a title address)",
    },
    SyncClass {
        name: "present fence",
        evidence: "+0xCD72B0 makes token (dword_1475E0EA0 << 56) | qword_1475E0EC8++ and queues the present packet \
                   (+0xCD7320); +0x2474740 keeps two tokens and CPU-waits the older one (frame N waits present N-1); \
                   frame counter dword_14A9437AC++ and back-buffer index dword_14A9437B0 = (n+1) % dword_14A9437B4",
        s1: S1Use::Present,
        mirror: "the present token value is the frame ordinal: S1 Present{frame} completion publishes it to the same \
                 completion page as above",
    },
    SyncClass {
        name: "aggregate fences (ids 5..10)",
        evidence: "+0x4FB0910 walks a 64-slot ring of sub-tokens at manager+24 (528 bytes per id) and advances \
                   manager slot +512 with cmpxchg; only CPU waits",
        s1: S1Use::CpuOnly,
        mirror: "",
    },
    SyncClass {
        name: "paired-node label (cross-context)",
        evidence: "facade +0x238/+0x240 (A +0x6CE360 -> +0x53D5EA0 -> +0x7D2150, B +0x2491C90 -> +0x5378BF0 -> \
                   +0x6C6630): flush barriers, list +0x240 writes the frame counter dword_14A9437AC to node+80 bottom \
                   of pipe (flags 0x800); facade +0x248/+0x250 (A +0x56F20 -> +0x5207F10 -> +0x34F940 -> +0x248FF40, \
                   B +0x2491CF0 -> +0x4E39E60 -> +0x35D60 -> +0x2484AD0): list +0x250 waits node+80 >= frame counter. \
                   node+32 is the two-sided rendezvous (1 begin seen, 2 end seen, reset to 0 when both)",
        s1: S1Use::Label { gpu_waited: true, pred: Some(PredKind::Ge) },
        mirror: "none needed while S1 owns both sides; values are frame numbers, monotonic per node: S1 can map each \
                 node to a GpuPoint (producer job fence value) and the wait to a queue fence wait",
    },
    SyncClass {
        name: "CPU gate label",
        evidence: "device init +0x2478440 stores the label address in qword_1475E75D0; CPU +0x302810 increments \
                   qword_146891A00 and +0x44B6B0 stores it to the label; +0x31A6F0 (graphics subobject) queues list \
                   +0x250 wait label >= qword_146891A00 (flag 1)",
        s1: S1Use::Fence { usage: FenceUse::Exact, cpu_signaled: true },
        mirror: "the title's CPU store goes to its own memory: the adaptor turns +0x44B6B0 into TitleFence::signal_cpu \
                 (same value) and the queued wait into Wait{fence, value}; no GPU memory at the title address",
    },
    SyncClass {
        name: "breadcrumb label (216-byte progress record)",
        evidence: "+0x5CABB50 allocates 216 bytes = 3 banks x 18 dwords at device init (qword_1475DF268, \
                   byte_1475DF260 = 1); +0x2484470 per frame selects bank frame % 3 and zeroes it; facade +0x2D8 (A \
                   +0x2493160 -> +0x248FFD0, B +0x71CD0 -> +0x4ED4670) writes a 32-bit marker via list +0x238 bottom of \
                   pipe into bank[frame % 3][slot], slot = 2 + per-frame claim (< 16, else none); caller +0x249D140 \
                   (marker ids from a per-context byte stack); CPU reader +0x2483DE0 (latest of three) -> +0x2483E50 \
                   for hang reports only",
        s1: S1Use::Label { gpu_waited: false, pred: None },
        mirror: "Label::value() of each slot written by CPU into the title's 216-byte block at job completion: \
                 offset 72 * (frame % 3) + 4 * slot (ProgressRecord::offset); diagnostic only, never on a wait path",
    },
];

/// The 216-byte progress record's layout.
pub struct ProgressRecord;

impl ProgressRecord {
    pub const BYTES: usize = 216;
    pub const BANKS: u32 = 3;
    pub const SLOTS: u32 = 18;
    /// First slot a context can claim (`+0x2490040` returns claim + 2).
    pub const FIRST_SLOT: u32 = 2;

    /// Byte offset of `slot` in the bank of `frame`, `None` outside the record.
    pub fn offset(frame: u32, slot: u32) -> Option<usize> {
        (slot < Self::SLOTS).then(|| (72 * (frame % Self::BANKS) + 4 * slot) as usize)
    }

    /// The slot the n-th claim of a frame gets (`None` once 16 are taken).
    pub fn claim(n: u32) -> Option<u32> {
        (n < 16).then_some(n + Self::FIRST_SLOT)
    }

    /// Writes `value` into the title's existing record at `base` (CPU store at completion).
    ///
    /// # Safety
    /// `base` is the live 216-byte record the title allocated (`qword_1475DF268`).
    pub unsafe fn mirror(base: *mut u8, frame: u32, slot: u32, value: u32) -> bool {
        let Some(off) = Self::offset(frame, slot) else { return false };
        // SAFETY: inside the record per the caller; the record is 4-byte aligned (allocated with 4).
        unsafe { std::ptr::write_volatile(base.add(off).cast::<u32>(), value) };
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tokens_decode_and_compare_like_the_title() {
        let t = FenceToken::new(3, 100);
        assert_eq!((t.fence(), t.value()), (3, 100));
        assert!(t.reached_by(100) && t.reached_by(101) && !t.reached_by(99));
        // Wrap: a value just past the 56-bit wrap reaches a token just before it.
        let near = FenceToken::new(3, VALUE_MASK - 1);
        assert!(near.reached_by(2));
        assert!(!FenceToken::new(3, 2).reached_by(VALUE_MASK - 1));
        assert!(FenceToken::new(7, 1).aggregate() && !FenceToken::new(11, 1).aggregate() && !t.aggregate());
        assert_eq!(FenceToken::new(1, 5).unwrap_after(3), 5);
        assert_eq!(FenceToken::new(1, 2).unwrap_after(VALUE_MASK - 1), (1 << 56) + 2);
        // The present token as +0xCD72B0 builds it.
        assert_eq!(FenceToken(0x0900_0000_0000_002A).fence(), 9);
    }

    #[test]
    fn classes_are_complete_and_consistent() {
        let gpu_waited = CLASSES.iter().filter(|c| matches!(c.s1, S1Use::Label { gpu_waited: true, .. })).count();
        assert_eq!(gpu_waited, 1, "only the paired nodes are waited on the GPU as labels");
        assert!(CLASSES.iter().any(|c| matches!(c.s1, S1Use::Fence { cpu_signaled: true, .. })));
        assert!(CLASSES.iter().any(|c| matches!(c.s1, S1Use::Fence { usage: FenceUse::Deferrable, .. })));
        for c in CLASSES {
            assert!(c.evidence.contains("+0x"), "{} has RVA evidence", c.name);
        }
        if let S1Use::Label { pred: Some(p), .. } = CLASSES[3].s1 {
            assert_eq!(p.with(7), LabelPred::Ge(7));
        } else {
            panic!("paired node predicate");
        }
    }

    #[test]
    fn the_progress_record_mirror_writes_the_right_dword() {
        assert_eq!(ProgressRecord::offset(0, 2), Some(8));
        assert_eq!(ProgressRecord::offset(4, 17), Some(72 + 68));
        assert_eq!(ProgressRecord::offset(5, 18), None);
        assert_eq!(ProgressRecord::claim(0), Some(2));
        assert_eq!(ProgressRecord::claim(16), None);
        assert_eq!(72 * ProgressRecord::BANKS as usize, ProgressRecord::BYTES);
        let mut block = [0u32; 54];
        // SAFETY: a local 216-byte block.
        assert!(unsafe { ProgressRecord::mirror(block.as_mut_ptr().cast(), 7, 3, 0xABCD) });
        assert_eq!(block[18 + 3], 0xABCD);
        // SAFETY: as above; refused outside the record.
        assert!(!unsafe { ProgressRecord::mirror(block.as_mut_ptr().cast(), 7, 40, 1) });
    }
}
