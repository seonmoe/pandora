//! Observer mode: each title operation the hooks see is normalized into the R1 / S1 calls the
//! adaptor would make, and only counted (nothing is recorded or submitted). One later run
//! compares these counts with the legacy path's and with the engine's own decisions.
//!
//! Dedupe: a facade slot hook opens a [`FacadeScope`] on its thread; an operation observed at a
//! leaf or emitter while a scope is open is attributed to that slot and counted once (the facade
//! hook itself never counts an operation). A scope that closes without any operation is counted
//! as `facade_without_leaf` (an early return in the engine, e.g. tracking off).

use super::roots::layout;
use super::states::{self, Selector, StateWord};
use super::sync::FenceToken;
use crate::pandora_native_rec::{BindPoint, State, Subs};
use crate::pandora_native_submit::LabelPred;
use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

/// How an operation was reached.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Via {
    Facade(u16),
    Direct,
}

/// A title operation as decoded at a hook.
#[derive(Clone, Debug, PartialEq)]
pub enum TitleOp {
    RootConstants { point: BindPoint, offset: u32, count: u32 },
    /// One barrier as the emitter receives it.
    Barrier { graphics_context: bool, object: u64, texture: bool, two_planes: bool, old: u32, new: u32, selector: Selector },
    GlobalBarrier { graphics_context: bool, old: u8, new: u8 },
    Dispatch { groups: [u32; 3] },
    LabelWait { address: u64, value: u64, cpu_gate: bool },
    Breadcrumb { value: u32 },
    PairedWrite { node: u64 },
    Tracking { on: bool },
    Limiter { token: u64 },
    CpuGate { value: u64 },
    PresentFlush,
}

/// What the adaptor would call on R1 (recorder) or S1 (submit owner) for it.
#[derive(Clone, Debug, PartialEq)]
pub enum Normalized {
    /// `Recorder::transition(resource, subs, state)` (per plane of a depth-stencil target).
    Transition { object: u64, subs: Subs, state: State, discard: bool },
    /// `Recorder::uav_barrier(Some(resource))` (UAV -> UAV).
    UavBarrier { object: u64 },
    /// `Recorder::aliasing_barrier(Some(resource), None)`: the engine's no-access state 28.
    Deactivate { object: u64 },
    /// Global barrier: `uav_barrier(None)` when UAV access is on either side, else nothing on a
    /// legacy list (enhanced: one global barrier).
    GlobalUav,
    GlobalOther { sync: (u32, u32), access: (u32, u32) },
    /// `Recorder::set_root_constants(point, param, offset, ..)` at the next flush.
    RootConstants { point: BindPoint, offset: u32, count: u32 },
    /// `Recorder::dispatch(x, y, z)`.
    Dispatch([u32; 3]),
    /// S1: `TitleSubmit::wait_label(queue, label, Ge(value))` (paired node).
    WaitLabel { address: u64, pred: LabelPred },
    /// S1: `TitleSubmit::wait(queue, gate_fence, value)` (CPU-signalled gate).
    WaitGate { value: u64 },
    /// S1: `TitleFence::signal_cpu(value)` for the gate.
    SignalGate { value: u64 },
    /// S1: `write_label(queue, label, frame)` with a GPU-waited label (paired node).
    WriteLabel { node: u64 },
    /// S1: a CPU-only label write (breadcrumb), mirrored into the 216-byte record.
    WriteBreadcrumb { value: u32 },
    /// S1: `Pacing::wait_frame_start` / present ticket bookkeeping.
    FrameLimit { fence: u8, value: u64 },
    Present,
    /// Engine state only (texture tracking switch).
    TrackingSwitch { on: bool },
}

/// Pure normalization of one operation.
pub fn normalize(op: &TitleOp) -> Vec<Normalized> {
    match *op {
        TitleOp::RootConstants { point, offset, count } => vec![Normalized::RootConstants { point, offset, count }],
        TitleOp::Barrier { graphics_context, object, texture, two_planes, old, new, selector } => {
            let (old_code, new_code) = ((old & 0x3F) as u8, (new & 0x3F) as u8);
            if old_code == new_code {
                return if old_code == states::code::UNORDERED_ACCESS { vec![Normalized::UavBarrier { object }] } else { vec![] };
            }
            if new_code == states::code::NO_ACCESS {
                return vec![Normalized::Deactivate { object }];
            }
            if !texture {
                return states::legacy(new_code, 0)
                    .map(|state| Normalized::Transition { object, subs: Subs::All, state, discard: false })
                    .into_iter()
                    .collect();
            }
            let sel_planes = if selector.whole() { if two_planes { 3 } else { 1 } } else { selector.plane_mask() };
            states::texture_barrier(graphics_context, old_code, new_code, two_planes)
                .into_iter()
                .filter(|b| sel_planes & (1 << b.plane) != 0)
                .filter_map(|b| {
                    let subs = match selector.subs() {
                        Subs::All if two_planes => Subs::Range { mip: 0, mips: u16::MAX, slice: 0, slices: u16::MAX, plane: b.plane, planes: 1 },
                        Subs::Range { mip, mips, slice, slices, .. } if two_planes => {
                            Subs::Range { mip, mips, slice, slices, plane: b.plane, planes: 1 }
                        }
                        s => s,
                    };
                    b.after.map(|state| Normalized::Transition { object, subs, state, discard: b.discard })
                })
                .collect()
        }
        TitleOp::GlobalBarrier { graphics_context, old, new } => {
            let (o, n) = (states::normalize_global(old & 0x3F), states::normalize_global(new & 0x3F));
            let access = (states::access(o, 0), states::access(n, 0));
            if (access.0 | access.1) & 0x10 != 0 {
                vec![Normalized::GlobalUav]
            } else {
                vec![Normalized::GlobalOther { sync: (states::sync(o, graphics_context, 0), states::sync(n, graphics_context, 0)), access }]
            }
        }
        TitleOp::Dispatch { groups } => vec![Normalized::Dispatch(groups)],
        TitleOp::LabelWait { address, value, cpu_gate } => {
            if cpu_gate {
                vec![Normalized::WaitGate { value }]
            } else {
                vec![Normalized::WaitLabel { address, pred: LabelPred::Ge(value) }]
            }
        }
        TitleOp::Breadcrumb { value } => vec![Normalized::WriteBreadcrumb { value }],
        TitleOp::PairedWrite { node } => vec![Normalized::WriteLabel { node }],
        TitleOp::Tracking { on } => vec![Normalized::TrackingSwitch { on }],
        TitleOp::Limiter { token } => {
            let t = FenceToken(token);
            vec![Normalized::FrameLimit { fence: t.fence(), value: t.value() }]
        }
        TitleOp::CpuGate { value } => vec![Normalized::SignalGate { value }],
        TitleOp::PresentFlush => vec![Normalized::Present],
    }
}

/// Counter slots.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum Counter {
    Ops,
    ViaFacade,
    FacadeWithoutLeaf,
    Transitions,
    UavBarriers,
    Deactivations,
    Discards,
    GlobalUav,
    GlobalOther,
    RootConstants,
    RootConstantWords,
    Dispatches,
    LabelWaits,
    GateWaits,
    GateSignals,
    LabelWrites,
    Breadcrumbs,
    FrameLimits,
    Presents,
    TrackingOff,
    /// Barriers whose new state has no R1 mapping (should stay 0).
    Unmapped,
    /// Texture barriers on two-plane targets (split per plane).
    PlaneSplits,
    /// Operations seen inside a facade scope, by kind: paired-node writes, label waits, other
    /// (a facade +0x238/+0x248 scope should hold exactly one write or wait).
    FacadeLabelWrites,
    FacadeLabelWaits,
    FacadeOther,
    /// Root constant calls with a count of 0 (nothing written).
    RootConstantsEmpty,
}

const COUNTERS: usize = Counter::RootConstantsEmpty as usize + 1;

/// Process-wide counters (relaxed atomics: diagnostics only).
pub struct Observer {
    counts: [AtomicU64; COUNTERS],
}

impl Default for Observer {
    fn default() -> Self {
        Self::new()
    }
}

thread_local! {
    static SCOPES: RefCell<Vec<(u16, u64)>> = const { RefCell::new(Vec::new()) };
}

/// The facade scope of the current thread (see the module).
pub struct FacadeScope;

impl FacadeScope {
    /// A facade slot hook was entered.
    pub fn enter(slot: u16) {
        SCOPES.with_borrow_mut(|s| s.push((slot, 0)));
    }

    /// The facade function returned; whether an operation was observed inside.
    pub fn leave(observer: &Observer) -> bool {
        let reached = SCOPES.with_borrow_mut(|s| s.pop()).is_some_and(|(_, n)| n > 0);
        if !reached {
            observer.add(Counter::FacadeWithoutLeaf, 1);
        }
        reached
    }

    /// The slot of the innermost open scope, marking that an operation was observed in it.
    fn take() -> Via {
        SCOPES.with_borrow_mut(|s| match s.last_mut() {
            Some((slot, n)) => {
                *n += 1;
                Via::Facade(*slot)
            }
            None => Via::Direct,
        })
    }
}

impl Observer {
    pub const fn new() -> Self {
        Self { counts: [const { AtomicU64::new(0) }; COUNTERS] }
    }

    pub fn add(&self, c: Counter, n: u64) {
        self.counts[c as usize].fetch_add(n, Ordering::Relaxed);
    }

    pub fn get(&self, c: Counter) -> u64 {
        self.counts[c as usize].load(Ordering::Relaxed)
    }

    /// Observes one operation at a leaf or emitter: normalizes, counts, returns the attribution.
    pub fn observe(&self, op: &TitleOp) -> (Via, Vec<Normalized>) {
        let via = FacadeScope::take();
        self.add(Counter::Ops, 1);
        if matches!(via, Via::Facade(_)) {
            self.add(Counter::ViaFacade, 1);
        }
        let out = normalize(op);
        if matches!(via, Via::Facade(_)) {
            self.add(
                match op {
                    TitleOp::PairedWrite { .. } => Counter::FacadeLabelWrites,
                    TitleOp::LabelWait { .. } => Counter::FacadeLabelWaits,
                    _ => Counter::FacadeOther,
                },
                1,
            );
        }
        if let TitleOp::Barrier { new, two_planes: true, texture: true, .. } = *op
            && (new & 0x3F) as u8 != states::code::NO_ACCESS
        {
            self.add(Counter::PlaneSplits, 1);
        }
        if let TitleOp::Barrier { new, .. } = *op {
            let code = (new & 0x3F) as u8;
            if out.is_empty() && code != states::code::UNORDERED_ACCESS && states::legacy(code, 0).is_none() && code != states::code::NO_ACCESS {
                self.add(Counter::Unmapped, 1);
            }
        }
        for n in &out {
            match n {
                Normalized::Transition { discard, .. } => {
                    self.add(Counter::Transitions, 1);
                    if *discard {
                        self.add(Counter::Discards, 1);
                    }
                }
                Normalized::UavBarrier { .. } => self.add(Counter::UavBarriers, 1),
                Normalized::Deactivate { .. } => self.add(Counter::Deactivations, 1),
                Normalized::GlobalUav => self.add(Counter::GlobalUav, 1),
                Normalized::GlobalOther { .. } => self.add(Counter::GlobalOther, 1),
                Normalized::RootConstants { count, .. } => {
                    self.add(Counter::RootConstants, 1);
                    self.add(Counter::RootConstantWords, u64::from(*count));
                    if *count == 0 {
                        self.add(Counter::RootConstantsEmpty, 1);
                    }
                }
                Normalized::Dispatch(_) => self.add(Counter::Dispatches, 1),
                Normalized::WaitLabel { .. } => self.add(Counter::LabelWaits, 1),
                Normalized::WaitGate { .. } => self.add(Counter::GateWaits, 1),
                Normalized::SignalGate { .. } => self.add(Counter::GateSignals, 1),
                Normalized::WriteLabel { .. } => self.add(Counter::LabelWrites, 1),
                Normalized::WriteBreadcrumb { .. } => self.add(Counter::Breadcrumbs, 1),
                Normalized::FrameLimit { .. } => self.add(Counter::FrameLimits, 1),
                Normalized::Present => self.add(Counter::Presents, 1),
                Normalized::TrackingSwitch { on } => {
                    if !on {
                        self.add(Counter::TrackingOff, 1)
                    }
                }
            }
        }
        (via, out)
    }

    /// One line of all counters.
    pub fn summary(&self) -> String {
        const NAMES: [&str; COUNTERS] = [
            "ops", "via_facade", "facade_without_leaf", "transitions", "uav", "deactivate", "discard", "global_uav",
            "global_other", "root_constants", "root_constant_words", "dispatch", "label_wait", "gate_wait", "gate_signal",
            "label_write", "breadcrumb", "frame_limit", "present", "tracking_off", "unmapped", "plane_splits",
            "facade_label_write", "facade_label_wait", "facade_other", "root_constants_empty",
        ];
        NAMES.iter().enumerate().map(|(i, n)| format!("{n}={}", self.counts[i].load(Ordering::Relaxed))).collect::<Vec<_>>().join(" ")
    }
}

/// The global observer the hooks report to.
pub static OBSERVER: Observer = Observer::new();

/// Whether the context at `ctx` is a graphics-mode context (mode byte != 0).
///
/// # Safety
/// `ctx` is a live engine context.
pub unsafe fn graphics_context(ctx: u64) -> bool {
    // SAFETY: the caller's live context.
    unsafe { ((ctx as usize + layout::MODE) as *const u8).read() != 0 }
}

/// Decodes a facade-style state word into what R1 would record for it (diagnostics: the facade
/// slots pass words, the emitter stored states).
pub fn word_target(word: u16, graphics_context: bool) -> Option<State> {
    let w = StateWord::decode(word);
    states::legacy(states::normalize(w.code, graphics_context), 0)
}
