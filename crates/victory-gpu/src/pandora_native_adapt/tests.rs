//! Observer scenarios on synthetic engine records: normalization into R1/S1 calls and the
//! facade/leaf dedupe rule.

use super::observer::*;
use super::states::{Selector, StateWord};
use crate::pandora_native_rec::{BindPoint, Subs};
use crate::pandora_native_submit::LabelPred;
use windows::Win32::Graphics::Direct3D12::*;

fn barrier(graphics: bool, texture: bool, two_planes: bool, old: u16, new: u16, selector: Selector) -> TitleOp {
    TitleOp::Barrier {
        graphics_context: graphics,
        object: 0x1000,
        texture,
        two_planes,
        old: StateWord::decode(old).stored(),
        new: StateWord::decode(new).stored(),
        selector,
    }
}

#[test]
fn engine_barriers_normalize_to_recorder_transitions() {
    // RT -> shader read (graphics context, normalized 1): one transition to PIXEL|NON_PIXEL.
    let n = normalize(&barrier(true, true, false, 0x10E, 0x101, Selector::WHOLE));
    assert_eq!(n, vec![Normalized::Transition { object: 0x1000, subs: Subs::All, state: D3D12_RESOURCE_STATES(0xC0), discard: false }]);
    // One subresource: mip 1 slice 2.
    let sel = Selector { w: [1 | 2 << 5, 33, 4 << 12 | 3] };
    let n = normalize(&barrier(true, true, false, 0x105, 0x10E, sel));
    assert_eq!(
        n,
        vec![Normalized::Transition {
            object: 0x1000,
            subs: Subs::Range { mip: 1, mips: 1, slice: 2, slices: 1, plane: 0, planes: 1 },
            state: D3D12_RESOURCE_STATE_RENDER_TARGET,
            discard: false
        }]
    );
    // UAV -> UAV: a UAV barrier; same non-UAV state: nothing.
    assert_eq!(normalize(&barrier(false, true, false, 0x45, 0x45, Selector::WHOLE)), vec![Normalized::UavBarrier { object: 0x1000 }]);
    assert!(normalize(&barrier(true, true, false, 0x10E, 0x10E, Selector::WHOLE)).is_empty());
    // Alias deactivation and activation with DISCARD.
    assert_eq!(normalize(&barrier(true, true, false, 0x10E, 0x11C, Selector::WHOLE)), vec![Normalized::Deactivate { object: 0x1000 }]);
    let act = normalize(&barrier(true, true, false, 0x11C, 0x10E, Selector::WHOLE));
    assert!(matches!(act[0], Normalized::Transition { discard: true, .. }));
    // Buffer: whole resource, combined read state 10 (index + SRV).
    let buf = normalize(&barrier(true, false, false, 0x105, 0x10A, Selector::WHOLE));
    assert_eq!(buf, vec![Normalized::Transition { object: 0x1000, subs: Subs::All, state: D3D12_RESOURCE_STATES(0x2 | 0xC0), discard: false }]);
    // Two-plane depth: 15 -> 20 gives depth read+SRV on plane 0 and depth write on plane 1.
    let ds = normalize(&barrier(true, true, true, 0x10F, 0x114, Selector::WHOLE));
    assert_eq!(ds.len(), 2);
    match (&ds[0], &ds[1]) {
        (Normalized::Transition { subs: Subs::Range { plane: 0, planes: 1, .. }, state: s0, .. }, Normalized::Transition { subs: Subs::Range { plane: 1, .. }, state: s1, .. }) => {
            assert_eq!(s0.0, D3D12_RESOURCE_STATE_DEPTH_READ.0 | 0xC0);
            assert_eq!(*s1, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        }
        other => panic!("{other:?}"),
    }
    // Stencil-only selector on a two-plane target: only plane 1.
    let st = normalize(&barrier(true, true, true, 0x10F, 0x111, Selector { w: [0x10, 33, 1 << 12 | 1] }));
    assert_eq!(st.len(), 1);
    assert!(matches!(st[0], Normalized::Transition { subs: Subs::Range { plane: 1, .. }, state, .. } if state == D3D12_RESOURCE_STATE_DEPTH_WRITE));
    // Present.
    let p = normalize(&barrier(true, true, false, 0x10E, 0x116, Selector::WHOLE));
    assert!(matches!(p[0], Normalized::Transition { state, .. } if state == D3D12_RESOURCE_STATE_PRESENT));
}

#[test]
fn other_operations_normalize_to_their_r1_and_s1_calls() {
    assert_eq!(normalize(&TitleOp::GlobalBarrier { graphics_context: false, old: 5, new: 1 }), vec![Normalized::GlobalUav]);
    assert_eq!(
        normalize(&TitleOp::GlobalBarrier { graphics_context: true, old: 25, new: 3 }),
        vec![Normalized::GlobalOther { sync: (0x200, 0x88), access: (0x400, 0x80) }]
    );
    assert_eq!(
        normalize(&TitleOp::RootConstants { point: BindPoint::Compute, offset: 2, count: 4 }),
        vec![Normalized::RootConstants { point: BindPoint::Compute, offset: 2, count: 4 }]
    );
    assert_eq!(
        normalize(&TitleOp::LabelWait { address: 0x40, value: 9, cpu_gate: false }),
        vec![Normalized::WaitLabel { address: 0x40, pred: LabelPred::Ge(9) }]
    );
    assert_eq!(normalize(&TitleOp::LabelWait { address: 0x40, value: 9, cpu_gate: true }), vec![Normalized::WaitGate { value: 9 }]);
    assert_eq!(normalize(&TitleOp::Limiter { token: 0x0900_0000_0000_0010 }), vec![Normalized::FrameLimit { fence: 9, value: 16 }]);
    assert_eq!(normalize(&TitleOp::Dispatch { groups: [4, 2, 1] }), vec![Normalized::Dispatch([4, 2, 1])]);
    assert_eq!(word_target(0x103, true), Some(D3D12_RESOURCE_STATES(0xC0)));
    assert_eq!(word_target(0x44, false), Some(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
}

#[test]
fn a_facade_slot_that_calls_an_owned_leaf_is_counted_once() {
    let o = Observer::new();
    // Facade +0x248 (B) -> ... -> label wait leaf: one op, attributed to the slot.
    FacadeScope::enter(0x248);
    let (via, n) = o.observe(&TitleOp::LabelWait { address: 0x80, value: 3, cpu_gate: false });
    assert!(FacadeScope::leave(&o));
    assert_eq!(via, Via::Facade(0x248));
    assert_eq!(n.len(), 1);
    // The CPU gate wait reaches the same leaf directly.
    let (via, _) = o.observe(&TitleOp::LabelWait { address: 0x90, value: 1, cpu_gate: true });
    assert_eq!(via, Via::Direct);
    // A facade call that returns early (no leaf) is counted as such, never as an op.
    FacadeScope::enter(0x238);
    assert!(!FacadeScope::leave(&o));
    // Nested scopes: the innermost slot wins.
    FacadeScope::enter(0x238);
    FacadeScope::enter(0x248);
    assert_eq!(o.observe(&TitleOp::PairedWrite { node: 1 }).0, Via::Facade(0x248));
    assert!(FacadeScope::leave(&o));
    assert!(!FacadeScope::leave(&o));
    assert_eq!(o.get(Counter::Ops), 3);
    assert_eq!(o.get(Counter::ViaFacade), 2);
    assert_eq!(o.get(Counter::FacadeWithoutLeaf), 2);
    assert_eq!(o.get(Counter::LabelWaits), 1);
    assert_eq!(o.get(Counter::GateWaits), 1);
    assert_eq!(o.get(Counter::LabelWrites), 1);
    assert!(o.summary().contains("ops=3 via_facade=2 facade_without_leaf=2"));
    // What the scopes held, by kind.
    assert_eq!((o.get(Counter::FacadeLabelWrites), o.get(Counter::FacadeLabelWaits), o.get(Counter::FacadeOther)), (1, 1, 0));
}

#[test]
fn counters_follow_the_normalized_calls() {
    let o = Observer::new();
    o.observe(&barrier(true, true, true, 0x10F, 0x114, Selector::WHOLE));
    o.observe(&barrier(true, true, false, 0x11C, 0x10E, Selector::WHOLE));
    o.observe(&barrier(true, true, false, 0x10E, 0x11C, Selector::WHOLE));
    o.observe(&TitleOp::RootConstants { point: BindPoint::Graphics, offset: 0, count: 6 });
    o.observe(&TitleOp::Tracking { on: false });
    o.observe(&TitleOp::RootConstants { point: BindPoint::Compute, offset: 4, count: 0 });
    assert_eq!(o.get(Counter::RootConstantsEmpty), 1);
    assert_eq!(o.get(Counter::Transitions), 3);
    assert_eq!(o.get(Counter::PlaneSplits), 1);
    assert_eq!(o.get(Counter::Discards), 1);
    assert_eq!(o.get(Counter::Deactivations), 1);
    assert_eq!(o.get(Counter::RootConstantWords), 6);
    assert_eq!(o.get(Counter::TrackingOff), 1);
    assert_eq!(o.get(Counter::Unmapped), 0);
}
