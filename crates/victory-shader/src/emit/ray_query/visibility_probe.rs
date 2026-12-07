//! Comparison of the production visibility query with a software walk
//! over the same synthetic scene. The native path fetches geometry and
//! signed culling from the actual side buffer by DXR candidate identity.

use super::{Attr, Bin, Cast, Ray, Shader, Term, V, pred, visibility};
use crate::RootType;
use crate::emit::{HostShader, USER_VISIBILITY_HEAP_INDEX, UserData, lower::intersect};

pub(in crate::emit) fn emit(native: bool) -> HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([12, 1, 1]);
    let entry = s.entry;
    let output = s.root_uav_handle(0);
    let lane = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
    let [zero, one, two, three, four] = [0, 1, 2, 3, 4].map(|n| s.m.i32(n));
    let [f0, f1, f2, f3, f10, fneg, fside, f_middle] = [0_f32, 1., 2., 3., 10., -1., 0.75, 2.5]
        .map(|x| s.m.f32(x.to_bits()));
    let is_lane = |s: &mut Shader, n| {
        let n = s.m.i32(n);
        s.m.cmp(entry, pred::EQ, lane, n)
    };
    let reverse_a = is_lane(&mut s, 2);
    let reverse_b = is_lane(&mut s, 3);
    let reverse = s.m.bin(entry, Bin::Or, reverse_a, reverse_b);
    let bound_left = is_lane(&mut s, 4);
    let bound_right = is_lane(&mut s, 5);
    let bounds = s.m.bin(entry, Bin::Or, bound_left, bound_right);
    let outside = is_lane(&mut s, 6);
    let masked = is_lane(&mut s, 7);
    let empty = is_lane(&mut s, 8);
    let middle = is_lane(&mut s, 9);
    let both = is_lane(&mut s, 10);
    let moving_away = is_lane(&mut s, 11);
    let mask_second = is_lane(&mut s, 1);
    let mask_second = s.m.bin(entry, Bin::Or, mask_second, reverse_a);
    let mask = s.m.select(entry, mask_second, two, one);
    let mask = s.m.select(entry, masked, four, mask);
    let mask = s.m.select(entry, both, three, mask);
    let z = s.m.select(entry, reverse, f3, f2);
    let z = s.m.select(entry, bounds, f1, z);
    let z = s.m.select(entry, middle, f_middle, z);
    let z = s.m.select(entry, moving_away, f3, z);
    let side = s.m.select(entry, outside, fside, f0);
    let origin = [side, side, z];
    let backwards = s.m.bin(entry, Bin::Or, reverse, moving_away);
    let direction = [f0, f0, s.m.select(entry, backwards, fneg, f1)];
    let far = s.m.select(entry, bound_right, f2, f10);
    let far = s.m.select(entry, bound_left, f1, far);
    let far = s.m.select(entry, empty, f0, far);

    let (done, hit) = if native {
        s.user_data = 2;
        let constants = s.user_data_handle();
        let slots = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[constants, zero]);
        let scene_slot = s.m.extract(entry, slots, 0);
        let metadata_slot = s.m.extract(entry, slots, 1);
        let flags = s.m.i32(4 | 0x100);
        let ray = Ray { scene_slot, origin, direction, t_min: f0, t_max: far, flags, mask };
        visibility(&mut s, entry, ray, metadata_slot)
    } else {
        let (walk, test, done) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        s.m.terminate(entry, Term::Br(walk));
        let i = s.m.phi(walk, s.t.i32);
        let hit = s.m.phi(walk, s.t.i32);
        let more = s.m.cmp(walk, pred::IULT, i, four);
        s.m.terminate(walk, Term::CondBr(more, test, done));
        let instance = s.m.bin(test, Bin::LShr, i, one);
        let mask_bit = s.m.bin(test, Bin::Shl, one, instance);
        let overlap = s.m.bin(test, Bin::And, mask_bit, mask);
        let enabled = s.m.cmp(test, pred::NE, overlap, zero);
        let primitive = s.m.bin(test, Bin::And, i, one);
        let z = s.m.cast(test, Cast::UiToFp, primitive, s.t.f32);
        let local = [side, side, s.m.bin(test, Bin::Sub, origin[2], f2)];
        let [distance, signed_high] = software_leaf(&mut s, test, local, direction, z);
        let front = s.m.cmp(test, pred::SGT, signed_high, zero);
        let back = s.m.cmp(test, pred::SLT, signed_high, zero);
        let first = s.m.cmp(test, pred::EQ, instance, zero);
        let culled = s.m.select(test, first, back, front);
        let no = s.m.bool(false);
        let not_culled = s.m.cmp(test, pred::EQ, culled, no);
        let lower = s.m.cmp(test, pred::OGE, distance, f0);
        let upper = s.m.cmp(test, pred::OLT, distance, far);
        let clipped = s.m.bin(test, Bin::And, lower, upper);
        let accepted = s.m.bin(test, Bin::And, enabled, not_culled);
        let accepted = s.m.bin(test, Bin::And, accepted, clipped);
        let word = s.m.select(test, accepted, one, zero);
        let next = s.m.bin(test, Bin::Add, i, one);
        let next = s.m.select(test, accepted, four, next);
        s.m.terminate(test, Term::Br(walk));
        s.m.set_phi(i, vec![(zero, entry), (next, test)]);
        s.m.set_phi(hit, vec![(zero, entry), (word, test)]);
        (done, hit)
    };
    let byte = s.m.bin(done, Bin::Mul, lane, four);
    let index = s.m.undef(s.t.i32);
    let mask = s.m.i8(1);
    s.op(done, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
        &[output, byte, index, hit, index, index, index, mask, four]);
    s.m.terminate(done, Term::Ret);
    let user_data = if native {
        (0..2).map(|dword| UserData { index: dword, slot: 0, root: RootType::Other(USER_VISIBILITY_HEAP_INDEX), dword }).collect()
    } else {
        Vec::new()
    };
    HostShader {
        stage: crate::native::HwStage::Cs, dxil: s.finish(), user_data,
        samplers: Vec::new(), static_samplers: Vec::new(), root_cbvs: Vec::new(),
        root_srvs: Vec::new(), root_uavs: vec![0], root_indexed_views: Vec::new(),
    }
}

fn software_leaf(s: &mut Shader, block: usize, origin: [V; 3], direction: [V; 3], z: V) -> [V; 2] {
    let [zero, one, neg] = [0_f32, 1., -1.].map(|x| s.m.f32(x.to_bits()));
    let points = [[neg, neg, z], [zero, one, z], [one, neg, z]];
    let relative = points.map(|p| std::array::from_fn(|i| s.m.bin(block, Bin::Sub, p[i], origin[i])));
    let inverse = direction.map(|d| s.m.bin(block, Bin::SDiv, one, d));
    let [numerator, denominator, ..] = intersect::triangle(s, block, relative, direction, inverse);
    let shift = s.m.i32(16);
    let signed = s.m.bin(block, Bin::AShr, denominator, shift);
    let numerator = s.m.cast(block, Cast::Bitcast, numerator, s.t.f32);
    let denom = s.m.cast(block, Cast::Bitcast, denominator, s.t.f32);
    let recip = s.m.bin(block, Bin::SDiv, one, denom);
    [s.m.bin(block, Bin::Mul, numerator, recip), signed]
}
