//! Hit fields for surface queries using the source node's triangle test.
//! The decoder's synthetic primitive number identifies a side-buffer row.
//! Material and VBuffer code need the original encoded node words, which
//! can differ even between instances of the same native BLAS generation.

use super::{Attr, Bin, Cast, ProceduralHit, Query, Ray, Shader, Term, V, pred};
use super::{visibility_box_path, visibility_load, visibility_words};
use crate::RootType;
use crate::emit::{HostShader, USER_VISIBILITY_HEAP_INDEX, UserData};

pub(in crate::emit) mod engine;

#[cfg(feature = "diagnostics")]
pub(in crate::emit) use engine::probe as engine_probe;

const HIT_WORDS: usize = 8;

struct Candidate {
    instance: V,
    leaf: V,
    blas_base: V,
    distance: V,
    barycentrics: [V; 2],
    facing: V,
    leaf_flags: V,
}

fn source_fields<const N: usize>(s: &mut Shader, block: usize, metadata: V, byte: V, offset: u32) -> [V; N] {
    let offset = s.m.i32(offset);
    let byte = s.m.bin(block, Bin::Add, byte, offset);
    let record = visibility_load(s, block, metadata, byte, N as u8);
    std::array::from_fn(|i| {
        let word = s.m.extract(block, record, i as u32);
        s.m.cast(block, Cast::Bitcast, word, s.t.i32)
    })
}

/// A closest-hit reduction for a pure candidate predicate, with a unique
/// closest accepted surface. The caller must establish that clipping source
/// boxes by the carried extent cannot change the selected surface. Walks
/// with order-dependent acceptance or auxiliary distance reductions need to
/// consume candidates separately.
fn closest(
    s: &mut Shader, entry: usize, ray: Ray, metadata_slot: V,
    material: impl FnOnce(&mut Shader, usize, &Candidate) -> (usize, V),
) -> (usize, [V; HIT_WORDS]) {
    let zero = s.m.i32(0);
    let one = s.m.i32(1);
    let f1 = s.m.f32(1_f32.to_bits());
    let (minimum, maximum) = (ray.t_min, ray.t_max);
    let mask = ray.mask;
    let (begin, exit) = (s.m.new_block(), s.m.new_block());
    let active = s.m.cmp(entry, pred::OLT, minimum, maximum);
    let active = ray.origin.into_iter().chain(ray.direction).fold(active, |active, component| {
        let ordered = s.m.cmp(entry, pred::ORD, component, component);
        s.m.bin(entry, Bin::And, active, ordered)
    });
    s.m.terminate(entry, Term::CondBr(active, begin, exit));
    let metadata = s.heap_handle_at(begin, metadata_slot, false, false, (11, 0), true);
    s.flags |= super::flags::RAW_BUFFERS;
    let (done, words) = Query::trace_procedural(s, begin, ray, [zero; HIT_WORDS], |s, test, query| {
        let triangle = visibility_words(s, test, metadata, query);
        let [instance, flags, control, blas_base] = source_fields(s, test, metadata, triangle.instance_byte, 8);
        let [leaf, leaf_flags] = source_fields(s, test, metadata, triangle.leaf_byte, 40);
        let [numerator, denominator, u, v] = triangle.hit;
        let den = s.m.cast(test, Cast::Bitcast, denominator, s.t.f32);
        let reciprocal = s.m.bin(test, Bin::SDiv, f1, den);
        let normalize = |s: &mut Shader, bits| {
            let value = s.m.cast(test, Cast::Bitcast, bits, s.t.f32);
            s.m.bin(test, Bin::Mul, value, reciprocal)
        };
        let distance = normalize(s, numerator);
        let barycentrics = [normalize(s, u), normalize(s, v)];

        let high_byte = s.m.i32(24);
        let parity_shift = s.m.i32(25);
        let signed_shift = s.m.i32(16);
        let instance_mask = s.m.bin(test, Bin::LShr, flags, high_byte);
        let included = s.m.bin(test, Bin::And, mask, instance_mask);
        let included = s.m.cmp(test, pred::NE, included, zero);
        // The low two bits of the control byte select the cull sign and
        // its enable. The same parity bit flips the encoded facing byte.
        let control_enable = s.m.bin(test, Bin::LShr, control, high_byte);
        let control_enable = s.m.bin(test, Bin::And, control_enable, one);
        let cull_enabled = s.m.cmp(test, pred::EQ, control_enable, zero);
        let parity = s.m.bin(test, Bin::LShr, control, parity_shift);
        let parity = s.m.bin(test, Bin::And, parity, one);
        let flipped = s.m.cmp(test, pred::NE, parity, zero);
        let signed = s.m.bin(test, Bin::AShr, denominator, signed_shift);
        let positive = s.m.cmp(test, pred::SGT, signed, zero);
        let negative = s.m.cmp(test, pred::SLT, signed, zero);
        let culled = s.m.select(test, flipped, negative, positive);
        let culled = s.m.bin(test, Bin::And, cull_enabled, culled);
        let no = s.m.bool(false);
        let visible_side = s.m.cmp(test, pred::EQ, culled, no);
        let lower = s.m.cmp(test, pred::OGE, distance, minimum);
        let upper = s.m.cmp(test, pred::OLT, distance, maximum);
        let in_range = s.m.bin(test, Bin::And, lower, upper);
        let eligible = s.m.bin(test, Bin::And, included, visible_side);
        let eligible = s.m.bin(test, Bin::And, eligible, in_range);
        let seven = s.m.i32(7);
        let paired_bit = s.m.i32(1 << 7);
        let kind = s.m.bin(test, Bin::And, leaf, seven);
        let first = s.m.cmp(test, pred::EQ, kind, zero);
        let paired = s.m.bin(test, Bin::And, leaf_flags, paired_bit);
        let paired = s.m.cmp(test, pred::NE, paired, zero);
        let advance = s.m.bin(test, Bin::And, first, paired);
        let surface = s.m.cmp(test, pred::EQ, advance, no);
        let eligible = s.m.bin(test, Bin::And, eligible, surface);
        let (tested, reached) = visibility_box_path(s, test, metadata, [triangle.base, triangle.path],
            (triangle.origin, triangle.inverse, maximum), eligible);

        let (candidate, join) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(tested, Term::CondBr(reached, candidate, join));
        let fzero = s.m.f32(0);
        let positive = s.m.cmp(candidate, pred::OGT, reciprocal, fzero);
        let [front, back] = [0xff, 0xfe].map(|n| s.m.i32(n));
        let side = s.m.select(candidate, positive, front, back);
        let facing = s.m.bin(candidate, Bin::Xor, side, parity);
        let hit = Candidate { instance, leaf, blas_base, distance, barycentrics, facing, leaf_flags };
        let (material_end, accepted) = material(s, candidate, &hit);
        let [distance_bits, u, v] = [hit.distance, hit.barycentrics[0], hit.barycentrics[1]]
            .map(|value| s.m.cast(material_end, Cast::Bitcast, value, s.t.i32));
        let record = [one, hit.instance, hit.leaf, hit.blas_base, distance_bits, u, v, hit.facing];
        s.m.terminate(material_end, Term::Br(join));
        let accepted_at_join = s.m.phi(join, s.t.i1);
        s.m.set_phi(accepted_at_join, vec![(no, tested), (accepted, material_end)]);
        let words = record.map(|value| {
            let result = s.m.phi(join, s.t.i32);
            s.m.set_phi(result, vec![(zero, tested), (value, material_end)]);
            result
        });
        (join, ProceduralHit { distance, accepted: accepted_at_join, words })
    });
    s.m.terminate(done, Term::Br(exit));
    let words = words.map(|word| {
        let result = s.m.phi(exit, s.t.i32);
        s.m.set_phi(result, vec![(zero, entry), (word, done)]);
        result
    });
    (exit, words)
}

/// A synthetic surface query whose alpha is derived from the candidate's
/// interpolant. The fixture walks packed source boxes and leaves as its
/// reference, including the selector order and the packed facing byte.
pub(in crate::emit) fn probe() -> HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([13, 1, 1]);
    s.user_data = 2;
    let entry = s.entry;
    let output = s.root_uav_handle(0);
    let constants = s.user_data_handle();
    let [zero, one, two, three, four] = [0, 1, 2, 3, 4].map(|n| s.m.i32(n));
    let slots = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[constants, zero]);
    let scene_slot = s.m.extract(entry, slots, 0);
    let metadata_slot = s.m.extract(entry, slots, 1);
    let lane = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
    let is_lane = |s: &mut Shader, n| {
        let n = s.m.i32(n);
        s.m.cmp(entry, pred::EQ, lane, n)
    };
    let [f0, f1, f2, f5, f10, fnegative, fedge, fguard] = [0_f32, 1., 2., 5., 10., -1., -0.75, 3.]
        .map(|x| s.m.f32(x.to_bits()));
    let reverse_a = is_lane(&mut s, 4);
    let reverse_b = is_lane(&mut s, 5);
    let reverse = s.m.bin(entry, Bin::Or, reverse_a, reverse_b);
    let zero_t = is_lane(&mut s, 6);
    let cutoff = is_lane(&mut s, 7);
    let outside = is_lane(&mut s, 8);
    let edge = is_lane(&mut s, 9);
    let empty = is_lane(&mut s, 10);
    let short = is_lane(&mut s, 11);
    let long = is_lane(&mut s, 12);
    let guarded = s.m.bin(entry, Bin::Or, short, long);
    let second = is_lane(&mut s, 3);
    let second = s.m.bin(entry, Bin::Or, second, reverse_b);
    let none = is_lane(&mut s, 2);
    let both = s.m.cmp(entry, pred::EQ, lane, one);
    let mask = s.m.select(entry, second, two, one);
    let mask = s.m.select(entry, none, four, mask);
    let mask = s.m.select(entry, both, three, mask);
    let z = s.m.select(entry, reverse, f5, f0);
    let at_instance = s.m.bin(entry, Bin::Or, zero_t, guarded);
    let z = s.m.select(entry, at_instance, f2, z);
    let x = s.m.select(entry, outside, f2, f0);
    let x = s.m.select(entry, guarded, fguard, x);
    let y = s.m.select(entry, edge, fedge, f0);
    let direction = [f0, f0, s.m.select(entry, reverse, fnegative, f1)];
    let t_max = s.m.select(entry, cutoff, f2, f10);
    let t_max = s.m.select(entry, short, f1, t_max);
    let t_max = s.m.select(entry, empty, f0, t_max);
    let flags = s.m.i32(0x100); // Procedural leaves only.
    let ray = Ray { scene_slot, origin: [x, y, z], direction, t_min: f0, t_max, flags, mask };
    let (done, words) = closest(&mut s, entry, ray, metadata_slot, |s, block, hit| {
        let sampled = s.m.i32(1 << 10);
        let marked = s.m.bin(block, Bin::And, hit.leaf_flags, sampled);
        let opaque = s.m.cmp(block, pred::EQ, marked, zero);
        let threshold = s.m.f32(0.25_f32.to_bits());
        let covered = s.m.cmp(block, pred::OGE, hit.barycentrics[0], threshold);
        (block, s.m.bin(block, Bin::Or, opaque, covered))
    });
    let stride = s.m.i32(HIT_WORDS as u32 * 4);
    let first = s.m.bin(done, Bin::Mul, lane, stride);
    let sixteen = s.m.i32(16);
    let second = s.m.bin(done, Bin::Add, first, sixteen);
    let index = s.m.undef(s.t.i32);
    let mask = s.m.i8(15);
    for (at, words) in [(first, &words[..4]), (second, &words[4..])] {
        s.op(done, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
            &[output, at, index, words[0], words[1], words[2], words[3], mask, four]);
    }
    s.m.terminate(done, Term::Ret);
    let user_data = (0..2).map(|dword| UserData {
        index: dword, slot: 0, root: RootType::Other(USER_VISIBILITY_HEAP_INDEX), dword,
    }).collect();
    HostShader {
        stage: crate::native::HwStage::Cs, dxil: s.finish(), user_data,
        samplers: Vec::new(), static_samplers: Vec::new(), root_cbvs: Vec::new(),
        root_srvs: Vec::new(), root_uavs: vec![0], root_indexed_views: Vec::new(),
    }
}
