//! Reduce the near alpha probe's tagged class and opaque cutoff from
//! native candidates and the material buffer the engine bound.

use super::{Attr, Bin, Cast, Ray, Shader, Term, TriangleReduction, V, pred, positive_inclusive_min, published_scene, visibility_load};
use pandora_shader_abi::ray_geometry;

fn word(s: &mut Shader, block: usize, handle: V, byte: V) -> V {
    let words = visibility_load(s, block, handle, byte, 1);
    let word = s.m.extract(block, words, 0);
    s.m.cast(block, Cast::Bitcast, word, s.t.i32)
}

/// A streamed selection can contain repeated authored ordinals with
/// different leaf flags. Index both of its planes by the DXR occurrence.
pub(super) fn leaf_metadata(s: &mut Shader, entry: usize, metadata: V, instance: V, geometry: V, primitive: V) -> (usize, [V; 2]) {
    let [zero, selection, inputs, four, stride, flag_offset] =
        [0, 1, ray_geometry::SCENE_INPUTS, 4, ray_geometry::ROW_BYTES, ray_geometry::FLAGS_OFFSET].map(|n| s.m.i32(n));
    let instance_byte = s.m.bin(entry, Bin::Mul, instance, four);
    let selection = s.m.bin(entry, Bin::Add, metadata, selection);
    let selections = s.heap_handle_at(entry, selection, false, false, (11, 0), true);
    let selection = word(s, entry, selections, instance_byte);
    let mapped = s.m.cmp(entry, pred::NE, selection, zero);
    let (streamed, regular, join) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
    s.m.terminate(entry, Term::CondBr(mapped, streamed, regular));

    let map = s.heap_handle_at(streamed, selection, false, true, (11, 0), true);
    let first = word(s, streamed, map, zero);
    let displacement_byte = s.m.bin(streamed, Bin::Sub, first, four);
    let displacement = word(s, streamed, map, displacement_byte);
    let geometry_byte = s.m.bin(streamed, Bin::Mul, geometry, four);
    let start = word(s, streamed, map, geometry_byte);
    let offset = s.m.bin(streamed, Bin::Mul, primitive, four);
    let ordinal_byte = s.m.bin(streamed, Bin::Add, start, offset);
    let authored = word(s, streamed, map, ordinal_byte);
    let byte = s.m.bin(streamed, Bin::Add, ordinal_byte, displacement);
    let streamed_flags = word(s, streamed, map, byte);
    s.m.terminate(streamed, Term::Br(join));

    let inputs = s.m.bin(regular, Bin::Add, metadata, inputs);
    let inputs = s.heap_handle_at(regular, inputs, false, false, (11, 0), true);
    let geometry_table = word(s, regular, inputs, instance_byte);
    let geometry_table = s.heap_handle_at(regular, geometry_table, false, true, (11, 0), true);
    let row = s.m.bin(regular, Bin::Mul, geometry, stride);
    let byte = s.m.bin(regular, Bin::Add, row, flag_offset);
    let regular_flags = word(s, regular, geometry_table, byte);
    s.m.terminate(regular, Term::Br(join));

    let flags = s.m.phi(join, s.t.i32);
    s.m.set_phi(flags, vec![(streamed_flags, streamed), (regular_flags, regular)]);
    let ordinal = s.m.phi(join, s.t.i32);
    s.m.set_phi(ordinal, vec![(authored, streamed), (primitive, regular)]);
    (join, [flags, ordinal])
}

pub(in crate::emit) struct Scene<const N: usize> {
    entry: usize,
    begin: usize,
    exit: usize,
    reduction: TriangleReduction<N>,
    metadata: V,
    minimum: V,
}

pub(in crate::emit) struct Candidate {
    pub block: usize,
    pub eligible: V,
    pub material_eligible: V,
    pub material_row: V,
    pub distance: V,
    class: V,
    pub instance_id: V,
    instance: V,
    pub geometry: V,
    pub control: V,
    pub primitive: V,
    front: V,
    pub weights: [V; 2],
}

impl<const N: usize> Scene<N> {
    pub fn begin(s: &mut Shader, entry: usize, ray: Ray, key: [V; 2], initial: [V; N]) -> Self {
        Self::begin_with_interval(s, entry, ray, key, initial, false)
    }

    pub fn begin_with_interval(s: &mut Shader, entry: usize, mut ray: Ray, key: [V; 2],
        initial: [V; N], inclusive_min: bool) -> Self {
        let minimum = ray.t_min;
        s.flags |= super::flags::RAW_BUFFERS;
        let (begin, exit) = (s.m.new_block(), s.m.new_block());
        let active = s.m.cmp(entry, pred::OLT, ray.t_min, ray.t_max);
        let zero = s.m.i32(0);
        let bound = s.m.cmp(entry, pred::NE, ray.scene_slot, zero);
        let active = s.m.bin(entry, Bin::And, active, bound);
        let active = ray.origin.into_iter().chain(ray.direction).fold(active, |active, component| {
            let ordered = s.m.cmp(entry, pred::ORD, component, component);
            s.m.bin(entry, Bin::And, active, ordered)
        });
        s.m.terminate(entry, Term::CondBr(active, begin, exit));
        let (trace, scene, metadata) = published_scene(s, begin, exit, ray.scene_slot, key, false);
        ray.scene_slot = scene;
        if inclusive_min {
            // Built-in triangles test an open interval. Widen a positive
            // lower bound by one float and recheck the authored minimum.
            let zero = s.m.f32(0);
            let positive = s.m.cmp(trace, pred::OGT, minimum, zero);
            let preceding = positive_inclusive_min(s, trace, minimum);
            ray.t_min = s.m.select(trace, positive, preceding, zero);
        }
        let reduction = TriangleReduction::begin(s, trace, ray, initial);
        Self { entry, begin, exit, reduction, metadata, minimum }
    }

    pub fn candidate(&self, s: &mut Shader, opaque: usize, class_gate: bool) -> Candidate {
        self.candidate_with_facing(s, opaque, class_gate, true)
    }

    fn candidate_with_facing(&self, s: &mut Shader, opaque: usize, class_gate: bool, test_facing: bool) -> Candidate {
        let candidate = self.reduction.test;
        let query = &self.reduction.query;
        let instance = query.word(s, candidate, 201); // CandidateInstanceIndex
        let geometry = query.word(s, candidate, 203); // CandidateGeometryIndex
        let primitive = query.word(s, candidate, 204); // CandidatePrimitiveIndex
        let (block, [leaf_flags, primitive]) = leaf_metadata(s, candidate, self.metadata, instance, geometry, primitive);
        let distance = s.op(block, "rayQuery_StateScalar.f32", Attr::ReadOnly, s.t.f32, 199, &[query.0]);
        let front = s.op(block, "rayQuery_StateScalar.i1", Attr::ReadOnly, s.t.i1, 191, &[query.0]);
        let weights = [0, 1].map(|i| query.barycentric(s, block, false, i));
        let instances = s.heap_handle_at(block, self.metadata, false, false, (11, 0), true);
        let [zero, one, three, stride, toggle, winding, cull_bits, class_shift, id_mask, class_mask] =
            [0, 1, 3, 16, 1 << 24, 1 << 25, 3 << 24, 26, 0x00ff_ffff, 0x3ff].map(|n| s.m.i32(n));
        let row = s.m.bin(block, Bin::Mul, instance, stride);
        let record = visibility_load(s, block, instances, row, 2);
        let [id, control] = [0, 1].map(|i| {
            let field = s.m.extract(block, record, i);
            s.m.cast(block, Cast::Bitcast, field, s.t.i32)
        });
        let contribution = s.m.bin(block, Bin::And, control, id_mask);
        let material_row = s.m.bin(block, Bin::Add, contribution, geometry);
        let class = s.m.bin(block, Bin::And, id, class_mask);

        // The source face weight is +1/-1 from flag bit 1, or zero
        // when flag bit 0 disables culling. Undo the DXR winding flip
        // before applying that signed weight to the authored facing.
        let disabled = s.m.bin(block, Bin::And, control, toggle);
        let disabled = s.m.cmp(block, pred::NE, disabled, zero);
        let signed = s.m.bin(block, Bin::Xor, control, toggle);
        let signed = s.m.bin(block, Bin::And, signed, cull_bits);
        let signed = s.m.select(block, disabled, zero, signed);
        let reversed = s.m.bin(block, Bin::And, control, winding);
        let reversed = s.m.cmp(block, pred::NE, reversed, zero);
        let culled = query.signed_face_cull(s, block, signed, (24, 2), reversed);
        let no = s.m.bool(false);
        let facing = s.m.cmp(block, pred::EQ, culled, no);
        let instance_class = s.m.bin(block, Bin::LShr, control, class_shift);
        let instance_class = s.m.bin(block, Bin::And, instance_class, three);
        let marker = s.m.bin(block, Bin::And, leaf_flags, one);
        let route = s.m.bin(block, Bin::Or, instance_class, marker);
        let material = s.m.cmp(block, pred::NE, route, one);
        let lower = s.m.cmp(block, pred::OGE, distance, self.minimum);
        let opaque = s.m.cast(block, Cast::Bitcast, self.reduction.state[opaque], s.t.f32);
        let upper = s.m.cmp(block, pred::OLT, distance, opaque);
        let inside = s.m.bin(block, Bin::And, lower, upper);
        let eligible = if test_facing { s.m.bin(block, Bin::And, facing, inside) } else { inside };
        let material_eligible = s.m.bin(block, Bin::And, eligible, material);
        let eligible = if class_gate { material_eligible } else { eligible };
        Candidate { block, eligible, material_eligible, material_row, distance, class, instance_id: id, instance, geometry, control, primitive, front, weights }
    }

    fn finish(self, s: &mut Shader, end: usize, accepted: V, next: [V; N]) -> (usize, [V; N]) {
        let initial = self.reduction.initial;
        let (_, done, result) = self.reduction.finish(s, end, accepted, next);
        s.m.terminate(done, Term::Br(self.exit));
        let outputs = std::array::from_fn(|i| {
            let value = s.m.phi(self.exit, s.t.i32);
            s.m.set_phi(value, vec![(initial[i], self.entry), (initial[i], self.begin), (result[i], done)]);
            value
        });
        (self.exit, outputs)
    }
}

pub(in crate::emit) const DEFERRED_WORDS: usize = crate::traversal::probe::DEFERRED_REGS.len() + 3;

impl Scene<8> {
    pub fn shadow_mask(self, s: &mut Shader, end: usize, accepted: V, hit: Candidate) -> (usize, [V; 8]) {
        let t = s.m.cast(end, Cast::Bitcast, hit.distance, s.t.i32);
        let [u, v] = hit.weights.map(|f| s.m.cast(end, Cast::Bitcast, f, s.t.i32));
        let [marker, front, back] = [1, 254, 255].map(|n| s.m.i32(n));
        let face = s.m.select(end, hit.front, front, back);
        let next = [t, u, v, marker, face, hit.control, hit.geometry, hit.primitive];
        let next = std::array::from_fn(|i| s.m.select(end, accepted, next[i], self.reduction.state[i]));
        self.finish(s, end, accepted, next)
    }

    pub fn collision_candidate(&self, s: &mut Shader) -> Candidate {
        self.candidate_with_facing(s, 0, false, false)
    }

    pub fn collision(self, s: &mut Shader, end: usize, accepted: V, hit: Candidate) -> (usize, [V; 8]) {
        let t = s.m.cast(end, Cast::Bitcast, hit.distance, s.t.i32);
        let [u, v] = hit.weights.map(|f| s.m.cast(end, Cast::Bitcast, f, s.t.i32));
        let marker = s.m.i32(1);
        let next = [t, u, v, marker, hit.control, hit.geometry, hit.instance, hit.primitive];
        let next = std::array::from_fn(|i| s.m.select(end, accepted, next[i], self.reduction.state[i]));
        self.finish(s, end, accepted, next)
    }
}

impl Scene<DEFERRED_WORDS> {
    /// The deferred gather selects one closest hit with no material gate.
    /// Retain the winning geometry, source instance and authored primitive
    /// together through the resolve's descriptor and class lookups.
    pub fn deferred(self, s: &mut Shader, hit: Candidate) -> (usize, [V; DEFERRED_WORDS]) {
        let end = hit.block;
        let [distance, face, u, v, geometry, instance, primitive] = self.reduction.state;
        let [front, back] = [254, 255].map(|n| s.m.i32(n));
        let [hit_u, hit_v] = hit.weights.map(|f| s.m.cast(end, Cast::Bitcast, f, s.t.i32));
        let hit_face = s.m.select(end, hit.front, front, back);
        let hit_distance = s.m.cast(end, Cast::Bitcast, hit.distance, s.t.i32);
        let next = [(hit_distance, distance), (hit_face, face), (hit_u, u), (hit_v, v),
            (hit.geometry, geometry), (hit.instance, instance), (hit.primitive, primitive)]
            .map(|(new, old)| s.m.select(end, hit.eligible, new, old));
        self.finish(s, end, hit.eligible, next)
    }
}

impl Scene<3> {
    pub fn planar(self, s: &mut Shader, end: usize, hit: Candidate, flags: V) -> (usize, [V; 3]) {
        let [distance, present, primitive] = self.reduction.state;
        let kinds = gather_classes(s, end, flags, hit.material_eligible);
        let accepted = opaque_candidate(s, end, hit.eligible, kinds.ordinary, kinds.tagged);
        let hit_distance = s.m.cast(end, Cast::Bitcast, hit.distance, s.t.i32);
        let one = s.m.i32(1);
        let shift = s.m.i32(8);
        let ordinal = s.m.bin(end, Bin::Shl, hit.primitive, shift);
        let ordinal = s.m.bin(end, Bin::Or, ordinal, one);
        let next = [
            s.m.select(end, accepted, hit_distance, distance),
            s.m.select(end, accepted, one, present),
            s.m.select(end, accepted, ordinal, primitive),
        ];
        self.finish(s, end, accepted, next)
    }

    pub fn tagged(self, s: &mut Shader, end: usize, hit: Candidate, flags: V) -> (usize, [V; 3]) {
        let [opaque, tagged, class] = self.reduction.state;
        let kinds = gather_classes(s, end, flags, hit.material_eligible);
        let update_opaque = opaque_candidate(s, end, hit.eligible, kinds.ordinary, kinds.tagged);
        let tagged_bound = s.m.cast(end, Cast::Bitcast, tagged, s.t.f32);
        let update_tagged = s.m.cmp(end, pred::OLT, hit.distance, tagged_bound);
        let update_tagged = s.m.bin(end, Bin::And, kinds.tagged, update_tagged);
        let update_tagged = s.m.bin(end, Bin::And, update_tagged, kinds.ordinary);
        let distance = s.m.cast(end, Cast::Bitcast, hit.distance, s.t.i32);
        let next = [s.m.select(end, update_opaque, distance, opaque),
            s.m.select(end, update_tagged, distance, tagged),
            s.m.select(end, update_tagged, hit.class, class)];
        self.finish(s, end, update_opaque, next)
    }

    /// Both follow-up screen rays distinguish the nearest back face from
    /// the front-face distance. Their resolve only tests the back marker.
    pub fn screen_occlusion(self, s: &mut Shader, hit: Candidate) -> (usize, [V; 3]) {
        let b = hit.block;
        let [back, front, marker] = self.reduction.state;
        let one = s.m.i32(1);
        let no = s.m.bool(false);
        let is_back = s.m.cmp(b, pred::EQ, hit.front, no);
        let update_back = s.m.bin(b, Bin::And, hit.eligible, is_back);
        let front_bound = s.m.cast(b, Cast::Bitcast, front, s.t.f32);
        let closer = s.m.cmp(b, pred::OLT, hit.distance, front_bound);
        let update_front = s.m.bin(b, Bin::And, hit.front, closer);
        let update_front = s.m.bin(b, Bin::And, hit.eligible, update_front);
        let distance = s.m.cast(b, Cast::Bitcast, hit.distance, s.t.i32);
        let next = [s.m.select(b, update_back, distance, back), s.m.select(b, update_front, distance, front),
            s.m.select(b, update_back, one, marker)];
        self.finish(s, b, update_back, next)
    }
}

const GATHER_STATE: usize = crate::traversal::probe::GATHER_STATE_REGS.len();
pub(in crate::emit) const GATHER_WORDS: usize = GATHER_STATE + 4;
pub(in crate::emit) const SCREEN_GATHER_WORDS: usize = crate::traversal::probe::SCREEN_GATHER_REGS.len() + 4;

struct GatherClasses {
    ordinary: V,
    tagged: V,
    group: V,
    special: V,
    blocked: V,
}

fn gather_classes(s: &mut Shader, block: usize, flags: V, admitted: V) -> GatherClasses {
    let zero = s.m.i32(0);
    let [unblocked, standard, ordinary, tagged, group_enabled] =
        [(0x1000, pred::EQ), (0x0800, pred::EQ), (0x3c000, pred::EQ), (0x200, pred::NE),
            (0x20000, pred::EQ)].map(|(bits, comparison)| {
            let bits = s.m.i32(bits);
            let flag = s.m.bin(block, Bin::And, flags, bits);
            s.m.cmp(block, comparison, flag, zero)
        });
    let yes = s.m.bool(true);
    let enabled = s.m.bin(block, Bin::And, admitted, unblocked);
    let classified = s.m.bin(block, Bin::And, enabled, standard);
    let group = s.m.bin(block, Bin::Xor, ordinary, yes);
    let group = s.m.bin(block, Bin::And, classified, group);
    let group = s.m.bin(block, Bin::And, group, group_enabled);
    let special = s.m.bin(block, Bin::Xor, standard, yes);
    let special = s.m.bin(block, Bin::And, enabled, special);
    let blocked = s.m.bin(block, Bin::Xor, unblocked, yes);
    let blocked = s.m.bin(block, Bin::And, admitted, blocked);
    let ordinary = s.m.bin(block, Bin::And, classified, ordinary);
    GatherClasses { ordinary, tagged, group, special, blocked }
}

/// The material branch restores the old hit when its ordinary path
/// writes the rejection sentinel. The route that skips material reads
/// still reaches the candidate's distance and identity writes.
fn opaque_candidate(s: &mut Shader, block: usize, eligible: V, ordinary: V, tagged: V) -> V {
    let yes = s.m.bool(true);
    let untagged = s.m.bin(block, Bin::Xor, tagged, yes);
    let rejected = s.m.bin(block, Bin::And, ordinary, untagged);
    let selected = s.m.bin(block, Bin::Xor, rejected, yes);
    s.m.bin(block, Bin::And, eligible, selected)
}

impl Scene<SCREEN_GATHER_WORDS> {
    pub fn screen_gather(self, s: &mut Shader, end: usize, hit: Candidate, flags: V, special_class_bias: u32)
        -> (usize, [V; SCREEN_GATHER_WORDS])
    {
        let [u, v, opaque, tagged, special, special_class, face, blocked, group, group_word, tag,
            control, geometry, instance, primitive] = self.reduction.state;
        let [bias, shift, front, back, packed, primitive_mask, group_bit] =
            [special_class_bias, 15, 254, 255, 0x4000, 0x7fff_8000, 0x8000_0000].map(|n| s.m.i32(n));
        let GatherClasses { ordinary: ordinary_hit, tagged: tagged_material, group: group_hit,
            special: special_hit, blocked: blocked_hit } = gather_classes(s, end, flags, hit.material_eligible);
        let closer = |s: &mut Shader, bound, condition| {
            let bound = s.m.cast(end, Cast::Bitcast, bound, s.t.f32);
            let cmp = s.m.cmp(end, pred::OLT, hit.distance, bound);
            s.m.bin(end, Bin::And, condition, cmp)
        };
        let update_blocked = closer(s, blocked, blocked_hit);
        let update_special = closer(s, special, special_hit);
        let update_group = closer(s, group, group_hit);
        let update_tagged = s.m.bin(end, Bin::And, ordinary_hit, tagged_material);
        let update_tagged = closer(s, tagged, update_tagged);
        let update_opaque = opaque_candidate(s, end, hit.eligible, ordinary_hit, tagged_material);

        let distance = s.m.cast(end, Cast::Bitcast, hit.distance, s.t.i32);
        let [hit_u, hit_v] = hit.weights.map(|f| s.m.cast(end, Cast::Bitcast, f, s.t.i32));
        let hit_face = s.m.select(end, hit.front, front, back);
        let group_primitive = s.m.bin(end, Bin::Shl, hit.primitive, shift);
        let group_primitive = s.m.bin(end, Bin::And, group_primitive, primitive_mask);
        let group_payload = s.m.bin(end, Bin::Or, group_primitive, hit.material_row);
        let group_payload = s.m.bin(end, Bin::Or, group_payload, packed);
        let high = s.m.bin(end, Bin::And, group_word, group_bit);
        let group_payload = s.m.bin(end, Bin::Or, high, group_payload);
        let special_payload = s.m.bin(end, Bin::Add, hit.class, bias);
        let next = [
            s.m.select(end, update_opaque, hit_u, u), s.m.select(end, update_opaque, hit_v, v),
            s.m.select(end, update_opaque, distance, opaque), s.m.select(end, update_tagged, distance, tagged),
            s.m.select(end, update_special, distance, special), s.m.select(end, update_special, special_payload, special_class),
            s.m.select(end, update_opaque, hit_face, face), s.m.select(end, update_blocked, distance, blocked),
            s.m.select(end, update_group, distance, group), s.m.select(end, update_group, group_payload, group_word),
            s.m.select(end, update_tagged, hit.class, tag), s.m.select(end, update_opaque, hit.control, control),
            s.m.select(end, update_opaque, hit.geometry, geometry), s.m.select(end, update_opaque, hit.instance, instance),
            s.m.select(end, update_opaque, hit.primitive, primitive),
        ];
        self.finish(s, end, update_opaque, next)
    }
}

impl Scene<GATHER_WORDS> {
    pub fn gather(self, s: &mut Shader, end: usize, hit: Candidate, [flags, secondary]: [V; 2]) -> (usize, [V; GATHER_WORDS]) {
        let [u, v, opaque, tagged, cap, special, special_class, face, blocked, group, group_word, tag,
            control, geometry, instance, primitive] = self.reduction.state;
        let [zero, one, shift, front, back, packed] = [0, 1, 15, 254, 255, 0x4000].map(|n| s.m.i32(n));
        let GatherClasses { ordinary: ordinary_hit, tagged: tagged_material, group: group_hit,
            special: special_hit, blocked: blocked_hit } = gather_classes(s, end, flags, hit.material_eligible);
        let two_sided = s.m.i32(0x100);
        let two_sided = s.m.bin(end, Bin::And, flags, two_sided);
        let two_sided = s.m.cmp(end, pred::NE, two_sided, zero);
        let yes = s.m.bool(true);

        let closer = |s: &mut Shader, bound, condition| {
            let bound = s.m.cast(end, Cast::Bitcast, bound, s.t.f32);
            let cmp = s.m.cmp(end, pred::OLT, hit.distance, bound);
            s.m.bin(end, Bin::And, condition, cmp)
        };
        let update_blocked = closer(s, blocked, blocked_hit);
        let update_special = closer(s, special, special_hit);
        let update_group = closer(s, group, group_hit);
        let update_tagged = s.m.bin(end, Bin::And, ordinary_hit, tagged_material);
        let update_tagged = closer(s, tagged, update_tagged);
        let front_or_two_sided = s.m.bin(end, Bin::Or, hit.front, two_sided);
        let rejects_untagged = s.m.bin(end, Bin::And, ordinary_hit, front_or_two_sided);
        let update_opaque = opaque_candidate(s, end, hit.eligible, rejects_untagged, tagged_material);
        let cap_flag = s.m.i32(4);
        let cap_flag = s.m.bin(end, Bin::And, secondary, cap_flag);
        let cap_flag = s.m.cmp(end, pred::NE, cap_flag, zero);
        let cap_disabled = s.m.bin(end, Bin::Or, front_or_two_sided, tagged_material);
        let cap_disabled = s.m.bin(end, Bin::Or, cap_disabled, cap_flag);
        let cap_hit = s.m.bin(end, Bin::Xor, cap_disabled, yes);
        let cap_hit = s.m.bin(end, Bin::And, ordinary_hit, cap_hit);
        let update_cap = closer(s, cap, cap_hit);

        let distance = s.m.cast(end, Cast::Bitcast, hit.distance, s.t.i32);
        let [hit_u, hit_v] = hit.weights.map(|f| s.m.cast(end, Cast::Bitcast, f, s.t.i32));
        let hit_face = s.m.select(end, hit.front, front, back);
        let group_primitive = s.m.bin(end, Bin::Shl, hit.primitive, shift);
        let group_payload = s.m.bin(end, Bin::Or, group_primitive, hit.material_row);
        let group_payload = s.m.bin(end, Bin::Or, group_payload, packed);
        let special_payload = s.m.bin(end, Bin::Add, hit.class, one);
        let next = [
            s.m.select(end, update_opaque, hit_u, u), s.m.select(end, update_opaque, hit_v, v),
            s.m.select(end, update_opaque, distance, opaque), s.m.select(end, update_tagged, distance, tagged),
            s.m.select(end, update_cap, distance, cap), s.m.select(end, update_special, distance, special),
            s.m.select(end, update_special, special_payload, special_class), s.m.select(end, update_opaque, hit_face, face),
            s.m.select(end, update_blocked, distance, blocked), s.m.select(end, update_group, distance, group),
            s.m.select(end, update_group, group_payload, group_word), s.m.select(end, update_tagged, hit.class, tag),
            s.m.select(end, update_opaque, hit.control, control), s.m.select(end, update_opaque, hit.geometry, geometry),
            s.m.select(end, update_opaque, hit.instance, instance), s.m.select(end, update_opaque, hit.primitive, primitive),
        ];
        self.finish(s, end, update_opaque, next)
    }
}
