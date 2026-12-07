//! Inline triangle traversal over the engine scene publication. The
//! primitive ordinal is resolved against the exact BLAS generation used
//! by the TLAS. Candidate reductions can leave the DXR extent open.

use super::{Attr, Bin, Cast, Query, Ray, Shader, Term, V, pred, visibility_load};
use super::super::TriangleReduction;
#[cfg(feature = "diagnostics")]
use crate::RootType;
#[cfg(feature = "diagnostics")]
use crate::emit::{HostShader, USER_VISIBILITY_HEAP_INDEX, UserData};
use pandora_shader_abi::ray_geometry;
use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32G32B32_FLOAT};

pub(in crate::emit) const GEOMETRY_WORDS: usize = 33;

fn word(s: &mut Shader, block: usize, handle: V, byte: V) -> V {
    let value = visibility_load(s, block, handle, byte, 1);
    let value = s.m.extract(block, value, 0);
    s.m.cast(block, Cast::Bitcast, value, s.t.i32)
}

#[cfg(feature = "diagnostics")]
fn alpha_view(s: &mut Shader, block: usize, material_table: V, row: V) -> V {
    let stride = s.m.i32(116);
    let column = s.m.i32(52);
    let offset = s.m.bin(block, Bin::Mul, row, stride);
    let offset = s.m.bin(block, Bin::Add, offset, column);
    word(s, block, material_table, offset)
}

pub(in crate::emit) struct Triangle {
    query: V,
    pub instance: V,
    pub geometry: V,
    native_primitive: V,
    pub distance: V,
    pub primitive: V,
    pub material_row: V,
    pub instance_id: V,
    instance_control: V,
    pub alpha_material_row: V,
    front: V,
    sample_alpha: V,
    pub barycentrics: [V; 2],
}

impl Triangle {
    /// The instance transforms belong to the candidate even when its hit
    /// has to be retained without shortening the DXR traversal interval.
    fn instance_transforms(&self, s: &mut Shader, block: usize) -> [V; 24] {
        std::array::from_fn(|element| {
            // CandidateObjectToWorld3x4 followed by CandidateWorldToObject3x4.
            let op = [186, 187][element / 12];
            let row = s.m.i32((element % 12 / 4) as u32);
            let column = s.m.i8((element % 4) as u8);
            s.op(block, "rayQuery_StateMatrix.f32", Attr::ReadOnly, s.t.f32, op, &[self.query, row, column])
        })
    }
}

fn candidate(s: &mut Shader, block: usize, query: &Query, instances: V, selections: V) -> (usize, Triangle) {
    let instance = query.word(s, block, 201); // CandidateInstanceIndex
    let geometry = query.word(s, block, 203); // CandidateGeometryIndex
    let primitive = query.word(s, block, 204); // CandidatePrimitiveIndex
    let distance = s.op(block, "rayQuery_StateScalar.f32", Attr::ReadOnly, s.t.f32, 199, &[query.0]);
    let front = s.op(block, "rayQuery_StateScalar.i1", Attr::ReadOnly, s.t.i1, 191, &[query.0]);
    let zero = s.m.i32(0);
    let four = s.m.i32(4);
    let stride = s.m.i32(16);
    let instance_row = s.m.bin(block, Bin::Mul, instance, stride);
    let id_and_mask = word(s, block, instances, instance_row);
    let alpha_bit = s.m.i32(1 << 23);
    let alpha = s.m.bin(block, Bin::And, id_and_mask, alpha_bit);
    let sample_alpha = s.m.cmp(block, pred::NE, alpha, zero);
    let control = s.m.bin(block, Bin::Add, instance_row, four);
    let control = word(s, block, instances, control);
    let material_bits = s.m.i32(0x3fff);
    let contribution = s.m.bin(block, Bin::And, control, material_bits);
    let alpha_material_row = s.m.bin(block, Bin::Add, contribution, geometry);
    let id_mask = s.m.i32(0x00ff_ffff);
    let contribution = s.m.bin(block, Bin::And, control, id_mask);
    let material_row = s.m.bin(block, Bin::Add, contribution, geometry);
    let instance_id = s.m.bin(block, Bin::And, id_and_mask, id_mask);
    let row = s.m.bin(block, Bin::Mul, instance, four);
    let selection = word(s, block, selections, row);
    let mapped = s.m.cmp(block, pred::NE, selection, zero);
    let (streamed, join) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(block, Term::CondBr(mapped, streamed, join));
    let map = s.heap_handle_at(streamed, selection, false, true, (11, 0), true);
    let row = s.m.bin(streamed, Bin::Mul, geometry, four);
    let start = word(s, streamed, map, row);
    let offset = s.m.bin(streamed, Bin::Mul, primitive, four);
    let at = s.m.bin(streamed, Bin::Add, start, offset);
    let authored = word(s, streamed, map, at);
    s.m.terminate(streamed, Term::Br(join));
    let ordinal = s.m.phi(join, s.t.i32);
    s.m.set_phi(ordinal, vec![(primitive, block), (authored, streamed)]);
    let barycentrics = [0, 1].map(|i| query.barycentric(s, join, false, i));
    (join, Triangle { query: query.0, instance, geometry, native_primitive: primitive,
        distance, primitive: ordinal, material_row, instance_id, instance_control: control,
        alpha_material_row, front, sample_alpha, barycentrics })
}

impl Triangle {
    pub fn first_orientation(&self, s: &mut Shader, block: usize) -> [V; 2] {
        first_orientation(s, block, self.front, self.instance_control, self.instance_id)
    }
}

/// Apply the signed cull and route class from the instance flag byte.
/// The low 24 bits of the same word belong to the material contribution.
/// DXR includes the instance winding flag in front-face reporting. The
/// denominator test uses the authored triangle winding before that flag.
fn first_orientation(s: &mut Shader, block: usize, front: V, control: V, id: V) -> [V; 2] {
    let [zero, one, three, first_face, second_face] = [0, 1, 3, 254, 255].map(|n| s.m.i32(n));
    let [winding_bit, cull_bits, class_shift] = [2 << 24, 3 << 24, 26].map(|n| s.m.i32(n));
    let winding = s.m.bin(block, Bin::And, control, winding_bit);
    let flipped = s.m.cmp(block, pred::NE, winding, zero);
    let positive = s.m.bin(block, Bin::Xor, front, flipped);
    let cull = s.m.bin(block, Bin::And, control, cull_bits);
    let forwards = s.m.cmp(block, pred::EQ, cull, zero);
    let reversed = s.m.cmp(block, pred::EQ, cull, winding_bit);
    let no = s.m.bool(false);
    let negative = s.m.cmp(block, pred::EQ, positive, no);
    let reject_front = s.m.bin(block, Bin::And, positive, reversed);
    let reject_back = s.m.bin(block, Bin::And, negative, forwards);
    let reject = s.m.bin(block, Bin::Or, reject_front, reject_back);
    let class = s.m.bin(block, Bin::LShr, control, class_shift);
    let class = s.m.bin(block, Bin::And, class, three);
    let mark = s.m.bin(block, Bin::And, id, one);
    let route = s.m.bin(block, Bin::Or, class, mark);
    let blocked = s.m.cmp(block, pred::EQ, route, one);
    let rejected = s.m.bin(block, Bin::Or, reject, blocked);
    let eligible = s.m.cmp(block, pred::EQ, rejected, no);
    [eligible, s.m.select(block, front, first_face, second_face)]
}

#[cfg(test)]
#[test]
fn first_orientation_uses_instance_flags() {
    use crate::emit::bitcode::opt::{DEAD, FOLD};

    // The same authored ID moves between two rows with different material
    // contributions. Both rows have zero flags and accept the front hit.
    let rows = [(0x5a00_0042, 0x135), (0x5a00_0042, 0x1a4)];
    let cases = [
        (rows[0], true, true), (rows[1], true, true),
        ((0x5a00_0042, 0x0100_0004), false, true), // Cull disabled.
        ((0x5a00_0042, 0x0200_0000), false, false), // Signed cull with flipped winding.
        ((0x5a00_0042, 0x0600_0000), true, false), // Class 1 rejects the hit.
        ((0x5a00_0043, 0x0a00_0004), true, true), // Class 2 OR the ID marker is 3.
        ((0x5a00_0043, 0x0000_0008), true, false), // Class 0 OR the ID marker is 1.
    ];
    for ((id, control), front, accepted) in cases {
        let mut s = Shader::new(false);
        let entry = s.entry;
        let id_value = s.m.i32(id);
        let control_value = s.m.i32(control);
        let front_value = s.m.bool(front);
        let [eligible, face] = first_orientation(&mut s, entry, front_value, control_value, id_value);
        let accepted_value = s.m.bool(accepted);
        let face_value = s.m.i32(if front { 254 } else { 255 });
        let eligible_matches = s.m.cmp(entry, pred::EQ, eligible, accepted_value);
        let face_matches = s.m.cmp(entry, pred::EQ, face, face_value);
        let matches = s.m.bin(entry, Bin::And, eligible_matches, face_matches);
        let (pass, fail) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(entry, Term::CondBr(matches, pass, fail));
        s.m.terminate(pass, Term::Ret);
        s.m.terminate(fail, Term::Br(pass));
        s.m.optimise(FOLD | DEAD);
        let actual = s.m.write();
        s.m.terminate(entry, Term::Br(pass));
        assert!(actual == s.m.write(), "packed control {control:#010x}, id {id:#010x}, front {front}");
    }
}

/// Classify a first-walk hit before the alpha gate. Two material classes
/// feed alternate distances without selecting a primary surface.
pub(in crate::emit) fn first_hit_classes(s: &mut Shader, block: usize, flags: V) -> [V; 3] {
    let zero = s.m.i32(0);
    let blocked_bits = s.m.i32(0x1800);
    let group_bits = s.m.i32(0x3c000);
    let tag_bit = s.m.i32(0x200);
    let blocked = s.m.bin(block, Bin::And, flags, blocked_bits);
    let group = s.m.bin(block, Bin::And, flags, group_bits);
    let tag = s.m.bin(block, Bin::And, flags, tag_bit);
    let eligible = s.m.cmp(block, pred::EQ, blocked, zero);
    let primary_group = s.m.cmp(block, pred::EQ, group, zero);
    let secondary_group = s.m.cmp(block, pred::NE, group, zero);
    let tagged = s.m.cmp(block, pred::NE, tag, zero);
    let untagged = s.m.cmp(block, pred::EQ, tag, zero);
    let primary_group = s.m.bin(block, Bin::And, eligible, primary_group);
    [s.m.bin(block, Bin::And, primary_group, untagged), s.m.bin(block, Bin::And, primary_group, tagged),
        s.m.bin(block, Bin::And, eligible, secondary_group)]
}

/// Resolve the authored triangle normal after selection. The position words
/// are vertex 1, 0, 2 in BLAS space. Apply the instance's linear transform
/// after normalizing the cross product, and preserve the facing sign.
pub(in crate::emit) fn resolved_normal(s: &mut Shader, block: usize, geometry: &[V; GEOMETRY_WORDS], face: V) -> [V; 3] {
    let zero = s.m.f32(0);
    let one = s.m.f32(1_f32.to_bits());
    let minus_one = s.m.f32((-1_f32).to_bits());
    let front = s.m.i32(254);
    let missing = s.m.i32(0);
    let front = s.m.cmp(block, pred::EQ, face, front);
    let hit = s.m.cmp(block, pred::NE, face, missing);
    let sign = s.m.select(block, front, one, minus_one);
    let values = geometry.map(|word| s.m.cast(block, Cast::Bitcast, word, s.t.f32));
    let dot = |s: &mut Shader, a: [V; 3], b: [V; 3]| {
        let [x, y, z] = std::array::from_fn(|i| s.m.bin(block, Bin::Mul, a[i], b[i]));
        let xy = s.m.bin(block, Bin::Add, x, y);
        s.m.bin(block, Bin::Add, xy, z)
    };
    let [a, b] = [24, 30].map(|start| std::array::from_fn::<_, 3, _>(|i| {
        s.m.bin(block, Bin::Sub, values[start + i], values[27 + i])
    }));
    let [a, b] = [a, b].map(|edge| {
        let length2 = dot(s, edge, edge);
        let inverse = s.op(block, "unary.f32", Attr::ReadNone, s.t.f32, 25, &[length2]);
        edge.map(|v| s.m.bin(block, Bin::Mul, v, inverse))
    });
    let cross: [V; 3] = std::array::from_fn(|i| {
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let left = s.m.bin(block, Bin::Mul, a[j], b[k]);
        let right = s.m.bin(block, Bin::Mul, a[k], b[j]);
        s.m.bin(block, Bin::Sub, left, right)
    });
    let length2 = dot(s, cross, cross);
    let valid = s.m.cmp(block, pred::OGT, length2, zero);
    let valid = s.m.bin(block, Bin::And, hit, valid);
    let inverse = s.op(block, "unary.f32", Attr::ReadNone, s.t.f32, 25, &[length2]);
    let cross = cross.map(|v| s.m.bin(block, Bin::Mul, v, inverse));
    std::array::from_fn(|i| {
        let row = std::array::from_fn(|j| values[i * 4 + j]);
        let world = dot(s, row, cross);
        let world = s.m.bin(block, Bin::Mul, world, sign);
        let world = s.m.select(block, valid, world, zero);
        s.m.cast(block, Cast::Bitcast, world, s.t.i32)
    })
}

/// Sample only eligible marked instances while the ray has budget left.
/// An unsampled eligible hit can still win. The sampled material supplies
/// its alpha and whether a rejection consumes the entire budget in one go.
pub(in crate::emit) struct AlphaTest {
    entry: usize,
    join: usize,
    eligible: V,
    rejected: V,
    limit: V,
}

impl AlphaTest {
    pub fn begin(s: &mut Shader, entry: usize, hit: &Triangle, eligible: V, rejected: V, limit: V) -> (usize, Self) {
        Self::begin_if(s, entry, hit.sample_alpha, eligible, rejected, limit)
    }

    pub fn begin_if(s: &mut Shader, entry: usize, sample: V, eligible: V, rejected: V, limit: V) -> (usize, Self) {
        let (begin, join) = (s.m.new_block(), s.m.new_block());
        let allowed = s.m.cmp(entry, pred::IULT, rejected, limit);
        let marked = s.m.bin(entry, Bin::And, eligible, sample);
        let sample_alpha = s.m.bin(entry, Bin::And, allowed, marked);
        s.m.terminate(entry, Term::CondBr(sample_alpha, begin, join));
        (begin, Self { entry, join, eligible, rejected, limit })
    }

    #[cfg(feature = "diagnostics")]
    pub fn finish(self, s: &mut Shader, done: usize, alpha: V, exhausts: V) -> (usize, V, V) {
        let threshold = s.m.f32(0.1_f32.to_bits());
        self.finish_at(s, done, alpha, threshold, exhausts)
    }

    pub fn finish_at(self, s: &mut Shader, done: usize, alpha: V, threshold: V, exhausts: V) -> (usize, V, V) {
        let accepted = s.m.cmp(done, pred::OGE, alpha, threshold);
        let one = s.m.i32(1);
        let charge = s.m.select(done, exhausts, self.limit, one);
        let charged = s.m.bin(done, Bin::Add, self.rejected, charge);
        let rejected_after_sample = s.m.select(done, accepted, self.rejected, charged);
        s.m.terminate(done, Term::Br(self.join));
        let accepted_at_join = s.m.phi(self.join, s.t.i1);
        s.m.set_phi(accepted_at_join, vec![(self.eligible, self.entry), (accepted, done)]);
        let count = s.m.phi(self.join, s.t.i32);
        s.m.set_phi(count, vec![(self.rejected, self.entry), (rejected_after_sample, done)]);
        (self.join, accepted_at_join, count)
    }
}

/// The missed or unpublished case returns the shader's own seeds. A
/// reducer that needs both faces can leave the DXR interval open and apply
/// its own bounds to each candidate.
pub(in crate::emit) struct SceneReduction<const N: usize> {
    entry: usize,
    begin: usize,
    exit: usize,
    metadata: V,
    query: TriangleReduction<N>,
}

impl<const N: usize> SceneReduction<N> {
    pub fn begin(s: &mut Shader, entry: usize, mut ray: Ray, key: [V; 2], initial: [V; N]) -> Self {
        s.flags |= super::super::flags::RAW_BUFFERS;
        let (begin, exit) = (s.m.new_block(), s.m.new_block());
        let active = s.m.cmp(entry, pred::OLT, ray.t_min, ray.t_max);
        let active = ray.origin.into_iter().chain(ray.direction).fold(active, |active, component| {
            let ordered = s.m.cmp(entry, pred::ORD, component, component);
            s.m.bin(entry, Bin::And, active, ordered)
        });
        s.m.terminate(entry, Term::CondBr(active, begin, exit));
        let (trace, scene, metadata) = super::super::published_scene(s, begin, exit, ray.scene_slot, key, true);
        ray.scene_slot = scene;
        let query = TriangleReduction::begin(s, trace, ray, initial);
        Self { entry, begin, exit, metadata, query }
    }

    pub fn candidate(&self, s: &mut Shader) -> (usize, Triangle, [V; N]) {
        let block = self.query.test;
        let one = s.m.i32(1);
        let selection_slot = s.m.bin(block, Bin::Add, self.metadata, one);
        let instances = s.heap_handle_at(block, self.metadata, false, true, (11, 0), true);
        let selections = s.heap_handle_at(block, selection_slot, false, true, (11, 0), true);
        let (end, triangle) = candidate(s, block, &self.query.query, instances, selections);
        (end, triangle, self.query.state)
    }

    pub fn finish(self, s: &mut Shader, end: usize, accepted: V, next: [V; N]) -> (usize, [V; N]) {
        let initial = self.query.initial;
        let (_, done, result) = self.query.finish(s, end, accepted, next);
        s.m.terminate(done, Term::Br(self.exit));
        let outputs = std::array::from_fn(|i| {
            let value = s.m.phi(self.exit, s.t.i32);
            s.m.set_phi(value, vec![(initial[i], self.entry), (initial[i], self.begin), (result[i], done)]);
            value
        });
        (self.exit, outputs)
    }

    /// Fetch the selected float3 input positions in BLAS space.
    /// The authored primitive is for materials. The built index buffer is
    /// in DXR primitive order, including for a streamed selection.
    fn float_positions(&self, s: &mut Shader, entry: usize, hit: &Triangle) -> (usize, [V; 9]) {
        let [zero, two, three, four] = [0, 2, 3, 4].map(|n| s.m.i32(n));
        let (row_block, index_block, indexed, vertices, transform, done) =
            (s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block());
        let input_slot = s.m.i32(ray_geometry::SCENE_INPUTS);
        let input_slot = s.m.bin(entry, Bin::Add, self.metadata, input_slot);
        let inputs = s.heap_handle_at(entry, input_slot, false, true, (11, 0), true);
        let instance_byte = s.m.bin(entry, Bin::Mul, hit.instance, four);
        let slot = word(s, entry, inputs, instance_byte);
        let has_row = s.m.cmp(entry, pred::NE, slot, zero);
        s.m.terminate(entry, Term::CondBr(has_row, row_block, done));
        let table = s.heap_handle_at(row_block, slot, false, true, (11, 0), true);
        let stride = s.m.i32(ray_geometry::ROW_BYTES);
        let row = s.m.bin(row_block, Bin::Mul, hit.geometry, stride);
        let packed = visibility_load(s, row_block, table, row, 4);
        let [position_view, position_base, position_stride, position_format] = [0, 1, 2, 3].map(|i| {
            let value = s.m.extract(row_block, packed, i);
            s.m.cast(row_block, Cast::Bitcast, value, s.t.i32)
        });
        let offset = s.m.i32(ray_geometry::TRANSFORM_OFFSET);
        let at = s.m.bin(row_block, Bin::Add, row, offset);
        let transform_data = visibility_load(s, row_block, table, at, 2);
        let [transform_view, transform_base] = [0, 1].map(|i| {
            let value = s.m.extract(row_block, transform_data, i);
            s.m.cast(row_block, Cast::Bitcast, value, s.t.i32)
        });
        let float3 = s.m.i32(DXGI_FORMAT_R32G32B32_FLOAT.0 as u32);
        let is_float3 = s.m.cmp(row_block, pred::EQ, position_format, float3);
        s.m.terminate(row_block, Term::CondBr(is_float3, index_block, done));
        let index_byte = s.m.i32(ray_geometry::INDEX_OFFSET);
        let index_byte = s.m.bin(index_block, Bin::Add, row, index_byte);
        let packed = visibility_load(s, index_block, table, index_byte, 4);
        let [indices_view, indices_base, _, indices_format] = [0, 1, 2, 3].map(|i| {
            let value = s.m.extract(index_block, packed, i);
            s.m.cast(index_block, Cast::Bitcast, value, s.t.i32)
        });
        let ordinal = s.m.bin(index_block, Bin::Mul, hit.native_primitive, three);
        // The first resolve reads the second, first and third vertices.
        let ordinals = [1, 0, 2].map(|i| {
            let offset = s.m.i32(i);
            s.m.bin(index_block, Bin::Add, ordinal, offset)
        });
        let has_indices = s.m.cmp(index_block, pred::NE, indices_view, zero);
        s.m.terminate(index_block, Term::CondBr(has_indices, indexed, vertices));
        let indices = s.heap_handle_at(indexed, indices_view, false, true, (11, 0), true);
        let r16 = s.m.i32(DXGI_FORMAT_R16_UINT.0 as u32);
        let short = s.m.cmp(indexed, pred::EQ, indices_format, r16);
        let stride = s.m.select(indexed, short, two, four);
        let align = s.m.i32(!3);
        let eight = s.m.i32(8);
        let low_half = s.m.i32(0xffff);
        let resolved = ordinals.map(|ordinal| {
            let offset = s.m.bin(indexed, Bin::Mul, ordinal, stride);
            let at = s.m.bin(indexed, Bin::Add, offset, indices_base);
            let aligned = s.m.bin(indexed, Bin::And, at, align);
            let bits = word(s, indexed, indices, aligned);
            let half = s.m.bin(indexed, Bin::And, at, two);
            let shift = s.m.bin(indexed, Bin::Mul, half, eight);
            let value = s.m.bin(indexed, Bin::LShr, bits, shift);
            let value = s.m.bin(indexed, Bin::And, value, low_half);
            s.m.select(indexed, short, value, bits)
        });
        s.m.terminate(indexed, Term::Br(vertices));
        let handle = s.heap_handle_at(vertices, position_view, false, true, (11, 0), true);
        let position = std::array::from_fn::<_, 3, _>(|i| {
            let index = s.m.phi(vertices, s.t.i32);
            s.m.set_phi(index, vec![(ordinals[i], index_block), (resolved[i], indexed)]);
            let offset = s.m.bin(vertices, Bin::Mul, index, position_stride);
            let at = s.m.bin(vertices, Bin::Add, position_base, offset);
            visibility_load(s, vertices, handle, at, 3)
        });
        let position = std::array::from_fn::<_, 9, _>(|i| s.m.extract(vertices, position[i / 3], (i % 3) as u32));
        let original = position.map(|value| s.m.cast(vertices, Cast::Bitcast, value, s.t.i32));
        let matrix = s.heap_handle_at(transform, transform_view, false, true, (11, 0), true);
        let matrix = [0, 16, 32].map(|offset| {
            let offset = s.m.i32(offset);
            let at = s.m.bin(transform, Bin::Add, transform_base, offset);
            let row = visibility_load(s, transform, matrix, at, 4);
            [0, 1, 2, 3].map(|column| s.m.extract(transform, row, column))
        });
        let placed = std::array::from_fn::<_, 9, _>(|i| {
            let [x, y, z, translation] = matrix[i % 3];
            let vertex = i / 3 * 3;
            let x = s.m.bin(transform, Bin::Mul, position[vertex], x);
            let y = s.m.bin(transform, Bin::Mul, position[vertex + 1], y);
            let z = s.m.bin(transform, Bin::Mul, position[vertex + 2], z);
            let xy = s.m.bin(transform, Bin::Add, x, y);
            let xyz = s.m.bin(transform, Bin::Add, xy, z);
            let value = s.m.bin(transform, Bin::Add, xyz, translation);
            s.m.cast(transform, Cast::Bitcast, value, s.t.i32)
        });
        let words = std::array::from_fn(|i| {
            let result = s.m.phi(done, s.t.i32);
            s.m.set_phi(result, vec![(zero, entry), (zero, row_block), (original[i], vertices), (placed[i], transform)]);
            result
        });
        let has_transform = s.m.cmp(vertices, pred::NE, transform_view, zero);
        s.m.terminate(vertices, Term::CondBr(has_transform, transform, done));
        s.m.terminate(transform, Term::Br(done));
        (done, words)
    }

    /// Join the pose and vertices only for the selected hit. The triangle's
    /// authored placement is applied before the instance transforms.
    pub fn selected_geometry(&self, s: &mut Shader, entry: usize, hit: &Triangle, selected: V,
        previous: [V; GEOMETRY_WORDS],
    ) -> (usize, [V; GEOMETRY_WORDS]) {
        let (begin, join) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(entry, Term::CondBr(selected, begin, join));
        let transforms = hit.instance_transforms(s, begin)
            .map(|value| s.m.cast(begin, Cast::Bitcast, value, s.t.i32));
        let (end, vertices) = self.float_positions(s, begin, hit);
        s.m.terminate(end, Term::Br(join));
        let mut words = previous;
        for ((word, previous), selected) in words.iter_mut().zip(previous).zip(transforms.into_iter().chain(vertices)) {
            *word = s.m.phi(join, s.t.i32);
            s.m.set_phi(*word, vec![(previous, entry), (selected, end)]);
        }
        (join, words)
    }
}

fn reduce_scene<const N: usize>(s: &mut Shader, entry: usize, ray: Ray, key: [V; 2], initial: [V; N],
    visit: impl FnOnce(&mut Shader, usize, &Query, V, [V; N]) -> (usize, V, [V; N]),
) -> (usize, [V; N]) {
    let reduction = SceneReduction::begin(s, entry, ray, key, initial);
    let (end, accepted, next) = visit(s, reduction.query.test, &reduction.query.query, reduction.metadata, reduction.query.state);
    reduction.finish(s, end, accepted, next)
}

/// The unsampled walk only observes the two distances and whether the
/// primary result belongs to a triangle. Its selected class is tested for
/// zero and bit 2. Triangle leaves have bit 2 clear.
pub(in crate::emit) fn terminal(
    s: &mut Shader, entry: usize, ray: Ray, key: [V; 2], initial: [V; 3],
) -> (usize, [V; 3]) {
    let bound = ray.t_max;
    reduce_scene(s, entry, ray, key, initial, |s, block, query, _, [primary, alternate, class]| {
        let distance = s.op(block, "rayQuery_StateScalar.f32", Attr::ReadOnly, s.t.f32, 199, &[query.0]);
        let front = s.op(block, "rayQuery_StateScalar.i1", Attr::ReadOnly, s.t.i1, 191, &[query.0]);
        let primary_limit = s.m.cast(block, Cast::Bitcast, primary, s.t.f32);
        let alternate_limit = s.m.cast(block, Cast::Bitcast, alternate, s.t.f32);
        let in_range = s.m.cmp(block, pred::OLT, distance, bound);
        let closer = s.m.cmp(block, pred::OLT, distance, primary_limit);
        let closer = s.m.bin(block, Bin::And, closer, in_range);
        let choose_primary = s.m.bin(block, Bin::And, closer, front);
        let no = s.m.bool(false);
        let back = s.m.cmp(block, pred::EQ, front, no);
        let closer_alternate = s.m.cmp(block, pred::OLT, distance, alternate_limit);
        let closer_alternate = s.m.bin(block, Bin::And, closer_alternate, in_range);
        let choose_alternate = s.m.bin(block, Bin::And, closer_alternate, back);
        let distance = s.m.cast(block, Cast::Bitcast, distance, s.t.i32);
        let triangle = s.m.i32(1);
        (block, no, [
            s.m.select(block, choose_primary, distance, primary),
            s.m.select(block, choose_alternate, distance, alternate),
            s.m.select(block, choose_primary, triangle, class),
        ])
    })
}

/// Exercise both identity routes and the independent distance minimum on
/// actual DXR candidates. The fixture supplies one triangle of each facing.
#[cfg(feature = "diagnostics")]
pub(in crate::emit) fn probe() -> HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([1, 1, 1]);
    s.user_data = 4;
    let entry = s.entry;
    let output = s.root_uav_handle(0);
    let constants = s.user_data_handle();
    let [zero, four, sixteen] = [0, 4, 16].map(|n| s.m.i32(n));
    let slots = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[constants, zero]);
    let [scene_slot, low, high, materials] = [0, 1, 2, 3].map(|i| s.m.extract(entry, slots, i));
    let material_table = s.heap_handle_at(entry, materials, false, false, (11, 0), true);
    let [f0, f1, f10] = [0_f32, 1., 10.].map(|x| s.m.f32(x.to_bits()));
    let flags = s.m.i32(2 | 0x200); // Force non-opaque and skip AABBs.
    let mask = s.m.i32(255);
    let ray = Ray { scene_slot, origin: [f0; 3], direction: [f0, f0, f1], t_min: f0, t_max: f10, flags, mask };
    let bound = s.m.i32(10_f32.to_bits());
    let miss = s.m.i32(u32::MAX);
    let initial = [bound, miss, miss, bound, miss, miss];
    let (done, words) = reduce_scene(&mut s, entry, ray, [low, high], initial, |s, test, query, metadata, state| {
        let one = s.m.i32(1);
        let selection_slot = s.m.bin(test, Bin::Add, metadata, one);
        let instances = s.heap_handle_at(test, metadata, false, true, (11, 0), true);
        let selections = s.heap_handle_at(test, selection_slot, false, true, (11, 0), true);
        let (block, hit) = candidate(s, test, query, instances, selections);
        let [primary, primitive, material, alternate, alt_primitive, alt_material] = state;
        let current = s.m.cast(block, Cast::Bitcast, primary, s.t.f32);
        let nearer = s.m.cmp(block, pred::OLT, hit.distance, current);
        let eligible = s.m.cmp(block, pred::NE, hit.primitive, miss);
        let nearer = s.m.bin(block, Bin::And, nearer, eligible);
        let commit = s.m.bin(block, Bin::And, nearer, hit.front);
        let alt_bound = s.m.cast(block, Cast::Bitcast, alternate, s.t.f32);
        let alt_nearer = s.m.cmp(block, pred::OLT, hit.distance, alt_bound);
        let no = s.m.bool(false);
        let back = s.m.cmp(block, pred::EQ, hit.front, no);
        let update = s.m.bin(block, Bin::And, nearer, back);
        let update = s.m.bin(block, Bin::And, update, alt_nearer);
        let distance = s.m.cast(block, Cast::Bitcast, hit.distance, s.t.i32);
        let alpha = alpha_view(s, block, material_table, hit.alpha_material_row);
        (block, commit, [s.m.select(block, commit, distance, primary),
            s.m.select(block, commit, hit.primitive, primitive), s.m.select(block, commit, alpha, material),
            s.m.select(block, update, distance, alternate), s.m.select(block, update, hit.primitive, alt_primitive),
            s.m.select(block, update, alpha, alt_material)])
    });
    let index = s.m.undef(s.t.i32);
    let [mask4, mask2] = [15, 3].map(|n| s.m.i8(n));
    let missing = s.m.undef(s.t.i32);
    s.op(done, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
        &[output, zero, index, words[0], words[1], words[2], words[3], mask4, four]);
    s.op(done, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
        &[output, sixteen, index, words[4], words[5], missing, missing, mask2, four]);
    s.m.terminate(done, Term::Ret);
    let user_data = (0..4).map(|dword| UserData {
        index: dword, slot: 0, root: RootType::Other(USER_VISIBILITY_HEAP_INDEX), dword,
    }).collect();
    HostShader {
        stage: crate::native::HwStage::Cs, dxil: s.finish(), user_data,
        samplers: Vec::new(), static_samplers: Vec::new(), root_cbvs: Vec::new(),
        root_srvs: Vec::new(), root_uavs: vec![0], root_indexed_views: Vec::new(),
    }
}

/// Sample synthetic vertex alpha on actual candidates, using two origins
/// to put the selected primitive below and exactly at the alpha threshold.
#[cfg(feature = "diagnostics")]
pub(in crate::emit) fn sampled_probe() -> HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([4, 1, 1]);
    s.user_data = 4;
    let entry = s.entry;
    let output = s.root_uav_handle(0);
    let constants = s.user_data_handle();
    const WORDS: usize = 6 + GEOMETRY_WORDS;
    const RESULT_WORDS: usize = WORDS + 7;
    let [zero, one, two, three, stride] = [0, 1, 2, 3, 4 * RESULT_WORDS as u32].map(|n| s.m.i32(n));
    let slots = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[constants, zero]);
    let [scene_slot, low, high, materials] = [0, 1, 2, 3].map(|i| s.m.extract(entry, slots, i));
    let material = s.heap_handle_at(entry, materials, false, false, (11, 0), true);
    let lane = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
    let edge = s.m.cmp(entry, pred::EQ, lane, one);
    let skips = s.m.cmp(entry, pred::EQ, lane, two);
    let heavy = s.m.cmp(entry, pred::EQ, lane, three);
    let limit = s.m.select(entry, skips, zero, three);
    let [f0, f1, f10, edge_x, low_x] = [0_f32, 1., 10., -0.25, -0.375].map(|x| s.m.f32(x.to_bits()));
    let x = s.m.select(entry, edge, edge_x, low_x);
    let flags = s.m.i32(2 | 0x200); // Force non-opaque and skip AABBs.
    let mask = s.m.i32(255);
    let ray = Ray { scene_slot, origin: [x, f0, f0], direction: [f0, f0, f1], t_min: f0, t_max: f10, flags, mask };
    let bound = s.m.i32(10_f32.to_bits());
    let miss = s.m.i32(u32::MAX);
    let mut initial = [zero; WORDS];
    initial[..5].copy_from_slice(&[bound, miss, miss, zero, bound]);
    let reduction = SceneReduction::begin(&mut s, entry, ray, [low, high], initial);
    let (block, hit, [primary, primitive, row, rejected, alternate, orientations, payload @ ..]) = reduction.candidate(&mut s);
    let limit_f = s.m.cast(block, Cast::Bitcast, primary, s.t.f32);
    let closer = s.m.cmp(block, pred::OLT, hit.distance, limit_f);
    let (b, alpha_test) = AlphaTest::begin(&mut s, block, &hit, closer, rejected, limit);
    let alpha = {
        let stride = s.m.i32(116);
        let row = s.m.bin(b, Bin::Mul, hit.alpha_material_row, stride);
        let vertex_alpha = [68, 72, 76].map(|column| {
            let column = s.m.i32(column);
            let offset = s.m.bin(b, Bin::Add, row, column);
            let bits = word(&mut s, b, material, offset);
            s.m.cast(b, Cast::Bitcast, bits, s.t.f32)
        });
        let [u, v] = hit.barycentrics;
        let first = s.m.bin(b, Bin::Sub, f1, u);
        let first = s.m.bin(b, Bin::Sub, first, v);
        let [a, b_alpha, c] = std::array::from_fn(|i| {
            s.m.bin(b, Bin::Mul, vertex_alpha[i], [first, u, v][i])
        });
        let alpha = s.m.bin(b, Bin::Add, a, b_alpha);
        s.m.bin(b, Bin::Add, alpha, c)
    };
    let (block, accepted, count) = alpha_test.finish(&mut s, b, alpha, heavy);
    let choose_primary = s.m.bin(block, Bin::And, accepted, hit.front);
    let no = s.m.bool(false);
    let back = s.m.cmp(block, pred::EQ, hit.front, no);
    let limit_f = s.m.cast(block, Cast::Bitcast, alternate, s.t.f32);
    let closer = s.m.cmp(block, pred::OLT, hit.distance, limit_f);
    let choose_alternate = s.m.bin(block, Bin::And, accepted, back);
    let choose_alternate = s.m.bin(block, Bin::And, choose_alternate, closer);
    let distance = s.m.cast(block, Cast::Bitcast, hit.distance, s.t.i32);
    // Keep an eight-case cull bitmap and the facing marker for each
    // hardware winding. The low half is front and the high half is back.
    let eight = s.m.i32(8);
    let sixteen = s.m.i32(16);
    let [_, face] = first_orientation(&mut s, block, hit.front, zero, zero);
    let facing = s.m.bin(block, Bin::Shl, face, eight);
    let cases = [0, 1, 2, 3, 4, 8, 6, 10].map(|flags| flags << 24);
    let coded = cases.into_iter().enumerate().fold(facing, |words, (i, control)| {
        let control = s.m.i32(control);
        let [allowed, _] = first_orientation(&mut s, block, hit.front, control, zero);
        let bit = s.m.i32(1 << i);
        let bit = s.m.select(block, allowed, bit, zero);
        s.m.bin(block, Bin::Or, words, bit)
    });
    let shift = s.m.select(block, hit.front, zero, sixteen);
    let coded = s.m.bin(block, Bin::Shl, coded, shift);
    let orientations = s.m.bin(block, Bin::Or, orientations, coded);
    let mut next = [zero; WORDS];
    next[..6].copy_from_slice(&[s.m.select(block, choose_primary, distance, primary),
        s.m.select(block, choose_primary, hit.primitive, primitive),
        s.m.select(block, choose_primary, hit.alpha_material_row, row), count,
        s.m.select(block, choose_alternate, distance, alternate), orientations]);
    let (carry, geometry) = reduction.selected_geometry(&mut s, block, &hit, choose_primary, payload);
    next[6..].copy_from_slice(&geometry);
    let (done, words) = reduction.finish(&mut s, carry, no, next);
    let at = s.m.bin(done, Bin::Mul, lane, stride);
    let material_stride = s.m.i32(116);
    let material_at = s.m.bin(done, Bin::Mul, lane, material_stride);
    let flags = word(&mut s, done, material, material_at);
    let classes = first_hit_classes(&mut s, done, flags);
    let class = classes.into_iter().enumerate().fold(zero, |bits, (i, active)| {
        let bit = s.m.i32(1 << i);
        let bit = s.m.select(done, active, bit, zero);
        s.m.bin(done, Bin::Or, bits, bit)
    });
    let geometry = words[6..].try_into().expect("selected geometry words");
    let selected = s.m.cmp(done, pred::NE, words[2], miss);
    let [front_normal, back_normal] = [254, 255].map(|face| {
        let face = s.m.i32(face);
        let face = s.m.select(done, selected, face, zero);
        resolved_normal(&mut s, done, geometry, face)
    });
    let mut result = [zero; RESULT_WORDS];
    result[..WORDS].copy_from_slice(&words);
    result[WORDS] = class;
    result[WORDS + 1..WORDS + 4].copy_from_slice(&front_normal);
    result[WORDS + 4..].copy_from_slice(&back_normal);
    store_probe_result(&mut s, done, output, at, &result);
    s.m.terminate(done, Term::Ret);
    let user_data = (0..4).map(|dword| UserData {
        index: dword, slot: 0, root: RootType::Other(USER_VISIBILITY_HEAP_INDEX), dword,
    }).collect();
    HostShader {
        stage: crate::native::HwStage::Cs, dxil: s.finish(), user_data,
        samplers: Vec::new(), static_samplers: Vec::new(), root_cbvs: Vec::new(),
        root_srvs: Vec::new(), root_uavs: vec![0], root_indexed_views: Vec::new(),
    }
}

#[cfg(feature = "diagnostics")]
pub(in crate::emit) fn store_probe_result(s: &mut Shader, block: usize, output: V, base: V, words: &[V]) {
    let undef = s.m.undef(s.t.i32);
    let alignment = s.m.i32(4);
    for (chunk, values) in words.chunks(4).enumerate() {
        let offset = s.m.i32((16 * chunk) as u32);
        let address = s.m.bin(block, Bin::Add, base, offset);
        let mask = s.m.i8((1 << values.len()) - 1);
        let mut data = [undef; 4];
        data[..values.len()].copy_from_slice(values);
        s.op(block, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
            &[output, address, undef, data[0], data[1], data[2], data[3], mask, alignment]);
    }
}

/// The second lane clips both triangles at the half-open interval limit.
#[cfg(feature = "diagnostics")]
pub(in crate::emit) fn terminal_probe() -> HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([2, 1, 1]);
    s.user_data = 3;
    let entry = s.entry;
    let output = s.root_uav_handle(0);
    let constants = s.user_data_handle();
    let [zero, one, four, stride] = [0, 1, 4, 12].map(|n| s.m.i32(n));
    let slots = s.op(entry, "cbufferLoadLegacy.i32", Attr::ReadOnly, s.t.cbuf_ret, 59, &[constants, zero]);
    let [scene_slot, low, high] = [0, 1, 2].map(|i| s.m.extract(entry, slots, i));
    let lane = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
    let [f0, f1, f2, f10] = [0_f32, 1., 2., 10.].map(|x| s.m.f32(x.to_bits()));
    let limited = s.m.cmp(entry, pred::EQ, lane, one);
    let bound = s.m.select(entry, limited, f2, f10);
    let bits = s.m.cast(entry, Cast::Bitcast, bound, s.t.i32);
    let flags = s.m.i32(2 | 0x200); // Force non-opaque and skip AABBs.
    let mask = s.m.i32(255);
    let ray = Ray { scene_slot, origin: [f0; 3], direction: [f0, f0, f1], t_min: f0, t_max: bound, flags, mask };
    let (done, [primary, alternate, class]) = terminal(&mut s, entry, ray, [low, high], [bits, bits, zero]);
    let at = s.m.bin(done, Bin::Mul, lane, stride);
    let unspecified = s.m.undef(s.t.i32);
    let mask = s.m.i8(7);
    s.op(done, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
        &[output, at, unspecified, primary, alternate, class, unspecified, mask, four]);
    s.m.terminate(done, Term::Ret);
    let user_data = (0..3).map(|dword| UserData {
        index: dword, slot: 0, root: RootType::Other(USER_VISIBILITY_HEAP_INDEX), dword,
    }).collect();
    HostShader {
        stage: crate::native::HwStage::Cs, dxil: s.finish(), user_data,
        samplers: Vec::new(), static_samplers: Vec::new(), root_cbvs: Vec::new(),
        root_srvs: Vec::new(), root_uavs: vec![0], root_indexed_views: Vec::new(),
    }
}
