//! Inline closest-hit query for shadows that test an authored material.

use super::{Attr, Bin, Cast, Ray, Shader, Term, TriangleReduction, V, pred,
    positive_inclusive_min, published_scene, signed_instance_facing, visibility_load};

pub(in crate::emit) struct Trace {
    entry: usize,
    begin: usize,
    exit: usize,
    metadata: V,
    minimum: V,
    reduction: TriangleReduction<8>,
}

pub(in crate::emit) struct Candidate {
    pub block: usize,
    pub eligible: V,
    pub bypass_material: V,
    pub leaf_flags: V,
    pub distance: V,
    pub row: V,
    pub id: V,
    control: V,
    geometry: V,
    primitive: V,
    weights: [V; 2],
    face: V,
}

impl Trace {
    pub fn begin(s: &mut Shader, entry: usize, mut ray: Ray, key: [V; 2]) -> Self {
        s.flags |= super::flags::RAW_BUFFERS;
        let minimum = ray.t_min;
        let active = s.m.cmp(entry, pred::OLT, minimum, ray.t_max);
        let active = ray.origin.into_iter().chain(ray.direction).fold(active, |active, component| {
            let ordered = s.m.cmp(entry, pred::ORD, component, component);
            s.m.bin(entry, Bin::And, active, ordered)
        });
        let (begin, exit) = (s.m.new_block(), s.m.new_block());
        s.m.terminate(entry, Term::CondBr(active, begin, exit));
        let (trace, scene, metadata) = published_scene(s, begin, exit, ray.scene_slot, key, false);
        ray.scene_slot = scene;
        // The source triangle test already rejects distances behind the ray.
        // Positive lower bounds can be included by widening DXR by one float.
        let zero_bound = s.m.f32(0);
        let positive = s.m.cmp(trace, pred::OGT, minimum, zero_bound);
        let preceding = positive_inclusive_min(s, trace, minimum);
        ray.t_min = s.m.select(trace, positive, preceding, zero_bound);
        let bound = s.m.cast(entry, Cast::Bitcast, ray.t_max, s.t.i32);
        let zero = s.m.i32(0);
        let reduction = TriangleReduction::begin(s, trace, ray, [bound, zero, zero, zero, zero, zero, zero, zero]);
        Self { entry, begin, exit, metadata, minimum, reduction }
    }

    pub fn candidate(&self, s: &mut Shader, reverse_cull: bool, cull_mode: Option<V>) -> Candidate {
        let block = self.reduction.test;
        let query = &self.reduction.query;
        let instance = query.word(s, block, 201);
        let geometry = query.word(s, block, 203);
        let primitive = query.word(s, block, 204);
        let (block, [leaf, primitive]) = super::probe::leaf_metadata(s, block, self.metadata, instance, geometry, primitive);
        let [zero, one, stride, winding, class_shift, class_mask, row_mask] =
            [0, 1, 16, 1 << 25, 26, 3, 0x3fff].map(|n| s.m.i32(n));
        let instances = s.heap_handle_at(block, self.metadata, false, false, (11, 0), true);
        let address = s.m.bin(block, Bin::Mul, instance, stride);
        let raw = visibility_load(s, block, instances, address, 2);
        let [id, control] = [0, 1].map(|i| {
            let word = s.m.extract(block, raw, i);
            s.m.cast(block, Cast::Bitcast, word, s.t.i32)
        });
        let reversed = s.m.bin(block, Bin::And, control, winding);
        let reversed = s.m.cmp(block, pred::NE, reversed, zero);
        let facing = signed_instance_facing(s, block, control);
        let facing = if reverse_cull { s.m.bin(block, Bin::Sub, zero, facing) } else { facing };
        let facing = if let Some(mode) = cull_mode {
            let l = s.m.i32(26);
            let r = s.m.i32(30);
            let mode = s.m.bin(block, Bin::Shl, mode, l);
            let mode = s.m.bin(block, Bin::AShr, mode, r);
            let minus_one = s.m.i32(u32::MAX);
            let clamp = s.m.cmp(block, pred::SLT, mode, minus_one);
            let mode = s.m.select(block, clamp, minus_one, mode);
            s.m.bin(block, Bin::Mul, facing, mode)
        } else { facing };
        let culled = query.signed_face_cull(s, block, facing, (24, 2), reversed);
        let no = s.m.bool(false);
        let facing = s.m.cmp(block, pred::EQ, culled, no);
        let distance = s.op(block, "rayQuery_StateScalar.f32", Attr::ReadOnly, s.t.f32, 199, &[query.0]);
        let best = s.m.cast(block, Cast::Bitcast, self.reduction.state[0], s.t.f32);
        let lo = s.m.cmp(block, pred::OGE, distance, self.minimum);
        let hi = s.m.cmp(block, pred::OLT, distance, best);
        let inside = s.m.bin(block, Bin::And, lo, hi);
        let eligible = s.m.bin(block, Bin::And, inside, facing);
        let class = s.m.bin(block, Bin::LShr, control, class_shift);
        let class = s.m.bin(block, Bin::And, class, class_mask);
        let leaf_class = s.m.bin(block, Bin::And, leaf, one);
        let class = s.m.bin(block, Bin::Or, class, leaf_class);
        let bypass_material = s.m.cmp(block, pred::EQ, class, one);
        let row = s.m.bin(block, Bin::And, control, row_mask);
        let row = s.m.bin(block, Bin::Add, row, geometry);
        let weights = [0, 1].map(|i| query.barycentric(s, block, false, i));
        // The instance winding is already part of CandidateTriangleFrontFace.
        // The packed walk applies that same parity after its denominator test.
        let front = s.op(block, "rayQuery_StateScalar.i1", Attr::ReadOnly, s.t.i1, 191, &[query.0]);
        let [back, forward] = [0xfe, 0xff].map(|n| s.m.i32(n));
        let face = s.m.select(block, front, forward, back);
        Candidate { block, eligible, bypass_material, leaf_flags: leaf, distance, row, id, control, geometry, primitive, weights, face }
    }

    pub fn finish(self, s: &mut Shader, end: usize, accept: V, hit: Candidate) -> (usize, [V; 8]) {
        let distance = s.m.cast(end, Cast::Bitcast, hit.distance, s.t.i32);
        let marker = s.m.i32(1);
        let [i, j] = hit.weights.map(|f| s.m.cast(end, Cast::Bitcast, f, s.t.i32));
        let next = [distance, marker, hit.control, hit.geometry, hit.primitive, i, j, hit.face];
        let next = std::array::from_fn(|i| s.m.select(end, accept, next[i], self.reduction.state[i]));
        let initial = self.reduction.initial;
        let (_, done, result) = self.reduction.finish(s, end, accept, next);
        s.m.terminate(done, Term::Br(self.exit));
        let words = std::array::from_fn(|i| {
            let phi = s.m.phi(self.exit, s.t.i32);
            s.m.set_phi(phi, vec![(initial[i], self.entry), (initial[i], self.begin), (result[i], done)]);
            phi
        });
        (self.exit, words)
    }
}
