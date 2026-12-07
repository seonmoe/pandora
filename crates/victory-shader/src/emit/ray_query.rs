//! DXIL for inline traversal of a native top-level acceleration structure.
//! The caller supplies the ray and the acceptance predicate. DXR handles
//! node visitation and opaque triangles, and returns non-opaque candidates
//! to the predicate while their hit fields are valid.

use super::bitcode::{Attr, Bin, Cast, Term, V, pred};
use super::shader::{Shader, flags};

#[cfg(all(windows, feature = "host"))]
pub(super) mod visibility_probe;
#[cfg(all(windows, feature = "host"))]
pub(super) mod directional;
#[cfg(all(windows, feature = "host"))]
pub(super) mod probe;
#[cfg(all(windows, feature = "host"))]
pub(super) mod surface;

pub(super) struct Ray {
    pub scene_slot: V,
    pub origin: [V; 3],
    pub direction: [V; 3],
    pub t_min: V,
    pub t_max: V,
    pub flags: V,
    pub mask: V,
}

struct Query(V);

/// A candidate region that can emit either an inline expression or a
/// translated control-flow subgraph before it adds the loop back edges.
#[cfg(all(windows, feature = "host"))]
struct TriangleReduction<const N: usize> {
    query: Query,
    entry: usize,
    proceed: usize,
    candidate: usize,
    test: usize,
    commit: usize,
    done: usize,
    initial: [V; N],
    state: [V; N],
}

#[cfg(all(windows, feature = "host"))]
impl<const N: usize> TriangleReduction<N> {
    fn begin(s: &mut Shader, entry: usize, ray: Ray, initial: [V; N]) -> Self {
        let query = Query::start(s, entry, &ray);
        let zero = s.m.i32(0);
        let (proceed, candidate, test, commit, done) =
            (s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block());
        s.m.terminate(entry, Term::Br(proceed));
        let state = initial.map(|_| s.m.phi(proceed, s.t.i32));
        let more = s.op(proceed, "rayQuery_Proceed.i1", Attr::NoUnwind, s.t.i1, 180, &[query.0]);
        s.m.terminate(proceed, Term::CondBr(more, candidate, done));
        let kind = query.word(s, candidate, 185); // CandidateType
        let triangle = s.m.cmp(candidate, pred::EQ, kind, zero);
        s.m.terminate(candidate, Term::CondBr(triangle, test, proceed));
        Self { query, entry, proceed, candidate, test, commit, done, initial, state }
    }

    fn finish(self, s: &mut Shader, end: usize, accepted: V, next: [V; N]) -> (Query, usize, [V; N]) {
        s.m.terminate(end, Term::CondBr(accepted, self.commit, self.proceed));
        s.op(self.commit, "rayQuery_CommitNonOpaqueTriangleHit", Attr::NoUnwind, s.t.void, 182, &[self.query.0]);
        s.m.terminate(self.commit, Term::Br(self.proceed));
        for ((word, initial), next) in self.state.into_iter().zip(self.initial).zip(next) {
            s.m.set_phi(word, vec![(initial, self.entry), (word, self.candidate), (next, end), (next, self.commit)]);
        }
        (self.query, self.done, self.state)
    }
}

struct ProceduralHit<const N: usize> {
    distance: V,
    accepted: V,
    words: [V; N],
}

pub const VISIBILITY_INSTANCE_BYTES: u32 = 24;
pub const VISIBILITY_LEAF_BYTES: u32 = 48;
pub const VISIBILITY_BOX_BYTES: u32 = 28;

#[cfg(all(windows, feature = "host"))]
fn published_scene(s: &mut Shader, begin: usize, exit: usize, cell: V, view_key: [V; 2], nonuniform: bool) -> (usize, V, V) {
    let zero = s.m.i32(0);
    let binding = s.heap_handle_at(begin, cell, false, nonuniform, (11, 0), true);
    let slots = visibility_load(s, begin, binding, zero, 4);
    let [scene, metadata] = [0, 1].map(|i| {
        let word = s.m.extract(begin, slots, i);
        s.m.cast(begin, Cast::Bitcast, word, s.t.i32)
    });
    let missing_scene = s.m.cmp(begin, pred::EQ, scene, zero);
    let missing_metadata = s.m.cmp(begin, pred::EQ, metadata, zero);
    let missing = s.m.bin(begin, Bin::Or, missing_scene, missing_metadata);
    let wrong_heap = view_key.into_iter().enumerate().fold(missing, |wrong, (word, expected)| {
        let actual = s.m.extract(begin, slots, 2 + word as u32);
        let actual = s.m.cast(begin, Cast::Bitcast, actual, s.t.i32);
        let differs = s.m.cmp(begin, pred::NE, actual, expected);
        s.m.bin(begin, Bin::Or, wrong, differs)
    });
    let trace = s.m.new_block();
    s.m.terminate(begin, Term::CondBr(wrong_heap, exit, trace));
    (trace, scene, metadata)
}

/// The ray query takes the engine's original triangle order and TLAS
/// membership. The authored flags/contribution word provides the signed
/// facing field for these shadow walks.
#[cfg(all(windows, feature = "host"))]
pub(super) fn engine_visibility(s: &mut Shader, entry: usize, mut ray: Ray, view_key: [V; 2],
    facing: super::ShadowFacing, closest: bool, face_seed: Option<V>) -> (usize, V, Option<V>, Option<V>) {
    use super::ShadowFacing;
    let (t_min, t_max) = (ray.t_min, ray.t_max);
    if face_seed.is_some() {
        // The signed input is widened from FP16. The original triangle
        // test and DXR both restrict intersections to the forward ray.
        let origin = s.m.f32(0);
        let negative = s.m.cmp(entry, pred::OLT, t_min, origin);
        ray.t_min = s.m.select(entry, negative, origin, t_min);
    }
    let active = s.m.cmp(entry, pred::OLT, ray.t_min, ray.t_max);
    let ordered = ray.origin.into_iter().chain(ray.direction).fold(active, |active, f| {
        let valid = s.m.cmp(entry, pred::ORD, f, f);
        s.m.bin(entry, Bin::And, active, valid)
    });
    let (begin, exit) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(entry, Term::CondBr(ordered, begin, exit));
    s.flags |= flags::RAW_BUFFERS;
    let zero = s.m.i32(0);
    let (trace, scene, metadata_slot) = published_scene(s, begin, exit, ray.scene_slot, view_key, false);
    ray.scene_slot = scene;
    let metadata = s.heap_handle_at(trace, metadata_slot, false, false, (11, 0), true);
    let (query, done) = Query::trace_triangles(s, trace, ray, |s, test, query| {
        let distance = s.op(test, "rayQuery_StateScalar.f32", Attr::ReadOnly, s.t.f32, 199, &[query.0]);
        let lower = s.m.cmp(test, pred::OGE, distance, t_min);
        let upper = s.m.cmp(test, pred::OLT, distance, t_max);
        let inside = s.m.bin(test, Bin::And, lower, upper);
        if matches!(facing, ShadowFacing::Both) {
            return (test, inside);
        }
        let instance = query.word(s, test, 201); // CandidateInstanceIndex
        let stride = s.m.i32(16);
        let offset = s.m.i32(4);
        let byte = s.m.bin(test, Bin::Mul, instance, stride);
        let byte = s.m.bin(test, Bin::Add, byte, offset);
        let control = visibility_load(s, test, metadata, byte, 1);
        let control = s.m.extract(test, control, 0);
        let control = s.m.cast(test, Cast::Bitcast, control, s.t.i32);
        if matches!(facing, ShadowFacing::Tagged { .. }) {
            let geometry = query.word(s, test, 203); // CandidateGeometryIndex
            let primitive = query.word(s, test, 204); // CandidatePrimitiveIndex
            let (test, [leaf, _]) = probe::leaf_metadata(s, test, metadata_slot, instance, geometry, primitive);
            let [one, three, shift] = [1, 3, 26].map(|n| s.m.i32(n));
            let instance_class = s.m.bin(test, Bin::LShr, control, shift);
            let instance_class = s.m.bin(test, Bin::And, instance_class, three);
            let leaf_class = s.m.bin(test, Bin::And, leaf, one);
            let class = s.m.bin(test, Bin::Or, instance_class, leaf_class);
            let tagged = s.m.cmp(test, pred::EQ, class, one);
            return (test, s.m.bin(test, Bin::And, inside, tagged));
        }
        // DXR flips its front-face result for instance flag 2. The
        // software walk applies its signed field to the raw determinant.
        let counter_clockwise = s.m.i32(1 << 25);
        let counter_clockwise = s.m.bin(test, Bin::And, control, counter_clockwise);
        let counter_clockwise = s.m.cmp(test, pred::NE, counter_clockwise, zero);
        let (control, field) = match facing {
            ShadowFacing::InstanceFlags => (signed_instance_facing(s, test, control), (24, 2)),
            _ => (control, (26, 2)),
        };
        let culled = query.signed_face_cull(s, test, control, field, counter_clockwise);
        let yes = s.m.bool(true);
        let accepted = s.m.bin(test, Bin::Xor, culled, yes);
        (test, s.m.bin(test, Bin::And, inside, accepted))
    });
    let one = s.m.i32(1);
    let status = query.word(s, done, 184); // CommittedStatus
    let triangle = s.m.cmp(done, pred::EQ, status, one);
    let record = s.m.new_block();
    s.m.terminate(done, Term::CondBr(triangle, record, exit));
    // The compact resolve reads presence. The surface resolve also reads
    // the packed leaf's bit 2, which is clear for an accepted triangle.
    let distance = closest.then(|| {
        let initial = s.m.cast(entry, Cast::Bitcast, t_max, s.t.i32);
        let hit = query.distance(s, record);
        let hit = s.m.cast(record, Cast::Bitcast, hit, s.t.i32);
        let output = s.m.phi(exit, s.t.i32);
        s.m.set_phi(output, vec![(initial, entry), (initial, done), (hit, record), (initial, begin)]);
        output
    });
    let face = face_seed.map(|initial| {
        // The depth sample's tag includes the instance winding bit, as
        // does committed front face. A miss carries the previous tag.
        let front = s.op(record, "rayQuery_StateScalar.i1", Attr::ReadOnly, s.t.i1, 192, &[query.0]);
        let [positive, negative] = [0xfe, 0xff].map(|n| s.m.i32(n));
        let tag = s.m.select(record, front, positive, negative);
        let output = s.m.phi(exit, s.t.i32);
        s.m.set_phi(output, vec![(initial, entry), (initial, done), (tag, record), (initial, begin)]);
        output
    });
    s.m.terminate(record, Term::Br(exit));
    let visible = s.m.phi(exit, s.t.i32);
    s.m.set_phi(visible, vec![(zero, entry), (zero, done), (one, record), (zero, begin)]);
    (exit, visible, distance, face)
}

/// Instance flag bit 0 disables culling. Otherwise bit 1 selects the
/// sign of the original walk's facing weight.
#[cfg(all(windows, feature = "host"))]
fn signed_instance_facing(s: &mut Shader, block: usize, control: V) -> V {
    let [zero, toggle, field] = [0, 1 << 24, 3 << 24].map(|n| s.m.i32(n));
    let disabled = s.m.bin(block, Bin::And, control, toggle);
    let disabled = s.m.cmp(block, pred::NE, disabled, zero);
    let signed = s.m.bin(block, Bin::Xor, control, toggle);
    let signed = s.m.bin(block, Bin::And, signed, field);
    s.m.select(block, disabled, zero, signed)
}

/// A visibility query whose only observed result is whether a candidate
/// passed. The AS has one procedural geometry per BLAS. The side buffer
/// starts with an array in DXR instance order. Each instance stores the
/// byte offset to its triangles, the shadow cull field, the relative TLAS
/// node word, the two source flags/control words and the BLAS base in
/// units of 256 bytes. Each primitive stores three float3 vertices in
/// node-test order, the relative offset of its first source box (or zero),
/// the relative BLAS node word including its kind bits, and the original
/// triangle word at source byte 48. Each source box contains six endpoints
/// and the relative offset of its parent.
pub(super) fn visibility(s: &mut Shader, entry: usize, ray: Ray, metadata_slot: V) -> (usize, V) {
    let active = s.m.cmp(entry, pred::OLT, ray.t_min, ray.t_max);
    let ordered = ray.origin.into_iter().chain(ray.direction).fold(active, |active, f| {
        let is_number = s.m.cmp(entry, pred::ORD, f, f);
        s.m.bin(entry, Bin::And, active, is_number)
    });
    let (begin, exit) = (s.m.new_block(), s.m.new_block());
    s.m.terminate(entry, Term::CondBr(ordered, begin, exit));
    let zero = s.m.i32(0);
    let one = s.m.i32(1);
    let f1 = s.m.f32(1_f32.to_bits());
    let (t_min, t_max) = (ray.t_min, ray.t_max);
    let metadata = s.heap_handle_at(begin, metadata_slot, false, false, (11, 0), true);
    s.flags |= flags::RAW_BUFFERS;
    let (done, [hit]) = Query::trace_procedural(s, begin, ray, [zero], |s, test, query| {
        let triangle = visibility_words(s, test, metadata, query);
        let [numerator, denominator, ..] = triangle.hit;
        let shift = s.m.i32(16);
        let signed_high = s.m.bin(test, Bin::AShr, denominator, shift);
        let product = s.m.bin(test, Bin::Mul, signed_high, triangle.cull);
        let accepted = s.m.cmp(test, pred::SGE, product, zero);
        let denominator = s.m.cast(test, Cast::Bitcast, denominator, s.t.f32);
        let numerator = s.m.cast(test, Cast::Bitcast, numerator, s.t.f32);
        let reciprocal = s.m.bin(test, Bin::SDiv, f1, denominator);
        let product = s.m.bin(test, Bin::Mul, numerator, reciprocal);
        // The visibility walk uses the legacy multiply, so an infinite
        // numerator with a zero reciprocal can produce a hit at zero.
        let fzero = s.m.f32(0);
        let zero_num = s.m.cmp(test, pred::OEQ, numerator, fzero);
        let zero_rcp = s.m.cmp(test, pred::OEQ, reciprocal, fzero);
        let legacy_zero = s.m.bin(test, Bin::Or, zero_num, zero_rcp);
        let distance = s.m.select(test, legacy_zero, fzero, product);
        let lower = s.m.cmp(test, pred::OGE, distance, t_min);
        let upper = s.m.cmp(test, pred::OLT, distance, t_max);
        let in_range = s.m.bin(test, Bin::And, lower, upper);
        let accepted = s.m.bin(test, Bin::And, accepted, in_range);
        let (tested, accepted) = visibility_box_path(s, test, metadata, [triangle.base, triangle.path],
            (triangle.origin, triangle.inverse, t_max), accepted);
        (tested, ProceduralHit { distance, accepted, words: [one] })
    });
    s.m.terminate(done, Term::Br(exit));
    let visible = s.m.phi(exit, s.t.i32);
    s.m.set_phi(visible, vec![(zero, entry), (hit, done)]);
    (exit, visible)
}

struct VisibilityWords {
    #[cfg(all(windows, feature = "host"))]
    instance_byte: V,
    #[cfg(all(windows, feature = "host"))]
    leaf_byte: V,
    base: V,
    cull: V,
    path: V,
    origin: [V; 3],
    inverse: [V; 3],
    hit: [V; 4],
}

fn visibility_words(s: &mut Shader, test: usize, metadata: V, query: &Query) -> VisibilityWords {
    let instance = query.word(s, test, 201); // CandidateInstanceIndex
    let primitive = query.word(s, test, 204); // CandidatePrimitiveIndex
    let (origin, direction) = query.candidate_ray(s, test);
    let instance_stride = s.m.i32(VISIBILITY_INSTANCE_BYTES);
    let instance_byte = s.m.bin(test, Bin::Mul, instance, instance_stride);
    let record = visibility_load(s, test, metadata, instance_byte, 2);
    let base = s.m.extract(test, record, 0);
    let base = s.m.cast(test, Cast::Bitcast, base, s.t.i32);
    let cull = s.m.extract(test, record, 1);
    let cull = s.m.cast(test, Cast::Bitcast, cull, s.t.i32);
    let stride = s.m.i32(VISIBILITY_LEAF_BYTES);
    let relative = s.m.bin(test, Bin::Mul, primitive, stride);
    let leaf_byte = s.m.bin(test, Bin::Add, base, relative);
    let mut path = s.m.i32(0);
    let vertices = std::array::from_fn(|i| {
        let offset = s.m.i32(12 * i as u32);
        let address = s.m.bin(test, Bin::Add, leaf_byte, offset);
        let words = visibility_load(s, test, metadata, address, if i == 2 { 4 } else { 3 });
        if i == 2 {
            path = s.m.extract(test, words, 3);
            path = s.m.cast(test, Cast::Bitcast, path, s.t.i32);
        }
        std::array::from_fn(|a| {
            let f = s.m.extract(test, words, a as u32);
            s.m.bin(test, Bin::Sub, f, origin[a])
        })
    });
    let f1 = s.m.f32(1_f32.to_bits());
    let inverse = direction.map(|d| s.m.bin(test, Bin::SDiv, f1, d));
    let hit = super::lower::intersect::triangle(s, test, vertices, direction, inverse);
    VisibilityWords {
        #[cfg(all(windows, feature = "host"))]
        instance_byte,
        #[cfg(all(windows, feature = "host"))]
        leaf_byte,
        base, cull, path, origin, inverse, hit,
    }
}

/// A spatially split leaf keeps the full source triangle. Its hit is
/// eligible when the ray reaches the leaf through all of its original
/// boxes, even when the hit lies beyond one of those box intervals.
fn visibility_box_path(
    s: &mut Shader, entry: usize, metadata: V, [base, first]: [V; 2],
    (origin, inverse, extent): ([V; 3], [V; 3], V), eligible: V,
) -> (usize, V) {
    let (begin, next, test, done) = (s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block());
    let (yes, no) = (s.m.bool(true), s.m.bool(false));
    s.m.terminate(entry, Term::CondBr(eligible, begin, done));
    let min_float = s.m.f32((-f32::MAX).to_bits());
    let max_float = s.m.f32(f32::MAX.to_bits());
    let inverse = inverse.map(|value| {
        let lo = s.op(begin, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[value, min_float]);
        s.op(begin, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[lo, max_float])
    });
    s.m.terminate(begin, Term::Br(next));
    let path = s.m.phi(next, s.t.i32);
    let zero = s.m.i32(0);
    let more = s.m.cmp(next, pred::NE, path, zero);
    s.m.terminate(next, Term::CondBr(more, test, done));
    let byte = s.m.bin(test, Bin::Add, base, path);
    let min_box = visibility_load(s, test, metadata, byte, 3);
    let twelve = s.m.i32(12);
    let upper_byte = s.m.bin(test, Bin::Add, byte, twelve);
    let max_box = visibility_load(s, test, metadata, upper_byte, 4);
    let parent = s.m.extract(test, max_box, 3);
    let parent = s.m.cast(test, Cast::Bitcast, parent, s.t.i32);
    let f0 = s.m.f32(0);
    let [(mut enter, mut leave), y, z] = std::array::from_fn(|axis| {
        let a = s.m.extract(test, min_box, axis as u32);
        let b = s.m.extract(test, max_box, axis as u32);
        let a = s.m.bin(test, Bin::Sub, a, origin[axis]);
        let b = s.m.bin(test, Bin::Sub, b, origin[axis]);
        let a = s.m.bin(test, Bin::Mul, a, inverse[axis]);
        let b = s.m.bin(test, Bin::Mul, b, inverse[axis]);
        let near = s.op(test, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[a, b]);
        let far = s.op(test, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[a, b]);
        (near, far)
    });
    for (near, far) in [y, z] {
        enter = s.op(test, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[enter, near]);
        leave = s.op(test, "binary.f32", Attr::ReadNone, s.t.f32, 36, &[leave, far]);
    }
    let front = s.op(test, "binary.f32", Attr::ReadNone, s.t.f32, 35, &[enter, f0]);
    let through = s.m.cmp(test, pred::OGE, leave, front);
    let before = s.m.cmp(test, pred::OLT, enter, extent);
    let hit = s.m.bin(test, Bin::And, through, before);
    s.m.terminate(test, Term::CondBr(hit, next, done));
    s.m.set_phi(path, vec![(first, begin), (parent, test)]);
    let reached = s.m.phi(done, s.t.i1);
    s.m.set_phi(reached, vec![(no, entry), (yes, next), (no, test)]);
    (done, reached)
}

#[cfg(all(windows, feature = "host"))]
pub(super) fn indexed_scene(s: &mut Shader, block: usize, table: V, byte: V) -> V {
    let [shift, row_shift, end] = [5, 2, super::SAMPLED_SHADOW_SCENE_SLOTS].map(|n| s.m.i32(n));
    let index = s.m.bin(block, Bin::LShr, byte, shift);
    let valid = s.m.cmp(block, pred::IULT, index, end);
    let index = s.m.select(block, valid, index, end);
    let offset = s.m.bin(block, Bin::Shl, index, row_shift);
    let handle = s.heap_handle_at(block, table, false, false, (11, 0), true);
    let row = visibility_load(s, block, handle, offset, 1);
    let slot = s.m.extract(block, row, 0);
    s.m.cast(block, Cast::Bitcast, slot, s.t.i32)
}

fn visibility_load(s: &mut Shader, block: usize, handle: V, byte: V, words: u8) -> V {
    let index = s.m.undef(s.t.i32);
    let mask = s.m.i8((1 << words) - 1);
    let alignment = s.m.i32(4);
    s.op(block, "rawBufferLoad.f32", Attr::ReadOnly, s.t.res_ret, 139,
        &[handle, byte, index, mask, alignment])
}

/// DXR triangle extents are open on both ends. For a finite lower bound
/// greater than the smallest positive normal f32, the preceding float is
/// still positive and normal. Use it when the source includes the lower
/// bound. The caller must establish that bound and supply a valid interval.
#[cfg(all(windows, feature = "host"))]
fn positive_inclusive_min(s: &mut Shader, block: usize, minimum: V) -> V {
    let bits = s.m.cast(block, Cast::Bitcast, minimum, s.t.i32);
    let one = s.m.i32(1);
    let previous = s.m.bin(block, Bin::Sub, bits, one);
    s.m.cast(block, Cast::Bitcast, previous, s.t.f32)
}

impl Query {
    fn start(s: &mut Shader, entry: usize, ray: &Ray) -> Self {
        s.flags |= flags::RAYTRACING_TIER_1_1;
        // The caller supplies a live, in-range descriptor index.
        let scene = s.heap_handle_at(entry, ray.scene_slot, false, true, (16, 0), true);
        let zero = s.m.i32(0);
        let id = s.op(entry, "allocateRayQuery", Attr::NoUnwind, s.t.i32, 178, &[zero]);
        s.op(entry, "rayQuery_TraceRayInline", Attr::NoUnwind, s.t.void, 179, &[
            id, scene, ray.flags, ray.mask,
            ray.origin[0], ray.origin[1], ray.origin[2], ray.t_min,
            ray.direction[0], ray.direction[1], ray.direction[2], ray.t_max,
        ]);
        Self(id)
    }

    /// `accept` can emit control flow for a candidate's material tests. It
    /// returns an unterminated continuation block and the acceptance value
    /// there. Only the triangle candidate path can enter that code.
    #[cfg(all(windows, feature = "host"))]
    fn trace_triangles(
        s: &mut Shader,
        entry: usize,
        ray: Ray,
        accept: impl FnOnce(&mut Shader, usize, &Self) -> (usize, V),
    ) -> (Self, usize) {
        let (query, done, _) = Self::reduce_triangles(s, entry, ray, [], |s, test, query, []| {
            let (block, accepted) = accept(s, test, query);
            (block, accepted, [])
        });
        (query, done)
    }

    /// Carry candidate reductions independently of the DXR committed hit.
    /// A callback can update a word while leaving the hardware extent open.
    #[cfg(all(windows, feature = "host"))]
    fn reduce_triangles<const N: usize>(
        s: &mut Shader,
        entry: usize,
        ray: Ray,
        initial: [V; N],
        visit: impl FnOnce(&mut Shader, usize, &Self, [V; N]) -> (usize, V, [V; N]),
    ) -> (Self, usize, [V; N]) {
        let reduction = TriangleReduction::begin(s, entry, ray, initial);
        let (end, accepted, next) = visit(s, reduction.test, &reduction.query, reduction.state);
        reduction.finish(s, end, accepted, next)
    }

    /// Walk a procedural-only AS. A source walk with an inclusive zero
    /// minimum can only use the built-in triangle test if it can prove no
    /// event at zero. Procedural candidates let the source test that event
    /// itself, while the host still handles traversal and instance masks.
    /// Bounds must enclose all original hits and the callback must be pure.
    /// The caller must also establish that either the nearest accepted hit
    /// is unambiguous or its observed words are independent of visit order.
    fn trace_procedural<const N: usize>(
        s: &mut Shader,
        entry: usize,
        ray: Ray,
        miss: [V; N],
        intersect: impl FnOnce(&mut Shader, usize, &Self) -> (usize, ProceduralHit<N>),
    ) -> (usize, [V; N]) {
        let query = Self::start(s, entry, &ray);
        let (proceed, candidate, commit, done) =
            (s.m.new_block(), s.m.new_block(), s.m.new_block(), s.m.new_block());
        s.m.terminate(entry, Term::Br(proceed));
        let limit = s.m.phi(proceed, s.t.f32);
        let words = miss.map(|_| s.m.phi(proceed, s.t.i32));
        let more = s.op(proceed, "rayQuery_Proceed.i1", Attr::NoUnwind, s.t.i1, 180, &[query.0]);
        s.m.terminate(proceed, Term::CondBr(more, candidate, done));
        let (test, hit) = intersect(s, candidate, &query);
        let lower = s.m.cmp(test, pred::OGE, hit.distance, ray.t_min);
        let upper = s.m.cmp(test, pred::OLT, hit.distance, limit);
        let in_range = s.m.bin(test, Bin::And, lower, upper);
        let accepted = s.m.bin(test, Bin::And, hit.accepted, in_range);
        s.m.terminate(test, Term::CondBr(accepted, commit, proceed));
        s.op(commit, "rayQuery_CommitProceduralPrimitiveHit", Attr::NoUnwind,
            s.t.void, 183, &[query.0, hit.distance]);
        s.m.terminate(commit, Term::Br(proceed));
        s.m.set_phi(limit, vec![(ray.t_max, entry), (limit, test), (hit.distance, commit)]);
        for (i, &word) in words.iter().enumerate() {
            s.m.set_phi(word, vec![(miss[i], entry), (word, test), (hit.words[i], commit)]);
        }
        (done, words)
    }

    fn word(&self, s: &mut Shader, block: usize, op: u32) -> V {
        s.op(block, "rayQuery_StateScalar.i32", Attr::ReadOnly, s.t.i32, op, &[self.0])
    }

    #[cfg(all(windows, feature = "host"))]
    fn barycentric(&self, s: &mut Shader, block: usize, committed: bool, component: u8) -> V {
        let component = s.m.i8(component);
        let op = if committed { 194 } else { 193 };
        s.op(block, "rayQuery_StateVector.f32", Attr::ReadOnly, s.t.f32, op, &[self.0, component])
    }

    #[cfg(all(windows, feature = "host"))]
    fn distance(&self, s: &mut Shader, block: usize) -> V {
        s.op(block, "rayQuery_StateScalar.f32", Attr::ReadOnly, s.t.f32, 200, &[self.0])
    }

    fn candidate_ray(&self, s: &mut Shader, block: usize) -> ([V; 3], [V; 3]) {
        let mut vector = |op| std::array::from_fn(|component| {
            let i = s.m.i8(component as u8);
            s.op(block, "rayQuery_StateVector.f32", Attr::ReadOnly, s.t.f32, op, &[self.0, i])
        });
        (vector(205), vector(206))
    }

    /// Apply a proven signed facing field to a triangle candidate. The AS
    /// winding must make DXR front-facing agree with a positive triangle
    /// denominator. A shader that needs this predicate must receive every
    /// relevant triangle as a non-opaque candidate.
    #[cfg(all(windows, feature = "host"))]
    fn signed_face_cull(&self, s: &mut Shader, block: usize, word: V, (shift, width): (u32, u32), reversed: V) -> V {
        let left = s.m.i32(32 - width - shift);
        let right = s.m.i32(32 - width);
        let word = s.m.bin(block, Bin::Shl, word, left);
        let factor = s.m.bin(block, Bin::AShr, word, right);
        let zero = s.m.i32(0);
        let cull_front = s.m.cmp(block, pred::SLT, factor, zero);
        let cull_back = s.m.cmp(block, pred::SGT, factor, zero);
        let front = s.op(block, "rayQuery_StateScalar.i1", Attr::ReadOnly, s.t.i1, 191, &[self.0]);
        let front = s.m.bin(block, Bin::Xor, front, reversed);
        s.m.select(block, front, cull_front, cull_back)
    }
}

/// A synthetic query for the host's DXR build and traversal tests. Heap slot
/// zero is the TLAS. Root UAV u0 in the root-view space receives 17 records of
/// eight dwords (status, instance ID/index, geometry and primitive indices,
/// distance and barycentrics), with zeroes for misses.
#[cfg(all(windows, feature = "host"))]
pub(super) fn probe() -> super::HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([17, 1, 1]);
    let entry = s.entry;
    let output = s.root_uav_handle(0);
    let lane = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
    let z = s.m.i32(0);
    let one = s.m.i32(1);
    let two = s.m.i32(2);
    let three = s.m.i32(3);
    let four = s.m.i32(4);
    let opaque = s.m.i32(5);
    let reject_all = s.m.i32(9);
    let first_hit = s.m.i32(10);
    let f0 = s.m.f32(0);
    let f1 = s.m.f32(1_f32.to_bits());
    let f5 = s.m.f32(5_f32.to_bits());
    let far = s.m.f32(10_f32.to_bits());
    let match_lane = s.m.cmp(entry, pred::EQ, lane, one);
    let (matching, excluded) = (s.m.i32(0x5a), s.m.i32(0x80));
    let mask = s.m.select(entry, match_lane, excluded, matching);
    let too_near = s.m.cmp(entry, pred::EQ, lane, three);
    let too_far = s.m.cmp(entry, pred::EQ, lane, four);
    let t_min = s.m.select(entry, too_near, f5, f0);
    let t_max = s.m.select(entry, too_far, f1, far);
    let min_two = s.m.i32(11);
    let min_three = s.m.i32(12);
    let max_three = s.m.i32(13);
    let empty = s.m.i32(14);
    let f2 = s.m.f32(2_f32.to_bits());
    let f3 = s.m.f32(3_f32.to_bits());
    let min_two = s.m.cmp(entry, pred::EQ, lane, min_two);
    let min_three = s.m.cmp(entry, pred::EQ, lane, min_three);
    let max_three = s.m.cmp(entry, pred::EQ, lane, max_three);
    let empty = s.m.cmp(entry, pred::EQ, lane, empty);
    let inclusive = s.m.bin(entry, Bin::Or, min_two, min_three);
    let inclusive = s.m.bin(entry, Bin::Or, inclusive, empty);
    let minimum = s.m.select(entry, min_two, f2, f3);
    let minimum = positive_inclusive_min(&mut s, entry, minimum);
    let t_min = s.m.select(entry, inclusive, minimum, t_min);
    let bounded = s.m.bin(entry, Bin::Or, max_three, empty);
    let t_max = s.m.select(entry, bounded, f3, t_max);
    let force_opaque = s.m.cmp(entry, pred::EQ, lane, opaque);
    let flags = s.m.select(entry, force_opaque, one, z);
    let alpha_edge = s.m.i32(6);
    let alpha_edge = s.m.cmp(entry, pred::EQ, lane, alpha_edge);
    let low_y = s.m.f32((-0.75_f32).to_bits());
    let origin_y = s.m.select(entry, alpha_edge, low_y, f0);
    let back = s.m.i32(7);
    let back = s.m.cmp(entry, pred::EQ, lane, back);
    let cull_back = s.m.i32(0x10);
    let flags = s.m.select(entry, back, cull_back, flags);
    let front = s.m.i32(8);
    let front = s.m.cmp(entry, pred::EQ, lane, front);
    let cull_front = s.m.i32(0x20);
    let flags = s.m.select(entry, front, cull_front, flags);
    let first_hit = s.m.cmp(entry, pred::EQ, lane, first_hit);
    let end_on_accept = s.m.i32(4);
    let flags = s.m.select(entry, first_hit, end_on_accept, flags);
    let cull_near = s.m.i32(15);
    let cull_all = s.m.i32(16);
    let cull_near = s.m.cmp(entry, pred::EQ, lane, cull_near);
    let cull_all = s.m.cmp(entry, pred::EQ, lane, cull_all);
    let candidate_cull = s.m.bin(entry, Bin::Or, cull_near, cull_all);
    let flags = s.m.select(entry, candidate_cull, two, flags); // Force non-opaque.
    let ray = Ray {
        scene_slot: z, origin: [f0, origin_y, f0], direction: [f0, f0, f1],
        t_min, t_max, flags, mask,
    };
    let (query, done) = Query::trace_triangles(&mut s, entry, ray, |s, test, query| {
        let u = query.barycentric(s, test, false, 0);
        let threshold = s.m.f32(0.25_f32.to_bits());
        let alpha = s.m.cmp(test, pred::OGT, u, threshold);
        let material = s.m.new_block();
        let join = s.m.new_block();
        s.m.terminate(test, Term::CondBr(alpha, material, join));
        // In the synthetic BLAS, geometry 0 is closer than geometry 1.
        let geometry = query.word(s, material, 203); // CandidateGeometryIndex
        let near = s.m.cmp(material, pred::EQ, geometry, z);
        let reject_near = s.m.cmp(material, pred::EQ, lane, two);
        let reject_near = s.m.bin(material, Bin::Or, reject_near, first_hit);
        let reject_near = s.m.bin(material, Bin::And, reject_near, near);
        let reject_opaque = s.m.cmp(material, pred::EQ, lane, opaque);
        let reject_all = s.m.cmp(material, pred::EQ, lane, reject_all);
        let reject = s.m.bin(material, Bin::Or, reject_all, reject_opaque);
        let reject = s.m.bin(material, Bin::Or, reject, reject_near);
        // Use the synthetic geometry's index to select a signed cull field.
        // On these rays a negative field culls a front face, a positive
        // field culls a back face. Every potential hit reaches this test.
        let cull_front = s.m.bin(material, Bin::Or, near, cull_all);
        let negative = s.m.i32(0b11 << 3);
        let positive = s.m.i32(0b01 << 3);
        let signed_field = s.m.select(material, cull_front, negative, positive);
        let signed_field = s.m.select(material, candidate_cull, signed_field, z);
        let reversed = s.m.bool(false);
        let culled = query.signed_face_cull(s, material, signed_field, (3, 2), reversed);
        let reject = s.m.bin(material, Bin::Or, reject, culled);
        let yes = s.m.bool(true);
        let accept = s.m.bin(material, Bin::Xor, reject, yes);
        s.m.terminate(material, Term::Br(join));
        let accepted = s.m.phi(join, s.t.i1);
        let no = s.m.bool(false);
        s.m.set_phi(accepted, vec![(no, test), (accept, material)]);
        (join, accepted)
    });
    let hit = s.m.new_block();
    let store = s.m.new_block();
    let status = query.word(&mut s, done, 184); // CommittedStatus
    let triangle = s.m.cmp(done, pred::EQ, status, one);
    s.m.terminate(done, Term::CondBr(triangle, hit, store));
    let instance_id = query.word(&mut s, hit, 208);
    let instance_index = query.word(&mut s, hit, 207);
    let geometry = query.word(&mut s, hit, 209);
    let primitive = query.word(&mut s, hit, 210);
    let t = query.distance(&mut s, hit);
    let u = query.barycentric(&mut s, hit, true, 0);
    let v = query.barycentric(&mut s, hit, true, 1);
    s.m.terminate(hit, Term::Br(store));
    let mut values = vec![status];
    for (n, value) in [instance_id, instance_index, geometry, primitive, t, u, v].into_iter().enumerate() {
        let bits = if n >= 4 { s.m.cast(hit, Cast::Bitcast, value, s.t.i32) } else { value };
        let phi = s.m.phi(store, s.t.i32);
        s.m.set_phi(phi, vec![(bits, hit), (z, done)]);
        values.push(phi);
    }
    let stride = s.m.i32(32);
    let base = s.m.bin(store, Bin::Mul, lane, stride);
    let second = s.m.i32(16);
    let next = s.m.bin(store, Bin::Add, base, second);
    let index = s.m.undef(s.t.i32);
    let all = s.m.i8(15);
    for (at, words) in [(base, &values[..4]), (next, &values[4..])] {
        s.op(store, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
            &[output, at, index, words[0], words[1], words[2], words[3], all, four]);
    }
    s.m.terminate(store, Term::Ret);
    super::HostShader {
        stage: crate::native::HwStage::Cs, dxil: s.finish(), user_data: Vec::new(),
        samplers: Vec::new(), static_samplers: Vec::new(),
        root_cbvs: Vec::new(), root_srvs: Vec::new(), root_uavs: vec![0],
        root_indexed_views: Vec::new(),
    }
}

/// Compare an entire software walk with a procedural RayQuery over the
/// same two triangles. The fixture's BLAS has one AABB per geometry.
#[cfg(all(windows, feature = "host"))]
pub(super) fn endpoint_probe(native: bool) -> super::HostShader {
    let mut s = Shader::new(false);
    s.threads = Some([10, 1, 1]);
    let entry = s.entry;
    let output = s.root_uav_handle(0);
    let lane = s.op(entry, "flattenedThreadIdInGroup.i32", Attr::ReadNone, s.t.i32, 96, &[]);
    let zero = s.m.i32(0);
    let one = s.m.i32(1);
    let f0 = s.m.f32(0);
    let f1 = s.m.f32(1.0_f32.to_bits());
    let f2 = s.m.f32(2.0_f32.to_bits());
    let f10 = s.m.f32(10.0_f32.to_bits());
    let is_lane = |s: &mut Shader, n| {
        let n = s.m.i32(n);
        s.m.cmp(entry, pred::EQ, lane, n)
    };
    let mask_out = is_lane(&mut s, 1);
    let min_one = is_lane(&mut s, 3);
    let max_one = is_lane(&mut s, 4);
    let reverse = is_lane(&mut s, 5);
    let outside = is_lane(&mut s, 6);
    let first = is_lane(&mut s, 7);
    let empty = is_lane(&mut s, 8);
    let reject_all = is_lane(&mut s, 9);
    let reject_near = is_lane(&mut s, 2);
    let reject_near = s.m.bin(entry, Bin::Or, reject_near, max_one);
    let reject_near = s.m.bin(entry, Bin::Or, reject_near, first);
    let fneg = s.m.f32((-1.0_f32).to_bits());
    let fside = s.m.f32(0.75_f32.to_bits());
    let side = s.m.select(entry, outside, fside, f0);
    let direction = [f0, f0, s.m.select(entry, reverse, fneg, f1)];
    let min = s.m.select(entry, min_one, f1, f0);
    let max = s.m.select(entry, max_one, f1, f10);
    let max = s.m.select(entry, empty, f0, max);

    let miss = [zero; 4];
    let candidate = |s: &mut Shader, block, geometry, origin: [V; 3], direction: [V; 3]| {
        let z = s.m.cast(block, Cast::UiToFp, geometry, s.t.f32);
        let vertices = [[fneg, fneg, z], [f0, f1, z], [f1, fneg, z]];
        let relative = vertices.map(|p| std::array::from_fn(|i| s.m.bin(block, Bin::Sub, p[i], origin[i])));
        let inverse = direction.map(|d| s.m.bin(block, Bin::SDiv, f1, d));
        let [numerator, denom, u, _] = super::lower::intersect::triangle(s, block, relative, direction, inverse)
            .map(|w| s.m.cast(block, Cast::Bitcast, w, s.t.f32));
        let reciprocal = s.m.bin(block, Bin::SDiv, f1, denom);
        let distance = s.m.bin(block, Bin::Mul, numerator, reciprocal);
        let u = s.m.bin(block, Bin::Mul, u, reciprocal);
        let near = s.m.cmp(block, pred::EQ, geometry, zero);
        let reject = s.m.bin(block, Bin::And, reject_near, near);
        let reject = s.m.bin(block, Bin::Or, reject, reject_all);
        let yes = s.m.bool(true);
        let accepted = s.m.bin(block, Bin::Xor, reject, yes);
        let bits = s.m.cast(block, Cast::Bitcast, distance, s.t.i32);
        let bary = s.m.cast(block, Cast::Bitcast, u, s.t.i32);
        ProceduralHit { distance, accepted, words: [one, geometry, bits, bary] }
    };
    let (done, words) = if native {
        let mask = s.m.select(entry, mask_out, zero, one);
        let first_only = s.m.i32(4);
        let flags = s.m.select(entry, first, first_only, zero);
        let ray = Ray {
            scene_slot: zero, origin: [side, side, f2], direction,
            t_min: min, t_max: max, flags, mask,
        };
        Query::trace_procedural(&mut s, entry, ray, miss, |s, test, query| {
            let geometry = query.word(s, test, 203);
            let (origin, direction) = query.candidate_ray(s, test);
            (test, candidate(s, test, geometry, origin, direction))
        })
    } else {
        // The reference visits the two leaves in order. The first-hit ray
        // has exactly one accepted leaf, regardless of traversal order.
        let (walk, test, done) = (s.m.new_block(), s.m.new_block(), s.m.new_block());
        s.m.terminate(entry, Term::Br(walk));
        let geometry = s.m.phi(walk, s.t.i32);
        let limit = s.m.phi(walk, s.t.f32);
        let words = miss.map(|_| s.m.phi(walk, s.t.i32));
        let two = s.m.i32(2);
        let yes = s.m.bool(true);
        let visible = s.m.bin(walk, Bin::Xor, mask_out, yes);
        let leaves = s.m.cmp(walk, pred::IULT, geometry, two);
        let more = s.m.bin(walk, Bin::And, visible, leaves);
        s.m.terminate(walk, Term::CondBr(more, test, done));
        let hit = candidate(&mut s, test, geometry, [side, side, f0], direction);
        let lower = s.m.cmp(test, pred::OGE, hit.distance, min);
        let upper = s.m.cmp(test, pred::OLT, hit.distance, limit);
        let clipped = s.m.bin(test, Bin::And, lower, upper);
        let accepted = s.m.bin(test, Bin::And, hit.accepted, clipped);
        let stop = s.m.bin(test, Bin::And, first, accepted);
        let index = s.m.bin(test, Bin::Add, geometry, one);
        let index = s.m.select(test, stop, two, index);
        let extent = s.m.select(test, accepted, hit.distance, limit);
        s.m.terminate(test, Term::Br(walk));
        s.m.set_phi(geometry, vec![(zero, entry), (index, test)]);
        s.m.set_phi(limit, vec![(max, entry), (extent, test)]);
        for (i, &word) in words.iter().enumerate() {
            let selected = s.m.select(test, accepted, hit.words[i], word);
            s.m.set_phi(word, vec![(miss[i], entry), (selected, test)]);
        }
        (done, words)
    };
    let stride = s.m.i32(16);
    let byte = s.m.bin(done, Bin::Mul, lane, stride);
    let element = s.m.undef(s.t.i32);
    let all = s.m.i8(15);
    let align = s.m.i32(4);
    let [hit, index, t, u] = words;
    s.op(done, "rawBufferStore.i32", Attr::NoUnwind, s.t.void, 140,
        &[output, byte, element, hit, index, t, u, all, align]);
    s.m.terminate(done, Term::Ret);
    super::HostShader {
        stage: crate::native::HwStage::Cs, dxil: s.finish(), user_data: Vec::new(),
        samplers: Vec::new(), static_samplers: Vec::new(),
        root_cbvs: Vec::new(), root_srvs: Vec::new(), root_uavs: vec![0],
        root_indexed_views: Vec::new(),
    }
}
