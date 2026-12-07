//! Decode the leaves of a rehydrated version-6 bottom level. The root
//! belongs to the consuming instance. A header may describe a wider
//! hierarchy than that instance visits. Validate the entire reachable
//! hierarchy before handing any triangles to the procedural recorder.

use super::{Instance, VisibilityInstance, VisibilityTriangle, dword, visibility::{expand_bounds, triangle_bounds}};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashSet;
use victory_shader::bvh;
use victory_shader::emit::{VISIBILITY_BOX_BYTES, VISIBILITY_LEAF_BYTES};

// The compact walk selects a different participation bit from both walks
// in the paired variant. A scene can contain instances for either one.
pub(crate) const COMPACT_INSTANCE_ACTIVE: u32 = 1 << 31;
pub(crate) const NEAR_FAR_INSTANCE_ACTIVE: u32 = 1 << 30;
/// Each visibility stack extracts 29 link bits after testing the miss sentinel.
pub(crate) const CHILD_LINK_MASK: u32 = (1 << 29) - 1;
// In both visibility walks, bit 7 of the word at byte 48 lets kind zero
// advance to kind one in the same node without another box test.
pub(super) const PAIRED_TRIANGLE: u32 = 1 << 7;

pub(crate) fn zero_basis(transform: &[u32; 12]) -> bool {
    transform[3..].iter().all(|word| word & 0x7fff_ffff == 0)
}

fn visibility_origin_misses(transform: &[u32; 12], translation_only: bool) -> bool {
    let nonfinite = |word: &u32| word & 0x7f80_0000 == 0x7f80_0000;
    transform[..3].iter().any(nonfinite)
        || !translation_only && transform[6..].iter().any(nonfinite)
}

/// Decodes the fields used by the compact visibility walks when they
/// enter a BLAS. The node stores a world-to-object basis and offset. DXR
/// instance descriptors take the inverse, in row-major order. These
/// walks test only visibility, so the slot number can serve as InstanceID
/// and all active instances participate in the all-bits ray mask.
pub(crate) fn visibility_instance(
    active_mask: u32, [pointer, flags, control, child, base]: [u32; 5], transform: [u32; 12], slot: u32,
) -> Result<Option<VisibilityInstance>> {
    const ROOT_MASK: u32 = 0x3fff_ffff;
    let root = child & ROOT_MASK;
    if flags & active_mask == 0 || root == ROOT_MASK {
        return Ok(None);
    }
    ensure!(slot < 1 << 24, "visibility instance exceeds the DXR ID range");
    let translation_only = child & (1 << 31) != 0;
    // A non-finite translation or fused coefficient poisons the object-ray
    // origin even for a zero input to that multiply. A slab can ignore a
    // NaN axis, but the triangle's shear produces an unordered edge or depth.
    // The first basis column uses legacy multiply, which can suppress the
    // non-finite coefficient for a zero world-ray X component.
    if visibility_origin_misses(&transform, translation_only) {
        return Ok(None);
    }
    if !translation_only && zero_basis(&transform) {
        // This basis maps the ray direction to zero. The compact walks'
        // triangle test cannot hit, because its shear produces a NaN
        // determinant. Preserve the instance slot as inactive in DXR.
        return Ok(None);
    }
    ensure!(base != 0, "active visibility instance has no BLAS address");
    let transform = transform.map(|word| f64::from(f32::from_bits(word)));
    let [x, y, z, a, b, c, d, e, f, g, h, i] = transform;
    let inverse = if translation_only {
        // The visibility walk adds the stored translation to the world ray.
        [1.0, 0.0, 0.0, -x, 0.0, 1.0, 0.0, -y, 0.0, 0.0, 1.0, -z]
    } else {
        let rows = [[e * i - f * h, c * h - b * i, b * f - c * e],
            [f * g - d * i, a * i - c * g, c * d - a * f],
            [d * h - e * g, b * g - a * h, a * e - b * d]];
        let determinant = a * rows[0][0] + b * rows[1][0] + c * rows[2][0];
        ensure!(determinant.is_finite() && determinant != 0.0, "singular visibility instance basis");
        let mut inverse = [0.0; 12];
        for (row, [r, s, t]) in inverse.chunks_exact_mut(4).zip(rows) {
            row.copy_from_slice(&[r / determinant, s / determinant, t / determinant,
                -(r * x + s * y + t * z) / determinant]);
        }
        inverse
    }.map(|word| word as f32);
    ensure!(inverse.iter().all(|word| word.is_finite()), "non-finite visibility instance transform");
    Ok(Some(VisibilityInstance {
        instance: Instance {
            transform: inverse,
            id_and_mask: 0xff00_0000 | slot,
            contribution_and_flags: 0,
            bottom_level: u64::from(base) << 8,
        },
        subtree: Some(root),
        cull: (control << 4) as i32 >> 30,
        source_pointer: pointer,
        source_words: [flags, control],
    }))
}

pub(crate) struct Leaves {
    pub(crate) triangles: Vec<VisibilityTriangle>,
    pub(crate) guarded: usize,
    pub(crate) zero_links: usize,
    pub(crate) nan_misses: usize,
    pub(crate) selector_misses: usize,
    pub(crate) procedural_misses: usize,
    pub(super) records: Vec<(u32, u32, u32)>,
    edges: Vec<([f32; 6], u32)>,
}

impl Leaves {
    fn finite_ancestor(&self, mut path: u32) -> Option<[f32; 6]> {
        while path != 0 {
            let (bounds, parent) = self.edges[(path - 1) as usize];
            if bounds.iter().all(|value| value.is_finite()) {
                return Some(std::array::from_fn(|i| {
                    if i < 3 { bounds[i].min(bounds[i + 3]) } else { bounds[i].max(bounds[i - 3]) }
                }));
            }
            path = parent;
        }
        None
    }

    pub(super) fn candidate_bounds(&self) -> Result<Vec<[f32; 6]>> {
        self.triangles.iter().zip(&self.records).map(|(triangle, &(path, _, _))| {
            if triangle.iter().flatten().all(|value| value.is_finite()) {
                triangle_bounds(triangle)
            } else {
                expand_bounds(self.finite_ancestor(path).context("infinite BLAS vertex has no finite source box")?)
            }
        }).collect()
    }

    /// Path links are relative to the leaf record array, so a packed
    /// subtree can move as a unit into the TLAS metadata buffer.
    pub(crate) fn words(&self) -> Result<Vec<u32>> {
        let edge_count = if self.guarded == 0 { 0 } else { self.edges.len() };
        let edge_base = self.triangles.len() as u64 * u64::from(VISIBILITY_LEAF_BYTES);
        let bytes = edge_base + edge_count as u64 * u64::from(VISIBILITY_BOX_BYTES);
        ensure!(bytes <= u64::from(u32::MAX), "visibility subtree metadata exceeds 32-bit byte offsets");
        let offset = |edge| if edge == 0 { 0 } else { edge_base as u32 + (edge - 1) * VISIBILITY_BOX_BYTES };
        let mut words = Vec::with_capacity((bytes / 4) as usize);
        for (triangle, &(path, pointer, source_flags)) in self.triangles.iter().zip(&self.records) {
            words.extend(triangle.iter().flatten().map(|value| value.to_bits()));
            words.extend([offset(path), pointer, source_flags]);
        }
        for &(bounds, parent) in self.edges.iter().take(edge_count) {
            words.extend(bounds.map(f32::to_bits));
            words.push(offset(parent));
        }
        Ok(words)
    }
}

enum Visit {
    Node { pointer: u32, envelope: [f32; 6], path: u32, parent: Option<u32>, force_path: bool },
    LeaveBox(u32),
}

pub(crate) fn leaves(bytes: &[u8], root: u32) -> Result<Leaves> {
    const NODE: usize = 64;
    ensure!(bytes.len() >= NODE, "truncated BLAS header");
    let header = dword(bytes, 0);
    ensure!(header & 0x8100_ffff == 0x8000_0006, "expected a rehydrated version-6 BLAS");
    ensure!(root != bvh::NONE, "visibility BLAS has no subtree root");
    let size = (dword(bytes, 4) as usize + 1) * NODE;
    let bytes = bytes.get(..size).context("truncated rehydrated BLAS")?;

    let mut out = Leaves {
        triangles: Vec::new(), guarded: 0, zero_links: 0, nan_misses: 0,
        selector_misses: 0, procedural_misses: 0,
        records: Vec::new(), edges: Vec::new(),
    };
    let bounds = [f32::NEG_INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY,
        f32::INFINITY, f32::INFINITY, f32::INFINITY];
    let mut pending = vec![Visit::Node { pointer: root, envelope: bounds, path: 0, parent: None, force_path: false }];
    let mut ancestors = HashSet::new();
    while let Some(visit) = pending.pop() {
        let (pointer, envelope, path, parent, force_path) = match visit {
            Visit::Node { pointer, envelope, path, parent, force_path } => (pointer, envelope, path, parent, force_path),
            Visit::LeaveBox(pointer) => {
                ancestors.remove(&pointer);
                continue;
            }
        };
        if pointer == bvh::NONE {
            continue;
        }
        let kind = pointer & 7;
        let offset = (pointer >> 3) as usize * NODE;
        let width = if kind == 5 { 2 * NODE } else { NODE };
        // The visibility walk goes to its stack/replay path when the
        // current link is below one and only accepts a positive stack entry.
        // A zero child therefore does not run the node test on the header.
        if pointer == 0 && parent.is_some() {
            out.zero_links += 1;
            continue;
        }
        if kind == 7 {
            // The compact and paired shadow walks call the node test,
            // then explicitly exclude kind seven from the instance branch.
            // It has no candidate result and reaches the stack again.
            out.procedural_misses += 1;
            continue;
        }
        let link = || format!("node {pointer:#x} from {parent:?} at byte {offset} of {size}");
        if kind == 6 {
            let node = bytes.get(offset..offset + NODE).context("BLAS instance pointer out of range").with_context(link)?;
            let flags = dword(node, 48);
            let child = dword(node, 56) & 0x3fff_ffff;
            if flags & (COMPACT_INSTANCE_ACTIVE | NEAR_FAR_INSTANCE_ACTIVE) == 0 || child == 0x3fff_ffff {
                continue;
            }
        }
        ensure!(offset != 0, "BLAS pointer names its header");
        let node = bytes.get(offset..offset + width).context("BLAS pointer out of range").with_context(link)?;
        let mut words = [0; 28];
        for (i, dst) in words.iter_mut().take(width / 4).enumerate() {
            *dst = dword(node, i * 4);
        }
        match kind {
            0..=3 => {
                if kind == 0 && words[12] & PAIRED_TRIANGLE != 0 {
                    pending.push(Visit::Node { pointer: pointer | 1, envelope, path, parent, force_path });
                }
                let id = words[15] >> (8 * kind);
                let (i, j) = (id & 3, id >> 2 & 3);
                if i == j || i == 3 || j == 3 {
                    // The node op wraps the first selector and maps nibble
                    // three to vertex zero. Every such pair picks a vertex
                    // twice, so the determinant is zero or NaN.
                    out.selector_misses += 1;
                    continue;
                }
                let vertices = bvh::triangle_vertices(&words, kind);
                if vertices.iter().flatten().any(|v| v.is_nan()) {
                    // This vertex reaches the shear and then at least two
                    // terms of the determinant. The ordered comparison
                    // in the source triangle test refuses that candidate.
                    out.nan_misses += 1;
                    continue;
                }
                // Infinity can produce a zero-distance hit through the
                // legacy multiply. Use a finite source box as the DXR
                // candidate gate and retain the original vertex bits.
                let infinite = vertices.iter().flatten().any(|v| v.is_infinite());
                ensure!(!infinite || out.finite_ancestor(path).is_some(), "infinite BLAS vertex has no finite source box");
                // A spatial split can put only a portion of the original
                // triangle in this branch. Retain the source path on that
                // candidate. Clipping the triangle would change the source
                // test, which reaches the leaf after independent slab tests.
                let contained = !infinite && !force_path && vertices.iter().all(|v| (0..3).all(|axis| {
                    envelope[axis] <= v[axis] && v[axis] <= envelope[axis + 3]
                }));
                out.guarded += usize::from(!contained);
                out.records.push((if contained { 0 } else { path }, pointer, words[12]));
                out.triangles.push(vertices);
            }
            4 | 5 => {
                // A shared internal subtree needs each incoming box path.
                // Only a revisit before leaving it is a cycle.
                ensure!(ancestors.insert(pointer), "cyclic BLAS box");
                pending.push(Visit::LeaveBox(pointer));
                let bounds = if kind == 4 { bvh::boxes16(&words) } else { bvh::boxes32(&words) };
                for (child, mut bounds) in bvh::children(&words).into_iter().zip(bounds).rev() {
                    if child == bvh::NONE || bounds[0].is_nan() {
                        continue;
                    }
                    let force_path = force_path || bounds.iter().any(|v| v.is_nan());
                    // The source slab test takes min/max of both endpoints
                    // after subtracting the origin and scaling by the ray.
                    // Preserve that interval for reversed and unbounded
                    // endpoints when deciding if it needs the source path.
                    let endpoints = bounds;
                    for axis in 0..3 {
                        let a = bounds[axis];
                        let b = bounds[axis + 3];
                        bounds[axis] = if a.is_nan() && b.is_nan() { envelope[axis] } else { a.min(b).max(envelope[axis]) };
                        bounds[axis + 3] = if a.is_nan() && b.is_nan() { envelope[axis + 3] } else { a.max(b).min(envelope[axis + 3]) };
                    }
                    out.edges.push((endpoints, path));
                    let edge = u32::try_from(out.edges.len()).context("too many visibility box edges")?;
                    pending.push(Visit::Node {
                        pointer: child & CHILD_LINK_MASK, envelope: bounds, path: edge, parent: Some(pointer), force_path,
                    });
                }
            }
            _ => bail!("non-triangle leaf in visibility BLAS"),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transforms_visibility_nodes_into_dxr_instances() {
        let fields = [22, NEAR_FAR_INSTANCE_ACTIVE, 2 << 26, 13, 0x64];
        let words = [2.0_f32, 6., 4., 0., -2., 0., 1., 0., 0., 0., 0., 4.].map(f32::to_bits);
        let instance = visibility_instance(NEAR_FAR_INSTANCE_ACTIVE, fields, words, 7).unwrap().unwrap();
        assert_eq!(instance.instance.transform, [0., 1., 0., -6., -0.5, 0., 0., 1., 0., 0., 0.25, -1.]);
        assert_eq!(instance.instance.bottom_level, 0x6400);
        assert_eq!(instance.instance.id_and_mask, 0xff00_0007);
        assert_eq!(instance.cull, -2);
        assert_eq!(instance.subtree, Some(13));
        assert_eq!(instance.source_pointer, 22);
        assert_eq!(instance.source_words, [NEAR_FAR_INSTANCE_ACTIVE, 2 << 26]);
        assert!(visibility_instance(COMPACT_INSTANCE_ACTIVE, fields, words, 7).unwrap().is_none());

        let mut fields = fields;
        fields[1] = COMPACT_INSTANCE_ACTIVE;
        fields[3] |= 1 << 31;
        let instance = visibility_instance(COMPACT_INSTANCE_ACTIVE, fields, words, 0).unwrap().unwrap();
        assert_eq!(instance.instance.transform, [1., 0., 0., -2., 0., 1., 0., -6., 0., 0., 1., -4.]);
        assert_eq!(instance.subtree, Some(13));
        assert!(visibility_instance(NEAR_FAR_INSTANCE_ACTIVE, fields, words, 0).unwrap().is_none());
        assert!(visibility_instance(COMPACT_INSTANCE_ACTIVE, fields, [f32::NAN.to_bits(); 12], 0).unwrap().is_none());

        fields[3] = 13;
        let zero = [(-0.0_f32).to_bits(); 12];
        assert!(visibility_instance(COMPACT_INSTANCE_ACTIVE, fields, zero, 0).unwrap().is_none());
        let ray = bvh::Ray::new([0.25, 0.25, 0.], [0.; 3], 10.);
        assert_eq!(bvh::triangle(&[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]], &ray), bvh::MISS);
        let mut singular = words;
        singular[9..].fill(0);
        assert!(visibility_instance(COMPACT_INSTANCE_ACTIVE, fields, singular, 0).is_err());

        fields[3] = u32::MAX;
        assert!(visibility_instance(COMPACT_INSTANCE_ACTIVE, fields, words, 0).unwrap().is_none());
    }

    #[test]
    fn nonfinite_origins_miss_triangles_even_when_a_slab_passes() {
        let triangle = [[-1., -1., 1.], [1., -1., 1.], [0., 1., 1.]];
        let bounds = [[-1., -1., 1., 1., 1., 1.]; 4];
        let children = [8, bvh::NONE, bvh::NONE, bvh::NONE];
        let mut fields = [22, NEAR_FAR_INSTANCE_ACTIVE, 0, 13, 0x64];
        let identity = [0_f32, 0., 0., 1., 0., 0., 0., 1., 0., 0., 0., 1.].map(f32::to_bits);
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY] {
            for (origin, direction) in [
                ([value, 0., 0.], [f32::INFINITY, 0., 1.]),
                ([0., value, 0.], [0., 0., 1.]),
                ([0., 0., value], [0., 0., 1.]),
            ] {
                let ray = bvh::Ray::new(origin, direction, 2.);
                assert_eq!(bvh::triangle(&triangle, &ray), bvh::MISS);
            }
            let ray = bvh::Ray::new([value, 0., 0.], [f32::INFINITY, 0., 1.], 2.);
            assert_eq!(bvh::boxes(&children, &bounds, &ray, false)[0], 8);
            let mut transform = identity;
            transform[0] = value.to_bits();
            fields[3] |= 1 << 31;
            assert!(visibility_instance(NEAR_FAR_INSTANCE_ACTIVE, fields, transform, 4).unwrap().is_none());
            fields[3] &= !(1 << 31);
            let mut transform = identity;
            transform[6] = value.to_bits();
            assert!(visibility_instance(NEAR_FAR_INSTANCE_ACTIVE, fields, transform, 4).unwrap().is_none());
            transform[6] = identity[6];
            transform[3] = value.to_bits();
            assert!(visibility_instance(NEAR_FAR_INSTANCE_ACTIVE, fields, transform, 4).is_err());
        }
        let ray = bvh::Ray::new([0.; 3], [0., 0., f32::INFINITY], 2.);
        assert_eq!(bvh::triangle(&triangle, &ray)[0], 0.);
    }

    #[test]
    fn follows_the_second_triangle_without_another_box_link() {
        let mut words = [0u32; 32];
        words[..2].copy_from_slice(&[0x8000_0006, 1]);
        words[19..28].copy_from_slice(&[-1_f32, -1., 1., -1., 1., 1., 1., -1., 1.].map(f32::to_bits));
        words[31] = 9 << 8;
        let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        assert!(leaves(&bytes(&words), 8).unwrap().triangles.is_empty());
        words[28] = PAIRED_TRIANGLE;
        let leaves = leaves(&bytes(&words), 8).unwrap();
        assert_eq!(leaves.triangles, [[[-1., -1., 1.], [1., -1., 1.], [-1., 1., 1.]]]);
        assert_eq!(leaves.words().unwrap()[10..], [9, PAIRED_TRIANGLE]);
    }

    #[test]
    fn decodes_only_the_leaves_reachable_from_the_instance_root() {
        let mut words = [0; 80];
        words[0] = 0x8000_0006;
        words[1] = 4;
        words[12] = 8;
        // A wide box at node 1. Its second child names node 4, but
        // the NaN minimum x makes the source traversal skip that child.
        words[16..20].copy_from_slice(&[24, 32, bvh::NONE, bvh::NONE]);
        words[20..26].copy_from_slice(&[0.0f32, 0., 0., 1., 1., 0.].map(f32::to_bits));
        words[26] = f32::NAN.to_bits();
        words[48..57].copy_from_slice(&[0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.].map(f32::to_bits));
        words[63] = 9;
        let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        let decoded = leaves(&bytes(&words), 13).unwrap();
        assert_eq!(decoded.triangles, [[[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]]]);
        words[18] = 0;
        let header_alias = leaves(&bytes(&words), 13).unwrap();
        assert_eq!(header_alias.zero_links, 1);
        assert_eq!(header_alias.triangles, decoded.triangles);
        words[15] = 9;
        assert_eq!(leaves(&bytes(&words), 13).unwrap().triangles, decoded.triangles);
        words[15] = 0;
        words[18] = bvh::NONE;
        words[64] = f32::NAN.to_bits();
        words[79] = 9;
        words[26] = 0;
        let nan = leaves(&bytes(&words), 13).unwrap();
        assert_eq!(nan.nan_misses, 1);
        assert_eq!(nan.triangles, decoded.triangles);
        words[26] = f32::NAN.to_bits();
        words[16] |= !CHILD_LINK_MASK;
        assert_eq!(leaves(&bytes(&words), 13).unwrap().triangles, decoded.triangles);
        words[20..26].copy_from_slice(&[1., f32::INFINITY, 0., 0., f32::NEG_INFINITY, 0.].map(f32::to_bits));
        assert_eq!(leaves(&bytes(&words), 13).unwrap().triangles, decoded.triangles);
        words[20] = 0.5_f32.to_bits();
        let split = leaves(&bytes(&words), 13).unwrap();
        assert_eq!(split.guarded, 1);
        let packed = split.words().unwrap();
        let leaf_words = (VISIBILITY_LEAF_BYTES / 4) as usize;
        assert_eq!(packed[9], VISIBILITY_LEAF_BYTES);
        assert_eq!(packed[10], 24);
        assert_eq!(packed[leaf_words], 0.5_f32.to_bits());
        assert_eq!(packed[leaf_words + 6], 0);
        words[21] = f32::NAN.to_bits();
        assert_eq!(leaves(&bytes(&words), 13).unwrap().guarded, 1);
        words[21] = 1.0_f32.to_bits();
        words[17] = 24;
        words[26..32].copy_from_slice(&[-0.5_f32, 0., 0., 0.5, 1., 0.].map(f32::to_bits));
        let aliases = leaves(&bytes(&words), 13).unwrap();
        assert_eq!(aliases.triangles, [decoded.triangles[0]; 2]);
        assert_eq!(aliases.guarded, 2);
        let packed = aliases.words().unwrap();
        assert_ne!(packed[9], packed[leaf_words + 9]);
        words[16] = 13;
        assert!(leaves(&bytes(&words), 13).is_err());

        // A readable box whose children all miss still defines a complete
        // subtree. It must not be confused with a missing root.
        words[16..20].fill(bvh::NONE);
        assert!(leaves(&bytes(&words), 13).unwrap().triangles.is_empty());
        assert!(leaves(&bytes(&words), bvh::NONE).is_err());
    }

    #[test]
    fn keeps_shared_box_paths_and_omits_provable_shadow_misses() {
        let mut words = [0; 112];
        words[0] = 0x8000_0006;
        words[1] = 6;
        words[16..20].copy_from_slice(&[28, 28, 40, 0x10007]);
        let bounds = |low, high| [low, 0., 0., high, 1., 0.].map(f32::to_bits);
        words[20..26].copy_from_slice(&bounds(-1., 0.5));
        words[26..32].copy_from_slice(&bounds(0.5, 2.));
        words[48..52].copy_from_slice(&[32, bvh::NONE, bvh::NONE, bvh::NONE]);
        // The child's half-box is a unit square at z = 0.
        words[53] = 0x3c00_0000;
        words[54] = 0x0000_3c00;
        let vertices = [0.0f32, 0., 0., 1., 0., 0., 0., 1., 0.].map(f32::to_bits);
        for at in [64, 80, 96] {
            words[at..at + 9].copy_from_slice(&vertices);
            words[at + 15] = 9;
        }
        words[95] = 3;
        words[96..105].copy_from_slice(&[
            f32::INFINITY, 1., 1., -1., -1., 1., -1., 1., 1.,
        ].map(f32::to_bits));
        let bytes = |words: &[u32]| words.iter().flat_map(|w| w.to_le_bytes()).collect::<Vec<_>>();
        let decoded = leaves(&bytes(&words), 13).unwrap();
        assert_eq!(decoded.triangles.len(), 2);
        assert_eq!(decoded.triangles[0], decoded.triangles[1]);
        assert_eq!(decoded.guarded, 2);
        assert_eq!((decoded.selector_misses, decoded.procedural_misses), (1, 1));
        let packed = decoded.words().unwrap();
        assert_ne!(packed[9], packed[19]);

        // The zero-size source box can genuinely return its child.
        let through_point = bvh::Ray::new([-1.; 3], [1.; 3], 2.);
        assert_eq!(bvh::boxes(&[8; 4], &[[0.; 6]; 4], &through_point, true), [8; 4]);
        words[19] = 48;
        let bounded = leaves(&bytes(&words), 13).unwrap();
        assert_eq!((bounded.triangles.len(), bounded.guarded), (3, 3));
        assert!(bounded.candidate_bounds().unwrap()[2].iter().all(|v| v.is_finite()));
        let unbounded = leaves(&bytes(&words), 48).err().unwrap();
        assert_eq!(unbounded.to_string(), "infinite BLAS vertex has no finite source box");
        let infinite = [[f32::INFINITY, 1., 1.], [-1., -1., 1.], [-1., 1., 1.]];
        let ray = bvh::Ray::new([0., 0., -1.], [0., 0., 1.], 2.);
        let [numerator, denominator, ..] = bvh::triangle(&infinite, &ray);
        assert_eq!([numerator, denominator], [f32::INFINITY; 2]);
        assert_eq!(denominator.recip(), 0.0); // The emitted legacy multiply returns zero.
        // Each rejected selector combination maps to a repeated vertex.
        let mut node = [0; 28];
        for i in 0..15 {
            node[i] = (i as f32).to_bits();
        }
        for kind in 0..4 {
            for i in 0..4 {
                for j in 0..4 {
                    if i == j || i == 3 || j == 3 {
                        node[15] = (i | j << 2) << (kind * 8);
                        let [a, b, c] = bvh::triangle_vertices(&node, kind);
                        assert!(a == b || a == c || b == c, "kind={kind} i={i} j={j}");
                    }
                }
            }
        }
    }
}
