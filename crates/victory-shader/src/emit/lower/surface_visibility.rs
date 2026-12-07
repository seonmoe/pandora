//! Lower the visibility reductions using the same engine rows and material
//! slice lowering as the other surface readers.

use super::*;
use crate::traversal::surface::visibility::{Outputs, Sampled, Shared};
use ray_query::surface::engine::{GEOMETRY_WORDS, SceneReduction, first_hit_classes, resolved_normal};

struct AlphaGate {
    skip: usize,
    join: usize,
    eligible: V,
}

impl AlphaGate {
    fn begin(s: &mut Shader, skip: usize, enabled: V, eligible: V) -> (usize, Self) {
        let body = s.m.new_block();
        let join = s.m.new_block();
        let sample = s.m.bin(skip, Bin::And, enabled, eligible);
        s.m.terminate(skip, Term::CondBr(sample, body, join));
        (body, Self { skip, join, eligible })
    }

    fn finish(self, s: &mut Shader, end: usize, alpha: V, cutoff: V) -> (usize, V) {
        let passes = s.m.cmp(end, pred::OGE, alpha, cutoff);
        s.m.terminate(end, Term::Br(self.join));
        let accepted = s.m.phi(self.join, s.t.i1);
        s.m.set_phi(accepted, vec![(self.eligible, self.skip), (passes, end)]);
        (self.join, accepted)
    }
}

impl Lower<'_> {
    pub(super) fn surface_visibility_ray(&mut self, walk: &Sampled) -> Result<Option<[V; 14]>, Stop> {
        let entry = self.cur;
        let offset = self.x.p.blocks[walk.header].offset;
        let mut read = |value| self.i32_of(value).map_err(|why| unsupported(offset, why));
        let [x, y, z] = walk.origin;
        let origin = [read(x)?, read(y)?, read(z)?];
        let [x, y, z] = walk.direction;
        let direction = [read(x)?, read(y)?, read(z)?];
        let bound = read(walk.bound)?;
        let enable = read(walk.alpha_enabled)?;
        let advance = walk.advance.map(&mut read).transpose()?;
        let carried = walk.retry_seeds.as_ref().map(|seed| {
            let [distance, tag] = seed.other;
            Ok::<_, Stop>((read(distance)?, read(tag)?, seed.excluded.map(&mut read).transpose()?))
        }).transpose()?;
        let [zero, one, miss, no_tag] = [0, 1, u32::MAX, 31].map(|n| self.s.m.i32(n));
        let enabled = self.s.m.cmp(entry, pred::EQ, enable, miss);
        let origin = origin.map(|bits| self.as_float(bits));
        let direction = direction.map(|bits| self.as_float(bits));
        let t_max = self.as_float(bound);
        let t_min = self.s.m.f32(0);
        let flags = self.s.m.i32(2 | 0x200); // Force non-opaque and skip AABBs.
        let mask = self.s.m.i32(0xff);
        let kind = RootType::Other(super::super::USER_ENGINE_SHADOW);
        let [scene_slot, low, high] = [0, 1, 2].map(|word| self.host_word(kind, walk.scene, word));
        let ray = ray_query::Ray { scene_slot, origin, direction, t_min, t_max, flags, mask };
        let mut initial = [zero; 15 + GEOMETRY_WORDS];
        let excluded_seed = if walk.fixed_cutoff { bound } else { self.s.m.i32(10_000_f32.to_bits()) };
        let (other_seed, other_tag_seed, carried_excluded) = carried.unwrap_or((bound, zero, None));
        initial[..14].copy_from_slice(&[bound, miss, miss, miss, zero, zero, zero,
            bound, no_tag, bound, zero, other_seed, other_tag_seed, carried_excluded.unwrap_or(excluded_seed)]);
        let reduction = SceneReduction::begin(&mut self.s, entry, ray, [low, high], initial);
        let (candidate, hit, [best, primitive, row, instance, geometry_index, u, v,
            tagged, tag, group, packed, other, other_tag, excluded, facing, geometry @ ..]) =
            reduction.candidate(&mut self.s);
        let ((block, inst), material_row, flags) = walk.classification;
        let class_row = if walk.fixed_cutoff { hit.material_row } else { hit.alpha_material_row };
        self.vals.insert(material_row, Val::I32(class_row));
        self.cur = candidate;
        self.cur_ir = block;
        self.inst(block, inst)?;
        let flags = self.i32_of(flags).map_err(|why| unsupported(offset, why))?;
        let b = self.cur;
        let [orientation, face] = hit.first_orientation(&mut self.s, b);
        let [bit9, bit11, bit12, bit17, competing] = [0x200, 0x800, 0x1000, 0x20000, 0x3c000].map(|bits| {
            let mask = self.s.m.i32(bits);
            let bits = self.s.m.bin(b, Bin::And, flags, mask);
            self.s.m.cmp(b, pred::NE, bits, zero)
        });
        let no = self.s.m.bool(false);
        let [primary_class, tagged_class, group_class, other_class, excluded_class] = if walk.fixed_cutoff {
            let [primary, tagged, group] = first_hit_classes(&mut self.s, b, flags);
            let included = self.s.m.cmp(b, pred::EQ, bit12, no);
            [primary, tagged, group, self.s.m.bin(b, Bin::And, included, bit11), bit12]
        } else {
            let untagged = self.s.m.cmp(b, pred::EQ, bit9, no);
            let included = self.s.m.cmp(b, pred::EQ, bit11, no);
            let ordinary = self.s.m.bin(b, Bin::And, untagged, included);
            let single = self.s.m.cmp(b, pred::EQ, competing, no);
            [self.s.m.bin(b, Bin::And, ordinary, single), bit9,
                self.s.m.bin(b, Bin::And, ordinary, competing), self.s.m.bin(b, Bin::And, untagged, bit11), no]
        };
        // Keep the hardware interval open while independently finding the
        // closest candidate of each class. Clip their results at the join.
        let [closer, update_tag, update_group, update_other, update_excluded] =
            [(primary_class, best), (tagged_class, tagged), (group_class, group),
                (other_class, other), (excluded_class, excluded)].map(|(class, limit)| {
                let limit = self.s.m.cast(b, Cast::Bitcast, limit, self.s.t.f32);
                let nearer = self.s.m.cmp(b, pred::OLT, hit.distance, limit);
                let eligible = self.s.m.bin(b, Bin::And, class, orientation);
                self.s.m.bin(b, Bin::And, nearer, eligible)
            });
        let eligible = self.s.m.bin(b, Bin::And, primary_class, orientation);
        let sample = if walk.fixed_cutoff {
            let alpha_bit = self.s.m.i32(1 << 23);
            let marked = self.s.m.bin(b, Bin::And, hit.instance_id, alpha_bit);
            let marked = self.s.m.cmp(b, pred::NE, marked, zero);
            self.s.m.bin(b, Bin::And, enabled, marked)
        } else {
            enabled
        };
        let (body, gate) = AlphaGate::begin(&mut self.s, b, sample, eligible);
        let (end, alpha, cutoff, _) = self.surface_material(&walk.sample, &hit, body)?;
        let (end, accepted) = gate.finish(&mut self.s, end, alpha, cutoff);
        let accepted = self.s.m.bin(end, Bin::And, accepted, closer);
        let distance = self.s.m.cast(end, Cast::Bitcast, hit.distance, self.s.t.i32);
        let tag_bits = self.s.m.i32(0x3ff);
        let hit_tag = self.s.m.bin(end, Bin::And, hit.instance_id, tag_bits);
        let hit_other_tag = self.s.m.bin(end, Bin::Add, hit_tag, one);
        let [hit_u, hit_v] = hit.barycentrics.map(|weight| self.s.m.cast(end, Cast::Bitcast, weight, self.s.t.i32));
        let packed_hit = pack_group(&mut self.s, end, class_row, hit.primitive, bit17);
        let mut next = initial;
        next[..15].copy_from_slice(&[
            self.s.m.select(end, accepted, distance, best),
            self.s.m.select(end, accepted, hit.primitive, primitive),
            self.s.m.select(end, accepted, hit.material_row, row),
            self.s.m.select(end, accepted, hit.instance, instance),
            self.s.m.select(end, accepted, hit.geometry, geometry_index),
            self.s.m.select(end, accepted, hit_u, u),
            self.s.m.select(end, accepted, hit_v, v),
            self.s.m.select(end, update_tag, distance, tagged),
            self.s.m.select(end, update_tag, hit_tag, tag),
            self.s.m.select(end, update_group, distance, group),
            self.s.m.select(end, update_group, packed_hit, packed),
            self.s.m.select(end, update_other, distance, other),
            self.s.m.select(end, update_other, hit_other_tag, other_tag),
            self.s.m.select(end, update_excluded, distance, excluded),
            self.s.m.select(end, accepted, face, facing),
        ]);
        // Keep the winning face alongside the selected geometry.
        let (end, selected) = reduction.selected_geometry(&mut self.s, end, &hit, accepted, geometry);
        next[15..].copy_from_slice(&selected);
        let (done, result) = reduction.finish(&mut self.s, end, no, next);
        self.visibility_resolve(walk, done, result, enabled, advance)
    }

    fn visibility_resolve(&mut self, walk: &Sampled, done: usize, result: [V; 15 + GEOMETRY_WORDS],
        enabled: V, advance: Option<V>,
    ) -> Result<Option<[V; 14]>, Stop> {
        let [best, primitive, row, instance, geometry_index, u, v, tagged_bits, hit_tag,
            group_bits, packed_word, other_bits, other_tag_bits, excluded_bits, face, geometry @ ..] = result;
        let [zero, one, miss, no_tag, front, lo16, all_tags] =
            [0, 1, u32::MAX, 31, 254, 0xffff, 0x3ff].map(|n| self.s.m.i32(n));
        self.cur = done;
        let [best_distance, tagged, group, other, excluded] =
            [best, tagged_bits, group_bits, other_bits, excluded_bits].map(|word| self.as_float(word));
        let tagged_in_range = self.s.m.cmp(done, pred::OLE, tagged, best_distance);
        let group_in_range = self.s.m.cmp(done, pred::OLT, group, best_distance);
        let other_in_range = self.s.m.cmp(done, pred::OLE, other, best_distance);
        let excluded = self.s.m.cmp(done, pred::OLE, excluded, best_distance);
        let excluded = self.s.m.select(done, excluded, one, zero);
        let packed = self.s.m.select(done, group_in_range, packed_word, zero);
        let tag = self.s.m.select(done, tagged_in_range, hit_tag, no_tag);
        let other_tag = self.s.m.select(done, other_in_range, other_tag_bits, zero);
        let has_hit = self.s.m.cmp(done, pred::NE, primitive, miss);
        let hit = self.s.m.select(done, has_hit, one, zero);
        let front = self.s.m.cmp(done, pred::EQ, face, front);
        let front = self.s.m.bin(done, Bin::And, front, has_hit);
        let front = self.s.m.select(done, front, one, zero);
        let miss_distance = self.s.m.i32((-1_f32).to_bits());
        let world_distance = if let Some(advance) = advance {
            let advance = self.as_float(advance);
            let distance = self.s.m.bin(done, Bin::Add, best_distance, advance);
            self.s.m.cast(done, Cast::Bitcast, distance, self.s.t.i32)
        } else {
            best
        };
        let hit_distance = self.s.m.select(done, has_hit, world_distance, miss_distance);
        let instance = self.s.m.bin(done, Bin::And, instance, lo16);
        let instance = self.s.m.select(done, has_hit, instance, miss);
        let selected_index = self.s.m.select(done, has_hit, geometry_index, zero);
        let selected_index = if matches!(walk.outputs, Outputs::Single) {
            self.s.m.select(done, enabled, all_tags, selected_index)
        } else {
            selected_index
        };
        let [nx, ny, nz] = resolved_normal(&mut self.s, done, &geometry, face);
        self.tail[walk.header] = Some(done);
        self.s.m.terminate(done, Term::Br(self.block[walk.exit].expect("visibility resolve edge")));
        let result = matches!(walk.outputs, Outputs::Near { .. } | Outputs::Retry).then_some(
            [selected_index, row, instance, v, primitive, front, hit_distance, nx, nz, ny, hit, u, other_tag, excluded]);
        if matches!(walk.outputs, Outputs::Retry) { return Ok(result); }
        let join = &self.x.p.blocks[walk.join];
        let edge = join.preds.iter().position(|&b| b == walk.exit)
            .ok_or_else(|| unsupported(join.offset, "the visibility resolve predecessor"))?;
        let skip = join.preds.iter().position(|&b| b == walk.skip)
            .ok_or_else(|| unsupported(join.offset, "the visibility skip predecessor"))?;
        for phi in &join.phis {
            if phi.args[edge] == phi.args[skip] { continue; }
            // The two nested programs share the output layout after
            // accounting for these register assignments at the join.
            let (outputs, reg) = match (walk.outputs, phi.reg) {
                (Outputs::NestedShifted, Reg::V(reg)) => (Outputs::Nested, match reg {
                    28 => Reg::V(29),
                    29 => Reg::V(28),
                    30 => Reg::V(34),
                    31 => Reg::V(30),
                    34 => Reg::V(31),
                    43 => Reg::V(45),
                    44 => Reg::V(43),
                    45 => Reg::V(44),
                    _ => phi.reg,
                }),
                (outputs, reg) => (outputs, reg),
            };
            let word = match (outputs, reg) {
                (Outputs::Prepare, Reg::V(21)) => tag,
                (Outputs::Prepare, Reg::V(23)) => selected_index,
                (Outputs::Prepare, Reg::V(24)) => row,
                (Outputs::Prepare, Reg::V(31)) => instance,
                (Outputs::Prepare, Reg::V(32)) => v,
                (Outputs::Prepare, Reg::V(33 | 41)) => hit,
                (Outputs::Prepare, Reg::V(34)) => primitive,
                (Outputs::Prepare, Reg::V(36)) => front,
                (Outputs::Prepare, Reg::V(37)) => hit_distance,
                (Outputs::Prepare, Reg::V(40)) => nx,
                (Outputs::Prepare, Reg::V(42)) => u,
                (Outputs::Prepare, Reg::V(45)) => nz,
                (Outputs::Prepare, Reg::V(46)) => ny,
                (Outputs::Near { marker, .. }, Reg::V(reg)) if reg == marker => hit,
                (Outputs::Near { tag, .. }, Reg::V(reg)) if reg == tag => hit_tag,
                (Outputs::Near { .. }, Reg::V(38)) => best,
                // The retry compares new candidates with these raw distances.
                (Outputs::Near { other: [distance, _], .. }, Reg::V(reg)) if reg == distance => other_bits,
                (Outputs::Near { other: [_, tag], .. }, Reg::V(reg)) if reg == tag => other_tag_bits,
                (Outputs::Near { excluded: Some(distance), .. }, Reg::V(reg)) if reg == distance => excluded_bits,
                (Outputs::Near { fixed: true, .. }, Reg::V(37)) |
                    (Outputs::Near { fixed: false, .. }, Reg::V(36)) => group_bits,
                (Outputs::Near { fixed: true, .. }, Reg::V(45)) |
                    (Outputs::Near { fixed: false, .. }, Reg::V(44)) => packed_word,
                (Outputs::Near { fixed: true, .. }, Reg::V(42)) |
                    (Outputs::Near { fixed: false, .. }, Reg::V(43)) => tagged_bits,
                (Outputs::Nested, Reg::V(19)) => packed,
                (Outputs::Nested, Reg::V(20)) => tag,
                (Outputs::Nested, Reg::V(21)) => selected_index,
                (Outputs::Nested, Reg::V(24)) => other_tag,
                (Outputs::Nested, Reg::V(25)) => instance,
                (Outputs::Nested, Reg::V(27)) => row,
                (Outputs::Nested, Reg::V(26)) => v,
                (Outputs::Nested, Reg::V(28)) => front,
                (Outputs::Nested, Reg::V(29)) => primitive,
                (Outputs::Nested, Reg::V(30)) => hit_distance,
                (Outputs::Nested, Reg::V(32)) => best,
                (Outputs::Nested, Reg::V(34)) => hit,
                (Outputs::Nested, Reg::V(35)) => u,
                (Outputs::Nested, Reg::V(36)) => excluded,
                (Outputs::Nested, Reg::V(43)) => ny,
                (Outputs::Nested, Reg::V(44)) => nx,
                (Outputs::Nested, Reg::V(45)) => nz,
                (Outputs::Single, Reg::V(19)) => packed,
                (Outputs::Single, Reg::V(20)) => tag,
                (Outputs::Single, Reg::V(21)) => selected_index,
                (Outputs::Single, Reg::V(24)) => other_tag,
                (Outputs::Single, Reg::V(25)) => instance,
                (Outputs::Single, Reg::V(26)) => row,
                (Outputs::Single, Reg::V(27 | 33)) => v,
                (Outputs::Single, Reg::V(28)) => primitive,
                (Outputs::Single, Reg::V(29)) => front,
                (Outputs::Single, Reg::V(30)) => hit_distance,
                (Outputs::Single, Reg::V(31)) => best,
                (Outputs::Single, Reg::V(32 | 35)) => u,
                (Outputs::Single, Reg::V(34)) => hit,
                (Outputs::Single, Reg::V(36)) => excluded,
                (Outputs::Single, Reg::V(44)) => nx,
                (Outputs::Single, Reg::V(45)) => nz,
                (Outputs::Single, Reg::V(46)) => ny,
                _ => {
                    if let Ok(value) = self.get(phi.args[skip]) {
                        self.vals.insert(phi.args[edge], value);
                    }
                    continue;
                }
            };
            self.vals.insert(phi.args[edge], Val::I32(word));
        }
        Ok(result)
    }

    pub(super) fn surface_visibility_shared(&mut self, join: &Shared, near: [V; 14], retry: [V; 14]) -> Result<(), Stop> {
        let [index, row, instance, v, primitive, front, distance, nx, nz, ny, hit, u, other, excluded] =
            self.probe_hit_words(join.entry, join.retry_edge, retry, near);
        let block = self.cur;
        let target = &self.x.p.blocks[join.target];
        let pred = |block| target.preds.iter().position(|&b| b == block)
            .ok_or_else(|| unsupported(target.offset, "surface visibility shared predecessor"));
        let [edge, skip] = [pred(join.entry)?, pred(join.skip)?];
        let [zero, one] = [0, 1].map(|n| self.s.m.i32(n));
        let shifted = self.probe_hit_words(join.entry, join.retry_edge, [one], [zero])[0];
        let shifted = self.s.m.bin(block, Bin::And, shifted, hit);
        for phi in &target.phis {
            if phi.args[edge] == phi.args[skip] { continue; }
            let word = match phi.reg {
                // The original near resolve computed these independently
                // before deciding whether to enter the sphere retry.
                Reg::V(21 | 22) => continue,
                Reg::V(23) => index,
                Reg::V(24) => row,
                Reg::V(31) => instance,
                Reg::V(32) => v,
                Reg::V(33) => shifted,
                Reg::V(34) => primitive,
                Reg::V(36) => front,
                Reg::V(37) => distance,
                Reg::V(40) => nx,
                Reg::V(41) => hit,
                Reg::V(42) => u,
                Reg::V(43) => other,
                Reg::V(44) => excluded,
                Reg::V(45) => nz,
                Reg::V(46) => ny,
                _ => {
                    if let Ok(value) = self.get(phi.args[skip]) {
                        self.vals.insert(phi.args[edge], value);
                    }
                    continue;
                }
            };
            self.vals.insert(phi.args[edge], Val::I32(word));
        }
        self.s.m.terminate(block, Term::Br(self.block[join.target].expect("shared visibility resolve")));
        self.tail[join.entry] = Some(block);
        Ok(())
    }
}

fn pack_group(s: &mut Shader, block: usize, row: V, primitive: V, sign_only: V) -> V {
    let [sign, shift, mask, valid] = [0x8000_0000, 15, 0x7fff_8000, 0x4000].map(|n| s.m.i32(n));
    let ordinal = s.m.bin(block, Bin::Shl, primitive, shift);
    let ordinal = s.m.bin(block, Bin::And, ordinal, mask);
    let word = s.m.bin(block, Bin::Or, row, ordinal);
    let word = s.m.bin(block, Bin::Or, word, valid);
    s.m.select(block, sign_only, sign, word)
}

pub(super) fn terminal(s: &mut Shader, entry: usize, ray: ray_query::Ray, key: [V; 2], initial: [V; 3])
    -> (usize, [V; 3])
{
    let [bound, alternate_seed, class_seed] = initial;
    let reduction = SceneReduction::begin(s, entry, ray, key, [bound, bound, class_seed]);
    let (b, hit, [primary, alternate, class]) = reduction.candidate(s);
    let [eligible, face] = hit.first_orientation(s, b);
    let front_face = s.m.i32(254);
    let front = s.m.cmp(b, pred::EQ, face, front_face);
    let no = s.m.bool(false);
    let back = s.m.cmp(b, pred::EQ, front, no);
    let [nearer_back, nearer_front] = [(back, primary), (front, alternate)].map(|(face, limit)| {
        let limit = s.m.cast(b, Cast::Bitcast, limit, s.t.f32);
        let nearer = s.m.cmp(b, pred::OLT, hit.distance, limit);
        let nearer = s.m.bin(b, Bin::And, nearer, eligible);
        s.m.bin(b, Bin::And, nearer, face)
    });
    let distance = s.m.cast(b, Cast::Bitcast, hit.distance, s.t.i32);
    // The visibility resolve reads the instance marker's presence and kind.
    let instance_marker = s.m.i32(6);
    let next = [s.m.select(b, nearer_back, distance, primary),
        s.m.select(b, nearer_front, distance, alternate),
        s.m.select(b, nearer_back, instance_marker, class)];
    let (done, [primary, alternate, class]) = reduction.finish(s, b, no, next);
    let [front_distance, back_distance, alternate_bound] = [alternate, primary, alternate_seed]
        .map(|word| s.m.cast(done, Cast::Bitcast, word, s.t.f32));
    let closest_front = s.m.cmp(done, pred::OLT, front_distance, back_distance);
    let improves_alternate = s.m.cmp(done, pred::OLT, front_distance, alternate_bound);
    let use_front = s.m.bin(done, Bin::And, closest_front, improves_alternate);
    (done, [primary, s.m.select(done, use_front, alternate, alternate_seed),
        s.m.select(done, closest_front, class_seed, class)])
}
