//! The collision query retains the authored material record, triangle
//! ordinal and barycentrics for the original collision response.

use super::*;

pub(crate) struct Particle {
    pub walk: Walk,
    pub mask: Value,
    pub weights: [Value; 2],
    pub instance: Value,
    pub material_flags: Site,
    pub sample: crate::traversal::surface::Sample,
    pub resolve: [Site; 8],
}

pub(crate) fn matched(p: &Program, st: &Structured, res: &Resources) -> Option<Particle> {
    let regions = regions(p, st, res);
    let [region] = regions.as_slice() else { return None };
    let [(preheader, header)] = *region.entries.as_slice() else { return None };
    let [(latch, exit)] = *region.exits.as_slice() else { return None };
    let [clip] = region.intervals.as_slice() else { return None };
    if !p.wave64 || !st.wide.is_empty() || res.bvh.len() != 1 || region.nodes != [clip.node]
        || region.samples.len() != 1 || p.blocks[header].offset != 0x23c8 || p.blocks[exit].offset != 0x3210
        || clip.minimum != Word::Constant(0) || clip.lower_check.accepts || clip.upper_check.accepts
    {
        return None;
    }
    let site_at = |offset, name| p.blocks.iter().enumerate().find_map(|(b, block)| {
        block.insts.iter().position(|inst| inst.machine.offset == offset && inst.name() == name).map(|i| (b, i))
    });
    let inst = |(b, i): Site| &p.blocks[b].insts[i];
    let node = NodeTest::decode(inst(clip.node)).ok()?;
    let world = |value| {
        let reset = region.blocks.iter().flat_map(|&b| &p.blocks[b].insts)
            .find(|inst| inst.name() == "v_cndmask_b32" && inst.writes.iter().any(|&(_, v)| v == value))?;
        let [_, source, _] = unmodified(reset)?.src.as_slice() else { return None };
        let source = read_word(reset, *source)?;
        region.live_in.contains(&source).then_some(source)
    };
    let span = |[x, y, z]: [Value; 3]| Some([world(x)?, world(y)?, world(z)?]);
    let output = |reg| p.blocks[latch].phis.iter()
        .find(|phi| phi.reg == Reg::V(reg) && region.live_out.contains(&phi.value)).map(|phi| phi.value);
    let weight = [output(39)?, output(40)?];
    let distance = output(42)?;
    let hit = output(43)?;
    let instance = output(44)?;
    let dead = region.live_out.iter().copied().filter(|v| {
        ![hit, distance, instance, weight[0], weight[1]].contains(v)
            && !st.masks.contains_key(v) && !st.highs.contains_key(v) && !st.scc_some.contains_key(v)
    }).collect();
    let material_flags = site_at(0x2a94, "buffer_load_dword")?;
    let entry = site_at(0x2ac4, "buffer_load_dword")?;
    let last = site_at(0x2ae4, "buffer_load_dword")?;
    let primitive = site_at(0x2b58, "s_mov_b64")?;
    let barycentrics = site_at(0x2b5c, "v_sub_f32")?;
    let v_weight = site_at(0x2b70, "v_sub_f32")?;
    let alpha = site_at(0x3070, "image_sample_l")?;
    let end = site_at(0x30a0, "s_mov_b64")?.0;
    let ordinal = p.blocks[primitive.0].phis.iter().find(|phi| phi.reg == Reg::V(81))?.value;
    let sample = crate::traversal::surface::Sample {
        blocks: std::iter::once(entry.0).chain(primitive.0..=end).collect(),
        entry, entry_end: last.1 + 1, primitive_join: primitive.0, end,
        entry_lanes: st.bools.fixed_lane_bits(st.reach[entry.0]),
        candidate: [inst(entry).read(Reg::V(70))?, ordinal, inst(barycentrics).read(Reg::V(67))?,
            inst(v_weight).read(Reg::V(68))?, clip.distance],
        alpha: inst(alpha).write(Reg::V(74))?, full_material_row: false,
        cutoff: crate::traversal::surface::SampleCutoff::Material(inst(last).write(Reg::V(69))?),
    };
    let entry_edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let extent = p.blocks[header].phis.iter().find(|phi| phi.value == clip.maximum)?.args[entry_edge];
    let walk = Walk { header, latch, exit, blocks: region.blocks.clone(),
        setup: vec![site_at(0x233c, "global_load_dword")?, site_at(0x2364, "ds_write_b32")?,
            site_at(0x23b4, "v_mov_b32")?], root_test: None,
        origin: span(node.origin)?, direction: span(node.direction)?, minimum: clip.minimum,
        extent, hit, distance: Some(distance), dead };
    // The setup and replaced walk own all guest LDS operations. The copied
    // material slice must stay LDS-free as well, so wave lowering only needs
    // scratch for the cross-lane operations that survive the replacement.
    if p.blocks.iter().enumerate().any(|(b, block)| {
        block.insts.iter().enumerate().any(|(i, inst)| {
            matches!(inst.fields, Fields::Ds { .. }) && !walk.setup.contains(&(b, i))
                && (!walk.blocks.contains(&b) || sample.blocks.contains(&b))
        })
    }) {
        return None;
    }
    let [Some(control), Some(base), Some(geometry), Some(base_2), Some(geometry_2),
        Some(instance_index), Some(base_3), Some(primitive)] =
        [0x32a0, 0x32cc, 0x32fc, 0x3348, 0x3378, 0x33c4, 0x33f4, 0x3434]
            .map(|offset| site_at(offset, "global_load_dword")) else { return None };
    Some(Particle { walk, mask: inst(site_at(0x230c, "s_cselect_b32")?).write(Reg::S(41))?,
        weights: weight, instance, material_flags, sample,
        resolve: [control, base, geometry, base_2, geometry_2, instance_index, base_3, primitive] })
}
