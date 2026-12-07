//! Surface walk world rays, sampled material and resolve boundaries. The
//! caller selects a checked program fingerprint before using these observations.
//! Other surface programs can carry different data across the same loop.

use super::*;

pub(crate) mod visibility;

fn site<'a>(p: &'a Program, name: &str, offset: usize) -> Option<(Site, &'a Inst)> {
    p.blocks.iter().enumerate().find_map(|(b, block)| {
        block.insts.iter().enumerate().find(|(_, inst)| inst.machine.offset == offset && inst.name() == name)
            .map(|(i, inst)| ((b, i), inst))
    })
}

/// The first sampled walk's material-only region. The caller inserts the
/// candidate into the live SSA words at the boundary, leaving descriptor
/// indexing, UV format handling, LOD and the alpha sample to normal lowering.
pub(crate) struct Material {
    pub header: usize,
    pub setup: [Site; 3],
    #[cfg(feature = "diagnostics")]
    pub prefix: HashSet<usize>,
    pub resolve: FirstResolve,
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub initial: [Value; 5],
    pub sample_limit: Value,
    pub sample_enable: Value,
    pub classification: (Site, Value, Value),
    pub sample: Sample,
}

pub(crate) struct Sample {
    pub blocks: Vec<usize>,
    pub entry: Site,
    pub entry_end: usize,
    pub primitive_join: usize,
    pub end: usize,
    pub entry_lanes: Vec<(Value, bool)>,
    pub candidate: [Value; 5],
    pub alpha: Value,
    pub full_material_row: bool,
    pub cutoff: SampleCutoff,
}

pub(crate) enum SampleCutoff {
    Fixed { exhausts: Value },
    Material(Value),
}

/// A surface resolve merges the selected surface with earlier paths that
/// skipped the walk. Keep the two incoming edges of the original walk.
pub(crate) struct FirstResolve {
    pub miss: usize,
    pub hit: usize,
    pub join: usize,
    pub removed: Vec<usize>,
}

pub(crate) struct PackedWalk {
    pub header: usize,
    pub latch: usize,
    pub exit: usize,
    pub blocks: Vec<usize>,
    pub setup: [Site; 3],
    #[cfg(feature = "diagnostics")]
    pub prefix: HashSet<usize>,
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub initial: [Value; 13],
    pub output: [Option<Value>; 13],
    #[cfg(feature = "diagnostics")]
    pub probe_exit: [Value; 3],
    pub sample_limit: Value,
    pub sample_enable: Value,
    pub classification: (Site, Value, Value),
    pub sample: Sample,
}

pub(crate) fn first_material(p: &Program, st: &Structured, res: &Resources) -> Option<Material> {
    let walks = regions(p, st, res);
    let walk = walks.first()?;
    let [(preheader, header)] = walk.entries.as_slice() else { return None };
    let [(_, miss)] = walk.exits.as_slice() else { return None };
    let [clip, ..] = walk.intervals.as_slice() else { return None };
    if *header != walk.header || p.blocks[*preheader].exit != ir::Exit::Jump(*header)
        || clip.minimum != Word::Constant(0) || clip.lower_check.accepts || clip.upper_check.accepts
    {
        return None;
    }
    let (b, i) = clip.node;
    let node = NodeTest::decode(&p.blocks[b].insts[i]).ok()?;
    let (origin, direction) = world_ray(p, walk, &node)?;
    let pred = p.blocks[*header].preds.iter().position(|q| q == preheader)?;
    let incoming = |reg| p.blocks[*header].phis.iter().find(|phi| phi.reg == Reg::V(reg));
    let seed = |reg| Some(incoming(reg)?.args[pred]);
    if incoming(22)?.value != node.extent || clip.maximum != node.extent {
        return None;
    }
    let (root_load, _) = site(p, "global_load_dword", 0x834)?;
    let (stack_seed, _) = site(p, "ds_write_b32", 0x8e4)?;
    let (root_move, _) = site(p, "v_mov_b32", 0x8f0)?;
    let setup = [root_load, stack_seed, root_move];
    if setup.iter().any(|site| site.0 != *preheader) {
        return None;
    }
    let (_, limit) = site(p, "v_cmpx_lt_u32", 0x1398)?;
    let (_, enable) = site(p, "v_cmp_eq_u32", 0x1374)?;
    if limit.read(Reg::V(26))? != incoming(26)?.value {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    let prefix = prefix_blocks(p, walk, *preheader)?;
    let (hit, _) = site(p, "s_mov_b32", 0x2240)?;
    let hit = hit.0;
    let join = p.blocks.iter().position(|block| block.offset == 0x2254)?;
    let ir::Exit::Branch { taken, not_taken } = p.blocks[*miss].exit else { return None };
    if taken != join || not_taken != miss + 1 || p.blocks[hit].exit != ir::Exit::Jump(join)
        || !p.blocks[join].preds.contains(miss) || !p.blocks[join].preds.contains(&hit)
        || (*miss..hit).any(|b| p.blocks[b].exit.successors().iter().any(|target| !(*miss..=join).contains(target)))
    {
        return None;
    }
    let removed = walk.blocks.iter().copied().filter(|b| b != header).chain(miss + 1..hit).collect();
    let resolve = FirstResolve { miss: *miss, hit, join, removed };
    let (entry, material) = site(p, "buffer_load_dword", 0x144c)?;
    let (class_site, class) = site(p, "buffer_load_dword", 0x126c)?;
    let (last_material, _) = site(p, "buffer_load_dwordx4", 0x146c)?;
    let (raw_primitive, _) = site(p, "global_load_dword", 0x14d8)?;
    let (primitive_join, _) = site(p, "s_mov_b32", 0x14e0)?;
    let (_, primitive) = site(p, "v_lshl_add_u32", 0x1550)?;
    let (sample_site, sample) = site(p, "image_sample_l", 0x1a30)?;
    let (output, _) = site(p, "s_mov_b32", 0x1a48)?;
    let (_, material_class) = site(p, "v_cmp_eq_u32", 0x19d0)?;
    let (_, u) = site(p, "v_mul_f32", 0x18b4)?;
    let (_, v) = site(p, "v_mac_f32", 0x18d8)?;
    let (_, distance) = site(p, "v_mac_f32", 0x18fc)?;
    if st.guards[class_site.0][class_site.1].is_some() || !walk.blocks.contains(&class_site.0) {
        return None;
    }
    let sample = Sample {
        blocks: material_blocks(p, st, walk, [entry, last_material, raw_primitive, primitive_join, sample_site, output])?,
        entry, entry_end: last_material.1 + 1, primitive_join: primitive_join.0, end: output.0,
        entry_lanes: st.bools.fixed_lane_bits(st.reach[entry.0]),
        candidate: [material.read(Reg::V(68))?, primitive.read(Reg::V(76))?, u.read(Reg::V(60))?,
            v.read(Reg::V(61))?, distance.read(Reg::V(52))?],
        alpha: sample.write(Reg::V(67))?,
        full_material_row: false,
        cutoff: SampleCutoff::Fixed { exhausts: material_class.write(Reg::S(ir::VCC))? },
    };
    Some(Material {
        #[cfg(feature = "diagnostics")]
        prefix,
        header: *header, setup, resolve, origin, direction,
        initial: [seed(22)?, seed(26)?, seed(34)?, seed(36)?, seed(40)?],
        sample_limit: limit.read(Reg::V(19))?, sample_enable: enable.read(Reg::V(28))?,
        classification: (class_site, class.read(Reg::V(64))?, class.write(Reg::V(65))?), sample,
    })
}

/// The second walk uses a separate material loop and four auxiliary
/// reductions. Its original footprint is available in the preheader.
pub(crate) fn second_material(p: &Program, st: &Structured, res: &Resources) -> Option<PackedWalk> {
    let walks = regions(p, st, res);
    let walk = walks.get(1)?;
    let [(preheader, header)] = walk.entries.as_slice() else { return None };
    let [(latch, exit)] = walk.exits.as_slice() else { return None };
    let [clip, ..] = walk.intervals.as_slice() else { return None };
    if *header != walk.header || p.blocks[*preheader].exit != ir::Exit::Jump(*header)
        || clip.minimum != Word::Constant(0) || clip.lower_check.accepts || clip.upper_check.accepts
    {
        return None;
    }
    let (b, i) = clip.node;
    let node = NodeTest::decode(&p.blocks[b].insts[i]).ok()?;
    let (origin, direction) = world_ray(p, walk, &node)?;
    let pred = p.blocks[*header].preds.iter().position(|q| q == preheader)?;
    let incoming = |reg| p.blocks[*header].phis.iter().find(|phi| phi.reg == Reg::V(reg));
    let seed = |reg| Some(incoming(reg)?.args[pred]);
    if incoming(39)?.value != node.extent || clip.maximum != node.extent {
        return None;
    }
    let (root_load, _) = site(p, "global_load_dword", 0x2458)?;
    let (stack_seed, _) = site(p, "ds_write_b32", 0x2510)?;
    let (root_move, _) = site(p, "v_mov_b32", 0x251c)?;
    let setup = [root_load, stack_seed, root_move];
    if setup.iter().any(|site| site.0 != *preheader) {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    let mut prefix = prefix_blocks(p, walk, *preheader)?;
    #[cfg(feature = "diagnostics")]
    prefix.extend([*latch, *exit]);
    let (_, limit) = site(p, "v_cmpx_lt_u32", 0x2e58)?;
    let sample_enable = shared_sample_enable(p, 0x2e3c)?;
    let (class_site, class) = site(p, "buffer_load_dword", 0x2c04)?;
    let (class_check, cfg) = site(p, "v_cmpx_eq_u32", 0x36fc)?;
    let latch_word = |reg| p.blocks[*latch].phis.iter().find(|phi| phi.reg == Reg::V(reg)).map(|phi| phi.value);
    if !walk.blocks.contains(&class_site.0) || st.guards[class_site.0][class_site.1].is_some()
        || limit.read(Reg::V(34))? != incoming(34)?.value || class_check.0 != *exit
        || cfg.read(Reg::V(33))? != latch_word(33)?
    {
        return None;
    }
    let (entry, material) = site(p, "buffer_load_dword", 0x2f0c)?;
    let (last_material, _) = site(p, "buffer_load_dwordx4", 0x2f2c)?;
    let (raw_primitive, _) = site(p, "global_load_dword", 0x2f98)?;
    let (primitive_join, _) = site(p, "s_mov_b32", 0x2fa0)?;
    let (_, primitive) = site(p, "v_lshl_add_u32", 0x3010)?;
    let (_, u) = site(p, "v_sub_f32", 0x2fa4)?;
    let (_, v) = site(p, "v_sub_f32", 0x2fb8)?;
    let (_, distance) = site(p, "v_mac_f32", 0x33bc)?;
    let (sample_site, sample) = site(p, "image_sample_l", 0x3500)?;
    let (output, _) = site(p, "s_mov_b32", 0x3518)?;
    let (_, material_class) = site(p, "v_cmp_eq_u32", 0x3490)?;
    let sample = Sample {
        blocks: material_blocks(p, st, walk, [entry, last_material, raw_primitive, primitive_join, sample_site, output])?,
        entry, entry_end: last_material.1 + 1, primitive_join: primitive_join.0, end: output.0,
        entry_lanes: st.bools.fixed_lane_bits(st.reach[entry.0]),
        candidate: [material.read(Reg::V(73))?, primitive.read(Reg::V(81))?, u.read(Reg::V(65))?,
            v.read(Reg::V(66))?, distance.read(Reg::V(57))?],
        alpha: sample.write(Reg::V(72))?,
        full_material_row: false,
        cutoff: SampleCutoff::Fixed { exhausts: material_class.write(Reg::S(ir::VCC))? },
    };
    let regs = [39, 34, 40, 45, 36, 22, 30, 31, 27, 28, 29, 32, 33];
    #[cfg(feature = "diagnostics")]
    let probe_word = |name, offset, reg| {
        let (site, inst) = site(p, name, offset)?;
        (site.0 == *exit).then_some(())?;
        inst.write(Reg::V(reg))
    };
    Some(PackedWalk {
        header: *header, latch: *latch, exit: *exit, blocks: walk.blocks.clone(),
        #[cfg(feature = "diagnostics")]
        prefix,
        setup, origin, direction,
        initial: regs.map(seed).into_iter().collect::<Option<Vec<_>>>()?.try_into().ok()?,
        output: regs.map(latch_word).into_iter().collect::<Option<Vec<_>>>()?.try_into().map(|words: [Value; 13]| words.map(Some)).ok()?,
        #[cfg(feature = "diagnostics")]
        probe_exit: [probe_word("v_cndmask_b32", 0x36f8, 21)?,
            probe_word("v_cndmask_b32", 0x36e8, 22)?, probe_word("v_and_b32", 0x36dc, 41)?],
        sample_limit: limit.read(Reg::V(19))?, sample_enable,
        classification: (class_site, class.read(Reg::V(70))?, class.write(Reg::V(69))?), sample,
    })
}

/// Match the fourth ray's packed reduction and its material-row cutoff.
pub(crate) fn fourth_material(p: &Program, st: &Structured, res: &Resources) -> Option<PackedWalk> {
    let walks = regions(p, st, res);
    let walk = walks.get(3)?;
    let [(preheader, header)] = walk.entries.as_slice() else { return None };
    let [(latch, exit)] = walk.exits.as_slice() else { return None };
    let [clip, ..] = walk.intervals.as_slice() else { return None };
    if *header != walk.header || p.blocks[*preheader].exit != ir::Exit::Jump(*header)
        || clip.minimum != Word::Constant(0) || clip.lower_check.accepts || clip.upper_check.accepts
    {
        return None;
    }
    let (b, i) = clip.node;
    let node = NodeTest::decode(&p.blocks[b].insts[i]).ok()?;
    let (origin, direction) = world_ray(p, walk, &node)?;
    let pred = p.blocks[*header].preds.iter().position(|q| q == preheader)?;
    let incoming = |reg| p.blocks[*header].phis.iter().find(|phi| phi.reg == Reg::V(reg));
    let seed = |reg| Some(incoming(reg)?.args[pred]);
    if incoming(38)?.value != node.extent || clip.maximum != node.extent {
        return None;
    }
    let (root_load, _) = site(p, "global_load_dword", 0x4ff4)?;
    let (stack_seed, _) = site(p, "ds_write_b32", 0x50a8)?;
    let (root_move, _) = site(p, "v_mov_b32", 0x50b4)?;
    let setup = [root_load, stack_seed, root_move];
    if setup.iter().any(|site| site.0 != *preheader) {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    let mut prefix = prefix_blocks(p, walk, *preheader)?;
    #[cfg(feature = "diagnostics")]
    prefix.extend([*latch, *exit]);
    let (_, limit) = site(p, "v_cmp_ge_u32", 0x57e8)?;
    let sample_enable = sample_enable(p, [0x5028, 0x5094, 0x57f4], 55)?;
    let (class_site, class) = site(p, "buffer_load_dword", 0x579c)?;
    let (class_check, cfg) = site(p, "v_cmpx_eq_u32", 0x6190)?;
    let latch_word = |reg| p.blocks[*latch].phis.iter().find(|phi| phi.reg == Reg::V(reg)).map(|phi| phi.value);
    if !walk.blocks.contains(&class_site.0) || st.guards[class_site.0][class_site.1].is_some()
        || limit.read(Reg::V(34))? != incoming(34)?.value || class_check.0 != *exit
        || cfg.read(Reg::V(33))? != latch_word(33)?
    {
        return None;
    }
    let (entry, material) = site(p, "buffer_load_dword", 0x5808)?;
    let (last_material, threshold) = site(p, "buffer_load_dword", 0x5828)?;
    let (raw_primitive, _) = site(p, "global_load_dword", 0x589c)?;
    let (primitive_join, _) = site(p, "s_mov_b32", 0x58a8)?;
    let (_, primitive) = site(p, "v_lshl_add_u32", 0x5918)?;
    let (_, u) = site(p, "v_sub_f32", 0x58ac)?;
    let (_, v) = site(p, "v_sub_f32", 0x58c0)?;
    let (_, distance) = site(p, "v_mac_f32", 0x5cc4)?;
    let (sample_site, sample) = site(p, "image_sample_l", 0x5df8)?;
    let (output, _) = site(p, "s_mov_b32", 0x5e10)?;
    if material.read(Reg::V(70))? != class.read(Reg::V(70))? { return None; }
    let sample = Sample {
        blocks: material_blocks(p, st, walk, [entry, last_material, raw_primitive, primitive_join, sample_site, output])?,
        entry, entry_end: last_material.1 + 1, primitive_join: primitive_join.0, end: output.0,
        entry_lanes: st.bools.fixed_lane_bits(st.reach[entry.0]),
        candidate: [material.read(Reg::V(70))?, primitive.read(Reg::V(81))?, u.read(Reg::V(64))?,
            v.read(Reg::V(65))?, distance.read(Reg::V(56))?],
        alpha: sample.write(Reg::V(74))?,
        full_material_row: false,
        cutoff: SampleCutoff::Material(threshold.write(Reg::V(68))?),
    };
    let regs = [38, 34, 39, 43, 35, 22, 31, 30, 27, 28, 29, 32, 33];
    let (_, excluded) = site(p, "v_bfi_b32", 0x5008)?;
    #[cfg(feature = "diagnostics")]
    let probe_word = |name, offset, reg| {
        let (site, inst) = site(p, name, offset)?;
        (site.0 == *exit).then_some(())?;
        inst.write(Reg::V(reg))
    };
    if regs.into_iter().any(|reg| reg != 27 && latch_word(reg).is_none()) { return None; }
    Some(PackedWalk {
        header: *header, latch: *latch, exit: *exit, blocks: walk.blocks.clone(),
        #[cfg(feature = "diagnostics")]
        prefix,
        setup, origin, direction,
        initial: regs.map(|reg| if reg == 27 { excluded.write(Reg::V(reg)) } else { seed(reg) })
            .into_iter().collect::<Option<Vec<_>>>()?.try_into().ok()?,
        output: regs.map(latch_word),
        #[cfg(feature = "diagnostics")]
        probe_exit: [probe_word("v_cndmask_b32", 0x618c, 21)?,
            probe_word("v_cndmask_b32", 0x617c, 22)?, probe_word("v_and_b32", 0x6170, 41)?],
        sample_limit: limit.read(Reg::V(19))?, sample_enable,
        classification: (class_site, class.read(Reg::V(70))?, class.write(Reg::V(68))?), sample,
    })
}

pub(crate) struct Third {
    pub common: ThresholdWalk,
    pub resolve: FirstResolve,
}

pub(crate) struct ThresholdWalk {
    pub header: usize,
    pub setup: [Site; 3],
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub initial: [Value; 8],
    pub sample_limit: Value,
    pub sample_enable: Value,
    pub classification: (Site, Value, Value),
    pub sample: Sample,
}

pub(crate) fn third_material(p: &Program, st: &Structured, res: &Resources) -> Option<Third> {
    let walks = regions(p, st, res);
    let walk = walks.get(2)?;
    let [(preheader, header)] = walk.entries.as_slice() else { return None };
    let [(_, miss)] = walk.exits.as_slice() else { return None };
    let [clip, ..] = walk.intervals.as_slice() else { return None };
    if *header != walk.header || p.blocks[*preheader].exit != ir::Exit::Jump(*header)
        || clip.minimum != Word::Constant(0) || clip.lower_check.accepts || clip.upper_check.accepts
    {
        return None;
    }
    let (b, i) = clip.node;
    let node = NodeTest::decode(&p.blocks[b].insts[i]).ok()?;
    let (origin, direction) = world_ray(p, walk, &node)?;
    let pred = p.blocks[*header].preds.iter().position(|q| q == preheader)?;
    let incoming = |reg| p.blocks[*header].phis.iter().find(|phi| phi.reg == Reg::V(reg));
    let seed = |reg| Some(incoming(reg)?.args[pred]);
    if incoming(22)?.value != node.extent || clip.maximum != node.extent {
        return None;
    }
    let (root_load, _) = site(p, "global_load_dword", 0xab8)?;
    let (stack_seed, _) = site(p, "ds_write_b32", 0xb6c)?;
    let (root_move, _) = site(p, "v_mov_b32", 0xb78)?;
    let setup = [root_load, stack_seed, root_move];
    if setup.iter().any(|at| at.0 != *preheader) {
        return None;
    }
    let (_, limit) = site(p, "v_cmp_ge_u32", 0x3f48)?;
    let (_, enable) = site(p, "v_cmp_eq_u32", 0xadc)?;
    let (_, inverse) = site(p, "s_xor_b32", 0xb44)?;
    let (_, gate) = site(p, "s_or_b32", 0x3f54)?;
    if limit.read(Reg::V(34))? != incoming(34)?.value
        || enable.write(Reg::S(ir::VCC))? != inverse.read(Reg::S(ir::VCC))?
        || inverse.write(Reg::S(15))? != gate.read(Reg::S(15))?
    {
        return None;
    }
    let (hit, _) = site(p, "s_mov_b32", 0x4ddc)?;
    let hit = hit.0;
    let join = p.blocks.iter().position(|block| block.offset == 0x4df0)?;
    let ir::Exit::Branch { taken, not_taken } = p.blocks[*miss].exit else { return None };
    if taken != join || not_taken != miss + 1 || p.blocks[hit].exit != ir::Exit::Jump(join)
        || !p.blocks[join].preds.contains(miss) || !p.blocks[join].preds.contains(&hit)
        || (*miss..hit).any(|b| p.blocks[b].exit.successors().iter().any(|target| !(*miss..=join).contains(target)))
    {
        return None;
    }
    let removed = walk.blocks.iter().copied().filter(|b| b != header).chain(miss + 1..hit).collect();
    let resolve = FirstResolve { miss: *miss, hit, join, removed };
    let (class_site, class) = site(p, "buffer_load_dword", 0x3efc)?;
    let (entry, material) = site(p, "buffer_load_dword", 0x3f68)?;
    let (last_material, threshold) = site(p, "buffer_load_dword", 0x3f88)?;
    let (raw_primitive, _) = site(p, "global_load_dword", 0x3ff8)?;
    let (primitive_join, _) = site(p, "s_mov_b32", 0x4000)?;
    let (_, u) = site(p, "v_sub_f32", 0x4004)?;
    let (_, v) = site(p, "v_sub_f32", 0x4018)?;
    let (_, primitive) = site(p, "v_lshl_add_u32", 0x4070)?;
    let (_, distance) = site(p, "v_mac_f32", 0x441c)?;
    let (sample_site, sample) = site(p, "image_sample_l", 0x4538)?;
    let (output, _) = site(p, "s_mov_b32", 0x4550)?;
    if st.guards[class_site.0][class_site.1].is_some() || !walk.blocks.contains(&class_site.0)
        || material.read(Reg::V(63))? != class.read(Reg::V(63))?
    {
        return None;
    }
    let sample = Sample {
        blocks: material_blocks(p, st, walk, [entry, last_material, raw_primitive, primitive_join, sample_site, output])?,
        entry, entry_end: last_material.1 + 1, primitive_join: primitive_join.0, end: output.0,
        entry_lanes: st.bools.fixed_lane_bits(st.reach[entry.0]),
        candidate: [material.read(Reg::V(63))?, primitive.read(Reg::V(75))?, u.read(Reg::V(59))?,
            v.read(Reg::V(60))?, distance.read(Reg::V(51))?],
        alpha: sample.write(Reg::V(67))?, full_material_row: true,
        cutoff: SampleCutoff::Material(threshold.write(Reg::V(62))?),
    };
    let common = ThresholdWalk {
        header: *header, setup, origin, direction,
        initial: [seed(22)?, seed(34)?, seed(27)?, seed(36)?, seed(38)?, seed(28)?, seed(29)?, seed(30)?],
        sample_limit: limit.read(Reg::V(19))?, sample_enable: enable.read(Reg::V(28))?,
        classification: (class_site, class.read(Reg::V(63))?, class.write(Reg::V(62))?), sample,
    };
    Some(Third { common, resolve })
}

pub(crate) struct Sixth {
    pub common: ThresholdWalk,
    pub latch: usize,
    pub exit: usize,
    pub blocks: Vec<usize>,
    pub output: [Value; 8],
    pub hit: Value,
}

pub(crate) fn sixth_material(p: &Program, st: &Structured, res: &Resources) -> Option<Sixth> {
    let walks = regions(p, st, res);
    let walk = walks.get(5)?;
    let [(preheader, header)] = walk.entries.as_slice() else { return None };
    let [(latch, exit)] = walk.exits.as_slice() else { return None };
    let [clip, ..] = walk.intervals.as_slice() else { return None };
    if *header != walk.header || p.blocks[*preheader].exit != ir::Exit::Jump(*header)
        || clip.minimum != Word::Constant(0) || clip.lower_check.accepts || clip.upper_check.accepts
    {
        return None;
    }
    let (b, i) = clip.node;
    let node = NodeTest::decode(&p.blocks[b].insts[i]).ok()?;
    let (origin, direction) = world_ray(p, walk, &node)?;
    let pred = p.blocks[*header].preds.iter().position(|q| q == preheader)?;
    let incoming = |reg| p.blocks[*header].phis.iter().find(|phi| phi.reg == Reg::V(reg));
    let seed = |reg| Some(incoming(reg)?.args[pred]);
    if incoming(40)?.value != node.extent || clip.maximum != node.extent {
        return None;
    }
    let (root_load, _) = site(p, "global_load_dword", 0x6238)?;
    let (stack_seed, _) = site(p, "ds_write_b32", 0x6288)?;
    let (root_move, _) = site(p, "v_mov_b32", 0x6294)?;
    let setup = [root_load, stack_seed, root_move];
    if setup.iter().any(|at| at.0 != *preheader) {
        return None;
    }
    let (_, limit) = site(p, "v_cmp_ge_u32", 0x80f8)?;
    let (_, enable) = site(p, "v_cmp_eq_u32", 0x5028)?;
    let (_, inverse) = site(p, "s_xor_b32", 0x5094)?;
    let (_, gate) = site(p, "s_or_b32", 0x8104)?;
    if limit.read(Reg::V(34))? != incoming(34)?.value
        || enable.write(Reg::S(ir::VCC))? != inverse.read(Reg::S(ir::VCC))?
        || inverse.write(Reg::S(55))? != gate.read(Reg::S(55))?
    {
        return None;
    }
    let (class_site, class) = site(p, "buffer_load_dword", 0x80ac)?;
    let (entry, material) = site(p, "buffer_load_dword", 0x8118)?;
    let (last_material, threshold) = site(p, "buffer_load_dword", 0x8138)?;
    let (raw_primitive, _) = site(p, "global_load_dword", 0x81a8)?;
    let (primitive_join, _) = site(p, "s_mov_b32", 0x81b0)?;
    let (_, u) = site(p, "v_sub_f32", 0x81b4)?;
    let (_, v) = site(p, "v_sub_f32", 0x81c8)?;
    let (_, primitive) = site(p, "v_lshl_add_u32", 0x8220)?;
    let (_, distance) = site(p, "v_mac_f32", 0x85cc)?;
    let (sample_site, sample) = site(p, "image_sample_l", 0x8700)?;
    let (output, _) = site(p, "s_mov_b32", 0x8718)?;
    if st.guards[class_site.0][class_site.1].is_some() || !walk.blocks.contains(&class_site.0)
        || material.read(Reg::V(66))? != class.read(Reg::V(66))?
    {
        return None;
    }
    let sample = Sample {
        blocks: material_blocks(p, st, walk, [entry, last_material, raw_primitive, primitive_join, sample_site, output])?,
        entry, entry_end: last_material.1 + 1, primitive_join: primitive_join.0, end: output.0,
        entry_lanes: st.bools.fixed_lane_bits(st.reach[entry.0]),
        candidate: [material.read(Reg::V(66))?, primitive.read(Reg::V(78))?, u.read(Reg::V(62))?,
            v.read(Reg::V(63))?, distance.read(Reg::V(54))?],
        alpha: sample.write(Reg::V(70))?, full_material_row: false,
        cutoff: SampleCutoff::Material(threshold.write(Reg::V(65))?),
    };
    let regs = [40, 34, 31, 35, 30, 28, 29, 32];
    let write = |reg| p.blocks[*latch].phis.iter().find(|phi| phi.reg == Reg::V(reg)).map(|phi| phi.value);
    let common = ThresholdWalk {
        header: *header, setup, origin, direction,
        initial: regs.map(seed).into_iter().collect::<Option<Vec<_>>>()?.try_into().ok()?,
        sample_limit: limit.read(Reg::V(19))?, sample_enable: enable.read(Reg::V(28))?,
        classification: (class_site, class.read(Reg::V(66))?, class.write(Reg::V(65))?), sample,
    };
    Some(Sixth {
        common, latch: *latch, exit: *exit, blocks: walk.blocks.clone(),
        output: regs.map(write).into_iter().collect::<Option<Vec<_>>>()?.try_into().ok()?,
        hit: write(33)?,
    })
}

/// Both passes retain the prefix comparison after its vector register is
/// reused for selected weights.
fn shared_sample_enable(p: &Program, offset: usize) -> Option<Value> {
    sample_enable(p, [0x248c, 0x24fc, offset], 55)
}

fn sample_enable(p: &Program, [compare, invert, gate]: [usize; 3], register: u8) -> Option<Value> {
    let (_, compare) = site(p, "v_cmp_eq_u32", compare)?;
    let (_, invert) = site(p, "s_xor_b32", invert)?;
    let (_, gate) = site(p, "s_or_b32", gate)?;
    if compare.write(Reg::S(ir::VCC))? != invert.read(Reg::S(ir::VCC))?
        || invert.write(Reg::S(register))? != gate.read(Reg::S(register))?
    {
        return None;
    }
    compare.read(Reg::V(28))
}

/// Match the fifth walk's material body independently of its shared resolve.
pub(crate) fn fifth_sample(p: &Program, st: &Structured, res: &Resources) -> Option<(Sample, [Value; 4])> {
    let walks = regions(p, st, res);
    let walk = walks.get(4)?;
    let (entry, material) = site(p, "buffer_load_dword", 0x6b5c)?;
    let (last_material, _) = site(p, "buffer_load_dwordx4", 0x6b7c)?;
    let (raw_primitive, _) = site(p, "global_load_dword", 0x6be8)?;
    let (primitive_join, _) = site(p, "s_mov_b32", 0x6bf0)?;
    let (_, primitive) = site(p, "v_lshl_add_u32", 0x6c60)?;
    let (_, u) = site(p, "v_sub_f32", 0x6bf4)?;
    let (_, v) = site(p, "v_sub_f32", 0x6c08)?;
    let (_, distance) = site(p, "v_mac_f32", 0x700c)?;
    let (sample_site, sample) = site(p, "image_sample_l", 0x7150)?;
    let (output, _) = site(p, "s_mov_b32", 0x7168)?;
    let (_, material_class) = site(p, "v_cmp_eq_u32", 0x70e0)?;
    let (_, seed) = site(p, "v_add_f32", 0x6fe0)?;
    let (_, x_squared) = site(p, "v_mac_f32", 0x6fd4)?;
    let (_, y_squared) = site(p, "v_mul_f32", 0x6fbc)?;
    let (_, z_squared) = site(p, "v_mac_f32", 0x6fe4)?;
    let sample = Sample {
        blocks: material_blocks(p, st, walk, [entry, last_material, raw_primitive, primitive_join, sample_site, output])?,
        entry, entry_end: last_material.1 + 1, primitive_join: primitive_join.0, end: output.0,
        entry_lanes: st.bools.fixed_lane_bits(st.reach[entry.0]),
        candidate: [material.read(Reg::V(71))?, primitive.read(Reg::V(79))?, u.read(Reg::V(63))?,
            v.read(Reg::V(64))?, distance.read(Reg::V(55))?],
        alpha: sample.write(Reg::V(70))?,
        full_material_row: false,
        cutoff: SampleCutoff::Fixed { exhausts: material_class.write(Reg::S(ir::VCC))? },
    };
    Some((sample, [seed.read(Reg::V(20))?, x_squared.read(Reg::V(25))?,
        y_squared.read(Reg::V(24))?, z_squared.read(Reg::V(23))?]))
}

/// Bound the fifth world-ray continuation after the second walk. The
/// sampled slice is also used independently by the diagnostic fixture.
pub(crate) struct Fifth {
    pub header: usize,
    pub latch: usize,
    pub exit: usize,
    pub blocks: Vec<usize>,
    pub setup: [Site; 3],
    #[cfg(feature = "diagnostics")]
    pub prefix: HashSet<usize>,
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub initial: [Value; 10],
    pub output: [Value; 10],
    #[cfg(feature = "diagnostics")]
    pub probe_exit: [Value; 3],
    pub sample_limit: Value,
    pub sample_enable: Value,
    pub classification: (Site, Value, Value),
    pub sample: Sample,
}

pub(crate) fn fifth_material(p: &Program, st: &Structured, res: &Resources) -> Option<Fifth> {
    let walks = regions(p, st, res);
    let walk = walks.get(4)?;
    let [(preheader, header)] = walk.entries.as_slice() else { return None };
    let [(latch, exit)] = walk.exits.as_slice() else { return None };
    let [clip, ..] = walk.intervals.as_slice() else { return None };
    if *header != walk.header || p.blocks[*preheader].exit != ir::Exit::Jump(*header)
        || clip.minimum != Word::Constant(0) || clip.lower_check.accepts || clip.upper_check.accepts
    {
        return None;
    }
    let (b, i) = clip.node;
    let node = NodeTest::decode(&p.blocks[b].insts[i]).ok()?;
    let (origin, direction) = world_ray(p, walk, &node)?;
    let pred = p.blocks[*header].preds.iter().position(|q| q == preheader)?;
    let incoming = |reg| p.blocks[*header].phis.iter().find(|phi| phi.reg == Reg::V(reg));
    let seed = |reg| Some(incoming(reg)?.args[pred]);
    if incoming(40)?.value != node.extent || clip.maximum != node.extent {
        return None;
    }
    let (root_load, _) = site(p, "global_load_dword", 0x37a8)?;
    let (stack_seed, _) = site(p, "ds_write_b32", 0x37f8)?;
    let (root_move, _) = site(p, "v_mov_b32", 0x3804)?;
    let setup = [root_load, stack_seed, root_move];
    if setup.iter().any(|site| site.0 != *preheader) {
        return None;
    }
    #[cfg(feature = "diagnostics")]
    let mut prefix = prefix_blocks(p, walk, *preheader)?;
    #[cfg(feature = "diagnostics")]
    prefix.extend([*latch, *exit]);
    let (_, limit) = site(p, "v_cmpx_lt_u32", 0x6aa8)?;
    let sample_enable = shared_sample_enable(p, 0x6a8c)?;
    let (class_site, class) = site(p, "buffer_load_dword", 0x697c)?;
    if !walk.blocks.contains(&class_site.0) || st.guards[class_site.0][class_site.1].is_some()
        || limit.read(Reg::V(34))? != incoming(34)?.value
    {
        return None;
    }
    let (sample, _) = fifth_sample(p, st, res)?;
    let regs = [40, 34, 27, 30, 31, 36, 28, 29, 32, 33];
    #[cfg(feature = "diagnostics")]
    let probe_word = |name, offset, reg| {
        let (site, inst) = site(p, name, offset)?;
        (site.0 == *exit).then_some(())?;
        inst.write(Reg::V(reg))
    };
    Some(Fifth {
        header: *header, latch: *latch, exit: *exit, blocks: walk.blocks.clone(),
        #[cfg(feature = "diagnostics")]
        prefix,
        setup, origin, direction,
        initial: regs.map(seed).into_iter().collect::<Option<Vec<_>>>()?.try_into().ok()?,
        output: regs.map(|reg| p.blocks[*latch].phis.iter().find(|phi| phi.reg == Reg::V(reg)).map(|phi| phi.value))
            .into_iter().collect::<Option<Vec<_>>>()?.try_into().ok()?,
        #[cfg(feature = "diagnostics")]
        probe_exit: [probe_word("v_mov_b32", 0x732c, 39)?,
            probe_word("v_and_b32", 0x7338, 41)?, probe_word("v_mov_b32", 0x7334, 48)?],
        sample_limit: limit.read(Reg::V(19))?, sample_enable,
        classification: (class_site, class.read(Reg::V(67))?, class.write(Reg::V(67))?), sample,
    })
}


/// The second and fifth queries feed one resolve. Its miss edge skips
/// geometry and its hit edge retains the original predecessor at the
/// downstream join.
pub(crate) struct SharedResolve {
    pub entry: usize,
    pub hit_entry: usize,
    pub hit_exit: usize,
    pub join: usize,
    pub removed: std::ops::Range<usize>,
    pub counters: [Value; 2],
    pub distance: Value,
    pub weights: [Value; 2],
    pub facing: Value,
    pub sphere_offset: Value,
    pub other_bound: Value,
    pub other_tag: Value,
    pub sphere_route: Value,
    pub shifted_exit: usize,
}

pub(crate) fn shared_resolve(p: &Program, second: &PackedWalk, fifth: &Fifth) -> Option<SharedResolve> {
    paired_resolve(p, [second.exit, fifth.exit], [0x733c, 0x73b0, 0x79b8, 0x3760], [38, 39, 44, 48, 30, 31])
}

pub(crate) fn late_resolve(p: &Program, fourth: &PackedWalk, sixth: &Sixth) -> Option<SharedResolve> {
    paired_resolve(p, [fourth.exit, sixth.exit], [0x898c, 0x8a04, 0x900c, 0x61f4], [36, 38, 39, 44, 31, 30])
}

fn paired_resolve(p: &Program, [near_exit, shifted_exit]: [usize; 2],
    [entry, hit_entry, hit_exit, sphere_test]: [usize; 4],
    [counter, distance, sphere_offset, sphere_route, other_bound, other_tag]: [u16; 6],
) -> Option<SharedResolve> {
    let (entry, _) = site(p, "s_mov_b32", entry)?;
    let (hit_entry, _) = site(p, "v_lshrrev_b32", hit_entry)?;
    let (hit_exit, _) = site(p, "s_mov_b32", hit_exit)?;
    let (join, _) = site(p, "v_mov_b32", 0x9020)?;
    let (sphere_test, _) = site(p, "v_cmpx_lt_f32", sphere_test)?;
    let [entry, hit_entry, hit_exit, join] = [entry.0, hit_entry.0, hit_exit.0, join.0];
    let ir::Exit::Branch { taken, not_taken } = p.blocks[entry].exit else { return None };
    if not_taken != hit_entry || taken != join + 1
        || p.blocks[entry].preds != [near_exit, sphere_test.0, shifted_exit]
        || p.blocks[hit_exit].exit != ir::Exit::Jump(join)
        || (hit_entry..hit_exit).any(|b| p.blocks[b].exit.successors()
            .iter().any(|target| !(hit_entry..=hit_exit).contains(target)))
    {
        return None;
    }
    let input = |reg| p.blocks[entry].phis.iter().find(|phi| phi.reg == Reg::V(reg));
    let iterations = input(counter)?;
    let [a, b, c] = iterations.args.as_slice() else { return None };
    if a != b {
        return None;
    }
    Some(SharedResolve {
        entry, hit_entry, hit_exit, join,
        removed: hit_entry..hit_exit, counters: [*a, *c],
        distance: input(distance)?.value,
        weights: [input(28)?.value, input(29)?.value], facing: input(32)?.value,
        sphere_offset: input(sphere_offset)?.value, other_bound: input(other_bound)?.value,
        other_tag: input(other_tag)?.value, sphere_route: input(sphere_route)?.value, shifted_exit,
    })
}

#[cfg(feature = "diagnostics")]
fn prefix_blocks(p: &Program, walk: &Region, preheader: usize) -> Option<HashSet<usize>> {
    // Include every path to the ray setup. Starting before the walk
    // keeps the header's back edge out of the projected prefix.
    let mut pending = vec![preheader];
    let mut prefix = HashSet::new();
    while let Some(b) = pending.pop() {
        if walk.blocks.contains(&b) {
            return None;
        }
        if prefix.insert(b) {
            pending.extend(p.blocks[b].preds.iter().copied());
        }
    }
    prefix.contains(&0).then_some(prefix)
}

fn material_blocks(p: &Program, st: &Structured, walk: &Region,
    [entry, last_material, raw_primitive, primitive_join, sample, output]: [Site; 6],
) -> Option<Vec<usize>> {
    let end = output.0;
    let [only_sample] = walk.samples.as_slice() else { return None };
    if *only_sample != sample || last_material.0 != entry.0 || p.wave64
        || st.guards[entry.0][entry.1].is_some()
        || p.blocks[raw_primitive.0].exit != ir::Exit::Jump(primitive_join.0)
        || !p.blocks[primitive_join.0].preds.contains(&entry.0)
    {
        return None;
    }
    let blocks: Vec<_> = ir::reverse_postorder(&p.blocks).into_iter()
        .filter(|&b| b == entry.0 || (primitive_join.0..=end).contains(&b)).collect();
    if blocks.first() != Some(&entry.0) || blocks.last() != Some(&end) {
        return None;
    }
    for &b in &blocks {
        let block = &p.blocks[b];
        if !walk.blocks.contains(&b) || st.wide.contains(&b) {
            return None;
        }
        if b != entry.0 && b != end && block.exit.successors().iter().any(|target| !blocks.contains(target)) {
            return None;
        }
        if b != end && block.insts.iter().any(|inst| {
            let name = inst.name();
            name.starts_with("global_") || name.starts_with("ds_") || name.contains("store") || name.contains("atomic")
        }) {
            return None;
        }
    }

    Some(blocks)
}

pub(crate) struct Terminal {
    pub header: usize,
    pub latch: usize,
    pub exit: usize,
    pub blocks: Vec<usize>,
    pub setup: Vec<Site>,
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub initial: [Value; 3],
    pub output: [Value; 3],
    pub exhausted: Value,
    pub scratch: Vec<Value>,
}

pub(crate) fn terminal(p: &Program, st: &Structured, res: &Resources) -> Option<Terminal> {
    let walks = regions(p, st, res);
    if p.wave64 || !st.wide.is_empty() || walks.len() != 7 || res.bvh.len() != 7
        || walks[..6].iter().any(|walk| walk.samples.is_empty())
    {
        return None;
    }
    let walk = walks.into_iter().last()?;
    let [(preheader, header)] = walk.entries.as_slice() else { return None };
    let [(latch, exit)] = walk.exits.as_slice() else { return None };
    let [clip] = walk.intervals.as_slice() else { return None };
    if *header != walk.header || p.blocks[*preheader].exit != ir::Exit::Jump(*header)
        || !walk.samples.is_empty() || clip.minimum != Word::Constant(0)
        || clip.lower_check.accepts || clip.upper_check.accepts
    {
        return None;
    }

    let (b, i) = clip.node;
    let node = NodeTest::decode(&p.blocks[b].insts[i]).ok()?;
    let pred = p.blocks[*header].preds.iter().position(|q| q == preheader)?;
    let phi = |b: usize, reg| p.blocks[b].phis.iter().find(|phi| phi.reg == Reg::V(reg));
    let initial = [12, 13, 20].map(|reg| phi(*header, reg).map(|p| p.args[pred]));
    let output = [12, 13, 20].map(|reg| phi(*latch, reg).map(|p| p.value));
    let [Some(primary), Some(alternate), Some(class)] = initial else { return None };
    let [Some(primary_out), Some(alternate_out), Some(class_out)] = output else { return None };
    if phi(*header, 12)?.value != node.extent || clip.maximum != node.extent {
        return None;
    }

    let (origin, direction) = world_ray(p, &walk, &node)?;

    let (root_load, _) = site(p, "global_load_dword", 0xa2f4)?;
    let (stack_seed, _) = site(p, "ds_write_b32", 0xa31c)?;
    let (root_move, _) = site(p, "v_mov_b32", 0xa328)?;
    if [root_load, stack_seed, root_move].into_iter().any(|site| site.0 != *preheader) {
        return None;
    }
    let (exhausted_site, exhausted) = site(p, "v_cndmask_b32", 0xa51c)?;
    if !walk.blocks.contains(&exhausted_site.0) {
        return None;
    }
    let exhausted = exhausted.write(Reg::V(52))?;

    // The resolve reads the three reductions and the traversal budget flag.
    // The other exit joins carry reused registers across inactive lanes.
    // The later descriptor waterfalls overwrite V28–V30 before using them.
    let scratch: Vec<_> = [28, 29, 30, 31, 37, 38, 39, 43].into_iter()
        .map(|reg| phi(*latch, reg).map(|p| p.value)).collect::<Option<_>>()?;
    let output = [primary_out, alternate_out, class_out];
    let accounted = output.into_iter().chain([exhausted]).chain(scratch.iter().copied()).collect();
    if walk.live_out != accounted {
        return None;
    }
    Some(Terminal {
        header: *header, latch: *latch, exit: *exit, blocks: walk.blocks,
        setup: vec![root_load, stack_seed, root_move], origin, direction,
        initial: [primary, alternate, class], output, exhausted, scratch,
    })
}

fn world_ray(p: &Program, walk: &Region, node: &NodeTest) -> Option<([Value; 3], [Value; 3])> {
    let mut reset = None;
    let mut world = |value| {
        let (block, inst) = walk.blocks.iter().find_map(|&b| {
            p.blocks[b].insts.iter().find(|inst| inst.writes.iter().any(|&(_, v)| v == value))
                .map(|inst| (b, inst))
        })?;
        let [_, world, condition] = sources(inst)?;
        if inst.name() != "v_cndmask_b32" || reset.replace((block, condition)).is_some_and(|old| old != (block, condition)) {
            return None;
        }
        Some(world)
    };
    let [ox, oy, oz] = node.origin;
    let [dx, dy, dz] = node.direction;
    let origin = [world(ox)?, world(oy)?, world(oz)?];
    let direction = [world(dx)?, world(dy)?, world(dz)?];
    Some((origin, direction))
}
