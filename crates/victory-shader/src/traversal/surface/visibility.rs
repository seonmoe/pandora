//! Boundaries of the visibility writers. Their material slices still use
//! the shader's own descriptors and sampling instructions.

use super::*;
use crate::ir::Exit;

pub(crate) struct Sampled {
    pub header: usize,
    pub exit: usize,
    pub join: usize,
    pub removed: Vec<usize>,
    pub setup: Vec<Site>,
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub bound: Value,
    pub alpha_enabled: Value,
    pub classification: (Site, Value, Value),
    pub sample: Sample,
    pub fixed_cutoff: bool,
    pub scene: u8,
    pub skip: usize,
    pub root: Option<(Site, usize)>,
    pub outputs: Outputs,
    pub advance: Option<Value>,
    pub retry_seeds: Option<RetrySeeds>,
}

/// Reductions carried into a shifted ray by the original near exit.
pub(crate) struct RetrySeeds {
    pub other: [Value; 2],
    pub excluded: Option<Value>,
}

#[derive(Clone, Copy)]
pub(crate) enum Outputs {
    Single,
    Nested,
    NestedShifted,
    Prepare,
    Near { fixed: bool, marker: u16, tag: u16, other: [u16; 2], excluded: Option<u16> },
    Retry,
}

pub(crate) struct Shared {
    pub entry: usize,
    pub near: usize,
    pub retry: usize,
    pub retry_edge: usize,
    pub target: usize,
    pub skip: usize,
    pub removed: std::ops::Range<usize>,
}

pub(crate) struct Retried {
    pub samples: [Sampled; 6],
    pub terminal: Terminal,
    pub root: Site,
    pub shared: [Shared; 2],
}

struct MaterialSites {
    loads: [usize; 4],
    weights: [usize; 3],
    alpha: [usize; 3],
    operands: [u16; 4],
    class: (usize, u16),
    fixed: bool,
}

impl MaterialSites {
    fn shifted(self, delta: isize) -> Self {
        let shift = |pc: usize| pc.wrapping_add_signed(delta);
        Self { loads: self.loads.map(shift), weights: self.weights.map(shift),
            alpha: self.alpha.map(shift), class: (shift(self.class.0), self.class.1), ..self }
    }
}
struct SampleSites {
    material: MaterialSites,
    setup: [usize; 3],
    alpha_enable: (usize, u16),
    join: usize,
    scene: u8,
}

fn block_at(p: &Program, offset: usize) -> Option<usize> {
    p.blocks.iter().position(|block| block.offset == offset)
}

fn sampled(p: &Program, st: &Structured, walk: &Region, sites: &SampleSites) -> Option<Sampled> {
    let [(preheader, header)] = *walk.entries.as_slice() else { return None };
    let [(latch, exit)] = *walk.exits.as_slice() else { return None };
    let [clip, ..] = walk.intervals.as_slice() else { return None };
    if p.blocks[preheader].exit != Exit::Jump(header) || clip.minimum != Word::Constant(0)
        || clip.lower_check.accepts || clip.upper_check.accepts
    {
        return None;
    }
    let node = NodeTest::decode(&p.blocks[clip.node.0].insts[clip.node.1]).ok()?;
    let (origin, direction) = world_ray(p, walk, &node)?;
    let edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let bound = p.blocks[header].phis.iter().find(|phi| phi.value == node.extent)?.args[edge];
    let join = block_at(p, sites.join)?;
    let skip = preheader.checked_sub(1)?;
    if !p.blocks[join].preds.contains(&exit) || !p.blocks[join].preds.contains(&skip) {
        return None;
    }
    let [root, stack, move_root] = sites.setup;
    let setup = vec![site(p, "global_load_dword", root)?.0, site(p, "ds_write_b32", stack)?.0,
        site(p, "v_mov_b32", move_root)?.0];
    if setup.iter().any(|&(b, _)| b != preheader) { return None; }
    let (enable, reg) = sites.alpha_enable;
    let alpha_enabled = site(p, "v_cmp_eq_u32", enable)?.1.read(Reg::V(reg))?;
    let (classification, sample) = material(p, st, walk, &sites.material)?;
    let mut removed = walk.blocks.clone();
    // Both resolves have arms laid out after the second traversal. The
    // checked edge to the join already exists on the original miss arm.
    let end = if sites.material.fixed { block_at(p, 0x22e8)? } else { join };
    removed.extend(exit + 1..end);
    removed.push(latch);
    Some(Sampled { header, exit, join, removed, setup, origin, direction, bound, alpha_enabled,
        classification, sample, fixed_cutoff: sites.material.fixed, scene: sites.scene, skip,
        root: None, outputs: Outputs::Single, advance: None, retry_seeds: None })
}

fn material(p: &Program, st: &Structured, walk: &Region, sites: &MaterialSites)
    -> Option<((Site, Value, Value), Sample)>
{
    let [first, last, raw, join] = sites.loads;
    let (entry, material) = site(p, "buffer_load_dword", first)?;
    let (last, _) = site(p, if sites.fixed { "buffer_load_dwordx4" } else { "buffer_load_dword" }, last)?;
    let (raw, load) = site(p, "global_load_dword", raw)?;
    let (join, _) = site(p, "s_mov_b32", join)?;
    let [u, v, t] = sites.weights;
    let (_, u) = site(p, "v_sub_f32", u)?;
    let (_, v) = site(p, "v_sub_f32", v)?;
    let (_, t) = site(p, "v_mac_f32", t)?;
    let [sample, end, cutoff] = sites.alpha;
    let (sample_site, sample) = site(p, "image_sample_l", sample)?;
    let (end, _) = site(p, "s_mov_b32", end)?;
    let raw_edge = p.blocks[join.0].preds.iter().position(|&b| b == raw.0)?;
    let primitive = p.blocks[join.0].phis.iter().find(|phi| phi.args[raw_edge] == load.writes[0].1)?.value;
    let blocks = material_blocks(p, st, walk, [entry, last, raw, join, sample_site, end])?;
    let cutoff = if sites.fixed {
        SampleCutoff::Fixed { exhausts: site(p, "v_cmp_eq_u32", cutoff)?.1.write(Reg::S(ir::VCC))? }
    } else {
        SampleCutoff::Material(site(p, "buffer_load_dword", cutoff)?.1.writes.first()?.1)
    };
    let [row_reg, u_reg, v_reg, t_reg] = sites.operands;
    let (class_site, flags) = site(p, "buffer_load_dword", sites.class.0)?;
    let classification = (class_site, flags.read(Reg::V(sites.class.1))?, flags.writes.first()?.1);
    let sample = Sample { blocks, entry, entry_end: last.1 + 1, primitive_join: join.0, end: end.0,
        entry_lanes: st.bools.fixed_lane_bits(st.reach[entry.0]),
        candidate: [material.read(Reg::V(row_reg))?, primitive, u.read(Reg::V(u_reg))?,
            v.read(Reg::V(v_reg))?, t.read(Reg::V(t_reg))?],
        alpha: sample.writes.first()?.1, full_material_row: false, cutoff };
    Some((classification, sample))
}

pub(crate) fn single_level(p: &Program, st: &Structured, res: &Resources) -> Option<([Sampled; 2], Terminal)> {
    let walks = regions(p, st, res);
    let [first, second, last] = walks.as_slice() else { return None };
    let first = sampled(p, st, first, &SampleSites {
        material: MaterialSites { loads: [0x151c, 0x153c, 0x15a8, 0x15b0], weights: [0x15b4, 0x15c8, 0x19fc],
            alpha: [0x1b40, 0x1b58, 0x1ad0], operands: [72, 64, 65, 56], class: (0x1214, 69), fixed: true },
        setup: [0x81c, 0x8c0, 0x8cc], alpha_enable: (0xa88, 41), join: 0x3a38, scene: 0,
    })?;
    let second = sampled(p, st, second, &SampleSites {
        material: MaterialSites { loads: [0x2a40, 0x2a60, 0x2ad4, 0x2ae0], weights: [0x2ae4, 0x2af8, 0x2f2c],
            alpha: [0x3060, 0x3078, 0x2a60], operands: [68, 62, 63, 54], class: (0x29d4, 68), fixed: false },
        setup: [0xa68, 0xb10, 0xb1c], alpha_enable: (0xa88, 41), join: 0x3a38, scene: 0,
    })?;
    let [(preheader, header)] = *last.entries.as_slice() else { return None };
    let [(latch, exit)] = *last.exits.as_slice() else { return None };
    let [clip] = last.intervals.as_slice() else { return None };
    if clip.minimum != Word::Constant(0) || clip.upper_check.accepts { return None; }
    let node = NodeTest::decode(&p.blocks[clip.node.0].insts[clip.node.1]).ok()?;
    let (origin, direction) = world_ray(p, last, &node)?;
    let setup = vec![site(p, "global_load_dword", 0x4cdc)?.0, site(p, "ds_write_b32", 0x4d04)?.0,
        site(p, "v_mov_b32", 0x4d10)?.0];
    if setup.iter().any(|&(b, _)| b != preheader) { return None; }
    let exhausted = site(p, "v_cndmask_b32", 0x4f04)?.1.write(Reg::V(51))?;
    let edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let phi = |b: usize, reg| p.blocks[b].phis.iter().find(|phi| phi.reg == Reg::V(reg));
    if phi(header, 12)?.value != node.extent { return None; }
    let initial = [phi(header, 12)?.args[edge], phi(header, 13)?.args[edge], phi(header, 23)?.args[edge]];
    let output = [phi(latch, 12)?.value, phi(latch, 13)?.value, phi(latch, 23)?.value];
    // The following geometry paths overwrite these scratch registers on
    // their active lanes before using them in the visibility output.
    let scratch = [31, 32, 33, 36, 38].into_iter().map(|reg| Some(phi(latch, reg)?.value))
        .collect::<Option<Vec<_>>>()?;
    if last.live_out != output.into_iter().chain([exhausted]).chain(scratch.iter().copied()).collect() {
        return None;
    }
    Some(([first, second], Terminal { header, latch, exit, blocks: last.blocks.clone(),
        setup, origin, direction, initial, output, exhausted, scratch }))
}

fn nested_sample(p: &Program, st: &Structured, outer: &Region, leaf: &Region,
    material_sites: &MaterialSites, alpha_enabled: Value, resolve: [usize; 3], scene: u8,
    outputs: Outputs,
) -> Option<Sampled> {
    let [(preheader, header)] = *outer.entries.as_slice() else { return None };
    if p.blocks[preheader].exit != Exit::Jump(header) || !outer.blocks.contains(&leaf.header) {
        return None;
    }
    let [root, inner] = *outer.nodes.as_slice() else { return None };
    if leaf.nodes != [inner] { return None; }
    let node = NodeTest::decode(&p.blocks[root.0].insts[root.1]).ok()?;
    let predecessor = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let incoming = |value| p.blocks[header].phis.iter().find(|phi| phi.value == value)
        .map_or(value, |phi| phi.args[predecessor]);
    let bound = incoming(node.extent);
    let (root, skip_block) = nested_root(p, preheader)?;
    let [exit, join, skip] = resolve.map(|pc| block_at(p, pc));
    let (exit, join, skip) = (exit?, join?, skip?);
    if !p.blocks[join].preds.contains(&exit) || !p.blocks[join].preds.contains(&skip) { return None; }
    let mut removed = outer.blocks.clone();
    removed.extend(outer.exits.iter().map(|&(_, target)| target));
    removed.push(skip_block);
    let (classification, sample) = material(p, st, leaf, material_sites)?;
    Some(Sampled { header, exit, join, removed, setup: Vec::new(), origin: node.origin.map(incoming),
        direction: node.direction.map(incoming), bound, alpha_enabled, classification, sample,
        fixed_cutoff: material_sites.fixed, scene, skip, root: Some((root, preheader)), outputs, advance: None, retry_seeds: None })
}

fn nested_root(p: &Program, preheader: usize) -> Option<(Site, usize)> {
    let [entry] = *p.blocks[preheader].preds.as_slice() else { return None };
    let Exit::Branch { taken, not_taken, .. } = p.blocks[entry].exit else { return None };
    if not_taken != preheader { return None; }
    let root = p.blocks[entry].insts.iter().position(|inst| inst.name() == "s_load_dword")?;
    let [(reg @ Reg::S(_), word)] = p.blocks[entry].insts[root].writes.as_slice() else { return None };
    if !p.blocks[entry].insts[root + 1..].iter().any(|inst| {
        inst.name() == "s_cmp_gt_i32" && inst.read(*reg) == Some(*word)
    }) {
        return None;
    }
    Some(((entry, root), taken))
}

fn nested_terminal(p: &Program, scene: &Region, leaf: &Region, class: u16, count: u16)
    -> Option<(Terminal, Site)>
{
    let [(preheader, header)] = *scene.entries.as_slice() else { return None };
    let [(_, first), (_, second), (_, latch)] = *scene.exits.as_slice() else { return None };
    let Exit::Jump(exit) = p.blocks[latch].exit else { return None };
    if p.blocks[first].exit != Exit::Jump(exit) || p.blocks[second].exit != Exit::Jump(exit)
        || !scene.blocks.contains(&leaf.header) || !scene.samples.is_empty() || !leaf.samples.is_empty()
    {
        return None;
    }
    let [root, inner] = *scene.nodes.as_slice() else { return None };
    if leaf.nodes != [inner] || p.blocks[preheader].exit != Exit::Jump(header) { return None; }
    let node = NodeTest::decode(&p.blocks[root.0].insts[root.1]).ok()?;
    let entry_edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let exit_edge = p.blocks[exit].preds.iter().position(|&b| b == latch)?;
    let phi = |b: usize, reg| p.blocks[b].phis.iter().find(|phi| phi.reg == Reg::V(reg));
    if phi(header, 12)?.value != node.extent { return None; }
    let initial = [phi(header, 12)?.args[entry_edge], phi(header, 13)?.args[entry_edge], phi(header, class)?.args[entry_edge]];
    let output = [phi(exit, 12)?.args[exit_edge], phi(exit, 13)?.args[exit_edge], phi(exit, class)?.args[exit_edge]];
    let exhausted = phi(exit, count)?.args[exit_edge];
    let scratch = scene.live_out.iter().copied().filter(|v| !output.contains(v) && *v != exhausted).collect();
    let mut blocks = scene.blocks.clone();
    blocks.extend([first, second]);
    blocks.sort_unstable();
    let (root, _) = nested_root(p, preheader)?;
    Some((Terminal { header, latch, exit, blocks, setup: Vec::new(), origin: node.origin,
        direction: node.direction, initial, output, exhausted, scratch }, root))
}

pub(crate) fn nested_pair(p: &Program, st: &Structured, res: &Resources, shifted: bool)
    -> Option<([Sampled; 2], Terminal, Site)>
{
    let walks = regions(p, st, res);
    let [first, first_leaf, second, second_leaf, terminal, terminal_leaf] = walks.as_slice() else { return None };
    let (shift, near_resolve, late_resolve, second_skip, class, count, outputs) = if shifted {
        (0xd8, [0x3788, 0x44d8, 0x84c], [0x3e40, 0x44d8, 0x20e0], 0x3e14, 33, 32, Outputs::NestedShifted)
    } else {
        (0, [0x36b0, 0x43fc, 0x774], [0x3d68, 0x43fc, 0x2008], 0x3d40, 36, 31, Outputs::Nested)
    };
    let enabled = site(p, "v_cmp_eq_u32", (0x2104_usize).checked_add_signed(shift)?)?.1.read(Reg::V(41))?;
    let first_sites = MaterialSites {
        loads: [0x16a4, 0x16c4, 0x1738, 0x1740], weights: [0x1744, 0x1758, 0x1b6c],
        alpha: [0x1cb8, 0x1cd0, 0x1c40], operands: [69, 61, 62, 60], class: (0x138c, 66), fixed: true,
    }.shifted(shift);
    let second_sites = MaterialSites {
        loads: [0x2c90, 0x2cb0, 0x2d28, 0x2d30], weights: [0x2d34, 0x2d48, 0x314c],
        alpha: [0x3280, 0x3298, 0x2cb0], operands: [63, 59, 60, 58], class: (0x2c24, 63), fixed: false,
    }.shifted(shift);
    let mut first = nested_sample(p, st, first, first_leaf, &first_sites, enabled, near_resolve, 0, outputs)?;
    let mut second = nested_sample(p, st, second, second_leaf, &second_sites, enabled, late_resolve, 0, outputs)?;
    first.removed.extend(first.exit + 1..block_at(p, second_skip)?);
    second.removed.extend(second.exit + 1..second.join);
    let (terminal, root) = nested_terminal(p, terminal, terminal_leaf, class, count)?;
    Some(([first, second], terminal, root))
}

pub(crate) fn nested_retry(p: &Program, st: &Structured, res: &Resources, alternate: bool) -> Option<Retried> {
    let walks = regions(p, st, res);
    let [a, a_leaf, b, b_leaf, c, c_leaf, d, d_leaf, e, e_leaf, f, f_leaf, terminal, terminal_leaf] =
        walks.as_slice() else { return None };
    let (a_shift, b_shift, a_enable, a_skip, b_skip, class) = if alternate {
        (-0xe8, -0xf8, 0x2004, 0x798, 0x1f04, 20)
    } else {
        (0, 0, 0x20dc, 0x870, 0x1fec, 16)
    };
    let [fixed_other, material_other] = if alternate { [[27, 29], [28, 26]] } else { [[28, 26], [26, 27]] };
    let excluded = if alternate { 36 } else { 33 };
    let pc = |pc: usize| pc.wrapping_add_signed(b_shift);
    let [enable_a, enable_c, enable_e] = [a_enable, pc(0x3dcc), pc(0x73b4)]
        .map(|pc| site(p, "v_cmp_eq_u32", pc).and_then(|(_, inst)| inst.read(Reg::V(26))));
    let [enable_a, enable_c, enable_e] = [enable_a?, enable_c?, enable_e?];
    let mut a = nested_sample(p, st, a, a_leaf, &MaterialSites {
        loads: [0x167c, 0x169c, 0x1710, 0x1718], weights: [0x171c, 0x1730, 0x1b34],
        alpha: [0x1c68, 0x1c80, 0x1c08], operands: [65, 57, 58, 56], class: (0x148c, 61), fixed: true,
    }.shifted(a_shift), enable_a, [pc(0x3568), pc(0x3be0), a_skip], 0, Outputs::Prepare)?;
    let mut b = nested_sample(p, st, b, b_leaf, &MaterialSites {
        loads: [0x2c70, 0x2c90, 0x2d08, 0x2d10], weights: [0x2d14, 0x2d28, 0x312c],
        alpha: [0x3248, 0x3260, 0x2c90], operands: [61, 57, 58, 56], class: (0x2c04, 61), fixed: false,
    }.shifted(b_shift), enable_a, [pc(0x6b50), pc(0x71c8), b_skip], 0, Outputs::Prepare)?;
    let c = nested_sample(p, st, c, c_leaf, &MaterialSites {
        loads: [0x4c8c, 0x4cac, 0x4d20, 0x4d28], weights: [0x4d2c, 0x4d40, 0x5144],
        alpha: [0x5278, 0x5290, 0x5218], operands: [68, 60, 61, 59], class: (0x4974, 65), fixed: true,
    }.shifted(b_shift), enable_c, [0x54d8, 0x5510, 0x54dc].map(pc), 1,
        Outputs::Near { fixed: true, marker: if alternate { 28 } else { 29 }, tag: if alternate { 39 } else { 40 },
            other: fixed_other, excluded: Some(excluded) })?;
    let mut d = nested_sample(p, st, d, d_leaf, &MaterialSites {
        loads: [0x62e4, 0x6304, 0x6378, 0x6380], weights: [0x6384, 0x6398, 0x679c],
        alpha: [0x68d0, 0x68e8, 0x6870], operands: [68, 60, 61, 59], class: (0x60fc, 64), fixed: true,
    }.shifted(b_shift), enable_c, [0x9f08, 0x9f18, 0x5510].map(pc), 0, Outputs::Retry)?;
    let e = nested_sample(p, st, e, e_leaf, &MaterialSites {
        loads: [0x7fc0, 0x7fe0, 0x8058, 0x8060], weights: [0x8064, 0x8078, 0x847c],
        alpha: [0x8598, 0x85b0, 0x7fe0], operands: [63, 59, 60, 58], class: (0x7f54, 63), fixed: false,
    }.shifted(b_shift), enable_e, [0x8998, 0x89c8, 0x899c].map(pc), 1,
        Outputs::Near { fixed: false, marker: 29, tag: if alternate { 21 } else { 39 },
            other: material_other, excluded: None })?;
    let mut f = nested_sample(p, st, f, f_leaf, &MaterialSites {
        loads: [0x9620, 0x9640, 0x96b8, 0x96c0], weights: [0x96c4, 0x96d8, 0x9adc],
        alpha: [0x9bf8, 0x9c10, 0x9640], operands: [63, 59, 60, 58], class: (0x95b4, 63), fixed: false,
    }.shifted(b_shift), enable_e, [0xa5b0, 0xa5c0, 0x89c8].map(pc), 0, Outputs::Retry)?;
    a.removed.extend(a.exit + 1..a.join);
    b.removed.extend(b.exit + 1..b.join);
    d.advance = Some(site(p, "v_sub_f32", pc(0x5584))?.1.read(Reg::V(39))?);
    f.advance = Some(site(p, "v_sub_f32", pc(0x8a3c))?.1.read(Reg::V(39))?);
    d.retry_seeds = Some(retry_seeds(p, &c, &d)?);
    f.retry_seeds = Some(retry_seeds(p, &e, &f)?);
    let target = block_at(p, pc(0xac5c))?;
    let shared = [
        shared(p, &c, &d, target, pc(0x3d38), d.join + 1..f.exit)?,
        shared(p, &e, &f, target, pc(0x7320), f.join + 1..target)?,
    ];
    let (terminal, root) = nested_terminal(p, terminal, terminal_leaf, class, 26)?;
    Some(Retried { samples: [a, b, c, d, e, f], terminal, root, shared })
}

fn retry_seeds(p: &Program, near: &Sampled, retry: &Sampled) -> Option<RetrySeeds> {
    let Outputs::Near { other: [distance, tag], excluded, .. } = near.outputs else { return None };
    let (_, preheader) = retry.root?;
    let header = &p.blocks[retry.header];
    let edge = header.preds.iter().position(|&b| b == preheader)?;
    let seed = |register| {
        let reg = Reg::V(register);
        let from = p.blocks[near.join].phis.iter().find(|phi| phi.reg == reg)?.value;
        let value = header.phis.iter().find(|phi| phi.reg == reg)?.args[edge];
        (value == from).then_some(value)
    };
    let excluded = match excluded { Some(reg) => Some(seed(reg)?), None => None };
    Some(RetrySeeds { other: [seed(distance)?, seed(tag)?], excluded })
}

fn shared(p: &Program, near: &Sampled, retry: &Sampled, target: usize, skip: usize,
    removed: std::ops::Range<usize>,
) -> Option<Shared> {
    let entry = retry.join;
    let skip = block_at(p, skip)?;
    let Exit::Branch { taken, .. } = p.blocks[entry].exit else { return None };
    if taken != target || !p.blocks[target].preds.contains(&skip) { return None; }
    Some(Shared { entry, near: near.header, retry: retry.header, retry_edge: retry.exit, target, skip, removed })
}
