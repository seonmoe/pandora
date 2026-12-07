//! Preserve each material's predicates and texture loads after substituting
//! native candidates for the packed intersections. The previous-hit sample
//! gate depends on source enumeration order and is held open.

use super::*;

pub(crate) struct SampledMask {
    pub walk: Walk,
    pub scene: Word,
    pub weights: Option<[Value; 2]>,
    pub face: Value,
    pub instance: Value,
    pub scratch: Vec<Value>,
    pub receiver_words: Option<(usize, [(Value, Value); 4])>,
    pub material: Material,
    pub resolve: Vec<Site>,
}

pub(crate) struct Material {
    pub blocks: Vec<usize>,
    pub entry: usize,
    pub end: usize,
    pub entry_lanes: Vec<(Value, bool)>,
    pub weights: [Value; 2],
    pub distance: Value,
    pub present: Vec<Value>,
    pub prior_face: Value,
    pub loads: [Site; 12],
    pub result: Value,
}

struct Shape {
    header: usize,
    descriptor: usize,
    root: usize,
    stack_and_copy: Option<[usize; 2]>,
    resolve: &'static [usize],
}

const DIRECT: &[Shape] = &[
    Shape { header: 0x1e08, descriptor: 0x1d44, root: 0x1dc0, stack_and_copy: Some([0x1de8, 0x1df4]),
        resolve: &[0x4410, 0x443c, 0x446c, 0x45d8, 0x4624] },
    Shape { header: 0x4808, descriptor: 0x4748, root: 0x47c4, stack_and_copy: Some([0x47ec, 0x47f8]),
        resolve: &[0x6e10, 0x6e3c, 0x6e6c, 0x6fd8, 0x7024] },
];

const BINNED_A: &[Shape] = &[
    Shape { header: 0x1db0, descriptor: 0x1ce8, root: 0x1d4c, stack_and_copy: None,
        resolve: &[0x72b8, 0x72e4, 0x7314, 0x7468, 0x74b4] },
    Shape { header: 0x4848, descriptor: 0x4780, root: 0x47e0, stack_and_copy: None,
        resolve: &[0x7668, 0x7694, 0x76c4, 0x7818, 0x7864] },
];

const BINNED_B: &[Shape] = &[
    Shape { header: 0x1e58, descriptor: 0x1d90, root: 0x1df4, stack_and_copy: None,
        resolve: &[0x7370, 0x739c, 0x73cc, 0x7520, 0x756c] },
    Shape { header: 0x4900, descriptor: 0x4838, root: 0x4898, stack_and_copy: None,
        resolve: &[0x7720, 0x774c, 0x777c, 0x78d0, 0x791c] },
];

const BINNED_C: &[Shape] = &[
    Shape { header: 0x1ea8, descriptor: 0x1de8, root: 0x1e4c, stack_and_copy: None,
        resolve: &[0x73b8, 0x73e4, 0x7414, 0x7568, 0x75b4] },
    Shape { header: 0x4948, descriptor: 0x4888, root: 0x48e8, stack_and_copy: None,
        resolve: &[0x7768, 0x7794, 0x77c4, 0x7918, 0x7964] },
];

const BINNED_D: &[Shape] = &[
    Shape { header: 0x1e88, descriptor: 0x1dc0, root: 0x1e0c, stack_and_copy: None,
        resolve: &[0x750c, 0x7538, 0x7568, 0x76dc, 0x7728] },
    Shape { header: 0x49d8, descriptor: 0x12e8, root: 0x4958, stack_and_copy: None,
        resolve: &[0x78f4, 0x7920, 0x7950, 0x7ac4, 0x7b10] },
    Shape { header: 0xa2b0, descriptor: 0xa1f4, root: 0xa240, stack_and_copy: None,
        resolve: &[0xf8d4, 0xf8f8, 0xf92c] },
    Shape { header: 0xcdd8, descriptor: 0x12e8, root: 0xcd64, stack_and_copy: None,
        resolve: &[0xfbfc, 0xfc20, 0xfc54] },
];

fn site_at(p: &Program, offset: usize, name: &str) -> Option<Site> {
    p.blocks.iter().enumerate().find_map(|(b, block)| {
        block.insts.iter().position(|inst| inst.machine.offset == offset && inst.name() == name).map(|i| (b, i))
    })
}

fn constant_first(inst: &Inst, name: &str, bits: u32) -> Option<Value> {
    let alu = unmodified(inst)?;
    if inst.name() != name || constant(*alu.src.first()?) != Some(bits) { return None; }
    read_word(inst, *alu.src.get(1)?)
}

fn material(p: &Program, st: &Structured, region: &Region, clip: &TriangleInterval)
    -> Option<(Material, Vec<u16>)> {
    let ir::Exit::Branch { not_taken: class, .. } = p.blocks[clip.upper_check.site.0].exit else { return None };
    let ir::Exit::Branch { taken: resolve, not_taken: entry, .. } = p.blocks[class].exit else { return None };
    let [end] = p.blocks[resolve].preds.iter().copied().filter(|&b| b != class).collect::<Vec<_>>().try_into().ok()?;
    let mut reachable = HashSet::new();
    let mut pending = vec![entry];
    while let Some(b) = pending.pop() {
        if !region.blocks.contains(&b) { return None; }
        if reachable.insert(b) && b != end { pending.extend(p.blocks[b].exit.successors()); }
    }
    if !reachable.contains(&end) { return None; }
    let blocks: Vec<_> = ir::reverse_postorder(&p.blocks).into_iter().filter(|b| reachable.contains(b)).collect();
    let mut loads: Vec<_> = blocks.iter().flat_map(|&b| p.blocks[b].insts.iter().enumerate()
        .filter(|(_, inst)| inst.name() == "global_load_dword").map(move |(i, _)| (b, i))).collect();
    loads.sort_by_key(|&(b, i)| p.blocks[b].insts[i].machine.offset);
    let loads: [Site; 12] = loads.try_into().ok()?;
    let result = p.blocks[end].insts.iter().find_map(|inst| constant_first(inst, "v_cmp_eq_u32", u32::MAX))?;
    let present = p.blocks[entry].insts.iter().filter_map(|inst| {
        constant_first(inst, "v_cmp_ne_u32", 0).or_else(|| {
            let Fields::Sop { src, .. } = &inst.fields else { return None };
            (inst.name() == "s_cmp_lg_u32" && constant(src[1]) == Some(0)).then(|| read_word(inst, src[0])).flatten()
        })
    }).collect::<Vec<_>>();
    if present.len() != 2 { return None; }
    let prior_face = blocks.iter().flat_map(|&b| &p.blocks[b].insts)
        .find_map(|inst| constant_first(inst, "v_cmp_ne_u32", 0xfe));
    let prior_face = prior_face?;
    let i = blocks.iter().flat_map(|&b| p.blocks[b].insts.iter().enumerate().map(move |(i, inst)| (b, i, inst)))
        .find_map(|(b, i, inst)| Some((b, i, constant_first(inst, "v_sub_f32", 1f32.to_bits())?)));
    let i = i?;
    let v_sub = p.blocks[i.0].insts[i.1 + 1..].iter().find(|inst| inst.name() == "v_sub_f32")?;
    let j = read_word(v_sub, *unmodified(v_sub)?.src.get(1)?)?;
    let outputs = p.blocks[resolve].insts.iter().filter(|inst| inst.name() == "v_mov_b32")
        .filter_map(|inst| match inst.writes.first()?.0 { Reg::V(reg) => Some(reg), _ => None })
        .collect();
    Some((Material { blocks, entry, end, entry_lanes: st.bools.fixed_lane_bits(st.reach[entry]),
        weights: [i.2, j], distance: clip.distance, present, prior_face, loads, result }, outputs))
}

// The last two walks share VGPRs between box records and triangle results.
// The ordinary interval recognizer cannot prove the join is triangle-only.
// Match the adjacent distance product and two authored bounds explicitly.
fn late_clip(p: &Program, region: &Region, [product, lo, hi]: [usize; 3]) -> Option<TriangleInterval> {
    let node = *region.nodes.get(1)?;
    let ray = NodeTest::decode(&p.blocks[node.0].insts[node.1]).ok()?;
    let (b, i) = site_at(p, product, "v_mul_f32")?;
    let lower = site_at(p, lo, "v_cmp_ge_f32")?;
    let upper = site_at(p, hi, "v_cmp_lt_f32")?;
    if lower.0 != b || upper.0 != b || !region.blocks.contains(&b) { return None; }
    let distance = p.blocks[b].insts[i].writes.first()?.1;
    let [a, minimum] = sources(&p.blocks[b].insts[lower.1])?;
    let [c, maximum] = sources(&p.blocks[b].insts[upper.1])?;
    if a != distance || c != distance || maximum != ray.extent { return None; }
    Some(TriangleInterval {
        node, distance, minimum: Word::Ssa(minimum), maximum,
        lower_check: BoundCheck { site: lower, accepts: true },
        upper_check: BoundCheck { site: upper, accepts: true },
        update: None,
    })
}

// On this path the descriptor load is unconditional. The dead skip
// predecessor carries a recycled lane mask in the scalar receiver word.
fn receiver_words(p: &Program, st: &Structured) -> Option<(usize, [(Value, Value); 4])> {
    let (b, i) = site_at(p, 0x8838, "s_buffer_load_dwordx2")?;
    let (b40, i40) = site_at(p, 0x8850, "s_buffer_load_dword")?;
    let (b43, i43) = site_at(p, 0x885c, "s_bfe_u32")?;
    if b40 != b || b43 != b { return None; }
    let ir::Exit::Jump(join) = p.blocks[b].exit else { return None };
    let [skip, loaded] = p.blocks[join].preds.as_slice() else { return None };
    if *loaded != b || !matches!(st.exits[*skip], crate::structure::LaneExit::Branch {
        when: Bool::FALSE, taken, not_taken } if taken == join && not_taken == b)
    {
        return None;
    }
    let forwarded = |reg, at| {
        let word = p.blocks[b].insts.get(at).and_then(|inst: &Inst| inst.write(reg))?;
        let phi = p.blocks[join].phis.iter().find(|phi| phi.reg == reg && phi.args.get(1) == Some(&word))?;
        Some((phi.value, word))
    };
    Some((join, [forwarded(Reg::S(26), i)?, forwarded(Reg::S(27), i)?,
        forwarded(Reg::S(40), i40)?, forwarded(Reg::S(43), i43)?]))
}

fn pass(p: &Program, st: &Structured, region: &Region, shape: &Shape) -> Option<SampledMask> {
    let [(preheader, header)] = *region.entries.as_slice() else { return None };
    let late;
    let clip = match region.intervals.as_slice() {
        [clip] => clip,
        [] => {
            let checks = match shape.header {
                0xa2b0 => [0xacbc, 0xacc8, 0xacd0],
                0xcdd8 => [0xd7e8, 0xd7f0, 0xd7f8],
                _ => return None,
            };
            late = late_clip(p, region, checks)?;
            &late
        }
        _ => return None,
    };
    if p.blocks[header].offset != shape.header || region.samples.len() != 4 {
        return None;
    }
    let (b, i) = site_at(p, shape.descriptor, "s_load_dwordx4")?;
    let descriptor = &p.blocks[b].insts[i];
    let Fields::Smem { soffset, offset, .. } = descriptor.fields else { return None };
    let scene = match soffset {
        Operand::Scalar { code: crate::gfx10::NULL, .. } => Word::Constant(u32::try_from(offset).ok()?),
        _ if offset == 0 => Word::Ssa(read_word(descriptor, soffset)?),
        _ => return None,
    };
    let resolve = shape.resolve.iter().map(|&offset| site_at(p, offset, "global_load_dword")).collect::<Option<_>>()?;
    let mut blocks = region.blocks.clone();
    let (latch, exit, origin, direction, extent, setup, root_test) = if let Some([stack, copy]) = shape.stack_and_copy {
        let [(latch, exit)] = *region.exits.as_slice() else { return None };
        if region.nodes != [clip.node] { return None; }
        let node = NodeTest::decode(&p.blocks[clip.node.0].insts[clip.node.1]).ok()?;
        let world = |value| {
            let reset = region.blocks.iter().flat_map(|&b| &p.blocks[b].insts)
                .find(|inst| inst.name() == "v_cndmask_b32" && inst.writes.iter().any(|&(_, v)| v == value))?;
            let source = read_word(reset, *unmodified(reset)?.src.get(1)?)?;
            region.live_in.contains(&source).then_some(source)
        };
        let span = |[x, y, z]: [Value; 3]| Some([world(x)?, world(y)?, world(z)?]);
        let setup = vec![site_at(p, shape.root, "global_load_dword")?, site_at(p, stack, "ds_write_b32")?,
            site_at(p, copy, "v_mov_b32")?];
        (latch, exit, span(node.origin)?, span(node.direction)?,
            surface_shadow::edge_value(p, header, preheader, clip.maximum)?, setup, None)
    } else {
        let [(outer_b, outer_i), inner] = *region.nodes.as_slice() else { return None };
        if inner != clip.node { return None; }
        let [(early_from, early), (from, latch)] = *region.exits.as_slice() else { return None };
        let ir::Exit::Jump(exit) = p.blocks[latch].exit else { return None };
        let root = site_at(p, shape.root, "s_load_dword")?;
        if p.blocks[latch].preds != [from] || p.blocks[early].preds != [early_from]
            || p.blocks[early].exit != ir::Exit::Jump(exit)
            || !p.blocks[exit].preds.iter().any(|&b| p.blocks[b].preds == [root.0])
        {
            return None;
        }
        let node = NodeTest::decode(&p.blocks[outer_b].insts[outer_i]).ok()?;
        let edge = |v| surface_shadow::edge_value(p, header, preheader, v);
        let span = |[x, y, z]: [Value; 3]| Some([edge(x)?, edge(y)?, edge(z)?]);
        blocks.push(early);
        blocks.sort_unstable();
        (latch, exit, span(node.origin)?, span(node.direction)?, edge(node.extent)?, Vec::new(), Some(root))
    };
    let (mut material, registers) = material(p, st, region, clip)?;
    if shape.resolve.len() == 3 {
        let (b, i) = clip.node;
        let node = NodeTest::decode(&p.blocks[b].insts[i]).ok()?;
        let before = &p.blocks[b].insts[..i];
        let tested = before.iter().find_map(|inst| {
            let pointer = constant_first(inst, "v_and_b32", 6)?;
            (pointer == node.pointer).then_some(inst.writes.first()?.1)
        })?;
        let box_bit = before.iter().find_map(|inst| {
            let source = constant_first(inst, "v_cmp_eq_u32", 4)?;
            (source == tested).then_some(inst.write(Reg::S(ir::VCC))?)
        })?;
        // Each DXR candidate is a triangle. The late material blocks
        // share their original EXEC expressions with the box decoder.
        material.entry_lanes.push((box_bit, false));
        let scope = match shape.header {
            0xa2b0 => 0xac84,
            0xcdd8 => 0xd7ac,
            _ => return None,
        };
        let (b, i) = site_at(p, scope, "v_cmpx_ne_u32")?;
        let inst = &p.blocks[b].insts[i];
        constant_first(inst, "v_cmpx_ne_u32", 7)?;
        material.entry_lanes.push((inst.write(Reg::S(ir::EXEC))?, true));
        let bound = |check: BoundCheck| p.blocks[check.site.0].insts[check.site.1].writes.first().map(|&(_, v)| v);
        material.entry_lanes.extend([(bound(clip.lower_check)?, true), (bound(clip.upper_check)?, true)]);
        let cull = p.blocks[clip.upper_check.site.0].insts[clip.upper_check.site.1 + 1..].iter().find_map(|inst| {
            constant_first(inst, "v_cmp_lt_i32", u32::MAX)?;
            inst.write(Reg::S(ir::VCC))
        })?;
        material.entry_lanes.push((cull, true));
        let exec = p.blocks[material.entry].insts.iter().find_map(|inst| inst.read(Reg::S(ir::EXEC)))?;
        material.entry_lanes.push((exec, true));
    }
    let output = |reg| {
        if root_test.is_some() {
            let join = &p.blocks[exit];
            let incoming = join.preds.iter().position(|&b| b == latch)?;
            join.phis.iter().find(|phi| phi.reg == Reg::V(reg)).map(|phi| phi.args[incoming])
        } else {
            p.blocks[latch].phis.iter()
                .find(|phi| phi.reg == Reg::V(reg) && region.live_out.contains(&phi.value)).map(|phi| phi.value)
        }
    };
    let [distance, face, hit, instance, rest @ ..] = registers.as_slice() else { return None };
    let [distance, face, hit, instance] = [output(*distance)?, output(*face)?, output(*hit)?, output(*instance)?];
    let weights = match rest {
        [i, j] => Some([output(*i)?, output(*j)?]),
        [] if shape.resolve.len() == 3 => None,
        _ => return None,
    };
    let outputs = [distance, face, hit, instance];
    let dead = region.live_out.iter().copied().filter(|v| {
        !outputs.contains(v) && !weights.is_some_and(|weights| weights.contains(v))
            && !st.masks.contains_key(v) && !st.highs.contains_key(v) && !st.scc_some.contains_key(v)
    }).collect();
    let walk = Walk { header, latch, exit, blocks, setup, root_test, origin, direction, minimum: clip.minimum,
        extent, hit, distance: Some(distance), dead };
    let scratch = [header, clip.node.0].into_iter().flat_map(|b| &p.blocks[b].phis)
        .filter_map(|phi| matches!(phi.reg, Reg::V(_)).then_some(phi.value)).collect();
    let receiver_words = if shape.header == 0xa2b0 { Some(receiver_words(p, st)?) } else { None };
    Some(SampledMask { walk, scene, weights, face, instance, scratch, receiver_words, material, resolve })
}

pub(crate) fn matched(p: &Program, st: &Structured, res: &Resources, program: &str) -> Option<Vec<SampledMask>> {
    let shapes = match program {
        "07c93bfb77fecebb" => DIRECT,
        "002e93a6cc2aa355" => BINNED_A,
        "0e64f14fae060d04" => BINNED_B,
        "96ccb14ef981fd85" => BINNED_C,
        "dbdbf36298727135" => BINNED_D,
        _ => return None,
    };
    let regions = regions(p, st, res);
    let nodes = if shapes[0].stack_and_copy.is_some() { 1 } else { 2 };
    if !st.wide.is_empty() || res.bvh.len() != shapes.len() * nodes {
        return None;
    }
    shapes.iter().map(|shape| {
        let region = regions.iter().find(|region| p.blocks[region.header].offset == shape.header)?;
        pass(p, st, region, shape)
    }).collect()
}
