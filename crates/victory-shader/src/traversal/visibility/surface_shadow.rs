//! Visibility regions that use the engine's far and near scene bindings.
//! A binned reader groups TLAS nodes before its inner BLAS walk. A native
//! query replaces both levels and their stack.

use super::*;
use crate::ir::EXEC;

struct Mixed {
    header: usize,
    root: usize,
    copy: usize,
    stack: usize,
    marker: u16,
    distance: Option<u16>,
}

const MIXED: [Mixed; 3] = [
    Mixed { header: 0x6e0, root: 0x6b0, copy: 0x6d0, stack: 0x678, marker: 15, distance: None },
    Mixed { header: 0xf30, root: 0xec0, copy: 0xf20, stack: 0xf14, marker: 14, distance: None },
    Mixed { header: 0x1660, root: 0xe30, copy: 0xe88, stack: 0xe7c, marker: 14, distance: None },
];

const COMPACT_DIRECT: Mixed = Mixed {
    header: 0x1460, root: 0x1414, copy: 0x144c, stack: 0x1440, marker: 9, distance: Some(8),
};

struct Shared {
    header: usize,
    root: usize,
    node: usize,
    marker: u16,
    distance_and_budget: Option<[u16; 2]>,
}

const SHARED: [Shared; 3] = [
    Shared { header: 0x6c0, root: 0x66c, node: 0x718, marker: 14, distance_and_budget: None },
    Shared { header: 0x12c0, root: 0x1250, node: 0x1318, marker: 13, distance_and_budget: None },
    Shared { header: 0x1f70, root: 0x1efc, node: 0x1fc8, marker: 12, distance_and_budget: None },
];

const LOCAL: Shared = Shared {
    header: 0x170, root: 0xc4, node: 0x1c8, marker: 7, distance_and_budget: Some([4, 14]),
};

const COMPACT_BINNED: Shared = Shared {
    header: 0x14a8, root: 0x143c, node: 0x1500, marker: 17, distance_and_budget: Some([15, 24]),
};

fn site_at(p: &Program, at: usize, name: &str) -> Option<Site> {
    p.blocks.iter().enumerate().find_map(|(b, block)| {
        block.insts.iter().position(|inst| inst.machine.offset == at && inst.name() == name)
            .map(|i| (b, i))
    })
}

pub(super) fn edge_value(p: &Program, block: usize, pred: usize, value: Value) -> Option<Value> {
    let b = &p.blocks[block];
    let edge = b.preds.iter().position(|&b| b == pred)?;
    Some(b.phis.iter().find(|phi| phi.value == value).map_or(value, |phi| phi.args[edge]))
}

fn mixed(p: &Program, region: &Region, shape: &Mixed) -> Option<Walk> {
    let [(preheader, header)] = *region.entries.as_slice() else { return None };
    let [(latch, exit)] = *region.exits.as_slice() else { return None };
    let [clip] = region.intervals.as_slice() else { return None };
    if p.blocks[header].offset != shape.header || region.nodes != [clip.node] || !region.samples.is_empty()
        || clip.lower_check.accepts || clip.upper_check.accepts
    {
        return None;
    }
    let node = NodeTest::decode(&p.blocks[clip.node.0].insts[clip.node.1]).ok()?;
    let world = |value| {
        let reset = region.blocks.iter().flat_map(|&b| &p.blocks[b].insts)
            .find(|inst| inst.writes.iter().any(|&(_, v)| v == value))?;
        // The predicate spans two SGPRs on Wave64. Only the data operand
        // supplies a ray component; the packed walk's reset mask goes away.
        let [_, source, _] = unmodified(reset)?.src.as_slice() else { return None };
        let world = read_word(reset, *source)?;
        (reset.name() == "v_cndmask_b32" && region.live_in.contains(&world)).then_some(world)
    };
    let span = |[x, y, z]: [Value; 3]| Some([world(x)?, world(y)?, world(z)?]);
    let marker = |reg| p.blocks[latch].phis.iter()
        .find(|phi| phi.reg == Reg::V(reg) && region.live_out.contains(&phi.value)).map(|phi| phi.value);
    let hit = marker(shape.marker)?;
    if !region.hit_reductions.iter().any(|r| r.output == hit) {
        return None;
    }
    let distance = if let Some(reg) = shape.distance {
        let distance = marker(reg)?;
        let reduction = region.hit_reductions.iter().find(|r| r.output == distance)?;
        let [write] = reduction.writes.as_slice() else { return None };
        if write.candidate != Word::Ssa(clip.distance) {
            return None;
        }
        Some(distance)
    } else {
        None
    };
    // The surface retry's scratch pointer is lane-disjoint. The compact
    // resolve also checks the packed walk's overflow sentinel; zero reports
    // completed hardware traversal.
    let dead = region.live_out.iter().copied().filter(|&v| v != hit && Some(v) != distance).collect();
    Some(Walk {
        header, latch, exit, blocks: region.blocks.clone(),
        setup: vec![site_at(p, shape.root, "global_load_dword")?, site_at(p, shape.copy, "v_mov_b32")?,
            site_at(p, shape.stack, "ds_write_b32")?],
        root_test: None,
        origin: span(node.origin)?, direction: span(node.direction)?,
        minimum: clip.minimum, extent: edge_value(p, header, preheader, clip.maximum)?, hit, distance, dead,
    })
}

fn shared(p: &Program, st: &Structured, region: &Region, shape: &Shared) -> Option<Walk> {
    let [(preheader, header)] = *region.entries.as_slice() else { return None };
    let (&(from, last), earlier) = region.exits.split_last()?;
    if earlier.len() != if shape.header == COMPACT_BINNED.header { 1 } else { 2 } {
        return None;
    }
    let [clip] = region.intervals.as_slice() else { return None };
    let (latch, exit) = if let ir::Exit::Jump(join) = p.blocks[last].exit {
        if p.blocks[last].preds != [from] {
            return None;
        }
        (last, join)
    } else {
        (from, last)
    };
    if p.blocks[header].offset != shape.header || region.nodes.len() != 2 || !region.samples.is_empty()
        || !clip.lower_check.accepts || !clip.upper_check.accepts
        || earlier.iter().any(|&(from, to)| {
            p.blocks[to].preds != [from] || p.blocks[to].exit != ir::Exit::Jump(exit)
        })
    {
        return None;
    }
    let (b, i) = site_at(p, shape.node, "image_bvh_intersect_ray")?;
    if !region.nodes.contains(&(b, i)) || (b, i) == clip.node {
        return None;
    }
    let node = NodeTest::decode(&p.blocks[b].insts[i]).ok()?;

    // Keep the outside bypass and the final predecessor, which restores
    // the same EXEC scope as the bypass. Both stack exhaustion shims go
    // straight to this join. A hardware query has no packed-node budget.
    let root_test = site_at(p, shape.root, "s_load_dword")?;
    let join = &p.blocks[exit];
    let incoming = join.preds.iter().position(|&b| b == latch)?;
    let scope = join.phis.iter().find(|phi| phi.reg == Reg::S(EXEC))?;
    if st.masks.get(&scope.value) != Some(&Bool::TRUE) {
        return None;
    }

    let output = |reg| join.phis.iter().find(|phi| phi.reg == Reg::V(reg)).map(|phi| phi.args[incoming]);
    let reduction = |v| region.hit_reductions.iter().find(|r| r.output == v);
    let hit = output(shape.marker)?;
    reduction(hit)?;
    let distance = if let Some([distance, budget]) = shape.distance_and_budget {
        let distance = output(distance)?;
        let budget = output(budget)?;
        let [write] = reduction(distance)?.writes.as_slice() else { return None };
        if !region.live_out.contains(&budget) || write.candidate != Word::Ssa(clip.distance) {
            return None;
        }
        Some(distance)
    } else {
        None
    };
    if !join.preds.iter().any(|&b| b == root_test.0
        || p.blocks[b].preds == [root_test.0] && p.blocks[b].exit == ir::Exit::Jump(exit))
    {
        return None;
    }
    let mut blocks = region.blocks.clone();
    blocks.extend(earlier.iter().map(|&(_, to)| to));
    blocks.sort_unstable();
    let dead = region.live_out.iter().copied().filter(|&v| {
        v != hit && Some(v) != distance && !st.masks.contains_key(&v)
            && !st.highs.contains_key(&v) && !st.scc_some.contains_key(&v)
    }).collect();
    let span = |[x, y, z]: [Value; 3]| Some([edge_value(p, header, preheader, x)?,
        edge_value(p, header, preheader, y)?, edge_value(p, header, preheader, z)?]);
    Some(Walk {
        header, latch, exit, blocks, setup: Vec::new(), root_test: Some(root_test),
        origin: span(node.origin)?, direction: span(node.direction)?, minimum: clip.minimum,
        extent: edge_value(p, header, preheader, node.extent)?, hit, distance, dead,
    })
}

/// Replace the two node walks inside each depth sample, keeping the outer
/// sample loop, its previous face tag and the original accumulation.
pub(crate) fn closest_depth(p: &Program, st: &Structured, res: &Resources) -> Option<(Walk, Value, Value)> {
    let regions = regions(p, st, res);
    let [_, outer, inner] = regions.as_slice() else { return None };
    let [(preheader, header)] = *outer.entries.as_slice() else { return None };
    let [(a, first), (b, second), (from, latch)] = *outer.exits.as_slice() else { return None };
    let ir::Exit::Jump(exit) = p.blocks[latch].exit else { return None };
    let [clip] = outer.intervals.as_slice() else { return None };
    let (node_b, node_i) = site_at(p, 0x450, "image_bvh_intersect_ray")?;
    if p.wave64 || !st.wide.is_empty() || res.bvh.len() != 2 || !outer.samples.is_empty()
        || p.blocks[header].offset != 0x3f8 || p.blocks[exit].offset != 0xfc0
        || !outer.blocks.contains(&inner.header) || !inner.nodes.contains(&clip.node)
        || !outer.nodes.contains(&(node_b, node_i)) || !clip.lower_check.accepts || !clip.upper_check.accepts
        || p.blocks[latch].preds != [from] || p.blocks[first].preds != [a] || p.blocks[second].preds != [b]
        || p.blocks[first].exit != ir::Exit::Jump(exit) || p.blocks[second].exit != ir::Exit::Jump(exit)
    {
        return None;
    }
    let root_test = site_at(p, 0x374, "s_load_dword")?;
    let node = NodeTest::decode(&p.blocks[node_b].insts[node_i]).ok()?;
    let join = &p.blocks[exit];
    let edge = join.preds.iter().position(|&b| b == latch)?;
    let bypass = join.preds.iter().position(|&b| p.blocks[b].preds == [root_test.0])?;
    let output = |reg| join.phis.iter().find(|phi| phi.reg == Reg::V(reg));
    let face = output(18)?;
    let seed = face.args[bypass];
    let face = face.args[edge];
    let distance = output(25)?.args[edge];
    let hit = output(28)?.args[edge];
    let budget = output(33)?.args[edge];
    if ![face, distance, hit, budget].into_iter().all(|v| outer.live_out.contains(&v)) {
        return None;
    }
    let mut blocks = outer.blocks.clone();
    blocks.extend([first, second]);
    blocks.sort_unstable();
    let dead = outer.live_out.iter().copied().filter(|v| {
        ![hit, distance, face].contains(v) && !st.masks.contains_key(v)
            && !st.highs.contains_key(v) && !st.scc_some.contains_key(v)
    }).collect();
    let span = |[x, y, z]: [Value; 3]| Some([edge_value(p, header, preheader, x)?,
        edge_value(p, header, preheader, y)?, edge_value(p, header, preheader, z)?]);
    let walk = Walk { header, latch, exit, blocks, setup: Vec::new(), root_test: Some(root_test),
        origin: span(node.origin)?, direction: span(node.direction)?, minimum: clip.minimum,
        extent: edge_value(p, header, preheader, node.extent)?, hit, distance: Some(distance), dead };
    Some((walk, face, seed))
}

pub(crate) fn compact_mask(p: &Program, st: &Structured, res: &Resources, binned: bool) -> Option<Walk> {
    if !st.wide.is_empty() || p.wave64 == binned {
        return None;
    }
    let regions = regions(p, st, res);
    match (binned, regions.as_slice(), res.bvh.len()) {
        (false, [outer], 1) => mixed(p, outer, &COMPACT_DIRECT),
        (true, [outer, inner], 2) if outer.blocks.contains(&inner.header) => shared(p, st, outer, &COMPACT_BINNED),
        _ => None,
    }
}

pub(crate) fn local_shadow(p: &Program, st: &Structured, res: &Resources) -> Option<Walk> {
    let regions = regions(p, st, res);
    let [outer, inner] = regions.as_slice() else { return None };
    if p.wave64 || !st.wide.is_empty() || res.bvh.len() != 2 || !outer.blocks.contains(&inner.header) {
        return None;
    }
    shared(p, st, outer, &LOCAL)
}

pub(crate) fn surface_shadow(p: &Program, st: &Structured, res: &Resources, binned: bool) -> Option<Vec<Walk>> {
    if !st.wide.is_empty() {
        return None;
    }
    let regions = regions(p, st, res);
    if !binned {
        if regions.len() != MIXED.len() || res.bvh.len() != MIXED.len() {
            return None;
        }
        regions.iter().zip(&MIXED).map(|(r, shape)| mixed(p, r, shape)).collect()
    } else {
        if regions.len() != SHARED.len() * 2 || res.bvh.len() != regions.len() {
            return None;
        }
        regions.chunks_exact(2).zip(&SHARED).map(|(pair, shape)| {
            let [outer, inner] = pair else { return None };
            if !outer.blocks.contains(&inner.header) {
                return None;
            }
            shared(p, st, outer, shape)
        }).collect()
    }
}
