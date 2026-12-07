//! The single-result visibility walk. The exit only tests whether the
//! chosen leaf marker is zero. Scene preparation must still reproduce
//! the instance and leaf filters and supply the triangle data at dispatch.

use super::*;
use crate::gfx10::Encoding;

pub(crate) struct Walk {
    pub header: usize,
    pub latch: usize,
    pub exit: usize,
    pub blocks: Vec<usize>,
    pub setup: Vec<Site>,
    #[cfg(all(windows, feature = "host"))]
    pub root_test: Option<Site>,
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub minimum: Word,
    pub extent: Value,
    pub hit: Value,
    pub distance: Option<Value>,
    pub dead: Vec<Value>,
}

#[cfg(all(windows, feature = "host"))]
mod surface_shadow;
#[cfg(all(windows, feature = "host"))]
pub(crate) mod particle;
#[cfg(all(windows, feature = "host"))]
pub(crate) mod sampled_mask;
#[cfg(all(windows, feature = "host"))]
pub(crate) use surface_shadow::{closest_depth, compact_mask, local_shadow, surface_shadow};

#[cfg(all(windows, feature = "host"))]
pub(crate) mod directional;

pub(crate) fn matched(p: &Program, st: &Structured, res: &Resources) -> Option<Vec<Walk>> {
    if p.wave64 || !st.wide.is_empty() || res.bvh.is_empty() {
        return None;
    }
    let regions = regions(p, st, res);
    if regions.len() != res.bvh.len() || regions.iter().any(|r| r.nodes.len() != 1) {
        return None;
    }
    let mut body = HashSet::new();
    if !regions.iter().flat_map(|r| &r.blocks).all(|&b| body.insert(b)) {
        return None;
    }
    let reads = ExteriorReads::new(p, st, &body);
    let mut walks: Vec<_> = regions.iter().map(|r| matched_region(p, st, r, &body, &reads))
        .collect::<Option<_>>()?;
    walks.sort_by_key(|walk| (p.blocks[walk.header].offset, walk.header));
    // Every external LDS access seeds one of the removed stacks. No other
    // thread-group operation can observe that memory after the substitution.
    for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| !body.contains(b)) {
        for (i, inst) in block.insts.iter().enumerate() {
            if inst.machine.encoding == Encoding::Ds && !walks.iter().any(|w| w.setup.contains(&(b, i))) {
                return None;
            }
        }
    }
    Some(walks)
}

fn matched_region(
    p: &Program, st: &Structured, region: &Region, body: &HashSet<usize>, reads: &ExteriorReads,
) -> Option<Walk> {
    let [(preheader, header)] = region.entries.as_slice() else { return None };
    let [(latch, exit)] = region.exits.as_slice() else { return None };
    let [clip] = region.intervals.as_slice() else { return None };
    let [reduction] = region.hit_reductions.as_slice() else { return None };
    let [write] = reduction.writes.as_slice() else { return None };
    let cull = clip.update.as_ref()?.cull.as_ref()?;
    if *header != region.header || *header == *latch || body.contains(preheader) || body.contains(exit)
        || p.blocks[*preheader].exit != ir::Exit::Jump(*header)
        || !region.live_out.contains(&reduction.output)
        || !region.samples.is_empty() || clip.minimum != Word::Constant(0)
        || clip.lower_check.accepts || clip.upper_check.accepts
        || cull.shift != 2 || cull.width != 2
    {
        return None;
    }

    if reads.observed(reduction.output) != Observation::ZeroTest {
        return None;
    }
    let mut dead = Vec::new();
    for &value in &region.live_out {
        if value == reduction.output {
            continue;
        }
        if reads.observed(value) != Observation::None || st.masks.contains_key(&value)
            || st.highs.contains_key(&value) || st.scc_some.contains_key(&value)
        {
            return None;
        }
        dead.push(value);
    }
    let mut stack = p.blocks[*preheader].insts.iter().enumerate().filter(|(_, i)| i.machine.encoding == Encoding::Ds);
    let (stack_init, init) = stack.next()?;
    if stack.next().is_some() || !matches!(init.fields, Fields::Ds { gds: false, .. })
        || init.name() != "ds_write_b32"
    {
        return None;
    }
    for &b in &region.blocks {
        if p.blocks[b].insts.iter().enumerate().any(|(i, inst)| !local_instruction(inst, (b, i) == clip.node)) {
            return None;
        }
    }
    let phis: HashMap<_, _> = p.blocks.iter().enumerate().flat_map(|(b, block)| {
        block.phis.iter().map(move |phi| (phi.value, (b, phi)))
    }).collect();
    let defs: HashMap<_, _> = p.blocks.iter().enumerate().flat_map(|(b, block)| {
        block.insts.iter().enumerate().flat_map(move |(i, inst)| inst.writes.iter().map(move |&(_, v)| (v, (b, i))))
    }).collect();
    let def = |value| {
        let &(b, i) = defs.get(&value)?;
        Some((b, i, &p.blocks[b].insts[i]))
    };
    let incoming = |value| {
        let &(b, phi) = phis.get(&value)?;
        let i = p.blocks[*header].preds.iter().position(|q| q == preheader)?;
        (b == *header).then(|| phi.args[i])
    };
    let order = ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (i, &b) in order.iter().enumerate() { index[b] = i; }
    let dom = ir::idoms(&p.blocks, &order, &index);
    let available = |value| {
        let Some((b, _, _)) = def(value) else { return false };
        if body.contains(&b) { return false; }
        let mut current = *preheader;
        while index[current] > index[b] { current = dom[current]; }
        current == b
    };
    let mut reset = None;
    let mut world = |value| {
        let (b, i, select) = def(value)?;
        let [local, world, predicate] = sources(select)?;
        if select.name() != "v_cndmask_b32" || !region.blocks.contains(&b)
            || reset.replace((b, predicate)).is_some_and(|key| key != (b, predicate))
        {
            return None;
        }
        let initial = incoming(local)?;
        if initial == world {
            return Some(world);
        }
        let (seed, slot, mov) = def(initial)?;
        (seed == *preheader && mov.name() == "v_mov_b32" && sources::<1>(mov)? == [world]
            && st.guards[seed][slot] == st.guards[b][i]).then_some(world)
    };
    let (b, i) = clip.node;
    let node = NodeTest::decode(&p.blocks[b].insts[i]).ok()?;
    let origin = [world(node.origin[0])?, world(node.origin[1])?, world(node.origin[2])?];
    let direction = [world(node.direction[0])?, world(node.direction[1])?, world(node.direction[2])?];
    let extent = incoming(clip.maximum)?;
    if !origin.into_iter().chain(direction).chain([extent]).all(available) {
        return None;
    }

    // The leaf marker is carried through the instance arm. The other
    // select input is the pointer whose low bits identify the node kind.
    let Word::Ssa(candidate) = write.candidate else { return None };
    let &(join, marker) = phis.get(&candidate)?;
    let [carried, selected] = marker.args.as_slice() else { return None };
    let (_select_block, _, select) = def(*selected)?;
    let [pointer, previous, is_instance] = sources(select)?;
    let (_, _, compare) = def(is_instance)?;
    let (_, _, kind) = def(word_with_constant(compare, "v_cmp_eq_u32", 6)?)?;
    if select.name() != "v_cndmask_b32" || select.read(marker.reg) != Some(*carried)
        || previous != *carried || !region.blocks.contains(&join)
        || word_with_constant(kind, "v_and_b32", 7) != Some(pointer)
        || !is_zero_seed(Word::Ssa(incoming(*carried)?), *preheader, &def, st)
        || !is_zero_seed(reduction.initial, *preheader, &def, st)
    {
        return None;
    }
    let pointer_block = phis.get(&pointer).map(|&(b, _)| b).or_else(|| def(pointer).map(|(b, _, _)| b))?;
    if !region.blocks.contains(&pointer_block) {
        return None;
    }
    Some(Walk { header: *header, latch: *latch, exit: *exit, blocks: region.blocks.clone(),
        setup: vec![(*preheader, stack_init)],
        #[cfg(all(windows, feature = "host"))]
        root_test: None,
        origin, direction, minimum: clip.minimum, extent, hit: reduction.output, distance: None, dead,
    })
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum Observation { None, ZeroTest, Other }

struct ExteriorReads {
    reads: HashMap<Value, Observation>,
    joins: HashMap<Value, Vec<Value>>,
}

impl ExteriorReads {
    fn new(p: &Program, st: &Structured, body: &HashSet<usize>) -> Self {
        let mut this = Self { reads: HashMap::new(), joins: HashMap::new() };
        let mut support = HashMap::new();
        let mut read = |v, how| {
            let slot = this.reads.entry(v).or_insert(Observation::None);
            *slot = (*slot).max(how);
        };
        for (b, block) in p.blocks.iter().enumerate().filter(|(b, _)| !body.contains(b)) {
            for phi in &block.phis {
                for &input in &phi.args {
                    this.joins.entry(input).or_default().push(phi.value);
                }
                if let Some(bits) = st.phi_masks.get(&phi.value) {
                    for &arg in bits {
                        mask_uses(st, arg, &mut support, |v| read(v, Observation::Other));
                    }
                }
            }
            if let LaneExit::Branch { when, .. } = st.exits[b] {
                mask_uses(st, when, &mut support, |v| read(v, Observation::Other));
            }
            for (i, inst) in block.insts.iter().enumerate() {
                if let Some(guard) = st.guards[b][i] {
                    mask_uses(st, guard, &mut support, |v| read(v, Observation::Other));
                }
                let operands = ir::operand_reads(p, inst);
                for &(reg, value) in &inst.reads {
                    if st.guards[b][i].is_none() && matches!(reg, Reg::V(_))
                        && inst.write(reg).is_some() && !operands.contains(&reg)
                    {
                        continue;
                    }
                    let how = if zero_test(inst, value) { Observation::ZeroTest } else { Observation::Other };
                    read(value, how);
                }
            }
        }
        this
    }

    fn observed(&self, value: Value) -> Observation {
        let mut observation = Observation::None;
        let mut pending = vec![value];
        let mut seen = HashSet::new();
        while let Some(value) = pending.pop() {
            if !seen.insert(value) { continue; }
            if let Some(&read) = self.reads.get(&value) { observation = observation.max(read); }
            if let Some(joins) = self.joins.get(&value) { pending.extend(joins); }
        }
        observation
    }
}

fn word_with_constant(inst: &Inst, op: &str, literal: u32) -> Option<Value> {
    if inst.name() != op { return None; }
    let [a, b] = unmodified(inst)?.src.as_slice() else { return None };
    [(*a, *b), (*b, *a)].into_iter().find_map(|(k, word)| {
        if constant(k) == Some(literal) { read_word(inst, word) } else { None }
    })
}

fn zero_test(inst: &Inst, value: Value) -> bool {
    ["v_cmp_eq_u32", "v_cmp_ne_u32"].into_iter()
        .any(|op| word_with_constant(inst, op, 0) == Some(value))
}

fn is_zero_seed<'a>(
    seed: Word, preheader: usize, def: &impl Fn(Value) -> Option<(usize, usize, &'a Inst)>,
    st: &Structured,
) -> bool {
    let mut seed = seed;
    while let Word::Ssa(v) = seed {
        let Some((b, i, mov)) = def(v) else { return false };
        if b != preheader || st.guards[b][i].is_some() || mov.name() != "v_mov_b32" {
            return false;
        }
        let Some([src]) = unmodified(mov).map(|v| v.src.as_slice()) else { return false };
        seed = if let Some(word) = constant(*src) {
            Word::Constant(word)
        } else if let Some(v) = read_word(mov, *src) {
            Word::Ssa(v)
        } else {
            return false;
        };
    }
    seed == Word::Constant(0)
}

fn local_instruction(inst: &Inst, node: bool) -> bool {
    match inst.machine.encoding {
        Encoding::Ds => matches!(inst.fields, Fields::Ds { gds: false, .. })
            && matches!(inst.name(), "ds_write_b32" | "ds_wrxchg_rtn_b32"),
        Encoding::Global => inst.name().starts_with("global_load_dword"),
        Encoding::Mimg => node,
        Encoding::Sopp => inst.name() == "s_branch" || inst.name().starts_with("s_cbranch_"),
        Encoding::Sop1 => matches!(inst.name(), "s_mov_b32" | "s_brev_b32"),
        Encoding::Sop2 => true,
        Encoding::Sopk => inst.name().starts_with("s_cmpk_"),
        Encoding::Sopc => inst.name().starts_with("s_cmp_"),
        Encoding::Vop1 | Encoding::Vop2 | Encoding::Vopc | Encoding::Vop3 => {
            inst.name().starts_with("v_") && !inst.name().contains("lane")
        }
        _ => false,
    }
}
