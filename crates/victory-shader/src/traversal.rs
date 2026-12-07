//! SSA boundaries of loops containing BVH node tests. An inlined BLAS walk
//! can be nested inside a TLAS walk, and the same opcode is used for both.
//! Keep the enclosing loops and the actual edges leaving each loop so the
//! trace inputs and results can be checked at the right level.
//!
//! These are candidates for a rewrite. In particular, a distance comparison
//! says nothing on its own about which hits the shader accepts, and LDS
//! accesses need a separate proof that their storage belongs to the walk.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use crate::gfx10::{Fields, Operand, Valu};
use crate::ir::{self, Inst, Program, Reg, Value};
use crate::resource::{Resources, Site};
use crate::structure::{Atom, Bool, LaneExit, Meets, Structured};

pub(crate) mod visibility;
#[cfg(all(windows, feature = "host"))]
pub(crate) mod probe;
#[cfg(all(windows, feature = "host"))]
pub(crate) mod surface;

/// Operands in node-test instruction order. The ray can be in instance
/// space and its extent can already be shortened by an earlier hit.
#[derive(Debug)]
pub(crate) struct NodeTest {
    pub pointer: Value,
    pub pointer_high: Option<Value>,
    pub extent: Value,
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub inverse: [Value; 3],
}

impl NodeTest {
    pub fn decode(inst: &Inst) -> Result<Self, &'static str> {
        let Fields::Image { addr, a16, d16, tfe, lwe, dmask, .. } = &inst.fields else {
            return Err("a ray-tracing node test's operands");
        };
        if *a16 || *d16 || *tfe || *lwe || *dmask != 0xf {
            return Err("a ray-tracing node test with 16-bit operands or a partial result");
        }
        let pointer_words = if inst.name() == "image_bvh64_intersect_ray" { 2 } else { 1 };
        let mut values = Vec::with_capacity(pointer_words + 10);
        for &operand in addr {
            let Operand::Vector { reg, dwords } = operand else {
                return Err("a ray-tracing node test's operands");
            };
            for r in reg..reg + u16::from(dwords) {
                values.push(inst.read(Reg::V(r)).ok_or("an unread operand")?);
            }
        }
        let [extent, x, y, z, dx, dy, dz, ix, iy, iz] = values
            .get(pointer_words..)
            .ok_or("a ray-tracing node test's operands")?
        else {
            return Err("a ray-tracing node test's operands");
        };
        Ok(Self {
            pointer: values[0],
            pointer_high: (pointer_words == 2).then(|| values[1]),
            extent: *extent,
            origin: [*x, *y, *z],
            direction: [*dx, *dy, *dz],
            inverse: [*ix, *iy, *iz],
        })
    }
}

/// A natural loop containing at least one tracked node test.
#[derive(Debug)]
pub struct Region {
    pub header: usize,
    pub blocks: Vec<usize>,
    /// External predecessor edges and edges that leave the body, as (from, to).
    pub entries: Vec<(usize, usize)>,
    pub exits: Vec<(usize, usize)>,
    pub nodes: Vec<Site>,
    /// Boundary values in the per-lane program, including dependencies of
    /// branches, guards and mask joins. A fully overwritten VGPR needs no
    /// incoming word unless the instruction also reads it as an operand.
    pub live_in: BTreeSet<Value>,
    pub live_out: BTreeSet<Value>,
    /// DS accesses to memory, including exchanges that return the old word.
    pub lds: Vec<Site>,
    pub samples: Vec<Site>,
    pub intervals: Vec<TriangleInterval>,
    pub hit_reductions: Vec<HitReduction>,
}

/// SSA evidence for the half-open triangle interval reused by several
/// walks. A later pass must prove how the compares control the hit and
/// where the ray limits originate before replacing the walk.
#[derive(Debug, PartialEq, Eq)]
pub struct TriangleInterval {
    pub node: Site,
    pub distance: Value,
    pub minimum: Word,
    pub maximum: Value,
    pub lower_check: BoundCheck,
    pub upper_check: BoundCheck,
    /// Selection between the triangle distance and previous extent, using
    /// the lane's clip and facing predicates.
    pub update: Option<ExtentUpdate>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Word {
    Ssa(Value),
    Constant(u32),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BoundCheck {
    pub site: Site,
    /// True if the compare sets its mask for the inside of the interval.
    pub accepts: bool,
}

#[derive(Debug, PartialEq, Eq)]
pub struct ExtentUpdate {
    pub site: Site,
    pub extent: Value,
    pub cull: Option<FacingCull>,
    /// Other words selected by the same predicate under the same lane guard.
    pub payloads: Vec<HitSelect>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HitSelect {
    pub site: Site,
    pub value: Value,
    pub previous: Word,
    pub candidate: Word,
}

/// A word escaping the walk that follows only joins and proved hit selects
/// back to a single initial value. This identifies the original payload
/// expression, which can still depend on the visit order or node layout.
#[derive(Debug, PartialEq, Eq)]
pub struct HitReduction {
    pub output: Value,
    pub initial: Word,
    pub writes: Vec<HitSelect>,
}

/// A signed field whose product with the signed high word of the triangle
/// denominator must be nonnegative for the hit to count.
#[derive(Debug, PartialEq, Eq)]
pub struct FacingCull {
    pub word: Value,
    pub shift: u32,
    pub width: u32,
}

/// Reports loops by header in block order, including outer loops that
/// contain the same node test as a nested loop. A loop's members are the
/// header and the blocks that can reach a back edge within the loop. Code on
/// an exit arm with no route back is outside this boundary.
pub fn regions(p: &Program, st: &Structured, res: &Resources) -> Vec<Region> {
    if res.bvh.is_empty() || p.blocks.is_empty() {
        return Vec::new();
    }
    let order = ir::reverse_postorder(&p.blocks);
    let mut index = vec![usize::MAX; p.blocks.len()];
    for (i, &b) in order.iter().enumerate() {
        index[b] = i;
    }
    let idom = ir::idoms(&p.blocks, &order, &index);
    let mut loops = BTreeMap::<usize, BTreeSet<usize>>::new();
    for &latch in &order {
        for h in p.blocks[latch].exit.successors() {
            if index[h] > index[latch] {
                continue;
            }
            let mut dom = latch;
            while index[dom] > index[h] {
                dom = idom[dom];
            }
            if dom != h {
                continue;
            }
            let body = loops.entry(h).or_insert_with(|| BTreeSet::from([h]));
            let mut work = vec![latch];
            while let Some(b) = work.pop() {
                if index[b] != usize::MAX && body.insert(b) {
                    work.extend(p.blocks[b].preds.iter().copied());
                }
            }
        }
    }

    let mut defs = HashMap::new();
    let mut uses = HashMap::<Value, BTreeSet<(usize, usize)>>::new();
    let mut reads = vec![BTreeSet::new(); p.blocks.len()];
    let mut support = HashMap::<Bool, Vec<Atom>>::new();
    let mut def_sites = HashMap::new();
    let mut phi_sites = HashMap::new();
    for &b in &order {
        let block = &p.blocks[b];
        let mut use_at = |v, from| {
            uses.entry(v).or_default().insert((from, b));
            reads[b].insert(v);
        };
        for (i, phi) in block.phis.iter().enumerate() {
            defs.insert(phi.value, b);
            phi_sites.insert(phi.value, (b, i));
            for (edge, (&value, &pred)) in phi.args.iter().zip(&block.preds).enumerate() {
                if index[pred] == usize::MAX {
                    continue;
                }
                use_at(value, pred);
                if let Some(bits) = st.phi_masks.get(&phi.value) {
                    mask_uses(st, bits[edge], &mut support, |v| use_at(v, pred));
                }
            }
        }
        if let LaneExit::Branch { when, .. } = st.exits[b] {
            mask_uses(st, when, &mut support, |v| use_at(v, b));
        }
        for (i, inst) in block.insts.iter().enumerate() {
            if let Some(guard) = st.guards[b][i] {
                mask_uses(st, guard, &mut support, |v| use_at(v, b));
            }
            let guarded = st.guards[b][i].is_some();
            let operands = (!guarded && inst.writes.iter().any(|(r, _)| matches!(r, Reg::V(_))))
                .then(|| ir::operand_reads(p, inst));
            for &(reg, v) in &inst.reads {
                if let Some(operands) = &operands
                    && matches!(reg, Reg::V(_)) && inst.write(reg).is_some()
                    && !operands.contains(&reg)
                {
                    continue;
                }
                use_at(v, b);
            }
            for &(_, v) in &inst.writes {
                defs.insert(v, b);
                def_sites.insert(v, (b, i));
            }
        }
    }

    let origins = PhiOrigins { p, st, index: &index, sites: &phi_sites };
    loops.into_iter().filter_map(|(header, body)| {
        let nodes: Vec<_> = res.bvh.iter().map(|&(site, _)| site)
            .filter(|(b, _)| body.contains(b)).collect();
        if nodes.is_empty() {
            return None;
        }
        let mut entries = Vec::new();
        let mut exits = Vec::new();
        let mut lds = Vec::new();
        let mut samples = Vec::new();
        for &b in &body {
            let block = &p.blocks[b];
            entries.extend(block.preds.iter()
                .filter(|&&pred| index[pred] != usize::MAX && !body.contains(&pred))
                .map(|&pred| (pred, b)));
            exits.extend(block.exit.successors().into_iter()
                .filter(|succ| !body.contains(succ)).map(|succ| (b, succ)));
            for (i, inst) in block.insts.iter().enumerate() {
                let name = inst.name();
                if matches!(inst.fields, Fields::Ds { gds: false, .. })
                    && !name.starts_with("ds_swizzle") && !name.contains("permute")
                {
                    lds.push((b, i));
                }
                if name.starts_with("image_sample") || name.starts_with("image_gather") {
                    samples.push((b, i));
                }
            }
        }
        let mut live_in = BTreeSet::new();
        let mut live_out = BTreeSet::new();
        for &b in &body {
            live_in.extend(reads[b].iter().copied()
                .filter(|v| defs.get(v).is_none_or(|d| !body.contains(d))));
            let block = &p.blocks[b];
            let written = block.phis.iter().map(|p| p.value)
                .chain(block.insts.iter().flat_map(|i| i.writes.iter().map(|&(_, v)| v)));
            for value in written {
                if uses.get(&value).is_some_and(|edges| edges.iter()
                    .any(|(from, to)| !body.contains(from) || !body.contains(to)))
                {
                    live_out.insert(value);
                }
            }
        }
        let intervals = intervals(p, st, &body, &nodes, &def_sites, &origins);
        let hit_reductions = hit_reductions(p, st, &body, &live_out, &intervals, &defs, &phi_sites);
        Some(Region {
            header, blocks: body.into_iter().collect(), entries, exits, nodes,
            live_in, live_out, lds, samples, intervals, hit_reductions,
        })
    }).collect()
}

fn mask_uses(
    st: &Structured,
    bits: Bool,
    support: &mut HashMap<Bool, Vec<Atom>>,
    mut add: impl FnMut(Value),
) {
    for &atom in support.entry(bits).or_insert_with(|| st.bools.support(bits)).iter() {
        match atom {
            Atom::Lane(v) | Atom::Uniform(v) | Atom::Phi(v) | Atom::Quad(v) => add(v),
            Atom::Opaque(v) => {
                add(v);
                if let Some(&high) = st.highs.get(&v) {
                    add(high);
                }
            }
            Atom::Constant(_) => {}
        }
    }
}

struct PhiOrigins<'a> {
    p: &'a Program,
    st: &'a Structured,
    index: &'a [usize],
    sites: &'a HashMap<Value, Site>,
}

impl PhiOrigins<'_> {
    /// The one incoming word visible to the instruction's active lanes.
    /// The loop uses the output VGPRs for child pointers on box paths and
    /// for the original hit tuple on triangle paths. Only constrain a join
    /// with the later guard if every route from the join to the use stays
    /// in the same iteration.
    fn at(&self, value: Value, (at, inst): Site) -> Option<Value> {
        let Some(&(join, phi)) = self.sites.get(&value) else { return Some(value) };
        let block = &self.p.blocks[join];
        let preds = |b: usize| self.p.blocks[b].preds.iter().copied()
            .filter(|&pred| self.index[pred] != usize::MAX);
        if !self.st.wide.is_empty()
            || preds(join).any(|pred| self.index[pred] >= self.index[join])
        {
            return None;
        }
        let mut work = vec![at];
        let mut seen = HashSet::new();
        while let Some(b) = work.pop() {
            if b == join || !seen.insert(b) {
                continue;
            }
            if self.index[b] <= self.index[join]
                || preds(b).any(|pred| self.index[pred] >= self.index[b])
            {
                return None;
            }
            work.extend(preds(b));
        }
        let mut result = None;
        let mut meets = Meets::default();
        for (&pred, &arg) in block.preds.iter().zip(&block.phis[phi].args) {
            if self.index[pred] == usize::MAX {
                continue;
            }
            let edge = match self.st.exits[pred] {
                LaneExit::Branch { when, taken, not_taken } if taken != not_taken => {
                    if taken != join && not_taken != join {
                        continue;
                    }
                    (when, taken == join)
                }
                LaneExit::Jump(to) if to != join => continue,
                LaneExit::End | LaneExit::Indirect => continue,
                _ => (Bool::TRUE, true),
            };
            let context = [
                edge, (self.st.reach[pred], true), (self.st.reach[at], true),
                (self.st.guards[at][inst].unwrap_or(Bool::TRUE), true),
            ];
            if self.st.bools.meet_seen(&context, &mut meets) {
                if result.is_some_and(|previous| previous != arg) {
                    return None;
                }
                result = Some(arg);
            }
        }
        result
    }
}

fn intervals(
    p: &Program,
    st: &Structured,
    body: &BTreeSet<usize>,
    nodes: &[Site],
    def_sites: &HashMap<Value, Site>,
    origins: &PhiOrigins<'_>,
) -> Vec<TriangleInterval> {
    let node_outputs: HashMap<_, _> = nodes.iter().filter_map(|&(b, i)| {
        let inst = &p.blocks[b].insts[i];
        let ray = NodeTest::decode(inst).ok()?;
        let Fields::Image { data: Operand::Vector { reg, .. }, .. } = inst.fields else {
            return None;
        };
        Some((inst.write(Reg::V(reg))?, ((b, i), inst.write(Reg::V(reg + 1))?, ray.extent)))
    }).collect();
    let inst = |(b, i): Site| &p.blocks[b].insts[i];
    let mut lower = BTreeMap::<Value, Vec<(Word, BoundCheck)>>::new();
    let mut upper = BTreeMap::<(Value, Value), Vec<BoundCheck>>::new();
    for &b in body {
        for (i, cmp) in p.blocks[b].insts.iter().enumerate() {
            let Some(v) = unmodified(cmp) else { continue };
            let [a, b_op] = v.src.as_slice() else { continue };
            let (lt, first, second) = match cmp.name() {
                "v_cmp_lt_f32" | "v_cmpx_lt_f32" => (true, *a, *b_op),
                "v_cmp_gt_f32" | "v_cmpx_gt_f32" => (true, *b_op, *a),
                "v_cmp_ge_f32" | "v_cmpx_ge_f32" => (false, *a, *b_op),
                "v_cmp_le_f32" | "v_cmpx_le_f32" => (false, *b_op, *a),
                _ => continue,
            };
            let Some(distance) = read_word(cmp, first) else { continue };
            let site = (b, i);
            let limit = if let Some(v) = read_word(cmp, second) {
                upper.entry((distance, v)).or_default().push(BoundCheck { site, accepts: lt });
                Word::Ssa(v)
            } else if let Some(v) = constant(second) {
                Word::Constant(v)
            } else {
                continue;
            };
            if def_sites.contains_key(&distance) {
                lower.entry(distance).or_default().push((limit, BoundCheck { site, accepts: !lt }));
            }
        }
    }
    let mut result = Vec::new();
    for (distance, lower) in lower {
        let Some(&site) = def_sites.get(&distance) else { continue };
        let product = inst(site);
        if !body.contains(&site.0) || !matches!(product.name(), "v_mul_f32" | "v_mul_legacy_f32") {
            continue;
        }
        let Some([a, b]) = sources(product) else { continue };
        for (num, inv) in [(a, b), (b, a)] {
            let Some(num) = origins.at(num, site) else { continue };
            let Some(&(node, denominator, maximum)) = node_outputs.get(&num) else { continue };
            let Some(&reciprocal) = def_sites.get(&inv) else { continue };
            if !body.contains(&reciprocal.0) || inst(reciprocal).name() != "v_rcp_f32" {
                continue;
            }
            let Some([divisor]) = sources(inst(reciprocal)) else { continue };
            if origins.at(divisor, reciprocal) != Some(denominator) {
                continue;
            }
            let Some(upper) = upper.get(&(distance, maximum)) else { continue };
            for &(minimum, lower_check) in &lower {
                if minimum == Word::Ssa(maximum) {
                    continue;
                }
                for &upper_check in upper {
                    let mut clip = TriangleInterval {
                        node, distance, minimum, maximum, lower_check, upper_check, update: None,
                    };
                    clip.update = extent_update(p, st, &clip, divisor, def_sites);
                    result.push(clip);
                }
            }
        }
    }
    result
}

fn extent_update(
    p: &Program,
    st: &Structured,
    clip: &TriangleInterval,
    denominator: Value,
    defs: &HashMap<Value, Site>,
) -> Option<ExtentUpdate> {
    let (b, lower) = clip.lower_check.site;
    let (above_block, upper) = clip.upper_check.site;
    if b != above_block {
        return None;
    }
    let insts = &p.blocks[b].insts;
    let cmp = |i| -> Option<Bool> {
        let compare: &Inst = &insts[i];
        let Fields::Valu(v) = &compare.fields else { return None };
        mask_bits(st, compare, v.dst?, Inst::write)
    };
    let bounds = [(cmp(lower)?, !clip.lower_check.accepts), (cmp(upper)?, !clip.upper_check.accepts)];
    let mut meets = Meets::default();
    for (i, inst) in insts.iter().enumerate().skip(lower.max(upper) + 1) {
        if inst.name() != "v_cndmask_b32" {
            continue;
        }
        let Some(v) = unmodified(inst) else { continue };
        let [hit, miss, mask] = v.src.as_slice() else { continue };
        let (Some(hit), Some(miss)) = (read_word(inst, *hit), read_word(inst, *miss)) else {
            continue;
        };
        let rejects_when = match (hit, miss) {
            (a, b) if a == clip.distance && b == clip.maximum => true,
            (a, b) if a == clip.maximum && b == clip.distance => false,
            _ => continue,
        };
        let Some(reject) = mask_bits(st, inst, *mask, Inst::read) else { continue };
        let Some(Operand::Vector { reg, dwords: 1 }) = v.dst else { continue };
        let Some(extent) = inst.write(Reg::V(reg)) else { continue };
        let context = [(st.reach[b], true), (st.guards[b][i].unwrap_or(Bool::TRUE), true)];
        if !st.bools.meet_seen(&context, &mut meets) {
            continue;
        }
        let mut tests = context.to_vec();
        let is_union = |terms: &[(Bool, bool)], tests: &mut Vec<(Bool, bool)>, meets: &mut Meets| {
            tests.truncate(context.len());
            tests.push((reject, !rejects_when));
            for &term in terms {
                tests.push(term);
                if st.bools.meet_seen(tests, meets) {
                    return false;
                }
                tests.pop();
            }
            tests[context.len()] = (reject, rejects_when);
            tests.extend(terms.iter().map(|&(term, rejects)| (term, !rejects)));
            !st.bools.meet_seen(tests, meets)
        };
        let cull = if is_union(&bounds, &mut tests, &mut meets) {
            None
        } else {
            let Some(cull) = insts[..i].iter().enumerate().find_map(|(c, compare)| {
                let (cull, rejects) = facing_cull(p, b, compare, denominator, defs)?;
                let facing = cmp(c)?;
                is_union(&[bounds[0], bounds[1], (facing, rejects)], &mut tests, &mut meets)
                    .then_some(cull)
            }) else { continue };
            Some(cull)
        };
        let payloads = insts.iter().enumerate().filter_map(|(j, payload)| {
            if j == i || payload.name() != "v_cndmask_b32" || st.guards[b][j] != st.guards[b][i] {
                return None;
            }
            let v = unmodified(payload)?;
            let [a, z, mask] = v.src.as_slice() else { return None };
            if mask_bits(st, payload, *mask, Inst::read)? != reject {
                return None;
            }
            let (candidate, previous) = if rejects_when { (*a, *z) } else { (*z, *a) };
            let Operand::Vector { reg, dwords: 1 } = v.dst? else { return None };
            let word = |op| read_word(payload, op).map(Word::Ssa).or_else(|| constant(op).map(Word::Constant));
            Some(HitSelect {
                site: (b, j), value: payload.write(Reg::V(reg))?,
                previous: word(previous)?, candidate: word(candidate)?,
            })
        }).collect();
        return Some(ExtentUpdate { site: (b, i), extent, cull, payloads });
    }
    None
}

fn hit_reductions(
    p: &Program,
    st: &Structured,
    body: &BTreeSet<usize>,
    live_out: &BTreeSet<Value>,
    intervals: &[TriangleInterval],
    defs: &HashMap<Value, usize>,
    phis: &HashMap<Value, Site>,
) -> Vec<HitReduction> {
    let mut selections = HashMap::<_, Option<_>>::new();
    for interval in intervals {
        let Some(update) = &interval.update else { continue };
        let extent = HitSelect {
            site: update.site, value: update.extent,
            previous: Word::Ssa(interval.maximum), candidate: Word::Ssa(interval.distance),
        };
        for &selection in std::iter::once(&extent).chain(&update.payloads) {
            let (block, i) = selection.site;
            if st.guards[block][i].is_some() {
                let inst = &p.blocks[block].insts[i];
                let Some(&(reg, _)) = inst.writes.iter().find(|&&(_, v)| v == selection.value) else {
                    continue;
                };
                if inst.read(reg).map(Word::Ssa) != Some(selection.previous) {
                    continue;
                }
            }
            selections.entry(selection.value).and_modify(|previous| {
                if *previous != Some(selection) {
                    *previous = None;
                }
            }).or_insert(Some(selection));
        }
    }
    if selections.is_empty() {
        return Vec::new();
    }
    live_out.iter().filter_map(|&output| {
        let mut work = vec![Word::Ssa(output)];
        let mut seen = HashSet::new();
        let mut initial = None;
        let mut writes = Vec::new();
        while let Some(word) = work.pop() {
            if let Word::Ssa(value) = word
                && defs.get(&value).is_some_and(|b| body.contains(b))
            {
                if !seen.insert(value) {
                    continue;
                }
                if let Some(&Some(select)) = selections.get(&value) {
                    work.push(select.previous);
                    writes.push(select);
                } else {
                    let &(b, i) = phis.get(&value)?;
                    work.extend(p.blocks[b].phis[i].args.iter().copied().map(Word::Ssa));
                }
            } else if initial.replace(word).is_some_and(|old| old != word) {
                return None;
            }
        }
        writes.sort_unstable_by_key(|select| select.site);
        (!writes.is_empty()).then_some(HitReduction { output, initial: initial?, writes })
    }).collect()
}

fn facing_cull(
    p: &Program,
    block: usize,
    cmp: &Inst,
    denominator: Value,
    defs: &HashMap<Value, Site>,
) -> Option<(FacingCull, bool)> {
    let [a, b] = unmodified(cmp)?.src.as_slice() else { return None };
    let (product, rejects) = match cmp.name() {
        "v_cmp_lt_i32" if constant(*b) == Some(0) => (read_word(cmp, *a)?, true),
        "v_cmp_gt_i32" if constant(*a) == Some(0) => (read_word(cmp, *b)?, true),
        "v_cmp_ge_i32" if constant(*b) == Some(0) => (read_word(cmp, *a)?, false),
        "v_cmp_le_i32" if constant(*a) == Some(0) => (read_word(cmp, *b)?, false),
        "v_cmp_gt_i32" if constant(*b) == Some(u32::MAX) => (read_word(cmp, *a)?, false),
        "v_cmp_lt_i32" if constant(*a) == Some(u32::MAX) => (read_word(cmp, *b)?, false),
        _ => return None,
    };
    let def = |value| {
        let &(b, i) = defs.get(&value)?;
        (b == block).then(|| &p.blocks[b].insts[i])
    };
    let mul = def(product)?;
    let Fields::Valu(v) = &mul.fields else { return None };
    let [a, b] = v.src.as_slice() else { return None };
    let sdwa = v.sdwa?;
    if mul.name() != "v_mul_i32_i24" || v.neg != 0 || v.abs != 0 || v.clamp
        || v.omod != 0 || sdwa.dst_sel != 6
    {
        return None;
    }
    let [a, b] = [read_word(mul, *a)?, read_word(mul, *b)?];
    let field = match (sdwa.src_sel, sdwa.sext) {
        ([5, 6], 1) if a == denominator => b,
        ([6, 5], 2) if b == denominator => a,
        _ => return None,
    };
    let extract = def(field)?;
    let [word, shift, width] = unmodified(extract)?.src.as_slice() else { return None };
    let (shift, width) = (constant(*shift)?, constant(*width)?);
    // The factor fits in the multiply's 24-bit operand and the largest
    // possible product with a signed 16-bit word fits in signed 32 bits.
    if extract.name() != "v_bfe_i32" || !(1..=16).contains(&width) || shift > 32 - width {
        return None;
    }
    Some((FacingCull { word: read_word(extract, *word)?, shift, width }, rejects))
}

fn mask_bits(
    st: &Structured, inst: &Inst, operand: Operand, word: fn(&Inst, Reg) -> Option<Value>,
) -> Option<Bool> {
    let Operand::Scalar { code, dwords } = operand else { return None };
    let low = word(inst, Reg::S(code))?;
    let high = if dwords == 2 { Some(word(inst, Reg::S(code + 1))?) } else { None };
    st.mask_bits(low, high)
}

/// Unmodified scalar or vector dwords, in operand order (excluding old
/// destination and EXEC uses that `Inst::reads` also carries).
fn sources<const N: usize>(inst: &Inst) -> Option<[Value; N]> {
    let v = unmodified(inst)?;
    if v.src.len() != N {
        return None;
    }
    let mut values = [Value(0); N];
    for (&src, value) in v.src.iter().zip(&mut values) {
        *value = read_word(inst, src)?;
    }
    Some(values)
}

fn unmodified(inst: &Inst) -> Option<&Valu> {
    let Fields::Valu(v) = &inst.fields else { return None };
    (v.neg == 0 && v.abs == 0 && v.opsel == 0 && !v.clamp && v.omod == 0
        && v.sdwa.is_none() && v.dpp.is_none()).then_some(v)
}

fn read_word(inst: &Inst, src: Operand) -> Option<Value> {
    let reg = match src {
        Operand::Vector { reg, dwords: 1 } => Reg::V(reg),
        Operand::Scalar { code, dwords: 1 } => Reg::S(code),
        _ => return None,
    };
    inst.read(reg)
}

fn constant(src: Operand) -> Option<u32> {
    match src {
        Operand::Const(code) => crate::resource::inline(code),
        Operand::Literal(word) => Some(word),
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{resource::BvhNodes, structure};

    fn nested_walk(clip: &[u32]) -> (Program, Structured, Resources) {
        let bvh = |dest: u32| {
            // BVH64 v[dest:dest+3], [v1 .. v12], s[4:7].
            [0xf19c_9f07, 0x0001_0001 | dest << 8, 0x0504_0302, 0x0908_0706, 0x000c_0b0a]
        };
        let mut code = vec![
            0x7e2c_0280, // v_mov_b32 v22, 0
            0xbf82_0000, // s_branch outer
        ];
        let outer = code.len();
        code.extend(bvh(13));
        code.extend([
            0xbf06_8000, // s_cmp_eq_u32 s0, 0
            0xbf85_0000, // s_cbranch_scc1 exit (patched below)
        ]);
        let early_exit = code.len() - 1;
        let inner = code.len();
        code.extend(bvh(17));
        code.extend([
            0x7e00_5400 | (21 << 17) | (256 + 18), // v_rcp_f32 v21, v18
            0x0e00_0000 | (22 << 17) | (17 << 9) | (256 + 21), // v_mul_legacy_f32 v22, v21, v17
        ]);
        code.extend_from_slice(clip);
        code.push(0xbf87_0000); // s_cbranch_vccnz inner
        let inner_latch = code.len() - 1;
        code.extend([
            0xbf06_8001, // s_cmp_eq_u32 s1, 0
            0xbf85_0000, // s_cbranch_scc1 outer
        ]);
        let outer_latch = code.len() - 1;
        let exit = code.len();
        code.extend([
            0x7e30_0316, // v_mov_b32 v24, v22
            0xbf81_0000, // s_endpgm
        ]);
        for (from, to) in [(early_exit, exit), (inner_latch, inner), (outer_latch, outer)] {
            code[from] |= u32::from((to as i16 - from as i16 - 1) as u16);
        }
        let bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
        let p = ir::build(&bytes, false, 25).unwrap();
        let st = structure::structure(&p).unwrap();
        let mut res = Resources::default();
        for (b, block) in p.blocks.iter().enumerate() {
            for (i, inst) in block.insts.iter().enumerate() {
                if inst.name() == "image_bvh64_intersect_ray" {
                    res.bvh.push(((b, i), BvhNodes::Resource));
                }
            }
        }
        (p, st, res)
    }

    fn rejection_clip(upper_operand: u32, combine: u32) -> [u32; 5] {
        [
            0x7c00_0000 | (1 << 17) | (23 << 9) | (256 + 22), // v_cmp_lt_f32 vcc_lo, v22, v23
            0xbe82_036a, // s_mov_b32 s2, vcc_lo
            0x7c00_0000 | (6 << 17) | (upper_operand << 9) | (256 + 22), // v_cmp_ge_f32
            combine,
            0x0200_0000 | (24 << 17) | (3 << 9) | (256 + 22), // v_cndmask_b32 v24, v22, v3, vcc_lo
        ]
    }

    #[test]
    fn nested_node_loops_keep_phi_edges_and_both_boundaries() {
        let (p, st, res) = nested_walk(&rejection_clip(3, 0x886a_6a02)); // s_or_b32
        let loops = regions(&p, &st, &res);
        let [outer, inner] = loops.as_slice() else { panic!("expected two loops") };
        assert_eq!(outer.nodes.len(), 2);
        assert_eq!(inner.nodes.len(), 1);
        assert_eq!(outer.entries.len(), 1);
        assert_eq!(inner.entries.len(), 1);
        assert_eq!(outer.exits.len(), 2);
        assert_eq!(outer.exits[0].1, outer.exits[1].1);
        assert_eq!(inner.exits.len(), 1);
        assert!(outer.blocks.contains(&inner.exits[0].1));
        assert!(!inner.blocks.contains(&inner.exits[0].1));
        assert_eq!(inner.intervals.len(), 1);
        assert_eq!(outer.intervals, inner.intervals);
        let interval = &inner.intervals[0];
        assert!(interval.update.as_ref().is_some_and(|update| update.cull.is_none()));
        let Word::Ssa(minimum) = interval.minimum else { panic!("expected SSA lower limit") };
        assert!(inner.live_in.contains(&minimum));
        assert!(inner.live_in.contains(&interval.maximum));
        assert!(inner.live_out.contains(&interval.distance));
        let exit = &p.blocks[outer.exits[0].1];
        let joined = exit.phis.iter().find(|phi| phi.reg == Reg::V(22)).unwrap();
        assert!(joined.args.iter().all(|arg| outer.live_out.contains(arg)));
        assert!(!outer.live_out.contains(&joined.value));
    }

    #[test]
    fn a_comparison_to_a_different_value_is_not_the_node_extent() {
        let (p, st, res) = nested_walk(&rejection_clip(4, 0x886a_6a02));
        assert!(regions(&p, &st, &res).iter().all(|r| r.intervals.is_empty()));
    }

    #[test]
    fn the_extent_selection_must_reject_either_out_of_bounds_case() {
        let (p, st, res) = nested_walk(&rejection_clip(3, 0x876a_6a02)); // s_and_b32
        let regions = regions(&p, &st, &res);
        assert!(regions.iter().all(|r| r.intervals.len() == 1 && r.intervals[0].update.is_none()));
    }

    #[test]
    fn a_hit_word_reduces_with_the_extent_through_the_loop_join() {
        for same_predicate in [true, false] {
            let mut code = vec![
                0x7e30_0280, // v_mov_b32 v24, 0 (miss word)
                0xbf82_0000, // s_branch walk
            ];
            let header = code.len();
            code.extend([
                // BVH64 v[13:16], [v1 .. v12], s[4:7].
                0xf19c_9f07, 0x0001_0d01, 0x0504_0302, 0x0908_0706, 0x000c_0b0a,
                0x7e00_5400 | (21 << 17) | (256 + 14), // v_rcp_f32 v21, v14
                0x0e00_0000 | (22 << 17) | (13 << 9) | (256 + 21), // v_mul_legacy_f32 v22, v21, v13
            ]);
            let mut clip = rejection_clip(3, 0x886a_6a02);
            clip[4] = 0x0200_0000 | (3 << 17) | (3 << 9) | (256 + 22); // update v3
            code.extend(&clip[..3]);
            let payload = 0x0200_0000 | (24 << 17) | (24 << 9) | 129; // v24, 1, v24, vcc_lo
            if same_predicate {
                code.extend([clip[3], payload]);
            } else {
                code.extend([payload, clip[3]]);
            }
            code.extend([
                clip[4],
                0xbf06_8003, // s_cmp_eq_u32 s3, 0
                0xbf85_0000, // s_cbranch_scc1 walk
            ]);
            let latch = code.len() - 1;
            code[latch] |= u32::from((header as i16 - latch as i16 - 1) as u16);
            code.extend([
                0x7e32_0318, // v_mov_b32 v25, v24 (observe the hit word)
                0x7e34_0303, // v_mov_b32 v26, v3 (observe the extent)
                0xbf81_0000, // s_endpgm
            ]);
            let bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
            let p = ir::build(&bytes, false, 27).unwrap();
            let st = structure::structure(&p).unwrap();
            let (block, i) = p.blocks.iter().enumerate().find_map(|(b, block)| {
                block.insts.iter().position(|i| i.name() == "image_bvh64_intersect_ray")
                    .map(|i| (b, i))
            }).unwrap();
            let mut res = Resources::default();
            res.bvh.push(((block, i), BvhNodes::Resource));
            let loops = regions(&p, &st, &res);
            let [walk] = loops.as_slice() else { panic!("expected one loop") };
            let [interval] = walk.intervals.as_slice() else { panic!("expected one interval") };
            let update = interval.update.as_ref().unwrap();
            assert_eq!(update.payloads.len(), usize::from(same_predicate));
            assert_eq!(walk.hit_reductions.len(), 1 + usize::from(same_predicate));
            assert!(walk.hit_reductions.iter().any(|word| word.writes[0].value == update.extent));
            if same_predicate {
                assert_eq!(update.payloads[0].candidate, Word::Constant(1));
                assert!(walk.hit_reductions.iter().any(|word| word.writes == update.payloads));
            }
        }
    }

    #[test]
    fn recognises_the_in_range_mask_with_a_signed_cull_field() {
        let clip = [
            0x7c00_0000 | (3 << 17) | (22 << 9) | 128, // v_cmp_le_f32 vcc_lo, 0, v22
            0xbe82_036a, // s_mov_b32 s2, vcc_lo
            0xd549_0018, (131 << 18) | (130 << 9) | (256 + 23), // v_bfe_i32 v24, v23, 2, 3
            (9 << 25) | (24 << 17) | (24 << 9) | 0xf9, // v_mul_i32_i24 v24, sext(v18), v24
            (6 << 24) | (1 << 19) | (5 << 16) | (6 << 8) | 18, // src0_sel:WORD_1
            0x7c00_0000 | (0x81 << 17) | (24 << 9) | 193, // v_cmp_lt_i32 vcc_lo, -1, v24
            0x8702_6a02, // s_and_b32 s2, s2, vcc_lo
            0x7c00_0000 | (1 << 17) | (3 << 9) | (256 + 22), // v_cmp_lt_f32 vcc_lo, v22, v3
            0x876a_6a02, // s_and_b32 vcc_lo, s2, vcc_lo
            0x0200_0000 | (24 << 17) | (22 << 9) | (256 + 3), // v_cndmask_b32 v24, v3, v22, vcc_lo
        ];
        let (p, st, res) = nested_walk(&clip);
        let regions = regions(&p, &st, &res);
        let interval = &regions[1].intervals[0];
        assert_eq!(interval.minimum, Word::Constant(0));
        assert!(interval.lower_check.accepts && interval.upper_check.accepts);
        let cull = interval.update.as_ref().unwrap().cull.as_ref().unwrap();
        assert_eq!((cull.shift, cull.width), (2, 3));
        assert!(regions[1].live_in.contains(&cull.word));
    }

    #[test]
    fn a_lane_can_see_only_one_join_operand_under_the_path_that_selected_it() {
        let code = [
            0x7d84_0080_u32, // v_cmp_eq_u32 vcc_lo, 0, v0
            0xbf87_0002, // s_cbranch_vccnz second
            0x7e02_0281, // v_mov_b32 v1, 1
            0xbf82_0001, // s_branch joined
            0x7e02_0282, // second: v_mov_b32 v1, 2
            0x7e04_0301, // joined: v_mov_b32 v2, v1
            0xbf87_0001, // s_cbranch_vccnz end
            0x7e06_0301, // v_mov_b32 v3, v1
            0xbf81_0000, // end: s_endpgm
        ];
        let bytes: Vec<_> = code.into_iter().flat_map(u32::to_le_bytes).collect();
        let p = ir::build(&bytes, false, 4).unwrap();
        let st = structure::structure(&p).unwrap();
        let order = ir::reverse_postorder(&p.blocks);
        let mut index = vec![usize::MAX; p.blocks.len()];
        let mut sites = HashMap::new();
        for (i, b) in order.into_iter().enumerate() {
            index[b] = i;
            sites.extend(p.blocks[b].phis.iter().enumerate().map(|(i, phi)| (phi.value, (b, i))));
        }
        let origins = PhiOrigins { p: &p, st: &st, index: &index, sites: &sites };
        let at_offset = |offset| {
            p.blocks.iter().enumerate().find_map(|(b, block)| {
                block.insts.iter().enumerate().find(|(_, i)| i.machine.offset == offset)
                    .map(|(i, inst)| ((b, i), inst))
            }).unwrap()
        };
        let (both, use_both) = at_offset(20);
        let (only_first, use_first) = at_offset(28);
        let (_, first_def) = at_offset(8);
        assert_eq!(origins.at(use_both.read(Reg::V(1)).unwrap(), both), None);
        assert_eq!(origins.at(use_first.read(Reg::V(1)).unwrap(), only_first), first_def.write(Reg::V(1)));
    }
}
