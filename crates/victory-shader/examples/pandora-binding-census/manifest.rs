//! A read-only binding audit over the same GFX10 SSA and resource provenance
//! used by the translator. This lives with the offline tool so it is outside
//! the runtime translator's source fingerprint.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

use victory_shader::gfx10::{Fields, NULL, Operand};
use victory_shader::ir::{Inst, Program, Reg, Value};
use victory_shader::resource::{Address, CODE, MEMORY, Resources, Role, Site, Source};
use victory_shader::{HwStage, NativeProgram, ResourceType, RootType};

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Class {
    Static,
    Bounded,
    Heap,
    Payload,
    GpuWrite,
    WriterCandidate,
    MemoryDependency,
    Raw,
    Unknown,
    Root,
    Immediate,
    Code,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Bank {
    Srv,
    Uav,
    Cbv,
    Sampler,
}

impl Bank {
    fn from_kind(kind: ResourceType) -> Option<Self> {
        Some(match kind {
            ResourceType::Srv => Self::Srv,
            ResourceType::Uav => Self::Uav,
            ResourceType::Cbv => Self::Cbv,
            ResourceType::Sampler => Self::Sampler,
            ResourceType::Other(_) => return None,
        })
    }

    pub fn bytes(self) -> u32 {
        // The view record is 32 bytes. The separate sampler heap has
        // 16-byte entries, as in the translator's heap-index lowering.
        if self == Self::Sampler { 16 } else { 32 }
    }
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct Binding {
    pub stage: HwStage,
    pub root: u8,
    pub bank: Bank,
    pub byte: u32,
}

#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub enum Mode {
    DescriptorLoad,
    Read,
    Write,
    Atomic,
    Data,
}

#[derive(Clone, Debug)]
pub struct Access {
    pub site: Site,
    pub source: Option<Site>,
    pub class: Class,
    pub mode: Mode,
    pub binding: Option<Binding>,
    pub register: Option<u32>,
    pub address: Option<Address>,
    pub reason: &'static str,
    pub word: Option<u8>,
    pub bound_bytes: Option<u32>,
    pub role: Option<Role>,
}

#[derive(Default)]
pub struct BindingUseManifest {
    pub accesses: Vec<Access>,
}

impl BindingUseManifest {
    fn add(&mut self, location: (Site, Option<Site>), class: Class, mode: Mode, reason: &'static str) -> &mut Access {
        self.accesses.push(Access {
            site: location.0, source: location.1, class, mode, reason,
            binding: None, address: None, register: None, word: None, bound_bytes: None, role: None,
        });
        self.accesses.last_mut().expect("just pushed an access")
    }

    pub fn classes(&self) -> BTreeSet<Class> {
        self.accesses.iter().map(|a| a.class).collect()
    }
}

pub fn instruction(p: &Program, (block, index): Site) -> &Inst {
    &p.blocks[block].insts[index]
}

fn mode(inst: &Inst) -> Mode {
    let name = inst.name();
    if name.contains("_atomic_") {
        Mode::Atomic
    } else if name.contains("_store") {
        Mode::Write
    } else {
        Mode::Read
    }
}

fn is_write(inst: &Inst) -> bool {
    matches!(mode(inst), Mode::Write | Mode::Atomic)
}

fn resource_operands(inst: &Inst) -> Vec<(Operand, Role)> {
    match &inst.fields {
        Fields::Image { rsrc, sampler, .. } => std::iter::once((*rsrc, Role::Resource))
            .chain(sampler.map(|s| (s, Role::Sampler))).collect(),
        Fields::Buffer { rsrc, .. } if !inst.name().ends_with("_inv") => vec![(*rsrc, Role::Resource)],
        Fields::Smem { base, .. } if inst.name().starts_with("s_buffer_") => vec![(*base, Role::Resource)],
        _ => Vec::new(),
    }
}

fn regs(op: Operand) -> impl Iterator<Item = Reg> {
    let count = match op {
        Operand::Scalar { dwords, .. } | Operand::Vector { dwords, .. } => dwords,
        _ => 0,
    };
    (0..count).filter_map(move |word| match op {
        Operand::Scalar { code, .. } => code.checked_add(word).map(Reg::S),
        Operand::Vector { reg, .. } => Some(Reg::V(reg + u16::from(word))),
        _ => None,
    })
}

fn value(inst: &Inst, op: Operand) -> Option<Value> {
    inst.read(regs(op).next()?)
}

fn address_operands(inst: &Inst) -> Vec<Operand> {
    match &inst.fields {
        Fields::Smem { base, soffset, .. } => vec![*base, *soffset],
        Fields::Flat { addr, saddr, .. } => addr.iter().chain(saddr).copied().collect(),
        Fields::Buffer { addr, soffset, .. } => vec![*addr, *soffset],
        Fields::Image { addr, .. } => addr.clone(),
        _ => Vec::new(),
    }
}

/// Real non-descriptor operands. The SSA also has an implicit old VGPR value
/// on masked writes, which is not a read of descriptor words by an opcode.
fn data_reads(inst: &Inst) -> Vec<Value> {
    let mut operands = address_operands(inst);
    match &inst.fields {
        Fields::Smem { data, .. } | Fields::Flat { data, .. } | Fields::Buffer { data, .. } => {
            if is_write(inst) { operands.extend(data); }
            if inst.name().starts_with("s_buffer_") { operands.remove(0); }
        }
        Fields::Image { data, .. } => {
            if is_write(inst) { operands.push(*data); }
        }
        Fields::Valu(v) => operands.extend(&v.src),
        Fields::Vintrp { src, .. } => operands.push(*src),
        Fields::Ds { addr, data, .. } => {
            operands.extend(addr);
            operands.extend(data);
        }
        Fields::Exp { src, .. } => operands.extend(src.iter().flatten()),
        Fields::Sop { .. } | Fields::Sopp { .. } => return inst.reads.iter().map(|&(_, v)| v).collect(),
    }
    operands.into_iter().flat_map(regs).filter_map(|r| inst.read(r)).collect()
}

enum Def<'a> {
    Instruction(Site, &'a Inst),
    Join(&'a [Value]),
}

struct Ssa<'a> {
    defs: HashMap<Value, Def<'a>>,
    // Transparent transports are followed dword by dword for descriptor
    // payload. Stop at arithmetic, comparisons, memory operands and exports.
    transports: HashMap<Value, Vec<Value>>,
    consumers: HashMap<Value, Vec<Site>>,
}

fn transport(inst: &Inst) -> Option<Vec<(Value, Value)>> {
    let name = inst.name();
    let (dst, src): (Operand, &[Operand]) = match &inst.fields {
        Fields::Sop { dst: Some(dst), src, .. }
            if matches!(name, "s_mov_b32" | "s_mov_b64" | "s_cselect_b32" | "s_cselect_b64" | "s_cmov_b32" | "s_cmov_b64") =>
            (*dst, src),
        Fields::Valu(v)
            if matches!(name, "v_mov_b32" | "v_readfirstlane_b32" | "v_readlane_b32" | "v_writelane_b32" | "v_cndmask_b32")
                && v.abs == 0 && v.neg == 0 && v.opsel == 0 && v.omod == 0 && !v.clamp
                && v.dpp.is_none() && v.sdwa.is_none() =>
            (v.dst?, &v.src[..v.src.len().min(if name == "v_cndmask_b32" { 2 } else { 1 })]),
        _ => return None,
    };
    let mut edges = Vec::new();
    for (word, r) in regs(dst).enumerate() {
        let Some(out) = inst.write(r) else { continue };
        for &op in src {
            if let Some(input) = regs(op).nth(word).and_then(|r| inst.read(r)) {
                edges.push((input, out));
            }
        }
        if (matches!(r, Reg::V(_)) || name.starts_with("s_cmov")) && let Some(old) = inst.read(r) {
            edges.push((old, out));
        }
    }
    Some(edges)
}

impl<'a> Ssa<'a> {
    fn new(p: &'a Program) -> Self {
        let mut ssa = Self { defs: HashMap::new(), transports: HashMap::new(), consumers: HashMap::new() };
        for (b, block) in p.blocks.iter().enumerate() {
            for phi in &block.phis {
                ssa.defs.insert(phi.value, Def::Join(&phi.args));
                for &arg in &phi.args {
                    ssa.transports.entry(arg).or_default().push(phi.value);
                }
            }
            for (i, inst) in block.insts.iter().enumerate() {
                let site = (b, i);
                for &(_, v) in &inst.writes {
                    ssa.defs.insert(v, Def::Instruction(site, inst));
                }
                let transports = transport(inst).unwrap_or_default();
                for input in data_reads(inst) {
                    if !transports.iter().any(|&(from, _)| from == input) {
                        ssa.consumers.entry(input).or_default().push(site);
                    }
                }
                for (from, to) in transports {
                    ssa.transports.entry(from).or_default().push(to);
                }
            }
        }
        ssa
    }

    fn payload_uses(&self, seed: Value) -> BTreeMap<Site, Value> {
        let mut pending = vec![seed];
        let mut seen = HashSet::new();
        let mut result = BTreeMap::new();
        while let Some(v) = pending.pop() {
            if seen.insert(v) {
                pending.extend(self.transports.get(&v).into_iter().flatten().copied());
                for &site in self.consumers.get(&v).into_iter().flatten() {
                    result.entry(site).or_insert(v);
                }
            }
        }
        result
    }

    fn memory_input(&self, value: Value, addresses: &BTreeMap<Site, Address>) -> Option<Site> {
        let mut pending = VecDeque::from([value]);
        let mut seen = HashSet::new();
        while let Some(v) = pending.pop_front() {
            if !seen.insert(v) { continue; }
            match self.defs.get(&v) {
                Some(Def::Join(args)) => pending.extend(*args),
                Some(Def::Instruction(site, i)) if is_load(i) => {
                    if addresses.get(site).is_none_or(|a| a.param != CODE) { return Some(*site); }
                }
                Some(Def::Instruction(_, i)) => {
                    pending.extend(data_reads(i));
                    // A masked VGPR can preserve an older definition.
                    pending.extend(i.writes.iter().filter_map(|&(r, out)| {
                        (out == v && matches!(r, Reg::V(_))).then(|| i.read(r)).flatten()
                    }));
                }
                None => {}
            }
        }
        None
    }

    fn bound(&self, v: Value, depth: u8) -> Option<Bound> {
        if depth == 0 { return None; }
        let Def::Instruction(_, inst) = self.defs.get(&v)? else { return None };
        let Fields::Sop { dst: Some(dst), src, .. } = &inst.fields else { return None };
        if inst.write(regs(*dst).next()?)? != v { return None; }
        let imm = |n: usize| constant(*src.get(n)?);
        let arg = |n: usize| {
            let operand = *src.get(n)?;
            constant(operand).map(Bound::exact).or_else(|| self.bound(value(inst, operand)?, depth - 1))
        };
        match inst.name() {
            "s_mov_b32" => arg(0),
            "s_and_b32" => {
                let mask = imm(0).or_else(|| imm(1))?;
                Some(Bound { max: mask, zeros: mask.trailing_zeros() })
            }
            "s_bfe_u32" => {
                let width = ((imm(1)? >> 16) & 127).min(32);
                Some(Bound { max: u32::MAX.checked_shr(32 - width).unwrap_or(0), zeros: 0 })
            }
            "s_lshl_b32" => {
                let shift = imm(1)? & 31;
                let input = arg(0)?;
                Some(Bound { max: u32::try_from(u64::from(input.max) << shift).ok()?, zeros: input.zeros + shift })
            }
            "s_add_u32" => arg(0)?.add(arg(1)?),
            "s_mul_i32" => {
                let (a, b) = (arg(0)?, arg(1)?);
                Some(Bound { max: a.max.checked_mul(b.max)?, zeros: a.zeros + b.zeros })
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy)]
struct Bound {
    max: u32,
    /// Number of low bits proven zero for every value in [0, max].
    zeros: u32,
}

impl Bound {
    fn exact(n: u32) -> Self { Self { max: n, zeros: n.trailing_zeros() } }

    fn add(self, b: Self) -> Option<Self> {
        Some(Self { max: self.max.checked_add(b.max)?, zeros: self.zeros.min(b.zeros) })
    }
}

fn constant(op: Operand) -> Option<u32> {
    match op {
        Operand::Literal(n) => Some(n),
        Operand::Const(n @ 128..=192) => Some(u32::from(n - 128)),
        Operand::Const(n @ 193..=208) => Some(192_u32.wrapping_sub(u32::from(n))),
        Operand::Scalar { code: NULL, .. } => Some(0),
        _ => None,
    }
}

fn is_load(i: &Inst) -> bool {
    !is_write(i) && matches!(i.fields, Fields::Smem { .. } | Fields::Flat { .. } | Fields::Buffer { .. } | Fields::Image { .. } | Fields::Ds { .. })
}

fn direct_memory(i: &Inst) -> bool {
    matches!(i.fields, Fields::Smem { .. })
        && (i.name().contains("_load_") || i.name().contains("_store_"))
        && !i.name().starts_with("s_buffer_")
        || matches!(i.fields, Fields::Flat { .. }) && !i.name().starts_with("scratch_")
}

struct Analysis<'a> {
    native: &'a NativeProgram,
    p: &'a Program,
    ssa: Ssa<'a>,
    addresses: BTreeMap<Site, Address>,
    index_loads: HashMap<Value, Option<Site>>,
    writes_lds: bool,
    out: BindingUseManifest,
}

pub fn analyse(native: &NativeProgram, p: &Program, tracked: Option<&Resources>) -> BindingUseManifest {
    let mut a = Analysis {
        native, p, ssa: Ssa::new(p),
        addresses: tracked.into_iter().flat_map(|r| r.scalar.iter().copied()).collect(),
        index_loads: HashMap::new(),
        writes_lds: p.blocks.iter().flat_map(|b| &b.insts).any(|i| {
            matches!(i.fields, Fields::Ds { gds: false, .. })
                && (i.name().starts_with("ds_write") || i.name().contains("_rtn_"))
        }),
        out: BindingUseManifest::default(),
    };
    let mut covered = HashSet::new();
    let mut descriptor_loads = BTreeMap::new();
    if let Some(r) = tracked {
        for d in &r.descriptors {
            covered.insert((d.site, d.role == Role::Sampler));
            for leaf in d.source.leaves() {
                match *leaf {
                    Source::Loaded { load, first } | Source::Fetched { load, first } => {
                        a.describe(d.site, load, first, d.role);
                        if let Some(domain) = a.out.accesses.iter().rev()
                            .find(|a| a.source == Some(load) && a.class != Class::MemoryDependency)
                        {
                            descriptor_loads.insert(load, domain.class);
                        }
                    }
                    Source::Built { address, .. } => {
                        let (class, reason) = a.address_class(address);
                        let row = a.out.add((d.site, None), class, mode(instruction(p, d.site)), reason);
                        row.address = Some(address);
                        row.role = Some(d.role);
                    }
                    Source::Constant(_) if d.role == Role::Sampler => {
                        a.out.add((d.site, None), Class::Immediate, Mode::Read, "descriptor constructed from immediate words");
                    }
                    Source::Constant(_) => {
                        a.out.add((d.site, None), Class::Unknown, mode(instruction(p, d.site)), "resource descriptor constructed entirely from immediate words");
                    }
                    _ => unreachable!("source leaves exclude alternatives"),
                }
            }
        }
        for &(site, nodes) in &r.bvh {
            if matches!(nodes, victory_shader::resource::BvhNodes::Memory { .. }) {
                covered.insert((site, false));
                a.out.add((site, None), Class::Raw, Mode::Read, "BVH node access uses title memory addresses");
            }
        }
    }
    for (b, block) in p.blocks.iter().enumerate() {
        for (i, inst) in block.insts.iter().enumerate() {
            let site = (b, i);
            for (_, role) in resource_operands(inst) {
                if !covered.contains(&(site, role == Role::Sampler)) {
                    a.out.add((site, None), Class::Unknown, mode(inst), "descriptor operand has no compiler provenance").role = Some(role);
                }
            }
            if direct_memory(inst) || a.addresses.contains_key(&site) {
                a.memory(site, descriptor_loads.get(&site).copied());
            }
        }
        if block.exit == victory_shader::ir::Exit::Indirect {
            a.out.add(((b, block.insts.len()), None), Class::Unknown, Mode::Read, "indirect control transfer may reach another program");
        }
    }
    a.out
}

impl Analysis<'_> {
    fn address_class(&self, address: Address) -> (Class, &'static str) {
        match (address.param, self.native.layout.get(address.param).map(|p| p.root)) {
            (CODE, _) => (Class::Code, "program-local constant data"),
            (MEMORY, _) => (Class::Raw, "address outside a declared root buffer or heap"),
            (_, Some(RootType::Descriptor)) => (Class::Root, "declared native root buffer address"),
            (_, Some(RootType::ResourceHeap | RootType::SamplerHeap)) => (Class::Heap, "whole-heap base SGPR"),
            (_, Some(RootType::Table)) => (Class::Unknown, "table address has no established typed binding here"),
            _ => (Class::Unknown, "address root is unavailable or has an unsupported kind"),
        }
    }

    /// FSSM gives the start and type of used bindings. The range match
    /// mirrors lowering's nearest preceding entry, with checks for SGPR,
    /// slot, class conflicts, entry alignment and descriptor width.
    fn table_binding(&self, address: Address, first: u8, role: Role, writes: bool) -> Option<(Binding, u32, bool)> {
        let root = self.native.layout.get(address.param)?;
        let byte = address.offset.checked_add(4 * u32::from(first))?;
        let records = || self.native.used.iter().filter(|u| {
            u.root == RootType::Table && u.user_data == root.user_data && u.slot == root.slot
                && u.table_offset_dwords <= byte / 4
        });
        let nearest = records().map(|u| u.table_offset_dwords).max()?;
        let mut entries = records().filter(|u| u.table_offset_dwords == nearest);
        let entry = entries.next()?;
        let bank = Bank::from_kind(entry.kind)?;
        if entries.any(|u| u != entry) || (bank == Bank::Sampler) != (role == Role::Sampler)
            || writes && bank != Bank::Uav || !byte.is_multiple_of(bank.bytes())
            || !matches!(entry.dwords, 4 | 8) || u32::from(entry.dwords) * 4 > bank.bytes()
        {
            return None;
        }
        let register = entry.lower_bound.checked_add(byte.checked_sub(nearest * 4)? / bank.bytes())?;
        Some((Binding { stage: self.native.stage, root: root.slot, bank, byte }, register, byte == nearest * 4))
    }

    fn describe(&mut self, site: Site, load: Site, first: u8, role: Role) {
        let inst = instruction(self.p, site);
        let loc = (site, Some(load));
        let access_mode = if role == Role::Sampler { Mode::Read } else { mode(inst) };
        let Some(&address) = self.addresses.get(&load) else {
            self.out.add(loc, Class::Unknown, access_mode, "descriptor load address was not recovered");
            return;
        };
        let (mut class, mut reason) = self.address_class(address);
        let mut binding = None;
        let mut register = None;
        let mut bound_bytes = None;
        let dynamic: Vec<_> = [address.dynamic, address.dynamic2].into_iter().flatten().collect();
        if self.native.layout.get(address.param).is_some_and(|p| p.root == RootType::Table) {
            if let Some((key, reg, exact)) = self.table_binding(address, first, role, is_write(inst) && role == Role::Resource) {
                binding = Some(key);
                register = Some(reg);
                if dynamic.is_empty() {
                    class = Class::Static;
                    reason = if exact { "fixed table entry matching used-resource metadata" }
                        else { "fixed table entry with class inferred from preceding used-resource metadata" };
                } else if let Some(bound) = dynamic.iter().try_fold(Bound::exact(0), |sum, &v| sum.add(self.ssa.bound(v, 12)?))
                    && bound.zeros >= key.bank.bytes().trailing_zeros()
                    && bound.max / key.bank.bytes() <= 4096
                    && (0..=bound.max).step_by(key.bank.bytes() as usize).all(|delta| {
                        let Some(offset) = address.offset.checked_add(delta) else { return false };
                            self.table_binding(Address { offset, ..address }, first, role, is_write(inst) && role == Role::Resource)
                            .is_some_and(|(k, _, exact)| k.bank == key.bank && exact)
                    })
                {
                    class = Class::Bounded;
                    bound_bytes = Some(bound.max);
                    reason = "SSA unsigned bound and entry alignment fit explicit same-class metadata slots";
                } else {
                    reason = "dynamic table-relative offset has no proven typed range bound";
                }
            } else {
                reason = "table offset has conflicting, unaligned or missing class metadata";
            }
        } else if address.param == MEMORY || matches!(class, Class::Root | Class::Code) {
            class = Class::Raw;
            reason = "descriptor words fetched from ordinary data memory";
            self.out.add(loc, Class::MemoryDependency, access_mode, "descriptor operand assembled from memory words; producer unresolved").address = Some(address);
        }
        let row = self.out.add(loc, class, access_mode, reason);
        row.binding = binding;
        row.register = register;
        row.address = Some(address);
        row.bound_bytes = bound_bytes;
        row.role = Some(role);
        self.index_dependencies(site, address, access_mode);
    }

    fn index_dependencies(&mut self, site: Site, address: Address, access_mode: Mode) {
        // A resource read feeding heap/table index selection is evidence
        // of a data dependency. Cache records alone carry no resource ID,
        // version or temporal ordering with which to assign a GPU writer.
        for value in [address.dynamic, address.dynamic2].into_iter().flatten() {
            if let Some(producer) = *self.index_loads.entry(value)
                .or_insert_with(|| self.ssa.memory_input(value, &self.addresses))
            {
                let load = instruction(self.p, producer);
                let reason = if matches!(load.fields, Fields::Ds { gds: false, .. }) {
                    if self.writes_lds {
                        self.out.add((site, Some(producer)), Class::GpuWrite, access_mode,
                            "descriptor selector uses workgroup LDS written in this program; exact store unresolved").address = Some(address);
                    }
                    if let Some(writer) = self.lds_writer(producer) {
                        self.out.add((producer, Some(writer)), Class::WriterCandidate, Mode::Write,
                            "same-program LDS store to matching SSA base and offset before index read");
                    }
                    "descriptor index depends on a shader LDS read"
                } else {
                    "descriptor index depends on a memory load; producer unresolved"
                };
                self.out.add((site, Some(producer)), Class::MemoryDependency, access_mode, reason).address = Some(address);
            }
        }
    }

    fn lds_writer(&self, (block, index): Site) -> Option<Site> {
        let load = instruction(self.p, (block, index));
        let Fields::Ds { addr: Some(addr), offset0, offset1, gds: false, .. } = load.fields else {
            return None;
        };
        let base = value(load, addr)?;
        self.p.blocks[block].insts[..index].iter().rposition(|i| {
            i.name() == "ds_write_b32" && matches!(i.fields,
                Fields::Ds { addr: Some(a), offset0: o0, offset1: o1, gds: false, .. }
                if (o0, o1) == (offset0, offset1) && value(i, a) == Some(base))
        }).filter(|_| load.name() == "ds_read_b32").map(|i| (block, i))
    }

    fn memory(&mut self, site: Site, descriptor_domain: Option<Class>) {
        let inst = instruction(self.p, site);
        let Some(&address) = self.addresses.get(&site) else {
            let class = if inst.name().starts_with("flat_") { Class::Raw } else { Class::Unknown };
            self.out.add((site, None), class, mode(inst), "unresolved scalar/global/flat memory address");
            return;
        };
        let (mut class, mut reason) = self.address_class(address);
        let heap = self.native.layout.get(address.param).is_some_and(|p| {
            matches!(p.root, RootType::Table | RootType::ResourceHeap | RootType::SamplerHeap)
        });
        if !heap && descriptor_domain.is_none() {
            self.out.add((site, None), class, mode(inst), reason).address = Some(address);
            return;
        }
        if is_write(inst) && heap {
            self.out.add((site, None), Class::GpuWrite, mode(inst), "shader writes descriptor table/heap address").address = Some(address);
            return;
        }
        // A load used only for a descriptor field has no resource operand
        // to classify it by. An exact constant table entry still establishes
        // its binding. The emitter must separately succeed at reconstructing
        // the fields the shader consumes.
        if descriptor_domain.is_none() && class == Class::Unknown
            && address.dynamic.is_none() && address.dynamic2.is_none()
            && self.native.layout.get(address.param).is_some_and(|p| p.root == RootType::Table)
            && matches!(inst.name(), "s_load_dwordx4" | "s_load_dwordx8")
            && self.table_binding(address, 0, Role::Resource, false).is_some_and(|(_, _, exact)| exact)
        {
            class = Class::Static;
            reason = "fixed typed table entry read as descriptor data";
        }
        self.out.add((site, None), descriptor_domain.unwrap_or(class),
            Mode::DescriptorLoad, if descriptor_domain.is_some() { "descriptor word load; typed domain recorded at uses" }
            else { reason }).address = Some(address);
        if heap && descriptor_domain.is_none() {
            self.index_dependencies(site, address, Mode::DescriptorLoad);
        }
        let dst = match inst.fields {
            Fields::Smem { data, .. } | Fields::Flat { dst: data, .. } => data,
            _ => None,
        };
        for (word, reg) in dst.into_iter().flat_map(regs).enumerate() {
            let Some(v) = inst.write(reg) else { continue };
            for (consumer, consumed) in self.ssa.payload_uses(v) {
                let used = instruction(self.p, consumer);
                let reason = if direct_memory(used) && address_operands(used).into_iter().flat_map(regs)
                    .filter_map(|r| used.read(r)).any(|v| v == consumed) {
                    "descriptor word used as a memory pointer or offset"
                } else if used.name().contains("cmp") {
                    "descriptor word compared (including null/bounds tests)"
                } else if is_write(used) {
                    "descriptor word consumed by a memory write/atomic"
                } else if used.name().contains("bfe") || used.name().contains("and") || used.name().contains("lshr") {
                    "descriptor bitfield extracted or masked (field meaning requires review)"
                } else {
                    "descriptor word used as data by a non-descriptor operand"
                };
                let row = self.out.add((consumer, Some(site)), Class::Payload, Mode::Data, reason);
                row.word = u8::try_from(word).ok();
                row.address = Some(address);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::native::{RootParam, StageIo, UsedResource};

    #[test]
    fn masked_table_index_needs_every_reachable_entry_in_the_metadata() {
        let mut native = NativeProgram {
            stage: HwStage::Cs, wave64: false, vgprs: 8, io: StageIo::None,
            layout: vec![RootParam {
                root: RootType::Table, table_offset_dwords: 0, sgprs: 1,
                base_register: 0, user_data: 0, slot: 2,
            }],
            used: (0..2).map(|entry| UsedResource {
                root: RootType::Table, kind: ResourceType::Srv, table_offset_dwords: entry * 8,
                lower_bound: entry, stride: 4, dwords: 4, user_data: 0, slot: 2,
            }).collect(),
            code: [
                0x8701_8101_u32, // s_and_b32 s1, s1, 1
                0x8F06_8501, // s_lshl_b32 s6, s1, 5
                0x8004_0600, // s_add_u32 s4, s0, s6
                0xBE85_0380, // s_mov_b32 s5, 0
                0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], null
                0xE030_0000, 0x8002_0100, // buffer_load_dword v1, off, s[8:11], 0
                0xBF06_800A, // s_cmp_eq_u32 s10, 0, the descriptor's payload
                0xBF81_0000,
            ].into_iter().flat_map(u32::to_le_bytes).collect(),
        };
        let p = victory_shader::spill::build(&native).unwrap();
        let r = victory_shader::resource::track(&p, &native.layout, native.stage, None).unwrap();
        let manifest = analyse(&native, &p, Some(&r));
        assert!(manifest.accesses.iter().any(|a| a.class == Class::Bounded && a.bound_bytes == Some(32)));
        assert!(manifest.accesses.iter().any(|a| a.class == Class::Payload && a.word == Some(2)));
        native.used.pop();
        let manifest = analyse(&native, &p, Some(&r));
        assert!(!manifest.classes().contains(&Class::Bounded));
        assert!(manifest.classes().contains(&Class::Unknown));
    }
}
