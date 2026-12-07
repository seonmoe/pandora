//! A CPU-only experiment with one reserved dense descriptor region per
//! shader. The real runtime must coordinate slots across all stages of a
//! PSO, and populate typed native views, CBVs and samplers.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;
use std::process::Command;

use victory_shader::emit::{self, HostShader, validator::Validator};
use victory_shader::gfx10::{self, Fields, NULL, Operand};
use victory_shader::ir::{Inst, Reg, Value};
use victory_shader::resource::{self, Site, Source};
use victory_shader::{Container, HwStage, io, spill, structure};

use super::{Entry, Result, unpack};
use super::manifest::{self, Bank, Binding, Class};

fn emit_pair(entry: &Entry) -> Result<Option<(HwStage, BTreeMap<Binding, u32>, HostShader, HostShader)>> {
    let c = Container::parse(&entry.bytes)?;
    let Some(native) = unpack(&c)?.into_iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms)) else {
        return Ok(None);
    };
    let mut p = spill::build(&native)?;
    let st = structure::structure(&p)?;
    let r = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let manifest = manifest::analyse(&native, &p, Some(&r));
    if manifest.classes().iter().any(|c| !matches!(c, Class::Static | Class::Code | Class::Immediate | Class::Root))
        || !r.waterfall.reads.is_empty()
    {
        return Ok(None);
    }
    let mut loads = BTreeMap::<Site, Binding>::new();
    for d in &r.descriptors {
        match d.source {
            Source::Loaded { load, first: 0 } => {
                let Some(row) = manifest.accesses.iter().find(|a| a.site == d.site && a.source == Some(load) && a.class == Class::Static) else {
                    return Ok(None);
                };
                let Some(key) = row.binding else { return Ok(None); };
                if loads.insert(load, key).is_some_and(|prior| prior != key) { return Ok(None); }
            }
            Source::Built { .. } | Source::Constant(_) => {}
            _ => return Ok(None),
        }
    }
    if loads.is_empty() || loads.values().all(|b| b.bank == Bank::Sampler) { return Ok(None); }
    let mut slots = BTreeMap::new();
    let mut values = BTreeMap::new();
    let first_free_value = p.blocks.iter().flat_map(|b| {
        b.phis.iter().map(|phi| phi.value.0)
            .chain(b.insts.iter().flat_map(|i| i.writes.iter().map(|&(_, v)| v.0)))
    }).chain(p.inputs.iter().map(|&(_, v)| v.0)).max().unwrap_or(0) + 1;
    let mut moves = Vec::new();
    let mut banks = [1u32, 1u32];
    for (id, binding) in (first_free_value..).zip(loads.values().copied().collect::<BTreeSet<_>>()) {
        let counter = &mut banks[usize::from(binding.bank == Bank::Sampler)];
        let slot = *counter;
        *counter += 1;
        slots.insert(binding, slot);
        // Feed the existing heap-index conversion a constant byte offset
        // into the *native* region. Track resource properties against the
        // original addresses below so the same view typing still applies.
        let byte = slot * binding.bank.bytes();
        let bytes = [0xBE80_03FF_u32, byte, 0xBF81_0000].map(u32::to_le_bytes).concat(); // s_mov_b32 s0, literal; s_endpgm
        let machine = gfx10::decode(&bytes)?.into_iter().next().ok_or("missing synthetic move")?;
        let v = Value(id);
        let fields = machine.fields(native.wave64);
        moves.push(Inst { machine, fields, reads: vec![], writes: vec![(Reg::S(0), v)] });
        values.insert(binding, v);
    }

    let prefix = moves.len();
    p.blocks[0].insts.splice(..0, moves);
    let st = structure::structure(&p)?;
    let signature = io::raise(&p, &native)?;
    let r = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    for ((b, i), key) in loads {
        let inst = &mut p.blocks[b].insts[i + if b == 0 { prefix } else { 0 }];
        let Fields::Smem { base: Operand::Scalar { code, .. }, offset, soffset, .. } = &mut inst.fields else {
            return Ok(None);
        };
        let Some(read) = inst.reads.iter_mut().find(|x| x.0 == Reg::S(*code)) else {
            return Ok(None);
        };
        read.1 = values[&key];
        *offset = 0;
        *soffset = Operand::Scalar { code: NULL, dwords: 1 };
    }
    let hash = blake3::Hash::from_bytes(entry.hash).to_hex();
    emit::set_gpu_descriptors(true);
    let original = emit::with_program(&hash[..16], || emit::translate(&entry.bytes))?;
    if !original.root_srvs.contains(&emit::SLOT_DESCRIPTORS) { return Ok(None); }
    emit::set_gpu_descriptors(false);
    let st = structure::structure(&p)?;
    let changed = emit::with_program(&hash[..16], || emit::emit(&c, &native, &p, &st, &signature, &r))?;
    if [emit::SLOT_DESCRIPTORS, emit::SLOT_TABLE_STRIDES, emit::SLOT_STRIDES, emit::SLOT_VIEW_ADDRESSES]
        .iter().any(|slot| changed.root_srvs.contains(slot))
    {
        return Err("prototype retained a console descriptor or legacy metadata SRV".into());
    }
    Ok(Some((native.stage, slots, original, changed)))
}

fn disassemble(dxc: &Path, path: &Path) -> Result<String> {
    let result = Command::new(dxc).arg("-dumpbin").arg(path).output()?;
    if !result.status.success() {
        return Err(format!("DXC dumpbin: {}", String::from_utf8_lossy(&result.stderr)).into());
    }
    Ok(String::from_utf8(result.stdout)?)
}

/// Lowering records user-data reads before DXIL dead-code elimination. A
/// stale table word in that metadata is harmless only if no surviving
/// extraction reads its component from the user-data constant buffer.
fn check_table_words(shader: &HostShader, dxil: &str) -> Result<()> {
    let table_words: BTreeSet<_> = shader.user_data.iter()
        .filter(|u| u.root == victory_shader::RootType::Table).map(|u| u.index).collect();
    if table_words.is_empty() { return Ok(()); }
    let binding = format!("i32 0, i32 0, i32 {}, i8 2", emit::USER_DATA_SPACE);
    fn assigned(line: &str) -> Option<(&str, &str)> {
        line.trim().split_once(" = ")
    }
    for (base, _) in dxil.lines().filter_map(assigned).filter(|(_, rhs)| {
        rhs.contains("@dx.op.createHandleFromBinding(") && rhs.contains(&binding)
    }) {
        let operand = format!("%dx.types.Handle {base},");
        for (annotated, _) in dxil.lines().filter_map(assigned).filter(|(_, rhs)| {
            rhs.contains("@dx.op.annotateHandle(") && rhs.contains(&operand)
        }) {
            let operand = format!("%dx.types.Handle {annotated},");
            for (load, rhs) in dxil.lines().filter_map(assigned).filter(|(_, rhs)| {
                rhs.contains("@dx.op.cbufferLoadLegacy.i32(") && rhs.contains(&operand)
            }) {
                let (_, register) = rhs.split_once(')').and_then(|(call, _)| call.rsplit_once(", i32 "))
                    .ok_or("DXC did not print the user-data register")?;
                let row: u32 = register.parse()?;
                let extraction = format!("extractvalue %dx.types.CBufRet.i32 {load}, ");
                for (_, use_) in dxil.lines().filter_map(assigned) {
                    if let Some(word) = use_.strip_prefix(&extraction) {
                        let component: u32 = word.parse()?;
                        if table_words.contains(&(4 * row + component)) {
                            return Err("prototype retained a guest table base read in DXIL".into());
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

fn evidence(dir: &Path, entry: &Entry, slots: &BTreeMap<Binding, u32>, mut old: HostShader, mut new: HostShader,
    v: &mut Validator, dxc: &Path) -> Result<String> {
    v.validate(&mut old.dxil).map_err(|error| format!("baseline DXIL: {error}"))?;
    v.validate(&mut new.dxil).map_err(|error| format!("prototype DXIL: {error}"))?;
    let old_tmp = dir.join("baseline.tmp");
    let new_tmp = dir.join("prototype.tmp");
    std::fs::write(&old_tmp, &old.dxil)?;
    std::fs::write(&new_tmp, &new.dxil)?;
    let before = disassemble(dxc, &old_tmp)?;
    let after = disassemble(dxc, &new_tmp)?;
    if !before.contains("t249,space1") || after.contains("t249,space1") {
        return Err("DXIL resource bindings do not show t249,space1 removal".into());
    }
    check_table_words(&new, &after)?;
    let calls: Vec<_> = after.lines().filter(|l| l.contains("call ") && l.contains("@dx.op.createHandleFromHeap")).collect();
    for (binding, slot) in slots {
        let operand = format!("i32 218, i32 {slot}, i1 {}", binding.bank == Bank::Sampler);
        if !calls.iter().any(|l| l.contains(&operand)) { return Err(format!("no direct heap handle for {binding:?}, slot {slot}").into()); }
    }
    let hash = blake3::Hash::from_bytes(entry.hash).to_hex();
    let label = format!("{:?}-{}", new.stage, &hash[..16]);
    std::fs::rename(old_tmp, dir.join(format!("{label}-baseline.dxil")))?;
    std::fs::rename(new_tmp, dir.join(format!("{label}-prototype.dxil")))?;
    std::fs::write(dir.join(format!("{label}-baseline.txt")), before)?;
    std::fs::write(dir.join(format!("{label}-prototype.txt")), &after)?;
    let mut result = format!("{hash} {:?} validated, t249,space1 removed, native handles: {}\n", new.stage, calls.len());
    for (key, slot) in slots {
        writeln!(result, "  root {} {:?} entry byte {} -> {} heap slot {}", key.root, key.bank, key.byte,
            if key.bank == Bank::Sampler { "sampler" } else { "resource" }, slot)?;
    }
    Ok(result)
}

pub fn run(entries: &[Entry], dir: &Path) -> Result<()> {
    let validator_path = Validator::default_path().ok_or("DXIL validator unavailable")?;
    let mut validator = Validator::load(Some(&validator_path))?;
    let dxc = std::env::var_os("VICTORY_DXC").map_or_else(|| validator_path.with_file_name("dxc.exe"), Into::into);
    let mut stages = BTreeSet::new();
    let mut reasons = BTreeMap::<String, usize>::new();
    let mut summary = format!("Validator {}\nDisassembler {}\n", validator_path.display(), dxc.display());
    for entry in entries {
        let stage = match entry.stage { 0 => HwStage::Vs, 1 => HwStage::Ps, 5 => HwStage::Cs, 7 => HwStage::Ms, _ => continue };
        if stages.contains(&stage) { continue; }
        let result = emit_pair(entry).and_then(|pair| {
            pair.map(|(stage, slots, before, after)| {
                evidence(dir, entry, &slots, before, after, &mut validator, &dxc).map(|result| (stage, result))
            }).transpose()
        });
        match result {
            Ok(Some((stage, result))) => {
                eprint!("{result}");
                summary.push_str(&result);
                stages.insert(stage);
                if stages.len() == 4 { break; }
            }
            Ok(None) => {}
            Err(error) => {
                if reasons.len() < 12 && !reasons.contains_key(&error.to_string()) {
                    eprintln!("prototype candidate {stage:?} skipped: {error}");
                }
                *reasons.entry(error.to_string()).or_default() += 1;
            }
        }
    }
    for (reason, count) in reasons {
        writeln!(summary, "{count} skipped: {reason}")?;
    }
    std::fs::write(dir.join("prototype.txt"), summary)?;
    if stages.len() < 3 { return Err("fewer than three stages passed prototype validation".into()); }
    Ok(())
}
