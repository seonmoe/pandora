//! Phase 2b: whole-heap descriptor selection by identity slot mapping.
//!
//! The title has one shader-visible view heap and one sampler heap, and the
//! whole-heap root of every program is the base of that one heap. The native
//! ABI keeps native view-heap slot N equal to console slot N inside an
//! identity window (the persistent view pool and the persistent tables), and
//! puts everything that is not a console slot (snapshot tables built from the
//! recipes, dynamic tables) in a native region after the window. A program
//! then indexes `ResourceDescriptorHeap[N]` with the number it loaded from its
//! own data; it never reads a console descriptor record.
//!
//! The translator already lowers a whole-heap load as `heap byte offset / 32`
//! into `createHandleFromHeap` when GPU-resolved descriptors are off, and
//! reads the per-slot stride/format and buffer address side tables
//! (`SLOT_STRIDES`, `SLOT_VIEW_ADDRESSES`, `SLOT_TABLE_STRIDES`) by that same
//! index. A table's user-data word stays a byte offset: the native binder
//! writes `32 * native table base`. This example selects the native ABI
//! explicitly, and also checks the DXIL of each translated program.

use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::io::Write as _;
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use victory_shader::emit::{self, HostShader};
use victory_shader::{Container, HwStage, NativeProgram, RootType, resource, spill, structure};

use super::manifest::{self, Class};
use super::{Entry, Result, STAGES, unpack};

/// Console view-heap slots that native slots mirror one to one: the
/// persistent view pool (`0x50000` slots, heap bytes `0..0xA00000`) and the
/// persistent tables (heap bytes `0xA00000..0xB00000`). The transient table
/// ring after them (`0xB00000..0x2600000`, 884,736 slots) is not mirrored:
/// its tables become native snapshot tables after the window.
pub const IDENTITY_SLOTS: u32 = emit::NATIVE_IDENTITY_SLOTS;
/// The host's last view slot on a heap capped at 1,000,000 views (NVIDIA),
/// kept null; every view index past it reads it.
pub const NULL_SLOT: u32 = emit::NATIVE_NULL_SLOT;

/// Translator settings of the native-identity variant.
pub fn configure() {
    emit::set_host_max_wave(32);
}

fn translate(entry: &Entry, hash: &str) -> std::result::Result<HostShader, victory_shader::ShaderError> {
    emit::with_binding_abi(emit::BindingAbi::NativeHeap, || {
        emit::with_program(hash, || emit::translate(&entry.bytes))
    })
}

/// Root SRVs the variant may read: per-slot side tables indexed by the
/// native slot (stride and format word, buffer title address).
const SIDE_TABLES: [u8; 5] = [emit::SLOT_NATIVE_META, emit::SLOT_STRIDES, emit::SLOT_TABLE_STRIDES, emit::SLOT_VIEW_ADDRESSES, emit::SLOT_MEMORY];
const RECORDS: u8 = emit::SLOT_DESCRIPTORS;
const MEMORY: u8 = emit::SLOT_MEMORY;
const USER_ROOT_HIGH: u32 = emit::USER_ROOT_ADDRESS + 1;

const HEAP_WRITE: &str = "shader writes descriptor table/heap address";

fn clean(s: &str) -> String {
    s.replace(['\t', '\n', '\r'], " ")
}

fn primary(c: &Container<'_>) -> std::result::Result<NativeProgram, String> {
    let programs = unpack(c).map_err(|e| e.to_string())?;
    programs.into_iter().find(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms))
        .ok_or_else(|| "no vertex, pixel, compute or mesh program".to_owned())
}

/// The classes of the primary program and whether any access writes a
/// descriptor heap or table itself.
fn classes(native: &NativeProgram) -> std::result::Result<(Vec<Class>, bool), String> {
    let p = spill::build(native).map_err(|e| e.to_string())?;
    let st = structure::structure(&p).map_err(|e| e.to_string())?;
    let r = resource::track(&p, &native.layout, native.stage, Some(&st)).map_err(|e| e.to_string())?;
    let m = manifest::analyse(native, &p, Some(&r));
    let writes = m.accesses.iter().any(|a| a.class == Class::GpuWrite && a.reason == HEAP_WRITE);
    Ok((m.classes().into_iter().collect(), writes))
}

/// Why a translated program is not native under the identity ABI (empty:
/// it is). Table entries count as native: they are bound through recipe
/// snapshots (P2a), whose runtime join is a gate of its own.
fn blockers(shader: &std::result::Result<HostShader, String>, classes: &[Class], heap_write: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut native_memory = false;
    match shader {
        Err(e) => out.push(format!("translation: {}", clean(e))),
        Ok(s) => {
            if s.root_srvs.contains(&RECORDS) { out.push("console record SRV".to_owned()); }
            native_memory = s.root_srvs.contains(&MEMORY) && s.root_uavs.contains(&emit::SLOT_FAULTS);
            if s.user_data.iter().any(|u| u.root == RootType::Other(emit::USER_MEMORY_BASE))
                || !native_memory && (s.root_srvs.contains(&MEMORY)
                    || s.user_data.iter().any(|u| matches!(u.root, RootType::Other(emit::USER_ROOT_ADDRESS | USER_ROOT_HIGH))))
            {
                out.push("incomplete title memory window bindings".to_owned());
            }
            for slot in &s.root_srvs {
                if *slot >= 249 && !SIDE_TABLES.contains(slot) && *slot != RECORDS {
                    out.push(format!("root SRV t{slot}"));
                }
            }
        }
    }
    if classes.contains(&Class::Raw) && !native_memory { out.push("raw address".to_owned()); }
    if classes.contains(&Class::Unknown) { out.push("unknown table address".to_owned()); }
    if classes.contains(&Class::Bounded) { out.push("bounded table index".to_owned()); }
    if heap_write { out.push("writes a descriptor heap".to_owned()); }
    out.sort();
    out.dedup();
    out
}

fn census_row(entry: &Entry, validate: impl FnOnce(&mut [u8]) -> std::result::Result<(), String>) -> String {
    let hash = blake3::Hash::from_bytes(entry.hash).to_hex();
    let source_stage = STAGES.get(entry.stage as usize).unwrap_or(&"unknown");
    let mut shader = translate(entry, &hash[..16]).map_err(|e| e.to_string());
    let validation = shader.as_mut().ok().map(|s| validate(&mut s.dxil));
    let (stage, analysed) = match Container::parse(&entry.bytes).map_err(|e| e.to_string()).and_then(|c| primary(&c)) {
        Ok(native) => (format!("{:?}", native.stage), classes(&native)),
        Err(e) => ("-".to_owned(), Err(e)),
    };
    let (classes, heap_write, error) = match analysed {
        Ok((c, w)) => (c, w, "-".to_owned()),
        Err(e) => (vec![Class::Unknown], false, clean(&e)),
    };
    let mut blockers = blockers(&shader, &classes, heap_write);
    if let Some(Err(e)) = &validation {
        let kind = if e.contains("Pipeline State Validation") { "PSV" } else { "DXIL" };
        blockers.push(format!("validation {kind}: {}", clean(e)));
    }
    let (translation, srvs, uavs, words) = match &shader {
        Ok(s) => {
            let list = |v: &[u8]| v.iter().map(u8::to_string).collect::<Vec<_>>().join(",");
            let mut words: Vec<String> = s.user_data.iter().filter_map(|u| match u.root {
                RootType::Other(code) => Some(format!("{code:#x}")),
                _ => None,
            }).collect();
            words.sort();
            words.dedup();
            ("ok".to_owned(), list(&s.root_srvs), list(&s.root_uavs), words.join(","))
        }
        Err(e) => (clean(e), String::new(), String::new(), String::new()),
    };
    let names = classes.iter().map(|c| format!("{c:?}")).collect::<Vec<_>>().join(",");
    let verdict = if blockers.is_empty() { "native" } else { "blocked" };
    let validation = match validation {
        Some(Ok(())) => "ok".to_owned(),
        Some(Err(e)) => clean(&e),
        None => "-".to_owned(),
    };
    format!("{hash}\t{source_stage}\t{stage}\t{translation}\t{error}\t{srvs}\t{uavs}\t{words}\t{names}\t{}\t{verdict}\t{validation}",
        blockers.join(" | "))
}

/// Translates every container of the book with the native-identity settings
/// and writes `native-programs.tsv`.
#[cfg(windows)]
pub fn census(entries: &[Entry], dir: &Path) -> Result<()> {
    configure();
    eprintln!("identity window: console slots 0..{IDENTITY_SLOTS:#x}; null slot {NULL_SLOT}");
    let mut out = std::io::BufWriter::new(std::fs::File::options().write(true).create_new(true)
        .open(dir.join("native-programs.tsv"))?);
    writeln!(out, "hash\tcontainer_stage\tstage\ttranslation\tanalysis_error\troot_srvs\troot_uavs\thost_words\tclasses\tblockers\tverdict\tvalidation")?;
    let threads = std::thread::available_parallelism()?.get().min(8);
    use emit::validator::Validator;
    let path = Validator::default_path().ok_or("DXIL validator unavailable")?;
    eprintln!("Validator {}", path.display());
    let validators = (0..threads).map(|_| Validator::load(Some(&path)))
        .collect::<std::result::Result<Vec<_>, _>>()?;
    let cursor = AtomicUsize::new(0);
    let started = std::time::Instant::now();
    std::thread::scope(|scope| {
        let (send, receive) = std::sync::mpsc::sync_channel(threads * 4);
        for mut validator in validators {
            let send = send.clone();
            let cursor = &cursor;
            scope.spawn(move || {
                configure();
                while let Some(entry) = entries.get(cursor.fetch_add(1, Ordering::Relaxed)) {
                    if send.send(census_row(entry, |dxil| validator.validate(dxil))).is_err() { break; }
                }
            });
        }
        drop(send);
        for (n, row) in receive.into_iter().enumerate() {
            writeln!(out, "{row}")?;
            if (n + 1).is_multiple_of(1000) {
                eprintln!("{} of {} containers, {:.0} s", n + 1, entries.len(), started.elapsed().as_secs_f64());
            }
        }
        Ok::<_, std::io::Error>(())
    })?;
    out.flush()?;
    eprintln!("native-identity census done in {:.0} s", started.elapsed().as_secs_f64());
    Ok(())
}

#[cfg(windows)]
mod checked {
    use super::*;
    use std::process::Command;
    use victory_shader::emit::validator::Validator;

    pub(super) fn disassemble(dxc: &Path, path: &Path) -> Result<String> {
        let result = Command::new(dxc).arg("-dumpbin").arg(path).output()?;
        if !result.status.success() {
            return Err(format!("DXC dumpbin: {}", String::from_utf8_lossy(&result.stderr)).into());
        }
        Ok(String::from_utf8(result.stdout)?)
    }

    /// `createHandleFromHeap` calls of a disassembly: (all, with a computed
    /// index, non-uniform, from the sampler heap).
    pub(super) fn heap_handles(dxil: &str) -> (usize, usize, usize, usize) {
        let mut counts = (0, 0, 0, 0);
        for line in dxil.lines().filter(|l| l.contains("call ") && l.contains("@dx.op.createHandleFromHeap(i32 218, ")) {
            let Some((_, args)) = line.split_once("@dx.op.createHandleFromHeap(i32 218, ") else { continue };
            let args: Vec<&str> = args.split(',').map(str::trim).collect();
            counts.0 += 1;
            if args.first().is_some_and(|a| a.starts_with("i32 %")) { counts.1 += 1; }
            if args.get(2).is_some_and(|a| a.starts_with("i1 true")) { counts.2 += 1; }
            if args.get(1).is_some_and(|a| *a == "i1 true") { counts.3 += 1; }
        }
        counts
    }

    pub(super) struct Tools {
        pub validator: Validator,
        pub dxc: std::path::PathBuf,
        pub label: String,
    }

    pub(super) fn tools() -> Result<Tools> {
        let path = Validator::default_path().ok_or("DXIL validator unavailable")?;
        let validator = Validator::load(Some(&path))?;
        let dxc = std::env::var_os("VICTORY_DXC").map_or_else(|| path.with_file_name("dxc.exe"), Into::into);
        let label = format!("Validator {}\nDisassembler {}\n", path.display(), dxc.display());
        Ok(Tools { validator, dxc, label })
    }

    const WANTED: [(&str, HwStage, &[Class]); 5] = [
        ("compute, LDS-fed selector", HwStage::Cs, &[Class::Heap, Class::GpuWrite]),
        ("compute, memory selector and payload", HwStage::Cs, &[Class::Heap, Class::MemoryDependency, Class::Payload]),
        ("pixel, memory selector", HwStage::Ps, &[Class::Heap, Class::MemoryDependency]),
        ("mesh, memory selector and payload", HwStage::Ms, &[Class::Heap, Class::MemoryDependency, Class::Payload]),
        ("vertex, memory selector", HwStage::Vs, &[Class::Heap, Class::MemoryDependency]),
    ];

    fn check(entry: &Entry, dir: &Path, t: &mut Tools, kind: &str) -> Result<String> {
        let hash = blake3::Hash::from_bytes(entry.hash).to_hex();
        // The record ABI of today, for contrast.
        emit::set_gpu_descriptors(true);
        let records = emit::with_program(&hash[..16], || emit::translate(&entry.bytes));
        configure();
        let mut records = records?;
        let mut native = translate(entry, &hash[..16])?;
        if native.root_srvs.contains(&RECORDS) { return Err("native translation kept the record SRV".into()); }
        if native.root_srvs.iter().any(|s| *s >= 249 && !SIDE_TABLES.contains(s)) {
            return Err(format!("native translation reads root SRVs {:?}", native.root_srvs).into());
        }
        // (The record-ABI translation of some programs fails the validator's
        // PSV check today; that is a fact about the baseline, noted, and the
        // native translation must still validate.)
        let baseline = match t.validator.validate(&mut records.dxil) {
            Ok(()) => "validated".to_owned(),
            Err(e) => format!("fails validation: {}", clean(e.lines().next().unwrap_or(""))),
        };
        t.validator.validate(&mut native.dxil).map_err(|e| format!("native DXIL: {e}"))?;
        let label = format!("{:?}-{}", native.stage, &hash[..16]);
        let (before, after) = (dir.join(format!("{label}-records.dxil")), dir.join(format!("{label}-native.dxil")));
        std::fs::write(&before, &records.dxil)?;
        std::fs::write(&after, &native.dxil)?;
        let old = disassemble(&t.dxc, &before)?;
        let new = disassemble(&t.dxc, &after)?;
        if !old.contains("t249,space1") { return Err("record-ABI translation has no t249 binding".into()); }
        if new.contains("t249,space1") { return Err("native DXIL binds t249".into()); }
        let (handles, computed, nonuniform, samplers) = heap_handles(&new);
        if computed == 0 { return Err("no heap handle with a computed index".into()); }
        std::fs::write(dir.join(format!("{label}-records.txt")), &old)?;
        std::fs::write(dir.join(format!("{label}-native.txt")), &new)?;
        let srvs = |s: &HostShader| s.root_srvs.iter().map(|x| format!("t{x}")).collect::<Vec<_>>().join(",");
        let (old_handles, ..) = heap_handles(&old);
        Ok(format!(
            "{hash} {:?} ({kind}): native validated; baseline {baseline}; record ABI root SRVs [{}], {old_handles} heap handles; native root SRVs [{}], \
             {handles} heap handles ({computed} computed index, {nonuniform} non-uniform, {samplers} sampler heap), no t249\n",
            native.stage, srvs(&records), srvs(&native)))
    }

    /// Real programs of the hard list with whole-heap selection, translated
    /// with the identity ABI and validated, against the record ABI of today.
    pub fn prototype(entries: &[Entry], dir: &Path) -> Result<()> {
        let mut t = tools()?;
        let mut summary = t.label.clone();
        let mut done = vec![false; WANTED.len()];
        let mut skipped = BTreeMap::<String, usize>::new();
        for entry in entries {
            let Ok(native) = Container::parse(&entry.bytes).map_err(|e| e.to_string()).and_then(|c| primary(&c)) else { continue };
            let Some(want) = WANTED.iter().enumerate().position(|(n, (_, stage, _))| !done[n] && *stage == native.stage) else {
                if done.iter().all(|d| *d) { break; }
                continue;
            };
            let Ok((classes, writes)) = classes(&native) else { continue };
            // The first wanted shape this program has, if any.
            let Some(n) = (want..WANTED.len()).find(|&n| {
                let (_, stage, need) = WANTED[n];
                !done[n] && stage == native.stage && need.iter().all(|c| classes.contains(c))
            }) else { continue };
            if writes || classes.iter().any(|c| matches!(c, Class::Raw | Class::Unknown)) { continue; }
            match check(entry, dir, &mut t, WANTED[n].0) {
                Ok(line) => {
                    eprint!("{line}");
                    summary.push_str(&line);
                    done[n] = true;
                }
                Err(e) => *skipped.entry(e.to_string()).or_default() += 1,
            }
            if done.iter().all(|d| *d) { break; }
        }
        for (reason, n) in &skipped {
            writeln!(summary, "{n} candidates skipped: {}", clean(reason))?;
        }
        for (n, (kind, ..)) in WANTED.iter().enumerate() {
            if !done[n] { writeln!(summary, "no program found for: {kind}")?; }
        }
        std::fs::write(dir.join("native-prototype.txt"), &summary)?;
        let passed = done.iter().filter(|d| **d).count();
        eprintln!("{passed} of {} real programs validated with the identity ABI", WANTED.len());
        if passed < 3 { return Err("fewer than three real programs passed".into()); }
        Ok(())
    }
}

#[cfg(windows)]
pub use checked::prototype;

#[cfg(all(windows, feature = "host"))]
pub mod warp;
