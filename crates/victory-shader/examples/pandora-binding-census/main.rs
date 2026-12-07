//! Offline census of the source containers saved in the known-pipeline book.
//! Usage: binding-census CACHE OUTPUT [--translate] [--prototype]
//!        [--native-heap] [--native-prototype] [--native-warp]
//! OUTPUT must already exist and be outside both the cache and repository.

mod manifest;
#[cfg(windows)]
mod pandora_native_heap;
#[cfg(windows)]
mod prototype;

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::error::Error;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};

use victory_shader::{Container, FourCC, HwStage, NativeProgram, ShaderError, emit, native_programs, resource, spill, structure};

use manifest::Class;

type Result<T> = std::result::Result<T, Box<dyn Error>>;
const STAGES: [&str; 8] = ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];

struct Entry {
    hash: [u8; 32],
    stage: u8,
    bytes: Vec<u8>,
}

fn unpack(container: &Container<'_>) -> std::result::Result<Vec<NativeProgram>, ShaderError> {
    let part = container.part(FourCC::DXIL).or_else(|| container.part(FourCC::ACCC))
        .ok_or(ShaderError::Malformed("no native program part"))?;
    let programs = native_programs(part.data)?;
    if programs.is_empty() { return Err(ShaderError::Malformed("no native program")); }
    Ok(programs)
}

fn source_book(cache: &Path) -> Result<Vec<Entry>> {
    let file = File::open(cache.join("pipelines/known-shaders.bin"))?;
    let len = file.metadata()?.len();
    let mut reader = BufReader::new(file.take(len));
    let mut seen = HashSet::new();
    let mut entries = Vec::new();
    let mut remaining = len;
    while remaining >= 37 {
        let mut head = [0; 37];
        reader.read_exact(&mut head)?;
        remaining -= 37;
        let size = u32::from_le_bytes(head[33..37].try_into()?) as usize;
        if size as u64 > remaining { return Err("torn source book record".into()); }
        let mut bytes = vec![0; size];
        reader.read_exact(&mut bytes)?;
        remaining -= size as u64;
        let hash: [u8; 32] = head[1..33].try_into()?;
        if blake3::hash(&bytes).as_bytes() != &hash { return Err("source book container hash mismatch".into()); }
        if seen.insert(hash) {
            entries.push(Entry { hash, stage: head[0], bytes });
        }
    }
    if remaining != 0 { return Err("torn source book header".into()); }
    Ok(entries)
}

#[derive(Default)]
struct Rows {
    programs: Vec<String>,
    accesses: Vec<String>,
}

fn analyse(entry: &Entry, translate: bool) -> Rows {
    let hash = blake3::Hash::from_bytes(entry.hash).to_hex();
    let source_stage = STAGES.get(entry.stage as usize).unwrap_or(&"unknown");
    let translation = if translate {
        match emit::with_program(&hash[..16], || emit::translate(&entry.bytes)) {
            Ok(_) => "ok".to_owned(),
            Err(error) => error.to_string(),
        }
    } else {
        "-".to_owned()
    };
    let mut rows = Rows::default();
    let programs = match Container::parse(&entry.bytes).and_then(|c| unpack(&c)) {
        Ok(programs) => programs,
        Err(error) => {
            rows.programs.push(format!("{hash}\t{source_stage}\t-\t-\t0\t{translation}\t{error}\tUnknown\tUnknown=1"));
            return rows;
        }
    };
    let selected = programs.iter().position(|p| matches!(p.stage, HwStage::Vs | HwStage::Ps | HwStage::Cs | HwStage::Ms));
    for (ordinal, native) in programs.iter().enumerate() {
        let stage = native.stage;
        let primary = u8::from(selected == Some(ordinal));
        let prefix = format!("{hash}\t{source_stage}\t{ordinal}\t{stage:?}\t{primary}\t{translation}");
        let p = match spill::build(native) {
            Ok(p) => p,
            Err(error) => {
                rows.programs.push(format!("{prefix}\t{error}\tUnknown\tUnknown=1"));
                continue;
            }
        };
        let structured = structure::structure(&p);
        let tracked = resource::track(&p, &native.layout, stage, structured.as_ref().ok());
        let fallback = if tracked.is_err() && structured.is_ok() {
            resource::track(&p, &native.layout, stage, None).ok()
        } else {
            None
        };
        let error = match (&tracked, &structured) {
            (Err(error), _) => error.to_string(),
            (_, Err(error)) => error.to_string(),
            _ => "-".to_owned(),
        };
        let manifest = manifest::analyse(native, &p, tracked.as_ref().ok().or(fallback.as_ref()));
        let mut classes = manifest.classes();
        if error != "-" { classes.insert(Class::Unknown); }
        let names = classes.iter().map(|class| format!("{class:?}")).collect::<Vec<_>>().join(",");
        // A structurisation/track error is a program-level refusal, independent of site rows.
        let mut counts = BTreeMap::<Class, usize>::new();
        let mut seen = BTreeSet::new();
        for a in &manifest.accesses {
            let pc = |(b, i): (usize, usize)| {
                p.blocks[b].insts.get(i).map_or(p.blocks[b].offset, |inst| inst.machine.offset)
            };
            let opcode = p.blocks[a.site.0].insts.get(a.site.1).map_or("-", |inst| inst.name());
            let src = a.source.map(|s| pc(s).to_string()).unwrap_or_default();
            let address = a.address;
            let root = address.and_then(|a| native.layout.get(a.param));
            let slot = root.map(|r| r.slot.to_string()).unwrap_or_default();
            let root_kind = root.map(|r| format!("{:?}", r.root)).unwrap_or_default();
            let sgpr = root.map(|r| stage.user_sgpr(r.user_data).to_string()).unwrap_or_default();
            let offset = address.map(|a| a.offset.to_string()).unwrap_or_default();
            let byte = a.binding.map(|b| b.byte.to_string()).unwrap_or_default();
            let bank = a.binding.map(|b| format!("{:?}", b.bank)).unwrap_or_default();
            let reg = a.register.map(|reg| reg.to_string()).unwrap_or_default();
            let word = a.word.map(|word| word.to_string()).unwrap_or_default();
            let bound = a.bound_bytes.map(|n| n.to_string()).unwrap_or_default();
            let role = a.role.map(|role| format!("{role:?}")).unwrap_or_default();
            let dyn_term = |v: Option<victory_shader::ir::Value>| v.map(|v| v.0.to_string()).unwrap_or_default();
            let x = dyn_term(address.and_then(|a| a.dynamic));
            let y = dyn_term(address.and_then(|a| a.dynamic2));
            let location = pc(a.site);
            let row = format!("{hash}\t{ordinal}\t{stage:?}\t{location}\t{opcode}\t{src}\t{:?}\t{:?}\t{slot}\t{root_kind}\t{sgpr}\t{offset}\t{byte}\t{bank}\t{reg}\t{word}\t{role}\t{x}\t{y}\t{bound}\t{}",
                a.class, a.mode, a.reason);
            if seen.insert(row.clone()) {
                *counts.entry(a.class).or_default() += 1;
                rows.accesses.push(row);
            }
        }
        let counts = counts.iter().map(|(class, n)| format!("{class:?}={n}")).collect::<Vec<_>>().join(",");
        rows.programs.push(format!("{prefix}\t{error}\t{names}\t{counts}"));
    }
    rows
}

fn output(dir: &Path, name: &str) -> std::io::Result<BufWriter<File>> {
    Ok(BufWriter::new(File::options().write(true).create_new(true).open(dir.join(name))?))
}

fn run(entries: &[Entry], dir: &Path, translate: bool) -> Result<()> {
    let mut programs = output(dir, "programs.tsv")?;
    let mut accesses = output(dir, "accesses.tsv")?;
    writeln!(programs, "hash\tcontainer_stage\tordinal\tstage\tprimary\ttranslation\tanalysis_error\tclasses\taccess_counts")?;
    writeln!(accesses, "hash\tordinal\tstage\tpc\topcode\tsource_pc\tclass\tmode\troot_slot\troot_kind\tuser_sgpr\taddress_byte\tentry_byte\tbank\tregister\tword\trole\tdynamic_value\tdynamic_value2\tbound_bytes\treason")?;
    let threads = std::thread::available_parallelism()?.get().min(8);
    let cursor = AtomicUsize::new(0);
    std::thread::scope(|scope| {
        let (send, receive) = std::sync::mpsc::sync_channel(threads);
        for _ in 0..threads {
            let send = send.clone();
            let cursor = &cursor;
            scope.spawn(move || {
                while let Some(entry) = entries.get(cursor.fetch_add(1, Ordering::Relaxed)) {
                    if send.send(analyse(entry, translate)).is_err() { break; }
                }
            });
        }
        drop(send);
        for (n, rows) in receive.into_iter().enumerate() {
            for row in rows.programs { writeln!(programs, "{row}")?; }
            for row in rows.accesses { writeln!(accesses, "{row}")?; }
            if (n + 1).is_multiple_of(1000) { eprintln!("{} of {} containers", n + 1, entries.len()); }
        }
        Ok::<_, std::io::Error>(())
    })?;
    programs.flush()?;
    accesses.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let mut args = std::env::args_os().skip(1);
    let cache = std::fs::canonicalize(args.next().ok_or("expected CACHE")?)?;
    let dir = std::fs::canonicalize(args.next().ok_or("expected OUTPUT")?)?;
    let repo = std::fs::canonicalize(Path::new(env!("CARGO_MANIFEST_DIR")).join("../.."))?;
    if dir.starts_with(&cache) || dir.starts_with(repo) || dir.ancestors().any(|a| a.join(".victory-root").exists()) {
        return Err("OUTPUT must be outside the cache and every VIctory checkout".into());
    }
    let mut translate = false;
    let mut prototype = false;
    let (mut native, mut native_prototype, mut native_warp) = (false, false, false);
    for arg in args {
        if arg == "--translate" { translate = true; }
        else if arg == "--prototype" { prototype = true; }
        else if arg == "--native-heap" { native = true; }
        else if arg == "--native-prototype" { native_prototype = true; }
        else if arg == "--native-warp" { native_warp = true; }
        else { return Err(format!("unknown option: {}", arg.to_string_lossy()).into()); }
    }
    if native_warp {
        #[cfg(all(windows, feature = "host"))]
        pandora_native_heap::warp::warp(&dir)?;
        #[cfg(not(all(windows, feature = "host")))]
        return Err("--native-warp needs Windows and the host feature".into());
        if !native && !native_prototype {
            return Ok(());
        }
    }
    let entries = source_book(&cache)?;
    eprintln!("{} hash-verified source containers", entries.len());
    if native_prototype {
        #[cfg(windows)]
        pandora_native_heap::prototype(&entries, &dir)?;
        #[cfg(not(windows))]
        return Err("the DXIL validator requires Windows".into());
    }
    if native {
        #[cfg(windows)]
        return pandora_native_heap::census(&entries, &dir);
        #[cfg(not(windows))]
        return Err("--native-heap needs the Windows DXIL validator".into());
    }
    if native_warp || native_prototype {
        return Ok(());
    }
    if prototype {
        #[cfg(windows)]
        return prototype::run(&entries, &dir);
        #[cfg(not(windows))]
        return Err("the DXIL validator requires Windows".into());
    }
    if translate {
        emit::set_gpu_descriptors(true);
        emit::set_host_max_wave(32);
    }
    run(&entries, &dir, translate)
}
