//! A bounded CPU oracle. The recorder saves borrowed bytes before the title
//! runs a builder. Replay maps the original image with the normal loader and
//! restores the audited pointer graph in private allocations.

mod snapshot;
mod scene;
mod texture;
mod trace;

use anyhow::{Context, Result, bail, ensure};
use snapshot::{Frame, Snapshot};
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use victory_hle::pandora_desc_publish::{Class, RecipeEntry};
use victory_loader::LoadedImage;

const GRAPHICS: u32 = 0x4D9EFD0;
const COMPUTE: u32 = 0x4EEC8E0;
const PERSISTENT: u32 = 0x4FD29E0;
const ENTRY: [u32; 3] = [GRAPHICS, COMPUTE, PERSISTENT];
const SIGNATURES: [[u8; 6]; 3] = [
    [0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    [0x41, 0x57, 0x41, 0x56, 0x41, 0x55],
    [0x41, 0x57, 0x41, 0x56, 0x41, 0x54],
];
const NAMES: [&str; 3] = ["graphics", "compute", "persistent"];
const SUBCONTEXT: [u64; 3] = [0x12780, 0x12300, 0];
const BANK: [u64; 3] = [0x40, 0x39C0, 0x5540];
const DIRTY: [u64; 3] = [0x6200, 0, 0x70C0];
const HANDLE: [u64; 3] = [0x18, 0x18, 0x38];
const NULLS: [u64; 3] = [0x75E7540, 0x75E7570, 0x75E7598];
const DEVICE: u64 = 0x8759D00;
const STRIDE: u64 = 0x75E7000;
const RECIPE_HEADER: usize = 0x18;
const RECORD: usize = 32;
const RECORD_LIMIT: u32 = 12;
const ATTEMPT_LIMIT: u32 = 4096;

struct Recorder {
    dir: PathBuf,
    image: u64,
    attempts: [AtomicU32; 3],
    saved: [AtomicU32; 3],
}

static RECORDER: OnceLock<Recorder> = OnceLock::new();

pub fn configure(retail: bool, base: usize) -> Result<bool> {
    let Some(dir) = std::env::var_os("VICTORY_BENCH_DIR").filter(|p| !p.is_empty() && p != "0") else {
        return Ok(false);
    };
    ensure!(retail, "bench recording requires the supported executable");
    let dir = PathBuf::from(dir);
    victory_core::ensure_outside_repo(&dir)?;
    std::fs::create_dir_all(&dir)?;
    ensure!(
        RECORDER.set(Recorder {
            dir, image: base as u64,
            attempts: std::array::from_fn(|_| AtomicU32::new(0)),
            saved: std::array::from_fn(|_| AtomicU32::new(0)),
        }).is_ok() && victory_hle::pandora_desc_publish::set_bench_observer(record),
        "bench recorder already configured"
    );
    scene::install(base)?;
    texture::install(base)?;
    Ok(true)
}

fn record(entry: u32, args: [u64; 4]) {
    let Some(state) = RECORDER.get() else { return };
    let Some(kind) = ENTRY.iter().position(|&id| id == entry) else { return };
    let saved = &state.saved[kind];
    let attempts = &state.attempts[kind];
    if saved.load(Relaxed) >= RECORD_LIMIT || attempts.load(Relaxed) >= ATTEMPT_LIMIT {
        return;
    }
    let attempt = attempts.fetch_add(1, Relaxed);
    let mut snapshot = Snapshot::live(entry, args, state.image);
    if let Err(error) = inspect(&mut snapshot) {
        if attempt < 4 || attempt + 1 == ATTEMPT_LIMIT {
            eprintln!("bench {} attempt {}: {error:#}", NAMES[kind], attempt + 1);
        }
        return;
    }
    let Ok(index) = saved.fetch_update(Relaxed, Relaxed, |n| (n < RECORD_LIMIT).then_some(n + 1)) else {
        return;
    };
    let file = state.dir.join(format!("{}-{}-{index:02}.bench", NAMES[kind], std::process::id()));
    match snapshot.save(&file) {
        Ok(()) => eprintln!("bench captured {}", file.display()),
        Err(error) => eprintln!("bench could not write {}: {error:#}", file.display()),
    }
}

struct Selection {
    group: usize,
    slot: usize,
    field: u64,
    handle: u64,
}

#[derive(Default)]
struct Layout {
    pointers: BTreeMap<u64, u64>,
    globals: BTreeMap<u64, Vec<u8>>,
    words: Vec<(usize, u32)>,
    context: u64,
    recipe: u64,
    output: u64,
    output_bytes: usize,
    device: u64,
    device_vtable: u64,
}

fn word(bytes: &[u8]) -> u64 {
    let mut padded = [0; 8];
    padded[..bytes.len()].copy_from_slice(bytes);
    u64::from_le_bytes(padded)
}

fn inspect(snapshot: &mut Snapshot) -> Result<Layout> {
    let kind = ENTRY.iter().position(|&id| id == snapshot.entry).context("unknown descriptor entry")?;
    let persistent = kind == 2;
    let [sub, second, third, _] = snapshot.args;
    let context = sub.checked_sub(SUBCONTEXT[kind]).context("invalid subcontext")?;
    let mut plan = Layout { context, recipe: second, output: third, ..Layout::default() };
    if persistent {
        let owner = snapshot.read(second, 24)?;
        let tagged = word(&owner[8..16]);
        plan.recipe = tagged & !3;
        plan.output = word(&owner[16..24]);
        plan.pointers.insert(second + 8, tagged);
        plan.pointers.insert(second + 16, plan.output);
    }
    let header = snapshot.read(plan.recipe, RECIPE_HEADER)?;
    let counts = std::array::from_fn::<_, 3, _>(|g| {
        let count = usize::from(header[0x0B + 2 * g]);
        count + if persistent && g < 2 { usize::from(header[0x0A + 2 * g]) } else { 0 }
    });
    let entries: usize = counts.iter().sum();
    ensure!(entries != 0, "empty descriptor recipe");
    let bytes = snapshot.read(plan.recipe, RECIPE_HEADER + 4 * entries)?;
    let mut words = bytes[RECIPE_HEADER..].chunks_exact(4);
    let mut slots = word(&header[8..10]) as usize;
    ensure!(slots <= 1024, "descriptor extent {slots} exceeds the destination encoding");
    for (group, count) in counts.into_iter().enumerate() {
        for bytes in words.by_ref().take(count) {
            let packed = word(bytes) as u32;
            // Capture the original ABI's input closure independently of the
            // native recipe decoder, which runs later on the saved bytes.
            let cell = u64::from(packed & 0x7FF);
            let bank = context.checked_add(BANK[group] + 8 * cell).context("bank address overflow")?;
            if DIRTY[group] != 0 {
                let dirty = snapshot.read(context.checked_add(DIRTY[group] + 2 * cell).context("dirty address overflow")?, 2)?;
                ensure!(word(&dirty) == 0, "dirty refresh dependency in group {group} cell {cell}");
            }
            let member = word(&snapshot.read(bank, 8)?);
            let field = if member != 0 {
                snapshot.read(member, HANDLE[group] as usize + 8)?;
                plan.pointers.insert(bank, member);
                member.checked_add(HANDLE[group]).context("member address overflow")?
            } else {
                let template = match group {
                    2 => 0,
                    _ if packed & 0x8000 != 0 => 4,
                    _ => (packed >> 12) & 3,
                };
                snapshot.global(NULLS[group] + 8 * u64::from(template))?
            };
            let handle = word(&snapshot.read(field, 8)?);
            snapshot.read(handle, RECORD)?;
            plan.pointers.insert(field, handle);
            let slot = (((packed >> 11) & 0x7FE0) / 32) as usize;
            slots = slots.max(slot + 1);
            plan.words.push((group, packed));
        }
    }
    plan.output_bytes = slots * RECORD;
    // Both subcontext pointers and all referenced bank cells must share a
    // linear address space. The console uses negative displacements.
    snapshot.read(context, (SUBCONTEXT[kind] as usize + 1).max(0x80C0))?;
    snapshot.read(plan.output, plan.output_bytes)?;
    if persistent {
        let stride = snapshot.read(snapshot.global(STRIDE)?, 4)?;
        ensure!(word(&stride) == RECORD as u64, "persistent descriptor stride differs");
        plan.globals.insert(STRIDE, stride);
        let device = word(&snapshot.read(snapshot.global(DEVICE)?, 8)?);
        let prefix = snapshot.read(device, 25)?;
        plan.device = device;
        if prefix[24] != 0 {
            let vtable = word(&prefix[..8]);
            let table = snapshot.read(vtable, 0xC8)?;
            ensure!(word(&table[0xC0..]) != 0, "descriptor device copy slot is empty");
            plan.device_vtable = vtable;
        }
    }
    Ok(plan)
}

fn native_projection(snapshot: &mut Snapshot, plan: &Layout) -> Result<(Vec<u8>, Vec<Selection>)> {
    let mut output = snapshot.read(plan.output, plan.output_bytes)?;
    let mut selections = Vec::with_capacity(plan.words.len());
    for &(group, packed) in &plan.words {
        let native = RecipeEntry::decode([Class::S, Class::U, Class::C][group], packed);
        let member = word(&snapshot.read(plan.context + BANK[group] + u64::from(native.cell) * 8, 8)?);
        let field = if member != 0 {
            member + HANDLE[group]
        } else {
            snapshot.global(NULLS[group] + u64::from(native.null) * 8)?
        };
        let handle = word(&snapshot.read(field, 8)?);
        let slot = usize::from(native.entry);
        let offset = slot * RECORD;
        ensure!(offset + RECORD <= output.len(), "native destination slot {slot} out of range");
        if let Some(from) = handle.checked_sub(plan.output)
            && from + RECORD as u64 <= output.len() as u64
        {
            output.copy_within(from as usize..from as usize + RECORD, offset);
        } else {
            output[offset..offset + RECORD].copy_from_slice(&snapshot.read(handle, RECORD)?);
        }
        selections.push(Selection { group, slot, field, handle });
    }
    Ok((output, selections))
}

fn original(snapshot: &Snapshot, plan: &Layout, selections: &[Selection], image: &LoadedImage) -> Result<(Vec<u8>, Vec<trace::Write>, Vec<trace::Write>)> {
    let kind = ENTRY.iter().position(|&id| id == snapshot.entry).context("unknown descriptor entry")?;
    let code = image.base() + snapshot.entry as usize;
    ensure!(
        snapshot.entry as usize + SIGNATURES[kind].len() <= image.info().size_of_image as usize,
        "builder entry exceeds the image"
    );
    ensure!(snapshot::read_local(code as u64, 6)? == SIGNATURES[kind], "builder entry bytes differ");
    let mut frame = Frame::restore(snapshot)?;
    for (&field, &pointer) in &plan.pointers {
        let tag = if kind == 2 && field == snapshot.args[1] + 8 { pointer & 3 } else { 0 };
        let mapped = frame.address(pointer & !tag, 1)? | tag;
        if let Some(rva) = NULLS.iter().enumerate().find_map(|(group, &base)| {
            let start = snapshot.image.checked_add(base)?;
            let count = if group == 2 { 1 } else { 5 };
            (field >= start && field < start + count * 8 && (field - start) % 8 == 0)
                .then(|| field - snapshot.image)
        }) {
            snapshot::set_global(image, rva, &mapped.to_le_bytes())?;
        } else {
            frame.write(field, &mapped.to_le_bytes())?;
        }
    }
    for (&rva, bytes) in &plan.globals {
        snapshot::set_global(image, rva, bytes)?;
    }
    if plan.device != 0 {
        snapshot::set_global(image, DEVICE, &frame.address(plan.device, 25)?.to_le_bytes())?;
    }
    if plan.device_vtable != 0 {
        let vtable = frame.address(plan.device_vtable, 0xC8)?;
        frame.write(plan.device, &vtable.to_le_bytes())?;
        frame.write(plan.device_vtable + 0xC0, &(copy_descriptor as *const () as u64).to_le_bytes())?;
    }
    let first = frame.address(snapshot.args[0], 1)?;
    let second = frame.address(snapshot.args[1], 1)?;
    let third = frame.address(plan.output, plan.output_bytes)?;
    let projected = selections.iter().map(|op| {
        Ok(trace::Write { group: op.group, address: third + (op.slot * RECORD) as u64,
            source: frame.address(op.handle, RECORD)? })
    }).collect::<Result<Vec<_>>>()?;
    trace::install(image, kind)?;
    trace::begin(plan.words.len());
    // SAFETY: this exact executable and entry signature implement the audited
    // Win64 ABI. The checked clean branch refers only to the restored buffers
    // and globals. The title entry point and GPU submission stay inactive.
    unsafe {
        if kind == 2 {
            let call: unsafe extern "system" fn(u64, u64) = std::mem::transmute(code);
            call(first, second);
        } else {
            let call: unsafe extern "system" fn(u64, u64, u64) = std::mem::transmute(code);
            call(first, second, third);
        }
    }
    let writes = trace::finish();
    Ok((frame.read(plan.output, plan.output_bytes)?.to_vec(), writes, projected))
}

unsafe extern "system" fn copy_descriptor(_: u64, count: u32, dst: *mut u8, src: *const u8, kind: u32) {
    if count == 1 && kind == 0 {
        // SAFETY: the three audited persistent helpers pass the restored
        // source and destination CPU records. Their API permits overlap.
        unsafe { std::ptr::copy(src, dst, RECORD) };
    }
}

pub fn run(file: &Path, image: &Path) -> Result<()> {
    victory_core::ensure_outside_repo(file)?;
    victory_core::ensure_outside_repo(image)?;
    let mut snapshot = Snapshot::open(file)?;
    if snapshot.entry == scene::RECORDER_ENTRY {
        return scene::describe_recorder(&mut snapshot);
    }
    ensure!(std::is_x86_feature_detected!("avx") && std::is_x86_feature_detected!("bmi1"),
        "the original console builders require AVX and BMI1");
    let prepared = victory_loader::prepare(&std::fs::read(image).context("reading local executable")?)?;
    ensure!(crate::run::is_retail(prepared.original_hash.to_hex().as_str()), "bench snapshot requires the matching retail executable");
    let cache = victory_core::Config::load()?.cache_subdir("bench-images")?;
    let image = victory_loader::load(&prepared, &cache)?;
    let result = match snapshot.entry {
        scene::ENTRY => scene::run(&mut snapshot, &image),
        texture::ENTRY => texture::run(&mut snapshot, &image),
        _ => compare_descriptors(&mut snapshot, &image),
    };
    // SAFETY: replay is complete and no title thread or callback was started.
    unsafe { image.unload() };
    result
}

fn compare_descriptors(snapshot: &mut Snapshot, image: &LoadedImage) -> Result<()> {
    let plan = inspect(snapshot)?;
    let (projected, selections) = native_projection(snapshot, &plan)?;
    let (truth, writes, expected_writes) = original(snapshot, &plan, &selections, image)?;
    let mut mismatches = 0;
    for (slot, (left, right)) in truth.chunks_exact(RECORD).zip(projected.chunks_exact(RECORD)).enumerate() {
        for (field, (a, b)) in left.chunks_exact(4).zip(right.chunks_exact(4)).enumerate() {
            if a != b {
                mismatches += 1;
                let source = selections.iter().rev().find(|op| op.slot == slot);
                println!("slot {slot} word {field} console={:#010x} native={:#010x} source={:?}",
                    word(a), word(b), source.map(|op| (op.group, op.field, op.handle)));
            }
        }
    }
    let mut selection_differences = writes.len().abs_diff(expected_writes.len());
    for (index, (observed, expected)) in writes.iter().zip(&expected_writes).enumerate() {
        for (field, a, b) in [
            ("group", observed.group as u64, expected.group as u64),
            ("destination", observed.address, expected.address),
            ("source handle", observed.source, expected.source),
        ] {
            if a != b {
                selection_differences += 1;
                println!("write {index} {field} console={a:#x} native={b:#x}");
            }
        }
    }
    println!("original CPU {:#x} writes={} native_writes={} slots={} compared_dwords={} dword_differences={mismatches} selection_differences={selection_differences}",
        snapshot.entry, writes.len(), expected_writes.len(), truth.len() / RECORD, truth.len() / 4);
    if mismatches != 0 || selection_differences != 0 {
        bail!("descriptor selections or records differ");
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_descriptor_snapshot_preserves_source_and_untouched_slots() {
        let mut context = vec![0u8; 0x12781];
        let mut recipe = [0u8; RECIPE_HEADER + 4];
        let mut view = [0u8; 0x20];
        let record = [0x79u8; RECORD];
        let dst = [0xA5u8; RECORD * 3];
        let handle = record.as_ptr() as u64;
        view[0x18..0x20].copy_from_slice(&handle.to_le_bytes());
        let cell = 3;
        let bank = BANK[0] as usize + 8 * cell;
        context[bank..bank + 8].copy_from_slice(&(view.as_ptr() as u64).to_le_bytes());
        recipe[8] = 3;
        recipe[0x0B] = 1;
        recipe[RECIPE_HEADER..].copy_from_slice(&((1u32 << 16) | cell as u32).to_le_bytes());
        let args = [
            context.as_ptr() as u64 + SUBCONTEXT[0],
            recipe.as_ptr() as u64,
            dst.as_ptr() as u64,
            0,
        ];
        let mut snapshot = Snapshot::live(GRAPHICS, args, 0);
        let plan = inspect(&mut snapshot).unwrap();
        let (output, selections) = native_projection(&mut snapshot, &plan).unwrap();
        assert_eq!(selections.len(), 1);
        assert_eq!(selections[0].handle, handle);
        assert_eq!(selections[0].slot, 1);
        assert_eq!(output[..RECORD], dst[..RECORD]);
        assert_eq!(output[RECORD..2 * RECORD], record);
        assert_eq!(output[2 * RECORD..], dst[2 * RECORD..]);

        context[DIRTY[0] as usize + 2 * cell] = 16;
        let mut dirty = Snapshot::live(GRAPHICS, args, 0);
        let error = inspect(&mut dirty).err().unwrap().to_string();
        assert!(error.contains("dirty refresh dependency"));
    }
}
