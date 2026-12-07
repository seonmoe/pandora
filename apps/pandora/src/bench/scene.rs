//! The TLAS prebuild oracle runs the original scene writer and observes its
//! SDK input. Boundary shims return the witnessed lock and backing selection
//! and accept the sizing call. They do not generate or change instance rows.

use super::{RECORDER, snapshot::{Frame, Snapshot, read_local, set_global}, word};
use anyhow::{Context, Result, ensure};
use std::cell::RefCell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use victory_loader::{LoadedImage, callhook::{self, Regs}};

pub const ENTRY: u32 = 0x75480;
pub const RECORDER_ENTRY: u32 = 0x3260DB0;
const SIGNATURE: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const RECORDER_SIGNATURE: &[u8] = &[0x55, 0x41, 0x57, 0x41, 0x56];
const ALLOCATE: (usize, usize) = (0x75529, 0x4D9C140);
const LOCK: (usize, usize) = (0x757C9, 0x4DB7900);
const UNLOCK: (usize, usize) = (0x758E3, 0x4E8ABD0);
const SELECT: (usize, usize) = (0x758EF, 0x4E6CF90);
const MEMSET: u64 = 0x6794368;
const SDK_MORTON: u64 = 0x6793FA8;
const SDK_PREBUILD: u64 = 0x6793F98;
const ROW: usize = 96;
const INSTANCE: usize = 64;
const REQUEST: usize = 48;
const RECORD: usize = 64;
const LOCK_BYTES: usize = 64;
const INPUTS: usize = 24;
const MAX_ROWS: usize = 32768;
const WITNESS_PREFIX: usize = 32 + RECORD;
const MASK: u64 = (1 << 35) - 1;
const LIMIT: u32 = 4;

struct Scene {
    request: Vec<u8>,
    rows: Vec<u8>,
    object: u64,
    backing: Vec<u64>,
    count: usize,
    capacity: usize,
    existing: u64,
}

fn inspect(snapshot: &mut Snapshot) -> Result<Scene> {
    let request = snapshot.read(snapshot.args[0], REQUEST)?;
    let flags = word(&request[16..20]);
    ensure!(flags & (1 << 28) != 0, "prebuild request is not a TLAS");
    let count = (flags & ((1 << 26) - 1)) as usize;
    ensure!((1..=MAX_ROWS).contains(&count), "scene row count {count} outside capture bound");
    let rows = snapshot.read(word(&request[..8]), count * ROW)?;
    let object = word(&request[8..16]);
    let buffer = snapshot.read(object, 40)?;
    let backings = if buffer[24] & 2 != 0 { 3 } else { 2 };
    let backing = buffer[..backings * 8].chunks_exact(8).map(word).collect::<Vec<_>>();
    for &address in &backing {
        if address != 0 {
            snapshot.read(address, 64)?;
        }
    }
    let primary = snapshot.read(backing[0], 16)?;
    let capacity = word(&primary[8..12]) as usize * (word(&primary[12..14]) & 0xFFF) as usize;
    let existing = word(&request[32..40]);
    if existing != 0 {
        snapshot.read(existing, RECORD)?;
    }
    Ok(Scene { request, rows, object, backing, count, capacity, existing })
}

struct Pending {
    snapshot: Snapshot,
    back: u64,
    edge: Option<Edge>,
    lock: u64,
    cpu: u64,
    extent: usize,
    selected: Option<u64>,
    output: Vec<u8>,
}

enum Edge {
    Lock(u64, u64),
    Select(u64),
}

static AFTER: OnceLock<usize> = OnceLock::new();
static ATTEMPTS: AtomicU32 = AtomicU32::new(0);
static SAVED: AtomicU32 = AtomicU32::new(0);
static RECORDER_ATTEMPTS: AtomicU32 = AtomicU32::new(0);
static RECORDER_SAVED: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static PENDING: RefCell<Option<Pending>> = const { RefCell::new(None) };
    static REPLAY: RefCell<Option<Replay>> = const { RefCell::new(None) };
}

pub fn install(base: usize) -> Result<()> {
    let _ = AFTER.set(callhook::after_stub(returned)?);
    // SAFETY: the supported title image has not started. The entry and
    // direct calls are checked before the loader installs each observer.
    unsafe {
        callhook::redirect_call(base + LOCK.0, base + LOCK.1, before_lock)?;
        callhook::redirect_call(base + UNLOCK.0, base + UNLOCK.1, before_unlock)?;
        callhook::redirect_call(base + SELECT.0, base + SELECT.1, before_select)?;
        callhook::hook_entry(base + ENTRY as usize, SIGNATURE, enter)?;
        callhook::hook_entry(base + RECORDER_ENTRY as usize, RECORDER_SIGNATURE, record_batch)?;
    }
    Ok(())
}

unsafe extern "C" fn record_batch(regs: *mut Regs) {
    let Some(recorder) = RECORDER.get() else { return };
    if RECORDER_ATTEMPTS.load(Relaxed) >= 128 || RECORDER_SAVED.load(Relaxed) >= LIMIT {
        return;
    }
    let attempt = RECORDER_ATTEMPTS.fetch_add(1, Relaxed);
    if attempt >= 128 {
        return;
    }
    // SAFETY: the saved return slot is the original entry RSP. Win64
    // places the first stack argument after the return and shadow space.
    let regs = unsafe { &*regs };
    let stack_arg = (&raw const regs.ret as u64) + 0x28;
    let mut snapshot = Snapshot::live(RECORDER_ENTRY, [regs.rcx, regs.rdx, regs.r8, regs.r9], recorder.image);
    let mut capture = || -> Result<()> {
        snapshot.witness = snapshot.read(stack_arg, 8)?;
        let [records, _, _, _] = inspect_recorder(&mut snapshot)?;
        if records == 0 {
            return Ok(());
        }
        let Ok(index) = RECORDER_SAVED.fetch_update(Relaxed, Relaxed, |n| (n < LIMIT).then_some(n + 1)) else { return Ok(()) };
        let file = recorder.dir.join(format!("recorder-{}-{index:02}.bench", std::process::id()));
        snapshot.save(&file)?;
        eprintln!("bench captured {}", file.display());
        Ok(())
    };
    if let Err(error) = capture() && attempt < 4 {
        eprintln!("bench scene recorder: {error:#}");
    }
}

fn inspect_recorder(snapshot: &mut Snapshot) -> Result<[usize; 4]> {
    ensure!(snapshot.witness.len() == 8, "recorder fifth argument missing");
    let [context, records, destinations, updates] = snapshot.args;
    let fixups = word(&snapshot.witness);
    snapshot.read(context, 16)?;
    let mut counts = [0; 4];
    for (index, (arg, stride)) in [(records, 8), (destinations, 8), (updates, 1), (fixups, 24)].into_iter().enumerate() {
        let header = snapshot.read(arg, 16)?;
        let count = word(&header[8..12]) as usize;
        ensure!(count <= MAX_ROWS, "recorder array {index} exceeds the capture bound");
        counts[index] = count;
        if count == 0 {
            continue;
        }
        let array = snapshot.read(word(&header[..8]), count * stride)?;
        if index == 0 {
            for pointer in array.chunks_exact(8).map(word).filter(|&ptr| ptr != 0) {
                snapshot.read(pointer, RECORD)?;
            }
        }
    }
    Ok(counts)
}

pub fn describe_recorder(snapshot: &mut Snapshot) -> Result<()> {
    let [records, destinations, updates, fixups] = inspect_recorder(snapshot)?;
    println!("engine hand-off {RECORDER_ENTRY:#x} records={records} destinations={destinations} updates={updates} fixups={fixups}");
    Ok(())
}

unsafe extern "C" fn enter(regs: *mut Regs) {
    let (Some(recorder), Some(&after)) = (RECORDER.get(), AFTER.get()) else { return };
    if SAVED.load(Relaxed) >= LIMIT || ATTEMPTS.load(Relaxed) >= 512 {
        return;
    }
    // SAFETY: the loader observer receives its trampoline's saved registers.
    let regs = unsafe { &mut *regs };
    if PENDING.with_borrow(Option::is_some) {
        return;
    }
    let Ok(flags) = read_local(regs.rcx.saturating_add(16), 4) else { return };
    if word(&flags) & (1 << 28) == 0 {
        return;
    }
    let attempt = ATTEMPTS.fetch_add(1, Relaxed);
    let mut snapshot = Snapshot::live(ENTRY, [regs.rcx, regs.rdx, regs.r8, regs.r9], recorder.image);
    match inspect(&mut snapshot) {
        Ok(scene) => {
            PENDING.set(Some(Pending {
                snapshot, back: regs.ret, edge: None, lock: 0, cpu: 0,
                extent: (scene.count * INSTANCE).min(scene.capacity), selected: None, output: Vec::new(),
            }));
            regs.ret = after as u64;
        }
        Err(error) if attempt < 4 => eprintln!("bench scene entry: {error:#}"),
        Err(_) => {}
    }
}

unsafe extern "C" fn before_lock(regs: *mut Regs) {
    // SAFETY: the loader observer receives its trampoline's saved registers.
    let regs = unsafe { &mut *regs };
    let edge = Edge::Lock(regs.ret, regs.rdx);
    take_edge(regs, edge);
}

unsafe extern "C" fn before_select(regs: *mut Regs) {
    // SAFETY: the loader observer receives its trampoline's saved registers.
    let regs = unsafe { &mut *regs };
    let edge = Edge::Select(regs.ret);
    take_edge(regs, edge);
}

fn take_edge(regs: &mut Regs, edge: Edge) {
    if let Some(&after) = AFTER.get() {
        PENDING.with_borrow_mut(|pending| {
            if let Some(pending) = pending {
                pending.edge = Some(edge);
                regs.ret = after as u64;
            }
        });
    }
}

unsafe extern "C" fn before_unlock(regs: *mut Regs) {
    // SAFETY: the loader observer receives its trampoline's saved registers.
    let regs = unsafe { &*regs };
    PENDING.with_borrow_mut(|pending| {
        if let Some(pending) = pending
            && regs.rcx == pending.lock
            && let Ok(output) = read_local(pending.cpu, pending.extent)
        {
            pending.output = output;
        }
    });
}

unsafe extern "C" fn returned(rax: u64, slot: *mut u64) {
    let Some(mut pending) = PENDING.take() else { std::process::abort() };
    let back = match pending.edge.take() {
        Some(Edge::Lock(back, lock)) => {
            if rax as u8 != 0 && let Err(error) = finish_lock(&mut pending, lock) {
                eprintln!("bench scene lock: {error:#}");
            }
            PENDING.set(Some(pending));
            back
        }
        Some(Edge::Select(back)) => {
            pending.selected = Some(u64::from(rax as u32));
            PENDING.set(Some(pending));
            back
        }
        None => {
            let back = pending.back;
            if let Err(error) = save(pending, rax) {
                eprintln!("bench scene witness: {error:#}");
            }
            back
        }
    };
    // SAFETY: callhook handed us its live return-address slot.
    unsafe { slot.write(back) };
}

fn finish_lock(pending: &mut Pending, lock: u64) -> Result<()> {
    let record = pending.snapshot.read(lock, LOCK_BYTES)?;
    let cpu = word(&record[..8]);
    pending.snapshot.read(cpu, pending.extent)?;
    pending.lock = lock;
    pending.cpu = cpu;
    Ok(())
}

fn save(mut pending: Pending, addr: u64) -> Result<()> {
    let Some(recorder) = RECORDER.get() else { return Ok(()) };
    let Some(selected) = pending.selected else { return Ok(()) };
    if pending.output.is_empty() {
        return Ok(());
    }
    let record = read_local(addr, RECORD)?;
    let count = word(&record[48..52]) as usize;
    ensure!(count <= pending.output.len() / INSTANCE, "live scene exceeded the captured CPU buffer");
    if count == 0 {
        return Ok(());
    }
    let Ok(index) = SAVED.fetch_update(Relaxed, Relaxed, |n| (n < LIMIT).then_some(n + 1)) else { return Ok(()) };
    let witness = &mut pending.snapshot.witness;
    for value in [selected, pending.lock, pending.cpu, pending.extent as u64] {
        witness.extend(value.to_le_bytes());
    }
    witness.extend(record);
    witness.extend(&pending.output[..count * INSTANCE]);
    let file = recorder.dir.join(format!("scene-{}-{index:02}.bench", std::process::id()));
    pending.snapshot.save(&file)?;
    eprintln!("bench captured {}", file.display());
    Ok(())
}

#[repr(align(16))]
struct Prebuild([u8; RECORD]);

struct Replay {
    storage: Box<Prebuild>,
    lock: Vec<u8>,
    selected: u32,
    sizes: [u8; 24],
    input: Option<[u8; INPUTS]>,
}

unsafe extern "system" fn allocate(_: u64, _: usize) -> *mut u8 {
    REPLAY.with_borrow_mut(|state| state.as_mut().map_or(std::ptr::null_mut(), |s| s.storage.0.as_mut_ptr()))
}

unsafe extern "system" fn lock(_: u64, reply: *mut u8) -> u8 {
    REPLAY.with_borrow(|state| {
        let Some(state) = state else { return 0 };
        // SAFETY: the original prebuild passes its writable stack lock record.
        unsafe { std::ptr::copy_nonoverlapping(state.lock.as_ptr(), reply, LOCK_BYTES) };
        1
    })
}

unsafe extern "system" fn unlock(_: u64) {}

unsafe extern "system" fn select(_: u64) -> u32 {
    REPLAY.with_borrow(|state| state.as_ref().map_or(0, |s| s.selected))
}

unsafe extern "system" fn set_morton(_: u64, _: u8) {}

unsafe extern "system" fn prebuild(_: u64, input: *const u8, _: u64, sizes: *mut u8) {
    REPLAY.with_borrow_mut(|state| {
        if let Some(state) = state {
            // SAFETY: the verified call passes its own readable inputs and
            // a writable size record, each 24 bytes.
            unsafe {
                state.input = Some(input.cast::<[u8; INPUTS]>().read_unaligned());
                std::ptr::copy_nonoverlapping(state.sizes.as_ptr(), sizes, state.sizes.len());
            }
        }
    });
}

unsafe extern "system" fn fill(dst: *mut u8, byte: i32, len: usize) -> *mut u8 {
    // SAFETY: the original TLAS prebuild calls memset on its 64-byte record.
    unsafe { dst.write_bytes(byte as u8, len) };
    dst
}

fn install_shims(image: &LoadedImage) -> Result<()> {
    let base = image.base();
    ensure!(read_local((base + ENTRY as usize) as u64, SIGNATURE.len())? == SIGNATURE,
        "scene prebuild entry bytes differ");
    for ((site, target), shim) in [
        (ALLOCATE, allocate as *const ()),
        (LOCK, lock as *const ()),
        (UNLOCK, unlock as *const ()),
        (SELECT, select as *const ()),
    ] {
        // SAFETY: all four entries are the verified call sites of the original
        // TLAS prebuild. Their shims provide only the corresponding boundary.
        unsafe { callhook::substitute_call(base + site, base + target, shim as usize) }?;
    }
    for (rva, shim) in [(MEMSET, fill as *const ()), (SDK_MORTON, set_morton as *const ()), (SDK_PREBUILD, prebuild as *const ())] {
        set_global(image, rva, &(shim as u64).to_le_bytes())?;
    }
    Ok(())
}

fn run_original(snapshot: &mut Snapshot, scene: &Scene, image: &LoadedImage) -> Result<([u8; INPUTS], Vec<u8>)> {
    ensure!(snapshot.witness.len() >= WITNESS_PREFIX, "scene witness header is incomplete");
    let selected = word(&snapshot.witness[..8]) as usize;
    let lock_addr = word(&snapshot.witness[8..16]);
    let cpu = word(&snapshot.witness[16..24]);
    let extent = word(&snapshot.witness[24..32]) as usize;
    ensure!(selected < scene.backing.len() && scene.backing[selected] != 0, "invalid backing index");
    ensure!(extent == (scene.count * INSTANCE).min(scene.capacity), "invalid instance buffer extent");
    let membership = word(&scene.request[24..32]);
    let needed = scene.rows.chunks_exact(ROW)
        .filter(|row| (membership & (word(&row[72..80]) >> 24)) << 29 != 0)
        .count();
    ensure!(needed <= extent / INSTANCE, "instance writes exceed the captured buffer");

    let mut reply = snapshot.read(lock_addr, LOCK_BYTES)?;
    ensure!(word(&reply[..8]) == cpu, "lock address differs from its witness");
    let mut frame = Frame::restore(snapshot)?;
    let cpu_mapped = frame.address(cpu, extent)?;
    reply[..8].copy_from_slice(&cpu_mapped.to_le_bytes());
    let req = snapshot.args[0];
    let rows = frame.address(word(&scene.request[..8]), scene.count * ROW)?;
    let object = frame.address(scene.object, 40)?;
    frame.write(req, &rows.to_le_bytes())?;
    frame.write(req + 8, &object.to_le_bytes())?;
    for (index, &address) in scene.backing.iter().enumerate() {
        if address != 0 {
            let at = frame.address(address, 64)?;
            frame.write(scene.object + 8 * index as u64, &at.to_le_bytes())?;
        }
    }
    let existing = if scene.existing == 0 { 0 } else { frame.address(scene.existing, RECORD)? };
    frame.write(req + 32, &existing.to_le_bytes())?;
    let mut storage = Box::new(Prebuild([0; RECORD]));
    let allocated = storage.0.as_mut_ptr() as u64;
    let sizes = snapshot.witness[32..56].try_into().context("missing size witness")?;
    let arg = frame.address(req, REQUEST)?;
    install_shims(image)?;
    REPLAY.set(Some(Replay { storage, lock: reply, selected: selected as u32, sizes, input: None }));
    // SAFETY: verified entry and direct call sites, checked TLAS request,
    // owned row and output buffers, and bound CPU-only dependencies.
    let result = unsafe {
        let original: unsafe extern "system" fn(u64) -> u64 = std::mem::transmute(image.base() + ENTRY as usize);
        original(arg)
    };
    let replay = REPLAY.take().context("scene replay state disappeared")?;
    ensure!(result == if existing == 0 { allocated } else { existing }, "unexpected title prebuild storage");
    let observed = replay.input.context("original scene prebuild did not reach SDK sizing")?;
    let actual = word(&observed[8..12]) as usize;
    ensure!(actual <= extent / INSTANCE, "original CPU output count exceeds replay buffer");
    Ok((observed, frame.read(cpu, extent)?[..actual * INSTANCE].to_vec()))
}

fn instance_flags(bits: u8) -> u8 {
    let opacity = if bits & 1 != 0 { 4 } else if bits & 2 != 0 { 8 } else { 0 };
    let facing = if bits & 4 != 0 { 1 } else if bits & 8 != 0 { 2 } else { 0 };
    opacity | facing | if bits & 16 != 0 { 0xc0 } else { 0 }
}

fn native_instances(rows: &[u8], membership: u64) -> Vec<u8> {
    // RT8's scene input projection, in SDK instance byte order and retaining
    // the source BLAS VA as the logical address before native translation.
    let mut instances = Vec::new();
    for row in rows.chunks_exact(ROW) {
        let packed = word(&row[72..80]);
        if (packed >> 24) & membership & MASK == 0 {
            continue;
        }
        for i in 0..12 {
            let offset = 16 * (i % 4) + 4 * (i / 4);
            instances.extend(&row[offset..offset + 4]);
        }
        instances.extend(&row[64..68]);
        let control = (packed as u32 & 0xFF_FFFF) | (u32::from(instance_flags((packed >> 59) as u8)) << 24);
        instances.extend(control.to_le_bytes());
        instances.extend(&row[80..88]);
    }
    instances
}

pub fn run(snapshot: &mut Snapshot, image: &LoadedImage) -> Result<()> {
    let scene = inspect(snapshot)?;
    let (inputs, truth) = run_original(snapshot, &scene, image)?;
    let expected = native_instances(&scene.rows, word(&scene.request[24..32]));
    let selection = word(&snapshot.witness[..8]) as usize;
    let backing = snapshot.read(scene.backing[selection], 64)?;
    let flags = [8, 0, 4, 0][((word(&scene.request[16..20]) >> 26) & 3) as usize];
    let mut differences = 0;
    for (field, actual, candidate) in [
        ("type", word(&inputs[..4]), 0),
        ("build flags", word(&inputs[4..8]), flags),
        ("instance count", word(&inputs[8..12]), (expected.len() / INSTANCE) as u64),
        ("layout", word(&inputs[12..16]), 0),
        ("instance backing VA", word(&inputs[16..24]), word(&backing[56..64])),
    ] {
        if actual != candidate {
            differences += 1;
            println!("SDK input {field} console={actual:#x} native={candidate:#x}");
        }
    }
    for (index, (a, b)) in truth.chunks_exact(INSTANCE).zip(expected.chunks_exact(INSTANCE)).enumerate() {
        for (field, range) in (0..12).map(|i| ("transform", 4*i..4*i+4))
            .chain([("instance ID", 48..51), ("mask", 51..52), ("contribution", 52..55),
                ("instance flags", 55..56), ("BLAS VA", 56..64)])
        {
            if a[range.clone()] != b[range.clone()] {
                differences += 1;
                println!("instance {index} {field} byte {} console={:#x} native={:#x}",
                    range.start, word(&a[range.clone()]), word(&b[range.clone()]));
            }
        }
    }
    let agrees_live = inputs == snapshot.witness[72..96] && truth == snapshot.witness[WITNESS_PREFIX..];
    println!("original CPU {ENTRY:#x} scene_rows={} instances={} compared_instance_fields={} differences={differences} agrees_live={agrees_live}",
        scene.count, truth.len() / INSTANCE, 17 * (truth.len().min(expected.len()) / INSTANCE));
    ensure!(agrees_live, "replayed engine outputs differ from the live witness");
    ensure!(differences == 0, "scene inputs or instances differ");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_scene_projection_keeps_word_bits_and_filters_membership() {
        let mut rows = [0u8; 3 * ROW];
        for (index, row) in rows.chunks_exact_mut(ROW).enumerate() {
            for i in 0..16 {
                row[i * 4..i * 4 + 4].copy_from_slice(&(0x7FC0_0000u32 + i as u32).to_le_bytes());
            }
            row[64..68].copy_from_slice(&0xA100_0102u32.to_le_bytes());
            let packed = (1u64 << (24 + index)) | (0b10101u64 << 59) | index as u64;
            row[72..80].copy_from_slice(&packed.to_le_bytes());
            row[80..88].copy_from_slice(&(0x1234_5678u64 + index as u64).to_le_bytes());
        }
        let projected = native_instances(&rows, 0b110);
        assert_eq!(projected.len(), 2 * INSTANCE);
        assert_eq!(word(&projected[4..8]), 0x7FC0_0004);
        assert_eq!(word(&projected[16..20]), 0x7FC0_0001);
        assert_eq!(word(&projected[48..52]), 0xA100_0102);
        assert_eq!(word(&projected[52..56]), 0xC500_0001);
        assert_eq!(word(&projected[56..64]), 0x1234_5679);
        assert_eq!(word(&projected[INSTANCE + 52..INSTANCE + 56]), 0xC500_0002);
    }
}
