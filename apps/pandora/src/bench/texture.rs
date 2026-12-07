//! Streaming publication runs to the view creation edge. The live witness
//! also records the mip request consumed by the native texture publisher.

use super::{RECORDER, snapshot::{Frame, Snapshot, read_local, set_global}, word};
use anyhow::{Context, Result, ensure};
use std::cell::{Cell, RefCell};
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering::Relaxed};
use victory_loader::{LoadedImage, callhook::{self, Regs}};

pub const ENTRY: u32 = 0x43C4BF0;
const SIGNATURE: &[u8] = &[0x56, 0x57, 0x55, 0x53, 0x0F, 0xB7, 0x41, 0x06];
const LIVE: u64 = 0x9C3E108;
const LAYOUT: u64 = 0x9C3E1D0;
const REBUILD: (usize, usize) = (0x43C4D8B, 0x555EB70);
const VIEW: (usize, usize) = (0x555EB8F, 0x4ECC510);
const OBJECT_BYTES: usize = 0x48;
const LAYOUT_BYTES: usize = 56;
const LIMIT: u32 = 8;
const ABSENT: u64 = u64::MAX;

struct Texture {
    slot_index: u64,
    slot: u64,
    layout: u64,
    object: u64,
    view: u64,
    mips: u8,
}

fn inspect(snapshot: &mut Snapshot) -> Result<Texture> {
    let [asset, recipe, ..] = snapshot.args;
    let asset = snapshot.read(asset, 8)?;
    let recipe = snapshot.read(recipe, 16)?;
    let slot_index = word(&asset[6..8]);
    let table = word(&snapshot.read(snapshot.global(LIVE)?, 8)?);
    let slot = table.checked_add(16 * slot_index).context("live texture slot overflow")?;
    let object = word(&snapshot.read(slot, 16)?[..8]);
    let header = snapshot.read(object, OBJECT_BYTES)?;
    let view = word(&header[40..48]);
    snapshot.read(view, 32)?;
    let layout = LAYOUT + LAYOUT_BYTES as u64 * (word(&asset[..4]) & 0xFFF);
    let layout_bytes = snapshot.read(snapshot.global(layout)?, LAYOUT_BYTES)?;
    let request = word(&recipe[..8]);
    let config = word(&layout_bytes[4..8]);
    if request & 7 != 0 && (config >> 24) & 7 >= request >> 61 {
        let mip = i64::try_from(config & 7)? - i64::try_from(request >> 61)?
            + i64::from(word(&layout_bytes[..4]) >= 0x1000_0000);
        ensure!(mip >= 0 && 32 + mip * 2 + 2 <= LAYOUT_BYTES as i64, "publication reads outside the layout row");
    }
    Ok(Texture { slot_index, slot, layout, object, view, mips: header[66] })
}

#[derive(Clone, Copy, Default)]
struct Delivery {
    rebuild: Option<(u32, u32)>,
    view: Option<(u32, u32)>,
}

struct Pending {
    snapshot: Snapshot,
    texture: Texture,
    back: u64,
    delivery: Delivery,
}

static AFTER: OnceLock<usize> = OnceLock::new();
static ATTEMPTS: AtomicU32 = AtomicU32::new(0);
static SAVED: AtomicU32 = AtomicU32::new(0);

thread_local! {
    static LIVE_PENDING: RefCell<Option<Pending>> = const { RefCell::new(None) };
    static DELIVERY: Cell<Delivery> = Cell::new(Delivery { rebuild: None, view: None });
    static REBUILD_FN: Cell<usize> = const { Cell::new(0) };
}

pub fn install(base: usize) -> Result<()> {
    if !victory_hle::pandora_engine_tex::asked() {
        return Ok(());
    }
    let _ = AFTER.set(callhook::after_stub(returned)?);
    ensure!(victory_hle::pandora_engine_tex::set_bench_observer(enter, native_view), "texture bench already configured");
    // SAFETY: this is the checked tail branch of the quiescent supported image.
    unsafe { callhook::redirect_jump(base + REBUILD.0, base + REBUILD.1, live_rebuild) }?;
    Ok(())
}

fn enter(regs: &mut Regs) {
    let (Some(recorder), Some(&after)) = (RECORDER.get(), AFTER.get()) else { return };
    if SAVED.load(Relaxed) >= LIMIT || ATTEMPTS.load(Relaxed) >= 512 || LIVE_PENDING.with_borrow(Option::is_some) {
        return;
    }
    let attempt = ATTEMPTS.fetch_add(1, Relaxed);
    let mut snapshot = Snapshot::live(ENTRY, [regs.rcx, regs.rdx, regs.r8, regs.r9], recorder.image);
    match inspect(&mut snapshot) {
        Ok(texture) => {
            LIVE_PENDING.set(Some(Pending { snapshot, texture, back: regs.ret, delivery: Delivery::default() }));
            regs.ret = after as u64;
        }
        Err(error) if attempt < 4 => eprintln!("bench texture entry: {error:#}"),
        Err(_) => {}
    }
}

unsafe extern "C" fn live_rebuild(regs: *mut Regs) {
    // SAFETY: redirect_jump passes the register frame of the original tail call.
    let regs = unsafe { &*regs };
    LIVE_PENDING.with_borrow_mut(|pending| {
        if let Some(pending) = pending && regs.rcx == pending.texture.object {
            pending.delivery.rebuild = Some((regs.rdx as u32, regs.r8 as u32));
        }
    });
}

fn native_view(object: u64, selector: u32, first: u32, _: u8) {
    LIVE_PENDING.with_borrow_mut(|pending| {
        if let Some(pending) = pending && object == pending.texture.object {
            pending.delivery.view = Some((selector, first));
        }
    });
}

unsafe extern "C" fn returned(_: u64, slot: *mut u64) {
    let Some(pending) = LIVE_PENDING.take() else { std::process::abort() };
    // SAFETY: the loader return stub passes its live return-address slot.
    unsafe { slot.write(pending.back) };
    if let Err(error) = save(pending) {
        eprintln!("bench texture witness: {error:#}");
    }
}

fn save(mut pending: Pending) -> Result<()> {
    let Some(recorder) = RECORDER.get() else { return Ok(()) };
    if pending.delivery.rebuild.is_some() && pending.delivery.view.is_none() {
        // Empty-resource publications route through a typed-null copy and
        // cache writeback, which this CPU view-creation cohort doesn't need.
        return Ok(());
    }
    let Ok(index) = SAVED.fetch_update(Relaxed, Relaxed, |n| (n < LIMIT).then_some(n + 1)) else { return Ok(()) };
    let recipe = read_local(pending.snapshot.args[1], 16)?;
    let slot = read_local(pending.texture.slot, 16)?;
    let object = read_local(pending.texture.object, OBJECT_BYTES)?;
    let delivery = pending.delivery;
    let witness = &mut pending.snapshot.witness;
    witness.extend(pack(delivery.rebuild).to_le_bytes());
    witness.extend(pack(delivery.view).to_le_bytes());
    witness.extend(&recipe[8..16]);
    witness.extend(&slot[8..16]);
    witness.extend(&object[8..14]);
    witness.extend(&object[24..32]);
    let file = recorder.dir.join(format!("texture-{}-{index:02}.bench", std::process::id()));
    pending.snapshot.save(&file)?;
    eprintln!("bench captured {}", file.display());
    Ok(())
}

fn pack(pair: Option<(u32, u32)>) -> u64 {
    pair.map_or(ABSENT, |(a, b)| u64::from(a) | (u64::from(b) << 32))
}

unsafe extern "system" fn rebuild(object: u64, mode: u32, selector: u32) -> u64 {
    let mut at = DELIVERY.get();
    at.rebuild = Some((mode, selector));
    DELIVERY.set(at);
    if !read_local(object + 8, 4).is_ok_and(|bytes| word(&bytes) != 0) {
        return 0;
    }
    // SAFETY: the caller checked the original wrapper and provided its live
    // restored object. The populated branch ends at the audited view shim.
    unsafe {
        let original: unsafe extern "system" fn(u64, u32, u32) -> u64 = std::mem::transmute(REBUILD_FN.get());
        original(object, mode, selector)
    }
}

unsafe extern "system" fn view(_: u64, selector: u32, mode: u32) -> u64 {
    let mut at = DELIVERY.get();
    at.view = Some((selector, mode));
    DELIVERY.set(at);
    0
}

pub fn run(snapshot: &mut Snapshot, image: &LoadedImage) -> Result<()> {
    ensure!(snapshot.witness.len() == 46, "texture witness size differs");
    let input = inspect(snapshot)?;
    let base = image.base();
    let entry = base + ENTRY as usize;
    ensure!(read_local(entry as u64, SIGNATURE.len())? == SIGNATURE, "streaming entry bytes differ");
    ensure!(read_local((base + REBUILD.1) as u64, 5)? == [0x56, 0x48, 0x83, 0xEC, 0x30],
        "view wrapper entry bytes differ");
    let mut frame = Frame::restore(snapshot)?;
    let [asset, recipe, ..] = snapshot.args;
    let object = frame.address(input.object, OBJECT_BYTES)?;
    let slot = frame.address(input.slot, 16)?;
    let view_object = frame.address(input.view, 32)?;
    let table_base = slot.checked_sub(input.slot_index * 16).context("invalid replay texture base")?;
    frame.write(input.slot, &object.to_le_bytes())?;
    frame.write(input.object + 40, &view_object.to_le_bytes())?;
    set_global(image, LIVE, &table_base.to_le_bytes())?;
    set_global(image, input.layout, frame.read(snapshot.global(input.layout)?, LAYOUT_BYTES)?)?;
    // SAFETY: the five-byte branch checks and the retail fingerprint certify
    // the two tail-call ABIs. The substituted ends only observe arguments.
    unsafe {
        callhook::substitute_jump(base + REBUILD.0, base + REBUILD.1, rebuild as *const () as usize)?;
        callhook::substitute_jump(base + VIEW.0, base + VIEW.1, view as *const () as usize)?;
    }
    let first = frame.address(asset, 8)?;
    let second = frame.address(recipe, 16)?;
    DELIVERY.set(Delivery::default());
    REBUILD_FN.set(base + REBUILD.1);
    // SAFETY: the exact entry is verified, all the ranges it reads are
    // restored, and the original view wrapper stops at the GPU boundary.
    unsafe {
        let original: unsafe extern "system" fn(u64, u64) -> u64 = std::mem::transmute(entry);
        original(first, second);
    }
    let delivery = DELIVERY.take();
    REBUILD_FN.set(0);
    let witness = &snapshot.witness;
    let native_request = delivery.view.map(|(selector, _)| {
        let first = if selector == 15 { u32::from(input.mips).wrapping_sub(1) } else { selector };
        (selector, first)
    });
    let mut differences = 0;
    for (field, actual, expected) in [
        ("rebuild mode and selector", pack(delivery.rebuild), word(&witness[..8])),
        ("view creation mode", delivery.view.map_or(ABSENT, |(_, mode)| u64::from(mode)),
            if word(&witness[8..16]) == ABSENT { ABSENT } else { word(&witness[..4]) }),
        ("native view selector and first mip", pack(native_request), word(&witness[8..16])),
        ("released backing", word(frame.read(recipe + 8, 8)?), word(&witness[16..24])),
        ("publication counters", word(frame.read(input.slot + 8, 8)?), word(&witness[24..32])),
        ("resource count and stride flags", word(frame.read(input.object + 8, 6)?), word(&witness[32..38])),
        ("active backing", word(frame.read(input.object + 24, 8)?), word(&witness[38..46])),
    ] {
        if actual != expected {
            differences += 1;
            println!("texture {field} console={actual:#x} live={expected:#x}");
        }
    }
    println!("original CPU {ENTRY:#x} texture selector={:?} first_mip={:?} compared_fields=7 differences={differences}",
        delivery.view.map(|(selector, _)| selector), native_request.map(|(_, first)| first));
    ensure!(differences == 0, "texture publication differs");
    Ok(())
}
