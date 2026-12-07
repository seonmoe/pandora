//! Retail 1.0.2.1 scene prebuild and frame recorder boundaries. The
//! recorder owns its argument arrays only until the original call returns.

use std::cell::RefCell;
use std::sync::OnceLock;
use victory_gpu::dxr::engine::{self, SceneRequest};
use victory_loader::callhook::{self, Regs};

const PREBUILD_THUNK: usize = 0x4EE1860;
const PREBUILD: usize = 0x75480;
const RETIRE_THUNK: usize = 0xBFAFA0;
const RETIRE: usize = 0xBFAFB0;
const BUILD_SLOT: usize = 0x2E0;
const RECORDERS: [(usize, usize); 2] = [(0x61ECFC0, 0x2A1AD0), (0x61ED2C0, 0x24920E0)];
type Record = extern "system" fn(u64, u64, u64, u64, u32, u64, u64, u8);
static IMAGE: OnceLock<usize> = OnceLock::new();
static RETURN: OnceLock<usize> = OnceLock::new();

thread_local! {
    static REQUESTS: RefCell<Vec<(u64, SceneRequest)>> = const { RefCell::new(Vec::new()) };
}

unsafe extern "C" fn prebuild(regs: *mut Regs) {
    // SAFETY: the thunk provides this prebuild call's arguments and return.
    let regs = unsafe { &mut *regs };
    if engine_active() && let Some(&stub) = RETURN.get()
        && let Some(request) = engine::capture_scene_request(regs.rcx)
    {
        REQUESTS.with_borrow_mut(|pending| pending.push((regs.ret, request)));
        regs.ret = stub as u64;
    }
}

unsafe extern "C" fn prebuilt(record: u64, slot: *mut u64) {
    let Some((back, request)) = REQUESTS.with_borrow_mut(Vec::pop) else {
        std::process::abort();
    };
    // SAFETY: the after stub provides the original return-address slot.
    unsafe { slot.write(back) };
    if record != 0 {
        engine::publish_scene_request(record, request);
    }
}

unsafe extern "C" fn retire(regs: *mut Regs) {
    // SAFETY: the first argument is the engine's full AS allocation VA.
    engine::retire(unsafe { (*regs).rcx });
}

fn engine_active() -> bool {
    IMAGE.get().is_some()
}

extern "system" fn build<const PATH: usize>(context: u64, records: u64, destinations: u64,
    updates: u64, count: u32, scratch: u64, extent: u64, bottom: u8,
) {
    let Some(&base) = IMAGE.get() else { std::process::abort() };
    // SAFETY: the original slot was verified for this mapped build and
    // both entries use this exact Win64 signature.
    let original: Record = unsafe { std::mem::transmute(base + RECORDERS[PATH].1) };
    let record = || original(context, records, destinations, updates, count, scratch, extent, bottom);
    if bottom == 0 {
        engine::with_recorded_scenes(records, destinations, count, record);
    } else {
        record();
    }
}

/// # Safety
/// The verified retail image is mapped and its threads have not started.
pub unsafe fn install(base: usize, size: usize) {
    let slots = RECORDERS.map(|(table, entry)| (table + BUILD_SLOT, base + entry));
    for (slot, entry) in slots {
        // SAFETY: bounds are checked before reading the mapped vtable.
        if slot + size_of::<usize>() > size || unsafe { ((base + slot) as *const usize).read_unaligned() } != entry {
            tracing::warn!(slot = format_args!("{slot:#x}"), "engine RT recorder slot differs");
            return;
        }
    }
    let stub = match callhook::after_stub(prebuilt) {
        Ok(stub) => stub,
        Err(error) => {
            tracing::warn!(%error, "engine RT prebuild return stub failed");
            return;
        }
    };
    // SAFETY: the mapped branch is checked by the loader before patching it.
    if let Err(error) = unsafe { callhook::redirect_jump(base + PREBUILD_THUNK, base + PREBUILD, prebuild) } {
        tracing::warn!(%error, "engine RT prebuild thunk differs");
        return;
    }
    // SAFETY: the same branch verification applies to this allocation thunk.
    if let Err(error) = unsafe { callhook::redirect_jump(base + RETIRE_THUNK, base + RETIRE, retire) } {
        tracing::warn!(%error, "engine RT retirement thunk differs");
        return;
    }
    let _ = IMAGE.set(base);
    for ((slot, entry), wrapper) in slots.into_iter().zip([build::<0> as Record, build::<1>]) {
        // SAFETY: these are pointer-sized, verified slots in a quiescent image.
        if let Err(error) = unsafe {
            callhook::patch_bytes(base + slot, &entry.to_le_bytes(), &(wrapper as usize).to_le_bytes())
        } {
            tracing::warn!(%error, slot = format_args!("{slot:#x}"), "engine RT recorder hook failed");
            return;
        }
    }
    let _ = RETURN.set(stub);
    engine::enable();
    tracing::info!("engine RT scene and build hand-offs installed");
}
