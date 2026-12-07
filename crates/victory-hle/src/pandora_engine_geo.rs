//! Engine geometry resource and placed read-only view boundaries for the
//! retail console build 1.0.2.1 image. The lock hooks for the same build live in
//! `pandora_lockhook`, and the completion workers tell the GPU after the bytes land.

use std::cell::RefCell;
use std::sync::OnceLock;
use victory_gpu::pandora_engine_geo;
pub use victory_gpu::pandora_engine_geo::asked;
use victory_loader::callhook::{self, Before, Regs};

const CREATE: usize = 0x6DC20;
const DESTROY: usize = 0x4FAFD60;
const PLACED_BUFFER_RETURN: usize = 0x4EC5496;
const GRAPHICS_VIEW: usize = 0x4E32500;
const COMPUTE_VIEW: usize = 0x4D9DCE0;
const CPU_BASE: usize = 0x9E1DAC0;
const POOL_BYTES: usize = 0x9E1DAC8;
const GPU_BASE: usize = 0x9E1DAD0;

const CREATE_BYTES: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57];
const DESTROY_BYTES: &[u8] = &[0x56, 0x48, 0x83, 0xEC, 0x20];
const VIEW_BYTES: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];

static IMAGE: OnceLock<usize> = OnceLock::new();
static RETURN: OnceLock<usize> = OnceLock::new();

struct Construction {
    object: u64,
    initial_bytes: u64,
    placed_cpu: u64,
}

thread_local! {
    static CREATING: RefCell<Vec<(u64, Construction)>> = const { RefCell::new(Vec::new()) };
}

/// Read the live engine pool after its globals have been initialised.
fn pool() {
    let Some(&base) = IMAGE.get() else { return };
    streaming_windows(base);
}

pub(crate) fn streaming_windows(base: usize) {
    // SAFETY: the audited globals lie within the mapped retail image.
    unsafe {
        pandora_engine_geo::windows(
            ((base + CPU_BASE) as *const u64).read_unaligned(),
            ((base + GPU_BASE) as *const u64).read_unaligned(),
            ((base + POOL_BYTES) as *const u64).read_unaligned(),
        );
    }
}

pub(crate) fn storage_enabled() -> bool {
    let Some(&base) = IMAGE.get() else { return false };
    streaming_windows(base);
    true
}

pub(crate) fn publish_lock(record: u64, caller: u64, at: usize, bytes: usize) {
    let Some(&base) = IMAGE.get() else { return };
    // SAFETY: the successful lock has just returned this live buffer header.
    let flags = unsafe {
        let owner = ((record + 0x30) as *const u64).read_unaligned();
        if owner == 0 { return }
        ((owner + 0x10) as *const u16).read_unaligned()
    };
    if flags & 0x1F80 == 0x980 {
        return;
    }
    pool();
    let rva = (caller as usize).wrapping_sub(base);
    let persistent = (0x7063A0..0x70646D).contains(&rva) || (0x3A01190..0x3A0143B).contains(&rva);
    pandora_engine_geo::locked(record, at, bytes, persistent);
}

unsafe extern "C" fn create(regs: *mut Regs) {
    // SAFETY: the trampoline provides saved argument registers.
    let regs = unsafe { &mut *regs };
    if let Some(&stub) = RETURN.get() {
        // SAFETY: the optional initialization record belongs to this call.
        let (initial_bytes, placed_cpu) = unsafe {
            if regs.rdx == 0 {
                (0, 0)
            } else if IMAGE.get().is_some_and(|&base| regs.ret as usize == base + PLACED_BUFFER_RETURN) {
                // The placement routine passes its relocated CPU pointer in
                // the external-backing field, after fixing up the header.
                (0, ((regs.rdx + 16) as *const u64).read_unaligned())
            } else if (regs.rdx as *const u64).read_unaligned() != 0
                && ((regs.rdx + 16) as *const u64).read_unaligned() == 0
            {
                (((regs.rdx + 8) as *const u64).read_unaligned(), 0)
            } else {
                (0, 0)
            }
        };
        CREATING.with_borrow_mut(|pending| pending.push((regs.ret, Construction { object: regs.rcx, initial_bytes, placed_cpu })));
        regs.ret = stub as u64;
    }
}

unsafe extern "C" fn created(rax: u64, slot: *mut u64) {
    let Some((back, entry)) = CREATING.with_borrow_mut(Vec::pop) else {
        std::process::abort();
    };
    // SAFETY: the trampoline's slot for the original return address.
    unsafe { slot.write(back) };
    if rax & 0xFF == 0 {
        return;
    }
    let object = entry.object;
    // SAFETY: successful construction returns before the caller can retire
    // the buffer. This leaf takes the header filled by the engine's setup.
    let (count, stride, usage, flags, gpu) = unsafe {
        (
            ((object + 8) as *const u32).read_unaligned(),
            ((object + 12) as *const u16).read_unaligned() & 0xFFF,
            ((object + 14) as *const u16).read_unaligned(),
            ((object + 16) as *const u16).read_unaligned(),
            ((object + 56) as *const u64).read_unaligned(),
        )
    };
    let bytes = u64::from(count) * u64::from(stride);
    let read_only_gpu = usage & 0x06 == 0 && flags & 0x2058 == 0;
    if entry.placed_cpu != 0
        && ((usage == 0x0009 && flags & 0x3F84 == 0x1600)
            || (read_only_gpu && usage & 0x81 != 0))
    {
        pool();
        pandora_engine_geo::placed_raw_root(object, entry.placed_cpu, gpu, bytes);
    } else if read_only_gpu
        && (usage & 0x87 == 0x80 || (usage & 0x81 != 0 && entry.initial_bytes == bytes && bytes > 0))
    {
        pool();
        pandora_engine_geo::created(object, gpu, bytes, entry.initial_bytes == bytes);
    }
}

unsafe extern "C" fn destroy(regs: *mut Regs) {
    // SAFETY: the destructor's `this` is in the saved RCX.
    pandora_engine_geo::destroyed(unsafe { (*regs).rcx });
}

unsafe extern "C" fn placed(regs: *mut Regs) {
    // SAFETY: R8/R9 are the placed view's address and byte extent at both
    // checked entries. The hooks do not alter any of the arguments.
    let regs = unsafe { &*regs };
    pool();
    pandora_engine_geo::placed(regs.r8, regs.r9);
}

/// Install byte-checked geometry boundaries for the verified retail build.
///
/// # Safety
/// The mapped image must remain live and title threads must be stopped.
pub unsafe fn install(base: usize, size: usize) {
    if size < GPU_BASE + size_of::<u64>() {
        return;
    }
    let hooks: [(usize, &[u8], Before); 4] = [
        (CREATE, CREATE_BYTES, create),
        (DESTROY, DESTROY_BYTES, destroy),
        (GRAPHICS_VIEW, VIEW_BYTES, placed),
        (COMPUTE_VIEW, VIEW_BYTES, placed),
    ];
    for (rva, bytes, _) in hooks {
        // SAFETY: checked against the mapped image's lower bound above.
        if unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } != bytes {
            tracing::warn!(rva = format_args!("{rva:#x}"), "engine geometry hook signature differs");
            return;
        }
    }
    let stub = match callhook::after_stub(created) {
        Ok(stub) => stub,
        Err(error) => {
            tracing::warn!(%error, "engine geometry return stub failed");
            return;
        }
    };
    for (rva, expected, hook) in hooks {
        // SAFETY: verified whole position-independent instructions. The
        // caller keeps the image quiescent throughout installation.
        if let Err(error) = unsafe { callhook::hook_entry(base + rva, expected, hook) } {
            tracing::warn!(%error, rva = format_args!("{rva:#x}"), "engine geometry hook installation failed");
            return;
        }
    }
    let _ = IMAGE.set(base);
    let _ = RETURN.set(stub);
    pandora_engine_geo::enable();
    tracing::info!("engine geometry: installed the retail buffer and placed view hooks");
}
