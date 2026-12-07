//! Diagnostic observers for table-only state writes on console build 1.0.2.1.
//! The 9-bit side ledger records a producer's final state for submit. The submit owner copies
//! it into its state-table column through +0x4DA9C70, which also handles recording-time clears.

use super::{BASE, epoch, shadow_on, shape};
use victory_gpu::pandora_native_adapt::{shadow, states::Selector};
use victory_loader::callhook::{Before, Regs};

const COMMIT_CONTEXT: usize = 0x75DEFE8;
const STATE_TABLE: usize = 0xA943AC0;

pub(super) const HOOKS: &[(usize, &[u8], Before)] = &[
    (0x4DA9C70, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x53], state_store),
    (0x4DBE340, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55], side_record),
    (0x1088A0, &[0x56, 0x48, 0x83, 0xEC, 0x20], retire),
];

/// # Safety
/// `ctx` is a live engine context.
pub(super) unsafe fn column(ctx: u64) -> u32 {
    // SAFETY: this is the table-column index of the caller's context.
    unsafe { ((ctx as usize + 0x12190) as *const u32).read() }
}

pub(super) fn commit_context() -> u64 {
    // SAFETY: BASE is set for the verified mapped image and this is its aligned context global.
    BASE.get().map_or(0, |base| unsafe { ((base + COMMIT_CONTEXT) as *const u64).read() })
}

/// Confirms the emitter's full state word against the selected live table entries.
///
/// # Safety
/// The emitter still owns the object and context. Only state-table emitter call sites may
/// call this; the queue's marker-copy helper also calls the emitters with literal states.
pub(super) unsafe fn table_sample(
    caller: usize, object: u64, index: u32, epoch: u32, texture: bool, selector: Selector, old: u32,
) -> Option<[u64; 3]> {
    if !matches!(caller, 0x4DBE2E9 | 0x4DBE4A9) || index >= 12 {
        return None;
    }
    let base = *BASE.get()?;
    // SAFETY: this is a live object at the verified table-driven emitter call. Its table id
    // is one-based, the table is shared, and the caller owns this column of the allocation.
    unsafe {
        let id = (object as *const u8).add(0x12).cast::<u16>().read_unaligned().checked_sub(1)?;
        let table = ((base + STATE_TABLE) as *const *const *const u8).read();
        if table.is_null() {
            return None;
        }
        let entry = table.add(usize::from(id)).read();
        if entry.is_null() {
            return None;
        }
        let count = usize::from(entry.add(0x80).cast::<u16>().read_unaligned());
        let row = entry.add(0x84 + 8 * count * index as usize);
        let mut sample = [0; 3];
        let mut check = |sub: usize| {
            let slot = row.add(8 * sub).cast::<u32>();
            sample[usize::from(slot.read_unaligned() != old)] += 1;
            sample[2] += u64::from(slot.add(1).read_unaligned() != epoch);
        };
        if selector.whole() || !texture {
            for sub in 0..count {
                check(sub);
            }
        } else {
            let stride = usize::from(selector.w[2] >> 12);
            let mip = usize::from(selector.first_mip());
            let slice = usize::from(selector.first_slice());
            let mips = usize::from(selector.mips());
            let slices = usize::from(selector.slices());
            if mips == 0 || slices == 0 || mip + mips > stride || (slice + slices - 1) * stride + mip + mips > count {
                return None;
            }
            for layer in slice..slice + slices {
                for level in mip..mip + mips {
                    check(layer * stride + level);
                }
            }
        }
        Some(sample)
    }
}

unsafe extern "C" fn state_store(regs: *mut Regs) {
    if !shadow_on() {
        return;
    }
    // SAFETY: the saved entry registers identify the table column, epoch, live object and
    // selector. The fifth argument is at the original stack pointer + 0x28.
    unsafe {
        let r = &*regs;
        if r.r8 == 0 || r.r9 == 0 {
            return;
        }
        let (index, stamp, object) = (r.rcx as u32, r.rdx as u32, r.r8);
        let sel = Selector::from_bytes((r.r9 as *const [u8; 6]).read_unaligned());
        let stack = std::ptr::addr_of!(r.ret) as usize;
        let word = ((stack + 0x28) as *const u16).read_unaligned();
        let ctx = commit_context();
        let commit = (ctx != 0 && column(ctx) == index && epoch(ctx) == stamp).then_some(ctx);
        let shape = shape(object);
        shadow::with(|s| s.silent_store(index, stamp, commit, object, shape, sel, word));
    }
}

unsafe extern "C" fn side_record(_: *mut Regs) {
    if shadow_on() {
        shadow::with(shadow::Shadow::side_record);
    }
}

unsafe extern "C" fn retire(regs: *mut Regs) {
    if shadow_on() {
        // SAFETY: the saved entry rcx is the object whose table slot is being retired.
        let object = unsafe { (*regs).rcx };
        shadow::with(|s| s.retire(object));
    }
}
