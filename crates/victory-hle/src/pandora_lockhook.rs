//! The title's CPU access to its buffers and texture levels, as publication
//! points for the page-pool buffers of the GPU side (`VICTORY_PAGEPOOL_NATIVE`,
//! `victory_gpu::cpu_locked` / `victory_gpu::cpu_unlocked`).
//!
//! console build 1.0.2.1 gives its CPU a pointer to a buffer or a texture level
//! only through one lock, title+0x5121690 (through the thunk +0x4DB7900 and
//! +0x5121550 too): for memory in its page pool it turns the graphics
//! window's address into the CPU window's (`lpAddress` + (address -
//! graphics base)), and stores the pointer at the lock record's +0, the
//! bytes at +0x18 (a dword), the resource header at +0x30, the mode at
//! +0x3C. Every lock that is let go ends in one unlock, title+0x4E8ABE0
//! (directly, through the thunk +0x4E8ABD0, or from the per-thread ring
//! +0x3A01190), which unmaps resources with a COM object and does nothing
//! else for the others: from that call on, what the CPU wrote is what the
//! GPU is to read (static IDA on the title, notes 2026-11-30 nv-pbuf). The
//! title's CPU writes its page-pool buffers through these pointers, which
//! no other publication point sees (run N145-PBV: tiles that differ from
//! RAM after the list ran).
//!
//! Both entries are hooked (their first instructions are position
//! independent): the lock on its return (the pointer is made inside it),
//! the unlock on entry.

use std::cell::RefCell;
use std::sync::OnceLock;

use victory_loader::callhook::{self, Regs};

mod readback;

/// title+0x5121690, the lock, and its first instructions (push r15, r14,
/// r13, r12).
const LOCK: usize = 0x0512_1690;
const LOCK_PROLOGUE: [u8; 8] = [0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
/// title+0x4E8ABE0, the unlock, and its first instructions (mov r8, rcx;
/// mov rcx, [rcx+10h]).
const UNLOCK: usize = 0x04e8_abe0;
const UNLOCK_PROLOGUE: [u8; 7] = [0x49, 0x89, 0xC8, 0x48, 0x8B, 0x49, 0x10];

/// The stub the lock returns to.
static RETURN: OnceLock<usize> = OnceLock::new();

thread_local! {
    /// The locks under way on this thread: the real return address and the
    /// record.
    static LOCKING: RefCell<Vec<(u64, u64)>> = const { RefCell::new(Vec::new()) };
}

/// The pointer and the bytes a lock record names.
///
/// # Safety
/// `record` is the title's lock record, as the lock fills it.
unsafe fn named(record: u64) -> (usize, usize) {
    // SAFETY: the caller's record: a pointer at +0, a dword at +0x18.
    unsafe {
        let at = (record as *const u64).read_unaligned();
        let len = ((record + 0x18) as *const u32).read_unaligned();
        (at as usize, len as usize)
    }
}

unsafe extern "C" fn lock_entered(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers; `rcx` is the lock record.
    let regs = unsafe { &mut *regs };
    if let Some(&stub) = RETURN.get()
        && regs.rcx != 0
    {
        LOCKING.with_borrow_mut(|l| l.push((regs.ret, regs.rcx)));
        regs.ret = stub as u64;
    }
}

unsafe extern "C" fn lock_returned(rax: u64, slot: *mut u64) {
    let Some((back, record)) = LOCKING.with_borrow_mut(Vec::pop) else {
        std::process::abort();
    };
    // SAFETY: the stub's slot for the real return address.
    unsafe { slot.write(back) };
    // The lock returns whether it gave a pointer.
    if rax & 0xff != 0 {
        // SAFETY: the record the lock just filled.
        let (at, len) = unsafe { named(record) };
        readback::locked(record, back, at, len);
        #[cfg(windows)]
        crate::pandora_engine_geo::publish_lock(record, back, at, len);
        victory_gpu::cpu_locked(record as usize, at, len);
    }
}

unsafe extern "C" fn unlock_entered(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers; `rcx` is the lock record.
    let record = unsafe { (*regs).rcx };
    if record != 0 {
        // SAFETY: the record its lock filled.
        let (at, len) = unsafe { named(record) };
        #[cfg(windows)]
        victory_gpu::pandora_engine_geo::unlocked(record);
        victory_gpu::cpu_unlocked(record as usize, at, len);
    }
}

/// Hooks the lock and the unlock if the GPU side wants them.
///
/// # Safety
/// `base` is the mapped title image (`size` bytes) and no title thread runs
/// yet.
pub unsafe fn install(base: usize, size: usize, verified_readers: bool) -> bool {
    victory_gpu::title_image(base, size);
    let publish = victory_gpu::lock_hooks_wanted();
    #[cfg(windows)]
    let publish = publish || verified_readers && victory_gpu::pandora_engine_geo::asked();
    if !publish && !verified_readers {
        return false;
    }
    let fits = |rva: usize, bytes: &[u8]| {
        rva + bytes.len() <= size
            // SAFETY: inside the mapped image.
            && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } == bytes
    };
    if !fits(LOCK, &LOCK_PROLOGUE) || (publish && !fits(UNLOCK, &UNLOCK_PROLOGUE)) {
        tracing::warn!("the title's buffer lock or unlock did not match the known entry");
        return false;
    }
    let stub = match callhook::after_stub(lock_returned) {
        Ok(stub) => stub,
        Err(error) => {
            tracing::warn!(%error, "no return stub for the title's buffer lock");
            return false;
        }
    };
    let _ = RETURN.set(stub);
    // SAFETY: the caller's promise; the prologues were checked above, and
    // nothing jumps into them (the unlock's only branch goes past it).
    let hooked = unsafe {
        let unlock = if publish { callhook::hook_entry(base + UNLOCK, &UNLOCK_PROLOGUE, unlock_entered) } else { Ok(()) };
        unlock.and_then(|()| callhook::hook_entry(base + LOCK, &LOCK_PROLOGUE, lock_entered))
    };
    if let Err(error) = hooked {
        tracing::warn!(%error, "could not install the title's buffer lock hooks");
        return false;
    }
    if victory_gpu::lock_hooks_wanted() {
        tracing::info!("VICTORY_PAGEPOOL_NATIVE: the title's buffer locks and unlocks publish the pages its CPU writes");
    }
    // SAFETY: same verified image and installation window as the lock hook.
    if verified_readers && let Err(error) = unsafe { readback::install(base, size) } {
        tracing::warn!(%error, "could not verify CPU readback boundaries for GPU fence completion");
    }
    publish
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A record as the lock fills it: the pointer at +0, the bytes at +0x18.
    #[test]
    fn a_record_names_its_range() {
        let mut record = [0u8; 0x40];
        record[..8].copy_from_slice(&0x1_2345_0000u64.to_le_bytes());
        record[0x18..0x1c].copy_from_slice(&0x2_0000u32.to_le_bytes());
        // SAFETY: a record of our own.
        assert_eq!(unsafe { named(record.as_ptr() as u64) }, (0x1_2345_0000, 0x2_0000));
    }
}
