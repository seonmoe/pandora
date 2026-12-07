//! Observe the operands of original descriptor copies. Equal descriptor
//! bytes can occupy multiple handles, so bytes alone cannot prove selection.

use anyhow::Result;
use std::cell::RefCell;
use victory_loader::{LoadedImage, callhook::{self, Regs}};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct Write {
    pub group: usize,
    pub address: u64,
    pub source: u64,
}

thread_local! {
    static WRITES: RefCell<Vec<Write>> = const { RefCell::new(Vec::new()) };
}

const GRAPHICS: [(u32, &[u8]); 3] = [
    (0x4D9F055, &[0xC5, 0xFC, 0x10, 0, 0xC5, 0xFC, 0x11, 4, 0x31]),
    (0x4D9F1A3, &[0xC4, 0xC1, 0x7C, 0x10, 2, 0xC4, 0xC1, 0x7C, 0x11, 4, 0x31]),
    (0x4D9F113, &[0xC5, 0xFC, 0x10, 0, 0xC5, 0xFC, 0x11, 4, 0x31]),
];
const COMPUTE: [(u32, &[u8]); 3] = [
    (0x4EEC964, &[0xC5, 0xFC, 0x10, 0, 0xC4, 0x81, 0x7C, 0x11, 4, 1]),
    (0x4EECA0E, &[0xC5, 0xFC, 0x10, 6, 0xC4, 0xA1, 0x7C, 0x11, 4, 7]),
    (0x4EECA89, &[0xC5, 0xFC, 0x10, 0, 0xC4, 0x81, 0x7C, 0x11, 4, 2]),
];
const PERSISTENT: [(u32, &[u8]); 6] = [
    (0x4FD2B84, &[0xC4, 0xC1, 0x78, 0x10, 1]),
    (0x4FD2C94, &[0xC4, 0xC1, 0x78, 0x10, 1]),
    (0x4FD2C2B, &[0xC4, 0xC1, 0x78, 0x10, 1]),
    (0x4FD2BC6, &[0xBA, 1, 0, 0, 0]),
    (0x4FD2CD6, &[0xBA, 1, 0, 0, 0]),
    (0x4FD2C49, &[0xBA, 1, 0, 0, 0]),
];

pub fn install(image: &LoadedImage, kind: usize) -> Result<()> {
    let entries: &[(_, _)] = [&GRAPHICS[..], &COMPUTE[..], &PERSISTENT[..]][kind];
    for &(rva, bytes) in entries {
        // SAFETY: the exact retail image is quiescent. Each verified block
        // starts at an original vector load with the Win64 body stack aligned.
        // The small replacement replays the displaced instructions.
        unsafe { callhook::observe_block(image.base() + rva as usize, bytes, rva, observe) }?;
    }
    Ok(())
}

pub fn begin(capacity: usize) {
    // One extra entry preserves evidence of an unexpected additional write.
    WRITES.set(Vec::with_capacity(capacity + 1));
}

pub fn finish() -> Vec<Write> {
    WRITES.take()
}

unsafe extern "C" fn observe(regs: *mut Regs, rsi: u64, rdi: u64, site: u32) {
    // SAFETY: observe_block passes a pointer to its saved registers.
    let r = unsafe { &*regs };
    let (group, address, source) = match site {
        0x4D9F055 => (0, rsi.wrapping_add(r.rcx), r.rax),
        0x4D9F1A3 => (1, rsi.wrapping_add(r.r9), r.r10),
        0x4D9F113 => (2, rsi.wrapping_add(r.rcx), r.rax),
        0x4EEC964 => (0, r.r8.wrapping_add(r.r9), r.rax),
        0x4EECA0E => (1, r.r8.wrapping_add(rdi), rsi),
        0x4EECA89 => (2, r.r8.wrapping_add(r.r10), r.rax),
        0x4FD2B84 | 0x4FD2BC6 => (0, r.rax, r.r9),
        0x4FD2C94 | 0x4FD2CD6 => (1, r.rax, r.r9),
        0x4FD2C2B | 0x4FD2C49 => (2, r.r8, r.r9),
        _ => return,
    };
    WRITES.with_borrow_mut(|writes| {
        if writes.len() < writes.capacity() {
            writes.push(Write { group, address, source });
        }
    });
}
