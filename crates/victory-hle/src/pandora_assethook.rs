//! The title's asset loader telling that it is done with an asset's blocks
//! (`VICTORY_TILES=1` only): a publication point for the GPU side's page
//! notes (`victory_gpu::assets_published`).
//!
//! The 31 loader callbacks of console build 1.0.2.1 (title+0x23c3f0, +0x4659b0,
//! +0x23c5010, +0x4e8b270, ...) build the resource's view of the loaded
//! data, run the type's placement and fix-ups over it, and then call
//! title+0x50F75C0 with the request's list of blocks, which writes the
//! blocks back from the CPU caches (`clwb`, when the CPU window is the
//! graphics window) before the request is let go: from that call on the
//! blocks hold what the GPU is to read. The list (`rcx`): byte 0 the first
//! entry, byte 1 their count, entries of 24 bytes from +0x10, each with the
//! block's address at +8 and its bytes at +16 (static IDA on the title,
//! notes 2026-11-29 ida/re-pkt, f_50f75c0.c and its callers).
//!
//! The function's first instruction is RIP-relative, so its entry is not
//! hooked: each `call` to it is redirected (`callhook::redirect_call`, which
//! refuses a site whose bytes are not that call: another build changes
//! nothing).

use std::sync::atomic::{AtomicU64, Ordering};

use victory_loader::callhook::{self, Regs};

const PREFERRED: usize = 0x1_4000_0000;
/// title+0x50F75C0, the blocks' writeback.
const WRITEBACK: usize = 0x050f_75c0;
/// The `call` instructions to it (IDA's cross references).
const CALLS: [usize; 31] = [
    0x23c424, 0x4659ed, 0x4b2194, 0x54bcd7, 0x7946c7, 0x88abd4, 0x935923, 0xcdf787, 0x10389c4, 0x12e82e4, 0x157c9c4,
    0x1621437, 0x1697cf4, 0x1855660, 0x1fca973, 0x2221581, 0x23c5047, 0x23c55c3, 0x23c6ac4, 0x23cd6a4, 0x2994ad7,
    0x2baec84, 0x4e8b2af, 0x50ea7f3, 0x582eabb, 0x583ed40, 0x58c1b00, 0x591ad00, 0x5966dc0, 0x5ad030a, 0x5aeb5ad,
];

/// Lists seen.
static SEEN: AtomicU64 = AtomicU64::new(0);

/// The blocks of a list: (address, bytes) of entries `first..first + count`.
///
/// # Safety
/// `list` points to the title's list as the writeback takes it.
unsafe fn blocks(list: *const u8) -> Vec<(u64, u64)> {
    // SAFETY: the caller's list: two bytes, then 24-byte entries.
    unsafe {
        let (first, count) = (usize::from(*list), usize::from(*list.add(1)));
        (first..first + count)
            .map(|i| {
                let entry = list.add(0x10 + 24 * i);
                (entry.add(8).cast::<u64>().read_unaligned(), entry.add(16).cast::<u64>().read_unaligned())
            })
            .collect()
    }
}

unsafe extern "C" fn before_writeback(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers; `rcx` is the list the title
    // passes to the writeback.
    let list = unsafe { (*regs).rcx } as *const u8;
    if list.is_null() {
        return;
    }
    SEEN.fetch_add(1, Ordering::Relaxed);
    // SAFETY: as above.
    for (at, bytes) in unsafe { blocks(list) } {
        if at != 0 && bytes != 0 && bytes < 1 << 32 {
            victory_gpu::assets_published(at as usize, bytes as usize);
        }
    }
}

/// Redirects the writeback's calls if `VICTORY_TILES=1`.
///
/// # Safety
/// `base` is the mapped title image and no title thread runs yet.
pub unsafe fn install(base: usize) {
    if !victory_gpu::tiles_wanted() {
        return;
    }
    let mut placed = 0;
    for &site in &CALLS {
        // SAFETY: the caller's promise; `redirect_call` checks the site is
        // a call to the writeback.
        match unsafe { callhook::redirect_call(base + site, base + WRITEBACK, before_writeback) } {
            Ok(()) => placed += 1,
            Err(e) => tracing::debug!(site = format_args!("{:#x}", PREFERRED + site), error = %e, "asset writeback call not redirected"),
        }
    }
    tracing::info!(
        placed,
        of = CALLS.len(),
        at = format_args!("{:#x}", PREFERRED + WRITEBACK),
        "VICTORY_TILES: the asset loader's writebacks tell the pages they publish"
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A list as the title builds it: entries from `first`, `count` of them.
    #[test]
    fn a_list_names_its_blocks() {
        let mut list = [0u8; 0x10 + 24 * 4];
        list[0] = 1;
        list[1] = 2;
        for i in 0..4 {
            let at = 0x10 + 24 * i;
            list[at + 8..at + 16].copy_from_slice(&(0x5_0000_0000u64 + i as u64 * 0x1000).to_le_bytes());
            list[at + 16..at + 24].copy_from_slice(&(0x100u64 * (i as u64 + 1)).to_le_bytes());
        }
        // SAFETY: a list of our own.
        let got = unsafe { blocks(list.as_ptr()) };
        assert_eq!(got, vec![(0x5_0000_1000, 0x200), (0x5_0000_2000, 0x300)]);
    }
}
