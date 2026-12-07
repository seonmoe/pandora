//! Memory `allocate_upload` (`list.rs`) hands out: the title's CPU writes
//! it and its shaders read it at the same address (the structure builder's
//! instance descriptions lie there).
//!
//! The console's GPU addresses have 40 bits, and a translated shader that
//! reads by address has no more (`victory_shader`'s `Lower::memory`): memory
//! from the process heap lies above 2^40 and was read at another address, as
//! zeros. Keep each upload in the console address window used by upstream
//! VIctory 0f637570 and 6d021fe3. Each arena is one mapped graphics allocation
//! shared by the CPU and the consuming lists.

use std::sync::Mutex;

/// The mapped graphics allocation granularity.
const BLOCK: usize = 64 << 10;
/// An arena's size, if one request does not need more.
const ARENA: usize = 4 << 20;

struct Arena {
    at: usize,
    /// Per block, the upload's exclusive end offset plus one. Zero means free.
    ends: Vec<usize>,
}

impl Arena {
    fn take(&mut self, first: usize, blocks: usize, len: usize) {
        let end = first * BLOCK + len;
        self.ends[first..first + blocks].fill(end + 1);
    }
}

static ARENAS: Mutex<Vec<Arena>> = Mutex::new(Vec::new());

/// Upload memory of one request, zeroed, given back when dropped.
pub(crate) struct Upload {
    at: usize,
    len: usize,
}

/// The first place of `n` free blocks side by side.
fn gap(ends: &[usize], n: usize) -> Option<usize> {
    let mut free = 0;
    for (i, &end) in ends.iter().enumerate() {
        free = if end == 0 { free + 1 } else { 0 };
        if free == n {
            return Some(i + 1 - n);
        }
    }
    None
}

impl Upload {
    pub(crate) fn new(len: usize) -> Option<Upload> {
        let n = len.max(1).div_ceil(BLOCK);
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        let found = arenas.iter().enumerate().find_map(|(a, arena)| Some((a, gap(&arena.ends, n)?)));
        let (a, first) = match found {
            Some(place) => place,
            None => {
                let blocks = n.max(ARENA / BLOCK);
                let bytes = blocks.checked_mul(BLOCK)?;
                let at = crate::pandora_unified::allocate_graphics_pool(bytes, 1 << 32,
                    crate::pandora_unified::GPU_ADDRESS_MAX, BLOCK, false)?;
                tracing::info!(at = format_args!("{at:#x}"), bytes, "memory for lists' uploads, where shaders reach it by address");
                arenas.push(Arena { at, ends: vec![0; blocks] });
                (arenas.len() - 1, 0)
            }
        };
        let arena = &mut arenas[a];
        arena.take(first, n, len);
        let at = arena.at + first * BLOCK;
        // SAFETY: the blocks are the arena's and nobody else's now.
        unsafe { std::ptr::write_bytes(at as *mut u8, 0, len) };
        Some(Upload { at, len })
    }

    pub(crate) fn start(&mut self) -> *mut u8 {
        self.at as *mut u8
    }
}

impl Drop for Upload {
    fn drop(&mut self) {
        let Self { at, len } = *self;
        let mut arenas = ARENAS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(arena) = arenas.iter_mut().find(|a| (a.at..a.at + a.ends.len() * BLOCK).contains(&at)) {
            let first = (at - arena.at) / BLOCK;
            arena.ends[first..first + len.max(1).div_ceil(BLOCK)].fill(0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unrepresentable_upload_returns_none() {
        assert!(Upload::new(usize::MAX).is_none());
    }

    #[test]
    fn blocks_lie_below_40_bits_and_are_used_again_zeroed() {
        let mut a = Upload::new(100).unwrap();
        let mut b = Upload::new(BLOCK + 1).unwrap();
        let (pa, pb) = (a.start(), b.start());
        assert!((pa as usize) >= 1 << 32 && (pb as usize) + 2 * BLOCK <= 1 << 40);
        assert!((pa as usize).is_multiple_of(BLOCK) && pa != pb);
        // SAFETY: 100 bytes were handed out.
        unsafe { pa.write_bytes(0xab, 100) };
        drop(a);
        // The lowest free place (another test may have taken it meanwhile;
        // zeroed either way).
        let mut c = Upload::new(100).unwrap();
        // SAFETY: as above.
        assert!(unsafe { std::slice::from_raw_parts(c.start(), 100) }.iter().all(|&x| x == 0));
        // More than an arena.
        let mut d = Upload::new(ARENA + 1).unwrap();
        // SAFETY: the bytes were handed out.
        unsafe { d.start().add(ARENA).write(1) };
        drop(b);
    }

    #[test]
    fn a_gap_is_blocks_side_by_side() {
        assert_eq!(gap(&[1, 0, 1, 0, 0, 1], 1), Some(1));
        assert_eq!(gap(&[1, 0, 1, 0, 0, 1], 2), Some(3));
        assert_eq!(gap(&[1, 0, 1, 0, 0, 1], 3), None);
    }
}
