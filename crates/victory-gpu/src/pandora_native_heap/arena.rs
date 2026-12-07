//! The snapshot-table arena above the identity window: chunks of [`super::CHUNK_SLOTS`] slots,
//! bump-allocated, one open chunk at a time. A chunk is sealed when full or at the end of a frame;
//! a sealed chunk whose tables were all dropped goes to the retire lists and comes back to the
//! free list only after that frame's fence (pure bookkeeping; [`super::NativeHeap`] owns the
//! descriptors).

use std::collections::VecDeque;

#[derive(Clone, Copy, Default)]
struct Chunk {
    live: u32,
    sealed: bool,
    /// Waiting in the retire lists or free.
    parked: bool,
}

pub(crate) struct Arena {
    first: u32,
    chunk: u32,
    chunks: Vec<Chunk>,
    free: VecDeque<u32>,
    open: Option<u32>,
    cursor: u32,
}

impl Arena {
    /// An arena of the slots `first..end` in chunks of `chunk` slots (a partial tail is unused).
    pub fn new(first: u32, end: u32, chunk: u32) -> Self {
        let n = (end.saturating_sub(first)) / chunk;
        Self {
            first,
            chunk,
            chunks: vec![Chunk { parked: true, ..Chunk::default() }; n as usize],
            free: (0..n).collect(),
            open: None,
            cursor: 0,
        }
    }

    pub fn chunks(&self) -> u32 {
        self.chunks.len() as u32
    }

    pub fn free_chunks(&self) -> u32 {
        self.free.len() as u32
    }

    /// `n` consecutive slots: `(chunk, first slot)`. Seals the open chunk when it has no room
    /// (returned in `sealed` when it can go to the retire lists right away). `None` when `n`
    /// exceeds a chunk or no chunk is free.
    pub fn alloc(&mut self, n: u32, sealed: &mut Option<u32>) -> Option<(u32, u32)> {
        if n == 0 || n > self.chunk {
            return None;
        }
        if self.open.is_some_and(|_| self.cursor + n > self.chunk) {
            *sealed = self.seal();
        }
        if self.open.is_none() {
            let c = self.free.pop_front()?;
            self.chunks[c as usize] = Chunk::default();
            self.open = Some(c);
            self.cursor = 0;
        }
        let c = self.open.unwrap();
        let slot = self.first + c * self.chunk + self.cursor;
        self.cursor += n;
        self.chunks[c as usize].live += 1;
        Some((c, slot))
    }

    /// Seals the open chunk; returns it when nothing in it is live (retire it now).
    pub fn seal(&mut self) -> Option<u32> {
        let c = self.open.take()?;
        let chunk = &mut self.chunks[c as usize];
        chunk.sealed = true;
        (chunk.live == 0).then(|| {
            chunk.parked = true;
            c
        })
    }

    /// A table in `chunk` was dropped; returns the chunk when it is sealed and now empty.
    pub fn release(&mut self, c: u32) -> Option<u32> {
        let chunk = &mut self.chunks[c as usize];
        debug_assert!(chunk.live > 0 && !chunk.parked);
        chunk.live -= 1;
        (chunk.live == 0 && chunk.sealed).then(|| {
            chunk.parked = true;
            c
        })
    }

    /// A retired chunk's fence passed: it is free again.
    pub fn recycle(&mut self, c: u32) {
        debug_assert!(self.chunks[c as usize].parked && self.chunks[c as usize].live == 0);
        self.free.push_back(c);
    }
}
