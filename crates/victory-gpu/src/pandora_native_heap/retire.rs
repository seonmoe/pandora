//! Three rotating per-frame retire lists keyed by the host submit fence (the reference PC backend walks
//! three rotating deferred-free lists at the end of each frame).

use std::collections::VecDeque;

/// Items retired during a frame wait in that frame's list until the fence value the frame's
/// last submission signals has completed. [`RetireLists::end_frame`] stamps the open list and
/// opens the next one; a list still waiting when its turn comes again (the GPU is more than two
/// frames behind) moves to a late queue instead of being lost or blocking.
pub struct RetireLists<T> {
    lists: [Vec<T>; 3],
    stamps: [Option<u64>; 3],
    current: usize,
    late: VecDeque<(u64, Vec<T>)>,
    /// Frames whose list was still waiting when its turn came again.
    pub late_frames: u64,
}

impl<T> Default for RetireLists<T> {
    fn default() -> Self {
        Self { lists: [Vec::new(), Vec::new(), Vec::new()], stamps: [None; 3], current: 0, late: VecDeque::new(), late_frames: 0 }
    }
}

impl<T> RetireLists<T> {
    /// Retires `item` in the open frame.
    pub fn push(&mut self, item: T) {
        self.lists[self.current].push(item);
    }

    /// Closes the open frame: its items wait for `fence` (values must not decrease).
    pub fn end_frame(&mut self, fence: u64) {
        debug_assert!(self.newest().is_none_or(|n| n <= fence), "submit fence values go up");
        self.stamps[self.current] = Some(fence);
        let next = (self.current + 1) % 3;
        if let Some(stamp) = self.stamps[next].take() {
            let items = std::mem::take(&mut self.lists[next]);
            self.late.push_back((stamp, items));
            self.late_frames += 1;
        }
        self.current = next;
    }

    fn newest(&self) -> Option<u64> {
        self.stamps.iter().flatten().copied().max().or(self.late.back().map(|l| l.0))
    }

    /// Moves every item whose frame fence `completed` reached into `out`, oldest frame first;
    /// returns how many.
    pub fn retire(&mut self, completed: u64, out: &mut Vec<T>) -> usize {
        let before = out.len();
        while self.late.front().is_some_and(|l| l.0 <= completed) {
            out.extend(self.late.pop_front().unwrap().1);
        }
        for k in 1..3 {
            let i = (self.current + k) % 3;
            match self.stamps[i] {
                Some(s) if s <= completed => {
                    self.stamps[i] = None;
                    out.append(&mut self.lists[i]);
                }
                // Fences complete in order: a newer frame cannot be done before this one.
                Some(_) => break,
                None => {}
            }
        }
        out.len() - before
    }

    /// Items waiting (open frame included).
    pub fn waiting(&self) -> usize {
        self.lists.iter().map(Vec::len).sum::<usize>() + self.late.iter().map(|l| l.1.len()).sum::<usize>()
    }
}
