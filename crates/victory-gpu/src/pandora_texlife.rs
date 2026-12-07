//! Texture owners release into three frame lists. Recorded work keeps its
//! own reference until reset. A descriptor can be read by GPU index without
//! a corresponding list reference, so retain its old backing through the
//! submissions that could already read it when the descriptor was removed.
//! The frame index only chooses a list. A fence is the release condition.

use std::collections::VecDeque;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, Ordering};

struct Deferred<T> {
    frame: usize,
    frames: [VecDeque<(u64, T)>; 3],
}

impl<T> Deferred<T> {
    const fn new() -> Self {
        Self { frame: 0, frames: [const { VecDeque::new() }; 3] }
    }

    fn push(&mut self, fence: u64, value: T) {
        let frame = &mut self.frames[self.frame];
        let fence = frame.back().map_or(fence, |&(previous, _)| fence.max(previous));
        frame.push_back((fence, value));
    }

    fn advance(&mut self) {
        self.frame = (self.frame + 1) % self.frames.len();
    }

    fn completed(&mut self, fence: u64) -> Vec<(u64, T)> {
        let mut done = Vec::new();
        for frame in &mut self.frames {
            let count = frame.iter().take_while(|(reader, _)| *reader <= fence).count();
            done.extend(frame.drain(..count));
        }
        done
    }
}

static DEFERRED: Mutex<Deferred<Box<dyn Send>>> = Mutex::new(Deferred::new());
static PENDING: AtomicBool = AtomicBool::new(false);

pub(crate) fn retire(value: impl Send + 'static) {
    let mut deferred = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
    deferred.push(crate::host::retirement_watermark(), Box::new(value));
    PENDING.store(true, Ordering::Release);
}

pub(crate) fn presented() {
    DEFERRED.lock().unwrap_or_else(|e| e.into_inner()).advance();
    reclaim(crate::host::submissions().1);
}

pub(crate) fn reclaim(finished: u64) {
    if !PENDING.load(Ordering::Acquire) {
        return;
    }
    let done = {
        let mut deferred = DEFERRED.lock().unwrap_or_else(|e| e.into_inner());
        let done = deferred.completed(finished);
        PENDING.store(deferred.frames.iter().any(|frame| !frame.is_empty()), Ordering::Release);
        done
    };
    // Dropping a generation can release its title resource and retire more.
    drop(done);
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn rotating_past_an_incomplete_reader_keeps_the_texture() {
        let mut deferred = Deferred::new();
        let owner = Arc::new(());
        let cache = Arc::downgrade(&owner);
        deferred.push(42, owner);
        for _ in 0..4 {
            deferred.advance();
            assert!(deferred.completed(41).is_empty());
        }
        assert!(cache.upgrade().is_some());
        drop(deferred.completed(42));
        assert!(cache.upgrade().is_none());
    }

    #[test]
    fn a_recorded_reader_can_outlive_the_descriptor_owner() {
        let mut deferred = Deferred::new();
        let slot = Arc::new(());
        let cache = Arc::downgrade(&slot);
        let list = slot.clone();
        deferred.push(6, slot);
        drop(deferred.completed(6));
        assert!(Arc::ptr_eq(&cache.upgrade().unwrap(), &list));
        drop(list);
        assert!(cache.upgrade().is_none());
    }
}
