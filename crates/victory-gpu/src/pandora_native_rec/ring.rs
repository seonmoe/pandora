//! The handoff ring between recording threads and the one submit thread.
//!
//! the reference PC backend records command buffers on worker threads, closes them and publishes them
//! into a ring with an atomic counter; one submit thread takes them in publication order. This is
//! the same shape: a bounded lock-free ring (per-slot sequence numbers; a publisher claims a slot
//! by advancing the head counter) that any number of recorders publish [`super::ClosedList`]s
//! into and the submit owner drains.

use std::cell::UnsafeCell;
use std::mem::MaybeUninit;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};

struct Slot<T> {
    /// Equal to the position when free for that publication, position + 1 when filled.
    seq: AtomicUsize,
    value: UnsafeCell<MaybeUninit<T>>,
}

/// A bounded multi-producer ring of closed lists (or anything else handed to one consumer).
pub struct SubmitRing<T> {
    slots: Box<[Slot<T>]>,
    mask: usize,
    head: AtomicUsize,
    tail: AtomicUsize,
    published: AtomicU64,
    full: AtomicU64,
}

// SAFETY: a value is written by exactly one publisher (who claimed its slot) and read by exactly
// one consumer (who claimed it), ordered by the slot's sequence number (release/acquire).
unsafe impl<T: Send> Sync for SubmitRing<T> {}
// SAFETY: as above; the ring owns its values.
unsafe impl<T: Send> Send for SubmitRing<T> {}

impl<T> SubmitRing<T> {
    /// A ring of `capacity` slots (rounded up to a power of two, at least 2).
    pub fn new(capacity: usize) -> Self {
        let n = capacity.max(2).next_power_of_two();
        let slots = (0..n).map(|i| Slot { seq: AtomicUsize::new(i), value: UnsafeCell::new(MaybeUninit::uninit()) }).collect();
        Self {
            slots,
            mask: n - 1,
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
            published: AtomicU64::new(0),
            full: AtomicU64::new(0),
        }
    }

    /// Publishes `value`; gives it back when the ring is full.
    pub fn try_publish(&self, value: T) -> Result<(), T> {
        let mut pos = self.head.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & self.mask];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq as isize - pos as isize;
            if diff == 0 {
                match self.head.compare_exchange_weak(pos, pos + 1, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        // SAFETY: this publisher owns the slot until it stores the new sequence.
                        unsafe { (*slot.value.get()).write(value) };
                        slot.seq.store(pos + 1, Ordering::Release);
                        self.published.fetch_add(1, Ordering::Relaxed);
                        return Ok(());
                    }
                    Err(now) => pos = now,
                }
            } else if diff < 0 {
                self.full.fetch_add(1, Ordering::Relaxed);
                return Err(value);
            } else {
                pos = self.head.load(Ordering::Relaxed);
            }
        }
    }

    /// Publishes `value`, yielding while the ring is full (the submit thread drains it).
    pub fn publish(&self, mut value: T) {
        loop {
            match self.try_publish(value) {
                Ok(()) => return,
                Err(v) => {
                    value = v;
                    std::thread::yield_now();
                }
            }
        }
    }

    /// The oldest published value, if any.
    pub fn pop(&self) -> Option<T> {
        let mut pos = self.tail.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & self.mask];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq as isize - (pos + 1) as isize;
            if diff == 0 {
                match self.tail.compare_exchange_weak(pos, pos + 1, Ordering::Relaxed, Ordering::Relaxed) {
                    Ok(_) => {
                        // SAFETY: the slot was filled (sequence pos + 1) and this consumer claimed it.
                        let value = unsafe { (*slot.value.get()).assume_init_read() };
                        slot.seq.store(pos + self.mask + 1, Ordering::Release);
                        return Some(value);
                    }
                    Err(now) => pos = now,
                }
            } else if diff < 0 {
                return None;
            } else {
                pos = self.tail.load(Ordering::Relaxed);
            }
        }
    }

    /// Everything published so far, oldest first.
    pub fn drain(&self) -> Vec<T> {
        std::iter::from_fn(|| self.pop()).collect()
    }

    pub fn capacity(&self) -> usize {
        self.mask + 1
    }

    /// Values published since creation, and publish attempts that found the ring full.
    pub fn counts(&self) -> (u64, u64) {
        (self.published.load(Ordering::Relaxed), self.full.load(Ordering::Relaxed))
    }
}

impl<T> Drop for SubmitRing<T> {
    fn drop(&mut self) {
        while self.pop().is_some() {}
    }
}

impl<L: Send> super::SubmitOwner<L> for SubmitRing<super::ClosedList<L>> {
    fn enqueue(&self, list: super::ClosedList<L>) {
        self.publish(list);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn submit_ring_keeps_each_publishers_order_across_threads() {
        const PER: u32 = 5000;
        let ring = Arc::new(SubmitRing::<(u32, u32)>::new(64));
        let publishers: Vec<_> = (0..4u32)
            .map(|t| {
                let ring = ring.clone();
                std::thread::spawn(move || (0..PER).for_each(|i| ring.publish((t, i))))
            })
            .collect();
        let mut next = [0u32; 4];
        let mut got = 0;
        while got < 4 * PER {
            match ring.pop() {
                Some((t, i)) => {
                    assert_eq!(i, next[t as usize], "publisher {t} out of order");
                    next[t as usize] += 1;
                    got += 1;
                }
                None => std::thread::yield_now(),
            }
        }
        publishers.into_iter().for_each(|p| p.join().unwrap());
        assert_eq!(ring.pop(), None);
        assert_eq!(ring.counts().0, u64::from(4 * PER));
        assert_eq!(ring.capacity(), 64);
    }

    #[test]
    fn a_full_ring_gives_the_value_back_and_drop_releases_the_rest() {
        let item = Arc::new(());
        let ring = SubmitRing::new(2);
        ring.try_publish(item.clone()).unwrap();
        ring.try_publish(item.clone()).unwrap();
        assert!(ring.try_publish(item.clone()).is_err());
        assert_eq!(Arc::strong_count(&item), 3);
        assert!(ring.pop().is_some());
        ring.try_publish(item.clone()).unwrap();
        drop(ring);
        assert_eq!(Arc::strong_count(&item), 1);
    }
}
