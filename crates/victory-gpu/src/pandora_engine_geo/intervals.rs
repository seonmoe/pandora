//! Interval index for non-disjoint geometry spans.
//! Spans are bucketed into three length tiers (`<= 64 KiB`, `<= 4 MiB`,
//! `> 4 MiB`), each stored in a flat `BTreeMap<(start, key), end>` with its
//! running `max_len`. Point and narrow-range queries visit only the tiny local
//! window `[start - max_len, end)` without heap-allocated tree nodes or
//! duplicate-key deduplication.

use std::collections::BTreeMap;
#[cfg(test)]
use std::collections::HashSet;

const SMALL_MAX: u64 = 64 << 10;
const MEDIUM_MAX: u64 = 4 << 20;

#[derive(Default)]
struct Tier {
    spans: BTreeMap<(u64, u64), u64>,
    max_len: u64,
}

impl Tier {
    fn insert(&mut self, start: u64, end: u64, key: u64) {
        self.spans.insert((start, key), end);
        self.max_len = self.max_len.max(end - start);
    }

    fn remove(&mut self, start: u64, key: u64) {
        self.spans.remove(&(start, key));
        if self.spans.is_empty() {
            self.max_len = 0;
        }
    }

    fn overlaps(&self, start: u64, end: u64) -> bool {
        if self.spans.is_empty() {
            return false;
        }
        let lo = start.saturating_sub(self.max_len);
        self.spans.range((lo, 0)..(end, 0)).any(|(_, &span_end)| span_end > start)
    }

    fn drain_overlapping(
        &mut self,
        start: u64,
        end: u64,
        mut on_removed: impl FnMut(u64),
        #[cfg(feature = "diagnostics")] work: &mut [usize; 2],
    ) {
        if self.spans.is_empty() {
            return;
        }
        let lo = start.saturating_sub(self.max_len);
        #[cfg(feature = "diagnostics")]
        let mut visited = 0usize;
        for ((_, key), _) in self.spans.extract_if((lo, 0)..(end, 0), |_, span_end| {
            #[cfg(feature = "diagnostics")]
            {
                visited += 1;
            }
            *span_end > start
        }) {
            #[cfg(feature = "diagnostics")]
            {
                work[1] += 1;
            }
            on_removed(key);
        }
        #[cfg(feature = "diagnostics")]
        {
            work[0] += visited;
        }
        if self.spans.is_empty() {
            self.max_len = 0;
        }
    }

    #[cfg(test)]
    fn collect_overlapping(&self, start: u64, end: u64, out: &mut HashSet<u64>) {
        if self.spans.is_empty() {
            return;
        }
        let lo = start.saturating_sub(self.max_len);
        for (&(_, key), &span_end) in self.spans.range((lo, 0)..(end, 0)) {
            VISITS.with(|n| n.set(n.get() + 1));
            if span_end > start {
                out.insert(key);
            }
        }
    }
}

#[derive(Default)]
pub(super) struct Index {
    small: Tier,
    medium: Tier,
    large: Tier,
}

impl Index {
    fn tier_mut(&mut self, len: u64) -> &mut Tier {
        if len <= SMALL_MAX {
            &mut self.small
        } else if len <= MEDIUM_MAX {
            &mut self.medium
        } else {
            &mut self.large
        }
    }

    pub(super) fn insert(&mut self, start: u64, end: u64, key: u64) {
        debug_assert!(start < end);
        self.tier_mut(end - start).insert(start, end, key);
    }

    pub(super) fn remove(&mut self, start: u64, end: u64, key: u64) {
        debug_assert!(start < end);
        self.tier_mut(end - start).remove(start, key);
    }

    pub(super) fn drain_overlapping(&mut self, start: u64, end: u64, mut on_removed: impl FnMut(u64)) {
        if start >= end {
            return;
        }
        #[cfg(feature = "diagnostics")]
        let mut work = [0; 2];
        for tier in [&mut self.small, &mut self.medium, &mut self.large] {
            tier.drain_overlapping(
                start,
                end,
                &mut on_removed,
                #[cfg(feature = "diagnostics")]
                &mut work,
            );
        }
        #[cfg(feature = "diagnostics")]
        super::remap_meter::index_work(work);
    }

    pub(super) fn overlaps(&self, start: u64, end: u64) -> bool {
        start < end
            && (self.small.overlaps(start, end)
                || self.medium.overlaps(start, end)
                || self.large.overlaps(start, end))
    }

    #[cfg(test)]
    pub(super) fn overlapping(&self, start: u64, end: u64) -> HashSet<u64> {
        let mut keys = HashSet::new();
        if start < end {
            self.small.collect_overlapping(start, end, &mut keys);
            self.medium.collect_overlapping(start, end, &mut keys);
            self.large.collect_overlapping(start, end, &mut keys);
        }
        keys
    }

    #[cfg(test)]
    fn is_empty(&self) -> bool {
        self.small.spans.is_empty() && self.medium.spans.is_empty() && self.large.spans.is_empty()
    }
}

#[cfg(test)]
thread_local! {
    static VISITS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_changed_span_visits_only_its_address_path() {
        let mut index = Index::default();
        for i in 1..=16_384 {
            index.insert(i * 128, i * 128 + 64, i);
        }
        VISITS.with(|n| n.set(0));
        assert_eq!(index.overlapping(640, 641), HashSet::from([5]));
        assert!(VISITS.with(|n| n.get()) <= 4);
        index.remove(640, 704, 5);
        assert_eq!(index.overlapping(512, 896), HashSet::from([4, 6]));
        assert_eq!(index.overlapping(0, u64::MAX).len(), 16_383);
    }

    #[test]
    fn exact_crossing_nested_and_touching_boundaries() {
        let mut index = Index::default();
        for (start, end, key) in [(7, 500, 1), (64, 128, 2), (60, 125, 3), (64, 128, 4), (u64::MAX - 2, u64::MAX, 5)] {
            index.insert(start, end, key);
        }
        assert_eq!(index.overlapping(90, 127), HashSet::from([1, 2, 3, 4]));
        assert_eq!(index.overlapping(128, 129), HashSet::from([1]));
        assert_eq!(index.overlapping(500, 501), HashSet::new());
        assert_eq!(index.overlapping(u64::MAX - 1, u64::MAX), HashSet::from([5]));
        index.remove(64, 128, 2);
        assert_eq!(index.overlapping(125, 128), HashSet::from([1, 4]));
        for (start, end, key) in [(7, 500, 1), (60, 125, 3), (64, 128, 4), (u64::MAX - 2, u64::MAX, 5)] {
            index.remove(start, end, key);
        }
        assert!(index.is_empty());
    }
}
