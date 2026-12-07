//! Diagnostic accounting follows live capacities and flight ownership. The
//! report integrates the live counts over the window and records their peaks.

use std::collections::BTreeMap;
use std::ops::Deref;
use std::sync::{LazyLock, Mutex, MutexGuard};
use std::time::Instant;

use super::{ObjectSlot, Registry};

const STAMPS: usize = 0;
const DIRECTORY: usize = 1;
const FIRST_USES: usize = 2;
const OWNERS: usize = 3;
const SLOTS: usize = 4;
const REGISTRY: usize = 5;
const POOL: usize = 6;
const TOTAL: usize = 7;
const PAGES: usize = 8;
const LISTS: usize = 9;
const LARGEST_LIST: usize = 10;
const OWNER_COUNT: usize = 11;
const SLOT_COUNT: usize = 12;
const NAMES: [&str; 13] = [
    "stamp_bytes", "directory_bytes", "first_use_vector_bytes", "retained_owner_vector_bytes",
    "slot_metadata_bytes", "registry_capacity_bytes_estimate", "free_pool_bytes", "total_bytes",
    "stamp_pages", "lists_with_stamp_pages", "largest_list_stamp_bytes", "retained_owner_references",
    "live_slots",
];

struct Meter {
    since: Instant,
    last: Instant,
    live: [usize; NAMES.len()],
    peak: [usize; NAMES.len()],
    area: [f64; NAMES.len()],
    list_sizes: BTreeMap<usize, usize>,
    slots_allocated: u64,
    slots_reused: u64,
    slots_released: u64,
}

static METER: LazyLock<Mutex<Meter>> = LazyLock::new(|| {
    let now = Instant::now();
    Mutex::new(Meter {
        since: now, last: now, live: [0; NAMES.len()], peak: [0; NAMES.len()],
        area: [0.0; NAMES.len()], list_sizes: BTreeMap::new(),
        slots_allocated: 0, slots_reused: 0, slots_released: 0,
    })
});

fn meter() -> MutexGuard<'static, Meter> {
    METER.lock().unwrap_or_else(|error| error.into_inner())
}

impl Meter {
    fn accrue(&mut self, now: Instant) {
        let seconds = (now - self.last).as_secs_f64();
        self.last = now;
        for (area, &live) in self.area.iter_mut().zip(&self.live) {
            *area += live as f64 * seconds;
        }
    }

    fn change(&mut self, key: usize, before: usize, after: usize) {
        self.set(key, self.live[key] - before + after);
        if key < TOTAL {
            self.set(TOTAL, self.live[TOTAL] - before + after);
        }
    }

    fn set(&mut self, key: usize, value: usize) {
        self.live[key] = value;
        self.peak[key] = self.peak[key].max(value);
    }

    fn list_size(&mut self, before: usize, after: usize) {
        if before != 0 {
            let count = self.list_sizes.get_mut(&before).expect("metered stamp storage");
            *count -= 1;
            if *count == 0 {
                self.list_sizes.remove(&before);
            }
        }
        if after != 0 {
            *self.list_sizes.entry(after).or_default() += 1;
        }
        self.set(LARGEST_LIST, self.list_sizes.last_key_value().map_or(0, |(&bytes, _)| bytes));
    }
}

#[derive(Default)]
pub(super) struct ListPages {
    pages: usize,
    stamps: usize,
    directory: usize,
}

impl ListPages {
    pub(super) fn set(&mut self, pages: usize, stamps: usize, directory: usize) {
        if (self.pages, self.stamps, self.directory) == (pages, stamps, directory) {
            return;
        }
        let mut m = meter();
        m.accrue(Instant::now());
        m.change(PAGES, self.pages, pages);
        m.change(LISTS, usize::from(self.pages != 0), usize::from(pages != 0));
        m.change(STAMPS, self.stamps, stamps);
        m.change(DIRECTORY, self.directory, directory);
        m.list_size(self.stamps + self.directory, stamps + directory);
        (self.pages, self.stamps, self.directory) = (pages, stamps, directory);
    }

    pub(super) fn clear(&mut self) {
        self.set(0, 0, 0);
    }
}

impl Drop for ListPages {
    fn drop(&mut self) {
        self.clear();
    }
}

pub(crate) struct CountedVec<T, const RETAINS: bool>(Vec<T>);

impl<T, const RETAINS: bool> Default for CountedVec<T, RETAINS> {
    fn default() -> Self {
        Self(Vec::new())
    }
}

impl<T, const RETAINS: bool> CountedVec<T, RETAINS> {
    pub(crate) fn push(&mut self, value: T) {
        let before = self.capacity();
        self.0.push(value);
        if RETAINS || before != self.capacity() {
            let mut m = meter();
            m.accrue(Instant::now());
            m.change(Self::KEY, before * size_of::<T>(), self.capacity() * size_of::<T>());
            if RETAINS {
                m.change(OWNER_COUNT, 0, 1);
            }
        }
    }

    pub(crate) fn clear(&mut self) {
        let len = self.len();
        self.0.clear();
        if RETAINS && len != 0 {
            let mut m = meter();
            m.accrue(Instant::now());
            m.change(OWNER_COUNT, len, 0);
        }
    }

    fn capacity(&self) -> usize {
        self.0.capacity()
    }

    const KEY: usize = if RETAINS { OWNERS } else { FIRST_USES };
}

impl<T, const RETAINS: bool> Deref for CountedVec<T, RETAINS> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        &self.0
    }
}

impl<T, const RETAINS: bool> std::ops::DerefMut for CountedVec<T, RETAINS> {
    fn deref_mut(&mut self) -> &mut [T] {
        &mut self.0
    }
}

impl<'a, T, const RETAINS: bool> IntoIterator for &'a CountedVec<T, RETAINS> {
    type Item = &'a T;
    type IntoIter = std::slice::Iter<'a, T>;

    fn into_iter(self) -> Self::IntoIter {
        self.iter()
    }
}

impl<T, const RETAINS: bool> Drop for CountedVec<T, RETAINS> {
    fn drop(&mut self) {
        self.clear();
        let bytes = self.capacity() * size_of::<T>();
        if bytes != 0 {
            let mut m = meter();
            m.accrue(Instant::now());
            m.change(Self::KEY, bytes, 0);
        }
    }
}

pub(super) fn slot_allocated(reused: bool) {
    let mut m = meter();
    m.accrue(Instant::now());
    m.change(SLOTS, 0, size_of::<ObjectSlot>() + 2 * size_of::<usize>());
    m.change(SLOT_COUNT, 0, 1);
    m.slots_allocated += u64::from(!reused);
    m.slots_reused += u64::from(reused);
}

pub(super) fn slot_released() {
    let mut m = meter();
    m.accrue(Instant::now());
    m.change(SLOTS, size_of::<ObjectSlot>() + 2 * size_of::<usize>(), 0);
    m.change(SLOT_COUNT, 1, 0);
    m.slots_released += 1;
}

pub(super) fn registry_capacity(registry: &Registry) {
    let mut m = meter();
    m.accrue(Instant::now());
    // The slot map does not shrink. Tombstones can lower HashMap::capacity
    // without reducing allocated buckets. Charge the largest usable capacity,
    // which excludes HashMap's unexposed spare buckets and allocator overhead.
    let capacity = registry.objects.capacity() * (size_of::<(usize, std::sync::Weak<ObjectSlot>)>() + 1)
        + registry.free.capacity() * size_of::<usize>();
    let additional = capacity.saturating_sub(m.live[REGISTRY]);
    m.change(REGISTRY, 0, additional);
}

pub(super) fn pool_capacity(before: usize, after: usize) {
    let mut m = meter();
    m.accrue(Instant::now());
    m.change(POOL, before, after);
}

pub(crate) fn report() {
    let (live, peak, area, seconds, allocated, reused, released) = {
        let mut m = meter();
        let now = Instant::now();
        m.accrue(now);
        let result = (m.live, m.peak, m.area, (now - m.since).as_secs_f64(),
            m.slots_allocated, m.slots_reused, m.slots_released);
        m.since = now;
        m.peak = m.live;
        m.area.fill(0.0);
        m.slots_allocated = 0;
        m.slots_reused = 0;
        m.slots_released = 0;
        result
    };
    for (i, kind) in NAMES.into_iter().enumerate() {
        tracing::info!(kind, live = live[i], peak = peak[i], average = area[i] / seconds.max(f64::MIN_POSITIVE),
            seconds, "recording memory window");
    }
    tracing::info!(allocated, reused, released, "recording slot turnover");
}
