//! In-memory diagnostics for geometry lookup, mapping and ownership.

use std::cell::RefCell;
use std::collections::BTreeMap;
use std::ops::{Deref, DerefMut};
use std::panic::Location;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::time::Instant;

type Site = (&'static str, &'static Location<'static>);

static SITES: Mutex<Vec<(Site, Arc<LockCounts>)>> = Mutex::new(Vec::new());

thread_local! {
    static LOCALS: RefCell<BTreeMap<Site, Arc<LockCounts>>> = const { RefCell::new(BTreeMap::new()) };
}

#[derive(Default)]
struct LockCounts {
    calls: AtomicU64,
    acquired: AtomicU64,
    wait: AtomicU64,
    hold: AtomicU64,
}

pub(crate) struct Timed<T> {
    lock: T,
    acquired: Instant,
    counts: Arc<LockCounts>,
}

pub(crate) struct Attempt {
    counts: Arc<LockCounts>,
    entered: Instant,
}

pub(crate) fn enter(kind: &'static str, location: &'static Location<'static>) -> Attempt {
    let counts = LOCALS.with(|locals| locals.borrow_mut().entry((kind, location)).or_insert_with(|| {
        let fresh = Arc::new(LockCounts::default());
        SITES.lock().unwrap_or_else(|e| e.into_inner()).push(((kind, location), fresh.clone()));
        fresh
    }).clone());
    counts.calls.fetch_add(1, Relaxed);
    Attempt { counts, entered: Instant::now() }
}

impl Attempt {
    pub(crate) fn took<T>(self, lock: T) -> Timed<T> {
        let acquired = Instant::now();
        self.counts.acquired.fetch_add(1, Relaxed);
        self.counts.wait.fetch_add((acquired - self.entered).as_nanos() as u64, Relaxed);
        Timed { lock, acquired, counts: self.counts }
    }
}

impl<T: Deref> Deref for Timed<T> {
    type Target = T::Target;

    fn deref(&self) -> &Self::Target { self.lock.deref() }
}

impl<T: DerefMut> DerefMut for Timed<T> {
    fn deref_mut(&mut self) -> &mut Self::Target { self.lock.deref_mut() }
}

impl<T> Drop for Timed<T> {
    fn drop(&mut self) {
        self.counts.hold.fetch_add(self.acquired.elapsed().as_nanos() as u64, Relaxed);
    }
}

static CALLS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
static LENGTHS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static PEAKS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static AFFECTED: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
static INDEX_WORK: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(super) fn index_work(work: [usize; 2]) {
    for (count, value) in INDEX_WORK.iter().zip(work) {
        count.fetch_add(value as u64, Relaxed);
    }
}

static UNMAP_BOOK_CALLS: AtomicU64 = AtomicU64::new(0);

pub(crate) fn mapped(index: usize, len: usize) {
    CALLS[index].fetch_add(1, Relaxed);
    BYTES[index].fetch_add(len as u64, Relaxed);
}

pub(crate) fn resolve(index: usize) { CALLS[index + 2].fetch_add(1, Relaxed); }

pub(crate) fn book(sizes: [usize; 6], affected: [usize; 6]) {
    for (i, n) in sizes.into_iter().enumerate() {
        LENGTHS[i].fetch_add(n as u64, Relaxed);
        PEAKS[i].fetch_max(n as u64, Relaxed);
        AFFECTED[i].fetch_add(affected[i] as u64, Relaxed);
    }
    UNMAP_BOOK_CALLS.fetch_add(1, Relaxed);
}

pub(crate) fn frame(frame: u64) {
    use std::fmt::Write;
    let mut locks = BTreeMap::<Site, [u64; 4]>::new();
    {
        let sites = SITES.lock().unwrap_or_else(|e| e.into_inner());
        for (site, counts) in sites.iter() {
            let sums = locks.entry(*site).or_default();
            for (sum, metric) in sums.iter_mut().zip([&counts.calls, &counts.acquired, &counts.wait, &counts.hold]) {
                *sum += metric.swap(0, Relaxed);
            }
        }
    }
    let mut sites = String::new();
    for ((lock, location), [calls, acquired, wait, hold]) in locks {
        if calls != 0 || hold != 0 {
            let file = location.file().rsplit(['/', '\\']).next().unwrap_or_default();
            let _ = write!(sites, "{lock}:{file}:{}={calls},{acquired},{wait},{hold};", location.line());
        }
    }
    let [mapped, unmapped, resolve, owned, range] = CALLS.each_ref().map(|n| n.swap(0, Relaxed));
    let [map_bytes, unmap_bytes] = BYTES.each_ref().map(|n| n.swap(0, Relaxed));
    let book_calls = UNMAP_BOOK_CALLS.swap(0, Relaxed);
    let sizes = LENGTHS.each_ref().map(|n| n.swap(0, Relaxed));
    let peaks = PEAKS.each_ref().map(|n| n.swap(0, Relaxed));
    let affected = AFFECTED.each_ref().map(|n| n.swap(0, Relaxed));
    let [live, live_bytes, removed, removed_bytes] = LIFE.each_ref().map(|n| n.load(Relaxed));
    let index_work = INDEX_WORK.each_ref().map(|n| n.swap(0, Relaxed));
    tracing::info!(frame, live, live_bytes, removed, removed_bytes, ?index_work, mapped, unmapped, resolve, owned, range, map_bytes, unmap_bytes, book_calls,
        ?sizes, ?peaks, ?affected, %sites, "remap census");
}

// Gross size and number of still-live generation allocations, then the subset
// whose book reference has been removed. Readers never extend this census.
static LIFE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(super) struct GenerationLife {
    bytes: u64,
    removed: std::sync::atomic::AtomicBool,
}

impl GenerationLife {
    pub(super) fn new(bytes: u64) -> Self {
        LIFE[0].fetch_add(1, Relaxed);
        LIFE[1].fetch_add(bytes, Relaxed);
        Self { bytes, removed: std::sync::atomic::AtomicBool::new(false) }
    }

    pub(super) fn removed(&self) {
        if !self.removed.swap(true, Relaxed) {
            LIFE[2].fetch_add(1, Relaxed);
            LIFE[3].fetch_add(self.bytes, Relaxed);
        }
    }
}

impl Drop for GenerationLife {
    fn drop(&mut self) {
        if *self.removed.get_mut() {
            LIFE[3].fetch_sub(self.bytes, Relaxed);
            LIFE[2].fetch_sub(1, Relaxed);
        }
        LIFE[1].fetch_sub(self.bytes, Relaxed);
        LIFE[0].fetch_sub(1, Relaxed);
    }
}

#[derive(Clone, Copy)]
enum DropReason { GeometryMiss, StaleIdentity, PendingTranslation, Other }

thread_local! {
    static REASON: std::cell::Cell<Option<DropReason>> = const { std::cell::Cell::new(None) };
}
static DROPS: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

pub(crate) struct CommandReason(Option<DropReason>);

pub(crate) fn begin_command() -> CommandReason {
    CommandReason(REASON.replace(Some(DropReason::Other)))
}

impl Drop for CommandReason {
    fn drop(&mut self) {
        REASON.set(self.0);
    }
}

pub(super) fn geometry_failure(stale: bool) {
    if REASON.get().is_some() {
        REASON.set(Some(if stale { DropReason::StaleIdentity } else { DropReason::GeometryMiss }));
    }
}

pub(crate) fn pending_translation() {
    if REASON.get().is_some() {
        REASON.set(Some(DropReason::PendingTranslation));
    }
}

pub(crate) fn command_dropped() {
    DROPS[REASON.get().unwrap_or(DropReason::Other) as usize].fetch_add(1, Relaxed);
}

pub(crate) fn drop_report() {
    let [geometry_miss, stale_identity, pending_translation, other] = DROPS.each_ref().map(|n| n.swap(0, Relaxed));
    tracing::info!(geometry_miss, stale_identity, pending_translation, other, "draw drop reasons");
}
