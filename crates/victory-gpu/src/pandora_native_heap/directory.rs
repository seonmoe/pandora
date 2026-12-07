//! The first N908 refusal came from 25 recordings that had yet to submit.
//! One recording pinned eight versions. Keep one physical view heap and
//! retain the descriptor generations an immutable page directory can reach.
//! A new logical slot gets its identity index if it is free. Rewrites whose
//! identity slots are still read use spare descriptors in the table arena.

use super::heap::{Mapped, PersistentView};
use super::{CHUNK_SLOTS, IDENTITY_SLOTS, META_BYTES, MetaRecord, NULL_SLOT, SlotView, VIEW_SLOTS};
use crate::pandora_native_rec::TrackedResource;
use victory_shader::emit::{NATIVE_DIRECTORY_PAGES, NATIVE_NULL_BANK, NATIVE_PAGE_SHIFT};
use std::cell::RefCell;
use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;
use std::sync::{Arc, Mutex};
use windows::Win32::Graphics::Direct3D12::ID3D12Device;

const PAGE_SLOTS: u32 = 1 << NATIVE_PAGE_SHIFT;
const PAGE_BYTES: u32 = PAGE_SLOTS * 4;
const LOGICAL_PAGES: u32 = IDENTITY_SLOTS / PAGE_SLOTS;
const ROOT_WORDS: u32 = LOGICAL_PAGES + 1;
const ROOT_BYTES: u32 = (ROOT_WORDS * 4).next_multiple_of(16);
const PAGE_COUNT: u32 = NATIVE_DIRECTORY_PAGES;
const ROOT_COUNT: u32 = 2048;
const PAGES_PER_GROUP: usize = 32;
const META_END: u32 = VIEW_SLOTS * META_BYTES;
const _: () = assert!(META_END + PAGE_COUNT * PAGE_BYTES == victory_shader::emit::NATIVE_INDEX_BASE);

#[derive(Default)]
struct FreeRanges {
    by_address: BTreeMap<u32, u32>,
    by_size: BTreeSet<(u32, Reverse<u32>)>,
    // Published views always own one slot. Returned slots can satisfy
    // the next view without splitting or coalescing an extent.
    view_slots: Vec<u32>,
}

impl FreeRanges {
    fn new(range: Range<u32>) -> Self {
        let mut free = Self::default();
        free.insert(range);
        free
    }

    fn insert(&mut self, range: Range<u32>) {
        self.by_size.insert((range.end - range.start, Reverse(range.start)));
        self.by_address.insert(range.start, range.end);
    }

    fn remove(&mut self, start: u32) -> Option<u32> {
        let end = self.by_address.remove(&start)?;
        self.by_size.remove(&(end - start, Reverse(start)));
        Some(end)
    }

    fn take(&mut self, len: u32, high: bool) -> Option<Range<u32>> {
        self.take_range(len, high).or_else(|| {
            self.join_view_slots();
            self.take_range(len, high)
        })
    }

    fn take_range(&mut self, len: u32, high: bool) -> Option<Range<u32>> {
        let (&start, &end) = if high {
            self.by_address.iter().rev().find(|&(&start, &end)| end - start >= len)?
        } else {
            self.by_address.iter().find(|&(&start, &end)| end - start >= len)?
        };
        Some(self.cut(start..end, len, high))
    }

    fn take_best(&mut self, len: u32) -> Option<Range<u32>> {
        let fitting = (len, Reverse(u32::MAX))..;
        let ready = self.by_size.range(fitting.clone()).next().copied();
        let (size, Reverse(start)) = ready.or_else(|| {
            self.join_view_slots();
            self.by_size.range(fitting).next().copied()
        })?;
        Some(self.cut(start..start + size, len, true))
    }

    fn view_slot(&mut self) -> Option<u32> {
        self.view_slots.pop().or_else(|| self.take_range(1, false).map(|range| range.start))
    }

    fn view_slot_batch(&mut self, out: &mut Vec<u32>, max: usize) -> Option<u32> {
        const MIN_VIEW_SLOTS_FOR_BATCH: usize = 64;
        const MIN_RANGE_FOR_BATCH: u32 = 1024;
        if self.view_slots.len() >= MIN_VIEW_SLOTS_FOR_BATCH {
            let take = max.min(self.view_slots.len() - 1);
            let split = self.view_slots.len() - take;
            out.extend_from_slice(&self.view_slots[split..]);
            self.view_slots.truncate(split);
            return out.pop();
        }
        if let Some(slot) = self.view_slots.pop() {
            return Some(slot);
        }
        // Always consume the smallest available extent first (O(log N)) so
        // single-slot views fill small gaps instead of fragmenting the largest
        // contiguous range.
        if let Some((size, Reverse(start))) = self.by_size.first().copied() {
            if size >= MIN_RANGE_FOR_BATCH {
                let count = (max as u32).min(size);
                let range = self.cut(start..start + size, count, false);
                for slot in (range.start + 1..range.end).rev() {
                    out.push(slot);
                }
                return Some(range.start);
            }
            return Some(self.cut(start..start + size, 1, false).start);
        }
        None
    }

    fn join_view_slots(&mut self) {
        // A contiguous allocation may need space from the same arena.
        // Transfer these slots back to the range indexes when it does.
        let mut slots = std::mem::take(&mut self.view_slots);
        slots.sort_unstable();
        let mut runs = slots.into_iter().peekable();
        while let Some(first) = runs.next() {
            let mut end = first + 1;
            while runs.next_if_eq(&end).is_some() {
                end += 1;
            }
            self.give(first..end);
        }
    }

    fn cut(&mut self, Range { start, end }: Range<u32>, len: u32, high: bool) -> Range<u32> {
        self.remove(start);
        if high {
            if start != end - len {
                self.insert(start..end - len);
            }
            end - len..end
        } else {
            if start + len != end {
                self.insert(start + len..end);
            }
            start..start + len
        }
    }

    fn give(&mut self, mut range: Range<u32>) {
        if let Some((&start, &end)) = self.by_address.range(..range.start).next_back()
            && end == range.start
        {
            self.remove(start);
            range.start = start;
        }
        if let Some(end) = self.remove(range.end) {
            range.end = end;
        }
        self.insert(range);
    }
}

type Pool = Arc<Mutex<FreeRanges>>;

#[derive(Default)]
struct Returned {
    ranges: Vec<(Pool, Range<u32>)>,
    slots: Vec<(Pool, Vec<u32>)>,
}

thread_local! {
    static RETURNED: RefCell<Option<Returned>> = const { RefCell::new(None) };
}

/// The epoch retirement owner drops a whole descriptor generation batch.
/// Coalesce adjacent extents and return individual view slots in one
/// operation per arena.
/// Recorded GPU users retain their own allocations until their flight ends.
pub(crate) fn return_batch(work: impl FnOnce()) {
    struct ReturnBatch;

    impl Drop for ReturnBatch {
        fn drop(&mut self) {
            #[cfg(feature = "diagnostics")]
            let _timer = super::profile::Stage::RetirePool.sample();
            let Returned { mut ranges, slots } = RETURNED.with_borrow_mut(|batch| batch.take().unwrap_or_default());
            for (pool, mut slots) in slots {
                pool.lock().unwrap_or_else(|e| e.into_inner()).view_slots.append(&mut slots);
            }
            ranges.sort_unstable_by_key(|(pool, range)| (Arc::as_ptr(pool), range.start));
            ranges.dedup_by(|(next_pool, next), (pool, range)| {
                if Arc::ptr_eq(pool, next_pool) && range.end == next.start {
                    range.end = next.end;
                    true
                } else {
                    false
                }
            });
            for ranges in ranges.chunk_by(|(left, _), (right, _)| Arc::ptr_eq(left, right)) {
                let mut free = ranges[0].0.lock().unwrap_or_else(|e| e.into_inner());
                for (_, range) in ranges {
                    free.give(range.clone());
                }
            }
        }
    }

    let started = RETURNED.with_borrow_mut(|batch| {
        if batch.is_some() {
            return false;
        }
        *batch = Some(Returned::default());
        true
    });
    let _batch = started.then(|| ReturnBatch);
    work();
}

pub(super) struct Allocation {
    pool: Pool,
    range: Range<u32>,
}

impl Allocation {
    fn take(pool: &Pool, len: u32, high: bool) -> Option<Self> {
        let range = pool.lock().unwrap_or_else(|e| e.into_inner()).take(len, high)?;
        Some(Self { pool: pool.clone(), range })
    }

    pub(super) fn first(&self) -> u32 {
        self.range.start
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        let queued = RETURNED.try_with(|returned| {
            let mut returned = returned.borrow_mut();
            let Some(batch) = returned.as_mut() else { return false };
            batch.ranges.push((self.pool.clone(), self.range.clone()));
            true
        }).unwrap_or(false);
        if !queued {
            self.pool.lock().unwrap_or_else(|e| e.into_inner()).give(self.range.clone());
        }
    }
}

/// One published descriptor. Directory extents and view slots share the
/// same heap capacity, but a released view normally serves another view.
pub(super) struct ViewSlot {
    pool: Pool,
    index: u32,
}

impl ViewSlot {
    pub(super) fn index(&self) -> u32 {
        self.index
    }
}

impl Drop for ViewSlot {
    fn drop(&mut self) {
        let queued = RETURNED.try_with(|returned| {
            let mut returned = returned.borrow_mut();
            let Some(batch) = returned.as_mut() else { return false };
            if let Some((_, slots)) = batch.slots.iter_mut().find(|(pool, _)| Arc::ptr_eq(pool, &self.pool)) {
                slots.push(self.index);
            } else {
                batch.slots.push((self.pool.clone(), vec![self.index]));
            }
            true
        }).unwrap_or(false);
        if !queued {
            self.pool.lock().unwrap_or_else(|e| e.into_inner()).view_slots.push(self.index);
        }
    }
}

#[derive(Clone)]
pub(super) struct TablePool(Pool);

#[derive(Default)]
struct SnapshotRing {
    chunk: Option<Arc<Allocation>>,
    next: u32,
}

const VIEW_SLOT_BATCH: usize = 32;

#[derive(Default)]
struct ViewSlotCache {
    pool: Option<Pool>,
    slots: Vec<u32>,
}

impl ViewSlotCache {
    fn flush(&mut self) {
        if let Some(pool) = self.pool.take() && !self.slots.is_empty() {
            pool.lock().unwrap_or_else(|e| e.into_inner()).view_slots.append(&mut self.slots);
        } else {
            self.slots.clear();
        }
    }
}

impl Drop for ViewSlotCache {
    fn drop(&mut self) {
        self.flush();
    }
}

thread_local! {
    static SNAPSHOT_RING: std::cell::RefCell<SnapshotRing> = const {
        std::cell::RefCell::new(SnapshotRing { chunk: None, next: 0 })
    };
    static VIEW_SLOT_CACHE: std::cell::RefCell<ViewSlotCache> = const {
        std::cell::RefCell::new(ViewSlotCache { pool: None, slots: Vec::new() })
    };
}

impl TablePool {
    pub(super) fn new(range: Range<u32>) -> Self {
        Self(Arc::new(Mutex::new(FreeRanges::new(range))))
    }

    pub(super) fn page(&self, len: u32) -> Option<Allocation> {
        Allocation::take(&self.0, len, false)
    }

    pub(super) fn view_slot(&self) -> Option<ViewSlot> {
        let index = VIEW_SLOT_CACHE.try_with(|cache| {
            let mut cache = cache.borrow_mut();
            if cache.pool.as_ref().is_some_and(|pool| Arc::ptr_eq(pool, &self.0)) {
                if let Some(index) = cache.slots.pop() {
                    return Some(index);
                }
            } else {
                cache.flush();
            }
            let index = self.0.lock().unwrap_or_else(|e| e.into_inner())
                .view_slot_batch(&mut cache.slots, VIEW_SLOT_BATCH)?;
            if !cache.slots.is_empty() {
                cache.pool = Some(self.0.clone());
            }
            Some(index)
        }).unwrap_or_else(|_| self.0.lock().unwrap_or_else(|e| e.into_inner()).view_slot())?;
        Some(ViewSlot { pool: self.0.clone(), index })
    }

    pub(super) fn published_table(&self, len: u32) -> Option<Allocation> {
        if len == 0 {
            return None;
        }
        // A producer can publish thousands of short spans between resets.
        // Reusing the smallest fitting extent avoids scanning other free
        // holes under the shared lock and leaves large ranges available.
        let range = self.0.lock().unwrap_or_else(|e| e.into_inner()).take_best(len)?;
        Some(Allocation { pool: self.0.clone(), range })
    }

    /// Reserve a chunk from the shared arena, then bump on the recording
    /// thread. Each finished table retains the chunk through its last flight.
    pub(super) fn snapshot(&self, len: u32) -> Option<(u32, Arc<Allocation>)> {
        if len == 0 {
            return None;
        }
        if len > CHUNK_SLOTS {
            return self.exact(len);
        }
        SNAPSHOT_RING.with_borrow_mut(|ring| {
            if !ring.chunk.as_ref().is_some_and(|chunk| {
                Arc::ptr_eq(&chunk.pool, &self.0) && chunk.range.end - ring.next >= len
            }) {
                ring.chunk = None;
                #[cfg(feature = "diagnostics")]
                let mut mark = crate::copystat::stage_mark();
                let chunk = Allocation::take(&self.0, CHUNK_SLOTS, false);
                #[cfg(feature = "diagnostics")]
                crate::copystat::stage("bind.native_chunk_reserve", &mut mark);
                let Some(chunk) = chunk else { return self.exact(len) };
                ring.next = chunk.first();
                ring.chunk = Some(Arc::new(chunk));
            }
            let first = ring.next;
            ring.next += len;
            let chunk = if ring.chunk.as_ref().is_some_and(|chunk| ring.next == chunk.range.end) {
                ring.chunk.take()
            } else {
                ring.chunk.clone()
            };
            Some((first, chunk?))
        })
    }

    fn exact(&self, len: u32) -> Option<(u32, Arc<Allocation>)> {
        let allocation = Allocation::take(&self.0, len, false)?;
        Some((allocation.first(), Arc::new(allocation)))
    }
}

/// Recorders append to pages from the native table arena. Each recorder owns
/// its bump cursor and only touches the shared arena at refill. A full page
/// returns when its last published range is released by the table index or
/// its GPU flight.
pub(super) struct PublishedTables {
    arena: TablePool,
}

struct TablePage {
    range: Arc<Allocation>,
    next: u32,
}

pub(super) struct PublishedAllocation {
    first: u32,
    _page: Arc<Allocation>,
}

thread_local! {
    static TABLE_PAGE: std::cell::RefCell<Option<TablePage>> = const { std::cell::RefCell::new(None) };
}

impl TablePage {
    fn take(&mut self, len: u32) -> Option<PublishedAllocation> {
        let end = self.next.checked_add(len)?;
        if end > self.range.range.end {
            return None;
        }
        let first = self.next;
        self.next = end;
        Some(PublishedAllocation { first, _page: self.range.clone() })
    }
}

impl PublishedAllocation {
    pub(super) fn first(&self) -> u32 {
        self.first
    }
}

impl PublishedTables {
    pub(super) fn new(arena: TablePool) -> Self {
        Self { arena }
    }

    pub(super) fn allocate(&self, len: u32) -> Option<PublishedAllocation> {
        if len == 0 {
            return None;
        }
        TABLE_PAGE.with_borrow_mut(|page| {
            if let Some(page) = page.as_mut().filter(|page| Arc::ptr_eq(&page.range.pool, &self.arena.0))
                && let Some(allocation) = page.take(len)
            {
                return Some(allocation);
            }
            *page = None;
            let range = self.arena.published_table(CHUNK_SLOTS.max(len))
                .or_else(|| self.arena.published_table(len))?;
            let next = range.first();
            let page = page.insert(TablePage { range: Arc::new(range), next });
            page.take(len)
        })
    }
}

/// A persistent view either leases its identity slot or owns an arena slot.
enum Location {
    Home { slot: u32, homes: Arc<Mutex<BTreeSet<u32>>> },
    Overlay(Allocation),
    Producer(Arc<PersistentView>),
}

impl Location {
    fn slot(&self) -> u32 {
        match self {
            Self::Home { slot, .. } => *slot,
            Self::Overlay(allocation) => allocation.first(),
            Self::Producer(view) => view.slot(),
        }
    }
}

impl Drop for Location {
    fn drop(&mut self) {
        if let Self::Home { slot, homes } = self {
            homes.lock().unwrap_or_else(|e| e.into_inner()).remove(slot);
        }
    }
}

struct Physical {
    location: Location,
    _backing: Option<Arc<TrackedResource>>,
    _capture: super::publication::CapturedSlot,
}

#[cfg(feature = "diagnostics")]
struct CopyAudit {
    owners: Box<[std::sync::Weak<Physical>]>,
    unsent_publications: u64,
    unsent_replacements: u64,
}

#[cfg(feature = "diagnostics")]
impl CopyAudit {
    fn publish(&mut self, physical: &Arc<Physical>, ticket: u64) {
        let owner = &mut self.owners[physical.location.slot() as usize];
        if ticket != 0 && ticket > crate::pandora_engine_upload::sent_ticket() {
            self.unsent_publications += 1;
            self.unsent_replacements += u64::from(owner.strong_count() != 0);
        }
        *owner = Arc::downgrade(physical);
    }
}

struct Page {
    allocation: Allocation,
    slots: Vec<Option<Arc<Physical>>>,
}

impl Page {
    fn offset(&self) -> u32 {
        META_END + self.allocation.first() * PAGE_BYTES
    }
}

pub(super) struct Generation {
    _root: RootLease,
    pages: Vec<Arc<[Option<Arc<Page>>; PAGES_PER_GROUP]>>,
    offsets: Box<[u32; ROOT_WORDS as usize]>,
    pub(super) va: u64,
}

struct RootBlock {
    mapped: Mapped,
    pool: Pool,
}

impl RootBlock {
    fn new(device: &ID3D12Device, card: bool) -> windows::core::Result<Arc<Self>> {
        let mapped = Mapped::new(device, (ROOT_BYTES * ROOT_COUNT) as usize, card)?;
        let pool = Arc::new(Mutex::new(FreeRanges::new(0..ROOT_COUNT)));
        Ok(Arc::new(Self { mapped, pool }))
    }

    fn allocate(self: &Arc<Self>) -> Option<RootLease> {
        let allocation = Allocation::take(&self.pool, 1, false)?;
        Some(RootLease { allocation, block: self.clone() })
    }
}

struct RootLease {
    allocation: Allocation,
    block: Arc<RootBlock>,
}

#[derive(Debug)]
pub(super) enum Exhausted {
    Root,
    Page,
    View,
}

pub(super) struct Directory {
    roots: Vec<Arc<RootBlock>>,
    pages: Pool,
    views: Pool,
    homes: Arc<Mutex<BTreeSet<u32>>>,
    dirty: BTreeMap<u32, BTreeSet<u32>>,
    current: Arc<Generation>,
    ready: bool,
    empty: Arc<Generation>,
    #[cfg(feature = "diagnostics")]
    copy_audit: Option<CopyAudit>,
}

impl Directory {
    pub(super) fn new(device: &ID3D12Device, card: bool, meta: &Mapped) -> windows::core::Result<Self> {
        let roots = RootBlock::new(device, card)?;
        for i in 0..PAGE_SLOTS {
            meta.write((META_END + i * 4) as usize, NULL_SLOT);
        }
        let root = roots.allocate().expect("new directory pool");
        let empty_group = Arc::new(std::array::from_fn(|_| None));
        let pages = vec![empty_group; (LOGICAL_PAGES as usize).div_ceil(PAGES_PER_GROUP)];
        let current = Arc::new(Self::write_root(root, pages, Box::new([META_END; ROOT_WORDS as usize])));
        Ok(Self {
            roots: vec![roots], pages: Arc::new(Mutex::new(FreeRanges::new(1..PAGE_COUNT))),
            views: Arc::new(Mutex::new(FreeRanges::new(IDENTITY_SLOTS..NATIVE_NULL_BANK))),
            homes: Arc::default(), dirty: BTreeMap::new(), empty: current.clone(), current, ready: true,
            #[cfg(feature = "diagnostics")]
            copy_audit: crate::asked_for!("VICTORY_NATIVE_SHADOW").then(|| CopyAudit {
                owners: vec![std::sync::Weak::new(); NATIVE_NULL_BANK as usize].into_boxed_slice(),
                unsent_publications: 0, unsent_replacements: 0,
            }),
        })
    }

    fn write_root(
        root: RootLease, pages: Vec<Arc<[Option<Arc<Page>>; PAGES_PER_GROUP]>>,
        offsets: Box<[u32; ROOT_WORDS as usize]>,
    ) -> Generation {
        let start = ROOT_BYTES * root.allocation.first();
        root.block.mapped.write_u32_slice(start as usize, offsets.as_slice());
        Generation { va: root.block.mapped.va() + u64::from(start), _root: root, pages, offsets }
    }

    fn allocate_root(&mut self, device: &ID3D12Device, card: bool) -> Result<RootLease, Exhausted> {
        if let Some(root) = self.roots.iter().find_map(RootBlock::allocate) {
            return Ok(root);
        }
        let block = RootBlock::new(device, card).map_err(|_| Exhausted::Root)?;
        let root = block.allocate().ok_or(Exhausted::Root)?;
        self.roots.push(block);
        #[cfg(feature = "diagnostics")]
        tracing::info!(blocks = self.roots.len(), "native descriptor directory allocated another root block");
        Ok(root)
    }

    pub(super) fn retire_roots(&mut self) {
        // The empty directory retains the first block. Other blocks exist
        // only while roots in them are reachable from recorders or flights.
        if self.roots.len() > 1 {
            self.roots.retain(|block| Arc::strong_count(block) != 1);
        }
    }

    pub(super) fn dirty(&mut self, slot: u32) {
        self.dirty.entry(slot >> NATIVE_PAGE_SHIFT).or_default().insert(slot);
    }

    pub(super) fn table(&self, len: u32) -> Option<Allocation> {
        if len == 0 {
            return None;
        }
        Allocation::take(&self.views, len, false)
    }

    pub(super) fn table_pool(&self) -> TablePool {
        TablePool(self.views.clone())
    }

    pub(super) fn empty(&self) -> Arc<Generation> {
        self.empty.clone()
    }

    pub(super) fn bytes(&self) -> u64 {
        u64::from(PAGE_COUNT * PAGE_BYTES) + self.roots.len() as u64 * u64::from(ROOT_COUNT * ROOT_BYTES)
    }

    #[cfg(feature = "diagnostics")]
    pub(super) fn copy_audit(&self) -> Option<(u64, u64)> {
        self.copy_audit.as_ref().map(|audit| (audit.unsent_publications, audit.unsent_replacements))
    }

    /// Catch up only changed pages, then atomically select their new root.
    /// On allocation failure the partial build drops its private slots and
    /// leaves the original root and all pending writes available for retry.
    pub(super) fn pending(&self) -> bool {
        !self.dirty.is_empty()
    }

    pub(super) fn current(&self) -> Option<Arc<Generation>> {
        self.ready.then(|| self.current.clone())
    }

    pub(super) fn commit<'a>(
        &mut self, device: &ID3D12Device, card: bool, meta: &Mapped,
        view: impl Fn(u32) -> (&'a SlotView, &'a super::publication::CapturedSlot),
        copy: impl Fn(u32, u32, &SlotView),
    ) -> Result<(), Exhausted> {
        let committed = self.build(device, card, meta, view, copy);
        self.ready = committed.is_ok();
        committed
    }

    fn build<'a>(
        &mut self, device: &ID3D12Device, card: bool, meta: &Mapped,
        view: impl Fn(u32) -> (&'a SlotView, &'a super::publication::CapturedSlot),
        copy: impl Fn(u32, u32, &SlotView),
    ) -> Result<(), Exhausted> {
        let root = self.allocate_root(device, card)?;
        let mut pages = self.current.pages.clone();
        let mut offsets = self.current.offsets.clone();
        for (&number, changes) in &self.dirty {
            let number = number as usize;
            let group = Arc::make_mut(&mut pages[number / PAGES_PER_GROUP]);
            let entry = &mut group[number % PAGES_PER_GROUP];
            let mut slots = entry.as_ref().map_or_else(
                || vec![None; PAGE_SLOTS as usize], |page| page.slots.clone(),
            );
            for &slot in changes {
                let i = (slot & (PAGE_SLOTS - 1)) as usize;
                let (view, capture) = view(slot);
                // Traversal descriptors carry a logical address in metadata
                // and use the title payload directory for the actual reads.
                slots[i] = if view.backing.is_some() || view.meta != MetaRecord::NONE || view.address != 0 || view.stride_word != 0 {
                    let location = if let Some(persistent) = capture.as_ref().and_then(|capture| capture.persistent()) {
                        Location::Producer(persistent.clone())
                    } else if self.homes.lock().unwrap_or_else(|e| e.into_inner()).insert(slot) {
                        Location::Home { slot, homes: self.homes.clone() }
                    } else {
                        Location::Overlay(Allocation::take(&self.views, 1, true).ok_or(Exhausted::View)?)
                    };
                    let physical = Arc::new(Physical { location, _backing: view.backing.clone(), _capture: capture.clone() });
                    #[cfg(feature = "diagnostics")]
                    if let Some(audit) = &mut self.copy_audit && !matches!(physical.location, Location::Producer(_)) {
                        audit.publish(&physical, view.copy_ticket);
                    }
                    if !matches!(physical.location, Location::Producer(_)) {
                        copy(physical.location.slot(), slot, view);
                    }
                    Some(physical)
                } else {
                    None
                };
            }
            *entry = if slots.iter().any(Option::is_some) {
                let page = Page { allocation: Allocation::take(&self.pages, 1, false).ok_or(Exhausted::Page)?, slots };
                let mut words = [NULL_SLOT; PAGE_SLOTS as usize];
                for (dst, slot) in words.iter_mut().zip(&page.slots) {
                    if let Some(p) = slot {
                        *dst = p.location.slot();
                    }
                }
                meta.write_u32_slice(page.offset() as usize, &words);
                Some(Arc::new(page))
            } else {
                None
            };
            offsets[number] = entry.as_ref().map_or(META_END, |page| page.offset());
        }
        self.current = Arc::new(Self::write_root(root, pages, offsets));
        self.dirty.clear();
        Ok(())
    }
}

impl Generation {
    #[cfg(feature = "diagnostics")]
    pub(super) fn captured_view(&self, slot: u32) -> Option<super::SlotView> {
        let number = (slot >> NATIVE_PAGE_SHIFT) as usize;
        self.pages.get(number / PAGES_PER_GROUP)?
            .get(number % PAGES_PER_GROUP)?.as_ref()?
            .slots.get((slot & (PAGE_SLOTS - 1)) as usize)?.as_ref()?
            ._capture.as_ref().map(|view| view.for_directory())
    }

    pub(super) fn physical(&self, slot: u32) -> u32 {
        if slot >= IDENTITY_SLOTS {
            return NULL_SLOT;
        }
        let number = (slot >> NATIVE_PAGE_SHIFT) as usize;
        self.pages.get(number / PAGES_PER_GROUP)
            .and_then(|group| group[number % PAGES_PER_GROUP].as_ref())
            .and_then(|page| page.slots[(slot & (PAGE_SLOTS - 1)) as usize].as_ref())
            .map_or(NULL_SLOT, |physical| physical.location.slot())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::Graphics::Direct3D12::D3D12CreateDevice;

    #[test]
    fn returns_adjacent_allocations_as_one_range_after_the_batch() {
        let pool = TablePool::new(0..8);
        let _low = pool.page(1).unwrap();
        let first = pool.page(2).unwrap();
        let second = pool.page(2).unwrap();
        let _high = pool.page(3).unwrap();

        return_batch(|| {
            drop(second);
            drop(first);
            assert!(pool.page(1).is_none());
        });

        let reused = pool.page(4).unwrap();
        assert_eq!(reused.first(), 1);
        assert!(pool.page(1).is_none());
    }


    #[test]
    fn retired_view_slots_preserve_shared_extent_capacity() {
        let pool = TablePool::new(0..5);
        let first = pool.view_slot().unwrap();
        let second = pool.view_slot().unwrap();
        let third = pool.view_slot().unwrap();
        let end = pool.published_table(2).unwrap();

        return_batch(|| {
            drop(second);
            drop(first);
            assert!(pool.view_slot().is_none());
        });

        let reused = pool.view_slot().unwrap();
        assert_eq!(reused.index(), 0);
        assert!(pool.published_table(2).is_none());
        drop(third);
        let extent = pool.published_table(2).unwrap();
        assert_eq!(extent.first(), 1);
        assert_eq!(end.first(), 3);
        assert!(pool.view_slot().is_none());
    }

    #[test]
    fn published_spans_use_the_smallest_extent_and_return_it_to_both_indexes() {
        let mut free = FreeRanges::new(0..32);
        let low = free.take(8, false).unwrap();
        let middle = free.take(8, false).unwrap();
        let top = free.take(4, true).unwrap();
        free.give(low);
        let small = free.take_best(6).unwrap();
        assert_eq!(small, 2..8);
        let large = free.take_best(10).unwrap();
        assert_eq!(large, 18..28);
        assert_eq!(free.take_best(3), None);
        for held in [small, top, large, middle] {
            free.give(held);
        }
        assert_eq!(free.take_best(32), Some(0..32));
        assert!(free.by_address.is_empty() && free.by_size.is_empty());
    }

    #[test]
    fn recorder_pages_append_and_recycle_after_the_last_lease() {
        let arena = TablePool::new(0..CHUNK_SLOTS * 2);
        let publisher = PublishedTables::new(arena.clone());
        let first = publisher.allocate(3).unwrap();
        let second = publisher.allocate(3).unwrap();
        assert_eq!(first.first() + 3, second.first());
        drop(first);
        let next = publisher.allocate(3).unwrap();
        assert_eq!(next.first(), second.first() + 3);
        let following_page = publisher.allocate(CHUNK_SLOTS).unwrap();
        assert!(arena.published_table(CHUNK_SLOTS).is_none());
        drop(second);
        assert!(arena.published_table(CHUNK_SLOTS).is_none());
        drop(next);
        assert!(arena.published_table(CHUNK_SLOTS).is_some());
        assert_eq!(following_page.first(), 0);
    }

    #[test]
    fn busy_root_blocks_grow_and_retire_with_their_leases() {
        let Ok(adapter) = crate::host::warp_adapter() else { return };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the software adapter.
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let device = device.unwrap();
        let meta = Mapped::new(&device, victory_shader::emit::NATIVE_INDEX_BASE as usize, false).unwrap();
        let mut directory = Directory::new(&device, false, &meta).unwrap();
        let roots: Vec<_> = (1..ROOT_COUNT).map(|_| directory.allocate_root(&device, false).unwrap()).collect();
        let another = directory.allocate_root(&device, false).unwrap();
        assert_eq!(directory.roots.len(), 2);
        assert!(!Arc::ptr_eq(&roots[0].block, &another.block));
        drop(roots);
        directory.retire_roots();
        assert_eq!(directory.roots.len(), 2);
        drop(another);
        directory.retire_roots();
        assert_eq!(directory.roots.len(), 1);
    }

    #[test]
    fn view_slot_batch_drains_returned_slots_and_preserves_largest_extent() {
        let mut free = FreeRanges::new(0..4096);
        let hole = free.take(128, false).unwrap();
        let _pin = free.take(16, false).unwrap();
        // Large contiguous block remains at 144..4096 (3952 slots).
        free.give(hole);
        let mut out = Vec::new();
        // Small gap (0..128) is consumed before touching the large 3952-slot block.
        let first = free.view_slot_batch(&mut out, 32).unwrap();
        assert_eq!(first, 0);
        assert!(out.is_empty());
        assert_eq!(free.by_size.last().copied(), Some((3952, Reverse(144))));

        // Returned view slots (< 64) are drained before carving any range.
        free.view_slots.push(first);
        let reused = free.view_slot_batch(&mut out, 32).unwrap();
        assert_eq!(reused, 0);
        assert!(free.view_slots.is_empty());
        assert_eq!(free.by_size.last().copied(), Some((3952, Reverse(144))));
    }
}
