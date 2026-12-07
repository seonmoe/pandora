//! Static geometry backups from console build's buffer and view publishers.
//! The CPU and graphics windows name the same geometry. Publication copies
//! only proven buffer spans, with immutable suballocations so a remap or
//! another write cannot replace the bytes of a list already recorded.

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicU64, Ordering};
use std::ops::{Deref, DerefMut};
use std::sync::{Arc, LazyLock, Mutex, RwLock, RwLockReadGuard, RwLockWriteGuard};

use windows::Win32::Graphics::Direct3D12::*;
use crate::{pandora_engine_address, pandora_engine_alloc, pandora_engine_upload};

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
struct Span {
    start: u64,
    end: u64,
}

impl Span {
    fn new(start: u64, bytes: u64) -> Option<Self> {
        (start != 0 && bytes != 0).then_some(Self { start, end: start.checked_add(bytes)? })
    }

    fn bytes(self) -> u64 {
        self.end - self.start
    }

    fn contains(self, other: Self) -> bool {
        self.start <= other.start && other.end <= self.end
    }

    fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Disjoint spans of completed asset writes. Subtract the changed portion
/// on remap, so an adjacent mesh sharing a physical page is not republished.
#[derive(Default)]
struct Coverage(BTreeMap<u64, u64>);

impl Coverage {
    fn contains(&self, span: Span) -> bool {
        self.0.range(..=span.start).next_back().is_some_and(|(_, &end)| span.end <= end)
    }

    fn add(&mut self, mut span: Span) {
        if let Some((&start, &end)) = self.0.range(..=span.start).next_back()
            && end >= span.start
        {
            span.start = start;
            span.end = end.max(span.end);
        }
        while let Some((&start, &end)) = self.0.range(span.start..=span.end).next() {
            self.0.remove(&start);
            span.end = span.end.max(end);
        }
        self.0.insert(span.start, span.end);
    }

    fn remove(&mut self, span: Span) {
        let left = self.0.range(..span.start).next_back()
            .filter(|&(_, &end)| end > span.start).map(|(&start, &end)| (start, end));
        if let Some((start, end)) = left {
            self.0.insert(start, span.start);
            if end > span.end {
                self.0.insert(span.end, end);
            }
        }
        let last = self.0.extract_if(span.start..span.end, |_, _| true).last();
        if let Some((_, end)) = last.filter(|&(_, end)| span.end < end) {
            self.0.insert(span.end, end);
        }
    }
}

static ENABLED: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
static CHANGE: AtomicU64 = AtomicU64::new(0);
static REL_PUBLISHED: [AtomicU64; 2] = [AtomicU64::new(0), AtomicU64::new(0)];

pub(crate) fn release_line(frames: f64) {
    if !active() {
        return;
    }
    let count = REL_PUBLISHED[0].swap(0, Ordering::Relaxed);
    let bytes = REL_PUBLISHED[1].swap(0, Ordering::Relaxed);
    if count != 0 {
        tracing::info!(
            "engine geometry per frame: {:.1} buffers published ({:.2} MB), live={}",
            count as f64 / frames,
            bytes as f64 / frames / 1e6,
            book().current.len(),
        );
    }
}

pub fn asked() -> bool {
    crate::asked_for!("VICTORY_ENGINE_GEOMETRY", crate::asked_for!("VICTORY_NATIVE"))
}

pub fn enable() {
    ENABLED.store(true, Ordering::Release);
}

pub(crate) fn active() -> bool {
    ENABLED.load(Ordering::Acquire)
}

pub(crate) fn version() -> u64 {
    CHANGE.load(Ordering::Acquire)
}

pub(crate) fn diagnosing() -> bool {
    #[cfg(feature = "diagnostics")]
    return active() && meter::checking();
    #[cfg(not(feature = "diagnostics"))]
    false
}

pub fn windows(cpu: u64, gpu: u64, bytes: u64) {
    pandora_engine_address::windows(cpu, gpu, bytes);
}

fn canonical(span: Span) -> Span {
    let (start, end) = pandora_engine_address::canonical(span.start, span.end);
    Span { start, end }
}

fn streaming(span: Span) -> bool {
    pandora_engine_address::streaming(span.start, span.end)
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct ObjectExtent {
    span: Span,
    mapping: u64,
}

impl ObjectExtent {
    fn new(span: Span) -> Self {
        let mapping = pandora_engine_address::maps().through(span.start as usize, span.end as usize);
        Self { span, mapping }
    }
}

#[derive(Default)]
struct Book {
    objects: HashMap<u64, ObjectExtent>,
    object_spans: intervals::Index,
    /// Buffers known to be geometry, independent of whether bytes have arrived.
    candidates: BTreeMap<u64, Span>,
    current: BTreeMap<u64, Arc<Generation>>,
    stored: Coverage,
    open: HashMap<u64, Span>,
    open_spans: intervals::Index,
    dynamic: Coverage,
    removed: Vec<Arc<Generation>>,
}

impl Book {
    // Disjoint maps can intersect the changed span only at its predecessor
    // or at starts inside the span. Object and open extents use the index.
    fn first_overlap<T>(map: &BTreeMap<u64, T>, span: Span, bounds: impl Fn(&T) -> Span) -> u64 {
        map.range(..span.start).next_back().filter(|(_, entry)| bounds(entry).overlaps(span))
            .map_or(span.start, |(&start, _)| start)
    }

    fn iter<T>(map: &BTreeMap<u64, T>, span: Span, bounds: impl Fn(&T) -> Span)
        -> impl Iterator<Item = &T>
    {
        let first = Self::first_overlap(map, span, bounds);
        map.range(first..span.end).map(|(_, value)| value)
    }

    fn remove_current(&mut self, span: Span) {
        let first = Self::first_overlap(&self.current, span, |g| g.span);
        let before = self.removed.len();
        for (_, generation) in self.current.extract_if(first..span.end, |_, _| true) {
            #[cfg(feature = "diagnostics")]
            generation.life.removed();
            self.removed.push(generation);
        }
        if self.removed.len() != before {
            CHANGE.fetch_add(1, Ordering::Release);
        }
    }

    fn find(&self, span: Span) -> Option<&Arc<Generation>> {
        // A remap can update the stamps before it gets BOOK. Validate the
        // entire backing, including pages outside the requested subview.
        self.find_matching(span, |stored| {
            pandora_engine_address::maps().through(stored.start as usize, stored.end as usize)
        })
    }

    fn find_matching(&self, span: Span, stamp: impl FnOnce(Span) -> u64) -> Option<&Arc<Generation>> {
        let (_, generation) = self.current.range(..=span.start).next_back()?;
        (generation.span.contains(span) && stamp(generation.span) == generation.mapping).then_some(generation)
    }

    fn find_owned(&self, object: u64, span: Span) -> Option<&Arc<Generation>> {
        let owner = self.objects.get(&object).filter(|owner| owner.span.contains(span))?;
        self.find(owner.span).filter(|generation| generation.span == owner.span && generation.mapping == owner.mapping)
    }

    fn insert_current(&mut self, generation: Arc<Generation>) {
        let old = self.current.insert(generation.span.start, generation);
        debug_assert!(old.is_none());
        CHANGE.fetch_add(1, Ordering::Release);
    }

    fn insert_object(&mut self, object: u64, owner: ObjectExtent) -> Option<ObjectExtent> {
        let before = self.objects.insert(object, owner);
        if let Some(before) = before {
            self.object_spans.remove(before.span.start, before.span.end, object);
        }
        self.object_spans.insert(owner.span.start, owner.span.end, object);
        before
    }

    fn remove_object(&mut self, object: u64) -> Option<ObjectExtent> {
        let owner = self.objects.remove(&object)?;
        self.object_spans.remove(owner.span.start, owner.span.end, object);
        Some(owner)
    }

    fn insert_open(&mut self, record: u64, span: Span) {
        self.remove_open(record);
        self.open.insert(record, span);
        self.open_spans.insert(span.start, span.end, record);
    }

    fn remove_open(&mut self, record: u64) -> Option<Span> {
        let span = self.open.remove(&record)?;
        self.open_spans.remove(span.start, span.end, record);
        Some(span)
    }

    fn track(&mut self, span: Span) -> Option<Span> {
        let overlap = Self::iter(&self.candidates, span, |&s| s).next().copied();
        if let Some(known) = overlap {
            return known.contains(span).then_some(known);
        }
        self.candidates.insert(span.start, span);
        Some(span)
    }

    fn eligible(&self, span: Span) -> bool {
        !self.open_spans.overlaps(span.start, span.end) && !self.dynamic.overlaps(span)
    }

    fn unmap(&mut self, span: Span) {
        if !self.current.is_empty() {
            self.remove_current(span);
        }
        if !self.stored.0.is_empty() {
            self.stored.remove(span);
        }
        if !self.dynamic.0.is_empty() {
            self.dynamic.remove(span);
        }
        if !self.open.is_empty() {
            let open = &mut self.open;
            self.open_spans.drain_overlapping(span.start, span.end, |record| {
                open.remove(&record);
            });
        }
        if !self.candidates.is_empty() {
            let first = Self::first_overlap(&self.candidates, span, |&s| s);
            self.candidates.extract_if(first..span.end, |_, _| true).for_each(drop);
        }
        if !self.objects.is_empty() {
            let objects = &mut self.objects;
            self.object_spans.drain_overlapping(span.start, span.end, |object| {
                objects.remove(&object);
            });
        }
    }
}

impl Coverage {
    fn overlaps(&self, span: Span) -> bool {
        self.0.range(..span.end).next_back().is_some_and(|(_, &end)| end > span.start)
    }
}

static BOOK: LazyLock<RwLock<Book>> = LazyLock::new(|| RwLock::new(Book::default()));

#[cfg(feature = "diagnostics")]
type BookReadGuard<'a> = remap_meter::Timed<RwLockReadGuard<'a, Book>>;
#[cfg(not(feature = "diagnostics"))]
type BookReadGuard<'a> = RwLockReadGuard<'a, Book>;

#[cfg(feature = "diagnostics")]
type BookWriteGuard<'a> = remap_meter::Timed<RwLockWriteGuard<'a, Book>>;
#[cfg(not(feature = "diagnostics"))]
type BookWriteGuard<'a> = RwLockWriteGuard<'a, Book>;

#[cfg_attr(feature = "diagnostics", track_caller)]
fn lock_book(book: &RwLock<Book>) -> BookReadGuard<'_> {
    #[cfg(feature = "diagnostics")]
    let attempt = remap_meter::enter("BOOK", std::panic::Location::caller());
    let lock = book.read().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let lock = attempt.took(lock);
    lock
}

#[cfg_attr(feature = "diagnostics", track_caller)]
fn lock_book_write(book: &RwLock<Book>) -> BookWriteGuard<'_> {
    #[cfg(feature = "diagnostics")]
    let attempt = remap_meter::enter("BOOK", std::panic::Location::caller());
    let lock = book.write().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let lock = attempt.took(lock);
    lock
}

#[cfg_attr(feature = "diagnostics", track_caller)]
fn book() -> BookReadGuard<'static> {
    lock_book(&BOOK)
}

/// A writer removes lookup ownership while locked, then drops those
/// references on this call after unlocking. Lists and uploads own their
/// references independently through their fences.
struct BookLease<'a>(Option<BookWriteGuard<'a>>);

impl<'a> BookLease<'a> {
    #[cfg_attr(feature = "diagnostics", track_caller)]
    fn new(book: &'a RwLock<Book>) -> Self {
        Self(Some(lock_book_write(book)))
    }
}

impl Deref for BookLease<'_> {
    type Target = Book;

    fn deref(&self) -> &Book { self.0.as_ref().unwrap() }
}

impl DerefMut for BookLease<'_> {
    fn deref_mut(&mut self) -> &mut Book { self.0.as_mut().unwrap() }
}

impl Drop for BookLease<'_> {
    fn drop(&mut self) {
        let mut book = self.0.take().unwrap();
        let removed = std::mem::take(&mut book.removed);
        drop(book);
        drop(removed);
    }
}

#[cfg_attr(feature = "diagnostics", track_caller)]
fn book_write() -> BookLease<'static> {
    BookLease::new(&BOOK)
}

pub fn created(object: u64, gpu: u64, bytes: u64, initial: bool) {
    if !active() {
        return;
    }
    let Some(span) = Span::new(gpu, bytes).map(canonical) else { return };
    let owner;
    let should_publish;
    {
        let mut b = book_write();
        owner = ObjectExtent::new(span);
        b.remove_current(span);
        if let Some(ObjectExtent { span: old, .. }) = b.insert_object(object, owner) {
            b.remove_current(old);
            b.candidates.remove(&old.start);
            b.stored.remove(old);
            b.dynamic.remove(old);
        }
        if initial {
            b.stored.remove(span);
        }
        if b.track(span) != Some(span) {
            return;
        }
        should_publish = (initial || b.stored.contains(span)) && b.eligible(span);
    }
    if !should_publish {
        return;
    }
    let Some(generation) = prepare_generation(span, false) else { return };
    let mut b = book_write();
    if b.objects.get(&object) == Some(&owner) {
        commit_generation(&mut b, generation, if initial { Source::Create } else { Source::Storage });
    }
}

/// Register the borrowed backing selected by the engine's asset placement.
/// Completed storage and asset writebacks use the same publisher as the
/// other geometry assets. Construction supplies the identity and extent.
pub fn placed_raw_root(object: u64, cpu: u64, gpu: u64, bytes: u64) {
    if pandora_engine_address::streaming_pair(cpu, gpu, bytes) {
        created(object, gpu, bytes, false);
    }
}

pub fn destroyed(object: u64) {
    if !active() || !book().objects.contains_key(&object) {
        return;
    }
    let mut b = book_write();
    if let Some(ObjectExtent { span, .. }) = b.remove_object(object) {
        b.remove_current(span);
        b.candidates.remove(&span.start);
        b.stored.remove(span);
        b.dynamic.remove(span);
    }
}

/// Placed reads of archive-backed data are learnt once from the engine's
/// view builders. Scratch views over transient memory must have another
/// role: an address and a structure stride alone are not proof of storage.
pub fn placed(at: u64, bytes: u64) {
    if !active() {
        return;
    }
    let Some(span) = Span::new(at, bytes).map(canonical)
        .filter(|s| streaming(*s)) else { return };
    let target = {
        let mut b = book_write();
        if b.find(span).is_none() && b.eligible(span)
            && let Some(candidate) = b.track(span)
        {
            // The view can precede the asset writeback. Track it here so
            // final placement can publish the bytes after CPU fix-ups.
            if b.stored.contains(candidate) {
                Some(candidate)
            } else if b.stored.contains(span) {
                Some(span)
            } else {
                None
            }
        } else {
            None
        }
    };
    let Some(target) = target else { return };
    let Some(generation) = prepare_generation(target, false) else { return };
    let mut b = book_write();
    if b.stored.contains(target) {
        commit_generation(&mut b, generation, Source::Ready);
    }
}

/// Called after a successful storage write, before its status can complete.
pub fn storage(ranges: impl IntoIterator<Item = (usize, usize)>, mapping_fixed: bool) {
    if !active() {
        return;
    }
    complete(ranges, mapping_fixed, Source::Storage);
}

/// The asset loader finishes placement and fix-ups before its writeback.
/// The byte extent can also cover metadata, so only known geometry views
/// within the streaming window are candidates for a device-local copy.
pub(crate) fn asset_published(at: usize, bytes: usize) {
    if !active() {
        return;
    }
    let Some(span) = Span::new(at as u64, bytes as u64).map(canonical).filter(|s| streaming(*s)) else { return };
    meter::add(meter::ASSET_INPUT, span.bytes());
    let _mapping = crate::watch::title_memory_reading();
    complete([(at, bytes)], true, Source::Asset);
}

fn complete(ranges: impl IntoIterator<Item = (usize, usize)>, mapping_fixed: bool, source: Source) {
    let mut spans = Coverage::default();
    for (at, bytes) in ranges {
        if let Some(span) = Span::new(at as u64, bytes as u64).map(canonical) {
            spans.add(span);
        }
    }
    let spans = spans.0.into_iter().map(|(start, end)| Span { start, end });
    let spans: Vec<_> = spans.collect();
    let ready = {
        let mut b = book_write();
        for &span in &spans {
            b.remove_current(span);
        }
        if !mapping_fixed {
            for span in spans {
                b.stored.remove(span);
            }
            return;
        }
        for &span in &spans {
            if streaming(span) {
                b.stored.add(span);
            }
        }
        let mut ready = Vec::new();
        for span in spans {
            ready.extend(Book::iter(&b.candidates, span, |&s| s)
                .filter(|&&s| (span.contains(s) || b.stored.contains(s)) && b.eligible(s))
                .copied());
        }
        ready.sort_unstable_by_key(|s| s.start);
        ready.dedup();
        ready
    };
    if ready.is_empty() {
        return;
    }
    let built: Vec<_> = ready
        .into_iter()
        .filter_map(|candidate| prepare_generation(candidate, true))
        .collect();
    if built.is_empty() {
        return;
    }
    let mut b = book_write();
    for generation in built {
        commit_generation(&mut b, generation, source);
    }
}

pub fn locked(record: u64, at: usize, bytes: usize, persistent: bool) {
    if !active() {
        return;
    }
    let Some(span) = Span::new(at as u64, bytes as u64).map(canonical) else { return };
    let mut b = book_write();
    b.remove_current(span);
    b.stored.remove(span);
    if persistent {
        b.dynamic.add(span);
    } else {
        b.insert_open(record, span);
    }
}

pub fn unlocked(record: u64) {
    if !active() {
        return;
    }
    let Some(span) = book_write().remove_open(record) else { return };
    written(span, Source::Unlock);
}

/// CPU-side upload copy in the submission's own command order.
pub(crate) fn copied(at: usize, bytes: usize) {
    if active() && let Some(span) = Span::new(at as u64, bytes as u64).map(canonical) {
        invalidate(span, false);
        written(span, Source::Copy);
    }
}

fn written(span: Span, source: Source) {
    let complete: Vec<_> = {
        let b = book();
        Book::iter(&b.candidates, span, |&s| s)
            .filter(|&&s| span.contains(s) && b.eligible(s))
            .copied()
            .collect()
    };
    if complete.is_empty() {
        return;
    }
    let built: Vec<_> = complete
        .into_iter()
        .filter_map(|candidate| prepare_generation(candidate, false))
        .collect();
    if built.is_empty() {
        return;
    }
    let mut b = book_write();
    for generation in built {
        commit_generation(&mut b, generation, source);
    }
}

/// The console command path must keep handling GPU-produced data. Revoke a
/// previous CPU publication before a list records any write to the range.
pub(crate) fn invalidate_write(at: usize, bytes: usize) {
    if active() && let Some(span) = Span::new(at as u64, bytes as u64).map(canonical) {
        invalidate(span, false);
    }
}

pub(crate) fn gpu_write(at: usize, bytes: usize) {
    if active() && let Some(span) = Span::new(at as u64, bytes as u64).map(canonical) {
        invalidate(span, true);
    }
}

fn invalidate(span: Span, dynamic: bool) {
    let mut b = book_write();
    #[cfg(feature = "diagnostics")]
    if dynamic && crate::pandora_texaudit::active() {
        for generation in Book::iter(&b.current, span, |g| g.span) {
            generation.gpu_write_declared.store(crate::frame::current().saturating_add(1), Ordering::Release);
            crate::pandora_texaudit::geometry_write_declared();
        }
    }
    b.remove_current(span);
    b.stored.remove(span);
    if dynamic && Book::iter(&b.candidates, span, |&s| s).next().is_some() {
        b.dynamic.add(span);
    }
}

pub(crate) fn unmapping(at: usize, bytes: usize) {
    if active() && let Some(span) = Span::new(at as u64, bytes as u64) {
        let mut b = book_write();
        #[cfg(feature = "diagnostics")]
        let census = {
            let count = |coverage: &Coverage| {
                usize::from(coverage.0.range(..span.start).next_back().is_some_and(|(_, &end)| span.start < end))
                    + coverage.0.range(span.start..span.end).count()
            };
            ([b.objects.len(), b.candidates.len(), b.current.len(), b.open.len(), b.stored.0.len(), b.dynamic.0.len()],
                Book::iter(&b.current, span, |g| g.span).count(), count(&b.stored), count(&b.dynamic))
        };
        b.unmap(span);
        #[cfg(feature = "diagnostics")]
        {
            let (sizes, current, stored, dynamic) = census;
            remap_meter::book(sizes, [sizes[0] - b.objects.len(), sizes[1] - b.candidates.len(),
                current, sizes[3] - b.open.len(), stored, dynamic]);
        }
    }
}

#[derive(Clone, Copy)]
#[repr(usize)]
enum Source {
    Create,
    Storage,
    Unlock,
    Copy,
    Asset = meter::ASSET,
    Ready = meter::READY,
}

fn prepare_generation(span: Span, holds_mapping: bool) -> Option<Arc<Generation>> {
    if crate::pandora_unified::overlaps(span.start as usize, span.bytes() as usize)
        || crate::pandora_shared_native::contains(span.start as usize, span.bytes() as usize)
    {
        return None;
    }
    let host = crate::host::host()?;
    let mut upload = pandora_engine_alloc::Staging::new(&host.device, span.bytes(), 16).ok()?;
    let mapping = {
        let _mapping = (!holds_mapping).then(crate::watch::title_memory_reading);
        if !pandora_engine_address::mapped_pair(span.start, span.end) {
            return None;
        }
        if !crate::host::read_into(span.start as *const u8, upload.bytes_mut()) {
            meter::add(meter::UNREADABLE, 1);
            return None;
        }
        pandora_engine_address::maps().through(span.start as usize, span.end as usize)
    };
    let allocation = pandora_engine_alloc::geometry(&host.device, span.bytes()).ok()?;
    #[cfg(feature = "diagnostics")]
    if crate::asked_for!("VICTORY_PHASE1_DIGEST") {
        let digest = blake3::hash(upload.bytes_mut());
        tracing::debug!(start = span.start, end = span.end, mapping, %digest, "engine geometry upload digest");
    }
    Some(pandora_engine_upload::geometry(upload, |ticket| Arc::new(Generation {
        span, mapping, allocation, ticket, views: Mutex::new(HashMap::new()),
        #[cfg(feature = "diagnostics")]
        life: remap_meter::GenerationLife::new(span.bytes()),
        #[cfg(feature = "diagnostics")]
        gpu_write_declared: AtomicU64::new(0),
    })))
}

fn commit_generation(b: &mut Book, generation: Arc<Generation>, source: Source) {
    let span = generation.span;
    if !b.eligible(span) {
        return;
    }
    if pandora_engine_address::maps().through(span.start as usize, span.end as usize) != generation.mapping {
        return;
    }
    b.remove_current(span);
    b.insert_current(generation);
    REL_PUBLISHED[0].fetch_add(1, Ordering::Relaxed);
    REL_PUBLISHED[1].fetch_add(span.bytes(), Ordering::Relaxed);
    meter::add(source as usize, span.bytes());
}

pub(crate) struct Generation {
    span: Span,
    mapping: u64,
    allocation: pandora_engine_alloc::Geometry,
    #[cfg(feature = "diagnostics")]
    life: remap_meter::GenerationLife,
    pub(crate) ticket: u64,
    views: Mutex<HashMap<(u64, crate::descriptor::host::BufferWindow), views::Slot>>,
    #[cfg(feature = "diagnostics")]
    gpu_write_declared: AtomicU64,
}

#[cfg(feature = "diagnostics")]
impl Generation {
    pub(crate) fn audit_submission(&self, submission: u64) {
        let declared = self.gpu_write_declared.load(Ordering::Acquire);
        crate::pandora_texaudit::geometry_read(submission, self.span.start, self.span.bytes(), self.ticket, declared);
    }
}

/// Vertex and index addresses are resolved while the list is recorded.
/// The recording pins its generation through the last execution fence.
pub(crate) fn vertex_or_index(list: &crate::host::HostList, at: u64, bytes: u64) -> Option<u64> {
    let (generation, _span, offset) = range(at, bytes)?;
    let gpu = generation.allocation.block.value.gpu + offset;
    #[cfg(feature = "diagnostics")]
    meter::compare(list, &generation, _span, at);
    list.keep_geometry(generation);
    Some(gpu)
}

fn range(at: u64, bytes: u64) -> Option<(Arc<Generation>, Span, u64)> {
    if !active() {
        return None;
    }
    let span = Span::new(at, bytes).map(canonical)?;
    let generation = {
        let b = book();
        #[cfg(feature = "diagnostics")]
        remap_meter::resolve(2);
        let generation = b.find(span).cloned();
        #[cfg(feature = "diagnostics")]
        if generation.is_none() && meter::checking() {
            meter::miss(bytes, streaming(span), b.stored.contains(span), b.eligible(span));
        }
        generation
    }?;
    let offset = generation.allocation.offset + span.start - generation.span.start;
    Some((generation, span, offset))
}

pub(crate) fn rt_range(list: &crate::host::HostList, at: u64, bytes: u64) -> Option<(ID3D12Resource, u64, u64)> {
    let (generation, span, offset) = range(at, bytes)?;
    let buffer = generation.buffer().clone();
    let available = generation.span.end - span.start;
    list.keep_geometry(generation);
    Some((buffer, offset, available))
}

pub(crate) fn rt_published(at: u64, bytes: u64) -> bool {
    range(at, bytes).is_some()
}

#[cfg(feature = "diagnostics")]
pub(crate) fn recorded_view(bytes: u64) {
    meter::recorded_view(bytes);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn legacy_record(at: u64, bytes: u64) {
    let Some(span) = Span::new(at, bytes).map(canonical).filter(|s| streaming(*s)) else { return };
    let book = book();
    let cohort = if book.find(span).is_some() {
        meter::Legacy::ViewShapeOrSlot
    } else if !book.eligible(span) {
        meter::Legacy::Dynamic
    } else if Book::iter(&book.candidates, span, |&candidate| candidate).next().is_some() {
        meter::Legacy::PublicationOrRange
    } else {
        meter::Legacy::Untyped
    };
    meter::legacy(cohort, bytes);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn legacy_window(at: u64, end: u64, root: bool) {
    if !active() {
        return;
    }
    let Some(span) = Span::new(at, end.saturating_sub(at)).map(canonical).filter(|s| streaming(*s)) else { return };
    meter::window(span.bytes(), root, book().find(span).is_some());
}

impl Generation {
    pub(crate) fn buffer(&self) -> &ID3D12Resource {
        &self.allocation.block.value.resource
    }

    pub(crate) fn record_upload(&self, list: &ID3D12GraphicsCommandList, upload: &pandora_engine_alloc::Staging) {
        let allocation = &self.allocation;
        // SAFETY: the upload and destination stay live through the copy fence.
        // The allocator gives every live generation a disjoint buffer slice.
        unsafe {
            gpu_command!(list, Copy, CopyBufferRegion(&allocation.block.value.resource, allocation.offset, upload.resource(), upload.offset(), self.span.bytes()));
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn waited() {
    meter::add(meter::WAITS, 1);
}

#[cfg(feature = "diagnostics")]
pub(crate) use meter::{Comparison, finish_draw, frame};

mod intervals;
mod meter;
#[cfg(feature = "diagnostics")]
pub(crate) mod remap_meter;
pub(crate) mod views;
#[cfg(test)]
mod tests;
