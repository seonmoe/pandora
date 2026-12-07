//! Descriptor publication (console build 1.0.2.1). The view heap's 38 MiB
//! guest aperture has a 10 MiB view pool, 1 MiB persistent tables and a
//! 27 MiB ring shared with uploads. A shader-visible NVIDIA heap caps
//! at 1,000,000 descriptors, fewer than the aperture's 1,245,184 slots.
//! Tables therefore get contiguous runs in the *bound* host heap, with
//! the same relative slot offsets. A rewrite gets another run; recorded
//! host lists keep the version they named through their fence.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::*};
use std::sync::{Arc, Mutex};

use crate::descriptor::{self, View, host::HostHeap};
use crate::host::{HostList, PublishedUpload};

const STRIDE: u64 = 32;
const POOL: u64 = 10 << 20;
const RING: u64 = 11 << 20;
const END: u64 = 38 << 20;
const MAX_TABLE: usize = 1024;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static BACKING: AtomicU64 = AtomicU64::new(0);
const RAW_BLOCK: u64 = 64 << 10;
static RAW_WRITE: AtomicU64 = AtomicU64::new(0);
type BlockRevisions = [AtomicU64; (END / RAW_BLOCK) as usize];
static RAW_BLOCKS: BlockRevisions = [const { AtomicU64::new(0) }; (END / RAW_BLOCK) as usize];
static REMAP_BLOCKS: BlockRevisions = [const { AtomicU64::new(0) }; (END / RAW_BLOCK) as usize];
static APERTURE: AtomicU64 = AtomicU64::new(0);
static WRITE_ID: AtomicU64 = AtomicU64::new(0);
// Graphics slots, compute slots, persistent slots, persistent patch slots,
// view flushes, sampler writes, handle binds, legacy binds.
static COUNTS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

/// One outcome for each attempted table bind. The writer-side events below
/// also count failures for publications that never reach a bind.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Miss {
    Unbound,
    OtherHeap,
    ViewPool,
    Persistent,
    Ring,
    Sampler,
    Coverage,
    Indexed,
    Stale,
    Backing,
    GpuWrite,
    ConstantOrder,
    ListCapacity,
    HostHeap,
    Allocation,
    Conversion,
    Overlap,
    Building,
    CheckedOut,
    Remapped,
}

#[cfg(feature = "diagnostics")]
const REASONS: [&str; 20] = [
    "unbound", "other_heap", "view_pool", "persistent_unseen", "ring_unseen",
    "sampler", "coverage", "indexed_outside", "record_version", "backing_version",
    "gpu_write", "constant_order", "list_capacity", "host_heap", "allocation",
    "conversion", "overlap", "before_builder_return", "ring_checkout", "remapped",
];

#[cfg(feature = "diagnostics")]
struct Outcomes {
    binds: [u64; REASONS.len()],
    writes: [u64; REASONS.len()],
    later: u64,
}

#[cfg(feature = "diagnostics")]
impl Outcomes {
    const fn new() -> Self {
        Self { binds: [0; REASONS.len()], writes: [0; REASONS.len()], later: 0 }
    }

    fn line(&mut self, frames: f64) {
        let format = |counts: &[u64; REASONS.len()]| {
            REASONS.iter().zip(counts)
                .map(|(name, &count)| format!("{name}={:.1}", count as f64 / frames))
                .collect::<Vec<_>>().join(", ")
        };
        tracing::info!(
            "descriptor publication outcomes per frame: legacy [{}]; writer events [{}]; earlier misses published later {:.1}",
            format(&self.binds), format(&self.writes), self.later as f64 / frames,
        );
        *self = Self::new();
    }
}

#[cfg(feature = "diagnostics")]
static OUTCOMES: ([AtomicU64; REASONS.len()], [AtomicU64; REASONS.len()], AtomicU64) = (
    [const { AtomicU64::new(0) }; REASONS.len()],
    [const { AtomicU64::new(0) }; REASONS.len()],
    AtomicU64::new(0),
);

fn writer_event(_reason: Miss) {
    #[cfg(feature = "diagnostics")]
    OUTCOMES.1[_reason as usize].fetch_add(1, Relaxed);
}

pub fn asked() -> bool {
    crate::asked_for!("VICTORY_DESC_PUBLISH", crate::asked_for!("VICTORY_NATIVE"))
}

pub fn enable() {
    ACTIVE.store(true, Release);
}

pub fn active() -> bool {
    ACTIVE.load(Acquire)
}

pub fn native_heap_asked() -> bool {
    crate::pandora_native_heap::publication::live()
}

pub fn engine_bindings_asked() -> bool {
    crate::pandora_native_heap::engine::asked()
}

#[inline]
pub fn engine_bindings_audit() -> bool {
    #[cfg(feature = "diagnostics")]
    { crate::asked_for!("VICTORY_ENGINE_BINDINGS_AUDIT") }
    #[cfg(not(feature = "diagnostics"))]
    { false }
}

pub fn free_view(address: u64) {
    crate::pandora_native_heap::publication::free_view(address);
}

thread_local! {
    static LIVE_BUILD: std::cell::RefCell<Vec<std::ops::Range<u64>>> = const { std::cell::RefCell::new(Vec::new()) };
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Graphics,
    Compute,
    Persistent,
}

pub(crate) struct Heap {
    start: u64,
    // Published runs keep the guest allocation extent, including holes.
    tables: Mutex<BTreeMap<u64, Entry>>,
    #[cfg(feature = "diagnostics")]
    missed: Mutex<std::collections::BTreeSet<u64>>,
}

pub(crate) struct Target {
    pub(crate) heap: Arc<Heap>,
    pub(crate) host: Arc<HostHeap>,
    pub(crate) title_heap: usize,
}

struct Entry {
    end: u64,
    stamp: u64,
    table: Result<Arc<Table>, Miss>,
}

#[derive(Clone)]
struct Slot {
    record: Option<[u32; 3]>,
    view: Option<View>,
    placed: Option<View>,
    // Hold the texture's host copy (as a list does), and detect a mip
    // growth that replaced it between publication and recording.
    texture: Option<(usize, Arc<crate::resource::HostTexture>)>,
    buffer: Option<(Arc<crate::shadow::Shadow>, u64, u64)>,
    mirror: bool,
    tr_buffer: Option<Arc<crate::resource::HostTexture>>,
    tr_placed: bool,
}

pub(crate) struct Read<'a> {
    pub(crate) view: &'a View,
    pub(crate) placed: Option<&'a View>,
    pub(crate) buffer: Option<&'a (Arc<crate::shadow::Shadow>, u64, u64)>,
    pub(crate) texture: Option<&'a Arc<crate::resource::HostTexture>>,
    pub(crate) tr_buffer: Option<&'a Arc<crate::resource::HostTexture>>,
    pub(crate) mirror: bool,
}

pub(crate) struct Table {
    address: u64,
    first: u32,
    target_heap: usize,
    guest_first: u64,
    host: Arc<HostHeap>,
    slots: Vec<Slot>,
    backing: AtomicU64,
    raw: AtomicU64,
    remap: u64,
    current: AtomicBool,
    backing_stale: AtomicBool,
    reads: bool,
    native_read_slots: u32,
    upload: Option<Arc<PublishedUpload>>,
    fills: Vec<Fill>,
    claimed: AtomicBool,
}

pub(crate) struct Fill {
    pub(crate) index: u32,
    pub(crate) dst: usize,
    pub(crate) src: u64,
    pub(crate) size: u32,
}

#[cfg(feature = "diagnostics")]
pub(crate) static CPU_TABLE_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
static RECLAIMED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
impl Table {
    fn cpu_bytes(&self) -> u64 {
        (size_of::<Self>() + self.slots.capacity() * size_of::<Slot>() + self.fills.capacity() * size_of::<Fill>()) as u64
    }
}

impl Drop for Table {
    fn drop(&mut self) {
        // Recordings hold their own Arc until their last GPU submission
        // has completed. Allocation pressure never evicts a published run.
        self.host.release(self.host.id(), self.first, self.slots.len() as u32, true);
        #[cfg(feature = "diagnostics")]
        {
            CPU_TABLE_BYTES.fetch_sub(self.cpu_bytes(), Relaxed);
            RECLAIMED[0].fetch_add(1, Relaxed);
            RECLAIMED[1].fetch_add(self.slots.len() as u64, Relaxed);
        }
    }
}

impl Heap {
    pub(crate) fn new(start: u64, count: u32) -> Option<Arc<Self>> {
        (active() && u64::from(count) * STRIDE == END).then(|| {
            APERTURE.store(start, Release);
            Arc::new(Self {
                start,
                tables: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                missed: Mutex::default(),
            })
        })
    }

    fn range(&self, source: Source) -> std::ops::Range<u64> {
        source_range(self.start, source)
    }

    pub(crate) fn invalidate(&self, start: u64, end: u64, reason: Miss) -> u64 {
        if start >= end {
            return 0;
        }
        let mut tables = self.tables.lock().unwrap_or_else(|e| e.into_inner());
        let first = tables.range(..start).next_back().filter(|(_, entry)| entry.end > start)
            .map_or(start, |(&address, _)| address);
        let mut tail = end;
        let keys: Vec<_> = tables.range(first..end).map(|(&address, _)| address).collect();
        let mut removed = Vec::new();
        for address in keys {
            if let Some(entry) = tables.remove(&address) {
                tail = tail.max(entry.end);
                if let Ok(table) = entry.table {
                    table.current.store(false, Release);
                    removed.push(table);
                }
            }
        }
        let stamp = WRITE_ID.fetch_add(1, Relaxed) + 1;
        // Keep provenance for the unwritten pieces of a checkout or patch.
        if first < start {
            tables.insert(first, Entry { end: start, stamp, table: Err(reason) });
        }
        tables.insert(start, Entry { end, stamp, table: Err(reason) });
        if tail > end {
            tables.insert(end, Entry { end: tail, stamp, table: Err(reason) });
        }
        drop(tables);
        drop(removed);
        stamp
    }

    fn find(&self, address: u64) -> Result<Arc<Table>, Miss> {
        let tables = self.tables.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((_, entry)) = tables.range(..=address).next_back()
            && address < entry.end
        {
            return entry.table.clone();
        }
        Err(if address < self.start + POOL {
            Miss::ViewPool
        } else if address < self.start + RING {
            Miss::Persistent
        } else {
            Miss::Ring
        })
    }

    fn before_write(&self, address: u64, end: u64) {
        let mut tables = self.tables.lock().unwrap_or_else(|e| e.into_inner());
        let first = tables.range(..address).next_back().filter(|(_, entry)| entry.end > address)
            .map_or(address, |(&start, _)| start);
        for (_, entry) in tables.range_mut(first..end) {
            match &entry.table {
                Ok(table) => {
                    entry.stamp = WRITE_ID.fetch_add(1, Relaxed) + 1;
                    table.current.store(false, Release);
                }
                Err(Miss::Stale | Miss::Allocation | Miss::Backing) => {
                    entry.stamp = WRITE_ID.fetch_add(1, Relaxed) + 1;
                }
                _ => {}
            }
        }
    }

    fn miss(&self, address: u64) {
        #[cfg(feature = "diagnostics")]
        {
            let mut missed = self.missed.lock().unwrap_or_else(|e| e.into_inner());
            if missed.len() < 16384 {
                missed.insert(address);
            }
        }
        #[cfg(not(feature = "diagnostics"))]
        let _ = address;
    }

    fn outcome(
        &self, address: u64, end: u64, stamp: u64, table: Result<Arc<Table>, Miss>,
    ) -> Result<(), Miss> {
        let mut tables = self.tables.lock().unwrap_or_else(|e| e.into_inner());
        let entry = tables.get_mut(&address).filter(|entry| {
            entry.end == end && entry.stamp == stamp && entry.table.is_err()
        }).ok_or(Miss::Overlap)?;
        let result = table.as_ref().map(|_| ()).map_err(|&why| why);
        entry.table = table;
        #[cfg(feature = "diagnostics")]
        if result.is_ok() {
            let mut missed = self.missed.lock().unwrap_or_else(|e| e.into_inner());
            let later: Vec<_> = missed.range(address..end).copied().collect();
            OUTCOMES.2.fetch_add(later.len() as u64, Relaxed);
            for at in later {
                missed.remove(&at);
            }
        }
        result
    }
}

fn same_backing<T>(old: Option<&Arc<T>>, new: Option<&Arc<T>>) -> bool {
    match (old, new) {
        (Some(old), Some(new)) => Arc::ptr_eq(old, new),
        (None, None) => true,
        _ => false,
    }
}

impl Table {
    fn end(&self) -> u64 {
        self.address + self.slots.len() as u64 * STRIDE
    }

    pub(crate) fn byte_offset(&self, address: u64) -> u32 {
        (address - self.address) as u32
    }

    pub(crate) fn current(&self) -> bool {
        self.current.load(Acquire)
    }

    pub(crate) fn has_reads(&self) -> bool {
        self.reads
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn native_read_slots(&self) -> u32 {
        self.native_read_slots
    }

    pub(crate) fn read(&self, address: u64) -> Option<Read<'_>> {
        let slot = self.slots.get(((address - self.address) / STRIDE) as usize)?;
        Some(Read {
            view: slot.view.as_ref()?,
            placed: slot.placed.as_ref(),
            buffer: slot.buffer.as_ref(),
            texture: slot.texture.as_ref().map(|(_, texture)| texture),
            tr_buffer: slot.tr_buffer.as_ref(),
            mirror: slot.mirror,
        })
    }

    pub(crate) fn validate_span(&self, address: u64, count: u32) -> Result<(), Miss> {
        if address < self.address || !(address - self.address).is_multiple_of(STRIDE)
            || count == 0 || address.saturating_add(u64::from(count) * STRIDE) > self.end()
        {
            return Err(Miss::Coverage);
        }
        Ok(())
    }

    pub(crate) fn validate(&self, address: u64, count: u32) -> Result<(), Miss> {
        self.validate_span(address, count)?;
        if !self.current.load(Acquire) {
            return Err(Miss::Stale);
        }
        let offset = self.guest_first * STRIDE;
        let bytes = self.slots.len() as u64 * STRIDE;
        if block_revision(&REMAP_BLOCKS, offset, bytes) != self.remap {
            // A notification can precede the kernel write or removal of the
            // mapping. Keep existing recordings, but never inspect its bytes
            // to revalidate this version.
            return Err(Miss::Remapped);
        }
        if self.backing_stale.load(Acquire) {
            return Err(Miss::Backing);
        }
        let backing = BACKING.load(Acquire);
        if self.backing.load(Relaxed) != backing {
            for (i, slot) in self.slots.iter().enumerate() {
                let handle = self.address + i as u64 * STRIDE;
                if (slot.view.is_some() && descriptor::view(handle).is_none())
                    || slot.tr_placed && slot.view.as_ref().is_some_and(|view| {
                        descriptor::host::placed_texture(view).as_ref().map(|placed| &placed.view) != slot.placed.as_ref()
                    })
                    || match slot.view.as_ref() {
                        Some(view @ View::Constant(at, size)) => {
                            let tr = descriptor::host::tr_buffer_view(view);
                            let h2 = tr.is_none().then(|| crate::pandora_unified::find(*at, u64::from(*size))).flatten();
                            !same_backing(slot.tr_buffer.as_ref(), tr.as_ref())
                                || !same_backing(slot.buffer.as_ref().map(|(s, _, _)| s), h2.as_ref())
                        }
                        Some(view) if slot.tr_buffer.is_some()
                            || matches!(view, View::Placed(..)) && slot.buffer.is_some() =>
                        {
                            let current = descriptor::host::tr_buffer_view(view);
                            !same_backing(slot.tr_buffer.as_ref(), current.as_ref())
                        }
                        _ => false,
                    }
                    || slot.buffer.as_ref().is_some_and(|(shadow, at, bytes)| {
                        // The slot owns its page-pool window.
                        shadow.gpu_resident && !shadow.pool_window() && crate::pandora_unified::find(*at, *bytes)
                            .is_none_or(|current| !Arc::ptr_eq(shadow, &current))
                    })
                    || slot.texture.as_ref().is_some_and(|(resource, expected)| {
                        expected.tr.is_none() && crate::resource::made_copy(*resource as crate::object::This)
                            .is_none_or(|current| !Arc::ptr_eq(expected, &current))
                    })
                {
                    self.backing_stale.store(true, Release);
                    return Err(Miss::Backing);
                }
            }
            self.backing.store(backing, Relaxed);
        }
        let raw = block_revision(&RAW_BLOCKS, offset, bytes);
        #[cfg(feature = "diagnostics")]
        let audit = crate::asked_for!("VICTORY_DESC_PUBLISH_AUDIT");
        #[cfg(not(feature = "diagnostics"))]
        let audit = false;
        if self.raw.load(Relaxed) != raw || audit {
            if self.slots.iter().enumerate().any(|(i, slot)| {
                slot.record != descriptor::record_at(self.address + i as u64 * STRIDE)
            }) {
                self.current.store(false, Release);
                return Err(Miss::Stale);
            }
            self.raw.store(raw, Relaxed);
        }
        Ok(())
    }

    pub(crate) fn hold(self: &Arc<Self>, list: &HostList) -> Result<u32, Miss> {
        if !self.current() {
            return Err(Miss::Stale);
        }
        list.hold_published(self, &self.claimed, self.target_heap, &self.fills)
    }

    pub(crate) fn for_list(&self) -> Option<Arc<Self>> {
        let first = self.host.dynamic(self.slots.len() as u32)?;
        let mut table = Self {
            address: self.address,
            first,
            target_heap: self.target_heap,
            guest_first: self.guest_first,
            host: self.host.clone(),
            slots: self.slots.clone(),
            backing: AtomicU64::new(self.backing.load(Relaxed)),
            raw: AtomicU64::new(self.raw.load(Relaxed)),
            remap: self.remap,
            current: AtomicBool::new(true),
            backing_stale: AtomicBool::new(false),
            reads: false,
            native_read_slots: 0,
            upload: None,
            fills: Vec::new(),
            claimed: AtomicBool::new(true),
        };
        table.make().then(|| Arc::new(table))
    }

    pub(crate) fn fills(&self) -> &[Fill] {
        &self.fills
    }

    pub(crate) fn base_offset(&self) -> u32 {
        self.first * STRIDE as u32
    }
}

pub(crate) fn find(heap: &descriptor::Heap, address: u64) -> Result<Arc<Table>, Miss> {
    let published = heap.published.as_ref().ok_or(Miss::OtherHeap)?;
    let result = published.find(address);
    if result.is_err() {
        published.miss(address);
    }
    result
}

pub(crate) fn backing_changed() {
    if active() {
        BACKING.fetch_add(1, Release);
    }
}

fn overlap(address: u64, bytes: u64) -> Option<(u64, u64)> {
    let base = APERTURE.load(Relaxed);
    let from = address.max(base);
    let end = address.saturating_add(bytes).min(base + END);
    (base != 0 && from < end).then(|| (from - base, end - base))
}

fn block_revision(pages: &BlockRevisions, offset: u64, bytes: u64) -> u64 {
    if offset >= END || bytes > END - offset {
        return 0;
    }
    // At most two blocks, since a published table holds <=32 KiB.
    let first = (offset / RAW_BLOCK) as usize;
    let last = ((offset + bytes - 1) / RAW_BLOCK) as usize;
    pages[first].load(Acquire).max(pages[last].load(Acquire))
}

fn dirty(pages: &BlockRevisions, address: u64, bytes: u64) {
    if let Some((from, end)) = overlap(address, bytes) {
        let stamp = RAW_WRITE.fetch_add(1, Relaxed) + 1;
        for page in &pages[(from / RAW_BLOCK) as usize..=((end - 1) / RAW_BLOCK) as usize] {
            page.fetch_max(stamp, Release);
        }
    }
}

/// A completed raw CPU write or copy-back.
pub(crate) fn raw_write(address: u64, bytes: u64) {
    #[cfg(feature = "diagnostics")]
    crate::draw::pandora_gdprobe::record_write("raw write or copy-back", address, bytes);
    crate::pandora_engine_dynamic::invalidate_table(address, bytes);
    crate::pandora_native_heap::publication::invalidate(address, bytes);
    if overlap(address, bytes).is_some() {
        crate::pandora_native_heap::engine::clear(address, bytes);
    }
    dirty(&RAW_BLOCKS, address, bytes);
}

/// Mapping notifications can happen under mapping locks and before the
/// kernel touches those bytes. Mark the blocks without taking heap locks.
pub(crate) fn remapped(address: u64, bytes: u64) {
    dirty(&REMAP_BLOCKS, address, bytes);
}

pub(crate) fn before_write(address: u64, bytes: u64) {
    crate::pandora_engine_dynamic::invalidate_table(address, bytes);
    if overlap(address, bytes).is_some()
        && let Some(heap) = descriptor::publication_heap(address)
    {
        heap.before_write(address, address.saturating_add(bytes));
    }
}

pub(crate) fn gpu_write(address: u64, bytes: u64) {
    crate::pandora_native_heap::publication::invalidate(address, bytes);
    if overlap(address, bytes).is_some() {
        descriptor::invalidate_publication(address, bytes, Miss::GpuWrite);
        writer_event(Miss::GpuWrite);
    }
}

pub fn checkout(address: u64, bytes: u64) {
    crate::pandora_engine_dynamic::invalidate_table(address, bytes);
    crate::pandora_native_heap::publication::invalidate(address, bytes);
    crate::pandora_native_heap::engine::clear(address, bytes);
    if let Some(heap) = descriptor::publication_heap(address)
        && bytes != 0 && bytes.is_multiple_of(STRIDE)
    {
        let ring = heap.range(Source::Graphics);
        if ring.contains(&address) && address.saturating_add(bytes) <= ring.end {
            heap.invalidate(address, address + bytes, Miss::CheckedOut);
        }
    }
}

/// Opens a native table on the recording thread before the title selects
/// its views, including views that it creates while refreshing a cell.
///
/// # Safety
/// The recipe is the live input to one of the checked transient builders.
pub unsafe fn begin_engine_table(source: Source, address: u64, recipe: u64) -> bool {
    use crate::pandora_native_heap::{engine, publication};
    if !engine::asked() || !publication::title_live() {
        return false;
    }
    let Some(base) = publication::view_base() else { return false };
    // SAFETY: the caller supplies the live recipe.
    let Some((_, end)) = (unsafe { extent(source_range(base, source), address, recipe) }) else { return false };
    if source == Source::Persistent || !publication::begin_engine_table(address, end) {
        return false;
    }
    crate::pandora_engine_dynamic::invalidate_table(address, end - address);
    LIVE_BUILD.with_borrow_mut(|stack| stack.push(address..end));
    true
}

/// Supplies the selected object's handle (or the selected null template)
/// and the table slot before any console descriptor bytes are loaded.
pub fn select_engine_view(object: Option<u64>, handle: u64, slot: usize) {
    #[cfg(feature = "diagnostics")]
    let _trace = crate::cpu_frame::span(crate::cpu_frame::Event::Descriptor, 0, 0);
    crate::pandora_native_heap::engine::select(slot, object, handle);
}

pub fn end_engine_table(address: u64) {
    if let Some(selection) = crate::pandora_native_heap::engine::finish(address) {
        LIVE_BUILD.with_borrow_mut(|stack| {
            stack.pop();
        });
        crate::pandora_native_heap::publication::publish_engine_table(selection);
    }
}

/// Invalidates an older allocation before any verified builder stores to it.
///
/// # Safety
/// The recipe is the verified builder's live input.
pub unsafe fn begin_table(source: Source, address: u64, recipe: u64) -> Option<u64> {
    if crate::pandora_gpu_desc::active() {
        let base = raw_base(source)?;
        // SAFETY: the caller supplies the live recipe.
        let (_, end) = unsafe { extent(source_range(base, source), address, recipe) }?;
        crate::pandora_engine_dynamic::invalidate_table(address, end - address);
        if crate::pandora_native_heap::publication::title_live() {
            crate::pandora_native_heap::publication::invalidate(address, end - address);
            LIVE_BUILD.with_borrow_mut(|stack| stack.push(address..end));
        }
        return Some(0);
    }
    let heap = descriptor::publication_heap(address)?;
    // SAFETY: the caller supplies the builder's live recipe.
    let (_, end) = unsafe { extent(heap.range(source), address, recipe) }?;
    Some(heap.invalidate(address, end, Miss::Building))
}

pub fn flush_view(address: u64) {
    crate::pandora_native_heap::publication::views_written(address, STRIDE);
    #[cfg(feature = "diagnostics")]
    crate::draw::pandora_gdprobe::record_write("view flush", address, STRIDE);
    if let Some(target) = descriptor::publication_at(address, false)
        && let Some(delta) = address.checked_sub(target.heap.start).filter(|n| *n < POOL && n.is_multiple_of(STRIDE))
    {
        target.host.mirror((delta / STRIDE) as u32, address, false);
        COUNTS[4].fetch_add(1, Relaxed);
    }
}

/// Raw API writes invalidate cached table recipes for the dynamic route.
pub(crate) fn raw_api_piece(dst: u64, bytes: u64) {
    let building = crate::pandora_native_heap::publication::title_live()
        && LIVE_BUILD.with_borrow(|stack| stack.iter().any(|r| r.start <= dst && dst.saturating_add(bytes) <= r.end));
    if !building {
        crate::pandora_native_heap::publication::views_written(dst, bytes);
        crate::pandora_native_heap::publication::publish_api_write(dst, bytes);
    }
    #[cfg(feature = "diagnostics")]
    crate::draw::pandora_gdprobe::record_write("device descriptor writer", dst, bytes);
    crate::pandora_engine_dynamic::invalidate_table(dst, bytes);
}

/// API writes use the same guest memory as the verified builders. Persistent
/// patchers preserve the old extent and publish another immutable run.
pub(crate) fn written(dst: u64, count: u32, step: u64) {
    if step == 16 {
        crate::pandora_native_heap::publication::samplers_written(dst, count);
    }
    if !active() || count == 0 {
        return;
    }
    if step == 16 {
        COUNTS[5].fetch_add(u64::from(descriptor::mirrored_samplers(dst, count)), Relaxed);
        return;
    }
    if step != STRIDE {
        return;
    }
    if overlap(dst, u64::from(count) * STRIDE).is_none() {
        return;
    }
    let Some(heap) = descriptor::publication_heap(dst) else { return };
    if !(dst - heap.start).is_multiple_of(STRIDE) {
        descriptor::invalidate_publication(dst, u64::from(count) * STRIDE, Miss::Coverage);
        return;
    }
    raw_api_piece(dst, u64::from(count) * STRIDE);
    if heap.range(Source::Persistent).contains(&dst)
        && let Ok(old) = heap.find(dst)
        && let Some(target) = descriptor::publication_at(dst, false)
    {
        let end = dst.saturating_add(u64::from(count) * STRIDE);
        let stamp = heap.invalidate(old.address, old.end(), Miss::Stale);
        if end > old.end() {
            heap.invalidate(old.end(), end.min(heap.start + END), Miss::Stale);
        }
        if target.publish(old.address, old.end(), stamp).is_ok() {
            COUNTS[3].fetch_add(u64::from(count).min((old.end() - dst) / STRIDE), Relaxed);
        }
    } else if heap.range(Source::Graphics).contains(&dst) || heap.range(Source::Persistent).contains(&dst) {
        // The API can populate a table on its own. Within a builder the
        // return hook publishes the whole extent after these individual writes.
        let end = dst.saturating_add(u64::from(count) * STRIDE);
        let building = heap.find(dst).err() == Some(Miss::Building);
        if !building {
            let stamp = heap.invalidate(dst, end.min(heap.start + END), Miss::Stale);
            if count as usize <= MAX_TABLE && end <= heap.start + END
                && let Some(target) = descriptor::publication_at(dst, false)
            {
                let _ = target.publish(dst, end, stamp);
            }
        }
    }
}

fn source_range(base: u64, source: Source) -> std::ops::Range<u64> {
    match source {
        Source::Persistent => base + POOL..base + RING,
        Source::Graphics | Source::Compute => base + RING..base + END,
    }
}

fn raw_base(source: Source) -> Option<u64> {
    let base = crate::pandora_engine_dynamic::descriptor_base().or_else(|| {
        (crate::pandora_native_heap::publication::live() || source == Source::Persistent)
            .then(crate::pandora_native_heap::publication::view_base).flatten()
    });
    #[cfg(feature = "diagnostics")]
    let base = base.or_else(|| {
        crate::draw::pandora_gdprobe::watched_record()?;
        crate::pandora_shared_native::span().map(|(start, _)| start as u64)
    });
    base
}

unsafe fn extent(range: std::ops::Range<u64>, address: u64, recipe: u64) -> Option<([u8; 8], u64)> {
    if !range.contains(&address) || !(address - range.start).is_multiple_of(STRIDE) {
        return None;
    }
    // SAFETY: the caller supplies the live recipe the builder consumes.
    let header = unsafe { ((recipe + 8) as *const [u8; 8]).read_unaligned() };
    let n = usize::from(u16::from_le_bytes([header[0], header[1]]));
    let end = address + n as u64 * STRIDE;
    (n != 0 && n <= MAX_TABLE && end <= range.end).then_some((header, end))
}

/// Publishes the builder's completed allocation, including recipe holes.
/// Readable records in holes are translated just as in a legacy snapshot,
/// and untagged slots become null.
///
/// # Safety
/// The recipe and its destination must still belong to the verified builder.
pub unsafe fn table(source: Source, address: u64, recipe: u64, stamp: Option<u64>) {
    #[cfg(feature = "diagnostics")]
    let _profile = (source == Source::Persistent).then(|| {
        crate::pandora_native_heap::profile::Stage::PersistentCapture.sample()
    }).flatten();
    if stamp == Some(0) && crate::pandora_native_heap::publication::title_live() {
        LIVE_BUILD.with_borrow_mut(|stack| {
            if stack.last().is_some_and(|r| r.start == address) {
                stack.pop();
            }
        });
        if source == Source::Persistent
            && let Some(base) = raw_base(source)
            // SAFETY: this is the same owner recipe used to begin the fill.
            && let Some((header, end)) = unsafe { extent(source_range(base, source), address, recipe) }
        {
            // The engine's device copies have already installed each typed
            // input in the owner's CPU cells. Commit the directory once.
            crate::pandora_native_heap::publication::views_written(address, end - address);
            COUNTS[source as usize].fetch_add(
                [2, 3, 4, 5, 7].into_iter().map(|index| u64::from(header[index])).sum(),
                Relaxed,
            );
            #[cfg(feature = "diagnostics")]
            if let Some(record) = crate::draw::pandora_gdprobe::watched_record().filter(|&record| address <= record && record < end) {
                crate::draw::pandora_gdprobe::record_write("persistent table builder", record, STRIDE);
            }
            return;
        }
    }
    let heap = descriptor::publication_heap(address);
    let range = if stamp == Some(0) {
        raw_base(source).map(|base| source_range(base, source))
    } else {
        heap.as_ref().map(|heap| heap.range(source))
    };
    let Some(range) = range else { return writer_event(Miss::OtherHeap) };
    // SAFETY: the caller supplies the same live recipe as at entry.
    let Some((header, end)) = (unsafe { extent(range, address, recipe) }) else {
        writer_event(Miss::Coverage);
        return;
    };
    if stamp == Some(0) && source == Source::Persistent {
        crate::pandora_native_heap::publication::views_written(address, end - address);
    }
    let words = [3, 5, 7].into_iter().map(|i| usize::from(header[i])).sum::<usize>()
        + if source == Source::Persistent { usize::from(header[2]) + usize::from(header[4]) } else { 0 };
    let mut destinations = crate::pandora_engine_dynamic::TableSlots::default();
    let len = ((end - address) / STRIDE) as usize;
    for i in 0..words {
        // SAFETY: these are the words the verified builder consumed.
        let word = unsafe { ((recipe + 0x18) as *const u32).add(i).read_unaligned() };
        let slot = ((word >> 16) & 0x3ff) as usize;
        if slot < len {
            destinations[slot / 64] |= 1 << (slot % 64);
        }
    }
    #[cfg(feature = "diagnostics")]
    if source == Source::Persistent
        && let Some(record) = crate::draw::pandora_gdprobe::watched_record().filter(|&record| address <= record && record < end)
    {
        let slot = ((record - address) / STRIDE) as usize;
        if destinations[slot / 64] & (1 << (slot % 64)) != 0 {
            crate::draw::pandora_gdprobe::record_write("persistent table builder", record, STRIDE);
        }
    }
    if crate::pandora_engine_dynamic::enabled() && stamp == Some(0) && source != Source::Persistent
        && destinations.iter().any(|&mask| mask != 0)
    {
        crate::pandora_engine_dynamic::publish_table(address, end - address, recipe, destinations);
    }
    let Some(heap) = heap else {
        let written = destinations.iter().map(|mask| u64::from(mask.count_ones())).sum::<u64>();
        COUNTS[source as usize].fetch_add(written, Relaxed);
        return;
    };
    let Some(stamp) = stamp else {
        writer_event(Miss::Overlap);
        return;
    };
    let Some(target) = descriptor::publication_at(address, true) else {
        let _ = heap.outcome(address, end, stamp, Err(Miss::HostHeap));
        writer_event(Miss::HostHeap);
        return;
    };
    match target.publish(address, end, stamp) {
        Ok(()) => {
            let written = destinations.iter().map(|mask| u64::from(mask.count_ones())).sum::<u64>();
            COUNTS[source as usize].fetch_add(written, Relaxed);
        }
        Err(_reason) => {
            #[cfg(feature = "diagnostics")]
            {
                static FIRST: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
                let seen = &FIRST[source as usize];
                let bit = 1 << _reason as usize;
                if seen.load(Relaxed) & bit == 0 && seen.fetch_or(bit, Relaxed) & bit == 0 {
                    tracing::info!(?source, reason = REASONS[_reason as usize],
                        "descriptor publication: first builder failure for reason");
                }
            }
        }
    }
}

impl Target {
    fn publish(&self, address: u64, end: u64, stamp: u64) -> Result<(), Miss> {
        #[cfg(feature = "diagnostics")]
        let started = crate::copystat::stage_mark();
        #[cfg(feature = "diagnostics")]
        let submitting = crate::copystat::submission_work_start();
        let table = self.make_run(address, end);
        let result = self.heap.outcome(address, end, stamp, table);
        if let Err(reason) = result {
            writer_event(reason);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(started) = started {
            crate::copystat::by_method("tables.publish", started);
        }
        #[cfg(feature = "diagnostics")]
        if let Some(started) = submitting {
            crate::copystat::submission_work(crate::copystat::SubmissionWork::DescriptorPublication, started.elapsed());
        }
        result
    }

    fn make_run(&self, address: u64, end: u64) -> Result<Arc<Table>, Miss> {
        let len = ((end - address) / STRIDE) as usize;
        let backing = BACKING.load(Acquire);
        let guest_first = (address - self.heap.start) / STRIDE;
        let raw = block_revision(&RAW_BLOCKS, guest_first * STRIDE, end - address);
        let remap = block_revision(&REMAP_BLOCKS, guest_first * STRIDE, end - address);
        let first = self.host.dynamic_for_publish(len as u32).ok_or(Miss::Allocation)?;
        let slots = (0..len).map(|i| {
            let handle = address + i as u64 * STRIDE;
            let record = descriptor::record_at(handle);
            let view = record.and_then(descriptor::published_view);
            Slot {
                record,
                view,
                placed: None,
                texture: None,
                buffer: None,
                mirror: false,
                tr_buffer: None,
                tr_placed: false,
            }
        }).collect();
        let mut table = Table {
            address,
            first,
            target_heap: self.title_heap,
            guest_first,
            host: self.host.clone(),
            slots,
            backing: AtomicU64::new(backing),
            raw: AtomicU64::new(raw),
            remap,
            current: AtomicBool::new(true),
            backing_stale: AtomicBool::new(false),
            reads: false,
            native_read_slots: 0,
            upload: None,
            fills: Vec::new(),
            claimed: AtomicBool::new(false),
        };
        let made = table.make();
        #[cfg(feature = "diagnostics")]
        CPU_TABLE_BYTES.fetch_add(table.cpu_bytes(), Relaxed);
        if made {
            Ok(Arc::new(table))
        } else {
            Err(Miss::Conversion)
        }
    }
}

impl Table {
    fn make(&mut self) -> bool {
        let mut constant_bytes = 0u64;
        for slot in &mut self.slots {
            if let Some(view @ View::Constant(src, size)) = slot.view.as_ref() {
                let (src, size) = (*src, *size);
                if size == 0 || size > 64 << 10 {
                    return false;
                }
                slot.tr_buffer = descriptor::host::tr_buffer_view(view);
                if slot.tr_buffer.is_none() {
                    slot.buffer = crate::pandora_unified::find(src, u64::from(size)).map(|shadow| (shadow, src, u64::from(size)));
                }
                if slot.tr_buffer.is_some() || slot.buffer.is_some() {
                    continue;
                }
                if crate::pandora_unified::overlaps(src as usize, size as usize) {
                    return false;
                }
                constant_bytes += u64::from(size).next_multiple_of(256);
            }
        }
        let mut scratch = 0;
        if constant_bytes != 0 {
            let Some((upload, offset)) = PublishedUpload::allocate(constant_bytes) else { return false };
            self.upload = Some(upload);
            scratch = offset;
        }
        let offset_end = scratch + constant_bytes;
        for (i, slot) in self.slots.iter_mut().enumerate() {
            let index = self.first + i as u32;
            match &slot.view {
                Some(View::Constant(src, size)) => {
                    let Some(view) = &slot.view else { return false };
                    if slot.tr_buffer.is_some() || slot.buffer.is_some() {
                        if !self.host.make_at(index, view) {
                            return false;
                        }
                        let owner = self.host.buffer_owner(index);
                        slot.tr_buffer = match &owner {
                            Some(descriptor::host::BufferOwner::Placed(copy)) => Some(copy.clone()),
                            _ => None,
                        };
                        slot.buffer = owner.and_then(|owner| owner.shadow_range(view));
                        self.reads |= slot.tr_buffer.is_some();
                        if slot.buffer.is_some() {
                            self.native_read_slots += 1;
                        }
                        continue;
                    }
                    let Some(upload) = &self.upload else { return false };
                    let bytes = u64::from(*size).next_multiple_of(256);
                    if scratch + bytes > offset_end {
                        return false;
                    }
                    self.host.constant_at(index, upload.buffer(), upload.gpu(scratch), *size);
                    self.fills.push(Fill { index, dst: upload.cpu(scratch), src: *src, size: *size });
                    scratch += bytes;
                }
                Some(view) => {
                    // Dynamic slots use the same conversion as the old
                    // snapshot, including stride metadata and raw twins.
                    let placed = descriptor::host::placed_texture(view);
                    slot.texture = None;
                    slot.tr_placed = placed.as_ref().is_some_and(|placed| placed.holds_title());
                    slot.placed = placed.as_ref().map(|placed| placed.view.clone());
                    let resolved = slot.placed.as_ref().unwrap_or(view);
                    if matches!(resolved, View::Sampler(_) | View::ConsoleSampler(_)) {
                        return false;
                    }
                    let null = matches!(resolved, View::Shader(0, _) | View::Unordered(0, _, _));
                    if !self.host.make_at(index, resolved) && !null {
                        // A neutral descriptor for a missing backing can
                        // become a real view before draw time.
                        return false;
                    }
                    let owner = self.host.buffer_owner(index);
                    slot.tr_buffer = match &owner {
                        Some(descriptor::host::BufferOwner::Placed(copy)) => Some(copy.clone()),
                        _ => None,
                    };
                    slot.buffer = owner.and_then(|owner| owner.shadow_range(resolved));
                    slot.mirror = (self.guest_first + i as u64)
                        < u64::from(self.host.count()) && descriptor::host::is_texture_view(view);
                    let native_read = slot.buffer.as_ref().is_some_and(|(shadow, _, _)| shadow.gpu_resident)
                        && matches!(resolved, View::Shader(..) | View::Placed(false, ..));
                    self.native_read_slots += u32::from(native_read);
                    self.reads |= !null && (slot.mirror || !native_read);
                    if let View::Shader(resource, _) | View::Unordered(resource, _, _) = *resolved {
                        slot.texture = crate::resource::made_copy(resource as crate::object::This)
                            .map(|copy| (resource, copy));
                    }
                    // The HDR reinterpretation fallback needs a live source
                    // lookup at each use; keep it on its GPU alias-copy path.
                    if slot.tr_placed && slot.texture.as_ref().is_none_or(|(_, copy)| !copy.gpu_resident)
                        || slot.texture.as_ref().is_some_and(|(_, copy)| copy.tiled.is_some() && !copy.gpu_resident)
                    {
                        return false;
                    }
                }
                None => self.host.make_null(index),
            }
        }
        true
    }
}

#[track_caller]
pub(crate) fn bound(outcome: Result<(), Miss>, _address: u64, _slot: u8, _compute: bool) {
    COUNTS[if outcome.is_ok() { 6 } else { 7 }].fetch_add(1, Relaxed);
    #[cfg(feature = "diagnostics")]
    if let Err(reason) = outcome {
        OUTCOMES.0[reason as usize].fetch_add(1, Relaxed);
        static FIRST: AtomicU64 = AtomicU64::new(0);
        let bit = 1 << reason as usize;
        if FIRST.load(Relaxed) & bit == 0 && FIRST.fetch_or(bit, Relaxed) & bit == 0 {
            let caller = std::panic::Location::caller();
            tracing::info!(
                reason = REASONS[reason as usize], slot = _slot, compute = _compute,
                heap_offset = ?overlap(_address, 1).map(|(at, _)| at),
                file = caller.file(), line = caller.line(),
                "descriptor publication: first legacy bind for reason"
            );
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn reclaim_line() {
    let [runs, slots] = RECLAIMED.each_ref().map(|total| total.swap(0, Relaxed));
    tracing::info!(runs, slots, "published descriptor slots reclaimed per 5 s");
}

pub(crate) fn line(frames: f64) {
    if active() {
        let [graphics, compute, persistent, patch, flush, sampler, handles, fallback] =
            COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
        #[cfg(feature = "diagnostics")]
        Outcomes {
            binds: OUTCOMES.0.each_ref().map(|c| c.swap(0, Relaxed)),
            writes: OUTCOMES.1.each_ref().map(|c| c.swap(0, Relaxed)),
            later: OUTCOMES.2.swap(0, Relaxed),
        }.line(frames);
        tracing::info!(
            "descriptor publication per frame: {graphics:.0} graphics, {compute:.0} compute, {persistent:.0} persistent fill, {patch:.0} persistent patch slots; {flush:.0} view flushes, {sampler:.0} sampler writes; {handles:.0} table handle binds, {fallback:.0} legacy binds"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::This;
    use windows::core::Interface;

    fn target() -> Option<Target> {
        Some(Target {
            heap: Arc::new(Heap {
                start: 0, tables: Mutex::default(),
                #[cfg(feature = "diagnostics")]
                missed: Mutex::default(),
            }),
            host: Arc::new(HostHeap::new(false, 8)?),
            title_heap: 0,
        })
    }

    fn publish(target: &Target, address: u64, end: u64) -> Result<(), Miss> {
        let stamp = target.heap.invalidate(address, end, Miss::Building);
        target.publish(address, end, stamp)
    }

    #[test]
    fn descriptor_publication_matches_the_legacy_snapshot() {
        let Some(target) = target() else { return };
        let null: This = std::ptr::null();
        let mut records = [[0u64; 4]; 4];
        let table = records.as_mut_ptr() as u64;
        let buffer = vec![0u64; 2048];
        let address = (buffer.as_ptr() as u64).next_multiple_of(4096);
        let resource = [1, 0, 0, 0, 4096, 0, 1, 0x10001, 0, 1, 0, 1, 0, 0];
        let mut srv = [42, 1, 5768, 0, 0, 0, 64, 0, 0, 0, address as u32, (address >> 32) as u32, 0, 0, 0, 0];
        descriptor::create_placed_srv(null, &resource, &srv, table);
        srv[..10].copy_from_slice(&[42, 1, 0, 0, 64, 0, 0, 0, 0, 0]);
        descriptor::create_placed_uav(null, &resource, &srv, table + 32);

        let texture = [3u32, 0, 0, 0, 16, 0, 16, 0x1_0001, 28, 1, 0, 0x105, 0, 0];
        let bytes = crate::resource::placed_bytes(&texture).expect("texture footprint");
        let memory = vec![0u64; (bytes as usize + 65536) / 8];
        let address = (memory.as_ptr() as u64).next_multiple_of(65536);
        let object = crate::resource::texture_at(address, &texture).expect("texture object");
        descriptor::create_srv(null, object, std::ptr::null(), table + 64);
        assert!(publish(&target, table, table + 128).is_ok());
        let published = target.heap.find(table).expect("published");
        assert!(published.validate(table, 4).is_ok());
        assert_eq!(published.byte_offset(table + 32), 32);

        let legacy = target.host.dynamic(4).expect("legacy slots");
        for i in 0..4 {
            if let Some(view) = descriptor::view(table + u64::from(i) * 32) {
                assert!(target.host.make_at(legacy + i, &view));
            } else {
                target.host.make_null(legacy + i);
            }
            assert_eq!(
                target.host.test_descriptor_info(published.first + i),
                target.host.test_descriptor_info(legacy + i),
            );
        }
        let list = crate::host::host().unwrap().new_list().expect("list");
        assert!(published.hold(&list).is_ok());
        assert_ne!(
            target.host.gpu_handle(published.first).ptr,
            target.host.gpu_handle(legacy).ptr,
        );
        assert_eq!(published.slots[2].texture.as_ref().unwrap().1.texture.as_raw(),
            crate::resource::made_copy(object).unwrap().texture.as_raw());
        target.host.release(target.host.id(), legacy, 4, true);
    }

    #[test]
    fn descriptor_publication_covers_holes_and_rejects_old_versions() {
        let Some(target) = target() else { return };
        let mut records = [[0u64; 4]; 3];
        let table = records.as_mut_ptr() as u64;
        assert_eq!(target.heap.find(table).err(), Some(Miss::Ring));
        assert!(publish(&target, table, table + 96).is_ok());
        let published = target.heap.find(table).unwrap();
        assert!(published.validate(table, 3).is_ok());
        assert_eq!(published.validate(table, 4), Err(Miss::Coverage));
        assert!(!published.has_reads());
        assert!(published.read(table + 32).is_none());
        target.heap.invalidate(table + 32, table + 64, Miss::Building);
        assert_eq!(published.validate(table, 1), Err(Miss::Stale));
        assert_eq!(target.heap.find(table + 32).err(), Some(Miss::Building));
    }

    #[test]
    fn descriptor_publication_rechecks_records_after_a_raw_write_event() {
        let Some(target) = target() else { return };
        let mut records = [[0u64; 4]; 2];
        let address = records.as_mut_ptr() as u64;
        assert!(publish(&target, address, address + 64).is_ok());
        let published = target.heap.find(address).unwrap();
        assert!(published.validate(address, 2).is_ok());

        descriptor::create_cbv(std::ptr::null(), &[0x10000, 0, 256, 0], address + STRIDE);
        // Model a run whose last checked write generation predates this event.
        published.raw.store(u64::MAX, Relaxed);
        assert_eq!(published.validate(address, 2), Err(Miss::Stale));
        assert!(!published.current());
    }

    #[test]
    fn descriptor_publication_rejects_a_remapped_run() {
        let Some(target) = target() else { return };
        let mut records = [[0u64; 4]; 2];
        let address = records.as_mut_ptr() as u64;
        let mut table = target.make_run(address, address + 64).unwrap();
        assert!(table.validate(address, 2).is_ok());
        // Model a table captured under an earlier mapping generation.
        Arc::get_mut(&mut table).unwrap().remap = u64::MAX;
        assert_eq!(table.validate(address, 2), Err(Miss::Remapped));
    }

    #[test]
    fn descriptor_publication_intersecting_gpu_write_keeps_other_runs() {
        let Some(target) = target() else { return };
        let mut records = [[0u64; 4]; 4];
        let address = records.as_mut_ptr() as u64;
        assert!(publish(&target, address, address + 64).is_ok());
        assert!(publish(&target, address + 64, address + 128).is_ok());
        let old = target.heap.find(address).unwrap();
        target.heap.invalidate(address + 4, address + 20, Miss::GpuWrite);
        assert_eq!(old.validate(address, 1), Err(Miss::Stale));
        assert_eq!(target.heap.find(address).err(), Some(Miss::GpuWrite));
        assert!(target.heap.find(address + 64).is_ok());
    }

    #[test]
    fn descriptor_publication_drops_a_builder_that_lost_its_reservation() {
        let Some(target) = target() else { return };
        let mut records = [[0u64; 4]; 2];
        let address = records.as_mut_ptr() as u64;
        let stamp = target.heap.invalidate(address, address + 64, Miss::Building);
        target.heap.invalidate(address, address + 64, Miss::CheckedOut);
        assert_eq!(target.publish(address, address + 64, stamp), Err(Miss::Overlap));
        assert_eq!(target.heap.find(address).err(), Some(Miss::CheckedOut));
    }

    #[test]
    fn descriptor_publication_leaves_half_the_arena_for_legacy_binds() {
        let Some(target) = target() else { return };
        let mut records = [[0u64; 4]; 4];
        let address = records.as_mut_ptr() as u64;
        let next = address + 2 * STRIDE;
        let capacity = target.host.free_dynamic();
        assert!(publish(&target, address, next).is_ok());
        let legacy = capacity - capacity / 2 - 2;
        let first = target.host.dynamic(legacy).expect("legacy slots");

        assert_eq!(publish(&target, next, next + 2 * STRIDE), Err(Miss::Allocation));
        assert_eq!(target.heap.find(next).err(), Some(Miss::Allocation));
        assert!(target.heap.find(address).unwrap().validate(address, 2).is_ok());
        assert_eq!(target.host.free_dynamic(), capacity / 2);

        target.host.release(target.host.id(), first, legacy, true);
    }

    #[test]
    fn descriptor_publication_ring_reuse_keeps_the_recorded_version() {
        let Some(target) = target() else { return };
        let mut records = [[0u64; 4]; 2];
        let table = records.as_mut_ptr() as u64;
        let original_free = target.host.free_dynamic();
        assert!(publish(&target, table, table + 64).is_ok());
        let published = target.heap.find(table).unwrap();
        let host = crate::host::host().unwrap();
        let first = host.new_list().expect("first list");
        let second = host.new_list().expect("second list");
        assert_eq!(published.hold(&first), Ok(published.base_offset()));
        assert_eq!(published.hold(&second), Ok(published.base_offset()));
        let slot = published.first;

        target.heap.invalidate(table, table + (128 << 10), Miss::CheckedOut);
        assert_eq!(published.validate(table, 2), Err(Miss::Stale));
        assert_eq!(target.heap.find(table).err(), Some(Miss::CheckedOut));
        drop(published);
        assert_eq!(target.host.free_dynamic(), original_free - 2);
        assert!(publish(&target, table, table + 64).is_ok());
        assert_ne!(target.heap.find(table).unwrap().first, slot);

        first.close();
        host.execute_sync_internal(&first);
        first.reset();
        assert_eq!(target.host.free_dynamic(), original_free - 4);
        second.close();
        host.execute_sync_internal(&second);
        second.reset();
        assert_eq!(target.host.free_dynamic(), original_free - 2);
    }

    #[test]
    fn descriptor_publication_sampler_is_already_in_its_fixed_slot() {
        let Some(heap) = HostHeap::new(true, 4) else { return };
        let mut record = [0u64; 2];
        let at = record.as_mut_ptr() as u64;
        let mut sampler = [0; 13];
        sampler[..6].copy_from_slice(&[21, 3, 3, 3, 0, 1]);
        descriptor::create_sampler(std::ptr::null(), &sampler, at);
        assert!(!heap.sampler_ready(0, at));
        assert_eq!(heap.mirror(0, at, false), Some(View::Sampler(sampler)));
        assert!(heap.sampler_ready(0, at));
        sampler[0] = 0;
        descriptor::create_sampler(std::ptr::null(), &sampler, at);
        assert!(!heap.sampler_ready(0, at));
        assert_eq!(heap.mirror(0, at, true), Some(View::Sampler(sampler)));
        assert!(heap.sampler_ready(0, at));
    }

    #[test]
    fn descriptor_publication_native_h2_cbv_keeps_its_backing_without_a_fill() {
        use crate::pandora_unified as unified;
        if !unified::enabled() || !unified::supported() {
            return;
        }
        let Some(target) = target() else { return };
        let base = unified::allocate_in(64 << 10, 1 << 32, unified::GPU_ADDRESS_MAX, 0, usize::MAX)
            .expect("test GPU_UPLOAD allocation");
        let binding = unified::find(base as u64, 1).unwrap();
        let address = binding.title_gpu_base() + 16;
        let mut record = [0u64; 4];
        let table = record.as_mut_ptr() as u64;
        descriptor::create_cbv(std::ptr::null(), &[address as u32, (address >> 32) as u32, 36, 0], table);
        assert!(publish(&target, table, table + STRIDE).is_ok());
        let published = target.heap.find(table).unwrap();
        assert!(published.fills().is_empty());
        assert!(!published.has_reads());
        assert!(Arc::ptr_eq(&binding, &published.slots[0].buffer.as_ref().unwrap().0));
        let info = target.host.test_descriptor_info(published.first);
        assert_eq!(info.0, Some(binding.buffer.as_raw() as usize));
        let host = crate::host::host().unwrap();
        let first = host.new_list().expect("list");
        let second = host.new_list().expect("other list");
        assert_eq!(published.hold(&first), published.hold(&second));
        assert!(unified::release(base));
    }

    #[test]
    fn descriptor_publication_cbvs_have_separate_list_snapshots() {
        let Some(target) = target() else { return };
        let data = [7u32; 64];
        let address = data.as_ptr() as u64;
        let mut record = [0u64; 4];
        let table = record.as_mut_ptr() as u64;
        descriptor::create_cbv(std::ptr::null(), &[address as u32, (address >> 32) as u32, 256, 0], table);
        assert!(publish(&target, table, table + 32).is_ok());
        let published = target.heap.find(table).unwrap();
        let host = crate::host::host().unwrap();
        let list = host.new_list().expect("list");
        let other = host.new_list().expect("second list");
        assert_eq!(published.fills.len(), 1);
        let first = published.hold(&list).unwrap();
        assert_eq!(published.hold(&list), Ok(first));
        let second = published.hold(&other).unwrap();
        assert_ne!(first, second);
        assert_eq!(published.hold(&other), Ok(second));
    }
}
