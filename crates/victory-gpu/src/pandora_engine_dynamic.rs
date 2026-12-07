//! ReBAR storage for bounded, CPU-published dynamic reads. The title's
//! mixed CPU/GPU aperture retains its address space and GPU writers. An
//! exact cached writeback can supply an immutable read-only version instead.
//! The 128 MiB / 256 KiB organization follows the reference backend measurements.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

const BLOCK_BYTES: usize = 256 << 10;
const BLOCKS: usize = 512;
const BYTES: usize = BLOCK_BYTES * BLOCKS;
const PAGE: usize = 4096;
const RECORD_BYTES: usize = 32;

pub(crate) type TableSlots = [u64; 16];

static HOOKED: AtomicBool = AtomicBool::new(false);
static STATE: Mutex<Option<Arena>> = Mutex::new(None);

pub fn enable() {
    HOOKED.store(true, Ordering::Release);
}

pub(crate) fn enabled() -> bool {
    HOOKED.load(Ordering::Acquire)
}

/// A block's last graphics reader is advanced as its lists are sent.
/// A recording also owns the block before it has a submission number.
pub(crate) struct Block {
    last_reader: AtomicU64,
    last_frame: AtomicU64,
    backing: Arc<Backing>,
}

struct Backing {
    buffer: ID3D12Resource,
    gpu: u64,
    slots: Mutex<HashMap<u64, Slot>>,
}

struct Slot {
    heap: Arc<crate::descriptor::host::HostHeap>,
    index: u32,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.heap.release(self.heap.id(), self.index, 1, true);
    }
}

impl Backing {
    fn slot(&self, heap: &Arc<crate::descriptor::host::HostHeap>) -> Option<u32> {
        if let Some(slot) = self.slots.lock().unwrap_or_else(|e| e.into_inner()).get(&heap.id()) {
            return Some(slot.index);
        }
        let index = heap.dynamic(1)?;
        let slot = Slot { heap: heap.clone(), index };
        if !heap.make_raw_span(index, &self.buffer, 0, BYTES as u64) {
            return None;
        }
        let mut slots = self.slots.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(existing) = slots.get(&heap.id()) {
            return Some(existing.index);
        }
        slots.insert(heap.id(), slot);
        Some(index)
    }
}

impl Block {
    pub(crate) fn submitted(&self, submission: u64, frame: u64) {
        self.last_frame.fetch_max(frame, Ordering::Release);
        self.last_reader.fetch_max(submission, Ordering::Release);
    }

    fn reusable(block: &Arc<Self>, frame: u64, finished: u64) -> bool {
        reusable(Arc::strong_count(block), block.last_frame.load(Ordering::Acquire),
            block.last_reader.load(Ordering::Acquire), frame, finished)
    }
}

fn reusable(owners: usize, last_frame: u64, last_reader: u64, frame: u64, finished: u64) -> bool {
    owners == 1 && last_frame < frame && last_reader <= finished
}

struct Part {
    end: usize,
    storage: Storage,
    table: Option<Table>,
}

enum Storage {
    Observed(u64),
    Published(Arc<Block>, usize),
}

struct Table {
    recipe: u64,
    slots: TableSlots,
}

impl Part {
    fn frame(&self) -> u64 {
        match &self.storage {
            Storage::Observed(frame) => *frame,
            Storage::Published(block, _) => block.last_frame.load(Ordering::Acquire),
        }
    }
}

fn initialized(slots: &TableSlots, offset: usize) -> bool {
    let slot = offset / RECORD_BYTES;
    offset.is_multiple_of(RECORD_BYTES)
        && slots.get(slot / 64).is_some_and(|mask| mask & (1 << (slot % 64)) != 0)
}

struct Arena {
    backing: Arc<Backing>,
    cpu: usize,
    base: usize,
    gpu_pages: Vec<bool>,
    blocks: Vec<Option<Arc<Block>>>,
    open: Option<(usize, usize, u64)>,
    published: BTreeMap<usize, Part>,
    fixed_recipes: HashSet<u64>,
}

impl Arena {
    fn new(base: usize, bytes: usize) -> Option<Self> {
        let host = crate::host::host()?;
        let preferred = host.mapped_card_buffer(BYTES as u64, false);
        let rebar = preferred.is_some();
        let (buffer, data) = preferred.or_else(|| host.upload_buffer(BYTES as u64))?;
        // SAFETY: this live buffer is retained by the arena and its views.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        crate::host::name(&buffer, || "engine-published dynamic blocks".into());
        tracing::info!(rebar, blocks = BLOCKS, block_bytes = BLOCK_BYTES, "engine dynamic publication storage");
        let backing = Arc::new(Backing { buffer, gpu, slots: Mutex::default() });
        Some(Self { backing, cpu: data as usize, base, gpu_pages: vec![false; bytes.div_ceil(PAGE)],
            blocks: vec![None; BLOCKS], open: None, published: BTreeMap::new(), fixed_recipes: HashSet::new() })
    }

    fn pages(&self, from: usize, to: usize) -> Option<std::ops::Range<usize>> {
        let start = from.checked_sub(self.base)? / PAGE;
        let end = to.checked_sub(self.base)?.div_ceil(PAGE);
        (start < end && end <= self.gpu_pages.len()).then_some(start..end)
    }

    fn forget(&mut self, from: usize, to: usize) {
        let first = self.published.range(..=from).next_back()
            .filter(|(_, part)| part.end > from).map_or(from, |(&start, _)| start);
        let old: Vec<_> = self.published.range(first..to).map(|(&start, _)| start).collect();
        for start in old {
            self.published.remove(&start);
        }
    }

    fn gpu_write(&mut self, from: usize, to: usize) {
        // The descriptor ring is CPU-owned. Broad writable views of the
        // aggregate may include it. Match the shared copyback boundary,
        // which excludes this ring and the prefix (shadow::card_merge_range).
        let from = from.max(self.base + crate::pandora_shared_native::RING_BYTES);
        let to = to.min(self.base + self.gpu_pages.len() * PAGE);
        if from >= to {
            return;
        }
        let Some(pages) = self.pages(from, to) else { return };
        if self.gpu_pages[pages.clone()].iter().all(|&written| written) {
            return;
        }
        self.gpu_pages[pages].fill(true);
        self.forget(from, to);
    }

    fn reserve(&mut self, bytes: usize, frame: u64) -> Option<(Arc<Block>, usize)> {
        let reserved = bytes.next_multiple_of(256);
        if let Some((index, next, opened)) = &mut self.open
            && *opened == frame && *next + reserved <= BLOCK_BYTES
        {
            let offset = *index * BLOCK_BYTES + *next;
            *next += reserved;
            return Some((self.blocks[*index].as_ref()?.clone(), offset));
        }
        let finished = crate::host::submissions().1;
        let index = self.blocks.iter().position(|block| {
            block.as_ref().is_none_or(|block| Block::reusable(block, frame, finished))
        })?;
        let block = Arc::new(Block { last_reader: AtomicU64::new(0), last_frame: AtomicU64::new(frame),
            backing: self.backing.clone() });
        self.blocks[index] = Some(block.clone());
        self.open = Some((index, reserved, frame));
        Some((block, index * BLOCK_BYTES))
    }

    fn locate(&self, from: usize, bytes: usize) -> Option<(&Part, usize)> {
        if bytes == 0 {
            return None;
        }
        let end = from.checked_add(bytes)?;
        if self.gpu_pages[self.pages(from, end)?].iter().any(|&written| written) {
            return None;
        }
        let (&start, part) = self.published.range(..=from).next_back()?;
        (end <= part.end).then_some((part, from - start))
    }

    fn read(&self, from: usize, bytes: usize) -> Option<(&Arc<Block>, usize)> {
        let (part, at) = self.locate(from, bytes)?;
        let Storage::Published(block, offset) = &part.storage else { return None };
        let offset = offset + at;
        (part.table.is_none() && offset.is_multiple_of(256)).then_some((block, offset))
    }
}

pub(crate) fn start(base: usize, bytes: usize) {
    if enabled() && bytes == crate::pandora_shared_native::TOTAL_BYTES {
        let prefix = crate::pandora_shared_native::PREFIX_BYTES;
        let new = Arena::new(base + prefix, bytes - prefix);
        let old = std::mem::replace(&mut *STATE.lock().unwrap_or_else(|e| e.into_inner()), new);
        drop(old);
    }
}

pub(crate) fn end(base: usize) {
    if enabled() {
        let old = {
            let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
            let prefix = crate::pandora_shared_native::PREFIX_BYTES;
            state.as_ref().is_some_and(|arena| arena.base == base + prefix).then(|| state.take()).flatten()
        };
        drop(old);
    }
}

pub(crate) fn descriptor_base() -> Option<u64> {
    if !enabled() {
        return None;
    }
    STATE.lock().unwrap_or_else(|e| e.into_inner()).as_ref()
        .map(|state| (state.base - crate::pandora_shared_native::PREFIX_BYTES) as u64)
}

/// Cached writeback is a payload boundary. Coarse prefix/typed-pool
/// writebacks are excluded since they can include GPU words and trailers.
pub fn publish(address: u64, bytes: u64) {
    publish_range(address, bytes, None);
}

/// Retain the checked builder's destination mask with the table. A draw
/// may use this version only if its shader's fixed reads hit those slots.
pub(crate) fn publish_table(address: u64, bytes: u64, recipe: u64, slots: TableSlots) {
    #[cfg(feature = "diagnostics")]
    METERS[4].fetch_add(bytes, Ordering::Relaxed);
    publish_range(address, bytes, Some(Table { recipe, slots }));
}

fn publish_range(address: u64, bytes: u64, table: Option<Table>) {
    if !enabled() || bytes == 0 {
        return;
    }
    let (from, len) = (address as usize, bytes as usize);
    let Some(to) = from.checked_add(len) else { return };
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = state.as_mut() else { return };
    let ring_end = state.base + crate::pandora_shared_native::RING_BYTES;
    if if table.is_some() { to > ring_end } else { from < ring_end } {
        return;
    }
    let Some(pages) = state.pages(from, to) else { return };
    state.forget(from, to);
    if len > BLOCK_BYTES || state.gpu_pages[pages].iter().any(|&written| written) {
        #[cfg(feature = "diagnostics")]
        if table.is_some() {
            METERS[5].fetch_add(bytes, Ordering::Relaxed);
        }
        return;
    }
    let frame = crate::frame::current();
    if let Some(table) = &table
        && !state.fixed_recipes.contains(&table.recipe)
    {
        // The builder identifies the version and its initialized records.
        // A proven fixed shader can select the recipe for future builds.
        // Until then the builder does not copy tables for unknown readers.
        state.published.insert(from, Part { end: to, storage: Storage::Observed(frame), table: Some(Table {
            recipe: table.recipe, slots: table.slots,
        }) });
        return;
    }
    let Some((block, offset)) = state.reserve(len, frame) else { return };
    // SAFETY: the allocator owns this disjoint, mapped slice. ReadProcessMemory
    // handles inaccessible title bytes without dereferencing their pointer.
    let data = unsafe { std::slice::from_raw_parts_mut((state.cpu + offset) as *mut u8, len) };
    if crate::host::read_into(from as *const u8, data) {
        crate::pandora_unified::fence_wc();
        #[cfg(feature = "diagnostics")]
        METERS[0].fetch_add(bytes, Ordering::Relaxed);
        state.published.insert(from, Part { end: to, storage: Storage::Published(block, offset), table });
    }
}

/// Checkout or a new descriptor writer invalidates the old table before
/// any of its guest bytes can be reused.
pub(crate) fn invalidate_table(address: u64, bytes: u64) {
    if !enabled() || bytes == 0 {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = state.as_mut() else { return };
    let from = (address as usize).max(state.base);
    let to = (address.saturating_add(bytes) as usize).min(state.base + crate::pandora_shared_native::RING_BYTES);
    if from < to {
        state.forget(from, to);
    }
}

/// GPU write declarations keep those pages on their in-place path.
pub(crate) fn gpu_write(address: u64, bytes: u64) {
    if !enabled() || bytes == 0 {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = state.as_mut() else { return };
    state.gpu_write(address as usize, address.saturating_add(bytes) as usize);
}

pub(crate) fn root(list: &crate::host::HostList, address: u64, bytes: u64) -> Option<u64> {
    if !enabled() {
        return None;
    }
    let (block, offset) = read(address, bytes)?;
    let gpu = block.backing.gpu + offset as u64;
    list.keep_dynamic(block);
    #[cfg(feature = "diagnostics")]
    METERS[1].fetch_add(bytes, Ordering::Relaxed);
    Some(gpu)
}

pub(crate) fn record(list: &crate::host::HostList, heap: &Arc<crate::descriptor::host::HostHeap>, address: u64, bytes: u32) -> Option<(u32, u32)> {
    if !enabled() {
        return None;
    }
    let (block, offset) = read(address, u64::from(bytes))?;
    let slot = block.backing.slot(heap)?;
    list.keep_dynamic(block);
    #[cfg(feature = "diagnostics")]
    METERS[2].fetch_add(u64::from(bytes), Ordering::Relaxed);
    Some((slot, offset as u32))
}

/// Bind the published bytes of statically bounded tables directly. Each
/// root's offset is relative to the same aligned resource address.
pub(crate) fn tables(list: &crate::host::HostList, tables: &[(u8, u64, u32)], bindings: &[(u8, u32)])
    -> Option<crate::pandora_engine_geo::views::Records>
{
    if !enabled() {
        return None;
    }
    let (gpu, blocks, mut roots) = {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let state = state.as_mut()?;
        let mut blocks = Vec::with_capacity(tables.len());
        let mut roots = Vec::with_capacity(tables.len());
        let mut observed = Vec::new();
        let mut first = usize::MAX;
        let mut end = 0;
        for &(slot, address, bytes) in tables {
            let (part, at) = state.locate(address as usize, bytes as usize)?;
            let table = part.table.as_ref()?;
            if !at.is_multiple_of(RECORD_BYTES)
                || !bindings.iter().filter(|&&(root, _)| root == slot)
                    .all(|&(_, record)| initialized(&table.slots, at + record as usize))
            {
                #[cfg(feature = "diagnostics")]
                METERS[6].fetch_add(u64::from(bytes), Ordering::Relaxed);
                return None;
            }
            let Storage::Published(block, offset) = &part.storage else {
                observed.push(table.recipe);
                continue;
            };
            let offset = offset + at;
            first = first.min(offset);
            end = end.max(offset + bytes as usize);
            roots.push((slot, offset as u32));
            blocks.push(block.clone());
        }
        if !observed.is_empty() {
            #[cfg(feature = "diagnostics")]
            let before = state.fixed_recipes.len();
            state.fixed_recipes.extend(observed);
            #[cfg(feature = "diagnostics")]
            METERS[7].fetch_add((state.fixed_recipes.len() - before) as u64, Ordering::Relaxed);
            return None;
        }
        if end.checked_sub(first)? > victory_shader::emit::DESCRIPTOR_MEMORY_BYTES as usize {
            return None;
        }
        for (_, at) in &mut roots {
            *at -= first as u32;
        }
        (state.backing.gpu + first as u64, blocks, roots)
    };
    for block in blocks {
        list.keep_dynamic(block);
    }
    roots.sort_unstable_by_key(|&(slot, _)| slot);
    #[cfg(feature = "diagnostics")]
    METERS[3].fetch_add(tables.iter().map(|&(_, _, bytes)| u64::from(bytes)).sum(), Ordering::Relaxed);
    Some(crate::pandora_engine_geo::views::Records { gpu, roots })
}

fn read(address: u64, bytes: u64) -> Option<(Arc<Block>, usize)> {
    let state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let (block, offset) = state.as_ref()?.read(address as usize, bytes as usize)?;
    Some((block.clone(), offset))
}

pub(crate) fn frame() {
    if !enabled() {
        return;
    }
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(state) = state.as_mut() else { return };
    let frame = crate::frame::current();
    state.published.retain(|_, part| part.frame() + 1 >= frame);
    #[cfg(feature = "diagnostics")]
    {
        let [published_bytes, root_bytes, record_bytes, table_bytes, table_candidate_bytes,
            table_gpu_write_conflict_bytes, table_uninitialized_bytes, table_recipes_selected] =
            METERS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
        let live_blocks = state.blocks.iter().flatten().filter(|b| Arc::strong_count(b) > 1).count();
        if published_bytes + root_bytes + record_bytes + table_bytes + table_candidate_bytes != 0 {
            tracing::info!(frame, published_bytes, root_bytes, record_bytes, table_bytes, table_candidate_bytes,
                table_gpu_write_conflict_bytes, table_uninitialized_bytes, table_recipes_selected, live_blocks,
                "engine dynamic blocks");
        }
    }
}

#[cfg(feature = "diagnostics")]
static METERS: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_dynamic_block_waits_for_recordings_frames_and_submissions() {
        assert!(!reusable(2, 4, 24, 5, 24));
        assert!(!reusable(1, 4, 24, 4, 24));
        assert!(!reusable(1, 4, 24, 5, 23));
        assert!(reusable(1, 4, 24, 5, 24));
    }

    #[test]
    fn a_sparse_table_covers_only_its_initialized_records() {
        let mut slots = TableSlots::default();
        slots[0] = 1 << 63;
        slots[1] = 1 << 1;
        assert!(initialized(&slots, 63 * RECORD_BYTES));
        assert!(!initialized(&slots, 64 * RECORD_BYTES));
        assert!(initialized(&slots, 65 * RECORD_BYTES));
        assert!(!initialized(&slots, 65 * RECORD_BYTES + 1));
        assert!(!initialized(&slots, 1024 * RECORD_BYTES));
    }

    #[test]
    fn replacing_a_published_table_preserves_the_recorded_bytes() {
        use windows::Win32::Graphics::Direct3D12::D3D12_RANGE;
        let Some(host) = crate::host::host() else { return };
        let from = PAGE;
        let ring_bytes = crate::pandora_shared_native::RING_BYTES;
        let Some(mut arena) = Arena::new(from, ring_bytes + PAGE) else { return };
        arena.gpu_write(0, from + ring_bytes + PAGE);
        assert!(arena.gpu_pages[..ring_bytes / PAGE].iter().all(|&written| !written));
        assert!(arena.gpu_pages[ring_bytes / PAGE]);
        let list = host.new_list().unwrap();
        let readback = host.read_back_buffer(64).unwrap();
        for (frame, value) in [(1, 0x11), (2, 0x77)] {
            arena.forget(from, from + 32);
            let (block, offset) = arena.reserve(32, frame).unwrap();
            // SAFETY: this block owns 32 writable bytes within the arena.
            unsafe { std::ptr::write_bytes((arena.cpu + offset) as *mut u8, value, 32) };
            let mut slots = TableSlots::default();
            slots[0] = 1;
            arena.published.insert(from, Part { end: from + 32, storage: Storage::Published(block, offset),
                table: Some(Table { recipe: 1, slots }) });
            let (part, at) = arena.locate(from, 32).unwrap();
            assert!(initialized(&part.table.as_ref().unwrap().slots, at));
            let Storage::Published(block, offset) = &part.storage else { unreachable!() };
            let at = offset + at;
            list.keep_dynamic(block.clone());
            // SAFETY: the open list and its pinned upload source cover
            // this immutable table, and the test keeps the readback alive.
            unsafe { list.list.CopyBufferRegion(&readback, (frame - 1) * 32, &arena.backing.buffer, at as u64, 32) };
        }
        crate::pandora_unified::fence_wc();
        list.close();
        host.execute_sync_internal(&list);
        // SAFETY: the synchronous fence has completed and the readback
        // holds both 32-byte copies.
        unsafe {
            let mut data = std::ptr::null_mut();
            readback.Map(0, None, Some(&mut data)).unwrap();
            assert_eq!(data.cast::<[[u8; 32]; 2]>().read_unaligned(), [[0x11; 32], [0x77; 32]]);
            readback.Unmap(0, Some(&D3D12_RANGE::default()));
        }
    }
}
