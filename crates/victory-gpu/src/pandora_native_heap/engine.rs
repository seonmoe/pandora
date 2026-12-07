//! Device creators supply the view and its range. The title's recipe loop
//! supplies the object that owns the handle and the destination slot after
//! any lazy refresh. Neither producer has to read from a console table.

use super::{generation, heap::PersistentView, publication::{CaptureEntry, CapturedSlot, ViewInput}};
use std::cell::RefCell;
use std::sync::{Arc, RwLock};
use std::sync::atomic::{AtomicPtr, AtomicU64, Ordering::{Acquire, Relaxed, Release}, fence};

const STRIDE: u64 = 32;
const PRESENT: u64 = 1 << 63;
static HEAPS: RwLock<Vec<(Arc<InputHeap>, usize)>> = RwLock::new(Vec::new());
static HEAP_EPOCH: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
static CELL_BYTES: AtomicU64 = AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
pub(super) fn live_cell_bytes() -> u64 {
    CELL_BYTES.load(Relaxed)
}

#[derive(Clone, PartialEq, Eq)]
pub(super) struct Producer {
    pub(super) input: ViewInput,
    source: Option<generation::Slot>,
    window: u64,
    window_view: Option<Arc<PersistentView>>,
}

impl Producer {
    pub(super) fn select(&self, index: &generation::Read) -> CapturedSlot {
        let mut view = self.input.select_generation(self.source?.get(index)?)?;
        if view.window_revision() != self.window {
            return None;
        }
        view.window_view = self.window_view.clone();
        Some(view)
    }

    pub(super) fn select_entry(&self, index: &generation::Read) -> CaptureEntry {
        let Some(source) = self.source else {
            return CaptureEntry::Empty;
        };
        #[cfg(not(feature = "diagnostics"))]
        if self.window != 0 {
            let Some(view) = self.window_view.as_ref() else {
                return CaptureEntry::Empty;
            };
            let copy_ticket = source.with(index, |generation| {
                if generation.window_bytes == 0 || generation.revision != self.window {
                    return None;
                }
                let last = self.input.range.last;
                if last == u32::MAX
                    || u64::from(self.input.range.bias) + u64::from(last) >= generation.window_bytes
                {
                    return None;
                }
                Some(generation.view.copy_ticket)
            }).flatten();
            return match copy_ticket {
                Some(copy_ticket) => CaptureEntry::Window { view: view.clone(), copy_ticket },
                None => CaptureEntry::Empty,
            };
        }
        // Check generation identity under the reader epoch before bumping its Arc refcount.
        let matched = source.with(index, |generation| {
            if generation.window_bytes != 0 {
                let last = self.input.range.last;
                generation.revision == self.window
                    && last != u32::MAX
                    && u64::from(self.input.range.bias) + u64::from(last) < generation.window_bytes
            } else {
                self.window == 0 && generation.key == self.input.key
            }
        });
        if matched != Some(true) {
            return CaptureEntry::Empty;
        }
        CaptureEntry::from_slot(self.select(index))
    }
}

pub(super) fn input(handle: u64, read: &generation::Read) -> Option<Producer> {
    with_heaps(|heaps| heaps.cell(handle)?.get(read))
}

/// # Safety
/// The caller owns a device-written CPU descriptor slot.
#[cfg(feature = "diagnostics")]
pub(super) unsafe fn audit_input(handle: u64) -> (Option<Producer>, [u32; 8]) {
    // SAFETY: the caller supplies the live descriptor record.
    let read = || unsafe { (handle as *const [u8; 32]).read_unaligned() };
    let (producer, bytes) = with_heaps(|heaps| heaps.cell(handle).map_or_else(
        || (None, read()),
        |cell| cell.snapshot(read),
    ));
    (producer.as_deref().cloned(), std::array::from_fn(|word| {
        let at = word * 4;
        u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
    }))
}

/// Each CPU descriptor allocation has matching typed cells. The engine's
/// view object holds the handle that indexes its cell. Readers and writers
/// use that index without taking a shared lock or searching by view identity.
struct InputHeap {
    base: u64,
    cells: Box<[Cell]>,
}

#[cfg(feature = "diagnostics")]
impl Drop for InputHeap {
    fn drop(&mut self) {
        // A recorder-local lookup can pin detached cells until its next access.
        CELL_BYTES.fetch_sub(std::mem::size_of_val(&*self.cells) as u64, Relaxed);
    }
}

#[derive(Default)]
struct Cell {
    sequence: AtomicU64,
    /// The actual device producer, published alongside its console bytes.
    /// A recorder selects directly from this immutable input and keeps the
    /// same generation guard it uses for the backing view.
    producer: AtomicPtr<Producer>,
}

impl Cell {
    fn get(&self, read: &generation::Read) -> Option<Producer> {
        self.read_with(read, Producer::clone)
    }

    fn read_with<T>(&self, _read: &generation::Read, select: impl FnOnce(&Producer) -> T) -> Option<T> {
        loop {
            let before = self.sequence.load(Acquire);
            if before & 1 != 0 {
                std::hint::spin_loop();
                continue;
            }
            let producer = self.producer.load(Acquire);
            fence(Acquire);
            if self.sequence.load(Relaxed) == before {
                // SAFETY: the cell or the reader epoch retains this exact
                // published producer through the selection.
                return unsafe { producer.as_ref() }.map(select);
            }
        }
    }

    fn lock(&self) -> u64 {
        let mut sequence = self.sequence.load(Relaxed);
        loop {
            if sequence & 1 == 0 && self.sequence.compare_exchange_weak(sequence, sequence | 1, Acquire, Relaxed).is_ok() {
                return sequence;
            }
            std::hint::spin_loop();
            sequence = self.sequence.load(Relaxed);
        }
    }

    fn snapshot(&self, read: impl FnOnce() -> [u8; 32]) -> (Option<Arc<Producer>>, [u8; 32]) {
        let sequence = self.lock();
        let producer = self.producer.load(Relaxed);
        let producer = if producer.is_null() {
            None
        } else {
            // SAFETY: this cell's writer lock retains its producer through pinning.
            Some(unsafe {
                Arc::increment_strong_count(producer);
                Arc::from_raw(producer)
            })
        };
        let pair = (producer, read());
        self.sequence.store(sequence, Release);
        pair
    }

    fn put(&self, producer: Option<Producer>) {
        if producer.is_some() || self.sequence.load(Acquire) & (PRESENT | 1) != 0 {
            self.write_with(producer.map(Arc::new), || {});
        }
    }

    fn write_if_same(
        &self, input: ViewInput, source: Option<generation::Slot>, window: u64, write: &mut Option<impl FnOnce()>,
    ) -> bool {
        let sequence = self.lock();
        let existing = self.producer.load(Relaxed);
        // SAFETY: the writer lock prevents concurrent replacement of `self.producer`.
        let same = unsafe { existing.as_ref() }.is_some_and(|old| {
            old.input == input && old.source == source && old.window == window
                && (window == 0 || old.window_view.is_some())
        });
        if same {
            if let Some(f) = write.take() {
                f();
            }
            let next = (sequence.wrapping_add(2) & !PRESENT) | PRESENT;
            self.sequence.store(next, Release);
            true
        } else {
            self.sequence.store(sequence, Release);
            false
        }
    }

    fn write_with(&self, producer: Option<Arc<Producer>>, write: impl FnOnce()) {
        let sequence = self.lock();
        write();
        let published = producer.map_or(std::ptr::null_mut(), |producer| Arc::into_raw(producer).cast_mut());
        let next = (sequence.wrapping_add(2) & !PRESENT) | if published.is_null() { 0 } else { PRESENT };
        let old = self.producer.swap(published, Release);
        self.sequence.store(next, Release);
        // SAFETY: swap transfers the cell's old strong reference. The
        // new reference still protects the same pointer if it was unchanged.
        unsafe { generation::displace_replaced(old, published) };
    }
}

impl Drop for Cell {
    fn drop(&mut self) {
        let producer = *self.producer.get_mut();
        if !producer.is_null() {
            // SAFETY: the cell is inaccessible and owns this reference.
            unsafe { drop(Arc::from_raw(producer)) };
        }
    }
}

impl InputHeap {
    fn cell(&self, handle: u64) -> Option<&Cell> {
        let offset = handle.checked_sub(self.base)?;
        if !offset.is_multiple_of(STRIDE) {
            return None;
        }
        self.cells.get((offset / STRIDE) as usize)
    }
}

#[derive(Default)]
struct HeapCache {
    epoch: u64,
    heaps: Vec<Arc<InputHeap>>,
    recent: usize,
}

impl HeapCache {
    #[inline]
    fn refresh(&mut self) {
        if self.epoch != HEAP_EPOCH.load(Acquire) {
            let heaps = HEAPS.read().unwrap_or_else(|e| e.into_inner());
            self.epoch = HEAP_EPOCH.load(Relaxed);
            self.heaps.clear();
            self.heaps.extend(heaps.iter().map(|(heap, _)| heap.clone()));
            self.recent = 0;
        }
    }

    #[inline]
    fn cell(&mut self, handle: u64) -> Option<&Cell> {
        if let Some(cell) = self.heaps.get(self.recent).and_then(|heap| heap.cell(handle)) {
            return Some(cell);
        }
        let (index, cell) = self.heaps.iter().enumerate().find_map(|(index, heap)| Some((index, heap.cell(handle)?)))?;
        self.recent = index;
        Some(cell)
    }
}

fn with_heaps<T>(f: impl FnOnce(&mut HeapCache) -> T) -> T {
    THREAD.with_borrow_mut(|state| {
        state.heaps.refresh();
        f(&mut state.heaps)
    })
}

pub(crate) fn attach(base: u64, bytes: u64) {
    if !asked() {
        return;
    }
    let len = (bytes / STRIDE) as usize;
    let mut heaps = HEAPS.write().unwrap_or_else(|e| e.into_inner());
    if let Some((_, owners)) = heaps.iter_mut().find(|(heap, _)| heap.base == base && heap.cells.len() == len) {
        *owners += 1;
    } else {
        let cells = (0..len).map(|_| Cell::default()).collect();
        let heap = Arc::new(InputHeap { base, cells });
        #[cfg(feature = "diagnostics")]
        CELL_BYTES.fetch_add(std::mem::size_of_val(&*heap.cells) as u64, Relaxed);
        heaps.push((heap, 1));
        HEAP_EPOCH.fetch_add(1, Release);
    }
}

pub(crate) fn detach(base: u64, bytes: u64) {
    if !asked() {
        return;
    }
    let heap = {
        let mut heaps = HEAPS.write().unwrap_or_else(|e| e.into_inner());
        let Some(index) = heaps.iter().position(|(heap, _)| heap.base == base && heap.cells.len() as u64 * STRIDE == bytes) else { return };
        heaps[index].1 -= 1;
        if heaps[index].1 != 0 {
            return;
        }
        let (heap, _) = heaps.swap_remove(index);
        HEAP_EPOCH.fetch_add(1, Release);
        heap
    };
    // Recorder-local caches can retain the detached cells until their next
    // read. Release their windows now; recorded captures own their own leases.
    for cell in &heap.cells {
        cell.put(None);
    }
}

struct ThreadState {
    builders: Vec<Selection>,
    spare_inputs: Vec<Vec<Option<SelectedInput>>>,
    heaps: HeapCache,
}

thread_local! {
    static THREAD: RefCell<ThreadState> = const { RefCell::new(ThreadState {
        builders: Vec::new(),
        spare_inputs: Vec::new(),
        heaps: HeapCache { epoch: 0, heaps: Vec::new(), recent: 0 },
    }) };
}

pub(crate) struct Selection {
    pub(super) address: u64,
    pub(super) texture_epoch: u64,
    // The recorder writes directly into the allocation retained by Capture.
    // Only late texture lookup and the optional audit need the source handles.
    pub(super) slots: Vec<CaptureEntry>,
    pub(super) inputs: Vec<Option<SelectedInput>>,
    generations: generation::Read,
    #[cfg(feature = "diagnostics")]
    loop_timer: Option<super::profile::Timer>,
}

pub(super) struct SelectedInput {
    #[cfg(feature = "diagnostics")]
    pub(super) object: Option<u64>,
    pub(super) input: Option<(u64, u32)>,
}

pub(crate) fn asked() -> bool {
    super::publication::live()
}

pub(crate) fn produced(handle: u64, input: ViewInput, write: impl FnOnce()) {
    if asked() {
        #[cfg(feature = "diagnostics")]
        let _timer = super::profile::Stage::ProducerWrite.sample();
        with_heaps(|heaps| {
            let Some(cell) = heaps.cell(handle) else {
                write();
                return;
            };
            let source = generation::slot(input.slot);
            let read = generation::read();
            let window = read.window_revision(input.slot);
            let mut write = Some(write);
            if cell.read_with(&read, |old| {
                old.input == input && old.source == source && old.window == window
                    && (window == 0 || old.window_view.is_some())
            }) == Some(true)
                && cell.write_if_same(input, source, window, &mut write)
            {
                return;
            }
            let window_view = if window == 0 {
                None
            } else {
                super::publication::prepare_window_in_epoch(window, input, &read)
            };
            cell.write_with(Some(Arc::new(Producer { input, source, window, window_view })), || {
                if let Some(f) = write.take() {
                    f();
                }
            });
        });
    } else {
        write();
    }
}

/// Copies the console record and its typed input from the same source
/// generation, even if a different recorder rewrites that source.
///
/// # Safety
/// Both ranges are the live CPU descriptor ranges from the device call.
pub(crate) unsafe fn copy_records(dst: u64, src: u64, count: u32) -> bool {
    if !asked() {
        return false;
    }
    if dst == src {
        return true;
    }
    // Device copies can overlap. Match the bytes' memmove semantics for
    // the corresponding producer inputs.
    with_heaps(|heaps| {
        for i in 0..u64::from(count) {
            let i = if dst > src { u64::from(count) - 1 - i } else { i };
            let from = src + i * STRIDE;
            let at = dst + i * STRIDE;
            // SAFETY: this reads the device's live source slot.
            let read = || unsafe { (from as *const [u8; 32]).read_unaligned() };
            let (producer, bytes) = if let Some(cell) = heaps.cell(from) {
                cell.snapshot(read)
            } else {
                (None, read())
            };
            let write = || {
                if !crate::heap_hooks::write(at, &bytes) {
                    // SAFETY: this is the live destination slot and the
                    // source is our independent local snapshot.
                    unsafe { crate::titlewrite::put(at as *mut u8, bytes.as_ptr(), bytes.len()) };
                }
            };
            if let Some(cell) = heaps.cell(at) {
                cell.write_with(producer, write);
            } else {
                write();
            }
        }
    });
    true
}

pub(crate) fn clear(address: u64, bytes: u64) {
    if !asked() || bytes == 0 {
        return;
    }
    let start = address.saturating_sub(STRIDE - 1);
    let end = address.saturating_add(bytes);
    with_heaps(|heaps| {
        for heap in &heaps.heaps {
            let first = (start.saturating_sub(heap.base).div_ceil(STRIDE) as usize).min(heap.cells.len());
            let last = (end.saturating_sub(heap.base).div_ceil(STRIDE) as usize).min(heap.cells.len());
            for cell in &heap.cells[first..last] {
                cell.put(None);
            }
        }
    });
}

pub(crate) fn begin(address: u64, slots: usize, texture_epoch: u64) {
    #[cfg(feature = "diagnostics")]
    let wait = super::profile::Stage::GenerationsWait.sample();
    let generations = generation::read();
    #[cfg(feature = "diagnostics")]
    drop(wait);
    THREAD.with_borrow_mut(|state| {
        let mut inputs = state.spare_inputs.pop().unwrap_or_default();
        inputs.resize_with(slots, || None);
        let mut entries = Vec::with_capacity(slots);
        entries.resize_with(slots, || CaptureEntry::Empty);
        state.builders.push(Selection {
            address, texture_epoch, slots: entries, inputs, generations,
            #[cfg(feature = "diagnostics")]
            loop_timer: super::profile::Stage::EngineLoop.sample(),
        });
    });
}

pub(crate) fn select(slot: usize, _object: Option<u64>, handle: u64) {
    #[cfg(feature = "diagnostics")]
    let _timer = super::profile::Stage::Selection.sample();
    THREAD.with_borrow_mut(|state| {
        state.heaps.refresh();
        let Some(builder) = state.builders.last_mut() else { return };
        let Some(dst) = builder.slots.get_mut(slot) else { return };
        #[cfg(feature = "diagnostics")]
        let lookup = super::profile::Stage::InputLookup.sample();
        let (input, view) = state.heaps.cell(handle).and_then(|cell| {
            cell.read_with(&builder.generations, |producer| {
                #[cfg(feature = "diagnostics")]
                drop(lookup);
                #[cfg(feature = "diagnostics")]
                let _lookup = super::profile::Stage::GenerationLookup.sample();
                let entry = producer.select_entry(&builder.generations);
                let input = if cfg!(feature = "diagnostics") || entry.is_texture_or_empty() {
                    Some((producer.input.key, producer.input.slot))
                } else {
                    None
                };
                (input, entry)
            })
        }).unwrap_or((None, CaptureEntry::Empty));
        *dst = view;
        builder.inputs[slot] = Some(SelectedInput {
            #[cfg(feature = "diagnostics")]
            object: _object,
            input,
        });
    });
}

pub(crate) fn finish(address: u64) -> Option<Selection> {
    THREAD.with_borrow_mut(|state| {
        if state.builders.last()?.address != address {
            return None;
        }
        #[allow(unused_mut)]
        let mut selection = state.builders.pop()?;
        #[cfg(feature = "diagnostics")]
        drop(selection.loop_timer.take());
        Some(selection)
    })
}

pub(super) fn recycle_inputs(mut inputs: Vec<Option<SelectedInput>>) {
    if inputs.capacity() == 0 || inputs.capacity() > 2048 {
        return;
    }
    inputs.clear();
    let _ = THREAD.try_with(|state| {
        let mut state = state.borrow_mut();
        if state.spare_inputs.len() < 8 {
            state.spare_inputs.push(inputs);
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_descriptor_cell_publishes_and_clears_the_typed_input() {
        let cell = Cell::default();
        let first = Producer {
            input: ViewInput::new(0x700000005, 123, super::super::MetaRecord::buffer(0x1000, 64, 32, 4)),
            source: generation::slot(123), window: 14, window_view: None,
        };
        let read = generation::read();
        assert!(cell.get(&read).is_none());
        cell.put(Some(first.clone()));
        let captured = cell.get(&read).unwrap();
        assert_eq!(captured.input.key, first.input.key);
        assert_eq!(captured.input.title_words(), first.input.title_words());
        assert!(captured.source == first.source);
        assert_eq!(captured.window, first.window);
        cell.put(None);
        assert!(cell.get(&read).is_none());
        cell.put(Some(Producer { window: 15, ..first }));
        assert_eq!(cell.get(&read).unwrap().window, 15);
    }

    #[test]
    fn a_device_copy_observes_one_revision_of_the_record_and_its_input() {
        let cell = Cell::default();
        let raw = AtomicU64::new(0);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                for key in 1u64..=4096 {
                    let producer = Producer { input: ViewInput::new(key, 1, super::super::MetaRecord::NONE), source: None, window: 0, window_view: None };
                    cell.write_with(Some(Arc::new(producer)), || raw.store(key, Relaxed));
                }
            });
            for _ in 0..4096 {
                let (producer, bytes) = cell.snapshot(|| {
                    let mut record = [0; 32];
                    record[..8].copy_from_slice(&raw.load(Relaxed).to_le_bytes());
                    record
                });
                assert_eq!(producer.map_or(0, |p| p.input.key).to_le_bytes(), bytes[..8]);
            }
        });
    }

    #[test]
    fn a_selection_retains_the_published_producer_through_replacement() {
        let cell = Cell::default();
        cell.put(Some(Producer {
            input: ViewInput::new(1, 0, super::super::MetaRecord::NONE),
            source: None,
            window: 0,
            window_view: None,
        }));
        let reader = generation::read();
        let picked = cell.read_with(&reader, |published| {
            cell.put(None);
            generation::collect();
            generation::collect();
            published.input.key
        });
        assert_eq!(picked, Some(1));
        assert!(cell.get(&reader).is_none());
    }
}
