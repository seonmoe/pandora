//! A legacy host slot names one immutable CPU descriptor generation. The
//! record carries the title view generation for exact views, or a byte
//! range inside a producer-owned buffer window. A builder only takes an Arc
//! and reads the range from the record it still owns.
//! Bind and builder readers advertise their epoch in recorder-local cells.
//! The frame boundary wakes the retirement owner. That worker checks the
//! reader epochs and releases displaced captures outside the submit thread.

use super::publication::DescriptorGeneration;
use std::cell::Cell;
use std::collections::HashMap;
use std::rc::Rc;
use std::sync::atomic::{AtomicPtr, AtomicUsize, Ordering::{AcqRel, Acquire, Release, SeqCst}};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, Weak, mpsc};

const SHARDS: usize = 64;

static INDEX: LazyLock<Box<[AtomicPtr<DescriptorGeneration>]>> =
    LazyLock::new(|| (0..crate::descriptor::host::UNCAPPED_VIEWS).map(|_| AtomicPtr::default()).collect());
static REVISIONS: LazyLock<[Mutex<HashMap<u32, u64>>; SHARDS]> =
    LazyLock::new(|| std::array::from_fn(|_| Mutex::default()));
static DISPLACED: Mutex<Retirement> = Mutex::new(Retirement::new());
static EPOCH: AtomicUsize = AtomicUsize::new(0);
static READERS: Mutex<Vec<Weak<AtomicUsize>>> = Mutex::new(Vec::new());

struct RecorderRead {
    depth: Cell<usize>,
    epoch: Arc<AtomicUsize>,
}

thread_local! {
    static RECORDER: Rc<RecorderRead> = {
        let epoch = Arc::new(AtomicUsize::new(0));
        READERS.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&epoch));
        Rc::new(RecorderRead { depth: Cell::new(0), epoch })
    };
}

struct Retired {
    owner: Arc<dyn Send + Sync>,
    #[cfg(feature = "diagnostics")]
    stage: super::profile::Stage,
}

impl Retired {
    fn new<T: Send + Sync + 'static>(owner: Arc<T>) -> Self {
        #[cfg(feature = "diagnostics")]
        let stage = {
            use std::any::TypeId;
            use super::profile::Stage;
            use super::publication::{Capture, IndexedCapture};

            match TypeId::of::<T>() {
                ty if ty == TypeId::of::<IndexedCapture>() => Stage::RetireIndexed,
                ty if ty == TypeId::of::<Capture>() => Stage::RetireCapture,
                ty if ty == TypeId::of::<DescriptorGeneration>() => Stage::RetireGeneration,
                _ => Stage::RetireView,
            }
        };
        Self {
            owner,
            #[cfg(feature = "diagnostics")]
            stage,
        }
    }

    fn release(self) {
        #[cfg(feature = "diagnostics")]
        let _timer = self.stage.sample();
        drop(self.owner);
    }
}

struct Retirement {
    pending: Vec<Retired>,
    prior: Vec<Retired>,
    draining: Option<usize>,
}

impl Retirement {
    const fn new() -> Self {
        Self { pending: Vec::new(), prior: Vec::new(), draining: None }
    }

    fn ready(&mut self, epoch: &AtomicUsize, readers: &Mutex<Vec<Weak<AtomicUsize>>>) -> Vec<Retired> {
        if let Some(prior) = self.draining {
            let mut active = false;
            readers.lock().unwrap_or_else(|e| e.into_inner()).retain(|reader| {
                if let Some(reader) = reader.upgrade() {
                    active |= reader.load(SeqCst) == prior.wrapping_add(1);
                    true
                } else {
                    false
                }
            });
            if active {
                return Vec::new();
            }
            self.draining = None;
        }
        let owners = std::mem::take(&mut self.prior);
        if !self.pending.is_empty() {
            // All displaced owners predate this epoch change. A reader joins the current
            // epoch before its pointer load and retries on a change. Nested reads retain
            // the earliest advertised epoch.
            self.prior = std::mem::take(&mut self.pending);
            self.draining = Some(epoch.fetch_add(1, SeqCst));
        }
        owners
    }
}

fn shard(slot: u32) -> &'static Mutex<HashMap<u32, u64>> {
    &REVISIONS[slot as usize % SHARDS]
}

/// One reader epoch per builder. Slot writers may proceed while a builder
/// calls a lazy viewport refresh and reclamation never blocks that writer.
pub(super) struct Read {
    slots: &'static [AtomicPtr<DescriptorGeneration>],
    recorder: Rc<RecorderRead>,
}

/// A producer stores this stable index cell beside its descriptor handle.
/// The cell survives every incarnation of the corresponding host view.
#[derive(Clone, Copy)]
pub(super) struct Slot(&'static AtomicPtr<DescriptorGeneration>);

impl PartialEq for Slot {
    fn eq(&self, other: &Self) -> bool {
        std::ptr::eq(self.0, other.0)
    }
}

impl Eq for Slot {}

pub(super) fn slot(at: u32) -> Option<Slot> {
    if at == 0 { None } else { INDEX.get(at as usize).map(Slot) }
}

impl Slot {
    pub(super) fn get(self, _read: &Read) -> Option<Arc<DescriptorGeneration>> {
        let ptr = self.0.load(Acquire);
        if ptr.is_null() {
            return None;
        }
        // SAFETY: the index or the supplied read epoch pins the pointer
        // until we obtain our own strong reference.
        Some(unsafe {
            Arc::increment_strong_count(ptr);
            Arc::from_raw(ptr)
        })
    }

    pub(super) fn with<R>(self, _read: &Read, f: impl FnOnce(&DescriptorGeneration) -> R) -> Option<R> {
        let ptr = self.0.load(Acquire);
        // SAFETY: the supplied read epoch keeps the indexed or displaced
        // generation alive for the duration of the borrow.
        let generation = unsafe { ptr.as_ref() }?;
        Some(f(generation))
    }
}

pub(super) fn read() -> Read {
    let slots = &INDEX;
    let recorder = RECORDER.with(Rc::clone);
    let depth = recorder.depth.get();
    recorder.depth.set(depth + 1);
    if depth == 0 {
        loop {
            let epoch = EPOCH.load(SeqCst);
            // Zero means idle. Publish before validating the epoch so a
            // collector either sees this reader or makes it retry.
            recorder.epoch.store(epoch.wrapping_add(1), SeqCst);
            if EPOCH.load(SeqCst) == epoch {
                break;
            }
        }
    }
    Read { slots, recorder }
}

impl Drop for Read {
    fn drop(&mut self) {
        let depth = self.recorder.depth.get() - 1;
        self.recorder.depth.set(depth);
        if depth == 0 {
            self.recorder.epoch.store(0, Release);
        }
    }
}

impl Read {
    /// # Safety
    /// A non-null pointer is an Arc owner retained in its atomic cell or
    /// deferred under this reader's epoch.
    pub(super) unsafe fn pin<T>(&self, ptr: *const T) -> Option<Arc<T>> {
        if ptr.is_null() {
            return None;
        }
        // SAFETY: the cell or its deferred reference still owns the Arc.
        unsafe {
            Arc::increment_strong_count(ptr);
            Some(Arc::from_raw(ptr))
        }
    }

    pub(super) fn window_revision(&self, slot: u32) -> u64 {
        let Some(entry) = self.slots.get(slot as usize) else { return 0 };
        // SAFETY: this epoch keeps the indexed or displaced owner alive.
        unsafe { entry.load(Acquire).as_ref() }.map_or(0, DescriptorGeneration::window_revision)
    }

    pub(super) fn with_slot<R>(&self, slot: u32, f: impl FnOnce(&DescriptorGeneration) -> R) -> Option<R> {
        let entry = self.slots.get(slot as usize)?;
        // SAFETY: this reader epoch keeps the indexed or displaced owner alive for the borrow.
        let generation = unsafe { entry.load(Acquire).as_ref() }?;
        Some(f(generation))
    }

    pub(super) fn get(&self, slot: u32) -> Option<Arc<DescriptorGeneration>> {
        Slot(self.slots.get(slot as usize)?).get(self)
    }
}

const LOCAL_DISPLACED_BATCH: usize = 64;

struct LocalDisplaced(Vec<Retired>);

impl Drop for LocalDisplaced {
    fn drop(&mut self) {
        if !self.0.is_empty() {
            DISPLACED.lock().unwrap_or_else(|e| e.into_inner()).pending.append(&mut self.0);
        }
    }
}

thread_local! {
    static LOCAL_DISPLACED: std::cell::RefCell<LocalDisplaced> = const {
        std::cell::RefCell::new(LocalDisplaced(Vec::new()))
    };
}

fn flush_local_displaced() {
    let _ = LOCAL_DISPLACED.try_with(|local| {
        let mut local = local.borrow_mut();
        if !local.0.is_empty() {
            DISPLACED.lock().unwrap_or_else(|e| e.into_inner()).pending.append(&mut local.0);
        }
    });
}

/// # Safety
/// The caller removed an Arc owner from its cell. Every reader that can
/// still observe that pointer has joined this index's reader epoch.
pub(super) unsafe fn displace<T: Send + Sync + 'static>(ptr: *const T) {
    if !ptr.is_null() {
        // SAFETY: the caller removed the index's strong reference with swap.
        let mut retired = Some(Retired::new(unsafe { Arc::from_raw(ptr) }));
        let _ = LOCAL_DISPLACED.try_with(|local| {
            let mut local = local.borrow_mut();
            if let Some(item) = retired.take() {
                local.0.push(item);
            }
            if local.0.len() >= LOCAL_DISPLACED_BATCH {
                DISPLACED.lock().unwrap_or_else(|e| e.into_inner()).pending.append(&mut local.0);
            }
        });
        if let Some(item) = retired {
            DISPLACED.lock().unwrap_or_else(|e| e.into_inner()).pending.push(item);
        }
    }
}

/// Release the extra reference of a cell rewritten with the same owner.
/// The published owner remains protected by the reader epoch even if a
/// subsequent writer displaces it before this write returns.
///
/// # Safety
/// The caller owns the old reference transferred by the cell's swap.
/// The new reference belongs to that cell or to a later epoch retirement.
pub(super) unsafe fn displace_replaced<T: Send + Sync + 'static>(old: *const T, new: *const T) {
    if old.is_null() || old != new {
        // SAFETY: the caller transferred the old strong reference.
        unsafe { displace(old) };
    } else {
        // SAFETY: the same allocation is still held by the cell or by
        // the retirement queue that receives any subsequent replacement.
        unsafe { Arc::decrement_strong_count(old) };
    }
}

pub(super) fn retire<T: Send + Sync + 'static>(owners: Vec<Arc<T>>) {
    if !owners.is_empty() {
        DISPLACED.lock().unwrap_or_else(|e| e.into_inner()).pending.extend(
            owners.into_iter().map(Retired::new),
        );
    }
}

pub(super) fn publish(slot: u32, generation: DescriptorGeneration) {
    let Some(entry) = INDEX.get(slot as usize) else { return };
    let revisions = shard(slot).lock().unwrap_or_else(|e| e.into_inner());
    if revisions.get(&slot) != Some(&generation.revision) {
        return;
    }
    // SAFETY: swap transfers the cell's Arc to the retirement queue.
    unsafe { displace(entry.swap(Arc::into_raw(Arc::new(generation)).cast_mut(), AcqRel)) };
}

pub(super) fn reserve(slot: u32) -> u64 {
    let mut revisions = shard(slot).lock().unwrap_or_else(|e| e.into_inner());
    let revision = revisions.entry(slot).or_default();
    *revision = revision.wrapping_add(1);
    *revision
}

/// Called with the legacy book possibly held. Drop displaced owners later
/// since the final release of an allocation can re-enter that book.
pub(super) fn change(slot: u32) -> u64 {
    let mut revisions = shard(slot).lock().unwrap_or_else(|e| e.into_inner());
    let revision = revisions.entry(slot).or_default();
    *revision = revision.wrapping_add(1);
    if let Some(entry) = INDEX.get(slot as usize) {
        // SAFETY: swap transfers the cell's Arc to the retirement queue.
        unsafe { displace(entry.swap(std::ptr::null_mut(), Release)) };
    }
    *revision
}

/// A pending wake covers all frame boundaries the owner has yet to service.
/// An executing drain owns its batch, so Present can keep submitting while
/// the old descriptions release their allocations.
pub(super) fn schedule_collection() {
    flush_local_displaced();
    static REQUEST: OnceLock<mpsc::SyncSender<()>> = OnceLock::new();
    let request = REQUEST.get_or_init(|| {
        let (request, work) = mpsc::sync_channel(1);
        std::thread::Builder::new().name("victory-descriptor-retire".into()).spawn(move || {
            for () in work {
                collect();
            }
        }).unwrap_or_else(|error| crate::host::fail(format_args!("could not start descriptor retirement ({error})")));
        request
    });
    if let Err(mpsc::TrySendError::Disconnected(())) = request.try_send(()) {
        crate::host::fail(format_args!("descriptor retirement worker closed"));
    }
}

pub(super) fn collect() {
    flush_local_displaced();
    // Drop outside the epoch lock. Descriptor and backing releases can acquire
    // their own locks, while recorders must still be able to displace owners.
    let owners = {
        #[cfg(feature = "diagnostics")]
        let _timer = super::profile::Stage::RetireEpoch.sample();
        DISPLACED.lock().unwrap_or_else(|e| e.into_inner()).ready(&EPOCH, &READERS)
    };
    if !owners.is_empty() {
        super::directory::return_batch(|| {
            for owner in owners {
                owner.release();
            }
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rewriting_an_owner_releases_the_extra_reference_without_an_epoch() {
        let owner = Arc::new(17);
        let old = Arc::into_raw(owner.clone());
        // SAFETY: old stands for a strong reference transferred by a swap.
        // The test retains the same allocation through owner.
        unsafe { displace_replaced(old, Arc::as_ptr(&owner)) };
        assert_eq!(Arc::strong_count(&owner), 1);
    }

    #[test]
    fn ready_batch_waits_for_its_readers_without_waiting_for_newer_readers() {
        let mut retirement = Retirement::new();
        let epoch = AtomicUsize::new(0);
        let older = Arc::new(AtomicUsize::new(1));
        let newer = Arc::new(AtomicUsize::new(0));
        let readers = Mutex::new(vec![Arc::downgrade(&older), Arc::downgrade(&newer)]);
        let owner = Arc::new(17);
        let weak = Arc::downgrade(&owner);
        retirement.pending.push(Retired::new(owner));

        assert!(retirement.ready(&epoch, &readers).is_empty());
        assert_eq!(epoch.load(SeqCst), 1);
        newer.store(2, SeqCst);
        assert!(retirement.ready(&epoch, &readers).is_empty());
        assert!(weak.upgrade().is_some());

        older.store(0, SeqCst);
        let ready = retirement.ready(&epoch, &readers);
        assert_eq!(ready.len(), 1);
        drop(ready);
        assert!(weak.upgrade().is_none());
    }
}
