//! Mirror the engine's diagnostic progress slots from native packet fences.
//! The engine keeps its original three banks and clears the next bank at
//! frame start. A late packet cannot publish into a recycled bank.

use super::sync::ProgressRecord;
use crate::host::pandora_async_compute::NativeWait;
use std::sync::{Mutex, OnceLock};
#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicU64, Ordering};

const SLOTS: usize = ProgressRecord::BYTES / size_of::<u32>();
type Record = fn() -> (u64, u32);
static RECORD: OnceLock<Record> = OnceLock::new();
static PENDING: Mutex<[Option<Pending>; SLOTS]> = Mutex::new([const { None }; SLOTS]);
#[cfg(feature = "diagnostics")]
static ISSUED: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static VISIBLE: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static WRITER_CALLS: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static TAGS: AtomicU64 = AtomicU64::new(0);

pub fn install(record: Record) {
    let _ = RECORD.set(record);
}

/// Read the engine ordinal at the title call that records it.
pub fn frame(address: u64) -> Option<u32> {
    #[cfg(feature = "diagnostics")]
    if super::sync::present_observer_active() {
        TAGS.fetch_add(1, Ordering::Relaxed);
    }
    let (base, frame) = RECORD.get()?();
    let slot = slot_at(base, address);
    #[cfg(feature = "diagnostics")]
    if slot.is_none() && super::sync::present_observer_active() {
        static SAID: std::sync::Once = std::sync::Once::new();
        SAID.call_once(|| tracing::info!(base, address, frame, "engine progress destination differs from the CPU record"));
    }
    let slot = slot?;
    let bank = slot / ProgressRecord::SLOTS as usize;
    // The engine advances its ordinal and resets the next bank at separate
    // calls. A writer can still target the bank selected before the advance.
    (0..ProgressRecord::BANKS).filter_map(|age| frame.checked_sub(age))
        .find(|generation| (generation % ProgressRecord::BANKS) as usize == bank)
}

fn slot_at(base: u64, address: u64) -> Option<usize> {
    if base == 0 {
        return None;
    }
    let offset = usize::try_from(address.checked_sub(base)?).ok()?;
    if offset >= ProgressRecord::BYTES || !offset.is_multiple_of(size_of::<u32>()) {
        return None;
    }
    // The dynamic claim starts at two. The checked writer also accepts
    // an already assigned context slot, including the fixed entries.
    Some(offset / size_of::<u32>())
}

#[cfg(feature = "diagnostics")]
pub fn writer_called() {
    if super::sync::present_observer_active() {
        WRITER_CALLS.fetch_add(1, Ordering::Relaxed);
    }
}

pub(crate) struct Marker {
    base: u64,
    frame: u32,
    slot: usize,
    value: u32,
}

struct Pending {
    marker: Marker,
    point: NativeWait,
}

impl Marker {
    pub(crate) fn record(address: u64, value: u32, frame: u32) -> Option<Self> {
        let (base, _) = RECORD.get()?();
        let slot = slot_at(base, address)?;
        Some(Self { base, frame, slot, value })
    }

    pub(crate) fn publish(self, point: NativeWait) {
        let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
        let slot = self.slot;
        if pending[slot].as_ref().is_some_and(|entry| entry.marker.frame > self.frame) {
            return;
        }
        pending[slot] = Some(Pending { marker: self, point });
        #[cfg(feature = "diagnostics")]
        if super::sync::present_observer_active() {
            ISSUED.fetch_add(1, Ordering::Relaxed);
        }
    }
}

/// Called at present and before the engine's diagnostic reader. Only the
/// marker's own hardware point authorizes its CPU-visible store.
pub fn collect() {
    let Some(record) = RECORD.get() else { return };
    let mut pending = PENDING.lock().unwrap_or_else(|e| e.into_inner());
    let (base, frame) = record();
    for slot in &mut *pending {
        let Some(Pending { marker, point }) = slot else { continue };
        if marker.base != base || frame.checked_sub(marker.frame).is_none_or(|age| age >= ProgressRecord::BANKS) {
            *slot = None;
            continue;
        }
        // SAFETY: this entry retains the fence signalled behind its packet.
        let done = unsafe { point.fence.GetCompletedValue() };
        if done != u64::MAX && done >= point.value {
            // SAFETY: the base still names the live engine record and the
            // slot lies in a bank that has yet to be reused.
            unsafe {
                ProgressRecord::mirror(
                    base as *mut u8, marker.frame,
                    (marker.slot % ProgressRecord::SLOTS as usize) as u32, marker.value,
                );
            }
            *slot = None;
            #[cfg(feature = "diagnostics")]
            if super::sync::present_observer_active() {
                VISIBLE.fetch_add(1, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn counts() -> [u64; 4] {
    [
        WRITER_CALLS.load(Ordering::Relaxed), TAGS.load(Ordering::Relaxed),
        ISSUED.load(Ordering::Relaxed), VISIBLE.load(Ordering::Relaxed),
    ]
}
