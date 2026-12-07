//! Host timestamps for the engine's rotating query slots. The list retains
//! each checkout through flight retirement and the engine slot retains it
//! while its published result is readable. Both owners must release it
//! before another recording can use the same D3D12 objects.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::ID3D12GraphicsCommandList;

use crate::host::pandora_async_compute::NativeWait;
use crate::pandora_native_rec::TimestampStorage;

pub(crate) struct Timestamp {
    address: u64,
    storage: Arc<Checkout<'static, TimestampStorage>>,
}

struct Submitted {
    storage: Arc<Checkout<'static, TimestampStorage>>,
    completion: Option<NativeWait>,
    frequency: u64,
}

static SUBMITTED: OnceLock<Mutex<HashMap<u64, Submitted>>> = OnceLock::new();
// The host device is installed once. Keep its timestamp objects for reuse
// whenever the number of simultaneous checkouts stays within its high water mark.
static AVAILABLE: Mutex<Vec<TimestampStorage>> = Mutex::new(Vec::new());

struct Checkout<'a, T> {
    storage: Option<T>,
    available: &'a Mutex<Vec<T>>,
}

impl<'a, T> Checkout<'a, T> {
    fn acquire<E>(available: &'a Mutex<Vec<T>>, create: impl FnOnce() -> Result<T, E>) -> Result<Self, E> {
        let reused = available.lock().unwrap_or_else(|e| e.into_inner()).pop();
        let storage = match reused {
            Some(storage) => storage,
            None => create()?,
        };
        Ok(Self { storage: Some(storage), available })
    }

    fn storage(&self) -> &T {
        self.storage.as_ref().expect("checked out timestamp storage")
    }
}

impl<T> Drop for Checkout<'_, T> {
    fn drop(&mut self) {
        if let Some(storage) = self.storage.take() {
            self.available.lock().unwrap_or_else(|e| e.into_inner()).push(storage);
        }
    }
}

#[cfg(feature = "diagnostics")]
static COUNTS: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
fn observed(index: usize) {
    use std::sync::atomic::Ordering;
    if super::sync::present_observer_active() {
        COUNTS[index].fetch_add(1, Ordering::Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn counts() -> [u64; 2] {
    COUNTS.each_ref().map(|count| count.load(std::sync::atomic::Ordering::Relaxed))
}

/// A checked timestamp write is starting in this engine slot.
pub fn begin(address: u64) {
    if let Some(submitted) = SUBMITTED.get() {
        let old = submitted.lock().unwrap_or_else(|e| e.into_inner()).remove(&address);
        drop(old);
    }
}

impl Timestamp {
    pub(crate) fn record(list: &crate::host::HostList, address: u64) -> Option<Self> {
        let host = crate::host::host_made()?;
        let storage = Checkout::acquire(&AVAILABLE, || TimestampStorage::new(&host.device)).ok()?;
        let commands: &ID3D12GraphicsCommandList = &list.list;
        storage.storage().record(commands);
        Some(Self { address, storage: Arc::new(storage) })
    }

    pub(crate) fn publish(&self, completion: Option<NativeWait>, frequency: u64) {
        if frequency == 0 {
            return;
        }
        let old = SUBMITTED.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
            .insert(self.address, Submitted { storage: self.storage.clone(), completion, frequency });
        drop(old);
        #[cfg(feature = "diagnostics")]
        observed(0);
    }
}

fn timestamp(address: u64) -> Option<u64> {
    let submitted = SUBMITTED.get()?.lock().unwrap_or_else(|e| e.into_inner());
    let Submitted { storage, completion, frequency } = submitted.get(&address)?;
    let completed = if let Some(point) = completion {
        // SAFETY: the entry retains the queue fence while this slot is live.
        unsafe { point.fence.GetCompletedValue() }
    } else {
        1
    };
    let fence = completion.as_ref().map_or(1, |point| point.value);
    timestamp_result(completed, fence, *frequency, || {
        // SAFETY: timestamp_result checks the exact submission fence before
        // invoking this read. The publication lock keeps the checkout live.
        unsafe { storage.storage().read() }
    })
}

fn timestamp_result(completed: u64, fence: u64, frequency: u64, read: impl FnOnce() -> u64) -> Option<u64> {
    if fence == 0 || completed == u64::MAX || completed < fence {
        return None;
    }
    // This checked engine reader consumes console ticks at 100 MHz.
    const ENGINE_FREQUENCY: u128 = 100_000_000;
    Some((u128::from(read()) * ENGINE_FREQUENCY / u128::from(frequency)) as u64)
}

/// Service the engine's timestamp type at its checked CPU query reader.
///
/// # Safety
/// The entry hook supplies a live query object and the caller's result
/// buffer, with `bytes` writable bytes at `out`.
pub unsafe fn read(query: usize, slot: u32, out: *mut u8, bytes: usize) -> Option<bool> {
    if query == 0 {
        return None;
    }
    // SAFETY: these are fields of the live engine query at the reader ABI.
    let (kind, count, layout, valid, base) = unsafe {
        let query = query as *const u8;
        (query.add(0x3a).read(), query.add(8).cast::<u32>().read(), query.add(0xc).cast::<u16>().read(),
            query.add(0x48).cast::<*const u8>().read(), query.add(0x58).cast::<u64>().read())
    };
    if kind != 2 {
        return None;
    }
    if out.is_null() || valid.is_null() || slot >= count || bytes > usize::from(layout & 0xfff).min(8) {
        return Some(false);
    }
    // SAFETY: the checked slot is within the engine's valid-bit array.
    if unsafe { valid.add(slot as usize).read() } == 0 {
        return Some(false);
    }
    let Some(value) = base.checked_add(u64::from(slot) * 8).and_then(timestamp) else {
        return Some(false);
    };
    // SAFETY: the entry ABI supplies the writable result span.
    unsafe { out.copy_from_nonoverlapping(value.to_le_bytes().as_ptr(), bytes) };
    #[cfg(feature = "diagnostics")]
    observed(1);
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn storage_stays_checked_out_until_the_flight_and_publication_release_it() {
        for flight_completes_first in [false, true] {
            let available = Mutex::new(Vec::new());
            let flight = Arc::new(Checkout::acquire(&available, || Ok::<_, ()>(1)).unwrap());
            let publication = flight.clone();
            let (first, last) = if flight_completes_first { (flight, publication) } else { (publication, flight) };
            drop(first);
            let other = Checkout::acquire(&available, || Ok::<_, ()>(2)).unwrap();
            assert_eq!(*other.storage(), 2);
            drop(last);
            let reused = Checkout::acquire(&available, || Err(())).unwrap();
            assert_eq!(*reused.storage(), 1);
        }
    }

    #[test]
    fn steady_state_checkouts_need_no_new_objects() {
        let available = Mutex::new(Vec::new());
        let first = Checkout::acquire(&available, || Ok::<_, ()>(17)).unwrap();
        let second = Checkout::acquire(&available, || Ok::<_, ()>(29)).unwrap();
        drop((first, second));
        for _ in 0..32 {
            let first = Checkout::acquire(&available, || Err(())).unwrap();
            let second = Checkout::acquire(&available, || Err(())).unwrap();
            assert_ne!(first.storage(), second.storage());
        }
    }

    #[test]
    fn timestamp_reads_match_the_original_completion_and_conversion() {
        for (fence, completed, ticks, frequency) in [
            (0, 0, 35, 100_000_000),
            (5, 4, 17, 19_200_000),
            (5, 5, 17, 19_200_000),
            (5, 9, 0, 19_200_000),
            (5, 9, u64::MAX, 19_200_000),
            (5, u64::MAX, 303, 19_200_000),
            (1, 1, 880, 100_000_000),
        ] {
            let ready = fence != 0 && completed != u64::MAX && completed >= fence;
            let expected = ready.then(|| ((ticks as u128 * 100_000_000) / frequency as u128) as u64);
            let reads = Cell::new(0);
            let result = timestamp_result(completed, fence, frequency, || {
                reads.set(reads.get() + 1);
                ticks
            });
            assert_eq!(result, expected);
            assert_eq!(reads.get(), u32::from(ready));
        }
    }
}
