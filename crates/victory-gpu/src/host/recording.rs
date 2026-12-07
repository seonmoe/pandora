//! Access to list-owned data follows the physical list's open and closed
//! phases. The title owns the open phase exclusively. Close publishes the
//! recorded data, and existing submission and retirement readers serialize
//! their access to that data.

use std::cell::UnsafeCell;
use std::ops::{Deref, DerefMut};
use std::sync::{Mutex, MutexGuard};

pub(super) struct Data<T> {
    value: UnsafeCell<T>,
    submitted: Mutex<()>,
}

// SAFETY: opening access requires an exclusive recording owner. All readers
// of the published data hold `submitted`, and reset follows fence retirement.
unsafe impl<T: Send> Sync for Data<T> {}

impl<T: Default> Default for Data<T> {
    fn default() -> Self {
        Self::new(T::default())
    }
}

impl<T> Data<T> {
    pub(super) fn new(value: T) -> Self {
        Self { value: UnsafeCell::new(value), submitted: Mutex::default() }
    }

    /// The caller owns the list's recording span and must finish this borrow
    /// before borrowing this field again or publishing the closed list.
    pub(super) unsafe fn recording(&self) -> Access<'_, T> {
        Access { value: self.value.get(), _submitted: None }
    }

    /// The caller observed Close's publication and prevents a concurrent Reset.
    pub(super) unsafe fn submitted(&self) -> Access<'_, T> {
        #[cfg(feature = "diagnostics")]
        let submitted = crate::record_census::lock(&self.submitted, "closed recording data", false);
        #[cfg(not(feature = "diagnostics"))]
        let submitted = self.submitted.lock().unwrap_or_else(|error| error.into_inner());
        Access { value: self.value.get(), _submitted: Some(submitted) }
    }
}

pub(super) struct Access<'a, T> {
    value: *mut T,
    _submitted: Option<MutexGuard<'a, ()>>,
}

impl<T> Deref for Access<'_, T> {
    type Target = T;

    fn deref(&self) -> &T {
        // SAFETY: the guard carries access for the current phase of its list.
        unsafe { &*self.value }
    }
}

impl<T> DerefMut for Access<'_, T> {
    fn deref_mut(&mut self) -> &mut T {
        // SAFETY: recording owns this field, or the guard holds its mutex.
        unsafe { &mut *self.value }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::recording_slots::ObjectSlot;
    use std::collections::BTreeMap;
    use std::sync::Arc;
    use super::super::Deferred;

    #[test]
    fn recording_handoff_keeps_access_order_and_prior_writes() {
        let mut uses = crate::recording_slots::Uses::default();
        uses.begin();
        let data = Data::new((uses, crate::recording_slots::FirstUses::<(usize, bool)>::default()));
        let first = ObjectSlot::unique();
        let second = ObjectSlot::unique();
        let record = |commands: &[(usize, &Arc<ObjectSlot>, bool)]| {
            // SAFETY: this worker owns the only open span until join.
            let mut access = unsafe { data.recording() };
            let (uses, buffers) = &mut *access;
            for &(resource, slot, write) in commands {
                Deferred::note_access(buffers, uses.get_mut(slot), resource, write);
            }
        };
        std::thread::scope(|scope| {
            scope.spawn(|| record(&[(6, &first, false), (2, &second, true)])).join().unwrap();
            scope.spawn(|| record(&[(2, &second, false), (6, &first, true)])).join().unwrap();
        });
        // SAFETY: both recording spans have joined and the data cannot reset.
        let access = unsafe { data.submitted() };
        assert_eq!(&access.1[..], &[(6, true), (2, true)]);
    }

    #[test]
    fn parallel_lists_do_not_acquire_the_submission_lock_to_record() {
        let lists = [Data::<Vec<u64>>::default(), Data::<Vec<u64>>::default()];
        std::thread::scope(|scope| {
            for list in &lists {
                scope.spawn(move || {
                    // This test holds the inactive phase's mutex. Recording
                    // must still return an access guard without that mutex.
                    let _mutex = list.submitted.lock().unwrap();
                    for word in 0..1024 {
                        // SAFETY: this worker is the sole owner of its open list.
                        let mut access = unsafe { list.recording() };
                        assert!(access._submitted.is_none());
                        access.push(word);
                    }
                });
            }
        });
        for list in &lists {
            // SAFETY: both recording workers have joined.
            let access = unsafe { list.submitted() };
            assert!(access.iter().copied().eq(0..1024));
        }
    }

    #[test]
    fn stamps_match_the_base_tracking_over_seeded_command_sequences() {
        let slots: Vec<_> = (0..256).map(|_| ObjectSlot::unique()).collect();
        let mut list = Deferred::default();
        let mut seed = 0x72a1_f395u32;
        for _ in 0..32 {
            list.recording_uses.begin();
            let mut writes = BTreeMap::<usize, bool>::new();
            let mut retained = BTreeMap::<usize, bool>::new();
            for _ in 0..512 {
                seed ^= seed << 13;
                seed ^= seed >> 17;
                seed ^= seed << 5;
                let resource = (seed as usize) & 255;
                if seed & 256 == 0 {
                    let expected = *writes.entry(resource).or_default();
                    assert_eq!(list.record_buffer_access(resource, &slots[resource], false), expected);
                    let first = retained.insert(resource, true).is_none();
                    assert_eq!(list.recording_uses.first_retain(&slots[resource]), first);
                } else {
                    writes.insert(resource, true);
                    assert!(list.record_buffer_access(resource, &slots[resource], true));
                }
                assert_eq!(list.native_buffers.iter().copied().collect::<BTreeMap<_, _>>(), writes);
            }
            list.retire_recording_uses();
            assert!(list.native_buffers.is_empty());
        }
    }

    #[test]
    fn repeated_buffer_uses_keep_one_address_until_fence_retirement() {
        let Some(host) = super::super::host() else { return };
        let align = 64 * 1024;
        let cpu = crate::pandora_unified::committed_buffer(&host.device, align, align, false, false).unwrap();
        let address = crate::pandora_unified::gpu_address(cpu as u64);
        let shadow = crate::shadow::find_native(address, 16).unwrap();
        let reserved = shadow.reserved_gpu_address().unwrap();
        let before = Arc::strong_count(reserved);
        let list = host.new_list().unwrap();
        for _ in 0..1024 {
            list.keep_unified(&shadow);
        }
        assert_eq!(list.kept_len(), 1);
        assert_eq!(Arc::strong_count(reserved), before + 1);
        list.close();
        host.execute(&[&list]);
        assert_eq!(Arc::strong_count(reserved), before + 1);
        // The synchronous execution has completed its fence. The title path
        // calls the same release hook from the detached flight at completion.
        list.release_recording_uses();
        assert_eq!(list.kept_len(), 0);
        assert_eq!(Arc::strong_count(reserved), before);
        assert!(crate::pandora_unified::release(cpu));
    }
}
