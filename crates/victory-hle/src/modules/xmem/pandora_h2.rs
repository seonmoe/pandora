//! XMem state for H2's persistently mapped GPU_UPLOAD buffer. N99-UD
//! opened H2 with reserve and commit together. A later commit on that
//! reservation must still return the supplied address, as it does for RAM.
//! Keep the driver mapping intact and answer title VM calls from the
//! logical page state. Windows page faults and GPU residency still follow
//! the underlying mapping.

use super::*;
use std::ops::Bound::{Excluded, Unbounded};
use windows_sys::Win32::Foundation::{ERROR_INVALID_ADDRESS, ERROR_INVALID_PARAMETER, SetLastError};

static ALLOCATIONS: Mutex<BTreeMap<usize, Allocation>> = Mutex::new(BTreeMap::new());

struct Allocation {
    end: usize,
    allocation_protect: u32,
    // Each entry starts a run. A protection of 0 denotes reserved pages.
    pages: BTreeMap<usize, u32>,
    #[cfg(test)]
    synthetic: bool,
}

impl Allocation {
    fn release(&self, at: usize) -> bool {
        #[cfg(test)]
        if self.synthetic {
            victory_gpu::title_memory_freed(at, self.end - at);
            // SAFETY: this is the base of the test's whole RAM reservation.
            return unsafe { VirtualFree(at as *mut c_void, 0, MEM_RELEASE) != 0 };
        }
        victory_gpu::pandora_unified::release(at)
    }

    fn protection(&self, at: usize) -> u32 {
        self.pages.range(..=at).next_back().map_or(0, |(_, &protect)| protect)
    }

    fn modify(&mut self, start: usize, end: usize, protect: u32) {
        let before = self.pages.range(..start).next_back().map(|(_, &p)| p);
        let after = self.protection(end);
        let replaced: Vec<_> = self.pages.range(start..end).map(|(&at, _)| at).collect();
        for at in replaced {
            self.pages.remove(&at);
        }
        if before != Some(protect) {
            self.pages.insert(start, protect);
        }
        if end < self.end {
            if after == protect {
                self.pages.remove(&end);
            } else {
                self.pages.insert(end, after);
            }
        }
    }

    fn zero_reserved(&self, start: usize, end: usize) {
        let mut at = start;
        let mut protection = self.protection(start);
        let mut cleared = false;
        for (next, next_protection) in self.pages.range((Excluded(start), Excluded(end)))
            .map(|(&at, &p)| (at, p)).chain([(end, 0)])
        {
            if protection == 0 {
                // SAFETY: only previously reserved pages inside H2 are
                // cleared. The persistent mapping covers them, and the title
                // owns their reuse just as on the RAM commit path.
                unsafe { std::ptr::write_bytes(at as *mut u8, 0, next - at) };
                cleared = true;
            }
            at = next;
            protection = next_protection;
        }
        if cleared {
            // SAFETY: SFENCE is available on x86-64. Publish WC stores before
            // handing the newly committed pages back to the title.
            unsafe { std::arch::x86_64::_mm_sfence() };
        }
    }

    fn range(&self, base: usize, at: usize, size: usize) -> Option<(usize, usize)> {
        let (start, len) = page_aligned_range(at, size)?;
        let end = start + len;
        (start >= base && end <= self.end).then_some((start, end))
    }
}

pub(super) fn allocate(size: usize, low: usize, high: usize, align: usize, kind: u32, protect: u32) -> Option<usize> {
    let mut all = ALLOCATIONS.lock().unwrap_or_else(|e| e.into_inner());
    let at = victory_gpu::pandora_unified::allocate(size, low, high, align)?;
    insert(&mut all, at, size, kind, protect, false);
    Some(at)
}

pub(super) fn allocate_graphics_pool(
    size: usize, low: usize, high: usize, align: usize, kind: u32, protect: u32, cached: bool,
) -> Option<usize> {
    let mut all = ALLOCATIONS.lock().unwrap_or_else(|e| e.into_inner());
    let at = victory_gpu::pandora_unified::allocate_graphics_pool(size, low, high, align, cached)?;
    insert(&mut all, at, size, kind, protect, false);
    Some(at)
}

fn insert(all: &mut BTreeMap<usize, Allocation>, at: usize, size: usize, kind: u32, protect: u32, _synthetic: bool) {
    let allocation_protect = protect & HOST_PROTECTION;
    let committed = kind & MEM_COMMIT != 0;
    all.insert(at, Allocation {
        end: at + size.next_multiple_of(HOST_PAGE),
        allocation_protect,
        pages: BTreeMap::from([(at, if committed { allocation_protect } else { 0 })]),
        #[cfg(test)]
        synthetic: _synthetic,
    });
    if committed {
        charge_commit(&mut virtual_commit(), at, at, size);
        victory_gpu::title_memory_allocated(at, size);
        note_gpu_protection(at, size, protect);
    }
}

// A partial overlap must be refused as one operation, including calls
// that touch the GPU alias or the backing's rounded-up tail.
fn intercept<T>(at: usize, size: usize, failure: T,
    run: impl FnOnce(usize, &mut Allocation) -> T) -> Option<T>
{
    if at == 0 || !enabled() {
        return None;
    }
    let mut all = ALLOCATIONS.lock().unwrap_or_else(|e| e.into_inner());
    let end = at.saturating_add(size.max(1));
    if let Some((&base, allocation)) = all.range_mut(..end).next_back()
        && at < allocation.end
    {
        return Some(run(base, allocation));
    }
    victory_gpu::pandora_unified::overlaps(at, size).then(|| {
        invalid_address();
        failure
    })
}

fn enabled() -> bool {
    cfg!(test) || victory_gpu::pandora_unified::enabled()
}

fn invalid_address() {
    // SAFETY: sets the calling thread's error code.
    unsafe { SetLastError(ERROR_INVALID_ADDRESS) };
}

fn valid_protection(protect: u32) -> bool {
    use windows_sys::Win32::System::Memory::{PAGE_GUARD, PAGE_NOCACHE, PAGE_WRITECOMBINE};
    let modifiers = protect & (PAGE_GUARD | PAGE_NOCACHE | PAGE_WRITECOMBINE);
    let access = protect ^ modifiers;
    let valid = access <= 0x80 && access.is_power_of_two() && modifiers.count_ones() <= 1
        && (access != PAGE_NOACCESS || modifiers == 0);
    if !valid {
        // SAFETY: sets the calling thread's error code.
        unsafe { SetLastError(ERROR_INVALID_PARAMETER) };
    }
    valid
}

pub(super) fn commit(at: usize, size: usize, kind: u32, protect: u32, asked: u32) -> Option<*mut c_void> {
    intercept(at, size, std::ptr::null_mut(), |base, allocation| {
        let Some((start, end)) = allocation.range(base, at, size).filter(|_| kind == MEM_COMMIT) else {
            invalid_address();
            return std::ptr::null_mut();
        };
        if !valid_protection(protect) {
            return std::ptr::null_mut();
        }
        allocation.zero_reserved(start, end);
        allocation.modify(start, end, protect);
        charge_commit(&mut virtual_commit(), base, start, end - start);
        victory_gpu::title_memory_allocated(start, end - start);
        note_gpu_protection(start, end - start, asked);
        start as *mut c_void
    })
}

pub(super) fn free(at: usize, size: usize, kind: u32) -> Option<BOOL> {
    if !enabled() {
        return None;
    }
    if kind == MEM_RELEASE && size == 0 {
        let mut all = ALLOCATIONS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(allocation) = all.get(&at) {
            let released = allocation.release(at);
            if released {
                uncharge_commit(&mut virtual_commit(), at, at, 0);
                all.remove(&at);
            }
            return Some(released.into());
        }
    }
    intercept(at, size, 0, |base, allocation| {
        let range = if at == base && size == 0 {
            Some((base, allocation.end))
        } else {
            allocation.range(base, at, size)
        };
        let Some((start, end)) = range.filter(|_| kind == MEM_DECOMMIT) else {
            invalid_address();
            return 0;
        };
        allocation.modify(start, end, 0);
        uncharge_commit(&mut virtual_commit(), base, start, end - start);
        victory_gpu::title_memory_freed(start, end - start);
        1
    })
}

pub(super) fn protect(at: usize, size: usize, protect: u32, old: *mut u32) -> Option<BOOL> {
    intercept(at, size, 0, |base, allocation| {
        let Some((start, end)) = allocation.range(base, at, size) else {
            invalid_address();
            return 0;
        };
        if old.is_null() || !valid_protection(protect) {
            // SAFETY: sets the calling thread's error code.
            unsafe { SetLastError(ERROR_INVALID_PARAMETER) };
            return 0;
        }
        let previous = allocation.protection(start);
        if previous == 0 || allocation.pages.range(start..end).any(|(_, &p)| p == 0) {
            invalid_address();
            return 0;
        }
        allocation.modify(start, end, protect);
        note_gpu_protection(start, end - start, protect);
        // SAFETY: the title passes a writable result as required by VirtualProtect.
        unsafe { old.write(previous) };
        1
    })
}

pub(super) fn query(at: usize) -> Option<MEMORY_BASIC_INFORMATION> {
    if !enabled() {
        return None;
    }
    let all = ALLOCATIONS.lock().unwrap_or_else(|e| e.into_inner());
    let (&base, allocation) = all.range(..=at).next_back()?;
    if at >= allocation.end {
        return None;
    }
    let page = at & !(HOST_PAGE - 1);
    let protect = allocation.protection(page);
    let end = allocation.pages.range((Excluded(page), Unbounded))
        .next().map_or(allocation.end, |(&next, _)| next);
    Some(MEMORY_BASIC_INFORMATION {
        BaseAddress: page as *mut c_void,
        AllocationBase: base as *mut c_void,
        AllocationProtect: allocation.allocation_protect,
        RegionSize: end - page,
        State: if protect == 0 { MEM_RESERVE } else { MEM_COMMIT },
        Protect: protect,
        Type: MEM_PRIVATE,
        ..Default::default()
    })
}

#[cfg(test)]
pub(super) fn attach_synthetic(at: usize, size: usize, kind: u32, protect: u32) {
    insert(&mut ALLOCATIONS.lock().unwrap_or_else(|e| e.into_inner()), at, size, kind, protect, true);
}
