//! XMem state for the title's shared graphics reservation below 4 GiB
//! when its GPU spans live in a fresh mapped heap (`VICTORY_SHARED_NATIVE`,
//! `victory_gpu::pandora_shared_native`).
//!
//! console build 1.0.2.1, `+0x1E86440`: `XMemVirtualAlloc(0, 185 MiB, 0x42000,
//! 7, PAGE_NOACCESS)`, four placeholder splits with `VirtualFree(..,
//! 0x8002)`, five placeholder replacements, one `XMemAllocatePhysicalPages`
//! for all 2960 pages, and five `XMemMapPhysicalPages`. The page list is
//! kept only for teardown (`+0x2473090`: unmap, free the pages, release).
//! The five logical spans keep their addresses and page bookkeeping. The
//! complete reservation is mapped in a native heap for GPU-resolved
//! descriptors. CPU-resolved descriptors keep the metadata prefix in RAM.

use super::*;
use windows_sys::Win32::Foundation::{ERROR_INVALID_ADDRESS, SetLastError};

/// The reservation (`+0x5C5FF00` sizes on this build): 10 MiB view pool,
/// 1 MiB tables, then 27 + 47 + 100 MiB exposed as one buffer.
use victory_gpu::pandora_shared_native::TOTAL_BYTES as TOTAL;
#[cfg(test)]
use victory_gpu::pandora_shared_native::PREFIX_BYTES;

struct Shared {
    base: usize,
    native: usize,
    native_bytes: usize,
    /// Page numbers the title mapped into the reservation, by address.
    pages: BTreeMap<usize, usize>,
}

static SHARED: Mutex<Option<Shared>> = Mutex::new(None);

fn shared() -> MutexGuard<'static, Option<Shared>> {
    SHARED.lock().unwrap_or_else(|e| e.into_inner())
}

fn invalid_address() {
    // SAFETY: sets the calling thread's error code.
    unsafe { SetLastError(ERROR_INVALID_ADDRESS) };
}

/// Where `[at, at + len)` lies: wholly in the native span (`Some(true)`),
/// partly (`Some(false)`), or outside it (`None`).
fn in_shared(s: &Shared, at: usize, len: usize) -> Option<bool> {
    let end = at.saturating_add(len.max(1));
    let tail = s.base + TOTAL;
    let start = s.native;
    if end <= start || at >= tail {
        return None;
    }
    Some(at >= start && end <= tail)
}

/// The title's 32-bit shared reservation, natively backed when possible.
pub(super) fn reserve(size: usize, kind: u32, flags: u64, protect: u32) -> Option<usize> {
    if kind != MEM_RESERVE | MEM_RESERVE_PLACEHOLDER || flags != 7 || protect != PAGE_NOACCESS
        || !victory_gpu::pandora_shared_native::enabled()
    {
        return None;
    }
    if size != TOTAL {
        tracing::info!(size, expected = TOTAL, "shared buffer of another layout stays on the RAM path");
        return None;
    }
    let mut held = shared();
    if held.is_some() {
        return None;
    }
    let (base, native, native_bytes) = victory_gpu::pandora_shared_native::allocate(u32::MAX as usize)?;
    let s = Shared { base, native, native_bytes, pages: BTreeMap::new() };
    *held = Some(s);
    drop(held);
    if native > base {
        victory_gpu::title_placeholder_reserved(base, native - base);
    }
    victory_gpu::title_memory_allocated(native, native_bytes);
    Some(base)
}

/// The title's `VirtualFree` inside the reservation.
pub(super) fn free(at: usize, size: usize, kind: u32) -> Option<BOOL> {
    let mut held = shared();
    let s = held.as_mut()?;
    let whole = in_shared(s, at, size);
    if whole.is_none() && at >= s.base
        && kind == MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER && at.checked_add(size) == Some(s.native)
    {
        // The native heap already split off this RAM placeholder.
        let mut info = MEMORY_BASIC_INFORMATION::default();
        // SAFETY: queries the address without dereferencing it.
        let read = unsafe { VirtualQuery(at as *const c_void, &mut info, size_of_val(&info)) };
        if read != 0 && info.BaseAddress as usize == at && info.RegionSize == size && info.State == MEM_RESERVE {
            return Some(1);
        }
    }
    if !whole? {
        invalid_address();
        return Some(0);
    }
    match kind {
        // Splitting the reservation into the title's logical placeholders.
        k if k == MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER && size != 0 => Some(1),
        MEM_RELEASE if size == 0 => {
            if at == s.native {
                let (native, bytes) = (s.native, s.native_bytes);
                *held = None;
                drop(held);
                victory_gpu::title_memory_freed(native, bytes);
                victory_gpu::pandora_shared_native::release(native);
            }
            Some(1)
        }
        _ => {
            invalid_address();
            Some(0)
        }
    }
}

/// `XMemVirtualAlloc` / `VirtualAlloc` at an address in the reservation:
/// replacing the title's placeholders, or committing. The mapping is
/// committed and was cleared when it was made.
pub(super) fn replace(at: usize, size: usize, kind: u32, asked: u32) -> Option<*mut c_void> {
    let held = shared();
    let s = held.as_ref()?;
    let whole = in_shared(s, at, size)?;
    drop(held);
    if !whole || kind & (MEM_RESERVE | MEM_COMMIT) == 0 {
        invalid_address();
        return Some(std::ptr::null_mut());
    }
    note_gpu_protection(at, size, asked);
    Some(at as *mut c_void)
}

/// `XMemMapPhysicalPages` into the reservation: record (or forget) the page
/// numbers. Unknown numbers fail as on the RAM path, changing nothing.
pub(super) fn map(base: usize, n: usize, pages: Option<&[usize]>) -> Option<*mut c_void> {
    let mut held = shared();
    let s = held.as_mut()?;
    let len = n.checked_mul(PAGE)?;
    if !in_shared(s, base, len)? || !base.is_multiple_of(PAGE) {
        return Some(std::ptr::null_mut());
    }
    match pages {
        Some(pages) => {
            let table = page_table();
            if let Some(page) = pages.iter().find(|page| !table.pages.contains_key(page)) {
                tracing::warn!(page, "XMemMapPhysicalPages: unknown page, nothing changed");
                return Some(std::ptr::null_mut());
            }
            drop(table);
            for (i, &page) in pages.iter().enumerate() {
                s.pages.insert(base + i * PAGE, page);
            }
        }
        None => {
            let gone: Vec<usize> = s.pages.range(base..base + len).map(|(&at, _)| at).collect();
            for at in gone {
                s.pages.remove(&at);
            }
        }
    }
    Some(base as *mut c_void)
}

/// `VirtualProtect` in the reservation: the title's graphics protection is
/// noted; the mapping keeps its CPU access.
pub(super) fn protect(at: usize, size: usize, protect: u32, old: *mut u32) -> Option<BOOL> {
    let held = shared();
    let s = held.as_ref()?;
    let whole = in_shared(s, at, size)?;
    drop(held);
    if !whole || old.is_null() {
        invalid_address();
        return Some(0);
    }
    note_gpu_protection(at, size, protect);
    // SAFETY: the title passes a writable result as required by VirtualProtect.
    unsafe { old.write(PAGE_READWRITE) };
    Some(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The tests share [`SHARED`].
    fn turn() -> MutexGuard<'static, ()> {
        static TURN: Mutex<()> = Mutex::new(());
        TURN.lock().unwrap_or_else(|e| e.into_inner())
    }

    fn sample(base: usize) -> Shared {
        Shared { base, native: base, native_bytes: TOTAL, pages: BTreeMap::new() }
    }

    #[test]
    fn shared_native_span_classifies_title_ranges() {
        let s = sample(0x4000_0000);
        assert_eq!(in_shared(&s, s.base, TOTAL), Some(true));
        assert_eq!(in_shared(&s, s.base - PAGE, 2 * PAGE), Some(false));
        assert_eq!(in_shared(&s, s.base + TOTAL - PAGE, 2 * PAGE), Some(false));
        assert_eq!(in_shared(&s, s.base + TOTAL, PAGE), None);
        assert_eq!(in_shared(&s, s.base + PREFIX_BYTES + 27 * MIB, 0), Some(true));
    }

    /// The title's whole sequence on the native span (`+0x1E86440`, then the
    /// teardown `+0x2473090`) succeeds across the five logical spans.
    #[test]
    fn shared_native_title_sequence_succeeds_on_the_logical_span() {
        let _turn = turn();
        // SAFETY: a fresh placeholder reservation for the test, released below.
        let base = unsafe {
            VirtualAlloc2(GetCurrentProcess(), std::ptr::null(), TOTAL, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER,
                PAGE_NOACCESS, std::ptr::null_mut(), 0)
        } as usize;
        assert_ne!(base, 0);
        let native = base + PREFIX_BYTES;
        *shared() = Some(sample(base));
        assert_eq!(free(base, 10 * MIB, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), Some(1));
        assert_eq!(free(base + 10 * MIB, MIB, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), Some(1));
        assert_eq!(free(native, 27 * MIB, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), Some(1));
        assert_eq!(free(native + 27 * MIB, 47 * MIB, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), Some(1));
        // A split across the boundary is refused.
        assert_eq!(free(base - PAGE, 2 * PAGE, MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER), Some(0));
        // Replacements with the title's kind 0x20406000.
        let kind = PAGES_64K | MEM_REPLACE_PLACEHOLDER | MEM_RESERVE;
        assert_eq!(replace(native, 27 * MIB, kind & !(PAGES_2M | PAGES_64K_BIT), 0x8404), Some(native as *mut c_void));
        assert_eq!(replace(base, 10 * MIB, kind, 0x1004), Some(base as *mut c_void));
        assert_eq!(replace(base - PAGE, 2 * PAGE, kind, 0x2404), Some(std::ptr::null_mut()));
        // Pages: all known numbers succeed, an unknown one changes nothing.
        let mut count = 3;
        let mut numbers = [0usize; 3];
        assert_ne!(XMemAllocatePhysicalPages(0, &mut count, numbers.as_mut_ptr()), 0);
        assert_eq!(map(native, 3, Some(&numbers)), Some(native as *mut c_void));
        assert_eq!(map(native + 3 * PAGE, 1, Some(&[usize::MAX & !0xf])), Some(std::ptr::null_mut()));
        assert_eq!(shared().as_ref().unwrap().pages.len(), 3);
        assert_eq!(map(base, 1, Some(&numbers[..1])), Some(base as *mut c_void));
        let mut old = 0;
        assert_eq!(protect(native, PAGE, PAGE_READWRITE, &mut old), Some(1));
        assert_eq!(old, PAGE_READWRITE);
        // Teardown: unmap, free the pages, release the span starts.
        assert_eq!(map(native, 3, None), Some(native as *mut c_void));
        assert_eq!(map(base, 1, None), Some(base as *mut c_void));
        assert!(shared().as_ref().unwrap().pages.is_empty());
        assert_ne!(XMemFreePhysicalPages(3, numbers.as_ptr()), 0);
        assert_eq!(free(native + 27 * MIB, 0, MEM_RELEASE), Some(1));
        assert!(shared().is_some());
        for offset in [PREFIX_BYTES, 10 * MIB, TOTAL - 100 * MIB] {
            assert_eq!(free(base + offset, 0, MEM_RELEASE), Some(1));
        }
        assert_eq!(free(base, 0, MEM_RELEASE), Some(1));
        assert!(shared().is_none());
        // SAFETY: the test's placeholders.
        unsafe {
            VirtualFree(base as *mut c_void, 0, MEM_RELEASE);
        }
    }

    /// `+0x1E86440` and `+0x2473090` through the HLE entry points, on the
    /// RAM path or (with `VICTORY_NATIVE=1` on a capable device) natively:
    /// every call succeeds and the 27 MiB ring is directly backed below 4 GiB.
    #[test]
    #[ignore = "maps 185 MiB of physical pages; timing tests of remapping in the same process wait for it"]
    fn shared_native_title_sequence_through_xmem() {
        let _turn = turn();
        let flags = 7;
        let base = XMemVirtualAlloc(std::ptr::null_mut(), TOTAL, MEM_RESERVE | MEM_RESERVE_PLACEHOLDER, flags,
            PAGE_NOACCESS) as usize;
        assert_ne!(base, 0);
        assert!(base + TOTAL - 1 <= u32::MAX as usize);
        let native = victory_gpu::pandora_unified::cpu_span(base + PREFIX_BYTES).is_some();
        if victory_gpu::pandora_shared_native::enabled() && victory_gpu::pandora_shared_native::bytes() != 0 {
            assert!(native);
        }
        eprintln!("shared reservation at {base:#x}, {}", if native { "native" } else { "RAM" });
        let spans = [10 * MIB, MIB, 27 * MIB, 47 * MIB, 100 * MIB];
        let starts: Vec<usize> = spans.iter().scan(base, |at, &len| { let s = *at; *at += len; Some(s) }).collect();
        for i in 0..4 {
            assert_ne!(title_virtual_free(starts[i] as *mut c_void, spans[i], MEM_RELEASE | MEM_PRESERVE_PLACEHOLDER),
                0, "split {i}");
        }
        let protects = [0x1004, 0x1404, 0x8404, 0x2404, 0x2004];
        for i in 0..5 {
            let got = XMemVirtualAlloc(starts[i] as *mut c_void, spans[i], 0x2040_6000, 0x27, protects[i]);
            assert_eq!(got as usize, starts[i], "replace {i}");
        }
        let mut count = TOTAL / PAGE;
        let mut pages = vec![0usize; count];
        assert_ne!(XMemAllocatePhysicalPages(640, &mut count, pages.as_mut_ptr()), 0);
        assert_eq!(count, TOTAL / PAGE);
        // The title's order: 47, 100, 10, 1, 27 MiB.
        let mut next = 0;
        for i in [3, 4, 0, 1, 2] {
            let n = spans[i] / PAGE;
            let got = XMemMapPhysicalPages(starts[i] as *mut c_void, n, pages[next..].as_ptr());
            assert_eq!(got as usize, starts[i], "map {i}");
            next += n;
        }
        // CPU stores through the title's pointers on both sides of the boundary.
        for (at, value) in [(starts[1] + MIB - 8, 0x1111_u64), (starts[2], 0x2222), (base + TOTAL - 8, 0x3333)] {
            // SAFETY: mapped title memory.
            unsafe { (at as *mut u64).write_volatile(value) };
            // SAFETY: as above.
            assert_eq!(unsafe { (at as *const u64).read_volatile() }, value);
        }
        // Teardown.
        assert_eq!(XMemMapPhysicalPages(starts[4] as *mut c_void, spans[4] / PAGE, std::ptr::null()) as usize, starts[4]);
        assert_eq!(XMemMapPhysicalPages(starts[3] as *mut c_void, spans[3] / PAGE, std::ptr::null()) as usize, starts[3]);
        assert_eq!(XMemMapPhysicalPages(starts[2] as *mut c_void, spans[2] / PAGE, std::ptr::null()) as usize, starts[2]);
        assert_eq!(XMemMapPhysicalPages(base as *mut c_void, 11 * MIB / PAGE, std::ptr::null()) as usize, base);
        assert_ne!(XMemFreePhysicalPages(count, pages.as_ptr()), 0);
        for i in [4, 3, 2, 0] {
            assert_ne!(title_virtual_free(starts[i] as *mut c_void, 0, MEM_RELEASE), 0, "release {i}");
        }
        title_virtual_free(starts[1] as *mut c_void, 0, MEM_RELEASE);
        if native {
            assert!(victory_gpu::pandora_unified::cpu_span(starts[2]).is_none());
            assert!(shared().is_none());
        }
    }
}
