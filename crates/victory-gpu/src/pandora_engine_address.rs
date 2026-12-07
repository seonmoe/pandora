//! Mapping lifetimes shared by the engine texture and geometry publishers.
//! Both streaming windows alias the same physical pages. A mapping change
//! invalidates old storage evidence even when the title reuses the same VA.

use std::collections::BTreeMap;
use std::sync::{OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

pub(crate) const PAGE: usize = 64 << 10;

#[derive(Clone, Copy)]
struct Windows {
    cpu: u64,
    gpu: u64,
    bytes: u64,
}

static WINDOWS: OnceLock<Windows> = OnceLock::new();

pub(crate) fn windows(cpu: u64, gpu: u64, bytes: u64) {
    if bytes != 0 && cpu != 0 && gpu != 0 && cpu.abs_diff(gpu) >= bytes
        && [cpu, gpu, bytes].iter().all(|n| n.is_multiple_of(PAGE as u64))
        && cpu.max(gpu).checked_add(bytes).is_some()
    {
        let _ = WINDOWS.set(Windows { cpu, gpu, bytes });
    }
}

pub(crate) fn canonical(start: u64, end: u64) -> (u64, u64) {
    if let Some(w) = WINDOWS.get() && start >= w.gpu && end <= w.gpu + w.bytes {
        return (w.cpu + (start - w.gpu), w.cpu + (end - w.gpu));
    }
    (start, end)
}

pub(crate) fn streaming(start: u64, end: u64) -> bool {
    WINDOWS.get().is_some_and(|w| start >= w.cpu && end <= w.cpu + w.bytes)
}

pub(crate) fn streaming_pair(cpu: u64, gpu: u64, bytes: u64) -> bool {
    WINDOWS.get().is_some_and(|w| {
        let Some(offset) = cpu.checked_sub(w.cpu) else { return false };
        offset.checked_add(bytes).is_some_and(|end| end <= w.bytes)
            && w.gpu.checked_add(offset) == Some(gpu)
    })
}

pub(crate) fn mapped_pair(start: u64, end: u64) -> bool {
    let Some(w) = WINDOWS.get().filter(|_| streaming(start, end)) else { return true };
    (start & !(PAGE as u64 - 1)..end).step_by(PAGE).all(|cpu| {
        let page = crate::pandora_pagetiles::resolve(cpu);
        page.is_some() && page == crate::pandora_pagetiles::resolve(w.gpu + (cpu - w.cpu))
    })
}

/// Boundaries of constant-generation page runs. Large frees cost one entry,
/// and remapping a page leaves the adjacent pages' stamps intact.
#[derive(Default)]
pub(crate) struct Maps {
    epoch: u64,
    pages: BTreeMap<usize, u64>,
}

impl Maps {
    fn page(&self, page: usize) -> u64 {
        self.pages.range(..=page).next_back().map_or(0, |(_, &epoch)| epoch)
    }

    pub(crate) fn at(&self, address: usize) -> u64 {
        self.page(address / PAGE)
    }

    pub(crate) fn through(&self, start: usize, end: usize) -> u64 {
        let first = start / PAGE;
        let last = end.div_ceil(PAGE);
        let initial = self.page(first);
        if first + 1 >= last {
            return initial;
        }
        self.pages.range((first + 1)..last).map(|(_, &epoch)| epoch).fold(initial, u64::max)
    }

    fn change(&mut self, start: usize, end: usize) {
        let (first, last) = (start / PAGE, end.div_ceil(PAGE));
        // Preserve the stamp after the run before replacing its first key.
        // A repeated single-page map normally has both boundaries already.
        let boundary = self.pages.range(..=last).next_back();
        if boundary.is_none_or(|(&page, _)| page != last) {
            let after = boundary.map_or(0, |(_, &epoch)| epoch);
            self.pages.insert(last, after);
        }
        if first + 1 < last {
            self.pages.extract_if(first + 1..last, |_, _| true).for_each(drop);
        }
        self.pages.insert(first, self.epoch);
    }

    /// Return the exact aliases stamped in this epoch, CPU first.
    fn remap(&mut self, at: usize, end: usize, windows: Option<&Windows>) -> [Option<(usize, usize)>; 2] {
        self.epoch += 1;
        self.change(at, end);
        let Some(w) = windows else { return [None, None] };
        [(w.gpu, w.cpu), (w.cpu, w.gpu)].map(|(from, to)| {
            let start = (at as u64).max(from);
            let end = (end as u64).min(from + w.bytes);
            (start < end).then(|| {
                let other = ((to + (start - from)) as usize, (to + (end - from)) as usize);
                self.change(other.0, other.1);
                other
            })
        })
    }
}

static MAPS: RwLock<Maps> = RwLock::new(Maps { epoch: 0, pages: BTreeMap::new() });

pub(crate) fn maps() -> RwLockReadGuard<'static, Maps> {
    MAPS.read().unwrap_or_else(|e| e.into_inner())
}

fn maps_write() -> RwLockWriteGuard<'static, Maps> {
    MAPS.write().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn active() -> bool {
    crate::pandora_engine_tex::active() || crate::pandora_engine_geo::active()
}

pub(crate) fn remapped(at: usize, len: usize) {
    let end = at.saturating_add(len);
    if at == end || !active() {
        return;
    }
    let windows = WINDOWS.get();
    let (aliases, epoch) = {
        let mut maps = maps_write();
        let aliases = maps.remap(at, end, windows);
        (aliases, maps.epoch)
    };
    crate::pandora_engine_tex::remapped(at, end, epoch, aliases);
    // `pandora_engine_geo::Book` stores canonical (`w.cpu`) spans. If the remap
    // is wholly inside the aliased GPU window, only the canonical alias needs
    // to unmap `Book`.
    let purely_gpu_alias = windows.is_some_and(|w| (at as u64) >= w.gpu && (end as u64) <= w.gpu + w.bytes);
    if !purely_gpu_alias {
        crate::pandora_engine_geo::unmapping(at, end - at);
    }
    if let Some((lo, hi)) = aliases[0] {
        crate::pandora_engine_geo::unmapping(lo, hi - lo);
    }
}

#[cfg(test)]
impl Maps {
    pub(crate) fn remap_for_test(&mut self, start: usize, end: usize) {
        let _ = self.remap(start, end, None);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_remap_on_either_streaming_window_updates_both_generations() {
        let (cpu, gpu) = (4 * PAGE, 16 * PAGE);
        let windows = Windows { cpu: cpu as u64, gpu: gpu as u64, bytes: 4 * PAGE as u64 };
        let mut stamps = Maps::default();
        assert_eq!(stamps.remap(cpu, cpu + 4 * PAGE, Some(&windows)), [None, Some((gpu, gpu + 4 * PAGE))]);
        assert_eq!(stamps.at(gpu + 2 * PAGE), 1);

        // A notification can include an address outside the window. Only
        // its aliased part invalidates geometry in the canonical CPU span.
        assert_eq!(stamps.remap(gpu - PAGE, gpu + PAGE, Some(&windows)), [Some((cpu, cpu + PAGE)), None]);
        for base in [cpu, gpu] {
            assert_eq!(stamps.at(base), 2);
            assert_eq!(stamps.at(base + PAGE), 1);
            assert_eq!(stamps.through(base, base + 4 * PAGE), 2);
            assert_eq!(stamps.at(base + 4 * PAGE), 0);
        }
    }

    #[test]
    fn repeated_page_updates_preserve_neighbours_and_run_maxima() {
        let mut stamps = Maps::default();
        let mut expected = [0u64; 12];
        for (first, last) in [(2, 9), (5, 6), (5, 6), (3, 6), (6, 8), (1, 10), (1, 2), (9, 10)] {
            stamps.remap_for_test(first * PAGE + 3, last * PAGE - 1);
            expected[first..last].fill(stamps.epoch);
            for lo in 0..expected.len() {
                for hi in lo + 1..=expected.len() {
                    assert_eq!(stamps.through(lo * PAGE, hi * PAGE), *expected[lo..hi].iter().max().unwrap());
                }
            }
        }
    }
}
