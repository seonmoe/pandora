//! Compare geometry against the same byte range in the recovered old path.
//! Page windows are read back alongside the device-local copy after the
//! pool prelude, before the consuming draw.

pub(super) const UNREADABLE: usize = 4;
pub(super) const WAITS: usize = 5;
pub(super) const ASSET: usize = 14;
pub(super) const READY: usize = 15;
pub(super) const ASSET_INPUT: usize = 16;

#[cfg(not(feature = "diagnostics"))]
#[inline(always)]
pub(super) fn add(_: usize, _: u64) {}

#[cfg(feature = "diagnostics")]
mod enabled {
    use super::super::{Generation, Span};
    use crate::{host::HostList, shadow::Shadow};
    use std::cell::Cell;
    use std::collections::{BTreeMap, HashSet};
    use std::sync::{Arc, LazyLock, Mutex};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use windows::Win32::Graphics::Direct3D12::*;

    const FALLBACK_BYTES: usize = 6;
    const FALLBACK_DRAWS: usize = 7;
    const SRV_FALLBACK: usize = 8;
    const RECORD_VIEWS: usize = 9;
    const RECORD_BYTES: usize = 10;
    const STREAMING_IA: usize = 11;
    const STORED_IA: usize = 12;
    const DYNAMIC_IA: usize = 13;

    static COUNTS: [AtomicU64; 17] = [const { AtomicU64::new(0) }; 17];
    static LEGACY: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static WINDOWS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    pub(crate) enum Legacy {
        Untyped,
        PublicationOrRange,
        Dynamic,
        ViewShapeOrSlot,
    }

    pub(crate) fn legacy(cohort: Legacy, bytes: u64) {
        LEGACY[cohort as usize].fetch_add(bytes, Relaxed);
    }

    pub(crate) fn window(bytes: u64, root: bool, published: bool) {
        WINDOWS[usize::from(root)].fetch_add(bytes, Relaxed);
        if published {
            WINDOWS[2].fetch_add(bytes, Relaxed);
        }
    }
    static SAMPLED: LazyLock<Mutex<(u64, HashSet<(u64, u64, u64)>)>> =
        LazyLock::new(|| Mutex::new((0, HashSet::new())));
    // At most eight page-window pairs per frame. Count an unreadable or
    // deferred range outside the mismatch denominator.
    static PBUF: Mutex<BTreeMap<u64, [u64; 3]>> = Mutex::new(BTreeMap::new());

    thread_local! {
        static FALLBACK: Cell<bool> = const { Cell::new(false) };
    }

    pub(crate) fn checking() -> bool {
        crate::asked_for!("VICTORY_ENGINE_GEOMETRY_CHECK")
    }

    pub(crate) fn add(index: usize, n: u64) {
        if checking() {
            COUNTS[index].fetch_add(n, Relaxed);
        }
    }

    pub(in crate::pandora_engine_geo) fn compare(list: &HostList, generation: &Arc<Generation>, span: Span, original: u64) {
        if !checking() {
            return;
        }
        let frame = crate::frame::current();
        {
            let mut sampled = SAMPLED.lock().unwrap_or_else(|e| e.into_inner());
            if sampled.0 != frame {
                sampled.0 = frame;
                sampled.1.clear();
            }
            if sampled.1.len() >= 8 || !sampled.1.insert((generation.ticket, span.start, span.end)) {
                return;
            }
        }
        if crate::pandora_pagebuf::enabled()
            && let Some(shadow) = crate::shadow::find_any(original, span.bytes()).filter(|s| s.pool_window())
            && shadow.left(original) >= span.bytes()
        {
            shadow.refresh(list, original, span.bytes());
            list.check_geometry(Comparison {
                generation: generation.clone(), old: shadow, original, span, frame, result: None,
            });
        } else {
            PBUF.lock().unwrap_or_else(|e| e.into_inner()).entry(frame).or_default()[2] += span.bytes();
        }
    }

    pub(crate) struct Comparison {
        generation: Arc<Generation>,
        old: Arc<Shadow>,
        original: u64,
        span: Span,
        frame: u64,
        result: Option<ID3D12Resource>,
    }

    impl Comparison {
        pub(crate) fn record(&mut self, list: &ID3D12GraphicsCommandList) {
            let Some(host) = crate::host::host() else { return };
            let bytes = self.span.bytes();
            let Some(result) = host.read_back_buffer(bytes * 2) else { return };
            let old = &self.old.buffer;
            let new = &self.generation.allocation;
            let state = |buffer, before, after| crate::host::transition(buffer, before, after);
            let common = D3D12_RESOURCE_STATE_COMMON;
            let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
            // SAFETY: this prelude runs after the old window's tile mapping
            // and copies. Both ranges are retained through the flight fence.
            unsafe {
                crate::barstat::rb(list, &[state(old, common, copy), state(&new.block.value.resource, common, copy)]);
                gpu_command!(list, Copy, CopyBufferRegion(&result, 0, old, self.old.offset(self.original), bytes));
                gpu_command!(list, Copy, CopyBufferRegion(&result, bytes, &new.block.value.resource,
                    new.offset + (self.span.start - self.generation.span.start), bytes));
                crate::barstat::rb(list, &[state(old, copy, common), state(&new.block.value.resource, copy, common)]);
            }
            self.result = Some(result);
        }

        /// Called with the prelude's other readbacks after its flight fence.
        pub(crate) fn complete(&self) {
            let mut counts = PBUF.lock().unwrap_or_else(|e| e.into_inner());
            let frame = counts.entry(self.frame).or_default();
            let bytes = self.span.bytes() as usize;
            let Some(result) = &self.result else {
                frame[2] += bytes as u64;
                return;
            };
            let mut data = std::ptr::null_mut();
            // SAFETY: the flight has retired and this readback has 2 * bytes.
            if unsafe { result.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
                frame[2] += bytes as u64;
                return;
            }
            // SAFETY: the whole readback is mapped for this thread.
            let (old, new) = unsafe { std::slice::from_raw_parts(data.cast::<u8>(), bytes * 2) }.split_at(bytes);
            let different = old.iter().zip(new).filter(|(old, new)| old != new).count() as u64;
            // SAFETY: the readback mapped above, with no CPU writes.
            unsafe { result.Unmap(0, Some(&D3D12_RANGE::default())) };
            frame[0] += bytes as u64 - different;
            frame[1] += different;
        }
    }

    pub(crate) fn miss(bytes: u64, streaming: bool, stored: bool, eligible: bool) {
        if checking() {
            FALLBACK.set(true);
            add(FALLBACK_BYTES, bytes);
            if streaming {
                add(STREAMING_IA, bytes);
            }
            if stored {
                add(STORED_IA, bytes);
            }
            if !eligible {
                add(DYNAMIC_IA, bytes);
            }
        }
    }

    pub(crate) fn recorded_view(bytes: u64) {
        add(RECORD_VIEWS, 1);
        add(RECORD_BYTES, bytes);
    }

    pub(crate) fn srv_fallback(bytes: u64) {
        add(SRV_FALLBACK, bytes);
    }

    pub(crate) fn finish_draw() {
        if FALLBACK.replace(false) {
            add(FALLBACK_DRAWS, 1);
        }
    }

    pub(crate) fn frame(frame: u64) {
        if !super::super::active() {
            return;
        }
        let [untyped_bytes, publication_or_range_bytes, dynamic_bytes, view_shape_or_slot_bytes] =
            LEGACY.each_ref().map(|count| count.swap(0, Relaxed));
        if untyped_bytes + publication_or_range_bytes + dynamic_bytes + view_shape_or_slot_bytes != 0 {
            tracing::info!(frame, untyped_bytes, publication_or_range_bytes, dynamic_bytes, view_shape_or_slot_bytes,
                "phase 1 streaming SRV coverage");
        }
        let [bounded_bytes, root_bytes, contained_in_published_bytes] = WINDOWS.each_ref().map(|n| n.swap(0, Relaxed));
        if bounded_bytes + root_bytes != 0 {
            tracing::info!(frame, bounded_bytes, root_bytes, contained_in_published_bytes,
                "phase 1 legacy streaming window requests");
        }
        if !checking() {
            return;
        }
        let [created, storage, unlocked, copied, unreadable, waits, fallback, draws, srvs,
            record_views, record_bytes, streaming_ia, stored_ia, dynamic_ia, asset, ready, asset_input] =
            COUNTS.each_ref().map(|count| count.swap(0, Relaxed));
        tracing::info!(
            frame, created_bytes = created, storage_bytes = storage, unlock_bytes = unlocked, copy_bytes = copied,
            unreadable_uploads = unreadable, first_use_waits = waits, uncovered_ia_bytes = fallback,
            draws_with_uncovered_ia = draws, fixed_srv_fallback_bytes = srvs,
            engine_record_views = record_views, engine_record_bytes = record_bytes,
            uncovered_streaming_ia_bytes = streaming_ia, uncovered_stored_ia_bytes = stored_ia,
            uncovered_dynamic_ia_bytes = dynamic_ia,
            asset_writeback_bytes = asset, late_view_bytes = ready, asset_writeback_input_bytes = asset_input,
            "engine geometry"
        );
        let results = std::mem::take(&mut *PBUF.lock().unwrap_or_else(|e| e.into_inner()));
        for (sample_frame, [same, different, unavailable]) in results {
            tracing::info!(sample_frame, matching_bytes = same, differing_bytes = different, unavailable_bytes = unavailable,
                "engine geometry versus page windows");
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(super) use enabled::{Legacy, add, checking, compare, legacy, miss, recorded_view, srv_fallback, window};
#[cfg(feature = "diagnostics")]
pub(crate) use enabled::{Comparison, finish_draw, frame};
