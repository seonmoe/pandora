//! Correlate texture descriptor state with the existing shader sample bits.
//! A bit covers a readback interval. Count a definite read only when the
//! state held throughout it. A transition inside it is counted separately.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, Weak};

pub(crate) enum State {
    Image,
    Null,
    RetiredNull,
    Unfilled(Weak<crate::resource::HostTexture>),
    CopyFence(u64),
}

#[derive(Default)]
struct Audit {
    heaps: HashMap<u64, HashMap<u32, (u64, State)>>,
    last_frame: u64,
}

static AUDIT: std::sync::LazyLock<Mutex<Audit>> = std::sync::LazyLock::new(Default::default);
static COUNTS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];

pub(crate) fn active() -> bool {
    crate::asked_for!("VICTORY_TEXTURE_AUDIT")
}

pub(crate) fn written(heap: u64, slot: u32, state: State) {
    if !active() {
        return;
    }
    let mut audit = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
    let frame = crate::frame::current();
    if matches!(state, State::Image) {
        if let Some(slots) = audit.heaps.get_mut(&heap) {
            slots.remove(&slot);
        }
    } else {
        use std::collections::hash_map::Entry;
        match audit.heaps.entry(heap).or_default().entry(slot) {
            Entry::Occupied(mut entry) => {
                if std::mem::discriminant(&entry.get().1) != std::mem::discriminant(&state)
                    || matches!(state, State::Unfilled(_) | State::CopyFence(_))
                {
                    entry.insert((frame, state));
                }
            }
            Entry::Vacant(entry) => { entry.insert((frame, state)); }
        }
    }
}

pub(crate) fn bound(heap: u64, slot: u32) {
    if active()
        && AUDIT.lock().unwrap_or_else(|e| e.into_inner()).heaps.get(&heap)
            .and_then(|slots| slots.get(&slot))
            .is_some_and(|(_, state)| matches!(state, State::Null | State::RetiredNull))
    {
        COUNTS[0].fetch_add(1, Relaxed);
    }
}

pub(crate) struct Readback {
    audit: MutexGuard<'static, Audit>,
    heap: u64,
    first: u64,
    end: u64,
    copy_done: u64,
}

pub(crate) fn readback(end: u64) -> Option<Readback> {
    if !active() {
        return None;
    }
    let heap = if crate::pandora_gpu_desc::active() {
        crate::pandora_gpu_desc::bindless_host()?.id()
    } else {
        crate::descriptor::with_view_heap(crate::descriptor::host::HostHeap::id)?
    };
    let copy_done = crate::pandora_engine_upload::completed_texture_ticket();
    let mut audit = AUDIT.lock().unwrap_or_else(|e| e.into_inner());
    let first = std::mem::replace(&mut audit.last_frame, end);
    COUNTS[6].fetch_add(1, Relaxed);
    Some(Readback { audit, heap, first, end, copy_done })
}

impl Readback {
    pub(crate) fn sampled(&self, slot: u32) {
        let Some((changed, state)) = self.audit.heaps.get(&self.heap).and_then(|slots| slots.get(&slot)) else {
            return;
        };
        if let State::Unfilled(copy) = state
            && !copy.upgrade().is_some_and(|copy| copy.waiting_for_initial_fill())
        {
            return;
        }
        if let State::CopyFence(ticket) = state
            && *ticket <= self.copy_done
        {
            return;
        }
        let counter = if *changed < self.first {
            match state {
                State::Null => 1,
                State::RetiredNull => 2,
                State::Unfilled(_) => 3,
                State::CopyFence(_) => 7,
                State::Image => return,
            }
        } else if *changed <= self.end {
            4
        } else {
            return;
        };
        COUNTS[counter].fetch_add(1, Relaxed);
    }
}

pub(crate) fn flip_changed_image() {
    if active() {
        COUNTS[5].fetch_add(1, Relaxed);
    }
}

pub(crate) fn staging_write(reader: u64, memory: usize, bytes: usize, gpu_detile: bool) {
    if reader == 0 || !active() {
        return;
    }
    let (submission, completed) = crate::host::submissions();
    if reader > completed {
        COUNTS[8].fetch_add(1, Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        let seen = LOGGED.fetch_add(1, Relaxed);
        if seen < 16 {
            tracing::info!(frame = crate::frame::current(), reader, submission, completed,
                memory = format_args!("{memory:#x}"), bytes, gpu_detile, "texture staging rewritten before reader completion");
        }
    }
}

pub(crate) fn view_before_initialization(slot: u32, key: u64, view: &crate::descriptor::View) {
    COUNTS[9].fetch_add(1, Relaxed);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Relaxed) < 16 {
        tracing::info!(frame = crate::frame::current(), slot, key, ?view,
            "bindless record resolved before its slot initialization finished");
    }
}

pub(crate) fn geometry_write_declared() {
    COUNTS[10].fetch_add(1, Relaxed);
}

pub(crate) fn retired_engine_publication() {
    if active() {
        COUNTS[14].fetch_add(1, Relaxed);
    }
}

pub(crate) fn geometry_read(submission: u64, start: u64, bytes: u64, ticket: u64, declared: u64) {
    COUNTS[11].fetch_add(1, Relaxed);
    if declared != 0 {
        COUNTS[12].fetch_add(1, Relaxed);
        static LOGGED: AtomicU64 = AtomicU64::new(0);
        if LOGGED.fetch_add(1, Relaxed) < 16 {
            tracing::info!(frame = crate::frame::current(), submission, start = format_args!("{start:#x}"), bytes,
                ticket, declaration_frame = declared - 1, "recorded engine geometry submitted after a GPU write declaration");
        }
    }
}

/// Potential readers of a GPU-visible record predate this texture's COPY
/// submission. Sample bits identify recent use of the old index, with no
/// way to identify the draw that read this particular record.
pub(crate) fn engine_record_write(handle: u64, index: u32, ticket: u64) {
    if !active() || ticket == 0 || !crate::pandora_gpu_desc::live_record(handle) {
        return;
    }
    let mut record = [0; 16];
    if !crate::host::read_into(handle as *const u8, &mut record)
        || record[..4] != crate::descriptor::VIEW_TAG.to_le_bytes()
    {
        return;
    }
    let old = u32::from_le_bytes([record[12], record[13], record[14], record[15]]);
    if old == 0 || old == index || crate::sampled::sampled_lately(old, 4) != Some(true) {
        return;
    }
    let sent = crate::pandora_engine_upload::sent_ticket();
    if ticket <= sent {
        return;
    }
    let Some((submitted, completed)) = crate::host::host_made().and_then(crate::host::Host::outstanding_record_reader)
    else { return };
    COUNTS[13].fetch_add(1, Relaxed);
    static LOGGED: AtomicU64 = AtomicU64::new(0);
    if LOGGED.fetch_add(1, Relaxed) < 16 {
        tracing::info!(frame = crate::frame::current(), record = format_args!("{handle:#x}"), old, index,
            ticket, sent, submitted, completed, "engine texture record replaced while its upload is unsent and graphics is pending");
    }
}

pub(crate) fn frame_line() {
    if active() {
        let [null_bound, null_sampled, retired_null_sampled, unfilled_sampled, transition_sampled,
            flip_changed_image, readbacks, before_upload_fence_sampled, staging_write_conflicts,
            view_before_initialization, geometry_write_declarations, geometry_reads, geometry_reads_after_declaration,
            unsent_texture_record_replacements, retired_engine_publications_refused] =
            COUNTS.each_ref().map(|n| n.swap(0, Relaxed));
        tracing::info!(frame = crate::frame::current(), null_bound, null_sampled, retired_null_sampled,
            unfilled_sampled, transition_sampled, flip_changed_image, readbacks,
            before_upload_fence_sampled, staging_write_conflicts, view_before_initialization,
            geometry_write_declarations, geometry_reads, geometry_reads_after_declaration,
            unsent_texture_record_replacements, retired_engine_publications_refused, "texture lifetime audit");
    }
}
