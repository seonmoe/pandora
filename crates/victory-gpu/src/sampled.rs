//! `VICTORY_SAMPLED_MARKS=1` (off by default): which view heap slots
//! shaders read textures through. Translated shaders set a slot's bit in a
//! device-local VRAM buffer (`victory_shader::emit::SLOT_SAMPLED`) when they
//! read or sample a texture picked from the heap (once per wave for uniform
//! indices via `WaveIsFirstLane`). Every [`SWEEP_EVERY`] frames, `present`
//! copies the bitmask to a cached `READBACK` buffer and clears the VRAM buffer
//! from a zero `UPLOAD` buffer on the GPU, avoiding PCIe/BAR contention on
//! GPUs without full-VRAM Resizable BAR.

use std::sync::atomic::{AtomicU32, AtomicU64, Ordering::Relaxed};
use victory_shader::emit::SAMPLED_MARKS;
use windows::Win32::Graphics::Direct3D12::{
    D3D12_COMMAND_LIST_TYPE_COMPUTE,
    D3D12_RANGE, D3D12_RESOURCE_BARRIER, D3D12_RESOURCE_BARRIER_0,
    D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, D3D12_RESOURCE_BARRIER_FLAG_NONE,
    D3D12_RESOURCE_BARRIER_TYPE_TRANSITION, D3D12_RESOURCE_STATE_COMMON,
    D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE,
    D3D12_RESOURCE_STATES, D3D12_RESOURCE_TRANSITION_BARRIER,
    ID3D12Resource,
};

/// A separate UAV for each issuing queue. Atomic shader writes still need
/// queue ownership in D3D12. Present reads and clears both UAVs in order.
struct QueueMarks {
    buffer: ID3D12Resource,
    record_slot: std::sync::Arc<crate::recording_slots::ObjectSlot>,
    /// Cached system-RAM `READBACK` buffer populated every [`SWEEP_EVERY`] frames.
    readback: ID3D12Resource,
    /// Permanent CPU mapping of `readback` ([`SAMPLED_MARKS`] dwords).
    readback_ptr: *const u32,
    gpu: u64,
}

impl QueueMarks {
    fn new(buffer: ID3D12Resource, readback: ID3D12Resource, bytes: u64) -> Option<Self> {
        let mut readback_raw = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: bytes as usize };
        // SAFETY: fresh readback buffer of `bytes` and a live UAV buffer.
        let gpu = unsafe {
            if let Err(e) = readback.Map(0, Some(&range), Some(&mut readback_raw)) {
                tracing::warn!(error = %e, "could not map sampled marks readback buffer");
                return None;
            }
            buffer.GetGPUVirtualAddress()
        };
        let record_slot = crate::recording_slots::ObjectSlot::for_object(&buffer);
        Some(Self { buffer, record_slot, readback, readback_ptr: readback_raw.cast(), gpu })
    }

    fn record_copy(&self, list: &crate::host::HostList, zero: &ID3D12Resource) {
        list.note_host_buffer_access(&self.buffer, &self.record_slot, true);
        // SAFETY: the list is open on DIRECT. The buffer starts in COMMON,
        // promotes to COPY_SOURCE, and returns to COMMON before the next
        // frame's shaders promote it to UNORDERED_ACCESS.
        unsafe {
            gpu_command!(list.list, Copy, CopyResource(&self.readback, &self.buffer));
            let to_dest = barrier(&self.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST);
            gpu_barriers!(list.list, ResourceBarrier, &[to_dest]);
            gpu_command!(list.list, Copy, CopyResource(&self.buffer, zero));
            let to_common = barrier(&self.buffer, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COMMON);
            gpu_barriers!(list.list, ResourceBarrier, &[to_common]);
        }
    }
}

struct Marks {
    direct: QueueMarks,
    compute: Option<QueueMarks>,
    /// Zero-filled `UPLOAD` buffer used to clear `buffer` on the GPU.
    zero: ID3D12Resource,
    /// By slot: the frame (low 32 bits, at least 1) it was last marked in.
    seen: Box<[AtomicU32]>,
    /// Fence value of the in-flight GPU->readback copy (`0` when idle).
    pending_fence: AtomicU64,
    /// Frame number when the in-flight readback was recorded.
    pending_frame: AtomicU64,
    /// Last frame on which a readback copy was scheduled.
    last_copy_frame: AtomicU64,
}

// SAFETY: the buffers and mapping live as long as the process; `readback_ptr`
// is only read after `pending_fence` completes on the GPU.
unsafe impl Send for Marks {}
// SAFETY: as above.
unsafe impl Sync for Marks {}

static MARKS: std::sync::OnceLock<Option<Marks>> = std::sync::OnceLock::new();

/// Readback cadence in frames (~0.5–1.5 s, well inside slot eviction's idle
/// window of ~300 frames).
const SWEEP_EVERY: u64 = 30;
/// With GPU-resolved descriptors (`crate::pandora_gpu_desc`): the marks say which
/// textures are brought up to date, as the draws' tables did; one a shader
/// begins to read is found within this many frames.
const SWEEP_EVERY_GPU_DESCRIPTORS: u64 = 2;

/// The readback cadence in frames.
fn sweep_every() -> u64 {
    if crate::pandora_gpu_desc::active() { SWEEP_EVERY_GPU_DESCRIPTORS } else { SWEEP_EVERY }
}

/// Frame of the last fully consumed readback. Scheduling a GPU copy
/// cannot age out the previous stamps before the new ones are available.
static LAST_CONSUMED_FRAME: AtomicU64 = AtomicU64::new(0);

pub(crate) fn consumed_frame() -> u64 {
    LAST_CONSUMED_FRAME.load(std::sync::atomic::Ordering::Acquire)
}

/// Last time the 5-second telemetry summary was logged (ms).
static LAST_LOG_MS: AtomicU64 = AtomicU64::new(0);

fn marks() -> Option<&'static Marks> {
    MARKS
        .get_or_init(|| {
            if !victory_shader::emit::sampled_marks_on() {
                return None;
            }
            let host = crate::host::host()?;
            let bytes = u64::from(SAMPLED_MARKS) * 4;
            let buffer = host.uav_buffer(bytes)?;
            let readback = host.read_back_buffer(bytes)?;
            let (zero, zero_ptr) = host.upload_buffer(bytes)?;
            crate::host::name(&buffer, || "texture slots shaders sampled (VRAM)".into());
            crate::host::name(&readback, || "texture slots shaders sampled (readback)".into());
            crate::host::name(&zero, || "texture slots shaders sampled (zero clear)".into());
            // SAFETY: a fresh upload buffer of `bytes`.
            unsafe { std::ptr::write_bytes(zero_ptr, 0, bytes as usize) };
            let direct = QueueMarks::new(buffer, readback, bytes)?;
            let compute = if crate::host::pandora_async_compute::enabled() {
                let buffer = host.uav_buffer(bytes)?;
                let readback = host.read_back_buffer(bytes)?;
                crate::host::name(&buffer, || "texture slots compute shaders sampled (VRAM)".into());
                crate::host::name(&readback, || "texture slots compute shaders sampled (readback)".into());
                Some(QueueMarks::new(buffer, readback, bytes)?)
            } else {
                None
            };
            tracing::info!(
                sweep_every = SWEEP_EVERY,
                "texture slots shaders sample are marked in VRAM DEFAULT heap (VICTORY_SAMPLED_MARKS=1)"
            );
            Some(Marks {
                direct,
                compute,
                zero,
                seen: (0..SAMPLED_MARKS as usize * 32).map(|_| AtomicU32::new(0)).collect(),
                pending_fence: AtomicU64::new(0),
                pending_frame: AtomicU64::new(0),
                last_copy_frame: AtomicU64::new(0),
            })
        })
        .as_ref()
}

/// The marks' GPU address, for a draw whose shaders mark (`u<SLOT_SAMPLED>`).
pub(crate) fn gpu(list: &crate::host::HostList) -> Option<u64> {
    let m = marks()?;
    let queue = if list.kind == D3D12_COMMAND_LIST_TYPE_COMPUTE { m.compute.as_ref()? } else { &m.direct };
    list.note_host_buffer_access(&queue.buffer, &queue.record_slot, true);
    Some(queue.gpu)
}

/// Alignment granularity for [`used_words_for`].
const PARTS: usize = 8;

/// The dwords [`consume_readback`] scans: those of the slots a view heap has.
fn used_words() -> usize {
    used_words_for(victory_shader::emit::view_heap_limit())
}

/// [`used_words`] for a heap whose null slot is `null` (0: no limit).
fn used_words_for(null: u32) -> usize {
    let slots = match null {
        0 => SAMPLED_MARKS as usize * 32,
        null => null as usize + 1,
    };
    slots.div_ceil(32).next_multiple_of(4 * PARTS).min(SAMPLED_MARKS as usize)
}

fn barrier(
    resource: &ID3D12Resource,
    before: D3D12_RESOURCE_STATES,
    after: D3D12_RESOURCE_STATES,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Called inside `Host::present_planes` while the present command list is open.
/// Consumes any completed readback and, every [`SWEEP_EVERY`] frames, records a
/// GPU copy of the VRAM bitmask into `readback` followed by a GPU clear.
/// Returns `true` if a copy was recorded (caller must invoke [`sent`] after
/// executing the command list).
pub(crate) fn on_present(host: &crate::host::Host, list: &crate::host::HostList, frame: u64) -> bool {
    let Some(m) = MARKS.get().and_then(|o| o.as_ref()) else {
        return false;
    };
    let pending = m.pending_fence.load(Relaxed);
    if pending != 0 {
        if !host.fence_reached(pending) {
            return false;
        }
        m.pending_fence.store(0, Relaxed);
        let copy_frame = m.pending_frame.load(Relaxed);
        consume_readback(m, copy_frame);
    }
    let last = m.last_copy_frame.load(Relaxed);
    if frame < last.saturating_add(sweep_every()) {
        return false;
    }
    m.last_copy_frame.store(frame, Relaxed);
    m.direct.record_copy(list, &m.zero);
    if let Some(compute) = &m.compute {
        compute.record_copy(list, &m.zero);
    }
    true
}

/// Called right after `present_planes` submits the command list in which
/// [`on_present`] returned `true`. If `fence == 0`, the list ran synchronously
/// and the readback is consumed immediately.
pub(crate) fn sent(fence: u64, frame: u64) {
    let Some(m) = MARKS.get().and_then(|o| o.as_ref()) else {
        return;
    };
    if fence == 0 {
        consume_readback(m, frame);
    } else {
        m.pending_frame.store(frame, Relaxed);
        m.pending_fence.store(fence, Relaxed);
    }
}

/// Scans the cached system-RAM readback buffer, records `frame` for every
/// marked slot.
fn consume_readback(m: &Marks, frame: u64) {
    let stamp = (frame as u32).max(1);
    let mut marked = 0u64;
    #[cfg(feature = "diagnostics")]
    let audit = crate::pandora_texaudit::readback(frame);
    let mut stamp_word = |w: usize, mut bits: u32| {
        if bits == 0 {
            return;
        }
        let sampled = bits;
        marked += u64::from(bits.count_ones());
        while bits != 0 {
            let slot = w * 32 + bits.trailing_zeros() as usize;
            m.seen[slot].store(stamp, Relaxed);
            #[cfg(feature = "diagnostics")]
            crate::pandora_engine_tex::sampled(slot as u32, frame);
            #[cfg(feature = "diagnostics")]
            if let Some(audit) = &audit {
                audit.sampled(slot as u32);
            }
            bits &= bits - 1;
        }
        // Publish the stamps before testing the sleep bits. A texture
        // going idle during this readback rechecks these stamps after
        // setting its bit. A wake before the stamps could miss both.
        crate::pandora_gpu_desc::wake_sampled_stale(w, sampled);
    };
    let len = used_words();
    // SAFETY: the readback has SAMPLED_MARKS dwords and its GPU copy completed.
    let direct = unsafe { std::slice::from_raw_parts(m.direct.readback_ptr, len) };
    if let Some(compute) = &m.compute {
        // SAFETY: both copies completed at the same fence and have the same size.
        let compute = unsafe { std::slice::from_raw_parts(compute.readback_ptr, len) };
        for (w, (&direct, &compute)) in direct.iter().zip(compute).enumerate() {
            stamp_word(w, direct | compute);
        }
    } else {
        for (w, &word) in direct.iter().enumerate() {
            stamp_word(w, word);
        }
    }
    // The first sweep of dormant slots must see a complete readback.
    LAST_CONSUMED_FRAME.store(frame.max(1), std::sync::atomic::Ordering::Release);
    let now = crate::host::now_ms();
    if now >= LAST_LOG_MS.load(Relaxed) + 5000 {
        LAST_LOG_MS.store(now, Relaxed);
        tracing::info!(
            "texture slots shaders sampled (VICTORY_SAMPLED_MARKS=1, VRAM): {marked} marked over the last {} frames",
            sweep_every(),
        );
    }
}

/// Whether `VICTORY_SAMPLED_MARKS=1` has read its marks back at least once and a shader marked slot `index` within the last `frames`
/// frames; `None` when sampled marks are off or still warming up.
pub(crate) fn sampled_lately(index: u32, frames: u64) -> Option<bool> {
    let m = MARKS.get()?.as_ref()?;
    recently_seen(m.seen.get(index as usize)?, consumed_frame(), frames)
}

fn recently_seen(slot: &AtomicU32, last: u64, frames: u64) -> Option<bool> {
    if last == 0 {
        return None;
    }
    let cutoff = last.saturating_sub(frames);
    Some(seen_since(slot.load(Relaxed), cutoff))
}

/// Whether a `seen` stamp is of frame `cutoff` or later (both by their low
/// 32 bits; 0: never marked).
fn seen_since(stamp: u32, cutoff: u64) -> bool {
    stamp != 0 && stamp.wrapping_sub(cutoff as u32) < 1 << 31
}

#[cfg(test)]
mod tests {
    #[test]
    fn readership_ages_from_completed_readbacks() {
        use super::{AtomicU32, recently_seen};
        let seen = AtomicU32::new(10);
        assert_eq!(recently_seen(&seen, 0, 90), None);
        assert_eq!(recently_seen(&seen, 100, 90), Some(true));
        assert_eq!(recently_seen(&seen, 102, 90), Some(false));
    }

    #[test]
    fn the_used_words_cover_the_heap_in_whole_parts() {
        use super::{PARTS, SAMPLED_MARKS, used_words_for};
        for null in [0, 999_999, (1 << 21) - 1, (1 << 22) - 1, 31] {
            let w = used_words_for(null);
            assert!(w.is_multiple_of(4 * PARTS) && w <= SAMPLED_MARKS as usize, "{null}");
            assert!(null == 0 || w * 32 > null as usize, "{null}");
        }
        assert_eq!(used_words_for(0), SAMPLED_MARKS as usize);
    }

    #[test]
    fn a_stamp_counts_from_the_cutoff_on() {
        use super::seen_since;
        assert!(!seen_since(0, 0));
        assert!(seen_since(10, 10));
        assert!(seen_since(11, 10));
        assert!(!seen_since(9, 10));
        // Across the wrap of the low 32 bits.
        assert!(seen_since(3, u64::from(u32::MAX) - 2));
        assert!(!seen_since(u32::MAX - 3, (1u64 << 32) + 2));
    }
}
