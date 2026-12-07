//! One copy queue and ticket sequence for the engine resource publishers.
//! Native lists retain the tickets of the descriptor generations they bind.
//! With the mutable record ABI, submission also orders every publication
//! that a shader can pick through those records.

use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::{pandora_engine_alloc, pandora_engine_geo, pandora_engine_tex, host};

mod detile;
pub(crate) use detile::Plan as DetilePlan;

type Geometry = (Arc<pandora_engine_geo::Generation>, pandora_engine_alloc::Staging);

struct Recording {
    detile: Option<detile::Batch>,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    textures: Vec<pandora_engine_tex::Upload>,
}

struct Flight {
    detile: Option<detile::Batch>,
    ticket: u64,
    frame: u64,
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    _geometry: Vec<Geometry>,
    _textures: Vec<pandora_engine_tex::Upload>,
}

const MAX_COPY_LISTS: usize = 8;

struct CopyQueue {
    queue: ID3D12CommandQueue,
    done: ID3D12Fence,
    sent: u64,
    deferred: [Vec<Flight>; 3],
    waited: HashMap<usize, u64>,
    free_lists: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
}

impl CopyQueue {
    fn collect(&mut self, frame: u64, done: u64) -> Vec<Flight> {
        self.deferred.iter_mut().flat_map(|bucket| {
            bucket.extract_if(.., |flight| flight.frame + 2 <= frame && flight.ticket <= done)
        }).collect()
    }
}

pub(crate) struct Uploads {
    detiler: Option<detile::Producer>,
    last: u64,
    last_texture: u64,
    geometry: Vec<Geometry>,
    recording: Option<Recording>,
    copy: Option<CopyQueue>,
}

impl Uploads {
    pub(crate) const fn new() -> Self {
        Self { last: 0, last_texture: 0, geometry: Vec::new(), recording: None, copy: None, detiler: None }
    }

    pub(crate) fn geometry(&mut self, upload: pandora_engine_alloc::Staging, make: impl FnOnce(u64) -> Arc<pandora_engine_geo::Generation>) -> Arc<pandora_engine_geo::Generation> {
        self.last += 1;
        let generation = make(self.last);
        self.geometry.push((generation.clone(), upload));
        generation
    }

    fn recording(&mut self, device: &ID3D12Device) -> windows::core::Result<&mut Recording> {
        if self.recording.is_none() {
            // SAFETY: recycled allocators/lists only return after their COPY fence
            // completed, and this publisher serializes access to the open copy list.
            unsafe {
                if let Some(copy) = &mut self.copy
                    && let Some((allocator, list)) = copy.free_lists.pop()
                    && allocator.Reset().is_ok()
                    && list.Reset(&allocator, None).is_ok()
                {
                    self.recording = Some(Recording { allocator, list, textures: Vec::new(), detile: None });
                } else {
                    let allocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_COPY)?;
                    let list = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_COPY, &allocator, None)?;
                    self.recording = Some(Recording { allocator, list, textures: Vec::new(), detile: None });
                }
            }
        }
        Ok(self.recording.as_mut().expect("copy list created"))
    }

    pub(super) fn record_texture(&mut self, device: &ID3D12Device, mut upload: pandora_engine_tex::Upload) -> windows::core::Result<u64> {
        self.recording(device)?;
        let recording = self.recording.as_mut().expect("open copy list");
        if let Some(plan) = upload.detile.take() {
            if self.detiler.is_none() { self.detiler = Some(detile::Producer::new(device)?); }
            let producer = self.detiler.as_mut().expect("producer created");
            if recording.detile.is_none() { recording.detile = Some(detile::Batch::take(device, producer)?); }
            let batch = recording.detile.as_mut().expect("open compute list");
            // All fallible setup finishes before the first dispatch of this
            // texture. An allocation failure leaves its CPU fallback clean.
            let (linear, base) = batch.record(device, producer, &plan, upload.source_address())?;
            upload.record_from(&recording.list, linear, base);
            pandora_engine_tex::recorded_detile(plan.bytes);
        } else {
            upload.record(&recording.list);
        }
        recording.textures.push(upload);
        self.last += 1;
        self.last_texture = self.last;
        Ok(self.last_texture)
    }

    /// Returns the completion observed on this queue before submitting the batch.
    pub(crate) fn send(&mut self, device: &ID3D12Device, graphics: &ID3D12CommandQueue, geometry_ticket: u64) -> windows::core::Result<u64> {
        if self.last == 0 {
            return Ok(0);
        }
        let native = crate::pandora_native_heap::publication::title_live();
        let geometry_ticket = if native { geometry_ticket } else { geometry_ticket.max(DESCRIPTOR_GEOMETRY.load(Ordering::Acquire)) };
        let texture_ticket = if native { 0 } else { self.last_texture };
        let required = geometry_ticket.max(texture_ticket);
        if !self.geometry.is_empty() {
            self.recording(device)?;
        }
        // SAFETY: submission holds the queue's ordering lock. The deferred
        // bucket retains all resources, lists and allocators through the fence.
        unsafe {
            if self.copy.is_none() {
                self.copy = Some(CopyQueue {
                    queue: device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                        Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default()
                    })?,
                    done: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                    sent: 0, deferred: Default::default(), waited: HashMap::new(), free_lists: Vec::new(),
                });
            }
            let Some(copy) = &mut self.copy else { return Ok(0) };
            let done = copy.done.GetCompletedValue();
            if done == u64::MAX {
                return Err(windows::core::Error::from_hresult(windows::Win32::Graphics::Dxgi::DXGI_ERROR_DEVICE_REMOVED));
            }
            // Failed compute preparation can leave a fresh, empty list.
            // Never submit it under an already completed COPY point.
            if let Some(recording) = self.recording.take()
                && (!recording.textures.is_empty() || !self.geometry.is_empty())
            {
                for (generation, upload) in &self.geometry {
                    generation.record_upload(&recording.list, upload);
                }
                recording.list.Close()?;
                let list: ID3D12CommandList = recording.list.cast()?;
                let ticket = self.last;
                if let Some(batch) = &recording.detile {
                    self.detiler.as_ref().expect("recorded compute producer").submit(batch, &copy.queue, ticket)?;
                }
                host::before_send(&copy.queue);
                copy.queue.ExecuteCommandLists(&[Some(list)]);
                if let Err(error) = copy.queue.Signal(&copy.done, ticket) {
                    // Both queues may already be using this recording.
                    host::fail(format_args!("engine copy signal failed ({error})"));
                }
                copy.sent = ticket;
                #[cfg(feature = "diagnostics")]
                crate::copystat::tally("submit.engine_copy_execute");
                let frame = crate::frame::current();
                copy.deferred[frame as usize % 3].push(Flight {
                    detile: recording.detile,
                    ticket, frame, allocator: recording.allocator, list: recording.list,
                    _geometry: std::mem::take(&mut self.geometry), _textures: recording.textures,
                });
            }
            let waited = copy.waited.entry(graphics.as_raw() as usize).or_default();
            let covered = (*waited).max(done);
            if required > covered {
                if required > copy.sent {
                    return Err(windows::core::Error::from_hresult(windows::Win32::Foundation::E_INVALIDARG));
                }
                graphics.Wait(&copy.done, required)?;
                *waited = required;
                #[cfg(feature = "diagnostics")]
                note_wait(geometry_ticket > covered, texture_ticket > covered);
            }
            Ok(done)
        }
    }
}

static UPLOADS: Mutex<Uploads> = Mutex::new(Uploads::new());
static DESCRIPTOR_GEOMETRY: AtomicU64 = AtomicU64::new(0);
static COMPLETED_TICKET: AtomicU64 = AtomicU64::new(0);
static LAST_SENT: AtomicU64 = AtomicU64::new(0);
static COPY_FENCE: OnceLock<ID3D12Fence> = OnceLock::new();

pub(crate) fn completed_ticket() -> u64 {
    COMPLETED_TICKET.load(Ordering::Acquire)
}

/// Recorders can observe a signalled batch without touching the upload list
/// or contending with a producer. No fence call can help an unsent ticket.
pub(crate) fn poll_completed_ticket(next: u64) -> u64 {
    poll_progress(&COMPLETED_TICKET, &LAST_SENT, next, || {
        let Some(fence) = COPY_FENCE.get() else { return 0 };
        // SAFETY: the process owns this reference to the live COPY fence.
        unsafe { fence.GetCompletedValue() }
    })
}

fn poll_progress(completed: &AtomicU64, sent: &AtomicU64, next: u64, poll: impl FnOnce() -> u64) -> u64 {
    let known = completed.load(Ordering::Acquire);
    if known >= next || sent.load(Ordering::Acquire) < next {
        return known;
    }
    let done = poll();
    // Device removal must never release pending views. Race other observers
    // monotonically, without writing the cache line for a stalled fence.
    if done != u64::MAX && done > known {
        return completed.fetch_max(done, Ordering::AcqRel).max(done);
    }
    completed.load(Ordering::Acquire)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn sent_ticket() -> u64 {
    LAST_SENT.load(Ordering::Acquire)
}

/// Arbitrarily indexed records cannot attach their upload ticket to one
/// recording. Publish it before making the record visible to the title.
pub(crate) fn geometry_descriptor(ticket: u64) {
    DESCRIPTOR_GEOMETRY.fetch_max(ticket, Ordering::Release);
}

pub(crate) fn geometry(upload: pandora_engine_alloc::Staging, make: impl FnOnce(u64) -> Arc<pandora_engine_geo::Generation>) -> Arc<pandora_engine_geo::Generation> {
    UPLOADS.lock().unwrap_or_else(|e| e.into_inner()).geometry(upload, make)
}

pub(crate) fn texture(upload: pandora_engine_tex::Upload) -> windows::core::Result<u64> {
    let device = &host::host().ok_or_else(windows::core::Error::empty)?.device;
    // Detiling and staging could overlap residency. Both linear planes and
    // streamed images pass here before they get their public COPY ticket.
    // A mapping wait must never hold the shared recording lock.
    upload.settle_residency()?;
    let mut uploads = UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
    uploads.record_texture(device, upload)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn completed_texture_ticket() -> u64 {
    let uploads = UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
    // SAFETY: this is the copy queue's fence, which stays live for the process.
    uploads.copy.as_ref().map_or(0, |copy| unsafe { copy.done.GetCompletedValue() })
}

pub(crate) fn frame() {
    if !crate::pandora_engine_address::active() {
        return;
    }
    let completed = {
        let mut uploads = UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
        let retired = uploads.copy.as_mut().map_or_else(Vec::new, |copy| {
            // SAFETY: this is our live copy fence. On device loss the
            // submission path will surface the error and retain the flight.
            let done = unsafe { copy.done.GetCompletedValue() };
            if done == u64::MAX {
                Vec::new()
            } else {
                COMPLETED_TICKET.fetch_max(done, Ordering::Release);
                copy.collect(crate::frame::current(), done)
            }
        });
        let mut to_drop = Vec::with_capacity(retired.len());
        for flight in retired {
            let Flight { detile, allocator, list, _geometry, _textures, .. } = flight;
            let drop_detile = match (detile, &mut uploads.detiler) {
                (Some(batch), Some(producer)) => (Some(producer.recycle(batch)), None),
                (Some(batch), None) => (None, Some(batch)),
                (None, _) => (None, None),
            };
            let drop_copy = if let Some(copy) = &mut uploads.copy && copy.free_lists.len() < MAX_COPY_LISTS {
                copy.free_lists.push((allocator, list));
                None
            } else {
                Some((allocator, list))
            };
            to_drop.push((_geometry, _textures, drop_detile, drop_copy));
        }
        to_drop
    };
    // Flights can own dedicated upload allocations and command allocators.
    // Return them while the publisher is free to record the next batch.
    drop(completed);
    pandora_engine_tex::trim_kept();
    pandora_engine_alloc::trim();
}

pub(crate) fn before_send(device: &ID3D12Device, queue: &ID3D12CommandQueue, ticket: u64) {
    if !crate::pandora_engine_address::active() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let mut mark = crate::copystat::stage_mark();
    let mut uploads = UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("submit.engine_copy_lock", &mut mark);
    let result = uploads.send(device, queue, ticket);
    // Only the process-wide queue publishes progress. Private test queues
    // own independent ticket sequences even when sharing the same device.
    if let Ok(done) = result && let Some(copy) = &uploads.copy {
        if done > completed_ticket() {
            COMPLETED_TICKET.fetch_max(done, Ordering::Release);
        }
        if copy.sent > LAST_SENT.load(Ordering::Relaxed) {
            COPY_FENCE.get_or_init(|| copy.done.clone());
            LAST_SENT.store(copy.sent, Ordering::Release);
        }
    }
    drop(uploads);
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("submit.engine_copy_send", &mut mark);
    if let Err(error) = result {
        host::fail(format_args!("engine resource transfer failed ({error})"));
    }
}

#[cfg(feature = "diagnostics")]
static WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static MIXED_WAITS: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);

#[cfg(feature = "diagnostics")]
fn note_wait(geometry: bool, textures: bool) {
    crate::copystat::tally("submit.engine_copy_wait");
    WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    if geometry && textures {
        MIXED_WAITS.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
    }
    if geometry {
        pandora_engine_geo::waited();
    }
    if textures {
        pandora_engine_tex::waited();
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn frame_line() {
    if crate::pandora_engine_address::active() {
        let waits = WAITS.swap(0, std::sync::atomic::Ordering::Relaxed);
        let mixed_waits = MIXED_WAITS.swap(0, std::sync::atomic::Ordering::Relaxed);
        let (staging, geometry, images) = pandora_engine_alloc::reserved();
        tracing::info!(frame = crate::frame::current(), waits, mixed_waits, staging, geometry, images, "engine copy queue");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copy_progress_skips_unsent_and_known_tickets_and_rejects_device_loss() {
        let completed = AtomicU64::new(5);
        let sent = AtomicU64::new(9);
        assert_eq!(poll_progress(&completed, &sent, 5, || unreachable!()), 5);
        assert_eq!(poll_progress(&completed, &sent, 10, || unreachable!()), 5);
        assert_eq!(poll_progress(&completed, &sent, 6, || u64::MAX), 5);
        assert_eq!(poll_progress(&completed, &sent, 6, || 5), 5);
        assert_eq!(poll_progress(&completed, &sent, 6, || 8), 8);
        assert_eq!(poll_progress(&completed, &sent, 7, || unreachable!()), 8);
    }

    #[test]
    fn copy_progress_keeps_a_concurrent_observers_later_completion() {
        let completed = AtomicU64::new(0);
        let sent = AtomicU64::new(12);
        let done = poll_progress(&completed, &sent, 4, || {
            assert_eq!(poll_progress(&completed, &sent, 10, || 12), 12);
            4
        });
        assert_eq!(done, 12);
        assert_eq!(completed.load(Ordering::Acquire), 12);
    }
}
