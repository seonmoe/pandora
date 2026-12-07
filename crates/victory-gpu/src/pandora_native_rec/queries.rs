//! Query pools and asynchronous GPU -> CPU readback.
//!
//! the reference PC backend keeps large query pools (8192 timestamps, 4096 occlusion queries), copies
//! results with a wait into a host-visible buffer, and lets the CPU read them later through a
//! callback once a READY flag is set: no stall. Here a [`QueryPool`] owns a query heap and a
//! readback buffer with one 8-byte slot per query; `resolve` records `ResolveQueryData` into the
//! slots of a range (GPU-ordered after the queries, the equivalent of the wait flag) and returns a
//! [`Readback`]. The submit owner publishes the list's fence value into it
//! ([`super::ClosedList::published`]); the CPU polls [`Readback::read_u64`] with the completed
//! fence value and gets `None` until then, never waiting.

use super::{Recorder, ResourceId, Sink, TrackedResource};
use std::collections::VecDeque;
use std::ptr::NonNull;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows::Win32::Graphics::Direct3D12::*;

/// Default pool sizes (as the PC reference).
pub const TIMESTAMP_QUERIES: u32 = 8192;
pub const OCCLUSION_QUERIES: u32 = 4096;

/// One recycled engine timestamp destination. Each live write owns its
/// resource because the physical recording queues can overlap.
pub(crate) struct TimestampStorage {
    heap: ID3D12QueryHeap,
    results: Arc<TrackedResource>,
    mapped: NonNull<u64>,
}

// SAFETY: the mapping belongs to the free-threaded D3D12 resource held here.
// The engine timestamp owners keep it live through submission and CPU reads.
unsafe impl Send for TimestampStorage {}
// SAFETY: CPU access only reads the mapping, after checking the write's fence.
unsafe impl Sync for TimestampStorage {}

impl TimestampStorage {
    pub(crate) fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let QueryPool { heap, results, .. } = QueryPool::new(device, D3D12_QUERY_TYPE_TIMESTAMP, 1)?;
        let mut mapped = std::ptr::null_mut();
        let range = D3D12_RANGE { Begin: 0, End: size_of::<u64>() };
        // SAFETY: this is the CPU-readable, eight-byte READBACK buffer for the heap.
        unsafe { results.resource.Map(0, Some(&range), Some(&mut mapped))? };
        let mapped = NonNull::new(mapped.cast())
            .ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?;
        Ok(Self { heap, results, mapped })
    }

    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList) {
        // SAFETY: the caller records on an open list and holds this checkout
        // through completion. Its heap and readback each contain one slot.
        unsafe {
            list.EndQuery(&self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0);
            gpu_command!(list, Sync, ResolveQueryData(
                &self.heap, D3D12_QUERY_TYPE_TIMESTAMP, 0, 1, &self.results.resource, 0
            ));
        }
    }

    /// # Safety
    /// The fence of the packet that last wrote the slot has completed.
    pub(crate) unsafe fn read(&self) -> u64 {
        // SAFETY: the live readback mapping contains one aligned word. The
        // caller has observed the fence and retains this checkout.
        unsafe { self.mapped.as_ptr().read_volatile() }
    }
}

impl Drop for TimestampStorage {
    fn drop(&mut self) {
        // SAFETY: releases this object's mapping. The CPU never writes to it.
        unsafe { self.results.resource.Unmap(0, Some(&D3D12_RANGE::default())) };
    }
}

/// Bytes of a readback buffer a list fills, readable once its fence value completed.
pub struct Readback {
    pub buffer: Arc<TrackedResource>,
    pub offset: u64,
    pub bytes: u64,
    /// Fence value of the submission that carries the list (0: not submitted yet).
    fence: AtomicU64,
    consumed: AtomicBool,
}

impl Readback {
    pub fn new(buffer: Arc<TrackedResource>, offset: u64, bytes: u64) -> Arc<Self> {
        Arc::new(Self { buffer, offset, bytes, fence: AtomicU64::new(0), consumed: AtomicBool::new(false) })
    }

    /// The submit owner: the list carrying this readback signals `fence` when done.
    pub fn publish(&self, fence: u64) {
        self.fence.store(fence, Ordering::Release);
    }

    pub fn fence(&self) -> Option<u64> {
        let f = self.fence.load(Ordering::Acquire);
        (f != 0).then_some(f)
    }

    /// The READY flag: submitted and its fence value reached.
    pub fn ready(&self, completed: u64) -> bool {
        self.fence().is_some_and(|f| completed >= f)
    }

    /// Whether the CPU read it already.
    pub fn consumed(&self) -> bool {
        self.consumed.load(Ordering::Acquire)
    }

    /// The bytes as 64-bit words when ready (marks it consumed); `None` otherwise, at once.
    pub fn read_u64(&self, completed: u64) -> Option<Vec<u64>> {
        if !self.ready(completed) {
            return None;
        }
        let words = (self.bytes / 8) as usize;
        let range = D3D12_RANGE { Begin: self.offset as usize, End: (self.offset + self.bytes) as usize };
        let mut data = std::ptr::null_mut();
        // SAFETY: a readback buffer covering the range; the GPU finished writing it (fence).
        let out = unsafe {
            self.buffer.resource.Map(0, Some(&range), Some(&mut data)).ok()?;
            let out = std::slice::from_raw_parts(data.cast::<u8>().add(self.offset as usize).cast::<u64>(), words).to_vec();
            self.buffer.resource.Unmap(0, Some(&D3D12_RANGE::default()));
            out
        };
        self.consumed.store(true, Ordering::Release);
        Some(out)
    }
}

/// A query heap with a readback slot per query, handed out as a ring of ranges. A range is
/// reused only after the CPU consumed its results.
pub struct QueryPool {
    pub heap: ID3D12QueryHeap,
    pub kind: D3D12_QUERY_TYPE,
    capacity: u32,
    results: Arc<TrackedResource>,
    next: u32,
    /// Ranges handed out and not yet consumed: start, count, readback once resolved.
    live: VecDeque<(u32, u32, Option<Arc<Readback>>)>,
}

impl QueryPool {
    /// A pool of `capacity` queries of `kind` (timestamp or occlusion).
    pub fn new(device: &ID3D12Device, kind: D3D12_QUERY_TYPE, capacity: u32) -> windows::core::Result<Self> {
        let heap_kind = match kind {
            D3D12_QUERY_TYPE_TIMESTAMP => D3D12_QUERY_HEAP_TYPE_TIMESTAMP,
            _ => D3D12_QUERY_HEAP_TYPE_OCCLUSION,
        };
        let mut heap: Option<ID3D12QueryHeap> = None;
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: u64::from(capacity) * 8,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut buffer: Option<ID3D12Resource> = None;
        // SAFETY: plain heap and buffer creation.
        unsafe {
            device.CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: heap_kind, Count: capacity, NodeMask: 0 }, &mut heap)?;
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COPY_DEST,
                None,
                &mut buffer,
            )?;
        }
        let fail = || windows::core::Error::from(windows::Win32::Foundation::E_FAIL);
        let results =
            TrackedResource::fixed_buffer(ResourceId::next(), 1, buffer.ok_or_else(fail)?, D3D12_RESOURCE_STATE_COPY_DEST);
        Ok(Self { heap: heap.ok_or_else(fail)?, kind, capacity, results, next: 0, live: VecDeque::new() })
    }

    pub fn capacity(&self) -> u32 {
        self.capacity
    }

    /// Ranges handed out and not consumed yet.
    pub fn live(&self) -> usize {
        self.live.len()
    }

    /// `n` consecutive query indices, or `None` while the ring would overtake results the CPU
    /// has not read (the caller skips the query rather than stalling).
    pub fn allocate(&mut self, n: u32) -> Option<u32> {
        if n == 0 || n > self.capacity {
            return None;
        }
        self.live.retain(|(_, _, r)| !r.as_ref().is_some_and(|r| r.consumed()));
        let start = if self.next + n > self.capacity { 0 } else { self.next };
        let overlaps = self.live.iter().any(|&(s, c, _)| start < s + c && s < start + n);
        if overlaps {
            return None;
        }
        self.next = start + n;
        self.live.push_back((start, n, None));
        Some(start)
    }

    /// Records the resolve of `count` queries from `start` (a range from [`Self::allocate`]) into
    /// their readback slots and registers the readback with the list.
    pub fn resolve<S: Sink>(&mut self, rec: &mut Recorder<S>, start: u32, count: u32) -> Arc<Readback> {
        let offset = u64::from(start) * 8;
        rec.resolve_queries(&self.heap, self.kind, start, count, &self.results, offset);
        let readback = Readback::new(self.results.clone(), offset, u64::from(count) * 8);
        rec.add_readback(readback.clone());
        if let Some(entry) = self.live.iter_mut().find(|(s, c, r)| *s == start && *c == count && r.is_none()) {
            entry.2 = Some(readback.clone());
        }
        readback
    }
}
