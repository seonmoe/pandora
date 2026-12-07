//! Record host preludes and issue the GPU operations in a packet. Tile
//! mapping calls lie between the preceding lists and the first consumer.
//! The closed packet retains all prelude resources through completion.

use super::*;
use std::sync::{Arc, atomic::AtomicU64};
use crate::resource::{HostTexture, Twin};

/// A list's prelude allocator and the transient objects it names. The
/// detached list owns this through its fence.
#[derive(Default)]
pub(super) struct PreludeState {
    pub(super) list: Option<(Prelude, u64)>,
    pub(super) after: Option<Prelude>,
    conversions: Vec<crate::pandora_pagetiles::Conversions>,
    pages: Vec<crate::pandora_pagebuf::Published>,
    tr_sources: Vec<Arc<HostTexture>>,
    aliases: Vec<Arc<HostTexture>>,
}

impl PreludeState {
    pub(super) fn new(list: Option<(Prelude, u64)>) -> Self {
        Self { list, ..Default::default() }
    }

    pub(super) fn clear(&mut self) {
        self.conversions.clear();
        self.pages.clear();
        self.tr_sources.clear();
        self.aliases.clear();
    }
}

pub(super) struct PreludePlan {
    pub(super) state: Arc<Mutex<PreludeState>>,
    pub(super) detiles: Vec<Arc<crate::texture::Staging>>,
    pub(super) pool: Option<crate::pandora_pagebuf::Published>,
    pub(super) conversions: Vec<(Arc<HostTexture>, crate::pandora_pagetiles::Conversions)>,
    pub(super) syncs: Vec<(Arc<HostTexture>, Arc<Twin>, bool)>,
    pub(super) aliasing: Vec<D3D12_RESOURCE_BARRIER>,
    pub(super) aliases: Vec<Arc<HostTexture>>,
    pub(super) to_copy: Vec<D3D12_RESOURCE_BARRIER>,
    pub(super) barriers: Vec<D3D12_RESOURCE_BARRIER>,
    pub(super) after: Vec<D3D12_RESOURCE_BARRIER>,
    pub(super) uploads: Vec<crate::texture::PreludeUpload>,
    pub(super) tr: Vec<crate::pandora_tr::Handoff>,
}

impl PreludePlan {
    pub(super) fn record(mut self, submission: u64) -> RecordedPrelude {
        let mut held = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if held.list.is_none() {
            let kept = if prelude_pool() { PRELUDES.lock().unwrap_or_else(|e| e.into_inner()).pop() } else { None };
            held.list = kept.or_else(|| host().and_then(|h| h.make_prelude()).map(|p| (p, now_ms())));
        }
        let Some(((allocator, list), made)) = held.list.as_mut() else {
            fail(format_args!("no host list for a state prelude"));
        };
        let fresh = allocator_refresh(allocator, made, &ALLOCATOR_TRIMS[1], D3D12_COMMAND_LIST_TYPE_DIRECT);
        let mut before_uploads = |list: &ID3D12GraphicsCommandList| {
            // SAFETY: this is the open prelude; its resources are flight-owned.
            unsafe {
                if let (Some(published), Some(host)) = (self.pool.as_mut(), host()) {
                    #[cfg(feature = "diagnostics")]
                    let timed = crate::cardmeter::begin_pass(list, crate::cardmeter::Pass::PageUpload);
                    published.record(&host.device, list);
                    #[cfg(feature = "diagnostics")]
                    crate::cardmeter::end(list, timed);
                }
                for handoff in &self.tr {
                    crate::pandora_tr::activate(list, &handoff.to, &handoff.from, true);
                }
                if !self.aliasing.is_empty() {
                    crate::barstat::rb(list, &self.aliasing);
                }
                if !self.to_copy.is_empty() {
                    crate::barstat::rb(list, &self.to_copy);
                }
                for (depth, twin, colour) in &self.syncs {
                    record_twin_copy(list, &depth.texture, twin, *colour);
                }
            }
        };

        // SAFETY: this prelude is exclusive until sent, and a previous
        // recording was retired before the list took it. The flight and
        // this plan keep the buffers and textures alive.
        let recorded = unsafe {
            (if fresh { Ok(()) } else { allocator.Reset() }).and_then(|()| {
                list.Reset(&*allocator, None)?;
                gpu_begin!(list, Ours, "state prelude", false);
                #[cfg(feature = "diagnostics")]
                let timed = crate::cardmeter::begin_prelude(list);
                before_uploads(list);
                for upload in &self.uploads {
                    upload.staging().record_detile(list, submission);
                    upload.record(list);
                }
                for (_, conversion) in &self.conversions {
                    conversion.record(list);
                }
                if !self.barriers.is_empty() {
                    #[cfg(feature = "diagnostics")]
                    let timed = crate::cardmeter::begin_pass(list, crate::cardmeter::Pass::PreludeBarriers);
                    crate::barstat::rb(list, &self.barriers);
                    #[cfg(feature = "diagnostics")]
                    crate::cardmeter::end(list, timed);
                }
                for staging in &self.detiles {
                    staging.record_detile(list, submission);
                }
                #[cfg(feature = "diagnostics")]
                crate::cardmeter::end(list, timed);
                gpu_close!(list)?;
                list.cast()
            })
        };
        let list = recorded.unwrap_or_else(|e| fail(format_args!("a host state prelude did not record ({e})")));
        held.tr_sources.extend(self.tr.into_iter().flat_map(|handoff| handoff.from));
        held.aliases.append(&mut self.aliases);
        held.conversions.extend(self.conversions.into_iter().map(|(_, conversion)| conversion));
        held.pages.extend(self.pool);
        let after = if self.after.is_empty() {
            None
        } else {
            if held.after.is_none() {
                held.after = host().and_then(Host::make_prelude);
            }
            Some(record_after(&held, &self.after))
        };
        RecordedPrelude { list, after }
    }
}

fn record_after(held: &PreludeState, barriers: &[D3D12_RESOURCE_BARRIER]) -> ID3D12CommandList {
    let (allocator, list) = held.after.as_ref().unwrap_or_else(|| fail(format_args!("no list for a compute state handoff")));
    // SAFETY: this flight owns the allocator and the textures named by the barriers.
    let recorded = unsafe {
        allocator.Reset().and_then(|()| list.Reset(allocator, None)).and_then(|()| {
            gpu_begin!(list, Ours, "state epilogue", false);
            #[cfg(feature = "diagnostics")]
            let timed = crate::cardmeter::begin_pass(list, crate::cardmeter::Pass::PreludeBarriers);
            crate::barstat::rb(list, barriers);
            #[cfg(feature = "diagnostics")]
            crate::cardmeter::end(list, timed);
            gpu_close!(list)?;
            list.cast()
        })
    };
    recorded.unwrap_or_else(|e| fail(format_args!("a compute state handoff did not record ({e})")))
}

pub(super) type TileBatches = Vec<(usize, Vec<crate::pandora_pagetiles::TileCall>)>;

/// One batch of CPU-supplied pages and their reserved window edits.
pub(super) struct PagePublication {
    pub(super) tiles: Vec<crate::pandora_pagetiles::TileCall>,
    pub(super) data: Option<crate::pandora_pagebuf::Published>,
}

/// Mapping calls can be the only owners of a reserved resource and heap.
/// Queue submission consumes their argument arrays synchronously, but the
/// mapping still references both objects until the packet's fence completes.
#[derive(Default)]
pub(super) struct TileFlights(Mutex<Vec<(super::pandora_async_compute::NativeWait, TileBatches)>>);

impl TileFlights {
    pub(super) fn submitted(&self, point: Option<super::pandora_async_compute::NativeWait>, tiles: TileBatches) {
        if let Some(point) = point && !tiles.is_empty() {
            // SAFETY: the completion point retains its queue fence.
            let done = unsafe { point.fence.GetCompletedValue() };
            if !super::fence_reached(done, point.value) {
                self.0.lock().unwrap_or_else(|e| e.into_inner()).push((point, tiles));
            }
        }
    }

    pub(super) fn reclaim(&self) {
        let mut pending = self.0.lock().unwrap_or_else(|e| e.into_inner());
        let completed: Vec<_> = pending.extract_if(.., |(point, _)| {
            // SAFETY: each packet retains its queue fence until retirement.
            super::fence_reached(unsafe { point.fence.GetCompletedValue() }, point.value)
        }).collect();
        drop(pending);
        drop(completed);
    }
}

pub(super) struct RecordedPrelude {
    pub(super) list: ID3D12CommandList,
    pub(super) after: Option<ID3D12CommandList>,
}

/// Wrapper allowing disjoint [`PreludePlan`] values to be recorded in parallel
/// on worker threads. Each plan owns its own [`PreludeState`] allocator and
/// command list, and every resource referenced by its barriers is kept alive
/// by the owning submission flight.
pub(super) struct SendPreludePlan(pub(super) PreludePlan);

// SAFETY: D3D12 command list recording is free-threaded across distinct
// allocators/command lists, and all resources referenced by raw barrier
// pointers in `PreludePlan` are kept alive for the duration of the submission.
unsafe impl Send for SendPreludePlan {}

pub(super) struct SendRecordedPrelude(pub(super) RecordedPrelude);

// SAFETY: `ID3D12CommandList` is a free-threaded COM interface and ownership
// is transferred back to the submitting thread before submission.
unsafe impl Send for SendRecordedPrelude {}

static DIRECT_CALLS: AtomicU64 = AtomicU64::new(0);
static DIRECT_LISTS: AtomicU64 = AtomicU64::new(0);
static COPY_CALLS: AtomicU64 = AtomicU64::new(0);
static COPY_LISTS: AtomicU64 = AtomicU64::new(0);

/// # Safety
/// Caller orders the queue and holds the closed lists through retirement.
pub(super) unsafe fn execute(queue: &ID3D12CommandQueue, lists: &[Option<ID3D12CommandList>], copy: bool) {
    before_send(queue);
    let executing = crate::timeline::span("queue: ExecuteCommandLists");
    #[cfg(feature = "diagnostics")]
    let trace = if crate::cpu_frame::enabled() {
        use windows::core::Interface;
        let main = super::host_made().is_some_and(|host| host.queue.as_raw() == queue.as_raw());
        crate::cpu_frame::span(crate::cpu_frame::Event::Execute, u64::from(main), lists.len() as u64)
    } else {
        None
    };
    // SAFETY: the caller's.
    unsafe { gpu_execute!(queue, lists) };
    #[cfg(feature = "diagnostics")]
    drop(trace);
    executing.end();
    let (calls, count) = if copy { (&COPY_CALLS, &COPY_LISTS) } else { (&DIRECT_CALLS, &DIRECT_LISTS) };
    calls.fetch_add(1, Ordering::Relaxed);
    count.fetch_add(lists.len() as u64, Ordering::Relaxed);
}

#[cfg(test)]
pub(super) fn direct_execute_calls() -> u64 {
    DIRECT_CALLS.load(Ordering::Relaxed)
}

pub(super) fn line(frames: f64) {
    let take = |counter: &AtomicU64| counter.swap(0, Ordering::Relaxed) as f64;
    let direct = take(&DIRECT_CALLS);
    let direct_lists = take(&DIRECT_LISTS);
    let copies = take(&COPY_CALLS);
    let copy_lists = take(&COPY_LISTS);
    tracing::info!(
        direct_execute_per_frame = direct / frames,
        direct_lists_per_execute = direct_lists / direct.max(1.0),
        copy_execute_per_frame = copies / frames,
        copy_lists_per_execute = copy_lists / copies.max(1.0),
        "host submission calls"
    );
}

/// The list positions already account for prepended diagnostics stamps.
pub(super) struct Edges<'a> {
    pub(super) cuts: &'a [usize],
    pub(super) tiles: &'a [(usize, Vec<crate::pandora_pagetiles::TileCall>)],
    pub(super) pages: Vec<PagePublication>,
}

/// Issue the direct-queue operations for an ordered packet.
///
/// SAFETY: the owner holds all list resources through `value`, and has
/// exclusive use of the queue for this ordered batch. The lists are closed.
pub(super) unsafe fn send(
    queue: &ID3D12CommandQueue, sync: Option<ID3D12CommandList>, lists: &[Option<ID3D12CommandList>],
    edges: Edges<'_>,
    fence: &ID3D12Fence, value: u64,
) -> windows::core::Result<()> {
    debug_assert!(edges.pages.is_empty());
    #[cfg(feature = "diagnostics")]
    let _calls = crate::copystat::SubmitStage::QueueCalls.measure();
    // SAFETY: the caller holds queue order and every list is closed.
    let mut execute = |lists: &[Option<ID3D12CommandList>]| unsafe { execute(queue, lists, false) };
    if let Some(sync) = sync {
        // Keep the upload's Execute boundary (D3D12 buffer decay).
        execute(&[Some(sync)]);
    }
    let mut from = 0;
    for to in edges.cuts.iter().copied().chain([lists.len()]) {
        crate::pandora_pagetiles::send_ordered(queue, lists, from, to, edges.tiles, &mut execute);
        from = to;
    }
    let _signalling = crate::timeline::span("queue: Signal");
    // SAFETY: the caller reserves monotonically increasing flight values.
    unsafe { queue.Signal(fence, value) }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pandora_pagetiles::{Pool, Region, TileCall};

    #[derive(Clone)]
    struct Heap(ID3D12Heap);

    impl AsRef<ID3D12Heap> for Heap {
        fn as_ref(&self) -> &ID3D12Heap {
            &self.0
        }
    }

    fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: 16,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            ..Default::default()
        };
        let mut resource = None;
        // SAFETY: a valid buffer description and an out pointer of our own.
        unsafe {
            device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() },
                D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut resource,
            ).unwrap();
        }
        resource.unwrap()
    }

    fn record(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE, commands: impl FnOnce(&ID3D12GraphicsCommandList)) -> (ID3D12CommandAllocator, ID3D12CommandList) {
        // SAFETY: ordinary D3D12 creation and recording on our device.
        unsafe {
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None).unwrap();
            commands(&list);
            list.Close().unwrap();
            (allocator, list.cast().unwrap())
        }
    }

    #[test]
    fn host_submission_keeps_tile_and_fence_order_with_debug_layer() {
        const CHILD: &str = "VICTORY_SUBMIT_ORDER_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            // Enabling the debug layer is process-wide. Other tests may
            // already have made devices on their threads.
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "host::pandora_submitwork::tests::host_submission_keeps_tile_and_fence_order_with_debug_layer", "--nocapture"])
                .env(CHILD, "1")
                .status().unwrap();
            assert!(status.success());
            return;
        }

        // SAFETY: the child owns the devices, mappings and event; it keeps
        // the heap, resources and all six allocators until the fence.
        unsafe {
            let mut debug: Option<ID3D12Debug> = None;
            if D3D12GetDebugInterface(&mut debug).is_err() || debug.is_none() {
                eprintln!("SKIPPED: D3D12 debug layer unavailable");
                return;
            }
            debug.unwrap().EnableDebugLayer();
            let Ok(warp) = warp_adapter() else {
                eprintln!("SKIPPED: WARP adapter unavailable");
                return;
            };
            let mut device: Option<ID3D12Device> = None;
            if D3D12CreateDevice(&warp, D3D_FEATURE_LEVEL_12_0, &mut device).is_err() {
                eprintln!("SKIPPED: WARP D3D12 feature level 12_0 unavailable");
                return;
            }
            let device = device.unwrap();
            let info: ID3D12InfoQueue = device.cast().unwrap();
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32).unwrap();
            if options.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0 {
                eprintln!("SKIPPED: WARP tiled buffers unavailable");
                return;
            }
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();

            const TILE: u64 = 64 << 10;
            let reserved = crate::pandora_pagebuf::reserved_buffer(&device, TILE, D3D12_RESOURCE_FLAG_NONE).unwrap();
            let mut heap: Option<ID3D12Heap> = None;
            device.CreateHeap(&D3D12_HEAP_DESC {
                SizeInBytes: 2 * TILE,
                Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                Flags: D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS,
                ..Default::default()
            }, &mut heap).unwrap();
            let mut pool = Pool::kept(2);
            pool.add_heap(Heap(heap.unwrap()));
            let mapped_for_label = crate::pandora_pagebuf::reserved_buffer(&device, TILE, D3D12_RESOURCE_FLAG_NONE).unwrap();
            super::super::pandora_async_compute::tests::page_publication_can_precede_a_forward_label(
                &device, [0, 1].map(|index| crate::pandora_pagetiles::calls(
                    &mapped_for_label, &pool, &[Region { mip: 0, x: 0, y: 0, count: 1, to: Some((0, index)) }],
                )),
            );
            let tile = |index| -> Vec<TileCall> {
                crate::pandora_pagetiles::calls(&reserved, &pool, &[Region { mip: 0, x: 0, y: 0, count: 1, to: Some((0, index)) }])
            };

            let upload = buffer(&device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
            let card = buffer(&device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON);
            let back = buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
            let mut mapped = std::ptr::null_mut();
            upload.Map(0, None, Some(&mut mapped)).unwrap();
            let expected = [17u32, 29u32, 17u32];
            mapped.cast::<u32>().write(expected[0]);
            mapped.cast::<u32>().add(1).write(expected[1]);
            upload.Unmap(0, None);
            let (_sync_allocator, sync) = record(&device, D3D12_COMMAND_LIST_TYPE_DIRECT, |list| list.CopyBufferRegion(&card, 0, &upload, 0, 8));

            let encoder = |offset| {
                let (device, card, reserved) = (device.clone(), card.clone(), reserved.clone());
                move || record(&device, D3D12_COMMAND_LIST_TYPE_DIRECT, |list| {
                    list.CopyBufferRegion(&reserved, 0, &card, offset, 4);
                    crate::barstat::rb(list, &[transition(&reserved, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                })
            };
            let (_write_a, first) = encoder(0)();
            let (_write_b, second) = encoder(4)();

            let sample = |offset| record(&device, D3D12_COMMAND_LIST_TYPE_DIRECT, |list| list.CopyBufferRegion(&back, offset, &reserved, 0, 4));
            let (_first_allocator, sample_a) = sample(0);
            let (_second_allocator, sample_b) = sample(4);
            let (_tail_allocator, compare) = sample(8);
            let lists = [Some(first), Some(sample_a), Some(second), Some(sample_b), Some(compare)];
            // Write A, write B after remapping, then read A again.
            queue.Wait(&gate, 1).unwrap();
            let tiles = vec![(0, tile(0)), (2, tile(1)), (4, tile(0))];
            send(&queue, Some(sync), &lists, Edges { cuts: &[2], tiles: &tiles, pages: Vec::new() }, &fence, 1).unwrap();
            let flights = TileFlights::default();
            flights.submitted(Some(super::super::pandora_async_compute::NativeWait { fence: fence.clone(), value: 1 }), tiles);
            drop(reserved);
            drop(pool);
            flights.reclaim();
            assert_eq!(flights.0.lock().unwrap().len(), 1);
            assert_eq!(fence.GetCompletedValue(), 0);
            gate.Signal(1).unwrap();
            let event = CreateEventW(None, false, false, None).unwrap();
            fence.SetEventOnCompletion(1, event).unwrap();
            let waited = WaitForSingleObject(event, 30_000);
            windows::Win32::Foundation::CloseHandle(event).unwrap();
            assert_eq!(waited, WAIT_OBJECT_0);
            device.GetDeviceRemovedReason().unwrap();
            assert_eq!(fence.GetCompletedValue(), 1);
            flights.reclaim();
            assert!(flights.0.lock().unwrap().is_empty());
            back.Map(0, None, Some(&mut mapped)).unwrap();
            assert_eq!(std::slice::from_raw_parts(mapped.cast::<u32>(), 3), expected);
            back.Unmap(0, None);
            for i in 0..info.GetNumStoredMessages() {
                let mut bytes = 0;
                info.GetMessage(i, None, &mut bytes).unwrap();
                let mut storage = vec![0u64; bytes.div_ceil(8)];
                let message = storage.as_mut_ptr().cast::<D3D12_MESSAGE>();
                info.GetMessage(i, Some(message), &mut bytes).unwrap();
                if (*message).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                    let description = std::slice::from_raw_parts((*message).pDescription, (*message).DescriptionByteLength);
                    panic!("D3D12 debug layer: {}", String::from_utf8_lossy(description));
                }
            }
        }
        eprintln!("D3D12 debug layer checked the worker submission");
    }
}
