//! Recorder lists executed on WARP, each test in a child process with the D3D12 debug layer on
//! when it is installed (it is process-wide). A minimal submit owner stands in for phase 4:
//! fixup barriers from [`CommittedStates`] in a small list before each recorded list, one
//! `ExecuteCommandLists`, a fence value, and a [`RetireQueue`].

use super::tests::{Fx, RT_FORMAT, fixture_on, make_buffer, make_texture, warp_device};
use super::*;
use windows::Win32::Foundation::{HANDLE, RECT};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

const CHILD: &str = "VICTORY_NATIVE_REC_CHILD";

/// In the parent: runs `name` again in a child process and checks it passed (returns false).
/// In the child: turns the debug layer on and returns true.
fn in_child(name: &str) -> bool {
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("pandora_native_rec::warp_tests::{name}"), "--nocapture", "--test-threads=1"])
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(status.success(), "{name} failed in its child process");
        return false;
    }
    let mut debug: Option<ID3D12Debug> = None;
    // SAFETY: before any device of this process exists.
    unsafe {
        if D3D12GetDebugInterface(&mut debug).is_ok()
            && let Some(d) = &debug
        {
            d.EnableDebugLayer();
            eprintln!("{name}: D3D12 debug layer on");
        } else {
            eprintln!("{name}: D3D12 debug layer not installed; running without it");
        }
    }
    true
}

/// A device, a queue and the stand-in submit owner.
struct Gpu {
    fx: Fx,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
    event: HANDLE,
    info: Option<ID3D12InfoQueue>,
    pool: Arc<ListPool>,
    fixup_pool: Arc<ListPool>,
    committed: CommittedStates,
    in_flight: RetireQueue<(ClosedList<NativeList>, Option<NativeList>)>,
    /// Calls made by fixup lists.
    fixup_counts: ApiCounts,
}

impl Gpu {
    fn new() -> Option<Self> {
        let fx = fixture_on(warp_device())?;
        // SAFETY: plain object creation on our device.
        unsafe {
            let queue: ID3D12CommandQueue = fx.device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).ok()?;
            let fence: ID3D12Fence = fx.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            let info: Option<ID3D12InfoQueue> = fx.device.cast().ok();
            if let Some(q) = &info {
                q.ClearStoredMessages();
            }
            let pool = ListPool::new(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            let fixup_pool = ListPool::new(&fx.device, D3D12_COMMAND_LIST_TYPE_DIRECT);
            Some(Self {
                fx,
                queue,
                fence,
                value: 0,
                event,
                info,
                pool,
                fixup_pool,
                committed: CommittedStates::default(),
                in_flight: RetireQueue::default(),
                fixup_counts: ApiCounts::default(),
            })
        }
    }

    fn device(&self) -> &ID3D12Device {
        &self.fx.device
    }

    fn recorder(&self, bindings: Option<Box<dyn BindingSource>>) -> Recorder<ListSink> {
        Recorder::new(1, bindings)
    }

    /// Fixes up, executes in one call (after `gate` when given) and signals; returns the value.
    fn submit(&mut self, lists: Vec<ClosedList<NativeList>>, gate: Option<(&ID3D12Fence, u64)>) -> u64 {
        let mut pairs = Vec::new();
        let mut barriers = Vec::new();
        for list in lists {
            barriers.clear();
            self.committed.fixups(&list.states, &mut barriers);
            let fixup = (!barriers.is_empty()).then(|| {
                let mut sink = self.fixup_pool.checkout().unwrap();
                sink.barriers(&barriers);
                let native = sink.finish().unwrap();
                for (i, c) in native.counts.calls.iter().enumerate() {
                    self.fixup_counts.calls[i] += c;
                }
                self.fixup_counts.barrier_elements += native.counts.barrier_elements;
                native
            });
            barriers.clear();
            pairs.push((list, fixup));
        }
        let mut cmds: Vec<Option<ID3D12CommandList>> = Vec::new();
        for (list, fixup) in &pairs {
            if let Some(f) = fixup {
                cmds.push(f.command_list());
            }
            cmds.push(list.list.command_list());
        }
        self.value += 1;
        // SAFETY: the lists are closed; they and every resource they name stay alive in
        // `in_flight` until the fence passes `value`.
        unsafe {
            if let Some((fence, v)) = gate {
                self.queue.Wait(fence, v).unwrap();
            }
            self.queue.ExecuteCommandLists(&cmds);
            self.queue.Signal(&self.fence, self.value).unwrap();
        }
        self.committed.executed();
        for (list, _) in &pairs {
            list.published(self.value);
        }
        for pair in pairs {
            self.in_flight.push(self.value, pair);
        }
        self.value
    }

    fn wait(&self, value: u64) {
        // SAFETY: our fence and event.
        unsafe {
            self.fence.SetEventOnCompletion(value, self.event).unwrap();
            WaitForSingleObject(self.event, 30_000);
            assert!(self.fence.GetCompletedValue() >= value, "the GPU did not finish in 30 s");
        }
    }

    /// Retires every list whose fence value completed.
    fn retire(&mut self) -> usize {
        // SAFETY: a plain query.
        let done = unsafe { self.fence.GetCompletedValue() };
        self.in_flight.retire(done)
    }

    /// Debug layer errors so far.
    fn errors(&self) -> Vec<String> {
        let mut bad = Vec::new();
        let Some(q) = &self.info else { return bad };
        // SAFETY: messages read into buffers of the size `GetMessage` reports.
        unsafe {
            for i in 0..q.GetNumStoredMessages() {
                let mut size = 0;
                if q.GetMessage(i, None, &mut size).is_err() || size == 0 {
                    continue;
                }
                let mut buf = vec![0u64; size.div_ceil(8)];
                let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
                if q.GetMessage(i, Some(m), &mut size).is_ok() && (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                    let text = std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength);
                    bad.push(String::from_utf8_lossy(text).trim_end_matches('\0').to_string());
                }
            }
        }
        bad
    }

    fn assert_clean(&self) {
        // SAFETY: a plain query.
        unsafe { self.device().GetDeviceRemovedReason().unwrap() };
        let errors = self.errors();
        assert!(errors.is_empty(), "debug layer errors: {errors:#?}");
    }

    fn buffer(&self, size: u64) -> Arc<TrackedResource> {
        TrackedResource::buffer(ResourceId::next(), 1, make_buffer(self.device(), size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON))
    }

    fn readback(&self, size: u64) -> Arc<TrackedResource> {
        let r = make_buffer(self.device(), size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        TrackedResource::fixed_buffer(ResourceId::next(), 1, r, D3D12_RESOURCE_STATE_COPY_DEST)
    }

    fn upload(&self, bytes: &[u8]) -> Arc<TrackedResource> {
        let r = make_buffer(self.device(), bytes.len().max(256) as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut data = std::ptr::null_mut();
        // SAFETY: an upload buffer of at least `bytes.len()` bytes.
        unsafe {
            r.Map(0, None, Some(&mut data)).unwrap();
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), data.cast::<u8>(), bytes.len());
            r.Unmap(0, None);
        }
        TrackedResource::fixed_buffer(ResourceId::next(), 1, r, D3D12_RESOURCE_STATE_GENERIC_READ)
    }

    fn texture(&self, size: u32, samples: u32) -> Arc<TrackedResource> {
        TrackedResource::texture(ResourceId::next(), 1, make_texture(self.device(), size, 1, samples), 1, 1, 1, false)
    }

    fn heap(&self, kind: D3D12_DESCRIPTOR_HEAP_TYPE, n: u32, visible: bool) -> ID3D12DescriptorHeap {
        let flags = if visible { D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE } else { D3D12_DESCRIPTOR_HEAP_FLAG_NONE };
        // SAFETY: plain heap creation.
        unsafe { self.device().CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: kind, NumDescriptors: n, Flags: flags, NodeMask: 0 }).unwrap() }
    }

    fn query_heap(&self, kind: D3D12_QUERY_HEAP_TYPE, n: u32) -> ID3D12QueryHeap {
        let mut heap: Option<ID3D12QueryHeap> = None;
        // SAFETY: plain heap creation.
        unsafe {
            self.device().CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: kind, Count: n, NodeMask: 0 }, &mut heap).unwrap();
        }
        heap.unwrap()
    }

    fn rtv(&self, heap: &ID3D12DescriptorHeap, index: u32, texture: &TrackedResource) -> D3D12_CPU_DESCRIPTOR_HANDLE {
        // SAFETY: a descriptor inside our heap.
        unsafe {
            let step = self.device().GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let handle = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: heap.GetCPUDescriptorHandleForHeapStart().ptr + step * index as usize };
            self.device().CreateRenderTargetView(&texture.resource, None, handle);
            handle
        }
    }
}

/// Words of a readback buffer.
fn read_words(res: &TrackedResource, words: usize) -> Vec<u32> {
    let mut data = std::ptr::null_mut();
    // SAFETY: a mapped readback buffer at least `words` long.
    unsafe {
        res.resource.Map(0, Some(&D3D12_RANGE { Begin: 0, End: words * 4 }), Some(&mut data)).unwrap();
        let out = std::slice::from_raw_parts(data.cast::<u32>(), words).to_vec();
        res.resource.Unmap(0, Some(&D3D12_RANGE::default()));
        out
    }
}

fn footprint(offset: u64, size: u32) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: offset,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: RT_FORMAT, Width: size, Height: size, Depth: 1, RowPitch: 256 },
    }
}

fn floats(v: [f32; 4]) -> [u32; 4] {
    v.map(f32::to_bits)
}

/// UAV clear -> compute writes arguments -> indirect dispatch with a root constant per record
/// -> a direct dispatch whose constant the indirect overwrote -> copies to readback.
#[test]
fn warp_uav_to_indirect_with_root_constants() {
    if !in_child("warp_uav_to_indirect_with_root_constants") {
        return;
    }
    let Some(mut gpu) = Gpu::new() else { return };
    let (args, out, back) = (gpu.buffer(256), gpu.buffer(256), gpu.readback(512));
    let visible = gpu.heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, true);
    let cpu_only = gpu.heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 1, false);
    // SAFETY: descriptors in our heaps for our buffer.
    let (gpu_handle, cpu_handle) = unsafe {
        let desc = D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_UINT,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 { Buffer: D3D12_BUFFER_UAV { FirstElement: 0, NumElements: 64, ..Default::default() } },
        };
        gpu.device().CreateUnorderedAccessView(&out.resource, None, Some(&desc), visible.GetCPUDescriptorHandleForHeapStart());
        gpu.device().CreateUnorderedAccessView(&out.resource, None, Some(&desc), cpu_only.GetCPUDescriptorHandleForHeapStart());
        (visible.GetGPUDescriptorHandleForHeapStart(), cpu_only.GetCPUDescriptorHandleForHeapStart())
    };
    let sig = CommandSignature::new(
        gpu.device(),
        0x51,
        &[IndirectArg::Constant { param: 0, offset: 0, words: 1 }, IndirectArg::Dispatch],
        16,
        Some(&gpu.fx.c_layout),
    )
    .unwrap();
    let c = BindPoint::Compute;
    let mut rec = gpu.recorder(None);
    rec.begin(gpu.pool.checkout().unwrap());
    rec.set_descriptor_heaps(std::slice::from_ref(&visible));
    rec.clear_uav(gpu_handle, cpu_handle, &out, Subs::All, [7; 4], false, &[]);
    rec.uav_barrier(Some(&out));
    rec.set_pipeline(&gpu.fx.c_args);
    rec.set_root_view(c, 1, RootParam::Uav, &args, 0, true);
    rec.dispatch(1, 1, 1);
    rec.set_pipeline(&gpu.fx.c_store);
    rec.set_root_view(c, 1, RootParam::Uav, &out, 0, true);
    rec.set_root_constants(c, 0, 0, &[103]);
    // Records: constant 100+i, groups (1,1,1): out[i] = 2 * (100 + i).
    rec.execute_indirect(&sig, 3, &args, 0, None);
    // The indirect left 102 in the parameter; the recorder must put 103 back: group 1 writes
    // out[16 + 3] = 206 (a stale 102 would write out[16 + 2]).
    rec.dispatch(2, 1, 1);
    rec.copy_buffer(&back, 0, &out, 0, 256);
    rec.copy_buffer(&back, 256, &args, 0, 48);
    let closed = rec.close().unwrap();
    let stats = closed.stats;
    let counts = closed.list.counts;
    let value = gpu.submit(vec![closed], None);
    gpu.wait(value);
    gpu.assert_clean();
    let words = read_words(&back, 128);
    let mut expected = vec![7u32; 64];
    expected[0] = 200;
    expected[1] = 202;
    expected[2] = 204;
    expected[16 + 3] = 206;
    expected[3] = 206; // group 0 of the direct dispatch
    assert_eq!(words[..64], expected[..], "out");
    for i in 0..3 {
        assert_eq!(words[64 + i * 4..64 + i * 4 + 4], [100 + i as u32, 1, 1, 1], "argument record {i}");
    }
    // Batches: [uav:out] (first UAV use) before the clear, [uav:out, uav:args (first UAV use)]
    // before the argument writer, [args UAV->INDIRECT] before the indirect, [out UAV->COPY_SOURCE]
    // and [args INDIRECT->INDIRECT|COPY_SOURCE] before each copy.
    assert_eq!((stats.barrier_calls, stats.barrier_elements), (5, 6));
    assert_eq!(stats.track.first_use_uav, 2);
    assert_eq!(counts.get(Api::ResourceBarrier), 5);
    assert_eq!(counts.get(Api::SetRootConstants), 3, "103 before the indirect, 103 again after it, and the writer's 0");
    assert_eq!(gpu.fixup_counts.total(), 0, "buffers promote from COMMON");
    eprintln!("uav->indirect list: {counts:?}");
}

/// Draws, copies between them, MSAA resolve, timestamp and occlusion queries.
#[test]
fn warp_draws_copies_resolve_and_queries() {
    if !in_child("warp_draws_copies_resolve_and_queries") {
        return;
    }
    let Some(mut gpu) = Gpu::new() else { return };
    const SIZE: u32 = 8;
    let (target, msaa, resolved) = (gpu.texture(SIZE, 1), gpu.texture(SIZE, 4), gpu.texture(SIZE, 1));
    let rtvs = gpu.heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, false);
    let (rtv_target, rtv_msaa) = (gpu.rtv(&rtvs, 0, &target), gpu.rtv(&rtvs, 1, &msaa));
    let pixels = gpu.readback(3 * 2048);
    let results = gpu.readback(256);
    let timestamps = gpu.query_heap(D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 2);
    let occlusion = gpu.query_heap(D3D12_QUERY_HEAP_TYPE_OCCLUSION, 1);
    let g = BindPoint::Graphics;
    let vp = D3D12_VIEWPORT { Width: SIZE as f32, Height: SIZE as f32, MaxDepth: 1.0, ..Default::default() };
    let sc = RECT { left: 0, top: 0, right: SIZE as i32, bottom: SIZE as i32 };
    let mut rec = gpu.recorder(None);
    rec.begin(gpu.pool.checkout().unwrap());
    rec.timestamp(&timestamps, 0);
    rec.clear_rtv(rtv_target, &target, Subs::All, [0.0, 0.0, 0.0, 1.0], &[]);
    rec.set_pipeline(&gpu.fx.g[0]);
    rec.set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    rec.set_viewports(&[vp]);
    rec.set_scissors(&[sc]);
    rec.set_render_targets(&[RenderTarget { rtv: rtv_target, resource: target.clone(), subs: Subs::All }], None);
    rec.set_root_constants(g, 0, 0, &floats([1.0, 0.0, 0.0, 1.0]));
    rec.begin_query(&occlusion, D3D12_QUERY_TYPE_OCCLUSION, 0);
    rec.draw(3, 1, 0, 0);
    rec.end_query(&occlusion, D3D12_QUERY_TYPE_OCCLUSION, 0);
    rec.copy_texture(TextureCopy::Footprint(&pixels, footprint(0, SIZE)), [0; 3], TextureCopy::Subresource(&target, 0), None);
    // Still bound: the next draw brings it back to RENDER_TARGET by itself.
    rec.set_root_constants(g, 0, 0, &floats([0.0, 1.0, 0.0, 1.0]));
    rec.draw(3, 1, 0, 0);
    rec.copy_texture(TextureCopy::Footprint(&pixels, footprint(2048, SIZE)), [0; 3], TextureCopy::Subresource(&target, 0), None);
    rec.clear_rtv(rtv_msaa, &msaa, Subs::All, [0.0, 0.0, 1.0, 1.0], &[]);
    rec.resolve(&resolved, 0, &msaa, 0, RT_FORMAT);
    rec.copy_texture(TextureCopy::Footprint(&pixels, footprint(4096, SIZE)), [0; 3], TextureCopy::Subresource(&resolved, 0), None);
    rec.timestamp(&timestamps, 1);
    rec.resolve_queries(&timestamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &results, 0);
    rec.resolve_queries(&occlusion, D3D12_QUERY_TYPE_OCCLUSION, 0, 1, &results, 16);
    let closed = rec.close().unwrap();
    let stats = closed.stats;
    assert_eq!(closed.retained.query_heaps.len(), 2);
    let value = gpu.submit(vec![closed], None);
    gpu.wait(value);
    gpu.assert_clean();
    let px = read_words(&pixels, 3 * 512);
    assert_eq!(px[0], 0xFF0000FF, "first draw: red");
    assert_eq!(px[(SIZE as usize - 1) * 64 + SIZE as usize - 1], 0xFF0000FF, "first draw covers the target");
    assert_eq!(px[512], 0xFF00FF00, "second draw after the copy: green");
    assert_eq!(px[1024], 0xFFFF0000, "resolved MSAA clear: blue");
    let q = read_words(&results, 6);
    let (t0, t1, samples) = (u64::from(q[0]) | u64::from(q[1]) << 32, u64::from(q[2]) | u64::from(q[3]) << 32, u64::from(q[4]) | u64::from(q[5]) << 32);
    assert!(t1 >= t0, "timestamps {t0} {t1}");
    assert_eq!(samples, u64::from(SIZE * SIZE), "occlusion samples");
    // [target RT->COPY_SOURCE], [COPY_SOURCE->RT], [RT->COPY_SOURCE], [msaa RT->RESOLVE_SOURCE],
    // [resolved RESOLVE_DEST->COPY_SOURCE]: first uses go to the fixup list instead.
    assert_eq!((stats.barrier_calls, stats.barrier_elements), (5, 5));
    assert_eq!(gpu.fixup_counts.get(Api::ResourceBarrier), 1);
    assert_eq!(gpu.fixup_counts.barrier_elements, 3, "COMMON -> first use of the three textures");
}

/// The live transfer sink clips a larger MSAA source to the engine's resolve rectangle.
#[test]
fn warp_engine_clipped_resolve() {
    if !in_child("warp_engine_clipped_resolve") {
        return;
    }
    let Some(mut gpu) = Gpu::new() else { return };
    const SIZE: u32 = 4;
    let msaa = gpu.texture(8, 4);
    let resolved = gpu.texture(SIZE, 1);
    let back = gpu.readback(u64::from(SIZE) * 256);
    let rtvs = gpu.heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false);
    let rtv = gpu.rtv(&rtvs, 0, &msaa);
    let rect = RECT { left: 1, top: 1, right: 5, bottom: 5 };
    let mut rec = gpu.recorder(None);
    rec.begin_shared_engine(gpu.pool.checkout().unwrap());
    let sink = rec.engine_commands().unwrap();
    use crate::host::transition;
    sink.barriers(&[transition(&msaa.resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RENDER_TARGET)]);
    sink.clear_rtv(rtv, [0.0, 0.0, 0.0, 1.0], &[]);
    sink.clear_rtv(rtv, [0.0, 0.0, 1.0, 1.0], &[rect]);
    sink.barriers(&[
        transition(&msaa.resource, D3D12_RESOURCE_STATE_RENDER_TARGET, D3D12_RESOURCE_STATE_RESOLVE_SOURCE),
        transition(&resolved.resource, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_RESOLVE_DEST),
    ]);
    sink.title_resolve_region((&resolved.resource, 0), (&msaa.resource, 0), &rect, RT_FORMAT).unwrap();
    sink.barriers(&[transition(&resolved.resource, D3D12_RESOURCE_STATE_RESOLVE_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
    let src = texture_location(&TextureCopy::Subresource(&resolved, 0));
    let dst = texture_location(&TextureCopy::Footprint(&back, footprint(0, SIZE)));
    sink.copy_texture(&dst, [0; 3], &src, None);
    let closed = rec.close().unwrap();
    assert_eq!(closed.list.counts.get(Api::Resolve), 1);
    let value = gpu.submit(vec![closed], None);
    gpu.wait(value);
    gpu.assert_clean();
    let pixels = read_words(&back, SIZE as usize * 64);
    for row in pixels.chunks_exact(64) {
        assert_eq!(&row[..SIZE as usize], &[0xFFFF0000; SIZE as usize]);
    }
}

/// Closed lists keep their allocator, list and resources until their fence passes.
#[test]
fn warp_retirement_by_fence_recycles_allocators_and_releases_resources() {
    if !in_child("warp_retirement_by_fence_recycles_allocators_and_releases_resources") {
        return;
    }
    let Some(mut gpu) = Gpu::new() else { return };
    let (a, b) = (gpu.buffer(256), gpu.buffer(256));
    // SAFETY: plain fence creation.
    let gate: ID3D12Fence = unsafe { gpu.device().CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
    let mut rec = gpu.recorder(None);
    let record = |gpu: &mut Gpu, rec: &mut Recorder<ListSink>| {
        rec.begin(gpu.pool.checkout().unwrap());
        rec.copy_buffer(&b, 0, &a, 0, 256);
        rec.close().unwrap()
    };
    let one = record(&mut gpu, &mut rec);
    let two = record(&mut gpu, &mut rec);
    assert_eq!((one.epoch, two.epoch), (1, 2));
    assert_eq!(gpu.pool.created(), 2, "the first list is not back yet: a second pair");
    let _ = gpu.submit(vec![one], Some((&gate, 1)));
    let last = gpu.submit(vec![two], None);
    assert_eq!(gpu.retire(), 0, "the GPU waits on the gate: nothing retires");
    assert_eq!(gpu.pool.free_count(), 0);
    assert!(Arc::strong_count(&a) >= 3, "both lists keep the source alive");
    // SAFETY: our fence.
    unsafe { gate.Signal(1).unwrap() };
    gpu.wait(last);
    assert_eq!(gpu.retire(), 2);
    assert_eq!(gpu.pool.free_count(), 2, "both pairs back in the pool");
    assert_eq!(Arc::strong_count(&a), 1, "references released at retirement");
    let three = record(&mut gpu, &mut rec);
    assert_eq!(gpu.pool.created(), 2, "a retired pair was reused");
    let value = gpu.submit(vec![three], None);
    gpu.wait(value);
    assert_eq!(gpu.retire(), 1);
    gpu.assert_clean();
}

/// The binding source of the synthetic frame: one table per material, the material textures
/// (and the first pass's target in the second pass) as sampled accesses.
struct FrameBindings {
    material: Arc<std::sync::atomic::AtomicU32>,
    pass: Arc<std::sync::atomic::AtomicU32>,
    tables: Vec<u64>,
    materials: Vec<Arc<TrackedResource>>,
    first_target: Arc<TrackedResource>,
}

struct FrameSnapshot {
    key: u64,
    layout: u64,
    args: Vec<RootArg>,
    accesses: Vec<Access>,
}

impl BindingSnapshot for FrameSnapshot {
    fn key(&self) -> u64 {
        self.key
    }
    fn layout_key(&self) -> u64 {
        self.layout
    }
    fn root_args(&self) -> &[RootArg] {
        &self.args
    }
    fn accesses(&self) -> &[Access] {
        &self.accesses
    }
}

const SAMPLED: State = D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0);

impl BindingSource for FrameBindings {
    fn materialize(&mut self, _: BindPoint, layout: &RootLayout, _: u8) -> Option<Arc<dyn BindingSnapshot>> {
        let m = self.material.load(std::sync::atomic::Ordering::Relaxed) as usize;
        let pass = self.pass.load(std::sync::atomic::Ordering::Relaxed);
        let sampled = |r: &Arc<TrackedResource>| Access { resource: r.clone(), subs: Subs::All, state: SAMPLED, write: false };
        let mut accesses = vec![sampled(&self.materials[m])];
        if pass == 1 {
            accesses.push(sampled(&self.first_target));
        }
        Some(Arc::new(FrameSnapshot {
            key: (u64::from(pass) << 32) | m as u64,
            layout: layout.key,
            args: vec![RootArg::Unbound, RootArg::Unbound, RootArg::Table(self.tables[m])],
            accesses,
        }))
    }
}

/// What the synthetic frame needs.
struct Frame {
    draws: u32,
    targets: [Arc<TrackedResource>; 2],
    rtvs: [D3D12_CPU_DESCRIPTOR_HANDLE; 2],
    _rtv_heap: ID3D12DescriptorHeap,
    materials: Vec<Arc<TrackedResource>>,
    tables: Vec<u64>,
    heap: ID3D12DescriptorHeap,
    /// Per-draw data: one 256-byte range per draw in an upload ("ReBAR") buffer, bound per draw.
    per_draw: Arc<TrackedResource>,
    ib: Arc<TrackedResource>,
    vb: Arc<TrackedResource>,
    indices: Arc<TrackedResource>,
    back: Arc<TrackedResource>,
}

const FRAME_SIZE: u32 = 16;

impl Frame {
    fn new(gpu: &Gpu, draws: u32) -> Self {
        let targets = [gpu.texture(FRAME_SIZE, 1), gpu.texture(FRAME_SIZE, 1)];
        let rtv_heap = gpu.heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 2, false);
        let rtvs = [gpu.rtv(&rtv_heap, 0, &targets[0]), gpu.rtv(&rtv_heap, 1, &targets[1])];
        let heap = gpu.heap(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, 4, true);
        let materials: Vec<_> = (0..4).map(|_| gpu.texture(4, 1)).collect();
        // SAFETY: SRVs in our heap.
        let tables = unsafe {
            let step = gpu.device().GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);
            let cpu = heap.GetCPUDescriptorHandleForHeapStart();
            let gpu_start = heap.GetGPUDescriptorHandleForHeapStart();
            (0..4u32)
                .map(|i| {
                    let at = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu.ptr + (step * i) as usize };
                    gpu.device().CreateShaderResourceView(&materials[i as usize].resource, None, at);
                    gpu_start.ptr + u64::from(step * i)
                })
                .collect()
        };
        Frame {
            draws,
            targets,
            rtvs,
            _rtv_heap: rtv_heap,
            materials,
            tables,
            heap,
            per_draw: gpu.upload(&vec![0u8; draws as usize * 256]),
            ib: gpu.buffer(256),
            vb: gpu.buffer(256),
            indices: gpu.upload(&[0, 0, 1, 0, 2, 0]),
            back: gpu.readback(4096),
        }
    }

    fn color(&self, pass: u32, draw: u32) -> [u32; 4] {
        floats([draw as f32 / self.draws as f32, pass as f32, 0.0, 1.0])
    }
}

/// The frame through the native recorder: the engine calls every setter before every draw.
fn native_frame(gpu: &Gpu, frame: &Frame) -> ClosedList<NativeList> {
    let material = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let pass_now = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let bindings = FrameBindings {
        material: material.clone(),
        pass: pass_now.clone(),
        tables: frame.tables.clone(),
        materials: frame.materials.clone(),
        first_target: frame.targets[0].clone(),
    };
    let mut rec = gpu.recorder(Some(Box::new(bindings)));
    rec.begin(gpu.pool.checkout().unwrap());
    rec.copy_buffer(&frame.ib, 0, &frame.indices, 0, 6);
    let per_pass = frame.draws / 2;
    let vp = D3D12_VIEWPORT { Width: FRAME_SIZE as f32, Height: FRAME_SIZE as f32, MaxDepth: 1.0, ..Default::default() };
    let sc = RECT { left: 0, top: 0, right: FRAME_SIZE as i32, bottom: FRAME_SIZE as i32 };
    for pass in 0..2u32 {
        pass_now.store(pass, std::sync::atomic::Ordering::Relaxed);
        rec.mark_lanes(BindPoint::Graphics, 0b1);
        let target = &frame.targets[pass as usize];
        rec.clear_rtv(frame.rtvs[pass as usize], target, Subs::All, [0.0; 4], &[]);
        let mut last_material = u32::MAX;
        for d in 0..per_pass {
            let m = d * 4 / per_pass;
            rec.set_descriptor_heaps(std::slice::from_ref(&frame.heap));
            rec.set_pipeline(&gpu.fx.g[m as usize]);
            if m != last_material {
                material.store(m, std::sync::atomic::Ordering::Relaxed);
                rec.mark_lanes(BindPoint::Graphics, 0b1);
                last_material = m;
            }
            rec.set_root_constants(BindPoint::Graphics, 0, 0, &frame.color(pass, d));
            let range = u64::from(pass * per_pass + d) * 256;
            rec.set_root_view(BindPoint::Graphics, 1, RootParam::Cbv, &frame.per_draw, range, false);
            rec.set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            rec.set_viewports(&[vp]);
            rec.set_scissors(&[sc]);
            rec.set_render_targets(&[RenderTarget { rtv: frame.rtvs[pass as usize], resource: target.clone(), subs: Subs::All }], None);
            rec.set_vertex_buffers(0, &[Some(VertexBuffer { resource: frame.vb.clone(), offset: 0, size: 256, stride: 16 })]);
            rec.set_index_buffer(Some(IndexBuffer { resource: frame.ib.clone(), offset: 0, size: 6, format: DXGI_FORMAT_R16_UINT }));
            rec.set_blend_factor([1.0; 4]);
            rec.set_stencil_ref(0);
            rec.draw_indexed(3, 1, 0, 0, 0);
        }
    }
    rec.copy_texture(TextureCopy::Footprint(&frame.back, footprint(0, FRAME_SIZE)), [0; 3], TextureCopy::Subresource(&frame.targets[1], 0), None);
    rec.close().unwrap()
}

/// The same frame through a naive recorder: every setter goes to the list before every draw,
/// and every transition is its own `ResourceBarrier` call (states start from COMMON, so it
/// needs no fixup list).
fn naive_frame(gpu: &Gpu, frame: &Frame) -> NativeList {
    let mut sink = gpu.pool.checkout().unwrap();
    let mut states: std::collections::HashMap<ResourceId, State> = Default::default();
    let mut to = |sink: &mut ListSink, r: &Arc<TrackedResource>, s: State| {
        let cur = states.entry(r.id).or_insert(D3D12_RESOURCE_STATE_COMMON);
        if *cur != s {
            sink.barriers(&[transition_barrier(&r.resource, ALL, *cur, s, D3D12_RESOURCE_BARRIER_FLAG_NONE)]);
            *cur = s;
        }
    };
    let g = BindPoint::Graphics;
    to(&mut sink, &frame.ib, D3D12_RESOURCE_STATE_COPY_DEST);
    sink.copy_buffer(&frame.ib.resource, 0, &frame.indices.resource, 0, 6);
    let per_pass = frame.draws / 2;
    let vp = D3D12_VIEWPORT { Width: FRAME_SIZE as f32, Height: FRAME_SIZE as f32, MaxDepth: 1.0, ..Default::default() };
    let sc = RECT { left: 0, top: 0, right: FRAME_SIZE as i32, bottom: FRAME_SIZE as i32 };
    let vbv = D3D12_VERTEX_BUFFER_VIEW { BufferLocation: frame.vb.gpu_va, SizeInBytes: 256, StrideInBytes: 16 };
    let ibv = D3D12_INDEX_BUFFER_VIEW { BufferLocation: frame.ib.gpu_va, SizeInBytes: 6, Format: DXGI_FORMAT_R16_UINT };
    for pass in 0..2u32 {
        let target = &frame.targets[pass as usize];
        to(&mut sink, target, D3D12_RESOURCE_STATE_RENDER_TARGET);
        sink.clear_rtv(frame.rtvs[pass as usize], [0.0; 4], &[]);
        for d in 0..per_pass {
            let m = (d * 4 / per_pass) as usize;
            to(&mut sink, &frame.materials[m], SAMPLED);
            if pass == 1 {
                to(&mut sink, &frame.targets[0], SAMPLED);
            }
            to(&mut sink, target, D3D12_RESOURCE_STATE_RENDER_TARGET);
            to(&mut sink, &frame.vb, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER);
            to(&mut sink, &frame.ib, D3D12_RESOURCE_STATE_INDEX_BUFFER);
            sink.set_heaps(&[Some(frame.heap.clone())]);
            sink.set_pipeline(&gpu.fx.g[m].pso);
            sink.set_root_signature(g, &gpu.fx.g_layout.root);
            sink.set_root_constants(g, 0, 0, &frame.color(pass, d));
            sink.set_root_view(g, 1, 0, frame.per_draw.gpu_va + u64::from(pass * per_pass + d) * 256);
            sink.set_root_table(g, 2, frame.tables[m]);
            sink.set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
            sink.set_viewports(&[vp]);
            sink.set_scissors(&[sc]);
            sink.set_render_targets(&[frame.rtvs[pass as usize]], None);
            sink.set_vertex_buffers(0, &[vbv]);
            sink.set_index_buffer(Some(&ibv));
            sink.set_blend_factor([1.0; 4]);
            sink.set_stencil_ref(0);
            sink.draw_indexed(3, 1, 0, 0, 0);
        }
    }
    to(&mut sink, &frame.targets[1], D3D12_RESOURCE_STATE_COPY_SOURCE);
    let dst = TextureCopy::Footprint(&frame.back, footprint(0, FRAME_SIZE));
    let src = TextureCopy::Subresource(&frame.targets[1], 0);
    let (d, s) = (texture_location(&dst), texture_location(&src));
    sink.copy_texture(&d, [0; 3], &s, None);
    sink.finish().unwrap()
}

fn texture_location(t: &TextureCopy) -> D3D12_TEXTURE_COPY_LOCATION {
    match t {
        TextureCopy::Subresource(r, s) => D3D12_TEXTURE_COPY_LOCATION {
            pResource: borrowed(Some(&r.resource)),
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: *s },
        },
        TextureCopy::Footprint(r, f) => D3D12_TEXTURE_COPY_LOCATION {
            pResource: borrowed(Some(&r.resource)),
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *f },
        },
    }
}

fn add(a: &ApiCounts, b: &ApiCounts) -> ApiCounts {
    let mut out = *a;
    for i in 0..Api::COUNT {
        out.calls[i] += b.calls[i];
    }
    out.barrier_elements += b.barrier_elements;
    out
}

/// API calls per synthetic frame (two passes, four pipelines, per-draw root constants and a
/// per-draw data range bound as root CBV, the second pass sampling the first pass's target),
/// native recorder vs naive, both executed and checked on WARP.
#[test]
fn warp_frame_api_calls_native_vs_naive() {
    if !in_child("warp_frame_api_calls_native_vs_naive") {
        return;
    }
    let Some(mut gpu) = Gpu::new() else { return };
    for draws in [64u32, 512, 2048] {
        let frame = Frame::new(&gpu, draws);
        let fixups_before = gpu.fixup_counts;
        let t = std::time::Instant::now();
        let native = native_frame(&gpu, &frame);
        let native_time = t.elapsed();
        let stats = native.stats;
        let native_counts = native.list.counts;
        let value = gpu.submit(vec![native], None);
        gpu.wait(value);
        gpu.retire();
        let mut fixup = gpu.fixup_counts;
        for i in 0..Api::COUNT {
            fixup.calls[i] -= fixups_before.calls[i];
        }
        fixup.barrier_elements -= fixups_before.barrier_elements;
        let native_pixel = read_words(&frame.back, 1)[0];

        // The naive list starts from COMMON for every resource: a fresh frame of resources.
        let frame = Frame::new(&gpu, draws);
        let t = std::time::Instant::now();
        let naive = naive_frame(&gpu, &frame);
        let naive_time = t.elapsed();
        let naive_counts = naive.counts;
        let cmd = naive.command_list();
        // SAFETY: a closed list, kept until the fence below.
        unsafe {
            gpu.queue.ExecuteCommandLists(&[cmd]);
            gpu.value += 1;
            gpu.queue.Signal(&gpu.fence, gpu.value).unwrap();
        }
        gpu.wait(gpu.value);
        drop(naive);
        let naive_pixel = read_words(&frame.back, 1)[0];
        gpu.assert_clean();

        let last = (draws / 2 - 1) as f32 / draws as f32;
        let red = (last * 255.0).round() as u32;
        for (who, px) in [("native", native_pixel), ("naive", naive_pixel)] {
            let r = px & 0xFF;
            assert!(r.abs_diff(red) <= 1 && px >> 8 == 0xFF00FF, "{who} pixel {px:#010x}, red {red}");
        }
        let total = add(&native_counts, &fixup);
        eprintln!(
            "frame of {draws} draws: native {} calls ({} overhead, {} ResourceBarrier / {} elements incl. {} fixup call), \
             naive {} calls ({} overhead, {} ResourceBarrier / {} elements); per draw {:.2} vs {:.2}; \
             record {:?} vs {:?} on WARP",
            total.total(),
            total.overhead(),
            total.get(Api::ResourceBarrier),
            total.barrier_elements,
            fixup.get(Api::ResourceBarrier),
            naive_counts.total(),
            naive_counts.overhead(),
            naive_counts.get(Api::ResourceBarrier),
            naive_counts.barrier_elements,
            total.total() as f64 / f64::from(draws),
            naive_counts.total() as f64 / f64::from(draws),
            native_time,
            naive_time,
        );
        for i in 0..Api::COUNT {
            if total.calls[i] != 0 || naive_counts.calls[i] != 0 {
                // SAFETY: `i` is a valid discriminant of the `repr(usize)` enum.
                let api: Api = unsafe { std::mem::transmute::<usize, Api>(i) };
                eprintln!("    {api:?}: native {} naive {}", total.calls[i], naive_counts.calls[i]);
            }
        }
        eprintln!("    native recorder stats: {stats:?}");
        assert_eq!(total.get(Api::DrawIndexed), draws);
        assert_eq!(naive_counts.get(Api::DrawIndexed), draws);
        assert!(total.total() * 4 < naive_counts.total(), "the native recorder makes far fewer calls");
        assert!(total.get(Api::ResourceBarrier) < naive_counts.get(Api::ResourceBarrier));
        assert!(total.barrier_elements <= naive_counts.barrier_elements, "the same transitions, batched; buffers promote");
    }
}

/// The check above is not vacuous: a list whose first-use state is not fixed up is reported.
#[test]
fn warp_debug_layer_reports_a_missing_fixup() {
    if !in_child("warp_debug_layer_reports_a_missing_fixup") {
        return;
    }
    let Some(mut gpu) = Gpu::new() else { return };
    if gpu.info.is_none() {
        eprintln!("SKIPPED warp_debug_layer_reports_a_missing_fixup: no debug layer");
        return;
    }
    let target = gpu.texture(8, 1);
    let rtvs = gpu.heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false);
    let rtv = gpu.rtv(&rtvs, 0, &target);
    let mut rec = gpu.recorder(None);
    rec.begin(gpu.pool.checkout().unwrap());
    rec.clear_rtv(rtv, &target, Subs::All, [0.0; 4], &[]);
    let closed = rec.close().unwrap();
    // Claim the texture is already a render target: no fixup is recorded, but it is in COMMON.
    gpu.committed.declare(&target, D3D12_RESOURCE_STATE_RENDER_TARGET);
    let value = gpu.submit(vec![closed], None);
    gpu.wait(value);
    assert_eq!(gpu.fixup_counts.total(), 0);
    let errors = gpu.errors();
    eprintln!("expected debug layer errors: {errors:#?}");
    assert!(!errors.is_empty(), "the debug layer validates first-use states at ExecuteCommandLists");
}

/// Recording threads (one recorder and pool each) publish closed lists into one ring; the submit
/// thread drains it in order, fixes up, and executes them in one call.
#[test]
fn warp_worker_threads_publish_closed_lists_into_one_submit_ring() {
    if !in_child("warp_worker_threads_publish_closed_lists_into_one_submit_ring") {
        return;
    }
    let Some(mut gpu) = Gpu::new() else { return };
    const THREADS: u32 = 4;
    const LISTS: u32 = 3;
    let ring = Arc::new(SubmitRing::<ClosedList<NativeList>>::new(4));
    let back = gpu.readback(u64::from(THREADS) * 256);
    let submit_thread = std::thread::current().id();
    let workers: Vec<_> = (0..THREADS)
        .map(|t| {
            let (device, pipeline, back, ring) = (gpu.device().clone(), gpu.fx.c_store.clone(), back.clone(), ring.clone());
            std::thread::spawn(move || {
                let pool = ListPool::new(&device, D3D12_COMMAND_LIST_TYPE_DIRECT);
                let out = TrackedResource::buffer(ResourceId::next(), 1, make_buffer(&device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON));
                let mut rec: Recorder<ListSink> = Recorder::new(t + 1, None);
                for _ in 0..LISTS {
                    rec.begin(pool.checkout().unwrap());
                    rec.set_pipeline(&pipeline);
                    rec.set_root_view(BindPoint::Compute, 1, RootParam::Uav, &out, 0, true);
                    rec.set_root_constants(BindPoint::Compute, 0, 0, &[100 + t]);
                    rec.dispatch(1, 1, 1);
                    rec.copy_buffer(&back, u64::from(t) * 256, &out, 0, 64);
                    ring.enqueue(rec.close().unwrap());
                }
                // The lists keep `pool` and `out` alive until they retire.
                std::thread::current().id()
            })
        })
        .collect();
    // The submit thread drains while the workers record (the ring holds only four).
    let mut lists = Vec::new();
    while lists.len() < (THREADS * LISTS) as usize {
        match ring.pop() {
            Some(list) => lists.push(list),
            None => std::thread::yield_now(),
        }
    }
    let worker_threads: Vec<_> = workers.into_iter().map(|w| w.join().unwrap()).collect();
    assert!(worker_threads.iter().all(|t| *t != submit_thread));
    let mut next_epoch = [1u64; THREADS as usize];
    for list in &lists {
        let c = list.context as usize - 1;
        assert_eq!(list.epoch, next_epoch[c], "context {} out of order", list.context);
        next_epoch[c] += 1;
        assert!(list.same_thread);
    }
    let (published, full) = ring.counts();
    assert_eq!(published, u64::from(THREADS * LISTS));
    let value = gpu.submit(lists, None);
    gpu.wait(value);
    gpu.assert_clean();
    let words = read_words(&back, (THREADS * 64) as usize);
    for t in 0..THREADS as usize {
        assert_eq!(words[t * 64 + t], 2 * (100 + t as u32), "thread {t}");
    }
    // Later lists of each context start with `out` in UAV while it ended in COPY_SOURCE: the
    // submit thread's fixups bring it back (in the same ExecuteCommandLists, no decay between).
    assert_eq!(gpu.fixup_counts.barrier_elements, THREADS * (LISTS - 1));
    eprintln!("ring: {published} published, {full} publish attempts found it full");
}

/// Query pools of the PC reference's sizes; results come back through readbacks that report
/// "not ready" instead of waiting while the GPU is held.
#[test]
fn warp_query_pools_read_back_without_stalling() {
    if !in_child("warp_query_pools_read_back_without_stalling") {
        return;
    }
    let Some(mut gpu) = Gpu::new() else { return };
    const SIZE: u32 = 8;
    let target = gpu.texture(SIZE, 1);
    let rtvs = gpu.heap(D3D12_DESCRIPTOR_HEAP_TYPE_RTV, 1, false);
    let rtv = gpu.rtv(&rtvs, 0, &target);
    let mut timestamps = QueryPool::new(gpu.device(), D3D12_QUERY_TYPE_TIMESTAMP, TIMESTAMP_QUERIES).unwrap();
    let mut occlusion = QueryPool::new(gpu.device(), D3D12_QUERY_TYPE_OCCLUSION, OCCLUSION_QUERIES).unwrap();
    assert_eq!((timestamps.capacity(), occlusion.capacity()), (8192, 4096));
    // SAFETY: plain fence creation.
    let gate: ID3D12Fence = unsafe { gpu.device().CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap() };
    let vp = D3D12_VIEWPORT { Width: SIZE as f32, Height: SIZE as f32, MaxDepth: 1.0, ..Default::default() };
    let sc = RECT { left: 0, top: 0, right: SIZE as i32, bottom: SIZE as i32 };
    let mut rec = gpu.recorder(None);
    let mut frames = Vec::new();
    for frame in 0..2 {
        rec.begin(gpu.pool.checkout().unwrap());
        let t = timestamps.allocate(2).unwrap();
        let o = occlusion.allocate(1).unwrap();
        rec.timestamp(&timestamps.heap, t);
        rec.clear_rtv(rtv, &target, Subs::All, [0.0; 4], &[]);
        rec.set_pipeline(&gpu.fx.g[0]);
        rec.set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        rec.set_viewports(&[vp]);
        rec.set_scissors(&[sc]);
        rec.set_render_targets(&[RenderTarget { rtv, resource: target.clone(), subs: Subs::All }], None);
        rec.begin_query(&occlusion.heap, D3D12_QUERY_TYPE_OCCLUSION, o);
        rec.draw(3, 1, 0, 0);
        rec.end_query(&occlusion.heap, D3D12_QUERY_TYPE_OCCLUSION, o);
        rec.timestamp(&timestamps.heap, t + 1);
        let rt = timestamps.resolve(&mut rec, t, 2);
        let ro = occlusion.resolve(&mut rec, o, 1);
        let closed = rec.close().unwrap();
        assert_eq!(closed.readbacks.len(), 2);
        let gated = (frame == 0).then_some((&gate, 1));
        let value = gpu.submit(vec![closed], gated);
        assert_eq!(rt.fence(), Some(value));
        frames.push((t, o, rt, ro, value));
    }
    // The GPU waits on the gate: nothing is ready, and asking does not wait.
    // SAFETY: a plain query.
    let completed = unsafe { gpu.fence.GetCompletedValue() };
    let asked = std::time::Instant::now();
    for (_, _, rt, ro, _) in &frames {
        assert!(!rt.ready(completed) && rt.read_u64(completed).is_none() && ro.read_u64(completed).is_none());
    }
    assert!(asked.elapsed() < std::time::Duration::from_millis(100), "polling must not wait");
    assert_eq!((frames[1].0, frames[1].1), (2, 1), "unread ranges are not reused");
    // SAFETY: our fence.
    unsafe { gate.Signal(1).unwrap() };
    gpu.wait(frames[1].4);
    let completed = frames[1].4;
    for (_, _, rt, ro, _) in &frames {
        let ts = rt.read_u64(completed).expect("ready after the fence");
        let samples = ro.read_u64(completed).expect("ready after the fence");
        assert!(ts[1] >= ts[0], "timestamps {ts:?}");
        assert_eq!(samples, [u64::from(SIZE * SIZE)]);
        assert!(rt.consumed() && ro.consumed());
    }
    assert_eq!(occlusion.allocate(1), Some(2), "the ring moves on");
    assert_eq!(occlusion.live(), 1, "consumed ranges are released");
    gpu.assert_clean();
}
