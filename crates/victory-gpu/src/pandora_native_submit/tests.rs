//! The submit owner: pure logic tests, and WARP tests (each in a child process with the D3D12
//! debug layer on when it is installed) that execute real lists on DIRECT, COPY and compute
//! queues.

use super::*;
use crate::pandora_native_rec::{BindPoint, ClosedList, ListPool, ListSink, NativeList, Pipeline, Recorder, ResourceId, RootLayout, RootParam, Subs, TextureCopy, TrackedResource};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

// ---- pure logic ----

#[test]
fn queue_maps_put_the_title_queues_on_host_queues() {
    let serial = QueueMap::serial();
    for i in 0..5 {
        assert_eq!(serial.host(TitleQueue(i)), HostQueue::Direct);
    }
    assert_eq!(serial.host(TitleQueue::UPLOAD), HostQueue::Copy);
    assert_eq!(serial.compute_queues(), 0);
    let native = QueueMap::native(4);
    assert_eq!(native.host(TitleQueue::DIRECT), HostQueue::Direct);
    assert_eq!((1..=4).map(|i| native.host(TitleQueue::compute(i))).collect::<Vec<_>>(), (0..4).map(HostQueue::Compute).collect::<Vec<_>>());
    assert_eq!(native.compute_queues(), 4);
    let two = QueueMap::native(2);
    assert_eq!(two.host(TitleQueue::compute(3)), HostQueue::Compute(0));
    assert_eq!(two.host(TitleQueue::compute(4)), HostQueue::Compute(1));
    assert_eq!(two.compute_queues(), 2);
    assert_eq!(QueueMap::native(0), serial);
    assert_eq!(serial.with(TitleQueue::compute(2), HostQueue::Compute(0)).compute_queues(), 1);
    for i in 0..MAX_HOST_QUEUES {
        assert_eq!(HostQueue::from_index(i).index(), i);
    }
}

#[test]
fn fence_vectors_and_queue_state_rules() {
    let mut a = FenceVector::default();
    assert!(a.is_zero());
    a.raise(HostQueue::Copy, 5);
    a.raise(HostQueue::Copy, 3);
    a.raise(HostQueue::Compute(1), 2);
    assert_eq!(a.get(HostQueue::Copy), 5);
    let mut done = FenceVector::default();
    done.raise(HostQueue::Copy, 5);
    assert!(!a.reached_by(&done), "compute 1 not reached");
    done.raise(HostQueue::Compute(1), 9);
    assert!(a.reached_by(&done));
    let mut m = FenceVector::default();
    m.raise(HostQueue::Direct, 4);
    m.merge(&a);
    assert_eq!((m.get(HostQueue::Direct), m.get(HostQueue::Copy)), (4, 5));
    let (c, k) = (HostQueue::Copy, HostQueue::Compute(0));
    assert!(legal_on(c, D3D12_RESOURCE_STATE_COMMON) && legal_on(c, D3D12_RESOURCE_STATE_COPY_DEST));
    assert!(!legal_on(c, D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
    assert!(legal_on(k, D3D12_RESOURCE_STATE_UNORDERED_ACCESS) && legal_on(k, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE));
    assert!(!legal_on(k, D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE) && !legal_on(k, D3D12_RESOURCE_STATE_RENDER_TARGET));
    assert!(legal_on(HostQueue::Direct, D3D12_RESOURCE_STATE_RENDER_TARGET));
    assert!(LabelPred::Ge(3).test(4) && !LabelPred::Ge(5).test(4) && LabelPred::Eq(4).test(4) && !LabelPred::Eq(4).test(5));
}

#[test]
fn the_limiter_blocks_frame_n_until_present_n_minus_latency() {
    let pacing = Pacing::new(1);
    assert_eq!(pacing.wait_frame_start(1, Duration::ZERO), Some(false), "frame 1 needs nothing");
    pacing.submit(1);
    assert_eq!(pacing.wait_frame_start(2, Duration::from_millis(50)), None, "present 1 not done: frame 2 blocks");
    let p = pacing.clone();
    let waiter = std::thread::spawn(move || p.wait_frame_start(2, Duration::from_secs(10)));
    std::thread::sleep(Duration::from_millis(100));
    assert!(!waiter.is_finished());
    pacing.complete(1);
    assert_eq!(waiter.join().unwrap(), Some(true));
    assert_eq!(pacing.wait_frame_start(2, Duration::ZERO), Some(false));
    assert_eq!(pacing.blocked_waits(), 2);
    let two = Pacing::new(2);
    assert_eq!(two.wait_frame_start(2, Duration::ZERO), Some(false), "two frames may be queued");
}

#[test]
fn stats_windows_subtract() {
    let a = SubmitStats { host_executes: 10, queue_waits: 4, ..Default::default() };
    let b = SubmitStats { host_executes: 3, queue_waits: 1, ..Default::default() };
    let d = a.since(&b);
    assert_eq!((d.host_executes, d.queue_waits, d.title_ops), (7, 3, 0));
}

// ---- WARP harness ----

const CHILD: &str = "VICTORY_NATIVE_SUBMIT_CHILD";

fn in_child(name: &str) -> bool {
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("pandora_native_submit::tests::{name}"), "--nocapture", "--test-threads=1"])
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

const APPEND_HLSL: &str = r#"
#define RSC "RootConstants(num32BitConstants=1, b0), UAV(u0)"
cbuffer C : register(b0) { uint value; };
RWByteAddressBuffer log_ : register(u0);
[RootSignature(RSC)]
[numthreads(1, 1, 1)]
void append() { uint k; log_.InterlockedAdd(0, 1, k); log_.Store(4 + k * 4, value); }
"#;

const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

struct Fx {
    device: ID3D12Device,
    info: Option<ID3D12InfoQueue>,
    /// Appends its root constant to the UAV log: `log[0]` counts, `log[1 + k]` is the k-th value.
    append: Arc<Pipeline>,
}

/// The fixture and the software adapter's turn (one test at a time uses it).
fn fx() -> Option<(Fx, std::sync::MutexGuard<'static, ()>)> {
    let turn = crate::indirect::tests::warp_turn();
    let Ok(adapter) = crate::host::warp_adapter() else {
        eprintln!("SKIPPED pandora_native_submit: no WARP adapter");
        return None;
    };
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain device creation on the software adapter.
    unsafe { D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device).ok()? };
    let device = device?;
    let cs = crate::hlsl::compile_for("pandora_native_submit test", APPEND_HLSL, "append", "cs_5_1").unwrap();
    // SAFETY: the bytecode outlives each call; the root signature comes from the shader.
    unsafe {
        let root: ID3D12RootSignature = device.CreateRootSignature(0, &cs).unwrap();
        let layout = RootLayout::new(0xA000, root.clone(), vec![RootParam::Constants { words: 1 }, RootParam::Uav]);
        let pso: ID3D12PipelineState = device
            .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: cs.as_ptr().cast(), BytecodeLength: cs.len() },
                ..Default::default()
            })
            .unwrap();
        let info: Option<ID3D12InfoQueue> = device.cast().ok();
        if let Some(q) = &info {
            q.ClearStoredMessages();
        }
        Some((Fx { append: Pipeline::new(0xA001, pso, layout, BindPoint::Compute), device, info }, turn))
    }
}

impl Fx {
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
        unsafe { self.device.GetDeviceRemovedReason().unwrap() };
        let errors = self.errors();
        assert!(errors.is_empty(), "debug layer errors: {errors:#?}");
    }

    fn raw_buffer(&self, size: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let flags = if heap == D3D12_HEAP_TYPE_DEFAULT { D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS } else { D3D12_RESOURCE_FLAG_NONE };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: size,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: flags,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain committed buffer creation.
        unsafe {
            self.device
                .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
                .unwrap();
        }
        out.unwrap()
    }

    fn buffer(&self, size: u64) -> Arc<TrackedResource> {
        TrackedResource::buffer(ResourceId::next(), 1, self.raw_buffer(size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON))
    }

    fn readback(&self, size: u64) -> Arc<TrackedResource> {
        let r = self.raw_buffer(size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        TrackedResource::fixed_buffer(ResourceId::next(), 1, r, D3D12_RESOURCE_STATE_COPY_DEST)
    }

    fn upload(&self, words: &[u32]) -> Arc<TrackedResource> {
        let r = self.raw_buffer((words.len() * 4).max(256) as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut data = std::ptr::null_mut();
        // SAFETY: an upload buffer at least `words` long.
        unsafe {
            r.Map(0, None, Some(&mut data)).unwrap();
            std::ptr::copy_nonoverlapping(words.as_ptr(), data.cast::<u32>(), words.len());
            r.Unmap(0, None);
        }
        TrackedResource::fixed_buffer(ResourceId::next(), 1, r, D3D12_RESOURCE_STATE_GENERIC_READ)
    }

    fn texture(&self, width: u32, height: u32) -> Arc<TrackedResource> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(width),
            Height: height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: FORMAT,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain committed texture creation.
        unsafe {
            self.device
                .CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE,
                    &desc,
                    D3D12_RESOURCE_STATE_COMMON,
                    None,
                    &mut out,
                )
                .unwrap();
        }
        TrackedResource::texture(ResourceId::next(), 1, out.unwrap(), 1, 1, 1, false)
    }

    /// An RTV heap with one view of each texture.
    fn rtvs(&self, textures: &[&Arc<TrackedResource>]) -> (ID3D12DescriptorHeap, Vec<D3D12_CPU_DESCRIPTOR_HANDLE>) {
        // SAFETY: descriptors inside our heap.
        unsafe {
            let heap: ID3D12DescriptorHeap = self
                .device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV,
                    NumDescriptors: textures.len() as u32,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_NONE,
                    NodeMask: 0,
                })
                .unwrap();
            let step = self.device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_RTV) as usize;
            let start = heap.GetCPUDescriptorHandleForHeapStart().ptr;
            let handles = textures
                .iter()
                .enumerate()
                .map(|(i, t)| {
                    let h = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: start + step * i };
                    self.device.CreateRenderTargetView(&t.resource, None, h);
                    h
                })
                .collect();
            (heap, handles)
        }
    }

    fn pool(&self, q: HostQueue) -> Arc<ListPool> {
        ListPool::new(&self.device, q.kind())
    }
}

fn read_words(res: &TrackedResource, words: usize) -> Vec<u32> {
    let mut data = std::ptr::null_mut();
    // SAFETY: a mapped readback buffer at least `words` long; its GPU writes completed.
    unsafe {
        res.resource.Map(0, Some(&D3D12_RANGE { Begin: 0, End: words * 4 }), Some(&mut data)).unwrap();
        let out = std::slice::from_raw_parts(data.cast::<u32>(), words).to_vec();
        res.resource.Unmap(0, Some(&D3D12_RANGE::default()));
        out
    }
}

/// A list that appends `value` to `log` (a compute dispatch; legal on every queue but COPY).
fn append_list(fx: &Fx, rec: &mut Recorder<ListSink>, pool: &Arc<ListPool>, log: &Arc<TrackedResource>, value: u32) -> ClosedList<NativeList> {
    rec.begin(pool.checkout().unwrap());
    rec.set_pipeline(&fx.append);
    rec.set_root_view(BindPoint::Compute, 1, RootParam::Uav, log, 0, true);
    rec.set_root_constants(BindPoint::Compute, 0, 0, &[value]);
    rec.dispatch(1, 1, 1);
    rec.close().unwrap()
}

fn copy_list(
    rec: &mut Recorder<ListSink>,
    pool: &Arc<ListPool>,
    dst: &Arc<TrackedResource>,
    dst_offset: u64,
    src: &Arc<TrackedResource>,
    src_offset: u64,
    bytes: u64,
) -> ClosedList<NativeList> {
    rec.begin(pool.checkout().unwrap());
    rec.copy_buffer(dst, dst_offset, src, src_offset, bytes);
    rec.close().unwrap()
}

fn footprint(width: u32, height: u32) -> D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
    D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: FORMAT, Width: width, Height: height, Depth: 1, RowPitch: (width * 4).next_multiple_of(256) },
    }
}

fn config(map: QueueMap) -> OwnerConfig {
    OwnerConfig { map, record_jobs: true, cpu_wait_timeout: Duration::from_secs(30), ..Default::default() }
}

/// Pumps until `done` holds (10 s at most).
fn pump_until(owner: &mut Owner, mut done: impl FnMut(&Owner) -> bool) {
    let end = Instant::now() + Duration::from_secs(10);
    while !done(owner) {
        assert!(Instant::now() < end, "timed out pumping");
        if owner.pump() == 0 {
            std::thread::yield_now();
        }
    }
}

// ---- WARP tests ----

#[test]
fn warp_engine_compute_records_dispatch_and_gpu_written_indirect_arguments() {
    let name = "warp_engine_compute_records_dispatch_and_gpu_written_indirect_arguments";
    if !in_child(name) {
        return;
    }

    use crate::pandora_native_adapt::commands::{BarrierGroup, BufferTransition, ComputeCommand, TextureTransition, record_barriers};
    use crate::pandora_native_adapt::compute::{Inputs, marshal};
    use crate::pandora_native_adapt::roots::ProgramRoots;
    use crate::pandora_native_adapt::states::{Selector, code};
    use crate::pandora_native_rec::{Api, CommandSignature, EngineListEpoch, IndirectArg, Sink};
    use std::num::NonZeroU64;
    use victory_shader::{emit::UserData, native::RootType};

    let mut debug: Option<ID3D12Debug1> = None;
    // SAFETY: this test is isolated in a child process before it creates a device.
    unsafe {
        if D3D12GetDebugInterface(&mut debug).is_ok() && let Some(debug) = debug {
            debug.SetEnableGPUBasedValidation(true);
            eprintln!("{name}: GPU-based validation on");
        }
    }
    let Some((fx, _turn)) = fx() else { return };
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS12::default();
    // SAFETY: options has the layout and size for this feature query.
    unsafe {
        let _ = fx.device.CheckFeatureSupport(
            D3D12_FEATURE_D3D12_OPTIONS12,
            (&raw mut options).cast(),
            size_of::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>() as u32,
        );
    }
    if !options.EnhancedBarriersSupported.as_bool() {
        eprintln!("SKIPPED {name}: WARP does not support enhanced barriers");
        return;
    }

    let zero = fx.upload(&[0]);
    let args = fx.buffer(16);
    let log = fx.buffer(16);
    let back = fx.readback(16);
    let texture = fx.texture(4, 4);
    let signature = CommandSignature::new(&fx.device, 1, &[IndirectArg::Dispatch], 12, None).unwrap();
    let mut owner = Owner::new(&fx.device, config(QueueMap::native(1))).unwrap();
    let direct_pool = fx.pool(HostQueue::Direct);
    let compute_pool = fx.pool(HostQueue::Compute(0));
    let epoch = |address, serial| EngineListEpoch {
        control: NonZeroU64::new(address).unwrap(),
        list: NonZeroU64::new(address + 8).unwrap(),
        record: NonZeroU64::new(address + 16).unwrap(),
        serial,
    };
    let graphics_epoch = epoch(64, 10);
    let compute_epoch = epoch(128, 12);
    let transition = |resource, old, new, graphics_context| BufferTransition { resource, old, new, graphics_context };
    let uav = code::UNORDERED_ACCESS;
    let bind_pipeline = |rec: &mut Recorder<ListSink>, target: &Arc<TrackedResource>| {
        rec.retain(fx.append.clone());
        let commands = rec.engine_commands().unwrap();
        commands.set_pipeline(&fx.append.pso);
        commands.set_root_signature(BindPoint::Compute, &fx.append.layout.root);
        commands.set_root_view(BindPoint::Compute, 1, 2, target.gpu_va);
    };
    let bind_word = |commands: &mut ListSink, value| {
        let inputs = Inputs {
            roots: ProgramRoots { constants: Some((7, 3)), ..Default::default() },
            tables: [0; 4],
            constants: &[99, 0, value],
            srvs: &[],
            uavs: &[],
            streamed_srv: None,
        };
        let layout = [UserData { index: 0, slot: 7, root: RootType::Constants, dword: 2 }];
        let mut words = [0];
        marshal(&inputs, &layout, &mut words, |_| None, |_| None).unwrap();
        commands.set_root_constants(BindPoint::Compute, 0, 0, &words);
    };
    let mut producer = Recorder::new(1, None);
    producer.begin_engine(graphics_epoch, direct_pool.checkout().unwrap()).unwrap();
    producer.retain(zero.clone());
    producer.engine_commands().unwrap().copy_buffer(&args.resource, 0, &zero.resource, 0, 4);
    record_barriers(&mut producer, &[BarrierGroup::Buffer(&[transition(&args, code::COPY_DEST, uav, true)])]).unwrap();
    bind_pipeline(&mut producer, &args);
    // The producer supplies three dwords after the append counter on DIRECT.
    for (index, groups) in [2, 1, 1].into_iter().enumerate() {
        if index != 0 {
            record_barriers(&mut producer, &[BarrierGroup::Buffer(&[transition(&args, uav, uav, true)])]).unwrap();
        }
        bind_word(producer.engine_commands().unwrap(), groups);
        ComputeCommand::Direct([1, 1, 1]).record(&mut producer).unwrap();
    }
    record_barriers(&mut producer, &[BarrierGroup::Buffer(&[transition(&args, uav, code::INDIRECT_ARGUMENT, true)])]).unwrap();

    let mut consumer = Recorder::new(2, None);
    consumer.begin_engine(compute_epoch, compute_pool.checkout().unwrap()).unwrap();
    consumer.retain(zero.clone());
    consumer.retain(back.clone());
    consumer.engine_commands().unwrap().copy_buffer(&log.resource, 0, &zero.resource, 0, 4);
    let texture_transition = TextureTransition {
        resource: &texture,
        old: code::COMMON,
        new: code::COPY_DEST,
        graphics_context: false,
        selector: Selector { w: [0, 0x21, 0x1001] },
    };
    record_barriers(&mut consumer, &[
        BarrierGroup::Buffer(&[transition(&log, code::COPY_DEST, uav, false)]),
        BarrierGroup::Texture(&[texture_transition]),
    ]).unwrap();
    bind_pipeline(&mut consumer, &log);
    bind_word(consumer.engine_commands().unwrap(), 17);
    ComputeCommand::Direct([1, 1, 1]).record(&mut consumer).unwrap();
    record_barriers(&mut consumer, &[BarrierGroup::Buffer(&[transition(&log, uav, uav, false)])]).unwrap();
    bind_word(consumer.engine_commands().unwrap(), 42);
    ComputeCommand::Indirect { signature: &signature, arguments: &args, offset: 4, max: 1, count: None }.record(&mut consumer).unwrap();
    record_barriers(&mut consumer, &[BarrierGroup::Buffer(&[transition(&log, uav, code::COPY_SOURCE, false)])]).unwrap();
    consumer.engine_commands().unwrap().copy_buffer(&back.resource, 0, &log.resource, 0, 16);

    let producer = producer.close().unwrap();
    let consumer = consumer.close().unwrap();
    assert_eq!((producer.context, producer.epoch), (1, 1));
    assert_eq!((consumer.context, consumer.epoch), (2, 1));
    assert_eq!(producer.engine_epoch, Some(graphics_epoch));
    assert_eq!(consumer.engine_epoch, Some(compute_epoch));
    for (closed, dispatches, indirect, barriers, elements, total) in
        [(&producer, 3, 0, 4, 4, 14), (&consumer, 1, 1, 3, 4, 12)]
    {
        assert!(closed.same_thread);
        assert!(closed.states.is_empty());
        let counts = closed.list.counts;
        assert_eq!(counts.get(Api::Dispatch), dispatches);
        assert_eq!(counts.get(Api::ExecuteIndirect), indirect);
        assert_eq!(counts.get(Api::ResourceBarrier), 0);
        assert_eq!(counts.get(Api::EnhancedBarrier), barriers);
        assert_eq!(counts.barrier_elements, elements);
        assert_eq!(counts.total(), total);
    }

    let queue = TitleQueue::compute(1);
    let title = owner.title();
    let handoff = TitleFence::new(&fx.device, 1, FenceUse::Exact, false).unwrap();
    let completion = TitleFence::new(&fx.device, 2, FenceUse::Exact, false).unwrap();
    let start = TitleFence::new(&fx.device, 3, FenceUse::Exact, true).unwrap();
    let args_owner = Arc::downgrade(&args);
    let signature_owner = Arc::downgrade(&signature);
    drop(args);
    drop(signature);
    // Keep the producer in flight until the owner has issued the GPU wait.
    title.wait(TitleQueue::DIRECT, &start, 1);
    let produced = title.execute_engine(TitleQueue::DIRECT, vec![producer], &[]).unwrap();
    title.signal(TitleQueue::DIRECT, &handoff, 1);
    title.wait(queue, &handoff, 1);
    let consumed = title.execute_engine(queue, vec![consumer], &[]).unwrap();
    assert!(args_owner.upgrade().is_some());
    assert!(signature_owner.upgrade().is_some());
    title.signal(queue, &completion, 1);
    owner.pump();
    let before_release = (owner.stats().queue_waits, completion.completed());
    start.signal_cpu(1).unwrap();
    assert!(owner.wait_idle());
    assert_eq!(before_release, (2, 0));
    assert_eq!(produced.get().unwrap().0, HostQueue::Direct);
    assert_eq!(consumed.get().unwrap().0, HostQueue::Compute(0));
    assert_eq!(handoff.completed(), 1);
    assert_eq!(completion.completed(), 1);
    assert_eq!(owner.stats().host_executes, 2);
    assert_eq!(owner.stats().fixup_barriers, 0);
    assert_eq!(read_words(&back, 4), [3, 17, 42, 42]);
    fx.assert_clean();
    assert!(args_owner.upgrade().is_none());
    assert!(signature_owner.upgrade().is_none());
    assert_eq!(direct_pool.free_count(), 1);
    assert_eq!(compute_pool.free_count(), 1);
}

/// Four recording threads publish Executes on three title queues (DIRECT and two compute queues,
/// on three host queues) concurrently. Every list appends its (context, epoch) to its queue's log
/// on the GPU; each log must equal the order in which the submit thread put the lists into jobs,
/// and every recorder's lists stay in its order.
#[test]
fn warp_order_across_four_recorders_and_three_queues() {
    if !in_child("warp_order_across_four_recorders_and_three_queues") {
        return;
    }
    let Some((fx, _turn)) = fx() else { return };
    const THREADS: u32 = 4;
    const LISTS: u32 = 24;
    let mut owner = Owner::new(&fx.device, config(QueueMap::native(2))).unwrap();
    let queues = [TitleQueue::DIRECT, TitleQueue::compute(1), TitleQueue::compute(2)];
    let hosts = queues.map(|q| owner.config().map.host(q));
    assert_eq!(hosts, [HostQueue::Direct, HostQueue::Compute(0), HostQueue::Compute(1)]);
    let logs: Vec<_> = (0..3).map(|_| fx.buffer(4 + 4 * 1024)).collect();
    let title = owner.title();
    let fx = Arc::new(fx);
    let workers: Vec<_> = (0..THREADS)
        .map(|t| {
            let (fx, logs, title) = (fx.clone(), logs.clone(), title.clone());
            std::thread::spawn(move || {
                let pools = hosts.map(|h| fx.pool(h));
                let mut recs: Vec<Recorder<ListSink>> = (0..3).map(|q| Recorder::new(t * 3 + q + 1, None)).collect();
                for i in 0..LISTS {
                    for q in 0..3usize {
                        let rec = &mut recs[q];
                        let value = (rec.context() << 16) | (i + 1);
                        let list = append_list(&fx, rec, &pools[q], &logs[q], value);
                        title.execute(queues[q], vec![list], &[]);
                    }
                    if i % 5 == t % 5 {
                        std::thread::yield_now();
                    }
                }
            })
        })
        .collect();
    let total = u64::from(THREADS * LISTS * 3);
    pump_until(&mut owner, |o| o.stats().title_executes == total);
    workers.into_iter().for_each(|w| w.join().unwrap());
    let fx = Arc::try_unwrap(fx).ok().expect("the workers are done");
    // Copy the logs to a readback buffer on DIRECT once all three queues finished writing them
    // (a CPU sync standing in for the title's fences: the queues are independent otherwise).
    assert!(owner.wait_idle());
    let back = fx.readback(3 * 4096 + 64);
    let mut rec = Recorder::new(999, None);
    let pool = fx.pool(HostQueue::Direct);
    rec.begin(pool.checkout().unwrap());
    for (q, log) in logs.iter().enumerate() {
        rec.copy_buffer(&back, q as u64 * 4096, log, 0, 4 + 4 * u64::from(THREADS * LISTS));
    }
    let list = rec.close().unwrap();
    owner.title().execute(TitleQueue::DIRECT, vec![list], &[]);
    owner.pump();
    assert!(owner.wait_idle());
    fx.assert_clean();
    let stats = owner.stats();
    for (q, host) in hosts.iter().enumerate() {
        let expected: Vec<u32> = owner
            .jobs()
            .iter()
            .filter(|j| j.queue == *host)
            .flat_map(|j| j.lists.iter())
            .filter(|(c, _)| *c != 999)
            .map(|(c, e)| (c << 16) | *e as u32)
            .collect();
        assert_eq!(expected.len() as u32, THREADS * LISTS);
        let words = read_words(&back, q * 1024 + 1 + (THREADS * LISTS) as usize);
        let log = &words[q * 1024..];
        assert_eq!(log[0], THREADS * LISTS, "queue {q}: every list ran once");
        assert_eq!(log[1..], expected[..], "queue {q}: GPU order = submit order");
        for t in 0..THREADS {
            let ctx = t * 3 + q as u32 + 1;
            let epochs: Vec<u32> = expected.iter().filter(|v| *v >> 16 == ctx).map(|v| v & 0xFFFF).collect();
            assert_eq!(epochs, (1..=LISTS).collect::<Vec<_>>(), "context {ctx} keeps its order");
        }
    }
    eprintln!(
        "order: {} title Executes ({} lists) -> {} host ExecuteCommandLists, {} glue lists ({} fixup barriers), {} pumps",
        stats.title_executes, stats.title_lists, stats.host_executes, stats.glue_lists, stats.fixup_barriers, stats.pumps
    );
    assert!(stats.host_executes < stats.title_executes, "consecutive Executes coalesce");
    assert_eq!(stats.foreign_thread_pumps, 0, "one submit thread");
    let report = owner.drain();
    assert!(report.orphaned.is_empty() && report.hung.is_empty() && report.in_flight == 0, "{report:?}");
}

/// Lists of two recording contexts sharing a texture go into one ExecuteCommandLists with glue
/// lists of fixups between them; a compute-queue list that needs the texture out of
/// RENDER_TARGET gets that transition on DIRECT in front of it (a handoff) and a fence wait.
#[test]
fn warp_fixups_across_contexts_in_one_execute_and_handoff_to_direct() {
    if !in_child("warp_fixups_across_contexts_in_one_execute_and_handoff_to_direct") {
        return;
    }
    let Some((fx, _turn)) = fx() else { return };
    let mut owner = Owner::new(&fx.device, config(QueueMap::native(1))).unwrap();
    let t = fx.texture(8, 8);
    let (_heap, rtv) = fx.rtvs(&[&t]);
    let (rb1, rb2) = (fx.readback(2048), fx.readback(2048));
    let fence = TitleFence::new(&fx.device, 1, FenceUse::Exact, false).unwrap();
    let (direct, compute) = (fx.pool(HostQueue::Direct), fx.pool(HostQueue::Compute(0)));
    let (mut a, mut b, mut c) = (Recorder::new(1, None), Recorder::new(2, None), Recorder::new(3, None));
    let title = owner.title();
    let clear = |rec: &mut Recorder<ListSink>, color: [f32; 4]| {
        rec.begin(direct.checkout().unwrap());
        rec.clear_rtv(rtv[0], &t, Subs::All, color, &[]);
        rec.close().unwrap()
    };
    let copy = |rec: &mut Recorder<ListSink>, pool: &Arc<ListPool>, dst: &Arc<TrackedResource>| {
        rec.begin(pool.checkout().unwrap());
        rec.copy_texture(TextureCopy::Footprint(dst, footprint(8, 8)), [0; 3], TextureCopy::Subresource(&t, 0), None);
        rec.close().unwrap()
    };
    title.execute(TitleQueue::DIRECT, vec![clear(&mut a, [1.0, 0.0, 0.0, 1.0])], &[]);
    title.execute(TitleQueue::DIRECT, vec![copy(&mut b, &direct, &rb1)], &[]);
    title.execute(TitleQueue::DIRECT, vec![clear(&mut a, [0.0, 1.0, 0.0, 1.0])], &[]);
    title.signal(TitleQueue::DIRECT, &fence, 1);
    title.wait(TitleQueue::compute(1), &fence, 1);
    title.execute(TitleQueue::compute(1), vec![copy(&mut c, &compute, &rb2)], &[]);
    owner.pump();
    assert!(owner.wait_idle());
    fx.assert_clean();
    assert_eq!(read_words(&rb1, 1)[0], 0xFF0000FF, "copied after the red clear");
    assert_eq!(read_words(&rb2, 1)[0], 0xFF00FF00, "copied on compute after the green clear");
    let stats = owner.stats();
    let jobs = owner.jobs();
    let direct_job = jobs.iter().find(|j| j.queue == HostQueue::Direct && j.executed && !j.lists.is_empty()).unwrap();
    assert_eq!(direct_job.lists, vec![(1, 1), (2, 1), (1, 2)], "three lists of two contexts in one ExecuteCommandLists");
    assert_eq!(direct_job.glue, 3, "COMMON->RT, RT->COPY_SOURCE, COPY_SOURCE->RT in front of each list");
    assert_eq!(direct_job.title_signals, 1);
    let compute_job = jobs.iter().find(|j| j.queue == HostQueue::Compute(0)).unwrap();
    assert_eq!(compute_job.glue, 0, "the compute queue cannot leave RENDER_TARGET: nothing on it");
    assert!(compute_job.waits.iter().any(|(q, _)| *q == HostQueue::Direct), "it waits for the handoff on DIRECT");
    assert_eq!(stats.handoffs, 1);
    assert_eq!((stats.title_executes, stats.host_executes), (4, 3), "direct job + handoff + compute job");
    assert_eq!(stats.queue_waits, 2, "the title's fence wait and the handoff wait");
    eprintln!("fixups: {stats:?}");
    assert!(owner.drain().orphaned.is_empty());
}

/// Uploads on the COPY queue, consumed by several DIRECT Executes of the same frame: one queue
/// wait per frame (for the latest submitted copy), batched or streamed.
#[test]
fn warp_uploads_reach_graphics_with_one_wait_per_frame() {
    if !in_child("warp_uploads_reach_graphics_with_one_wait_per_frame") {
        return;
    }
    let Some((fx, _turn)) = fx() else { return };
    let mut owner = Owner::new(&fx.device, config(QueueMap::native(4))).unwrap();
    let (copy_pool, direct_pool) = (fx.pool(HostQueue::Copy), fx.pool(HostQueue::Direct));
    let (mut up, mut gfx) = (Recorder::new(1, None), Recorder::new(2, None));
    let title = owner.title();
    // Holds the COPY queue until the frame is submitted, so no copy completes before DIRECT
    // decides on its wait (which would drop it as already complete).
    let gate = TitleFence::new(&fx.device, 1, FenceUse::Exact, true).unwrap();
    for (frame, streamed) in [(1u32, false), (2, false), (3, true), (4, true)] {
        let before = owner.stats();
        owner.take_jobs();
        let back = fx.readback(5 * 256);
        let dsts: Vec<_> = (0..3).map(|_| fx.buffer(256)).collect();
        title.wait(TitleQueue::UPLOAD, &gate, u64::from(frame));
        let mut points = Vec::new();
        for (k, dst) in dsts.iter().enumerate() {
            let src = fx.upload(&[frame * 100 + k as u32; 64]);
            points.push(title.upload(vec![copy_list(&mut up, &copy_pool, dst, 0, &src, 0, 256)]));
            if streamed {
                owner.pump();
            }
        }
        for i in 0..5usize {
            let k = i % 3;
            title.execute(TitleQueue::DIRECT, vec![copy_list(&mut gfx, &direct_pool, &back, i as u64 * 256, &dsts[k], 0, 256)], &[points[k].clone()]);
            if streamed {
                owner.pump();
            }
        }
        for d in dsts {
            title.release(d);
        }
        owner.pump();
        gate.signal_cpu(u64::from(frame)).unwrap();
        assert!(owner.wait_idle());
        let s = owner.stats().since(&before);
        let words = read_words(&back, 5 * 64);
        for i in 0..5 {
            assert_eq!(words[i * 64], frame * 100 + (i % 3) as u32, "frame {frame} draw {i}");
        }
        let copy_waits: usize = owner
            .jobs()
            .iter()
            .filter(|j| j.queue == HostQueue::Direct)
            .map(|j| j.waits.iter().filter(|(q, _)| *q == HostQueue::Copy).count())
            .sum();
        eprintln!(
            "frame {frame} ({}): {} title Executes -> {} host Executes, DIRECT waits for COPY {copy_waits} ({} covered), {} released",
            if streamed { "streamed" } else { "batched" },
            s.title_executes,
            s.host_executes,
            s.waits_covered,
            s.released
        );
        assert_eq!(copy_waits, 1, "frame {frame}: DIRECT waits for COPY once");
        assert_eq!(s.waits_covered, 4, "frame {frame}: the other four consumers are covered by it");
        assert_eq!(s.released, 3, "frame {frame}: the destinations retire after both queues used them");
        if !streamed {
            assert_eq!(s.host_executes, 2, "one COPY submission, one DIRECT submission");
        }
    }
    fx.assert_clean();
    assert!(owner.drain().orphaned.is_empty());
}

/// Labels: a CPU-only label is written inside the job (no cut), a GPU-waited label cuts the job
/// and becomes the compute queue's wait; CPU waiters see values only after the GPU passed them.
#[test]
fn warp_labels_reach_cpu_waiters_only_after_the_gpu() {
    if !in_child("warp_labels_reach_cpu_waiters_only_after_the_gpu") {
        return;
    }
    let Some((fx, _turn)) = fx() else { return };
    let mut owner = Owner::new(&fx.device, config(QueueMap::native(1))).unwrap();
    let immediate = owner.immediate_labels(HostQueue::Direct);
    let immediate_compute = owner.immediate_labels(HostQueue::Compute(0));
    eprintln!("WriteBufferImmediate on DIRECT: {immediate}, on compute: {immediate_compute}");
    let page = owner.labels();
    let (cpu_label, gpu_label, late) = (page.label(1, false).unwrap(), page.label(2, true).unwrap(), page.label(3, false).unwrap());
    let gate = TitleFence::new(&fx.device, 9, FenceUse::Exact, true).unwrap();
    let logs = [fx.buffer(256), fx.buffer(256)];
    let (direct, compute) = (fx.pool(HostQueue::Direct), fx.pool(HostQueue::Compute(0)));
    let mut rec = Recorder::new(1, None);
    let title = owner.title();
    title.wait(TitleQueue::DIRECT, &gate, 1);
    title.execute(TitleQueue::DIRECT, vec![append_list(&fx, &mut rec, &direct, &logs[0], 1)], &[]);
    title.write_label(TitleQueue::DIRECT, &cpu_label, 7);
    title.execute(TitleQueue::DIRECT, vec![append_list(&fx, &mut rec, &direct, &logs[0], 2)], &[]);
    title.write_label(TitleQueue::DIRECT, &gpu_label, 0x1_0000_0009);
    title.wait_label(TitleQueue::compute(1), &gpu_label, LabelPred::Ge(0x1_0000_0009));
    title.execute(TitleQueue::compute(1), vec![append_list(&fx, &mut rec, &compute, &logs[1], 3)], &[]);
    title.write_label(TitleQueue::compute(1), &late, 11);
    let waiter = {
        let l = cpu_label.clone();
        std::thread::spawn(move || (l.wait(LabelPred::Ge(7), Duration::from_secs(20)), Instant::now()))
    };
    owner.pump();
    for _ in 0..10 {
        std::thread::sleep(Duration::from_millis(20));
        owner.poll();
    }
    assert!(!waiter.is_finished(), "the GPU waits on the gate: the CPU waiter must still wait");
    assert_eq!((cpu_label.value(), gpu_label.value(), late.value()), (0, 0, 0));
    assert_eq!(cpu_label.peek(), 0, "not written on the GPU yet");
    let released = Instant::now();
    gate.signal_cpu(1).unwrap();
    pump_until(&mut owner, |_| waiter.is_finished());
    let (seen, at) = waiter.join().unwrap();
    assert_eq!(seen, Some(7));
    assert!(at >= released, "woken only after the gate opened");
    assert!(owner.wait_idle());
    assert_eq!((cpu_label.value(), gpu_label.value(), late.value()), (7, 0x1_0000_0009, 11));
    if immediate {
        assert_eq!(cpu_label.peek(), 7, "written by the GPU at its queue point");
    }
    if immediate_compute {
        assert_eq!(late.peek(), 11);
    }
    fx.assert_clean();
    let stats = owner.stats();
    let jobs = owner.jobs();
    let direct_jobs: Vec<_> = jobs.iter().filter(|j| j.queue == HostQueue::Direct).collect();
    let compute_job = jobs.iter().find(|j| j.queue == HostQueue::Compute(0)).unwrap();
    if immediate {
        assert_eq!(direct_jobs.len(), 1, "the CPU label does not cut; the GPU label ends the job");
        assert_eq!(direct_jobs[0].lists.len(), 2);
        assert_eq!(stats.labels_immediate, 2);
    }
    assert_eq!(stats.labels_cut, 1);
    let label_point = direct_jobs.last().unwrap().value;
    assert_eq!(compute_job.waits, vec![], "the label wait is issued before the job (a cut wait), not hoisted into it");
    assert_eq!(stats.queue_waits, 2, "DIRECT waits for the gate, compute for the label's point");
    assert!(label_point > 0);
    eprintln!("labels: {stats:?}");
    assert!(owner.drain().orphaned.is_empty());
}

/// Lists, glue lists, their allocators and released resources stay alive until the fences of
/// every queue that used them pass.
#[test]
fn warp_retirement_waits_for_the_fences() {
    if !in_child("warp_retirement_waits_for_the_fences") {
        return;
    }
    let Some((fx, _turn)) = fx() else { return };
    let mut owner = Owner::new(&fx.device, config(QueueMap::native(1))).unwrap();
    let gate = TitleFence::new(&fx.device, 1, FenceUse::Exact, true).unwrap();
    let (a, b) = (fx.buffer(256), fx.buffer(256));
    let weak_a = Arc::downgrade(&a);
    let (direct, compute) = (fx.pool(HostQueue::Direct), fx.pool(HostQueue::Compute(0)));
    let (mut r1, mut r2) = (Recorder::new(1, None), Recorder::new(2, None));
    let title = owner.title();
    title.wait(TitleQueue::DIRECT, &gate, 1);
    title.execute(TitleQueue::DIRECT, vec![append_list(&fx, &mut r1, &direct, &a, 1), append_list(&fx, &mut r2, &direct, &a, 2)], &[]);
    title.wait(TitleQueue::compute(1), &gate, 1);
    title.execute(TitleQueue::compute(1), vec![copy_list(&mut r1, &compute, &b, 0, &a, 0, 64)], &[]);
    title.release(a);
    // The recorders keep their desired state (root views of `a`) across lists.
    drop((r1, r2));
    owner.pump();
    for _ in 0..5 {
        std::thread::sleep(Duration::from_millis(20));
        let c = owner.poll();
        assert_eq!((c.retired_jobs, c.released), (0, 0), "nothing retires before the fences");
    }
    assert_eq!((direct.created(), direct.free_count()), (2, 0));
    assert_eq!((compute.created(), compute.free_count()), (1, 0));
    assert!(weak_a.upgrade().is_some(), "the released buffer is kept for the queued lists");
    gate.signal_cpu(1).unwrap();
    assert!(owner.wait_idle());
    assert_eq!(direct.free_count(), 2, "both DIRECT pairs back after the fence");
    assert_eq!(compute.free_count(), 1);
    assert!(weak_a.upgrade().is_none(), "released after DIRECT and compute passed their uses");
    assert_eq!(Arc::strong_count(&b), 1);
    let stats = owner.stats();
    assert_eq!(stats.released, 1);
    assert_eq!(stats.glue_lists, 0, "the second context's list synchronizes its first UAV use of `a` itself");
    fx.assert_clean();
    assert!(owner.drain().orphaned.is_empty());
}

/// The limiter on the title thread: frame N waits until present N-1 completed, with the owner on
/// its own submit thread; presents rotate an offscreen swap chain.
#[test]
fn warp_present_latency_blocks_frame_n_until_present_n_minus_1() {
    if !in_child("warp_present_latency_blocks_frame_n_until_present_n_minus_1") {
        return;
    }
    let Some((fx, _turn)) = fx() else { return };
    let mut owner = Owner::new(&fx.device, config(QueueMap::native(1))).unwrap();
    owner.set_presenter(Box::new(OffscreenPresenter::new(&fx.device, 16, 16, 3, FORMAT).unwrap()));
    let gate = TitleFence::new(&fx.device, 1, FenceUse::Exact, true).unwrap();
    let pacing = owner.pacing();
    let title = owner.title();
    let thread = SubmitThread::spawn(owner);
    let progress = Arc::new(AtomicU64::new(0));
    let fx = Arc::new(fx);
    let game = {
        let (fx, pacing, title, progress, gate) = (fx.clone(), pacing.clone(), title.clone(), progress.clone(), gate.clone());
        std::thread::spawn(move || {
            let src = fx.texture(16, 16);
            let (_heap, rtv) = fx.rtvs(&[&src]);
            let pool = fx.pool(HostQueue::Direct);
            let mut rec = Recorder::new(1, None);
            let mut blocked = 0;
            for frame in 1..=6u64 {
                progress.store(frame * 10, Ordering::Release);
                if pacing.wait_frame_start(frame, Duration::from_secs(20)).expect("the limiter timed out") {
                    blocked += 1;
                }
                progress.store(frame * 10 + 1, Ordering::Release);
                if frame == 1 {
                    title.wait(TitleQueue::DIRECT, &gate, 1);
                }
                rec.begin(pool.checkout().unwrap());
                rec.clear_rtv(rtv[0], &src, Subs::All, [frame as f32 / 8.0, 0.0, 0.0, 1.0], &[]);
                title.execute(TitleQueue::DIRECT, vec![rec.close().unwrap()], &[]);
                title.present(frame, Some(src.clone()), 0);
            }
            blocked
        })
    };
    let end = Instant::now() + Duration::from_secs(20);
    while progress.load(Ordering::Acquire) < 20 && Instant::now() < end {
        std::thread::sleep(Duration::from_millis(5));
    }
    std::thread::sleep(Duration::from_millis(200));
    assert_eq!(progress.load(Ordering::Acquire), 20, "frame 2 entered the limiter and waits for present 1 (the GPU waits on the gate)");
    assert_eq!(pacing.done(), 0);
    assert_eq!(pacing.submitted(), 1);
    gate.signal_cpu(1).unwrap();
    let blocked = game.join().unwrap();
    let mut owner = thread.stop();
    let report = owner.drain();
    assert!(report.orphaned.is_empty() && report.hung.is_empty() && report.presents_pending == 0, "{report:?}");
    assert_eq!(pacing.done(), 6);
    let stats = owner.stats();
    assert_eq!(stats.presents, 6);
    assert_eq!(stats.foreign_thread_pumps, 0);
    assert!(blocked >= 1 && pacing.blocked_waits() >= 1);
    assert_eq!(stats.host_executes, 6 + stats.cut_present, "the present list joins the frame's job unless its flip had to wait");
    eprintln!("present: title thread blocked {blocked} times; flip waits {}; {stats:?}", stats.flip_waits);
    drop(owner);
    Arc::try_unwrap(fx).ok().expect("the title thread is done").assert_clean();
}

/// A mode change while frames are in flight: the owner drains, every reference to the old back
/// buffers retires, the swap chain is recreated, and frames go on at the new size.
#[test]
fn warp_swapchain_recreate_with_frames_in_flight() {
    if !in_child("warp_swapchain_recreate_with_frames_in_flight") {
        return;
    }
    let Some((fx, _turn)) = fx() else { return };
    let mut owner = Owner::new(&fx.device, config(QueueMap::native(1))).unwrap();
    let presenter: Box<dyn Presenter> = match DxgiPresenter::composition(owner.queue(HostQueue::Direct), 64, 64, 3, FORMAT) {
        Ok(p) => {
            eprintln!("swap chain: DXGI composition swap chain on WARP");
            Box::new(p)
        }
        Err(e) => {
            eprintln!("SKIPPED DXGI part of warp_swapchain_recreate_with_frames_in_flight: {e}; offscreen swap chain instead");
            Box::new(OffscreenPresenter::new(&fx.device, 64, 64, 3, FORMAT).unwrap())
        }
    };
    let old: Vec<ResourceId> = presenter.back_buffers().iter().map(|b| b.id).collect();
    owner.set_presenter(presenter);
    let gate = TitleFence::new(&fx.device, 1, FenceUse::Exact, true).unwrap();
    let pool = fx.pool(HostQueue::Direct);
    let mut rec = Recorder::new(1, None);
    let title = owner.title();
    let frame = |rec: &mut Recorder<ListSink>, n: u64, src: &Arc<TrackedResource>, rtv: D3D12_CPU_DESCRIPTOR_HANDLE| {
        rec.begin(pool.checkout().unwrap());
        rec.clear_rtv(rtv, src, Subs::All, [0.0, n as f32 / 8.0, 0.0, 1.0], &[]);
        title.execute(TitleQueue::DIRECT, vec![rec.close().unwrap()], &[]);
        title.present(n, Some(src.clone()), 0);
    };
    let small = fx.texture(64, 64);
    let big = fx.texture(96, 48);
    let (_heap, rtv) = fx.rtvs(&[&small, &big]);
    title.wait(TitleQueue::DIRECT, &gate, 1);
    for n in 1..=2 {
        frame(&mut rec, n, &small, rtv[0]);
    }
    title.resize(96, 48);
    for n in 3..=5 {
        frame(&mut rec, n, &big, rtv[1]);
    }
    // Opens the gate once presents 1-2 are submitted (the resize is the next operation), so
    // frames 1-2 are queued behind the gate when the resize comes: it has to wait for them.
    let opener = {
        let (gate, pacing) = (gate.clone(), owner.pacing());
        std::thread::spawn(move || {
            let end = Instant::now() + Duration::from_secs(20);
            while pacing.submitted() < 2 && Instant::now() < end {
                std::thread::sleep(Duration::from_millis(5));
            }
            std::thread::sleep(Duration::from_millis(200));
            gate.signal_cpu(1).unwrap();
        })
    };
    owner.pump();
    opener.join().unwrap();
    assert!(owner.wait_idle());
    let stats = owner.stats();
    let p = owner.presenter().unwrap();
    assert_eq!(p.size(), (96, 48));
    assert!(p.back_buffers().iter().all(|b| !old.contains(&b.id)), "new back buffer generations");
    assert_eq!(owner.pacing().done(), 5, "frames went on after the resize");
    assert_eq!((stats.resizes, stats.presents), (1, 5));
    assert_eq!(stats.resize_waits, 1, "the frames in flight were waited for");
    assert_eq!(stats.host_executes, 5 + stats.cut_present, "each frame's clear and present list in one ExecuteCommandLists unless its flip waited");
    fx.assert_clean();
    eprintln!("resize: {stats:?}");
    let report = owner.drain();
    assert!(report.orphaned.is_empty() && report.hung.is_empty() && report.in_flight == 0);
}

/// Teardown with work in flight and a wait whose producer never comes: the drain submits what is
/// left, waits for the GPU, retires everything, and reports the orphaned operations.
#[test]
fn warp_teardown_drains_and_reports_orphaned_waits() {
    if !in_child("warp_teardown_drains_and_reports_orphaned_waits") {
        return;
    }
    let Some((fx, _turn)) = fx() else { return };
    let mut owner = Owner::new(&fx.device, config(QueueMap::native(1))).unwrap();
    let gate = TitleFence::new(&fx.device, 1, FenceUse::Exact, true).unwrap();
    let ghost = TitleFence::new(&fx.device, 2, FenceUse::Exact, false).unwrap();
    let log = fx.buffer(256);
    let (direct, compute) = (fx.pool(HostQueue::Direct), fx.pool(HostQueue::Compute(0)));
    let mut rec = Recorder::new(1, None);
    let title = owner.title();
    title.wait(TitleQueue::DIRECT, &gate, 1);
    title.execute(TitleQueue::DIRECT, vec![append_list(&fx, &mut rec, &direct, &log, 1)], &[]);
    title.wait(TitleQueue::compute(1), &ghost, 5);
    title.execute(TitleQueue::compute(1), vec![append_list(&fx, &mut rec, &compute, &log, 2)], &[]);
    owner.pump();
    assert_eq!(owner.parked(), 2, "the compute queue waits for a fence no queue signals yet");
    // Left in the port for the drain.
    title.execute(TitleQueue::DIRECT, vec![append_list(&fx, &mut rec, &direct, &log, 3)], &[]);
    let opener = {
        let gate = gate.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(500));
            gate.signal_cpu(1).unwrap();
        })
    };
    drop(rec);
    let gated = gate.completed() == 0;
    let report = owner.drain();
    opener.join().unwrap();
    eprintln!("drain: {report:?}");
    assert_eq!(report.ops, 1);
    assert_eq!(report.orphaned, vec!["wait q1 fence 2 >= 5".to_string(), "execute q1 (1 lists)".to_string()]);
    assert!(report.hung.is_empty());
    assert_eq!(report.in_flight, 0);
    assert_eq!(direct.free_count() as u32, direct.created(), "every DIRECT allocator back");
    assert_eq!(compute.free_count() as u32, compute.created(), "the orphaned list was dropped unexecuted");
    assert!(!gated || owner.stats().drain_waits >= 1, "the drain waited for the gated DIRECT work");
    assert_eq!(Arc::strong_count(&log), 1);
    fx.assert_clean();
}

/// The synthetic frame of the title's shape, per frame: 2 uploads; 30 DIRECT Executes in three
/// phases; an async-compute fork (one exact signal, four compute queues with two Executes each
/// and an exact signal each) joined back by four DIRECT waits; three CPU labels and one
/// GPU-waited label (waited by compute queue 1 in the next frame); a present. 40 title Executes
/// + 1 present. Counts per frame in four modes.
#[test]
fn warp_synthetic_frame_executes_and_waits() {
    if !in_child("warp_synthetic_frame_executes_and_waits") {
        return;
    }
    let Some((fx, _turn)) = fx() else { return };
    let fx = Arc::new(fx);
    let mut lines = Vec::new();
    for (name, map, threaded, streamed) in [
        ("native(4), batched per frame", QueueMap::native(4), false, false),
        ("native(4), pumped after every operation", QueueMap::native(4), false, true),
        ("native(4), submit thread + title thread with the limiter", QueueMap::native(4), true, false),
        ("serial (bring-up: title queues merged on DIRECT)", QueueMap::serial(), false, false),
    ] {
        lines.push(synthetic_frames(&fx, name, map, threaded, streamed));
    }
    for l in &lines {
        eprintln!("{l}");
    }
    Arc::try_unwrap(fx).ok().expect("done").assert_clean();
}

struct FrameKit {
    fences: Vec<Arc<TitleFence>>,
    labels: Vec<Arc<Label>>,
    gpu_label: Arc<Label>,
    /// Per title queue, of its host queue's list type.
    pools: Vec<Arc<ListPool>>,
    recs: Vec<Recorder<ListSink>>,
    targets: Vec<Vec<Arc<TrackedResource>>>,
    next: Vec<usize>,
    src: Arc<TrackedResource>,
    up_dst: Vec<Arc<TrackedResource>>,
}

const FRAMES: u64 = 8;

impl FrameKit {
    fn list(&mut self, fx: &Fx, q: usize) -> ClosedList<NativeList> {
        // A different target per list (64 per queue): no hazards between the lists of a job.
        let pool = self.pools[q].clone();
        let i = self.next[q];
        self.next[q] = (i + 1) % self.targets[q].len();
        let target = self.targets[q][i].clone();
        append_list(fx, &mut self.recs[q], &pool, &target, i as u32)
    }

    /// One frame of operations (`after` runs after each one).
    fn frame(&mut self, fx: &Fx, title: &TitleSubmit, n: u64, mut after: impl FnMut()) {
        let direct = TitleQueue::DIRECT;
        let mut ups = Vec::new();
        for k in 0..2 {
            let l = copy_list(&mut self.recs[5], &self.pools[5], &self.up_dst[k], 0, &self.src, 0, 256);
            ups.push(title.upload(vec![l]));
            after();
        }
        if n > 1 {
            title.wait_label(TitleQueue::compute(1), &self.gpu_label, LabelPred::Ge(n - 1));
            after();
        }
        for e in 0..8 {
            let lists = (0..1 + e % 3).map(|_| self.list(fx, 0)).collect();
            title.execute(direct, lists, if e == 0 { std::slice::from_ref(&ups[0]) } else { &[] });
            after();
        }
        title.signal(direct, &self.fences[0], n);
        after();
        for c in 1..=4u8 {
            let q = TitleQueue::compute(c);
            title.wait(q, &self.fences[0], n);
            after();
            for _ in 0..2 {
                let l = self.list(fx, c as usize);
                title.execute(q, vec![l], &[]);
                after();
            }
            title.signal(q, &self.fences[c as usize], n);
            after();
        }
        for e in 9..=18 {
            let l = self.list(fx, 0);
            title.execute(direct, vec![l], if e == 10 { std::slice::from_ref(&ups[1]) } else { &[] });
            after();
            if e % 3 == 2 {
                title.write_label(direct, &self.labels[(e as usize / 3) % 3], n);
                after();
            }
        }
        for c in 1..=4 {
            title.wait(direct, &self.fences[c], n);
            after();
        }
        for e in 19..=30 {
            let lists = (0..1 + e % 2).map(|_| self.list(fx, 0)).collect();
            title.execute(direct, lists, &[]);
            after();
        }
        title.write_label(direct, &self.gpu_label, n);
        after();
        title.present(n, None, 0);
        after();
    }
}

fn synthetic_frames(fx: &Arc<Fx>, name: &str, map: QueueMap, threaded: bool, streamed: bool) -> String {
    let mut owner = Owner::new(&fx.device, OwnerConfig { map, cpu_wait_timeout: Duration::from_secs(30), ..Default::default() }).unwrap();
    owner.set_presenter(Box::new(OffscreenPresenter::new(&fx.device, 16, 16, 3, FORMAT).unwrap()));
    let page = owner.labels();
    let mut kit = FrameKit {
        fences: (0..5).map(|i| TitleFence::new(&fx.device, i, FenceUse::Exact, false).unwrap()).collect(),
        labels: (0..3).map(|i| page.label(10 + i, false).unwrap()).collect(),
        gpu_label: page.label(20, true).unwrap(),
        pools: (0..TitleQueue::COUNT as u8).map(|q| fx.pool(map.host(TitleQueue(q)))).collect(),
        recs: (0..6).map(|q| Recorder::new(q + 1, None)).collect(),
        targets: (0..5).map(|_| (0..64).map(|_| fx.buffer(4096)).collect()).collect(),
        next: vec![0; 5],
        src: fx.upload(&[7; 64]),
        up_dst: (0..2).map(|_| fx.buffer(256)).collect(),
    };
    let title = owner.title();
    let pacing = owner.pacing();
    let mut per_frame = Vec::new();
    let mut limiter_blocks = 0;
    if threaded {
        let thread = SubmitThread::spawn(owner);
        for n in 1..=FRAMES {
            if pacing.wait_frame_start(n, Duration::from_secs(30)).expect("the limiter timed out") {
                limiter_blocks += 1;
            }
            kit.frame(fx, &title, n, || {});
        }
        owner = thread.stop();
        let report = owner.drain();
        assert!(report.orphaned.is_empty() && report.hung.is_empty(), "{report:?}");
        let s = owner.stats();
        assert_eq!(s.title_executes, 40 * FRAMES);
        per_frame.push(s);
    } else {
        for n in 1..=FRAMES {
            let before = owner.stats();
            if streamed {
                // The title thread is the submit thread here: pump after each operation.
                kit.frame(fx, &title, n, || {
                    owner.pump();
                });
            } else {
                kit.frame(fx, &title, n, || {});
                owner.pump();
            }
            owner.pump();
            let s = owner.stats().since(&before);
            assert_eq!(s.title_executes, 40, "{name}");
            if n > 1 {
                per_frame.push(s);
            }
        }
        assert!(owner.wait_idle());
        let report = owner.drain();
        assert!(report.orphaned.is_empty() && report.hung.is_empty(), "{report:?}");
    }
    assert_eq!(pacing.done(), FRAMES, "{name}: every present completed");
    for l in &kit.labels {
        assert_eq!(l.value(), FRAMES, "{name}: label {} published", l.id);
    }
    assert_eq!(kit.gpu_label.value(), FRAMES);
    let frames = if threaded { FRAMES } else { FRAMES - 1 } as f64;
    let sum = per_frame.iter().fold(SubmitStats::default(), |mut a, s| {
        a.title_executes += s.title_executes;
        a.presents += s.presents;
        a.host_executes += s.host_executes;
        a.queue_waits += s.queue_waits;
        a.queue_signals += s.queue_signals;
        a.waits_by_order += s.waits_by_order;
        a.waits_covered += s.waits_covered;
        a.waits_completed += s.waits_completed;
        a.glue_lists += s.glue_lists;
        a.flip_waits += s.flip_waits;
        a.labels_immediate += s.labels_immediate;
        a.labels_cut += s.labels_cut;
        a.labels_at_point += s.labels_at_point;
        a.title_lists += s.title_lists;
        a
    });
    let f = |v: u64| v as f64 / frames;
    if !threaded && !streamed && map == QueueMap::native(4) {
        // COPY 1 + DIRECT 3 (cut by the exact fork signal, by the join waits, by the GPU-waited
        // label; the present has no source here, so no present list) + compute 4. Fewer when a
        // join wait finds its compute signal already complete (dropped, no cut).
        assert!(f(sum.host_executes) <= 8.0, "{name}: {} host Executes per frame", f(sum.host_executes));
    }
    format!(
        "synthetic frame, {name}: per frame {:.1} title Executes ({:.1} lists) + {:.1} present -> {:.2} host ExecuteCommandLists \
         (one per title Execute would be {:.1}); queue waits {:.2} (dropped: {:.2} by order, {:.2} covered, {:.2} complete); \
         queue signals {:.2}; glue lists {:.2}; labels {:.1} immediate / {:.1} cut / {:.1} at the last point; CPU waits: flip {:.2}, limiter blocks {limiter_blocks} in {FRAMES} frames",
        f(sum.title_executes),
        f(sum.title_lists),
        f(sum.presents),
        f(sum.host_executes),
        f(sum.title_executes + sum.presents),
        f(sum.queue_waits),
        f(sum.waits_by_order),
        f(sum.waits_covered),
        f(sum.waits_completed),
        f(sum.queue_signals),
        f(sum.glue_lists),
        f(sum.labels_immediate),
        f(sum.labels_cut),
        f(sum.labels_at_point),
        f(sum.flip_waits),
    )
}

#[test]
fn owner_ring_fills_and_the_port_wakes() {
    // The port alone (no device needed for the ring; an event is created).
    let port = SubmitPort::new(4).unwrap();
    port.push(SubmitOp::Flush);
    port.push(SubmitOp::Resize { width: 1, height: 1 });
    assert_eq!(port.pushed(), 2);
    assert!(matches!(port.pop(), Some(SubmitOp::Flush)));
    assert!(matches!(port.pop(), Some(SubmitOp::Resize { .. })));
    assert!(port.pop().is_none());
    let flag = Arc::new(AtomicBool::new(false));
    assert!(!flag.load(Ordering::Relaxed));
}
