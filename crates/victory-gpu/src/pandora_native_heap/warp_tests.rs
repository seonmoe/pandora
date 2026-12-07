//! The native heap on WARP with R1's recorder, each test in a child process with the D3D12 debug
//! layer on when it is installed (process-wide). Shaders are SM 6.6 (DXC + the SDK validator);
//! without them, without WARP, or without binding tier 3 the tests print `SKIPPED` and pass.

use super::*;
use crate::pandora_native_rec::*;
use std::sync::{Arc, Weak};
use windows::Win32::Foundation::{HANDLE, RECT};
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};
use windows::core::Interface;

const CHILD: &str = "VICTORY_NATIVE_HEAP_CHILD";

/// In the parent: runs `name` again in a child process and checks it passed (returns false).
/// In the child: turns the debug layer on and returns true.
fn in_child(name: &str) -> bool {
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &format!("pandora_native_heap::warp_tests::{name}"), "--nocapture", "--test-threads=1"])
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
            // VICTORY_D3D12_GBV=1: GPU-based validation too (descriptor types and states at
            // shader access).
            let gbv = std::env::var_os("VICTORY_D3D12_GBV").is_some_and(|v| v == "1");
            if gbv && let Ok(d1) = d.cast::<ID3D12Debug1>() {
                d1.SetEnableGPUBasedValidation(true);
            }
            eprintln!("{name}: D3D12 debug layer on{}", if gbv { " with GPU-based validation" } else { "" });
        } else {
            eprintln!("{name}: D3D12 debug layer not installed; running without it");
        }
    }
    true
}

/// A device with the native heap, a queue and a minimal submit owner (fixups from
/// [`CommittedStates`], one `ExecuteCommandLists`, a fence value, a [`RetireQueue`]).
struct Gpu {
    device: ID3D12Device,
    heap: Arc<NativeHeap>,
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    value: u64,
    event: HANDLE,
    info: Option<ID3D12InfoQueue>,
    pool: Arc<ListPool>,
    fixup_pool: Arc<ListPool>,
    committed: CommittedStates,
    in_flight: RetireQueue<(ClosedList<NativeList>, Option<NativeList>)>,
    validator: victory_shader::emit::validator::Validator,
    _turn: std::sync::MutexGuard<'static, ()>,
}

impl Gpu {
    fn new(test: &str) -> Option<Self> {
        Self::new_with_version_limit(test, usize::MAX)
    }

    fn new_with_version_limit(test: &str, version_limit: usize) -> Option<Self> {
        Self::with_heap(test, |device| NativeHeap::with_version_limit(device, NullTemplates::default(), version_limit))
    }

    fn with_heap(test: &str, create: impl FnOnce(&ID3D12Device) -> windows::core::Result<Arc<NativeHeap>>) -> Option<Self> {
        let turn = crate::indirect::tests::warp_turn();
        let Ok(adapter) = crate::host::warp_adapter() else {
            eprintln!("SKIPPED {test}: no WARP adapter");
            return None;
        };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the software adapter.
        if unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            eprintln!("SKIPPED {test}: no WARP device");
            return None;
        }
        let device = device?;
        // SAFETY: feature queries into structures of the given sizes.
        let (model, tier) = unsafe {
            let mut model = D3D12_FEATURE_DATA_SHADER_MODEL { HighestShaderModel: D3D_SHADER_MODEL_6_6 };
            let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
            let m = device.CheckFeatureSupport(D3D12_FEATURE_SHADER_MODEL, (&raw mut model).cast(), size_of_val(&model) as u32).is_ok()
                && model.HighestShaderModel.0 >= D3D_SHADER_MODEL_6_6.0;
            let t = device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32).is_ok()
                && options.ResourceBindingTier.0 >= D3D12_RESOURCE_BINDING_TIER_3.0;
            (m, t)
        };
        if !model || !tier {
            eprintln!("SKIPPED {test}: WARP lacks shader model 6.6 ({model}) or binding tier 3 ({tier})");
            return None;
        }
        use victory_shader::emit::validator::Validator;
        let Ok(validator) = Validator::load(Validator::default_path().as_deref()) else {
            eprintln!("SKIPPED {test}: no DXIL validator");
            return None;
        };
        let heap = create(&device).expect("native heap");
        // SAFETY: plain object creation on our device.
        unsafe {
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).ok()?;
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
            let event = CreateEventW(None, false, false, None).ok()?;
            let info: Option<ID3D12InfoQueue> = device.cast().ok();
            if let Some(q) = &info {
                q.ClearStoredMessages();
            }
            Some(Self {
                pool: ListPool::new(&device, D3D12_COMMAND_LIST_TYPE_DIRECT),
                fixup_pool: ListPool::new(&device, D3D12_COMMAND_LIST_TYPE_DIRECT),
                device,
                heap,
                queue,
                fence,
                value: 0,
                event,
                info,
                committed: CommittedStates::default(),
                in_flight: RetireQueue::default(),
                validator,
                _turn: turn,
            })
        }
    }

    /// DXC compile and validator signature; `None` (SKIPPED) without DXC.
    fn compile(&mut self, test: &str, src: &str, entry: &str, target: &str) -> Option<Vec<u8>> {
        let Ok(mut code) = crate::hlsl::dxc_compile_for("native heap test", src, entry, target) else {
            eprintln!("SKIPPED {test}: no DXC");
            return None;
        };
        self.validator.validate(&mut code).unwrap_or_else(|e| panic!("{entry}: invalid DXIL: {e}"));
        Some(code)
    }

    /// A compute pipeline with its root signature from the shader.
    fn compute(&mut self, test: &str, src: &str, entry: &str, key: u64, params: Vec<RootParam>) -> Option<Arc<Pipeline>> {
        let code = self.compile(test, src, entry, "cs_6_6")?;
        // SAFETY: the bytecode outlives each creation call.
        unsafe {
            let root: ID3D12RootSignature = self.device.CreateRootSignature(0, &code).unwrap();
            let pso: ID3D12PipelineState = self
                .device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                    ..Default::default()
                })
                .unwrap();
            Some(Pipeline::new(key, pso, RootLayout::new(key, root, params), BindPoint::Compute))
        }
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
                sink.finish().unwrap()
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
        // SAFETY: closed lists; they and what they name stay alive in `in_flight` until the
        // fence passes `value`.
        unsafe {
            if let Some((fence, v)) = gate {
                self.queue.Wait(fence, v).unwrap();
            }
            self.queue.ExecuteCommandLists(&cmds);
            self.queue.Signal(&self.fence, self.value).unwrap();
        }
        self.committed.executed();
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

    fn completed(&self) -> u64 {
        // SAFETY: a plain query.
        unsafe { self.fence.GetCompletedValue() }
    }

    /// Retires every list whose fence value completed.
    fn retire_lists(&mut self) -> usize {
        let done = self.completed();
        self.in_flight.retire(done)
    }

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

    fn make(&self, size: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, flags: D3D12_RESOURCE_FLAGS) -> ID3D12Resource {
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

    /// A default-heap buffer (UAV allowed).
    fn buffer(&self, size: u64) -> Arc<TrackedResource> {
        let r = self.make(size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        TrackedResource::buffer(ResourceId::next(), 1, r)
    }

    /// An upload buffer holding `words` (at least 256 bytes).
    fn upload(&self, words: &[u32]) -> Arc<TrackedResource> {
        let bytes = (words.len() * 4).max(256) as u64;
        let r = self.make(bytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, D3D12_RESOURCE_FLAG_NONE);
        let mut data = std::ptr::null_mut();
        // SAFETY: an upload buffer of at least `words` dwords.
        unsafe {
            r.Map(0, None, Some(&mut data)).unwrap();
            std::ptr::copy_nonoverlapping(words.as_ptr(), data.cast::<u32>(), words.len());
            r.Unmap(0, None);
        }
        TrackedResource::fixed_buffer(ResourceId::next(), 1, r, D3D12_RESOURCE_STATE_GENERIC_READ)
    }

    fn readback(&self, size: u64) -> Arc<TrackedResource> {
        let r = self.make(size, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_FLAG_NONE);
        TrackedResource::fixed_buffer(ResourceId::next(), 1, r, D3D12_RESOURCE_STATE_COPY_DEST)
    }

    fn recorder(&self, bindings: Option<Box<dyn BindingSource>>) -> Recorder<ListSink> {
        let mut rec = Recorder::new(1, bindings);
        rec.begin(self.pool.checkout().unwrap());
        rec.set_descriptor_heaps(&self.heap.heaps());
        rec
    }
}

/// A raw SRV of a whole buffer of `bytes` (title address `0x1_0000_0000 + slot * 0x100`).
fn raw_view(b: &Arc<TrackedResource>, bytes: u64, slot: u32) -> SlotView {
    let w = BufferWindow { offset: 0, bytes, backing_bytes: bytes, address: 0x1_0000_0000 + u64::from(slot) * 0x100, stride: 0, kind: BufferKind::Raw };
    SlotView::buffer(b, &w, false).unwrap()
}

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

/// Eight whole-heap reads: `output[i] = ResourceDescriptorHeap[slot i].Load(0)`.
const HEAP_READ: &str = r#"
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=8, b0), UAV(u0)"
cbuffer U : register(b0) { uint4 a; uint4 b; };
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {
    uint slots[8] = { a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w };
    [unroll] for (uint i = 0; i < 8; i++) {
        ByteAddressBuffer buf = ResourceDescriptorHeap[slots[i]];
        output.Store(i * 4, buf.Load(0));
    }
}
"#;

fn heap_read_params() -> Vec<RootParam> {
    vec![RootParam::Constants { words: 8 }, RootParam::Uav]
}

fn record_slot_read(gpu: &Gpu, pipe: &Arc<Pipeline>, slots: [u32; 8]) -> (ClosedList<NativeList>, Arc<TrackedResource>) {
    let (out, back) = (gpu.buffer(256), gpu.readback(256));
    let mut rec = gpu.recorder(None);
    assert!(gpu.heap.bind_identity(&mut rec));
    rec.set_pipeline(pipe);
    rec.set_root_constants(BindPoint::Compute, 0, 0, &slots);
    rec.set_root_view(BindPoint::Compute, 1, RootParam::Uav, &out, 0, true);
    rec.dispatch(1, 1, 1);
    rec.copy_buffer(&back, 0, &out, 0, 32);
    (rec.close().unwrap(), back)
}

/// Reads eight slots through the heap; returns the eight words.
fn read_slots(gpu: &mut Gpu, pipe: &Arc<Pipeline>, slots: [u32; 8]) -> Vec<u32> {
    let (closed, back) = record_slot_read(gpu, pipe, slots);
    let v = gpu.submit(vec![closed], None);
    gpu.wait(v);
    gpu.retire_lists();
    read_words(&back, 8)
}

#[test]
fn warp_directory_keeps_more_than_sixteen_open_generations_on_one_heap() {
    const T: &str = "warp_directory_keeps_more_than_sixteen_open_generations_on_one_heap";
    if !in_child(T) {
        return;
    }
    let Some(mut gpu) = Gpu::with_heap(T, |device| NativeHeap::with_directory(device, NullTemplates::default(), 1)) else { return };
    let Some(pipe) = gpu.compute(T, HEAP_READ, "main", 0xA6, heap_read_params()) else { return };
    let empty = gpu.heap.pin_identity().unwrap();
    const SLOT: u32 = 40;
    const STABLE: u32 = 47;
    const ADDRESS_ONLY: u32 = 48;
    let stable = gpu.upload(&[0xC0FFEE]);
    gpu.heap.write_slot(STABLE, raw_view(&stable, 4, STABLE), None).unwrap();
    let mut traversal = SlotView::null(NullKind::SrvBuffer);
    traversal.address = 0x1_0000_1234;
    traversal.meta = MetaRecord::buffer(traversal.address, 4, 0, 0);
    gpu.heap.write_slot(ADDRESS_ONLY, traversal, None).unwrap();
    let mut holds = Vec::new();
    let mut recordings = Vec::new();
    let mut readbacks = Vec::new();
    for value in 1..=24 {
        let backing = gpu.upload(&[value]);
        let next = raw_view(&backing, u64::from(value) * 4, SLOT).after_copy(u64::from(value));
        let meta = next.meta;
        gpu.heap.write_slot(SLOT, next, None).unwrap();
        assert_eq!(gpu.heap.pin_identity().unwrap().copy_ticket(), u64::from(value - 1));
        gpu.heap.commit_directory();
        let held = gpu.heap.pin_identity().unwrap();
        let physical = held.physical_slot(SLOT);
        assert_eq!(held.view_key(), empty.view_key());
        assert_eq!(held.physical_slot(STABLE), STABLE);
        assert_eq!(held.side_meta(held.physical_slot(ADDRESS_ONLY)).address(), 0x1_0000_1234);
        assert_eq!(held.side_meta(physical), meta);
        let tagged = SLOT * 32 | victory_shader::emit::NATIVE_LOGICAL_TABLE_BIT;
        assert_eq!(held.bound_view(tagged).map(|view| view.ptr), Some(held.gpu_handle(physical)));
        assert!(empty.bound_view(tagged).is_none());
        assert_eq!(held.copy_ticket(), u64::from(value));
        assert_eq!(physical == SLOT, value == 1);
        let (recording, readback) = record_slot_read(&gpu, &pipe, [physical; 8]);
        holds.push(held);
        recordings.push(recording);
        readbacks.push(readback);
    }
    assert_eq!(empty.physical_slot(SLOT), NULL_SLOT);
    assert_eq!(gpu.heap.stats().versions, 1);
    assert_eq!(gpu.heap.stats().version_limit_hits, 0);
    assert_eq!(gpu.heap.stats().directory_exhausted, 0);
    gpu.heap.clear_slot(SLOT).unwrap();
    gpu.heap.commit_directory();
    assert_eq!(gpu.heap.pin_identity().unwrap().physical_slot(SLOT), NULL_SLOT);
    let submitted = gpu.submit(recordings, None);
    gpu.wait(submitted);
    assert_eq!(gpu.retire_lists(), readbacks.len());
    for (i, readback) in readbacks.iter().enumerate() {
        assert_eq!(read_words(readback, 8), [i as u32 + 1; 8]);
    }
    drop(holds);
    gpu.heap.write_slot(SLOT, raw_view(&stable, 4, SLOT), None).unwrap();
    gpu.heap.commit_directory();
    assert_eq!(gpu.heap.pin_identity().unwrap().physical_slot(SLOT), SLOT);
}

#[test]
fn warp_concurrent_snapshots_fill_disjoint_ranges() {
    const T: &str = "warp_concurrent_snapshots_fill_disjoint_ranges";
    if !in_child(T) {
        return;
    }
    let Some(mut gpu) = Gpu::with_heap(T, |device| NativeHeap::with_directory(device, NullTemplates::default(), 1)) else { return };
    let Some(pipe) = gpu.compute(T, HEAP_READ, "main", 0xA7, heap_read_params()) else { return };
    let lease = gpu.heap.pin_tables().unwrap();
    let views: Vec<_> = (1..=8).map(|value| {
        let backing = gpu.upload(&[value]);
        raw_view(&backing, 4, value)
    }).collect();
    let start = std::sync::Barrier::new(8);
    let tables = std::thread::scope(|scope| {
        let workers: Vec<_> = views.into_iter().map(|view| {
            let (start, lease) = (&start, &lease);
            scope.spawn(move || {
                let slots: [SlotView; 32] = std::array::from_fn(|_| view.clone());
                start.wait();
                let first = lease.make_snapshot(&slots).unwrap();
                let second = lease.make_snapshot(&slots).unwrap();
                assert_eq!(second.first, first.first + first.len);
                (first, second)
            })
        }).collect();
        workers.into_iter().map(|thread| thread.join().unwrap()).collect::<Vec<_>>()
    });
    let slots = std::array::from_fn(|i| tables[i].0.first + i as u32);
    assert_eq!(read_slots(&mut gpu, &pipe, slots), (1..=8).collect::<Vec<_>>());
    let slots = std::array::from_fn(|i| tables[i].1.first + i as u32);
    assert_eq!(read_slots(&mut gpu, &pipe, slots), (1..=8).collect::<Vec<_>>());
    gpu.assert_clean();
}

#[test]
fn warp_published_capture_is_shared_and_keeps_displaced_slots_live() {
    const T: &str = "warp_published_capture_is_shared_and_keeps_displaced_slots_live";
    if !in_child(T) {
        return;
    }
    let Some(mut gpu) = Gpu::with_heap(T, |device| NativeHeap::with_directory(device, NullTemplates::default(), 1)) else { return };
    let Some(pipe) = gpu.compute(T, HEAP_READ, "main", 0xA8, heap_read_params()) else { return };
    let first = gpu.upload(&[7]);
    let last = gpu.upload(&[9]);
    let heap = gpu.heap.clone();
    let capture = std::thread::spawn(move || {
        let first = raw_view(&first, 4, 17).after_copy(13);
        let last = raw_view(&last, 4, 19).after_copy(29);
        publication::Capture::from_views(&heap, (0..68).map(|i| match i {
            0 | 67 => Some(first.clone()),
            63 | 65 => Some(last.clone()),
            _ => None,
        }))
    }).join().unwrap();
    let first_reader = gpu.heap.pin_tables().unwrap();
    let second_reader = gpu.heap.pin_identity().unwrap();
    let (_, first, len) = capture.span(&first_reader).unwrap();
    assert_eq!(capture.span(&second_reader), Some((0, first, len)));
    let in_flight = capture.clone();
    drop(capture);
    let replacement = gpu.upload(&[11]);
    let capture = publication::Capture::from_views(&gpu.heap, [Some(raw_view(&replacement, 4, 23).after_copy(37))]);
    let (_, next, _) = capture.span(&second_reader).unwrap();
    assert!(!(first..first + len).contains(&next));
    assert_eq!(capture.copy_ticket, 37);
    assert_eq!(in_flight.copy_ticket, 29);
    assert_eq!(first_reader.logical_address(first + 63), Some(0x1_0000_1300));
    let selected = [0, 1, 62, 63, 64, 65, 66, 67].map(|i| in_flight.index(i));
    assert_ne!(selected[0], capture.index(0));
    assert_eq!(read_slots(&mut gpu, &pipe, selected), [7, 0, 0, 9, 0, 9, 0, 7]);
    drop(in_flight);
    assert_eq!(read_slots(&mut gpu, &pipe, [capture.index(0); 8]), [11; 8]);
    // Finish this recorder's page so that the next refill can reclaim the
    // retired page from the other recorder.
    let tail = publication::Capture::from_views(&gpu.heap, (1..CHUNK_SLOTS).map(|_| None));
    assert_eq!(tail.span(&first_reader), Some((0, next + 1, CHUNK_SLOTS - 1)));
    let reused = publication::Capture::from_views(&gpu.heap, (0..len).map(|_| None));
    assert_eq!(reused.span(&first_reader), Some((0, first, len)));

    let raw = raw_view(&replacement, 4, 23);
    let key = RawRootKey::of(&raw).unwrap();
    let owner = gpu.heap.raw_root(key, &raw).unwrap();
    assert!(Arc::ptr_eq(&owner, &gpu.heap.raw_root(key, &raw).unwrap()));
    let wide = raw_view(&replacement, 8, 23);
    let wide = gpu.heap.raw_root(RawRootKey::of(&wide).unwrap(), &wide).unwrap();
    assert_ne!(owner.slot(), wide.slot());
    assert_eq!(read_slots(&mut gpu, &pipe, [owner.slot(); 8]), [11; 8]);

    let template = gpu.heap.cpu_template(&raw).unwrap();
    let copy_a = gpu.heap.persistent_view_from_template(&template, &raw, (raw.gpu_meta(), raw.stride_word, raw.address)).unwrap();
    let copy_b = gpu.heap.persistent_view_from_template(&template, &raw, (raw.gpu_meta(), raw.stride_word, raw.address)).unwrap();
    assert_ne!(copy_a.slot(), copy_b.slot());
    assert_eq!(read_slots(&mut gpu, &pipe, [copy_a.slot(); 8]), [11; 8]);
    assert_eq!(read_slots(&mut gpu, &pipe, [copy_b.slot(); 8]), [11; 8]);
    gpu.assert_clean();
}

#[test]
fn warp_cached_directory_follows_view_and_sampler_publications() {
    const T: &str = "warp_cached_directory_follows_view_and_sampler_publications";
    if !in_child(T) {
        return;
    }
    let Some(gpu) = Gpu::with_heap(T, |device| NativeHeap::with_directory(device, NullTemplates::default(), 2)) else { return };
    let mut cached = Default::default();
    let empty = gpu.heap.pin_current(true, &mut cached).unwrap();
    assert!(Arc::ptr_eq(&empty, &gpu.heap.pin_current(true, &mut cached).unwrap()));
    let buffer = gpu.upload(&[7]);
    gpu.heap.write_slot(11, raw_view(&buffer, 4, 11).after_copy(13), None).unwrap();
    assert!(Arc::ptr_eq(&empty, &gpu.heap.pin_current(true, &mut cached).unwrap()));
    gpu.heap.commit_directory();
    let current = gpu.heap.pin_current(true, &mut cached).unwrap();
    assert_eq!(empty.physical_slot(11), NULL_SLOT);
    assert_eq!(current.physical_slot(11), 11);
    assert_eq!(current.copy_ticket(), 13);
    assert_ne!(empty.directory_va(), current.directory_va());

    let sampler = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_POINT,
        AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    gpu.heap.write_sampler(12, &sampler).unwrap();
    let sampled = gpu.heap.pin_current(true, &mut cached).unwrap();
    assert_ne!(current.key(), sampled.key());
    assert_eq!(current.directory_va(), sampled.directory_va());
    assert_eq!(sampled.copy_ticket(), 13);
    gpu.heap.clear_directory();
    assert_eq!(gpu.heap.pin_current(true, &mut cached).unwrap().physical_slot(11), NULL_SLOT);
    assert_eq!(sampled.physical_slot(11), 11);
    gpu.assert_clean();
}

#[test]
fn warp_identity_rewrite_rotates_then_reuses_the_recorded_heap() {
    const T: &str = "warp_identity_rewrite_rotates_then_reuses_the_recorded_heap";
    if !in_child(T) {
        return;
    }
    let Some(mut gpu) = Gpu::new_with_version_limit(T, 2) else { return };
    let Some(pipe) = gpu.compute(T, HEAP_READ, "main", 0xA2, heap_read_params()) else { return };
    let (a, b) = (gpu.upload(&[0xAAAA]), gpu.upload(&[0xBBBB]));
    let old = raw_view(&a, 128, 40);
    let new = raw_view(&b, 256, 40);
    let (old_meta, new_meta) = (old.meta, new.meta);
    let captured = old.after_copy(11);
    gpu.heap.write_slot(40, captured.clone(), None).unwrap();
    let tables_only = gpu.heap.pin_tables().unwrap();
    let independent_table = tables_only.make_snapshot(&[captured.clone()]).unwrap();
    assert!(!tables_only.reads_identity());
    let old_read = gpu.heap.pin_identity().unwrap();
    let first_heap = old_read.gpu_handle(0);
    let (old_list, old_back) = record_slot_read(&gpu, &pipe, [40; 8]);

    // Rewrite before submission. The old descriptor and its metadata must
    // survive even though this recording has no submit fence yet.
    assert_eq!(gpu.heap.write_slot(40, new.after_copy(12), None), Ok(Published::Deferred));
    assert_eq!(gpu.heap.side_meta(40), old_meta);
    let (table, _, accesses) = gpu.heap.make_table(1, 1, &[(0, Source::Slot(40))]).unwrap();
    assert_eq!(gpu.heap.side_meta(table.first), new_meta);
    assert_eq!(accesses[0].resource.id, b.id);
    let new_read = gpu.heap.pin_identity().unwrap();
    assert_ne!(new_read.gpu_handle(0), first_heap);
    assert_ne!(new_read.side_va(SideTable::Meta), old_read.side_va(SideTable::Meta));
    assert_eq!(old_read.side_meta(40), old_meta);
    assert_eq!(new_read.side_meta(40), new_meta);
    assert_eq!(tables_only.side_meta(independent_table.first), old_meta);
    assert_eq!((old_read.copy_ticket(), new_read.copy_ticket()), (11, 12));
    let (fresh_table, _, _) = new_read.make_table(1, 1, &[(0, Source::Slot(40))]).unwrap();
    assert_eq!(fresh_table.gpu_handle(), new_read.gpu_handle(fresh_table.first));
    assert_eq!(table.gpu_handle(), old_read.gpu_handle(table.first));
    assert_eq!((table.copy_ticket(), fresh_table.copy_ticket()), (12, 12));
    let captured = old_read.make_snapshot(&[captured]).unwrap();
    assert_eq!(captured.copy_ticket(), 11);
    assert_eq!(old_read.side_meta(captured.first), old_meta);
    assert_eq!(captured.gpu_handle(), old_read.gpu_handle(captured.first));
    drop(old_read);
    let (new_list, new_back) = record_slot_read(&gpu, &pipe, [40; 8]);
    gpu.heap.write_slot(43, raw_view(&b, 256, 43), None).unwrap();
    assert!(gpu.heap.pin_identity().is_none());
    assert_eq!(gpu.heap.stats().version_limit_hits, 1);
    // SAFETY: this test owns the device and the new fence.
    let copy: ID3D12Fence = unsafe { gpu.device.CreateFence(11, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let old_fence = gpu.submit(vec![old_list], None);
    let new_fence = gpu.submit(vec![new_list], Some((&copy, new_read.copy_ticket())));
    gpu.wait(old_fence);
    assert_eq!(read_words(&old_back, 8), [0xAAAA; 8]);
    assert!(gpu.completed() < new_fence);
    assert_eq!(gpu.retire_lists(), 1);
    // SAFETY: the CPU signal represents the new version's COPY completion.
    unsafe { copy.Signal(12) }.unwrap();
    gpu.wait(new_fence);
    assert_eq!(read_words(&new_back, 8), [0xBBBB; 8]);
    assert_eq!(gpu.retire_lists(), 1);
    assert_eq!(gpu.heap.side_meta(40), new_meta);

    // The old packet has retired. The second version is still leased, so
    // the next publication can catch up the first physical heap in place.
    gpu.heap.write_slot(40, raw_view(&a, 128, 40), None).unwrap();
    let reused = gpu.heap.pin_identity().unwrap();
    assert_eq!(reused.gpu_handle(0), first_heap);
    assert_eq!(reused.side_meta(40), old_meta);
    assert_eq!(new_read.side_meta(40), new_meta);
    assert_eq!(gpu.heap.stats().versions, 2);
    assert_eq!(gpu.heap.stats().version_reuses, 1);
    drop((reused, new_read, table, fresh_table, captured, accesses));

    // The title copies the pending record. Changing its source later does
    // not retarget that copy, and a self-copy must preserve its upload gate.
    assert_eq!(gpu.heap.write_slot(41, raw_view(&b, 256, 41), Some(7)), Ok(Published::Parked));
    gpu.heap.copy_slots(41, 41, 1).unwrap();
    gpu.heap.copy_slots(42, 41, 1).unwrap();
    gpu.heap.clear_slot(41).unwrap();
    assert!(gpu.heap.backing(42).is_none());
    assert_eq!(gpu.heap.uploads_completed(6), 0);
    assert_eq!(gpu.heap.uploads_completed(7), 1);
    assert!(gpu.heap.backing(41).is_none());
    assert_eq!(read_slots(&mut gpu, &pipe, [42; 8]), [0xBBBB; 8]);
    gpu.assert_clean();
}

#[test]
fn warp_retired_typed_slot_keeps_its_view_kind_and_placement() {
    const T: &str = "warp_retired_typed_slot_keeps_its_view_kind_and_placement";
    if !in_child(T) {
        return;
    }
    let Some(mut gpu) = Gpu::new(T) else { return };
    let typed = HEAP_READ.replace("ByteAddressBuffer buf", "Buffer<uint> buf");
    let Some(pipe) = gpu.compute(T, &typed, "main", 0xA3, heap_read_params()) else { return };
    let placement = Arc::new(());
    let held = Arc::downgrade(&placement);
    let buffer = gpu.upload(&[0xAA55]);
    let buffer = buffer.retain_owner(placement);
    let view = SlotView::buffer(&buffer, &BufferWindow {
        offset: 0, bytes: 4, backing_bytes: 256, address: 0x2000, stride: 4,
        kind: BufferKind::Typed { format: DXGI_FORMAT_R32_UINT, element: 4, integer: true, signed: false },
    }, false).unwrap();
    drop(buffer);
    gpu.heap.write_slot(17, view, None).unwrap();
    let (old, back) = record_slot_read(&gpu, &pipe, [17; 8]);
    gpu.heap.clear_slot(17).unwrap();
    assert!(gpu.heap.backing(17).is_none());
    assert!(held.upgrade().is_some());
    let value = gpu.submit(vec![old], None);
    assert_eq!(read_slots(&mut gpu, &pipe, [17; 8]), [0; 8]);
    gpu.wait(value);
    assert_eq!(read_words(&back, 8), [0xAA55; 8]);
    for _ in 0..4 {
        gpu.heap.end_frame(value);
        gpu.heap.retire(gpu.completed());
    }
    assert!(held.upgrade().is_none());
    gpu.assert_clean();
}

/// A device method writes slots 7 and 0x57FFF (the last persistent table slot); a copy puts
/// slot 7 into slot 9; shaders read all three through `ResourceDescriptorHeap[N]`.
#[test]
fn warp_identity_write_reads_through_the_heap() {
    const T: &str = "warp_identity_write_reads_through_the_heap";
    if !in_child(T) {
        return;
    }
    let Some(mut gpu) = Gpu::new(T) else { return };
    let Some(pipe) = gpu.compute(T, HEAP_READ, "main", 0xA1, heap_read_params()) else { return };
    let (a, b) = (gpu.upload(&[0x1111]), gpu.upload(&[0x2222]));
    assert_eq!(gpu.heap.write_slot(7, raw_view(&a, 256, 7), None), Ok(Published::Now));
    assert_eq!(gpu.heap.write_slot(0x57FFF, raw_view(&b, 256, 0x57FFF), None), Ok(Published::Now));
    gpu.heap.copy_slots(9, 7, 1).unwrap();
    assert!(gpu.heap.write_slot(0x58000, raw_view(&a, 256, 0), None).is_err(), "the arena is not an identity slot");
    let wrap = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    let sampler = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: wrap,
        AddressV: wrap,
        AddressW: wrap,
        MaxAnisotropy: 1,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    gpu.heap.write_sampler(84, &sampler).unwrap();
    let got = read_slots(&mut gpu, &pipe, [7, 0x57FFF, 9, 7, 9, 0x57FFF, 7, 7]);
    assert_eq!(got, [0x1111, 0x2222, 0x1111, 0x1111, 0x1111, 0x2222, 0x1111, 0x1111]);
    // The side tables went with the slots (the copy included).
    assert_eq!(gpu.heap.side_meta(7), raw_view(&a, 256, 7).meta);
    assert_eq!(gpu.heap.side_meta(9), gpu.heap.side_meta(7));
    assert_eq!(gpu.heap.side_words(0x57FFF), (0, 0x1_0000_0000 + 0x57FFF * 0x100));
    assert_eq!(gpu.heap.generation(9), 1);
    let s = gpu.heap.stats();
    assert_eq!((s.writes, s.copies, s.sampler_writes), (2, 1, 1));
    eprintln!("{T}: side tables in {} memory", if s.card_memory { "GPU_UPLOAD" } else { "upload" });
    gpu.assert_clean();
}

#[test]
fn warp_table_readers_pin_the_sampler_version() {
    const T: &str = "warp_table_readers_pin_the_sampler_version";
    if !in_child(T) {
        return;
    }
    let Some(gpu) = Gpu::new_with_version_limit(T, 2) else { return };
    let old = gpu.heap.pin_tables().unwrap();
    let first = old.key();
    let wrap = D3D12_TEXTURE_ADDRESS_MODE_WRAP;
    let mut sampler = D3D12_SAMPLER_DESC {
        Filter: D3D12_FILTER_MIN_MAG_MIP_LINEAR,
        AddressU: wrap,
        AddressV: wrap,
        AddressW: wrap,
        MaxAnisotropy: 1,
        MaxLOD: f32::MAX,
        ..Default::default()
    };
    gpu.heap.write_sampler(84, &sampler).unwrap();
    let new = gpu.heap.pin_tables().unwrap();
    assert_ne!(new.key(), first);

    sampler.AddressU = D3D12_TEXTURE_ADDRESS_MODE_CLAMP;
    gpu.heap.write_sampler(84, &sampler).unwrap();
    assert!(gpu.heap.pin_tables().is_none());
    drop(old);
    assert_eq!(gpu.heap.pin_tables().unwrap().key(), first);
    assert_eq!(gpu.heap.stats().versions, 2);
    gpu.assert_clean();
}

/// Untouched identity slots, the null slot 999,999, an arena slot no table holds and a
/// released slot all read zero.
#[test]
fn warp_null_slots_read_zero() {
    const T: &str = "warp_null_slots_read_zero";
    if !in_child(T) {
        return;
    }
    let Some(mut gpu) = Gpu::new(T) else { return };
    let Some(pipe) = gpu.compute(T, HEAP_READ, "main", 0xA2, heap_read_params()) else { return };
    let a = gpu.upload(&[0xAAAA]);
    gpu.heap.write_slot(3, raw_view(&a, 256, 3), None).unwrap();
    gpu.heap.write_slot(4, raw_view(&a, 256, 4), None).unwrap();
    gpu.heap.clear_slot(4).unwrap();
    let got = read_slots(&mut gpu, &pipe, [12, NULL_SLOT, IDENTITY_SLOTS + 5, 4, 3, 0, IDENTITY_SLOTS - 1, NULL_SLOT - 1]);
    assert_eq!(got, [0, 0, 0, 0, 0xAAAA, 0, 0, 0]);
    // Released: typed null of the same kind, no buffer bound in the meta record, backing retired.
    assert_eq!(gpu.heap.side_meta(4), MetaRecord::UNBOUND);
    assert!(gpu.heap.backing(4).is_none());
    assert_eq!(gpu.heap.side_meta(NULL_SLOT), MetaRecord::UNBOUND);
    assert_eq!(gpu.heap.side_words(NULL_SLOT), (0, 0));
    let typed = r#"
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=8, b0), UAV(u0)"
cbuffer U : register(b0) { uint4 slots; uint4 unused; };
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {
    Texture2DArray<uint4> image = ResourceDescriptorHeap[slots.x];
    RWTexture3D<int4> target = ResourceDescriptorHeap[slots.y];
    target[uint3(0, 0, 0)] = int4(1, 2, 3, 4);
    output.Store4(0, image.Load(int4(0, 0, 0, 0)));
    output.Store4(16, asuint(target[uint3(0, 0, 0)]));
}
"#;
    let pipe = gpu.compute(T, typed, "main", 0xA3, heap_read_params()).expect("typed null shader");
    let array = victory_shader::emit::null_view_slot(7, 1, false);
    let volume = victory_shader::emit::null_view_slot(4, 2, true);
    assert_eq!(read_slots(&mut gpu, &pipe, [array, volume, 0, 0, 0, 0, 0, 0]), [0; 8]);
    gpu.assert_clean();
}

/// Snapshot table reads: through the table base as user data (`32 * base`, slot = byte >> 5,
/// as translated shaders compute it) and the meta record of the table's first slot.
const TABLE_READ: &str = r#"
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=4, b0), SRV(t248, space=1), UAV(u0)"
cbuffer U : register(b0) { uint4 ud; };
ByteAddressBuffer meta : register(t248, space1);
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {
    uint base = ud.x >> 5;
    [unroll] for (uint i = 0; i < 2; i++) {
        ByteAddressBuffer t = ResourceDescriptorHeap[base + i];
        output.Store(i * 4, t.Load(0));
    }
    output.Store4(16, meta.Load4(base * 16));
}
"#;

fn table_params() -> Vec<RootParam> {
    vec![RootParam::Constants { words: 4 }, RootParam::Srv, RootParam::Uav]
}

/// A compute program whose lane 0 recipe puts S cell 5 at entry 0 and S cell 6 at entry 1, the
/// table base going to user data word 0, and t248 at root 1.
fn table_program(key: u64) -> Arc<ProgramLayout> {
    let recipe = Recipe::from_words(0x7AB1E, 2, &[0x0_0005, 0x1_0006], &[], &[]);
    Arc::new(ProgramLayout {
        key,
        recipes: [Some(recipe), None, None, None],
        lanes: [Some(LaneRoot::UserData { param: 0, word: 0 }), None, None, None],
        side: vec![(1, SideTable::Meta)],
    })
}

/// One dispatch of [`TABLE_READ`] on `rec`.
fn record_table_read(rec: &mut Recorder<ListSink>, pipe: &Arc<Pipeline>, out: &Arc<TrackedResource>, back: &Arc<TrackedResource>) {
    let c = BindPoint::Compute;
    rec.set_pipeline(pipe);
    rec.set_root_view(c, 2, RootParam::Uav, out, 0, true);
    rec.dispatch(1, 1, 1);
    rec.copy_buffer(back, 0, out, 0, 32);
}

/// List 1 binds a snapshot table copied from identity slot 40 (backing A) and waits on a gate;
/// the device method then rewrites slot 40 to backing B and list 2 binds a new snapshot. When
/// the gate opens, list 1 reads A through its immutable table, list 2 reads B, and A stays
/// alive until the frame's fence has passed and the heap retired it. A write whose upload has
/// not finished waits for the upload fence. Arena chunks come back after their fences.
#[test]
fn warp_slot_rewrite_keeps_the_old_backing_until_its_fence() {
    const T: &str = "warp_slot_rewrite_keeps_the_old_backing_until_its_fence";
    if !in_child(T) {
        return;
    }
    let Some(mut gpu) = Gpu::new(T) else { return };
    let Some(pipe) = gpu.compute(T, TABLE_READ, "main", 0xB1, table_params()) else { return };
    let gate: ID3D12Fence = unsafe { gpu.device.CreateFence(0, D3D12_FENCE_FLAG_NONE) }.unwrap();
    let (a, b, other) = (gpu.upload(&[0xA0A0]), gpu.upload(&[0xB0B0]), gpu.upload(&[0x0E0E]));
    let weak_a: Weak<TrackedResource> = Arc::downgrade(&a);
    // A's view is 128 bytes (meta last 127), B's 256 (last 255): the table's side words are
    // copies as immutable as its descriptors.
    let (meta_a, meta_b) = (raw_view(&a, 128, 40).meta, raw_view(&b, 256, 40).meta);
    gpu.heap.write_slot(40, raw_view(&a, 128, 40), None).unwrap();
    gpu.heap.write_slot(41, raw_view(&other, 256, 41), None).unwrap();
    let mut source = RecipeBindingSource::new(gpu.heap.clone());
    let c = BindPoint::Compute;
    source.set_program(c, Some(table_program(0xB1)));
    assert_eq!(source.set(Class::S, 5 << 2, Some(40)), 1);
    assert_eq!(source.set(Class::S, 6 << 2, Some(41)), 1);
    assert_eq!(source.set(Class::S, 6 << 2, Some(41)), 0, "an equal write marks nothing");
    let shared = SharedSource::new(source);
    let mut rec = Recorder::new(1, Some(Box::new(shared.clone())));

    // List 1: snapshot of slot 40 = A.
    let (out1, back1) = (gpu.buffer(256), gpu.readback(256));
    rec.begin(gpu.pool.checkout().unwrap());
    rec.set_descriptor_heaps(&gpu.heap.heaps());
    record_table_read(&mut rec, &pipe, &out1, &back1);
    let list1 = rec.close().unwrap();
    assert_eq!(list1.stats.materializations, 1);
    let v1 = gpu.submit(vec![list1], Some((&gate, 1)));
    drop(a);

    // The device method rewrites slot 40 while list 1 is still waiting.
    gpu.heap.write_slot(40, raw_view(&b, 256, 40), None).unwrap();
    gpu.heap.end_frame(v1);
    assert_eq!(gpu.heap.retire(gpu.completed()), 0, "list 1 has not run");
    assert!(weak_a.upgrade().is_some(), "A is alive while list 1 waits");

    // List 2 (next frame): the lane is materialized again and sees B.
    let (out2, back2) = (gpu.buffer(256), gpu.readback(256));
    rec.begin(gpu.pool.checkout().unwrap());
    rec.set_descriptor_heaps(&gpu.heap.heaps());
    record_table_read(&mut rec, &pipe, &out2, &back2);
    let list2 = rec.close().unwrap();
    assert_eq!(list2.stats.materializations, 1);
    let v2 = gpu.submit(vec![list2], None);
    // Two more frames end (no further submissions: their fence is still v2).
    gpu.heap.end_frame(v2);
    gpu.heap.end_frame(v2);

    // A parked write: slot 41's new backing still uploads (upload fence 7).
    let late = gpu.upload(&[0x7777]);
    assert_eq!(gpu.heap.write_slot(41, raw_view(&late, 256, 41), Some(7)), Ok(Published::Parked));
    assert_eq!(gpu.heap.uploads_completed(6), 0);
    assert_eq!(gpu.heap.backing(41).unwrap().id, other.id, "the old view stays until the upload is done");

    // SAFETY: a CPU signal of our gate fence.
    unsafe { gate.Signal(1).unwrap() };
    gpu.wait(v2);
    let (w1, w2) = (read_words(&back1, 8), read_words(&back2, 8));
    assert_eq!(&w1[..2], &[0xA0A0, 0x0E0E], "list 1: its table still holds A");
    assert_eq!(&w2[..2], &[0xB0B0, 0x0E0E], "list 2: the new table holds B");
    assert_eq!(w1[4..8], meta_a.words(), "list 1's table slot keeps A's meta record");
    assert_eq!(w2[4..8], meta_b.words(), "list 2's table slot has B's");
    assert_eq!(gpu.heap.side_meta(40), meta_b);
    let s = shared.lock().stats();
    assert_eq!((s.tables_made, s.cache_hits), (2, 0), "slot 40's new generation made a new table: {s:?}");
    // The lists retire (their snapshots let table 1 and its access to A go) and the source drops
    // table 1 from its cache (too old to be reused); the heap's retire list still holds A until
    // the heap sees the fence.
    gpu.retire_lists();
    assert_eq!(shared.lock().trim(), 2, "frame 3: tables of frames 0 and 1 are too old for reuse");
    assert!(weak_a.upgrade().is_some(), "A waits in the frame's retire list");
    assert!(gpu.heap.retire(gpu.completed()) >= 1);
    assert!(weak_a.upgrade().is_none(), "A released after its fence");

    // The upload finishes: the parked write lands; the replaced backing is retired.
    assert_eq!(gpu.heap.uploads_completed(7), 1);
    assert_eq!(gpu.heap.backing(41).unwrap().id, late.id);

    // Arena: drop the recorder and the source (bound and cached tables); after more frames
    // every chunk is free again.
    drop(rec);
    drop(shared);
    for _ in 0..4 {
        gpu.heap.end_frame(v2);
        gpu.heap.retire(gpu.completed());
    }
    let s = gpu.heap.stats();
    assert!(s.tables >= 2, "{s:?}");
    assert!(s.retired_chunks >= 1, "{s:?}");
    assert_eq!(s.free_chunks, s.chunks, "every chunk free again: {s:?}");
    assert_eq!((s.parked, s.published_parked), (1, 1));
    gpu.assert_clean();
}

/// A title raw view 4 bytes past a 16-byte boundary: meta record (bias 4, address, last byte,
/// stride | address high) in the side table and through `t248` on the GPU, the data at the bias,
/// zero past the logical end (the translator's bound), the logical size from `last + 1`.
const WINDOW_READ: &str = r#"
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=4, b0), SRV(t248, space=1), UAV(u0)"
cbuffer U : register(b0) { uint4 ud; };
ByteAddressBuffer meta : register(t248, space1);
RWByteAddressBuffer output : register(u0);
uint load(ByteAddressBuffer b, uint4 m, uint byte) { return byte > m.z ? 0 : b.Load(m.x + byte); }
[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {
    uint slot = ud.x;
    uint4 m = meta.Load4(slot * 16);
    ByteAddressBuffer b = ResourceDescriptorHeap[slot];
    output.Store(0, load(b, m, 0));
    output.Store(4, load(b, m, 36));
    output.Store(8, load(b, m, 40));
    output.Store(12, m.z + 1);
    output.Store4(16, m);
}
"#;

#[test]
fn warp_unaligned_buffer_view_meta_record() {
    const T: &str = "warp_unaligned_buffer_view_meta_record";
    if !in_child(T) {
        return;
    }
    let Some(mut gpu) = Gpu::new(T) else { return };
    let Some(pipe) = gpu.compute(T, WINDOW_READ, "main", 0xC1, table_params()) else { return };
    let words: Vec<u32> = (0..2048).collect();
    let data = gpu.upload(&words);
    let address = 0x23_4567_1004u64;
    let w = BufferWindow { offset: 0x1004, bytes: 40, backing_bytes: 8192, address, stride: 4, kind: BufferKind::Raw };
    let view = SlotView::buffer(&data, &w, false).unwrap();
    assert_eq!(view.meta.words(), [4, 0x4567_1004, 39, 4 | (0x23 << 16)]);
    gpu.heap.write_slot(77, view, None).unwrap();
    assert_eq!(gpu.heap.side_meta(77).words(), [4, 0x4567_1004, 39, 4 | (0x23 << 16)]);
    assert_eq!(gpu.heap.side_words(77), (4, address));
    let (out, back) = (gpu.buffer(256), gpu.readback(256));
    // The side table root (t248 at root 1) comes from the program's snapshot.
    let c = BindPoint::Compute;
    let mut source = RecipeBindingSource::new(gpu.heap.clone());
    let program = ProgramLayout { key: 0xC1, recipes: [None, None, None, None], lanes: [None; 4], side: vec![(1, SideTable::Meta)] };
    source.set_program(c, Some(Arc::new(program)));
    let mut rec = gpu.recorder(Some(Box::new(source)));
    assert!(gpu.heap.bind_identity(&mut rec));
    rec.set_pipeline(&pipe);
    rec.set_root_constants(c, 0, 0, &[77, 0, 0, 0]);
    rec.set_root_view(c, 2, RootParam::Uav, &out, 0, true);
    rec.dispatch(1, 1, 1);
    rec.copy_buffer(&back, 0, &out, 0, 32);
    let closed = rec.close().unwrap();
    let v = gpu.submit(vec![closed], None);
    gpu.wait(v);
    let got = read_words(&back, 8);
    // Title byte 0 is backing byte 0x1004 = dword 0x401; byte 36 = dword 0x40A; byte 40 is past
    // the logical end.
    assert_eq!(&got[..4], &[0x401, 0x40A, 0, 40]);
    assert_eq!(&got[4..8], &[4, 0x4567_1004, 39, 4 | (0x23 << 16)]);
    // A typed view inside an element cannot be expressed: refused, the slot is untouched.
    let typed = BufferKind::Typed { format: DXGI_FORMAT_R32G32B32A32_UINT, element: 16, integer: true, signed: false };
    assert_eq!(
        SlotView::buffer(&data, &BufferWindow { kind: typed, ..w }, false).err(),
        Some(WindowError::TypedUnaligned { offset: 0x1004, element: 16 })
    );
    gpu.assert_clean();
}

/// Graphics: a pixel shader reads lane 0's table through a descriptor table root (S, C and an
/// absent S member), and lane 1's through user data and `ResourceDescriptorHeap`. Four draws,
/// one pixel each: as bound; lane 0's cell changed (new table, lane 1 kept); changed back (cache
/// hit); lane 1's identity slot rewritten by the device method (new generation, new table).
/// The default-heap buffer behind slot 100 is filled by a copy in the same list, so the
/// snapshot's accesses must bring it to the shader-resource state in the flush that sets the
/// table: the table ranges have the default `DATA_STATIC_WHILE_SET_AT_EXECUTE`, which the debug
/// layer checks when the table is set, so R1 must record the barriers before the table. A fifth
/// draw after a second copy into that buffer (lanes unchanged) must see the new data: the table
/// is set again after the transitions (`RecStats::tables_reset`).
const DRAW: &str = r#"
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=4, b0), DescriptorTable(SRV(t0), CBV(b1), SRV(t2))"
cbuffer U : register(b0) { uint4 ud; };
ByteAddressBuffer t0 : register(t0);
cbuffer C1 : register(b1) { uint4 c1; };
ByteAddressBuffer t2 : register(t2);
[RootSignature(RS)]
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
[RootSignature(RS)]
uint4 ps() : SV_Target {
    ByteAddressBuffer lane1 = ResourceDescriptorHeap[(ud.x >> 5) + 1];
    return uint4(t0.Load(0), c1.x, t2.Load(0), lane1.Load(0));
}
"#;

#[test]
fn warp_recipe_snapshot_draws_through_the_recorder() {
    const T: &str = "warp_recipe_snapshot_draws_through_the_recorder";
    if !in_child(T) {
        return;
    }
    let Some(mut gpu) = Gpu::new(T) else { return };
    let Some(vs) = gpu.compile(T, DRAW, "vs", "vs_6_6") else { return };
    let Some(ps) = gpu.compile(T, DRAW, "ps", "ps_6_6") else { return };
    const FORMAT: DXGI_FORMAT = DXGI_FORMAT_R32G32B32A32_UINT;
    // SAFETY: the bytecode outlives each creation call.
    let pipe = unsafe {
        let root: ID3D12RootSignature = gpu.device.CreateRootSignature(0, &vs).unwrap();
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            VS: D3D12_SHADER_BYTECODE { pShaderBytecode: vs.as_ptr().cast(), BytecodeLength: vs.len() },
            PS: D3D12_SHADER_BYTECODE { pShaderBytecode: ps.as_ptr().cast(), BytecodeLength: ps.len() },
            SampleMask: u32::MAX,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.RTVFormats[0] = FORMAT;
        desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        desc.RasterizerState.DepthClipEnable = true.into();
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let pso: ID3D12PipelineState = gpu.device.CreateGraphicsPipelineState(&desc).unwrap();
        let layout = RootLayout::new(0xD0, root, vec![RootParam::Constants { words: 4 }, RootParam::Table]);
        Pipeline::new(0xD0, pso, layout, BindPoint::Graphics)
    };
    // Render target: 5 x 1 pixels.
    let target = {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: 5,
            Height: 1,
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
            gpu.device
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
    };
    // SAFETY: an RTV in our own heap.
    let (rtvs, rtv) = unsafe {
        let h: ID3D12DescriptorHeap = gpu
            .device
            .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
            .unwrap();
        let at = h.GetCPUDescriptorHandleForHeapStart();
        gpu.device.CreateRenderTargetView(&target.resource, None, at);
        (h, at)
    };
    let pixels = gpu.readback(256);

    // Identity slots: 100 a default buffer (filled by copy below), 101 a CBV, 102 a raw buffer
    // (lane 1), 103 another raw buffer.
    let filled = gpu.buffer(256);
    let fill = gpu.upload(&[0xA1]);
    let fill2 = gpu.upload(&[0xA2]);
    let cb = gpu.upload(&[0xC0FFEE, 0, 0, 0]);
    let (lane1, d, e) = (gpu.upload(&[0x5555]), gpu.upload(&[0xD]), gpu.upload(&[0xE]));
    gpu.heap.write_slot(100, raw_view(&filled, 256, 100), None).unwrap();
    let cbw = BufferWindow { offset: 0, bytes: 16, backing_bytes: 256, address: 0x2000, stride: 0, kind: BufferKind::Constant };
    gpu.heap.write_slot(101, SlotView::buffer(&cb, &cbw, false).unwrap(), None).unwrap();
    gpu.heap.write_slot(102, raw_view(&lane1, 256, 102), None).unwrap();
    gpu.heap.write_slot(103, raw_view(&d, 256, 103), None).unwrap();

    // Lane 0: S cell 7 -> entry 0, C cell 3 -> entry 1, S cell 8 -> entry 2 (absent member:
    // null template 4, bit 15). Lane 1: S cell 20 -> entry 1 (entry 0 a hole).
    let lane0 = Recipe::from_words(0x1A0, 3, &[0x0_0007, 0x2_8008], &[], &[0x1_0003]);
    let lane1_recipe = Recipe::from_words(0x1A1, 2, &[0x1_0014], &[], &[]);
    let program = Arc::new(ProgramLayout {
        key: 0xD0,
        recipes: [Some(lane0), Some(lane1_recipe), None, None],
        lanes: [Some(LaneRoot::Table { param: 1 }), Some(LaneRoot::UserData { param: 0, word: 0 }), None, None],
        side: vec![],
    });
    let g = BindPoint::Graphics;
    let mut source = RecipeBindingSource::new(gpu.heap.clone());
    assert_eq!(source.set_program(g, Some(program)), 0xF);
    assert_eq!(source.set(Class::S, 7 << 2, Some(100)), 1);
    assert_eq!(source.set(Class::C, 3 << 2, Some(101)), 1);
    assert_eq!(source.set(Class::S, (20 << 2) | 1, Some(102)), 2);
    // The setter hooks reach the source through the shared handle; the recorder owns a clone.
    let shared = SharedSource::new(source);
    let src = || shared.lock();
    let mut rec = gpu.recorder(Some(Box::new(shared.clone())));
    rec.copy_buffer(&filled, 0, &fill, 0, 256);
    rec.set_pipeline(&pipe);
    rec.set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    rec.set_render_targets(&[RenderTarget { rtv, resource: target.clone(), subs: Subs::All }], None);
    rec.set_scissors(&[RECT { left: 0, top: 0, right: 5, bottom: 1 }]);
    let viewport = |x: u32| D3D12_VIEWPORT { TopLeftX: x as f32, Width: 1.0, Height: 1.0, MaxDepth: 1.0, ..Default::default() };
    // Draw 0: as bound.
    rec.set_viewports(&[viewport(0)]);
    rec.draw(3, 1, 0, 0);
    let srv = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    assert_eq!(rec.state_of(&filled, 0), Some(srv), "the snapshot's access moved the copied buffer to SRV");
    // Draw 1: lane 0's cell 7 now names slot 103.
    let lanes = src().set(Class::S, 7 << 2, Some(103));
    assert_eq!(lanes, 1);
    rec.mark_lanes(g, lanes);
    rec.set_viewports(&[viewport(1)]);
    rec.draw(3, 1, 0, 0);
    // Draw 2: back to slot 100: the cached table of draw 0.
    rec.mark_lanes(g, src().set(Class::S, 7 << 2, Some(100)));
    rec.set_viewports(&[viewport(2)]);
    rec.draw(3, 1, 0, 0);
    // Draw 3: the device rewrites slot 102. Binding the same slot number
    // again still dirties lane 1 because its publication changed.
    gpu.heap.write_slot(102, raw_view(&e, 256, 102), None).unwrap();
    let lanes = src().set(Class::S, (20 << 2) | 1, Some(102));
    assert_eq!(lanes, 2);
    rec.mark_lanes(g, lanes);
    rec.set_viewports(&[viewport(3)]);
    rec.draw(3, 1, 0, 0);
    // Draw 4: slot 100's buffer is copied into again (SRV -> COPY_DEST, and back at the draw);
    // nothing marks a lane, so only the transition makes the table be set again.
    let resets = rec.stats().tables_reset;
    rec.copy_buffer(&filled, 0, &fill2, 0, 256);
    rec.set_viewports(&[viewport(4)]);
    rec.draw(3, 1, 0, 0);
    assert!(rec.stats().tables_reset > resets, "the table reaching the copied buffer is set again");
    let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
        Offset: 0,
        Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: FORMAT, Width: 5, Height: 1, Depth: 1, RowPitch: 256 },
    };
    rec.copy_texture(TextureCopy::Footprint(&pixels, footprint), [0; 3], TextureCopy::Subresource(&target, 0), None);
    let closed = rec.close().unwrap();
    let materializations = closed.stats.materializations;
    let stats = src().stats();
    let v = gpu.submit(vec![closed], None);
    gpu.wait(v);
    let px = read_words(&pixels, 20);
    assert_eq!(&px[0..4], &[0xA1, 0xC0FFEE, 0, 0x5555], "draw 0");
    assert_eq!(&px[4..8], &[0xD, 0xC0FFEE, 0, 0x5555], "draw 1: lane 0 changed");
    assert_eq!(&px[8..12], &[0xA1, 0xC0FFEE, 0, 0x5555], "draw 2: lane 0 back");
    assert_eq!(&px[12..16], &[0xA1, 0xC0FFEE, 0, 0xE], "draw 3: lane 1's slot rewritten");
    assert_eq!(&px[16..20], &[0xA2, 0xC0FFEE, 0, 0xE], "draw 4: the buffer copied into again");
    assert_eq!(materializations, 4);
    // Tables: lane 0 + lane 1 (draw 0), lane 0 (draw 1), lane 1 (draw 3); draw 2 from the cache;
    // clean lanes kept: lane 1 at draws 1 and 2, lane 0 at draw 3.
    assert_eq!((stats.tables_made, stats.cache_hits, stats.kept), (4, 1, 3), "{stats:?}");
    assert_eq!(gpu.heap.stats().table_slots, 3 + 2 + 3 + 2);
    drop(rec);
    drop(rtvs);
    gpu.retire_lists();
    gpu.assert_clean();
}
