//! Recorder logic against a logging sink: exact command list call sequences. Resources,
//! pipelines and signatures are real objects on the WARP device (nothing is executed here; see
//! `warp_tests.rs` for execution).

use super::*;
use std::collections::HashMap;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

pub(super) const GRAPHICS_HLSL: &str = r#"
#define RSG "RootConstants(num32BitConstants=4, b0), CBV(b1), DescriptorTable(SRV(t0))"
cbuffer C : register(b0) { float4 color; };
[RootSignature(RSG)]
float4 vs(uint id : SV_VertexID) : SV_Position {
    float2 uv = float2((id << 1) & 2, id & 2);
    return float4(uv * float2(2, -2) + float2(-1, 1), 0, 1);
}
[RootSignature(RSG)]
float4 ps() : SV_Target { return color; }
"#;

pub(super) const COMPUTE_HLSL: &str = r#"
#define RSC "RootConstants(num32BitConstants=1, b0), UAV(u0)"
cbuffer C : register(b0) { uint value; };
RWByteAddressBuffer target : register(u0);
[RootSignature(RSC)]
[numthreads(1, 1, 1)]
void store(uint3 g : SV_GroupID) { target.Store((value - 100) * 4 + g.x * 64, value * 2); }
[RootSignature(RSC)]
[numthreads(1, 1, 1)]
void args() {
    for (uint i = 0; i < 3; i++) {
        target.Store(i * 16, 100 + i);
        target.Store(i * 16 + 4, 1);
        target.Store(i * 16 + 8, 1);
        target.Store(i * 16 + 12, 1);
    }
}
"#;

pub(super) const RT_FORMAT: DXGI_FORMAT = DXGI_FORMAT_R8G8B8A8_UNORM;

/// Objects shared by the tests, on the software adapter (one test at a time uses it).
pub(super) struct Fx {
    pub device: ID3D12Device,
    pub g_layout: Arc<RootLayout>,
    pub c_layout: Arc<RootLayout>,
    /// Four graphics pipelines (same shaders, separate PSOs and keys).
    pub g: Vec<Arc<Pipeline>>,
    pub c_store: Arc<Pipeline>,
    pub c_args: Arc<Pipeline>,
    pub _turn: std::sync::MutexGuard<'static, ()>,
}

pub(super) fn warp_device() -> Option<ID3D12Device> {
    let adapter = crate::host::warp_adapter().ok()?;
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: plain device creation on the software adapter.
    unsafe { D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()? };
    device
}

pub(super) fn bytecode(code: &[u8]) -> D3D12_SHADER_BYTECODE {
    D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() }
}

/// The fixture on `device`, or `None` (with a SKIPPED line) without WARP.
pub(super) fn fixture_on(device: Option<ID3D12Device>) -> Option<Fx> {
    let turn = crate::indirect::tests::warp_turn();
    let Some(device) = device else {
        eprintln!("SKIPPED pandora_native_rec: no WARP adapter");
        return None;
    };
    let compile = |src: &str, entry: &str, target: &str| crate::hlsl::compile_for("pandora_native_rec test", src, entry, target).unwrap();
    let vs = compile(GRAPHICS_HLSL, "vs", "vs_5_1");
    let ps = compile(GRAPHICS_HLSL, "ps", "ps_5_1");
    let cs_store = compile(COMPUTE_HLSL, "store", "cs_5_1");
    let cs_args = compile(COMPUTE_HLSL, "args", "cs_5_1");
    // SAFETY: the bytecode outlives each creation call; root signatures come from the shaders.
    unsafe {
        let g_root: ID3D12RootSignature = device.CreateRootSignature(0, &vs).unwrap();
        let c_root: ID3D12RootSignature = device.CreateRootSignature(0, &cs_store).unwrap();
        let g_layout = RootLayout::new(
            0x6000,
            g_root.clone(),
            vec![RootParam::Constants { words: 4 }, RootParam::Cbv, RootParam::Table],
        );
        let c_layout = RootLayout::new(0xC000, c_root.clone(), vec![RootParam::Constants { words: 1 }, RootParam::Uav]);
        let mut desc = D3D12_GRAPHICS_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&g_root),
            VS: bytecode(&vs),
            PS: bytecode(&ps),
            SampleMask: u32::MAX,
            PrimitiveTopologyType: D3D12_PRIMITIVE_TOPOLOGY_TYPE_TRIANGLE,
            NumRenderTargets: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            ..Default::default()
        };
        desc.RTVFormats[0] = RT_FORMAT;
        desc.RasterizerState.FillMode = D3D12_FILL_MODE_SOLID;
        desc.RasterizerState.CullMode = D3D12_CULL_MODE_NONE;
        desc.RasterizerState.DepthClipEnable = true.into();
        desc.BlendState.RenderTarget[0].RenderTargetWriteMask = D3D12_COLOR_WRITE_ENABLE_ALL.0 as u8;
        let g = (0..4)
            .map(|i| {
                let pso: ID3D12PipelineState = device.CreateGraphicsPipelineState(&desc).unwrap();
                Pipeline::new(0x100 + i, pso, g_layout.clone(), BindPoint::Graphics)
            })
            .collect();
        let compute = |code: &[u8], key| {
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&c_root),
                    CS: bytecode(code),
                    ..Default::default()
                })
                .unwrap();
            Pipeline::new(key, pso, c_layout.clone(), BindPoint::Compute)
        };
        let c_store = compute(&cs_store, 0x200);
        let c_args = compute(&cs_args, 0x201);
        Some(Fx { device, g_layout, c_layout, g, c_store, c_args, _turn: turn })
    }
}

pub(super) fn fixture() -> Option<Fx> {
    fixture_on(warp_device())
}

pub(super) fn make_buffer(device: &ID3D12Device, size: u64, heap: D3D12_HEAP_TYPE, state: State) -> ID3D12Resource {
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
        device
            .CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() }, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out)
            .unwrap();
    }
    out.unwrap()
}

pub(super) fn make_texture(device: &ID3D12Device, size: u32, mips: u16, samples: u32) -> ID3D12Resource {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(size),
        Height: size,
        DepthOrArraySize: 1,
        MipLevels: mips,
        Format: RT_FORMAT,
        SampleDesc: DXGI_SAMPLE_DESC { Count: samples, Quality: 0 },
        Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain committed texture creation.
    unsafe {
        device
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
    out.unwrap()
}

/// A sink that writes each call as a short string; resources and PSOs print by name.
#[derive(Default)]
pub(super) struct Log {
    pub calls: Vec<String>,
    pub names: HashMap<usize, String>,
}

impl Log {
    pub fn with(names: &[(usize, &str)]) -> Self {
        Self { calls: Vec::new(), names: names.iter().map(|(k, v)| (*k, v.to_string())).collect() }
    }

    fn name(&self, raw: usize) -> String {
        self.names.get(&raw).cloned().unwrap_or_else(|| format!("{raw:#x}"))
    }

    pub fn describe(&self, b: &D3D12_RESOURCE_BARRIER) -> String {
        // SAFETY: the union member read matches `Type`.
        unsafe {
            match b.Type {
                D3D12_RESOURCE_BARRIER_TYPE_TRANSITION => {
                    let t = &b.Anonymous.Transition;
                    let name = self.name(t.pResource.as_ref().map_or(0, |r| r.as_raw() as usize));
                    let sub = if t.Subresource == ALL { "*".to_string() } else { t.Subresource.to_string() };
                    let flag = match b.Flags {
                        D3D12_RESOURCE_BARRIER_FLAG_BEGIN_ONLY => " begin",
                        D3D12_RESOURCE_BARRIER_FLAG_END_ONLY => " end",
                        _ => "",
                    };
                    format!("{name}:{sub}:{:x}>{:x}{flag}", t.StateBefore.0, t.StateAfter.0)
                }
                D3D12_RESOURCE_BARRIER_TYPE_UAV => {
                    let r = b.Anonymous.UAV.pResource.as_ref().map(|r| r.as_raw() as usize);
                    format!("uav:{}", r.map_or("*".to_string(), |r| self.name(r)))
                }
                _ => {
                    let a = &b.Anonymous.Aliasing;
                    let n = |r: &Option<ID3D12Resource>| r.as_ref().map_or("-".to_string(), |r| self.name(r.as_raw() as usize));
                    format!("alias:{}>{}", n(&a.pResourceBefore), n(&a.pResourceAfter))
                }
            }
        }
    }
}

fn pt(point: BindPoint) -> &'static str {
    match point {
        BindPoint::Graphics => "G",
        BindPoint::Compute => "C",
    }
}

impl Sink for Log {
    type Closed = Vec<String>;

    fn barriers(&mut self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        let parts: Vec<String> = barriers.iter().map(|b| self.describe(b)).collect();
        self.calls.push(format!("barrier[{}]", parts.join(", ")));
    }
    fn set_heaps(&mut self, heaps: &[Option<ID3D12DescriptorHeap>]) {
        self.calls.push(format!("heaps({})", heaps.len()));
    }
    fn set_pipeline(&mut self, pso: &ID3D12PipelineState) {
        let name = self.name(pso.as_raw() as usize);
        self.calls.push(format!("pso:{name}"));
    }
    fn set_root_signature(&mut self, point: BindPoint, _: &ID3D12RootSignature) {
        self.calls.push(format!("root({})", pt(point)));
    }
    fn set_root_table(&mut self, point: BindPoint, param: u32, handle: u64) {
        self.calls.push(format!("table({},{param},{handle:#x})", pt(point)));
    }
    fn set_root_view(&mut self, point: BindPoint, param: u32, kind: u8, _: u64) {
        self.calls.push(format!("view({},{param},{})", pt(point), ["cbv", "srv", "uav"][kind as usize]));
    }
    fn set_root_constants(&mut self, point: BindPoint, param: u32, offset: u32, words: &[u32]) {
        self.calls.push(format!("consts({},{param},{offset},{words:?})", pt(point)));
    }
    fn set_topology(&mut self, _: D3D_PRIMITIVE_TOPOLOGY) {
        self.calls.push("topology".into());
    }
    fn set_viewports(&mut self, v: &[D3D12_VIEWPORT]) {
        self.calls.push(format!("viewports({})", v.len()));
    }
    fn set_scissors(&mut self, r: &[RECT]) {
        self.calls.push(format!("scissors({})", r.len()));
    }
    fn set_blend_factor(&mut self, _: [f32; 4]) {
        self.calls.push("blend".into());
    }
    fn set_stencil_ref(&mut self, value: u32) {
        self.calls.push(format!("stencil({value})"));
    }
    fn set_depth_bounds(&mut self, _: f32, _: f32) {
        self.calls.push("bounds".into());
    }
    fn set_render_targets(&mut self, rtvs: &[D3D12_CPU_DESCRIPTOR_HANDLE], dsv: Option<D3D12_CPU_DESCRIPTOR_HANDLE>) {
        self.calls.push(format!("targets({},{})", rtvs.len(), if dsv.is_some() { "d" } else { "-" }));
    }
    fn set_vertex_buffers(&mut self, start: u32, views: &[D3D12_VERTEX_BUFFER_VIEW]) {
        self.calls.push(format!("vb({start},{})", views.len()));
    }
    fn set_index_buffer(&mut self, _: Option<&D3D12_INDEX_BUFFER_VIEW>) {
        self.calls.push("ib".into());
    }
    fn draw(&mut self, vertices: u32, _: u32, _: u32, _: u32) {
        self.calls.push(format!("draw({vertices})"));
    }
    fn draw_indexed(&mut self, indices: u32, _: u32, _: u32, _: i32, _: u32) {
        self.calls.push(format!("draw_indexed({indices})"));
    }
    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.calls.push(format!("dispatch({x},{y},{z})"));
    }
    fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        self.calls.push(format!("mesh({x},{y},{z})"));
    }
    fn execute_indirect(&mut self, _: &ID3D12CommandSignature, max_count: u32, _: &ID3D12Resource, _: u64, _: Option<(&ID3D12Resource, u64)>) {
        self.calls.push(format!("indirect({max_count})"));
    }
    fn copy_buffer(&mut self, dst: &ID3D12Resource, _: u64, src: &ID3D12Resource, _: u64, _: u64) {
        let (d, s) = (self.name(dst.as_raw() as usize), self.name(src.as_raw() as usize));
        self.calls.push(format!("copy_buffer({d}<{s})"));
    }
    fn copy_texture(&mut self, _: &D3D12_TEXTURE_COPY_LOCATION, _: [u32; 3], _: &D3D12_TEXTURE_COPY_LOCATION, _: Option<&D3D12_BOX>) {
        self.calls.push("copy_texture".into());
    }
    fn copy_resource(&mut self, _: &ID3D12Resource, _: &ID3D12Resource) {
        self.calls.push("copy_resource".into());
    }
    fn clear_rtv(&mut self, _: D3D12_CPU_DESCRIPTOR_HANDLE, _: [f32; 4], _: &[RECT]) {
        self.calls.push("clear_rtv".into());
    }
    fn clear_dsv(&mut self, _: D3D12_CPU_DESCRIPTOR_HANDLE, _: D3D12_CLEAR_FLAGS, _: f32, _: u8, _: &[RECT]) {
        self.calls.push("clear_dsv".into());
    }
    fn clear_uav(&mut self, _: D3D12_GPU_DESCRIPTOR_HANDLE, _: D3D12_CPU_DESCRIPTOR_HANDLE, _: &ID3D12Resource, _: [u32; 4], _: bool, _: &[RECT]) {
        self.calls.push("clear_uav".into());
    }
    fn resolve(&mut self, _: &ID3D12Resource, _: u32, _: &ID3D12Resource, _: u32, _: DXGI_FORMAT) {
        self.calls.push("resolve".into());
    }
    fn begin_query(&mut self, _: &ID3D12QueryHeap, _: D3D12_QUERY_TYPE, index: u32) {
        self.calls.push(format!("begin_query({index})"));
    }
    fn end_query(&mut self, _: &ID3D12QueryHeap, _: D3D12_QUERY_TYPE, index: u32) {
        self.calls.push(format!("end_query({index})"));
    }
    fn resolve_query(&mut self, _: &ID3D12QueryHeap, _: D3D12_QUERY_TYPE, start: u32, count: u32, _: &ID3D12Resource, _: u64) {
        self.calls.push(format!("resolve_query({start},{count})"));
    }
    fn finish(self) -> windows::core::Result<Vec<String>> {
        Ok(self.calls)
    }
}

/// Names for the log: PSOs `g0..g3`, `c_store`, `c_args`, plus the given resources.
fn names(fx: &Fx, resources: &[(&Arc<TrackedResource>, &str)]) -> Vec<(usize, String)> {
    let mut out: Vec<(usize, String)> = fx.g.iter().enumerate().map(|(i, p)| (p.pso.as_raw() as usize, format!("g{i}"))).collect();
    out.push((fx.c_store.pso.as_raw() as usize, "c_store".into()));
    out.push((fx.c_args.pso.as_raw() as usize, "c_args".into()));
    out.extend(resources.iter().map(|(r, n)| (r.resource.as_raw() as usize, n.to_string())));
    out
}

fn log(fx: &Fx, resources: &[(&Arc<TrackedResource>, &str)]) -> Log {
    let n = names(fx, resources);
    Log::with(&n.iter().map(|(k, v)| (*k, v.as_str())).collect::<Vec<_>>())
}

/// Calls recorded so far in the open list.
fn calls(rec: &Recorder<Log>) -> Vec<String> {
    rec.sink().unwrap().calls.clone()
}

fn tex(fx: &Fx, mips: u16) -> Arc<TrackedResource> {
    TrackedResource::texture(ResourceId::next(), 1, make_texture(&fx.device, 16, mips, 1), mips, 1, 1, false)
}

fn buf(fx: &Fx, size: u64) -> Arc<TrackedResource> {
    TrackedResource::buffer(ResourceId::next(), 1, make_buffer(&fx.device, size, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON))
}

fn rt(t: &Arc<TrackedResource>) -> RenderTarget {
    RenderTarget { rtv: D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x1000 + t.id.0 as usize }, resource: t.clone(), subs: Subs::All }
}

const VP: D3D12_VIEWPORT = D3D12_VIEWPORT { TopLeftX: 0.0, TopLeftY: 0.0, Width: 16.0, Height: 16.0, MinDepth: 0.0, MaxDepth: 1.0 };
const SC: RECT = RECT { left: 0, top: 0, right: 16, bottom: 16 };
const RTV: D3D12_CPU_DESCRIPTOR_HANDLE = D3D12_CPU_DESCRIPTOR_HANDLE { ptr: 0x5000 };

fn s(v: &[&str]) -> Vec<String> {
    v.iter().map(|s| s.to_string()).collect()
}

#[test]
fn redundant_state_is_elided_and_reapplied_once_per_list() {
    let Some(fx) = fixture() else { return };
    let target = tex(&fx, 1);
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(log(&fx, &[(&target, "rt")]));
    let setup = |rec: &mut Recorder<Log>, vp: D3D12_VIEWPORT| {
        rec.set_pipeline(&fx.g[0]);
        rec.set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
        rec.set_viewports(&[vp]);
        rec.set_scissors(&[SC]);
        rec.set_render_targets(&[rt(&target)], None);
        rec.set_root_constants(BindPoint::Graphics, 0, 0, &[1, 2, 3, 4]);
    };
    setup(&mut rec, VP);
    rec.draw(3, 1, 0, 0);
    setup(&mut rec, VP);
    rec.draw(3, 1, 0, 0);
    setup(&mut rec, VP);
    rec.draw(3, 1, 0, 0);
    // A->B->A between two draws: nothing reaches the list.
    rec.set_pipeline(&fx.g[1]);
    rec.set_pipeline(&fx.g[0]);
    rec.set_viewports(&[D3D12_VIEWPORT { Width: 8.0, ..VP }]);
    rec.set_viewports(&[VP]);
    rec.draw(3, 1, 0, 0);
    // Another PSO of the same root layout: only the PSO changes.
    rec.set_pipeline(&fx.g[1]);
    rec.draw(3, 1, 0, 0);
    // One root constant word changes: only that word is written.
    rec.set_root_constants(BindPoint::Graphics, 0, 0, &[1, 2, 9, 4]);
    rec.draw(3, 1, 0, 0);
    assert_eq!(
        calls(&rec),
        s(&[
            "pso:g0",
            "root(G)",
            "topology",
            "viewports(1)",
            "scissors(1)",
            "targets(1,-)",
            "consts(G,0,0,[1, 2, 3, 4])",
            "draw(3)",
            "draw(3)",
            "draw(3)",
            "draw(3)",
            "pso:g1",
            "draw(3)",
            "consts(G,0,2,[9])",
            "draw(3)",
        ])
    );
    let stats = rec.stats();
    assert_eq!(stats.setter_elided, 12, "two repeats of six setters");
    assert_eq!(stats.flush_elided, 1, "the viewport set back to what the list has");
    let closed = rec.close().unwrap();
    assert_eq!(closed.epoch, 1);
    assert!(closed.same_thread);
    assert_eq!(closed.retained.pipelines.len(), 2);

    // The next list re-applies the carried-over state once, at its first draw.
    rec.begin(log(&fx, &[(&target, "rt")]));
    rec.draw(3, 1, 0, 0);
    rec.draw(3, 1, 0, 0);
    assert_eq!(
        calls(&rec),
        s(&["pso:g1", "root(G)", "topology", "viewports(1)", "scissors(1)", "targets(1,-)", "consts(G,0,0,[1, 2, 9, 4])", "draw(3)", "draw(3)"])
    );
    assert_eq!(rec.close().unwrap().epoch, 2);
}

#[test]
fn barriers_fold_and_batch_into_one_call_per_flush_point() {
    let Some(fx) = fixture() else { return };
    let [a, b, c, d] = [0; 4].map(|_| tex(&fx, 1));
    let more: Vec<_> = (0..6).map(|_| tex(&fx, 1)).collect();
    let (e, f) = (buf(&fx, 256), buf(&fx, 256));
    let mut named = vec![(&a, "a"), (&b, "b"), (&c, "c"), (&d, "d"), (&e, "e"), (&f, "f")];
    let more_names: Vec<String> = (0..6).map(|i| format!("m{i}")).collect();
    named.extend(more.iter().zip(&more_names).map(|(r, n)| (r, n.as_str())));
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(log(&fx, &named));
    let psr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    for t in [&a, &b, &c, &d].into_iter().chain(&more) {
        rec.import(t, psr);
    }
    rec.transition(&a, Subs::All, D3D12_RESOURCE_STATE_RENDER_TARGET);
    rec.transition(&a, Subs::All, D3D12_RESOURCE_STATE_COPY_SOURCE); // folds: a 80>800
    rec.transition(&b, Subs::All, D3D12_RESOURCE_STATE_RENDER_TARGET);
    rec.transition(&b, Subs::All, psr); // cancels
    rec.transition(&c, Subs::All, D3D12_RESOURCE_STATE_COPY_SOURCE); // combines: 80>880
    rec.transition(&d, Subs::All, psr); // already there
    rec.copy_buffer(&e, 0, &f, 0, 256); // first uses: no barrier, they are exported
    rec.transition(&c, Subs::All, psr); // included in 880
    rec.transition(&a, Subs::All, D3D12_RESOURCE_STATE_RENDER_TARGET);
    for t in &more {
        rec.transition(t, Subs::All, D3D12_RESOURCE_STATE_RENDER_TARGET);
    }
    rec.clear_rtv(RTV, &a, Subs::All, [0.0; 4], &[]);
    assert_eq!(
        calls(&rec),
        s(&[
            "barrier[a:*:80>800, c:*:80>880]",
            "copy_buffer(e<f)",
            "barrier[a:*:800>4, m0:*:80>4, m1:*:80>4, m2:*:80>4, m3:*:80>4, m4:*:80>4, m5:*:80>4]",
            "clear_rtv",
        ])
    );
    let stats = rec.stats();
    assert_eq!((stats.barrier_calls, stats.barrier_elements), (2, 9));
    assert_eq!((stats.track.folded, stats.track.cancelled, stats.track.elided), (2, 1, 3));
    let closed = rec.close().unwrap();
    let e_state = closed.states.iter().find(|s| s.resource.id == e.id).unwrap();
    assert_eq!((e_state.first, e_state.last), (D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_DEST));
}

#[test]
fn partial_transitions_track_each_subresource() {
    let Some(fx) = fixture() else { return };
    let t = tex(&fx, 3);
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(log(&fx, &[(&t, "t")]));
    let psr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    rec.import(&t, psr);
    rec.transition(&t, Subs::Range { mip: 1, mips: 1, slice: 0, slices: 1, plane: 0, planes: 1 }, D3D12_RESOURCE_STATE_RENDER_TARGET);
    rec.clear_rtv(RTV, &t, Subs::One(1), [0.0; 4], &[]);
    rec.transition(&t, Subs::All, psr);
    assert_eq!(rec.state_of(&t, 1), Some(psr));
    let closed = rec.close().unwrap();
    assert_eq!(closed.list, s(&["barrier[t:1:80>4]", "clear_rtv", "barrier[t:1:4>80]"]));
    let mut subs: Vec<(u32, i32, i32)> = closed.states.iter().map(|s| (s.subresource, s.first.0, s.last.0)).collect();
    subs.sort();
    assert_eq!(subs, [(0, 0x80, 0x80), (1, 0x80, 0x80), (2, 0x80, 0x80)]);
}

#[test]
fn split_barriers_begin_early_and_end_at_the_next_use_or_close() {
    let Some(fx) = fixture() else { return };
    let [s1, u, v] = [0; 3].map(|_| tex(&fx, 1));
    let (e, f) = (buf(&fx, 64), buf(&fx, 64));
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(log(&fx, &[(&s1, "s"), (&u, "u"), (&v, "v"), (&e, "e"), (&f, "f")]));
    let rtv = D3D12_RESOURCE_STATE_RENDER_TARGET;
    let psr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    for t in [&s1, &u, &v] {
        rec.import(t, rtv);
    }
    rec.begin_transition(&s1, Subs::All, psr);
    rec.copy_buffer(&e, 0, &f, 0, 64); // unrelated work: the begin half goes out
    rec.transition(&s1, Subs::All, psr); // the use: the end half
    rec.copy_buffer(&e, 0, &f, 0, 64);
    rec.begin_transition(&u, Subs::All, psr);
    rec.transition(&u, Subs::All, psr); // used before any flush: one plain transition
    rec.begin_transition(&v, Subs::All, D3D12_RESOURCE_STATE_COPY_SOURCE);
    rec.copy_buffer(&e, 0, &f, 0, 64);
    let closed = rec.close().unwrap(); // ends v
    assert_eq!(
        closed.list,
        s(&[
            "barrier[s:*:4>80 begin]",
            "copy_buffer(e<f)",
            "barrier[s:*:4>80 end]",
            "copy_buffer(e<f)",
            "barrier[u:*:4>80, v:*:4>800 begin]",
            "copy_buffer(e<f)",
            "barrier[v:*:4>800 end]",
        ])
    );
}

#[test]
fn uav_barriers_are_dropped_when_nothing_wrote_since_the_last() {
    let Some(fx) = fixture() else { return };
    let w = buf(&fx, 256);
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(log(&fx, &[(&w, "w")]));
    rec.set_pipeline(&fx.c_store);
    rec.set_root_view(BindPoint::Compute, 1, RootParam::Uav, &w, 0, true);
    rec.dispatch(1, 1, 1);
    rec.uav_barrier(Some(&w)); // written: kept
    rec.dispatch(1, 1, 1);
    rec.uav_barrier(Some(&w));
    rec.uav_barrier(Some(&w)); // nothing since: dropped
    rec.dispatch(1, 1, 1);
    rec.uav_barrier(None); // global: kept
    rec.uav_barrier(Some(&w)); // synchronized by the global one: dropped
    rec.dispatch(1, 1, 1);
    let stats = rec.stats();
    let closed = rec.close().unwrap();
    assert_eq!(
        closed.list,
        s(&[
            "pso:c_store",
            "root(C)",
            "barrier[uav:w]",
            "consts(C,0,0,[0])",
            "view(C,1,uav)",
            "dispatch(1,1,1)",
            "barrier[uav:w]",
            "dispatch(1,1,1)",
            "barrier[uav:w]",
            "dispatch(1,1,1)",
            "barrier[uav:*]",
            "dispatch(1,1,1)",
        ])
    );
    assert_eq!(stats.track.uav_elided, 2);
    let st = closed.states.iter().find(|s| s.resource.id == w.id).unwrap();
    assert!(st.last_uav_write, "the last dispatch's write is exported for the next list");
}

struct Snap {
    key: u64,
    layout: u64,
    args: Vec<RootArg>,
    accesses: Vec<Access>,
}

impl BindingSnapshot for Snap {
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

struct Source {
    calls: Arc<std::sync::atomic::AtomicU32>,
    table: Arc<std::sync::atomic::AtomicU64>,
    texture: Arc<TrackedResource>,
    cb: Arc<TrackedResource>,
}

impl BindingSource for Source {
    fn materialize(&mut self, point: BindPoint, layout: &RootLayout, _lanes: u8) -> Option<Arc<dyn BindingSnapshot>> {
        assert_eq!(point, BindPoint::Graphics);
        self.calls.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let table = self.table.load(std::sync::atomic::Ordering::Relaxed);
        Some(Arc::new(Snap {
            key: table,
            layout: layout.key,
            args: vec![RootArg::Unbound, RootArg::Cbv(self.cb.gpu_va), RootArg::Table(table)],
            accesses: vec![
                Access {
                    resource: self.texture.clone(),
                    subs: Subs::All,
                    state: D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
                    write: false,
                },
                Access { resource: self.cb.clone(), subs: Subs::All, state: D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, write: false },
            ],
        }))
    }
}

#[test]
fn bindings_materialize_only_for_dirty_lanes_and_transition_their_accesses() {
    let Some(fx) = fixture() else { return };
    let (sampled, target, cb) = (tex(&fx, 1), tex(&fx, 1), buf(&fx, 256));
    let count = Arc::new(std::sync::atomic::AtomicU32::new(0));
    let table = Arc::new(std::sync::atomic::AtomicU64::new(0x1000));
    let source = Source { calls: count.clone(), table: table.clone(), texture: sampled.clone(), cb: cb.clone() };
    let mut rec: Recorder<Log> = Recorder::new(1, Some(Box::new(source)));
    rec.begin(log(&fx, &[(&sampled, "tex"), (&target, "rt"), (&cb, "cb")]));
    rec.clear_rtv(RTV, &sampled, Subs::All, [0.0; 4], &[]); // the texture was a target just before
    rec.set_pipeline(&fx.g[0]);
    rec.set_render_targets(&[rt(&target)], None);
    rec.draw(3, 1, 0, 0);
    rec.draw(3, 1, 0, 0);
    rec.mark_lanes(BindPoint::Graphics, 0b10); // same values: a snapshot with the same key
    rec.draw(3, 1, 0, 0);
    table.store(0x2000, std::sync::atomic::Ordering::Relaxed);
    rec.mark_lanes(BindPoint::Graphics, 0b01);
    rec.draw(3, 1, 0, 0);
    assert_eq!(count.load(std::sync::atomic::Ordering::Relaxed), 3);
    let closed = rec.close().unwrap();
    assert_eq!(
        closed.list,
        s(&[
            "clear_rtv",
            "pso:g0",
            "root(G)",
            "targets(1,-)",
            "barrier[tex:*:4>c0]",
            "consts(G,0,0,[0, 0, 0, 0])",
            "view(G,1,cbv)",
            "table(G,2,0x1000)",
            "draw(3)",
            "draw(3)",
            "draw(3)",
            "table(G,2,0x2000)",
            "draw(3)",
        ])
    );
    assert_eq!(closed.retained.snapshots.len(), 2);
}

#[test]
fn indirect_transitions_its_arguments_and_invalidates_what_it_writes() {
    let Some(fx) = fixture() else { return };
    let (args, out) = (buf(&fx, 256), buf(&fx, 256));
    let sig = CommandSignature::new(
        &fx.device,
        0x51,
        &[IndirectArg::Constant { param: 0, offset: 0, words: 1 }, IndirectArg::Dispatch],
        16,
        Some(&fx.c_layout),
    )
    .unwrap();
    assert_eq!((sig.point, sig.root_params), (BindPoint::Compute, 1));
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(log(&fx, &[(&args, "args"), (&out, "out")]));
    rec.set_pipeline(&fx.c_args);
    rec.set_root_view(BindPoint::Compute, 1, RootParam::Uav, &args, 0, true);
    rec.dispatch(1, 1, 1);
    rec.set_pipeline(&fx.c_store);
    rec.set_root_view(BindPoint::Compute, 1, RootParam::Uav, &out, 0, true);
    rec.set_root_constants(BindPoint::Compute, 0, 0, &[5]);
    rec.execute_indirect(&sig, 3, &args, 0, None);
    rec.dispatch(1, 1, 1);
    let closed = rec.close().unwrap();
    assert_eq!(
        closed.list,
        s(&[
            "pso:c_args",
            "root(C)",
            "barrier[uav:args]",
            "consts(C,0,0,[0])",
            "view(C,1,uav)",
            "dispatch(1,1,1)",
            "pso:c_store",
            "barrier[args:*:8>200, uav:out]",
            "consts(C,0,0,[5])",
            "view(C,1,uav)",
            "indirect(3)",
            "consts(C,0,0,[5])",
            "dispatch(1,1,1)",
        ])
    );
    assert_eq!(closed.retained.signatures.len(), 1);
}

#[test]
fn mesh_dispatch_skips_the_input_assembler_and_vertex_buffers_go_in_runs() {
    let Some(fx) = fixture() else { return };
    let (target, vb) = (tex(&fx, 1), buf(&fx, 1024));
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(log(&fx, &[(&target, "rt"), (&vb, "vb")]));
    rec.set_pipeline(&fx.g[0]);
    rec.set_render_targets(&[rt(&target)], None);
    rec.set_topology(D3D_PRIMITIVE_TOPOLOGY_TRIANGLELIST);
    let v = |offset| Some(VertexBuffer { resource: vb.clone(), offset, size: 64, stride: 16 });
    rec.set_vertex_buffers(0, &[v(0), v(64), None, v(128)]);
    rec.dispatch_mesh(2, 1, 1);
    rec.draw(3, 1, 0, 0);
    rec.set_vertex_buffers(1, &[v(256)]);
    rec.draw(3, 1, 0, 0);
    let closed = rec.close().unwrap();
    assert_eq!(
        closed.list,
        s(&[
            "pso:g0",
            "root(G)",
            "targets(1,-)",
            "consts(G,0,0,[0, 0, 0, 0])",
            "mesh(2,1,1)",
            "topology",
            "vb(0,2)",
            "vb(3,1)",
            "draw(3)",
            "vb(1,1)",
            "draw(3)",
        ])
    );
}

#[test]
fn committed_states_fix_up_each_list_against_its_predecessors() {
    let Some(fx) = fixture() else { return };
    let (t, bu, w, src) = (tex(&fx, 1), buf(&fx, 256), buf(&fx, 256), buf(&fx, 256));
    let names = [(&t, "t"), (&bu, "bu"), (&w, "w"), (&src, "src")];
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    let psr = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    // List 1: t as a target then sampled, bu written by a copy, w written by a dispatch.
    rec.begin(log(&fx, &names));
    rec.clear_rtv(RTV, &t, Subs::All, [0.0; 4], &[]);
    rec.transition(&t, Subs::All, psr);
    rec.copy_buffer(&bu, 0, &src, 0, 256);
    rec.set_pipeline(&fx.c_store);
    rec.set_root_view(BindPoint::Compute, 1, RootParam::Uav, &w, 0, true);
    rec.dispatch(1, 1, 1);
    let one = rec.close().unwrap();
    // List 2: t a target again, w written again, bu read.
    rec.begin(log(&fx, &names));
    rec.clear_rtv(RTV, &t, Subs::All, [0.0; 4], &[]);
    rec.dispatch(1, 1, 1);
    rec.copy_buffer(&src, 0, &bu, 0, 256);
    let two = rec.close().unwrap();

    let describe = |b: &[D3D12_RESOURCE_BARRIER]| -> Vec<String> {
        let l = log(&fx, &names);
        b.iter().map(|b| l.describe(b)).collect()
    };
    let mut committed = CommittedStates::default();
    committed.declare(&t, D3D12_RESOURCE_STATE_COMMON);
    let mut fix = Vec::new();
    committed.fixups(&one.states, &mut fix);
    // Buffers promote from COMMON by themselves; the texture needs its transition.
    assert_eq!(describe(&fix), s(&["t:*:0>4"]));
    fix.clear();
    // Same ExecuteCommandLists: the predecessor's final states hold.
    committed.fixups(&two.states, &mut fix);
    let mut got = describe(&fix);
    got.sort();
    // w: list 2 synchronizes its first UAV use itself (no handoff barrier in front of it).
    assert_eq!(got, s(&["bu:*:400>800", "src:*:800>400", "t:*:80>4"]));
    assert!(two.states.iter().any(|st| st.resource.id == w.id && st.first_synced));
    fix.clear();
    // After execution the buffers are back in COMMON.
    committed.executed();
    committed.fixups(&two.states, &mut fix);
    assert!(fix.is_empty(), "{:?}", describe(&fix));
    assert_eq!(committed.state(&t, ALL), Some(D3D12_RESOURCE_STATE_RENDER_TARGET));
}

#[test]
fn retire_queue_releases_in_fence_order() {
    let mut q = RetireQueue::default();
    let item = Arc::new(());
    q.push(1, item.clone());
    q.push(2, item.clone());
    q.push(2, item.clone());
    q.push(5, item.clone());
    assert_eq!(Arc::strong_count(&item), 5);
    assert_eq!(q.retire(0), 0);
    assert_eq!(q.retire(2), 3);
    assert_eq!(Arc::strong_count(&item), 2);
    assert_eq!(q.retire(4), 0);
    assert_eq!(q.retire(5), 1);
    assert!(q.is_empty());
}

#[test]
fn a_heap_change_sets_the_tables_again() {
    let Some(fx) = fixture() else { return };
    let target = tex(&fx, 1);
    let heap = |n| -> ID3D12DescriptorHeap {
        // SAFETY: plain heap creation.
        unsafe {
            fx.device
                .CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
                    Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
                    NumDescriptors: n,
                    Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
                    NodeMask: 0,
                })
                .unwrap()
        }
    };
    let (h1, h2) = (heap(1), heap(2));
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(log(&fx, &[(&target, "rt")]));
    rec.set_descriptor_heaps(std::slice::from_ref(&h1));
    rec.set_pipeline(&fx.g[0]);
    rec.set_render_targets(&[rt(&target)], None);
    rec.set_root_table(BindPoint::Graphics, 2, 0x40);
    rec.draw(3, 1, 0, 0);
    rec.set_descriptor_heaps(std::slice::from_ref(&h1));
    rec.draw(3, 1, 0, 0);
    rec.set_descriptor_heaps(std::slice::from_ref(&h2));
    rec.draw(3, 1, 0, 0);
    let closed = rec.close().unwrap();
    assert_eq!(
        closed.list,
        s(&[
            "heaps(1)",
            "pso:g0",
            "root(G)",
            "targets(1,-)",
            "consts(G,0,0,[0, 0, 0, 0])",
            "table(G,2,0x40)",
            "draw(3)",
            "draw(3)",
            "heaps(1)",
            "table(G,2,0x40)",
            "draw(3)",
        ])
    );
    assert_eq!(closed.retained.heaps.len(), 2);
}

#[test]
fn barrier_batches_flush_when_128_entries_accumulate() {
    let Some(fx) = fixture() else { return };
    let textures: Vec<_> = (0..130).map(|_| tex(&fx, 1)).collect();
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(Log::default());
    for t in &textures {
        rec.import(t, ResState::ShaderReadPixel);
    }
    for t in &textures {
        rec.transition(t, Subs::All, ResState::RenderTarget);
    }
    assert_eq!(calls(&rec).len(), 1, "the 128th entry flushed the batch before any work");
    rec.clear_rtv(RTV, &textures[0], Subs::All, [0.0; 4], &[]);
    let stats = rec.stats();
    let closed = rec.close().unwrap();
    let elements: Vec<usize> = closed.list.iter().filter(|c| c.starts_with("barrier[")).map(|c| c.matches(">4").count()).collect();
    assert_eq!(elements, [128, 2]);
    assert_eq!(closed.list.last().map(String::as_str), Some("clear_rtv"));
    assert_eq!((stats.threshold_flushes, stats.barrier_calls, stats.barrier_elements), (1, 2, 130));
}

#[test]
fn per_draw_data_ranges_rebind_only_the_root_view() {
    let Some(fx) = fixture() else { return };
    let target = tex(&fx, 1);
    let ring = TrackedResource::fixed_buffer(
        ResourceId::next(),
        1,
        make_buffer(&fx.device, 4096, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ),
        ResState::GenericRead.legacy(),
    );
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(log(&fx, &[(&target, "rt")]));
    rec.set_pipeline(&fx.g[0]);
    rec.set_render_targets(&[rt(&target)], None);
    for d in 0..3u64 {
        rec.set_root_view(BindPoint::Graphics, 1, RootParam::Cbv, &ring, d * 256, false);
        rec.draw(3, 1, 0, 0);
    }
    let closed = rec.close().unwrap();
    assert_eq!(
        closed.list,
        s(&[
            "pso:g0",
            "root(G)",
            "targets(1,-)",
            "consts(G,0,0,[0, 0, 0, 0])",
            "view(G,1,cbv)",
            "draw(3)",
            "view(G,1,cbv)",
            "draw(3)",
            "view(G,1,cbv)",
            "draw(3)",
        ])
    );
    assert!(closed.states.iter().any(|s| s.resource.id == ring.id && !s.tracked()), "kept alive, never transitioned");
}

#[test]
fn query_pool_ranges_wait_for_the_cpu_to_read_them() {
    let Some(fx) = fixture() else { return };
    let mut pool = QueryPool::new(&fx.device, D3D12_QUERY_TYPE_OCCLUSION, 4).unwrap();
    assert_eq!(pool.allocate(2), Some(0));
    assert_eq!(pool.allocate(2), Some(2));
    assert_eq!(pool.allocate(1), None, "full of unread ranges: skip, do not stall");
    let mut rec: Recorder<Log> = Recorder::new(1, None);
    rec.begin(Log::default());
    let first = pool.resolve(&mut rec, 0, 2);
    let closed = rec.close().unwrap();
    assert_eq!(closed.list, s(&["resolve_query(0,2)"]));
    assert_eq!(closed.readbacks.len(), 1);
    assert!(first.read_u64(u64::MAX).is_none(), "not submitted: not ready");
    closed.published(7);
    assert!(first.read_u64(6).is_none());
    assert_eq!(first.read_u64(7).map(|w| w.len()), Some(2));
    assert_eq!(pool.allocate(1), Some(0), "the read range is free again");
    assert_eq!(pool.allocate(2), None, "1..3 overlaps the unread 2..4");
}
