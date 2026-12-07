//! The recorder: one per engine recording context. See the module documentation in `mod.rs`.

use super::binding::{Access, BindingSource, RootArg};
use super::state::{Applied, Fixed, MAX_TARGETS, MAX_VERTEX_BUFFERS, MAX_VIEWPORTS, RootState, bits};
use super::track::{TrackStats, Tracker};
use super::{
    BindPoint, ClosedList, CommandSignature, EngineListEpoch, Pipeline, Readback, Retained, RootParam, Sink, State, Subs,
    TrackedResource,
};
use std::collections::HashSet;
use std::sync::Arc;
use windows::Win32::Foundation::{E_FAIL, RECT};
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// A render target binding: its view and the subresources it writes.
#[derive(Clone)]
pub struct RenderTarget {
    pub rtv: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub resource: Arc<TrackedResource>,
    pub subs: Subs,
}

/// A depth-stencil binding.
#[derive(Clone)]
pub struct DepthTarget {
    pub dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
    pub resource: Arc<TrackedResource>,
    pub subs: Subs,
    /// Bound read-only (DEPTH_READ) rather than for writing.
    pub read_only: bool,
}

#[derive(Clone)]
pub struct VertexBuffer {
    pub resource: Arc<TrackedResource>,
    pub offset: u64,
    pub size: u32,
    pub stride: u32,
}

#[derive(Clone)]
pub struct IndexBuffer {
    pub resource: Arc<TrackedResource>,
    pub offset: u64,
    pub size: u32,
    pub format: DXGI_FORMAT,
}

/// One side of a texture copy: a subresource of a texture, or a placed footprint in a buffer.
pub enum TextureCopy<'a> {
    Subresource(&'a Arc<TrackedResource>, u32),
    Footprint(&'a Arc<TrackedResource>, D3D12_PLACED_SUBRESOURCE_FOOTPRINT),
}

impl TextureCopy<'_> {
    fn resource(&self) -> &Arc<TrackedResource> {
        match self {
            TextureCopy::Subresource(r, _) | TextureCopy::Footprint(r, _) => r,
        }
    }

    fn subs(&self) -> Subs {
        match self {
            TextureCopy::Subresource(_, s) => Subs::One(*s),
            TextureCopy::Footprint(..) => Subs::All,
        }
    }

    fn location(&self) -> D3D12_TEXTURE_COPY_LOCATION {
        match self {
            TextureCopy::Subresource(r, s) => D3D12_TEXTURE_COPY_LOCATION {
                pResource: super::borrowed(Some(&r.resource)),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: *s },
            },
            TextureCopy::Footprint(r, f) => D3D12_TEXTURE_COPY_LOCATION {
                pResource: super::borrowed(Some(&r.resource)),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *f },
            },
        }
    }
}

/// Counters of one list.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct RecStats {
    pub draws: u32,
    pub dispatches: u32,
    pub indirect: u32,
    pub copies: u32,
    pub clears: u32,
    pub resolves: u32,
    pub queries: u32,
    /// Binding snapshots asked of the binding source.
    pub materializations: u32,
    /// `ResourceBarrier` calls and their elements.
    pub barrier_calls: u32,
    pub barrier_elements: u32,
    /// Batches flushed early because they reached `BATCH_LIMIT` entries.
    pub threshold_flushes: u32,
    /// Setter calls that changed nothing (no pending bit).
    pub setter_elided: u32,
    /// Pending groups found equal to the list at a flush (A->B->A between two draws).
    pub flush_elided: u32,
    /// Times a point's applied descriptor tables were dropped because a barrier changed a
    /// resource its snapshot reaches (set again before the next work).
    pub tables_reset: u32,
    pub track: TrackStats,
}

/// A resolved access of the bound state: tracker item, subresources, state, UAV write.
#[derive(Clone, Copy)]
struct Bound {
    item: u32,
    subs: Subs,
    state: State,
    write: bool,
}

/// Bound accesses of one binding point and whether they need rebuilding or revalidating.
#[derive(Default)]
struct BoundSet {
    list: Vec<Bound>,
    stale: bool,
    /// `Tracker::changes` when the list was last made to hold (u64::MAX: never).
    validated: u64,
}

/// A native per-thread recording context (see the module documentation).
pub struct Recorder<S: Sink> {
    context: u32,
    sink: Option<S>,
    epoch: u64,
    engine_epoch: Option<EngineListEpoch>,
    engine_prepared: bool,
    shared_engine: bool,
    thread: u32,
    same_thread: bool,
    pending: u32,
    /// Pending bits the context ever set: re-applied at the start of each list.
    touched: u32,
    pipelines: [Option<Arc<Pipeline>>; 2],
    roots: [RootState; 2],
    desired: Fixed,
    applied: Applied,
    targets: Vec<RenderTarget>,
    depth: Option<DepthTarget>,
    vertex: Vec<Option<VertexBuffer>>,
    index: Option<IndexBuffer>,
    heaps: Vec<ID3D12DescriptorHeap>,
    bound: [BoundSet; 2],
    track: Tracker,
    bindings: Option<Box<dyn BindingSource>>,
    retained: Retained,
    retained_keys: HashSet<(u8, u64)>,
    readbacks: Vec<Arc<Readback>>,
    stats: RecStats,
}

fn current_thread() -> u32 {
    // SAFETY: no preconditions.
    unsafe { windows::Win32::System::Threading::GetCurrentThreadId() }
}

impl<S: Sink> Recorder<S> {
    /// A recorder for engine context `context`, taking bindings from `bindings` (phase 2).
    pub fn new(context: u32, bindings: Option<Box<dyn BindingSource>>) -> Self {
        Self {
            context,
            sink: None,
            epoch: 0,
            engine_epoch: None,
            engine_prepared: false,
            shared_engine: false,
            thread: 0,
            same_thread: true,
            pending: 0,
            touched: 0,
            pipelines: [None, None],
            roots: [RootState::default(), RootState::default()],
            desired: Fixed::default(),
            applied: Applied::default(),
            targets: Vec::new(),
            depth: None,
            vertex: vec![None; MAX_VERTEX_BUFFERS],
            index: None,
            heaps: Vec::new(),
            bound: [BoundSet::default(), BoundSet::default()],
            track: Tracker::default(),
            bindings,
            retained: Retained::default(),
            retained_keys: HashSet::new(),
            readbacks: Vec::new(),
            stats: RecStats::default(),
        }
    }

    pub fn context(&self) -> u32 {
        self.context
    }

    /// The epoch of the list being recorded (or last closed).
    pub fn epoch(&self) -> u64 {
        self.epoch
    }

    pub fn is_recording(&self) -> bool {
        self.sink.is_some()
    }

    /// Statistics of the list being recorded.
    pub fn stats(&self) -> RecStats {
        RecStats { track: self.track.stats, ..self.stats }
    }

    /// The sink being recorded into.
    pub fn sink(&self) -> Option<&S> {
        self.sink.as_ref()
    }

    /// Records commands whose bindings and dependencies the engine has already supplied.
    /// Use one recording model for the entire list so that close and submit have no tracked
    /// state to reconcile. Keep referenced generations with `retain` before recording.
    pub fn engine_commands(&mut self) -> windows::core::Result<&mut S> {
        if !self.engine_prepared {
            return Err(windows::core::Error::new(E_FAIL, "engine command outside a checkout epoch"));
        }
        let sink = self.sink.as_mut().ok_or_else(|| {
            windows::core::Error::new(E_FAIL, "engine command outside an open recording")
        })?;
        #[cfg(any(test, feature = "diagnostics"))]
        { self.same_thread &= current_thread() == self.thread; }
        #[cfg(not(any(test, feature = "diagnostics")))]
        if !self.shared_engine {
            self.same_thread &= current_thread() == self.thread;
        }
        Ok(sink)
    }

    /// State of `sub` of `res` in the list being recorded (diagnostics, tests).
    pub fn state_of(&self, res: &TrackedResource, sub: u32) -> Option<State> {
        self.track.state_of(res, sub)
    }

    /// Starts list epoch `epoch + 1` on `sink`. The desired state carries over from the previous
    /// list (the engine context is continuous); everything is re-applied lazily.
    pub fn begin(&mut self, sink: S) {
        assert!(self.sink.is_none(), "native recorder: begin while a list is open");
        self.sink = Some(sink);
        self.epoch += 1;
        self.thread = current_thread();
        self.same_thread = true;
        self.shared_engine = false;
        self.track.reset();
        self.applied = Applied::default();
        for root in &mut self.roots {
            root.invalidate_applied();
            root.snapshot = None;
        }
        self.pending = self.touched | bits::ARGS_G | bits::ARGS_C | bits::LANES_G | bits::LANES_C;
        for b in &mut self.bound {
            b.stale = true;
            b.validated = u64::MAX;
        }
        self.retained = Retained::default();
        self.retained_keys.clear();
        self.readbacks.clear();
        self.stats = RecStats::default();
    }

    /// Begin on the engine's ResetX checkout. Bindings and explicit barriers
    /// record into this sink until Close transfers the same checkout identity.
    pub fn begin_engine(&mut self, epoch: EngineListEpoch, sink: S) -> windows::core::Result<()> {
        if self.is_recording() {
            return Err(windows::core::Error::new(E_FAIL, "engine list is already open"));
        }
        self.begin(sink);
        self.engine_epoch = Some(epoch);
        self.engine_prepared = true;
        Ok(())
    }

    /// The host flight owns a shared title list. The console front end may cut
    /// that recording at a wait, so each open physical part has its own sink.
    pub(crate) fn begin_shared_engine(&mut self, sink: S) {
        self.begin(sink);
        self.engine_prepared = true;
        self.shared_engine = true;
    }

    /// Attach the engine's identity when its first checked hand-off names
    /// this physical part. Earlier commands may already occupy the list.
    pub(crate) fn identify_engine(&mut self, epoch: EngineListEpoch) -> windows::core::Result<()> {
        self.engine_commands()?;
        if self.engine_epoch.is_some_and(|existing| existing != epoch) {
            return Err(windows::core::Error::new(E_FAIL, "different engine checkout on one physical list"));
        }
        self.engine_epoch = Some(epoch);
        Ok(())
    }

    /// Ends open split barriers, flushes the batch, closes the list and hands it over with its
    /// state exports and references.
    pub fn close(&mut self) -> windows::core::Result<ClosedList<S::Closed>> {
        self.same_thread &= current_thread() == self.thread;
        self.track.end_splits();
        self.flush_barriers();
        let sink = self.sink.take().ok_or_else(|| windows::core::Error::new(E_FAIL, "no open recording to close"))?;
        let engine_epoch = self.engine_epoch.take();
        self.engine_prepared = false;
        let list = sink.finish()?;
        let states = self.track.export();
        let stats = self.stats();
        self.track.reset();
        Ok(ClosedList {
            context: self.context,
            thread: self.thread,
            same_thread: self.same_thread,
            epoch: self.epoch,
            engine_epoch,
            list,
            states,
            retained: std::mem::take(&mut self.retained),
            readbacks: std::mem::take(&mut self.readbacks),
            stats,
        })
    }

    fn mark(&mut self, bit: u32) {
        self.pending |= bit;
        self.touched |= bit & !(bits::LANES_G | bits::LANES_C | bits::ARGS_G | bits::ARGS_C);
    }

    // ---- desired state setters (no command list calls) ----

    /// Selects the pipeline of its binding point.
    pub fn set_pipeline(&mut self, pipeline: &Arc<Pipeline>) {
        let p = pipeline.point as usize;
        if self.pipelines[p].as_ref().is_some_and(|q| q.key == pipeline.key) {
            self.stats.setter_elided += 1;
            return;
        }
        if self.roots[p].set_layout(&pipeline.layout) {
            self.pending |= lanes_bits(pipeline.point, 0xF) | args_bit(pipeline.point);
            self.bound[p].stale = true;
        }
        self.pipelines[p] = Some(pipeline.clone());
    }

    /// The shader-visible heaps (CBV/SRV/UAV and sampler) later tables point into.
    pub fn set_descriptor_heaps(&mut self, heaps: &[ID3D12DescriptorHeap]) {
        if self.heaps.len() == heaps.len() && self.heaps.iter().zip(heaps).all(|(a, b)| a.as_raw() == b.as_raw()) {
            self.stats.setter_elided += 1;
            return;
        }
        self.heaps = heaps.to_vec();
        self.mark(bits::HEAPS);
    }

    pub fn set_topology(&mut self, topology: D3D_PRIMITIVE_TOPOLOGY) {
        if self.desired.topology == topology && self.touched & bits::TOPOLOGY != 0 {
            self.stats.setter_elided += 1;
            return;
        }
        self.desired.topology = topology;
        self.mark(bits::TOPOLOGY);
    }

    pub fn set_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
        let viewports = &viewports[..viewports.len().min(MAX_VIEWPORTS)];
        if self.desired.viewports == viewports {
            self.stats.setter_elided += 1;
            return;
        }
        self.desired.viewports = viewports.to_vec();
        self.mark(bits::VIEWPORTS);
    }

    pub fn set_scissors(&mut self, rects: &[RECT]) {
        let rects = &rects[..rects.len().min(MAX_VIEWPORTS)];
        if self.desired.scissors == rects {
            self.stats.setter_elided += 1;
            return;
        }
        self.desired.scissors = rects.to_vec();
        self.mark(bits::SCISSORS);
    }

    pub fn set_blend_factor(&mut self, factor: [f32; 4]) {
        if self.desired.blend == factor && self.touched & bits::BLEND != 0 {
            self.stats.setter_elided += 1;
            return;
        }
        self.desired.blend = factor;
        self.mark(bits::BLEND);
    }

    pub fn set_stencil_ref(&mut self, value: u32) {
        if self.desired.stencil == value && self.touched & bits::STENCIL != 0 {
            self.stats.setter_elided += 1;
            return;
        }
        self.desired.stencil = value;
        self.mark(bits::STENCIL);
    }

    pub fn set_depth_bounds(&mut self, min: f32, max: f32) {
        if self.desired.depth_bounds == (min, max) && self.touched & bits::DEPTH_BOUNDS != 0 {
            self.stats.setter_elided += 1;
            return;
        }
        self.desired.depth_bounds = (min, max);
        self.mark(bits::DEPTH_BOUNDS);
    }

    /// Render targets and depth (states follow at the next draw: RENDER_TARGET, DEPTH_WRITE or
    /// DEPTH_READ).
    pub fn set_render_targets(&mut self, targets: &[RenderTarget], depth: Option<DepthTarget>) {
        let targets = &targets[..targets.len().min(MAX_TARGETS)];
        let same = self.targets.len() == targets.len()
            && self.targets.iter().zip(targets).all(|(a, b)| a.rtv == b.rtv && a.resource.id == b.resource.id && a.subs == b.subs)
            && match (&self.depth, &depth) {
                (None, None) => true,
                (Some(a), Some(b)) => a.dsv == b.dsv && a.resource.id == b.resource.id && a.subs == b.subs && a.read_only == b.read_only,
                _ => false,
            };
        if same {
            self.stats.setter_elided += 1;
            return;
        }
        self.desired.rtvs = targets.iter().map(|t| t.rtv).collect();
        self.desired.dsv = depth.as_ref().map(|d| d.dsv);
        self.targets = targets.to_vec();
        self.depth = depth;
        self.bound[BindPoint::Graphics as usize].stale = true;
        self.mark(bits::TARGETS);
    }

    /// Vertex buffers from slot `start` (`None` unbinds a slot).
    pub fn set_vertex_buffers(&mut self, start: u32, buffers: &[Option<VertexBuffer>]) {
        let mut changed = false;
        for (i, vb) in buffers.iter().enumerate() {
            let slot = start as usize + i;
            if slot >= MAX_VERTEX_BUFFERS {
                break;
            }
            let view = vb.as_ref().map_or(D3D12_VERTEX_BUFFER_VIEW::default(), |v| D3D12_VERTEX_BUFFER_VIEW {
                BufferLocation: v.resource.gpu_va + v.offset,
                SizeInBytes: v.size,
                StrideInBytes: v.stride,
            });
            if self.desired.vbs[slot] != view || self.vertex[slot].as_ref().map(|v| v.resource.id) != vb.as_ref().map(|v| v.resource.id) {
                self.desired.vbs[slot] = view;
                self.vertex[slot] = vb.clone();
                changed = true;
            }
        }
        if changed {
            self.bound[BindPoint::Graphics as usize].stale = true;
            self.mark(bits::VERTEX);
        } else {
            self.stats.setter_elided += 1;
        }
    }

    pub fn set_index_buffer(&mut self, buffer: Option<IndexBuffer>) {
        let view = buffer.as_ref().map(|b| D3D12_INDEX_BUFFER_VIEW {
            BufferLocation: b.resource.gpu_va + b.offset,
            SizeInBytes: b.size,
            Format: b.format,
        });
        if self.desired.ib == view && self.touched & bits::INDEX != 0 {
            self.stats.setter_elided += 1;
            return;
        }
        self.desired.ib = view;
        self.index = buffer;
        self.bound[BindPoint::Graphics as usize].stale = true;
        self.mark(bits::INDEX);
    }

    /// Root constants of parameter `param` from word `offset` (the engine's constant setters).
    pub fn set_root_constants(&mut self, point: BindPoint, param: u32, offset: u32, words: &[u32]) {
        let root = &mut self.roots[point as usize];
        let range = root.words(param as usize);
        let start = range.start + offset as usize;
        let end = start + words.len();
        if end > range.end {
            tracing::error!(param, offset, n = words.len(), "native recorder: root constants outside the parameter");
            return;
        }
        if root.consts[start..end] == *words {
            self.stats.setter_elided += 1;
            return;
        }
        root.consts[start..end].copy_from_slice(words);
        root.dirty |= 1 << param;
        self.pending |= args_bit(point);
    }

    /// A root CBV/SRV/UAV set by a direct leaf on `resource` at `offset`; the access state is
    /// tracked like a binding (`write` for a UAV the shader stores to).
    pub fn set_root_view(&mut self, point: BindPoint, param: u32, kind: RootParam, resource: &Arc<TrackedResource>, offset: u64, write: bool) {
        let va = resource.gpu_va + offset;
        let (arg, state) = match kind {
            RootParam::Cbv => (RootArg::Cbv(va), D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER),
            RootParam::Srv => (RootArg::Srv(va), shader_read(point)),
            RootParam::Uav => (RootArg::Uav(va), D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
            _ => {
                tracing::error!(param, "native recorder: set_root_view on a parameter that is not a root view");
                return;
            }
        };
        let p = point as usize;
        let root = &mut self.roots[p];
        if param as usize >= root.args.len() {
            return;
        }
        let access = Access { resource: resource.clone(), subs: Subs::All, state, write: write && kind == RootParam::Uav };
        let same_access = root.direct[param as usize]
            .as_ref()
            .is_some_and(|a| a.resource.id == resource.id && a.state == access.state && a.write == access.write);
        if root.args[param as usize] == arg && same_access {
            self.stats.setter_elided += 1;
            return;
        }
        root.args[param as usize] = arg;
        root.dirty |= 1 << param;
        self.pending |= args_bit(point);
        // A new range in the same buffer (per-draw data in a dynamic block) needs no new access.
        if !same_access {
            root.direct[param as usize] = Some(access);
            self.bound[p].stale = true;
        }
    }

    /// A root descriptor table set by a direct leaf (its accesses come from a snapshot).
    pub fn set_root_table(&mut self, point: BindPoint, param: u32, handle: u64) {
        let root = &mut self.roots[point as usize];
        if param as usize >= root.args.len() || root.args[param as usize] == RootArg::Table(handle) {
            self.stats.setter_elided += 1;
            return;
        }
        root.args[param as usize] = RootArg::Table(handle);
        root.dirty |= 1 << param;
        self.pending |= args_bit(point);
    }

    /// Engine binding setters changed `lanes` of `point` in the phase-2 binding state; the next
    /// draw/dispatch materializes them.
    pub fn mark_lanes(&mut self, point: BindPoint, lanes: u8) {
        self.pending |= lanes_bits(point, lanes);
    }

    // ---- explicit synchronization from the engine ----

    /// Declares the state `resource` is in when this list starts (an import with a known state).
    pub fn import(&mut self, resource: &Arc<TrackedResource>, state: impl Into<State>) {
        self.track.import(resource, state.into());
    }

    /// The engine's transition of `subs` of `resource` to `state` (batched until the next flush).
    pub fn transition(&mut self, resource: &Arc<TrackedResource>, subs: Subs, state: impl Into<State>) {
        let item = self.track.item(resource);
        self.track.require(item, subs, state.into());
        self.flush_if_full();
    }

    /// Applies an explicit state to the null recorder without widening read states.
    #[cfg(any(feature = "diagnostics", test))]
    pub(crate) fn shadow_transition(&mut self, resource: &Arc<TrackedResource>, subs: Subs, state: State) {
        let item = self.track.item(resource);
        self.track.require_exact(item, subs, state);
        self.flush_if_full();
    }

    /// Imports an authoritative old state at an emitter, preserving earlier list-start states.
    #[cfg(any(feature = "diagnostics", test))]
    pub(crate) fn adopt_shadow_state(&mut self, resource: &Arc<TrackedResource>, subs: Subs, state: Option<State>) {
        self.flush_barriers();
        self.track.adopt_shadow_state(resource, subs, state);
    }

    /// Starts a split transition; the next use of the subresources (or close) ends it.
    pub fn begin_transition(&mut self, resource: &Arc<TrackedResource>, subs: Subs, state: impl Into<State>) {
        let item = self.track.item(resource);
        self.track.begin_split(item, subs, state.into());
        self.flush_if_full();
    }

    /// The engine's UAV barrier on `resource` (dropped when nothing wrote it since the last
    /// one), or on every UAV access (`None`).
    pub fn uav_barrier(&mut self, resource: Option<&Arc<TrackedResource>>) {
        let item = resource.map(|r| self.track.item(r));
        self.track.uav_barrier(item);
        self.flush_if_full();
    }

    /// An aliasing barrier between two placed resources sharing memory.
    pub fn aliasing_barrier(&mut self, before: Option<&Arc<TrackedResource>>, after: Option<&Arc<TrackedResource>>) {
        let b = before.map(|r| self.track.item(r));
        let a = after.map(|r| self.track.item(r));
        self.track.aliasing(b, a);
        self.flush_if_full();
    }

    // ---- work ----

    pub fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        self.flush_graphics(true);
        self.stats.draws += 1;
        self.sink_mut().draw(vertices, instances, first_vertex, first_instance);
        self.after_work(BindPoint::Graphics);
    }

    pub fn draw_indexed(&mut self, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32) {
        self.flush_graphics(true);
        self.stats.draws += 1;
        self.sink_mut().draw_indexed(indices, instances, first_index, base_vertex, first_instance);
        self.after_work(BindPoint::Graphics);
    }

    pub fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.flush_compute();
        self.stats.dispatches += 1;
        self.sink_mut().dispatch(x, y, z);
        self.after_work(BindPoint::Compute);
    }

    /// Mesh (and amplification) shader dispatch with the graphics pipeline.
    pub fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        self.flush_graphics(false);
        self.stats.draws += 1;
        self.sink_mut().dispatch_mesh(x, y, z);
        self.after_work(BindPoint::Graphics);
    }

    /// Indirect draws, dispatches or mesh dispatches with `signature`, reading records from
    /// `args` at `offset` and, when given, the count from `count`.
    pub fn execute_indirect(
        &mut self,
        signature: &Arc<CommandSignature>,
        max_count: u32,
        args: &Arc<TrackedResource>,
        offset: u64,
        count: Option<(&Arc<TrackedResource>, u64)>,
    ) {
        let point = signature.point;
        let p = point as usize;
        if let Some(key) = signature.layout_key {
            let layout = self.roots[p].layout.as_ref().map(|l| l.key);
            if layout != Some(key) {
                tracing::error!(?point, ?layout, key, "native recorder: indirect signature for another root layout; skipped");
                return;
            }
        }
        let indirect = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
        self.require(args, Subs::All, indirect);
        if let Some((c, _)) = count {
            self.require(c, Subs::All, indirect);
        }
        match point {
            BindPoint::Graphics => self.flush_graphics(!signature.mesh),
            BindPoint::Compute => self.flush_compute(),
        }
        self.retain_signature(signature);
        self.stats.indirect += 1;
        self.sink_mut().execute_indirect(&signature.signature, max_count, &args.resource, offset, count.map(|(c, o)| (&c.resource, o)));
        self.after_work(point);
        // What the signature wrote is unknown on the list now.
        let root = &mut self.roots[p];
        for param in 0..root.applied.len() {
            if signature.root_params & (1 << param) != 0 {
                root.applied[param] = None;
                root.const_valid &= !(1 << param);
                root.dirty |= 1 << param;
            }
        }
        if signature.root_params != 0 {
            self.pending |= args_bit(point);
        }
        if signature.vertex_buffers != 0 {
            self.applied.vbs &= !signature.vertex_buffers;
            self.pending |= bits::VERTEX;
        }
        if signature.index_buffer {
            self.applied.ib = false;
            self.pending |= bits::INDEX;
        }
    }

    pub fn copy_buffer(&mut self, dst: &Arc<TrackedResource>, dst_offset: u64, src: &Arc<TrackedResource>, src_offset: u64, bytes: u64) {
        self.require(dst, Subs::All, D3D12_RESOURCE_STATE_COPY_DEST);
        self.require(src, Subs::All, D3D12_RESOURCE_STATE_COPY_SOURCE);
        self.begin_work();
        self.stats.copies += 1;
        self.sink_mut().copy_buffer(&dst.resource, dst_offset, &src.resource, src_offset, bytes);
    }

    /// A texture region copy (either side may be a placed footprint in a buffer).
    pub fn copy_texture(&mut self, dst: TextureCopy, at: [u32; 3], src: TextureCopy, source_box: Option<D3D12_BOX>) {
        self.require(dst.resource(), dst.subs(), D3D12_RESOURCE_STATE_COPY_DEST);
        self.require(src.resource(), src.subs(), D3D12_RESOURCE_STATE_COPY_SOURCE);
        self.begin_work();
        self.stats.copies += 1;
        let (d, s) = (dst.location(), src.location());
        self.sink_mut().copy_texture(&d, at, &s, source_box.as_ref());
    }

    pub fn copy_resource(&mut self, dst: &Arc<TrackedResource>, src: &Arc<TrackedResource>) {
        self.require(dst, Subs::All, D3D12_RESOURCE_STATE_COPY_DEST);
        self.require(src, Subs::All, D3D12_RESOURCE_STATE_COPY_SOURCE);
        self.begin_work();
        self.stats.copies += 1;
        self.sink_mut().copy_resource(&dst.resource, &src.resource);
    }

    pub fn clear_rtv(&mut self, rtv: D3D12_CPU_DESCRIPTOR_HANDLE, resource: &Arc<TrackedResource>, subs: Subs, color: [f32; 4], rects: &[RECT]) {
        self.require(resource, subs, D3D12_RESOURCE_STATE_RENDER_TARGET);
        self.begin_work();
        self.stats.clears += 1;
        self.sink_mut().clear_rtv(rtv, color, rects);
    }

    #[allow(clippy::too_many_arguments)]
    pub fn clear_dsv(
        &mut self,
        dsv: D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: &Arc<TrackedResource>,
        subs: Subs,
        flags: D3D12_CLEAR_FLAGS,
        depth: f32,
        stencil: u8,
        rects: &[RECT],
    ) {
        self.require(resource, subs, D3D12_RESOURCE_STATE_DEPTH_WRITE);
        self.begin_work();
        self.stats.clears += 1;
        self.sink_mut().clear_dsv(dsv, flags, depth, stencil, rects);
    }

    /// A UAV clear (`gpu` in the bound shader-visible heap, `cpu` in a CPU-only heap); `float`
    /// clears with `values` as float bits.
    #[allow(clippy::too_many_arguments)]
    pub fn clear_uav(
        &mut self,
        gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
        cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: &Arc<TrackedResource>,
        subs: Subs,
        values: [u32; 4],
        float: bool,
        rects: &[RECT],
    ) {
        let item = self.track.item(resource);
        self.track.require(item, subs, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        self.flush_if_full();
        // The clear needs the shader-visible heap on the list.
        self.flush_heaps();
        self.begin_work();
        self.stats.clears += 1;
        self.sink_mut().clear_uav(gpu, cpu, &resource.resource, values, float, rects);
        self.track.uav_written(item);
    }

    /// MSAA resolve of `src_sub` of `src` into `dst_sub` of `dst`.
    pub fn resolve(&mut self, dst: &Arc<TrackedResource>, dst_sub: u32, src: &Arc<TrackedResource>, src_sub: u32, format: DXGI_FORMAT) {
        self.require(dst, Subs::One(dst_sub), D3D12_RESOURCE_STATE_RESOLVE_DEST);
        self.require(src, Subs::One(src_sub), D3D12_RESOURCE_STATE_RESOLVE_SOURCE);
        self.begin_work();
        self.stats.resolves += 1;
        self.sink_mut().resolve(&dst.resource, dst_sub, &src.resource, src_sub, format);
    }

    pub fn begin_query(&mut self, heap: &ID3D12QueryHeap, kind: D3D12_QUERY_TYPE, index: u32) {
        self.retain_query_heap(heap);
        self.stats.queries += 1;
        self.sink_mut().begin_query(heap, kind, index);
    }

    pub fn end_query(&mut self, heap: &ID3D12QueryHeap, kind: D3D12_QUERY_TYPE, index: u32) {
        self.retain_query_heap(heap);
        self.stats.queries += 1;
        self.sink_mut().end_query(heap, kind, index);
    }

    /// A GPU timestamp into `index` of a timestamp heap.
    pub fn timestamp(&mut self, heap: &ID3D12QueryHeap, index: u32) {
        self.end_query(heap, D3D12_QUERY_TYPE_TIMESTAMP, index);
    }

    /// Resolves `count` queries from `start` into `dst` at `offset` (8-byte aligned).
    #[allow(clippy::too_many_arguments)]
    pub fn resolve_queries(
        &mut self,
        heap: &ID3D12QueryHeap,
        kind: D3D12_QUERY_TYPE,
        start: u32,
        count: u32,
        dst: &Arc<TrackedResource>,
        offset: u64,
    ) {
        self.retain_query_heap(heap);
        self.require(dst, Subs::All, D3D12_RESOURCE_STATE_COPY_DEST);
        self.begin_work();
        self.stats.queries += 1;
        self.sink_mut().resolve_query(heap, kind, start, count, &dst.resource, offset);
    }

    // ---- flushing ----

    fn sink_mut(&mut self) -> &mut S {
        self.sink.as_mut().expect("native recorder: a command outside begin/close")
    }

    fn require(&mut self, resource: &Arc<TrackedResource>, subs: Subs, state: State) {
        let item = self.track.item(resource);
        self.track.require(item, subs, state);
        self.flush_if_full();
    }

    /// Flushes the batch early once it holds `BATCH_LIMIT` entries.
    fn flush_if_full(&mut self) {
        if self.track.full() && self.sink.is_some() {
            self.stats.threshold_flushes += 1;
            self.flush_barriers();
        }
    }

    /// A flush point without bound state: the barrier batch, then the work.
    fn begin_work(&mut self) {
        self.same_thread &= current_thread() == self.thread;
        self.flush_barriers();
    }

    fn flush_barriers(&mut self) {
        let Some(sink) = self.sink.as_mut() else { return };
        let n = self.track.flush(sink);
        if n > 0 {
            self.stats.barrier_calls += 1;
            self.stats.barrier_elements += n;
        }
        if !self.track.flushed.is_empty() {
            self.reset_tables_of_flushed();
        }
    }

    /// Descriptor tables of a snapshot that reaches a resource the last flush transitioned (or
    /// aliased) are set again before the next work of their point: under root signature 1.1 the
    /// default `DATA_STATIC_WHILE_SET_AT_EXECUTE` forbids the data to change while a table is
    /// set, and a transition counts as a change.
    fn reset_tables_of_flushed(&mut self) {
        for p in 0..2 {
            let root = &mut self.roots[p];
            let Some(snapshot) = &root.snapshot else { continue };
            let flushed = &self.track.flushed;
            if !snapshot.accesses().iter().any(|a| flushed.contains(&a.resource.id)) {
                continue;
            }
            let mut any = false;
            for (param, arg) in root.applied.iter_mut().enumerate() {
                if matches!(arg, Some(RootArg::Table(_))) {
                    *arg = None;
                    root.dirty |= 1 << param;
                    any = true;
                }
            }
            if any {
                self.stats.tables_reset += 1;
                self.pending |= args_bit(if p == 0 { BindPoint::Graphics } else { BindPoint::Compute });
            }
        }
    }

    /// Applies what a draw consumes. `ia`: the input assembler is used (not a mesh dispatch).
    fn flush_graphics(&mut self, ia: bool) {
        let g = BindPoint::Graphics as usize;
        let Some(pipeline) = self.pipelines[g].clone() else {
            tracing::error!("native recorder: a draw without a graphics pipeline");
            self.begin_work();
            return;
        };
        self.flush_heaps();
        self.flush_pipeline(&pipeline);
        self.prepare_root(BindPoint::Graphics);
        let pending = self.pending;
        if pending & bits::TOPOLOGY != 0 && ia {
            if !self.applied.topology || self.applied.fixed.topology != self.desired.topology {
                let t = self.desired.topology;
                self.sink_mut().set_topology(t);
                self.applied.fixed.topology = t;
                self.applied.topology = true;
            } else {
                self.stats.flush_elided += 1;
            }
            self.pending &= !bits::TOPOLOGY;
        }
        if pending & bits::VIEWPORTS != 0 {
            if !self.applied.viewports || self.applied.fixed.viewports != self.desired.viewports {
                let v = self.desired.viewports.clone();
                self.sink_mut().set_viewports(&v);
                self.applied.fixed.viewports = v;
                self.applied.viewports = true;
            } else {
                self.stats.flush_elided += 1;
            }
            self.pending &= !bits::VIEWPORTS;
        }
        if pending & bits::SCISSORS != 0 {
            if !self.applied.scissors || self.applied.fixed.scissors != self.desired.scissors {
                let r = self.desired.scissors.clone();
                self.sink_mut().set_scissors(&r);
                self.applied.fixed.scissors = r;
                self.applied.scissors = true;
            } else {
                self.stats.flush_elided += 1;
            }
            self.pending &= !bits::SCISSORS;
        }
        if pending & bits::BLEND != 0 {
            if !self.applied.blend || self.applied.fixed.blend != self.desired.blend {
                let b = self.desired.blend;
                self.sink_mut().set_blend_factor(b);
                self.applied.fixed.blend = b;
                self.applied.blend = true;
            } else {
                self.stats.flush_elided += 1;
            }
            self.pending &= !bits::BLEND;
        }
        if pending & bits::STENCIL != 0 {
            if !self.applied.stencil || self.applied.fixed.stencil != self.desired.stencil {
                let s = self.desired.stencil;
                self.sink_mut().set_stencil_ref(s);
                self.applied.fixed.stencil = s;
                self.applied.stencil = true;
            } else {
                self.stats.flush_elided += 1;
            }
            self.pending &= !bits::STENCIL;
        }
        if pending & bits::DEPTH_BOUNDS != 0 {
            if !self.applied.depth_bounds || self.applied.fixed.depth_bounds != self.desired.depth_bounds {
                let (lo, hi) = self.desired.depth_bounds;
                self.sink_mut().set_depth_bounds(lo, hi);
                self.applied.fixed.depth_bounds = (lo, hi);
                self.applied.depth_bounds = true;
            } else {
                self.stats.flush_elided += 1;
            }
            self.pending &= !bits::DEPTH_BOUNDS;
        }
        if pending & bits::TARGETS != 0 {
            if !self.applied.targets || self.applied.fixed.rtvs != self.desired.rtvs || self.applied.fixed.dsv != self.desired.dsv {
                let (rtvs, dsv) = (self.desired.rtvs.clone(), self.desired.dsv);
                self.sink_mut().set_render_targets(&rtvs, dsv);
                self.applied.fixed.rtvs = rtvs;
                self.applied.fixed.dsv = dsv;
                self.applied.targets = true;
            } else {
                self.stats.flush_elided += 1;
            }
            self.pending &= !bits::TARGETS;
        }
        if pending & bits::VERTEX != 0 && ia {
            // One call per run of consecutive slots that differ from the list (a slot never
            // bound and unknown on the list is left alone).
            let need = |r: &Self, s: usize| {
                let known = r.applied.vbs & (1 << s) != 0;
                (known || r.vertex[s].is_some()) && (!known || r.applied.fixed.vbs[s] != r.desired.vbs[s])
            };
            let mut slot = 0;
            while slot < MAX_VERTEX_BUFFERS {
                if !need(self, slot) {
                    slot += 1;
                    continue;
                }
                let start = slot;
                while slot < MAX_VERTEX_BUFFERS && need(self, slot) {
                    slot += 1;
                }
                let views = self.desired.vbs[start..slot].to_vec();
                self.sink_mut().set_vertex_buffers(start as u32, &views);
                for s in start..slot {
                    self.applied.fixed.vbs[s] = self.desired.vbs[s];
                    self.applied.vbs |= 1 << s;
                }
            }
            self.pending &= !bits::VERTEX;
        }
        if pending & bits::INDEX != 0 && ia {
            if !self.applied.ib || self.applied.fixed.ib != self.desired.ib {
                let ib = self.desired.ib;
                self.sink_mut().set_index_buffer(ib.as_ref());
                self.applied.fixed.ib = ib;
                self.applied.ib = true;
            } else {
                self.stats.flush_elided += 1;
            }
            self.pending &= !bits::INDEX;
        }
        self.validate_bound(BindPoint::Graphics);
        // Barriers before the root arguments: a table must not be set while a resource it
        // reaches still transitions (see `reset_tables_of_flushed`).
        self.begin_work();
        self.apply_root(BindPoint::Graphics);
    }

    /// Applies what a dispatch consumes.
    fn flush_compute(&mut self) {
        let c = BindPoint::Compute as usize;
        let Some(pipeline) = self.pipelines[c].clone() else {
            tracing::error!("native recorder: a dispatch without a compute pipeline");
            self.begin_work();
            return;
        };
        self.flush_heaps();
        self.flush_pipeline(&pipeline);
        self.prepare_root(BindPoint::Compute);
        self.validate_bound(BindPoint::Compute);
        self.begin_work();
        self.apply_root(BindPoint::Compute);
    }

    fn flush_heaps(&mut self) {
        if self.pending & bits::HEAPS == 0 {
            return;
        }
        let raw: Vec<usize> = self.heaps.iter().map(|h| h.as_raw() as usize).collect();
        if self.applied.heaps != raw {
            let heaps: Vec<Option<ID3D12DescriptorHeap>> = self.heaps.iter().cloned().map(Some).collect();
            self.sink_mut().set_heaps(&heaps);
            for h in &self.heaps {
                if !self.retained.heaps.iter().any(|r| r.as_raw() == h.as_raw()) {
                    self.retained.heaps.push(h.clone());
                }
            }
            // Tables on the list point into the heaps they were set with.
            if !self.applied.heaps.is_empty() {
                for (p, root) in self.roots.iter_mut().enumerate() {
                    for (param, arg) in root.applied.iter_mut().enumerate() {
                        if matches!(arg, Some(RootArg::Table(_))) {
                            *arg = None;
                            root.dirty |= 1 << param;
                            self.pending |= args_bit(if p == 0 { BindPoint::Graphics } else { BindPoint::Compute });
                        }
                    }
                }
            }
            self.applied.heaps = raw;
        } else {
            self.stats.flush_elided += 1;
        }
        self.pending &= !bits::HEAPS;
    }

    fn flush_pipeline(&mut self, pipeline: &Arc<Pipeline>) {
        if self.applied.pso == pipeline.key {
            return;
        }
        self.sink_mut().set_pipeline(&pipeline.pso);
        self.applied.pso = pipeline.key;
        if self.retained_keys.insert((0, pipeline.key)) {
            self.retained.pipelines.push(pipeline.clone());
        }
    }

    /// Root signature and the snapshot of dirty lanes of `point` (what decides the accesses the
    /// flush point's barriers must satisfy); the arguments follow in `apply_root`.
    fn prepare_root(&mut self, point: BindPoint) {
        let p = point as usize;
        let Some(layout) = self.roots[p].layout.clone() else { return };
        if self.roots[p].applied_layout != layout.key {
            self.sink_mut().set_root_signature(point, &layout.root);
            self.roots[p].invalidate_applied();
            self.roots[p].applied_layout = layout.key;
            self.pending |= args_bit(point);
        }
        // Deferred materialization of the dirty lanes.
        let lanes = ((self.pending & lanes_bits(point, 0xF)) >> lanes_shift(point)) as u8;
        if lanes != 0 {
            self.pending &= !lanes_bits(point, 0xF);
            if let Some(source) = self.bindings.as_mut()
                && let Some(snapshot) = source.materialize(point, &layout, lanes)
            {
                self.stats.materializations += 1;
                if snapshot.layout_key() != layout.key {
                    tracing::error!(?point, "native recorder: a binding snapshot for another root layout; ignored");
                } else {
                    let unchanged = self.roots[p].snapshot.as_ref().is_some_and(|s| s.key() == snapshot.key());
                    if !unchanged {
                        let root = &mut self.roots[p];
                        for (param, arg) in snapshot.root_args().iter().enumerate().take(root.args.len()) {
                            if *arg != RootArg::Unbound && root.args[param] != *arg {
                                root.args[param] = *arg;
                                root.direct[param] = None;
                                root.dirty |= 1 << param;
                            }
                        }
                        for c in snapshot.root_constants() {
                            let range = root.words(c.param as usize);
                            let start = range.start + c.offset as usize;
                            let end = start + c.words.len();
                            if end <= range.end && root.consts[start..end] != *c.words {
                                root.consts[start..end].copy_from_slice(&c.words);
                                root.dirty |= 1 << c.param;
                            }
                        }
                        if self.retained_keys.insert((2, snapshot.key())) {
                            self.retained.snapshots.push(snapshot.clone());
                        }
                        root.snapshot = Some(snapshot);
                        self.bound[p].stale = true;
                        self.pending |= args_bit(point);
                    }
                }
            }
        }
    }

    /// Root arguments and constants of `point` that differ from the list (after the barriers).
    fn apply_root(&mut self, point: BindPoint) {
        let p = point as usize;
        let Some(layout) = self.roots[p].layout.clone() else { return };
        if self.pending & args_bit(point) == 0 {
            return;
        }
        self.pending &= !args_bit(point);
        let mut dirty = std::mem::take(&mut self.roots[p].dirty);
        while dirty != 0 {
            let param = dirty.trailing_zeros() as usize;
            dirty &= dirty - 1;
            match layout.params[param] {
                RootParam::Constants { .. } => {
                    let range = self.roots[p].words(param);
                    let root = &self.roots[p];
                    let (lo, hi) = if root.const_valid & (1 << param) == 0 {
                        (range.start, range.end)
                    } else {
                        let first = range.clone().find(|&w| root.consts[w] != root.applied_consts[w]);
                        let Some(first) = first else {
                            self.stats.flush_elided += 1;
                            continue;
                        };
                        let last = range.clone().rev().find(|&w| root.consts[w] != root.applied_consts[w]).unwrap_or(first);
                        (first, last + 1)
                    };
                    let words = root.consts[lo..hi].to_vec();
                    let offset = (lo - range.start) as u32;
                    self.sink_mut().set_root_constants(point, param as u32, offset, &words);
                    let root = &mut self.roots[p];
                    root.applied_consts[lo..hi].copy_from_slice(&words);
                    root.const_valid |= 1 << param;
                }
                _ => {
                    let arg = self.roots[p].args[param];
                    if self.roots[p].applied[param] == Some(arg) {
                        self.stats.flush_elided += 1;
                        continue;
                    }
                    match arg {
                        RootArg::Unbound => continue,
                        RootArg::Table(h) => self.sink_mut().set_root_table(point, param as u32, h),
                        RootArg::Cbv(va) => self.sink_mut().set_root_view(point, param as u32, 0, va),
                        RootArg::Srv(va) => self.sink_mut().set_root_view(point, param as u32, 1, va),
                        RootArg::Uav(va) => self.sink_mut().set_root_view(point, param as u32, 2, va),
                    }
                    self.roots[p].applied[param] = Some(arg);
                }
            }
        }
    }

    /// Makes the bound resources of `point` be in the states their bindings need.
    fn validate_bound(&mut self, point: BindPoint) {
        let p = point as usize;
        if self.bound[p].stale {
            let mut list = Vec::new();
            let mut add = |track: &mut Tracker, r: &Arc<TrackedResource>, subs: Subs, state: State, write: bool| {
                list.push(Bound { item: track.item(r), subs, state, write });
            };
            if point == BindPoint::Graphics {
                for t in &self.targets {
                    add(&mut self.track, &t.resource, t.subs, D3D12_RESOURCE_STATE_RENDER_TARGET, false);
                }
                if let Some(d) = &self.depth {
                    let state = if d.read_only { D3D12_RESOURCE_STATE_DEPTH_READ } else { D3D12_RESOURCE_STATE_DEPTH_WRITE };
                    add(&mut self.track, &d.resource, d.subs, state, false);
                }
                for vb in self.vertex.iter().flatten() {
                    add(&mut self.track, &vb.resource, Subs::All, D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, false);
                }
                if let Some(ib) = &self.index {
                    add(&mut self.track, &ib.resource, Subs::All, D3D12_RESOURCE_STATE_INDEX_BUFFER, false);
                }
            }
            let root = &self.roots[p];
            for a in root.direct.iter().flatten() {
                add(&mut self.track, &a.resource, a.subs, a.state, a.write);
            }
            if let Some(snapshot) = &root.snapshot {
                for a in snapshot.accesses() {
                    add(&mut self.track, &a.resource, a.subs, a.state, a.write);
                }
            }
            self.bound[p].list = list;
            self.bound[p].stale = false;
            self.bound[p].validated = u64::MAX;
        }
        if self.bound[p].validated == self.track.changes {
            return;
        }
        for i in 0..self.bound[p].list.len() {
            let b = self.bound[p].list[i];
            self.track.require(b.item, b.subs, b.state);
            self.flush_if_full();
        }
        self.bound[p].validated = self.track.changes;
    }

    /// After work of `point`: UAVs it wrote are dirty until a barrier.
    fn after_work(&mut self, point: BindPoint) {
        let p = point as usize;
        for i in 0..self.bound[p].list.len() {
            let b = self.bound[p].list[i];
            if b.write {
                self.track.uav_written(b.item);
            }
        }
    }

    /// Registers a GPU -> CPU readback this list fills (the submit owner publishes its fence).
    pub fn add_readback(&mut self, readback: Arc<Readback>) {
        self.readbacks.push(readback);
    }

    /// Keeps `item` alive until this list retires (a ring block, a staging range, a provider
    /// object the list refers to).
    pub fn retain(&mut self, item: Arc<dyn std::any::Any + Send + Sync>) {
        self.retained.extra.push(item);
    }

    fn retain_signature(&mut self, signature: &Arc<CommandSignature>) {
        if self.retained_keys.insert((1, signature.key)) {
            self.retained.signatures.push(signature.clone());
        }
    }

    fn retain_query_heap(&mut self, heap: &ID3D12QueryHeap) {
        if !self.retained.query_heaps.iter().any(|h| h.as_raw() == heap.as_raw()) {
            self.retained.query_heaps.push(heap.clone());
        }
    }
}

use windows::core::Interface;

fn args_bit(point: BindPoint) -> u32 {
    match point {
        BindPoint::Graphics => bits::ARGS_G,
        BindPoint::Compute => bits::ARGS_C,
    }
}

fn lanes_shift(point: BindPoint) -> u32 {
    match point {
        BindPoint::Graphics => bits::LANES_G_SHIFT,
        BindPoint::Compute => bits::LANES_C_SHIFT,
    }
}

fn lanes_bits(point: BindPoint, lanes: u8) -> u32 {
    u32::from(lanes & 0xF) << lanes_shift(point)
}

/// The shader-read state of a binding point.
fn shader_read(point: BindPoint) -> State {
    match point {
        BindPoint::Graphics => D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
        BindPoint::Compute => D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE,
    }
}
