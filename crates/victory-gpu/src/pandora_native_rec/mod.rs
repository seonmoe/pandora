//! Port phase 3 core: a native per-thread D3D12 recording context in the style of the reference PC
//! backend. Standalone: nothing in the title path calls it yet. For engine-prepared
//! commands, [`Recorder::engine_commands`] records into the list sink directly.
//!
//! One [`Recorder`] belongs to one engine recording thread/context (the render thread or one of
//! the Subrender recorders). It owns, per list epoch:
//!
//! - **desired vs applied state** for graphics and compute (PSO, root signature, root arguments,
//!   input assembly, viewports/scissors, output merger) with a pending word of dirty bits, like the
//!   engine's pending word at `ctx+0x20` folded into per-set bits. Setters only compare and mark;
//!   nothing reaches the command list until a draw/dispatch needs it, and then only what differs
//!   from what the list already has.
//! - **deferred binding materialization**: engine binding setters mark lanes dirty; at the next
//!   draw/dispatch the recorder asks the phase-2 [`BindingSource`] for an immutable
//!   [`BindingSnapshot`] of the dirty lanes under the current root layout (the PC reference does
//!   the same with its two descriptor set masks before `vkCmdBindDescriptorSets`).
//! - **resource state tracking** per subresource, local to the list: the first use of a resource
//!   is exported as the list's expected incoming state (the submit owner fixes it up against the
//!   committed state, [`CommittedStates`]), later uses become transitions. Transitions, UAV and
//!   aliasing barriers accumulate in one batch per context and are flushed with one
//!   `ResourceBarrier` call at each flush point (draw, dispatch, indirect, copy, clear, resolve,
//!   query resolve, close) or as soon as [`BATCH_LIMIT`] (128) entries accumulate, like engine's
//!   per-context barrier arrays flushed in one `vkCmdPipelineBarrier`. Transitions of the same
//!   subresource inside one batch are folded (A->B->C becomes A->C, A->B->A disappears); read
//!   states combine. States are [`ResState`] codes mapped through tables (legacy D3D12 state;
//!   enhanced-barrier sync / access / layout), or plain D3D12 states.
//! - **retained references and an epoch** per list: every resource, pipeline, signature, heap and
//!   snapshot the list refers to is kept by the [`ClosedList`] until its fence retires it
//!   ([`RetireQueue`]), and the command allocator goes back to its [`ListPool`] then.
//!
//! [`Recorder::close`] hands a [`ClosedList`] to a submit owner ([`SubmitOwner`], phase 4),
//! normally by publishing it into a [`SubmitRing`] that the one submit thread drains. Query
//! results come back asynchronously through [`QueryPool`] / [`Readback`] (no CPU stall).

mod binding;
mod queries;
mod recorder;
mod ring;
mod sink;
mod state;
mod states;
mod submit;
mod track;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod warp_tests;

pub use binding::{Access, BindingSnapshot, BindingSource, RootArg, RootConstants};
pub use queries::{OCCLUSION_QUERIES, QueryPool, Readback, TIMESTAMP_QUERIES};
pub(crate) use queries::TimestampStorage;
pub use ring::SubmitRing;
pub use states::ResState;
pub use recorder::{DepthTarget, IndexBuffer, RecStats, Recorder, RenderTarget, TextureCopy, VertexBuffer};
pub use sink::{Api, ApiCounts, ListPool, ListSink, NativeList, Sink};
pub use submit::{ClosedList, CommittedStates, EngineListEpoch, ListState, Retained, RetireQueue, SubmitOwner};
pub use track::{BATCH_LIMIT, TrackStats};

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use windows::Win32::Graphics::Direct3D12::*;

/// A resource state (legacy barrier model).
pub type State = D3D12_RESOURCE_STATES;

/// Subresource index meaning "the whole resource" in exported states and barriers.
pub const ALL: u32 = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;

/// The read-only states: any combination of them is itself a valid state.
const READ_STATES: i32 = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0
    | D3D12_RESOURCE_STATE_INDEX_BUFFER.0
    | D3D12_RESOURCE_STATE_DEPTH_READ.0
    | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0
    | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0
    | D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT.0
    | D3D12_RESOURCE_STATE_COPY_SOURCE.0
    | D3D12_RESOURCE_STATE_RESOLVE_SOURCE.0
    | D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE.0;

/// Whether `state` is a nonempty combination of read-only states.
pub(crate) fn is_read(state: State) -> bool {
    state.0 != 0 && state.0 & !READ_STATES == 0
}

/// Stable identity of a resource generation (phase 1 hands these out; tests use [`ResourceId::next`]).
#[derive(Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Debug)]
pub struct ResourceId(pub u64);

impl ResourceId {
    /// A fresh process-unique id.
    pub fn next() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

/// A native resource as the recorder sees it: identity, generation, the D3D12 object and its
/// subresource shape. Shared (`Arc`) between recorders, closed lists and the owner (phase 1).
#[derive(Clone)]
pub struct TrackedResource {
    pub id: ResourceId,
    pub generation: u32,
    pub resource: ID3D12Resource,
    /// GPU virtual address of a buffer (0 for textures).
    pub gpu_va: u64,
    pub mips: u16,
    pub slices: u16,
    pub planes: u8,
    /// Buffers and simultaneous-access textures: promoted implicitly from COMMON on first use and
    /// decayed to COMMON when an `ExecuteCommandLists` finishes.
    pub decays: bool,
    /// Upload (GENERIC_READ) and readback (COPY_DEST) heap resources never change state.
    pub fixed: Option<State>,
    /// Retains a placed allocation whose suballocator outlives its COM object.
    _owner: Option<Arc<dyn Send + Sync>>,
}

impl TrackedResource {
    /// A buffer in a default heap.
    pub fn buffer(id: ResourceId, generation: u32, resource: ID3D12Resource) -> Arc<Self> {
        Self::make_buffer(id, generation, resource, None)
    }

    /// A buffer in an upload or readback heap, whose state is fixed for its life.
    pub fn fixed_buffer(id: ResourceId, generation: u32, resource: ID3D12Resource, state: State) -> Arc<Self> {
        Self::make_buffer(id, generation, resource, Some(state))
    }

    fn make_buffer(id: ResourceId, generation: u32, resource: ID3D12Resource, fixed: Option<State>) -> Arc<Self> {
        // SAFETY: a plain query on a live buffer.
        let gpu_va = unsafe { resource.GetGPUVirtualAddress() };
        Arc::new(Self { id, generation, resource, gpu_va, mips: 1, slices: 1, planes: 1, decays: true, fixed, _owner: None })
    }

    /// A texture with `mips` levels, `slices` array slices and `planes` planes.
    pub fn texture(
        id: ResourceId,
        generation: u32,
        resource: ID3D12Resource,
        mips: u16,
        slices: u16,
        planes: u8,
        simultaneous: bool,
    ) -> Arc<Self> {
        Arc::new(Self {
            id,
            generation,
            resource,
            gpu_va: 0,
            mips: mips.max(1),
            slices: slices.max(1),
            planes: planes.max(1),
            decays: simultaneous,
            fixed: None,
            _owner: None,
        })
    }

    pub fn retain_owner(mut self: Arc<Self>, owner: Arc<dyn Send + Sync>) -> Arc<Self> {
        Arc::make_mut(&mut self)._owner = Some(owner);
        self
    }

    pub fn subresources(&self) -> u32 {
        u32::from(self.mips) * u32::from(self.slices) * u32::from(self.planes)
    }

    /// D3D12 subresource index of (`mip`, `slice`, `plane`).
    pub fn subresource(&self, mip: u16, slice: u16, plane: u8) -> u32 {
        u32::from(mip)
            + u32::from(slice) * u32::from(self.mips)
            + u32::from(plane) * u32::from(self.mips) * u32::from(self.slices)
    }
}

/// Which subresources an operation touches (the engine's six-byte selector, normalized).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Subs {
    All,
    /// One D3D12 subresource index.
    One(u32),
    /// A box of mips x slices x planes.
    Range { mip: u16, mips: u16, slice: u16, slices: u16, plane: u8, planes: u8 },
}

impl Subs {
    /// Whether this selects every subresource of `res`.
    pub(crate) fn covers(&self, res: &TrackedResource) -> bool {
        match *self {
            Subs::All => true,
            Subs::One(i) => res.subresources() == 1 && i == 0,
            Subs::Range { mip, mips, slice, slices, plane, planes } => {
                mip == 0 && slice == 0 && plane == 0 && mips >= res.mips && slices >= res.slices && planes >= res.planes
            }
        }
    }

    /// Calls `f` with each selected subresource index of `res`, clamped to its shape.
    pub(crate) fn each(&self, res: &TrackedResource, mut f: impl FnMut(u32)) {
        match *self {
            Subs::All => (0..res.subresources()).for_each(f),
            Subs::One(i) => {
                if i < res.subresources() {
                    f(i)
                }
            }
            Subs::Range { mip, mips, slice, slices, plane, planes } => {
                for p in plane..plane.saturating_add(planes).min(res.planes) {
                    for s in slice..slice.saturating_add(slices).min(res.slices) {
                        for m in mip..mip.saturating_add(mips).min(res.mips) {
                            f(res.subresource(m, s, p));
                        }
                    }
                }
            }
        }
    }
}

/// The two D3D12 binding points (separate root signatures and root arguments; one PSO slot).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum BindPoint {
    Graphics = 0,
    Compute = 1,
}

/// One root parameter of a [`RootLayout`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RootParam {
    Constants { words: u32 },
    Cbv,
    Srv,
    Uav,
    Table,
}

/// An immutable root signature and the shape of its parameters, keyed by the cache key that
/// made it (layout hash + ABI version in the port).
pub struct RootLayout {
    pub key: u64,
    pub root: ID3D12RootSignature,
    pub params: Vec<RootParam>,
}

impl RootLayout {
    pub fn new(key: u64, root: ID3D12RootSignature, params: Vec<RootParam>) -> Arc<Self> {
        assert!(params.len() <= 64, "a root signature has at most 64 parameters");
        Arc::new(Self { key, root, params })
    }

    /// Word offset of each constants parameter in a flat array, and the total.
    pub(crate) fn constant_offsets(&self) -> (Vec<u32>, u32) {
        let mut at = 0;
        let offsets = self
            .params
            .iter()
            .map(|p| {
                let here = at;
                if let RootParam::Constants { words } = p {
                    at += words;
                }
                here
            })
            .collect();
        (offsets, at)
    }
}

/// An immutable pipeline: the PSO, its root layout and its binding point (mesh pipelines are
/// graphics). `key` is the PSO cache key (engine state key + shader keys).
pub struct Pipeline {
    pub key: u64,
    pub pso: ID3D12PipelineState,
    pub layout: Arc<RootLayout>,
    pub point: BindPoint,
}

impl Pipeline {
    pub fn new(key: u64, pso: ID3D12PipelineState, layout: Arc<RootLayout>, point: BindPoint) -> Arc<Self> {
        Arc::new(Self { key, pso, layout, point })
    }
}

/// One argument of an indirect command signature.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum IndirectArg {
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
    Constant { param: u32, offset: u32, words: u32 },
    Cbv { param: u32 },
    Srv { param: u32 },
    Uav { param: u32 },
    VertexBuffer { slot: u32 },
    IndexBuffer,
}

/// An indirect command signature and what executing it leaves changed on the list.
pub struct CommandSignature {
    pub key: u64,
    pub signature: ID3D12CommandSignature,
    pub stride: u32,
    pub point: BindPoint,
    /// The root layout the signature was made for when it changes root arguments.
    pub layout_key: Option<u64>,
    /// Root parameters the signature writes (bit per parameter).
    pub root_params: u64,
    /// Vertex buffer slots the signature writes (bit per slot).
    pub vertex_buffers: u32,
    pub index_buffer: bool,
    /// Mesh dispatches (the input assembler is not used).
    pub mesh: bool,
}

impl CommandSignature {
    /// Creates the D3D12 signature for `args` (the last one the draw/dispatch) with `stride`
    /// bytes per record. `layout` is required when the arguments change root arguments.
    pub fn new(
        device: &ID3D12Device,
        key: u64,
        args: &[IndirectArg],
        stride: u32,
        layout: Option<&RootLayout>,
    ) -> windows::core::Result<Arc<Self>> {
        let mut root_params = 0u64;
        let mut vertex_buffers = 0u32;
        let mut index_buffer = false;
        let mut point = BindPoint::Graphics;
        let mut mesh = false;
        let descs: Vec<D3D12_INDIRECT_ARGUMENT_DESC> = args
            .iter()
            .map(|a| {
                let mut d = D3D12_INDIRECT_ARGUMENT_DESC::default();
                match *a {
                    IndirectArg::Draw => d.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW,
                    IndirectArg::DrawIndexed => d.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DRAW_INDEXED,
                    IndirectArg::Dispatch => {
                        d.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH;
                        point = BindPoint::Compute;
                    }
                    IndirectArg::DispatchMesh => {
                        d.Type = D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH_MESH;
                        mesh = true;
                    }
                    IndirectArg::Constant { param, offset, words } => {
                        d.Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT;
                        d.Anonymous.Constant = D3D12_INDIRECT_ARGUMENT_DESC_0_1 {
                            RootParameterIndex: param,
                            DestOffsetIn32BitValues: offset,
                            Num32BitValuesToSet: words,
                        };
                        root_params |= 1 << param;
                    }
                    IndirectArg::Cbv { param } => {
                        d.Type = D3D12_INDIRECT_ARGUMENT_TYPE_CONSTANT_BUFFER_VIEW;
                        d.Anonymous.ConstantBufferView.RootParameterIndex = param;
                        root_params |= 1 << param;
                    }
                    IndirectArg::Srv { param } => {
                        d.Type = D3D12_INDIRECT_ARGUMENT_TYPE_SHADER_RESOURCE_VIEW;
                        d.Anonymous.ShaderResourceView.RootParameterIndex = param;
                        root_params |= 1 << param;
                    }
                    IndirectArg::Uav { param } => {
                        d.Type = D3D12_INDIRECT_ARGUMENT_TYPE_UNORDERED_ACCESS_VIEW;
                        d.Anonymous.UnorderedAccessView.RootParameterIndex = param;
                        root_params |= 1 << param;
                    }
                    IndirectArg::VertexBuffer { slot } => {
                        d.Type = D3D12_INDIRECT_ARGUMENT_TYPE_VERTEX_BUFFER_VIEW;
                        d.Anonymous.VertexBuffer.Slot = slot;
                        vertex_buffers |= 1 << slot;
                    }
                    IndirectArg::IndexBuffer => {
                        d.Type = D3D12_INDIRECT_ARGUMENT_TYPE_INDEX_BUFFER_VIEW;
                        index_buffer = true;
                    }
                }
                d
            })
            .collect();
        let needs_root = root_params != 0;
        if needs_root && layout.is_none() {
            return Err(windows::core::Error::new(
                windows::Win32::Foundation::E_INVALIDARG,
                "a signature that changes root arguments needs its root layout",
            ));
        }
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: stride,
            NumArgumentDescs: descs.len() as u32,
            pArgumentDescs: descs.as_ptr(),
            NodeMask: 0,
        };
        let mut signature: Option<ID3D12CommandSignature> = None;
        let root = if needs_root { layout.map(|l| &l.root) } else { None };
        // SAFETY: `descs` outlives the call; the root signature is live when given.
        unsafe { device.CreateCommandSignature(&desc, root, &mut signature)? };
        Ok(Arc::new(Self {
            key,
            signature: signature.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?,
            stride,
            point,
            layout_key: if needs_root { layout.map(|l| l.key) } else { None },
            root_params,
            vertex_buffers,
            index_buffer,
            mesh,
        }))
    }
}

/// A transition barrier on a borrowed resource (no reference taken: the caller keeps it alive
/// through the `ResourceBarrier` call).
pub(crate) fn transition_barrier(
    resource: &ID3D12Resource,
    subresource: u32,
    before: State,
    after: State,
    flags: D3D12_RESOURCE_BARRIER_FLAGS,
) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: flags,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                pResource: borrowed(Some(resource)),
                Subresource: subresource,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// A UAV barrier on one borrowed resource, or on all UAV accesses (`None`).
pub(crate) fn uav_barrier(resource: Option<&ID3D12Resource>) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: borrowed(resource) }),
        },
    }
}

/// An aliasing barrier between two borrowed placed resources (either may be `None`).
pub(crate) fn aliasing_barrier(before: Option<&ID3D12Resource>, after: Option<&ID3D12Resource>) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                pResourceBefore: borrowed(before),
                pResourceAfter: borrowed(after),
            }),
        },
    }
}

/// The interface pointer of `resource` without a reference of its own (never released).
pub(crate) fn borrowed(resource: Option<&ID3D12Resource>) -> std::mem::ManuallyDrop<Option<ID3D12Resource>> {
    // SAFETY: copies the interface pointer bit for bit; `ManuallyDrop` keeps it from being released,
    // and the caller keeps the resource alive while the copy is used.
    std::mem::ManuallyDrop::new(resource.map(|r| unsafe { std::mem::transmute_copy(r) }))
}
