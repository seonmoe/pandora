//! Engine command inputs that can be recorded directly by the native list sink.
//!
//! The buffer emitter at 0x95E0 supplies the old and new state and the resource
//! object. Its dependency covers the whole resource. The texture emitters at
//! 0x4DC0070 and 0x4DBF3C0 also select the mips, slices and planes. The producer's
//! generation is supplied by the caller and retained through the consuming
//! queue's fence.

use super::states::{self, Code, Selector};
use crate::pandora_native_rec::{BindPoint, CommandSignature, ListSink, Recorder, Sink, TrackedResource, borrowed};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use windows::Win32::Foundation::E_INVALIDARG;
use windows::Win32::Graphics::Direct3D12::*;

static ENGINE_BARRIERS: AtomicBool = AtomicBool::new(false);

/// Enable recording at the title's barrier flush after checking its build and
/// installing the compute producer hand-offs.
pub fn enable_engine_barriers() {
    ENGINE_BARRIERS.store(true, Ordering::Release);
}

pub(crate) fn engine_barriers() -> bool {
    ENGINE_BARRIERS.load(Ordering::Acquire)
}

/// Graphics commands emitted after the engine's dirty-state prep. The list
/// setters have already copied the selected PSO, views, and root bindings
/// in order on the same command list.
pub(crate) enum GraphicsCommand {
    Draw(u32, u32, u32, u32),
    Indexed(u32, u32, u32, i32, u32),
    Mesh([u32; 3]),
}

impl GraphicsCommand {
    pub(crate) fn record(self, recorder: &mut Recorder<ListSink>) -> windows::core::Result<()> {
        let sink = recorder.engine_commands()?;
        match self {
            Self::Draw(vertices, instances, first, instance) => sink.draw(vertices, instances, first, instance),
            Self::Indexed(indices, instances, first, base, instance) => sink.draw_indexed(indices, instances, first, base, instance),
            Self::Mesh(groups) => sink.title_mesh(groups)?,
        }
        Ok(())
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum GraphicsIndirect {
    Draw,
    Indexed,
    Mesh,
}

impl GraphicsIndirect {
    pub(crate) fn from_kind(kind: u32) -> Option<Self> {
        match kind {
            0 => Some(Self::Draw),
            1 => Some(Self::Indexed),
            10 => Some(Self::Mesh),
            _ => None,
        }
    }
}

/// A dispatch after the engine has prepared the bindings on this recording.
/// Indirect commands retain the selected argument and count generations.
#[derive(Clone, Copy)]
pub enum ComputeCommand<'a> {
    Direct([u32; 3]),
    Indirect {
        signature: &'a Arc<CommandSignature>,
        arguments: &'a Arc<TrackedResource>,
        offset: u64,
        max: u32,
        count: Option<(&'a Arc<TrackedResource>, u64)>,
    },
    /// A title list already owns the live argument and count backings.
    TitleIndirect(TitleIndirect<'a>),
}

#[derive(Clone, Copy)]
pub struct TitleIndirect<'a> {
    pub(crate) signature: &'a ID3D12CommandSignature,
    pub(crate) stride: u32,
    pub(crate) arguments: DispatchBuffer<'a>,
    pub(crate) max: u32,
    pub(crate) count: Option<DispatchBuffer<'a>>,
}

#[derive(Clone, Copy)]
pub(crate) struct DispatchBuffer<'a> {
    pub(crate) resource: &'a ID3D12Resource,
    pub(crate) offset: u64,
    pub(crate) width: u64,
}

impl DispatchBuffer<'_> {
    fn contains(&self, bytes: u64) -> bool {
        self.offset.is_multiple_of(4) && self.offset.checked_add(bytes).is_some_and(|end| end <= self.width)
    }
}

impl ComputeCommand<'_> {
    /// Record the engine's dispatch with its original group counts or argument offset.
    pub fn record(self, recorder: &mut Recorder<ListSink>) -> windows::core::Result<()> {
        let commands = recorder.engine_commands()?;
        match self {
            Self::Direct([x, y, z]) => commands.dispatch(x, y, z),
            Self::Indirect { signature, arguments, offset, max, count } => {
                if signature.point != BindPoint::Compute || signature.stride < 12 || !signature.stride.is_multiple_of(4)
                    || signature.root_params != 0 || !buffer_range(arguments, offset, u64::from(signature.stride) * u64::from(max))
                    || count.is_some_and(|(buffer, offset)| !buffer_range(buffer, offset, 4))
                {
                    return Err(windows::core::Error::new(E_INVALIDARG, "invalid engine dispatch argument selection"));
                }
                commands.execute_indirect(&signature.signature, max, &arguments.resource, offset,
                    count.map(|(buffer, offset)| (&buffer.resource, offset)));
                recorder.retain(signature.clone());
                recorder.retain(arguments.clone());
                if let Some((buffer, _)) = count {
                    recorder.retain(buffer.clone());
                }
            }
            Self::TitleIndirect(TitleIndirect { signature, stride, arguments, max, count }) => {
                if stride < 12 || !stride.is_multiple_of(4)
                    || !arguments.contains(u64::from(stride) * u64::from(max))
                    || count.is_some_and(|buffer| !buffer.contains(4))
                {
                    return Err(windows::core::Error::new(E_INVALIDARG, "invalid engine dispatch argument selection"));
                }
                commands.execute_indirect(signature, max, arguments.resource, arguments.offset,
                    count.map(|buffer| (buffer.resource, buffer.offset)));
            }
        }
        Ok(())
    }
}

fn buffer_range(buffer: &TrackedResource, offset: u64, bytes: u64) -> bool {
    // SAFETY: the retained generation owns the resource.
    let desc = unsafe { buffer.resource.GetDesc() };
    desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && offset.is_multiple_of(4)
        && offset.checked_add(bytes).is_some_and(|end| end <= desc.Width)
}

#[cfg(feature = "diagnostics")]
mod submitted {
    use crate::pandora_native_rec::{Api, ApiCounts};
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

    static COMPUTE: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
    static GRAPHICS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static HANDOFFS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];
    static TRANSFER: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];
    static TRANSFER_HANDOFFS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

    fn enabled() -> bool {
        static ON: OnceLock<bool> = OnceLock::new();
        *ON.get_or_init(|| crate::switch::on("VICTORY_NATIVE_OBSERVE"))
    }

    pub(crate) fn graphics_handoff(family: crate::cardmeter::CommandFamily) {
        if enabled() && let Some(counter) = HANDOFFS.get(family as usize) {
            counter.fetch_add(1, Relaxed);
        }
    }

    pub(crate) fn transfer_handoff(family: crate::cardmeter::CommandFamily) {
        let index = (family as usize).checked_sub(crate::cardmeter::CommandFamily::Copy as usize);
        if enabled() && let Some(counter) = index.and_then(|i| TRANSFER_HANDOFFS.get(i)) {
            counter.fetch_add(1, Relaxed);
        }
    }

    pub(crate) fn note(counts: &ApiCounts) {
        if !enabled() {
            return;
        }
        let recorded = [counts.get(Api::Dispatch), counts.compute_indirect(),
            counts.get(Api::ResourceBarrier) + counts.get(Api::EnhancedBarrier), counts.barrier_elements];
        let [draw, indexed, mesh] = counts.graphics_indirect;
        let graphics = [counts.get(Api::Draw), counts.get(Api::DrawIndexed), counts.get(Api::DispatchMesh), draw, indexed, mesh];
        for (total, count) in COMPUTE.iter().zip(recorded).chain(GRAPHICS.iter().zip(graphics)) {
            if count != 0 {
                total.fetch_add(u64::from(count), Relaxed);
            }
        }
        let transfers = [
            counts.get(Api::CopyBuffer) + counts.get(Api::CopyTexture) + counts.get(Api::CopyResource),
            counts.get(Api::ClearRtv) + counts.get(Api::ClearDsv) + counts.get(Api::ClearUav),
            counts.get(Api::Resolve),
        ];
        for (total, count) in TRANSFER.iter().zip(transfers) {
            if count != 0 {
                total.fetch_add(u64::from(count), Relaxed);
            }
        }
    }

    pub fn summary(presents: u64) {
        let [direct, indirect, barrier_calls, barrier_elements] = COMPUTE.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(presents, direct, indirect, barrier_calls, barrier_elements, "engine compute submitted");
        let [draw, indexed, mesh, indirect_draw, indirect_indexed, indirect_mesh] = GRAPHICS.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(presents, draw, indexed, mesh, indirect_draw, indirect_indexed, indirect_mesh, "engine graphics submitted");
        let [draw, indexed, mesh, indirect_draw, indirect_indexed, indirect_mesh] = HANDOFFS.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(presents, draw, indexed, mesh, indirect_draw, indirect_indexed, indirect_mesh, "engine graphics list hand-offs");
        let [copies, clears, resolves] = TRANSFER.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(presents, copies, clears, resolves, "engine transfers submitted");
        let [copies, clears, resolves] = TRANSFER_HANDOFFS.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(presents, copies, clears, resolves, "engine transfer list hand-offs");
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) use submitted::note as note_submission;
#[cfg(feature = "diagnostics")]
pub(crate) use submitted::graphics_handoff;
#[cfg(feature = "diagnostics")]
pub(crate) use submitted::transfer_handoff;
#[cfg(feature = "diagnostics")]
pub use submitted::summary;

/// One buffer dependency from the engine's barrier emitter.
pub struct BufferTransition<'a> {
    /// The PC resource representing the entire buffer named by the engine.
    pub resource: &'a Arc<TrackedResource>,
    pub old: Code,
    pub new: Code,
    pub graphics_context: bool,
}

/// One texture dependency from the engine's barrier emitter.
pub struct TextureTransition<'a> {
    pub resource: &'a Arc<TrackedResource>,
    pub old: Code,
    pub new: Code,
    pub graphics_context: bool,
    pub selector: Selector,
}

/// One group in the engine's flush. The resource groups carry producer
/// generations. Global barriers carry the engine's explicit sync and access.
pub enum BarrierGroup<'a> {
    Global(&'a [D3D12_GLOBAL_BARRIER]),
    Buffer(&'a [BufferTransition<'a>]),
    Texture(&'a [TextureTransition<'a>]),
}

enum NativeGroup<'a> {
    Global(&'a [D3D12_GLOBAL_BARRIER]),
    Buffer(Vec<D3D12_BUFFER_BARRIER>),
    Texture(Vec<D3D12_TEXTURE_BARRIER>),
}

impl NativeGroup<'_> {
    fn descriptor(&self) -> D3D12_BARRIER_GROUP {
        let (kind, count, array) = match self {
            Self::Global(items) => (D3D12_BARRIER_TYPE_GLOBAL, items.len(), D3D12_BARRIER_GROUP_0 { pGlobalBarriers: items.as_ptr() }),
            Self::Buffer(items) => (D3D12_BARRIER_TYPE_BUFFER, items.len(), D3D12_BARRIER_GROUP_0 { pBufferBarriers: items.as_ptr() }),
            Self::Texture(items) => (D3D12_BARRIER_TYPE_TEXTURE, items.len(), D3D12_BARRIER_GROUP_0 { pTextureBarriers: items.as_ptr() }),
        };
        D3D12_BARRIER_GROUP { Type: kind, NumBarriers: count as u32, Anonymous: array }
    }
}

/// Records one Barrier call at the engine's flush point, preserving group and
/// transition order. A selector outside the retained generation is an error.
pub fn record_barriers(
    recorder: &mut Recorder<ListSink>,
    groups: &[BarrierGroup<'_>],
) -> windows::core::Result<()> {
    if groups.is_empty() {
        return Ok(());
    }
    if let [BarrierGroup::Global(items)] = groups {
        if items.is_empty() {
            return Ok(());
        }
        let descriptor = NativeGroup::Global(items).descriptor();
        // SAFETY: this group's array is borrowed for the D3D12 call and a
        // global barrier has no resource owner to retain.
        return unsafe { recorder.engine_commands()?.enhanced_barriers(&[descriptor], false) };
    }
    let mut native = Vec::with_capacity(groups.len());
    for group in groups {
        let barriers = match *group {
            BarrierGroup::Global(items) => NativeGroup::Global(items),
            BarrierGroup::Buffer(items) => NativeGroup::Buffer(items.iter().map(|item| {
                D3D12_BUFFER_BARRIER {
                    SyncBefore: D3D12_BARRIER_SYNC(states::sync(item.old, item.graphics_context, 0) as i32),
                    SyncAfter: D3D12_BARRIER_SYNC(states::sync(item.new, item.graphics_context, 0) as i32),
                    AccessBefore: D3D12_BARRIER_ACCESS(states::access(item.old, 0) as i32),
                    AccessAfter: D3D12_BARRIER_ACCESS(states::access(item.new, 0) as i32),
                    pResource: borrowed(Some(&item.resource.resource)),
                    Offset: 0,
                    Size: u64::MAX,
                }
            }).collect()),
            BarrierGroup::Texture(items) => {
                let mut barriers = Vec::with_capacity(items.len());
                for item in items {
                    append_texture(&mut barriers, item)?;
                }
                NativeGroup::Texture(barriers)
            }
        };
        native.push(barriers);
    }
    let descriptors: Vec<_> = native.iter().map(NativeGroup::descriptor).filter(|group| group.NumBarriers != 0).collect();
    if descriptors.is_empty() {
        return Ok(());
    }
    // SAFETY: arrays and generations are borrowed through the call. The recorder retains every
    // named generation before the list can close and submit.
    unsafe { recorder.engine_commands()?.enhanced_barriers(&descriptors, false)? };
    for group in groups {
        match *group {
            BarrierGroup::Global(_) => {}
            BarrierGroup::Buffer(items) => items.iter().for_each(|item| recorder.retain(item.resource.clone())),
            BarrierGroup::Texture(items) => items.iter().for_each(|item| recorder.retain(item.resource.clone())),
        }
    }
    Ok(())
}

fn append_texture(barriers: &mut Vec<D3D12_TEXTURE_BARRIER>, item: &TextureTransition<'_>) -> windows::core::Result<()> {
    let resource = item.resource;
    let selector = item.selector;
    let (mip, mips, slice, slices, plane, planes) = if selector.whole() {
        (0, resource.mips, 0, resource.slices, 0, resource.planes)
    } else {
        (selector.first_mip(), selector.mips(), selector.first_slice(), selector.slices(), selector.first_plane(), selector.planes())
    };
    if mips == 0 || mip + mips > resource.mips || slices == 0 || slice + slices > resource.slices || plane + planes > resource.planes {
        return Err(windows::core::Error::new(E_INVALIDARG, "engine barrier selector exceeds its texture generation"));
    }
    for plane in plane..plane + planes {
        barriers.push(D3D12_TEXTURE_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC(states::sync(item.old, item.graphics_context, plane) as i32),
            SyncAfter: D3D12_BARRIER_SYNC(states::sync(item.new, item.graphics_context, plane) as i32),
            AccessBefore: D3D12_BARRIER_ACCESS(states::access(item.old, plane) as i32),
            AccessAfter: D3D12_BARRIER_ACCESS(states::access(item.new, plane) as i32),
            LayoutBefore: states::host_layout(item.old, plane),
            LayoutAfter: states::host_layout(item.new, plane),
            pResource: borrowed(Some(&resource.resource)),
            Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE {
                IndexOrFirstMipLevel: u32::from(mip),
                NumMipLevels: u32::from(mips),
                FirstArraySlice: u32::from(slice),
                NumArraySlices: u32::from(slices),
                FirstPlane: u32::from(plane),
                NumPlanes: 1,
            },
            Flags: if states::discard(item.old, item.new) {
                D3D12_TEXTURE_BARRIER_FLAG_DISCARD
            } else {
                D3D12_TEXTURE_BARRIER_FLAG_NONE
            },
        });
    }
    Ok(())
}
