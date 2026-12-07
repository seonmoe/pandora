//! Native DXR recording for decoded builder requests. Geometry ranges
//! come from their current GPU owners. TLAS inputs are translated to a
//! host upload, preserving instance order and pinning the BLAS generation
//! each instance names. GPU-authored instance arrays can be rewritten
//! against a snapshot of the same map without reading the descriptors back
//! to the CPU. Title integration still needs the streamed BLAS provider and
//! command submission ordering.

use super::{BuildDesc, Geometry, PERFORM_UPDATE, dword, qword};
use crate::pandora_engine_alloc::{self as alloc, RtAllocation, RtGeometryLife, RtPool, RtResultLife, RtWriter};
use anyhow::{Context, Result, bail, ensure};
use std::collections::HashMap;
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

const UAV: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
const ALIGN: u64 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BYTE_ALIGNMENT as u64;
const ALLOW_UPDATE: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_UPDATE.0 as u32;
const ALLOW_COMPACTION: u32 = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAG_ALLOW_COMPACTION.0 as u32;

/// One 64-byte instance input, before the builder emits a console node.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Instance {
    pub transform: [f32; 12],
    pub id_and_mask: u32,
    pub contribution_and_flags: u32,
    pub bottom_level: u64,
}

impl Instance {
    pub fn parse(bytes: &[u8]) -> Option<Self> {
        (bytes.len() == 64).then(|| Self {
            transform: std::array::from_fn(|i| f32::from_bits(dword(bytes, i * 4))),
            id_and_mask: dword(bytes, 48),
            contribution_and_flags: dword(bytes, 52),
            bottom_level: qword(bytes, 56),
        })
    }

    fn host(self, blas: u64) -> Result<D3D12_RAYTRACING_INSTANCE_DESC> {
        let flags = self.contribution_and_flags >> 24;
        ensure!(flags <= 0xf && flags & 0xc != 0xc, "unsupported instance flags");
        ensure!(self.transform.iter().all(|v| v.is_finite()), "non-finite instance transform");
        Ok(D3D12_RAYTRACING_INSTANCE_DESC {
            Transform: self.transform, _bitfield1: self.id_and_mask,
            _bitfield2: self.contribution_and_flags, AccelerationStructure: blas,
        })
    }
}

/// Descriptions in title order. Geometry addresses are still console VAs.
pub enum BuildInput<'a> {
    Bottom(&'a [Geometry]),
    Top(&'a [Instance]),
    TopGpu(&'a instances::ValidatedInstances),
}

enum PreparedInput<'a> {
    Bottom(&'a [Geometry]),
    Top(&'a [(Instance, Option<Arc<Structure>>)]),
    TopGpu { buffer: &'a ID3D12Resource, bottom_levels: &'a [Arc<Structure>] },
}

mod instances;
pub use instances::{RewrittenInstances, ValidatedInstances};
#[cfg(test)]
mod visibility;
#[cfg(test)]
pub use visibility::{BoundVisibilityDispatch, GpuVisibilitySubtree, VisibilityInstance, VisibilityScene, VisibilityTriangle};
#[cfg(test)]
pub(crate) mod streamed;
#[cfg(test)]
mod decode;
#[cfg(all(test, feature = "diagnostics"))]
mod generation;
#[cfg(test)]
pub use decode::{DecodedSubtree, SubtreeDecoder};
#[cfg(all(test, feature = "diagnostics"))]
mod topology;
pub(crate) mod engine;
#[cfg(all(test, feature = "diagnostics"))]
pub use crate::dxr::audit::scene::Membership;
#[cfg(all(test, feature = "diagnostics"))]
pub use topology::RecordedVisibilityTop;

#[derive(Debug, PartialEq, Eq)]
enum Shape {
    Bottom(Vec<Geometry>),
    /// GPU-written inputs have no CPU proof of their inactive slots.
    Top { count: u32, inactive: Option<Vec<u32>> },
}

fn update_shape(mut geom: Geometry) -> Geometry {
    // Positions, transform values and AABB contents may change. The
    // caller also guarantees that the retained index topology is unchanged.
    match &mut geom {
        Geometry::Triangles { transform, vertex_buffer, .. } => {
            *transform = u64::from(*transform != 0);
            *vertex_buffer = 0;
        }
        Geometry::Boxes { boxes, .. } => *boxes = 0,
    }
    geom
}

pub(crate) struct ConvertedBuffer {
    pub(crate) resource: ID3D12Resource,
    record_slot: Arc<crate::recording_slots::ObjectSlot>,
    _placement: RtAllocation,
    bytes: u64,
}

#[derive(Clone, Copy)]
struct ConversionTarget<'a> {
    pool: &'a RtPool,
    writer: &'a Arc<RtWriter>,
}

enum Conversion {
    Index,
    Position,
}

impl ConvertedBuffer {
    fn new(device: &ID3D12Device5, target: ConversionTarget<'_>, bytes: u64, _kind: Conversion) -> Result<Arc<Self>> {
        let placement = alloc::rt_buffer(target.pool, device, bytes, target.writer, false)
            .context("allocating a converted geometry range")?;
        let resource = placement.block.value.resource.clone();
        #[cfg(feature = "diagnostics")]
        let placement = {
            use crate::procmem::pandora_owners::RtPayload;
            let mut placement = placement;
            placement.note_rt_payload(match _kind { Conversion::Index => RtPayload::Index, Conversion::Position => RtPayload::Position }, bytes);
            placement
        };
        let record_slot = crate::recording_slots::ObjectSlot::for_object(&resource);
        Ok(Arc::new(Self { resource, record_slot, _placement: placement, bytes }))
    }

    fn offset(&self) -> u64 { self._placement.offset }

    fn address(&self) -> u64 { self._placement.block.value.gpu + self.offset() }

    /// # Safety
    /// The open list owns the backing's writer and retains this slice.
    unsafe fn publish(&self, list: &ID3D12GraphicsCommandList7) {
        use std::mem::ManuallyDrop;
        let mut barrier = D3D12_BUFFER_BARRIER {
            SyncBefore: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
            SyncAfter: D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_BUILD_RAYTRACING_ACCELERATION_STRUCTURE
                | D3D12_BARRIER_SYNC_COPY,
            AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS
                | D3D12_BARRIER_ACCESS_COPY_SOURCE,
            pResource: ManuallyDrop::new(Some(self.resource.clone())),
            Offset: 0,
            Size: u64::MAX,
        };
        let group = D3D12_BARRIER_GROUP {
            Type: D3D12_BARRIER_TYPE_BUFFER, NumBarriers: 1,
            Anonymous: D3D12_BARRIER_GROUP_0 { pBufferBarriers: &barrier },
        };
        // SAFETY: the barrier's resource and the group are live through
        // recording. One writer and non-overlapping slices permit SRV and
        // UAV access to the shared buffer without a legacy state transition.
        unsafe {
            gpu_barriers!(list, Barrier, &[group]);
            ManuallyDrop::drop(&mut barrier.pResource);
        }
    }
}

pub struct Structure {
    buffer: ID3D12Resource,
    record_slot: Arc<crate::recording_slots::ObjectSlot>,
    _placement: RtAllocation,
    size: u64,
    shape: Arc<Shape>,
    flags: u32,
    bottom_levels: Vec<Arc<Structure>>,
    #[cfg(test)]
    visibility: Option<visibility::Payload>,
}

impl Structure {
    pub fn address(&self) -> u64 { self._placement.block.value.gpu + self._placement.offset }
}

/// Keep with the recording through its completion fence.
pub struct Recorded {
    _buffers: Vec<ID3D12Resource>,
    _instances: Option<crate::pandora_engine_alloc::Staging>,
    _geometry: Option<Arc<engine::ConvertedGeometry>>,
    _structures: Vec<Arc<Structure>>,
    pub compacted_size: Option<CompactedSize>,
    postbuild_output: Option<CompactedOutput>,
}

/// A build whose allocations and input validation have finished. Keep the
/// geometry array alive until the runtime copies the command description.
struct PreparedBuild {
    args: D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC,
    _geometries: Vec<D3D12_RAYTRACING_GEOMETRY_DESC>,
    buffers: Vec<ID3D12Resource>,
    instances: Option<crate::pandora_engine_alloc::Staging>,
    source: Option<Arc<Structure>>,
    result: Arc<Structure>,
    key: StructureKey,
    post: Option<PostbuildSlot>,
}

impl PreparedBuild {
    /// # Safety
    /// The caller orders this build with producers and retains the returned
    /// resources through the completion fence.
    unsafe fn record(mut self, list: &ID3D12GraphicsCommandList4) -> Recorded {
        let post_desc = self.post.as_ref().map(|slot| D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_DESC {
            DestBuffer: gpu(&slot.output.resource) + slot.output.offset,
            InfoType: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE,
        });
        gpu_as!(list, {
            let update = self.args.Inputs.Flags.0 & PERFORM_UPDATE as i32 != 0;
            match (self.args.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL, update) {
                (true, false) => "TLAS build",
                (true, true) => "TLAS refit",
                (false, false) => "BLAS build",
                (false, true) => "BLAS refit",
            }
        }, if self.args.Inputs.Type == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL {
            self.args.Inputs.NumDescs
        } else { 0 });
        // SAFETY: all inputs and outputs are resident, aligned and retained.
        unsafe {
            list.BuildRaytracingAccelerationStructure(&self.args, Some(post_desc.as_slice()));
            gpu_mark!(list, Ours, "AS publication barriers");
            visible(list, &self.result.buffer);
        }
        let (compacted_size, postbuild_output) = if let Some(slot) = self.post {
            if slot.standalone {
                // SAFETY: this standalone result is the only writer to the buffer.
                unsafe { copy_compacted_sizes(list, &slot.output.resource, &slot.readback, 8) };
            }
            self.buffers.push(slot.readback.clone());
            let size = CompactedSize { key: self.key, source: Arc::clone(&self.result),
                readback: slot.readback, offset: slot.output.offset };
            (Some(size), Some(slot.output))
        } else {
            (None, None)
        };
        gpu_mark!(list);
        Recorded { _buffers: self.buffers, _instances: self.instances, _geometry: None,
            _structures: self.source.into_iter().chain([self.result]).collect(),
            compacted_size, postbuild_output }
    }
}

pub struct CompactedSize {
    key: StructureKey,
    source: Arc<Structure>,
    readback: ID3D12Resource,
    offset: u64,
}

#[derive(Clone)]
pub(crate) struct CompactedOutput {
    pub(crate) resource: ID3D12Resource,
    pub(crate) offset: u64,
}

struct PostbuildSlot {
    output: CompactedOutput,
    readback: ID3D12Resource,
    standalone: bool,
}

/// The SDK batch writes compacted sizes to slots of one output. Preserve
/// that layout on the host and move the used prefix after the last build.
struct PostbuildBatch {
    output: ID3D12Resource,
    readback: ID3D12Resource,
    capacity: u64,
    used: std::cell::Cell<u64>,
}

impl PostbuildBatch {
    fn new(device: &ID3D12Device5, count: usize) -> Result<Self> {
        let capacity = count as u64 * 8;
        Ok(Self {
            output: buffer(device, capacity, D3D12_HEAP_TYPE_DEFAULT, UAV)?,
            readback: buffer(device, capacity, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?,
            capacity,
            used: std::cell::Cell::new(0),
        })
    }

    fn slot(&self, standalone: bool) -> Result<PostbuildSlot> {
        let offset = self.used.get();
        ensure!(offset < self.capacity, "native AS batch compacted-size capacity");
        self.used.set(offset + 8);
        Ok(PostbuildSlot {
            output: CompactedOutput { resource: self.output.clone(), offset },
            readback: self.readback.clone(), standalone,
        })
    }
}

unsafe fn copy_compacted_sizes(list: &ID3D12GraphicsCommandList4, output: &ID3D12Resource,
    readback: &ID3D12Resource, bytes: u64,
) {
    gpu_mark!(list, Ours, "AS compacted size readback");
    // SAFETY: the transition orders all writes from the build commands.
    // Both resources belong to this list through its retirement fence.
    unsafe {
        gpu_barriers!(list, ResourceBarrier, &[crate::host::transition(output, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        gpu_command!(list, Copy, CopyBufferRegion(readback, 0, output, 0, bytes));
    }
    gpu_mark!(list);
}

#[derive(Clone, Copy, Eq, Hash, PartialEq)]
struct StructureKey {
    console: u64,
    subtree: Option<u32>,
}

impl CompactedSize {
    /// # Safety
    /// The fence for the list which wrote this object must be complete.
    pub unsafe fn bytes(&self) -> Result<u64> {
        let mut mapped = std::ptr::null_mut();
        let offset = self.offset as usize;
        let range = D3D12_RANGE { Begin: offset, End: offset + 8 };
        // SAFETY: the slot is inside this readback buffer and the caller waited.
        unsafe {
            self.readback.Map(0, Some(&range), Some(&mut mapped))?;
            let size = mapped.cast::<u8>().add(offset).cast::<u64>().read_unaligned();
            self.readback.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            ensure!(size != 0 && size <= self.source.size, "invalid DXR compacted size");
            Ok(size)
        }
    }
}

/// Queue-owned map of recorded structures. Hold an acquired generation
/// through any dispatch which binds it. Cross-queue consumers must wait
/// for the producer.
pub struct Builder {
    device: ID3D12Device5,
    structures: HashMap<StructureKey, Arc<Structure>>,
    instance_rewrite: Option<Arc<instances::Rewrite>>,
    #[cfg(test)]
    visibility_check: Option<Arc<visibility::CheckPipeline>>,
    scratch: Option<Arc<MutexScratch>>,
    postbuild: Option<PostbuildBatch>,
    writer: Arc<RtWriter>,
    #[cfg(test)]
    results: RtPool,
    #[cfg(test)]
    converted: RtPool,
    #[cfg(test)]
    instance_uploads: crate::pandora_engine_alloc::Pool<crate::pandora_engine_alloc::Buffer>,
    #[cfg(all(test, feature = "diagnostics"))]
    visibility_instances: Option<Arc<topology::Rewrite>>,
}

#[derive(Default)]
struct MutexScratch(std::sync::Mutex<Option<ScratchBlock>>);

struct ScratchBlock {
    capacity: u64,
    used: u64,
    buffer: ID3D12Resource,
}

impl MutexScratch {
    /// Begin the SDK batch after recording its UAV dependency. Scratch
    /// from any earlier batch on the same list can now be reused.
    fn begin_batch(&self) {
        if let Some(block) = self.0.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
            block.used = 0;
        }
    }

    fn acquire(&self, device: &ID3D12Device5, bytes: u64) -> Result<(ID3D12Resource, u64)> {
        let bytes = bytes.next_multiple_of(ALIGN);
        let mut current = self.0.lock().unwrap_or_else(|e| e.into_inner());
        if current.as_ref().is_none_or(|block| block.capacity - block.used < bytes) {
            let capacity = bytes.max(crate::pandora_engine_alloc::LOCAL_BYTES);
            let buffer = buffer(device, capacity, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
            #[cfg(feature = "diagnostics")]
            crate::procmem::pandora_owners::buffer(&buffer, crate::procmem::pandora_owners::GpuOwner::NativeRtScratch, capacity);
            *current = Some(ScratchBlock { capacity, used: 0, buffer });
        }
        let block = current.as_mut().expect("a scratch block was acquired");
        let offset = block.used;
        block.used += bytes;
        Ok((block.buffer.clone(), offset))
    }
}

impl Builder {
    pub fn new(device: &ID3D12Device) -> Result<Self> {
        let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS5::default();
        // SAFETY: the feature record has the exact size requested by OPTIONS5.
        unsafe {
            device.CheckFeatureSupport(
                D3D12_FEATURE_D3D12_OPTIONS5, (&mut options as *mut D3D12_FEATURE_DATA_D3D12_OPTIONS5).cast(),
                size_of_val(&options) as u32,
            )?;
        }
        ensure!(options.RaytracingTier.0 >= D3D12_RAYTRACING_TIER_1_1.0, "DXR tier 1.1 unavailable");
        Ok(Self { device: device.cast()?, structures: HashMap::new(), instance_rewrite: None,
            #[cfg(test)] visibility_check: None,
            scratch: None,
            postbuild: None,
            writer: Arc::default(),
            #[cfg(test)]
            results: RtPool::new(alloc::RT_BLOCK_BYTES),
            #[cfg(test)]
            converted: RtPool::new(alloc::RT_BLOCK_BYTES),
            #[cfg(test)]
            instance_uploads: crate::pandora_engine_alloc::Pool::new(crate::pandora_engine_alloc::UPLOAD_BYTES),
            #[cfg(all(test, feature = "diagnostics"))]
            visibility_instances: None })
    }

    pub fn get(&self, console: u64) -> Option<Arc<Structure>> {
        self.structures.get(&StructureKey { console, subtree: None }).cloned()
    }

    pub fn forget(&mut self, console: u64) {
        self.structures.retain(|key, _| key.console != console);
    }

    fn conversion(&self, _life: RtGeometryLife) -> ConversionTarget<'_> {
        #[cfg(not(test))]
        let pool = _life.pool();
        #[cfg(test)]
        let pool = &self.converted;
        ConversionTarget { pool, writer: &self.writer }
    }

    fn result_buffer(&self, bytes: u64, _life: RtResultLife) -> Result<RtAllocation> {
        #[cfg(not(test))]
        let pool = _life.pool();
        #[cfg(test)]
        let pool = &self.results;
        let placement = alloc::rt_buffer(pool, &self.device, bytes, &self.writer, true)
            .context("allocating a native AS result range")?;
        #[cfg(feature = "diagnostics")]
        let placement = {
            use crate::procmem::pandora_owners::RtPayload;
            let mut placement = placement;
            placement.note_rt_payload(if matches!(_life, RtResultLife::Top) { RtPayload::Tlas } else { RtPayload::Blas }, bytes);
            placement
        };
        Ok(placement)
    }

    fn stage_upload(&self, bytes: u64) -> Result<crate::pandora_engine_alloc::Staging> {
        use crate::pandora_engine_alloc::Staging;
        #[cfg(not(test))]
        let upload = Staging::new(&self.device, bytes, 16)?;
        #[cfg(test)]
        let upload = Staging::in_pool(&self.instance_uploads, &self.device, bytes, 16)?;
        Ok(upload)
    }

    fn stage_instances(&self, instances: &[D3D12_RAYTRACING_INSTANCE_DESC]) -> Result<crate::pandora_engine_alloc::Staging> {
        let bytes = size_of_val(instances);
        let mut upload = self.stage_upload(bytes as u64)?;
        #[cfg(feature = "diagnostics")]
        upload.note_payload(crate::procmem::pandora_owners::RtPayload::Instances);
        // SAFETY: the live upload owns a disjoint span of this length.
        // All instance descriptor fields were written by Instance::host.
        unsafe {
            std::ptr::copy_nonoverlapping(instances.as_ptr().cast(), upload.bytes_mut().as_mut_ptr(), bytes);
        }
        Ok(upload)
    }

    /// Records a build or out-of-place update. On failure the map is intact.
    ///
    /// # Safety
    /// Use an open DIRECT or COMPUTE list on this device. The owner orders
    /// submissions and supplies resident geometry buffers in a readable
    /// state, with valid contents and index topology. An update must keep
    /// the original index contents. Keep the recording through the fence.
    pub unsafe fn build(
        &mut self, list: &ID3D12GraphicsCommandList4, desc: BuildDesc, input: BuildInput<'_>,
        resolve: impl FnMut(u64, u64) -> Option<(ID3D12Resource, u64)>, ask_size: bool,
    ) -> Result<Recorded> {
        let resolved;
        let input = match input {
            BuildInput::Bottom(geometry) => PreparedInput::Bottom(geometry),
            BuildInput::Top(instances) => {
                resolved = instances.iter().copied().map(|instance| {
                    let blas = self.get(instance.bottom_level).context("instance BLAS has no native generation")?;
                    Ok((instance, Some(blas)))
                }).collect::<Result<Vec<_>>>()?;
                PreparedInput::Top(&resolved)
            }
            BuildInput::TopGpu(instances) => {
                ensure!(desc.inputs == instances.inputs, "TLAS instance input changed");
                ensure!(instances.device == self.device, "TLAS instances are on another device");
                PreparedInput::TopGpu { buffer: &instances.buffer, bottom_levels: &instances.bottom_levels }
            }
        };
        // SAFETY: this method forwards the recording contract unchanged.
        unsafe { self.build_with_payload(list, desc, input, resolve, ask_size, #[cfg(test)] None) }
    }

    unsafe fn build_with_payload(
        &mut self, list: &ID3D12GraphicsCommandList4, desc: BuildDesc, input: PreparedInput<'_>,
        mut resolve: impl FnMut(u64, u64) -> Option<(ID3D12Resource, u64)>, ask_size: bool,
        #[cfg(test)] visibility: Option<visibility::Payload>,
    ) -> Result<Recorded> {
        let prepared = self.prepare_build(desc, input, |_, address, bytes| resolve(address, bytes), ask_size, #[cfg(test)] visibility)?;
        // SAFETY: the caller supplies the ordering and lives of the inputs.
        Ok(unsafe { self.record_prepared(list, prepared) })
    }

    unsafe fn record_prepared(&mut self, list: &ID3D12GraphicsCommandList4, prepared: PreparedBuild) -> Recorded {
        let (key, result) = (prepared.key, Arc::clone(&prepared.result));
        // SAFETY: the caller supplies the ordering and lives of the inputs.
        let recorded = unsafe { prepared.record(list) };
        self.forget(key.console);
        self.structures.insert(key, result);
        recorded
    }

    fn prepare_build(
        &self, desc: BuildDesc, input: PreparedInput<'_>,
        mut resolve: impl FnMut(usize, u64, u64) -> Option<(ID3D12Resource, u64)>, ask_size: bool,
        #[cfg(test)] visibility: Option<visibility::Payload>,
    ) -> Result<PreparedBuild> {
        let update = desc.inputs.flags & PERFORM_UPDATE != 0;
        let mut flags = desc.inputs.flags & !PERFORM_UPDATE;
        ensure!(desc.dest != 0 && desc.dest.is_multiple_of(ALIGN), "unaligned console AS destination");
        ensure!(flags & !0x1f == 0 && flags & 0xc != 0xc, "unsupported AS build flags");
        ensure!(!ask_size || flags & ALLOW_COMPACTION != 0, "compaction was not allowed");
        #[cfg(not(test))]
        let subtree = None;
        #[cfg(test)]
        let subtree = match &visibility {
            Some(visibility::Payload::Leaves { subtree, .. }) => *subtree,
            _ => None,
        };
        let key = StructureKey { console: desc.dest, subtree };
        let mut buffers = Vec::new();
        let mut instance_upload = None;
        let mut bottom_levels = Vec::new();
        let mut host_geometries = Vec::new();
        let (shape, layout, kind) = match input {
            PreparedInput::Bottom(geometry) => {
                ensure!(!desc.inputs.top && geometry.len() == desc.inputs.count as usize, "BLAS description count");
                for (slot, &g) in geometry.iter().enumerate() {
                    let mut address = |title: u64, len, align| {
                        ensure!(title != 0 && title.checked_add(len).is_some(), "invalid geometry address");
                        let (buffer, offset) = resolve(slot, title, len)
                            .with_context(|| format!("geometry {slot} range {title:#x}+{len:#x} has no current GPU owner"))?;
                        // SAFETY: the resolver returned a live resource.
                        let info = unsafe { buffer.GetDesc() };
                        ensure!(info.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER
                            && offset.checked_add(len).is_some_and(|end| end <= info.Width),
                            "geometry range is outside its host buffer");
                        let va = gpu(&buffer).checked_add(offset).context("geometry GPU address overflow")?;
                        ensure!(va != 0 && va.is_multiple_of(align), "unaligned host geometry address");
                        buffers.push(buffer);
                        Ok(va)
                    };
                    host_geometries.push(host_geometry(g, &mut address)?);
                }
                (Shape::Bottom(geometry.iter().copied().map(update_shape).collect()),
                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { pGeometryDescs: host_geometries.as_ptr() },
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL)
            }
            PreparedInput::Top(instances) => {
                ensure!(desc.inputs.top && instances.len() == desc.inputs.count as usize, "TLAS instance count");
                let mut host_instances = Vec::with_capacity(instances.len());
                let mut inactive = Vec::new();
                for (slot, (instance, blas)) in instances.iter().enumerate() {
                    let address = if let Some(blas) = blas {
                        ensure!(matches!(&*blas.shape, Shape::Bottom(_)), "instance address names a TLAS");
                        bottom_levels.push(Arc::clone(blas));
                        blas.address()
                    } else {
                        ensure!(instance.bottom_level == 0, "active instance has no BLAS generation");
                        inactive.push(slot as u32);
                        0
                    };
                    host_instances.push(instance.host(address)?);
                }
                let va = if host_instances.is_empty() { 0 } else {
                    let upload = self.stage_instances(&host_instances)?;
                    let va = upload.address();
                    instance_upload = Some(upload);
                    va
                };
                (Shape::Top { count: desc.inputs.count, inactive: Some(inactive) },
                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: va },
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL)
            }
            PreparedInput::TopGpu { buffer, bottom_levels: sources } => {
                ensure!(desc.inputs.top, "GPU instance buffer requires a TLAS build");
                ensure!(!update, "GPU TLAS refit requires matching active instance slots");
                buffers.push(buffer.clone());
                bottom_levels.extend(sources.iter().cloned());
                (Shape::Top { count: desc.inputs.count, inactive: None },
                    D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS_0 { InstanceDescs: gpu(buffer) },
                    D3D12_RAYTRACING_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL)
            }
        };
        let source = if update {
            let src = self.structures.get(&StructureKey { console: desc.source, subtree }).cloned()
                .context("update source has no native generation")?;
            ensure!(src.flags & ALLOW_UPDATE != 0 && (flags | ALLOW_UPDATE) == src.flags
                && *src.shape == shape, "incompatible AS update");
            flags = src.flags;
            Some(src)
        } else {
            ensure!(desc.source == 0, "a build has an update source");
            None
        };
        let mut inputs = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS {
            Type: kind, Flags: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_BUILD_FLAGS(flags as i32),
            NumDescs: desc.inputs.count, DescsLayout: D3D12_ELEMENTS_LAYOUT_ARRAY, Anonymous: layout,
        };
        let mut info = D3D12_RAYTRACING_ACCELERATION_STRUCTURE_PREBUILD_INFO::default();
        // SAFETY: the CPU geometry array or uploaded instances are alive.
        unsafe { self.device.GetRaytracingAccelerationStructurePrebuildInfo(&inputs, &mut info) };
        let size = info.ResultDataMaxSizeInBytes;
        ensure!(size != 0, "host rejected the AS prebuild inputs");
        let life = if desc.inputs.top { RtResultLife::Top }
            else if flags & ALLOW_COMPACTION != 0 { RtResultLife::Precompact }
            else if flags & ALLOW_UPDATE != 0 { RtResultLife::Refit }
            else { RtResultLife::Build };
        let placement = self.result_buffer(size, life)?;
        let result_buffer = placement.block.value.resource.clone();
        let scratch_bytes = if update { info.UpdateScratchDataSizeInBytes } else { info.ScratchDataSizeInBytes };
        let scratch_bytes = scratch_bytes.max(ALIGN);
        let (scratch, scratch_offset) = if let Some(pool) = &self.scratch {
            pool.acquire(&self.device, scratch_bytes)?
        } else {
            (buffer(&self.device, scratch_bytes, D3D12_HEAP_TYPE_DEFAULT, UAV)?, 0)
        };
        let post = ask_size.then(|| match &self.postbuild {
            Some(batch) => batch.slot(false),
            None => PostbuildBatch::new(&self.device, 1)?.slot(true),
        }).transpose()?;
        if update {
            inputs.Flags.0 |= PERFORM_UPDATE as i32;
        }
        let args = D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC {
            DestAccelerationStructureData: placement.block.value.gpu + placement.offset, Inputs: inputs,
            SourceAccelerationStructureData: source.as_ref().map_or(0, |src| src.address()),
            ScratchAccelerationStructureData: gpu(&scratch) + scratch_offset,
        };
        let result = Arc::new(Structure {
            record_slot: crate::recording_slots::ObjectSlot::for_object(&result_buffer),
            buffer: result_buffer, _placement: placement, size, flags, shape: Arc::new(shape), bottom_levels,
            #[cfg(test)] visibility,
        });
        buffers.push(scratch);
        Ok(PreparedBuild { args, _geometries: host_geometries, buffers, instances: instance_upload, source, result, key, post })
    }

    /// # Safety
    /// Use the same queue and lifetime contract as for a build. The fence
    /// for the list that produced the size must have completed.
    pub unsafe fn compact(
        &mut self, list: &ID3D12GraphicsCommandList4, dest: u64, size: &CompactedSize,
    ) -> Result<Recorded> {
        ensure!(dest != 0 && dest.is_multiple_of(ALIGN), "unaligned console AS destination");
        ensure!(self.structures.get(&size.key).is_some_and(|entry| Arc::ptr_eq(entry, &size.source)),
            "compacted size names an obsolete AS generation");
        // SAFETY: the caller proved completion of the query list.
        let bytes = unsafe { size.bytes()? };
        // SAFETY: the source has ALLOW_COMPACTION and the size is fenced.
        unsafe { self.compact_to(list, dest, &size.source, bytes, size.key.subtree) }
    }

    unsafe fn compact_to(&mut self, list: &ID3D12GraphicsCommandList4, dest: u64, source: &Arc<Structure>,
        bytes: u64, subtree: Option<u32>,
    ) -> Result<Recorded> {
        let life = if matches!(*source.shape, Shape::Top { .. }) { RtResultLife::Top } else { RtResultLife::Compact };
        let placement = self.result_buffer(bytes, life)?;
        let compact = placement.block.value.resource.clone();
        gpu_as!(list, "AS compaction", 0);
        // SAFETY: fresh AS destination of the queried size, an original AS
        // built with ALLOW_COMPACTION, and an ordered, open list.
        unsafe {
            list.CopyRaytracingAccelerationStructure(
                placement.block.value.gpu + placement.offset, source.address(), D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT,
            );
            gpu_mark!(list, Ours, "AS publication barriers");
            visible(list, &compact);
        }
        gpu_mark!(list);
        let result = Arc::new(Structure {
            record_slot: crate::recording_slots::ObjectSlot::for_object(&compact),
            buffer: compact, _placement: placement, size: bytes, shape: Arc::clone(&source.shape),
            flags: source.flags, bottom_levels: source.bottom_levels.clone(),
            #[cfg(test)]
            visibility: source.visibility.clone(),
        });
        self.forget(dest);
        self.structures.insert(StructureKey { console: dest, subtree }, Arc::clone(&result));
        Ok(Recorded { _buffers: Vec::new(), _instances: None, _geometry: None, _structures: vec![Arc::clone(source), result],
            compacted_size: None, postbuild_output: None })
    }
}

fn host_geometry(g: Geometry, address: &mut impl FnMut(u64, u64, u64) -> Result<u64>) -> Result<D3D12_RAYTRACING_GEOMETRY_DESC> {
    let range = |count: u64, stride: u64, width: u64| {
        ensure!(count != 0 && stride >= width, "empty or overlapping geometry records");
        (count - 1).checked_mul(stride).and_then(|last| last.checked_add(width)).context("geometry size overflow")
    };
    let (flags, kind, data) = match g {
        Geometry::Triangles { flags, transform, index_format, vertex_format, indices, vertices,
            index_buffer, vertex_buffer, vertex_stride } => {
            let (width, align) = vertex_layout(DXGI_FORMAT(vertex_format as i32)).context("unsupported DXR vertex format")?;
            ensure!(vertex_stride <= u64::from(u32::MAX) && vertex_stride.is_multiple_of(align)
                && (vertex_format != DXGI_FORMAT_R10G10B10A2_UNORM.0 as u32 || vertex_stride == 4),
                "unsupported vertex stride");
            let index = match (DXGI_FORMAT(index_format as i32), indices, index_buffer) {
                (DXGI_FORMAT_UNKNOWN, 0, 0) if vertices.is_multiple_of(3) => 0,
                (DXGI_FORMAT_R16_UINT, n, p) if n != 0 && n.is_multiple_of(3) => address(p, u64::from(n) * 2, 2)?,
                (DXGI_FORMAT_R32_UINT, n, p) if n != 0 && n.is_multiple_of(3) => address(p, u64::from(n) * 4, 4)?,
                _ => bail!("invalid DXR indices (format {index_format}, index count {indices}, vertex count {vertices}, buffer present {})",
                    index_buffer != 0),
            };
            let geometry = D3D12_RAYTRACING_GEOMETRY_TRIANGLES_DESC {
                Transform3x4: if transform == 0 { 0 } else { address(transform, 48, 16)? },
                IndexFormat: DXGI_FORMAT(index_format as i32), VertexFormat: DXGI_FORMAT(vertex_format as i32),
                IndexCount: indices, VertexCount: vertices, IndexBuffer: index,
                VertexBuffer: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: address(vertex_buffer, range(u64::from(vertices), vertex_stride, width)?, align)?,
                    StrideInBytes: vertex_stride,
                },
            };
            (flags, D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, D3D12_RAYTRACING_GEOMETRY_DESC_0 { Triangles: geometry })
        }
        Geometry::Boxes { flags, count, boxes, stride } => {
            ensure!(stride.is_multiple_of(8), "unaligned AABB stride");
            let geometry = D3D12_RAYTRACING_GEOMETRY_AABBS_DESC {
                AABBCount: count, AABBs: D3D12_GPU_VIRTUAL_ADDRESS_AND_STRIDE {
                    StartAddress: address(boxes, range(count, stride, 24)?, 8)?, StrideInBytes: stride,
                },
            };
            (flags, D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS,
                D3D12_RAYTRACING_GEOMETRY_DESC_0 { AABBs: geometry })
        }
    };
    ensure!(flags & !3 == 0, "unsupported DXR geometry flags");
    Ok(D3D12_RAYTRACING_GEOMETRY_DESC { Type: kind, Flags: D3D12_RAYTRACING_GEOMETRY_FLAGS(flags as i32), Anonymous: data })
}

fn vertex_layout(format: DXGI_FORMAT) -> Option<(u64, u64)> {
    Some(match format {
        DXGI_FORMAT_R32G32B32_FLOAT => (12, 4),
        DXGI_FORMAT_R32G32_FLOAT => (8, 4),
        DXGI_FORMAT_R16G16B16A16_FLOAT | DXGI_FORMAT_R16G16B16A16_SNORM | DXGI_FORMAT_R16G16B16A16_UNORM => (6, 2),
        DXGI_FORMAT_R16G16_FLOAT | DXGI_FORMAT_R16G16_SNORM | DXGI_FORMAT_R16G16_UNORM => (4, 2),
        DXGI_FORMAT_R10G10B10A2_UNORM => (4, 4),
        DXGI_FORMAT_R8G8B8A8_UNORM | DXGI_FORMAT_R8G8B8A8_SNORM => (3, 1),
        DXGI_FORMAT_R8G8_UNORM | DXGI_FORMAT_R8G8_SNORM => (2, 1),
        _ => return None,
    })
}

fn gpu(buffer: &ID3D12Resource) -> u64 {
    // SAFETY: each caller holds a buffer resource.
    unsafe { buffer.GetGPUVirtualAddress() }
}

fn buffer_desc(bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: bytes, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 }, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags, ..Default::default()
    }
}

pub(super) fn buffer(device: &ID3D12Device5, bytes: u64, heap: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES) -> Result<ID3D12Resource> {
    let mut resource = None;
    let flags = if state == UAV {
        D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS
    } else {
        D3D12_RESOURCE_FLAG_NONE
    };
    // SAFETY: a committed row-major buffer and an initial state legal for
    // this heap type. The driver validates the request.
    unsafe {
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: heap, CreationNodeMask: 1, VisibleNodeMask: 1, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &buffer_desc(bytes, flags), state, None, &mut resource,
        ).with_context(|| format!("creating a {bytes}-byte DXR buffer in state {:#x}", state.0))?;
    }
    resource.context("D3D12 did not return an AS buffer")
}

pub(super) fn upload<T: Copy>(device: &ID3D12Device5, data: &[T]) -> Result<ID3D12Resource> {
    let bytes = size_of_val(data);
    let upload = buffer(device, bytes as u64, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ)?;
    let mut mapped = std::ptr::null_mut();
    // SAFETY: the upload buffer was created for these Copy structs and the
    // mapping is CPU owned until it is attached to the list.
    unsafe {
        upload.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }), Some(&mut mapped))?;
        std::ptr::copy_nonoverlapping(data.as_ptr(), mapped.cast(), data.len());
        upload.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: bytes }));
    }
    Ok(upload)
}

unsafe fn visible(list: &ID3D12GraphicsCommandList4, buffer: &ID3D12Resource) {
    // SAFETY: this barrier borrows the live buffer and the list is open.
    unsafe { gpu_barriers!(list, ResourceBarrier, &[crate::pandora_native_rec::uav_barrier(Some(buffer))]) };
}

#[cfg(test)]
mod tests;
