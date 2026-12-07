//! Native scene preparation for the compact visibility walk. Decoded
//! triangles stay in the original node-test order. The procedural AABB and
//! the shader's triangle record are produced together so PrimitiveIndex
//! always selects the same triangle, including after native compaction.

use super::*;
use crate::pandora_native_heap::{BufferKind, BufferWindow, IdentityRead, SlotView, TableAlloc};
use crate::pandora_native_rec::{ResourceId, TrackedResource};
use std::collections::{BTreeMap, BTreeSet};
use victory_shader::emit::{VISIBILITY_INSTANCE_BYTES, VISIBILITY_LEAF_BYTES};

pub type VisibilityTriangle = [[f32; 3]; 3];

#[derive(Clone, Copy)]
pub struct VisibilityInstance {
    pub instance: Instance,
    /// The console node pointer where this instance enters its BLAS.
    pub subtree: Option<u32>,
    /// Sign-extended facing field used by the source traversal.
    pub cull: i32,
    /// Relative source TLAS node word, including its kind bits.
    pub source_pointer: u32,
    /// Original instance words at offsets 48 and 52.
    pub source_words: [u32; 2],
}

#[derive(Clone)]
pub(super) enum Payload {
    Leaves { subtree: Option<u32>, triangles: LeafData },
    Metadata {
        buffer: ID3D12Resource,
        offset: u64,
        words: u32,
        dependencies: Arc<[(StructureKey, Arc<Structure>)]>,
        checks: Arc<[ID3D12Resource]>,
    },
}

#[derive(Clone)]
pub(super) enum LeafData {
    Upload(Arc<[u32]>),
    Device { buffer: ID3D12Resource, offset: u64, bytes: u64, check: Option<ID3D12Resource> },
}

/// A producer-written subtree. The AABBs and triangle records have the
/// same primitive indices and are immutable for this generation.
pub struct GpuVisibilitySubtree<'a> {
    pub root: u32,
    pub count: u32,
    pub aabbs: &'a ID3D12Resource,
    pub aabb_offset: u64,
    pub triangles: &'a ID3D12Resource,
    pub triangle_offset: u64,
    pub triangle_bytes: u64,
}

/// A TLAS and leaf metadata from one build. Keep the scene through the
/// dispatch fence, including any earlier or later scene bound beside it.
pub struct VisibilityScene {
    generation: Arc<Structure>,
}

impl VisibilityScene {
    pub fn address(&self) -> u64 { self.generation.address() }

    /// Installs both views in one immutable range of the dispatch's native
    /// heap. The range owns the TLAS, its BLAS dependencies and the leaf
    /// buffer even after newer console address mappings are published.
    /// Retain the range until the last dispatch that names it completes.
    pub fn bind(&self, heap: &IdentityRead) -> Result<TableAlloc> {
        let Some(Payload::Metadata { checks, .. }) = &self.generation.visibility else {
            bail!("visibility scene has no leaf metadata");
        };
        ensure!(checks.is_empty(), "GPU-decoded visibility scene requires a dispatch predicate");
        self.bind_views(heap)
    }

    fn bind_views(&self, heap: &IdentityRead) -> Result<TableAlloc> {
        let Some(Payload::Metadata { buffer, offset, words, .. }) = &self.generation.visibility else {
            bail!("visibility scene has no leaf metadata");
        };
        let mut device = None::<ID3D12Device>;
        // SAFETY: the live TLAS resource and the device pointer outlive the query.
        unsafe { self.generation.buffer.GetDevice(&mut device)? };
        ensure!(device.as_ref() == Some(heap.device()), "visibility heap is on another device");
        let tlas = TrackedResource::buffer(ResourceId::next(), 1, self.generation.buffer.clone())
            .retain_owner(self.generation.clone());
        let metadata = TrackedResource::buffer(ResourceId::next(), 1, buffer.clone());
        let bytes = u64::from(*words) * 4;
        let window = BufferWindow { offset: *offset, bytes, backing_bytes: offset + bytes,
            address: 0, stride: 0, kind: BufferKind::Raw };
        let metadata = SlotView::buffer(&metadata, &window, false)
            .map_err(|error| anyhow::anyhow!("invalid visibility leaf metadata: {error:?}"))?;
        heap.make_persistent_snapshot(&[SlotView::acceleration_structure(&tlas, self.generation.address()), metadata])
            .context("no native heap slots for the visibility scene")
    }

    /// Writes the paired descriptors to the requested heap slots.
    ///
    /// # Safety
    /// Both handles must belong to this AS's device, be distinct and be
    /// available for writes. The caller must keep both slots and this scene
    /// alive until all consuming command lists complete.
    pub unsafe fn write_descriptors(
        &self, device: &ID3D12Device, scene: D3D12_CPU_DESCRIPTOR_HANDLE, metadata: D3D12_CPU_DESCRIPTOR_HANDLE,
    ) -> Result<()> {
        let Some(Payload::Metadata { buffer, offset, words, checks, .. }) = &self.generation.visibility else {
            bail!("visibility scene has no leaf metadata");
        };
        ensure!(checks.is_empty(), "GPU-decoded visibility scene requires a dispatch predicate");
        // SAFETY: the pair comes from a single live TLAS generation and
        // the caller owns the slots.
        unsafe {
            device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_UNKNOWN,
                ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: self.address() },
                },
            }), scene);
            device.CreateShaderResourceView(buffer, Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                Format: DXGI_FORMAT_R32_TYPELESS,
                ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
                Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                    Buffer: D3D12_BUFFER_SRV { FirstElement: offset / 4, NumElements: *words,
                        Flags: D3D12_BUFFER_SRV_FLAG_RAW, ..Default::default() },
                },
            }), metadata);
        }
        Ok(())
    }
}

/// One or two scene views and a GPU condition covering every decoded BLAS
/// generation they reference. Hold through both branches' recording fence.
pub struct BoundVisibilityDispatch {
    pairs: Vec<TableAlloc>,
    condition: Option<DispatchCondition>,
}

impl BoundVisibilityDispatch {
    pub fn indices(&self) -> impl Iterator<Item = u32> + '_ {
        self.pairs.iter().flat_map(|pair| [pair.first, pair.first + 1])
    }

    /// Absent when every producer was validated before recording. With
    /// D3D12_PREDICATION_OP_EQUAL_ZERO, a dispatch executes only on success.
    pub fn condition(&self) -> Option<&ID3D12Resource> {
        self.condition.as_ref().map(|condition| &condition.result)
    }
}

struct DispatchCondition {
    result: ID3D12Resource,
    _input: ID3D12Resource,
    _checks: Vec<ID3D12Resource>,
    _pipeline: Arc<CheckPipeline>,
}

pub(super) struct CheckPipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl CheckPipeline {
    fn new(device: &ID3D12Device5) -> Result<Self> {
        let code = crate::hlsl::compile_compute("DXR visibility readiness", r#"
cbuffer Limits : register(b0) { uint count; }
ByteAddressBuffer checks : register(t0);
RWByteAddressBuffer output : register(u0);
[RootSignature("RootConstants(num32BitConstants=1, b0), SRV(t0), UAV(u0)")]
[numthreads(1, 1, 1)]
void main() {
    uint complete = 1;
    for (uint i = 0; i < count; ++i) complete &= checks.Load(i * 4);
    output.Store2(0, uint2(complete, 0));
}
"#).context("compile visibility readiness shader")?;
        // SAFETY: the compiled helper includes its root signature. The
        // pipeline descriptor borrows that root and the live bytecode.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            Ok(Self { root, pso })
        }
    }
}

impl Builder {
    /// Binds the exact scenes at one queue position. If either scene's
    /// dependencies are stale, neither scene is bound. Otherwise any
    /// GPU-written checks are reduced to a single native dispatch condition.
    ///
    /// # Safety
    /// Use the builder's queue timeline. A native dispatch must use the
    /// returned condition if present. The condition preparation changes
    /// the compute PSO and root signature on the list.
    pub unsafe fn bind_visibility_dispatch(
        &mut self, list: &ID3D12GraphicsCommandList4, heap: &IdentityRead, addresses: &[u64],
    ) -> Result<BoundVisibilityDispatch> {
        ensure!((1..=2).contains(&addresses.len()), "expected one or two visibility walks");
        let scenes = addresses.iter().map(|&address| self.visibility_scene(address)
            .context("visibility scene is unavailable for this generation")).collect::<Result<Vec<_>>>()?;
        let pairs = scenes.iter().map(|scene| scene.bind_views(heap)).collect::<Result<Vec<_>>>()?;
        let mut seen = BTreeSet::new();
        let checks = scenes.iter().flat_map(|scene| match &scene.generation.visibility {
            Some(Payload::Metadata { checks, .. }) => checks.as_ref(),
            _ => &[],
        }).filter(|check| seen.insert(check.as_raw() as usize)).cloned().collect::<Vec<_>>();
        let condition = if checks.is_empty() { None } else {
            let count = u32::try_from(checks.len()).context("too many GPU scene checks")?;
            ensure!(count <= u32::MAX / 4, "visibility checks exceed raw offset range");
            let input = buffer(&self.device, u64::from(count) * 4, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST)?;
            let result = buffer(&self.device, 8, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
            let pipeline = match &self.visibility_check {
                Some(pipeline) => Arc::clone(pipeline),
                None => {
                    let pipeline = Arc::new(CheckPipeline::new(&self.device)?);
                    self.visibility_check = Some(Arc::clone(&pipeline));
                    pipeline
                }
            };
            // SAFETY: the subtree decoders produced each flag on this
            // queue. The token retains every copy input through the fence.
            unsafe {
                use crate::host::transition;
                let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
                for (index, check) in checks.iter().enumerate() {
                    gpu_command!(list, Copy, CopyBufferRegion(&input, index as u64 * 4, check, 0, 4));
                }
                gpu_barriers!(list, ResourceBarrier, &[transition(&input, D3D12_RESOURCE_STATE_COPY_DEST, srv)]);
                list.SetComputeRootSignature(&pipeline.root);
                list.SetPipelineState(&pipeline.pso);
                list.SetComputeRoot32BitConstant(0, count, 0);
                list.SetComputeRootShaderResourceView(1, gpu(&input));
                list.SetComputeRootUnorderedAccessView(2, gpu(&result));
                list.Dispatch(1, 1, 1);
                gpu_barriers!(list, ResourceBarrier, &[transition(&result, UAV, D3D12_RESOURCE_STATE_PREDICATION)]);
            }
            Some(DispatchCondition { result, _input: input, _checks: checks, _pipeline: pipeline })
        };
        Ok(BoundVisibilityDispatch { pairs, condition })
    }

    /// Records one procedural geometry over decoded, filtered source
    /// triangles. The decoder owns the leaf selection and winding.
    ///
    /// # Safety
    /// Same queue and fence contract as [Self::build]. On update, each
    /// slot must name the same source primitive as in the original build.
    pub unsafe fn build_visibility_bottom(
        &mut self, list: &ID3D12GraphicsCommandList4, desc: BuildDesc,
        triangles: Arc<[VisibilityTriangle]>, ask_size: bool,
    ) -> Result<Recorded> {
        ensure!(triangles.len() as u64 * u64::from(VISIBILITY_LEAF_BYTES) <= u64::from(u32::MAX),
            "visibility subtree metadata exceeds 32-bit byte offsets");
        let words: Arc<[u32]> = triangles.iter().flat_map(|triangle| {
            triangle.iter().flatten().map(|value| value.to_bits()).chain([0, 0, 0])
        }).collect();
        let bounds = triangles.iter().map(triangle_bounds).collect::<Result<_>>()?;
        let prepared = self.prepare_visibility_leaves(desc, None, bounds, words, ask_size)?;
        let (key, result) = (prepared.key, Arc::clone(&prepared.result));
        // SAFETY: this method forwards the recording contract unchanged.
        let recorded = unsafe { prepared.record(list) };
        self.forget(key.console);
        self.structures.insert(key, result);
        Ok(recorded)
    }

    /// Publishes all the requested subtrees of one rehydrated generation.
    /// A failed decode or preparation invalidates the previous generation
    /// at this address. It records no partial builds or leaf data.
    ///
    /// # Safety
    /// Supply the immutable bytes and complete set of consumed roots for
    /// this generation at its queue position. Retain the recordings through
    /// the build fence. Consumers on this queue can follow the build without
    /// a CPU wait. Other queues must wait for the producer on the GPU.
    pub unsafe fn publish_visibility_streamed(
        &mut self, list: &ID3D12GraphicsCommandList4, desc: BuildDesc, roots: &[u32], bytes: &[u8],
    ) -> Result<Vec<Recorded>> {
        self.forget(desc.dest);
        ensure!(desc.inputs.flags & PERFORM_UPDATE == 0, "streamed subtrees require a fresh BLAS build");
        let roots: BTreeSet<_> = roots.iter().copied().collect();
        ensure!(!roots.is_empty(), "streamed BLAS has no consumed roots");
        let prepared = roots.into_iter().map(|root| {
            let leaves = super::streamed::leaves(bytes, root)?;
            self.prepare_visibility_leaves(desc, Some(root), leaves.candidate_bounds()?, leaves.words()?.into(), false)
        }).collect::<Result<Vec<_>>>()?;
        // SAFETY: the complete inputs are ready and retained by the builds.
        Ok(unsafe { self.record_visibility_generation(list, prepared) })
    }

    /// Publishes a complete BLAS generation whose producer writes both
    /// the conservative AABBs and the matching triangle records on the GPU.
    ///
    /// # Safety
    /// Supply exactly the required roots and a stable primitive order:
    /// 24 bytes per AABB. The triangle range contains the packed leaf and
    /// optional source-box metadata described by the visibility shader.
    /// Order both writes before this list uses them and keep the AABBs in
    /// NON_PIXEL_SHADER_RESOURCE and triangle data in COPY_SOURCE when
    /// read. Contents must remain stable through their last consumer. The
    /// returned builds retain the inputs through their recording fence.
    /// Updates keep the original active AABB slots and buffer shape.
    pub unsafe fn publish_visibility_gpu(
        &mut self, list: &ID3D12GraphicsCommandList4, desc: BuildDesc, roots: &[GpuVisibilitySubtree<'_>],
    ) -> Result<Vec<Recorded>> {
        // SAFETY: this method forwards the recording contract unchanged.
        unsafe { self.publish_device_leaves(list, desc, roots.iter().map(|root| (root, None))) }
    }

    /// Builds all decoded roots in this source generation. Consumers must
    /// use the scene's queue-side predicate, which also covers any compact
    /// alias of this generation.
    ///
    /// # Safety
    /// The decoded roots must cover the entire generation and their
    /// writes must already be ordered on the recording queue. A refit
    /// supplies the active prefix of the source build to the decoder.
    pub unsafe fn publish_visibility_decoded(
        &mut self, list: &ID3D12GraphicsCommandList4, desc: BuildDesc, roots: &[DecodedSubtree],
    ) -> Result<Vec<Recorded>> {
        let ranges = roots.iter().map(DecodedSubtree::subtree).collect::<Vec<_>>();
        // SAFETY: the decoder outputs are immutable and include their
        // validation bits. The caller orders this build after the writes.
        unsafe {
            self.publish_device_leaves(list, desc, ranges.iter().zip(roots)
                .map(|(range, root)| (range, Some(root.ready.clone()))))
        }
    }

    unsafe fn publish_device_leaves<'a>(
        &mut self, list: &ID3D12GraphicsCommandList4, mut desc: BuildDesc,
        roots: impl ExactSizeIterator<Item = (&'a GpuVisibilitySubtree<'a>, Option<ID3D12Resource>)>,
    ) -> Result<Vec<Recorded>> {
        let updating = desc.inputs.flags & PERFORM_UPDATE != 0;
        if !updating {
            self.forget(desc.dest);
        }
        ensure!(!desc.inputs.top && roots.len() != 0, "expected a visibility BLAS with consumed roots");
        desc.inputs.count = 1;
        let mut seen = BTreeSet::new();
        let prepared = roots.map(|(root, check)| {
            ensure!(root.count != 0 && seen.insert(root.root), "empty or duplicate GPU visibility subtree");
            let bytes = root.triangle_bytes;
            // SAFETY: the producer supplied a live resource.
            let info = unsafe { root.triangles.GetDesc() };
            ensure!(info.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && root.triangle_offset.is_multiple_of(4)
                && bytes.is_multiple_of(4) && bytes >= u64::from(root.count) * u64::from(VISIBILITY_LEAF_BYTES)
                && bytes <= u64::from(u32::MAX)
                && root.triangle_offset.checked_add(bytes).is_some_and(|end| end <= info.Width),
                "GPU visibility triangle range is outside its buffer");
            let boxes = Geometry::Boxes { flags: 0, count: u64::from(root.count), boxes: ALIGN, stride: 24 };
            let triangles = LeafData::Device { buffer: root.triangles.clone(), offset: root.triangle_offset, bytes, check };
            self.prepare_build(desc, PreparedInput::Bottom(&[boxes]),
                |_, _, _| Some((root.aabbs.clone(), root.aabb_offset)), false,
                Some(Payload::Leaves { subtree: Some(root.root), triangles }))
        }).collect::<Result<Vec<_>>>();
        if updating {
            self.forget(desc.dest);
        }
        // SAFETY: the caller puts the GPU writes before all prepared builds.
        Ok(unsafe { self.record_visibility_generation(list, prepared?) })
    }

    unsafe fn record_visibility_generation(&mut self, list: &ID3D12GraphicsCommandList4, prepared: Vec<PreparedBuild>) -> Vec<Recorded> {
        let (published, recorded) = prepared.into_iter().map(|build| {
            let entry = (build.key, Arc::clone(&build.result));
            // SAFETY: this entire generation was prepared before any build
            // was recorded. The caller retains the returned resources.
            (entry, unsafe { build.record(list) })
        }).unzip::<_, _, Vec<_>, Vec<_>>();
        self.structures.extend(published);
        recorded
    }

    /// The SDK's compact copy preserves the source's logical leaves. A
    /// native mirror can share the immutable source AS and leaf data at
    /// the destination. Call in the same queue order as the SDK copy, even
    /// when the source has no native publication.
    pub fn copy_visibility_streamed(&mut self, dest: u64, source: u64) -> bool {
        if dest == 0 || !dest.is_multiple_of(ALIGN) {
            return false;
        }
        let copies: Vec<_> = self.structures.iter()
            .filter(|(key, _)| key.console == source && key.subtree.is_some())
            .map(|(key, value)| (StructureKey { console: dest, ..*key }, Arc::clone(value)))
            .collect();
        self.forget(dest);
        let published = !copies.is_empty();
        self.structures.extend(copies);
        published
    }

    fn prepare_visibility_leaves(
        &self, mut desc: BuildDesc,
        subtree: Option<u32>, mut bounds: Vec<[f32; 6]>, mut words: Arc<[u32]>, ask_size: bool,
    ) -> Result<PreparedBuild> {
        ensure!(!desc.inputs.top && (subtree.is_some() || !bounds.is_empty()) && bounds.len() <= 1 << 29,
            "invalid visibility BLAS triangle count");
        if bounds.is_empty() {
            // A decoded box whose children all miss represents a valid
            // subtree. DXR skips an AABB with a NaN minimum x.
            bounds.push([f32::NAN, 0., 0., 0., 0., 0.]);
            words = Arc::from([0; VISIBILITY_LEAF_BYTES as usize / 4]);
        }
        let buffer = upload(&self.device, &bounds)?;
        desc.inputs.count = 1;
        // The resolver exposes precisely this generated AABB array.
        let boxes = Geometry::Boxes { flags: 0, count: bounds.len() as u64, boxes: ALIGN, stride: 24 };
        let payload = Some(Payload::Leaves { subtree, triangles: LeafData::Upload(words) });
        self.prepare_build(desc, PreparedInput::Bottom(&[boxes]),
            |_, at, len| (at == ALIGN && len == size_of_val(bounds.as_slice()) as u64)
                .then(|| (buffer.clone(), 0)), ask_size, payload)
    }

    /// Builds a TLAS and packs the metadata named by its exact BLAS
    /// generations. Reused BLAS instances share one range of leaf records.
    /// An inactive instance names address zero and retains its slot so
    /// DXR's InstanceIndex continues to address the corresponding metadata.
    ///
    /// # Safety
    /// Same queue and fence contract as [Self::build]. Instances must
    /// retain the source activity, transforms and cull semantics.
    pub unsafe fn build_visibility_top(
        &mut self, list: &ID3D12GraphicsCommandList4, desc: BuildDesc, instances: &[VisibilityInstance],
        ask_size: bool,
    ) -> Result<Recorded> {
        ensure!(desc.inputs.top && desc.inputs.count as usize == instances.len() && instances.len() <= 1 << 24,
            "visibility TLAS instance count");
        let stride = VISIBILITY_INSTANCE_BYTES as usize / 4;
        let mut words = vec![0; instances.len().max(1) * stride];
        let header_bytes = (words.len() * 4) as u64;
        let mut leaf_bytes = header_bytes;
        let mut device_copies = Vec::new();
        let mut upload_copies = Vec::new();
        let mut dependencies = Vec::new();
        let mut checks = Vec::new();
        let mut offsets = BTreeMap::new();
        let mut native_inputs = Vec::with_capacity(instances.len());
        for (index, &VisibilityInstance { instance, subtree, cull, source_pointer, source_words }) in
            instances.iter().enumerate()
        {
            ensure!((-2..=1).contains(&cull), "invalid visibility facing field");
            if instance.bottom_level == 0 {
                ensure!(subtree.is_none(), "inactive visibility instance names a subtree");
                native_inputs.push((instance, None));
                continue;
            }
            let key = StructureKey { console: instance.bottom_level, subtree };
            let blas = self.structures.get(&key).context("visibility BLAS has no native generation")?;
            let offset_key = (instance.bottom_level, subtree);
            let offset = match offsets.get(&offset_key) {
                Some(&offset) => offset,
                None => {
                    let Some(Payload::Leaves { triangles, .. }) = &blas.visibility else { bail!("visibility BLAS has no leaf data") };
                    let offset = leaf_bytes as u32;
                    let bytes = match triangles {
                        LeafData::Upload(leaves) => {
                            let bytes = (leaves.len() * 4) as u64;
                            let upload_offset = (words.len() * 4) as u64;
                            words.extend_from_slice(leaves);
                            upload_copies.push((leaf_bytes, upload_offset, bytes));
                            bytes
                        }
                        LeafData::Device { buffer, offset, bytes, check } => {
                            device_copies.push((leaf_bytes, buffer.clone(), *offset, *bytes));
                            checks.extend(check.iter().cloned());
                            *bytes
                        }
                    };
                    leaf_bytes += bytes;
                    ensure!(leaf_bytes <= u64::from(u32::MAX), "visibility metadata exceeds 32-bit byte offsets");
                    dependencies.push((key, Arc::clone(blas)));
                    offsets.insert(offset_key, offset);
                    offset
                }
            };
            let base = u32::try_from(instance.bottom_level >> 8).context("visibility BLAS exceeds the source address range")?;
            words[index * stride..(index + 1) * stride].copy_from_slice(
                &[offset, cull as u32, source_pointer, source_words[0], source_words[1], base]);
            native_inputs.push((instance, Some(Arc::clone(blas))));
        }
        let upload = upload(&self.device, &words)?;
        let metadata = if device_copies.is_empty() { upload.clone() } else {
            buffer(&self.device, leaf_bytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST)?
        };
        let payload = Some(Payload::Metadata {
            buffer: metadata.clone(), offset: 0, words: (leaf_bytes / 4) as u32,
            dependencies: dependencies.into(), checks: checks.into(),
        });
        let mut prepared = self.prepare_build(desc, PreparedInput::Top(&native_inputs), |_, _, _| None, ask_size, payload)?;
        if !device_copies.is_empty() {
            // SAFETY: the generation's leaf buffers are held by its BLASes.
            // All writes and the transition precede the consuming dispatch.
            unsafe {
                gpu_command!(list, Copy, CopyBufferRegion(&metadata, 0, &upload, 0, header_bytes));
                for (dest, offset, bytes) in upload_copies {
                    gpu_command!(list, Copy, CopyBufferRegion(&metadata, dest, &upload, offset, bytes));
                }
                for (dest, source, offset, bytes) in device_copies {
                    gpu_command!(list, Copy, CopyBufferRegion(&metadata, dest, &source, offset, bytes));
                }
                gpu_barriers!(list, ResourceBarrier, &[crate::host::transition(&metadata, D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
            }
            prepared.buffers.push(upload);
        }
        let (key, result) = (prepared.key, Arc::clone(&prepared.result));
        // SAFETY: both TLAS and metadata use the same BLAS generation set.
        let recorded = unsafe { prepared.record(list) };
        self.forget(key.console);
        self.structures.insert(key, result);
        Ok(recorded)
    }

    /// Resolves the latest scene at this queue position only when its
    /// published BLASes are still the generations named by its instances.
    /// An earlier scene already acquired by a dispatch remains immutable.
    pub fn visibility_scene(&self, console: u64) -> Option<VisibilityScene> {
        let generation = self.get(console)?;
        let Some(Payload::Metadata { dependencies, .. }) = &generation.visibility else { return None };
        dependencies.iter().all(|(key, expected)| {
            self.structures.get(key).is_some_and(|current| Arc::ptr_eq(current, expected))
        }).then_some(VisibilityScene { generation })
    }
}

pub(super) fn triangle_bounds(triangle: &VisibilityTriangle) -> Result<[f32; 6]> {
    let mut bounds = [0.; 6];
    for axis in 0..3 {
        let [a, b, c] = triangle.map(|vertex| vertex[axis]);
        ensure!([a, b, c].into_iter().all(f32::is_finite), "non-finite visibility triangle");
        bounds[axis] = a.min(b).min(c);
        bounds[axis + 3] = a.max(b).max(c);
    }
    expand_bounds(bounds)
}

pub(super) fn expand_bounds(mut bounds: [f32; 6]) -> Result<[f32; 6]> {
    for axis in 0..3 {
        // Expand at least one normal float around zero so planar geometry
        // and a hit at TMin are still candidates on FTZ hardware.
        let min = bounds[axis].next_down().min(bounds[axis] - f32::MIN_POSITIVE);
        let max = bounds[axis + 3].next_up().max(bounds[axis + 3] + f32::MIN_POSITIVE);
        ensure!(min.is_finite() && max.is_finite(), "visibility bounds exceed finite floats");
        bounds[axis] = min;
        bounds[axis + 3] = max;
    }
    Ok(bounds)
}
