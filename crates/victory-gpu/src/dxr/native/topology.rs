//! Publish a TLAS from the instance nodes the source walk can reach. Its
//! instance count can exceed the SDK input count when it splits instances.
//! Resolve the actual (BLAS address, subtree) on the queue and emit each
//! DXR descriptor and its metadata index together. The producer's fence
//! retires resources only. A scene predicate gates usage of the result.

use super::{visibility::{LeafData, Payload}, *};
use crate::dxr::audit::scene::{CAPACITY, HEADER_BYTES, RECORD_BYTES};
use crate::host::transition;
use std::collections::BTreeMap;
use victory_shader::emit::{VISIBILITY_INSTANCE_BYTES, validator::Validator};

const ENTRY_WORDS: usize = 6;
const ENTRY_BYTES: u64 = (ENTRY_WORDS * 4) as u64;
const READY_OFFSET: u64 = ENTRY_BYTES - 4;

const SOURCE: &str = r#"
#define ROOT "RootConstants(num32BitConstants=4, b0), SRV(t0), SRV(t1), UAV(u0), UAV(u1), UAV(u2)"
cbuffer Limits : register(b0) { uint capacity; uint entries; uint active_mask; uint metadata_base; }
ByteAddressBuffer membership : register(t0);
ByteAddressBuffer mapping : register(t1);
RWByteAddressBuffer descriptors : register(u0);
RWByteAddressBuffer metadata : register(u1);
RWByteAddressBuffer ready : register(u2);
groupshared uint invalid;
groupshared uint missing_keys, unready_keys, invalid_instances;
groupshared uint2 first_missing;

bool less_key(uint2 a, uint2 b) {
    return a.x < b.x || (a.x == b.x && a.y < b.y);
}

uint resolve_instance(uint index, uint at) {
    uint4 member = membership.Load4(at);
    uint root = member.w & 0x3fffffffu;
    if ((member.y & active_mask) == 0 || root == 0x3fffffffu) return 0;
    uint3 translation = membership.Load3(at + 32);
    // Match streamed::visibility_origin_misses. The source triangle
    // cannot hit once this component of its origin is non-finite.
    if (any((translation & 0x7f800000u) == 0x7f800000u)) return 0;
    double3 t = asfloat(translation);
    double3 row0 = double3(1, 0, 0), row1 = double3(0, 1, 0), row2 = double3(0, 0, 1);
    double determinant = 1;
    if ((member.w & 0x80000000u) == 0) {
        uint3 a = membership.Load3(at + 44);
        uint3 b = membership.Load3(at + 56);
        uint3 c = membership.Load3(at + 68);
        if (any((b & 0x7f800000u) == 0x7f800000u)
            || any((c & 0x7f800000u) == 0x7f800000u)) return 0;
        if (all(((a | b | c) & 0x7fffffffu) == 0)) return 0;
        double3 x = asfloat(a), y = asfloat(b), z = asfloat(c);
        row0 = double3(y.y * z.z - y.z * z.y, x.z * z.y - x.y * z.z, x.y * y.z - x.z * y.y);
        row1 = double3(y.z * z.x - y.x * z.z, x.x * z.z - x.z * z.x, x.z * y.x - x.x * y.z);
        row2 = double3(y.x * z.y - y.y * z.x, x.y * z.x - x.x * z.y, x.x * y.y - x.y * y.x);
        determinant = x.x * row0.x + x.y * row1.x + x.z * row2.x;
        if (determinant == 0) return 3;
    }
    // DXIL's vector dot intrinsic does not accept a double overload.
    precise float4 r0 = float4(double4(row0, -(row0.x * t.x + row0.y * t.y + row0.z * t.z)) / determinant);
    precise float4 r1 = float4(double4(row1, -(row1.x * t.x + row1.y * t.y + row1.z * t.z)) / determinant);
    precise float4 r2 = float4(double4(row2, -(row2.x * t.x + row2.y * t.y + row2.z * t.z)) / determinant);
    if (!all(isfinite(r0)) || !all(isfinite(r1)) || !all(isfinite(r2))) return 3;

    uint base = membership.Load(at + 16);
    if (base == 0) return 3;
    uint2 key = uint2(base, root);
    uint lo = 0, hi = entries;
    while (lo < hi) {
        uint middle = lo + (hi - lo) / 2;
        if (less_key(mapping.Load2(middle * ENTRY_BYTES), key)) lo = middle + 1;
        else hi = middle;
    }
    if (lo == entries || any(mapping.Load2(lo * ENTRY_BYTES) != key)) return 1;
    uint4 leaf = mapping.Load4(lo * ENTRY_BYTES + 8);
    if (leaf.w != 1 || !any(leaf.xy)) return 2;
    uint dest = index * 64;
    descriptors.Store4(dest, asuint(r0));
    descriptors.Store4(dest + 16, asuint(r1));
    descriptors.Store4(dest + 32, asuint(r2));
    descriptors.Store4(dest + 48, uint4(0xff000000u | index, 0, leaf.xy));
    uint record = index * INSTANCE_BYTES;
    metadata.Store4(record, uint4(leaf.z - metadata_base, asuint(int(member.z << 4) >> 30), member.xy));
    metadata.Store2(record + 16, uint2(member.z, base));
    return 0;
}

[RootSignature(ROOT)]
[numthreads(128, 1, 1)]
void main(uint lane : SV_GroupIndex) {
    uint4 status = membership.Load4(16);
    uint header = membership.Load(0);
    if (lane == 0) {
        invalid = uint((header & 0x8100ffff) != 6 || status.x > capacity || any(status.yz));
        missing_keys = unready_keys = invalid_instances = 0;
        first_missing = 0;
    }
    GroupMemoryBarrierWithGroupSync();
    for (uint index = lane; index < capacity; index += 128) {
        uint dest = index * 64;
        descriptors.Store4(dest, uint4(0x3f800000u, 0, 0, 0));
        descriptors.Store4(dest + 16, uint4(0, 0x3f800000u, 0, 0));
        descriptors.Store4(dest + 32, uint4(0, 0, 0x3f800000u, 0));
        descriptors.Store4(dest + 48, uint4(0, 0, 0, 0));
        metadata.Store4(index * INSTANCE_BYTES, uint4(0, 0, 0, 0));
        metadata.Store2(index * INSTANCE_BYTES + 16, uint2(0, 0));
        if (index < status.x) {
            uint at = HEADER_BYTES + index * RECORD_BYTES;
            uint refusal = resolve_instance(index, at);
            if (refusal == 1) {
                uint previous;
                InterlockedAdd(missing_keys, 1, previous);
                if (previous == 0) first_missing = uint2(membership.Load(at + 16), membership.Load(at + 12) & 0x3fffffff);
            }
            if (refusal == 2) InterlockedAdd(unready_keys, 1);
            if (refusal == 3) InterlockedAdd(invalid_instances, 1);
        }
    }
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) {
        uint complete = uint((invalid | missing_keys | unready_keys | invalid_instances) == 0);
        ready.Store4(0, uint4(complete, missing_keys, unready_keys, invalid_instances));
        ready.Store4(16, uint4(status.xyz, header));
        ready.Store4(32, uint4(first_missing, 0, 0));
    }
}
"#;

pub(super) struct Rewrite {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Rewrite {
    fn new(device: &ID3D12Device5) -> Result<Self> {
        let source = format!("#define HEADER_BYTES {HEADER_BYTES}u\n#define RECORD_BYTES {RECORD_BYTES}u\n\
            #define ENTRY_BYTES {ENTRY_BYTES}u\n#define INSTANCE_BYTES {VISIBILITY_INSTANCE_BYTES}u\n{SOURCE}");
        let mut code = crate::hlsl::dxc_compile_for("DXR visibility instance publication", &source, "main", "cs_6_6")
            .context("compile visibility membership rewrite")?;
        Validator::load(Validator::default_path().as_deref()).map_err(anyhow::Error::msg)?
            .validate(&mut code).map_err(anyhow::Error::msg).context("validate visibility membership rewrite")?;
        // SAFETY: the shader carries its root signature. The descriptor
        // borrows the root and bytecode until creation returns.
        unsafe {
            let root = device.CreateRootSignature(0, &code).context("create visibility membership root signature")?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            }).context("create visibility membership pipeline")?;
            Ok(Self { root, pso })
        }
    }
}

pub struct RecordedVisibilityTop {
    _build: Recorded,
    _rewrite: Arc<Rewrite>,
    pub(super) ready: ID3D12Resource,
}

pub(super) const VISIBILITY_STATUS_BYTES: u64 = 48;

impl Builder {
    /// Builds the scene without reading the built instance nodes back to
    /// the CPU. `count` is storage for the built nodes including split
    /// instances. An overflow or a missing key leaves the scene unready.
    ///
    /// # Safety
    /// Use the same queue and lifetime contract as for a build. The
    /// membership scan and retained BLAS generations must name the source
    /// scene at this position. Bind the scene using its GPU predicate and
    /// keep the returned recording through the fence.
    pub unsafe fn build_visibility_top_from_membership(
        &mut self, list: &ID3D12GraphicsCommandList4, desc: BuildDesc, membership: &Membership,
    ) -> Result<RecordedVisibilityTop> {
        // SAFETY: this method forwards the recording contract unchanged.
        unsafe { self.build_visibility_tops_from_membership(list, &[(desc, membership)], &BTreeMap::new()) }?
            .into_iter().next().context("missing recorded visibility scene")
    }

    /// Builds both walks' scenes on the same queue. Their raw metadata
    /// views start at distinct per-instance tables and share one leaf tail.
    ///
    /// # Safety
    /// The single membership build's recording contract applies to each scene.
    /// A source check replaces the original decode check only for roots
    /// whose original decode completed and passed.
    pub(crate) unsafe fn build_visibility_tops_from_membership(
        &mut self, list: &ID3D12GraphicsCommandList4, scenes: &[(BuildDesc, &Membership)],
        source_checks: &BTreeMap<u64, ID3D12Resource>,
    ) -> Result<Vec<RecordedVisibilityTop>> {
        ensure!((1..=2).contains(&scenes.len()), "expected one or two visibility walks");
        let mut offsets = Vec::with_capacity(scenes.len());
        let mut leaf_bytes = 0u64;
        for &(desc, membership) in scenes {
            let count = desc.inputs.count;
            ensure!(desc.inputs.top && desc.inputs.flags & PERFORM_UPDATE == 0 && !desc.inputs.pointers
                && (1..=CAPACITY).contains(&count) && desc.dest == membership.address
                && !offsets.iter().any(|&(address, _)| address == desc.dest),
                "invalid visibility membership destination or capacity");
            offsets.push((desc.dest, leaf_bytes));
            leaf_bytes += (u64::from(count) * u64::from(VISIBILITY_INSTANCE_BYTES)).next_multiple_of(16);
        }
        for &(address, _) in &offsets {
            self.forget(address);
        }
        let mut candidates = self.structures.iter().filter_map(|(&key, structure)| {
            let root = key.subtree?;
            let base = u32::try_from(key.console >> 8).ok()?;
            let Some(Payload::Leaves { triangles, .. }) = &structure.visibility else { return None };
            Some(([base, root], key, structure, triangles))
        }).collect::<Vec<_>>();
        ensure!(!candidates.is_empty(), "no visibility BLAS generations published");
        candidates.sort_unstable_by_key(|entry| entry.0);

        let mut keys = Vec::with_capacity(candidates.len());
        let mut dependencies = Vec::with_capacity(candidates.len());
        let mut checks = Vec::new();
        let mut copies = Vec::new();
        let mut words = Vec::new();
        for ([base, root], key, blas, leaves) in candidates {
            let address = blas.address();
            let mut ready = 1;
            let bytes = match leaves {
                LeafData::Upload(leaves) => {
                    let offset = size_of_val(words.as_slice()) as u64;
                    words.extend_from_slice(leaves);
                    let bytes = size_of_val(leaves.as_ref()) as u64;
                    copies.push((leaf_bytes, None, offset, bytes));
                    bytes
                }
                LeafData::Device { buffer, offset, bytes, check } => {
                    copies.push((leaf_bytes, Some(buffer.clone()), *offset, *bytes));
                    if let Some(check) = source_checks.get(&key.console).or(check.as_ref()) {
                        checks.push((keys.len() as u64 * ENTRY_BYTES + READY_OFFSET, check.clone()));
                        ready = 0;
                    }
                    *bytes
                }
            };
            keys.push([base, root, address as u32, (address >> 32) as u32, leaf_bytes as u32, ready]);
            leaf_bytes += bytes;
            ensure!(leaf_bytes <= u64::from(u32::MAX), "visibility metadata exceeds 32-bit byte offsets");
            dependencies.push((key, Arc::clone(blas)));
        }
        let entries = u32::try_from(keys.len()).context("too many visibility BLAS roots")?;
        ensure!(u64::from(entries) * ENTRY_BYTES <= u64::from(u32::MAX), "visibility BLAS table exceeds raw offsets");
        let table_upload = upload(&self.device, &keys)?;
        let leaves_upload = (!words.is_empty()).then(|| upload(&self.device, &words)).transpose()?;
        let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let table = buffer(&self.device, u64::from(entries) * ENTRY_BYTES, D3D12_HEAP_TYPE_DEFAULT, copy_dest)?;
        let metadata = buffer(&self.device, leaf_bytes, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
        let pipeline = match &self.visibility_instances {
            Some(pipeline) => Arc::clone(pipeline),
            None => {
                let pipeline = Arc::new(Rewrite::new(&self.device)?);
                self.visibility_instances = Some(Arc::clone(&pipeline));
                pipeline
            }
        };
        let bottom_levels = dependencies.iter().map(|(_, blas)| Arc::clone(blas)).collect::<Vec<_>>();
        let dependencies = Arc::<[_]>::from(dependencies);
        let mut prepared = Vec::with_capacity(scenes.len());
        for (&(desc, membership), &(_, offset)) in scenes.iter().zip(&offsets) {
            let count = desc.inputs.count;
            let instances = buffer(&self.device, u64::from(count) * 64, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
            let ready = buffer(&self.device, VISIBILITY_STATUS_BYTES, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
            let input = PreparedInput::TopGpu { buffer: &instances, bottom_levels: &bottom_levels };
            let payload = Payload::Metadata { buffer: metadata.clone(), offset, words: ((leaf_bytes - offset) / 4) as u32,
                dependencies: Arc::clone(&dependencies), checks: Arc::from([ready.clone()]) };
            let mut build = self.prepare_build(desc, input, |_, _, _| None, false, Some(payload))?;
            build.buffers.extend([membership.buffer.clone(), table.clone(), table_upload.clone()]);
            build.buffers.extend(leaves_upload.clone());
            prepared.push((count, membership, offset, instances, ready, build));
        }
        // SAFETY: all inputs are retained through the commands below. The
        // GPU fills a legal descriptor array even when its predicate fails.
        unsafe {
            gpu_command!(list, Copy, CopyBufferRegion(&table, 0, &table_upload, 0, u64::from(entries) * ENTRY_BYTES));
            for (dest, check) in &checks {
                gpu_command!(list, Copy, CopyBufferRegion(&table, *dest, check, 0, 4));
            }
            gpu_barriers!(list, ResourceBarrier, &[transition(&table, copy_dest, srv), transition(&metadata, UAV, copy_dest)]);
            for (dest, source, offset, bytes) in &copies {
                if let Some(source) = source.as_ref().or(leaves_upload.as_ref()) {
                    gpu_command!(list, Copy, CopyBufferRegion(&metadata, *dest, source, *offset, *bytes));
                }
            }
            gpu_barriers!(list, ResourceBarrier, &[transition(&metadata, copy_dest, UAV)]);
            list.SetComputeRootSignature(&pipeline.root);
            list.SetPipelineState(&pipeline.pso);
            list.SetComputeRootShaderResourceView(2, gpu(&table));
            for (count, membership, offset, instances, ready, _) in &prepared {
                let constants = [*count, entries, membership.active_mask, *offset as u32];
                list.SetComputeRoot32BitConstants(0, 4, constants.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, gpu(&membership.buffer));
                list.SetComputeRootUnorderedAccessView(3, gpu(instances));
                list.SetComputeRootUnorderedAccessView(4, gpu(&metadata) + offset);
                list.SetComputeRootUnorderedAccessView(5, gpu(ready));
                list.Dispatch(1, 1, 1);
                gpu_barriers!(list, ResourceBarrier, &[transition(instances, UAV, srv),
                    transition(ready, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            gpu_barriers!(list, ResourceBarrier, &[transition(&metadata, UAV, srv)]);
        }
        Ok(prepared.into_iter().map(|(_, _, _, _, ready, prepared)| {
            let (key, result) = (prepared.key, Arc::clone(&prepared.result));
            // SAFETY: the GPU rewrite preceded the build and the recording
            // and published generation retain the inputs and outputs.
            let build = unsafe { prepared.record(list) };
            self.structures.insert(key, result);
            RecordedVisibilityTop { _build: build, _rewrite: Arc::clone(&pipeline), ready }
        }).collect())
    }
}
