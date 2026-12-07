//! A TLAS build can follow compute-written instance descriptors. Read them
//! on the producer's GPU timeline and replace each console BLAS address
//! against the exact generation snapshot. After the fence, the CPU reads a
//! coverage count and bit set. An incomplete rewrite cannot become a native
//! TLAS input, and only the referenced BLAS generations go with the TLAS.

use super::*;
use crate::dxr::Inputs;

const INSTANCE_BYTES: u64 = size_of::<D3D12_RAYTRACING_INSTANCE_DESC>() as u64;
const THREADS: u32 = 128;
const MAX_GROUPS: u32 = D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION;
const SOURCE: &str = r#"
#define ROOT "RootConstants(num32BitConstants=3, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer Parameters : register(b0) { uint count; uint entries; uint first; }
ByteAddressBuffer input : register(t0);
ByteAddressBuffer mapping : register(t1);
RWByteAddressBuffer output : register(u0);

bool less_address(uint2 a, uint2 b) {
    return a.y < b.y || (a.y == b.y && a.x < b.x);
}

[RootSignature(ROOT)]
[numthreads(128, 1, 1)]
void main(uint3 thread : SV_DispatchThreadID) {
    uint index = first + thread.x;
    if (index >= count) return;
    uint at = index * 64;
    uint4 row0 = input.Load4(at);
    uint4 row1 = input.Load4(at + 16);
    uint4 row2 = input.Load4(at + 32);
    uint4 tail = input.Load4(at + 48);
    uint flags = tail.y >> 24;
    bool valid = flags <= 15 && (flags & 12) != 12
        && all((row0 & 0x7f800000) != 0x7f800000)
        && all((row1 & 0x7f800000) != 0x7f800000)
        && all((row2 & 0x7f800000) != 0x7f800000);

    uint2 address = tail.zw;
    uint2 native = uint2(0, 0);
    if (valid && any(address)) {
        uint lo = 0, hi = entries;
        while (lo < hi) {
            uint middle = lo + (hi - lo) / 2;
            uint2 key = mapping.Load2(middle * 16);
            if (less_address(key, address)) lo = middle + 1;
            else hi = middle;
        }
        if (lo < entries) {
            uint4 entry = mapping.Load4(lo * 16);
            if (all(entry.xy == address)) {
                native = entry.zw;
                uint ignored;
                output.InterlockedOr(count * 64 + 4 + (lo / 32) * 4, 1u << (lo % 32), ignored);
            }
        }
        valid = any(native);
    }

    output.Store4(at, row0);
    output.Store4(at + 16, row1);
    output.Store4(at + 32, row2);
    output.Store4(at + 48, uint4(tail.xy, native));
    if (!valid) {
        uint ignored;
        output.InterlockedAdd(count * 64, 1, ignored);
    }
}
"#;

pub(super) struct Rewrite {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Rewrite {
    fn new(device: &ID3D12Device5) -> Result<Self> {
        let code = crate::hlsl::compile_compute("DXR instance rewrite", SOURCE)?;
        // SAFETY: the helper bytecode includes its root signature. The
        // transient pipeline description borrows this root and bytecode.
        unsafe {
            let root = device.CreateRootSignature(0, &code)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            Ok(Self { root, pso })
        }
    }
}

/// Holds the rewrite's sources and outputs through the recording fence.
pub struct RewrittenInstances {
    prepared: ValidatedInstances,
    coverage: ID3D12Resource,
    coverage_bytes: usize,
    _source: ID3D12Resource,
    _table: ID3D12Resource,
    _zero: ID3D12Resource,
    _pipeline: Arc<Rewrite>,
}

/// Rewritten instances whose GPU validation completed successfully.
pub struct ValidatedInstances {
    pub(super) inputs: Inputs,
    pub(super) device: ID3D12Device5,
    pub(super) buffer: ID3D12Resource,
    pub(super) bottom_levels: Vec<Arc<Structure>>,
}

impl RewrittenInstances {
    /// Validates the rewrite without mapping any instance or geometry data.
    ///
    /// # Safety
    /// The caller must wait for the full recording to complete.
    pub unsafe fn validate(mut self) -> Result<ValidatedInstances> {
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the completed recording wrote the coverage readback.
        let invalid = unsafe {
            self.coverage.Map(0, Some(&D3D12_RANGE { Begin: 0, End: self.coverage_bytes }), Some(&mut mapped))?;
            let words = mapped.cast::<u32>();
            let invalid = words.read();
            if invalid == 0 {
                let mut index = 0;
                self.prepared.bottom_levels.retain(|_| {
                    let bits = words.add(1 + index / 32).read();
                    let used = bits & (1 << (index % 32)) != 0;
                    index += 1;
                    used
                });
            }
            self.coverage.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            invalid
        };
        ensure!(invalid == 0, "{invalid} TLAS instances have invalid inputs or missing BLAS generations");
        Ok(self.prepared)
    }
}

impl Builder {
    /// Resolves an array of GPU-written instance descriptors against the
    /// current bottom-level generations on this builder's queue timeline.
    ///
    /// # Safety
    /// Use an open DIRECT or COMPUTE list on the builder's device, ordered
    /// after the input producer and earlier AS writes. The input range must
    /// be readable as NON_PIXEL_SHADER_RESOURCE with valid DXR transforms.
    /// This changes the compute PSO and root signature on the list. Keep the
    /// returned recording alive until completion before validating it.
    pub unsafe fn rewrite_instances(
        &mut self, list: &ID3D12GraphicsCommandList4, inputs: Inputs,
        source: &ID3D12Resource, offset: u64,
    ) -> Result<RewrittenInstances> {
        ensure!(inputs.top && !inputs.pointers && (1..=1 << 24).contains(&inputs.count),
            "expected a nonempty GPU instance array");
        let bytes = u64::from(inputs.count) * INSTANCE_BYTES;
        // SAFETY: the caller holds the input resource.
        let desc = unsafe { source.GetDesc() };
        ensure!(desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER && offset.is_multiple_of(4)
            && offset.checked_add(bytes).is_some_and(|end| end <= desc.Width), "invalid GPU instance array range");
        let source_va = gpu(source).checked_add(offset).context("GPU instance address overflow")?;
        let mut entries: Vec<_> = self.structures.iter()
            .filter(|(key, s)| key.subtree.is_none() && matches!(&*s.shape, Shape::Bottom(_))).collect();
        entries.sort_unstable_by_key(|(key, _)| key.console);
        let entry_count = u32::try_from(entries.len()).context("too many GPU BLAS map entries")?;
        ensure!(entry_count <= u32::MAX / 16, "GPU BLAS map is too large");
        let mut addresses: Vec<_> = entries.iter().map(|(key, s)| [key.console, s.address()]).collect();
        if addresses.is_empty() {
            // Root SRVs must have storage even if the lookup has no keys.
            addresses.push([0, 0]);
        }
        let bottom_levels = entries.into_iter().map(|(_, generation)| Arc::clone(generation)).collect();
        let table = upload(&self.device, &addresses)?;
        let coverage_words = 1 + entry_count.div_ceil(32) as usize;
        let coverage_bytes = coverage_words * size_of::<u32>();
        let zero = upload(&self.device, &vec![0u32; coverage_words])?;
        let output = buffer(&self.device, bytes + coverage_bytes as u64, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
        let coverage = buffer(&self.device, coverage_bytes as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
        let pipeline = match &self.instance_rewrite {
            Some(pipeline) => Arc::clone(pipeline),
            None => {
                let pipeline = Arc::new(Rewrite::new(&self.device)?);
                self.instance_rewrite = Some(Arc::clone(&pipeline));
                pipeline
            }
        };
        // SAFETY: the roots point into resident buffers held by the token.
        // Dispatches write disjoint records and update a shared atomic counter.
        unsafe {
            use crate::host::transition;
            gpu_barriers!(list, ResourceBarrier, &[transition(&output, UAV, D3D12_RESOURCE_STATE_COPY_DEST)]);
            gpu_command!(list, Copy, CopyBufferRegion(&output, bytes, &zero, 0, coverage_bytes as u64));
            gpu_barriers!(list, ResourceBarrier, &[transition(&output, D3D12_RESOURCE_STATE_COPY_DEST, UAV)]);
            list.SetComputeRootSignature(&pipeline.root);
            list.SetPipelineState(&pipeline.pso);
            list.SetComputeRootShaderResourceView(1, source_va);
            list.SetComputeRootShaderResourceView(2, gpu(&table));
            list.SetComputeRootUnorderedAccessView(3, gpu(&output));
            for first in (0..inputs.count).step_by((THREADS * MAX_GROUPS) as usize) {
                let words = [inputs.count, entry_count, first];
                list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
                let groups = (inputs.count - first).div_ceil(THREADS).min(MAX_GROUPS);
                list.Dispatch(groups, 1, 1);
            }
            gpu_barriers!(list, ResourceBarrier, &[transition(&output, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            gpu_command!(list, Copy, CopyBufferRegion(&coverage, 0, &output, bytes, coverage_bytes as u64));
            gpu_barriers!(list, ResourceBarrier, &[transition(&output, D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
        }
        Ok(RewrittenInstances {
            prepared: ValidatedInstances { inputs, device: self.device.clone(), buffer: output, bottom_levels },
            coverage, coverage_bytes, _source: source.clone(), _table: table, _zero: zero, _pipeline: pipeline,
        })
    }
}
