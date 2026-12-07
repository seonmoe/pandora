//! A live address can be reused between two command lists, and the SDK
//! producer ledger alone cannot prove which bytes the GPU will see there.
//! A fenced BLAS can be reused only after a queue-side comparison against
//! its source snapshot. Roots with links outside that snapshot are rebuilt.

use super::*;
use victory_shader::emit::{MEMORY_PAGES, MEMORY_READ_ONLY, validator::Validator};

const SOURCE: &str = r#"
#define ROOT "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=5, b0), SRV(t0), SRV(t1), UAV(u0)"
cbuffer Parameters : register(b0) { uint low, high, heap_base, nodes, compare; }
ByteAddressBuffer directory : register(t0);
ByteAddressBuffer snapshot : register(t1);
RWByteAddressBuffer result : register(u0);
groupshared uint invalid;

uint read_word(uint64_t at, inout bool valid) {
    uint64_t page = at >> 16;
    if (page >= PAGE_COUNT) {
        valid = false;
        return 0;
    }
    uint2 entry = directory.Load2(uint(page) * 8);
    uint slot = entry.x & ~READ_ONLY;
    if (slot == 0) {
        valid = false;
        return 0;
    }
    RWByteAddressBuffer window = ResourceDescriptorHeap[NonUniformResourceIndex(heap_base + slot)];
    return window.Load(entry.y + (uint(at) & 0xffff));
}

[RootSignature(ROOT)]
[numthreads(128, 1, 1)]
void main(uint lane : SV_GroupIndex) {
    uint64_t base = (uint64_t(high) << 32) | low;
    bool valid = true;
    uint header = read_word(base, valid);
    uint count = read_word(base + 4, valid);
    valid = valid && (header & 0x8100ffff) == 0x80000006 && count != 0 && count <= nodes;
    if (compare != 0)
        valid = valid && snapshot.Load(0) == 1 && count == snapshot.Load(8);
    if (lane == 0) invalid = 0;
    GroupMemoryBarrierWithGroupSync();
    if (valid) {
        for (uint word = lane; word < (count + 1) * 16; word += 128) {
            uint at = word * 4;
            uint value = read_word((base + at) & 0xffffffffffull, valid);
            if (compare != 0) valid = valid && value == snapshot.Load(at + 4);
            else result.Store(at + 4, value);
        }
    }
    if (!valid) InterlockedOr(invalid, 1);
    GroupMemoryBarrierWithGroupSync();
    if (lane == 0) result.Store(0, 1 - invalid);
}
"#;

pub(super) struct Snapshotter {
    device: ID3D12Device5,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Snapshotter {
    pub fn new(device: &ID3D12Device5) -> Result<Self> {
        let source = format!("#define PAGE_COUNT {MEMORY_PAGES}u\n#define READ_ONLY {MEMORY_READ_ONLY}u\n{SOURCE}");
        let mut code = crate::hlsl::dxc_compile_for("DXR source generation", &source, "main", "cs_6_6")?;
        Validator::load(Validator::default_path().as_deref()).map_err(anyhow::Error::msg)?
            .validate(&mut code).map_err(anyhow::Error::msg).context("validate DXR source generation shader")?;
        // SAFETY: the embedded root signature and shader bytecode remain
        // live until the pipeline state has been created.
        unsafe {
            let root = device.CreateRootSignature(0, &code)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            Ok(Self { device: device.clone(), root, pso })
        }
    }

    /// # Safety
    /// The bound native heap and directory must name the source as seen
    /// by the neighbouring decoder. Retain the returned resource and, for
    /// a comparison, the snapshot until this list finishes.
    pub unsafe fn record(
        &self, list: &ID3D12GraphicsCommandList4, directory: u64, heap_base: u32,
        address: u64, nodes: u32, snapshot: Option<&ID3D12Resource>,
    ) -> Result<ID3D12Resource> {
        let bytes = 4 + (u64::from(nodes) + 1) * 64;
        ensure!(bytes <= u64::from(u32::MAX), "DXR source generation exceeds 32-bit raw offsets");
        let output = buffer(&self.device, if snapshot.is_some() { 4 } else { bytes }, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
        let parameters = [address as u32, (address >> 32) as u32, heap_base, nodes, u32::from(snapshot.is_some())];
        let input = snapshot.map_or(directory, gpu);
        let state = if snapshot.is_some() { D3D12_RESOURCE_STATE_COPY_SOURCE }
            else { D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_COPY_SOURCE };
        // SAFETY: the source is ordered on the caller's list. The captured
        // image is a read-only input to any later comparison.
        unsafe {
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRoot32BitConstants(0, parameters.len() as u32, parameters.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, directory);
            list.SetComputeRootShaderResourceView(2, input);
            list.SetComputeRootUnorderedAccessView(3, gpu(&output));
            list.Dispatch(1, 1, 1);
            gpu_barriers!(list, ResourceBarrier, &[crate::host::transition(&output, UAV, state)]);
        }
        Ok(output)
    }
}
