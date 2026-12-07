//! GPU membership scan used by synthetic native scene fixtures.

use anyhow::{Context, Result};
use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::dxr::native::streamed::{CHILD_LINK_MASK, COMPACT_INSTANCE_ACTIVE, NEAR_FAR_INSTANCE_ACTIVE};
use crate::host::transition;
use victory_shader::emit::{MEMORY_PAGES, MEMORY_READ_ONLY, validator::Validator};

pub(crate) const CAPACITY: u32 = 16384;
pub(crate) const HEADER_BYTES: u32 = 96;
pub(crate) const RECORD_BYTES: u32 = 96;

const SOURCE: &str = r#"
#define ROOT "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=3, b0), SRV(t0), UAV(u0)"
cbuffer Parameters : register(b0) {
    uint2 top_va; uint heap_base;
}
ByteAddressBuffer directory : register(t0);
RWByteAddressBuffer output : register(u0);

uint64_t address(uint2 words) {
    return (uint64_t(words.y) << 32) | words.x;
}

uint read_word(uint64_t at, inout uint missing) {
    uint64_t page = at >> 16;
    if (page >= PAGE_COUNT) {
        ++missing;
        return 0;
    }
    uint2 entry = directory.Load2(uint(page) * 8);
    uint slot = entry.x & ~READ_ONLY;
    if (slot == 0) {
        ++missing;
        return 0;
    }
    RWByteAddressBuffer memory = ResourceDescriptorHeap[NonUniformResourceIndex(heap_base + slot)];
    return memory.Load(entry.y + (uint(at) & 0xffff));
}

[RootSignature(ROOT)]
[numthreads(1, 1, 1)]
void main() {
    uint64_t top = address(top_va);
    uint missing = 0;
    uint header = read_word(top, missing);
    uint nodes = read_word(top + 4, missing);
    uint root = read_word(top + 48, missing);
    uint pending[128];
    pending[0] = root;
    uint depth = 1, seen = 0, instances = 0, bad = 0;
    // The visit bound also terminates malformed or cyclic hierarchies.
    while (depth != 0 && seen < CAPACITY * 4 && instances < CAPACITY && missing == 0) {
        uint pointer = pending[--depth];
        if (pointer == 0xffffffff) continue;
        bool is_root = seen == 0;
        ++seen;
        if (pointer == 0 && !is_root) continue;
        uint kind = pointer & 7;
        uint64_t offset = uint64_t(pointer >> 3) * 64;
        // The visibility shader consumes the procedural test's all-ones
        // result, then excludes kind seven from the instance branch.
        if (kind == 7) continue;
        uint width = kind == 5 || kind == 6 ? 128 : 64;
        uint64_t at = top + offset;
        if (offset == 0 || offset + width > (uint64_t(nodes) + 1) * 64) {
            // This walk's memory snapshot is used before the reader on
            // the same queue. An unmapped first page yields no box or
            // triangle hit, and an unmapped instance has no active flags.
            uint absent = 0;
            if (offset != 0 && !is_root) {
                read_word(at, absent);
                if (absent != 0) continue;
            }
            ++bad;
            continue;
        }
        if (kind == 4 || kind == 5) {
            if (depth + 4 > 128) {
                ++bad;
                break;
            }
            for (uint child = 0; child < 4; ++child) {
                uint link = read_word(at + child * 4, missing);
                uint min_x = read_word(at + 16 + child * (kind == 4 ? 12 : 24), missing);
                bool enabled = kind == 4 ? !isnan(f16tof32(min_x & 0xffff)) : !isnan(asfloat(min_x));
                if (enabled && link != 0xffffffff) {
                    pending[depth++] = link & CHILD_LINK_MASK;
                }
            }
            continue;
        }
        if (kind < 4) {
            uint id = read_word(at + 60, missing) >> (kind * 8);
            uint i = id & 3, j = (id >> 2) & 3;
            if (missing == 0 && (i == j || i == 3 || j == 3)) continue;
        }
        if (kind != 6) {
            ++bad;
            continue;
        }
        uint flags = read_word(at + 48, missing);
        uint child_root = read_word(at + 56, missing);
        uint record = HEADER_BYTES + instances++ * RECORD_BYTES;
        output.Store4(record, uint4(pointer, flags, read_word(at + 52, missing), child_root));
        output.Store(record + 16, read_word(at + 60, missing));
        for (uint word = 0; word < 12; ++word) {
            output.Store(record + 32 + word * 4, read_word(at + 64 + word * 4, missing));
        }
    }
    output.Store4(0, uint4(header, nodes, root, seen));
    output.Store4(16, uint4(instances, missing, bad + uint(depth != 0), 0));
}
"#;

struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

impl Pipeline {
    fn new(device: &ID3D12Device) -> Result<Self> {
        let source = format!("#define PAGE_COUNT {MEMORY_PAGES}u\n#define READ_ONLY {MEMORY_READ_ONLY}u\n\
            #define CAPACITY {CAPACITY}u\n#define HEADER_BYTES {HEADER_BYTES}u\n\
            #define RECORD_BYTES {RECORD_BYTES}u\n#define CHILD_LINK_MASK {CHILD_LINK_MASK}u\n{SOURCE}");
        let mut code = crate::hlsl::dxc_compile_for("DXR scene sample", &source, "main", "cs_6_6")
            .context("compile scene sample shader")?;
        // The helper compiler can return unsigned DXIL. The stock driver
        // rejects it at PSO creation, even though its root signature loads.
        Validator::load(Validator::default_path().as_deref()).map_err(anyhow::Error::msg)
            .context("load scene sample DXIL validator")?
            .validate(&mut code).map_err(anyhow::Error::msg).context("validate scene sample shader")?;
        // SAFETY: the shader carries its root signature. The description
        // borrows the root and bytecode until creation returns.
        unsafe {
            let root = device.CreateRootSignature(0, &code).context("create scene sample root signature")?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            }).context("create scene sample pipeline")?;
            Ok(Self { root, pso })
        }
    }

    /// # Safety
    /// The caller orders producers before the pass and retains the bound
    /// raw view heap, directory, output and pipeline through the list fence.
    unsafe fn dispatch(&self, cmd: &ID3D12GraphicsCommandList, constants: &[u32; 3], directory: u64, output: u64) {
        // SAFETY: the live resources and the open list are the caller's.
        unsafe {
            cmd.SetComputeRootSignature(&self.root);
            cmd.SetPipelineState(&self.pso);
            cmd.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
            cmd.SetComputeRootShaderResourceView(1, directory);
            cmd.SetComputeRootUnorderedAccessView(2, output);
            cmd.Dispatch(1, 1, 1);
        }
    }
}

pub(in crate::dxr) fn uav_barrier() -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }),
        },
        ..Default::default()
    }
}

fn pipeline(device: &ID3D12Device) -> Option<&'static Pipeline> {
    static PIPELINE: OnceLock<Option<Pipeline>> = OnceLock::new();
    PIPELINE.get_or_init(|| Pipeline::new(device).map_err(|error| {
        tracing::warn!(%error, "RT GPU scene sample pipeline unavailable");
    }).ok()).as_ref()
}

/// Built instance records captured immediately before their native reader.
/// The GPU checks the walk result and rewrites this buffer on the same list.
pub struct Membership {
    pub(crate) buffer: ID3D12Resource,
    pub(crate) address: u64,
    pub(crate) active_mask: u32,
}

impl Membership {
    /// # Safety
    /// Order the source TLAS and raw page mapping before this command. The
    /// caller binds the heap with the raw windows starting at `heap_base`
    /// and the matching `directory`, and retains their resources
    /// and this membership through the recording fence.
    pub unsafe fn record(
        device: &ID3D12Device, list: &ID3D12GraphicsCommandList, directory: u64, heap_base: u32,
        address: u64, active_mask: u32,
    ) -> Result<Self> {
        anyhow::ensure!(address != 0 && address.is_multiple_of(256) && directory != 0,
            "invalid visibility scene address");
        anyhow::ensure!(matches!(active_mask, COMPACT_INSTANCE_ACTIVE | NEAR_FAR_INSTANCE_ACTIVE),
            "unknown visibility instance filter");
        let pipeline = pipeline(device).context("no visibility scene scan pipeline")?;
        let output = crate::dxr::native::buffer(
            &device.cast()?, u64::from(HEADER_BYTES + CAPACITY * RECORD_BYTES), D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
        )?;
        let constants = [address as u32, (address >> 32) as u32, heap_base];
        // SAFETY: the title buffers and their heap are live and ordered by
        // the caller. The output transitions for the queue-side rewrite.
        unsafe {
            list.ResourceBarrier(&[uav_barrier()]);
            pipeline.dispatch(list, &constants, directory, output.GetGPUVirtualAddress());
            list.ResourceBarrier(&[transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
        }
        Ok(Self { buffer: output, address, active_mask })
    }
}
