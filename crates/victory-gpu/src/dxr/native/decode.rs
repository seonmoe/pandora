//! Materialise a rehydrated subtree on the queue that owns its bytes.
//! Tier 1.1 takes the AABB count on the CPU. Use an upper bound from the
//! source allocation, with inactive slots for unused AABBs. The GPU
//! publishes a predicate alongside the leaf records and bounds. A walk
//! that exhausts its storage or reads invalid data cannot be consumed.

use super::*;
use victory_shader::emit::{
    MEMORY_PAGES, MEMORY_READ_ONLY, VISIBILITY_BOX_BYTES, VISIBILITY_LEAF_BYTES, validator::Validator,
};

const SOURCE: &str = r#"
#define ROOT "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=8, b0), SRV(t0), UAV(u0), UAV(u1), UAV(u2)"
cbuffer Parameters : register(b0) {
    uint address_low, address_high, heap_base, root, nodes, current_reader, active_mask;
    uint active_limit;
}
ByteAddressBuffer directory : register(t0);
RWByteAddressBuffer bounds : register(u0);
RWByteAddressBuffer leaves : register(u1);
RWByteAddressBuffer ready : register(u2);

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

float3 vertex(uint64_t at, inout bool valid) {
    return asfloat(uint3(read_word(at, valid), read_word(at + 4, valid), read_word(at + 8, valid)));
}

float expand(float v, bool upper) {
    float normal = asfloat(0x00800000u);
    if (abs(v) < normal) return upper ? normal : -normal;
    uint bits = asuint(v);
    uint step = (v > 0) == upper ? 1u : 0xffffffffu;
    float next = asfloat(bits + step);
    return upper ? max(next, v + normal) : min(next, v - normal);
}

bool finite_ancestor(uint path, out float3 lo, out float3 hi) {
    lo = hi = 0;
    while (path != 0) {
        float3 a = asfloat(leaves.Load3(path));
        uint4 edge = leaves.Load4(path + 12);
        float3 b = asfloat(edge.xyz);
        if (all(isfinite(a)) && all(isfinite(b))) {
            lo = min(a, b);
            hi = max(a, b);
            return true;
        }
        path = edge.w;
    }
    return false;
}

uint decode(uint slots, uint edges_at, uint visited_at, out uint2 external_links, out uint3 refusal_node, out uint primitives) {
    external_links = 0;
    refusal_node = 0;
    primitives = 0;
    bool valid = true;
    uint64_t base = (uint64_t(address_high) << 32) | address_low;
    uint header = read_word(base, valid);
    uint count = read_word(base + 4, valid);
    if (!valid || (header & 0x8100ffff) != 0x80000006 || count == 0 || count > nodes) return 1;
    uint2 pending[128];
    uint external_ancestors[128];
    pending[0] = uint2(root, 0);
    uint depth = 1, external_depth = 0, edges = 0;
    while (depth != 0) {
        uint2 item = pending[--depth];
        uint kind = item.x & 7;
        uint block = item.x >> 3;
        bool external = block > count || (kind == 5 && block == count);
        if (item.y == 0xffffffff) {
            if (external) --external_depth;
            else {
                uint bit = 1u << (block % 16 * 2 + (kind - 4));
                uint word = visited_at + block / 16 * 4;
                leaves.Store(word, leaves.Load(word) & ~bit);
            }
            continue;
        }
        if (item.x == 0 && item.y != 0) continue;
        if (kind == 7 && item.x != 0xffffffff) continue;
        // The memory lookup takes the low 40 bits of the effective address.
        uint64_t at = (base + uint64_t(block) * 64) & 0xffffffffffull;
        bool have_second_half = true;
        if (external) {
            // External links use the same raw page directory as the
            // software node op. This association is valid at this reader.
            if (current_reader == 0 || item.y == 0) return 2;
            bool mapped = true;
            read_word(at, mapped);
            if (!mapped) {
                ++external_links.y;
                continue;
            }
            ++external_links.x;
            if (kind == 5) read_word(at + 64, have_second_half);
        }
        if (kind == 6) {
            uint flags = read_word(at + 48, valid);
            uint child = read_word(at + 56, valid) & 0x3fffffffu;
            // Both source visibility variants leave the walk on a dead
            // instance. An active nested instance needs its own traversal.
            if (valid && ((flags & active_mask) == 0 || child == 0x3fffffffu)) continue;
            refusal_node = uint3(item.x, flags, child);
            return 3;
        }
        if (block == 0 || kind > 5) {
            refusal_node.x = item.x;
            return 3;
        }
        if (kind >= 4) {
            if (depth == 128) return 4;
            if (external) {
                for (uint ancestor = 0; ancestor < external_depth; ++ancestor) {
                    if (external_ancestors[ancestor] == item.x) return 4;
                }
                external_ancestors[external_depth++] = item.x;
            } else {
                uint bit = 1u << (block % 16 * 2 + (kind - 4));
                uint word = visited_at + block / 16 * 4;
                uint previous = leaves.Load(word);
                if ((previous & bit) != 0) return 4;
                leaves.Store(word, previous | bit);
            }
            // This box remains on the ancestry only while its children
            // are pending. Another path may legitimately reach it later.
            pending[depth++] = uint2(item.x, 0xffffffff);
            for (uint child = 0; child < (have_second_half ? 4u : 2u); ++child) {
                uint link = read_word(at + child * 4, valid);
                if (!valid) return 5;
                if (link == 0xffffffff) continue;
                float3 lo, hi;
                if (kind == 4) {
                    uint64_t box_at = at + 16 + child * 12;
                    uint a = read_word(box_at, valid), b = read_word(box_at + 4, valid), c = read_word(box_at + 8, valid);
                    lo = float3(f16tof32(a & 0xffff), f16tof32(a >> 16), f16tof32(b & 0xffff));
                    hi = float3(f16tof32(b >> 16), f16tof32(c & 0xffff), f16tof32(c >> 16));
                } else {
                    uint64_t box_at = at + 16 + child * 24;
                    lo = vertex(box_at, valid);
                    hi = vertex(box_at + 12, valid);
                }
                if (!valid) return 5;
                if (isnan(lo.x)) continue;
                // Min/max in the source slab handles NaNs on the other
                // axes. Preserve the authored endpoints for that test.
                if (depth == 128 || edges == slots) return 7;
                uint edge = edges_at + edges++ * BOX_BYTES;
                leaves.Store3(edge, asuint(lo));
                leaves.Store4(edge + 12, uint4(asuint(hi), item.y));
                pending[depth++] = uint2(link & LINK_MASK, edge);
            }
        } else {
            uint source_flags = read_word(at + 48, valid);
            if (kind == 0 && (source_flags & PAIRED_TRIANGLE) != 0) {
                if (depth == 128) return 4;
                pending[depth++] = uint2(item.x | 1, item.y);
            }
            uint selectors = read_word(at + 60, valid) >> (kind * 8);
            uint i = selectors & 3, j = (selectors >> 2) & 3;
            if (!valid) return 5;
            if (i == j || i == 3 || j == 3) continue;
            uint map = VERTEX_MAP[kind];
            uint3 offsets = ((map >> (uint3(3 - i - j, i, j) * 4)) & 15) * 12;
            float3 a = vertex(at + offsets.x, valid);
            float3 b = vertex(at + offsets.y, valid);
            float3 c = vertex(at + offsets.z, valid);
            if (!valid) return 5;
            if (any(isnan(a)) || any(isnan(b)) || any(isnan(c))) continue;
            if (primitives == active_limit) return 10;
            if (primitives == slots) return 7;
            float3 lo, hi;
            if (all(isfinite(a)) && all(isfinite(b)) && all(isfinite(c))) {
                lo = min(a, min(b, c));
                hi = max(a, max(b, c));
            } else if (!finite_ancestor(item.y, lo, hi)) return 8;
            lo = float3(expand(lo.x, false), expand(lo.y, false), expand(lo.z, false));
            hi = float3(expand(hi.x, true), expand(hi.y, true), expand(hi.z, true));
            if (!all(isfinite(lo)) || !all(isfinite(hi))) return 9;
            bounds.Store3(primitives * 24, asuint(lo));
            bounds.Store3(primitives * 24 + 12, asuint(hi));
            uint leaf = primitives++ * LEAF_BYTES;
            leaves.Store3(leaf, asuint(a));
            leaves.Store3(leaf + 12, asuint(b));
            leaves.Store4(leaf + 24, uint4(asuint(c), item.y));
            leaves.Store2(leaf + 40, uint2(item.x, source_flags));
        }
    }
    // The full walk can certify that every child misses. Its unused AABBs
    // are already inactive, so this generation can still be published.
    return 0;
}

[RootSignature(ROOT)]
[numthreads(32, 1, 1)]
void main(uint lane : SV_GroupIndex) {
    uint slots = 4 * nodes;
    uint edges_at = slots * LEAF_BYTES;
    uint visited_at = edges_at + slots * BOX_BYTES;
    for (uint i = lane; i < slots; i += 32) {
        // DXR cannot change the active AABB set on update. Missing leaves
        // in that set keep a point box and a degenerate triangle.
        bool active = active_limit != 0xffffffff && i < active_limit;
        bounds.Store3(i * 24, uint3(active ? 0 : 0x7fc00000, 0, 0));
        bounds.Store3(i * 24 + 12, uint3(0, 0, 0));
        if (active) {
            uint leaf = i * LEAF_BYTES;
            leaves.Store4(leaf, 0);
            leaves.Store4(leaf + 16, 0);
            leaves.Store4(leaf + 32, 0);
        }
    }
    for (uint word = lane; word <= nodes / 16; word += 32) leaves.Store(visited_at + word * 4, 0);
    DeviceMemoryBarrierWithGroupSync();
    if (lane == 0) {
        uint2 external_links;
        uint3 refusal_node;
        uint primitives;
        uint refusal = decode(slots, edges_at, visited_at, external_links, refusal_node, primitives);
        ready.Store4(0, uint4(uint(refusal == 0), refusal, external_links));
        ready.Store4(16, uint4(refusal_node, primitives));
    }
}
"#;

pub struct SubtreeDecoder {
    device: ID3D12Device5,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

pub struct DecodedSubtree {
    root: u32,
    slots: u32,
    metadata_bytes: u64,
    aabbs: ID3D12Resource,
    leaves: ID3D12Resource,
    pub(super) ready: ID3D12Resource,
}

pub(super) const SUBTREE_STATUS_BYTES: u64 = 32;

impl DecodedSubtree {
    /// Bounds and leaf records produced by this decoder. The consumer must
    /// predicate its query on `ready` (nonzero means the whole subtree
    /// decoded). Keep this object through the decode and build fences.
    pub(super) fn subtree(&self) -> GpuVisibilitySubtree<'_> {
        GpuVisibilitySubtree {
            root: self.root, count: self.slots, aabbs: &self.aabbs, aabb_offset: 0,
            triangles: &self.leaves, triangle_offset: 0, triangle_bytes: self.metadata_bytes,
        }
    }
}

impl SubtreeDecoder {
    pub fn new(device: &ID3D12Device5) -> Result<Self> {
        let vertices = [0, 1, 2, 3].map(victory_shader::bvh::vertex_map);
        let source = format!("#define PAGE_COUNT {MEMORY_PAGES}u\n#define READ_ONLY {MEMORY_READ_ONLY}u\n\
            #define LINK_MASK {}u\n#define PAIRED_TRIANGLE {}u\n\
            #define LEAF_BYTES {VISIBILITY_LEAF_BYTES}u\n#define BOX_BYTES {VISIBILITY_BOX_BYTES}u\n\
            static const uint VERTEX_MAP[4] = {{{}, {}, {}, {}}};\n{SOURCE}",
            streamed::CHILD_LINK_MASK, streamed::PAIRED_TRIANGLE, vertices[0], vertices[1], vertices[2], vertices[3]);
        let mut code = crate::hlsl::dxc_compile_for("DXR rehydrated subtree", &source, "main", "cs_6_6")
            .context("compile rehydrated subtree decoder")?;
        Validator::load(Validator::default_path().as_deref()).map_err(anyhow::Error::msg)?
            .validate(&mut code).map_err(anyhow::Error::msg)?;
        // SAFETY: the helper carries its root signature. The descriptor
        // borrows the live root and the bytecode during PSO creation.
        let (root, pso) = unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code)?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })?;
            (root, pso)
        };
        Ok(Self { device: device.clone(), root, pso })
    }

    /// # Safety
    /// Record after the rehydration UAV writes and their barrier. Supply
    /// the bound title raw-window heap and its directory VA at this queue
    /// position. Keep the decoder, heap, sources and result through the
    /// recording fence. `nodes` is the authoritative allocation's node
    /// capacity excluding its header. A later source generation requires
    /// new output buffers even if its title address did not change.
    pub unsafe fn record(
        &self, list: &ID3D12GraphicsCommandList4, directory: u64, heap_base: u32,
        address: u64, root: u32, nodes: u32,
    ) -> Result<DecodedSubtree> {
        let both = streamed::COMPACT_INSTANCE_ACTIVE | streamed::NEAR_FAR_INSTANCE_ACTIVE;
        // SAFETY: this method forwards the recording contract unchanged.
        unsafe { self.record_for(list, directory, heap_base, address, root, nodes, false, both, None) }
    }

    /// Also resolves absent external pages for an immediately following
    /// visibility dispatch. The result cannot be reused at another reader.
    ///
    /// # Safety
    /// The directory and source pages must have the same contents as at the
    /// consuming dispatch, in addition to the contract of [`Self::record`].
    /// A refit supplies the original count of active AABBs in its prefix.
    #[allow(clippy::too_many_arguments)]
    pub(super) unsafe fn record_for(
        &self, list: &ID3D12GraphicsCommandList4, directory: u64, heap_base: u32,
        address: u64, root: u32, nodes: u32, current_reader: bool, active_mask: u32,
        active_prefix: Option<u32>,
    ) -> Result<DecodedSubtree> {
        ensure!(address != 0 && address.is_multiple_of(ALIGN) && directory != 0,
            "invalid rehydrated subtree address");
        let slots = nodes.checked_mul(4).context("subtree slot count overflow")?;
        ensure!(active_prefix.is_none_or(|prefix| prefix <= slots), "invalid visibility update prefix");
        let metadata_bytes = u64::from(slots) * u64::from(VISIBILITY_LEAF_BYTES + VISIBILITY_BOX_BYTES);
        let scratch = (u64::from(nodes / 16) + 1) * 4;
        ensure!(nodes != 0 && metadata_bytes + scratch <= u64::from(u32::MAX), "subtree buffers exceed raw offset range");
        let aabbs = buffer(&self.device, u64::from(slots) * 24, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
        let leaves = buffer(&self.device, metadata_bytes + scratch, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
        let ready = buffer(&self.device, SUBTREE_STATUS_BYTES, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
        let constants = [address as u32, (address >> 32) as u32, heap_base, root, nodes, u32::from(current_reader),
            active_mask, active_prefix.unwrap_or(u32::MAX)];
        // SAFETY: the caller supplies the live directory and heap. Outputs
        // are owned by this recording and transitioned for their readers.
        unsafe {
            use crate::host::transition;
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            list.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
            list.SetComputeRootShaderResourceView(1, directory);
            list.SetComputeRootUnorderedAccessView(2, gpu(&aabbs));
            list.SetComputeRootUnorderedAccessView(3, gpu(&leaves));
            list.SetComputeRootUnorderedAccessView(4, gpu(&ready));
            list.Dispatch(1, 1, 1);
            gpu_barriers!(list, ResourceBarrier, &[
                transition(&aabbs, UAV, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
                transition(&leaves, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE),
                transition(&ready, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE),
            ]);
        }
        Ok(DecodedSubtree { root, slots, metadata_bytes, aabbs, leaves, ready })
    }
}
