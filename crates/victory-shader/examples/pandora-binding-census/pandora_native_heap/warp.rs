//! End to end on WARP: a synthetic "material table" program in console code
//! loads three slot numbers from a buffer it reaches through its descriptor
//! table, and picks a texture and a raw buffer from the view heap and a
//! sampler from the sampler heap by those numbers (heap base + n * 32, or
//! n * 16 for samplers, then a scalar descriptor load), as the title's
//! whole-heap programs do. Translated with the identity ABI, it must
//! read no descriptor record: the native heap holds the views at the
//! console slot numbers, the table lives in the native region after the
//! identity window, and the table's user-data word is its byte offset there.

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::Interface;

use victory_shader::emit::{self, HostShader, host::Host};
use victory_shader::native::{ComputeIo, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource};
use victory_shader::{Container, HwStage, io, resource, spill, structure};

use super::super::Result;

/// User SGPRs: s0 the table, s1 the view heap base, s2 the sampler heap base.
const PROGRAM: &[u32] = &[
    0xBE84_0300, // s_mov_b32 s4, s0
    0xBE85_0380, // s_mov_b32 s5, 0
    0xF408_0502, 0xFA00_0020, // s_load_dwordx4 s[20:23], s[4:5], 32 (table entry 1: the output UAV)
    0xF408_0202, 0xFA00_0000, // s_load_dwordx4 s[8:11], s[4:5], 0 (table entry 0: the material table)
    0xF428_0304, 0xFA00_0000, // s_buffer_load_dwordx4 s[12:15], s[8:11], 0 (texture, buffer, sampler slot)
    0x8F06_850C, // s_lshl_b32 s6, s12, 5
    0x8010_0601, // s_add_u32 s16, s1, s6
    0xBE91_0380, // s_mov_b32 s17, 0
    0xF40C_0608, 0xFA00_0000, // s_load_dwordx8 s[24:31], s[16:17], 0 (texture descriptor from the heap)
    0x8F07_850D, // s_lshl_b32 s7, s13, 5
    0x8012_0701, // s_add_u32 s18, s1, s7
    0xBE93_0380, // s_mov_b32 s19, 0
    0xF408_0909, 0xFA00_0000, // s_load_dwordx4 s[36:39], s[18:19], 0 (buffer descriptor from the heap)
    0x8F03_840E, // s_lshl_b32 s3, s14, 4
    0x8028_0302, // s_add_u32 s40, s2, s3
    0xBEA9_0380, // s_mov_b32 s41, 0
    0xF408_0814, 0xFA00_0000, // s_load_dwordx4 s[32:35], s[40:41], 0 (sampler from the sampler heap)
    0x7E00_02F0, // v_mov_b32 v0, 0.5
    0x7E02_02F0, // v_mov_b32 v1, 0.5
    0xBF8C_0070, // s_waitcnt vmcnt(0) lgkmcnt(0)
    0xF09C_0108, 0x0106_0600, // image_sample_lz v6, v[0:1], s[24:31], s[32:35] dmask:0x1 2D
    0xE030_0004, 0x8009_0400, // buffer_load_dword v4, off, s[36:39], 0 offset:4
    0xBF8C_3F70, // s_waitcnt vmcnt(0)
    0xE070_0000, 0x8005_0400, // buffer_store_dword v4, off, s[20:23], 0
    0xE070_0004, 0x8005_0600, // buffer_store_dword v6, off, s[20:23], 0 offset:4
    0xBF81_0000, // s_endpgm
];

fn program() -> NativeProgram {
    let param = |root, user_data, slot| RootParam { root, table_offset_dwords: 0, sgprs: 1, base_register: 0, user_data, slot };
    let entry = |kind, table_offset_dwords| UsedResource {
        kind, root: RootType::Table, table_offset_dwords, lower_bound: 0, stride: 0, dwords: 4, user_data: 0, slot: 0,
    };
    NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 8,
        layout: vec![param(RootType::Table, 0, 0), param(RootType::ResourceHeap, 1, 1), param(RootType::SamplerHeap, 2, 2)],
        used: vec![entry(ResourceType::Srv, 0), entry(ResourceType::Uav, 8)],
        io: StageIo::Cs(ComputeIo { rsrc2: 3 << 1, threads: [1, 1, 1] }),
        code: PROGRAM.iter().flat_map(|w| w.to_le_bytes()).collect(),
    }
}

/// The first test views, plus two probes near the identity boundary.
const WINDOW: u32 = 8;
const TABLE: u32 = super::IDENTITY_SLOTS;
const NULL: u32 = super::NULL_SLOT;
const BOUNDED: u32 = 9;

fn translate() -> Result<HostShader> {
    let c = Container { digest: [0; 16], version: (1, 0), parts: Vec::new() };
    let native = program();
    let p = spill::build(&native)?;
    let st = structure::structure(&p)?;
    let r = resource::track(&p, &native.layout, native.stage, Some(&st))?;
    let io = io::raise(&p, &native)?;
    super::configure();
    Ok(emit::with_binding_abi(emit::BindingAbi::NativeHeap, || emit::emit(&c, &native, &p, &st, &io, &r))?)
}

fn err(e: windows::core::Error) -> String {
    e.message().to_string()
}

fn transition(r: &ID3D12Resource, before: D3D12_RESOURCE_STATES, after: D3D12_RESOURCE_STATES) -> D3D12_RESOURCE_BARRIER {
    D3D12_RESOURCE_BARRIER {
        Type: D3D12_RESOURCE_BARRIER_TYPE_TRANSITION,
        Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
        Anonymous: D3D12_RESOURCE_BARRIER_0 {
            Transition: std::mem::ManuallyDrop::new(D3D12_RESOURCE_TRANSITION_BARRIER {
                // SAFETY: a borrowed pointer; the barrier never releases it.
                pResource: unsafe { std::mem::transmute_copy(r) },
                Subresource: D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES,
                StateBefore: before,
                StateAfter: after,
            }),
        },
    }
}

/// Texel `x` of the 2x1 texture at console slot `k`: point sampling at
/// u = 0.5 reads texel 1, linear the mean of both.
fn texel(k: u32, x: u32) -> f32 {
    (100 * (x + 1) + k) as f32
}

/// Runs the program once with this material table and returns the two
/// output dwords.
fn run(host: &Host, shader: &HostShader, root: &ID3D12RootSignature, pso: &ID3D12PipelineState, material: [u32; 4])
    -> Result<[u32; 2]> {
    let dev = &host.device;
    // SAFETY: D3D12 calls with descriptions that outlive them; every
    // resource lives until the fence says the GPU is done.
    unsafe {
        let queue: ID3D12CommandQueue = dev.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default()
        }).map_err(err)?;
        let alloc: ID3D12CommandAllocator = dev.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).map_err(err)?;
        let list: ID3D12GraphicsCommandList = dev.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &alloc, pso).map_err(err)?;
        let fence: ID3D12Fence = dev.CreateFence(0, D3D12_FENCE_FLAG_NONE).map_err(err)?;
        let submit = |value| -> Result<()> {
            list.Close().map_err(err)?;
            queue.ExecuteCommandLists(&[Some(list.cast().map_err(err)?)]);
            queue.Signal(&fence, value).map_err(err)?;
            while fence.GetCompletedValue() < value {
                if let Err(e) = dev.GetDeviceRemovedReason() {
                    return Err(format!("device removed: {}", err(e)).into());
                }
                std::thread::yield_now();
            }
            Ok(())
        };
        let make = |heap: D3D12_HEAP_TYPE, desc: &D3D12_RESOURCE_DESC, state| -> Result<ID3D12Resource> {
            let mut r: Option<ID3D12Resource> = None;
            dev.CreateCommittedResource(&D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() },
                D3D12_HEAP_FLAG_NONE, desc, state, None, &mut r).map_err(err)?;
            Ok(r.ok_or("no resource")?)
        };
        let sample = DXGI_SAMPLE_DESC { Count: 1, Quality: 0 };
        let buffer = |size: u64, flags| D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: size, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
            SampleDesc: sample, Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, Flags: flags, ..Default::default()
        };
        let upload = |bytes: &[u8]| -> Result<ID3D12Resource> {
            let b = make(D3D12_HEAP_TYPE_UPLOAD, &buffer(bytes.len().next_multiple_of(256) as u64, D3D12_RESOURCE_FLAG_NONE),
                D3D12_RESOURCE_STATE_GENERIC_READ)?;
            let mut p = std::ptr::null_mut();
            b.Map(0, None, Some(&mut p)).map_err(err)?;
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), p.cast::<u8>(), bytes.len());
            b.Unmap(0, None);
            Ok(b)
        };
        let words = |w: &[u32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
        let views: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV, NumDescriptors: NULL + 1,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
        }).map_err(err)?;
        let samplers: ID3D12DescriptorHeap = dev.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER, NumDescriptors: 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE, ..Default::default()
        }).map_err(err)?;
        let step = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;
        let sampler_step = dev.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_SAMPLER) as usize;
        let at = |slot: u32| {
            let mut h = views.GetCPUDescriptorHandleForHeapStart();
            h.ptr += slot as usize * step;
            h
        };
        let raw_srv = |n: u32| D3D12_SHADER_RESOURCE_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_SRV_DIMENSION_BUFFER,
            Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_SRV { FirstElement: 0, NumElements: n, StructureByteStride: 0, Flags: D3D12_BUFFER_SRV_FLAG_RAW },
            },
        };
        let mut keep = Vec::new();
        let mut meta = vec![0u8; ((NULL + 1) * emit::NATIVE_META_BYTES) as usize];
        let mut window = |slot, bias: u32, last: u32| {
            let at = (slot * emit::NATIVE_META_BYTES) as usize;
            meta[at..at + 4].copy_from_slice(&bias.to_le_bytes());
            meta[at + 8..at + 12].copy_from_slice(&last.to_le_bytes());
        };
        // The identity window: what the title made at console slots 0..8.
        for k in 0..WINDOW {
            if k % 2 == 0 {
                let tex = make(D3D12_HEAP_TYPE_DEFAULT, &D3D12_RESOURCE_DESC {
                    Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D, Width: 2, Height: 1, DepthOrArraySize: 1, MipLevels: 1,
                    Format: DXGI_FORMAT_R32G32B32A32_FLOAT, SampleDesc: sample, ..Default::default()
                }, D3D12_RESOURCE_STATE_COPY_DEST)?;
                let mut row = vec![0u8; 256];
                for x in 0..2u32 {
                    row[x as usize * 16..x as usize * 16 + 4].copy_from_slice(&texel(k, x).to_le_bytes());
                }
                let up = upload(&row)?;
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&tex),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                };
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&up),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                        PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                            Offset: 0,
                            Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                                Format: DXGI_FORMAT_R32G32B32A32_FLOAT, Width: 2, Height: 1, Depth: 1, RowPitch: 256,
                            },
                        },
                    },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                list.ResourceBarrier(&[transition(&tex, D3D12_RESOURCE_STATE_COPY_DEST,
                    D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
                dev.CreateShaderResourceView(&tex, None, at(k));
                keep.push(up);
                keep.push(tex);
            } else {
                let data: Vec<u32> = (0..4).map(|i| 1000 * k + i).collect();
                let b = upload(&words(&data))?;
                dev.CreateShaderResourceView(&b, Some(&raw_srv(4)), at(k));
                if k == 1 {
                    // The logical raw view begins eight bytes into its host view.
                    window(k, 8, 7);
                } else {
                    window(k, 0, 15);
                }
                keep.push(b);
            }
        }
        // Submit the texture uploads before the dispatch list. The debug
        // layer tracks their final SRV state across the two submissions.
        submit(1)?;
        alloc.Reset().map_err(err)?;
        list.Reset(&alloc, pso).map_err(err)?;
        let edge = upload(&words(&[0, 817, 0, 0]))?;
        dev.CreateShaderResourceView(&edge, Some(&raw_srv(4)), at(TABLE - 1));
        window(TABLE - 1, 0, 15);
        dev.CreateShaderResourceView(&edge, Some(&raw_srv(4)), at(BOUNDED));
        window(BOUNDED, 0, 3);
        keep.push(edge);
        // The persistent descriptors the draw's recipe selects. Entry 0
        // points to the material buffer and entry 1 to the output UAV.
        let table = upload(&words(&material))?;
        dev.CreateShaderResourceView(&table, Some(&raw_srv(4)), at(TABLE));
        window(TABLE, 0, 15);
        keep.push(table);
        let out = make(D3D12_HEAP_TYPE_DEFAULT, &buffer(256, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
            D3D12_RESOURCE_STATE_COMMON)?;
        dev.CreateUnorderedAccessView(&out, None, Some(&D3D12_UNORDERED_ACCESS_VIEW_DESC {
            Format: DXGI_FORMAT_R32_TYPELESS,
            ViewDimension: D3D12_UAV_DIMENSION_BUFFER,
            Anonymous: D3D12_UNORDERED_ACCESS_VIEW_DESC_0 {
                Buffer: D3D12_BUFFER_UAV { NumElements: 4, Flags: D3D12_BUFFER_UAV_FLAG_RAW, ..Default::default() },
            },
        }), at(TABLE + 1));
        window(TABLE + 1, 0, 15);
        // Slot 3 was rewritten while an older recording kept its identity
        // view. The current directory selects the arena replacement.
        let replacement = upload(&words(&[3011, 3012, 3013, 3014]))?;
        dev.CreateShaderResourceView(&replacement, Some(&raw_srv(4)), at(TABLE + 2));
        window(TABLE + 2, 0, 15);
        keep.push(replacement);
        dev.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&raw_srv(4)), at(NULL));
        let page_slots = 1 << emit::NATIVE_PAGE_SHIFT;
        let logical_pages = TABLE / page_slots;
        let mut directory = Vec::new();
        for page in 0..=logical_pages {
            directory.extend_from_slice(&(meta.len() as u32).to_le_bytes());
            for slot in page * page_slots..(page + 1) * page_slots {
                let physical = match slot {
                    3 => TABLE + 2,
                    _ if slot >= TABLE => NULL,
                    _ => slot,
                };
                meta.extend_from_slice(&physical.to_le_bytes());
            }
        }
        meta.resize(emit::NATIVE_INDEX_BASE as usize, 0);
        meta.extend_from_slice(&words(&[NULL, TABLE, TABLE + 1]));
        for (n, filter) in [D3D12_FILTER_MIN_MAG_MIP_POINT, D3D12_FILTER_MIN_MAG_MIP_LINEAR].into_iter().enumerate() {
            let mut h = samplers.GetCPUDescriptorHandleForHeapStart();
            h.ptr += n * sampler_step;
            dev.CreateSampler(&D3D12_SAMPLER_DESC {
                Filter: filter,
                AddressU: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressV: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                AddressW: D3D12_TEXTURE_ADDRESS_MODE_CLAMP,
                MaxLOD: f32::MAX,
                ..Default::default()
            }, h);
        }
        let readback = make(D3D12_HEAP_TYPE_READBACK, &buffer(256, D3D12_RESOURCE_FLAG_NONE), D3D12_RESOURCE_STATE_COPY_DEST)?;
        list.SetDescriptorHeaps(&[Some(views.clone()), Some(samplers.clone())]);
        list.SetComputeRootSignature(root);
        // Recipe data starts at word one. The console expresses the offset
        // in 32-byte units. The whole-heap selectors start at slot zero.
        let mut user = vec![0u32; shader.user_data_dwords().max(1) as usize];
        for u in &shader.user_data {
            if u.root == RootType::Table && u.slot == 0 {
                user[u.index as usize] = 32 + 4 * u.dword;
            }
        }
        list.SetComputeRoot32BitConstants(0, user.len() as u32, user.as_ptr().cast(), 0);
        // Side tables, if the translation asks for any (per-slot stride and
        // address words; zero here: no typed or structured buffer).
        let zeros = vec![0u8; (emit::SLOT_STRIDES_COUNT * 4) as usize];
        let mut params: Vec<u8> = shader.root_srvs.clone();
        params.sort_unstable();
        if !shader.root_cbvs.is_empty() || !shader.root_uavs.is_empty() {
            return Err("the synthetic program asked for root CBVs or UAVs".into());
        }
        for (n, slot) in params.iter().enumerate() {
            let bytes = match *slot {
                emit::SLOT_NATIVE_META => &meta,
                emit::SLOT_NATIVE_DIRECTORY => &directory,
                _ => &zeros,
            };
            let b = upload(bytes)?;
            list.SetComputeRootShaderResourceView(1 + n as u32, b.GetGPUVirtualAddress());
            keep.push(b);
        }
        list.Dispatch(1, 1, 1);
        list.ResourceBarrier(&[transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
        list.CopyBufferRegion(&readback, 0, &out, 0, 16);
        submit(2)?;
        let mut p = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut p)).map_err(err)?;
        let got = std::slice::from_raw_parts(p.cast::<u32>(), 2);
        let result = [got[0], got[1]];
        readback.Unmap(0, None);
        drop(keep);
        Ok(result)
    }
}

pub fn warp(dir: &std::path::Path) -> Result<()> {
    let mut shader = translate()?;
    let mut summary = String::new();
    use std::fmt::Write as _;
    writeln!(summary, "synthetic material-table program: root SRVs {:?}, root UAVs {:?}, user data {:?}",
        shader.root_srvs, shader.root_uavs, shader.user_data)?;
    if shader.root_srvs.contains(&emit::SLOT_DESCRIPTORS) {
        return Err("the identity translation reads console records (t249)".into());
    }
    #[cfg(windows)]
    {
        let mut tools = super::checked::tools()?;
        tools.validator.validate(&mut shader.dxil).map_err(|e| format!("DXIL validation: {e}"))?;
        let path = dir.join("Cs-material-table-native.dxil");
        std::fs::write(&path, &shader.dxil)?;
        let text = super::checked::disassemble(&tools.dxc, &path)?;
        std::fs::write(dir.join("Cs-material-table-native.txt"), &text)?;
        if text.contains("t249,space1") { return Err("the identity translation binds t249".into()); }
        let (handles, computed, nonuniform, samplers) = super::checked::heap_handles(&text);
        writeln!(summary, "validated; {handles} heap handles ({computed} computed index, {nonuniform} non-uniform, {samplers} sampler heap), no t249")?;
    }
    let host = Host::new(true).map_err(|e| format!("WARP: {e}"))?;
    let (root, pso) = host.compute_pipeline(&shader).map_err(|e| format!("pipeline: {e}"))?;
    // (texture slot, buffer slot, sampler slot) -> (buffer dword, texel)
    let cases = [
        ([4, 3, 0, 0], [3012, texel(4, 1).to_bits()]),
        ([6, 5, 1, 0], [5001, ((texel(6, 0) + texel(6, 1)) / 2.0).to_bits()]),
        ([0, 7, 0, 0], [7001, texel(0, 1).to_bits()]),
        // A buffer slot past the heap reads the null slot: zero, as a
        // null console view reads.
        ([2, 2_000_000, 0, 0], [0, texel(2, 1).to_bits()]),
        // The last persistent slot is live. The first snapshot slot also
        // has live data (the material selector itself), but heap-rooted
        // accesses to it must read the null slot.
        ([2, TABLE - 1, 0, 0], [817, texel(2, 1).to_bits()]),
        ([2, TABLE, 0, 0], [0, texel(2, 1).to_bits()]),
        ([2, 1, 0, 0], [1003, texel(2, 1).to_bits()]),
        ([2, BOUNDED, 0, 0], [0, texel(2, 1).to_bits()]),
    ];
    let mut passed = 0;
    for (material, want) in cases {
        let got = run(&host, &shader, &root, &pso, material)?;
        let ok = got == want;
        passed += usize::from(ok);
        writeln!(summary, "material {material:?}: got [{}, {}] want [{}, {}] {}", got[0], f32::from_bits(got[1]),
            want[0], f32::from_bits(want[1]), if ok { "ok" } else { "MISMATCH" })?;
    }
    writeln!(summary, "WARP: {passed} of {} cases passed", cases.len())?;
    // With VICTORY_D3D12_DEBUG=1 (and VICTORY_D3D12_GBV=1): the debug
    // layer's errors, GPU-based validation's included.
    let errors = debug_errors(&host);
    let layered = host.device.cast::<ID3D12InfoQueue>().is_ok();
    writeln!(summary, "debug layer: {layered}; errors: {}", errors.len())?;
    for e in &errors {
        writeln!(summary, "  {e}")?;
    }
    eprint!("{summary}");
    std::fs::write(dir.join(if layered { "native-warp-debug.txt" } else { "native-warp.txt" }), &summary)?;
    if passed != cases.len() || !errors.is_empty() { return Err("WARP results differ or the debug layer reported errors".into()); }
    Ok(())
}

fn debug_errors(host: &Host) -> Vec<String> {
    let Ok(q) = host.device.cast::<ID3D12InfoQueue>() else { return Vec::new() };
    let mut out = Vec::new();
    // SAFETY: reads stored messages into buffers sized by `GetMessage`.
    unsafe {
        for i in 0..q.GetNumStoredMessages() {
            let mut size = 0;
            if q.GetMessage(i, None, &mut size).is_err() || size == 0 {
                continue;
            }
            let mut buf = vec![0u64; size.div_ceil(8)];
            let m = buf.as_mut_ptr().cast::<D3D12_MESSAGE>();
            if q.GetMessage(i, Some(m), &mut size).is_ok() && (*m).Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                let text = std::slice::from_raw_parts((*m).pDescription, (*m).DescriptionByteLength);
                out.push(String::from_utf8_lossy(text).trim_end_matches('\0').to_owned());
            }
        }
    }
    out
}
