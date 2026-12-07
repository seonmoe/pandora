//! GPU-resolved descriptors (`super::shader::gpu_descriptors`): a translated
//! program reads the title's view records itself, through the root SRV
//! `SLOT_DESCRIPTORS`, and picks the host's view each record names from
//! `ResourceDescriptorHeap`. Lowered to DXIL, validated by `dxil.dll` when
//! present, and run on the host GPU (with `VICTORY_D3D12_DEBUG=1` and
//! `VICTORY_D3D12_GBV=1`: under the debug layer and GPU-based validation,
//! whose errors fail the test) and WARP.

use super::host::{Dispatch, Host, Root, Stride, View};
use super::{HostShader, lower, validator};
use crate::native::{
    ComputeIo, HwStage, NativeProgram, ResourceType, RootParam, RootType, StageIo, UsedResource,
};
use crate::{ShaderError, io, ir, resource, structure};

/// Lowers a wave32 compute program of one thread with the table of views at
/// s0 and the view heap at s1: a raw SRV at table slot 0, a constant buffer at
/// slot 1, a raw UAV at slot 2 and a 2D texture at slot 3.
fn build(words: &[u32], gpu: bool) -> Result<HostShader, ShaderError> {
    build_with(words, gpu, 0)
}

/// [`build`], the SRV at table slot 0 a structured one of `stride` bytes an
/// element if that is not 0.
fn build_with(words: &[u32], gpu: bool, stride: u32) -> Result<HostShader, ShaderError> {
    build_windows(words, gpu, stride, false)
}

/// [`build_with`], constant buffers read through their windows
/// (`shader::constant_windows`) if `windows`.
fn build_windows(words: &[u32], gpu: bool, stride: u32, windows: bool) -> Result<HostShader, ShaderError> {
    super::shader::GPU_DESCRIPTORS_HERE.set(Some(gpu));
    super::shader::CONSTANTS_PRIMARY_HERE.set(Some(true));
    super::shader::CONSTANT_WINDOWS_HERE.set(Some(windows));
    let param = |root, user_data| RootParam {
        root,
        table_offset_dwords: 0,
        sgprs: 1,
        base_register: 0,
        user_data,
        slot: 0,
    };
    let range = |kind, table_offset_dwords, dwords| UsedResource {
        kind,
        root: RootType::Table,
        table_offset_dwords,
        lower_bound: 0,
        stride: 0,
        dwords,
        user_data: 0,
        slot: 0,
    };
    let native = NativeProgram {
        stage: HwStage::Cs,
        wave64: false,
        vgprs: 32,
        layout: vec![param(RootType::Table, 0), param(RootType::ResourceHeap, 1)],
        used: vec![
            UsedResource { stride, ..range(ResourceType::Srv, 0, 4) },
            range(ResourceType::Cbv, 8, 4),
            range(ResourceType::Uav, 16, 4),
            range(ResourceType::Srv, 24, 8),
        ],
        io: StageIo::Cs(ComputeIo {
            rsrc2: 2 << 1,
            threads: [1, 1, 1],
        }),
        code: words.iter().flat_map(|w| w.to_le_bytes()).collect(),
    };
    let result = (|| {
        let p = ir::build(&native.code, native.wave64, native.vgprs)?;
        let st = structure::structure(&p)?;
        let res = resource::track(&p, &native.layout, native.stage, Some(&st))?;
        let io = io::raise(&p, &native)?;
        let lowered = lower::lower(&lower::Parts {
            native: &native,
            p: &p,
            st: &st,
            io: &io,
            res: &res,
            inputs: Vec::new(),
            outputs: Vec::new(),
            prims: Vec::new(),
            mesh_stride: 0,
        })?;
        Ok(HostShader {
            stage: HwStage::Cs,
            dxil: lowered.dxil,
            user_data: lowered.user_data,
            samplers: lowered.samplers,
            static_samplers: Vec::new(),
            root_cbvs: lowered.root_cbvs,
            root_srvs: lowered.root_srvs,
            root_uavs: lowered.root_uavs,
            root_indexed_views: Vec::new(),
        })
    })();
    super::shader::GPU_DESCRIPTORS_HERE.set(None);
    super::shader::CONSTANTS_PRIMARY_HERE.set(None);
    super::shader::CONSTANT_WINDOWS_HERE.set(None);
    let shader = result?;
    if let Ok(mut v) = validator::Validator::load(validator::Validator::default_path().as_deref()) {
        v.validate(&mut shader.dxil.clone()).expect("DXIL validation failed");
    } else {
        eprintln!("no dxil.dll; validation skipped");
    }
    Ok(shader)
}

/// Reads one dword of each kind of view through the table at s0 and stores
/// them at bytes 0, 4 and 8 of the UAV.
const PROGRAM: &[u32] = &[
    0xBE82_0300, // s_mov_b32 s2, s0
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64 (the UAV)
    0xFA00_0040,
    0xF408_0201, // s_load_dwordx4 s[8:11], s[2:3], 0 (the raw SRV)
    0xFA00_0000,
    0xF408_0301, // s_load_dwordx4 s[12:15], s[2:3], 32 (the constant buffer)
    0xFA00_0020,
    0xF40C_0601, // s_load_dwordx8 s[24:31], s[2:3], 96 (the texture)
    0xFA00_0060,
    0xE030_0000, // buffer_load_dword v4, off, s[8:11], 0
    0x8002_0400,
    0xF420_0146, // s_buffer_load_dword s5, s[12:15], 4
    0xFA00_0004,
    0x7E00_0280, // v_mov_b32 v0, 0
    0x7E02_0280, // v_mov_b32 v1, 0
    0xF000_1108, // image_load v6, v[0:1], s[24:31] dmask:0x1 2D unorm
    0x0006_0600,
    0x7E08_0504, // v_readfirstlane_b32 s4, v4
    0x7E0C_0506, // v_readfirstlane_b32 s6, v6
    0x7E08_0204, // v_mov_b32 v4, s4
    0x7E0A_0205, // v_mov_b32 v5, s5
    0x7E0C_0206, // v_mov_b32 v6, s6
    0xE070_0000, // buffer_store_dword v4, off, s[20:23], 0
    0x8005_0400,
    0xE070_0004, // buffer_store_dword v5, off, s[20:23], 0 offset:4
    0x8005_0500,
    0xE070_0008, // buffer_store_dword v6, off, s[20:23], 0 offset:8
    0x8005_0600,
    0xBF81_0000, // s_endpgm
];

/// A view record as the runtime writes it with GPU-resolved descriptors:
/// tag, view index, generation, then the host's index, the bytes from the
/// host view's first byte to the title view's, the address's low dword, the
/// title view's last byte and its stride word.
fn record(index: u32, bias: u32, last: u32) -> [u32; 8] {
    [u32::from_le_bytes(*b"vVIE"), 7, 1, index, bias, 0, last, 1]
}

#[test]
fn table_descriptors_are_read_from_the_records_with_gpu_descriptors() {
    let gpu = build(PROGRAM, true).expect("translates with GPU-resolved descriptors");
    assert_eq!(gpu.root_srvs, [super::SLOT_DESCRIPTORS]);
    let legacy = build(PROGRAM, false).expect("translates");
    assert!(!legacy.root_srvs.contains(&super::SLOT_DESCRIPTORS));
    // Only view tables change: the user data still holds the table's offset.
    assert_eq!(gpu.user_data.len(), legacy.user_data.len());
    assert!(gpu.dxil != legacy.dxil);
}

/// The host's views lie at indices of their own, not the title's slots: the
/// shader finds each through its record, and raw reads add the record's bias
/// (a constant buffer is a raw view of its whole span plus its offset).
#[test]
fn a_translated_shader_reads_views_through_their_records_on_the_card() {
    let shader = build(PROGRAM, true).expect("translates");
    let decoy = [111u32, 222, 333, 444];
    let span = [5u32, 6, 7, 8, 9, 10, 11, 12];
    let srv = [1000u32, 2000, 3000, 4000];
    let texel = [[42.0f32, 0.0, 0.0, 0.0]];
    let views = [
        View::Buffer { data: &decoy, stride: Stride::Raw },
        View::RawUav(4),
        View::Buffer { data: &span, stride: Stride::Raw },
        View::Buffer { data: &srv, stride: Stride::Raw },
        View::Texture(1, 1, &texel),
    ];
    // Title slot 0 (SRV) is host view 3 at byte 4; slot 1 (the constant
    // buffer) host view 2 at byte 8; slot 2 (UAV) host view 1; slot 3 (the
    // texture) host view 4.
    // (The title's views end at bytes 11, 15 and 15 of their own; a texture
    // has no last byte.)
    let records: Vec<u32> = [record(3, 4, 11), record(2, 8, 15), record(1, 0, 15), record(4, 0, u32::MAX)].concat();
    // The same views, the constant buffer's and the unordered access view's
    // ending after four bytes: the constant read at byte 4 is past the
    // title's view and reads zero though the host's span holds a number
    // there, and the stores at bytes 4 and 8 write nothing.
    let short: Vec<u32> = [record(3, 4, 11), record(2, 8, 3), record(1, 0, 3), record(4, 0, u32::MAX)].concat();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("WARP", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("SKIPPED {label}: no SM 6.6 device ({e})");
                continue;
            }
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
        for (records, want) in [(&records, [2000, 8, 42.0f32.to_bits()]), (&short, [2000, 0, 0])] {
            let dispatch = Dispatch {
                roots: vec![
                    (0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize])),
                    (1, Root::View { srv: true, data: records.clone() }),
                ],
                views: &views,
                samplers: &[],
                groups: [1, 1, 1],
            };
            let got = host.dispatch(&root, &pso, &dispatch).expect("dispatch");
            assert_eq!(got[0][..3], want, "{label}");
        }
        let layered = windows::core::Interface::cast::<windows::Win32::Graphics::Direct3D12::ID3D12InfoQueue>(&host.device).is_ok();
        eprintln!("{label}: records resolved on the card (debug layer: {layered})");
        let errors = host.validation_errors();
        assert!(errors.is_empty(), "{label}: debug layer / GPU-based validation: {errors:?}");
        ran += 1;
    }
    if ran == 0 {
        eprintln!("SKIPPED a_translated_shader_reads_views_through_their_records_on_the_card: no device");
    }
}

/// As [`PROGRAM`], the first load by an index: element 1 of the SRV at
/// table slot 0, its dword at byte 4 of the element.
const INDEXED: &[u32] = &[
    0xBE82_0300, // s_mov_b32 s2, s0
    0xBE83_0380, // s_mov_b32 s3, 0
    0xF408_0501, // s_load_dwordx4 s[20:23], s[2:3], 64 (the UAV)
    0xFA00_0040,
    0xF408_0201, // s_load_dwordx4 s[8:11], s[2:3], 0 (the structured SRV)
    0xFA00_0000,
    0x7E02_0281, // v_mov_b32 v1, 1
    0xE030_2004, // buffer_load_dword v4, v1, s[8:11], 0 idxen offset:4
    0x8002_0401,
    0x7E08_0504, // v_readfirstlane_b32 s4, v4
    0x7E08_0204, // v_mov_b32 v4, s4
    0xE070_0000, // buffer_store_dword v4, off, s[20:23], 0
    0x8005_0400,
    0xBF81_0000, // s_endpgm
];

/// A structured view of placed memory is the host's raw view of the whole
/// window it lies in: the shader finds the element by the stride it knows,
/// moved by the record's bias, and an element past the title's view reads
/// zero. (Read through a structured handle with no bias, the element came
/// from the window's first bytes: another buffer's.)
#[test]
fn a_structured_view_is_read_raw_through_its_window_on_the_card() {
    let shader = build_with(INDEXED, true, 8).expect("translates");
    let window: Vec<u32> = (100..116).collect();
    let decoy = [111u32, 222, 333, 444];
    let texel = [[42.0f32, 0.0, 0.0, 0.0]];
    let views = [
        View::Buffer { data: &decoy, stride: Stride::Raw },
        View::RawUav(4),
        View::Buffer { data: &decoy, stride: Stride::Raw },
        View::Buffer { data: &window, stride: Stride::Raw },
        View::Texture(1, 1, &texel),
    ];
    // The title's view begins at byte 8 of the window (host view 3) and holds
    // four elements of 8 bytes: element 1's dword at byte 4 is the window's
    // byte 20, its sixth dword. With one element only, element 1 is past it.
    let whole: Vec<u32> = [record(3, 8, 31), record(2, 0, 15), record(1, 0, 15), record(4, 0, u32::MAX)].concat();
    let one: Vec<u32> = [record(3, 8, 7), record(2, 0, 15), record(1, 0, 15), record(4, 0, u32::MAX)].concat();
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("WARP", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("SKIPPED {label}: no SM 6.6 device ({e})");
                continue;
            }
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
        for (records, want) in [(&whole, 105u32), (&one, 0)] {
            let dispatch = Dispatch {
                roots: vec![
                    (0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize])),
                    (1, Root::View { srv: true, data: records.clone() }),
                ],
                views: &views,
                samplers: &[],
                groups: [1, 1, 1],
            };
            let got = host.dispatch(&root, &pso, &dispatch).expect("dispatch");
            assert_eq!(got[0][0], want, "{label}");
        }
        let errors = host.validation_errors();
        assert!(errors.is_empty(), "{label}: debug layer / GPU-based validation: {errors:?}");
        ran += 1;
    }
    if ran == 0 {
        eprintln!("SKIPPED a_structured_view_is_read_raw_through_its_window_on_the_card: no device");
    }
}

/// With constant buffer windows (`shader::constant_windows`) the scalar load
/// of the constant buffer at a constant offset is a constant buffer row: the
/// host's view after the span view the record names, one per window of the
/// span (`index + 1 + (bias >> 15)`), from the row the bias names in it. A
/// dword past the title's view reads zero; the raw span view is not read.
#[test]
fn a_constant_buffer_is_read_through_its_window_on_the_card() {
    let shader = build_windows(PROGRAM, true, 0, true).expect("translates");
    let decoy = [111u32, 222, 333, 444];
    // The span read raw holds other numbers than its windows: a raw read would show.
    let span: Vec<u32> = (500..564).collect();
    let first: Vec<u32> = (0..64).map(|k| 1000 + k).collect();
    let second: Vec<u32> = (0..64).map(|k| 2000 + k).collect();
    let srv = [1000u32, 2000, 3000, 4000];
    let texel = [[42.0f32, 0.0, 0.0, 0.0]];
    let views = [
        View::Buffer { data: &decoy, stride: Stride::Raw },
        View::RawUav(4),
        View::Buffer { data: &span, stride: Stride::Raw },
        View::Cbv(&first),
        View::Cbv(&second),
        View::Buffer { data: &srv, stride: Stride::Raw },
        View::Texture(1, 1, &texel),
    ];
    let with = |constant: [u32; 8]| -> Vec<u32> {
        [record(5, 4, 11), constant, record(1, 0, 15), record(6, 0, u32::MAX)].concat()
    };
    // The title's view at byte 16 of window 0 (its row 1): byte 4 of it is the
    // window's dword 5. At byte 16 of window 1 (bias 32,768 + 16): the
    // second window's dword 5. Ending at its byte 3: zero.
    let cases = [
        (with(record(2, 16, 15)), [2000, 1005, 42.0f32.to_bits()]),
        (with(record(2, (1 << 15) + 16, 15)), [2000, 2005, 42.0f32.to_bits()]),
        (with(record(2, 16, 3)), [2000, 0, 42.0f32.to_bits()]),
    ];
    let _one = super::valu_tests::ONE_AT_A_TIME.lock().unwrap_or_else(|e| e.into_inner());
    let mut ran = 0;
    for (label, warp) in [("hardware", false), ("WARP", true)] {
        let host = match Host::new(warp) {
            Ok(host) => host,
            Err(e) => {
                eprintln!("SKIPPED {label}: no SM 6.6 device ({e})");
                continue;
            }
        };
        let (root, pso) = host.compute_pipeline(&shader).expect("compute pipeline");
        for (records, want) in &cases {
            let dispatch = Dispatch {
                roots: vec![
                    (0, Root::Constants(vec![0; shader.user_data_dwords().max(1) as usize])),
                    (1, Root::View { srv: true, data: records.clone() }),
                ],
                views: &views,
                samplers: &[],
                groups: [1, 1, 1],
            };
            let got = host.dispatch(&root, &pso, &dispatch).expect("dispatch");
            assert_eq!(got[0][..3], *want, "{label}");
        }
        let errors = host.validation_errors();
        assert!(errors.is_empty(), "{label}: debug layer / GPU-based validation: {errors:?}");
        ran += 1;
    }
    if ran == 0 {
        eprintln!("SKIPPED a_constant_buffer_is_read_through_its_window_on_the_card: no device");
    }
}
