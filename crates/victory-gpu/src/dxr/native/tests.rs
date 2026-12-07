use super::*;
use crate::indirect::tests::WarpHarness;

#[cfg(feature = "diagnostics")]
mod surface;

const BLAS: u64 = 0x4000;
const COMPACT: u64 = 0x5000;
const TLAS: u64 = 0x6000;
const VERTICES: u64 = 0x7000;
const IDENTITY: [f32; 12] = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];

pub(super) fn request(dest: u64, top: bool, flags: u32) -> BuildDesc {
    BuildDesc {
        dest, inputs: super::super::Inputs { top, count: 1, flags, pointers: false, descs: 0 },
        source: if flags & PERFORM_UPDATE != 0 { dest } else { 0 }, scratch: 0,
    }
}

pub(super) fn triangle() -> Geometry {
    Geometry::Triangles {
        flags: 0, transform: 0, index_format: DXGI_FORMAT_UNKNOWN.0 as u32,
        vertex_format: DXGI_FORMAT_R32G32B32_FLOAT.0 as u32, indices: 0, vertices: 3,
        index_buffer: 0, vertex_buffer: VERTICES, vertex_stride: 12,
    }
}

pub(super) fn instance(bottom_level: u64) -> Instance {
    Instance { transform: IDENTITY, id_and_mask: 0x5a00_0007, contribution_and_flags: 4, bottom_level }
}

#[test]
fn an_instance_rewrites_only_its_address() {
    let input = Instance { contribution_and_flags: 0x0100_0004, ..instance(BLAS) };
    let mut bytes = Vec::new();
    for v in input.transform {
        bytes.extend(v.to_le_bytes());
    }
    bytes.extend(input.id_and_mask.to_le_bytes());
    bytes.extend(input.contribution_and_flags.to_le_bytes());
    bytes.extend(input.bottom_level.to_le_bytes());
    assert_eq!(Instance::parse(&bytes[..60]), None);
    let parsed = Instance::parse(&bytes).unwrap();
    assert_eq!(parsed, input);
    let output = parsed.host(0x20_0000).unwrap();
    assert_eq!(output.Transform, input.transform);
    assert_eq!(output._bitfield1, input.id_and_mask);
    assert_eq!(output._bitfield2, input.contribution_and_flags);
    assert_eq!(output.AccelerationStructure, 0x20_0000);
}

#[test]
fn geometry_resolution_checks_the_complete_strided_range() {
    let mut seen = Vec::new();
    let host = host_geometry(triangle(), &mut |at, len, align| {
        seen.push((at, len, align));
        Ok(0x9000)
    }).unwrap();
    assert_eq!(seen, [(VERTICES, 36, 4)]);
    // SAFETY: the triangle input set this union member.
    let triangle = unsafe { host.Anonymous.Triangles };
    assert_eq!(triangle.VertexBuffer.StartAddress, 0x9000);
    assert_eq!(triangle.VertexBuffer.StrideInBytes, 12);
    assert!(host_geometry(Geometry::Boxes { flags: 0, count: u64::MAX, boxes: 16, stride: 24 },
        &mut |_, _, _| panic!("overflowing input must not resolve")).is_err());
}

const RAYS: usize = 17;
const RESULT_BYTES: u64 = (RAYS * size_of::<[u32; 8]>()) as u64;
const VERTEX_BYTES: u64 = 36;

pub(super) fn vertices(t: f32) -> [f32; 9] {
    [-1., -1., t, 0., 1., t, 1., -1., t]
}

fn software_queries(t: f32) -> [[u32; 8]; RAYS] {
    use victory_shader::bvh::{self, Ray};
    use std::ops::Range;

    // Two triangle leaves under one 32-bit box node. Each is a separate
    // geometry in the native build and retains its geometry index.
    let mut box_node = [0; 28];
    box_node[..4].copy_from_slice(&[8, 16, bvh::NONE, bvh::NONE]);
    let mut triangles = [[0; 28]; 2];
    for (n, z) in [t, t + 1.].into_iter().enumerate() {
        box_node[4 + n * 6..10 + n * 6]
            .copy_from_slice(&[-1., -1., z, 1., 1., z].map(f32::to_bits));
        triangles[n][..9].copy_from_slice(&vertices(z).map(f32::to_bits));
        triangles[n][15] = 9; // I weighs input vertex 1, J input vertex 2.
    }

    let query = |lane, origin_y, limits: Range<f32>, flags, mask| {
        let miss = [0; 8];
        if mask & 0x5a == 0 {
            return miss;
        }
        let mut ray = Ray::new([0., origin_y, 0.], [0., 0., 1.], limits.end);
        let mut hit = miss;
        for pointer in bvh::intersect(&box_node, 5, &ray, true) {
            if pointer == bvh::NONE {
                continue;
            }
            let geometry = ((pointer >> 3) - 1) as usize;
            let [distance, denom, u, v] =
                bvh::intersect(&triangles[geometry], pointer & 7, &ray, true).map(f32::from_bits);
            let front = denom > 0.;
            let (distance, u, v) = (distance / denom, u / denom, v / denom);
            if !limits.contains(&distance) || distance >= ray.extent
                || flags & 0x10 != 0 && !front || flags & 0x20 != 0 && front
            {
                continue;
            }
            let forced = flags & 1 != 0;
            let cull_field = match lane {
                15 if geometry == 0 => -1,
                15 => 1,
                16 => -1,
                _ => 0,
            };
            let signed_word = (denom.to_bits() >> 16) as i16;
            let accepts = u > 0.25 && lane != 5 && lane != 9
                && !(matches!(lane, 2 | 10) && geometry == 0)
                && i32::from(signed_word) * cull_field >= 0;
            if forced || accepts {
                ray.extent = distance;
                hit = [1, 7, 0, geometry as u32, 0, distance.to_bits(), u.to_bits(), v.to_bits()];
                if flags & 4 != 0 {
                    break;
                }
            }
        }
        hit
    };

    [
        query(0, 0., 0.0..10.0, 0, 0x5a),
        query(1, 0., 0.0..10.0, 0, 0x80),
        query(2, 0., 0.0..10.0, 0, 0x5a),
        query(3, 0., 5.0..10.0, 0, 0x5a),
        query(4, 0., 0.0..1.0, 0, 0x5a),
        query(5, 0., 0.0..10.0, 1, 0x5a),
        query(6, -0.75, 0.0..10.0, 0, 0x5a),
        query(7, 0., 0.0..10.0, 0x10, 0x5a),
        query(8, 0., 0.0..10.0, 0x20, 0x5a),
        query(9, 0., 0.0..10.0, 0, 0x5a),
        query(10, 0., 0.0..10.0, 4, 0x5a),
        query(11, 0., 2.0..10.0, 0, 0x5a),
        query(12, 0., 3.0..10.0, 0, 0x5a),
        query(13, 0., 0.0..3.0, 0, 0x5a),
        query(14, 0., 3.0..3.0, 0, 0x5a),
        query(15, 0., 0.0..10.0, 2, 0x5a),
        query(16, 0., 0.0..10.0, 2, 0x5a),
    ]
}

pub(super) struct Query {
    device: ID3D12Device5,
    views: ID3D12DescriptorHeap,
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
    output: ID3D12Resource,
    back: ID3D12Resource,
    bytes: u64,
}

impl Query {
    pub(super) fn new(device: &ID3D12Device5, mut cs: victory_shader::emit::HostShader, bytes: u64) -> Result<Option<Self>> {
        use victory_shader::emit::{host, validator::Validator};
        let mut validator = match Validator::load(Validator::default_path().as_deref()) {
            Ok(validator) => validator,
            Err(e) => {
                eprintln!("DXR query assertion skipped: DXIL validator unavailable ({e})");
                return Ok(None);
            }
        };
        validator.validate(&mut cs.dxil).map_err(anyhow::Error::msg)?;
        let (root, pso) = host::Host { device: device.cast()? }.compute_pipeline(&cs)
            .map_err(anyhow::Error::msg)?;
        // SAFETY: shader-visible views filled only after the previous test fence.
        let views = unsafe { device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: 2,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        })? };
        Ok(Some(Self {
            device: device.clone(), views, root, pso,
            output: buffer(device, bytes, D3D12_HEAP_TYPE_DEFAULT, UAV)?,
            back: buffer(device, bytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?,
            bytes,
        }))
    }

    fn record(&self, list: &ID3D12GraphicsCommandList4, top: Option<&Structure>) {
        self.record_bound(list, top, &[]);
    }

    pub(super) fn record_bound(&self, list: &ID3D12GraphicsCommandList4, top: Option<&Structure>, slots: &[u32]) {
        // SAFETY: the caller keeps the PSO, TLAS and buffers through the
        // fence. The preceding build made the TLAS visible on this list.
        unsafe {
            if let Some(top) = top {
                self.device.CreateShaderResourceView(None::<&ID3D12Resource>, Some(&D3D12_SHADER_RESOURCE_VIEW_DESC {
                    Format: DXGI_FORMAT_UNKNOWN,
                    ViewDimension: D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE,
                    Shader4ComponentMapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
                    Anonymous: D3D12_SHADER_RESOURCE_VIEW_DESC_0 {
                        RaytracingAccelerationStructure: D3D12_RAYTRACING_ACCELERATION_STRUCTURE_SRV { Location: top.address() },
                    },
                }), self.views.GetCPUDescriptorHandleForHeapStart());
                list.SetDescriptorHeaps(&[Some(self.views.clone())]);
            }
            list.SetComputeRootSignature(&self.root);
            list.SetPipelineState(&self.pso);
            if !slots.is_empty() {
                list.SetComputeRoot32BitConstants(0, slots.len() as u32, slots.as_ptr().cast(), 0);
            }
            list.SetComputeRootUnorderedAccessView(1, gpu(&self.output));
            list.Dispatch(1, 1, 1);
            list.ResourceBarrier(&[crate::host::transition(&self.output, UAV, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&self.back, 0, &self.output, 0, self.bytes);
            list.ResourceBarrier(&[crate::host::transition(&self.output, D3D12_RESOURCE_STATE_COPY_SOURCE, UAV)]);
        }
    }

    pub(super) fn read<const N: usize, const COUNT: usize>(&self) -> [[u32; N]; COUNT] {
        assert_eq!(self.bytes as usize, size_of::<[[u32; N]; COUNT]>());
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the test waited for the complete copy into the readback buffer.
        unsafe {
            self.back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: self.bytes as usize }), Some(&mut mapped)).unwrap();
            let value = mapped.cast::<[[u32; N]; COUNT]>().read_unaligned();
            self.back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            value
        }
    }

    fn check(&self, t: f32) {
        let words = self.read::<8, RAYS>();
        let expected = software_queries(t);
        assert_eq!(expected.map(|hit| hit[0]), [1, 0, 1, 0, 0, 1, 0, 1, 0, 0, 1, 1, 1, u32::from(t < 3.), 0, 1, 0]);
        assert_eq!(expected[2][3], 1);
        assert_eq!(expected[10][3], 1);
        assert_eq!(expected[12][3], u32::from(t < 3.));
        assert_eq!(expected[12][5], 3.0_f32.to_bits());
        assert_eq!(expected[15][3], 1);
        for (lane, (got, expected)) in words.into_iter().zip(expected).enumerate() {
            assert_eq!(got, expected, "ray {lane}, nearest triangle at {t}");
        }
    }
}

#[test]
fn builds_updates_and_compacts_native_structures() -> Result<()> {
    let Some(mut gpu) = WarpHarness::on(false) else {
        eprintln!("DXR test skipped: no hardware D3D12 device");
        return Ok(());
    };
    let mut builder = match Builder::new(&gpu.device) {
        Ok(value) => value,
        Err(e) => {
            eprintln!("DXR test skipped: {e}");
            return Ok(());
        }
    };
    let query = Query::new(&builder.device, victory_shader::emit::host::ray_query_probe(), RESULT_BYTES)?;
    let list: ID3D12GraphicsCommandList4 = gpu.list.cast()?;
    let scene = |z| {
        let mut data = [0.; 18];
        data[..9].copy_from_slice(&vertices(z));
        data[9..].copy_from_slice(&vertices(z + 1.));
        upload(&builder.device, &data)
    };
    let (near, far) = (scene(2.)?, scene(3.)?);
    let resolve = |buffer: &ID3D12Resource, at, len| {
        (len == VERTEX_BYTES && [VERTICES, VERTICES + VERTEX_BYTES].contains(&at))
            .then(|| (buffer.clone(), at - VERTICES))
    };
    let flags = ALLOW_COMPACTION | ALLOW_UPDATE;
    let mut second = triangle();
    if let Geometry::Triangles { vertex_buffer, .. } = &mut second {
        *vertex_buffer += VERTEX_BYTES;
    }
    let geometry = [triangle(), second];
    let bottom_request = |dest, flags| {
        let mut desc = request(dest, false, flags);
        desc.inputs.count = geometry.len() as u32;
        desc
    };
    // SAFETY: each list is open, its inputs are in GENERIC_READ, and this
    // test retains the decoded ranges and recording through its fence.
    let (bottom, top) = unsafe {
        (builder.build(&list, bottom_request(BLAS, flags), BuildInput::Bottom(&geometry),
            |at, len| resolve(&near, at, len), true)?,
         builder.build(&list, request(TLAS, true, ALLOW_UPDATE), BuildInput::Top(&[instance(BLAS)]),
            |_, _| None, false)?)
    };
    let first_tlas = builder.get(TLAS).unwrap();
    if let Some(q) = &query { q.record(&list, Some(&first_tlas)); }
    gpu.submit_and_wait();
    if let Some(q) = &query { q.check(2.); }
    let size = bottom.compacted_size.as_ref().unwrap();
    // SAFETY: the query is complete and the list is open again.
    let compact = unsafe { builder.compact(&list, COMPACT, size)? };
    let original = builder.get(BLAS).unwrap();
    let compacted = builder.get(COMPACT).unwrap();
    assert_ne!(original.address(), compacted.address());
    assert!(compacted.size <= original.size);
    // SAFETY: the compacted source is ordered on the same list and has
    // ALLOW_UPDATE. Vertex positions changed while topology stayed the same.
    let (update, top_update) = unsafe {
        (builder.build(&list, bottom_request(COMPACT, flags | PERFORM_UPDATE), BuildInput::Bottom(&geometry),
            |at, len| resolve(&far, at, len), false)?,
         builder.build(&list, request(TLAS, true, ALLOW_UPDATE | PERFORM_UPDATE), BuildInput::Top(&[instance(COMPACT)]),
            |_, _| None, false)?)
    };
    let second_tlas = builder.get(TLAS).unwrap();
    assert_ne!(first_tlas.address(), second_tlas.address());
    let first_instances = top._instances.as_ref().unwrap();
    let second_instances = top_update._instances.as_ref().unwrap();
    assert_eq!(first_instances.resource(), second_instances.resource());
    assert_ne!(first_instances.address(), second_instances.address());
    assert!(Arc::ptr_eq(&first_tlas.bottom_levels[0], &original));
    assert!(!Arc::ptr_eq(&second_tlas.bottom_levels[0], &compacted));
    builder.forget(BLAS);
    // SAFETY: the query was completed above. An obsolete result is refused
    // before recording any GPU command.
    assert!(unsafe { builder.compact(&list, BLAS, size) }.is_err());
    if let Some(q) = &query { q.record(&list, Some(&second_tlas)); }
    gpu.submit_and_wait();
    if let Some(q) = &query { q.check(3.); }
    // SAFETY: all submitted work on this device has completed.
    unsafe { gpu.device.GetDeviceRemovedReason()? };
    drop((bottom, top, compact, update, top_update));
    eprintln!("DXR native builds, compaction and updates ran; inline query checked: {}", query.is_some());
    Ok(())
}

#[test]
fn native_batch_keeps_scratch_and_compacted_size_slots_disjoint() -> Result<()> {
    let Some(mut gpu) = WarpHarness::on(false) else {
        eprintln!("DXR batch test skipped: no hardware D3D12 device");
        return Ok(());
    };
    let mut builder = match Builder::new(&gpu.device) {
        Ok(builder) => builder,
        Err(error) => {
            eprintln!("DXR batch test skipped: {error}");
            return Ok(());
        }
    };
    let list: ID3D12GraphicsCommandList4 = gpu.list.cast()?;
    let input = upload(&builder.device, &vertices(2.))?;
    let scratch = Arc::new(MutexScratch::default());
    builder.scratch = Some(scratch.clone());
    builder.postbuild = Some(PostbuildBatch::new(&builder.device, 2)?);
    let geometry = [triangle(); 64];
    let prepare = |dest, geometry: &[Geometry]| {
        let mut desc = request(dest, false, ALLOW_COMPACTION);
        desc.inputs.count = geometry.len() as u32;
        builder.prepare_build(desc, PreparedInput::Bottom(geometry),
            |_, at, len| (at == VERTICES && len == VERTEX_BYTES).then(|| (input.clone(), 0)), true, None)
    };
    let first = prepare(BLAS, &geometry[..1])?;
    let second = prepare(COMPACT, &geometry)?;
    let first_scratch = first.args.ScratchAccelerationStructureData;
    let second_scratch = second.args.ScratchAccelerationStructureData;
    assert!(second_scratch > first_scratch);
    assert!(second_scratch.is_multiple_of(ALIGN));
    // SAFETY: this open list owns both disjoint scratch and output ranges,
    // and the readback and recording owners remain alive through its fence.
    let (a, b) = unsafe {
        let a = builder.record_prepared(&list, first);
        let b = builder.record_prepared(&list, second);
        let batch = builder.postbuild.as_ref().unwrap();
        copy_compacted_sizes(&list, &batch.output, &batch.readback, batch.used.get());
        (a, b)
    };
    gpu.submit_and_wait();
    let a = a.compacted_size.as_ref().unwrap();
    let b = b.compacted_size.as_ref().unwrap();
    assert_eq!((a.offset, b.offset), (0, 8));
    // SAFETY: the submit above completed both compacted-size writes and the copy.
    let (a, b) = unsafe { (a.bytes()?, b.bytes()?) };
    assert!(b > a, "the native sizes should distinguish one and 64 geometries");
    scratch.begin_batch();
    let (buffer, offset) = scratch.acquire(&builder.device, ALIGN)?;
    assert_eq!(super::gpu(&buffer) + offset, first_scratch);
    Ok(())
}

#[test]
fn gpu_instances_bind_the_captured_blas_generation() -> Result<()> {
    let Some(mut gpu) = WarpHarness::on(false) else {
        eprintln!("DXR test skipped: no hardware D3D12 device");
        return Ok(());
    };
    let mut builder = match Builder::new(&gpu.device) {
        Ok(value) => value,
        Err(e) => {
            eprintln!("DXR test skipped: {e}");
            return Ok(());
        }
    };
    let Some(query) = Query::new(&builder.device, victory_shader::emit::host::ray_query_probe(), RESULT_BYTES)?
    else { return Ok(()) };
    let list: ID3D12GraphicsCommandList4 = gpu.list.cast()?;
    let console = (1 << 35) | BLAS;
    let old_data = upload(&builder.device, &vertices(2.))?;
    let latest_data = upload(&builder.device, &vertices(3.))?;
    let mut build = request(TLAS, true, 0);
    build.inputs.count = 2;
    let inactive = instance(0).host(0)?;
    let active = instance(console).host(console)?;
    let absent = instance(console + 256).host(console + 256)?;
    let input = buffer(&builder.device, 256, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COPY_DEST)?;
    let upload = upload(&builder.device, &[inactive, active, inactive, absent])?;
    // SAFETY: this test owns the resources and orders each producer and
    // consumer on the same list. All recording tokens survive submission.
    let (old, latest, decoy, valid, invalid) = unsafe {
        let make = |builder: &mut Builder, address, data: &ID3D12Resource| {
            builder.build(&list, request(address, false, 0), BuildInput::Bottom(&[triangle()]),
                |at, len| (at == VERTICES && len == VERTEX_BYTES).then(|| (data.clone(), 0)), false)
        };
        let old = make(&mut builder, console, &old_data)?;
        let latest = make(&mut builder, console, &latest_data)?;
        let decoy = make(&mut builder, (1 << 34) | BLAS, &old_data)?;
        list.CopyBufferRegion(&input, 0, &upload, 0, 256);
        list.ResourceBarrier(&[crate::host::transition(&input, D3D12_RESOURCE_STATE_COPY_DEST,
            D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE)]);
        let valid = builder.rewrite_instances(&list, build.inputs, &input, 0)?;
        let invalid = builder.rewrite_instances(&list, build.inputs, &input, 128)?;
        (old, latest, decoy, valid, invalid)
    };
    let latest_blas = builder.get(console).unwrap();
    builder.forget(console);
    gpu.submit_and_wait();
    // SAFETY: the rewrite fence completed.
    let valid = unsafe { valid.validate()? };
    let error = unsafe { invalid.validate() }.err().context("missing BLAS was accepted")?;
    assert!(error.to_string().starts_with("1 TLAS instances"));
    drop((old, latest, decoy));
    // SAFETY: the validated buffer and its native generations are ready.
    let top = unsafe { builder.build(&list, build, BuildInput::TopGpu(&valid), |_, _| None, false)? };
    let generation = builder.get(TLAS).unwrap();
    assert_eq!(generation.bottom_levels.len(), 1);
    assert!(Arc::ptr_eq(&generation.bottom_levels[0], &latest_blas));
    query.record(&list, Some(&generation));
    gpu.submit_and_wait();
    let words = query.read::<8, RAYS>();
    assert_eq!(words[0][..6], [1, 7, 1, 0, 0, 3.0_f32.to_bits()]);
    assert_eq!(words[1][0], 0);
    // SAFETY: the test waited for every submission.
    unsafe { gpu.device.GetDeviceRemovedReason()? };
    drop(top);
    eprintln!("DXR GPU instance rewrite checked exact generation, inactive slot and missing BLAS rejection");
    Ok(())
}

#[test]
fn procedural_query_preserves_the_inclusive_zero_endpoint() -> Result<()> {
    use victory_shader::emit::host::ray_query_endpoint_probe;
    const RAYS: usize = 10;
    const BYTES: u64 = size_of::<[[u32; 4]; RAYS]>() as u64;
    const STRIDE: u64 = size_of::<[f32; 6]>() as u64;
    let Some(mut gpu) = WarpHarness::on(false) else {
        eprintln!("DXR test skipped: no hardware D3D12 device");
        return Ok(());
    };
    let mut builder = match Builder::new(&gpu.device) {
        Ok(value) => value,
        Err(e) => {
            eprintln!("DXR test skipped: {e}");
            return Ok(());
        }
    };
    let (Some(native), Some(software)) = (
        Query::new(&builder.device, ray_query_endpoint_probe(true), BYTES)?,
        Query::new(&builder.device, ray_query_endpoint_probe(false), BYTES)?,
    ) else { return Ok(()) };
    let bounds: [[f32; 6]; 2] = [[-1., -1., -0.125, 1., 1., 0.125], [-1., -1., 0.875, 1., 1., 1.125]];
    let bounds = upload(&builder.device, &bounds)?;
    let geometry = [VERTICES, VERTICES + STRIDE].map(|boxes| Geometry::Boxes {
        flags: 0, count: 1, boxes, stride: STRIDE,
    });
    let mut bottom = request(BLAS, false, 0);
    bottom.inputs.count = geometry.len() as u32;
    let mut instance = Instance { id_and_mask: 0x0100_0007, ..instance(BLAS) };
    instance.transform[11] = 2.;
    let list: ID3D12GraphicsCommandList4 = gpu.list.cast()?;
    // SAFETY: inputs and results live through the submit fence. The BLAS
    // build barrier orders the TLAS build and both precede the query.
    let (bottom, top) = unsafe {
        (builder.build(&list, bottom, BuildInput::Bottom(&geometry), |at, len| {
            (len == STRIDE && [VERTICES, VERTICES + STRIDE].contains(&at))
                .then(|| (bounds.clone(), at - VERTICES))
        }, false)?,
        builder.build(&list, request(TLAS, true, 0), BuildInput::Top(&[instance]), |_, _| None, false)?)
    };
    native.record(&list, Some(&builder.get(TLAS).unwrap()));
    software.record(&list, None);
    gpu.submit_and_wait();
    let expected = software.read::<4, RAYS>();
    let actual = native.read::<4, RAYS>();
    assert_eq!(expected.map(|row| row[0]), [1, 0, 1, 1, 0, 1, 0, 1, 0, 0]);
    assert_eq!(expected.map(|row| row[1]), [0, 0, 1, 1, 0, 0, 0, 1, 0, 0]);
    assert_eq!(expected[0][2], 0.0_f32.to_bits());
    assert_eq!(expected[2][2], 1.0_f32.to_bits());
    for (lane, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        assert_eq!(actual, expected, "ray {lane}");
    }
    // SAFETY: all submitted work on this device has completed.
    unsafe { builder.device.GetDeviceRemovedReason()? };
    drop((bottom, top));
    eprintln!("Procedural RayQuery and GPU software walk agreed on {RAYS} rays");
    Ok(())
}

#[test]
fn visibility_query_reads_instances_and_primitives_from_the_bound_scene() -> Result<()> {
    use crate::pandora_native_heap::{BufferKind, BufferWindow, NativeHeap, NullTemplates, RAW_WINDOW_BASE, SlotView};
    use crate::pandora_native_rec::{ResourceId, TrackedResource};
    use victory_shader::emit::host::ray_query_visibility_probe;
    const RAYS: usize = 12;
    const COPIED_BLAS: u64 = 0x30000;
    const GPU_BLAS: u64 = 0x31000;
    const FAR_TLAS: u64 = 0x50000;
    const INVALID_BLAS: u64 = 0x60000;
    const PAGE: u64 = 1 << 16;
    const NODES: u32 = 5;
    const OUT_OF_RANGE: u32 = 48;
    let Some(mut gpu) = WarpHarness::on(false) else {
        eprintln!("DXR test skipped: no hardware D3D12 device");
        return Ok(());
    };
    let mut builder = match Builder::new(&gpu.device) {
        Ok(value) => value,
        Err(e) => {
            eprintln!("DXR test skipped: {e}");
            return Ok(());
        }
    };
    let bytes = (RAYS * size_of::<u32>()) as u64;
    let (Some(native), Some(software)) = (
        Query::new(&builder.device, ray_query_visibility_probe(true), bytes)?,
        Query::new(&builder.device, ray_query_visibility_probe(false), bytes)?,
    ) else { return Ok(()) };
    let mut words = [0u32; (NODES as usize + 1) * 16];
    words[0] = 0x8000_0006;
    words[1] = NODES;
    words[12] = 13;
    words[15] = 9;
    words[16..20].copy_from_slice(&[24, 32, 0, 40]);
    for (n, z) in [0., 1.].into_iter().enumerate() {
        let b = 20 + 6 * n;
        let box_z = if n == 0 { 8. } else { z };
        words[b..b + 6].copy_from_slice(&[-1., -1., box_z, 1., 1., box_z].map(f32::to_bits));
        let leaf = 48 + n * 16;
        words[leaf..leaf + 9].copy_from_slice(&vertices(z).map(f32::to_bits));
        words[leaf + 15] = 9;
    }
    words[5 * 16] = f32::NAN.to_bits();
    words[6 * 16 - 1] = 9;
    let bytes = words.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let mut instances = [
        Instance { id_and_mask: 0x0100_0007, ..instance(GPU_BLAS) },
        Instance { id_and_mask: 0x0200_0003, ..instance(COPIED_BLAS) },
    ];
    for desc in &mut instances {
        desc.transform[11] = 2.;
    }
    let active = std::array::from_fn::<_, 2, _>(|i| VisibilityInstance {
        instance: instances[i], subtree: Some([13, 32][i]), cull: [1, -1][i],
        source_pointer: 0, source_words: [0; 2],
    });
    let inactive = VisibilityInstance {
        instance: instance(0), subtree: None, cull: 0, source_pointer: 0, source_words: [0; 2],
    };
    let instances = [inactive, active[0], inactive, active[1]];
    let mut top = request(TLAS, true, ALLOW_COMPACTION | ALLOW_UPDATE);
    top.inputs.count = instances.len() as u32;
    let list: ID3D12GraphicsCommandList4 = gpu.list.cast()?;
    let leaves = super::streamed::leaves(&bytes, 13)?;
    assert_eq!(leaves.guarded, 1);
    assert_eq!((leaves.zero_links, leaves.nan_misses), (1, 1));
    let decoder = SubtreeDecoder::new(&builder.device)?;
    let heap = NativeHeap::with_directory(&gpu.device, NullTemplates::default(), 2)?;
    let lease = heap.pin_tables().context("native view heap unavailable")?;
    let upload = upload(&builder.device, &words)?;
    let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
    let source = buffer(&builder.device, PAGE, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
    let backing = TrackedResource::buffer(ResourceId::next(), 1, source.clone());
    let window = BufferWindow { offset: 0, bytes: PAGE, backing_bytes: PAGE, address: 0, stride: 0, kind: BufferKind::Raw };
    let view = SlotView::buffer(&backing, &window, true).expect("fixed raw page in the test");
    assert!(heap.append_raw_window(1, view));
    let directory = upload_directory(&builder.device, GPU_BLAS / PAGE)?;
    // SAFETY: all inputs come from immutable snapshots and the recording
    // tokens are retained through the fence. The source and copied address
    // are published on the same queue as the builds that consume them.
    let (bottom, device_bottom, top_recording, decoded) = unsafe {
        let desc = request(BLAS, false, 0);
        let bottom = builder.publish_visibility_streamed(&list, desc, &[13, 32, 13], &bytes)?;
        assert_eq!(bottom.len(), 2);
        assert!(builder.copy_visibility_streamed(COPIED_BLAS, BLAS));
        // A bad new source must remove all previous roots at that address,
        // including a root which prepared successfully in the same batch.
        assert!(builder.publish_visibility_streamed(&list, desc, &[13, OUT_OF_RANGE], &bytes).is_err());
        assert!(builder.structures.keys().all(|key| key.console != BLAS));
        list.ResourceBarrier(&[crate::host::transition(&source, UAV, copy_dest)]);
        list.CopyBufferRegion(&source, GPU_BLAS % PAGE, &upload, 0, bytes.len() as u64);
        list.ResourceBarrier(&[crate::host::transition(&source, copy_dest, UAV)]);
        list.SetDescriptorHeaps(&lease.heaps().map(Some));
        let decoded = decoder.record(&list, super::gpu(&directory), RAW_WINDOW_BASE, GPU_BLAS, 13, NODES)?;
        let device_bottom = builder.publish_visibility_decoded(&list, request(GPU_BLAS, false, 0),
            std::slice::from_ref(&decoded))?;
        (bottom, device_bottom, builder.build_visibility_top(&list, top, &instances, true)?, decoded)
    };
    let top_generation = builder.get(TLAS).unwrap();
    assert_ne!(top_generation.bottom_levels[0].address(), top_generation.bottom_levels[1].address());
    drop(top_generation);
    let mut changed = instances;
    changed.swap(0, 1);
    let mut update = top;
    update.inputs.flags |= PERFORM_UPDATE;
    update.source = TLAS;
    // SAFETY: all inputs are resident and ordered on this list. The builder
    // must reject the different active slot set before it records a refit.
    let result = unsafe { builder.build_visibility_top(&list, update, &changed, false) };
    assert_eq!(result.err().context("refit changed active slots")?.to_string(), "incompatible AS update");
    let original = builder.visibility_scene(TLAS).unwrap();
    assert!(original.bind(&lease).is_err());
    let back = buffer(&builder.device, 16, D3D12_HEAP_TYPE_READBACK, copy_dest)?;
    // SAFETY: the pending builds and both dispatch conditions are ordered
    // on this list. Each referenced resource lives through the fence.
    let (valid, invalid, bad_decode, bad_bottom, far) = unsafe {
        let valid = builder.bind_visibility_dispatch(&list, &lease, &[TLAS, TLAS])?;
        let condition = valid.condition().context("missing visibility predicate")?;
        assert_eq!(valid.indices().count(), 4);
        list.SetPredication(condition, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        let indices = valid.indices().take(2).collect::<Vec<_>>();
        native.record_bound(&list, None, &indices[..2]);
        list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);

        let bad_decode = decoder.record(&list, super::gpu(&directory), RAW_WINDOW_BASE, GPU_BLAS, OUT_OF_RANGE, NODES)?;
        let bad_bottom = builder.publish_visibility_decoded(&list, request(INVALID_BLAS, false, 0),
            std::slice::from_ref(&bad_decode))?;
        let far_instance = VisibilityInstance { instance: instance(INVALID_BLAS), subtree: Some(OUT_OF_RANGE),
            cull: 0, source_pointer: 0, source_words: [0; 2] };
        let far = builder.build_visibility_top(&list, request(FAR_TLAS, true, 0), &[far_instance], false)?;
        let invalid = builder.bind_visibility_dispatch(&list, &lease, &[TLAS, FAR_TLAS])?;
        let rejected = invalid.condition().context("missing visibility predicate")?;
        list.SetPredication(rejected, 0, D3D12_PREDICATION_OP_NOT_EQUAL_ZERO);
        software.record(&list, None);
        list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        for (index, condition) in [condition, rejected].into_iter().enumerate() {
            let predicate = D3D12_RESOURCE_STATE_PREDICATION;
            let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
            list.ResourceBarrier(&[crate::host::transition(condition, predicate, source)]);
            list.CopyBufferRegion(&back, index as u64 * 8, condition, 0, 8);
            list.ResourceBarrier(&[crate::host::transition(condition, source, predicate)]);
        }
        (valid, invalid, bad_decode, bad_bottom, far)
    };
    gpu.submit_and_wait();
    // SAFETY: the recording that wrote the two 64-bit flags has completed.
    unsafe {
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped))?;
        assert_eq!(*(mapped.cast::<[u64; 2]>()), [1, 0]);
        back.Unmap(0, None);
    }
    let mut expected = software.read::<1, RAYS>().map(|r| r[0]);
    assert_eq!(expected, [1, 0, 1, 0, 0, 1, 0, 0, 0, 1, 1, 0]);
    // Both rays hit the full triangle. The short ray cannot enter its
    // source box, while the longer ray can still commit the hit at zero.
    let source_box = [-1., -1., 8., 1., 1., 8.];
    let reaches = |origin_z, extent| {
        use victory_shader::bvh::{NONE, Ray, boxes};
        let ray = Ray::new([0., 0., origin_z], [0., 0., 1.], extent);
        boxes(&[24, NONE, NONE, NONE], &[source_box; 4], &ray, false)[0] != NONE
    };
    assert!(reaches(0., 10.));
    assert!(!reaches(-1., 2.));
    expected[5] = 0;
    assert_eq!(native.read::<1, RAYS>().map(|r| r[0]), expected);
    // SAFETY: the compacted size's fence completed and this list is open.
    let compact = unsafe { builder.compact(&list, TLAS, top_recording.compacted_size.as_ref().unwrap())? };
    let scene = builder.visibility_scene(TLAS).unwrap();
    assert_ne!(original.address(), scene.address());
    // SAFETY: the scene and all its GPU checks are from this timeline.
    let compact_bound = unsafe { builder.bind_visibility_dispatch(&list, &lease, &[TLAS])? };
    let scene_slots = compact_bound.indices().collect::<Vec<_>>();
    assert_eq!(scene_slots.len(), 2);
    assert_ne!(Some(scene_slots[0]), valid.indices().next());
    assert_ne!(scene_slots[0], 0);
    gpu.submit_and_wait();
    builder.forget(COPIED_BLAS);
    assert!(builder.visibility_scene(TLAS).is_none());
    builder.forget(GPU_BLAS);
    builder.forget(TLAS);
    drop((bottom, device_bottom, top_recording, original, compact, scene, decoded, invalid, bad_decode, bad_bottom, far));
    // SAFETY: the native heap lease and paired snapshots stay live through
    // the dispatch. Their ownership pins the compacted TLAS and leaf data.
    unsafe {
        list.SetDescriptorHeaps(&lease.heaps().map(Some));
        list.SetPredication(compact_bound.condition().unwrap(), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
    }
    native.record_bound(&list, None, &scene_slots[..2]);
    // SAFETY: clear the predicate before submitting a fresh test list.
    unsafe { list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO) };
    gpu.submit_and_wait();
    assert_eq!(native.read::<1, RAYS>().map(|r| r[0]), expected);
    // SAFETY: all submitted work on this device has completed.
    unsafe { builder.device.GetDeviceRemovedReason()? };
    drop((compact_bound, valid, lease));
    eprintln!("Procedural visibility matched the software reference on {RAYS} rays, including the source-box gate");
    Ok(())
}

fn upload_directory(device: &ID3D12Device5, page: u64) -> Result<ID3D12Resource> {
    let mut entries = vec![[0u32; 2]; page as usize + 1];
    entries[page as usize] = [1, 0];
    upload(device, &entries)
}

#[cfg(feature = "diagnostics")]
#[test]
fn publishes_split_membership_before_the_consuming_dispatch() -> Result<()> {
    use crate::pandora_native_heap::{BufferKind, BufferWindow, NativeHeap, NullTemplates, RAW_WINDOW_BASE, SlotView};
    use crate::pandora_native_rec::{ResourceId, TrackedResource};
    use streamed::NEAR_FAR_INSTANCE_ACTIVE;
    use victory_shader::emit::{host::ray_query_visibility_probe, validator::Validator};
    use victory_shader::emit::VISIBILITY_INSTANCE_BYTES;
    const PAGE: u64 = 1 << 16;
    const NEAR: u64 = 3 * PAGE;
    const FAR: u64 = NEAR + 4096;
    const EMPTY_BLAS: u64 = FAR + 4096;
    const INFINITE_BLAS: u64 = EMPTY_BLAS + 4096;
    const INFINITE_TOP: u64 = INFINITE_BLAS + 4096;
    const ROOTS: [u32; 3] = [8, 16, 28];
    const SOURCE_FLAGS: u32 = NEAR_FAR_INSTANCE_ACTIVE | (1 << 29);
    const SOURCE_CONTROL: u32 = 2 << 24;
    const INSTANCE_TABLE: u64 = 4 * VISIBILITY_INSTANCE_BYTES as u64;
    let Some(mut gpu) = WarpHarness::on(false) else { return Ok(()) };
    let Ok(mut builder) = Builder::new(&gpu.device) else { return Ok(()) };
    if Validator::load(Validator::default_path().as_deref()).is_err()
        || crate::streamline::device_shader_model(&gpu.device).is_none_or(|model| model < (6, 6)) {
        return Ok(());
    }
    let Some(query) = Query::new(&builder.device, ray_query_visibility_probe(true), 48)? else { return Ok(()) };
    let Some(infinite_query) = Query::new(&builder.device, ray_query_visibility_probe(true), 48)? else { return Ok(()) };
    let Some(refit_query) = Query::new(&builder.device, ray_query_visibility_probe(true), 48)? else { return Ok(()) };
    let mut blas = [0u32; 64];
    blas[..2].copy_from_slice(&[0x8000_0006, 3]);
    for (index, node) in blas[16..48].chunks_exact_mut(16).enumerate() {
        node[..9].copy_from_slice(&vertices(index as f32).map(f32::to_bits));
        node[15] = 9;
    }
    blas[48..52].fill(u32::MAX);
    let mut empty_blas = [0; 80];
    empty_blas[..blas.len()].copy_from_slice(&blas);
    // The third link finds another degenerate triangle on a mapped page
    // outside the declared structure. The fourth link's page is absent.
    // The first link looks like an instance participating only in the
    // compact walk. The paired walk returns to its stack.
    empty_blas[48..52].copy_from_slice(&[14, 0x10007, 32, 0x2008]);
    empty_blas[28] = streamed::COMPACT_INSTANCE_ACTIVE;
    let blas = blas.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let blas_source = super::upload(&builder.device, &empty_blas)?;
    let mut infinite = [0u32; 64];
    infinite[..2].copy_from_slice(&[0x8000_0006, 3]);
    infinite[16..20].copy_from_slice(&[24, u32::MAX, u32::MAX, u32::MAX]);
    infinite[20..26].copy_from_slice(&[-1., -1., 1., 1., 1., 1.].map(f32::to_bits));
    // The box names kind zero with a degenerate selector. The source walk
    // advances to kind one at the same address, which can hit at zero.
    infinite[51..60].copy_from_slice(&[f32::INFINITY, 1., 1., -1., 1., 1., -1., -1., 1.].map(f32::to_bits));
    infinite[60] = streamed::PAIRED_TRIANGLE;
    infinite[63] = 9 << 8;
    let infinite_source = super::upload(&builder.device, &infinite)?;
    let zero = super::upload(&builder.device, &[0u32])?;
    let mut scene = [0u32; 160];
    scene[..2].copy_from_slice(&[6, 9]);
    scene[12] = 12;
    scene[16..20].copy_from_slice(&[22, 38, 54, 70]);
    for (node, root) in scene[32..].chunks_exact_mut(32).zip([ROOTS[0], ROOTS[1], ROOTS[2], 32]) {
        node[12..16].copy_from_slice(&[NEAR_FAR_INSTANCE_ACTIVE, 0, root, (BLAS >> 8) as u32]);
        node[16..28].copy_from_slice(&[0_f32, 0., -2., 1., 0., 0., 0., 1., 0., 0., 0., 1.].map(f32::to_bits));
    }
    // The fourth entry participates and names an unpublished root. Its
    // origin always becomes non-finite, so it must occupy an inactive slot.
    scene[144] = f32::INFINITY.to_bits();
    scene[44] = SOURCE_FLAGS;
    scene[45] = SOURCE_CONTROL;
    scene[46] |= 1 << 31;
    scene[111] = (EMPTY_BLAS >> 8) as u32;
    let near_source = super::upload(&builder.device, &scene)?;
    scene[78] = 24; // Far walk asks for a root absent from this BLAS generation.
    let far_source = super::upload(&builder.device, &scene)?;
    let copy_dest = D3D12_RESOURCE_STATE_COPY_DEST;
    let source = buffer(&builder.device, PAGE, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
    let heap = NativeHeap::with_directory(&gpu.device, NullTemplates::default(), 2)?;
    let lease = heap.pin_tables().context("native view heap unavailable")?;
    let backing = TrackedResource::buffer(ResourceId::next(), 1, source.clone());
    let window = BufferWindow { offset: 0, bytes: PAGE, backing_bytes: PAGE, address: 0, stride: 0, kind: BufferKind::Raw };
    assert!(heap.append_raw_window(1, SlotView::buffer(&backing, &window, true).unwrap()));
    let directory = upload_directory(&builder.device, NEAR / PAGE)?;
    let list: ID3D12GraphicsCommandList4 = gpu.list.cast()?;
    let decoder = SubtreeDecoder::new(&builder.device)?;
    let snapshotter = super::generation::Snapshotter::new(&builder.device)?;
    let back = buffer(&builder.device, 48 + INSTANCE_TABLE + 28, D3D12_HEAP_TYPE_READBACK, copy_dest)?;
    // SAFETY: copying, scanning, publishing and dispatching all use the
    // same open list. The array of tokens keeps each input and output alive.
    let _recordings = unsafe {
        use crate::host::transition;
        list.ResourceBarrier(&[transition(&source, UAV, copy_dest)]);
        list.CopyBufferRegion(&source, 0, &near_source, 0, size_of_val(&scene) as u64);
        list.CopyBufferRegion(&source, FAR - NEAR, &far_source, 0, size_of_val(&scene) as u64);
        list.CopyBufferRegion(&source, EMPTY_BLAS - NEAR, &blas_source, 0, size_of_val(&empty_blas) as u64);
        list.CopyBufferRegion(&source, INFINITE_BLAS - NEAR, &infinite_source, 0, size_of_val(&infinite) as u64);
        list.ResourceBarrier(&[transition(&source, copy_dest, UAV)]);
        list.SetDescriptorHeaps(&lease.heaps().map(Some));
        let source_directory = super::gpu(&directory);
        let snapshot = snapshotter.record(&list, source_directory, RAW_WINDOW_BASE, EMPTY_BLAS, 3, None)?;
        let unchanged = snapshotter.record(&list, source_directory, RAW_WINDOW_BASE, EMPTY_BLAS, 3, Some(&snapshot))?;
        let bottoms = builder.publish_visibility_streamed(&list, request(BLAS, false, 0), &ROOTS, &blas)?;
        let empty = decoder.record_for(&list, super::gpu(&directory), RAW_WINDOW_BASE, EMPTY_BLAS, ROOTS[2], 3, true,
            NEAR_FAR_INSTANCE_ACTIVE, None)?;
        let strict = decoder.record(&list, super::gpu(&directory), RAW_WINDOW_BASE, EMPTY_BLAS, ROOTS[2], 3)?;
        let empty_build = builder.publish_visibility_decoded(&list, request(EMPTY_BLAS, false, 0), std::slice::from_ref(&empty))?;
        let near = Membership::record(&gpu.device, &gpu.list, super::gpu(&directory), RAW_WINDOW_BASE, NEAR, NEAR_FAR_INSTANCE_ACTIVE)?;
        let far = Membership::record(&gpu.device, &gpu.list, super::gpu(&directory), RAW_WINDOW_BASE, FAR, NEAR_FAR_INSTANCE_ACTIVE)?;
        let mut desc = request(NEAR, true, 0);
        desc.inputs.count = 4;
        // Query the second view, which starts past the first instance table
        // and must still address the common leaves relative to that view.
        let scenes = [(BuildDesc { dest: FAR, ..desc }, &far), (desc, &near)];
        let tops = builder.build_visibility_tops_from_membership(&list, &scenes, &Default::default())?;
        let far_level = builder.get(FAR).context("missing far scene")?;
        let near_level = builder.get(NEAR).context("missing near scene")?;
        let (Some(visibility::Payload::Metadata { buffer: far_meta, offset: 0, .. }),
            Some(visibility::Payload::Metadata { buffer: near_meta, offset: INSTANCE_TABLE, .. })) =
            (&far_level.visibility, &near_level.visibility) else { anyhow::bail!("unexpected metadata views") };
        assert_eq!(far_meta, near_meta);
        let accepted = builder.bind_visibility_dispatch(&list, &lease, &[NEAR])?;
        let rejected = builder.bind_visibility_dispatch(&list, &lease, &[NEAR, FAR])?;
        let indices = accepted.indices().collect::<Vec<_>>();
        list.SetPredication(accepted.condition().unwrap(), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        query.record_bound(&list, None, &indices[..2]);
        list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        for (index, condition) in [accepted.condition().unwrap(), rejected.condition().unwrap()].into_iter().enumerate() {
            list.ResourceBarrier(&[transition(condition, D3D12_RESOURCE_STATE_PREDICATION, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            list.CopyBufferRegion(&back, index as u64 * 8, condition, 0, 8);
        }
        for (index, root) in [&empty, &strict].into_iter().enumerate() {
            list.CopyBufferRegion(&back, 16 + index as u64 * 16, &root.ready, 0, 16);
        }
        let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
        let copy_source = D3D12_RESOURCE_STATE_COPY_SOURCE;
        list.ResourceBarrier(&[transition(near_meta, srv, copy_source)]);
        list.CopyBufferRegion(&back, 48, near_meta, INSTANCE_TABLE, INSTANCE_TABLE);
        list.ResourceBarrier(&[transition(near_meta, copy_source, srv)]);
        let infinite = decoder.record(&list, super::gpu(&directory), RAW_WINDOW_BASE, INFINITE_BLAS, 13, 3)?;
        list.CopyBufferRegion(&back, 48 + INSTANCE_TABLE, infinite.subtree().triangles, 40, 8);
        let infinite_build = builder.publish_visibility_decoded(&list, request(INFINITE_BLAS, false, ALLOW_UPDATE),
            std::slice::from_ref(&infinite))?;
        let mut inst = instance(INFINITE_BLAS);
        inst.transform[11] = 2.;
        inst.id_and_mask = 0xff00_0000;
        let infinite_top = builder.build_visibility_top(&list, request(INFINITE_TOP, true, 1),
            &[VisibilityInstance { instance: inst, subtree: Some(13), cull: 0,
                source_pointer: 0, source_words: [0; 2] }], false)?;
        let infinite_bound = builder.bind_visibility_dispatch(&list, &lease, &[INFINITE_TOP])?;
        let indices = infinite_bound.indices().collect::<Vec<_>>();
        list.SetPredication(infinite_bound.condition().unwrap(), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        infinite_query.record_bound(&list, None, &indices[..2]);
        list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        // A producer can overwrite the address without changing its
        // membership key or size. The current reader must refuse that
        // cached generation before its TLAS can be queried.
        list.ResourceBarrier(&[transition(&source, UAV, copy_dest)]);
        list.CopyBufferRegion(&source, EMPTY_BLAS - NEAR + 12, &blas_source, 0, 4);
        list.CopyBufferRegion(&source, INFINITE_BLAS - NEAR + 240, &zero, 0, 4);
        list.ResourceBarrier(&[transition(&source, copy_dest, UAV)]);
        let changed = snapshotter.record(&list, source_directory, RAW_WINDOW_BASE, EMPTY_BLAS, 3, Some(&snapshot))?;
        let changed_top = builder.build_visibility_tops_from_membership(&list, &[(desc, &near)],
            &[(EMPTY_BLAS, changed.clone())].into_iter().collect())?;
        let changed_bound = builder.bind_visibility_dispatch(&list, &lease, &[NEAR])?;
        let condition = changed_bound.condition().context("missing changed-source predicate")?;
        list.ResourceBarrier(&[transition(condition, D3D12_RESOURCE_STATE_PREDICATION, copy_source)]);
        list.CopyBufferRegion(&back, 56 + INSTANCE_TABLE, condition, 0, 8);
        list.CopyBufferRegion(&back, 64 + INSTANCE_TABLE, &unchanged, 0, 4);
        // The only live leaf disappeared. The refit preserves its active
        // AABB slot with a point box whose degenerate triangle always misses.
        let refit = decoder.record_for(&list, source_directory, RAW_WINDOW_BASE, INFINITE_BLAS, 13, 3,
            true, NEAR_FAR_INSTANCE_ACTIVE, Some(1))?;
        let mut update = request(INFINITE_BLAS, false, ALLOW_UPDATE | PERFORM_UPDATE);
        update.source = INFINITE_BLAS;
        let refit_build = builder.publish_visibility_decoded(&list, update, std::slice::from_ref(&refit))?;
        let refit_top = builder.build_visibility_top(&list, request(INFINITE_TOP, true, 0),
            &[VisibilityInstance { instance: inst, subtree: Some(13), cull: 0,
                source_pointer: 0, source_words: [0; 2] }], false)?;
        let refit_bound = builder.bind_visibility_dispatch(&list, &lease, &[INFINITE_TOP])?;
        let indices = refit_bound.indices().collect::<Vec<_>>();
        list.SetPredication(refit_bound.condition().unwrap(), 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        refit_query.record_bound(&list, None, &indices[..2]);
        list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        list.CopyBufferRegion(&back, 68 + INSTANCE_TABLE, &refit.ready, 0, 8);
        (bottoms, empty, strict, empty_build, tops, accepted, rejected,
            infinite, infinite_build, infinite_top, infinite_bound,
            snapshot, unchanged, changed, changed_top, changed_bound, refit, refit_build, refit_top, refit_bound)
    };
    gpu.submit_and_wait();
    // SAFETY: the predicate readback was written by the completed list.
    unsafe {
        builder.device.GetDeviceRemovedReason()?;
        let mut mapped = std::ptr::null_mut();
        back.Map(0, None, Some(&mut mapped))?;
        assert_eq!(*(mapped.cast::<[u64; 2]>()), [1, 0]);
        assert_eq!(*(mapped.cast::<[u32; 4]>().add(1)), [1, 0, 1, 1]);
        assert_eq!(*(mapped.cast::<[u32; 4]>().add(2)), [0, 2, 0, 0]);
        let source = std::slice::from_raw_parts(mapped.cast::<u32>().add(12), (INSTANCE_TABLE / 4) as usize);
        let records = source.chunks_exact(VISIBILITY_INSTANCE_BYTES as usize / 4);
        let record = records.clone().find(|record| record[2] == 22).context("missing source instance pointer")?;
        assert_eq!(record[3..], [SOURCE_FLAGS, SOURCE_CONTROL, (BLAS >> 8) as u32]);
        let leaf_source = mapped.cast::<[u32; 2]>().byte_add((48 + INSTANCE_TABLE) as usize);
        assert_eq!(*leaf_source, [25, streamed::PAIRED_TRIANGLE]);
        assert_eq!(*mapped.cast::<u64>().byte_add((56 + INSTANCE_TABLE) as usize), 0);
        assert_eq!(*mapped.cast::<u32>().byte_add((64 + INSTANCE_TABLE) as usize), 1);
        assert_eq!(*mapped.cast::<[u32; 2]>().byte_add((68 + INSTANCE_TABLE) as usize), [1, 0]);
        back.Unmap(0, None);
    }
    let hits = query.read::<1, 12>().map(|r| r[0]);
    assert_eq!([hits[0], hits[1], hits[6], hits[8]], [1, 1, 0, 0]);
    let hits = infinite_query.read::<1, 12>().map(|r| r[0]);
    // The source box is reached by the longer ray. The triangle's
    // infinite numerator and denominator produce an accepted t of zero.
    assert_eq!([hits[0], hits[4], hits[8]], [1, 0, 0]);
    assert_eq!(refit_query.read::<1, 12>(), [[0]; 12]);
    eprintln!("DXR published split roots, rejected stale BLAS bytes, and refit a missing leaf as a miss on the same queue");
    Ok(())
}
