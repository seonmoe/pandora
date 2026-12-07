use super::*;
use crate::pandora_native_heap::{BufferKind, BufferWindow, NativeHeap, NullTemplates, RAW_WINDOW_BASE, SlotView};
use crate::pandora_native_rec::{ResourceId, TrackedResource};
use victory_shader::bvh::{self, Ray};

const PAGE: u64 = 1 << 16;
const TOP: u64 = 3 * PAGE;
const BOTTOM: u64 = TOP + 4096;
const TRAVERSAL_ROOT: u32 = 13;
const INSTANCES: [u32; 2] = [30, 46];
const LEAVES: [u32; 3] = [24, 32, 40];
const PAIRED: u32 = 1 << 7;
const SAMPLE: u32 = 1 << 10;
const RAYS: usize = 13;
const BYTES: u64 = size_of::<[[u32; 8]; RAYS]>() as u64;

fn node(source: &[u32], pointer: u32) -> [u32; 28] {
    let start = (pointer >> 3) as usize * 16;
    let mut node = [0; 28];
    let count = (source.len() - start).min(node.len());
    node[..count].copy_from_slice(&source[start..start + count]);
    node
}

fn scene() -> ([u32; 112], [u32; 96]) {
    let mut top = [0; 112];
    top[..2].copy_from_slice(&[6, 6]);
    top[12] = TRAVERSAL_ROOT;
    top[16..20].copy_from_slice(&[INSTANCES[0], INSTANCES[1], bvh::NONE, bvh::NONE]);
    let mut bottom = [0; 96];
    bottom[..2].copy_from_slice(&[0x8000_0006, 5]);
    bottom[12] = TRAVERSAL_ROOT;
    bottom[16..20].copy_from_slice(&[LEAVES[0], LEAVES[1], LEAVES[2], bvh::NONE]);
    for (i, dz) in [2_f32, 2.5].into_iter().enumerate() {
        top[20 + i * 6..26 + i * 6].copy_from_slice(&[-1., -1., dz, 4., 1., dz + 8.].map(f32::to_bits));
        let start = (INSTANCES[i] >> 3) as usize * 16;
        let flags = streamed::NEAR_FAR_INSTANCE_ACTIVE | (1 << (24 + i));
        // The first instance allows both faces and flips the reported
        // facing. The second explicitly culls the positive denominator.
        let control = if i == 0 { 3 << 24 } else { 0 };
        top[start + 12..start + 16].copy_from_slice(&[flags, control, TRAVERSAL_ROOT | (1 << 31), (BOTTOM >> 8) as u32]);
        top[start + 16..start + 19].copy_from_slice(&[0., 0., -dz].map(f32::to_bits));
    }
    for (i, (dx, dz, box_z)) in [(0_f32, 0_f32, 0_f32), (0., 1., 1.), (3., 0.5, 8.)].into_iter().enumerate() {
        let box_start = 20 + i * 6;
        bottom[box_start..box_start + 6]
            .copy_from_slice(&[dx - 1., -1., box_z, dx + 1., 1., box_z].map(f32::to_bits));
        let start = (LEAVES[i] >> 3) as usize * 16;
        let a = [dx - 1., -1., dz];
        let b = [dx, 1., dz];
        let c = [dx + 1., -1., dz];
        if i == 0 {
            // Kind zero is a valid, coincident triangle. The source walk
            // advances to kind one without accepting kind zero as a hit.
            for (p, vertex) in [b, a, c, b].into_iter().enumerate() {
                bottom[start + p * 3..start + p * 3 + 3].copy_from_slice(&vertex.map(f32::to_bits));
            }
            bottom[start + 12] = PAIRED | SAMPLE;
            bottom[start + 15] = 9 | (9 << 8);
        } else {
            for (p, vertex) in [a, b, c].into_iter().enumerate() {
                bottom[start + p * 3..start + p * 3 + 3].copy_from_slice(&vertex.map(f32::to_bits));
            }
            bottom[start + 15] = 9;
        }
    }
    (top, bottom)
}

fn software(top: &[u32], bottom: &[u32], [x, y, z, dz, maximum]: [f32; 5], mask: u32) -> [u32; 8] {
    let world = Ray::new([x, y, z], [0., 0., dz], maximum);
    let top_root = top[12];
    let mut hit = [0; 8];
    let mut best = maximum;
    for instance in bvh::intersect(&node(top, top_root), top_root & 7, &world, true) {
        if instance == bvh::NONE { continue; }
        let record = node(top, instance);
        let [flags, control, root, base] = record[12..16].try_into().unwrap();
        if (flags >> 24) & mask == 0 { continue; }
        let mut ray = Ray::new([x, y, z + f32::from_bits(record[18])], [0., 0., dz], best);
        let root = root & 0x3fff_ffff;
        for pointer in bvh::intersect(&node(bottom, root), root & 7, &ray, true) {
            if pointer == bvh::NONE { continue; }
            let triangle = node(bottom, pointer);
            let leaf_flags = triangle[12];
            let leaf = pointer | u32::from(pointer & 7 == 0 && leaf_flags & PAIRED != 0);
            let [numerator, denominator, u, v] = bvh::intersect(&triangle, leaf & 7, &ray, true).map(f32::from_bits);
            let reciprocal = denominator.recip();
            let (distance, u, v) = (numerator * reciprocal, u * reciprocal, v * reciprocal);
            let cull = [1, 0, -1, 0][((control >> 24) & 3) as usize];
            let side = (denominator.to_bits() >> 16) as i16;
        if !(0.0..best).contains(&distance) || i32::from(side) * cull > 0
                || leaf_flags & SAMPLE != 0 && u < 0.25 {
                continue;
            }
            let facing = (0xfe | u32::from(reciprocal > 0.)) ^ ((control >> 25) & 1);
            best = distance;
            ray.extent = distance;
            hit = [1, instance, leaf, base, distance.to_bits(), u.to_bits(), v.to_bits(), facing];
        }
    }
    hit
}

fn skip_test(reason: impl std::fmt::Display) -> Result<()> {
    eprintln!("DXR surface test skipped: {reason}");
    Ok(())
}

fn compare(gpu_decoded: bool) -> Result<()> {
    use victory_shader::emit::host::ray_query_surface_probe;
    let Some(mut gpu) = WarpHarness::on(false) else { return skip_test("no hardware D3D12 device") };
    let mut builder = match Builder::new(&gpu.device) {
        Ok(builder) => builder,
        Err(error) => return skip_test(error),
    };
    if crate::streamline::device_shader_model(&gpu.device).is_none_or(|model| model < (6, 6)) {
        return skip_test("shader model 6.6 unavailable");
    }
    let Some(query) = Query::new(&builder.device, ray_query_surface_probe(), BYTES)?
    else { return skip_test("DXIL validator unavailable") };
    let (top, bottom) = scene();
    let list: ID3D12GraphicsCommandList4 = gpu.list.cast()?;
    let bottom_upload = upload(&builder.device, &bottom)?;
    let top_upload = upload(&builder.device, &top)?;
    let directory = upload_directory(&builder.device, TOP / PAGE)?;
    let source = buffer(&builder.device, PAGE, D3D12_HEAP_TYPE_DEFAULT, UAV)?;
    let heap = NativeHeap::with_directory(&gpu.device, NullTemplates::default(), 2)?;
    let lease = heap.pin_tables().context("native view heap unavailable")?;
    let tracked = TrackedResource::buffer(ResourceId::next(), 1, source.clone());
    let window = BufferWindow { offset: 0, bytes: PAGE, backing_bytes: PAGE, address: 0, stride: 0, kind: BufferKind::Raw };
    assert!(heap.append_raw_window(1, SlotView::buffer(&tracked, &window, true).unwrap()));
    let decoder = SubtreeDecoder::new(&builder.device)?;
    // SAFETY: the inputs are copied and read on the same list. All build,
    // descriptor and dispatch tokens are held through the submit fence.
    let _recordings = unsafe {
        list.ResourceBarrier(&[crate::host::transition(&source, UAV, D3D12_RESOURCE_STATE_COPY_DEST)]);
        list.CopyBufferRegion(&source, 0, &top_upload, 0, size_of_val(&top) as u64);
        list.CopyBufferRegion(&source, BOTTOM - TOP, &bottom_upload, 0, size_of_val(&bottom) as u64);
        list.ResourceBarrier(&[crate::host::transition(&source, D3D12_RESOURCE_STATE_COPY_DEST, UAV)]);
        list.SetDescriptorHeaps(&lease.heaps().map(Some));
        let desc = request(BOTTOM, false, 0);
        let (leaves, decoded) = if gpu_decoded {
            let decoded = decoder.record(&list, super::super::gpu(&directory), RAW_WINDOW_BASE, BOTTOM, TRAVERSAL_ROOT, 5)?;
            let leaves = builder.publish_visibility_decoded(&list, desc, std::slice::from_ref(&decoded))?;
            (leaves, Some(decoded))
        } else {
            let bytes = bottom.into_iter().flat_map(u32::to_le_bytes).collect::<Vec<_>>();
            (builder.publish_visibility_streamed(&list, desc, &[TRAVERSAL_ROOT], &bytes)?, None)
        };
        let members = Membership::record(&gpu.device, &gpu.list, super::super::gpu(&directory), RAW_WINDOW_BASE,
            TOP, streamed::NEAR_FAR_INSTANCE_ACTIVE)?;
        let mut desc = request(TOP, true, 0);
        desc.inputs.count = INSTANCES.len() as u32;
        let top = builder.build_visibility_top_from_membership(&list, desc, &members)?;
        let bound = builder.bind_visibility_dispatch(&list, &lease, &[TOP])?;
        if let Some(predicate) = bound.condition() {
            list.SetPredication(predicate, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        }
        let slots = bound.indices().collect::<Vec<_>>();
        query.record_bound(&list, None, &slots[..2]);
        list.SetPredication(None, 0, D3D12_PREDICATION_OP_EQUAL_ZERO);
        (leaves, decoded, members, top, bound)
    };
    gpu.submit_and_wait();
    // SAFETY: the query and its readback copy completed on this device.
    unsafe { builder.device.GetDeviceRemovedReason()? };
    let actual = query.read::<8, RAYS>();
    let rays = [
        ([0., 0., 0., 1., 10.], 1), ([0., 0., 0., 1., 10.], 3), ([0., 0., 0., 1., 10.], 4),
        ([0., 0., 0., 1., 10.], 2), ([0., 0., 5., -1., 10.], 1), ([0., 0., 5., -1., 10.], 2),
        ([0., 0., 2., 1., 10.], 1), ([0., 0., 0., 1., 2.], 1), ([2., 0., 0., 1., 10.], 1),
        ([0., -0.75, 0., 1., 10.], 1), ([0., 0., 0., 1., 0.], 1), ([3., 0., 2., 1., 1.], 1),
        ([3., 0., 2., 1., 10.], 1),
    ];
    let expected = rays.map(|(ray, mask)| software(&top, &bottom, ray, mask));
    assert_eq!(expected.map(|hit| hit[2]), [25, 25, 0, 0, 32, 32, 25, 0, 0, 32, 0, 0, 40]);
    assert_eq!(expected[5][1], INSTANCES[1]);
    assert_eq!(f32::from_bits(expected[6][4]), 0.);
    for (lane, (actual, expected)) in actual.into_iter().zip(expected).enumerate() {
        for word in [0, 1, 2, 3, 7] {
            assert_eq!(actual[word], expected[word], "ray {lane}, word {word}");
        }
        for word in 4..7 {
            let (actual, expected) = (f32::from_bits(actual[word]), f32::from_bits(expected[word]));
            assert!((actual - expected).abs() <= 1e-6, "ray {lane}, word {word}: {actual} vs {expected}");
        }
    }
    eprintln!("DXR matched all {RAYS} packed software surface hit records (GPU-decoded BLAS: {gpu_decoded})");
    Ok(())
}

#[test]
fn surface_hit_records_match_cpu_published_source_nodes() -> Result<()> {
    compare(false)
}

#[test]
fn surface_hit_records_match_gpu_published_source_nodes() -> Result<()> {
    compare(true)
}
