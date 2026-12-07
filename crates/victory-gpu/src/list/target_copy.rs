//! Copies between a packed engine format and its writable PC representation.
//! The GPU converts only the requested box. The two linear footprints let
//! this work with texture subresources and placed copies, including formats
//! the PC can sample but cannot bind for typed unordered writes.

use super::{COPY_DEST, COPY_SOURCE, CopyLocation};
use crate::host::{Host, HostList, transition};
use std::mem::ManuallyDrop;
use std::sync::OnceLock;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

const SHADER: &str = r#"
#define RS "SRV(t0), UAV(u0), RootConstants(num32BitConstants=6, b0)"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
cbuffer Copy : register(b0) {
    uint width, height, srcPitch, dstPitch, srcFormat, dstFormat;
};

float4 unpack(uint base, uint x) {
    if (srcFormat == 10) {
        uint2 halfs = src.Load2(base + x * 8);
        return f16tof32(uint4(halfs.x & 65535, halfs.x >> 16, halfs.y & 65535, halfs.y >> 16));
    }
    if (srcFormat == 86 || srcFormat == 115) {
        uint v = src.Load(base + (x / 2) * 4) >> ((x % 2) * 16);
        if (srcFormat == 86)
            return float4((v >> 10) & 31, (v >> 5) & 31, v & 31, (v >> 15) & 1) / float4(31, 31, 31, 1);
        return float4((v >> 8) & 15, (v >> 4) & 15, v & 15, (v >> 12) & 15) / 15.0;
    }
    uint v = src.Load(base + x * 4);
    if (srcFormat == 67) {
        float scale = exp2(float(v >> 27) - 24);
        return float4(float3(v & 511, (v >> 9) & 511, (v >> 18) & 511) * scale, 1);
    }
    return float4(v & 255, (v >> 8) & 255, (v >> 16) & 255, v >> 24) / 255.0;
}

uint pack16(float4 c) {
    if (dstFormat == 86) {
        uint4 v = uint4(round(saturate(c) * float4(31, 31, 31, 1)));
        return v.b | (v.g << 5) | (v.r << 10) | (v.a << 15);
    }
    uint4 v = uint4(round(saturate(c) * 15));
    return v.b | (v.g << 4) | (v.r << 8) | (v.a << 12);
}

uint packSharedExponent(float3 color) {
    color = clamp(color, 0, 65408);
    float peak = max(color.r, max(color.g, color.b));
    uint exponent = uint(clamp(floor(log2(max(peak, exp2(-16.0)))) + 16, 0, 31));
    float scale = exp2(24.0 - float(exponent));
    if (exponent < 31 && floor(peak * scale + 0.5) >= 512) {
        ++exponent;
        scale *= 0.5;
    }
    uint3 mantissa = uint3(floor(color * scale + 0.5));
    return mantissa.r | (mantissa.g << 9) | (mantissa.b << 18) | (exponent << 27);
}

[RootSignature(RS)]
[numthreads(64, 4, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    bool packed16 = dstFormat == 86 || dstFormat == 115;
    uint x = packed16 ? id.x * 2 : id.x;
    if (x >= width || id.y >= height) return;
    uint row = id.z * height + id.y;
    float4 c = unpack(row * srcPitch, x);
    uint base = row * dstPitch;
    if (packed16) {
        uint b = x + 1 < width ? pack16(unpack(row * srcPitch, x + 1)) : 0;
        dst.Store(base + id.x * 4, pack16(c) | (b << 16));
    } else if (dstFormat == 67) {
        dst.Store(base + x * 4, packSharedExponent(c.rgb));
    } else if (dstFormat == 10) {
        uint4 v = f32tof16(c);
        dst.Store2(base + x * 8, uint2(v.r | (v.g << 16), v.b | (v.a << 16)));
    } else {
        uint4 v = uint4(round(saturate(c) * 255));
        dst.Store(base + x * 4, v.r | (v.g << 8) | (v.b << 16) | (v.a << 24));
    }
}
"#;

fn pipeline(host: &Host) -> windows::core::Result<&'static (ID3D12RootSignature, ID3D12PipelineState)> {
    static PIPELINE: OnceLock<windows::core::Result<(ID3D12RootSignature, ID3D12PipelineState)>> = OnceLock::new();
    PIPELINE.get_or_init(|| {
        let code = crate::host::compile(SHADER, windows::core::s!("main"), windows::core::s!("cs_5_1"))?;
        // SAFETY: the compiled shader contains the root signature and lives through creation.
        unsafe {
            let root: ID3D12RootSignature = host.device.CreateRootSignature(0, &code)?;
            let pipeline = host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            });
            pipeline.map(|pipeline| (root, pipeline))
        }
    }).as_ref().map_err(Clone::clone)
}

pub(super) fn pair(src: u32, dst: u32) -> bool {
    crate::resource::TARGET_REPRESENTATIONS.contains(&(src, dst))
        || crate::resource::TARGET_REPRESENTATIONS.contains(&(dst, src))
}

pub(super) fn resolve_image(list: &HostList, format: DXGI_FORMAT, width: u64, height: u32) -> Option<ID3D12Resource> {
    let host = crate::host::host()?;
    let shape = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: width,
        Height: height,
        DepthOrArraySize: 1,
        MipLevels: 1,
        Format: format,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        ..Default::default()
    };
    let mut image = None;
    // SAFETY: this allocates fresh device-local storage. The descriptor and out pointer are local.
    unsafe {
        host.device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
            D3D12_HEAP_FLAG_NONE, &shape, D3D12_RESOURCE_STATE_RESOLVE_DEST, None, &mut image,
        ).ok()?;
    }
    let image = image?;
    list.keep(&image);
    Some(image)
}

pub(super) fn subresource(texture: &ID3D12Resource, index: u32) -> CopyLocation {
    CopyLocation {
        resource: texture.as_raw().cast_const().cast(),
        kind: 0,
        footprint: crate::resource::PlacedFootprint::subresource(index),
    }
}

fn footprint(format: DXGI_FORMAT, [width, height, depth]: [u32; 3]) -> Option<(D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32)> {
    let (bytes, _) = crate::resource::element(format.0 as u32)?;
    let row = u32::try_from(bytes.checked_mul(u64::from(width))?).ok()?.checked_next_multiple_of(256)?;
    let size = row.checked_mul(height)?.checked_mul(depth)?;
    Some((D3D12_PLACED_SUBRESOURCE_FOOTPRINT { Offset: 0, Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
        Format: format, Width: width, Height: height, Depth: depth, RowPitch: row,
    } }, size))
}

/// # Safety
/// The location must describe a live resource and select the correct union member.
pub(super) unsafe fn shape(location: &D3D12_TEXTURE_COPY_LOCATION) -> Option<(DXGI_FORMAT, [u32; 3], u32)> {
    match location.Type {
        D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT => {
            // SAFETY: the location selects the footprint union member.
            let layout = unsafe { location.Anonymous.PlacedFootprint }.Footprint;
            Some((layout.Format, [layout.Width, layout.Height, layout.Depth], 1))
        }
        D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX => {
            // SAFETY: the resource is live and the selected member is SubresourceIndex.
            let (desc, index) = unsafe { (location.pResource.as_ref()?.GetDesc(), location.Anonymous.SubresourceIndex) };
            let mip = index.checked_rem(u32::from(desc.MipLevels))?;
            let depth = if desc.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D {
                (u32::from(desc.DepthOrArraySize) >> mip).max(1)
            } else { 1 };
            Some((desc.Format, [(u32::try_from(desc.Width).ok()? >> mip).max(1), (desc.Height >> mip).max(1), depth], desc.SampleDesc.Count))
        }
        _ => None,
    }
}

/// Copy a box between linear footprints. CopyTextureRegion treats two
/// buffer offsets as byte coordinates, so use explicit rows for that case.
fn copy_rows(
    cmd: &ID3D12GraphicsCommandList,
    dst: (&ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, [u32; 3]),
    src: (&ID3D12Resource, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, [u32; 3]),
    extent: [u32; 3],
    texel: u64,
) {
    let offset = |loc: D3D12_PLACED_SUBRESOURCE_FOOTPRINT, at: [u32; 3], y: u32, z: u32| {
        let row = u64::from(at[2] + z) * u64::from(loc.Footprint.Height) + u64::from(at[1] + y);
        loc.Offset + row * u64::from(loc.Footprint.RowPitch) + u64::from(at[0]) * texel
    };
    for z in 0..extent[2] {
        for y in 0..extent[1] {
            // SAFETY: record checked the box; each live buffer covers its footprint.
            unsafe { gpu_command!(cmd, Copy, CopyBufferRegion(dst.0, offset(dst.1, dst.2, y, z), src.0, offset(src.1, src.2, y, z), u64::from(extent[0]) * texel)) };
        }
    }
}

/// Record a conversion for a single-sample copy. The caller has already
/// moved the locations to COPY_SOURCE/COPY_DEST and retains them to retire.
pub(super) fn record(
    list: &HostList, dst: &D3D12_TEXTURE_COPY_LOCATION, at: [u32; 3],
    src: &D3D12_TEXTURE_COPY_LOCATION, region: Option<&D3D12_BOX>,
    formats: (DXGI_FORMAT, DXGI_FORMAT),
) -> Result<(), &'static str> {
    if list.kind == D3D12_COMMAND_LIST_TYPE_COPY {
        return Err("a colour conversion needs a graphics or compute list");
    }
    let host = crate::host::host().ok_or("no host for colour conversion")?;
    // SAFETY: the open list retains both copy resources and their locations match the host ABI.
    let (source, destination) = unsafe { (shape(src), shape(dst)) };
    let (_, source_size, 1) = source.ok_or("unknown source layout")? else { return Err("multisampled conversion source") };
    let (_, dest_size, 1) = destination.ok_or("unknown destination layout")? else { return Err("multisampled conversion destination") };
    let (start, end) = region.map_or(([0; 3], source_size), |b| ([b.left, b.top, b.front], [b.right, b.bottom, b.back]));
    let mut extent = [0; 3];
    for axis in 0..3 {
        extent[axis] = end[axis].checked_sub(start[axis]).ok_or("an inverted source box")?;
        if end[axis] > source_size[axis] || at[axis].checked_add(extent[axis]).is_none_or(|end| end > dest_size[axis]) {
            return Err("colour conversion outside a subresource");
        }
    }
    if extent.contains(&0) {
        return Ok(());
    }
    let (from, in_bytes) = footprint(formats.0, extent).ok_or("source footprint too large")?;
    let (to, out_bytes) = footprint(formats.1, extent).ok_or("destination footprint too large")?;
    let linear = |location: &D3D12_TEXTURE_COPY_LOCATION, format: DXGI_FORMAT| {
        if location.Type != D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT {
            return Some(None);
        }
        // SAFETY: the open list retains the buffer and the type names its footprint.
        let (buffer, len, layout) = unsafe {
            let buffer = location.pResource.as_ref()?;
            (buffer.clone(), buffer.GetDesc().Width, location.Anonymous.PlacedFootprint)
        };
        let texel = crate::resource::element(format.0 as u32)?.0;
        let region = layout.Footprint;
        let row_bytes = u64::from(region.Width).checked_mul(texel)?;
        let pitch = u64::from(region.RowPitch);
        let rows_before_last = u64::from(region.Height).checked_mul(u64::from(region.Depth))?.checked_sub(1)?;
        let end = layout.Offset.checked_add(rows_before_last.checked_mul(pitch)?)?.checked_add(row_bytes)?;
        (row_bytes <= pitch && end <= len).then_some(Some((buffer, layout, texel)))
    };
    let source_rows = linear(src, formats.0).ok_or("source footprint outside its buffer")?;
    let dest_rows = linear(dst, formats.1).ok_or("destination footprint outside its buffer")?;
    let (root, pipeline) = pipeline(host).map_err(|_| "could not make colour conversion pipeline")?;
    let input = host.uav_buffer(u64::from(in_bytes)).ok_or("no source scratch")?;
    let output = host.uav_buffer(u64::from(out_bytes)).ok_or("no destination scratch")?;
    let placed = |buffer, layout| D3D12_TEXTURE_COPY_LOCATION {
        pResource: ManuallyDrop::new(Some(buffer)),
        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: layout },
    };
    let input_location = placed(input.clone(), from);
    let output_location = placed(output.clone(), to);
    list.keep(&input);
    list.keep(&output);
    let constants = [extent[0], extent[1], from.Footprint.RowPitch, to.Footprint.RowPitch, formats.0.0 as u32, formats.1.0 as u32];
    let state = |state: u32| D3D12_RESOURCE_STATES(state as i32);
    let cmd = &list.list;
    // SAFETY: live resources and an open list. Both scratch footprints have
    // DWORD-aligned rows and exactly cover the dispatch's texel bounds.
    unsafe {
        crate::barstat::rb(cmd, &[transition(&input, D3D12_RESOURCE_STATE_COMMON, state(COPY_DEST))]);
        if let Some((buffer, layout, texel)) = source_rows.as_ref() {
            copy_rows(cmd, (&input, from, [0; 3]), (buffer, *layout, start), extent, *texel);
        } else {
            gpu_command!(cmd, Copy, CopyTextureRegion(&input_location, 0, 0, 0, src, region.map(std::ptr::from_ref)));
        }
        crate::barstat::rb(cmd, &[
            transition(&input, state(COPY_DEST), D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE),
            transition(&output, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS),
        ]);
        cmd.SetComputeRootSignature(root);
        cmd.SetPipelineState(pipeline);
        cmd.SetComputeRootShaderResourceView(0, input.GetGPUVirtualAddress());
        cmd.SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress());
        cmd.SetComputeRoot32BitConstants(2, constants.len() as u32, constants.as_ptr().cast(), 0);
        let group_width = if matches!(formats.1.0, 86 | 115) { 128 } else { 64 };
        cmd.Dispatch(extent[0].div_ceil(group_width), extent[1].div_ceil(4), extent[2]);
        crate::barstat::rb(cmd, &[transition(&output, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, state(COPY_SOURCE))]);
        if let Some((buffer, layout, texel)) = dest_rows.as_ref() {
            copy_rows(cmd, (buffer, *layout, at), (&output, to, [0; 3]), extent, *texel);
        } else {
            gpu_command!(cmd, Copy, CopyTextureRegion(dst, at[0], at[1], at[2], &output_location, None));
        }
    }
    // The scratch resources stay flight-owned by the list. The locations
    // borrow these clones; release their temporary COM references now.
    for mut location in [input_location, output_location] {
        // SAFETY: placed() initialised each reference exactly once above.
        unsafe { ManuallyDrop::drop(&mut location.pResource) };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_target_copy_round_trips_the_selected_box() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
        let Some(host) = crate::host::host() else { return };
        for (packed, wide, pixels) in [
            (86, 28, [0x801f, 0x7c00, 0x03e0, 0xffff]),
            (115, 28, [0x800f, 0x0f00, 0x00f0, 0xffff]),
            (67, 10, [0x8402_0100, 0x4000_0100, 0x8c00_0000, 0xffff_ffff]),
        ] {
            assert!(pair(packed, wide) && pair(wide, packed));
            let packed = DXGI_FORMAT(packed as i32);
            let wide = DXGI_FORMAT(wide as i32);
            let (layout, size) = footprint(packed, [4, 2, 1]).unwrap();
            let (wide_layout, wide_size) = footprint(wide, [4, 2, 1]).unwrap();
            let pixel_bytes = crate::resource::element(packed.0 as u32).unwrap().0 as usize;
            let (upload, data) = host.upload_buffer(u64::from(size)).unwrap();
            let readback = host.read_back(u64::from(size)).unwrap();
            let expanded = host.read_back(u64::from(wide_size)).unwrap();
            let mut image: Option<ID3D12Resource> = None;
            let shape = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: 4, Height: 2, DepthOrArraySize: 1, MipLevels: 1, Format: wide,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                ..Default::default()
            };
            // SAFETY: fresh committed memory and the mapped upload cover both rows.
            unsafe {
                host.device.CreateCommittedResource(
                    &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                    D3D12_HEAP_FLAG_NONE, &shape, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut image,
                ).unwrap();
                for row in 0..2 {
                    for (x, pixel) in pixels.iter().enumerate() {
                        let at = row * 256 + x * pixel_bytes;
                        std::ptr::copy_nonoverlapping(u32::to_le_bytes(*pixel).as_ptr(), data.add(at), pixel_bytes);
                    }
                }
            }
            let image = image.unwrap();
            let make_location = |resource: &ID3D12Resource, buffer: bool| D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: the three borrowed resources live through execution below.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Type: if buffer { D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT } else { D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX },
                Anonymous: if buffer { D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: layout } }
                    else { D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 } },
            };
            let list = host.new_list().unwrap();
            let region = D3D12_BOX { left: 1, top: 0, front: 0, right: 4, bottom: 2, back: 1 };
            let input = make_location(&upload, true);
            let target = make_location(&image, false);
            let output = make_location(readback.resource(), true);
            let mut expanded_location = make_location(expanded.resource(), true);
            expanded_location.Anonymous.PlacedFootprint = wide_layout;
            record(&list, &target, [1, 0, 0], &input, Some(&region), (packed, wide)).unwrap();
            // SAFETY: open list, with the fresh texture still in its creation state.
            unsafe {
                crate::barstat::rb(&list.list, &[transition(&image, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.list.CopyTextureRegion(&expanded_location, 0, 0, 0, &target, None);
            }
            record(&list, &output, [1, 0, 0], &target, Some(&region), (wide, packed)).unwrap();
            list.close();
            host.execute(&[&list]);
            let mut mapped = std::ptr::null_mut();
            // SAFETY: execute has retired this list and the requested rows fit the readback.
            unsafe {
                readback.resource().Map(0, None, Some(&mut mapped)).unwrap();
                for row in 0..2 {
                    for (x, pixel) in pixels.iter().enumerate().skip(1) {
                        let at = row * 256 + x * pixel_bytes;
                        let result = std::slice::from_raw_parts(mapped.cast::<u8>().add(at), pixel_bytes);
                        assert_eq!(result, &u32::to_le_bytes(*pixel)[..pixel_bytes], "format {packed:?}, row {row}, column {x}");
                    }
                }
                readback.resource().Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
                expanded.resource().Map(0, None, Some(&mut mapped)).unwrap();
                let expected: &[u8] = if wide.0 == 28 { &[255, 0, 0, 0] } else { &[0, 0x1c, 0, 0, 0, 0, 0, 0x3c] };
                let actual = std::slice::from_raw_parts(mapped.cast::<u8>().add(expected.len()), expected.len());
                assert_eq!(actual, expected, "expanded format {wide:?}");
                expanded.resource().Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            }
        }
    }
}
