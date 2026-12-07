//! Console geometry format 16 carries quantised three-dimensional positions.
//! The SDK triangle loaders read a 32-byte header immediately before the
//! published vertex VA. It supplies origin, scale and axis order for the
//! unsigned 24/24/16-bit positions in the original vertex stream.

use super::super::{ConversionTarget, ConvertedBuffer, gpu};
use anyhow::{Context, Result, ensure};
use std::sync::{Arc, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;

pub(super) const QUANTISED_FORMAT: u32 = 16;
pub(super) const HEADER_BYTES: u64 = 32;

pub(super) fn bytes(vertices: u32, stride: u64) -> Option<u64> {
    let tail = u64::from(vertices.checked_sub(1)?).checked_mul(stride)?;
    (stride >= 8 && stride.is_multiple_of(4)).then_some(())?;
    tail.checked_add(HEADER_BYTES + 8)
}

struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

fn pipeline(device: &ID3D12Device5) -> Result<&'static Pipeline> {
    static PIPELINE: OnceLock<Result<Pipeline, String>> = OnceLock::new();
    PIPELINE.get_or_init(|| {
        let code = crate::hlsl::compile_compute("DXR engine quantised positions", r#"
cbuffer Layout : register(b0) { uint count; uint stride; }
ByteAddressBuffer source : register(t0);
RWByteAddressBuffer vertices : register(u0);

[RootSignature("RootConstants(num32BitConstants=2, b0), SRV(t0), UAV(u0)")]
[numthreads(64, 1, 1)]
void main(uint id : SV_DispatchThreadID) {
    if (id >= count) return;
    uint4 header = source.Load4(0);
    float3 scale = asfloat(source.Load3(16));
    uint2 words = source.Load2(32 + stride * id);
    uint3 value = uint3(words.x >> 8, (words.x & 255) | ((words.y & 65535) << 8), words.y >> 16);
    // The SDK scales and adds the packed position in one operation. A
    // separate product rounds before the origin cancels its high bits.
    precise float3 position = mad(scale, float3(value), asfloat(header.xyz));
    float3 ordered = header.w == 0 ? position.zyx : header.w == 1 ? position.yzx : position;
    vertices.Store3(id * 12, asuint(ordered));
}
"#).context("compile engine quantised vertex translation").map_err(|error| error.to_string())?;
        // SAFETY: the live shader carries the embedded root signature.
        unsafe {
            let root: ID3D12RootSignature = device.CreateRootSignature(0, &code).map_err(|error| error.to_string())?;
            let pso = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            }).map_err(|error| error.to_string())?;
            Ok(Pipeline { root, pso })
        }
    }).as_ref().map_err(|error| anyhow::anyhow!("{error}"))
}

/// # Safety
/// The published owner covers the header and position range. Order the
/// source writes first and keep both resources through the list fence.
pub(super) unsafe fn record(device: &ID3D12Device5, commands: &ID3D12GraphicsCommandList7,
    target: ConversionTarget<'_>, (source, offset): (&ID3D12Resource, u64), (vertices, stride): (u32, u64),
) -> Result<Arc<ConvertedBuffer>> {
    let extent = bytes(vertices, stride).context("invalid quantised vertex extent")?;
    let groups = vertices.div_ceil(64);
    ensure!(extent <= u64::from(u32::MAX) && offset.is_multiple_of(4)
        && groups <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION, "unsupported quantised vertex extent");
    let output = ConvertedBuffer::new(device, target, u64::from(vertices) * 12, super::super::Conversion::Position)?;
    let setup = pipeline(device)?;
    let constants = [vertices, stride as u32];
    // SAFETY: the caller proved the source range and retains the output
    // slice and its backing's write lease through the list fence.
    unsafe {
        gpu_mark!(commands, Ours, "BLAS vertex conversion");
        commands.SetComputeRootSignature(&setup.root);
        commands.SetPipelineState(&setup.pso);
        commands.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        commands.SetComputeRootShaderResourceView(1, gpu(source) + offset);
        commands.SetComputeRootUnorderedAccessView(2, output.address());
        commands.Dispatch(groups, 1, 1);
        gpu_mark!(commands);
        output.publish(commands);
    }
    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxr::native::{RtPool, RtWriter, alloc, buffer, upload};
    use crate::indirect::tests::WarpHarness;
    use windows::core::Interface;

    #[test]
    fn quantised_engine_vertices_keep_all_three_coordinates_on_the_gpu() -> Result<()> {
        let Some(mut gpu) = WarpHarness::on(false) else { return Ok(()) };
        let device = gpu.device.cast()?;
        let commands = gpu.list.cast()?;
        let pool = RtPool::new(alloc::RT_BLOCK_BYTES);
        let writer = Arc::new(RtWriter::default());
        let target = ConversionTarget { pool: &pool, writer: &writer };
        let back = buffer(&device, 48, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
        let mut resources = Vec::new();
        for mode in 0..4 {
            let words = if mode == 3 {
                let origin = (-3_f32).to_bits();
                let scale = 1_f32.to_bits() + 1;
                [origin, origin, origin, 2, scale, scale, scale, 0, (3 << 8) | 3, 3 << 16]
            } else {
                [1_f32.to_bits(), 2_f32.to_bits(), 3_f32.to_bits(), mode,
                    2_f32.to_bits(), 3_f32.to_bits(), 4_f32.to_bits(), 0, (5 << 8) | 6, 7 << 16]
            };
            let source = upload(&device, &words)?;
            // SAFETY: the uploaded position and header survive the copy fence.
            let output = unsafe {
                let output = record(&device, &commands, target, (&source, 0), (1, 8))?;
                commands.CopyBufferRegion(&back, u64::from(mode) * 12, &output.resource, output.offset(), 12);
                output
            };
            resources.push((source, output));
        }
        gpu.submit_and_wait();
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the completed readback contains all twelve floats.
        let observed = unsafe {
            back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 48 }), Some(&mut mapped))?;
            let observed = mapped.cast::<[[f32; 3]; 4]>().read_unaligned();
            back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            observed
        };
        let fused = f32::from_bits(1_f32.to_bits() + 1).mul_add(3., -3.);
        assert_eq!(observed, [[31., 20., 11.], [20., 31., 11.], [11., 20., 31.], [fused; 3]]);
        drop(resources);
        Ok(())
    }
}
