//! PC DXR consumes a linear index array. The engine's format 53 supplies
//! triangle records and a local-to-vertex remap for each meshlet. Translate
//! those authored indices on the recording list, with the original
//! primitive order and the geometry row's winding bit.

use super::super::{ConversionTarget, ConvertedBuffer, gpu, upload};
use anyhow::{Context, Result, ensure};
use crate::pandora_native_heap::{BufferKind, BufferWindow, IdentityRead, SlotView, TableAlloc};
use crate::pandora_native_rec::{ResourceId, TrackedResource};
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;

pub(in crate::dxr) const MESHLET_FORMAT: u32 = 53;
pub(super) const REVERSE_WINDING: u64 = 1 << 15;

/// Copy the immutable CPU index source at the SDK hand-off. The second
/// header word places the remap table. The highest remap read comes from
/// the primitive words and cluster entries in the same authored buffer.
pub(in crate::dxr) fn capture_meshlets(address: u64, triangles: u32) -> Option<Vec<u8>> {
    use crate::dxr::{dword, title_bytes};
    let header = title_bytes(address, 12)?;
    let clusters = (dword(&header, 0) & 0x1ffff) as usize;
    let count = dword(&header, 4);
    if clusters == 0 || count == 0 || count > 0x7f_ffff || triangles > count {
        return None;
    }
    let triangle_base = 12 + 16 * clusters;
    let remap_base = triangle_base + count as usize * 4;
    let mut source = title_bytes(address, remap_base)?;
    let mut end = remap_base;
    for primitive in 0..triangles as usize {
        let packed = dword(&source, triangle_base + 4 * primitive);
        let cluster = (packed >> 21) as usize;
        if cluster >= clusters { return None; }
        let row = 12 + 16 * cluster;
        let first = ((dword(&source, row) & 0x4000) << 2) | (dword(&source, row + 4) & 0xffff);
        let local = (packed & 127).max((packed >> 7) & 127).max((packed >> 14) & 127);
        end = end.max((remap_base + 2 * (first + local + 1) as usize).next_multiple_of(4));
    }
    if end > remap_base {
        source.extend(title_bytes(address.checked_add(remap_base as u64)?, end - remap_base)?);
    }
    Some(source)
}

struct Pipeline {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

/// One BLAS generation's authored primitive ordinals in DXR order. Both
/// the index builder and the surface query read this upload. The header
/// gives a byte offset for every GeometryIndex, including empty rows.
pub(super) struct Selection {
    pub resource: ID3D12Resource,
    starts: Box<[u32]>,
    ordinal_end: u32,
    bytes: u32,
    table: Mutex<Option<Arc<TableAlloc>>>,
}

impl Selection {
    pub fn new(device: &ID3D12Device5, rows: &[Vec<[u32; 2]>], retain_flags: bool) -> Result<Self> {
        ensure!(!rows.is_empty() && rows.iter().all(|row| !row.is_empty()), "empty streamed index selection");
        let word_bytes = |words| u32::try_from(words * size_of::<u32>()).context("streamed primitive offsets");
        let mut words = vec![0; rows.len() + 1];
        for (slot, row) in rows.iter().enumerate() {
            words[slot] = word_bytes(words.len())?;
            words.extend(row.iter().map(|&[ordinal, _]| ordinal));
        }
        let ordinal_end = word_bytes(words.len())?;
        if retain_flags {
            // The word before the first ordinal gives the displacement
            // from any ordinal to its corresponding authored leaf flags.
            words[rows.len()] = ordinal_end - words[0];
            words.extend(rows.iter().flatten().map(|&[_, flags]| flags));
        }
        let bytes = word_bytes(words.len())?;
        let resource = upload(device, &words)?;
        words.truncate(rows.len());
        Ok(Self { resource, starts: words.into_boxed_slice(), ordinal_end, bytes, table: Mutex::default() })
    }

    pub fn table(&self, heap: &IdentityRead) -> Result<Arc<TableAlloc>> {
        let mut table = self.table.lock().unwrap_or_else(|e| e.into_inner());
        if table.is_none() {
            let backing = TrackedResource::buffer(ResourceId::next(), 1, self.resource.clone());
            let bytes = u64::from(self.bytes);
            let view = SlotView::buffer(&backing, &BufferWindow { offset: 0, bytes, backing_bytes: bytes,
                address: 0, stride: 0, kind: BufferKind::Raw }, false)
                .map_err(|error| anyhow::anyhow!("streamed primitive view: {error:?}"))?;
            *table = Some(Arc::new(heap.make_persistent_snapshot(&[view]).context("no native heap slot for streamed primitives")?));
        }
        let table = table.as_ref().expect("primitive table was just reserved");
        ensure!(table.gpu_handle() == heap.gpu_handle(table.first), "streamed primitive view belongs to another heap");
        Ok(table.clone())
    }

    fn span(&self, geometry: usize) -> Result<(u32, u32)> {
        let start = *self.starts.get(geometry).context("streamed geometry index")?;
        let end = self.starts.get(geometry + 1).copied().unwrap_or(self.ordinal_end);
        Ok((start, (end - start) / 4))
    }
}

fn pipeline(device: &ID3D12Device5) -> Result<&'static Pipeline> {
    static PIPELINE: OnceLock<Result<Pipeline, String>> = OnceLock::new();
    PIPELINE.get_or_init(|| {
        let code = crate::hlsl::compile_compute("DXR engine meshlet indices", r#"
cbuffer Limits : register(b0) {
    uint readableBytes;
    uint triangleCount;
    uint vertexCount;
    uint reverseWinding;
    uint selectionFormat;
    uint sourceBias;
    uint selectionStart;
}
ByteAddressBuffer source : register(t0);
ByteAddressBuffer selected : register(t1);
RWByteAddressBuffer indices : register(u0);

uint remap(uint table, uint localIndex) {
    uint byte = table + 2 * localIndex;
    uint aligned = byte & ~3u;
    if (aligned > readableBytes - 4) return vertexCount;
    return (source.Load(aligned) >> ((byte & 2) * 8)) & 0xFFFF;
}

uint3 read_triangle(uint primitive) {
    uint meshlets = source.Load(0) & 0x1FFFF;
    uint sourceTriangles = source.Load(4);
    uint triangleBase = 12 + 16 * meshlets;
    if (triangleBase > readableBytes || sourceTriangles > (readableBytes - triangleBase) / 4
        || primitive >= sourceTriangles) return uint3(0, 0, 0);

    uint packed = source.Load(triangleBase + 4 * primitive);
    uint meshlet = packed >> 21;
    if (meshlet >= meshlets) return uint3(0, 0, 0);
    uint2 entry = source.Load2(12 + 16 * meshlet);
    uint first = (entry.y & 0xFFFF) | ((entry.x >> 14 & 1) << 16);
    uint remapBase = triangleBase + 4 * sourceTriangles;
    if (first > (readableBytes - remapBase) / 2) return uint3(0, 0, 0);
    uint table = remapBase + 2 * first;
    uint3 local = uint3(packed, packed >> 7, packed >> 14) & 127;
    uint3 result = uint3(remap(table, local.x), remap(table, local.y), remap(table, local.z));
    if (any(result >= vertexCount)) return uint3(0, 0, 0);
    return reverseWinding != 0 ? result.zyx : result;
}

uint3 read_selected(uint slot) {
    uint primitive = selected.Load(selectionStart + 4 * slot);
    if (primitive == 0xFFFFFFFFu) return uint3(0, 0, 0);
    if (selectionFormat == 53) return read_triangle(primitive);
    uint3 ordinal = 3 * primitive + uint3(0, 1, 2);
    uint3 result = ordinal;
    if (selectionFormat == 42) {
        uint at = sourceBias + 4 * ordinal.x;
        if (readableBytes < 12 || at > readableBytes - 12) return uint3(0, 0, 0);
        result = source.Load3(at);
    }
    if (selectionFormat == 57) {
        uint at = sourceBias + 2 * ordinal.x;
        uint aligned = at & ~3u;
        if (readableBytes < 8 || aligned > readableBytes - 8) return uint3(0, 0, 0);
        uint2 words = source.Load2(aligned);
        uint4 halfWords = uint4(words.x & 0xFFFF, words.x >> 16, words.y & 0xFFFF, words.y >> 16);
        result = (at & 2) != 0 ? halfWords.yzw : halfWords.xyz;
    }
    return any(result >= vertexCount) ? uint3(0, 0, 0) : result;
}

[RootSignature("RootConstants(num32BitConstants=7, b0), SRV(t0), UAV(u0), SRV(t1)")]
[numthreads(64, 1, 1)]
void main(uint id : SV_DispatchThreadID) {
    if (selectionFormat != 0xFFFFFFFFu) {
        if (id < triangleCount) indices.Store3(id * 12, read_selected(id));
        return;
    }
    if (id >= (triangleCount + 1) / 2) return;
    uint primitive = id * 2;
    uint3 a = read_triangle(primitive);
    uint3 b = uint3(0, 0, 0);
    if (primitive + 1 < triangleCount) b = read_triangle(primitive + 1);
    indices.Store3(id * 12, uint3(a.x | (a.y << 16), a.z | (b.x << 16), b.y | (b.z << 16)));
}
"#).context("compile engine meshlet index translation").map_err(|error| error.to_string())?;
        // SAFETY: the compute shader and its embedded root signature are
        // live for the D3D12 creation calls.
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
/// The source owner must precede the open compute list and remain valid
/// through its completion. The return value also belongs to this fence.
pub(super) unsafe fn record(
    device: &ID3D12Device5, commands: &ID3D12GraphicsCommandList7, target: ConversionTarget<'_>,
    source: (&ID3D12Resource, u64, u64),
    indices: u32, vertices: u32, reverse: bool,
) -> Result<Arc<ConvertedBuffer>> {
    let (source, offset, bytes) = source;
    ensure!(indices != 0 && indices.is_multiple_of(3) && vertices != 0, "invalid engine meshlet triangle count");
    ensure!(offset.is_multiple_of(4), "unaligned engine meshlet index address");
    let bytes = u32::try_from(bytes & !3).context("engine meshlet source extent")?;
    // Keep shader byte arithmetic within one uint, including local indices.
    ensure!((12..=u32::MAX - 256).contains(&bytes), "invalid engine meshlet source extent");
    let triangles = indices / 3;
    let groups = triangles.div_ceil(128);
    ensure!(groups <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION, "too many engine meshlet indices");
    let output_bytes = u64::from(triangles.div_ceil(2)) * 12;
    let output = ConvertedBuffer::new(device, target, output_bytes, super::super::Conversion::Index)?;
    let constants = [bytes, triangles, vertices, u32::from(reverse), u32::MAX, 0, 0];
    let input = gpu(source) + offset;
    // SAFETY: the source VA and output belong to this list.
    unsafe { dispatch(device, commands, &output, [input, input], &constants, groups)? };
    Ok(output)
}

/// # Safety
/// The indexed source is live and ordered before this command. Retain the
/// selection and the returned resource through the completion fence.
pub(super) unsafe fn select(device: &ID3D12Device5, commands: &ID3D12GraphicsCommandList7, target: ConversionTarget<'_>,
    source: Option<(&ID3D12Resource, u64, u64)>, layout: (u32, u32, bool), selection: &Selection, geometry: usize,
) -> Result<Arc<ConvertedBuffer>> {
    let (format, vertices, reverse) = layout;
    let (start, triangles) = selection.span(geometry)?;
    let groups = triangles.div_ceil(64);
    ensure!(groups > 0 && groups <= D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION, "too many selected primitives");
    let output = ConvertedBuffer::new(device, target, u64::from(triangles) * 12, super::super::Conversion::Index)?;
    let selected = gpu(&selection.resource);
    let (address, bytes, bias) = if let Some((source, offset, bytes)) = source {
        let bias = (offset & 3) as u32;
        let bytes = u32::try_from((bytes + u64::from(bias)) & !3).context("streamed index source extent")?;
        ensure!(format != MESHLET_FORMAT || offset.is_multiple_of(4) && (12..=u32::MAX - 256).contains(&bytes),
            "invalid streamed meshlet source extent");
        (gpu(source) + (offset & !3), bytes, bias)
    } else {
        ensure!(format == 0, "streamed indexed geometry needs its source buffer");
        (selected, 0, 0)
    };
    let constants = [bytes, triangles, vertices, u32::from(reverse), format, bias, start];
    // SAFETY: the caller keeps the source, selection and output live.
    unsafe { dispatch(device, commands, &output, [address, selected], &constants, groups)? };
    Ok(output)
}

unsafe fn dispatch(device: &ID3D12Device5, commands: &ID3D12GraphicsCommandList7, output: &ConvertedBuffer,
    [source, selected]: [u64; 2], constants: &[u32; 7], groups: u32,
) -> Result<()> {
    let setup = pipeline(device)?;
    // SAFETY: all inputs have been validated and the list owns the
    // output slice and its backing's write lease through the fence.
    unsafe {
        gpu_mark!(commands, Ours, "BLAS index conversion");
        commands.SetComputeRootSignature(&setup.root);
        commands.SetPipelineState(&setup.pso);
        commands.SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0);
        commands.SetComputeRootShaderResourceView(1, source);
        commands.SetComputeRootUnorderedAccessView(2, output.address());
        commands.SetComputeRootShaderResourceView(3, selected);
        commands.Dispatch(groups, 1, 1);
        gpu_mark!(commands);
        output.publish(commands);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dxr::native::{RtPool, RtWriter, alloc, buffer, upload};
    use crate::indirect::tests::WarpHarness;
    use windows::core::Interface;

    #[test]
    fn captures_the_authored_meshlet_table_through_its_last_remap() {
        let words = [
            1u32, 1, 0,
            0, 2, 0, 0,
            3 << 14 | 1 << 7,
            0, 19 << 16 | 17, 23 << 16 | 21, 99,
        ];
        let address = words.as_ptr() as u64;
        let captured = capture_meshlets(address, 1).unwrap();
        assert_eq!(captured, words[..11].iter().flat_map(|word| word.to_le_bytes()).collect::<Vec<_>>());
        assert!(capture_meshlets(address, 2).is_none());
    }

    #[test]
    fn meshlet_indices_preserve_order_and_winding_on_the_gpu() -> Result<()> {
        let Some(mut gpu) = WarpHarness::on(false) else { return Ok(()) };
        let device = gpu.device.cast()?;
        let commands = gpu.list.cast()?;
        let pool = RtPool::new(alloc::RT_BLOCK_BYTES);
        let writer = Arc::new(RtWriter::default());
        let target = ConversionTarget { pool: &pool, writer: &writer };
        let packed = |meshlet: u32, a: u32, b: u32, c: u32| meshlet << 21 | c << 14 | b << 7 | a;
        // Header, two synthetic meshlets, three primitive words, then
        // two remap arrays of four u16 indices each.
        let words: [u32; 18] = [
            2, 3, 0,
            0, 0, 0, 0, 0, 4, 0, 0,
            packed(0, 0, 1, 2), packed(1, 3, 2, 1), packed(0, 3, 1, 0),
            9 << 16 | 3, 16 << 16 | 12, 21 << 16 | 20, 23 << 16 | 22,
        ];
        let source = upload(&device, &words)?;
        let back = buffer(&device, 48, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
        // SAFETY: the source is immutable upload memory. Both outputs
        // remain alive until the test waits for the copy fence.
        let outputs = unsafe {
            let range = (&source, 0, size_of_val(&words) as u64);
            let normal = record(&device, &commands, target, range, 9, 24, false)?;
            let reversed = record(&device, &commands, target, range, 9, 24, true)?;
            assert!(normal.resource == reversed.resource);
            assert_eq!(reversed.offset(), 32);
            for (slot, output) in [&normal, &reversed].into_iter().enumerate() {
                commands.CopyBufferRegion(&back, slot as u64 * 24, &output.resource, output.offset(), 24);
            }
            [normal, reversed]
        };
        gpu.submit_and_wait();
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy completed, and the mapping contains 24 u16s.
        let observed = unsafe {
            back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: 48 }), Some(&mut mapped))?;
            let observed = mapped.cast::<[u16; 24]>().read_unaligned();
            back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            observed
        };
        assert_eq!(observed, [3, 9, 12, 23, 22, 21, 16, 9, 3, 0, 0, 0,
            12, 9, 3, 21, 22, 23, 3, 9, 16, 0, 0, 0]);
        drop(outputs);
        Ok(())
    }

    #[test]
    fn streamed_index_selection_uses_authored_primitive_ids_on_the_gpu() -> Result<()> {
        let Some(mut gpu) = WarpHarness::on(false) else { return Ok(()) };
        let device = gpu.device.cast()?;
        let commands = gpu.list.cast()?;
        let pool = RtPool::new(alloc::RT_BLOCK_BYTES);
        let writer = Arc::new(RtWriter::default());
        let target = ConversionTarget { pool: &pool, writer: &writer };
        // The narrow input starts two bytes into the containing word.
        let source = upload(&device, &[99u16, 1, 2, 3, 4, 5, 6, 7, 8, 9])?;
        const WORDS: usize = 23;
        let bytes = size_of::<[u32; WORDS]>();
        let back = buffer(&device, bytes as u64, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST)?;
        let selected = Selection::new(&device, &[vec![[u32::MAX, 0]], vec![[2, 1], [0, 0], [u32::MAX, 0]], vec![[1, 2]]], true)?;
        // SAFETY: every source and output survives the copy fence. The
        // shared upload is already in GENERIC_READ, which includes COPY_SOURCE.
        let output = unsafe {
            let output = select(&device, &commands, target, Some((&source, 2, 18)), (57, 10, false), &selected, 1)?;
            commands.CopyBufferRegion(&back, 0, &output.resource, output.offset(), 36);
            commands.CopyBufferRegion(&back, 36, &selected.resource, 0, u64::from(selected.bytes));
            output
        };
        gpu.submit_and_wait();
        let mut mapped = std::ptr::null_mut();
        // SAFETY: the copy is complete and the readback holds both planes.
        let observed = unsafe {
            back.Map(0, Some(&D3D12_RANGE { Begin: 0, End: bytes }), Some(&mut mapped))?;
            let observed = mapped.cast::<[u32; WORDS]>().read_unaligned();
            back.Unmap(0, Some(&D3D12_RANGE { Begin: 0, End: 0 }));
            observed
        };
        assert_eq!(observed[..9], [7, 8, 9, 1, 2, 3, 0, 0, 0]);
        assert_eq!(observed[9..], [16, 20, 32, 20, u32::MAX, 2, 0, u32::MAX, 1, 0, 1, 0, 0, 2]);
        drop(output);
        Ok(())
    }
}
