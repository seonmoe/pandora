//! Shader views of the exact inputs used for a native BLAS generation.
//! The position reader uses the native geometry and primitive indices.
//! The separate streamed selection maps the primitive back to its authored
//! index for material reads.

use super::super::{ConvertedBuffer, PreparedBuild, gpu};
use super::ConvertedGeometry;
use crate::pandora_engine_alloc::Staging;
use crate::pandora_native_heap::{BufferKind, BufferWindow, IdentityRead, SlotView, TableAlloc};
use crate::pandora_native_rec::{ResourceId, TrackedResource};
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, hash_map::Entry};
use std::sync::{Arc, Mutex};
use victory_shader::emit::ray_geometry::ROW_WORDS;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

struct Span {
    buffer: ID3D12Resource,
    offset: u32,
    converted_view: Option<(u64, u64)>,
}

struct Triangle {
    positions: Span,
    indices: Option<Span>,
    transform: Option<Span>,
    stride: u32,
    vertex_format: u32,
    index_count: u32,
    index_format: u32,
    vertex_count: u32,
    flags: u32,
}

pub(super) struct Inputs {
    rows: Vec<Option<Triangle>>,
    converted: Option<Arc<ConvertedGeometry>>,
    table: Mutex<Option<Arc<TableAlloc>>>,
}

impl Inputs {
    #[cfg(feature = "diagnostics")]
    pub(super) fn converted(&self) -> Option<&Arc<ConvertedGeometry>> {
        self.converted.as_ref()
    }

    pub fn from_prepared(build: &PreparedBuild, converted: Option<Arc<ConvertedGeometry>>) -> Result<Option<Self>> {
        // The resolver adds each input resource in the same order as
        // host_geometry. The scratch buffer follows the last row.
        let (_, resources) = build.buffers.split_last().context("native geometry scratch")?;
        let mut resources = resources.iter();
        let mut span = |address: u64, slice: Option<&ConvertedBuffer>| -> Result<Option<Span>> {
            if address == 0 { return Ok(None); }
            let buffer = resources.next().context("native geometry input resource")?;
            let converted_view = if let Some(slice) = slice {
                ensure!(&slice.resource == buffer && slice.address() == address, "geometry slice does not match the recorded input");
                Some((slice.offset(), slice.bytes))
            } else {
                None
            };
            let view_offset = converted_view.map_or(0, |(start, _)| start);
            let offset = address.checked_sub(gpu(buffer) + view_offset).context("native geometry input address")?;
            let offset = u32::try_from(offset).context("native geometry input offset")?;
            Ok(Some(Span { buffer: buffer.clone(), offset, converted_view }))
        };
        let rows = build._geometries.iter().enumerate().map(|(slot, geometry)| {
            if geometry.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_PROCEDURAL_PRIMITIVE_AABBS {
                // SAFETY: this geometry type selects the AABB descriptor.
                let boxes = unsafe { geometry.Anonymous.AABBs };
                span(boxes.AABBs.StartAddress, None)?.context("native AABB input")?;
                return Ok(None);
            }
            ensure!(geometry.Type == D3D12_RAYTRACING_GEOMETRY_TYPE_TRIANGLES, "unknown native geometry type");
            // SAFETY: the geometry type selects the triangle descriptor.
            let triangle = unsafe { geometry.Anonymous.Triangles };
            let index_slice = converted.as_ref().and_then(|owner| owner._indices[slot].as_ref());
            let vertex_slice = converted.as_ref().and_then(|owner| owner._vertices[slot].as_deref());
            let indices = span(triangle.IndexBuffer, index_slice.map(|index| &*index.buffer))?;
            let transform = span(triangle.Transform3x4, None)?;
            let positions = span(triangle.VertexBuffer.StartAddress, vertex_slice)?.context("native triangle positions")?;
            Ok(Some(Triangle {
                positions, indices, transform,
                stride: u32::try_from(triangle.VertexBuffer.StrideInBytes).context("native vertex stride")?,
                vertex_format: triangle.VertexFormat.0 as u32, index_format: triangle.IndexFormat.0 as u32,
                index_count: triangle.IndexCount, vertex_count: triangle.VertexCount, flags: geometry.Flags.0 as u32,
            }))
        }).collect::<Result<Vec<_>>>()?;
        ensure!(resources.next().is_none(), "unused native geometry input resources");
        Ok(rows.iter().any(Option::is_some).then_some(Self { rows, converted, table: Mutex::default() }))
    }

    pub fn table(&self, device: &ID3D12Device5, heap: &IdentityRead) -> Result<Arc<TableAlloc>> {
        let mut cache = self.table.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(table) = cache.as_ref() {
            ensure!(table.gpu_handle() == heap.gpu_handle(table.first), "native geometry table belongs to another heap");
            return Ok(table.clone());
        }
        let mut resources = HashMap::new();
        let mut views = Vec::new();
        let mut view = |span: &Span| -> Result<u32> {
            // Preserve each conversion's original view extent. A shader
            // that reads past one input must never see another live slice.
            let key = (span.buffer.as_raw() as usize, span.converted_view);
            Ok(match resources.entry(key) {
                Entry::Occupied(entry) => *entry.get(),
                Entry::Vacant(entry) => {
                    // SAFETY: the prepared build holds this live buffer resource.
                    let backing_bytes = unsafe { span.buffer.GetDesc() }.Width;
                    let (offset, bytes) = span.converted_view.unwrap_or((0, backing_bytes));
                    ensure!(bytes <= u64::from(u32::MAX), "native geometry view exceeds shader addressing");
                    let tracked = TrackedResource::buffer(ResourceId::next(), 1, span.buffer.clone());
                    let window = BufferWindow { offset, bytes, backing_bytes,
                        address: 0, stride: 0, kind: BufferKind::Raw };
                    let slot = views.len() as u32 + 1; // Zero represents an absent view.
                    views.push(SlotView::buffer(&tracked, &window, false)
                        .map_err(|error| anyhow::anyhow!("native geometry buffer view: {error:?}"))?);
                    *entry.insert(slot)
                }
            })
        };
        let mut rows = Vec::with_capacity(self.rows.len());
        for row in &self.rows {
            let Some(row) = row else { rows.push([0; ROW_WORDS]); continue };
            let [index, index_offset] = match &row.indices {
                Some(indices) => [view(indices)?, indices.offset], None => [0; 2],
            };
            let [transform, transform_offset] = match &row.transform {
                Some(transform) => [view(transform)?, transform.offset], None => [0; 2],
            };
            rows.push([view(&row.positions)?, row.positions.offset, row.stride, row.vertex_format,
                index, index_offset, row.index_count, row.index_format,
                transform, transform_offset, row.vertex_count, row.flags]);
        }
        ensure!(!views.is_empty(), "native geometry has no triangle inputs");
        let buffers = heap.make_persistent_snapshot(&views).context("no native geometry buffer slots")?;
        for row in &mut rows {
            for i in [0, 4, 8] {
                if row[i] != 0 { row[i] = buffers.first + (row[i] - 1); }
            }
        }
        let bytes = size_of_val(rows.as_slice()) as u64;
        #[cfg(not(test))]
        let mut upload = Staging::new(device, bytes, 16)?;
        #[cfg(test)]
        let mut upload = Staging::in_pool(&crate::pandora_engine_alloc::Pool::new(crate::pandora_engine_alloc::UPLOAD_BYTES),
            device, bytes, 16)?;
        #[cfg(feature = "diagnostics")]
        upload.note_payload(crate::procmem::pandora_owners::RtPayload::GeometryTable);
        upload.write_words(rows.as_flattened());
        let window = BufferWindow { offset: upload.offset(), bytes, backing_bytes: upload.backing_bytes(),
            address: 0, stride: 0, kind: BufferKind::Raw };
        // The shader reads the row span and its geometry descriptors.
        // Descriptor COM references alone don't retain the placed geometry
        // and upload ranges, so the table also owns the spans it can read.
        let tracked = TrackedResource::buffer(ResourceId::next(), 1, upload.resource().clone())
            .retain_owner(Arc::new((buffers, upload, self.converted.clone())));
        let view = SlotView::buffer(&tracked, &window, false)
            .map_err(|error| anyhow::anyhow!("native geometry table view: {error:?}"))?;
        let table = Arc::new(heap.make_persistent_snapshot(&[view]).context("no native geometry table slot")?);
        *cache = Some(table.clone());
        Ok(table)
    }
}
