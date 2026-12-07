//! Native builds at the engine's frame recorder boundaries. The title VA
//! names a logical generation at the recording call. Deferred translation
//! holds that particular generation, even if the title reuses the address
//! before a thin-list worker reaches the build.

use super::{ALLOW_COMPACTION, ALLOW_UPDATE, BuildDesc, Builder, CompactedOutput, CompactedSize, ConvertedBuffer, Geometry, MutexScratch, PERFORM_UPDATE,
    PostbuildBatch, PreparedInput, Recorded, Structure, StructureKey, DXGI_FORMAT_R16_UINT, DXGI_FORMAT_R32_UINT,
    DXGI_FORMAT_R32G32B32_FLOAT, DXGI_FORMAT_UNKNOWN, copy_compacted_sizes, update_shape, upload};
use crate::dxr::engine::{BottomInput, Build, BuildInput, SceneInput, StreamInput};
use crate::host::HostList;
use crate::pandora_native_heap::publication::Binding;
#[cfg(feature = "diagnostics")]
use crate::pandora_native_heap::IdentityRead;
use anyhow::{Context, Result};
#[cfg(feature = "diagnostics")]
use anyhow::ensure;
use std::collections::{HashMap, HashSet};
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

mod index;
mod geometry;
pub(in crate::dxr) use index::{MESHLET_FORMAT, capture_meshlets};
mod scene;
#[cfg(feature = "diagnostics")]
pub(crate) use scene::Readiness;
mod vertex;

#[derive(Default)]
pub(crate) struct Recording {
    submitted: AtomicBool,
    completed: AtomicBool,
    scratch: Arc<MutexScratch>,
    writer: Arc<super::RtWriter>,
    compacted_slots: Mutex<HashMap<u64, CompactedOutput>>,
}

impl Recording {
    pub(crate) fn take_compacted_output(&self, address: u64) -> Option<CompactedOutput> {
        self.compacted_slots.lock().unwrap_or_else(|e| e.into_inner()).remove(&address)
    }

    fn publish_compacted_size(&self, slots: &[u64], output: Option<&CompactedOutput>) {
        if slots.is_empty() { return }
        let mut current = self.compacted_slots.lock().unwrap_or_else(|e| e.into_inner());
        for &address in slots {
            if let Some(output) = output {
                current.insert(address, output.clone());
            } else {
                current.remove(&address);
            }
        }
    }

    pub(crate) fn submitted(&self) {
        self.submitted.store(true, Ordering::Release);
    }

    /// Reset and drop retire the physical recording after its fence or
    /// discard it before submission. Generation references can outlive it.
    pub(crate) fn retire_writer(&self) {
        self.writer.retire();
    }

    pub(crate) fn completed(&self) {
        self.scratch.0.lock().unwrap_or_else(|e| e.into_inner()).take();
        self.compacted_slots.lock().unwrap_or_else(|e| e.into_inner()).clear();
        // Submission detaches this physical list from the title object.
        // Its last GPU write has completed even while the flight retains
        // its ranges or the published scene still uses them for reads.
        self.retire_writer();
        self.completed.store(true, Ordering::Release);
    }
}

struct NativeGeneration {
    owner: Arc<Recording>,
    structure: Arc<Structure>,
    compacted_size: Option<CompactedSize>,
    metadata: Metadata,
    topology: Option<Arc<[Geometry]>>,
}

#[derive(Clone)]
enum Metadata {
    Scene(InstanceMetadata),
    Bottom {
        stream: Option<Arc<StreamInput>>,
        selection: Option<Arc<index::Selection>>,
        refit_indices: Option<Arc<[Option<ConvertedIndices>]>>,
        geometry: Option<Arc<geometry::Inputs>>,
    },
}

#[derive(Clone)]
struct ConvertedIndices {
    source: u64,
    count: u32,
    format: u32,
    buffer: Arc<ConvertedBuffer>,
}

pub(super) struct ConvertedGeometry {
    _indices: Arc<[Option<ConvertedIndices>]>,
    _vertices: Vec<Option<Arc<ConvertedBuffer>>>,
    _transforms: HashMap<u64, crate::pandora_engine_alloc::Staging>,
}

#[cfg(feature = "diagnostics")]
type RtAllocations = HashSet<(usize, u64)>;

#[cfg(feature = "diagnostics")]
fn note_structure(structure: &Structure, current: &mut RtAllocations) {
    if current.insert(structure._placement.rt_key()) {
        for bottom in &structure.bottom_levels {
            note_structure(bottom, current);
        }
    }
}

/// Follow the engine address map and current scene tables. Deduplicate
/// refit inputs and BLAS references shared by multiple generations.
#[cfg(feature = "diagnostics")]
pub(crate) fn current_rt_allocations() -> RtAllocations {
    let mut current = HashSet::new();
    let mut seen_inputs = HashSet::new();
    let mut note_converted = |converted: &Arc<ConvertedGeometry>, current: &mut RtAllocations| {
        if seen_inputs.insert(Arc::as_ptr(converted)) {
            current.extend(converted._indices.iter().flatten().map(|index| index.buffer._placement.rt_key()));
            current.extend(converted._vertices.iter().flatten().map(|positions| positions._placement.rt_key()));
        }
    };
    for generation in addresses().values().filter_map(|entry| entry.get()?.as_ref()) {
        note_structure(&generation.structure, &mut current);
        match &generation.metadata {
            Metadata::Bottom { refit_indices, geometry, .. } => {
                if let Some(indices) = refit_indices {
                    current.extend(indices.iter().flatten().map(|index| index.buffer._placement.rt_key()));
                }
                if let Some(converted) = geometry.as_ref().and_then(|inputs| inputs.converted()) {
                    note_converted(converted, &mut current);
                }
            }
            Metadata::Scene(instances) => {
                for converted in instances.geometry.iter().flatten().filter_map(|inputs| inputs.converted()) {
                    note_converted(converted, &mut current);
                }
            }
        }
    }
    scene::visit_current(|structure, inputs| {
        note_structure(structure, &mut current);
        for converted in inputs.iter().filter_map(std::sync::Weak::upgrade) {
            note_converted(&converted, &mut current);
        }
    });
    current
}

struct BottomOptions<'a> {
    ask_size: bool,
    previous: Option<&'a Metadata>,
}

#[derive(Clone)]
struct InstanceMetadata {
    upload: Arc<crate::pandora_engine_alloc::Staging>,
    bytes: u64,
    membership: u64,
    count: usize,
    streams: Vec<Arc<StreamInput>>,
    selections: Vec<Option<Arc<index::Selection>>>,
    geometry: Vec<Option<Arc<geometry::Inputs>>>,
}

impl InstanceMetadata {
    fn stage_rows(builder: &Builder, rows: &[[u32; 4]]) -> Result<(Arc<crate::pandora_engine_alloc::Staging>, u64)> {
        let rows = if rows.is_empty() { &[[0; 4]] } else { rows };
        let bytes = size_of_val(rows);
        let mut upload = builder.stage_upload(bytes as u64)?;
        #[cfg(feature = "diagnostics")]
        upload.note_payload(crate::procmem::pandora_owners::RtPayload::SceneMetadata);
        upload.write_words(rows.as_flattened());
        Ok((Arc::new(upload), bytes as u64))
    }
}

type Generation = Arc<OnceLock<Option<NativeGeneration>>>;
type Addresses = HashMap<u64, Generation>;
static ADDRESSES: OnceLock<Mutex<Addresses>> = OnceLock::new();
static BUILDS: [AtomicU64; 5] = [const { AtomicU64::new(0) }; 5];
static QUANTISED_ROWS: AtomicU64 = AtomicU64::new(0);

fn addresses() -> std::sync::MutexGuard<'static, Addresses> {
    ADDRESSES.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn retire(address: u64) {
    addresses().remove(&address);
    scene::retire(address);
}

pub(crate) fn published_scenes() -> bool {
    crate::dxr::engine::inline_raytracing()
}

pub(in crate::dxr) struct Pending {
    result: Generation,
    dependencies: Addresses,
}

impl Drop for Pending {
    fn drop(&mut self) {
        // A missing host recorder or an abandoned batch still resolves
        // each registered address to a failed generation.
        let _ = self.result.set(None);
    }
}

pub(in crate::dxr) fn register(builds: &[Build]) -> Vec<Pending> {
    let mut addresses = addresses();
    builds.iter().map(|build| {
        let mut dependencies = HashMap::new();
        if build.desc.source != 0 && let Some(source) = addresses.get(&build.desc.source) {
            dependencies.insert(build.desc.source, Arc::clone(source));
        }
        if let BuildInput::Top(Some(scene)) = &build.input {
            for instance in &scene.instances {
                let address = instance.bottom_level;
                if instance.id_and_mask >> 24 != 0 && let Some(blas) = addresses.get(&address) {
                    dependencies.entry(address).or_insert_with(|| Arc::clone(blas));
                }
            }
        }
        let result = Arc::new(OnceLock::new());
        addresses.insert(build.desc.dest, Arc::clone(&result));
        Pending { result, dependencies }
    }).collect()
}

fn dependency(dependencies: &Addresses, address: u64) -> Result<&NativeGeneration> {
    let entry = dependencies.get(&address).with_context(|| format!("engine AS {address:#x} has no recorded producer"))?;
    // The dependency was selected at the SDK hand-off, before workers
    // translated either list. Its producer and reader keep the original
    // queue edge, including explicit title waits. A thin-list worker can
    // therefore use its recorded AS even before the sender reaches it.
    // Both sides also declare the native resource to the async lane.
    entry.get().with_context(|| format!("engine AS {address:#x} is still translating"))?
        .as_ref().with_context(|| format!("engine AS {address:#x} did not build"))
}

pub(in crate::dxr) fn geometry_range(list: &HostList, address: u64, minimum: u64, full_window: bool) -> Option<(ID3D12Resource, u64, u64)> {
    geometry_source(list, address, minimum, full_window).map(|(range, _)| range)
}

type GeometryRange = (ID3D12Resource, u64, u64);

fn geometry_source(list: &HostList, address: u64, minimum: u64, full_window: bool) -> Option<(GeometryRange, &'static str)> {
    if let Some(range) = crate::pandora_engine_geo::rt_range(list, address, minimum) {
        return Some((range, "engine geometry"));
    }
    if let Some(copy) = crate::pandora_tr::buffer(address, minimum) {
        let placement = copy.tr.as_ref()?;
        let bytes = placement.buffer_bytes_from(address)?;
        let _ = list.use_tr(&copy, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 as u32);
        return Some(((copy.texture.clone(), placement.offset(address), bytes), "reserved buffer"));
    }
    let canonical = crate::pandora_engine_address::canonical(address, address.checked_add(minimum)?).0;
    let aliases = [Some(address), (canonical != address).then_some(canonical)];
    let (source, shadow, owner) = aliases.into_iter().flatten()
        .find_map(|source| crate::shadow::peek(source, minimum).map(|shadow| (source, shadow, "shadow buffer")))
        .or_else(|| aliases.into_iter().flatten()
            .find_map(|source| crate::shadow::peek_read_window(source, minimum).map(|shadow| (source, shadow, "shadow read window"))))?;
    let offset = shadow.offset_in(source)?;
    let bytes = shadow.left(source);
    shadow.refresh(list, source, if full_window { bytes } else { minimum });
    list.note_buffer_access(&shadow, false);
    Some(((shadow.buffer.clone(), offset, bytes), owner))
}

fn meshlet_source(list: &HostList, device: &ID3D12Device5, address: u64, minimum: u64, cpu: Option<&[u8]>)
    -> Result<(GeometryRange, &'static str)>
{
    if let Some(bytes) = cpu {
        // The SDK argument supplied an immutable CPU table at the hand-off.
        // A thin worker can see a different owner for the same VA by the
        // time it translates. Keep the table selected by this build.
        let buffer = upload(device, bytes)?;
        list.keep(&buffer);
        return Ok(((buffer, 0, bytes.len() as u64), "authored CPU meshlets"));
    }
    geometry_source(list, address, minimum, true)
        .with_context(|| format!("engine meshlet index source {address:#x} has no current GPU owner"))
}

fn vertex_layout(format: u32, packed_stride: u64) -> (u64, bool) {
    // The record writer adds the original vertex byte offset to the VA
    // before applying the stream alias (1.0.2.1, 0x7573F–0x7576E).
    // Its separate stride word carries 15 stride bits and a winding bit.
    let reverse = format == index::MESHLET_FORMAT && packed_stride & index::REVERSE_WINDING != 0;
    (packed_stride & (index::REVERSE_WINDING - 1), reverse)
}

fn bottom(
    builder: &mut Builder, list: &HostList, commands: &ID3D12GraphicsCommandList7, desc: BuildDesc, input: &BottomInput,
    compute_changed: &mut bool, options: BottomOptions<'_>,
) -> Result<(Recorded, Metadata)> {
    let transforms = input.transforms.iter().map(|(&at, words)| {
        let mut transform = builder.stage_upload(size_of_val(words) as u64)?;
        #[cfg(feature = "diagnostics")]
        transform.note_payload(crate::procmem::pandora_owners::RtPayload::Transform);
        transform.write_words(words);
        Ok((at, transform))
    }).collect::<Result<HashMap<_, _>>>()?;
    let mut geometry = input.geometry.clone();
    let mut flat = HashMap::new();
    let mut vertex_uploads = vec![None; geometry.len()];
    let publish = published_scenes();
    let (stream, previous_indices, selection) = match options.previous {
        Some(Metadata::Bottom { stream, selection, refit_indices, .. }) =>
            (stream, refit_indices.as_ref(), selection.clone()),
        _ => (&input.stream, None, None),
    };
    let rows = stream.as_ref().filter(|_| previous_indices.is_none()).map(|stream| stream.selections(geometry.len()));
    let selection = match rows.as_ref().filter(|rows| !rows.is_empty()) {
        Some(rows) => Some(Arc::new(index::Selection::new(&builder.device, rows, publish)?)),
        None => selection,
    };
    if let Some(selection) = &selection { list.keep(&selection.resource); }
    let mut index_uploads = if previous_indices.is_none() { vec![None; geometry.len()] } else { Vec::new() };
    use super::RtGeometryLife;
    let position_life = if publish { RtGeometryLife::Scene } else { RtGeometryLife::Build };
    let index_life = if desc.inputs.flags & ALLOW_UPDATE != 0 { RtGeometryLife::Refit } else { position_life };
    // Both are local resolver keys for host uploads, never title addresses.
    const INDEX_UPLOAD: u64 = 1;
    const VERTEX_UPLOAD: u64 = 3;
    for (slot, row) in geometry.iter_mut().enumerate() {
        let Geometry::Triangles { index_format, vertex_format, index_buffer, indices, vertices, vertex_buffer,
            vertex_stride, .. } = row else { continue };
        let (stride, reverse) = vertex_layout(*index_format, *vertex_stride);
        *vertex_stride = stride;
        if *vertex_format == vertex::QUANTISED_FORMAT {
            let address = vertex_buffer.checked_sub(vertex::HEADER_BYTES).context("engine vertex header address")?;
            let extent = vertex::bytes(*vertices, stride).context("engine vertex data extent")?;
            let (source, offset, _) = geometry_range(list, address, extent, false)
                .context("engine vertex header has no current GPU owner")?;
            // SAFETY: the published source includes the quantisation header
            // and every position, and the converted buffer remains live.
            let positions = unsafe {
                vertex::record(&builder.device, commands, builder.conversion(position_life), (&source, offset), (*vertices, stride))?
            };
            *compute_changed = true;
            list.note_host_buffer_access(&positions.resource, &positions.record_slot, true);
            list.keep_engine_rt_conversion(Arc::clone(&positions));
            vertex_uploads[slot] = Some(positions);
            *vertex_buffer = VERTEX_UPLOAD;
            *vertex_format = DXGI_FORMAT_R32G32B32_FLOAT.0 as u32;
            *vertex_stride = 12;
            QUANTISED_ROWS.fetch_add(1, Ordering::Relaxed);
        }
        if *index_buffer == 0 {
            // The console uses VertexCount when the index address is null,
            // even when the descriptor still carries an index format.
            *index_format = DXGI_FORMAT_UNKNOWN.0 as u32;
            *indices = 0;
        }
        // The SDK's refit uses the captured generation's topology. DXR
        // updates may change positions and transforms, while the linear
        // indices and authored leaf order stay valid across refits.
        if let Some(previous) = previous_indices {
            if let Some(converted) = &previous[slot] {
                *index_buffer = converted.source;
                *index_format = converted.format;
                *indices = converted.count;
                list.note_host_buffer_access(&converted.buffer.resource, &converted.buffer.record_slot, false);
                list.keep_engine_rt_conversion(Arc::clone(&converted.buffer));
            }
            continue;
        }
        if let (Some(rows), Some(selection)) = (&rows, &selection) {
            let selected = &rows[slot];
            // An empty row keeps its GeometryIndex with one degenerate
            // triangle. Real rows use only the engine's exact leaf IDs.
            let (source, format) = if selected == &[[u32::MAX, 0]] || *index_buffer == 0 {
                (None, 0)
            } else {
                let info = match *index_format {
                    index::MESHLET_FORMAT => {
                        let cpu = input.meshlets.get(index_buffer).map(Arc::as_ref);
                        Some(meshlet_source(list, &builder.device, *index_buffer, 12, cpu)?.0)
                    }
                    42 | 57 => {
                        let stride = if *index_format == 42 { 4 } else { 2 };
                        let bias = *index_buffer & 3;
                        let bytes = (bias + u64::from(*indices) * stride).next_multiple_of(4);
                        geometry_range(list, *index_buffer - bias, bytes, false)
                            .map(|(buffer, offset, _)| (buffer, offset + bias, bytes - bias))
                    }
                    _ => None,
                }.context("streamed primitive index source has no current GPU owner")?;
                (Some(info), *index_format)
            };
            // SAFETY: the source and shared selection belong to this list.
            // The output is retained immediately, even if BLAS setup fails.
            let buffer = unsafe {
                index::select(&builder.device, commands, builder.conversion(index_life), source.as_ref().map(|(buffer, offset, bytes)| (buffer, *offset, *bytes)),
                    (format, *vertices, reverse), selection, slot)?
            };
            *compute_changed = true;
            list.note_host_buffer_access(&buffer.resource, &buffer.record_slot, true);
            list.keep_engine_rt_conversion(Arc::clone(&buffer));
            *index_buffer = INDEX_UPLOAD;
            // LeafRehydration applies the authored Transform3x4 before
            // packing the vertices. Only the later packing is cancelled
            // by LoadInstances using the BLAS header at +0x3c. Keep the
            // original geometry matrix for DXR, just as on regular rows.
            *index_format = DXGI_FORMAT_R32_UINT.0 as u32;
            *indices = u32::try_from(selected.len() * 3).context("streamed DXR index count")?;
            index_uploads[slot] = Some(ConvertedIndices { source: *index_buffer, count: *indices, format: *index_format, buffer });
            continue;
        }
        if *index_format != index::MESHLET_FORMAT {
            continue;
        }
        let layout = (*index_buffer, *indices, *vertices, reverse);
        let buffer = match flat.entry(layout) {
            std::collections::hash_map::Entry::Occupied(entry) => entry.into_mut(),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let minimum = 12 + u64::from(*indices / 3) * 4;
                let cpu = input.meshlets.get(index_buffer).map(Arc::as_ref);
                let ((source, offset, bytes), _) = meshlet_source(list, &builder.device, *index_buffer, minimum, cpu)?;
                // SAFETY: the geometry lease or shadow refresh pins the
                // engine's index input, and the compute output is list-owned.
                let indices = unsafe {
                    index::record(&builder.device, commands, builder.conversion(index_life), (&source, offset, bytes), *indices, *vertices, reverse)?
                };
                *compute_changed = true;
                list.note_host_buffer_access(&indices.resource, &indices.record_slot, true);
                list.keep_engine_rt_conversion(Arc::clone(&indices));
                entry.insert(indices)
            }
        };
        *index_format = DXGI_FORMAT_R16_UINT.0 as u32;
        index_uploads[slot] = Some(ConvertedIndices {
            source: *index_buffer, count: *indices, format: *index_format, buffer: buffer.clone(),
        });
    }
    let converted = previous_indices.cloned().unwrap_or_else(|| Arc::from(index_uploads));
    let resolve = |slot: usize, address, bytes| {
        if let Some(transform) = transforms.get(&address) {
            return Some((transform.resource().clone(), transform.offset()));
        }
        if address == VERTEX_UPLOAD && let Some(positions) = &vertex_uploads[slot] {
            return Some((positions.resource.clone(), positions.offset()));
        }
        if let Some(indices) = &converted[slot] && indices.source == address {
            return Some((indices.buffer.resource.clone(), indices.buffer.offset()));
        }
        geometry_range(list, address, bytes, false).map(|(resource, offset, _)| (resource, offset))
    };
    let prepared = builder.prepare_build(desc, PreparedInput::Bottom(&geometry), resolve, options.ask_size,
        #[cfg(test)] None)?;
    let owners = (publish || !transforms.is_empty()).then(|| Arc::new(ConvertedGeometry {
        _indices: Arc::clone(&converted), _vertices: vertex_uploads, _transforms: transforms,
    }));
    let geometry = if publish {
        geometry::Inputs::from_prepared(&prepared, owners.clone())?.map(Arc::new)
    } else { None };
    // SAFETY: producers were recorded before this command. The owners and
    // all temporary uploads are retained by the list through its fence.
    let mut recorded = unsafe { builder.record_prepared(commands, prepared) };
    recorded._geometry = owners;
    let refit_indices = (desc.inputs.flags & ALLOW_UPDATE != 0 || previous_indices.is_some()).then_some(converted);
    Ok((recorded, Metadata::Bottom { stream: stream.clone(), selection: selection.filter(|_| publish), refit_indices, geometry }))
}

fn top(
    builder: &mut Builder, list: &HostList, commands: &ID3D12GraphicsCommandList4, desc: BuildDesc, scene: &SceneInput,
    dependencies: &Addresses,
) -> Result<(Recorded, InstanceMetadata)> {
    let mut streams = Vec::new();
    let mut distinct_streams = HashSet::new();
    let publish = published_scenes();
    let mut selections = if publish { Vec::with_capacity(scene.instances.len()) } else { Vec::new() };
    let mut geometry = Vec::with_capacity(selections.capacity());
    let instances = scene.instances.iter().copied().map(|mut instance| {
        // The SDK clears the participation byte when either mask or BLAS
        // is zero. Retain the slot and the authored ID for hit indexing.
        if instance.id_and_mask >> 24 == 0 || instance.bottom_level == 0 {
            instance.bottom_level = 0;
            instance.id_and_mask &= 0x00ff_ffff;
            instance.transform = [1., 0., 0., 0., 0., 1., 0., 0., 0., 0., 1., 0.];
            instance.contribution_and_flags &= 0x00ff_ffff;
            if publish {
                selections.push(None);
                geometry.push(None);
            }
            return Ok((instance, None));
        }
        let level = dependency(dependencies, instance.bottom_level)?;
        if let Metadata::Bottom { stream, selection, geometry: inputs, .. } = &level.metadata {
            if let Some(stream) = stream && distinct_streams.insert(Arc::as_ptr(stream)) {
                streams.push(Arc::clone(stream));
            }
            if publish {
                selections.push(selection.clone());
                geometry.push(inputs.clone());
            }
        } else {
            anyhow::bail!("engine scene instance references a top-level generation");
        }
        // Bits 6 and 7 are console flags. The retained source rows still
        // carry them for a pass to implement their shader semantics.
        instance.contribution_and_flags &= 0x0fff_ffff;
        Ok((instance, Some(Arc::clone(&level.structure))))
    }).collect::<Result<Vec<_>>>()?;
    // Keep source ID, mask, contribution, flags and full BLAS VA at the
    // DXR InstanceIndex. GeometryIndex and PrimitiveIndex stay in input
    // order in the BLAS. The renderer can join those to its material data.
    let rows = scene.instances.iter().map(|instance| [
        instance.id_and_mask, instance.contribution_and_flags,
        instance.bottom_level as u32, (instance.bottom_level >> 32) as u32,
    ]).collect::<Vec<_>>();
    let (upload, bytes) = InstanceMetadata::stage_rows(builder, &rows)?;
    // SAFETY: the upload and every exact referenced BLAS generation
    // remain in the returned recording.
    let builds = unsafe {
        builder.build_with_payload(commands, desc, PreparedInput::Top(&instances), |_, _| None, false,
            #[cfg(test)] None)?
    };
    // The hand-off already pinned each logical BLAS dependency. Declare
    // each selected resource once even if thousands of rows reference it.
    for level in dependencies.values().filter_map(|entry| entry.get()?.as_ref()) {
        list.note_host_buffer_access(&level.structure.buffer, &level.structure.record_slot, false);
    }
    Ok((builds, InstanceMetadata {
        upload, bytes, membership: scene.membership, count: rows.len(), streams, selections, geometry,
    }))
}

fn asks_compacted_size(build: &Build) -> bool {
    // The SDK descriptors carry the engine's exact requested slots.
    // Rehydration supplies no slot, even if its BLAS permits compaction.
    !build.compacted_slots.is_empty()
        && matches!(&build.input, BuildInput::Bottom(Some(_)))
        && build.desc.inputs.flags & (PERFORM_UPDATE | ALLOW_COMPACTION) == ALLOW_COMPACTION
}

pub(in crate::dxr) fn record(list: &HostList, builds: Vec<Build>, pending: Vec<Pending>, streamed: bool) -> (bool, bool) {
    let Some(host) = crate::host::host() else { return (false, false) };
    let Ok(commands) = list.list.cast::<ID3D12GraphicsCommandList7>() else { return (false, false) };
    let Ok(mut builder) = Builder::new(&host.device) else { return (false, false) };
    let owner = list.engine_rt();
    builder.scratch = Some(Arc::clone(&owner.scratch));
    builder.writer = Arc::clone(&owner.writer);
    let queries = builds.iter().filter(|build| asks_compacted_size(build)).count();
    if queries != 0 {
        match PostbuildBatch::new(&builder.device, queries) {
            Ok(batch) => builder.postbuild = Some(batch),
            Err(error) => {
                tracing::warn!(queries, %error, "engine AS compacted size buffer unavailable");
                return (false, false);
            }
        }
    }
    list.flush_indirect();
    // SAFETY: orders the skinning UAV writes and previous batches on this
    // list. Like the engine's SDK batch, each build takes a separate
    // scratch range until the next batch dependency.
    unsafe { gpu_barriers!(commands, ResourceBarrier, &[crate::pandora_native_rec::uav_barrier(None)]) };
    owner.scratch.begin_batch();
    let mut compute_changed = false;
    let mut success = true;
    for (build, pending) in builds.into_iter().zip(pending) {
        let ask_size = asks_compacted_size(&build);
        let mut desc = build.desc;
        let input = build.input;
        let topology = if let BuildInput::Bottom(Some(input)) = &input {
            Some(input.geometry.iter().copied().map(update_shape).collect::<Arc<[_]>>())
        } else {
            None
        };
        let mut seeded = false;
        let mut previous = None;
        if desc.inputs.flags & PERFORM_UPDATE != 0 {
            if let Ok(old) = dependency(&pending.dependencies, desc.source)
                && old.topology == topology && old.structure.flags & ALLOW_UPDATE != 0
            {
                list.note_host_buffer_access(&old.structure.buffer, &old.structure.record_slot, false);
                builder.structures.insert(StructureKey { console: desc.source, subtree: None }, Arc::clone(&old.structure));
                previous = Some(&old.metadata);
            } else if topology.is_some() {
                // The refit command still supplies the complete current
                // positions and indices after skinning. Seed a native
                // generation here if we missed the original build.
                desc.inputs.flags = (desc.inputs.flags & !PERFORM_UPDATE) | ALLOW_UPDATE;
                desc.source = 0;
                seeded = true;
            }
        }
        let recorded = match input {
            BuildInput::Bottom(Some(input)) => bottom(&mut builder, list, &commands, desc, &input, &mut compute_changed,
                BottomOptions { ask_size, previous }),
            BuildInput::Top(Some(scene)) => top(&mut builder, list, &commands, desc, &scene, &pending.dependencies)
                .map(|(recorded, instances)| (recorded, Metadata::Scene(instances))),
            _ => Err(anyhow::anyhow!("engine build input unavailable")),
        };
        if desc.inputs.top && published_scenes() {
            let structure = builder.get(desc.dest);
            let payload = if let Ok((_, Metadata::Scene(instances))) = &recorded {
                structure.as_ref().map(|structure| (structure, instances))
            } else {
                None
            };
            if let Err(error) = scene::publish(list, &builder.device, &commands, desc.dest, payload) {
                let _ = scene::publish(list, &builder.device, &commands, desc.dest, None);
                tracing::warn!(dest = format_args!("{:#x}", desc.dest), %error, "engine scene publication refused");
            }
        }
        match recorded {
            Ok((recorded, metadata)) => {
                owner.publish_compacted_size(&build.compacted_slots, recorded.postbuild_output.as_ref());
                let kind = if desc.inputs.top { 2 } else { usize::from(desc.inputs.flags & PERFORM_UPDATE != 0) };
                BUILDS[kind].fetch_add(1, Ordering::Relaxed);
                if seeded {
                    BUILDS[4].fetch_add(1, Ordering::Relaxed);
                }
                publish(list, &owner, builder.get(desc.dest), &pending.result, recorded, metadata, topology);
            }
            Err(error) => {
                let _ = pending.result.set(None);
                owner.publish_compacted_size(&build.compacted_slots, None);
                success = false;
                refused(desc, streamed, error);
            }
        }
        builder.forget(desc.dest);
    }
    if let Some(batch) = builder.postbuild && batch.used.get() != 0 {
        list.keep(&batch.output);
        list.keep(&batch.readback);
        // SAFETY: all batch writes were recorded on this list and it
        // retains the resources until retirement. The SDK's following
        // copies read the same output buffer at each producer's slot.
        unsafe { copy_compacted_sizes(&commands, &batch.output, &batch.readback, batch.used.get()) };
    }
    static LAST: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let last = LAST.load(Ordering::Relaxed);
    if (last == 0 || frame.saturating_sub(last) >= 120)
        && LAST.compare_exchange(last, frame.max(1), Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        let [blas, refits, tlas, compactions, seeded] = BUILDS.each_ref().map(|total| total.load(Ordering::Relaxed));
        let quantised_rows = QUANTISED_ROWS.load(Ordering::Relaxed);
        tracing::info!(frame, blas, refits, tlas, compactions, seeded, quantised_rows, "engine DXR builds recorded");
    }
    (compute_changed, success)
}

fn publish(list: &HostList, owner: &Arc<Recording>, structure: Option<Arc<Structure>>, result: &Generation, mut build: Recorded,
    metadata: Metadata, topology: Option<Arc<[Geometry]>>,
) {
    if let Some(structure) = structure {
        list.note_host_buffer_access(&structure.buffer, &structure.record_slot, true);
        let _ = result.set(Some(NativeGeneration {
            owner: Arc::clone(owner), structure, compacted_size: build.compacted_size.take(), metadata, topology,
        }));
    }
    list.keep_engine_rt(build);
}

pub(in crate::dxr) fn record_compact(list: crate::object::This, dest: u64, source: u64) {
    let _order = crate::dxr::engine::translation_order();
    let (source_generation, result) = {
        let mut addresses = addresses();
        let source = addresses.get(&source).cloned();
        let result = Arc::new(OnceLock::new());
        addresses.insert(dest, Arc::clone(&result));
        (source, result)
    };
    let Some(source_generation) = source_generation else {
        let _ = result.set(None);
        return;
    };
    let completed = Arc::clone(&result);
    crate::list::external_ordered(list, move |list| {
        let owner = list.engine_rt();
        let Some(Some(source)) = source_generation.get() else {
            let _ = result.set(None);
            return false;
        };
        if source.structure.flags & ALLOW_COMPACTION == 0 {
            let _ = result.set(None);
            return false;
        }
        let Some(host) = crate::host::host() else { return false };
        let Ok(commands) = list.list.cast::<ID3D12GraphicsCommandList4>() else { return false };
        let Ok(mut builder) = Builder::new(&host.device) else { return false };
        builder.writer = Arc::clone(&owner.writer);
        let bytes = if source.owner.completed.load(Ordering::Acquire) {
            // SAFETY: publication of completion follows the GPU fence.
            source.compacted_size.as_ref().and_then(|size| unsafe { size.bytes().ok() })
        } else {
            None
        };
        list.note_host_buffer_access(&source.structure.buffer, &source.structure.record_slot, false);
        // SAFETY: source precedes this copy, was built with compaction
        // enabled, and its original size is an upper bound on the copy.
        let compact = unsafe {
            builder.compact_to(&commands, dest, &source.structure, bytes.unwrap_or(source.structure.size), None)
        };
        if let Ok(recorded) = compact {
            BUILDS[3].fetch_add(1, Ordering::Relaxed);
            let structure = builder.get(dest);
            if published_scenes() && let Metadata::Scene(instances) = &source.metadata {
                let payload = structure.as_ref().map(|structure| (structure, instances));
                if let Err(error) = scene::publish(list, &builder.device, &commands, dest, payload) {
                    let _ = scene::publish(list, &builder.device, &commands, dest, None);
                    tracing::warn!(dest = format_args!("{dest:#x}"), %error, "compacted engine scene publication refused");
                }
            }
            publish(list, &owner, structure, &result, recorded, source.metadata.clone(), source.topology.clone());
        } else {
            let _ = result.set(None);
        }
        false
    });
    let _ = completed.set(None);
}

pub(crate) use scene::{shadow_table_words, shadow_words};

#[cfg(feature = "diagnostics")]
fn scene_generations(scenes: &[u64]) -> Result<Vec<Generation>> {
    let addresses = addresses();
    scenes.iter().map(|&address| addresses.get(&address).cloned()
        .with_context(|| format!("engine scene {address:#x} unpublished"))).collect()
}

#[cfg(feature = "diagnostics")]
fn ready_scene<'a>(owner: &Arc<Recording>, generation: &'a Generation) -> Result<(&'a NativeGeneration, &'a InstanceMetadata)> {
    let generation = generation.get().context("engine scene is still translating")?
        .as_ref().context("engine scene did not build")?;
    ensure!(Arc::ptr_eq(owner, &generation.owner) || generation.owner.submitted.load(Ordering::Acquire),
        "engine scene producer has yet to submit");
    let Metadata::Scene(instances) = &generation.metadata else { anyhow::bail!("engine scene has no instance data") };
    Ok((generation, instances))
}

pub(crate) fn surface_addresses(binding: &Binding, table: u64) -> Option<[u64; 3]> {
    const SCENE_VIEWS: [u64; 3] = [0x20, 0x80, 0xe0];
    let snapshot = binding.table(table)?;
    let mut addresses = [0; 3];
    for (out, offset) in addresses.iter_mut().zip(SCENE_VIEWS) {
        let view = snapshot.view(table.checked_add(offset)?)?;
        // The console AS descriptor is carried by the logical side-table
        // address. The published D3D12 view itself can be a typed null.
        if view.address == 0 || !view.address.is_multiple_of(256) {
            return None;
        }
        *out = view.address;
    }
    Some(addresses)
}

pub(crate) fn bind_surface_scenes(list: &HostList, binding: &Binding, table: u64) -> Result<[[u32; 3]; 3]> {
    let addresses = surface_addresses(binding, table).context("surface trace scene descriptors unavailable")?;
    scene::surface_words(list, &binding.identity, addresses)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn capture_surface_cells(list: &HostList, frame: u64, label: &str, scenes: [u64; 3]) {
    if let Err(error) = scene::capture_surface_cells(list, label, scenes) {
        tracing::warn!(frame, ?scenes, %error, "engine surface cell readback refused");
    }
}

/// Join the three bound engine scenes to the publications their GPU reader
/// would observe. The title still owns the producer fences and scene rotation.
#[cfg(feature = "diagnostics")]
pub(crate) fn sample_surface_readiness(list: &HostList, heap: &IdentityRead, scenes: [u64; 3], frame: u64) {
    match scene::readiness(list, heap, &scenes, "surface", frame) {
        Ok(probe) => list.defer_rt_readiness(probe),
        Err(error) => tracing::info!(frame, ?scenes, %error, "engine GPU surface scene availability"),
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) struct SurfaceScenes {
    _generations: Vec<Generation>,
}

/// Each published view comes from the immutable table used by the surface
/// dispatch. The first six walks choose between the first two views. The
/// seventh uses the third. Resolve the three together before pinning any.
#[cfg(feature = "diagnostics")]
pub(crate) fn pin_surface_scenes(list: &HostList, scenes: [u64; 3]) -> Result<[(u64, usize, usize, usize); 3]> {
    let generations = scene_generations(&scenes)?;
    let owner = list.engine_rt();
    let ready = generations.iter().map(|generation| ready_scene(&owner, generation)).collect::<Result<Vec<_>>>()?;
    let mut metadata = [(0, 0, 0, 0); 3];
    for (out, (generation, instances)) in metadata.iter_mut().zip(ready) {
        let streamed_leaves = instances.streams.iter().map(|stream| stream.leaves.len()).sum();
        let transformed = instances.streams.iter().filter(|stream| stream.has_geometry_transform()).count();
        *out = (instances.membership, instances.count, streamed_leaves, transformed);
        list.note_host_buffer_access(&generation.structure.buffer, &generation.structure.record_slot, false);
    }
    list.keep_engine_surface(SurfaceScenes { _generations: generations });
    Ok(metadata)
}

fn refused(desc: BuildDesc, streamed: bool, error: anyhow::Error) {
    static REFUSALS: AtomicU64 = AtomicU64::new(0);
    let count = REFUSALS.fetch_add(1, Ordering::Relaxed) + 1;
    if count <= 16 || count.is_power_of_two() {
        tracing::warn!(count, top = desc.inputs.top, streamed, dest = format_args!("{:#x}", desc.dest),
            flags = format_args!("{:#x}", desc.inputs.flags), %error, "engine DXR build refused");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn engine_vertex_stride_keeps_the_meshlet_winding_separate() {
        assert_eq!(vertex_layout(57, 12 | index::REVERSE_WINDING), (12, false));
        assert_eq!(vertex_layout(index::MESHLET_FORMAT, 12 | index::REVERSE_WINDING), (12, true));
    }

}
