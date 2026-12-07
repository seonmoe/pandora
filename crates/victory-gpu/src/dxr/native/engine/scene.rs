//! Publish the scene produced by a GPU command into a stable view for its
//! logical engine allocation. Shadow lists can be recorded before the next
//! scene producer. The shader must read the pair that reached GPU execution.

use super::InstanceMetadata;
use super::super::{Structure, buffer, upload};
use crate::host::{HostList, host, transition};
use crate::pandora_native_heap::{BufferKind, BufferWindow, IdentityRead, SlotView, TableAlloc};
use crate::pandora_native_rec::{ResourceId, TrackedResource};
#[cfg(feature = "diagnostics")]
use crate::texback::ReadBack;
use anyhow::{Context, Result, ensure};
use std::collections::{HashMap, hash_map::Entry};
use std::sync::{Arc, Mutex, OnceLock};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

const READ: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const WRITE: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_DEST;
#[cfg(feature = "diagnostics")]
const COPY: D3D12_RESOURCE_STATES = D3D12_RESOURCE_STATE_COPY_SOURCE;
const BYTES: u64 = 16;

struct Cell {
    words: ID3D12Resource,
    record_slot: Arc<crate::recording_slots::ObjectSlot>,
    published: Mutex<Option<Arc<Publication>>>,
}

struct Publication {
    table: TableAlloc,
    view_key: u64,
    #[cfg(feature = "diagnostics")]
    census: Option<(std::sync::Weak<Structure>, Vec<std::sync::Weak<super::ConvertedGeometry>>)>,
}

impl Publication {
    fn words(&self) -> [u32; 4] {
        [self.table.first, self.table.first + 1, self.view_key as u32, (self.view_key >> 32) as u32]
    }
}

static CELLS: OnceLock<Mutex<HashMap<u64, Arc<Cell>>>> = OnceLock::new();

#[cfg(feature = "diagnostics")]
pub(super) fn visit_current(mut visit: impl FnMut(&Structure, &[std::sync::Weak<super::ConvertedGeometry>])) {
    let Some(cells) = CELLS.get() else { return };
    for cell in cells.lock().unwrap_or_else(|e| e.into_inner()).values() {
        let published = cell.published.lock().unwrap_or_else(|e| e.into_inner());
        if let Some((structure, inputs)) = published.as_ref().and_then(|p| p.census.as_ref())
            && let Some(structure) = structure.upgrade()
        {
            visit(&structure, inputs);
        }
    }
}

fn cell(device: &ID3D12Device5, address: u64) -> Result<Arc<Cell>> {
    let mut cells = CELLS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    Ok(match cells.entry(address) {
        Entry::Occupied(entry) => Arc::clone(entry.get()),
        Entry::Vacant(entry) => {
            let words = buffer(device, BYTES, D3D12_HEAP_TYPE_DEFAULT, READ)?;
            let record_slot = crate::recording_slots::ObjectSlot::for_object(&words);
            Arc::clone(entry.insert(Arc::new(Cell { words, record_slot, published: Mutex::default() })))
        }
    })
}

pub(super) fn retire(address: u64) {
    if let Some(cells) = CELLS.get() {
        cells.lock().unwrap_or_else(|e| e.into_inner()).remove(&address);
    }
}

pub(super) fn table(heap: &IdentityRead, structure: &Arc<Structure>, instances: &InstanceMetadata,
    publish_on: Option<&ID3D12Device5>,
) -> Result<TableAlloc> {
    let tlas = TrackedResource::buffer(ResourceId::next(), 1, structure.buffer.clone()).retain_owner(structure.clone());
    let buffer = instances.upload.resource();
    let metadata = TrackedResource::buffer(ResourceId::next(), 1, buffer.clone()).retain_owner(instances.upload.clone());
    let window = BufferWindow { offset: instances.upload.offset(), bytes: instances.bytes, backing_bytes: instances.upload.backing_bytes(),
        address: 0, stride: 0, kind: BufferKind::Raw };
    let metadata = SlotView::buffer(&metadata, &window, false)
        .map_err(|error| anyhow::anyhow!("engine instance metadata view: {error:?}"))?;
    let mut views = vec![SlotView::acceleration_structure(&tlas, structure.address()), metadata];
    if let Some(device) = publish_on {
        ensure!(instances.selections.len() == instances.count, "engine primitive table does not match the scene instance count");
        ensure!(instances.geometry.len() == instances.count, "engine geometry table does not match the scene instance count");
        // A regular build keeps the engine's triangle order. For a streamed
        // instance the ordinal comes from its BLAS upload, never a new lookup
        // at the logical address, which may already name another generation.
        let mut owners = Vec::new();
        let mut slots = Vec::with_capacity(instances.count.max(1));
        let mut geometry_slots = Vec::with_capacity(instances.count.max(1));
        for (selection, geometry) in instances.selections.iter().zip(&instances.geometry) {
            slots.push(if let Some(selection) = selection {
                let table = selection.table(heap)?;
                let first = table.first;
                owners.push(table);
                first
            } else { 0 });
            geometry_slots.push(if let Some(geometry) = geometry {
                let table = geometry.table(device, heap)?;
                let first = table.first;
                owners.push(table);
                first
            } else { 0 });
        }
        let owners = Arc::new(owners);
        // The ordinal map stays at metadata + 1 and the position inputs
        // are at metadata + 2. Both refer to the TLAS build generations.
        for mut slots in [slots, geometry_slots] {
            if slots.is_empty() { slots.push(0); }
            let bytes = size_of_val(slots.as_slice()) as u64;
            let backing = TrackedResource::buffer(ResourceId::next(), 1, upload(device, &slots)?)
                .retain_owner(owners.clone());
            let window = BufferWindow { offset: 0, bytes, backing_bytes: bytes, address: 0, stride: 0, kind: BufferKind::Raw };
            views.push(SlotView::buffer(&backing, &window, false)
                .map_err(|error| anyhow::anyhow!("engine instance input view: {error:?}"))?);
        }
    }
    heap.make_persistent_snapshot(&views).context("no native heap slots for the engine scene")
}

pub(super) fn publish(list: &HostList, device: &ID3D12Device5, commands: &ID3D12GraphicsCommandList4,
    address: u64, scene: Option<(&Arc<Structure>, &InstanceMetadata)>,
) -> Result<()> {
    let cell = cell(device, address)?;
    let publication = if let Some((structure, instances)) = scene {
        let heap = crate::pandora_native_heap::publication::pin_title_tables()
            .context("no native descriptor publication heap for the engine scene publisher")?;
        Some(Arc::new(Publication {
            table: table(&heap, structure, instances, Some(device))?,
            view_key: heap.view_key() as u64,
            #[cfg(feature = "diagnostics")]
            census: crate::host::memory_trace_enabled().then(|| {
                let mut unique = std::collections::HashSet::new();
                let inputs = instances.geometry.iter().flatten()
                    .filter_map(|inputs| inputs.converted())
                    .filter(|converted| unique.insert(Arc::as_ptr(converted)))
                    .map(Arc::downgrade).collect();
                (Arc::downgrade(structure), inputs)
            }),
        }))
    } else {
        None
    };
    let words = publication.as_deref().map_or([0; 4], Publication::words);
    let (upload, offset, data) = list.scratch_at(BYTES).context("no engine scene publication staging")?;
    // SAFETY: the list owns this mapped span through the submission fence
    // and all four words are initialised.
    unsafe { data.cast::<[u32; 4]>().write_unaligned(words) };
    list.note_host_buffer_access(&cell.words, &cell.record_slot, true);
    list.keep(&cell.words);
    // SAFETY: the cell belongs to this engine allocation and the list owns
    // both resources. Every reader observes it in the shader resource state.
    unsafe {
        gpu_barriers!(commands, ResourceBarrier, &[transition(&cell.words, READ, WRITE)]);
        gpu_command!(commands, Copy, CopyBufferRegion(&cell.words, 0, &upload, offset, BYTES));
        gpu_barriers!(commands, ResourceBarrier, &[transition(&cell.words, WRITE, READ)]);
    }
    #[cfg(feature = "diagnostics")]
    if let Some(frame) = crate::draw::dispatch_capture::scene_frame()
        && let (Some((_, instances)), Some(publication)) = (scene, &publication)
    {
        let label = format!("frame-{frame}-publish-{address:x}-slot{}-key{:x}-membership{:x}",
            publication.table.first, publication.view_key, instances.membership);
        crate::draw::dispatch_capture::scene(list, &label,
            &[(instances.upload.resource(), instances.upload.offset(), instances.bytes)], None);
    }
    // Submission order picks which table the cell owns. Keep the table it
    // replaced on this recording until the GPU has passed the replacement.
    let replaced = Mutex::new(Vec::new());
    list.defer_host(move || {
        let previous = std::mem::replace(&mut *cell.published.lock().unwrap_or_else(|e| e.into_inner()), publication.clone());
        if let Some(previous) = previous && !publication.as_ref().is_some_and(|publication| Arc::ptr_eq(publication, &previous)) {
            replaced.lock().unwrap_or_else(|e| e.into_inner()).push(previous);
        }
    });
    Ok(())
}

/// The GPU chooses the published generation after the title's producer
/// fences. The descriptor and cell stay alive through the consuming list.
pub(crate) fn shadow_words(list: &HostList, heap: &IdentityRead, address: u64) -> Result<[u32; 3]> {
    let cell = cell(&heap.device().cast()?, address)?;
    let backing = TrackedResource::buffer(ResourceId::next(), 1, cell.words.clone()).retain_owner(cell.clone());
    let window = BufferWindow { offset: 0, bytes: BYTES, backing_bytes: BYTES, address: 0, stride: 0, kind: BufferKind::Raw };
    let view = SlotView::buffer(&backing, &window, false)
        .map_err(|error| anyhow::anyhow!("engine scene cell view: {error:?}"))?;
    let slot = list.native_root(heap, view).context("no native heap slot for the engine shadow scene")?;
    list.note_host_buffer_access(&cell.words, &cell.record_slot, false);
    let key = heap.view_key() as u64;
    Ok([slot, key as u32, (key >> 32) as u32])
}

/// Bind the logical scene table in descriptor order. The shader chooses
/// its row from the same engine word that indexed the console table.
pub(crate) fn shadow_table_words(list: &HostList, heap: &IdentityRead,
    addresses: impl IntoIterator<Item = Option<u64>>) -> Result<[u32; 3]> {
    let device: ID3D12Device5 = heap.device().cast()?;
    let mut slots = addresses.into_iter().map(|address| match address {
        Some(address) if address != 0 => shadow_words(list, heap, address).map(|[slot, _, _]| slot),
        _ => Ok(0),
    }).collect::<Result<Vec<_>>>()?;
    slots.push(0); // Sentinel for an unbound or out-of-range row.
    let bytes = size_of_val(slots.as_slice()) as u64;
    let backing = TrackedResource::buffer(ResourceId::next(), 1, upload(&device, &slots)?);
    let window = BufferWindow { offset: 0, bytes, backing_bytes: bytes, address: 0, stride: 0, kind: BufferKind::Raw };
    let view = SlotView::buffer(&backing, &window, false)
        .map_err(|error| anyhow::anyhow!("engine scene table view: {error:?}"))?;
    let slot = list.native_root(heap, view).context("no native heap slot for the engine shadow scene table")?;
    let key = heap.view_key() as u64;
    Ok([slot, key as u32, (key >> 32) as u32])
}

#[cfg(feature = "diagnostics")]
struct Status {
    back: ReadBack,
    walks: usize,
    view_key: u64,
}

#[cfg(feature = "diagnostics")]
impl Status {
    fn words(&self, walk: usize) -> [u32; 4] {
        assert!(walk < self.walks);
        // SAFETY: the consuming list's fence completed, and the sample
        // recorded one publication per selected scene.
        let bytes = unsafe { std::slice::from_raw_parts(self.back.data().add(walk * BYTES as usize), BYTES as usize) };
        std::array::from_fn(|i| crate::dxr::dword(bytes, i * 4))
    }

    fn counts(&self) -> (usize, usize) {
        let mut missing = 0;
        let mut wrong_heap = 0;
        for walk in 0..self.walks {
            let [scene, metadata, key_lo, key_hi] = self.words(walk);
            if scene == 0 || metadata == 0 {
                missing += 1;
            } else if u64::from(key_lo) | (u64::from(key_hi) << 32) != self.view_key {
                wrong_heap += 1;
            }
        }
        (missing, wrong_heap)
    }
}

/// Bind the engine cells to a surface dispatch. The descriptor and its
/// owner live through the consuming list's fence. The cell publishes the
/// selected TLAS and instance metadata in GPU command order.
pub(super) fn surface_words(list: &HostList, heap: &IdentityRead, addresses: [u64; 3]) -> Result<[[u32; 3]; 3]> {
    let device: ID3D12Device5 = host().context("no host for the surface scene binding")?.device.cast()?;
    let key = heap.view_key() as u64;
    let mut words = [[0; 3]; 3];
    for (out, address) in words.iter_mut().zip(addresses) {
        let cell = cell(&device, address)?;
        list.note_host_buffer_access(&cell.words, &cell.record_slot, false);
        let backing = TrackedResource::buffer(ResourceId::next(), 1, cell.words.clone()).retain_owner(cell);
        let window = BufferWindow { offset: 0, bytes: BYTES, backing_bytes: BYTES,
            address: 0, stride: 0, kind: BufferKind::Raw };
        let view = SlotView::buffer(&backing, &window, false)
            .map_err(|error| anyhow::anyhow!("engine surface scene view: {error:?}"))?;
        let index = list.native_root(heap, view).context("no native slot for the surface scene cell")?;
        *out = [index, key as u32, (key >> 32) as u32];
    }
    Ok(words)
}

#[cfg(feature = "diagnostics")]
pub(super) fn capture_surface_cells(list: &HostList, label: &str, addresses: [u64; 3]) -> Result<()> {
    let device: ID3D12Device5 = host().context("no host for engine scene binding")?.device.cast()?;
    let cells = addresses.iter().map(|&address| cell(&device, address)).collect::<Result<Vec<_>>>()?;
    let ranges = cells.iter().map(|cell| (&cell.words, 0, BYTES)).collect::<Vec<_>>();
    let [a, b, c] = addresses;
    crate::draw::dispatch_capture::scene(list, &format!("{label}-cells-{a:x}-{b:x}-{c:x}"),
        &ranges, Some(READ));
    Ok(())
}

#[cfg(feature = "diagnostics")]
fn read_status(list: &HostList, cells: &[Arc<Cell>], view_key: u64) -> Result<Status> {
    let walks = cells.len();
    let back = host().context("no host for engine scene binding")?.read_back(BYTES * walks as u64)
        .context("no scene binding readback")?;
    for (index, cell) in cells.iter().enumerate() {
        list.note_host_buffer_access(&cell.words, &cell.record_slot, true);
        list.keep(&cell.words);
        // SAFETY: this recording retains the resources and restores the
        // shader-readable cell state before the ray query can execute.
        unsafe {
            gpu_barriers!(list.list, ResourceBarrier, &[transition(&cell.words, READ, COPY)]);
            gpu_command!(list.list, Copy, CopyBufferRegion(back.resource(), BYTES * index as u64, &cell.words, 0, BYTES));
            gpu_barriers!(list.list, ResourceBarrier, &[transition(&cell.words, COPY, READ)]);
        }
    }
    Ok(Status { back, walks, view_key })
}

#[cfg(feature = "diagnostics")]
pub(crate) struct Readiness {
    status: Status,
    pass: &'static str,
    eligible: u64,
}

#[cfg(feature = "diagnostics")]
impl Readiness {
    pub(crate) fn report(&self) {
        let (missing, wrong_heap) = self.status.counts();
        tracing::info!(eligible = self.eligible, walks = self.status.walks, ready = missing == 0 && wrong_heap == 0,
            missing, wrong_heap, "engine GPU {} scene availability", self.pass);
    }
}

#[cfg(feature = "diagnostics")]
pub(super) fn readiness(list: &HostList, heap: &IdentityRead, addresses: &[u64], pass: &'static str, eligible: u64) -> Result<Readiness> {
    use windows::core::Interface;
    let device = heap.device().cast()?;
    let cells = addresses.iter().map(|&address| cell(&device, address)).collect::<Result<Vec<_>>>()?;
    Ok(Readiness { status: read_status(list, &cells, heap.view_key() as u64)?, pass, eligible })
}

#[cfg(all(test, feature = "diagnostics"))]
mod tests {
    use super::*;
    use super::super::index::Selection;
    use super::super::super::{BuildInput, Builder, Geometry, tests as fixture};
    use crate::indirect::tests::WarpHarness;
    use crate::pandora_native_heap::{NativeHeap, NullTemplates};
    use windows::core::Interface;

    #[test]
    fn surface_candidates_keep_authored_identities_and_two_distances() -> Result<()> {
        let Some(mut gpu) = WarpHarness::on(false) else {
            eprintln!("DXR engine surface test skipped: no hardware D3D12 device");
            return Ok(());
        };
        let mut builder = Builder::new(&gpu.device)?;
        let Some(query) = fixture::Query::new(&builder.device, victory_shader::emit::host::ray_query_engine_surface_probe(), 24)?
            else { return Ok(()) };
        let terminal = fixture::Query::new(&builder.device, victory_shader::emit::host::ray_query_engine_surface_terminal_probe(), 24)?
            .context("hardware supports the surface candidate query but refused the terminal program")?;
        const SAMPLED_WORDS: usize = 46;
        const SAMPLED_BYTES: u64 = size_of::<[[u32; SAMPLED_WORDS]; 4]>() as u64;
        let sampled = fixture::Query::new(&builder.device, victory_shader::emit::host::ray_query_engine_surface_sampled_probe(), SAMPLED_BYTES)?
            .context("hardware supports the surface candidate query but refused the sampled program")?;
        let commands = gpu.list.cast::<ID3D12GraphicsCommandList4>()?;
        let heap = NativeHeap::with_directory(&gpu.device, NullTemplates::default(), 2)?;
        let lease = heap.pin_tables().context("native view heap unavailable")?;
        let key = lease.view_key() as u64;

        const REGULAR: u64 = 0x4000;
        const STREAMED: u64 = 0x5000;
        const TOP: u64 = 0x6000;
        const PRIMARY_FIRST: u64 = 0x7000;
        const INDEX: u64 = 0x8000;
        const TRANSFORM: u64 = 0x9000;
        let mut near = fixture::vertices(2.);
        for i in 0..3 { near.swap(i, 3 + i); } // Reverse facing.
        let far = fixture::vertices(3.);
        let positions = upload(&builder.device, &[near, [0.; 9], far])?;
        let indices = upload(&builder.device, &[u16::MAX, 2, 0, 1])?;
        let _earlier_upload = builder.stage_upload(16)?;
        let mut placement = builder.stage_upload(48)?;
        placement.write_words(&[1_f32, 0., 0., 0., 0., 1., 0., 0., 0., 0.5, 1., 0.].map(f32::to_bits));
        assert_ne!(placement.offset(), 0);
        let Geometry::Triangles { vertex_buffer, .. } = fixture::triangle() else { unreachable!() };
        let mut second = fixture::triangle();
        if let Geometry::Triangles { vertex_buffer, index_buffer, index_format, indices, transform, .. } = &mut second {
            *vertex_buffer += 36;
            *index_buffer = INDEX;
            *index_format = windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R16_UINT.0 as u32;
            *indices = 3;
            *transform = TRANSFORM;
        }
        let regular = [fixture::triangle()];
        let streamed = [fixture::triangle(), second];
        let mut stream_desc = fixture::request(STREAMED, false, 0);
        stream_desc.inputs.count = streamed.len() as u32;
        let mut streamed_instance = fixture::instance(STREAMED);
        streamed_instance.id_and_mask |= 1 << 23;
        streamed_instance.contribution_and_flags = 13;
        // Distinct scale and translation keep the triangle at 3 while
        // distinguishing both instance matrices from identity and each other.
        streamed_instance.transform[10] = 2.;
        streamed_instance.transform[11] = -3.;
        let inputs = [fixture::instance(REGULAR), streamed_instance];
        let mut scene_desc = fixture::request(TOP, true, 0);
        scene_desc.inputs.count = inputs.len() as u32;
        let mut primary_first_inputs = inputs;
        primary_first_inputs[0].transform[11] += 2.;
        let mut primary_first_desc = fixture::request(PRIMARY_FIRST, true, 0);
        primary_first_desc.inputs.count = inputs.len() as u32;
        use super::super::PreparedInput;
        let regular_build = builder.prepare_build(fixture::request(REGULAR, false, 0), PreparedInput::Bottom(&regular),
            |_, at, bytes| (at == vertex_buffer && bytes == 36).then(|| (positions.clone(), 0)), false, None)?;
        let streamed_build = builder.prepare_build(stream_desc, PreparedInput::Bottom(&streamed),
            |_, at, bytes| match (at, bytes) {
                (INDEX, 6) => Some((indices.clone(), 2)),
                (TRANSFORM, 48) => Some((placement.resource().clone(), placement.offset())),
                (_, 36) => Some((positions.clone(), 36 + at - vertex_buffer)),
                _ => None,
            }, false, None)?;
        let geometry = vec![super::super::geometry::Inputs::from_prepared(&regular_build, None)?.map(Arc::new),
            super::super::geometry::Inputs::from_prepared(&streamed_build, None)?.map(Arc::new)];
        // SAFETY: the three position ranges and the builds all survive
        // through completion, and the BLAS builders precede the TLAS.
        let builds = unsafe {
            (builder.record_prepared(&commands, regular_build),
            builder.record_prepared(&commands, streamed_build),
            builder.build(&commands, scene_desc, BuildInput::Top(&inputs), |_, _| None, false)?,
            builder.build(&commands, primary_first_desc, BuildInput::Top(&primary_first_inputs), |_, _| None, false)?)
        };
        let top = builder.get(TOP).context("no test TLAS")?;
        let primary_first = builder.get(PRIMARY_FIRST).context("no test TLAS with closer primary")?;
        let rows = inputs.map(|input| [input.id_and_mask, input.contribution_and_flags, input.bottom_level as u32, 0]);
        let (metadata_upload, bytes) = InstanceMetadata::stage_rows(&builder, &rows)?;
        assert_ne!(metadata_upload.offset(), 0);
        let instances = InstanceMetadata {
            upload: metadata_upload, bytes,
            count: rows.len(), membership: 1, streams: Vec::new(),
            selections: vec![None, Some(Arc::new(Selection::new(&builder.device, &[vec![[u32::MAX, 0]], vec![[29, 0]]], true)?))],
            geometry,
        };
        let published = Publication { table: table(&lease, &top, &instances, Some(&builder.device))?,
            view_key: key, census: None };
        let primary_first = Publication { table: table(&lease, &primary_first, &instances, Some(&builder.device))?,
            view_key: key, census: None };
        let stale = [published.table.first, published.table.first + 1, (key as u32) ^ 1, (key >> 32) as u32];
        let words = upload(&builder.device, &[published.words(), stale, primary_first.words()])?;
        let view = TrackedResource::buffer(ResourceId::next(), 1, words);
        let views = [0, 16, 32].map(|offset| SlotView::buffer(&view, &BufferWindow { offset, bytes: 16,
            backing_bytes: 48, address: 0, stride: 0, kind: BufferKind::Raw }, false).unwrap());
        let cells = lease.make_snapshot(&views).context("no test publication slots")?;
        let mut materials = [[0; 29]; 15];
        materials[1][0] = 0x200;
        materials[2][0] = 0x4000;
        materials[3][0] = 0x4600 | 0x1000;
        materials[4][13] = 38;
        materials[14][13] = 42;
        // The first indexed vertex contributes all the alpha. Its weight
        // is 1/16 at the rejecting origin and 1/8 at the threshold.
        materials[14][17] = 0.8_f32.to_bits();
        let material = TrackedResource::buffer(ResourceId::next(), 1, upload(&builder.device, &materials)?);
        let bytes = size_of_val(&materials) as u64;
        let view = SlotView::buffer(&material, &BufferWindow { offset: 0, bytes, backing_bytes: bytes,
            address: 0, stride: 0, kind: BufferKind::Raw }, false).unwrap();
        let material = lease.make_snapshot(&[view]).context("no test material slot")?;
        // A ray must observe the old descriptors after the producer-side
        // references have been dropped. The published table leases them.
        drop(instances);
        // SAFETY: the publication and view leases outlive both submissions.
        unsafe { record_call!(commands, SetDescriptorHeaps(&lease.heaps().map(Some))) };
        query.record_bound(&commands, None, &[cells.first, key as u32, (key >> 32) as u32, material.first]);
        gpu.submit_and_wait();
        assert_eq!(query.read::<6, 1>()[0], [3_f32.to_bits(), 29, 42, 2_f32.to_bits(), 0, 38]);
        // SAFETY: the reset list uses the same heap and retained publication.
        unsafe { record_call!(commands, SetDescriptorHeaps(&lease.heaps().map(Some))) };
        query.record_bound(&commands, None, &[cells.first + 1, key as u32, (key >> 32) as u32, material.first]);
        gpu.submit_and_wait();
        assert_eq!(query.read::<6, 1>()[0], [10_f32.to_bits(), u32::MAX, u32::MAX, 10_f32.to_bits(), u32::MAX, u32::MAX]);
        for (cell, expected) in [(0, [3., 2.]), (1, [10., 10.]), (2, [3., 4.])] {
            // SAFETY: the three publication cells and two scene tables
            // are retained until both output lanes have finished.
            unsafe { record_call!(commands, SetDescriptorHeaps(&lease.heaps().map(Some))) };
            terminal.record_bound(&commands, None, &[cells.first + cell, key as u32, (key >> 32) as u32]);
            gpu.submit_and_wait();
            let [primary, alternate] = expected.map(f32::to_bits);
            assert_eq!(terminal.read::<3, 2>(), [
                [primary, alternate, u32::from(cell != 1)], [2_f32.to_bits(), 2_f32.to_bits(), 0],
            ]);
        }
        // SAFETY: the same retained heap, material and ready scene back
        // all four sampled rays until the readback has finished.
        unsafe { record_call!(commands, SetDescriptorHeaps(&lease.heaps().map(Some))) };
        sampled.record_bound(&commands, None, &[cells.first, key as u32, (key >> 32) as u32, material.first]);
        gpu.submit_and_wait();
        let [near, far, miss] = [2_f32, 3., 10.].map(f32::to_bits);
        let sampled = sampled.read::<SAMPLED_WORDS, 4>();
        let hits: [[u32; 5]; 4] = sampled.map(|row| row[..5].try_into().unwrap());
        assert_eq!(hits, [
            [miss, u32::MAX, u32::MAX, 1, near], [far, 29, 14, 0, near],
            [far, 29, 14, 0, near], [miss, u32::MAX, u32::MAX, 3, near],
        ]);
        assert_eq!(sampled.map(|row| row[5]), [0xff0a_feaf; 4]);
        assert_eq!(sampled.map(|row| row[39]), [1, 2, 4, 0]);
        let mut inverse = fixture::instance(STREAMED).transform;
        inverse[10] = 0.5;
        inverse[11] = 1.5;
        for (lane, row) in sampled.iter().enumerate() {
            let actual: [f32; 24] = std::array::from_fn(|i| f32::from_bits(row[i + 6]));
            let mut expected = [0.; 24];
            if lane == 1 || lane == 2 {
                expected[..12].copy_from_slice(&streamed_instance.transform);
                expected[12..].copy_from_slice(&inverse);
            }
            assert_eq!(actual, expected, "instance transforms of lane {lane}");
            let actual: [f32; 9] = std::array::from_fn(|i| f32::from_bits(row[i + 30]));
            let expected = if lane == 1 || lane == 2 {
                [-1., -1., 2.5, 1., -1., 2.5, 0., 1., 3.5]
            } else { [0.; 9] };
            assert_eq!(actual, expected, "prepared geometry positions of lane {lane}");
            let front = if lane == 1 || lane == 2 {
                let inv = 5_f32.sqrt().recip();
                [0., inv, -4. * inv]
            } else { [0.; 3] };
            let expected = [front, front.map(|v| -v)];
            for (facing, normal) in expected.iter().enumerate() {
                for (axis, &reference) in normal.iter().enumerate() {
                    let actual = f32::from_bits(row[40 + facing * 3 + axis]);
                    assert!((actual - reference).abs() <= 1e-6, "normal lane {lane}, face {facing}, axis {axis}: {actual} vs {reference}");
                }
            }
        }
        drop((builds, published, primary_first, cells));
        eprintln!("DXR engine surface test executed ready, stale, clipped and sampled candidate reductions");
        Ok(())
    }
}
