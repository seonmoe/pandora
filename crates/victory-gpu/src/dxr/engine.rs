//! Engine RT inputs for the verified retail build. The prebuild call borrows
//! the scene rows; its result identifies the record later passed to the
//! frame recorder (0x75480 and 0x3260DB0). The ordinary batch and streamed
//! builder imports both supply the original geometry descriptors and the
//! command list after the engine has recorded the geometry producers.

use super::{BUILD_DESC_BYTES, BuildDesc, ELEMENT_BYTES, Element, Geometry, Inputs,
    COMPACTED_SIZE, POSTBUILD_DESC_BYTES, dword, geometries, qword, title_bytes};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

mod stream;
pub(super) use stream::StreamInput;

const SCENE_ROW_BYTES: usize = 96;
const SCENE_MEMBERSHIP: u64 = (1 << 35) - 1;
const REQUEST_COUNT: u32 = (1 << 26) - 1;
const REQUEST_TLAS: u32 = 1 << 28;
const RECORD_INPUTS: u64 = 0x28;

/// The release path uses inline DXR and the native descriptor heap.
pub(crate) fn shadows_available() -> bool {
    inline_raytracing() && crate::pipeline::preferred_binding_abi() == victory_shader::emit::BindingAbi::NativeHeap
}

pub(crate) fn inline_raytracing() -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    // The title reserves its virtual address window before the host's GPU
    // upload reservations. Capability probes must not create that host.
    let Some(host) = crate::host::made_host() else { return false };
    *SUPPORTED.get_or_init(|| crate::adapter::inline_raytracing_supported(&host.device))
}

/// Descriptor dwords of the scene views in root table 1, in walk order.
/// The low descriptor bits and bits above the title VA are view metadata.
pub(crate) fn shadow_views(hash: &str) -> &'static [u32] {
    victory_shader::emit::engine_shadow_views(hash)
}

/// Scene descriptors in root table 1 for the inline DXR consumers.
pub(crate) fn scene_views(hash: &str) -> &'static [u32] {
    let probe = victory_shader::emit::engine_probe_views(hash);
    let surface = victory_shader::emit::engine_surface_visibility_views(hash);
    if !surface.is_empty() { surface } else if probe.is_empty() { shadow_views(hash) } else { probe }
}

static ENABLED: OnceLock<()> = OnceLock::new();

pub fn enable() {
    let _ = ENABLED.set(());
}

pub(crate) fn enabled() -> bool {
    ENABLED.get().is_some() && shadows_available()
}

pub fn retire(address: u64) {
    if enabled() {
        super::native::engine::retire(address);
    }
}

#[derive(Clone, Debug)]
pub(super) struct SceneInput {
    pub membership: u64,
    pub instances: Vec<super::native::Instance>,
}

fn instance_flags(bits: u8) -> u8 {
    let opacity = if bits & 1 != 0 { 4 } else if bits & 2 != 0 { 8 } else { 0 };
    let facing = if bits & 4 != 0 { 1 } else if bits & 8 != 0 { 2 } else { 0 };
    opacity | facing | if bits & 16 != 0 { 0xc0 } else { 0 }
}

impl SceneInput {
    fn from_rows(rows: &[u8], membership: u64) -> Self {
        let instances = rows.chunks_exact(SCENE_ROW_BYTES).filter_map(|row| {
            let packed = qword(row, 0x48);
            if ((packed >> 24) & membership & SCENE_MEMBERSHIP) == 0 {
                return None;
            }
            Some(super::native::Instance {
                // The engine gives four columns, of which DXR uses three
                // rows. Copy float bits, including signed zeros and NaNs.
                transform: std::array::from_fn(|i| f32::from_bits(dword(row, 16 * (i % 4) + 4 * (i / 4)))),
                id_and_mask: dword(row, 0x40),
                contribution_and_flags: (packed as u32 & 0x00ff_ffff)
                    | (u32::from(instance_flags((packed >> 59) as u8)) << 24),
                bottom_level: qword(row, 0x50),
            })
        }).collect();
        Self { membership, instances }
    }
}

/// Owned source rows, captured while the engine request is live.
pub struct SceneRequest {
    input: SceneInput,
}

pub fn capture_scene_request(request: u64) -> Option<SceneRequest> {
    let request = title_bytes(request, 0x20)?;
    let kind = dword(&request, 0x10);
    if kind & REQUEST_TLAS == 0 {
        return None;
    }
    let count = (kind & REQUEST_COUNT) as usize;
    let rows = if count == 0 { Vec::new() } else { title_bytes(qword(&request, 0), count * SCENE_ROW_BYTES)? };
    Some(SceneRequest { input: SceneInput::from_rows(&rows, qword(&request, 0x18)) })
}

type Scenes = HashMap<u64, (Inputs, Arc<SceneInput>)>;
static SCENES: OnceLock<Mutex<Scenes>> = OnceLock::new();

pub fn publish_scene_request(record: u64, request: SceneRequest) {
    let mut scenes = SCENES.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner());
    scenes.remove(&record);
    if let Some(inputs) = record_inputs(record)
        && inputs.top && inputs.count as usize == request.input.instances.len()
    {
        scenes.insert(record, (inputs, Arc::new(request.input)));
    }
}

fn record_inputs(record: u64) -> Option<Inputs> {
    Inputs::parse(&title_bytes(record.checked_add(RECORD_INPUTS)?, super::INPUTS_BYTES)?)
}

thread_local! {
    // A stack-scoped association from the recorder's exact destination
    // and engine record to the SDK batch. Recording threads never share it.
    static RECORDING: RefCell<Scenes> = RefCell::new(HashMap::new());
}

pub fn with_recorded_scenes<T>(records: u64, destinations: u64, count: u32, record: impl FnOnce() -> T) -> T {
    let read = || {
        let bytes = (count as usize).checked_mul(8)?;
        let records = title_bytes(records, bytes)?;
        let destinations = title_bytes(destinations, bytes)?;
        let mut scenes = SCENES.get()?.lock().unwrap_or_else(|e| e.into_inner());
        Some(records.chunks_exact(8).zip(destinations.chunks_exact(8)).filter_map(|(rec, dest)| {
            let rec = qword(rec, 0);
            let (inputs, input) = scenes.remove(&rec)?;
            (record_inputs(rec)? == inputs).then_some((qword(dest, 0), (inputs, input)))
        }).collect())
    };
    let previous = RECORDING.replace(read().unwrap_or_default());
    let result = record();
    RECORDING.replace(previous);
    result
}

pub(super) enum BuildInput {
    Bottom(Option<BottomInput>),
    Top(Option<Arc<SceneInput>>),
}

pub(super) struct BottomInput {
    pub geometry: Vec<Geometry>,
    pub transforms: HashMap<u64, [u32; 12]>,
    pub meshlets: HashMap<u64, Arc<[u8]>>,
    pub stream: Option<Arc<StreamInput>>,
}

fn bottom_input(inputs: &Inputs) -> Option<BottomInput> {
    use super::native::engine::{MESHLET_FORMAT, capture_meshlets};
    let geometry = geometries(inputs)?;
    let mut transforms = HashMap::new();
    let mut meshlet_counts = HashMap::<u64, u32>::new();
    for row in &geometry {
        if let Geometry::Triangles { transform, .. } = *row && transform != 0
            && let std::collections::hash_map::Entry::Vacant(slot) = transforms.entry(transform)
        {
            // The converted geometry matrix is CPU-owned storage in the
            // engine record. Its pointer may be recycled before translation.
            let bytes = title_bytes(transform, 48)?;
            slot.insert(std::array::from_fn(|i| dword(&bytes, i * 4)));
        }
        if let Geometry::Triangles { index_format: MESHLET_FORMAT, index_buffer, indices, .. } = *row
            && index_buffer != 0 && indices != 0
        {
            let count = meshlet_counts.entry(index_buffer).or_default();
            *count = (*count).max(indices / 3);
        }
    }
    let meshlets = meshlet_counts.into_iter().filter_map(|(address, triangles)| {
        let minimum = 12 + u64::from(triangles) * 4;
        if crate::pandora_engine_geo::rt_published(address, minimum)
            || crate::pandora_tr::buffer(address, minimum).is_some()
            || crate::shadow::peek(address, minimum).is_some()
        {
            return None;
        }
        // The SDK descriptors and their CPU meshlets are borrowed here.
        // A thin worker can run after the title reuses that source window.
        Some((address, Arc::from(capture_meshlets(address, triangles)?)))
    }).collect();
    Some(BottomInput { geometry, transforms, meshlets, stream: None })
}

pub(super) struct Build {
    pub desc: BuildDesc,
    pub input: BuildInput,
    pub compacted_slots: Vec<u64>,
}

pub(super) fn capture_builds(count: u32, at: u64) -> Vec<Build> {
    capture(count, at, ELEMENT_BYTES, |_, bytes| {
        let element = Element::parse(bytes)?;
        let slots = if element.postbuilds == 0 {
            Vec::new()
        } else {
            let len = (element.postbuilds as usize).checked_mul(POSTBUILD_DESC_BYTES)?;
            if element.postbuilds > 8 { return None }
            title_bytes(element.postbuild_descs, len)?.chunks_exact(POSTBUILD_DESC_BYTES)
                .filter(|post| dword(post, 8) == COMPACTED_SIZE)
                .map(|post| qword(post, 0)).filter(|&address| address != 0 && address.is_multiple_of(8))
                .collect()
        };
        Some((element.desc, None, slots))
    })
}

pub(super) fn capture_rehydration(count: u32, at: u64, headers: u64) -> Vec<Build> {
    let cpu_headers = title_bytes(headers, (count as usize).min(4096) * 8);
    capture(count, at, BUILD_DESC_BYTES, |index, bytes| {
        let mut desc = BuildDesc::parse(bytes)?;
        // Both retail wrappers pass a parallel array of CPU aliases in
        // the fifth argument. The source in the fourth is a GPU VA.
        let header = cpu_headers.as_ref().map_or(0, |headers| qword(headers, index * 8));
        desc.source = 0;
        Some((desc, Some(header), Vec::new()))
    })
}

fn capture(count: u32, at: u64, stride: usize,
    desc: impl Fn(usize, &[u8]) -> Option<(BuildDesc, Option<u64>, Vec<u64>)>,
) -> Vec<Build> {
    let Some(bytes) = title_bytes(at, (count as usize).min(4096) * stride) else { return Vec::new() };
    bytes.chunks_exact(stride).enumerate().filter_map(|(index, bytes)| {
        let (desc, header, compacted_slots) = desc(index, bytes)?;
        if !desc.plausible() { return None }
        let input = if desc.inputs.top {
            BuildInput::Top(RECORDING.with_borrow(|recorded| {
                let (inputs, scene) = recorded.get(&desc.dest)?;
                (*inputs == desc.inputs).then(|| Arc::clone(scene))
            }))
        } else {
            BuildInput::Bottom(bottom_input(&desc.inputs).and_then(|mut input| {
                if let Some(at) = header {
                    // This stream supplies the authored subset. A full
                    // build would introduce triangles outside that subset.
                    input.stream = Some(Arc::new(StreamInput::capture(at, &input.geometry)?));
                }
                Some(input)
            }))
        };
        Some(Build { desc, input, compacted_slots })
    }).collect()
}

/// Native scenes borrow the DXR addresses from previous SDK hand-offs.
/// Keep registration and CPU translation together so a different title
/// thread can only pin a resolved producer. The original lists and
/// fences still order the GPU builds.
pub(super) fn translation_order() -> std::sync::MutexGuard<'static, ()> {
    static ORDER: Mutex<()> = Mutex::new(());
    ORDER.lock().unwrap_or_else(|e| e.into_inner())
}

pub(super) fn record(list: crate::object::This, builds: Vec<Build>, streamed: bool) -> bool {
    if builds.is_empty() {
        return false;
    }
    let _order = translation_order();
    let native = super::native::engine::register(&builds);
    let mut recorded = false;
    let listed = crate::list::external_ordered(list, |list| {
        let mut seen = [0; 11];
        let mut membership = 0;
        for build in &builds {
            match &build.input {
                BuildInput::Bottom(Some(input)) => {
                    seen[0] += 1;
                    seen[1] += input.geometry.len();
                    seen[4] += usize::from(build.desc.inputs.flags & super::PERFORM_UPDATE != 0);
                    if let Some(stream) = &input.stream {
                        seen[8] += 1;
                        seen[9] += stream.leaves.len();
                        seen[10] += usize::from(stream.has_geometry_transform());
                    }
                }
                BuildInput::Top(Some(scene)) => {
                    seen[2] += 1;
                    seen[3] += scene.instances.len();
                    membership |= scene.membership;
                }
                BuildInput::Bottom(None) => seen[5] += 1,
                BuildInput::Top(None) => seen[6] += 1,
            }
        }
        seen[7] = if streamed { seen[0] } else { 0 };
        static TOTAL: [AtomicU64; 11] = [const { AtomicU64::new(0) }; 11];
        static LAST: AtomicU64 = AtomicU64::new(0);
        for (total, count) in TOTAL.iter().zip(seen) {
            total.fetch_add(count as u64, Relaxed);
        }
        let frame = crate::frame::current();
        let last = LAST.load(Relaxed);
        if (last == 0 || frame.saturating_sub(last) >= 120)
            && LAST.compare_exchange(last, frame.max(1), Relaxed, Relaxed).is_ok()
        {
            let [blas, geometries, tlas, instances, updates, missing_blas, missing_tlas, packed, stream_inputs, stream_leaves, stream_transforms] =
                TOTAL.each_ref().map(|total| total.load(Relaxed));
            tracing::info!(frame, blas, geometries, tlas, instances, updates, missing_blas, missing_tlas, packed,
                membership, stream_inputs, stream_leaves, stream_transforms, "engine RT inputs recorded");
        }
        let (compute_changed, success) = super::native::engine::record(list, builds, native, streamed);
        recorded = success;
        compute_changed
    });
    listed && recorded
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_word(bytes: &mut [u8], at: usize, word: u32) {
        bytes[at..at + 4].copy_from_slice(&word.to_le_bytes());
    }

    fn write_address(bytes: &mut [u8], at: usize, address: u64) {
        bytes[at..at + 8].copy_from_slice(&address.to_le_bytes());
    }

    #[test]
    fn ordinary_batch_owns_exact_geometry_for_build_and_refit() {
        let mut triangle = [0; super::super::GEOMETRY_DESC_BYTES];
        for (at, word) in [(4, 1), (16, 57), (20, 6), (24, 6), (28, 4)] {
            write_word(&mut triangle, at, word);
        }
        for (at, word) in [(32, 0x5002), (40, 0x6010), (48, 24)] {
            write_address(&mut triangle, at, word);
        }
        let mut boxes = [0; super::super::GEOMETRY_DESC_BYTES];
        write_word(&mut boxes, 0, 1);
        for (at, word) in [(8, 2), (16, 0x7080), (24, 32)] {
            write_address(&mut boxes, at, word);
        }
        let pointers = [triangle.as_ptr() as u64, boxes.as_ptr() as u64];
        let mut batch = [[0; ELEMENT_BYTES]; 2];
        for (slot, element) in batch.iter_mut().enumerate() {
            write_address(element, 0, 0x4000 + slot as u64 * 0x100);
            for (at, word) in [(8, 1), (16, 2), (20, 1)] {
                write_word(element, at, word);
            }
            write_address(element, 24, pointers.as_ptr() as u64);
        }
        let mut postbuild = [0; POSTBUILD_DESC_BYTES];
        write_address(&mut postbuild, 0, 0x8008);
        write_word(&mut batch[0], 48, 1);
        write_address(&mut batch[0], 56, postbuild.as_ptr() as u64);
        write_word(&mut batch[1], 12, super::super::PERFORM_UPDATE);
        write_address(&mut batch[1], 32, 0x4000);
        let builds = capture_builds(2, batch.as_ptr() as u64);
        triangle.fill(0);
        boxes.fill(0);
        postbuild.fill(0);
        batch.fill([0; ELEMENT_BYTES]);
        let [build, refit] = builds.as_slice() else { panic!("expected build and refit") };
        assert_eq!((build.desc.dest, refit.desc.dest, refit.desc.source), (0x4000, 0x4100, 0x4000));
        assert_eq!(refit.desc.inputs.flags, super::super::PERFORM_UPDATE);
        assert_eq!(build.compacted_slots, [0x8008]);
        assert!(refit.compacted_slots.is_empty());
        for command in [build, refit] {
            let BuildInput::Bottom(Some(input)) = &command.input else { panic!("missing engine geometry") };
            assert!(input.stream.is_none());
            assert_eq!(input.geometry, [
                Geometry::Triangles { flags: 1, transform: 0, index_format: 57, vertex_format: 6,
                    indices: 6, vertices: 4, index_buffer: 0x5002, vertex_buffer: 0x6010, vertex_stride: 24 },
                Geometry::Boxes { flags: 0, count: 2, boxes: 0x7080, stride: 32 },
            ]);
        }
    }

    #[test]
    fn scene_batch_requires_the_recorder_destination_and_matching_inputs() {
        let mut row = [0; SCENE_ROW_BYTES];
        write_word(&mut row, 0x30, 7.0f32.to_bits());
        write_word(&mut row, 0x40, 0x8000_0042);
        write_address(&mut row, 0x48, (2 << 24) | 0x1234);
        write_address(&mut row, 0x50, 0x4000);
        let mut request = [0; 0x20];
        write_address(&mut request, 0, row.as_ptr() as u64);
        write_word(&mut request, 0x10, REQUEST_TLAS | 1);
        write_address(&mut request, 0x18, 2);
        let scene = capture_scene_request(request.as_ptr() as u64).unwrap();
        row.fill(0);

        let mut record = [0; RECORD_INPUTS as usize + super::super::INPUTS_BYTES];
        let inputs = &mut record[RECORD_INPUTS as usize..];
        write_word(inputs, 8, 1);
        write_address(inputs, 16, 0x5000);
        let records = [record.as_ptr() as u64];
        let destinations = [0x6000u64];
        publish_scene_request(records[0], scene);
        let mut batch = [[0; ELEMENT_BYTES]; 3];
        for (element, dest) in batch.iter_mut().zip([0x6100, 0x6000, 0x6000]) {
            write_address(element, 0, dest);
            element[8..32].copy_from_slice(&record[RECORD_INPUTS as usize..]);
        }
        write_address(&mut batch[1], 24, 0x7000);
        let builds = with_recorded_scenes(records.as_ptr() as u64, destinations.as_ptr() as u64, 1,
            || capture_builds(3, batch.as_ptr() as u64));
        let [wrong_dest, wrong_inputs, matched] = builds.as_slice() else { panic!("expected three scene builds") };
        assert!(matches!(wrong_dest.input, BuildInput::Top(None)));
        assert!(matches!(wrong_inputs.input, BuildInput::Top(None)));
        let BuildInput::Top(Some(scene)) = &matched.input else { panic!("missing engine scene") };
        let [instance] = scene.instances.as_slice() else { panic!("expected one scene instance") };
        assert_eq!(scene.membership, 2);
        assert_eq!(instance.id_and_mask, 0x8000_0042);
        assert_eq!(instance.contribution_and_flags, 0x1234);
        assert_eq!(instance.transform[3], 7.0);
        assert_eq!(instance.bottom_level, 0x4000);
        assert!(matches!(capture_builds(3, batch.as_ptr() as u64)[2].input, BuildInput::Top(None)));
    }

    #[test]
    fn engine_membership_keeps_row_order_masks_and_affine_bits() {
        let mut rows = [[0u8; SCENE_ROW_BYTES]; 4];
        for (i, row) in rows.iter_mut().enumerate() {
            for word in 0..16 {
                row[word * 4..word * 4 + 4].copy_from_slice(&(word as f32).to_le_bytes());
            }
            row[0..4].copy_from_slice(&0x8000_0000u32.to_le_bytes());
            row[0x40..0x44].copy_from_slice(&(0x5a00_0000u32 + i as u32).to_le_bytes());
            let members = [1u64, 2, 3, 0][i];
            let packed = (0x1fu64 << 59) | (members << 24) | (24 + i as u64);
            row[0x48..0x50].copy_from_slice(&packed.to_le_bytes());
            row[0x50..0x58].copy_from_slice(&(0x4000u64 + (i as u64 * 256)).to_le_bytes());
        }
        let scene = SceneInput::from_rows(rows.as_flattened(), 2);
        let [a, b] = scene.instances.as_slice() else { panic!("expected exactly two members") };
        assert_eq!(a.id_and_mask, 0x5a00_0001);
        assert_eq!(a.transform.map(f32::to_bits), [-0.0f32, 4., 8., 12., 1., 5., 9., 13., 2., 6., 10., 14.].map(f32::to_bits));
        assert_eq!(a.contribution_and_flags, 0xc500_0019);
        assert_eq!(b.bottom_level, 0x4200);
        assert_eq!(b.contribution_and_flags, 0xc500_001a);

        // Membership compacts the array without changing the authored ID or
        // either packed field of the surviving instance.
        let both = SceneInput::from_rows(rows.as_flattened(), 3);
        assert_eq!(both.instances[1].id_and_mask, a.id_and_mask);
        assert_eq!(both.instances[1].contribution_and_flags, a.contribution_and_flags);
        assert_eq!(both.instances[1].bottom_level, a.bottom_level);

        // A material contribution with nonzero low bits publishes zero flags
        // when the source flags are clear.
        rows[1][0x48..0x50].copy_from_slice(&((2u64 << 24) | 0x1a4).to_le_bytes());
        let zero_flags = SceneInput::from_rows(rows.as_flattened(), 2);
        assert_eq!(zero_flags.instances[0].contribution_and_flags, 0x1a4);
        assert!(SceneInput::from_rows(rows.as_flattened(), 1 << 35).instances.is_empty());
        assert_eq!([0, 1, 2, 4, 8, 16].map(instance_flags), [0, 4, 8, 1, 2, 0xc0]);
    }

    #[test]
    fn rehydration_takes_geometry_and_copies_transforms_from_the_original_inputs() {
        let mut transform = [0x8000_0000u32; 12];
        let mut geometry = [0u8; super::super::GEOMETRY_DESC_BYTES];
        geometry[8..16].copy_from_slice(&(transform.as_ptr() as u64).to_le_bytes());
        geometry[16..20].copy_from_slice(&57u32.to_le_bytes());
        geometry[20..24].copy_from_slice(&6u32.to_le_bytes());
        geometry[24..28].copy_from_slice(&3u32.to_le_bytes());
        geometry[28..32].copy_from_slice(&3u32.to_le_bytes());
        geometry[32..40].copy_from_slice(&0x5000u64.to_le_bytes());
        geometry[40..48].copy_from_slice(&0x6000u64.to_le_bytes());
        geometry[48..56].copy_from_slice(&12u64.to_le_bytes());
        let mut descriptor = [0u8; BUILD_DESC_BYTES];
        descriptor[0..8].copy_from_slice(&0x4000u64.to_le_bytes());
        descriptor[8..12].copy_from_slice(&1u32.to_le_bytes());
        descriptor[16..20].copy_from_slice(&1u32.to_le_bytes());
        descriptor[24..32].copy_from_slice(&(geometry.as_ptr() as u64).to_le_bytes());
        descriptor[32..40].copy_from_slice(&0x7038u64.to_le_bytes());
        let mut stream = [0u8; 128];
        write_word(&mut stream, 0, 0x8100_0006);
        write_word(&mut stream, 4, 1);
        write_word(&mut stream, 0x0c, 1);
        write_word(&mut stream, 0x34, 64);
        stream[71..74].fill(0xff);
        let headers = [stream.as_ptr() as u64];
        let captured = capture_rehydration(1, descriptor.as_ptr() as u64, headers.as_ptr() as u64);
        let [build] = captured.as_slice() else { panic!("expected one rehydration") };
        let BuildInput::Bottom(Some(input)) = &build.input else { panic!("missing build input") };
        transform.fill(7);
        assert_eq!(input.transforms[&(transform.as_ptr() as u64)], [0x8000_0000; 12]);
        assert_eq!(build.desc.source, 0);
        assert_eq!(input.stream.as_ref().unwrap().selections(1), [vec![[0, 0]]]);
        assert!(matches!(input.geometry.as_slice(),
            [Geometry::Triangles { index_buffer: 0x5000, vertex_buffer: 0x6000, vertex_stride: 12, .. }]));
        let no_header = capture_rehydration(1, descriptor.as_ptr() as u64, 0);
        assert!(matches!(no_header[0].input, BuildInput::Bottom(None)));
    }
}
