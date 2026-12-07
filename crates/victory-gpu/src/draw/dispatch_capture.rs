//! Read back the retained views immediately after a selected dispatch or draw.
//! A frame-end read can see an unrelated use of the same physical pages.

use std::io;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, mpsc};

use victory_shader::{ResourceType, RootType};
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{BoundTargets, Root};
use crate::host::HostList;
use crate::pandora_native_adapt::commands::ComputeCommand;
use crate::pandora_native_heap::{SlotView, ViewDesc, publication::Binding};
use crate::pandora_native_rec::{Subs, TrackedResource};
use crate::pipeline::host::HostPipeline;
use crate::texback::ReadBack;

const FRAMES: u64 = 8;
const MAX_DISPATCH_BYTES: u64 = 96 << 20;
const MAX_TABLE_VIEW_BYTES: u64 = 16 << 20;
const MAX_IDENTITY_VIEW_BYTES: u64 = 4 << 20;
const ATMOSPHERE: &str = "731a39171b568298";

fn folder() -> Option<&'static PathBuf> {
    static PATH: OnceLock<Option<PathBuf>> = OnceLock::new();
    PATH.get_or_init(|| {
        if !crate::asked_for!("VICTORY_CAPTURE_DISPATCHES") {
            return None;
        }
        let path = crate::capture::folder()?.join("dispatches");
        if let Err(error) = victory_core::policy::ensure_outside_repo(&path) {
            tracing::warn!(%error, "dispatch capture directory refused");
            return None;
        }
        Some(path)
    }).as_ref()
}

static FIRST: AtomicU64 = AtomicU64::new(0);

/// One marker arms one set of adjacent frames. Skip the frame whose lists
/// may already be recording when the present thread consumes the marker.
pub(crate) fn poll(presented: u64) {
    let Some(path) = folder() else { return };
    if FIRST.load(Ordering::Relaxed) != 0 || !presented.is_multiple_of(FRAMES) {
        return;
    }
    match std::fs::remove_file(path.join("capture.request")) {
        Ok(()) => {
            let first = presented + 2;
            FIRST.store(first, Ordering::Release);
            tracing::info!(first, last = first + FRAMES - 1, "dispatch capture armed");
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => tracing::warn!(%error, "dispatch capture request refused"),
    }
}

fn in_window(first: u64, frame: u64) -> bool {
    first != 0 && frame.wrapping_sub(first) < FRAMES
}

fn selected_frame() -> Option<u64> {
    folder()?;
    let frame = crate::queue::presented() + 1;
    in_window(FIRST.load(Ordering::Acquire), frame).then_some(frame)
}

fn selected_pass(hash: &str) -> bool {
    matches!(hash,
        victory_shader::emit::SURFACE_TRACE | "2bf91065944bcff4" | "b2ff2ef0d6c98dd7"
        | "9a33a94e28209a2f" | "87e1b24c2ba5f304" | "7168dd781ca7efb9" | "11276d0c8bbe180a"
        | "0ffd3b911e35e7d0" | "3c9d23fa83d63d43" | "4031c6c05fa7ec48" | "6547aeeef562cc81"
        | "71883e40620a567a" | "81c535cf85fd9fd5" | "068786c4b7e04851" | "1069ceb574bc92ca"
        | "34992f2b65a789a5" | ATMOSPHERE
    )
}

// The two frame-table SRVs are depth and a packed coverage mask. The
// local table includes the tile list, motion, colour and half-size outputs.
fn capture_image(hash: &str, root: u8, slot: u64, kind: ResourceType) -> bool {
    root != 0 || (hash == ATMOSPHERE && kind == ResourceType::Srv && matches!(slot, 60 | 71))
}

/// Some arena views are wider than the indexing in the selected program.
fn table_prefix(hash: &str, root: u8, slot: u64, kind: ResourceType) -> Option<u64> {
    match (hash, root, slot, kind) {
        // The trace reads one 32-bit bin header by GroupID.x.
        (victory_shader::emit::SURFACE_TRACE, 1, 2, ResourceType::Srv) =>
            Some(u64::from(D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION) * 4),
        // The resolve selects a 64-byte row with a 15-bit VBuffer index.
        ("2bf91065944bcff4", 1, 4 | 9, ResourceType::Srv)
        | ("b2ff2ef0d6c98dd7", 1, 4 | 8, ResourceType::Srv) => Some((1 << 15) * 64),
        _ => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Source {
    Buffer { offset: u64, bytes: u64 },
    Texture { subresource: u32, layout: D3D12_BARRIER_LAYOUT },
}

struct View {
    label: String,
    backing: Arc<TrackedResource>,
    source: Source,
}

fn buffer_span(base: u64, bias: u32, bytes: u64, width: u64, limit: u64) -> Option<Source> {
    let offset = base.checked_add(u64::from(bias))?;
    (bytes != 0 && bytes <= limit && offset.checked_add(bytes)? <= width)
        .then_some(Source::Buffer { offset, bytes })
}

fn element_bytes(format: i32, structure: u32) -> Option<u64> {
    if structure != 0 {
        return Some(u64::from(structure));
    }
    let format = victory_formats::texture::format(u32::try_from(format).ok()?)?;
    (format.block == 1 && !format.stencil).then_some(u64::from(format.bytes))
}

fn view_source(view: &SlotView, r: &TrackedResource, limit: u64, image: bool, prefix: Option<u64>) -> Option<Source> {
    // SAFETY: the retained view owns the resource through this query.
    let desc = unsafe { r.resource.GetDesc() };
    if desc.Dimension == D3D12_RESOURCE_DIMENSION_BUFFER {
        let (base, span) = match view.desc {
            ViewDesc::Srv(d) if d.ViewDimension == D3D12_SRV_DIMENSION_BUFFER => {
                // SAFETY: the dimension selects the buffer member.
                let b = unsafe { d.Anonymous.Buffer };
                let unit = element_bytes(d.Format.0, b.StructureByteStride)?;
                (b.FirstElement.checked_mul(unit)?, u64::from(b.NumElements) * unit)
            }
            ViewDesc::Uav(d) if d.ViewDimension == D3D12_UAV_DIMENSION_BUFFER => {
                // SAFETY: the dimension selects the buffer member.
                let b = unsafe { d.Anonymous.Buffer };
                let unit = element_bytes(d.Format.0, b.StructureByteStride)?;
                (b.FirstElement.checked_mul(unit)?, u64::from(b.NumElements) * unit)
            }
            ViewDesc::ByteOffsetBuffer { offset, bytes, .. } => (offset, bytes),
            ViewDesc::Cbv(d) => (d.BufferLocation.checked_sub(r.gpu_va)?, u64::from(d.SizeInBytes)),
            _ => return None,
        };
        let bias = view.meta.bias;
        let bytes = span.checked_sub(u64::from(bias))?
            .min(u64::from(view.meta.last) + 1)
            .min(prefix.unwrap_or(u64::MAX));
        return buffer_span(base, bias, bytes, desc.Width, limit);
    }
    // A copy must name the same plane and mip as the shader. Skip other
    // view shapes until the diagnostic can describe them unambiguously.
    if !image || desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.SampleDesc.Count != 1
        || r.planes != 1 || r.slices != 1 || desc.Width > 2560 || desc.Height > 1440
    {
        return None;
    }
    let (mip, layout) = match view.desc {
        ViewDesc::Uav(d) if d.ViewDimension == D3D12_UAV_DIMENSION_TEXTURE2D => {
            // SAFETY: the dimension selects the 2D member.
            (unsafe { d.Anonymous.Texture2D }.MipSlice, D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS)
        }
        ViewDesc::Srv(d) if d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D => {
            // SAFETY: the dimension selects the 2D member.
            let t = unsafe { d.Anonymous.Texture2D };
            if t.MipLevels != 1 || t.PlaneSlice != 0 { return None }
            (t.MostDetailedMip, D3D12_BARRIER_LAYOUT_SHADER_RESOURCE)
        }
        _ => return None,
    };
    let layout = if r.decays { D3D12_BARRIER_LAYOUT_COMMON } else { layout };
    if let Subs::One(sub) = view.subs && sub != mip {
        return None;
    }
    (mip < u32::from(r.mips)).then_some(Source::Texture { subresource: mip, layout })
}

pub(super) struct Dispatch {
    frame: u64,
    hash: String,
    views: Vec<View>,
    uncopied: Vec<String>,
    scenes: Option<[u64; 3]>,
}

impl Dispatch {
    pub(super) fn select(pipeline: &HostPipeline, binding: &Binding, roots: &[Root]) -> Option<Self> {
        let frame = selected_frame()?;
        let stage = pipeline.stages.iter().find(|stage| selected_pass(&stage.shader.hash))?;
        let hash = stage.shader.hash.clone();
        let scenes = if hash == victory_shader::emit::SURFACE_TRACE {
            match roots.get(1)? {
                Root::Table(table) => crate::dxr::native::engine::surface_addresses(binding, *table),
                _ => None,
            }
        } else {
            None
        };
        let mut views = Vec::new();
        let mut uncopied = Vec::new();
        for used in &stage.translated().used {
            if used.root != RootType::Table || used.kind == ResourceType::Sampler {
                continue;
            }
            let offset = u64::from(used.table_offset_dwords) * 4;
            let selected = roots.get(usize::from(used.slot)).and_then(|root| {
                let Root::Table(table) = *root else { return None };
                Some((table, binding.captured_view(table, table.checked_add(offset)?)?))
            });
            let Some((table, slot)) = selected else {
                if hash == ATMOSPHERE {
                    uncopied.push(format!("unresolved r{}s{}-{:?}", used.slot, offset / 32, used.kind));
                }
                continue;
            };
            let Some(backing) = &slot.backing else {
                if hash == ATMOSPHERE {
                    uncopied.push(format!("unbacked r{}s{}-{:?}", used.slot, offset / 32, used.kind));
                }
                continue;
            };
            let limit = if binding.table(table).is_some() { MAX_TABLE_VIEW_BYTES } else { MAX_IDENTITY_VIEW_BYTES };
            let label = format!("r{}s{}-{:?}-{}-g{}-a{:x}", used.slot, offset / 32, used.kind,
                backing.id.0, backing.generation, slot.meta.address());
            let prefix = table_prefix(&hash, used.slot, offset / 32, used.kind);
            if hash == ATMOSPHERE {
                // Retain the view's mip range even when a multi-mip or
                // multi-plane resource cannot be copied unambiguously.
                if let ViewDesc::Srv(d) = slot.desc && d.ViewDimension == D3D12_SRV_DIMENSION_TEXTURE2D {
                    // SAFETY: the view dimension selects the 2D fields.
                    let t = unsafe { d.Anonymous.Texture2D };
                    uncopied.push(format!("view {label} f{} first={} levels={} available={} plane={}",
                        d.Format.0, t.MostDetailedMip, t.MipLevels, backing.mips, t.PlaneSlice));
                }
            }
            let image = capture_image(&hash, used.slot, offset / 32, used.kind);
            if let Some(source) = view_source(&slot, backing, limit, image, prefix) {
                views.push(View { label, backing: backing.clone(), source });
            } else {
                uncopied.push(format!("uncopied {label}"));
            }
        }
        // Keep outputs ahead of image inputs if the readback budget is used up.
        views.sort_by_key(|view| match view.source {
            Source::Texture { layout: D3D12_BARRIER_LAYOUT_SHADER_RESOURCE, .. } => 2,
            Source::Texture { .. } => 0,
            Source::Buffer { .. } => 1,
        });
        Some(Self { frame, hash, views, uncopied, scenes })
    }

    pub(super) fn record(mut self, list: &HostList, command: ComputeCommand<'_>) {
        match command {
            ComputeCommand::Direct(groups) => self.uncopied.push(format!("direct {groups:?}")),
            ComputeCommand::Indirect { signature, arguments, offset, max, count } => {
                let bytes = u64::from(signature.stride) * u64::from(max);
                self.views.push(View {
                    label: format!("arguments-{}-g{}-max{max}-stride{}", arguments.id.0,
                        arguments.generation, signature.stride),
                    backing: arguments.clone(),
                    source: Source::Buffer { offset, bytes },
                });
                if let Some((count, offset)) = count {
                    self.views.push(View { label: format!("count-{}-g{}", count.id.0, count.generation),
                        backing: count.clone(), source: Source::Buffer { offset, bytes: 4 } });
                }
            }
            ComputeCommand::TitleIndirect(command) => {
                use crate::pandora_native_rec::ResourceId;
                let mut capture = |label, buffer: crate::pandora_native_adapt::commands::DispatchBuffer<'_>, bytes| {
                    self.views.push(View {
                        label,
                        backing: TrackedResource::buffer(ResourceId::next(), 1, buffer.resource.clone()),
                        source: Source::Buffer { offset: buffer.offset, bytes },
                    });
                };
                capture(format!("arguments-max{}-stride{}", command.max, command.stride), command.arguments,
                    u64::from(command.stride) * u64::from(command.max));
                if let Some(count) = command.count {
                    capture("count".to_owned(), count, 4);
                }
            }
        }
        self.finish(list);
    }

    pub(super) fn record_draw(mut self, list: &HostList, targets: Option<&BoundTargets>) {
        self.uncopied.push("graphics draw".into());
        if let Some(targets) = targets {
            for (slot, (resource, view)) in targets.colour.iter().enumerate() {
                let Some(resource) = resource else { continue };
                // SAFETY: the live attachment owns the resource through the query.
                let desc = unsafe { resource.GetDesc() };
                if desc.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || desc.MipLevels != 1
                    || desc.DepthOrArraySize != 1 || desc.SampleDesc.Count != 1
                    || view.as_ref().is_some_and(|view| view.ViewDimension != D3D12_RTV_DIMENSION_TEXTURE2D)
                {
                    self.uncopied.push(format!("uncopied rtv{slot}"));
                    continue;
                }
                let backing = TrackedResource::texture(crate::pandora_native_rec::ResourceId::next(), 1,
                    resource.clone(), 1, 1, 1, false);
                self.views.insert(slot.min(self.views.len()), View { label: format!("rtv{slot}"), backing,
                    source: Source::Texture { subresource: 0, layout: D3D12_BARRIER_LAYOUT_RENDER_TARGET } });
            }
        }
        self.finish(list);
    }

    fn finish(self, list: &HostList) {
        let label = unique(&format!("frame-{}-{}", self.frame, self.hash));
        if let Some(scenes) = self.scenes {
            crate::dxr::native::engine::capture_surface_cells(list, self.frame, &label, scenes);
        }
        if let Err(error) = record(list, &label, self.views, self.uncopied) {
            tracing::warn!(%error, label, "dispatch readback refused");
        }
    }
}

struct Part {
    label: String,
    start: u64,
    bytes: u64,
    shape: String,
}

#[derive(Clone, Copy)]
enum CopySource {
    Buffer { offset: u64, bytes: u64 },
    Texture(u32, D3D12_BARRIER_LAYOUT, D3D12_PLACED_SUBRESOURCE_FOOTPRINT),
}

fn copy_source(device: &ID3D12Device, view: &View, start: u64) -> Option<(CopySource, u64, String)> {
    // SAFETY: the captured backing owns the queried resource.
    let desc = unsafe { view.backing.resource.GetDesc() };
    match view.source {
        Source::Buffer { offset, bytes } if bytes != 0 && offset.checked_add(bytes)? <= desc.Width => {
            Some((CopySource::Buffer { offset, bytes }, bytes, format!("buffer offset={offset}")))
        }
        Source::Texture { subresource, layout } => {
            let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let mut rows = 0;
            // SAFETY: outputs each hold one entry for the validated subresource.
            unsafe {
                device.GetCopyableFootprints(&desc, subresource, 1, start,
                    Some(&mut footprint), Some(&mut rows), None, None);
            }
            let f = footprint.Footprint;
            let bytes = u64::from(f.RowPitch) * u64::from(rows);
            (bytes != 0).then(|| (CopySource::Texture(subresource, layout, footprint), bytes,
                format!("texture sub={subresource} {}x{} f{} pitch={} rows={rows}", f.Width,
                    f.Height, f.Format.0, f.RowPitch)))
        }
        _ => None,
    }
}

fn global(commands: &ID3D12GraphicsCommandList7, to_copy: bool) {
    // D3D12 requires both access scopes of a global barrier to use COMMON if
    // AccessBefore is COMMON. The sync scopes still bracket the copies.
    let mut barrier = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL, SyncAfter: D3D12_BARRIER_SYNC_COPY,
        AccessBefore: D3D12_BARRIER_ACCESS_COMMON, AccessAfter: D3D12_BARRIER_ACCESS_COMMON,
    };
    if !to_copy {
        std::mem::swap(&mut barrier.SyncBefore, &mut barrier.SyncAfter);
    }
    // SAFETY: the group and its single barrier are valid through the call.
    unsafe { commands.Barrier(&[D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_GLOBAL, NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pGlobalBarriers: &barrier },
    }]) }
}

fn image_barrier(commands: &ID3D12GraphicsCommandList7, resource: &ID3D12Resource, subresource: u32,
    layout: D3D12_BARRIER_LAYOUT, to_copy: bool,
) {
    // Simultaneous-access textures stay in COMMON and use the global copy dependency.
    if layout == D3D12_BARRIER_LAYOUT_COMMON {
        return;
    }
    let mut barrier = D3D12_TEXTURE_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL, SyncAfter: D3D12_BARRIER_SYNC_COPY,
        AccessBefore: match layout {
            D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS => D3D12_BARRIER_ACCESS_UNORDERED_ACCESS,
            D3D12_BARRIER_LAYOUT_RENDER_TARGET => D3D12_BARRIER_ACCESS_RENDER_TARGET,
            _ => D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
        },
        AccessAfter: D3D12_BARRIER_ACCESS_COPY_SOURCE,
        LayoutBefore: layout, LayoutAfter: D3D12_BARRIER_LAYOUT_COPY_SOURCE,
        pResource: crate::pandora_native_rec::borrowed(Some(resource)),
        Subresources: D3D12_BARRIER_SUBRESOURCE_RANGE { IndexOrFirstMipLevel: subresource, ..Default::default() },
        Flags: D3D12_TEXTURE_BARRIER_FLAG_NONE,
    };
    if !to_copy {
        std::mem::swap(&mut barrier.SyncBefore, &mut barrier.SyncAfter);
        std::mem::swap(&mut barrier.AccessBefore, &mut barrier.AccessAfter);
        std::mem::swap(&mut barrier.LayoutBefore, &mut barrier.LayoutAfter);
    }
    // SAFETY: the backing is retained and both barrier records are live.
    unsafe { commands.Barrier(&[D3D12_BARRIER_GROUP {
        Type: D3D12_BARRIER_TYPE_TEXTURE, NumBarriers: 1,
        Anonymous: D3D12_BARRIER_GROUP_0 { pTextureBarriers: &barrier },
    }]) }
}

fn record(list: &HostList, label: &str, views: Vec<View>, mut notes: Vec<String>) -> anyhow::Result<()> {
    use anyhow::Context;
    let host = crate::host::host().context("no host device")?;
    let commands = list.list.cast::<ID3D12GraphicsCommandList7>()?;
    let mut parts: Vec<Part> = Vec::new();
    let mut copies: Vec<(&View, CopySource, u64)> = Vec::new();
    let mut end = 0u64;
    for view in &views {
        if let Some(i) = copies.iter().position(|(existing, _, _)| {
            if existing.backing.resource != view.backing.resource {
                return false;
            }
            match (existing.source, view.source) {
                (Source::Texture { subresource: a, .. }, Source::Texture { subresource: b, .. }) => a == b,
                (a, b) => a == b,
            }
        }) {
            notes.push(format!("alias {} {}", view.label, parts[i].label));
            continue;
        }
        let start = end.next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT));
        if let Some((source, bytes, shape)) = copy_source(&host.device, view, start)
            && start + bytes <= MAX_DISPATCH_BYTES
        {
            copies.push((view, source, start));
            parts.push(Part { label: view.label.clone(), start, bytes, shape });
            end = start + bytes;
        } else {
            notes.push(format!("uncopied {}", view.label));
        }
    }
    let back = if end != 0 {
        Some(host.read_back(end).context("could not allocate dispatch readback")?)
    } else {
        None
    };
    if let Some(back) = &back {
        global(&commands, true);
        for (view, source, start) in copies {
            let resource = &view.backing.resource;
            match source {
                CopySource::Buffer { offset, bytes } => {
                    list.note_diagnostic_buffer_access(resource, false);
                    // SAFETY: both resources outlive the flight and both copy ranges were checked.
                    unsafe { commands.CopyBufferRegion(back.resource(), start, resource, offset, bytes) };
                }
                CopySource::Texture(subresource, layout, footprint) => {
                    let src = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: crate::pandora_native_rec::borrowed(Some(resource)),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: subresource },
                    };
                    let dst = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: crate::pandora_native_rec::borrowed(Some(back.resource())),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                    };
                    image_barrier(&commands, resource, subresource, layout, true);
                    // SAFETY: the footprint covers the selected subresource, whose layout allows copying.
                    unsafe { commands.CopyTextureRegion(&dst, 0, 0, 0, &src, None) };
                    image_barrier(&commands, resource, subresource, layout, false);
                }
            }
        }
        global(&commands, false);
    }
    list.defer_dispatch_readback(Readback {
        name: label.to_owned(), back, parts, notes,
        _owners: views.into_iter().map(|view| view.backing).collect(),
    });
    Ok(())
}

fn unique(label: &str) -> String {
    static NEXT: AtomicU64 = AtomicU64::new(0);
    let serial = NEXT.fetch_add(1, Ordering::Relaxed);
    format!("{label}-{serial:06}")
}

pub(crate) struct Readback {
    name: String,
    back: Option<ReadBack>,
    parts: Vec<Part>,
    notes: Vec<String>,
    _owners: Vec<Arc<TrackedResource>>,
}

impl Readback {
    pub(crate) fn complete(mut self) {
        self._owners.clear();
        static SENDER: OnceLock<Option<mpsc::Sender<Readback>>> = OnceLock::new();
        let sender = SENDER.get_or_init(|| {
            let (send, receive) = mpsc::channel::<Readback>();
            std::thread::Builder::new().name("dispatch readback writer".into()).spawn(move || {
                for capture in receive {
                    if let Err(error) = capture.save() {
                        tracing::warn!(%error, name = capture.name, "dispatch readback could not be saved");
                    }
                    if let Some(back) = capture.back {
                        back.recycle();
                    }
                }
            }).ok().map(|_| send)
        });
        if let Some(sender) = sender {
            if sender.send(self).is_err() {
                tracing::warn!("dispatch readback writer stopped");
            }
        } else {
            tracing::warn!("dispatch readback writer unavailable");
        }
    }

    fn save(&self) -> io::Result<()> {
        use std::io::Write;
        let dir = folder().ok_or_else(|| io::Error::other("no dispatch capture directory"))?;
        let stem = dir.join(&self.name);
        if let Some(back) = &self.back {
            let mut data = std::fs::File::create(stem.with_extension("raw"))?;
            for part in &self.parts {
                // SAFETY: read_backs runs after the flight's GPU fence. The
                // copy plan validated this range against the buffer size.
                let bytes = unsafe {
                    std::slice::from_raw_parts(back.data().add(part.start as usize), part.bytes as usize)
                };
                data.write_all(bytes)?;
            }
        }
        let mut index = io::BufWriter::new(std::fs::File::create(stem.with_extension("txt"))?);
        let mut written = 0;
        for part in &self.parts {
            writeln!(index, "{} {written} {} {}", part.label, part.bytes, part.shape)?;
            written += part.bytes;
        }
        for note in &self.notes {
            writeln!(index, "# {note}")?;
        }
        index.flush()
    }
}

/// Sample the immutable producer rows or the GPU-visible scene cell at the
/// command that supplies them. The cell's table index joins the two files.
pub(crate) fn scene(list: &HostList, label: &str, ranges: &[(&ID3D12Resource, u64, u64)],
    from_state: Option<D3D12_RESOURCE_STATES>,
) {
    let size = ranges.iter().map(|&(_, _, size)| size).sum::<u64>();
    let Some(back) = crate::host::host().and_then(|host| host.read_back(size)) else {
        tracing::warn!(label, "scene words readback unavailable");
        return;
    };
    let mut offset = 0;
    let mut parts = Vec::new();
    for (i, &(resource, src, bytes)) in ranges.iter().enumerate() {
        let copy = D3D12_RESOURCE_STATE_COPY_SOURCE;
        list.note_diagnostic_buffer_access(resource, false);
        list.keep(resource);
        // SAFETY: callers supply valid buffer spans with the known
        // readable state or a GENERIC_READ upload, held by the flight.
        unsafe {
            if let Some(from) = from_state {
                crate::barstat::rb(&list.list, &[crate::host::transition(resource, from, copy)]);
            }
            list.list.CopyBufferRegion(back.resource(), offset, resource, src, bytes);
            if let Some(from) = from_state {
                crate::barstat::rb(&list.list, &[crate::host::transition(resource, copy, from)]);
            }
        }
        parts.push(Part { label: format!("words{i}"), start: offset, bytes, shape: format!("buffer offset={src}") });
        offset += bytes;
    }
    list.defer_dispatch_readback(Readback {
        name: unique(label), back: Some(back), parts, notes: Vec::new(), _owners: Vec::new(),
    });
}

pub(crate) fn scene_frame() -> Option<u64> {
    folder()?;
    let first = FIRST.load(Ordering::Acquire);
    let frame = crate::queue::presented() + 1;
    (first != 0 && frame >= first - 1 && frame < first + FRAMES).then_some(frame)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_eight_adjacent_frames_and_only_candidate_programs() {
        assert!(!in_window(0, 1));
        assert!(!in_window(90, 89));
        assert!((90..98).all(|frame| in_window(90, frame)));
        assert!(!in_window(90, 98));
        assert!(selected_pass(victory_shader::emit::SURFACE_TRACE));
        assert!(selected_pass("b2ff2ef0d6c98dd7"));
        assert!(selected_pass(ATMOSPHERE));
        assert!(!selected_pass("0000000000000000"));
    }

    #[test]
    fn atmosphere_includes_depth_and_mask_without_opening_the_entire_frame_table() {
        for slot in [60, 71] {
            assert!(capture_image(ATMOSPHERE, 0, slot, ResourceType::Srv));
            assert!(!capture_image(ATMOSPHERE, 0, slot, ResourceType::Uav));
            assert!(!capture_image(victory_shader::emit::SURFACE_TRACE, 0, slot, ResourceType::Srv));
        }
        assert!(!capture_image(ATMOSPHERE, 0, 61, ResourceType::Srv));
        for slot in [10, 11, 12, 13] {
            assert!(capture_image(ATMOSPHERE, 1, slot, ResourceType::Uav));
        }
    }

    #[test]
    fn buffer_copy_respects_view_bias_and_bounds() {
        assert!(matches!(buffer_span(32, 4, 12, 48, 16), Some(Source::Buffer { offset: 36, bytes: 12 })));
        assert!(buffer_span(32, 4, 13, 48, 16).is_none());
        assert!(buffer_span(32, 4, 12, 48, 11).is_none());
        assert!(buffer_span(u64::MAX, 4, 12, u64::MAX, 16).is_none());
    }

    #[test]
    fn resolve_instance_table_prefix_reaches_the_last_row() {
        let last_material_offset = ((1 << 15) - 1) * 64 + 52;
        let bytes = table_prefix("2bf91065944bcff4", 1, 9, ResourceType::Srv);
        assert!(last_material_offset + 4 <= bytes.unwrap());
        assert_eq!(table_prefix("b2ff2ef0d6c98dd7", 1, 8, ResourceType::Srv), bytes);
        assert_eq!(table_prefix("b2ff2ef0d6c98dd7", 1, 9, ResourceType::Srv), None);
        assert_eq!(table_prefix(victory_shader::emit::SURFACE_TRACE, 1, 2, ResourceType::Srv),
            Some(65_535 * 4));
    }
}
