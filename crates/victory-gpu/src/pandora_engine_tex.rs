//! Sampled textures published by the console build streaming engine. An object
//! publishes one visible mip range after its storage status completes. The
//! device SRV supplies the layout and range. An initial view reserves a
//! typed-null slot, and its first matching storage receipt publishes the image.

use std::cell::Cell;
use std::collections::{BTreeMap, HashMap};
use std::ops::Range;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock, RwLock};

use victory_formats::texture::Layout;
use windows::Win32::Graphics::Direct3D12::*;

use crate::pandora_engine_address::{self, Maps, PAGE};
use crate::{pandora_engine_alloc, pandora_engine_upload, host, resource};

mod kept;

pub(crate) fn trim_kept() {
    kept::trim();
}

static ACTIVE: AtomicBool = AtomicBool::new(false);
static REPLACE: AtomicBool = AtomicBool::new(false);

pub fn enable(replace: bool) {
    REPLACE.store(replace, Ordering::Relaxed);
    ACTIVE.store(true, Ordering::Release);
}

pub fn active() -> bool {
    ACTIVE.load(Ordering::Acquire)
}

/// Already loaded texels passed to the resource fixup constructor.
#[derive(Clone, Copy)]
pub struct Resident {
    pub backing: u64,
    pub bytes: u64,
    /// A synchronous copy certifies only the layout presented to its writer.
    pub decoded_layout: Option<victory_formats::texture::Desc>,
}

/// Scope of the engine builder while it calls the device's SRV method.
#[derive(Clone, Copy)]
pub struct View {
    pub object: u64,
    pub handle: u64,
    pub resource: u64,
    pub mips: u8,
    pub format: u8,
    pub tier_selector: u32,
    pub first: u32,
    pub count: u32,
    pub resident: Option<Resident>,
    pub serials: Option<(u64, u64)>,
    pub initial: bool,
    pub live_view: bool,
    pub glyph_atlas: bool,
}

/// The populated-view wrapper forwards an absolute mip selector. The
/// engine uses 15 to request the last level rather than mip fifteen.
pub fn first_mip(selector: u32, levels: u8) -> Option<u32> {
    let last = u32::from(levels.checked_sub(1)?);
    let first = if selector == 15 { last } else { selector };
    (first <= last).then_some(first)
}

/// A storage receipt is acknowledged only when it qualifies a written view.
#[derive(Clone, Copy)]
pub struct ViewScope {
    view: View,
    address: Option<u64>,
    layout: Option<[u32; 14]>,
    joined_storage: bool,
}

thread_local! {
    static VIEW: Cell<Option<ViewScope>> = const { Cell::new(None) };
}

pub fn enter_view(view: View) -> Option<ViewScope> {
    VIEW.replace(Some(ViewScope { view, address: None, layout: None, joined_storage: false }))
}

pub fn leave_view(previous: Option<ViewScope>) -> Option<View> {
    VIEW.replace(previous).filter(|scope| scope.joined_storage).map(|scope| scope.view)
}

pub fn view_owner() -> Option<u64> {
    VIEW.get().map(|scope| scope.view.object)
}

/// Address selected by the engine's placed-view builder. It can come
/// from the resource's GPU address even when the owner has no raw pointer.
pub fn view_address(address: u64) {
    if let Some(mut scope) = VIEW.get() {
        scope.address = Some(address);
        VIEW.set(Some(scope));
    }
}

/// The console writes this description before rebasing a placed cube view.
pub fn view_layout(mut words: [u32; 14]) {
    if let Some(mut scope) = VIEW.get() {
        words[1] = 0;
        words[13] = 0;
        scope.layout = Some(words);
        VIEW.set(Some(scope));
    }
}

#[derive(Clone, Copy)]
pub struct Write {
    start: usize,
    end: usize,
    map: u64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Content {
    backing: usize,
    map: u64,
    serial: u64,
}

pub(crate) struct Generation {
    words: [u32; 14],
    content: Content,
    source: Source,
    first: u32,
    end: u32,
    slices: Range<u32>,
    base: u32,
    host: Option<Arc<(resource::Held, Arc<resource::HostTexture>)>>,
    upload_ticket: u64,
    initial: Option<Initial>,
    accepting_views: RwLock<bool>,
}

struct Initial {
    owner: resource::Held,
    slots: Mutex<Vec<(u64, u32, crate::descriptor::View)>>,
    ready: OnceLock<Arc<Generation>>,
}

/// Console byte ranges of the subresources selected by the device SRV.
/// The remap index uses the enclosing span and checks the exact ranges.
/// Gaps between slices can be mapped to storage a different view owns.
struct Source {
    span: Range<usize>,
    ranges: Box<[Range<usize>]>,
}

impl Source {
    fn new(backing: usize, mips: &[Subresource]) -> Result<Self, &'static str> {
        let mut ranges = Vec::with_capacity(mips.len());
        for mip in mips {
            let start = backing.checked_add(mip.start).ok_or("source range")?;
            let end = backing.checked_add(mip.end).ok_or("source range")?;
            ranges.push(start..end);
        }
        ranges.sort_unstable_by_key(|range| (range.start, range.end));
        ranges.dedup();
        let start = ranges.first().ok_or("empty range")?.start;
        let end = ranges.iter().map(|range| range.end).max().ok_or("empty range")?;
        Ok(Self { span: start..end, ranges: ranges.into_boxed_slice() })
    }

    fn mapping(&self, maps: &Maps) -> u64 {
        self.ranges.iter().map(|r| maps.through(r.start, r.end)).max().unwrap_or(0)
    }
}

// SAFETY: the owned reference pins an immutable engine resource. Its
// host members are synchronized and the object has no guest backing.
unsafe impl Send for Generation {}
// SAFETY: callers hold the generation during descriptor installation.
unsafe impl Sync for Generation {}

impl Generation {
    /// Pending records carry absolute mip indices. Once the storage
    /// receipt exposes their span, rebase them onto the same image as
    /// the completed engine view. Both records retain that generation.
    pub(crate) fn resolved_srv(&self, view: &crate::descriptor::View)
        -> Option<(crate::descriptor::View, &Arc<resource::HostTexture>, u64)>
    {
        if let Some(initial) = &self.initial {
            let ready = initial.ready.get()?;
            let crate::descriptor::View::Shader(_, Some(srv)) = view else { return None };
            let (_, image) = ready.host.as_deref()?;
            return Some((ready.shader_view_clamped(*srv)?, image, ready.upload_ticket()));
        }
        let (_, image) = self.host.as_deref()?;
        Some((view.clone(), image, self.upload_ticket()))
    }

    /// Keep a generation live through the descriptor write, including a
    /// lookup that finds a slot already installed for this generation.
    fn publish_view<T>(&self, publish: impl FnOnce() -> T) -> Option<T> {
        let accepting = self.accepting_views.read().unwrap_or_else(|e| e.into_inner());
        if *accepting {
            Some(publish())
        } else {
            #[cfg(feature = "diagnostics")]
            crate::pandora_texaudit::retired_engine_publication();
            None
        }
    }

    pub(crate) fn upload_ticket(&self) -> u64 {
        self.initial.as_ref().and_then(|initial| initial.ready.get())
            .map_or(self.upload_ticket, |ready| ready.upload_ticket)
    }

    pub(crate) fn awaiting_storage(&self) -> bool {
        self.initial.as_ref().is_some_and(|initial| initial.ready.get().is_none())
    }

    pub(crate) fn remember_initial_slot(&self, key: u64, index: u32, view: &crate::descriptor::View) {
        if let Some(initial) = &self.initial {
            initial.slots.lock().unwrap_or_else(|e| e.into_inner()).push((key, index, view.clone()));
        }
    }

    fn finish_initial(self: &Arc<Self>, ready: Arc<Self>) {
        // Registry replacement has stopped new writes of the initial view.
        let Some(initial) = &self.initial else { return };
        let slots = std::mem::take(&mut *initial.slots.lock().unwrap_or_else(|e| e.into_inner()));
        if slots.is_empty() {
            self.set_initial_ready(ready);
            return;
        }
        crate::pandora_gpu_desc::complete_initial_texture(self, ready, slots);
    }

    pub(crate) fn set_initial_ready(&self, ready: Arc<Self>) {
        if let Some(initial) = &self.initial {
            let _ = initial.ready.set(ready);
        }
    }

    fn covers(&self, first: u32, end: u32, slices: &Range<u32>) -> bool {
        first >= self.first && end <= self.end && slices.start >= self.slices.start && slices.end <= self.slices.end
    }

    fn shader_view(&self, mut srv: [u32; 10]) -> Option<crate::descriptor::View> {
        let owner = match &self.initial {
            Some(initial) => &initial.owner,
            None => &self.host.as_ref()?.0,
        };
        let lod = match srv[1] { 4 => 7, 5 => 9, 9 => 6, 10 => 8, _ => return None };
        let levels = self.words[7] >> 16;
        let mip = srv[4];
        let count = if srv[5] == u32::MAX { levels.checked_sub(mip)? } else { srv[5] };
        if mip < self.first || count == 0 || mip.checked_add(count)? > self.end {
            return None;
        }
        srv[4] = mip - self.base;
        srv[5] = count;
        srv[lod] = (f32::from_bits(srv[lod]) - self.base as f32).max(0.0).to_bits();
        Some(crate::descriptor::View::Shader(owner.get() as usize, Some(srv)))
    }

    /// Clamps an initial pending SRV onto the mip range actually published by
    /// the completed tier so initial slots never stay stuck on typed null when
    /// streaming promotes a narrower or shifted tier.
    fn shader_view_clamped(&self, mut srv: [u32; 10]) -> Option<crate::descriptor::View> {
        let owner = match &self.initial {
            Some(initial) => &initial.owner,
            None => &self.host.as_ref()?.0,
        };
        let lod = match srv[1] { 4 => 7, 5 => 9, 9 => 6, 10 => 8, _ => return None };
        let levels = self.words[7] >> 16;
        let mip = srv[4];
        let count = if srv[5] == u32::MAX { levels.checked_sub(mip)? } else { srv[5] };
        if count == 0 || self.first >= self.end {
            return None;
        }
        let req_end = mip.saturating_add(count);
        let clamped_first = mip.max(self.first);
        let clamped_end = req_end.min(self.end);
        let (first, count) = if clamped_first < clamped_end {
            (clamped_first, clamped_end - clamped_first)
        } else {
            (self.first, self.end - self.first)
        };
        srv[4] = first - self.base;
        srv[5] = count;
        srv[lod] = (f32::from_bits(srv[lod]) - self.base as f32).max(0.0).to_bits();
        Some(crate::descriptor::View::Shader(owner.get() as usize, Some(srv)))
    }
}

fn same_shape(a: &[u32; 14], b: &[u32; 14]) -> bool {
    a[0] == b[0] && a[4] == b[4] && a[5] == b[5] && a[6] == b[6]
        && a[7] == b[7] && a[8] == b[8] && a[9] == b[9]
}

const LARGE_TEX_SPAN: usize = 1 << 20;

#[derive(Default)]
struct Registry {
    objects: HashMap<u64, Arc<Generation>>,
    writes: BTreeMap<u64, StorageStatus>,
    spans: BTreeMap<usize, Vec<u64>>,
    longest: usize,
    large_spans: Vec<(usize, usize, u64)>,
}

enum StorageStatus {
    Complete(BTreeMap<usize, Vec<Write>>),
    Failed,
}

static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
fn registry() -> std::sync::MutexGuard<'static, Registry> {
    REGISTRY.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

impl Registry {
    fn insert(&mut self, object: u64, generation: Arc<Generation>) -> Option<Arc<Generation>> {
        let old = self.objects.insert(object, generation.clone());
        if let Some(old) = &old {
            self.close(object, old);
        }
        let Range { start, end } = generation.source.span.clone();
        let len = end.saturating_sub(start);
        if len <= LARGE_TEX_SPAN {
            self.spans.entry(start).or_default().push(object);
            self.longest = self.longest.max(len);
        } else {
            self.large_spans.push((start, end, object));
        }
        old
    }

    fn close(&mut self, object: u64, old: &Generation) {
        // Close publication while the registry still excludes lookup of a
        // replacement. Readers already holding the old Arc keep its bytes.
        *old.accepting_views.write().unwrap_or_else(|e| e.into_inner()) = false;
        self.unindex(object, &old.source.span);
    }

    fn unindex(&mut self, object: u64, span: &Range<usize>) {
        if span.end.saturating_sub(span.start) <= LARGE_TEX_SPAN {
            if let Some(objects) = self.spans.get_mut(&span.start) {
                objects.retain(|&id| id != object);
                if objects.is_empty() {
                    self.spans.remove(&span.start);
                }
            }
        } else if let Some(pos) = self.large_spans.iter().position(|&(_, _, id)| id == object) {
            self.large_spans.swap_remove(pos);
        }
    }

    fn remove(&mut self, object: u64) -> Option<Arc<Generation>> {
        let old = self.objects.remove(&object)?;
        self.close(object, &old);
        Some(old)
    }

    fn transfer_initial(&mut self, to: u64, from: u64) -> Option<Arc<Generation>> {
        if to == from || !self.objects.get(&from)?.awaiting_storage() {
            return None;
        }
        let initial = self.objects.remove(&from)?;
        self.unindex(from, &initial.source.span);
        self.insert(to, initial)
    }

    fn remapped(&mut self, start: usize, end: usize, epoch: u64) -> Vec<Arc<Generation>> {
        let mut objects = Vec::new();
        for (_, ids) in self.spans.range(start.saturating_sub(self.longest)..end) {
            for &id in ids {
                let generation = &self.objects[&id];
                if !generation.awaiting_storage()
                    && generation.content.map < epoch
                    && generation.source.ranges.iter().any(|r| r.start < end && r.end > start)
                {
                    objects.push(id);
                }
            }
        }
        for &(r_start, r_end, id) in &self.large_spans {
            if r_start < end && r_end > start {
                let generation = &self.objects[&id];
                if !generation.awaiting_storage()
                    && generation.content.map < epoch
                    && generation.source.ranges.iter().any(|r| r.start < end && r.end > start)
                {
                    objects.push(id);
                }
            }
        }
        if objects.is_empty() {
            return Vec::new();
        }
        objects.into_iter().filter_map(|id| self.remove(id)).collect()
    }
}

fn retire_generation(generation: Arc<Generation>) {
    // The owner released its generation. Its copied records still own their
    // slots and read these exact texels until the record and reader gates pass.
    crate::pandora_texlife::retire(generation);
}

pub fn retire(object: u64) {
    let old = registry().remove(object);
    if let Some(old) = old {
        retire_generation(old);
    }
    #[cfg(feature = "diagnostics")]
    if active() {
        let mut d = diagnostics();
        if let Some(key) = d.objects.remove(&object) {
            if d.legacy.get(&key).is_some_and(|texture| texture.object == object) {
                d.legacy.remove(&key);
            }
        }
        d.published.remove(&object);
        d.early.remove(&object);
    }
}

/// A checked engine hand-off takes the temporary texture's backing before
/// destroying its header. Copied records keep the same native allocation.
pub fn transfer_initial(to: u64, from: u64) {
    let replaced = registry().transfer_initial(to, from);
    if let Some(replaced) = replaced {
        retire_generation(replaced);
    }
}

pub(crate) fn remapped(at: usize, end: usize, epoch: u64, aliases: [Option<(usize, usize)>; 2]) {
    if !active() {
        return;
    }
    // All aliases changed at the same mapping epoch. Remove the old
    // generations together and retire them only after releasing the registry.
    let old = {
        let mut registry = registry();
        let mut remove = |(start, end): (usize, usize)| {
            let start = start & !(PAGE - 1);
            let end = end.saturating_add(PAGE - 1) & !(PAGE - 1);
            registry.remapped(start, end, epoch)
        };
        let mut old = remove((at, end));
        for range in aliases.into_iter().flatten() {
            old.extend(remove(range));
        }
        old
    };
    for old in old {
        count(Meter::Remapped, 1);
        retire_generation(old);
    }
}

pub fn null_view(object: u64) {
    retire(object);
    count(Meter::Null, 1);
}

pub fn map_batch() {
    count(Meter::Map, 1);
}

/// Called at the write, before the queue publishes its status. Break at
/// page boundaries so a remap invalidates just the bytes it replaces.
pub fn written(at: usize, len: usize, out: &mut Vec<Write>) {
    if len == 0 {
        return;
    }
    let (start, end) = pandora_engine_address::canonical(at as u64, at.saturating_add(len) as u64);
    let maps = pandora_engine_address::maps();
    let end = end as usize;
    let mut start = start as usize;
    while start < end {
        let next = end.min((start | (PAGE - 1)).saturating_add(1));
        out.push(Write { start, end: next, map: maps.at(start) });
        start = next;
    }
}

pub fn completed(serial: u64, ok: bool, writes: Vec<Write>) {
    if serial == 0 {
        return;
    }
    count(if ok { Meter::Status } else { Meter::StatusFailed }, 1);
    let status = if ok {
        let mut pages = BTreeMap::<_, Vec<_>>::new();
        for w in writes {
            pages.entry(w.start / PAGE).or_default().push(w);
        }
        StorageStatus::Complete(pages)
    } else {
        StorageStatus::Failed
    };
    let mut r = registry();
    r.writes.insert(serial, status);
    // Keep evidence for the texture-batch walk across storage submits,
    // including deferred tier retirements that resolve many batches later.
    let oldest = r.writes.last_key_value().map_or(0, |(&last, _)| last.saturating_sub(4096));
    while r.writes.first_key_value().is_some_and(|(&serial, _)| serial < oldest) {
        r.writes.pop_first();
    }
}

fn source(layout: &Layout, mip: u32, slice: u32) -> Option<(usize, usize)> {
    let m = layout.mips.get(mip as usize)?;
    let base = u64::from(slice) * layout.slice_size;
    let start = base + m.offset;
    let end = if m.tail.is_some() {
        base + layout.alignment
    } else {
        start + u64::from(m.pitch) * u64::from(m.rows) * u64::from(layout.desc.element_bytes)
    };
    (end > start && end <= layout.size).then_some((start as usize, end as usize))
}

/// A serial range is attached by the engine's publication hook, after its
/// storage status has passed. Match it once against the visible footprint
/// in this mapping. The engine's tier selects the complete visible range;
/// the archive requests can omit padding and unchanged smaller mips.
fn publication(
    r: &Registry, maps: &Maps, backing: usize, source: &Source,
    serials: Option<(u64, u64)>,
) -> Result<Option<Content>, ()> {
    let Some((first, last)) = serials.filter(|&(first, last)| first <= last) else { return Ok(None) };
    let mut serial = None;
    for (&completed, status) in r.writes.range(first..=last).rev() {
        // The title polls completion even on failure. Without a per-request
        // witness for a failed status, the batch cannot qualify new texels.
        let StorageStatus::Complete(pages) = status else { return Err(()) };
        if serial.is_none() && source.ranges.iter().any(|range| {
            pages.range(range.start / PAGE..range.end.div_ceil(PAGE))
                .flat_map(|(_, writes)| writes)
                .any(|w| w.start < range.end && w.end > range.start && w.map == maps.at(w.start))
        }) {
            serial = Some(completed);
        }
    }
    Ok(serial.map(|serial| Content { backing, map: source.mapping(maps), serial }))
}

/// The device supplies native array indices in its typed SRV union. Keep
/// cube counts in faces when selecting the source subresources to upload.
fn selected_slices(desc: &[u32; 10], slices: u32) -> Option<Range<u32>> {
    let (first, count, faces) = match desc[1] {
        4 => (0_u32, 1, 1),
        5 => (desc[6], desc[7], 1),
        9 => (0, 1, 6),
        10 => (desc[6], desc[7], 6),
        _ => return None,
    };
    let count = if count == u32::MAX { slices.checked_sub(first)? / faces } else { count };
    let end = first.checked_add(count.checked_mul(faces)?)?;
    (first < end && end <= slices).then_some(first..end)
}

/// The placed cube builder can shift the layout to the selected level and
/// express the view at local mip zero. Use the description the console
/// wrote before shifting the dimensions, including its format padding.
fn normalize_view(view: View, words: &mut [u32; 14], desc: &mut [u32; 10], full: Option<[u32; 14]>) -> Option<u32> {
    let levels = u32::from(view.mips);
    let first = view.first;
    let end = first.checked_add(view.count)?;
    if first >= levels || levels > 16 || first == end || end > levels
        || words[5] != 0 || words[8] != u32::from(view.format)
    {
        return None;
    }
    if desc[5] == u32::MAX && end == levels {
        desc[5] = view.count;
    } else if desc[5] != view.count {
        return None;
    }
    if desc[4] == first && words[7] >> 16 == levels {
        return Some(0);
    }
    let full = full?;
    if desc[1] != 9 || desc[4] != 0 || first == 0 || first + 1 == levels
        || end != levels || full[7] >> 16 != levels
    {
        return None;
    }
    let mut rebased = full;
    rebased[4] >>= first;
    rebased[6] >>= first;
    rebased[7] -= first << 16;
    if *words != rebased {
        return None;
    }
    *words = full;
    desc[4] = first;
    Some(first)
}

fn cpu_backing(address: u64) -> usize {
    let address = crate::pandora_unified::cpu_address(address);
    pandora_engine_address::canonical(address, address.saturating_add(1)).0 as usize
}

pub(crate) fn placed_srv(handle: u64, mut words: [u32; 14], desc: [u32; 16]) -> bool {
    if !active() || !crate::pandora_gpu_desc::active() {
        return false;
    }
    let address = u64::from(desc[10]) | u64::from(desc[11]) << 32;
    if address == 0 || !matches!(desc[1], 4 | 5 | 9 | 10) {
        if words[0] != 1 {
            count(Meter::OtherTexture, 1);
        }
        return false;
    }
    words[1] = 0;
    words[13] = 0;
    let Some(scope) = VIEW.get().filter(|s| s.view.handle == 0 || s.view.handle == handle) else {
        count(Meter::UntypedTexture, 1);
        rel_count(RelMeter::Untyped, 1);
        return false;
    };
    if scope.view.glyph_atlas {
        return false;
    }
    let view = scope.view;
    let Some(srv) = desc.first_chunk::<10>() else { return false };
    let mut srv = *srv;
    let source_words = words;
    let Some(source_base) = normalize_view(view, &mut words, &mut srv, scope.layout) else {
        count(Meter::Shape, 1);
        rel_count(RelMeter::Shape, 1);
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "engine_texture_handoff", object = view.object, ?words, ?srv,
            "placed texture view differs from engine range");
        return false;
    };
    let backing = cpu_backing(address);
    if scope.address.is_none_or(|selected| cpu_backing(selected) != backing) {
        count(Meter::BackingMismatch, 1);
        rel_count(RelMeter::BackingMismatch, 1);
        return false;
    }
    let rebased = (source_base != 0).then_some(source_words);
    publish_srv(handle, view, words, srv, backing, address as usize, rebased)
}

/// The resource-backed variant passes the original device resource and an
/// absolute mip range. Only the matching engine owner can publish this SRV.
pub(crate) fn resource_srv(handle: u64, this: crate::object::This, mut desc: [u32; 10]) -> bool {
    if !active() || !crate::pandora_gpu_desc::active() || this.is_null()
        || !matches!(desc[1], 4 | 5 | 9 | 10)
    {
        return false;
    }
    let Some(view) = VIEW.get().map(|scope| scope.view)
        .filter(|view| !view.glyph_atlas && (view.handle == 0 || view.handle == handle) && view.resource == this as u64)
    else { return false };
    let Some((address, mut words)) = resource::engine_texture_source(this) else { return false };
    if normalize_view(view, &mut words, &mut desc, None).is_none() {
        count(Meter::Shape, 1);
        rel_count(RelMeter::Shape, 1);
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "engine_texture_handoff", object = view.object, ?words, ?desc,
            "resource texture view differs from engine range");
        return false;
    }
    publish_srv(handle, view, words, desc, cpu_backing(address), address as usize, None)
}

pub fn cpu_publication_active() -> bool {
    REPLACE.load(Ordering::Relaxed) && crate::pandora_native_heap::publication::title_live()
}

/// A producer SRV keeps its title record key from initial creation. Mark
/// its exact device owner before it can enter the texture refresh queue.
pub(crate) fn register_glyph_atlas(view: &crate::descriptor::View) -> Option<crate::descriptor::host::PlacedTexture> {
    use crate::descriptor::View::Shader;
    if !VIEW.get().is_some_and(|scope| scope.view.glyph_atlas) {
        return None;
    }
    let placed = crate::descriptor::host::placed_texture(view);
    let Shader(this, Some(desc)) = placed.as_ref().map_or(view, |p| &p.view) else { return None };
    let this = *this as crate::object::This;
    let (_, words) = resource::engine_texture_source(this)?;
    if glyph_atlas_view(desc, &words) {
        resource::set_glyph_atlas(this);
    }
    placed
}

fn glyph_atlas_view(desc: &[u32; 10], words: &[u32; 14]) -> bool {
    use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_A8_UNORM;
    desc[1] == 4 && desc[4] == 0 && matches!(desc[5], 1 | u32::MAX)
        && words[0] == 3 && words[5] == 0 && words[7] == 0x1_0001 && words[9] == 1
        && words[8] == DXGI_FORMAT_A8_UNORM.0 as u32 && (desc[0] == 0 || desc[0] == words[8])
}

/// The mapped plane and the live SRV selected by the rectangle writer.
pub struct GlyphPlane {
    pub handle: u64,
    pub address: u64,
    pub pitch: u64,
    pub width: u32,
    pub height: u32,
}

impl GlyphPlane {
    fn pitch_for(&self, words: &[u32; 14], source: u64) -> Option<u32> {
        let pitch = u32::try_from(self.pitch).ok()?;
        (self.address != 0 && self.width != 0 && self.height != 0
            && self.width == words[4] && self.height == words[6] && pitch >= self.width
            && cpu_backing(source) == cpu_backing(self.address)).then_some(pitch)
    }
}

/// Publish an immutable device texture after a completed mapped atlas write.
///
/// # Safety
/// The engine owns the view, plane and its CPU mapping through this call.
pub unsafe fn publish_glyph_atlas(plane: GlyphPlane) {
    use crate::descriptor::View::Shader;
    let Some(view) = crate::descriptor::view(plane.handle) else { return };
    let placed = crate::descriptor::host::placed_texture(&view);
    let Shader(this, Some(desc)) = placed.as_ref().map_or(&view, |p| &p.view) else { return };
    let Some(texture) = resource::hold_texture(*this as crate::object::This) else { return };
    let this = texture.get();
    let Some(atlas) = resource::glyph_atlas(this) else { return };
    let Some((source, words)) = resource::engine_texture_source(this) else { return };
    if !glyph_atlas_view(desc, &words) {
        return;
    }
    let Some(pitch) = plane.pitch_for(&words, source) else { return };
    let Some(image) = linear_image(words, plane.address as usize, pitch, plane.width, plane.height) else { return };
    *atlas.lock().unwrap_or_else(|e| e.into_inner()) = Some(image);
    crate::pandora_gpu_desc::remake(this as usize);
}

/// The decoder's byte address and pitch, with its matching texture SRV.
pub struct VideoPlane {
    pub handle: u64,
    pub address: u64,
    pub pitch: u32,
}

/// Publish all the planes of one completed decoder frame together.
///
/// # Safety
/// Each handle still names the engine's live plane SRV. Its address and
/// pitch come from the same completed frame while the engine owns it.
pub unsafe fn publish_video_planes(planes: impl IntoIterator<Item = VideoPlane>) {
    let mut images = Vec::new();
    let mut alpha = false;
    for plane in planes {
        let Some((texture, image, is_alpha)) = prepare_video_plane(plane) else { return };
        images.push((texture, image));
        alpha |= is_alpha;
    }
    if crate::pandora_gpu_desc::publish_cpu_images(&images) && alpha {
        crate::streamline::note_alpha_plane();
    }
}

fn prepare_video_plane(plane: VideoPlane) -> Option<(resource::Held, Arc<resource::HostTexture>, bool)> {
    use windows::Win32::Graphics::Dxgi::Common::{DXGI_FORMAT, DXGI_FORMAT_A8_UNORM, DXGI_FORMAT_R8_UNORM, DXGI_FORMAT_R8G8_UNORM};
    let view = crate::descriptor::view(plane.handle)?;
    let placed = crate::descriptor::host::placed_texture(&view);
    let crate::descriptor::View::Shader(this, Some(desc)) = placed.as_ref().map_or(&view, |p| &p.view) else { return None };
    let texture = resource::hold_texture(*this as crate::object::This)?;
    let (source, words) = resource::engine_texture_source(texture.get())?;
    let format = DXGI_FORMAT(words[8] as i32);
    if desc[1] != 4 || desc[4] != 0 || !matches!(desc[5], 1 | u32::MAX)
        || words[7] != 0x1_0001 || !matches!(format, DXGI_FORMAT_A8_UNORM | DXGI_FORMAT_R8_UNORM | DXGI_FORMAT_R8G8_UNORM)
        || cpu_backing(source) != cpu_backing(plane.address)
    {
        return None;
    }
    let layout = resource::engine_texture_layout(&words)?;
    if layout.desc.swizzle != victory_formats::texture::Swizzle::LINEAR {
        return None;
    }
    let row_bytes = layout.desc.width.checked_mul(layout.desc.element_bytes)?;
    let image = linear_image(words, plane.address as usize, plane.pitch, row_bytes, layout.desc.height)?;
    Some((texture, image, format == DXGI_FORMAT_A8_UNORM))
}

fn linear_image(words: [u32; 14], address: usize, pitch: u32, row_bytes: u32, height: u32) -> Option<Arc<resource::HostTexture>> {
    if pitch < row_bytes {
        return None;
    }
    let _mapping = crate::watch::title_memory_reading();
    let (_, image) = resource::make_engine_texture(&words, 0)?;
    let device = &host::host()?.device;
    let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
    let mut rows = 0;
    let mut bytes = 0;
    // SAFETY: subresource zero belongs to the new plane, and each output
    // has room for its single footprint.
    unsafe {
        device.GetCopyableFootprints(&image.texture.GetDesc(), 0, 1, 0, Some(&mut footprint),
            Some(&mut rows), Some(&mut bytes), None);
    }
    if bytes != u64::from(row_bytes) || rows != height || footprint.Footprint.RowPitch < row_bytes {
        return None;
    }
    let row_pitch = footprint.Footprint.RowPitch as usize;
    let size = u64::from(rows) * u64::from(footprint.Footprint.RowPitch);
    let mut staging = pandora_engine_alloc::Staging::new(device, size, 512).ok()?;
    if !copy_plane_rows(staging.bytes_mut(), row_pitch, row_bytes as usize, address, pitch as usize, host::read_into) {
        return None;
    }
    // The upload owns a complete snapshot. Residency and recording can
    // now proceed without excluding a remap of the producer's next plane.
    drop(_mapping);
    footprint.Offset = staging.offset();
    let upload = Upload { texture: image.clone(), staging, copies: vec![(0, footprint)], detile: None };
    let ticket = pandora_engine_upload::texture(upload).ok()?;
    image.set_producer_ticket(ticket);
    Some(image)
}

fn copy_plane_rows(
    dst: &mut [u8], dst_pitch: usize, width: usize, source: usize, source_pitch: usize,
    mut read: impl FnMut(*const u8, &mut [u8]) -> bool,
) -> bool {
    dst.chunks_exact_mut(dst_pitch).enumerate().all(|(row, dst)| {
        source_pitch.checked_mul(row).and_then(|offset| source.checked_add(offset))
            .is_some_and(|at| read(at as *const u8, &mut dst[..width]))
    })
}

const MAX_SCRATCH_BYTES: usize = 16 << 20;

thread_local! {
    static SNAPSHOT_SCRATCH: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
}

struct SnapshotBuf {
    bytes: Vec<u8>,
    len: usize,
}

impl SnapshotBuf {
    fn take(len: usize) -> Self {
        let mut bytes = SNAPSHOT_SCRATCH.with(|cell| std::mem::take(&mut *cell.borrow_mut()));
        if bytes.len() < len {
            bytes.resize(len, 0);
        }
        Self { bytes, len }
    }

    fn as_slice(&self) -> &[u8] {
        &self.bytes[..self.len]
    }
}

impl Drop for SnapshotBuf {
    fn drop(&mut self) {
        if self.bytes.capacity() <= MAX_SCRATCH_BYTES {
            let bytes = std::mem::take(&mut self.bytes);
            SNAPSHOT_SCRATCH.with(|cell| {
                let mut slot = cell.borrow_mut();
                if bytes.capacity() > slot.capacity() {
                    *slot = bytes;
                }
            });
        }
    }
}

struct BuildPlan {
    view: View,
    words: [u32; 14],
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    source_words: [u32; 14],
    #[cfg_attr(not(feature = "diagnostics"), allow(dead_code))]
    source_base: u32,
    backing: usize,
    layout: Layout,
    base: u32,
    last: u32,
    slices: Range<u32>,
    mips: Vec<Subresource>,
    source: Source,
    content: Content,
    joined_storage: bool,
}

enum CapturePlan {
    Ready { generation: Arc<Generation>, fresh: bool, joined_storage: bool },
    Build(Box<BuildPlan>),
}

fn publish_srv(
    handle: u64, mut view: View, words: [u32; 14], desc: [u32; 10], backing: usize, address: usize,
    rebased: Option<[u32; 14]>,
) -> bool {
    let Some(slices) = selected_slices(&desc, words[7] & 0xffff) else { return false };
    view.initial &= crate::pandora_native_heap::publication::title_live();
    let live_adoptable = view.live_view && REPLACE.load(Ordering::Relaxed);
    // Phase 1: check registry & snapshot swizzled source bytes while holding
    // `title_memory_reading()`, releasing `REGISTRY` before reading memory and
    // releasing `MAPPING` before D3D12 allocation, CPU detiling, and upload.
    let (plan, mapping_guard) = {
        let mapping = crate::watch::title_memory_reading();
        let mut r = registry();
        let known = r.objects.get(&view.object).cloned();
        if known.is_none() && view.serials.is_none() && view.resident.is_none() && !view.initial && !live_adoptable {
            count(Meter::BeforePublication, 1);
            rel_count(RelMeter::BeforePub, 1);
            return false;
        }
        match plan_capture(&r, view, words, backing, known.as_ref(), rebased, slices) {
            Ok(CapturePlan::Ready { generation, fresh, joined_storage }) => {
                let removed = fresh.then(|| r.insert(view.object, generation.clone())).flatten();
                drop(r);
                drop(mapping);
                return finish_publish_srv(handle, view, desc, generation, removed, joined_storage);
            }
            Ok(CapturePlan::Build(plan)) => {
                drop(r);
                (plan, mapping)
            }
            Err(_reason) => {
                count(Meter::Unjoined, 1);
                rel_count(RelMeter::Unjoined, 1);
                #[cfg(feature = "diagnostics")]
                tracing::debug!(target: "engine_texture_handoff", object = view.object, backing,
                    first = view.first, mips = view.count, ?view.serials, known = known.is_some(),
                    _reason, "texture publication rejected");
                return false;
            }
        }
    };
    let replace = REPLACE.load(Ordering::Relaxed);
    let snapshot = if replace {
        let snap = match snapshot_source(&plan.layout, address, &plan.mips) {
            Ok(snap) => snap,
            Err(_reason) => {
                count(Meter::Unjoined, 1);
                rel_count(RelMeter::Unjoined, 1);
                return false;
            }
        };
        if plan.source.mapping(&pandora_engine_address::maps()) != plan.content.map {
            count(Meter::Unjoined, 1);
            rel_count(RelMeter::Unjoined, 1);
            return false;
        }
        Some(snap)
    } else {
        None
    };
    // Title bytes are safely snapshotted; let remaps proceed during detile & upload.
    drop(mapping_guard);
    // Phase 2: completely lock-free D3D12 allocation, CPU detiling, and COPY upload.
    let (built, joined_storage) = match build_generation(*plan, snapshot.as_ref()) {
        Ok(built) => built,
        Err(_reason) => {
            count(Meter::Unjoined, 1);
            rel_count(RelMeter::Unjoined, 1);
            return false;
        }
    };
    // Phase 3: brief registry commit; abort cleanly if a remap invalidated `content.map`.
    let (generation, removed) = {
        let mut r = registry();
        if built.source.mapping(&pandora_engine_address::maps()) != built.content.map {
            count(Meter::Unjoined, 1);
            rel_count(RelMeter::Unjoined, 1);
            return false;
        }
        if let Some(current) = r.objects.get(&view.object)
            && !current.awaiting_storage()
            && same_shape(&current.words, &built.words)
            && current.content.backing == built.content.backing
            && current.covers(built.first, built.end, &built.slices)
            && current.content.map == built.content.map
            && current.content.serial >= built.content.serial
        {
            (current.clone(), None)
        } else {
            let removed = r.insert(view.object, built.clone());
            (built, removed)
        }
    };
    finish_publish_srv(handle, view, desc, generation, removed, joined_storage)
}

fn finish_publish_srv(
    handle: u64, view: View, desc: [u32; 10], generation: Arc<Generation>,
    removed: Option<Arc<Generation>>, joined_storage: bool,
) -> bool {
    if let Some(old) = removed {
        if old.awaiting_storage() && same_shape(&old.words, &generation.words) && generation.host.is_some() {
            old.finish_initial(generation.clone());
            rel_count(RelMeter::InitialFinished, 1);
        }
        retire_generation(old);
    }
    let published = write_srv(handle, desc, &generation);
    if published {
        rel_count(RelMeter::Published, 1);
        if view.resident.is_some() {
            count(Meter::Resident, 1);
        }
        if joined_storage && let Some(mut scope) = VIEW.get() {
            scope.joined_storage = true;
            VIEW.set(Some(scope));
        }
        #[cfg(feature = "diagnostics")]
        diagnostics().published.entry(view.object).or_insert(crate::frame::current());
    } else {
        count(Meter::ViewUnavailable, 1);
    }
    published
}

fn write_srv(handle: u64, desc: [u32; 10], generation: &Arc<Generation>) -> bool {
    let Some(view) = generation.shader_view(desc) else { return false };
    // An initial slot keeps its own key across the first COPY publication.
    generation.publish_view(|| crate::descriptor::engine_srv(handle, view, generation)).unwrap_or(false)
}

#[cfg(test)]
fn capture(
    r: &Registry, view: View, words: [u32; 14], backing: usize, address: usize,
    known: Option<&Arc<Generation>>, rebased: Option<[u32; 14]>, slices: Range<u32>,
) -> Result<(Arc<Generation>, bool), &'static str> {
    match plan_capture(r, view, words, backing, known, rebased, slices)? {
        CapturePlan::Ready { generation, joined_storage, .. } => Ok((generation, joined_storage)),
        CapturePlan::Build(plan) => {
            let snap = if REPLACE.load(Ordering::Relaxed) {
                let snap = snapshot_source(&plan.layout, address, &plan.mips)?;
                if plan.source.mapping(&pandora_engine_address::maps()) != plan.content.map {
                    return Err("mapping changed during snapshot");
                }
                Some(snap)
            } else {
                None
            };
            build_generation(*plan, snap.as_ref())
        }
    }
}

fn plan_capture(
    r: &Registry, view: View, words: [u32; 14], backing: usize,
    known: Option<&Arc<Generation>>, rebased: Option<[u32; 14]>, slices: Range<u32>,
) -> Result<CapturePlan, &'static str> {
    let levels = u32::from(view.mips);
    let last = view.first.checked_add(view.count).ok_or("mip range")?;
    let known_matching = known.filter(|g| same_shape(&g.words, &words) && g.content.backing == backing);
    let replace = REPLACE.load(Ordering::Relaxed);
    let initial = view.initial && view.resident.is_none() && view.serials.is_none() && replace;
    let live_adoptable = view.live_view && replace;
    if known_matching.is_none() && view.serials.is_none() && view.resident.is_none() && !initial && !live_adoptable {
        return Err("no matching generation or producer");
    }
    let awaiting = known_matching.filter(|g| g.awaiting_storage());
    if let Some(old) = awaiting && view.serials.is_none() && view.resident.is_none()
        && old.covers(view.first, last, &slices)
    {
        return Ok(CapturePlan::Ready { generation: old.clone(), fresh: false, joined_storage: false });
    }
    // The placed cube call declares mip zero in the storage of the selected
    // tier. Its face stride comes from those device words. Keep the full
    // description for immutable generation identity and host mip indexing.
    let source_base = rebased.map_or(0, |_| view.first);
    let source_words = rebased.unwrap_or(words);
    let mut layout = resource::engine_texture_layout(&source_words).ok_or("layout")?;
    if backing.is_multiple_of(layout.alignment as usize) {
        layout.configure_xor(crate::console::current().pipes());
    }
    // BC images need a top level in whole blocks. An earlier level may
    // reserve space for that alignment; the view exposes only the tier.
    let block = u32::from(layout.desc.block.max(1));
    let mut base = view.first;
    while base > 0 && ![words[4], words[6]].into_iter().all(|side| {
        let side = side >> base;
        side > 0 && side.is_multiple_of(block)
    }) {
        base -= 1;
    }
    let mut mips = Vec::new();
    for slice in slices.clone() {
        for mip in view.first..last {
            let source_mip = mip - source_base;
            let (start, end) = source(&layout, source_mip, slice).ok_or("subresource footprint")?;
            let index = slice * (levels - base) + mip - base;
            mips.push(Subresource { index, mip: source_mip, slice, start, end });
        }
    }
    let source = Source::new(backing, &mips)?;
    let (content, joined_storage) = {
        let maps = pandora_engine_address::maps();
        let stamp = if let Some(resident) = view.resident {
            (cpu_backing(resident.backing) == backing && (source.span.end - backing) as u64 <= resident.bytes
                && resident.decoded_layout.is_none_or(|decoded| decoded == layout.desc))
                .then(|| Content { backing, map: source.mapping(&maps), serial: 0 })
        } else {
            publication(r, &maps, backing, &source, view.serials).map_err(|()| "storage status")?
        };
        let joined_storage = view.resident.is_none() && stamp.is_some();
        if initial {
            let content = Content { backing, map: source.mapping(&maps), serial: 0 };
            let generation = Arc::new(Generation {
                words, content, source, first: view.first, end: last, slices, base: 0,
                host: None, upload_ticket: 0,
                initial: Some(Initial { owner: resource::pending_engine_texture(&words),
                    slots: Mutex::default(), ready: OnceLock::new() }),
                accepting_views: RwLock::new(true),
            });
            return Ok(CapturePlan::Ready { generation, fresh: true, joined_storage: false });
        }
        let old = known_matching.filter(|g| !g.awaiting_storage() && g.covers(view.first, last, &slices)
            && g.source.mapping(&maps) == g.content.map);
        if let Some(old) = old
            && stamp.is_none_or(|stamp| stamp.serial <= old.content.serial)
        {
            // A narrower view selects the same immutable bytes and ticket.
            // Host descriptors keep the exact range selected by each call.
            count(Meter::Reused, 1);
            rel_count(RelMeter::Reused, 1);
            return Ok(CapturePlan::Ready { generation: (*old).clone(), fresh: false, joined_storage });
        }
        let (stamp, joined_storage) = match stamp {
            Some(stamp) => (stamp, joined_storage),
            None if replace && view.resident.is_none() && let Some((_, last_serial)) = view.serials => {
                // Completed streaming batch whose write interval was pruned or
                // missed in the side table: snapshot and verify readability and
                // mapping stability in `prepare()`.
                rel_count(RelMeter::AdoptedBatch, 1);
                (Content { backing, map: source.mapping(&maps), serial: last_serial }, true)
            }
            None if live_adoptable
                && view.resident.is_none()
                && view.serials.is_none()
                && awaiting.is_none()
                && layout.desc.swizzle != victory_formats::texture::Swizzle::LINEAR =>
            {
                // Live engine tier view rebuilt without a prior generation or
                // recipe serial (e.g. after remap retirement): upload natively
                // on the COPY queue rather than dropping into Filled/neutral().
                rel_count(RelMeter::AdoptedLive, 1);
                (Content { backing, map: source.mapping(&maps), serial: 0 }, false)
            }
            None => {
                #[cfg(feature = "diagnostics")]
                tracing::debug!(target: "engine_texture_handoff", object = view.object, backing,
                    first = view.first, last, start_at = source.span.start, end_at = source.span.end,
                    map = source.mapping(&maps),
                    prior = ?known_matching.map(|g| (g.first, g.end, &g.source.span, g.content.map, g.content.serial)),
                    prior_current_map = ?known_matching.map(|g| g.source.mapping(&maps)),
                    "texture publication span lacks a current receipt");
                return Err(if view.resident.is_some() { "resident span" } else { "storage span" });
            }
        };
        (stamp, joined_storage)
    };
    Ok(CapturePlan::Build(Box::new(BuildPlan {
        view, words, source_words, source_base, backing, layout, base, last, slices, mips, source,
        content, joined_storage,
    })))
}

fn build_generation(plan: BuildPlan, snapshot: Option<&SnapshotBuf>) -> Result<(Arc<Generation>, bool), &'static str> {
    let BuildPlan {
        view, words, source_words, source_base, backing, layout, base, last, slices, mips, source,
        content, joined_storage,
    } = plan;
    let (host, upload_ticket) = if let Some(snapshot) = snapshot {
        let xor_configured = backing.is_multiple_of(layout.alignment as usize);
        let cache_key = (!view.glyph_atlas && kept::enabled())
            .then(|| kept::digest(&words, &source_words, base, xor_configured, &mips, snapshot.as_slice()));
        if let Some(key) = &cache_key
            && let Some((cached, ticket)) = kept::get(key)
        {
            count(Meter::KeptHit, 1);
            rel_count(RelMeter::KeptHit, 1);
            (Some(cached), ticket)
        } else {
            if cache_key.is_some() {
                count(Meter::KeptMiss, 1);
            }
            let host = Arc::new(resource::make_engine_texture(&words, base).ok_or("host allocation")?);
            let prepare = |gpu| prepare_from_snapshot(&layout, &content, host.1.clone(), &mips, snapshot.as_slice(), gpu);
            let upload = prepare(crate::gpudetile::on())?;
            let gpu = upload.detile.is_some();
            let ticket = match pandora_engine_upload::texture(upload) {
                Ok(ticket) => ticket,
                Err(_) if gpu => {
                    count(Meter::GpuFallback, 1);
                    pandora_engine_upload::texture(prepare(false)?).map_err(|_| "copy recording")?
                }
                Err(_) => return Err("copy recording"),
            };
            if let Some(key) = cache_key {
                kept::put(key, host.clone(), ticket, host.1.bytes);
            }
            (Some(host), ticket)
        }
    } else {
        (None, 0)
    };
    #[cfg(feature = "diagnostics")]
    {
        let mut chunks = mips.iter().map(|mip| (mip.start, mip.end)).collect::<Vec<_>>();
        chunks.sort_unstable();
        chunks.dedup();
        let bytes = chunks.into_iter().map(|(start, end)| (end - start) as u64).sum();
        count(Meter::Mips, mips.len() as u64);
        count(Meter::Bytes, bytes);
        compare(view, source_words, backing, &layout, source_base, &mips, bytes);
    }
    let _ = (view, source_words, source_base, backing);
    Ok((Arc::new(Generation {
        words, content,
        source, first: view.first, end: last, slices, base, host,
        upload_ticket, initial: None,
        accepting_views: RwLock::new(true),
    }), joined_storage))
}

pub(super) struct Subresource {
    pub(super) index: u32,
    pub(super) mip: u32,
    pub(super) slice: u32,
    pub(super) start: usize,
    pub(super) end: usize,
}

pub(crate) struct Upload {
    pub(crate) detile: Option<Box<pandora_engine_upload::DetilePlan>>,
    texture: Arc<resource::HostTexture>,
    staging: pandora_engine_alloc::Staging,
    copies: Vec<(u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT)>,
}

fn snapshot_source(layout: &Layout, address: usize, mips: &[Subresource]) -> Result<SnapshotBuf, &'static str> {
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    // bytes_from covers the suffix of the mip chain. The earliest selected
    // level therefore gives the largest prefix needed by any detile call.
    let first = mips.iter().map(|mip| mip.mip).min().ok_or("empty mip footprint")?;
    let mut source_len = layout.bytes_from(first) as usize;
    // A single-slice recipe fits on the stack. Keep the original offsets
    // relative to the selected address, which may alias the registry backing.
    let mut order = crate::draw::Few::<usize, 16>::default();
    for (i, mip) in mips.iter().enumerate() {
        if mip.start >= mip.end || mip.end > layout.size as usize || mip.mip >= layout.desc.mips {
            return Err("invalid mip footprint");
        }
        source_len = source_len.max(mip.end);
        order.push(i);
    }
    order.sort_unstable_by_key(|&i| (mips[i].start, mips[i].end));
    let mut source = SnapshotBuf::take(source_len);
    let mut covered = 0;
    for &i in order.iter() {
        let mip = &mips[i];
        // Tail mips can share one footprint. Previous reads cover the
        // overlapping prefix, and gaps must never touch a neighbouring view.
        if mip.end <= covered {
            continue;
        }
        let start = mip.start.max(covered);
        source.bytes[covered..start].fill(0);
        let from = address.checked_add(start).ok_or("source address overflow")?;
        if !host::read_into(from as *const u8, &mut source.bytes[start..mip.end]) {
            #[cfg(feature = "diagnostics")]
            tracing::debug!(target: "engine_texture_handoff", address, from, mip = mip.mip, slice = mip.slice,
                start, end = mip.end, "texture source footprint unreadable");
            return Err("unreadable texture footprint");
        }
        covered = mip.end;
    }
    source.bytes[covered..source_len].fill(0);
    #[cfg(feature = "diagnostics")]
    count(Meter::SnapshotNs, started.elapsed().as_nanos() as u64);
    Ok(source)
}

#[cfg(test)]
fn prepare(
    layout: &Layout, content: &Content, address: usize, texture: Arc<resource::HostTexture>, mips: &[Subresource],
) -> Result<Upload, &'static str> {
    let source = snapshot_source(layout, address, mips)?;
    prepare_from_snapshot(layout, content, texture, mips, source.as_slice(), false)
}

fn prepare_from_snapshot(
    layout: &Layout, _content: &Content, texture: Arc<resource::HostTexture>, mips: &[Subresource],
    source: &[u8], gpu: bool,
) -> Result<Upload, &'static str> {
    let device = &host::host().ok_or("host device")?.device;
    // SAFETY: the resource is live and each index names a subresource.
    let desc = unsafe { texture.texture.GetDesc() };
    let mut size = 0u64;
    let mut copies = Vec::with_capacity(mips.len());
    let mut rows = Vec::with_capacity(mips.len());
    for mip in mips {
        let mut footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
        let mut row_count = 0;
        let mut row_bytes = 0;
        // SAFETY: the outputs have room for the one requested footprint.
        unsafe {
            device.GetCopyableFootprints(&desc, mip.index, 1, size.next_multiple_of(512),
                Some(&mut footprint), Some(&mut row_count), Some(&mut row_bytes), None);
        }
        size = footprint.Offset + u64::from(footprint.Footprint.RowPitch) * u64::from(row_count);
        copies.push((mip.index, footprint));
        rows.push((row_count as usize, row_bytes as usize));
    }
    // Keep the diagnostic digest on the reference path. Tiny or linear
    // surfaces cost less to copy than to dispatch and synchronize.
    #[cfg(feature = "diagnostics")]
    let gpu = gpu && !crate::asked_for!("VICTORY_PHASE1_DIGEST");
    if gpu && size >= 64 * 1024 && size <= u64::from(u32::MAX)
        && copies.iter().all(|(_, f)| f.Footprint.Depth == 1)
        && mips.iter().any(|m| layout.detile_params(m.mip, m.slice).is_some_and(|p| !p.linear))
    {
        let raw = crate::gpudetile::table_layout(layout, (source.len() as u64).next_multiple_of(16));
        let levels = mips.iter().zip(&copies).zip(&rows).map(|((m, (_, fp)), &(n, _))| (m.mip, m.slice, fp, n as u32));
        if raw.bytes <= u64::from(u32::MAX) && raw.bytes <= size * 2
            && let Some(jobs) = crate::gpudetile::jobs_for(layout, levels, &raw)
            && jobs.iter().all(|j| j.groups.iter().all(|&n| (1..=65535).contains(&n)))
            && let Some(shader) = crate::gpudetile::detiler()
            && let Ok(mut staging) = pandora_engine_alloc::Staging::new(device, raw.bytes, 512)
        {
            let data = staging.bytes_mut();
            data[..source.len()].copy_from_slice(source);
            data[source.len()..raw.mask_at as usize].fill(0);
            // SAFETY: table_layout reserves the mask and tables immediately
            // after the snapshot, within this exclusive staging allocation.
            unsafe { crate::gpudetile::write_tables(layout, &raw, data.as_mut_ptr()) };
            let plan = pandora_engine_upload::DetilePlan { shader, jobs, bytes: size };
            return Ok(Upload { texture, staging, copies, detile: Some(Box::new(plan)) });
        }
        count(Meter::GpuFallback, 1);
    }
    let mut staging = pandora_engine_alloc::Staging::new(device, size, 512).map_err(|_| "upload heap")?;
    let stage_base = staging.offset();
    let output = staging.bytes_mut();
    #[cfg(feature = "diagnostics")]
    let started = std::time::Instant::now();
    for ((mip, (_, footprint)), (rows, _row_bytes)) in mips.iter().zip(&mut copies).zip(rows) {
        let start = footprint.Offset as usize;
        let pitch = footprint.Footprint.RowPitch as usize;
        let bytes = pitch * rows;
        layout.detile(source, mip.mip, mip.slice, &mut output[start..start + bytes], pitch, bytes)
            .map_err(|_error| {
                #[cfg(feature = "diagnostics")]
                tracing::debug!(target: "engine_texture_handoff", mip = mip.mip, slice = mip.slice,
                    pitch, bytes, ?_error, "texture detile failed");
                "texture detile"
            })?;
        #[cfg(feature = "diagnostics")]
        if crate::asked_for!("VICTORY_PHASE1_DIGEST") {
            let mut linear = blake3::Hasher::new();
            for row in output[start..start + bytes].chunks_exact(pitch) {
                linear.update(&row[.._row_bytes]);
            }
            tracing::debug!(backing = _content.backing, serial = _content.serial, mapping = _content.map,
                mip = mip.mip, slice = mip.slice, from = mip.start, to = mip.end,
                source = %blake3::hash(&source[mip.start..mip.end]), upload = %linear.finalize(),
                upload_bytes = rows * _row_bytes, "engine texture upload digest");
        }
        footprint.Offset += stage_base;
    }
    #[cfg(feature = "diagnostics")]
    count(Meter::CpuDetileNs, started.elapsed().as_nanos() as u64);
    count(Meter::CpuDetiles, 1);
    count(Meter::CpuLinearBytes, size);
    Ok(Upload { texture, staging, copies, detile: None })
}

impl Upload {
    pub(crate) fn settle_residency(&self) -> windows::core::Result<()> {
        self.texture.settle_engine_image()
    }

    pub(crate) fn record(&self, transfer: &ID3D12GraphicsCommandList) {
        debug_assert!(self.detile.is_none());
        self.record_from(transfer, self.staging.resource(), 0);
    }

    pub(crate) fn source_address(&self) -> u64 {
        // SAFETY: the upload owns this staging allocation until COPY retires.
        unsafe { self.staging.resource().GetGPUVirtualAddress() + self.staging.offset() }
    }

    pub(crate) fn record_from(&self, transfer: &ID3D12GraphicsCommandList, buffer: &ID3D12Resource, base: u64) {
        let texture = &self.texture.texture;
        // SAFETY: both resources outlive the fence. The placed image owns a
        // disjoint interval. Copies initialize every exposed subresource.
        unsafe {
            if self.texture.engine_placed() {
                gpu_barriers!(transfer, ResourceBarrier, &[D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 {
                        Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                            pResourceBefore: std::mem::ManuallyDrop::new(None),
                            pResourceAfter: std::mem::transmute_copy(texture),
                        }),
                    },
                }]);
            }
            // D3D12 records one region per subresource on this list. The
            // entire mip range shares a staging slice and a queue signal.
            for &(mip, mut footprint) in &self.copies {
                footprint.Offset += base;
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(buffer),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: mip },
                };
                gpu_command!(transfer, Copy, CopyTextureRegion(&to, 0, 0, 0, &from, None));
            }
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn waited() {
    count(Meter::Wait, 1);
    let frame = crate::frame::current();
    if diagnostics().waited_frame.replace(frame) == Some(frame) {
        count(Meter::LateWait, 1);
    }
}

#[repr(usize)]
enum RelMeter {
    Published, InitialFinished, AdoptedBatch, AdoptedLive, Reused, KeptHit,
    BeforePub, Unjoined, Untyped, Shape, BackingMismatch,
}

static REL_COUNTS: [std::sync::atomic::AtomicU64; RelMeter::BackingMismatch as usize + 1] =
    [const { std::sync::atomic::AtomicU64::new(0) }; RelMeter::BackingMismatch as usize + 1];

#[inline]
fn rel_count(meter: RelMeter, n: u64) {
    REL_COUNTS[meter as usize].fetch_add(n, Ordering::Relaxed);
}

pub(crate) fn release_line(frames: f64) {
    if !active() {
        return;
    }
    let [published, initial_finished, adopted_batch, adopted_live, reused, kept_hit,
        before_pub, unjoined, untyped, shape, backing_mismatch] =
        REL_COUNTS.each_ref().map(|c| c.swap(0, Ordering::Relaxed));
    if published + initial_finished + adopted_batch + adopted_live + reused + kept_hit
        + before_pub + unjoined + untyped + shape + backing_mismatch == 0
    {
        return;
    }
    tracing::info!(
        "engine textures per frame: {:.1} published ({initial_finished} initial_finished, {adopted_batch} adopted_batch, {adopted_live} adopted_live, {reused} reused, {kept_hit} kept_hit [{:.1} MB VRAM]), fallbacks: before_pub={before_pub} unjoined={unjoined} untyped={untyped} shape={shape} backing_mismatch={backing_mismatch}",
        published as f64 / frames,
        kept::current_bytes() as f64 / (1024.0 * 1024.0),
    );
}

#[allow(dead_code)]
enum Meter {
    Map, Status, StatusFailed, Null, Shape, Unjoined, Mips, Bytes, Wait, LateWait,
    OldViewMips, OldViewBytes, Match, Mismatch, OldMips, OldSourceBytes, OldBytes, OldMatch, OldMismatch, SampledEarly,
    OtherTexture, UntypedTexture, BeforePublication, ViewUnavailable, BackingMismatch, Reused, LegacyAfterPublication,
    Resident, SnapshotNs, CpuDetileNs, CpuDetiles, CpuLinearBytes, GpuDetiles, GpuLinearBytes, GpuFallback,
    KeptHit, KeptMiss, Remapped,
}

#[cfg(feature = "diagnostics")]
static COUNTS: [std::sync::atomic::AtomicU64; Meter::Remapped as usize + 1] =
    [const { std::sync::atomic::AtomicU64::new(0) }; Meter::Remapped as usize + 1];

#[inline]
fn count(meter: Meter, n: u64) {
    #[cfg(feature = "diagnostics")]
    COUNTS[meter as usize].fetch_add(n, Ordering::Relaxed);
    #[cfg(not(feature = "diagnostics"))]
    let _ = (meter, n);
}

pub(crate) fn recorded_detile(bytes: u64) {
    count(Meter::GpuDetiles, 1);
    count(Meter::GpuLinearBytes, bytes);
}

#[cfg(feature = "diagnostics")]
fn compare(view: View, words: [u32; 14], backing: usize, layout: &Layout,
           source_base: u32, mips: &[Subresource], bytes: u64) {
    let requested = view.first - source_base;
    let first = resource::read_from(layout, requested);
    let span = resource::placed_bytes_from(&words, requested).unwrap_or(0);
    let mut matched = 0;
    for mip in mips {
        matched += u64::from(mip.mip >= first && mip.end as u64 <= span);
    }
    count(Meter::OldViewMips, u64::from(u32::from(view.mips) - source_base - first) * u64::from(layout.slices));
    count(Meter::OldViewBytes, span);
    count(Meter::Match, matched);
    count(Meter::Mismatch, mips.len() as u64 - matched);
    tracing::debug!(object = view.object, backing, ?view.serials, tier_selector = view.tier_selector,
        mips = mips.len(), bytes,
        old_first = first + source_base, old_span = span, "engine texture publication");
}

#[cfg(feature = "diagnostics")]
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct LegacyKey {
    pub(crate) backing: usize,
    pub(crate) width: u64,
    pub(crate) height: u32,
    pub(crate) format: u32,
    pub(crate) mips: u16,
}

#[cfg(feature = "diagnostics")]
#[derive(Default)]
struct Diagnostic {
    objects: HashMap<u64, LegacyKey>,
    legacy: HashMap<LegacyKey, View>,
    published: HashMap<u64, u64>,
    slots: HashMap<u32, (u64, u64)>,
    early: HashMap<u64, u64>,
    waited_frame: Option<u64>,
}

#[cfg(feature = "diagnostics")]
fn diagnostics() -> std::sync::MutexGuard<'static, Diagnostic> {
    static DIAG: OnceLock<Mutex<Diagnostic>> = OnceLock::new();
    DIAG.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

#[cfg(feature = "diagnostics")]
pub(crate) fn recorded(handle: u64, desc: &crate::descriptor::View, slot: u32) {
    use crate::descriptor::View as Descriptor;
    if slot == 0 {
        return;
    }
    let Some(view) = VIEW.get().map(|scope| scope.view).filter(|v| v.handle == 0 || v.handle == handle) else { return };
    let mut d = diagnostics();
    if let Descriptor::Placed(false, resource, desc) = desc
        && matches!(desc[1], 4 | 5 | 9 | 10) && resource[7] >> 16 == u32::from(view.mips)
    {
        let key = LegacyKey {
            backing: crate::pandora_unified::cpu_address(u64::from(desc[10]) | u64::from(desc[11]) << 32) as usize,
            width: u64::from(resource[4]) | u64::from(resource[5]) << 32,
            height: resource[6], format: resource[8], mips: view.mips.into(),
        };
        if let Some(old) = d.objects.insert(view.object, key)
            && old != key && d.legacy.get(&old).is_some_and(|v| v.object == view.object)
        {
            d.legacy.remove(&old);
        }
        d.legacy.insert(key, view);
    }
    d.slots.insert(slot, (view.object, crate::frame::current()));
}

#[cfg(feature = "diagnostics")]
pub(crate) fn recycled_slot(slot: u32) {
    if active() {
        diagnostics().slots.remove(&slot);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn sampled(slot: u32, frame: u64) {
    if !active() {
        return;
    }
    let mut d = diagnostics();
    if let Some(&(object, written)) = d.slots.get(&slot)
        && written <= frame
        && d.published.get(&object).is_none_or(|&published| published > frame)
        && d.early.insert(object, frame) != Some(frame)
    {
        count(Meter::SampledEarly, 1);
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn legacy_upload(key: LegacyKey, first: u32, mips: u32, copies: u64, source: u64, bytes: u64) {
    let d = diagnostics();
    if let Some(view) = d.legacy.get(&key) {
        count(Meter::OldMips, copies);
        count(Meter::OldSourceBytes, source);
        count(Meter::OldBytes, bytes);
        let slices = copies / u64::from(mips.saturating_sub(first).max(1));
        let matched = u64::from(mips.min(u32::from(view.mips)).saturating_sub(first.max(view.first))) * slices;
        count(Meter::OldMatch, matched);
        count(Meter::OldMismatch, copies.saturating_sub(matched));
        if d.published.contains_key(&view.object) {
            count(Meter::LegacyAfterPublication, copies);
        }
    }
}

#[cfg(feature = "diagnostics")]
pub(crate) fn frame_line() {
    if active() {
        let [map_batches, status_ok, status_failed, nulls, unsupported, unjoined, engine_mips, engine_bytes,
            first_use_waits, extra_waits_same_frame, old_view_mips, old_view_bytes, matches, mismatches,
            old_upload_mips, old_upload_source_bytes, old_upload_copy_bytes, old_range_matches,
            old_range_mismatches, sampled_before_publish, other_texture, untyped_texture, before_publication,
            view_unavailable, backing_mismatch, reused, legacy_after_publication,
            resident_views, snapshot_ns, cpu_ns, cpu_textures, cpu_linear_bytes,
            gpu_textures, gpu_linear_bytes, gpu_fallback, kept_hits, kept_misses, retired_on_remap] =
            COUNTS.each_ref().map(|n| n.swap(0, Ordering::Relaxed));
        let (kept_saved_bytes, kept_evictions, kept_resident_bytes) = kept::take_stats();
        tracing::info!(frame = crate::frame::current(), snapshot_ns, cpu_ns, cpu_textures, cpu_linear_bytes,
            gpu_textures, gpu_linear_bytes, gpu_fallback, kept_hits, kept_misses, kept_saved_bytes,
            kept_evictions, kept_resident_bytes, "engine detile worker time and recorded uploads");
        tracing::info!(frame = crate::frame::current(), map_batches, status_ok, status_failed, nulls, unsupported,
            unjoined, engine_mips, engine_bytes, first_use_waits, old_view_mips, old_view_bytes,
            matches, mismatches, old_upload_mips, old_upload_source_bytes, old_upload_copy_bytes,
            old_range_matches, old_range_mismatches,
            sampled_before_publish, extra_waits_same_frame, resident_views, "engine textures");
        if retired_on_remap != 0 {
            tracing::info!(frame = crate::frame::current(), retired_on_remap,
                "engine texture descriptor retirement");
        }
        if unjoined + unsupported + other_texture + untyped_texture + before_publication
            + view_unavailable + backing_mismatch + reused + legacy_after_publication != 0
        {
            tracing::info!(frame = crate::frame::current(), other_texture, untyped_texture, before_publication,
                unsupported_shape = unsupported, unjoined, view_unavailable, backing_mismatch,
                reused, legacy_after_publication, "phase 1 texture coverage");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn generation(at: usize, map: u64) -> Arc<Generation> {
        Arc::new(Generation {
            words: [0; 14], content: Content { backing: at, map, serial: 0 },
            source: Source { span: at..at + PAGE, ranges: Box::new([at..at + PAGE]) },
            first: 0, end: 1, base: 0, slices: 0..1, host: None,
            upload_ticket: 0, initial: None,
            accepting_views: RwLock::new(true),
        })
    }

    #[test]
    fn remapping_retires_only_old_generations_overlapping_the_range() {
        let mut registry = Registry::default();
        registry.insert(10, generation(PAGE, 1));
        registry.insert(20, generation(2 * PAGE, 2));
        registry.insert(30, generation(3 * PAGE, 1));
        let retired = registry.remapped(PAGE, 3 * PAGE, 2);
        assert_eq!(retired.len(), 1);
        assert_eq!(retired[0].source.span.start, PAGE);
        assert!(!registry.objects.contains_key(&10));
        assert_eq!(registry.objects.len(), 2);
        assert!(registry.remapped(PAGE, 3 * PAGE, 2).is_empty());
    }

    #[test]
    fn owner_retirement_preserves_existing_views_and_stops_new_views() {
        let mut registry = Registry::default();
        let old = generation(PAGE, 1);
        let slot = old.clone();
        registry.insert(10, old);
        assert_eq!(slot.publish_view(|| {
            assert!(slot.accepting_views.try_write().is_err());
            7
        }), Some(7));
        let replacement = generation(PAGE, 2);
        let removed = registry.insert(10, replacement.clone()).unwrap();
        assert!(Arc::ptr_eq(&slot, &removed));
        assert_eq!(slot.publish_view(|| panic!("retired generation published a new view")), None::<()>);
        assert_eq!(replacement.publish_view(|| 8), Some(8));
        assert_eq!(slot.content.map, 1);
        retire_generation(removed);
    }

    #[test]
    fn pending_view_survives_the_engine_move_and_first_mapping() {
        let mut registry = Registry::default();
        let mut pending = generation(PAGE, 1);
        Arc::get_mut(&mut pending).unwrap().initial = Some(Initial {
            owner: resource::pending_engine_texture(&[0; 14]), slots: Mutex::default(), ready: OnceLock::new(),
        });
        pending.remember_initial_slot(9, 3, &crate::descriptor::View::Shader(0, None));
        registry.insert(10, pending.clone());
        let previously_selected = generation(2 * PAGE, 1);
        registry.insert(20, previously_selected.clone());

        assert!(registry.remapped(PAGE, 2 * PAGE, 2).is_empty());
        assert!(Arc::ptr_eq(&registry.transfer_initial(20, 10).unwrap(), &previously_selected));
        assert!(registry.remove(10).is_none());
        assert!(Arc::ptr_eq(&registry.objects[&20], &pending));
        assert_eq!(registry.spans[&PAGE], [20]);
        assert!(pending.publish_view(|| ()).is_some());
        assert!(previously_selected.publish_view(|| ()).is_none());
        assert_eq!(pending.initial.as_ref().unwrap().slots.lock().unwrap()[0].1, 3);
        assert_eq!(pending.upload_ticket(), 0);
    }

    #[test]
    fn first_storage_copy_resolves_the_initial_srv_without_allocating_early() {
        const CHILD: &str = "VICTORY_INITIAL_TEXTURE_TEST_CHILD";
        if std::env::var_os(CHILD).is_none() {
            let status = std::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "pandora_engine_tex::tests::first_storage_copy_resolves_the_initial_srv_without_allocating_early", "--nocapture"])
                .env(CHILD, "1")
                .env("VICTORY_D3D12_WARP", "1")
                .status().unwrap();
            assert!(status.success());
            return;
        }
        enable(true);
        let words = [3, 0, 0, 0, 8, 0, 8, 2 << 16 | 1, 28, 1, 0, 0, 0, 0];
        let layout = resource::engine_texture_layout(&words).unwrap();
        let bytes = vec![0x4c_u8; layout.size as usize];
        let backing = bytes.as_ptr() as usize;
        let view = View { object: 1, handle: 2, resource: 0,
            mips: 2, format: 28, first: 1, count: 1, tier_selector: 1,
            resident: None, serials: None, glyph_atlas: false, initial: true, live_view: false };
        let mut registry = Registry::default();
        let (initial, joined) = capture(&registry, view, words, backing, backing, None, None, 0..1).unwrap();
        assert!(initial.awaiting_storage());
        assert!(initial.host.is_none());
        let srv = [28, 4, 5768, 0, 1, 1, 0, 0, 0, 0];
        let pending = initial.shader_view(srv).unwrap();
        assert!(initial.resolved_srv(&pending).is_none());
        assert!(!joined);
        let rebuilt = View { initial: false, ..view };
        let (early, joined) = capture(&registry, rebuilt, words, backing, backing, Some(&initial), None, 0..1).unwrap();
        assert!(Arc::ptr_eq(&early, &initial));
        assert!(!joined);
        let ready = View { serials: Some((7, 7)), initial: false, ..view };
        registry.writes.insert(7, StorageStatus::Failed);
        assert!(matches!(capture(&registry, ready, words, backing, backing, Some(&initial), None, 0..1), Err("storage status")));
        let mut writes = Vec::new();
        written(backing, bytes.len(), &mut writes);
        registry.writes.insert(7, StorageStatus::Complete(writes.into_iter().map(|w| (w.start / PAGE, vec![w])).collect()));
        let (completed, joined) = capture(&registry, ready, words, backing, backing, Some(&initial), None, 0..1).unwrap();
        assert!(joined);
        assert_eq!(completed.base, 1);
        assert!(completed.upload_ticket() > 0);
        initial.set_initial_ready(completed.clone());
        let (resolved, image, ticket) = initial.resolved_srv(&pending).unwrap();
        assert!(Arc::ptr_eq(image, &completed.host.as_ref().unwrap().1));
        assert_eq!(ticket, completed.upload_ticket());
        let crate::descriptor::View::Shader(_, Some(resolved)) = resolved else { panic!("expected a sampled view") };
        assert_eq!(&resolved[4..6], &[0, 1]);
    }

    #[test]
    fn streaming_mip_selectors_match_the_publication_oracle() {
        assert_eq!(first_mip(15, 5), Some(4));
        assert_eq!(first_mip(2, 5), Some(2));
        assert_eq!(first_mip(0, 5), Some(0));
        assert_eq!(first_mip(5, 5), None);
        assert_eq!(first_mip(15, 0), None);
    }

    #[test]
    fn placed_cube_view_keeps_the_engine_absolute_mips() {
        let view = View { object: 1, handle: 2, resource: 0,
            mips: 8, format: 28, first: 2, count: 6, tier_selector: 2, resident: None, serials: None, glyph_atlas: false, initial: false, live_view: false };
        let mut words = [0; 14];
        words[4] = 32;
        words[6] = 32;
        words[7] = 6 << 16 | 6;
        words[8] = 28;
        let mut desc = [0; 10];
        desc[1] = 9;
        desc[5] = 6;
        let mut full = words;
        full[4] = 128;
        full[6] = 128;
        full[7] = 8 << 16 | 6;
        assert_eq!(normalize_view(view, &mut words, &mut desc, None), None);
        assert_eq!(normalize_view(view, &mut words, &mut desc, Some(full)), Some(2));
        assert_eq!([words[4], words[6], words[7]], [128, 128, 8 << 16 | 6]);
        assert_eq!([desc[4], desc[5]], [2, 6]);
        assert_eq!(normalize_view(view, &mut words, &mut desc, None), Some(0));
        assert_eq!(normalize_view(view, &mut words, &mut desc, Some(full)), Some(0));
        desc[5] = 5;
        assert_eq!(normalize_view(view, &mut words, &mut desc, Some(full)), None);
    }

    #[test]
    fn rebased_cube_publication_reads_the_selected_face_stride() {
        let full = [3, 0, 0, 0, 128, 0, 128, 8 << 16 | 6, 28, 1, 0, 0, 0, 0];
        let mut selected = full;
        selected[4] = 32;
        selected[6] = 32;
        selected[7] = 6 << 16 | 6;
        let layout = resource::engine_texture_layout(&selected).expect("selected layout");
        let backing = PAGE * 32;
        let view = View { object: 1, handle: 2, resource: 0,
            mips: 8, format: 28, first: 2, count: 6, tier_selector: 2,
            resident: Some(Resident { backing: backing as u64, bytes: layout.size, decoded_layout: None }),
            serials: None, glyph_atlas: false, initial: false, live_view: false };
        let r = Registry::default();
        assert!(matches!(capture(&r, view, full, backing, backing, None, None, 0..6), Err("resident span")));
        let (image, _) = capture(&r, view, full, backing, backing, None, Some(selected), 0..6)
            .expect("the selected backing contains all six faces");
        let (_, last_face_end) = source(&layout, 0, 5).expect("selected face");
        assert_eq!(image.source.span.end, backing + last_face_end);
        assert_eq!(image.words, full);
        assert_eq!((image.base, image.first, image.end), (2, 2, 8));
    }

    #[test]
    fn a_reused_suffix_leaves_the_storage_receipt_for_the_wider_view() {
        let words = [3, 0, 0, 0, 512, 0, 512, 2 << 16 | 1, 28, 1, 0, 0, 0, 0];
        let layout = resource::engine_texture_layout(&words).expect("synthetic texture layout");
        let backing = 64 * PAGE;
        let (top, top_end) = source(&layout, 0, 0).unwrap();
        let (suffix_start, suffix_end) = source(&layout, 1, 0).unwrap();
        assert!(top >= suffix_end || top_end <= suffix_start);
        let suffix = backing + suffix_start..backing + suffix_end;
        let old = Arc::new(Generation {
            words, first: 1, end: 2, base: 1,
            source: Source { span: suffix.clone(), ranges: Box::new([suffix]) },
            ..Arc::try_unwrap(generation(backing, 0)).ok().unwrap()
        });
        let at = backing + top;
        let mut r = Registry::default();
        r.writes.insert(7, StorageStatus::Complete(BTreeMap::from([
            (at / PAGE, vec![Write { start: at, end: at + 1, map: 0 }]),
        ])));
        let view = View { object: 1, handle: 2, resource: 0,
            mips: 2, format: 28, first: 1, count: 1, tier_selector: 1,
            resident: None, serials: Some((7, 7)), glyph_atlas: false, initial: false, live_view: false };
        let (suffix, joined) = capture(&r, view, words, backing, backing, Some(&old), None, 0..1).unwrap();
        assert!(Arc::ptr_eq(&suffix, &old));
        assert!(!joined);

        let wider = View { first: 0, count: 2, tier_selector: 0, ..view };
        let (whole, joined) = capture(&r, wider, words, backing, backing, Some(&old), None, 0..1).unwrap();
        assert!(joined);
        assert_eq!((whole.first, whole.end, whole.content.serial), (0, 2, 7));
    }

    #[test]
    fn a_storage_write_between_selected_subresources_cannot_publish_them() {
        let backing = PAGE;
        let mut r = Registry::default();
        r.writes.insert(7, StorageStatus::Complete(BTreeMap::from([
            (2, vec![Write { start: 2 * PAGE, end: 3 * PAGE, map: 0 }]),
        ])));
        let ranges = Box::new([PAGE..PAGE + 200, 3 * PAGE..3 * PAGE + 200]);
        let mut image = generation(backing, 0);
        Arc::get_mut(&mut image).unwrap().source = Source { span: PAGE..3 * PAGE + 200, ranges };
        let maps = Maps::default();
        assert!(publication(&r, &maps, backing, &image.source, Some((7, 7))).unwrap().is_none());

        r.insert(1, image.clone());
        assert!(r.remapped(2 * PAGE, 3 * PAGE, 1).is_empty());
        assert!(image.publish_view(|| ()).is_some());
        assert_eq!(r.remapped(3 * PAGE, 4 * PAGE, 2).len(), 1);
        assert!(image.publish_view(|| ()).is_none());
    }

    #[test]
    fn a_placed_array_view_captures_the_selected_slice_without_its_neighbours() {
        let words = [3, 0, 0, 0, 128, 0, 128, 1 << 16 | 3, 28, 1, 0, 0, 0, 0];
        let layout = resource::engine_texture_layout(&words).expect("array layout");
        let backing = 64 * PAGE;
        let mut desc = [0; 10];
        desc[1] = 5;
        desc[6] = 1;
        desc[7] = u32::MAX;
        assert_eq!(selected_slices(&desc, layout.slices), Some(1..3));
        desc[7] = 1;
        let slices = selected_slices(&desc, layout.slices).expect("selected array slice");
        let (start, end) = source(&layout, 0, 1).expect("selected slice footprint");
        let view = View { object: 1, handle: 2, resource: 0,
            mips: 1, format: 28, first: 0, count: 1, tier_selector: 0,
            resident: Some(Resident { backing: backing as u64, bytes: end as u64, decoded_layout: None }),
            serials: None, glyph_atlas: false, initial: false, live_view: false };
        let r = Registry::default();
        assert!(matches!(capture(&r, view, words, backing, backing, None, None, 0..3), Err("resident span")));
        let (image, _) = capture(&r, view, words, backing, backing, None, None, slices).unwrap();
        assert_eq!(image.slices, 1..2);
        assert_eq!(image.source.span, backing + start..backing + end);
        let without_receipt = View { resident: None, ..view };
        assert!(matches!(capture(&r, without_receipt, words, backing, backing, Some(&image), None, 0..1), Err("storage span")));
    }

    #[test]
    fn decoder_plane_copy_uses_the_engine_pitch_and_keeps_host_row_padding() {
        let source = [11_u8, 12, 0, 0, 21, 22, 0, 0];
        let mut staging = [99_u8; 12];
        let at = source.as_ptr() as usize;
        let copied = copy_plane_rows(&mut staging, 6, 2, at, 4, |row, dst| {
            let offset = row as usize - at;
            dst.copy_from_slice(&source[offset..offset + dst.len()]);
            true
        });
        assert!(copied);
        assert_eq!(staging, [11, 12, 99, 99, 99, 99, 21, 22, 99, 99, 99, 99]);
    }

    #[test]
    fn glyph_plane_requires_the_declared_view_and_its_exact_mapping() {
        use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_A8_UNORM;
        let mut words = [3, 0, 0, 0, 13, 0, 7, 0x1_0001, DXGI_FORMAT_A8_UNORM.0 as u32, 1, 0, 0, 0, 0];
        let desc = [words[8], 4, 5768, 0, 0, 1, 0, 0, 0, 0];
        let mut plane = GlyphPlane { handle: 0, address: (4 * PAGE) as u64, pitch: 32, width: 13, height: 7 };

        assert!(glyph_atlas_view(&desc, &words));
        assert_eq!(plane.pitch_for(&words, plane.address), Some(32));
        assert_eq!(plane.pitch_for(&words, plane.address + PAGE as u64), None);
        words[6] += 1;
        assert_eq!(plane.pitch_for(&words, plane.address), None);
        words[6] -= 1;
        plane.pitch = 12;
        assert_eq!(plane.pitch_for(&words, plane.address), None);
        words[7] += 1;
        assert!(!glyph_atlas_view(&desc, &words));
    }

    #[test]
    fn an_initial_view_requires_the_synchronous_writers_layout() {
        let words = [3, 0, 0, 0, 128, 0, 128, 1 << 16 | 1, 28, 1, 0, 0, 0, 0];
        let layout = resource::engine_texture_layout(&words).expect("texture layout");
        let backing = 64 * PAGE;
        let decoded = Resident { backing: backing as u64, bytes: layout.size, decoded_layout: Some(layout.desc) };
        let view = View { object: 1, handle: 2, resource: 0,
            mips: 1, format: 28, first: 0, count: 1, tier_selector: 0,
            resident: Some(decoded), serials: None, glyph_atlas: false, initial: false, live_view: false };
        let r = Registry::default();
        assert!(capture(&r, view, words, backing, backing, None, None, 0..1).is_ok());
        let different = Resident {
            decoded_layout: Some(victory_formats::texture::Desc { width: 127, ..layout.desc }),
            ..decoded
        };
        let wrong_view = View { resident: Some(different), ..view };
        assert!(matches!(capture(&r, wrong_view, words, backing, backing, None, None, 0..1), Err("resident span")));
    }

    #[test]
    fn initial_view_preserves_a_bounded_mip_range() {
        let view = View { object: 1, handle: 0, resource: 0,
            mips: 8, format: 28, first: 2, count: 3, tier_selector: 2, resident: None, serials: None, glyph_atlas: false, initial: false, live_view: false };
        let mut words = [0; 14];
        words[4] = 128;
        words[6] = 128;
        words[7] = 8 << 16 | 1;
        words[8] = 28;
        let mut desc = [0; 10];
        desc[1] = 4;
        desc[4] = 2;
        desc[5] = 3;
        assert_eq!(normalize_view(view, &mut words, &mut desc, None), Some(0));
        desc[5] = 6;
        assert_eq!(normalize_view(view, &mut words, &mut desc, None), None);
    }

    #[test]
    fn failed_storage_status_cannot_qualify_a_publication() {
        let mut r = Registry::default();
        r.writes.insert(7, StorageStatus::Failed);
        r.writes.insert(8, StorageStatus::Complete(BTreeMap::from([(1, vec![Write { start: PAGE, end: PAGE + 200, map: 0 }])])));
        let maps = Maps::default();
        let source = generation(PAGE, 0);
        assert!(publication(&r, &maps, PAGE, &source.source, Some((7, 8))).is_err());
        assert_eq!(publication(&r, &maps, PAGE, &source.source, Some((8, 8))).unwrap().unwrap().serial, 8);
    }

    #[test]
    fn snapshot_source_copies_unordered_overlaps_and_zeros_only_gaps_from_reused_storage() {
        let words = [3, 0, 0, 0, 16, 0, 16, 3 << 16 | 1, 28, 1, 0, 0, 0, 0];
        let layout = resource::engine_texture_layout(&words).unwrap();
        let size = layout.size as usize;
        let offset = 13;
        let selected: Vec<_> = (0..size + offset).map(|i| (i % 251 + 1) as u8).collect();
        let address = selected[offset..].as_ptr() as usize;
        let range = |mip, start, end| Subresource { mip, index: mip, slice: 0, start, end };
        let mut mips = vec![range(2, 64, 84), range(0, 7, 19), range(1, 12, 24),
            range(2, 68, 72), range(1, 24, 31), range(0, 64, 84)];
        let mut expected = vec![0; size];
        for mip in &mips {
            expected[mip.start..mip.end].copy_from_slice(&selected[offset + mip.start..offset + mip.end]);
        }
        for extra in [0, 20] {
            // Exercise both inline scratch and the spill path for arrays.
            mips.extend((0..extra).map(|_| range(1, 7, 19)));
            SnapshotBuf::take(size).bytes.fill(0xff);
            let snapshot = snapshot_source(&layout, address, &mips).unwrap();
            assert_eq!(snapshot.as_slice(), expected.as_slice());
        }
    }

    #[test]
    fn snapshot_source_rejects_invalid_extents_and_address_overflow() {
        let words = [3, 0, 0, 0, 16, 0, 16, 1 << 16 | 1, 28, 1, 0, 0, 0, 0];
        let layout = resource::engine_texture_layout(&words).unwrap();
        assert!(snapshot_source(&layout, 0, &[]).is_err());
        for (start, end) in [(8, 7), (0, layout.size as usize + 1), (4, 8)] {
            let mip = Subresource { mip: 0, index: 0, slice: 0, start, end };
            assert!(snapshot_source(&layout, usize::MAX, &[mip]).is_err());
        }
    }

    #[test]
    fn compute_detile_and_copy_share_a_ticket_and_preserve_every_mip() {
        use windows::core::Interface;
        let Some(host) = host::host() else { return };
        let mut uploads = pandora_engine_upload::Uploads::new();
        let mut expected = Vec::new();
        let mut owners = Vec::new();
        let mut ticket = 0;
        // The second image starts at a nonzero linear slab offset. The
        // formats use different row counts and the second mip is smaller.
        for (format, side) in [(28, 256), (98, 512)] {
            let words = [3, 0, 0, 0, side, 0, side, 2 << 16 | 1, format, 1, 0, 2, 0, 0];
            let layout = resource::engine_texture_layout(&words).unwrap();
            let (owner, texture) = resource::make_engine_texture(&words, 0).unwrap();
            owners.push(owner);
            let bytes: Vec<_> = (0..layout.size).map(|i| (i ^ (i >> 7) ^ (i >> 13)) as u8).collect();
            let content = Content { backing: bytes.as_ptr() as usize, map: 0, serial: 1 };
            let mips: Vec<_> = (0..2).map(|mip| {
                let (start, end) = source(&layout, mip, 0).unwrap();
                Subresource { index: mip, mip, slice: 0, start, end }
            }).collect();
            let upload = prepare_from_snapshot(&layout, &content, texture.clone(), &mips, &bytes, true).unwrap();
            assert!(upload.detile.is_some(), "expected a tiled GPU upload");
            upload.settle_residency().unwrap();
            for &(mip, mut fp) in &upload.copies {
                fp.Offset = 0;
                let pitch = fp.Footprint.RowPitch as usize;
                let rows = if format == 98 { fp.Footprint.Height.div_ceil(4) } else { fp.Footprint.Height };
                let size = pitch * rows as usize;
                let mut reference = vec![0; size];
                layout.detile(&bytes, mip, 0, &mut reference, pitch, size).unwrap();
                expected.push((texture.clone(), mip, fp, reference));
            }
            ticket = uploads.record_texture(&host.device, upload).unwrap();
        }
        assert_eq!(ticket, 2);
        // SAFETY: this private queue waits on the consumer ticket. The
        // uploads, images and readback allocations outlive its completion.
        unsafe {
            let device = &host.device;
            let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default()).unwrap();
            uploads.send(device, &queue, ticket).unwrap();
            let kind = D3D12_COMMAND_LIST_TYPE_DIRECT;
            let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(kind).unwrap();
            let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, kind, &allocator, None).unwrap();
            let mut outputs = Vec::new();
            for (texture, mip, footprint, reference) in expected {
                let back = host.read_back_buffer(reference.len() as u64).unwrap();
                let from = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&texture.texture),
                    Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: mip },
                };
                let to = D3D12_TEXTURE_COPY_LOCATION {
                    pResource: std::mem::transmute_copy(&back),
                    Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                    Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint },
                };
                list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                outputs.push((back, reference));
            }
            list.Close().unwrap();
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
            queue.Signal(&fence, 1).unwrap();
            fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
            assert_eq!(fence.GetCompletedValue(), 1);
            for (back, reference) in outputs {
                let mut ptr = std::ptr::null_mut();
                back.Map(0, None, Some(&mut ptr)).unwrap();
                let got = std::slice::from_raw_parts(ptr.cast::<u8>(), reference.len());
                let mismatch = got.iter().zip(&reference).position(|(a, b)| a != b);
                back.Unmap(0, None);
                assert_eq!(mismatch, None, "first differing detiled byte");
            }
        }
    }

    #[test]
    fn texture_snapshot_uses_the_selected_backing_address() {
        if host::host().is_none() {
            return;
        }
        let words = [3, 0, 0, 0, 4, 0, 4, 1 << 16 | 1, 28, 1, 0, 0, 0, 0];
        let layout = resource::engine_texture_layout(&words).expect("synthetic texture layout");
        let (_owner, texture) = resource::make_engine_texture(&words, 0).expect("synthetic texture");
        let (start, end) = source(&layout, 0, 0).expect("synthetic mip footprint");
        let canonical = vec![0xa5u8; layout.size as usize];
        let selected = vec![0x4cu8; layout.size as usize];
        let content = Content { backing: canonical.as_ptr() as usize, map: 0, serial: 1 };
        let mip = Subresource { index: 0, mip: 0, slice: 0, start, end };
        let mut upload = prepare(&layout, &content, selected.as_ptr() as usize, texture, &[mip])
            .expect("snapshot the selected address");
        assert_eq!(&upload.staging.bytes_mut()[..16], &[0x4c; 16]);
    }

    #[test]
    fn a_remap_cancels_the_publication() {
        let mut r = Registry::default();
        let mut maps = Maps::default();
        r.writes.insert(7, StorageStatus::Complete(BTreeMap::from([(1, vec![Write { start: PAGE, end: PAGE + 200, map: 0 }])])));
        let source = generation(PAGE, 0);
        let stamp = publication(&r, &maps, PAGE, &source.source, Some((7, 7))).unwrap().unwrap();
        assert_eq!(stamp.serial, 7);
        maps.remap_for_test(PAGE, PAGE + 200);
        assert!(publication(&r, &maps, PAGE, &source.source, Some((7, 7))).unwrap().is_none());
    }

    #[test]
    fn one_storage_publication_qualifies_the_visible_range_with_padding() {
        let mut r = Registry::default();
        let maps = Maps::default();
        r.writes.insert(3, StorageStatus::Complete(BTreeMap::from([(1, vec![Write { start: PAGE + 100, end: PAGE + 200, map: 0 }])])));
        let source = Source { span: PAGE..PAGE + 500, ranges: Box::new([PAGE..PAGE + 500]) };
        let stamp = publication(&r, &maps, PAGE, &source, Some((2, 3))).unwrap().unwrap();
        assert_eq!(stamp.serial, 3);
        let adjacent = Source { span: PAGE + 200..PAGE + 500, ranges: Box::new([PAGE + 200..PAGE + 500]) };
        assert!(publication(&r, &maps, PAGE, &adjacent, Some((2, 3))).unwrap().is_none());
        assert!(publication(&r, &maps, PAGE, &source, Some((4, 5))).unwrap().is_none());
    }

    #[test]
    fn clamped_initial_srv_resolves_narrower_or_disjoint_ready_tier() {
        let words = [3, 0, 0, 0, 128, 0, 128, 8 << 16 | 1, 28, 1, 0, 0, 0, 0];
        let ready = Arc::new(Generation {
            words,
            content: Content { backing: 4 * PAGE, map: 0, serial: 5 },
            source: Source { span: 4 * PAGE..5 * PAGE, ranges: Box::new([4 * PAGE..5 * PAGE]) },
            first: 3, end: 8, slices: 0..1, base: 3,
            host: None, upload_ticket: 9,
            initial: Some(Initial {
                owner: resource::pending_engine_texture(&words),
                slots: Mutex::default(),
                ready: OnceLock::new(),
            }),
            accepting_views: RwLock::new(true),
        });
        // Wider initial request [0..8) clamps to [3..8) -> local [0..5).
        let wide = [28, 4, 5768, 0, 0, 8, 0, 0, 0, 0];
        let crate::descriptor::View::Shader(_, Some(clamped)) = ready.shader_view_clamped(wide).unwrap() else {
            panic!("expected clamped view");
        };
        assert_eq!(&clamped[4..6], &[0, 5]);
        // Disjoint initial request [0..2) falls back to ready [3..8) -> local [0..5).
        let disjoint = [28, 4, 5768, 0, 0, 2, 0, 0, 0, 0];
        let crate::descriptor::View::Shader(_, Some(fallback)) = ready.shader_view_clamped(disjoint).unwrap() else {
            panic!("expected fallback view");
        };
        assert_eq!(&fallback[4..6], &[0, 5]);
        // Same shape ignores alignment word differences.
        let mut alt = words;
        alt[2] = 65536;
        assert!(same_shape(&words, &alt));
        alt[8] = 29;
        assert!(!same_shape(&words, &alt));
    }
}
