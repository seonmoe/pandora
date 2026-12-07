//! Feed the native heap from the verified title publication points. A record
//! captures its engine image or geometry suballocation and
//! COPY ticket together. Placed buffers keep the host allocation they name.

use super::{BufferKind, BufferWindow, CHUNK_SLOTS, IDENTITY_SLOTS, NativeHeap, NullKind, NullTemplates, SAMPLER_IDENTITY, SlotView, ViewDesc, generation};
use crate::descriptor::{self, View, host::BufferOwner};
use crate::pandora_native_rec::{ResourceId, Subs, TrackedResource};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicPtr, AtomicU8, AtomicU64, AtomicUsize, Ordering::{AcqRel, Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Arc, Mutex, OnceLock, RwLock, Weak};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

pub(crate) const TITLE_VIEW_BYTES: u64 = 0x130000 * 32;
#[cfg(feature = "diagnostics")]
pub(crate) const PERSISTENT_TABLE_OFFSET: u64 = 0x50000 * 32;
pub(crate) const IDENTITY_BYTES: u64 = IDENTITY_SLOTS as u64 * 32;
// Only sampler writes can rotate a shader-visible heap now. The title's two
// table parities and eight deferred-free buckets bound sampler retirement.
const SAMPLER_VERSIONS: usize = 2 * 8;
static BASE: AtomicU64 = AtomicU64::new(0);
static ATTACHMENT: AtomicU64 = AtomicU64::new(0);

const CHUNK_BYTES: u64 = CHUNK_SLOTS as u64 * 32;
type Captures = crate::draw::Few<Option<Arc<Capture>>, 4>;

/// Recorded slots keep the selected generation and its range. The engine
/// object address is useful in the producer audit, at selection time.
pub(super) type CapturedSlot = Option<CapturedView>;

pub(super) struct DescriptorGeneration {
    pub(super) key: u64,
    pub(super) revision: u64,
    pub(super) view: SlotView,
    persistent: Option<Arc<super::heap::PersistentView>>,
    cpu_template: Option<super::heap::CpuTemplate>,
    kind: Kind,
    pub(super) window_bytes: u64,
}

#[derive(Clone)]
pub(super) struct CapturedView {
    generation: Arc<DescriptorGeneration>,
    range: super::MetaRecord,
    pub(super) window_view: Option<Arc<super::heap::PersistentView>>,
}

/// One entry of a transient [`Capture`]. Buffer-window views already own their
/// materialized shader-visible [`PersistentView`], so release builds store it
/// directly without cloning/dropping the shared `Arc<DescriptorGeneration>`.
#[derive(Clone)]
pub(super) enum CaptureEntry {
    Empty,
    #[cfg(not(feature = "diagnostics"))]
    Window {
        view: Arc<super::heap::PersistentView>,
        copy_ticket: u64,
    },
    Exact(CapturedView),
}

impl CaptureEntry {
    pub(super) fn from_slot(slot: CapturedSlot) -> Self {
        match slot {
            Some(view) => Self::Exact(view),
            None => Self::Empty,
        }
    }

    pub(super) fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    pub(super) fn copy_ticket(&self) -> u64 {
        match self {
            Self::Empty => 0,
            #[cfg(not(feature = "diagnostics"))]
            Self::Window { copy_ticket, .. } => *copy_ticket,
            Self::Exact(view) => view.view().copy_ticket,
        }
    }

    pub(super) fn persistent(&self) -> Option<&Arc<super::heap::PersistentView>> {
        match self {
            Self::Empty => None,
            #[cfg(not(feature = "diagnostics"))]
            Self::Window { view, .. } => Some(view),
            Self::Exact(view) => view.persistent(),
        }
    }

    pub(super) fn view(&self) -> Option<&SlotView> {
        match self {
            Self::Exact(view) => Some(view.view()),
            _ => None,
        }
    }

    pub(super) fn as_captured(&self) -> Option<&CapturedView> {
        match self {
            Self::Exact(view) => Some(view),
            _ => None,
        }
    }

    pub(super) fn is_texture_or_empty(&self) -> bool {
        match self {
            Self::Empty => true,
            #[cfg(not(feature = "diagnostics"))]
            Self::Window { .. } => false,
            Self::Exact(view) => matches!(view.generation.kind, Kind::EngineTexture | Kind::Texture),
        }
    }
}

/// Device view creation publishes these fields before its console-facing
/// serialization. An engine object names the producer through its handle.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct ViewInput {
    pub(super) key: u64,
    pub(crate) slot: u32,
    pub(super) range: super::MetaRecord,
}

impl ViewInput {
    pub(crate) fn new(key: u64, slot: u32, range: super::MetaRecord) -> Self {
        Self { key, slot, range }
    }

    pub(crate) fn title_words(self) -> [u32; 5] {
        let [bias, address_low, last, stride_high] = self.range.words();
        [self.slot, bias, address_low, last, stride_high]
    }

    #[cfg(test)]
    pub(super) fn window_revision(self) -> u64 {
        generation::read().window_revision(self.slot)
    }

    pub(super) fn select(self, index: &generation::Read) -> CapturedSlot {
        if self.slot == 0 {
            return None;
        }
        self.select_generation(index.get(self.slot)?)
    }

    pub(super) fn select_generation(self, generation: Arc<DescriptorGeneration>) -> CapturedSlot {
        let range = if generation.window_bytes != 0 {
            let last = self.range.last;
            if last == u32::MAX || u64::from(self.range.bias) + u64::from(last) >= generation.window_bytes {
                return None;
            }
            self.range
        } else {
            if generation.key != self.key {
                return None;
            }
            super::MetaRecord::NONE
        };
        Some(CapturedView { generation, range, window_view: None })
    }
}

impl CapturedView {
    pub(super) fn window_revision(&self) -> u64 {
        self.generation.window_revision()
    }

    pub(super) fn view(&self) -> &SlotView {
        &self.generation.view
    }

    pub(super) fn persistent(&self) -> Option<&Arc<super::heap::PersistentView>> {
        if self.generation.window_bytes == 0 { self.generation.persistent.as_ref() } else { self.window_view.as_ref() }
    }

    pub(super) fn prepare_window(&self) -> Option<Arc<super::heap::PersistentView>> {
        let heap = title_heap()?;
        if let Some(template) = self.generation.cpu_template.as_ref() {
            heap.persistent_view_from_template(template, self.view(), self.metadata())
        } else {
            heap.persistent_view(self.view(), self.metadata())
        }
    }

    pub(super) fn metadata(&self) -> (super::MetaRecord, u32, u64) {
        let view = self.view();
        if self.generation.window_bytes == 0 {
            (view.gpu_meta(), view.stride_word, view.address)
        } else {
            let mut range = self.range;
            let stride = range.stride() | range.stride_high & 0xC000_0000;
            range.stride_high &= 0x3FFF_FFFF;
            (range, stride, range.address())
        }
    }

    pub(super) fn for_directory(&self) -> SlotView {
        let mut view = self.view().clone();
        if self.generation.window_bytes != 0 {
            (view.meta, view.stride_word, view.address) = self.metadata();
        }
        view
    }
}

impl DescriptorGeneration {
    pub(super) fn window_revision(&self) -> u64 {
        if self.window_bytes != 0 { self.revision } else { 0 }
    }
}

fn view_key(index: u32, generation: u32) -> u64 {
    u64::from(index) | u64::from(generation) << 32
}

#[cfg(any(test, feature = "diagnostics"))]
fn select_view(index: &generation::Read, record: [u32; 8]) -> CapturedSlot {
    let [tag, view, title_generation, slot, bias, address_low, last, stride_high] = record;
    if tag != descriptor::VIEW_TAG || slot == 0 {
        return None;
    }
    ViewInput::new(view_key(view, title_generation), slot, super::MetaRecord { bias, address_low, last, stride_high })
        .select(index)
}

pub(crate) fn host_slot_changed(slot: u32) -> u64 {
    if live() { generation::change(slot) } else { 0 }
}

fn prepare_view(revision: u64, key: u64, view: SlotView, kind: Kind, window_bytes: u64) -> DescriptorGeneration {
    #[cfg(feature = "diagnostics")]
    let mut mark = crate::copystat::stage_mark();
    // Exact views get one shader-visible slot per generation. A shared buffer
    // window gets one CPU-only template descriptor per generation and copies
    // it with `CopyDescriptorsSimple` when each typed byte range is produced.
    let (persistent, cpu_template) = if window_bytes == 0 {
        (title_heap().and_then(|heap| heap.persistent_view(&view, (view.gpu_meta(), view.stride_word, view.address))), None)
    } else {
        (None, title_heap().and_then(|heap| heap.cpu_template(&view)))
    };
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("native.producer_descriptor", &mut mark);
    DescriptorGeneration { key, revision, view, kind, persistent, cpu_template, window_bytes }
}

fn prepare_host_view(view: &View, key: u64, slot: u32, revision: u64) -> Option<DescriptorGeneration> {
    let mut pins = TitlePins::default();
    let words = [key as u32, (key >> 32) as u32];
    if let View::Shader(resource, _) | View::Unordered(resource, _, _) = *view && resource != 0 {
        let pin = descriptor::with_view_at(words[0], words[1], |_| {
            // SAFETY: the title registry prevents resource destruction
            // while a live view is under its read lock.
            unsafe { crate::resource::hold_view_resource(resource as crate::object::This) }
        }).flatten()?;
        pins.textures.push(pin);
    }
    let (mut view, kind) = convert(view, words, slot, 0, &mut pins)?;
    if matches!(kind, Kind::EngineTexture | Kind::Texture) {
        view.meta.bias = slot;
    }
    Some(prepare_view(revision, key, view, kind, 0))
}

/// Exact views are named by the title generation as well as by the host
/// slot. Resolve them at creation, including views first written to staging.
pub(crate) fn host_view(view: &View, key: u64, slot: u32, revision: u64) {
    if live() && let Some(view) = prepare_host_view(view, key, slot, revision) {
        generation::publish(slot, view);
    }
}

fn prepare_engine_view(
    view: &View, key: u64, slot: u32, revision: u64, engine: &crate::pandora_engine_tex::Generation,
) -> Option<DescriptorGeneration> {
    let mut view = engine_slot(view, engine)?;
    view.meta.bias = slot;
    Some(prepare_view(revision, key, view, Kind::EngineTexture, 0))
}

fn engine_slot(view: &View, engine: &crate::pandora_engine_tex::Generation) -> Option<SlotView> {
    if let Some((view, image, ticket)) = engine.resolved_srv(view) {
        return Some(texture(&view, image)?.after_copy(ticket));
    }
    let mut slot = SlotView::null(NullKind::SrvTexture2D);
    slot.desc = ViewDesc::Srv(descriptor::host::initial_texture_srv(view)?);
    Some(slot)
}

pub(crate) fn engine_view(view: &View, key: u64, slot: u32, revision: u64, engine: &crate::pandora_engine_tex::Generation) {
    if live() && let Some(view) = prepare_engine_view(view, key, slot, revision, engine) {
        generation::publish(slot, view);
    }
}

pub(crate) struct ViewUpdate {
    key: u64,
    slot: u32,
    view: DescriptorGeneration,
}

pub(crate) fn replace_host_view(view: &View, key: u64, slot: u32) -> Option<ViewUpdate> {
    if !live() {
        return None;
    }
    let revision = generation::reserve(slot);
    Some(ViewUpdate { key, slot, view: prepare_host_view(view, key, slot, revision)? })
}

pub(crate) fn complete_engine_view(
    view: &View, key: u64, slot: u32, engine: &crate::pandora_engine_tex::Generation,
) -> Option<ViewUpdate> {
    let revision = generation::reserve(slot);
    Some(ViewUpdate { key, slot, view: prepare_engine_view(view, key, slot, revision, engine)? })
}

/// The legacy window already contains every dynamic byte range selected
/// from it. Its owner is obtained at the resource producer and carried
/// directly into the descriptor generation.
pub(crate) fn buffer_window(
    slot: u32, revision: u64, buffer: &ID3D12Resource, owner: Arc<dyn Send + Sync>,
    window: descriptor::host::BufferWindow, ticket: u64,
) {
    if !live() {
        return;
    }
    let (backing, width, _) = buffer_backing(Arc::as_ptr(&owner).cast::<()>() as usize, || {
        TrackedResource::buffer(ResourceId::next(), 1, buffer.clone()).retain_owner(owner)
    });
    let (kind, element) = if window.raw {
        (BufferKind::Raw, 4)
    } else if let Some((element, _)) = crate::resource::element(window.format) {
        (BufferKind::Typed { format: DXGI_FORMAT(window.format as i32), element: element as u32, integer: false, signed: false }, element)
    } else {
        return;
    };
    let bytes = u64::from(window.count) * element;
    let range = BufferWindow { offset: window.offset, bytes, backing_bytes: width, address: 0, stride: 0, kind };
    if let Ok(view) = SlotView::buffer(&backing, &range, window.unordered) {
        let kind = if ticket != 0 { Kind::Geometry } else { Kind::Shared };
        generation::publish(slot, prepare_view(revision, 0, view.after_copy(ticket), kind, bytes));
    }
}

#[cfg(feature = "diagnostics")]
static CAPTURE_SLOT_BYTES: AtomicUsize = AtomicUsize::new(0);
#[cfg(feature = "diagnostics")]
static LIVE_CAPTURES: AtomicUsize = AtomicUsize::new(0);

/// Materialize a shader-visible slot for a dynamic buffer-window slice inside
/// the caller's reader epoch, without cloning/dropping `Arc<DescriptorGeneration>`
/// or issuing `CreateShaderResourceView` when the generation holds a CPU template.
pub(super) fn prepare_window_in_epoch(
    window: u64, input: ViewInput, read: &generation::Read,
) -> Option<Arc<super::heap::PersistentView>> {
    if input.slot == 0 {
        return None;
    }
    let heap = title_heap()?;
    read.with_slot(input.slot, |generation| {
        if generation.window_revision() != window || generation.window_bytes == 0 {
            return None;
        }
        let last = input.range.last;
        if last == u32::MAX || u64::from(input.range.bias) + u64::from(last) >= generation.window_bytes {
            return None;
        }
        let mut range = input.range;
        let stride = range.stride() | range.stride_high & 0xC000_0000;
        range.stride_high &= 0x3FFF_FFFF;
        let metadata = (range, stride, range.address());
        if let Some(template) = generation.cpu_template.as_ref() {
            heap.persistent_view_from_template(template, &generation.view, metadata)
        } else {
            heap.persistent_view(&generation.view, metadata)
        }
    }).flatten()
}

pub(crate) struct Capture {
    pub(crate) address: u64,
    pub(super) slots: Vec<CaptureEntry>,
    pub(crate) copy_ticket: u64,
    indices: Option<super::heap::IndexSpan>,
    image_epoch: AtomicU64,
    /// Texture recipes whose published image can change without a title
    /// store to the table. Already selected captures keep the old image.
    /// Empty tables share no reference count across recording threads.
    textures: Option<Arc<[TextureReference]>>,
}

#[derive(Clone, Copy)]
struct TextureReference {
    key: (u32, u32),
    host_slot: u32,
    table_slot: u32,
}

impl TextureReference {
    fn select(self, index: &generation::Read) -> CapturedSlot {
        ViewInput::new(view_key(self.key.0, self.key.1), self.host_slot, super::MetaRecord::NONE)
            .select(index)
    }
}

impl Capture {
    fn new(address: u64, slots: Vec<CaptureEntry>, textures: Option<Arc<[TextureReference]>>) -> Self {
        let mut copy_ticket = 0;
        for entry in &slots {
            copy_ticket = copy_ticket.max(entry.copy_ticket());
        }
        Self::with_ticket(address, slots, copy_ticket, textures)
    }

    fn with_ticket(address: u64, slots: Vec<CaptureEntry>, copy_ticket: u64, textures: Option<Arc<[TextureReference]>>) -> Self {
        #[cfg(feature = "diagnostics")]
        {
            CAPTURE_SLOT_BYTES.fetch_add(slots.capacity() * std::mem::size_of::<CaptureEntry>(), Relaxed);
            LIVE_CAPTURES.fetch_add(1, Relaxed);
        }
        Self { address, slots, copy_ticket, textures, indices: None, image_epoch: AtomicU64::new(0) }
    }

    fn write_indices(self, heap: &NativeHeap) -> Self {
        let indices = heap.publish_indices(&mut self.slots.iter());
        self.with_indices(indices)
    }

    fn with_indices(mut self, indices: Option<super::heap::IndexSpan>) -> Self {
        self.indices = indices;
        #[cfg(feature = "diagnostics")]
        if crate::asked_for!("VICTORY_ENGINE_BINDINGS_AUDIT") {
            audit_indices(self.indices.as_ref(), &self.slots);
        }
        self
    }

    pub(crate) fn span(&self, identity: &super::IdentityRead) -> Option<(u64, u32, u32)> {
        let indices = self.indices.as_ref().filter(|indices| indices.belongs_to(identity))?;
        Some((self.address, indices.first(), self.slots.len() as u32))
    }

    #[cfg(test)]
    pub(super) fn from_views(heap: &NativeHeap, views: impl IntoIterator<Item = Option<SlotView>>) -> Arc<Self> {
        let slots = views.into_iter().map(|view| CaptureEntry::from_slot(view.map(|view| {
            let persistent = heap.persistent_view(&view, (view.gpu_meta(), view.stride_word, view.address));
            let generation = Arc::new(DescriptorGeneration { view, persistent, cpu_template: None, kind: Kind::Shared, key: 0, revision: 0, window_bytes: 0 });
            CapturedView { generation, range: super::MetaRecord::NONE, window_view: None }
        })));
        Arc::new(Self::new(0, slots.collect(), None).write_indices(heap))
    }

    #[cfg(test)]
    pub(super) fn index(&self, slot: usize) -> u32 {
        self.indices.as_ref().unwrap().slot(slot)
    }

    fn end(&self) -> u64 {
        self.address + self.slots.len() as u64 * 32
    }

    fn contains(&self, address: u64) -> bool {
        (self.address..self.end()).contains(&address) && (address - self.address).is_multiple_of(32)
    }

    pub(crate) fn view(&self, address: u64) -> Option<&SlotView> {
        if !self.contains(address) {
            return None;
        }
        self.slots[((address - self.address) / 32) as usize].view()
    }

    #[cfg(feature = "diagnostics")]
    fn view_for_readback(&self, address: u64) -> Option<SlotView> {
        if !self.contains(address) {
            return None;
        }
        let slot = self.slots[((address - self.address) / 32) as usize].as_captured()?;
        // The descriptor can describe an entire arena while the index in
        // this table selects one window through its GPU metadata.
        Some(slot.for_directory())
    }

    fn current_at(&self, epoch: u64) -> bool {
        self.textures.is_none() || self.image_epoch.load(Acquire) >= epoch
    }

    fn refresh(&self, epoch: u64, mut current: impl FnMut(TextureReference) -> CapturedSlot) -> Option<Self> {
        if self.current_at(epoch) {
            return None;
        }
        let mut slots = None;
        for &texture in self.textures.as_deref()? {
            let slot = texture.table_slot as usize;
            if let Some(view) = current(texture)
                && self.slots[slot].as_captured().is_none_or(|old| !Arc::ptr_eq(&old.generation, &view.generation) || old.range != view.range)
            {
                slots.get_or_insert_with(|| self.slots.clone())[slot] = CaptureEntry::Exact(view);
            }
        }
        if let Some(slots) = slots {
            let refreshed = Self::new(self.address, slots, self.textures.clone());
            refreshed.image_epoch.store(epoch, Relaxed);
            Some(refreshed)
        } else {
            self.image_epoch.fetch_max(epoch, Release);
            None
        }
    }
}

#[cfg(feature = "diagnostics")]
impl Drop for Capture {
    fn drop(&mut self) {
        // A selected capture remains live after checkout while a recorder or
        // its submission owns it. Charge the allocation through that lifetime.
        CAPTURE_SLOT_BYTES.fetch_sub(self.slots.capacity() * std::mem::size_of::<CaptureEntry>(), Relaxed);
        LIVE_CAPTURES.fetch_sub(1, Relaxed);
    }
}

/// The console table's address span stays indexed until its checkout.
/// A texture refresh transfers the span's reference to the new capture.
/// Recorders that selected the old capture keep it through their GPU reads.
pub(super) struct IndexedCapture {
    address: u64,
    end: u64,
    capture: AtomicPtr<Capture>,
}

impl IndexedCapture {
    fn new(capture: Capture) -> Self {
        Self {
            address: capture.address, end: capture.end(),
            capture: AtomicPtr::new(Arc::into_raw(Arc::new(capture)).cast_mut()),
        }
    }

    fn current(&self, read: &generation::Read) -> Arc<Capture> {
        // SAFETY: this cell is non-null and owns its capture. Displaced
        // captures stay live under the supplied reader epoch.
        unsafe { read.pin(self.capture.load(Acquire)) }.expect("indexed capture")
    }

    fn replace(&self, previous: &Arc<Capture>, next: &Arc<Capture>) -> bool {
        debug_assert_eq!((next.address, next.end()), (self.address, self.end));
        let new = Arc::into_raw(next.clone()).cast_mut();
        let old = Arc::as_ptr(previous).cast_mut();
        if self.capture.compare_exchange(old, new, AcqRel, Acquire).is_ok() {
            // SAFETY: the successful swap transfers the cell's Arc.
            unsafe { generation::displace(old) };
            true
        } else {
            // SAFETY: the cell never acquired this reference.
            unsafe { drop(Arc::from_raw(new)) };
            false
        }
    }

    fn at_bind(&self, read: &generation::Read, epoch: u64, heap: &NativeHeap) -> Arc<Capture> {
        loop {
            let current = self.current(read);
            let Some(revised) = current.refresh(epoch, |texture| texture.select(read)) else {
                return current;
            };
            let next = Arc::new(revised.write_indices(heap));
            if self.replace(&current, &next) {
                #[cfg(feature = "diagnostics")]
                super::trace::refresh();
                return next;
            }
        }
    }
}

impl Drop for IndexedCapture {
    fn drop(&mut self) {
        // SAFETY: the final owner drops the cell's strong reference.
        unsafe { drop(Arc::from_raw(*self.capture.get_mut())) };
    }
}

struct Publication {
    base: u64,
    heap: Arc<NativeHeap>,
    transient: Arc<Transient>,
    objects: BTreeMap<u32, (u32, u32)>,
    object_slots: BTreeMap<(u32, u32), BTreeSet<u32>>,
    inputs: BTreeMap<u32, super::engine::Producer>,
}

impl Publication {
    fn replace_object(&mut self, slot: u32, key: Option<(u32, u32)>) {
        if self.objects.get(&slot).copied() == key {
            return;
        }
        if let Some(old) = self.objects.remove(&slot)
            && let Some(slots) = self.object_slots.get_mut(&old)
        {
            slots.remove(&slot);
            if slots.is_empty() {
                self.object_slots.remove(&old);
            }
        }
        if let Some(key) = key {
            self.objects.insert(slot, key);
            self.object_slots.entry(key).or_default().insert(slot);
        }
    }
}

struct Transient {
    index: TableIndex,
    heap: Arc<NativeHeap>,
}

/// The engine gives each recorder a checked-out span. Append directly to
/// that span; only checkout and edits to already published spans serialise.
/// The first cell owns the capture and the interior cells alias it. A
/// recorder's read epoch protects the owner while it takes its own Arc.
struct TableIndex {
    base: u64,
    texture_epoch: AtomicU64,
    edit: Mutex<()>,
    chunks: Box<[IndexChunk]>,
    cells: Box<[AtomicPtr<IndexedCapture>]>,
}

#[derive(Default)]
struct IndexChunk {
    activity: AtomicU8,
    epoch: AtomicU64,
    captures: AtomicUsize,
}

const APPENDING: u8 = 1;
const EDITING: u8 = 2;

impl IndexChunk {
    fn reserve_edit(&self) {
        self.activity.fetch_or(EDITING, AcqRel);
        while self.activity.load(Acquire) & APPENDING != 0 {
            std::hint::spin_loop();
        }
        self.epoch.fetch_add(1, AcqRel);
    }
}

struct IndexEdit<'a> {
    chunks: &'a [IndexChunk],
    first: usize,
    last: usize,
}

impl<'a> IndexEdit<'a> {
    fn new(chunks: &'a [IndexChunk], first: usize, last: usize) -> Self {
        for chunk in &chunks[first..=last] {
            chunk.reserve_edit();
        }
        Self { chunks, first, last }
    }

    fn extend(&mut self, first: usize, last: usize) {
        for chunk in self.chunks[first..self.first].iter().chain(&self.chunks[self.last + 1..=last]) {
            chunk.reserve_edit();
        }
        self.first = first;
        self.last = last;
    }
}

impl Drop for IndexEdit<'_> {
    fn drop(&mut self) {
        for chunk in &self.chunks[self.first..=self.last] {
            chunk.epoch.fetch_add(1, Release);
            chunk.activity.store(0, Release);
        }
    }
}

impl TableIndex {
    fn new(base: u64) -> Self {
        let slots = ((TITLE_VIEW_BYTES - IDENTITY_BYTES) / 32) as usize;
        Self {
            base, texture_epoch: AtomicU64::new(0), edit: Mutex::new(()),
            chunks: (0..slots.div_ceil(CHUNK_SLOTS as usize)).map(|_| IndexChunk::default()).collect(),
            cells: (0..slots).map(|_| AtomicPtr::default()).collect(),
        }
    }

    fn offset(&self, address: u64) -> usize {
        ((address - self.base - IDENTITY_BYTES) / 32) as usize
    }

    fn chunk(&self, address: u64) -> usize {
        self.offset(address) / CHUNK_SLOTS as usize
    }

    fn get<'a>(&'a self, address: u64, _read: &'a generation::Read) -> Option<&'a IndexedCapture> {
        if !address.is_multiple_of(32) {
            return None;
        }
        // SAFETY: checkout defers removed owners under this same epoch.
        unsafe { self.cells[self.offset(address)].load(Acquire).as_ref() }
    }

    fn select<T>(
        &self, identity: bool, roots: impl Iterator<Item = u64>, heap: &NativeHeap,
        pin: impl FnOnce(bool) -> Option<T>,
    ) -> Option<(T, Captures)> {
        let epoch = self.texture_epoch.load(Acquire);
        let mut read = None;
        let mut sampled = crate::draw::Few::<(usize, u64), 4>::default();
        let stable = epoch.is_multiple_of(2);
        let (identity, transient, tables) = select_tables(self.base, identity, roots, |address| {
            if !stable {
                return None;
            }
            let chunk = self.chunk(address);
            let revision = self.chunks[chunk].epoch.load(Acquire);
            sampled.push((chunk, revision));
            if !revision.is_multiple_of(2) {
                return None;
            }
            let read = read.get_or_insert_with(generation::read);
            self.get(address, read).map(|table| table.at_bind(read, epoch, heap))
        });
        let lease = pin(identity)?;
        ((!transient || stable && self.texture_epoch.load(Acquire) == epoch)
            && sampled.iter().all(|&(chunk, epoch)| {
                epoch.is_multiple_of(2) && self.chunks[chunk].epoch.load(Acquire) == epoch
            })).then_some((lease, tables))
    }

    fn publish(&self, capture: Capture) {
        self.chunks[self.chunk(capture.address)].captures.fetch_add(1, Relaxed);
        let slots = &self.cells[self.offset(capture.address)..self.offset(capture.end())];
        let ptr = Arc::into_raw(Arc::new(IndexedCapture::new(capture))).cast_mut();
        for cell in slots {
            cell.store(ptr, Release);
        }
    }

    fn append_recorded(&self, table: Capture) -> Result<(), Capture> {
        let first = self.chunk(table.address);
        if self.chunk(table.end() - 1) != first {
            return Err(table);
        }
        let chunk = &self.chunks[first];
        if chunk.activity.compare_exchange(0, APPENDING, Acquire, Relaxed).is_err() {
            return Err(table);
        }
        let result = if self.cells[self.offset(table.address)..self.offset(table.end())].iter().all(|cell| cell.load(Relaxed).is_null())
        {
            chunk.epoch.fetch_add(1, AcqRel);
            self.publish(table);
            chunk.epoch.fetch_add(1, Release);
            Ok(())
        } else {
            Err(table)
        };
        chunk.activity.fetch_and(!APPENDING, Release);
        result
    }

    fn write(
        &self, start: u64, end: u64, build: impl FnOnce(Option<&Capture>) -> Result<Option<Capture>, ()>,
    ) -> bool {
        let start = start / 32 * 32;
        let end = end.next_multiple_of(32);
        #[cfg(feature = "diagnostics")]
        let _timer = super::profile::Stage::IndexWrite.sample();
        #[cfg(feature = "diagnostics")]
        let wait = super::profile::Stage::IndexLock.sample();
        let edits = self.edit.lock().unwrap_or_else(|e| e.into_inner());
        let mut scope = IndexEdit::new(&self.chunks, self.chunk(start), self.chunk(end - 1));
        let read = generation::read();
        let head = self.get(start, &read);
        let tail = self.get(end - 32, &read);
        scope.extend(
            head.as_ref().map_or(scope.first, |capture| self.chunk(capture.address)),
            tail.as_ref().map_or(scope.last, |capture| self.chunk(capture.end - 1)),
        );
        #[cfg(feature = "diagnostics")]
        drop(wait);
        let old = head.filter(|capture| end <= capture.end).map(|capture| capture.current(&read));
        let Ok(next) = build(old.as_deref()) else {
            return false;
        };

        let mut removed = Vec::new();
        let mut i = self.offset(start);
        let end = self.offset(end);
        while i < end {
            let ptr = self.cells[i].load(Relaxed);
            // SAFETY: the edit excludes overlapping appends and other edits.
            let Some(capture) = (unsafe { ptr.as_ref() }) else {
                i += 1;
                continue;
            };
            let first = self.offset(capture.address);
            i = self.offset(capture.end);
            self.chunks[self.chunk(capture.address)].captures.fetch_sub(1, Relaxed);
            for cell in &self.cells[first..i] {
                cell.store(std::ptr::null_mut(), Release);
            }
            // SAFETY: removing the span transfers its one owning Arc.
            removed.push(unsafe { Arc::from_raw(ptr) });
        }
        if let Some(table) = next {
            self.publish(table);
        }
        drop(scope);
        drop(edits);
        generation::retire(removed);
        true
    }

    fn count(&self) -> usize {
        self.chunks.iter().map(|chunk| chunk.captures.load(Relaxed)).sum()
    }
}

impl Drop for TableIndex {
    fn drop(&mut self) {
        let mut i = 0;
        while i < self.cells.len() {
            let ptr = *self.cells[i].get_mut();
            if ptr.is_null() {
                i += 1;
            } else {
                // SAFETY: the index is inaccessible and owns one Arc at
                // the start of each span; skip the aliases.
                let capture = unsafe { Arc::from_raw(ptr) };
                i = self.offset(capture.end);
            }
        }
    }
}

thread_local! {
    static PRODUCER: std::cell::RefCell<(u64, Weak<Transient>)> = const {
        std::cell::RefCell::new((0, Weak::new()))
    };
    static BUFFER_BACKINGS: std::cell::RefCell<Vec<Option<BufferBacking>>> = const {
        std::cell::RefCell::new(Vec::new())
    };
    static SPARE_TEXTURES: std::cell::RefCell<Vec<TextureReference>> = const {
        std::cell::RefCell::new(Vec::new())
    };
    static SPARE_PERSISTENT_UPDATES: std::cell::RefCell<Vec<(u32, Option<CapturedView>, Option<Kind>)>> = const {
        std::cell::RefCell::new(Vec::new())
    };
}

#[cfg(feature = "diagnostics")]
type Converted = (SlotView, Kind, Option<(u32, u32)>);

struct BufferBacking {
    owner: usize,
    tracked: Weak<TrackedResource>,
    width: u64,
    unordered: bool,
}

/// Different offsets into one buffer produce different descriptors but
/// share its allocation and immutable D3D12 shape. Pointer identity is
/// sufficient while the tracked resource still retains the supplied owner.
fn buffer_backing(
    owner: usize, make: impl FnOnce() -> Arc<TrackedResource>,
) -> (Arc<TrackedResource>, u64, bool) {
    const ENTRIES: usize = 256;
    BUFFER_BACKINGS.with_borrow_mut(|entries| {
        if entries.is_empty() {
            entries.resize_with(ENTRIES, || None);
        }
        let hash = (owner >> 4) ^ (owner >> 16);
        let entry = &mut entries[hash % ENTRIES];
        if let Some(cached) = entry && cached.owner == owner && let Some(backing) = cached.tracked.upgrade() {
            return (backing, cached.width, cached.unordered);
        }
        let backing = make();
        // SAFETY: the tracker owns the live resource.
        let desc = unsafe { backing.resource.GetDesc() };
        let unordered = desc.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS);
        *entry = Some(BufferBacking { owner, tracked: Arc::downgrade(&backing), width: desc.Width, unordered });
        (backing, desc.Width, unordered)
    })
}

fn transient() -> Option<Arc<Transient>> {
    PRODUCER.with_borrow_mut(|(seen, cache)| {
        if *seen == ATTACHMENT.load(Acquire) && let Some(transient) = cache.upgrade() {
            return Some(transient);
        }
        let state = STATE.read().unwrap_or_else(|e| e.into_inner());
        let table = &state.views.as_ref()?.transient;
        *cache = Arc::downgrade(table);
        *seen = ATTACHMENT.load(Relaxed);
        Some(table.clone())
    })
}

struct State {
    views: Option<Publication>,
    samplers: u64,
    written: u64,
    unsupported: u64,
    comparisons: u64,
    mismatches: u64,
    mismatch_fields: [u64; 3],
    sampler_writes: u64,
    engine_textures: u64,
    geometry: u64,
    placed: u64,
}

/// A title reference can be the last one and re-enter publication on release.
/// Drop these pins after the publication mutex is released.
#[derive(Default)]
struct TitlePins {
    textures: Vec<crate::resource::Held>,
    placed: Vec<descriptor::host::PlacedTexture>,
    engine: Vec<Arc<crate::pandora_engine_tex::Generation>>,
}

static STATE: RwLock<State> = RwLock::new(State {
    views: None, samplers: 0, written: 0, unsupported: 0, comparisons: 0, mismatches: 0,
    mismatch_fields: [0; 3], sampler_writes: 0,
    engine_textures: 0, geometry: 0, placed: 0,
});

pub(crate) fn live() -> bool {
    crate::pandora_gpu_desc::asked() && crate::pandora_shared_native::enabled()
        && crate::toggled!("VICTORY_NATIVE_HEAP")
}

pub(crate) fn title_live() -> bool {
    live() && crate::pandora_desc_publish::active() && crate::pandora_gpu_desc::active()
}

fn shadow() -> bool {
    #[cfg(feature = "diagnostics")]
    { crate::pandora_native_adapt::shadow::group_audit_on() }
    #[cfg(not(feature = "diagnostics"))]
    { false }
}

fn enabled() -> bool {
    title_live() || shadow()
}

pub(crate) fn attach_views(base: u64, bytes: u64) {
    if bytes != TITLE_VIEW_BYTES || !enabled() {
        return;
    }
    if !crate::pandora_unified::find(base, bytes).is_some_and(|s| s.gpu_resident) {
        return;
    }
    let Some(heap) = title_heap().cloned() else { return };
    let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(old) = &state.views {
        old.heap.clear_directory();
    }
    state.views = Some(Publication {
        base, transient: Arc::new(Transient { index: TableIndex::new(base), heap: heap.clone() }), heap,
        objects: BTreeMap::new(), object_slots: BTreeMap::new(), inputs: BTreeMap::new(),
    });
    BASE.store(base, Release);
    ATTACHMENT.fetch_add(1, Release);
    tracing::info!(live = live(), "native descriptor publication heap attached");
}

/// Staging heaps can create typed views before the engine attaches its
/// shader-visible title heap. Their leases already refer to the same heap.
fn title_heap() -> Option<&'static Arc<NativeHeap>> {
    static HEAP: OnceLock<Option<Arc<NativeHeap>>> = OnceLock::new();
    if let Some(heap) = HEAP.get() {
        return heap.as_ref();
    }
    let host = crate::host::host()?;
    HEAP.get_or_init(|| {
        NativeHeap::with_directory(&host.device, NullTemplates::default(), SAMPLER_VERSIONS).map_err(|error| {
            tracing::warn!(%error, "native descriptor publication heap creation failed");
        }).ok()
    }).as_ref()
}

/// Native producers reserve table slots in the same heap the shader binds.
/// A producer can publish before the engine attaches its title view range.
pub(crate) fn pin_title_tables() -> Option<Arc<super::IdentityRead>> {
    if !live() {
        return None;
    }
    title_heap()?.pin_tables()
}

pub(crate) fn attach_samplers(base: u64, count: u32) {
    if count == SAMPLER_IDENTITY && enabled() {
        STATE.write().unwrap_or_else(|e| e.into_inner()).samplers = base;
    }
}

pub(crate) fn detach(base: u64) {
    if !enabled() {
        return;
    }
    let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(publication) = state.views.as_ref().filter(|p| p.base == base) {
        BASE.store(0, Release);
        publication.heap.clear_directory();
        state.views = None;
        ATTACHMENT.fetch_add(1, Release);
    }
    if state.samplers == base {
        state.samplers = 0;
    }
}

pub(crate) fn view_base() -> Option<u64> {
    let base = BASE.load(Acquire);
    (base != 0).then_some(base)
}

pub(crate) struct Binding {
    pub(crate) base: u64,
    pub(crate) identity: Arc<super::IdentityRead>,
    tables: Captures,
}

impl Binding {
    pub(crate) fn captures(&self) -> impl Iterator<Item = &Arc<Capture>> {
        self.tables.iter().flatten()
    }

    pub(crate) fn table(&self, address: u64) -> Option<&Capture> {
        self.captures().find(|table| table.contains(address)).map(Arc::as_ref)
    }

    /// Persistent table slots resolve through the directory pinned by this binding.
    pub(crate) fn identity_metadata(&self, address: u64) -> Option<super::MetaRecord> {
        let offset = address.checked_sub(self.base)?;
        if offset >= IDENTITY_BYTES || !offset.is_multiple_of(32) {
            return None;
        }
        let logical = (offset as u32 | victory_shader::emit::NATIVE_LOGICAL_TABLE_BIT) / 32;
        self.identity.logical_metadata(logical)
    }

    /// Resolve a diagnostic read against the pinned directory, since the current
    /// descriptor at this logical address may already name another generation.
    #[cfg(feature = "diagnostics")]
    pub(crate) fn captured_view(&self, table: u64, address: u64) -> Option<SlotView> {
        if let Some(table) = self.table(table) {
            return table.view_for_readback(address);
        }
        let offset = address.checked_sub(self.base)?;
        if offset >= IDENTITY_BYTES || !offset.is_multiple_of(32) {
            return None;
        }
        self.identity.captured_view((offset / 32) as u32)
    }
}

/// Cached selection for a recording context. Only the recorded list holds
/// strong references, so a reset or flight retirement can recycle its slots.
#[derive(Default)]
pub(crate) struct Reader {
    attachment: u64,
    base: u64,
    heap: Weak<NativeHeap>,
    table_index: Weak<Transient>,
    leases: [Weak<super::IdentityRead>; 2],
}

impl Reader {
    pub(crate) fn bind(&mut self, identity: bool, roots: impl Iterator<Item = u64> + Clone) -> Option<Binding> {
        #[cfg(feature = "diagnostics")]
        let mut mark = crate::copystat::stage_mark();
        let base = self.base;
        if self.attachment == ATTACHMENT.load(Acquire)
            && let Some(heap) = self.heap.upgrade()
            && let Some(transient) = self.table_index.upgrade()
            && let Some((lease, tables)) = transient.index.select(identity, roots.clone(), &heap, |reads_identity| {
                heap.cached_read(reads_identity, &self.leases[usize::from(reads_identity)])
            })
        {
            #[cfg(feature = "diagnostics")]
            crate::copystat::stage("bind.native_publication_cached", &mut mark);
            return Some(Binding { base, identity: lease, tables });
        }
        // After attachment, selecting a ready root never enters the
        // publication lock. Freeze transient edits only on a crossed read.
        let (heap, transient) = match (self.heap.upgrade(), self.table_index.upgrade()) {
            (Some(heap), Some(transient)) if self.attachment == ATTACHMENT.load(Acquire) => (heap, transient),
            _ => {
                let state = STATE.read().unwrap_or_else(|e| e.into_inner());
                #[cfg(feature = "diagnostics")]
                crate::copystat::stage("bind.native_publication_wait", &mut mark);
                let publication = state.views.as_ref()?;
                self.attachment = ATTACHMENT.load(Relaxed);
                self.base = publication.base;
                self.heap = Arc::downgrade(&publication.heap);
                self.table_index = Arc::downgrade(&publication.transient);
                self.leases = Default::default();
                (publication.heap.clone(), publication.transient.clone())
            }
        };
        let base = transient.index.base;
        let index = &transient.index;
        // The slow path can acquire a new directory or sampler lease. An
        // engine image update crossing selection makes the whole read retry.
        let (lease, tables) = loop {
            let Some(result) = index.select(identity, roots.clone(), &heap, |reads_identity| {
                Some(heap.pin_current(reads_identity, &mut self.leases[usize::from(reads_identity)]))
            }) else {
                std::hint::spin_loop();
                continue;
            };
            break result;
        };
        Some(Binding { base, identity: lease?, tables })
    }
}

fn select_tables(
    base: u64, mut identity: bool, roots: impl Iterator<Item = u64>, mut get: impl FnMut(u64) -> Option<Arc<Capture>>,
) -> (bool, bool, Captures) {
    let mut tables = Captures::default();
    let mut transient = false;
    for address in roots {
        if (base..base + IDENTITY_BYTES).contains(&address) {
            identity = true;
        } else if (base + IDENTITY_BYTES..base + TITLE_VIEW_BYTES).contains(&address) {
            transient = true;
            if !tables.iter().flatten().any(|table| table.contains(address)) && let Some(table) = get(address) {
                tables.push(Some(table));
            }
        }
    }
    (identity, transient, tables)
}

pub(crate) fn invalidate(address: u64, bytes: u64) {
    if live() && view_base().is_some_and(|base| address < base + TITLE_VIEW_BYTES && address.saturating_add(bytes) > base + IDENTITY_BYTES)
        && let Some(transient) = transient()
    {
        let start = address.max(transient.index.base + IDENTITY_BYTES);
        let end = address.saturating_add(bytes).min(transient.index.base + TITLE_VIEW_BYTES);
        if start < end {
            transient.index.write(start, end, |_| Ok(None));
        }
    }
}

pub(crate) fn free_view(address: u64) {
    let Some(base) = view_base() else { return };
    let Some(delta) = address.checked_sub(base).filter(|n| n.is_multiple_of(32) && *n < 0x50000 * 32) else { return };
    super::engine::clear(address, 32);
    let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(publication) = state.views.as_mut().filter(|p| p.base == base) {
        let slot = (delta / 32) as u32;
        publication.heap.clear_slot_deferred(slot);
        publication.inputs.remove(&slot);
        publication.replace_object(slot, None);
    }
}

pub(crate) fn begin_engine_table(address: u64, end: u64) -> bool {
    #[cfg(feature = "diagnostics")]
    let _timer = super::profile::Stage::Begin.sample();
    let Some(transient) = transient().filter(|table| address >= table.index.base + IDENTITY_BYTES
        && end > address && end <= table.index.base + TITLE_VIEW_BYTES) else { return false };
    // Checkout clears old ranges before the engine advances its recorder's
    // ring. The caller does not bind this allocation until we publish it.
    super::engine::begin(address, ((end - address) / 32) as usize, transient.index.texture_epoch.load(Acquire));
    true
}

/// Gather lifetime dependencies as the heap consumes the final slots. A
/// recipe can write a slot twice, so only the last selection contributes.
fn engine_entries<'a>(
    slots: &'a [CaptureEntry], inputs: &'a [Option<super::engine::SelectedInput>],
    copy_ticket: &'a mut u64, textures: &'a mut Vec<TextureReference>,
) -> impl ExactSizeIterator<Item = &'a CaptureEntry> {
    debug_assert_eq!(slots.len(), inputs.len());
    slots.iter().zip(inputs).enumerate().map(move |(slot, (entry, selected))| {
        if let Some((key, host_slot)) = selected.as_ref().and_then(|selected| selected.input)
            && host_slot != 0 && entry.is_texture_or_empty()
        {
            textures.push(TextureReference {
                key: (key as u32, (key >> 32) as u32), host_slot, table_slot: slot as u32,
            });
        }
        *copy_ticket = (*copy_ticket).max(entry.copy_ticket());
        entry
    })
}

/// Publishes the indices from the views pinned at the engine's selection
/// points. A slot absent from the recipe is unbound.
pub(crate) fn publish_engine_table(selection: super::engine::Selection) {
    let address = selection.address;
    let len = selection.slots.len();
    let end = address + len as u64 * 32;
    let Some(transient) = transient().filter(|table| address >= table.index.base + IDENTITY_BYTES
        && end <= table.index.base + TITLE_VIEW_BYTES)
    else {
        super::engine::recycle_inputs(selection.inputs);
        return;
    };
    #[cfg(feature = "diagnostics")]
    audit_engine_table(&selection);
    #[cfg(feature = "diagnostics")]
    let assemble = super::profile::Stage::Assemble.sample();
    let mut copy_ticket = 0u64;
    let (textures, indices) = SPARE_TEXTURES.with_borrow_mut(|textures| {
        textures.clear();
        let mut entries = engine_entries(&selection.slots, &selection.inputs, &mut copy_ticket, textures);
        let indices = transient.heap.publish_indices(&mut entries);
        // A failed index allocation or a missing view still needs a complete
        // capture for the fallback path and future texture refreshes.
        entries.for_each(|_| {});
        let built = (!textures.is_empty()).then(|| Arc::from(textures.as_slice()));
        textures.clear();
        if textures.capacity() > 256 {
            textures.shrink_to(256);
        }
        (built, indices)
    });
    super::engine::recycle_inputs(selection.inputs);
    let index = &transient.index;
    let table = Capture::with_ticket(address, selection.slots, copy_ticket, textures);
    #[cfg(feature = "diagnostics")]
    drop(assemble);
    table.image_epoch.store(selection.texture_epoch, Relaxed);
    let table = table.with_indices(indices);
    if let Err(table) = index.append_recorded(table) {
        index.write(address, end, |_| Ok(Some(table)));
    }
}

#[cfg(feature = "diagnostics")]
static ENGINE_AUDIT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

#[cfg(feature = "diagnostics")]
static INDEX_AUDIT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
static PRODUCER_COPY_AUDIT: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

#[cfg(feature = "diagnostics")]
pub(super) fn audit_producer_copy(view: &Arc<super::heap::PersistentView>, ticket: u64) {
    type Owners = Vec<Weak<super::heap::PersistentView>>;
    static OWNERS: std::sync::LazyLock<Mutex<Owners>> = std::sync::LazyLock::new(|| {
        Mutex::new(vec![Weak::new(); super::VIEW_SLOTS as usize])
    });
    let mut owners = OWNERS.lock().unwrap_or_else(|e| e.into_inner());
    let old = &mut owners[view.slot() as usize];
    let unsent = ticket != 0 && ticket > crate::pandora_engine_upload::sent_ticket();
    PRODUCER_COPY_AUDIT[0].fetch_add(u64::from(unsent), Relaxed);
    PRODUCER_COPY_AUDIT[1].fetch_add(u64::from(old.strong_count() != 0), Relaxed);
    *old = Arc::downgrade(view);
}

#[cfg(feature = "diagnostics")]
fn audit_indices(indices: Option<&super::heap::IndexSpan>, slots: &[CaptureEntry]) {
    let mut differences = 0;
    for (i, slot) in slots.iter().enumerate() {
        let expected = if slot.is_empty() {
            Some(super::NULL_SLOT)
        } else {
            slot.persistent().map(|view| view.slot())
        };
        let actual = indices.map(|indices| indices.slot(i));
        differences += u64::from(actual.is_none() || actual != expected);
    }
    INDEX_AUDIT[0].fetch_add(slots.len() as u64, Relaxed);
    INDEX_AUDIT[1].fetch_add(differences, Relaxed);
}

#[cfg(feature = "diagnostics")]
fn audit_engine_table(selection: &super::engine::Selection) {
    if !crate::asked_for!("VICTORY_ENGINE_BINDINGS_AUDIT") {
        return;
    }
    let generations = generation::read();
    let mut counts = [0; 4];
    for (slot, selected) in selection.inputs.iter().enumerate() {
        counts[0] += 1;
        let address = selection.address + slot as u64 * 32;
        // SAFETY: diagnostics run before return, while the verified builder
        // still owns the span and its compatibility stores have completed.
        let words = unsafe { (address as *const [u32; 8]).read_unaligned() };
        let old = select_view(&generations, words);
        let new = selection.slots[slot].as_captured();
        if let Some(selected) = selected {
            if selected.object.is_some() && selected.input.is_none() {
                counts[2] += 1;
            }
        } else if old.is_some() {
            counts[3] += 1;
        }
        let equal = match (old.as_ref(), new) {
            (None, None) => true,
            (Some(old), Some(new)) => Arc::ptr_eq(&old.generation, &new.generation) && old.metadata() == new.metadata(),
            _ => false,
        };
        if !equal {
            counts[1] += 1;
            static LOGGED: AtomicU64 = AtomicU64::new(0);
            if LOGGED.fetch_add(1, Relaxed) < 16 {
                tracing::warn!(slot, object = ?selected.as_ref().and_then(|s| s.object),
                    host_slot = words[3], previous = old.is_some(),
                    selected = new.is_some(), "engine descriptor selection differs");
            }
        }
    }
    for (total, count) in ENGINE_AUDIT.iter().zip(counts) {
        total.fetch_add(count, Relaxed);
    }
}

/// Other device writers publish the typed source to the destination cell.
/// A partial update retains the previous owners of its untouched slots.
pub(crate) fn publish_api_write(address: u64, bytes: u64) {
    let Some(end) = address.checked_add(bytes) else { return };
    if !live() || bytes == 0 || !bytes.is_multiple_of(32)
        || !view_base().is_some_and(|base| address >= base + IDENTITY_BYTES && end <= base + TITLE_VIEW_BYTES
            && (address - base).is_multiple_of(32))
    {
        return;
    }
    #[cfg(feature = "diagnostics")]
    let _timer = super::profile::Stage::ApiCapture.sample();
    #[cfg(feature = "diagnostics")]
    let mut mark = crate::copystat::stage_mark();
    let Some(transient) = transient().filter(|table| address >= table.index.base + IDENTITY_BYTES && end <= table.index.base + TITLE_VIEW_BYTES) else { return };
    let index = &transient.index;
    // Partial writes carry forward unchanged descriptors from the previous
    // span. Keep that merge and the replacement in one edit.
    index.write(address, end, |replaced| {
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("native.capture_wait", &mut mark);
        let table = assemble_api_write(address, end, replaced).write_indices(&transient.heap);
        #[cfg(feature = "diagnostics")]
        crate::copystat::stage("native.capture_commit_prepare", &mut mark);
        Ok(Some(table))
    });
    #[cfg(feature = "diagnostics")]
    crate::copystat::stage("native.capture_publish", &mut mark);
}

fn assemble_api_write(address: u64, end: u64, replaced: Option<&Capture>) -> Capture {
    let index = generation::read();
    let capture_address = replaced.map_or(address, |table| table.address);
    let capture_end = replaced.map_or(end, Capture::end);
    let mut textures = replaced.map_or_else(Vec::new, |old| {
        old.textures.as_deref().unwrap_or_default().iter().copied()
            .filter(|texture| !(address..end).contains(&(capture_address + u64::from(texture.table_slot) * 32))).collect()
    });
    #[cfg(feature = "diagnostics")]
    let mut counts = [0; 2];
    let slots = (capture_address..capture_end).step_by(32).enumerate().map(|(slot, handle)| {
        if let Some(old) = replaced && !(address..end).contains(&handle) {
            return old.slots[slot].clone();
        }
        let producer = super::engine::input(handle, &index);
        let captured = producer.as_ref().map_or(CaptureEntry::Empty, |producer| producer.select_entry(&index));
        #[cfg(feature = "diagnostics")]
        if producer.is_some() {
            let outcome = usize::from(captured.is_empty());
            counts[outcome] += 1;
        }
        if let Some(input) = producer.map(|producer| producer.input).filter(|input| input.slot != 0)
            && captured.is_texture_or_empty()
        {
            textures.push(TextureReference {
                key: (input.key as u32, (input.key >> 32) as u32), host_slot: input.slot,
                table_slot: slot as u32,
            });
        }
        captured
    }).collect();
    #[cfg(feature = "diagnostics")]
    {
        crate::copystat::tally_batch("native.api_input_generation", counts[0]);
        crate::copystat::tally_batch("native.api_input_unresolved", counts[1]);
    }
    Capture::new(capture_address, slots, (!textures.is_empty()).then(|| textures.into()))
}

#[derive(Clone, Copy)]
#[cfg_attr(feature = "diagnostics", derive(Debug))]
pub(super) enum Kind {
    Shared,
    Unified,
    Placed,
    Geometry,
    EngineTexture,
    Texture,
    Address,
}

fn texture(view: &View, image: &Arc<crate::resource::HostTexture>) -> Option<SlotView> {
    // SAFETY: the host texture is pinned by the captured generation.
    let shape = unsafe { image.texture.GetDesc() };
    let slices = if shape.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { 1 } else { shape.DepthOrArraySize };
    let backing = TrackedResource::texture(
        ResourceId::next(), 1, image.texture.clone(), shape.MipLevels, slices, 1,
        shape.Flags.contains(D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS),
    ).retain_owner(image.clone());
    let mut slot = SlotView::null(NullKind::SrvTexture2D);
    slot.desc = if matches!(view, View::Unordered(..)) {
        let null = if shape.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { NullKind::UavTexture3D }
            else if slices > 1 { NullKind::UavTexture2DArray } else { NullKind::UavTexture2D };
        descriptor::host::texture_uav_desc(view, image)?.map_or(ViewDesc::DefaultUav(null), ViewDesc::Uav)
    } else {
        let null = if shape.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE3D { NullKind::SrvTexture3D }
            else if slices > 1 { NullKind::SrvTexture2DArray } else { NullKind::SrvTexture2D };
        descriptor::host::texture_srv_desc(view, image)?.map_or(ViewDesc::DefaultSrv(null), ViewDesc::Srv)
    };
    slot.backing = Some(backing);
    Some(slot)
}

fn convert(view: &View, words: [u32; 2], index: u32, bias: u32, pins: &mut TitlePins) -> Option<(SlotView, Kind)> {
    let constant = matches!(view, View::Constant(..));
    let structure = match view {
        View::Shader(_, Some(desc)) => desc[1],
        View::Placed(false, _, desc) => desc[1],
        _ => 0,
    };
    if structure == D3D12_SRV_DIMENSION_RAYTRACING_ACCELERATION_STRUCTURE.0 as u32 {
        // The translated traversal uses the logical address in t248 and
        // accesses the structure through the title payload directory.
        let address = descriptor::host::view_address(view)?;
        let mut slot = SlotView::null(NullKind::SrvBuffer);
        slot.address = address;
        slot.meta = super::MetaRecord { last: u32::MAX, ..super::MetaRecord::buffer(address, 1, 0, 0) };
        return Some((slot, Kind::Address));
    }
    if let Some(desc) = descriptor::host::null_texture_srv(view) {
        let mut slot = SlotView::null(NullKind::SrvTexture2D);
        slot.desc = ViewDesc::Srv(desc);
        return Some((slot, Kind::Texture));
    }
    if !constant && let Some(engine) = crate::pandora_gpu_desc::native_texture(index, words) {
        pins.engine.push(engine);
        let engine = pins.engine.last()?;
        return Some((engine_slot(view, engine)?, Kind::EngineTexture));
    }

    if live() && !constant && descriptor::host::buffer_range(view).is_none() {
        if let Some((resource, desc)) = crate::pandora_gpu_desc::native_neutral(index, words, view) {
            let backing = TrackedResource::texture(ResourceId::next(), 1, resource, 1, 1, 1, false);
            return Some((SlotView::texture_srv(&backing, desc, Subs::All), Kind::Texture));
        }
        // `capture` already pinned object-backed views under the descriptor
        // registry. Native placed resources are outside the upload sweep's
        // texture registry, and their placement lookup supplies its own pin.
        let view = if matches!(view, View::Placed(..)) {
            let placed = descriptor::host::placed_texture(view)?;
            if !placed.holds_title() {
                let resource = match &placed.view {
                    View::Shader(resource, _) | View::Unordered(resource, _, _) => *resource,
                    _ => return None,
                };
                pins.textures.push(crate::resource::hold_texture(resource as crate::object::This)?);
            }
            pins.placed.push(placed);
            &pins.placed.last()?.view
        } else {
            view
        };
        if let Some(image) = crate::pandora_gpu_desc::native_image(index, words) {
            return Some((texture(view, &image)?.after_copy(image.producer_ticket()), Kind::Texture));
        }
        // The original record keeps its identity until the first completed
        // write supplies an atlas. Copies of that record select the same
        // native publication when it arrives.
        if let View::Shader(resource, Some(desc)) = *view && resource != 0
            && crate::resource::glyph_atlas(resource as crate::object::This).is_some()
            && let Some(desc) = descriptor::host::null_texture_srv(&View::Shader(0, Some(desc)))
        {
            let mut slot = SlotView::null(NullKind::SrvTexture2D);
            slot.desc = ViewDesc::Srv(desc);
            return Some((slot, Kind::Texture));
        }
        return None;
    }

    let unordered = matches!(view, View::Placed(true, ..) | View::Unordered(..));
    let stride_word = descriptor::host::stride_word(view);
    let (address, bytes, kind, stride) = if let View::Constant(address, bytes) = *view {
        (address, u64::from(bytes), BufferKind::Raw, 0)
    } else {
        let (address, bytes) = descriptor::host::buffer_range(view)?;
        let (stride, raw, format) = descriptor::host::view_elements(view)?;
        let kind = if stride != 0 {
            BufferKind::Structured
        } else if raw {
            BufferKind::Raw
        } else {
            let element = u32::try_from(crate::resource::element(format)?.0).ok()?;
            BufferKind::Typed {
                format: DXGI_FORMAT(format as i32), element,
                integer: stride_word & victory_shader::emit::VIEW_INTEGER != 0,
                signed: stride_word & victory_shader::emit::VIEW_SIGNED != 0,
            }
        };
        (address, bytes, kind, stride_word & victory_shader::emit::VIEW_STRIDE_BITS)
    };
    let ((backing, width, allow_unordered), offset, ticket, owner) = if !constant
        && let Some((geometry, window)) = crate::pandora_gpu_desc::native_geometry(index)
    {
        let start = window.offset.checked_add(u64::from(bias))?;
        let buffer = buffer_backing(Arc::as_ptr(&geometry) as usize, || {
            TrackedResource::buffer(ResourceId::next(), 1, geometry.buffer().clone()).retain_owner(geometry.clone())
        });
        (buffer, start, geometry.ticket, Kind::Geometry)
    } else {
        let owner = crate::pandora_gpu_desc::buffer_owner(index)?;
        match owner {
            BufferOwner::Placed(image) => {
                let offset = image.tr.as_ref()?.offset(address);
                let buffer = buffer_backing(Arc::as_ptr(&image) as usize, || {
                    TrackedResource::buffer(ResourceId::next(), 1, image.texture.clone()).retain_owner(image)
                });
                (buffer, offset, 0, Kind::Placed)
            }
            BufferOwner::Shadow(shadow) => {
                shadow.offset_in(address)?;
                let offset = shadow.offset(address);
                let kind = if shadow.is_unified() { Kind::Unified } else { Kind::Shared };
                let buffer = buffer_backing(Arc::as_ptr(&shadow) as usize, || {
                    TrackedResource::buffer(ResourceId::next(), 1, shadow.buffer.clone()).retain_owner(shadow)
                });
                (buffer, offset, 0, kind)
            }
        }
    };
    if unordered && !allow_unordered {
        return None;
    }
    let window = BufferWindow { offset, bytes, backing_bytes: width, address, stride, kind };
    let mut slot = SlotView::buffer(&backing, &window, unordered).ok()?.after_copy(ticket);
    slot.stride_word = stride_word;
    Some((slot, owner))
}

pub(crate) fn release_views(keys: &[(u32, u32)]) {
    if keys.is_empty() || !enabled() {
        return;
    }
    let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
    let Some(publication) = state.views.as_mut() else { return };
    for key in keys {
        let Some(slots) = publication.object_slots.remove(key) else { continue };
        for slot in slots {
            publication.objects.remove(&slot);
            publication.inputs.remove(&slot);
            let _ = publication.heap.clear_slot(slot);
        }
    }
    publication.heap.commit_directory();
}

#[cfg(feature = "diagnostics")]
fn capture(record: [u32; 8], pins: &mut TitlePins) -> Option<Converted> {
    let [tag, index, generation, host_slot, bias, ..] = record;
    if tag != descriptor::VIEW_TAG {
        return None;
    }
    // Clone the title view before resolving its underlying texture. A placed
    // texture lookup can itself enter the title resource registry.
    let view = descriptor::with_view_at(index, generation, |view| {
        if let View::Shader(resource, _) | View::Unordered(resource, _, _) = *view && resource != 0 {
            // SAFETY: the live view is under the registry read lock. A
            // final resource release invalidates the entry before freeing it.
            let pin = unsafe { crate::resource::hold_view_resource(resource as crate::object::This) }?;
            pins.textures.push(pin);
        }
        Some(view.clone())
    }).flatten()?;
    let (mut slot, kind) = convert(&view, [index, generation], host_slot, bias, pins)?;
    if matches!(kind, Kind::EngineTexture | Kind::Texture) {
        // The streaming queues still track texture views by their record's
        // host index. A native physical slot can move or be reused by an
        // unrelated texture before its sampled marks are read back.
        slot.meta.bias = host_slot;
    }
    let track = view.resources() != [0; 2] || matches!(kind, Kind::EngineTexture | Kind::Texture);
    Some((slot, kind, track.then_some((index, generation))))
}

pub(crate) fn remake(updates: Vec<ViewUpdate>) {
    if updates.is_empty() {
        return;
    }
    let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
    let Some(publication) = state.views.as_mut() else {
        for update in updates {
            generation::publish(update.slot, update.view);
        }
        return;
    };
    let index = &publication.transient.index;
    index.texture_epoch.fetch_add(1, SeqCst);
    let mut keys = BTreeSet::new();
    for update in updates {
        keys.insert((update.key as u32, (update.key >> 32) as u32));
        generation::publish(update.slot, update.view);
    }
    let generations = generation::read();
    for key in &keys {
        if let Some(slots) = publication.object_slots.get(key) {
            for (slot, producer) in slots.iter().filter_map(|slot| Some((*slot, publication.inputs.get(slot)?))) {
                if let Some(view) = producer.select(&generations) && !publication.heap.write_capture(slot, view) {
                    let _ = publication.heap.clear_slot(slot);
                }
            }
        }
    }
    // The persistent directory can be indexed by any list. Transient
    // ranges instead check the new image epoch when a list binds them.
    publication.heap.commit_directory();
    index.texture_epoch.fetch_add(1, Release);
    drop(state);
}

pub(crate) fn views_written(address: u64, bytes: u64) {
    if !view_base().is_some_and(|base| address < base + IDENTITY_BYTES && address.saturating_add(bytes) > base)
        || !enabled()
    {
        return;
    }
    let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
    #[cfg(feature = "diagnostics")]
    let reported_mismatches = state.mismatches;
    let Some(publication) = state.views.as_mut() else { return };
    let base = publication.base;
    let start = address.max(base);
    let end = address.saturating_add(bytes).min(base + IDENTITY_BYTES);
    if start >= end || !(start - base).is_multiple_of(32) || !(end - start).is_multiple_of(32) {
        return;
    }

    let mut written = 0;
    let mut unsupported = 0;
    let mut owners = [0; 3];
    #[cfg(feature = "diagnostics")]
    let mut audit = [0; 5];
    if live() {
        let generations = generation::read();
        let (batch_written, batch_unsupported, batch_owners) = SPARE_PERSISTENT_UPDATES.with_borrow_mut(|batch| {
            batch.clear();
            for handle in (start..end).step_by(32) {
                let slot = ((handle - base) / 32) as u32;
                #[cfg(feature = "diagnostics")]
                let (producer, shadow) = if crate::asked_for!("VICTORY_ENGINE_BINDINGS_AUDIT") {
                    // SAFETY: the completed device write owns this slot.
                    let (producer, words) = unsafe { super::engine::audit_input(handle) };
                    (producer, Some(words))
                } else {
                    (super::engine::input(handle, &generations), None)
                };
                #[cfg(not(feature = "diagnostics"))]
                let producer = super::engine::input(handle, &generations);
                let producer = producer.filter(|producer| producer.input.slot != 0);
                if producer.as_ref().is_some_and(|producer| publication.inputs.get(&slot) == Some(producer)) {
                    continue;
                }
                let prepared = producer.as_ref().and_then(|producer| producer.select(&generations));
                #[cfg(feature = "diagnostics")]
                if let Some(record) = shadow {
                    let expected = select_view(&generations, record);
                    if expected.is_some() || prepared.is_some() {
                        let mut same = expected.as_ref().zip(prepared.as_ref()).is_some_and(|(old, new)| {
                            Arc::ptr_eq(&old.generation, &new.generation) && old.metadata() == new.metadata()
                        });
                        audit[0] += 1;
                        if let Some(view) = &prepared {
                            let meta = view.for_directory().meta;
                            let fields = [meta.address_low != record[5], meta.last != record[6],
                                meta.stride_high != record[7] & 0x3fff_ffff];
                            same &= !fields.contains(&true);
                            for (count, differs) in audit[2..].iter_mut().zip(fields) {
                                *count += u64::from(differs);
                            }
                        }
                        audit[1] += u64::from(!same);
                        if !same && reported_mismatches + audit[1] <= 8 {
                            tracing::warn!(slot, host_slot = record[3], previous = expected.is_some(), selected = prepared.is_some(),
                                raw = ?&record[3..], typed = ?producer.as_ref().map(|source| source.input.title_words()),
                                "native descriptor publication metadata differs");
                        }
                    }
                }

                if let Some(producer) = producer {
                    let key = producer.input.key;
                    publication.inputs.insert(slot, producer);
                    publication.replace_object(slot, Some((key as u32, (key >> 32) as u32)));
                } else {
                    publication.inputs.remove(&slot);
                    publication.replace_object(slot, None);
                }

                let kind = prepared.as_ref().map(|view| view.generation.kind);
                batch.push((slot, prepared, kind));
            }
            let result = publication.heap.write_capture_batch(batch);
            if batch.capacity() > 256 {
                batch.shrink_to(256);
            }
            result
        });
        written = batch_written;
        unsupported = batch_unsupported;
        owners = batch_owners;
    } else {
        #[cfg(feature = "diagnostics")]
        {
            let mut pins = TitlePins::default();
            for handle in (start..end).step_by(32) {
                let slot = ((handle - base) / 32) as u32;
                // SAFETY: the optional shadow observer reads the title-owned record.
                let record = unsafe { (handle as *const [u32; 8]).read_unaligned() };
                if let Some((view, _, object)) = capture(record, &mut pins) {
                    if publication.heap.write_slot(slot, view, None).is_ok() {
                        publication.replace_object(slot, object);
                        written += 1;
                    }
                } else {
                    let _ = publication.heap.clear_slot(slot);
                    publication.replace_object(slot, None);
                    unsupported += 1;
                }
            }
        }
        publication.heap.commit_directory();
    }
    state.written += written;
    state.unsupported += unsupported;
    #[cfg(feature = "diagnostics")]
    {
        let [comparisons, mismatches, low, last, stride] = audit;
        state.comparisons += comparisons;
        state.mismatches += mismatches;
        for (total, delta) in state.mismatch_fields.iter_mut().zip([low, last, stride]) {
            *total += delta;
        }
    }
    state.engine_textures += owners[0];
    state.geometry += owners[1];
    state.placed += owners[2];
}

pub(crate) fn samplers_written(address: u64, count: u32) {
    if !enabled() {
        return;
    }
    let mut state = STATE.write().unwrap_or_else(|e| e.into_inner());
    let Some(publication) = state.views.as_ref() else { return };
    let Some(host) = crate::host::host() else { return };
    if state.samplers == 0 {
        return;
    }
    let Some(offset) = address.checked_sub(state.samplers).filter(|n| n.is_multiple_of(16)) else { return };
    let Ok(first) = u32::try_from(offset / 16) else { return };
    let mut written = 0;
    for slot in first..first.saturating_add(count).min(SAMPLER_IDENTITY) {
        let handle = state.samplers + u64::from(slot) * 16;
        if let Some(view) = descriptor::view(handle)
            && let Some(desc) = descriptor::host::sampler_desc(&view, &host.device)
            && publication.heap.write_sampler(slot, &desc).is_ok()
        {
            written += 1;
        }
    }
    state.sampler_writes += written;
}

pub(crate) fn frame(fence: u64, completed: u64) {
    if !enabled() {
        return;
    }
    let heap = STATE.read().unwrap_or_else(|e| e.into_inner()).views.as_ref().map(|p| {
        p.heap.commit_directory();
        p.heap.clone()
    });
    if let Some(heap) = heap {
        #[cfg(feature = "diagnostics")]
        super::trace::frame();
        heap.end_frame(fence);
        heap.retire(completed);
    }
    generation::schedule_collection();
}

pub(crate) fn line() {
    if !enabled() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    super::trace::line();
    #[cfg(feature = "diagnostics")]
    super::profile::line();
    #[cfg(feature = "diagnostics")]
    if crate::asked_for!("VICTORY_ENGINE_BINDINGS_AUDIT") {
        let [comparisons, mismatches, missing_inputs, stale_holes] = ENGINE_AUDIT.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(comparisons, mismatches, missing_inputs, stale_holes, "engine descriptor selection audit");
        let [comparisons, mismatches] = INDEX_AUDIT.each_ref().map(|n| n.load(Relaxed));
        tracing::info!(comparisons, mismatches, "native descriptor index audit");
    }
    let state = STATE.read().unwrap_or_else(|e| e.into_inner());
    if let Some(publication) = state.views.as_ref() {
        let stats = publication.heap.stats();
        tracing::info!(views = state.written, unsupported = state.unsupported, samplers = state.sampler_writes,
            engine_textures = state.engine_textures, geometry = state.geometry, placed = state.placed,
            comparisons = state.comparisons, mismatches = state.mismatches,
            address_low = state.mismatch_fields[0], last = state.mismatch_fields[1], stride_high = state.mismatch_fields[2],
            versions = stats.versions, visible_bytes = stats.visible_bytes, version_limit_hits = stats.version_limit_hits,
            sampler_versions = stats.sampler_versions, directory_exhausted = stats.directory_exhausted,
            reuse = stats.version_reuses, snapshots = stats.tables, snapshot_slots = stats.table_slots,
            exhausted = stats.exhausted, captures = publication.transient.index.count(),
            "native descriptor publication");
        #[cfg(feature = "diagnostics")]
        tracing::info!(
            identity_entry_bytes = stats.identity_entry_bytes,
            producer_cell_bytes = super::engine::live_cell_bytes(),
            capture_slot_bytes = CAPTURE_SLOT_BYTES.load(Relaxed),
            live_capture_objects = LIVE_CAPTURES.load(Relaxed),
            capture_index_bytes = std::mem::size_of_val(&*publication.transient.index.cells),
            "memory owners: native descriptor CPU arrays"
        );
        #[cfg(feature = "diagnostics")]
        if let Some((unsent_publications, unsent_replacements)) = publication.heap.copy_audit() {
            let [producer_unsent, producer_replacements] = PRODUCER_COPY_AUDIT.each_ref().map(|n| n.load(Relaxed));
            tracing::info!(unsent_publications, unsent_replacements, producer_unsent, producer_replacements, "native descriptor COPY audit");
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_unbacked_placed_array_srv_publishes_a_typed_null() {
        let mut resource = [0; 14];
        resource[0] = 3;
        resource[8] = 42;
        let mut desc = [0; 16];
        desc[1] = D3D12_SRV_DIMENSION_TEXTURE2DARRAY.0 as u32;
        let null = View::Placed(false, resource, desc);
        let (slot, kind) = convert(&null, [1, 1], 0, 0, &mut TitlePins::default()).unwrap();
        assert!(matches!(kind, Kind::Texture));
        assert!(slot.backing.is_none());
        let ViewDesc::Srv(srv) = slot.desc else { panic!("expected a typed SRV") };
        assert_eq!(srv.ViewDimension, D3D12_SRV_DIMENSION_TEXTURE2DARRAY);
        assert_eq!(srv.Format, windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT_R32_UINT);
        // SAFETY: the tested dimension selects the Texture2DArray member.
        let array = unsafe { srv.Anonymous.Texture2DArray };
        assert_eq!((array.MipLevels, array.ArraySize), (1, 1));

        desc[11] = 1;
        let backed = View::Placed(false, resource, desc);
        assert!(descriptor::host::null_texture_srv(&backed).is_none());
    }

    fn slot(kind: NullKind, ticket: u64) -> CaptureEntry {
        CaptureEntry::Exact(CapturedView {
            generation: Arc::new(DescriptorGeneration {
                view: SlotView::null(kind).after_copy(ticket), key: 0, revision: 0,
                kind: Kind::Texture, persistent: None, cpu_template: None, window_bytes: 0,
            }),
            range: super::super::MetaRecord::NONE,
            window_view: None,
        })
    }

    #[test]
    fn engine_index_failure_preserves_all_late_textures_and_copy_tickets() {
        let input = |key, host_slot| Some(super::super::engine::SelectedInput {
            #[cfg(feature = "diagnostics")]
            object: None,
            input: Some((key, host_slot)),
        });
        let slots = [
            slot(NullKind::SrvTexture2D, 11), CaptureEntry::Empty,
            CaptureEntry::Empty, slot(NullKind::SrvTexture2D, 47),
        ];
        let inputs = [input(0x700000003, 13), None, input(0x200000005, 17), input(9, 0)];
        // Simulate reservation failure, a descriptor miss partway through,
        // and successful consumption of the entire table.
        for consumed in 0..=slots.len() {
            let mut ticket = 0;
            let mut textures = Vec::new();
            let mut entries = engine_entries(&slots, &inputs, &mut ticket, &mut textures);
            for entry in &slots[..consumed] {
                assert!(std::ptr::eq(entries.next().unwrap(), entry));
            }
            entries.for_each(|_| {});
            assert_eq!(ticket, 47);
            let sources: Vec<_> = textures.iter().map(|t| (t.key, t.host_slot, t.table_slot)).collect();
            assert_eq!(sources, [((3, 7), 13, 0), ((5, 2), 17, 2)]);
        }
    }

    #[test]
    fn engine_builder_owns_the_final_slot_array_and_clears_recycled_inputs() {
        use super::super::engine;
        engine::begin(0x8000, 3, 7);
        engine::select(1, None, 0);
        engine::begin(0x9000, 1, 8);
        let nested = engine::finish(0x9000).unwrap();
        assert_eq!(nested.slots.len(), 1);
        assert!(nested.inputs[0].is_none());
        let mut selection = engine::finish(0x8000).unwrap();
        assert!(selection.inputs[1].is_some());
        selection.slots[1] = slot(NullKind::SrvTexture2D, 19);
        let storage = selection.slots.as_ptr();
        let capture = Capture::new(selection.address, selection.slots, None);
        assert!(capture.current_at(u64::MAX));
        engine::recycle_inputs(selection.inputs);
        engine::begin(0xA000, 3, 9);
        let next = engine::finish(0xA000).unwrap();
        assert!(next.inputs.iter().all(Option::is_none));
        assert!(next.slots.iter().all(CaptureEntry::is_empty));
        assert_eq!(capture.slots.as_ptr(), storage);
        assert_eq!(capture.copy_ticket, 19);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn transient_readback_uses_the_captured_window() {
        let window = super::super::MetaRecord::buffer(0x1234, 64, 128, 4);
        let captured = CapturedView {
            generation: Arc::new(DescriptorGeneration {
                view: SlotView::null(NullKind::SrvBuffer),
                key: 0, revision: 0, kind: Kind::Shared, persistent: None, cpu_template: None, window_bytes: 4096,
            }),
            range: window,
            window_view: None,
        };
        let table = Capture::new(0x8000, vec![CaptureEntry::Exact(captured)], None);
        let view = table.view_for_readback(0x8000).unwrap();
        assert_eq!((view.meta, view.address), (window, 0x1234));
        assert!(table.view_for_readback(0x8004).is_none());
    }

    #[test]
    fn producer_replaces_a_slot_without_changing_captured_ranges() {
        let host = 123;
        let revision = generation::change(host);
        let key = view_key(31, 4);
        let make = |revision, key, ticket, window_bytes| DescriptorGeneration {
            view: SlotView::null(NullKind::SrvBuffer).after_copy(ticket),
            key, revision, kind: Kind::Shared, persistent: None, cpu_template: None, window_bytes,
        };
        generation::publish(host, make(revision, key, 18, 0));
        let mut record = [descriptor::VIEW_TAG, 31, 4, host, 32, 0x1234, 63, 0x8002_0004];
        let held = select_view(&generation::read(), record).unwrap();
        record[2] += 1;
        assert!(select_view(&generation::read(), record).is_none());
        let next = generation::change(host);
        generation::publish(host, make(revision, key, 19, 0));
        assert!(generation::read().get(host).is_none());
        generation::publish(host, make(next, 0, 20, 96));
        let range = select_view(&generation::read(), record).unwrap();
        let (meta, stride, address) = range.metadata();
        assert_eq!((meta.bias, meta.last, stride, address), (32, 63, 0x8000_0004, 0x2_0000_1234));
        assert_eq!(held.view().copy_ticket, 18);
        assert_eq!(range.view().copy_ticket, 20);
        record[4] += 1;
        assert!(select_view(&generation::read(), record).is_none());
        generation::change(host);
        generation::collect();
    }

    #[test]
    fn engine_object_keeps_its_window_after_the_host_slot_is_reused() {
        let host = 124;
        let make = |revision, ticket| DescriptorGeneration {
            view: SlotView::null(NullKind::SrvBuffer).after_copy(ticket),
            key: 0, revision, kind: Kind::Shared, persistent: None, cpu_template: None, window_bytes: 256,
        };
        generation::publish(host, make(generation::change(host), 8));
        let input = ViewInput::new(view_key(7, 1), host, super::super::MetaRecord::buffer(0x1000, 32, 16, 4));
        let window = input.window_revision();
        assert_ne!(window, 0);
        let selected = input.select(&generation::read()).unwrap();
        assert_eq!(selected.window_revision(), window);
        assert_eq!(selected.metadata(), (super::super::MetaRecord::buffer(0x1000, 32, 16, 4), 4, 0x1000));

        generation::publish(host, make(generation::change(host), 9));
        let replacement = input.select(&generation::read()).unwrap();
        assert_ne!(replacement.window_revision(), window);
        assert_eq!(selected.view().copy_ticket, 8);
        generation::change(host);
        generation::collect();
    }

    #[test]
    fn index_publication_replaces_an_interior_root_across_chunks() {
        let base = 0x1000;
        let index = TableIndex::new(base);
        let address = base + IDENTITY_BYTES + CHUNK_BYTES - 32;
        let read = generation::read();
        let table = |ticket| Capture::new(
            address,
            vec![slot(NullKind::SrvBuffer, ticket); 2],
            None,
        );
        index.write(address, address + 64, |_| Ok(Some(table(3))));
        let retained = index.get(address + 32, &read).unwrap().current(&read);
        assert!(Arc::ptr_eq(&retained, &index.get(address, &read).unwrap().current(&read)));
        assert!(index.get(address + 64, &read).is_none());
        assert!(!index.write(address + 32, address + 64, |_| Err(())));
        assert!(Arc::ptr_eq(&retained, &index.get(address + 32, &read).unwrap().current(&read)));
        index.write(address + 32, address + 64, |old| {
            assert_eq!(old.unwrap().copy_ticket, 3);
            Ok(Some(table(7)))
        });
        let new = index.get(address, &read).unwrap().current(&read);
        assert!(Arc::ptr_eq(&index.get(address + 32, &read).unwrap().current(&read), &new));
        assert_eq!(new.copy_ticket, 7);
        assert_eq!(retained.slots[1].copy_ticket(), 3);
        index.write(address, address + 32, |_| Ok(None));
        assert!(index.get(address, &read).is_none());
        assert!(index.get(address + 32, &read).is_none());
    }

    #[test]
    fn index_checkout_keeps_a_displaced_pointer_while_a_reader_pins_it() {
        let base = 0x1000;
        let index = TableIndex::new(base);
        let address = base + IDENTITY_BYTES;
        let outer = generation::read();
        let read = generation::read();
        drop(outer);
        let make = |ticket| Capture::new(address, vec![slot(NullKind::SrvBuffer, ticket)], None);
        assert!(index.append_recorded(make(3)).is_ok());
        let old = index.cells[0].load(Acquire);
        assert!(index.append_recorded(make(7)).is_err());
        index.write(address, address + 32, |_| Ok(None));
        assert!(index.append_recorded(make(7)).is_ok());
        generation::collect();
        // SAFETY: this is the pointer loaded under the read epoch before checkout.
        let old = unsafe { read.pin(old) }.unwrap();
        assert_eq!(old.current(&read).copy_ticket, 3);
        assert_eq!(index.get(address, &read).unwrap().current(&read).copy_ticket, 7);
    }

    #[test]
    fn an_append_changes_only_the_recording_chunks_revision() {
        let base = 0x1000;
        let index = TableIndex::new(base);
        let address = base + IDENTITY_BYTES;
        let next = address + CHUNK_BYTES;
        let make = |address, ticket| {
            Capture::new(address, vec![slot(NullKind::SrvBuffer, ticket)], None)
        };
        assert!(index.append_recorded(make(address, 2)).is_ok());
        let epoch = index.chunks[0].epoch.load(Acquire);
        assert!(index.append_recorded(make(next, 3)).is_ok());
        assert_eq!(index.chunks[0].epoch.load(Acquire), epoch);
        assert!(index.write(address, address + 32, |_| {
            assert!(index.append_recorded(make(next + 32, 4)).is_ok());
            Ok(None)
        }));
        assert_eq!(index.count(), 2);
    }

    #[test]
    fn a_capture_keeps_binding_state_in_each_slot() {
        assert_eq!(size_of::<CapturedSlot>(), 32);
        assert_eq!(size_of::<TextureReference>(), 16);
    }

    #[test]
    fn texture_refresh_preserves_the_capture_already_selected() {
        let first = TextureReference { key: (7, 1), host_slot: 25, table_slot: 0 };
        let second = TextureReference { key: (7, 2), host_slot: 26, table_slot: 1 };
        let texture = |ticket| slot(NullKind::SrvTexture2D, ticket);
        let index = IndexedCapture::new(Capture::new(0x1000, vec![texture(11), texture(12)],
            Some(Arc::from([first, second]))));
        let read = generation::read();
        let capture = index.current(&read);
        let refreshed = Arc::new(capture.refresh(1, |reference| {
            if reference.key == first.key {
                assert_eq!(reference.host_slot, first.host_slot);
                Some(CapturedView {
                    generation: Arc::new(DescriptorGeneration {
                        view: SlotView::null(NullKind::SrvTexture2D).after_copy(41), key: 0, revision: 0,
                        kind: Kind::Texture, persistent: None, cpu_template: None, window_bytes: 0,
                    }),
                    range: super::super::MetaRecord::NONE,
                    window_view: None,
                })
            } else {
                None
            }
        }).expect("one texture generation refreshed"));
        assert!(index.replace(&capture, &refreshed));
        assert!(Arc::ptr_eq(&index.current(&read), &refreshed));
        assert!(!index.replace(&capture, &refreshed));
        assert_eq!(refreshed.address, capture.address);
        assert_eq!(refreshed.slots[0].copy_ticket(), 41);
        assert_eq!(refreshed.slots[1].copy_ticket(), 12);
        assert_eq!(capture.slots[0].copy_ticket(), 11);
        assert_eq!((capture.copy_ticket, refreshed.copy_ticket), (12, 41));
        assert!(Arc::ptr_eq(capture.textures.as_ref().unwrap(), refreshed.textures.as_ref().unwrap()));
    }

    #[test]
    fn engine_indices_cover_chunk_boundaries_and_the_final_partial_chunk() {
        let Ok(adapter) = crate::host::warp_adapter() else { return };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the software adapter.
        if unsafe { D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let heap = NativeHeap::with_directory(&device.unwrap(), NullTemplates::default(), 2).unwrap();
        for len in [1, 63, 64, 65, 129] {
            let slots = std::iter::repeat_with(|| CaptureEntry::Empty).take(len).collect::<Vec<_>>();
            let mut entries = slots.iter();
            let indices = heap.publish_indices(&mut entries).unwrap();
            assert_eq!(entries.len(), 0);
            for i in 0..len {
                assert_eq!(indices.slot(i), super::super::NULL_SLOT);
            }
        }
    }

    #[test]
    fn missing_persistent_view_in_capture_falls_back_without_poisoning_directory() {
        let Ok(adapter) = crate::host::warp_adapter() else { return };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the software adapter.
        if unsafe { D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let device = device.unwrap();
        let heap = NativeHeap::with_directory(&device, NullTemplates::default(), 2).unwrap();
        // Simulate a captured descriptor whose persistent view failed to allocate.
        let mut view = SlotView::null(NullKind::SrvBuffer);
        view.address = 0x1234_0000;
        let captured = CapturedView {
            generation: Arc::new(DescriptorGeneration {
                view, key: 1, revision: 1, kind: Kind::Shared, persistent: None, cpu_template: None, window_bytes: 0,
            }),
            range: super::super::MetaRecord::NONE,
            window_view: None,
        };
        assert!(heap.write_capture(42, captured));
        heap.commit_directory();
        assert_eq!(heap.stats().directory_exhausted, 0);
        let pinned = heap.pin_identity().expect("directory must stay publishable");
        assert_eq!(pinned.physical_slot(42), 42);
    }

    #[test]
    fn persistent_snapshot_does_not_pin_ring_chunks() {
        let Ok(adapter) = crate::host::warp_adapter() else { return };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the software adapter.
        if unsafe { D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let device = device.unwrap();
        let heap = NativeHeap::with_directory(&device, NullTemplates::default(), 2).unwrap();
        let pinned = heap.pin_tables().unwrap();
        let view = SlotView::null(NullKind::SrvBuffer);
        let mut kept = Vec::new();
        // Mix long-lived 1-slot and 4-slot persistent snapshots with transient snapshots.
        for _ in 0..32 {
            kept.push(pinned.make_persistent_snapshot(&[view.clone()]).unwrap());
            kept.push(pinned.make_persistent_snapshot(&[view.clone(), view.clone(), view.clone(), view.clone()]).unwrap());
            let transient = pinned.make_snapshot(&[view.clone(), view.clone()]).unwrap();
            drop(transient);
        }
        assert_eq!(heap.stats().exhausted, 0);
        drop(kept);
    }

    #[test]
    fn deferred_capture_batch_commits_on_next_identity_pin() {
        let Ok(adapter) = crate::host::warp_adapter() else { return };
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the software adapter.
        if unsafe { D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
            return;
        }
        let device = device.unwrap();
        let heap = NativeHeap::with_directory(&device, NullTemplates::default(), 2).unwrap();
        let mut cached = Weak::new();
        let initial = heap.pin_current(true, &mut cached).unwrap();
        assert_eq!(initial.physical_slot(50), super::super::NULL_SLOT);
        let mut view = SlotView::null(NullKind::SrvBuffer).after_copy(7);
        view.address = 0x1000;
        let persistent = heap.persistent_view(&view, (view.gpu_meta(), view.stride_word, view.address)).unwrap();
        let expected_slot = persistent.slot();
        let captured = CapturedView {
            generation: Arc::new(DescriptorGeneration {
                view, key: 1, revision: 1, kind: Kind::Shared,
                persistent: Some(persistent), cpu_template: None, window_bytes: 0,
            }),
            range: super::super::MetaRecord::NONE,
            window_view: None,
        };
        let mut batch = vec![(50, Some(captured), Some(Kind::Shared))];
        let (written, unsupported, _) = heap.write_capture_batch(&mut batch);
        assert_eq!((written, unsupported), (1, 0));
        // Cached identity read must see the pending dirty directory and refresh on pin_current.
        assert!(heap.cached_read(true, &cached).is_none());
        let updated = heap.pin_current(true, &mut cached).unwrap();
        assert_eq!(updated.physical_slot(50), expected_slot);
        assert_eq!(updated.copy_ticket(), 7);
        // Once committed, cached_read succeeds again until the next write/clear.
        assert!(heap.cached_read(true, &cached).is_some());
        heap.clear_slot_deferred(50);
        assert!(heap.cached_read(true, &cached).is_none());
        let cleared = heap.pin_current(true, &mut cached).unwrap();
        assert_eq!(cleared.physical_slot(50), super::super::NULL_SLOT);
    }
}
