//! console build streaming ABI, from the 2026-12-01 engine-layer and 2026-11-29
//! streaming audits. The storage ring's serial is distinct from the
//! texture recipe ring's address and from a DirectStorage queue sequence.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use victory_formats::texture::{Desc, Dimension, Layout};
use victory_gpu::pandora_engine_tex::{self, Resident, View, ViewScope, Write};
use victory_loader::callhook::{self, Before, IntegerReg, Regs};

const LIVE: usize = 0x9C3E108;
const OPEN: usize = 0x9C3E090;
const RING_SERIALS: usize = 0x9C3E098;
const SERIALS: usize = 0x9C3E0A0;
const OPEN_SLOT: usize = 0x9C3E0BC;
const RING_SIZE: usize = 0x9C3E0BF;
const DIRECT_REBUILDS: [usize; 2] = [0x121DF5, 0x121E82];
const LIVE_VIEW: usize = 0x4ECC4F0;
const READ: usize = 0x1941B0;
const DIRECT_READ: usize = 0x122F1B;
const RECIPE_ASSET: u64 = 0x1FFF_FFFF_FFFF_FFF8;
const CONSTRUCT: usize = 0x34BEB0;
const CONSTRUCT_BUILD: usize = 0x34BFFC;
const CONSTRUCT_VIEW: usize = 0x34C0B4;
const BUILD: usize = 0x193DE10;
const INITIAL_VIEW: usize = 0x501F530;
const PUBLISH_VIDEO: usize = 0x532F140;
const WRITE_VIDEO_ROWS: usize = 0x33A6160;
const VIDEO_ROW_UNLOCKS: [usize; 2] = [0x33A6373, 0x33A6489];
const UNLOCK_TEXTURE: usize = 0x4E8ABE0;
const UI_TEXTURE_INIT: usize = 0x186170;
const UI_TEXTURE_CREATES: [usize; 2] = [0x1862E3, 0x1560922];
const TEXTURE_CREATE_THUNK: usize = 0x5204E60;
const GLYPH_WRITE_CALL: usize = 0x71E063;
const GLYPH_WRITE: usize = 0x71E250;
const GLYPH_IMAGE_VTABLE: usize = 0x6631250;
const UI_TEXTURE_VTABLE: usize = 0x658DA80;

static IMAGE: OnceLock<usize> = OnceLock::new();
static RETURN: OnceLock<usize> = OnceLock::new();
#[cfg(feature = "diagnostics")]
type PublicationObserver = (fn(&mut Regs), fn(u64, u32, u32, u8));
#[cfg(feature = "diagnostics")]
static BENCH_OBSERVER: OnceLock<PublicationObserver> = OnceLock::new();
type SerialRange = (u64, u64);

/// Observes the streaming entry and the view presented to the native publisher.
#[cfg(feature = "diagnostics")]
pub fn set_bench_observer(enter: fn(&mut Regs), view: fn(u64, u32, u32, u8)) -> bool {
    BENCH_OBSERVER.set((enter, view)).is_ok()
}

#[derive(Clone, Copy)]
struct Publication {
    object: u64,
    live: u64,
    serials: Option<SerialRange>,
    #[cfg(feature = "diagnostics")]
    retiring: bool,
}

#[derive(Clone, Copy)]
struct RecipeRead {
    packed: u64,
    serials: SerialRange,
}

#[derive(Clone, Copy)]
struct Construction {
    object: u64,
    resident: Option<Resident>,
    glyph_atlas: bool,
}

/// The synchronous constructor may allocate a destination and call the
/// layout computer once per subresource. A supplied destination alone is
/// also used for streaming, before its recipe has issued any reads.
#[derive(Default)]
enum ConstructorWrites {
    #[default]
    Empty,
    Image { resident: Resident, written: Vec<bool> },
    Rejected,
}

impl ConstructorWrites {
    fn copied(&mut self, backing: u64, layout: Desc, bytes: u64, subresource: u32) {
        if matches!(self, Self::Empty) {
            *self = Self::Image {
                resident: Resident { backing, bytes, decoded_layout: Some(layout) },
                written: vec![false; (layout.mips * layout.depth) as usize],
            };
        }
        if let Self::Image { resident, written } = self {
            if resident.backing == backing && resident.bytes == bytes
                && resident.decoded_layout == Some(layout)
                && let Some(written) = written.get_mut(subresource as usize)
            {
                *written = true;
            } else {
                *self = Self::Rejected;
            }
        }
    }

    fn complete(self) -> Option<Resident> {
        let Self::Image { resident, written } = self else { return None };
        (!written.is_empty() && written.into_iter().all(|wrote| wrote)).then_some(resident)
    }
}

static RECIPES: OnceLock<Mutex<HashMap<u64, RecipeRead>>> = OnceLock::new();
static DEFERRED: OnceLock<Mutex<HashMap<u64, SerialRange>>> = OnceLock::new();

fn recipes() -> std::sync::MutexGuard<'static, HashMap<u64, RecipeRead>> {
    RECIPES.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

fn deferred() -> std::sync::MutexGuard<'static, HashMap<u64, SerialRange>> {
    DEFERRED.get_or_init(Mutex::default).lock().unwrap_or_else(|e| e.into_inner())
}

enum Work {
    View { previous: Option<ViewScope>, final_tier: bool },
    Construction(Option<Construction>),
    Build { object: u64, previous: Option<ConstructorWrites> },
    Video(u64),
    VideoRows(Option<Vec<pandora_engine_tex::VideoPlane>>),
    GlyphCreate(bool),
    GlyphWrite(pandora_engine_tex::GlyphPlane),
    Address,
    Layout(u64),
    FinishNull(u64),
    Serial(Option<Publication>),
    Rebuild(Option<(u64, u32)>),
    Issue,
    Recipe(u64),
    Read(u64),
    Submit(u64),
    Map,
    Retire(u64),
}

thread_local! {
    static PENDING: RefCell<Vec<(u64, Work)>> = const { RefCell::new(Vec::new()) };
    static REBUILD: Cell<Option<(u64, u32)>> = const { Cell::new(None) };
    static PUBLICATION: Cell<Option<Publication>> = const { Cell::new(None) };
    static CONSTRUCTION: Cell<Option<Construction>> = const { Cell::new(None) };
    static CONSTRUCTOR_WRITES: RefCell<Option<ConstructorWrites>> = const { RefCell::new(None) };
    static VIDEO_ROWS: RefCell<Option<Vec<pandora_engine_tex::VideoPlane>>> = const { RefCell::new(None) };
    static GLYPH_CREATE_SCOPE: Cell<bool> = const { Cell::new(false) };
    static RECIPE: Cell<u64> = const { Cell::new(0) };
    static ISSUING: Cell<u32> = const { Cell::new(0) };
    static STORAGE: Cell<u64> = const { Cell::new(0) };
    static WRITES: RefCell<Vec<Write>> = const { RefCell::new(Vec::new()) };
}

pub fn asked() -> bool {
    std::env::var_os("VICTORY_ENGINE_TEXTURES").is_some_and(|v| v == "1"
        || (cfg!(feature = "diagnostics") && v == "compare"))
}

pub(crate) fn storage_serial() -> u64 {
    STORAGE.get()
}

pub(crate) fn storage_written(address: usize, len: usize) {
    if pandora_engine_tex::active() {
        WRITES.with_borrow_mut(|out| pandora_engine_tex::written(address, len, out));
    }
}

pub(crate) fn storage_writes() -> Vec<Write> {
    WRITES.with_borrow_mut(std::mem::take)
}

/// # Safety
/// The caller has a live argument to an audited title function or a
/// validated global of the mapped image.
unsafe fn field<T: Copy>(base: u64, offset: usize) -> T {
    // SAFETY: the caller identified the field and the life of its storage.
    unsafe { ((base as usize + offset) as *const T).read_unaligned() }
}

fn global<T: Copy + Default>(rva: usize) -> T {
    let Some(&base) = IMAGE.get() else { return T::default() };
    // SAFETY: install checked the image and the range of its globals.
    unsafe { field(base as u64, rva) }
}

fn on_return(regs: &mut Regs, work: Work) {
    let Some(&stub) = RETURN.get() else { return };
    PENDING.with_borrow_mut(|pending| pending.push((regs.ret, work)));
    regs.ret = stub as u64;
}

fn construct(regs: &mut Regs) {
    release(regs.rcx);
    // The resource fixup hands the constructor its already loaded backing.
    // This scope ends before a later request can fill the same address.
    on_return(regs, Work::Construction(CONSTRUCTION.replace(Some(Construction {
        object: regs.rcx, resident: None, glyph_atlas: false,
    }))));
}

fn create(regs: &mut Regs) {
    // This constructor resolves the owner before it calls the builder.
    let glyph_atlas = GLYPH_CREATE_SCOPE.get()
        && IMAGE.get().is_some_and(|&base| {
            UI_TEXTURE_CREATES.iter().any(|&site| regs.ret == (base + site + 5) as u64)
        });
    on_return(regs, Work::Construction(CONSTRUCTION.replace(Some(Construction {
        object: 0, resident: None, glyph_atlas,
    }))));
}

fn rebuilding(regs: &mut Regs) {
    // The audited callers build a fresh resource header. +325090 can
    // reach both hooks before any view or storage publication.
    release(regs.rcx);
    let Some(mut construction) = CONSTRUCTION.get() else { return };
    if construction.object == 0 {
        if IMAGE.get().is_none_or(|&base| regs.ret != (base + CONSTRUCT_BUILD + 5) as u64) {
            return;
        }
        construction.object = regs.rcx;
        CONSTRUCTION.set(Some(construction));
        if regs.rdx != 0 {
            // SAFETY: this builder receives the constructor's resource
            // inputs in RDX. Its first field is the optional linear source.
            if unsafe { field::<u64>(regs.rdx, 0) } != 0 {
                let previous = CONSTRUCTOR_WRITES.replace(Some(ConstructorWrites::Empty));
                on_return(regs, Work::Build { object: regs.rcx, previous });
            }
        }
    } else if construction.object == regs.rcx && regs.rdx != 0 {
        // SAFETY: the fixup constructor passes its local resource inputs
        // here. Their resident address and size are supplied together.
        let resident = unsafe { Resident {
            backing: field(regs.rdx, 0x10), bytes: field(regs.rdx, 0x18), decoded_layout: None,
        } };
        construction.resident = (resident.backing != 0 && resident.bytes != 0).then_some(resident);
        CONSTRUCTION.set(Some(construction));
    }
}

pub(crate) fn constructor_copy(backing: u64, layout: &Layout, subresource: u32, copied: bool) {
    CONSTRUCTOR_WRITES.with_borrow_mut(|pending| {
        let Some(writes) = pending else { return };
        // The layout computer's XOR offsets are relative to an aligned
        // base. The SRV publisher must read the same layout at this address.
        if copied && layout.desc.dimension == Dimension::Tex2d && layout.desc.samples == 1
            && backing.is_multiple_of(layout.alignment)
        {
            writes.copied(backing, layout.desc, layout.size, subresource);
        } else {
            *writes = ConstructorWrites::Rejected;
        }
    });
}

fn backing_release(regs: &mut Regs) {
    on_return(regs, Work::Retire(regs.rcx));
}

fn destructor(regs: &mut Regs) {
    release(regs.rcx);
}

fn release(object: u64) {
    deferred().remove(&object);
    pandora_engine_tex::retire(object);
}

fn live_texture(asset: u64) -> Option<(u64, u64)> {
    let live = global::<u64>(LIVE);
    if live == 0 || asset == 0 {
        return None;
    }
    // SAFETY: RCX supplies the asset, and its 16-bit index selects a
    // 16-byte entry in the live streaming array for these callbacks.
    let (entry, object) = unsafe {
        let entry = live + 16 * u64::from(field::<u16>(asset, 6));
        (entry, field(entry, 0))
    };
    (object != 0).then_some((entry, object))
}

fn final_release(regs: &mut Regs) {
    // SAFETY: this audited entry takes the live record in RDX and
    // clears its object before returning it for the caller to destroy.
    let object = unsafe { field(regs.rdx, 0) };
    on_return(regs, Work::Retire(object));
}

fn publish(regs: &mut Regs) {
    #[cfg(feature = "diagnostics")]
    if let Some((observe, _)) = BENCH_OBSERVER.get() {
        observe(regs);
    }
    let completed = global::<u64>(SERIALS);
    // SAFETY: this is the completed recipe entry the ring walk passes to
    // the publisher, before the original call changes its backing field.
    let packed = unsafe { field::<u64>(regs.rdx, 0) };
    let recipe = recipes().remove(&regs.rdx);
    let Some((live, object)) = live_texture(regs.rcx) else { return };
    let serials = recipe
        .filter(|recipe| recipe.packed == packed && packed & RECIPE_ASSET == regs.rcx
            && recipe.serials.1 <= completed)
        .map(|recipe| recipe.serials);
    #[cfg(feature = "diagnostics")]
    tracing::debug!(target: "engine_texture_handoff", object, completed,
        recorded = ?recipe.map(|recipe| recipe.serials), serials = ?serials,
        "streaming texture recipe completed");
    if let Some(serials) = serials {
        deferred().entry(object).and_modify(|previous| {
            *previous = (previous.0.min(serials.0), previous.1.max(serials.1));
        }).or_insert(serials);
    }
    let serials = deferred().get(&object).copied();
    let publication = Publication {
        object, live, serials,
        #[cfg(feature = "diagnostics")]
        retiring: false,
    };
    on_return(regs, Work::Serial(PUBLICATION.replace(Some(publication))));
}

fn retire_tier(regs: &mut Regs) {
    if let Some((live, object)) = live_texture(regs.rcx) {
        // +121C70 can publish the surviving suffix through either the
        // wrapper or the live-table tail call before freeing the old backing.
        let serials = deferred().get(&object).copied();
        let publication = Publication {
            object, live, serials,
            #[cfg(feature = "diagnostics")]
            retiring: true,
        };
        on_return(regs, Work::Serial(PUBLICATION.replace(Some(publication))));
    }
}

fn rebuild_or_null(regs: &mut Regs) {
    // SAFETY: the checked entry is passed the live texture object.
    if unsafe { field::<u32>(regs.rcx, 8) } == 0 {
        on_return(regs, Work::FinishNull(regs.rcx));
    } else {
        // The wrapper tail-calls the populated view builder with this
        // selector. Keep the publication scoped to that actual call.
        on_return(regs, Work::Rebuild(REBUILD.replace(Some((regs.rcx, regs.r8 as u32)))));
    }
}

fn view(regs: &mut Regs) {
    if regs.rcx == 0 {
        return;
    }
    // SAFETY: the entry reads this view's owner before building the SRV.
    let object = unsafe { field(regs.rcx, 8) };
    if object == 0 {
        return;
    }
    let direct = IMAGE.get().is_some_and(|&base| {
        DIRECT_REBUILDS.iter().any(|&site| regs.ret == (base + site + 5) as u64)
    });
    // SAFETY: these are the documented texture header and its live view.
    let (scope, final_tier) = unsafe {
        let mips = field::<u8>(object, 0x42);
        let selector = regs.rdx as u32;
        let Some(first) = pandora_engine_tex::first_mip(selector, mips) else { return };
        let publication = PUBLICATION.get().filter(|publication| {
            publication.object == object && (direct || REBUILD.get() == Some((object, selector)))
        });
        #[cfg(feature = "diagnostics")]
        tracing::debug!(target: "engine_texture_handoff", object, first, levels = mips, selector,
            caller = regs.ret.saturating_sub(IMAGE.get().copied().unwrap_or(0) as u64),
            direct, retiring = ?publication.map(|p| p.retiring),
            serials = ?publication.and_then(|p| p.serials), "streaming texture view");
        // The publish and retire callbacks update the live transition
        // count before calling the builder. Keep the receipt across an
        // intermediate view until the last transition selects its tier.
        let final_tier = publication.is_some_and(|p| field::<u8>(p.live, 11) == 0);
        let scope = View {
            object, handle: field(regs.rcx, 0x18), resource: field(object, 0x20),
            mips,
            format: field(object, 0x3F), first, count: u32::from(mips) - first,
            tier_selector: selector, resident: None,
            serials: publication.and_then(|publication| publication.serials),
            initial: false,
            live_view: true,
            glyph_atlas: false,
        };
        (scope, final_tier)
    };
    #[cfg(feature = "diagnostics")]
    if let Some((_, observe)) = BENCH_OBSERVER.get() {
        observe(scope.object, scope.tier_selector, scope.first, scope.mips);
    }
    on_return(regs, Work::View { previous: pandora_engine_tex::enter_view(scope), final_tier });
}

fn video(regs: &mut Regs) {
    // The movie worker calls this after its synchronous decode or async
    // wait. The original flushes the selected decoder frame's CPU stores.
    if regs.rcx != 0 && pandora_engine_tex::cpu_publication_active() {
        on_return(regs, Work::Video(regs.rcx));
    }
}

/// # Safety
/// This is the live movie object passed to the verified flush call.
unsafe fn video_ready(movie: u64) {
    // SAFETY: the decoder's hardware-path state and current ring index are
    // the same inputs the checked flush just used.
    let (active, count, frame, owners) = unsafe {
        (field::<u8>(movie, 408) == 0 && field::<u8>(movie, 452) == 9,
            field::<u32>(movie, 88), field::<u32>(movie, 108), field::<u64>(movie, 352))
    };
    if !active || frame >= count || owners == 0 {
        return;
    }
    let buffers = 112 + frame as usize * 80;
    let planes: [Option<pandora_engine_tex::VideoPlane>; 5] = std::array::from_fn(|plane| {
        // SAFETY: the current ring entry consists of five plane records.
        let (address, present, pitch) = unsafe {
            let start = buffers + plane * 16;
            (field::<u64>(movie, start), field::<u32>(movie, start + 8), field::<u32>(movie, start + 12))
        };
        if present == 0 || address == 0 || pitch == 0 {
            return None;
        }
        // SAFETY: the flush selected this owner for the live plane. Its
        // initialized view gives the exact device descriptor handle.
        unsafe {
            let owner = field::<u64>(owners, (frame as usize * 5 + plane) * 8);
            let view = if owner != 0 { field::<u64>(owner, 0x28) } else { 0 };
            (view != 0).then(|| pandora_engine_tex::VideoPlane { handle: field(view, 0x18), address, pitch })
        }
    });
    // SAFETY: all the inputs come from this completed decoder ring entry.
    unsafe { pandora_engine_tex::publish_video_planes(planes.into_iter().flatten()) };
}

fn video_rows(regs: &mut Regs) {
    if pandora_engine_tex::cpu_publication_active() {
        let previous = VIDEO_ROWS.replace(Some(Vec::new()));
        on_return(regs, Work::VideoRows(previous));
    }
}

/// The two checked calls follow the completed row copies to the luma and
/// chroma locks. A resized plane is published by its constructor instead.
unsafe extern "C" fn video_row_unlock(regs: *mut Regs) {
    VIDEO_ROWS.with_borrow_mut(|current| {
        let Some(planes) = current else { return };
        // SAFETY: the checked call sites pass their live lock record in
        // RCX. From the lock result, the owner supplies the plane's SRV.
        unsafe {
            let lock = (*regs).rcx;
            let owner = field::<u64>(lock, 0x30);
            let view = if owner != 0 { field::<u64>(owner, 0x28) } else { 0 };
            if view != 0 {
                planes.push(pandora_engine_tex::VideoPlane {
                    handle: field(view, 0x18), address: field(lock, 0), pitch: field(lock, 8),
                });
            }
        }
    });
}

fn ui_texture_init(regs: &mut Regs) {
    if !pandora_engine_tex::cpu_publication_active() {
        return;
    }
    let Some(&base) = IMAGE.get() else { return };
    // SAFETY: the checked initializer owns the texture and its source
    // image, including when a renderer thread services the allocation.
    // The mapped glyph factory supplies this image type and usage.
    let direct = unsafe {
        let image = field::<u64>(regs.rcx, 0x30);
        image != 0 && field::<usize>(image, 0) == base + GLYPH_IMAGE_VTABLE
            && field::<u16>(regs.rcx, 0x46) == 0xC0
    };
    on_return(regs, Work::GlyphCreate(GLYPH_CREATE_SCOPE.replace(direct)));
}

/// Only the direct call uses the persistent mapped atlas plane. The other
/// call to the rectangle writer fills an intermediate software image.
unsafe extern "C" fn glyph_write(regs: *mut Regs, atlas: u64) {
    if !pandora_engine_tex::cpu_publication_active() {
        return;
    }
    let Some(&base) = IMAGE.get() else { return };
    // SAFETY: the checked call keeps the atlas slot in R14 and passes its
    // mapped plane in RCX. Only the audited image and texture types expose
    // the UI plane array and its engine texture at these offsets.
    let plane = unsafe {
        let regs = &mut *regs;
        if field::<u32>(atlas, 4) != 0 || field::<u64>(atlas, 0x20) != regs.rcx {
            return;
        }
        let image = field::<u64>(atlas, 0x58);
        if image == 0 || field::<usize>(image, 0) != base + GLYPH_IMAGE_VTABLE {
            return;
        }
        let texture = field::<u64>(image, 0x10);
        if texture == 0 || field::<usize>(texture, 0) != base + UI_TEXTURE_VTABLE || field::<u8>(texture, 0x45) != 1 {
            return;
        }
        let hardware = field::<u64>(texture, 0x60);
        let owner = if hardware != 0 { field::<u64>(hardware, 0) } else { 0 };
        let view = if owner != 0 { field::<u64>(owner, 0x28) } else { 0 };
        if view == 0 {
            return;
        }
        pandora_engine_tex::GlyphPlane {
            handle: field(view, 0x18), address: field(regs.rcx, 0x18), pitch: field(regs.rcx, 8),
            width: field(regs.rcx, 0), height: field(regs.rcx, 4),
        }
    };
    // SAFETY: the callback owns the saved registers until the thunk returns.
    on_return(unsafe { &mut *regs }, Work::GlyphWrite(plane));
}

fn view_layout(regs: &mut Regs) {
    if pandora_engine_tex::view_owner().is_some_and(|owner| owner + 0x38 == regs.rdx) {
        on_return(regs, Work::Layout(regs.rcx));
    }
}

fn view_address(regs: &mut Regs) {
    if pandora_engine_tex::view_owner() == Some(regs.rcx) {
        on_return(regs, Work::Address);
    }
}

fn initial_view(regs: &mut Regs) {
    let object = regs.rdx;
    if object == 0 || regs.r8 == 0 {
        return;
    }
    let construction = CONSTRUCTION.get().filter(|c| c.object == object);
    let resident = construction.and_then(|c| c.resident);
    let initial = ISSUING.get() != 0 && IMAGE.get().is_some_and(|&base| {
        regs.ret == (base + CONSTRUCT_VIEW + 5) as u64
    });
    // SAFETY: this constructor owns the texture and its range recipe.
    let scope = unsafe {
        let first = field(regs.r8, 4);
        let count = field(regs.r8, 8);
        View {
            object, handle: 0, resource: field(object, 0x20), first,
            mips: field(object, 0x42),
            format: field(object, 0x3F), count, tier_selector: first, resident, serials: None, initial,
            live_view: false,
            glyph_atlas: construction.is_some_and(|c| c.glyph_atlas),
        }
    };
    #[cfg(feature = "diagnostics")]
    tracing::debug!(target: "engine_texture_handoff", object,
        caller = regs.ret.saturating_sub(IMAGE.get().copied().unwrap_or(0) as u64),
        issue = ISSUING.get(), resource = scope.resource,
        first = scope.first, count = scope.count, levels = scope.mips,
        resident = resident.is_some(), "initial texture view");
    on_return(regs, Work::View { previous: pandora_engine_tex::enter_view(scope), final_tier: false });
}

fn submit(regs: &mut Regs) {
    let open = global::<u64>(OPEN);
    let serial = if open != 0 && open == regs.rdx { open_serial() } else { 0 };
    on_return(regs, Work::Submit(STORAGE.replace(serial)));
}

fn open_serial() -> u64 {
    let slot = global::<u8>(OPEN_SLOT);
    let table = global::<u64>(RING_SERIALS);
    if table == 0 || slot >= global::<u8>(RING_SIZE) {
        return 0;
    }
    // SAFETY: the issuing engine thread has an open ring slot; the
    // validated index selects the serial the completion poll will publish.
    unsafe { field(table, 8 * usize::from(slot)) }
}

fn map(regs: &mut Regs) {
    on_return(regs, Work::Map);
}

fn issue(regs: &mut Regs) {
    // SAFETY: this entry issues the live recipe range under the engine's
    // streaming lock. Reusing an entry starts a new producer lifetime.
    unsafe { clear_recipes(regs.rcx) };
    ISSUING.set(ISSUING.get() + 1);
    on_return(regs, Work::Issue);
}

fn recipe(regs: &mut Regs) {
    // The general recipe walker can issue several reads for this entry.
    on_return(regs, Work::Recipe(RECIPE.replace(regs.rdx)));
}

fn transfer_initial(regs: &mut Regs) {
    if regs.rcx != 0 && regs.rdx != 0 {
        pandora_engine_tex::transfer_initial(regs.rcx, regs.rdx);
    }
}

fn read(regs: &mut Regs) {
    let entry = RECIPE.get();
    if entry != 0 {
        on_return(regs, Work::Read(entry));
    }
}

unsafe extern "C" fn direct_read(regs: *mut Regs, entry: u64) {
    if pandora_engine_tex::active() {
        // SAFETY: the checked call-site trampoline supplies the saved
        // registers and the issuer's live recipe pointer from RBX.
        on_return(unsafe { &mut *regs }, Work::Read(entry));
    }
}

unsafe extern "C" fn returned(result: u64, slot: *mut u64) {
    let Some((back, work)) = PENDING.with_borrow_mut(Vec::pop) else {
        std::process::abort();
    };
    // SAFETY: the trampoline supplies the real return slot.
    unsafe { slot.write(back) };
    match work {
        Work::View { previous, final_tier } => {
            let joined = pandora_engine_tex::leave_view(previous);
            if final_tier && let Some(View { object, serials: Some(used), .. }) = joined {
                let mut deferred = deferred();
                if deferred.get(&object) == Some(&used) {
                    deferred.remove(&object);
                }
            }
        }
        Work::Construction(previous) => CONSTRUCTION.set(previous),
        Work::Build { object, previous } => {
            let completed = CONSTRUCTOR_WRITES.replace(previous);
            if result & 0xff != 0
                && let Some(mut construction) = CONSTRUCTION.get().filter(|c| c.object == object)
            {
                construction.resident = completed.and_then(ConstructorWrites::complete);
                CONSTRUCTION.set(Some(construction));
            }
        }
        Work::Video(movie) => {
            // SAFETY: only the verified plane flush schedules this work.
            unsafe { video_ready(movie) };
        }
        Work::VideoRows(previous) => {
            if let Some(planes) = VIDEO_ROWS.replace(previous) {
                // SAFETY: the row writer owns both textures through this
                // return and has finished updating all the locked planes.
                unsafe { pandora_engine_tex::publish_video_planes(planes) };
            }
        }
        Work::GlyphCreate(previous) => GLYPH_CREATE_SCOPE.set(previous),
        Work::GlyphWrite(plane) => {
            if result != 0 {
                // SAFETY: the writer completed its rows and the engine
                // still owns the same active mapping and its device view.
                unsafe { pandora_engine_tex::publish_glyph_atlas(plane) };
            }
        }
        Work::Address => pandora_engine_tex::view_address(result),
        Work::Layout(out) => {
            // SAFETY: the matching description builder filled this output.
            unsafe { pandora_engine_tex::view_layout(field(out, 0)) };
        }
        Work::Serial(previous) => PUBLICATION.set(previous),
        Work::Rebuild(previous) => REBUILD.set(previous),
        Work::FinishNull(object) => {
            deferred().remove(&object);
            pandora_engine_tex::null_view(object);
        }
        Work::Submit(previous) => STORAGE.set(previous),
        Work::Map => {
            if let Some(&base) = IMAGE.get() {
                crate::pandora_engine_geo::streaming_windows(base);
            }
            pandora_engine_tex::map_batch();
        }
        Work::Issue => ISSUING.set(ISSUING.get() - 1),
        Work::Recipe(previous) => RECIPE.set(previous),
        Work::Read(entry) => note_read(entry),
        Work::Retire(object) => release(object),
    }
}

fn note_read(entry: u64) {
    if global::<u64>(OPEN) == 0 {
        return;
    }
    // The read helper may submit its previous batch before opening the
    // destination lane. On return the open batch is the one it enqueued.
    let serial = open_serial();
    if serial == 0 {
        return;
    }
    // SAFETY: this recipe belongs to the issuing thread until it returns
    // from the request helper and completes the ring walk.
    let packed = unsafe { field::<u64>(entry, 0) };
    let mut recipes = recipes();
    recipes.entry(entry).and_modify(|recipe| recipe.serials.1 = serial)
        .or_insert(RecipeRead { packed, serials: (serial, serial) });
}

unsafe fn clear_recipes(batch: u64) {
    // SAFETY: caller holds the batch and its recipe ring during issue.
    let (ring, mut index, end) = unsafe {
        (field::<u64>(batch, 0x60),
         field::<u32>(batch, 0x68), field::<u32>(batch, 0x6C))
    };
    if ring == 0 {
        return;
    }
    // SAFETY: these are the recipe ring's data and capacity fields.
    let (entries, size) = unsafe { (field::<u64>(ring, 0), field::<u32>(ring, 0x10)) };
    if entries == 0 || index >= size || end >= size {
        return;
    }
    let mut recipes = recipes();
    while index != end {
        recipes.remove(&(entries + 16 * u64::from(index)));
        index = (index + 1) % size;
    }
}

macro_rules! callbacks {
    ($($callback:ident => $handler:ident),* $(,)?) => {$(
        unsafe extern "C" fn $callback(regs: *mut Regs) {
            if pandora_engine_tex::active() {
                // SAFETY: the checked trampoline supplies the saved registers.
                $handler(unsafe { &mut *regs });
            }
        }
    )*};
}

callbacks! {
    on_construct => construct,
    on_create => create,
    on_build => rebuilding,
    on_release => backing_release,
    on_destruct => destructor,
    on_final_release => final_release,
    on_publish => publish,
    on_retire_tier => retire_tier,
    on_rebuild => rebuild_or_null,
    on_view => view,
    on_video => video,
    on_video_rows => video_rows,
    on_ui_texture_init => ui_texture_init,
    on_address => view_address,
    on_layout => view_layout,
    on_initial_view => initial_view,
    on_submit => submit,
    on_map => map,
    on_issue => issue,
    on_recipe => recipe,
    on_transfer_initial => transfer_initial,
    on_read => read,
}

/// # Safety
/// The known console build image stays mapped and is quiescent throughout.
pub unsafe fn install(base: usize, size: usize) {
    const PUSH_GPRS: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
    const STORAGE_PROLOGUE: &[u8] = &[0x41, 0x56, 0x56, 0x57, 0x53];
    let hooks: &[(usize, &[u8], Before)] = &[
        (0x325090, &[0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x78], on_construct),
        (CONSTRUCT, PUSH_GPRS, on_create),
        (BUILD, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54], on_build),
        (0x41DB90, &[0x56, 0x48, 0x83, 0xEC, 0x20], on_release),
        (0x4FAFE50, &[0x56, 0x48, 0x83, 0xEC, 0x20], on_destruct),
        (0x516B5D0, &[0x41, 0x57, 0x41, 0x56, 0x56], on_final_release),
        (0x43C4BF0, &[0x56, 0x57, 0x55, 0x53, 0x0F, 0xB7, 0x41, 0x06], on_publish),
        (0x121C70, STORAGE_PROLOGUE, on_retire_tier),
        (0x555EB70, &[0x56, 0x48, 0x83, 0xEC, 0x30], on_rebuild),
        (0x4ECC510, &[0x41, 0x56, 0x56, 0x57, 0x55], on_view),
        (PUBLISH_VIDEO, &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20], on_video),
        (WRITE_VIDEO_ROWS, PUSH_GPRS, on_video_rows),
        (UI_TEXTURE_INIT, PUSH_GPRS, on_ui_texture_init),
        (0x4ECC8F0, &[0x48, 0x83, 0xEC, 0x28, 0x48, 0x89, 0xC8], on_address),
        (0x4ECC940, &[0x41, 0x57, 0x41, 0x56, 0x56], on_layout),
        (INITIAL_VIEW, &[0x41, 0x56, 0x56, 0x57, 0x55], on_initial_view),
        (0xE88F0, STORAGE_PROLOGUE, on_submit),
        (0xF2C470, &[0x55, 0x41, 0x57, 0x41, 0x56], on_map),
        (0x122CE0, PUSH_GPRS, on_issue),
        (0x43C4850, PUSH_GPRS, on_recipe),
        (0x5454CA0, &[0x41, 0x57, 0x41, 0x56, 0x56, 0x57, 0x55, 0x53], on_transfer_initial),
        (READ, &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54], on_read),
    ];
    if size < LIVE + 8 {
        tracing::warn!("engine textures: image is too small");
        return;
    }
    for site in DIRECT_REBUILDS {
        // SAFETY: the checked image size includes both call sites.
        let bytes = unsafe { std::slice::from_raw_parts((base + site) as *const u8, 5) };
        if !callhook::is_call_to(bytes, base + site, base + LIVE_VIEW) {
            tracing::warn!(rva = format_args!("{site:#x}"), "engine textures: live view branch differs");
            return;
        }
    }
    for site in VIDEO_ROW_UNLOCKS {
        // SAFETY: the checked image size includes these two call sites.
        let bytes = unsafe { std::slice::from_raw_parts((base + site) as *const u8, 5) };
        if !callhook::is_call_to(bytes, base + site, base + UNLOCK_TEXTURE) {
            tracing::warn!("engine textures: video row unlock differs");
            return;
        }
    }
    // SAFETY: the checked image includes the direct rectangle writer call.
    let bytes = unsafe { std::slice::from_raw_parts((base + GLYPH_WRITE_CALL) as *const u8, 5) };
    if !callhook::is_call_to(bytes, base + GLYPH_WRITE_CALL, base + GLYPH_WRITE) {
        tracing::warn!("engine textures: mapped atlas writer call differs");
        return;
    }
    for site in UI_TEXTURE_CREATES {
        // SAFETY: the checked image includes both UI device call sites.
        let bytes = unsafe { std::slice::from_raw_parts((base + site) as *const u8, 5) };
        if !callhook::is_call_to(bytes, base + site, base + TEXTURE_CREATE_THUNK) {
            tracing::warn!("engine textures: mapped atlas create call differs");
            return;
        }
    }
    // SAFETY: the checked image size includes the constructor's direct call.
    let bytes = unsafe { std::slice::from_raw_parts((base + CONSTRUCT_BUILD) as *const u8, 5) };
    if !callhook::is_call_to(bytes, base + CONSTRUCT_BUILD, base + BUILD) {
        tracing::warn!("engine textures: constructor build call differs");
        return;
    }
    // SAFETY: this constructor call is in the checked image.
    let bytes = unsafe { std::slice::from_raw_parts((base + CONSTRUCT_VIEW) as *const u8, 5) };
    if !callhook::is_call_to(bytes, base + CONSTRUCT_VIEW, base + INITIAL_VIEW) {
        tracing::warn!("engine textures: constructor view call differs");
        return;
    }
    // SAFETY: the checked image size includes the direct read call site.
    let bytes = unsafe { std::slice::from_raw_parts((base + DIRECT_READ) as *const u8, 5) };
    if !callhook::is_call_to(bytes, base + DIRECT_READ, base + READ) {
        tracing::warn!("engine textures: direct recipe read differs");
        return;
    }
    for &(rva, bytes, _) in hooks {
        // SAFETY: the checked window is inside the mapped image.
        if rva + bytes.len() > size || unsafe {
            std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) != bytes
        } {
            tracing::warn!(rva = format_args!("{rva:#x}"), "engine textures: hook signature differs");
            return;
        }
    }
    let Ok(stub) = callhook::after_stub(returned) else {
        tracing::warn!("engine textures: could not make the return stub");
        return;
    };
    let _ = IMAGE.set(base);
    let _ = RETURN.set(stub);
    for &(rva, bytes, callback) in hooks {
        // SAFETY: whole position-independent entry instructions verified
        // above. The caller keeps the original title code quiescent.
        if let Err(error) = unsafe { callhook::hook_entry(base + rva, bytes, callback) } {
            tracing::warn!(%error, rva = format_args!("{rva:#x}"), "engine textures: hook installation failed");
            return;
        }
    }
    // SAFETY: the verified issuer keeps the current recipe in RBX at this
    // call; install runs before any title thread can enter the image.
    if let Err(error) = unsafe {
        callhook::redirect_call_with_register(base + DIRECT_READ, base + READ, IntegerReg::Bx, direct_read)
    } {
        tracing::warn!(%error, "engine textures: direct recipe read hook failed");
        return;
    }
    for site in VIDEO_ROW_UNLOCKS {
        // SAFETY: the call sites were checked above, while no title thread
        // can enter the writer. It passes the same lock to the original.
        if let Err(error) = unsafe { callhook::redirect_call(base + site, base + UNLOCK_TEXTURE, video_row_unlock) } {
            tracing::warn!(%error, "engine textures: video row unlock hook failed");
            return;
        }
    }
    // SAFETY: this verified call preserves the direct atlas slot in R14.
    if let Err(error) = unsafe {
        callhook::redirect_call_with_register(base + GLYPH_WRITE_CALL, base + GLYPH_WRITE, IntegerReg::R14, glyph_write)
    } {
        tracing::warn!(%error, "engine textures: mapped atlas writer hook failed");
        return;
    }
    let replace = std::env::var_os("VICTORY_ENGINE_TEXTURES").is_some_and(|v| v == "1");
    pandora_engine_tex::enable(replace);
    tracing::info!(replace, "engine texture publication hooks installed");
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn constructor_copies_certify_only_a_complete_image_of_one_backing() {
        let layout = Desc {
            dimension: Dimension::Tex2d, width: 64, height: 64, depth: 2, mips: 2,
            element_bytes: 4, block: 1, samples: 1, swizzle: victory_formats::texture::Swizzle::LINEAR,
        };
        let mut partial = ConstructorWrites::default();
        for sub in [0, 1, 2, 2] {
            partial.copied(0x10000, layout, 65536, sub);
        }
        assert!(partial.complete().is_none());

        let mut changed = ConstructorWrites::default();
        changed.copied(0x20000, layout, 65536, 0);
        for sub in 0..4 {
            changed.copied(0x10000, layout, 65536, sub);
        }
        assert!(changed.complete().is_none());

        let mut fresh = ConstructorWrites::default();
        for sub in [2, 0, 3, 1] {
            fresh.copied(0x10000, layout, 65536, sub);
        }
        let resident = fresh.complete().unwrap();
        assert_eq!((resident.backing, resident.bytes, resident.decoded_layout), (0x10000, 65536, Some(layout)));
    }
}
