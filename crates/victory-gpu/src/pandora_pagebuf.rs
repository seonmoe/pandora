//! The title's buffers in its page pool as reserved buffers over the tile
//! pool of `crate::pandora_pagetiles` (`VICTORY_PAGEPOOL_NATIVE=1`; on with
//! `VICTORY_NATIVE=1` unless `VICTORY_PAGEPOOL_NATIVE=0`; it needs
//! `VICTORY_TILES`, whose pool, page notes and ordering it uses).
//!
//! The title streams geometry (and other buffers) into physical pages of
//! its page pool (`+0x1E6C110`, `XMemAllocatePhysicalPages`) and maps them
//! into its graphics window, where draws read them by address. Before this,
//! a 4 MiB window of such memory had a host copy (RAM, and a side on the
//! card) brought up to date at every submission that read it: the guards
//! on the page views told which pages changed, and the changed bytes went
//! up again (30-60 MB a frame in run N139-I5D, the largest copy left).
//!
//! Here such a window (`crate::shadow`, `made_window`) is a reserved buffer
//! whose 64 KiB tiles map the pool's tiles, one pool tile per title page,
//! keyed by the page (and [`crate::pandora_pagetiles::LINEAR`], so a texture that
//! converted the same page keeps its own tile): a page under two windows
//! is one tile in the card's memory. What a PC backend does with streamed
//! data, it does once:
//! - A page's bytes go into its pool tile when it is published, as they
//!   are (a buffer's bytes are linear: no detile), 64 KiB copied once: when
//!   the tile is first mapped, and again only when a writer the runtime
//!   knows of wrote the page (DirectStorage's page lists and the asset
//!   loader's writeback make it certain; a copy or file read of ours makes
//!   it written; [`crate::pandora_pagetiles::Core::sync_linear`]).
//! - A change of the title's mappings (`XMemMapPhysicalPages`, scatter, the
//!   queue's `CopyPageMappingsBatchX`) is a change of tile mappings
//!   (`UpdateTileMappings`), no bytes moved for a page whose tile holds it.
//! - Both are done at submission, after each list's steps, for every window
//!   with noted tiles ([`drain`]): the tile calls go to the queue just
//!   before that list (`crate::pandora_pagetiles::send_ordered`). The lane captures
//!   page contents before later writes are applied. A recording worker packs
//!   those snapshots into mapped upload slabs and records the copies through a writer
//!   (a reserved buffer of ours whose tiles are mapped onto those pool
//!   tiles for the copy), so the windows' own buffers never change state.
//!   An aliasing barrier ends the copies.
//! - The window is `gpu_resident`: no refresh, no guard, no write watch, no
//!   compare, nothing sent at use; the lists keep its buffer alive.
//!
//! The reservation owns the GPU window before the first page is mapped.
//! Each tile maps one physical page, including clipped views that address
//! that page at the same alignment. A later XMem mapping can fill a hole
//! without replacing the resource named by existing descriptors.
//!
//! What it trusts (the title's protocol, as the streamed textures do): the
//! title's CPU does not write a page it streamed without one of the writers
//! above. `VICTORY_PAGEPOOL_VERIFY=1` reads back a sample of the pages
//! copied and, once a frame, of a tile held from before, and compares them
//! with the page in RAM after the list ran ([`Published`]).
//!
//! shortcut: as for the streamed textures, the mappings follow the title's
//! views as they are when a list is submitted; what shaders write into such
//! a window stays on the card (the page pool had no copy back in N139-I5D).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;

use crate::pandora_pagetiles::{Heap, Page, Pool, Read, TilePlan};
#[cfg(test)]
use crate::pandora_pagetiles::TileCall;

/// A tile, and a title page: 64 KiB.
const TILE: u64 = 64 << 10;

/// `VICTORY_PAGEPOOL_NATIVE=1`, or `VICTORY_NATIVE=1` without
/// `VICTORY_PAGEPOOL_NATIVE=0`; with `VICTORY_TILES` (the pool and the page
/// notes are its).
pub(crate) fn enabled() -> bool {
    let on = crate::asked_for!("VICTORY_PAGEPOOL_NATIVE", crate::asked_for!("VICTORY_NATIVE")) && crate::pandora_pagetiles::on();
    static SAID: std::sync::Once = std::sync::Once::new();
    if on {
        SAID.call_once(|| tracing::info!("page-pool buffers are reserved buffers over the pool's tiles (VICTORY_PAGEPOOL_NATIVE)"));
    }
    on
}

/// Whether the card has reserved buffers whose tiles without memory read
/// zeros (tiled resources tier 2). The buffers' tiles are in heaps of their
/// own (buffers only), apart from the textures'.
fn tiles_tier_2(device: &ID3D12Device) -> bool {
    let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
    // SAFETY: a plain query into a structure of ours of its size.
    let asked = unsafe {
        device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32)
    };
    asked.is_ok() && options.TiledResourcesTier.0 >= D3D12_TILED_RESOURCES_TIER_2.0
}

/// [`tiles_tier_2`] of the host's card, asked once.
fn usable(device: &ID3D12Device) -> bool {
    static USABLE: OnceLock<bool> = OnceLock::new();
    *USABLE.get_or_init(|| {
        let usable = tiles_tier_2(device);
        if !usable {
            tracing::warn!("VICTORY_PAGEPOOL_NATIVE: tiled resources tier 2 is required");
        }
        usable
    })
}

fn number(name: &str, default: u64) -> u64 {
    std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default)
}

/// The most bytes of pages one submission's lists copy before the rest is
/// left for the next (`VICTORY_PAGEPOOL_BUDGET_KB`; 0, the default, no
/// limit: a page left for later shows what its tile held before, which for
/// geometry is worse than the time).
fn budget_bytes() -> u64 {
    static BUDGET: OnceLock<u64> = OnceLock::new();
    *BUDGET.get_or_init(|| number("VICTORY_PAGEPOOL_BUDGET_KB", 0) << 10)
}

/// `VICTORY_PAGEPOOL_VERIFY=1`: a sample of the pages copied (and once a
/// frame a pool tile held from before) is read back and compared with the
/// page in RAM after the list ran ([`Published`]).
pub(crate) fn verify() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled() && std::env::var_os("VICTORY_PAGEPOOL_VERIFY").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_PAGEPOOL_VERIFY: page-pool tiles are read back and compared with the pages in RAM");
        }
        on
    })
}

// ---------------------------------------------------------------- meters

/// Since the start: windows alive (0), made (1); pages copied (2) and their
/// bytes (3), of them pages no writer told of (4) and pages told written by
/// another writer than DirectStorage's lists and the asset loader (5);
/// mapping changes (6), `UpdateTileMappings` calls of the windows (7),
/// unused (8); tiles looked at that show no page (9), tiles without a
/// pool tile (10), failed reads (11), tiles mapped onto a pool tile that held
/// their page (12), copies left for a later submission (13); submissions
/// whose lists' steps found work (14) and the microseconds of it on the
/// submitting thread (15); shader writes into such windows left on the
/// card (16) and their bytes (17); with `VICTORY_PAGEPOOL_VERIFY=1`: tiles
/// copied and read back (18), of them differing from the bytes copied (19),
/// differing from the page in RAM after the list ran (20), of those whose
/// page changed since it was read (21); tiles held from before read back
/// (22) and differing from the page in RAM (23); frames (25, at each line);
/// the title's unlocks of page-pool
/// memory (26) and the pages they published (27); its locks of page-pool
/// memory still open at a submission, republished (28) and their pages (29);
/// open locks let go as their record names another range (30); with
/// `VICTORY_PAGEPOOL_VERIFY=1`, tiles that differ from RAM although nothing
/// was told of their page since it was read (31), of them held ones (32);
/// with `VICTORY_PAGEPOOL_CATCH=1`, writes caught on such pages (33); pages
/// published by the title's file reads (34); with
/// `VICTORY_PAGEPOOL_VERIFY_ALL=1`, whole windows read back: windows (35),
/// tiles (36), tiles as RAM (37), tiles without memory where the title
/// shows a page (38), tiles with memory where it shows none (39), tiles that
/// differ from RAM, their page told since (40) or not (41); tiles over a
/// streamed texture's page, left to the texture (42); pages copied into a
/// new pool tile (43).
pub(crate) static STATS: [AtomicU64; 44] = [const { AtomicU64::new(0) }; 44];

/// The longest a submission's page-pool work took on the submitting thread
/// since the last line (microseconds).
static WORST: AtomicU64 = AtomicU64::new(0);

/// Shaders were declared to write `len` bytes of a page-pool window: left
/// on the card (the title's CPU does not read the page pool back).
pub(crate) fn gpu_written(len: u64) {
    STATS[16].fetch_add(1, Relaxed);
    STATS[17].fetch_add(len, Relaxed);
}

/// For the log, with the streamed textures' lines.
pub(crate) fn status(frames: f64) {
    // (The old path's classes with the switch off too: that is when it runs.)
    #[cfg(feature = "diagnostics")]
    legacy_line(frames.max(1.0));
    if !enabled() {
        return;
    }
    static BEFORE: [AtomicU64; 44] = [const { AtomicU64::new(0) }; 44];
    STATS[25].store(crate::frame::current(), Relaxed);
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Relaxed)).collect();
    let d: Vec<u64> = s.iter().zip(&BEFORE).map(|(&now, before)| now - before.swap(now, Relaxed).min(now)).collect();
    let frames = if d[25] > 0 { d[25] as f64 } else { frames.max(1.0) };
    let per = |n: u64| n as f64 / frames;
    let (mapped, slots) = {
        let core = crate::pandora_pagetiles::core();
        (core.linear_mapped, core.linear_slots)
    };
    tracing::info!(
        "page-pool buffers over the pool's tiles (VICTORY_PAGEPOOL_NATIVE): {} windows alive ({} made), {} tiles mapped, {} pool \
         tiles ({} MB); per frame: {:.1} pages copied ({:.2} MB; {:.1} into new pool tiles, {:.1} of pages no writer told of, \
         {:.1} of pages written by others), {:.1} tiles over texture pages left to the textures, {:.1} mapping changes in {:.1} + {:.1} UpdateTileMappings calls (windows + writer), {:.1} tiles kept, {:.1} \
         showing no page, {:.2} without a pool tile, {:.2} failed reads, {:.2} left for later; {:.1} submissions with work, \
         {:.3} ms on the submitting thread, the longest {:.2} ms; shader writes left on the card {:.1} ({:.2} MB); verified {} tiles: {} differ from the bytes copied, {} from the \
         page in RAM after the list ran ({} changed since they were read); held tiles read back {}, {} differ from RAM; of the \
         differing, nothing told since the read: {} ({} held); the title's unlocks per frame {:.1} publishing {:.1} pages, \
         locks open at a submission {:.1} republishing {:.1} pages, {} let go as stale; pages of file reads {:.1}; writes \
         caught {}",
        s[0],
        s[1],
        mapped,
        slots,
        (slots * TILE) >> 20,
        per(d[2]),
        per(d[3]) / 1e6,
        per(d[43]),
        per(d[4]),
        per(d[5]),
        per(d[42]),
        per(d[6]),
        per(d[7]),
        0.0,
        per(d[12]),
        per(d[9]),
        per(d[10]),
        per(d[11]),
        per(d[13]),
        per(d[14]),
        per(d[15]) / 1000.0,
        WORST.swap(0, Relaxed) as f64 / 1000.0,
        per(d[16]),
        per(d[17]) / 1e6,
        d[18],
        d[19],
        d[20],
        d[21],
        d[22],
        d[23],
        d[31],
        d[32],
        per(d[26]),
        per(d[27]),
        per(d[28]),
        per(d[29]),
        d[30],
        per(d[34]),
        d[33],
    );
    if d[35] > 0 {
        tracing::info!(
            windows = d[35],
            tiles = d[36],
            as_ram = d[37],
            unmapped_with_a_page = d[38],
            mapped_without_a_page = d[39],
            differ_told_since = d[40],
            differ_untold = d[41],
            "VICTORY_PAGEPOOL_VERIFY_ALL: every tile of sampled windows read back and compared with RAM"
        );
    }
    {
        let core = crate::pandora_pagetiles::core();
        let (heaps, used) = core.buffer_pool.bytes();
        let cooling = core.buffer_pool.cooling();
        drop(core);
        let take = |a: &AtomicU64| a.swap(0, Relaxed);
        let calls = &crate::pandora_pagetiles::TILE_CALLS;
        let recheck = &crate::pandora_pagetiles::RECHECK;
        tracing::info!(
            heaps_mb = heaps >> 20,
            used_mb = used >> 20,
            cooling_tiles = cooling,
            heaps_made = take(&HEAPS_MADE[0]),
            heap_ms = take(&HEAPS_MADE[1]) as f64 / 1000.0,
            heap_longest_ms = take(&HEAPS_MADE[2]) as f64 / 1000.0,
            tile_calls_per_frame = per(take(&calls[0])),
            tile_call_ms_per_frame = per(take(&calls[1])) / 1000.0,
            tile_call_batch_longest_ms = take(&calls[2]) as f64 / 1000.0,
            texture_rechecks_per_frame = per(take(&recheck[0])),
            recheck_tiles_per_frame = per(take(&recheck[1])),
            recheck_ms_per_frame = per(take(&recheck[2])) / 1000.0,
            recheck_longest_ms = take(&recheck[3]) as f64 / 1000.0,
            "page-pool buffers: pool heaps (made off the pool's lock), UpdateTileMappings on the queue (textures' and buffers'), \
             rechecks of buffer tiles as streamed textures come and go"
        );
    }
    tracing::info!(
        locks = per(HOOK_CALLS[0].swap(0, Relaxed)),
        unlocks = per(HOOK_CALLS[1].swap(0, Relaxed)),
        "page-pool buffers: the title's buffer locks and unlocks per frame, all memory (the page pool's are on the line above)"
    );
    #[cfg(feature = "diagnostics")]
    catch_line();
}

// --------------------------------------------------------------- windows

/// A window of page-pool memory made a reserved buffer over the pool
/// (held by its `crate::shadow::Shadow`): its tiles are given back when it
/// goes (nothing names its buffer then: the window is let go only when no
/// list and no slot holds it, and retired past the submissions running).
pub(crate) struct Window {
    id: u64,
    required: Option<Box<[AtomicU64]>>,
}

impl Window {
    pub(crate) fn require(&self, from: u64, to: u64) {
        let Some(required) = &self.required else { return };
        if from >= to {
            return;
        }
        let first = from / TILE;
        let last = to.div_ceil(TILE);
        let words = (first / 64..last.div_ceil(64)).map(|word| {
            let lo = first.saturating_sub(word * 64);
            let hi = last.saturating_sub(word * 64).min(64);
            (word, (u64::MAX << lo) & (u64::MAX >> (64 - hi)))
        });
        if words.clone().all(|(word, mask)| {
            required[word as usize].load(std::sync::atomic::Ordering::Acquire) & mask == mask
        }) {
            return;
        }
        let mut core = crate::pandora_pagetiles::core();
        for (word, mask) in words {
            let observed = &required[word as usize];
            let mut missing = mask & !observed.load(Relaxed);
            while missing != 0 {
                let bit = missing.trailing_zeros();
                let tile = word as u32 * 64 + bit;
                core.require_linear(self.id, tile..tile + 1);
                missing &= missing - 1;
            }
            observed.fetch_or(mask, std::sync::atomic::Ordering::Release);
        }
    }
}

impl Drop for Window {
    fn drop(&mut self) {
        WINDOWS.lock().unwrap_or_else(|e| e.into_inner()).remove(&self.id);
        let mut core = crate::pandora_pagetiles::core();
        core.remove(self.id, crate::pandora_pagetiles::clock());
        drop(core);
        STATS[0].fetch_sub(1, Relaxed);
    }
}

/// The windows' buffers by their number in the pool's books.
static WINDOWS: std::sync::LazyLock<Mutex<HashMap<u64, ID3D12Resource>>> = std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

#[cfg(feature = "diagnostics")]
pub(crate) fn probe_window_id(buffer: &ID3D12Resource) -> Option<u64> {
    use windows::core::Interface;
    WINDOWS.lock().unwrap_or_else(|e| e.into_inner()).iter()
        .find_map(|(&id, held)| (held.as_raw() == buffer.as_raw()).then_some(id))
}

/// Whether any window was made (asked before the pool's lock).
static ANY: AtomicBool = AtomicBool::new(false);

fn resolve(at: u64) -> Option<Page> {
    crate::inplace::buffer_tile(usize::try_from(at).ok()?)
}

/// A buffer of `bytes` without memory (its tiles are mapped later).
pub(crate) fn reserved_buffer(device: &ID3D12Device, bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; the out pointer is ours.
    unsafe { device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COMMON, None, &mut out) }.ok()?;
    out
}

/// The page reservation containing an actual view request, before shadow
/// window rounding or speculative root-view reach is added.
pub(crate) fn reservation(start: u64, end: u64) -> Option<(u64, u64)> {
    if !enabled() || start >= end {
        return None;
    }
    let (base, limit) = crate::watch::placeholder_bounds(start as usize, end as usize)?;
    // H2, the TR pool and the shared buffer have their own backings.
    if crate::pandora_unified::overlaps(start as usize, (end - start) as usize)
        || crate::pandora_tr::contains(start as usize)
        || crate::pandora_shared_native::contains(start as usize, 1)
    {
        return None;
    }
    let (lo, hi) = crate::pandora_engine_address::canonical(start, end);
    if !crate::pandora_engine_address::streaming(lo, hi)
        && matches!(crate::inplace::cover(start as usize, 1), crate::inplace::Cover::None)
    {
        return None;
    }
    Some((base as u64, limit as u64))
}

/// For `crate::shadow` (a window of title memory outside buffers, about to
/// be made): a reserved buffer over the pool for `[start, start + len)` if
/// it lies in the runtime's page reservations and can be one, with the
/// window that keeps its tiles in the pool's books.
pub(crate) fn window(start: u64, len: u64) -> Option<(ID3D12Resource, Window)> {
    if !start.is_multiple_of(TILE) || !len.is_multiple_of(TILE) || len / TILE > u64::from(u32::MAX) {
        return None;
    }
    let tiles = (len / TILE) as u32;
    let host = crate::host::host()?;
    if !usable(&host.device) {
        return None;
    }
    let creating = crate::timeline::span("creating a page-pool window");
    let buffer = reserved_buffer(&host.device, len, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)?;
    creating.end();
    crate::host::name(&buffer, || format!("title memory {start:#x}+{len:#x} over the page pool's tiles"));
    static NEXT: AtomicU64 = AtomicU64::new(1);
    // (Apart from the streamed textures' numbers: high.)
    let id = (1 << 62) | NEXT.fetch_add(1, Relaxed);
    WINDOWS.lock().unwrap_or_else(|e| e.into_inner()).insert(id, buffer.clone());
    let (lo, hi) = crate::pandora_engine_address::canonical(start, start + len);
    let eager = !crate::pandora_engine_address::active() || !crate::pandora_engine_address::streaming(lo, hi);
    crate::pandora_pagetiles::core().add_linear(id, start, tiles, eager);
    crate::pandora_pagetiles::mirrored_now();
    ANY.store(true, Relaxed);
    STATS[0].fetch_add(1, Relaxed);
    STATS[1].fetch_add(1, Relaxed);
    let required = (!eager).then(|| (0..tiles.div_ceil(64)).map(|_| AtomicU64::new(0)).collect());
    Some((buffer, Window { id, required }))
}

// ------------------------------------------------------------ the copies

/// A placed buffer over a kept buffer-pool heap.
/// Int16's rotation trace recorded 32 writer mapping calls per frame: the
/// prelude mapped the same physical tiles into temporary writer positions
/// to reach them. A writer can address the heap's tiles directly. Only the
/// reserved windows that the title uses need queue mapping calls.
pub(crate) fn make_writer(device: &ID3D12Device, heap: &ID3D12Heap) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: u64::from(crate::pandora_pagetiles::BUFFER_HEAP_TILES) * TILE,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut writer = None;
    // SAFETY: the heap was created for these tiles and accepts buffers.
    // Aliased accesses are ordered by the graphics queue and the prelude's
    // aliasing barriers, with buffer data inherited across the aliases.
    if let Err(error) = unsafe { device.CreatePlacedResource(heap, 0, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut writer) } {
        tracing::warn!(%error, "VICTORY_PAGEPOOL_NATIVE: no placed writer for a new page-pool heap");
        return None;
    }
    if let Some(writer) = &writer {
        crate::host::name(writer, || "the page pool's heap writer".into());
    }
    writer
}

/// Upload memory for [`UPLOAD_TILES`] pages.
struct Upload {
    buffer: ID3D12Resource,
    data: *mut u8,
}

// SAFETY: a buffer of the device and its mapping, written only by the
// holder of the chunk.
unsafe impl Send for Upload {}

const UPLOAD_TILES: u32 = 32;

/// Chunks no submission holds, and how many are kept at most.
static SPARE: Mutex<Vec<Upload>> = Mutex::new(Vec::new());
const SPARE_MOST: usize = 32;

/// A chunk: a spare one if `pooled` (the host's device; tests make their own).
fn upload(device: &ID3D12Device, pooled: bool) -> Option<Upload> {
    if pooled && let Some(u) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        return Some(u);
    }
    let buffer = plain_buffer(device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ, u64::from(UPLOAD_TILES) * TILE)?;
    let mut data = std::ptr::null_mut();
    // SAFETY: a CPU-visible buffer of our own, mapped for as long as it lives.
    unsafe { buffer.Map(0, None, Some(&mut data)) }.ok()?;
    Some(Upload { buffer, data: data.cast() })
}

const SNAPSHOT_BYTES: usize = UPLOAD_TILES as usize * TILE as usize;
static SNAPSHOTS: Mutex<Vec<Box<[u8]>>> = Mutex::new(Vec::new());

fn plain_buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, state: D3D12_RESOURCE_STATES, bytes: u64) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain creation; the out pointer is ours.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.ok()?;
    out
}

/// Reads `page` (64 KiB) into `dst` through our view of its section, by the
/// kernel (it fails, not faults, if the section went meanwhile).
fn read_page(page: Page, dst: &mut [u8]) -> bool {
    let Some(at) = crate::inplace::section_view(page.0, page.1, TILE as usize) else {
        return false;
    };
    crate::host::read_into(at as *const u8, dst)
}

/// Pages copied or tiles read back at most per submission's list
/// (`VICTORY_PAGEPOOL_VERIFY=1`).
const VERIFY_MOST: usize = 4;

/// A tile read back for [`verify`]: its place in the writers, its page, and
/// the bytes copied into it (none for a tile held from before).
struct Check {
    k: u32,
    page: Page,
    at: u64,
    bytes: Option<Vec<u8>>,
    /// The generation of what was told of the page when it was read (or
    /// sampled): one that is the same after the list ran, with the tile
    /// differing from RAM, is a write nobody told of.
    generation: Option<u64>,
}

struct WriterUse {
    buffer: ID3D12Resource,
    copied: bool,
}

/// The pages a list's prelude copies into their pool tiles (and the tiles
/// it reads back): held by the list until it is reset, when the card has
/// run it.
pub(crate) struct Published {
    snapshots: Vec<Box<[u8]>>,
    uploads: Vec<Upload>,
    /// Per page: its upload, its tile there, and its pool tile.
    copies: Vec<(u32, u32, (u32, u32))>,
    /// Pool tiles only read back (held from before).
    samples: Vec<(u32, u32)>,
    /// The heap writers this publication uses, indexed by heap number.
    writers: Vec<Option<WriterUse>>,
    checking: bool,
    checks: Vec<Check>,
    back: Option<ID3D12Resource>,
    /// The chunks are the host's, kept spare when the list is reset.
    pooled: bool,
    /// `VICTORY_PAGEPOOL_VERIFY_ALL=1`: a whole window read back.
    whole: Option<Whole>,
    #[cfg(feature = "diagnostics")]
    pub(crate) geometry: Vec<crate::pandora_engine_geo::Comparison>,
    #[cfg(feature = "diagnostics")]
    pub(crate) gd_checks: Vec<crate::draw::pandora_gdprobe::Snapshot>,
}

/// A window read back whole after the prelude's copies: its buffer, first
/// address and bytes, per tile the page its pool tile holds and what was
/// told of it then, and the read-back buffer.
struct Whole {
    id: u64,
    buffer: ID3D12Resource,
    base: u64,
    tiles: Vec<Option<(Page, Option<u64>)>>,
    back: Option<ID3D12Resource>,
}

// SAFETY: D3D12 objects (free-threaded) and the chunks, which only the
// holder writes.
unsafe impl Send for Published {}
// SAFETY: as above; nothing is changed through a shared reference.
unsafe impl Sync for Published {}

struct DeferredCopy {
    index: u32,
    tile: u32,
    src: usize,
    check: Option<usize>,
}

impl Published {
    pub(crate) fn new(checking: bool) -> Published {
        Published {
            snapshots: Vec::new(),
            uploads: Vec::new(),
            copies: Vec::new(),
            samples: Vec::new(),
            writers: Vec::new(),
            checking,
            checks: Vec::new(),
            back: None,
            pooled: false,
            whole: None,
            #[cfg(feature = "diagnostics")]
            geometry: Vec::new(),
            #[cfg(feature = "diagnostics")]
            gd_checks: Vec::new(),
        }
    }

    /// [`Published::new`] on the host's device: its chunks are kept spare.
    fn host(checking: bool) -> Published {
        let mut p = Published::new(checking);
        p.pooled = true;
        p
    }

    /// Bytes of pages copied.
    pub(crate) fn bytes(&self) -> u64 {
        self.copies.len() as u64 * TILE
    }

    fn tiles(&self) -> usize {
        self.copies.len() + self.samples.len()
    }

    /// The page of title address `at`, whose pool tile is `place`, put into
    /// the copies (`fill` writes its 64 KiB); false if no upload memory could
    /// be had or `fill` failed.
    pub(crate) fn add_with(&mut self, place: (u32, u32), page: Page, at: u64, fill: &mut dyn FnMut(&mut [u8]) -> bool) -> bool {
        let k = self.copies.len() as u32;
        let (index, tile) = (k / UPLOAD_TILES, k % UPLOAD_TILES);
        let idx = index as usize;
        let total = self.uploads.len() + self.snapshots.len();
        if total == idx {
            let direct = if self.pooled && self.snapshots.is_empty() {
                SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop()
            } else {
                None
            };
            if let Some(u) = direct {
                self.uploads.push(u);
            } else {
                let slab = SNAPSHOTS.lock().unwrap_or_else(|e| e.into_inner()).pop()
                    .unwrap_or_else(|| vec![0; SNAPSHOT_BYTES].into_boxed_slice());
                self.snapshots.push(slab);
            }
        }
        let offset = tile as usize * TILE as usize;
        let dst: &mut [u8] = if idx < self.uploads.len() {
            // SAFETY: `self.uploads[idx]` is exclusively owned by `self` until
            // submission and mapped for `UPLOAD_TILES * TILE` bytes.
            unsafe { std::slice::from_raw_parts_mut(self.uploads[idx].data.add(offset), TILE as usize) }
        } else {
            &mut self.snapshots[idx - self.uploads.len()][offset..][..TILE as usize]
        };
        if !fill(dst) {
            return false;
        }
        self.copies.push((index, tile, place));
        if self.checking && self.checks.len() < VERIFY_MOST {
            self.checks.push(Check { k, page, at, bytes: Some(dst.to_vec()), generation: None });
        }
        true
    }

    /// Reserves an upload/snapshot slot for `page` after confirming its section
    /// view exists, deferring the 64 KiB `read_into` copy until `pandora_pagetiles`
    /// `CORE` is released.
    fn reserve_page(&mut self, place: (u32, u32), page: Page, at: u64) -> Option<DeferredCopy> {
        let src = crate::inplace::section_view(page.0, page.1, TILE as usize)?;
        let k = self.copies.len() as u32;
        let (index, tile) = (k / UPLOAD_TILES, k % UPLOAD_TILES);
        let idx = index as usize;
        let total = self.uploads.len() + self.snapshots.len();
        if total == idx {
            let direct = if self.pooled && self.snapshots.is_empty() {
                SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop()
            } else {
                None
            };
            if let Some(u) = direct {
                self.uploads.push(u);
            } else {
                let slab = SNAPSHOTS.lock().unwrap_or_else(|e| e.into_inner()).pop()
                    .unwrap_or_else(|| vec![0; SNAPSHOT_BYTES].into_boxed_slice());
                self.snapshots.push(slab);
            }
        }
        self.copies.push((index, tile, place));
        let check = if self.checking && self.checks.len() < VERIFY_MOST {
            let ci = self.checks.len();
            self.checks.push(Check { k, page, at, bytes: None, generation: None });
            Some(ci)
        } else {
            None
        };
        crate::pandora_pagetiles::page_pool_sent(at as usize, TILE as usize);
        Some(DeferredCopy { index, tile, src, check })
    }

    /// Executes deferred 64 KiB page copies off the `CORE` lock, fanning out
    /// across worker threads when a submission carries a batch of pages.
    fn finish_copies(&mut self, deferred: &[DeferredCopy]) {
        if deferred.is_empty() {
            return;
        }
        let mut bases = Vec::with_capacity(self.uploads.len() + self.snapshots.len());
        for u in &self.uploads {
            bases.push(u.data as usize);
        }
        for s in &mut self.snapshots {
            bases.push(s.as_mut_ptr() as usize);
        }
        crate::shadow::wide_each_scoped(deferred.len(), 4, &|lo, hi| {
            for copy in &deferred[lo..hi] {
                let dst_ptr = (bases[copy.index as usize] + copy.tile as usize * TILE as usize) as *mut u8;
                // SAFETY: each `DeferredCopy` owns a distinct `(index, tile)`
                // 64 KiB slot in `self.uploads` or `self.snapshots`; no slab
                // is mutated or reallocated while this scoped pass runs.
                let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, TILE as usize) };
                if !crate::host::read_into(copy.src as *const u8, dst) {
                    dst.fill(0);
                    STATS[11].fetch_add(1, Relaxed);
                }
            }
        });
        if self.checking {
            for copy in deferred {
                if let Some(ci) = copy.check {
                    let dst_ptr = (bases[copy.index as usize] + copy.tile as usize * TILE as usize) as *const u8;
                    // SAFETY: `wide_each_scoped` has finished writing every
                    // slot and all upload/snapshot slabs remain owned by `self`.
                    let bytes = unsafe { std::slice::from_raw_parts(dst_ptr, TILE as usize) }.to_vec();
                    self.checks[ci].bytes = Some(bytes);
                }
            }
        }
    }

    fn pack(&mut self, device: &ID3D12Device) {
        if self.snapshots.is_empty() {
            return;
        }
        let snapshots = std::mem::take(&mut self.snapshots);
        let already = self.uploads.len() * UPLOAD_TILES as usize;
        let mut bytes = self.copies.len().saturating_sub(already) * TILE as usize;
        for slab in snapshots.iter().take(bytes.div_ceil(SNAPSHOT_BYTES)) {
            let upload = upload(device, self.pooled)
                .unwrap_or_else(|| crate::host::fail(format_args!("no upload slab for page-pool publications")));
            let len = bytes.min(SNAPSHOT_BYTES);
            // SAFETY: the flight owns the upload slab from recording until
            // retirement, and the mapped capacity is SNAPSHOT_BYTES.
            unsafe { std::ptr::copy_nonoverlapping(slab.as_ptr(), upload.data, len) };
            self.uploads.push(upload);
            bytes -= len;
        }
        let mut free = SNAPSHOTS.lock().unwrap_or_else(|e| e.into_inner());
        let wanted = SPARE_MOST.saturating_sub(free.len());
        free.extend(snapshots.into_iter().take(wanted));
    }

    /// Pool tile `place`, holding `page` from before, read back to be
    /// compared with the page in RAM ([`verify`]). Added after every copy.
    pub(crate) fn sample(&mut self, place: (u32, u32), page: Page, generation: Option<u64>) {
        let k = self.tiles() as u32;
        self.samples.push(place);
        self.checks.push(Check { k, page, at: 0, bytes: None, generation });
    }

    /// The generations of the pages of the checks not given one yet (what
    /// was told of each when it was read; under the pool's lock, which every
    /// notice takes).
    fn note_generations<H: Clone>(&mut self, core: &crate::pandora_pagetiles::Core<H>) {
        for c in self.checks.iter_mut().filter(|c| c.generation.is_none()) {
            c.generation = core.note_of(c.page).map(|n| n.1);
        }
    }

    fn place_of(&self, k: usize) -> (u32, u32) {
        match self.copies.get(k) {
            Some(c) => c.2,
            None => self.samples[k - self.copies.len()],
        }
    }

    fn attach_writers(&mut self, pool: &Pool<Heap>) {
        let copied = self.copies.iter().map(|&(_, _, (heap, _))| (heap, true));
        let sampled = self.samples.iter().map(|&(heap, _)| (heap, false));
        for (heap, copied) in copied.chain(sampled) {
            let index = heap as usize;
            if self.writers.len() <= index {
                self.writers.resize_with(index + 1, || None);
            }
            let writer = self.writers[index].get_or_insert_with(|| {
                let buffer = pool.heap(heap).and_then(|heap| heap.writer.clone()).expect("placed writer for a buffer-pool heap");
                WriterUse { buffer, copied }
            });
            writer.copied |= copied;
        }
    }

    /// Records the copies into the pool tiles through the writers (left in
    /// the common state, as found) and the read-backs, then an aliasing
    /// barrier: the windows read those tiles from here on.
    ///
    /// # Safety
    /// An open graphics list. Accesses to the same pool tiles must be
    /// ordered on this queue, including the windows' mapping calls.
    pub(crate) unsafe fn record(&mut self, device: &ID3D12Device, list: &ID3D12GraphicsCommandList) {
        // SAFETY: the caller's.
        unsafe {
            self.record_copies(device, list);
            self.record_whole(device, list);
        }
        #[cfg(feature = "diagnostics")]
        for check in &mut self.geometry {
            check.record(list);
        }
        #[cfg(feature = "diagnostics")]
        for check in &mut self.gd_checks {
            check.record(device, list);
        }
    }

    /// With a [`Whole`]: the window copied whole into a read-back buffer
    /// (from the common state, as the lists use it, and back).
    ///
    /// # Safety
    /// As [`Published::record`].
    unsafe fn record_whole(&mut self, device: &ID3D12Device, list: &ID3D12GraphicsCommandList) {
        use crate::host::transition;
        let Some(w) = self.whole.as_mut() else {
            return;
        };
        let bytes = w.tiles.len() as u64 * TILE;
        w.back = plain_buffer(device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, bytes);
        let Some(back) = &w.back else {
            return;
        };
        // SAFETY: the caller's; live buffers of `bytes` each.
        unsafe {
            crate::barstat::rb(list, &[transition(&w.buffer, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            gpu_mark!(list, Ours, "page pool readback");
            gpu_command!(list, Copy, CopyBufferRegion(back, 0, &w.buffer, 0, bytes));
            crate::barstat::rb(list, &[transition(&w.buffer, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
        }
    }

    /// With a [`Whole`], once the list has run: every tile against what the
    /// title shows at its address now; counted in [`STATS`] 35-41, the first
    /// tiles that differ said.
    fn whole_verified(&self) {
        let Some(w) = &self.whole else {
            return;
        };
        let Some(back) = &w.back else {
            return;
        };
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours the list wrote, which has run.
        if unsafe { back.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
            return;
        }
        // SAFETY: the mapping holds every tile.
        let card = unsafe { std::slice::from_raw_parts(data.cast_const().cast::<u8>(), w.tiles.len() * TILE as usize) };
        // (A tile over a streamed texture's page is the texture's: none.)
        let now: Vec<(Option<Page>, Option<u64>)> = {
            let core = crate::pandora_pagetiles::core();
            (0..w.tiles.len() as u64)
                .map(|i| {
                    let at = w.base + i * TILE;
                    let page = resolve(at)
                        .filter(|_| core.linear_required(w.id, at))
                        .filter(|_| crate::pandora_engine_geo::active() || !core.texture_page(at));
                    (page, page.and_then(|p| core.note_of(p)).map(|n| n.1))
                })
                .collect()
        };
        let mut ram = vec![0u8; TILE as usize];
        let mut counts = [0u64; 7];
        counts[0] = 1;
        let mut said = Vec::new();
        for (i, (held, (shown, told_now))) in w.tiles.iter().zip(&now).enumerate() {
            let at = w.base + i as u64 * TILE;
            let got = &card[i * TILE as usize..][..TILE as usize];
            counts[1] += 1;
            let kind = match (held, shown) {
                (None, None) => {
                    counts[2] += 1;
                    continue;
                }
                (None, Some(_)) => {
                    counts[3] += 1;
                    "no memory where the title shows a page"
                }
                (Some(_), None) => {
                    counts[4] += 1;
                    "memory where the title shows no page"
                }
                (Some((page, told)), Some(now_page)) => {
                    if !crate::host::read_into(at as *const u8, &mut ram) {
                        continue;
                    }
                    let differ = got.iter().zip(&ram).filter(|(a, b)| a != b).count();
                    if differ == 0 {
                        counts[2] += 1;
                        continue;
                    }
                    if page != now_page || told != told_now {
                        counts[5] += 1;
                        continue;
                    }
                    counts[6] += 1;
                    if said.len() < 8 {
                        said.push(format!("tile {i} at {at:#x}: {differ} bytes differ, nothing told"));
                    }
                    continue;
                }
            };
            if said.len() < 8 {
                said.push(format!("tile {i} at {at:#x}: {kind}"));
            }
        }
        // SAFETY: mapped above.
        unsafe { back.Unmap(0, None) };
        for (k, n) in counts.iter().enumerate() {
            STATS[35 + k].fetch_add(*n, Relaxed);
        }
        if !said.is_empty() {
            static SAID: AtomicU64 = AtomicU64::new(0);
            let n = SAID.fetch_add(1, Relaxed);
            if n < 64 || n.is_power_of_two() {
                tracing::warn!(
                    window = format_args!("{:#x}+{:#x}", w.base, w.tiles.len() as u64 * TILE),
                    tiles = %said.join("; "),
                    "VICTORY_PAGEPOOL_VERIFY_ALL: a window's tiles differ from what the title shows"
                );
            }
        }
    }

    /// The copies and their read-backs ([`Published::record`]).
    ///
    /// # Safety
    /// As [`Published::record`].
    unsafe fn record_copies(&mut self, device: &ID3D12Device, list: &ID3D12GraphicsCommandList) {
        use crate::host::transition;
        if self.tiles() == 0 {
            return;
        }
        self.pack(device);
        if self.checking && !self.checks.is_empty() && self.back.is_none() {
            self.back = plain_buffer(device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, VERIFY_MOST as u64 * 2 * TILE);
        }
        let writer = |(heap, tile): (u32, u32)| {
            let writer = self.writers[heap as usize].as_ref().expect("attached page-pool writer");
            (&writer.buffer, u64::from(tile) * TILE)
        };
        let reading = self.back.is_some() && !self.checks.is_empty();
        let common = D3D12_RESOURCE_STATE_COMMON;
        let dest = D3D12_RESOURCE_STATE_COPY_DEST;
        let source = D3D12_RESOURCE_STATE_COPY_SOURCE;
        let alias = || D3D12_RESOURCE_BARRIER {
            Type: D3D12_RESOURCE_BARRIER_TYPE_ALIASING,
            Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
            Anonymous: D3D12_RESOURCE_BARRIER_0 {
                Aliasing: std::mem::ManuallyDrop::new(D3D12_RESOURCE_ALIASING_BARRIER {
                    pResourceBefore: std::mem::ManuallyDrop::new(None),
                    pResourceAfter: std::mem::ManuallyDrop::new(None),
                }),
            },
        };
        // SAFETY: the caller's; live buffers, ranges inside them.
        unsafe {
            // A preceding list may have used a window alias in this same
            // Execute batch. Order that access before the placed writer.
            let mut to_copy = vec![alias()];
            to_copy.extend(self.writers.iter().flatten().filter(|w| w.copied).map(|w| transition(&w.buffer, common, dest)));
            crate::barstat::rb(list, &to_copy);
            let mut copies = self.copies.iter().peekable();
            while let Some(&(upload, source, (heap, target))) = copies.next() {
                let mut count = 1u32;
                // The snapshot is packed in publication order. Adjacent
                // tiles of one upload slab and one writer are a single copy.
                while copies.next_if(|&&next| next == (upload, source + count, (heap, target + count))).is_some() {
                    count += 1;
                }
                let (w, at) = writer((heap, target));
                gpu_command!(list, Copy, CopyBufferRegion(w, at, &self.uploads[upload as usize].buffer, u64::from(source) * TILE, u64::from(count) * TILE));
            }
            let next = if reading { source } else { common };
            let mut after: Vec<_> = self
                .writers
                .iter()
                .flatten()
                .filter_map(|w| {
                    let was = if w.copied { dest } else { common };
                    if was == next { None } else { Some(transition(&w.buffer, was, next)) }
                })
                .collect();
            if let Some(back) = self.back.as_ref().filter(|_| reading) {
                crate::barstat::rb(list, &after);
                for (j, check) in self.checks.iter().enumerate() {
                    let (w, at) = writer(self.place_of(check.k as usize));
                    gpu_command!(list, Copy, CopyBufferRegion(back, j as u64 * TILE, w, at, TILE));
                }
                after.clear();
                after.extend(self.writers.iter().flatten().map(|w| transition(&w.buffer, source, common)));
            }
            // The following lists see these bytes through their windows.
            after.push(alias());
            crate::barstat::rb(list, &after);
        }
    }

    /// With [`verify`], once the list has run (`now`: the generation of
    /// what is told of each check's page now): (tiles copied checked, of them
    /// differing from the bytes copied, differing from the page in RAM now,
    /// whose page changed since it was read; held tiles checked, differing
    /// from RAM; of the differing, those whose page nothing was told of since
    /// the read, and of those the held ones) and the pages of the latter.
    fn verified(&self, now_told: &[Option<u64>], ram_now: &mut dyn FnMut(Page, &mut [u8]) -> bool) -> ([u64; 8], Vec<Page>) {
        let mut out = [0u64; 8];
        let mut untold = Vec::new();
        let Some(back) = self.back.as_ref().filter(|_| !self.checks.is_empty()) else {
            return (out, untold);
        };
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours the list wrote, which has run.
        if unsafe { back.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
            return (out, untold);
        }
        // SAFETY: the mapping holds 2 * VERIFY_MOST tiles; checks are fewer.
        let card = unsafe { std::slice::from_raw_parts(data.cast_const().cast::<u8>(), self.checks.len() * TILE as usize) };
        let mut now = vec![0u8; TILE as usize];
        for (j, check) in self.checks.iter().enumerate() {
            let got = &card[j * TILE as usize..][..TILE as usize];
            let ram = ram_now(check.page, &mut now);
            let differ = |a: &[u8], b: &[u8]| a.iter().zip(b).filter(|(x, y)| x != y).count();
            let (tile_vs_ram, copy_vs_tile, since) = match &check.bytes {
                Some(bytes) => {
                    out[0] += 1;
                    let copy = differ(got, bytes);
                    let vs = if ram { differ(got, &now) } else { 0 };
                    let since = if ram { differ(bytes, &now) } else { 0 };
                    out[1] += u64::from(copy > 0);
                    out[2] += u64::from(vs > 0);
                    out[3] += u64::from(vs > 0 && since > 0);
                    (vs, copy, since)
                }
                None => {
                    out[4] += 1;
                    let vs = if ram { differ(got, &now) } else { 0 };
                    out[5] += u64::from(vs > 0);
                    (vs, 0, 0)
                }
            };
            // Told since (a writer the runtime knows of wrote it again: it is
            // copied again before the next list that reads it), or not.
            let told = now_told.get(j).copied().flatten() != check.generation;
            if tile_vs_ram > 0 && !told {
                out[6] += 1;
                out[7] += u64::from(check.bytes.is_none());
                untold.push(check.page);
            }
            if (tile_vs_ram > 0 && !told) || copy_vs_tile > 0 {
                static SAID: AtomicU64 = AtomicU64::new(0);
                let said = SAID.fetch_add(1, Relaxed);
                if said < 64 || said.is_power_of_two() {
                    tracing::warn!(
                        held = check.bytes.is_none(),
                        address = format_args!("{:#x}", check.at),
                        section = format_args!("{:#x}", check.page.0),
                        page_offset = format_args!("{:#x}", check.page.1),
                        shown_at = ?crate::inplace::addresses_of(check.page.0, check.page.1).iter().map(|a| format!("{a:#x}")).collect::<Vec<_>>(),
                        bytes_differ_from_ram = tile_vs_ram,
                        bytes_differ_from_copy = copy_vs_tile,
                        ram_changed_since_read = since,
                        told_since = told,
                        "VICTORY_PAGEPOOL_VERIFY: a page-pool tile differs from RAM with nothing told of its page since it was read"
                    );
                }
            }
        }
        // SAFETY: mapped above.
        unsafe { back.Unmap(0, None) };
        (out, untold)
    }
}

impl Drop for Published {
    fn drop(&mut self) {
        #[cfg(feature = "diagnostics")]
        for check in &self.geometry {
            check.complete();
        }
        #[cfg(feature = "diagnostics")]
        for check in &self.gd_checks {
            check.complete();
        }
        self.whole_verified();
        if !self.checks.is_empty() && self.back.is_some() {
            let now: Vec<Option<u64>> = {
                let core = crate::pandora_pagetiles::core();
                self.checks.iter().map(|c| core.note_of(c.page).map(|n| n.1)).collect()
            };
            let (v, untold) = self.verified(&now, &mut read_page);
            for (i, n) in v[..6].iter().enumerate() {
                STATS[18 + i].fetch_add(*n, Relaxed);
            }
            STATS[31].fetch_add(v[6], Relaxed);
            STATS[32].fetch_add(v[7], Relaxed);
            #[cfg(feature = "diagnostics")]
            for page in untold {
                catch_writes(page);
            }
            #[cfg(not(feature = "diagnostics"))]
            let _ = untold;
        }
        if !self.pooled {
            return;
        }
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        for u in self.uploads.drain(..) {
            if spare.len() < SPARE_MOST {
                spare.push(u);
            }
        }
    }
}

/// The frame of the last held tile read back.
static SAMPLED: AtomicU64 = AtomicU64::new(u64::MAX);

/// Heaps of the buffers' pool made: how many, microseconds, the longest.
static HEAPS_MADE: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Makes the buffers' pool's heaps the waiting tiles may need, and one ahead
/// when less than a quarter of a heap is left, before the pool's lock is
/// taken for the look ([`drain`]). The pool keeps its heaps.
fn room(device: &ID3D12Device) {
    let heap = u64::from(crate::pandora_pagetiles::BUFFER_HEAP_TILES);
    let (short, pending_tiles) = {
        let mut core = crate::pandora_pagetiles::core();
        let done = crate::pandora_pagetiles::clock().done;
        let free = core.buffer_pool.room(done);
        let pending = core.linear_pending_tiles();
        let want = pending + heap / 4;
        (want.saturating_sub(free), pending)
    };
    grow(device, short);
    // Keep enough mapped upload slabs warm off the pool lock so
    // `Published::reserve_page` writes straight into D3D12 upload memory
    // without a second CPU-to-upload copy in `pack`.
    let want_slabs = (pending_tiles.div_ceil(u64::from(UPLOAD_TILES)) as usize).clamp(4, 12);
    let spare = SPARE.lock().unwrap_or_else(|e| e.into_inner()).len();
    for _ in spare..want_slabs {
        let Some(made) = upload(device, false) else { break };
        let mut pool = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if pool.len() < SPARE_MOST {
            pool.push(made);
        }
    }
}

/// Makes heaps for `tiles` more tiles of the buffers' pool, off its lock.
fn grow(device: &ID3D12Device, tiles: u64) {
    let heap = u64::from(crate::pandora_pagetiles::BUFFER_HEAP_TILES);
    for _ in 0..tiles.div_ceil(heap) {
        let started = std::time::Instant::now();
        let Some(made) = crate::pandora_pagetiles::make_buffer_heap(device) else {
            tracing::warn!("VICTORY_PAGEPOOL_NATIVE: no heap for the page-pool buffers' tiles");
            return;
        };
        let us = started.elapsed().as_micros() as u64;
        HEAPS_MADE[0].fetch_add(1, Relaxed);
        HEAPS_MADE[1].fetch_add(us, Relaxed);
        HEAPS_MADE[2].fetch_max(us, Relaxed);
        crate::pandora_pagetiles::core().buffer_pool.add_heap(made);
    }
}

/// The frame of the last window read back whole.
static WHOLE: AtomicU64 = AtomicU64::new(u64::MAX);

/// `VICTORY_PAGEPOOL_VERIFY_ALL=1`: once a frame a window (in turn) is read
/// back whole after its submission's copies, and every tile compared with
/// what the title shows at its address once the list has run: a tile
/// without memory where the title shows a page, or with memory where it
/// shows none, or bytes that differ with nothing told of the page since.
fn verify_all() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = enabled() && std::env::var_os("VICTORY_PAGEPOOL_VERIFY_ALL").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_PAGEPOOL_VERIFY_ALL: windows are read back whole and compared with RAM");
        }
        on
    })
}

/// At submission, once a list's steps have run (`HostList`): every window
/// with noted tiles (mapped, unmapped or remapped since, or whose pages were
/// written) looked at as the title's views show now
/// ([`crate::pandora_pagetiles::Core::sync_linear`]). Returns the tile calls the list
/// needs for its windows, made on the queue just before it
/// (`crate::pandora_pagetiles::send_ordered`), and the copies its prelude records.
pub(crate) fn drain() -> (Vec<TilePlan>, Option<Published>) {
    if !enabled() || !ANY.load(Relaxed) {
        return (Vec::new(), None);
    }
    let Some(host) = crate::host::host() else {
        return (Vec::new(), None);
    };
    let started = std::time::Instant::now();
    let device = &host.device;
    let checking = verify();
    let mut published = Published::host(checking);
    let mut calls = Vec::new();
    let limit = budget_bytes();
    // Room in the pool first, its heaps made here, off the pool's lock: the
    // title's threads take that lock for every notice, and a heap of 256 MiB
    // takes the driver tens to hundreds of milliseconds to make.
    room(device);
    let mut deferred = Vec::new();
    {
        let mut core = crate::pandora_pagetiles::core();
        // The title's locks still open: their memory is the CPU's, as of
        // this submission (once a submission).
        republish_open(&mut core);
        let ids = core.pending_linear();
        let frame = crate::frame::current();
        let sample = checking && SAMPLED.load(Relaxed) != frame;
        let whole = verify_all() && WHOLE.load(Relaxed) != frame;
        if ids.is_empty() && !sample && !whole {
            return (Vec::new(), None);
        }
        let now = crate::pandora_pagetiles::clock();
        let mut updates = 0u64;
        // One look at the windows `ids`; the tiles left without a pool tile.
        let mut look = |core: &mut crate::pandora_pagetiles::Core<crate::pandora_pagetiles::Heap>, ids: &[u64]| -> u64 {
            let windows: Vec<(u64, Option<ID3D12Resource>)> = {
                let held = WINDOWS.lock().unwrap_or_else(|e| e.into_inner());
                ids.iter().map(|id| (*id, held.get(id).cloned())).collect()
            };
            // (Never made under the lock: `room` made them.)
            let mut make = || None;
            let mut starved = 0;
            for (id, buffer) in windows {
                // (Going: its tiles are given back with it.)
                let Some(buffer) = buffer else {
                    continue;
                };
                let mut read = |page: Page, place: (u32, u32), at: u64| {
                    if limit != 0 && published.bytes() + TILE > limit {
                        return Read::Later;
                    }
                    match published.reserve_page(place, page, at) {
                        Some(copy) => {
                            deferred.push(copy);
                            Read::Done
                        }
                        None => Read::Failed,
                    }
                };
                let s = core.sync_linear(id, now, &resolve, &mut make, &mut read);
                if !s.synced.updates.is_empty() {
                    updates += s.synced.updates.len() as u64;
                    let made = crate::pandora_pagetiles::tile_plans(&buffer, &core.buffer_pool, &crate::pandora_pagetiles::linear_regions(&s.synced.updates));
                    STATS[7].fetch_add(made.len() as u64, Relaxed);
                    calls.extend(made);
                }
                starved += s.synced.starved;
                STATS[2].fetch_add(s.synced.converts.len() as u64, Relaxed);
                STATS[3].fetch_add(s.synced.converts.len() as u64 * TILE, Relaxed);
                STATS[4].fetch_add(s.unknown, Relaxed);
                STATS[5].fetch_add(s.uncertain, Relaxed);
                STATS[9].fetch_add(s.unmapped, Relaxed);
                STATS[11].fetch_add(s.synced.failed, Relaxed);
                STATS[12].fetch_add(s.kept, Relaxed);
                STATS[13].fetch_add(s.synced.deferred, Relaxed);
                STATS[42].fetch_add(s.textures, Relaxed);
                STATS[43].fetch_add(s.fresh, Relaxed);
            }
            starved
        };
        let starved = look(&mut core, &ids);
        if starved > 0 {
            // More tiles were wanted than `room` saw (windows made meanwhile):
            // heaps for them now, off the lock, and the windows looked at
            // again in this submission; a tile is never shown without its
            // page meanwhile (a starved one keeps what it showed).
            drop(core);
            grow(device, starved);
            core = crate::pandora_pagetiles::core();
            let again = core.pending_linear();
            STATS[10].fetch_add(look(&mut core, &again), Relaxed);
        }
        STATS[6].fetch_add(updates, Relaxed);
        if sample {
            SAMPLED.store(frame, Relaxed);
            static TURN: AtomicU64 = AtomicU64::new(0);
            if let Some((place, page)) = core.linear_sample(TURN.fetch_add(1, Relaxed) as usize) {
                published.sample(place, page, core.note_of(page).map(|n| n.1));
            }
        }
        published.note_generations(&core);
        if whole {
            WHOLE.store(frame, Relaxed);
            static TURN: AtomicU64 = AtomicU64::new(0);
            let all = core.linear_ids();
            let pending = core.pending_linear();
            if !all.is_empty() {
                let id = all[TURN.fetch_add(1, Relaxed) as usize % all.len()];
                let buffer = WINDOWS.lock().unwrap_or_else(|e| e.into_inner()).get(&id).cloned();
                // (One still waiting for a pool tile is left for its turn.)
                if let (Some(buffer), Some((base, tiles)), false) = (buffer, core.linear_tiles(id), pending.contains(&id)) {
                    published.whole = Some(Whole { id, buffer, base, tiles, back: None });
                }
            }
        }
        if published.tiles() > 0 {
            published.attach_writers(&core.buffer_pool);
        }
        crate::pandora_pagetiles::pool_changed(&core);
    }
    published.finish_copies(&deferred);
    let spent = started.elapsed();
    STATS[14].fetch_add(1, Relaxed);
    STATS[15].fetch_add(spent.as_micros() as u64, Relaxed);
    WORST.fetch_max(spent.as_micros() as u64, Relaxed);
    #[cfg(feature = "diagnostics")]
    crate::copystat::submission_work(crate::copystat::SubmissionWork::TileMapping, spent);
    (calls, (published.tiles() > 0 || published.whole.is_some()).then_some(published))
}

// ------------------------------------------- the title's CPU access, published

/// Whether the runtime hooks the title's buffer locks and unlocks
/// (`victory_hle::pandora_lockhook`): with [`enabled`].
pub fn lock_hooks_wanted() -> bool {
    enabled()
}

/// The title's image, for the names of places the writes caught come from
/// ([`catch_writes`]).
static IMAGE: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's image is mapped at `base`, `size` bytes.
pub fn title_image(base: usize, size: usize) {
    IMAGE[0].store(base as u64, Relaxed);
    IMAGE[1].store(size as u64, Relaxed);
}

/// The title's locks and unlocks seen by the hooks (all memory), for the
/// status line.
static HOOK_CALLS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The title's locks of page-pool memory not unlocked yet: by the lock
/// record's address, the range its CPU pointer names.
static OPEN: std::sync::LazyLock<Mutex<HashMap<usize, (usize, usize)>>> = std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));

/// Whether `[at, at + len)` is page memory: the start in a view of the
/// title's pages, the length a buffer's or a texture level's.
fn page_memory(at: usize, len: usize) -> bool {
    at != 0 && len != 0 && len < 1 << 30 && !matches!(crate::inplace::cover(at, 1), crate::inplace::Cover::None)
}

/// Physical pages reached by `[at, at + len)` hold what the
/// title's CPU wrote: published, as a page DirectStorage's list wrote (the
/// page-pool buffers' tiles of them are copied again before the next list
/// that reads them, the streamed textures' converted again). The pages.
fn publish<H: Clone>(core: &mut crate::pandora_pagetiles::Core<H>, at: usize, len: usize) -> u64 {
    let pages = crate::inplace::written_pages(at, len);
    for &page in &pages {
        core.stream_written(page);
    }
    pages.len() as u64
}

/// The title locked its buffer (or texture level) through lock record
/// `record` (console build 1.0.2.1 `+0x5121690`), which gave its CPU the pointer
/// `at` to `len` bytes. While it is locked, the CPU may write it at any time
/// (some locks are never unlocked: persistent maps, `+0x7063A0`; per-thread
/// rings, `+0x3A01190`): its pages are published again at each submission
/// until it is unlocked ([`republish_open`]).
pub fn cpu_locked(record: usize, at: usize, len: usize) {
    HOOK_CALLS[0].fetch_add(1, Relaxed);
    if !enabled() || !page_memory(at, len) {
        return;
    }
    OPEN.lock().unwrap_or_else(|e| e.into_inner()).insert(record, (at, len));
}

/// The title unlocked lock record `record` (`+0x4E8ABE0`, which every lock
/// of its buffers and texture levels ends with), whose CPU pointer names
/// `[at, at + len)`: what its CPU wrote there is the GPU's from now on, the
/// title's publication point for its own writes. Published.
pub fn cpu_unlocked(record: usize, at: usize, len: usize) {
    HOOK_CALLS[1].fetch_add(1, Relaxed);
    if !enabled() {
        return;
    }
    let open = OPEN.lock().unwrap_or_else(|e| e.into_inner()).remove(&record);
    let mut published = 0;
    for (at, len) in [(at, len)].into_iter().chain(open.filter(|&o| o != (at, len))) {
        if page_memory(at, len) {
            published += publish(&mut crate::pandora_pagetiles::core(), at, len);
        }
    }
    if published > 0 {
        STATS[26].fetch_add(1, Relaxed);
        STATS[27].fetch_add(published, Relaxed);
    }
}

/// A read of the title's (its `ReadFile`, `fread`) put `len` bytes at `at`
/// through the kernel, and the call is done: the page-pool memory there is
/// published (the watch's guards saw such reads only as opened blocks).
pub fn kernel_wrote(at: usize, len: usize) {
    if !enabled() || !page_memory(at, len) {
        return;
    }
    let pages = publish(&mut crate::pandora_pagetiles::core(), at, len);
    STATS[34].fetch_add(pages, Relaxed);
}

/// Whether lock record `record` still names the pointer `at` (a record
/// reused for another lock, or gone, does not; read by the kernel, which
/// fails rather than faults).
fn still_names(record: usize, at: usize) -> bool {
    let mut named = [0u8; 8];
    crate::host::read_into(record as *const u8, &mut named) && u64::from_le_bytes(named) == at as u64
}

/// The submission whose open locks were last published.
static REPUBLISHED: AtomicU64 = AtomicU64::new(u64::MAX);

/// Once a submission: the pages of the title's open locks published (their
/// CPU writes are as of now what the lists of this submission read), and
/// locks whose record no longer names the range it named let go (a record
/// reused without an unlock).
fn republish_open<H: Clone>(core: &mut crate::pandora_pagetiles::Core<H>) {
    let submission = crate::host::submissions().0;
    if REPUBLISHED.swap(submission, Relaxed) == submission {
        return;
    }
    let mut open = OPEN.lock().unwrap_or_else(|e| e.into_inner());
    if open.is_empty() {
        return;
    }
    let mut stale = Vec::new();
    let (mut locks, mut pages) = (0, 0);
    for (&record, &(at, len)) in open.iter() {
        if !still_names(record, at) {
            stale.push(record);
            continue;
        }
        locks += 1;
        pages += publish(core, at, len);
    }
    for record in &stale {
        open.remove(record);
    }
    STATS[28].fetch_add(locks, Relaxed);
    STATS[29].fetch_add(pages, Relaxed);
    STATS[30].fetch_add(stale.len() as u64, Relaxed);
}

// ------------------------------------------------- catching the writers

/// A page armed to name its writers ([`catch_writes`]): every address the
/// title sees it at, with the protection each had, and the writes caught.
#[cfg(feature = "diagnostics")]
struct Armed {
    page: Page,
    views: Vec<(usize, u32)>,
    writes: u32,
}

/// What a writer did on armed pages: writes, the lowest and highest offset
/// in a page written, an address written, the page, its first instruction
/// bytes (a lock prefix: a reference count or flag), the thread of the last.
#[cfg(feature = "diagnostics")]
#[derive(Clone)]
struct Writer {
    writes: u64,
    low: usize,
    high: usize,
    at: usize,
    page: Page,
    code: [u8; 6],
    thread: u32,
}

#[cfg(feature = "diagnostics")]
static ARMED: Mutex<Vec<Armed>> = Mutex::new(Vec::new());
/// The writers of armed pages since the last line, by (instruction, caller).
#[cfg(feature = "diagnostics")]
static CENSUS: std::sync::LazyLock<Mutex<HashMap<(usize, usize), Writer>>> =
    std::sync::LazyLock::new(|| Mutex::new(HashMap::new()));
/// Whether anything is armed (asked first by the handler).
#[cfg(feature = "diagnostics")]
static ARMED_ANY: AtomicBool = AtomicBool::new(false);

#[cfg(feature = "diagnostics")]
thread_local! {
    /// The armed page this thread's write was let through on: guarded again
    /// at the single step after it.
    static REARM: std::cell::Cell<Option<Page>> = const { std::cell::Cell::new(None) };
}

/// `VICTORY_PAGEPOOL_CATCH=1` (diagnostics, with `VICTORY_PAGEPOOL_VERIFY=1`):
/// a page whose tile differs from RAM with nothing told is guarded at every
/// address the title sees it at, and each write to it is let through one
/// instruction at a time and counted by the instruction and its caller, up
/// to `VICTORY_PAGEPOOL_CATCH_WRITES` (256) writes a page; eight pages at a
/// time, `VICTORY_PAGEPOOL_CATCH_MOST` (64) pages in all. The census is
/// logged with the status line: every writer of those pages, not the first.
#[cfg(feature = "diagnostics")]
fn catching() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| verify() && std::env::var_os("VICTORY_PAGEPOOL_CATCH").is_some_and(|v| v == "1"))
}

#[cfg(feature = "diagnostics")]
fn catch_most() -> u64 {
    static MOST: OnceLock<u64> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_PAGEPOOL_CATCH_MOST", 64))
}

#[cfg(feature = "diagnostics")]
fn catch_writes_most() -> u32 {
    static MOST: OnceLock<u32> = OnceLock::new();
    *MOST.get_or_init(|| number("VICTORY_PAGEPOOL_CATCH_WRITES", 256) as u32)
}

/// Pages armed in all.
#[cfg(feature = "diagnostics")]
static ARMED_PAGES: AtomicU64 = AtomicU64::new(0);

/// Guards every address of `page` read-only (those that are read-write
/// now) to name its writers ([`catching`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn catch_writes(page: Page) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, PAGE_READWRITE, VirtualProtect};
    if !catching() || ARMED_PAGES.load(Relaxed) >= catch_most() {
        return;
    }
    install_catcher();
    let mut armed = ARMED.lock().unwrap_or_else(|e| e.into_inner());
    if armed.len() >= 8 || armed.iter().any(|a| a.page == page) {
        return;
    }
    let mut views = Vec::new();
    for at in crate::inplace::addresses_of(page.0, page.1) {
        let mut old = 0u32;
        // SAFETY: a view of the title's pages; only its protection changes,
        // and only from read-write (a guard of the watch's is left alone).
        let done = unsafe { VirtualProtect(at as *const _, TILE as usize, PAGE_READONLY, &mut old) } != 0;
        if done && old == PAGE_READWRITE {
            views.push((at, old));
        } else if done {
            // SAFETY: as above: what it was.
            unsafe { VirtualProtect(at as *const _, TILE as usize, old, &mut old) };
        }
    }
    if !views.is_empty() {
        armed.push(Armed { page, views, writes: 0 });
        ARMED_PAGES.fetch_add(1, Relaxed);
        ARMED_ANY.store(true, Relaxed);
    }
}

/// Sets the protection of `views` to each one's own (`old`) or read-only.
#[cfg(feature = "diagnostics")]
fn protect(views: &[(usize, u32)], guarded: bool) {
    use windows_sys::Win32::System::Memory::{PAGE_READONLY, VirtualProtect};
    for &(v, old) in views {
        let mut was = 0u32;
        // SAFETY: a view armed by `catch_writes`: read-write when armed.
        unsafe { VirtualProtect(v as *const _, TILE as usize, if guarded { PAGE_READONLY } else { old }, &mut was) };
    }
}

/// The handler that counts the writers of armed pages; first of the
/// process's handlers. A write to an armed page is noted, the page opened,
/// the instruction run once (the trap flag) and the page guarded again.
#[cfg(feature = "diagnostics")]
fn install_catcher() {
    use windows_sys::Win32::Foundation::{EXCEPTION_ACCESS_VIOLATION, NTSTATUS};
    use windows_sys::Win32::System::Diagnostics::Debug::{
        AddVectoredExceptionHandler, EXCEPTION_CONTINUE_EXECUTION, EXCEPTION_CONTINUE_SEARCH, EXCEPTION_POINTERS,
    };
    const SINGLE_STEP: NTSTATUS = 0x8000_0004_u32 as NTSTATUS;
    const TRAP: u32 = 0x100;
    unsafe extern "system" fn on_write(info: *mut EXCEPTION_POINTERS) -> i32 {
        // SAFETY: the system passes the exception being dispatched.
        let r = unsafe { &*(*info).ExceptionRecord };
        // SAFETY: as above.
        let context = unsafe { &mut *(*info).ContextRecord };
        if r.ExceptionCode == SINGLE_STEP {
            let Some(page) = REARM.with(std::cell::Cell::take) else {
                return EXCEPTION_CONTINUE_SEARCH;
            };
            context.EFlags &= !TRAP;
            if let Ok(armed) = ARMED.try_lock()
                && let Some(a) = armed.iter().find(|a| a.page == page)
            {
                protect(&a.views, true);
            }
            return EXCEPTION_CONTINUE_EXECUTION;
        }
        if !ARMED_ANY.load(Relaxed)
            || r.ExceptionCode != EXCEPTION_ACCESS_VIOLATION as NTSTATUS
            || r.NumberParameters < 2
            || r.ExceptionInformation[0] != 1
        {
            return EXCEPTION_CONTINUE_SEARCH;
        }
        let at = r.ExceptionInformation[1];
        // (Never blocks on a thread that faulted holding it: only this and
        // the arming take it, briefly.)
        let Ok(mut armed) = ARMED.try_lock() else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        let Some(i) = armed.iter().position(|a| a.views.iter().any(|&(v, _)| at.wrapping_sub(v) < TILE as usize)) else {
            return EXCEPTION_CONTINUE_SEARCH;
        };
        let offset = armed[i].views.iter().find(|&&(v, _)| at.wrapping_sub(v) < TILE as usize).map_or(0, |&(v, _)| at - v);
        armed[i].writes += 1;
        let page = armed[i].page;
        protect(&armed[i].views, false);
        if armed[i].writes >= catch_writes_most() {
            armed.swap_remove(i);
            ARMED_ANY.store(!armed.is_empty(), Relaxed);
        } else {
            // Guarded again once this one instruction has run.
            REARM.with(|r| r.set(Some(page)));
            context.EFlags |= TRAP;
        }
        drop(armed);
        let rip = r.ExceptionAddress as usize;
        let caller = crate::heap_hooks::caller(context);
        let mut code = [0u8; 6];
        // SAFETY: code that just ran: readable.
        unsafe { std::ptr::copy_nonoverlapping(rip as *const u8, code.as_mut_ptr(), code.len()) };
        // SAFETY: a question about this thread.
        let thread = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
        if let Ok(mut writers) = CENSUS.try_lock() {
            let w = writers
                .entry((rip, caller))
                .or_insert(Writer { writes: 0, low: usize::MAX, high: 0, at, page, code, thread });
            w.writes += 1;
            w.low = w.low.min(offset);
            w.high = w.high.max(offset);
            w.thread = thread;
        }
        STATS[33].fetch_add(1, Relaxed);
        EXCEPTION_CONTINUE_EXECUTION
    }
    static ONCE: std::sync::Once = std::sync::Once::new();
    // SAFETY: the handler only touches its own state and the protections it
    // changed.
    ONCE.call_once(|| unsafe {
        AddVectoredExceptionHandler(1, Some(on_write));
    });
}

/// `title+offset` for an address in the title's image, else the module's.
#[cfg(feature = "diagnostics")]
fn place(address: usize) -> String {
    let (base, size) = (IMAGE[0].load(Relaxed) as usize, IMAGE[1].load(Relaxed) as usize);
    if address.wrapping_sub(base) < size {
        return format!("title+{:#x}", address - base);
    }
    crate::heap_hooks::place(address)
}

/// Whether an instruction's bytes have a lock prefix (before its REX and
/// size prefixes): an atomic update, a reference count or a flag.
#[cfg(feature = "diagnostics")]
fn locked(code: &[u8]) -> bool {
    code.iter().take_while(|&&b| matches!(b, 0xF0 | 0x66 | 0x67 | 0xF2 | 0xF3 | 0x40..=0x4F)).any(|&b| b == 0xF0)
}

/// The writers of armed pages since the last line, most writes first, one
/// line each.
#[cfg(feature = "diagnostics")]
fn catch_line() {
    let writers = std::mem::take(&mut *CENSUS.lock().unwrap_or_else(|e| e.into_inner()));
    let mut all: Vec<_> = writers.into_iter().collect();
    all.sort_by(|a, b| b.1.writes.cmp(&a.1.writes));
    for ((rip, caller), w) in all.into_iter().take(32) {
        tracing::warn!(
            writer = %place(rip),
            caller = %place(caller),
            writes = w.writes,
            atomic = locked(&w.code),
            code = %w.code.iter().map(|b| format!("{b:02x}")).collect::<String>(),
            offsets = format_args!("{:#x}..={:#x}", w.low, w.high),
            address = format_args!("{:#x}", w.at),
            section = format_args!("{:#x}", w.page.0),
            page_offset = format_args!("{:#x}", w.page.1),
            thread = w.thread,
            "VICTORY_PAGEPOOL_CATCH: a writer of page-pool pages nothing told of"
        );
    }
}

// ------------------------------------------------- the old path, measured

/// Bytes the old path copied of page-pool memory (diagnostics), for windows
/// (0) and title buffers (1), by what the runtime knows of the pages
/// copied: certain and told anew since the last copy (0), certain with
/// nothing told since (1), told written by another writer (2), no writer
/// told of (3), not whole pages (4).
#[cfg(feature = "diagnostics")]
static LEGACY: [[AtomicU64; 5]; 2] = [const { [const { AtomicU64::new(0) }; 5] }; 2];

/// The note generation of each page when the old path last copied it.
#[cfg(feature = "diagnostics")]
static LEGACY_SEEN: Mutex<Option<HashMap<Page, u64>>> = Mutex::new(None);

/// The old path (`crate::shadow::Shadow::update`) copied `copied` bytes of
/// `[address, address + len)` into a host copy (a window or not): if that is
/// page-pool memory, the bytes are put in [`LEGACY`]'s classes, shared out
/// by the pages of the range.
#[cfg(feature = "diagnostics")]
pub(crate) fn legacy_refreshed(window: bool, address: usize, len: usize, copied: usize) {
    if copied == 0 || len == 0 || !crate::pandora_pagetiles::on() || !crate::inplace::physical_view(address) {
        return;
    }
    let first = address as u64 & !(TILE - 1);
    let end = (address as u64).saturating_add(len as u64);
    let mut classes = [0u64; 5];
    {
        let core = crate::pandora_pagetiles::core();
        let mut seen = LEGACY_SEEN.lock().unwrap_or_else(|e| e.into_inner());
        let seen = seen.get_or_insert_with(HashMap::new);
        if seen.len() > 1 << 18 {
            seen.clear();
        }
        for at in (first..end).step_by(TILE as usize) {
            let class = match resolve(at) {
                None => 4,
                Some(page) => match core.note_of(page) {
                    None => 3,
                    Some((false, _)) => 2,
                    Some((true, generation)) => usize::from(seen.insert(page, generation) == Some(generation)),
                },
            };
            classes[class] += 1;
        }
    }
    let pages: u64 = classes.iter().sum();
    for (i, n) in classes.iter().enumerate() {
        LEGACY[usize::from(!window)][i].fetch_add(copied as u64 * n / pages.max(1), Relaxed);
    }
}

#[cfg(feature = "diagnostics")]
fn legacy_line(frames: f64) {
    let mb = |a: &AtomicU64| a.swap(0, Relaxed) as f64 / 1e6 / frames;
    let said: Vec<String> = LEGACY
        .iter()
        .map(|c| {
            let v: Vec<f64> = c.iter().map(mb).collect();
            format!(
                "{:.2} MB (certain, told anew {:.2}; certain, nothing told since the last copy {:.2}; written by others {:.2}; no writer told of {:.2}; not whole pages {:.2})",
                v.iter().sum::<f64>(),
                v[0],
                v[1],
                v[2],
                v[3],
                v[4]
            )
        })
        .collect();
    tracing::info!("page-pool memory copied the old path per frame: windows {}; title buffers {}", said[0], said[1]);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pandora_pagetiles::{Clock, Core, Update};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    #[test]
    fn a_lock_record_names_its_pointer_until_reused() {
        let record: Box<[u64; 8]> = Box::new([0x1_0000_0000, 0, 0, 0x2_0000, 0, 0, 0, 0]);
        let at = record.as_ptr() as usize;
        assert!(still_names(at, 0x1_0000_0000));
        assert!(!still_names(at, 0x1_0001_0000), "another lock in the same record");
        assert!(!still_names(0, 0x1_0000_0000), "no record there");
    }

    // ------------------------------------------------------------ on a card

    fn skip(why: &str) {
        eprintln!("SKIPPED {}: {why}", std::thread::current().name().unwrap_or("?"));
    }

    /// A device for the tests: the software adapter, or the card with
    /// `VICTORY_TILES_TEST_CARD=1` (with the debug layer and GPU-based
    /// validation, which it requires); the debug layer and GPU-based
    /// validation on the software adapter with `VICTORY_TILES_TEST_DEBUG=1`.
    /// Every message of the layer at error severity or worse fails the test.
    struct Rig {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        fence: ID3D12Fence,
        event: HANDLE,
        submitted: u64,
        messages: Option<ID3D12InfoQueue>,
        kept: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
    }

    impl Drop for Rig {
        fn drop(&mut self) {
            // SAFETY: our own event.
            unsafe {
                let _ = CloseHandle(self.event);
            }
        }
    }

    impl Rig {
        fn new() -> Option<Rig> {
            // SAFETY: plain object creation on a device of our own.
            unsafe {
                let card = std::env::var_os("VICTORY_TILES_TEST_CARD").is_some_and(|v| v == "1");
                let debug = card || std::env::var_os("VICTORY_TILES_TEST_DEBUG").is_some_and(|v| v == "1");
                let mut layer: Option<ID3D12Debug> = None;
                let layered = debug && D3D12GetDebugInterface(&mut layer).is_ok() && layer.is_some();
                if let Some(l) = &layer {
                    l.EnableDebugLayer();
                    if let Ok(gbv) = windows::core::Interface::cast::<ID3D12Debug1>(l) {
                        gbv.SetEnableGPUBasedValidation(true);
                    }
                }
                if card && !layered {
                    eprintln!("no D3D12 debug layer (Windows optional feature \"Graphics Tools\"): not run on the card without it");
                    return None;
                }
                let mut device: Option<ID3D12Device> = None;
                if card {
                    D3D12CreateDevice(None, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                } else {
                    let adapter = crate::host::warp_adapter().ok()?;
                    D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
                }
                let device = device?;
                if !tiles_tier_2(&device) {
                    return None;
                }
                let messages = windows::core::Interface::cast::<ID3D12InfoQueue>(&device).ok();
                let queue: ID3D12CommandQueue =
                    device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Rig { device, queue, fence, event, submitted: 0, messages, kept: Vec::new() })
            }
        }

        /// The layer's messages since the last call; panics on any of error
        /// severity or worse.
        fn said(&self) {
            let Some(queue) = self.messages.as_ref() else {
                return;
            };
            let mut bad = Vec::new();
            // SAFETY: each message is read into a buffer of the size the
            // queue reports, then the queue is emptied.
            unsafe {
                for i in 0..queue.GetNumStoredMessages() {
                    let mut size = 0;
                    if queue.GetMessage(i, None, &mut size).is_err() || size == 0 {
                        continue;
                    }
                    let mut buffer = vec![0u64; size.div_ceil(8)];
                    let message = buffer.as_mut_ptr().cast::<D3D12_MESSAGE>();
                    if queue.GetMessage(i, Some(message), &mut size).is_ok() {
                        let m = &*message;
                        let text = std::slice::from_raw_parts(m.pDescription, m.DescriptionByteLength);
                        let text = String::from_utf8_lossy(text).trim_end_matches('\0').to_owned();
                        eprintln!("D3D12 says (severity {}): {text}", m.Severity.0);
                        if m.Severity.0 <= D3D12_MESSAGE_SEVERITY_ERROR.0 {
                            bad.push(text);
                        }
                    }
                }
                queue.ClearStoredMessages();
            }
            assert!(bad.is_empty(), "the debug layer: {bad:?}");
        }

        /// A closed list `record` filled.
        fn list(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) -> ID3D12CommandList {
            // SAFETY: plain creation and recording on our device.
            unsafe {
                let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
                record(&list);
                let closed = list.Close();
                self.said();
                closed.unwrap();
                let out = windows::core::Interface::cast(&list).unwrap();
                self.kept.push((allocator, list));
                out
            }
        }

        /// Waits for everything sent so far.
        fn finish(&mut self) {
            self.submitted += 1;
            // SAFETY: our queue, fence and event.
            unsafe {
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence.SetEventOnCompletion(self.submitted, self.event).unwrap();
                assert_eq!(WaitForSingleObject(self.event, 60_000), WAIT_OBJECT_0, "the adapter did not finish");
                let removed = self.device.GetDeviceRemovedReason();
                assert!(removed.is_ok(), "device lost: {removed:?}");
            }
            self.said();
            self.kept.clear();
        }
    }

    fn map(buffer: &ID3D12Resource) -> *mut u8 {
        let mut data = std::ptr::null_mut();
        // SAFETY: a CPU-visible buffer of our own.
        unsafe { buffer.Map(0, None, Some(&mut data)).unwrap() };
        data.cast()
    }

    /// A buffer in the card's memory shaders write, in the common state.
    fn uav_buffer(device: &ID3D12Device, bytes: u64) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
            Width: bytes,
            Height: 1,
            DepthOrArraySize: 1,
            MipLevels: 1,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain creation; the out pointer is ours.
        unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, D3D12_RESOURCE_STATE_COMMON, None, &mut out).unwrap() };
        out.unwrap()
    }

    /// A shader that copies a buffer (root SRV) word by word into another
    /// (root UAV): its root signature and pipeline.
    fn copy_shader(device: &ID3D12Device) -> (ID3D12RootSignature, ID3D12PipelineState) {
        use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
        use windows::Win32::Graphics::Direct3D::ID3DBlob;
        const SOURCE: &str = r#"
#define RS "SRV(t0), UAV(u0)"
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer dst : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    dst.Store(id.x * 4u, src.Load(id.x * 4u));
}
"#;
        let mut code: Option<ID3DBlob> = None;
        // SAFETY: the source and names live through the call; the out
        // pointer is ours.
        unsafe {
            D3DCompile(
                SOURCE.as_ptr().cast(),
                SOURCE.len(),
                windows::core::s!("copy"),
                None,
                None,
                windows::core::s!("main"),
                windows::core::s!("cs_5_1"),
                0,
                0,
                &mut code,
                None,
            )
            .unwrap();
            let code = code.unwrap();
            let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
            let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes).unwrap();
            let pso: ID3D12PipelineState = device
                .CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                    pRootSignature: std::mem::transmute_copy(&root),
                    CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
                    ..Default::default()
                })
                .unwrap();
            (root, pso)
        }
    }

    fn page_of(byte: u8) -> Vec<u8> {
        (0..TILE as usize).map(|i| byte ^ (i as u8).wrapping_mul(31)).collect()
    }

    /// The copies of `pages` (pool tile, bytes) through the heap writers.
    fn publish(rig: &mut Rig, pool: &Pool<Heap>, pages: &[((u32, u32), Vec<u8>)]) -> (Published, ID3D12CommandList) {
        let mut p = Published::new(true);
        for (place, bytes) in pages {
            assert!(p.add_with(*place, (1, 0), 0, &mut |dst| {
                dst.copy_from_slice(bytes);
                true
            }));
        }
        p.attach_writers(pool);
        let device = rig.device.clone();
        let prelude = rig.list(|list| {
            // SAFETY: an open list; the queue orders the aliased accesses.
            unsafe { p.record(&device, list) };
        });
        (p, prelude)
    }

    /// Sends `lists` as the host does, `tiles` (the place of the list that
    /// needs them, the calls) just before their list.
    fn send(rig: &Rig, lists: Vec<ID3D12CommandList>, tiles: Vec<(usize, Vec<TileCall>)>) {
        let lists: Vec<Option<ID3D12CommandList>> = lists.into_iter().map(Some).collect();
        let queue = rig.queue.clone();
        crate::pandora_pagetiles::send_ordered(&queue, &lists, 0, lists.len(), &tiles, &mut |lists| {
            // SAFETY: closed lists of ours.
            unsafe { queue.ExecuteCommandLists(lists) };
        });
    }

    /// A list that copies `bytes` of `from` at `offset` into `back` at `to`.
    fn copy_out(rig: &mut Rig, from: &ID3D12Resource, offset: u64, back: &ID3D12Resource, to: u64, bytes: u64) -> ID3D12CommandList {
        rig.list(|list| {
            // SAFETY: an open list; live buffers, ranges inside them. The
            // window is in the common state (promoted to copy source).
            unsafe { list.CopyBufferRegion(back, to, from, offset, bytes) };
        })
    }

    /// As the host sends a submission: the windows' tile calls, then the
    /// prelude that publishes pages A and B into different heaps' pool
    /// tiles, then lists that read them. Two windows over page A share its
    /// pool tile. The second list sees window 1 partly unmapped and its
    /// other tile remapped to page B in one call. A shader reads the page
    /// through a window. A second submission publishes page A again with
    /// other bytes (a write the runtime was told of): both windows show
    /// them, nothing remapped. On the software adapter (the card with
    /// `VICTORY_TILES_TEST_CARD=1`), with the debug layer and GPU-based
    /// validation when asked: no message of error severity.
    #[test]
    fn windows_read_the_pages_published_into_their_tiles() {
        let Some(mut rig) = Rig::new() else {
            skip("no adapter with tiled resources of tier 2");
            return;
        };
        let device = rig.device.clone();
        let mut pool = Pool::kept(2);
        let mut make = || crate::pandora_pagetiles::make_buffer_heap(&device);
        let _unused = pool.take(0, &mut make).unwrap();
        let a = pool.take(0, &mut make).unwrap();
        let b = pool.take(0, &mut make).unwrap();
        // Two windows of two tiles each: window 1's tile 0 and window 2's
        // tile 1 show page A.
        let w1 = reserved_buffer(&device, 2 * TILE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).unwrap();
        let w2 = reserved_buffer(&device, 2 * TILE, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS).unwrap();
        let (page_a, page_b, page_a2) = (page_of(0xA5), page_of(0x3C), page_of(0x5A));
        let map_tile = |w: &ID3D12Resource, tile: u32, to: (u32, u32)| {
            crate::pandora_pagetiles::calls(w, &pool, &crate::pandora_pagetiles::linear_regions(&[Update { tile, to: Some(to) }]))
        };
        let back = plain_buffer(&device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST, 8 * TILE).unwrap();
        let (published, prelude) = publish(&mut rig, &pool, &[(a, page_a.clone()), (b, page_b.clone())]);
        let mut first = crate::pandora_pagetiles::calls(&w1, &pool, &crate::pandora_pagetiles::linear_regions(&[
            Update { tile: 0, to: Some(a) }, Update { tile: 1, to: Some(a) },
        ]));
        first.extend(map_tile(&w2, 1, a));
        let remap = crate::pandora_pagetiles::calls(&w1, &pool, &crate::pandora_pagetiles::linear_regions(&[
            Update { tile: 0, to: None }, Update { tile: 1, to: Some(b) },
        ]));
        assert_eq!(remap.len(), 1, "map and unmap the disjoint tiles in one call");
        // List 1 reads window 1's tile 0 (page A) and window 2's tile 1;
        // list 2 reads window 1 after the combined mapping edit.
        let l1 = rig.list(|list| {
            // SAFETY: an open list; live buffers in the common state.
            unsafe {
                list.CopyBufferRegion(&back, 0, &w1, 0, TILE);
                list.CopyBufferRegion(&back, TILE, &w2, TILE, TILE);
            }
        });
        let l2 = rig.list(|list| {
            // SAFETY: an open list. Tier 2 NULL tiles read as zeros.
            unsafe {
                list.CopyBufferRegion(&back, 2 * TILE, &w1, TILE, TILE);
                list.CopyBufferRegion(&back, 7 * TILE, &w1, 0, TILE);
            }
        });
        // A shader reads window 2's tile 1 (page A) and writes it out.
        let out = uav_buffer(&device, TILE);
        let shader = copy_shader(&device);
        let l3 = rig.list(|list| {
            // SAFETY: an open list; the shader's own root signature; live
            // buffers (the window promoted to a shader resource).
            unsafe {
                list.SetComputeRootSignature(&shader.0);
                list.SetPipelineState(&shader.1);
                list.SetComputeRootShaderResourceView(0, w2.GetGPUVirtualAddress() + TILE);
                list.SetComputeRootUnorderedAccessView(1, out.GetGPUVirtualAddress());
                list.Dispatch((TILE / 4 / 64) as u32, 1, 1);
                crate::barstat::rb(list, &[crate::host::transition(&out, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyBufferRegion(&back, 3 * TILE, &out, 0, TILE);
                crate::barstat::rb(list, &[crate::host::transition(&out, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            }
        });
        send(&rig, vec![prelude, l1, l2, l3], vec![(0, first), (2, remap)]);
        // The next submission: page A written again, published into its
        // pool tile; window 1's tile 0 shows page A again.
        let (again, prelude) = publish(&mut rig, &pool, &[(a, page_a2.clone())]);
        // Put a read through a still-mapped alias and its overwrite into
        // one Execute, with no tile call to separate the two accesses.
        let before = copy_out(&mut rig, &w2, TILE, &back, 6 * TILE, TILE);
        let calls = map_tile(&w1, 0, a);
        let l4 = rig.list(|list| {
            // SAFETY: an open list; live buffers in the common state.
            unsafe {
                list.CopyBufferRegion(&back, 4 * TILE, &w1, 0, TILE);
                list.CopyBufferRegion(&back, 5 * TILE, &w2, TILE, TILE);
            }
        });
        send(&rig, vec![before, prelude, l4], vec![(2, calls)]);
        rig.finish();
        // SAFETY: the read-back buffer holds eight tiles the lists wrote.
        let got = unsafe { std::slice::from_raw_parts(map(&back).cast_const(), 8 * TILE as usize) };
        let tile = |i: usize| &got[i * TILE as usize..(i + 1) * TILE as usize];
        assert!(tile(0) == &page_a[..], "list 1: window 1 shows page A");
        assert!(tile(1) == &page_a[..], "list 1: window 2 shows page A through the same pool tile");
        assert!(tile(2) == &page_b[..], "list 2: window 1's tile 1 remapped to page B");
        assert!(tile(3) == &page_a[..], "a shader reads the page through window 2");
        assert!(tile(4) == &page_a2[..], "page A published again: window 1");
        assert!(tile(5) == &page_a2[..], "page A published again: window 2, nothing remapped");
        assert!(tile(6) == &page_a[..], "the earlier read in the second Execute saw the old bytes");
        assert!(tile(7).iter().all(|&b| b == 0), "list 2: window 1's tile 0 was unmapped");
        // RAM as the page was copied: as it is; RAM changed with nothing
        // told: a write nobody told of; RAM changed and told since: not.
        let ram_as = |bytes: Vec<u8>| move |_: Page, dst: &mut [u8]| {
            dst.copy_from_slice(&bytes);
            true
        };
        assert_eq!(again.verified(&[None], &mut ram_as(page_a2.clone())).0, [1, 0, 0, 0, 0, 0, 0, 0], "as copied");
        let (v, untold) = again.verified(&[None], &mut ram_as(page_b.clone()));
        assert_eq!((v[2], v[6], untold.len()), (1, 1, 1), "changed with nothing told");
        let (v, untold) = again.verified(&[Some(9)], &mut ram_as(page_b.clone()));
        assert_eq!((v[2], v[6], untold.len()), (1, 0, 0), "changed and told since");
        // The read-back of the copies (verify) holds the pages too.
        let (v, _) = published.verified(&[None, None], &mut |_, _| false);
        assert_eq!(v[0], 2, "two copies checked");
        assert_eq!(v[1], 0, "the pool tiles hold what was copied");
    }

    /// The pool's books for windows: every tile is looked at; a page is
    /// copied once, whichever windows show it; a remap to a page held
    /// already copies nothing; a page written again (a write notice) is
    /// copied again; an unmapped tile has no memory, and is mapped and
    /// copied once a page is mapped there; a window gone gives its tiles
    /// back.
    #[test]
    fn a_page_is_copied_once_per_write_whichever_windows_show_it() {
        let mut core: Core<u32> = Core::new();
        let mut n = 0;
        let mut make = move || {
            n += 1;
            Some(n)
        };
        let mut views: HashMap<u64, Page> = HashMap::new();
        const BASE: u64 = 0x5_0000_0000;
        for k in 0..4u64 {
            views.insert((BASE >> 16) + k, (9, k * TILE));
        }
        core.add_linear(1, BASE, 4, true);
        core.add_linear(2, BASE + TILE, 2, true);
        // Every tile of a window is looked at, asked for or not.
        assert_eq!(core.pending_linear(), vec![1, 2]);
        let mut read_pages = Vec::new();
        let mut sync = |core: &mut Core<u32>, id: u64, views: &HashMap<u64, Page>, read_pages: &mut Vec<Page>| {
            let resolve = |at: u64| views.get(&(at >> 16)).copied();
            let mut read = |page: Page, _: (u32, u32), _: u64| {
                read_pages.push(page);
                Read::Done
            };
            core.sync_linear(id, Clock::default(), &resolve, &mut make, &mut read)
        };
        let s = sync(&mut core, 1, &views, &mut read_pages);
        assert_eq!(s.synced.converts.len(), 4);
        assert_eq!(crate::pandora_pagetiles::linear_regions(&s.synced.updates).len(), 1, "one run of pool tiles");
        // Window 2 shows pages 1 and 2: held already, nothing copied.
        let s = sync(&mut core, 2, &views, &mut read_pages);
        assert!(s.synced.converts.is_empty());
        assert_eq!(s.kept, 2);
        assert_eq!(core.linear_slots, 4);
        assert_eq!(core.linear_mapped, 6);
        // Nothing noted: nothing to look at.
        assert!(core.pending_linear().is_empty());
        // Page 2 written by DirectStorage again: both windows look; one copy.
        assert!(core.stream_written((9, 2 * TILE)));
        assert_eq!(core.pending_linear(), vec![1, 2]);
        read_pages.clear();
        sync(&mut core, 1, &views, &mut read_pages);
        sync(&mut core, 2, &views, &mut read_pages);
        assert_eq!(read_pages, vec![(9, 2 * TILE)]);
        // Window 1's tile 3 remapped onto page 1 (a page-mapping copy): no
        // copy, the same pool tile as tile 1.
        views.insert((BASE >> 16) + 3, (9, TILE));
        core.remapped(BASE + 3 * TILE, TILE, &|at| views.get(&(at >> 16)).copied());
        read_pages.clear();
        let s = sync(&mut core, 1, &views, &mut read_pages);
        assert!(read_pages.is_empty());
        assert_eq!(s.synced.updates.len(), 1);
        assert_eq!(core.linear_slots, 3, "page 3's pool tile went back");
        // Tile 0 unmapped: no memory.
        views.remove(&(BASE >> 16));
        core.remapped(BASE, TILE, &|at| views.get(&(at >> 16)).copied());
        let s = sync(&mut core, 1, &views, &mut read_pages);
        assert_eq!(s.synced.updates, vec![Update { tile: 0, to: None }]);
        assert_eq!(s.unmapped, 1);
        // A copy of ours wrote page 1: copied again, counted as written by
        // another writer.
        core.written((9, TILE));
        read_pages.clear();
        let s = sync(&mut core, 1, &views, &mut read_pages);
        assert_eq!(read_pages, vec![(9, TILE)]);
        assert_eq!(s.uncertain, 1);
        // Page 0 mapped again later under tile 0: mapped and copied.
        views.insert(BASE >> 16, (9, 0));
        core.remapped(BASE, TILE, &|at| views.get(&(at >> 16)).copied());
        read_pages.clear();
        let s = sync(&mut core, 1, &views, &mut read_pages);
        assert_eq!((s.synced.updates.len(), read_pages.clone()), (1, vec![(9, 0)]));
        // The windows gone: every pool tile back.
        core.remove(1, Clock::default());
        core.remove(2, Clock::default());
        assert_eq!((core.linear_slots, core.linear_mapped, core.mapped), (0, 0, 0));
    }
}
