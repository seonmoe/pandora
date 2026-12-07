//! Streamed textures as the title's own pages (`VICTORY_TILES=1`; off by
//! default, and with it off nothing here runs).
//!
//! The title streams its textures into physical pages of a page pool and
//! maps those pages under the textures' addresses in its graphics window
//! (`XMemMapPhysicalPages`, `...Scatter`, the queue's
//! `CopyPageMappingsBatchX`). Before this, each such texture had a host
//! copy of its own, filled from its whole memory (detiled on the PC) every
//! time a page of it was found changed. Here such a texture's host copy is
//! a reserved texture (`64KB_UNDEFINED_SWIZZLE`) whose tiles are mapped onto
//! a pool of the card's memory, one 64 KiB tile per title page in use, the
//! way the title maps its pages: the same page under two textures is the
//! same tile, a remap is a change of tile mappings, an unmapped page is a
//! tile without memory (it reads zeros).
//!
//! Why one tile is one page: the card's 64 KiB tile of a 2D texture holds
//! the same texel rectangle as the console's 64 KiB block for every element
//! size (1 B 256x256, 2 B 256x128, 4 B 128x128, 8 B 128x64, 16 B 64x64
//! elements; measured on the RTX 5090 and the software adapter, see the
//! tests), so the blocks of a mip outside the console's mip tail are the
//! card's tiles of that mip, in order. Mips the card packs, and those the
//! console keeps in its tail, are not the title's pages one to one: they get
//! tiles of their own and are uploaded as before.
//!
//! What happens where:
//! - The mappings: the runtime tells of every view the title maps and
//!   unmaps (`crate::inplace::title_memory_view`, `crate::watch`). Known
//!   textures retain the physical page selected by each change ([`remapped`]).
//!   At submission of a list that samples the texture, the noted tiles
//!   are mapped to those pages (`UpdateTileMappings` on the
//!   host's queue, ahead of the list, as the levels on demand of
//!   `crate::tiles` are given).
//! - The contents, with `VICTORY_PRELUDE_UPLOADS=1` (else, or with
//!   `VICTORY_TILES_CONVERT=0`, the uploads of before fill every level, and
//!   upload again when a tile is mapped anew). A page's contents are
//!   certain once DirectStorage wrote it through its list of pages (the
//!   title's protocol: nothing writes a streamed page between the request's
//!   completion and the texture's publication), until something else writes
//!   it or it is mapped anew where it was mapped nowhere ([`Core`]'s notes).
//!   Only such a page is converted: in the submission's steps its 64 KiB are
//!   read (through our view of its section, by the kernel), in the list's
//!   prelude a shader moves the elements from the console's block layout
//!   (the XOR modes too) into a linear tile, and the tile is copied into the
//!   texture's tile. Each pool tile knows how often its page was written and
//!   which write it was converted from, so a page is converted once per
//!   write, whichever texture shows it. A level with a tile whose page is
//!   not certain (or could not be read) is the uploads': they fill the
//!   levels from the lowest such one on ([`Streamed::upload_from`]; every
//!   level when a texture is made, the first not mirrored once conversions
//!   give the others), and a tile the uploads of the submission do not fill
//!   has no memory rather than what its pool tile held. No tile shows
//!   contents nobody gave it.
//! - A pool tile is keyed by the page, the host format, the console mode
//!   and the tile's place as far as an XOR mode's address bits name it: two
//!   textures that read one page differently keep tiles of their own.
//! - Asset loader writeback also supplies page content at its checked
//!   completion ([`assets_published`]).
//! - `VICTORY_TILES_VERIFY=1` reads converted tiles back and compares them
//!   with the CPU's placing of the bytes converted, and those bytes with the
//!   page then, and says every mismatch.
//!
//! shortcut: the mappings follow the title's views as they are when the
//! list is submitted, not when the title submitted it (as the uploads of
//! before read title memory then too).

use std::collections::{BTreeMap, HashMap, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use victory_formats::texture::{Dimension, Layout};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// A tile, and a title page: 64 KiB.
const TILE: u64 = 64 << 10;

/// Tiles in one heap of the textures' pool (64 MiB).
const HEAP_TILES: u32 = 1024;

/// Tiles in one heap of the page-pool buffers' pool (256 MiB): fewer heaps,
/// fewer `UpdateTileMappings` calls (one per resource and heap).
pub(crate) const BUFFER_HEAP_TILES: u32 = 4096;

/// When a pool tile given back may be given again: once every submission
/// that may still read it through an old mapping has finished on the card.
/// `stamp`: the submissions begun or made by the title so far (the newest
/// that may name the tile); `done`: the newest of which it and all before it
/// have finished ([`crate::host::submissions`]).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct Clock {
    pub(crate) stamp: u64,
    pub(crate) done: u64,
}

/// `VICTORY_TILES=1`, or `VICTORY_NATIVE=1` without `VICTORY_TILES=0`.
pub(crate) fn on() -> bool {
    let on = crate::asked_for!("VICTORY_TILES", crate::asked_for!("VICTORY_NATIVE"));
    static SAID: std::sync::Once = std::sync::Once::new();
    if on {
        SAID.call_once(|| tracing::info!("streamed textures are reserved textures over the title's pages (VICTORY_TILES)"));
    }
    on
}

/// Whether 64 KiB textures are made reserved over the title's pages ([`on`],
/// with `VICTORY_PRELUDE_UPLOADS=1`: the uploads that fill the levels not
/// converted must run in the submission that maps their tiles, before the
/// list that samples them).
pub(crate) fn mirroring() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    on() && *ON.get_or_init(|| {
        let can = crate::texture::prelude_uploads();
        if !can {
            tracing::warn!("VICTORY_TILES: textures are mirrored only with VICTORY_PRELUDE_UPLOADS=1; not mirrored");
        }
        can
    })
}

/// Whether pages are converted on the card ([`on`], with
/// `VICTORY_PRELUDE_UPLOADS=1`, unless `VICTORY_TILES_CONVERT=0`): else the
/// uploads of before fill the tiles.
pub(crate) fn converting() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        if !on() {
            return false;
        }
        let asked = std::env::var_os("VICTORY_TILES_CONVERT").is_none_or(|v| v != "0");
        let can = crate::texture::prelude_uploads();
        if asked && !can {
            tracing::warn!(
                "VICTORY_TILES: pages are converted on the card only with VICTORY_PRELUDE_UPLOADS=1; the uploads fill the tiles as before"
            );
        }
        tracing::info!(converting = asked && can, "VICTORY_TILES: how the tiles get their contents");
        asked && can
    })
}

/// Why a texture is made the old way.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Fallback {
    /// Not a 2D texture of one layer in a 64 KiB mode the blocks of which
    /// can be addressed.
    Mode = 0,
    /// Its memory does not start on a 64 KiB boundary.
    Unaligned,
    /// Its memory is not all in a reservation of the title's into which
    /// only pages are mapped.
    Window,
    /// The card cuts it into tiles of other shapes than the console's blocks.
    Shape,
    /// Every level is in the console's mip tail or packed by the card.
    Tail,
    /// No reserved texture, no tiling, or no tiles for its packed levels.
    Refused,
}

const FALLBACKS: [&str; 6] = [
    "not a 64 KiB 2D mode",
    "not on a 64 KiB boundary",
    "outside the page windows",
    "tile shapes differ",
    "every level in the tail",
    "refused by the card",
];

/// Textures made the old way, by [`Fallback`].
static FALLEN: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub(crate) fn fell_back(why: Fallback) {
    FALLEN[why as usize].fetch_add(1, Relaxed);
}

/// Since the start: such textures alive (0), made (1); tiles mapped now
/// (2); tile mapping changes (3); `UpdateTileMappings` calls (4);
/// microseconds of the submissions' mapping steps (5); pages converted (6);
/// conversions left out, the tile holding its page already (7);
/// pages that could not be read for a conversion (8); unused (9);
/// conversions left for
/// later, their level not shown (10); pages written told (11); tiles of
/// the levels not mirrored, given at the start (12); tiles no pool tile
/// could be had for (13); XOR textures whose small levels have no upload
/// (14); uploads of the levels not mirrored (15).
/// With conversions: tiles left to the uploads, their page not certain
/// (16); tiles kept without memory until the uploads fill them (17);
/// textures whose uploads begin at a later level now (18); uploads left out
/// by their pages' notes (19); with `VICTORY_TILES_VERIFY=1`: tiles verified
/// (20), tiles that differ (21), pages changed since their conversion (22);
/// page notes asked in vain, a page not certain (23).
///
/// Asset writebacks (37), pages made certain (38), frames (39), reads
/// refused by the tile budget (40), and deferred tile conversions (41).
pub(crate) static STATS: [AtomicU64; 42] = [const { AtomicU64::new(0) }; 42];

/// The host's [`Clock`] now.
pub(crate) fn clock() -> Clock {
    let (started, finished) = crate::host::submissions();
    Clock { stamp: started, done: finished }
}

// ---------------------------------------------------------------- geometry

/// One tile of a mirrored level: the level, the tile's place in it (in
/// tiles), and where its console block lies from the texture's start.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct TileAt {
    pub(crate) mip: u32,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) offset: u64,
}

/// How the card cuts a texture into tiles: the tile's texels, and the
/// width and height in tiles of each level that has tiles of its own.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Tiling {
    pub(crate) shape: [u32; 2],
    pub(crate) standard: Vec<[u32; 2]>,
}

/// What a texture's tiles are: the mirrored ones, how many levels that is,
/// the block (in elements and in texels), its address bits, the element's
/// bytes, and each mirrored level's size in texels.
#[derive(Debug, Clone)]
pub(crate) struct Plan {
    pub(crate) tiles: Vec<TileAt>,
    pub(crate) mirrored: u32,
    pub(crate) block: [u32; 2],
    pub(crate) texels: [u32; 2],
    pub(crate) bits: [[u16; 3]; 16],
    pub(crate) element_bytes: u32,
    pub(crate) sizes: Vec<[u32; 2]>,
    /// The element coordinate bits above the block that its address bits
    /// name (an XOR mode's pipe bits; none for the other modes): a page
    /// shown where these differ holds other texels.
    pub(crate) mask: [u32; 2],
    /// Texels along an element's side: 4 for block compression, else 1.
    pub(crate) side: u32,
    /// The console mode (its number).
    pub(crate) mode: u32,
}

/// Whether a texture of console layout `layout` can be mirrored before a
/// reserved texture is made for it (the shape is checked by [`plan`]).
pub(crate) fn fits(layout: &Layout) -> Result<(), Fallback> {
    let d = &layout.desc;
    if d.dimension != Dimension::Tex2d || d.depth != 1 || d.samples != 1 || layout.thick || layout.alignment != TILE {
        return Err(Fallback::Mode);
    }
    match layout.block_bits() {
        Some(_) => Ok(()),
        // An XOR mode is addressed only at a block boundary.
        None if d.swizzle.xor() => Err(Fallback::Unaligned),
        None => Err(Fallback::Mode),
    }
}

/// The mirrored tiles of a texture `width` x `height` texels of console
/// layout `layout` that the card cuts as `tiling`: the levels before both
/// the console's tail and the card's packed levels.
pub(crate) fn plan(layout: &Layout, tiling: &Tiling, width: u32, height: u32) -> Result<Plan, Fallback> {
    fits(layout)?;
    let d = &layout.desc;
    let bits = layout.block_bits().ok_or(Fallback::Mode)?;
    let [bw, bh, _] = layout.block;
    let texels = [bw * d.block, bh * d.block];
    if tiling.shape != texels {
        return Err(Fallback::Shape);
    }
    let mirrored = (tiling.standard.len() as u32).min(layout.first_tail_mip).min(layout.mips.len() as u32);
    if mirrored == 0 {
        return Err(Fallback::Tail);
    }
    let mut tiles = Vec::new();
    let mut sizes = Vec::with_capacity(mirrored as usize);
    for mip in 0..mirrored {
        let m = &layout.mips[mip as usize];
        let [across_tiles, down_tiles] = tiling.standard[mip as usize];
        let (across, down) = (m.pitch / bw, m.rows / bh);
        if m.tail.is_some()
            || across_tiles != m.width.div_ceil(bw)
            || down_tiles != m.height.div_ceil(bh)
            || across_tiles > across
            || down_tiles > down
        {
            return Err(Fallback::Shape);
        }
        for y in 0..down_tiles {
            for x in 0..across_tiles {
                let block = u64::from(y) * u64::from(across) + u64::from(x);
                tiles.push(TileAt { mip, x, y, offset: m.offset + block * TILE });
            }
        }
        sizes.push([(width >> mip).max(1), (height >> mip).max(1)]);
    }
    let named = |axis: usize| bits.iter().fold(0u32, |m, b| m | u32::from(b[axis]));
    let mask = [named(0) & !(bw - 1), named(1) & !(bh - 1)];
    Ok(Plan { tiles, mirrored, block: [bw, bh], texels, bits, element_bytes: d.element_bytes, sizes, mask, side: d.block, mode: d.swizzle.0 })
}

// -------------------------------------------------------------------- pool

struct PoolHeap<H> {
    heap: H,
    /// Free tiles, the lowest last.
    free: Vec<u32>,
    /// Tiles given back, and the submission after whose end they may be
    /// given again.
    cooling: std::collections::VecDeque<(u32, u64)>,
    used: u32,
}

/// Heaps of tiles: tiles are taken one by one and given back to cool.
pub(crate) struct Pool<H> {
    heaps: Vec<Option<PoolHeap<H>>>,
    /// Tiles in one heap.
    tiles: u32,
    /// Heaps are never given back (the page-pool buffers' pool: made off
    /// the pool's lock, ahead of need, and kept; no heap made and dropped by
    /// turns).
    keep: bool,
}

impl<H: Clone> Pool<H> {
    pub(crate) const fn new() -> Pool<H> {
        Pool::with_tiles(HEAP_TILES)
    }

    /// A pool whose heaps hold `tiles` tiles each.
    pub(crate) const fn with_tiles(tiles: u32) -> Pool<H> {
        Pool { heaps: Vec::new(), tiles, keep: false }
    }

    /// A pool whose heaps (of `tiles` tiles) are added from outside
    /// ([`Pool::add_heap`]) and kept.
    pub(crate) const fn kept(tiles: u32) -> Pool<H> {
        Pool { heaps: Vec::new(), tiles, keep: true }
    }

    /// Tiles free now or once the submissions up to `done` have finished.
    pub(crate) fn room(&mut self, done: u64) -> u64 {
        self.trim(done);
        self.heaps.iter().flatten().map(|h| h.free.len() as u64).sum()
    }

    /// Tiles given back that wait for submissions to finish.
    pub(crate) fn cooling(&self) -> u64 {
        self.heaps.iter().flatten().map(|h| h.cooling.len() as u64).sum()
    }

    /// Adds `heap`, made by the caller (off any lock), all of it free.
    pub(crate) fn add_heap(&mut self, heap: H) {
        let fresh = PoolHeap { heap, free: (0..self.tiles).rev().collect(), cooling: Default::default(), used: 0 };
        match self.heaps.iter().position(Option::is_none) {
            Some(i) => self.heaps[i] = Some(fresh),
            None => self.heaps.push(Some(fresh)),
        }
    }

    /// A free tile (its heap's place, the tile), from a new heap `make`
    /// gives if none is free.
    pub(crate) fn take(&mut self, done: u64, make: &mut dyn FnMut() -> Option<H>) -> Option<(u32, u32)> {
        self.take_near(done, None, make)
    }

    fn take_near(&mut self, done: u64, near: Option<u32>, make: &mut dyn FnMut() -> Option<H>) -> Option<(u32, u32)> {
        self.trim(done);
        if let Some(i) = near
            && let Some(h) = self.heaps.get_mut(i as usize).and_then(Option::as_mut)
            && let Some(tile) = h.free.pop()
        {
            h.used += 1;
            return Some((i, tile));
        }
        for (i, slot) in self.heaps.iter_mut().enumerate() {
            let Some(h) = slot else {
                continue;
            };
            if let Some(tile) = h.free.pop() {
                h.used += 1;
                return Some((i as u32, tile));
            }
        }
        let heap = make()?;
        let mut fresh = PoolHeap { heap, free: (0..self.tiles).rev().collect(), cooling: Default::default(), used: 1 };
        let tile = fresh.free.pop()?;
        let index = match self.heaps.iter().position(Option::is_none) {
            Some(i) => {
                self.heaps[i] = Some(fresh);
                i
            }
            None => {
                self.heaps.push(Some(fresh));
                self.heaps.len() - 1
            }
        };
        Some((index as u32, tile))
    }

    /// Tiles that cooled are free again; one heap none of whose tiles is
    /// taken goes back to the card if the others have a quarter of a heap
    /// free (no heap made and dropped by turns).
    fn trim(&mut self, done: u64) {
        for h in self.heaps.iter_mut().flatten() {
            while h.cooling.front().is_some_and(|c| c.1 <= done) {
                let (tile, _) = h.cooling.pop_front().unwrap_or_default();
                h.free.push(tile);
            }
        }
        if self.keep {
            return;
        }
        let idle = self.heaps.iter().rposition(|h| h.as_ref().is_some_and(|h| h.used == 0 && h.cooling.is_empty()));
        if let Some(i) = idle {
            let free_elsewhere: usize =
                self.heaps.iter().enumerate().filter(|(k, _)| *k != i).filter_map(|(_, h)| h.as_ref()).map(|h| h.free.len()).sum();
            if free_elsewhere >= (self.tiles / 4) as usize {
                self.heaps[i] = None;
            }
        }
    }

    /// Gives `tile` of the heap at `heap` back, to be given again once the
    /// submissions up to `stamp` have finished ([`Clock`]).
    pub(crate) fn give(&mut self, stamp: u64, heap: u32, tile: u32) {
        if let Some(Some(h)) = self.heaps.get_mut(heap as usize) {
            h.used = h.used.saturating_sub(1);
            h.cooling.push_back((tile, stamp));
        }
    }

    pub(crate) fn heap(&self, heap: u32) -> Option<&H> {
        self.heaps.get(heap as usize)?.as_ref().map(|h| &h.heap)
    }

    /// The bytes of the heaps, and of the tiles in use.
    pub(crate) fn bytes(&self) -> (u64, u64) {
        let heaps = self.heaps.iter().flatten();
        let used: u64 = heaps.clone().map(|h| u64::from(h.used)).sum();
        (heaps.count() as u64 * u64::from(self.tiles) * TILE, used * TILE)
    }
}

// ------------------------------------------------------------------ mirror

/// A title page: its section and the byte offset in it.
pub(crate) type Page = (usize, u64);
/// A pool tile's key: the page, the host format, the tile's place as far as
/// the block's address bits name it ([`Plan::mask`]), and the console mode
/// (two textures that read one page in other modes see other texels).
type Key = (usize, u64, u32, u32, u32);

/// What is known of where a page's bytes came from.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Note {
    /// DirectStorage wrote it into the page's list of pages, and nothing
    /// else wrote or remapped it since (see [`Core::stream_written`]).
    certain: bool,
    /// Writes and remaps told of.
    generation: u64,
    #[cfg(feature = "diagnostics")]
    source: Option<&'static std::panic::Location<'static>>,
}

/// A pool tile holding a page.
struct Slot {
    heap: u32,
    tile: u32,
    /// `None` once the page's section is gone: kept for the textures that
    /// still map it until they are looked at again.
    key: Option<Key>,
    refs: u32,
    /// How often its page was written, and at which of those it was last
    /// converted (`u64::MAX`: never).
    written: u64,
    converted: u64,
    /// The textures' tiles that map it.
    users: Vec<(u64, u32)>,
    /// A page-pool buffer's tile (`crate::pandora_pagebuf`): the page's bytes as
    /// they are, keyed with [`LINEAR`].
    linear: bool,
}

/// The format and the mode of the tiles of page-pool buffers
/// (`crate::pandora_pagebuf`): no texture has them, so a page a buffer shows has a
/// pool tile of its own beside any a texture converted it into.
pub(crate) const LINEAR: u32 = u32::MAX;

/// A texture's mirrored tiles and what they map.
struct Tex {
    base: u64,
    format: u32,
    mode: u32,
    block: [u32; 2],
    mask: [u32; 2],
    mirrored: u32,
    tiles: Vec<TileAt>,
    /// Physical inputs selected at XMem's mapping hand-off. Linear buffer
    /// windows resolve their requested pages in their own submission path.
    sources: Vec<Option<Page>>,
    current: Vec<Option<u32>>,
    pending: Vec<u32>,
    queued: Vec<bool>,
    /// Tiles whose conversion waits for a view of their level.
    parked: Vec<u32>,
    /// Tiles that want a page whose contents a conversion did not give
    /// (not certain, or the read failed): their level is the uploads'.
    unready: Vec<bool>,
    /// The first level shown so far (`u32::MAX`: none yet).
    first: u32,
}

/// A change of a tile's mapping: the tile (by its place in the plan) and
/// the pool tile (heap, tile) it maps now, if any.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Update {
    pub(crate) tile: u32,
    pub(crate) to: Option<(u32, u32)>,
}

/// A tile whose page was converted into it: the tile, its pool slot, the
/// page's write count converted, and the page.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Convert {
    pub(crate) tile: u32,
    pub(crate) slot: u32,
    pub(crate) written: u64,
    pub(crate) page: Page,
}

/// What one look at a texture's noted tiles found.
#[derive(Debug, Default)]
pub(crate) struct Synced {
    pub(crate) updates: Vec<Update>,
    pub(crate) converts: Vec<Convert>,
    /// Conversions left out (the pool tile held the page already).
    pub(crate) skipped: u64,
    /// Conversions left for when their level is shown.
    pub(crate) parked: u64,
    /// Tiles left without memory for want of a pool tile.
    pub(crate) starved: u64,
    /// Tiles whose page's contents are not certain: the uploads fill them.
    pub(crate) uncertain: u64,
    /// Conversions whose page could not be read.
    pub(crate) failed: u64,
    /// Tiles kept without memory: their contents are neither converted nor
    /// in the uploads of this submission.
    pub(crate) held: u64,
    /// Conversions left for a later submission (the budget was spent): the
    /// tile keeps what it showed.
    pub(crate) deferred: u64,
    /// The first level the uploads must fill: the lowest shown one with a
    /// tile whose contents no conversion gave; the levels mirrored when
    /// there is none (0 without conversions).
    pub(crate) old_from: u32,
}

/// What one look at a page-pool buffer's noted tiles found
/// ([`Core::sync_linear`]): the mapping changes and the pages copied
/// (`synced.updates`, `synced.converts`), tiles without a pool tile
/// (`synced.starved`), pages that could not be read (`synced.failed`) and
/// copies left for later (`synced.deferred`); then tiles that show no page
/// (they read zeros), tiles mapped onto a pool tile that held their page
/// already, and of the pages copied those no writer told of and those told
/// written by another writer than DirectStorage's lists and the asset
/// loader.
#[derive(Debug, Default)]
pub(crate) struct LinearSynced {
    pub(crate) synced: Synced,
    pub(crate) unmapped: u64,
    pub(crate) kept: u64,
    pub(crate) unknown: u64,
    pub(crate) uncertain: u64,
    /// Tiles over a page a streamed texture's tile shows: the texture's,
    /// left without memory here.
    pub(crate) textures: u64,
    /// Of the pages copied, those whose pool tile was new.
    pub(crate) fresh: u64,
}

/// How [`Core::sync`] fills tiles: whether pages are converted, and the
/// first level the uploads fill in this submission (`u32::MAX`: none).
pub(crate) struct Filling<'a> {
    /// Reads the page into the conversion of the tile.
    pub(crate) read: &'a mut dyn FnMut(Page, TileAt) -> Read,
    pub(crate) staged_from: u32,
}

/// What [`Filling::read`] did.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Read {
    /// The page is in the conversion.
    Done,
    /// It could not be read.
    Failed,
    /// Not now: the submitting thread's budget for the frame is spent
    /// ([`budget_take`]). The tile keeps what it shows until a later
    /// submission converts its page.
    Later,
}

/// The textures, the pool and what maps what.
pub(crate) struct Core<H> {
    pub(crate) pool: Pool<H>,
    /// The page-pool buffers' tiles (`crate::pandora_pagebuf`), in heaps of their
    /// own (buffers only): the textures' heaps stay as they were.
    pub(crate) buffer_pool: Pool<H>,
    slots: Vec<Option<Slot>>,
    spare: Vec<u32>,
    by_key: HashMap<Key, u32>,
    by_page: HashMap<Page, Vec<u32>>,
    /// By title page address (`>> 16`): the textures' tiles there.
    users: BTreeMap<u64, Vec<(u64, u32)>>,
    texes: HashMap<u64, Tex>,
    notes: HashMap<Page, Note>,
    /// Tiles that map a pool tile now.
    pub(crate) mapped: u64,
    /// Page-pool buffers (`crate::pandora_pagebuf`), by the number given to
    /// [`Core::add_linear`]; their tiles that map a pool tile now, and the
    /// pool tiles that hold their pages.
    linear: std::collections::HashSet<u64>,
    /// Of them, those with tiles to look at.
    linear_pending: std::collections::HashSet<u64>,
    pub(crate) linear_mapped: u64,
    pub(crate) linear_slots: u64,
}

impl<H: Clone> Core<H> {
    pub(crate) fn new() -> Core<H> {
        Core {
            pool: Pool::new(),
            buffer_pool: Pool::kept(BUFFER_HEAP_TILES),
            slots: Vec::new(),
            spare: Vec::new(),
            by_key: HashMap::new(),
            by_page: HashMap::new(),
            users: BTreeMap::new(),
            texes: HashMap::new(),
            notes: HashMap::new(),
            mapped: 0,
            linear: std::collections::HashSet::new(),
            linear_pending: std::collections::HashSet::new(),
            linear_mapped: 0,
            linear_slots: 0,
        }
    }

    /// A texture `id` at `base` of host format `format`. Keep the initial
    /// physical inputs and let the first [`Core::sync`] record their mappings.
    pub(crate) fn add(&mut self, id: u64, base: u64, format: u32, plan: &Plan, physical: &dyn Fn(u64) -> Option<Page>) {
        let tiles = plan.tiles.clone();
        let sources = tiles.iter().map(|t| physical(base + t.offset)).collect();
        for (i, t) in tiles.iter().enumerate() {
            self.users.entry((base + t.offset) >> 16).or_default().push((id, i as u32));
        }
        let n = tiles.len();
        self.texes.insert(
            id,
            Tex {
                base,
                format,
                mode: plan.mode,
                block: plan.block,
                mask: plan.mask,
                mirrored: plan.mirrored,
                tiles,
                sources,
                current: vec![None; n],
                pending: (0..n as u32).collect(),
                queued: vec![true; n],
                parked: Vec::new(),
                unready: vec![false; n],
                first: u32::MAX,
            },
        );
        if !self.linear.is_empty() {
            self.pend_linear_under(base, &plan.tiles);
        }
    }

    /// Texture `id` is gone: what its tiles mapped is given back.
    pub(crate) fn remove(&mut self, id: u64, now: Clock) {
        let Some(tex) = self.texes.remove(&id) else {
            return;
        };
        for (i, t) in tex.tiles.iter().enumerate() {
            let page = (tex.base + t.offset) >> 16;
            if let Some(users) = self.users.get_mut(&page) {
                users.retain(|&u| u != (id, i as u32));
                if users.is_empty() {
                    self.users.remove(&page);
                }
            }
            if let Some(s) = tex.current[i] {
                self.unref(s, (id, i as u32), now);
                self.mapped -= 1;
                if tex.format == LINEAR {
                    self.linear_mapped -= 1;
                }
            }
        }
        self.linear.remove(&id);
        self.linear_pending.remove(&id);
        if tex.format != LINEAR && !self.linear.is_empty() {
            self.pend_linear_under(tex.base, &tex.tiles);
        }
    }

    /// A page-pool buffer `id` (`crate::pandora_pagebuf`) over the title's memory
    /// `[base, base + tiles * 64 KiB)`: its tiles are the pages there as they
    /// are, one tile a page. An engine streaming window only registers
    /// tiles an actual legacy reader requests.
    pub(crate) fn add_linear(&mut self, id: u64, base: u64, tiles: u32, eager: bool) {
        let tiles: Vec<TileAt> = (0..tiles).map(|x| TileAt { mip: 0, x, y: 0, offset: u64::from(x) * TILE }).collect();
        let n = tiles.len();
        self.texes.insert(
            id,
            Tex {
                base,
                format: LINEAR,
                mode: LINEAR,
                block: [1, 1],
                mask: [0, 0],
                mirrored: 1,
                tiles,
                sources: Vec::new(),
                current: vec![None; n],
                pending: Vec::new(),
                queued: vec![false; n],
                parked: Vec::new(),
                unready: vec![false; n],
                first: 0,
            },
        );
        self.linear.insert(id);
        if eager {
            self.require_linear(id, 0..n as u32);
        }
    }

    /// Register newly requested legacy pages before the reader is sent.
    pub(crate) fn require_linear(&mut self, id: u64, pages: std::ops::Range<u32>) {
        let Some(tex) = self.texes.get_mut(&id) else { return };
        for tile in pages {
            let at = (tex.base + u64::from(tile) * TILE) >> 16;
            self.users.entry(at).or_default().push((id, tile));
            if !tex.queued[tile as usize] {
                tex.queued[tile as usize] = true;
                tex.pending.push(tile);
            }
        }
        self.linear_pending.insert(id);
    }

    pub(crate) fn linear_required(&self, id: u64, at: u64) -> bool {
        self.users.get(&(at >> 16)).is_some_and(|users| users.iter().any(|&(user, _)| user == id))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn probe_linear(&self, id: u64, at: u64) -> Option<(u64, u64, u64)> {
        let tex = self.texes.get(&id)?;
        let tile = at.checked_sub(tex.base)? / TILE;
        let slot = self.slots.get(tex.current.get(tile as usize)?.as_ref().copied()? as usize)?.as_ref()?;
        Some((tile, slot.written, slot.converted))
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn probe_source(&self, page: Page) -> Option<&'static std::panic::Location<'static>> {
        self.notes.get(&page)?.source
    }

    /// Of page-pool buffer `id`: its first address, and per tile the page its
    /// pool tile holds (none: no memory) with the generation of what was
    /// told of that page.
    pub(crate) fn linear_tiles(&self, id: u64) -> Option<(u64, Vec<Option<(Page, Option<u64>)>>)> {
        let tex = self.texes.get(&id)?;
        let tiles = tex
            .current
            .iter()
            .map(|s| {
                let key = s.and_then(|s| self.slots.get(s as usize)?.as_ref()?.key)?;
                let page = (key.0, key.1);
                Some((page, self.notes.get(&page).map(|n| n.generation)))
            })
            .collect();
        Some((tex.base, tiles))
    }

    /// The page-pool buffers, by number.
    pub(crate) fn linear_ids(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.linear.iter().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Whether a streamed texture's tile shows the title's 64 KiB page at
    /// `at` (`crate::pandora_pagebuf`: the page is the texture's; a page-pool
    /// buffer's tile there stays without memory).
    pub(crate) fn texture_page(&self, at: u64) -> bool {
        self.users
            .get(&(at >> 16))
            .is_some_and(|users| users.iter().any(|(id, _)| self.texes.get(id).is_some_and(|t| t.format != LINEAR)))
    }

    /// The page-pool buffers' tiles at the pages of `tiles` of a texture at
    /// `base` are looked at again (the texture came or went).
    fn pend_linear_under(&mut self, base: u64, tiles: &[TileAt]) {
        let started = std::time::Instant::now();
        let mut found: Vec<(u64, u32)> = Vec::new();
        for t in tiles {
            if let Some(users) = self.users.get(&((base + t.offset) >> 16)) {
                found.extend(users.iter().copied().filter(|u| self.linear.contains(&u.0)));
            }
        }
        for user in &found {
            Self::pend(&mut self.texes, &mut self.linear_pending, *user);
        }
        RECHECK[0].fetch_add(1, Relaxed);
        RECHECK[1].fetch_add(found.len() as u64, Relaxed);
        let us = started.elapsed().as_micros() as u64;
        RECHECK[2].fetch_add(us, Relaxed);
        RECHECK[3].fetch_max(us, Relaxed);
    }

    /// Tiles of page-pool buffers waiting to be looked at (each may want a
    /// pool tile).
    pub(crate) fn linear_pending_tiles(&self) -> u64 {
        self.linear_pending.iter().filter_map(|id| self.texes.get(id)).map(|t| t.pending.len() as u64).sum()
    }

    /// The page-pool buffers with tiles to look at.
    pub(crate) fn pending_linear(&self) -> Vec<u64> {
        let mut ids: Vec<u64> = self.linear_pending.iter().copied().collect();
        ids.sort_unstable();
        ids
    }

    /// Whether a writer told of `page` (DirectStorage's lists, the asset
    /// loader, a copy or file read of ours), and whether its contents are
    /// certain since; the generation of what was told.
    pub(crate) fn note_of(&self, page: Page) -> Option<(bool, u64)> {
        self.notes.get(&page).map(|n| (n.certain, n.generation))
    }

    /// A pool tile that holds a page-pool buffer's page as last told, at
    /// turn `turn` of them (for `VICTORY_PAGEPOOL_VERIFY`): its place and
    /// its page.
    pub(crate) fn linear_sample(&self, turn: usize) -> Option<((u32, u32), Page)> {
        let held = self.slots.iter().flatten().filter(|s| s.linear && s.key.is_some() && s.converted == s.written && s.refs > 0);
        let n = held.clone().count();
        if n == 0 {
            return None;
        }
        held.clone().nth(turn % n).and_then(|s| s.key.map(|k| ((s.heap, s.tile), (k.0, k.1))))
    }

    /// Looks at page-pool buffer `id`'s noted tiles (`crate::pandora_pagebuf`): each
    /// maps the pool tile of the page `resolve` says its address shows now
    /// (none: no memory, it reads zeros). A pool tile that does not hold
    /// its page as last told (made now, or the page written since: by
    /// DirectStorage's lists, the asset loader, a copy or file read of ours)
    /// gets it: `read` puts the page's 64 KiB into this submission's copies
    /// into that pool tile (its place given), linear, before the list. A
    /// page under several buffers is one pool tile and one copy. A read
    /// left for later keeps the tile's mapping and looks again.
    pub(crate) fn sync_linear(
        &mut self,
        id: u64,
        now: Clock,
        resolve: &dyn Fn(u64) -> Option<Page>,
        make: &mut dyn FnMut() -> Option<H>,
        read: &mut dyn FnMut(Page, (u32, u32), u64) -> Read,
    ) -> LinearSynced {
        let mut out = LinearSynced::default();
        let Some(mut tex) = self.texes.remove(&id) else {
            return out;
        };
        let mut pending = std::mem::take(&mut tex.pending);
        pending.sort_unstable();
        let mut again = Vec::new();
        // A mapping batch needs one queue call for every heap it touches.
        // Take new pages near the previous page in this update when possible.
        // Existing page keys keep their tiles and remain shared with aliases.
        let mut near = None;
        for &tile in &pending {
            let i = tile as usize;
            tex.queued[i] = false;
            let at = tex.base + tex.tiles[i].offset;
            let Some(page) = resolve(at) else {
                out.unmapped += 1;
                self.point(id, &mut tex, i, None, now, &mut out.synced);
                continue;
            };
            if self.texture_page(at) && !crate::pandora_engine_geo::active() {
                out.textures += 1;
                self.point(id, &mut tex, i, None, now, &mut out.synced);
                continue;
            }
            let key = (page.0, page.1, LINEAR, 0, LINEAR);
            let Some(s) = self.slot_for_near(key, now, near, make) else {
                // Left as it is (what it showed) and looked at again.
                out.synced.starved += 1;
                again.push(tile);
                continue;
            };
            let (place, held, written, fresh) = {
                let slot = self.slots[s as usize].as_ref().expect("a live slot");
                ((slot.heap, slot.tile), slot.converted == slot.written, slot.written, slot.converted == u64::MAX)
            };
            near = Some(place.0);
            if held {
                out.kept += 1;
                self.point(id, &mut tex, i, Some(s), now, &mut out.synced);
                continue;
            }
            match read(page, place, at) {
                Read::Done => {
                    out.fresh += u64::from(fresh);
                    match self.notes.get(&page) {
                        None => out.unknown += 1,
                        Some(n) if !n.certain => out.uncertain += 1,
                        Some(_) => {}
                    }
                    self.slots[s as usize].as_mut().expect("a live slot").converted = written;
                    out.synced.converts.push(Convert { tile, slot: s, written, page });
                    self.point(id, &mut tex, i, Some(s), now, &mut out.synced);
                }
                Read::Failed => {
                    // No memory rather than what the pool tile held.
                    out.synced.failed += 1;
                    self.release_unused(key, now);
                    self.point(id, &mut tex, i, None, now, &mut out.synced);
                    again.push(tile);
                }
                Read::Later => {
                    out.synced.deferred += 1;
                    self.release_unused(key, now);
                    again.push(tile);
                }
            }
        }
        for tile in again {
            if !tex.queued[tile as usize] {
                tex.queued[tile as usize] = true;
                tex.pending.push(tile);
            }
        }
        if tex.pending.is_empty() {
            self.linear_pending.remove(&id);
        }
        self.texes.insert(id, tex);
        out
    }

    fn unref(&mut self, s: u32, user: (u64, u32), now: Clock) {
        let Some(slot) = self.slots.get_mut(s as usize).and_then(Option::as_mut) else {
            return;
        };
        slot.users.retain(|&u| u != user);
        slot.refs -= 1;
        if slot.refs > 0 {
            return;
        }
        let slot = self.slots[s as usize].take().expect("a slot just looked at");
        if slot.linear {
            self.buffer_pool.give(now.stamp, slot.heap, slot.tile);
        } else {
            self.pool.give(now.stamp, slot.heap, slot.tile);
        }
        if slot.linear {
            self.linear_slots -= 1;
        }
        if let Some(key) = slot.key {
            self.by_key.remove(&key);
            let page = (key.0, key.1);
            if let Some(list) = self.by_page.get_mut(&page) {
                list.retain(|&o| o != s);
                if list.is_empty() {
                    self.by_page.remove(&page);
                }
            }
        }
        self.spare.push(s);
    }

    /// Tile `tile` of texture (or page-pool buffer, noted in `linear`) `id`
    /// is looked at again.
    fn pend(texes: &mut HashMap<u64, Tex>, linear: &mut std::collections::HashSet<u64>, (id, tile): (u64, u32)) {
        if let Some(t) = texes.get_mut(&id)
            && let Some(queued) = t.queued.get_mut(tile as usize)
            && !*queued
        {
            *queued = true;
            t.pending.push(tile);
            if t.format == LINEAR {
                linear.insert(id);
            }
        }
    }

    /// XMem completed the change of `[at, at + len)`. Retain the physical
    /// inputs for intersecting texture tiles before the next submission.
    pub(crate) fn remapped(&mut self, at: u64, len: u64, physical: &dyn Fn(u64) -> Option<Page>) -> bool {
        if self.users.is_empty() || len == 0 {
            return false;
        }
        let (first, last) = (at >> 16, at.saturating_add(len).div_ceil(TILE));
        if first >= last {
            return false;
        }
        let mut found: Vec<(u64, u32)> = Vec::new();
        for (_, users) in self.users.range(first..last) {
            found.extend_from_slice(users);
        }
        for &(id, tile) in &found {
            if let Some(texture) = self.texes.get_mut(&id)
                && let Some(source) = texture.sources.get_mut(tile as usize)
            {
                *source = physical(texture.base + texture.tiles[tile as usize].offset);
            }
            Self::pend(&mut self.texes, &mut self.linear_pending, (id, tile));
        }
        !found.is_empty()
    }

    /// Advance the tile version by the number of writes and enqueue each
    /// user once. A mapping change alone can also wake users (zero writes).
    fn touched(&mut self, page: Page, writes: u64) -> bool {
        let Some(list) = self.by_page.get(&page) else {
            return false;
        };
        for &s in list {
            if let Some(slot) = self.slots.get_mut(s as usize).and_then(Option::as_mut) {
                slot.written += writes;
                for &user in &slot.users {
                    Self::pend(&mut self.texes, &mut self.linear_pending, user);
                }
            }
        }
        true
    }

    /// DirectStorage put the bytes of `page` there (all of them or a part),
    /// through the page's list of pages: its contents are certain (the
    /// title's protocol: nothing writes a streamed page between the
    /// request's completion and the texture's publication) until something
    /// else writes or remaps it. Whether a pool tile holds the page.
    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn stream_written(&mut self, page: Page) -> bool {
        self.note_write(page, true, 1)
    }

    #[cfg_attr(feature = "diagnostics", track_caller)]
    fn note_write(&mut self, page: Page, certain: bool, writes: u64) -> bool {
        let note = self.notes.entry(page).or_default();
        #[cfg(feature = "diagnostics")]
        { note.source = Some(std::panic::Location::caller()); }
        note.certain = certain;
        note.generation += writes;
        self.touched(page, writes)
    }

    /// Something else wrote `page` (a file read, a copy of ours): its
    /// contents are not certain any more. Whether a pool tile holds it.
    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn written(&mut self, page: Page) -> bool {
        self.note_write(page, false, 1)
    }

    /// `page` was just mapped where it was mapped nowhere: whoever mapped it
    /// may give it other contents, so they are not certain any more.
    #[cfg_attr(feature = "diagnostics", track_caller)]
    pub(crate) fn fresh(&mut self, page: Page) {
        if let Some(note) = self.notes.get_mut(&page) {
            #[cfg(feature = "diagnostics")]
            { note.source = Some(std::panic::Location::caller()); }
            note.certain = false;
            note.generation += 1;
        }
        self.touched(page, u64::from(crate::pandora_engine_geo::active()));
    }

    fn certain(&self, page: Page) -> bool {
        self.notes.get(&page).is_some_and(|n| n.certain)
    }

    /// A signature of the pages `pages` and of what was told of them, if
    /// the contents of every one are certain: equal signatures, equal bytes.
    pub(crate) fn signature(&self, pages: &[Page]) -> Option<u64> {
        let mut h = 0x9E37_79B9_7F4A_7C15u64 ^ pages.len() as u64;
        for page in pages {
            let note = self.notes.get(page).filter(|n| n.certain)?;
            for v in [page.0 as u64, page.1, note.generation] {
                h = (h ^ v).wrapping_mul(0x100_0000_01B3).rotate_left(29);
            }
        }
        Some(h)
    }

    /// The pages of `section` are no more: the pool tiles that held them
    /// are no page's (a new section may come with the same handle).
    pub(crate) fn section_gone(&mut self, section: usize) {
        for texture in self.texes.values_mut() {
            for (tile, source) in texture.sources.iter_mut().enumerate() {
                if source.is_some_and(|page| page.0 == section) {
                    *source = None;
                    if !std::mem::replace(&mut texture.queued[tile], true) {
                        texture.pending.push(tile as u32);
                    }
                }
            }
        }
        let slots = &mut self.slots;
        self.by_key.retain(|key, &mut s| {
            if key.0 != section {
                return true;
            }
            if let Some(slot) = slots.get_mut(s as usize).and_then(Option::as_mut) {
                slot.key = None;
            }
            false
        });
        self.by_page.retain(|page, _| page.0 != section);
        self.notes.retain(|page, _| page.0 != section);
    }

    fn slot_for(&mut self, key: Key, now: Clock, make: &mut dyn FnMut() -> Option<H>) -> Option<u32> {
        self.slot_for_near(key, now, None, make)
    }

    fn slot_for_near(&mut self, key: Key, now: Clock, near: Option<u32>, make: &mut dyn FnMut() -> Option<H>) -> Option<u32> {
        if let Some(&s) = self.by_key.get(&key) {
            return Some(s);
        }
        let pool = if key.2 == LINEAR { &mut self.buffer_pool } else { &mut self.pool };
        let (heap, tile) = pool.take_near(now.done, near, make)?;
        let linear = key.2 == LINEAR;
        self.linear_slots += u64::from(linear);
        let slot = Slot { heap, tile, key: Some(key), refs: 0, written: 0, converted: u64::MAX, users: Vec::new(), linear };
        let s = match self.spare.pop() {
            Some(s) => {
                self.slots[s as usize] = Some(slot);
                s
            }
            None => {
                self.slots.push(Some(slot));
                self.slots.len() as u32 - 1
            }
        };
        self.by_key.insert(key, s);
        self.by_page.entry((key.0, key.1)).or_default().push(s);
        Some(s)
    }

    /// Gives back the pool tile of `key` if no tile maps it (one taken for
    /// a conversion that could not be made).
    fn release_unused(&mut self, key: Key, now: Clock) {
        let Some(&s) = self.by_key.get(&key) else {
            return;
        };
        if self.slots[s as usize].as_ref().is_some_and(|slot| slot.refs == 0) {
            let slot = self.slots[s as usize].as_mut().expect("a live slot");
            slot.refs = 1;
            let user = (u64::MAX, u32::MAX);
            slot.users.push(user);
            self.unref(s, user, now);
        }
    }

    /// Whether pool tile `s` holds a conversion of its page's last write,
    /// made while the page's contents were certain and still so.
    fn valid(&self, s: u32) -> bool {
        self.slots.get(s as usize).and_then(Option::as_ref).is_some_and(|slot| {
            slot.converted == slot.written && slot.key.is_some_and(|k| self.certain((k.0, k.1)))
        })
    }

    /// Maps tile `i` of `tex` onto `to` (or none), noting the change.
    fn point(&mut self, id: u64, tex: &mut Tex, i: usize, to: Option<u32>, now: Clock, out: &mut Synced) {
        let from = tex.current[i];
        if from == to {
            return;
        }
        let linear = u64::from(tex.format == LINEAR);
        if let Some(s) = to {
            let slot = self.slots[s as usize].as_mut().expect("a live slot");
            slot.refs += 1;
            slot.users.push((id, i as u32));
            self.mapped += 1;
            self.linear_mapped += linear;
        }
        if let Some(s) = from {
            self.unref(s, (id, i as u32), now);
            self.mapped -= 1;
            self.linear_mapped -= linear;
        }
        tex.current[i] = to;
        let place = to.and_then(|s| self.slots[s as usize].as_ref()).map(|slot| (slot.heap, slot.tile));
        out.updates.push(Update { tile: i as u32, to: place });
    }

    /// Maps the tile inputs retained at creation or the latest XMem change.
    ///
    /// With `filling` (pages converted), a tile of a level a view shows
    /// (`first` or later) gets its contents one of two ways, and never
    /// shows what the pool tile held before:
    /// - its page's contents are certain ([`Core::stream_written`]): the pool
    ///   tile holds a conversion of the page's last write, or `read` puts the
    ///   page into a conversion now;
    /// - else its level is left to the uploads ([`Synced::old_from`]); if
    ///   this submission's uploads do not fill it (below `staged_from`), the
    ///   tile is kept without memory (it reads zeros) and looked at again.
    pub(crate) fn sync(
        &mut self,
        id: u64,
        first: u32,
        now: Clock,
        make: &mut dyn FnMut() -> Option<H>,
        mut filling: Option<Filling<'_>>,
    ) -> Synced {
        let mut out = Synced::default();
        let Some(mut tex) = self.texes.remove(&id) else {
            return out;
        };
        if first < tex.first {
            tex.first = first;
            for tile in std::mem::take(&mut tex.parked) {
                if !tex.queued[tile as usize] {
                    tex.queued[tile as usize] = true;
                    tex.pending.push(tile);
                }
            }
        }
        let mut pending = std::mem::take(&mut tex.pending);
        pending.sort_unstable();
        let mut again = Vec::new();
        for &tile in &pending {
            let i = tile as usize;
            tex.queued[i] = false;
            tex.unready[i] = false;
            let t = tex.tiles[i];
            let place = ((t.x * tex.block[0]) & tex.mask[0]) | (((t.y * tex.block[1]) & tex.mask[1]) << 16);
            let page = tex.sources[i];
            let want = page.map(|p| (p.0, p.1, tex.format, place, tex.mode));
            let (Some(page), Some(key)) = (page, want) else {
                self.point(id, &mut tex, i, None, now, &mut out);
                continue;
            };
            let Some(fill) = filling.as_mut() else {
                // The uploads fill every tile.
                match self.slot_for(key, now, make) {
                    Some(s) => self.point(id, &mut tex, i, Some(s), now, &mut out),
                    None => {
                        out.starved += 1;
                        self.point(id, &mut tex, i, None, now, &mut out);
                        again.push(tile);
                    }
                }
                continue;
            };
            let shown = t.mip >= tex.first;
            let held = self.by_key.get(&key).copied();
            if held.is_some_and(|s| self.valid(s)) {
                if tex.current[i] != held {
                    out.skipped += 1;
                }
                self.point(id, &mut tex, i, held, now, &mut out);
                continue;
            }
            if !shown {
                // No view shows it: mapped as the title maps it, converted
                // when one does.
                match self.slot_for(key, now, make) {
                    Some(s) => self.point(id, &mut tex, i, Some(s), now, &mut out),
                    None => {
                        out.starved += 1;
                        self.point(id, &mut tex, i, None, now, &mut out);
                    }
                }
                tex.parked.push(tile);
                out.parked += 1;
                continue;
            }
            let mut later = false;
            let converted = self.certain(page) && {
                match self.slot_for(key, now, make) {
                    Some(s) => match (fill.read)(page, t) {
                        Read::Done => {
                            let slot = self.slots[s as usize].as_mut().expect("a live slot");
                            slot.converted = slot.written;
                            out.converts.push(Convert { tile, slot: s, written: slot.written, page });
                            self.point(id, &mut tex, i, Some(s), now, &mut out);
                            true
                        }
                        Read::Failed => {
                            out.failed += 1;
                            false
                        }
                        Read::Later => {
                            later = true;
                            false
                        }
                    },
                    None => {
                        out.starved += 1;
                        false
                    }
                }
            };
            if converted {
                continue;
            }
            if later && t.mip < fill.staged_from {
                // Not this submission: the tile keeps its mapping and what
                // that shows (the page it showed, or the last write of this
                // one converted) until a later one converts the page.
                out.deferred += 1;
                self.release_unused(key, now);
                again.push(tile);
                continue;
            }
            if !self.certain(page) {
                out.uncertain += 1;
            }
            tex.unready[i] = true;
            if t.mip >= fill.staged_from {
                // The uploads of this submission fill its level.
                match self.slot_for(key, now, make) {
                    Some(s) => self.point(id, &mut tex, i, Some(s), now, &mut out),
                    None => {
                        out.starved += 1;
                        self.point(id, &mut tex, i, None, now, &mut out);
                        again.push(tile);
                    }
                }
            } else {
                out.held += 1;
                self.point(id, &mut tex, i, None, now, &mut out);
                self.release_unused(key, now);
                again.push(tile);
            }
        }
        for tile in again {
            if !tex.queued[tile as usize] {
                tex.queued[tile as usize] = true;
                tex.pending.push(tile);
            }
        }
        out.old_from = if filling.is_some() {
            tex.tiles
                .iter()
                .zip(&tex.unready)
                .filter(|(t, unready)| **unready && t.mip >= tex.first)
                .map(|(t, _)| t.mip)
                .min()
                .unwrap_or(tex.mirrored)
        } else {
            0
        };
        self.texes.insert(id, tex);
        out
    }

    /// The pool tile (heap, tile) of `slot`.
    #[cfg(test)]
    fn place_of(&self, slot: u32) -> Option<(u32, u32)> {
        self.slots.get(slot as usize)?.as_ref().map(|s| (s.heap, s.tile))
    }
}

/// One region of `UpdateTileMappings`: a run of tiles along a row of a
/// level, onto a run of tiles of one heap (or none: no memory).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Region {
    pub(crate) mip: u32,
    pub(crate) x: u32,
    pub(crate) y: u32,
    pub(crate) count: u32,
    pub(crate) to: Option<(u32, u32)>,
}

/// `updates` as regions: neighbours along a row that go to neighbouring
/// tiles of one heap (or both to none) are one region.
pub(crate) fn regions(updates: &[Update], tiles: &[TileAt]) -> Vec<Region> {
    let mut sorted: Vec<Update> = updates.to_vec();
    sorted.sort_unstable_by_key(|u| u.tile);
    let mut out: Vec<Region> = Vec::new();
    for u in sorted {
        let t = tiles[u.tile as usize];
        if let Some(last) = out.last_mut() {
            let follows = last.mip == t.mip && last.y == t.y && last.x + last.count == t.x;
            let onto = match (last.to, u.to) {
                (None, None) => true,
                (Some((h, s)), Some((h2, s2))) => h == h2 && s + last.count == s2,
                _ => false,
            };
            if follows && onto {
                last.count += 1;
                continue;
            }
        }
        out.push(Region { mip: t.mip, x: t.x, y: t.y, count: 1, to: u.to });
    }
    out
}

/// `updates` of a buffer's tiles (tile `i` at `X = i` of its only
/// subresource) as regions: neighbours that go to neighbouring tiles of one
/// heap (or both to none) are one region.
pub(crate) fn linear_regions(updates: &[Update]) -> Vec<Region> {
    let mut sorted: Vec<Update> = updates.to_vec();
    sorted.sort_unstable_by_key(|u| u.tile);
    let mut out: Vec<Region> = Vec::new();
    for u in sorted {
        if let Some(last) = out.last_mut() {
            let follows = last.x + last.count == u.tile;
            let onto = match (last.to, u.to) {
                (None, None) => true,
                (Some((h, s)), Some((h2, s2))) => h == h2 && s + last.count == s2,
                _ => false,
            };
            if follows && onto {
                last.count += 1;
                continue;
            }
        }
        out.push(Region { mip: 0, x: u.tile, y: 0, count: 1, to: u.to });
    }
    out
}

/// One `UpdateTileMappings` call, made ready while a submission is prepared
/// and made on the queue just before the list that needs it is executed
/// ([`send_ordered`]).
pub(crate) struct TileCall {
    texture: ID3D12Resource,
    heap: Option<ID3D12Heap>,
    coords: Vec<D3D12_TILED_RESOURCE_COORDINATE>,
    sizes: Vec<D3D12_TILE_REGION_SIZE>,
    flags: Vec<D3D12_TILE_RANGE_FLAGS>,
    starts: Vec<u32>,
    counts: Vec<u32>,
}

// SAFETY: a reserved texture and a heap of the device (held for the call),
// named only in a queue call, which any thread may make; plain arrays.
unsafe impl Send for TileCall {}
// SAFETY: as above; nothing is changed through a shared reference.
unsafe impl Sync for TileCall {}

impl TileCall {
    /// Makes the call on `queue`.
    pub(crate) fn make(&self, queue: &ID3D12CommandQueue) {
        // SAFETY: a live reserved texture and, unless every range is null, a
        // live heap of the pool (both held here); as many regions as ranges,
        // each range as many tiles as its region, in arrays of `self`.
        unsafe {
            queue.UpdateTileMappings(
                &self.texture,
                self.coords.len() as u32,
                Some(self.coords.as_ptr()),
                Some(self.sizes.as_ptr()),
                self.heap.as_ref(),
                self.flags.len() as u32,
                Some(self.flags.as_ptr()),
                Some(self.starts.as_ptr()),
                Some(self.counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
    }
}

/// A decided mapping edit. It holds the selected heap through encoding,
/// even if the pool changes before the submission reaches its worker.
pub(crate) struct TilePlan {
    texture: ID3D12Resource,
    heap: Option<ID3D12Heap>,
    regions: Vec<Region>,
}

impl TilePlan {
    /// Builds the parallel D3D12 argument arrays without looking at the pool.
    pub(crate) fn encode(self) -> TileCall {
        let Self { texture, heap, regions } = self;
        let n = regions.len();
        let mut call = TileCall {
            texture, heap,
            coords: Vec::with_capacity(n), sizes: Vec::with_capacity(n), flags: Vec::with_capacity(n),
            starts: Vec::with_capacity(n), counts: Vec::with_capacity(n),
        };
        for r in regions {
            call.coords.push(D3D12_TILED_RESOURCE_COORDINATE { X: r.x, Y: r.y, Z: 0, Subresource: r.mip });
            call.sizes.push(D3D12_TILE_REGION_SIZE { NumTiles: r.count, ..Default::default() });
            call.flags.push(if r.to.is_some() { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_NULL });
            call.starts.push(r.to.map_or(0, |t| t.1));
            call.counts.push(r.count);
        }
        call
    }
}

/// Groups disjoint `regions` of `texture` into one plan per heap.
pub(crate) fn tile_plans<H: AsRef<ID3D12Heap> + Clone>(texture: &ID3D12Resource, pool: &Pool<H>, regions: &[Region]) -> Vec<TilePlan> {
    let mut groups: Vec<(Option<u32>, Vec<Region>)> = Vec::new();
    for r in regions {
        let heap = r.to.map(|t| t.0);
        match groups.iter_mut().find(|g| g.0 == heap) {
            Some(g) => g.1.push(*r),
            None => groups.push((heap, vec![*r])),
        }
    }
    // A window often gets new pages and loses old ones at the same time.
    // NULL ranges can ride with a heap's ranges in one UpdateTileMappings
    // call; the driver ignores the heap offset for those ranges.
    if let Some(nulls) = groups.iter().position(|(heap, _)| heap.is_none())
        && let Some(mapped) = groups.iter().position(|(heap, _)| heap.is_some_and(|h| pool.heap(h).is_some()))
    {
        let (_, removed) = groups.remove(nulls);
        groups[mapped - usize::from(nulls < mapped)].1.extend(removed);
    }
    let mut out = Vec::new();
    for (heap, group) in groups {
        let heap = match heap {
            Some(h) => match pool.heap(h) {
                Some(heap) => Some(heap.as_ref().clone()),
                None => continue,
            },
            None => None,
        };
        out.push(TilePlan { texture: texture.clone(), heap, regions: group });
    }
    out
}

#[cfg(test)]
pub(crate) fn calls<H: AsRef<ID3D12Heap> + Clone>(texture: &ID3D12Resource, pool: &Pool<H>, regions: &[Region]) -> Vec<TileCall> {
    tile_plans(texture, pool, regions).into_iter().map(TilePlan::encode).collect()
}

/// `UpdateTileMappings` made by [`send_ordered`] (textures' and page-pool
/// buffers'): calls, microseconds, the longest batch's (taken by the
/// status line).
pub(crate) static TILE_CALLS: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Page-pool buffers' tiles looked at again as a streamed texture came or
/// went (`Core::pend_linear_under`): textures, tiles, microseconds, the
/// longest (taken by the status line).
pub(crate) static RECHECK: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// One step of sending a submission's lists in order ([`segments`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Segment {
    /// `ExecuteCommandLists` of `lists[from..to]`.
    Lists(usize, usize),
    /// The tile calls of entry `i` of the submission's calls.
    Tiles(usize),
}

/// How lists `from..to` of a submission are sent with the tile calls
/// `at[i]` (the place in the lists of the list that needs them, sorted or
/// not): every list before such a place goes to the queue first, then the
/// calls, then the list at the place and those after it. So a list runs
/// with the mappings of the calls made before its place and never with
/// those of a later list's, and the calls a list needs run before it.
pub(crate) fn segments(from: usize, to: usize, at: &[usize]) -> Vec<Segment> {
    let mut cuts: Vec<(usize, usize)> = at.iter().enumerate().filter(|&(_, &p)| (from..to).contains(&p)).map(|(i, &p)| (p, i)).collect();
    cuts.sort_unstable();
    let mut out = Vec::new();
    let mut sent = from;
    for (place, i) in cuts {
        if place > sent {
            out.push(Segment::Lists(sent, place));
            sent = place;
        }
        out.push(Segment::Tiles(i));
    }
    if to > sent {
        out.push(Segment::Lists(sent, to));
    }
    out
}

/// Sends `lists[from..to]` on `queue` (`send` makes one
/// `ExecuteCommandLists`), each entry of `tiles` (the place in `lists` of
/// the list that needs them, and its calls) made on the queue just before
/// that list ([`segments`]).
pub(crate) fn send_ordered(
    queue: &ID3D12CommandQueue,
    lists: &[Option<ID3D12CommandList>],
    from: usize,
    to: usize,
    tiles: &[(usize, Vec<TileCall>)],
    send: &mut dyn FnMut(&[Option<ID3D12CommandList>]),
) {
    if tiles.is_empty() {
        if from < to {
            send(&lists[from..to]);
        }
        return;
    }
    let at: Vec<usize> = tiles.iter().map(|t| t.0).collect();
    for segment in segments(from, to, &at) {
        match segment {
            Segment::Lists(a, b) => send(&lists[a..b]),
            Segment::Tiles(i) => {
                let _mapping = crate::timeline::span("queue: UpdateTileMappings");
                let started = std::time::Instant::now();
                for call in &tiles[i].1 {
                    call.make(queue);
                }
                let us = started.elapsed().as_micros() as u64;
                TILE_CALLS[0].fetch_add(tiles[i].1.len() as u64, Relaxed);
                TILE_CALLS[1].fetch_add(us, Relaxed);
                TILE_CALLS[2].fetch_max(us, Relaxed);
                STATS[4].fetch_add(tiles[i].1.len() as u64, Relaxed);
                crate::host::tiles_mapped_on(queue);
            }
        }
    }
}

/// Maps `regions` of `texture` on `queue` at once (tests). Returns the
/// calls made.
#[cfg(test)]
fn apply<H: AsRef<ID3D12Heap> + Clone>(queue: &ID3D12CommandQueue, texture: &ID3D12Resource, pool: &Pool<H>, regions: &[Region]) -> u64 {
    let calls = calls(texture, pool, regions);
    for call in &calls {
        call.make(queue);
    }
    calls.len() as u64
}

// -------------------------------------------------------------- the host's

/// A heap of the host's pool, with the placed writer for buffer tiles.
#[derive(Clone)]
pub(crate) struct Heap {
    pub(crate) writer: Option<ID3D12Resource>,
    raw: ID3D12Heap,
}

// SAFETY: a heap of the device, named only in device and queue calls, which
// any thread may make.
unsafe impl Send for Heap {}

impl AsRef<ID3D12Heap> for Heap {
    fn as_ref(&self) -> &ID3D12Heap {
        &self.raw
    }
}

static CORE: LazyLock<Mutex<Core<Heap>>> = LazyLock::new(|| Mutex::new(Core::new()));

/// Whether anything is mirrored yet (asked before [`CORE`]'s lock).
static ANY: AtomicBool = AtomicBool::new(false);

pub(crate) fn core() -> std::sync::MutexGuard<'static, Core<Heap>> {
    CORE.lock().unwrap_or_else(|e| e.into_inner())
}

/// Something is mirrored now (a page-pool buffer, `crate::pandora_pagebuf`): the
/// runtime's notices of views are looked at from now on.
pub(crate) fn mirrored_now() {
    ANY.store(true, Relaxed);
}

/// A heap of the textures' pool.
fn make_heap(device: &ID3D12Device) -> Option<Heap> {
    Some(Heap { writer: None, raw: make_heap_for(device, false)? })
}

/// A heap of the page-pool buffers' pool (`crate::pandora_pagebuf`): buffers only,
/// [`BUFFER_HEAP_TILES`] tiles.
pub(crate) fn make_buffer_heap(device: &ID3D12Device) -> Option<Heap> {
    let raw = make_heap_for(device, true)?;
    let writer = crate::pandora_pagebuf::make_writer(device, &raw)?;
    Some(Heap { writer: Some(writer), raw })
}

/// A heap for textures (not render targets; `HEAP_TILES` tiles) or for
/// buffers (`buffers`; `BUFFER_HEAP_TILES` tiles).
fn make_heap_for(device: &ID3D12Device, buffers: bool) -> Option<ID3D12Heap> {
    let desc = D3D12_HEAP_DESC {
        SizeInBytes: u64::from(if buffers { BUFFER_HEAP_TILES } else { HEAP_TILES }) * TILE,
        Properties: D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
        Alignment: 0,
        Flags: if buffers { D3D12_HEAP_FLAG_ALLOW_ONLY_BUFFERS } else { D3D12_HEAP_FLAG_ALLOW_ONLY_NON_RT_DS_TEXTURES },
    };
    let mut made: Option<ID3D12Heap> = None;
    // SAFETY: plain creation; the out pointer is ours.
    if let Err(e) = unsafe { device.CreateHeap(&raw const desc, &mut made) } {
        tracing::warn!(error = %e, "VICTORY_TILES: no heap for the page pool");
        return None;
    }
    #[cfg(feature = "diagnostics")]
    if let Some(heap) = &made {
        crate::procmem::pandora_owners::track(heap, crate::procmem::pandora_owners::GpuOwner::PageTiles, desc.SizeInBytes);
    }
    made
}

/// The page the title shows at `address` now, if a view of one section's
/// page holds all of its 64 KiB.
pub(crate) fn resolve(address: u64) -> Option<Page> {
    crate::inplace::physical_tile(usize::try_from(address).ok()?)
}

/// The runtime changed what `[at, at + len)` shows (a view mapped or gone).
pub(crate) fn remapped(at: u64, len: u64) {
    if !on() || !ANY.load(Relaxed) {
        return;
    }
    core().remapped(at, len, &resolve);
}

/// The runtime mapped `[at, at + len)` as a view of `section` from `offset`
/// on: the tiles there are looked at again, and pages that no other view
/// shows were mapped anew (whoever mapped them may give them other
/// contents: [`Core::fresh`]).
pub(crate) fn viewed(at: u64, len: u64, section: usize, offset: u64) {
    if !on() {
        return;
    }
    let pages: Vec<Page> = (0..len.div_ceil(TILE)).map(|k| (section, offset + k * TILE)).collect();
    let fresh = crate::inplace::shown_once(&pages);
    let mut core = core();
    if ANY.load(Relaxed) {
        core.remapped(at, len, &resolve);
    }
    for page in fresh {
        core.fresh(page);
    }
}

/// The pages under `[at, at + len)` (64 KiB each), as far as views show
/// them whole.
fn pages_under(at: usize, len: usize) -> Vec<Option<Page>> {
    let first = at as u64 & !(TILE - 1);
    let end = (at as u64).saturating_add(len as u64);
    (first..end)
        .step_by(TILE as usize)
        // (A page past the end of the address space is no page.)
        .map(|page| if page.checked_add(TILE).is_some_and(|e| e <= usize::MAX as u64) { resolve(page) } else { None })
        .collect()
}

/// Bytes `[at, at + len)` of title memory were written by a writer other
/// than DirectStorage's page lists (a file read, a copy of ours, a request
/// into an address): the pages there are not certain any more, and are
/// looked at again where pool tiles hold them.
pub(crate) fn written(at: usize, len: usize) {
    completed_write(at, len, false);
}

/// A completed page-list request used to mark a kernel write and then a
/// storage write on the same range. Resolve the physical pages once and
/// publish the final certainty with both version advances under one lock.
pub(crate) fn listed_write(at: usize, len: usize) {
    completed_write(at, len, true);
}

fn completed_write(at: usize, len: usize, listed: bool) {
    if !on() || len == 0 || len > 1 << 30 {
        return;
    }
    let pages = crate::inplace::written_pages(at, len);
    if pages.is_empty() {
        return;
    }
    let mut core = core();
    let mut touched = 0;
    for page in pages {
        if listed {
            touched += 2 * u64::from(core.note_write(page, true, 2));
        } else {
            touched += u64::from(core.written(page));
        }
    }
    if touched != 0 {
        STATS[11].fetch_add(touched, Relaxed);
    }
}

/// Whether DirectStorage requests into an address (not a list of pages)
/// make their pages certain (`VICTORY_TILES_TRUST_LINEAR=1`; off: their
/// pages are filled by the uploads, as the title may change such bytes on
/// the CPU after the request).
fn trust_linear() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_TILES_TRUST_LINEAR").is_some_and(|v| v == "1"))
}

/// DirectStorage put bytes `[at, at + len)` there, through a list of pages
/// (`listed`) or into an address: those pages' contents are certain
/// ([`Core::stream_written`]) and converted again where pool tiles hold
/// them. Call when the bytes are there, after the runtime's other notices.
pub fn stream_written(at: usize, len: usize, listed: bool) {
    // GPU-resolved descriptors: the filled textures there are due.
    crate::pandora_gpu_desc::noticed(at as u64, len as u64, 3);
    if !on() || len == 0 || len > 1 << 30 || (!listed && !trust_linear()) {
        return;
    }
    let pages = crate::inplace::written_pages(at, len);
    if pages.is_empty() {
        return;
    }
    let mut core = core();
    for page in pages {
        if core.stream_written(page) {
            STATS[11].fetch_add(1, Relaxed);
        }
    }
}

/// A signature of complete, published pages for the reserved texture. A
/// mapping or content update changes it before the next tile submission.
pub(crate) fn signature(at: usize, len: usize) -> Option<u64> {
    static ON: OnceLock<bool> = OnceLock::new();
    if len == 0 || len > 256 << 20
        || !*ON.get_or_init(|| on() && std::env::var_os("VICTORY_TILES_PAGE_CHECK").is_none_or(|v| v != "0"))
    {
        return None;
    }
    let pages: Option<Vec<Page>> = pages_under(at, len).into_iter().collect();
    core().signature(&pages?)
}

/// Whether the runtime's hooks for streamed textures are wanted
/// (`VICTORY_TILES=1`).
pub fn tiles_wanted() -> bool {
    on()
}

/// A read-back buffer of `bytes` on `device`, in the copy destination state.
#[cfg(feature = "diagnostics")]
pub(crate) fn readback(device: &ID3D12Device, bytes: u64) -> Option<ID3D12Resource> {
    buffer(device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, bytes.max(1))
}

/// The title's asset loader is done with the block `[at, at + len)` (its
/// writeback, `victory_hle::pandora_assethook`): the pages there are certain, as
/// after DirectStorage's page-list writes.
pub fn assets_published(at: usize, len: usize) {
    if !on() || len == 0 || len > 1 << 30 {
        return;
    }
    crate::pandora_engine_geo::asset_published(at, len);
    // GPU-resolved descriptors: the filled textures there are due.
    crate::pandora_gpu_desc::noticed(at as u64, len as u64, 2);
    STATS[37].fetch_add(1, Relaxed);
    let pages = crate::inplace::written_pages(at, len);
    if pages.is_empty() {
        return;
    }
    STATS[38].fetch_add(pages.len() as u64, Relaxed);
    let mut core = core();
    for page in pages {
        if core.stream_written(page) {
            STATS[11].fetch_add(1, Relaxed);
        }
    }
}

/// The section `section` is gone.
pub(crate) fn section_gone(section: usize) {
    if !on() {
        return;
    }
    core().section_gone(section);
}

/// The bytes of the pool's heaps, as of the last change.
static POOL_BYTES: AtomicU64 = AtomicU64::new(0);

/// The bytes of the pool's heaps (the card's memory the tiles hold).
pub(crate) fn pool_bytes() -> u64 {
    POOL_BYTES.load(Relaxed)
}

/// The pool changed by a look at page-pool buffers (`crate::pandora_pagebuf`): its
/// meters follow.
pub(crate) fn pool_changed(core: &Core<Heap>) {
    STATS[2].store(core.mapped - core.linear_mapped, Relaxed);
}

/// The submitting thread's budget a frame for reading pages and memory for
/// conversions (`VICTORY_TILES_BUDGET_KB`, 4096; `VICTORY_TILES_BUDGET_US`,
/// 1500): what is over it waits for a later frame, the textures keeping
/// what they show.
fn budget_limits() -> (u64, u64) {
    static LIMITS: OnceLock<(u64, u64)> = OnceLock::new();
    *LIMITS.get_or_init(|| {
        let read = |name: &str, default: u64| std::env::var(name).ok().and_then(|v| v.trim().parse().ok()).unwrap_or(default);
        (read("VICTORY_TILES_BUDGET_KB", 4096) << 10, read("VICTORY_TILES_BUDGET_US", 1500))
    })
}

/// This frame's spending: the frame, bytes and microseconds.
static BUDGET: Mutex<(u64, u64, u64)> = Mutex::new((u64::MAX, 0, 0));

/// Whether `bytes` more may be read for conversions this frame; counted
/// as spent if so.
pub(crate) fn budget_take(bytes: u64) -> bool {
    let (most_bytes, most_us) = budget_limits();
    let frame = crate::frame::current();
    let mut b = BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    if b.0 != frame {
        *b = (frame, 0, 0);
    }
    if b.1 + bytes > most_bytes || b.2 >= most_us {
        STATS[40].fetch_add(1, Relaxed);
        return false;
    }
    b.1 += bytes;
    true
}

/// Time spent reading for conversions, against this frame's budget.
pub(crate) fn budget_spent(spent: std::time::Duration) {
    let frame = crate::frame::current();
    let mut b = BUDGET.lock().unwrap_or_else(|e| e.into_inner());
    if b.0 == frame {
        b.2 += spent.as_micros() as u64;
    }
}

/// Longest tile mapping step since the last log line, in microseconds.
static WORST: AtomicU64 = AtomicU64::new(0);

/// A submission's tile work took `spent` on the submitting thread.
pub(crate) fn tile_work(spent: std::time::Duration) {
    WORST.fetch_max(spent.as_micros() as u64, Relaxed);
    #[cfg(feature = "diagnostics")]
    crate::copystat::submission_work(crate::copystat::SubmissionWork::TileMapping, spent);
}

/// The GPU pool now holds the published pages.
pub(crate) fn page_pool_sent(at: usize, bytes: usize) {
    #[cfg(feature = "diagnostics")]
    crate::copystat::copied_by_source(at, bytes, false);
    let _ = (at, bytes);
}

/// Reads `page` (64 KiB) into `dst` through our view of its section, by the
/// kernel (it fails, not faults, if the section went meanwhile).
fn read_page(page: Page, dst: &mut [u8]) -> bool {
    let Some(at) = crate::inplace::section_view(page.0, page.1, TILE as usize) else {
        return false;
    };
    crate::host::read_into(at as *const u8, dst)
}

/// A title texture's host copy made as a reserved texture over the title's
/// pages.
pub(crate) struct Streamed {
    id: u64,
    texture: ID3D12Resource,
    format: DXGI_FORMAT,
    base: u64,
    plan: Plan,
    /// The tiles of the levels not mirrored (heap, tile).
    private: Vec<(u32, u32)>,
    levels: u32,
    /// The first level the uploads of before fill: 0 until conversions
    /// give the levels before ([`Synced::old_from`]).
    old_from: AtomicU32,
    promoted: AtomicBool,
    /// A tile's mapping changed since the uploads of before last asked.
    remapped: AtomicBool,
    /// Pages read by the submission's steps, for its prelude.
    conversions: Mutex<Option<Conversions>>,
}

/// A texture's private mappings are queue work even if no list ever uses it.
/// N1334 released a streamed generation from a declined upload probe while
/// DIRECT was still processing those mappings. Keep the generation and its
/// pool tiles through the point signalled after its mapping calls.
struct InitialMappings {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    tail: u64,
    pending: VecDeque<(u64, Arc<Streamed>)>,
}

impl InitialMappings {
    fn new(device: &ID3D12Device, queue: &ID3D12CommandQueue) -> windows::core::Result<Self> {
        // SAFETY: the live device owns this queue and the new fence.
        let fence = unsafe { device.CreateFence(0, D3D12_FENCE_FLAG_NONE)? };
        Ok(Self { queue: queue.clone(), fence, tail: 0, pending: VecDeque::new() })
    }

    fn keep(&mut self, streamed: Arc<Streamed>) {
        self.tail += 1;
        self.pending.push_back((self.tail, streamed));
        // SAFETY: the owner serializes signals on this fence. The queue has
        // already accepted the UpdateTileMappings calls for this generation.
        if let Err(error) = unsafe { self.queue.Signal(&self.fence, self.tail) } {
            crate::host::fail(format_args!("initial texture mapping fence failed ({error})"));
        }
    }

    fn completed(&mut self) -> Vec<(u64, Arc<Streamed>)> {
        // SAFETY: a plain query of this queue's live fence.
        let done = unsafe { self.fence.GetCompletedValue() };
        if done == u64::MAX {
            return Vec::new();
        }
        let count = self.pending.iter().take_while(|(point, _)| *point <= done).count();
        self.pending.drain(..count).collect()
    }
}

static INITIAL_MAPPINGS: OnceLock<Mutex<InitialMappings>> = OnceLock::new();

pub(crate) fn reclaim_initial_mappings() {
    if let Some(mappings) = INITIAL_MAPPINGS.get() {
        let done = mappings.lock().unwrap_or_else(|e| e.into_inner()).completed();
        // Streamed::drop returns tiles under the pool lock.
        drop(done);
    }
}

// SAFETY: the texture is named only in device, queue and list calls, which
// any thread may make; the rest is plain data or behind locks.
unsafe impl Send for Streamed {}
// SAFETY: as above.
unsafe impl Sync for Streamed {}

/// What the card says of `texture`'s tiling ([`Tiling`]), the levels it
/// cuts into tiles of their own and its packed levels' tiles; `None` if it
/// says nothing usable.
fn tiling_of(device: &ID3D12Device, texture: &ID3D12Resource, mips: u32) -> Option<(Tiling, Vec<u32>, u32)> {
    let mut total = 0u32;
    let mut packed = D3D12_PACKED_MIP_INFO::default();
    let mut shape = D3D12_TILE_SHAPE::default();
    let mut count = mips;
    let mut subs = vec![D3D12_SUBRESOURCE_TILING::default(); mips as usize];
    // SAFETY: outputs of our own, `count` tilings of them.
    unsafe {
        device.GetResourceTiling(texture, Some(&mut total), Some(&mut packed), Some(&mut shape), Some(&mut count), 0, subs.as_mut_ptr());
    }
    let standard = u32::from(packed.NumStandardMips);
    if total == 0 || shape.DepthInTexels != 1 || standard > count || standard + u32::from(packed.NumPackedMips) != mips {
        return None;
    }
    let subs = &subs[..standard as usize];
    if subs.iter().any(|s| s.DepthInTiles != 1 || s.StartTileIndexInOverallResource == D3D12_PACKED_TILE) {
        return None;
    }
    let tiles_of: Vec<u32> = subs.iter().map(|s| s.WidthInTiles * u32::from(s.HeightInTiles)).collect();
    let tiling = Tiling {
        shape: [shape.WidthInTexels, shape.HeightInTexels],
        standard: subs.iter().map(|s| [s.WidthInTiles, u32::from(s.HeightInTiles)]).collect(),
    };
    let packed_tiles = if packed.NumPackedMips > 0 { packed.NumTilesForPackedMips } else { 0 };
    Some((tiling, tiles_of, packed_tiles))
}

impl Streamed {
    /// For `texture`, just made reserved like title texture at `base` of
    /// console layout `layout` (2D, one layer): its plan, tiles of its own
    /// for the levels not mirrored (mapped on `queue` now, before any list
    /// can use it), and its tiles noted to be mapped at the first
    /// submission that samples it.
    pub(crate) fn make(device: &ID3D12Device, queue: &ID3D12CommandQueue, texture: &ID3D12Resource, layout: &Layout, base: u64) -> Result<Arc<Self>, Fallback> {
        // This is the host's DIRECT queue. Its mapping timeline is separate
        // from list flights, since creation can run before a list is queued.
        let mappings = INITIAL_MAPPINGS.get_or_init(|| {
            let owner = InitialMappings::new(device, queue).unwrap_or_else(|error| {
                crate::host::fail(format_args!("could not create initial texture mapping fence ({error})"));
            });
            Mutex::new(owner)
        });
        reclaim_initial_mappings();
        Self::make_on(device, texture, layout, base, mappings)
    }

    fn make_on(device: &ID3D12Device, texture: &ID3D12Resource, layout: &Layout, base: u64, mappings: &Mutex<InitialMappings>) -> Result<Arc<Self>, Fallback> {
        if !base.is_multiple_of(TILE) {
            return Err(Fallback::Unaligned);
        }
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let mips = u32::from(desc.MipLevels);
        let (tiling, tiles_of, packed_tiles) = tiling_of(device, texture, mips).ok_or(Fallback::Refused)?;
        let plan = plan(layout, &tiling, desc.Width as u32, desc.Height)?;
        // The levels not mirrored: from the first not mirrored to the
        // card's first packed one, then the packed ones (the subresource
        // of the first packed level, as many tiles as the card says).
        let standard = tiling.standard.len() as u32;
        let mut wanted: Vec<(u32, u32)> = (plan.mirrored..standard).map(|mip| (mip, tiles_of[mip as usize])).collect();
        if packed_tiles > 0 {
            wanted.push((standard, packed_tiles));
        }
        let mut mappings = mappings.lock().unwrap_or_else(|e| e.into_inner());
        let mut core = core();
        let now = clock();
        let mut make = || make_heap(device);
        let (private, calls) = give_private(&mappings.queue, texture, &mut core.pool, now, &mut make, &wanted).ok_or(Fallback::Refused)?;
        STATS[4].fetch_add(calls, Relaxed);
        STATS[12].fetch_add(private.len() as u64, Relaxed);
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Relaxed);
        // Enable mapping callbacks before reading the initial pages. An
        // XMem edit after the snapshot must wait for this registration.
        ANY.store(true, Relaxed);
        core.add(id, base, desc.Format.0 as u32, &plan, &resolve);
        POOL_BYTES.store(core.pool.bytes().0, Relaxed);
        drop(core);
        STATS[0].fetch_add(1, Relaxed);
        STATS[1].fetch_add(1, Relaxed);
        if layout.desc.swizzle.xor() && plan.mirrored < mips {
            STATS[14].fetch_add(1, Relaxed);
        }
        let streamed = Arc::new(Streamed {
            id,
            texture: texture.clone(),
            format: desc.Format,
            base,
            plan,
            private,
            levels: mips,
            old_from: AtomicU32::new(0),
            promoted: AtomicBool::new(false),
            remapped: AtomicBool::new(false),
            conversions: Mutex::new(None),
        });
        if calls != 0 {
            mappings.keep(streamed.clone());
        }
        drop(mappings);
        // The conversion shader, made here (on the recording thread) and not
        // at the first submission that needs it.
        if converting() {
            let _ = converter();
        }
        Ok(streamed)
    }

    /// The first level the uploads of before read and fill: every level
    /// until conversions give the levels before (without conversions,
    /// always 0).
    pub(crate) fn upload_from(&self) -> u32 {
        self.old_from.load(Relaxed)
    }

    /// Levels in all.
    pub(crate) fn levels(&self) -> u32 {
        self.levels
    }

    /// Whether a newly mirrored range could let the staging cache shrink.
    pub(crate) fn take_promoted(&self) -> bool {
        self.promoted.swap(false, Relaxed)
    }

    /// At the submission of a list that samples the texture, once that
    /// list's steps have run and before its prelude is recorded: use the
    /// physical pages retained at the mapping hand-off. When pages
    /// are converted, the pages whose contents are certain read for the
    /// list's prelude, within the frame's budget ([`Core::sync`]). Returns
    /// the tile calls the list needs, made on the queue just before it is
    /// executed ([`send_ordered`]): the mappings change after every earlier
    /// list ran with the old ones. `first`: the first level the list's view
    /// shows; `staged_from`: the first level the list's uploads fill
    /// (`u32::MAX`: none).
    pub(crate) fn sync(&self, first: u32, staged_from: u32) -> Vec<TilePlan> {
        let Some(host) = crate::host::host() else {
            return Vec::new();
        };
        let started = std::time::Instant::now();
        let converting = converting();
        let mut held = self.conversions.lock().unwrap_or_else(|e| e.into_inner());
        let mut read = |page: Page, t: TileAt| {
            if !budget_take(TILE) {
                return Read::Later;
            }
            let reading = std::time::Instant::now();
            let c = held.get_or_insert_with(|| Conversions::new(&self.texture, self.format, &self.plan, true));
            let done = c.add_with(&host.device, t, page, &mut |dst| read_page(page, dst));
            budget_spent(reading.elapsed());
            if done {
                Read::Done
            } else {
                Read::Failed
            }
        };
        let filling = converting.then_some(Filling { read: &mut read, staged_from });
        let mut core = core();
        let mut make = || make_heap(&host.device);
        let synced = core.sync(self.id, first, clock(), &mut make, filling);
        let calls = if synced.updates.is_empty() {
            Vec::new()
        } else {
            STATS[3].fetch_add(synced.updates.len() as u64, Relaxed);
            tile_plans(&self.texture, &core.pool, &regions(&synced.updates, &self.plan.tiles))
        };
        STATS[2].store(core.mapped - core.linear_mapped, Relaxed);
        POOL_BYTES.store(core.pool.bytes().0, Relaxed);
        drop(core);
        drop(held);
        if !synced.updates.is_empty() {
            self.remapped.store(true, Relaxed);
        }
        if converting {
            let before = self.old_from.swap(synced.old_from, Relaxed);
            if synced.old_from > before {
                self.promoted.store(true, Relaxed);
                STATS[18].fetch_add(1, Relaxed);
            }
        }
        for c in &synced.converts {
            page_pool_sent((self.base + self.plan.tiles[c.tile as usize].offset) as usize, TILE as usize);
        }
        STATS[6].fetch_add(synced.converts.len() as u64, Relaxed);
        STATS[7].fetch_add(synced.skipped, Relaxed);
        STATS[8].fetch_add(synced.failed, Relaxed);
        STATS[10].fetch_add(synced.parked, Relaxed);
        STATS[13].fetch_add(synced.starved, Relaxed);
        STATS[16].fetch_add(synced.uncertain, Relaxed);
        STATS[17].fetch_add(synced.held, Relaxed);
        STATS[41].fetch_add(synced.deferred, Relaxed);
        STATS[5].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
        calls
    }

    /// Whether a tile's mapping changed since the last ask: the uploads of
    /// before upload again (their staging buffer holds the bytes; the new
    /// tiles may not).
    pub(crate) fn take_remapped(&self) -> bool {
        self.remapped.swap(false, Relaxed)
    }

    /// In the prelude of a list whose steps ran [`Streamed::sync`]: the
    /// pages they read, to be converted into the tiles; `None` if none.
    pub(crate) fn conversions(&self) -> Option<Conversions> {
        self.conversions.lock().unwrap_or_else(|e| e.into_inner()).take().filter(|c| !c.copies.is_empty())
    }
}

/// Tiles of `pool` for the levels not mirrored, `wanted` as (subresource,
/// tiles): those of the card's standard levels, then the packed levels' from
/// the first packed subresource; mapped on `queue`. The tiles taken (heap,
/// tile) and the calls made; `None`, nothing kept, if the pool had too few.
fn give_private<H: AsRef<ID3D12Heap> + Clone>(
    queue: &ID3D12CommandQueue,
    texture: &ID3D12Resource,
    pool: &mut Pool<H>,
    now: Clock,
    make: &mut dyn FnMut() -> Option<H>,
    wanted: &[(u32, u32)],
) -> Option<(Vec<(u32, u32)>, u64)> {
    let mut taken: Vec<Vec<(u32, u32)>> = Vec::with_capacity(wanted.len());
    for &(_, count) in wanted {
        let mut mine = Vec::with_capacity(count as usize);
        for _ in 0..count {
            let Some(place) = pool.take(now.done, make) else {
                for &(heap, tile) in taken.iter().flatten().chain(&mine) {
                    pool.give(now.stamp, heap, tile);
                }
                return None;
            };
            mine.push(place);
        }
        taken.push(mine);
    }
    let mut calls = 0;
    for (&(sub, count), mine) in wanted.iter().zip(&taken) {
        calls += map_private(queue, texture, pool, sub, count, mine);
    }
    Some((taken.into_iter().flatten().collect(), calls))
}

/// Maps the `count` tiles of subresource `sub` (from its first, in order)
/// onto the pool tiles `tiles`: one call per heap, the tiles of the other
/// heaps skipped. Returns the calls made.
fn map_private<H: AsRef<ID3D12Heap> + Clone>(queue: &ID3D12CommandQueue, texture: &ID3D12Resource, pool: &Pool<H>, sub: u32, count: u32, tiles: &[(u32, u32)]) -> u64 {
    if tiles.len() != count as usize || count == 0 {
        return 0;
    }
    // Runs of neighbouring tiles of one heap: (heap, first tile, tiles).
    let mut runs: Vec<(u32, u32, u32)> = Vec::new();
    for &(heap, tile) in tiles {
        match runs.last_mut() {
            Some(r) if r.0 == heap && r.1 + r.2 == tile => r.2 += 1,
            _ => runs.push((heap, tile, 1)),
        }
    }
    let mut heaps: Vec<u32> = runs.iter().map(|r| r.0).collect();
    heaps.sort_unstable();
    heaps.dedup();
    let at = D3D12_TILED_RESOURCE_COORDINATE { X: 0, Y: 0, Z: 0, Subresource: sub };
    let size = D3D12_TILE_REGION_SIZE { NumTiles: count, ..Default::default() };
    let mut calls = 0;
    for heap in heaps {
        let Some(h) = pool.heap(heap) else {
            continue;
        };
        let flags: Vec<D3D12_TILE_RANGE_FLAGS> =
            runs.iter().map(|r| if r.0 == heap { D3D12_TILE_RANGE_FLAG_NONE } else { D3D12_TILE_RANGE_FLAG_SKIP }).collect();
        let starts: Vec<u32> = runs.iter().map(|r| if r.0 == heap { r.1 } else { 0 }).collect();
        let counts: Vec<u32> = runs.iter().map(|r| r.2).collect();
        // SAFETY: a live reserved texture and a live heap of the pool; one
        // region of `count` tiles (the subresource's, or the packed levels'
        // from the first packed subresource on) and ranges whose counts add
        // up to it, in arrays that live through the call.
        unsafe {
            queue.UpdateTileMappings(
                texture,
                1,
                Some(&raw const at),
                Some(&raw const size),
                h.as_ref(),
                runs.len() as u32,
                Some(flags.as_ptr()),
                Some(starts.as_ptr()),
                Some(counts.as_ptr()),
                D3D12_TILE_MAPPING_FLAG_NONE,
            );
        }
        calls += 1;
    }
    calls
}

impl Drop for Streamed {
    fn drop(&mut self) {
        let mut core = core();
        let now = clock();
        core.remove(self.id, now);
        for &(heap, tile) in &self.private {
            core.pool.give(now.stamp, heap, tile);
        }
        STATS[2].store(core.mapped - core.linear_mapped, Relaxed);
        POOL_BYTES.store(core.pool.bytes().0, Relaxed);
        STATS[0].fetch_sub(1, Relaxed);
    }
}

// -------------------------------------------------------------- conversion

/// Root constants of the conversion shader (see [`SOURCE`]).
const CONSTANTS: usize = 20;

/// The conversion shader. One thread writes one 32-bit word of a tile laid
/// out linearly (rows of the block's width, its elements' bytes each): a
/// word of an element of 4 bytes or more, or the 4 or 2 elements of 1 or 2
/// bytes the word holds. Each element's place in the console block is the
/// parity of the coordinate bits the block's 16 address bits name
/// (`Layout::block_bits`: the XOR modes' patterns, or the one bit each of
/// the other modes takes), with the element's coordinates in its level.
/// Root SRV: the pages, then per tile its page's offset, its linear
/// tile's offset and its first element (x, y); root UAV: the linear tiles.
const SOURCE: &str = r#"
#define RS "RootConstants(num32BitConstants=20, b0), SRV(t0), UAV(u0)"
cbuffer P : register(b0) {
    uint n;          // element bytes: 1, 2, 4, 8, 16
    uint row_words;  // 32-bit words of a row of the linear tile
    uint params_at;  // byte offset of the tiles' parameters
    uint unused;
    uint4 bits[4];   // address bit i: x mask (low 16), y mask (high 16)
};
ByteAddressBuffer src : register(t0);
RWByteAddressBuffer out_buf : register(u0);

uint place(uint x, uint y) {
    uint a = 0u;
    [unroll]
    for (uint i = 0u; i < 16u; i++) {
        uint e = bits[i >> 2][i & 3u];
        uint m = (x & (e & 0xffffu)) ^ (y & (e >> 16));
        a |= (countbits(m) & 1u) << i;
    }
    return a;
}

[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= 16384u) return;
    uint4 p = src.Load4(params_at + 16u * id.z);
    uint row = id.x / row_words;
    uint col = id.x % row_words;
    uint v = 0u;
    if (n >= 4u) {
        uint per = n >> 2;
        uint a = place(p.z + col / per, p.w + row);
        v = src.Load(p.x + a + 4u * (col % per));
    } else {
        uint per = 4u / n;
        uint keep = n == 1u ? 0xffu : 0xffffu;
        [unroll]
        for (uint k = 0u; k < 4u; k++) {
            if (k < per) {
                uint a = place(p.z + col * per + k, p.w + row);
                uint w = src.Load(p.x + (a & ~3u));
                v |= ((w >> ((a & 3u) * 8u)) & keep) << (k * n * 8u);
            }
        }
    }
    out_buf.Store(p.y + id.x * 4u, v);
}
"#;

/// The shader's root signature and pipeline.
pub(crate) struct Converter {
    root: ID3D12RootSignature,
    pso: ID3D12PipelineState,
}

// SAFETY: immutable D3D12 objects, which are free-threaded.
unsafe impl Send for Converter {}
// SAFETY: as above.
unsafe impl Sync for Converter {}

/// Compiles [`SOURCE`] (`cs_5_1`, the root signature inside it) on `device`.
pub(crate) fn make_converter(device: &ID3D12Device) -> windows::core::Result<Converter> {
    use windows::Win32::Graphics::Direct3D::Fxc::D3DCompile;
    use windows::Win32::Graphics::Direct3D::ID3DBlob;
    let mut code: Option<ID3DBlob> = None;
    let mut errors: Option<ID3DBlob> = None;
    // SAFETY: the source and names live through the call; the out pointers
    // are ours.
    let compiled = unsafe {
        D3DCompile(
            SOURCE.as_ptr().cast(),
            SOURCE.len(),
            windows::core::s!("page to tile"),
            None,
            None,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
            0,
            0,
            &mut code,
            Some(&mut errors),
        )
    };
    if let Err(e) = compiled {
        if let Some(errors) = errors {
            // SAFETY: the blob's own bytes.
            let text = unsafe { std::slice::from_raw_parts(errors.GetBufferPointer().cast::<u8>(), errors.GetBufferSize()) };
            tracing::warn!("the page conversion shader: {}", String::from_utf8_lossy(text));
        }
        return Err(e);
    }
    let code = code.ok_or_else(windows::core::Error::empty)?;
    // SAFETY: the blob's own bytes; the root signature is inside the shader.
    unsafe {
        let bytes = std::slice::from_raw_parts(code.GetBufferPointer().cast::<u8>(), code.GetBufferSize());
        let root: ID3D12RootSignature = device.CreateRootSignature(0, bytes)?;
        let pso: ID3D12PipelineState = device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
            pRootSignature: std::mem::transmute_copy(&root),
            CS: D3D12_SHADER_BYTECODE { pShaderBytecode: bytes.as_ptr().cast(), BytecodeLength: bytes.len() },
            ..Default::default()
        })?;
        Ok(Converter { root, pso })
    }
}

/// The host's converter, made at the first ask; `None` (said once) if the
/// shader could not be made.
fn converter() -> Option<&'static Converter> {
    static MADE: OnceLock<Option<Converter>> = OnceLock::new();
    MADE.get_or_init(|| {
        let host = crate::host::host()?;
        make_converter(&host.device).map_err(|e| tracing::warn!(error = %e, "VICTORY_TILES: no page conversion shader; tiles keep no contents")).ok()
    })
    .as_ref()
}

/// Tiles one chunk holds.
const CHUNK_TILES: u32 = 32;

/// Upload memory for [`CHUNK_TILES`] pages and their parameters, and a
/// buffer shaders write for as many linear tiles.
struct Chunk {
    upload: ID3D12Resource,
    data: *mut u8,
    linear: ID3D12Resource,
    used: u32,
    pooled: bool,
}

// SAFETY: buffers of the device and the mapping of the upload one, which
// only the holder of the chunk writes.
unsafe impl Send for Chunk {}

/// Chunks no conversion holds.
static SPARE: Mutex<Vec<Chunk>> = Mutex::new(Vec::new());

/// Chunks kept spare at most.
const SPARE_MOST: usize = 24;

fn buffer(device: &ID3D12Device, kind: D3D12_HEAP_TYPE, flags: D3D12_RESOURCE_FLAGS, state: D3D12_RESOURCE_STATES, bytes: u64) -> Option<ID3D12Resource> {
    let heap = D3D12_HEAP_PROPERTIES { Type: kind, ..Default::default() };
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
    // SAFETY: plain buffer creation; the out pointer is ours.
    unsafe { device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, None, &mut out) }.ok()?;
    #[cfg(feature = "diagnostics")]
    if let Some(buffer) = &out {
        use crate::procmem::pandora_owners::{self as owners, GpuOwner};
        let owner = match kind {
            D3D12_HEAP_TYPE_UPLOAD => GpuOwner::TileUpload,
            D3D12_HEAP_TYPE_READBACK => GpuOwner::Readback,
            _ => GpuOwner::TileLinear,
        };
        owners::buffer(buffer, owner, bytes);
    }
    out
}

fn chunk(device: &ID3D12Device, pooled: bool) -> Option<Chunk> {
    if pooled && let Some(mut c) = SPARE.lock().unwrap_or_else(|e| e.into_inner()).pop() {
        c.used = 0;
        return Some(c);
    }
    let tiles = u64::from(CHUNK_TILES) * TILE;
    let upload = buffer(device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, tiles + 16 * u64::from(CHUNK_TILES))?;
    let linear = buffer(device, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON, tiles)?;
    let mut data = std::ptr::null_mut();
    // SAFETY: a CPU-visible buffer of our own, mapped for as long as it lives.
    unsafe { upload.Map(0, None, Some(&mut data)) }.ok()?;
    Some(Chunk { upload, data: data.cast(), linear, used: 0, pooled })
}

impl Drop for Chunk {
    fn drop(&mut self) {
        if !self.pooled {
            return;
        }
        let mut spare = SPARE.lock().unwrap_or_else(|e| e.into_inner());
        if spare.len() < SPARE_MOST {
            spare.push(Chunk {
                upload: self.upload.clone(),
                data: self.data,
                linear: self.linear.clone(),
                used: 0,
                pooled: true,
            });
        }
    }
}

/// `VICTORY_TILES_VERIFY=1` (diagnostics): of each texture's conversions in a
/// prelude, up to [`VERIFY_MOST`] tiles are read back from the texture once
/// the list has run and compared with the CPU's placing of the page's bytes
/// as they were read, and those bytes with the page's bytes then; every
/// mismatch is said (texture, format, mode, level, tile, page).
pub(crate) fn verify() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = on() && std::env::var_os("VICTORY_TILES_VERIFY").is_some_and(|v| v == "1");
        if on {
            tracing::info!("VICTORY_TILES_VERIFY: converted tiles are read back and compared with the CPU's");
        }
        on
    })
}

/// Tiles verified per [`Conversions`] at most.
const VERIFY_MOST: usize = 4;

/// A converted tile kept for [`verify`]: the tile, its page, and the bytes
/// the conversion read.
struct Check {
    tile: TileAt,
    page: Page,
    bytes: Vec<u8>,
}

/// Pages read for one texture's tiles, to be converted and copied into it
/// by a list; held by the list until it is reset (the chunks then go back).
pub(crate) struct Conversions {
    texture: ID3D12Resource,
    format: DXGI_FORMAT,
    constants: [u32; CONSTANTS],
    texels: [u32; 2],
    row_pitch: u32,
    sizes: Vec<[u32; 2]>,
    block: [u32; 2],
    side: u32,
    bits: [[u16; 3]; 16],
    element_bytes: u32,
    mode: u32,
    pooled: bool,
    chunks: Vec<Chunk>,
    /// Per tile: its chunk, its place in it, and the tile.
    copies: Vec<(usize, u32, TileAt)>,
    /// With [`verify`]: the tiles read back, and where to.
    checks: Vec<Check>,
    back: Option<ID3D12Resource>,
}

// SAFETY: as [`Chunk`]; the texture is named only in list calls.
unsafe impl Send for Conversions {}
// SAFETY: as above; nothing is changed through a shared reference.
unsafe impl Sync for Conversions {}

/// The linear tile (rows of `row_pitch` bytes) the CPU makes of a console
/// block `page` whose first element is (`x0`, `y0`) of its level: `w` x `h`
/// elements of it (the part inside the level), `n` bytes each, placed by
/// the block's address bits.
#[allow(clippy::too_many_arguments)]
fn cpu_tile(bits: &[[u16; 3]; 16], n: usize, x0: u32, y0: u32, w: u32, h: u32, page: &[u8], row_pitch: usize) -> Vec<u8> {
    let mut out = vec![0u8; row_pitch * h as usize];
    for y in 0..h {
        for x in 0..w {
            let at = victory_formats::texture::block_address(bits, x0 + x, y0 + y, 0) as usize;
            let to = y as usize * row_pitch + x as usize * n;
            out[to..to + n].copy_from_slice(&page[at..at + n]);
        }
    }
    out
}

impl Conversions {
    pub(crate) fn new(texture: &ID3D12Resource, format: DXGI_FORMAT, plan: &Plan, pooled: bool) -> Conversions {
        let n = plan.element_bytes;
        let row_pitch = plan.block[0] * n;
        let mut constants = [0u32; CONSTANTS];
        constants[0] = n;
        constants[1] = row_pitch / 4;
        constants[2] = CHUNK_TILES * TILE as u32;
        for (i, b) in plan.bits.iter().enumerate() {
            constants[4 + i] = u32::from(b[0]) | u32::from(b[1]) << 16;
        }
        Conversions {
            texture: texture.clone(),
            format,
            constants,
            texels: plan.texels,
            row_pitch,
            sizes: plan.sizes.clone(),
            block: plan.block,
            side: plan.side,
            bits: plan.bits,
            element_bytes: n,
            mode: plan.mode,
            pooled,
            chunks: Vec::new(),
            copies: Vec::new(),
            checks: Vec::new(),
            back: None,
        }
    }

    /// Adds tile `tile`, whose page holds `bytes` (64 KiB). False if no
    /// upload memory could be had.
    #[cfg(test)]
    pub(crate) fn add(&mut self, device: &ID3D12Device, bytes: &[u8], tile: TileAt) -> bool {
        if bytes.len() != TILE as usize {
            return false;
        }
        self.add_with(device, tile, (0, 0), &mut |dst| {
            dst.copy_from_slice(bytes);
            true
        })
    }

    /// Adds tile `tile`, whose page `page` `fill` puts into the 64 KiB it is
    /// given; nothing is added if it returns false (or no upload memory
    /// could be had).
    pub(crate) fn add_with(&mut self, device: &ID3D12Device, tile: TileAt, page: Page, fill: &mut dyn FnMut(&mut [u8]) -> bool) -> bool {
        if tile.mip as usize >= self.sizes.len() {
            return false;
        }
        if self.chunks.last().is_none_or(|c| c.used == CHUNK_TILES) {
            match chunk(device, self.pooled) {
                Some(c) => self.chunks.push(c),
                None => return false,
            }
        }
        let checking = verify() && self.checks.len() < VERIFY_MOST;
        if checking && self.back.is_none() {
            self.back = buffer(device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, VERIFY_MOST as u64 * TILE);
        }
        let index = self.chunks.len() - 1;
        let c = self.chunks.last_mut().expect("a chunk just made");
        let k = c.used;
        let at = u64::from(k) * TILE;
        // SAFETY: the chunk's mapping holds CHUNK_TILES pages, then 16 bytes
        // of parameters a tile; `k` is below CHUNK_TILES; nothing else
        // writes the chunk while its holder fills it.
        let dst = unsafe { std::slice::from_raw_parts_mut(c.data.add(at as usize), TILE as usize) };
        let kept = if checking && self.back.is_some() {
            let mut bytes = vec![0u8; TILE as usize];
            if !fill(&mut bytes) {
                return false;
            }
            dst.copy_from_slice(&bytes);
            Some(bytes)
        } else {
            if !fill(dst) {
                return false;
            }
            None
        };
        let params = [at as u32, at as u32, tile.x * self.block[0], tile.y * self.block[1]];
        // SAFETY: as above.
        unsafe {
            let p = c.data.add((u64::from(CHUNK_TILES) * TILE) as usize + 16 * k as usize).cast::<[u32; 4]>();
            p.write_unaligned(params);
        }
        c.used += 1;
        self.copies.push((index, k, tile));
        if let Some(bytes) = kept {
            self.checks.push(Check { tile, page, bytes });
        }
        true
    }

    /// Tiles added.
    #[cfg(test)]
    fn len(&self) -> usize {
        self.copies.len()
    }

    /// The part of tile `tile` inside its level, in texels (whole elements:
    /// a compressed level's last block reaches past its edge); `None` if the
    /// tile lies outside it.
    fn part(&self, tile: TileAt) -> Option<D3D12_BOX> {
        let [w, h] = self.sizes[tile.mip as usize];
        let (x, y) = (tile.x * self.texels[0], tile.y * self.texels[1]);
        if x >= w || y >= h {
            return None;
        }
        let side = self.side;
        Some(D3D12_BOX {
            left: 0,
            top: 0,
            front: 0,
            right: self.texels[0].min((w - x).next_multiple_of(side)),
            bottom: self.texels[1].min((h - y).next_multiple_of(side)),
            back: 1,
        })
    }

    fn footprint(&self, resource: &ID3D12Resource, offset: u64) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(resource) },
            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: offset,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        Format: self.format,
                        Width: self.texels[0],
                        Height: self.texels[1],
                        Depth: 1,
                        RowPitch: self.row_pitch,
                    },
                },
            },
        }
    }

    fn level(&self, mip: u32) -> D3D12_TEXTURE_COPY_LOCATION {
        D3D12_TEXTURE_COPY_LOCATION {
            // SAFETY: a borrowed pointer the location never releases.
            pResource: unsafe { std::mem::transmute_copy(&self.texture) },
            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: mip },
        }
    }

    /// Records the conversions and the copies into the texture on `list`
    /// (the texture in the copy destination state, as it is left; leaves the
    /// list's compute root signature and pipeline set to the converter's).
    pub(crate) fn record_with(&self, list: &ID3D12GraphicsCommandList, conv: &Converter) {
        use crate::host::transition;
        // SAFETY: an open list; live buffers and texture the caller keeps
        // until the list has run; the converter's own root signature.
        unsafe {
            for c in self.chunks.iter().filter(|c| c.used > 0) {
                crate::barstat::rb(list, &[transition(&c.linear, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                list.SetComputeRootSignature(&conv.root);
                list.SetPipelineState(&conv.pso);
                list.SetComputeRoot32BitConstants(0, CONSTANTS as u32, self.constants.as_ptr().cast(), 0);
                list.SetComputeRootShaderResourceView(1, c.upload.GetGPUVirtualAddress());
                list.SetComputeRootUnorderedAccessView(2, c.linear.GetGPUVirtualAddress());
                gpu_mark!(list, Ours, "page tile conversion");
                list.Dispatch(16384 / 64, 1, c.used);
                // Back to the common state, from which the copies take it.
                crate::barstat::rb(list, &[transition(&c.linear, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
            }
            for &(index, k, tile) in &self.copies {
                let Some(size) = self.part(tile) else {
                    continue;
                };
                let (x, y) = (tile.x * self.texels[0], tile.y * self.texels[1]);
                let from = self.footprint(&self.chunks[index].linear, u64::from(k) * TILE);
                gpu_mark!(list, Ours, "page tile upload");
                gpu_command!(list, Copy, CopyTextureRegion(&self.level(tile.mip), x, y, 0, &from, Some(&raw const size)));
            }
            // With `verify`: the tiles as the texture holds them now.
            if let Some(back) = self.back.as_ref().filter(|_| !self.checks.is_empty()) {
                crate::barstat::rb(list, &[transition(&self.texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                for (j, check) in self.checks.iter().enumerate() {
                    let Some(mut size) = self.part(check.tile) else {
                        continue;
                    };
                    let (x, y) = (check.tile.x * self.texels[0], check.tile.y * self.texels[1]);
                    size.left = x;
                    size.right += x;
                    size.top = y;
                    size.bottom += y;
                    gpu_mark!(list, Ours, "page tile readback");
                    gpu_command!(list, Copy, CopyTextureRegion(&self.footprint(back, j as u64 * TILE), 0, 0, 0, &self.level(check.tile.mip), Some(&raw const size)));
                }
                crate::barstat::rb(list, &[transition(&self.texture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
            }
        }
    }

    /// [`Conversions::record_with`] the host's converter; nothing if there
    /// is none.
    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList) {
        if let Some(conv) = converter() {
            self.record_with(list, conv);
        }
    }

    /// With [`verify`], once the list has run: each tile read back against
    /// the CPU's placing of the bytes the conversion read, and those bytes
    /// against the page now. Returns (tiles checked, tiles with other
    /// texels, pages changed since).
    fn verified(&self) -> (u64, u64, u64) {
        let Some(back) = self.back.as_ref().filter(|_| !self.checks.is_empty()) else {
            return (0, 0, 0);
        };
        let mut data = std::ptr::null_mut();
        // SAFETY: a read-back buffer of ours the list wrote, which has run.
        if unsafe { back.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
            return (0, 0, 0);
        }
        // SAFETY: the mapping holds VERIFY_MOST tiles.
        let card = unsafe { std::slice::from_raw_parts(data.cast_const().cast::<u8>(), VERIFY_MOST * TILE as usize) };
        let n = self.element_bytes as usize;
        let row = self.row_pitch as usize;
        let (mut checked, mut wrong, mut changed) = (0, 0, 0);
        for (j, check) in self.checks.iter().enumerate() {
            let Some(size) = self.part(check.tile) else {
                continue;
            };
            let w = (size.right / self.side).min(self.block[0]);
            let h = (size.bottom / self.side).min(self.block[1]);
            let (x0, y0) = (check.tile.x * self.block[0], check.tile.y * self.block[1]);
            let want = cpu_tile(&self.bits, n, x0, y0, w, h, &check.bytes, row);
            let got = &card[j * TILE as usize..][..want.len()];
            let differ = (0..h as usize)
                .flat_map(|y| (0..w as usize).map(move |x| y * row + x * n))
                .filter(|&at| got[at..at + n] != want[at..at + n])
                .count();
            let mut now = vec![0u8; TILE as usize];
            let since = if read_page(check.page, &mut now) {
                now.iter().zip(&check.bytes).filter(|(a, b)| a != b).count()
            } else {
                0
            };
            checked += 1;
            wrong += u64::from(differ > 0);
            changed += u64::from(since > 0);
            if differ > 0 || since > 0 {
                static SAID: AtomicU64 = AtomicU64::new(0);
                let said = SAID.fetch_add(1, Relaxed);
                if said < 64 || said.is_power_of_two() {
                    tracing::warn!(
                        format = self.format.0,
                        mode = self.mode,
                        element_bytes = n,
                        mip = check.tile.mip,
                        tile_x = check.tile.x,
                        tile_y = check.tile.y,
                        tile_offset = format_args!("{:#x}", check.tile.offset),
                        section = format_args!("{:#x}", check.page.0),
                        page_offset = format_args!("{:#x}", check.page.1),
                        elements_differ = differ,
                        of = w as usize * h as usize,
                        page_bytes_changed_since = since,
                        "VICTORY_TILES_VERIFY: a converted tile differs"
                    );
                }
            }
        }
        // SAFETY: mapped above.
        unsafe { back.Unmap(0, None) };
        (checked, wrong, changed)
    }
}

impl Drop for Conversions {
    fn drop(&mut self) {
        if self.checks.is_empty() {
            return;
        }
        let (checked, wrong, changed) = self.verified();
        STATS[20].fetch_add(checked, Relaxed);
        STATS[21].fetch_add(wrong, Relaxed);
        STATS[22].fetch_add(changed, Relaxed);
    }
}

/// Textures made the old way by what they are: (reason, console mode,
/// element bytes, block side, where the texture starts in a page (0: on a
/// 64 KiB boundary, 1: on 4 KiB, 2: elsewhere), log2 of its bytes, levels).
type Kind = (u8, u32, u32, u32, u8, u8, u32);

static KINDS: LazyLock<Mutex<HashMap<Kind, u64>>> = LazyLock::new(|| Mutex::new(HashMap::new()));

/// [`fell_back`], with what the texture is (for the distribution in the
/// log line).
pub(crate) fn fell_back_as(why: Fallback, layout: Option<&Layout>, start: u64, bytes: u64) {
    fell_back(why);
    let (mode, n, side, levels) = layout.map_or((u32::MAX, 0, 0, 0), |l| (l.desc.swizzle.0, l.desc.element_bytes, l.desc.block, l.desc.mips));
    let place = if start.is_multiple_of(TILE) {
        0
    } else if start.is_multiple_of(4 << 10) {
        1
    } else {
        2
    };
    let size = (64 - bytes.max(1).leading_zeros()) as u8;
    *KINDS.lock().unwrap_or_else(|e| e.into_inner()).entry((why as u8, mode, n, side, place, size, levels)).or_default() += 1;
}

/// The most frequent kinds of textures made the old way, for the log.
fn kinds_said(most: usize) -> String {
    let kinds = KINDS.lock().unwrap_or_else(|e| e.into_inner());
    let mut all: Vec<(&Kind, &u64)> = kinds.iter().collect();
    all.sort_unstable_by(|a, b| b.1.cmp(a.1));
    let places = ["64K", "4K", "other"];
    all.iter()
        .take(most)
        .map(|((why, mode, n, side, place, size, levels), count)| {
            let mode = if *mode == u32::MAX { "?".to_owned() } else { victory_formats::texture::Swizzle(*mode).name().to_owned() };
            format!(
                "{count} x [{}; {mode}; {n} B{}; start {}; <={} KiB; {levels} levels]",
                FALLBACKS.get(*why as usize).copied().unwrap_or("?"),
                if *side == 4 { " BC" } else { "" },
                places[*place as usize],
                (1u64 << *size) >> 10
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// For the log, with the texture queue's line: what is mirrored, mapped
/// and converted, since the line before.
pub(crate) fn status() {
    if !on() {
        return;
    }
    static BEFORE: [AtomicU64; 42] = [const { AtomicU64::new(0) }; 42];
    static LINES: AtomicU64 = AtomicU64::new(0);
    STATS[39].store(crate::frame::current(), Relaxed);
    let s: Vec<u64> = STATS.iter().map(|s| s.load(Relaxed)).collect();
    let d: Vec<u64> = s.iter().zip(&BEFORE).map(|(&now, before)| now - before.swap(now, Relaxed).min(now)).collect();
    let fallen: Vec<String> = FALLEN.iter().zip(FALLBACKS).map(|(n, why)| format!("{why} {}", n.load(Relaxed))).collect();
    let (heaps, used) = if ANY.load(Relaxed) { core().pool.bytes() } else { (0, 0) };
    tracing::info!(
        "streamed textures over the title's pages (VICTORY_TILES): {} alive ({} made); {} tiles mapped, pool {} MB ({} MB in use, \
         {} tiles of levels not mirrored); since the line before: {} mapping changes in {} UpdateTileMappings calls, {} us on the \
         submitting thread for the tiles, {} pages converted, {} conversions left out (held already), {} left for later (level \
         not shown), {} tiles left to the uploads (page not certain), {} kept without memory until the uploads fill them, {} \
         failed reads, {} tiles without a pool tile, {} textures whose uploads begin later now, {} pages written told; verified \
         {} tiles, {} differ, {} pages changed since; old way: {}; XOR textures whose small levels have no upload: {}",
        s[0],
        s[1],
        s[2],
        heaps >> 20,
        used >> 20,
        s[12],
        d[3],
        d[4],
        d[5],
        d[6],
        d[7],
        d[10],
        d[16],
        d[17],
        d[8],
        d[13],
        d[18],
        d[11],
        d[20],
        d[21],
        d[22],
        fallen.join(", "),
        s[14],
    );
    tracing::info!(frames = d[39], writebacks = d[37], pages = d[38],
        reads_deferred = d[40], conversions_deferred = d[41],
        longest_us = WORST.swap(0, Relaxed), "texture tile publication");
    // The distribution of what is made the old way, every tenth line.
    if LINES.fetch_add(1, Relaxed).is_multiple_of(10) {
        tracing::info!("VICTORY_TILES: textures made the old way, most frequent kinds first: {}", kinds_said(16));
    }
    crate::pandora_pagebuf::status(d[39].max(1) as f64);
}

#[cfg(test)]
mod tests {
    use super::*;
    use victory_formats::texture::{PipeConfig, Swizzle, Texture, TextureDesc};
    use windows::Win32::Foundation::{CloseHandle, HANDLE, WAIT_OBJECT_0};
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
    use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

    // ------------------------------------------------------------ no card

    fn layout(width: u32, height: u32, format: DXGI_FORMAT, swizzle: Swizzle, config: Option<PipeConfig>) -> Layout {
        let mips = 32 - width.max(height).leading_zeros();
        let t = Texture::new(&TextureDesc {
            dimension: Dimension::Tex2d,
            width,
            height,
            depth_or_array: 1,
            mips,
            format: format.0 as u32,
            samples: 1,
            swizzle,
        })
        .unwrap();
        let mut l = t.planes[0].layout.clone();
        if let Some(config) = config {
            l.configure_xor(config);
        }
        l
    }

    /// A card's tiling as the standard shapes say, with the levels of at
    /// least one tile on each side standard.
    fn standard_tiling(l: &Layout, width: u32, height: u32) -> Tiling {
        let d = &l.desc;
        let shape = [l.block[0] * d.block, l.block[1] * d.block];
        let mut standard = Vec::new();
        for mip in 0..d.mips {
            let (w, h) = ((width >> mip).max(1), (height >> mip).max(1));
            if w < shape[0] || h < shape[1] {
                break;
            }
            standard.push([w.div_ceil(shape[0]), h.div_ceil(shape[1])]);
        }
        Tiling { shape, standard }
    }

    /// A 64 KiB console block is one tile of the same texels for every
    /// element size; the mirrored levels are those before the console's
    /// tail and the card's packed ones, their blocks in row order.
    #[test]
    fn a_page_is_a_tile_of_the_same_texels() {
        for (format, texels) in [
            (DXGI_FORMAT_R8_UNORM, [256, 256]),
            (DXGI_FORMAT_R16_UNORM, [256, 128]),
            (DXGI_FORMAT_R8G8B8A8_UNORM, [128, 128]),
            (DXGI_FORMAT_R16G16B16A16_FLOAT, [128, 64]),
            (DXGI_FORMAT_BC1_UNORM, [512, 256]),
            (DXGI_FORMAT_R32G32B32A32_FLOAT, [64, 64]),
            (DXGI_FORMAT_BC7_UNORM, [256, 256]),
        ] {
            for swizzle in [Swizzle::SW_64KB_S, Swizzle::SW_64KB_D, Swizzle::SW_64KB_R_X] {
                let l = layout(2048, 1024, format, swizzle, Some(PipeConfig::Pipes32Packers8));
                let tiling = standard_tiling(&l, 2048, 1024);
                let p = plan(&l, &tiling, 2048, 1024).unwrap_or_else(|e| panic!("{format:?} {swizzle:?}: {e:?}"));
                assert_eq!(p.texels, texels, "{format:?}");
                assert_eq!(p.mirrored, (tiling.standard.len() as u32).min(l.first_tail_mip));
                // Mip 0: whole rows of tiles, each the block in row order.
                let [across, down] = [2048u32.div_ceil(texels[0]), 1024u32.div_ceil(texels[1])];
                let m0 = &l.mips[0];
                for t in p.tiles.iter().filter(|t| t.mip == 0) {
                    assert!(t.x < across && t.y < down);
                    assert_eq!(t.offset, m0.offset + (u64::from(t.y) * u64::from(m0.pitch / l.block[0]) + u64::from(t.x)) * TILE);
                }
                assert_eq!(p.tiles.iter().filter(|t| t.mip == 0).count() as u32, across * down);
            }
        }
    }

    /// What is made the old way, and why.
    #[test]
    fn what_falls_back_says_why() {
        let l = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_4KB_S, None);
        assert_eq!(fits(&l), Err(Fallback::Mode));
        let l = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::LINEAR, None);
        assert_eq!(fits(&l), Err(Fallback::Mode));
        let l = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S_X, None);
        assert_eq!(fits(&l), Err(Fallback::Unaligned));
        let l = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S, None);
        assert_eq!(fits(&l), Ok(()));
        let tiling = standard_tiling(&l, 512, 512);
        let wrong = Tiling { shape: [256, 64], ..tiling.clone() };
        assert_eq!(plan(&l, &wrong, 512, 512).err(), Some(Fallback::Shape));
        let none = Tiling { standard: Vec::new(), ..tiling.clone() };
        assert_eq!(plan(&l, &none, 512, 512).err(), Some(Fallback::Tail));
        let small = layout(64, 64, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S, None);
        assert_eq!(plan(&small, &standard_tiling(&small, 64, 64), 64, 64).err(), Some(Fallback::Tail));
        let p = plan(&l, &tiling, 512, 512).unwrap();
        // 4x4, 2x2, 1x1 tiles; mip 3 (64x64) is in the console's tail.
        assert_eq!((p.mirrored, p.tiles.len()), (3, 21));
        let before = FALLEN[Fallback::Shape as usize].load(Relaxed);
        fell_back(Fallback::Shape);
        assert!(FALLEN[Fallback::Shape as usize].load(Relaxed) > before);
    }

    /// A tile given back is given again only once the submissions that may
    /// still read it through an old mapping have finished on the card.
    #[test]
    fn the_pool_gives_tiles_again_once_their_readers_finished() {
        let mut pool: Pool<u32> = Pool::new();
        let mut heaps = 0u32;
        let mut make = || {
            heaps += 1;
            Some(heaps)
        };
        let a = pool.take(0, &mut make).unwrap();
        let b = pool.take(0, &mut make).unwrap();
        assert_eq!((a, b), ((0, 0), (0, 1)));
        // Given back while submissions up to 7 may read it.
        pool.give(7, 0, 0);
        assert_eq!(pool.take(6, &mut make), Some((0, 2)));
        assert_eq!(pool.take(7, &mut make), Some((0, 0)));
        // A heap full: another one.
        let mut pool: Pool<u32> = Pool::new();
        for _ in 0..HEAP_TILES {
            pool.take(0, &mut make).unwrap();
        }
        assert_eq!(pool.take(0, &mut make).map(|t| t.0), Some(1));
        assert_eq!(pool.bytes(), (2 * u64::from(HEAP_TILES) * TILE, (u64::from(HEAP_TILES) + 1) * TILE));
        // Heap 1's only tile back and its readers done, heap 0 with room:
        // heap 1 goes.
        pool.give(3, 1, 0);
        for t in 0..HEAP_TILES / 2 {
            pool.give(3, 0, t);
        }
        assert_eq!(pool.take(3, &mut make).map(|t| t.0), Some(0));
        assert_eq!(pool.bytes().0, u64::from(HEAP_TILES) * TILE);
        // No heap to be had: no tile.
        let mut never = || None;
        let mut pool: Pool<u32> = Pool::new();
        assert_eq!(pool.take(0, &mut never), None);
    }

    /// The title's views, as xmem keeps them, by 64 KiB page address.
    #[derive(Default)]
    struct Views(HashMap<u64, Page>);

    impl Views {
        /// `XMemMapPhysicalPages`: `pages` (section, page index) at `at`.
        fn map(&mut self, core: &mut Core<u32>, at: u64, pages: &[Page]) {
            for (k, &(s, i)) in pages.iter().enumerate() {
                self.0.insert((at >> 16) + k as u64, (s, i * TILE));
            }
            core.remapped(at, pages.len() as u64 * TILE, &self.resolve());
        }
        fn unmap(&mut self, core: &mut Core<u32>, at: u64, n: u64) {
            for k in 0..n {
                self.0.remove(&((at >> 16) + k));
            }
            core.remapped(at, n * TILE, &self.resolve());
        }
        /// `XMemMapPhysicalPagesScatter`: one page per address.
        fn scatter(&mut self, core: &mut Core<u32>, at: &[(u64, Page)]) {
            for &(a, (s, i)) in at {
                self.0.insert(a >> 16, (s, i * TILE));
                core.remapped(a, TILE, &self.resolve());
            }
        }
        /// `CopyPageMappingsBatchX`: `to` shows what `from` shows.
        fn copy(&mut self, core: &mut Core<u32>, to: u64, from: u64, n: u64) {
            for k in 0..n {
                match self.0.get(&((from >> 16) + k)).copied() {
                    Some(p) => self.0.insert((to >> 16) + k, p),
                    None => self.0.remove(&((to >> 16) + k)),
                };
            }
            core.remapped(to, n * TILE, &self.resolve());
        }
        fn resolve(&self) -> impl Fn(u64) -> Option<Page> + '_ {
            |at| self.0.get(&(at >> 16)).copied()
        }
    }

    fn heaps() -> impl FnMut() -> Option<u32> {
        let mut n = 0;
        move || {
            n += 1;
            Some(n)
        }
    }

    /// Mapping, remapping, unmapping, scattering and copying page mappings
    /// give the tile mappings the title's views say, as regions of
    /// neighbouring tiles; a page under two textures (or two tiles) is one
    /// pool tile, unless the formats differ.
    #[test]
    fn the_mirror_follows_the_titles_mappings() {
        const BASE: u64 = 0x5_0000_0000;
        let l = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S, None);
        let p = plan(&l, &standard_tiling(&l, 512, 512), 512, 512).unwrap();
        let at = |tile: usize| BASE + p.tiles[tile].offset;
        let mut core: Core<u32> = Core::new();
        let mut make = heaps();
        let mut views = Views::default();
        core.add(1, BASE, 28, &p, &views.resolve());
        // Nothing mapped: nothing to change.
        let s = core.sync(1, 0, Clock::default(), &mut make, None);
        assert!(s.updates.is_empty());
        // Mip 0's first row (tiles 0..4, one run of pages).
        views.map(&mut core, at(0), &[(7, 0), (7, 1), (7, 2), (7, 3)]);
        let s = core.sync(1, 0, Clock::default(), &mut make, None);
        assert_eq!(regions(&s.updates, &p.tiles), vec![Region { mip: 0, x: 0, y: 0, count: 4, to: Some((0, 0)) }]);
        assert_eq!(core.mapped, 4);
        // Tile 1 remapped to another page: a new pool tile.
        views.map(&mut core, at(1), &[(7, 10)]);
        let s = core.sync(1, 0, Clock::default(), &mut make, None);
        assert_eq!(regions(&s.updates, &p.tiles), vec![Region { mip: 0, x: 1, y: 0, count: 1, to: Some((0, 4)) }]);
        // The same pages again: nothing changes.
        views.map(&mut core, at(0), &[(7, 0)]);
        assert!(core.sync(1, 0, Clock::default(), &mut make, None).updates.is_empty());
        // Unmapped: no memory.
        views.unmap(&mut core, at(0), 2);
        let s = core.sync(1, 0, Clock::default(), &mut make, None);
        assert_eq!(regions(&s.updates, &p.tiles), vec![Region { mip: 0, x: 0, y: 0, count: 2, to: None }]);
        assert_eq!(core.mapped, 2);
        // Scattered pages: one in mip 0's second row, one in mip 1.
        views.scatter(&mut core, &[(at(5), (7, 20)), (at(16), (7, 21))]);
        let s = core.sync(1, 0, Clock::default(), &mut make, None);
        assert_eq!(
            regions(&s.updates, &p.tiles),
            // (The tiles given back are given again: no submission reads them.)
            vec![Region { mip: 0, x: 1, y: 1, count: 1, to: Some((0, 4)) }, Region { mip: 1, x: 0, y: 0, count: 1, to: Some((0, 0)) }]
        );
        // A page-mapping copy: tile 7 shows tile 3's page, the same pool tile.
        views.copy(&mut core, at(7), at(3), 1);
        let s = core.sync(1, 0, Clock::default(), &mut make, None);
        assert_eq!(s.updates.len(), 1);
        let (t3, t7) = (core.texes[&1].current[3], core.texes[&1].current[7]);
        assert!(t3.is_some() && t3 == t7);
        // Tile 3 unmapped: tile 7 keeps the pool tile.
        views.unmap(&mut core, at(3), 1);
        let s = core.sync(1, 0, Clock::default(), &mut make, None);
        assert_eq!(s.updates, vec![Update { tile: 3, to: None }]);
        assert_eq!(core.place_of(t7.unwrap()), Some((0, 3)));
        // A second texture over the same pages, same format: the same pool
        // tiles; another format: tiles of its own.
        core.add(2, BASE, 28, &p, &views.resolve());
        core.add(3, BASE, 71, &p, &views.resolve());
        core.sync(2, 0, Clock::default(), &mut make, None);
        core.sync(3, 0, Clock::default(), &mut make, None);
        assert_eq!(core.texes[&2].current[7], t7);
        assert!(core.texes[&3].current[7].is_some() && core.texes[&3].current[7] != t7);
        // The first texture gone: the shared pool tile stays.
        core.remove(1, Clock::default());
        assert_eq!(core.place_of(t7.unwrap()), Some((0, 3)));
        core.remove(2, Clock::default());
        assert_eq!(core.place_of(t7.unwrap()), None);
        core.remove(3, Clock::default());
        assert_eq!(core.mapped, 0);
        assert!(core.users.is_empty() && core.by_key.is_empty() && core.by_page.is_empty());
    }

    /// A fake read for [`Filling`]: says yes unless the page is in `refuse`,
    /// and notes what it read.
    struct Reader {
        refuse: Vec<Page>,
        read: Vec<(Page, TileAt)>,
    }

    impl Reader {
        fn new() -> Reader {
            Reader { refuse: Vec::new(), read: Vec::new() }
        }
        fn sync(&mut self, core: &mut Core<u32>, id: u64, first: u32, staged_from: u32, make: &mut dyn FnMut() -> Option<u32>) -> Synced {
            let (refuse, read) = (&self.refuse, &mut self.read);
            let mut f = |page: Page, t: TileAt| {
                if refuse.contains(&page) {
                    return Read::Failed;
                }
                read.push((page, t));
                Read::Done
            };
            core.sync(id, first, Clock::default(), make, Some(Filling { read: &mut f, staged_from }))
        }
    }

    fn tiles_of(s: &Synced) -> Vec<u32> {
        s.converts.iter().map(|c| c.tile).collect()
    }

    #[test]
    fn listed_write_matches_both_notices_for_shared_tiles() {
        const BASE: u64 = 0x6_0000_0000;
        let l = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S, None);
        let p = plan(&l, &standard_tiling(&l, 512, 512), 512, 512).unwrap();
        let run = |combined| {
            let mut core: Core<u32> = Core::new();
            let mut make = heaps();
            let mut views = Views::default();
            let mut reader = Reader::new();
            let page = (7, TILE);
            views.map(&mut core, BASE + p.tiles[0].offset, &[(7, 1)]);
            core.stream_written(page);
            for id in [1, 2] {
                core.add(id, BASE, 28, &p, &views.resolve());
                reader.sync(&mut core, id, 0, 0, &mut make);
            }
            let before = core.signature(&[page]).unwrap();
            if combined {
                assert!(core.note_write(page, true, 2));
            } else {
                assert!(core.written(page));
                assert!(core.stream_written(page));
            }
            let after = core.signature(&[page]).unwrap();
            assert_ne!(before, after);
            let first = reader.sync(&mut core, 2, 0, 0, &mut make);
            assert_eq!(tiles_of(&first), [0]);
            assert!(reader.sync(&mut core, 1, 0, 0, &mut make).converts.is_empty());
            (after, first.converts[0].written)
        };
        assert_eq!(run(true), run(false));
    }

    /// The buffers' pool keeps its heaps, which are added from outside (made
    /// off the pool's lock), and says how many tiles it has free.
    #[test]
    fn a_kept_pool_takes_heaps_from_outside_and_keeps_them() {
        let mut pool: Pool<u32> = Pool::kept(4);
        let mut never = || None;
        assert_eq!(pool.room(0), 0);
        assert_eq!(pool.take(0, &mut never), None);
        pool.add_heap(7);
        assert_eq!(pool.room(0), 4);
        let taken: Vec<_> = (0..4).map(|_| pool.take(0, &mut never).unwrap()).collect();
        assert_eq!(pool.room(0), 0);
        for &(h, t) in &taken {
            pool.give(5, h, t);
        }
        assert_eq!((pool.room(4), pool.cooling()), (0, 4));
        // Every tile back and cooled: the heap stays.
        assert_eq!(pool.room(5), 4);
        assert_eq!(pool.bytes().0, 4 * TILE);
    }

    #[test]
    fn a_streaming_window_maps_only_requested_legacy_pages() {
        const BASE: u64 = 0x7_0000_0000;
        let mut core: Core<u32> = Core::new();
        let mut views = Views::default();
        views.map(&mut core, BASE, &[(5, 0), (5, 1), (5, 2)]);
        core.add_linear(1, BASE, 3, false);
        assert!(core.pending_linear().is_empty());
        core.require_linear(1, 1..2);
        let sync = core.sync_linear(1, Clock::default(), &views.resolve(), &mut heaps(), &mut |_, _, _| Read::Done);
        assert_eq!(sync.synced.converts.iter().map(|c| c.tile).collect::<Vec<_>>(), vec![1]);
        assert!(!core.linear_required(1, BASE));
        assert!(core.linear_required(1, BASE + TILE));
        assert!(!core.linear_required(1, BASE + TILE * 2));
    }

    /// A page-pool buffer's tiles over pages a streamed texture's tiles
    /// show are the texture's: left without memory (nothing copied), and
    /// mapped (and copied) once the texture is gone.
    #[test]
    fn a_buffers_tiles_leave_the_textures_pages_alone() {
        const BASE: u64 = 0x7_0000_0000;
        let l = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S, None);
        let p = plan(&l, &standard_tiling(&l, 512, 512), 512, 512).unwrap();
        let mut core: Core<u32> = Core::new();
        let mut make = heaps();
        let mut views = Views::default();
        let window_tiles = 24u32;
        views.map(&mut core, BASE, &(0..u64::from(window_tiles)).map(|i| (5, i)).collect::<Vec<_>>());
        core.add_linear(1, BASE, window_tiles, true);
        let mut copied = 0;
        let mut sync = |core: &mut Core<u32>, views: &Views, copied: &mut u32| {
            let mut read = |_: Page, _: (u32, u32), _: u64| {
                *copied += 1;
                Read::Done
            };
            core.sync_linear(1, Clock::default(), &views.resolve(), &mut make, &mut read)
        };
        let s = sync(&mut core, &views, &mut copied);
        assert_eq!((s.textures, copied), (0, window_tiles));
        // A streamed texture over the first pages: the window's tiles there
        // are looked at again and left to it.
        core.add(2, BASE, 28, &p, &views.resolve());
        let under = p.tiles.iter().filter(|t| t.offset < u64::from(window_tiles) * TILE).count() as u64;
        assert_eq!(core.pending_linear(), vec![1]);
        let s = sync(&mut core, &views, &mut copied);
        assert_eq!(s.textures, under);
        assert!(s.synced.updates.iter().all(|u| u.to.is_none()));
        assert_eq!(core.linear_mapped, u64::from(window_tiles) - under);
        // The texture gone: mapped again, from new pool tiles.
        core.remove(2, Clock::default());
        copied = 0;
        let s = sync(&mut core, &views, &mut copied);
        assert_eq!((s.textures, u64::from(copied)), (0, under));
        assert_eq!(core.linear_mapped, u64::from(window_tiles));
    }

    /// Conversions of pages whose contents are certain (DirectStorage wrote
    /// them through their list): once per page and write, shared by the
    /// textures that show it, again after a write, left for later below the
    /// first level shown; a gone section's page is no longer the pool
    /// tile's.
    #[test]
    fn certain_pages_are_converted_once_per_write() {
        const BASE: u64 = 0x6_0000_0000;
        let l = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S, None);
        let p = plan(&l, &standard_tiling(&l, 512, 512), 512, 512).unwrap();
        let at = |tile: usize| BASE + p.tiles[tile].offset;
        let mut core: Core<u32> = Core::new();
        let mut make = heaps();
        let mut views = Views::default();
        let mut r = Reader::new();
        core.add(1, BASE, 28, &p, &views.resolve());
        core.add(2, BASE, 28, &p, &views.resolve());
        views.map(&mut core, at(0), &[(9, 0), (9, 1)]);
        views.map(&mut core, at(20), &[(9, 2)]);
        for i in 0..3 {
            core.stream_written((9, i * TILE));
        }
        // First level shown is 1: the mip 0 tiles wait, the mip 2 one goes.
        let s = r.sync(&mut core, 1, 1, 0, &mut make);
        assert_eq!(tiles_of(&s), vec![20]);
        assert_eq!((s.parked, s.old_from), (2, 3));
        // The other texture shows mip 0: its tiles go; tile 20 is held.
        let s = r.sync(&mut core, 2, 0, 0, &mut make);
        assert_eq!(tiles_of(&s), vec![0, 1]);
        assert_eq!((s.skipped, s.old_from), (1, 3));
        // The first texture now shows mip 0: held already.
        let s = r.sync(&mut core, 1, 0, 0, &mut make);
        assert!(s.converts.is_empty());
        assert_eq!(s.old_from, 3);
        // Page (9, 1) written again: converted once more, by whichever looks
        // first, from what DirectStorage put there.
        assert!(core.stream_written((9, TILE)));
        assert!(!core.stream_written((9, 77 * TILE)));
        let s = r.sync(&mut core, 1, 0, 0, &mut make);
        assert_eq!(tiles_of(&s), vec![1]);
        assert!(r.sync(&mut core, 2, 0, 0, &mut make).converts.is_empty());
        // The section is gone and a new one has its handle: the tile is
        // given a new pool tile, converted once DirectStorage writes it.
        let old = core.texes[&1].current[0];
        core.section_gone(9);
        assert!(core.texes[&1].sources.iter().all(Option::is_none));
        views.map(&mut core, at(0), &[(9, 0)]);
        core.stream_written((9, 0));
        let s = r.sync(&mut core, 1, 0, 0, &mut make);
        assert!(core.texes[&1].current[0].is_some() && core.texes[&1].current[0] != old);
        assert_eq!(tiles_of(&s), vec![0]);
    }

    /// A tile whose page's contents are not certain (written by something
    /// else, mapped anew, never written by DirectStorage) is never
    /// converted: its level is the uploads' (`old_from`), and while this
    /// submission's uploads do not fill it, it has no memory rather than
    /// what its pool tile held. A failed read is the same. Once
    /// DirectStorage writes the page, it is converted and the uploads begin
    /// later again.
    #[test]
    fn uncertain_pages_are_left_to_the_uploads() {
        const BASE: u64 = 0x6_0000_0000;
        let l = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S, None);
        let p = plan(&l, &standard_tiling(&l, 512, 512), 512, 512).unwrap();
        let at = |tile: usize| BASE + p.tiles[tile].offset;
        let mut core: Core<u32> = Core::new();
        let mut make = heaps();
        let mut views = Views::default();
        let mut r = Reader::new();
        core.add(1, BASE, 28, &p, &views.resolve());
        // Tile 16 (mip 1): a page DirectStorage never wrote; tile 20 (mip 2):
        // one it did.
        views.map(&mut core, at(16), &[(4, 0)]);
        views.map(&mut core, at(20), &[(4, 1)]);
        core.stream_written((4, TILE));
        // The uploads fill every level: tile 16 is mapped for them.
        let s = r.sync(&mut core, 1, 0, 0, &mut make);
        assert_eq!(tiles_of(&s), vec![20]);
        assert_eq!((s.uncertain, s.held, s.old_from), (1, 0, 1));
        assert!(core.texes[&1].current[16].is_some());
        // The uploads begin at mip 2 in this submission: tile 16 has no
        // memory, and is looked at again.
        views.map(&mut core, at(16), &[(4, 2)]);
        let s = r.sync(&mut core, 1, 0, 2, &mut make);
        assert_eq!((s.held, s.old_from), (1, 1));
        assert_eq!(core.texes[&1].current[16], None);
        assert!(core.texes[&1].pending.contains(&16));
        // DirectStorage writes it: converted, the uploads may begin at mip 3.
        core.stream_written((4, 2 * TILE));
        let s = r.sync(&mut core, 1, 0, 2, &mut make);
        assert_eq!(tiles_of(&s), vec![16]);
        assert_eq!((s.held, s.old_from), (0, 3));
        // Something else writes it: not certain; left to the uploads again
        // (no memory while they begin later).
        core.written((4, 2 * TILE));
        let s = r.sync(&mut core, 1, 0, 3, &mut make);
        assert_eq!((s.uncertain, s.held, s.old_from), (1, 1, 1));
        assert_eq!(core.texes[&1].current[16], None);
        // Written by DirectStorage, then unmapped everywhere and mapped anew
        // (fresh): not certain until DirectStorage writes it again.
        core.stream_written((4, 2 * TILE));
        let s = r.sync(&mut core, 1, 0, 3, &mut make);
        assert_eq!((tiles_of(&s), s.old_from), (vec![16], 3));
        core.fresh((4, 2 * TILE));
        let s = r.sync(&mut core, 1, 0, 3, &mut make);
        assert_eq!((s.held, s.old_from), (1, 1));
        // A read that fails: the same as not certain.
        core.stream_written((4, 2 * TILE));
        r.refuse.push((4, 2 * TILE));
        let s = r.sync(&mut core, 1, 0, 3, &mut make);
        assert_eq!((s.failed, s.held, s.old_from), (1, 1, 1));
        assert!(s.converts.is_empty());
        r.refuse.clear();
        let s = r.sync(&mut core, 1, 0, 3, &mut make);
        assert_eq!((tiles_of(&s), s.old_from), (vec![16], 3));
        // No pool tile is taken and left behind by the tiles kept without memory.
        let mapped: usize = core.slots.iter().flatten().count();
        assert_eq!(mapped as u64, core.mapped);
    }

    /// One page read in two modes (or formats, or XOR places) is two pool
    /// tiles: a conversion of the one is not the other's texels.
    #[test]
    fn a_page_read_in_another_mode_has_its_own_tile() {
        const BASE: u64 = 0x6_0000_0000;
        let s_mode = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S, None);
        let d_mode = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_D, None);
        let ps = plan(&s_mode, &standard_tiling(&s_mode, 512, 512), 512, 512).unwrap();
        let pd = plan(&d_mode, &standard_tiling(&d_mode, 512, 512), 512, 512).unwrap();
        let mut core: Core<u32> = Core::new();
        let mut make = heaps();
        let mut views = Views::default();
        let mut r = Reader::new();
        core.add(1, BASE, 28, &ps, &views.resolve());
        core.add(2, BASE, 28, &pd, &views.resolve());
        views.map(&mut core, BASE + ps.tiles[0].offset, &[(5, 0)]);
        core.stream_written((5, 0));
        assert_eq!(tiles_of(&r.sync(&mut core, 1, 0, 0, &mut make)), vec![0]);
        assert_eq!(tiles_of(&r.sync(&mut core, 2, 0, 0, &mut make)), vec![0]);
        assert_ne!(core.texes[&1].current[0], core.texes[&2].current[0]);
    }

    /// The page notes' signature: the same while nothing is told of the
    /// pages, another after a write, none while one is not certain.
    #[test]
    fn page_signatures_change_with_what_is_told() {
        let mut core: Core<u32> = Core::new();
        let pages = [(3usize, 0u64), (3, TILE)];
        assert_eq!(core.signature(&pages), None);
        core.stream_written(pages[0]);
        assert_eq!(core.signature(&pages), None);
        core.stream_written(pages[1]);
        let a = core.signature(&pages).unwrap();
        assert_eq!(core.signature(&pages), Some(a));
        core.stream_written(pages[1]);
        let b = core.signature(&pages).unwrap();
        assert_ne!(a, b);
        core.written(pages[0]);
        assert_eq!(core.signature(&pages), None);
        core.stream_written(pages[0]);
        assert!(core.signature(&pages).is_some_and(|c| c != b));
        core.fresh(pages[1]);
        assert_eq!(core.signature(&pages), None);
        core.stream_written(pages[1]);
        core.section_gone(3);
        assert_eq!(core.signature(&pages), None);
    }

    /// A submission's lists go to the queue so that each list's tile calls
    /// are made after every list before it and before it.
    #[test]
    fn tile_calls_go_between_the_lists() {
        use Segment::{Lists, Tiles};
        // Lists 0..5; calls for the lists at 2 and 4 (given out of order).
        assert_eq!(segments(0, 5, &[4, 2]), vec![Lists(0, 2), Tiles(1), Lists(2, 4), Tiles(0), Lists(4, 5)]);
        // Calls for the first list: before anything.
        assert_eq!(segments(0, 3, &[0]), vec![Tiles(0), Lists(0, 3)]);
        // Two calls for one list: both before it, in their order.
        assert_eq!(segments(0, 3, &[1, 1]), vec![Lists(0, 1), Tiles(0), Tiles(1), Lists(1, 3)]);
        // Only the calls of the lists sent now (a part of the submission).
        assert_eq!(segments(3, 6, &[1, 4, 7]), vec![Lists(3, 4), Tiles(1), Lists(4, 6)]);
        assert_eq!(segments(0, 2, &[]), vec![Lists(0, 2)]);
    }

    /// A conversion over the frame's budget: the tile keeps its mapping (the
    /// page it showed), counted, and is converted at a later look; one whose
    /// level this submission's uploads fill is mapped for them.
    #[test]
    fn a_conversion_over_the_budget_keeps_what_the_tile_shows() {
        const BASE: u64 = 0x6_0000_0000;
        let l = layout(512, 512, DXGI_FORMAT_R8G8B8A8_UNORM, Swizzle::SW_64KB_S, None);
        let p = plan(&l, &standard_tiling(&l, 512, 512), 512, 512).unwrap();
        let at = |tile: usize| BASE + p.tiles[tile].offset;
        let mut core: Core<u32> = Core::new();
        let mut make = heaps();
        let mut views = Views::default();
        core.add(1, BASE, 28, &p, &views.resolve());
        views.map(&mut core, at(0), &[(2, 0)]);
        core.stream_written((2, 0));
        let mut done = |_: Page, _: TileAt| Read::Done;
        let s = core.sync(1, 0, Clock::default(), &mut make, Some(Filling { read: &mut done, staged_from: 9 }));
        assert_eq!(s.converts.len(), 1);
        let before = core.texes[&1].current[0];
        // Remapped to a new page; the budget is spent.
        views.map(&mut core, at(0), &[(2, 1)]);
        core.stream_written((2, TILE));
        let mut later = |_: Page, _: TileAt| Read::Later;
        let s = core.sync(1, 0, Clock::default(), &mut make, Some(Filling { read: &mut later, staged_from: 9 }));
        assert_eq!((s.deferred, s.updates.len(), s.old_from), (1, 0, 3));
        assert_eq!(core.texes[&1].current[0], before);
        assert!(core.texes[&1].pending.contains(&0));
        // The next look converts it and maps it.
        let s = core.sync(1, 0, Clock::default(), &mut make, Some(Filling { read: &mut done, staged_from: 9 }));
        assert_eq!((s.converts.len(), s.updates.len()), (1, 1));
        // Over the budget where the uploads fill the level: mapped for them.
        views.map(&mut core, at(0), &[(2, 2)]);
        core.stream_written((2, 2 * TILE));
        let s = core.sync(1, 0, Clock::default(), &mut make, Some(Filling { read: &mut later, staged_from: 0 }));
        assert_eq!((s.deferred, s.updates.len(), s.old_from), (0, 1, 0));
    }

    /// Neighbours become one region only along a row, onto neighbouring
    /// tiles of one heap, or both onto none.
    #[test]
    fn regions_join_neighbours_of_one_heap() {
        let t = |mip, x, y| TileAt { mip, x, y, offset: 0 };
        let tiles = [t(0, 0, 0), t(0, 1, 0), t(0, 2, 0), t(0, 3, 0), t(0, 0, 1), t(0, 1, 1), t(1, 0, 0)];
        let u = |tile, to| Update { tile, to };
        let got = regions(
            &[u(6, None), u(0, Some((0, 7))), u(1, Some((0, 8))), u(2, Some((1, 9))), u(3, Some((1, 10))), u(4, None), u(5, None)],
            &tiles,
        );
        assert_eq!(
            got,
            vec![
                Region { mip: 0, x: 0, y: 0, count: 2, to: Some((0, 7)) },
                Region { mip: 0, x: 2, y: 0, count: 2, to: Some((1, 9)) },
                Region { mip: 0, x: 0, y: 1, count: 2, to: None },
                Region { mip: 1, x: 0, y: 0, count: 1, to: None },
            ]
        );
        // Not neighbours in the pool: apart.
        let got = regions(&[u(0, Some((0, 7))), u(1, Some((0, 9)))], &tiles);
        assert_eq!(got.len(), 2);
    }

    // ------------------------------------------------------------ on a card

    fn skip(why: &str) {
        eprintln!("SKIPPED {}: {why}", std::thread::current().name().unwrap_or("?"));
    }

    struct Rig {
        device: ID3D12Device,
        queue: ID3D12CommandQueue,
        allocator: ID3D12CommandAllocator,
        list: ID3D12GraphicsCommandList,
        fence: ID3D12Fence,
        event: HANDLE,
        submitted: u64,
        /// The debug layer's messages, if Windows has the layer.
        messages: Option<ID3D12InfoQueue>,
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
        /// The software adapter (the card with `VICTORY_TILES_TEST_CARD=1`).
        fn new() -> Option<Rig> {
            // SAFETY: plain object creation on a device of our own.
            unsafe {
                // The debug layer if Windows has it: a call that is not well
                // formed is named.
                // On the card only when asked (`VICTORY_TILES_TEST_CARD=1`,
                // as for `crate::tiles`' test) and with the debug layer; the
                // layer on the software adapter with
                // `VICTORY_TILES_TEST_DEBUG=1` (it is the process's: every
                // device made after it in this test binary has it).
                let card = std::env::var_os("VICTORY_TILES_TEST_CARD").is_some_and(|v| v == "1");
                let debug = card || std::env::var_os("VICTORY_TILES_TEST_DEBUG").is_some_and(|v| v == "1");
                let mut layer: Option<ID3D12Debug> = None;
                let layered = debug && D3D12GetDebugInterface(&mut layer).is_ok() && layer.is_some();
                layer.iter().for_each(|l| l.EnableDebugLayer());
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
                let messages = windows::core::Interface::cast::<ID3D12InfoQueue>(&device).ok();
                let mut options = D3D12_FEATURE_DATA_D3D12_OPTIONS::default();
                device.CheckFeatureSupport(D3D12_FEATURE_D3D12_OPTIONS, (&raw mut options).cast(), size_of_val(&options) as u32).ok()?;
                if options.TiledResourcesTier.0 < D3D12_TILED_RESOURCES_TIER_2.0 {
                    return None;
                }
                let queue: ID3D12CommandQueue =
                    device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default() }).ok()?;
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).ok()?;
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).ok()?;
                let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).ok()?;
                let event = CreateEventW(None, false, false, None).ok()?;
                Some(Rig { device, queue, allocator, list, fence, event, submitted: 0, messages })
            }
        }

        /// Prints what the debug layer said since the last call.
        fn said(&self) {
            let Some(queue) = self.messages.as_ref() else {
                return;
            };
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
                        eprintln!("D3D12 says (severity {}): {}", m.Severity.0, String::from_utf8_lossy(text).trim_end_matches('\0'));
                    }
                }
                queue.ClearStoredMessages();
            }
        }

        fn run(&mut self, record: impl FnOnce(&ID3D12GraphicsCommandList)) {
            record(&self.list);
            self.submitted += 1;
            // SAFETY: our list, queue and fence; the allocator is reset
            // only after the card finished.
            unsafe {
                let closed = self.list.Close();
                self.said();
                closed.unwrap();
                let run: ID3D12CommandList = windows::core::Interface::cast(&self.list).unwrap();
                self.queue.ExecuteCommandLists(&[Some(run)]);
                self.queue.Signal(&self.fence, self.submitted).unwrap();
                self.fence.SetEventOnCompletion(self.submitted, self.event).unwrap();
                assert_eq!(WaitForSingleObject(self.event, 60_000), WAIT_OBJECT_0, "the software adapter did not finish");
                let removed = self.device.GetDeviceRemovedReason();
                assert!(removed.is_ok(), "device lost: {removed:?}");
                self.allocator.Reset().unwrap();
                self.list.Reset(&self.allocator, None).unwrap();
            }
        }

        fn reserved(&self, width: u32, height: u32, format: DXGI_FORMAT) -> ID3D12Resource {
            let desc = D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
                Width: u64::from(width),
                Height: height,
                DepthOrArraySize: 1,
                MipLevels: (32 - width.max(height).leading_zeros()) as u16,
                Format: format,
                SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_64KB_UNDEFINED_SWIZZLE,
                ..Default::default()
            };
            let mut out: Option<ID3D12Resource> = None;
            // SAFETY: plain creation; the out pointer is ours.
            unsafe { self.device.CreateReservedResource(&desc, D3D12_RESOURCE_STATE_COPY_DEST, None, &mut out).unwrap() };
            out.unwrap()
        }
    }

    fn map(buffer: &ID3D12Resource) -> *mut u8 {
        let mut data = std::ptr::null_mut();
        // SAFETY: a CPU-visible buffer of our own.
        unsafe { buffer.Map(0, None, Some(&mut data)).unwrap() };
        data.cast()
    }

    fn noise(len: u64, seed: u64) -> Vec<u8> {
        let mut s = 0x9E37_79B9_7F4A_7C15u64 ^ seed;
        (0..len)
            .map(|_| {
                s ^= s << 13;
                s ^= s >> 7;
                s ^= s << 17;
                (s >> 24) as u8
            })
            .collect()
    }

    const FORMATS: [DXGI_FORMAT; 7] = [
        DXGI_FORMAT_R8_UNORM,
        DXGI_FORMAT_R16_UNORM,
        DXGI_FORMAT_R8G8B8A8_UNORM,
        DXGI_FORMAT_R16G16B16A16_UNORM,
        DXGI_FORMAT_BC1_UNORM,
        DXGI_FORMAT_R32G32B32A32_UINT,
        DXGI_FORMAT_BC7_UNORM,
    ];

    /// The card's tiles of each element size are the console's blocks, on
    /// the software adapter (the RTX 5090 answered the same: tests/tiling_probe.rs).
    #[test]
    fn the_cards_tiles_are_the_consoles_blocks() {
        let Some(rig) = Rig::new() else {
            skip("no software adapter with tiled resources");
            return;
        };
        for format in FORMATS {
            for swizzle in [Swizzle::SW_64KB_S, Swizzle::SW_64KB_R_X] {
                let (w, h) = (2048, 1024);
                let texture = rig.reserved(w, h, format);
                let mips = 32 - w.max(h).leading_zeros();
                let (tiling, tiles_of, _) = tiling_of(&rig.device, &texture, mips).expect("a tiling");
                let l = layout(w, h, format, swizzle, Some(PipeConfig::Pipes32Packers8));
                let p = plan(&l, &tiling, w, h).unwrap_or_else(|e| panic!("{format:?} {swizzle:?}: {e:?} ({tiling:?})"));
                let mirrored: u32 = tiles_of[..p.mirrored as usize].iter().sum();
                assert_eq!(p.tiles.len() as u32, mirrored, "{format:?}");
            }
        }
    }

    /// The order of the tile calls against the lists, on the software
    /// adapter: a texture's tile maps page A; the first list copies the tile
    /// out, the second list needs it remapped to page B and copies it out
    /// too. Sent with `send_ordered`, the first list reads A and the second
    /// B. (Made at once, before both lists, as round 2 of the integration
    /// did, the first list reads B too: what the order prevents.)
    #[test]
    fn a_later_lists_tile_calls_wait_for_the_earlier_list() {
        let Some(mut rig) = Rig::new() else {
            skip("no software adapter with tiled resources");
            return;
        };
        let format = DXGI_FORMAT_R8G8B8A8_UNORM;
        let texture = rig.reserved(128, 128, format);
        let mut pool: Pool<Heap> = Pool::new();
        let device = rig.device.clone();
        let mut make = move || make_heap(&device);
        let a = pool.take(0, &mut make).unwrap();
        let b = pool.take(0, &mut make).unwrap();
        let region = |to| [Region { mip: 0, x: 0, y: 0, count: 1, to: Some(to) }];
        // Pages A and B: a tile of 128x128 texels of one value each.
        let row = 128 * 4;
        let up = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, 2 * TILE).unwrap();
        // SAFETY: the upload buffer holds two tiles.
        unsafe {
            let data = map(&up);
            std::ptr::write_bytes(data, 0xAA, TILE as usize);
            std::ptr::write_bytes(data.add(TILE as usize), 0xBB, TILE as usize);
        }
        let footprint = |offset: u64| D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
            Offset: offset,
            Footprint: D3D12_SUBRESOURCE_FOOTPRINT { Format: format, Width: 128, Height: 128, Depth: 1, RowPitch: row },
        };
        let location = |resource: &ID3D12Resource, placed: Option<u64>| match placed {
            Some(offset) => D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: footprint(offset) },
            },
            None => D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            },
        };
        for (to, offset) in [(a, 0), (b, TILE)] {
            apply(&rig.queue, &texture, &pool, &region(to));
            rig.run(|list| {
                // SAFETY: an open list; live resources.
                unsafe { list.CopyTextureRegion(&location(&texture, None), 0, 0, 0, &location(&up, Some(offset)), None) };
            });
        }
        // Two lists that copy the tile out, each into a buffer of its own.
        let back = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, 4 * TILE).unwrap();
        let device = rig.device.clone();
        let record = |offset: u64| -> (ID3D12CommandAllocator, ID3D12GraphicsCommandList) {
            // SAFETY: plain creation and recording on our device.
            unsafe {
                let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
                let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
                crate::barstat::rb(&list, &[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                list.CopyTextureRegion(&location(&back, Some(offset)), 0, 0, 0, &location(&texture, None), None);
                crate::barstat::rb(&list, &[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]);
                list.Close().unwrap();
                (allocator, list)
            }
        };
        let read_back = |rig: &mut Rig, ordered: bool, first: u64, second: u64| -> (u8, u8) {
            apply(&rig.queue, &texture, &pool, &region(a));
            let (_a1, l1) = record(first);
            let (_a2, l2) = record(second);
            let lists: Vec<Option<ID3D12CommandList>> =
                vec![Some(windows::core::Interface::cast(&l1).unwrap()), Some(windows::core::Interface::cast(&l2).unwrap())];
            let tiles = vec![(1usize, calls(&texture, &pool, &region(b)))];
            let queue = rig.queue.clone();
            if ordered {
                send_ordered(&queue, &lists, 0, 2, &tiles, &mut |lists| {
                    // SAFETY: closed lists of ours.
                    unsafe { queue.ExecuteCommandLists(lists) };
                });
            } else {
                for call in &tiles[0].1 {
                    call.make(&queue);
                }
                // SAFETY: closed lists of ours.
                unsafe { queue.ExecuteCommandLists(&lists) };
            }
            rig.run(|_| {});
            // SAFETY: the read-back buffer holds four tiles the lists wrote.
            let data = unsafe { std::slice::from_raw_parts(map(&back).cast_const(), 4 * TILE as usize) };
            (data[first as usize], data[second as usize])
        };
        assert_eq!(read_back(&mut rig, true, 0, TILE), (0xAA, 0xBB), "in order: the first list reads A, the second B");
        assert_eq!(read_back(&mut rig, false, 2 * TILE, 3 * TILE), (0xBB, 0xBB), "all calls first: the first list reads B");
    }

    #[test]
    fn initial_mappings_retain_the_streamed_generation_without_a_list() {
        let Some(rig) = Rig::new() else {
            skip("no software adapter with tiled resources");
            return;
        };
        let (w, h, format) = (600, 520, DXGI_FORMAT_R8G8B8A8_UNORM);
        let texture = rig.reserved(w, h, format);
        let layout = layout(w, h, format, Swizzle::SW_64KB_S, None);
        let mappings = Mutex::new(InitialMappings::new(&rig.device, &rig.queue).unwrap());
        // SAFETY: the CPU controls the gate. DIRECT cannot complete the
        // mappings until the producer has let go of its last reference.
        let gate: ID3D12Fence = unsafe {
            if let Some(messages) = &rig.messages {
                messages.ClearStoredMessages();
            }
            let gate = rig.device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            rig.queue.Wait(&gate, 1).unwrap();
            gate
        };
        let streamed = Streamed::make_on(&rig.device, &texture, &layout, TILE, &mappings);
        let weak = streamed.as_ref().ok().map(Arc::downgrade);
        drop(streamed);
        drop(texture);
        let mut mappings = mappings.into_inner().unwrap_or_else(|e| e.into_inner());
        let early = mappings.completed();
        // SAFETY: signal and wait on the two live fences. The rig owns the event.
        unsafe {
            gate.Signal(1).unwrap();
            mappings.fence.SetEventOnCompletion(mappings.tail, rig.event).unwrap();
            assert_eq!(WaitForSingleObject(rig.event, 5_000), WAIT_OBJECT_0);
        }
        let weak = weak.expect("streamed resource created");
        assert_eq!(mappings.tail, 1);
        assert!(early.is_empty());
        assert!(weak.upgrade().is_some());
        let completed = mappings.completed();
        assert_eq!(completed.len(), 1);
        assert!(!completed[0].1.private.is_empty());
        drop(completed);
        assert!(weak.upgrade().is_none());
        if let Some(messages) = &rig.messages {
            // SAFETY: plain query on the live D3D12 info queue.
            let count = unsafe { messages.GetNumStoredMessages() };
            rig.said();
            assert_eq!(count, 0, "initial mappings reported D3D12 validation messages");
        }
    }

    /// The levels not mirrored get tiles of their own (from two heaps here)
    /// and hold what is copied into them, on the software adapter.
    #[test]
    fn private_tiles_hold_the_levels_not_mirrored() {
        let Some(mut rig) = Rig::new() else {
            skip("no software adapter with tiled resources");
            return;
        };
        let (w, h, format) = (600u32, 520u32, DXGI_FORMAT_R8G8B8A8_UNORM);
        let texture = rig.reserved(w, h, format);
        let mips = 32 - w.max(h).leading_zeros();
        let (tiling, tiles_of, packed_tiles) = tiling_of(&rig.device, &texture, mips).unwrap();
        // As if the console's tail began at mip 1: mips 1.. are not mirrored.
        let standard = tiling.standard.len() as u32;
        let mut wanted: Vec<(u32, u32)> = (1..standard).map(|mip| (mip, tiles_of[mip as usize])).collect();
        if packed_tiles > 0 {
            wanted.push((standard, packed_tiles));
        }
        let mut pool: Pool<Heap> = Pool::new();
        // The first heap all but 3 tiles full: the tiles come from two heaps.
        let device = rig.device.clone();
        let mut make = move || make_heap(&device);
        for _ in 0..HEAP_TILES - 3 {
            pool.take(0, &mut make).unwrap();
        }
        let (tiles, calls) = give_private(&rig.queue, &texture, &mut pool, Clock::default(), &mut make, &wanted).unwrap();
        assert_eq!(tiles.len() as u32, wanted.iter().map(|w| w.1).sum::<u32>());
        assert!(calls >= 2, "{calls}");
        // Upload a pattern into mips 1.. and read it back.
        // SAFETY: a live texture.
        let desc = unsafe { texture.GetDesc() };
        let count = mips - 1;
        let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
        let mut rows = vec![0u32; count as usize];
        let mut total = 0u64;
        // SAFETY: outputs for `count` subresources.
        unsafe { rig.device.GetCopyableFootprints(&desc, 1, count, 0, Some(footprints.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&mut total)) };
        let up = buffer(&rig.device, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_GENERIC_READ, total).unwrap();
        let back = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, total).unwrap();
        let pattern = noise(total, 5);
        // SAFETY: the upload buffer holds `total` bytes.
        unsafe { std::ptr::copy_nonoverlapping(pattern.as_ptr(), map(&up), total as usize) };
        let at = |resource: &ID3D12Resource, sub: Option<u32>, f: &D3D12_PLACED_SUBRESOURCE_FOOTPRINT| match sub {
            Some(i) => D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: a borrowed pointer the location never releases.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i },
            },
            None => D3D12_TEXTURE_COPY_LOCATION {
                // SAFETY: as above.
                pResource: unsafe { std::mem::transmute_copy(resource) },
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *f },
            },
        };
        rig.run(|list| {
            // SAFETY: an open list; live resources.
            unsafe {
                for (i, f) in footprints.iter().enumerate() {
                    list.CopyTextureRegion(&at(&texture, Some(1 + i as u32), f), 0, 0, 0, &at(&up, None, f), None);
                }
                crate::barstat::rb(list, &[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                for (i, f) in footprints.iter().enumerate() {
                    list.CopyTextureRegion(&at(&back, None, f), 0, 0, 0, &at(&texture, Some(1 + i as u32), f), None);
                }
            }
        });
        // SAFETY: the read-back buffer holds `total` bytes.
        let card = unsafe { std::slice::from_raw_parts(map(&back).cast_const(), total as usize) };
        for (i, f) in footprints.iter().enumerate() {
            let row = (w >> (i + 1)).max(1) as usize * 4;
            for y in 0..rows[i] as usize {
                let o = f.Offset as usize + y * f.Footprint.RowPitch as usize;
                assert_eq!(&card[o..o + row], &pattern[o..o + row], "mip {} row {y}", i + 1);
            }
        }
    }

    /// One case of the conversion test.
    struct Case {
        width: u32,
        height: u32,
        format: DXGI_FORMAT,
        swizzle: Swizzle,
    }

    /// The tiled bytes of `case`, its layout and its plan on `rig`'s card,
    /// and the CPU's detile of each mirrored level (rows of the level's own
    /// bytes).
    fn prepared(rig: &Rig, case: &Case) -> (Vec<u8>, Layout, Plan, Vec<Vec<u8>>, ID3D12Resource) {
        let l = layout(case.width, case.height, case.format, case.swizzle, Some(PipeConfig::Pipes32Packers8));
        let texture = rig.reserved(case.width, case.height, case.format);
        let (tiling, ..) = tiling_of(&rig.device, &texture, l.desc.mips).unwrap();
        let p = plan(&l, &tiling, case.width, case.height).unwrap();
        let tiled = noise(l.size, u64::from(case.width) * 7 + case.format.0 as u64 + u64::from(case.swizzle.0) * 131);
        let n = l.desc.element_bytes as usize;
        let detiled = (0..p.mirrored)
            .map(|mip| {
                let m = &l.mips[mip as usize];
                let pitch = m.width as usize * n;
                let mut linear = vec![0u8; pitch * m.height as usize];
                let whole = linear.len();
                l.detile(&tiled, mip, 0, &mut linear, pitch, whole).unwrap();
                linear
            })
            .collect();
        (tiled, l, p, detiled, texture)
    }

    /// The conversion shader moves a console block's elements where the
    /// CPU's detile puts them, byte for byte, for the 64 KiB modes with and
    /// without XOR and every element size, on the software adapter.
    #[test]
    fn the_card_converts_pages_as_the_cpu_detiles() {
        let Some(mut rig) = Rig::new() else {
            skip("no software adapter with tiled resources");
            return;
        };
        let conv = make_converter(&rig.device).expect("the conversion shader compiles");
        let mut cases = Vec::new();
        for swizzle in [Swizzle::SW_64KB_R_X, Swizzle::SW_64KB_S_X, Swizzle::SW_64KB_D_X, Swizzle::SW_64KB_S, Swizzle::SW_64KB_D] {
            for format in FORMATS {
                cases.push(Case { width: 600, height: 520, format, swizzle });
            }
        }
        let mut differs = Vec::new();
        for case in &cases {
            let (tiled, l, p, detiled, texture) = prepared(&rig, case);
            let mut c = Conversions::new(&texture, case.format, &p, false);
            for t in &p.tiles {
                assert!(c.add(&rig.device, &tiled[t.offset as usize..][..TILE as usize], *t));
            }
            assert_eq!(c.len(), p.tiles.len());
            // The linear tiles, read back.
            let bytes = c.chunks.len() as u64 * u64::from(CHUNK_TILES) * TILE;
            let back = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, bytes).unwrap();
            rig.run(|list| {
                // SAFETY: an open list; the buffers outlive the run.
                unsafe {
                    for (i, chunk) in c.chunks.iter().enumerate() {
                        crate::barstat::rb(list, &[crate::host::transition(&chunk.linear, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_UNORDERED_ACCESS)]);
                        list.SetComputeRootSignature(&conv.root);
                        list.SetPipelineState(&conv.pso);
                        list.SetComputeRoot32BitConstants(0, CONSTANTS as u32, c.constants.as_ptr().cast(), 0);
                        list.SetComputeRootShaderResourceView(1, chunk.upload.GetGPUVirtualAddress());
                        list.SetComputeRootUnorderedAccessView(2, chunk.linear.GetGPUVirtualAddress());
                        list.Dispatch(256, 1, chunk.used);
                        crate::barstat::rb(list, &[crate::host::transition(&chunk.linear, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
                        list.CopyBufferRegion(&back, i as u64 * u64::from(CHUNK_TILES) * TILE, &chunk.linear, 0, u64::from(CHUNK_TILES) * TILE);
                    }
                }
            });
            let read = map(&back);
            // SAFETY: the read-back buffer holds `bytes` bytes the list wrote.
            let card = unsafe { std::slice::from_raw_parts(read.cast_const(), bytes as usize) };
            let n = l.desc.element_bytes as usize;
            let [bw, bh] = p.block;
            let mut same = true;
            for (index, k, t) in &c.copies {
                let tile = &card[(*index as u64 * u64::from(CHUNK_TILES) * TILE + u64::from(*k) * TILE) as usize..][..TILE as usize];
                let m = &l.mips[t.mip as usize];
                let level = &detiled[t.mip as usize];
                let (x0, y0) = (t.x * bw, t.y * bh);
                // The verifier's CPU placing (`cpu_tile`) too.
                let (wt, ht) = (bw.min(m.width - x0), bh.min(m.height - y0));
                let cpu = cpu_tile(&p.bits, n, x0, y0, wt, ht, &tiled[t.offset as usize..][..TILE as usize], bw as usize * n);
                for y in 0..ht {
                    let w = wt as usize * n;
                    let from = &tile[y as usize * bw as usize * n..][..w];
                    let want = &level[((y0 + y) as usize * m.width as usize + x0 as usize) * n..][..w];
                    let placed = &cpu[y as usize * bw as usize * n..][..w];
                    if from != want || placed != want {
                        same = false;
                    }
                }
            }
            if !same {
                differs.push(format!("{:?} {:?}", case.swizzle, case.format));
            }
        }
        assert!(differs.is_empty(), "the card's conversion differs from the CPU's detile: {differs:?}");
    }

    /// The whole way on the software adapter: a reserved texture whose tiles
    /// the mirror maps onto pool tiles as the title's views say (a page
    /// shown twice, a tile unmapped), the pages converted and copied into
    /// its tiles; read back, each level holds the CPU's detile where a page
    /// is mapped, the aliased tile its page's texels, zeros where none is.
    #[test]
    fn mapped_pages_land_in_their_tiles() {
        let Some(mut rig) = Rig::new() else {
            skip("no software adapter with tiled resources");
            return;
        };
        let conv = make_converter(&rig.device).expect("the conversion shader compiles");
        for case in [
            Case { width: 600, height: 520, format: DXGI_FORMAT_R8G8B8A8_UNORM, swizzle: Swizzle::SW_64KB_R_X },
            Case { width: 1100, height: 700, format: DXGI_FORMAT_BC1_UNORM, swizzle: Swizzle::SW_64KB_S },
        ] {
            const BASE: u64 = 0x7_0000_0000;
            let (tiled, l, p, detiled, texture) = prepared(&rig, &case);
            let mut core: Core<Heap> = Core::new();
            let device = rig.device.clone();
            let mut make = move || make_heap(&device);
            let mut views = Views::default();
            // Each block's page is its own (section 1, at the block's
            // offset); tile 1 left unmapped, and the last tile of mip 0 shows
            // tile 0's page.
            for (i, t) in p.tiles.iter().enumerate() {
                if i != 1 {
                    views.0.insert((BASE + t.offset) >> 16, (1, t.offset));
                }
            }
            let last0 = p.tiles.iter().rposition(|t| t.mip == 0).unwrap();
            views.0.insert((BASE + p.tiles[last0].offset) >> 16, (1, p.tiles[0].offset));
            core.add(1, BASE, case.format.0 as u32, &p, &views.resolve());
            // DirectStorage wrote every page.
            for t in &p.tiles {
                core.stream_written((1, t.offset));
            }
            let mut c = Conversions::new(&texture, case.format, &p, false);
            let reader = rig.device.clone();
            let mut read = |page: Page, t: TileAt| {
                if c.add(&reader, &tiled[page.1 as usize..][..TILE as usize], t) { Read::Done } else { Read::Failed }
            };
            let s = core.sync(1, 0, Clock::default(), &mut make, Some(Filling { read: &mut read, staged_from: u32::MAX }));
            let calls = apply(&rig.queue, &texture, &core.pool, &regions(&s.updates, &p.tiles));
            assert!(calls >= 1);
            // A conversion per pool tile: the alias shares tile 0's unless the
            // XOR mode places them apart.
            let mut distinct: Vec<u32> = core.texes[&1].current.iter().flatten().copied().collect();
            distinct.sort_unstable();
            distinct.dedup();
            assert_eq!(s.converts.len(), distinct.len());
            if p.mask == [0, 0] {
                assert_eq!(distinct.len(), p.tiles.len() - 2, "{:?}", case.swizzle);
            }
            assert_eq!(c.len(), s.converts.len());
            // What the console would show: the title's bytes with tile 1's
            // block unmapped (zeros) and the last block of mip 0 tile 0's.
            let mut shown = tiled.clone();
            shown[p.tiles[1].offset as usize..][..TILE as usize].fill(0);
            let first: Vec<u8> = tiled[p.tiles[0].offset as usize..][..TILE as usize].to_vec();
            shown[p.tiles[last0].offset as usize..][..TILE as usize].copy_from_slice(&first);
            let n = l.desc.element_bytes as usize;
            let expected: Vec<Vec<u8>> = (0..p.mirrored)
                .map(|mip| {
                    let m = &l.mips[mip as usize];
                    let pitch = m.width as usize * n;
                    let mut linear = vec![0u8; pitch * m.height as usize];
                    let whole = linear.len();
                    l.detile(&shown, mip, 0, &mut linear, pitch, whole).unwrap();
                    linear
                })
                .collect();
            let _ = &detiled;
            // Read every mirrored level back.
            // SAFETY: a live texture.
            let desc = unsafe { texture.GetDesc() };
            let count = p.mirrored;
            let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count as usize];
            let mut rows = vec![0u32; count as usize];
            let mut total = 0u64;
            // SAFETY: outputs for `count` subresources.
            unsafe { rig.device.GetCopyableFootprints(&desc, 0, count, 0, Some(footprints.as_mut_ptr()), Some(rows.as_mut_ptr()), None, Some(&mut total)) };
            let back = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, total).unwrap();
            rig.run(|list| {
                c.record_with(list, &conv);
                // SAFETY: an open list; live resources.
                unsafe {
                    crate::barstat::rb(list, &[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    for (i, f) in footprints.iter().enumerate() {
                        let from = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&texture),
                            Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: i as u32 },
                        };
                        let to = D3D12_TEXTURE_COPY_LOCATION {
                            pResource: std::mem::transmute_copy(&back),
                            Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                            Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: *f },
                        };
                        list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                    }
                }
            });
            let read = map(&back);
            // SAFETY: the read-back buffer holds `total` bytes.
            let card = unsafe { std::slice::from_raw_parts(read.cast_const(), total as usize) };
            let mut wrong = 0usize;
            for mip in 0..p.mirrored {
                let m = &l.mips[mip as usize];
                let f = footprints[mip as usize];
                let row = m.width as usize * n;
                for y in 0..m.height as usize {
                    let got = &card[f.Offset as usize + y * f.Footprint.RowPitch as usize..][..row];
                    if got != &expected[mip as usize][y * row..][..row] {
                        wrong += 1;
                    }
                }
            }
            assert_eq!(wrong, 0, "{:?} {:?}: rows differ", case.swizzle, case.format);
            // Another texture of the format, of other dimensions, whose tile
            // (1, 0) of level 0 maps tile 0's pool tile: it shows the same
            // texels (a page under two textures is one tile).
            let [tw, th] = p.texels;
            let other = rig.reserved(2 * tw, 2 * th, case.format);
            let slot = core.texes[&1].current[0].unwrap();
            let to = core.place_of(slot);
            assert!(apply(&rig.queue, &other, &core.pool, &[Region { mip: 0, x: 1, y: 0, count: 1, to }]) == 1);
            // SAFETY: a live texture.
            let desc = unsafe { other.GetDesc() };
            let mut f = D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default();
            let (mut rows_of, mut total) = (0u32, 0u64);
            // SAFETY: outputs for one subresource.
            unsafe { rig.device.GetCopyableFootprints(&desc, 0, 1, 0, Some(&mut f), Some(&mut rows_of), None, Some(&mut total)) };
            let back = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, total).unwrap();
            rig.run(|list| {
                // SAFETY: an open list; live resources.
                unsafe {
                    crate::barstat::rb(list, &[crate::host::transition(&other, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
                    let from = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&other),
                        Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
                    };
                    let to = D3D12_TEXTURE_COPY_LOCATION {
                        pResource: std::mem::transmute_copy(&back),
                        Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                        Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { PlacedFootprint: f },
                    };
                    list.CopyTextureRegion(&to, 0, 0, 0, &from, None);
                }
            });
            // SAFETY: the read-back buffer holds `total` bytes.
            let card = unsafe { std::slice::from_raw_parts(map(&back).cast_const(), total as usize) };
            let [bw, bh] = p.block;
            let m0 = &l.mips[0];
            let row = bw as usize * n;
            for y in 0..bh as usize {
                let got = &card[f.Offset as usize + y * f.Footprint.RowPitch as usize + row..][..row];
                let want = &expected[0][y * m0.width as usize * n..][..row];
                assert_eq!(got, want, "{:?} {:?}: the other texture's row {y}", case.swizzle, case.format);
            }
            // The verifier (`VICTORY_TILES_VERIFY`): tiles read back from the
            // texture agree with the CPU's placing of their pages; a tile
            // whose bytes are not what was converted is found.
            let mut v = Conversions::new(&texture, case.format, &p, false);
            v.back = buffer(&rig.device, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_FLAG_NONE, D3D12_RESOURCE_STATE_COPY_DEST, VERIFY_MOST as u64 * TILE);
            for &i in &[0usize, 2] {
                let t = p.tiles[i];
                let bytes = tiled[t.offset as usize..][..TILE as usize].to_vec();
                assert!(v.add(&rig.device, &bytes, t));
            }
            // (Kept by hand, whether `VICTORY_TILES_VERIFY` kept them or not.)
            v.checks.clear();
            for &i in &[0usize, 2] {
                let t = p.tiles[i];
                let bytes = tiled[t.offset as usize..][..TILE as usize].to_vec();
                v.checks.push(Check { tile: t, page: (usize::MAX, 0), bytes });
            }
            rig.run(|list| {
                // (The texture was left in the copy source state above.)
                // SAFETY: an open list and a live texture.
                unsafe { crate::barstat::rb(list, &[crate::host::transition(&texture, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COPY_DEST)]) };
                v.record_with(list, &conv);
            });
            assert_eq!(v.verified(), (2, 0, 0), "{:?} {:?}", case.swizzle, case.format);
            v.checks[1].bytes[64] ^= 0xff;
            assert_eq!(v.verified(), (2, 1, 0), "{:?} {:?}", case.swizzle, case.format);
            v.checks.clear();
            drop(core);
        }
    }
}
