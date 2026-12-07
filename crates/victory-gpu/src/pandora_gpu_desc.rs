//! Descriptors resolved on the GPU (`VICTORY_GPU_DESCRIPTORS=1`; not part of
//! `VICTORY_NATIVE` yet).
//!
//! On the console a root table argument is the GPU address of the title's
//! descriptor records and the shader reads them from memory. The records the
//! title copies are ours: every view record is written by the D3D12.X view
//! methods ([`crate::descriptor`]: a tag, the view's index and generation in
//! bytes 0..12 of a 32-byte slot), and the title only copies whole slots,
//! through the API or as bytes (the transient table builders, `memcpy`). So
//! the record itself can carry the host's answer: at creation the host makes
//! the view once in the bound shader-visible heap, at an index of its own,
//! and writes that index into the record's free bytes; every copy carries it.
//!
//! Record bytes 12..32 ([`victory_shader::emit::RECORD_INDEX`] and on): the
//! host's bindless index (0: the null view); the bias, the bytes from the
//! host view's first byte to the title view's (a constant buffer, and a view
//! of placed buffer memory of any kind, is the host's one view of the whole
//! native window it lies in: no view per buffer view); the low dword of a
//! buffer view's title address; its last byte (accesses past it read
//! zeros, as past the end of the console's view); and its stride word, with
//! the address's high bits.
//!
//! The translated shaders read the records themselves (root SRV
//! `SLOT_DESCRIPTORS` over the GPU backing of the title's view heap
//! ([`crate::pandora_shared_native`]) and
//! index `ResourceDescriptorHeap` with what they find. A table bind on the
//! CPU is then the root constant it already was: the table's byte offset in
//! the heap. Nothing is translated, published, copied or walked per draw.
//!
//! A view keeps its index for as long as a record of the title's names it:
//! a sweep of the title's view heaps tells ([`live`]), and the index is
//! given back after the scan grace period and pending submissions. An
//! engine texture's publisher and each live slot share ownership of its
//! image generation. Other views retain their backing. A texture the title fills gets its
//! host copy from the queue that fills it ([`Filled`]), when
//! its memory is mapped. A live view keeps its last complete copy across
//! mapping changes. Until the first fill it shows a neutral stand-in. Sampler
//! tables keep the host sampler heap at the title's indices, written when
//! the title writes them.
//!
//! Resource states. The CPU no longer knows which draw reads which texture,
//! so textures *rest* in a state shaders may use ([`rest_state`]): shader
//! resource for all stages; depth read and shader resource for depth;
//! unordered access for textures shaders may write (no legacy state admits
//! both reads and writes; a sampled read in that state is what the console
//! does). Render targets and depth enter their write state when bound (the
//! draw path, as before) and leave it at the title's pass boundaries: a
//! change of targets (`crate::draw::State::set_targets`) and the end of every
//! list (`HostList::rest_textures`), so each list starts from rest. The
//! title's own transition barriers still move textures in between
//! (`crate::list` `host_barrier`), and its waits still emit the global
//! barriers. A texture whose view is made or remade is brought to rest by
//! the next list once ([`settle`]). TR copies keep their own model
//! (`crate::tr`: COMMON, activation by the title's aliasing barriers): a
//! transient texture is read through the resource it was written through,
//! and the title's own barrier activates each one before it writes it, as
//! on the console. (Builds 11 to 31 also had every viewed TR texture over a
//! written one's pages take over from it at each pass end, 1,700 times a
//! frame and 10 ms of the submitting thread: N232 without it shows the same
//! picture; the 128-pixel tiles it was made for were the depth twins'.)

use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering::{Acquire, Relaxed, Release, SeqCst}};
use std::sync::{Arc, RwLock};

use windows::Win32::Graphics::Direct3D12::{D3D12_SHADER_RESOURCE_VIEW_DESC, ID3D12Resource};
use windows::core::Interface;

use crate::descriptor::{View, host::{BufferWindow, HostHeap}};
use crate::object::This;
use crate::resource::HostTexture;

mod live;
#[cfg(feature = "diagnostics")]
mod owners;

/// Frames a view's index stays made after its resource is released, or
/// after a whole pass of the sweep found no record naming it ([`live`]):
/// lists recorded before may still run.
const RETIRE_FRAMES: u64 = 4;
/// A constant buffer's span view covers this much from a window start;
/// windows start every half of it, so a buffer of up to half lies in one.
const WINDOW: u64 = 256 << 20;

/// Frames after a record of a view is written through the API for which its
/// texture is kept up to date whatever shaders read ([`Filled::wanted`]): a
/// view just written is about to be drawn with.
const FRESH_FRAMES: u64 = 120;
/// A texture is one shaders read if a slot of its views was marked within
/// this many frames (`crate::sampled`).
const USED_FRAMES: u64 = 90;

/// Initial interval for memory the runtime cannot vouch for. Only stable
/// textures back off to the longest intervals.
const LOOK_FRAMES: u64 = 2;
/// Bytes of such memory compared in one frame at most: the rest is looked
/// at in the next.
const LOOK_BYTES: u64 = 4 << 20;
/// [`Watched::print`] of a texture that is looked at again (not 0: upload
/// when due; not `crate::texture::NATIVE_RECHECK`).
const LOOK: u64 = 1;
/// A periodic check required a new upload even though no notice arrived.
/// A writer through another mapping may keep changing these bytes.
const CHANGING: u64 = 3;

fn unchanged_schedule(print: u64, looks: u8) -> (u64, u8, u64) {
    let looks = if matches!(print, LOOK | CHANGING) { looks.saturating_add(1) } else { 1 };
    if print == CHANGING {
        // Keep the short interval for one readership window after a change.
        // A quiet spell can then take the first backoff step, even while
        // the texture is still wanted. A notice starts a fresh schedule.
        let wait = if u64::from(looks) * LOOK_FRAMES <= USED_FRAMES { LOOK_FRAMES } else { 30 };
        return (wait, looks, CHANGING);
    }
    let wait = match looks {
        1 => LOOK_FRAMES,
        2 => 30,
        3 => 120,
        _ => 600,
    };
    (wait, looks, LOOK)
}

/// The host slots of the views of textures left as they are for want of a
/// reader ([`Filled::stale`]), a bit each: a record naming one, written
/// through the API, makes its texture due ([`written`], [`REWRITTEN`]).
static STALE_SLOTS: [AtomicU64; 1 << 14] = [const { AtomicU64::new(0) }; 1 << 14];
/// Slots of [`STALE_SLOTS`] a record was written for since the queue looked.
static REWRITTEN: std::sync::Mutex<Vec<u32>> = std::sync::Mutex::new(Vec::new());

fn stale_slot(index: u32, stale: bool) {
    if let Some(word) = STALE_SLOTS.get(index as usize / 64) {
        let bit = 1u64 << (index % 64);
        if stale {
            word.fetch_or(bit, Relaxed);
        } else if word.load(Relaxed) & bit != 0 {
            word.fetch_and(!bit, Relaxed);
        }
    }
}

pub(crate) fn wake_sampled_stale(word32: usize, bits: u32) {
    let Some(word) = STALE_SLOTS.get(word32 / 2) else { return };
    let shift = (word32 & 1) * 32;
    let mut hit = ((word.load(Relaxed) >> shift) as u32) & bits;
    if hit == 0 {
        return;
    }
    let base = (word32 * 32) as u32;
    let mut rewritten = REWRITTEN.lock().unwrap_or_else(|e| e.into_inner());
    while hit != 0 {
        rewritten.push(base + hit.trailing_zeros());
        hit &= hit - 1;
    }
}

/// By host slot: the frame (its low 32 bits, at least 1) in which a record
/// naming it was last written through the API ([`written`]).
static WRITTEN_AT: std::sync::OnceLock<Box<[AtomicU32]>> = std::sync::OnceLock::new();

fn written_at() -> &'static [AtomicU32] {
    WRITTEN_AT.get_or_init(|| (0..1usize << 20).map(|_| AtomicU32::new(0)).collect())
}

/// Whether a record naming host slot `index` was written through the API
/// within [`FRESH_FRAMES`] of `frame`.
fn fresh(index: u32, frame: u64) -> bool {
    let at = written_at().get(index as usize).map_or(0, |a| a.load(Relaxed));
    at != 0 && (frame as u32).wrapping_sub(at) <= FRESH_FRAMES as u32
}

static ON: AtomicBool = AtomicBool::new(false);

#[cfg(test)]
thread_local! {
    /// For a test's thread alone: [`active`].
    static HERE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_active(on: Option<bool>) -> Option<bool> {
    HERE.replace(on)
}
/// Records resolved, views made, constant buffers by span, misses (no view
/// heap, no host slot, constant buffer outside native memory), placed views
/// made, slots given back, views no record named any more ([`collect`]),
/// textures brought to rest, views put back in the book as a record named
/// them again, placed buffer views by window, constant buffers off 16 bytes
/// ([`constant_windows`]), and unordered
/// accesses the title's barriers began and ended on textures whose writes
/// are followed ([`declared`]).
static COUNTS: [AtomicU64; 13] = [const { AtomicU64::new(0) }; 13];

/// Misses by reason: no bindless heap yet, the heap full, a constant buffer
/// outside native memory, a placed buffer view outside native memory.
static MISSES: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];
const NO_HEAP: usize = 0;
const FULL: usize = 1;
const CONSTANT_OUTSIDE: usize = 2;
const PLACED_OUTSIDE: usize = 3;

fn miss(reason: usize) {
    COUNTS[3].fetch_add(1, Relaxed);
    MISSES[reason].fetch_add(1, Relaxed);
}

/// Copies whose new views need them at rest in the next list. N245 stopped
/// in a mutex where the queue had passed a released title object to it.
/// A pending transition refers only to the exact host copy it was for.
static PENDING: std::sync::Mutex<Vec<std::sync::Weak<HostTexture>>> = std::sync::Mutex::new(Vec::new());
static ANY_PENDING: AtomicBool = AtomicBool::new(false);
/// Title textures that shaders reach through views and whose host copy the
/// title fills (not native), keyed by texture: brought up to date when they
/// are due ([`Filled`], [`settle`]).
static FILLED: std::sync::LazyLock<std::sync::Mutex<Filled>> = std::sync::LazyLock::new(Default::default);
static FILLED_FRAME: AtomicU64 = AtomicU64::new(u64::MAX);
/// Ranges of title memory the runtime mapped, unmapped or wrote with no
/// descriptor written ([`noticed`]): the filled textures there are due.
static NOTICES: std::sync::Mutex<Vec<(u64, u64)>> = std::sync::Mutex::new(Vec::new());
/// The lowest start and highest end of the filled textures' memory: notices
/// outside are none of theirs.
static FILLED_SPAN: [AtomicU64; 2] = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
/// Per frame: filled textures uploaded, looked at and found as they were,
/// found unchanged before an upload, made due by notices, away (not mapped),
/// left due for the next frame (budget), uploads' megabytes, settle µs,
/// let go for want of a live view, host copies shown to their views after
/// their upload ran, host copies let go as their memory was unmapped, those
/// brought up to date ahead of a bake draw, textures left as they are as no shader reads
/// them, those made due as a shader read them again (or a record of theirs
/// was written again), and the bytes of title memory compared with what
/// host copies hold.
static FILL_COUNTS: [AtomicU64; 15] = [const { AtomicU64::new(0) }; 15];
/// Last completed sample frame observed by the queue (zero while warming up).
static MARKS_SEEN: AtomicU64 = AtomicU64::new(0);

/// The title textures shaders may read whose host copy the title fills from
/// its memory (streamed materials mostly), by texture: what the card holds
/// of each, and when it is looked at.
///
/// The host copy is the texture's, not a view's. (N212: a copy was made for
/// every view record written and kept for as long as a slot showed it:
/// 13 GB of them against 5.3 GB with the copies made at a draw's first use,
/// 2.4 GB of textures streamed out, and every upload shown before it ran.)
/// - A view is written: nothing is made. Its slot shows the neutral stand-in
///   until a copy holds the title's texels, or the copy shown so far while
///   one with more levels is filled ([`Shown`]).
/// - The copy is made here, when the texture is due and its memory is
///   mapped (the title streamed it in), and filled by the frame's first
///   list ([`refresh_filled`]); the views show it once that list has run
///   ([`show_after`], [`shown_now`]).
/// - It is due when its first view is written, when a view from a larger
///   level is (the copy grows: [`grows`]), when the runtime tells of its
///   memory (mapped, unmapped, written by DirectStorage or the asset
///   loader: [`noticed`]), and, where the runtime cannot vouch for its
///   memory (not all pages DirectStorage or the asset loader wrote: the
///   title's own code fills it, with nothing to tell of it), periodically
///   while shaders read it (see [`unchanged_schedule`]): its memory is
///   compared whole with what the host copy holds
///   (`crate::texture::unchanged`).
/// - Once a host copy shows it, it is brought up to date again only while
///   it is wanted ([`Filled::wanted`]; its first upload waits for nothing):
///   a record of a view of it was written lately, or a shader read it
///   lately (the marks of `crate::sampled`: the card says which slots
///   shaders sample, where the CPU read the draws' tables before). The
///   title's heaps keep records of textures long streamed out and of
///   memory other textures hold now; every notice of that memory made them
///   due and uploaded them again (N231: 1024x1024 textures 16 KiB apart,
///   700 KiB each as their views say, uploaded 200 times each; 150 to 190
///   uploads and 50 MB a frame with the camera still, where shaders read
///   3,600 of the 34,000 tracked). One that is not wanted is left as it is
///   (`Filled::stale`) until a shader reads it or a record of a view of it
///   is written again.
/// - Its memory unmapped (streamed out): the views show the stand-in again
///   and the copy is let go ([`hide`]).
/// - Its last view gone ([`collect`], [`forget`]): not tracked any more, and
///   the copy let go.
/// - A draw of the title's bake reads it: brought up to date in a list run
///   before the draw ([`bring`]).
///
/// (N201 uploaded every filled texture from the first list of each frame
/// and kept its staging buffer checked at every submission: 268 MB hashed a
/// frame, 233 ms of refreshes, 5 fps.)
type FastMap<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<crate::host::AddressHash>>;
type FastSet<K> = HashSet<K, std::hash::BuildHasherDefault<crate::host::AddressHash>>;
const SMALL_SPAN_MAX: u64 = 512 << 10;

#[derive(Default)]
struct Filled {
    tracked: FastMap<usize, Watched>,
    /// The record keys whose views show each (with their host slots), and
    /// the texture of each key: a texture no live view shows any more is
    /// not tracked.
    keys: FastMap<u64, usize>,
    by_texture: FastMap<usize, Vec<(u64, u32)>>,
    /// The texture each host slot's view shows.
    by_slot: FastMap<u32, usize>,
    /// (frame, texture), in the order they are due.
    due: BTreeSet<(u64, usize)>,
    /// Textures with CPU writers outside the streaming publication path.
    /// Kept separate from streamed textures whose refreshes may be delayed.
    cpu_written: FastMap<usize, crate::texture::CpuTexture>,
    /// Textures due and left as they are, as nothing wants them: due again
    /// when a shader reads one ([`Filled::wanted`]).
    stale: FastSet<usize>,
    /// Small textures (`len <= SMALL_SPAN_MAX`) by start address, and the
    /// longest small span's bytes.
    spans: BTreeMap<u64, Vec<usize>>,
    longest_small: u64,
    /// Large textures (`len > SMALL_SPAN_MAX`) kept separate so one large
    /// allocation does not widen every notice's `BTreeMap` range walk.
    large_spans: Vec<(u64, u64, usize)>,
    /// Views of a texture the host writes, in another format
    /// (`crate::resource::alias_of`): copied on the card at every frame.
    aliased: Vec<usize>,
}

#[derive(Clone)]
struct Watched {
    /// Its memory from the first level a view shows.
    at: u64,
    len: u64,
    first: u32,
    /// When due (`u64::MAX`: not).
    due: u64,
    /// How often it was asked to be uploaded when due ([`Filled::set_due`]):
    /// a look that began before the last asking does not put it off.
    asks: u32,
    /// Looks since the last upload, and the fingerprint they compare (0:
    /// upload when due).
    looks: u8,
    print: u64,
    /// The current allocation is owned as soon as a live record asks for
    /// it, including while its slot still shows a stand-in or an older mip
    /// extent. An ahead-upload probe can decline an image it just made.
    current: Option<Arc<HostTexture>>,
    /// The host copy its views show: one that holds the title's texels.
    shown: Option<Arc<HostTexture>>,
    /// A view from a larger level than the host copy holds was written.
    grow: bool,
    /// What was submitted to the page-backed texture tracker. It owns the
    /// native mip mappings while the staging digest covers only its tail.
    streamed_pages: Option<u64>,
}

/// What the slot of a view of a title texture shows.
enum Shown {
    /// This host copy of it, which holds the title's texels.
    Copy(Arc<HostTexture>),
    /// The neutral stand-in: no host copy holds them yet.
    StandIn,
    /// Not a texture of the queue's: its view as the host makes it.
    Other,
}

impl Filled {
    /// A more detailed view can extend the watched region at either end,
    /// even when the span stays in the same index bucket.
    fn extend_bounds(bounds: &[AtomicU64; 2], at: u64, len: u64) {
        bounds[0].fetch_min(at, Relaxed);
        bounds[1].fetch_max(at.saturating_add(len), Relaxed);
    }

    /// Work on a detached snapshot must not retire a newer request.
    fn still_due(&self, resource: usize, frame: u64, asks: u32) -> bool {
        self.tracked.get(&resource).is_some_and(|w| w.due <= frame && w.asks == asks)
    }

    fn wait_for_reader(&mut self, resource: usize, frame: u64) {
        self.set_stale(resource, true);
        // A record write or a readback between the snapshot and arming
        // the stale bit could not have queued a wake.
        if self.wanted(resource, frame) {
            self.set_stale(resource, false);
            self.set_due(resource, frame, true);
        }
    }

    fn set_due(&mut self, resource: usize, frame: u64, upload: bool) {
        if self.cpu_written.contains_key(&resource) {
            return;
        }
        let Some(w) = self.tracked.get_mut(&resource) else { return };
        if w.due != u64::MAX {
            self.due.remove(&(w.due, resource));
        }
        w.due = frame;
        if upload {
            w.print = 0;
            w.looks = 0;
            w.asks = w.asks.wrapping_add(1);
        }
        if frame != u64::MAX {
            self.due.insert((frame, resource));
        }
    }

    /// Whether texture `resource` is kept up to date at `frame`: a record
    /// of one of its views was written through the API lately, or a shader
    /// read one of their slots lately. (Without the shaders' marks, or
    /// before their first readback: always.)
    fn wanted(&self, resource: usize, frame: u64) -> bool {
        let Some(views) = self.by_texture.get(&resource) else { return true };
        views.iter().any(|&(_, index)| fresh(index, frame) || crate::sampled::sampled_lately(index, USED_FRAMES).unwrap_or(true))
    }

    /// Texture `resource` is left as it is until a shader reads it or a
    /// record of a view of it is written (`stale`), or is not any more.
    fn set_stale(&mut self, resource: usize, stale: bool) -> bool {
        let changed = if stale { self.stale.insert(resource) } else { self.stale.remove(&resource) };
        if changed {
            for &(_, index) in self.by_texture.get(&resource).into_iter().flatten() {
                stale_slot(index, stale);
            }
        }
        changed
    }

    fn add_span(&mut self, at: u64, len: u64, resource: usize) {
        if len <= SMALL_SPAN_MAX {
            self.spans.entry(at).or_default().push(resource);
            self.longest_small = self.longest_small.max(len);
        } else {
            self.large_spans.push((at, at.saturating_add(len), resource));
        }
    }

    fn remove_span(&mut self, at: u64, len: u64, resource: usize) {
        if len <= SMALL_SPAN_MAX {
            if let Some(list) = self.spans.get_mut(&at) {
                list.retain(|&r| r != resource);
                if list.is_empty() {
                    self.spans.remove(&at);
                }
            }
        } else {
            self.large_spans.retain(|&(_, _, r)| r != resource);
        }
    }

    fn untrack(&mut self, resource: usize) -> bool {
        self.set_stale(resource, false);
        for (key, index) in self.by_texture.remove(&resource).unwrap_or_default() {
            self.keys.remove(&key);
            if self.by_slot.get(&index) == Some(&resource) {
                self.by_slot.remove(&index);
            }
        }
        let Some(w) = self.tracked.remove(&resource) else { return false };
        if w.due != u64::MAX {
            self.due.remove(&(w.due, resource));
        }
        self.remove_span(w.at, w.len, resource);
        self.cpu_written.remove(&resource);
        self.aliased.retain(|&r| r != resource);
        true
    }
}

/// Whether title texture `resource` is one the queue fills ([`Filled`]): a
/// texture whose contents are the title's memory (no target, depth or
/// unordered access), not native.
fn fills_from_title(resource: usize) -> bool {
    let this = resource as This;
    crate::resource::title_fills(this) && !crate::resource::native_tr(this) && !crate::resource::tr_view_only(this)
}

/// The view of record key `key` is gone (no record names it any more): a
/// texture no other live view shows is not tracked any more, and its host
/// copy is let go (N210: 111,000 tracked, most of them textures long
/// replaced, and the runtime's notices over their memory made thousands due
/// a frame).
fn let_go(key: u64, index: u32) {
    let mut filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
    stale_slot(index, false);
    filled.by_slot.remove(&index);
    let Some(&resource) = filled.keys.get(&key) else { return };
    let Some(keys) = filled.by_texture.get_mut(&resource) else { return };
    let count = keys.len();
    keys.retain(|&(k, i)| k != key || i != index);
    if keys.len() == count {
        // The key was installed at another index while this one retired.
        return;
    }
    let last = keys.is_empty();
    filled.keys.remove(&key);
    if last {
        filled.untrack(resource);
        FILL_COUNTS[8].fetch_add(1, Relaxed);
    }
}

/// Filled texture `resource` got a view (record key `key`, host slot
/// `index`) of its levels from `first` on: tracked from here, due now if it
/// is new or grows, or was left as it was for want of a reader. What the
/// view's slot shows meanwhile.
fn watch(resource: usize, first: u32, key: u64, index: u32) -> Shown {
    let this = resource as This;
    let Some((at, len)) = crate::texture::title_span(this, first) else { return Shown::Other };
    let cpu_written = crate::texture::cpu_written(this);
    // A copy that holds something already (the host copied into it, a list
    // named the texture before any view did) is shown as it is. (Asked
    // before the queue's lock: `crate::resource` takes the texture's, and
    // calls [`grows`] under it.)
    let current = crate::resource::made_copy(this);
    let held = current.as_ref().filter(|copy| {
        copy.gpu_resident
            || crate::texture::is_host_written(resource)
            || copy.holds.lock().unwrap_or_else(|e| e.into_inner()).is_some()
    }).cloned();
    let frame = crate::frame::current();
    let mut filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
    let mut due = false;
    if let Some(w) = filled.tracked.get_mut(&resource) {
        if first < w.first {
            // A view from a larger level: the span grows to it.
            let (old, old_len) = (w.at, w.len);
            (w.at, w.len, w.first, w.grow) = (at, len, first, true);
            due = true;
            Filled::extend_bounds(&FILLED_SPAN, at, len);
            if old != at || (old_len <= SMALL_SPAN_MAX) != (len <= SMALL_SPAN_MAX) {
                filled.remove_span(old, old_len, resource);
                filled.add_span(at, len, resource);
            } else if len <= SMALL_SPAN_MAX {
                filled.longest_small = filled.longest_small.max(len);
            } else if let Some(entry) = filled.large_spans.iter_mut().find(|(_, _, r)| *r == resource) {
                entry.1 = at.saturating_add(len);
            }
        }
    } else {
        filled.tracked.insert(resource, Watched { at, len, first, due: u64::MAX, asks: 0, looks: 0, print: 0, current, shown: held, grow: false, streamed_pages: None });
        if let Some(kind) = cpu_written {
            filled.cpu_written.insert(resource, kind);
        } else {
            filled.add_span(at, len, resource);
            Filled::extend_bounds(&FILLED_SPAN, at, len);
        }
        due = true;
    }
    filled.keys.insert(key, resource);
    let views = filled.by_texture.entry(resource).or_default();
    match views.iter_mut().find(|(k, _)| *k == key) {
        Some(view) => view.1 = index,
        None => views.push((key, index)),
    }
    filled.by_slot.insert(index, resource);
    // (A view just written is wanted: [`Filled::wanted`].)
    due |= filled.set_stale(resource, false);
    if due {
        filled.set_due(resource, frame, true);
    }
    match filled.tracked.get(&resource).and_then(|w| w.shown.clone()) {
        Some(copy) => Shown::Copy(copy),
        None => Shown::StandIn,
    }
}

/// Give live records an owner before a new image can lose its temporary
/// caller. Called in resource-lock order, as is the mip-growth notice.
pub(crate) fn new_copy(resource: usize, copy: &Arc<HostTexture>) {
    if active()
        && let Some(watched) = FILLED.lock().unwrap_or_else(|e| e.into_inner()).tracked.get_mut(&resource)
    {
        watched.current = Some(copy.clone());
    }
}

/// An engine producer supplies immutable bytes and their COPY ticket.
/// The identity record keeps its key, so copied records use the same new
/// publication while recorded lists retain the image they first captured.
pub(crate) fn publish_cpu_images(images: &[(crate::resource::Held, Arc<HostTexture>)]) -> bool {
    if images.is_empty() {
        return false;
    }
    {
        let mut filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
        if images.iter().any(|(resource, _)| !filled.tracked.contains_key(&(resource.get() as usize))) {
            return false;
        }
        for (resource, image) in images {
            let this = resource.get();
            let r = this as usize;
            if let Some(watched) = filled.tracked.get_mut(&r) {
                watched.shown = Some(image.clone());
                if !crate::resource::producer_sampled(this) {
                    let (at, len, due) = (watched.at, watched.len, watched.due);
                    watched.due = u64::MAX;
                    watched.current = None;
                    filled.due.remove(&(due, r));
                    filled.remove_span(at, len, r);
                    filled.cpu_written.insert(r, crate::texture::CpuTexture::Producer);
                    crate::resource::set_producer_sampled(this);
                }
            }
        }
    }
    let updates = images.iter().flat_map(|(resource, _)| prepare_remake(resource.get() as usize)).collect();
    crate::pandora_native_heap::publication::remake(updates);
    true
}

/// What the slots of filled texture `resource`'s views show now.
fn shows(resource: usize) -> Shown {
    let filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
    match filled.tracked.get(&resource) {
        Some(Watched { shown: Some(copy), .. }) => Shown::Copy(copy.clone()),
        Some(_) => Shown::StandIn,
        None => Shown::Other,
    }
}

/// A view of title texture `resource` from a larger level than its host
/// copy holds is written (`crate::resource::want_level`, which holds the
/// texture's lock). True if the queue fills it: the copy stays, shown until
/// the queue has made and filled one with that level ([`refresh_filled`]).
/// (It was taken at once, and the view shown on a copy nothing had filled.)
pub(crate) fn grows(resource: usize) -> bool {
    if !active() {
        return false;
    }
    let frame = crate::frame::current();
    let mut filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
    let Some(w) = filled.tracked.get_mut(&resource) else { return false };
    w.grow = true;
    filled.set_due(resource, frame, true);
    true
}

/// Uploads recorded whose list has not run: the submission that runs each,
/// the texture, and the serial of the host copy it fills.
struct PendingImage {
    resource: usize,
    copy: Arc<HostTexture>,
    levels_changed: bool,
}

struct PendingInitial {
    engine: Arc<crate::pandora_engine_tex::Generation>,
    slots: Vec<(u64, u32, View)>,
}

/// Producers can finish registration out of ticket order. Keep insertion order
/// for updates of the same view, and publish the earliest outstanding ticket
/// under the same lock as the entries. Most binds need only the two clocks.
struct PendingShows<T> {
    next: AtomicU64,
    entries: std::sync::Mutex<Vec<(u64, T)>>,
}

impl<T> PendingShows<T> {
    const fn new() -> Self {
        Self { next: AtomicU64::new(u64::MAX), entries: std::sync::Mutex::new(Vec::new()) }
    }

    fn push(&self, ticket: u64, entry: T) {
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        entries.push((ticket, entry));
        if ticket < self.next.load(Relaxed) {
            self.next.store(ticket, Release);
        }
    }

    fn ready(&self, completed: impl FnOnce(u64) -> u64) -> Vec<T> {
        let next = self.next.load(Acquire);
        if next == u64::MAX {
            return Vec::new();
        }
        let done = completed(next);
        if done < next {
            return Vec::new();
        }
        let mut entries = self.entries.lock().unwrap_or_else(|e| e.into_inner());
        // Another recorder may already have taken all the ready entries.
        if done < self.next.load(Relaxed) {
            return Vec::new();
        }
        let mut earliest = u64::MAX;
        let ready = entries.extract_if(.., |(ticket, _)| {
            if *ticket <= done {
                true
            } else {
                earliest = earliest.min(*ticket);
                false
            }
        }).map(|(_, entry)| entry).collect();
        self.next.store(earliest, Release);
        ready
    }
}

static SHOWS: PendingShows<PendingImage> = PendingShows::new();
static INITIAL_SHOWS: PendingShows<PendingInitial> = PendingShows::new();

/// `list` holds the upload that fills the host copy (serial `serial`) of
/// filled texture `resource`: its views show that copy once the list has
/// run on the card ([`shown_now`]). Shown at once, a list sent before this
/// one sampled a texture nothing had filled.
fn show_after(list: &crate::host::HostList, resource: usize, copy: Arc<HostTexture>) {
    list.defer_host(move || {
        let after = crate::host::submissions().0;
        SHOWS.push(after, PendingImage {
            resource, copy: copy.clone(), levels_changed: false,
        });
    });
}

/// Submission has mapped new levels of the same host image. Give its
/// views a new immutable generation once the writes to those levels ran.
pub(crate) fn levels_changed(resource: usize, copy: &Arc<HostTexture>) {
    if crate::pandora_native_heap::publication::title_live() {
        let after = crate::host::submissions().0;
        SHOWS.push(after, PendingImage {
            resource, copy: copy.clone(), levels_changed: true,
        });
    }
}

fn drain_shows() {
    let mut updates = Vec::new();
    for image in SHOWS.ready(|_| crate::host::submissions().1) {
        updates.extend(prepare_image(image.resource, Some(image.copy.serial), image.levels_changed));
    }
    let ready = INITIAL_SHOWS.ready(crate::pandora_engine_upload::poll_completed_ticket);
    if !ready.is_empty() && let Some(host) = bindless_host() {
        updates.extend(apply_initial_slots(&host, ready));
    }
    if !updates.is_empty() {
        crate::pandora_native_heap::publication::remake(updates);
    }
}

fn apply_initial_slots(
    host: &crate::descriptor::host::HostHeap,
    entries: Vec<PendingInitial>,
) -> Vec<crate::pandora_native_heap::publication::ViewUpdate> {
    let book = read();
    let mut updates = Vec::new();
    for PendingInitial { engine, slots } in entries {
        for (key, slot, view) in slots {
            if !book.engine_slots.get(&slot).is_some_and(|owner| Arc::ptr_eq(owner, &engine))
                || !host.make_engine_srv(slot, &view, &engine)
            {
                continue;
            }
            updates.extend(crate::pandora_native_heap::publication::complete_engine_view(&view, key, slot, &engine));
        }
    }
    updates
}

/// The host copy of filled texture `resource` holds the title's texels on
/// the card (its upload has run, or its contents are the host's own): its
/// views show it. `serial`: only if it is still that copy.
fn shown_now(resource: usize, serial: Option<u64>) {
    crate::pandora_native_heap::publication::remake(prepare_image(resource, serial, false));
}

fn prepare_image(resource: usize, serial: Option<u64>, levels_changed: bool) -> Vec<crate::pandora_native_heap::publication::ViewUpdate> {
    let Some(texture) = crate::resource::hold_texture(resource as This) else { return Vec::new() };
    let Some(copy) = crate::resource::made_copy(texture.get()) else { return Vec::new() };
    if serial.is_some_and(|serial| serial != copy.serial) {
        return Vec::new();
    }
    {
        let mut filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
        if crate::resource::producer_sampled(texture.get()) {
            return Vec::new();
        }
        if let Some(w) = filled.tracked.get_mut(&resource) {
            if !levels_changed && w.shown.as_ref().is_some_and(|shown| Arc::ptr_eq(shown, &copy)) {
                return Vec::new();
            }
            w.shown = Some(copy);
        } else if !levels_changed {
            return Vec::new();
        }
    }
    FILL_COUNTS[9].fetch_add(1, Relaxed);
    prepare_remake(resource)
}

/// Before a draw of the title's decoration bake (`crate::draw`
/// `State::early_textures`): the texture `view` shows, one of the draw's
/// sources, is brought up to date in `list`, which is run before the draw,
/// whatever the queue got to. A bake that read a source not yet filled
/// baked the stand-in, for good (N222: no head for the whole run). The
/// texture, to be shown when that list has run ([`brought`]).
pub(crate) fn bring(list: &crate::host::HostList, view: &View) -> Option<usize> {
    let placed = crate::descriptor::host::placed_texture(view);
    let &View::Shader(r, _) = placed.as_ref().map_or(view, |p| &p.view) else { return None };
    if r == 0 || !fills_from_title(r) {
        return None;
    }
    let this = r as This;
    if crate::resource::producer_sampled(this) {
        return None;
    }
    let first = match (&placed, view) {
        (Some(_), View::Placed(false, _, desc)) => crate::resource::first_mip(desc),
        _ => 0,
    };
    if crate::texture::seed_pending(list, this)
        || crate::resource::alias_of(this).is_some_and(|source| crate::texture::alias(list, this, source.get()))
        || crate::texture::is_host_written(r)
        || crate::resource::gpu_resident(this)
    {
        return Some(r);
    }
    let (at, len) = crate::texture::title_span(this, first)?;
    if crate::texture::mapped_bytes(at as *const u8, len as usize) == 0 {
        return None;
    }
    crate::resource::wanted_level(this, first);
    crate::resource::grow_now(this);
    let current = crate::resource::made_copy(this);
    let same = match (&current, shows(r)) {
        (Some(copy), Shown::Copy(shown)) => Arc::ptr_eq(copy, &shown),
        _ => false,
    };
    if same && crate::texture::unchanged(this, first) {
        return None;
    }
    let staged = crate::texture::is_staged(this);
    crate::texture::upload_from(list, this, first);
    if !staged {
        crate::texture::unstage(this);
    }
    FILL_COUNTS[11].fetch_add(1, Relaxed);
    Some(r)
}

/// The list [`bring`] recorded into has run: the textures' views show them.
pub(crate) fn brought(resources: &[usize]) {
    for &resource in resources {
        shown_now(resource, None);
    }
}

/// Notices by what told ([`noticed`]'s `by`), since the last line: how many
/// inside the filled textures' span, and their bytes.
static NOTICED: [[AtomicU64; 2]; 4] = [const { [AtomicU64::new(0), AtomicU64::new(0)] }; 4];

/// The runtime mapped, unmapped or wrote title memory `[at, at + len)` with
/// no descriptor written: the filled textures there are due. `by`: 0 a
/// change of mappings (`crate::descriptor::host::remapped_ranges`), 1 a
/// write through the kernel (`page_written`), 2 the asset loader's
/// writeback and 3 DirectStorage's (`crate::pandora_pagetiles`). Called with the
/// runtime's locks held: locks one mutex and calls nothing.
pub(crate) fn noticed(at: u64, len: u64, by: usize) {
    notice_ranges([(at, len)], by, false);
}

/// One completed write can have two sources in the diagnostic counters.
/// Listed storage calls used to enqueue its exact range once via the kernel
/// write path and again via the page-list path. Only one wake is needed.
pub(crate) fn notice_ranges(spans: impl IntoIterator<Item = (u64, u64)>, by: usize, listed: bool) {
    if !active() {
        return;
    }
    let mut queue = None;
    let (mut count, mut bytes) = (0, 0u64);
    for (at, len) in spans {
        let end = at.saturating_add(len.max(1));
        if end <= FILLED_SPAN[0].load(Relaxed) || at >= FILLED_SPAN[1].load(Relaxed) {
            continue;
        }
        count += 1;
        bytes = bytes.wrapping_add(len);
        let notices = queue.get_or_insert_with(|| NOTICES.lock().unwrap_or_else(|e| e.into_inner()));
        push_notice(notices, at, end);
    }
    drop(queue);
    if count != 0 {
        NOTICED[by][0].fetch_add(count, Relaxed);
        NOTICED[by][1].fetch_add(bytes, Relaxed);
        if listed {
            NOTICED[3][0].fetch_add(count, Relaxed);
            NOTICED[3][1].fetch_add(bytes, Relaxed);
        }
    }
}

/// Merge only the wake ranges already detached for one refresh. A remap's
/// epoch, its aliases and all in-flight resources are handled synchronously
/// elsewhere. No upload can observe the order of these wakes: the whole
/// due set is built under FILLED before it is consumed.
fn join_notices(notices: &mut Vec<(u64, u64)>) {
    notices.sort_unstable();
    notices.dedup_by(|next, last| {
        if next.0 > last.1 {
            return false;
        }
        last.1 = last.1.max(next.1);
        true
    });
}

fn push_notice(notices: &mut Vec<(u64, u64)>, at: u64, end: u64) {
    const MOST: usize = 1 << 15;
    if let Some(last) = notices.last_mut()
        && at <= last.1
        && end >= last.0
    {
        *last = (last.0.min(at), last.1.max(end));
        return;
    }
    if notices.len() >= MOST {
        // Joined, and at the worst one range over all of them: more due, none
        // missed.
        join_notices(notices);
        if notices.len() >= MOST {
            let (lo, hi) = notices.iter().fold((u64::MAX, 0), |(lo, hi), &(s, e)| (lo.min(s), hi.max(e)));
            notices.clear();
            notices.push((lo, hi));
        }
    }
    notices.push((at, end));
}

#[cfg(test)]
mod notice_batch_tests {
    use super::{join_notices, push_notice};

    #[test]
    fn interleaved_aliases_and_storage_writes_leave_exact_wake_ranges() {
        let spans = [(60, 70), (14, 22), (8, 16), (65, 72), (8, 16), (22, 31), (32, 34)];
        let mut notices = Vec::new();
        for (start, end) in spans {
            push_notice(&mut notices, start, end);
        }
        join_notices(&mut notices);
        assert_eq!(notices, [(8, 31), (32, 34), (60, 72)]);
        for start in 0..80 {
            for end in start + 1..81 {
                let overlaps = |&(lo, hi): &(u64, u64)| lo < end && hi > start;
                assert_eq!(spans.iter().any(overlaps), notices.iter().any(overlaps));
            }
        }
    }

    #[test]
    fn a_repeated_write_after_detach_wakes_the_next_frame() {
        let mut notices = Vec::new();
        push_notice(&mut notices, 4, 8);
        let mut first = std::mem::take(&mut notices);
        push_notice(&mut notices, 4, 8);
        join_notices(&mut first);
        assert_eq!(first, [(4, 8)]);
        assert_eq!(notices, first);
    }
}

/// Whether `VICTORY_GPU_DESCRIPTORS=1` asks for it.
pub fn asked() -> bool {
    static ASKED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ASKED.get_or_init(|| std::env::var("VICTORY_GPU_DESCRIPTORS").is_ok_and(|v| v.trim() == "1"))
}

/// Whether shaders are translated for GPU-resolved descriptors and records
/// carry host indices.
pub fn active() -> bool {
    #[cfg(test)]
    if let Some(on) = HERE.get() {
        return on;
    }
    ON.load(Relaxed)
}

/// Decides once, before the first shader is translated
/// (`crate::descriptor::host::probe_view_limit`): asked for, with constant
/// buffers read as raw views (unified memory) and the shared span native.
pub(crate) fn decide() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(decide_now);
}

fn decide_now() {
    if !asked() {
        return;
    }
    let why = if !victory_shader::emit::constants_primary() {
        Some("constant buffers are not read as raw views (VICTORY_UNIFIED / VICTORY_NATIVE)")
    } else if !crate::pandora_shared_native::enabled() {
        Some("the shared span is not native (VICTORY_SHARED_NATIVE / VICTORY_NATIVE)")
    } else if !crate::resource::casting_support().1 {
        // (The title reads the light it packs into R32_UINT textures
        // through R9G9B9E5 views of the same memory: one texture on the host
        // only with the cast, `crate::resource::packed_light_writer`.)
        Some("the host has no relaxed format casting (D3D12_OPTIONS12)")
    } else {
        None
    };
    if let Some(why) = why {
        tracing::warn!(why, "VICTORY_GPU_DESCRIPTORS asked for and not used");
        return;
    }
    ON.store(true, Relaxed);
    victory_shader::emit::set_gpu_descriptors(true);
    tracing::info!("descriptors resolved on the GPU: view records carry host indices, table binds are root constants");
}

/// A view's host slot, and the title textures it shows (a view of objects:
/// those it names; a view of a placed texture: that texture's object).
#[derive(Clone, Copy)]
struct Slot {
    index: u32,
    resources: [usize; 2],
    engine: bool,
    #[cfg(feature = "diagnostics")]
    initializing: bool,
}

struct WindowSlot {
    index: u32,
    /// Keeps the suballocation behind a published geometry record alive
    /// through the heap sweep's usual record and in-flight lifetime.
    _geometry: Option<Arc<crate::pandora_engine_geo::Generation>>,
    /// Slots from `index` on that the window holds: 1, or a span's view and
    /// its constant buffer windows ([`constant_windows`]).
    count: u32,
    /// First sweep that found no record naming this window, and the frame
    /// after which lists that used those records can no longer be queued.
    unused: Option<(u32, u64)>,
    fence: Option<u64>,
}

impl WindowSlot {
    fn new(index: u32) -> Self {
        Self::of(index, 1)
    }

    fn of(index: u32, count: u32) -> Self {
        live::begin(index);
        Self { index, _geometry: None, count, unused: None, fence: None }
    }

    fn look(&self) -> u32 {
        live::looked_up(self.index);
        self.index
    }

    fn expired(&mut self, seen: u32, pass: u32, frame: u64) -> bool {
        if seen >= pass {
            self.unused = None;
            self.fence = None;
            return false;
        }
        if let Some((missed, due)) = self.unused
            && seen < missed
        {
            return pass >= missed + 2 && frame >= due;
        }
        self.unused = Some((pass, frame + RETIRE_FRAMES));
        self.fence = None;
        false
    }
}

/// A slot taken out of the book, to be given back.
struct Retired {
    /// The frame from which it may go.
    due: u64,
    /// The sweep's pass that found no record naming it (0: its resource was
    /// released; it goes whatever names it).
    pass: u32,
    fence: Option<u64>,
    key: u64,
    slot: Slot,
}

/// What a record names on the host.
struct Book {
    /// The bound view heap's host heap, and the title heap's range.
    host: Option<(Arc<HostHeap>, u64, u64)>,
    /// The title's shader-visible view heaps: first record, bytes, and the
    /// GPU address of the first record (0: not native).
    records: Vec<(u64, u64, u64)>,
    /// The native homes made for view heaps the title gave no memory of its own.
    homes: Vec<windows::Win32::Graphics::Direct3D12::ID3D12Resource>,
    /// Views of native buffer windows by host buffer and view shape. The
    /// descriptor slot keeps the buffer alive, including its COM identity,
    /// while title records name it.
    windows: HashMap<(usize, BufferWindow), WindowSlot>,
    /// Indices with a pinned geometry generation, including older copies
    /// of records that the engine has not yet retired.
    geometry_indices: HashMap<u32, (usize, BufferWindow)>,
    /// By record key (generation, index).
    views: HashMap<u64, Slot>,
    /// Host slot to the engine generation it reads, including slots still
    /// waiting for the record sweep and the last GPU reader.
    engine_slots: HashMap<u32, Arc<crate::pandora_engine_tex::Generation>>,
    /// Record keys by the title textures their views show.
    by_resource: HashMap<usize, Vec<u64>>,
    /// Span views of native buffers by buffer and window.
    spans: HashMap<(usize, u64), WindowSlot>,
    /// Slots taken out of the book, in the order they may go.
    retired: VecDeque<Retired>,
}

static BOOK: std::sync::LazyLock<RwLock<Book>> = std::sync::LazyLock::new(|| RwLock::new(Book {
    host: None,
    records: Vec::new(),
    homes: Vec::new(),
    windows: HashMap::new(),
    geometry_indices: HashMap::new(),
    views: HashMap::new(),
    engine_slots: HashMap::new(),
    by_resource: HashMap::new(),
    spans: HashMap::new(),
    retired: VecDeque::new(),
}));

/// Seqlock guarding thread-local `windows`/`spans` slot caches against
/// `collect()` eviction (odd while `collect()` sweeps, even otherwise).
static WINDOW_EPOCH: AtomicU64 = AtomicU64::new(0);

const WINDOW_CACHE_LEN: usize = 64;

#[derive(Clone, Copy)]
struct CachedWindow {
    epoch: u64,
    raw: usize,
    view: BufferWindow,
    index: u32,
}

const EMPTY_CACHED_WINDOW: CachedWindow = CachedWindow {
    epoch: u64::MAX,
    raw: 0,
    view: BufferWindow { offset: 0, count: 0, format: 0, raw: false, unordered: false },
    index: 0,
};

#[derive(Clone, Copy)]
struct CachedSpan {
    epoch: u64,
    raw: usize,
    window: u64,
    index: u32,
}

const EMPTY_CACHED_SPAN: CachedSpan = CachedSpan {
    epoch: u64::MAX,
    raw: 0,
    window: 0,
    index: 0,
};

thread_local! {
    static WINDOW_CACHE: RefCell<[CachedWindow; WINDOW_CACHE_LEN]> = const { RefCell::new([EMPTY_CACHED_WINDOW; WINDOW_CACHE_LEN]) };
    static SPAN_CACHE: RefCell<[CachedSpan; WINDOW_CACHE_LEN]> = const { RefCell::new([EMPTY_CACHED_SPAN; WINDOW_CACHE_LEN]) };
}

#[inline]
fn window_cache_slot(raw: usize, view: BufferWindow) -> usize {
    let mut h = (raw as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    h ^= view.offset.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    h ^= (u64::from(view.count) << 32)
        | (u64::from(view.format) << 2)
        | (u64::from(view.raw) << 1)
        | u64::from(view.unordered);
    ((h ^ (h >> 32)) as usize) & (WINDOW_CACHE_LEN - 1)
}

#[inline]
fn span_cache_slot(raw: usize, window: u64) -> usize {
    let h = (raw as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ window.wrapping_mul(0xBF58_476D_1CE4_E5B9);
    ((h ^ (h >> 32)) as usize) & (WINDOW_CACHE_LEN - 1)
}

#[inline]
fn lookup_cached_window(raw: usize, view: BufferWindow) -> Option<u32> {
    let epoch = WINDOW_EPOCH.load(Acquire);
    if epoch & 1 != 0 {
        return None;
    }
    let slot = window_cache_slot(raw, view);
    let index = WINDOW_CACHE.with(|cache| {
        let entry = cache.borrow()[slot];
        (entry.epoch == epoch && entry.raw == raw && entry.view == view).then_some(entry.index)
    })?;
    live::looked_up(index);
    (WINDOW_EPOCH.load(SeqCst) == epoch).then_some(index)
}

#[inline]
fn store_cached_window(epoch: u64, raw: usize, view: BufferWindow, index: u32) {
    if epoch & 1 != 0 {
        return;
    }
    let slot = window_cache_slot(raw, view);
    WINDOW_CACHE.with(|cache| {
        cache.borrow_mut()[slot] = CachedWindow { epoch, raw, view, index };
    });
}

#[inline]
fn lookup_cached_span(raw: usize, window: u64) -> Option<u32> {
    let epoch = WINDOW_EPOCH.load(Acquire);
    if epoch & 1 != 0 {
        return None;
    }
    let slot = span_cache_slot(raw, window);
    let index = SPAN_CACHE.with(|cache| {
        let entry = cache.borrow()[slot];
        (entry.epoch == epoch && entry.raw == raw && entry.window == window).then_some(entry.index)
    })?;
    live::looked_up(index);
    (WINDOW_EPOCH.load(SeqCst) == epoch).then_some(index)
}

#[inline]
fn store_cached_span(epoch: u64, raw: usize, window: u64, index: u32) {
    if epoch & 1 != 0 {
        return;
    }
    let slot = span_cache_slot(raw, window);
    SPAN_CACHE.with(|cache| {
        cache.borrow_mut()[slot] = CachedSpan { epoch, raw, window, index };
    });
}

fn read() -> std::sync::RwLockReadGuard<'static, Book> {
    BOOK.read().unwrap_or_else(|e| e.into_inner())
}

fn write() -> std::sync::RwLockWriteGuard<'static, Book> {
    BOOK.write().unwrap_or_else(|e| e.into_inner())
}

/// The title made a view heap (shader-visible or not) of `bytes` at `start`:
/// the sweep reads its records ([`live`]).
pub(crate) fn root(start: u64, bytes: u64) {
    if active() {
        live::root(start, bytes);
    }
}

/// The view heap at `start` goes.
pub(crate) fn unroot(start: u64) {
    if active() {
        live::unroot(start);
    }
}

/// The record at `handle` was written with host index `index` (its bytes
/// are in place): named now ([`live`]).
pub(crate) fn written(handle: u64, index: u32) {
    live::written(index, live::rooted(handle));
    if let Some(at) = written_at().get(index as usize) {
        at.store((crate::frame::current() as u32).max(1), Relaxed);
    }
    if STALE_SLOTS.get(index as usize / 64).is_some_and(|word| word.load(Relaxed) & 1 << (index % 64) != 0) {
        REWRITTEN.lock().unwrap_or_else(|e| e.into_inner()).push(index);
    }
}

/// The title made its shader-visible view heap at `start` (`bytes` long) and
/// the host heap for it: views are made there from now on.
pub(crate) fn adopt(start: u64, bytes: u64, home: Option<windows::Win32::Graphics::Direct3D12::ID3D12Resource>) {
    crate::pandora_native_heap::publication::attach_views(start, bytes);
    // SAFETY: a live buffer.
    let gpu = home.as_ref().map(|h| unsafe { h.GetGPUVirtualAddress() })
        .or_else(|| crate::pandora_unified::find(start, bytes).map(|s| s.gpu(start)));
    match gpu {
        Some(gpu) => tracing::info!(start = format_args!("{start:#x}"), bytes, gpu = format_args!("{gpu:#x}"),
            own_home = home.is_some(), "GPU descriptors: a view heap has GPU backing"),
        None => tracing::error!(start = format_args!("{start:#x}"), bytes,
            "GPU descriptors: a view heap placed in title memory that is not native; draws with it bound are dropped"),
    }
    let mut book = write();
    book.records.retain(|&(at, _, _)| at != start);
    book.records.push((start, bytes, gpu.unwrap_or(0)));
    book.homes.extend(home);
}

/// The one host heap every title view heap's views are made in: made at the
/// first, with slot 0 the null view.
pub(crate) fn bindless_host() -> Option<Arc<HostHeap>> {
    if let Some((host, _, _)) = read().host.as_ref() {
        return Some(host.clone());
    }
    let mut book = write();
    if let Some((host, _, _)) = book.host.as_ref() {
        return Some(host.clone());
    }
    let host = Arc::new(HostHeap::new(false, 0)?);
    if host.dynamic(1) != Some(0) {
        tracing::warn!("GPU descriptors: the host's slot 0 is not the first dynamic slot");
    }
    host.make_null(0);
    book.host = Some((host.clone(), 0, 0));
    Some(host)
}

/// A native home for a view heap of `bytes` the title gives no memory for:
/// a fresh mapped buffer (never a heap opened on existing memory).
pub(crate) fn home(bytes: u64) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, *mut u8)> {
    let (buffer, at) = crate::host::host()?.shared_buffer_own(bytes)?;
    // SAFETY: the new mapping holds `bytes`.
    unsafe { at.write_bytes(0, bytes as usize) };
    Some((buffer, at))
}

/// The GPU address shaders read the records of the view heap at `start`
/// from (`SLOT_DESCRIPTORS`), if they are native.
pub(crate) fn records_gpu(start: u64) -> Option<u64> {
    read().records.iter().find(|&&(at, _, gpu)| at == start && gpu != 0).map(|&(_, _, gpu)| gpu)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn live_record(handle: u64) -> bool {
    read().records.iter().any(|&(at, bytes, gpu)| gpu != 0 && handle.wrapping_sub(at) < bytes)
}

/// The buffer and first byte the current host window and record bias name.
#[cfg(feature = "diagnostics")]
pub(crate) fn probe_window(index: u32, bias: u32) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    let book = read();
    let (host, _, _) = book.host.as_ref()?;
    let buffer = host.shown(index)?;
    let identity = buffer.as_raw() as usize;
    if let Some((&(_, window), _)) = book.windows.iter().find(|(key, slot)| key.0 == identity && slot.index == index) {
        return Some((buffer, window.offset + u64::from(bias)));
    }
    let (&(_, window), _) = book.spans.iter().find(|(key, slot)| key.0 == identity && slot.index == index)?;
    Some((buffer, window * (WINDOW / 2) + u64::from(bias)))
}

/// Backing of the GPU descriptor root, at `record` in the title heap.
#[cfg(feature = "diagnostics")]
pub(crate) fn probe_record(start: u64, record: u64) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12Resource, u64)> {
    let delta = record.checked_sub(start)?;
    let (bytes, gpu, home) = {
        let book = read();
        let &(_, bytes, gpu) = book.records.iter().find(|&&(at, _, gpu)| at == start && gpu != 0)?;
        // SAFETY: the registry owns these buffers.
        let home = book.homes.iter().find(|home| unsafe { home.GetGPUVirtualAddress() } == gpu).cloned();
        (bytes, gpu, home)
    };
    if delta.checked_add(32)? > bytes {
        return None;
    }
    if let Some(home) = home {
        return Some((home, delta));
    }
    let shadow = crate::pandora_unified::find(record, 32)?;
    (shadow.gpu(record) == gpu + delta).then(|| (shadow.buffer.clone(), shadow.offset(record)))
}

/// Whether the title's barriers on texture `resource` are followed
/// ([`declared`]): a depth texture shaders also write (its colour twin,
/// `crate::resource::Twin`), or one the title's own code reads after shaders
/// wrote it (`crate::texback`). Asked at the title's call, on its thread.
pub(crate) fn follows_writes(resource: crate::object::This) -> bool {
    active()
        && !resource.is_null()
        && (crate::resource::depth_and_unordered(resource) || crate::texback::wanted(resource))
}

/// A barrier of the title's on texture `resource` ([`follows_writes`]):
/// whether shaders wrote it through unordered access `before`, and whether
/// they do `after`. The per-draw path learnt of such writes from the views
/// each draw and dispatch named in its tables; here no table is read, and
/// the title's own declaration stands in: it must make one wherever the
/// access changes (the console's driver expands a depth texture there, and
/// D3D12 allows no unordered access otherwise).
///
/// - A depth texture's colour twin is brought up to date where the access
///   begins and copied back (its depth plane drawn) where it ends
///   (`HostList::twin_declared`).
/// - A texture copied back for the title's code is copied when the list
///   closes (`HostList::texture_written`), in the lists that begin and that
///   end the access.
///
/// True if the list's bindings changed (the caller replays the title's).
pub(crate) fn declared(list: &crate::host::HostList, resource: crate::object::This, before: bool, after: bool) -> bool {
    const UNORDERED_ACCESS: u32 = 0x8;
    if before == after {
        if before && crate::texback::wanted(resource) {
            list.texture_written(resource);
            if !crate::resource::depth_and_unordered(resource) {
                crate::list::ensure_state(list, resource, UNORDERED_ACCESS);
            }
        }
        return false;
    }
    COUNTS[if after { 11 } else { 12 }].fetch_add(1, Relaxed);
    static SAID: AtomicU64 = AtomicU64::new(0);
    let say = SAID.fetch_add(1, Relaxed) < 48;
    if say {
        tracing::info!(resource = ?resource, kind = ?crate::resource::texture_kind(resource), begins = after,
            twin = crate::resource::depth_and_unordered(resource), back = crate::texback::wanted(resource),
            "GPU descriptors: the title declares unordered access to a texture whose writes are followed (the first 48)");
    }
    if crate::texback::wanted(resource) {
        list.texture_written(resource);
        if after && !crate::resource::depth_and_unordered(resource) {
            crate::list::ensure_state(list, resource, UNORDERED_ACCESS);
        }
    }
    let replay = crate::resource::depth_and_unordered(resource) && list.twin_declared(resource, after);
    if say {
        tracing::info!(resource = ?resource, replay, "GPU descriptors: the declaration is followed");
    }
    replay
}

/// The record key of record words `i` and `generation`.
fn key(words: [u32; 2]) -> u64 {
    u64::from(words[1]) << 32 | u64::from(words[0])
}

/// Bytes 12..32 of the record for `view`, named by `words` (its index and
/// generation): see the module.
pub(crate) fn resolve(
    view: &View, words: [u32; 2], engine: Option<&Arc<crate::pandora_engine_tex::Generation>>,
) -> crate::pandora_native_heap::publication::ViewInput {
    use crate::pandora_native_heap::{MetaRecord, publication::ViewInput};
    use victory_shader::emit::{
        RECORD_ADDRESS_HIGH_BITS, RECORD_ADDRESS_HIGH_SHIFT, RECORD_STRIDE_BITS, VIEW_INTEGER, VIEW_SIGNED, VIEW_STRIDE_BITS,
    };
    COUNTS[0].fetch_add(1, Relaxed);
    if (crate::pandora_engine_geo::active() || crate::pandora_engine_dynamic::enabled())
        && matches!(view, View::Placed(true, ..) | View::Unordered(..))
        && let Some((at, bytes)) = crate::descriptor::host::buffer_range(view)
    {
        crate::pandora_engine_geo::gpu_write(at as usize, bytes as usize);
        crate::pandora_engine_dynamic::gpu_write(at, bytes);
    }
    let address = crate::descriptor::host::view_address(view).unwrap_or(0);
    // The record's word: the stride (for a typed view, the bytes of an
    // element), the address's bits from 32 up, and the format kind.
    let word = {
        let word = crate::descriptor::host::stride_word(view);
        (word & VIEW_STRIDE_BITS).min(RECORD_STRIDE_BITS)
            | ((address >> 32) as u32 & RECORD_ADDRESS_HIGH_BITS) << RECORD_ADDRESS_HIGH_SHIFT
            | word & (VIEW_INTEGER | VIEW_SIGNED)
    };
    // The last byte of a buffer view (its length less one): accesses past it
    // read zeros, whatever the host's window holds there.
    let last = match *view {
        View::Constant(_, size) => size.saturating_sub(1),
        _ => crate::descriptor::host::buffer_range(view)
            .map_or(u32::MAX, |(_, len)| len.saturating_sub(1).min(u64::from(u32::MAX) - 1) as u32),
    };
    let tail = |index: u32, bias: u32| {
        ViewInput::new(key(words), index, MetaRecord { bias, address_low: address as u32, last, stride_high: word })
    };
    if let Some(engine) = engine {
        return tail(engine_view(view, key(words), engine).unwrap_or(0), 0);
    }
    if let View::Constant(at, size) = *view {
        // (constant buffer windows read rows: a view off 16 bytes would be read from the 16 below)
        if !at.is_multiple_of(16) && victory_shader::emit::constant_windows() {
            COUNTS[10].fetch_add(1, Relaxed);
            static ONCE: std::sync::Once = std::sync::Once::new();
            ONCE.call_once(|| tracing::warn!(at = format_args!("{at:#x}"), size, "GPU descriptors: a constant buffer off 16 bytes; its constant buffer window reads the 16 bytes below"));
        }
        return match span(at, size) {
            Some((index, bias)) => tail(index, bias),
            None => {
                miss(CONSTANT_OUTSIDE);
                tail(0, 0)
            }
        };
    }
    // A buffer view, raw, structured or typed, of placed memory or of a
    // buffer object: the host's one view of the native window it lies in,
    // and the bytes from there to its first, as a constant buffer (the
    // arenas make thousands at new addresses every frame). Not in native
    // memory, or not on an element of its buffer: a view of its own below
    // (never the null index).
    if last != u32::MAX {
        if crate::pandora_engine_geo::active() && matches!(view, View::Placed(false, ..) | View::Shader(..)) {
            if let Some((index, bias)) = geometry_window(view) {
                return tail(index, bias);
            }
            #[cfg(feature = "diagnostics")]
            if let Some((at, bytes)) = crate::descriptor::host::buffer_range(view) {
                crate::pandora_engine_geo::legacy_record(at, bytes);
            }
        }
        if let Some((index, bias)) = buffer_window(view) {
            return tail(index, bias);
        }
        miss(PLACED_OUTSIDE);
        // (Diagnostics: which they are. Such a view is of a host copy that
        // nothing brings up to date in this mode: a buffer of RAM-backed
        // memory read through one would be read as it was when the view
        // was made.)
        #[cfg(feature = "diagnostics")]
        {
            static SAID: AtomicU64 = AtomicU64::new(0);
            if SAID.fetch_add(1, Relaxed) < 32 {
                let range = crate::descriptor::host::buffer_range(view);
                let (at, len) = range.unwrap_or((address, 1));
                tracing::info!(
                    range = ?range.map(|(at, len)| format!("{at:#x}+{len:#x}")),
                    tr = crate::pandora_tr::buffer(at, len.max(1)).is_some(),
                    native = crate::pandora_unified::find(at, len.max(1)).is_some(),
                    "GPU descriptors: a buffer view with a view of its own, outside the windows (the first 32): {view:?}"
                );
            }
        }
    }
    if matches!(view, View::Sampler(_) | View::ConsoleSampler(_)) {
        return ViewInput::new(0, 0, MetaRecord { last: 0, ..MetaRecord::NONE });
    }
    let key = key(words);
    if let Some(slot) = read().views.get(&key) {
        #[cfg(feature = "diagnostics")]
        if slot.initializing {
            crate::pandora_texaudit::view_before_initialization(slot.index, key, view);
        }
        live::looked_up(slot.index);
        return tail(slot.index, 0);
    }
    // Made at the first record, wherever it is written: a record written
    // before the title made its shader-visible heap (staging heaps, boot)
    // must carry a real index too; its copies keep it (N164: null_index).
    let Some(host) = bindless_host() else {
        miss(NO_HEAP);
        return tail(0, 0);
    };
    let mut book = write();
    if let Some(slot) = book.views.get(&key) {
        #[cfg(feature = "diagnostics")]
        if slot.initializing {
            crate::pandora_texaudit::view_before_initialization(slot.index, key, view);
        }
        live::looked_up(slot.index);
        return tail(slot.index, 0);
    }
    let Some(index) = host.dynamic(1) else {
        miss(FULL);
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| tracing::warn!("GPU descriptors: the view heap is full; views read null"));
        return tail(0, 0);
    };
    live::begin(index);
    #[cfg(feature = "diagnostics")]
    crate::pandora_engine_tex::recycled_slot(index);
    book.views.insert(key, Slot {
        index, resources: [0; 2], engine: false,
        #[cfg(feature = "diagnostics")]
        initializing: crate::pandora_texaudit::active(),
    });
    if matches!(view, View::Placed(..)) {
        COUNTS[4].fetch_add(1, Relaxed);
    }
    // Made without the book's lock (making a view may make a host texture,
    // which takes the texture's). Lists that read the index are submitted
    // later.
    drop(book);
    make(&host, index, view, key, true);
    #[cfg(feature = "diagnostics")]
    if crate::pandora_texaudit::active()
        && let Some(slot) = write().views.get_mut(&key).filter(|slot| slot.index == index)
    {
        slot.initializing = false;
    }
    let revision = native_slot_changed(index);
    crate::pandora_native_heap::publication::host_view(view, key, index, revision);
    tail(index, 0)
}

/// A generation has native backing before its view is made. Build the slot
/// before publishing its index. The engine object owns
/// the image until replacement or release. The slot then keeps its own
/// reference through the published-record and GPU-reader gates.
fn engine_view(view: &View, key: u64, engine: &Arc<crate::pandora_engine_tex::Generation>) -> Option<u32> {
    let found = |book: &Book| {
        let index = book.views.get(&key)?.index;
        live::looked_up(index);
        Some(index)
    };
    if let Some(index) = found(&read()) {
        return Some(index);
    }
    let host = bindless_host()?;
    let mut book = write();
    if let Some(existing) = found(&book) {
        return Some(existing);
    }
    let index = host.dynamic(1)?;
    let pending = engine.awaiting_storage();
    if !host.make_engine_srv(index, view, engine) {
        host.release(host.id(), index, 1, true);
        return None;
    }
    book.engine_slots.insert(index, engine.clone());
    if pending {
        engine.remember_initial_slot(key, index, view);
    }
    let revision = native_slot_changed(index);
    crate::pandora_native_heap::publication::engine_view(view, key, index, revision, engine);
    live::begin(index);
    #[cfg(feature = "diagnostics")]
    crate::pandora_engine_tex::recycled_slot(index);
    #[cfg(feature = "diagnostics")]
    crate::pandora_texaudit::written(host.id(), index, crate::pandora_texaudit::State::CopyFence(engine.upload_ticket()));
    book.views.insert(key, Slot {
        index, resources: [0; 2], engine: true,
        #[cfg(feature = "diagnostics")]
        initializing: false,
    });
    Some(index)
}

pub(crate) fn complete_initial_texture(
    engine: &Arc<crate::pandora_engine_tex::Generation>,
    ready: Arc<crate::pandora_engine_tex::Generation>, slots: Vec<(u64, u32, View)>,
) {
    let ticket = ready.upload_ticket();
    engine.set_initial_ready(ready);
    if slots.is_empty() {
        return;
    }
    // Never overwrite live persistent descriptor slots before the COPY queue
    // upload for `ready` has completed on the GPU; batch ready flips in
    // `drain_shows()` so streaming threads do not churn `STATE.write()`.
    if ticket != 0 && crate::pandora_engine_upload::completed_ticket() < ticket {
        INITIAL_SHOWS.push(ticket, PendingInitial {
            engine: engine.clone(), slots,
        });
        return;
    }
    let Some(host) = bindless_host() else { return };
    let updates = apply_initial_slots(&host, vec![PendingInitial { engine: engine.clone(), slots }]);
    if !updates.is_empty() {
        crate::pandora_native_heap::publication::remake(updates);
    }
}

/// Publish the immutable generation's view in the record itself. Copies
/// of the record and arbitrary shader indices use the same host slot.
fn geometry_window(view: &View) -> Option<(u32, u32)> {
    let (at, bytes) = crate::descriptor::host::buffer_range(view)?;
    let elements = crate::descriptor::host::view_elements(view)?;
    let (generation, window, bias) = crate::pandora_engine_geo::views::resolve_buffer(at, bytes, elements)?;
    let buffer = generation.buffer();
    let raw = buffer.as_raw() as usize;
    if let Some(index) = lookup_cached_window(raw, window) {
        #[cfg(feature = "diagnostics")]
        crate::pandora_engine_geo::recorded_view(bytes);
        return Some((index, bias));
    }
    let key = (raw, window);
    {
        let book = read();
        if let Some(slot) = book.windows.get(&key) {
            let epoch = WINDOW_EPOCH.load(Acquire);
            let index = slot.look();
            drop(book);
            store_cached_window(epoch, raw, window, index);
            #[cfg(feature = "diagnostics")]
            crate::pandora_engine_geo::recorded_view(bytes);
            return Some((index, bias));
        }
    }
    let host = bindless_host()?;
    let mut book = write();
    let epoch = WINDOW_EPOCH.load(Acquire);
    if let Some(slot) = book.windows.get(&key) {
        let index = slot.look();
        drop(book);
        store_cached_window(epoch, raw, window, index);
        #[cfg(feature = "diagnostics")]
        crate::pandora_engine_geo::recorded_view(bytes);
        return Some((index, bias));
    }
    let index = host.dynamic(1)?;
    if !host.make_buffer_window(index, buffer, window) {
        host.release(host.id(), index, 1, true);
        return None;
    }
    crate::pandora_engine_upload::geometry_descriptor(generation.ticket);
    let mut slot = WindowSlot::new(index);
    let revision = native_slot_changed(index);
    crate::pandora_native_heap::publication::buffer_window(index, revision, buffer, generation.clone(), window, generation.ticket);
    slot._geometry = Some(generation);
    book.windows.insert(key, slot);
    book.geometry_indices.insert(index, key);
    drop(book);
    store_cached_window(epoch, raw, window, index);
    #[cfg(feature = "diagnostics")]
    crate::pandora_engine_geo::recorded_view(bytes);
    Some((index, bias))
}

/// A fixed table that already contains a native geometry record keeps its
/// generation even if the engine has since reused the title VA.
pub(crate) fn is_geometry_record(index: u32) -> bool {
    index != 0 && read().geometry_indices.contains_key(&index)
}

pub(crate) fn native_geometry(index: u32) -> Option<(Arc<crate::pandora_engine_geo::Generation>, BufferWindow)> {
    let book = read();
    let key = book.geometry_indices.get(&index)?;
    Some((book.windows.get(key)?._geometry.clone()?, key.1))
}

fn native_slot_changed(index: u32) -> u64 {
    crate::pandora_native_heap::publication::host_slot_changed(index)
}

pub(crate) fn native_texture(index: u32, words: [u32; 2]) -> Option<Arc<crate::pandora_engine_tex::Generation>> {
    let book = read();
    let slot = book.views.get(&key(words))?;
    (slot.index == index && slot.engine).then(|| book.engine_slots.get(&index).cloned()).flatten()
}

pub(crate) fn native_image(index: u32, words: [u32; 2]) -> Option<Arc<HostTexture>> {
    let book = read();
    let slot = book.views.get(&key(words))?;
    if slot.index != index || slot.engine {
        return None;
    }
    book.host.as_ref()?.0.texture_owner(index)
}

pub(crate) fn native_neutral(index: u32, words: [u32; 2], view: &View) -> Option<(ID3D12Resource, D3D12_SHADER_RESOURCE_VIEW_DESC)> {
    let book = read();
    let slot = book.views.get(&key(words))?;
    if slot.index != index || slot.engine {
        return None;
    }
    book.host.as_ref()?.0.neutral_owner(index, view)
}

/// An exact buffer slot carries the backing selected at descriptor creation.
pub(crate) fn buffer_owner(index: u32) -> Option<crate::descriptor::host::BufferOwner> {
    bindless_host()?.buffer_owner(index)
}

/// Makes host slot `index` the view `view` names, as a published table's
/// dynamic slot is made (placed textures through their host texture), and
/// returns the title textures it shows. A view of a texture the title
/// fills shows what the queue says ([`Filled`]): no host copy is made for
/// it here. `first`: the view is new (it is told to the queue); else it is
/// made again.
fn make(host: &HostHeap, index: u32, view: &View, key: u64, first: bool) -> [usize; 2] {
    COUNTS[1].fetch_add(1, Relaxed);
    let placed = crate::descriptor::host::placed_texture(view);
    let resolved = placed.as_ref().map_or(view, |p| &p.view);
    let resources = resolved.resources();
    if first && resources != [0; 2] {
        // Found by its textures from here on: before the queue hears of the
        // view, so that a copy shown from now reaches this slot ([`remake`]).
        let mut book = write();
        if let Some(slot) = book.views.get_mut(&key)
            && slot.index == index && !slot.engine
        {
            slot.resources = resources;
            for resource in resources.into_iter().filter(|&r| r != 0) {
                book.by_resource.entry(resource).or_default().push(key);
            }
        }
    }
    if resources[0] != 0 && crate::resource::engine_texture(resources[0] as This)
        && let Some(copy) = crate::resource::made_copy(resources[0] as This)
    {
        if !host.make_at_on(index, resolved, &copy) {
            host.make_stand_in(index, resolved);
        }
        return resources;
    }
    if let View::Shader(r, Some(desc)) = *resolved && r != 0
        && let Some(atlas) = crate::resource::glyph_atlas(r as This)
    {
        let atlas = atlas.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(copy) = atlas.as_ref() {
            host.make_at_on(index, resolved, copy);
        } else {
            host.make_at(index, &View::Shader(0, Some(desc)));
        }
        return resources;
    }
    let filled = match *resolved {
        View::Shader(r, _) if r != 0 && fills_from_title(r) => Some(r),
        _ => None,
    };
    let mut shown = match filled {
        Some(r) if first => {
            let level = match (&placed, view) {
                (Some(_), View::Placed(false, _, desc)) => crate::resource::first_mip(desc),
                _ => 0,
            };
            watch(r, level, key, index)
        }
        Some(r) => shows(r),
        None => Shown::Other,
    };
    loop {
        match &shown {
            Shown::Copy(copy) => {
                let book = read();
                if book.views.get(&key).is_none_or(|slot| slot.index != index || slot.engine) {
                    break;
                }
                if !host.make_at_on(index, resolved, copy) {
                    host.make_stand_in(index, resolved);
                }
            }
            Shown::StandIn => {
                let book = read();
                if book.views.get(&key).is_none_or(|slot| slot.index != index || slot.engine) {
                    break;
                }
                host.make_stand_in(index, resolved);
            }
            Shown::Other => {
                // (A neutral stand-in if the host cannot make it.)
                if !host.make_at(index, resolved)
                    && matches!(resolved, View::Shader(0, _) | View::Unordered(0, _, _))
                {
                    host.make_null(index);
                }
            }
        }
        // What the queue shows may have changed while the slot was made
        // (another thread's [`shown_now`] made it before this one did):
        // made again until the two agree.
        let Some(r) = filled else { break };
        let now = shows(r);
        let same = match (&shown, &now) {
            (Shown::Copy(a), Shown::Copy(b)) => Arc::ptr_eq(a, b),
            (Shown::StandIn, Shown::StandIn) | (Shown::Other, _) | (_, Shown::Other) => true,
            _ => false,
        };
        if same {
            break;
        }
        shown = now;
    }
    if first && filled.is_none() && resources[0] != 0
        && !crate::resource::engine_texture(resources[0] as This)
        && let Some(copy) = crate::resource::made_copy(resources[0] as This)
    {
        PENDING.lock().unwrap_or_else(|e| e.into_inner()).push(Arc::downgrade(&copy));
        ANY_PENDING.store(true, Relaxed);
    }
    resources
}

/// A buffer view (of placed memory, or of a buffer object): the host's view
/// of the native window it lies in, and the bytes from that view's first
/// byte to its own. A raw or a structured view (the host reads structured
/// views raw) is in a raw window; a typed view in a window of its format,
/// whose elements are its own (`victory_shader::emit::HeapWindow`: the
/// shader moves each access by the bias and keeps it inside the title's
/// view). `None`: the view is not in native memory, does not lie in one
/// window, violates the format's channel alignment, or has a counter:
/// it gets a view of its own
/// ([`make`]).
///
/// Typed views were made one per address and shape before, and kept for 600
/// frames after the title viewed the address anew: the arenas make hundreds
/// a frame, N214 held 205,000. And a structured view that began off 16
/// bytes of its buffer stayed structured on the host, which reads zeros
/// through the raw handle the shader now makes for it.
enum NativeBacking {
    Tr(Arc<HostTexture>),
    Shadow(Arc<crate::shadow::Shadow>),
}

impl NativeBacking {
    #[inline]
    fn buffer(&self) -> &ID3D12Resource {
        match self {
            Self::Tr(copy) => &copy.texture,
            Self::Shadow(shadow) => &shadow.buffer,
        }
    }

    #[inline]
    fn into_owner(self) -> Arc<dyn Send + Sync> {
        match self {
            Self::Tr(copy) => copy,
            Self::Shadow(shadow) => shadow,
        }
    }
}

fn buffer_window(view: &View) -> Option<(u32, u32)> {
    let unordered = match view {
        View::Placed(unordered, ..) => *unordered,
        View::Shader(..) => false,
        View::Unordered(_, 0, _) => true,
        _ => return None,
    };
    let (stride, raw_flag, pc_format) = crate::descriptor::host::view_elements(view)?;
    let raw = stride != 0 || raw_flag;
    // The bytes of an element of the window's view.
    let element = if raw { 4 } else { crate::resource::element(pc_format)?.0 };
    let (start, bytes) = crate::descriptor::host::buffer_range(view)?;
    let bytes = bytes.max(1);
    // An object view names its engine buffer even if a different TR
    // alias covers the same address. Take the owner before widening the view.
    let (backing, offset, left) = if let Some(copy) = crate::descriptor::host::tr_buffer_view(view) {
        let p = copy.tr.as_ref()?;
        let offset = start.checked_sub(p.address)?;
        let left = p.buffer_bytes_from(start)?;
        (NativeBacking::Tr(copy), offset, left)
    } else {
        let shadow = crate::shadow::find_native(start, bytes)?;
        let offset = shadow.offset(start);
        let left = shadow.left(start);
        (NativeBacking::Shadow(shadow), offset, left)
    };
    let (win_view, bias) = buffer_window_range(offset, bytes, left, element, pc_format, raw, unordered)?;
    let raw_ptr = backing.buffer().as_raw() as usize;
    if let Some(index) = lookup_cached_window(raw_ptr, win_view) {
        COUNTS[9].fetch_add(1, Relaxed);
        return Some((index, bias));
    }
    let key = (raw_ptr, win_view);
    {
        let book = read();
        if let Some(slot) = book.windows.get(&key) {
            let epoch = WINDOW_EPOCH.load(Acquire);
            let index = slot.look();
            drop(book);
            store_cached_window(epoch, raw_ptr, win_view, index);
            COUNTS[9].fetch_add(1, Relaxed);
            return Some((index, bias));
        }
    }
    let host = bindless_host()?;
    let mut book = write();
    let epoch = WINDOW_EPOCH.load(Acquire);
    if let Some(slot) = book.windows.get(&key) {
        let index = slot.look();
        drop(book);
        store_cached_window(epoch, raw_ptr, win_view, index);
        return Some((index, bias));
    }
    let index = host.dynamic(1)?;
    let buffer = backing.buffer().clone();
    if !host.make_buffer_window(index, &buffer, win_view) {
        host.release(host.id(), index, 1, true);
        return None;
    }
    let revision = native_slot_changed(index);
    crate::pandora_native_heap::publication::buffer_window(index, revision, &buffer, backing.into_owner(), win_view, 0);
    book.windows.insert(key, WindowSlot::new(index));
    drop(book);
    store_cached_window(epoch, raw_ptr, win_view, index);
    COUNTS[9].fetch_add(1, Relaxed);
    Some((index, bias))
}

fn buffer_window_range(
    offset: u64, bytes: u64, left: u64, element: u64, format: u32, raw: bool, unordered: bool,
) -> Option<(BufferWindow, u32)> {
    if bytes == 0 || bytes > left || element == 0 {
        return None;
    }
    if !raw && !offset.is_multiple_of(1 << element.trailing_zeros()) {
        return None;
    }
    // A typed buffer view holds at most 2^27 elements.
    let size = WINDOW.min(element << 27) / (2 * element) * (2 * element);
    // Raw D3D12 views use aligned dword ranges with a byte bias. A typed
    // view's bias is counted in whole elements by the shader, so its
    // window starts on the same element grid as the engine's exact range.
    let phase = if raw { 0 } else { offset % element };
    let window = (offset - phase) / (size / 2) * (size / 2) + phase;
    let bias = u32::try_from(offset - window).ok()?;
    let window_len = size.min(left.checked_add(u64::from(bias))?) / element * element;
    if bytes > window_len.saturating_sub(u64::from(bias)) {
        return None;
    }
    Some((BufferWindow {
        offset: window,
        count: (window_len / element) as u32,
        format: if raw { 39 } else { format },
        raw,
        unordered,
    }, bias))
}

/// The span view and bias of a constant buffer of `size` bytes at `at`, in
/// native memory (a TR buffer or a GPU-resident copy).
fn span(at: u64, size: u32) -> Option<(u32, u32)> {
    let (backing, offset) = if let Some(copy) = crate::pandora_tr::buffer(at, u64::from(size.max(1))) {
        let offset = copy.tr.as_ref()?.offset(at);
        (NativeBacking::Tr(copy), offset)
    } else {
        let shadow = crate::shadow::find_native(at, u64::from(size.max(1)))?;
        let offset = shadow.offset(at);
        (NativeBacking::Shadow(shadow), offset)
    };
    let window = offset / (WINDOW / 2);
    let start = window * (WINDOW / 2);
    let bias = u32::try_from(offset - start).ok()?;
    let raw_ptr = backing.buffer().as_raw() as usize;
    if let Some(index) = lookup_cached_span(raw_ptr, window) {
        COUNTS[2].fetch_add(1, Relaxed);
        return Some((index, bias));
    }
    let id = (raw_ptr, window);
    {
        let book = read();
        if let Some(slot) = book.spans.get(&id) {
            let epoch = WINDOW_EPOCH.load(Acquire);
            let index = slot.look();
            drop(book);
            store_cached_span(epoch, raw_ptr, window, index);
            COUNTS[2].fetch_add(1, Relaxed);
            return Some((index, bias));
        }
    }
    let host = bindless_host()?;
    let mut book = write();
    let epoch = WINDOW_EPOCH.load(Acquire);
    if let Some(slot) = book.spans.get(&id) {
        let index = slot.look();
        drop(book);
        store_cached_span(epoch, raw_ptr, window, index);
        return Some((index, bias));
    }
    let buffer = backing.buffer().clone();
    let windows = constant_windows(&buffer, start);
    let index = host.dynamic(1 + windows)?;
    if !host.make_raw_span(index, &buffer, start, WINDOW)
        || windows != 0 && !host.make_constant_windows(index + 1, &buffer, start, windows)
    {
        host.release(host.id(), index, 1 + windows, true);
        return None;
    }
    book.spans.insert(id, WindowSlot::of(index, 1 + windows));
    drop(book);
    store_cached_span(epoch, raw_ptr, window, index);
    let revision = native_slot_changed(index);
    // SAFETY: the span owns this live buffer and make_raw_span accepted it.
    let width = unsafe { buffer.GetDesc().Width };
    let view = BufferWindow { offset: start, count: ((width - start).min(WINDOW) / 4) as u32, format: 39, raw: true, unordered: false };
    crate::pandora_native_heap::publication::buffer_window(index, revision, &buffer, backing.into_owner(), view, 0);
    COUNTS[2].fetch_add(1, Relaxed);
    Some((index, bias))
}

/// How many constant buffer windows follow the span view of `buffer` from
/// byte `start` (`victory_shader::emit::constant_windows`; 0 with the switch
/// off): one every `1 << CBV_WINDOW_SHIFT` bytes of the span, up to the
/// buffer's end. A translated shader reads the constant buffer a record
/// names at slot `index + 1 + (bias >> CBV_WINDOW_SHIFT)`, from row
/// `(bias & mask) >> 4` on, whatever the span: every span view has them.
fn constant_windows(buffer: &windows::Win32::Graphics::Direct3D12::ID3D12Resource, start: u64) -> u32 {
    if !victory_shader::emit::constant_windows() {
        return 0;
    }
    // SAFETY: a live buffer.
    window_count(unsafe { buffer.GetDesc().Width }, start)
}

/// The constant buffer windows of a span from byte `start` of a buffer of
/// `width` bytes ([`constant_windows`]).
fn window_count(width: u64, start: u64) -> u32 {
    let bytes = WINDOW.min(width.saturating_sub(start));
    bytes.div_ceil(1 << victory_shader::emit::CBV_WINDOW_SHIFT) as u32
}

/// The title released `resource`: its views' indices are given back after
/// [`RETIRE_FRAMES`].
pub(crate) fn forget(resource: usize) {
    if !active() {
        return;
    }
    {
        let mut filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
            filled.untrack(resource);
    }
    if !read().by_resource.contains_key(&resource) {
        return;
    }
    let frame = crate::frame::current();
    let mut book = write();
    let Some(keys) = book.by_resource.remove(&resource) else { return };
    for key in keys {
        if let Some(slot) = book.views.remove(&key) {
            native_slot_changed(slot.index);
            unlink(&mut book, key, slot.resources);
        book.retired.push_back(Retired { due: frame + RETIRE_FRAMES, pass: 0, fence: None, key, slot });
        }
    }
    let released = retire_due(&mut book);
    drop(book);
    drop(released);
}

/// Views [`retire_due`] put back in the book, to be told to the queue again
/// ([`told_again`]).
static BACK: std::sync::Mutex<Vec<(u64, u32)>> = std::sync::Mutex::new(Vec::new());

/// Views [`retire_due`] put back in the book are told to the queue again
/// (their texture may have been let go meanwhile). On the sweep's thread
/// alone: a view is made with the tables of resources and views free, and
/// the title's thread that releases a resource ([`forget`]) holds them.
fn told_again() {
    let back = std::mem::take(&mut *BACK.lock().unwrap_or_else(|e| e.into_inner()));
    if back.is_empty() {
        return;
    }
    COUNTS[8].fetch_add(back.len() as u64, Relaxed);
    let Some(host) = read().host.as_ref().map(|(host, _, _)| host.clone()) else { return };
    let mut updates = Vec::new();
    for (key, index) in back {
        if let Some(view) = crate::descriptor::view_of_key(key) {
            make(&host, index, &view, key, true);
            updates.extend(crate::pandora_native_heap::publication::replace_host_view(&view, key, index));
        }
    }
    crate::pandora_native_heap::publication::remake(updates);
}

/// Takes `key` out of the lists of the textures its view showed.
fn unlink(book: &mut Book, key: u64, resources: [usize; 2]) {
    for resource in resources.into_iter().filter(|&r| r != 0) {
        if let Some(keys) = book.by_resource.get_mut(&resource) {
            keys.retain(|&k| k != key);
            if keys.is_empty() {
                book.by_resource.remove(&resource);
            }
        }
    }
}

/// Gives back the slots taken out of the book whose time has come: made
/// null, then free. One the sweep took out goes only if a whole pass since
/// found no record naming it either; one a record names again is put back
/// (a record written late by a thread that had looked its key up before).
/// The keys put back wait in [`BACK`] for their views to be told again.
fn retire_due(book: &mut Book) -> Vec<Arc<crate::pandora_engine_tex::Generation>> {
    let frame = crate::frame::current();
    let pass = live::pass();
    let mut back = Vec::new();
    let Some((host, _, _)) = book.host.clone() else { return Vec::new() };
    let mut again = Vec::new();
    let mut released = Vec::new();
    while book.retired.front().is_some_and(|r| r.due <= frame) {
        let mut r = book.retired.pop_front().expect("front");
        if r.pass != 0 {
            if live::last(r.slot.index) >= r.pass {
                if book.views.contains_key(&r.key) {
                    // The key has a slot of its own again: this one waits
                    // until no record names it.
                    again.push(Retired { due: frame + RETIRE_FRAMES, pass, fence: None, ..r });
                } else {
                    // (Its textures are noted again when it is told to
                    // the queue: `told_again`.)
                    book.views.insert(r.key, Slot { resources: [0; 2], ..r.slot });
                    if !r.slot.engine {
                        back.push((r.key, r.slot.index));
                    }
                }
                continue;
            }
            if pass < r.pass + 2 {
                again.push(Retired { due: frame + 1, ..r });
                continue;
            }
        }
        if !slot_complete(&mut r.fence) {
            again.push(Retired { due: frame + 1, ..r });
            continue;
        }
        let_go(r.key, r.slot.index);
        native_slot_changed(r.slot.index);
        host.make_null(r.slot.index);
        host.release(host.id(), r.slot.index, 1, true);
        if r.slot.engine && let Some(generation) = book.engine_slots.remove(&r.slot.index) {
            released.push(generation);
        }
        COUNTS[5].fetch_add(1, Relaxed);
    }
    book.retired.extend(again);
    if !back.is_empty() {
        BACK.lock().unwrap_or_else(|e| e.into_inner()).append(&mut back);
    }
    // The slot and its GPU readers are already done. Releasing the last
    // generation reference can reenter this book through Resource::drop.
    released
}

/// A scan can establish that no published record names a slot. Previously
/// recorded draws can still contain that index until their packets retire.
fn slot_complete(fence: &mut Option<u64>) -> bool {
    let fence = *fence.get_or_insert_with(crate::host::retirement_watermark);
    crate::host::submissions().1 >= fence
}

/// The sweep's pass `pass` has ended ([`live`]): the views whose slot no
/// record named during it are taken out of the book (a record written from
/// here on gets a slot of its own), their slots to be given back
/// ([`retire_due`]), and the queue is told ([`let_go`]).
fn collect(pass: u32) {
    let frame = crate::frame::current();
    let dead: Vec<u64> = {
        let book = read();
        book.views.iter().filter(|(_, slot)| live::last(slot.index) < pass).map(|(&key, _)| key).collect()
    };
    let mut gone = 0;
    // (A few hundred at a time: the record writer waits for this lock.)
    for keys in dead.chunks(512) {
        let mut book = write();
        for &key in keys {
            let Some(slot) = book.views.get(&key).copied() else { continue };
            if live::last(slot.index) >= pass {
                continue;
            }
            book.views.remove(&key);
            unlink(&mut book, key, slot.resources);
            book.retired.push_back(Retired { due: frame + RETIRE_FRAMES, pass, fence: None, key, slot });
            gone += 1;
        }
    }
    let released = {
        let mut book = write();
        let released = retire_due(&mut book);
        if let Some((host, _, _)) = book.host.clone() {
            WINDOW_EPOCH.fetch_add(1, SeqCst);
            let Book { windows, spans, geometry_indices, .. } = &mut *book;
            let mut retain = |slot: &mut WindowSlot| {
                if !slot.expired(live::last(slot.index), pass, frame) {
                    return true;
                }
                if slot._geometry.is_some() && !slot_complete(&mut slot.fence) {
                    return true;
                }
                if slot._geometry.is_some() {
                    geometry_indices.remove(&slot.index);
                }
                native_slot_changed(slot.index);
                host.make_null(slot.index);
                host.release(host.id(), slot.index, slot.count, true);
                COUNTS[5].fetch_add(1, Relaxed);
                false
            };
            windows.retain(|_, slot| retain(slot));
            spans.retain(|_, slot| retain(slot));
            WINDOW_EPOCH.fetch_add(1, Release);
        }
        released
    };
    drop(released);
    COUNTS[6].fetch_add(gone, Relaxed);
    told_again();
}

/// The state a texture with resource flags `flags` rests in between passes
/// (see the module).
pub(crate) fn rest_state(flags: u32) -> u32 {
    const DEPTH: u32 = 0x2;
    const UNORDERED: u32 = 0x4;
    const ALL_SHADER_RESOURCE: u32 = 0x40 | 0x80;
    let state = if flags & DEPTH != 0 {
        0x20 | ALL_SHADER_RESOURCE
    } else if flags & UNORDERED != 0 {
        0x8
    } else {
        ALL_SHADER_RESOURCE
    };
    crate::host::legal_for(flags, state)
}

/// Brings title texture `resource`'s host copy, if it has one, to rest in
/// `list` (a pass left it).
pub(crate) fn rest(list: &crate::host::HostList, resource: This) {
    let Some(copy) = crate::resource::made_copy(resource) else { return };
    rest_copy(list, copy);
}

fn rest_copy(list: &crate::host::HostList, copy: Arc<HostTexture>) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RESOURCE_STATES as State;
    let state = rest_state(copy.flags());
    if let Some((texture, before, state)) = list.transition_copy(copy, state) {
        let barrier = crate::host::transition(texture, State(before as i32), State(state as i32));
        // SAFETY: this list is open and owns the state entry for the copy.
        unsafe { crate::barstat::rb(&list.list, &[barrier]) };
    }
    COUNTS[7].fetch_add(1, Relaxed);
}

/// Title texture `resource` leaves a pass that wrote it (a change of
/// targets, a dispatch after draws): it rests where shaders read it.
pub(crate) fn pass_end(list: &crate::host::HostList, resource: crate::object::This) {
    rest(list, resource);
}

/// `VICTORY_GPU_DESCRIPTORS_VERIFY=1` (diagnostics builds): one bind in
/// [`VERIFY_EVERY`] checks the records its tables hold.
#[cfg(feature = "diagnostics")]
pub(crate) fn verifying() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    static N: AtomicU64 = AtomicU64::new(0);
    *ON.get_or_init(|| std::env::var("VICTORY_GPU_DESCRIPTORS_VERIFY").is_ok_and(|v| v.trim() == "1"))
        && N.fetch_add(1, Relaxed) % VERIFY_EVERY == 0
}

#[cfg(feature = "diagnostics")]
const VERIFY_EVERY: u64 = 64;

/// Verify findings by reason: not a view record (no tag: stale bytes, a
/// freelist link, garbage), a view whose resource is gone, a host index the
/// book does not give this view (written by someone else, or from another
/// index space), the null index for a live view, a texture without a host
/// copy, a texture in no readable state for this list, records checked.
#[cfg(feature = "diagnostics")]
static VERIFIED: [AtomicU64; 8] = [const { AtomicU64::new(0) }; 8];
#[cfg(feature = "diagnostics")]
const REASONS: [&str; 7] = ["untagged", "resource_gone", "foreign_index", "null_index", "no_host_copy", "unreadable_state", "stand_in"];

/// Checks the record at `at` (table `table` of title heap `heap`), which a
/// shader of the bind reads as `kind`, against what the book and the legacy
/// translation say of it; mismatches are logged (the first 64 by reason).
#[cfg(feature = "diagnostics")]
pub(crate) fn verify(list: &crate::host::HostList, heap: u64, table: u64, at: u64) {
    // SAFETY: a record slot of a title view heap the bind names.
    let words = unsafe { (at as *const [u32; 8]).read_unaligned() };
    VERIFIED[7].fetch_add(1, Relaxed);
    let report = |reason: usize, detail: String| {
        static SAID: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];
        VERIFIED[reason].fetch_add(1, Relaxed);
        if SAID[reason].fetch_add(1, Relaxed) < 64 {
            tracing::warn!(reason = REASONS[reason], record = format_args!("{at:#x}"), table = format_args!("{table:#x}"),
                heap = format_args!("{heap:#x}"), index = words[3], bias = words[4], words = ?words, "GPU descriptors verify: {detail}");
        }
    };
    if words[0] != u32::from_le_bytes(*b"vVIE") {
        if words != [0; 8] {
            report(0, "not a view record".into());
        }
        return;
    }
    let key = key([words[1], words[2]]);
    let Some(view) = crate::descriptor::view_of_key(key) else {
        report(1, "the view's resource is gone".into());
        return;
    };
    let book = read();
    let windowed = matches!(&view, View::Placed(_, r, _) if r[0] == 1)
        || matches!(&view, View::Shader(_, Some(r)) | View::Unordered(_, _, Some(r)) if r[1] == 1);
    let expected = match &view {
        View::Constant(..) => book.spans.values().any(|slot| slot.index == words[3]).then_some(words[3]),
        _ if windowed => book.windows.values().map(|slot| slot.index)
            .chain(book.views.get(&key).map(|slot| slot.index))
            .any(|i| i == words[3]).then_some(words[3]),
        _ => book.views.get(&key).map(|slot| slot.index),
    };
    drop(book);
    if words[3] == 0 {
        report(3, format!("a live view reads the null index: {view:?}"));
        return;
    }
    if expected != Some(words[3]) {
        report(2, format!("the book gives this view {expected:?}: {view:?}"));
        return;
    }
    // A slot still showing the neutral stand-in: the view's texture never
    // got the host copy that `remake` would show.
    let host = read().host.as_ref().map(|(host, _, _)| host.clone());
    if host.is_some_and(|host| host.shows_stand_in(words[3])) {
        let placed = crate::descriptor::host::placed_texture(&view).map(|p| p.view);
        let resource = match placed.as_ref().unwrap_or(&view) {
            View::Shader(r, _) => *r,
            _ => 0,
        };
        let copy = resource != 0 && crate::resource::made_copy(resource as crate::object::This).is_some();
        report(6, format!("a slot shows the neutral stand-in (resource {resource:#x}, host copy {copy}, resolved {placed:?}): {view:?}"));
        return;
    }
    if let View::Shader(r, _) | View::Unordered(r, _, _) = view
        && r != 0
        && crate::resource::buffer_bytes(r as crate::object::This).is_none()
    {
        let Some(copy) = crate::resource::made_copy(r as crate::object::This) else {
            report(4, format!("a texture without a host copy: {view:?}"));
            return;
        };
        if copy.tr.is_none()
            && let Some(state) = list.state_of(&copy)
        {
            const READABLE: u32 = 0x8 | 0x20 | 0x40 | 0x80;
            if state & READABLE == 0 {
                report(5, format!("a texture in state {state:#x} in this list (flags {:#x}, tr {}): {view:?}",
                    copy.flags(), copy.tr.is_some()));
            }
        }
    }
}

/// At a bind: the filled textures due are brought up to date (once a frame,
/// on the first list that binds), and textures whose views were made since
/// are brought to rest in `list`, once each.
pub(crate) fn settle(list: &crate::host::HostList) {
    if !active() {
        return;
    }
    if ANY_PENDING.swap(false, Relaxed) {
        let mut pending = std::mem::take(&mut *PENDING.lock().unwrap_or_else(|e| e.into_inner()));
        pending.sort_unstable_by_key(|copy| copy.as_ptr() as usize);
        pending.dedup_by(|a, b| a.ptr_eq(b));
        for copy in pending.into_iter().filter_map(|copy| copy.upgrade()) {
            rest_copy(list, copy);
        }
    }
    drain_shows();
    let frame = crate::frame::current();
    if FILLED_FRAME.swap(frame, Relaxed) != frame {
        let started = std::time::Instant::now();
        refresh_filled(list, frame);
        FILL_COUNTS[7].fetch_add(started.elapsed().as_micros() as u64, Relaxed);
    }
}

/// Most filled textures taken from the queue in one frame, and the time and
/// bytes their uploads may take: the rest stay due for the next frames (the
/// world's first frames make tens of thousands due at once). Brand-new textures
/// still showing the neutral stand-in run ahead of periodic rechecks under a
/// higher initial budget so models do not stay white across turns.
const FILL_MOST: usize = 4096;
const FILL_TIME: std::time::Duration = std::time::Duration::from_millis(6);
const FILL_INITIAL_TIME: std::time::Duration = std::time::Duration::from_millis(24);
const FILL_BYTES: u64 = 256 << 20;

/// Refresh CPU-authored planes at their frame boundary. The
/// decoder can write through a mapping after its pages were published, as
/// in N237 (the luma reported a valid page signature while the movie ran).
/// These writes must be observed even if the streaming queue is backed up.
fn refresh_cpu_written(list: &crate::host::HostList) {
    use crate::texture::CpuTexture;
    let pending: Vec<_> = {
        let filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
        filled.cpu_written.iter().filter_map(|(&r, &kind)| {
            if kind == CpuTexture::Producer {
                return None;
            }
            let w = filled.tracked.get(&r)?;
            Some((r, w.at, w.len, w.first, w.shown.as_ref().map(|copy| copy.serial)))
        }).collect()
    };
    for (r, at, len, first, shown) in pending {
        let Some(resource) = crate::resource::hold_texture(r as This) else { continue };
        let this = resource.get();
        if crate::resource::producer_sampled(this) {
            continue;
        }
        if crate::texture::is_host_written(r) {
            shown_now(r, None);
        } else if crate::texture::mapped_bytes(at as *const u8, len as usize) >= len {
            crate::texture::UPLOAD_STAGED.set(false);
            crate::texture::upload_cpu_written(list, this, first);
            if crate::texture::UPLOAD_STAGED.get()
                && let Some(copy) = crate::resource::made_copy(this)
            {
                crate::list::ensure_state(list, this, rest_state(copy.flags()));
                if shown != Some(copy.serial) {
                    show_after(list, r, copy);
                }
            }
        }
    }
}

/// The filled textures due at `frame` ([`Filled`]), in `list`.
fn refresh_filled(list: &crate::host::HostList, frame: u64) {
    #[cfg(feature = "diagnostics")]
    let _trace = crate::cpu_frame::span(crate::cpu_frame::Event::Resource, 0, 0);
    refresh_cpu_written(list);
    let mut notices = std::mem::take(&mut *NOTICES.lock().unwrap_or_else(|e| e.into_inner()));
    join_notices(&mut notices);
    let (due, aliased) = {
        let mut filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
        let mut made_due = 0u64;
        let mut hit = Vec::new();
        for (start, end) in notices {
            let from = start.saturating_sub(filled.longest_small);
            hit.clear();
            hit.extend(
                filled
                    .spans
                    .range(from..end)
                    .flat_map(|(_, list)| list.iter().copied())
                    .filter(|r| filled.tracked.get(r).is_some_and(|w| w.at.saturating_add(w.len) > start)),
            );
            for &(at, span_end, r) in &filled.large_spans {
                if at < end && span_end > start {
                    hit.push(r);
                }
            }
            for &r in &hit {
                made_due += 1;
                filled.set_due(r, frame, true);
            }
        }
        FILL_COUNTS[3].fetch_add(made_due, Relaxed);
        // `sampled::consume_readback` intersects marked slots with `STALE_SLOTS`
        // and pushes hits into `REWRITTEN`; API writes into `STALE_SLOTS` push
        // into `REWRITTEN` as well (`written`). Only scan `filled.stale` once on
        // the initial warm-up transition if any slot became stale beforehand.
        let marks = crate::sampled::consumed_frame();
        let prev_marks = MARKS_SEEN.swap(marks, Relaxed);
        let mut read: Vec<usize> = Vec::new();
        if prev_marks == 0 && marks != 0 && !filled.stale.is_empty() {
            read = filled.stale.iter().copied().filter(|&r| filled.wanted(r, frame)).collect();
        }
        for index in std::mem::take(&mut *REWRITTEN.lock().unwrap_or_else(|e| e.into_inner())) {
            read.extend(filled.by_slot.get(&index).copied().filter(|r| filled.stale.contains(r)));
        }
        for r in read {
            if filled.set_stale(r, false) {
                FILL_COUNTS[13].fetch_add(1, Relaxed);
                filled.set_due(r, frame, true);
            }
        }
        let mut due: Vec<(usize, Watched, bool)> = filled
            .due
            .range(..(frame + 1, 0))
            .take(FILL_MOST)
            .filter_map(|&(_, r)| Some((r, filled.tracked.get(&r)?.clone(), filled.wanted(r, frame))))
            .collect();
        // Prioritize untextured stand-ins ahead of periodic rechecks of already-shown textures.
        due.sort_by_key(|(_, w, _)| w.shown.is_some());
        (due, filled.aliased.clone())
    };
    // Views over a texture the host writes, in another format: copied from
    // it on the card when it was used since (`crate::texture::alias` asks).
    // (None is expected: the title's are R9G9B9E5 views of R32_UINT textures,
    // which are the textures themselves, `crate::resource::packed_light_writer`.
    // A copy made here is made once a frame, before the frame writes its
    // source: such a view shows the frame before.)
    if !aliased.is_empty() {
        static ONCE: std::sync::Once = std::sync::Once::new();
        ONCE.call_once(|| {
            tracing::error!(views = aliased.len(), "GPU descriptors: views of textures the host writes, in a format the host does not cast to: copied once a frame, they show the frame before")
        });
    }
    for &r in &aliased {
        if let Some(resource) = crate::resource::hold_texture(r as This)
            && let Some(source) = crate::resource::alias_of(resource.get())
        {
            crate::texture::alias(list, resource.get(), source.get());
        }
    }
    let started = std::time::Instant::now();
    // Parallel pre-check of `mapped_bytes` + `texture::unchanged` for the
    // read-only unchanged fast path (`LOOK_BYTES` per frame), keeping the
    // exact same `LOOK_FRAMES` / `LOOK_BYTES` semantics while offloading
    // kernel probes and 4 MiB of texture hashing off the recording thread.
    let prechecked: Vec<Option<(u64, bool)>> = if due.len() >= 8 {
        let mut eligible = Vec::new();
        let mut budget = 0u64;
        for (idx, (_, w, wanted)) in due.iter().enumerate() {
            if !*wanted || w.shown.is_none() || w.grow || budget >= LOOK_BYTES {
                continue;
            }
            budget = budget.saturating_add(w.len);
            eligible.push(idx);
        }
        let mut results: Vec<Option<(u64, bool)>> = vec![None; due.len()];
        if eligible.len() >= 4 {
            let slots: Vec<std::sync::Mutex<Option<(u64, bool)>>> =
                (0..eligible.len()).map(|_| std::sync::Mutex::new(None)).collect();
            crate::shadow::wide_each_scoped(eligible.len(), 4, &|lo, hi| {
                for pos in lo..hi {
                    let (r, ref w, _) = due[eligible[pos]];
                    let Some(resource) = crate::resource::hold_texture(r as This) else { continue };
                    let this = resource.get();
                    if crate::texture::is_host_written(r) || crate::resource::gpu_resident(this) {
                        continue;
                    }
                    let mapped = crate::texture::mapped_bytes(w.at as *const u8, w.len as usize);
                    let same = if mapped >= w.len
                        && crate::pandora_unified::find(w.at, w.len).is_none()
                        && crate::resource::made_copy(this).is_some_and(|copy| {
                            w.shown.as_ref().is_some_and(|shown| Arc::ptr_eq(shown, &copy))
                                && copy.streamed.is_none()
                        })
                    {
                        crate::texture::unchanged(this, w.first)
                    } else {
                        false
                    };
                    *slots[pos].lock().unwrap_or_else(|e| e.into_inner()) = Some((mapped, same));
                }
            });
            for (idx, slot) in eligible.into_iter().zip(slots) {
                results[idx] = slot.into_inner().unwrap_or_else(|e| e.into_inner());
            }
        }
        results
    } else {
        Vec::new()
    };
    let mut bytes = 0u64;
    // (texture, when due again, looks, fingerprint, whether a grown copy was asked for)
    let mut next = Vec::with_capacity(due.len());
    let asked: FastMap<usize, u32> = due.iter().map(|(r, w, _)| (*r, w.asks)).collect();
    let mut gone: Vec<usize> = Vec::new();
    let mut to_alias: Vec<usize> = Vec::new();
    let mut unread: FastSet<usize> = FastSet::default();
    let mut taken = 0usize;
    let mut looked = 0u64;
    let is_shown = |w: &Watched, copy: &Arc<HostTexture>| w.shown.as_ref().is_some_and(|shown| Arc::ptr_eq(shown, copy));
    for (idx, (r, w, wanted)) in due.iter().enumerate() {
        let (r, wanted) = (*r, *wanted);
        let limit = if w.shown.is_none() { FILL_INITIAL_TIME } else { FILL_TIME };
        if started.elapsed() > limit || bytes > FILL_BYTES {
            break;
        }
        taken += 1;
        let Some(resource) = crate::resource::hold_texture(r as This) else { continue };
        let this = resource.get();
        if crate::texture::seed_pending(list, this) {
            if let Some(copy) = crate::resource::made_copy(this).filter(|copy| !is_shown(w, copy)) {
                show_after(list, r, copy);
            }
            next.push((r, u64::MAX, 0, 0, false));
            continue;
        }
        if crate::resource::alias_of(this).is_some_and(|source| crate::texture::alias(list, this, source.get())) {
            if let Some(copy) = crate::resource::made_copy(this).filter(|copy| !is_shown(w, copy)) {
                show_after(list, r, copy);
            }
            to_alias.push(r);
            continue;
        }
        if crate::texture::is_host_written(r) || crate::resource::gpu_resident(this) {
            // The host's own contents (it copied into it), or native: shown
            // as it is, and nothing to bring up to date until a view is
            // made again.
            shown_now(r, None);
            gone.push(r);
            continue;
        }
        let pre = prechecked.get(idx).copied().flatten();
        let mapped = match pre {
            Some((m, _)) => m,
            None => crate::texture::mapped_bytes(w.at as *const u8, w.len as usize),
        };
        if mapped == 0 {
            // Not mapped (streamed out, or not in yet): retry untextured
            // stand-ins briefly in case a map notice raced with view creation.
            FILL_COUNTS[4].fetch_add(1, Relaxed);
            if w.shown.is_none() && w.looks < 4 {
                next.push((r, frame + 15, w.looks.saturating_add(1), 0, false));
            } else {
                next.push((r, u64::MAX, 0, 0, false));
            }
            continue;
        }
        // Shown by a host copy and not wanted (no record of a view of it
        // written lately, no shader reading it): left as it is, and due
        // again when a shader reads it or such a record is written. (A
        // first upload waits for nothing: a texture just streamed in is
        // on the card before the draw that shows it first.)
        if !wanted && w.shown.is_some() {
            FILL_COUNTS[12].fetch_add(1, Relaxed);
            unread.insert(r);
            next.push((r, u64::MAX, 0, 0, false));
            continue;
        }
        let whole = mapped >= w.len;
        // The host copy with the levels its views show: one without them
        // gives way now (the views go on showing it), and the upload below
        // makes and fills the one that has them.
        crate::resource::wanted_level(this, w.first);
        if w.grow {
            crate::resource::grow_now(this);
        }
        let current = crate::resource::made_copy(this);
        let held = current.as_ref().is_some_and(|copy| is_shown(w, copy));
        // Reserved tile owners retain their mapping generation across
        // notices for neighbouring pages.
        let pages = if whole && current.as_ref().is_some_and(|copy| copy.streamed.is_some()) {
            crate::pandora_pagetiles::signature(w.at as usize, w.len as usize)
        } else { None };
        if held && pages.is_some() && pages == w.streamed_pages {
            // (Nothing to look at until the runtime tells of its pages again.)
            FILL_COUNTS[2].fetch_add(1, Relaxed);
            next.push((r, u64::MAX, 0, 0, true));
            continue;
        }
        // Memory the runtime cannot vouch for, with nothing to tell of a
        // write to it: compared whole with what the host copy holds, now
        // (a notice, a reader come back) and periodically from here on.
        // (Native memory is not read back: uploaded again by
        // the schedule below.)
        let native = crate::pandora_unified::find(w.at, w.len).is_some();
        if whole && held && pages.is_none() && !native && !w.grow {
            if looked >= LOOK_BYTES {
                FILL_COUNTS[5].fetch_add(1, Relaxed);
                // A budget deferral says nothing about content stability.
                next.push((r, frame + 1, w.looks, w.print, false));
                continue;
            }
            looked += w.len;
            let same = match pre {
                Some((_, s)) => s,
                None => crate::texture::unchanged(this, w.first),
            };
            if same {
                FILL_COUNTS[if w.print != 0 { 1 } else { 2 }].fetch_add(1, Relaxed);
                let (wait, looks, print) = unchanged_schedule(w.print, w.looks);
                next.push((r, frame + wait, looks, print, true));
                continue;
            }
        }
        // Uploaded as a texture picked by index: its staging buffer is let go
        // once recorded (the list holds it), so no submission checks it again.
        crate::texture::PICKING.set(Some(if whole { u64::MAX } else { mapped }));
        crate::texture::UPLOAD_STAGED.set(false);
        if !held && pages.is_some() {
            bytes += crate::texture::upload_streaming(list, this, w.first);
        } else {
            crate::texture::upload_from(list, this, w.first);
            if let Some((staged, _)) = crate::texture::staged(this, false) {
                bytes += staged;
            }
            crate::texture::unstage(this);
        }
        crate::texture::PICKING.set(None);
        let copy = crate::resource::made_copy(this).filter(|copy| copy.flags() & 0x7 == 0);
        let (Some(copy), true) = (copy, crate::texture::UPLOAD_STAGED.get()) else {
            // The host refused it, or nothing was recorded (no console
            // layout, no staging buffer): asked again much later; its views
            // go on showing what they show.
            next.push((r, frame + crate::draw::RECHECK_FRAMES[4], 0, 0, false));
            continue;
        };
        // The upload leaves it to be read.
        crate::list::ensure_state(list, this, rest_state(copy.flags()));
        if !is_shown(w, &copy) {
            show_after(list, r, copy.clone());
        }
        FILL_COUNTS[0].fetch_add(1, Relaxed);
        #[cfg(feature = "diagnostics")]
        owners::uploaded(r, w.at, w.len);
        if !whole {
            // Part of it mapped: the rest comes with a notice; looked at
            // again later in any case.
            next.push((r, frame + crate::draw::RECHECK_FRAMES[2], 0, 0, true));
            continue;
        }
        if let Some(pages) = pages {
            // Every page certain: the runtime tells when one changes (a
            // notice); nothing to look at meanwhile.
            let mut filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
            if filled.still_due(r, frame, w.asks) && let Some(current) = filled.tracked.get_mut(&r) {
                current.streamed_pages = Some(pages);
            }
            next.push((r, u64::MAX, 0, 0, true));
            continue;
        }
        if native {
            // Native memory is not read back: uploaded again at each look
            // of the schedule, and no more after its last (N211: the next
            // frame's look found it "changed" each time, and 80 such
            // textures were uploaded every frame, 61 MB).
            let print = crate::texture::NATIVE_RECHECK;
            let looks = if w.print == print { w.looks.saturating_add(1) } else { 0 };
            let wait = crate::draw::RECHECK_FRAMES.get(usize::from(looks)).copied();
            next.push((r, wait.map_or(u64::MAX, |wait| frame + wait), looks, print, true));
            continue;
        }
        // Found changed by a look: looked at again in the next frame (it
        // may change in every one); else after `LOOK_FRAMES`.
        let wait = if w.print != 0 { 1 } else { LOOK_FRAMES };
        let periodic = held && !w.grow && matches!(w.print, LOOK | CHANGING) && copy.streamed.is_none();
        next.push((r, frame + wait, 0, if periodic { CHANGING } else { LOOK }, true));
    }
    FILL_COUNTS[14].fetch_add(looked, Relaxed);
    FILL_COUNTS[5].fetch_add((due.len() - taken) as u64, Relaxed);
    FILL_COUNTS[6].fetch_add(bytes, Relaxed);
    {
        let mut filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
        for (r, due, looks, print, grown) in next {
            if !filled.still_due(r, frame, asked[&r]) {
                continue;
            }
            // (One looked at, uploaded or streamed out is not waiting for a
            // reader any more.)
            if !unread.contains(&r) {
                filled.set_stale(r, false);
            }
            if grown && let Some(w) = filled.tracked.get_mut(&r) {
                w.grow = false;
            }
            filled.set_due(r, due, false);
            if let Some(w) = filled.tracked.get_mut(&r) {
                (w.looks, w.print) = (looks, print);
            }
        }
        for r in to_alias {
            if !filled.still_due(r, frame, asked[&r]) {
                continue;
            }
            filled.set_due(r, u64::MAX, false);
            if !filled.aliased.contains(&r) {
                filled.aliased.push(r);
            }
        }
        for r in gone {
            if filled.still_due(r, frame, asked[&r]) {
                filled.set_due(r, u64::MAX, false);
            }
        }
        // (Made due again meanwhile, by a notice or a new view: that stands,
        // and the next look decides anew.)
        for r in unread {
            if filled.tracked.get(&r).is_some_and(|w| w.due == u64::MAX && w.asks == asked[&r]) {
                filled.wait_for_reader(r, frame.max(crate::frame::current()));
            }
        }
    }
}

/// `resource`'s views are made again where shaders find them: it got its
/// host copy (or a new one), or what its views show changed ([`Filled`]).
pub(crate) fn remake(resource: usize) {
    crate::pandora_native_heap::publication::remake(prepare_remake(resource));
}

fn prepare_remake(resource: usize) -> Vec<crate::pandora_native_heap::publication::ViewUpdate> {
    if !active() {
        return Vec::new();
    }
    let (host, slots) = {
        let book = read();
        let (Some(keys), Some((host, _, _))) = (book.by_resource.get(&resource), book.host.as_ref()) else {
            return Vec::new();
        };
        let slots: Vec<(u32, u64)> = keys.iter().filter_map(|key| Some((book.views.get(key)?.index, *key))).collect();
        (host.clone(), slots)
    };
    let mut changed = Vec::new();
    for (index, key) in slots {
        if let Some(view) = crate::descriptor::view_of_key(key) {
            make(&host, index, &view, key, false);
            changed.extend(crate::pandora_native_heap::publication::replace_host_view(&view, key, index));
        }
    }
    changed
}

pub(crate) fn line(frames: f64) {
    if !active() {
        return;
    }
    let [records, made, spans, misses, placed, retired, unnamed, rested, remade, windowed, off16, begun, ended] =
        COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    let [no_heap, full, constant_outside, placed_outside] = MISSES.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
    #[cfg(feature = "diagnostics")]
    {
        let counts = VERIFIED.each_ref().map(|c| c.swap(0, Relaxed));
        if counts[7] != 0 {
            tracing::info!(checked = counts[7], stand_in = counts[6], untagged = counts[0], resource_gone = counts[1], foreign_index = counts[2],
                null_index = counts[3], no_host_copy = counts[4], unreadable_state = counts[5],
                "GPU descriptors verify (VICTORY_GPU_DESCRIPTORS_VERIFY)");
        }
    }
    {
        let [uploaded, same, unchanged, noticed, away, left, bytes, micros, let_go, shown, hidden, brought, unread, read_again, looked] =
            FILL_COUNTS.each_ref().map(|c| c.swap(0, Relaxed) as f64 / frames);
        let (tracked, due, aliased, showing, stale) = {
            let filled = FILLED.lock().unwrap_or_else(|e| e.into_inner());
            (filled.tracked.len(), filled.due.len(), filled.aliased.len(), filled.tracked.values().filter(|w| w.shown.is_some()).count(), filled.stale.len())
        };
        let waiting = SHOWS.entries.lock().unwrap_or_else(|e| e.into_inner()).len();
        let [mapped, written, loader, stream] = NOTICED.each_ref().map(|n| {
            format!("{:.1} ({:.1} MB)", n[0].swap(0, Relaxed) as f64 / frames, n[1].swap(0, Relaxed) as f64 / frames / 1e6)
        });
        tracing::info!(
            "GPU descriptors, the runtime's notices inside the filled textures' memory per frame: {mapped} changes of mappings, {written} writes through the kernel, {loader} asset writebacks, {stream} DirectStorage writes"
        );
        tracing::info!(
            "GPU descriptors, filled textures per frame: {uploaded:.1} uploaded in the frame's list ({:.1} MB), {shown:.1} host copies shown to their views once their upload had run ({waiting} uploads not run yet), {same:.1} looked at and as they were, {unchanged:.1} found unchanged ({:.2} MB of title memory compared with what host copies hold), {noticed:.1} made due by the runtime's notices, {away:.1} not mapped ({hidden:.1} host copies let go for it), {unread:.1} left as they are as no shader reads them ({stale} waiting for a reader now, {read_again:.1} made due as a shader read them), {left:.1} left due for later, {let_go:.1} let go (no live view), {brought:.1} brought up to date ahead of a bake draw; {:.2} ms; {tracked} tracked, {showing} of them shown by a host copy, {due} due or to be looked at, {aliased} copied from a texture the host writes",
            bytes / 1e6,
            looked / 1e6,
            micros / 1e3,
        );
    }
    {
        let [passes, named, bytes, micros, outside] = live::SWEEPS.each_ref().map(|c| c.swap(0, Relaxed));
        tracing::info!(
            "GPU descriptors, the sweep of view records since the last line: {passes} passes over {} view heaps, {:.1} MB read in {:.1} ms, {named} records naming a slot, {outside} records written outside every view heap (their views are kept); {unnamed:.1} views a frame no record named any more",
            live::roots(),
            bytes as f64 / 1e6,
            micros as f64 / 1e3,
        );
    }
    #[cfg(feature = "diagnostics")]
    owners::line();
    crate::pandora_engine_tex::release_line(frames);
    crate::pandora_engine_geo::release_line(frames);
    let book = read();
    tracing::info!(
        "GPU descriptors per frame:{records:.0} records resolved, {made:.1} views made, {spans:.0} constant buffers and {windowed:.0} buffer views by window ({off16:.1} constant buffers off 16 bytes), {misses:.1} misses (no heap {no_heap:.1}, heap full {full:.1}, constant buffer outside native memory {constant_outside:.1}, buffer views with a view of their own (not in native memory, off an element, counted) {placed_outside:.1}), {placed:.1} placed views made, {retired:.1} slots given back; {rested:.1} textures to rest, {remade:.2} views put back as a record named them again, {begun:.1} unordered accesses begun and {ended:.1} ended by the title's barriers on textures whose writes are followed ({} twins not copied back so far: their depth texture was drawn into meanwhile); {} views, {} slots waiting to be given back, {} spans, {} windows, {} view heaps held",
        crate::host::TWIN_DRAWN.load(Relaxed),
        book.views.len(), book.retired.len(), book.spans.len(), book.windows.len(), book.records.len(),
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn filled_bounds_include_new_mip_bytes_on_either_side() {
        let bounds = [AtomicU64::new(u64::MAX), AtomicU64::new(0)];
        Filled::extend_bounds(&bounds, 0x2000, 0x100);
        Filled::extend_bounds(&bounds, 0x2000, 0x800);
        Filled::extend_bounds(&bounds, 0x1800, 0x400);
        assert_eq!(bounds.each_ref().map(|b| b.load(Relaxed)), [0x1800, 0x2800]);
    }

    #[test]
    fn filled_recheck_backs_off_only_for_stable_bytes() {
        let mut state = (0, 0, 0);
        for wait in [LOOK_FRAMES, 30, 120, 600, 600] {
            state = unchanged_schedule(state.2, state.1);
            assert_eq!((state.0, state.2), (wait, LOOK));
        }
        state = (0, 0, CHANGING);
        for _ in 0..USED_FRAMES / LOOK_FRAMES {
            state = unchanged_schedule(state.2, state.1);
            assert_eq!((state.0, state.2), (LOOK_FRAMES, CHANGING));
        }
        assert_eq!(unchanged_schedule(state.2, state.1).0, 30);
        assert_eq!(unchanged_schedule(CHANGING, u8::MAX), (30, u8::MAX, CHANGING));
        assert_eq!(unchanged_schedule(0, u8::MAX), (LOOK_FRAMES, 1, LOOK));
    }

    #[test]
    fn filled_snapshot_cannot_retire_new_growth_or_sleep_through_a_reader() {
        let mut filled = Filled::default();
        let r = 1;
        filled.tracked.insert(r, Watched {
            at: 0x1000, len: 256, first: 1, due: u64::MAX, asks: 0, looks: 0, print: CHANGING,
            current: None, shown: None, grow: false, streamed_pages: None,
        });
        filled.set_due(r, 10, false);
        let prior = filled.tracked[&r].asks;
        assert!(filled.still_due(r, 10, prior));
        filled.tracked.get_mut(&r).unwrap().grow = true;
        filled.set_due(r, 10, true);
        assert!(!filled.still_due(r, 10, prior));
        assert!(filled.tracked[&r].grow);
        assert_eq!(filled.tracked[&r].print, 0);
        filled.set_due(r, u64::MAX, false);
        // A resource without slot metadata is conservatively wanted.
        filled.wait_for_reader(r, 11);
        assert!(!filled.stale.contains(&r));
        assert_eq!(filled.due.into_iter().collect::<Vec<_>>(), [(11, r)]);
    }

    #[test]
    fn pending_shows_follow_the_lowest_ticket_and_keep_registration_order() {
        let pending = PendingShows::new();
        assert!(pending.ready(|_| unreachable!()).is_empty());
        pending.push(11, 'a');
        pending.push(7, 'b');
        pending.push(9, 'c');
        pending.push(7, 'd');
        for _ in 0..32 {
            assert!(pending.ready(|next| { assert_eq!(next, 7); 6 }).is_empty());
        }
        assert_eq!(pending.ready(|_| 7), ['b', 'd']);
        // An earlier copy finished before its registration made it to the queue.
        pending.push(5, 'e');
        assert_eq!(pending.ready(|next| { assert_eq!(next, 5); 7 }), ['e']);
        assert_eq!(pending.ready(|next| { assert_eq!(next, 9); 11 }), ['a', 'c']);
        assert!(pending.ready(|_| unreachable!()).is_empty());
        pending.push(0, 'f');
        assert_eq!(pending.ready(|_| 0), ['f']);
    }

    #[test]
    fn pending_shows_recheck_after_another_recorder_drains_and_a_producer_appends() {
        let pending = PendingShows::new();
        pending.push(1, 'a');
        let ready = pending.ready(|_| {
            assert_eq!(pending.ready(|_| 1), ['a']);
            pending.push(8, 'b');
            pending.push(1, 'c');
            1
        });
        assert_eq!(ready, ['c']);
        assert_eq!(pending.ready(|next| { assert_eq!(next, 8); 8 }), ['b']);
        assert!(pending.ready(|_| unreachable!()).is_empty());
    }

    #[test]
    fn a_native_constant_window_probe_does_not_make_a_mirror() {
        let _host = crate::host::host().expect("D3D12 host");
        let bytes = [0u8; 64];
        let address = bytes.as_ptr() as u64;
        crate::shadow::register(address as usize, address, bytes.len() as u64);
        let slot = span(address, bytes.len() as u32);
        let backing = crate::shadow::peek(address, bytes.len() as u64);
        crate::shadow::unregister(address as usize, address);
        assert!(slot.is_none() && backing.is_none());
    }

    #[test]
    fn byte_offset_windows_preserve_the_engine_range() {
        let left = 256;
        let (typed, bias) = buffer_window_range(16, 36, left, 12, 6, false, false).unwrap();
        assert_eq!((typed.offset, bias, typed.count), (4, 12, 22));
        assert!(buffer_window_range(18, 36, left, 12, 6, false, false).is_none());
        assert!(buffer_window_range(16, 36, 35, 12, 6, false, false).is_none());

        let (raw, bias) = buffer_window_range(6, 42, left, 4, 39, true, true).unwrap();
        assert_eq!((raw.offset, bias, raw.count), (0, 6, 65));
        assert!(raw.unordered);
    }

    #[test]
    fn a_buffer_window_expires_only_after_its_records_and_lists() {
        let mut slot = WindowSlot { index: 1, _geometry: None, count: 1, unused: None, fence: None };
        assert!(!slot.expired(10, 11, 100));
        assert!(!slot.expired(10, 12, 100 + RETIRE_FRAMES));
        assert!(!slot.expired(10, 13, 100 + RETIRE_FRAMES - 1));
        // A writer or a copied record named the slot after the first miss.
        assert!(!slot.expired(12, 13, 100 + RETIRE_FRAMES));
        assert!(!slot.expired(12, 14, 100 + 2 * RETIRE_FRAMES));
        assert!(slot.expired(12, 15, 100 + 2 * RETIRE_FRAMES));
        assert!(!slot.expired(u32::MAX, 16, 110));
        assert!(slot.unused.is_none());
    }
    use crate::object::This;

    /// The record bytes 12..32 at `at`.
    fn tail(at: u64) -> [u32; 5] {
        // SAFETY: a record slot of the test's native span.
        let words = unsafe { (at as *const [u32; 8]).read_unaligned() };
        [words[3], words[4], words[5], words[6], words[7]]
    }

    /// Runs, on the host device, what a translated shader does with the
    /// records at GPU address `records` (the constant buffer's record at 0,
    /// the copied and the raw-copied texture records at 0x60 and 0x80): the
    /// constant buffer's first dword and the textures' sizes.
    fn read_on_card(host: &crate::host::Host, heap: &HostHeap, records: u64) -> Option<[u32; 4]> {
        use windows::Win32::Graphics::Direct3D12::*;
        const CS: &str = r#"
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), SRV(t0), UAV(u0)"
ByteAddressBuffer records : register(t0);
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)]
[numthreads(1, 1, 1)]
void main() {
    ByteAddressBuffer constants = ResourceDescriptorHeap[records.Load(12)];
    output.Store(0, constants.Load(records.Load(16)));
    uint w, h;
    Texture2D<float4> copied = ResourceDescriptorHeap[records.Load(0x60 + 12)];
    copied.GetDimensions(w, h);
    output.Store(4, w);
    output.Store(8, h);
    Texture2D<float4> raw = ResourceDescriptorHeap[records.Load(0x80 + 12)];
    raw.GetDimensions(w, h);
    output.Store(12, w);
}
"#;
        let mut code = crate::hlsl::dxc_compile_for("gpu descriptors test", CS, "main", "cs_6_6").ok()?;
        // Signed by the SDK's validator, as the runtime takes it.
        use victory_shader::emit::validator::Validator;
        Validator::load(Validator::default_path().as_deref()).ok()?.validate(&mut code).expect("valid DXIL");
        // SAFETY: compiled bytecode with its root signature, a live device.
        let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &code) }.expect("root signature");
        // SAFETY: the root signature and bytecode outlive the call.
        let pso: ID3D12PipelineState = unsafe {
            host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
        }
        .unwrap_or_else(|e| panic!("pipeline: {e}; {:?}", host.log_messages()));
        let (output, out) = host.shared_buffer(256).expect("output buffer");
        let list = host.new_list().expect("list");
        // SAFETY: an open list, live heap, pipeline and buffers.
        unsafe {
            for i in 0..4 {
                out.cast::<u32>().add(i).write_volatile(0xDEAD_BEEF);
            }
            record_call!(list.list, SetDescriptorHeaps(&[Some(heap.heap.clone())]));
            record_call!(list.list, SetComputeRootSignature(&root));
            record_call!(list.list, SetPipelineState(&pso));
            record_call!(list.list, SetComputeRootShaderResourceView(0, records));
            record_call!(list.list, SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress()));
            record_call!(list.list, Dispatch(1, 1, 1));
        }
        list.close();
        host.execute(&[&list]);
        // SAFETY: the list has run; the mapping holds four dwords.
        Some(std::array::from_fn(|i| unsafe { out.cast::<u32>().add(i).read_volatile() }))
    }

    /// A compute pipeline from SM 6.6 HLSL with its root signature inside,
    /// signed by the SDK's validator; `None` without DXC or the validator.
    fn pipeline(
        host: &crate::host::Host, name: &str, source: &str,
    ) -> Option<(windows::Win32::Graphics::Direct3D12::ID3D12RootSignature, windows::Win32::Graphics::Direct3D12::ID3D12PipelineState)> {
        use windows::Win32::Graphics::Direct3D12::*;
        let mut code = crate::hlsl::dxc_compile_for(name, source, "main", "cs_6_6").ok()?;
        use victory_shader::emit::validator::Validator;
        Validator::load(Validator::default_path().as_deref()).ok()?.validate(&mut code).expect("valid DXIL");
        // SAFETY: compiled bytecode with its root signature, a live device.
        let root: ID3D12RootSignature = unsafe { host.device.CreateRootSignature(0, &code) }.expect("root signature");
        // SAFETY: the root signature and bytecode outlive the call.
        let pso = unsafe {
            host.device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE { pShaderBytecode: code.as_ptr().cast(), BytecodeLength: code.len() },
                ..Default::default()
            })
        }
        .unwrap_or_else(|e| panic!("pipeline {name}: {e}; {:?}", host.log_messages()));
        Some((root, pso))
    }

    /// The shader changes only the GPU count. ExecuteIndirect must consume
    /// that write through the native backing selected for its argument range.
    fn executes_gpu_written_arguments(host: &crate::host::Host, heap: &HostHeap, record: u64) {
        use windows::Win32::Graphics::Direct3D12::*;
        const WRITER: &str = r#"
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), SRV(t0), UAV(u0)"
ByteAddressBuffer record : register(t0);
[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {
    RWByteAddressBuffer args = ResourceDescriptorHeap[record.Load(12)];
    uint old;
    args.InterlockedAdd(record.Load(16), 3, old);
}
"#;
        const READER: &str = r#"
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), SRV(t0), UAV(u0)"
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {
    uint old;
    output.InterlockedAdd(0, 1, old);
}
"#;
        let (Some((write_root, writer)), Some((read_root, reader))) = (
            pipeline(host, "descriptor writes indirect arguments", WRITER),
            pipeline(host, "consume indirect arguments", READER),
        ) else {
            eprintln!("SKIPPED indirect part: no DXC or validator");
            return;
        };
        let [index, _, low, _, word] = tail(record);
        let address = u64::from(low) | u64::from(word >> 16 & 0x3fff) << 32;
        let args = crate::shadow::find_any(address, 12).expect("indirect argument backing");
        assert_eq!(heap.test_descriptor_info(index).0, Some(args.buffer.as_raw() as usize));
        let records = crate::shadow::find(record, 32).expect("record backing");
        let (output, out) = host.shared_buffer(256).expect("output buffer");
        let argument = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: 12, NumArgumentDescs: 1, pArgumentDescs: &argument, NodeMask: 0,
        };
        let mut signature: Option<ID3D12CommandSignature> = None;
        // SAFETY: the live device reads one argument declaration.
        unsafe { host.device.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut signature) }
            .expect("dispatch command signature");
        let signature = signature.expect("signature");
        let list = host.new_list().expect("list");
        // SAFETY: mapped test buffers, live descriptors and an open list.
        unsafe {
            (address as *mut [u32; 3]).write_volatile([0, 1, 1]);
            out.cast::<u32>().write_volatile(0);
            record_call!(list.list, SetDescriptorHeaps(&[Some(heap.heap.clone())]));
            record_call!(list.list, SetComputeRootSignature(&write_root));
            record_call!(list.list, SetComputeRootShaderResourceView(0, records.gpu(record)));
            record_call!(list.list, SetPipelineState(&writer));
            record_call!(list.list, Dispatch(1, 1, 1));
        }
        assert!(crate::indirect::pandora_native::record_fence(&list.list));
        // SAFETY: the indirect buffer contains a dispatch record and the
        // writer's unordered access is ordered before the argument read.
        unsafe {
            record_call!(list.list, SetComputeRootSignature(&read_root));
            record_call!(list.list, SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress()));
            record_call!(list.list, SetPipelineState(&reader));
            record_call!(list.list, ExecuteIndirect(&signature, 1, &args.buffer, args.offset(address), None::<&ID3D12Resource>, 0));
        }
        list.close();
        host.execute(&[&list]);
        // SAFETY: the list finished and owns a mapped output dword.
        assert_eq!(unsafe { out.cast::<u32>().read_volatile() }, 3);
    }

    /// Constant buffer windows (`victory_shader::emit::constant_windows`): a
    /// span view of native memory and its windows after it read the same
    /// bytes on the card, a constant buffer `bias` bytes into the span from
    /// window `bias >> 15` at row `(bias & 0x7FF0) >> 4`, as translated
    /// shaders read it.
    #[test]
    fn constant_buffer_windows_read_the_spans_bytes_on_the_card() {
        use windows::Win32::Graphics::Direct3D12::*;
        assert_eq!(window_count(WINDOW * 2, 0), 8192);
        assert_eq!(window_count(WINDOW / 2 + 0x8001, WINDOW / 2), 2);
        assert_eq!(window_count(100, 200), 0);
        let Some(host) = crate::host::host() else { return };
        let _turn = crate::pandora_shared_native::test_turn();
        let Some(base) = crate::pandora_shared_native::allocate_for_test(host) else {
            eprintln!("SKIPPED constant_buffer_windows_read_the_spans_bytes_on_the_card: no native span");
            return;
        };
        HERE.set(Some(true));
        let heap = bindless_host().expect("host view heap");
        const CS: &str = r#"
#define RS "RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=4, b0), UAV(u0)"
cbuffer K : register(b0) { uint index; uint bias; uint pad0; uint pad1; };
struct Rows { uint4 r[4096]; };
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {
    ByteAddressBuffer span = ResourceDescriptorHeap[index];
    ConstantBuffer<Rows> window = ResourceDescriptorHeap[index + 1 + (bias >> 15)];
    output.Store4(0, window.r[((bias & 0x7FF0) >> 4) + 2]);
    output.Store4(16, span.Load4(bias + 32));
}
"#;
        let Some((root, pso)) = pipeline(host, "constant buffer windows", CS) else {
            eprintln!("SKIPPED constant_buffer_windows_read_the_spans_bytes_on_the_card: no DXC or validator");
            HERE.set(None);
            return;
        };
        // (past the span's prefix, as the records test)
        let window = base as u64 + 0x00B0_0000;
        for delta in [0x0012_3450u64, 0x0012_3450 + 0x8000, 0x0300_0010] {
            let at = window + delta;
            let shadow = crate::shadow::find(at, 4096).expect("native memory");
            // SAFETY: a live buffer.
            let (width, va) = unsafe { (shadow.buffer.GetDesc().Width, shadow.buffer.GetGPUVirtualAddress()) };
            let offset = shadow.gpu(at) - va;
            let start = offset / (WINDOW / 2) * (WINDOW / 2);
            let bias = (offset - start) as u32;
            let n = window_count(width, start);
            let index = heap.dynamic(1 + n).expect("slots");
            assert!(heap.make_raw_span(index, &shadow.buffer, start, WINDOW));
            assert!(heap.make_constant_windows(index + 1, &shadow.buffer, start, n));
            let (output, out) = host.shared_buffer(256).expect("output buffer");
            let list = host.new_list().expect("list");
            // SAFETY: native memory the test allocated, a mapped output, an open list
            // with live heap, pipeline and buffers.
            unsafe {
                for k in 0..64u32 {
                    (at as *mut u32).add(k as usize).write_volatile(k * 7 + 3 + delta as u32);
                }
                for k in 0..8 {
                    out.cast::<u32>().add(k).write_volatile(0xDEAD_BEEF);
                }
                record_call!(list.list, SetDescriptorHeaps(&[Some(heap.heap.clone())]));
                record_call!(list.list, SetComputeRootSignature(&root));
                record_call!(list.list, SetPipelineState(&pso));
                record_call!(list.list, SetComputeRoot32BitConstants(0, 4, [index, bias, 0, 0].as_ptr().cast(), 0));
                record_call!(list.list, SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress()));
                record_call!(list.list, Dispatch(1, 1, 1));
            }
            list.close();
            host.execute(&[&list]);
            let want: [u32; 4] = std::array::from_fn(|k| (8 + k as u32) * 7 + 3 + delta as u32);
            // SAFETY: the list has run; the mapping holds eight dwords.
            let got: [u32; 8] = std::array::from_fn(|k| unsafe { out.cast::<u32>().add(k).read_volatile() });
            assert_eq!(got[..4], want, "window {} row {} of the span at {start:#x}", bias >> 15, (bias & 0x7FF0) >> 4);
            assert_eq!(got[4..], want, "the span view");
            heap.release(heap.id(), index, 1 + n, true);
        }
        HERE.set(None);
    }

    /// The rest model on the card: a texture written as a render target, as
    /// depth or through a UAV by a compute pass is read through its bindless
    /// SRV afterwards, in the same list after the pass boundary and in the
    /// next list. Every list ends with the texture at rest. With the debug
    /// layer (`--features diagnostics`, `VICTORY_D3D12_DEBUG=1`,
    /// `VICTORY_D3D12_GBV=1`) the run has no message.
    #[test]
    fn written_textures_rest_where_bindless_shaders_read_them() {
        use windows::Win32::Graphics::Direct3D12::*;
        use windows::Win32::Graphics::Dxgi::Common::*;
        let Some(host) = crate::host::host() else { return };
        let _turn = crate::pandora_shared_native::test_turn();
        let Some(base) = crate::pandora_shared_native::allocate_for_test(host) else {
            eprintln!("SKIPPED written_textures_rest_where_bindless_shaders_read_them: no native span");
            return;
        };
        HERE.set(Some(true));
        let window = base + 0x00B0_0000;
        let heap = bindless_host().expect("host view heap");
        adopt(window as u64, 1 << 20, None);
        const RS: &str = "#define RS \"RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=1, b0), UAV(u0)\"\n";
        let writer_src = format!("{RS}cbuffer c : register(b0) {{ uint index; }}\nRWByteAddressBuffer output : register(u0);\n[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {{ RWTexture2D<float> t = ResourceDescriptorHeap[index]; t[uint2(0, 0)] = 0.5; }}\n");
        let reader_src = format!("{RS}cbuffer c : register(b0) {{ uint index; }}\nRWByteAddressBuffer output : register(u0);\n[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {{ Texture2D<float> t = ResourceDescriptorHeap[index]; output.Store(0, asuint(t.Load(int3(0, 0, 0)))); }}\n");
        let (Some(writer), Some(reader)) = (pipeline(host, "uav write", &writer_src), pipeline(host, "sampled read", &reader_src)) else {
            eprintln!("SKIPPED written_textures_rest_where_bindless_shaders_read_them: no DXC");
            HERE.set(None);
            return;
        };
        let (output, out) = host.shared_buffer(256).expect("output buffer");
        let dispatch = |list: &crate::host::HostList, (root, pso): &(ID3D12RootSignature, ID3D12PipelineState), index: u32| {
            // SAFETY: an open list, live heap, pipeline and buffer.
            unsafe {
                record_call!(list.list, SetDescriptorHeaps(&[Some(heap.heap.clone())]));
                record_call!(list.list, SetComputeRootSignature(root));
                record_call!(list.list, SetPipelineState(pso));
                record_call!(list.list, SetComputeRoot32BitConstant(0, index, 0));
                record_call!(list.list, SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress()));
                record_call!(list.list, Dispatch(1, 1, 1));
                let all = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
                };
                record_call!(list.list, ResourceBarrier(&[all]));
            }
        };
        let result = || {
            // SAFETY: the lists have run; the mapping holds a dword.
            f32::from_bits(unsafe { out.cast::<u32>().read_volatile() })
        };
        let null: This = std::ptr::null();
        let records = window as u64 + 0x2000;
        // (flags, title format: render target R32_FLOAT, depth D32_FLOAT,
        // unordered access R32_FLOAT)
        for (case, (flags, format)) in [(1u32, 41u32), (2, 40), (4, 41)].into_iter().enumerate() {
            let texture = [3u32, 0, 0, 0, 16, 0, 16, 0x1_0001, format, 1, 0, 0x105, flags, 0];
            let bytes = crate::resource::placed_bytes(&texture).expect("texture footprint");
            let memory = vec![0u64; (bytes as usize + 65536) / 8];
            let address = (memory.as_ptr() as u64).next_multiple_of(65536);
            let object = crate::resource::texture_at(address, &texture).expect("texture object");
            let srv = records + case as u64 * 0x40;
            // As the title views it: R32_FLOAT, 2D, level 0 alone (the union
            // begins at word 4).
            let desc = [41u32, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0];
            crate::descriptor::create_srv(null, object, &desc, srv);
            let index = tail(srv)[0];
            assert_ne!(index, 0);
            let copy = crate::resource::made_copy(object).expect("host copy made with the view");
            let rested = rest_state(copy.flags());
            let list = host.new_list().expect("list");
            settle(&list);
            match flags {
                1 => {
                    // Bound as a target, cleared, left by a change of targets.
                    crate::list::ensure_state(&list, object, 0x4);
                    let rtv_heap: ID3D12DescriptorHeap = unsafe {
                        host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_RTV, NumDescriptors: 1, ..Default::default() })
                    }.expect("rtv heap");
                    // SAFETY: a live texture, our heap, an open list.
                    unsafe {
                        let at = rtv_heap.GetCPUDescriptorHandleForHeapStart();
                        let desc = D3D12_RENDER_TARGET_VIEW_DESC { Format: DXGI_FORMAT_R32_FLOAT, ViewDimension: D3D12_RTV_DIMENSION_TEXTURE2D, ..Default::default() };
                        host.device.CreateRenderTargetView(&copy.texture, Some(&desc), at);
                        list.list.ClearRenderTargetView(at, &[0.25, 0.0, 0.0, 0.0], None);
                    }
                    list.keep(&rtv_heap);
                    super::rest(&list, object);
                }
                2 => {
                    crate::list::ensure_state(&list, object, 0x10);
                    let dsv_heap: ID3D12DescriptorHeap = unsafe {
                        host.device.CreateDescriptorHeap(&D3D12_DESCRIPTOR_HEAP_DESC { Type: D3D12_DESCRIPTOR_HEAP_TYPE_DSV, NumDescriptors: 1, ..Default::default() })
                    }.expect("dsv heap");
                    // SAFETY: as above.
                    unsafe {
                        let at = dsv_heap.GetCPUDescriptorHandleForHeapStart();
                        let desc = D3D12_DEPTH_STENCIL_VIEW_DESC { Format: DXGI_FORMAT_D32_FLOAT, ViewDimension: D3D12_DSV_DIMENSION_TEXTURE2D, ..Default::default() };
                        host.device.CreateDepthStencilView(&copy.texture, Some(&desc), at);
                        list.list.ClearDepthStencilView(at, D3D12_CLEAR_FLAG_DEPTH, 0.75, 0, None);
                    }
                    list.keep(&dsv_heap);
                    super::rest(&list, object);
                }
                _ => {
                    // Written by a compute pass through its bindless UAV.
                    let uav = srv + 0x20;
                    crate::descriptor::create_uav(null, object, null, std::ptr::null(), uav);
                    settle(&list);
                    dispatch(&list, &writer, tail(uav)[0]);
                }
            }
            let want = [0.25, 0.75, 0.5][case];
            // Read after the pass boundary in the same list...
            dispatch(&list, &reader, index);
            list.close();
            assert_eq!(list.state_of(&copy), Some(rested), "case {case}: the list ends at rest");
            host.execute(&[&list]);
            assert_eq!(result(), want, "case {case}: read in the writing list");
            // ...and in the next list, from rest.
            // SAFETY: the list has run.
            unsafe { out.cast::<u32>().write_volatile(0) };
            let next = host.new_list().expect("list");
            crate::list::ensure_state(&next, object, rested);
            dispatch(&next, &reader, index);
            next.close();
            host.execute(&[&next]);
            assert_eq!(result(), want, "case {case}: read in the next list");
            std::mem::forget(memory);
        }
        assert_eq!(host.log_messages(), None);
        HERE.set(None);
        {
            let mut book = write();
            book.records.clear();
            book.spans.clear();
            book.windows.clear();
            WINDOW_EPOCH.fetch_add(2, SeqCst);
        }
        assert!(crate::pandora_shared_native::release(window));
        // SAFETY: the test's prefix placeholder.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(base as *mut _, 0, 0x8000) };
    }

    /// A view the title places in R9G9B9E5 over a texture shaders write as
    /// R32_UINT (packed light) is that texture, read in the view's format:
    /// what a pass writes through the texture's unordered access view, a
    /// later pass of the same list reads through the placed view, with no
    /// copy between them. (The view had a texture of its own, copied from
    /// the written one once a frame, before the frame wrote it.)
    #[test]
    fn a_packed_light_view_is_the_texture_shaders_write() {
        use windows::Win32::Graphics::Direct3D12::*;
        let Some(host) = crate::host::host() else { return };
        let _turn = crate::pandora_shared_native::test_turn();
        let Some(base) = crate::pandora_shared_native::allocate_for_test(host) else {
            eprintln!("SKIPPED a_packed_light_view_is_the_texture_shaders_write: no native span");
            return;
        };
        HERE.set(Some(true));
        let window = base + 0x00B0_0000;
        let clean = || {
            HERE.set(None);
            {
                let mut book = write();
                book.records.clear();
                book.spans.clear();
                book.windows.clear();
            }
            assert!(crate::pandora_shared_native::release(window));
            // SAFETY: the test's prefix placeholder.
            unsafe { windows_sys::Win32::System::Memory::VirtualFree(base as *mut _, 0, 0x8000) };
        };
        if !crate::resource::casting_support().1 {
            eprintln!("SKIPPED a_packed_light_view_is_the_texture_shaders_write: no relaxed format casting");
            clean();
            return;
        }
        let heap = bindless_host().expect("host view heap");
        adopt(window as u64, 1 << 20, None);
        const RS: &str = "#define RS \"RootFlags(CBV_SRV_UAV_HEAP_DIRECTLY_INDEXED), RootConstants(num32BitConstants=1, b0), UAV(u0)\"\n";
        // Mantissas 3, 5 and 7 with the exponent that leaves them whole.
        const PACKED: u32 = 3 | 5 << 9 | 7 << 18 | 24 << 27;
        let writer_src = format!("{RS}cbuffer c : register(b0) {{ uint index; }}\nRWByteAddressBuffer output : register(u0);\n[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {{ RWTexture2D<uint> t = ResourceDescriptorHeap[index]; t[uint2(0, 0)] = {PACKED}u; }}\n");
        let reader_src = format!("{RS}cbuffer c : register(b0) {{ uint index; }}\nRWByteAddressBuffer output : register(u0);\n[RootSignature(RS)] [numthreads(1, 1, 1)] void main() {{ Texture2D<float4> t = ResourceDescriptorHeap[index]; float4 v = t.Load(int3(0, 0, 0)); output.Store3(0, asuint(v.rgb)); }}\n");
        let (Some(writer), Some(reader)) = (pipeline(host, "packed light write", &writer_src), pipeline(host, "packed light read", &reader_src)) else {
            eprintln!("SKIPPED a_packed_light_view_is_the_texture_shaders_write: no DXC");
            clean();
            return;
        };
        let (output, out) = host.shared_buffer(256).expect("output buffer");
        let dispatch = |list: &crate::host::HostList, (root, pso): &(ID3D12RootSignature, ID3D12PipelineState), index: u32| {
            // SAFETY: an open list, live heap, pipeline and buffer.
            unsafe {
                record_call!(list.list, SetDescriptorHeaps(&[Some(heap.heap.clone())]));
                record_call!(list.list, SetComputeRootSignature(root));
                record_call!(list.list, SetPipelineState(pso));
                record_call!(list.list, SetComputeRoot32BitConstant(0, index, 0));
                record_call!(list.list, SetComputeRootUnorderedAccessView(1, output.GetGPUVirtualAddress()));
                record_call!(list.list, Dispatch(1, 1, 1));
                let all = D3D12_RESOURCE_BARRIER {
                    Type: D3D12_RESOURCE_BARRIER_TYPE_UAV,
                    Flags: D3D12_RESOURCE_BARRIER_FLAG_NONE,
                    Anonymous: D3D12_RESOURCE_BARRIER_0 { UAV: std::mem::ManuallyDrop::new(D3D12_RESOURCE_UAV_BARRIER { pResource: std::mem::ManuallyDrop::new(None) }) },
                };
                record_call!(list.list, ResourceBarrier(&[all]));
            }
        };
        let null: This = std::ptr::null();
        let records = window as u64 + 0x3000;
        // R32_UINT with unordered access, 16x16, one level.
        let texture = [3u32, 0, 0, 0, 16, 0, 16, 0x1_0001, 42, 1, 0, 0x105, 4, 0];
        let bytes = crate::resource::placed_bytes(&texture).expect("texture footprint");
        let memory = vec![0u64; (bytes as usize + 65536) / 8];
        let address = (memory.as_ptr() as u64).next_multiple_of(65536);
        let object = crate::resource::texture_at(address, &texture).expect("texture object");
        let (uav, srv) = (records, records + 0x20);
        crate::descriptor::create_uav(null, object, null, std::ptr::null(), uav);
        // As the title reads it: the same memory as R9G9B9E5, 2D, level 0.
        let mut placed = texture;
        (placed[8], placed[12]) = (67, 0);
        let view = [67u32, 4, 0x1688, 0, 0, 1, 0, 0, 0, 0, address as u32, (address >> 32) as u32, 0, 0, 0, 0];
        crate::descriptor::create_placed_srv(null, &placed, &view, srv);
        let copy = crate::resource::made_copy(object).expect("the texture's host copy");
        assert!(copy.hdr_cast, "made for the cast");
        assert_ne!(tail(srv)[0], 0);
        assert_eq!(heap.test_descriptor_info(tail(srv)[0]).0, Some(copy.texture.as_raw() as usize), "the view is the texture itself");
        assert_eq!(FILLED.lock().unwrap_or_else(|e| e.into_inner()).aliased.len(), 0, "nothing is copied for it");
        // SAFETY: the mapping holds three dwords.
        unsafe { out.cast::<[u32; 3]>().write_volatile([0xDEAD_BEEF; 3]) };
        let list = host.new_list().expect("list");
        settle(&list);
        dispatch(&list, &writer, tail(uav)[0]);
        dispatch(&list, &reader, tail(srv)[0]);
        list.close();
        host.execute(&[&list]);
        // SAFETY: the list has run; the mapping holds three dwords.
        let got = unsafe { out.cast::<[u32; 3]>().read_volatile() }.map(f32::from_bits);
        assert_eq!(got, [3.0, 5.0, 7.0], "read in the list that wrote it");
        // (With the debug layer and GPU-based validation in a diagnostics
        // build: no message.)
        assert_eq!(host.log_messages(), None);
        std::mem::forget(memory);
        clean();
    }

    /// Records written by the view methods carry the host's view; copies
    /// through `CopyDescriptorsSimple` and as bytes carry the same; a
    /// constant buffer in native memory is its span's raw view plus a bias.
    #[test]
    fn records_written_by_the_view_methods_carry_host_views() {
        let Some(host) = crate::host::host() else { return };
        let _turn = crate::pandora_shared_native::test_turn();
        let Some(base) = crate::pandora_shared_native::allocate_for_test(host) else {
            eprintln!("SKIPPED records_written_by_the_view_methods_carry_host_views: no native span");
            return;
        };
        HERE.set(Some(true));
        let window = base + 0x00B0_0000;
        let heap = bindless_host().expect("host view heap");
        adopt(window as u64, 1 << 20, None);
        let shadow = crate::shadow::find(window as u64, 32).expect("native records");
        assert_eq!(records_gpu(window as u64), Some(shadow.gpu(window as u64)));

        let null: This = std::ptr::null();
        let records = window as u64 + 0x1000;
        // A constant buffer 48 MiB and 16 bytes into the span.
        let constants = window as u64 + 0x0300_0010;
        crate::descriptor::create_cbv(null, &[constants as u32, (constants >> 32) as u32, 256, 0], records);
        let [index, bias, low, last, word] = tail(records);
        assert_ne!(index, 0);
        let (span_start, _) = shadow.span();
        let offset = shadow.gpu(constants) - shadow.gpu(span_start);
        assert_eq!(u64::from(bias), offset % (WINDOW / 2));
        // The address: its low dword, and the bits above in the stride word.
        assert_eq!(u64::from(low) | u64::from(word >> 16 & 0x3FFF) << 32, constants);
        assert_eq!(last, 255, "the constant buffer's last byte");
        assert_eq!(heap.test_descriptor_info(index).0, Some(shadow.buffer.as_raw() as usize));
        // A second constant buffer in the same span takes the same view.
        crate::descriptor::create_cbv(null, &[constants as u32 + 0x100, (constants >> 32) as u32, 64, 0], records + 0x20);
        assert_eq!(tail(records + 0x20)[..2], [index, bias + 0x100]);

        // Raw views of placed buffer memory at new addresses every frame (the
        // arenas): one window view, each with its bias; no view per address.
        let held = read().views.len();
        let placed = |at: u64, slot: u64, stride: u32| {
            let resource = [1u32, 0, 0, 0, 4096, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
            let (format, flags) = if stride == 0 { (39, 1) } else { (0, 0) };
            let srv = [format, 1, 0x1688, 0, 0, 0, 1024 / stride.max(4), stride, flags, 0, at as u32, (at >> 32) as u32, 0, 0, 0, 0];
            crate::descriptor::create_placed_srv(null, &resource, &srv, slot);
            tail(slot)
        };
        let first = placed(window as u64 + 0x0400_0000, records + 0x100, 0);
        let second = placed(window as u64 + 0x0400_1000, records + 0x120, 0);
        let structured = placed(window as u64 + 0x0400_2000, records + 0x140, 16);
        assert_ne!(first[0], 0);
        assert_eq!(second[0], first[0], "one window view");
        assert_eq!(structured[0], first[0], "structured views are read raw too");
        assert_eq!(second[1], first[1] + 0x1000);
        assert_eq!(structured[1], first[1] + 0x2000);
        assert_eq!(structured[4] & 0xFFFF, 16, "the record keeps the title's stride");
        assert_eq!([first[3], structured[3]], [1023, 1023], "and each view's last byte");
        // A typed view lies in a window of its format, at its byte there:
        // no view per address either.
        let typed = |at: u64, slot: u64| {
            let resource = [1u32, 0, 0, 0, 4096, 0, 1, 0x1_0001, 0, 1, 0, 1, 0, 0];
            // (R32_UINT, 64 elements.)
            let srv = [42u32, 1, 0x1688, 0, 0, 0, 64, 0, 0, 0, at as u32, (at >> 32) as u32, 0, 0, 0, 0];
            crate::descriptor::create_placed_srv(null, &resource, &srv, slot);
            tail(slot)
        };
        let a = typed(window as u64 + 0x0400_5000, records + 0x1a0);
        let b = typed(window as u64 + 0x0400_6004, records + 0x1c0);
        assert!(a[0] != 0 && a[0] != first[0], "a window of its format: {a:?}");
        assert_eq!(b[0], a[0], "one typed window");
        assert_eq!(b[1], a[1] + 0x1004);
        assert_eq!([a[3], a[4] & 0xFFFF], [255, 4], "its last byte, and the bytes of an element");
        assert_eq!(read().views.len(), held, "no host view per address");
        assert_eq!(read().views.len(), held, "no host view per address");
        // Unordered access views of placed buffers, in their own layout (the
        // buffer member at word 2): a window UAV, not a null one (N162).
        let resource = [1u32, 0, 0, 0, 4096, 0, 1, 0x1_0001, 0, 1, 0, 1, 4, 0];
        for (k, at) in [0x0400_3000u64, 0x0400_4000].into_iter().enumerate() {
            let at = window as u64 + at;
            let uav = [39u32, 1, 0, 0, 256, 0, 0, 0, 1, 0, at as u32, (at >> 32) as u32, 0, 0, 0, 0];
            let slot = records + 0x160 + 32 * k as u64;
            crate::descriptor::create_placed_uav(null, &resource, &uav, slot);
            let written = tail(slot);
            assert!(written[0] != 0 && written[0] != first[0], "a window UAV of its own: {written:?}");
            assert_eq!(u64::from(written[1]), u64::from(first[1]) + at - (window as u64 + 0x0400_0000));
            assert_eq!(heap.test_descriptor_info(written[0]).0, Some(shadow.buffer.as_raw() as usize), "made, not null");
        }
        executes_gpu_written_arguments(host, &heap, records + 0x160);

        let texture = [3u32, 0, 0, 0, 16, 0, 16, 0x1_0001, 28, 1, 0, 0x105, 0, 0];
        let bytes = crate::resource::placed_bytes(&texture).expect("texture footprint");
        let memory = vec![0u64; (bytes as usize + 65536) / 8];
        let address = (memory.as_ptr() as u64).next_multiple_of(65536);
        let object = crate::resource::texture_at(address, &texture).expect("texture object");
        let (srv, copied, raw) = (records + 0x40, records + 0x60, records + 0x80);
        crate::descriptor::create_srv(null, object, std::ptr::null(), srv);
        let made = tail(srv);
        assert!(made[0] != 0 && made[0] != index, "{made:?}");
        assert_eq!(made[1], 0, "no bias but for constant buffers");
        crate::descriptor::copy_simple(null, 1, copied, srv, 0);
        // SAFETY: two record slots of the span, as the title's builders copy.
        unsafe { std::ptr::copy_nonoverlapping(srv as *const u8, raw as *mut u8, 32) };
        assert_eq!(tail(copied), made);
        assert_eq!(tail(raw), made);
        // A view makes no host copy of a texture the title fills: its slot
        // shows the stand-in until a copy holds the title's texels.
        assert!(crate::resource::made_copy(object).is_none(), "no host copy for a view");
        // The same view again is the same host view.
        crate::descriptor::create_srv(null, object, std::ptr::null(), records + 0xa0);
        assert_eq!(tail(records + 0xa0), made);
        // Brought up to date in a list that runs first (as before a bake
        // draw): made, filled, and shown once that list has run.
        let view = crate::descriptor::view(srv).expect("the view recorded");
        let list = host.new_list().expect("list");
        let brought_up = bring(&list, &view).expect("a texture the queue fills");
        list.close();
        host.execute(&[&list]);
        brought(&[brought_up]);
        let copy = crate::resource::made_copy(object).expect("the host copy, made to be filled");
        assert_eq!(heap.test_descriptor_info(made[0]).0, Some(copy.texture.as_raw() as usize));

        // On the card, as translated shaders do: the record's index into
        // `ResourceDescriptorHeap`, raw reads plus the record's bias.
        // SAFETY: the constant buffer's bytes in the native span.
        unsafe { (constants as *mut u32).write_volatile(0x1234_5678) };
        let got = read_on_card(host, &heap, shadow.gpu(records));
        match got {
            Some(got) => assert_eq!(got, [0x1234_5678, 16, 16, 16], "constant, copied and raw-copied texture views"),
            None => eprintln!("SKIPPED the card part of records_written_by_the_view_methods_carry_host_views: no DXC"),
        }
        // (With the debug layer and GPU-based validation in a diagnostics
        // build: no message.)
        assert_eq!(host.log_messages(), None);

        HERE.set(None);
        {
            let mut book = write();
            book.records.clear();
            book.spans.clear();
            book.windows.clear();
            WINDOW_EPOCH.fetch_add(2, SeqCst);
        }
        assert!(crate::pandora_shared_native::release(window));
        // SAFETY: the test's prefix placeholder.
        unsafe { windows_sys::Win32::System::Memory::VirtualFree(base as *mut _, 0, 0x8000) };
    }
}
