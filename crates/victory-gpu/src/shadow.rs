//! Host copies of title buffers (decision 0007, step 3 and "Copies of title
//! memory"). Title buffers are title memory, which the host GPU cannot
//! read, so a buffer a draw uses gets a persistent host buffer of its size
//! on first use (system memory shaders may also write), and the ranges each
//! submission reads (vertex, index and constant data, buffer views) are
//! brought up to date from title memory before it runs: the 64 KiB pages
//! the title wrote since they were last copied ([`crate::watch`]: write
//! watching, or read-only guards on physical-page views), all of it where
//! neither works. A title GPU address inside the buffer is the same offset
//! in its copy. Ranges shaders write go back to title memory after the
//! submission ([`Shadow::gpu_writes`]).
//!
//! shortcut: only the ranges draws are known to read are brought up to
//! date (vertex and index buffer views, constant buffers in tables, root
//! descriptors, buffer views in tables); buffers read through directly
//! indexed heaps keep what their first use copied.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU8, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, RwLock};

use windows::Win32::Graphics::Direct3D12::ID3D12Resource;

use crate::host::{HostList, host};
use crate::watch::PAGE;

/// A title buffer's host copy.
pub(crate) struct Shadow {
    /// Set at creation when the host buffer is the authoritative storage
    /// and neither refresh nor GPU write-back is needed.
    pub(crate) gpu_resident: bool,
    /// Title memory's pages of 4 KiB (from the one `start` lies in on), a bit
    /// each, that what shaders wrote was put into since a refresh last looked
    /// at them ([`Shadow::take_landed`]); empty until then.
    landings: Mutex<Vec<u64>>,
    /// Whether any is.
    landing: std::sync::atomic::AtomicBool,
    /// The bytes and resource flags of `buffer`, once asked.
    width: std::sync::OnceLock<(u64, u32)>,
    pub(crate) buffer: ID3D12Resource,
    pub(crate) record_slot: Arc<crate::recording_slots::ObjectSlot>,
    indirect_slot: std::sync::OnceLock<Arc<crate::recording_slots::ObjectSlot>>,
    data: *mut u8,
    gpu: u64,
    /// Where the title buffer starts and how long it is.
    start: u64,
    len: u64,
    /// Serializes writers updating `copied` and `ranged` (`copy_stale`, `merge_under_writes`, `landed`).
    copy_lock: Mutex<()>,
    /// Per page of title memory from `start`'s on: the write-watch asking
    /// after which it was last copied (0: never). Written under `copy_lock`,
    /// read lock-free by [`Shadow::nothing_new`].
    copied: Box<[AtomicU64]>,
    /// Two ranges of title memory taken whole, the last one and the longest,
    /// and the asking after which each was ([`Shadow::copy_stale`]). A page
    /// a range holds in part cannot say so in `copied`. Written under
    /// `copy_lock`, read lock-free via SeqLock (`ranged_seq`).
    ranged_seq: AtomicU64,
    ranged: [(AtomicUsize, AtomicUsize, AtomicU64); 2],
    /// Whether the memory is write-watched: unknown, yes, no.
    watched: AtomicU8,
    /// Ranges shaders of a submission not yet copied back may be writing:
    /// title memory there is older than the copy.
    pending: Mutex<Vec<(usize, usize)>>,
    /// Lock-free fast-path mirror of `!pending.is_empty()`, updated under `pending`'s lock.
    has_pending: std::sync::atomic::AtomicBool,
    /// With [`relay`]: how many submissions not yet copied back declared
    /// each range of `pending` ([`Flights`]). Locked inside `pending`'s
    /// lock.
    flights: Mutex<Flights>,
    /// Protects the card mirror while title writes and GPU results meet.
    merging: RwLock<()>,
    /// When the copy was last asked for (`crate::host::moment`): a window
    /// outside buffers nothing asked for in a while, and nothing holds, is
    /// let go ([`let_go_idle`]).
    used: AtomicU64,
    /// Of a window, the frames after the one it was made in that asked for
    /// it ([`card_late`]).
    frames: std::sync::atomic::AtomicU32,
    /// The lowest and highest title address asked for in the copy (a
    /// window is 4 MiB whatever was asked: measured for the memory line).
    asked: [AtomicU64; 2],
    /// Asks for the copy that gave no length (root views: they read from
    /// their address to the copy's end, whatever lies there).
    unsized_asks: AtomicU64,
    /// Whether shaders were ever declared to write it.
    written: std::sync::atomic::AtomicBool,
    /// A number no other copy has had. Its address is no name for a copy:
    /// one let go and another made may share it.
    id: u64,
    /// With [`cards`], for a big title buffer: `buffer` is in the card's
    /// own memory, and this is the rest of the copy.
    card: Option<Card>,
    /// A window of title memory outside buffers, not a title buffer's copy.
    window: bool,
    /// Of a copy with two sides: only the dwords the title changed go up,
    /// as with [`send_changed`] ([`by_address`]).
    changes_only: std::sync::atomic::AtomicBool,
    /// Ordered backing of the title's shared reservation. Its ring comes
    /// from the native allocation rather than the CPU staging mirror.
    /// Whether its title memory is write-combined ([`Shadow::write_combined`]):
    /// 0 not known yet, 1 no, 2 yes.
    wc: AtomicU8,
    /// A window in card memory the CPU maps ([`window_mapped_for`]).
    mapped: bool,
    /// A direct CPU/GPU mapping. A placed buffer retains its heap. A
    /// committed buffer owns its allocation through the resource itself.
    /// The offset locates the start of the console span within the buffer.
    place: Option<(Option<windows::Win32::Graphics::Direct3D12::ID3D12Heap>, u64)>,
    /// A fresh native mapping owned by the console allocation.
    unified: bool,
    /// The reserved console GPU range if it differs from the CPU mapping.
    unified_address: Option<Arc<crate::pandora_unified::GpuAddress>>,
    /// Map and the engine's read locks wait for GPU writes to this span.
    cpu_readback: bool,
    /// With `VICTORY_PAGEPOOL_NATIVE` (`crate::pandora_pagebuf`): a window of the
    /// title's page pool whose `buffer` is reserved, its tiles the pool's
    /// tiles of the pages it shows. Not a copy: nothing is refreshed or
    /// copied back (it is `gpu_resident`); this keeps its tiles in the
    /// pool's books.
    pool: Option<crate::pandora_pagebuf::Window>,
}

/// From crossducking/RAZDA4A-XEN 76b58130 via vix0e0e/VIctory-LITE e66dcc25
/// and advantyx/VIctyx 7f5497c8. The GPU reads the submission's snapshot, so a two-sided
/// shadow's CPU mirror can use pageable process memory. Single-sided buffers
/// and the upload checker still need a D3D12 resource.
enum CardCpu {
    Shared(ID3D12Resource),
    Private { address: usize, size: u64 },
}

pub(crate) static PRIVATE_CPU_BYTES: AtomicU64 = AtomicU64::new(0);

impl CardCpu {
    fn private_enabled() -> bool {
        crate::asked_for!("VICTORY_CARD_CPU_HEAP") && crate::host::own_sends() && !crate::host::upcheck::on()
    }

    fn allocate(size: u64) -> Option<(Self, *mut u8)> {
        use windows_sys::Win32::System::Memory::{MEM_COMMIT, MEM_RESERVE, PAGE_READWRITE, VirtualAlloc};
        if Self::private_enabled() {
            // SAFETY: fresh, zero-filled process pages owned until this mirror drops.
            let data = unsafe { VirtualAlloc(std::ptr::null(), usize::try_from(size).ok()?, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE) };
            if !data.is_null() {
                PRIVATE_CPU_BYTES.fetch_add(size, Ordering::Relaxed);
                return Some((Self::Private { address: data as usize, size }, data.cast()));
            }
        }
        let (buffer, data) = host()?.shared_buffer(size)?;
        Some((Self::Shared(buffer), data))
    }

    fn shared(&self) -> Option<&ID3D12Resource> {
        match self { Self::Shared(buffer) => Some(buffer), Self::Private { .. } => None }
    }
}

impl Drop for CardCpu {
    fn drop(&mut self) {
        if let Self::Private { address, size } = self {
            use windows_sys::Win32::System::Memory::{MEM_RELEASE, VirtualFree};
            // SAFETY: the base of this mirror's VirtualAlloc reservation, released once.
            unsafe { VirtualFree(*address as *mut _, 0, MEM_RELEASE) };
            PRIVATE_CPU_BYTES.fetch_sub(*size, Ordering::Relaxed);
        }
    }
}

/// What a copy in the card's memory ([`cards`]) has beside the buffer
/// shaders see.
struct Card {
    /// The CPU mirror owns the storage that `data` points into. Title memory
    /// is copied into it as into any copy, and what changed in it goes to
    /// the card's side before the next submission.
    staging: CardCpu,
    /// What the card's side held when the submission's shaders started, as
    /// a hash of each 64 KiB piece ([`card_hash_bytes`]: 16 bytes a piece,
    /// not the bytes themselves), in the card's memory too, with its cached
    /// GPU virtual address: set once when shader writes are first declared
    /// for the copy, and compared with hashes of the card's side, on the card,
    /// after each submission that declares some.
    before: std::sync::OnceLock<(ID3D12Resource, u64)>,
    /// Serializes one-time creation of `before` in [`Shadow::card_make_before`].
    before_lock: Mutex<()>,
    /// Offsets of the copy whose bytes changed on the CPU's side and have
    /// not gone to the card's side yet.
    dirty: Mutex<Vec<(usize, usize)>>,
    /// With [`relay`]: the offsets that went from `dirty` to the card's
    /// side, each with the number of the send that took it
    /// ([`card_dirty`]), kept until a fetch sent after it has been merged.
    /// Locked inside `dirty`'s lock.
    sent: Mutex<SentRuns>,
    /// Whether something was put into `dirty` since it was last taken.
    touched: std::sync::atomic::AtomicBool,
    /// The copy itself, set once it is in an `Arc` ([`carded`]): put on
    /// [`TOUCHED`] when `touched` is set.
    me: std::sync::OnceLock<std::sync::Weak<Shadow>>,
    /// The buffers' bytes (the title buffer's, rounded up to 64 KiB).
    size: u64,
    /// Whether this is [`by_address`]'s copy of an arena, and where its card side lies: the bytes
    /// of those on the card are [`ARENA_CARD_BYTES`], not the windows' [`WINDOW_CARD_BYTES`].
    arena: Arena,
}

/// What a [`Card`] is of the ray-tracing arenas of title memory by address.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Arena {
    /// Not an arena's.
    No,
    /// An arena's, its card side in the card's memory.
    OnCard,
    /// An arena's, its card side in the PC's memory: nothing of the card's.
    Spilled,
}

/// Whether the host copies of big title buffers are in the card's own
/// memory (on by default since run 75 showed it holds: the BVH skinning
/// list went from 50.5 to 4.5 ms on the card; `VICTORY_CARD_BUFFERS=0`
/// keeps every copy in the PC's memory, as before. Read when a copy is
/// made, so it takes a fresh start).
///
/// Every host copy was a buffer in the PC's memory that the card reads
/// and writes over the bus, so that our code can fill it and compare it.
/// The title's shaders read almost all their buffer data from a few big
/// title buffers (in the gameplay frame of run 69, 190-330 MB of distinct
/// ranges of the 174 MB heap per list against 0-13 MB elsewhere), and a
/// skinning dispatch of ONE group of 32 threads took 1.8 ms on the card
/// (run 70): the time of some 170 loads one after the other, not of the
/// arithmetic.
///
/// With the switch, a title buffer of [`card_limits`]' size or more has two
/// sides. Shaders see `Shadow::buffer`, in the card's memory. The CPU's
/// side (`Card::staging`, what `Shadow::data` maps) takes title memory as
/// before, and the ranges that changed in it are copied to the card's side
/// before each submission (`Host::card_before`). What shaders wrote is
/// found on the card: after the submission's lists a compute pass of ours
/// compares each declared range, by 64 KiB piece, with the card side's
/// bytes from before (`Card::before`), and only the pieces that differ are
/// fetched and merged into title memory, byte by byte as
/// [`Shadow::copy_back`] does (`Host::card_back`, [`Shadow::card_merge`]).
/// No snapshot is taken and nothing is compared on the CPU for such a copy.
///
/// What it assumes is what [`keeps`] assumes: shaders write a copy only in
/// ranges declared as written. A write outside them is seen by later
/// shaders, as before, and goes back to the title the next time a declared
/// range holds its piece (before: never).
pub(crate) fn cards() -> bool {
    if crate::pandora_native_adapt::sync::engine_labels() {
        // Checked engine packets use the native publication or shared
        // backing directly. A second GPU mirror writes the same buffer
        // from several queues outside the engine's producer order.
        return false;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_BUFFERS").is_none_or(|v| v != "0"))
}

/// Default `(min_mb, max_mb)` for [`card_limits`] chosen from the adapter's
/// local VRAM budget (`DXGI_QUERY_VIDEO_MEMORY_INFO.Budget`), in bytes.
///
/// - Unknown (`None`, e.g. WARP): `(16, 512)` MiB.
/// - `<= 12 GiB` (8–12 GB cards, whose WDDM budget is below 12 GiB): 16 MiB,
///   and 18% of the budget between 512 and 2048 MiB. At 512 an RTX 4070
///   SUPER (budget 11,229 MB) kept 592 MB of copies on the card and 5.7 GB in
///   the PC's memory, which its shaders read over the bus: the opening
///   cutscene's six heaviest compute passes took 42, 32, 27, 22, 19 and 19 ms
///   and the card was 97% busy at 3 fps; at 2048 (1,979 MB on the card) the
///   three heaviest took 0.19, 0.25 and 0.41 ms, all of the title's commands
///   27-44 ms a frame, and the release build ran gameplay at 21-25 fps
///   (2026-11-26, logs coolfox-20261126-134258 / -140021 / -140546).
/// - `> 12 GiB` and `< 20 GiB` (16 GB cards, whose WDDM budget is typically
///   ~13.5–15.2 GiB): `(1, 2048)` MiB. It was `(4, 2048)`: on the RTX 5080
///   (budget 15,209 MB) the play run of 2026-11-26 made 57 copies in the
///   card's memory (925 MB of 2,048, none turned down for room), while the
///   CPU snapshotted 93-96 MB a frame and compared 105-132 MB, 82-100 MB of
///   it in copies of 1 to 4 MiB. Run play-b (50ca4bf41) named the top ones:
///   two copies of 2 MiB compared 4.8 times a frame, 10.1 MB each, with
///   0.03 MB and nothing written back, and two of 3.75 MiB twice a frame.
///   On the card those are a compute pass and a fetch of the pieces that
///   changed. `VICTORY_CARD_BUFFERS_MIN_MB=4` is the old line.
/// - `>= 20 GiB` (24–32+ GB cards): `(1, (budget_mb / 4).min(8192))` MiB,
///   capping at 25% of local budget (at most 8 GiB) so the copies
///   still leave headroom for textures and render targets.
fn default_card_limits_mb(local_vram_budget: Option<u64>) -> (u64, u64) {
    let Some(budget_bytes) = local_vram_budget else {
        return (16, 512);
    };
    let budget_mb = budget_bytes >> 20;
    const TWELVE_GIB_MB: u64 = 12 * 1024;
    const TWENTY_GIB_MB: u64 = 20 * 1024;
    if budget_mb <= TWELVE_GIB_MB {
        // Half a MiB, not sixteen: the copies between half a MiB and sixteen are most of what the
        // CPU searches for shader writes, and the line that counts them says so ("N MB in copies of
        // 1 MiB or more"). On an RTX 5070 Ti Laptop (budget 11,176 MB) at Series X in the dense
        // city the search is 377 MB a frame at 16, which costs 470.4 ms a frame, and 14.7 MB at
        // 0.5, which costs 188.6: eight draw-matched windows, and a 480 s soak at 181.2 median with
        // P90 at 188.4, VRAM 8.1 of 10.7 GB. The bytes the card keeps grow; the budget here caps
        // them and the CPU keeps what does not fit, so this only moves work off the CPU.
        // The floor `resolve_card_limits` applies is what sets this, so 0 says "half a MiB".
        (0, (budget_mb * 18 / 100).clamp(512, 2048))
    } else if budget_mb < TWENTY_GIB_MB {
        (1, 2048)
    } else {
        (1, (budget_mb / 4).min(8192))
    }
}

/// Resolve `(min_bytes, max_bytes)` from the adapter's local VRAM budget and
/// optional explicit MiB overrides from `VICTORY_CARD_BUFFERS_MIN_MB` /
/// `VICTORY_CARD_BUFFERS_MB`.
fn resolve_card_limits(
    local_vram_budget: Option<u64>,
    min_mb_override: Option<u64>,
    max_mb_override: Option<u64>,
) -> (u64, u64) {
    const MIB: u64 = 1 << 20;
    let (default_min_mb, default_max_mb) = default_card_limits_mb(local_vram_budget);
    // Half a MiB is the smallest copy worth handing to the card: below that the per-copy
    // bookkeeping costs more than the search it saves.
    let min_bytes = min_mb_override
        .unwrap_or(default_min_mb)
        .saturating_mul(MIB)
        .max(512 << 10);
    let max_bytes = max_mb_override.unwrap_or(default_max_mb).saturating_mul(MIB);
    (min_bytes, max_bytes)
}

/// The smallest title buffer whose copy goes to the card's memory, and the
/// most bytes of such copies (their "before" twins not counted: a copy
/// shaders write takes its size twice), both in bytes:
/// `VICTORY_CARD_BUFFERS_MIN_MB` and `VICTORY_CARD_BUFFERS_MB`.
/// Defaults scale with the adapter's local VRAM budget (16 MiB / 512 MiB on
/// `<= 12 GiB` budgets, 1 MiB / 2048 MiB on 16 GB cards, 1 MiB / up to 8192 MiB
/// on `>= 20 GiB` budgets), and explicit env vars always override.
fn card_limits() -> (u64, u64) {
    static LIMITS: std::sync::OnceLock<(u64, u64)> = std::sync::OnceLock::new();
    *LIMITS.get_or_init(|| {
        let env_mb = |name: &str| std::env::var(name).ok().and_then(|v| v.trim().parse::<u64>().ok());
        let vram_budget = crate::host::host().and_then(|h| h.video_memory()).map(|[budget, ..]| budget);
        let (mut min_bytes, max_bytes) = resolve_card_limits(
            vram_budget,
            env_mb("VICTORY_CARD_BUFFERS_MIN_MB"),
            env_mb("VICTORY_CARD_BUFFERS_MB"),
        );
        // `VICTORY_CARD_BUFFERS_MIN_KB` (after fxceless c36971b2) says the
        // least size in KiB, so that it can go under 1 MiB: 64 is every title
        // buffer. Copies under 1 MiB are nearly all there are and few bytes;
        // in the PC's memory every load, store and atomic a shader does on
        // them crosses the bus.
        if let Some(kib) = std::env::var("VICTORY_CARD_BUFFERS_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok())
            && kib > 0
        {
            min_bytes = kib << 10;
        }
        tracing::info!(
            vram_budget_mb = vram_budget.map(|b| b >> 20),
            card_buffers_min_kb = min_bytes >> 10,
            card_buffers_max_mb = max_bytes >> 20,
            "card buffer limits"
        );
        (min_bytes, max_bytes)
    })
}

/// Bytes alive of copies' card sides, and of their "before" twins.
static CARD_BYTES: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
#[cfg(feature = "diagnostics")]
static WC_MAPPED_SPAN: AtomicU64 = AtomicU64::new(0);

/// Whether the texture queue leaves room on the card for the card copies
/// of title buffers that are not made yet
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=1`; off by default).
///
/// The copies are made in one burst when the world loads (run 189: 94 of
/// its 95 within two seconds, right before the first world frame), and
/// [`card_for`] makes one only while the card is under eight tenths of its
/// budget. That held as long as the textures picked by index filled the
/// card after the burst. Since the texture queue keeps packed neighbours
/// (52b8060) it fills the card while the world loads: 85% and more at the
/// burst in runs 190 to 192, so one copy of 95 was made, the CPU looked
/// for shader writes in 600 to 720 MB a frame where it had been 30, and
/// the frame went from about 240 to 370-470 ms.
///
/// With the switch, the texture queue's rule (`resource::room`) counts the
/// part of [`card_limits`]' second number that no copy has taken yet as
/// used, and a copy may be made up to nine tenths of the budget: the room
/// it takes was kept for it. After the burst what is kept is what the
/// burst left of the limit (87 MB of 1,024 in run 189).
///
/// On by default from the build after run 199
/// (`VICTORY_CARD_ROOM_FOR_BUFFERS=0`: off, as before). Run 193 had it on and still made 31 copies of 95: the copies
/// and the world's render targets (+1,603 MB) arrive in the same first
/// world frame and raced for the 448 MB left under the line, and a copy
/// turned down is not asked for again (`lookup` asks once), while its room
/// went on being kept (616 MB to the end of the run). So now: the texture
/// queue also keeps room for the targets (`resource::targets_room_kept`),
/// a copy is made up to 97 hundredths of the budget (its room was kept),
/// and the room of a copy turned down is given up ([`CARD_REFUSED`]).
fn card_room_kept_on() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_CARD_ROOM_FOR_BUFFERS").is_none_or(|v| v != "0"))
}

/// Title buffers big enough for a copy in the card's memory that were
/// turned down for want of room, since the start, and their bytes: their
/// copies stay in the PC's memory for as long as the title keeps the
/// buffers, so no room is kept for them any more.
static CARD_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// The bytes of the card's memory the texture queue leaves free for card
/// copies of title buffers not made yet ([`card_room_kept_on`]): 0 with
/// the switch off or without card copies.
pub(crate) fn card_room_kept() -> u64 {
    if !card_room_kept_on() || !cards() {
        return 0;
    }
    // Not more than such copies came to in any session, whatever they may
    // come to: on a card of 24 GB a quarter of its budget was kept for them,
    // 5 GB that never came (941 MB in 97 copies after fifteen minutes), and
    // no texture was made any more with 5 GB of the card free (session
    // play-1125-0127: 1,453 passes refused, the ground and people black).
    const SEEN: u64 = 1 << 30;
    card_limits().1.min(SEEN).saturating_sub(CARD_BYTES[0].load(Ordering::Relaxed) + CARD_REFUSED[1].load(Ordering::Relaxed))
}

/// The copies in the card's memory.
static CARDED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// The copies in the card's memory whose `touched` was set since
/// [`card_dirty`] last took them (a copy may be on it twice). Before, each
/// submission looked at every copy (some 3,900 in the first gameplay area,
/// about 28 submissions a frame) to find the few dozen with changes.
static TOUCHED: Mutex<Vec<std::sync::Weak<Shadow>>> = Mutex::new(Vec::new());

/// `shadow`, just made with a card side, is noted among the copies in the
/// card's memory; the copies let go are dropped from the list once it has
/// doubled since that was last done.
fn carded(shadow: &Arc<Shadow>) {
    static KEPT: AtomicUsize = AtomicUsize::new(0);
    let Some(card) = &shadow.card else {
        return;
    };
    let _ = card.me.set(Arc::downgrade(shadow));
    let mut carded = CARDED.lock().unwrap_or_else(|e| e.into_inner());
    carded.push(Arc::downgrade(shadow));
    if carded.len() >= 2 * KEPT.load(Ordering::Relaxed).max(1024) {
        carded.retain(|weak| weak.strong_count() > 0);
        KEPT.store(carded.len(), Ordering::Relaxed);
    }
}

/// Since the last frame line: bytes copied to card sides and the ranges
/// they were; pieces compared on the card, pieces fetched and their
/// bytes; the waits for the card the fetches added and their microseconds.
pub(crate) static CARD_STATS: [AtomicU64; 7] = [const { AtomicU64::new(0) }; 7];

pub(crate) fn live_span_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed)
        + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + ARENA_CARD_BYTES.load(Ordering::Relaxed)
        + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// [`CARD_STATS`], taken; then the copies in the card's memory, their
/// bytes and their "before" twins' bytes.
pub(crate) fn card_stats() -> [u64; 10] {
    let mut out = [0u64; 10];
    for (i, stat) in CARD_STATS.iter().enumerate() {
        out[i] = stat.swap(0, Ordering::Relaxed);
    }
    out[7] = CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter(|w| w.strong_count() > 0).count() as u64;
    out[8] = local_copy_bytes();
    out[9] = CARD_BYTES[1].load(Ordering::Relaxed);
    out
}

pub(crate) fn local_copy_bytes() -> u64 {
    CARD_BYTES[0].load(Ordering::Relaxed) + WINDOW_CARD_BYTES.load(Ordering::Relaxed)
        + ARENA_CARD_BYTES.load(Ordering::Relaxed) + WINDOW_MAPPED_BYTES.load(Ordering::Relaxed)
}

/// The bytes of the hashes kept on the card for a copy of `size` bytes: 16
/// for each 64 KiB piece (a copy that does not start on a piece boundary
/// has one piece more).
pub(crate) fn card_hash_bytes(size: u64) -> u64 {
    (size / PIECE as u64 + 2) * 16
}

/// Bytes alive of legacy windows' card sides.
static WINDOW_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Bytes alive of the card sides of ray-tracing arenas of title memory by address
/// ([`by_address`]).
static ARENA_CARD_BYTES: AtomicU64 = AtomicU64::new(0);

/// Bytes alive of arenas whose card side is in the PC's memory instead.
static ARENA_SPILLED_BYTES: AtomicU64 = AtomicU64::new(0);

/// The most [`ARENA_CARD_BYTES`] may come to: 4 GiB unless `VICTORY_MEMORY_CARD_MB` says otherwise.
fn arena_card_most() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let mb = std::env::var("VICTORY_MEMORY_CARD_MB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        mb.unwrap_or(4096) << 20
    })
}

/// `(on the card, in the PC's memory, at most on the card)`, in bytes, of the arenas alive.
pub(crate) fn arena_bytes() -> (u64, u64, u64) {
    (ARENA_CARD_BYTES.load(Ordering::Relaxed), ARENA_SPILLED_BYTES.load(Ordering::Relaxed), arena_card_most())
}

/// Adds `len` to `counter` if the sum stays within `most`; otherwise leaves it as it was.
fn take_under(counter: &AtomicU64, len: u64, most: u64) -> bool {
    if counter.fetch_add(len, Ordering::Relaxed) + len > most {
        counter.fetch_sub(len, Ordering::Relaxed);
        return false;
    }
    true
}

/// Bytes alive of windows in card memory the CPU maps.
static WINDOW_MAPPED_BYTES: AtomicU64 = AtomicU64::new(0);

pub(crate) type DirtyRanges = Arc<Vec<(usize, usize)>>;

/// Windows turned away from the card's memory since the start, by its budget
/// or by the allocation limit: copies and bytes.
static WINDOW_ROOM_REFUSED: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// How long a window with a side in the card's memory may be held by no list
/// and no slot before it is let go, in milliseconds
/// (`VICTORY_CARD_WINDOWS_IDLE_MS`; 0, the default: as other windows, five
/// minutes while the PC has RAM free).
///
/// Windows get card room in the order draws first ask for them, until a fifth
/// of the card's budget is left. Most of the windows on the card can sit
/// idle for a long time while every window made after them is read over the
/// bus. One idle this long gives its room back to the next window made.
fn card_windows_idle_ms() -> u64 {
    static MS: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MS.get_or_init(|| {
        std::env::var("VICTORY_CARD_WINDOWS_IDLE_MS").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0)
    })
}

/// What went up, by send: its number, and the offsets, in order and joined
/// (a refresh sends thousands of runs of a few words).
#[derive(Default)]
struct SentRuns(Vec<(u64, DirtyRanges)>);

impl SentRuns {
    #[cfg(test)]
    fn note(&mut self, number: u64, ranges: Vec<(usize, usize)>) {
        self.note_joined(number, Arc::new(joined(ranges)));
    }

    /// `ranges` are in order and joined.
    fn note_joined(&mut self, number: u64, ranges: DirtyRanges) {
        if ranges.is_empty() {
            return;
        }
        match self.0.iter_mut().find(|s| s.0 == number) {
            Some((_, all)) => {
                let mut merged = Vec::with_capacity(all.len() + ranges.len());
                merged.extend_from_slice(all);
                merged.extend_from_slice(&ranges);
                *all = Arc::new(joined(merged));
            }
            None => self.0.push((number, ranges)),
        }
    }

    /// Sends up to `number` are of no use any more.
    fn forget(&mut self, number: u64) {
        self.0.retain(|s| s.0 > number);
    }

    /// Adds to `out` what sends after `number` took of `[from, to)`.
    fn near(&self, number: u64, from: usize, to: usize, out: &mut Vec<(usize, usize)>) {
        for (_, ranges) in self.0.iter().filter(|s| s.0 > number) {
            let first = ranges.partition_point(|r| r.1 <= from);
            out.extend(ranges[first..].iter().take_while(|r| r.0 < to).copied());
        }
    }

    #[cfg(test)]
    fn of(all: &[(usize, usize, u64)]) -> SentRuns {
        let mut sent = SentRuns::default();
        for &(a, b, number) in all {
            sent.note(number, vec![(a, b)]);
        }
        sent
    }
}

/// The copies in the card's memory whose CPU side changed since they were
/// last asked: each with the changed offsets, in order and joined where
/// they touch. The ranges are taken: the caller copies them to the card's
/// side (`Host::card_before`).
///
/// With [`relay`], `sent_as` is the number of the send that takes them
/// (`crate::host`'s order of the queue): each range is noted with it, in
/// the same lock that took it, so that a merge of pieces fetched before
/// that send knows the card did not hold these bytes yet
/// ([`Shadow::card_merge_relay`]). Notes of sends that every fetch still to
/// be merged came after are dropped.
pub(crate) fn card_dirty(sent_as: u64) -> Vec<(Arc<Shadow>, DirtyRanges)> {
    let mut out: Vec<(Arc<Shadow>, DirtyRanges)> = Vec::new();
    let mut touched = std::mem::take(&mut *TOUCHED.lock().unwrap_or_else(|e| e.into_inner()));
    touched.sort_unstable_by_key(|weak| weak.as_ptr() as usize);
    touched.dedup_by(|a, b| a.ptr_eq(b));
    let fetched = RELAY_FETCHED.load(Ordering::Acquire);
    for weak in touched {
        let Some(shadow) = weak.upgrade() else {
            continue;
        };
        let ranges = shadow
            .card
            .as_ref()
            .filter(|c| c.touched.swap(false, Ordering::AcqRel))
            .map(|c| {
                let mut dirty = c.dirty.lock().unwrap_or_else(|e| e.into_inner());
                let ranges = Arc::new(joined(std::mem::take(&mut *dirty)));
                if relay() {
                    let mut sent = c.sent.lock().unwrap_or_else(|e| e.into_inner());
                    sent.forget(fetched);
                    sent.note_joined(sent_as, Arc::clone(&ranges));
                }
                ranges
            });
        if let Some(ranges) = ranges
            && !ranges.is_empty()
        {
            out.push((shadow, ranges));
        }
    }
    out
}

/// For the memory line: the windows outside buffers by where shaders read
/// them and whether they are idle (no draw asked for them for 10 s, and no
/// list or slot holds them). Copies and bytes, four times: on the card and in
/// use, on the card and idle, in the PC's memory and in use, there and idle.
/// Then the windows turned away from the card since the start.
#[cfg(feature = "diagnostics")]
pub(crate) fn windows_by_use() -> [u64; 10] {
    let mut out = [0u64; 10];
    {
        let loose = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let mut seen = std::collections::HashSet::new();
        for s in loose.values().filter(|s| seen.insert(Arc::as_ptr(s) as usize)) {
            let idle = crate::host::long_ago(s.used.load(Ordering::Relaxed), 10_000, 4)
                && Arc::strong_count(s) == 1
                && crate::host::references(&s.buffer) == 1;
            let at = (if s.card.is_some() || s.mapped { 0 } else { 4 }) + if idle { 2 } else { 0 };
            out[at] += 1;
            out[at + 1] += s.len;
        }
    }
    out[8] = WINDOW_ROOM_REFUSED[0].load(Ordering::Relaxed);
    out[9] = WINDOW_ROOM_REFUSED[1].load(Ordering::Relaxed);
    out
}

/// The copies in the card's memory (diagnostics: `crate::host::upcheck`).
pub(crate) fn carded_copies() -> Vec<Arc<Shadow>> {
    CARDED.lock().unwrap_or_else(|e| e.into_inner()).iter().filter_map(std::sync::Weak::upgrade).collect()
}

/// Ranges in order, those that overlap or touch as one.
fn joined(mut ranges: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    if ranges.len() < 2 {
        return ranges;
    }
    // (The sort that finds what is in order already: they come as a few
    // stretches of tens of thousands in order, put behind one another.)
    if !ranges.is_sorted() {
        ranges.sort();
    }
    let mut out = 0;
    for i in 1..ranges.len() {
        let (from, to) = ranges[i];
        if from <= ranges[out].1 {
            ranges[out].1 = ranges[out].1.max(to);
        } else {
            out += 1;
            ranges[out] = (from, to);
        }
    }
    ranges.truncate(out + 1);
    ranges
}

/// Test-only reference for joining [`CardSpan`] piece runs in order so every
/// piece of `runs` appears once.
#[cfg(test)]
pub(crate) fn joined_piece_runs(mut runs: Vec<CardSpan>) -> Vec<CardSpan> {
    runs.sort_unstable_by_key(|r| r.first);
    let mut out: Vec<CardSpan> = Vec::new();
    for run in runs {
        match out.last_mut() {
            Some(last) if run.first <= last.first + last.pieces => {
                last.pieces = last.pieces.max(run.first + run.pieces - last.first);
                last.to = last.to.max(run.to);
            }
            _ => out.push(run),
        }
    }
    out
}

/// A declared range of a copy in the card's memory, as the compare on the
/// card takes it: its offsets in the copy, its first 64 KiB piece (pieces
/// are cut at multiples of 64 KiB of title memory; piece 0 holds offset
/// 0), how many pieces hold it, and where the copy starts in piece 0.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct CardSpan {
    pub(crate) from: u32,
    pub(crate) to: u32,
    pub(crate) first: u32,
    pub(crate) pieces: u32,
    pub(crate) skew: u32,
}

/// [`CardSpan`] for offsets `[from, to)` (`from < to`) of a copy of title
/// memory from `start` on.
fn card_span_of(start: usize, from: usize, to: usize) -> CardSpan {
    let pieces = pieces_of(start, from, to);
    CardSpan {
        from: from as u32,
        to: to as u32,
        first: pieces.start as u32,
        pieces: pieces.len() as u32,
        skew: (start % PIECE) as u32,
    }
}

/// The offsets of piece `i` of `span` that lie in the span, for a copy of
/// `len` bytes of title memory from `start` on: what is fetched and merged
/// of a piece the compare found differing.
fn card_piece_of(start: usize, len: usize, span: &CardSpan, i: u32) -> (usize, usize) {
    let (lo, hi) = piece_at(start, len, (span.first + i) as usize);
    (lo.max(span.from as usize), hi.min(span.to as usize))
}

/// The offsets [`Shadow::card_hashed`] gives, for a card's buffer of `size`
/// bytes for title memory from `start` on.
fn card_hashed_of(start: usize, size: usize, piece: usize) -> (usize, usize) {
    let (lo, hi) = piece_at(start, size, piece);
    (lo & !15, hi.next_multiple_of(16))
}

/// Pieces of `ranges` as sorted disjoint runs (`from`/`to` are piece-aligned
/// bounds, unused by sync rehash passes).
fn card_piece_runs_of(start: usize, len: usize, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
    if ranges.is_empty() || len == 0 {
        return Vec::new();
    }
    let first_base = start / PIECE;
    let total_pieces = (start + len - 1) / PIECE - first_base + 1;
    let words = total_pieces.div_ceil(64);
    let mut bits = vec![0u64; words];
    for &(a, b) in ranges {
        let to = b.min(len);
        if to == 0 {
            continue;
        }
        let from = a.min(to - 1);
        let p0 = (start + from) / PIECE - first_base;
        let p1 = (start + to - 1) / PIECE - first_base;
        if p0 == p1 {
            bits[p0 / 64] |= 1u64 << (p0 & 63);
        } else {
            let w0 = p0 / 64;
            let w1 = p1 / 64;
            if w0 == w1 {
                let count = p1 - p0 + 1;
                let mask = if count == 64 { u64::MAX } else { ((1u64 << count) - 1) << (p0 & 63) };
                bits[w0] |= mask;
            } else {
                bits[w0] |= u64::MAX << (p0 & 63);
                for w in &mut bits[w0 + 1..w1] {
                    *w = u64::MAX;
                }
                let tail = (p1 & 63) + 1;
                bits[w1] |= if tail == 64 { u64::MAX } else { (1u64 << tail) - 1 };
            }
        }
    }
    let skew = (start % PIECE) as u32;
    let mut out = Vec::new();
    let mut run_start: Option<usize> = None;
    let emit = |out: &mut Vec<CardSpan>, s: usize, end: usize| {
        let (lo, _) = piece_at(start, len, s);
        let (_, hi) = piece_at(start, len, end - 1);
        out.push(CardSpan {
            from: lo as u32,
            to: hi as u32,
            first: s as u32,
            pieces: (end - s) as u32,
            skew,
        });
    };
    for (wi, &word) in bits.iter().enumerate() {
        let base = wi * 64;
        if word == 0 {
            if let Some(s) = run_start.take() {
                emit(&mut out, s, base);
            }
            continue;
        }
        if word == u64::MAX {
            if run_start.is_none() {
                run_start = Some(base);
            }
            continue;
        }
        let mut rem = word;
        while rem != 0 {
            let tz = rem.trailing_zeros() as usize;
            let ones = (rem >> tz).trailing_ones() as usize;
            let seg_lo = base + tz;
            let seg_hi = seg_lo + ones;
            match run_start {
                Some(s) if seg_lo == base => {
                    if seg_hi < base + 64 {
                        emit(&mut out, s, seg_hi);
                        run_start = None;
                    }
                }
                Some(s) => {
                    emit(&mut out, s, base);
                    if seg_hi == base + 64 {
                        run_start = Some(seg_lo);
                    } else {
                        emit(&mut out, seg_lo, seg_hi);
                        run_start = None;
                    }
                }
                None => {
                    if seg_hi == base + 64 {
                        run_start = Some(seg_lo);
                    } else {
                        emit(&mut out, seg_lo, seg_hi);
                    }
                }
            }
            if tz + ones >= 64 {
                break;
            }
            rem &= u64::MAX << (tz + ones);
        }
    }
    if let Some(s) = run_start {
        emit(&mut out, s, total_pieces);
    }
    out
}

#[cfg(test)]
mod card_tests {
    use super::{CardSpan, PIECE, card_hashed_of, card_piece_of, card_piece_runs_of, card_span_of, joined, joined_piece_runs};

    #[test]
    fn card_piece_runs_bitset_matches_joined_piece_runs() {
        let check = |start: usize, len: usize, ranges: &[(usize, usize)]| {
            let want: Vec<(u32, u32)> = joined_piece_runs(
                ranges
                    .iter()
                    .filter_map(|&(a, b)| {
                        let to = b.min(len);
                        (to > 0).then(|| card_span_of(start, a.min(to - 1), to))
                    })
                    .collect(),
            )
            .into_iter()
            .map(|s| (s.first, s.pieces))
            .collect();
            let got: Vec<(u32, u32)> = card_piece_runs_of(start, len, ranges)
                .into_iter()
                .map(|s| (s.first, s.pieces))
                .collect();
            assert_eq!(got, want, "start={start:#x} len={len:#x} ranges={ranges:?}");
        };

        let start = 0x1000_1234usize;
        let len = PIECE * 200 + 777;
        check(
            start,
            len,
            &[
                (0, 16),
                (PIECE * 63 - 10, PIECE * 65 + 20),
                (PIECE * 66, PIECE * 135),
                (PIECE * 199, len + 1024),
                (PIECE * 3, PIECE * 3 + 4),
                (PIECE * 4, PIECE * 4 + 4),
                (PIECE * 3 + 12, PIECE * 3 + 16),
            ],
        );
        assert!(card_piece_runs_of(start, len, &[]).is_empty());
        assert!(card_piece_runs_of(start, 0, &[(0, 16)]).is_empty());
        assert!(card_piece_runs_of(start, len, &[(0, 0), (16, 0)]).is_empty());

        // `skew == 0`, `total_pieces % 64 == 0` with last bit set, full 64-bit
        // single-word run (`count == 64`), and odd `a >= b` / `a >= len` inputs.
        check(0x2000_0000, PIECE * 128, &[(0, PIECE * 64), (PIECE * 127, PIECE * 128)]);
        check(0x2000_0000, PIECE * 64, &[(0, PIECE * 64)]);
        check(0x2000_0000, PIECE * 64, &[(PIECE * 10, PIECE * 5), (PIECE * 90, PIECE * 99), (0, 0)]);

        // Fixed-seed randomized parity against `card_span_of` + `joined_piece_runs`.
        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        let mut next = || {
            rng ^= rng << 13;
            rng ^= rng >> 7;
            rng ^= rng << 17;
            rng as usize
        };
        for &(s, l) in &[
            (0x1000_0000usize, PIECE * 64),
            (0x1000_0000, PIECE * 128),
            (0x1000_1234, PIECE * 127 + 1),
            (0x1000_fff0, PIECE * 193 + 33),
            (0x0, PIECE * 3),
        ] {
            for _ in 0..32 {
                let n = next() % 24;
                let mut ranges = Vec::with_capacity(n);
                for _ in 0..n {
                    let a = next() % (l + PIECE * 2);
                    let b = match next() % 6 {
                        0 => a.saturating_add(next() % (PIECE * 80) + 1),
                        1 => next() % (l + PIECE * 2) + 1,
                        _ => a.saturating_add(next() % (PIECE * 3) + 1),
                    };
                    ranges.push((a, b));
                }
                check(s, l, &ranges);
            }
        }
    }

    /// Joined runs hold every piece of the runs given, once, and no other.
    #[test]
    fn piece_runs_join_without_losing_or_adding_pieces() {
        let run = |first: u32, pieces: u32| CardSpan {
            from: first * 65536,
            to: (first + pieces) * 65536,
            first,
            pieces,
            skew: 7,
        };
        let runs = vec![run(40, 1), run(3, 2), run(4, 1), run(5, 3), run(40, 1), run(9, 1), run(41, 2), run(100, 1)];
        let mut wanted: Vec<u32> = runs.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        wanted.sort_unstable();
        wanted.dedup();
        let joined = joined_piece_runs(runs);
        let got: Vec<u32> = joined.iter().flat_map(|r| r.first..r.first + r.pieces).collect();
        assert_eq!(got, wanted);
        assert_eq!(joined.iter().map(|r| (r.first, r.pieces)).collect::<Vec<_>>(), [(3, 5), (9, 1), (40, 3), (100, 1)]);
        assert!(joined.iter().all(|r| r.skew == 7));
        assert!(joined_piece_runs(Vec::new()).is_empty());
    }

    #[test]
    fn joined_in_place_handles_sorted_and_unsorted_ranges() {
        assert_eq!(joined(Vec::new()), Vec::new());
        assert_eq!(joined(vec![(4, 8)]), vec![(4, 8)]);
        assert_eq!(joined(vec![(0, 4), (4, 8), (12, 16), (14, 20)]), vec![(0, 8), (12, 20)]);
        assert_eq!(joined(vec![(20, 24), (4, 8), (6, 12), (24, 28), (0, 2)]), vec![(0, 2), (4, 12), (20, 28)]);
    }

    /// The offsets the compare's shader takes for a piece (`CARD_COMPARE`
    /// in host.rs), before it widens them to 16 bytes.
    fn shader_piece(span: &CardSpan, i: u32) -> (u32, u32) {
        let piece = span.first + i;
        let lo = piece * 65536;
        let lo = if lo > span.skew { lo - span.skew } else { 0 };
        let hi = (piece + 1) * 65536 - span.skew;
        (lo.max(span.from), hi.min(span.to))
    }

    /// The pieces of a span cover it without gaps, and the shader's
    /// arithmetic names the same bytes as ours.
    #[test]
    fn the_shader_and_the_merge_cut_the_same_pieces() {
        for start in [0usize, 4096, PIECE - 16, PIECE, 3 * PIECE + 0x1f00, 0xd_b790_df00] {
            let len = 5 * PIECE + 4096;
            for (from, to) in [(0, len), (0, 1), (16, PIECE), (PIECE - 4, PIECE + 4), (2 * PIECE, len), (12345, 4 * PIECE + 7)] {
                let span = card_span_of(start, from, to);
                let mut at = from;
                for i in 0..span.pieces {
                    let (lo, hi) = card_piece_of(start, len, &span, i);
                    assert_eq!(lo, at, "{start:#x} {from} {to} piece {i}");
                    assert!(hi > lo && hi - lo <= PIECE);
                    assert_eq!(shader_piece(&span, i), (lo as u32, hi as u32), "{start:#x} {from} {to} piece {i}");
                    at = hi;
                }
                assert_eq!(at, to, "{start:#x} {from} {to}");
            }
        }
    }

    /// Changed ranges are joined where they overlap or touch, and only there.
    /// What is fetched of a piece to hash it is what the shader hashes.
    #[test]
    fn a_piece_is_hashed_here_as_on_the_card() {
        for start in [0usize, 0x10_0000, 0xd_5edb_c780, 0x12_3456_7008] {
            for size in [1usize << 16, 5 << 16, 0x20_0000] {
                let span = card_span_of(start, 0, size);
                for i in 0..span.pieces {
                    // As `CARD_COMPARE` has it.
                    let (piece, skew, size) = (span.first + i, span.skew, size as u32);
                    let lo = (piece * 65536).saturating_sub(skew);
                    let hi = ((piece + 1) * 65536 - skew).min(size);
                    let shader = (lo & !15, (hi + 15) & !15);
                    let here = card_hashed_of(start, size as usize, piece as usize);
                    assert_eq!((here.0 as u32, here.1 as u32), shader, "start {start:#x} size {size:#x} piece {piece}");
                }
            }
        }
    }

    #[test]
    fn ranges_join_where_they_touch() {
        assert_eq!(joined(vec![(8, 12), (0, 4), (4, 6), (10, 20), (30, 31)]), [(0, 6), (8, 20), (30, 31)]);
        assert!(joined(Vec::new()).is_empty());
    }
}

/// Whether the copy-back of what shaders wrote runs on a thread of its own,
/// beside the submitting thread and outside the submission lock
/// (`VICTORY_RELAY=1` or `2`; on by default, at `2`; `0` turns it off; not with kept snapshots,
/// [`keeps`]). `crate::host::relay` says what it does; here it changes
/// what a copy keeps:
///
/// - the ranges shaders may be writing are counted per submission
///   ([`Flights`]): a range two flights declared stays closed to refreshes
///   until both have been copied back;
/// - the merge of what the card wrote never stores into memory the card
///   may be writing ([`merge_piece`]): what it learns goes into title
///   memory and into the copy's reference (the snapshot, or the CPU's side
///   of a copy in the card's memory), under that reference's lock;
/// - what goes up to a copy in the card's memory is numbered
///   ([`card_dirty`]), so that a merge can tell the title's bytes the card
///   had not received from bytes the card wrote.
pub(crate) fn relay() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    // On by default (stage 2, `crate::host::relay_exact`); `VICTORY_RELAY=0`
    // turns it off, `=1` asks for the first stage.
    // The crate's own tests run without it unless they ask: several of
    // them look at title memory right after a submission, which the
    // relay's landing thread may still be writing.
    *ON.get_or_init(|| std::env::var("VICTORY_RELAY").map_or(!cfg!(test), |v| v == "1" || v == "2"))
}

/// The submission being prepared (its number among those started): what
/// [`Shadow::writing`] counts a declared range for ([`Flights`]).
static PREPARED: AtomicU64 = AtomicU64::new(0);

/// A submission's preparing begins (`crate::host`, under the submission
/// lock).
pub(crate) fn preparing(number: u64) {
    PREPARED.store(number, Ordering::Relaxed);
}

/// With [`relay`]: the number of the last send of changed ranges to the
/// card (`crate::host`'s order of the queue) that every fetch still to be
/// merged came after. Notes of sends up to it are of no use any more.
static RELAY_FETCHED: AtomicU64 = AtomicU64::new(0);

/// A fetch sent after send `number` is the oldest one that may still be
/// merged ([`RELAY_FETCHED`]).
pub(crate) fn relay_fetched(number: u64) {
    RELAY_FETCHED.fetch_max(number, Ordering::AcqRel);
}

/// With [`relay`]: how many submissions that are not copied back yet
/// declared each range shaders may be writing (range, count, the last
/// submission that declared it).
///
/// Without it a range declared by two flights was one entry, and the end
/// of the first flight's copy-back removed it while the second was still
/// writing: the next refresh would have put title bytes over what the
/// second flight's shaders were writing.
#[derive(Default)]
struct Flights(std::collections::HashMap<(usize, usize), (u32, u64)>);

impl Flights {
    /// Submission `number` declares `range`: counted once for it, however
    /// often it declares it.
    fn declare(&mut self, range: (usize, usize), number: u64) {
        let f = self.0.entry(range).or_insert((0, number));
        if f.0 == 0 || f.1 != number {
            *f = (f.0 + 1, number);
        }
    }

    /// One submission that declared `ranges` (each once) is copied back:
    /// the ranges no other submission still holds, in order.
    fn done(&mut self, ranges: &[(usize, usize)]) -> Vec<(usize, usize)> {
        let mut free = Vec::new();
        for range in ranges {
            match self.0.get_mut(range) {
                Some(f) if f.0 > 1 => f.0 -= 1,
                Some(_) => {
                    self.0.remove(range);
                    free.push(*range);
                }
                // Not counted (declared before anything counted): free.
                None => free.push(*range),
            }
        }
        free.sort_unstable();
        free
    }
}

/// The relay's merge of a stretch of a copy ([`relay`]). `now` is what the
/// card's memory holds, read once; `held` is the copy's reference for the
/// stretch (its snapshot, or the CPU's side of a copy in the card's
/// memory): what the card's memory held when it was last looked at;
/// `title` is title memory as just read. Every byte the card changed
/// (`now` differs from `held`) goes into `title` and into `held`; every
/// other byte of both stays as it is, so a byte the title wrote and the
/// card did not keeps the title's value. Whether `title` changed.
///
/// Nothing is stored into `now`'s source: the card may be writing it for a
/// later flight at this moment, and a store there, even of the value just
/// read, could undo that write. (The merge of a waited-for submission
/// stores every byte of a differing stretch back into the copy.)
fn merge_piece(now: &[u8], held: &mut [u8], title: &mut [u8]) -> bool {
    let mut differs = 0u8;
    for ((n, h), t) in now.iter().zip(held.iter_mut()).zip(title.iter_mut()) {
        let wrote = if *n != *h { 0xffu8 } else { 0 };
        let merged = (*t & !wrote) | (*n & wrote);
        differs |= merged ^ *t;
        *t = merged;
        *h = (*h & !wrote) | (*n & wrote);
    }
    differs != 0
}

/// `[from, to)` without the ranges of `skip`, in order.
fn outside(from: usize, to: usize, mut skip: Vec<(usize, usize)>) -> Vec<(usize, usize)> {
    skip.sort_unstable();
    let mut out = Vec::new();
    let mut at = from;
    for (a, b) in skip {
        if b <= at {
            continue;
        }
        if a >= to {
            break;
        }
        if a > at {
            out.push((at, a));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at, to));
    }
    out
}

/// `[from, to)` without the sorted, non-overlapping ranges of `skip`, written
/// into `out` as offsets relative to `from`.
fn outside_sorted_into(from: usize, to: usize, skip: &[(usize, usize)], out: &mut Vec<(usize, usize)>) {
    out.clear();
    let mut at = from;
    let first = skip.partition_point(|&(_, b)| b <= from);
    for &(a, b) in &skip[first..] {
        if a >= to {
            break;
        }
        if a > at {
            out.push((at - from, a - from));
        }
        at = at.max(b);
    }
    if at < to {
        out.push((at - from, to - from));
    }
}

fn push_dirty_runs(dirty: &mut Vec<(usize, usize)>, runs: impl IntoIterator<Item = (usize, usize)>) {
    for (from, to) in runs {
        if from >= to {
            continue;
        }
        match dirty.last_mut() {
            Some(last) if from <= last.1 && to >= last.0 => *last = (last.0.min(from), last.1.max(to)),
            _ => dirty.push((from, to)),
        }
    }
}

#[cfg(test)]
mod relay_tests {
    use super::{Flights, changed_runs, joined, merge_piece, outside, outside_sorted_into, push_dirty_runs};

    #[test]
    fn outside_sorted_into_matches_outside() {
        let raw = vec![(150, 200), (50, 120), (110, 140), (260, 300), (20, 40)];
        let sorted = joined(raw.clone());
        let mut out = Vec::new();
        for (from, to) in [(0, 320), (40, 260), (100, 210), (140, 150), (300, 400)] {
            outside_sorted_into(from, to, &sorted, &mut out);
            let expected: Vec<(usize, usize)> = outside(from, to, raw.clone())
                .into_iter()
                .map(|(a, b)| (a - from, b - from))
                .collect();
            assert_eq!(out, expected, "range {from}..{to}");
        }
        outside_sorted_into(64, 128, &[], &mut out);
        assert_eq!(out, vec![(0, 64)]);
    }

    #[test]
    fn push_dirty_runs_coalesces_adjacent_and_overlapping_ranges() {
        let mut dirty = Vec::new();
        push_dirty_runs(&mut dirty, [(10, 20), (20, 30), (25, 40), (50, 50), (60, 70), (55, 65)]);
        assert_eq!(dirty, vec![(10, 40), (55, 70)]);
    }

    /// A range two flights declared is free only when both are done, in
    /// either order; a submission that declares it many times counts once.
    #[test]
    fn a_range_stays_closed_until_every_flight_that_declared_it_is_done() {
        let (a, b) = ((0x1000, 0x2000), (0x1800, 0x3000));
        let mut flights = Flights::default();
        for _ in 0..3 {
            flights.declare(a, 7);
        }
        flights.declare(b, 7);
        flights.declare(a, 8);
        // Flight 7 lands: `a` is still flight 8's, `b` was only flight 7's.
        assert_eq!(flights.done(&[a, b]), vec![b]);
        // Declared again meanwhile by a third.
        flights.declare(a, 9);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        assert!(flights.0.is_empty());
        // The later flight first: the same.
        flights.declare(a, 1);
        flights.declare(a, 2);
        assert_eq!(flights.done(&[a]), vec![]);
        assert_eq!(flights.done(&[a]), vec![a]);
        // A range never counted is free at once.
        assert_eq!(flights.done(&[b]), vec![b]);
    }

    /// The merge moves exactly the bytes the card changed, into title
    /// memory and into the reference, and stores nothing else.
    #[test]
    fn the_merge_stores_only_what_the_card_changed() {
        let held0: Vec<u8> = (0..200u32).map(|i| (i * 5 + 1) as u8).collect();
        let mut now = held0.clone();
        for at in [0usize, 3, 4, 5, 64, 199] {
            now[at] ^= 0x33;
        }
        // The title wrote other bytes meanwhile, and one the card wrote too.
        let mut title = held0.clone();
        for at in [1usize, 5, 100] {
            title[at] = 0xee;
        }
        let title0 = title.clone();
        let mut held = held0.clone();
        assert!(merge_piece(&now, &mut held, &mut title));
        for at in 0..200 {
            if now[at] != held0[at] {
                assert_eq!((title[at], held[at]), (now[at], now[at]), "the card's byte at {at}");
            } else {
                assert_eq!((title[at], held[at]), (title0[at], held0[at]), "untouched at {at}");
            }
        }
        // Again with nothing new: nothing changes and nothing is reported.
        let (title1, held1) = (title.clone(), held.clone());
        assert!(!merge_piece(&now, &mut held, &mut title));
        assert_eq!((title, held), (title1, held1));
    }

    #[test]
    fn ranges_are_cut_out() {
        assert_eq!(outside(10, 50, vec![]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(0, 10), (50, 60)]), vec![(10, 50)]);
        assert_eq!(outside(10, 50, vec![(30, 35), (0, 12), (34, 40), (48, 99)]), vec![(12, 30), (40, 48)]);
        assert_eq!(outside(10, 50, vec![(0, 99)]), vec![]);
    }

    /// A model of a copy in the PC's memory under the relay: the card
    /// writes `copy` directly; `snap` is the snapshot; `title` is title
    /// memory. Flight A and flight B declare overlapping ranges and both
    /// are in the air; the title's CPU writes in between and its bytes are
    /// put in beside the flights' (`merge_under_writes`: into the copy and
    /// the snapshot); A lands while B is still writing; then B lands.
    #[test]
    fn two_flights_overlapping_ranges_and_a_cpu_write_in_between() {
        const N: usize = 64;
        let base: Vec<u8> = (0..N as u32).map(|i| i as u8).collect();
        let (mut copy, mut title) = (base.clone(), base.clone());
        // A declares [0, 40), B declares [24, 64): each byte's snapshot is
        // taken when the first range that holds it is declared.
        let (a, b) = ((0usize, 40usize), (24usize, 64usize));
        let mut snap = base.clone();
        // The card runs A: writes 4..12 and 30..34.
        for at in (4..12).chain(30..34) {
            copy[at] = 0xa0;
        }
        // The title's CPU writes 8..10 (over A's bytes), 20 and 50, after
        // A's refresh: the next submission's preparing finds them against
        // the snapshot and puts them in, into the copy and the snapshot.
        for at in [8usize, 9, 20, 50] {
            title[at] = 0x77;
        }
        for (at, n) in changed_runs(&title, &snap) {
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // The card starts B: it has written 32..36 so far, over A's 32..34.
        for at in 32..36 {
            copy[at] = 0xb0;
        }
        // A lands (B still on the card): its range is merged. The copy is
        // read once and not written.
        let seen = copy.clone();
        {
            let mut t = title[a.0..a.1].to_vec();
            assert!(merge_piece(&seen[a.0..a.1], &mut snap[a.0..a.1], &mut t));
            title[a.0..a.1].copy_from_slice(&t);
        }
        assert_eq!(copy, seen, "the merge stores nothing into the copy");
        // A's bytes are in title memory, except where the title wrote
        // after A's shaders did (8, 9: the title's); B's first bytes came
        // along; nothing of B's range beyond A's was touched.
        for at in (4..8).chain(10..12).chain(30..32) {
            assert_eq!(title[at], 0xa0, "A's byte at {at}");
        }
        assert_eq!((title[8], title[9], title[20], title[50]), (0x77, 0x77, 0x77, 0x77));
        for at in 32..36 {
            assert_eq!(title[at], 0xb0, "B's byte so far at {at}");
        }
        // The card finishes B: 36..44.
        for at in 36..44 {
            copy[at] = 0xb1;
        }
        // The title's CPU writes 40 after B's shader did: found against
        // the snapshot at the next preparing, which is before B lands.
        title[40] = 0x55;
        for (at, n) in changed_runs(&title[b.0..b.1], &snap[b.0..b.1]) {
            let at = at + b.0;
            copy[at..at + n].copy_from_slice(&title[at..at + n]);
            snap[at..at + n].copy_from_slice(&title[at..at + n]);
        }
        // B lands.
        let seen = copy.clone();
        {
            let mut t = title[b.0..b.1].to_vec();
            assert!(merge_piece(&seen[b.0..b.1], &mut snap[b.0..b.1], &mut t));
            title[b.0..b.1].copy_from_slice(&t);
        }
        // B's results are there, never replaced by A's older ones.
        for at in 32..36 {
            assert_eq!(title[at], 0xb0);
        }
        for at in (36..40).chain(41..44) {
            assert_eq!(title[at], 0xb1, "B's byte at {at}");
        }
        assert_eq!(title[40], 0x55, "the title wrote it last");
        // In the declared ranges the copy, the snapshot and title memory
        // now agree byte for byte: nothing is left to hand back, and
        // nothing was lost.
        assert_eq!(copy[a.0..b.1], title[a.0..b.1]);
        assert_eq!(snap[a.0..b.1], title[a.0..b.1]);
        // A third merge finds nothing.
        let mut t = title.clone();
        assert!(!merge_piece(&copy, &mut snap, &mut t));
    }

    /// A model of a copy in the card's memory under the relay: `card` is
    /// the card's side, `cpu` the CPU's side, `title` title memory. The
    /// title's changed bytes go into the CPU's side at once and up to the
    /// card with a later send; pieces fetched before that send must not
    /// take the card's older bytes there for something the card wrote.
    #[test]
    fn title_bytes_not_yet_on_the_card_are_not_taken_for_shader_writes() {
        const N: usize = 48;
        let base: Vec<u8> = (0..N as u32).map(|i| (i + 100) as u8).collect();
        let (mut card, mut cpu, mut title) = (base.clone(), base.clone(), base.clone());
        // Flight A's shaders write 10..14 on the card.
        for at in 10..14 {
            card[at] = 0xa0;
        }
        // The title's CPU writes 12 (over A's) and 30; the preparing of
        // the next submission puts both into the CPU's side and notes them
        // to go up (send 5). They are not on the card yet.
        title[12] = 0x77;
        title[30] = 0x78;
        let mut noted = Vec::new();
        for (at, n) in changed_runs(&title, &cpu) {
            cpu[at..at + n].copy_from_slice(&title[at..at + n]);
            noted.push((at, at + n, 5u64));
        }
        // A's pieces are fetched after send 4, before send 5: the fetch
        // holds A's bytes and the card's old bytes at 12 and 30.
        let fetched = card.clone();
        let fetched_after = 4u64;
        // Send 5 goes up behind it.
        for &(a, b, _) in &noted {
            card[a..b].copy_from_slice(&cpu[a..b]);
        }
        // The merge leaves out what went up after the fetch.
        let skip: Vec<(usize, usize)> = noted.iter().filter(|s| s.2 > fetched_after).map(|s| (s.0, s.1)).collect();
        let mut changed = false;
        for (a, b) in outside(0, N, skip) {
            let mut t = title[a..b].to_vec();
            changed |= merge_piece(&fetched[a..b], &mut cpu[a..b], &mut t);
            title[a..b].copy_from_slice(&t);
        }
        assert!(changed);
        // A's bytes arrived; the title's two writes stand, in title memory
        // and on both sides of the copy.
        for at in [10usize, 11, 13] {
            assert_eq!((title[at], cpu[at]), (0xa0, 0xa0));
        }
        assert_eq!((title[12], cpu[12], card[12]), (0x77, 0x77, 0x77));
        assert_eq!((title[30], cpu[30], card[30]), (0x78, 0x78, 0x78));
        assert_eq!(card, cpu);
        assert_eq!(card, title);
        // Without the leaving out, the card's old byte at 30 would have
        // been taken for a shader write and put over the title's.
        let mut wrong_title = title.clone();
        let mut wrong_cpu = cpu.clone();
        merge_piece(&fetched, &mut wrong_cpu, &mut wrong_title);
        assert_eq!(wrong_title[30], base[30]);
    }
}

const NOT_WATCHED: u8 = 2;
/// Watched, not by the kernel but by the guards, when last asked about.
const GUARDED: u8 = 3;

// Fixed-size equality compiles to two SIMD comparisons on Windows x64.
// Only the first or last unequal chunk needs a byte-wise search.
const DIFF_CHUNK: usize = 32;

/// Where `a` and `b` first differ within their common length.
fn first_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    let (offset, a, b) = match a_chunks.iter().zip(b_chunks).position(|(x, y)| x != y) {
        Some(i) => (i * DIFF_CHUNK, &a_chunks[i][..], &b_chunks[i][..]),
        None => (len - a_tail.len(), a_tail, b_tail),
    };
    a.iter().zip(b).position(|(x, y)| x != y).map(|i| offset + i)
}

/// Where `a` and `b` last differ within their common length.
fn last_difference(a: &[u8], b: &[u8]) -> Option<usize> {
    let len = a.len().min(b.len());
    let (a_chunks, a_tail) = a[..len].as_chunks::<DIFF_CHUNK>();
    let (b_chunks, b_tail) = b[..len].as_chunks::<DIFF_CHUNK>();
    if let Some(i) = a_tail.iter().zip(b_tail).rposition(|(x, y)| x != y) {
        return Some(len - a_tail.len() + i);
    }
    let chunk = a_chunks.iter().zip(b_chunks).rposition(|(x, y)| x != y)?;
    a_chunks[chunk]
        .iter()
        .zip(&b_chunks[chunk])
        .rposition(|(x, y)| x != y)
        .map(|i| chunk * DIFF_CHUNK + i)
}

/// Cut backwards to a piece boundary inside the span being scanned. The
/// first cut of a span that does not start on a piece is the span's start:
/// subtracting its offset into the piece would run below it (and wrap).
fn scan_boundary(start: usize, from: usize, at: usize) -> usize {
    at.saturating_sub((start + at) % PIECE).max(from)
}

#[cfg(test)]
mod difference_tests {
    use super::{PIECE, first_difference, last_difference, scan_boundary};

    #[test]
    fn unaligned_parallel_scan_covers_the_first_piece() {
        let span = 48 << 20;
        for start in [0, 1, 31, PIECE - 1] {
            for from in [0, 1, 31, PIECE - 1, PIECE + 3] {
                let end = from + span;
                let cuts = [
                    scan_boundary(start, from, from),
                    scan_boundary(start, from, from + span / 3),
                    scan_boundary(start, from, from + 2 * span / 3),
                    end,
                ];
                assert_eq!(cuts[0], from);
                assert!(cuts.windows(2).all(|pair| pair[0] < pair[1]));
                assert_eq!((start + cuts[1]) % PIECE, 0);
                assert_eq!((start + cuts[2]) % PIECE, 0);
            }
        }
    }

    /// The chunk searches agree with a byte-wise scan across chunk boundaries.
    #[test]
    fn differences_are_found_as_byte_by_byte() {
        let base: Vec<u8> = (0..98u32).map(|i| (i * 7 + 3) as u8).collect();
        for len in [0, 1, 31, 32, 33, 63, 64, 65, 97] {
            let a = &base[1..1 + len];
            let same = a.to_vec();
            assert_eq!(first_difference(&same, a), None);
            assert_eq!(last_difference(&same, a), None);
            for at in 0..len {
                for other in at..len {
                    let mut b = a.to_vec();
                    b[at] ^= 0x80;
                    b[other] ^= 0x01;
                    let first = a.iter().zip(&b).position(|(x, y)| x != y);
                    let last = a.iter().zip(&b).rposition(|(x, y)| x != y);
                    assert_eq!(first_difference(a, &b), first, "{len} {at} {other}");
                    assert_eq!(last_difference(a, &b), last, "{len} {at} {other}");
                }
            }
        }
    }

    #[test]
    fn differences_ignore_bytes_past_the_shorter_slice() {
        let a = [0; 65];
        let mut b = [0; 67];
        b[65] = 1;
        assert_eq!(first_difference(&a, &b), None);
        assert_eq!(last_difference(&b, &a), None);
        b[32] = 1;
        b[64] = 1;
        assert_eq!(first_difference(&b, &a), Some(32));
        assert_eq!(last_difference(&a, &b), Some(64));
    }
}

/// The unit shader writes are looked for and put back in.
const PIECE: usize = 64 << 10;

/// Calls `f` with `[from, to)` cut at multiples of [`PIECE`].
fn for_pieces_of(from: usize, to: usize, mut f: impl FnMut(usize, usize)) {
    let mut at = from;
    while at < to {
        let next = ((at / PIECE + 1) * PIECE).min(to);
        f(at, next);
        at = next;
    }
}

/// Copies `len` bytes, on several threads if they are many: a snapshot of
/// the world's big heap is 100-170 MB per submission, 2-4 GB a frame, and
/// one thread copies some 8 GB/s.
///
/// # Safety
/// Both ranges are valid for `len` bytes and do not overlap.
unsafe fn copy_wide(src: *const u8, dst: *mut u8, len: usize) {
    const PER_THREAD: usize = 16 << 20;
    let threads = (len / PER_THREAD).clamp(1, 6);
    if threads == 1 {
        // SAFETY: the caller's.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let (src, dst, each) = (src as usize, dst as usize, len.div_ceil(threads));
    std::thread::scope(|s| {
        for i in 0..threads {
            let at = (i * each).min(len);
            let n = each.min(len - at);
            s.spawn(move || {
                // SAFETY: a part of the caller's ranges.
                unsafe { std::ptr::copy_nonoverlapping((src + at) as *const u8, (dst + at) as *mut u8, n) };
            });
        }
    });
}

type Job = Box<dyn FnOnce() + Send>;

#[derive(Clone, Copy)]
struct ScopedWork(*const (dyn Fn(usize, usize) + Sync));

// SAFETY: `wide_each_scoped` keeps the borrowed closure alive until every
// helper has left `help_scoped` (`running == 0`) and `work` is `None`.
unsafe impl Send for ScopedWork {}

struct ScopedTask {
    work: ScopedWork,
    len: usize,
    grain: usize,
    chunks: usize,
    panicked: bool,
}

struct WorkQueue {
    jobs: std::collections::VecDeque<Job>,
    scoped: Option<ScopedTask>,
    scoped_waiting: bool,
}

/// Threads kept for [`wide`]: what they are to do, and the word that there
/// is something.
struct Workers {
    queue: Mutex<WorkQueue>,
    more: std::sync::Condvar,
    idle: std::sync::Condvar,
    /// How many queued `Job`s there are, for [`spin`].
    there: std::sync::atomic::AtomicUsize,
    /// Unclaimed chunks of the active scoped task (> 0 while work remains).
    scoped_rem: std::sync::atomic::AtomicIsize,
    /// Helpers currently executing the active scoped task.
    scoped_running: AtomicUsize,
    /// How many [`Hot`] stand: while one does, an idle helper waits awake
    /// ([`passes_hot_us`]).
    hot: AtomicUsize,
    /// [`now_us`] of the last job begun or ended, or of the last [`hot`].
    busy_at: AtomicU64,
}

/// Microseconds since the first call (for [`Workers::busy_at`]).
fn now_us() -> u64 {
    static BASE: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
    BASE.get_or_init(std::time::Instant::now).elapsed().as_micros() as u64
}

static HOT_US: AtomicU64 = AtomicU64::new(u64::MAX);

/// `VICTORY_PASSES_HOT` (read here; microseconds, `0` by default: off, as
/// before): while a submission is prepared ([`hot`], from its start to its
/// end) the helpers are woken at its start, and an idle one waits awake for
/// the next pass instead of sleeping, up to this long after the last work
/// or the start, giving way to other threads of its core now and then
/// (`yield_now`). A pass then finds them awake, and the waking at the start
/// overlaps the submission's asking and planning. Only when work starts
/// changes, not what is done nor by whom it may be done.
///
/// Measured in the title with `1` (the helpers woken at each submission's
/// start, back asleep soon after; RTX 4090, Ryzen 9 7950X3D, DLSS Quality,
/// the walking route through the first boat mission at the 30 fps cap): the
/// longest frame walking went from 525 to 145 ms, 29.1 to 29.3 fps. Longer
/// values keep cores spinning: in `wide_tests::pass_overhead` 2000 (with the
/// submitting thread also waiting awake at the join) cut a pass's cost
/// beyond its work from 18 to 3 us on an idle machine, but with more
/// threads busy than cores (40 on 32) it grew from 28 to 119 us, the
/// spinning helpers taking the cores the submitting thread and the title
/// need.
pub(crate) fn passes_hot_us() -> u64 {
    let v = HOT_US.load(Ordering::Relaxed);
    if v != u64::MAX {
        return v;
    }
    let v = std::env::var("VICTORY_PASSES_HOT").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0);
    HOT_US.store(v, Ordering::Relaxed);
    v
}

/// Tests and benchmarks: [`passes_hot_us`] (`None`: as the environment
/// says).
#[cfg(test)]
pub(crate) fn set_passes_hot(hot: Option<u64>) {
    HOT_US.store(hot.unwrap_or(u64::MAX), Ordering::Relaxed);
}

/// While held, the helpers of [`wide`] are kept awake ([`passes_hot_us`]).
pub(crate) struct Hot(bool);

/// Keeps the helpers awake for a while ([`passes_hot_us`]): taken where a
/// submission's preparing begins, dropped where it ends.
pub(crate) fn hot() -> Hot {
    if passes_hot_us() == 0 {
        return Hot(false);
    }
    let workers = workers();
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    if workers.hot.fetch_add(1, Ordering::AcqRel) == 0 {
        // Woken now, they are awake when the first pass comes.
        let _queue = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        workers.more.notify_all();
    }
    Hot(true)
}

impl Drop for Hot {
    fn drop(&mut self) {
        if self.0 {
            workers().hot.fetch_sub(1, Ordering::AcqRel);
        }
    }
}

/// With [`hot`]: whether an idle helper is to stay awake.
fn stay_awake(workers: &Workers) -> bool {
    let most = passes_hot_us();
    most != 0
        && workers.hot.load(Ordering::Acquire) > 0
        && now_us().saturating_sub(workers.busy_at.load(Ordering::Relaxed)) < most
}

/// Waits awake until `there` says so, `VICTORY_WIDE_SPIN` microseconds at
/// most (0, the default: not at all): asleep, a thread is woken in 50 us and
/// more, 95 times a frame.
fn spin(there: impl Fn() -> bool) {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    let most = *MOST.get_or_init(|| std::env::var("VICTORY_WIDE_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0));
    spin_for(most, there);
}

/// Waits awake until `there` says so, `most` microseconds at most (0: not at
/// all).
pub(crate) fn spin_for(most: u64, there: impl Fn() -> bool) {
    if most == 0 {
        return;
    }
    let began = std::time::Instant::now();
    while !there() && (began.elapsed().as_micros() as u64) < most {
        for _ in 0..16 {
            std::hint::spin_loop();
        }
    }
}

/// `VICTORY_WAIT_SPIN=<microseconds>` (0, the default: not at all): how long
/// the thread that spread work over helpers ([`wide`], `crate::land`'s
/// pools) waits awake for the last of it before it sleeps.
///
/// Why: that thread is the one a frame waits for (the submitting thread, 50
/// to 54 ms of a 57 ms frame in session 2026-11-28 00:45). It does its own
/// share, and then sleeps until a helper is done with its last piece, which
/// is microseconds away more often than not; woken, it is not running for 50
/// us and more (2 to 4 ms a frame of "woken, not running yet" on the frame's
/// chain, timeline of 2026-11-27). `VICTORY_WIDE_SPIN` keeps the helpers awake
/// too, after every job, on cores the title's threads want; this is the one
/// waiting thread, for a bounded time, and only while helpers are at work.
pub(crate) fn wait_spin() -> u64 {
    static MOST: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MOST.get_or_init(|| {
        let most = std::env::var("VICTORY_WAIT_SPIN").ok().and_then(|v| v.trim().parse().ok()).unwrap_or(0u64).min(2000);
        if most > 0 {
            tracing::info!(
                micros = most,
                "the thread that spreads work over helpers waits awake for the last of it (VICTORY_WAIT_SPIN)"
            );
        }
        most
    })
}

/// How many threads are kept for [`wide`]: three eighths of the logical processors, 2 to 8
/// (`VICTORY_WIDE_THREADS=<n>`, 1 to 32, in its place). A quarter of them, 2 to 6, until
/// 2026-11-27: on 16 logical processors 4 threads; with 8, the opening's cutscenes had 13
/// seconds of 256 at 40 ms a frame or more in place of 28, and the stretch in which a scene
/// streams in 38.9 ms a frame in place of 41.6 (runs v5q, v6q; gameplay not measured, the
/// title's own threads want processors there, hence 6 of 16).
fn wide_threads() -> usize {
    static ASKED: std::sync::OnceLock<Option<usize>> = std::sync::OnceLock::new();
    let asked = *ASKED.get_or_init(|| {
        let n = std::env::var("VICTORY_WIDE_THREADS").ok()?.trim().parse::<usize>().ok()?.clamp(1, 32);
        tracing::info!(n, "threads kept for refreshes on several threads (VICTORY_WIDE_THREADS)");
        Some(n)
    });
    asked.unwrap_or_else(|| std::thread::available_parallelism().map_or(4, |n| n.get() * 3 / 8).clamp(2, 8))
}

fn run_scoped_helper(workers: &Workers, work: ScopedWork, len: usize, grain: usize, chunks: usize) {
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    let _working = crate::timeline::span("a scoped job for another thread");
    let mut panicked = false;
    loop {
        let prev = workers.scoped_rem.fetch_sub(1, Ordering::Relaxed);
        if prev <= 0 {
            break;
        }
        let chunk_idx = chunks - prev as usize;
        let lo = chunk_idx * grain;
        let hi = (lo + grain).min(len);
        // SAFETY: counted in `scoped_running`, so `wide_each_scoped` has not returned.
        let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| unsafe { (*work.0)(lo, hi) }));
        if ran.is_err() {
            panicked = true;
            break;
        }
    }
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    if panicked {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(s) = q.scoped.as_mut() {
            s.panicked = true;
        }
    }
    if workers.scoped_running.fetch_sub(1, Ordering::AcqRel) == 1 {
        let q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.scoped_waiting {
            workers.idle.notify_all();
        }
    }
}

fn workers() -> &'static Workers {
    static WORKERS: std::sync::OnceLock<Workers> = std::sync::OnceLock::new();
    static STARTED: std::sync::Once = std::sync::Once::new();
    let workers = WORKERS.get_or_init(|| Workers {
        queue: Mutex::new(WorkQueue {
            jobs: std::collections::VecDeque::new(),
            scoped: None,
            scoped_waiting: false,
        }),
        more: std::sync::Condvar::new(),
        idle: std::sync::Condvar::new(),
        there: std::sync::atomic::AtomicUsize::new(0),
        scoped_rem: std::sync::atomic::AtomicIsize::new(0),
        scoped_running: AtomicUsize::new(0),
        hot: AtomicUsize::new(0),
        busy_at: AtomicU64::new(0),
    });
    STARTED.call_once(|| {
        for i in 0..wide_threads() {
            let _ = std::thread::Builder::new().name(format!("victory-wide-{i}")).spawn(move || {
                crate::cores::keep_helper_on_fast_cores("victory-wide");
                let mut priority = crate::cores::Priority::new();
                let workers = WORKERS.get().expect("made above");
                enum Pick {
                    Job(Job),
                    Scoped(ScopedWork, usize, usize, usize),
                }
                loop {
                    priority.keep();
                    let pick = 'found: loop {
                        // A little while awake first: the next work comes
                        // within microseconds more often than not.
                        spin(|| workers.there.load(Ordering::Acquire) > 0 || workers.scoped_rem.load(Ordering::Acquire) > 0);
                        // While a submission is prepared: awake until work
                        // comes (`passes_hot_us`).
                        let mut turns = 0u32;
                        while workers.there.load(Ordering::Acquire) == 0
                            && workers.scoped_rem.load(Ordering::Acquire) <= 0
                            && stay_awake(workers)
                        {
                            for _ in 0..32 {
                                std::hint::spin_loop();
                            }
                            turns = turns.wrapping_add(1);
                            if turns.is_multiple_of(16) {
                                std::thread::yield_now();
                            }
                        }
                        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
                        loop {
                            if let Some(ref s) = q.scoped
                                && workers.scoped_rem.load(Ordering::Relaxed) > 0
                            {
                                let pick = Pick::Scoped(s.work, s.len, s.grain, s.chunks);
                                workers.scoped_running.fetch_add(1, Ordering::AcqRel);
                                break 'found pick;
                            }
                            if let Some(job) = q.jobs.pop_front() {
                                workers.there.fetch_sub(1, Ordering::AcqRel);
                                break 'found Pick::Job(job);
                            }
                            if stay_awake(workers) {
                                break;
                            }
                            q = workers.more.wait(q).unwrap_or_else(|e| e.into_inner());
                        }
                    };
                    match pick {
                        Pick::Scoped(work, len, grain, chunks) => run_scoped_helper(workers, work, len, grain, chunks),
                        Pick::Job(job) => {
                            workers.busy_at.store(now_us(), Ordering::Relaxed);
                            let _working = crate::timeline::span("a job for another thread");
                            job();
                            workers.busy_at.store(now_us(), Ordering::Relaxed);
                        }
                    }
                }
            });
        }
    });
    workers
}

/// Runs `jobs` on the kept threads and on this one, and returns when all
/// of them are done. The jobs copy and compare memory; they do not panic.
fn wide(jobs: Vec<Job>) {
    if jobs.len() < 2 {
        for job in jobs {
            job();
        }
        return;
    }
    let _wide = crate::timeline::span("work spread over threads");
    drop(Beside(Some(queued(jobs, 1))));
}

/// Jobs left of those [`queued`] put on the kept threads' queue: under the
/// lock, the count waited on, and the same count read without it.
type Left = (Arc<(Mutex<usize>, std::sync::Condvar)>, Arc<std::sync::atomic::AtomicUsize>);

/// Puts `jobs` on the kept threads' queue and wakes them, `here` of them
/// left for this thread to take first.
fn queued(jobs: Vec<Job>, here: usize) -> Left {
    let workers = workers();
    // Helpers woken: one for each job beyond the one this thread takes
    // first, at most all of them. All were woken for every call (4 for 2
    // jobs), and those that found nothing went back to sleep; a helper busy
    // meanwhile looks at the queue before it sleeps again, and this thread
    // takes what nobody took.
    let wake = jobs.len().saturating_sub(here).min(wide_threads());
    let left = Arc::new((Mutex::new(jobs.len()), std::sync::Condvar::new()));
    // Jobs not done yet, for [`wait_spin`]: read without the lock the helpers
    // take when they are done (the count under the lock is the one waited on).
    let undone = Arc::new(std::sync::atomic::AtomicUsize::new(jobs.len()));
    {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        for job in jobs {
            let left = left.clone();
            let undone = undone.clone();
            workers.there.fetch_add(1, Ordering::AcqRel);
            q.jobs.push_back(Box::new(move || {
                job();
                undone.fetch_sub(1, Ordering::Release);
                let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
                *n -= 1;
                if *n == 0 {
                    left.1.notify_all();
                }
            }));
        }
    }
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    (left, undone)
}

/// Copies going on on the kept threads while this one does other work.
/// Dropping it waits for them, this thread taking jobs off the queue
/// meanwhile.
pub(crate) struct Beside(Option<Left>);

impl Beside {
    /// Waits for the copies.
    pub(crate) fn join(self) {}
}

impl Drop for Beside {
    fn drop(&mut self) {
        let Some((left, undone)) = self.0.take() else {
            return;
        };
        let workers = workers();
        loop {
            let job = workers.queue.lock().unwrap_or_else(|e| e.into_inner()).jobs.pop_front();
            match job {
                Some(job) => {
                    workers.there.fetch_sub(1, Ordering::AcqRel);
                    job()
                }
                None => break,
            }
        }
        spin_for(wait_spin(), || undone.load(Ordering::Acquire) == 0);
        spin(|| left.0.try_lock().is_ok_and(|n| *n == 0));
        let mut n = left.0.lock().unwrap_or_else(|e| e.into_inner());
        while *n > 0 {
            n = left.1.wait(n).unwrap_or_else(|e| e.into_inner());
        }
    }
}

/// `copies` (from, to, bytes: apart) begun on the kept threads; the copies
/// are done when the result is dropped.
pub(crate) fn copy_beside(copies: Vec<(usize, usize, usize)>) -> Beside {
    if copies.is_empty() {
        return Beside(None);
    }
    Beside(Some(queued(copy_jobs(copies), 0)))
}

/// [`wide`], for the host's own work on host copies (a submission's
/// refreshes, the merge of what shaders wrote to card copies).
pub(crate) fn wide_run(jobs: Vec<Box<dyn FnOnce() + Send>>) {
    wide(jobs);
}

/// Zero-allocation scoped parallel chunked iteration over `0..len` in steps
/// of `grain`, running on the persistent `victory-wide` helpers and this thread.
/// Shares `workers.queue` directly (1 lock on entry, 0 locks on exit for
/// non-last helpers, 0 heap allocations). Falls back inline if nested.
pub(crate) fn wide_each_scoped(len: usize, grain: usize, f: &(dyn Fn(usize, usize) + Sync)) {
    let grain = grain.max(1);
    if len == 0 {
        return;
    }
    if len <= grain || wide_threads() == 0 {
        f(0, len);
        return;
    }
    let workers = workers();
    let _wide = crate::timeline::span("work spread over threads");
    // SAFETY: erased lifetime is strictly bounded by `q.scoped = None` after
    // `scoped_running == 0` below before this function returns or unwinds.
    let work = ScopedWork(unsafe {
        std::mem::transmute::<*const (dyn Fn(usize, usize) + Sync + '_), *const (dyn Fn(usize, usize) + Sync + 'static)>(f)
    });
    let chunks = len.div_ceil(grain);
    let claimed = {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if q.scoped.is_some() {
            false
        } else {
            q.scoped = Some(ScopedTask {
                work,
                len,
                grain,
                chunks,
                panicked: false,
            });
            q.scoped_waiting = false;
            workers.scoped_rem.store(chunks as isize, Ordering::Release);
            true
        }
    };
    if !claimed {
        let mut lo = 0;
        while lo < len {
            let hi = (lo + grain).min(len);
            f(lo, hi);
            lo = hi;
        }
        return;
    }
    let wake = (chunks - 1).min(wide_threads());
    if wake >= wide_threads() {
        workers.more.notify_all();
    } else {
        (0..wake).for_each(|_| workers.more.notify_one());
    }
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        loop {
            let prev = workers.scoped_rem.fetch_sub(1, Ordering::Relaxed);
            if prev <= 0 {
                break;
            }
            let chunk_idx = chunks - prev as usize;
            let lo = chunk_idx * grain;
            f(lo, (lo + grain).min(len));
        }
    }));
    workers.scoped_rem.store(0, Ordering::Release);
    workers.busy_at.store(now_us(), Ordering::Relaxed);
    spin(|| workers.scoped_running.load(Ordering::Acquire) == 0);
    let panicked = {
        let mut q = workers.queue.lock().unwrap_or_else(|e| e.into_inner());
        if workers.scoped_running.load(Ordering::Acquire) > 0 {
            q.scoped_waiting = true;
            while workers.scoped_running.load(Ordering::Acquire) > 0 {
                q = workers.idle.wait(q).unwrap_or_else(|e| e.into_inner());
            }
            q.scoped_waiting = false;
        }
        q.scoped.take().is_some_and(|s| s.panicked)
    };
    if let Err(panic) = ran {
        std::panic::resume_unwind(panic);
    }
    assert!(!panicked, "a scoped wide job panicked");
}

/// Calls `work` with every number under `n`, on the kept threads and on
/// this one, the next number to whichever is free: for thousands of small
/// pieces of work, where a job each ([`wide`]) is mostly the jobs' queue.
pub(crate) fn wide_each(n: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    if n == 0 {
        return;
    }
    if n == 1 {
        work(0);
        return;
    }
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let threads = (wide_threads() + 1).min(n);
    // Claim small chunks per atomic fetch to avoid cross-core cache-line
    // bouncing on `next` when dispatching hundreds/thousands of tiny spans.
    let chunk = (n / (threads * 8)).clamp(1, 16);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                loop {
                    let start = next.fetch_add(chunk, Ordering::Relaxed);
                    if start >= n {
                        break;
                    }
                    let end = (start + chunk).min(n);
                    for i in start..end {
                        work(i);
                    }
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

#[cfg(test)]
pub(crate) fn wide_each_from(n: usize, single: usize, chunk: usize, work: impl Fn(usize) + Send + Sync + 'static) {
    let (single, chunk) = (single.min(n), chunk.max(1));
    if chunk == 1 {
        return wide_each(n, work);
    }
    let threads = (wide_threads() + 1).min(shares(n, single, chunk));
    if threads < 2 {
        (0..n).for_each(work);
        return;
    }
    let next = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let work = Arc::new(work);
    let jobs = (0..threads)
        .map(|_| {
            let (next, work) = (next.clone(), work.clone());
            Box::new(move || {
                while let Some((from, to)) = claim(&next, n, single, chunk) {
                    (from..to).for_each(|i| work(i));
                }
            }) as Job
        })
        .collect();
    wide(jobs);
}

/// How many shares [`claim`] cuts `n` numbers into.
#[cfg(test)]
fn shares(n: usize, single: usize, chunk: usize) -> usize {
    let single = single.min(n);
    single + (n - single).div_ceil(chunk.max(1))
}

/// The next numbers under `n` for one thread, counted on in `next`: one while
/// they are under `single`, then up to `chunk`. `None`: all are taken.
#[cfg(test)]
fn claim(next: &std::sync::atomic::AtomicUsize, n: usize, single: usize, chunk: usize) -> Option<(usize, usize)> {
    let mut from = next.load(Ordering::Relaxed);
    loop {
        if from >= n {
            return None;
        }
        let to = if from < single { from + 1 } else { (from + chunk).min(n) };
        match next.compare_exchange_weak(from, to, Ordering::Relaxed, Ordering::Relaxed) {
            Ok(_) => return Some((from, to)),
            Err(now) => from = now,
        }
    }
}

/// About this many bytes to a piece of work for [`wide`].
const WIDE_JOB: usize = 1 << 20;

/// `copies` (from, to, bytes) as pieces of work of about [`WIDE_JOB`]
/// bytes each: long ones cut, short ones together.
fn copy_jobs(copies: Vec<(usize, usize, usize)>) -> Vec<Job> {
    let mut jobs: Vec<Job> = Vec::new();
    let mut group: Vec<(usize, usize, usize)> = Vec::new();
    let mut bytes = 0;
    let flush = |group: &mut Vec<(usize, usize, usize)>, jobs: &mut Vec<Job>| {
        let group = std::mem::take(group);
        if !group.is_empty() {
            jobs.push(Box::new(move || {
                for (src, dst, len) in group {
                    // SAFETY: the caller keeps the disjoint mappings live for each job.
                    unsafe { std::ptr::copy_nonoverlapping(src as *const u8, dst as *mut u8, len) };
                }
            }));
        }
    };
    for (src, dst, len) in copies {
        let mut at = 0;
        while at < len {
            let n = (WIDE_JOB - bytes).min(len - at);
            group.push((src + at, dst + at, n));
            at += n;
            bytes += n;
            if bytes >= WIDE_JOB {
                flush(&mut group, &mut jobs);
                bytes = 0;
            }
        }
    }
    flush(&mut group, &mut jobs);
    jobs
}

#[cfg(test)]
mod wide_tests {
    use super::{Job, WIDE_JOB, copy_jobs, wide};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Waits awake `us` microseconds.
    fn busy(us: u64) {
        let began = std::time::Instant::now();
        while (began.elapsed().as_micros() as u64) < us {
            std::hint::spin_loop();
        }
    }

    #[test]
    fn wide_each_scoped_visits_every_index_once_and_handles_nesting() {
        for &(len, grain) in &[(0, 1), (1, 1), (7, 8), (64, 1), (1000, 8), (1003, 13)] {
            let hits: Vec<AtomicUsize> = (0..len).map(|_| AtomicUsize::new(0)).collect();
            super::wide_each_scoped(len, grain, &|lo, hi| {
                for slot in &hits[lo..hi] {
                    slot.fetch_add(1, Ordering::Relaxed);
                }
            });
            for (i, slot) in hits.iter().enumerate() {
                assert_eq!(slot.load(Ordering::Relaxed), 1, "len={len} grain={grain} index={i}");
            }
        }
        // Nested call inside an active scoped batch must fall back inline without deadlocking.
        let total = AtomicUsize::new(0);
        super::wide_each_scoped(32, 4, &|lo, hi| {
            super::wide_each_scoped(hi - lo, 2, &|a, b| {
                total.fetch_add(b - a, Ordering::Relaxed);
            });
        });
        assert_eq!(total.load(Ordering::Relaxed), 32);
    }

    /// What a pass costs beyond its work (`VICTORY_PASSES_HOT`): passes of
    /// as many pieces as there are threads, each 20 us of work, with 300 us
    /// of the submitting thread's own work between them (as between a
    /// submission's passes), as before (the helpers asleep between passes)
    /// and with the helpers kept awake. Run with `cargo test --release -p
    /// victory-gpu -- --ignored --nocapture pass_overhead`.
    #[test]
    #[ignore = "benchmark"]
    fn pass_overhead() {
        const WORK: u64 = 20;
        const PASSES: usize = 400;
        let pieces = super::wide_threads() + 1;
        // `VICTORY_BENCH_LOAD=n`: n threads busy beside, as the title's are.
        let load: usize = std::env::var("VICTORY_BENCH_LOAD").ok().and_then(|v| v.parse().ok()).unwrap_or(0);
        let stop = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let busy_threads: Vec<_> = (0..load)
            .map(|_| {
                let stop = stop.clone();
                std::thread::spawn(move || {
                    let mut x = 0u64;
                    while !stop.load(Ordering::Relaxed) {
                        for i in 0..10_000u64 {
                            x = std::hint::black_box(x.wrapping_mul(31).wrapping_add(i));
                        }
                    }
                })
            })
            .collect();
        for (name, hot) in [("as before", 0), ("helpers hot", 2000)] {
            super::set_passes_hot(Some(hot));
            let _hot = super::hot();
            let mut took: Vec<f64> = Vec::with_capacity(PASSES);
            for _ in 0..PASSES {
                busy(300);
                let began = std::time::Instant::now();
                super::wide_each(pieces, |_| busy(WORK));
                took.push(began.elapsed().as_secs_f64() * 1e6 - WORK as f64);
            }
            took.sort_by(f64::total_cmp);
            let mean = took.iter().sum::<f64>() / PASSES as f64;
            println!(
                "{name} ({load} threads busy beside): {pieces} pieces of {WORK} us on {} threads and this one: beyond the work \
                 {mean:.1} us a pass in the mean, median {:.1}, p90 {:.1}; for 24 passes {:.2} ms",
                super::wide_threads(),
                took[PASSES / 2],
                took[PASSES * 9 / 10],
                mean * 24.0 / 1000.0
            );
        }
        super::set_passes_hot(None);
        stop.store(true, Ordering::Relaxed);
        busy_threads.into_iter().for_each(|t| t.join().unwrap());
    }

    /// With the helpers kept awake ([`super::hot`]), every job still runs
    /// once, and `wide` returns only when all have.
    #[test]
    fn hot_helpers_run_every_job() {
        super::set_passes_hot(Some(2000));
        let hot = super::hot();
        for n in [2usize, 3, 7, 40, 1000] {
            let done = Arc::new(AtomicUsize::new(0));
            let seen = done.clone();
            super::wide_each(n, move |_| {
                seen.fetch_add(1, Ordering::Relaxed);
            });
            assert_eq!(done.load(Ordering::Relaxed), n);
        }
        drop(hot);
        super::set_passes_hot(None);
    }

    /// Every job runs once, however many there are, and `wide` returns
    /// only when all have.
    #[test]
    fn all_jobs_run_before_wide_returns() {
        for n in [0usize, 1, 2, 7, 300] {
            let ran = Arc::new(AtomicUsize::new(0));
            let jobs: Vec<Job> = (0..n)
                .map(|i| {
                    let ran = ran.clone();
                    Box::new(move || {
                        ran.fetch_add(i + 1, Ordering::Relaxed);
                    }) as Job
                })
                .collect();
            wide(jobs);
            assert_eq!(ran.load(Ordering::Relaxed), n * (n + 1) / 2, "{n} jobs");
        }
    }

    /// Copies cut into jobs copy every byte once: long ones, short ones
    /// and empty ones.
    #[test]
    fn copies_cut_into_jobs_copy_the_same_bytes() {
        let len = 3 * WIDE_JOB + 12345;
        let src: Vec<u8> = (0..len).map(|i| (i * 31 + i / 977) as u8).collect();
        let mut dst = vec![0u8; len];
        let (s, d) = (src.as_ptr() as usize, dst.as_mut_ptr() as usize);
        // Ranges of the buffer, each to the same offsets of the other.
        let cuts = [0, 1, 1, 4096, 70_000, WIDE_JOB + 3, 2 * WIDE_JOB + 3, 2 * WIDE_JOB + 9, len];
        let copies: Vec<(usize, usize, usize)> = cuts.windows(2).map(|w| (s + w[0], d + w[0], w[1] - w[0])).collect();
        let jobs = copy_jobs(copies);
        assert!(jobs.len() >= 3);
        wide(jobs);
        assert!(src == dst);
    }


}

/// What [`Shadow::copy_back`] does with a piece that differs from the
/// snapshot: `host` is the copy's bytes there, `old` the snapshot's. From
/// the first byte that differs to the last, title memory is read into
/// `title` (scratch, sized to that stretch) by `read` (the stretch's offset
/// in the piece, where to), the GPU's bytes are put in and `host` takes the
/// result. The stretch's offset in the piece and its length if that changed
/// title memory; none if nothing differs or title memory is not there.
/// `runs` takes the runs of the stretch (offsets into `title`, lengths)
/// whose bytes are the GPU's and differ from the title's as read: only
/// those are to be written, so a title write that lands between the read
/// and the write elsewhere in the stretch stays (upstream VIctory #2009).
/// `mask` is scratch.
fn back_piece(
    host: &mut [u8],
    old: &[u8],
    title: &mut Vec<u8>,
    mask: &mut Vec<u8>,
    runs: &mut Vec<(usize, usize)>,
    read: impl FnOnce(usize, &mut [u8]) -> bool,
) -> Option<(usize, usize)> {
    runs.clear();
    // From the first byte that differs to the last: title memory is read
    // and written there only (a shader that sets a few words of a piece
    // cost a read, a walk and a write of all 64 KiB of it).
    let first = first_difference(host, old)?;
    let last = last_difference(host, old).unwrap_or(first);
    let n = last + 1 - first;
    let (host, old) = (&mut host[first..=last], &old[first..=last]);
    title.clear();
    title.resize(n, 0);
    if !read(first, title) {
        return None;
    }
    // Title memory with the GPU's bytes put in; the copy takes the title's
    // bytes in turn.
    // Without a branch, so the loop runs many bytes at a time: the GPU's
    // byte where the copy's byte is not what it was before the submission
    // and the title left its byte as it was, else the title's. (With the
    // two searches above this was 44 ms a frame for 970 pieces.)
    // Where the shader and the title both changed a byte while the GPU ran,
    // the title's stays: the shader computed its byte from the copy's older
    // data (one cleared a bit of a record the title had already replaced,
    // and copying it back broke the title's object: an access violation
    // through 0xffffffff00000000; PalmVIDev e0b70476, VIctory f39c6c2).
    mask.clear();
    mask.resize(n, 0);
    let mut differs = 0u8;
    for (((t, h), o), m) in title.iter_mut().zip(host.iter_mut()).zip(old).zip(mask.iter_mut()) {
        let gpu = if (*h != *o) & (*t == *o) { 0xffu8 } else { 0 };
        let merged = (*t & !gpu) | (*h & gpu);
        *m = merged ^ *t;
        differs |= *m;
        *t = merged;
        *h = merged;
    }
    if differs == 0 {
        return None;
    }
    let mut i = 0;
    while i < n {
        while i < n && mask[i] == 0 {
            i += 1;
        }
        let start = i;
        while i < n && mask[i] != 0 {
            i += 1;
        }
        if i > start {
            runs.push((start, i - start));
        }
    }
    Some((first, n))
}

/// Since the last frame-rate line, of [`Shadow::merge_under_writes`]: pages
/// compared, changed runs put in, and their bytes.
static MERGED: [AtomicU64; 3] = [const { AtomicU64::new(0) }; 3];

/// Why [`Shadow::merge_under_writes`] last left the caller to wait.
static STALE_WHY: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

fn note_stale(why: usize) {
    STALE_WHY.store(why, Ordering::Relaxed);
}

/// [`STALE_WHY`] in words (diagnostics).
#[cfg(feature = "diagnostics")]
pub(crate) fn stale_why() -> &'static str {
    const WHY: [&str; 4] = [
        "the memory is not watched",
        "the journal does not say what was written",
        "more changed runs than a submission sends up",
        "no snapshot",
    ];
    WHY[STALE_WHY.load(Ordering::Relaxed).min(3)]
}

/// [`MERGED`], taken.
pub(crate) fn merged_stats() -> [u64; 3] {
    [0, 1, 2].map(|i| MERGED[i].swap(0, Ordering::Relaxed))
}

/// The runs of bytes where `now` differs from `was` (of one length), as
/// (offset, bytes) in order: every differing byte is in a run and no equal
/// byte is.
fn changed_runs(now: &[u8], was: &[u8]) -> Vec<(usize, usize)> {
    let n = now.len().min(was.len());
    let mut runs = Vec::new();
    let mut i = 0;
    while i < n {
        // Equal bytes, many at a time while they last (a page looked at
        // under a flight's writes hardly ever differs at all).
        while i + 512 <= n && now[i..i + 512] == was[i..i + 512] {
            i += 512;
        }
        while i + 8 <= n && now[i..i + 8] == was[i..i + 8] {
            i += 8;
        }
        while i < n && now[i] == was[i] {
            i += 1;
        }
        if i >= n {
            break;
        }
        let first = i;
        while i < n && now[i] != was[i] {
            i += 1;
        }
        runs.push((first, i - first));
    }
    runs
}

/// The kernel's page.
const KERNEL_PAGE: usize = 4096;

/// Whether a refresh looks if what counts as written is only what a landing
/// put there, and then sends nothing of it up (`VICTORY_LAND_ECHO=0`: it copies
/// and sends it, as before).
///
/// What shaders wrote comes down, goes into title memory and into the CPU's
/// side of the copy alike. In memory the kernel watches that is a write like
/// any other (it cannot be told as the guards' blocks can, `crate::land`), and
/// the next refresh of it copied the pages and sent them up again: in the dorm
/// 14.4 MB a frame of one copy of 90 MB whose 263 pieces were all fetched and
/// all sent, 28 of 72 MB over the bus in all (run submit-2). Only pages a
/// landing was noted in are compared, 4 KiB at a time: a page that is not the
/// same goes up whole, as before, and so does every other.
fn land_echo() -> bool {
    crate::toggled!("VICTORY_LAND_ECHO")
}

/// Since the last frame-rate line: bytes found to be a landing's alone, and
/// bytes a landing was noted in that were the title's too.
pub(crate) static ECHO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

/// Title memory the title asked for write-combined (the console's 0x400
/// protection bit), as `[start, end)` ([`title_memory_write_combined`]).
static WRITE_COMBINED: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// The title asked for `[at, at + len)` write-combined: its CPU writes the
/// memory and does not read it (reads of such memory are uncached on the
/// console, the GDK's read-back memory is cacheable).
pub fn title_memory_write_combined(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.push((at as u64, (at + len) as u64));
}

/// The title let go of `[at, at + len)` (`len` 0: of the allocation at `at`):
/// write-combined regions in it are forgotten.
pub(crate) fn write_combined_freed(at: usize, len: usize) {
    let (at, end) = (at as u64, at.saturating_add(len) as u64);
    let mut all = WRITE_COMBINED.write().unwrap_or_else(|e| e.into_inner());
    all.retain(|&(from, to)| {
        if len == 0 {
            from != at
        } else {
            to <= at || from >= end
        }
    });
}

/// Whether all of `[start, start + len)` lies in write-combined title memory
/// (in one region the title asked for so: regions are hundreds of MB to GB).
fn is_write_combined(start: u64, len: u64) -> bool {
    let all = WRITE_COMBINED.read().unwrap_or_else(|e| e.into_inner());
    all.iter()
        .any(|&(from, to)| from <= start && start + len <= to)
}

/// Title memory the title asked for with read-only GPU page protection
/// (`PAGE_GRAPHICS_READONLY` / `PAGE_GRAPHICS_EXECUTE` /
/// `PAGE_GRAPHICS_EXECUTE_READ`, without `PAGE_GRAPHICS_READWRITE` or
/// `PAGE_GRAPHICS_EXECUTE_READWRITE`). Kept sorted and merged as disjoint
/// `[start, end)` intervals.
///
/// On console hardware the GPU MMU forbids shader stores to these pages.
/// A title may still place one large buffer across adjacent regions of
/// different GPU protections (for example a CPU-written constant ring with
/// `PAGE_GRAPHICS_EXECUTE_READ` followed by GPU-written skinning pools with
/// `PAGE_GRAPHICS_READWRITE`) and bind one raw UAV over the whole buffer.
/// Subtracting these read-only intervals from shader UAV write declarations
/// avoids false read-after-write waits on CPU constant fills and skips
/// hashing/comparing pages shaders cannot write.
static GPU_READONLY: RwLock<Vec<(u64, u64)>> = RwLock::new(Vec::new());

/// Lowest start and highest end across `GPU_READONLY` (both 0 when empty), for
/// a lock-free fast path on hot shader write declarations.
static GPU_READONLY_BOUNDS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

fn update_gpu_ro_bounds(all: &[(u64, u64)]) {
    let (lo, hi) = match (all.first(), all.last()) {
        (Some(&(first, _)), Some(&(_, last))) => (first, last),
        _ => (0, 0),
    };
    GPU_READONLY_BOUNDS[0].store(lo, Ordering::Relaxed);
    GPU_READONLY_BOUNDS[1].store(hi, Ordering::Relaxed);
}

/// Whether shader UAV write declarations exclude GPU-read-only sub-ranges
/// (`VICTORY_GPU_RO_SKIP=0` disables it; `VICTORY_GPU_RO_CHECK=1` also leaves
/// full ranges declared so the compare pass can verify zero GPU writes hit
/// them). On by default.
pub(crate) fn gpu_ro_skip() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        !gpu_ro_check() && std::env::var_os("VICTORY_GPU_RO_SKIP").is_none_or(|v| v != "0")
    })
}

/// Verification mode (`VICTORY_GPU_RO_CHECK=1`, off by default): keeps full
/// UAV ranges declared and warns if any GPU compare pass ever sees a changed
/// 64 KiB piece inside a GPU-read-only region.
pub(crate) fn gpu_ro_check() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_GPU_RO_CHECK").is_some_and(|v| v == "1"))
}

/// Bytes of shader UAV write declarations clipped away as GPU-read-only since
/// the last frame-rate line.
pub(crate) static GPU_RO_LEFT: AtomicU64 = AtomicU64::new(0);

/// Records `[at, at + len)` as GPU-read-only title memory.
pub fn title_memory_gpu_readonly(at: usize, len: usize) {
    let Some(end) = (at as u64).checked_add(len as u64) else {
        return;
    };
    let start = at as u64;
    if len == 0 {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut merged = Vec::with_capacity(all.len() + 1);
    let mut inserted = false;
    let (mut cur_s, mut cur_e) = (start, end);
    for &(a, b) in all.iter() {
        if b < cur_s {
            merged.push((a, b));
        } else if a > cur_e {
            if !inserted {
                merged.push((cur_s, cur_e));
                inserted = true;
            }
            merged.push((a, b));
        } else {
            cur_s = cur_s.min(a);
            cur_e = cur_e.max(b);
        }
    }
    if !inserted {
        merged.push((cur_s, cur_e));
    }
    *all = merged;
    update_gpu_ro_bounds(&all);
    drop(all);
    tracing::info!(
        start = format_args!("{start:#x}"),
        len = format_args!("{len:#x}"),
        "GPU-read-only title memory noted (VICTORY_GPU_RO_SKIP={})",
        u8::from(gpu_ro_skip())
    );
}

/// Removes `[at, at + len)` from GPU-read-only tracking (splitting any larger
/// interval that contains it).
pub fn title_memory_gpu_writable(at: usize, len: usize) {
    if len == 0 {
        return;
    }
    let start = at as u64;
    let end = start.saturating_add(len as u64);
    let hi = GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed);
    if hi <= start || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end {
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let mut next = Vec::with_capacity(all.len() + 1);
    for &(a, b) in all.iter() {
        if b <= start || a >= end {
            next.push((a, b));
        } else {
            if a < start {
                next.push((a, start));
            }
            if b > end {
                next.push((end, b));
            }
        }
    }
    *all = next;
    update_gpu_ro_bounds(&all);
}

/// Lock-free check whether any GPU-read-only interval extends past `at`.
pub(crate) fn has_gpu_readonly_from(at: usize) -> bool {
    GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) > at as u64
}

/// The title let go of `[at, at + len)` (`len` 0: fallback when the caller
/// could not resolve an allocation extent): GPU-read-only intervals in it are
/// forgotten.
pub(crate) fn gpu_readonly_freed(at: usize, len: usize) {
    let start = at as u64;
    if GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start {
        return;
    }
    if len != 0 {
        title_memory_gpu_writable(at, len);
        return;
    }
    let mut all = GPU_READONLY.write().unwrap_or_else(|e| e.into_inner());
    let before = all.len();
    all.retain(|&(a, _)| a != start);
    if all.len() != before {
        update_gpu_ro_bounds(&all);
    }
}

/// Whether `[start, start + len)` overlaps any GPU-read-only region.
pub(crate) fn overlaps_gpu_readonly(start: u64, len: u64) -> bool {
    let end = start.saturating_add(len);
    if len == 0
        || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return false;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let i = all.partition_point(|&(_, b)| b <= start);
    all.get(i).is_some_and(|&(a, _)| a < end)
}

/// Subtracts GPU-read-only regions from `[start, start + len)`.
/// Returns `None` when nothing overlaps (fast path, zero allocation), or
/// `Some(remaining)` with the GPU-writable sub-ranges inside `[start, end)`.
fn writable_subranges(start: u64, len: u64) -> Option<Vec<(u64, u64)>> {
    let end = start.saturating_add(len);
    if len == 0
        || GPU_READONLY_BOUNDS[1].load(Ordering::Relaxed) <= start
        || GPU_READONLY_BOUNDS[0].load(Ordering::Relaxed) >= end
    {
        return None;
    }
    let all = GPU_READONLY.read().unwrap_or_else(|e| e.into_inner());
    let mut i = all.partition_point(|&(_, b)| b <= start);
    if all.get(i).is_none_or(|&(a, _)| a >= end) {
        return None;
    }
    let mut out = Vec::new();
    let mut cursor = start;
    while let Some(&(a, b)) = all.get(i) {
        if a >= end {
            break;
        }
        if a > cursor {
            out.push((cursor, a));
        }
        cursor = cursor.max(b.min(end));
        if cursor >= end {
            break;
        }
        i += 1;
    }
    if cursor < end {
        out.push((cursor, end));
    }
    Some(out)
}

/// Whether what shaders write into copies in the card's memory of
/// write-combined title memory stays on the card and is not compared,
/// fetched and merged into title memory (`VICTORY_WC_NO_BACK=1`; off by
/// default: an experiment).
///
/// The write-back of shader writes (`Shadow::gpu_writes`: hashes after
/// sends, compare passes after the lists, fetches of the pieces that differ
/// and their merge into title memory) keeps title memory the newest for the
/// title's CPU. Of what the gameplay frame compared (log
/// coolfox-20261126-184458), seven of the eight largest ranges, about 360 of
/// 730 MB a frame, lie in the title's write-combined memory (protection
/// 0x2404: 2.2 and 3.2 GB), and 36 MB a frame of it came back.
///
/// What it risks, and why it may hold:
/// - The title's CPU reading what shaders wrote there reads older bytes.
///   Write-combined memory is what the CPU writes and the GPU reads; read
///   back it is uncached on the console too, and results the CPU reads go
///   to cacheable memory.
/// - A page the CPU writes goes up whole from title memory (as before) and
///   so takes back what shaders wrote in the same 4 KiB page since: mixed
///   pages lose the shaders' bytes (with the write-back they were in title
///   memory). Not the dwords alone (`send_changed`): the title writing a
///   value it wrote before (a counter set to 0 again) would not go up.
/// - Another host copy of the same bytes (a texture placed there) does not
///   see what shaders wrote through title memory.
fn wc_no_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_WC_NO_BACK").is_some_and(|v| v == "1"))
}

/// The smallest copy whose shader writes [`wc_no_back`] leaves on the card,
/// in bytes (`VICTORY_WC_NO_BACK_MIN_KB`, 0 unset: all). With every copy
/// left, the 4070 SUPER's cutscenes went near black (run xd-wcnoback,
/// 2026-11-26: small results the title reads back, such as exposure, came
/// back stale) while most of the saving is in a few ranges of hundreds of MB.
fn wc_no_back_min() -> u64 {
    static MIN: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *MIN.get_or_init(|| {
        std::env::var("VICTORY_WC_NO_BACK_MIN_KB").ok().and_then(|v| v.trim().parse::<u64>().ok()).unwrap_or(0) * 1024
    })
}

/// The active cutoff for leaving a WC copy's shader writes on the card.
fn wc_no_back_cutoff() -> Option<u64> {
    wc_no_back().then(wc_no_back_min)
}

/// Bytes shaders were declared to write in write-combined copies and that
/// were left on the card ([`wc_no_back`]), since the last frame-rate line.
pub(crate) static WC_LEFT: AtomicU64 = AtomicU64::new(0);

/// Whether a title buffer in write-combined memory gets one copy, in card
/// memory the CPU maps (`D3D12_HEAP_TYPE_GPU_UPLOAD`: a resizable BAR, this
/// PC's 4070 SUPER has a 16 GiB one) instead of two sides
/// (`VICTORY_WC_BAR=1`; off by default). Honor the write-back size policy:
/// small shader results can feed title CPU reads or refreshes of other copies.
/// `VICTORY_WC_BAR=2` selects the original policy for comparison.
///
/// Refreshes write title memory into the mapping through the bus (as they
/// write a CPU's side now); shaders read and write the card's memory; there
/// is no CPU's side, no send of what changed (a copy on the card before each
/// submission), no hashes and no compare, and what shaders write stays
/// there as with [`wc_no_back`], whose risks it takes: the CPU reading the
/// mapping would cross the bus a few bytes at a time, so nothing of ours
/// reads it for shader writes. A refresh writes whole pages, so a page the
/// title writes takes back what shaders wrote in it.
///
/// What it costs: the same card memory as the card's side of a copy with
/// two sides, counted with them ([`card_limits`]) and made only while a
/// fifth of the budget is free; the PC's memory of the CPU's side is saved.
/// Copies already made, or turned down for room, keep their two sides or
/// stay in the PC's memory.
fn wc_bar(len: u64) -> bool {
    static MODE: std::sync::OnceLock<Option<String>> = std::sync::OnceLock::new();
    let mode = MODE.get_or_init(|| std::env::var("VICTORY_WC_BAR").ok());
    wc_bar_allowed(mode.as_deref(), wc_no_back_cutoff(), len)
}

fn wc_bar_allowed(mode: Option<&str>, cutoff: Option<u64>, len: u64) -> bool {
    match mode {
        Some("1") => cutoff.is_some_and(|min| len >= min),
        Some("2") => true,
        _ => false,
    }
}

/// Whether a refresh of a copy in the card's memory takes, and sends up,
/// the dwords that title memory changed and no others
/// (`VICTORY_SEND_CHANGED=1`; off: the 64 KiB pages written since it last
/// took them, whole). Off since run tile1-0: the room lost its indirect light
/// and geometry exploded; run bis1-0, the same but for this, was right.
///
/// A page that counts as written is mostly not the title's doing, or not all
/// of it: a word the title wrote, and around it what shaders wrote and the
/// title never touched; or only what the relay put into title memory, which
/// the card and the CPU's side hold already ([`Shadow::card_merge_relay`]).
/// Sent up whole, such a page goes over whatever the card holds there that
/// did not come back yet, or never will (a write through a view nobody
/// declared): what stood on the card, newer, was gone.
///
/// What it rests on: the CPU's side is what the card's side was last known
/// to hold, for every range no shader may be writing (no refresh touches
/// the others). So a dword goes up only if title memory holds another value
/// of it than the CPU's side, which then holds it too; title memory is read
/// once, what is compared is what is stored and sent. Dwords, not bytes:
/// no shader writes less, and the title's bytes beside a changed one in its
/// dword are those the CPU's side holds.
///
/// A page never taken goes up whole as long as no shader's write was ever
/// declared for the copy. After that it is compared as any other: the CPU's
/// side and the card's began as zeros, both.
///
/// What it cannot know: that the title wrote a value over the same value.
/// Where a shader wrote in between, through a view nobody declared, the
/// shader's stays.
fn send_changed() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| {
        #[cfg(feature = "diagnostics")]
        if crate::copystat::mode() != 0 {
            return false;
        }
        std::env::var_os("VICTORY_SEND_CHANGED").is_some_and(|v| v != "0")
    })
}

/// Since the last frame-rate line, of pages taken into copies in the
/// card's memory ([`send_changed`]): bytes compared, those of pages that
/// held the same, bytes to go up, and the runs they are.
static SEND: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// [`SEND`], taken.
#[cfg(feature = "diagnostics")]
pub(crate) fn send_stats() -> [u64; 4] {
    [0, 1, 2, 3].map(|i| SEND[i].swap(0, Ordering::Relaxed))
}

/// Whether what shaders wrote goes into title memory run by run
/// ([`put_changed`]; on by default, `VICTORY_EXACT_BACK=0` writes the whole
/// stretch from the first changed byte to the last, as before).
pub(crate) fn exact_back() -> bool {
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_EXACT_BACK").is_none_or(|v| v != "0"))
}

/// Since the last frame-rate line: pieces put back by [`put_changed`], the
/// writes they took, the bytes written, and the pieces whose runs were
/// joined over bytes that had not changed.
pub(crate) static PUT: [AtomicU64; 4] = [const { AtomicU64::new(0) }; 4];

/// The dwords (of title memory from `at` on) where `merged` differs from
/// `title`, as (offset, bytes) in order, joined where at most `gap` bytes
/// lie between.
fn dword_runs(at: usize, title: &[u8], merged: &[u8], gap: usize) -> Vec<(usize, usize)> {
    let mut runs: Vec<(usize, usize)> = Vec::new();
    for (from, n) in changed_runs(merged, title) {
        // Shaders write dwords: the whole of each.
        let lo = ((at + from) & !3).max(at) - at;
        let hi = ((at + from + n + 3) & !3).min(at + title.len()) - at;
        match runs.last_mut() {
            Some((a, len)) if lo <= *a + *len + gap => *len = (*len).max(hi - *a),
            _ => runs.push((lo, hi - lo)),
        }
    }
    runs
}

/// [`dword_runs`] with no gap, the fast way where it can be: a frame compares
/// 12 MB this way and finds 80,000 runs.
fn word_runs(at: usize, title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_avx2(title, held) };
    }
    dword_runs(at, title, held, 0)
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_avx2(title: &[u8], held: &[u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => {
            if runs.is_empty() {
                runs.reserve(128);
            }
            runs.push((from, len));
        }
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let same = unsafe {
                _mm256_cmpeq_epi32(
                    _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast()),
                    _mm256_loadu_si256(held.as_ptr().add(i + 32 * k).cast()),
                )
            };
            differ |= u64::from(!_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Fused single-pass [`word_runs`] + in-place update of `held` from `title`:
/// writes each differing 32-byte AVX2 chunk into `held` during the compare
/// pass itself, avoiding a second pass and tens of thousands of tiny
/// `copy_from_slice` calls per frame.
fn word_runs_and_update(at: usize, title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    #[cfg(target_arch = "x86_64")]
    if at.is_multiple_of(4) && title.len().is_multiple_of(4) && title.len() == held.len() && std::arch::is_x86_feature_detected!("avx2") {
        // SAFETY: the processor has AVX2, and the lengths are the same.
        return unsafe { word_runs_and_update_avx2(title, held) };
    }
    let runs = dword_runs(at, title, held, 0);
    for &(a, len) in &runs {
        held[a..a + len].copy_from_slice(&title[a..a + len]);
    }
    runs
}

/// # Safety
/// AVX2, and two slices of one length, whole words.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn word_runs_and_update_avx2(title: &[u8], held: &mut [u8]) -> Vec<(usize, usize)> {
    use std::arch::x86_64::*;
    let mut runs: Vec<(usize, usize)> = Vec::new();
    let mut push = |from: usize, len: usize| match runs.last_mut() {
        Some((a, n)) if *a + *n == from => *n += len,
        _ => {
            if runs.is_empty() {
                runs.reserve(128);
            }
            runs.push((from, len));
        }
    };
    let n = title.len();
    let mut i = 0;
    while i + 256 <= n {
        let mut differ = 0u64;
        for k in 0..8 {
            // SAFETY: inside both slices (`i + 256 <= n`).
            let mask = unsafe {
                let tv = _mm256_loadu_si256(title.as_ptr().add(i + 32 * k).cast());
                let hp = held.as_mut_ptr().add(i + 32 * k).cast();
                let hv = _mm256_loadu_si256(hp);
                let same = _mm256_cmpeq_epi32(tv, hv);
                let m = !_mm256_movemask_ps(_mm256_castsi256_ps(same)) as u8;
                if m != 0 {
                    // Matching dwords in `tv` equal `hv`, so storing all 32
                    // bytes updates only the differing dwords in one instruction.
                    _mm256_storeu_si256(hp, tv);
                }
                m
            };
            differ |= u64::from(mask) << (8 * k);
        }
        while differ != 0 {
            let first = differ.trailing_zeros();
            let count = (differ >> first).trailing_ones();
            push(i + 4 * first as usize, 4 * count as usize);
            if first + count >= 64 {
                break;
            }
            differ &= u64::MAX << (first + count);
        }
        i += 256;
    }
    while i + 4 <= n {
        if title[i..i + 4] != held[i..i + 4] {
            held[i..i + 4].copy_from_slice(&title[i..i + 4]);
            push(i, 4);
        }
        i += 4;
    }
    runs
}

/// Whether the pages of [`Shadow::merge_under_writes`] are compared on several
/// threads (`VICTORY_UNDER_WIDE=0`: on the submitting one).
fn under_wide() -> bool {
    crate::toggled!("VICTORY_UNDER_WIDE")
}

/// What shaders wrote goes into title memory from `at` on: `title` is what
/// was read there, `merged` the same with their bytes put in. Only the
/// dwords that differ are written. The whole stretch from the first changed
/// byte to the last was: between the read and the write the title's own
/// threads, or data streamed in, may have written the bytes between (a heap
/// holds what shaders write beside what the CPU does), and those writes were
/// undone. Beside running title threads (the relay) that is a piece of
/// memory going back in time now and then: runs pool1, blame1 and seriess2
/// ended in the title decoding garbage.
///
/// shortcut: a piece with very many runs has them joined over small gaps,
/// where the old race is left.
fn put_changed(at: usize, title: &[u8], merged: &[u8]) -> usize {
    crate::watch::landing(at, title.len());
    if !exact_back() {
        crate::host::write_mapped(at as *mut u8, merged.as_ptr(), merged.len());
        return merged.len();
    }
    if crate::safecopy::on() {
        PUT[0].fetch_add(1, Ordering::Relaxed);
        PUT[2].fetch_add(merged.len() as u64, Ordering::Relaxed);
        let since = crate::watch::changes();
        // SAFETY: title memory; a page of it that is not there fails the
        // put, and the rest is put page by page.
        if unsafe { crate::safecopy::put_changed(at as *mut u8, title, merged) } {
            return merged.len();
        }
        let mut from = 0;
        while from < merged.len() {
            let n = (4096 - (at + from) % 4096).min(merged.len() - from);
            let (was, now) = (&title[from..from + n], &merged[from..from + n]);
            // SAFETY: as above.
            let put = || unsafe { crate::safecopy::put_changed((at + from) as *mut u8, was, now) };
            // A page that is away only while the runtime changes a mapping
            // beside it gets its bytes when that is done.
            if !put() && !crate::watch::again_after_change(since, put) {
                crate::watch::lost("what shaders wrote", at + from, n);
            }
            from += n;
        }
        return merged.len();
    }
    let mut runs = word_runs(at, title, merged);
    if runs.len() > 64 {
        runs = dword_runs(at, title, merged, 32);
        PUT[3].fetch_add(1, Ordering::Relaxed);
    }
    let mut written = 0;
    for &(from, n) in &runs {
        crate::host::write_mapped((at + from) as *mut u8, merged[from..].as_ptr(), n);
        written += n;
    }
    PUT[0].fetch_add(1, Ordering::Relaxed);
    PUT[1].fetch_add(runs.len() as u64, Ordering::Relaxed);
    PUT[2].fetch_add(written as u64, Ordering::Relaxed);
    written
}

/// For `crate::land`'s measurement: a piece as [`Shadow::card_merge_relay`]
/// lands it without `VICTORY_LAND`: `n` bytes at `now`, `held` what the CPU's
/// side held, both the caller's alone.
#[cfg(test)]
pub(crate) fn land_as_before(start: usize, now: usize, held: usize, n: usize, title: &mut Vec<u8>) {
    // SAFETY: the caller's.
    let (gpu, held) = unsafe { (std::slice::from_raw_parts(now as *const u8, n), std::slice::from_raw_parts_mut(held as *mut u8, n)) };
    let Some(first) = first_difference(gpu, held) else {
        return;
    };
    let last = last_difference(gpu, held).unwrap_or(first);
    let n = last + 1 - first;
    title.clear();
    title.resize(n, 0);
    assert!(crate::host::read_into((start + first) as *const u8, title));
    let was = title.clone();
    if merge_piece(&gpu[first..=last], &mut held[first..=last], title) {
        put_changed(start + first, &was, title);
    }
}

#[cfg(test)]
mod merge_tests {
    use super::{PIECE, back_piece, changed_runs, dword_runs, put_changed, word_runs};

    /// A piece put back takes the GPU's bytes where the copy changed and
    /// the title's everywhere else, reads and writes title memory only from
    /// the first change to the last, and its scratch holds that stretch and
    /// no more: not the 64 KiB per range it once was.
    #[test]
    fn a_piece_put_back_reads_only_its_stretch() {
        let old: Vec<u8> = (0..PIECE).map(|i| (i * 7 + i / 251) as u8).collect();
        // The title wrote 7 and 40,000 since the snapshot; the GPU wrote 5,
        // 9 and 40,000 (the GPU's byte wins where both wrote).
        let mut title_memory = old.clone();
        title_memory[7] ^= 0x11;
        title_memory[40_000] ^= 0x22;
        let mut host = old.clone();
        for at in [5, 9] {
            host[at] ^= 0x33;
        }
        let gpu = host.clone();
        let mut scratch = Vec::new();
        let (mut mask, mut runs) = (Vec::new(), Vec::new());
        let mut asked = None;
        let read = |first: usize, into: &mut [u8]| {
            asked = Some((first, into.len()));
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((5, 5)));
        assert_eq!(asked, Some((5, 5)));
        let mut wanted = title_memory[5..10].to_vec();
        wanted[0] = gpu[5];
        wanted[4] = gpu[9];
        assert_eq!(scratch, wanted);
        assert_eq!(host[5..10], wanted);
        // Only the GPU's two bytes are written back (upstream #2009).
        assert_eq!(runs, [(0, 1), (4, 1)]);
        // The copy outside the stretch is left as it was.
        assert!(host[..5] == gpu[..5] && host[10..] == gpu[10..]);
        assert!(scratch.capacity() < PIECE / 2, "scratch of {} bytes for a stretch of 5", scratch.capacity());

        // Nothing differs: title memory is not read.
        let mut same = old.clone();
        assert_eq!(back_piece(&mut same, &old, &mut scratch, &mut mask, &mut runs, |_, _| unreachable!()), None);
        // Title memory not there: nothing to write, the copy unchanged.
        let mut host = gpu.clone();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, _| false), None);
        assert!(host == gpu);
        // The GPU wrote what the title holds already: nothing to write.
        let mut title_memory = old.clone();
        title_memory[5] = gpu[5];
        title_memory[9] = gpu[9];
        let mut host = gpu.clone();
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), None);
        // A whole piece changed: the scratch grows to it.
        let mut host: Vec<u8> = old.iter().map(|b| !b).collect();
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, |_, into| into.len() == PIECE), Some((0, PIECE)));
        assert_eq!(scratch.len(), PIECE);
    }

    /// A byte the shader and the title both changed while the GPU ran keeps
    /// the title's (the shader computed it from the copy's older data); a
    /// byte only the shader changed goes back, and only such bytes are in
    /// the runs to write (PalmVIDev e0b70476, upstream #2009).
    #[test]
    fn a_byte_both_changed_keeps_the_titles_and_only_gpu_bytes_are_written() {
        let old = vec![1u8, 2, 3, 4, 5, 6];
        let mut host = old.clone();
        host[1] = 20; // the GPU alone
        host[3] = 40; // both
        host[4] = 50; // the GPU alone
        let mut title_memory = old.clone();
        title_memory[3] = 44;
        title_memory[5] = 66; // the title alone
        let (mut scratch, mut mask, mut runs) = (Vec::new(), Vec::new(), Vec::new());
        let read = |first: usize, into: &mut [u8]| {
            into.copy_from_slice(&title_memory[first..first + into.len()]);
            true
        };
        assert_eq!(back_piece(&mut host, &old, &mut scratch, &mut mask, &mut runs, read), Some((1, 4)));
        assert_eq!(scratch, [20, 3, 44, 50], "the title's byte where both changed");
        assert_eq!(host[1..5], [20, 3, 44, 50], "the copy takes the result");
        assert_eq!(runs, [(0, 1), (3, 1)], "the GPU's bytes only");
    }


    /// What shaders wrote reaches a page that is away only while the runtime
    /// changes a mapping; a page that stays away loses it, and nothing else.
    #[test]
    fn a_put_waits_for_a_change_of_mapping() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        // SAFETY: a reservation of ours, nothing of it committed.
        let at = unsafe { VirtualAlloc(std::ptr::null(), 1 << 16, MEM_RESERVE, PAGE_NOACCESS) } as usize;
        assert_ne!(at, 0);
        put_changed(at, &[0; 64], &[3; 64]);
        let (began, wait) = std::sync::mpsc::channel();
        let change = std::thread::spawn(move || {
            let _changing = crate::watch::title_memory_remapping();
            began.send(()).unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            // SAFETY: the reservation's first page.
            assert!(!unsafe { VirtualAlloc(at as _, 4096, MEM_COMMIT, PAGE_READWRITE) }.is_null());
        });
        wait.recv().unwrap();
        put_changed(at, &[0; 64], &[1; 64]);
        change.join().unwrap();
        // SAFETY: committed by now.
        assert_eq!(unsafe { std::slice::from_raw_parts(at as *const u8, 64) }, [1; 64]);
        // SAFETY: our reservation.
        unsafe { VirtualFree(at as _, 0, MEM_RELEASE) };
    }

    /// Whole dwords around every changed byte and no other, whatever the
    /// alignment; small gaps joined only when asked.
    #[test]
    fn dword_runs_hold_the_dwords_that_changed() {
        let title: Vec<u8> = (0..200u32).map(|i| (i * 7 + 3) as u8).collect();
        for at in [0x1000usize, 0x1001, 0x1002, 0x1003] {
            for changes in [vec![0], vec![199], vec![5, 6], vec![8, 12, 40, 41, 43, 120]] {
                let mut merged = title.clone();
                for &c in &changes {
                    merged[c] ^= 0x55;
                }
                let runs = dword_runs(at, &title, &merged, 0);
                let held: Vec<usize> = runs.iter().flat_map(|&(a, n)| a..a + n).collect();
                let mut expect: Vec<usize> = (0..200).filter(|i| changes.iter().any(|c| (at + c) / 4 == (at + i) / 4)).collect();
                expect.dedup();
                assert_eq!(held, expect, "{at:#x} {changes:?}");
                let joined = dword_runs(at, &title, &merged, 32);
                assert!(joined.len() <= runs.len());
                assert!(runs.iter().all(|r| joined.iter().any(|j| j.0 <= r.0 && r.0 + r.1 <= j.0 + j.1)));
            }
        }
        assert!(dword_runs(0, &title, &title, 0).is_empty());
    }

    /// The runs hold exactly the bytes that differ: putting them into the
    /// old bytes gives the new ones, and no run holds an equal byte.
    /// What looking at a page that did not change costs, against the look
    /// eight bytes at a time that it was (a frame has some 250 of them, on
    /// the submitting thread). Run with `--ignored --nocapture`.
    #[test]
    #[ignore]
    fn runs_of_equal_pages() {
        let (a, b) = (vec![7u8; 64 << 10], vec![7u8; 64 << 10]);
        let eights = || {
            let (now, was) = (std::hint::black_box(&a), std::hint::black_box(&b));
            let mut i = 0;
            while i + 8 <= now.len() && now[i..i + 8] == was[i..i + 8] {
                i += 8;
            }
            std::hint::black_box(i);
        };
        let best = |f: &dyn Fn()| {
            (0..500)
                .map(|_| {
                    let t = std::time::Instant::now();
                    f();
                    t.elapsed().as_secs_f64() * 1e6
                })
                .fold(f64::MAX, f64::min)
        };
        let runs = || drop(std::hint::black_box(changed_runs(std::hint::black_box(&a), std::hint::black_box(&b))));
        println!("64 KiB that are the same: {:.1} us by eights, {:.1} us now", best(&eights), best(&runs));
    }

    #[test]
    fn word_runs_are_the_dword_runs() {
        let mut seed = 7u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 400);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut now = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 24).min(n - at);
                for b in &mut now[at..at + len] {
                    *b = random() as u8;
                }
            }
            assert_eq!(word_runs(0x1000, &now, &was), dword_runs(0x1000, &now, &was, 0), "round {round}");
        }
    }

    #[test]
    fn word_runs_and_update_matches_word_runs_and_copies_exactly() {
        let mut seed = 19u32;
        let mut random = move || {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            seed >> 8
        };
        let check = |at: usize, title: &[u8], was: &[u8], tag: &str| {
            let expected_runs = word_runs(at, title, was);
            let mut held = was.to_vec();
            let got_runs = super::word_runs_and_update(at, title, &mut held);
            assert_eq!(got_runs, expected_runs, "runs mismatch ({tag})");
            assert_eq!(held, title, "updated bytes mismatch ({tag})");
        };
        for round in 0..200 {
            let n = 4 * (random() as usize % 512);
            let was: Vec<u8> = (0..n).map(|_| random() as u8).collect();
            let mut title = was.clone();
            for _ in 0..random() % 200 {
                if n == 0 {
                    break;
                }
                let at = random() as usize % n;
                let len = (random() as usize % 32).min(n - at);
                for b in &mut title[at..at + len] {
                    *b = random() as u8;
                }
            }
            check(0x1000, &title, &was, &format!("aligned round {round}"));
        }
        // Fallback path: unaligned `at` and odd lengths.
        for &(at, n) in &[(0x1001, 0), (0x1001, 1), (0x1001, 19), (0x1003, 275), (0x1000, 37)] {
            let was: Vec<u8> = (0..n).map(|i| (i * 7 + 3) as u8).collect();
            let title: Vec<u8> = was.iter().enumerate().map(|(i, &b)| if i % 3 == 0 { b ^ 0x5a } else { b }).collect();
            check(at, &title, &was, &format!("fallback at={at:#x} n={n}"));
        }
        // All-differ (exercises 64-word `first + count >= 64` break) and none-differ.
        for &n in &[0usize, 4, 256, 512, 772] {
            let was: Vec<u8> = (0..n).map(|i| i as u8).collect();
            let all_diff: Vec<u8> = was.iter().map(|&b| b ^ 0xff).collect();
            check(0x1000, &all_diff, &was, &format!("all-differ n={n}"));
            check(0x1000, &was, &was, &format!("none-differ n={n}"));
        }
    }

    #[test]
    fn changed_runs_are_exactly_the_bytes_that_differ() {
        let was: Vec<u8> = (0..300u32).map(|i| (i * 13 + 5) as u8).collect();
        for changes in [vec![], vec![0], vec![299], vec![7, 8, 9], vec![7, 9], vec![15, 16, 17, 23, 24, 64, 65, 66, 67, 68, 69, 70, 71, 72, 298, 299]] {
            let mut now = was.clone();
            for &at in &changes {
                now[at] ^= 0x41;
            }
            let runs = changed_runs(&now, &was);
            let mut put = was.clone();
            let mut held = Vec::new();
            for &(at, n) in &runs {
                assert!(n > 0);
                put[at..at + n].copy_from_slice(&now[at..at + n]);
                held.extend(at..at + n);
            }
            assert_eq!(put, now, "{changes:?}");
            assert_eq!(held, changes, "{changes:?}");
            // Runs do not touch: two that did would be one.
            assert!(runs.windows(2).all(|w| w[0].0 + w[0].1 < w[1].0), "{changes:?}");
        }
        assert!(changed_runs(&[], &[]).is_empty());
    }
}

/// Host copies alive (also those only a list, a descriptor pass or a
/// snapshot still holds) and the bytes of title memory they copy.
static LIVE: [std::sync::atomic::AtomicU64; 2] = [const { std::sync::atomic::AtomicU64::new(0) }; 2];

impl Drop for Shadow {
    fn drop(&mut self) {
        // (A page-pool window's tiles go back with `pool`.)
        if self.unified || self.pool.is_some() {
            return;
        }
        if self.place.is_some() {
            // Never counted with the copies (`Shadow::placed`).
            crate::inplace::gone(self.window, self.len);
            return;
        }
        LIVE[0].fetch_sub(1, Ordering::Relaxed);
        LIVE[1].fetch_sub(self.len, Ordering::Relaxed);
        let window = self.window;
        if self.mapped && window {
            WINDOW_MAPPED_BYTES.fetch_sub(self.len, Ordering::Relaxed);
        } else if self.mapped {
            // A write-combined buffer's (`wc_bar`), counted with card sides.
            CARD_BYTES[0].fetch_sub(self.width(), Ordering::Relaxed);
            #[cfg(feature = "diagnostics")]
            WC_MAPPED_SPAN.fetch_sub(self.len, Ordering::Relaxed);
        }
        if let Some(card) = &mut self.card {
            if card.arena == Arena::OnCard {
                ARENA_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else if card.arena == Arena::Spilled {
                ARENA_SPILLED_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else if window {
                WINDOW_CARD_BYTES.fetch_sub(card.size, Ordering::Relaxed);
            } else {
                CARD_BYTES[0].fetch_sub(card.size, Ordering::Relaxed);
            }
            if card.before.get_mut().is_some() {
                CARD_BYTES[1].fetch_sub(card_hash_bytes(card.size), Ordering::Relaxed);
            }
        }
    }
}

/// The 64 KiB pieces, cut at multiples of 64 KiB of title memory, that
/// hold offsets `[from, to)` of a copy of memory from `start` on
/// (`from < to`); piece 0 holds offset 0.
fn pieces_of(start: usize, from: usize, to: usize) -> std::ops::Range<usize> {
    let first = start / PIECE;
    (start + from) / PIECE - first..(start + to - 1) / PIECE - first + 1
}

/// The offsets that piece `piece` holds of a copy of `len` bytes of memory
/// from `start` on.
fn piece_at(start: usize, len: usize, piece: usize) -> (usize, usize) {
    let first = start / PIECE;
    let lo = ((first + piece) * PIECE).saturating_sub(start);
    let hi = ((first + piece + 1) * PIECE - start).min(len);
    (lo, hi)
}

#[cfg(test)]
mod piece_tests {
    use super::{PIECE, piece_at, pieces_of};

    /// The pieces cover a copy without gaps, each cut where the compare
    /// cuts (at multiples of 64 KiB of title memory).
    #[test]
    fn pieces_cover_the_copy_as_the_compare_cuts_it() {
        for start in [0usize, 1, 4096, PIECE - 1, PIECE, PIECE + 77, 5 * PIECE + 12345] {
            for len in [1usize, 100, PIECE - 1, PIECE, PIECE + 1, 3 * PIECE + 500] {
                let count = pieces_of(start, 0, len).end;
                let mut at = 0;
                for piece in 0..count {
                    let (lo, hi) = piece_at(start, len, piece);
                    assert_eq!(lo, at, "{start} {len} {piece}");
                    // As `Shadow::differing` cuts: to the next multiple.
                    let n = (PIECE - (start + at) % PIECE).min(len - at);
                    assert_eq!(hi, at + n, "{start} {len} {piece}");
                    assert_eq!(pieces_of(start, lo, hi), piece..piece + 1);
                    assert_eq!(pieces_of(start, hi - 1, hi), piece..piece + 1);
                    at = hi;
                }
                assert_eq!(at, len, "{start} {len}");
                assert_eq!(pieces_of(start, 0, len), 0..count);
            }
        }
    }
}

/// The pages of `[a, e)` (title addresses, `a < e`) that a copy whose
/// first page is `base` must take from title memory before it holds the
/// title's bytes: those it never took (`copied` 0), whether or not the
/// title wrote them since tracking began, and those `written` (as
/// `crate::watch::writes` gives it, by page in order) shows written after
/// the copy took them. As [`Shadow::copy_stale`] decides it.
///
/// [`Shadow::stale_under_writes`] and [`Shadow::merge_under_writes`] looked
/// at `written` alone, so a page of a range shaders may be writing that the
/// copy never took, and the title had not written lately, was neither
/// merged nor a reason to settle; the refresh leaves such ranges alone, and
/// shaders read zeros there (fxceless/victory-fork#206: missing geometry
/// with `VICTORY_LATE_WAIT`/`VICTORY_RELAY`).
#[cfg(test)]
fn stale_pages_in(base: usize, copied: &[u64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    let lo = (a / PAGE).max(base);
    let hi = e.div_ceil(PAGE).min(base + copied.len());
    if lo >= hi {
        return Vec::new();
    }
    // `written`: by page, each once.
    let mut wi = written.partition_point(|&(p, _)| p < lo);
    let mut out = Vec::new();
    for page in lo..hi {
        let at = copied[page - base];
        if at == 0 {
            out.push(page);
            continue;
        }
        while wi < written.len() && written[wi].0 < page {
            wi += 1;
        }
        if wi < written.len() && written[wi].0 == page && written[wi].1 > at {
            out.push(page);
        }
    }
    out
}

fn stale_pages_in_atomic(base: usize, copied: &[AtomicU64], a: usize, e: usize, written: &[(usize, u64)]) -> Vec<usize> {
    (a / PAGE..e.div_ceil(PAGE))
        .filter(|&page| page >= base)
        .filter(|&page| match copied.get(page - base).map(|a| a.load(Ordering::Acquire)) {
            None => false,
            Some(0) => true,
            Some(at) => written
                .binary_search_by_key(&page, |&(p, _)| p)
                .is_ok_and(|i| written[i].1 > at),
        })
        .collect()
}

/// `runs` (from, to, whether the copy held it before), cut in those of pages
/// held before (`pages`: page number and asking, in order) to the parts of
/// each page that were written since (`parts`: a bit for each 4 KiB).
fn by_parts(runs: Vec<(usize, usize, bool)>, pages: &[(usize, u64)], parts: &[u16]) -> Vec<(usize, usize, bool)> {
    const PART: usize = PAGE / 16;
    if parts.iter().all(|&p| p == u16::MAX) {
        return runs;
    }
    let mut out: Vec<(usize, usize, bool)> = Vec::with_capacity(runs.len() + pages.len());
    let mut pages = pages.iter().zip(parts).peekable();
    for (from, to, known) in runs {
        if !known {
            out.push((from, to, known));
            continue;
        }
        while let Some((&(page, _), &parts)) = pages.next_if(|((page, _), _)| page * PAGE < to) {
            for (first, past) in crate::watch::part_runs(parts) {
                let (a, b) = ((page * PAGE + first * PART).max(from), (page * PAGE + past * PART).min(to));
                if a >= b {
                    continue;
                }
                match out.last_mut() {
                    Some((_, end, true)) if *end == a => *end = b,
                    _ => out.push((a, b, true)),
                }
            }
        }
    }
    out
}

#[cfg(test)]
mod parts_tests {
    use super::{PAGE, by_parts};

    #[test]
    fn runs_are_cut_to_the_parts_written() {
        const P: usize = PAGE / 16;
        let at = |page: usize, part: usize| page * PAGE + part * P;
        // Pages 10 and 11 again (from the middle of 10's part 1 on), 12
        // never taken, 14 again.
        let runs = vec![
            (at(10, 1) + 100, at(12, 0), true),
            (at(12, 0), at(13, 0), false),
            (at(14, 0), at(14, 9) + 7, true),
        ];
        let pages = [(10, 5), (11, 5), (14, 6)];
        assert_eq!(by_parts(runs.clone(), &pages, &[u16::MAX; 3]), runs);
        assert_eq!(
            by_parts(runs, &pages, &[0b1000_0000_0000_0011, 0b11, 0b10_0000_0000]),
            [
                (at(10, 1) + 100, at(10, 2), true),
                (at(10, 15), at(11, 2), true),
                (at(12, 0), at(13, 0), false),
                (at(14, 9), at(14, 9) + 7, true),
            ]
        );
    }
}

/// Count native page windows reclaimed after their last use.
static LET_GO: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

pub(crate) fn windows() -> [u64; 3] {
    let asked: u64 = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        loose
            .values()
            .map(|s| {
                let low = s.asked[0].load(Ordering::Relaxed);
                let high = s.asked[1].load(Ordering::Relaxed);
                high.saturating_sub(low)
            })
            .sum()
    };
    [LET_GO[0].load(Ordering::Relaxed), LET_GO[1].load(Ordering::Relaxed), asked]
}

/// For the memory line, of the windows alive: the bytes of their pages
/// ever copied from title memory (the rest of each window is memory the
/// host zeroed and nothing read: what a window made no bigger than what is
/// read would not hold); the windows a descriptor slot shows and their
/// bytes (they stay until the title writes the slot again); the windows a
/// list or a pass over the heap holds and their bytes; the windows asked
/// for without a length (root views, which keep the 4 MiB grid) and their
/// bytes; and the window grid in bytes ([`window`]).
#[cfg(feature = "diagnostics")]
pub(crate) fn window_use() -> [u64; 8] {
    let mut out = [0u64; 8];
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    for s in loose.values() {
        let pages = s.copied.iter().filter(|at| at.load(Ordering::Relaxed) != 0).count() as u64;
        out[0] += (pages * PAGE as u64).min(s.len);
        if s.buffer_in_use() {
            out[1] += 1;
            out[2] += s.len;
        }
        if Arc::strong_count(s) > 1 {
            out[3] += 1;
            out[4] += s.len;
        }
        if s.unsized_asks.load(Ordering::Relaxed) > 0 {
            out[5] += 1;
            out[6] += s.len;
        }
    }
    out[7] = window();
    out
}

/// Lets go of the copies of windows outside buffers that nothing names any
/// more. They were never freed, and the world's streaming keeps asking for
/// new ones: 648 windows (2.8 GB) when the cutscene began, 974 (4.3 GB)
/// eight minutes later (run 24). A window goes when
/// - only the table of windows holds its copy: no list not yet reset reads
///   or writes it, no pass over the heap keeps its range, no submission is
///   comparing it;
/// - only the copy and, for a page-pool window, its mapping registry hold
///   the host buffer: no descriptor slot views it (`HostHeap::kept`), so
///   no draw can read it through a slot made earlier;
/// - nothing asked for it for `IDLE_MS` and `IDLE_FRAMES` frames.
///
/// The next read of that memory makes a new copy and copies the window
/// again. Called before a submission starts, by the thread that submits.
pub(crate) fn let_go_idle() {
    const IDLE_FRAMES: u64 = 4;
    let gone: Vec<Arc<Shadow>> = {
        // Held from the look to the removal: `loose` hands a copy out
        // under the same lock, so none is handed out in between.
        let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        if map.is_empty() {
            return;
        }
        let idle_ms = crate::host::ram_idle_ms(crate::host::available_physical_ram());
        let card_ms = card_windows_idle_ms();
        let idle: Vec<(u64, u64)> = map
            .iter()
            .filter(|(_, s)| {
                let ms = if card_ms > 0 && s.card.is_some() { idle_ms.min(card_ms) } else { idle_ms };
                Arc::strong_count(s) == 1
                    && crate::host::long_ago(s.used.load(Ordering::Relaxed), ms, IDLE_FRAMES)
                    && !s.buffer_in_use()
                    // Slots made before a window went to the card late
                    // show its CPU's side ([`card_late_windows`]).
                    && s.card.as_ref().is_none_or(|c| c.staging.shared().is_none_or(|b| crate::host::references(b) == 1))
            })
            .map(|(key, _)| *key)
            .collect();
        idle.into_iter().filter_map(|key| map.remove(&key)).collect()
    };
    if !gone.is_empty() {
        let (went, bytes) = (gone.len(), gone.iter().map(|s| s.len).sum::<u64>());
        crate::host::trail(|| {
            format!("sweep: {went} host copies of windows of title memory let go ({} KiB), held by no list and no slot", bytes >> 10)
        });
    }
    for shadow in gone {
        LET_GO[0].fetch_add(1, Ordering::Relaxed);
        LET_GO[1].fetch_add(shadow.len, Ordering::Relaxed);
        // Nothing runs now and nothing names it: freed at once unless a
        // submission is running after all.
        crate::host::retire(shadow);
    }
}

/// Host copies alive and the bytes of title memory they copy (counters only:
/// the always-on process memory: line, crate::procmem).
pub(crate) fn live_copies() -> [u64; 2] {
    [LIVE[0].load(Ordering::Relaxed), LIVE[1].load(Ordering::Relaxed)]
}

/// Logical bytes with a system-side D3D12 shadow, before alignment and pool
/// slack. A two-sided card copy still has its CPU-side shadow here.
#[cfg(feature = "diagnostics")]
pub(crate) fn system_copy_span() -> u64 {
    live_copies()[1].saturating_sub(WINDOW_MAPPED_BYTES.load(Ordering::Relaxed))
        .saturating_sub(WC_MAPPED_SPAN.load(Ordering::Relaxed))
        .saturating_sub(PRIVATE_CPU_BYTES.load(Ordering::Relaxed))
}

/// Live software copies and native page windows, with their byte counts.
#[cfg(any(test, feature = "diagnostics"))]
pub(crate) fn memory() -> [u64; 4] {
    #[cfg(feature = "diagnostics")]
    if census_due() {
        same_bytes();
    }
    let (windows, window_bytes) = {
        let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
        // Each copy once: a window may stand under several keys.
        let mut seen = std::collections::HashSet::new();
        let bytes: u64 = loose
            .values()
            .filter(|s| seen.insert(Arc::as_ptr(s) as usize))
            .map(|s| s.len)
            .sum();
        (seen.len() as u64, bytes)
    };
    [
        LIVE[0].load(Ordering::Relaxed),
        LIVE[1].load(Ordering::Relaxed),
        windows,
        window_bytes,
    ]
}

/// Whether [`same_bytes`] is to run now: once, at the first memory line
/// `VICTORY_DUP_CENSUS` seconds or more after the first (off without it).
#[cfg(feature = "diagnostics")]
fn census_due() -> bool {
    static AFTER: std::sync::OnceLock<Option<(std::time::Instant, u64)>> = std::sync::OnceLock::new();
    static DONE: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);
    let Some((first, after)) = *AFTER.get_or_init(|| {
        let after = std::env::var("VICTORY_DUP_CENSUS").ok()?.parse().ok()?;
        Some((std::time::Instant::now(), after))
    }) else {
        return false;
    };
    first.elapsed().as_secs() >= after && !DONE.swap(true, Ordering::Relaxed)
}

/// Logs how much of the host copies of title memory holds the same bytes
/// as another copy: whole copies, and 64 KiB pieces (from each copy's
/// first byte) the same as a piece seen before or all zeros; the title
/// memory under more than one copy; and the bytes the host buffers take
/// beyond the title's (each is its own committed resource: 64 KiB lines,
/// and no buffer goes on the 4 KiB line, on any card). Windows in card
/// memory the CPU maps are not read (reads there are slow), copies placed
/// on title memory are no copies. A one-off: it reads every copy, about
/// 4 GB, on the thread of the memory line, and bytes changing meanwhile
/// only blur it.
#[cfg(feature = "diagnostics")]
fn same_bytes() {
    let started = std::time::Instant::now();
    let mut copies: Vec<Arc<Shadow>> = Vec::new();
    {
        let mut seen = std::collections::HashSet::new();
        let mut take = |s: &Arc<Shadow>| {
            if seen.insert(Arc::as_ptr(s) as usize) {
                copies.push(s.clone());
            }
        };
        LOOSE.read().unwrap_or_else(|e| e.into_inner()).values().for_each(&mut take);
    }
    copies.retain(|s| s.place.is_none());
    let mapped = copies.iter().filter(|s| s.mapped).count();
    copies.retain(|s| !s.mapped && !s.data.is_null());

    // Bytes: looked at, whole copies alike, pieces alike (windows,
    // buffers, card copies), pieces of zeros; then the host buffers'
    // width, of copies under 64 KiB their bytes, width and 4 KiB lines.
    let mut b = [0u64; 10];
    // Of the zeros and of the copies alike whole: bytes in windows, buffers
    // and card copies.
    let (mut zero_in, mut alike_in) = ([0u64; 3], [0u64; 3]);
    let mut alike_copies = 0u64;
    let mut small = 0u64;
    let mut wholes = std::collections::HashSet::new();
    let mut pieces = std::collections::HashSet::new();
    let mut zeros: std::collections::HashMap<usize, blake3::Hash> = std::collections::HashMap::new();
    let mut spans = Vec::with_capacity(copies.len());
    for s in &copies {
        let len = s.len as usize;
        let kind = if s.card.is_some() { 2 } else if s.window { 0 } else { 1 };
        // SAFETY: the copy is alive (held here) and its mapping `len` bytes.
        let bytes = unsafe { std::slice::from_raw_parts(s.data.cast_const(), len) };
        let mut whole = blake3::Hasher::new();
        for piece in bytes.chunks(PIECE) {
            let hash = blake3::hash(piece);
            whole.update(hash.as_bytes());
            let zero = *zeros.entry(piece.len()).or_insert_with(|| blake3::hash(&vec![0u8; piece.len()]));
            let n = piece.len() as u64;
            if hash == zero {
                b[4] += n;
                zero_in[kind] += n;
            } else if !pieces.insert((piece.len(), hash)) {
                b[1 + kind] += n;
            }
        }
        if !wholes.insert((len, whole.finalize())) {
            alike_copies += 1;
            b[5] += s.len;
            alike_in[kind] += s.len;
        }
        b[0] += s.len;
        b[6] += s.width();
        if s.len < PIECE as u64 {
            small += 1;
            b[7] += s.len;
            b[8] += s.width();
            b[9] += s.len.next_multiple_of(KERNEL_PAGE as u64);
        }
        spans.push((s.start, s.start + s.len));
    }
    spans.sort_unstable();
    let mut under = 0u64;
    let mut reach = 0u64;
    for (start, end) in spans {
        under += end.saturating_sub(start.max(reach));
        reach = reach.max(end);
    }
    let mb = |v: u64| v >> 20;
    tracing::info!(
        "memory, the same bytes in host copies of title memory (VICTORY_DUP_CENSUS, once, {} ms): {} copies {} MB read, \
         {mapped} windows in card memory the CPU maps not read; {alike_copies} copies the same as another whole, {} MB \
         ({} MB windows, {} MB buffers, {} MB card copies); of 64 KiB pieces, the same as another: {} MB in windows, \
         {} MB in buffers, {} MB in copies in the card's memory, and {} MB all zeros ({} MB windows, {} MB buffers, \
         {} MB card copies); title memory under more than one copy: {} MB; host buffers {} MB for {} MB of title memory, \
         of them {small} under 64 KiB {} MB for {} KB (on 4 KiB lines {} KB)",
        started.elapsed().as_millis(),
        copies.len(),
        mb(b[0]),
        mb(b[5]),
        mb(alike_in[0]),
        mb(alike_in[1]),
        mb(alike_in[2]),
        mb(b[1]),
        mb(b[2]),
        mb(b[3]),
        mb(b[4]),
        mb(zero_in[0]),
        mb(zero_in[1]),
        mb(zero_in[2]),
        mb(b[0] - under),
        mb(b[6]),
        mb(b[0]),
        mb(b[8]),
        b[7] >> 10,
        b[9] >> 10,
    );
}

// SAFETY: D3D12 resources are free-threaded; `data` is a persistent mapping
// written only on the submitting thread.
unsafe impl Send for Shadow {}
// SAFETY: as above.
unsafe impl Sync for Shadow {}

impl Shadow {
    /// The host GPU address of a title address inside the buffer.
    pub(crate) fn gpu(&self, address: u64) -> u64 {
        self.gpu + self.relative(address)
    }

    /// Cached GPU virtual address shaders bind for host and card copies
    /// (`self.buffer`'s own VA; in-place copies include their window offset).
    #[inline]
    pub(crate) fn buffer_gpu(&self) -> u64 {
        debug_assert!(self.place.is_none(), "buffer_gpu on an in-place copy");
        self.gpu
    }

    /// The title memory the copy is of: its start and length.
    pub(crate) fn span(&self) -> (u64, u64) {
        (self.start, self.len)
    }

    /// The offset of a title address in the copy, if it lies in it.
    pub(crate) fn offset_in(&self, address: u64) -> Option<u64> {
        let within = |start| address.checked_sub(start).filter(|&at| at < self.len);
        within(self.start).or_else(|| within(self.unified_address.as_ref()?.start()))
    }

    fn relative(&self, address: u64) -> u64 {
        if self.unified_address.is_some() && let Some(offset) = self.offset_in(address) {
            return offset;
        }
        address - self.start
    }

    /// Bytes from a title address to the buffer's end.
    pub(crate) fn left(&self, address: u64) -> u64 {
        self.offset_in(address).map_or_else(
            || (self.start + self.len).saturating_sub(address),
            |offset| self.len - offset,
        )
    }

    /// Whether the memory behind the copy turned out not to be write-watched:
    /// every refresh then copies its whole range.
    pub(crate) fn unwatched(&self) -> bool {
        self.watched.load(Ordering::Relaxed) == NOT_WATCHED
    }

    /// Whether a submission asks the kernel about the copy's ranges ahead:
    /// not of memory that is not watched, nor of view memory, which the
    /// kernel would refuse (and with it the ranges asked about together).
    pub(crate) fn asked_ahead(&self) -> bool {
        let watched = self.watched.load(Ordering::Relaxed);
        watched != NOT_WATCHED && (watched != GUARDED || !crate::watch::light())
    }

    /// The copy's own number (see the field).
    pub(crate) fn id(&self) -> u64 {
        self.id
    }

    /// Whether it is no copy but title memory in place (`crate::inplace`).
    pub(crate) fn in_place(&self) -> bool {
        self.place.is_some()
    }

    pub(crate) fn is_unified(&self) -> bool {
        self.unified
    }

    pub(crate) fn title_gpu_base(&self) -> u64 {
        self.unified_address.as_ref().map_or(self.start, |address| address.start())
    }

    pub(crate) fn reserved_gpu_address(&self) -> Option<&Arc<crate::pandora_unified::GpuAddress>> {
        self.unified_address.as_ref()
    }

    pub(crate) fn unified(
        heap: Option<windows::Win32::Graphics::Direct3D12::ID3D12Heap>,
        buffer: ID3D12Resource,
        offset: u64,
        start: u64,
        len: u64,
        address: Option<crate::pandora_unified::GpuAddress>,
        cpu_readback: bool,
    ) -> Self {
        // SAFETY: a live buffer spanning the mapping published by XMem.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() } + offset;
        let mut binding = Self::new_buffer(buffer, start as *mut u8, gpu, start, len, true);
        binding.place = Some((heap, offset));
        binding.unified_address = address.map(Arc::new);
        binding.cpu_readback = cpu_readback;
        *binding.watched.get_mut() = NOT_WATCHED;
        *binding.wc.get_mut() = if cpu_readback { 1 } else { 2 };
        binding
    }

    pub(crate) fn has_cpu_mapping(&self) -> bool {
        !self.data.is_null()
    }

    /// Exact address range for a committed GPU-only buffer. The reservation
    /// owns its console VA through the final reference from a list or view.
    pub(crate) fn committed_uav(
        buffer: ID3D12Resource, address: crate::pandora_unified::GpuAddress, len: u64,
    ) -> Self {
        let start = address.start();
        // SAFETY: the newly created DEFAULT resource is a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        let mut binding = Self::new_buffer(buffer, std::ptr::null_mut(), gpu, start, len, true);
        binding.place = Some((None, 0));
        binding.unified_address = Some(Arc::new(address));
        *binding.watched.get_mut() = NOT_WATCHED;
        binding
    }

    /// A window of the page pool over the pool's tiles (`crate::pandora_pagebuf`):
    /// `buffer` is reserved and begins at the window's start; `gpu_resident`,
    /// no copy.
    fn pool(buffer: ID3D12Resource, start: u64, len: u64, window: crate::pandora_pagebuf::Window) -> Self {
        // SAFETY: a live buffer.
        let gpu = unsafe { buffer.GetGPUVirtualAddress() };
        // (Made as a native mapping is: not counted with the copies, no
        // pages to note.)
        let mut shadow = Self::new_buffer(buffer, start as *mut u8, gpu, start, len, true);
        shadow.unified = false;
        shadow.window = true;
        *shadow.watched.get_mut() = NOT_WATCHED;
        shadow.pool = Some(window);
        shadow
    }

    /// Whether it is a window of the page pool over the pool's tiles
    /// (`crate::pandora_pagebuf`).
    pub(crate) fn pool_window(&self) -> bool {
        self.pool.is_some()
    }

    fn buffer_in_use(&self) -> bool {
        // The page-pool's WINDOWS registry holds a reference so its
        // publication pass can send UpdateTileMappings. It leaves with
        // the Shadow via Window::drop. Counting it as a reader kept all
        // reserved buffer windows in the idle cache indefinitely.
        crate::host::references(&self.buffer) > 1 + u32::from(self.pool_window())
    }

    /// Offset of a title address from the buffer's start.
    pub(crate) fn offset(&self, address: u64) -> u64 {
        self.relative(address) + self.place.as_ref().map_or(0, |place| place.1)
    }

    /// Keep the native allocation and its address alive through execution.
    pub(crate) fn refresh(self: &Arc<Self>, list: &HostList, _address: u64, _len: u64) {
        list.keep_unified(self);
        #[cfg(feature = "diagnostics")]
        list.note_native_read(_address, _len.min(self.left(_address)), crate::host::pandora_inflight::REFRESH);
    }

    #[cfg(feature = "diagnostics")]
    fn face_side(&self) -> crate::facewatch::Side {
        crate::facewatch::Side {
            id: self.id,
            in_place: self.place.is_some(),
            window: self.window,
            card: self.card.is_some(),
            start: self.start,
            len: self.len,
        }
    }

    fn desc_info(&self) -> (u64, u32) {
        *self.width.get_or_init(|| {
            // SAFETY: a live buffer.
            let desc = unsafe { self.buffer.GetDesc() };
            (desc.Width, desc.Flags.0 as u32)
        })
    }

    /// The bytes of the host buffer.
    pub(crate) fn width(&self) -> u64 {
        self.desc_info().0
    }

    pub(crate) fn resource_flags(&self) -> u32 {
        self.desc_info().1
    }

    pub(crate) fn indirect_slot(&self) -> &Arc<crate::recording_slots::ObjectSlot> {
        self.indirect_slot.get_or_init(crate::recording_slots::ObjectSlot::unique)
    }

    fn new(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64) -> Shadow {
        Self::new_buffer(buffer, data, gpu, start, len, false)
    }

    fn new_buffer(buffer: ID3D12Resource, data: *mut u8, gpu: u64, start: u64, len: u64, unified: bool) -> Shadow {
        let pages = if unified {
            0
        } else {
            LIVE[0].fetch_add(1, Ordering::Relaxed);
            LIVE[1].fetch_add(len, Ordering::Relaxed);
            (start + len).div_ceil(PAGE as u64) - start / PAGE as u64
        };
        Shadow {
            gpu_resident: unified,
            landings: Mutex::default(),
            landing: Default::default(),
            width: Default::default(),
            record_slot: crate::recording_slots::ObjectSlot::for_object(&buffer),
            indirect_slot: Default::default(),
            buffer,
            data,
            gpu,
            start,
            len,
            copy_lock: Mutex::new(()),
            copied: (0..pages as usize).map(|_| AtomicU64::new(0)).collect(),
            ranged_seq: AtomicU64::new(0),
            ranged: [const { (AtomicUsize::new(0), AtomicUsize::new(0), AtomicU64::new(0)) }; 2],
            watched: AtomicU8::new(0),
            pending: Mutex::default(),
            has_pending: std::sync::atomic::AtomicBool::new(false),
            flights: Mutex::default(),
            merging: RwLock::default(),
            used: AtomicU64::new(crate::host::moment()),
            frames: Default::default(),
            asked: [AtomicU64::new(u64::MAX), AtomicU64::new(0)],
            unsized_asks: AtomicU64::new(0),
            written: Default::default(),
            id: {
                static NEXT: AtomicU64 = AtomicU64::new(1);
                NEXT.fetch_add(1, Ordering::Relaxed)
            },
            card: None,
            window: false,
            changes_only: Default::default(),
            wc: AtomicU8::new(0),
            mapped: false,
            place: None,
            unified,
            unified_address: None,
            cpu_readback: false,
            pool: None,
        }
    }

    /// `[address, address + len)` cut to the buffer, as offsets in the copy.
    fn inside(&self, address: usize, len: usize) -> (usize, usize) {
        let (start, end) = (self.start as usize, (self.start + self.len) as usize);
        let from = address.clamp(start, end);
        (from - start, (address + len).clamp(from, end) - start)
    }

    /// Preserve the owner and record the bytes written at its engine address.
    pub(crate) fn gpu_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.left(address));
        crate::pandora_engine_geo::gpu_write(address as usize, len as usize);
        list.note_buffer_access(self, true);
        if self.pool.is_some() {
            crate::pandora_pagebuf::gpu_written(len);
            list.note_batch_write(address, len);
        } else {
            self.mapped_write(list, address, len);
        }
    }

    pub(crate) fn shader_writes(self: &Arc<Self>, list: &HostList, address: u64, len: u64, _pipeline: usize) {
        self.gpu_writes(list, address, len);
    }

    /// Native writes are already in the mapped allocation. A CPU reader of
    /// a readback heap needs the exact producing submission before fetching it.
    pub(crate) fn mapped_write(&self, list: &HostList, address: u64, len: u64) {
        let len = len.min(self.left(address));
        list.note_batch_write(address, len);
        if self.cpu_readback && len != 0 && let Some(offset) = self.offset_in(address) {
            list.note_native_readback(self.start + offset, len);
        }
    }

    /// Whether all of the copy's title memory was asked for write-combined
    /// ([`title_memory_write_combined`]); found once.
    fn write_combined(&self) -> bool {
        // 0 unknown, 1 no, 2 yes.
        match self.wc.load(Ordering::Relaxed) {
            1 => false,
            2 => true,
            _ => {
                let wc = is_write_combined(self.start, self.len);
                self.wc.store(if wc { 2 } else { 1 }, Ordering::Relaxed);
                if wc {
                    tracing::info!(
                        start = format_args!("{:#x}", self.start),
                        len = format_args!("{:#x}", self.len),
                        "write-combined title memory: what shaders write in its copy is not copied back (VICTORY_WC_NO_BACK)"
                    );
                }
                wc
            }
        }
    }

    /// Declare writes for the software address directory's card-side storage.
    pub(crate) fn writing(&self, address: usize, len: usize) {
        if self.card.is_none() {
            return;
        }
        let range = (address, address + len);
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            self.flights.lock().unwrap_or_else(|e| e.into_inner()).declare(range, PREPARED.load(Ordering::Relaxed));
        }
        if !pending.contains(&range) {
            pending.push(range);
            self.has_pending.store(true, Ordering::Release);
        }
    }

    /// Verification mode (`VICTORY_GPU_RO_CHECK=1`): warns if any GPU-to-title
    /// copy-back/merge writes changed bytes inside a GPU-read-only region.
    /// Covers card and non-card copies, compared and uncompared ranges, and
    /// both relay and synchronous paths.
    fn check_gpu_ro_merge(&self, title_at: usize, len: usize, path: &'static str) {
        if !gpu_ro_check() || len == 0 {
            return;
        }
        let at = title_at as u64;
        let len = len as u64;
        if overlaps_gpu_readonly(at, len) {
            static WARNED: AtomicU64 = AtomicU64::new(0);
            let n = WARNED.fetch_add(1, Ordering::Relaxed) + 1;
            if n <= 16 || n.is_power_of_two() {
                tracing::warn!(
                    hit = n,
                    path,
                    range = format_args!("{at:#x}..{:#x}", at + len),
                    shadow = format_args!("{:#x}+{:#x}", self.start, self.len),
                    card = self.card.is_some(),
                    "VICTORY_GPU_RO_CHECK: GPU write merged into a GPU-read-only region"
                );
            }
        }
    }

    /// Release a flight's write declarations after its GPU results landed.
    /// An overlapping range remains pending until every declaring flight lands.
    pub(crate) fn copy_back_done(&self, ranges: &[(usize, usize)]) {
        #[cfg(feature = "diagnostics")]
        crate::facewatch::landed(self.face_side(), ranges);
        if self.place.is_some() {
            return;
        }
        let mut pending = self.pending.lock().unwrap_or_else(|e| e.into_inner());
        if relay() {
            let free = self.flights.lock().unwrap_or_else(|e| e.into_inner()).done(ranges);
            pending.retain(|r| free.binary_search(r).is_err());
        } else {
            pending.retain(|r| !ranges.contains(r));
        }
        self.has_pending.store(!pending.is_empty(), Ordering::Release);
    }

    /// The 64 KiB pieces aligned to title memory that cover offsets
    /// `[from, to)` of the buffer, with `from < to`.
    fn pieces(&self, from: usize, to: usize) -> std::ops::Range<usize> {
        pieces_of(self.start as usize, from, to)
    }

    /// The offsets in the copy that piece `piece` holds.
    fn piece(&self, piece: usize) -> (usize, usize) {
        piece_at(self.start as usize, self.len as usize, piece)
    }

    /// Whether shaders of a submission not yet copied back may be writing
    /// the copy.
    pub(crate) fn writes_pending(&self) -> bool {
        self.has_pending.load(Ordering::Acquire)
    }

    /// Whether one of those submissions may be writing in title memory
    /// `[from, to)`.
    pub(crate) fn writes_pending_in(&self, from: usize, to: usize) -> bool {
        self.has_pending.load(Ordering::Acquire)
            && self.pending.lock().unwrap_or_else(|e| e.into_inner()).iter().any(|&(a, e)| a < to && e > from)
    }

    /// What shaders wrote in `[from, to)` (offsets) was put into title memory.
    fn note_landing(&self, from: usize, to: usize) {
        let first = self.start as usize / KERNEL_PAGE;
        let pages = (self.start as usize + from) / KERNEL_PAGE - first..(self.start as usize + to).div_ceil(KERNEL_PAGE) - first;
        let mut bits = self.landings.lock().unwrap_or_else(|e| e.into_inner());
        if bits.is_empty() {
            let all = (self.start + self.len).div_ceil(KERNEL_PAGE as u64) as usize - first;
            bits.resize(all.div_ceil(64), 0);
        }
        for page in pages {
            bits[page / 64] |= 1 << (page % 64);
        }
        self.landing.store(true, Ordering::Release);
    }

    /// [`Shadow::take`] of `[from, to)`, which the copy held before and which
    /// is written since: where it may be only the landing that wrote it, the
    /// 4 KiB that title memory and the CPU's side have alike are left as they
    /// Whether shaders read and write this copy in the card's own memory
    /// ([`cards`]).
    pub(crate) fn carded(&self) -> bool {
        self.card.is_some()
    }

    /// Shaders store in it what is not declared: from here on only the dwords
    /// the title changes go up ([`by_address`]).
    pub(crate) fn keep_stores(&self) {
        self.changes_only.store(true, Ordering::Relaxed);
    }

    /// Offsets `[from, to)` go up again whole, as the CPU's side has them.
    pub(crate) fn resend(&self, from: usize, to: usize) {
        self.card_changed(from, to);
    }

    /// The CPU side's bytes at offsets `[from, to)` changed: they go to the
    /// card's side before the next submission.
    fn card_changed(&self, from: usize, to: usize) {
        self.card_changed_runs(std::iter::once((from, to)));
    }

    /// [`Shadow::card_changed`] of each of `runs`.
    fn card_changed_runs(&self, runs: impl Iterator<Item = (usize, usize)>) {
        let Some(card) = &self.card else {
            return;
        };
        let mut runs = runs.filter(|r| r.0 < r.1).peekable();
        if runs.peek().is_none() {
            return;
        }
        let mut dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
        push_dirty_runs(&mut dirty, runs);
        // (Under the lock: what takes the list sees it or finds it set.)
        if !card.touched.swap(true, Ordering::AcqRel)
            && let Some(me) = card.me.get()
        {
            TOUCHED.lock().unwrap_or_else(|e| e.into_inner()).push(me.clone());
        }
    }

    /// Whether shaders were ever declared to write it.
    pub(crate) fn written(&self) -> bool {
        self.written.load(Ordering::Relaxed)
    }

    /// `bytes` were put into title memory at `address`, and the submission
    /// being prepared copies the same to the copy at that copy's place in its
    /// list: the reference (the CPU's side of a copy in the card's memory, the
    /// snapshot) takes them and nothing is sent. What the card makes of them
    /// is then what differs from them when the submission has run. The range
    /// is declared written by it, and its sends are taken.
    pub(crate) fn placed_copy(&self, address: usize, bytes: &[u8]) {
        let (from, to) = self.inside(address, bytes.len());
        if from >= to || self.card.is_none() {
            return;
        }
        let bytes = &bytes[self.start as usize + from - address..][..to - from];
        let _merging = self.merging.write().unwrap_or_else(|e| e.into_inner());
        // SAFETY: the card mirror owns these mapped bytes. The merge lock
        // excludes a landing on the same range.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.data.add(from), bytes.len()) };
    }

    /// Of a copy in the card's memory: where its CPU side is.
    pub(crate) fn card_data(&self) -> *const u8 {
        self.data
    }

    /// Diagnostics: of a copy in the card's memory, what its CPU side holds
    /// at offsets `[at, at + len)` (cut to the copy).
    pub(crate) fn card_held(&self, at: usize, len: usize) -> Vec<u8> {
        let to = (at + len).min(self.len as usize);
        if self.card.is_none() || at >= to {
            return Vec::new();
        }
        // SAFETY: inside the mapping; the caller holds the submission lock,
        // under which it is written but for what is being landed.
        unsafe { std::slice::from_raw_parts(self.data.add(at).cast_const(), to - at) }.to_vec()
    }

    /// Diagnostics: the offsets whose bytes have not gone to the card's side
    /// yet.
    pub(crate) fn card_dirty_now(&self) -> Vec<(usize, usize)> {
        self.card.as_ref().map_or_else(Vec::new, |c| c.dirty.lock().unwrap_or_else(|e| e.into_inner()).clone())
    }

    /// Of a copy in the card's memory: the CPU's side (PC memory), the
    /// card side's bytes from before if made yet, and their size.
    pub(crate) fn card_sides(&self) -> Option<(Option<&ID3D12Resource>, Option<&ID3D12Resource>, u64)> {
        let card = self.card.as_ref()?;
        let before = card.before.get().map(|(b, _)| b);
        Some((card.staging.shared(), before, card.size))
    }

    /// Lock-free check for whether this card copy has its hash-comparison
    /// `before` buffer created.
    #[inline]
    pub(crate) fn card_has_before(&self) -> bool {
        self.card.as_ref().is_some_and(|c| c.before.get().is_some())
    }

    /// Lock-free cached GPU virtual address of this card copy's `before`
    /// hash buffer, if created.
    #[inline]
    pub(crate) fn card_before_gpu(&self) -> Option<u64> {
        self.card.as_ref()?.before.get().map(|&(_, gpu)| gpu)
    }

    /// Shader writes are declared for a copy in the card's memory: makes
    /// its "before" twin with `make` (bytes to buffer) if it has none.
    /// Whether one was made now: the caller fills it, whole, from the
    /// card's side before the submission's lists run. Without one (no
    /// memory) every piece of a declared range is fetched.
    pub(crate) fn card_make_before(&self, make: impl FnOnce(u64) -> Option<ID3D12Resource>) -> bool {
        let Some(card) = &self.card else {
            return false;
        };
        if card.before.get().is_some() {
            return false;
        }
        // Defensive double-check lock (the sole current caller already holds `CARD_WORK`;
        // does not add reader-side ordering beyond `OnceLock`'s acquire/release).
        let _lock = card.before_lock.lock().unwrap_or_else(|e| e.into_inner());
        if card.before.get().is_some() {
            return false;
        }
        let Some(buf) = make(card.size) else {
            return false;
        };
        // SAFETY: `buf` is a live D3D12 buffer created by `make`.
        let gpu = unsafe { buf.GetGPUVirtualAddress() };
        let set = card.before.set((buf, gpu));
        debug_assert!(set.is_ok());
        CARD_BYTES[1].fetch_add(card_hash_bytes(card.size), Ordering::Relaxed);
        true
    }

    /// The declared range `[address, end)` as the compare on the card
    /// takes it; `None` if none of it lies in the copy.
    pub(crate) fn card_span(&self, address: usize, end: usize) -> Option<CardSpan> {
        let (from, to) = self.inside(address, end.saturating_sub(address));
        (from < to).then(|| card_span_of(self.start as usize, from, to))
    }

    /// The pieces that hold offsets `[from, to)` of the copy (cut to it),
    /// as the card's hashing takes them.
    pub(crate) fn card_run(&self, from: usize, to: usize) -> CardSpan {
        let to = to.min(self.len as usize);
        card_span_of(self.start as usize, from.min(to.saturating_sub(1)), to)
    }

    /// Pieces of `ranges` as sorted disjoint runs.
    pub(crate) fn card_piece_runs(&self, ranges: &[(usize, usize)]) -> Vec<CardSpan> {
        card_piece_runs_of(self.start as usize, self.len as usize, ranges)
    }

    /// The offsets of piece `i` of `span` that lie in the span.
    pub(crate) fn card_piece(&self, span: &CardSpan, i: u32) -> (usize, usize) {
        card_piece_of(self.start as usize, self.len as usize, span, i)
    }

    /// The piece that holds offset `at`.
    pub(crate) fn card_piece_of(&self, at: usize) -> u32 {
        self.pieces(at, at + 1).start as u32
    }

    /// The offsets the compare on the card hashes of a piece: what lies of
    /// it in the card's buffer (which may be longer than the copy), widened
    /// to 16 bytes.
    pub(crate) fn card_hashed(&self, piece: u32) -> (usize, usize) {
        let size = self.card_hash_size() as usize;
        card_hashed_of(self.start as usize, size, piece as usize)
    }

    /// The bytes of the copy the card's hashes cover: the title buffer's own,
    /// rounded up to the hash's 16-byte step. The card's buffer is the title
    /// buffer rounded up to 64 KiB, of which a title buffer of 288 bytes can
    /// give nothing back but those (after fxceless c36971b2).
    /// `VICTORY_CARD_HASH_LEN=0`: the whole buffer.
    pub(crate) fn card_hash_size(&self) -> u64 {
        static OWN: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        let size = self.card.as_ref().map_or(self.len, |c| c.size);
        if *OWN.get_or_init(|| std::env::var_os("VICTORY_CARD_HASH_LEN").is_none_or(|v| v != "0")) {
            self.len.next_multiple_of(16).min(size)
        } else {
            size
        }
    }

    /// The walls trace (`crate::host::walls_trace`): a piece of `fetched`
    /// bytes of this copy came back from the card and `written` of them
    /// went into title memory. Summed per buffer and logged once a frame:
    /// which shader-written buffers the title's CPU could see fresh in
    /// that frame, and how much of each changed.
    pub(crate) fn walls_merged(&self, fetched: usize, written: usize) {
        if !crate::host::walls_trace() {
            return;
        }
        static SEEN: Mutex<(u64, BTreeMap<u64, (u64, u32, u64, u64)>)> = Mutex::new((0, BTreeMap::new()));
        let frame = crate::frame::current();
        let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
        if seen.0 != frame {
            let buffers: Vec<String> = seen
                .1
                .iter()
                .map(|(at, v)| format!("{at:#x}+{:#x}: {} pieces, {} fetched, {} written", v.0, v.1, v.2, v.3))
                .take(32)
                .collect();
            if !buffers.is_empty() {
                tracing::info!(
                    frame = seen.0,
                    count = seen.1.len(),
                    buffers = ?buffers,
                    "walls trace: shader-written card buffers merged into title memory in this frame"
                );
            }
            seen.1.clear();
            seen.0 = frame;
        }
        let entry = seen.1.entry(self.start).or_insert((self.len, 0, 0, 0));
        entry.1 += 1;
        entry.2 += fetched as u64;
        entry.3 += written as u64;
    }

    /// After a submission, for a copy in the card's memory: `gpu` is what
    /// the card's side holds at offset `at` on, in a piece the compare
    /// found differing. The bytes shaders wrote (those that differ from the
    /// CPU's side, which is what the card's side held when they started)
    /// go into title memory, from the first to the last of them, as
    /// [`Shadow::copy_back`] puts them; the CPU's side takes the result and
    /// sends it up before the next submission. `title` is scratch memory.
    /// Returns the bytes written to title memory.
    pub(crate) fn card_merge(&self, at: usize, gpu: &[u8], title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        if gpu.is_empty() || self.card.is_none() || at + gpu.len() > self.len as usize {
            return 0;
        }
        // SAFETY: inside the mapping (checked above); only the submitting
        // thread writes it.
        let old = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, old) else {
            return 0;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackDiffer, 1);
        let last = last_difference(gpu, old).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, old) = (&gpu[first..=last], &mut old[first..=last]);
        title.clear();
        title.resize(n, 0);
        let mut written = 0;
        if crate::host::read_into((start + at) as *const u8, title) {
            // The stretch as read: what the card did not change is the
            // title's, and may have been written again since.
            // As in `copy_back`: the card's byte where it is not what it
            // was before the submission, else the title's.
            let mut differs = 0u8;
            let was = title.clone();
            for ((t, g), o) in title.iter_mut().zip(gpu).zip(old.iter_mut()) {
                let wrote = if *g != *o { 0xffu8 } else { 0 };
                let merged = (*t & !wrote) | (*g & wrote);
                differs |= merged ^ *t;
                *t = merged;
                *o = merged;
            }
            if differs != 0 {
                written = put_changed(start + at, &was, title);
                if written > 0 {
                    self.check_gpu_ro_merge(start + at, n, "card_merge");
                }
            }
        } else {
            // Title memory is not mapped there: the copy keeps what the
            // card wrote, as before.
            old.copy_from_slice(gpu);
        }
        // The card's side and its "before" take the result.
        self.card_changed(at, at + n);
        written
    }

    /// [`relay`], for a copy in the card's memory: `gpu` is what the
    /// card's side held at offset `at` on when a fetch sent after send
    /// `fetched_after` (`crate::host`'s order of the queue) ran, in a piece
    /// the compare found differing. The bytes that differ from the CPU's
    /// side are what shaders wrote; they go into title memory, from the
    /// first to the last of them, and into the CPU's side. Nothing is sent
    /// up afterwards (the card holds these bytes or newer ones: sending
    /// them up could undo a later flight's write), and the title's other
    /// bytes are left to the refresh.
    ///
    /// Left out: bytes of the CPU's side that hold title bytes the card
    /// had not received when the fetch ran, those still to go up and those
    /// that went up with a later send. There the card's side is the older
    /// one, and taking it for a shader's write would put it over what the
    /// title wrote. The merge lock also protects [`Shadow::merge_under_writes`].
    /// `title` is scratch memory. Returns the bytes written to title
    /// memory.
    pub(crate) fn card_merge_relay(&self, at: usize, gpu: &[u8], fetched_after: u64, title: &mut Vec<u8>) -> usize {
        let start = self.start as usize;
        let Some(card) = &self.card else {
            return 0;
        };
        if gpu.is_empty() || at + gpu.len() > self.len as usize {
            return 0;
        }
        let _side = self.merging.write().unwrap_or_else(|e| e.into_inner());
        // SAFETY: inside the mapping (checked above). The offsets are in a
        // range declared and not done with, which no refresh writes; what
        // does write it (the title's bytes put in under shader writes)
        // holds the lock held here.
        let held = unsafe { std::slice::from_raw_parts_mut(self.data.add(at), gpu.len()) };
        let Some(first) = first_difference(gpu, held) else {
            return 0;
        };
        #[cfg(feature = "diagnostics")]
        crate::copystat::add(crate::copystat::C::BackDiffer, 1);
        let last = last_difference(gpu, held).unwrap_or(first);
        let (at, n) = (at + first, last + 1 - first);
        let (gpu, held) = (&gpu[first..=last], &mut held[first..=last]);
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < at + n && b > at).collect();
            sent.near(fetched_after, at, at + n, &mut skip);
            skip
        };
        title.clear();
        title.resize(n, 0);
        let mapped = crate::host::read_into((start + at) as *const u8, title);
        let was = title.clone();
        let mut changed = false;
        for (a, b) in outside(at, at + n, skip) {
            let (a, b) = (a - at, b - at);
            // Title memory that is not mapped: the CPU's side keeps what
            // the card wrote, as before; `title` is scratch then.
            changed |= merge_piece(&gpu[a..b], &mut held[a..b], &mut title[a..b]);
        }
        if !mapped || !changed {
            return 0;
        }
        let put = put_changed(start + at, &was, title);
        if put > 0 {
            self.check_gpu_ro_merge(start + at, n, "card_merge_relay");
        }
        put
    }

}

/// For tests: copies with no host buffer behind them.
#[cfg(test)]
impl Shadow {
    /// A copy at `data` of title memory `[start, start + len)`, with a card
    /// side if `card`. It is never let go: there is no buffer to release.
    pub(crate) fn unbacked(start: u64, data: *mut u8, len: u64, card: bool) -> Arc<Shadow> {
        // SAFETY: an interface pointer nothing calls.
        let none = || unsafe { std::mem::transmute::<usize, ID3D12Resource>(8) };
        let mut shadow = Shadow::new(none(), data, 0, start, len);
        if card {
            shadow.card = Some(Card {
                staging: CardCpu::Shared(none()),
                before: std::sync::OnceLock::new(),
                before_lock: Mutex::new(()),
                dirty: Mutex::default(),
                sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
                size: len.next_multiple_of(PIECE as u64),
                arena: Arena::No,
            });
        }
        let shadow = Arc::new(shadow);
        std::mem::forget(shadow.clone());
        shadow
    }

    /// What shaders wrote goes into title memory ([`put_changed`]).
    pub(crate) fn put(at: usize, title: &[u8], merged: &[u8]) {
        put_changed(at, title, merged);
    }

    /// What is to go up to the card, noted as sent with `number`, as
    /// [`card_dirty`] does; notes of sends up to `merged` go.
    pub(crate) fn send_up(&self, number: u64, merged: u64) -> Vec<(usize, usize)> {
        let card = self.card.as_ref().unwrap();
        let mut dirty = card.dirty.lock().unwrap();
        let ranges = std::mem::take(&mut *dirty);
        let mut sent = card.sent.lock().unwrap();
        sent.forget(merged);
        sent.note(number, ranges.clone());
        ranges
    }

    /// What is to go up to the card, taken.
    pub(crate) fn take_dirty(&self) -> Vec<(usize, usize)> {
        std::mem::take(&mut *self.card.as_ref().unwrap().dirty.lock().unwrap())
    }
}

impl Shadow {
    /// [`Shadow::card_merge_relay`] of several pieces, each within one
    /// 64 KiB block of title memory: from and to (offsets in the copy), and
    /// where the fetched bytes are. On any thread: several may land pieces
    /// of one copy, no two the same bytes. Returns the bytes put into title
    /// memory.
    ///
    /// What is left out is as there, asked once for all of them: the notes
    /// of bytes that went up (or are to go up) behind the fetch only move
    /// from `dirty` to `sent`, with a later number, and grow only by
    /// [`Shadow::merge_under_writes`], which the lock held here keeps out.
    ///
    /// # Safety
    /// The third of each piece is the address of its bytes, which stay as
    /// they are during the call.
    pub(crate) unsafe fn land_card(&self, pieces: &[(usize, usize, usize)], fetched_after: u64, notes: &mut crate::land::Notes) -> u64 {
        let Some(card) = &self.card else {
            return 0;
        };
        let waiting = std::time::Instant::now();
        let _merging = self.merging.read().unwrap_or_else(|e| e.into_inner());
        crate::land::spent(crate::land::stat::LOCK, waiting);
        let (from, to) = pieces.iter().fold((usize::MAX, 0), |(a, b), p| (a.min(p.0), b.max(p.1)));
        let skip: Vec<(usize, usize)> = {
            let dirty = card.dirty.lock().unwrap_or_else(|e| e.into_inner());
            let sent = card.sent.lock().unwrap_or_else(|e| e.into_inner());
            let mut skip: Vec<(usize, usize)> = dirty.iter().copied().filter(|&(a, b)| a < to && b > from).collect();
            sent.near(fetched_after, from, to, &mut skip);
            skip
        };
        let skip = if skip.is_empty() { skip } else { joined(skip) };
        let mut parts: Vec<(usize, usize)> = Vec::new();
        let mut put = 0;
        for &(lo, hi, now) in pieces {
            if lo >= hi || hi > self.len as usize {
                continue;
            }
            let slice: &[(usize, usize)] = if skip.is_empty() {
                &[(0, hi - lo)]
            } else {
                outside_sorted_into(lo, hi, &skip, &mut parts);
                &parts
            };
            // SAFETY: inside the mapping (checked above), in a range
            // declared and not done with, which no refresh writes; the
            // title's bytes are kept out by the lock; the caller's.
            // Where title memory is not mapped the CPU's side keeps what
            // the card wrote, as before.
            let merged =
                unsafe { crate::land::piece(self.start as usize + lo, now as *const u8, self.data.add(lo), slice, true, notes, self) };
            self.walls_merged(hi - lo, merged as usize);
            if merged > 0 {
                self.check_gpu_ro_merge(self.start as usize + lo, hi - lo, "land_card");
                self.note_landing(lo, hi);
            }
            put += merged;
        }
        put
    }

    /// What shaders wrote in 64 KiB block `block` (of title memory) of this
    /// copy was put into title memory beside the guard, which was noted as a
    /// write with number `now`, `before` the number of the block's last write
    /// before. If the copy held title memory's bytes of the block ahead of
    /// that it holds them still, and is noted to ([`crate::land`] says why);
    /// whether it was.
    ///
    /// That it did: it took the whole block after that write, and no other
    /// came that is not noted yet. Looked at after the note, whatever comes
    /// later has a number above it: a write of the title's takes the block's
    /// bit, until an asking has noted it.
    pub(crate) fn landed(&self, block: usize, before: u64, now: u64) -> bool {
        let Some(page) = block.checked_sub(self.start as usize / PAGE) else {
            return false;
        };
        let _lock = self.copy_lock.lock().unwrap_or_else(|e| e.into_inner());
        let Some(slot) = self.copied.get(page) else {
            return false;
        };
        let cur = slot.load(Ordering::Relaxed);
        let held = cur != 0 && cur >= before && crate::watch::block_published(block);
        if held {
            slot.store(cur.max(now), Ordering::Release);
        }
        held
    }
}

#[cfg(test)]
mod land_tests {
    use super::{Card, PIECE, Shadow};
    use std::sync::Mutex;
    use std::sync::atomic::Ordering;

    /// Run this test alone, once with VICTORY_CARD_CPU_HEAP=0 and once with 1.
    /// Each process retains and touches exactly the same eight CPU mirrors.
    #[test]
    #[ignore = "DXGI nonlocal memory measurement on a discrete adapter"]
    fn measure_cpu_mirror_nonlocal_usage() {
        use super::{CardCpu, PRIVATE_CPU_BYTES};
        const MIB: usize = 1 << 20;
        const SIZE: usize = 32 * MIB;
        let host = crate::host::host().expect("D3D12 device for this measurement");
        let expected_private = std::env::var("VICTORY_CARD_CPU_HEAP").as_deref() == Ok("1");
        let nonlocal = || host.video_memory_groups().expect("DXGI memory groups")[1][1];
        let before = nonlocal();
        let mut mirrors = Vec::new();
        for tag in 1u8..=8 {
            let (mirror, data) = CardCpu::allocate(SIZE as u64).expect("allocate CPU mirror");
            assert_eq!(mirror.shared().is_none(), expected_private);
            // SAFETY: the live mirror owns SIZE writable bytes and is exclusive to this test.
            unsafe { std::ptr::write_bytes(data, tag, SIZE) };
            mirrors.push((mirror, data, tag));
        }
        let live = nonlocal();
        for (_, data, tag) in &mirrors {
            // SAFETY: all eight allocations remain alive, initialized and unmodified.
            assert_eq!(unsafe { data.add(SIZE - 1).read_volatile() }, *tag);
        }
        let private = PRIVATE_CPU_BYTES.load(Ordering::Relaxed);
        assert_eq!(private, if expected_private { 8 * SIZE as u64 } else { 0 });
        eprintln!("mirror bytes {}: nonlocal before {before}, live {live}, private {private}", 8 * SIZE);
        drop(mirrors);
        assert_eq!(PRIVATE_CPU_BYTES.load(Ordering::Relaxed), 0);
    }

    /// A copy in the card's memory of title memory at `title` (its card side
    /// is never looked at here), all bytes 0 on the CPU's side.
    fn copy_of(title: usize, len: usize) -> Option<Shadow> {
        let (buffer, data) = crate::host::host()?.shared_buffer(len as u64)?;
        // SAFETY: the mapping, `len` bytes.
        unsafe { std::ptr::write_bytes(data, 0, len) };
        let mut shadow = Shadow::new(buffer.clone(), data, 0, title as u64, len as u64);
        shadow.card = Some(Card {
            staging: super::CardCpu::Shared(buffer),
            before: std::sync::OnceLock::new(),
            before_lock: Mutex::new(()),
            dirty: Mutex::default(),
            sent: Mutex::default(),
                touched: Default::default(),
                me: std::sync::OnceLock::new(),
            size: len as u64,
            arena: super::Arena::No,
        });
        Some(shadow)
    }

    /// Memory that stays (`crate::watch` knows its addresses): private, or a
    /// view noted as the runtime notes the title's.
    fn memory(len: usize, view: bool) -> usize {
        use windows_sys::Win32::System::Memory as mem;
        // SAFETY: plain allocations of our own.
        unsafe {
            if !view {
                return mem::VirtualAlloc(std::ptr::null(), len, mem::MEM_RESERVE | mem::MEM_COMMIT, mem::PAGE_READWRITE) as usize;
            }
            let section = mem::CreateFileMappingW(-1isize as _, std::ptr::null(), mem::PAGE_READWRITE, 0, len as u32, std::ptr::null());
            let at = mem::MapViewOfFile(section, mem::FILE_MAP_WRITE, 0, 0, len).Value as usize;
            crate::inplace::title_memory_section(section as usize, len as u64, true);
            crate::title_memory_remapped(at, len);
            crate::inplace::title_memory_view(at, len, section as usize, 0);
            at
        }
    }

    fn random(seed: &mut u64) -> usize {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 8) as usize
    }

    /// [`Shadow::land_card`] leaves title memory and the CPU's side as
    /// [`Shadow::card_merge_relay`] does, with title bytes that went up
    /// behind the fetch, or have not gone up, left out.
    #[test]
    fn pieces_land_as_the_merge_one_by_one_lands_them() {
        assert!(crate::safecopy::on());
        const LEN: usize = 3 * PIECE;
        let mut seed = 0x1234_5678_9abcu64;
        for view in [false, true] {
            let (a, b) = (memory(LEN, view), memory(LEN, view));
            let (Some(one), Some(many)) = (copy_of(a, LEN), copy_of(b, LEN)) else {
                return; // no host GPU
            };
            // SAFETY: the two memories and the two mappings.
            let bytes = |at: usize| unsafe { std::slice::from_raw_parts_mut(at as *mut u8, LEN) };
            for round in 0..40u32 {
                let base: Vec<u8> = (0..LEN).map(|_| random(&mut seed) as u8).collect();
                let (mut held, mut title, mut now) = (base.clone(), base.clone(), base);
                let (mut dirty, mut sent) = (Vec::new(), Vec::new());
                for k in 0..120 {
                    let at = random(&mut seed) % LEN / 4 * 4;
                    let n = (random(&mut seed) % 900 / 4 * 4).min(LEN - at);
                    match k % 4 {
                        0 | 1 => now[at..at + n].fill(random(&mut seed) as u8),
                        2 => title[at..at + n].fill(random(&mut seed) as u8),
                        // Title bytes put into the CPU's side meanwhile.
                        _ => {
                            let byte = random(&mut seed) as u8;
                            held[at..at + n].fill(byte);
                            title[at..at + n].fill(byte);
                            if k % 8 == 3 {
                                dirty.push((at, at + n));
                            } else {
                                sent.push((at, at + n, u64::from(round % 3) + (k as u64 / 16)));
                            }
                        }
                    }
                }
                let after = 4u64;
                for (shadow, at) in [(&one, a), (&many, b)] {
                    crate::watch::writing(at, LEN);
                    bytes(at).copy_from_slice(&title);
                    bytes(shadow.data as usize).copy_from_slice(&held);
                    let card = shadow.card.as_ref().expect("made with one");
                    *card.dirty.lock().unwrap() = dirty.clone();
                    *card.sent.lock().unwrap() = super::SentRuns::of(&sent);
                }
                let pieces: Vec<(usize, usize)> = (0..3).map(|p| (p * PIECE + 16, (p + 1) * PIECE - 4)).collect();
                let mut scratch = Vec::new();
                for &(lo, hi) in &pieces {
                    one.card_merge_relay(lo, &now[lo..hi], after, &mut scratch);
                }
                let addressed: Vec<(usize, usize, usize)> =
                    pieces.iter().map(|&(lo, hi)| (lo, hi, now.as_ptr() as usize + lo)).collect();
                let mut notes = crate::land::Notes::default();
                // SAFETY: the fetched bytes are `now`'s.
                unsafe { many.land_card(&addressed, after, &mut notes) };
                notes.flush();
                assert!(bytes(a) == bytes(b), "title memory, round {round}");
                assert!(bytes(one.data as usize) == bytes(many.data as usize), "the CPU's side, round {round}");
            }
        }
    }
}

/// Address extents of console resource wrappers.
static BUFFERS: std::sync::RwLock<BTreeMap<(u64, usize), u64>> = std::sync::RwLock::new(BTreeMap::new());

fn buffers() -> std::sync::RwLockWriteGuard<'static, BTreeMap<(u64, usize), u64>> {
    let map = BUFFERS.write().unwrap_or_else(|e| e.into_inner());
    BUFFERS_CHANGED.fetch_add(1, Ordering::SeqCst);
    map
}

/// How often [`BUFFERS`] was taken to be changed.
static BUFFERS_CHANGED: AtomicU64 = AtomicU64::new(1);

/// Generation of the registered console resource extents.
pub(crate) fn changes() -> u64 {
    BUFFERS_CHANGED.load(Ordering::SeqCst)
}

fn buffers_read() -> std::sync::RwLockReadGuard<'static, BTreeMap<(u64, usize), u64>> {
    BUFFERS.read().unwrap_or_else(|e| e.into_inner())
}

/// A title buffer exists at `start` (`len` bytes).
pub(crate) fn register(resource: usize, start: u64, len: u64) {
    // Both native graphics allocations and page reservations own their
    // addresses independently of the D3D12.X wrappers placed over them.
    let Some(end) = start.checked_add(len) else { return };
    if crate::pandora_unified::find(start, len).is_some()
        || crate::pandora_pagebuf::reservation(start, end).is_some()
    {
        return;
    }
    buffers().insert((start, resource), end);
}

/// The console wrapper no longer describes this range.
pub(crate) fn unregister(resource: usize, start: u64) {
    buffers().remove(&(start, resource));
}

/// The title buffer holding `address`, as (start, length), without making
/// its copy (which buffer a dropped program's root view names, and what a dispatch's root views touch for `VICTORY_BARRIER_STATS`).
pub(crate) fn extent(address: u64) -> Option<(u64, u64)> {
    buffers()
        .range(..=(address, usize::MAX))
        .rev()
        .take(64)
        .find(|(_, end)| **end > address)
        .map(|(k, &end)| (k.0, end - k.0))
}

/// For the in-place census (`crate::inplace`): the title buffers (start,
/// bytes, false) and the windows outside buffers that have a copy (start,
/// bytes, true).
pub(crate) fn spans() -> Vec<(u64, u64, bool)> {
    let mut spans: Vec<(u64, u64, bool)> = buffers_read().iter().map(|(key, &end)| (key.0, end - key.0, false)).collect();
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    spans.extend(loose.keys().map(|&(start, len)| (start, len, true)));
    spans
}

/// A sized view or root address resolves the allocation that owns it.
pub(crate) fn find(address: u64, len: u64) -> Option<Arc<Shadow>> {
    find_native(address, len)
}

/// A descriptor window can use only a mapped or reserved native owner.
/// Probing this route must not allocate a mirror for a view it will refuse.
pub(crate) fn find_native(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if crate::pandora_tr::overlaps(address, len) {
        return None;
    }
    if let Some(binding) = crate::pandora_unified::find(address, len) {
        return Some(binding);
    }
    let end = address.checked_add(len.max(1))?;
    let reservation = crate::pandora_pagebuf::reservation(address, end)?;
    loose(address, end, len <= 1, reservation)
}

pub(crate) fn find_any(address: u64, len: u64) -> Option<Arc<Shadow>> {
    find_native(address, len)
}

/// An existing native owner, without creating a new page-pool view.
pub(crate) fn peek(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if crate::pandora_tr::overlaps(address, len) {
        return None;
    }
    if let Some(binding) = crate::pandora_unified::find(address, len) {
        return Some(binding);
    }
    if crate::pandora_unified::overlaps(address as usize, len as usize) {
        return None;
    }
    let end = address.checked_add(len.max(1))?;
    if crate::pandora_pagebuf::reservation(address, end).is_some() {
        let owner = peek_read_window(address, len.max(1))?;
        owner.pool.as_ref()?.require(address - owner.start, end - owner.start);
        return Some(owner);
    }
    None
}

/// An existing host read window for immutable engine geometry. Root
/// views and sized descriptors can publish these without registering
/// a title buffer object. Looking one up does not allocate another copy.
pub(crate) fn peek_read_window(address: u64, len: u64) -> Option<Arc<Shadow>> {
    if crate::pandora_tr::overlaps(address, len) {
        return None;
    }
    let end = address.checked_add(len)?;
    let lowest = address.saturating_sub(WINDOW + reach());
    {
        let windows = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        let candidates = windows.range((lowest, 0)..=(address, u64::MAX)).map(|(&key, _)| key);
        if let Some(key) = holder(candidates, address, end) {
            return windows.get(&key).cloned();
        }
    }
    None
}

/// All live host copies (title buffer shadows and loose windows) whose title
/// address range overlaps `[address, address + len)`.
pub(crate) fn peek_overlapping(address: u64, len: u64) -> Vec<Arc<Shadow>> {
    let Some(end) = address.checked_add(len.max(1)) else {
        return Vec::new();
    };
    let mut out = crate::pandora_unified::bindings_overlapping(address, end);
    {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        for (_, shadow) in map.range((address, 0)..(end, 0)) {
            out.push(shadow.clone());
        }
        for (&(start, bytes), shadow) in map.range(..(address, 0)).rev().take(32) {
            if start.saturating_add(bytes) > address {
                out.push(shadow.clone());
            }
        }
    }
    out
}

/// Titles also use memory outside any buffer object as GPU memory (
/// the title's interface vertices, from its own allocator). Such memory
/// gets copies of the aligned windows it touches.
/// A window nothing names any more is let go ([`let_go_idle`]).
/// shortcut: a window is 4 MiB however little of it is read (the memory
/// line says how much was ever asked for, and how much was ever copied);
/// [`window`] cuts the windows of asks that give a length on a finer grid.
const WINDOW: u64 = 4 << 20;

/// The grid the windows of asks with a length are cut on, in bytes: 4 MiB
/// unless `VICTORY_WINDOW_KB` names a smaller power of two (64 at least).
/// A window is the PC's memory, all of it, however little of it is read:
/// 803 windows held 3.3 GB in run 60's gameplay, and all that was ever
/// asked for in them lay within 1.6 GB. On a grid of 1 MiB or 256 KiB a
/// window ends nearer to what is read. An ask without a length keeps the
/// 4 MiB grid whatever is set: a root view reads from its address to its
/// window's end ([`reach`] past the cell), and mesh streams bound that way reach megabytes.
/// shortcut: the default stays 4 MiB until a run with the memory line's
/// window counts has shown what the finer grids give; the same memory
/// asked for with different ranges then lies in more than one window.
fn window() -> u64 {
    static GRID: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *GRID.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        grid(kb)
    })
}

/// The window grid in bytes for a setting in KiB: a power of two from
/// 64 KiB to 4 MiB, 4 MiB for anything else.
fn grid(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb.is_power_of_two() && (64..=4096).contains(&kb) => kb << 10,
        _ => WINDOW,
    }
}

/// What an ask without a length can read past the end of its 4 MiB cell,
/// in bytes: 2 MiB unless `VICTORY_WINDOW_REACH_KB` says otherwise (a
/// multiple of 64, 4096 at the most; 0: nothing, as before).
/// A root view has no length: the console reads from its address as far as
/// the program goes. The title binds each mesh's vertex block that way, and
/// the block's streams lie megabytes apart (positions, then normals, texture
/// coordinates, part numbers). A window that ended with the cell cut off
/// every block that began near the cell's end: what lay past it read zeros,
/// so a vehicle's body came out with triangles drawn to its origin and no
/// normals or texture coordinates. (One captured frame: 3,613 such views, 4
/// with a stream that began past its window; a van's block of 1.1 MB began
/// 128 KiB below the line.)
/// shortcut: a block longer than this that begins nearer than its length to
/// the line is still cut off; the longest stream offset seen is 2.4 MB. The
/// whole next cell would hold them all and makes every such window 8 MiB.
fn reach() -> u64 {
    static REACH: std::sync::OnceLock<u64> = std::sync::OnceLock::new();
    *REACH.get_or_init(|| {
        let kb = std::env::var("VICTORY_WINDOW_REACH_KB").ok().and_then(|v| v.trim().parse::<u64>().ok());
        reach_of(kb)
    })
}

/// The reach in bytes for a setting in KiB: a multiple of 64 KiB up to
/// 4 MiB, 2 MiB for anything else.
fn reach_of(kb: Option<u64>) -> u64 {
    match kb {
        Some(kb) if kb % 64 == 0 && kb <= 4096 => kb << 10,
        _ => 2 << 20,
    }
}

/// The window (start, bytes) of an ask without a length at `address`: its
/// 4 MiB cell and `reach` bytes of the next ([`reach`]).
fn unsized_window(address: u64, reach: u64) -> (u64, u64) {
    (address & !(WINDOW - 1), WINDOW + reach)
}

/// The window an ask names. An ask without a length names its cell's long
/// window ([`unsized_window`]); so does an ask with a length whose window on
/// `grid` is that very cell, so that a cell's memory is held once whoever
/// asks (two windows of one cell are two copies of its memory). Other asks
/// with a length (cut finer than a cell, or over more than one) name the
/// window they did.
fn named_window(address: u64, end: u64, unsized_ask: bool, grid: u64, reach: u64) -> (u64, u64) {
    let long = unsized_window(address, reach);
    if unsized_ask {
        return long;
    }
    let sized = window_of(address, end, grid);
    if sized == (long.0, WINDOW) { long } else { sized }
}

/// Limit padding to the reservation that owns the actual view. In N269 the
/// last cell of the streamed graphics window gained 2 MiB of the next heap,
/// so the whole window missed the page pool and was read from the CPU each
/// frame. The reservation comes from the actual ask, including its length
/// when known. A view explicitly crossing the boundary still needs all its bytes.
fn bounded_window(window: (u64, u64), reservation: Option<(u64, u64)>) -> (u64, u64) {
    let (start, len) = window;
    let Some((base, limit)) = reservation else { return window };
    let from = start.max(base);
    (from, (start + len).min(limit) - from)
}

/// The part (start, bytes) of `[address, address + len)` that lies in
/// `[start, start + bytes)`, if any does.
fn overlap(address: u64, len: u64, start: u64, bytes: u64) -> Option<(u64, u64)> {
    let from = address.max(start);
    let to = (address + len).min(start + bytes);
    (from < to).then(|| (from, to - from))
}

/// The window (start, bytes) of title memory for an ask of `[address,
/// end)` on a grid of `grid` bytes.
fn window_of(address: u64, end: u64, grid: u64) -> (u64, u64) {
    let start = address & !(grid - 1);
    (start, end.next_multiple_of(grid) - start)
}

/// Of `windows` (start, bytes), the one an ask of `[address, end)` that
/// may take any window takes ([`find_any`]): the longest that holds the
/// whole range.
fn holder(windows: impl Iterator<Item = (u64, u64)>, address: u64, end: u64) -> Option<(u64, u64)> {
    windows
        .filter(|&(start, bytes)| start <= address && start + bytes >= end)
        .max_by_key(|&(start, bytes)| (bytes, std::cmp::Reverse(start)))
}

#[cfg(feature = "diagnostics")]
pub(crate) fn window_cover() -> u64 {
    let loose = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    cover(loose.keys().copied())
}

/// The bytes `windows` (start, bytes; in order of start) lie over, each
/// byte once.
#[cfg_attr(not(any(test, feature = "diagnostics")), allow(dead_code))]
fn cover(windows: impl Iterator<Item = (u64, u64)>) -> u64 {
    let (mut covered, mut reached) = (0, 0);
    for (start, bytes) in windows {
        let end = start + bytes;
        if end > reached {
            covered += end - start.max(reached);
            reached = end;
        }
    }
    covered
}

/// Whether `[address, address + len)` lies in one title buffer.
pub(crate) fn in_buffer(address: u64, len: u64) -> Option<(u64, u64)> {
    if let Some(binding) = crate::pandora_unified::find(address, len) {
        let (cpu, len) = binding.span();
        return Some((if address >= cpu && address - cpu < len { cpu } else { binding.title_gpu_base() }, len));
    }
    let end = address.checked_add(len)?;
    let map = buffers_read();
    let found = map.range(..=(address, usize::MAX)).rev().take(64).find(|(_, limit)| **limit >= end);
    found.map(|(k, &limit)| (k.0, limit - k.0))
}

/// Copies of title memory outside buffers, by (start, length).
static LOOSE: std::sync::RwLock<BTreeMap<(u64, u64), Arc<Shadow>>> = std::sync::RwLock::new(BTreeMap::new());

fn loose(address: u64, end: u64, unsized_ask: bool, reservation: (u64, u64)) -> Option<Arc<Shadow>> {
    let named = named_window(address, end, unsized_ask, window(), reach());
    let (start, len) = bounded_window(named, Some(reservation));
    let note = |owner: &Shadow| {
        if let Some(window) = &owner.pool {
            if unsized_ask {
                window.require(0, owner.len);
            } else {
                window.require(address - owner.start, end - owner.start);
            }
        }
        let now = crate::host::moment();
        let was = owner.used.load(Ordering::Relaxed);
        if was != now {
            owner.used.store(now, Ordering::Relaxed);
            if was >> 32 != now >> 32 {
                owner.frames.fetch_add(1, Ordering::Relaxed);
            }
        }
        if owner.asked[0].load(Ordering::Relaxed) > address {
            owner.asked[0].fetch_min(address, Ordering::Relaxed);
        }
        if owner.asked[1].load(Ordering::Relaxed) < end {
            owner.asked[1].fetch_max(end, Ordering::Relaxed);
        }
        if unsized_ask {
            owner.unsized_asks.fetch_add(1, Ordering::Relaxed);
        }
    };
    {
        let map = LOOSE.read().unwrap_or_else(|e| e.into_inner());
        if let Some(owner) = map.get(&(start, len)) {
            note(owner);
            return Some(owner.clone());
        }
    }
    let mut map = LOOSE.write().unwrap_or_else(|e| e.into_inner());
    if let Some(owner) = map.get(&(start, len)) {
        note(owner);
        return Some(owner.clone());
    }
    let (buffer, window) = crate::pandora_pagebuf::window(start, len)?;
    let owner = Arc::new(Shadow::pool(buffer, start, len, window));
    note(&owner);
    map.insert((start, len), owner.clone());
    Some(owner)
}

/// Bytes a page-pool view and a mapped allocation would both cover.
pub(crate) fn unified_shadow_bytes() -> u64 {
    if !crate::pandora_unified::active() {
        return 0;
    }
    let overlaps = |s: &Arc<Shadow>| {
        crate::pandora_unified::overlap_bytes(s.start as usize, s.len as usize)
    };
    LOOSE.read().unwrap_or_else(|e| e.into_inner()).values().map(overlaps).sum()
}

#[cfg(test)]
mod write_combined_tests {
    use super::{is_write_combined, title_memory_write_combined, wc_bar_allowed, write_combined_freed};

    #[test]
    fn bar_obeys_write_back_policy_unless_legacy_mode_is_selected() {
        let min = 1 << 20;
        assert!(!wc_bar_allowed(None, Some(min), min));
        assert!(!wc_bar_allowed(Some("0"), Some(min), min));
        assert!(!wc_bar_allowed(Some("1"), None, min));
        assert!(!wc_bar_allowed(Some("1"), Some(min), min - 1));
        assert!(wc_bar_allowed(Some("1"), Some(min), min));
        assert!(wc_bar_allowed(Some("1"), Some(0), 4));
        assert!(wc_bar_allowed(Some("2"), None, 4));
        assert!(wc_bar_allowed(Some("2"), Some(min), 4));
    }

    /// A copy counts as write-combined only inside one such region, and not
    /// after the region is let go (part of it or the whole allocation).
    #[test]
    fn write_combined_regions() {
        // Addresses of their own: other tests share the registry.
        let base = 0x7f00_0000_0000usize;
        title_memory_write_combined(base, 0x100_0000);
        assert!(is_write_combined(base as u64, 0x1000));
        assert!(is_write_combined(base as u64 + 0xff_f000, 0x1000));
        assert!(
            !is_write_combined(base as u64 + 0xff_f000, 0x2000),
            "past its end"
        );
        assert!(
            !is_write_combined(base as u64 - 0x1000, 0x2000),
            "before its start"
        );
        write_combined_freed(base + 0x10_0000, 0x1000);
        assert!(
            !is_write_combined(base as u64, 0x1000),
            "part of it decommitted"
        );
        let other = base + 0x1000_0000;
        title_memory_write_combined(other, 0x10_0000);
        write_combined_freed(other, 0);
        assert!(
            !is_write_combined(other as u64, 0x1000),
            "the allocation released"
        );
    }
}

#[cfg(test)]
mod gpu_readonly_tests {
    use super::{
        gpu_readonly_freed, overlaps_gpu_readonly, title_memory_gpu_readonly, title_memory_gpu_writable,
        writable_subranges,
    };

    /// Simulates a single placed buffer spanning a GPU-read-only CPU constant
    /// ring followed by GPU-read-write pools: subtracting GPU-read-only pages
    /// keeps only the writable suffix.
    #[test]
    fn clips_gpu_readonly_prefix_and_keeps_writable_suffix() {
        let base = 0x7e10_0000_0000usize;
        let ro_len = 0x0100_0000usize; // 16 MiB GPU-read-only constant ring
        let rw_len = 0x09e0_0000usize; // ~158 MiB GPU-writable pools
        let total = (ro_len + rw_len) as u64;

        title_memory_gpu_readonly(base, ro_len);
        title_memory_gpu_writable(base + ro_len, rw_len);

        assert_eq!(
            writable_subranges(base as u64, total),
            Some(vec![((base + ro_len) as u64, base as u64 + total)])
        );
        assert!(overlaps_gpu_readonly(base as u64, 0x1000));
        assert!(overlaps_gpu_readonly((base + ro_len - 0x1000) as u64, 0x2000));
        assert!(!overlaps_gpu_readonly((base + ro_len) as u64, 0x1000));
        assert_eq!(writable_subranges((base + ro_len) as u64, rw_len as u64), None);

        gpu_readonly_freed(base, ro_len + rw_len);
        assert_eq!(writable_subranges(base as u64, total), None);
    }

    /// Middle holes split into two writable ranges, wholly read-only ranges
    /// return an empty list, and disjoint ranges take the fast `None` path.
    #[test]
    fn splits_middle_hole_suffix_and_whole_ro() {
        let base = 0x7e20_0000_0000usize;
        title_memory_gpu_readonly(base + 0x2_0000, 0x3_0000);

        // Wholly inside RO.
        assert_eq!(writable_subranges((base + 0x2_0000) as u64, 0x3_0000), Some(vec![]));
        assert_eq!(writable_subranges((base + 0x3_0000) as u64, 0x1_0000), Some(vec![]));

        // Middle RO hole splits into two writable halves.
        assert_eq!(
            writable_subranges(base as u64, 0x8_0000),
            Some(vec![
                (base as u64, (base + 0x2_0000) as u64),
                ((base + 0x5_0000) as u64, (base + 0x8_0000) as u64),
            ])
        );

        // Suffix RO leaves prefix only.
        assert_eq!(
            writable_subranges(base as u64, 0x4_0000),
            Some(vec![(base as u64, (base + 0x2_0000) as u64)])
        );

        // Disjoint ranges before and after take the fast None path.
        assert_eq!(writable_subranges(base as u64, 0x2_0000), None);
        assert_eq!(writable_subranges((base + 0x5_0000) as u64, 0x3_0000), None);

        gpu_readonly_freed(base + 0x2_0000, 0);
        assert!(!overlaps_gpu_readonly((base + 0x2_0000) as u64, 0x3_0000));
    }

    /// Adjacent/overlapping read-only intervals merge, and marking a sub-range
    /// writable splits or clears them cleanly.
    #[test]
    fn merges_and_splits_gpu_readonly_intervals() {
        let base = 0x7e30_0000_0000usize;
        title_memory_gpu_readonly(base, 0x2_0000);
        title_memory_gpu_readonly(base + 0x2_0000, 0x2_0000); // adjacent
        title_memory_gpu_readonly(base + 0x3_0000, 0x3_0000); // overlapping -> [0..0x6_0000)

        assert_eq!(writable_subranges(base as u64, 0x6_0000), Some(vec![]));

        // Carve out [0x2_0000..0x4_0000) as writable.
        title_memory_gpu_writable(base + 0x2_0000, 0x2_0000);
        assert_eq!(
            writable_subranges(base as u64, 0x6_0000),
            Some(vec![((base + 0x2_0000) as u64, (base + 0x4_0000) as u64)])
        );
        assert!(overlaps_gpu_readonly(base as u64, 0x1_0000));
        assert!(!overlaps_gpu_readonly((base + 0x2_0000) as u64, 0x2_0000));
        assert!(overlaps_gpu_readonly((base + 0x5_0000) as u64, 0x1_0000));

        // Clean up both halves.
        gpu_readonly_freed(base, 0x6_0000);
        assert!(!overlaps_gpu_readonly(base as u64, 0x6_0000));
    }

    /// A zero-length `MEM_RELEASE` at a reservation's base (`title_memory_freed(base, 0)`)
    /// resolves the live allocation extent via `VirtualQuery` and clears GPU-read-only
    /// sub-ranges inside the reservation (both interior sub-ranges and split tails),
    /// without disturbing a separate reservation.
    #[test]
    fn zero_length_release_clears_readonly_range_inside_reservation() {
        use windows_sys::Win32::System::Memory::{
            MEM_COMMIT, MEM_RELEASE, MEM_RESERVE, PAGE_NOACCESS, PAGE_READWRITE, VirtualAlloc, VirtualFree,
        };
        let total = 0x4_0000usize;
        // SAFETY: reserving and committing private test pages, freed before return.
        let base_ptr = unsafe { VirtualAlloc(std::ptr::null(), total, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!base_ptr.is_null());
        let base = base_ptr as usize;
        // Commit an interior region so the reservation spans multiple VAD sub-regions.
        let inner = base + 0x1_0000;
        let committed = unsafe { VirtualAlloc(inner as *const _, 0x1_0000, MEM_COMMIT, PAGE_READWRITE) };
        assert!(!committed.is_null());

        let other_ptr = unsafe { VirtualAlloc(std::ptr::null(), 0x2_0000, MEM_RESERVE, PAGE_NOACCESS) };
        assert!(!other_ptr.is_null());
        let other = other_ptr as usize;

        // Interior RO sub-range + split tail inside `base`, plus an unrelated reservation `other`.
        title_memory_gpu_readonly(inner, 0x3_0000);
        title_memory_gpu_writable(base + 0x2_0000, 0x1_0000); // leaves [inner..+64K) and [base+0x3_0000..+64K)
        title_memory_gpu_readonly(other, 0x1_0000);

        assert_eq!(writable_subranges(inner as u64, 0x1_0000), Some(vec![]));
        assert_eq!(writable_subranges((base + 0x3_0000) as u64, 0x1_0000), Some(vec![]));
        assert_eq!(writable_subranges(other as u64, 0x1_0000), Some(vec![]));

        // Release `base` with len == 0 (before VirtualFree, as `title_virtual_free` does).
        crate::watch::title_memory_freed(base, 0);
        // SAFETY: releasing our test reservation.
        assert_ne!(unsafe { VirtualFree(base_ptr, 0, MEM_RELEASE) }, 0);

        assert_eq!(
            writable_subranges(inner as u64, 0x1_0000),
            None,
            "interior RO range must be cleared on zero-length release"
        );
        assert_eq!(
            writable_subranges((base + 0x3_0000) as u64, 0x1_0000),
            None,
            "split RO tail inside reservation must be cleared on zero-length release"
        );
        assert_eq!(
            writable_subranges(other as u64, 0x1_0000),
            Some(vec![]),
            "unrelated reservation must remain tracked"
        );

        crate::watch::title_memory_freed(other, 0);
        // SAFETY: releasing our second test reservation.
        assert_ne!(unsafe { VirtualFree(other_ptr, 0, MEM_RELEASE) }, 0);
        assert_eq!(writable_subranges(other as u64, 0x1_0000), None);
    }
}

#[cfg(test)]
mod window_tests {
    use super::{
        WINDOW, bounded_window, cover, default_card_limits_mb, grid, holder, named_window, overlap,
        reach_of, resolve_card_limits, unsized_window,
        window_of,
    };
    use std::collections::BTreeMap;
    use std::sync::{Arc, Weak};

    #[test]
    fn overlap_is_the_part_both_ranges_have() {
        // Against [0x1000, 0x3000).
        let part = |address, len| overlap(address, len, 0x1000, 0x2000);
        assert_eq!(part(0x1800, 0x800), Some((0x1800, 0x800)), "inside");
        assert_eq!(part(0x800, 0x1000), Some((0x1000, 0x800)), "across its start");
        assert_eq!(part(0x2800, 0x1000), Some((0x2800, 0x800)), "across its end");
        assert_eq!(part(0x5000, 0x1000), None, "apart");
        assert_eq!(part(0, 0x800), None, "apart, below");
        assert_eq!(part(0, 0x1000), None, "touching its start");
        assert_eq!(part(0x3000, 0x1000), None, "touching its end");
    }

    #[test]
    fn card_limits_scale_with_local_vram_budget() {
        const GIB: u64 = 1 << 30;
        const MIB: u64 = 1 << 20;

        // Unknown (WARP / query failure): the old baseline. <= 12 GiB: 18% of
        // the budget, 512 to 2048 MiB, from half a MiB up (0: the floor, #641).
        assert_eq!(default_card_limits_mb(None), (16, 512));
        assert_eq!(default_card_limits_mb(Some(2 * GIB)), (0, 512));
        assert_eq!(default_card_limits_mb(Some(8 * GIB)), (0, 1474));
        assert_eq!(default_card_limits_mb(Some(11229 * MIB)), (0, 2021));
        assert_eq!(default_card_limits_mb(Some(12 * GIB)), (0, 2048));

        // 16 GB tier (> 12 GiB, < 20 GiB), including WDDM budgets around 13.5–15 GiB.
        assert_eq!(default_card_limits_mb(Some(13 * GIB)), (1, 2048));
        assert_eq!(default_card_limits_mb(Some(14 * GIB)), (1, 2048));
        assert_eq!(default_card_limits_mb(Some(15 * GIB)), (1, 2048));
        assert_eq!(default_card_limits_mb(Some(16 * GIB)), (1, 2048));

        // 24–32+ GB tier (>= 20 GiB): 1 MiB min, 25% of budget capped at 8192 MiB.
        assert_eq!(default_card_limits_mb(Some(20 * GIB)), (1, 5120));
        assert_eq!(default_card_limits_mb(Some(24 * GIB)), (1, 6144));
        assert_eq!(default_card_limits_mb(Some(32 * GIB)), (1, 8192));
        assert_eq!(default_card_limits_mb(Some(48 * GIB)), (1, 8192));

        // Explicit env overrides always win, clamp min to >= half a MiB (#641), and saturate on overflow.
        assert_eq!(resolve_card_limits(Some(32 * GIB), Some(8), Some(4096)), (8 * MIB, 4096 * MIB));
        assert_eq!(resolve_card_limits(Some(12 * GIB), Some(0), Some(1024)), (512 << 10, 1024 * MIB));
        assert_eq!(resolve_card_limits(None, Some(u64::MAX), Some(u64::MAX)), (u64::MAX, u64::MAX));
        assert_eq!(resolve_card_limits(None, None, None), (16 * MIB, 512 * MIB));
    }

    /// An ask that may take any window takes the longest that holds all of
    /// it, and none that holds only a part.
    #[test]
    fn an_ask_takes_the_longest_window_that_holds_it() {
        let cell = 0xd_1200_0000u64;
        let (ask, end) = (cell + 0x9_0000, cell + 0xb_0000);
        assert_eq!(holder([].into_iter(), ask, end), None);
        let there = [
            (cell, 0x4_0000),            // ends below the ask
            (cell + 0x8_0000, 0x2_0000), // holds its first half only
            (cell + 0x8_0000, 0x4_0000), // holds it
            (cell + 0x4_0000, 0x10_0000), // holds it, longer
            (cell + 0xa_0000, 0x40_0000), // begins above it
        ];
        assert_eq!(holder(there.into_iter(), ask, end), Some((cell + 0x4_0000, 0x10_0000)));
        // Of two as long, the one that begins lower.
        let two = [(cell + 0x8_0000, 0x8_0000), (cell + 0x4_0000, 0x8_0000)];
        assert_eq!(holder(two.into_iter(), ask, end), Some((cell + 0x4_0000, 0x8_0000)));
    }

    /// What windows lie over counts each byte once.
    #[test]
    fn overlapping_windows_cover_their_memory_once() {
        assert_eq!(cover([].into_iter()), 0);
        let apart = [(0x10_0000u64, 0x4_0000u64), (0x20_0000, 0x4_0000)];
        assert_eq!(cover(apart.into_iter()), 0x8_0000);
        // One inside another, one overlapping its end, one touching.
        let over = [
            (0x10_0000u64, 0x10_0000u64),
            (0x14_0000, 0x4_0000),
            (0x1c_0000, 0x8_0000),
            (0x24_0000, 0x4_0000),
        ];
        assert_eq!(cover(over.into_iter()), 0x18_0000);
    }

    /// An ask without a length reads past the end of its 4 MiB cell: a mesh's
    /// vertex block that begins 128 KiB below the line and is 1.1 MB long
    /// (a van's, in a captured frame) lies whole in its window.
    #[test]
    fn an_unsized_ask_reads_past_its_cells_end() {
        let cell = 0xc_9a80_0000u64;
        let (ask, block) = (cell + 0x3e_0040, 1_155_028u64);
        // As it was: the window ends with the cell, 131,008 bytes on.
        let (start, bytes) = unsized_window(ask, 0);
        assert_eq!((start, bytes), (cell, WINDOW));
        assert_eq!(start + bytes - ask, 131_008);
        assert!(start + bytes < ask + block);
        // With the default reach the block is whole, and so is one of the
        // reach's length that begins on the cell's last byte.
        let reach = reach_of(None);
        assert_eq!(reach, 2 << 20);
        let (start, bytes) = unsized_window(ask, reach);
        assert_eq!((start, bytes), (cell, WINDOW + reach));
        assert!(start + bytes >= ask + block);
        let last = cell + WINDOW - 1;
        let (start, bytes) = unsized_window(last, reach);
        assert!(start == cell && start + bytes >= last + reach);
        // Every ask of a cell names the same window.
        assert_eq!(unsized_window(cell, reach), unsized_window(last, reach));
        // An ask with a length inside the cell names the same window, on
        // the 4 MiB grid: the cell's memory is held once. One cut finer, or
        // over two cells, names the window it did.
        let long = unsized_window(ask, reach);
        assert_eq!(named_window(ask, ask + 1, true, WINDOW, reach), long);
        assert_eq!(named_window(cell + 0x1000, cell + 0x9000, false, WINDOW, reach), long);
        assert_eq!(named_window(cell + 0x1000, cell + 0x9000, false, 64 << 10, reach), (cell, 0x1_0000));
        assert_eq!(named_window(last, last + 0x1000, false, WINDOW, reach), (cell, 2 * WINDOW));
        assert_eq!(named_window(cell + 0x1000, cell + 0x9000, false, WINDOW, 0), (cell, WINDOW));
        // The setting: multiples of 64 KiB up to 4 MiB, 0 for none.
        assert_eq!(reach_of(Some(0)), 0);
        assert_eq!(reach_of(Some(1024)), 1 << 20);
        assert_eq!(reach_of(Some(4096)), 4 << 20);
        for bad in [1, 100, 8192] {
            assert_eq!(reach_of(Some(bad)), 2 << 20, "{bad}");
        }
    }

    #[test]
    fn speculative_window_reach_stops_at_the_page_reservation() {
        let reservation = (WINDOW, 3 * WINDOW);
        let cell = reservation.1 - WINDOW;
        let address = cell + 0x1000;
        let reach = reach_of(None);
        for (len, unsized_ask) in [(1, true), (0x100, false)] {
            let named = named_window(address, address + len, unsized_ask, WINDOW, reach);
            assert_eq!(named, (cell, WINDOW + reach));
            assert_eq!(bounded_window(named, Some(reservation)), (cell, WINDOW));
        }
        let spanning = named_window(address, reservation.1 + 1, false, WINDOW, reach);
        assert_eq!(bounded_window(spanning, None), (cell, 2 * WINDOW));

        let first = reservation.0 + (64 << 10);
        let named = named_window(first, first + 1, true, WINDOW, reach);
        assert_eq!(bounded_window(named, Some((first, reservation.1))), (first, WINDOW + reach - (64 << 10)));
    }

    /// The setting takes powers of two from 64 KiB to 4 MiB; anything else
    /// leaves the grid as it was.
    #[test]
    fn the_grid_is_a_power_of_two_or_the_default() {
        assert_eq!(grid(None), WINDOW);
        assert_eq!(grid(Some(4096)), WINDOW);
        assert_eq!(grid(Some(1024)), 1 << 20);
        assert_eq!(grid(Some(256)), 256 << 10);
        assert_eq!(grid(Some(64)), 64 << 10);
        for bad in [0, 32, 100, 1000, 8192] {
            assert_eq!(grid(Some(bad)), WINDOW, "{bad}");
        }
    }

    /// A window holds its ask and is cut on the grid; on the default grid
    /// it is the window there always was.
    #[test]
    fn windows_hold_their_ask_on_the_grid() {
        let (address, end) = (0xd_1234_5678u64, 0xd_1234_5678u64 + 0x9000);
        assert_eq!(window_of(address, end, WINDOW), (0xd_1200_0000, 4 << 20));
        assert_eq!(window_of(address, end, 1 << 20), (0xd_1230_0000, 1 << 20));
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 256 << 10));
        // An ask across a grid line takes both cells.
        let end = address + 0x4_0000;
        assert_eq!(window_of(address, end, 256 << 10), (0xd_1234_0000, 512 << 10));
        for g in [64u64 << 10, 256 << 10, 1 << 20, WINDOW] {
            let (start, len) = window_of(address, end, g);
            assert!(start <= address && start + len >= end);
            assert!(start % g == 0 && len % g == 0);
        }
    }
}

/// For device-removed reports: the copy of title memory whose host range
/// starts closest below host GPU address `va`, and where `va` is in it.
pub(crate) fn near(va: u64) -> String {
    let all: Vec<_> = LOOSE.read().unwrap_or_else(|e| e.into_inner())
        .values().map(|s| (s.gpu, s.start, s.len)).collect();
    let below = all.iter().filter(|c| c.0 <= va).max();
    let above = all.iter().filter(|c| c.0 > va).min();
    let mut text = match below {
        Some(&(gpu, start, len)) => format!(
            "; the nearest title memory copy below it: {start:#x}+{len:#x} at host {gpu:#x}, offset {:#x}",
            va - gpu
        ),
        None => "; no title memory copy below it".into(),
    };
    if let Some(&(gpu, start, len)) = above {
        text.push_str(&format!(
            "; the nearest above: {start:#x}+{len:#x} at host {gpu:#x} ({} copies in all)",
            all.len()
        ));
    }
    text
}

#[cfg(test)]
mod wide_chunk_tests {
    use super::{claim, shares, wide_each_from};
    use std::sync::Arc;
    use std::sync::atomic::{AtomicU32, AtomicUsize, Ordering};

    /// The long pieces go one at a time, the others by the chunk, each
    /// number once.
    #[test]
    fn numbers_are_claimed_once_each_the_single_ones_first() {
        let next = AtomicUsize::new(0);
        let mut got = Vec::new();
        while let Some(range) = claim(&next, 23, 3, 8) {
            got.push(range);
        }
        assert_eq!(got, [(0, 1), (1, 2), (2, 3), (3, 11), (11, 19), (19, 23)]);
        assert_eq!(shares(23, 3, 8), 6);
        // More single ones named than there are numbers.
        assert_eq!(shares(2, 5, 8), 2);
        assert_eq!(shares(0, 0, 8), 0);
        assert_eq!(shares(7, 0, 8), 1);
        assert!(claim(&AtomicUsize::new(0), 0, 0, 8).is_none());
        assert_eq!(claim(&AtomicUsize::new(0), 2, 5, 8), Some((0, 1)));
    }

    /// Every number is worked once, whatever the chunk and however few.
    #[test]
    fn every_number_is_worked_once_whatever_the_chunk() {
        for (n, single, chunk) in [(0, 0, 8), (1, 0, 8), (7, 0, 8), (100, 0, 8), (1000, 3, 16), (300, 300, 4), (257, 1, 1), (9, 2, 256)] {
            let worked: Arc<Vec<AtomicU32>> = Arc::new((0..n).map(|_| AtomicU32::new(0)).collect());
            let counted = worked.clone();
            wide_each_from(n, single, chunk, move |i| {
                counted[i].fetch_add(1, Ordering::Relaxed);
            });
            assert!(worked.iter().all(|w| w.load(Ordering::Relaxed) == 1), "n {n}, single {single}, chunk {chunk}");
        }
    }
}

#[cfg(test)]
mod arena_card_tests {
    use super::take_under;
    use std::sync::atomic::{AtomicU64, Ordering};

    /// Arenas are counted in a counter of their own: they take none of the windows' room, and
    /// what is over their most leaves their count as it was.
    #[test]
    fn arenas_do_not_use_the_windows_room() {
        let windows = AtomicU64::new(0);
        let arenas = AtomicU64::new(0);
        assert!(take_under(&arenas, 3 << 30, 4 << 30));
        assert_eq!(windows.load(Ordering::Relaxed), 0);
        assert!(take_under(&windows, 1 << 30, 1 << 30), "the windows' 1024 MB is whole");
        assert!(!take_under(&arenas, 2 << 30, 4 << 30));
        assert_eq!(arenas.load(Ordering::Relaxed), 3 << 30);
        assert!(take_under(&arenas, 1 << 30, 4 << 30), "exactly the most fits");
        assert!(!take_under(&windows, 1, 1 << 30));
    }
}

#[cfg(test)]
mod file_backing_tests;
