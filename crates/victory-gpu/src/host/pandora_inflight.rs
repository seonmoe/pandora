//! Diagnostics: bytes of the native shared span that the title rewrote
//! while work on the card that reads them was still in flight.
//!
//! On the old way a submission's lists got the title's shared buffer as it
//! was when the submission was sent (`Shadow::refresh` became a copy at
//! submission, applied on the card in the order of the submissions). With
//! the span in a mapped heap (`crate::pandora_shared_native`) the card reads the
//! bytes when it runs the lists, and sees every store the title's CPU makes
//! until then. In the role-based layout this applies to the ring only.
//! Its chunk retirement is resolved on the card's timeline (`pandora_gpudone`).
//! The mutable spans are ordered uploads from separate title RAM.
//!
//! The meter takes the ranges those same calls name (a resident copy's
//! refresh, a buffer view and a constant view read in place) when their
//! packet is published, where the old way copied them. A thread of its own
//! hashes the head of each within a few milliseconds and again every few
//! milliseconds until the host fence passes the packet (the submitting
//! thread only hands the ranges over: its time is the thing measured). A
//! range that changed in a look after which the packet was still not
//! complete was rewritten under work in flight. Ranges shaders were declared
//! to write are left out, and indirect arguments are counted apart: the card
//! changes those itself. A change seen in the look during which the packet
//! completed is counted apart too (the title may write behind a completed
//! fence).
//!
//! What it cannot see: ranges only shaders name (descriptors resolved on
//! the card, `crate::pandora_gpu_desc`), what lies past a range's head, rewrites in
//! the milliseconds before the first look, ranges past the most kept of a
//! packet, and rewrites that put the same bytes back. So it counts too
//! little; and it counts a store by a shader that no call declared as a
//! rewrite.

use super::*;
use std::collections::VecDeque;
use std::sync::atomic::AtomicU64;

/// A range read by a packet: its address, bytes, the hash of its head at
/// the first look (later: at the last look that judged it), and the call
/// that named it ([`LEFT_OUT`] once shaders were declared to write it).
type Range = (u64, u32, u64, u8);

/// What named a range (the lowest of a range's kinds is kept). Indirect
/// arguments are told apart: the title's own passes write most of those on
/// the card, in the packet that reads them, declared or not.
pub(crate) const INDIRECT: u8 = 0;
pub(crate) const VERTICES: u8 = 1;
pub(crate) const VIEW: u8 = 2;
pub(crate) const CONSTANTS: u8 = 3;
pub(crate) const REFRESH: u8 = 4;
/// Shaders were declared to write the range while its packet was watched.
const LEFT_OUT: u8 = u8::MAX;
const KINDS: [&str; 5] =
    ["indirect arguments", "vertices or indices", "a buffer view", "a constant view", "another refresh of the copy"];

struct Packet {
    /// The host fence value behind the packet.
    target: u64,
    sent: Instant,
    /// The title's presents when it was published.
    frame: u64,
    /// Not looked at yet: its ranges have no hash.
    unseen: bool,
    ranges: Vec<Range>,
}

static PENDING: Mutex<VecDeque<Packet>> = Mutex::new(VecDeque::new());
/// The native shared span: its start and its end (0: none).
static SPAN: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];

const PAGE: u64 = 4 << 10;
/// Per page of the span: when shaders were last declared to write it, in
/// sixteenths of a second since the start, plus one (0: never).
static WRITTEN: OnceLock<Box<[AtomicU32]>> = OnceLock::new();
/// A range shaders were declared to write this long ago or less is left out.
const WRITTEN_MS: u64 = 500;

/// The most of a range that is hashed: its head (a constant view, a record
/// or a descriptor whole; of vertices a sample).
const HEAD: usize = 256;
/// The most ranges of a packet that are kept (spread over its addresses).
const RANGES_MOST: usize = 1024;
/// The pause between two looks at the packets in flight.
const PASS: Duration = Duration::from_millis(3);

const MIB: u64 = 1 << 20;
/// The title's spans from the reservation's end back (`victory_hle`'s
/// `xmem::shared`): the cached arena, the write-combined arena, the ring,
/// the persistent tables, the view pool; where each begins, from the end.
const ROLES: [(&str, u64); 5] = [
    ("cached arena (100 MiB)", 100 * MIB),
    ("write-combined arena (47 MiB)", 147 * MIB),
    ("ring (27 MiB)", 174 * MIB),
    ("persistent tables (1 MiB)", 175 * MIB),
    ("view pool (10 MiB)", 185 * MIB),
];

/// Which of the title's spans `address` lies in, given the reservation's `end`.
fn role(address: u64, end: u64) -> usize {
    let back = end.saturating_sub(address);
    ROLES.iter().position(|&(_, from)| back <= from).unwrap_or(ROLES.len() - 1)
}

/// Per role: ranges rewritten in flight, and their bytes.
static REWRITTEN: [[AtomicU64; 2]; 5] = [const { [const { AtomicU64::new(0) }; 2] }; 5];
/// The same for indirect arguments, all roles together.
static ARGUMENTS: [AtomicU64; 2] = [const { AtomicU64::new(0) }; 2];
/// Since the last line: packets, ranges and bytes taken at publication;
/// ranges left out as written by shaders; ranges changed in the pass their
/// packet completed in; ranges past [`RANGES_MOST`]; packets that completed,
/// the milliseconds from publication to that, and the most; the most
/// presents of the title between a packet's publication and a pass that
/// found it in flight; ranges not readable; passes.
static STATS: [AtomicU64; 12] = [const { AtomicU64::new(0) }; 12];
const PACKETS: usize = 0;
const RANGES: usize = 1;
const BYTES: usize = 2;
const SHADERS: usize = 3;
const AT_COMPLETION: usize = 4;
const DROPPED: usize = 5;
const COMPLETED: usize = 6;
const LATENCY_MS: usize = 7;
const LATENCY_MOST: usize = 8;
const LEAD_MOST: usize = 9;
const UNREADABLE: usize = 10;
const PASSES: usize = 11;
/// Rewrites named in the log since the last line.
static NAMED: AtomicU64 = AtomicU64::new(0);

fn pending() -> std::sync::MutexGuard<'static, VecDeque<Packet>> {
    PENDING.lock().unwrap_or_else(|e| e.into_inner())
}

fn span() -> Option<(u64, u64)> {
    let (start, end) = (SPAN[0].load(Ordering::Relaxed), SPAN[1].load(Ordering::Relaxed));
    (end > start).then_some((start, end))
}

/// Looks where the native shared span is now.
#[cfg(not(test))]
fn find_span() {
    let (start, end) = crate::pandora_shared_native::span().map_or((0, 0), |(start, len)| (start as u64, (start + len) as u64));
    if (start, end) != (SPAN[0].load(Ordering::Relaxed), SPAN[1].load(Ordering::Relaxed)) {
        SPAN[1].store(0, Ordering::Relaxed);
        SPAN[0].store(start, Ordering::Relaxed);
        SPAN[1].store(end, Ordering::Relaxed);
    }
}

/// The tests set the span themselves, one at a time ([`log`] of another
/// test's frame meter waits for them).
#[cfg(test)]
fn find_span() {}
#[cfg(test)]
static TEST_TURN: Mutex<()> = Mutex::new(());

/// Whether `[address, address + len)` lies in the native shared span.
pub(crate) fn inside(address: u64, len: u64) -> bool {
    if span().is_none() {
        find_span();
    }
    span().is_some_and(|(start, end)| address >= start && address.saturating_add(len.max(1)) <= end)
}

/// Intersect an observed CPU write or chunk checkout with pending native
/// readers. A checkout is checked before the new owner can write.
pub(crate) fn overlap(from: u64, to: u64) -> u64 {
    let Some(host) = host_made() else { return 0 };
    let mut ranges: Vec<_> = pending().iter().filter(|p| !host.fence_reached(p.target))
        .flat_map(|p| p.ranges.iter().map(|&(at, len, _, _)| (at.max(from), (at + u64::from(len)).min(to))))
        .filter(|&(a, b)| a < b).collect();
    ranges.sort_unstable();
    let (mut bytes, mut last) = (0, from);
    for (a, b) in ranges {
        bytes += b.saturating_sub(a.max(last));
        last = last.max(b);
    }
    bytes
}

fn pages() -> &'static [AtomicU32] {
    WRITTEN.get_or_init(|| (0..(185 * MIB / PAGE) as usize).map(|_| AtomicU32::new(0)).collect())
}

fn sixteenths() -> u32 {
    (crate::host::now_ms() / 62) as u32 + 1
}

/// Shaders of a list were declared to write `[address, address + len)`.
pub(crate) fn shaders_write(address: u64, len: u64) {
    let Some((start, end)) = span() else { return };
    let (from, to) = (address.max(start), address.saturating_add(len.max(1)).min(end));
    if from >= to {
        return;
    }
    let now = sixteenths();
    let pages = pages();
    for page in (from - start) / PAGE..=(to - 1 - start) / PAGE {
        if let Some(at) = pages.get(page as usize) {
            at.store(now, Ordering::Relaxed);
        }
    }
}

fn written_lately(address: u64, len: u32, start: u64) -> bool {
    let now = sixteenths();
    let pages = pages();
    let first = (address - start) / PAGE;
    let last = (address + u64::from(len.max(1)) - 1 - start) / PAGE;
    (first..=last).any(|page| {
        pages.get(page as usize).map_or(0, |at| at.load(Ordering::Relaxed)).checked_sub(1)
            .is_some_and(|at| u64::from(now.saturating_sub(at + 1)) * 62 <= WRITTEN_MS)
    })
}

/// The hash of the head of `[address, address + len)`; `None` if a page of
/// it cannot be read.
fn hash(address: u64, len: u32) -> Option<u64> {
    thread_local! {
        static HELD: std::cell::RefCell<Vec<u8>> = const { std::cell::RefCell::new(Vec::new()) };
    }
    let n = (len as usize).min(HEAD);
    HELD.with_borrow_mut(|held| {
        held.resize(HEAD, 0);
        // The title can release it while the watcher is sampling.
        let read = read_plain(address as *const u8, held.as_mut_ptr(), n);
        read.then(|| fold(&held[..n]))
    })
}

/// A 64-bit hash of `bytes`, eight at a time.
fn fold(bytes: &[u8]) -> u64 {
    const K: u64 = 0x9e37_79b9_7f4a_7c15;
    let mut h = K ^ bytes.len() as u64;
    let mut words = bytes.chunks_exact(8);
    for word in &mut words {
        h = (h ^ u64::from_le_bytes(word.try_into().unwrap())).wrapping_mul(K).rotate_left(29);
    }
    for &b in words.remainder() {
        h = (h ^ u64::from(b)).wrapping_mul(K).rotate_left(11);
    }
    h ^ h >> 32
}

/// The packet behind host fence value `target` was published: what its
/// lists read of the native shared span in place.
pub(super) fn sent<'a>(target: u64, lists: impl Iterator<Item = &'a HostList>) {
    let mut named: Vec<(u64, u32, u8)> = Vec::new();
    for list in lists {
        named.extend(list.take_native_reads());
    }
    if named.is_empty() {
        return;
    }
    let Some((start, end)) = span() else { return };
    named.sort_unstable();
    named.dedup_by_key(|r| (r.0, r.1));
    named.retain(|&(address, len, _)| address >= start && address + u64::from(len.max(1)) <= end);
    if named.len() > RANGES_MOST {
        let step = named.len().div_ceil(RANGES_MOST);
        let all = named.len();
        named = named.into_iter().step_by(step).collect();
        STATS[DROPPED].fetch_add((all - named.len()) as u64, Ordering::Relaxed);
    }
    let ranges: Vec<Range> = named.into_iter().map(|(address, len, kind)| (address, len, 0, kind)).collect();
    STATS[PACKETS].fetch_add(1, Ordering::Relaxed);
    STATS[RANGES].fetch_add(ranges.len() as u64, Ordering::Relaxed);
    STATS[BYTES].fetch_add(ranges.iter().map(|r| u64::from(r.1).min(HEAD as u64)).sum(), Ordering::Relaxed);
    {
        let mut pending = pending();
        // (Never without end, should the thread below not run.)
        if pending.len() >= 4096 {
            pending.pop_front();
        }
        pending.push_back(Packet { target, sent: Instant::now(), frame: crate::queue::presented(), unseen: true, ranges });
    }
    static WATCHER: std::sync::Once = std::sync::Once::new();
    WATCHER.call_once(|| {
        let watcher = || loop {
            std::thread::sleep(PASS);
            pass(|target| host_made().is_none_or(|host| host.fence_reached(target)), crate::queue::presented());
        };
        if let Err(e) = std::thread::Builder::new().name("victory-pandora_inflight".into()).spawn(watcher) {
            tracing::warn!(error = %e, "no thread for the meter of rewrites under work in flight");
        }
    });
}

/// One look at the packets in flight: `done` says whether the host fence
/// has passed a value, `frame` is the title's presents now.
fn pass(done: impl Fn(u64) -> bool, frame: u64) {
    let Some((start, end)) = span() else {
        pending().clear();
        return;
    };
    STATS[PASSES].fetch_add(1, Ordering::Relaxed);
    // Only this thread takes packets out; what is published meanwhile goes
    // behind those put back.
    let mut flying: Vec<Packet> = pending().drain(..).collect();
    flying.retain_mut(|packet| {
        if done(packet.target) {
            completed(packet);
            return false;
        }
        let mut changed: Vec<(usize, u64)> = Vec::new();
        for (i, range) in packet.ranges.iter_mut().enumerate() {
            let (address, len, was, kind) = *range;
            if kind == LEFT_OUT {
                continue;
            }
            // (For good: once they are quiet again the card has changed them.)
            if written_lately(address, len, start) {
                range.3 = LEFT_OUT;
                STATS[SHADERS].fetch_add(1, Ordering::Relaxed);
                continue;
            }
            match hash(address, len) {
                Some(now) if packet.unseen => range.2 = now,
                Some(now) if now != was => changed.push((i, now)),
                Some(_) => {}
                None => {
                    range.3 = LEFT_OUT;
                    STATS[UNREADABLE].fetch_add(1, Ordering::Relaxed);
                }
            }
        }
        // The first look only takes the hashes.
        if std::mem::take(&mut packet.unseen) {
            return true;
        }
        // Still not complete: the bytes changed under it.
        if done(packet.target) {
            STATS[AT_COMPLETION].fetch_add(changed.len() as u64, Ordering::Relaxed);
            completed(packet);
            return false;
        }
        STATS[LEAD_MOST].fetch_max(frame.saturating_sub(packet.frame), Ordering::Relaxed);
        for (i, now) in changed {
            let (address, len, _, kind) = packet.ranges[i];
            packet.ranges[i].2 = now;
            let which = role(address, end);
            let counted = if kind == INDIRECT { &ARGUMENTS } else { &REWRITTEN[which] };
            counted[0].fetch_add(1, Ordering::Relaxed);
            counted[1].fetch_add(u64::from(len), Ordering::Relaxed);
            if kind != INDIRECT && NAMED.fetch_add(1, Ordering::Relaxed) < 12 {
                tracing::warn!(
                    address = format_args!("{address:#x}"),
                    len,
                    title_span = ROLES[which].0,
                    from_span_end = format_args!("{:#x}", end - address),
                    read_as = KINDS[kind as usize % KINDS.len()],
                    ms_after_publication = packet.sent.elapsed().as_millis() as u64,
                    presents_after_publication = frame.saturating_sub(packet.frame),
                    packet = packet.target,
                    "title bytes of the native shared span rewritten while the packet that reads them was in flight"
                );
            }
        }
        // (Ranges shaders write are looked at again once they are quiet.)
        true
    });
    let mut pending = pending();
    for packet in flying.into_iter().rev() {
        pending.push_front(packet);
    }
}

fn completed(packet: &Packet) {
    let ms = packet.sent.elapsed().as_millis() as u64;
    STATS[COMPLETED].fetch_add(1, Ordering::Relaxed);
    STATS[LATENCY_MS].fetch_add(ms, Ordering::Relaxed);
    STATS[LATENCY_MOST].fetch_max(ms, Ordering::Relaxed);
}

/// For the frame-rate line.
pub(super) fn log(frames: f64) {
    #[cfg(test)]
    let _turn = TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
    find_span();
    if span().is_none() {
        return;
    }
    let s: Vec<u64> = STATS.iter().map(|s| s.swap(0, Ordering::Relaxed)).collect();
    let rewritten: Vec<[u64; 2]> =
        REWRITTEN.iter().map(|r| [r[0].swap(0, Ordering::Relaxed), r[1].swap(0, Ordering::Relaxed)]).collect();
    let arguments = [ARGUMENTS[0].swap(0, Ordering::Relaxed), ARGUMENTS[1].swap(0, Ordering::Relaxed)];
    NAMED.store(0, Ordering::Relaxed);
    // (Counted over the interval, not per frame: one rewrite is one flicker.)
    let by_role: Vec<String> = ROLES.iter().zip(&rewritten).filter(|(_, r)| r[0] != 0)
        .map(|((name, _), r)| format!("{name}: {} ranges, {} bytes", r[0], r[1])).collect();
    tracing::info!(
        "native shared span under work in flight, since the last line: {} ranges rewritten while the packet reading them was not \
         complete ({}), indirect arguments apart: {} ranges, {} bytes (the title's passes write those on the card); {} more \
         changed in the look their packet completed in; per frame {:.1} packets with {:.0} \
         ranges watched ({:.2} MB of heads of {HEAD} bytes), {:.0} ranges left out as written by shaders in the {WRITTEN_MS} ms \
         before a look, {} past the {RANGES_MOST} kept of a packet, {} not readable; packets complete {:.1} ms after publication \
         (at most {} ms, to the {} ms between looks); the title presented at most {} frames while a packet was in flight; {} looks",
        rewritten.iter().map(|r| r[0]).sum::<u64>(),
        if by_role.is_empty() { "none".into() } else { by_role.join("; ") },
        arguments[0],
        arguments[1],
        s[AT_COMPLETION],
        s[PACKETS] as f64 / frames,
        s[RANGES] as f64 / frames,
        s[BYTES] as f64 / frames / MIB as f64,
        s[SHADERS] as f64 / frames,
        s[DROPPED],
        s[UNREADABLE],
        s[LATENCY_MS] as f64 / s[COMPLETED].max(1) as f64,
        s[LATENCY_MOST],
        PASS.as_millis(),
        s[LEAD_MOST],
        s[PASSES],
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inflight_roles_follow_the_title_layout_from_the_end() {
        let end = 0xf520_0000 + 174 * MIB;
        assert_eq!(ROLES[role(end - 1, end)].0, "cached arena (100 MiB)");
        assert_eq!(ROLES[role(end - 100 * MIB, end)].0, "cached arena (100 MiB)");
        assert_eq!(ROLES[role(end - 100 * MIB - 1, end)].0, "write-combined arena (47 MiB)");
        assert_eq!(ROLES[role(end - 147 * MIB - 1, end)].0, "ring (27 MiB)");
        assert_eq!(ROLES[role(end - 174 * MIB, end)].0, "ring (27 MiB)");
        assert_eq!(ROLES[role(end - 174 * MIB - 1, end)].0, "persistent tables (1 MiB)");
        assert_eq!(ROLES[role(end - 185 * MIB, end)].0, "view pool (10 MiB)");
    }

    #[test]
    fn inflight_hash_tells_one_changed_byte_and_the_length() {
        let mut bytes = vec![7u8; 1000];
        let was = fold(&bytes);
        assert_eq!(was, fold(&bytes));
        bytes[999] ^= 1;
        assert_ne!(was, fold(&bytes));
        bytes[999] ^= 1;
        bytes[3] ^= 0x80;
        assert_ne!(was, fold(&bytes));
        assert_ne!(fold(&[0; 8]), fold(&[0; 16]));
    }

    /// A range rewritten while its packet is in flight is counted for its
    /// span once per rewrite; one the shaders write is left out; a change
    /// seen as the packet completes is counted apart; nothing is judged
    /// after completion.
    #[test]
    fn inflight_counts_rewrites_only_while_the_packet_is_not_complete() {
        let _turn = TEST_TURN.lock().unwrap_or_else(|e| e.into_inner());
        let mut memory = vec![0u8; 3 * PAGE as usize];
        let start = memory.as_mut_ptr() as u64;
        let end = start + memory.len() as u64;
        SPAN[0].store(start, Ordering::Relaxed);
        SPAN[1].store(end, Ordering::Relaxed);
        let taken = |i: usize| REWRITTEN[role(start, end)][i].load(Ordering::Relaxed);
        let (ranges_before, bytes_before) = (taken(0), taken(1));
        let at_completion = STATS[AT_COMPLETION].load(Ordering::Relaxed);
        let range = |at: u64, len: u32| (start + at, len, hash(start + at, len).unwrap(), REFRESH);
        pending().push_back(Packet {
            target: 5,
            sent: Instant::now(),
            frame: 10,
            unseen: false,
            ranges: vec![range(0, 64), range(PAGE, 128), range(2 * PAGE, 32)],
        });
        // Nothing changed: nothing counted, the packet stays.
        pass(|_| false, 10);
        assert_eq!((taken(0), pending().len()), (ranges_before, 1));
        // The title stores into the first range; shaders into the third.
        memory[5] = 1;
        memory[2 * PAGE as usize] = 9;
        shaders_write(start + 2 * PAGE, 32);
        pass(|_| false, 12);
        assert_eq!((taken(0), taken(1)), (ranges_before + 1, bytes_before + 64));
        assert!(STATS[LEAD_MOST].load(Ordering::Relaxed) >= 2);
        // The same bytes again: not counted twice.
        pass(|_| false, 12);
        assert_eq!(taken(0), ranges_before + 1);
        // A second rewrite is a second count.
        memory[6] = 2;
        pass(|_| false, 12);
        assert_eq!(taken(0), ranges_before + 2);
        // A change seen in the pass the packet completes in is counted apart.
        memory[PAGE as usize] = 3;
        let asked = std::cell::Cell::new(0);
        pass(|_| asked.replace(asked.get() + 1) > 0, 13);
        assert_eq!(taken(0), ranges_before + 2);
        assert_eq!(STATS[AT_COMPLETION].load(Ordering::Relaxed), at_completion + 1);
        assert!(pending().is_empty());
        // Indirect arguments are counted apart.
        let arguments = ARGUMENTS[0].load(Ordering::Relaxed);
        pending().push_back(Packet {
            target: 7,
            sent: Instant::now(),
            frame: 13,
            unseen: false,
            ranges: vec![(start + 256, 20, hash(start + 256, 20).unwrap(), INDIRECT)],
        });
        memory[260] = 1;
        pass(|_| false, 13);
        assert_eq!((taken(0), ARGUMENTS[0].load(Ordering::Relaxed)), (ranges_before + 2, arguments + 1));
        pending().clear();
        // A complete packet is not judged at all.
        pending().push_back(Packet { target: 6, sent: Instant::now(), frame: 13, unseen: false, ranges: vec![range(0, 64)] });
        memory[7] = 4;
        pass(|_| true, 14);
        assert_eq!(taken(0), ranges_before + 2);
        assert!(pending().is_empty());
        SPAN[1].store(0, Ordering::Relaxed);
        SPAN[0].store(0, Ordering::Relaxed);
    }
}
