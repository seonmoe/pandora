//! Content-addressed VRAM cache for immutable streamed engine textures.
//!
//! On discrete GPUs with ample VRAM, textures evicted by the console's
//! streaming pager can stay resident in `pandora_engine_alloc::IMAGES`
//! and be reused directly on camera turns without re-allocating, re-detiling,
//! or re-uploading through the COPY queue.
//!
//! Controlled by `VICTORY_KEPT_TEX_MB` (`0` disables; unset auto-sizes to
//! 4096 MiB on >= 20 GiB VRAM GPUs, 1536 MiB on >= 12 GiB, 0 below).

use std::collections::{BTreeMap, HashMap};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use crate::{host, pandora_engine_upload, residency, resource};

/// Maximum single texture size cached (matches `LOCAL_BYTES` placed pool).
pub(super) const MAX_ENTRY_BYTES: u64 = 16 << 20;

pub(super) type HostPair = Arc<(resource::Held, Arc<resource::HostTexture>)>;

struct KeptHost(HostPair);

// SAFETY: same invariant as `super::Generation` — pins an immutable host
// engine texture and its read-only owner record with no mutable guest state.
unsafe impl Send for KeptHost {}
// SAFETY: readers only clone the `Arc` and sample the immutable D3D12 image.
unsafe impl Sync for KeptHost {}

struct Entry<V> {
    value: V,
    bytes: u64,
    stamp: u64,
}

struct LruCache<V> {
    entries: HashMap<[u8; 32], Entry<V>>,
    order: BTreeMap<(u64, [u8; 32]), ()>,
    bytes: u64,
    clock: u64,
}

impl<V> Default for LruCache<V> {
    fn default() -> Self {
        Self {
            entries: HashMap::new(),
            order: BTreeMap::new(),
            bytes: 0,
            clock: 0,
        }
    }
}

impl<V: Clone> LruCache<V> {
    fn get(&mut self, key: &[u8; 32]) -> Option<V> {
        let entry = self.entries.get_mut(key)?;
        self.order.remove(&(entry.stamp, *key));
        self.clock += 1;
        entry.stamp = self.clock;
        self.order.insert((entry.stamp, *key), ());
        Some(entry.value.clone())
    }

    fn insert(&mut self, key: [u8; 32], value: V, bytes: u64, cap: u64) -> Vec<V> {
        let mut evicted = Vec::new();
        if cap == 0 || bytes == 0 || bytes > cap {
            return evicted;
        }
        if let Some(old) = self.entries.remove(&key) {
            self.order.remove(&(old.stamp, key));
            self.bytes = self.bytes.saturating_sub(old.bytes);
            evicted.push(old.value);
        }
        self.shrink_to(cap.saturating_sub(bytes), &mut evicted);
        self.clock += 1;
        let stamp = self.clock;
        self.entries.insert(key, Entry { value, bytes, stamp });
        self.order.insert((stamp, key), ());
        self.bytes = self.bytes.saturating_add(bytes);
        evicted
    }

    fn shrink_to(&mut self, target: u64, evicted: &mut Vec<V>) {
        while self.bytes > target {
            let Some((&(stamp, key), _)) = self.order.iter().next() else {
                self.bytes = 0;
                break;
            };
            self.order.remove(&(stamp, key));
            if let Some(old) = self.entries.remove(&key) {
                self.bytes = self.bytes.saturating_sub(old.bytes);
                evicted.push(old.value);
            }
        }
    }
}

impl Clone for KeptHost {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

static KEPT: OnceLock<Mutex<LruCache<(KeptHost, u64)>>> = OnceLock::new();
static CURRENT_BYTES: AtomicU64 = AtomicU64::new(0);
static EVICTIONS: AtomicU64 = AtomicU64::new(0);
static SAVED_BYTES: AtomicU64 = AtomicU64::new(0);

fn cap_bytes() -> u64 {
    static CAP: OnceLock<u64> = OnceLock::new();
    // Do not latch 0 before the primary host device exists (unit tests may run first).
    let Some(primary) = host::host_made() else {
        return 0;
    };
    *CAP.get_or_init(|| {
        if let Some(mb) = std::env::var("VICTORY_KEPT_TEX_MB")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
        {
            tracing::info!(mb, "engine textures kept-VRAM cache cap (VICTORY_KEPT_TEX_MB)");
            return mb << 20;
        }
        let budget = primary.video_memory_groups().map_or(0, |[local, _]| local[0]);
        let mb = if budget >= 20u64 << 30 {
            4096
        } else if budget >= 12u64 << 30 {
            1536
        } else {
            0
        };
        tracing::info!(
            mb,
            vram_budget_mb = budget >> 20,
            "engine textures kept-VRAM cache auto-sized (VICTORY_KEPT_TEX_MB to override)"
        );
        mb << 20
    })
}

static UNDER_BUDGET: AtomicBool = AtomicBool::new(true);

fn refresh_vram_budget() -> bool {
    static LAST_CHECK: AtomicU64 = AtomicU64::new(0);
    let frame = crate::frame::current();
    let prev = LAST_CHECK.load(Ordering::Relaxed);
    if frame.saturating_sub(prev) >= 60
        && LAST_CHECK.compare_exchange(prev, frame, Ordering::Relaxed, Ordering::Relaxed).is_ok()
    {
        let ok = host::host_made()
            .and_then(host::Host::video_memory_groups)
            .is_none_or(|[local, _]| local[0] == 0 || local[1].saturating_mul(100) < local[0].saturating_mul(82));
        UNDER_BUDGET.store(ok, Ordering::Relaxed);
    }
    UNDER_BUDGET.load(Ordering::Relaxed)
}

pub(super) fn enabled() -> bool {
    cap_bytes() > 0 && !residency::critical_commit() && UNDER_BUDGET.load(Ordering::Relaxed)
}

pub(super) fn current_bytes() -> u64 {
    CURRENT_BYTES.load(Ordering::Relaxed)
}

pub(super) fn take_stats() -> (u64, u64, u64) {
    (
        SAVED_BYTES.swap(0, Ordering::Relaxed),
        EVICTIONS.swap(0, Ordering::Relaxed),
        CURRENT_BYTES.load(Ordering::Relaxed),
    )
}

/// Bit-exact key over all inputs that determine `make_engine_texture` + `prepare_from_snapshot`.
pub(super) fn digest(
    words: &[u32; 14],
    source_words: &[u32; 14],
    base: u32,
    xor_configured: bool,
    mips: &[super::Subresource],
    snapshot: &[u8],
) -> [u8; 32] {
    let mut h = blake3::Hasher::new();
    for src in [words, source_words] {
        // Skip padding words [1] and [13].
        for &idx in &[0usize, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12] {
            h.update(&src[idx].to_le_bytes());
        }
    }
    h.update(&base.to_le_bytes());
    h.update(&[u8::from(xor_configured)]);
    h.update(&(mips.len() as u32).to_le_bytes());
    for mip in mips {
        h.update(&mip.index.to_le_bytes());
        h.update(&mip.mip.to_le_bytes());
        h.update(&mip.slice.to_le_bytes());
        h.update(&(mip.start as u64).to_le_bytes());
        h.update(&(mip.end as u64).to_le_bytes());
    }
    h.update(&(snapshot.len() as u64).to_le_bytes());
    h.update(snapshot);
    *h.finalize().as_bytes()
}

/// Looks up an already-resident host texture matching `key`.
/// Returns `(host, remaining_upload_ticket)` where `0` means COPY already finished.
pub(super) fn get(key: &[u8; 32]) -> Option<(HostPair, u64)> {
    let cache = KEPT.get()?;
    let (KeptHost(host), upload_ticket) = cache.lock().unwrap_or_else(|e| e.into_inner()).get(key)?;
    let done = pandora_engine_upload::completed_ticket();
    let ticket = if upload_ticket <= done { 0 } else { upload_ticket };
    SAVED_BYTES.fetch_add(host.1.bytes, Ordering::Relaxed);
    Some((host, ticket))
}

pub(super) fn put(key: [u8; 32], host: HostPair, upload_ticket: u64, bytes: u64) {
    let cap = cap_bytes();
    if cap == 0 || bytes == 0 || bytes > MAX_ENTRY_BYTES || bytes > cap {
        return;
    }
    let cache = KEPT.get_or_init(Mutex::default);
    let evicted = {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        let evicted = guard.insert(key, (KeptHost(host), upload_ticket), bytes, cap);
        CURRENT_BYTES.store(guard.bytes, Ordering::Relaxed);
        evicted
    };
    if !evicted.is_empty() {
        EVICTIONS.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        // Drop evicted host textures off-lock so allocator returns stay fast.
        drop(evicted);
    }
}

/// Releases cached entries under critical OS commit pressure or when local VRAM exceeds 82% of budget.
pub(crate) fn trim() {
    let under = refresh_vram_budget();
    let Some(cache) = KEPT.get() else { return };
    if CURRENT_BYTES.load(Ordering::Relaxed) == 0 {
        return;
    }
    let target = if residency::critical_commit() {
        Some(0)
    } else if !under {
        Some(CURRENT_BYTES.load(Ordering::Relaxed) / 2)
    } else {
        None
    };
    let Some(target) = target else { return };
    let evicted = {
        let mut guard = cache.lock().unwrap_or_else(|e| e.into_inner());
        let mut evicted = Vec::new();
        guard.shrink_to(target, &mut evicted);
        CURRENT_BYTES.store(guard.bytes, Ordering::Relaxed);
        evicted
    };
    if !evicted.is_empty() {
        EVICTIONS.fetch_add(evicted.len() as u64, Ordering::Relaxed);
        drop(evicted);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lru_evicts_oldest_respects_touch_and_shrinks() {
        let mut cache: LruCache<u32> = LruCache::default();
        let k = |b: u8| [b; 32];
        assert!(cache.insert(k(1), 10, 100, 250).is_empty());
        assert!(cache.insert(k(2), 20, 100, 250).is_empty());
        assert_eq!(cache.bytes, 200);
        // Touch k(1) so k(2) becomes LRU.
        assert_eq!(cache.get(&k(1)), Some(10));
        // Inserting 100 bytes under cap 250 must evict k(2), keeping k(1).
        let evicted = cache.insert(k(3), 30, 100, 250);
        assert_eq!(evicted, [20]);
        assert_eq!(cache.get(&k(2)), None);
        assert_eq!(cache.get(&k(1)), Some(10));
        assert_eq!(cache.get(&k(3)), Some(30));
        assert_eq!(cache.bytes, 200);
        // Shrink under pressure down to 100 evicts k(1) (touched before k(3)).
        let mut shrunk = Vec::new();
        cache.shrink_to(100, &mut shrunk);
        assert_eq!(shrunk, [10]);
        assert_eq!(cache.bytes, 100);
        assert_eq!(cache.get(&k(3)), Some(30));
    }

    #[test]
    fn digest_changes_on_shape_xor_mip_or_payload_change() {
        let words = [3, 0, 0, 0, 64, 0, 64, 1 << 16, 98, 1, 0, 0, 0, 0];
        let mips = [super::super::Subresource { index: 0, mip: 0, slice: 0, start: 0, end: 16 }];
        let data = [1u8; 16];
        let base_key = digest(&words, &words, 0, true, &mips, &data);
        // Padding words [1] and [13] must not change the key.
        let mut padded = words;
        padded[1] = 0xDEAD_BEEF;
        padded[13] = 0xCAFE_BABE;
        assert_eq!(base_key, digest(&padded, &padded, 0, true, &mips, &data));
        // Changing XOR flag, base mip, or one payload byte changes the key.
        assert_ne!(base_key, digest(&words, &words, 0, false, &mips, &data));
        assert_ne!(base_key, digest(&words, &words, 1, true, &mips, &data));
        let mut diff = data;
        diff[15] ^= 1;
        assert_ne!(base_key, digest(&words, &words, 0, true, &mips, &diff));
    }
}
