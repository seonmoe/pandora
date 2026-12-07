//! Persistent decoded-result store for file-backed BCPack requests.
//!
//! Decoded bytes are kept across turns and across runs in two files under
//! `<cache>/dstorage/`: `data.bin` (append-only records with magic, path,
//! key, and payload) and `index.bin` (fixed CRC-protected index entries).
//! On hit, the worker reads and CRC-verifies the decoded bytes directly,
//! skipping archive read, zlib inflate, and BCPack decode.
//!
//! Controlled by `VICTORY_DSTORAGE_CACHE_GB` (default `64` GiB; `0` disables).

use std::collections::{HashMap, VecDeque};
use std::fs::OpenOptions;
use std::os::windows::fs::{FileExt, MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering::Relaxed};
use std::sync::{Condvar, Mutex, OnceLock, RwLock};

use super::{BCPACK, MEMORY_SOURCE, Request, Scratch, ZLIB};

/// `VICTORY_DSTORAGE_CACHE_CHECK=1`, diagnostics builds: verify hits against fresh decode.
#[cfg(feature = "diagnostics")]
pub(crate) fn check() -> bool {
    static CHECK: OnceLock<bool> = OnceLock::new();
    *CHECK.get_or_init(|| std::env::var_os("VICTORY_DSTORAGE_CACHE_CHECK").is_some_and(|v| v == "1"))
}

const MAGIC: &[u8; 16] = b"pandora dstore1\0";
const FORMAT: u32 = 1;
const HEADER: u64 = 48;
const KEY: usize = 48;
const INDEX_RECORD: usize = KEY + 8 + 4 + 4 + 4 + 4;
const RECORD_MAGIC: u32 = u32::from_le_bytes(*b"PDSR");
const RECORD_HEAD: usize = 4 + 4 + KEY;
const QUEUE_BYTES: u64 = 256 << 20;
const DEFAULT_CAP_GB: u64 = 64;

const FILE_SHARE_READ: u32 = 1;
const FILE_SHARE_WRITE: u32 = 2;

const OFF: u8 = 0;
const LOADING: u8 = 1;
const READY: u8 = 2;
const FAILED: u8 = 3;
static STATE: AtomicU8 = AtomicU8::new(OFF);
static WRITING: AtomicBool = AtomicBool::new(true);
static FULL: AtomicBool = AtomicBool::new(false);
static PENDING: AtomicU64 = AtomicU64::new(0);

static HITS: AtomicU64 = AtomicU64::new(0);
static HIT_BYTES: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);
static BAD: AtomicU64 = AtomicU64::new(0);
static MEMORY: AtomicU64 = AtomicU64::new(0);
static UNREADY: AtomicU64 = AtomicU64::new(0);
static UNKNOWN_FILE: AtomicU64 = AtomicU64::new(0);
static STORED: AtomicU64 = AtomicU64::new(0);
static STORED_BYTES: AtomicU64 = AtomicU64::new(0);
static DUPLICATES: AtomicU64 = AtomicU64::new(0);
static DROPPED: AtomicU64 = AtomicU64::new(0);
static OVER_CAP: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static CHECKED: AtomicU64 = AtomicU64::new(0);
#[cfg(feature = "diagnostics")]
static DIFFERENT: AtomicU64 = AtomicU64::new(0);
static ENTRIES: AtomicU64 = AtomicU64::new(0);
static DATA_END: AtomicU64 = AtomicU64::new(0);

struct Store {
    data: PathBuf,
    cap: u64,
    index: RwLock<HashMap<u64, Loc>>,
    queue: Mutex<VecDeque<Entry>>,
    wake: Condvar,
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Loc {
    offset: u64,
    path_len: u32,
    len: u32,
    crc: u32,
}

impl Loc {
    fn record_len(&self) -> u64 {
        (RECORD_HEAD + self.path_len as usize + self.len as usize) as u64
    }
}

struct Entry {
    key: Key,
    path: Box<str>,
    bytes: Kept,
}

static STORE: OnceLock<Store> = OnceLock::new();

/// Opens the decoded-result cache in `dir` on a background thread.
/// `VICTORY_DSTORAGE_CACHE_GB=0` disables the cache completely.
pub(crate) fn open(dir: PathBuf) {
    let cap_gb = std::env::var("VICTORY_DSTORAGE_CACHE_GB")
        .ok()
        .and_then(|v| v.trim().parse::<u64>().ok())
        .unwrap_or(DEFAULT_CAP_GB);
    if cap_gb == 0 {
        tracing::info!("dstorage store: disabled (VICTORY_DSTORAGE_CACHE_GB=0)");
        return;
    }
    let cap = cap_gb << 30;
    let store = Store {
        data: dir.join("data.bin"),
        cap,
        index: RwLock::new(HashMap::new()),
        queue: Mutex::new(VecDeque::new()),
        wake: Condvar::new(),
    };
    if STORE.set(store).is_err() {
        return;
    }
    STATE.store(LOADING, Relaxed);
    let started = std::thread::Builder::new()
        .name("dstorage store".into())
        .spawn(move || {
            victory_gpu::keep_off_the_frames_cores("dstorage store");
            {
                use windows_sys::Win32::System::Threading::{GetCurrentThread, SetThreadPriority};
                // SAFETY: lowering this background writer thread's own priority.
                unsafe { SetThreadPriority(GetCurrentThread(), -1) };
            }
            let Some(store) = STORE.get() else { return };
            match load(store, &dir, identity()) {
                Ok(files) => {
                    STATE.store(READY, Relaxed);
                    write_loop(store, files);
                }
                Err(error) => {
                    STATE.store(FAILED, Relaxed);
                    tracing::warn!(dir = %dir.display(), %error, "dstorage store: cannot be opened; disabled");
                }
            }
        });
    if started.is_err() {
        STATE.store(FAILED, Relaxed);
    }
}

fn identity() -> [u8; 32] {
    let format = FORMAT.to_le_bytes();
    let mut parts: Vec<&[u8]> = Vec::with_capacity(1 + victory_formats::bcpack::IDENTITY.len());
    parts.push(&format);
    parts.extend_from_slice(victory_formats::bcpack::IDENTITY);
    victory_gpu::blake3_parts(&parts)
}

struct Files {
    data: std::fs::File,
    index: std::fs::File,
    data_end: u64,
    index_end: u64,
}

fn read_all_at(file: &std::fs::File, mut out: &mut [u8], mut at: u64) -> std::io::Result<()> {
    while !out.is_empty() {
        match file.seek_read(out, at)? {
            0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
            n => {
                out = &mut out[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn write_all_at(file: &std::fs::File, mut bytes: &[u8], mut at: u64) -> std::io::Result<()> {
    while !bytes.is_empty() {
        match file.seek_write(bytes, at)? {
            0 => return Err(std::io::ErrorKind::WriteZero.into()),
            n => {
                bytes = &bytes[n..];
                at += n as u64;
            }
        }
    }
    Ok(())
}

fn load(store: &Store, dir: &Path, id: [u8; 32]) -> std::io::Result<Files> {
    std::fs::create_dir_all(dir)?;
    let open = |name: &str| {
        OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .share_mode(FILE_SHARE_READ)
            .open(dir.join(name))
    };
    let (data, index) = (open("data.bin")?, open("index.bin")?);
    let mut header = [0u8; HEADER as usize];
    header[..16].copy_from_slice(MAGIC);
    header[16..].copy_from_slice(&id);
    let ours = |file: &std::fs::File| {
        let mut found = [0u8; HEADER as usize];
        read_all_at(file, &mut found, 0).is_ok() && found == header
    };
    if !(ours(&data) && ours(&index)) {
        let had = data.metadata()?.len();
        data.set_len(0)?;
        index.set_len(0)?;
        write_all_at(&data, &header, 0)?;
        write_all_at(&index, &header, 0)?;
        tracing::info!(
            dir = %dir.display(),
            emptied_mb = had >> 20,
            cap_gb = store.cap >> 30,
            "dstorage store: new (fresh or decoder/format changed)"
        );
        return Ok(Files { data, index, data_end: HEADER, index_end: HEADER });
    }
    let data_len = data.metadata()?.len();
    let index_len = index.metadata()?.len();
    let whole = (index_len - HEADER) as usize / INDEX_RECORD;
    let mut records = vec![0u8; whole * INDEX_RECORD];
    read_all_at(&index, &mut records, HEADER)?;
    let mut map = HashMap::with_capacity(whole);
    let (mut data_end, mut bad) = (HEADER, 0u64);
    for record in records.chunks_exact(INDEX_RECORD) {
        let word = |at: usize| u32::from_le_bytes(record[at..at + 4].try_into().unwrap_or_default());
        let own = word(INDEX_RECORD - 4);
        let loc = Loc {
            offset: u64::from_le_bytes(record[KEY..KEY + 8].try_into().unwrap_or_default()),
            path_len: word(KEY + 8),
            len: word(KEY + 12),
            crc: word(KEY + 16),
        };
        if zlib_rs::crc32::crc32(0, &record[..INDEX_RECORD - 4]) != own
            || loc.offset < HEADER
            || loc.offset.saturating_add(loc.record_len()) > data_len
        {
            bad += 1;
            continue;
        }
        let key = Key(record[..KEY].try_into().unwrap_or([0; KEY]));
        map.insert(key.hash(), loc);
        data_end = data_end.max(loc.offset + loc.record_len());
    }
    let index_end = HEADER + (whole * INDEX_RECORD) as u64;
    if index_len > index_end {
        index.set_len(index_end)?;
    }
    if data_len > data_end {
        data.set_len(data_end)?;
    }
    ENTRIES.store(map.len() as u64, Relaxed);
    DATA_END.store(data_end, Relaxed);
    tracing::info!(
        dir = %dir.display(),
        entries = map.len(),
        mb = data_end >> 20,
        cap_gb = store.cap >> 30,
        bad_records = bad,
        torn_index_bytes = index_len - index_end,
        unindexed_data_bytes = data_len - data_end,
        "dstorage store: ready"
    );
    *store.index.write().unwrap_or_else(|e| e.into_inner()) = map;
    Ok(Files { data, index, data_end, index_end })
}

fn append_entry(store: &Store, files: &mut Files, entry: &Entry) -> std::io::Result<bool> {
    let hash = entry.key.hash();
    if store.index.read().unwrap_or_else(|e| e.into_inner()).contains_key(&hash) {
        DUPLICATES.fetch_add(1, Relaxed);
        return Ok(false);
    }
    let bytes = &entry.bytes.0;
    let loc = Loc {
        offset: files.data_end,
        path_len: entry.path.len() as u32,
        len: bytes.len() as u32,
        crc: zlib_rs::crc32::crc32(0, bytes),
    };
    if files.data_end.saturating_add(loc.record_len()) > store.cap {
        if !FULL.swap(true, Relaxed) {
            tracing::info!(
                cap_gb = store.cap >> 30,
                "dstorage store: full (VICTORY_DSTORAGE_CACHE_GB); no more entries stored"
            );
        }
        OVER_CAP.fetch_add(1, Relaxed);
        return Ok(false);
    }
    let mut head = Vec::with_capacity(RECORD_HEAD + entry.path.len());
    head.extend_from_slice(&RECORD_MAGIC.to_le_bytes());
    head.extend_from_slice(&loc.path_len.to_le_bytes());
    head.extend_from_slice(&entry.key.0);
    head.extend_from_slice(entry.path.as_bytes());
    let mut record = Vec::with_capacity(INDEX_RECORD);
    record.extend_from_slice(&entry.key.0);
    record.extend_from_slice(&loc.offset.to_le_bytes());
    for word in [loc.path_len, loc.len, loc.crc] {
        record.extend_from_slice(&word.to_le_bytes());
    }
    record.extend_from_slice(&zlib_rs::crc32::crc32(0, &record).to_le_bytes());
    write_all_at(&files.data, &head, loc.offset)?;
    write_all_at(&files.data, bytes, loc.offset + head.len() as u64)?;
    write_all_at(&files.index, &record, files.index_end)?;
    files.data_end += loc.record_len();
    files.index_end += INDEX_RECORD as u64;
    let entries = {
        let mut index = store.index.write().unwrap_or_else(|e| e.into_inner());
        index.insert(hash, loc);
        index.len()
    };
    STORED.fetch_add(1, Relaxed);
    STORED_BYTES.fetch_add(u64::from(loc.len), Relaxed);
    ENTRIES.store(entries as u64, Relaxed);
    DATA_END.store(files.data_end, Relaxed);
    Ok(true)
}

fn write_loop(store: &Store, mut files: Files) {
    loop {
        let entry = {
            let mut queue = store.queue.lock().unwrap_or_else(|e| e.into_inner());
            loop {
                match queue.pop_front() {
                    Some(entry) => break entry,
                    None => queue = store.wake.wait(queue).unwrap_or_else(|e| e.into_inner()),
                }
            }
        };
        if let Err(error) = append_entry(store, &mut files, &entry) {
            WRITING.store(false, Relaxed);
            tracing::warn!(%error, "dstorage store: write failed; stopping writes for this run");
            store.queue.lock().unwrap_or_else(|e| e.into_inner()).clear();
        }
    }
}

pub(crate) struct FileId {
    path: Box<str>,
    path_hash: u64,
    size: u64,
    time: u64,
}

impl FileId {
    pub(crate) fn of(path: &str, file: &std::fs::File) -> Option<FileId> {
        let meta = file.metadata().ok()?;
        let path: Box<str> = path.to_lowercase().into();
        Some(FileId {
            path_hash: fnv(path.as_bytes()),
            path,
            size: meta.file_size(),
            time: meta.last_write_time(),
        })
    }
}

fn fnv(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325, |h, &b| (h ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3))
}

#[derive(Clone, Copy, PartialEq, Eq)]
struct Key([u8; KEY]);

impl Key {
    fn of(file: &FileId, request: &Request) -> Key {
        let mut key = [0u8; KEY];
        let decoding = request.options & (ZLIB | BCPACK);
        let intermediate = if decoding & ZLIB != 0 { request.intermediate_size } else { 0 };
        let words = [file.path_hash, file.size, file.time, request.offset];
        for (i, w) in words.iter().enumerate() {
            key[i * 8..i * 8 + 8].copy_from_slice(&w.to_le_bytes());
        }
        let small = [request.source_size, intermediate, request.destination_size, decoding as u32];
        for (i, w) in small.iter().enumerate() {
            key[32 + i * 4..36 + i * 4].copy_from_slice(&w.to_le_bytes());
        }
        Key(key)
    }

    fn hash(&self) -> u64 {
        fnv(&self.0)
    }
}

pub(crate) struct Wanted<'a> {
    key: Key,
    file: &'a FileId,
}

/// File-backed BCPack requests (with or without zlib) qualify while the store is open.
pub(crate) fn wanted<'a>(request: &Request, file: Option<&'a FileId>) -> Option<Wanted<'a>> {
    if request.options & BCPACK == 0 {
        return None;
    }
    match STATE.load(Relaxed) {
        LOADING | READY => {}
        _ => return None,
    }
    if request.options & MEMORY_SOURCE != 0 {
        MEMORY.fetch_add(1, Relaxed);
        return None;
    }
    let Some(file) = file else {
        UNKNOWN_FILE.fetch_add(1, Relaxed);
        return None;
    };
    Some(Wanted { key: Key::of(file, request), file })
}

pub(crate) struct Stored {
    record: Scratch,
    start: usize,
}

impl Stored {
    pub(crate) fn bytes(&self) -> &[u8] {
        &self.record[self.start..]
    }
}

enum Unread {
    NoReader,
    Bad,
}

pub(crate) struct Kept(Vec<u8>);

impl Drop for Kept {
    fn drop(&mut self) {
        PENDING.fetch_sub(self.0.len() as u64, Relaxed);
    }
}

fn verify_and_read(file: &std::fs::File, loc: Loc, key: &Key, path: &str) -> Result<Stored, Unread> {
    let mut record = Scratch::overwrite(loc.record_len() as usize);
    let read = read_all_at(file, &mut record, loc.offset).is_ok();
    let start = RECORD_HEAD + loc.path_len as usize;
    let ok = read
        && record[..4] == RECORD_MAGIC.to_le_bytes()
        && record[4..8] == loc.path_len.to_le_bytes()
        && record[8..RECORD_HEAD] == key.0
        && record[RECORD_HEAD..start] == *path.as_bytes()
        && zlib_rs::crc32::crc32(0, &record[start..]) == loc.crc;
    if ok { Ok(Stored { record, start }) } else { Err(Unread::Bad) }
}

impl Wanted<'_> {
    pub(crate) fn get(&self) -> Option<Stored> {
        if STATE.load(Relaxed) != READY {
            UNREADY.fetch_add(1, Relaxed);
            return None;
        }
        let store = STORE.get()?;
        let hash = self.key.hash();
        let Some(loc) = store.index.read().unwrap_or_else(|e| e.into_inner()).get(&hash).copied() else {
            MISSES.fetch_add(1, Relaxed);
            #[cfg(not(feature = "diagnostics"))]
            maybe_report();
            return None;
        };
        let res = match self.read(store, loc) {
            Ok(stored) => {
                HITS.fetch_add(1, Relaxed);
                HIT_BYTES.fetch_add(u64::from(loc.len), Relaxed);
                Some(stored)
            }
            Err(Unread::NoReader) => {
                UNREADY.fetch_add(1, Relaxed);
                None
            }
            Err(Unread::Bad) => {
                BAD.fetch_add(1, Relaxed);
                let mut index = store.index.write().unwrap_or_else(|e| e.into_inner());
                if index.get(&hash) == Some(&loc) {
                    index.remove(&hash);
                }
                None
            }
        };
        #[cfg(not(feature = "diagnostics"))]
        maybe_report();
        res
    }

    fn read(&self, store: &Store, loc: Loc) -> Result<Stored, Unread> {
        thread_local! {
            static READER: std::cell::OnceCell<Option<std::fs::File>> = const { std::cell::OnceCell::new() };
        }
        READER.with(|reader| {
            let file = reader.get_or_init(|| {
                OpenOptions::new()
                    .read(true)
                    .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
                    .open(&store.data)
                    .ok()
            });
            let Some(file) = file.as_ref() else {
                return Err(Unread::NoReader);
            };
            verify_and_read(file, loc, &self.key, &self.file.path)
        })
    }

    pub(crate) fn keep(&self, bytes: &[u8]) -> Option<Kept> {
        if !WRITING.load(Relaxed) || STATE.load(Relaxed) == FAILED {
            return None;
        }
        if FULL.load(Relaxed) {
            OVER_CAP.fetch_add(1, Relaxed);
            return None;
        }
        let n = bytes.len() as u64;
        if PENDING.fetch_add(n, Relaxed) + n > QUEUE_BYTES {
            PENDING.fetch_sub(n, Relaxed);
            DROPPED.fetch_add(1, Relaxed);
            return None;
        }
        Some(Kept(bytes.to_vec()))
    }

    pub(crate) fn put(self, bytes: Kept) {
        let Some(store) = STORE.get() else { return };
        let entry = Entry { key: self.key, path: self.file.path.clone(), bytes };
        store.queue.lock().unwrap_or_else(|e| e.into_inner()).push_back(entry);
        store.wake.notify_one();
    }

    #[cfg(feature = "diagnostics")]
    pub(crate) fn checked(&self, request: &Request, stored: &[u8], decoded: Option<&[u8]>) {
        CHECKED.fetch_add(1, Relaxed);
        if decoded == Some(stored) {
            return;
        }
        let n = DIFFERENT.fetch_add(1, Relaxed) + 1;
        if n <= 8 || n.is_power_of_two() {
            let first = decoded.map(|d| d.iter().zip(stored).position(|(a, b)| a != b));
            tracing::warn!(
                mismatches = n,
                path = &*self.file.path,
                offset = request.offset,
                source_size = request.source_size,
                destination_size = request.destination_size,
                options = format_args!("{:#x}", request.options),
                stored = stored.len(),
                decoded = ?decoded.map(<[u8]>::len),
                first_difference = ?first,
                "dstorage store: stored bytes differ from fresh decode"
            );
        }
    }
}

#[cfg(not(feature = "diagnostics"))]
fn maybe_report() {
    static EPOCH: OnceLock<std::time::Instant> = OnceLock::new();
    static NEXT_MS: AtomicU64 = AtomicU64::new(10_000);
    let now = EPOCH.get_or_init(std::time::Instant::now).elapsed().as_millis() as u64;
    let next = NEXT_MS.load(Relaxed);
    if now < next || NEXT_MS.compare_exchange(next, now + 10_000, Relaxed, Relaxed).is_err() {
        return;
    }
    let hits = HITS.swap(0, Relaxed);
    let hit_bytes = HIT_BYTES.swap(0, Relaxed);
    let misses = MISSES.swap(0, Relaxed);
    let stored = STORED.swap(0, Relaxed);
    let stored_bytes = STORED_BYTES.swap(0, Relaxed);
    if hits == 0 && misses == 0 && stored == 0 {
        return;
    }
    let state = match STATE.load(Relaxed) {
        READY if FULL.load(Relaxed) => "full",
        READY if !WRITING.load(Relaxed) => "on (read-only)",
        READY => "on",
        _ => return,
    };
    tracing::info!(
        "dstorage store ({state}): hits {hits} ({:.1} MB), misses {misses}, stored {stored} ({:.1} MB), total {} entries ({:.2} GB)",
        hit_bytes as f64 / 1e6,
        stored_bytes as f64 / 1e6,
        ENTRIES.load(Relaxed),
        DATA_END.load(Relaxed) as f64 / 1e9,
    );
}

#[cfg(feature = "diagnostics")]
pub(crate) fn report() {
    let take = |a: &AtomicU64| a.swap(0, Relaxed);
    let state = match STATE.load(Relaxed) {
        OFF => return,
        LOADING => "loading",
        READY if FULL.load(Relaxed) => "full",
        READY if !WRITING.load(Relaxed) => "on (read-only)",
        READY => "on",
        _ => "failed",
    };
    let hits = take(&HITS);
    let hit_bytes = take(&HIT_BYTES);
    let misses = take(&MISSES);
    let stored = take(&STORED);
    let stored_bytes = take(&STORED_BYTES);
    let mb = |b: u64| b as f64 / 1e6;
    if hits > 0 || misses > 0 || stored > 0 {
        tracing::info!(
            "dstorage store ({state}): hits {hits} ({:.1} MB), misses {misses}, bad {}, skip(mem={} unready={} no_file={}); \
             stored {stored} ({:.1} MB), dup {}, drop {}, cap {}; total {} entries ({:.2} GB); checked {} diff {}",
            mb(hit_bytes), take(&BAD),
            take(&MEMORY), take(&UNREADY), take(&UNKNOWN_FILE),
            mb(stored_bytes), take(&DUPLICATES), take(&DROPPED), take(&OVER_CAP),
            ENTRIES.load(Relaxed), DATA_END.load(Relaxed) as f64 / 1e9,
            take(&CHECKED), take(&DIFFERENT),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_store(dir: &Path, cap: u64) -> Store {
        Store {
            data: dir.join("data.bin"),
            cap,
            index: RwLock::new(HashMap::new()),
            queue: Mutex::new(VecDeque::new()),
            wake: Condvar::new(),
        }
    }

    fn dummy_request(offset: u64, dst_len: u32) -> Request {
        Request {
            options: BCPACK | ZLIB,
            destination: std::ptr::null_mut(),
            page_offset: 0,
            destination_size: dst_len,
            source: std::ptr::null(),
            offset,
            source_size: 128,
            intermediate_size: 256,
            tag: 0,
            name: std::ptr::null(),
        }
    }

    #[test]
    fn round_trips_persisted_entries_and_rejects_corruption() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("archive.rpf");
        std::fs::write(&src_path, b"archive-header-bytes").unwrap();
        let src_file = std::fs::File::open(&src_path).unwrap();
        let fid = FileId::of("G:\\archive.rpf", &src_file).unwrap();
        let req = dummy_request(4096, 64);
        let key = Key::of(&fid, &req);
        let payload: Vec<u8> = (0u8..64).map(|i| i.wrapping_mul(7).wrapping_add(3)).collect();

        let id = [0xABu8; 32];
        let store = make_store(dir.path(), 1 << 20);
        let mut files = load(&store, dir.path(), id).unwrap();
        let kept = Kept(payload.clone());
        PENDING.fetch_add(payload.len() as u64, Relaxed);
        let entry = Entry { key, path: fid.path.clone(), bytes: kept };
        assert!(append_entry(&store, &mut files, &entry).unwrap());
        drop(entry);
        drop(files);

        // Reload from disk and verify exact read + CRC check.
        let reloaded = make_store(dir.path(), 1 << 20);
        let _files2 = load(&reloaded, dir.path(), id).unwrap();
        let loc = *reloaded.index.read().unwrap().get(&key.hash()).expect("persisted entry");
        let reader = OpenOptions::new().read(true).share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE).open(&reloaded.data).unwrap();
        let got = verify_and_read(&reader, loc, &key, &fid.path).ok().expect("valid stored bytes");
        assert_eq!(got.bytes(), payload.as_slice());

        // Identity mismatch wipes old files cleanly.
        drop(reader);
        drop(_files2);
        let wiped = make_store(dir.path(), 1 << 20);
        let files3 = load(&wiped, dir.path(), [0xCDu8; 32]).unwrap();
        assert!(wiped.index.read().unwrap().is_empty());
        assert_eq!(files3.data_end, HEADER);
        assert_eq!(files3.index_end, HEADER);
    }

    #[test]
    fn truncates_torn_tail_and_rejects_bad_crc_on_read() {
        let dir = tempfile::tempdir().unwrap();
        let src_path = dir.path().join("chunk.rpf");
        std::fs::write(&src_path, b"0123456789").unwrap();
        let src_file = std::fs::File::open(&src_path).unwrap();
        let fid = FileId::of("G:\\chunk.rpf", &src_file).unwrap();
        let req = dummy_request(0, 32);
        let key = Key::of(&fid, &req);
        let payload = vec![0x5Au8; 32];
        let id = [0x11u8; 32];

        let store = make_store(dir.path(), 1 << 20);
        let mut files = load(&store, dir.path(), id).unwrap();
        PENDING.fetch_add(payload.len() as u64, Relaxed);
        let entry = Entry { key, path: fid.path.clone(), bytes: Kept(payload) };
        assert!(append_entry(&store, &mut files, &entry).unwrap());
        // Append partial torn bytes to both files to simulate a crash mid-write.
        write_all_at(&files.data, &[0xFF; 19], files.data_end).unwrap();
        write_all_at(&files.index, &[0xEE; 11], files.index_end).unwrap();
        let expected_data_end = files.data_end;
        let expected_index_end = files.index_end;
        drop(entry);
        drop(files);

        let reloaded = make_store(dir.path(), 1 << 20);
        let files2 = load(&reloaded, dir.path(), id).unwrap();
        assert_eq!(files2.data_end, expected_data_end);
        assert_eq!(files2.index_end, expected_index_end);
        let loc = *reloaded.index.read().unwrap().get(&key.hash()).expect("valid entry preserved");
        // Corrupt a payload byte and verify CRC catches it.
        let payload_at = loc.offset + (RECORD_HEAD + loc.path_len as usize) as u64;
        write_all_at(&files2.data, &[0xA5], payload_at).unwrap();
        let reader = OpenOptions::new().read(true).share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE).open(&reloaded.data).unwrap();
        assert!(verify_and_read(&reader, loc, &key, &fid.path).is_err());
    }
}
