//! Every pipeline the title has ever created, kept on disk
//! (`VICTORY_PIPELINE_BOOK=1`), and their host pipelines made ahead of a run
//! (`pandora warm`), so that the driver's own cache on disk has them before
//! a draw asks for one.
//!
//! The title creates 84,000 pipelines while it loads and draws with some
//! 2,000 of them; which ones is known from earlier runs (`library`), and
//! those are made during loading. One met for the first time (a place never
//! seen, or everything after a change of the translator or of the driver) is
//! compiled when a draw wants it. Making all of them in the running title
//! (`VICTORY_EARLY_ALL=1`) ended it inside the driver's compiler; made here,
//! a compiler that crashes or hangs ends a child process, costs that pipeline
//! alone and is named in `warm-bad.txt`.
//!
//! Two files beside the library, both only ever added to (a torn end is cut
//! off): `known-shaders.bin` (stage, hash, length, container) and
//! `known-pipelines.bin` (length, then the key, the shaders' stages and
//! hashes, and the graphics state). They hold the title's own code: they stay
//! in the cache folder.

use std::collections::{HashMap, HashSet};
use std::ffi::CString;
use std::io::{self, BufRead, BufReader, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, Ordering};

use victory_shader::emit::{BindingAbi, binding_abi, with_binding_abi};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::core::PCSTR;

use super::Shader;
use super::host::{GraphicsState, HostPipeline};

const SHADERS: &str = "known-shaders.bin";
const PIPELINES: &str = "known-pipelines.bin";
/// Stages by their number in the files.
const STAGES: [&str; 8] =
    ["vertex", "pixel", "domain", "hull", "geometry", "compute", "amplification", "mesh"];
const MASKED_STAGE: u8 = 0x80;
const NATIVE_STAGE: u8 = 0x40;
const ABI_KNOWN: u8 = 0x20;
const STAGE_FLAGS: u8 = MASKED_STAGE | NATIVE_STAGE | ABI_KNOWN;
static SCOPED: AtomicBool = AtomicBool::new(false);

pub(super) fn scoped() -> bool {
    SCOPED.load(Ordering::Relaxed)
}

/// `VICTORY_PIPELINE_BOOK=1`: the pipelines the title creates are kept.
fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_PIPELINE_BOOK").is_some_and(|v| v == "1"))
}

struct Book {
    dir: PathBuf,
    /// The files are read on the book's own thread; until they are, what the
    /// title creates waits in `waiting`.
    loaded: bool,
    waiting: Vec<Noted>,
    keys: HashSet<[u8; 16]>,
    shaders: HashSet<[u8; 32]>,
    /// Not yet written: shaders, then pipelines.
    new: [Vec<u8>; 2],
    added: usize,
}

struct Noted {
    id: [u8; 16],
    shaders: Vec<Arc<Shader>>,
    state: Option<Vec<u8>>,
}

impl Book {
    fn new(dir: PathBuf) -> Self {
        Book {
            dir,
            loaded: false,
            waiting: Vec::new(),
            keys: HashSet::new(),
            shaders: HashSet::new(),
            new: Default::default(),
            added: 0,
        }
    }

    fn note(&mut self, id: [u8; 16], shaders: &[Arc<Shader>], state: Option<&[u8]>) {
        if !self.loaded {
            self.waiting.push(Noted { id, shaders: shaders.to_vec(), state: state.map(<[u8]>::to_vec) });
            return;
        }
        if shaders.is_empty() || !self.keys.insert(id) {
            return;
        }
        let mut entry = id.to_vec();
        entry.push(shaders.len() as u8);
        for s in shaders {
            let hash = *blake3::hash(&s.container).as_bytes();
            let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u8;
            let mut flags = if s.masked { MASKED_STAGE } else { 0 };
            if scoped() {
                flags |= ABI_KNOWN | if s.binding_abi == BindingAbi::NativeHeap { NATIVE_STAGE } else { 0 };
            }
            entry.push(stage | flags);
            entry.extend(hash);
            if self.shaders.insert(hash) {
                let new = &mut self.new[0];
                new.push(stage);
                new.extend(hash);
                new.extend((s.container.len() as u32).to_le_bytes());
                new.extend_from_slice(&s.container);
            }
        }
        entry.push(u8::from(state.is_some()));
        entry.extend(state.unwrap_or_default());
        self.new[1].extend((entry.len() as u32).to_le_bytes());
        self.new[1].extend(entry);
        self.added += 1;
    }

    /// The files were read: what waited is noted against them.
    fn read(&mut self, keys: HashSet<[u8; 16]>, shaders: HashSet<[u8; 32]>) {
        self.keys.extend(keys);
        self.shaders.extend(shaders);
        self.loaded = true;
        for w in std::mem::take(&mut self.waiting) {
            self.note(w.id, &w.shaders, w.state.as_deref());
        }
    }

    /// What is to be written, and where.
    fn take(&mut self) -> Option<(PathBuf, [Vec<u8>; 2], usize)> {
        (self.added > 0).then(|| (self.dir.clone(), std::mem::take(&mut self.new), std::mem::take(&mut self.added)))
    }
}

static BOOK: OnceLock<Option<&'static Mutex<Book>>> = OnceLock::new();

fn book() -> Option<&'static Mutex<Book>> {
    *BOOK.get_or_init(|| {
        let dir = super::library::folder().filter(|_| on())?;
        let book: &'static Mutex<Book> = Box::leak(Box::new(Mutex::new(Book::new(dir.clone()))));
        let spawned = std::thread::Builder::new().name("victory-known".into()).spawn(move || {
            let (keys, shaders) = read(&dir);
            tracing::info!(pipelines = keys.len(), shaders = shaders.len(), "title pipelines known from earlier runs");
            book.lock().unwrap_or_else(|e| e.into_inner()).read(keys, shaders);
            loop {
                std::thread::sleep(std::time::Duration::from_secs(2));
                flush(book);
            }
        });
        spawned.ok().map(|_| book)
    })
}

/// The keys and shaders in the files in `dir`, each file cut back to its
/// last whole entry so that what is added after it can be read.
fn read(dir: &Path) -> (HashSet<[u8; 16]>, HashSet<[u8; 32]>) {
    let _ = std::fs::create_dir_all(dir);
    let mut keys = HashSet::new();
    let mut shaders = HashSet::new();
    let ends = [
        walk_shaders(dir, |_, hash, _, _| {
            shaders.insert(hash);
        }),
        // (A read that fails truncates nothing: its end is past any length.)
        walk_pipelines(dir, |_, bytes| {
            keys.extend(bytes.first_chunk::<16>().copied());
        })
        .unwrap_or(u64::MAX),
    ];
    for (file, end) in [SHADERS, PIPELINES].iter().zip(ends) {
        let path = dir.join(file);
        if std::fs::metadata(&path).is_ok_and(|m| m.len() > end)
            && let Ok(f) = std::fs::OpenOptions::new().write(true).open(&path)
        {
            let _ = f.set_len(end);
        }
    }
    (keys, shaders)
}

/// The title created a pipeline. The book is read on its own thread, so the
/// first of these does not wait for the files.
pub(super) fn note(key: &str, shaders: &[Arc<Shader>], graphics: Option<&GraphicsState>) {
    let Some(book) = book() else { return };
    if shaders.is_empty() {
        return;
    }
    let Some(id) = key_bytes(key) else { return };
    let state = graphics.map(|g| {
        let mut bytes = Vec::new();
        g.put(&mut bytes);
        bytes
    });
    book.lock().unwrap_or_else(|e| e.into_inner()).note(id, shaders, state.as_deref());
}

fn key_bytes(key: &str) -> Option<[u8; 16]> {
    if key.len() != 32 {
        return None;
    }
    let mut id = [0; 16];
    for (at, byte) in id.iter_mut().enumerate() {
        *byte = u8::from_str_radix(key.get(2 * at..2 * at + 2)?, 16).ok()?;
    }
    Some(id)
}

/// Writes what was noted.
fn flush(book: &Mutex<Book>) {
    let Some((dir, new, added)) = book.lock().unwrap_or_else(|e| e.into_inner()).take() else { return };
    for (file, bytes) in [SHADERS, PIPELINES].iter().zip(&new) {
        let written = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(dir.join(file))
            .and_then(|mut f| f.write_all(bytes));
        if let Err(e) = written {
            tracing::warn!(error = %e, file, "title pipelines not written down");
            return;
        }
    }
    tracing::info!(pipelines = added, "title pipelines written down");
}

/// Calls `f` with each container's stage, hash, place and length; where the
/// last whole one ends.
fn walk_shaders(dir: &Path, mut f: impl FnMut(u8, [u8; 32], u64, u32)) -> u64 {
    let Ok(file) = std::fs::File::open(dir.join(SHADERS)) else { return 0 };
    let len = file.metadata().map_or(0, |m| m.len());
    let mut file = std::io::BufReader::new(file);
    let mut at = 0;
    let mut head = [0u8; 37];
    while file.read_exact(&mut head).is_ok() {
        let size = u32::from_le_bytes([head[33], head[34], head[35], head[36]]);
        if at + 37 + u64::from(size) > len || file.seek_relative(i64::from(size)).is_err() {
            break;
        }
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..33]);
        f(head[0], hash, at + 37, size);
        at += 37 + u64::from(size);
    }
    at
}

/// Calls `f` with each pipeline's number and entry; where the last whole one
/// ends.
fn walk_pipelines(dir: &Path, f: impl FnMut(usize, &[u8])) -> io::Result<u64> {
    let file = match std::fs::File::open(dir.join(PIPELINES)) {
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(0),
        other => other?,
    };
    let len = file.metadata()?.len();
    // Snapshot the length: writers may append while warm workers scan.
    scan_records(BufReader::with_capacity(64 << 10, file.take(len)), len, f)
}

fn scan_records(mut reader: impl BufRead, len: u64, mut f: impl FnMut(usize, &[u8])) -> io::Result<u64> {
    let mut entry = Vec::new();
    let (mut at, mut n) = (0, 0);
    while len - at >= 4 {
        let mut head = [0; 4];
        reader.read_exact(&mut head)?;
        let size = u32::from_le_bytes(head);
        if u64::from(size) > len - at - 4 {
            break; // Torn tail: never allocate from an unchecked length.
        }
        let size = size as usize;
        if let Some(bytes) = reader.fill_buf()?.get(..size) {
            f(n, bytes);
            reader.consume(size);
        } else {
            // Only a record crossing a read boundary needs scratch space.
            entry.resize(size, 0);
            reader.read_exact(&mut entry)?;
            f(n, &entry);
        }
        at += 4 + size as u64;
        n += 1;
    }
    Ok(at)
}

/// How many pipelines are known in `dir`.
pub fn count(dir: &Path) -> usize {
    let mut n = 0;
    if walk_pipelines(dir, |_, _| n += 1).is_err() { return 0 }
    n
}

/// The key of each pipeline known in `dir`, as the early list has it.
pub fn keys(dir: &Path) -> Vec<String> {
    let mut all = Vec::new();
    if walk_pipelines(dir, |_, e| {
        all.push(e.get(..16).unwrap_or_default().iter().map(|b| format!("{b:02x}")).collect());
    }).is_err() { all.clear() }
    all
}

/// What a driver's cached pipelines depend on besides the title's: the
/// translator with its settings, and the driver.
pub fn fingerprint() -> String {
    let mut h = blake3::Hasher::new();
    let abi = super::preferred_binding_abi();
    h.update(&victory_shader::emit::with_binding_abi(abi, crate::shader_cache::translation));
    if let Some(host) = crate::host::host() {
        h.update(&host.driver().to_le_bytes());
    }
    h.update(&super::samplers::order());
    h.finalize().to_hex()[..16].to_owned()
}

/// The translations of earlier runs are in `dir` (the pipeline library is
/// not used: what is made here is the driver's to keep).
pub fn use_translations(dir: PathBuf) {
    crate::shader_cache::use_shader_cache(dir);
}

/// The translations and the host pipeline library of a run are in the cache
/// folder `shaders`'s neighbours: what [`make`] makes from now on is stored in
/// that library (`pandora preload`), which the runs load at their start.
pub fn use_library(shaders: PathBuf) {
    super::library::use_pipeline_cache(shaders.with_file_name("pipelines"));
    crate::shader_cache::use_shader_cache(shaders);
}

/// A title build owns its recipe book, observed pipeline keys and static
/// sampler order. Shader translations remain content-addressed and shared.
pub fn play_folder(shaders: &Path, build: &blake3::Hash) -> PathBuf {
    shaders.with_file_name("pipelines").join(build.to_hex().as_str())
}

/// Seed a scoped folder from the old book when the caller recognizes its
/// build. Publish the book together so an interrupted copy can be retried.
/// The legacy library is an optional shortcut and still has to pass probes.
pub fn import_legacy_play_book(shaders: &Path, build: &blake3::Hash) -> io::Result<()> {
    let scope = play_folder(shaders, build);
    let legacy = shaders.with_file_name("pipelines");
    if scope.exists() || !legacy.join(PIPELINES).is_file() || !legacy.join(SHADERS).is_file() {
        return Ok(());
    }
    let staging = tempfile::tempdir_in(&legacy)?;
    for file in [SHADERS, PIPELINES, "early-pipelines.txt", "static-samplers.txt"] {
        match std::fs::copy(legacy.join(file), staging.path().join(file)) {
            Ok(_) => {}
            Err(error) if error.kind() == io::ErrorKind::NotFound && file != SHADERS && file != PIPELINES => {}
            Err(error) => return Err(error),
        }
    }
    let archive = "host-pipelines.bin";
    let _ = std::fs::hard_link(legacy.join(archive), staging.path().join(archive));
    match std::fs::rename(staging.path(), &scope) {
        Err(_) if scope.exists() => Ok(()),
        outcome => outcome,
    }
}

pub fn use_play_library(shaders: PathBuf, build: &blake3::Hash, background_writer: bool) {
    SCOPED.store(true, Ordering::Relaxed);
    let dir = play_folder(&shaders, build);
    if background_writer {
        super::library::background_writer();
    }
    super::samplers::use_folder(dir.clone());
    super::library::use_pipeline_cache(dir);
    crate::shader_cache::use_shader_cache(shaders);
}

pub fn use_preparation_library(shaders: PathBuf, build: &blake3::Hash) {
    super::library::preparation_process();
    use_play_library(shaders, build, false);
}

pub fn accepted_archive() -> bool {
    super::library::accepted_archive()
}

/// Read the same recorded keys that game startup uses to prefetch. Missing
/// recipes stay in the total so an incomplete book cannot certify readiness.
pub fn observed(dir: &Path) -> io::Result<(Vec<Recorded>, Vec<[u8; 16]>)> {
    let wanted = match std::fs::read_to_string(dir.join("early-pipelines.txt")) {
        Ok(text) => text.lines().map(str::trim).filter_map(key_bytes).collect::<HashSet<_>>(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => HashSet::new(),
        Err(e) => return Err(e),
    };
    let mut missing = wanted;
    let mut which = Vec::new();
    let screens = super::make::screens_first() && super::make::screen_early();
    walk_pipelines(dir, |n, bytes| {
        if let Some(&key) = bytes.first_chunk::<16>()
            && (missing.remove(&key) || starts_at_creation(bytes, screens))
        {
            which.push(Recorded { index: n, mask_pixel: false, key: u128::from_be_bytes(key) });
        }
    })?;
    if !missing.is_empty() {
        // Older books kept the parent graphics description and logged uses
        // of its sample-mask twin, but did not write the twin's recipe.
        walk_pipelines(dir, |n, bytes| {
            if !missing.is_empty() && let Some(key) = masked_key(bytes) && missing.remove(&key) {
                which.push(Recorded { index: n, mask_pixel: true, key: u128::from_be_bytes(key) });
            }
        })?;
    }
    tracing::info!(
        recipes = which.len(),
        recovered_masks = which.iter().filter(|recipe| recipe.mask_pixel).count(),
        missing_recipes = missing.len(),
        "play pipeline inventory"
    );
    let mut missing: Vec<_> = missing.into_iter().collect();
    missing.sort_unstable();
    Ok((which, missing))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Recorded {
    index: usize,
    mask_pixel: bool,
    key: u128,
}

fn recipe_parts(entry: &[u8]) -> Option<(&[u8], &[u8])> {
    let (&count, body) = entry.get(16..)?.split_first()?;
    body.split_at_checked(33 * usize::from(count))
}

/// Recover a twin only when its exact legacy runtime key was observed.
fn masked_key(entry: &[u8]) -> Option<[u8; 16]> {
    if recorded_abi(entry).is_some() {
        return None;
    }
    let (stages, state) = recipe_parts(entry)?;
    if state.first() != Some(&1) {
        return None;
    }
    let mut key = blake3::Hasher::new();
    let mut masked = false;
    for stage in stages.chunks_exact(33) {
        let name = *STAGES.get(usize::from(stage[0]))?;
        let hash = blake3::Hash::from_bytes(stage[1..].try_into().ok()?).to_hex();
        key.update(name.as_bytes());
        key.update(&hash.as_bytes()[..16]);
        if name == "pixel" && !masked {
            key.update(super::MASKED_SHADER_SUFFIX.as_bytes());
            masked = true;
        }
    }
    if !masked {
        return None;
    }
    let graphics = GraphicsState::get(&state[1..])?;
    let hash = super::make::finish_key(key, BindingAbi::Legacy, Some(&graphics));
    hash.as_bytes().first_chunk::<16>().copied()
}

/// Some producers enter the runtime queue at creation, independently of
/// the used list. The serialized recipe already carries their stage hashes.
fn starts_at_creation(entry: &[u8], screens: bool) -> bool {
    let Some((stages, state)) = recipe_parts(entry) else { return false };
    if stages.chunks_exact(33).any(|s| {
        let hash: [u8; 32] = s[1..].try_into().expect("stage record length");
        super::make::scene_shader(&blake3::Hash::from_bytes(hash).to_hex()[..16])
    }) {
        return true;
    }
    screens && state.first() == Some(&1)
        && stages.chunks_exact(33).all(|s| STAGES.get(usize::from(s[0] & !STAGE_FLAGS)) != Some(&"mesh"))
        && GraphicsState::get(&state[1..]).is_some_and(|g| g.screen_pass())
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum Prepared {
    Ready,
    Skipped,
    Missing,
    Refused(&'static str, u32),
    Deferred,
    BuildFailed,
    Unstored,
    Interrupted,
}

impl RecipeReader<'_> {
    /// Replay one recipe with the runtime's builders. Each worker owns its
    /// file cursor and shares the immutable description and shader indexes.
    pub fn prepare(&mut self, recorded: Recorded, probe: bool, starting: impl FnOnce(&str)) -> (String, Prepared) {
        let key = recorded.key;
        let Some((shaders, graphics)) = self.recipe(recorded) else {
            return (format!("Recorded pipeline {key:032x}"), Prepared::Missing);
        };
        let label = if let [shader] = shaders.as_slice() && shader.stage == "compute" {
            let pass = match shader.hash.as_str() {
                "7f61193d2c0e5f22" => "Begin Update pass",
                _ => "game compute pass",
            };
            format!("Compute pipeline for the {pass} ({key:032x}, shader {})", shader.hash)
        } else {
            let pass = if shaders.iter().any(|shader| shader.stage == "mesh") {
                "mesh pass"
            } else if graphics.as_ref().is_some_and(|state| state.screen_pass()) {
                "screen pass"
            } else {
                "draw pass"
            };
            format!("Graphics pipeline for a {pass} ({key:032x})")
        };
        starting(&label);
        let pending = super::make::Pending::new(shaders, graphics);
        let prepared = if pending.left_out() || HostPipeline::shape_refusal(&pending.shaders, pending.graphics.as_deref()).is_some() {
            Prepared::Skipped
        } else {
            let _ = crate::memguard::take_deferred();
            let mut built = false;
            let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                super::library::prepare(probe, || {
                    built = HostPipeline::new(&pending.shaders, pending.graphics.as_deref()).is_some();
                    built
                })
            }));
            match result {
                Ok((true, _)) => Prepared::Ready,
                _ if probe => Prepared::Missing,
                _ if crate::memguard::take_deferred() => Prepared::Deferred,
                Ok((false, _)) if built => Prepared::Unstored,
                Ok((false, Some((stage, hr)))) => Prepared::Refused(stage, hr),
                Ok((false, None)) => Prepared::BuildFailed,
                Err(_) => Prepared::Interrupted,
            }
        };
        (label, prepared)
    }
}

/// Writes the library [`use_library`] filled.
pub fn keep_library() {
    super::library::save(true);
}

/// Makes the host pipelines of those of `which` (numbers in the file) and
/// lets each go again: the driver's cache on disk keeps them. `each` is told
/// the number before, and what came of it after: milliseconds and whether
/// there is one.
pub fn make(dir: &Path, which: &[usize], mut each: impl FnMut(usize, Option<(f64, bool)>)) {
    let which: Vec<_> = which.iter().map(|&index| Recorded { index, mask_pixel: false, key: 0 }).collect();
    let Ok(book) = RecipeBook::open(dir, &which) else { return };
    let Ok(mut reader) = book.reader() else { return };
    for recorded in which {
        if !book.entries.contains_key(&recorded.index) {
            continue;
        }
        let recipe = reader.recipe(recorded);
        each(recorded.index, None);
        let began = std::time::Instant::now();
        let made = recipe.and_then(|(shaders, graphics)| HostPipeline::new(&shaders, graphics.as_deref())).is_some();
        each(recorded.index, Some((began.elapsed().as_secs_f64() * 1e3, made)));
    }
}

type Recipe = (Vec<Arc<Shader>>, Option<Box<GraphicsState>>);

pub struct RecipeBook {
    shaders: PathBuf,
    places: HashMap<[u8; 32], (u64, u32)>,
    entries: HashMap<usize, Vec<u8>>,
}

impl RecipeBook {
    /// Index the books once for this pass. Keep source shader bytes on disk,
    /// so parallel replay only reads the containers it is about to use.
    pub fn open(dir: &Path, which: &[Recorded]) -> io::Result<Self> {
        let mut places = HashMap::new();
        walk_shaders(dir, |_, hash, at, len| {
            places.insert(hash, (at, len));
        });
        let wanted: HashSet<usize> = which.iter().map(|recipe| recipe.index).collect();
        let mut entries = HashMap::new();
        walk_pipelines(dir, |n, bytes| {
            if wanted.contains(&n) {
                entries.insert(n, bytes.to_vec());
            }
        })?;
        Ok(Self { shaders: dir.join(SHADERS), places, entries })
    }

    pub fn reader(&self) -> io::Result<RecipeReader<'_>> {
        Ok(RecipeReader { book: self, file: std::fs::File::open(&self.shaders)? })
    }
}

pub struct RecipeReader<'a> {
    book: &'a RecipeBook,
    file: std::fs::File,
}

impl RecipeReader<'_> {
    fn recipe(&mut self, recorded: Recorded) -> Option<Recipe> {
        let entry = self.book.entries.get(&recorded.index)?;
        let mut read = |hash: &[u8; 32]| {
            let &(at, len) = self.book.places.get(hash)?;
            let mut bytes = vec![0; len as usize];
            self.file.seek(SeekFrom::Start(at)).ok()?;
            self.file.read_exact(&mut bytes).ok()?;
            Some(bytes)
        };
        let preferred = super::preferred_binding_abi();
        let abi = match (preferred, recorded_abi(entry)) {
            (BindingAbi::NativeHeap, Some(abi)) => abi,
            _ => preferred,
        };
        with_binding_abi(abi, || parse(entry, &mut read)).map(|(mut shaders, graphics)| {
            if recorded.mask_pixel && let Some(pixel) = shaders.iter_mut().find(|shader| shader.stage == "pixel") {
                *pixel = pixel.masked();
            }
            (shaders, graphics)
        })
    }
}

/// The shaders and graphics states of the pipelines known in `dir` whose keys
/// `wanted` holds (as the early list writes them), in the file's order.
#[allow(clippy::type_complexity)]
pub(super) fn recipes(dir: &Path, wanted: &HashSet<String>) -> Vec<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
    let mut places = HashMap::new();
    walk_shaders(dir, |stage, hash, at, len| {
        places.insert(hash, (stage, at, len));
    });
    let Ok(mut file) = std::fs::File::open(dir.join(SHADERS)) else { return Vec::new() };
    let mut entries = Vec::new();
    // (A failed read leaves the entries read before it.)
    let _ = walk_pipelines(dir, |_, bytes| {
        let key: String = bytes.get(..16).unwrap_or_default().iter().map(|b| format!("{b:02x}")).collect();
        if wanted.contains(&key) && recorded_abi(bytes).is_none_or(|abi| abi == binding_abi()) {
            entries.push(bytes.to_vec());
        }
    });
    let mut read = |hash: &[u8; 32]| {
        let &(_, at, len) = places.get(hash)?;
        let mut bytes = vec![0; len as usize];
        file.seek(SeekFrom::Start(at)).ok()?;
        file.read_exact(&mut bytes).ok()?;
        Some(bytes)
    };
    entries.iter().filter_map(|entry| parse(entry, &mut read)).collect()
}

fn recorded_abi(entry: &[u8]) -> Option<BindingAbi> {
    let flags = *entry.get(17)?;
    (flags & ABI_KNOWN != 0).then_some(if flags & NATIVE_STAGE != 0 {
        BindingAbi::NativeHeap
    } else {
        BindingAbi::Legacy
    })
}

#[allow(clippy::type_complexity)]
fn parse(
    entry: &[u8],
    read: &mut impl FnMut(&[u8; 32]) -> Option<Vec<u8>>,
) -> Option<(Vec<Arc<Shader>>, Option<Box<GraphicsState>>)> {
    let mut rest = entry.get(16..)?;
    let (&count, after) = rest.split_first()?;
    rest = after;
    let mut shaders = Vec::new();
    for _ in 0..count {
        let (head, after) = rest.split_first_chunk::<33>()?;
        rest = after;
        let mut hash = [0; 32];
        hash.copy_from_slice(&head[1..]);
        let shader = super::shader(STAGES.get(usize::from(head[0] & !STAGE_FLAGS))?, &read(&hash)?);
        shaders.push(if head[0] & MASKED_STAGE != 0 { shader.masked() } else { shader });
    }
    let (&graphics, rest) = rest.split_first()?;
    let g = match graphics {
        0 => None,
        _ => Some(Box::new(GraphicsState::get(rest)?)),
    };
    Some((shaders, g))
}

/// Calls `$f` with each number of a graphics state but its input elements',
/// as a place of 32 bits, in one order.
macro_rules! numbers {
    ($g:expr, $f:ident) => {{
        $f!($g.blend.AlphaToCoverageEnable.0);
        $f!($g.blend.IndependentBlendEnable.0);
        for t in &mut $g.blend.RenderTarget {
            $f!(t.BlendEnable.0);
            $f!(t.LogicOpEnable.0);
            $f!(t.SrcBlend.0);
            $f!(t.DestBlend.0);
            $f!(t.BlendOp.0);
            $f!(t.SrcBlendAlpha.0);
            $f!(t.DestBlendAlpha.0);
            $f!(t.BlendOpAlpha.0);
            $f!(t.LogicOp.0);
            $f!(t.RenderTargetWriteMask);
        }
        $f!($g.sample_mask);
        $f!($g.rasterizer.FillMode.0);
        $f!($g.rasterizer.CullMode.0);
        $f!($g.rasterizer.FrontCounterClockwise.0);
        $f!($g.rasterizer.DepthBias);
        $f!($g.rasterizer.DepthClipEnable.0);
        $f!($g.rasterizer.MultisampleEnable.0);
        $f!($g.rasterizer.AntialiasedLineEnable.0);
        $f!($g.rasterizer.ForcedSampleCount);
        $f!($g.rasterizer.ConservativeRaster.0);
        $f!($g.depth.DepthEnable.0);
        $f!($g.depth.DepthWriteMask.0);
        $f!($g.depth.DepthFunc.0);
        $f!($g.depth.StencilEnable.0);
        $f!($g.depth.StencilReadMask);
        $f!($g.depth.StencilWriteMask);
        for face in [&mut $g.depth.FrontFace, &mut $g.depth.BackFace] {
            $f!(face.StencilFailOp.0);
            $f!(face.StencilDepthFailOp.0);
            $f!(face.StencilPassOp.0);
            $f!(face.StencilFunc.0);
        }
        $f!($g.strip_cut.0);
        $f!($g.topology.0);
        $f!($g.targets.NumRenderTargets);
        for format in &mut $g.targets.RTFormats {
            $f!(format.0);
        }
        $f!($g.depth_format.0);
        $f!($g.samples.Count);
        $f!($g.samples.Quality);
    }};
}

impl GraphicsState {
    /// The state as bytes.
    fn put(&self, out: &mut Vec<u8>) {
        out.push(u8::from(self.depth_bounds));
        for f in [self.rasterizer.DepthBiasClamp, self.rasterizer.SlopeScaledDepthBias] {
            out.extend(f.to_le_bytes());
        }
        let mut plain = GraphicsState {
            blend: self.blend,
            sample_mask: self.sample_mask,
            rasterizer: self.rasterizer,
            depth: self.depth,
            strip_cut: self.strip_cut,
            topology: self.topology,
            targets: self.targets,
            depth_format: self.depth_format,
            samples: self.samples,
            ..Default::default()
        };
        macro_rules! write {
            ($x:expr) => {
                out.extend(($x as u32).to_le_bytes())
            };
        }
        numbers!(plain, write);
        out.push(self.inputs.len() as u8);
        for (e, name) in self.inputs.iter().zip(&self.names) {
            let name = name.as_bytes();
            out.push(name.len() as u8);
            out.extend(name);
            for v in [
                e.SemanticIndex,
                e.Format.0 as u32,
                e.InputSlot,
                e.AlignedByteOffset,
                e.InputSlotClass.0 as u32,
                e.InstanceDataStepRate,
            ] {
                out.extend(v.to_le_bytes());
            }
        }
    }

    fn get(bytes: &[u8]) -> Option<GraphicsState> {
        let mut g = GraphicsState::default();
        let (&bounds, mut rest) = bytes.split_first()?;
        g.depth_bounds = bounds != 0;
        let mut next = || {
            let (head, after) = rest.split_first_chunk::<4>()?;
            rest = after;
            Some(u32::from_le_bytes(*head))
        };
        g.rasterizer.DepthBiasClamp = f32::from_bits(next()?);
        g.rasterizer.SlopeScaledDepthBias = f32::from_bits(next()?);
        macro_rules! read {
            ($x:expr) => {
                $x = next()? as _
            };
        }
        numbers!(g, read);
        let (&count, mut rest) = rest.split_first()?;
        let mut elements = Vec::new();
        for _ in 0..count {
            let (&len, after) = rest.split_first()?;
            let (name, after) = after.split_at_checked(usize::from(len))?;
            let (numbers, after) = after.split_first_chunk::<24>()?;
            rest = after;
            let mut v = [0u32; 6];
            for (v, b) in v.iter_mut().zip(numbers.chunks_exact(4)) {
                *v = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
            }
            elements.push((CString::new(name).ok()?, v));
        }
        g.names = elements.iter().map(|e| e.0.clone()).collect();
        g.inputs = g
            .names
            .iter()
            .zip(&elements)
            .map(|(name, (_, v))| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: v[0],
                Format: DXGI_FORMAT(v[1] as i32),
                InputSlot: v[2],
                AlignedByteOffset: v[3],
                InputSlotClass: D3D12_INPUT_CLASSIFICATION(v[4] as i32),
                InstanceDataStepRate: v[5],
            })
            .collect();
        Some(g)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn observed_counts_unique_requests_and_keeps_unrecorded_recipes_pending() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        assert_eq!(observed(dir).unwrap(), (vec![], vec![]));
        let ids = [[0x11u8; 16], [0x22; 16], [0x33; 16], [0x44; 16]];
        let mut book = Vec::new();
        for id in &ids[..3] {
            book.extend_from_slice(&16u32.to_le_bytes());
            book.extend_from_slice(id);
        }
        std::fs::write(dir.join(PIPELINES), book).unwrap();
        let key = |n: usize| format!("{:032x}", u128::from_be_bytes(ids[n]));
        std::fs::write(
            dir.join("early-pipelines.txt"),
            format!("{}\n{}\n{}\n{}\n", key(2), key(0), key(2), key(3)),
        ).unwrap();
        assert_eq!(observed(dir).unwrap(), (vec![
            Recorded { index: 0, mask_pixel: false, key: u128::from_be_bytes(ids[0]) },
            Recorded { index: 2, mask_pixel: false, key: u128::from_be_bytes(ids[2]) },
        ], vec![ids[3]]));
        assert_ne!(play_folder(&dir.join("shaders"), &blake3::hash(b"a")),
                   play_folder(&dir.join("shaders"), &blake3::hash(b"b")));
    }

    #[test]
    fn observed_recovers_only_the_requested_legacy_masked_twin() {
        let temp = tempfile::tempdir().unwrap();
        let dir = temp.path();
        let vs = super::super::shader("vertex", b"fixture vertex");
        let ps = super::super::shader("pixel", b"fixture pixel");
        let graphics = GraphicsState::default();
        let mut book = Book::new(dir.to_path_buf());
        book.read(HashSet::new(), HashSet::new());
        let mut state = Vec::new();
        graphics.put(&mut state);
        let parent = [0x12; 16];
        book.note(parent, &[vs.clone(), ps.clone()], Some(&state));
        flush(&Mutex::new(book));

        assert_eq!(observed(dir).unwrap(), (vec![], vec![]));
        let twin = super::super::make::Pending::new(vec![vs, ps.masked()], Some(Box::new(graphics)));
        std::fs::write(dir.join("early-pipelines.txt"), twin.key()).unwrap();
        let (recipes, missing) = observed(dir).unwrap();
        assert!(missing.is_empty());
        assert_eq!(recipes, vec![
            Recorded { index: 0, mask_pixel: true, key: u128::from_str_radix(twin.key(), 16).unwrap() },
        ]);
        let book = RecipeBook::open(dir, &recipes).unwrap();
        let mut first = book.reader().unwrap();
        let mut second = book.reader().unwrap();
        let (a, _) = first.recipe(recipes[0]).expect("first worker can load the exact twin");
        let (b, _) = second.recipe(recipes[0]).expect("second cursor can load the same record");
        assert!(a[1].masked && b[1].masked);
        assert_eq!(a[1].hash, b[1].hash);
    }

    #[test]
    fn a_state_comes_back_as_it_was() {
        let mut g = GraphicsState { sample_mask: 7, depth_bounds: true, ..Default::default() };
        g.rasterizer.DepthBias = -3;
        g.rasterizer.SlopeScaledDepthBias = 1.25;
        g.blend.RenderTarget[3].RenderTargetWriteMask = 5;
        g.depth.StencilReadMask = 9;
        g.targets.NumRenderTargets = 2;
        g.targets.RTFormats[1] = DXGI_FORMAT_R8_UNORM;
        g.depth_format = DXGI_FORMAT_D32_FLOAT;
        g.names = vec![CString::new("POSITION").unwrap(), CString::new("T").unwrap()];
        g.inputs = g
            .names
            .iter()
            .enumerate()
            .map(|(n, name)| D3D12_INPUT_ELEMENT_DESC {
                SemanticName: PCSTR(name.as_ptr().cast()),
                SemanticIndex: n as u32,
                Format: DXGI_FORMAT_R32G32_FLOAT,
                InputSlot: 2,
                AlignedByteOffset: D3D12_APPEND_ALIGNED_ELEMENT,
                InputSlotClass: D3D12_INPUT_CLASSIFICATION_PER_INSTANCE_DATA,
                InstanceDataStepRate: 4,
            })
            .collect();
        let mut bytes = Vec::new();
        g.put(&mut bytes);
        let back = GraphicsState::get(&bytes).expect("whole");
        assert_eq!(back.describe(), g.describe());
        assert!(GraphicsState::get(&bytes[..bytes.len() - 1]).is_none());
        assert!(GraphicsState::get(&bytes[..9]).is_none());
    }

    #[test]
    fn streamed_records_match_whole_records_at_every_truncation() {
        let records: [&[u8]; 5] = [b"", b"abc", &[42; 173], b"", b"last"];
        let full: Vec<u8> = records.iter().flat_map(|r| {
            (r.len() as u32).to_le_bytes().into_iter().chain(r.iter().copied())
        }).chain(u32::MAX.to_le_bytes()).collect();
        for cap in [1, 4, 17, 256] {
            for len in 0..=full.len() {
                let mut end = 0;
                let want = records.iter().take_while(|r| {
                    if end + 4 + r.len() > len { return false }
                    end += 4 + r.len(); true
                }).count();
                let mut count = 0;
                let actual = scan_records(BufReader::with_capacity(cap, &full[..len]), len as u64, |i, row| {
                    assert_eq!(i, count);
                    assert_eq!(row, records[i]);
                    count += 1;
                }).unwrap();
                assert_eq!((actual, count), (end as u64, want));
            }
        }
        // A short read of a length-validated record is an I/O error, not a
        // torn-tail offset that book() is allowed to truncate the file to.
        assert!(scan_records(BufReader::new(&full[..7]), 17, |_, _| ()).is_err());
    }

    #[test]
    fn a_torn_end_is_not_read() {
        let dir = std::env::temp_dir().join(format!("victory-known-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut bytes = Vec::new();
        for n in 0..3u8 {
            bytes.extend(20u32.to_le_bytes());
            bytes.extend([n; 20]);
        }
        std::fs::write(dir.join(PIPELINES), &bytes[..bytes.len() - 5]).unwrap();
        assert_eq!(count(&dir), 2);
        assert_eq!(keys(&dir)[1], "01".repeat(16));
        assert_eq!(walk_pipelines(&dir, |_, _| ()).unwrap(), 48);
        let mut shader = vec![5u8];
        shader.extend([9; 32]);
        shader.extend(4u32.to_le_bytes());
        shader.extend([1, 2, 3, 4]);
        let one = shader.len() as u64;
        shader.extend_from_slice(&shader.clone()[..20]);
        std::fs::write(dir.join(SHADERS), &shader).unwrap();
        let mut seen = Vec::new();
        assert_eq!(walk_shaders(&dir, |stage, hash, at, len| seen.push((stage, hash[0], at, len))), one);
        assert_eq!(seen, [(5, 9, 37, 4)]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    fn scratch(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("victory-known-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn what_waited_is_noted_against_the_files() {
        let dir = scratch("waited");
        let a = super::super::shader("pixel", b"known test a");
        let b = super::super::shader("pixel", b"known test b");
        let mut book = Book::new(dir.clone());
        book.note([1; 16], std::slice::from_ref(&a), None);
        book.note([2; 16], &[a.clone(), b.clone()], Some(&[7, 8]));
        book.note([2; 16], &[a.clone(), b.clone()], Some(&[7, 8]));
        book.note([3; 16], &[], None);
        assert!(book.take().is_none());
        let mut shader = vec![1u8];
        shader.extend(blake3::hash(&a.container).as_bytes());
        shader.extend((a.container.len() as u32).to_le_bytes());
        shader.extend_from_slice(&a.container);
        std::fs::write(dir.join(SHADERS), &shader).unwrap();
        let mut entry = 17u32.to_le_bytes().to_vec();
        entry.extend([1; 16]);
        entry.push(0);
        std::fs::write(dir.join(PIPELINES), &entry).unwrap();
        let (keys, shaders) = read(&dir);
        book.read(keys, shaders);
        assert!(book.waiting.is_empty());
        let (_, new, added) = book.take().expect("one new pipeline");
        assert_eq!(added, 1);
        assert_eq!(new[0].len(), 37 + b.container.len());
        assert_eq!(&new[0][1..33], blake3::hash(&b.container).as_bytes());
        assert_eq!(&new[1][4..20], &[2; 16]);
        assert_eq!(&new[1][new[1].len() - 3..], &[1, 7, 8]);
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_torn_end_is_cut_before_anything_is_added() {
        let dir = scratch("cut");
        let mut bytes = Vec::new();
        for n in 0..2u8 {
            bytes.extend(20u32.to_le_bytes());
            bytes.extend([n; 20]);
        }
        std::fs::write(dir.join(PIPELINES), &bytes[..bytes.len() - 5]).unwrap();
        let c = super::super::shader("pixel", b"known test c");
        let mut book = Book::new(dir.clone());
        book.note([9; 16], &[c], None);
        let (known, shaders) = read(&dir);
        book.read(known, shaders);
        flush(&Mutex::new(book));
        assert_eq!(count(&dir), 2);
        assert_eq!(keys(&dir)[1], "09".repeat(16));
        assert_eq!(walk_shaders(&dir, |_, _, _, _| ()), 37 + 12);
        let _ = std::fs::remove_dir_all(&dir);
    }
}
