//! Translated shaders kept on disk (decision 0003): under the configured
//! cache folder, keyed by the container's content and by the translator
//! (the BLAKE3 of its sources) and its settings, so a changed translator
//! never serves an old translation. Entries go through
//! `victory-pipeline`'s content-addressed cache, which writes them
//! atomically; an entry that does not read back is translated again.
//!
//! The entry is our own encoding of [`HostShader`]: a field added to it
//! must be added to `encode` and `decode` too (entries of older builds
//! are ignored anyway).

use std::path::PathBuf;
use std::sync::{Condvar, Mutex, OnceLock};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use victory_pipeline::{Cache, CacheKey, Converter};
use victory_shader::emit::{HostShader, StaticSampler, UserData};
use victory_shader::resource::RootIndexedView;
use victory_shader::{HwStage, RootType};

static CACHE: OnceLock<Cache> = OnceLock::new();
static HITS: AtomicU64 = AtomicU64::new(0);
static MISSES: AtomicU64 = AtomicU64::new(0);

/// Keeps translated shaders in `dir` from now on.
pub fn use_shader_cache(dir: PathBuf) {
    #[cfg(windows)]
    crate::pipeline::samplers::use_folder(dir.with_file_name("pipelines"));
    match Cache::open(dir) {
        Ok(cache) => {
            let _ = CACHE.set(cache);
        }
        Err(e) => tracing::warn!(error = %e, "no shader cache"),
    }
}

/// Shaders found in the cache and translated since the start.
pub(crate) fn counts() -> (u64, u64) {
    (HITS.load(Ordering::Relaxed), MISSES.load(Ordering::Relaxed))
}

/// The switches that pick the form of a translation, by name and value in its
/// key. Without them there, a run with `VICTORY_WAVE_WIDE=0` was served the
/// translations an earlier run of the same executable had cached with the
/// switch unset. Runs with `VICTORY_LOOPS_WAVE=0`, `VICTORY_LDS_FIRST_INIT=0`
/// (the water light's tests, #739), `VICTORY_LDS_INIT_HOIST=0`,
/// `VICTORY_HDR_CLAMP=0` or `VICTORY_SAMPLED_MARKS=1` still were. The other switches the translator reads are in the key another way or
/// change no translation: the tests check each of them.
const KEYED: [&str; 48] = [
    "VICTORY_WAVE_WIDE",
    "VICTORY_SCALAR_SPLITS",
    "VICTORY_WATER_VOLUME_PORTALS",
    "VICTORY_WAVE_DEEP_SKIPS",
    "VICTORY_WAVE_OWN_BITS",
    "VICTORY_WAVE_LOCAL",
    "VICTORY_LDS_WRITE_ONLY_OK",
    "VICTORY_LDS_LAST_RESORT",
    "VICTORY_WAVE_WIDE_FALLBACK",
    "VICTORY_WAVE_WIDE_FALLBACK_SKIP",
    "VICTORY_F16_NEAREST",
    "VICTORY_FILTER_3D",
    "VICTORY_HELPER_OWN",
    "VICTORY_FIRSTLANE_OWN",
    "VICTORY_FIRST_HALF",
    "VICTORY_STRICT_JOINS",
    "VICTORY_UNIFORM_LOADS",
    "VICTORY_MESH_OUTPUT_STRICT",
    "VICTORY_BVH_FENCES",
    "VICTORY_BVH_BOUNDS",
    "VICTORY_BVH_MISS",
    "VICTORY_NAN_SCRUB",
    "VICTORY_MEMORY_NEAR",
    "VICTORY_MESH_LINK",
    "VICTORY_QUAD_DIVERGENT",
    "VICTORY_THREAD_TICKET",
    "VICTORY_LDS_LOOP_ATOMICS",
    "VICTORY_LDS_BOUNDS",
    "VICTORY_LDS_BOUNDS_EXEMPT",
    "VICTORY_LDS_MESH_FREE",
    "VICTORY_RAW_HIGH",
    "VICTORY_LOOPS_WAVE",
    "VICTORY_LDS_FIRST_INIT",
    "VICTORY_LDS_INIT_HOIST",
    "VICTORY_HDR_CLAMP",
    "VICTORY_SAMPLED_MARKS",
    "VICTORY_SAFE_SINGLE_WAVE",
    "VICTORY_CODE_TABLE_AFTER",
    "VICTORY_WAVE_FOLDED",
    "VICTORY_WAVE_FOLDED_ONLY",
    "VICTORY_WAVE_FOLDED_SKIP",
    "VICTORY_WAVE_PAIR",
    "VICTORY_WAVE_PAIR_NOT",
    "VICTORY_MINMAX_NONZERO",
    "VICTORY_MED3_CLAMP",
    "VICTORY_LEGACY_FMA",
    "VICTORY_MASKED_BRANCH",
    "VICTORY_CBV_WINDOWS",
];

/// What identifies a translation beside its container: the translator
/// (the BLAKE3 of its sources, `build.rs`), the settings it runs with, and
/// what it was told of the host. Not our executable: a rebuild of anything
/// else used to translate every shader again.
fn build(primary: bool) -> [u8; 32] {
    // The view heap's null slot differs by host GPU: a translation cached
    // without the clamp must not be served (`host_settings` below).
    crate::descriptor::host::probe_view_limit();
    let abi = victory_shader::emit::binding_abi();
    let native = abi == victory_shader::emit::BindingAbi::NativeHeap;
    static FIXED: [OnceLock<Vec<u8>>; 4] = [const { OnceLock::new() }; 4];
    let fixed = FIXED[2 * usize::from(native) + usize::from(primary)].get_or_init(|| {
        let limit = victory_shader::emit::loop_limit();
        if limit != victory_shader::emit::DEFAULT_LOOP_LIMIT {
            tracing::warn!(
                limit,
                "VICTORY_SHADER_LOOP_LIMIT: translated loops stop sooner"
            );
        }
        let translator = if native {
            env!("VICTORY_TRANSLATOR_NATIVE")
        } else if primary {
            env!("VICTORY_TRANSLATOR")
        } else {
            env!("VICTORY_TRANSLATOR_LEGACY")
        };
        let mut bytes = translator.as_bytes().to_vec();
        bytes.extend_from_slice(&limit.to_le_bytes());
        // Which group barriers wait is part of the translation too.
        bytes.push(victory_shader::emit::group_sync());
        // So are the switches that pick the form of a translation ([`KEYED`]).
        for name in KEYED {
            bytes.extend_from_slice(name.as_bytes());
            append_setting_value(&mut bytes, std::env::var_os(name).as_deref());
        }
        // Keep the existing key for the miss-only translations.
        if victory_shader::emit::bvh_miss() {
            bytes.extend_from_slice(b"rays miss every node\0");
        }
        // So is whether pixel programs keep the console's early depth test
        // (`VICTORY_EARLY_DEPTH=1`): only while it is on, so that the
        // translations cached without it are still served without it.
        if victory_shader::emit::early_depth() {
            tracing::info!(
                "VICTORY_EARLY_DEPTH=1: pixel programs whose console code tests depth before them get the host's early depth-stencil test"
            );
            bytes.extend_from_slice(b"VICTORY_EARLY_DEPTH=1");
            bytes.push(0);
        }
        // And the NaN scrub (`VICTORY_NAN_SCRUB=1`), only while it is on, as above.
        if std::env::var_os("VICTORY_NAN_SCRUB").is_some_and(|v| v == "1") {
            bytes.extend_from_slice(b"VICTORY_NAN_SCRUB=1");
            bytes.push(0);
        }
        // And sampled-slot marks (`VICTORY_SAMPLED_MARKS=1`): shaders translated
        // with root UAV `u251` (`SLOT_SAMPLED`) must never be served when the
        // switch is off, or `draw` leaves the root UAV unbound and the GPU faults.
        if victory_shader::emit::sampled_marks_on() {
            bytes.extend_from_slice(b"VICTORY_SAMPLED_MARKS=1");
            bytes.push(0);
        }
        // And which clean-up passes ran over the translated code.
        bytes.extend_from_slice(&victory_shader::emit::shader_opt().to_le_bytes());
        // Ray-tracing node tests answering no hit (`VICTORY_BVH_NO_HIT=1`,
        // opt-in; off by default).
        // Keyed only when active so default full-traversal caches stay valid.
        if victory_shader::emit::bvh_no_hit() {
            bytes.extend_from_slice(b"VICTORY_BVH_NO_HIT=1\0");
        }
        // Renderer port 5 (`VICTORY_PORT_CBV=1`): constant buffers read as raw
        // bytes. Only when on, so the translations cached without it keep
        // their key.
        if primary || victory_shader::emit::port_constants_raw() {
            bytes.extend_from_slice(b"VICTORY_PORT_CBV=1");
        }
        if primary {
            bytes.extend_from_slice(b"VICTORY_UNIFIED=1\0");
        }
        // Descriptors resolved on the GPU: tables read through their records.
        if victory_shader::emit::gpu_descriptors() {
            bytes.extend_from_slice(b"VICTORY_GPU_DESCRIPTORS=1\0");
        }
        bytes
    });
    let mut hash = blake3::Hasher::new();
    hash.update(fixed);
    for value in victory_shader::emit::host_settings() {
        hash.update(&value.to_le_bytes());
    }
    hash.update(abi.cache_tag());
    *hash.finalize().as_bytes()
}

/// Unset can select a built-in policy while an explicitly empty value opts out.
/// Encode presence separately. Environment values cannot contain a NUL.
fn append_setting_value(bytes: &mut Vec<u8>, value: Option<&std::ffi::OsStr>) {
    bytes.push(b'=');
    bytes.push(u8::from(value.is_some()));
    if let Some(value) = value {
        bytes.extend_from_slice(value.as_encoded_bytes());
    }
    bytes.push(0);
}

/// What tells one set of translations from another ([`build`]).
pub(crate) fn translation() -> [u8; 32] {
    build(victory_shader::emit::constants_primary())
}

/// Puts the translation of `container` into the cache before any title asks
/// for it (`victory shaders`): whether it was there already, or why it does
/// not translate. The host is opened first, as a run does: what the card
/// can do decides the form of some programs.
pub fn precompile(container: &[u8]) -> Result<bool, String> {
    let _ = crate::host::host();
    let misses = MISSES.load(Ordering::Relaxed);
    victory_shader::emit::with_binding_abi(crate::pipeline::preferred_binding_abi(), || host_shader(container))?;
    // (Counts other threads' misses too: the caller only adds them up.)
    Ok(MISSES.load(Ordering::Relaxed) == misses)
}

/// Compatibility for the launcher, including driver-owned work that may
/// need rebuilding even when the translated DXIL itself can be reused.
#[cfg(windows)]
pub fn preparation_profile() -> Option<[u8; 32]> {
    let host = crate::host::host()?;
    let mut hash = blake3::Hasher::new();
    for id in host.adapter_identity()? {
        hash.update(&id.to_le_bytes());
    }
    hash.update(&host.driver().to_le_bytes());
    for abi in [victory_shader::emit::BindingAbi::Legacy, crate::pipeline::preferred_binding_abi()] {
        victory_shader::emit::with_binding_abi(abi, || {
            hash.update(&build(false));
            hash.update(&build(true));
        });
    }
    if crate::dxr::engine::shadows_available() {
        hash.update(b"engine shadow scenes");
    }
    Some(*hash.finalize().as_bytes())
}

/// Check the exact standalone translation precompile and play share.
/// Use the runtime decoder so a truncated or incompatible entry is missing.
#[cfg(windows)]
pub fn preparation_ready(container: &[u8]) -> bool {
    let Some(cache) = CACHE.get() else { return false };
    let key = victory_shader::emit::with_binding_abi(crate::pipeline::preferred_binding_abi(), || {
        TranslationRoute::for_container(container).ok().map(|route| plain_build(container, route))
    });
    let Some(key) = key else { return false };
    let input = [&key[..], container].concat();
    let converter = Translate {
        translate: |_: &[u8]| Err("cache probe".to_owned()),
        produced: Mutex::new(None),
    };
    let key = CacheKey::new(&converter, &input);
    read_translation(&cache.path_for(&key)).is_some_and(|shader| usable(&shader))
}

/// Translations the pipeline workers run at once, when
/// `VICTORY_TRANSLATE_JOBS` is set: `n`, or `auto` for the host's
/// processors less the title's (an Xbox Series title has 7 cores, 14
/// threads), at least one. Unset, the workers translate as many as they
/// are. The title's own threads never wait here: a draw that asks for a
/// shader first translates it at once.
const TITLE_THREADS: usize = 14;

struct Turns {
    limit: usize,
    busy: Mutex<usize>,
    free: Condvar,
}

struct Turn<'a>(&'a Turns);

impl Turns {
    fn new(limit: usize) -> Self {
        Self { limit: limit.max(1), busy: Mutex::new(0), free: Condvar::new() }
    }

    fn take(&self) -> Turn<'_> {
        let mut busy = self.busy.lock().unwrap_or_else(|e| e.into_inner());
        while *busy >= self.limit {
            busy = self.free.wait(busy).unwrap_or_else(|e| e.into_inner());
        }
        *busy += 1;
        Turn(self)
    }
}

impl Drop for Turn<'_> {
    fn drop(&mut self) {
        *self.0.busy.lock().unwrap_or_else(|e| e.into_inner()) -= 1;
        self.0.free.notify_one();
    }
}

/// A turn to translate when this is a pipeline worker (`pipeline::make`)
/// and `VICTORY_TRANSLATE_JOBS` asks for a limit.
fn worker_turn() -> Option<Turn<'static>> {
    static TURNS: OnceLock<Option<Turns>> = OnceLock::new();
    if !std::thread::current().name().is_some_and(|n| n.starts_with("victory-pipelines-")) {
        return None;
    }
    let turns = TURNS.get_or_init(|| {
        let asked = std::env::var("VICTORY_TRANSLATE_JOBS").ok()?;
        let processors = std::thread::available_parallelism().map_or(2, |n| n.get());
        let limit = match asked.trim() {
            "auto" => processors.saturating_sub(TITLE_THREADS),
            n => n.parse().ok()?,
        };
        tracing::info!(limit = limit.max(1), "translations at once on the pipeline workers");
        Some(Turns::new(limit))
    });
    turns.as_ref().map(Turns::take)
}

/// The translation of a console shader container, from the cache when
/// there is one.
pub(crate) fn host_shader(container: &[u8]) -> Result<HostShader, String> {
    shader_variant(container, None)
}

pub(crate) enum MeshLink<'a> {
    Pixel { masked: bool },
    Mesh(Option<&'a [u8]>),
}

pub(crate) fn linked_shader(container: &[u8], link: MeshLink<'_>) -> Result<HostShader, String> {
    shader_variant(container, Some(link))
}

/// The translation of a pixel shader container for draws under the
/// console's sample mask (`victory_shader::emit::with_pixel_mask`), cached
/// apart from its plain one.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn host_shader_masked(container: &[u8]) -> Result<HostShader, String> {
    shader_variant_as(container, None, true)
}

fn shader_variant(container: &[u8], link: Option<MeshLink<'_>>) -> Result<HostShader, String> {
    shader_variant_as(container, link, false)
}

fn variant_masked(link: Option<&MeshLink<'_>>, masked: bool) -> bool {
    masked || matches!(link, Some(MeshLink::Pixel { masked: true }))
}

fn variant_key(
    base: [u8; 32],
    link: Option<&MeshLink<'_>>,
    masked: bool,
) -> [u8; 32] {
    let masked = variant_masked(link, masked);
    let mut key = base;
    if let Some(link) = link {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        match link {
            MeshLink::Pixel { .. } => {
                hasher.update(b"linked pixel");
            }
            MeshLink::Mesh(pixel) => {
                hasher.update(b"linked mesh");
                if let Some(pixel) = pixel {
                    hasher.update(pixel);
                }
            }
        }
        key = *hasher.finalize().as_bytes();
    }
    if masked {
        let mut hasher = blake3::Hasher::new();
        hasher.update(&key);
        hasher.update(b"pixel-mask");
        key = *hasher.finalize().as_bytes();
    }
    key
}

fn shader_variant_as(container: &[u8], link: Option<MeshLink<'_>>, masked: bool) -> Result<HostShader, String> {
    let masked = variant_masked(link.as_ref(), masked);
    use victory_shader::emit;
    let route = TranslationRoute::for_container(container)?;
    // (The container's name as run logs give it, for the settings that name programs.)
    let translate = |c: &[u8]| {
        let _turn = worker_turn();
        let hash = blake3::hash(c).to_hex();
        let run = || match &link {
            None => match route {
                TranslationRoute::Ordinary => emit::translate(c),
                #[cfg(windows)]
                TranslationRoute::EngineShadow(walks) => emit::translate_engine_shadow(c, walks),
                #[cfg(windows)]
                TranslationRoute::NativeProbe => emit::translate_native_probe(c),
                #[cfg(windows)]
                TranslationRoute::NativeSurface => emit::translate_surface_sixth(c),
                #[cfg(windows)]
                TranslationRoute::SurfaceVisibility => emit::translate_surface_visibility(c),
            },
            Some(MeshLink::Pixel { .. }) => emit::link_pixel(c),
            Some(MeshLink::Mesh(pixel)) => emit::link_mesh(c, *pixel),
        };
        emit::with_program(&hash[..16], || {
            let out = if masked { emit::with_pixel_mask(run) } else { run() };
            // (The programs still held to their header's LDS size, to find the face ones
            // missing from the exempt list.)
            #[cfg(feature = "diagnostics")]
            if emit::lds_clamped() > 0 {
                tracing::info!(
                    shader = %&hash[..16],
                    accesses = emit::lds_clamped(),
                    mesh = emit::lds_clamped_mesh(),
                    "LDS bounds kept"
                );
            }
            out
        })
        .map_err(|e| e.to_string())
    };
    let mut key = variant_key(plain_build(container, route), link.as_ref(), masked);
    if emit::bvh_visit_audit_on() {
        let hash = blake3::hash(container).to_hex();
        if emit::bvh_visit_audit_for(&hash[..16]) {
            let mut hasher = blake3::Hasher::new();
            hasher.update(&key);
            hasher.update(b"shadow BVH visit counters v1");
            key = *hasher.finalize().as_bytes();
        }
    }
    let shader = match CACHE.get() {
        Some(cache) => cached(cache, &key, container, translate),
        None => translate(container),
    }?;
    // Its static samplers into the list every process makes them from.
    #[cfg(windows)]
    crate::pipeline::samplers::know(&shader.static_samplers);
    Ok(shader)
}

#[derive(Clone, Copy)]
enum TranslationRoute {
    Ordinary,
    #[cfg(windows)]
    EngineShadow(usize),
    #[cfg(windows)]
    NativeProbe,
    #[cfg(windows)]
    NativeSurface,
    #[cfg(windows)]
    SurfaceVisibility,
}

impl TranslationRoute {
    fn for_container(container: &[u8]) -> Result<Self, String> {
        #[cfg(windows)]
        {
            use victory_shader::emit;
            let hash = blake3::hash(container).to_hex();
            let program = &hash[..16];
            let native_scenes = emit::binding_abi() == emit::BindingAbi::NativeHeap
                && crate::dxr::native::engine::published_scenes();
            return Self::for_program(program, native_scenes);
        }
        #[cfg(not(windows))]
        {
            let _ = container;
            Ok(Self::Ordinary)
        }
    }

    #[cfg(windows)]
    fn for_program(program: &str, native_scenes: bool) -> Result<Self, String> {
        if !victory_shader::emit::engine_surface_visibility_views(program).is_empty() {
            return if native_scenes {
                Ok(Self::SurfaceVisibility)
            } else {
                Err("Surface visibility requires inline DXR and the native descriptor heap".into())
            };
        }
        if !victory_shader::emit::engine_probe_views(program).is_empty() {
            return if native_scenes {
                Ok(Self::NativeProbe)
            } else {
                Err("Indirect probe tracing requires inline DXR and the native descriptor heap".into())
            };
        }
        if program == victory_shader::emit::SURFACE_TRACE {
            // The engine publishes scene cells instead of the address
            // directory used by the software surface walk.
            return if native_scenes {
                Ok(Self::NativeSurface)
            } else {
                Err("Surface tracing requires inline DXR and the native descriptor heap".into())
            };
        }
        let scenes = crate::dxr::engine::shadow_views(program).len();
        if scenes != 0 {
            return if native_scenes {
                Ok(Self::EngineShadow(scenes))
            } else {
                Err("Shadow tracing requires inline DXR and the native descriptor heap".into())
            };
        }
        Ok(Self::Ordinary)
    }
}

fn plain_build(container: &[u8], route: TranslationRoute) -> [u8; 32] {
    use victory_shader::emit;
    let key = build(emit::constants_primary() && emit::may_use_primary_constants(container));
    let tag: &[u8] = match route {
        TranslationRoute::Ordinary => return key,
        #[cfg(windows)]
        TranslationRoute::EngineShadow(_) => b"engine shadow scenes",
        #[cfg(windows)]
        TranslationRoute::NativeProbe => b"native indirect probe scene",
        #[cfg(windows)]
        TranslationRoute::NativeSurface => b"native surface scene interface",
        #[cfg(windows)]
        TranslationRoute::SurfaceVisibility => b"native surface visibility scenes",
    };
    let mut hasher = blake3::Hasher::new();
    hasher.update(&key);
    hasher.update(tag);
    *hasher.finalize().as_bytes()
}

/// The cache entry's converter: the build and the container in, the
/// encoded translation out, retaining the shader for the caller.
struct Translate<F> {
    translate: F,
    produced: Mutex<Option<HostShader>>,
}

impl<F: Fn(&[u8]) -> Result<HostShader, String> + Send + Sync> Converter for Translate<F> {
    fn id(&self) -> &'static str {
        "shader.dxil"
    }
    fn version(&self) -> u32 {
        // The build fingerprint in the input does the versioning.
        1
    }
    fn convert(&self, input: &[u8]) -> anyhow::Result<Vec<u8>> {
        let shader = (self.translate)(&input[32..]).map_err(anyhow::Error::msg)?;
        let encoded = encode(&shader);
        *self.produced.lock().unwrap_or_else(|e| e.into_inner()) = Some(shader);
        Ok(encoded)
    }
}

fn read_translation(path: &std::path::Path) -> Option<HostShader> {
    decode(&std::fs::read(path).ok()?)
}

fn usable(shader: &HostShader) -> bool {
    victory_shader::emit::sampled_marks_on() || !shader.root_uavs.contains(&victory_shader::emit::SLOT_SAMPLED)
}

fn cached(
    cache: &Cache,
    build: &[u8; 32],
    container: &[u8],
    translate: impl Fn(&[u8]) -> Result<HostShader, String> + Send + Sync,
) -> Result<HostShader, String> {
    let input = [&build[..], container].concat();
    let mut converter = Translate {
        translate,
        produced: Mutex::new(None),
    };
    let key = CacheKey::new(&converter, &input);
    let path = cache.path_for(&key);
    if let Some(mut shader) = read_translation(&path) {
        if usable(&shader) {
            if matches!(shader.stage, HwStage::Vs | HwStage::Ps | HwStage::Ms) {
                victory_shader::emit::refresh_cached_psv(&mut shader.dxil);
            }
            HITS.fetch_add(1, Ordering::Relaxed);
            tracing::debug!(path = %path.display(), "shader from the cache");
            return Ok(shader);
        }
        tracing::debug!(path = %path.display(), "shader cache entry carries SLOT_SAMPLED while disabled; translating again");
        #[cfg(windows)]
        if crate::pipeline::library::probing() {
            return Err("Translation is missing from this cache".to_owned());
        }
        let _ = std::fs::remove_file(&path);
    }

    #[cfg(windows)]
    if crate::pipeline::library::probing() {
        return Err("Translation is missing from this cache".to_owned());
    }
    let published = cache.convert_and_store(&key, &converter, &input);
    if let Some(shader) = converter.produced.get_mut().unwrap_or_else(|e| e.into_inner()).take() {
        MISSES.fetch_add(1, Ordering::Relaxed);
        match published {
            Ok(()) => tracing::debug!(path = %path.display(), "shader translated and cached"),
            Err(error) => tracing::debug!(path = %path.display(), %error, "shader translated, cache write failed"),
        }
        return Ok(shader);
    }
    Err(format!("{:#}", published.expect_err("successful conversion retains its shader")))
}

const MAGIC: &[u8; 4] = b"VSH1";
const STAGES: [HwStage; 8] = [
    HwStage::Ls,
    HwStage::Hs,
    HwStage::Es,
    HwStage::Gs,
    HwStage::Vs,
    HwStage::Ps,
    HwStage::Ms,
    HwStage::Cs,
];

fn root_code(r: RootType) -> u32 {
    match r {
        RootType::Constants => 0,
        RootType::Descriptor => 1,
        RootType::Table => 2,
        RootType::ImmediateSampler => 3,
        RootType::ResourceHeap => 4,
        RootType::SamplerHeap => 5,
        RootType::Other(x) => 6 + x,
    }
}

fn root_type(code: u32) -> RootType {
    match code {
        0 => RootType::Constants,
        1 => RootType::Descriptor,
        2 => RootType::Table,
        3 => RootType::ImmediateSampler,
        4 => RootType::ResourceHeap,
        5 => RootType::SamplerHeap,
        x => RootType::Other(x - 6),
    }
}

/// Exact VSH1 serialized size: ten fixed words, byte payloads and records.
fn encoded_len(s: &HostShader) -> usize {
    40 + s.dxil.len()
        + 16 * s.user_data.len()
        + 16 * s.samplers.len()
        + 40 * s.static_samplers.len()
        + s.root_cbvs.len()
        + s.root_srvs.len()
        + s.root_uavs.len()
        + 20 * s.root_indexed_views.len()
}

/// Little-endian words and length-prefixed lists.
fn encode(s: &HostShader) -> Vec<u8> {
    // Allocate once; avoid growing and copying a potentially large DXIL
    // payload when its metadata is appended.
    let mut out = Vec::with_capacity(encoded_len(s));
    out.extend_from_slice(MAGIC);
    let word = |out: &mut Vec<u8>, v: u32| out.extend(v.to_le_bytes());
    let stage = STAGES.iter().position(|&x| x == s.stage).unwrap_or(0) as u32;
    word(&mut out, stage);
    word(&mut out, s.dxil.len() as u32);
    out.extend(&s.dxil);
    word(&mut out, s.user_data.len() as u32);
    for u in &s.user_data {
        for v in [u.index, u32::from(u.slot), root_code(u.root), u.dword] {
            word(&mut out, v);
        }
    }
    word(&mut out, s.samplers.len() as u32);
    for sampler in &s.samplers {
        for &v in sampler {
            word(&mut out, v);
        }
    }
    word(&mut out, s.static_samplers.len() as u32);
    for t in &s.static_samplers {
        let [u, v, w] = t.address;
        let words = [
            t.filter,
            u,
            v,
            w,
            t.mip_lod_bias.to_bits(),
            t.max_anisotropy,
            t.comparison,
            t.border,
            t.min_lod.to_bits(),
            t.max_lod.to_bits(),
        ];
        for v in words {
            word(&mut out, v);
        }
    }
    for slots in [&s.root_cbvs, &s.root_srvs, &s.root_uavs] {
        word(&mut out, slots.len() as u32);
        out.extend(slots);
    }
    word(&mut out, s.root_indexed_views.len() as u32);
    for view in &s.root_indexed_views {
        for value in [
            u32::from(view.table_slot),
            u32::from(view.constant_slot),
            view.constant_dword,
            view.byte_offset,
            u32::from(view.shift),
        ] {
            word(&mut out, value);
        }
    }
    out
}

fn decode(bytes: &[u8]) -> Option<HostShader> {
    struct Reader<'a>(&'a [u8]);
    impl<'a> Reader<'a> {
        fn take(&mut self, n: usize) -> Option<&'a [u8]> {
            let (head, rest) = self.0.split_at_checked(n)?;
            self.0 = rest;
            Some(head)
        }
        fn word(&mut self) -> Option<u32> {
            Some(u32::from_le_bytes(self.take(4)?.try_into().ok()?))
        }
        // Reject impossible record counts before allocation or iteration.
        // Division avoids overflow even when a corrupt count is u32::MAX.
        fn count(&mut self, stride: usize) -> Option<usize> {
            let n = self.word()? as usize;
            (n <= self.0.len() / stride).then_some(n)
        }
        fn list(&mut self) -> Option<Vec<u8>> {
            let n = self.word()? as usize;
            Some(self.take(n)?.to_vec())
        }
    }
    let mut r = Reader(bytes);
    if r.take(4)? != MAGIC {
        return None;
    }
    let stage = *STAGES.get(r.word()? as usize)?;
    let dxil = r.list()?;
    let n = r.count(16)?;
    let mut user_data = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        user_data.push(UserData {
            index: r.word()?,
            slot: u8::try_from(r.word()?).ok()?,
            root: root_type(r.word()?),
            dword: r.word()?,
        });
    }
    let n = r.count(16)?;
    let mut samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        samplers.push([r.word()?, r.word()?, r.word()?, r.word()?]);
    }
    let n = r.count(40)?;
    let mut static_samplers = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        static_samplers.push(StaticSampler {
            filter: r.word()?,
            address: [r.word()?, r.word()?, r.word()?],
            mip_lod_bias: f32::from_bits(r.word()?),
            max_anisotropy: r.word()?,
            comparison: r.word()?,
            border: r.word()?,
            min_lod: f32::from_bits(r.word()?),
            max_lod: f32::from_bits(r.word()?),
        });
    }
    let root_cbvs = r.list()?;
    let root_srvs = r.list()?;
    let root_uavs = r.list()?;
    let n = r.count(20)?;
    let mut root_indexed_views = Vec::with_capacity(n.min(256));
    for _ in 0..n {
        root_indexed_views.push(RootIndexedView {
            table_slot: u8::try_from(r.word()?).ok()?,
            constant_slot: u8::try_from(r.word()?).ok()?,
            constant_dword: r.word()?,
            byte_offset: r.word()?,
            shift: u8::try_from(r.word()?).ok().filter(|&s| s < 32)?,
        });
    }
    r.0.is_empty().then_some(HostShader {
        stage,
        dxil,
        user_data,
        samplers,
        static_samplers,
        root_cbvs,
        root_srvs,
        root_uavs,
        root_indexed_views,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(windows)]
    #[test]
    fn surface_shadows_use_the_engine_scene_route() {
        for program in ["0873f80dd84a3c5c", "51ada146938b49a2"] {
            assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::EngineShadow(2))));
            assert_eq!(crate::dxr::engine::scene_views(program), [32, 8]);
            assert!(TranslationRoute::for_program(program, false).is_err());
        }
    }

    #[cfg(windows)]
    #[test]
    fn local_shadow_uses_the_engine_scene_route() {
        let program = "32ed072b9f845048";
        assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::EngineShadow(1))));
        assert_eq!(crate::dxr::engine::scene_views(program), [8]);
        assert!(TranslationRoute::for_program(program, false).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn compact_shadow_masks_use_the_engine_scene_route() {
        for program in ["4e816e1ef600ddcf", "559d9f0184e15fe3"] {
            assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::EngineShadow(1))));
            assert_eq!(crate::dxr::engine::scene_views(program), [24]);
            assert!(TranslationRoute::for_program(program, false).is_err());
        }
    }

    #[cfg(windows)]
    #[test]
    fn sampled_shadow_masks_use_the_indexed_engine_scene_route() {
        for program in [
            "002e93a6cc2aa355", "07c93bfb77fecebb", "0e64f14fae060d04",
            "96ccb14ef981fd85", "dbdbf36298727135",
        ] {
            assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::EngineShadow(1))));
            assert_eq!(victory_shader::emit::sampled_shadow_scene_slots(program), Some(23));
            assert!(TranslationRoute::for_program(program, false).is_err());
        }
        assert_eq!(victory_shader::emit::sampled_shadow_scene_slots("4e816e1ef600ddcf"), None);
    }

    #[cfg(windows)]
    #[test]
    fn closest_depth_uses_the_engine_scene_route() {
        let program = "02737aba304c298a";
        assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::EngineShadow(1))));
        assert_eq!(crate::dxr::engine::scene_views(program), [0]);
        assert!(TranslationRoute::for_program(program, false).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn particle_collision_uses_the_engine_scene_route() {
        let program = "caf96a3229145fa6";
        assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::EngineShadow(1))));
        assert_eq!(crate::dxr::engine::scene_views(program), [24]);
        assert!(TranslationRoute::for_program(program, false).is_err());
    }

    #[cfg(windows)]
    #[test]
    fn directional_shadows_use_the_engine_scene_route() {
        for (program, views) in [
            ("17829ac71aab4e8d", &[24, 8][..]),
            ("b0f711280e298008", &[16, 8][..]),
            ("9701445db7a7e2f9", &[8][..]),
            ("f656e96a62bb116b", &[8][..]),
            ("881646f629ed5b13", &[8][..]),
            ("534b3645dd344ab2", &[8][..]),
            ("813783478ebb80e6", &[8][..]),
            ("221925bf9ed4e06e", &[8][..]),
            ("22f3f0f74693bff9", &[8][..]),
            ("a1b20bc47e3c9597", &[24, 8][..]),
            ("9ad3577822ed8af2", &[16, 8][..]),
            ("43ce3255529b200a", &[16, 8][..]),
            ("1250dc0656b3c091", &[24, 8][..]),
            ("693d1d787d4a22eb", &[24, 8][..]),
            ("7ec122fc9eedf367", &[24, 8][..]),
        ] {
            assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::EngineShadow(count)) if count == views.len()));
            assert_eq!(crate::dxr::engine::scene_views(program), views);
            assert!(TranslationRoute::for_program(program, false).is_err());
        }
    }

    #[cfg(windows)]
    #[test]
    fn directional_projected_variants_use_the_engine_scene_route() {
        for program in ["a41f0b553a07e79d", "a96bb7e19625fc8d", "b1e1f8b58b12a8bb"] {
            assert_eq!(crate::dxr::engine::scene_views(program), [8], "{program}");
            assert!(matches!(TranslationRoute::for_program(program, true),
                Ok(TranslationRoute::EngineShadow(1))), "{program}");
            assert!(TranslationRoute::for_program(program, false).is_err(), "{program}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn directional_cascades_and_tagged_leaf_variants_use_engine_scenes() {
        let cases: &[(&str, &[u32])] = &[
            ("afeea48bbb9913ad", &[40, 24, 8]),
            ("c2d3fdeffa839418", &[16, 8]),
            ("d50c03da6d935d87", &[16, 8]),
            ("e8c962358d862e3f", &[40, 24, 8]),
            ("e9c39e7efe3c508d", &[16, 8]),
            ("fb515ca95d694c18", &[24, 8]),
            ("ffd9788ba9fec033", &[24, 8]),
        ];
        for &(program, views) in cases {
            assert_eq!(crate::dxr::engine::scene_views(program), views, "{program}");
            assert!(matches!(TranslationRoute::for_program(program, true),
                Ok(TranslationRoute::EngineShadow(count)) if count == views.len()), "{program}");
            assert!(TranslationRoute::for_program(program, false).is_err(), "{program}");
        }
    }

    #[cfg(windows)]
    #[test]
    fn surface_visibility_uses_engine_scenes() {
        for (program, scenes) in [
            ("41d9434155880e8a", &[32, 56][..]), ("08e50a381bf0a55d", &[32, 56]), ("0fa0a1fcb90a8d21", &[24, 48]),
            ("381ef16494cc782d", &[16, 24, 48]), ("8e5d070d8d4793ea", &[8, 32, 56]),
        ] {
            assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::SurfaceVisibility)));
            assert_eq!(crate::dxr::engine::scene_views(program), scenes);
            assert!(TranslationRoute::for_program(program, false).is_err());
        }
    }

    #[cfg(windows)]
    #[test]
    fn surface_translation_requires_native_scenes_and_has_its_own_key() {
        let program = victory_shader::emit::SURFACE_TRACE;
        let route = TranslationRoute::for_program(program, true).expect("native scene route");
        assert!(matches!(route, TranslationRoute::NativeSurface));
        assert!(TranslationRoute::for_program(program, false).is_err());
        assert!(matches!(TranslationRoute::for_program("synthetic", true), Ok(TranslationRoute::Ordinary)));
        let fixture = b"synthetic cache key input";
        assert_ne!(plain_build(fixture, route), plain_build(fixture, TranslationRoute::Ordinary));
        assert_ne!(plain_build(fixture, route), plain_build(fixture, TranslationRoute::EngineShadow(1)));
    }

    #[cfg(windows)]
    #[test]
    fn indirect_probe_uses_its_native_scene_and_cache_key() {
        let program = victory_shader::emit::NEAR_ALPHA_PROBE;
        let route = TranslationRoute::for_program(program, true).expect("native probe route");
        assert!(matches!(route, TranslationRoute::NativeProbe));
        assert_eq!(crate::dxr::engine::scene_views(program), [24]);
        assert!(TranslationRoute::for_program(program, false).is_err());
        let fixture = b"synthetic probe cache key";
        assert_ne!(plain_build(fixture, route), plain_build(fixture, TranslationRoute::Ordinary));
        assert_ne!(plain_build(fixture, route), plain_build(fixture, TranslationRoute::EngineShadow(1)));
        for program in ["645f920002a6a43f", "be1e7049f0bd75d0", "c44697c4f620d86e", "47c46db387f30d7e"] {
            assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::NativeProbe)));
            assert_eq!(crate::dxr::engine::scene_views(program), [8]);
            assert!(TranslationRoute::for_program(program, false).is_err());
        }
        for program in ["0f9382de73901605", "f76abe011ea678b3"] {
            assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::NativeProbe)));
            assert_eq!(crate::dxr::engine::scene_views(program), [8, 32]);
            assert!(TranslationRoute::for_program(program, false).is_err());
        }
        let binned = "9ac4b1d124bf5473";
        assert!(matches!(TranslationRoute::for_program(binned, true), Ok(TranslationRoute::NativeProbe)));
        assert_eq!(crate::dxr::engine::scene_views(binned), [24, 48]);
        assert!(TranslationRoute::for_program(binned, false).is_err());
        for program in ["ca91c1392fd098a4", "d5f6125b52723fc9"] {
            assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::NativeProbe)));
            assert_eq!(crate::dxr::engine::scene_views(program), [0, 8, 32]);
            assert!(TranslationRoute::for_program(program, false).is_err());
        }
        let binned_far = "f22a76fcb967ee59";
        assert!(matches!(TranslationRoute::for_program(binned_far, true), Ok(TranslationRoute::NativeProbe)));
        assert_eq!(crate::dxr::engine::scene_views(binned_far), [8, 24]);
        assert!(TranslationRoute::for_program(binned_far, false).is_err());
        let far_alpha = victory_shader::emit::FAR_ALPHA_PROBE;
        assert!(matches!(TranslationRoute::for_program(far_alpha, true), Ok(TranslationRoute::NativeProbe)));
        assert_eq!(crate::dxr::engine::scene_views(far_alpha), [8, 24]);
        assert!(TranslationRoute::for_program(far_alpha, false).is_err());
        let planar = victory_shader::emit::PLANAR_PROBE;
        assert!(matches!(TranslationRoute::for_program(planar, true), Ok(TranslationRoute::NativeProbe)));
        assert_eq!(crate::dxr::engine::scene_views(planar), [0, 8]);
        assert!(TranslationRoute::for_program(planar, false).is_err());
        for program in ["a74a0746279f960d", "aeb93e0888250bd3"] {
            assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::NativeProbe)));
            assert_eq!(crate::dxr::engine::scene_views(program), [32, 48]);
            assert!(TranslationRoute::for_program(program, false).is_err());
        }
        for (program, views) in [
            ("3adb6fc86da11a5b", &[24, 48][..]),
            ("306e8053bb5c7b83", &[8, 24, 48][..]),
            ("b58eb3ca6ee46427", &[16, 32, 48][..]),
            ("3592426e3e9142d8", &[16, 32, 48][..]),
        ] {
            assert!(matches!(TranslationRoute::for_program(program, true), Ok(TranslationRoute::NativeProbe)));
            assert_eq!(crate::dxr::engine::scene_views(program), views);
            assert!(TranslationRoute::for_program(program, false).is_err());
        }
    }

    fn shader() -> HostShader {
        HostShader {
            stage: HwStage::Ps,
            dxil: b"DXBC and the rest".to_vec(),
            user_data: vec![UserData {
                index: 8,
                slot: 1,
                root: RootType::Table,
                dword: 0,
            }],
            samplers: vec![[0x400, 0xc0_0000, 0x18f0_0000, 0]],
            static_samplers: vec![StaticSampler::from_words([
                0x400,
                0xc0_0000,
                0x18f0_0000,
                0,
            ])],
            root_cbvs: vec![2],
            root_srvs: vec![0, 3],
            root_uavs: vec![1],
            root_indexed_views: vec![RootIndexedView {
                table_slot: 1,
                constant_slot: 2,
                constant_dword: 3,
                byte_offset: 32,
                shift: 5,
            }],
        }
    }

    #[test]
    fn unset_and_empty_settings_do_not_reuse_a_cached_translation() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let runs = AtomicU64::new(0);
        let mut outputs = Vec::new();
        for setting in [Some(""), None, Some("skip-one"), None, Some("")] {
            let mut input = b"setting".to_vec();
            append_setting_value(&mut input, setting.map(std::ffi::OsStr::new));
            let build = blake3::hash(&input);
            let result = cached(&cache, build.as_bytes(), b"synthetic", |_| {
                runs.fetch_add(1, Ordering::Relaxed);
                let mut value = shader();
                value.dxil.push(match setting { None => 0, Some("") => 1, _ => 2 });
                Ok(value)
            }).unwrap();
            outputs.push(*result.dxil.last().unwrap());
        }
        assert_eq!(outputs, [1, 0, 2, 0, 1]);
        assert_eq!(runs.load(Ordering::Relaxed), 3);
    }

    #[test]
    fn nv06_linked_pixel_mask_cache_identity() {
        let base = [7u8; 32];

        let linked = MeshLink::Pixel { masked: false };
        let linked_masked = MeshLink::Pixel { masked: true };
        let depth_only = MeshLink::Mesh(None);
        let paired_a = MeshLink::Mesh(Some(b"synthetic pixel A"));
        let paired_b = MeshLink::Mesh(Some(b"synthetic pixel B"));

        assert!(!variant_masked(None, false));
        assert!(variant_masked(None, true));
        assert!(!variant_masked(Some(&linked), false));
        assert!(variant_masked(Some(&linked_masked), false));
        assert!(!variant_masked(Some(&depth_only), false));

        let keys = [
            variant_key(base, None, false),
            variant_key(base, None, true),
            variant_key(base, Some(&linked), false),
            variant_key(base, Some(&linked_masked), false),
            variant_key(base, Some(&depth_only), false),
            variant_key(base, Some(&paired_a), false),
            variant_key(base, Some(&paired_b), false),
        ];

        let distinct: std::collections::HashSet<_> =
            keys.iter().collect();

        assert_eq!(distinct.len(), keys.len());
        assert_eq!(keys[0], base);

        // Existing linked-pixel cache keys remain unchanged.
        let mut hash = blake3::Hasher::new();
        hash.update(&base);
        hash.update(b"linked pixel");
        assert_eq!(keys[2], *hash.finalize().as_bytes());

        // The linked and masked modes compose into a distinct key.
        let mut hash = blake3::Hasher::new();
        hash.update(&keys[2]);
        hash.update(b"pixel-mask");
        assert_eq!(keys[3], *hash.finalize().as_bytes());

        assert_eq!(
            keys[3],
            variant_key(base, Some(&linked_masked), true)
        );
    }

    #[test]
    fn translations_come_back_from_the_cache() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7u8; 32];
        let container = b"a console container".as_slice();
        let runs = AtomicU64::new(0);
        let translate = |_: &[u8]| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        };
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1, "the second came from disk");

        // Another build translates again.
        assert_eq!(cached(&cache, &[8; 32], container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 2);

        // A damaged entry is a miss, translated and stored again.
        for e in walk(dir.path()) {
            std::fs::write(e, b"VSH1 broken").unwrap();
        }
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);
        assert_eq!(cached(&cache, &build, container, translate), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 3);

        // Failures are not stored.
        let fail = |_: &[u8]| Err::<HostShader, _>("unsupported".to_owned());
        assert!(cached(&cache, &build, b"other", fail).is_err());
    }

    /// No more than the limit translate at once, and every one gets a turn.
    #[test]
    fn turns_hold_the_limit() {
        use std::sync::atomic::AtomicU32;
        let turns = &Turns::new(3);
        let (now, most) = (&AtomicU32::new(0), &AtomicU32::new(0));
        std::thread::scope(|s| {
            for _ in 0..12 {
                s.spawn(move || {
                    for _ in 0..20 {
                        let _turn = turns.take();
                        most.fetch_max(now.fetch_add(1, Ordering::SeqCst) + 1, Ordering::SeqCst);
                        std::thread::yield_now();
                        now.fetch_sub(1, Ordering::SeqCst);
                    }
                });
            }
        });
        assert!((1..=3).contains(&most.load(Ordering::SeqCst)));
        assert_eq!(*turns.busy.lock().unwrap(), 0);
        assert_eq!(Turns::new(0).limit, 1);
    }

    #[test]
    fn unreplaceable_cache_entry_still_yields_the_translation() {
        let dir = tempfile::tempdir().unwrap();
        let cache = Cache::open(dir.path()).unwrap();
        let build = [7; 32];
        let container = b"synthetic shader";
        assert_eq!(cached(&cache, &build, container, |_| Ok(shader())), Ok(shader()));
        let path = walk(dir.path()).pop().expect("published cache entry");
        std::fs::remove_file(&path).unwrap();
        std::fs::create_dir(&path).unwrap();
        let runs = AtomicU64::new(0);
        assert_eq!(cached(&cache, &build, container, |_| {
            runs.fetch_add(1, Ordering::Relaxed);
            Ok(shader())
        }), Ok(shader()));
        assert_eq!(runs.load(Ordering::Relaxed), 1);
        assert!(path.is_dir());
        assert!(walk(dir.path()).is_empty());
    }

    fn walk(dir: &std::path::Path) -> Vec<PathBuf> {
        let mut files = Vec::new();
        for e in std::fs::read_dir(dir).unwrap().flatten() {
            if e.path().is_dir() {
                files.extend(walk(&e.path()));
            } else {
                files.push(e.path());
            }
        }
        files
    }

    #[test]
    fn encoded_size_matches_large_and_empty_records() {
        let mut large = shader();
        large.dxil = vec![0x5a; 1 << 20];
        large.user_data = (0..513).map(|_| shader().user_data.remove(0)).collect();
        large.samplers = vec![[1, 2, 3, 4]; 257];
        large.root_indexed_views = (0..513).map(|_| shader().root_indexed_views.remove(0)).collect();
        let encoded = encode(&large);
        assert_eq!(encoded.len(), encoded_len(&large));
        assert_eq!(decode(&encoded), Some(large));

        let mut empty = shader();
        empty.dxil.clear();
        empty.user_data.clear();
        empty.samplers.clear();
        empty.static_samplers.clear();
        empty.root_cbvs.clear();
        empty.root_srvs.clear();
        empty.root_uavs.clear();
        empty.root_indexed_views.clear();
        assert_eq!(encoded_len(&empty), 40);
        assert_eq!(decode(&encode(&empty)), Some(empty));
    }

    #[test]
    fn impossible_record_counts_and_all_truncated_prefixes_are_rejected() {
        let s = shader();
        let bytes = encode(&s);
        let user = 12 + s.dxil.len();
        let samplers = user + 4 + 16 * s.user_data.len();
        let static_samplers = samplers + 4 + 16 * s.samplers.len();
        let indexed = static_samplers + 4 + 40 * s.static_samplers.len()
            + 12 + s.root_cbvs.len() + s.root_srvs.len() + s.root_uavs.len();
        for offset in [user, samplers, static_samplers, indexed] {
            let mut corrupt = bytes.clone();
            corrupt[offset..offset + 4].copy_from_slice(&u32::MAX.to_le_bytes());
            assert_eq!(decode(&corrupt), None, "count at {offset}");
        }
        for end in 0..bytes.len() {
            assert_eq!(decode(&bytes[..end]), None, "truncation at {end}");
        }
        assert_eq!(decode(&bytes), Some(s));
    }

    #[test]
    fn entries_round_trip_and_reject_damage() {
        let bytes = encode(&shader());
        assert_eq!(decode(&bytes), Some(shader()));
        assert_eq!(decode(&bytes[..bytes.len() - 1]), None);
        assert_eq!(decode(&[bytes.as_slice(), &[0]].concat()), None);
        assert_eq!(decode(b"VSH0"), None);
    }

    /// Toggling `VICTORY_BVH_NO_HIT` separates the
    /// shader cache key so no-hit translations never collide with full BVH
    /// traversal translations.
    #[test]
    fn bvh_no_hit_changes_the_shader_cache_key() {
        const CHILD: &str = "VICTORY_CACHE_BVH_NO_HIT_KEY_CHILD";
        if std::env::var_os(CHILD).is_some() {
            println!("\nbvh-cache-key={}", blake3::Hash::from_bytes(translation()));
            return;
        }
        let key = |no_hit: Option<&str>| {
            let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
            cmd.args([
                "bvh_no_hit_changes_the_shader_cache_key",
                "--nocapture",
                "--test-threads=1",
            ])
            .env(CHILD, "1")
            .env_remove("VICTORY_BVH_NO_HIT");
            if let Some(v) = no_hit {
                cmd.env("VICTORY_BVH_NO_HIT", v);
            }
            let output = cmd.output().unwrap();
            assert!(output.status.success(), "{output:?}");
            String::from_utf8(output.stdout)
                .unwrap()
                .lines()
                .find_map(|line| line.split_once("bvh-cache-key=").map(|(_, k)| k.to_owned()))
                .expect("child printed its cache key")
        };
        let default_key = key(None);
        let disabled = key(Some("0"));
        let opt_in_on = key(Some("1"));
        assert_eq!(default_key, disabled, "default is off and matches VICTORY_BVH_NO_HIT=0");
        assert_ne!(default_key, opt_in_on, "VICTORY_BVH_NO_HIT=1 must use a distinct key");
    }

    /// Every switch the translator reads (`victory_shader::emit::SWITCHES`,
    /// gathered from its sources at build time) is in the key by name
    /// ([`KEYED`]), in it another way, or changes no translation. A new one
    /// that is none of these fails here instead of being served translations
    /// made without it.
    #[test]
    fn every_switch_of_the_translator_is_in_the_key() {
        // `loop_limit`, `group_sync`, `early_depth`, `shader_opt`, `bvh_no_hit`,
        // and `host_settings` (`host_rdna`).
        const ELSEWHERE: &[&str] = &[
            "VICTORY_SHADER_LOOP_LIMIT",
            "VICTORY_GROUP_SYNC",
            "VICTORY_EARLY_DEPTH",
            "VICTORY_SHADER_OPT",
            "VICTORY_BVH_NO_HIT",
            "VICTORY_RDNA_FLOAT",
            // #404: keyed only when on, beside VICTORY_BVH_NO_HIT.
            "VICTORY_PORT_CBV",
            // The primary raw ABI is keyed only for containers that can use it.
            "VICTORY_UNIFIED",
            "VICTORY_NATIVE",
            // shader_variant_as keys the counters only for instrumented programs.
            "VICTORY_RT_VISITS",
        ];
        // What it says or writes out beside a translation, the host it is told
        // of (`host_settings` holds what it learns of it), where its tools are,
        // and its tests'.
        const NOT_TRANSLATION: &[&str] = &[
            "VICTORY_WAVE_WHY",
            "VICTORY_FOLD_DUMP",
            "VICTORY_DESC_WHY",
            "VICTORY_EMIT_DUMP",
            "VICTORY_SHADER_CENSUS",
            "VICTORY_ADAPTER",
            "VICTORY_WARP",
            "VICTORY_D3D12_DEBUG",
            "VICTORY_D3D12_GBV",
            "VICTORY_DXIL",
            "VICTORY_PC_DXC",
            "VICTORY_CONSOLE_DXC",
            "VICTORY_DIFF_ONLY",
            "VICTORY_PROBE",
            "VICTORY_REF_VS",
            "VICTORY_REF_PS",
            "VICTORY_SHADER_SOURCE_HASH",
            "VICTORY_SHADER_SWITCHES",
            "VICTORY_REQUIRE_HW_GPU",
        ];
        let read: Vec<&str> = victory_shader::emit::SWITCHES.split(',').filter(|s| !s.is_empty()).collect();
        assert!(read.contains(&"VICTORY_WAVE_WIDE"), "the translator's switches are listed: {read:?}");
        let unkeyed: Vec<&str> = read
            .iter()
            .copied()
            .filter(|s| !KEYED.contains(s) && !ELSEWHERE.contains(s) && !NOT_TRANSLATION.contains(s))
            .collect();
        assert!(unkeyed.is_empty(), "switches the translator reads that the shader cache's key leaves out: {unkeyed:?}");
        // Keep the retired scalar-splits field in the legacy key.
        for name in KEYED.iter().chain(ELSEWHERE).chain(NOT_TRANSLATION) {
            assert!(read.contains(name) || *name == "VICTORY_SCALAR_SPLITS",
                "{name} is not read by the translator any more");
        }
    }

    /// The key of a run with `vars` set (and the other names of `clear`
    /// unset), from a process of its own: the key is made once a process.
    fn key_with(test: &str, clear: &[&str], vars: &[(&str, &str)]) -> String {
        let mut cmd = std::process::Command::new(std::env::current_exe().unwrap());
        cmd.args([test, "--nocapture", "--test-threads=1"]).env(KEY_CHILD, "1");
        for name in clear {
            cmd.env_remove(name);
        }
        for (name, value) in vars {
            cmd.env(name, value);
        }
        let output = cmd.output().unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout)
            .unwrap()
            .lines()
            .find_map(|line| line.split_once("cache-key-of-child=").map(|(_, k)| k.to_owned()))
            .expect("child printed its cache key")
    }

    const KEY_CHILD: &str = "VICTORY_CACHE_KEY_CHILD";

    #[test]
    fn native_heap_uses_a_separate_translation_key() {
        use victory_shader::emit::{BindingAbi, with_binding_abi};

        let native = with_binding_abi(BindingAbi::NativeHeap, translation);
        let legacy = translation();
        assert_ne!(native, legacy);
        assert_eq!(native, with_binding_abi(BindingAbi::NativeHeap, translation));
        assert_eq!(legacy, with_binding_abi(BindingAbi::Legacy, translation));
        println!("legacy={} native={}", blake3::Hash::from_bytes(legacy), blake3::Hash::from_bytes(native));
    }

    #[test]
    fn unified_cache_keeps_the_legacy_key_for_unaffected_shaders() {
        const ME: &str = "unified_cache_keeps_the_legacy_key_for_unaffected_shaders";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("\ncache-key-of-child={}:{}",
                blake3::Hash::from_bytes(build(false)),
                blake3::Hash::from_bytes(translation()));
            return;
        }
        let switches = ["VICTORY_NATIVE", "VICTORY_UNIFIED", "VICTORY_PORT_CBV"];
        let standard = key_with(ME, &switches, &[]);
        assert_eq!(standard, key_with(ME, &switches, &[("VICTORY_UNIFIED", "0")]));
        let unified = key_with(ME, &switches, &[("VICTORY_UNIFIED", "1")]);
        assert_eq!(unified, key_with(ME, &switches, &[("VICTORY_NATIVE", "1")]));
        assert_eq!(standard, key_with(ME, &switches, &[("VICTORY_NATIVE", "1"), ("VICTORY_UNIFIED", "0")]));
        let (legacy, primary) = unified.split_once(':').unwrap();
        assert_eq!(standard, format!("{legacy}:{legacy}"));
        assert_ne!(legacy, primary);
    }

    #[test]
    fn bvh_miss_changes_the_shader_cache_key() {
        const ME: &str = "bvh_miss_changes_the_shader_cache_key";
        if std::env::var_os(KEY_CHILD).is_some() {
            println!("\ncache-key-of-child={}", blake3::Hash::from_bytes(translation()));
            return;
        }
        let clear = ["VICTORY_BVH_MISS", "VICTORY_BVH_NO_HIT"];
        let miss = key_with(ME, &clear, &[("VICTORY_BVH_MISS", "1")]);
        let walk = key_with(ME, &clear, &[]);
        assert_ne!(miss, walk);
    }
}
