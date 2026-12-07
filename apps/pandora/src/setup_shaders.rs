//! Play checks both the runtime translation cache and the driver's library.
//! Workers are tied to the launcher so cancellation leaves the last published
//! translations and library checkpoint available on the next launch.

use std::collections::{BTreeMap, HashSet};
use std::fs::OpenOptions;
use std::io::{BufRead, BufReader, Write};
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::ptr::null;
use std::sync::Mutex;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::mpsc::{self, Receiver, TryRecvError};
use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use victory_hle::modules::d3d12x::{
    precompile, preparation_profile, preparation_ready,
};
use windows_sys::Win32::System::JobObjects::*;
use windows_sys::Win32::System::Threading::{IDLE_PRIORITY_CLASS, SetPriorityClass};

use crate::dialog::{self, Meter, Update};
use crate::translate::{contain_panic, for_sources, precompile_files};

pub const SAVED: &str = "VICTORY_MENU_SHADER_SETUP";

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Counts {
    ready: usize,
    total: usize,
    failed: usize,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
struct Inventory {
    shaders: Counts,
    pipelines: Counts,
}

impl Inventory {
    fn ready(self) -> bool {
        self.shaders.ready == self.shaders.total
            && self.pipelines.total != 0
            && self.pipelines.ready == self.pipelines.total
    }

    fn summary(self) -> String {
        let Self { shaders, pipelines } = self;
        let pipeline = if pipelines.total == 0 {
            "No pipeline inventory has been recorded for this game build.".to_owned()
        } else {
            format!("Driver pipelines: {} / {} ready", pipelines.ready, pipelines.total)
        };
        format!("Translated shaders: {} / {} ready\n{pipeline}", shaders.ready, shaders.total)
    }

    fn line(self, phase: &str) -> String {
        let Self { shaders, pipelines } = self;
        format!(
            "setup {phase} {} {} {} {} {} {}",
            shaders.ready, shaders.total, shaders.failed,
            pipelines.ready, pipelines.total, pipelines.failed,
        )
    }
}

#[derive(Debug)]
struct State {
    counts: Inventory,
    fingerprint: blake3::Hash,
}

impl State {
    fn choice(&self, saved: Option<&str>) -> Option<&'static str> {
        let (choice, fingerprint) = saved?.split_once(' ')?;
        if self.fingerprint.to_hex().as_str() != fingerprint {
            return None;
        }
        match choice {
            "start" => Some("start"),
            "prepare" => Some("prepare"),
            _ => None,
        }
    }

    fn record(&self, choice: &str) -> String {
        format!("{choice} {}", self.fingerprint.to_hex())
    }
}

fn fingerprint(
    version: &str,
    profile: &[u8; 32],
    exe: &blake3::Hash,
    containers: &HashSet<blake3::Hash>,
) -> blake3::Hash {
    let mut keys: Vec<_> = containers.iter().collect();
    keys.sort_unstable_by_key(|key| key.as_bytes());
    let mut hash = blake3::Hasher::new();
    hash.update(b"pandora-setup-v2\0");
    hash.update(version.as_bytes());
    hash.update(b"\0");
    hash.update(profile);
    hash.update(exe.as_bytes());
    for key in keys {
        hash.update(key.as_bytes());
    }
    hash.finalize()
}

fn missing(
    bytes: &[u8],
    seen: &mut HashSet<blake3::Hash>,
    counts: &mut Counts,
    ready: impl FnOnce(&[u8]) -> bool,
) -> bool {
    if !seen.insert(blake3::hash(bytes)) {
        return false;
    }
    counts.total += 1;
    if ready(bytes) {
        counts.ready += 1;
        return false;
    }
    true
}

/// Containers without a standalone host stage can appear in the package
/// scan. The recorded recipes still check any linked stages play uses.
fn standalone_stage(bytes: &[u8]) -> Option<&'static str> {
    use victory_shader::{Container, FourCC, HwStage};
    Container::parse(bytes).ok().and_then(|container| {
        container.part(FourCC::DXIL).or(container.part(FourCC::ACCC))
            .and_then(|part| victory_shader::native_programs(part.data).ok())
    })?.iter().find_map(|program| match program.stage {
        HwStage::Vs => Some("vertex"),
        HwStage::Ps => Some("pixel"),
        HwStage::Cs => Some("compute"),
        HwStage::Ms => Some("mesh"),
        _ => None,
    })
}

/// Private worker. The parent decides whether to prepare only after it has
/// seen the actual cache count. An empty command closes a scan without work.
pub fn worker(exe: PathBuf) -> Result<()> {
    let cfg = victory_core::Config::load()?;
    let exe_hash = blake3::hash(&std::fs::read(&exe).with_context(|| format!("Reading {}", exe.display()))?);
    let shaders = cfg.cache_subdir("shaders")?;
    // The unscoped book predates support for separate build inventories.
    // Only the single supported build can inherit those recorded inputs.
    if let [build] = victory_game::KNOWN_BUILDS && exe_hash.to_hex().as_str() == build.blake3 {
        victory_hle::known_pipelines::import_legacy_play_book(&shaders, &exe_hash)?;
    }
    victory_hle::known_pipelines::use_preparation_library(shaders, &exe_hash);
    let profile = preparation_profile()
        .context("Could not identify the Direct3D 12 adapter and shader configuration.")?;
    let root = exe
        .parent()
        .context("The game executable needs a parent folder.")?;
    let mut seen = HashSet::new();
    let mut counts = Counts::default();
    let mut jobs = Vec::new();
    for file in precompile_files(&[root.to_path_buf()]) {
        let (path, _) = file?;
        let data = std::fs::read(&path).with_context(|| format!("Reading {}", path.display()))?;
        for source in crate::shader::sources(&data) {
            let Some(bytes) = source.bytes() else {
                continue;
            };
            if let Some(stage) = standalone_stage(&bytes)
                && missing(&bytes, &mut seen, &mut counts, preparation_ready)
            {
                jobs.push((bytes.into_owned(), stage));
            }
        }
    }
    anyhow::ensure!(
        counts.total > 0,
        "No shader programs were found in the selected game folder."
    );
    let fingerprint = fingerprint(env!("CARGO_PKG_VERSION"), &profile, &exe_hash, &seen);
    let cores = std::thread::available_parallelism().map_or(4, |n| n.get());
    let mut inventory = Inventory {
        shaders: counts,
        pipelines: pipeline_pass(&exe_hash, true, cores.min(8), |_| {})?,
    };
    println!("{} {fingerprint}", inventory.line("state"));
    let mut choice = String::new();
    std::io::stdin().read_line(&mut choice)?;
    let choice = choice.trim();
    let configured_jobs = std::env::var("VICTORY_PRELOAD_JOBS")
        .ok()
        .and_then(|value| value.trim().parse::<std::num::NonZeroUsize>().ok())
        .map(|value| value.get());
    let threads = match choice {
        "prepare" => configured_jobs.unwrap_or(cores),
        "background" => 1,
        _ => return Ok(()),
    };
    let start = Instant::now();
    let ready = AtomicUsize::new(counts.ready);
    let failed = AtomicUsize::new(0);
    let last = Mutex::new(start);
    println!("setup step translating shaders");
    for_sources(&jobs, threads, |(bytes, stage)| {
        let hash = blake3::hash(bytes).to_hex();
        let key = &hash[..16];
        if choice == "prepare" {
            println!("setup begin s{key} the {stage} shader {key}");
        }
        let result = if preparation_ready(bytes) {
            Ok(())
        } else {
            contain_panic(|| precompile(bytes)).and_then(|_| {
                preparation_ready(bytes)
                    .then_some(())
                    .ok_or_else(|| "Translation was not written to the cache".to_owned())
            })
        };
        match result {
            Ok(()) => {
                ready.fetch_add(1, Relaxed);
            }
            Err(error) => {
                println!("setup failure {stage} shader {key}\tPandora could not translate this shader for your GPU.");
                failed.fetch_add(1, Relaxed);
                eprintln!("Shader {key}: {error}");
            }
        }
        if choice == "prepare" {
            println!("setup end s{key}");
        }
        let mut last = last.lock().unwrap_or_else(|e| e.into_inner());
        if last.elapsed() >= Duration::from_millis(250) {
            *last = Instant::now();
            println!("{}", Inventory {
                shaders: Counts { ready: ready.load(Relaxed), total: counts.total, failed: failed.load(Relaxed) },
                pipelines: inventory.pipelines,
            }.line("shaders"));
        }
    });
    inventory.shaders = Counts { ready: ready.load(Relaxed), total: counts.total, failed: failed.load(Relaxed) };
    if inventory.pipelines.total != 0 && inventory.pipelines.ready != inventory.pipelines.total {
        println!("{}", inventory.line("pipelines"));
        let jobs = if choice == "background" { 1 } else { configured_jobs.unwrap_or(cores.min(8)) };
        pipeline_pass(&exe_hash, false, jobs, |pipelines| {
            println!("{}", Inventory { shaders: inventory.shaders, pipelines }.line("pipelines"));
        })?;
        // Check the library a fresh runtime will open, including its driver
        // acceptance, successful publication and the actual PSO names.
        println!("setup step checking the saved pipeline cache");
        inventory.pipelines = pipeline_pass(&exe_hash, true, jobs, |_| {})?;
        inventory.pipelines.failed = inventory.pipelines.total - inventory.pipelines.ready;
    }
    println!("{}", inventory.line("done"));
    Ok(())
}

fn pipeline_pass(
    build: &blake3::Hash,
    probe: bool,
    jobs: usize,
    mut progress: impl FnMut(Counts),
) -> Result<Counts> {
    let mut command = Command::new(std::env::current_exe()?);
    command.args(["setup-pipelines", build.to_hex().as_str(), "--jobs", &jobs.to_string()]);
    if probe {
        command.arg("--probe");
    }
    let mut child = command.stdin(Stdio::null()).stdout(Stdio::piped()).spawn()
        .context("Starting the pipeline preparation worker")?;
    let output = child.stdout.take().context("Missing pipeline worker output")?;
    let mut final_counts = None;
    for line in BufReader::new(output).lines() {
        let line = line?;
        if let Some(message) = line.strip_prefix("pipelines ")
            && (message.starts_with("failure ") || ActivityEvent::parse(message).is_some())
        {
            println!("setup {message}");
            continue;
        }
        let words: Vec<_> = line.split_whitespace().collect();
        if let ["pipelines", phase @ ("progress" | "done"), ready, total, failed] = words.as_slice() {
            let counts = parse_counts(ready, total, failed)?;
            if *phase == "done" {
                final_counts = Some(counts);
            } else {
                progress(counts);
            }
        } else {
            println!("{line}");
        }
    }
    let status = child.wait()?;
    anyhow::ensure!(status.success(), "The pipeline worker stopped ({status}).");
    final_counts.context("The pipeline worker did not report its cache counts")
}

/// A kill-on-close job also ends the optional background worker when the
/// game crashes or F1 terminates the launcher during a restart.
pub struct Worker {
    child: Child,
    lines: Receiver<String>,
    _lifetime: OwnedHandle,
}

impl Worker {
    fn spawn(exe: &Path, log: &Path) -> Result<Self> {
        let output = OpenOptions::new().append(true).open(log)?;
        let log = output.try_clone()?;
        let (mut child, handle) = spawn_linked(
            Command::new(std::env::current_exe()?)
                .arg("setup-shaders")
                .arg(exe)
                .env_remove("VICTORY_LOG_FILE")
                // Synchronous tracing writes to stderr. Keep the stdout
                // protocol intact even while other worker threads log.
                .env("VICTORY_LOG_SYNC", "1")
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(output),
        )
        .context("Starting the shader preparation worker")?;
        let stdout = child
            .stdout
            .take()
            .context("Missing shader worker output")?;
        let (sender, lines) = mpsc::channel();
        std::thread::spawn(move || {
            let mut log = log;
            for mut line in BufReader::new(stdout).lines().map_while(Result::ok) {
                // Per-item liveness only feeds the window. Keep counts,
                // failures and runtime diagnostics in the preparation log.
                if line.strip_prefix("setup ").and_then(ActivityEvent::parse).is_none() {
                    line.push('\n');
                    let _ = log.write_all(line.as_bytes());
                    line.pop();
                }
                if line.starts_with("setup ") {
                    let _ = sender.send(line);
                }
            }
        });
        Ok(Self {
            child,
            lines,
            _lifetime: handle,
        })
    }

    fn send(&mut self, choice: &str) -> Result<()> {
        let mut pipe = self
            .child
            .stdin
            .take()
            .context("Shader worker input closed")?;
        writeln!(pipe, "{choice}").context("Sending the shader preparation choice")
    }

    fn background(&mut self) -> Result<()> {
        // SAFETY: child owns the live process handle. Only optional background work gets idle priority.
        if unsafe { SetPriorityClass(self.child.as_raw_handle(), IDLE_PRIORITY_CLASS) } == 0 {
            return Err(std::io::Error::last_os_error())
                .context("Setting background shader worker priority");
        }
        self.send("background")
    }
}

pub fn spawn_linked(command: &mut Command) -> Result<(Child, OwnedHandle)> {
    // SAFETY: the unnamed job is private and its handle is transferred to OwnedHandle.
    let handle = unsafe {
        let raw = CreateJobObjectW(null(), null());
        if raw.is_null() {
            return Err(std::io::Error::last_os_error())
                .context("Creating the launcher worker job");
        }
        OwnedHandle::from_raw_handle(raw)
    };
    let mut limits = JOBOBJECT_EXTENDED_LIMIT_INFORMATION::default();
    limits.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE;
    // SAFETY: limits is the matching input structure for this information class.
    if unsafe {
        SetInformationJobObject(
            handle.as_raw_handle(),
            JobObjectExtendedLimitInformation,
            (&raw const limits).cast(),
            size_of_val(&limits) as u32,
        )
    } == 0
    {
        return Err(std::io::Error::last_os_error()).context("Configuring the launcher worker job");
    }
    let mut child = command.spawn()?;
    // SAFETY: both owned handles refer to the private job and its live child process.
    if unsafe { AssignProcessToJobObject(handle.as_raw_handle(), child.as_raw_handle()) } == 0 {
        let error = std::io::Error::last_os_error();
        let _ = child.kill();
        let _ = child.wait();
        return Err(error).context("Linking the worker to the launcher's lifetime");
    }
    Ok((child, handle))
}

impl Drop for Worker {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

fn wait_for_state(worker: &Worker, show: bool) -> Result<Option<State>> {
    let mut result = None;
    let began = Instant::now();
    let poll = || {
        let line = match worker.lines.try_recv() {
            Ok(line) => line,
            Err(TryRecvError::Empty) => return Update::Progress(Meter {
                text: format!("Reading the game files and checking this GPU's pipeline library.\nTotal elapsed {}", elapsed_text(began.elapsed())),
                percent: None,
            }),
            Err(TryRecvError::Disconnected) => {
                result = Some(Err(anyhow::anyhow!(
                    "The shader cache check stopped. See the log for details."
                )));
                return Update::Done;
            }
        };
        result = Some(parse_state(&line));
        Update::Done
    };
    if show {
        if !dialog::progress(
            "Checking shaders and pipelines",
            "Reading the game files and checking this GPU's pipeline library.",
            poll,
        )? {
            return Ok(None);
        }
    } else {
        result = Some(parse_state(
            &worker
                .lines
                .recv()
                .context("The shader cache check stopped")?,
        ));
    }
    result.transpose()
}

fn parse_state(line: &str) -> Result<State> {
    if let Some(message) = line.strip_prefix("setup error ") {
        bail!("{message}");
    }
    let words: Vec<_> = line.split_whitespace().collect();
    match words.as_slice() {
        ["setup", "state", counts @ .., key] => Ok(State {
            counts: parse_inventory(counts)?,
            fingerprint: key.parse()?,
        }),
        _ => bail!("Unexpected shader cache status"),
    }
}

fn parse_counts(ready: &str, total: &str, failed: &str) -> Result<Counts> {
    let counts = Counts { ready: ready.parse()?, total: total.parse()?, failed: failed.parse()? };
    anyhow::ensure!(counts.ready <= counts.total && counts.failed <= counts.total - counts.ready, "Invalid preparation counts");
    Ok(counts)
}

fn parse_inventory(words: &[&str]) -> Result<Inventory> {
    let [shaders, shader_total, shader_failed, pipelines, pipeline_total, pipeline_failed] = words else {
        bail!("Unexpected preparation counts");
    };
    Ok(Inventory {
        shaders: parse_counts(shaders, shader_total, shader_failed)?,
        pipelines: parse_counts(pipelines, pipeline_total, pipeline_failed)?,
    })
}

fn preparation_update(line: &str) -> Result<(&str, Inventory)> {
    if let Some(message) = line.strip_prefix("setup error ") {
        bail!("{message}");
    }
    let words: Vec<_> = line.split_whitespace().collect();
    match words.as_slice() {
        ["setup", "shaders", counts @ ..] => Ok(("shaders", parse_inventory(counts)?)),
        ["setup", "pipelines", counts @ ..] => Ok(("pipelines", parse_inventory(counts)?)),
        ["setup", "done", counts @ ..] => Ok(("done", parse_inventory(counts)?)),
        _ => bail!("Unexpected preparation status"),
    }
}

struct Failure {
    item: String,
    reason: String,
}

impl Failure {
    fn parse(line: &str) -> Option<Self> {
        let (item, reason) = line.strip_prefix("setup failure ")?.split_once('\t')?;
        Some(Self { item: item.into(), reason: reason.into() })
    }

    fn describe(&self) -> String {
        format!("{}\n{}", self.item, self.reason)
    }
}

struct PreparationResult {
    counts: Inventory,
    failures: Vec<Failure>,
    elapsed: Duration,
    verified: bool,
}

enum ActivityEvent<'a> {
    Step(&'a str),
    Begin(&'a str, &'a str),
    End(&'a str),
}

impl<'a> ActivityEvent<'a> {
    fn parse(message: &'a str) -> Option<Self> {
        let (kind, body) = message.split_once(' ')?;
        match kind {
            "step" => Some(Self::Step(body)),
            "begin" => body.split_once(' ').map(|(slot, item)| Self::Begin(slot, item)),
            "end" => Some(Self::End(body)),
            _ => None,
        }
    }
}

struct Activity {
    step: (String, Instant),
    active: BTreeMap<String, (String, Instant)>,
    last_progress: Instant,
}

impl Activity {
    fn advance(&mut self, event: ActivityEvent<'_>, now: Instant) {
        match event {
            ActivityEvent::Step(step) => {
                self.step = (step.into(), now);
                self.active.clear();
                self.last_progress = now;
            }
            ActivityEvent::Begin(slot, item) => {
                self.active.insert(slot.into(), (item.into(), now));
            }
            ActivityEvent::End(slot) => {
                self.active.remove(slot);
                self.last_progress = now;
            }
        }
    }

    fn stalled(&self, now: Instant) -> Option<String> {
        if now.duration_since(self.last_progress) <= Duration::from_secs(10) {
            return None;
        }
        let (item, started) = self.active.values().min_by_key(|(_, started)| *started).unwrap_or(&self.step);
        Some(format!("Still working on {item}, {} since it started", elapsed_text(now.duration_since(*started))))
    }
}

fn elapsed_text(elapsed: Duration) -> String {
    let seconds = elapsed.as_secs();
    if seconds < 60 { format!("{seconds} sec") } else { format!("{} min {:02} sec", seconds / 60, seconds % 60) }
}

fn wait_for_preparation(worker: &Worker, initial: Inventory) -> Result<Option<PreparationResult>> {
    let began = Instant::now();
    let mut started = began;
    let mut warming_pipelines = false;
    let mut latest = initial;
    let mut activity = Activity { step: ("starting preparation".into(), began), active: BTreeMap::new(), last_progress: began };
    let mut failures = Vec::new();
    let mut result = None;
    let mut verified = false;
    if !dialog::progress(
        "Preparing shaders and pipelines",
        &initial.summary(),
        || {
            // A fast worker can send several updates per UI tick. Drain the
            // burst without starving window messages or the Cancel button.
            for _ in 0..4096 {
                let line = match worker.lines.try_recv() {
                    Ok(line) => line,
                    Err(TryRecvError::Empty) => break,
                    Err(TryRecvError::Disconnected) => {
                        failures.push(Failure { item: "Preparation worker".into(), reason: "The worker stopped before it finished preparing the game.".into() });
                        result = Some(latest);
                        return Update::Done;
                    }
                };
                if let Some(event) = line.strip_prefix("setup ").and_then(ActivityEvent::parse) {
                    activity.advance(event, Instant::now());
                    continue;
                }
                if let Some(failure) = Failure::parse(&line) {
                    failures.push(failure);
                    continue;
                }
                match preparation_update(&line) {
                    Ok((phase @ ("shaders" | "pipelines"), counts)) => {
                        latest = counts;
                        if phase == "pipelines" && !warming_pipelines {
                            warming_pipelines = true;
                            started = Instant::now();
                        }
                    }
                    Ok((_, counts)) => {
                        verified = true;
                        result = Some(counts);
                        return Update::Done;
                    }
                    Err(error) => {
                        failures.push(Failure { item: "Preparation worker".into(), reason: error.to_string() });
                        result = Some(latest);
                        return Update::Done;
                    }
                }
            }
            let (current, before, unit) = if warming_pipelines {
                (latest.pipelines, initial.pipelines.ready, "pipelines")
            } else {
                (latest.shaders, initial.shaders.ready, "shaders")
            };
            let now = Instant::now();
            let mut display = meter(latest, current, before, unit, now.duration_since(started), failures.first());
            display.text.push_str(&format!("\nTotal elapsed {}", elapsed_text(now.duration_since(began))));
            if let Some(message) = activity.stalled(now) {
                display.text.push_str(&format!("\n{message}"));
                display.percent = None;
            }
            Update::Progress(display)
        },
    )? {
        return Ok(None);
    }
    Ok(result.map(|counts| PreparationResult { counts, failures, elapsed: began.elapsed(), verified }))
}

fn meter(inventory: Inventory, counts: Counts, initial: usize, unit: &str, elapsed: Duration, failure: Option<&Failure>) -> Meter {
    let new = (counts.ready + counts.failed).saturating_sub(initial);
    let rate = new as f64 / elapsed.as_secs_f64().max(0.001);
    let remaining = counts.total.saturating_sub(counts.ready + counts.failed);
    let estimate = if rate > 0.0 {
        let seconds = (remaining as f64 / rate).ceil() as u64;
        format!("{} min {:02} sec remaining", seconds / 60, seconds % 60)
    } else {
        "Calculating time remaining…".to_owned()
    };
    let failure = failure.map(|failure| format!("\n\n{}", failure.describe())).unwrap_or_default();
    Meter {
        text: format!(
            "{}\n{rate:.1} {unit}/sec · {estimate}{failure}",
            inventory.summary()
        ),
        percent: Some(((inventory.shaders.ready + inventory.pipelines.ready) * 100
            / (inventory.shaders.total + inventory.pipelines.total).max(1)).min(100) as u8),
    }
}

fn incomplete(result: &PreparationResult, log: &Path) -> Result<Option<usize>> {
    let problem = result.failures.first().map(Failure::describe).unwrap_or_else(|| {
        if result.counts.pipelines.total == 0 {
            "Pandora has no saved pipeline descriptions for this game build.".into()
        } else {
            "Pandora could not verify every pipeline in the saved driver cache.".into()
        }
    });
    let impact = "If you start now, the game may pause to compile missing items. Effects can be missing if a pipeline still cannot compile.";
    loop {
        let selection = dialog::choose(
            "Preparation is incomplete",
            &format!("{}\nTotal elapsed {}\n\n{problem}\n\n{impact}", result.counts.summary(), elapsed_text(result.elapsed)),
            &["Retry\nResume with the shaders and pipelines already saved.",
              "Details\nShow the failure and the preparation log location.",
              "Start now\nContinue into the game."],
        )?;
        if selection != Some(1) {
            return Ok(selection);
        }
        let detail = result.failures.iter().take(3).map(Failure::describe).collect::<Vec<_>>().join("\n\n");
        let detail = if detail.is_empty() { &problem } else { &detail };
        if dialog::choose(
            "Preparation details",
            &format!("{detail}\n\nPreparation log\n{}", log.display()),
            &["Open log", "Back"],
        )? == Some(0) {
            if let Err(error) = dialog::open_log(log) {
                dialog::error(&error.to_string());
            }
        }
    }
}

pub enum Launch {
    Cancel,
    Start(Option<Worker>),
}

pub fn choose(
    exe: &Path,
    log: &Path,
    saved: Option<&str>,
    force: bool,
    save: impl Fn(&str) -> Result<()>,
) -> Result<Launch> {
    let mut worker = Worker::spawn(exe, log)?;
    let Some(mut state) = wait_for_state(&worker, saved.is_none() || force)? else {
        return Ok(Launch::Cancel);
    };
    let choice = state.choice(saved);
    if !force && state.counts.ready() && (saved.is_none() || choice.is_some()) {
        save(&state.record("prepare"))?;
        return Ok(Launch::Start(None));
    }
    let mismatch = if saved.is_some() && choice.is_none() {
        "\n\nThe game build, Pandora version, shader settings, GPU or driver changed."
    } else {
        ""
    };
    let selection = if force {
        Some(0)
    } else {
        dialog::choose(
            "Prepare shaders and pipelines before playing?",
            &format!("{}{mismatch}", state.counts.summary()),
            &[
                "Prepare now\nCompile missing shaders and recorded pipelines. You can cancel and resume later.",
                "Start now\nPrepare in the background. You may see stutter while playing.",
            ],
        )?
    };
    match selection {
        Some(0) => loop {
            save(&state.record("prepare"))?;
            worker.send("prepare")?;
            let Some(result) = wait_for_preparation(&worker, state.counts)? else {
                return Ok(Launch::Cancel);
            };
            // The final fresh-process probe is authoritative. A failed store
            // can race another worker storing the same driver pipeline.
            if result.verified && result.counts.ready() {
                return Ok(Launch::Start(None));
            }
            match incomplete(&result, log)? {
                Some(0) => {
                    drop(worker);
                    worker = Worker::spawn(exe, log)?;
                    let Some(rescanned) = wait_for_state(&worker, true)? else {
                        return Ok(Launch::Cancel);
                    };
                    state = rescanned;
                }
                Some(2) => {
                    save(&state.record("start"))?;
                    return Ok(Launch::Start(None));
                }
                _ => return Ok(Launch::Cancel),
            }
        },
        Some(1) => {
            save(&state.record("start"))?;
            worker.background()?;
            Ok(Launch::Start(Some(worker)))
        }
        _ => Ok(Launch::Cancel),
    }
}

pub fn prepare_only(exe: &Path, log: &Path) -> Result<()> {
    let mut worker = Worker::spawn(exe, log)?;
    let state = wait_for_state(&worker, false)?.context("No preparation status")?;
    println!("{}", state.counts.summary());
    worker.send("prepare")?;
    while let Ok(line) = worker.lines.recv() {
        if line.strip_prefix("setup ").and_then(ActivityEvent::parse).is_some() {
            continue;
        }
        if let Some(failure) = Failure::parse(&line) {
            println!("{}", failure.describe());
            continue;
        }
        let (phase, counts) = preparation_update(&line)?;
        println!("{}", counts.summary());
        if phase == "done" {
            anyhow::ensure!(counts.ready(), "Preparation is incomplete. See {}", log.display());
            return Ok(());
        }
    }
    bail!("Preparation stopped. See {}", log.display());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failure_protocol_preserves_the_item_and_the_driver_reason() {
        let line = "setup failure Compute pipeline for a synthetic pass (ab)\tThe driver ran out of memory (0x8007000E).";
        let failure = Failure::parse(line).expect("failure status");
        assert_eq!(failure.item, "Compute pipeline for a synthetic pass (ab)");
        assert_eq!(failure.reason, "The driver ran out of memory (0x8007000E).");
        assert!(Failure::parse("setup failure incomplete status").is_none());
    }

    #[test]
    fn stall_reports_the_oldest_active_item_and_clears_on_completion() {
        let began = Instant::now();
        let at = |s| began + Duration::from_secs(s);
        let mut activity = Activity { step: ("warming pipelines".into(), began), active: BTreeMap::new(), last_progress: began };
        activity.advance(ActivityEvent::Begin("p0", "the first pipeline"), at(1));
        activity.advance(ActivityEvent::Begin("p1", "the second pipeline"), at(2));
        assert!(activity.stalled(at(10)).is_none());
        assert_eq!(activity.stalled(at(12)).as_deref(), Some("Still working on the first pipeline, 11 sec since it started"));
        activity.advance(ActivityEvent::End("p0"), at(13));
        assert!(activity.stalled(at(14)).is_none());
        assert_eq!(activity.stalled(at(24)).as_deref(), Some("Still working on the second pipeline, 22 sec since it started"));
    }

    #[test]
    fn ready_requires_both_caches_and_a_recorded_inventory() {
        let cold = parse_inventory(&["0", "2", "0", "0", "3", "0"]).unwrap();
        let shaders = parse_inventory(&["2", "2", "0", "0", "3", "0"]).unwrap();
        let partial = parse_inventory(&["2", "2", "0", "2", "3", "1"]).unwrap();
        let complete = parse_inventory(&["2", "2", "0", "3", "3", "0"]).unwrap();
        let unknown = parse_inventory(&["2", "2", "0", "0", "0", "0"]).unwrap();
        for inventory in [cold, shaders, partial, unknown] {
            assert!(!inventory.ready());
        }
        assert!(complete.ready());
        assert!(parse_inventory(&["2", "2", "1", "3", "3", "0"]).is_err());
    }

    #[test]
    fn inventory_counts_only_unique_programs_and_usable_entries() {
        let mut counts = Counts::default();
        let mut seen = HashSet::new();
        assert!(missing(b"uncached", &mut seen, &mut counts, |_| false));
        assert!(!missing(b"cached", &mut seen, &mut counts, |_| true));
        assert!(!missing(b"cached", &mut seen, &mut counts, |_| panic!(
            "duplicate probed"
        )));
        assert_eq!(
            counts,
            Counts {
                ready: 1,
                total: 2,
                failed: 0
            }
        );
    }

    #[test]
    fn version_adapter_driver_and_game_changes_invalidate_saved_choice() {
        let exe = blake3::hash(b"synthetic executable");
        let keys = HashSet::from([blake3::hash(b"synthetic shader")]);
        let state = |version, profile, exe| State {
            counts: Inventory::default(),
            fingerprint: fingerprint(version, profile, exe, &keys),
        };
        let previous = state("1", &[1; 32], &exe).record("start");
        assert_eq!(
            state("1", &[1; 32], &exe).choice(Some(&previous)),
            Some("start")
        );
        assert_eq!(state("2", &[1; 32], &exe).choice(Some(&previous)), None);
        assert_eq!(state("1", &[2; 32], &exe).choice(Some(&previous)), None);
        assert_eq!(
            state("1", &[1; 32], &blake3::hash(b"different game")).choice(Some(&previous)),
            None
        );
    }

    #[test]
    fn interrupted_preparation_resumes_from_published_cache_entries() {
        let dir = tempfile::tempdir().unwrap();
        let inputs = [b"a", b"b", b"c"];
        let scan = || {
            let mut counts = Counts::default();
            let mut seen = HashSet::new();
            let pending = inputs
                .into_iter()
                .filter(|input| {
                    missing(*input, &mut seen, &mut counts, |bytes| {
                        dir.path()
                            .join(blake3::hash(bytes).to_hex().as_str())
                            .is_file()
                    })
                })
                .collect::<Vec<_>>();
            (counts, pending)
        };
        assert_eq!(scan().1, inputs);
        std::fs::write(
            dir.path().join(blake3::hash(b"a").to_hex().as_str()),
            b"complete",
        )
        .unwrap();
        assert_eq!(
            scan(),
            (
                Counts {
                    ready: 1,
                    total: 3,
                    failed: 0
                },
                vec![b"b", b"c"]
            )
        );
    }
}
