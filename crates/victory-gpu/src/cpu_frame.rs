//! QPC evidence for the engine's frame-to-Present chain. Records are written
//! per thread so the trace never needs a lock shared by recording workers.
//! The recording ID survives a hand-off and changes when the list is reset.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fs::File;
use std::io::{BufWriter, Write};
use std::path::PathBuf;
use std::sync::{Mutex, OnceLock};
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

#[repr(u64)]
#[derive(Clone, Copy)]
pub enum Event {
    Frame = 1,
    OriginSent,
    OriginReceived,
    PresentSent,
    Present,
    RecordBegin,
    RecordEnd,
    PacketList,
    SubmitList,
    Submit,
    Execute,
    Close,
    Command,
    Descriptor,
    Resource,
    Lock,
    GpuWait,
    FlipWait,
    Dxgi,
    Walker,
    ThreadCpu,
    Frequency,
    Packet,
    PacketReady,
    FifoWait,
    FrameList,
    TextureCompare,
    JobSent,
    JobBegin,
    JobEnd,
    JobWaitBegin,
    JobWaitEnd,
}

thread_local! {
    static FRAME: Cell<Option<u32>> = const { Cell::new(None) };
    static JOB: Cell<Option<Job>> = const { Cell::new(None) };
    static FILE: RefCell<Option<BufWriter<File>>> = const { RefCell::new(None) };
}

fn folder() -> Option<&'static PathBuf> {
    static FOLDER: OnceLock<Option<PathBuf>> = OnceLock::new();
    FOLDER.get_or_init(|| {
        let path = PathBuf::from(crate::hot::var("VICTORY_CPU_FRAME_TRACE")?);
        if let Err(error) = victory_core::policy::ensure_outside_repo(&path) {
            tracing::warn!(%error, "CPU frame trace directory rejected");
            return None;
        }
        if path.is_dir() {
            Some(path)
        } else {
            tracing::warn!(?path, "CPU frame trace directory is unavailable");
            None
        }
    }).as_ref()
}

#[inline]
pub fn enabled() -> bool {
    folder().is_some()
}

/// A producer thread retains the exact frame that was passed at its begin
/// edge. Recording workers and the submit worker have their own context;
/// neither reads the most recent render begin from shared state.
pub fn frame_begin(frame: u32) {
    if enabled() {
        FRAME.set(Some(frame));
        point(Event::Frame, u64::from(frame), 0);
        thread_cpu();
    }
}

pub fn producer_frame() -> Option<u32> {
    JOB.get().map(|job| job.frame).or_else(|| FRAME.get())
}

#[derive(Clone, Copy)]
struct Job {
    id: u64,
    frame: u32,
}

fn jobs() -> std::sync::MutexGuard<'static, HashMap<u64, Job>> {
    static JOBS: OnceLock<Mutex<HashMap<u64, Job>>> = OnceLock::new();
    JOBS.get_or_init(Default::default).lock().unwrap_or_else(|e| e.into_inner())
}

/// A checked scheduler record belongs to the frame that issued it. The
/// slot can be reused only after the renderer has joined its completion.
pub fn job_sent(record: u64) {
    if let Some(frame) = FRAME.get() {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let job = Job { id: NEXT.fetch_add(1, Relaxed), frame };
        jobs().insert(record, job);
        point(Event::JobSent, job.id, u64::from(frame));
    }
}

pub fn job_begin(record: u64) {
    let job = jobs().get(&record).copied();
    JOB.set(job);
    if let Some(job) = job {
        point(Event::JobBegin, job.id, u64::from(job.frame));
    }
}

pub fn job_end() {
    if let Some(job) = JOB.take() {
        point(Event::JobEnd, job.id, u64::from(job.frame));
    }
}

pub fn job_wait(record: u64, ended: bool) {
    let job = {
        let mut jobs = jobs();
        if ended { jobs.remove(&record) } else { jobs.get(&record).copied() }
    };
    if let Some(job) = job {
        point(if ended { Event::JobWaitEnd } else { Event::JobWaitBegin }, job.id, u64::from(job.frame));
    }
}

/// Identifier of this checkout. The producer's authoritative packet names
/// the same checkout even when the thread recording it has no frame ID.
#[derive(Default)]
pub(crate) struct Recording {
    id: AtomicU64,
    frame: AtomicU64,
}

impl Recording {
    pub(crate) fn begin(&self) {
        self.frame.store(0, Relaxed);
        self.id.store(0, Relaxed);
        self.id();
    }

    pub(crate) fn id(&self) -> u64 {
        let id = self.id.load(Relaxed);
        if id != 0 {
            return id;
        }
        static NEXT: AtomicU64 = AtomicU64::new(1);
        let id = NEXT.fetch_add(1, Relaxed);
        match self.id.compare_exchange(0, id, Relaxed, Relaxed) {
            Ok(_) => {
                point(Event::RecordBegin, id, producer_frame().map_or(u64::MAX, u64::from));
                id
            }
            Err(live) => live,
        }
    }

    pub(crate) fn tag(&self, frame: Option<u32>) -> u64 {
        let id = self.id();
        if let Some(frame) = frame {
            let frame = u64::from(frame);
            match self.frame.compare_exchange(0, frame + 1, Relaxed, Relaxed) {
                Ok(_) => point(Event::FrameList, id, frame),
                Err(previous) if previous == frame + 1 => {}
                Err(previous) => tracing::warn!(id, previous = previous - 1, frame, "CPU frame trace list has two producers"),
            }
        }
        id
    }

    pub(crate) fn frame(&self) -> Option<u64> {
        self.frame.load(Relaxed).checked_sub(1)
    }
}

/// A producer tags the live checkout before the FIFO can release its list.
///
/// # Safety
/// The caller owns a valid console command list in the engine packet.
pub unsafe fn packet_recording(list: usize, frame: Option<u32>) -> u64 {
    // SAFETY: the checked ring's list record retains this list until submit.
    unsafe { crate::list::trace_packet(list as crate::object::This, frame) }
}

pub fn producer_done() {
    FRAME.set(None);
}

pub fn point(kind: Event, a: u64, b: u64) {
    if let Some(folder) = folder() {
        let now = ticks();
        write(folder, kind, now, now, a, b);
    }
}

pub fn ticks() -> u64 {
    crate::timeline::ticks()
}

pub fn point_at(kind: Event, at: u64, a: u64, b: u64) {
    if let Some(folder) = folder() {
        write(folder, kind, at, at, a, b);
    }
}

pub struct Span {
    kind: Event,
    start: u64,
    a: u64,
    b: u64,
}

impl Drop for Span {
    fn drop(&mut self) {
        if let Some(folder) = folder() {
            write(folder, self.kind, self.start, crate::timeline::ticks(), self.a, self.b);
        }
    }
}

#[inline]
pub fn span(kind: Event, a: u64, b: u64) -> Option<Span> {
    enabled().then(|| Span { kind, start: crate::timeline::ticks(), a, b })
}

pub(crate) fn thread_cpu() {
    if enabled() && let Some((user, kernel)) = crate::copystat::read_thread_times() {
        point(Event::ThreadCpu, user, kernel);
    }
}

fn write(folder: &PathBuf, kind: Event, start: u64, end: u64, a: u64, b: u64) {
    thread_local! { static FAILED: Cell<bool> = const { Cell::new(false) }; }
    if FAILED.get() {
        return;
    }
    let result = FILE.with_borrow_mut(|file| -> std::io::Result<()> {
        if file.is_none() {
            // SAFETY: this query has no arguments or borrowing requirements.
            let tid = unsafe { windows_sys::Win32::System::Threading::GetCurrentThreadId() };
            let mut writer = BufWriter::with_capacity(64 * 1024, File::create(folder.join(format!("{tid}.qpc")))?);
            let mut frequency = 0;
            // SAFETY: the performance counter frequency writes one value.
            unsafe { windows_sys::Win32::System::Performance::QueryPerformanceFrequency(&mut frequency) };
            write_record(&mut writer, Event::Frequency, start, start, frequency as u64, u64::from(tid))?;
            *file = Some(writer);
        }
        if let Some(file) = file {
            write_record(file, kind, start, end, a, b)?;
        }
        Ok(())
    });
    if let Err(error) = result {
        FAILED.set(true);
        tracing::warn!(%error, "CPU frame trace write failed");
    }
}

fn write_record(file: &mut impl Write, kind: Event, start: u64, end: u64, a: u64, b: u64) -> std::io::Result<()> {
    let mut record = [0; 40];
    for (field, value) in record.chunks_exact_mut(8).zip([kind as u64, start, end, a, b]) {
        field.copy_from_slice(&value.to_le_bytes());
    }
    file.write_all(&record)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_checkout_survives_transfer_and_is_renewed_on_reset() {
        let list = Recording::default();
        list.begin();
        let first = list.id();
        assert_eq!(list.tag(Some(31)), first);
        let list = std::thread::spawn(move || {
            assert_eq!(list.id(), first);
            assert_eq!(list.frame(), Some(31));
            list
        }).join().unwrap();
        list.begin();
        assert_ne!(list.id(), first);
        assert_eq!(list.frame(), None);
    }

    #[test]
    fn a_job_uses_its_published_frame_on_a_different_thread() {
        const RECORD: u64 = 123;
        FRAME.set(Some(31));
        job_sent(RECORD);
        FRAME.set(Some(32));
        std::thread::spawn(|| {
            assert_eq!(producer_frame(), None);
            job_begin(RECORD);
            assert_eq!(producer_frame(), Some(31));
            job_end();
            assert_eq!(producer_frame(), None);
        }).join().unwrap();
        job_wait(RECORD, true);
        FRAME.set(None);
    }
}
