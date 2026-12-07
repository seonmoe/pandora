//! Recording ownership of native descriptor generations. A recording starts
//! pinning on its first bind, potentially well before it joins a flight.

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Mutex;
use std::time::Instant;

#[derive(Default)]
struct State {
    frame: u64,
    holds: BTreeMap<(usize, usize, bool, u64), Hold>,
    pool_writes: u64,
    table_writes: u64,
    table_refreshes: u64,
    worst: [u64; 4],
    sampled_limit: bool,
}

struct Hold {
    frame: u64,
    start: Instant,
    flight: Option<(u64, u64, Instant)>,
}

static STATE: Mutex<State> = Mutex::new(State {
    frame: 0, holds: BTreeMap::new(), pool_writes: 0, table_writes: 0, table_refreshes: 0,
    worst: [0; 4], sampled_limit: false,
});

pub(crate) fn enabled() -> bool {
    crate::asked_for!("VICTORY_NATIVE_HEAP_TRACE")
}

pub(crate) struct RecordingUse((usize, usize, bool, u64));

impl RecordingUse {
    pub(crate) fn new(recording: usize, version: usize, identity: bool, directory: u64) -> Self {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let key = (recording, version, identity, directory);
        let hold = Hold { frame: state.frame, start: Instant::now(), flight: None };
        state.holds.insert(key, hold);
        Self(key)
    }

    pub(crate) fn flight(&self, number: u64) {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        let frame = state.frame;
        if let Some(hold) = state.holds.get_mut(&self.0) {
            hold.flight.get_or_insert_with(|| (number, frame, Instant::now()));
        }
    }
}

impl Drop for RecordingUse {
    fn drop(&mut self) {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(hold) = state.holds.remove(&self.0) {
            let frame = state.frame;
            let now = Instant::now();
            let (_, submitted_frame, submitted) = hold.flight.unwrap_or((0, frame, now));
            let ages = [submitted_frame - hold.frame, frame - submitted_frame,
                submitted.duration_since(hold.start).as_micros() as u64,
                now.duration_since(submitted).as_micros() as u64];
            for (worst, age) in state.worst.iter_mut().zip(ages) {
                *worst = (*worst).max(age);
            }
        }
    }
}

pub(crate) fn write(slot: u32) {
    if enabled() {
        let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
        if slot < super::publication::PERSISTENT_TABLE_OFFSET as u32 / 32 {
            state.pool_writes += 1;
        } else {
            state.table_writes += 1;
        }
    }
}

pub(crate) fn frame() {
    if enabled() {
        STATE.lock().unwrap_or_else(|e| e.into_inner()).frame += 1;
    }
}

pub(super) fn refresh() {
    if enabled() {
        STATE.lock().unwrap_or_else(|e| e.into_inner()).table_refreshes += 1;
    }
}

pub(crate) fn limit() {
    let mut state = STATE.lock().unwrap_or_else(|e| e.into_inner());
    if !state.sampled_limit {
        state.sampled_limit = true;
        sample(&state, "first version limit");
    }
}

pub(crate) fn line() {
    if enabled() {
        sample(&STATE.lock().unwrap_or_else(|e| e.into_inner()), "publication sample");
    }
}

fn sample(state: &State, event: &'static str) {
    let now = Instant::now();
    let mut recordings = BTreeMap::<usize, BTreeSet<(usize, u64)>>::new();
    let mut flights = BTreeSet::new();
    let mut versions = BTreeMap::<usize, [u64; 4]>::new();
    let mut oldest_open = (0, 0);
    let mut oldest_flight = (0, 0);
    for (&(recording, version, identity, directory), hold) in &state.holds {
        recordings.entry(recording).or_default().insert((version, directory));
        let counts = versions.entry(version).or_default();
        if let Some((number, frame, start)) = hold.flight {
            flights.insert(number);
            counts[2 + usize::from(identity)] += 1;
            oldest_flight = oldest_flight.max((state.frame - frame, now.duration_since(start).as_micros()));
        } else {
            counts[usize::from(identity)] += 1;
            oldest_open = oldest_open.max((state.frame - hold.frame, now.duration_since(hold.start).as_micros()));
        }
    }
    let max_per_recording = recordings.values().map(BTreeSet::len).max().unwrap_or(0);
    tracing::info!(event, frame = state.frame, recordings = recordings.len(), flights = flights.len(),
        max_per_recording, ?versions, ?oldest_open, ?oldest_flight, max_retired = ?state.worst,
        pool_writes = state.pool_writes, table_writes = state.table_writes, table_refreshes = state.table_refreshes,
        "native descriptor version owners (open tables, open identity, flight tables, flight identity)");
}
