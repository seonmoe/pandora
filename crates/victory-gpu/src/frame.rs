//! Frame events at the engine's display worker hand-off.
//!
//! The worker's begin record names the engine frame. Its flip waits for
//! an available native presentation slot, and DXGI implements the refresh
//! interval of the present. The engine's queue fence still owns retirement.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{E_INVALIDARG, E_NOTIMPL, HRESULT, S_FALSE, S_OK, This};
use std::sync::atomic::{AtomicU64, Ordering};
#[cfg(windows)]
use std::{cell::Cell, sync::atomic::AtomicU32};

const ORIGIN: u32 = 0;
const FLIP: u32 = 2;
const TOKEN_ON_TIMEOUT: u32 = 2;

static FRAME: AtomicU64 = AtomicU64::new(0);
#[cfg(windows)]
static LATENCY: AtomicU32 = AtomicU32::new(3);
#[cfg(windows)]
static REFRESHES: AtomicU32 = AtomicU32::new(0);

#[cfg(windows)]
thread_local! {
    static ORIGIN_TOKEN: Cell<Option<u64>> = const { Cell::new(None) };
}

/// The checked render-frame begin edge carries the exact engine generation.
pub fn engine_frame(frame: u32) {
    FRAME.store(u64::from(frame), Ordering::Relaxed);
}

/// The submit worker's type-three record contains the engine's frame ID.
/// An all-ones value means the engine disabled its display token.
#[cfg(windows)]
pub fn worker_origin(frame: u64) {
    ORIGIN_TOKEN.set((frame != u64::MAX).then_some(frame));
}

/// Refresh divisor after the engine has selected a display mode and applied
/// its interval policy. Only the engine's explicit no-limit rate bypasses it.
#[cfg(windows)]
pub fn engine_interval(refreshes: u32) {
    REFRESHES.store(refreshes.min(4), Ordering::Relaxed);
}

#[cfg(windows)]
pub(crate) fn interval() -> u32 {
    REFRESHES.load(Ordering::Relaxed)
}

#[cfg(windows)]
pub(crate) fn latency() -> u32 {
    LATENCY.load(Ordering::Relaxed)
}

/// The engine supplies the pipeline depth at its interval update. Its
/// already selected refresh divisor is delivered by the checked call.
pub(crate) extern "system" fn set_interval(
    _: This, _output: This, _length: u32, period: u32, flags: u32,
) -> HRESULT {
    if !(1..=16).contains(&period) || flags != 0 {
        return E_INVALIDARG;
    }
    #[cfg(windows)]
    LATENCY.store(period, Ordering::Relaxed);
    S_OK
}

/// The engine updates the origin schedule when its interval changes
/// and registers a zero-offset flip at startup. The checked origin call
/// polls with token-on-timeout. The flip is backed by the DXGI slot.
pub(crate) extern "system" fn schedule(
    _: This, kind: u32, offset: u32, _list: *const u8, flags: u32,
) -> HRESULT {
    if flags == 0 && (kind == ORIGIN || kind == FLIP && offset == 0) { S_OK } else { E_NOTIMPL }
}

pub(crate) fn current() -> u64 {
    FRAME.load(Ordering::Relaxed)
}

#[cfg(test)]
pub(crate) fn test_advance() {
    FRAME.fetch_add(1, Ordering::Relaxed);
}

/// The checked origin call is nonblocking. Its early token comes directly
/// from the worker record. The blocking flip waits for DXGI frame latency.
pub(crate) extern "system" fn wait(
    _: This, kind: u32, timeout_ms: u32, _list: *const u8, flags: u32, token: *mut u64,
) -> HRESULT {
    match kind {
        ORIGIN if timeout_ms == 0 => {
            #[cfg(windows)]
            let origin = ORIGIN_TOKEN.take();
            #[cfg(not(windows))]
            let origin = None;
            if flags & TOKEN_ON_TIMEOUT != 0 && !token.is_null()
                && let Some(origin) = origin
            {
                // SAFETY: this ABI argument is the engine's writable token slot.
                unsafe { token.write(origin) };
            }
            S_FALSE
        }
        #[cfg(windows)]
        FLIP if flags == 0 => {
            // The first present creates the swap chain and has a free slot.
            crate::host::host_made().map_or(S_OK, |host| host.wait_for_present_slot(timeout_ms))
        }
        _ => E_NOTIMPL,
    }
}

/// Device method. The native presentation statistics have a different
/// layout from the console display event statistics.
pub(crate) extern "system" fn statistics(
    _: This, _token: u64, _kinds: u32, count: *mut u32, _out: *mut u8,
) -> HRESULT {
    if !count.is_null() {
        // SAFETY: the title supplied a non-null count pointer.
        unsafe { count.write(0) };
    }
    S_OK
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    #[test]
    fn engine_schedules_both_origin_and_flip() {
        let null = std::ptr::null();
        assert_eq!(schedule(null, ORIGIN, 0, null.cast(), 0), S_OK);
        assert_eq!(schedule(null, FLIP, 0, null.cast(), 0), S_OK);
    }

    #[test]
    fn early_origin_returns_the_engine_record_and_consumes_it_once() {
        let null = std::ptr::null();
        let mut token = 7;
        worker_origin(716);
        assert_eq!(wait(null, ORIGIN, 0, null.cast(), TOKEN_ON_TIMEOUT, &mut token), S_FALSE);
        assert_eq!(token, 716);
        token = 7;
        assert_eq!(wait(null, ORIGIN, 0, null.cast(), TOKEN_ON_TIMEOUT, &mut token), S_FALSE);
        assert_eq!(token, 7);
        worker_origin(u64::MAX);
        assert_eq!(wait(null, ORIGIN, 0, null.cast(), TOKEN_ON_TIMEOUT, &mut token), S_FALSE);
        assert_eq!(token, 7);
    }
}
