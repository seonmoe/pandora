//! Cached writeback publication for the optional engine dynamic-buffer route.

use std::sync::OnceLock;
use victory_loader::callhook::{self, Regs};

const WRITEBACK: usize = 0x4E4B670;
const WRITEBACK_ENTRY: &[u8] = &[0x48, 0x8D, 0x44, 0x0A, 0xFF];

static IMAGE: OnceLock<usize> = OnceLock::new();

pub fn asked() -> bool {
    victory_gpu::pandora_shared_native::enabled()
        && std::env::var_os("VICTORY_ENGINE_DYNAMIC").is_some_and(|v| v == "1")
}

unsafe extern "C" fn writeback(regs: *mut Regs) {
    let Some(&base) = IMAGE.get() else { return };
    // SAFETY: this entry observer receives the checked writeback ABI.
    let regs = unsafe { &*regs };
    // The prefix and typed backing have different publication points.
    if !matches!(regs.ret.wrapping_sub(base as u64), 0x2678266 | 0x2678278 | 0x267828A | 0x267829D) {
        victory_gpu::pandora_engine_dynamic::publish(regs.rcx, regs.rdx);
    }
}

/// Observe exact cached writebacks without changing the shared aperture.
///
/// # Safety
/// The mapped image is quiescent and remains mapped for the hook's lifetime.
pub unsafe fn install(base: usize, size: usize, known_build: bool) {
    if !known_build || size < WRITEBACK + WRITEBACK_ENTRY.len() {
        return;
    }
    // SAFETY: the probe is within the checked mapped image.
    let found = unsafe { std::slice::from_raw_parts((base + WRITEBACK) as *const u8, WRITEBACK_ENTRY.len()) };
    if found != WRITEBACK_ENTRY {
        tracing::warn!("dynamic publication writeback signature differs");
        return;
    }
    let _ = IMAGE.set(base);
    // SAFETY: whole checked prologue, with all title threads quiescent.
    if let Err(error) = unsafe { callhook::hook_entry(base + WRITEBACK, WRITEBACK_ENTRY, writeback) } {
        tracing::warn!(%error, "dynamic publication hook installation failed");
        return;
    }
    victory_gpu::pandora_engine_dynamic::enable();
    tracing::info!("dynamic CPU publication hooked at cached writeback");
}
