//! Read the engine's publishing boundary while it still owns the packet
//! records. The matching consumer uses the same list checkout IDs.

use std::cell::Cell;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use victory_gpu::cpu_frame::{self, Event};
use victory_loader::callhook;

type Publish = unsafe extern "system" fn(usize, u8, *const u8, u32, u32, u32, usize, usize, usize, u64) -> i64;
static ORIGINAL: OnceLock<Publish> = OnceLock::new();
static FIFO_WAIT: OnceLock<FifoWait> = OnceLock::new();
static FIFO_READY: OnceLock<usize> = OnceLock::new();
static NEXT_PACKET: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static READY: Cell<u64> = const { Cell::new(0) };
}

type FifoWait = unsafe extern "system" fn(usize, u32, *mut u64) -> u8;

unsafe extern "C" fn ready(_: *mut callhook::Regs, _: u64) {
    // The packet is in the FIFO, under the mutex about to be released.
    READY.set(cpu_frame::ticks());
}

unsafe extern "C" fn job_sent(_: *mut callhook::Regs, record: u64) {
    cpu_frame::job_sent(record);
}

unsafe extern "C" fn job_begin(_: *mut callhook::Regs, record: u64) {
    cpu_frame::job_begin(record);
}

unsafe extern "C" fn job_end(_: *mut callhook::Regs, _: u64) {
    cpu_frame::job_end();
}

unsafe extern "C" fn job_wait_begin(_: *mut callhook::Regs, record: u64) {
    cpu_frame::job_wait(record.wrapping_sub(0x28), false);
}

unsafe extern "C" fn job_wait_end(_: *mut callhook::Regs, record: u64) {
    cpu_frame::job_wait(record.wrapping_sub(0x28), true);
}

unsafe extern "system" fn fifo_wait(address: usize, count: u32, state: *mut u64) -> u8 {
    let Some(wait) = FIFO_WAIT.get() else { std::process::abort() };
    let trace = if FIFO_READY.get() == Some(&address) {
        cpu_frame::span(Event::FifoWait, address as u64, u64::from(count))
    } else {
        None
    };
    // SAFETY: this wrapper forwards the worker's original live semaphore and state slot.
    let result = unsafe { wait(address, count, state) };
    drop(trace);
    result
}

#[allow(clippy::too_many_arguments)]
unsafe extern "system" fn publish(
    queue: usize, queue_id: u8, records: *const u8, capacity: u32, first: u32,
    count: u32, credit: usize, fence: usize, context: usize, sequence: u64,
) -> i64 {
    let Some(original) = ORIGINAL.get() else { std::process::abort() };
    let current = cpu_frame::producer_frame();
    let frame = current.map_or(u64::MAX, u64::from);
    let packet = NEXT_PACKET.fetch_add(1, Relaxed);
    let trace = cpu_frame::span(Event::Packet, packet, frame);
    if !records.is_null() && (1..=256).contains(&capacity) && first < capacity && count <= capacity {
        for offset in 0..count {
            let index = (first + offset) % capacity;
            // SAFETY: the checked producer passes this range of live 80-byte ring
            // records while it owns them, before it releases the worker.
            let record = unsafe { records.add(index as usize * 80) };
            // SAFETY: the common tag is the first byte of every record.
            let kind = unsafe { record.read() };
            match kind {
                0 => {
                    // SAFETY: type zero names the retained console list at +8.
                    let list = unsafe { record.add(8).cast::<usize>().read_unaligned() };
                    // SAFETY: this packet retains its closed list until the worker consumes it.
                    let id = unsafe { cpu_frame::packet_recording(list, current) };
                    cpu_frame::point(Event::PacketList, id, packet);
                }
                2 | 3 => {
                    // SAFETY: these two packet forms carry the display token at
                    // the same offsets used by the existing worker hooks.
                    let token = unsafe { record.add(if kind == 2 { 72 } else { 16 }).cast::<u64>().read_unaligned() };
                    cpu_frame::point(if kind == 2 { Event::PresentSent } else { Event::OriginSent }, token, frame);
                    if kind == 2 {
                        cpu_frame::producer_done();
                    }
                }
                _ => {}
            }
        }
    }
    // SAFETY: pass the checked producer's original arguments and their ownership on unchanged.
    let result = unsafe { original(queue, queue_id, records, capacity, first, count, credit, fence, context, sequence) };
    let at = READY.replace(0);
    drop(trace);
    if at != 0 {
        cpu_frame::point_at(Event::PacketReady, at, packet, queue as u64);
    }
    result
}

pub(super) unsafe fn install(base: usize, size: usize) {
    const ENTRY: usize = 0x1f6330;
    const WINDOW: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54];
    if !cpu_frame::enabled() || ENTRY + WINDOW.len() > size {
        return;
    }
    // SAFETY: the verified image is quiescent and this checks the whole relocated prologue.
    match unsafe { callhook::replace_entry(base + ENTRY, WINDOW, publish as *const () as usize) } {
        Ok(original) => {
            // SAFETY: the relocated entry implements the producer ABI above.
            let _ = ORIGINAL.set(unsafe { std::mem::transmute::<usize, Publish>(original) });
        }
        Err(error) => tracing::warn!(%error, "CPU frame trace producer entry differs"),
    }
    const RELEASE: usize = 0x1f64fe;
    const UNLOCK: usize = 0x4e9b630;
    const WAIT: usize = 0x6180;
    const WAIT_WINDOW: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54];
    const READY_WORD: usize = 0x75e0dd0;
    if [RELEASE + 5, UNLOCK, WAIT + WAIT_WINDOW.len(), READY_WORD + 8].into_iter().any(|end| end > size) {
        return;
    }
    // SAFETY: the call site is checked in the quiescent image. The hook only
    // saves a counter value in the packet producer's own thread-local storage.
    if let Err(error) = unsafe {
        callhook::redirect_call_with_register(base + RELEASE, base + UNLOCK, callhook::IntegerReg::Si, ready)
    } {
        tracing::warn!(%error, "CPU frame trace publication point differs");
    }
    let _ = FIFO_READY.set(base + READY_WORD);
    // SAFETY: the semaphore entry is checked before installing its ABI wrapper.
    match unsafe { callhook::replace_entry(base + WAIT, WAIT_WINDOW, fifo_wait as *const () as usize) } {
        Ok(original) => {
            // SAFETY: the relocated entry implements FifoWait.
            let _ = FIFO_WAIT.set(unsafe { std::mem::transmute::<usize, FifoWait>(original) });
        }
        Err(error) => tracing::warn!(%error, "CPU frame trace FIFO wait point differs"),
    }

    use callhook::IntegerReg::R14;
    type AtRegister = unsafe extern "C" fn(*mut callhook::Regs, u64);
    // At the producer R14 points to the scheduler record before it is put
    // in the worker queue. The worker calls the record body and its actual
    // completion event with the same R14. The render join keeps the
    // record's trailing field in R14 across its wait and registration.
    for (site, target, reg, observe) in [
        (0x43c3c67, 0x55cc030, R14, job_sent as AtRegister),
        (0x43c430f, 0x43c4370, R14, job_begin),
        (0x43c4318, 0x5930, R14, job_end),
        (0x43c3d58, 0x1784d0, R14, job_wait_begin),
        (0x43c3d69, 0x51706a0, R14, job_wait_end),
    ] {
        if site + 5 > size || target >= size {
            break;
        }
        // SAFETY: the checked calls are in the quiescent image. Each uses
        // the Win64 call stack and the specified register is live there.
        if let Err(error) = unsafe { callhook::redirect_call_with_register(base + site, base + target, reg, observe) } {
            tracing::warn!(%error, site, "CPU frame trace scheduler call differs");
        }
    }
}
