//! CPU read boundaries verified for console build 1.0.2.1. The rotating reader
//! chooses and checks its slot itself. The common lock checks the bytes
//! on successful return, before any caller can read them.

use super::*;
use victory_gpu::{ReadbackReader, check_readback, check_readback_buffer};

const ROTATING: usize = 0x524dab0;
const PHYSICAL_QUERY: usize = 0x2484530;
const HARVEST: usize = 0xba3770;
const HARVEST_CALLS: [usize; 2] = [0x24840f0, 0x2484118];
const POSTBUILD_RETURN: usize = 0x51aae3;

struct Hooks {
    base: usize,
    ring_return: usize,
}

static HOOKS: OnceLock<Hooks> = OnceLock::new();

struct RingCall {
    record: u64,
    ret: u64,
    reader: ReadbackReader,
}

thread_local! {
    static RINGS: RefCell<Vec<RingCall>> = const { RefCell::new(Vec::new()) };
}

/// Read a field of an object passed by a verified title hook.
unsafe fn field<T: Copy>(object: usize, offset: usize) -> T {
    // SAFETY: the caller identifies a live field of this size.
    unsafe { ((object + offset) as *const T).read_unaligned() }
}

unsafe extern "C" fn harvest(regs: *mut Regs) {
    // SAFETY: the verified call passes a live query. The physical-index
    // path checks its individual elements in the getter below.
    unsafe {
        let query = (*regs).rcx as usize;
        if field::<u8>(query, 0x3a) != 2 && field::<usize>(query, 0x40) == 0 {
            let len = field::<u32>(query, 8) as usize * usize::from(field::<u16>(query, 0xc) & 0xfff);
            check_readback_buffer(field(query, 0x60), len, ReadbackReader::Visibility);
        }
    }
}

unsafe extern "C" fn physical_query(regs: *mut Regs) {
    // SAFETY: the verified getter receives the mapped base and the index.
    let (base, index) = unsafe { (field::<usize>((*regs).rcx as usize, 0), (*regs).rdx as u32 as usize) };
    if base != 0 {
        check_readback(base + 8 * index, 8, ReadbackReader::Visibility);
    }
}

unsafe extern "C" fn ring_entered(regs: *mut Regs) {
    let Some(hooks) = HOOKS.get() else { return };
    // SAFETY: the verified entry takes a live ring and a lock record.
    let regs = unsafe { &mut *regs };
    let flags = unsafe { field::<u8>(regs.rcx as usize, 0x54) };
    // Flag 8 is the producer's synchronous path. Flag 2 permits a lock
    // even when the ordinary age gate says the slot is too young.
    let reader = if flags & (8 | 2) == 0 { ReadbackReader::Rotating } else { ReadbackReader::Immediate };
    RINGS.with_borrow_mut(|calls| calls.push(RingCall { record: regs.rdx, ret: regs.ret, reader }));
    regs.ret = hooks.ring_return as u64;
}

unsafe extern "C" fn ring_returned(_: u64, ret: *mut u64) {
    let Some(call) = RINGS.with_borrow_mut(Vec::pop) else { std::process::abort() };
    // SAFETY: the return thunk owns this slot.
    unsafe { ret.write(call.ret) };
}

pub(super) fn locked(record: u64, caller: u64, at: usize, len: usize) {
    let Some(hooks) = HOOKS.get() else { return };
    // SAFETY: the common hook passed its live record after a successful lock.
    if !matches!(unsafe { field::<u8>(record as usize, 0x3c) }, 1 | 3) {
        return;
    }
    let reader = RINGS.with_borrow(|calls| calls.last().filter(|call| call.record == record).map(|call| call.reader));
    let reader = reader.unwrap_or({
        if caller as usize == hooks.base + POSTBUILD_RETURN { ReadbackReader::Postbuild } else { ReadbackReader::Immediate }
    });
    let len = if reader == ReadbackReader::Postbuild { len.min(8) } else { len };
    check_readback(at, len, reader);
}

/// # Safety
/// The mapped image remains live and the title has not started running.
pub(super) unsafe fn install(base: usize, size: usize) -> Result<(), String> {
    let bytes = |rva: usize, len: usize| {
        (rva.checked_add(len)? <= size)
            // SAFETY: the range is inside the mapped image.
            .then(|| unsafe { std::slice::from_raw_parts((base + rva) as *const u8, len) })
    };
    let query = [[0x48, 0x8b, 0x01, 0x8b, 0xca], [0x48, 0x8b, 0x01, 0x89, 0xd1]]
        .into_iter().find(|entry| bytes(PHYSICAL_QUERY, entry.len()) == Some(entry.as_slice()))
        .ok_or_else(|| format!("unexpected visibility getter at {PHYSICAL_QUERY:#x}"))?;
    let entries: &[(usize, &[u8], callhook::Before)] = &[
        (ROTATING, &[0x41, 0x57, 0x41, 0x56, 0x56], ring_entered),
        (PHYSICAL_QUERY, &query, physical_query),
    ];
    for &(rva, prefix, _) in entries {
        if bytes(rva, prefix.len()) != Some(prefix) {
            return Err(format!("unexpected readback entry at {rva:#x}"));
        }
    }
    for site in HARVEST_CALLS {
        if !bytes(site, 5).is_some_and(|code| callhook::is_call_to(code, base + site, base + HARVEST)) {
            return Err(format!("unexpected visibility harvest call at {site:#x}"));
        }
    }
    let ring_return = callhook::after_stub(ring_returned).map_err(|e| e.to_string())?;
    // SAFETY: the sites were verified above and the title is still stopped.
    unsafe {
        for site in HARVEST_CALLS {
            callhook::redirect_call(base + site, base + HARVEST, harvest).map_err(|e| e.to_string())?;
        }
        for &(rva, prefix, before) in entries {
            callhook::hook_entry(base + rva, prefix, before).map_err(|e| e.to_string())?;
        }
    }
    let _ = HOOKS.set(Hooks { base, ring_return });
    victory_gpu::readback_guards_installed();
    tracing::info!("GPU fence completion and CPU readback deadline checks enabled");
    Ok(())
}
