//! Small hooks in the title's code: a `call rel32` redirected to a thunk
//! (call-site redirect), or a function entry turned into a jump to one
//! (entry hook). Same mechanism as the static TLS redirect (`crate::tls`):
//! generated code on a page within `rel32` reach of the image, the title's
//! bytes rewritten while no title code runs, after checking them.
//!
//! The thunk saves volatile integer registers and flags, plus the YMM
//! registers on AVX hosts (XMM0–5 otherwise). It calls a
//! routine of ours with a pointer to the saved general registers
//! ([`Regs`]), restores everything, runs the bytes it replaced (an entry
//! hook's prologue; nothing for a call site) and jumps on to the original
//! code: the title sees the same registers, flags and stack as without it.
//! The routine runs on a 16-byte aligned stack with its shadow space.
//!
//! A routine may replace [`Regs::ret`] (the return address of the call
//! being made) with an [`after_stub`]: the function then returns there,
//! the stub calls a second routine with the function's `rax` and a slot to
//! put the real return address in. It preserves the volatile registers and
//! flags, including those a caller within the image knows the callee leaves
//! untouched.

use std::sync::atomic::{AtomicUsize, Ordering};

use anyhow::{Result, bail};
use windows_sys::Win32::System::Diagnostics::Debug::FlushInstructionCache;
use windows_sys::Win32::System::Memory::{PAGE_EXECUTE_READ, PAGE_EXECUTE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

/// The general registers as the thunk saved them, lowest address first;
/// `ret` is the return address on the stack (writable: see the module).
#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Regs {
    pub r11: u64,
    pub r10: u64,
    pub r9: u64,
    pub r8: u64,
    pub rdx: u64,
    pub rcx: u64,
    pub rax: u64,
    pub flags: u64,
    pub ret: u64,
}

/// Called before the hooked code, with the saved registers.
pub type Before = unsafe extern "C" fn(*mut Regs);

/// An interior hook can pass two live integer registers alongside the save area.
pub type AtSelection = unsafe extern "C" fn(*mut Regs, u64, u64);

/// Sources for the two extra arguments at an interior hook.
#[derive(Clone, Copy)]
#[repr(u8)]
pub enum IntegerReg {
    Ax = 0,
    Cx = 1,
    Dx = 2,
    Bx = 3,
    Si = 6,
    Di = 7,
    R9 = 9,
    R10 = 10,
    R12 = 12,
    R14 = 14,
    R15 = 15,
}
/// Called when a function whose return an [`after_stub`] took returns:
/// its `rax`, and the slot to write the real return address into.
pub type After = unsafe extern "C" fn(u64, *mut u64);

/// Whether `code` (5 bytes at address `site`) is `call target`.
pub fn is_call_to(code: &[u8], site: usize, target: usize) -> bool {
    code.len() >= 5
        && code[0] == 0xE8
        && (site as i64 + 5 + i64::from(i32::from_le_bytes([code[1], code[2], code[3], code[4]]))) as usize == target
}

// A caller may keep AVX values across a known leaf, including a writeback
// helper that leaves vector registers untouched.
fn vector_regs(code: &mut Vec<u8>, avx: bool, load: bool) {
    let op = if load { 0x6F } else { 0x7F };
    if avx {
        for reg in 0..16u8 {
            let vex = if reg < 8 { 0xFE } else { 0x7E };
            code.extend([0xC5, vex, op, 0x84 | (reg & 7) << 3, 0x24]);
            code.extend((0x20 + 0x20 * u32::from(reg)).to_le_bytes());
        }
        if !load {
            code.extend([0xC5, 0xF8, 0x77]); // vzeroupper before the host call
        }
    } else {
        for reg in 0..6u8 {
            code.extend([0xF3, 0x0F, op, 0x44 | reg << 3, 0x24, 0x20 + 0x10 * reg]);
        }
    }
}

/// The thunk: saves, calls `before`, restores, runs `replaced`, jumps to
/// `resume`. Position independent.
fn before_thunk(before: usize, replaced: &[u8], resume: usize, context: &[u8], selection: bool, aligned: bool) -> Vec<u8> {
    let avx = std::is_x86_feature_detected!("avx");
    let wide = avx && !selection;
    let stack = if selection { 0x80u32 } else { (if wide { 0x228 } else { 0x88 }) + if aligned { 8 } else { 0 } };
    let mut c = vec![0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53];
    c.extend([0x48, 0x81, 0xEC]); // sub rsp, stack
    c.extend(stack.to_le_bytes());
    if avx && selection {
        c.extend([0xC5, 0xF8, 0x77]); // the selected window has no live YMM upper lanes
    }
    vector_regs(&mut c, wide, false);
    c.extend([0x48, 0x8D, 0x8C, 0x24]); // lea rcx, [rsp+stack]
    c.extend(stack.to_le_bytes());
    c.extend(context); // optional load of the second handler argument
    c.extend([0x48, 0xB8]);
    c.extend((before as u64).to_le_bytes()); // mov rax, before
    c.extend([0xFF, 0xD0]); // call rax
    vector_regs(&mut c, wide, true);
    c.extend([0x48, 0x81, 0xC4]); // add rsp, stack
    c.extend(stack.to_le_bytes());
    c.extend([0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D]);
    c.extend(replaced);
    c.extend([0xFF, 0x25, 0, 0, 0, 0]); // jmp [rip]
    c.extend((resume as u64).to_le_bytes());
    c
}

/// The stub a function returns to when a [`Before`] routine took its
/// return ([`after_stub`]).
fn after_code(after: usize) -> Vec<u8> {
    let avx = std::is_x86_feature_detected!("avx");
    let stack = if avx { 0x228u32 } else { 0x88 };
    let mut c = vec![0x48, 0x8D, 0x64, 0x24, 0xF8]; // lea rsp, [rsp-8]: real return slot
    c.extend([0x9C, 0x50, 0x51, 0x52, 0x41, 0x50, 0x41, 0x51, 0x41, 0x52, 0x41, 0x53]);
    c.extend([0x48, 0x81, 0xEC]);
    c.extend(stack.to_le_bytes());
    vector_regs(&mut c, avx, false);
    c.extend([0x48, 0x89, 0xC1, 0x48, 0x8D, 0x94, 0x24]); // rax and rsp+stack+64
    c.extend((stack + 64).to_le_bytes());
    c.extend([0x48, 0xB8]);
    c.extend((after as u64).to_le_bytes());
    c.extend([0xFF, 0xD0]); // call rax
    vector_regs(&mut c, avx, true);
    c.extend([0x48, 0x81, 0xC4]);
    c.extend(stack.to_le_bytes());
    c.extend([0x41, 0x5B, 0x41, 0x5A, 0x41, 0x59, 0x41, 0x58, 0x5A, 0x59, 0x58, 0x9D, 0xC3]);
    c
}

/// Our code on a fresh page near `near_to`, made executable.
fn place(near_to: usize, code: &[u8]) -> Result<usize> {
    if code.len() > 4096 {
        bail!("hook thunk too large");
    }
    let page = crate::tls::near(near_to, 0)?;
    // SAFETY: a fresh writable page of ours, 4096 bytes.
    unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), page, code.len()) };
    let mut old = 0;
    // SAFETY: our page.
    if unsafe { VirtualProtect(page as _, 4096, PAGE_EXECUTE_READ, &mut old) } == 0 {
        bail!("VirtualProtect(hook thunk) failed: {}", std::io::Error::last_os_error());
    }
    Ok(page as usize)
}

/// Writes `bytes` over the code at `at`.
///
/// # Safety
/// `at..at + bytes.len()` is mapped code no thread is running.
unsafe fn write_code(at: usize, bytes: &[u8]) -> Result<()> {
    let mut old = 0;
    // SAFETY: the caller's range.
    if unsafe { VirtualProtect(at as _, bytes.len(), PAGE_EXECUTE_READWRITE, &mut old) } == 0 {
        bail!("VirtualProtect(code) failed: {}", std::io::Error::last_os_error());
    }
    // SAFETY: writable now; see the caller's promise.
    unsafe {
        std::ptr::copy_nonoverlapping(bytes.as_ptr(), at as *mut u8, bytes.len());
        VirtualProtect(at as _, bytes.len(), old, &mut old);
        FlushInstructionCache(GetCurrentProcess(), at as _, bytes.len());
    }
    Ok(())
}

fn rel32(from_end: usize, to: usize) -> Result<[u8; 4]> {
    let rel = to as i64 - from_end as i64;
    match i32::try_from(rel) {
        Ok(r) => Ok(r.to_le_bytes()),
        Err(_) => bail!("hook thunk out of rel32 reach"),
    }
}

/// Redirects the `call target` at `site` to a thunk that runs `before`,
/// then `target`. Refuses (and changes nothing) unless the 5 bytes there
/// are that call.
///
/// # Safety
/// `site` is mapped title code that no thread runs yet.
pub unsafe fn redirect_call(site: usize, target: usize, before: Before) -> Result<()> {
    // SAFETY: the caller's promise.
    unsafe { redirect(site, target, 0xE8, before as usize, &[]) }
}

/// Like [`redirect_call`]. The audited call site also names a live object
/// in RSI or R14, passed to the handler as its second argument.
///
/// # Safety
/// The caller satisfies [`redirect_call`]'s contract at this site.
pub unsafe fn redirect_call_with_context(
    site: usize, target: usize, r14: bool, before: unsafe extern "C" fn(*mut Regs, u64),
) -> Result<()> {
    let source = if r14 { IntegerReg::R14 } else { IntegerReg::Si };
    // SAFETY: the caller's promise, including the live register.
    unsafe { redirect_call_with_register(site, target, source, before) }
}

/// Pass the live value in a callee-saved register at a checked call site.
///
/// # Safety
/// The caller satisfies [`redirect_call`]'s contract and checked that
/// `source` is callee-saved and holds the field expected by the callback.
pub unsafe fn redirect_call_with_register(
    site: usize, target: usize, source: IntegerReg, before: unsafe extern "C" fn(*mut Regs, u64),
) -> Result<()> {
    let source = source as u8;
    let context = [0x48 | ((source >> 3) << 2), 0x89, 0xC2 | ((source & 7) << 3)];
    // SAFETY: the caller's promise. This moves the field into RDX.
    unsafe { redirect(site, target, 0xE8, before as usize, &context) }
}

/// Routes one verified direct call to a bench implementation of the same
/// ABI. The rest of the mapped function and its original callee stay intact.
///
/// # Safety
/// The caller owns quiescent mapped code at `site`. Both targets must take
/// the same arguments and satisfy the caller's register and return contract.
#[cfg(feature = "diagnostics")]
pub unsafe fn substitute_call(site: usize, target: usize, substitute: usize) -> Result<()> {
    // SAFETY: the caller checked the call ABI and owns the quiescent site.
    unsafe { substitute_branch(site, target, substitute, 0xE8) }
}

/// Routes a verified tail jump to a bench implementation of the same ABI.
///
/// # Safety
/// The caller satisfies the mapping and ABI contract of [`substitute_call`].
#[cfg(feature = "diagnostics")]
pub unsafe fn substitute_jump(site: usize, target: usize, substitute: usize) -> Result<()> {
    // SAFETY: the caller checked the tail call ABI and owns the quiescent site.
    unsafe { substitute_branch(site, target, substitute, 0xE9) }
}

#[cfg(feature = "diagnostics")]
unsafe fn substitute_branch(site: usize, target: usize, substitute: usize, opcode: u8) -> Result<()> {
    // SAFETY: the caller provided a mapped instruction window.
    let found = unsafe { std::slice::from_raw_parts(site as *const u8, 5) };
    if found[0] != opcode || found[1..] != rel32(site + 5, target)? {
        bail!("unexpected branch at {site:#x}");
    }
    let mut code = vec![0xFF, 0x25, 0, 0, 0, 0]; // jmp [rip]
    code.extend((substitute as u64).to_le_bytes());
    let thunk = place(site, &code)?;
    let mut call = vec![opcode];
    call.extend(rel32(site + 5, thunk)?);
    // SAFETY: the caller owns this verified, quiescent call site.
    unsafe { write_code(site, &call) }
}

/// Redirect a tail jump without changing its target's return address.
///
/// # Safety
/// `site` is a function's tail thunk, with its caller's stack restored.
/// The caller also satisfies [`redirect_call`]'s mapping contract.
pub unsafe fn redirect_jump(site: usize, target: usize, before: Before) -> Result<()> {
    // SAFETY: a tail thunk has the same stack shape as a function entry.
    unsafe { redirect(site, target, 0xE9, before as usize, &[]) }
}

unsafe fn redirect(site: usize, target: usize, opcode: u8, before: usize, context: &[u8]) -> Result<()> {
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(site as *const u8, 5) };
    if found[0] != opcode || found[1..] != rel32(site + 5, target)? {
        bail!("bytes at {site:#x} are {found:02x?}, not branch {opcode:#x} to {target:#x}");
    }
    let thunk = place(site, &before_thunk(before, &[], target, context, false, false))?;
    let mut call = vec![opcode];
    call.extend(rel32(site + 5, thunk)?);
    // SAFETY: the caller's promise.
    unsafe { write_code(site, &call) }
}

/// Turns the function entry at `entry`, whose first bytes must be
/// `prologue` (whole instructions, position independent, at least 5
/// bytes), into a jump to a thunk that runs `before`, then the prologue,
/// then the function from `entry + prologue.len()`. Refuses (and changes
/// nothing) if the bytes differ.
///
/// # Safety
/// `entry` is mapped title code that no thread runs yet, and no code jumps
/// into the middle of the prologue.
pub unsafe fn hook_entry(entry: usize, prologue: &[u8], before: Before) -> Result<()> {
    // SAFETY: the caller supplies the mapped function entry and whole instructions.
    unsafe { hook(entry, prologue, before as usize, &[], false, false) }
}

/// Tail-jumps to a replacement with the same ABI and returns a callable
/// entry for the original function, for differential validation.
///
/// # Safety
/// The entry and prologue obey the constraints of [`hook_entry`]. Both
/// targets must stay mapped for as long as the original entry can run.
pub unsafe fn replace_entry(entry: usize, prologue: &[u8], replacement: usize) -> Result<usize> {
    if prologue.len() < 5 {
        bail!("a prologue of {} bytes has no room for a jump", prologue.len());
    }
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(entry as *const u8, prologue.len()) };
    if found != prologue {
        bail!("replacement entry at {entry:#x} has a different prologue");
    }
    let indirect = |target: usize| {
        let mut code = vec![0xFF, 0x25, 0, 0, 0, 0]; // jmp [rip]
        code.extend((target as u64).to_le_bytes());
        code
    };
    let mut resume = prologue.to_vec();
    resume.extend(indirect(entry + prologue.len()));
    let original = place(entry, &resume)?;
    let relay = place(entry, &indirect(replacement))?;
    let mut jump = vec![0xE9];
    jump.extend(rel32(entry + 5, relay)?);
    jump.resize(prologue.len(), 0x90);
    // SAFETY: the caller verified the quiescent entry and its replacement ABI.
    unsafe { write_code(entry, &jump) }?;
    Ok(original)
}

/// Observes the two registers at a checked interior window before its
/// instructions run. The handler receives the live values in the given order.
///
/// # Safety
/// The site obeys [`hook_entry`]'s mapping and instruction constraints,
/// its original RSP is aligned to 16 bytes, and no YMM upper half is live
/// across the hook. The thunk preserves the volatile XMM registers.
pub unsafe fn hook_selection(
    site: usize, window: &[u8], before: AtSelection, selection: [IntegerReg; 2],
) -> Result<()> {
    let [first, second] = selection.map(|r| r as u8);
    // Move the second source first so it can still name the original RDX.
    // RCX has already been replaced with the save-area pointer.
    let move_arg = |source: u8, target: u8| {
        let rex = 0x48 | ((source >> 3) << 2) | (target >> 3);
        [rex, 0x89, 0xC0 | ((source & 7) << 3) | (target & 7)]
    };
    let mut context = Vec::new();
    for (source, target) in [(second, 8), (first, 2)] {
        if source == IntegerReg::Cx as u8 {
            // mov target, [rcx + offsetof(Regs, rcx)]
            context.extend([
                0x48 | ((target >> 3) << 2), 0x8B, 0x41 | ((target & 7) << 3),
                std::mem::offset_of!(Regs, rcx) as u8,
            ]);
        } else {
            context.extend(move_arg(source, target));
        }
    }
    // SAFETY: the caller verified the window and the interior stack alignment.
    unsafe { hook(site, window, before as usize, &context, true, true) }
}

/// # Safety
/// The instructions meet the same requirements as `hook_entry`, and the
/// previous stack-frame setup leaves RSP 16-byte aligned at this site.
#[cfg(feature = "diagnostics")]
pub unsafe fn hook_aligned(at: usize, instructions: &[u8], before: Before) -> Result<()> {
    // SAFETY: the caller proved the stack alignment and patch boundaries.
    unsafe { hook(at, instructions, before as usize, &[], false, true) }
}

/// Observes an instruction block after its function's prologue. The observer
/// receives the saved volatile registers, RSI, RDI and a site identifier.
///
/// # Safety
/// The instructions must be position independent, with no branches into the
/// overwritten range, and the incoming RSP must be 16-byte aligned. The
/// caller must own the quiescent mapped code.
#[cfg(feature = "diagnostics")]
pub unsafe fn observe_block(
    site: usize,
    instructions: &[u8],
    id: u32,
    before: unsafe extern "C" fn(*mut Regs, u64, u64, u32),
) -> Result<()> {
    let mut context = vec![0x48, 0x89, 0xF2, 0x49, 0x89, 0xF8, 0x41, 0xB9]; // rdx=rsi, r8=rdi, r9d=id
    context.extend(id.to_le_bytes());
    // SAFETY: the caller checked the block and the steady-state stack shape.
    unsafe { hook(site, instructions, before as usize, &context, false, true) }
}

unsafe fn hook(entry: usize, prologue: &[u8], before: usize, context: &[u8], selection: bool, aligned: bool) -> Result<()> {
    if prologue.len() < 5 {
        bail!("a prologue of {} bytes has no room for a jump", prologue.len());
    }
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(entry as *const u8, prologue.len()) };
    if found != prologue {
        bail!("bytes at {entry:#x} are {found:02x?}, expected {prologue:02x?}");
    }
    let thunk = place(entry, &before_thunk(before, prologue, entry + prologue.len(), context, selection, aligned))?;
    let mut jump = vec![0xE9];
    jump.extend(rel32(entry + 5, thunk)?);
    jump.resize(prologue.len(), 0x90);
    // SAFETY: the caller's promise.
    unsafe { write_code(entry, &jump) }
}

/// Writes `new` over the code at `at` if the bytes there are `expected`
/// (refuses, changing nothing, otherwise; the error names what is there).
///
/// # Safety
/// `at` is mapped title code that no thread runs yet.
pub unsafe fn patch_bytes(at: usize, expected: &[u8], new: &[u8]) -> Result<()> {
    // SAFETY: the caller's mapped code.
    let found = unsafe { std::slice::from_raw_parts(at as *const u8, expected.len()) };
    if found != expected {
        bail!("bytes at {at:#x} are {found:02x?}, expected {expected:02x?}");
    }
    // SAFETY: the caller's promise.
    unsafe { write_code(at, new) }
}

/// The address of a stub that calls `after` (see the module); one per
/// routine, made once.
pub fn after_stub(after: After) -> Result<usize> {
    static MADE: std::sync::Mutex<Vec<(usize, usize)>> = std::sync::Mutex::new(Vec::new());
    static NEAR: AtomicUsize = AtomicUsize::new(0);
    let mut made = MADE.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&(_, stub)) = made.iter().find(|m| m.0 == after as usize) {
        return Ok(stub);
    }
    // Anywhere does: the stub is reached by a return, not a rel32.
    let near_to = match NEAR.load(Ordering::Relaxed) {
        0 => after as usize,
        n => n,
    };
    let stub = place(near_to, &after_code(after as usize))?;
    NEAR.store(stub, Ordering::Relaxed);
    made.push((after as usize, stub));
    Ok(stub)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Mutex;

    static SEEN: Mutex<Vec<Regs>> = Mutex::new(Vec::new());
    static ENTRY_SEEN: Mutex<Vec<Regs>> = Mutex::new(Vec::new());
    static RETURNED: Mutex<Vec<(u64, u64)>> = Mutex::new(Vec::new());
    static STUB: AtomicUsize = AtomicUsize::new(0);

    extern "C" fn target(a: u64, b: u64, c: u64, d: u64) -> u64 {
        a * 1000 + b * 100 + c * 10 + d
    }

    unsafe extern "C" fn record(regs: *mut Regs) {
        // SAFETY: the thunk's saved registers.
        let r = unsafe { *regs };
        SEEN.lock().unwrap().push(r);
    }

    thread_local! {
        static RETURNS: std::cell::RefCell<Vec<u64>> = const { std::cell::RefCell::new(Vec::new()) };
    }

    unsafe extern "C" fn take_return(regs: *mut Regs) {
        // SAFETY: the thunk's saved registers.
        let r = unsafe { &mut *regs };
        ENTRY_SEEN.lock().unwrap().push(*r);
        RETURNS.with(|s| s.borrow_mut().push(r.ret));
        r.ret = STUB.load(Ordering::Relaxed) as u64;
    }

    unsafe extern "C" fn returned(rax: u64, slot: *mut u64) {
        let ret = RETURNS.with(|s| s.borrow_mut().pop()).expect("a taken return");
        RETURNED.lock().unwrap().push((rax, ret));
        // SAFETY: the stub's slot.
        unsafe { *slot = ret };
    }

    /// Writable code of ours near `to`: `bytes` at its start.
    fn code_page(to: usize, bytes: &[u8]) -> usize {
        let page = crate::tls::near(to, 0).unwrap();
        // SAFETY: our fresh page.
        unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), page, bytes.len()) };
        let mut old = 0;
        // SAFETY: our page.
        unsafe { VirtualProtect(page as _, 4096, PAGE_EXECUTE_READ, &mut old) };
        page as usize
    }

    #[test]
    fn a_call_is_recognised_by_its_bytes() {
        let site = 0x1_4000_1000usize;
        let target = 0x1_4000_1040usize;
        let mut code = vec![0xE8];
        code.extend(((target - site - 5) as i32).to_le_bytes());
        assert!(is_call_to(&code, site, target));
        assert!(!is_call_to(&code, site, target + 1));
        code[0] = 0xE9;
        assert!(!is_call_to(&code, site, target));
        assert!(!is_call_to(&code[..4], site, target));
    }

    #[test]
    fn a_redirected_call_runs_the_routine_then_the_target_with_the_same_registers() {
        let t = target as *const () as usize;
        // sub rsp,0x28; call target; add rsp,0x28; ret
        let mut code = vec![0x48, 0x83, 0xEC, 0x28, 0xE8, 0, 0, 0, 0, 0x48, 0x83, 0xC4, 0x28, 0xC3];
        let probe = crate::tls::near(t, 0).unwrap() as usize;
        code[5..9].copy_from_slice(&rel32(probe + 9, t).unwrap());
        // SAFETY: our fresh page.
        unsafe { std::ptr::copy_nonoverlapping(code.as_ptr(), probe as *mut u8, code.len()) };
        let mut old = 0;
        // SAFETY: our page.
        unsafe { VirtualProtect(probe as _, 4096, PAGE_EXECUTE_READ, &mut old) };
        let site = probe + 4;
        let f: extern "C" fn(u64, u64, u64, u64) -> u64 = unsafe { std::mem::transmute(probe) };
        // Wrong target: refused, nothing changed.
        // SAFETY: our page, not running.
        assert!(unsafe { redirect_call(site, t + 1, record) }.is_err());
        // SAFETY: our page, not running.
        unsafe { redirect_call(site, t, record) }.unwrap();
        SEEN.lock().unwrap().clear();
        assert_eq!(f(1, 2, 3, 4), 1234);
        assert_eq!(f(5, 6, 7, 8), 5678);
        let seen = SEEN.lock().unwrap().clone();
        assert_eq!(seen.len(), 2);
        assert_eq!((seen[0].rcx, seen[0].rdx, seen[0].r8, seen[0].r9), (1, 2, 3, 4));
        assert_eq!(seen[0].ret as usize, site + 5);
        assert_eq!((seen[1].rcx, seen[1].r9), (5, 8));
    }

    #[test]
    fn an_entry_hook_sees_the_arguments_and_the_return() {
        // push rsi; push rdi; push rbx; sub rsp,0x20 | lea rax,[rcx+rdx] |
        // add rsp,0x20; pop rbx; pop rdi; pop rsi; ret
        let prologue = [0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20];
        let mut code = prologue.to_vec();
        code.extend([0x48, 0x8D, 0x04, 0x11, 0x48, 0x83, 0xC4, 0x20, 0x5B, 0x5F, 0x5E, 0xC3]);
        let entry = code_page(record as *const () as usize, &code);
        STUB.store(after_stub(returned).unwrap(), Ordering::Relaxed);
        // SAFETY: our page, not running.
        assert!(unsafe { hook_entry(entry, &[0x55, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x20], take_return) }.is_err());
        // SAFETY: as above: refused, so the bytes are as they were.
        assert_eq!(unsafe { std::slice::from_raw_parts(entry as *const u8, 7) }, &prologue);
        // SAFETY: our page, not running.
        unsafe { hook_entry(entry, &prologue, take_return) }.unwrap();
        let f: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(entry) };
        ENTRY_SEEN.lock().unwrap().clear();
        RETURNED.lock().unwrap().clear();
        assert_eq!(f(40, 2), 42);
        assert_eq!(f(7, 8), 15);
        let seen = ENTRY_SEEN.lock().unwrap().clone();
        assert_eq!((seen[0].rcx, seen[0].rdx), (40, 2));
        let back = RETURNED.lock().unwrap().clone();
        assert_eq!(back.iter().map(|b| b.0).collect::<Vec<_>>(), [42, 15]);
        assert_eq!(back[0].1, seen[0].ret);
    }

    #[cfg(feature = "diagnostics")]
    #[test]
    fn bench_observes_an_aligned_block_with_its_nonvolatile_registers() {
        static OBSERVED: Mutex<Option<(u64, u64, u32)>> = Mutex::new(None);
        unsafe extern "C" fn save(_: *mut Regs, rsi: u64, rdi: u64, id: u32) {
            *OBSERVED.lock().unwrap_or_else(|e| e.into_inner()) = Some((rsi, rdi, id));
        }
        let mut code = vec![
            0x56, 0x57, 0x48, 0x83, 0xEC, 0x28, // preserve RSI, RDI and align RSP
            0x48, 0x89, 0xCE, 0x48, 0x89, 0xD7, // RSI=RCX, RDI=RDX
        ];
        let offset = code.len();
        let instructions = [0x48, 0x89, 0xF0, 0x48, 0x01, 0xF8]; // RAX=RSI+RDI
        code.extend(instructions);
        code.extend([0x48, 0x83, 0xC4, 0x28, 0x5F, 0x5E, 0xC3]);
        let entry = code_page(save as *const () as usize, &code);
        // SAFETY: this test owns the quiescent synthetic code and verifies its
        // position-independent block after the stack alignment.
        unsafe { observe_block(entry + offset, &instructions, 77, save) }.unwrap();
        // SAFETY: our code uses the Win64 ABI and returns its two arguments' sum.
        let f: extern "system" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(entry) };
        assert_eq!(f(9, 41), 50);
        assert_eq!(*OBSERVED.lock().unwrap_or_else(|e| e.into_inner()), Some((9, 41, 77)));
    }

    #[test]
    fn a_replacement_keeps_the_original_entry_callable() {
        let prologue = [0x90; 5];
        let mut code = prologue.to_vec();
        code.extend([0x48, 0x8D, 0x04, 0x11, 0xC3]); // lea rax,[rcx+rdx]; ret
        let entry = code_page(target as *const () as usize, &code);
        // SAFETY: this test owns the quiescent entry and its prologue.
        assert!(unsafe { replace_entry(entry, &[0x91; 5], target as *const () as usize) }.is_err());
        // SAFETY: both entries accept the Win64 integer arguments.
        let original = unsafe { replace_entry(entry, &prologue, target as *const () as usize) }.unwrap();
        type Probe = extern "C" fn(u64, u64, u64, u64) -> u64;
        // SAFETY: the patched entry and saved entry have the same ABI.
        let (patched, old) = unsafe {
            (std::mem::transmute::<usize, Probe>(entry), std::mem::transmute::<usize, Probe>(original))
        };
        assert_eq!(patched(1, 2, 3, 4), 1234);
        assert_eq!(old(1, 2, 3, 4), 3);
    }

    #[test]
    fn an_aligned_interior_hook_passes_the_live_volatile_and_nonvolatile_registers() {
        static SELECTED: Mutex<Vec<(u64, u64, u64)>> = Mutex::new(Vec::new());
        unsafe extern "C" fn select(regs: *mut Regs, view: u64, entry: u64) {
            // SAFETY: this is the interior thunk's save area.
            SELECTED.lock().unwrap().push((view, entry, unsafe { (*regs).rdx }));
        }
        let code = [
            0x41, 0x56, // push r14, leaving an aligned stack
            0x49, 0x89, 0xD6, // mov r14, rdx
            0x90, 0x90, 0x90, 0x90, 0x90, // hook window
            0x49, 0x8D, 0x04, 0x0E, // lea rax, [r14+rcx]
            0x41, 0x5E, 0xC3, // pop r14; ret
        ];
        let probe = code_page(select as *const () as usize, &code);
        // SAFETY: the synthetic window is quiescent and RSP is aligned.
        unsafe { hook_selection(probe + 5, &[0x90; 5], select, [IntegerReg::R14, IntegerReg::Cx]) }.unwrap();
        // SAFETY: this probe uses the Win64 two-integer calling convention.
        let f: extern "C" fn(u64, u64) -> u64 = unsafe { std::mem::transmute(probe) };
        assert_eq!(f(19, 23), 42);
        assert_eq!(*SELECTED.lock().unwrap(), [(23, 19, 23)]);
    }

    #[test]
    fn a_hook_preserves_ymm_values_across_the_host_call() {
        if !std::is_x86_feature_detected!("avx") {
            return;
        }
        #[target_feature(enable = "avx")]
        unsafe fn clobber() {
            // SAFETY: this test runs only on AVX hosts; vzeroupper deliberately
            // destroys the caller's upper lanes under the Win64 ABI.
            unsafe { std::arch::asm!("vzeroupper", options(nostack, preserves_flags)) };
        }
        unsafe extern "C" fn before(_: *mut Regs) {
            // SAFETY: guarded by the test.
            unsafe { clobber() };
        }
        let mut code = vec![
            0x48, 0x83, 0xEC, 0x28, // sub rsp, 0x28
            0xC5, 0xFE, 0x6F, 0x01, // vmovdqu ymm0, [rcx]
            0xE8, 0, 0, 0, 0, // call the leaf below
            0xC5, 0xFE, 0x7F, 0x01, // vmovdqu [rcx], ymm0
            0xC5, 0xF8, 0x77, // vzeroupper
            0x48, 0x83, 0xC4, 0x28, 0xC3, // add rsp, 0x28; ret
        ];
        let leaf = code.len();
        code[9..13].copy_from_slice(&((leaf - 13) as u32).to_le_bytes());
        code.extend([0x90; 5]);
        code.push(0xC3);
        let probe = code_page(before as *const () as usize, &code);
        // SAFETY: the synthetic leaf is quiescent and its prologue is five nops.
        unsafe { hook_entry(probe + leaf, &[0x90; 5], before) }.unwrap();
        // SAFETY: our probe takes one pointer to a writable 32-byte array.
        let f: extern "C" fn(*mut u8) = unsafe { std::mem::transmute(probe) };
        let mut data = [0x6D; 32];
        f(data.as_mut_ptr());
        assert_eq!(data, [0x6D; 32]);
    }
}
