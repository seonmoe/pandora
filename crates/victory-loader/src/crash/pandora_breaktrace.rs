//! First-chance allocation failure on console build 1.0.2.1. N101-UD and
//! N102-UL both reached the same breakpoint with the H2 object in RBX
//! and the 4.5 MiB texture backing request in RDI. Record the allocator's
//! arguments and address range before the title's exception filter runs.

use std::ops::Range;
use std::sync::OnceLock;
use windows_sys::Win32::Foundation::{GetLastError, SetLastError};
use windows_sys::Win32::System::Threading::GetCurrentThreadId;

use super::{
    AddVectoredExceptionHandler, CONTEXT, EXCEPTION_BREAKPOINT, EXCEPTION_CONTINUE_SEARCH,
    EXCEPTION_POINTERS, GetCurrentThreadStackLimits, read_memory, unwind,
};

const BREAK_RVA: usize = 0x2219650;
const ALLOCATION_CHECK_RETURN: usize = 0x4fac413;
const H2_OBJECT: usize = 0x71c2808;
const STACK_BYTES: usize = 64 << 10;
const STACK_MATCHES: usize = 32;

struct Title {
    base: usize,
    code: Vec<Range<usize>>,
}

static TITLE: OnceLock<Title> = OnceLock::new();

/// Install the trace before a verified console build 1.0.2.1 image starts.
pub fn trace_title_breaks(image: &crate::LoadedImage) {
    if std::env::var_os("VICTORY_TITLE_BREAK_TRACE").is_none_or(|v| v != "1") {
        return;
    }
    const IMAGE_SCN_MEM_EXECUTE: u32 = 0x2000_0000;
    let code = image.info().sections.iter()
        .filter(|s| s.characteristics & IMAGE_SCN_MEM_EXECUTE != 0)
        .map(|s| s.rva as usize..s.rva.saturating_add(s.virtual_size.max(s.file_size))
            .min(image.info().size_of_image) as usize)
        .collect();
    if TITLE.set(Title { base: image.base(), code }).is_ok() {
        // SAFETY: the handler inspects the exception and returns CONTINUE_SEARCH.
        if unsafe { AddVectoredExceptionHandler(1, Some(on_break)) }.is_null() {
            tracing::warn!(error = %std::io::Error::last_os_error(), "could not install title break trace");
        } else {
            tracing::info!(rva = format_args!("{BREAK_RVA:#x}"), "installed title break trace");
        }
    }
}

unsafe extern "system" fn on_break(info: *mut EXCEPTION_POINTERS) -> i32 {
    let Some(title) = TITLE.get() else { return EXCEPTION_CONTINUE_SEARCH };
    // SAFETY: Windows passes the record and context for this dispatch.
    let record = unsafe { &*(*info).ExceptionRecord };
    if record.ExceptionCode == EXCEPTION_BREAKPOINT
        && record.ExceptionAddress as usize == title.base + BREAK_RVA
    {
        // SAFETY: Win32 thread state and the context for this dispatch.
        let (last, tid, context) = unsafe { (GetLastError(), GetCurrentThreadId(), &*(*info).ContextRecord) };
        report(title, tid, context);
        // SAFETY: restore the thread's error before handing off the exception.
        unsafe { SetLastError(last) };
    }
    EXCEPTION_CONTINUE_SEARCH
}

fn report(title: &Title, tid: u32, c: &CONTEXT) {
    eprintln!("VIctory: title break trace tid={tid} title_base={:#x} title+{BREAK_RVA:#x}", title.base);
    eprintln!(
        "  rip={:#x} rsp={:#x} rbp={:#x} eflags={:#x} rax={:#x} rbx={:#x} rcx={:#x} rdx={:#x} rsi={:#x} rdi={:#x}",
        c.Rip, c.Rsp, c.Rbp, c.EFlags, c.Rax, c.Rbx, c.Rcx, c.Rdx, c.Rsi, c.Rdi
    );
    eprintln!(
        "  r8={:#x} r9={:#x} r10={:#x} r11={:#x} r12={:#x} r13={:#x} r14={:#x} r15={:#x}",
        c.R8, c.R9, c.R10, c.R11, c.R12, c.R13, c.R14, c.R15
    );

    let (mut low, mut high) = (0, 0);
    // SAFETY: fills two local variables with the faulting thread's bounds.
    unsafe { GetCurrentThreadStackLimits(&mut low, &mut high) };
    let rsp = c.Rsp as usize;
    let mut matches = [(0, 0); STACK_MATCHES];
    if (low..high).contains(&rsp) {
        let count = scan(title, rsp, high, &mut matches);
        for (i, &(slot, rva)) in matches[..count].iter().enumerate() {
            eprintln!("  stack candidate {i:02} rsp+{:#x} title+{rva:#x}", slot - rsp);
        }
        eprintln!("  title stack candidates {count} (up to {STACK_MATCHES} in {STACK_BYTES} bytes)");
    }

    // Win64 unwind preserves the nonvolatile registers of callers, but it
    // cannot recover volatile argument registers. The retail failure
    // reporter receives the same three arguments and keeps them in
    // RBX/RDI/RSI across its logging call. Check its caller before using
    // those registers, which belong to the breakpoint frame.
    if unwind(*c).get(1).copied() != Some((title.base + ALLOCATION_CHECK_RETURN) as u64) {
        eprintln!("  title+0x4fac3c0 arguments unavailable");
        return;
    }
    let (object, size, align) = (c.Rbx, c.Rdi, c.Rsi);
    eprintln!("  title+0x4fac3c0 arguments recovered from failure reporter rcx={object:#x} rdx={size:#x} r8={align:#x}");
    if object as usize == title.base + H2_OBJECT {
        // The H2 constructor records backing base, metadata pointer and
        // capacity consecutively at object+0x20. The kernel checks readability.
        let mut bytes = [0; 24];
        if read_memory(object + 0x20, &mut bytes) {
            let [base, metadata, capacity] = bytes.as_chunks::<8>().0 else { return };
            let (base, metadata, capacity) = (u64::from_le_bytes(*base),
                u64::from_le_bytes(*metadata), u64::from_le_bytes(*capacity));
            eprintln!("  H2 allocator backing={base:#x} metadata={metadata:#x} capacity={capacity:#x}");
        }
    }
}

fn scan(title: &Title, rsp: usize, high: usize, matches: &mut [(usize, usize); STACK_MATCHES]) -> usize {
    let mut at = rsp.next_multiple_of(8);
    let end = high.min(rsp.saturating_add(STACK_BYTES));
    let mut count = 0;
    let mut page = [0u8; 4096];
    while at < end {
        let len = (end - at).min(page.len() - (at % page.len()));
        if !read_memory(at as u64, &mut page[..len]) {
            break;
        }
        for (i, word) in page[..len].as_chunks::<8>().0.iter().enumerate() {
            let address = usize::from_le_bytes(*word);
            if let Some(rva) = address.checked_sub(title.base)
                && title.code.iter().any(|range| range.contains(&rva))
            {
                matches[count] = (at + i * 8, rva);
                count += 1;
                if count == matches.len() {
                    return count;
                }
            }
        }
        at += len;
    }
    count
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn title_break_stack_scan_keeps_the_first_32_code_candidates() {
        let title = Title { base: 0x10000, code: std::iter::once(0x100..0x200).collect() };
        let mut stack = [title.base + 0x100; 40];
        stack[..3].copy_from_slice(&[0x100, title.base + 0x200, title.base + 0x1ff]);
        let rsp = stack.as_ptr() as usize;
        let mut matches = [(0, 0); STACK_MATCHES];
        assert_eq!(scan(&title, rsp, rsp + size_of_val(&stack), &mut matches), STACK_MATCHES);
        assert_eq!(matches[0], (rsp + 16, 0x1ff));
        assert_eq!(matches[31], (rsp + 33 * 8, 0x100));
    }
}
