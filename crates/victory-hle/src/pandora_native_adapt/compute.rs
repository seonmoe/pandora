//! Compute hand-offs after PSO, constants and recipe selection.
//!
//! The caller can change the context through a pending callback before it
//! prepares the dispatch. These windows are after that callback and after the
//! dirty-state work. The direct windows are inside the slot +0x70 arm.

use super::layout;
use std::num::NonZeroU64;
use std::sync::OnceLock;
#[cfg(feature = "diagnostics")]
use std::sync::atomic::{AtomicBool, Ordering};
use victory_gpu::pandora_native_adapt::{
    compute::{Inputs, Selection, StreamedSrv},
    roots::{ProgramRoots, root_va_array},
};
use victory_gpu::pandora_native_rec::{BindPoint, EngineListEpoch};
#[cfg(feature = "diagnostics")]
use victory_gpu::pandora_native_adapt::compute;
use victory_loader::callhook::{self, AtSelection, IntegerReg, Regs};

const HOOKS: &[(usize, &[u8], AtSelection, [IntegerReg; 2])] = &[
    (0x56B1D, &[0x49, 0x8B, 0x06, 0x4C, 0x89, 0xF1], direct_graphics, [IntegerReg::R15, IntegerReg::R14]),
    (0x13E3F6, &[0x49, 0x8B, 0x06, 0x4C, 0x89, 0xF1], direct_compute, [IntegerReg::R15, IntegerReg::R14]),
    (0x248CBB5, &[0x48, 0x89, 0x44, 0x24, 0x20], indirect_graphics, [IntegerReg::R14, IntegerReg::Di]),
    (0x248CD04, &[0x48, 0x89, 0x74, 0x24, 0x20], indirect_graphics, [IntegerReg::R14, IntegerReg::Di]),
    (0x94440, &[0x48, 0x89, 0x44, 0x24, 0x20], indirect_compute, [IntegerReg::R14, IntegerReg::Di]),
    (0x248CDEA, &[0x48, 0x89, 0x74, 0x24, 0x20], indirect_compute, [IntegerReg::Bx, IntegerReg::Di]),
];

static IMAGE_BASE: OnceLock<usize> = OnceLock::new();
#[cfg(feature = "diagnostics")]
static OBSERVE: AtomicBool = AtomicBool::new(false);

/// The streaming producer at 0x325A1D0 keeps its selected view owner on
/// the caller's stack at both direct dispatches. The dispatch leaf has a
/// fixed 0x68-byte frame at the checked virtual call window.
///
/// # Safety
/// `regs` came from the interior hook in the verified 0x56A20 leaf.
unsafe fn streamed_owner(regs: *mut Regs, base: usize) -> Option<u64> {
    let leaf_stack = regs as usize + std::mem::offset_of!(Regs, ret);
    let caller_stack = leaf_stack + 0x68;
    // SAFETY: this is the leaf's saved return address. Only the two
    // checked continuations have the live owner slot at caller RSP+0x70.
    let back = unsafe { (caller_stack as *const usize).read_unaligned() };
    if !matches!(back.checked_sub(base)?, 0x325A616 | 0x325AA13) {
        return None;
    }
    // SAFETY: after the return address comes the streaming caller's frame.
    // Its saved entry still refers to the selected, live geometry header.
    unsafe {
        let selection = ((caller_stack + 8 + 0x70) as *const u64).read_unaligned();
        if selection == 0 {
            return None;
        }
        let object = ((selection + 8) as *const u64).read_unaligned();
        (object != 0).then_some(object)
    }
}

unsafe fn handoff(context: u64, list: u64, graphics: bool, _indirect: bool, owner: Option<u64>) {
    let (subobject, pipeline, tables) = if graphics {
        (layout::SUBOBJECT_B, 0x32148, 0x479E0)
    } else {
        (layout::SUBOBJECT_A, 0x31CC8, 0x31D00)
    };
    // SAFETY: the checked site supplies the producer's live context and list.
    // The program record supplies lengths for the constant bank and root VA
    // arrays, whose slices remain borrowed only while the producer is here.
    unsafe {
        let context = context as *const u8;
        if context.add(subobject + 0x48).cast::<u64>().read() != list {
            invalid();
            return;
        }
        let program = context.add(0x10).cast::<*const u8>().read();
        if program.is_null() {
            invalid();
            return;
        }
        let root_bytes = program.add(0x108).cast::<[u8; 12]>().read();
        let roots = ProgramRoots::compute(&root_bytes);
        if roots.srvs.1 > 4 || roots.uavs.1 > 8 {
            invalid();
            return;
        }
        let inputs = Inputs {
            roots,
            tables: context.add(tables).cast::<[u64; 4]>().read(),
            constants: std::slice::from_raw_parts(
                context.add(subobject + layout::COMPUTE_CONSTANTS).cast(),
                roots.constants.map_or(0, |(_, count)| usize::from(count)),
            ),
            srvs: std::slice::from_raw_parts(
                context.add(root_va_array(BindPoint::Compute, false)).cast(), usize::from(roots.srvs.1),
            ),
            uavs: std::slice::from_raw_parts(
                context.add(root_va_array(BindPoint::Compute, true)).cast(), usize::from(roots.uavs.1),
            ),
            streamed_srv: owner.map(|object| StreamedSrv {
                object, bytes: context.add(0xDAE0).cast::<u64>().read(),
            }),
        };
        let pipeline = context.add(pipeline).cast::<usize>().read();
        #[cfg(feature = "diagnostics")]
        if OBSERVE.load(Ordering::Relaxed) {
            compute::observe(pipeline, &inputs, _indirect);
        }
        let (Some(control), Some(list), Some(record)) = (
            NonZeroU64::new(context.add(subobject) as u64),
            NonZeroU64::new(list),
            NonZeroU64::new(context.add(subobject + 0x50).cast::<u64>().read()),
        ) else {
            return;
        };
        Selection {
            epoch: EngineListEpoch { control, list, record, serial: context.add(layout::CONTEXT_EPOCH).cast::<u32>().read() },
            pipeline, root_bytes, inputs,
        }.record();
    }
}

unsafe extern "C" fn direct_graphics(regs: *mut Regs, context: u64, list: u64) {
    // SAFETY: the graphics-list direct hand-off supplies both arguments
    // and saves registers at the checked point in 0x56A20.
    unsafe {
        let owner = IMAGE_BASE.get().and_then(|&base| streamed_owner(regs, base));
        handoff(context, list, true, false, owner);
    }
}

unsafe extern "C" fn direct_compute(_: *mut Regs, context: u64, list: u64) {
    // SAFETY: the compute-list direct hand-off supplies both arguments.
    unsafe { handoff(context, list, false, false, None) }
}

unsafe extern "C" fn indirect_graphics(_: *mut Regs, context: u64, list: u64) {
    // SAFETY: the graphics-list indirect hand-off supplies both arguments.
    unsafe { handoff(context, list, true, true, None) }
}

unsafe extern "C" fn indirect_compute(_: *mut Regs, context: u64, list: u64) {
    // SAFETY: the compute-list indirect hand-off supplies both arguments.
    unsafe { handoff(context, list, false, true, None) }
}

fn invalid() {
    #[cfg(feature = "diagnostics")]
    if OBSERVE.load(Ordering::Relaxed) {
        compute::invalid();
    }
}

pub(super) fn install(base: usize, size: usize) {
    let _ = IMAGE_BASE.set(base);
    for &(rva, bytes, _, _) in HOOKS {
        // SAFETY: bounds are checked before reading the verified image.
        if rva + bytes.len() > size || unsafe {
            std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) != bytes
        } {
            tracing::warn!(rva = format_args!("{rva:#x}"), "engine compute hand-off window differs");
            return;
        }
    }
    for &(rva, bytes, handler, args) in HOOKS {
        // SAFETY: whole position-independent instructions at the verified sites.
        // The stack is aligned and no upper vector lane survives these windows.
        if let Err(error) = unsafe { callhook::hook_selection(base + rva, bytes, handler, args) } {
            tracing::warn!(rva = format_args!("{rva:#x}"), %error, "engine compute hand-off hook failed");
            return;
        }
    }
    victory_gpu::pandora_native_adapt::commands::enable_engine_barriers();
    tracing::info!("checked engine compute hand-offs installed");
}

#[cfg(feature = "diagnostics")]
pub(super) fn observe() {
    OBSERVE.store(true, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(super) fn summary(presents: u64) {
    if OBSERVE.load(Ordering::Relaxed) {
        compute::summary(presents);
        victory_gpu::pandora_native_adapt::commands::summary(presents);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streamed_dispatch_uses_only_the_verified_caller_frame() {
        let base = 0x140000000;
        let selection = [0u64, 0x1234];
        let mut stack = [0u64; 40];
        let leaf_stack = std::mem::offset_of!(Regs, ret) / 8;
        stack[leaf_stack + 0x68 / 8] = (base + 0x325A616) as u64;
        stack[leaf_stack + 0xE0 / 8] = selection.as_ptr() as u64;
        // SAFETY: the synthetic stack and selected header cover all reads
        // at the audited offsets. The unrelated continuation stops first.
        unsafe {
            assert_eq!(streamed_owner(stack.as_mut_ptr().cast(), base), Some(0x1234));
            stack[leaf_stack + 0x68 / 8] = (base + 0x325AA13) as u64;
            assert_eq!(streamed_owner(stack.as_mut_ptr().cast(), base), Some(0x1234));
            stack[leaf_stack + 0x68 / 8] = base as u64;
            stack[leaf_stack + 0xE0 / 8] = 1;
            assert_eq!(streamed_owner(stack.as_mut_ptr().cast(), base), None);
        }
    }
}
