//! Observer hooks of the title adaptor for the native recorder / submit owner (a dev tool:
//! `VICTORY_NATIVE_OBSERVE=1`, off by default; zero cost when off: nothing is installed).
//!
//! Each hook decodes its operation from the registers (field ABI in
//! `victory_gpu::pandora_native_adapt::manifest`) and hands it to the observer, which normalizes it into
//! the R1/S1 calls the adaptor would make and counts them. Nothing changes what the title does:
//! the thunks preserve every register and run the relocated prologue. Facade slot hooks open a
//! scope until their function returns (an after stub), so an operation reached through a facade
//! slot is attributed to that slot and counted once at its leaf.
//!
//! Installation is all or nothing: the executable's SHA-256 must be the manifest's, and every
//! prologue must match, before any byte is written.

use victory_gpu::pandora_native_adapt::manifest::{self, HookSpec, Owner};
use victory_gpu::pandora_native_adapt::observer::{self, FacadeScope, OBSERVER, TitleOp};
use victory_gpu::pandora_native_adapt::roots::layout;
use victory_gpu::pandora_native_adapt::states::Selector;
use victory_gpu::pandora_native_rec::BindPoint;
use victory_loader::callhook::{self, Before, Regs};

use std::cell::RefCell;
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU64, Ordering};

#[cfg(feature = "diagnostics")]
mod hidden;
#[cfg(all(windows, feature = "diagnostics"))]
mod cpu_frame;
mod compute;

/// Install the checked native execution hand-offs before title execution.
///
/// # Safety
/// The launcher has verified the retail executable, and its image is still
/// mapped and quiescent. Each hand-off also checks its instruction window.
pub unsafe fn install_execution(base: usize, size: usize) {
    compute::install(base, size);
    #[cfg(windows)]
    // SAFETY: the same verified, quiescent image contains the gate store.
    unsafe { install_gate(base, size) };
    #[cfg(windows)]
    // SAFETY: both queue hand-offs are checked in the quiescent image.
    unsafe { install_frame_sync(base, size) };
    #[cfg(all(windows, feature = "diagnostics"))]
    // SAFETY: the diagnostics hook checks the producer entry in that same image.
    unsafe { cpu_frame::install(base, size) };
    #[cfg(windows)]
    // SAFETY: the four label call windows are checked in the quiescent image.
    unsafe { install_label_sync(base, size) };
    // SAFETY: runs before the engine starts and checks both query windows.
    #[cfg(windows)]
    unsafe { install_query_sync(base, size) };
    // SAFETY: the progress record and its checked call windows belong to the same image.
    #[cfg(windows)]
    unsafe { install_progress_sync(base, size) };
}

/// The dev switch.
pub fn asked() -> bool {
    std::env::var("VICTORY_NATIVE_OBSERVE").is_ok_and(|v| v == "1")
}

/// Diagnostics builds: `VICTORY_NATIVE_SHADOW=1` (with the observer) also feeds the hooked
/// barriers and the engine's first-use records into R1 recorders in shadow mode and compares
/// the states (`victory_gpu::pandora_native_adapt::shadow`), and looks up root view addresses.
#[cfg(feature = "diagnostics")]
fn shadow_asked() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| std::env::var("VICTORY_NATIVE_SHADOW").is_ok_and(|v| v == "1"))
}

#[cfg(not(feature = "diagnostics"))]
fn shadow_asked() -> bool {
    false
}

/// Whether the shadow hook was installed (the observer hooks feed the shadow only then).
#[cfg(feature = "diagnostics")]
static SHADOW: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(feature = "diagnostics")]
fn shadow_on() -> bool {
    SHADOW.load(Ordering::Relaxed)
}

/// The engine's first-use record (`+0x4DBD700`): rcx context, dl flag, r8 engine object, r9
/// selector pointer, fifth argument (entry rsp + 0x28) the normalized state word. Shadow only.
#[cfg(feature = "diagnostics")]
const FIRST_USE_RVA: u32 = 0x4DBD700;
/// `push r15; push r14; push r13; push r12; push rsi` (position independent).
#[cfg(feature = "diagnostics")]
const FIRST_USE_PROLOGUE: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55, 0x41, 0x54, 0x56];

/// The subresource shape of an engine object (fields per the manifest's emitter ABI).
///
/// # Safety
/// `object` is a live engine object.
#[cfg(feature = "diagnostics")]
unsafe fn shape(object: u64) -> victory_gpu::pandora_native_adapt::shadow::Shape {
    use victory_gpu::pandora_native_adapt::shadow::Shape;
    let o = object as usize;
    // SAFETY: the caller's live object.
    unsafe {
        let kind = ((o + 0x10) as *const u16).read_unaligned() & 0x1F80;
        if kind != 0x980 {
            return Shape::BUFFER;
        }
        let flags = ((o + 0x0E) as *const u8).read();
        let format = ((o + 0x3F) as *const u8).read();
        let dimension = ((o + 0x3E) as *const u8).read();
        let mips = u16::from(((o + 0x42) as *const u8).read()).max(1);
        let array = ((o + 0x3C) as *const u16).read_unaligned().max(1);
        let slices = if dimension == 3 { 1 } else { array };
        let planes = if flags & 0x40 != 0 && matches!(format, 20 | 118) { 2 } else { 1 };
        Shape { texture: true, mips, slices, planes }
    }
}

/// The list epoch of a context (`ctx+0x12194`).
///
/// # Safety
/// `ctx` is a live engine context.
#[cfg(feature = "diagnostics")]
unsafe fn epoch(ctx: u64) -> u32 {
    // SAFETY: the caller's context.
    unsafe { ((ctx as usize + layout::CONTEXT_EPOCH) as *const u32).read() }
}

#[cfg(feature = "diagnostics")]
unsafe extern "C" fn first_use(regs: *mut Regs) {
    use victory_gpu::pandora_native_adapt::shadow;
    if !shadow_on() {
        return;
    }
    // SAFETY: the thunk's saved registers at the first-use record's entry; the object, the
    // selector and the fifth argument are live for the call.
    unsafe {
        let r = &*regs;
        let (ctx, object) = (r.rcx, r.r8);
        if object == 0 || ctx == 0 {
            return;
        }
        let entry_rsp = std::ptr::addr_of!(r.ret) as usize;
        let word = ((entry_rsp + 0x28) as *const u16).read_unaligned();
        let selector = if r.r9 == 0 { Selector::WHOLE } else { Selector::from_bytes((r.r9 as *const [u8; 6]).read_unaligned()) };
        let shape = shape(object);
        let epoch = epoch(ctx);
        let column = hidden::column(ctx);
        shadow::with(|s| {
            s.bind_column(column, ctx, epoch);
            s.first_use(ctx, epoch, object, shape, selector, word);
        });
    }
}

static BASE: OnceLock<usize> = OnceLock::new();
static RETURN: OnceLock<usize> = OnceLock::new();
/// Presents between two summaries in the log.
const SUMMARY_EVERY: u64 = 600;
static PRESENTS: AtomicU64 = AtomicU64::new(0);
/// The CPU gate label's address global (`qword_1475E75D0`).
const GATE_LABEL: usize = 0x75E75D0;

thread_local! {
    static RETURNS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

fn observe(op: TitleOp) {
    OBSERVER.observe(&op);
}

/// The context of a recorder subobject.
fn ctx_of(subobject: u64, offset: usize) -> u64 {
    subobject.wrapping_sub(offset as u64)
}

/// # Safety
/// `ctx` is a live engine context.
unsafe fn graphics(ctx: u64) -> bool {
    // SAFETY: the caller's context.
    unsafe { observer::graphics_context(ctx) }
}

fn constants(regs: &Regs, point: BindPoint) {
    observe(TitleOp::RootConstants { point, offset: regs.r9 as u32, count: regs.r8 as u32 });
}

unsafe extern "C" fn compute_constants(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    constants(unsafe { &*regs }, BindPoint::Compute);
}

unsafe extern "C" fn graphics_constants(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    constants(unsafe { &*regs }, BindPoint::Graphics);
}

/// # Safety
/// The emitter's entry registers: rcx subobject, rdx engine object, r8/r9 states, the selector
/// pointer as the fifth argument.
unsafe fn barrier(regs: &Regs, subobject: usize) {
    let object = regs.rdx;
    if object == 0 {
        return;
    }
    // SAFETY: the emitter's live object (fields per the manifest's ABI) and its stack arguments:
    // `ret` is the return slot at entry rsp, the fifth argument is at entry rsp + 0x28.
    unsafe {
        let o = object as usize;
        let kind = ((o + 0x10) as *const u16).read_unaligned() & 0x1F80;
        let flags = ((o + 0x0E) as *const u8).read();
        let format = ((o + 0x3F) as *const u8).read();
        let entry_rsp = std::ptr::addr_of!(regs.ret) as usize;
        let sel_ptr = ((entry_rsp + 0x28) as *const u64).read();
        let selector = if sel_ptr == 0 { Selector::WHOLE } else { Selector::from_bytes((sel_ptr as *const [u8; 6]).read_unaligned()) };
        let ctx = ctx_of(regs.rcx, subobject);
        observe(TitleOp::Barrier {
            graphics_context: graphics(ctx),
            object,
            texture: kind == 0x980,
            two_planes: flags & 0x40 != 0 && matches!(format, 20 | 118),
            old: regs.r8 as u32,
            new: regs.r9 as u32,
            selector,
        });
        #[cfg(feature = "diagnostics")]
        if shadow_on() {
            let shape = shape(object);
            let epoch = epoch(ctx);
            let (old, new) = (regs.r8 as u32, regs.r9 as u32);
            let mode = ((ctx as usize + layout::MODE) as *const u8).read();
            let column = hidden::column(ctx);
            let replay = ctx == hidden::commit_context();
            let caller = (regs.ret as usize).wrapping_sub(*BASE.get().unwrap_or(&0));
            let table = hidden::table_sample(caller, object, column, epoch, shape.texture, selector, old);
            victory_gpu::pandora_native_adapt::shadow::with(|s| {
                s.bind_column(column, ctx, epoch);
                s.table_sample(table);
                s.barrier(ctx, epoch, mode, object, shape, old, new, selector, replay);
            });
        }
    }
}

unsafe extern "C" fn barrier_a(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers at the A emitter's entry.
    unsafe { barrier(&*regs, layout::SUBOBJECT_A) };
}

unsafe extern "C" fn barrier_b(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers at the B emitter's entry.
    unsafe { barrier(&*regs, layout::SUBOBJECT_B) };
}

unsafe fn global(regs: &Regs, subobject: usize) {
    let ctx = ctx_of(regs.rcx, subobject);
    // SAFETY: rcx is the live subobject of a context.
    let graphics_context = unsafe { graphics(ctx) };
    observe(TitleOp::GlobalBarrier { graphics_context, old: regs.rdx as u8, new: regs.r8 as u8 });
    #[cfg(feature = "diagnostics")]
    if shadow_on() {
        use victory_gpu::pandora_native_adapt::states;
        let b = subobject == layout::SUBOBJECT_B;
        let o = states::normalize(regs.rdx as u8 & 0x3F, b);
        let n = states::normalize(regs.r8 as u8 & 0x3F, b);
        let masks = [states::sync(o, graphics_context, 0), states::sync(n, graphics_context, 0), states::access(o, 0), states::access(n, 0)];
        if (masks[2] | masks[3]) & 0x10 != 0 {
            // SAFETY: the live context and its pending (thread-owned) global barrier, if any.
            let (epoch, open) = unsafe {
                let record = ((regs.rcx as usize + 0x1B1B0) as *const *const [u32; 4]).read();
                (epoch(ctx), if record.is_null() { [0; 4] } else { record.read_unaligned() })
            };
            victory_gpu::pandora_native_adapt::shadow::with(|s| s.global_uav(ctx, epoch, masks, open));
        }
    }
}

unsafe extern "C" fn global_a(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    unsafe { global(&*regs, layout::SUBOBJECT_A) };
}

unsafe extern "C" fn global_b(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    unsafe { global(&*regs, layout::SUBOBJECT_B) };
}

unsafe extern "C" fn dispatch(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    let r = unsafe { &*regs };
    observe(TitleOp::Dispatch { groups: [r.rdx as u32, r.r8 as u32, r.r9 as u32] });
    #[cfg(feature = "diagnostics")]
    if shadow_on() && r.rcx != 0 {
        // SAFETY: rcx is the live context of the dispatch.
        let vas = unsafe { root_view_addresses(r.rcx) };
        victory_gpu::pandora_native_adapt::shadow::with(|s| {
            s.root_views(vas.as_deref(), victory_gpu::pandora_native_adapt::shadow::find_root_view)
        });
    }
}

/// The compute program's root SRV and UAV addresses (`ctx+0x10` program record: SRV count
/// `+0x111`, UAV count `+0x113`; addresses `ctx+0xDAC0` / `ctx+0xDB00`, 8 bytes each; the
/// compute prep `+0x248C2A0` reads them so). `None` for a missing program or counts over 8.
///
/// # Safety
/// `ctx` is a live engine context.
#[cfg(feature = "diagnostics")]
unsafe fn root_view_addresses(ctx: u64) -> Option<Vec<u64>> {
    use victory_gpu::pandora_native_adapt::roots::root_va_array;
    // SAFETY: the caller's context and its current program record.
    unsafe {
        let program = ((ctx as usize + 0x10) as *const u64).read();
        if program < 0x10000 {
            return None;
        }
        let srvs = ((program as usize + 0x111) as *const u8).read();
        let uavs = ((program as usize + 0x113) as *const u8).read();
        if srvs > 8 || uavs > 8 {
            return None;
        }
        let mut out = Vec::with_capacity(usize::from(srvs + uavs));
        for (n, uav) in [(srvs, false), (uavs, true)] {
            let at = ctx as usize + root_va_array(BindPoint::Compute, uav);
            out.extend((0..usize::from(n)).map(|k| ((at + 8 * k) as *const u64).read()));
        }
        Some(out)
    }
}

unsafe extern "C" fn label_wait(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    let r = unsafe { &*regs };
    let gate = BASE.get().map_or(0, |&base| {
        // SAFETY: a global of the mapped image (set at device init, 0 before).
        unsafe { ((base + GATE_LABEL) as *const u64).read_volatile() }
    });
    observe(TitleOp::LabelWait { address: r.rdx, value: r.r8, cpu_gate: gate != 0 && r.rdx == gate });
}

unsafe extern "C" fn breadcrumb(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    observe(TitleOp::Breadcrumb { value: unsafe { (*regs).rdx } as u32 });
}

unsafe extern "C" fn paired_write(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    observe(TitleOp::PairedWrite { node: unsafe { (*regs).rdx } });
}

unsafe extern "C" fn tracking(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    observe(TitleOp::Tracking { on: unsafe { (*regs).rdx } as u8 == 1 });
}

unsafe extern "C" fn limiter(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    observe(TitleOp::Limiter { token: unsafe { (*regs).rcx } });
}

unsafe extern "C" fn present(_: *mut Regs) {
    observe(TitleOp::PresentFlush);
    let n = PRESENTS.fetch_add(1, Ordering::Relaxed) + 1;
    if n.is_multiple_of(SUMMARY_EVERY) {
        tracing::info!(presents = n, "native adaptor observer: {}", OBSERVER.summary());
        #[cfg(feature = "diagnostics")]
        compute::summary(n);
        #[cfg(feature = "diagnostics")]
        if shadow_on()
            && let Some(line) = victory_gpu::pandora_native_adapt::shadow::summary()
        {
            tracing::info!(presents = n, "native adaptor shadow: {line}");
        }
    }
}

/// The CPU gate store `+0x44B6B0` begins with a RIP-relative load. Redirect
/// its caller through the existing tail thunk and run the fence signal after
/// the engine has published its value.
#[cfg(windows)]
const GATE_CALL_SITE: usize = 0x267829D;
#[cfg(windows)]
const GATE_THUNK: usize = 0x44B6A0;
#[cfg(windows)]
static GATE_BASE: OnceLock<usize> = OnceLock::new();
#[cfg(windows)]
static GATE_RETURN: OnceLock<usize> = OnceLock::new();

#[cfg(windows)]
thread_local! {
    static GATE_RETURNS: RefCell<Vec<u64>> = const { RefCell::new(Vec::new()) };
}

#[cfg(windows)]
fn gate_address() -> u64 {
    GATE_BASE.get().map_or(0, |base| {
        // SAFETY: the checked image retains this global throughout execution.
        unsafe { ((*base + GATE_LABEL) as *const u64).read_volatile() }
    })
}

#[cfg(windows)]
unsafe extern "C" fn gate_store(regs: *mut Regs) {
    let Some(&stub) = GATE_RETURN.get() else { return };
    // SAFETY: this is the redirect thunk's saved return slot.
    let regs = unsafe { &mut *regs };
    GATE_RETURNS.with_borrow_mut(|returns| returns.push(regs.ret));
    regs.ret = stub as u64;
}

#[cfg(windows)]
unsafe extern "C" fn gate_returned(label: u64, slot: *mut u64) {
    let Some(back) = GATE_RETURNS.with_borrow_mut(Vec::pop) else { std::process::abort() };
    // SAFETY: the after stub passes the actual return slot.
    unsafe { slot.write(back) };
    if label == 0 || label != gate_address() {
        return;
    }
    // SAFETY: the store returns its engine-owned label pointer in RAX, and
    // the label is still live on the calling thread.
    let value = unsafe { (label as *const u64).read_volatile() };
    victory_gpu::pandora_native_adapt::sync::cpu_gate_published(label, value);
    if BASE.get().is_some() {
        observe(TitleOp::CpuGate { value });
    }
}

#[cfg(windows)]
unsafe fn install_gate(base: usize, size: usize) {
    if GATE_LABEL + size_of::<u64>() > size || GATE_CALL_SITE + 5 > size {
        return;
    }
    let stub = match callhook::after_stub(gate_returned) {
        Ok(stub) => stub,
        Err(error) => {
            tracing::warn!(%error, "native CPU gate return stub failed");
            return;
        }
    };
    let _ = GATE_RETURN.set(stub);
    // SAFETY: redirect_call verifies the original call in the quiescent image.
    if let Err(error) = unsafe { callhook::redirect_call(base + GATE_CALL_SITE, base + GATE_THUNK, gate_store) } {
        tracing::warn!(%error, "native CPU gate call site differs");
        return;
    }
    let _ = GATE_BASE.set(base);
    victory_gpu::pandora_native_adapt::sync::install_cpu_gate(gate_address);
}

#[cfg(windows)]
const PRESENT_CALL: usize = 0x24824C1;
#[cfg(windows)]
const PRESENT_WINDOW: &[u8] = &[0xff, 0x90, 0x00, 0x01, 0x00, 0x00];
#[cfg(windows)]
const WAIT_TOKEN: usize = 0x4FB0A90;
#[cfg(windows)]
const WAIT_WINDOW: &[u8] = &[0x48, 0x83, 0xec, 0x48, 0x45, 0x89, 0xc1];

#[cfg(windows)]
type WaitToken = unsafe extern "system" fn(usize, u64, u32);
#[cfg(windows)]
static ORIGINAL_WAIT_TOKEN: OnceLock<WaitToken> = OnceLock::new();

#[cfg(windows)]
unsafe extern "C" fn present_ticket(regs: *mut Regs, record: u64, _: u64) {
    // SAFETY: the checked worker site has R12 at the active present record.
    // The original stack starts at the thunk's ret field. The worker uses
    // these same two stack slots for its subsequent queue Signal call.
    let (pipeline, fence, sequence) = unsafe {
        let stack = std::ptr::addr_of!((*regs).ret).cast::<u8>();
        let pipeline = (record as *const u8).add(0x48).cast::<u64>().read();
        let fence = stack.add(0x98).cast::<usize>().read();
        let sequence = stack.add(0xa0).cast::<u64>().read();
        (pipeline, fence, sequence)
    };
    victory_gpu::pandora_native_adapt::sync::worker_present_ticket(pipeline, fence, sequence);
}

#[cfg(windows)]
unsafe extern "system" fn wait_queue_token(fence: usize, token: u64, policy: u32) {
    // SAFETY: the engine has resolved the token to its live fence object.
    if unsafe { victory_gpu::pandora_native_adapt::sync::wait_queue_token(fence, token) } {
        return;
    }
    if let Some(wait) = ORIGINAL_WAIT_TOKEN.get() {
        // SAFETY: the original entry uses these same three arguments.
        unsafe { wait(fence, token, policy) };
    }
}

#[cfg(windows)]
unsafe extern "C" fn display_origin(_: *mut Regs, record: u64, _: u64) {
    // SAFETY: R12 names the checked worker's type-three packet. Its second
    // payload word is the same frame ID used for the engine's token table.
    let frame = unsafe { (record as *const u64).add(2).read() };
    #[cfg(feature = "diagnostics")]
    victory_gpu::cpu_frame::point(victory_gpu::cpu_frame::Event::OriginReceived, frame, 0);
    victory_gpu::frame::worker_origin(frame);
}

#[cfg(windows)]
unsafe extern "C" fn render_frame(_: *mut Regs, frame: u64, _: u64) {
    #[cfg(feature = "diagnostics")]
    victory_gpu::cpu_frame::frame_begin(frame as u32);
    victory_gpu::frame::engine_frame(frame as u32);
}

#[cfg(windows)]
unsafe extern "C" fn display_interval(regs: *mut Regs, request: u64) {
    // SAFETY: the checked call has the selected DXGI refresh divisor in ECX
    // and the live engine frame policy record in RSI, beginning with its FPS.
    let (refreshes, fps) = unsafe { ((*regs).rcx as u32, (request as *const u16).read()) };
    victory_gpu::frame::engine_interval(if fps == 1000 { 0 } else { refreshes });
}

#[cfg(windows)]
unsafe fn install_frame_sync(base: usize, size: usize) {
    use callhook::IntegerReg;
    const ORIGIN: usize = 0x2482448;
    const ORIGIN_WINDOW: &[u8] = &[0xff, 0x90, 0x80, 0x02, 0x00, 0x00];
    const RENDER_FRAME: usize = 0x24841A6;
    const FRAME_WINDOW: &[u8] = &[0xff, 0x90, 0x90, 0x00, 0x00, 0x00];
    const INTERVAL_CALL: usize = 0x247AB6C;
    const INTERVAL_TARGET: usize = 0x2481E80;
    if [PRESENT_CALL + PRESENT_WINDOW.len(), WAIT_TOKEN + WAIT_WINDOW.len(),
        ORIGIN + ORIGIN_WINDOW.len(), RENDER_FRAME + FRAME_WINDOW.len(),
        INTERVAL_CALL + 5, INTERVAL_TARGET].into_iter().any(|end| end > size)
    {
        return;
    }
    // SAFETY: the two virtual call sites have aligned stacks. Neither
    // requires an upper YMM value across the call.
    let frame_events = unsafe {
        callhook::hook_selection(base + ORIGIN, ORIGIN_WINDOW, display_origin, [IntegerReg::R12, IntegerReg::R15])
            .and_then(|()| callhook::hook_selection(base + RENDER_FRAME, FRAME_WINDOW, render_frame, [IntegerReg::Si, IntegerReg::Di]))
    };
    if let Err(error) = frame_events {
        tracing::warn!(%error, "native frame event sites differ");
        return;
    }
    // SAFETY: the redirect verifies the quiescent call to the interval
    // selector's store. RSI holds that call's original policy record.
    if let Err(error) = unsafe {
        callhook::redirect_call_with_register(base + INTERVAL_CALL, base + INTERVAL_TARGET, IntegerReg::Si, display_interval)
    } {
        tracing::warn!(%error, "native display interval call site differs");
        return;
    }
    // SAFETY: this quiescent worker window is aligned to 16 bytes, with no
    // volatile vector values surviving its virtual call.
    if let Err(error) = unsafe {
        callhook::hook_selection(base + PRESENT_CALL, PRESENT_WINDOW, present_ticket, [IntegerReg::R12, IntegerReg::R15])
    } {
        tracing::warn!(%error, "native present worker call site differs");
        return;
    }
    // SAFETY: the checked wait entry is resolved to the normal fence ABI.
    match unsafe { callhook::replace_entry(base + WAIT_TOKEN, WAIT_WINDOW, wait_queue_token as *const () as usize) } {
        Ok(wait) => {
            // SAFETY: replace_entry returned the original entry for WaitToken.
            let _ = ORIGINAL_WAIT_TOKEN.set(unsafe { std::mem::transmute::<usize, WaitToken>(wait) });
        }
        Err(error) => tracing::warn!(%error, "native fence wait entry differs"),
    }
}

#[cfg(windows)]
unsafe extern "C" fn native_label_wait(regs: *mut Regs, list: u64, address: u64) {
    // SAFETY: the thunk's saved registers contain the chosen comparison.
    if unsafe { (*regs).r8 } == 7 {
        use victory_gpu::pandora_native_adapt::sync::{ListSync, tag_list_sync};
        tag_list_sync(list as usize, address, ListSync::Wait);
    }
}

#[cfg(windows)]
unsafe extern "C" fn native_label_signal(regs: *mut Regs, list: u64, address: u64) {
    // SAFETY: the thunk's saved registers contain the flush control.
    if unsafe { (*regs).r9 } == 0x800 {
        use victory_gpu::pandora_native_adapt::sync::{ListSync, tag_list_sync};
        tag_list_sync(list as usize, address, ListSync::Signal);
    }
}

#[cfg(windows)]
unsafe fn install_label_sync(base: usize, size: usize) {
    use callhook::{AtSelection, IntegerReg};
    const WAIT: &[u8] = &[0xff, 0x90, 0x50, 0x02, 0x00, 0x00];
    const SIGNAL: &[u8] = &[0xff, 0x90, 0x40, 0x02, 0x00, 0x00];
    const SITES: &[(usize, &[u8], AtSelection)] = &[
        (0x2484B0C, WAIT, native_label_wait),
        (0x248FF7C, WAIT, native_label_wait),
        (0x7D2192, SIGNAL, native_label_signal),
        (0x6C6672, SIGNAL, native_label_signal),
    ];
    for &(rva, bytes, _) in SITES {
        // SAFETY: the window lies in the mapped image after the bounds check.
        if rva + bytes.len() > size
            || unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } != bytes
        {
            tracing::warn!(rva, "native engine label call site differs");
            return;
        }
    }
    for &(rva, bytes, callback) in SITES {
        // SAFETY: each checked site is a virtual call with a 16-byte aligned
        // stack and no live volatile vector values across the call.
        if let Err(error) = unsafe {
            callhook::hook_selection(base + rva, bytes, callback, [IntegerReg::Cx, IntegerReg::Dx])
        } {
            tracing::warn!(%error, rva, "could not install engine label call hook");
            return;
        }
    }
    victory_gpu::pandora_native_adapt::sync::enable_engine_labels();
}

#[cfg(windows)]
type QueryRead = unsafe extern "system" fn(usize, u32, *mut u8, usize) -> bool;
#[cfg(windows)]
static ORIGINAL_QUERY_READ: OnceLock<QueryRead> = OnceLock::new();
#[cfg(windows)]
static NATIVE_QUERY: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

#[cfg(windows)]
unsafe extern "C" fn native_timestamp(_: *mut Regs, list: u64, address: u64) {
    if NATIVE_QUERY.load(Ordering::Acquire) {
        use victory_gpu::pandora_native_adapt::{queries, sync::{ListSync, tag_list_sync}};
        queries::begin(address);
        tag_list_sync(list as usize, address, ListSync::Timestamp);
    }
}

#[cfg(windows)]
unsafe extern "system" fn read_engine_query(query: usize, slot: u32, out: *mut u8, bytes: usize) -> bool {
    if NATIVE_QUERY.load(Ordering::Acquire) {
        // SAFETY: this is the checked query reader entry and receives its
        // live object, slot index, destination and requested result size.
        if let Some(read) = unsafe { victory_gpu::pandora_native_adapt::queries::read(query, slot, out, bytes) } {
            return read;
        }
    }
    // SAFETY: the saved original entry has this reader ABI.
    ORIGINAL_QUERY_READ.get().is_some_and(|read| unsafe { read(query, slot, out, bytes) })
}

#[cfg(windows)]
unsafe fn install_query_sync(base: usize, size: usize) {
    use callhook::IntegerReg;
    const MARK: usize = 0x2482B31;
    const READ: usize = 0x55ACC60;
    const MARK_WINDOW: &[u8] = &[0xff, 0x90, 0x40, 0x02, 0x00, 0x00];
    const READ_WINDOW: &[u8] = &[0x48, 0x83, 0xec, 0x28, 0x48, 0x8b, 0x41, 0x48];
    if !victory_gpu::pandora_native_adapt::sync::engine_labels()
        || MARK + MARK_WINDOW.len() > size || READ + READ_WINDOW.len() > size
    {
        return;
    }
    // SAFETY: the checked marker is an aligned virtual call whose receiver
    // and destination are still in RCX and RDX before it executes.
    if let Err(error) = unsafe {
        callhook::hook_selection(base + MARK, MARK_WINDOW, native_timestamp, [IntegerReg::Cx, IntegerReg::Dx])
    } {
        tracing::warn!(%error, "native query marker call site differs");
        return;
    }
    // SAFETY: the checked reader entry uses the QueryRead ABI.
    match unsafe { callhook::replace_entry(base + READ, READ_WINDOW, read_engine_query as *const () as usize) } {
        Ok(read) => {
            // SAFETY: replace_entry returned the original checked reader.
            let _ = ORIGINAL_QUERY_READ.set(unsafe { std::mem::transmute::<usize, QueryRead>(read) });
            NATIVE_QUERY.store(true, Ordering::Release);
        }
        Err(error) => tracing::warn!(%error, "native query reader entry differs"),
    }
}

#[cfg(windows)]
const PROGRESS_RECORD: usize = 0x75DF268;
#[cfg(windows)]
const FRAME_ORDINAL: usize = 0xA9437AC;
#[cfg(windows)]
static PROGRESS_BASE: OnceLock<usize> = OnceLock::new();

#[cfg(windows)]
fn progress_record() -> (u64, u32) {
    let Some(&base) = PROGRESS_BASE.get() else { return (0, 0) };
    // SAFETY: the verified image holds the live record pointer and frame ordinal.
    unsafe {
        (
            ((base + PROGRESS_RECORD) as *const u64).read_volatile(),
            ((base + FRAME_ORDINAL) as *const u32).read_volatile(),
        )
    }
}

#[cfg(windows)]
unsafe extern "C" fn native_progress_write(_: *mut Regs, list: u64, address: u64) {
    if PROGRESS_BASE.get().is_some() {
        #[cfg(feature = "diagnostics")]
        victory_gpu::pandora_native_adapt::progress::writer_called();
        use victory_gpu::pandora_native_adapt::sync::{ListSync, tag_list_sync};
        tag_list_sync(list as usize, address, ListSync::Breadcrumb);
    }
}

#[cfg(windows)]
unsafe extern "C" fn native_progress_read(_: *mut Regs) {
    victory_gpu::pandora_native_adapt::progress::collect();
}

#[cfg(windows)]
unsafe fn install_progress_sync(base: usize, size: usize) {
    use callhook::IntegerReg;
    use victory_gpu::pandora_native_adapt::{progress, sync};
    const WRITE: &[u8] = &[0x41, 0xff, 0x92, 0x38, 0x02, 0x00, 0x00];
    const WRITERS: [usize; 2] = [0x2490030, 0x4ED46A3];
    const READ: usize = 0x2483DE0;
    const READ_WINDOW: &[u8] = &[0x56, 0x57, 0x48, 0x83, 0xec, 0x28];
    if !sync::engine_labels() || PROGRESS_RECORD + 8 > size || FRAME_ORDINAL + 4 > size {
        return;
    }
    for rva in WRITERS {
        // SAFETY: the bytes are within the quiescent image after the bounds check.
        if rva + WRITE.len() > size
            || unsafe { std::slice::from_raw_parts((base + rva) as *const u8, WRITE.len()) } != WRITE
        {
            tracing::warn!(rva, "native progress writer call site differs");
            return;
        }
    }
    if READ + READ_WINDOW.len() > size {
        return;
    }
    // SAFETY: the reader's checked prologue consists of whole instructions.
    if let Err(error) = unsafe { callhook::hook_entry(base + READ, READ_WINDOW, native_progress_read) } {
        tracing::warn!(%error, "native progress reader entry differs");
        return;
    }
    for rva in WRITERS {
        // SAFETY: each checked call takes the list and address in RCX and RDX.
        if let Err(error) = unsafe {
            callhook::hook_selection(base + rva, WRITE, native_progress_write, [IntegerReg::Cx, IntegerReg::Dx])
        } {
            tracing::warn!(%error, rva, "could not install native progress writer");
            return;
        }
    }
    progress::install(progress_record);
    let _ = PROGRESS_BASE.set(base);
}

fn facade(regs: &mut Regs, slot: u16) {
    let Some(&stub) = RETURN.get() else { return };
    FacadeScope::enter(slot);
    RETURNS.with_borrow_mut(|r| r.push(regs.ret));
    regs.ret = stub as u64;
}

unsafe extern "C" fn facade_238(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    facade(unsafe { &mut *regs }, 0x238);
}

unsafe extern "C" fn facade_248(regs: *mut Regs) {
    // SAFETY: the thunk's saved registers.
    facade(unsafe { &mut *regs }, 0x248);
}

unsafe extern "C" fn facade_returned(_rax: u64, slot: *mut u64) {
    let Some(back) = RETURNS.with_borrow_mut(Vec::pop) else {
        std::process::abort();
    };
    // SAFETY: the stub's real return slot.
    unsafe { slot.write(back) };
    FacadeScope::leave(&OBSERVER);
}

/// The handler of each installable hook, by RVA.
const HANDLERS: &[(u32, Before)] = &[
    (0x4E96590, compute_constants),
    (0x4E89380, compute_constants),
    (0x4DA1210, graphics_constants),
    (0x4DC0070, barrier_a),
    (0x4DBF3C0, barrier_b),
    (0x4E3A610, global_a),
    (0x36550, global_b),
    (0x56A20, dispatch),
    (0x13E340, dispatch),
    (0x248FF40, label_wait),
    (0x2484AD0, label_wait),
    (0x248FFD0, breadcrumb),
    (0x4ED4670, breadcrumb),
    (0x7D2150, paired_write),
    (0x6C6630, paired_write),
    (0x6CE360, facade_238),
    (0x2491C90, facade_238),
    (0x56F20, facade_248),
    (0x2491CF0, facade_248),
    (0x2492270, tracking),
    (0x55ACF30, tracking),
    (0x2474740, limiter),
    (0x24846D0, present),
];

fn handler(h: &HookSpec) -> Option<Before> {
    HANDLERS.iter().find(|(rva, _)| *rva == h.rva).map(|(_, f)| *f)
}

/// SHA-256 of a file, lowercase hex.
#[cfg(windows)]
fn sha256_file(path: &Path) -> std::io::Result<String> {
    use windows_sys::Win32::Security::Cryptography::{BCRYPT_SHA256_ALG_HANDLE, BCryptHash};
    let data = std::fs::read(path)?;
    let len = u32::try_from(data.len()).map_err(|_| std::io::Error::other("executable over 4 GiB"))?;
    let mut out = [0u8; 32];
    // SAFETY: the buffers outlive the call; the algorithm handle is the system pseudo-handle.
    let status = unsafe { BCryptHash(BCRYPT_SHA256_ALG_HANDLE, std::ptr::null(), 0, data.as_ptr(), len, out.as_mut_ptr(), 32) };
    if status != 0 {
        return Err(std::io::Error::other(format!("BCryptHash failed: {status:#x}")));
    }
    Ok(out.iter().map(|b| format!("{b:02x}")).collect())
}

/// Installs the observer hooks for the known executable `exe` mapped at `base`.
///
/// # Safety
/// The image must stay mapped and no title code may run during installation.
pub unsafe fn install(base: usize, size: usize, exe: &Path) {
    let m = &manifest::SERIES_BUILD_1_0_2_1;
    match sha256_file(exe) {
        Ok(hash) if m.matches(&hash) => {}
        Ok(hash) => {
            tracing::warn!(%hash, "native adaptor observer: not the manifest's executable, nothing hooked");
            return;
        }
        Err(error) => {
            tracing::warn!(%error, "native adaptor observer: cannot hash the executable, nothing hooked");
            return;
        }
    }
    let bad = m.verify(|rva, n| {
        let end = (rva as usize).checked_add(n)?;
        // SAFETY: inside the mapped image.
        (end <= size).then(|| unsafe { std::slice::from_raw_parts((base + rva as usize) as *const u8, n) }.to_vec())
    });
    if !bad.is_empty() {
        for b in &bad {
            tracing::warn!(rva = format_args!("{:#x}", b.rva), name = b.name, found = ?b.found, "native adaptor observer: prologue differs");
        }
        return;
    }
    let mut planned = Vec::new();
    for h in m.installable() {
        match handler(h) {
            Some(f) => planned.push((h, f)),
            None => {
                tracing::warn!(rva = format_args!("{:#x}", h.rva), name = h.name, "native adaptor observer: no handler");
                return;
            }
        }
    }
    let stub = match callhook::after_stub(facade_returned) {
        Ok(stub) => stub,
        Err(error) => {
            tracing::warn!(%error, "native adaptor observer: return stub failed");
            return;
        }
    };
    let _ = RETURN.set(stub);
    let _ = BASE.set(base);
    for (h, f) in planned {
        // SAFETY: checked whole position-independent prologue at an entry of the quiescent image.
        if let Err(error) = unsafe { callhook::hook_entry(base + h.rva as usize, h.prologue, f) } {
            tracing::warn!(%error, rva = format_args!("{:#x}", h.rva), "native adaptor observer: hook failed");
            return;
        }
    }
    if shadow_asked() {
        install_shadow(base, size);
    }
    #[cfg(feature = "diagnostics")]
    compute::observe();
    #[cfg(all(windows, feature = "diagnostics"))]
    victory_gpu::pandora_native_adapt::sync::enable_present_observer();
    let skipped: Vec<_> = m.hooks.iter().filter(|h| !manifest::relocatable(h.prologue)).map(|h| h.name).collect();
    let facades = m.hooks.iter().filter(|h| matches!(h.owner, Owner::Facade { .. })).count();
    #[cfg(windows)]
    let gate_call_site = GATE_BASE.get().is_some();
    #[cfg(not(windows))]
    let gate_call_site = false;
    tracing::info!(
        hooks = m.installable().count(),
        facades,
        ?skipped,
        gate_call_site,
        "native adaptor observer installed (counts only; summary every {SUMMARY_EVERY} presents)"
    );
}

/// The shadow's own hooks, checked together before any is installed.
#[cfg(feature = "diagnostics")]
fn install_shadow(base: usize, size: usize) {
    let hooks = std::iter::once((FIRST_USE_RVA as usize, FIRST_USE_PROLOGUE, first_use as Before))
        .chain(hidden::HOOKS.iter().copied());
    for (rva, prologue, _) in hooks.clone() {
        if rva + prologue.len() > size {
            tracing::warn!(rva, "native adaptor shadow: hook outside the image");
            return;
        }
        // SAFETY: inside the mapped image.
        let found = unsafe { std::slice::from_raw_parts((base + rva) as *const u8, prologue.len()) };
        if found != prologue {
            tracing::warn!(rva, ?found, "native adaptor shadow: hook prologue differs");
            return;
        }
    }
    for (rva, prologue, handler) in hooks {
        // SAFETY: checked whole position-independent prologue in the quiescent image.
        if let Err(error) = unsafe { callhook::hook_entry(base + rva, prologue, handler) } {
            tracing::warn!(rva, %error, "native adaptor shadow: hook failed");
            return;
        }
    }
    victory_gpu::pandora_native_adapt::shadow::enable_group_audit();
    SHADOW.store(true, Ordering::Relaxed);
    tracing::info!("native adaptor shadow installed (first-use, state-store and lifetime hooks; R1 null recorders)");
}

#[cfg(not(feature = "diagnostics"))]
fn install_shadow(_: usize, _: usize) {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_installable_hook_has_a_handler_and_no_handler_is_stray() {
        let m = &manifest::SERIES_BUILD_1_0_2_1;
        for h in m.installable() {
            assert!(handler(h).is_some(), "{} has no handler", h.name);
        }
        for (rva, _) in HANDLERS {
            let h = m.by_rva(*rva).expect("handler for a manifest hook");
            assert!(manifest::relocatable(h.prologue), "{} is installable", h.name);
        }
        assert!(!asked() || std::env::var("VICTORY_NATIVE_OBSERVE").is_ok());
    }

    #[test]
    fn hashing_a_file() {
        let dir = tempfile::tempdir().unwrap();
        let p = dir.path().join("abc");
        std::fs::write(&p, b"abc").unwrap();
        assert_eq!(sha256_file(&p).unwrap(), "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    }
}
