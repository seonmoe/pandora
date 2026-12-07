//! The transient builders take their bank cells and recipe from the engine
//! recording context, invoking its dirty-view refresh before selecting a
//! descriptor. Publication finishes before the engine binds the table.
//! The diagnostic comparison uses the original builder at the same entry.

pub use victory_gpu::pandora_desc_publish::asked;
#[cfg(feature = "diagnostics")]
pub use victory_gpu::pandora_native_heap::{Class, RecipeEntry};
use victory_gpu::pandora_desc_publish::{self, Source};
use victory_loader::callhook::{self, Before, Regs};

use std::cell::RefCell;
use std::sync::OnceLock;

const BUILDERS: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const PERSISTENT: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54];
const CHECKOUT: &[u8] = &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53];
const CHUNK_BYTES: usize = 0x75DF1CC;
const FLUSH: &[&[u8]] = &[
    &[0x48, 0x83, 0xEC, 0x28, 0x4C, 0x8B, 0xC9],
    &[0x48, 0x83, 0xEC, 0x28, 0x49, 0x89, 0xC9],
];

static RETURN: OnceLock<usize> = OnceLock::new();
static CHUNK_SIZE_ADDRESS: OnceLock<usize> = OnceLock::new();
static IMAGE: OnceLock<u64> = OnceLock::new();

const GRAPHICS: usize = 0x4D9EFD0;
const COMPUTE: usize = 0x4EEC8E0;
const NULL_CONSTANT: u64 = 0x75E7598;
type Builder = unsafe extern "system" fn(u64, u64, u64);
type Refresh = unsafe extern "system" fn(u64, u64, u64, usize) -> u64;
static ORIGINAL: [OnceLock<Builder>; 2] = [const { OnceLock::new() }; 2];

#[cfg(feature = "diagnostics")]
type BenchObserver = fn(u32, [u64; 4]);
#[cfg(feature = "diagnostics")]
static BENCH_OBSERVER: OnceLock<BenchObserver> = OnceLock::new();

/// Observes the saved Win64 arguments before a descriptor builder runs.
#[cfg(feature = "diagnostics")]
pub fn set_bench_observer(observer: BenchObserver) -> bool {
    BENCH_OBSERVER.set(observer).is_ok()
}

#[cfg(feature = "diagnostics")]
fn observe(rva: u32, args: [u64; 4]) {
    if let Some(observer) = BENCH_OBSERVER.get() {
        observer(rva, args);
    }
}

enum Work {
    Table { source: Source, dst: u64, recipe: u64, stamp: Option<u64> },
    Checkout,
}

thread_local! {
    static PENDING: RefCell<Vec<(u64, Work)>> = const { RefCell::new(Vec::new()) };
}

fn on_return(regs: &mut Regs, work: Work) {
    if let Some(&stub) = RETURN.get() {
        PENDING.with_borrow_mut(|pending| pending.push((regs.ret, work)));
        regs.ret = stub as u64;
    }
}

unsafe extern "C" fn graphics(regs: *mut Regs) {
    // SAFETY: the trampoline's saved registers.
    unsafe { builder(&mut *regs, Source::Graphics) };
}

unsafe extern "C" fn compute(regs: *mut Regs) {
    // SAFETY: the trampoline's saved registers.
    unsafe { builder(&mut *regs, Source::Compute) };
}

fn builder(regs: &mut Regs, source: Source) {
    #[cfg(feature = "diagnostics")]
    observe(if source == Source::Graphics { GRAPHICS } else { COMPUTE } as u32,
        [regs.rcx, regs.rdx, regs.r8, regs.r9]);
    if pandora_desc_publish::active() && regs.r8 != 0 && regs.rdx != 0 {
        // SAFETY: the checked entry receives the live recipe in RDX.
        let stamp = unsafe { pandora_desc_publish::begin_table(source, regs.r8, regs.rdx) };
        on_return(regs, Work::Table { source, dst: regs.r8, recipe: regs.rdx, stamp });
    }
}

unsafe extern "system" fn graphics_native(context: u64, recipe: u64, dst: u64) {
    #[cfg(feature = "diagnostics")]
    observe(GRAPHICS as u32, [context, recipe, dst, 0]);
    // SAFETY: arguments at the verified graphics builder entry.
    unsafe { transient(Source::Graphics, context - 0x12780, context, recipe, dst) };
}

unsafe extern "system" fn compute_native(context: u64, recipe: u64, dst: u64) {
    #[cfg(feature = "diagnostics")]
    observe(COMPUTE as u32, [context, recipe, dst, 0]);
    // SAFETY: arguments at the verified alternate builder entry.
    unsafe { transient(Source::Compute, context - 0x12300, context, recipe, dst) };
}

unsafe fn transient(source: Source, context: u64, subcontext: u64, recipe: u64, dst: u64) {
    let Some(&base) = IMAGE.get() else { return };
    // SAFETY: the engine passes the live recipe and output allocation.
    let active = unsafe { pandora_desc_publish::begin_engine_table(source, dst, recipe) };
    // The original fills the shadow output and refreshes the same bank
    // cells once. The replacement then reads those engine-selected members.
    let shadow = active && pandora_desc_publish::engine_bindings_audit()
        && ORIGINAL[source as usize].get().is_some_and(|&original| {
            // SAFETY: the saved entry implements the same builder ABI.
            unsafe { original(subcontext, recipe, dst) };
            true
        });
    let refreshes = if source == Source::Graphics { [0x4D9F1F0, 0x4D9F500] } else { [0x4EECB20, 0x4EECB30] };
    let groups = [
        (0x40, Some((0x6200, refreshes[0])), 0x18, 0x75E7540),
        (0x39C0, None, 0x18, 0x75E7570),
        (0x5540, Some((0x70C0, refreshes[1])), 0x38, NULL_CONSTANT),
    ];
    let mut entries = (recipe + 0x18) as *const u32;
    for (group, (bank, refresh, member_handle, null_bank)) in groups.into_iter().enumerate() {
        // SAFETY: verified recipe header and entry array for this group.
        let count = unsafe { ((recipe + 0x0B + 2 * group as u64) as *const u8).read() };
        for _ in 0..count {
            // SAFETY: each entry names a cell in the live engine bank.
            let (mut entry, cell, mut member) = unsafe {
                let entry = entries.read_unaligned();
                let cell = u64::from(entry & 0x7FF);
                let member = (context + bank + cell * 8) as *mut u64;
                (entry, cell, member.read_unaligned())
            };
            if let Some((dirty_bank, refresh)) = refresh {
                let dirty = (context + dirty_bank + cell * 2) as *mut u16;
                // SAFETY: this is the matching engine dirty-size cell.
                let bytes = unsafe { dirty.read_unaligned() };
                if bytes != 0 {
                    // SAFETY: this title owns the bank on this recorder.
                    // The checked refresh entry takes the live byte count.
                    unsafe {
                        dirty.write_unaligned(0);
                        let refresh: Refresh = std::mem::transmute((base + refresh) as usize);
                        member = refresh(context, cell, member, usize::from(bytes));
                        ((context + bank + cell * 8) as *mut u64).write_unaligned(member);
                        entry = entries.read_unaligned();
                    }
                }
            }
            let (object, field) = if member != 0 {
                let field = member + member_handle;
                (Some(field), field)
            } else {
                let template = if null_bank == NULL_CONSTANT { 0 }
                    else if entry & 0x8000 != 0 { 4 } else { (entry >> 12) & 3 };
                (None, base + null_bank + 8 * u64::from(template))
            };
            let slot = (entry >> 16) & 0x3FF;
            // SAFETY: the selected member or null template owns the handle.
            let handle = unsafe { (field as *const u64).read_unaligned() };
            if active {
                pandora_desc_publish::select_engine_view(object, handle, slot as usize);
            }
            if !shadow {
                // SAFETY: the engine owns both 32-byte console descriptor records.
                let output = (dst + 32 * u64::from(slot)) as *mut [u8; 32];
                unsafe {
                    let record = (handle as *const [u8; 32]).read_unaligned();
                    output.write_unaligned(record);
                }
            }
            // SAFETY: step within the entry array or one past the end.
            entries = unsafe { entries.add(1) };
        }
    }
    if active {
        pandora_desc_publish::end_engine_table(dst);
    }
}

unsafe extern "C" fn persistent(regs: *mut Regs) {
    // SAFETY: the trampoline's saved registers.
    let regs = unsafe { &mut *regs };
    #[cfg(feature = "diagnostics")]
    observe(0x4FD29E0, [regs.rcx, regs.rdx, regs.r8, regs.r9]);
    if pandora_desc_publish::active() && regs.rdx != 0 {
        // SAFETY: the verified fill takes a live table object in RDX.
        let [recipe, dst] = unsafe { ((regs.rdx + 8) as *const [u64; 2]).read_unaligned() };
        if dst != 0 && recipe & !3 != 0 {
            // SAFETY: the verified fill reads this recipe after this hook.
            let stamp = unsafe { pandora_desc_publish::begin_table(Source::Persistent, dst, recipe & !3) };
            on_return(regs, Work::Table { source: Source::Persistent, dst, recipe: recipe & !3, stamp });
        }
    }
}

unsafe extern "C" fn checkout(regs: *mut Regs) {
    if pandora_desc_publish::active() {
        // SAFETY: the trampoline's saved registers.
        on_return(unsafe { &mut *regs }, Work::Checkout);
    }
}

unsafe extern "C" fn flush(regs: *mut Regs) {
    // SAFETY: the trampoline's saved registers.
    let regs = unsafe { &*regs };
    if pandora_desc_publish::active() && regs.rdx as u32 == 0 {
        pandora_desc_publish::flush_view(regs.rcx);
    }
    // The sampler branch calls the device's CopyDescriptorsSimple.
}

unsafe extern "C" fn free_view(regs: *mut Regs) {
    // SAFETY: the trampoline saved the title registers before the store.
    pandora_desc_publish::free_view(unsafe { (*regs).rcx });
}

unsafe extern "C" fn returned(rax: u64, slot: *mut u64) {
    let Some((back, work)) = PENDING.with_borrow_mut(Vec::pop) else {
        std::process::abort();
    };
    // SAFETY: the trampoline's real return slot.
    unsafe { slot.write(back) };
    match work {
        Work::Table { source, dst, recipe, stamp } => {
            // SAFETY: the verified builder just consumed the recipe and
            // still owns its destination. The hook runs before its caller.
            unsafe { pandora_desc_publish::table(source, dst, recipe, stamp) };
        }
        Work::Checkout if rax != 0 => {
            // SAFETY: a successful checkout returns a live chunk record.
            let base = unsafe { ((rax + 0x10) as *const u64).read_unaligned() };
            if let Some(&address) = CHUNK_SIZE_ADDRESS.get() {
                // SAFETY: the mapped title's ring size global, set at heap init.
                let bytes = unsafe { (address as *const u32).read_unaligned() };
                pandora_desc_publish::checkout(base, u64::from(bytes));
            }
        }
        Work::Checkout => {}
    }
}

/// Installs the checked hooks for the known title image.
///
/// # Safety
/// The image must stay mapped and no title code may run during installation.
pub unsafe fn install(base: usize, size: usize, known_build: bool) {
    if !known_build || size < NULL_CONSTANT as usize + size_of::<u64>() {
        tracing::warn!("descriptor publication: unrecognised executable");
        return;
    }
    let hooks: [(usize, &[&[u8]], Before); 5] = [
        (GRAPHICS, &[BUILDERS], graphics),
        (COMPUTE, &[BUILDERS], compute),
        (0x4FD29E0, &[PERSISTENT], persistent),
        (0x5C280, &[CHECKOUT], checkout),
        (0x4ECC830, FLUSH, flush),
    ];
    // SAFETY: read only the probe windows inside the mapped image.
    let mut verified = Vec::new();
    for (rva, forms, handler) in hooks {
        let expected = forms.iter().find(|bytes| {
            rva.checked_add(bytes.len()).is_some_and(|end| end <= size)
                && unsafe { std::slice::from_raw_parts((base + rva) as *const u8, bytes.len()) } == **bytes
        });
        let Some(expected) = expected else {
            tracing::warn!(rva = format_args!("{rva:#x}"), "descriptor publication: hook signature differs");
            return;
        };
        verified.push((rva, *expected, handler));
    }
    let stub = match callhook::after_stub(returned) {
        Ok(stub) => stub,
        Err(error) => {
            tracing::warn!(%error, "descriptor publication: return stub failed");
            return;
        }
    };
    let _ = RETURN.set(stub);
    let _ = CHUNK_SIZE_ADDRESS.set(base + CHUNK_BYTES);
    let publish = asked();
    let engine = publish && pandora_desc_publish::engine_bindings_asked();
    let _ = IMAGE.set(base as u64);
    for (rva, expected, handler) in verified {
        if engine && let Some((index, replacement)) = match rva {
            GRAPHICS => Some((0, graphics_native as Builder)),
            COMPUTE => Some((1, compute_native as Builder)),
            _ => None,
        } {
            // SAFETY: the checked entries and Rust replacements use the
            // same three-argument Win64 ABI.
            let original = unsafe { callhook::replace_entry(base + rva, expected, replacement as usize) };
            match original {
                Ok(original) => {
                    // SAFETY: this thunk enters the original builder.
                    let _ = ORIGINAL[index].set(unsafe { std::mem::transmute::<usize, Builder>(original) });
                }
                Err(error) => {
                    tracing::warn!(%error, rva = format_args!("{rva:#x}"), "engine descriptor builder replacement failed");
                    return;
                }
            }
            continue;
        }
        // SAFETY: checked whole position-independent instructions at an
        // entry in the caller's quiescent mapped image.
        if let Err(error) = unsafe { callhook::hook_entry(base + rva, expected, handler) } {
            tracing::warn!(%error, rva = format_args!("{rva:#x}"), "descriptor publication: hook installation failed");
            return;
        }
    }
    if publish && pandora_desc_publish::native_heap_asked() {
        // The release store is inside a retry loop, before its CAS makes
        // the slot available to another worker. A return hook would race
        // with that worker's first new publication.
        let Some(site) = victory_loader::heap_sites::sites().into_iter().find(|site| site.window == 0x4fb05b5) else { return };
        let Some(end) = site.window.checked_add(usize::from(site.len)).filter(|&end| end <= size) else { return };
        // SAFETY: the site is wholly contained in the mapped image.
        let window = unsafe { std::slice::from_raw_parts((base + site.window) as *const u8, end - site.window) };
        if site.window(window).is_none() {
            tracing::warn!("descriptor publication: persistent freelist signature differs");
            return;
        }
        // SAFETY: the verified five bytes are whole, position-independent
        // instructions, and the checked loop enters before the span.
        if let Err(error) = unsafe { callhook::hook_entry(base + site.window + site.span, &window[site.span..site.span + 5], free_view) } {
            tracing::warn!(%error, "descriptor publication: persistent freelist hook failed");
            return;
        }
    }
    if publish {
        pandora_desc_publish::enable();
    }
    tracing::info!("descriptor publication: graphics, compute and persistent fills, ring checkout and view flush hooked");
}
