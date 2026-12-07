//! Versioned bindings for GPU-resolved tables proved to have fixed record
//! offsets. The shader still reads its usual record format. The list owns
//! a snapshot of the records, so storage and remaps can't rewrite a slot
//! under an older recording.

use super::{Generation, Span, active, book, canonical};
use crate::descriptor::host::{BufferWindow, HostHeap};
use crate::descriptor::View;
use crate::host::HostList;
use std::collections::BTreeMap;
use std::sync::Arc;
use victory_shader::native::{NativeProgram, ResourceType, RootType};

pub(crate) struct Slot {
    heap: Arc<HostHeap>,
    index: u32,
}

impl Drop for Slot {
    fn drop(&mut self) {
        self.heap.release(self.heap.id(), self.index, 1, true);
    }
}

/// (Root table slot, static offset in bytes). Check the resource trace as
/// well as the compiler's declared uses. An empty root-index list alone
/// cannot prove a shader does not fetch at a computed index.
pub(crate) fn fixed(program: &NativeProgram) -> Option<Vec<(u8, u32)>> {
    use victory_shader::resource::{self, Source};
    if program.layout.iter().any(|p| p.root == RootType::ResourceHeap) {
        return None;
    }
    let mut records: Vec<_> = program.used.iter()
        .filter(|u| u.root == RootType::Table && u.kind != ResourceType::Sampler)
        .map(|u| Some((u.slot, u.table_offset_dwords.checked_mul(4)? & !31)))
        .collect::<Option<_>>()?;
    if records.is_empty() || program.used.iter().any(|u| {
        u.kind == ResourceType::Sampler && records.iter().any(|&(slot, _)| slot == u.slot)
    }) {
        return None;
    }
    records.sort_unstable();
    records.dedup();
    let ir = victory_shader::ir::build(&program.patched_code(), program.wave64, program.vgprs).ok()?;
    let trace = resource::track(&ir, &program.layout, program.stage, None).ok()?;
    for (site, address) in trace.scalar {
        let Some(param) = program.layout.get(address.param).filter(|p| p.root == RootType::Table) else { continue };
        if address.dynamic.is_some() || address.dynamic2.is_some() {
            return None;
        }
        let is_sampler = program.used.iter().any(|u| u.slot == param.slot && u.kind == ResourceType::Sampler);
        if is_sampler {
            continue;
        }
        let inst = ir.blocks.get(site.0)?.insts.get(site.1)?;
        // A load larger than a view (or a split load crossing its end) can
        // read more records than the declarations name.
        let words = match inst.name() {
            "s_load_dword" => 1,
            "s_load_dwordx2" => 2,
            "s_load_dwordx4" => 4,
            "s_load_dwordx8" => 8,
            _ => return None,
        };
        if (address.offset & 31) + 4 * words > 32
            || records.binary_search(&(param.slot, address.offset & !31)).is_err()
        {
            return None;
        }
    }
    if trace.descriptors.iter().any(|d| d.source.leaves().iter().any(|s| matches!(s, Source::Fetched { .. }))) {
        return None;
    }
    Some(records)
}

pub(crate) struct Records {
    pub(crate) gpu: u64,
    pub(crate) roots: Vec<(u8, u32)>,
}

pub(crate) fn resolve_buffer(at: u64, bytes: u64, elements: (u32, bool, u32))
    -> Option<(Arc<Generation>, BufferWindow, u32)>
{
    let span = canonical(Span::new(at, bytes)?);
    #[cfg(feature = "diagnostics")]
    super::remap_meter::resolve(0);
    let generation = book().find(span).cloned()?;
    buffer_window(generation, span, elements)
}

/// Resolve the selected engine buffer's published generation for a raw root.
/// An unrelated publication covering the same address cannot supply its view.
pub(crate) fn resolve_owned_raw_buffer(object: u64, at: u64, bytes: u64)
    -> Option<(Arc<Generation>, BufferWindow, u32)>
{
    let span = canonical(Span::new(at, bytes)?);
    #[cfg(feature = "diagnostics")]
    super::remap_meter::resolve(1);
    let b = book();
    #[cfg(feature = "diagnostics")]
    let generation = {
        let result = b.find_owned(object, span).cloned();
        if result.is_none() {
            let stale = b.objects.get(&object).is_some_and(|owner| owner.span.contains(span)
                && (super::pandora_engine_address::maps().through(owner.span.start as usize, owner.span.end as usize) != owner.mapping
                    || b.current.get(&owner.span.start).is_some_and(|g| g.mapping != owner.mapping)));
            super::remap_meter::geometry_failure(stale);
        }
        result
    }?;
    #[cfg(not(feature = "diagnostics"))]
    let generation = b.find_owned(object, span).cloned()?;
    drop(b);
    buffer_window(generation, span, (0, true, 0))
}

fn buffer_window(generation: Arc<Generation>, span: Span, elements: (u32, bool, u32))
    -> Option<(Arc<Generation>, BufferWindow, u32)>
{
    let (stride, raw_flag, format) = elements;
    let raw = raw_flag || stride != 0;
    let element = if raw { 4 } else { crate::resource::element(format)?.0 };
    let offset = generation.allocation.offset + span.start - generation.span.start;
    let start = if raw { offset & !15 } else { offset };
    if !start.is_multiple_of(element) || !offset.is_multiple_of(element) {
        return None;
    }
    let bias = (offset - start) as u32;
    let window = BufferWindow {
        offset: start,
        count: u32::try_from((u64::from(bias) + span.bytes()).div_ceil(element)).ok()?,
        format: if raw { 39 } else { format },
        raw,
        unordered: false,
    };
    Some((generation, window, bias))
}

fn projection_slot(host: &Arc<HostHeap>, generation: &Generation, window: BufferWindow) -> Option<u32> {
    let mut views = generation.views.lock().unwrap_or_else(|e| e.into_inner());
    let key = (host.id(), window);
    if let Some(slot) = views.get(&key) {
        return Some(slot.index);
    }
    let index = host.dynamic(1)?;
    let slot = Slot { heap: host.clone(), index };
    if !host.make_buffer_window(index, generation.buffer(), window) {
        return None;
    }
    views.insert(key, slot);
    Some(index)
}

/// Project the bindings into a short, immutable record range. Leave the
/// title's tables alone. Other SRVs in the same table keep their existing
/// resolved indices, so the shaders and the host root signature stay valid.
pub(crate) fn project<'a>(
    list: &HostList,
    heaps: &[usize; 2],
    plans: impl Iterator<Item = Option<&'a [(u8, u32)]>>,
    root: impl Fn(u8) -> Option<u64>,
) -> Option<Records> {
    if !(active() && super::version() != 0 || crate::pandora_engine_dynamic::enabled()) || !crate::pandora_gpu_desc::active() {
        return None;
    }
    let mut starts = BTreeMap::<u8, (u64, u32)>::new();
    let mut bindings = Vec::new();
    for plan in plans {
        for &(slot, offset) in plan? {
            let at = root(slot)?;
            let extent = offset.checked_add(32)?;
            starts.entry(slot).and_modify(|(_, bytes)| *bytes = (*bytes).max(extent))
                .or_insert((at, extent));
            bindings.push((slot, offset));
        }
    }
    if bindings.is_empty() {
        return None;
    }
    let host = crate::pandora_gpu_desc::bindless_host()?;
    let heap = heaps.iter().filter(|&&h| h != 0)
        .map(|&h| crate::descriptor::heap(h as crate::object::This))
        .find(|h| !h.samplers() && h.host().is_some_and(|h| h.id() == host.id()))?;
    let mut roots = Vec::new();
    let mut source_tables = Vec::new();
    let mut snapshot = Vec::new();
    for (slot, (at, bytes)) in starts {
        let end = at.checked_add(u64::from(bytes))?;
        if !at.is_multiple_of(32) || heap.index(at).is_none() || heap.index(end - 32).is_none() {
            return None;
        }
        let here = snapshot.len();
        let end = here.checked_add(bytes as usize)?;
        if end > victory_shader::emit::DESCRIPTOR_MEMORY_BYTES as usize {
            return None;
        }
        snapshot.resize(end, 0);
        if !crate::host::read_into(at as *const u8, &mut snapshot[here..]) {
            return None;
        }
        roots.push((slot, here as u32));
        if crate::pandora_engine_dynamic::enabled() {
            source_tables.push((slot, at, bytes));
        }
    }
    bindings.sort_unstable();
    bindings.dedup();
    let mut held = Vec::new();
    let mut dynamic = false;
    for &(slot, offset) in &bindings {
        let base = roots.iter().find(|&&(s, _)| s == slot)?.1;
        let at = (base + offset) as usize;
        let mut words = [0; 3];
        for (i, word) in words.iter_mut().enumerate() {
            let start = at + i * 4;
            *word = u32::from_le_bytes(snapshot[start..start + 4].try_into().ok()?);
        }
        if words[0] != crate::descriptor::VIEW_TAG {
            continue;
        }
        let old_index = u32::from_le_bytes(snapshot[at + 12..at + 16].try_into().ok()?);
        if crate::pandora_gpu_desc::is_geometry_record(old_index) {
            continue;
        }
        if crate::pandora_engine_dynamic::enabled()
            && let Some((address, bytes)) = crate::descriptor::with_view_at(words[1], words[2], |view| {
                if let View::Constant(address, bytes) = *view { Some((address, bytes)) } else { None }
            }).flatten()
            && let Some((index, bias)) = crate::pandora_engine_dynamic::record(list, &host, address, bytes)
        {
            snapshot[at + 12..at + 16].copy_from_slice(&index.to_le_bytes());
            snapshot[at + 16..at + 20].copy_from_slice(&bias.to_le_bytes());
            dynamic = true;
            continue;
        }
        // Check an object-backed view's address while its descriptor
        // generation lock still excludes resource destruction.
        let Some((original, bytes, elements)) = crate::descriptor::with_view_at(words[1], words[2], |view| {
            if !matches!(view, View::Placed(false, ..) | View::Shader(..)) {
                return None;
            }
            let (at, bytes) = crate::descriptor::host::buffer_range(view)?;
            Some((at, bytes, crate::descriptor::host::view_elements(view)?))
        }).flatten() else { continue };
        let Some((generation, window, bias)) = resolve_buffer(original, bytes, elements) else {
            #[cfg(feature = "diagnostics")]
            super::meter::srv_fallback(bytes);
            continue;
        };
        let Some(index) = projection_slot(&host, &generation, window) else {
            #[cfg(feature = "diagnostics")]
            super::meter::srv_fallback(bytes);
            continue;
        };
        snapshot[at + 12..at + 16].copy_from_slice(&index.to_le_bytes());
        snapshot[at + 16..at + 20].copy_from_slice(&bias.to_le_bytes());
        held.push((generation, original, bytes));
    }
    if held.is_empty() && !dynamic {
        return crate::pandora_engine_dynamic::tables(list, &source_tables, &bindings);
    }
    let (gpu, data) = list.scratch(snapshot.len() as u64)?;
    // SAFETY: this recording owns the mapped scratch extent.
    unsafe { std::ptr::copy_nonoverlapping(snapshot.as_ptr(), data, snapshot.len()) };
    for (generation, _original, _bytes) in held {
        #[cfg(feature = "diagnostics")]
        if let Some(span) = Span::new(_original, _bytes).map(canonical) {
            super::meter::compare(list, &generation, span, _original);
        }
        list.keep_geometry(generation);
    }
    Some(Records { gpu, roots })
}
