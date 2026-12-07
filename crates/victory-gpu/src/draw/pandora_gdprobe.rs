//! Bounded descriptor and page-pool diagnostics for selected shader hashes.
//! The GPU copy is from the actual descriptor's reserved buffer, after the
//! submission prelude has published its tiles. Compare it with RAM sampled
//! at submission and use the retirement sample to detect intervening writes.

use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use super::{HostList, HostPipeline, Root, RootType, State, View};

const TILE: u64 = 64 << 10;
const MAX_TILES: u64 = 32;

/// A persistent descriptor to follow across its verified writer hooks.
pub(crate) fn watched_record() -> Option<u64> {
    static OFFSET: OnceLock<Option<u64>> = OnceLock::new();
    let offset = (*OFFSET.get_or_init(|| {
        std::env::var("VICTORY_GD_WATCH_OFFSET").ok()?.trim().parse::<u64>().ok()
    }))?;
    let (base, bytes) = crate::pandora_shared_native::span()?;
    (offset.checked_add(32)? <= bytes as u64).then(|| base as u64 + offset)
}

pub(crate) fn record_write(source: &str, address: u64, bytes: u64) {
    if let Some(record) = watched_record()
        && address < record + 32 && record < address.saturating_add(bytes)
    {
        tracing::info!(source, frame = crate::frame::current(), record = format_args!("{record:#x}"),
            address = format_args!("{address:#x}"), bytes, "GD probe descriptor writer");
    }
}

fn filters() -> &'static [String] {
    static FILTERS: OnceLock<Vec<String>> = OnceLock::new();
    FILTERS.get_or_init(|| {
        std::env::var("VICTORY_GD_PROBE").unwrap_or_default().split(',')
            .map(|part| part.trim().to_ascii_lowercase())
            .filter(|part| (8..=16).contains(&part.len()) && part.bytes().all(|b| b.is_ascii_hexdigit()))
            .collect()
    })
}

pub(super) fn bound(state: &State, list: &HostList, pipeline: &HostPipeline, compute: bool, projected: bool) {
    let filters = filters();
    if filters.is_empty() {
        return;
    }
    static SEEN: Mutex<Option<HashMap<String, u64>>> = Mutex::new(None);
    let frame = crate::frame::current();
    if frame < 100 {
        return;
    }
    for stage in &pipeline.stages {
        let hash = &stage.shader.hash;
        if !filters.iter().any(|prefix| hash.starts_with(prefix)) {
            continue;
        }
        {
            let mut seen = SEEN.lock().unwrap_or_else(|e| e.into_inner());
            let last = seen.get_or_insert_with(HashMap::new).entry(hash.clone()).or_default();
            if frame < *last + 120 && *last != 0 {
                continue;
            }
            *last = frame;
        }
        let translated = stage.translated();
        for used in &translated.used {
            let root = state.roots_ref(compute).get(usize::from(used.slot));
            let slot = used.slot;
            let dwords = used.table_offset_dwords;
            let kind = used.kind;
            let (RootType::Table, Some(&Root::Table(table))) = (used.root, root) else {
                if matches!(root, Some(Root::View(_))) {
                    tracing::info!(hash, frame, slot, ?kind, "GD probe root view");
                }
                continue;
            };
            let record = (table + u64::from(dwords) * 4) & !31;
            let Some(heap) = state.heap_of(record).filter(|heap| !heap.samplers()) else {
                continue;
            };
            let gpu_descriptors = crate::pandora_gpu_desc::active();
            let mut record_at_bind = [0; 32];
            if !crate::host::read_into(record as *const u8, &mut record_at_bind) {
                continue;
            }
            if gpu_descriptors && !projected
                && let Some((buffer, offset)) = crate::pandora_gpu_desc::probe_record(heap.start, record)
            {
                list.defer_gd_check(Check { hash: hash.clone(), frame, slot, dwords, address: record, len: 32,
                    buffer, offset, source: Source::Record(record_at_bind) });
            }
            let word = |i| u32::from_le_bytes(record_at_bind[i..][..4].try_into().expect("record word"));
            let backing = (gpu_descriptors && word(0) == crate::descriptor::VIEW_TAG).then(|| (word(12), word(16)));
            let Some(view) = crate::descriptor::view(record) else { continue };
            let range = match view {
                View::Constant(at, bytes) if at != 0 && bytes != 0 => Some((at, u64::from(bytes))),
                _ => crate::descriptor::host::buffer_range(&view),
            };
            let host = backing.and_then(|(index, bias)| crate::pandora_gpu_desc::probe_window(index, bias));
            let host_window = host.is_some();
            let host = host.or_else(|| {
                if gpu_descriptors && (backing.is_none() || kind != victory_shader::ResourceType::Srv) {
                    return None;
                }
                let (shadow, address, _) = crate::descriptor::host::buffer_copy(&view)?;
                if let Some((index, _)) = backing {
                    let heap = crate::pandora_gpu_desc::bindless_host()?;
                    if heap.shows(index, &shadow.buffer) != Some(true) {
                        return None;
                    }
                } else if !shadow.pool_window() {
                    return None;
                }
                Some((shadow.buffer.clone(), shadow.offset(address)))
            });
            let window = host.as_ref().and_then(|(buffer, _)| crate::pandora_pagebuf::probe_window_id(buffer));
            let resolved_buffer = host.is_some();
            let texture = if range.is_none() && !matches!(view, View::Constant(..) | View::Sampler(_) | View::ConsoleSampler(_)) {
                backing.and_then(|(index, _)| crate::pandora_gpu_desc::bindless_host().map(|heap| {
                    (heap.shows_stand_in(index), heap.shown(index).is_some())
                }))
            } else {
                None
            };
            tracing::info!(hash, frame, slot, dwords, ?kind, gpu_descriptors, projected, host_window, resolved_buffer,
                ?backing, ?window, ?range, ?texture, ?view, "GD probe view");
            if let (Some((address, len)), Some((buffer, offset))) = (range, host)
                && len != 0 && (!gpu_descriptors || !projected)
            {
                let source = if let Some(window) = window {
                    Source::Window(window)
                } else if kind != victory_shader::ResourceType::Uav && shared(&buffer, address, len, offset) {
                    Source::Shared
                } else if !host_window && kind == victory_shader::ResourceType::Srv {
                    Source::Shadow
                } else {
                    continue;
                };
                list.defer_gd_check(Check { hash: hash.clone(), frame, slot, dwords, address, len, buffer, offset, source });
            }
        }
    }
}

fn shared(buffer: &ID3D12Resource, address: u64, len: u64, offset: u64) -> bool {
    crate::pandora_unified::find(address, len)
        .is_some_and(|s| s.offset(address) == offset && s.buffer.as_raw() == buffer.as_raw())
}

enum Source {
    Window(u64),
    Shared,
    Shadow,
    Record([u8; 32]),
}

impl Source {
    fn name(&self) -> &'static str {
        match self {
            Self::Window(_) => "page pool",
            Self::Shared => "shared buffer",
            Self::Shadow => "standalone shadow",
            Self::Record(_) => "descriptor record",
        }
    }
}

pub(crate) struct Check {
    hash: String,
    frame: u64,
    slot: u8,
    dwords: u32,
    address: u64,
    len: u64,
    buffer: ID3D12Resource,
    offset: u64,
    source: Source,
}

struct Tile {
    address: u64,
    offset: u64,
    ram: Vec<u8>,
    page: Option<crate::pandora_pagetiles::Page>,
    generation: Option<(bool, u64)>,
    source: Option<&'static std::panic::Location<'static>>,
    mapped: Option<(u64, u64, u64)>,
    required: bool,
}

pub(crate) struct Snapshot {
    check: Check,
    tiles: Vec<Tile>,
    back: Option<ID3D12Resource>,
    total_tiles: u64,
}

impl Check {
    pub(crate) fn snapshot(self) -> Option<Snapshot> {
        let total_tiles = (self.address % TILE + self.len).div_ceil(TILE);
        let count = total_tiles.min(if matches!(self.source, Source::Window(_)) { MAX_TILES } else { 2 });
        let mut tiles = Vec::new();
        for i in 0..count {
            let tile = i * (total_tiles - 1) / (count - 1).max(1);
            let start = (tile * TILE).saturating_sub(self.address % TILE);
            let address = self.address + start;
            let bytes = (TILE - address % TILE).min(self.len - start) as usize;
            let (page, generation, source, mapped, required) = if let Source::Window(window) = self.source {
                let core = crate::pandora_pagetiles::core();
                let page = crate::pandora_pagetiles::resolve(address / TILE * TILE);
                (page, page.and_then(|p| core.note_of(p)), page.and_then(|p| core.probe_source(p)),
                    core.probe_linear(window, address), core.linear_required(window, address))
            } else {
                (None, None, None, None, false)
            };
            let mut ram = vec![0; bytes];
            if crate::host::read_into(address as *const u8, &mut ram) {
                tiles.push(Tile { address, offset: self.offset + start, ram, page, generation, source, mapped, required });
            }
        }
        if tiles.is_empty() {
            tracing::info!(hash = self.hash, frame = self.frame, slot = self.slot, dwords = self.dwords, total_tiles, "GD probe no readable RAM");
            return None;
        }
        Some(Snapshot { check: self, tiles, back: None, total_tiles })
    }
}

impl Snapshot {
    pub(crate) fn record(&mut self, device: &ID3D12Device, list: &ID3D12GraphicsCommandList) {
        let source = &self.check.buffer;
        // SAFETY: the snapshot retains the exact buffer used by the binding.
        let width = unsafe { source.GetDesc() }.Width;
        if self.tiles.iter().any(|tile| tile.offset.saturating_add(tile.ram.len() as u64) > width) {
            return;
        }
        self.back = crate::pandora_pagetiles::readback(device, self.tiles.iter().map(|tile| tile.ram.len() as u64).sum());
        let Some(back) = &self.back else { return };
        use crate::host::transition;
        let reserved = matches!(self.check.source, Source::Window(_));
        // SAFETY: the ranges were checked above. The open prelude follows
        // pool copies, and the other buffers are in COMMON or GENERIC_READ.
        unsafe {
            if reserved {
                crate::barstat::rb(list, &[transition(source, D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_SOURCE)]);
            }
            let mut offset = 0;
            for tile in &self.tiles {
                let bytes = tile.ram.len() as u64;
                gpu_command!(list, Copy, CopyBufferRegion(back, offset, source, tile.offset, bytes));
                offset += bytes;
            }
            if reserved {
                crate::barstat::rb(list, &[transition(source, D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON)]);
            }
        }
    }

    pub(crate) fn complete(&self) {
        let Some(back) = &self.back else { return };
        let mut data = std::ptr::null_mut();
        // SAFETY: the prelude's fence retired and `back` holds the copied bytes.
        if unsafe { back.Map(0, None, Some(&mut data)) }.is_err() || data.is_null() {
            return;
        }
        let check = &self.check;
        let mut offset = 0;
        let mut same = 0;
        let mut changed = 0;
        let mut unmapped = 0;
        let mut differ = 0;
        let mut bind_differ = 0;
        for tile in &self.tiles {
            // SAFETY: every tile has its own slice inside the readback.
            let gpu = unsafe { std::slice::from_raw_parts(data.cast::<u8>().add(offset), tile.ram.len()) };
            offset += gpu.len();
            let mut now = vec![0; gpu.len()];
            let ram_changed = !crate::host::read_into(tile.address as *const u8, &mut now) || now != tile.ram;
            changed += usize::from(ram_changed);
            unmapped += usize::from(matches!(check.source, Source::Window(_)) && tile.mapped.is_none());
            if let Source::Record(expected) = &check.source {
                if gpu != expected {
                    bind_differ += 1;
                    let words = gpu.chunks_exact(4).zip(expected.chunks_exact(4)).enumerate()
                        .fold(0u8, |mask, (i, (card, bound))| mask | (u8::from(card != bound) << i));
                    tracing::info!(hash = check.hash, frame = check.frame, slot = check.slot, dwords = check.dwords,
                        address = format_args!("{:#x}", check.address), words = format_args!("{words:#04x}"),
                        "GD probe record changed after bind");
                }
            }
            if gpu == tile.ram {
                same += 1;
                continue;
            }
            differ += 1;
            if differ <= 3 {
                let bytes = gpu.iter().zip(&tile.ram).filter(|(card, cpu)| card != cpu).count();
                let zero = gpu.iter().all(|&b| b == 0);
                tracing::info!(hash = check.hash, frame = check.frame, slot = check.slot, dwords = check.dwords, route = check.source.name(),
                    address = format_args!("{:#x}", tile.address), bytes, zero, ram_changed, required = tile.required,
                    page = ?tile.page, generation = ?tile.generation, source = ?tile.source, mapped = ?tile.mapped, "GD probe tile differs");
            }
            if tile.mapped.is_some() && let Some(page) = tile.page {
                crate::pandora_pagebuf::catch_writes(page);
            }
        }
        // SAFETY: the readback was mapped above and has no live slices.
        unsafe { back.Unmap(0, None) };
        tracing::info!(hash = check.hash, frame = check.frame, slot = check.slot, dwords = check.dwords,
            address = format_args!("{:#x}", check.address), tiles = self.tiles.len(), total_tiles = self.total_tiles,
            route = check.source.name(), same, differ, changed, unmapped, bind_differ, "GD probe tile summary");
    }
}
