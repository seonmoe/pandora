//! [`RecipeBindingSource`]: R1's binding source for the console engine's recipe tables.
//!
//! The engine's bank setters write a member pointer into a bank cell (S `ctx+0x40`, U
//! `ctx+0x39C0`, C `ctx+0x5540`; cell `id >> 2`) and mark lane `id & 3` dirty (pending bits
//! `1 << lane` S, `0x10 << lane` U, `0x1000 << lane` C; UAV setter `+0x5161C50`). At the draw
//! prep the transient writers (`+0x4D9EFD0`, `+0x4EEC8E0`) walk each dirty lane's recipe: three
//! groups of 32-bit entries from `+0x18` (counts at `+0x0B` S, `+0x0D` U, `+0x0F` C), each
//! copying the 32-byte record of member `entry & 0x7FF` (S/U record pointer at member `+0x18`,
//! C at `+0x38`) to table byte `(entry >> 11) & 0x7FE0`, or a null template for an absent member
//! (S/U template `(entry >> 12) & 3`, 4 when bit 15 is set; C one template).
//!
//! Here a bank cell holds what the member's record IS in the native heap: its identity slot
//! (`(record - view heap base) / 32`, the adaptor computes it at the setter). Materializing a
//! lane copies those identity slots into an immutable arena table ([`NativeHeap::make_table`]);
//! the root argument is the table's base (descriptor table handle, or user data word
//! `32 * base` for translated shaders, which read tables as user data byte offsets).

use super::heap::{AccessKind, SlotAccess, Source, TableAlloc};
use super::{MAX_TABLE_AGE, NativeHeap, NullKind, SideTable};
use crate::pandora_native_adapt::roots::ProgramRoots;
use crate::pandora_native_rec::{Access, BindPoint, BindingSnapshot, BindingSource, RootArg, RootConstants, RootLayout, RootParam};
use std::collections::HashMap;
use std::hash::{Hash, Hasher};
use std::sync::Arc;
use windows::Win32::Graphics::Direct3D12::*;

/// Bank cells per class (`entry & 0x7FF`).
pub const BANK_CELLS: usize = 0x800;

/// The engine's three binding classes (banks).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Class {
    /// Shader resource views (`ctx+0x40`).
    S = 0,
    /// Unordered access views (`ctx+0x39C0`).
    U = 1,
    /// Constant buffer views (`ctx+0x5540`).
    C = 2,
}

/// One decoded recipe entry.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct RecipeEntry {
    pub class: Class,
    /// Bank cell (`entry & 0x7FF`).
    pub cell: u16,
    /// Table entry (`((entry >> 11) & 0x7FE0) / 32`).
    pub entry: u16,
    /// Null template for an absent member (`(entry >> 12) & 3`, 4 with bit 15; C: 0).
    pub null: u8,
}

impl RecipeEntry {
    pub fn decode(class: Class, word: u32) -> Self {
        let null = if class == Class::C {
            0
        } else if word & 0x8000 != 0 {
            4
        } else {
            ((word >> 12) & 3) as u8
        };
        Self { class, cell: (word & 0x7FF) as u16, entry: (((word >> 11) & 0x7FE0) / 32) as u16, null }
    }
}

/// A program lane's recipe.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Recipe {
    /// First qword (the engine's equality test for recipes).
    pub id: u64,
    /// Table slots (`u16` at `+0x08`).
    pub slots: u16,
    pub entries: Vec<RecipeEntry>,
}

impl Recipe {
    /// Bytes before the entries.
    pub const HEADER: usize = 0x18;

    /// Total bytes of the recipe whose first [`Recipe::HEADER`] bytes are `header`.
    pub fn byte_len(header: &[u8]) -> Option<usize> {
        (header.len() >= Self::HEADER)
            .then(|| Self::HEADER + 4 * (usize::from(header[0x0B]) + usize::from(header[0x0D]) + usize::from(header[0x0F])))
    }

    /// Decodes a recipe from the title's bytes.
    pub fn parse(bytes: &[u8]) -> Result<Arc<Self>, String> {
        let len = Self::byte_len(bytes).ok_or("recipe shorter than its header")?;
        if bytes.len() < len {
            return Err(format!("recipe of {len} bytes, {} given", bytes.len()));
        }
        let word = |i: usize| u32::from_le_bytes(bytes[Self::HEADER + 4 * i..Self::HEADER + 4 * i + 4].try_into().unwrap());
        let counts = [(Class::S, bytes[0x0B]), (Class::U, bytes[0x0D]), (Class::C, bytes[0x0F])];
        let mut entries = Vec::new();
        let mut i = 0;
        for (class, n) in counts {
            for _ in 0..n {
                entries.push(RecipeEntry::decode(class, word(i)));
                i += 1;
            }
        }
        Ok(Arc::new(Self {
            id: u64::from_le_bytes(bytes[0..8].try_into().unwrap()),
            slots: u16::from_le_bytes([bytes[8], bytes[9]]),
            entries,
        }))
    }

    /// A recipe from entry words per class (tests, synthetic layouts).
    pub fn from_words(id: u64, slots: u16, s: &[u32], u: &[u32], c: &[u32]) -> Arc<Self> {
        let entries = s
            .iter()
            .map(|w| RecipeEntry::decode(Class::S, *w))
            .chain(u.iter().map(|w| RecipeEntry::decode(Class::U, *w)))
            .chain(c.iter().map(|w| RecipeEntry::decode(Class::C, *w)))
            .collect();
        Arc::new(Self { id, slots, entries })
    }

    /// Slots the table needs: the recipe's count, or more when an entry lies past it.
    pub fn table_len(&self) -> u32 {
        self.entries.iter().map(|e| u32::from(e.entry) + 1).max().unwrap_or(0).max(u32::from(self.slots))
    }

    fn hash(&self) -> u64 {
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.hash_into(&mut h);
        h.finish()
    }

    fn hash_into(&self, h: &mut impl Hasher) {
        (self.id, self.slots, &self.entries).hash(h);
    }
}

/// Where a lane's table base goes on the host.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum LaneRoot {
    /// A descriptor table root parameter: the table's GPU handle.
    Table { param: u32 },
    /// A user data word of a root constants parameter: `32 * base` (translated shaders read a
    /// table root as a byte offset into the heap, slot = offset / 32).
    UserData { param: u32, word: u32 },
}

/// The binding layout of one program (compute program record or graphics record): its four
/// recipes, where each lane's table goes, and which root SRVs receive side tables.
#[derive(Clone, Debug)]
pub struct ProgramLayout {
    /// Program identity / generation.
    pub key: u64,
    pub recipes: [Option<Arc<Recipe>>; 4],
    pub lanes: [Option<LaneRoot>; 4],
    /// Root SRV parameters that receive side tables.
    pub side: Vec<(u32, SideTable)>,
}

impl ProgramLayout {
    /// From the engine's root bytes (compute `+0x108..`, graphics `+0x50..`): every lane with a
    /// root number is a descriptor table root at that number (host root signature mirrors the
    /// console one).
    pub fn from_roots(key: u64, recipes: [Option<Arc<Recipe>>; 4], roots: &ProgramRoots, side: Vec<(u32, SideTable)>) -> Self {
        let lanes = std::array::from_fn(|l| (roots.tables[l] != 0xFF).then(|| LaneRoot::Table { param: u32::from(roots.tables[l]) }));
        Self { key, recipes, lanes, side }
    }
}

/// The lanes a program change dirties (`+0x5161CF0`): all four when either program is absent,
/// else each lane whose recipe (first qword; absent on either side counts as changed) or root
/// differs. The engine also sets the table rebind bit (16 graphics / 17 compute).
pub fn lanes_changed(old: Option<&ProgramLayout>, new: Option<&ProgramLayout>) -> u8 {
    let (Some(old), Some(new)) = (old, new) else { return 0xF };
    (0..4)
        .filter(|&l| {
            let same = matches!((&old.recipes[l], &new.recipes[l]), (Some(a), Some(b)) if a.id == b.id) && old.lanes[l] == new.lanes[l];
            !same
        })
        .fold(0, |m, l| m | 1 << l)
}

/// One materialized lane: an immutable table in the arena and what it reaches.
pub struct LaneTable {
    /// Content key (recipe, sources, slot generations).
    pub key: u64,
    pub table: TableAlloc,
    pub accesses: Vec<SlotAccess>,
    recipe: u64,
}

#[derive(Clone, Copy, Default, Debug)]
pub struct SourceStats {
    pub snapshots: u64,
    /// Lane tables made, found in the cache, and kept from the previous snapshot (clean lanes).
    pub tables_made: u64,
    pub cache_hits: u64,
    pub kept: u64,
    /// Cached tables copied again because their chunk got old.
    pub aged: u64,
    /// The arena could not hold a table (no snapshot returned).
    pub exhausted: u64,
    /// Program layout and host root layout disagree (no snapshot returned).
    pub bad_layout: u64,
    pub setter_changes: u64,
    pub setter_elided: u64,
}

struct Snapshot {
    key: u64,
    layout_key: u64,
    args: Vec<RootArg>,
    constants: Vec<RootConstants>,
    accesses: Vec<Access>,
    _tables: Vec<Arc<LaneTable>>,
}

impl BindingSnapshot for Snapshot {
    fn key(&self) -> u64 {
        self.key
    }
    fn layout_key(&self) -> u64 {
        self.layout_key
    }
    fn root_args(&self) -> &[RootArg] {
        &self.args
    }
    fn root_constants(&self) -> &[RootConstants] {
        &self.constants
    }
    fn accesses(&self) -> &[Access] {
        &self.accesses
    }
}

/// The per-context binding state over a [`NativeHeap`] (one per engine context / recorder).
pub struct RecipeBindingSource {
    heap: Arc<NativeHeap>,
    banks: [Vec<Option<(u32, u32)>>; 3],
    programs: [Option<Arc<ProgramLayout>>; 2],
    bound: [[Option<Arc<LaneTable>>; 4]; 2],
    cache: HashMap<u64, Arc<LaneTable>>,
    cache_limit: usize,
    stats: SourceStats,
}

impl RecipeBindingSource {
    pub fn new(heap: Arc<NativeHeap>) -> Self {
        Self {
            heap,
            banks: std::array::from_fn(|_| vec![None; BANK_CELLS]),
            programs: [None, None],
            bound: Default::default(),
            cache: HashMap::new(),
            cache_limit: 4096,
            stats: SourceStats::default(),
        }
    }

    pub fn heap(&self) -> &Arc<NativeHeap> {
        &self.heap
    }

    pub fn stats(&self) -> SourceStats {
        self.stats
    }

    /// An engine bank setter: `id` as the engine passes it (cell `id >> 2`, lane `id & 3`; id 0
    /// is ignored as `+0x5161C50` does), `slot` the identity slot of the member's record (`None`:
    /// no member, the recipe's null template). Returns the lanes to mark dirty (bit per lane;
    /// `Recorder::mark_lanes` on both points), 0 if the slot and its publication
    /// generation stayed the same.
    pub fn set(&mut self, class: Class, id: u16, slot: Option<u32>) -> u8 {
        let cell = usize::from(id >> 2);
        if id == 0 || cell >= BANK_CELLS {
            return 0;
        }
        let binding = slot.map(|slot| (slot, self.heap.generation(slot)));
        let bank = &mut self.banks[class as usize];
        if bank[cell] == binding {
            self.stats.setter_elided += 1;
            return 0;
        }
        bank[cell] = binding;
        self.stats.setter_changes += 1;
        1 << (id & 3)
    }

    /// Drops cached tables too old to be reused ([`MAX_TABLE_AGE`]); the adaptor calls it once
    /// per frame so stale tables release their chunks and the backings they reach. Returns how
    /// many were dropped.
    pub fn trim(&mut self) -> usize {
        let frame = self.heap.frame();
        let before = self.cache.len();
        self.cache.retain(|_, t| frame.saturating_sub(t.table.frame) < MAX_TABLE_AGE);
        before - self.cache.len()
    }

    pub fn cell(&self, class: Class, cell: u16) -> Option<u32> {
        self.banks[class as usize].get(usize::from(cell)).copied().flatten().map(|(slot, _)| slot)
    }

    /// The program of `point` changed (or was cleared): returns the lanes it dirties.
    pub fn set_program(&mut self, point: BindPoint, program: Option<Arc<ProgramLayout>>) -> u8 {
        let p = point as usize;
        let lanes = lanes_changed(self.programs[p].as_deref(), program.as_deref());
        if self.programs[p].as_ref().map(|a| a.key) != program.as_ref().map(|b| b.key) || lanes != 0 {
            self.programs[p] = program;
        }
        lanes
    }

    fn sources(&self, recipe: &Recipe) -> Vec<(u32, Source)> {
        recipe
            .entries
            .iter()
            .map(|e| {
                let source = match self.banks[e.class as usize][usize::from(e.cell)] {
                    Some((slot, _)) => Source::Slot(slot),
                    None => Source::Null(template_kind(&self.heap, e.class, e.null)),
                };
                (u32::from(e.entry), source)
            })
            .collect()
    }

    /// The table of `recipe` under the current banks: from the cache when one with the same
    /// content is young enough, else a new one.
    fn lane_table(&mut self, recipe: &Recipe) -> Option<Arc<LaneTable>> {
        let sources = self.sources(recipe);
        let seed = recipe.hash();
        let len = recipe.table_len().max(1);
        let key = self.heap.table_key(seed, len, &sources);
        let frame = self.heap.frame();
        if let Some(t) = self.cache.get(&key) {
            if frame.saturating_sub(t.table.frame) < MAX_TABLE_AGE {
                self.stats.cache_hits += 1;
                return Some(t.clone());
            }
            self.stats.aged += 1;
        }
        let Some((table, key, accesses)) = self.heap.make_table(seed, len, &sources) else {
            self.stats.exhausted += 1;
            return None;
        };
        self.stats.tables_made += 1;
        let lane = Arc::new(LaneTable { key, table, accesses, recipe: seed });
        if self.cache.len() >= self.cache_limit {
            self.cache.retain(|_, t| frame.saturating_sub(t.table.frame) < MAX_TABLE_AGE);
            if self.cache.len() >= self.cache_limit {
                self.cache.clear();
            }
        }
        self.cache.insert(key, lane.clone());
        Some(lane)
    }
}

fn access_state(point: BindPoint, kind: AccessKind) -> (D3D12_RESOURCE_STATES, bool) {
    match kind {
        AccessKind::Srv if point == BindPoint::Graphics => {
            (D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE | D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false)
        }
        AccessKind::Srv => (D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, false),
        AccessKind::Uav => (D3D12_RESOURCE_STATE_UNORDERED_ACCESS, true),
        AccessKind::Cbv => (D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER, false),
    }
}

impl BindingSource for RecipeBindingSource {
    fn materialize(&mut self, point: BindPoint, layout: &RootLayout, lanes: u8) -> Option<Arc<dyn BindingSnapshot>> {
        let p = point as usize;
        let program = self.programs[p].clone()?;
        let mut args = vec![RootArg::Unbound; layout.params.len()];
        let mut constants = Vec::new();
        let mut tables = Vec::new();
        let mut h = std::collections::hash_map::DefaultHasher::new();
        layout.key.hash(&mut h);
        program.key.hash(&mut h);
        for lane in 0..4 {
            let (Some(recipe), Some(root)) = (program.recipes[lane].as_ref(), program.lanes[lane]) else {
                self.bound[p][lane] = None;
                continue;
            };
            let kept = self.bound[p][lane].as_ref().filter(|t| lanes & (1 << lane) == 0 && t.recipe == recipe.hash()).cloned();
            let table = match kept {
                Some(t) => {
                    self.stats.kept += 1;
                    t
                }
                None => self.lane_table(recipe)?,
            };
            let base = table.table.first;
            match root {
                LaneRoot::Table { param } if layout.params.get(param as usize) == Some(&RootParam::Table) => {
                    args[param as usize] = RootArg::Table(table.table.gpu_handle());
                }
                LaneRoot::UserData { param, word } if matches!(layout.params.get(param as usize), Some(RootParam::Constants { words }) if word < *words) => {
                    constants.push(RootConstants { param, offset: word, words: vec![32 * base] });
                }
                _ => {
                    self.stats.bad_layout += 1;
                    tracing::error!(?point, lane, ?root, layout = layout.key, "native heap: a lane root the host root layout does not have");
                    return None;
                }
            }
            (lane, table.key, base).hash(&mut h);
            self.bound[p][lane] = Some(table.clone());
            tables.push(table);
        }
        for &(param, side) in &program.side {
            if layout.params.get(param as usize) != Some(&RootParam::Srv) {
                self.stats.bad_layout += 1;
                tracing::error!(?point, param, ?side, layout = layout.key, "native heap: a side table root that is no root SRV");
                return None;
            }
            args[param as usize] = RootArg::Srv(self.heap.side_va(side));
            (param, side).hash(&mut h);
        }
        if tables.is_empty() && program.side.is_empty() {
            return None;
        }
        let mut accesses: Vec<Access> = Vec::new();
        for a in tables.iter().flat_map(|t| &t.accesses) {
            let (state, write) = access_state(point, a.kind);
            match accesses.iter_mut().find(|b| b.resource.id == a.resource.id && b.subs == a.subs) {
                Some(b) if write || b.write => {
                    b.state = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
                    b.write = true;
                }
                Some(b) => b.state |= state,
                None => accesses.push(Access { resource: a.resource.clone(), subs: a.subs, state, write }),
            }
        }
        self.stats.snapshots += 1;
        Some(Arc::new(Snapshot { key: h.finish(), layout_key: layout.key, args, constants, accesses, _tables: tables }))
    }
}

/// A [`RecipeBindingSource`] shared by the recorder that owns it as its binding source and the
/// context's setter hooks (same thread in the title; the lock is uncontended).
#[derive(Clone)]
pub struct SharedSource(pub Arc<std::sync::Mutex<RecipeBindingSource>>);

impl SharedSource {
    pub fn new(source: RecipeBindingSource) -> Self {
        Self(Arc::new(std::sync::Mutex::new(source)))
    }

    pub fn lock(&self) -> std::sync::MutexGuard<'_, RecipeBindingSource> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl BindingSource for SharedSource {
    fn materialize(&mut self, point: BindPoint, layout: &RootLayout, lanes: u8) -> Option<Arc<dyn BindingSnapshot>> {
        self.lock().materialize(point, layout, lanes)
    }
}

/// The null kinds a recipe entry of `class` with template `null` stands for (diagnostics).
pub fn template_kind(heap: &NativeHeap, class: Class, null: u8) -> NullKind {
    let t = heap.templates();
    match class {
        Class::S => t.srv[usize::from(null.min(4))],
        Class::U => t.uav[usize::from(null.min(4))],
        Class::C => t.cbv,
    }
}
