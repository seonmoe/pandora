//! Shadow comparison (diagnostics, `VICTORY_NATIVE_SHADOW=1` with the observer): the barriers
//! the engine's emitters receive and the engine's first-use records are fed into one R1
//! [`Recorder`] per engine context, recording into a [`NullSink`] (nothing reaches a GPU). Before
//! each engine barrier is applied, the engine's old state of every subresource it names is
//! compared with the state R1 tracked for it. If they differ, the null recorder adopts the
//! authoritative old state at that boundary, then applies the explicit transition. Both the
//! incoming discrepancy and the state after the import are counted. The corrected null-sink
//! stream measures state agreement at emitter boundaries.
//!
//! - A context's list epoch is the engine's `ctx+0x12194`: when it changes, the context's R1
//!   list is closed (its export and barrier counts are added up) and a new one begun, like the
//!   engine's first-use test (`+0x4DBCE00`: stored epoch != context epoch -> first use).
//! - A first-use record (`+0x4DBD700`, the engine's own "first use in this epoch, state resolved
//!   at submission") is R1's first use of the subresources: no barrier, the list expects that
//!   state at its start. A record for subresources R1 already tracks in the epoch is counted as
//!   `first_use_tracked`; state 28 (no access: the deactivation of resources aliasing an
//!   activated one) clears the recorder's legacy state for that range.
//! - The engine object is the identity (one [`TrackedResource`] per object and shape; every
//!   tracked resource names one placeholder D3D12 buffer, the sink never records anything).
//!
//! Root views: at each dispatch the compute program's root SRV / UAV addresses are looked up in
//! the legacy path's maps (title buffer objects, host copies), counted as hits or misses.

use super::states::{self, Code, Selector, code};
use crate::pandora_native_rec::{
    ClosedList, Recorder, ResourceId, Sink, State, Subs, TrackedResource, is_read,
};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, atomic::{AtomicBool, AtomicU64, Ordering}};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// A sink that records nothing and counts the barrier calls and elements R1 would make.
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct NullSink {
    pub barrier_calls: u32,
    pub barrier_elements: u32,
}

impl Sink for NullSink {
    type Closed = NullSink;

    fn barriers(&mut self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        self.barrier_calls += 1;
        self.barrier_elements += barriers.len() as u32;
    }
    fn set_heaps(&mut self, _: &[Option<ID3D12DescriptorHeap>]) {}
    fn set_pipeline(&mut self, _: &ID3D12PipelineState) {}
    fn set_root_signature(&mut self, _: crate::pandora_native_rec::BindPoint, _: &ID3D12RootSignature) {}
    fn set_root_table(&mut self, _: crate::pandora_native_rec::BindPoint, _: u32, _: u64) {}
    fn set_root_view(&mut self, _: crate::pandora_native_rec::BindPoint, _: u32, _: u8, _: u64) {}
    fn set_root_constants(&mut self, _: crate::pandora_native_rec::BindPoint, _: u32, _: u32, _: &[u32]) {}
    fn set_topology(&mut self, _: D3D_PRIMITIVE_TOPOLOGY) {}
    fn set_viewports(&mut self, _: &[D3D12_VIEWPORT]) {}
    fn set_scissors(&mut self, _: &[RECT]) {}
    fn set_blend_factor(&mut self, _: [f32; 4]) {}
    fn set_stencil_ref(&mut self, _: u32) {}
    fn set_depth_bounds(&mut self, _: f32, _: f32) {}
    fn set_render_targets(&mut self, _: &[D3D12_CPU_DESCRIPTOR_HANDLE], _: Option<D3D12_CPU_DESCRIPTOR_HANDLE>) {}
    fn set_vertex_buffers(&mut self, _: u32, _: &[D3D12_VERTEX_BUFFER_VIEW]) {}
    fn set_index_buffer(&mut self, _: Option<&D3D12_INDEX_BUFFER_VIEW>) {}
    fn draw(&mut self, _: u32, _: u32, _: u32, _: u32) {}
    fn draw_indexed(&mut self, _: u32, _: u32, _: u32, _: i32, _: u32) {}
    fn dispatch(&mut self, _: u32, _: u32, _: u32) {}
    fn dispatch_mesh(&mut self, _: u32, _: u32, _: u32) {}
    fn execute_indirect(&mut self, _: &ID3D12CommandSignature, _: u32, _: &ID3D12Resource, _: u64, _: Option<(&ID3D12Resource, u64)>) {}
    fn copy_buffer(&mut self, _: &ID3D12Resource, _: u64, _: &ID3D12Resource, _: u64, _: u64) {}
    fn copy_texture(&mut self, _: &D3D12_TEXTURE_COPY_LOCATION, _: [u32; 3], _: &D3D12_TEXTURE_COPY_LOCATION, _: Option<&D3D12_BOX>) {}
    fn copy_resource(&mut self, _: &ID3D12Resource, _: &ID3D12Resource) {}
    fn clear_rtv(&mut self, _: D3D12_CPU_DESCRIPTOR_HANDLE, _: [f32; 4], _: &[RECT]) {}
    fn clear_dsv(&mut self, _: D3D12_CPU_DESCRIPTOR_HANDLE, _: D3D12_CLEAR_FLAGS, _: f32, _: u8, _: &[RECT]) {}
    fn clear_uav(&mut self, _: D3D12_GPU_DESCRIPTOR_HANDLE, _: D3D12_CPU_DESCRIPTOR_HANDLE, _: &ID3D12Resource, _: [u32; 4], _: bool, _: &[RECT]) {}
    fn resolve(&mut self, _: &ID3D12Resource, _: u32, _: &ID3D12Resource, _: u32, _: DXGI_FORMAT) {}
    fn begin_query(&mut self, _: &ID3D12QueryHeap, _: D3D12_QUERY_TYPE, _: u32) {}
    fn end_query(&mut self, _: &ID3D12QueryHeap, _: D3D12_QUERY_TYPE, _: u32) {}
    fn resolve_query(&mut self, _: &ID3D12QueryHeap, _: D3D12_QUERY_TYPE, _: u32, _: u32, _: &ID3D12Resource, _: u64) {}
    fn finish(self) -> windows::core::Result<NullSink> {
        Ok(self)
    }
}

/// The subresource shape of an engine object (texture fields `+0x42` mips, `+0x3C` array size,
/// `+0x3E` dimension, two planes for the depth-stencil formats; a buffer is one subresource).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Shape {
    pub texture: bool,
    pub mips: u16,
    pub slices: u16,
    pub planes: u8,
}

impl Shape {
    pub const BUFFER: Self = Self { texture: false, mips: 1, slices: 1, planes: 1 };
}

/// Counters of the shadow comparison.
#[derive(Clone, Copy, Default, Debug, PartialEq, Eq)]
pub struct Counts {
    /// Emitter calls fed (state changes), UAV -> UAV barriers, other same-code calls.
    pub barriers: u64,
    pub uav: u64,
    pub same_code: u64,
    pub global_uav: u64,
    /// UAV-relevant globals folded into a batch that already covers UAV access.
    pub global_uav_covered: u64,
    pub global_uav_widened: u64,
    /// Raw requests: UAV on both sides, or UAV on only one side.
    pub global_uav_both: u64,
    pub global_uav_before: u64,
    pub global_uav_after: u64,
    /// Per compared subresource and plane: R1's state equals the engine's old state; both are
    /// read states and one contains the other; they differ; R1 has no state for it in the list
    /// (no first-use record seen in this epoch); the engine's old state is "no access" (28) or
    /// has no R1 mapping.
    pub cmp_match: u64,
    pub cmp_read_compatible: u64,
    pub cmp_mismatch: u64,
    pub cmp_untracked: u64,
    pub cmp_after_no_access: u64,
    pub cmp_old_unmapped: u64,
    /// The comparisons of buffers among the above (match, mismatch, untracked).
    pub buffer_match: u64,
    pub buffer_mismatch: u64,
    pub buffer_untracked: u64,
    /// Mismatches and untracked comparisons in contexts of mode 2 (graphics contexts whose
    /// transitions the engine also writes into another context's table, `+0x4DBE2F0`).
    pub mode2_mismatch: u64,
    pub mode2_untracked: u64,
    /// Old-state comparisons after reconciliation (mapped, state-changing calls only).
    pub reconciled_match: u64,
    pub reconciled_mismatch: u64,
    pub reconciled_untracked: u64,
    pub imported_old: u64,
    /// Emitter comparisons on the submit-time first-use replay lists.
    pub replay_match: u64,
    pub replay_mismatch: u64,
    pub replay_untracked: u64,
    /// A representable new state differed from what the recorder held after applying it.
    pub post_mismatch: u64,
    /// Full stored-word checks against the live table, before the emitter mutates it.
    pub table_match: u64,
    pub table_mismatch: u64,
    pub table_epoch_differs: u64,
    pub table_skipped: u64,
    /// State stores without an emitter (+0x4DA9C70), and the side list that supplies some of them.
    pub silent_stores: u64,
    pub silent_commit: u64,
    pub silent_unbound: u64,
    pub silent_changes: u64,
    pub side_records: u64,
    pub retired_objects: u64,
    /// Engine new states with no R1 mapping (not fed).
    pub new_unmapped: u64,
    pub deactivations: u64,
    /// First-use records: fed as R1's first use; for subresources R1 already tracked in the
    /// epoch; state 28 (alias deactivations, not fed); unmapped codes.
    pub first_use: u64,
    pub first_use_tracked: u64,
    pub first_use_no_access: u64,
    pub first_use_unmapped: u64,
    /// R1 lists closed (epoch changes) and what they would have recorded.
    pub lists: u64,
    pub r1_barrier_calls: u64,
    pub r1_barrier_elements: u64,
    pub r1_exported: u64,
    pub r1_first_use_uav: u64,
    pub r1_folded: u64,
    pub r1_cancelled: u64,
    pub objects: u64,
    pub shape_changed: u64,
    /// Root view addresses looked up at dispatches: a title buffer object holds it (and a host
    /// copy exists); no buffer object but a host copy; neither.
    pub root_views: u64,
    /// Dispatches whose program record was readable (with or without root views).
    pub root_dispatches: u64,
    pub root_hit_buffer: u64,
    pub root_hit_copy: u64,
    pub root_miss: u64,
    pub root_bad_program: u64,
}

struct Ctx {
    rec: Recorder<NullSink>,
    epoch: u32,
}

/// The comparison state (one per process in the game; tests make their own).
pub struct Shadow {
    placeholder: ID3D12Resource,
    objects: HashMap<u64, Arc<TrackedResource>>,
    contexts: HashMap<u64, Ctx>,
    columns: HashMap<u32, (u64, u32)>,
    pub counts: Counts,
    /// Mismatches by (context mode << 8 | buffer << 7 | engine old code, R1 legacy state bits).
    pub mismatches: HashMap<(u16, i32), u64>,
}

/// The selected subresources of `plane` (R1 tracks planes as separate subresources).
fn plane_subs(sel: Selector, shape: Shape, plane: u8) -> Subs {
    if !shape.texture {
        return Subs::All;
    }
    let two = shape.planes == 2;
    match sel.subs() {
        Subs::All if two => Subs::Range { mip: 0, mips: u16::MAX, slice: 0, slices: u16::MAX, plane, planes: 1 },
        Subs::Range { mip, mips, slice, slices, .. } if two => Subs::Range { mip, mips, slice, slices, plane, planes: 1 },
        s => s,
    }
}

fn plane_mask(sel: Selector, shape: Shape) -> u8 {
    if !shape.texture {
        1
    } else if sel.whole() {
        if shape.planes == 2 { 3 } else { 1 }
    } else {
        sel.plane_mask()
    }
}

impl Shadow {
    /// A shadow whose tracked resources all name `placeholder` (never recorded into a list).
    pub fn new(placeholder: ID3D12Resource) -> Self {
        Self {
            placeholder,
            objects: HashMap::new(),
            contexts: HashMap::new(),
            columns: HashMap::new(),
            counts: Counts::default(),
            mismatches: HashMap::new(),
        }
    }

    fn resource(&mut self, object: u64, shape: Shape) -> Arc<TrackedResource> {
        if let Some(r) = self.objects.get(&object)
            && r.mips == shape.mips.max(1)
            && r.slices == shape.slices.max(1)
            && r.planes == shape.planes.max(1)
        {
            return r.clone();
        }
        if self.objects.contains_key(&object) {
            self.counts.shape_changed += 1;
        }
        self.counts.objects += 1;
        let r = TrackedResource::texture(ResourceId::next(), 1, self.placeholder.clone(), shape.mips, shape.slices, shape.planes, false);
        self.objects.insert(object, r.clone());
        r
    }

    fn close(counts: &mut Counts, rec: &mut Recorder<NullSink>) {
        if let Ok(closed) = rec.close() {
            Self::add_closed(counts, &closed);
        }
    }

    fn add_closed(counts: &mut Counts, closed: &ClosedList<NullSink>) {
        counts.lists += 1;
        counts.r1_barrier_calls += u64::from(closed.list.barrier_calls);
        counts.r1_barrier_elements += u64::from(closed.list.barrier_elements);
        counts.r1_exported += closed.states.iter().filter(|s| s.tracked()).count() as u64;
        counts.r1_first_use_uav += u64::from(closed.stats.track.first_use_uav);
        counts.r1_folded += u64::from(closed.stats.track.folded);
        counts.r1_cancelled += u64::from(closed.stats.track.cancelled);
    }

    /// The recorder of `ctx` in list epoch `epoch` (a new epoch closes the previous list).
    fn ctx(&mut self, ctx: u64, epoch: u32) -> &mut Recorder<NullSink> {
        let counts = &mut self.counts;
        let c = self.contexts.entry(ctx).or_insert_with(|| {
            let mut rec = Recorder::new(ctx as u32, None);
            rec.begin(NullSink::default());
            Ctx { rec, epoch }
        });
        if c.epoch != epoch {
            Self::close(counts, &mut c.rec);
            c.rec.begin(NullSink::default());
            c.epoch = epoch;
        }
        &mut c.rec
    }

    /// Associate the state-table column with the recorder that owns this epoch.
    pub fn bind_column(&mut self, column: u32, ctx: u64, epoch: u32) {
        self.columns.insert(column, (ctx, epoch));
    }

    /// The nine-bit export ledger (+0x4DBE340) is replayed later by the submit owner.
    pub fn side_record(&mut self) {
        self.counts.side_records += 1;
    }

    pub fn table_sample(&mut self, sample: Option<[u64; 3]>) {
        if let Some([matched, mismatched, other_epoch]) = sample {
            self.counts.table_match += matched;
            self.counts.table_mismatch += mismatched;
            self.counts.table_epoch_differs += other_epoch;
        } else {
            self.counts.table_skipped += 1;
        }
    }

    /// A table-only state store, either an export into the submit owner's column or a
    /// local clear/update in a recording context. The store's epoch identifies its list.
    #[allow(clippy::too_many_arguments)]
    pub fn silent_store(&mut self, column: u32, epoch: u32, commit: Option<u64>, object: u64, shape: Shape, sel: Selector, word: u16) {
        self.counts.silent_stores += 1;
        self.counts.silent_commit += u64::from(commit.is_some());
        let ctx = commit.or_else(|| self.columns.get(&column).filter(|(_, ep)| *ep == epoch).map(|(ctx, _)| *ctx));
        let Some(ctx) = ctx else {
            self.counts.silent_unbound += 1;
            return;
        };
        let code = (word & 0x3F) as Code;
        let res = self.resource(object, shape);
        let mask = plane_mask(sel, shape);
        for plane in 0..shape.planes.max(1) {
            if mask & (1 << plane) == 0 {
                continue;
            }
            let state = states::legacy(code, plane);
            if state.is_none() && code != code::NO_ACCESS {
                continue;
            }
            let subs = plane_subs(sel, shape, plane);
            let rec = self.ctx(ctx, epoch);
            let mut changed = 0;
            subs.each(&res, |sub| changed += u64::from(rec.state_of(&res, sub) != state));
            if changed > 0 {
                rec.adopt_shadow_state(&res, subs, state);
                self.counts.silent_changes += changed;
            }
        }
    }

    pub fn retire(&mut self, object: u64) {
        self.counts.retired_objects += u64::from(self.objects.remove(&object).is_some());
    }

    /// One emitter call: `old` / `new` are the engine's stored states (`code | scope << 28`).
    #[allow(clippy::too_many_arguments)]
    pub fn barrier(&mut self, ctx: u64, epoch: u32, mode: u8, object: u64, shape: Shape, old: u32, new: u32, sel: Selector, replay: bool) {
        let (oc, nc) = ((old & 0x3F) as Code, (new & 0x3F) as Code);
        let res = self.resource(object, shape);
        let changes = oc != nc;
        if changes {
            self.counts.barriers += 1;
        } else if oc == code::UNORDERED_ACCESS {
            self.counts.uav += 1;
        } else {
            self.counts.same_code += 1;
        }
        let mask = plane_mask(sel, shape);
        let mut deactivated = false;
        for plane in 0..shape.planes.max(1) {
            if mask & (1 << plane) == 0 {
                continue;
            }
            let subs = plane_subs(sel, shape, plane);
            let p = if shape.texture { plane } else { 0 };
            let expect = states::legacy(oc, p);
            // Compare every selected subresource before applying the barrier.
            let mut seen = Vec::new();
            {
                let rec = self.ctx(ctx, epoch);
                subs.each(&res, |s| seen.push(rec.state_of(&res, s)));
            }
            let repair = seen.iter().any(|&r1| r1 != expect);
            for r1 in seen.into_iter().filter(|_| changes) {
                let buffer = !shape.texture;
                match (r1, expect) {
                    (_, None) if oc == code::NO_ACCESS => self.counts.cmp_after_no_access += 1,
                    (_, None) => self.counts.cmp_old_unmapped += 1,
                    (None, _) => {
                        self.counts.cmp_untracked += 1;
                        self.counts.buffer_untracked += u64::from(buffer);
                        self.counts.mode2_untracked += u64::from(mode == 2);
                        self.counts.replay_untracked += u64::from(replay);
                    }
                    (Some(a), Some(e)) if a == e => {
                        self.counts.cmp_match += 1;
                        self.counts.buffer_match += u64::from(buffer);
                        self.counts.replay_match += u64::from(replay);
                    }
                    (Some(a), Some(e)) if is_read(a) && is_read(e) && (a.0 & e.0 == e.0 || a.0 & e.0 == a.0) => {
                        self.counts.cmp_read_compatible += 1
                    }
                    (Some(a), Some(_)) => {
                        self.counts.cmp_mismatch += 1;
                        self.counts.buffer_mismatch += u64::from(buffer);
                        self.counts.mode2_mismatch += u64::from(mode == 2);
                        self.counts.replay_mismatch += u64::from(replay);
                        let key = u16::from(mode) << 8 | u16::from(buffer) << 7 | u16::from(oc);
                        *self.mismatches.entry((key, a.0)).or_default() += 1;
                    }
                }
            }
            if repair && (expect.is_some() || oc == code::NO_ACCESS) {
                self.ctx(ctx, epoch).adopt_shadow_state(&res, subs, expect);
                self.counts.imported_old += 1;
            }
            if changes && let Some(expect) = expect {
                let mut outcomes = [0; 3];
                let rec = self.ctx(ctx, epoch);
                subs.each(&res, |sub| match rec.state_of(&res, sub) {
                    Some(state) if state == expect => outcomes[0] += 1,
                    Some(_) => outcomes[1] += 1,
                    None => outcomes[2] += 1,
                });
                self.counts.reconciled_match += outcomes[0];
                self.counts.reconciled_mismatch += outcomes[1];
                self.counts.reconciled_untracked += outcomes[2];
            }
            if !changes {
                continue;
            }
            if nc == code::NO_ACCESS {
                if !deactivated {
                    deactivated = true;
                    self.counts.deactivations += 1;
                    self.ctx(ctx, epoch).aliasing_barrier(Some(&res), None);
                }
                self.ctx(ctx, epoch).adopt_shadow_state(&res, subs, None);
            } else if let Some(state) = states::legacy(nc, p) {
                let mut mismatch = 0;
                let rec = self.ctx(ctx, epoch);
                rec.shadow_transition(&res, subs, state);
                subs.each(&res, |sub| mismatch += u64::from(rec.state_of(&res, sub) != Some(state)));
                self.counts.post_mismatch += mismatch;
            } else {
                self.counts.new_unmapped += 1;
            }
        }
        if !changes && oc == code::UNORDERED_ACCESS {
            self.ctx(ctx, epoch).uav_barrier(Some(&res));
        }
    }

    /// One first-use record (`word`: the normalized state word the engine stores).
    pub fn first_use(&mut self, ctx: u64, epoch: u32, object: u64, shape: Shape, sel: Selector, word: u16) {
        let c = (word & 0x3F) as Code;
        let res = self.resource(object, shape);
        let mask = plane_mask(sel, shape);
        for plane in 0..shape.planes.max(1) {
            if mask & (1 << plane) == 0 {
                continue;
            }
            let subs = plane_subs(sel, shape, plane);
            if c == code::NO_ACCESS {
                self.ctx(ctx, epoch).adopt_shadow_state(&res, subs, None);
                self.counts.first_use_no_access += 1;
                continue;
            }
            let Some(state) = states::legacy(c, if shape.texture { plane } else { 0 }) else {
                self.counts.first_use_unmapped += 1;
                continue;
            };
            let rec = self.ctx(ctx, epoch);
            let mut tracked = false;
            subs.each(&res, |s| tracked |= rec.state_of(&res, s).is_some());
            rec.shadow_transition(&res, subs, state);
            if tracked {
                self.counts.first_use_tracked += 1;
            } else {
                self.counts.first_use += 1;
            }
        }
    }

    /// A global barrier with UAV access on either side.
    pub fn global_uav(&mut self, ctx: u64, epoch: u32, masks: [u32; 4], open: [u32; 4]) {
        self.counts.global_uav += 1;
        match (masks[2] & 0x10 != 0, masks[3] & 0x10 != 0) {
            (true, true) => self.counts.global_uav_both += 1,
            (true, false) => self.counts.global_uav_before += 1,
            (false, true) => self.counts.global_uav_after += 1,
            (false, false) => {}
        }
        if (open[2] | open[3]) & 0x10 == 0 {
            self.ctx(ctx, epoch).uav_barrier(None);
        } else if masks.into_iter().zip(open).all(|(m, o)| m & !o == 0) {
            self.counts.global_uav_covered += 1;
        } else {
            self.counts.global_uav_widened += 1;
        }
    }

    /// A compute program's root view addresses at a dispatch (`None`: the program record was
    /// unreadable or its counts out of range).
    pub fn root_views(&mut self, vas: Option<&[u64]>, find: impl Fn(u64) -> (bool, bool)) {
        let Some(vas) = vas else {
            self.counts.root_bad_program += 1;
            return;
        };
        self.counts.root_dispatches += 1;
        for &va in vas.iter().filter(|&&va| va != 0) {
            self.counts.root_views += 1;
            match find(va) {
                (true, _) => self.counts.root_hit_buffer += 1,
                (false, true) => self.counts.root_hit_copy += 1,
                (false, false) => self.counts.root_miss += 1,
            }
        }
    }

    /// Closes every open list (counts their exports) and begins new ones.
    pub fn flush_lists(&mut self) {
        for c in self.contexts.values_mut() {
            Self::close(&mut self.counts, &mut c.rec);
            c.rec.begin(NullSink::default());
        }
    }

    /// One line: the counters and the five most frequent mismatches.
    pub fn summary(&self) -> String {
        let c = &self.counts;
        let mut top: Vec<_> = self.mismatches.iter().collect();
        top.sort_by(|a, b| b.1.cmp(a.1));
        let top: Vec<String> = top
            .iter()
            .take(8)
            .map(|((k, st), n)| {
                let kind = if k & 0x80 != 0 { "buf" } else { "tex" };
                format!("m{}:{kind}:old{}/r1:{st:#x}={n}", k >> 8, k & 0x3F)
            })
            .collect();
        format!(
            "barriers={} uav={} same={} global_uav={} cmp: match={} read_compat={} mismatch={} untracked={} after_no_access={} \
             old_unmapped={} buffer_match={} buffer_mismatch={} buffer_untracked={} mode2_mismatch={} mode2_untracked={}              new_unmapped={} deactivate={} first_use={} first_use_tracked={} first_use_no_access={} \
             first_use_unmapped={} lists={} r1_barrier_calls={} r1_barrier_elements={} r1_exported={} r1_first_use_uav={} \
             r1_folded={} r1_cancelled={} objects={} shape_changed={} root_views={} root_hit_buffer={} root_hit_copy={} \
             root_miss={} root_bad_program={} root_dispatches={} reconciled_match={} reconciled_mismatch={} \
             reconciled_untracked={} imported_old={} replay_match={} replay_mismatch={} replay_untracked={} \
             post_mismatch={} table_match={} table_mismatch={} table_epoch_differs={} table_skipped={} \
             global_uav_covered={} global_uav_widened={} global_uav_both={} \
             global_uav_before={} global_uav_after={} silent_stores={} silent_commit={} silent_unbound={} \
             silent_changes={} side_records={} retired_objects={} group_calls={} group_uav_globals={} \
             group_uav_before={} group_uav_after={} group_uav_both={} group_uav_named={} top_mismatch=[{}]",
            c.barriers,
            c.uav,
            c.same_code,
            c.global_uav,
            c.cmp_match,
            c.cmp_read_compatible,
            c.cmp_mismatch,
            c.cmp_untracked,
            c.cmp_after_no_access,
            c.cmp_old_unmapped,
            c.buffer_match,
            c.buffer_mismatch,
            c.buffer_untracked,
            c.mode2_mismatch,
            c.mode2_untracked,
            c.new_unmapped,
            c.deactivations,
            c.first_use,
            c.first_use_tracked,
            c.first_use_no_access,
            c.first_use_unmapped,
            c.lists,
            c.r1_barrier_calls,
            c.r1_barrier_elements,
            c.r1_exported,
            c.r1_first_use_uav,
            c.r1_folded,
            c.r1_cancelled,
            c.objects,
            c.shape_changed,
            c.root_views,
            c.root_hit_buffer,
            c.root_hit_copy,
            c.root_miss,
            c.root_bad_program,
            c.root_dispatches,
            c.reconciled_match,
            c.reconciled_mismatch,
            c.reconciled_untracked,
            c.imported_old,
            c.replay_match,
            c.replay_mismatch,
            c.replay_untracked,
            c.post_mismatch,
            c.table_match,
            c.table_mismatch,
            c.table_epoch_differs,
            c.table_skipped,
            c.global_uav_covered,
            c.global_uav_widened,
            c.global_uav_both,
            c.global_uav_before,
            c.global_uav_after,
            c.silent_stores,
            c.silent_commit,
            c.silent_unbound,
            c.silent_changes,
            c.side_records,
            c.retired_objects,
            GROUPS[0].load(Ordering::Relaxed),
            GROUPS[1].load(Ordering::Relaxed),
            GROUPS[2].load(Ordering::Relaxed),
            GROUPS[3].load(Ordering::Relaxed),
            GROUPS[4].load(Ordering::Relaxed),
            GROUPS[5].load(Ordering::Relaxed),
            top.join(" ")
        )
    }
}

// ---- the process-wide shadow the hooks feed ----

/// SAFETY: the shadow's D3D12 objects (one placeholder buffer, the recorders' references to it)
/// are free-threaded; every access goes through the mutex.
struct Global(Option<Shadow>, bool);
unsafe impl Send for Global {}

static GLOBAL: Mutex<Global> = Mutex::new(Global(None, false));

static GROUPS_ON: AtomicBool = AtomicBool::new(false);
static GROUPS: [AtomicU64; 6] = [const { AtomicU64::new(0) }; 6];

pub fn enable_group_audit() {
    GROUPS_ON.store(true, Ordering::Relaxed);
}

#[cfg(feature = "diagnostics")]
pub(crate) fn group_audit_on() -> bool {
    GROUPS_ON.load(Ordering::Relaxed)
}

#[cfg(feature = "diagnostics")]
pub(crate) fn count_groups(counts: [u64; 6]) {
    for (counter, count) in GROUPS.iter().zip(counts) {
        if count != 0 {
            counter.fetch_add(count, Ordering::Relaxed);
        }
    }
}

/// Runs `f` on the process shadow, made on first use on the host device (nothing while there
/// is no host device yet).
pub fn with<R>(f: impl FnOnce(&mut Shadow) -> R) -> Option<R> {
    let mut g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    if g.0.is_none() {
        if g.1 {
            return None;
        }
        let device = crate::host::host().map(|h| h.device.clone())?;
        match placeholder(&device) {
            Some(p) => g.0 = Some(Shadow::new(p)),
            None => {
                g.1 = true;
                tracing::warn!("native adaptor shadow: no placeholder buffer; shadow off");
                return None;
            }
        }
    }
    g.0.as_mut().map(f)
}

/// A 256-byte default-heap buffer every shadow resource names (never used by a list).
pub fn placeholder(device: &ID3D12Device) -> Option<ID3D12Resource> {
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: 256,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        ..Default::default()
    };
    let mut out: Option<ID3D12Resource> = None;
    // SAFETY: plain committed buffer creation.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut out,
            )
            .ok()?;
    }
    out
}

/// The legacy path's maps for a root view address: (a title buffer object holds it, a host copy
/// of it exists).
pub fn find_root_view(va: u64) -> (bool, bool) {
    let buffer = crate::shadow::extent(va).is_some();
    let copy = crate::shadow::peek(va, 1).is_some();
    (buffer, copy)
}

/// The shadow summary for the log (`None` before the shadow exists).
pub fn summary() -> Option<String> {
    let g = GLOBAL.lock().unwrap_or_else(|e| e.into_inner());
    g.0.as_ref().map(Shadow::summary)
}

#[allow(dead_code)]
fn _state_is_copy(_: State) {}

#[cfg(test)]
mod tests {
    use super::*;

    fn shadow() -> Option<Shadow> {
        let adapter = crate::host::warp_adapter().ok()?;
        let mut device: Option<ID3D12Device> = None;
        // SAFETY: plain device creation on the software adapter.
        unsafe {
            D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device).ok()?;
        }
        Some(Shadow::new(placeholder(&device?)?))
    }

    const TEX: Shape = Shape { texture: true, mips: 2, slices: 1, planes: 1 };
    const DEPTH: Shape = Shape { texture: true, mips: 1, slices: 1, planes: 2 };

    #[test]
    fn engine_barriers_after_first_use_match_r1_states() {
        let Some(mut s) = shadow() else {
            eprintln!("SKIPPED pandora_native_adapt shadow: no WARP adapter");
            return;
        };
        let (ctx, obj) = (0x1000, 0xA0);
        // First use as a render target (14), then RT -> shader read (1), shader read -> UAV (5).
        s.first_use(ctx, 7, obj, TEX, Selector::WHOLE, 14 | 0x100);
        s.barrier(ctx, 7, 1, obj, TEX, 14 | 1 << 28, 1 | 1 << 28, Selector::WHOLE, false);
        s.barrier(ctx, 7, 1, obj, TEX, 1, 5, Selector::WHOLE, false);
        assert_eq!((s.counts.first_use, s.counts.cmp_match, s.counts.cmp_mismatch, s.counts.cmp_untracked), (1, 4, 0, 0), "{}", s.summary());
        // The engine says the old state is a copy destination: R1 tracked UAV -> a mismatch.
        s.barrier(ctx, 7, 1, obj, TEX, 25, 1, Selector::WHOLE, false);
        assert_eq!(s.counts.cmp_mismatch, 2, "both mips");
        assert_eq!(s.mismatches.get(&(1 << 8 | 25, D3D12_RESOURCE_STATE_UNORDERED_ACCESS.0)), Some(&2));
        // A barrier on another object without a first-use record: untracked.
        s.barrier(ctx, 7, 1, 0xB0, Shape::BUFFER, 24, 25, Selector::WHOLE, true);
        assert_eq!((s.counts.cmp_untracked, s.counts.buffer_untracked), (1, 1));
        // A new epoch closes the list: R1 recorded 3 transition batches' worth of elements.
        s.barrier(ctx, 8, 1, obj, TEX, 1, 14, Selector::WHOLE, false);
        assert_eq!(s.counts.lists, 1);
        assert_eq!(s.counts.cmp_untracked, 3, "the new list has not seen the texture");
        assert_eq!(s.counts.replay_untracked, 1);
        assert_eq!(
            (s.counts.reconciled_match, s.counts.reconciled_mismatch, s.counts.reconciled_untracked, s.counts.post_mismatch),
            (9, 0, 0, 0),
        );
        s.flush_lists();
        assert_eq!(s.counts.lists, 2);
        assert!(s.counts.r1_barrier_elements > 0);
    }

    #[test]
    fn depth_planes_and_partial_selectors_are_compared_per_plane() {
        let Some(mut s) = shadow() else {
            eprintln!("SKIPPED pandora_native_adapt shadow: no WARP adapter");
            return;
        };
        let (ctx, obj) = (0x2000, 0xD0);
        s.first_use(ctx, 1, obj, DEPTH, Selector::WHOLE, 15);
        // Stencil plane only (first plane 1, one plane): depth write -> depth read.
        let stencil = Selector { w: [0x10, 0x21, 0x1001] };
        s.barrier(ctx, 1, 1, obj, DEPTH, 15, 16, stencil, false);
        assert_eq!((s.counts.first_use, s.counts.cmp_match), (2, 1), "{}", s.summary());
        // Whole: plane 0 still depth write, plane 1 depth read.
        s.barrier(ctx, 1, 1, obj, DEPTH, 15, 19, Selector::WHOLE, false);
        assert_eq!((s.counts.cmp_match, s.counts.cmp_mismatch), (2, 1), "{}", s.summary());
        // A no-access first use (alias deactivation) is not fed.
        s.first_use(ctx, 1, 0xE0, TEX, Selector::WHOLE, 28 | 0x100);
        assert_eq!(s.counts.first_use_no_access, 1);
        // Root view lookups.
        s.root_views(Some(&[0, 0x10, 0x20, 0x30]), |va| (va == 0x10, va <= 0x20));
        s.root_views(None, |_| (false, false));
        let c = s.counts;
        assert_eq!((c.root_views, c.root_hit_buffer, c.root_hit_copy, c.root_miss, c.root_bad_program), (3, 1, 1, 1, 1));
    }

    #[test]
    fn emitter_import_keeps_other_mips_and_exact_read_states() {
        let Some(mut s) = shadow() else {
            eprintln!("SKIPPED pandora_native_adapt shadow: no WARP adapter");
            return;
        };
        let (ctx, obj) = (0x3000, 0xF0);
        let mip0 = Selector { w: [0, 0x21, 0x2001] };
        s.first_use(ctx, 1, obj, TEX, Selector::WHOLE, 5);
        s.barrier(ctx, 1, 1, obj, TEX, 2, 1, mip0, false);
        let res = s.objects[&obj].clone();
        let rec = s.ctx(ctx, 1);
        assert_eq!(rec.state_of(&res, 0), states::legacy(1, 0));
        assert_eq!(rec.state_of(&res, 1), states::legacy(5, 0));
        let closed = rec.close().unwrap();
        let first = states::legacy(5, 0).unwrap();
        assert!(closed.states.iter().all(|slot| slot.first == first));
        assert_eq!((s.counts.imported_old, s.counts.reconciled_match, s.counts.post_mismatch), (1, 1, 0));
    }

    #[test]
    fn global_requests_use_one_r1_barrier_per_open_uav_record() {
        let Some(mut s) = shadow() else {
            eprintln!("SKIPPED pandora_native_adapt shadow: no WARP adapter");
            return;
        };
        let uav = [0x1000, 0x1000, 0x10, 0x10];
        let to_uav = [0x80, 0x1000, 0x80, 0x10];
        s.global_uav(0x4000, 1, uav, [0; 4]);
        s.global_uav(0x4000, 1, uav, uav);
        s.global_uav(0x4000, 1, to_uav, uav);
        s.global_uav(0x4000, 1, to_uav, [0; 4]);
        s.flush_lists();
        let c = s.counts;
        assert_eq!((c.global_uav, c.global_uav_covered, c.global_uav_widened, c.r1_barrier_elements), (4, 1, 1, 2));
    }

    #[test]
    fn silent_stores_follow_the_column_epoch_and_keep_other_planes() {
        let Some(mut s) = shadow() else {
            eprintln!("SKIPPED pandora_native_adapt shadow: no WARP adapter");
            return;
        };
        let (ctx, obj) = (0x5000, 0xA0);
        s.bind_column(2, ctx, 8);
        s.first_use(ctx, 8, obj, DEPTH, Selector::WHOLE, 15);
        let stencil = Selector { w: [0x10, 0x21, 0x1001] };
        s.silent_store(2, 7, None, obj, DEPTH, stencil, 16);
        s.silent_store(2, 8, None, obj, DEPTH, stencil, 16);
        s.barrier(ctx, 8, 1, obj, DEPTH, 16, 15, stencil, false);
        let res = s.objects[&obj].clone();
        assert_eq!(s.ctx(ctx, 8).state_of(&res, 0), states::legacy(15, 0));
        assert_eq!((s.counts.silent_unbound, s.counts.silent_changes, s.counts.cmp_match, s.counts.imported_old), (1, 1, 1, 0));
    }
}
