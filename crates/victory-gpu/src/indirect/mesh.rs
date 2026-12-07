//! Project the engine's one-dimensional mesh records to D3D12's three
//! group counts at the consuming list position. The count buffer remains
//! the engine's and is read by ExecuteIndirect.

use super::{Clamp, batch, make_program};
use crate::host::{HostList, transition};
use crate::pandora_native_adapt::commands::{BarrierGroup, record_barriers};
use std::collections::{HashMap, hash_map::Entry};
use std::sync::{Arc, Mutex, OnceLock, Weak};
use windows::Win32::Graphics::Direct3D12::*;

pub(crate) const STRIDE: u32 = size_of::<D3D12_DISPATCH_MESH_ARGUMENTS>() as u32;
const TABLE_BYTES: u64 = 16 + 8 * batch::JOBS as u64;
const _: () = assert!(STRIDE == 12 && STRIDE <= batch::SLOT);

/// Each distinct input in a batch owns one projected record. Reusing the
/// record leaves the upload table untouched and cannot fill the batch.
pub(crate) struct Table {
    mapped: usize,
    base: u32,
    sources: [u64; batch::SOURCES],
    offsets: HashMap<(u32, u32), u32>,
}

impl Table {
    pub(crate) fn place(&mut self, id: u64, offset: u64) -> Option<u64> {
        let source = self.sources.iter().position(|&s| s == id)? as u32;
        let offset = u32::try_from(offset).ok().filter(|o| o.is_multiple_of(4))?;
        offset.checked_add(4)?;
        let next = self.offsets.len() as u32;
        let index = match self.offsets.entry((source, offset)) {
            Entry::Occupied(entry) => *entry.get(),
            Entry::Vacant(entry) if next < batch::JOBS => {
                let table = self.mapped as *mut u32;
                // SAFETY: scratch reserves TABLE_BYTES and stays mapped until the
                // list retires. No part of the list executes while it is recorded.
                unsafe {
                    let record = table.add(4 + 2 * next as usize);
                    record.write_volatile(source);
                    record.add(1).write_volatile(offset);
                    table.write_volatile(next + 1);
                }
                entry.insert(next);
                next
            }
            Entry::Vacant(_) => return None,
        };
        Some(u64::from(self.base) + u64::from(index) * u64::from(STRIDE))
    }
}

// A contiguous argument stream has no job table. Keep its root signature
// small and omit the source selector from every invocation.
const LINEAR: &str = r#"
#define RS "RootConstants(num32BitConstants=2,b0),SRV(t0),UAV(u0)"
cbuffer Layout : register(b0) { uint stride; uint records; }
ByteAddressBuffer args0 : register(t0);
RWByteAddressBuffer output : register(u0);
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= records) return;
    uint x = args0.Load(id.x * stride);
    output.Store3(id.x * 12, x <= 65535u ? uint3(x, 1u, 1u) : uint3(0u, 0u, 0u));
}
"#;

const BATCH: &str = r#"
#define RS "RootConstants(num32BitConstants=1,b0),SRV(t0),SRV(t1),SRV(t2),SRV(t3),SRV(t4),UAV(u0)"
cbuffer Layout : register(b0) { uint batch_base; }
ByteAddressBuffer args0 : register(t0);
ByteAddressBuffer args1 : register(t1);
ByteAddressBuffer args2 : register(t2);
ByteAddressBuffer args3 : register(t3);
ByteAddressBuffer jobs : register(t4);
RWByteAddressBuffer output : register(u0);
uint load_x(uint source, uint at) {
    if (source == 0) return args0.Load(at);
    if (source == 1) return args1.Load(at);
    if (source == 2) return args2.Load(at);
    return args3.Load(at);
}
[RootSignature(RS)]
[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    // The CPU fills the table before the list can execute. A batch
    // names the backing generation and X offset for every request.
    if (id.x >= jobs.Load(0)) return;
    uint2 job = jobs.Load2(16 + id.x * 8);
    uint x = load_x(job.x, job.y);
    uint to = batch_base + id.x * 12;
    // An unfilled slot can contain a value outside the host grid's X range.
    output.Store3(to, x <= 65535u ? uint3(x, 1u, 1u) : uint3(0u, 0u, 0u));
}
"#;

#[test]
fn mesh_projection_programs_have_valid_root_signatures() {
    let Ok(adapter) = crate::host::warp_adapter() else { return };
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: ordinary device creation on the software adapter.
    if unsafe { D3D12CreateDevice(&adapter, windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0, &mut device) }.is_err() {
        return;
    }
    let device = device.unwrap();
    make_program(&device, "mesh linear projection", LINEAR).expect("linear projection");
    make_program(&device, "mesh batch projection", BATCH).expect("batch projection");
}

fn pipeline(batched: bool) -> Option<&'static Clamp> {
    static SINGLE: OnceLock<Option<Clamp>> = OnceLock::new();
    static MULTI: OnceLock<Option<Clamp>> = OnceLock::new();
    let (cache, source, label) = if batched {
        (&MULTI, BATCH, "mesh indirect batch projection")
    } else {
        (&SINGLE, LINEAR, "mesh indirect argument projection")
    };
    cache.get_or_init(|| {
        let host = crate::host::host()?;
        make_program(&host.device, label, source).inspect_err(|error| {
            tracing::warn!(%error, label, "mesh indirect argument projection could not be created");
        }).ok()
    }).as_ref()
}

pub(crate) fn project(
    list: &HostList, (source, offset): (&ID3D12Resource, u64), stride: u32, max: u32,
) -> Option<ID3D12Resource> {
    use crate::cardmeter::{CommandCost, CommandFamily};
    let _cost = CommandCost::sample(list, CommandFamily::MeshProjection);
    let groups = max.div_ceil(64);
    if max == 0 || !offset.is_multiple_of(4) || stride < STRIDE || !stride.is_multiple_of(4)
        || groups > D3D12_CS_DISPATCH_MAX_THREAD_GROUPS_PER_DIMENSION || stride.checked_mul(max).is_none()
    {
        return None;
    }
    let p = pipeline(false)?;
    let scratch = list.indirect_scratch(u64::from(max) * u64::from(STRIDE))?;
    let before = list.indirect_state(&scratch);
    // SAFETY: the source is the ready generation covering the engine's argument range.
    let address = unsafe { source.GetGPUVirtualAddress() }.checked_add(offset)?;
    before_read(list)?;
    record(list, p, (&scratch, before), &[address], &[stride, max], groups);
    list.indirect_readable(&scratch);
    Some(scratch)
}

/// Keep the last engine-selected input generations available as source slots
/// for a new batch. Only a job naming a generation can read its bytes.
pub(crate) fn open_shadow_batch(
    list: &HostList, input: &Arc<crate::shadow::Shadow>,
) -> Option<(Table, ID3D12Resource)> {
    use crate::cardmeter::{CommandCost, CommandFamily};
    let _cost = CommandCost::sample(list, CommandFamily::MeshProjection);
    static RECENT: Mutex<Vec<Weak<crate::shadow::Shadow>>> = Mutex::new(Vec::new());
    let mut recent = RECENT.lock().unwrap_or_else(|e| e.into_inner());
    let sources: Vec<_> = recent.iter().filter_map(Weak::upgrade)
        .filter(|source| source.id() != input.id()).take(batch::SOURCES - 1).collect();
    recent.clear();
    recent.extend(std::iter::once(input).chain(&sources).map(Arc::downgrade));
    drop(recent);
    open_batch(list, input.id(), &input.buffer, sources.iter().map(|source| (source.id(), &source.buffer)))
}

/// Open a projection batch at the first consumer. The caller invalidates it
/// before a later engine command can change the inputs it names.
pub(super) fn open_batch<'a>(
    list: &HostList, id: u64, source: &ID3D12Resource,
    recent: impl IntoIterator<Item = (u64, &'a ID3D12Resource)>,
) -> Option<(Table, ID3D12Resource)> {
    let p = pipeline(true)?;
    let (jobs, mapped) = list.scratch(TABLE_BYTES)?;
    before_read(list)?;
    let (dst, base, before) = list.batch_place()?;
    let mut ids = [0; batch::SOURCES];
    ids[0] = id;
    // SAFETY: the input is retained by the list's readiness path.
    let mut addresses = [unsafe { source.GetGPUVirtualAddress() }; batch::SOURCES + 1];
    addresses[batch::SOURCES] = jobs;
    for (i, (id, resource)) in recent.into_iter().take(batch::SOURCES - 1).enumerate() {
        list.keep(resource);
        // SAFETY: the resource just acquired a flight reference.
        (ids[i + 1], addresses[i + 1]) = (id, unsafe { resource.GetGPUVirtualAddress() });
    }
    // SAFETY: scratch gives the table TABLE_BYTES of aligned upload memory.
    unsafe { mapped.cast::<u32>().write_volatile(0) };
    let table = Table { mapped: mapped as usize, base, sources: ids, offsets: HashMap::new() };
    record(list, p, (&dst, before), &addresses, &[base], batch::JOBS.div_ceil(64));
    Some((table, dst))
}

fn before_read(list: &HostList) -> Option<()> {
    let input = D3D12_GLOBAL_BARRIER {
        SyncBefore: D3D12_BARRIER_SYNC_ALL_SHADING | D3D12_BARRIER_SYNC_COPY
            | D3D12_BARRIER_SYNC_CLEAR_UNORDERED_ACCESS_VIEW,
        SyncAfter: D3D12_BARRIER_SYNC_COMPUTE_SHADING,
        AccessBefore: D3D12_BARRIER_ACCESS_UNORDERED_ACCESS | D3D12_BARRIER_ACCESS_COPY_DEST,
        AccessAfter: D3D12_BARRIER_ACCESS_SHADER_RESOURCE,
    };
    list.record_engine(|recorder| record_barriers(recorder, &[BarrierGroup::Global(&[input])])).ok()
}

fn record(
    list: &HostList,
    p: &Clamp,
    (scratch, before): (&ID3D12Resource, D3D12_RESOURCE_STATES),
    sources: &[u64],
    constants: &[u32],
    groups: u32,
) {
    let write = transition(scratch, before, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    let read = transition(scratch, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT);
    // SAFETY: the source is the ready generation covering the engine's
    // argument range, and scratch stays in the list's flight. The root
    // signature declares constants, the input views and one output UAV in order.
    unsafe {
        let l = &list.list;
        gpu_barriers!(l, ResourceBarrier, &[write]);
        record_call!(l, SetComputeRootSignature(&p.root));
        record_call!(l, SetPipelineState(&p.pso));
        record_call!(l, SetComputeRoot32BitConstants(0, constants.len() as u32, constants.as_ptr().cast(), 0));
        for (i, &source) in sources.iter().enumerate() {
            record_call!(l, SetComputeRootShaderResourceView(1 + i as u32, source));
        }
        record_call!(l, SetComputeRootUnorderedAccessView(1 + sources.len() as u32, scratch.GetGPUVirtualAddress()));
        record_call!(l, Dispatch(groups, 1, 1));
        gpu_barriers!(l, ResourceBarrier, &[read]);
    }
}
