//! In-memory counts for the physical lists used by the title backend.
//! A repeated setter is counted only when its affected state is known equal.
//! Work and synchronization commands always count as calls.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::{LazyLock, Mutex, MutexGuard, TryLockError};
use std::thread::{self, ThreadId};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

#[derive(Default)]
struct List {
    first_thread: Option<ThreadId>,
    threads: HashSet<ThreadId>,
    expected: Resources,
    retained: Resources,
    fixed: BTreeMap<&'static str, Vec<u64>>,
    root: [Option<usize>; 2],
    root_after_heaps: [bool; 2],
    args: [BTreeMap<(u8, u32, u32), u64>; 2],
    vertices: BTreeMap<u32, [u64; 3]>,
}

#[derive(Default)]
struct Resources {
    access: BTreeMap<usize, bool>,
    buffers: BTreeSet<usize>,
    addresses: BTreeSet<usize>,
    pipelines: BTreeSet<usize>,
    roots: BTreeSet<usize>,
    indirect_shadows: BTreeSet<usize>,
}

#[derive(Default)]
struct Shard {
    lists: HashMap<usize, List>,
    spans_per_list: HashMap<usize, u64>,
    counters: BTreeMap<(&'static str, &'static str), [u64; 2]>,
}

impl Shard {
    fn span_ended(&mut self, list: List) {
        self.counters.entry(("span", "completed")).or_default()[0] += 1;
        let kind = match list.threads.len() {
            0 => "no recording threads",
            1 => "one recording thread",
            _ => "multiple recording threads",
        };
        self.counters.entry(("span", kind)).or_default()[0] += 1;
        self.counters.entry(("span", "distinct recording threads across spans")).or_default()[0]
            += list.threads.len() as u64;
    }

    fn touch(&mut self, key: usize) -> bool {
        let Some(list) = self.lists.get_mut(&key) else { return false };
        let thread = thread::current().id();
        let first = *list.first_thread.get_or_insert(thread);
        let cross_thread = first != thread;
        if list.threads.insert(thread) && cross_thread {
            self.counters.entry(("span", "additional recording threads")).or_default()[0] += 1;
        }
        self.counters.entry(("span", "recording touches")).or_default()[0] += 1;
        if cross_thread {
            self.counters.entry(("span", "cross-thread touches")).or_default()[0] += 1;
        }
        true
    }
}

static SHARDS: LazyLock<[Mutex<Shard>; 32]> =
    LazyLock::new(|| std::array::from_fn(|_| Mutex::default()));

fn shard(key: usize) -> std::sync::MutexGuard<'static, Shard> {
    SHARDS[(key >> 4) % SHARDS.len()].lock().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn begin(list: &impl Interface) {
    let key = list.as_raw() as usize;
    let mut shard = shard(key);
    if let Some(previous) = shard.lists.insert(key, List::default()) {
        shard.span_ended(previous);
    }
    *shard.spans_per_list.entry(key).or_default() += 1;
    shard.counters.entry(("span", "opened")).or_default()[0] += 1;
}

pub(crate) fn end(list: &impl Interface) {
    let key = list.as_raw() as usize;
    let mut shard = shard(key);
    if let Some(list) = shard.lists.remove(&key) {
        shard.span_ended(list);
    }
}

pub(crate) fn touch(list: &impl Interface) -> bool {
    let key = list.as_raw() as usize;
    shard(key).touch(key)
}

/// A failed nonblocking acquire observes contention on the base lock before
/// taking its ordinary blocking path. Poisoned guards still own the lock.
pub(crate) fn lock<'a, T>(mutex: &'a Mutex<T>, name: &'static str, recording: bool) -> MutexGuard<'a, T> {
    count("lock", name, 1);
    if recording {
        count("recording lock", name, 1);
    }
    match mutex.try_lock() {
        Ok(guard) => guard,
        Err(TryLockError::Poisoned(error)) => error.into_inner(),
        Err(TryLockError::WouldBlock) => {
            count("lock contention", name, 1);
            if recording {
                count("recording lock contention", name, 1);
            }
            mutex.lock().unwrap_or_else(|error| error.into_inner())
        }
    }
}

fn observe(list: usize, kind: &'static str, check: impl FnOnce(&mut List) -> bool) {
    let mut shard = shard(list);
    shard.touch(list);
    if let Some(state) = shard.lists.get_mut(&list) {
        let equal = check(state);
        let counts = shard.counters.entry(("host", kind)).or_default();
        counts[0] += 1;
        counts[1] += u64::from(equal);
    }
}

pub(crate) fn count(group: &'static str, kind: &'static str, n: u64) {
    thread_local! { static THREAD: u8 = const { 0 }; }
    THREAD.with(|thread| {
        let key = std::ptr::from_ref(thread) as usize;
        shard(key).counters.entry((group, kind)).or_default()[0] += n;
    });
}

pub(crate) fn work(list: usize, kind: &'static str) {
    let mut shard = shard(list);
    shard.touch(list);
    let Some(state) = shard.lists.get(&list) else { return };
    let differences = matches!(kind, "DrawInstanced" | "DrawIndexedInstanced" | "Dispatch"
        | "DispatchMesh" | "DispatchRays" | "ExecuteIndirect").then(|| {
        [
            ("buffer access", state.expected.access != state.retained.access),
            ("buffer retention", state.expected.buffers != state.retained.buffers),
            ("address retention", state.expected.addresses != state.retained.addresses),
            ("pipeline retention", state.expected.pipelines != state.retained.pipelines),
            ("root signature retention", state.expected.roots != state.retained.roots),
            ("indirect mapping retention", state.expected.indirect_shadows != state.retained.indirect_shadows),
        ]
    });
    shard.counters.entry(("host", kind)).or_default()[0] += 1;
    if let Some(differences) = differences {
        for (kind, different) in differences {
            let tally = shard.counters.entry(("lifetime differential", kind)).or_default();
            tally[0] += 1;
            tally[1] += u64::from(!different);
        }
    }
}

/// Replay the legacy lifetime effect from every requested use and observe the
/// actual retain operations separately. The comparison uses identities only.
pub(crate) fn requested_keep(list: &impl Interface, buffer: usize, address: Option<usize>) {
    let key = list.as_raw() as usize;
    if let Some(state) = shard(key).lists.get_mut(&key) {
        state.expected.buffers.insert(buffer);
        state.expected.addresses.extend(address);
    }
}

pub(crate) fn retained_keep(list: &impl Interface, buffer: Option<usize>, address: Option<usize>) {
    let key = list.as_raw() as usize;
    if let Some(state) = shard(key).lists.get_mut(&key) {
        state.retained.buffers.extend(buffer);
        state.retained.addresses.extend(address);
    }
}

pub(crate) fn buffer_access(list: &impl Interface, buffer: usize, write: bool, actual: bool) {
    let key = list.as_raw() as usize;
    if let Some(state) = shard(key).lists.get_mut(&key) {
        *state.expected.access.entry(buffer).or_default() |= write;
        state.retained.access.insert(buffer, actual);
    }
}

pub(crate) fn pipeline_use(list: &impl Interface, pipeline: usize, root: usize) {
    let key = list.as_raw() as usize;
    if let Some(state) = shard(key).lists.get_mut(&key)
        && state.expected.pipelines.insert(pipeline)
    {
        state.expected.roots.insert(root);
    }
}

pub(crate) fn pipeline_kept(list: &impl Interface, pipeline: usize, root: Option<usize>) {
    let key = list.as_raw() as usize;
    if let Some(state) = shard(key).lists.get_mut(&key) {
        state.retained.pipelines.insert(pipeline);
        state.retained.roots.extend(root);
    }
}

pub(crate) fn indirect_shadow(list: &impl Interface, shadow: usize, added: bool) {
    let key = list.as_raw() as usize;
    if let Some(state) = shard(key).lists.get_mut(&key) {
        state.expected.indirect_shadows.insert(shadow);
        if added {
            state.retained.indirect_shadows.insert(shadow);
        }
    }
}

pub(crate) fn fixed(list: usize, kind: &'static str, value: impl IntoIterator<Item = u64>) {
    observe(list, kind, |s| {
        let value: Vec<_> = value.into_iter().collect();
        let same = s.fixed.get(kind) == Some(&value);
        s.fixed.insert(kind, value);
        same
    });
}

pub(crate) fn heaps(list: usize, heaps: &[Option<ID3D12DescriptorHeap>]) {
    observe(list, "SetDescriptorHeaps", |s| {
        let mut value: Vec<_> = heaps.iter().flatten().map(|h| h.as_raw() as u64).collect();
        value.sort_unstable();
        let same = s.fixed.get("SetDescriptorHeaps") == Some(&value);
        if !same {
            // Directly indexed roots must be bound after binding different heaps.
            s.root_after_heaps = [false; 2];
            for args in &mut s.args {
                args.retain(|(kind, _, _), _| *kind != 0);
            }
            s.fixed.insert("SetDescriptorHeaps", value);
        }
        same
    });
}

pub(crate) fn root(list: usize, kind: &'static str, compute: bool, value: &ID3D12RootSignature) {
    observe(list, kind, |s| {
        let point = usize::from(compute);
        let address = value.as_raw() as usize;
        let same = s.root[point] == Some(address);
        if !same {
            s.root[point] = Some(address);
            s.args[point].clear();
        }
        let redundant = same && s.root_after_heaps[point];
        s.root_after_heaps[point] = true;
        redundant
    });
}

pub(crate) fn args(
    list: usize, kind: &'static str, compute: bool, ty: u8, param: u32,
    offset: u32, value: impl IntoIterator<Item = u64>,
) {
    observe(list, kind, |s| {
        let args = &mut s.args[usize::from(compute)];
        let mut equal = true;
        for (i, word) in value.into_iter().enumerate() {
            equal &= args.insert((ty, param, offset + i as u32), word) == Some(word);
        }
        equal
    });
}

pub(crate) fn viewports(list: usize, values: &[D3D12_VIEWPORT]) {
    fixed(list, "RSSetViewports", values.iter().flat_map(|v| [
        v.TopLeftX, v.TopLeftY, v.Width, v.Height, v.MinDepth, v.MaxDepth,
    ].map(|f| u64::from(f.to_bits()))));
}

pub(crate) fn scissors(list: usize, values: &[RECT]) {
    fixed(list, "RSSetScissorRects", values.iter().flat_map(|r| [r.left, r.top, r.right, r.bottom].map(|x| x as u64)));
}

pub(crate) fn vertices(list: usize, start: u32, values: Option<&[D3D12_VERTEX_BUFFER_VIEW]>) {
    observe(list, "IASetVertexBuffers", |s| {
        let mut equal = true;
        for (slot, view) in values.unwrap_or_default().iter().enumerate() {
            let value = [view.BufferLocation, view.SizeInBytes.into(), view.StrideInBytes.into()];
            equal &= s.vertices.insert(start + slot as u32, value) == Some(value);
        }
        equal
    });
}

pub(crate) fn report(frames: f64) {
    let mut totals: BTreeMap<_, [u64; 2]> = BTreeMap::new();
    let mut spans_per_list = BTreeMap::<u64, u64>::new();
    for shard in SHARDS.iter() {
        let mut shard = shard.lock().unwrap_or_else(|e| e.into_inner());
        for (key, value) in std::mem::take(&mut shard.counters) {
            let counts = totals.entry(key).or_default();
            counts[0] += value[0];
            counts[1] += value[1];
        }
        for (_, spans) in shard.spans_per_list.drain() {
            *spans_per_list.entry(spans).or_default() += 1;
        }
    }
    tracing::info!(frames, "recording census window");
    crate::recording_slots::memory::report();
    for ((group, kind), [total, equal]) in totals {
        tracing::info!(group, kind, total, equal, "recording census tally");
    }
    for (spans, lists) in spans_per_list {
        tracing::info!(spans, lists, "recording spans per list");
    }
}


pub(crate) fn blend(list: usize, factor: Option<&[f32; 4]>) {
    fixed(list, "OMSetBlendFactor", factor.copied().unwrap_or([1.0; 4]).map(|v| u64::from(v.to_bits())));
}

pub(crate) fn index(list: usize, value: Option<*const D3D12_INDEX_BUFFER_VIEW>) {
    // SAFETY: this is observed immediately before the D3D12 call that reads the view.
    let value = value.and_then(|view| unsafe { view.as_ref() });
    let view = value.map_or([0; 3], |v| [v.BufferLocation, v.SizeInBytes.into(), v.Format.0 as u64]);
    fixed(list, "IASetIndexBuffer", view);
}

pub(crate) fn targets(list: usize, colour: &[(usize, (usize, [u32; 7]))], depth: Option<(usize, (usize, [u32; 7]))>) {
    let words = |(identity, (resource, desc)): (usize, (usize, [u32; 7]))| {
        [identity as u64, resource as u64].into_iter().chain(desc.map(u64::from))
    };
    fixed(list, "OMSetRenderTargets", [colour.len() as u64].into_iter()
        .chain(colour.iter().copied().flat_map(words)).chain(depth.into_iter().flat_map(words)));
}

pub(crate) unsafe fn root_words(
    list: usize, kind: &'static str, compute: bool, param: u32,
    count: u32, values: *const std::ffi::c_void, offset: u32,
) {
    args(list, kind, compute, 4, param, offset, (0..count as usize).map(|i| {
        // SAFETY: the setter supplies count words. An ABI pointer can be unaligned.
        u64::from(unsafe { values.cast::<u32>().add(i).read_unaligned() })
    }));
}
