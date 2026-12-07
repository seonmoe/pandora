//! Console query heaps own the corresponding host D3D12 query heaps.
//! The list records the query type, range and destination supplied by the engine.
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use crate::object::{self, E_INVALIDARG, HRESULT, Iid, Object, QUERY_HEAP, Table, This, guid};
use crate::resource::PAGEABLE_IIDS;
#[cfg(windows)]
use windows::Win32::Graphics::Direct3D12::*;

const HEAP_IIDS: [Iid; 4] = [
    guid(
        0x0d9658ae,
        0xed45,
        0x469e,
        [0xa6, 0x1d, 0x97, 0x0e, 0xc5, 0x83, 0xca, 0xb4],
    ),
    PAGEABLE_IIDS[0],
    PAGEABLE_IIDS[1],
    PAGEABLE_IIDS[2],
];

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub(crate) struct Desc {
    pub(crate) kind: u32,
    pub(crate) count: u32,
    pub(crate) nodes: u32,
}

#[repr(C)]
struct Heap {
    object: Object,
    desc: Desc,
    #[cfg(windows)]
    native: ID3D12QueryHeap,
}

/// Device method.
pub(crate) extern "system" fn create(
    _: This,
    desc: *const Desc,
    iid: *const Iid,
    out: *mut This,
) -> HRESULT {
    // SAFETY: the title passes a description (null is tolerated).
    let Some(&desc) = (unsafe { desc.as_ref() }) else {
        return E_INVALIDARG;
    };
    if !object::is(iid, &HEAP_IIDS) {
        return object::answer(QUERY_HEAP, iid, None, out);
    }
    #[cfg(windows)]
    {
        let Some(host) = crate::host::host() else { return object::E_NOTIMPL };
        let desc_native = D3D12_QUERY_HEAP_DESC {
            Type: D3D12_QUERY_HEAP_TYPE(desc.kind as i32),
            Count: desc.count,
            NodeMask: desc.nodes,
        };
        let mut native = None;
        // SAFETY: the description and result storage are on our stack.
        // Validate probes by creating the heap once as well: some host
        // runtimes reject a null result pointer for this method.
        if let Err(error) = unsafe { host.device.CreateQueryHeap(&desc_native, &mut native) } {
            if !out.is_null() {
                // SAFETY: the engine supplied a non-null result pointer.
                unsafe { out.write(std::ptr::null()) };
            }
            return error.code().0;
        }
        let Some(native) = native else { return object::E_NOTIMPL };
        object::hand_out(
            QUERY_HEAP, Box::new(Heap { object: Object::new(&FUNCTIONS), desc, native }),
            iid, &HEAP_IIDS, out,
        )
    }
    #[cfg(not(windows))]
    {
        let _ = desc;
        object::E_NOTIMPL
    }
}

/// Validate the heap type and range before recording a graphics-list query.
#[cfg(windows)]
pub(crate) fn operands(
    this: This, list: D3D12_COMMAND_LIST_TYPE, kind: u32, first: u32, count: u32,
) -> Option<(ID3D12QueryHeap, D3D12_QUERY_TYPE, u64)> {
    if this.is_null() {
        return None;
    }
    // SAFETY: the engine supplies a live query heap to these list methods.
    let heap = unsafe { &*this.cast::<Heap>() };
    if count == 0 || first.checked_add(count)? > heap.desc.count {
        return None;
    }
    let kind = D3D12_QUERY_TYPE(kind as i32);
    let heap_kind = D3D12_QUERY_HEAP_TYPE(heap.desc.kind as i32);
    let (expected, bytes) = match kind {
        D3D12_QUERY_TYPE_OCCLUSION | D3D12_QUERY_TYPE_BINARY_OCCLUSION
            if list == D3D12_COMMAND_LIST_TYPE_DIRECT => (D3D12_QUERY_HEAP_TYPE_OCCLUSION, 8),
        D3D12_QUERY_TYPE_TIMESTAMP if list == D3D12_COMMAND_LIST_TYPE_COPY =>
            (D3D12_QUERY_HEAP_TYPE_COPY_QUEUE_TIMESTAMP, 8),
        D3D12_QUERY_TYPE_TIMESTAMP => (D3D12_QUERY_HEAP_TYPE_TIMESTAMP, 8),
        D3D12_QUERY_TYPE_PIPELINE_STATISTICS if list == D3D12_COMMAND_LIST_TYPE_DIRECT =>
            (D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS, size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS>()),
        D3D12_QUERY_TYPE_PIPELINE_STATISTICS1 if list == D3D12_COMMAND_LIST_TYPE_DIRECT =>
            (D3D12_QUERY_HEAP_TYPE_PIPELINE_STATISTICS1, size_of::<D3D12_QUERY_DATA_PIPELINE_STATISTICS1>()),
        D3D12_QUERY_TYPE_SO_STATISTICS_STREAM0 | D3D12_QUERY_TYPE_SO_STATISTICS_STREAM1
        | D3D12_QUERY_TYPE_SO_STATISTICS_STREAM2 | D3D12_QUERY_TYPE_SO_STATISTICS_STREAM3
            if list == D3D12_COMMAND_LIST_TYPE_DIRECT =>
            (D3D12_QUERY_HEAP_TYPE_SO_STATISTICS, size_of::<D3D12_QUERY_DATA_SO_STATISTICS>()),
        _ => return None,
    };
    (heap_kind == expected).then(|| (heap.native.clone(), kind, bytes as u64 * u64::from(count)))
}

extern "system" fn query(this: This, iid: *const Iid, out: *mut This) -> HRESULT {
    object::answer(
        QUERY_HEAP,
        iid,
        object::is(iid, &HEAP_IIDS).then_some(this),
        out,
    )
}
extern "system" fn release(this: This) -> u32 {
    object::release_boxed::<Heap>(this)
}

/// IUnknown 3, object 4, device child 1.
static FUNCTIONS: Table<24> = {
    let mut f = object::d3d12_object(object::missing_table::<QUERY_HEAP, 24>());
    f[0] = query as *const ();
    f[2] = release as *const ();
    f[7] = object::parent_device as *const (); // 0x38
    Table(f)
};
const _: () = assert!(object::slots(&FUNCTIONS) >= object::console_slots::QUERY_HEAP);

#[cfg(test)]
mod tests {
    use super::*;
    use crate::object::{E_NOINTERFACE, E_POINTER, S_FALSE, S_OK, slot};

    #[test]
    fn null_descriptions_are_rejected() {
        let mut heap = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), std::ptr::null(), &HEAP_IIDS[0], &mut heap),
            E_INVALIDARG
        );
        assert!(heap.is_null());
        // The description is checked first: a probe with no room for the
        // heap fails on it rather than answering S_FALSE.
        assert_eq!(
            create(
                std::ptr::null(),
                std::ptr::null(),
                &HEAP_IIDS[0],
                std::ptr::null_mut()
            ),
            E_INVALIDARG
        );
    }

    #[cfg(windows)]
    #[test]
    fn creation_without_an_out_pointer_only_probes() {
        let Some(_) = crate::host::host() else { return };
        let desc = Desc {
            kind: 1, // timestamps
            count: 64,
            nodes: 0,
        };
        // A known interface with no out pointer asks whether creation would
        // succeed; the heap is dropped instead of handed out.
        assert_eq!(
            create(std::ptr::null(), &desc, &HEAP_IIDS[0], std::ptr::null_mut()),
            S_FALSE
        );
        // A null interface id is tolerated: no interface, no heap.
        let mut heap = std::ptr::null();
        assert_eq!(
            create(std::ptr::null(), &desc, std::ptr::null(), &mut heap),
            E_NOINTERFACE
        );
        assert!(heap.is_null());
    }

    #[cfg(windows)]
    #[test]
    fn heaps_answer_their_interfaces_and_count_references() {
        let Some(_) = crate::host::host() else { return };
        let desc = Desc {
            kind: 0, // occlusion
            count: 8,
            nodes: 0,
        };
        let null = std::ptr::null();
        let mut heap = null;
        assert_eq!(create(null, &desc, &HEAP_IIDS[0], &mut heap), S_OK);
        assert!(!heap.is_null());
        let query = slot::<extern "system" fn(This, *const Iid, *mut This) -> HRESULT>(heap, 0x0);
        // Every interface the heap answers to hands out the same object.
        for iid in &HEAP_IIDS {
            let mut out = null;
            assert_eq!(query(heap, iid, &mut out), S_OK);
            assert_eq!(out as usize, heap as usize);
        }
        // An unknown interface writes null behind and reports it missing.
        let unknown = [0u8; 16];
        let mut out = heap;
        assert_eq!(query(heap, &unknown, &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        // A null interface id is tolerated rather than matched.
        let mut out = heap;
        assert_eq!(query(heap, std::ptr::null(), &mut out), E_NOINTERFACE);
        assert!(out.is_null());
        // No room for the answer is a pointer error.
        assert_eq!(query(heap, &unknown, std::ptr::null_mut()), E_POINTER);
        // References: one from creation, four from the queries, one added;
        // each release hands back what is left, the last frees the heap.
        assert_eq!(slot::<extern "system" fn(This) -> u32>(heap, 0x8)(heap), 6);
        let release = slot::<extern "system" fn(This) -> u32>(heap, 0x10);
        for left in [5, 4, 3, 2, 1, 0] {
            assert_eq!(release(heap), left);
        }
    }
}
