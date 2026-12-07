use super::*;
use crate::pandora_engine_upload::Uploads;
use windows::core::Interface;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use crate::indirect::tests::WarpHarness;
use windows::Win32::Foundation::CloseHandle;
use windows::Win32::System::Threading::{CreateEventW, WaitForSingleObject};

fn span(start: u64, bytes: u64) -> Span {
    Span::new(start, bytes).unwrap()
}

#[test]
fn coverage_requires_every_byte_of_the_current_mapping() {
    let mut coverage = Coverage::default();
    coverage.add(span(0x10000, 0x1000));
    coverage.add(span(0x12000, 0x1000));
    assert!(!coverage.contains(span(0x10000, 0x3000)));
    coverage.add(span(0x11000, 0x1000));
    assert!(coverage.contains(span(0x10000, 0x3000)));
    coverage.remove(span(0x11000, 0x800));
    assert!(coverage.contains(span(0x10000, 0x1000)));
    assert!(coverage.contains(span(0x11800, 0x1800)));
    assert!(!coverage.overlaps(span(0x11000, 0x800)));
    assert!(!coverage.contains(span(0x10000, 0x3000)));
}

#[test]
fn a_subview_shares_its_buffer_but_a_partial_overlap_has_no_owner() {
    let mut book = Book::default();
    let whole = span(0x30000, 0x1000);
    assert_eq!(book.track(whole), Some(whole));
    assert_eq!(book.track(span(0x30400, 0x100)), Some(whole));
    assert_eq!(book.track(span(0x30800, 0x1000)), None);
    book.dynamic.add(span(0x30100, 0x80));
    assert!(!book.eligible(whole));
    assert!(book.eligible(span(0x30400, 0x100)));
}

#[test]
fn two_publications_at_one_title_address_keep_both_generations_on_the_gpu() {
    let Some(warp) = WarpHarness::new() else { return };
    let device = &warp.device;
    let book = RwLock::new(Book::default());
    let mut uploads = Uploads::new();
    let span = span(0x30000, 16);
    let geometry = pandora_engine_alloc::GeometryPool::new(pandora_engine_alloc::LOCAL_BYTES);
    let staging = pandora_engine_alloc::Pool::new(32 << 20);
    let mut record = |value| {
        let mut upload = pandora_engine_alloc::Staging::in_pool(&staging, device, 16, 16).unwrap();
        upload.bytes_mut().fill(value);
        let generation = uploads.geometry(upload, |ticket| Arc::new(Generation {
            span, mapping: 0, allocation: pandora_engine_alloc::geometry_in(&geometry, device, 16).unwrap(), ticket,
            views: Mutex::new(HashMap::new()),
            #[cfg(feature = "diagnostics")]
            life: remap_meter::GenerationLife::new(span.bytes()),
            #[cfg(feature = "diagnostics")]
            gpu_write_declared: AtomicU64::new(0),
        }));
        let mut book = BookLease::new(&book);
        book.remove_current(span);
        book.insert_current(generation.clone());
        generation
    };
    let old = record(0x91);
    let latest = record(0x37);
    assert!(Arc::ptr_eq(lock_book(&book).find(span).unwrap(), &latest));
    assert!(Arc::ptr_eq(&old.allocation.block, &latest.allocation.block));
    assert_ne!(old.allocation.offset, latest.allocation.offset);

    let owner = ObjectExtent { span, mapping: 0 };
    BookLease::new(&book).insert_object(1, owner);
    assert!(Arc::ptr_eq(lock_book(&book).find_owned(1, span).unwrap(), &latest));
    assert!(lock_book(&book).find_owned(2, span).is_none());
    BookLease::new(&book).insert_object(1, ObjectExtent { mapping: 1, ..owner });
    assert!(lock_book(&book).find_owned(1, span).is_none());

    let old_address = old.allocation.offset;
    let old_life = Arc::downgrade(&old);
    let recorded = [old, latest];
    // SAFETY: the test submits its own closed list and keeps both
    // generations, its allocator and buffers until its readback fence.
    unsafe {
        let queue: ID3D12CommandQueue = device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
            Type: D3D12_COMMAND_LIST_TYPE_DIRECT, ..Default::default()
        }).unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList =
            device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        let mut readback: Option<ID3D12Resource> = None;
        device.CreateCommittedResource(
            &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_READBACK, ..Default::default() },
            D3D12_HEAP_FLAG_NONE,
            &D3D12_RESOURCE_DESC {
                Dimension: D3D12_RESOURCE_DIMENSION_BUFFER, Width: 32, Height: 1, DepthOrArraySize: 1,
                MipLevels: 1, SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
                Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR, ..Default::default()
            },
            D3D12_RESOURCE_STATE_COPY_DEST, None, &mut readback,
        ).unwrap();
        let readback = readback.unwrap();
        for (i, generation) in recorded.iter().enumerate() {
            let a = &generation.allocation;
            list.CopyBufferRegion(&readback, i as u64 * 16, &a.block.value.resource, a.offset, 16);
        }
        list.Close().unwrap();
        uploads.send(device, &queue, recorded[1].ticket).unwrap();
        let gate: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Wait(&gate, 1).unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let event = CreateEventW(None, false, false, None).unwrap();
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, event).unwrap();
        assert_eq!(fence.GetCompletedValue(), 0);
        assert!(old_life.upgrade().is_some());
        gate.Signal(1).unwrap();
        assert_eq!(WaitForSingleObject(event, 10_000).0, 0);
        CloseHandle(event).unwrap();
        let mut data = std::ptr::null_mut();
        readback.Map(0, None, Some(&mut data)).unwrap();
        assert_eq!(*(data.cast::<[[u8; 16]; 2]>()), [[0x91; 16], [0x37; 16]]);
        readback.Unmap(0, None);
    }

    // Recycling cannot occur while the recorded old generation or its
    // transfer is still owned. Once both are retired it can be reused.
    drop(recorded);
    assert!(old_life.upgrade().is_some(), "the copy flight still owns the generation");
    drop(uploads);
    assert!(old_life.upgrade().is_none());
    assert_eq!(pandora_engine_alloc::geometry_in(&geometry, device, 16).unwrap().offset, old_address);
    BookLease::new(&book).remove_current(span);
    assert!(lock_book(&book).find(span).is_none());
    eprintln!("engine geometry: WARP verified both generations and suballocation reuse");
}

fn synthetic(pool: &pandora_engine_alloc::GeometryPool, device: &ID3D12Device, span: Span, ticket: u64) -> Arc<Generation> {
    Arc::new(Generation {
        span, mapping: 0, ticket,
        allocation: pandora_engine_alloc::geometry_in(pool, device, span.bytes()).unwrap(),
        views: Mutex::new(HashMap::new()),
        #[cfg(feature = "diagnostics")]
        life: remap_meter::GenerationLife::new(span.bytes()),
        #[cfg(feature = "diagnostics")]
        gpu_write_declared: AtomicU64::new(0),
    })
}

#[test]
fn unmapping_one_span_preserves_neighbors_in_the_live_book() {
    let Some(warp) = WarpHarness::new() else { return };
    let pool = pandora_engine_alloc::GeometryPool::new(pandora_engine_alloc::LOCAL_BYTES);
    let book = RwLock::new(Book::default());
    let left = span(1200 * 256, 128);
    let right = span(1201 * 256, 128);
    let removed = synthetic(&pool, &warp.device, left, 1);
    let weak = Arc::downgrade(&removed);
    {
        let mut lease = BookLease::new(&book);
        for i in 1..=2000 {
            let extent = span(i * 256, 128);
            lease.insert_object(i, ObjectExtent { span: extent, mapping: 0 });
            lease.track(extent);
            lease.stored.add(extent);
            lease.insert_open(i, extent);
        }
        lease.insert_current(removed);
        lease.insert_current(synthetic(&pool, &warp.device, right, 2));
    }
    let mut writer = BookLease::new(&book);
    writer.unmap(span(left.start + 32, 1));
    assert_eq!(writer.objects.len(), 1999);
    assert_eq!(writer.candidates.len(), 1999);
    assert_eq!(writer.open.len(), 1999);
    assert!(writer.stored.contains(span(left.start + 33, 1)));
    assert!(weak.upgrade().is_some(), "the writer defers destruction until it unlocks");
    drop(writer);
    assert!(weak.upgrade().is_none());
    let live = lock_book(&book);
    assert!(live.find(left).is_none());
    assert_eq!(live.find_owned(1201, right).unwrap().ticket, 2);
}

#[test]
fn mapping_stamp_rejects_a_remap_outside_the_requested_subview() {
    let Some(warp) = WarpHarness::new() else { return };
    let pool = pandora_engine_alloc::GeometryPool::new(pandora_engine_alloc::LOCAL_BYTES);
    let book = RwLock::new(Book::default());
    let whole = span(0x20000, 0x11000);
    let part = span(0x20010, 4);
    {
        let mut lease = BookLease::new(&book);
        lease.insert_object(17, ObjectExtent { span: whole, mapping: 0 });
        lease.insert_current(synthetic(&pool, &warp.device, whole, 1));
    }
    let mut stamps = pandora_engine_address::Maps::default();
    let stamp = |span: Span, stamps: &pandora_engine_address::Maps| {
        stamps.through(span.start as usize, span.end as usize)
    };
    assert!(lock_book(&book).find_matching(part, |span| stamp(span, &stamps)).is_some());
    // The following page changes before the book handler runs. The
    // first-page subview already fails the whole-generation check.
    stamps.remap_for_test(0x30000, 0x40000);
    assert!(lock_book(&book).find_matching(part, |span| stamp(span, &stamps)).is_none());
    BookLease::new(&book).unmap(span(0x30000, 0x10000));
    assert!(lock_book(&book).find(part).is_none());
}

#[test]
fn concurrent_reads_observe_completed_publications_or_newer() {
    let Some(warp) = WarpHarness::new() else { return };
    let pool = pandora_engine_alloc::GeometryPool::new(pandora_engine_alloc::LOCAL_BYTES);
    let book = RwLock::new(Book::default());
    let range = span(0x60000, 128);
    std::thread::scope(|threads| {
        let (sender, receiver) = std::sync::mpsc::channel();
        let book = &book;
        let device = &warp.device;
        let pool = &pool;
        threads.spawn(move || {
            for ticket in 1..=100 {
                {
                    let mut lease = BookLease::new(book);
                    lease.remove_current(range);
                    lease.insert_current(synthetic(pool, device, range, ticket));
                }
                sender.send(ticket).unwrap();
            }
        });
        for completed in receiver {
            assert!(lock_book(book).find(range).unwrap().ticket >= completed);
        }
    });
}
