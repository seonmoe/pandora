//! Pure logic: recipe decoding, setters and program changes, meta records and host windows,
//! retire order and arena chunk recycling (no device).

use super::arena::Arena;
use super::*;
use windows::Win32::Graphics::Dxgi::Common::*;

/// A recipe as the title lays it out: id, slot count, three group counts, entries from +0x18.
fn recipe_bytes(id: u64, slots: u16, s: &[u32], u: &[u32], c: &[u32]) -> Vec<u8> {
    let mut b = vec![0u8; Recipe::HEADER];
    b[0..8].copy_from_slice(&id.to_le_bytes());
    b[8..10].copy_from_slice(&slots.to_le_bytes());
    b[0x0B] = s.len() as u8;
    b[0x0D] = u.len() as u8;
    b[0x0F] = c.len() as u8;
    for w in s.iter().chain(u).chain(c) {
        b.extend_from_slice(&w.to_le_bytes());
    }
    b
}

#[test]
fn recipe_entries_decode_like_the_transient_writers() {
    // port-spec §4 example: entry 0x30007 refers to cell 7 and places it at byte 0x60 (entry 3).
    let e = RecipeEntry::decode(Class::S, 0x30007);
    assert_eq!((e.cell, e.entry, e.null), (7, 3, 0));
    // Null template bits: (entry >> 12) & 3, or 4 with bit 15; C has one template.
    assert_eq!(RecipeEntry::decode(Class::S, 0x0000_2005).null, 2);
    assert_eq!(RecipeEntry::decode(Class::U, 0x0000_9005).null, 4);
    assert_eq!(RecipeEntry::decode(Class::C, 0x0000_9005).null, 0);
    // Largest destination: (entry >> 11) & 0x7FE0 = 0x7FE0 -> entry 1023.
    assert_eq!(RecipeEntry::decode(Class::S, 0x03FF_07FF).entry, 1023);
    assert_eq!(RecipeEntry::decode(Class::S, 0x03FF_07FF).cell, 0x7FF);

    let bytes = recipe_bytes(0xABCD, 6, &[0x30007, 0x0000_0009], &[0x10001], &[0x50002]);
    assert_eq!(Recipe::byte_len(&bytes), Some(0x18 + 16));
    let r = Recipe::parse(&bytes).unwrap();
    assert_eq!(r.id, 0xABCD);
    assert_eq!(r.slots, 6);
    let classes: Vec<_> = r.entries.iter().map(|e| (e.class, e.cell, e.entry)).collect();
    assert_eq!(classes, vec![(Class::S, 7, 3), (Class::S, 9, 0), (Class::U, 1, 1), (Class::C, 2, 5)]);
    assert_eq!(r.table_len(), 6);
    assert_eq!(*r, *Recipe::from_words(0xABCD, 6, &[0x30007, 9], &[0x10001], &[0x50002]));
    assert!(Recipe::parse(&bytes[..bytes.len() - 1]).is_err(), "truncated entries");
    // An entry past the slot count grows the table.
    assert_eq!(Recipe::from_words(1, 2, &[0x90001], &[], &[]).table_len(), 10);
}

#[test]
fn program_changes_dirty_lanes_like_the_engine() {
    let r = |id| Some(Recipe::from_words(id, 1, &[0x1], &[], &[]));
    let t = |param| Some(LaneRoot::Table { param });
    let a = ProgramLayout { key: 1, recipes: [r(10), r(11), None, r(13)], lanes: [t(0), t(1), None, t(3)], side: vec![] };
    let mut b = a.clone();
    b.key = 2;
    assert_eq!(lanes_changed(None, Some(&a)), 0xF);
    assert_eq!(lanes_changed(Some(&a), None), 0xF);
    // Lane 2 has no recipe on either side: the engine counts a null pointer as changed.
    assert_eq!(lanes_changed(Some(&a), Some(&b)), 0b0100);
    b.recipes[1] = r(99);
    b.lanes[3] = t(4);
    assert_eq!(lanes_changed(Some(&a), Some(&b)), 0b1110);
    // From the engine's root bytes.
    let roots = crate::pandora_native_adapt::roots::ProgramRoots::compute(&[2, 0xFF, 5, 0xFF, 0, 0, 0, 0, 0, 0, 0, 0]);
    let p = ProgramLayout::from_roots(7, [r(1), r(2), r(3), None], &roots, vec![]);
    assert_eq!(p.lanes, [t(2), None, t(5), None]);
}

#[test]
fn meta_records_carry_bias_address_bound_and_stride() {
    let m = MetaRecord::buffer(0x12_3456_7890, 40, 4, 12);
    assert_eq!(m.words(), [4, 0x3456_7890, 39, 12 | (0x12 << 16)]);
    assert_eq!(m.address(), 0x12_3456_7890);
    assert_eq!(m.stride(), 12);
    assert_eq!(MetaRecord::NONE.words(), [0, 0, u32::MAX, 0]);
    assert_eq!(stride_word(16, true, true), 16 | (1 << 31) | (1 << 30));
    assert_eq!(stride_word(16, false, true), 16);
}

#[test]
fn host_windows_for_unaligned_typed_and_constant_views() {
    let w = |offset, bytes, kind| BufferWindow { offset, bytes, backing_bytes: 8192, address: 0x10_0000 + offset, stride: 0, kind };
    // A raw view 4 bytes past a 16-byte boundary: the host view starts on it, bias 4, and
    // covers the logical span rounded up to dwords.
    let (h, m) = host_window(&w(0x1004, 40, BufferKind::Raw)).unwrap();
    assert_eq!((h.start, h.first, h.count, h.bias), (0x1000, 0x400, 11, 4));
    assert_eq!(m.words(), [4, 0x10_1004, 39, 0]);
    // Structured: raw on the host, the title stride in the record.
    let mut s = w(0x1020, 64, BufferKind::Structured);
    s.stride = 32;
    let (h, m) = host_window(&s).unwrap();
    assert_eq!((h.start, h.bias, m.stride()), (0x1020, 0, 32));
    // Power-of-two formats require element alignment. RGB32 can use a
    // D3D12 byte-offset descriptor on a channel boundary.
    let typed = BufferKind::Typed { format: DXGI_FORMAT_R32G32B32A32_FLOAT, element: 16, integer: false, signed: false };
    let (h, m) = host_window(&w(0x40, 100, typed)).unwrap();
    assert_eq!((h.first, h.count, h.bias, m.stride(), m.last), (4, 7, 0, 16, 99));
    assert_eq!(host_window(&w(0x48, 100, typed)), Err(WindowError::TypedUnaligned { offset: 0x48, element: 16 }));
    let rgb = BufferKind::Typed {
        format: DXGI_FORMAT_R32G32B32_FLOAT, element: 12, integer: false, signed: false,
    };
    let (h, m) = host_window(&w(4, 36, rgb)).unwrap();
    assert_eq!((h.start, h.count, h.bias, m.stride(), m.last), (4, 3, 0, 12, 35));
    assert_eq!(host_window(&w(2, 36, rgb)), Err(WindowError::TypedUnaligned { offset: 2, element: 12 }));
    // Constant: 256-byte start, bias inside it, size in multiples of 256.
    let (h, m) = host_window(&w(0x310, 64, BufferKind::Constant)).unwrap();
    assert_eq!((h.start, h.count, h.bias, m.last), (0x300, 256, 0x10, 63));
    // Clamped to the backing; empty and outside views refused.
    let (h, m) = host_window(&w(8000, 1000, BufferKind::Raw)).unwrap();
    assert_eq!((h.start, h.count, m.last), (8000 & !15, (8192 - (8000 & !15)) as u32 / 4, 191));
    assert_eq!(host_window(&w(0, 0, BufferKind::Raw)), Err(WindowError::Empty));
    assert_eq!(host_window(&w(8192, 4, BufferKind::Raw)), Err(WindowError::OutOfBacking));
}

#[test]
fn retire_lists_release_in_frame_order_and_keep_late_frames() {
    let mut r = RetireLists::default();
    let mut out = Vec::new();
    r.push("a1");
    r.push("a2");
    r.end_frame(10);
    r.push("b");
    r.end_frame(20);
    r.push("c");
    assert_eq!(r.retire(9, &mut out), 0, "frame 1 not done");
    assert_eq!(r.retire(15, &mut out), 2);
    assert_eq!(out, ["a1", "a2"]);
    // The GPU falls behind: frames 3, 4 and 5 end before frame 2's fence; the lists of frames
    // 2 and 3 come round again and move to the late queue instead of being dropped.
    r.end_frame(30);
    r.push("d");
    r.end_frame(40);
    r.push("e");
    r.end_frame(50);
    assert_eq!(r.late_frames, 2);
    assert_eq!(r.waiting(), 4);
    out.clear();
    assert_eq!(r.retire(35, &mut out), 2);
    assert_eq!(out, ["b", "c"], "oldest first: late frame 2, then frame 3");
    out.clear();
    assert_eq!(r.retire(50, &mut out), 2);
    assert_eq!(out, ["d", "e"]);
    assert_eq!(r.waiting(), 0);
}

#[test]
fn arena_chunks_return_only_after_their_tables_and_fence() {
    // 3 chunks of 8 slots from slot 100 (a partial tail is unused).
    let mut a = Arena::new(100, 100 + 3 * 8 + 5, 8);
    assert_eq!(a.chunks(), 3);
    let mut sealed = None;
    let (c0, s0) = a.alloc(5, &mut sealed).unwrap();
    assert_eq!((c0, s0, sealed), (0, 100, None));
    let (c, s1) = a.alloc(3, &mut sealed).unwrap();
    assert_eq!((c, s1), (0, 105));
    // No room: chunk 0 is sealed (still live) and chunk 1 opens.
    let (c1, s2) = a.alloc(4, &mut sealed).unwrap();
    assert_eq!((c1, s2, sealed), (1, 108, None));
    assert_eq!(a.alloc(9, &mut sealed), None, "larger than a chunk");
    // Tables of chunk 0 dropped: the last drop hands it to the retire lists.
    assert_eq!(a.release(0), None);
    assert_eq!(a.release(0), Some(0));
    assert_eq!(a.free_chunks(), 1);
    a.recycle(0);
    assert_eq!(a.free_chunks(), 2);
    // End of frame: the open chunk is sealed; live, so it waits for its table.
    assert_eq!(a.seal(), None);
    assert_eq!(a.release(1), Some(1));
    // Exhaustion.
    let mut got = Vec::new();
    while let Some(x) = a.alloc(8, &mut sealed) {
        got.push(x.0);
    }
    assert_eq!(got, vec![2, 0]);
}
