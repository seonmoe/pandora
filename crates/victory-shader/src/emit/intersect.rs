//! The console's ray-tracing node test, `image_bvh_intersect_ray` and
//! `image_bvh64_intersect_ray`, as inline DXIL: the host has no instruction
//! that tests one ray against one node of the title's own structures.
//!
//! [`crate::bvh`] says what the instruction computes and is the reference:
//! the code made here does the same float operations in the same order
//! (DXIL float operations carry no fast-math flags, so the host may not
//! reorder or fuse them), and the tests in `intersect_tests.rs` run it on
//! the card against the reference.
//!
//! The title's nodes are in title memory, named by address: they are read
//! through the host's copies of title memory ([`Lower::memory`]), one look
//! in its directory per node (a second one only for a 128-byte box node
//! that ends a 64 KiB page, [`Lower::bvh_second_words`]).
//!
//! Shape of the code, under the instruction's lane guard:
//!
//! ```text
//! kind = pointer & 7
//! box (4, 5):  4 child pointers; 24 box floats (kind 5) or 24 halves widened (kind 4);
//!              four slab tests; the sorting network
//! triangle (0-3): the id dword, three vertices at the bytes it names; the watertight test
//! other (6, 7): all ones (-1, as the hardware returns)
//! ```
//!
//! Each lane reads only the dwords its node's kind needs: 28 for a 32-bit
//! box node, 16 for a 16-bit one, 10 for a triangle.

use super::{Attr, Bin, Cast, Fields, Inst, Lower, Operand, Reg, Shader, Term, V, Why, flags, pred};
use crate::bvh;
use crate::resource::BvhNodes;
use crate::traversal::NodeTest;

#[cfg(test)]
thread_local! {
    /// The tests' stand-in for title memory ([`Lower::bvh_memory`]): a
    /// heap slot holding a raw buffer, and the title address of its first
    /// byte. (The card tests have no host to keep copies of title memory
    /// and their directory.)
    pub(in crate::emit) static TEST_MEMORY: std::cell::Cell<Option<(u32, u64)>> =
        const { std::cell::Cell::new(None) };
    /// The tests' way to translate as with `VICTORY_BVH_NO_HIT=1`
    /// ([`no_hit`]).
    pub(in crate::emit) static TEST_NO_HIT: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
    /// The tests' way to translate as with `VICTORY_BVH_MISS=1`
    /// ([`bvh_miss`]).
    pub(in crate::emit) static TEST_MISS: std::cell::Cell<bool> =
        const { std::cell::Cell::new(false) };
}

/// Whether a node test answers "no hit" and reads nothing
/// (opt-in via `VICTORY_BVH_NO_HIT=1`; off by default).
///
/// With the structure builder off, ray-traced passes still run and walk
/// unrehydrated packed memory. Answering no hit lets every ray leave on its
/// first node test without loading `SLOT_MEMORY` or touching `SLOT_FAULTS`.
/// Ported from `fxceless/victory-fork`.
fn no_hit() -> bool {
    // Unit tests opt in via `TEST_NO_HIT` so existing traversal tests keep
    // running the full node test without environment mutation.
    #[cfg(test)]
    {
        TEST_NO_HIT.get()
    }
    #[cfg(not(test))]
    {
        crate::emit::bvh_no_hit()
    }
}

/// Where the instruction's node is.
#[derive(Clone, Copy)]
enum NodeAt {
    /// At this byte of a raw buffer of the host.
    Buffer { handle: V, byte: V },
    /// In title memory: the raw view of the host copy holding the node's
    /// first 64 bytes and the node's byte in it ([`Lower::bvh_memory`]),
    /// the node's address, for the second half of a 128-byte node, and
    /// whether there is a copy.
    Memory { handle: V, byte: V, low: V, high: V, mapped: V },
}

/// The ray operands, as floats.
struct Ray {
    extent: V,
    origin: [V; 3],
    direction: [V; 3],
    inverse: [V; 3],
}

/// `VICTORY_BVH_MISS=1`: the node test misses every node. While the title's
/// structure builder is off its structures are never built, and a walk of
/// what lies in their memory brings back garbage light (purple/magenta on
/// plants). Ported from rorodev6's victory-nvidia-megafork. Lowered as
/// [`no_hit`] is: a box returns no child, anything else the triangle miss,
/// and nothing is read, so a walk ends at its first node.
/// Part of the translation: the shader cache keys on it
/// ([`crate::emit::bvh_miss`]).
pub(in crate::emit) fn bvh_miss() -> bool {
    #[cfg(test)]
    if TEST_MISS.get() {
        return true;
    }
    static ON: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ON.get_or_init(|| std::env::var_os("VICTORY_BVH_MISS").is_some_and(|v| v == "1"))
}

impl<'a> Lower<'a> {
    /// `image_bvh_intersect_ray` and `image_bvh64_intersect_ray`.
    pub(super) fn bvh(&mut self, inst: &Inst, b: usize, i: usize) -> Result<(), Why> {
        let Fields::Image { data, rsrc, .. } = &inst.fields else {
            unreachable!()
        };
        let node = NodeTest::decode(inst)?;
        let Operand::Vector { reg: dst, .. } = *data else {
            return Err("a ray-tracing node test's result");
        };
        let site = (b, i);
        let nodes = self
            .x
            .res
            .bvh
            .iter()
            .find(|n| n.0 == site)
            .map(|n| n.1)
            .ok_or("an untracked ray-tracing structure")?;
        let (sort, barycentrics) = match nodes {
            BvhNodes::Resource => (true, true),
            BvhNodes::Memory { word1, word3 } => (
                word1 & bvh::BOX_SORT != 0,
                word3 & bvh::RETURN_BARYCENTRICS != 0,
            ),
        };
        if !barycentrics {
            // Mode 0 returns a triangle id and a hit status in the last two
            // dwords; no program of the title asks for it.
            return Err("a ray-tracing structure that returns triangle ids");
        }
        let guard = self.effect_guard(b, i)?;
        let pointer = self.i32_of(node.pointer)?;
        let pointer_high = node.pointer_high.map(|v| self.i32_of(v)).transpose()?;
        let values = [node.extent].into_iter().chain(node.origin).chain(node.direction).chain(node.inverse);
        let words = values.map(|v| self.i32_of(v)).collect::<Result<Vec<_>, _>>()?;
        let f: Vec<_> = words.into_iter().map(|v| self.as_float(v)).collect();
        let ray = Ray {
            extent: f[0],
            origin: [f[1], f[2], f[3]],
            direction: [f[4], f[5], f[6]],
            inverse: [f[7], f[8], f[9]],
        };
        let c = self.cur;
        if no_hit() || bvh_miss() {
            // No structures: a box enters no child, anything else is missed
            // ([`no_hit`], [`bvh_miss`]). Nothing is read, and nothing is
            // asked of the directory of title memory: a look there for a
            // node no branch reads cost a directory load per test, and a
            // page without a copy was noted, so that the host made and sent
            // up 64 KiB of the card's memory for it (`take_faults`).
            let _ = &ray;
            let (k4, k6) = (self.s.m.i32(4), self.s.m.i32(6));
            let pair = self.s.m.bin(c, Bin::And, pointer, k6);
            let is_box = self.s.m.cmp(c, pred::EQ, pair, k4);
            let none = self.s.m.i32(bvh::NONE);
            for (k, miss) in bvh::MISS.into_iter().enumerate() {
                let miss = self.s.m.i32(miss.to_bits());
                let r = self.s.m.select(c, is_box, none, miss);
                self.write(inst, Reg::V(dst + k as u16), r, guard);
            }
            return Ok(());
        }
        let at = match nodes {
            BvhNodes::Resource => {
                let src = self
                    .descriptors
                    .get(&(site, false))
                    .copied()
                    .ok_or("an untracked ray-tracing structure")?;
                let handle = self.handle(site, src, false, (11, 0))?;
                // (pointer >> 3) << 6 from the buffer's start.
                let (kind_bits, k3) = (self.s.m.i32(!7), self.s.m.i32(3));
                let byte = self.s.m.bin(c, Bin::And, pointer, kind_bits);
                let byte = self.s.m.bin(c, Bin::Shl, byte, k3);
                NodeAt::Buffer { handle, byte }
            }
            BvhNodes::Memory { .. } => {
                let Operand::Scalar { code, .. } = *rsrc else {
                    return Err("a ray-tracing structure descriptor not in SGPRs");
                };
                let mut words = [pointer; 2];
                for (k, w) in words.iter_mut().enumerate() {
                    let v = inst
                        .read(Reg::S(code + k as u8))
                        .ok_or("an unread operand")?;
                    *w = self.i32_of(v)?;
                }
                let (low, high) = self.bvh_address(words[0], words[1], pointer, pointer_high);
                // One look for the node's copy, before the branches: a
                // node is 64 bytes on 64, so its first half lies in one
                // 64 KiB page whatever its kind.
                let (handle, byte, mapped) = self.bvh_memory(low, high, guard, true);
                NodeAt::Memory {
                    handle,
                    byte,
                    low,
                    high,
                    mapped,
                }
            }
        };
        let zero = self.s.m.i32(0);
        let gate = self.begin_guarded(guard);
        let head = self.cur;
        let (k4, k6, k7) = (self.s.m.i32(4), self.s.m.i32(6), self.s.m.i32(7));
        let kind = self.s.m.bin(head, Bin::And, pointer, k7);
        let pair = self.s.m.bin(head, Bin::And, pointer, k6);
        let is_box = self.s.m.cmp(head, pred::EQ, pair, k4);
        let is_triangle = self.s.m.cmp(head, pred::IULT, kind, k4);
        let (box_block, leaf_block) = (self.s.m.new_block(), self.s.m.new_block());
        let (triangle_block, join) = (self.s.m.new_block(), self.s.m.new_block());
        self.s
            .m
            .terminate(head, Term::CondBr(is_box, box_block, leaf_block));
        self.s
            .m
            .terminate(leaf_block, Term::CondBr(is_triangle, triangle_block, join));
        self.cur = box_block;
        if super::analysis::bvh_visit_audit() && let NodeAt::Memory { mapped, .. } = at {
            let absent = self.s.m.bool(false);
            let missing = self.s.m.cmp(self.cur, pred::EQ, mapped, absent);
            self.note_bvh_visit(1, at, pointer, missing);
        }
        let boxes = self.bvh_boxes(at, kind, &ray, sort);
        let box_end = self.cur;
        self.s.m.terminate(box_end, Term::Br(join));
        self.cur = triangle_block;
        if super::analysis::bvh_visit_audit() && let NodeAt::Memory { mapped, .. } = at {
            let absent = self.s.m.bool(false);
            let missing = self.s.m.cmp(self.cur, pred::EQ, mapped, absent);
            self.note_bvh_visit(0, at, pointer, missing);
        }
        let triangle = self.bvh_triangle(at, kind, &ray);
        let triangle_end = self.cur;
        self.s.m.terminate(triangle_end, Term::Br(join));
        self.cur = join;
        // Kinds 6 and 7 (an instance, a procedural primitive): the hardware
        // returns 0xFFFFFFFF in all four dwords (AMD GPURT
        // IntersectCommon.hlsl: "User defined node. HW returns -1"); a
        // traversal tells such a node by that answer and handles it itself
        // (an instance: the ray goes into the object's structure).
        let other = [u32::MAX; 4].map(|v| self.s.m.i32(v));
        let i32t = self.s.t.i32;
        let mut results = Vec::with_capacity(4);
        for k in 0..4 {
            let phi = self.s.m.phi(join, i32t);
            self.s.m.set_phi(
                phi,
                vec![
                    (boxes[k], box_end),
                    (triangle[k], triangle_end),
                    (other[k], leaf_block),
                ],
            );
            results.push((phi, zero));
        }
        let results = self.end_guarded(gate, &results);
        for (k, &r) in results.iter().enumerate() {
            self.write(inst, Reg::V(dst + k as u16), r, guard);
        }
        Ok(())
    }

    /// Count active tests and keep the first address in each hash bucket.
    /// Buckets give examples, while separate totals include every lane.
    fn note_bvh_visit(&mut self, event: u32, at: NodeAt, detail: V, condition: V) {
        use crate::emit::{BVH_VISIT_BUCKETS, BVH_VISIT_EVENTS, MEMORY_FAULTS, SLOT_FAULTS};
        let NodeAt::Memory { low, high, .. } = at else { return };
        let scope = self.begin_guarded(Some(condition));
        let c = self.cur;
        let i32t = self.s.t.i32;
        let u = self.s.m.undef(i32t);
        let zero = self.s.m.i32(0);
        let one = self.s.m.i32(1);
        let category = self.s.m.i32(event + 1);
        let counter = self.s.m.i32((MEMORY_FAULTS + event) * 4);
        let faults = self.s.root_uav_handle(SLOT_FAULTS);
        self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78,
            &[faults, zero, counter, u, u, one]);
        let shift = self.s.m.i32(6);
        let block = self.s.m.bin(c, Bin::LShr, low, shift);
        let shift = self.s.m.i32(8);
        let stripe = self.s.m.bin(c, Bin::LShr, block, shift);
        let mixed = self.s.m.bin(c, Bin::Xor, block, stripe);
        let mixed = self.s.m.bin(c, Bin::Xor, mixed, high);
        let factor = self.s.m.i32(31);
        let tag = self.s.m.bin(c, Bin::Mul, category, factor);
        let mixed = self.s.m.bin(c, Bin::Xor, mixed, tag);
        let mask = self.s.m.i32(BVH_VISIT_BUCKETS - 1);
        let bucket = self.s.m.bin(c, Bin::And, mixed, mask);
        let four = self.s.m.i32(4);
        let offset = self.s.m.bin(c, Bin::Shl, bucket, four);
        let table = self.s.m.i32((MEMORY_FAULTS + BVH_VISIT_EVENTS.len() as u32) * 4);
        let byte = self.s.m.bin(c, Bin::Add, table, offset);
        let previous = self.s.op(c, "atomicBinOp.i32", Attr::NoUnwind, i32t, 78,
            &[faults, zero, byte, u, u, one]);
        let first = self.s.m.cmp(c, pred::EQ, previous, zero);
        let sample = self.begin_guarded(Some(first));
        let c = self.cur;
        let address = self.s.m.bin(c, Bin::Add, byte, four);
        // The aligned node address has six spare bits in its low word.
        let packed = self.s.m.bin(c, Bin::Or, low, category);
        let mask = self.s.m.i8(7);
        let align = self.s.m.i32(4);
        self.s.op(c, "rawBufferStore.i32", Attr::NoUnwind, self.s.t.void, 140,
            &[faults, address, u, packed, high, detail, u, mask, align]);
        self.end_guarded(sample, &[]);
        self.end_guarded(scope, &[]);
    }

    /// Title memory at `low`/`high` for a node's bytes: the raw view of the
    /// host copy holding the address and the byte in that view
    /// ([`Lower::memory`]: a page the host has no copy of reads zeros and
    /// is left for the host to fetch, for lanes that run).
    /// `top`: the code is in no branch of the instruction's own, so the loads
    /// that come after it may take the node's page from this look
    /// ([`Lower::memory_near`]).
    fn bvh_memory(&mut self, low: V, high: V, guard: Option<V>, top: bool) -> (V, V, V) {
        #[cfg(test)]
        if let Some((slot, base)) = TEST_MEMORY.get() {
            // The buffer at heap slot `slot` holds the bytes from title
            // address `base` on; any other address reads past its end,
            // which is zeros.
            let c = self.cur;
            let slot = self.s.m.i32(slot);
            let handle = self.s.heap_handle(c, slot, false, false, (11, 0));
            let (base_low, base_high) =
                (self.s.m.i32(base as u32), self.s.m.i32((base >> 32) as u32));
            let at = self.s.m.bin(c, Bin::Sub, low, base_low);
            let in_low = self.s.m.cmp(c, pred::IUGE, low, base_low);
            let in_high = self.s.m.cmp(c, pred::EQ, high, base_high);
            let inside = self.s.m.bin(c, Bin::And, in_low, in_high);
            let outside = self.s.m.i32(0xffff_ff00);
            let at = self.s.m.select(c, inside, at, outside);
            return (handle, at, inside);
        }
        let (handle, byte) = if top {
            self.memory_near(low, high, (low, high), guard)
        } else {
            self.memory(low, high, guard, false)
        };
        let mapped = self.page_there.expect("memory says");
        (handle, byte, mapped)
    }

    /// The 12 dwords of the second 64 bytes of a 128-byte node, and for a
    /// node in title memory whether those bytes have a copy. Goes on in
    /// another block.
    ///
    /// In title memory the second half lies in the first half's 64 KiB page
    /// unless the node begins in the page's last 64 bytes: the same directory
    /// entry, so the same copy, 64 bytes on, and a page that is not there was
    /// noted by the first half's look. Only a node that ends a page is looked
    /// up again (one node in 1,024, in a branch of its own): every other box
    /// node of 128 bytes cost a second look in the directory, a second fault
    /// test and a second view picked by index, with every step of every ray.
    fn bvh_second_words(&mut self, at: NodeAt) -> (Vec<V>, Option<V>) {
        match at {
            NodeAt::Buffer { handle, byte } => {
                let size = self.s.m.i32(64);
                let byte = self.s.m.bin(self.cur, Bin::Add, byte, size);
                (self.bvh_node_words(NodeAt::Buffer { handle, byte }, None, 0, 12), None)
            }
            NodeAt::Memory { low, high, .. } if !crate::emit::memory_near() => {
                // (As it was: `VICTORY_MEMORY_NEAR=0`.)
                let (low, high) = self.address_plus(low, high, 64);
                let (handle, byte, mapped) = self.bvh_memory(low, high, None, false);
                let second = NodeAt::Memory { handle, byte, low, high, mapped };
                (self.bvh_node_words(second, None, 0, 12), Some(mapped))
            }
            NodeAt::Memory { handle, byte, low, high, mapped } => {
                let head = self.cur;
                let (in_page, last_whole, size) = (self.s.m.i32(0xFFFF), self.s.m.i32(0xFF80), self.s.m.i32(64));
                let within = self.s.m.bin(head, Bin::And, low, in_page);
                // The second half ends at `within` + 127: inside the page up
                // to 0xFF80, whether the address is on 64 bytes (a node's
                // always is, [`Lower::bvh_address`]) or not.
                let leaves = self.s.m.cmp(head, pred::IUGT, within, last_whole);
                let (far, near, join) = (self.s.m.new_block(), self.s.m.new_block(), self.s.m.new_block());
                self.s.m.terminate(head, Term::CondBr(leaves, far, near));
                // The same page: the same copy, 64 bytes on.
                self.cur = near;
                let near_byte = self.s.m.bin(near, Bin::Add, byte, size);
                let near_at = NodeAt::Memory { handle, byte: near_byte, low, high, mapped };
                let near_words = self.bvh_node_words(near_at, None, 0, 12);
                let near_end = self.cur;
                self.s.m.terminate(near_end, Term::Br(join));
                // The next page: a place, and a copy, of its own maybe.
                self.cur = far;
                let (far_low, far_high) = self.address_plus(low, high, 64);
                // Every lane in this block runs the instruction.
                let (far_handle, far_byte, far_mapped) = self.bvh_memory(far_low, far_high, None, false);
                let far_at = NodeAt::Memory {
                    handle: far_handle,
                    byte: far_byte,
                    low: far_low,
                    high: far_high,
                    mapped: far_mapped,
                };
                let far_words = self.bvh_node_words(far_at, None, 0, 12);
                let far_end = self.cur;
                self.s.m.terminate(far_end, Term::Br(join));
                self.cur = join;
                let i32t = self.s.t.i32;
                let words = near_words
                    .iter()
                    .zip(&far_words)
                    .map(|(&n, &f)| {
                        let phi = self.s.m.phi(join, i32t);
                        self.s.m.set_phi(phi, vec![(n, near_end), (f, far_end)]);
                        phi
                    })
                    .collect();
                let i1t = self.s.m.type_of(mapped);
                let there = self.s.m.phi(join, i1t);
                self.s.m.set_phi(there, vec![(mapped, near_end), (far_mapped, far_end)]);
                (words, Some(there))
            }
        }
    }

    /// `count` dwords of 64 bytes of a node from their byte `base` + `offset`
    /// (`base` computed, `offset` fixed), read four at a time.
    fn bvh_node_words(&mut self, at: NodeAt, base: Option<V>, offset: u32, count: u32) -> Vec<V> {
        let (undef, align) = (self.s.m.undef(self.s.t.i32), self.s.m.i32(4));
        let (handle, start_byte) = match at {
            NodeAt::Buffer { handle, byte } | NodeAt::Memory { handle, byte, .. } => (handle, byte),
        };
        let mut out = Vec::with_capacity(count as usize);
        for start in (0..count).step_by(4) {
            let n = (count - start).min(4);
            let node_byte = offset + 4 * start;
            let mut byte = start_byte;
            let c = self.cur;
            if let Some(b) = base {
                byte = self.s.m.bin(c, Bin::Add, byte, b);
            }
            let k = self.s.m.i32(node_byte);
            let byte = self.s.m.bin(c, Bin::Add, byte, k);
            let mask = self.s.m.i8((1u8 << n) - 1);
            let r = self.s.op(
                c,
                "rawBufferLoad.f32",
                Attr::ReadOnly,
                self.s.t.res_ret,
                139,
                &[handle, byte, undef, mask, align],
            );
            for k in 0..n {
                let f = self.s.m.extract(c, r, k);
                out.push(self.as_int(f));
            }
        }
        out
    }

    /// The node's title address, [`bvh::node_address`]: the descriptor's
    /// base (dword 0 and the low byte of dword 1, in 256-byte units) plus
    /// `(pointer >> 3) << 6`.
    fn bvh_address(&mut self, word0: V, word1: V, pointer: V, pointer_high: Option<V>) -> (V, V) {
        let c = self.cur;
        let i64t = self.s.m.int(64);
        let (zero, byte) = (self.s.m.i32(0), self.s.m.i32(0xff));
        let base_high = self.s.m.bin(c, Bin::And, word1, byte);
        let base = self.join64(word0, base_high);
        let k8 = self.s.m.int_const(i64t, 8);
        let base = self.s.m.bin(c, Bin::Shl, base, k8);
        let p = self.join64(pointer, pointer_high.unwrap_or(zero));
        let (k3, k6) = (self.s.m.int_const(i64t, 3), self.s.m.int_const(i64t, 6));
        let p = self.s.m.bin(c, Bin::LShr, p, k3);
        let p = self.s.m.bin(c, Bin::Shl, p, k6);
        let a = self.s.m.bin(c, Bin::Add, base, p);
        self.s.flags |= flags::INT64;
        self.split64(a)
    }

    /// The box test ([`bvh::boxes`]): four result dwords. Starts in the
    /// current block and leaves `self.cur` at the block it ends in.
    fn bvh_boxes(&mut self, at: NodeAt, kind: V, ray: &Ray, sort: bool) -> [V; 4] {
        let head = self.cur;
        let children = self.bvh_node_words(at, None, 0, 4);
        let k5 = self.s.m.i32(5);
        let wide = self.s.m.cmp(head, pred::EQ, kind, k5);
        let (wide_block, half_block) = (self.s.m.new_block(), self.s.m.new_block());
        let join = self.s.m.new_block();
        self.s
            .m
            .terminate(head, Term::CondBr(wide, wide_block, half_block));
        // 32-bit floats: 24 dwords from byte 16.
        self.cur = wide_block;
        let k16 = self.s.m.i32(16);
        let mut words = self.bvh_node_words(at, None, 16, 12);
        let (second, second_there) = self.bvh_second_words(at);
        words.extend(second);
        let floats: Vec<V> = words.iter().map(|&w| self.as_float(w)).collect();
        // (The look for the second half goes on in another block.)
        let wide_block = self.cur;
        self.s.m.terminate(wide_block, Term::Br(join));
        // 16-bit floats: 24 halves in 12 dwords from byte 16, the low half
        // of a dword first.
        self.cur = half_block;
        let words = self.bvh_node_words(at, None, 16, 12);
        let f32t = self.s.t.f32;
        let mut halves = Vec::with_capacity(24);
        for n in 0..24 {
            let mut h = words[n / 2];
            if n % 2 == 1 {
                h = self.s.m.bin(half_block, Bin::LShr, h, k16);
            }
            // The conversion reads the low 16 bits.
            halves.push(self.s.op(
                half_block,
                "legacyF16ToF32",
                Attr::ReadNone,
                f32t,
                131,
                &[h],
            ));
        }
        self.s.m.terminate(half_block, Term::Br(join));
        self.cur = join;
        // A page that is not there reads zeros, which are a child and a box:
        // no child of it is hit. (The last two boxes of a 128-byte node are in
        // its second half.)
        let there = match (at, second_there) {
            (NodeAt::Memory { mapped: first, .. }, Some(last)) => {
                let i1t = self.s.m.type_of(first);
                let mapped = self.s.m.phi(join, i1t);
                self.s
                    .m
                    .set_phi(mapped, vec![(last, wide_block), (first, half_block)]);
                let both = self.s.m.bin(join, Bin::And, first, mapped);
                Some([first, first, both, both])
            }
            _ => None,
        };
        let mut coords = Vec::with_capacity(24);
        for n in 0..24 {
            let phi = self.s.m.phi(join, f32t);
            self.s
                .m
                .set_phi(phi, vec![(floats[n], wide_block), (halves[n], half_block)]);
            coords.push(phi);
        }
        // The inverse direction held finite ([`bvh::boxes`]).
        let (most, least) = (
            self.s.m.f32(f32::MAX.to_bits()),
            self.s.m.f32((-f32::MAX).to_bits()),
        );
        let inverse = ray.inverse.map(|x| {
            let x = self.binary(35, x, least);
            self.binary(36, x, most)
        });
        let c = join;
        let (none, infinity, fzero) = (
            self.s.m.i32(bvh::NONE),
            self.s.m.f32(f32::INFINITY.to_bits()),
            self.s.m.f32(0),
        );
        let mut ids = [none; 4];
        let mut distances = [infinity; 4];
        let mut hits = [none; 4];
        for n in 0..4 {
            let bx = &coords[6 * n..6 * n + 6];
            let (mut near, mut far) = ([fzero; 3], [fzero; 3]);
            for a in 0..3 {
                let low = self.s.m.bin(c, Bin::Sub, bx[a], ray.origin[a]);
                let low = self.s.m.bin(c, Bin::Mul, low, inverse[a]);
                let high = self.s.m.bin(c, Bin::Sub, bx[3 + a], ray.origin[a]);
                let high = self.s.m.bin(c, Bin::Mul, high, inverse[a]);
                near[a] = self.binary(36, low, high);
                far[a] = self.binary(35, low, high);
            }
            let enter = self.binary(35, near[0], near[1]);
            let enter = self.binary(35, enter, near[2]);
            let leave = self.binary(36, far[0], far[1]);
            let leave = self.binary(36, leave, far[2]);
            let from = self.binary(35, enter, fzero);
            // Ordered compares: a NaN anywhere is a miss.
            let through = self.s.m.cmp(c, pred::OGE, leave, from);
            let before = self.s.m.cmp(c, pred::OLT, enter, ray.extent);
            let off = self.is_nan_f32(bx[0]);
            let on = self.s.m.bool(true);
            let on = self.s.m.bin(c, Bin::Xor, off, on);
            let hit = self.s.m.bin(c, Bin::And, through, before);
            let hit = self.s.m.bin(c, Bin::And, hit, on);
            let child = self.s.m.cmp(c, pred::NE, children[n], none);
            let hit = self.s.m.bin(c, Bin::And, hit, child);
            let hit = match there {
                Some(there) => self.s.m.bin(c, Bin::And, hit, there[n]),
                None => hit,
            };
            ids[n] = self.s.m.select(c, hit, children[n], none);
            distances[n] = self.s.m.select(c, hit, enter, infinity);
            hits[n] = hit;
        }
        if sort {
            for (a, b) in [(0, 1), (2, 3), (0, 2), (1, 3), (1, 2)] {
                let swap = self.s.m.cmp(c, pred::OLT, distances[b], distances[a]);
                let (da, db) = (distances[a], distances[b]);
                distances[a] = self.s.m.select(c, swap, db, da);
                distances[b] = self.s.m.select(c, swap, da, db);
                let (ia, ib) = (ids[a], ids[b]);
                ids[a] = self.s.m.select(c, swap, ib, ia);
                ids[b] = self.s.m.select(c, swap, ia, ib);
            }
        }
        if super::analysis::bvh_visit_audit() && let NodeAt::Memory { mapped, .. } = at {
            for n in 0..4 {
                let c = self.cur;
                let present = self.s.m.cmp(c, pred::NE, children[n], none);
                let present = self.s.m.bin(c, Bin::And, present, mapped);
                let mut zero_bounds = present;
                for &coordinate in &coords[6 * n..6 * n + 6] {
                    let zero = self.s.m.cmp(c, pred::OEQ, coordinate, fzero);
                    zero_bounds = self.s.m.bin(c, Bin::And, zero_bounds, zero);
                }
                let zero_returned = self.s.m.bin(c, Bin::And, zero_bounds, hits[n]);
                self.note_bvh_visit(2, at, children[n], zero_bounds);
                self.note_bvh_visit(3, at, children[n], zero_returned);
                for earlier in 0..n {
                    let c = self.cur;
                    let mask = self.s.m.i32(0x1fff_ffff);
                    let left = self.s.m.bin(c, Bin::And, children[earlier], mask);
                    let right = self.s.m.bin(c, Bin::And, children[n], mask);
                    let same = self.s.m.cmp(c, pred::EQ, left, right);
                    let other = self.s.m.cmp(c, pred::NE, children[earlier], none);
                    let valid = self.s.m.bin(c, Bin::And, present, other);
                    let duplicate = self.s.m.bin(c, Bin::And, same, valid);
                    let returned = self.s.m.bin(c, Bin::And, hits[n], hits[earlier]);
                    let returned = self.s.m.bin(c, Bin::And, returned, duplicate);
                    self.note_bvh_visit(4, at, children[n], duplicate);
                    self.note_bvh_visit(5, at, children[n], returned);
                }
            }
        }
        ids
    }

    /// The triangle test ([`bvh::triangle`] of [`bvh::triangle_vertices`]):
    /// four result dwords, made in the current block.
    fn bvh_triangle(&mut self, at: NodeAt, kind: V, ray: &Ray) -> [V; 4] {
        let c = self.cur;
        let k = |l: &mut Self, v: u32| l.s.m.i32(v);
        // The triangle's byte of the dword at byte 60: which of its
        // vertices barycentric I and J weigh.
        let id = self.bvh_node_words(at, None, 60, 1)[0];
        let (k2, k3, k12, k15) = (k(self, 2), k(self, 3), k(self, 12), k(self, 15));
        let shift = self.s.m.bin(c, Bin::Shl, kind, k3);
        let id = self.s.m.bin(c, Bin::LShr, id, shift);
        let i = self.s.m.bin(c, Bin::And, id, k3);
        let j = self.s.m.bin(c, Bin::LShr, id, k2);
        let j = self.s.m.bin(c, Bin::And, j, k3);
        let first = self.s.m.bin(c, Bin::Sub, k3, i);
        let first = self.s.m.bin(c, Bin::Sub, first, j);
        let first = self.s.m.bin(c, Bin::And, first, k3);
        // The node's vertices the triangle is made of, four bits each.
        let (k0, k1) = (k(self, 0), k(self, 1));
        let maps: [V; 4] = std::array::from_fn(|n| k(self, bvh::vertex_map(n as u32)));
        let (is0, is1, is2) = (
            self.s.m.cmp(c, pred::EQ, kind, k0),
            self.s.m.cmp(c, pred::EQ, kind, k1),
            self.s.m.cmp(c, pred::EQ, kind, k2),
        );
        let map = self.s.m.select(c, is2, maps[2], maps[3]);
        let map = self.s.m.select(c, is1, maps[1], map);
        let map = self.s.m.select(c, is0, maps[0], map);
        let mut raw = [[i; 3]; 3];
        let relative = [(0, first), (1, i), (2, j)].map(|(index, n)| {
            let nibble = self.s.m.bin(c, Bin::Shl, n, k2);
            let vertex = self.s.m.bin(c, Bin::LShr, map, nibble);
            let vertex = self.s.m.bin(c, Bin::And, vertex, k15);
            let byte = self.s.m.bin(c, Bin::Mul, vertex, k12);
            let words = self.bvh_node_words(at, Some(byte), 0, 3);
            raw[index].copy_from_slice(&words);
            std::array::from_fn(|a| {
                let f = self.as_float(words[a]);
                self.s.m.bin(c, Bin::Sub, f, ray.origin[a])
            })
        });
        let result = triangle(&mut self.s, c, relative, ray.direction, ray.inverse);
        if super::analysis::bvh_visit_audit() && let NodeAt::Memory { mapped, .. } = at {
            let same = self.s.m.cmp(c, pred::EQ, i, j);
            let i3 = self.s.m.cmp(c, pred::EQ, i, k3);
            let j3 = self.s.m.cmp(c, pred::EQ, j, k3);
            let invalid = self.s.m.bin(c, Bin::Or, same, i3);
            let invalid = self.s.m.bin(c, Bin::Or, invalid, j3);
            let invalid = self.s.m.bin(c, Bin::And, invalid, mapped);
            let mut infinite = self.s.m.bool(false);
            let magnitude = self.s.m.i32(0x7fff_ffff);
            let infinity = self.s.m.i32(f32::INFINITY.to_bits());
            for word in raw.into_iter().flatten() {
                let abs = self.s.m.bin(c, Bin::And, word, magnitude);
                let is_infinite = self.s.m.cmp(c, pred::EQ, abs, infinity);
                infinite = self.s.m.bin(c, Bin::Or, infinite, is_infinite);
            }
            let infinite = self.s.m.bin(c, Bin::And, infinite, mapped);
            let mut hit = self.s.m.bool(false);
            for (word, miss) in result.into_iter().zip(bvh::MISS) {
                let miss = self.s.m.i32(miss.to_bits());
                let differs = self.s.m.cmp(c, pred::NE, word, miss);
                hit = self.s.m.bin(c, Bin::Or, hit, differs);
            }
            let invalid_hit = self.s.m.bin(c, Bin::And, invalid, hit);
            let infinite_hit = self.s.m.bin(c, Bin::And, infinite, hit);
            self.note_bvh_visit(6, at, id, invalid);
            self.note_bvh_visit(7, at, id, invalid_hit);
            self.note_bvh_visit(8, at, id, infinite);
            self.note_bvh_visit(9, at, id, infinite_hit);
        }
        result
    }
}

/// Watertight triangle test with vertices relative to the ray origin and
/// in barycentric order. Returns the same four dwords as the node test.
pub(in crate::emit) fn triangle(
    s: &mut Shader, c: usize, p: [[V; 3]; 3], direction: [V; 3], inverse: [V; 3],
) -> [V; 4] {
    // The ray's largest axis z, and x and y after it in an order that
    // keeps the winding.
    let fzero = s.m.f32(0);
    let size = direction.map(|d| s.op(c, "unary.f32", Attr::ReadNone, s.t.f32, 6, &[d]));
    let xy = s.m.cmp(c, pred::OGE, size[0], size[1]);
    let xz = s.m.cmp(c, pred::OGE, size[0], size[2]);
    let yz = s.m.cmp(c, pred::OGE, size[1], size[2]);
    let z0 = s.m.bin(c, Bin::And, xy, xz);
    let on = s.m.bool(true);
    let not_xy = s.m.bin(c, Bin::Xor, xy, on);
    let z1 = s.m.bin(c, Bin::And, not_xy, yz);
    // Component (kz + n) % 3 of `q`.
    let pick = |s: &mut Shader, q: [V; 3], n: usize| {
        let rest = s.m.select(c, z1, q[(1 + n) % 3], q[(2 + n) % 3]);
        s.m.select(c, z0, q[n % 3], rest)
    };
    let dz = pick(s, direction, 0);
    let backwards = s.m.cmp(c, pred::OLT, dz, fzero);
    // (x, y, z) of `q`: the two after the largest axis, swapped for a
    // ray that runs backwards along it.
    let axes = |s: &mut Shader, q: [V; 3]| {
        let (x, y) = (pick(s, q, 1), pick(s, q, 2));
        [
            s.m.select(c, backwards, y, x),
            s.m.select(c, backwards, x, y),
            pick(s, q, 0),
        ]
    };
    let d = axes(s, direction);
    let sz = pick(s, inverse, 0);
    let sx = s.m.bin(c, Bin::Mul, d[0], sz);
    let sy = s.m.bin(c, Bin::Mul, d[1], sz);
    let [(ax, ay, az), (bx, by, bz), (cx, cy, cz)] = p.map(|r| {
        let r = axes(s, r);
        let x = s.m.bin(c, Bin::Mul, sx, r[2]);
        let x = s.m.bin(c, Bin::Sub, r[0], x);
        let y = s.m.bin(c, Bin::Mul, sy, r[2]);
        let y = s.m.bin(c, Bin::Sub, r[1], y);
        let z = s.m.bin(c, Bin::Mul, sz, r[2]);
        (x, y, z)
    });
    // p * q - r * s.
    let cross = |s: &mut Shader, p: V, q: V, r: V, t: V| {
        let a = s.m.bin(c, Bin::Mul, p, q);
        let b = s.m.bin(c, Bin::Mul, r, t);
        s.m.bin(c, Bin::Sub, a, b)
    };
    let u = cross(s, cx, by, cy, bx);
    let v = cross(s, ax, cy, ay, cx);
    let w = cross(s, bx, ay, by, ax);
    let any = |s: &mut Shader, p: u8| {
        let a = s.m.cmp(c, p, u, fzero);
        let b = s.m.cmp(c, p, v, fzero);
        let d = s.m.cmp(c, p, w, fzero);
        let a = s.m.bin(c, Bin::Or, a, b);
        s.m.bin(c, Bin::Or, a, d)
    };
    let behind = any(s, pred::OLT);
    let before = any(s, pred::OGT);
    let outside = s.m.bin(c, Bin::And, behind, before);
    let inside = s.m.bin(c, Bin::Xor, outside, on);
    let det = s.m.bin(c, Bin::Add, v, w);
    let det = s.m.bin(c, Bin::Add, u, det);
    let t = s.m.bin(c, Bin::Mul, u, az);
    let t2 = s.m.bin(c, Bin::Mul, v, bz);
    let t = s.m.bin(c, Bin::Add, t, t2);
    let t2 = s.m.bin(c, Bin::Mul, w, cz);
    let t = s.m.bin(c, Bin::Add, t, t2);
    // The distance is not negative: the numerator has the
    // denominator's sign (or is 0). Ordered compares: a denominator
    // of 0 or a NaN is a miss.
    let front = s.m.cmp(c, pred::OGT, det, fzero);
    let front_ahead = s.m.cmp(c, pred::OGE, t, fzero);
    let front = s.m.bin(c, Bin::And, front, front_ahead);
    let back = s.m.cmp(c, pred::OLT, det, fzero);
    let back_ahead = s.m.cmp(c, pred::OLE, t, fzero);
    let back = s.m.bin(c, Bin::And, back, back_ahead);
    let ahead = s.m.bin(c, Bin::Or, front, back);
    let hit = s.m.bin(c, Bin::And, inside, ahead);
    let miss = bvh::MISS.map(|f| s.m.f32(f.to_bits()));
    let out = [t, det, v, w];
    std::array::from_fn(|n| {
        let f = s.m.select(c, hit, out[n], miss[n]);
        s.m.cast(c, Cast::Bitcast, f, s.t.i32)
    })
}
