//! Constant buffers read as constant buffers with GPU-resolved descriptors
//! (`shader::constant_windows`): a scalar load of a constant buffer view the
//! program takes from a table or the view heap, at a constant offset, is a
//! `cbufferLoadLegacy` of the constant buffer window the host keeps after
//! the span view the record names, not a raw load of the span.
//!
//! On the host (an RTX 5090, `re-engine/gpu/bench`) a uniform raw `Load4` of
//! a heap view took 1.14 ms where a constant buffer row took 0.50: raw loads
//! go through the texture path, constant buffer rows through the constant
//! cache. The console reads these with `s_buffer_load_dword*` through its
//! scalar cache.

use super::*;
use crate::emit::shader::{CBV_WINDOW_BYTES, CBV_WINDOW_SHIFT, RECORD_BIAS, RECORD_INDEX, RECORD_LAST};

impl Lower<'_> {
    /// The `count` dwords from byte `offset` on of the constant buffer view
    /// `src` (a table's, or one the program picks from the view heap), read
    /// through its constant buffer window ([`super::super::shader::constant_windows`]),
    /// in the current block; `None` to read them otherwise (as raw bytes):
    /// the switch off, a view not named by a heap record, or an offset the
    /// window may not reach. `held`: memory that holds still, the rows are
    /// noted so (`Module::invariant`).
    ///
    /// The record gives the span view's index, the title view's first byte
    /// in the span (its bias) and the view's last byte. The window is
    /// `bias >> CBV_WINDOW_SHIFT`, slot `index + 1 + window`; the title
    /// view's first row in it `(bias & mask) >> 4`, below
    /// `1 << (CBV_WINDOW_SHIFT - 4)`, so a dword below
    /// `1 << CBV_WINDOW_SHIFT` lies in the window's 4,096 rows. A record the
    /// host has no span for (index 0, the null view) reads the null view.
    /// A dword past the title view's last byte reads 0, as on the console.
    pub(super) fn constant_window_dwords(
        &mut self,
        src: &Source,
        offset: u32,
        count: u32,
        held: bool,
    ) -> Result<Option<Vec<V>>, Why> {
        use crate::emit::shader::{constant_windows, gpu_descriptors};
        if !constant_windows() || !gpu_descriptors() || offset % 4 != 0 {
            return Ok(None);
        }
        // (the window's rows reach `CBV_WINDOW_BYTES - (1 << CBV_WINDOW_SHIFT)` past its view's first)
        let reach = CBV_WINDOW_BYTES - (1 << CBV_WINDOW_SHIFT);
        if offset.checked_add(4 * count).is_none_or(|end| end > reach) {
            return Ok(None);
        }
        let &Source::Loaded { load, first } = src else {
            return Ok(None);
        };
        let root = self.scalar.get(&load).and_then(|a| self.x.native.layout.get(a.param)).map(|p| p.root);
        if !matches!(root, Some(RootType::Table | RootType::ResourceHeap)) {
            return Ok(None);
        }
        let (h, row0, last) = self.constant_window(load, first)?;
        let c = self.cur;
        let mut rows: HashMap<u32, V> = HashMap::new();
        let zero = self.s.m.i32(0);
        let mut out = Vec::with_capacity(count as usize);
        for k in 0..count {
            let byte = offset + 4 * k;
            let row = match rows.get(&(byte >> 4)) {
                Some(&r) => r,
                None => {
                    let n = self.s.m.i32(byte >> 4);
                    let at = self.s.m.bin(c, Bin::Add, row0, n);
                    let r = self.s.op(c, "cbufferLoadLegacy.i32", Attr::ReadOnly, self.s.t.cbuf_ret, 59, &[h, at]);
                    if held {
                        self.s.m.invariant(r);
                    }
                    rows.insert(byte >> 4, r);
                    r
                }
            };
            let x = self.s.m.extract(c, row, (byte >> 2) & 3);
            // Past the title view's last byte: 0 (as `HeapWindow` gives raw reads).
            let b = self.s.m.i32(byte);
            let inside = self.s.m.cmp(c, pred::IULE, b, last);
            out.push(self.s.m.select(c, inside, x, zero));
        }
        Ok(Some(out))
    }

    /// The handle of the constant buffer window of the view the scalar load
    /// at `load` reads at dword `first` (a heap record), the title view's
    /// first row in it, and its last byte; made in the current block, once
    /// per block and site.
    fn constant_window(&mut self, load: Site, first: u8) -> Result<(V, V, V), Why> {
        // (a key no other handle takes: the constant buffer kind with the window's size)
        let key = (self.cur, load, first, (false, true), (13, CBV_WINDOW_BYTES | 1));
        if let Some(&h) = self.handles.get(&key)
            && let Some(&(row0, last)) = self.windows.get(&h)
        {
            return Ok((h, row0, last));
        }
        let slot = self.heap_index(load, first, false)?;
        let c = self.cur;
        let index = self.record_word(slot, RECORD_INDEX);
        let bias = self.record_word(slot, RECORD_BIAS);
        let last = self.record_word(slot, RECORD_LAST);
        let (shift, one, zero) = (self.s.m.i32(CBV_WINDOW_SHIFT), self.s.m.i32(1), self.s.m.i32(0));
        let window = self.s.m.bin(c, Bin::LShr, bias, shift);
        let after = self.s.m.bin(c, Bin::Add, index, one);
        let at = self.s.m.bin(c, Bin::Add, after, window);
        // (no span: the null view at slot 0, whatever follows it)
        let none = self.s.m.cmp(c, pred::EQ, index, zero);
        let at = self.s.m.select(c, none, zero, at);
        let h = self.s.heap_handle_at(c, at, false, false, (13, CBV_WINDOW_BYTES), false);
        let (rows, four) = (self.s.m.i32(((1 << CBV_WINDOW_SHIFT) - 1) & !15), self.s.m.i32(4));
        let inside = self.s.m.bin(c, Bin::And, bias, rows);
        let row0 = self.s.m.bin(c, Bin::LShr, inside, four);
        self.handles.insert(key, h);
        self.windows.insert(h, (row0, last));
        Ok((h, row0, last))
    }
}
