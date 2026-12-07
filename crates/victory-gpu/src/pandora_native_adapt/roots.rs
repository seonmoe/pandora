//! Root parameters of the console engine's programs and how they map to R1's [`RootLayout`].
//!
//! The engine indexes the console root signature (a D3D12 root signature object: compute program
//! `+0x118`, graphics PSO pairs) with fixed per-program bytes and binds everything in the two
//! preparation routines: compute `+0x248C2A0` (graphics-mode context; `+0x248C6B0` in the compute
//! mode), graphics `+0x32130` (called from the draw prep `+0x32520`). Both read their dirty bits
//! from the per-point pending words the leaves split out of `ctx+0x20` (`ctx+0x12520` graphics,
//! `ctx+0x12528` compute; dispatch leaf `+0x56A20`).
//!
//! | Root kind | Compute (program record) | Graphics (record at `ctx+0x12328`) | Values |
//! |---|---|---|---|
//! | 4 recipe tables | root bytes `+0x108..+0x10B`, recipes `+0xE8..+0x100` | root bytes `+0x50..+0x53`, recipes `+0x30..+0x48` | lane dirty `0x1011 << lane`; rebind bit 17 (compute) / 16 (graphics); handle = ring offset + `+0x75E73B0` |
//! | root SRVs (by VA) | first root `+0x110`, count `+0x111` | first `+0x58`, count `+0x59` | bit 36; VAs `ctx+0xDAC0` (compute), `ctx+0xDA40` (graphics) |
//! | root UAVs (by VA) | first root `+0x112`, count `+0x113` | first `+0x5A`, count `+0x5B` | bit 37; VAs `ctx+0xDB00` (compute), `ctx+0xDA80` (graphics) |
//! | root constants | root `+0x10E`, dwords `+0x10F` | root `+0x56`, dwords `+0x57` | bit 38; words from dword 0 |
//!
//! Constants storage: compute words at `subobject+0x34E20` (A `ctx+0x47120`, B `ctx+0x475A0`),
//! written by the facade slots `+0x068..+0x088` through `+0x4E96590` / `+0x4E89380`
//! (compare-and-copy at `4 * dwordOffset`, set bit 38 on change); graphics words at
//! `ctx+0x47A48`, written by the direct setter `+0x4DA1210` (43 callers, not on the facade).
//! The compute prep sends `SetComputeRoot32BitConstants(root, count, words, 0)` (list `+0x138`),
//! the graphics prep `SetGraphicsRoot32BitConstants` (list `+0x140`).

use crate::pandora_native_rec::{BindPoint, RootParam};

/// Pending-word bits (`ctx+0x20`, split into `ctx+0x12520/+0x12528`).
pub mod pending {
    /// S bank lane `l`: `1 << l`, U: `0x10 << l`, C: `0x1000 << l`; a table needs a rewrite
    /// when `(pending >> lane) & 0x1011` is set.
    pub const LANE_MASK: u64 = 0x1011;
    pub const GRAPHICS_TABLE_REBIND: u64 = 1 << 16;
    pub const COMPUTE_TABLE_REBIND: u64 = 1 << 17;
    pub const ROOT_SRVS: u64 = 1 << 36;
    pub const ROOT_UAVS: u64 = 1 << 37;
    pub const ROOT_CONSTANTS: u64 = 1 << 38;
    /// The pre-dispatch callback at `ctx+0x122C0` runs when either is set.
    pub const CALLBACK: u64 = 0x300_0000_0000;
    /// What a program change marks when either program is null (`+0x5161CF0`).
    pub const FULL: u64 = 0x70_0002_F0FF;

    /// Lanes (bit per lane) whose tables need a rewrite.
    pub fn dirty_lanes(pending: u64) -> u8 {
        (0..4).filter(|l| (pending >> l) & LANE_MASK != 0).fold(0, |m, l| m | 1 << l)
    }
}

/// The root parameter numbers one program uses, as the engine reads them.
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct ProgramRoots {
    /// Root parameter of each recipe lane (0xFF unused).
    pub tables: [u8; 4],
    pub constants: Option<(u8, u8)>,
    /// First root parameter and count of the root SRVs.
    pub srvs: (u8, u8),
    pub uavs: (u8, u8),
}

impl ProgramRoots {
    /// From the compute program record's bytes `+0x108..+0x114` (`bytes[0]` = `+0x108`).
    pub fn compute(bytes: &[u8; 12]) -> Self {
        Self::from_fields([bytes[0], bytes[1], bytes[2], bytes[3]], bytes[6], bytes[7], (bytes[8], bytes[9]), (bytes[10], bytes[11]))
    }

    /// From the graphics record's bytes `+0x50..+0x5C` (`bytes[0]` = `+0x50`).
    pub fn graphics(bytes: &[u8; 12]) -> Self {
        Self::from_fields([bytes[0], bytes[1], bytes[2], bytes[3]], bytes[6], bytes[7], (bytes[8], bytes[9]), (bytes[10], bytes[11]))
    }

    fn from_fields(tables: [u8; 4], const_root: u8, const_words: u8, srvs: (u8, u8), uavs: (u8, u8)) -> Self {
        Self { tables, constants: (const_words != 0).then_some((const_root, const_words)), srvs, uavs }
    }

    /// The host root parameters in the console's numbering (a host root signature mirrors the
    /// console one, so indices are the same). `None` where this program sets nothing (the root
    /// signature blob decides; the adaptor never writes it). Errors on two kinds claiming one
    /// index, which would make R1 bind a wrong argument.
    pub fn layout(&self) -> Result<Vec<Option<RootParam>>, String> {
        let mut out: Vec<Option<RootParam>> = Vec::new();
        let mut put = |index: u8, p: RootParam| -> Result<(), String> {
            let i = usize::from(index);
            if i >= 64 {
                return Err(format!("root parameter {i} out of range"));
            }
            if out.len() <= i {
                out.resize(i + 1, None);
            }
            match out[i] {
                Some(old) if old != p => Err(format!("root parameter {i} is both {old:?} and {p:?}")),
                _ => {
                    out[i] = Some(p);
                    Ok(())
                }
            }
        };
        for &t in &self.tables {
            if t != 0xFF {
                put(t, RootParam::Table)?;
            }
        }
        if let Some((root, words)) = self.constants {
            put(root, RootParam::Constants { words: u32::from(words) })?;
        }
        for k in 0..self.srvs.1 {
            put(self.srvs.0.wrapping_add(k), RootParam::Srv)?;
        }
        for k in 0..self.uavs.1 {
            put(self.uavs.0.wrapping_add(k), RootParam::Uav)?;
        }
        Ok(out)
    }

    /// Whether `params` (a host [`RootLayout`](crate::pandora_native_rec::RootLayout)'s) agrees with
    /// this program at every index the program sets.
    pub fn agrees_with(&self, params: &[RootParam]) -> bool {
        self.layout().is_ok_and(|l| l.iter().enumerate().all(|(i, p)| p.is_none_or(|p| params.get(i) == Some(&p))))
    }
}

/// Byte offsets of the root VA arrays in a context (8 bytes per root view).
pub fn root_va_array(point: BindPoint, uav: bool) -> usize {
    match (point, uav) {
        (BindPoint::Graphics, false) => 0xDA40,
        (BindPoint::Graphics, true) => 0xDA80,
        (BindPoint::Compute, false) => 0xDAC0,
        (BindPoint::Compute, true) => 0xDB00,
    }
}

/// Offsets of the two recorder subobjects in a context (A: compute-mode contexts, `mode == 0`;
/// B: graphics-mode contexts) and of the constants arrays.
pub mod layout {
    pub const SUBOBJECT_A: usize = 0x12300;
    pub const SUBOBJECT_B: usize = 0x12780;
    /// Compute root constants, relative to a subobject.
    pub const COMPUTE_CONSTANTS: usize = 0x34E20;
    /// Graphics root constants, relative to the context.
    pub const GRAPHICS_CONSTANTS: usize = 0x47A48;
    /// The context mode byte (0 compute, 1/2 graphics; mode 3 traps).
    pub const MODE: usize = 0x12295;
    /// Texture state tracking on (== 1); set by facade `+0x048`. Off: texture transitions are
    /// dropped by the engine.
    pub const TRACKING: usize = 0x1220C;
    pub const CONTEXT_ID: usize = 0x12190;
    pub const CONTEXT_EPOCH: usize = 0x12194;
    /// Pending word.
    pub const PENDING: usize = 0x20;
}

/// The engine's root constants shadow for one point: compare-and-copy writes at a dword offset
/// (`+0x4E96590` / `+0x4DA1210`: an equal write marks nothing), and the words the prep sends.
#[derive(Clone, Debug, Default)]
pub struct ConstantShadow {
    words: Vec<u32>,
    pub dirty: bool,
}

impl ConstantShadow {
    /// A write of `src` at `offset` dwords; returns whether anything changed (the engine sets
    /// pending bit 38 then).
    pub fn write(&mut self, offset: u32, src: &[u32]) -> bool {
        let at = offset as usize;
        if self.words.len() < at + src.len() {
            self.words.resize(at + src.len(), 0);
        }
        let changed = self.words[at..at + src.len()] != *src;
        if changed {
            self.words[at..at + src.len()].copy_from_slice(src);
            self.dirty = true;
        }
        changed
    }

    /// The words the prep sends for a program with `count` constant dwords (from dword 0); clears
    /// the dirty flag. R1 call: `set_root_constants(point, root, 0, words)`.
    pub fn flush(&mut self, count: u8) -> Vec<u32> {
        self.dirty = false;
        let mut w = self.words.clone();
        w.resize(usize::from(count), 0);
        w
    }

    /// The engine's reset (`+0x4E89D00`/`+0x4E8A520`: the first 16 words are zeroed).
    pub fn reset(&mut self) {
        for w in self.words.iter_mut().take(16) {
            *w = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn program_bytes_map_to_a_host_root_layout() {
        // A compute program: lanes 0 and 2 at roots 1 and 2, constants at root 0 (4 words), two
        // root SRVs from root 3, one UAV at root 5.
        let bytes = [1, 0xFF, 2, 0xFF, 0, 0, 0, 4, 3, 2, 5, 1];
        let p = ProgramRoots::compute(&bytes);
        assert_eq!(p.constants, Some((0, 4)));
        let l = p.layout().unwrap();
        assert_eq!(
            l,
            vec![
                Some(RootParam::Constants { words: 4 }),
                Some(RootParam::Table),
                Some(RootParam::Table),
                Some(RootParam::Srv),
                Some(RootParam::Srv),
                Some(RootParam::Uav),
            ]
        );
        let host = [RootParam::Constants { words: 4 }, RootParam::Table, RootParam::Table, RootParam::Srv, RootParam::Srv, RootParam::Uav, RootParam::Table];
        assert!(p.agrees_with(&host));
        assert!(!p.agrees_with(&host[..5]));
        // No constants: count 0 means none even with a root byte.
        let g = ProgramRoots::graphics(&[0, 1, 0xFF, 0xFF, 0, 0, 7, 0, 0, 0, 0, 0]);
        assert_eq!(g.constants, None);
        assert_eq!(g.layout().unwrap(), vec![Some(RootParam::Table), Some(RootParam::Table)]);
        // Overlap is refused.
        let bad = ProgramRoots::compute(&[0, 0xFF, 0xFF, 0xFF, 0, 0, 0, 2, 0, 0, 0, 0]);
        assert!(bad.layout().is_err());
    }

    #[test]
    fn pending_lanes_and_the_constant_shadow() {
        assert_eq!(pending::dirty_lanes(0x1), 1);
        assert_eq!(pending::dirty_lanes(0x20), 2, "U lane 1");
        assert_eq!(pending::dirty_lanes(0x8000), 8, "C lane 3");
        assert_eq!(pending::dirty_lanes(pending::FULL), 0xF);
        let mut s = ConstantShadow::default();
        assert!(s.write(0, &[1, 2, 3, 4]));
        assert!(!s.write(1, &[2, 3]), "an equal write changes nothing");
        assert!(s.write(2, &[9]));
        assert_eq!(s.flush(4), vec![1, 2, 9, 4]);
        assert!(!s.dirty);
        assert_eq!(s.flush(6), vec![1, 2, 9, 4, 0, 0]);
        s.reset();
        assert_eq!(s.flush(2), vec![0, 0]);
        assert_eq!(root_va_array(BindPoint::Compute, true), 0xDB00);
    }
}
