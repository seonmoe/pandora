//! The console engine's resource state words and their decoding (static RE of console build 1.0.2.1).
//!
//! The engine records D3D12 *enhanced* barriers itself (list slot `+0x490` `Barrier`, flushed by
//! `+0x4DA61B0` / `+0x320E0`): every transition goes through one state code (6 bits) that three
//! switch tables turn into sync (`+0x4E3A780`), access (`+0x4E3A820`) and texture layout
//! (`+0x4DBFFB0`), much like the reference PC backend maps its 5-bit state through three tables. This
//! module holds those tables as data (values decoded from the console code, written down here),
//! the selector (`R6`) and state-word formats, the "already compatible" rule the engine uses to
//! skip a barrier (`+0x4DBE690`), and the mapping onto R1's [`ResState`] / legacy D3D12 states.
//!
//! State word (u16, what the facade transition slots pass): bits 0..5 = state code; bits 6..8 =
//! engine scope of the access: `0x40` compute queue, `0x100` graphics (direct) queue, `0x140`
//! both, `0x80` copy. The per-subresource state table entry stores `code | scope << 28` with
//! scope 0 = compute only (or no scope), 1 = graphics, 2 = graphics + compute, 3 = copy
//! (`+0x4DBCE00`, `+0x4DBDA30`). There is no split-barrier bit: the tables never produce
//! `D3D12_BARRIER_SYNC_SPLIT`; cross-context ordering goes through the paired label nodes
//! (facade `+0x238..+0x250`, see `sync.rs`).

use crate::pandora_native_rec::{ResState, Subs, State};
use windows::Win32::Graphics::Direct3D12::*;

/// A console state code (low 6 bits of a state word).
pub type Code = u8;

/// Codes with a name (the rest map to COMMON / sync ALL like code 0).
pub mod code {
    pub const COMMON: u8 = 0;
    /// Shader resource, all stages (sync ALL_SHADING).
    pub const SHADER_READ: u8 = 1;
    /// Shader resource, non-pixel stages (sync COMPUTE; COMPUTE|VERTEX in a graphics context).
    pub const SHADER_READ_NON_PIXEL: u8 = 2;
    /// "Shader read" requests, satisfied by a state that already includes SRV access for the
    /// stages needed, else normalized to 1 (graphics context) or 2 (compute context). In a
    /// graphics context 3 needs the pixel stage (not satisfied by 2), 4 does not.
    pub const ANY_SHADER_READ_PIXEL: u8 = 3;
    pub const ANY_SHADER_READ: u8 = 4;
    pub const UNORDERED_ACCESS: u8 = 5;
    pub const INDIRECT_ARGUMENT: u8 = 6;
    pub const CONSTANT_BUFFER: u8 = 7;
    pub const INDEX_BUFFER: u8 = 8;
    pub const VERTEX_BUFFER: u8 = 9;
    pub const INDEX_AND_SHADER_READ: u8 = 10;
    pub const VERTEX_AND_SHADER_READ: u8 = 11;
    /// "Any index read" request: satisfied by 8 or 10, else 8.
    pub const ANY_INDEX_READ: u8 = 12;
    /// "Any vertex read" request: satisfied by 9 or 11, else 9.
    pub const ANY_VERTEX_READ: u8 = 13;
    pub const RENDER_TARGET: u8 = 14;
    pub const DEPTH_WRITE: u8 = 15;
    pub const DEPTH_READ: u8 = 16;
    /// Depth plane read, stencil plane write.
    pub const DEPTH_READ_STENCIL_WRITE: u8 = 17;
    /// Depth plane write, stencil plane read.
    pub const DEPTH_WRITE_STENCIL_READ: u8 = 18;
    /// Depth read + shader resource (both planes).
    pub const DEPTH_READ_SHADER_READ: u8 = 19;
    /// Depth plane read + SRV, stencil plane write.
    pub const DEPTH_READ_SRV_STENCIL_WRITE: u8 = 20;
    /// Depth plane write, stencil plane read + SRV.
    pub const DEPTH_WRITE_STENCIL_READ_SRV: u8 = 21;
    /// Present (the back buffer before PresentX: `+0x24846D0` passes 0x116).
    pub const PRESENT: u8 = 22;
    pub const SHADING_RATE_SOURCE: u8 = 23;
    pub const COPY_SOURCE: u8 = 24;
    pub const COPY_DEST: u8 = 25;
    /// Copy source / dest with the COMMON layout (queue-agnostic copies).
    pub const COPY_SOURCE_COMMON: u8 = 26;
    pub const COPY_DEST_COMMON: u8 = 27;
    /// No access (alias deactivation / discard); a later transition from it carries the DISCARD
    /// flag unless it goes to 29 or 30.
    pub const NO_ACCESS: u8 = 28;
    /// Render target / depth write entered from 28 without the DISCARD flag.
    pub const RENDER_TARGET_KEEP: u8 = 29;
    pub const DEPTH_WRITE_KEEP: u8 = 30;
    /// "UAV-compatible" request: satisfied by 5 or 31; otherwise a COMMON/ALL barrier.
    pub const UAV_COMPATIBLE: u8 = 31;
    pub const RESOLVE_SOURCE: u8 = 32;
    pub const RESOLVE_DEST: u8 = 33;
}

/// The engine scope of an access (bits 6..8 of a state word).
#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct Scope {
    pub compute: bool,
    pub graphics: bool,
    pub copy: bool,
}

/// A decoded facade state word.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct StateWord {
    pub code: Code,
    pub scope: Scope,
}

impl StateWord {
    pub fn decode(word: u16) -> Self {
        Self {
            code: (word & 0x3F) as u8,
            scope: Scope { compute: word & 0x40 != 0, copy: word & 0x80 != 0, graphics: word & 0x100 != 0 },
        }
    }

    pub fn encode(self) -> u16 {
        u16::from(self.code & 0x3F)
            | if self.scope.compute { 0x40 } else { 0 }
            | if self.scope.copy { 0x80 } else { 0 }
            | if self.scope.graphics { 0x100 } else { 0 }
    }

    /// The per-subresource table form: `code | scope << 28` (`+0x4DBCE00` / `+0x4DBDA30`).
    pub fn stored(self) -> u32 {
        let w = self.encode();
        let s = if w & 0x40 != 0 {
            if w & 0x100 != 0 { 2 } else { 0 }
        } else if w & 0x100 != 0 {
            1
        } else if w & 0x80 != 0 {
            3
        } else {
            0
        };
        u32::from(self.code) | s << 28
    }
}

/// The facade texture slots' flags argument (`+0x178..+0x190`, `+0x1C8..+0x1E0`, ...) to scope bits
/// (`+0x24926E0`): bit 0 both queues, bit 1 compute, bit 2 copy, none graphics.
pub fn facade_flags_scope(flags: u8) -> u16 {
    if flags & 1 != 0 {
        0x140
    } else if flags & 2 != 0 {
        0x40
    } else if flags & 4 != 0 {
        0x80
    } else {
        0x100
    }
}

/// Normalizes a request code before it is recorded on a texture (`+0x4DBE1A0`): 3/4 become 1 in a
/// graphics context and 2 in a compute context, 12 becomes 8, 13 becomes 9.
pub fn normalize(code: Code, graphics_context: bool) -> Code {
    match code {
        3 | 4 => {
            if graphics_context {
                1
            } else {
                2
            }
        }
        12 => 8,
        13 => 9,
        c => c,
    }
}

/// Normalization of global (and buffer, through the same helper) barriers (`+0x4E3A610`): 3/4
/// always become 2.
pub fn normalize_global(code: Code) -> Code {
    match code {
        3 | 4 => 2,
        12 => 8,
        13 => 9,
        c => c,
    }
}

/// Sync scope (D3D12 enhanced-barrier bits) of a recorded code (`+0x4E3A780`). `graphics_context`
/// is the context mode byte `ctx+0x12295 != 0`; `plane` is 0 for depth, 1 for stencil.
pub fn sync(code: Code, graphics_context: bool, plane: u8) -> u32 {
    match code {
        1 | 5 | 7 | 11 => 0x1000,
        2 => {
            if graphics_context {
                0x88
            } else {
                0x80
            }
        }
        6 => 0x800,
        8 => 0x4,
        9 => 0x8,
        10 => 0x1004,
        14 | 29 => 0x40,
        15..=18 | 30 => 0x20,
        19 => 0x1020,
        20 => {
            if plane == 0 {
                0x1000
            } else {
                0x20
            }
        }
        21 => {
            if plane == 0 {
                0x20
            } else {
                0x1000
            }
        }
        22 | 28 => 0,
        23 => 0x10,
        24..=27 => 0x200,
        32 | 33 => 0x400,
        _ => 0x1,
    }
}

/// Access (D3D12 enhanced-barrier bits) of a recorded code (`+0x4E3A820`).
pub fn access(code: Code, plane: u8) -> u32 {
    match code {
        1 | 2 => 0x80,
        5 => 0x10,
        6 => 0x200,
        7 => 0x2,
        8 => 0x4,
        9 => 0x1,
        10 => 0x84,
        11 => 0x81,
        14 | 29 => 0x8,
        15 | 30 => 0x20,
        16 => 0x40,
        17 => {
            if plane == 0 {
                0x40
            } else {
                0x20
            }
        }
        18 => {
            if plane == 0 {
                0x20
            } else {
                0x40
            }
        }
        19 => 0xC0,
        20 => {
            if plane == 0 {
                0xC0
            } else {
                0x20
            }
        }
        21 => {
            if plane == 0 {
                0x20
            } else {
                0xC0
            }
        }
        22 | 28 => 0x8000_0000,
        23 => 0x1_0000,
        24 | 26 => 0x800,
        25 | 27 => 0x400,
        32 => 0x2000,
        33 => 0x1000,
        _ => 0,
    }
}

/// Texture layout (console D3D12.X value) of a recorded code (`+0x4DBFFB0`). Values match the PC
/// enum except 22 -> 31, the console's present layout (the back buffer before PresentX); see
/// [`host_layout`].
pub fn console_layout(code: Code, plane: u8) -> i32 {
    match code {
        1 | 2 => 6,
        5 => 3,
        14 | 29 => 2,
        15 | 30 => 4,
        16 => 5,
        17 => {
            if plane == 0 {
                5
            } else {
                4
            }
        }
        18 => {
            if plane == 0 {
                4
            } else {
                5
            }
        }
        19 => 19,
        20 => {
            if plane == 0 {
                19
            } else {
                4
            }
        }
        21 => {
            if plane == 0 {
                4
            } else {
                19
            }
        }
        22 => 31,
        23 => 11,
        24 => 7,
        25 => 8,
        28 => -1,
        32 => 9,
        33 => 10,
        _ => 0,
    }
}

/// The layout a PC list uses for a recorded code (console present layout -> PRESENT).
pub fn host_layout(code: Code, plane: u8) -> D3D12_BARRIER_LAYOUT {
    if code == code::PRESENT {
        D3D12_BARRIER_LAYOUT_PRESENT
    } else {
        D3D12_BARRIER_LAYOUT(console_layout(code, plane))
    }
}

/// The DISCARD flag the engine puts on a texture barrier (`+0x4DC0070`, `+0x4DBF3C0`).
pub fn discard(old: Code, new: Code) -> bool {
    old == code::NO_ACCESS && !matches!(new, code::RENDER_TARGET_KEEP | code::DEPTH_WRITE_KEEP)
}

/// The R1 state code of a recorded code, when one code covers it on that plane (`None`: the
/// state is a combination; use [`legacy`]; or no state at all: 28).
pub fn res_state(code: Code, plane: u8) -> Option<ResState> {
    Some(match code {
        1 => ResState::ShaderRead,
        2 => ResState::ShaderReadNonPixel,
        5 => ResState::UnorderedAccess,
        6 => ResState::IndirectArgument,
        7 => ResState::ConstantBuffer,
        8 => ResState::IndexBuffer,
        9 => ResState::VertexBuffer,
        14 | 29 => ResState::RenderTarget,
        15 | 30 => ResState::DepthWrite,
        16 => ResState::DepthRead,
        17 => {
            if plane == 0 {
                ResState::DepthRead
            } else {
                ResState::DepthWrite
            }
        }
        18 => {
            if plane == 0 {
                ResState::DepthWrite
            } else {
                ResState::DepthRead
            }
        }
        20 if plane == 1 => ResState::DepthWrite,
        21 if plane == 0 => ResState::DepthWrite,
        22 => ResState::Present,
        23 => ResState::ShadingRateSource,
        24 | 26 => ResState::CopySource,
        25 | 27 => ResState::CopyDest,
        32 => ResState::ResolveSource,
        33 => ResState::ResolveDest,
        10 | 11 | 19..=21 | 28 => return None,
        3 | 4 | 12 | 13 => return None,
        _ => ResState::Common,
    })
}

/// The legacy D3D12 state of a recorded code on `plane` (`None` for 28: no access, which is an
/// aliasing deactivation rather than a state; and for the unnormalized request codes).
pub fn legacy(code: Code, plane: u8) -> Option<State> {
    let srv = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0;
    Some(match code {
        10 => D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_INDEX_BUFFER.0 | srv),
        11 => D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER.0 | srv),
        19 => D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_DEPTH_READ.0 | srv),
        20 if plane == 0 => D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_DEPTH_READ.0 | srv),
        21 if plane == 1 => D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_DEPTH_READ.0 | srv),
        _ => res_state(code, plane)?.legacy(),
    })
}

/// Whether the engine skips the barrier because the stored state already satisfies the request
/// (`+0x4DBE690` returns false). `stored` is the table entry (`code | scope << 28`), `requested`
/// the state word, `planes` the plane mask of the selector (bit 0 depth, bit 1 stencil).
pub fn satisfied(graphics_context: bool, planes: u8, stored: u32, requested: u16) -> bool {
    let s = (stored >> 28) & 3;
    let w = requested;
    // A scope the stored state does not cover always needs a barrier.
    if (w & 0x100 != 0 && !matches!(s, 1 | 2)) || (s != 3 && w & 0x80 != 0) {
        return false;
    }
    if w & 0x40 != 0 && stored & 0x1000_0000 != 0 {
        return false;
    }
    let old_code = stored & 0xCFFF_FFFF;
    match (w & 0x3F) as u8 {
        c @ (3 | 4) => {
            if !graphics_context {
                return matches!(old_code, 1 | 2 | 10 | 11);
            }
            // In a graphics context 3 also needs the pixel stage: the non-pixel SRV (2) is not enough.
            matches!(old_code, 1 | 10 | 11 | 19)
                || (c == 4 && old_code == 2)
                || (planes == 1 && old_code == 20)
                || (planes == 2 && old_code == 21)
        }
        12 => old_code == 8 || old_code == 10,
        13 => old_code == 9 || old_code == 11,
        31 => old_code == 31 || old_code == 5,
        c => old_code == u32::from(c),
    }
}

/// The engine's six-byte subresource selector (`R6`): word 0 = first mip (bits 0..3) | first plane
/// (bit 4) | first slice (bits 5..15); word 1 = mip count | (plane count - 1) << 4 | slice count
/// << 5; word 2 = resource mip levels << 12 | array size (the table stride). Word 2 > 0xEFFF (the
/// `-1, -1` default) selects the whole resource (`+0x4DBE210`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Selector {
    pub w: [u16; 3],
}

impl Selector {
    pub const WHOLE: Self = Self { w: [0xFFFF; 3] };

    pub fn from_bytes(b: [u8; 6]) -> Self {
        Self { w: [u16::from_le_bytes([b[0], b[1]]), u16::from_le_bytes([b[2], b[3]]), u16::from_le_bytes([b[4], b[5]])] }
    }

    pub fn whole(&self) -> bool {
        self.w[2] > 0xEFFF
    }

    pub fn first_mip(&self) -> u16 {
        self.w[0] & 0xF
    }
    pub fn first_plane(&self) -> u8 {
        u8::from(self.w[0] & 0x10 != 0)
    }
    pub fn first_slice(&self) -> u16 {
        self.w[0] >> 5
    }
    pub fn mips(&self) -> u16 {
        self.w[1] & 0xF
    }
    pub fn planes(&self) -> u8 {
        1 + u8::from(self.w[1] & 0x10 != 0)
    }
    pub fn slices(&self) -> u16 {
        self.w[1] >> 5
    }

    /// The plane mask the "already compatible" rule uses (`+0x4DBDA30`).
    pub fn plane_mask(&self) -> u8 {
        let n = self.planes();
        (((1u16 << n) - 1) << self.first_plane()) as u8
    }

    /// R1's selector.
    pub fn subs(&self) -> Subs {
        if self.whole() {
            return Subs::All;
        }
        Subs::Range {
            mip: self.first_mip(),
            mips: self.mips(),
            slice: self.first_slice(),
            slices: self.slices(),
            plane: self.first_plane(),
            planes: self.planes(),
        }
    }
}

/// The whole-resource selector the engine builds from a texture (`+0x4DBE210`, word 2 > 0xEFFF):
/// `mips` = texture byte +0x42, `array` = word +0x3C (forced to 1 for dimension byte +0x3E == 3,
/// a volume), two planes for the depth-stencil formats 20 and 118 (format byte +0x3F).
pub fn whole_selector(mips: u8, array: u16, dimension: u8, format: u8) -> Selector {
    let slices = if dimension == 3 { 1 } else { array };
    let plane_bit = if matches!(format, 20 | 118) { 0x10 } else { 0 };
    Selector { w: [0, u16::from(mips & 0xF) | (slices << 5) | plane_bit, (u16::from(mips) << 12) | (slices & 0xFFF)] }
}

/// One plane's decoded barrier: what the engine appends and what R1 is given for it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PlaneBarrier {
    pub plane: u8,
    pub sync_before: u32,
    pub sync_after: u32,
    pub access_before: u32,
    pub access_after: u32,
    pub layout_before: i32,
    pub layout_after: i32,
    pub discard: bool,
    /// R1's transition target (legacy state), `None` for 28.
    pub after: Option<State>,
}

/// Decodes one engine texture transition as the emitters (`+0x4DC0070` compute context,
/// `+0x4DBF3C0` graphics context) append it: `old`/`new` are the recorded codes, `two_planes`
/// whether the texture is a two-plane depth-stencil target. The engine skips old == new except
/// for UAV (a UAV barrier).
pub fn texture_barrier(graphics_context: bool, old: Code, new: Code, two_planes: bool) -> Vec<PlaneBarrier> {
    if old == new && old != code::UNORDERED_ACCESS {
        return Vec::new();
    }
    (0..if two_planes { 2 } else { 1 })
        .map(|plane| PlaneBarrier {
            plane,
            sync_before: sync(old, graphics_context, plane),
            sync_after: sync(new, graphics_context, plane),
            access_before: access(old, plane),
            access_after: access(new, plane),
            layout_before: console_layout(old, plane),
            layout_after: console_layout(new, plane),
            discard: discard(old, new),
            after: legacy(new, plane),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tables_match_the_decoded_switches() {
        // +0x4E3A780 / +0x4E3A820 / +0x4DBFFB0, a few rows per family.
        assert_eq!((sync(1, true, 0), access(1, 0), console_layout(1, 0)), (0x1000, 0x80, 6));
        assert_eq!((sync(2, false, 0), sync(2, true, 0)), (0x80, 0x88));
        assert_eq!((sync(5, true, 0), access(5, 0), console_layout(5, 0)), (0x1000, 0x10, 3));
        assert_eq!((sync(6, true, 0), access(6, 0)), (0x800, 0x200));
        assert_eq!((sync(10, true, 0), access(10, 0)), (0x1004, 0x84));
        assert_eq!((sync(14, true, 0), access(14, 0), console_layout(14, 0)), (0x40, 0x8, 2));
        assert_eq!((access(17, 0), access(17, 1), console_layout(17, 0), console_layout(17, 1)), (0x40, 0x20, 5, 4));
        assert_eq!((access(18, 0), access(18, 1), console_layout(18, 0), console_layout(18, 1)), (0x20, 0x40, 4, 5));
        assert_eq!((sync(20, true, 0), sync(20, true, 1), access(20, 0), console_layout(20, 1)), (0x1000, 0x20, 0xC0, 4));
        assert_eq!((sync(22, true, 0), access(22, 0), console_layout(22, 0)), (0, 0x8000_0000, 31));
        assert_eq!((sync(28, true, 0), access(28, 0), console_layout(28, 0)), (0, 0x8000_0000, -1));
        assert_eq!((sync(26, true, 0), access(26, 0), console_layout(26, 0)), (0x200, 0x800, 0));
        assert_eq!((sync(33, true, 0), access(33, 0), console_layout(33, 0)), (0x400, 0x1000, 10));
        assert_eq!((sync(31, true, 0), access(31, 0), console_layout(31, 0)), (1, 0, 0));
        assert_eq!((sync(0, true, 0), access(63, 0)), (1, 0));
        // The engine's values are the PC enhanced-barrier values: spot checks against the enum.
        assert_eq!(sync(14, true, 0) as i32, D3D12_BARRIER_SYNC_RENDER_TARGET.0);
        assert_eq!(access(23, 0) as i32, D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE.0);
        assert_eq!(console_layout(19, 0), D3D12_BARRIER_LAYOUT_DIRECT_QUEUE_GENERIC_READ.0);
        assert_eq!(host_layout(22, 0), D3D12_BARRIER_LAYOUT_PRESENT);
    }

    #[test]
    fn decoded_states_agree_with_r1s_tables() {
        // Where one R1 code covers a console code, its access and (texture) layout must equal
        // the engine's: the two backends then mean the same thing by the state.
        for c in 0..=33u8 {
            for plane in 0..2 {
                let Some(s) = res_state(c, plane) else { continue };
                if matches!(c, 0 | 22 | 31) {
                    // COMMON on both sides; present is NO_ACCESS on the console, COMMON on PC.
                    continue;
                }
                assert_eq!(s.access().0 as u32, access(c, plane), "access of code {c} plane {plane} ({s:?})");
                if !matches!(c, 6..=9 | 22 | 26 | 27) {
                    assert_eq!(s.layout().0, console_layout(c, plane), "layout of code {c} plane {plane} ({s:?})");
                }
            }
        }
    }

    #[test]
    fn state_words_and_stored_scopes() {
        // Facade +0x178 family: flags -> scope; fixed A 0x44 / B 0x103 words.
        assert_eq!(facade_flags_scope(1), 0x140);
        assert_eq!(facade_flags_scope(2), 0x40);
        assert_eq!(facade_flags_scope(4), 0x80);
        assert_eq!(facade_flags_scope(0), 0x100);
        let a = StateWord::decode(0x44);
        assert_eq!((a.code, a.scope.compute, a.scope.graphics), (4, true, false));
        let b = StateWord::decode(0x103);
        assert_eq!((b.code, b.scope.graphics), (3, true));
        assert_eq!(StateWord::decode(0x116).encode(), 0x116);
        assert_eq!(StateWord::decode(0x10E).stored(), 14 | 1 << 28);
        assert_eq!(StateWord::decode(0x14E).stored(), 14 | 2 << 28);
        assert_eq!(StateWord::decode(0x8E).stored(), 14 | 3 << 28);
        assert_eq!(StateWord::decode(0x4E).stored(), 14);
    }

    #[test]
    fn normalization_and_the_compatibility_rule() {
        assert_eq!((normalize(3, true), normalize(4, false), normalize(12, true), normalize(13, false)), (1, 2, 8, 9));
        assert_eq!(normalize_global(3), 2);
        let g = StateWord::decode(0x10E).stored(); // RT, graphics scope
        // Same code, same scope: nothing to do.
        assert!(satisfied(true, 1, g, 0x10E));
        // Any-shader-read is satisfied by SRV-bearing states...
        assert!(satisfied(true, 1, 1 | 1 << 28, 0x103));
        assert!(satisfied(true, 1, 19 | 1 << 28, 0x104));
        assert!(satisfied(true, 1, 20 | 1 << 28, 0x103), "depth plane of 20 has SRV");
        assert!(!satisfied(true, 2, 20 | 1 << 28, 0x103), "stencil plane of 20 has none");
        assert!(!satisfied(false, 1, 19, 0x43), "compute context: 19 is not enough");
        assert!(!satisfied(true, 1, 2 | 1 << 28, 0x103), "3 needs the pixel stage");
        assert!(satisfied(true, 1, 2 | 1 << 28, 0x104), "4 does not");
        assert!(satisfied(false, 1, 2, 0x43));
        // ... but not by a write state.
        assert!(!satisfied(true, 1, g, 0x103));
        assert!(satisfied(true, 1, 10 | 1 << 28, 0x10C));
        assert!(satisfied(true, 1, 11 | 1 << 28, 0x10D));
        assert!(satisfied(true, 1, 5 | 1 << 28, 0x11F), "31 accepts UAV");
        // Scope not covered: a graphics access after a compute-only one, a copy access after a
        // graphics one, a compute access after graphics.
        assert!(!satisfied(true, 1, 1, 0x101));
        assert!(!satisfied(true, 1, 1 | 1 << 28, 0x81));
        assert!(!satisfied(true, 1, 1 | 1 << 28, 0x41));
        assert!(satisfied(true, 1, 1 | 2 << 28, 0x141), "both queues already");
    }

    #[test]
    fn selectors_decode_to_subresource_ranges() {
        assert_eq!(Selector::WHOLE.subs(), Subs::All);
        // mip 2, slice 3, one mip one slice (word 1 = 33 as the engine builds per-subresource).
        let one = Selector { w: [2 | 3 << 5, 33, 10 << 12 | 6] };
        assert_eq!(one.subs(), Subs::Range { mip: 2, mips: 1, slice: 3, slices: 1, plane: 0, planes: 1 });
        assert_eq!(one.plane_mask(), 1);
        // Stencil plane only.
        let stencil = Selector { w: [0x10, 33, 1 << 12 | 1] };
        assert_eq!((stencil.first_plane(), stencil.planes(), stencil.plane_mask()), (1, 1, 2));
        // Both planes.
        let both = Selector { w: [0, 1 | 0x10 | 1 << 5, 1 << 12 | 1] };
        assert_eq!((both.planes(), both.plane_mask()), (2, 3));
        assert_eq!(Selector::from_bytes([0xFF; 6]), Selector::WHOLE);
        let w = whole_selector(11, 6, 1, 28);
        assert_eq!(w.subs(), Subs::Range { mip: 0, mips: 11, slice: 0, slices: 6, plane: 0, planes: 1 });
        assert_eq!(whole_selector(1, 9, 3, 20).subs(), Subs::Range { mip: 0, mips: 1, slice: 0, slices: 1, plane: 0, planes: 2 });
    }

    #[test]
    fn texture_barriers_as_the_emitter_appends_them() {
        assert!(texture_barrier(true, 14, 14, false).is_empty());
        assert_eq!(texture_barrier(true, 5, 5, false).len(), 1, "UAV -> UAV is a UAV barrier");
        let b = texture_barrier(true, 28, 14, false);
        assert!(b[0].discard && b[0].layout_before == -1 && b[0].layout_after == 2);
        assert!(!texture_barrier(true, 28, 29, false)[0].discard);
        let ds = texture_barrier(true, 15, 20, true);
        assert_eq!(ds.len(), 2);
        assert_eq!(ds[0].after.unwrap().0, D3D12_RESOURCE_STATE_DEPTH_READ.0 | 0xC0);
        assert_eq!(ds[1].after, Some(D3D12_RESOURCE_STATE_DEPTH_WRITE));
        assert_eq!(legacy(22, 0), Some(D3D12_RESOURCE_STATE_PRESENT));
        assert_eq!(legacy(28, 0), None);
    }
}
