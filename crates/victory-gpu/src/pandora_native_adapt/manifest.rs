//! The hook manifest for the title adaptor: which title functions the adaptor hooks, keyed by the
//! executable's SHA-256, with the bytes each hook checks before it writes anything, the field
//! ABI, the callers recovered statically and which side owns the operation.
//!
//! Rules (port-spec §5): one owner per operation. Leaves and emitters own operations; a facade
//! slot hook only opens a scope (see `observer::FacadeScope`) so that an operation reached
//! through the facade is normalized once, attributed to its slot, and never twice. Hooks are
//! entry hooks (`victory_loader::callhook::hook_entry`), whole position-independent prologue
//! instructions, refused (nothing written) when any byte differs.

/// The console build 1.0.2.1 executable the RVAs below belong to.
pub const SERIES_BUILD_1_0_2_1_SHA256: &str = "e95020b2fa4a721db3df59fdecf75621730ac559d8835252f6c3b658d5a08993";

/// Which context path a hook belongs to: A = compute-mode contexts (mode byte 0, recorder
/// subobject `ctx+0x12300`), B = graphics-mode contexts (mode 1/2, `ctx+0x12780`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Path {
    A,
    B,
    Both,
}

/// Who owns the operation at this hook.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Owner {
    /// A facade slot target: opens a scope, normalizes nothing itself. `reaches` is the owned
    /// leaf it calls (dedupe).
    Facade { slot: u16, path: Path, reaches: u32 },
    /// A direct leaf (all paths to the operation pass here).
    Leaf(Path),
    /// The barrier emitter (after the engine's own state table decided a barrier is needed).
    Emitter(Path),
    /// Queue / CPU synchronization or presentation.
    Sync,
}

/// What the observer decodes from the registers at the hook.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OpKind {
    /// rcx subobject, rdx words, r8d count, r9d dword offset.
    ComputeConstants,
    /// rcx context, rdx words, r8d count, r9d dword offset.
    GraphicsConstants,
    /// rcx subobject, rdx engine object, r8d old stored state, r9d new stored state,
    /// [entry rsp + 0x28] selector pointer.
    Barrier,
    /// rcx subobject, dl old code, r8b new code.
    GlobalBarrier,
    /// rcx context, edx/r8d/r9d groups.
    Dispatch,
    /// rcx subobject, rdx label address, r8 value (wait >= value).
    LabelWait,
    /// rcx subobject, edx 32-bit marker value (breadcrumb slot of the context).
    LabelWrite32,
    /// rcx subobject, rdx node (writes the frame counter to node+80).
    PairedWrite,
    /// rcx facade, rdx node.
    PairedFacade,
    /// rcx facade, dl tracking on.
    Tracking,
    /// rcx present token.
    Limiter,
    /// no arguments: stores the gate value to the gate label.
    CpuGate,
    /// no arguments: the present flush on the render thread.
    PresentFlush,
}

/// One hook.
#[derive(Clone, Copy, Debug)]
pub struct HookSpec {
    pub name: &'static str,
    pub rva: u32,
    /// Whole prologue instructions the hook checks and relocates (position independent).
    pub prologue: &'static [u8],
    /// Field ABI the handler reads (beyond [`OpKind`]).
    pub abi: &'static str,
    /// Callers recovered statically (direct and tail; virtual slots for facade targets).
    pub callers: &'static [u32],
    pub owner: Owner,
    pub op: OpKind,
}

/// A manifest for one executable.
#[derive(Clone, Copy, Debug)]
pub struct Manifest {
    pub exe_sha256: &'static str,
    pub hooks: &'static [HookSpec],
}

const P_ROOTC: &[u8] = &[0x41, 0x56, 0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x28];
const P_GLOBAL: &[u8] = &[0x41, 0x56, 0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x70];
const P_R15_R13: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x55];
const P_R15_R12: &[u8] = &[0x41, 0x57, 0x41, 0x56, 0x41, 0x54];
const P_LABEL: &[u8] = &[0x56, 0x57, 0x53, 0x48, 0x83, 0xEC, 0x30];
const P_SMALL: &[u8] = &[0x56, 0x57, 0x48, 0x83, 0xEC, 0x28];
const P_TRACK: &[u8] = &[0x48, 0x8B, 0x41, 0x08, 0x88, 0x90, 0x0C, 0x22, 0x01, 0x00];

/// console build 1.0.2.1 (observer set). Bytes from the local database (`adaptor/out/query.log`).
pub const SERIES_BUILD_1_0_2_1: Manifest = Manifest {
    exe_sha256: SERIES_BUILD_1_0_2_1_SHA256,
    hooks: &[
        HookSpec {
            name: "compute root constants (A)",
            rva: 0x4E96590,
            prologue: P_ROOTC,
            abi: "words at subobject+0x34E20+4*offset, compare-and-copy, ctx+0x24 |= 0x40",
            callers: &[0x4E96580],
            owner: Owner::Leaf(Path::A),
            op: OpKind::ComputeConstants,
        },
        HookSpec {
            name: "compute root constants (B)",
            rva: 0x4E89380,
            prologue: P_ROOTC,
            abi: "as A at ctx+0x475A0",
            callers: &[0x4E89080],
            owner: Owner::Leaf(Path::B),
            op: OpKind::ComputeConstants,
        },
        HookSpec {
            name: "graphics root constants",
            rva: 0x4DA1210,
            prologue: P_ROOTC,
            abi: "words at ctx+0x47A48+4*offset, compare-and-copy, ctx+0x24 |= 0x40",
            callers: &[
                0x2E6750, 0x88D640, 0x89D570, 0x89DB90, 0x122FAF0, 0x131ECA0, 0x141F2D0, 0x141F930, 0x14A06D0, 0x1565B50,
                0x2495400, 0x25EB980, 0x25ED880, 0x261CBA0, 0x27A6F50, 0x2920290, 0x29223E0, 0x2E69A50, 0x325B330,
                0x3288FB0, 0x3296780, 0x3368FA0, 0x33704D0, 0x338DE10, 0x338E560, 0x3596520, 0x3598B90, 0x35D3AD0,
                0x35D4260, 0x35DC270, 0x39DA3C0, 0x39DAA00, 0x39DB290, 0x39DC220, 0x39DCC70, 0x39DD080, 0x39F33E0,
                0x3A22610, 0x4DA1150, 0x4DA8BD0, 0x4F803B0, 0x53924A0, 0x557B340,
            ],
            owner: Owner::Leaf(Path::B),
            op: OpKind::GraphicsConstants,
        },
        HookSpec {
            name: "barrier emitter (A, compute contexts)",
            rva: 0x4DC0070,
            prologue: P_R15_R13,
            abi: "object u16 +0x10 & 0x1F80 == 0x980 texture else buffer; +0x0E bit 0x40 and format +0x3F in {20,118}: \
                  two planes; resource +0x20; old/new low 16 bits = code, new bits 28..29 = scope",
            callers: &[0xFE4E50, 0x4DBE480],
            owner: Owner::Emitter(Path::A),
            op: OpKind::Barrier,
        },
        HookSpec {
            name: "barrier emitter (B, graphics contexts)",
            rva: 0x4DBF3C0,
            prologue: P_R15_R13,
            abi: "as A",
            callers: &[0x2490110, 0x4DBE2C0],
            owner: Owner::Emitter(Path::B),
            op: OpKind::Barrier,
        },
        HookSpec {
            name: "global barrier (A)",
            rva: 0x4E3A610,
            prologue: P_GLOBAL,
            abi: "codes & 0x3F, ORed into the open global record at subobject+0x1B1B0 or a new one",
            callers: &[0x4E3A600],
            owner: Owner::Leaf(Path::A),
            op: OpKind::GlobalBarrier,
        },
        HookSpec {
            name: "global barrier (B)",
            rva: 0x36550,
            prologue: P_GLOBAL,
            abi: "as A",
            callers: &[0x36540],
            owner: Owner::Leaf(Path::B),
            op: OpKind::GlobalBarrier,
        },
        HookSpec {
            name: "dispatch (B)",
            rva: 0x56A20,
            prologue: P_R15_R13,
            abi: "splits ctx+0x20 into ctx+0x12520/+0x12528, compute prep +0x248C2A0, list +0x70 or packet",
            callers: &[0x56BA0, 0x4E80070, 0x35C4F80],
            owner: Owner::Leaf(Path::B),
            op: OpKind::Dispatch,
        },
        HookSpec {
            name: "dispatch (A)",
            rva: 0x13E340,
            prologue: P_R15_R12,
            abi: "as B with the A subobject (list ctx+0x12348)",
            callers: &[0x2951A0],
            owner: Owner::Leaf(Path::A),
            op: OpKind::Dispatch,
        },
        HookSpec {
            name: "label wait (A)",
            rva: 0x248FF40,
            prologue: P_LABEL,
            abi: "list +0x250 (address, 7 = greater-or-equal, value, 0)",
            callers: &[0x34F940],
            owner: Owner::Leaf(Path::A),
            op: OpKind::LabelWait,
        },
        HookSpec {
            name: "label wait (B)",
            rva: 0x2484AD0,
            prologue: P_LABEL,
            abi: "list +0x250 (address, 7, value, 1); callers: paired-node end +0x35D60, CPU gate +0x31A6F0",
            callers: &[0x35D60, 0x31A6F0],
            owner: Owner::Leaf(Path::B),
            op: OpKind::LabelWait,
        },
        HookSpec {
            name: "breadcrumb write (A)",
            rva: 0x248FFD0,
            prologue: P_LABEL,
            abi: "slot u32 at subobject+0x1F9C4 (claimed once per frame), list +0x238 into the 216-byte record",
            callers: &[0x2490060],
            owner: Owner::Leaf(Path::A),
            op: OpKind::LabelWrite32,
        },
        HookSpec {
            name: "breadcrumb write (B)",
            rva: 0x4ED4670,
            prologue: P_SMALL,
            abi: "as A",
            callers: &[0x4ED4660],
            owner: Owner::Leaf(Path::B),
            op: OpKind::LabelWrite32,
        },
        HookSpec {
            name: "paired-node write (A)",
            rva: 0x7D2150,
            prologue: P_SMALL,
            abi: "flush barriers, list +0x240 (node+80, frame counter, 0x800, 0)",
            callers: &[0x53D5EA0],
            owner: Owner::Leaf(Path::A),
            op: OpKind::PairedWrite,
        },
        HookSpec {
            name: "paired-node write (B)",
            rva: 0x6C6630,
            prologue: P_SMALL,
            abi: "as A",
            callers: &[0x5378BF0],
            owner: Owner::Leaf(Path::B),
            op: OpKind::PairedWrite,
        },
        HookSpec {
            name: "facade +0x238/+0x240 (A)",
            rva: 0x6CE360,
            prologue: &[0x48, 0x8B, 0x49, 0x08, 0xB8, 0x01, 0x00, 0x00, 0x00],
            abi: "node+32 xchg 1; tail-jumps to +0x53D5EA0",
            callers: &[0x6CE2B0],
            owner: Owner::Facade { slot: 0x238, path: Path::A, reaches: 0x7D2150 },
            op: OpKind::PairedFacade,
        },
        HookSpec {
            name: "facade +0x238/+0x240 (B)",
            rva: 0x2491C90,
            prologue: P_SMALL,
            abi: "node+32 xchg 1, links node into ctx+0x12770",
            callers: &[0x6CE2B0],
            owner: Owner::Facade { slot: 0x238, path: Path::B, reaches: 0x6C6630 },
            op: OpKind::PairedFacade,
        },
        HookSpec {
            name: "facade +0x248/+0x250 (A)",
            rva: 0x56F20,
            prologue: &[0x56, 0x48, 0x83, 0xEC, 0x20],
            abi: "node+32 xchg 2 after the wait",
            callers: &[0x56E60],
            owner: Owner::Facade { slot: 0x248, path: Path::A, reaches: 0x248FF40 },
            op: OpKind::PairedFacade,
        },
        HookSpec {
            name: "facade +0x248/+0x250 (B)",
            rva: 0x2491CF0,
            prologue: P_SMALL,
            abi: "as A, links node into ctx+0x12770",
            callers: &[0x56E60],
            owner: Owner::Facade { slot: 0x248, path: Path::B, reaches: 0x2484AD0 },
            op: OpKind::PairedFacade,
        },
        HookSpec {
            name: "facade +0x048 tracking (A)",
            rva: 0x2492270,
            prologue: P_TRACK,
            abi: "ctx+0x1220C = dl (texture transitions are dropped unless 1)",
            callers: &[0x3276190, 0x3277110, 0x3278690],
            owner: Owner::Leaf(Path::A),
            op: OpKind::Tracking,
        },
        HookSpec {
            name: "facade +0x048 tracking (B)",
            rva: 0x55ACF30,
            prologue: P_TRACK,
            abi: "as A",
            callers: &[0x3276190, 0x3277110, 0x3278690],
            owner: Owner::Leaf(Path::B),
            op: OpKind::Tracking,
        },
        HookSpec {
            name: "frame limiter",
            rva: 0x2474740,
            prologue: &[0x56, 0x57, 0x55, 0x53, 0x48, 0x83, 0xEC, 0x28],
            abi: "rcx present token; keeps two, CPU-waits the older (+0x4FB0A50 wait=1); frame counter dword_14A9437AC++",
            callers: &[0x126880, 0x24846D0],
            owner: Owner::Sync,
            op: OpKind::Limiter,
        },
        HookSpec {
            name: "CPU gate store",
            rva: 0x44B6B0,
            prologue: &[0x48, 0x8B, 0x05, 0x19, 0xBF, 0x19, 0x07],
            abi: "*qword_1475E75D0 = qword_146891A00 (RIP-relative: the prologue is NOT position independent; observer \
                  reads the globals at entry instead of relocating)",
            callers: &[0x44B6A0],
            owner: Owner::Sync,
            op: OpKind::CpuGate,
        },
        HookSpec {
            name: "present flush",
            rva: 0x24846D0,
            prologue: P_R15_R13,
            abi: "render-thread context TLS+0x12A8; back buffer to state 0x116; close, +0x2A42D0, +0x50BB280, \
                  +0xCD72B0 token, +0x2474740",
            callers: &[],
            owner: Owner::Sync,
            op: OpKind::PresentFlush,
        },
    ],
};

/// A prologue check that failed.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Mismatch {
    pub name: &'static str,
    pub rva: u32,
    pub found: Option<Vec<u8>>,
}

impl Manifest {
    /// Whether `sha256` (hex, any case) is this manifest's executable.
    pub fn matches(&self, sha256: &str) -> bool {
        self.exe_sha256.eq_ignore_ascii_case(sha256.trim())
    }

    /// Checks every prologue through `read(rva, len)`; the hooks whose bytes differ.
    pub fn verify(&self, mut read: impl FnMut(u32, usize) -> Option<Vec<u8>>) -> Vec<Mismatch> {
        self.hooks
            .iter()
            .filter_map(|h| {
                let found = read(h.rva, h.prologue.len());
                (found.as_deref() != Some(h.prologue)).then_some(Mismatch { name: h.name, rva: h.rva, found })
            })
            .collect()
    }

    /// Hooks that can be installed as entry hooks (relocatable prologue).
    pub fn installable(&self) -> impl Iterator<Item = &HookSpec> {
        self.hooks.iter().filter(|h| relocatable(h.prologue))
    }

    pub fn by_rva(&self, rva: u32) -> Option<&HookSpec> {
        self.hooks.iter().find(|h| h.rva == rva)
    }
}

/// Whether a prologue can be copied into a thunk: no RIP-relative operand (ModRM mod 00, rm 101
/// after a REX.W 8B/89/8D) and no relative branch. Conservative for the prologues used here.
pub fn relocatable(prologue: &[u8]) -> bool {
    prologue.len() >= 5
        && !prologue.windows(3).any(|w| matches!(w[0], 0x48 | 0x4C) && matches!(w[1], 0x8B | 0x89 | 0x8D) && w[2] & 0xC7 == 0x05)
        && !prologue.iter().any(|&b| matches!(b, 0xE8 | 0xE9 | 0xEB))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::{HashMap, HashSet};

    #[test]
    fn the_manifest_is_well_formed() {
        let m = &SERIES_BUILD_1_0_2_1;
        let mut seen = HashSet::new();
        for h in m.hooks {
            assert!(seen.insert(h.rva), "{} listed twice", h.name);
            assert!((5..=16).contains(&h.prologue.len()), "{}", h.name);
            if let Owner::Facade { reaches, .. } = h.owner {
                let leaf = m.by_rva(reaches).unwrap_or_else(|| panic!("{} reaches an unlisted leaf", h.name));
                assert!(matches!(leaf.owner, Owner::Leaf(_) | Owner::Emitter(_)), "{} reaches an owner", h.name);
            }
        }
        assert!(m.matches(&SERIES_BUILD_1_0_2_1_SHA256.to_uppercase()));
        assert!(!m.matches("00"));
        // Only the RIP-relative gate store is not installable as an entry hook.
        let not: Vec<_> = m.hooks.iter().filter(|h| !relocatable(h.prologue)).map(|h| h.rva).collect();
        assert_eq!(not, vec![0x44B6B0]);
        assert_eq!(m.installable().count(), m.hooks.len() - 1);
    }

    #[test]
    fn verification_reports_exactly_the_differing_hooks() {
        let m = &SERIES_BUILD_1_0_2_1;
        let mut image: HashMap<u32, Vec<u8>> = m.hooks.iter().map(|h| (h.rva, h.prologue.to_vec())).collect();
        assert!(m.verify(|rva, n| image.get(&rva).map(|b| b[..n].to_vec())).is_empty());
        image.get_mut(&0x4DC0070).unwrap()[0] = 0xCC;
        image.remove(&0x56A20);
        let bad = m.verify(|rva, n| image.get(&rva).map(|b| b[..n].to_vec()));
        assert_eq!(bad.iter().map(|b| b.rva).collect::<Vec<_>>(), vec![0x4DC0070, 0x56A20]);
        assert_eq!(bad[1].found, None);
    }
}
