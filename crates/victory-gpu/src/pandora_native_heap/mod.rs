//! Identity-slot view heaps, the title publication bridge, and the recipe
//! binding source for the native recorder ([`crate::pandora_native_rec`]).
//!
//! The console title has ONE shader-visible view heap (1,245,184 slots of 32 bytes): persistent
//! views `0..0x50000`, persistent tables `0x50000..0x58000`, transient ring above. Its
//! whole-heap selectors load the console slot number itself. The native ABI resolves it through
//! the recording's persistent-view directory. The descriptor and its metadata use the same
//! physical index.
//!
//! - [`NativeHeap`]: a shader-visible, million-entry CBV/SRV/UAV heap. Each typed producer
//!   generation owns a persistent descriptor. Logical directory entries and transient recipe
//!   indices can reference the same slot. Slot [`NULL_SLOT`] is the directory's null target.
//!   An unbound slot's metadata selects the shader's typed null.
//! - **Side tables** in CPU-written GPU memory (`GPU_UPLOAD` where the device has it, else an
//!   upload heap), written together with the slot they describe: `t248,space1` meta records of
//!   16 bytes per slot (bias, address low, last logical byte, stride | address high: see
//!   [`MetaRecord`]), followed by the logical pages and the transient index ring. Other side
//!   tables are `t255`/`t252` stride words and `t250` view addresses ([`SideTable`]).
//! - **Lifetime**: a title recording holds its directory pages, sampler lease and index ranges
//!   through flight completion. A publish changes the CPU mirror. The next bind copies the
//!   changed pages and retains the backings named by the new root. A recipe capture owns its
//!   dword span, selected generations and COPY ticket. The standalone recorder supports identity heaps
//!   with fence-retired arena chunks and upload-gated publication.
//! - [`RecipeBindingSource`]: R1's [`BindingSource`](crate::pandora_native_rec::BindingSource). The
//!   engine's bank setters (S `ctx+0x40`, U `ctx+0x39C0`, C `ctx+0x5540`) put identity slot
//!   numbers in bank cells; at a draw/dispatch with dirty lanes it walks the program's recipes
//!   (entries `cell | table entry << 16`, see [`Recipe`]), copies the identity slots' descriptors
//!   (and their side-table words) into an immutable arena table with one `CopyDescriptors` call,
//!   caches the table by its content (recipe, slots, slot generations), and returns the table
//!   base as root argument (descriptor table handle or user data word `32 * base`) plus the
//!   accesses (resource, subresources, state) for R1's barrier tracking.

mod arena;
mod directory;
pub(crate) use directory::return_batch;
pub(crate) mod engine;
mod generation;
mod heap;
pub(crate) mod publication;
mod meta;
#[cfg(feature = "diagnostics")]
pub(crate) mod profile;
mod recipe;
mod retire;
#[cfg(feature = "diagnostics")]
pub(crate) mod trace;

#[cfg(test)]
mod tests;
#[cfg(test)]
mod warp_tests;

pub use heap::{AccessKind, HeapStats, IdentityRead, NativeHeap, Published, SlotAccess, SlotView, Source, TableAlloc, ViewDesc};
pub(crate) use heap::{PersistentView, RawRootKey};
pub use meta::{BufferKind, BufferWindow, HostWindow, MetaRecord, WindowError, host_window, stride_word};
pub use recipe::{
    BANK_CELLS, Class, LaneRoot, LaneTable, ProgramLayout, Recipe, RecipeBindingSource, RecipeEntry, SharedSource, SourceStats, lanes_changed, template_kind,
};
pub use retire::RetireLists;

/// Slots of the shader-visible view heap. Unbound directory and recipe
/// selectors resolve to [`NULL_SLOT`].
pub const VIEW_SLOTS: u32 = 1_000_000;
/// The null slot (`victory_shader::emit::binding_abi::NATIVE_NULL_SLOT`).
pub const NULL_SLOT: u32 = VIEW_SLOTS - 1;
/// The first of the 4,096 slots reserved for the raw memory directory.
/// Copy number zero binds the raw UAV null at this slot.
pub const RAW_WINDOW_BASE: u32 = NULL_SLOT - 4096;
/// First slot after the console's persistent views and tables
/// (`binding_abi::NATIVE_IDENTITY_SLOTS`): `0..IDENTITY_SLOTS` is the identity window.
pub const IDENTITY_SLOTS: u32 = 0x58000;
/// Slots per arena chunk (128 KiB of console descriptors, the console ring's chunk size).
pub const CHUNK_SLOTS: u32 = 4096;
/// Slots of the shader-visible sampler heap (the D3D12 limit) and the console's identity part.
pub const SAMPLER_SLOTS: u32 = 2048;
pub const SAMPLER_IDENTITY: u32 = 128;
/// Bytes of a meta record (`binding_abi::NATIVE_META_BYTES`).
pub const META_BYTES: u32 = 16;
/// Dwords of the stride table (`victory_shader::emit::shader::SLOT_STRIDES_COUNT`): the
/// translator clamps stride lookups to it, so the buffer must be this long.
pub const STRIDE_WORDS: u32 = 1 << 21;
/// A cached snapshot table older than this many frames is copied again into a fresh chunk, so
/// a chunk is pinned by cached tables for a bounded number of frames.
pub const MAX_TABLE_AGE: u64 = 2;

/// The side tables a translated shader reads as raw root SRVs in `space1`.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum SideTable {
    /// `t248`: [`MetaRecord`] N at byte `16 * N`.
    Meta,
    /// `t255`: stride word of slot N at dword N (whole-heap views).
    Strides,
    /// `t252`: the same words, bound for table views (same buffer).
    TableStrides,
    /// `t250`: dword 0 the slot count, then one 64-bit view address per slot, then a zero entry.
    Addresses,
}

impl SideTable {
    /// The shader register in `space1`.
    pub fn register(self) -> u32 {
        match self {
            SideTable::Meta => 248,
            SideTable::Strides => 255,
            SideTable::TableStrides => 252,
            SideTable::Addresses => 250,
        }
    }
}

/// The typed null descriptors the heap keeps (D3D12 needs a dimension for a null view; a slot
/// read with another dimension than its null was made with is undefined by the spec, zero on
/// the drivers measured so far).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum NullKind {
    /// Raw (`R32_TYPELESS`) buffer SRV: the translator's null slot and the default fill.
    SrvBuffer,
    SrvTexture2D,
    SrvTexture2DArray,
    SrvTexture3D,
    SrvTextureCube,
    UavBuffer,
    UavTexture2D,
    UavTexture2DArray,
    UavTexture3D,
    Cbv,
}

impl NullKind {
    pub const ALL: [NullKind; 10] = [
        NullKind::SrvBuffer,
        NullKind::SrvTexture2D,
        NullKind::SrvTexture2DArray,
        NullKind::SrvTexture3D,
        NullKind::SrvTextureCube,
        NullKind::UavBuffer,
        NullKind::UavTexture2D,
        NullKind::UavTexture2DArray,
        NullKind::UavTexture3D,
        NullKind::Cbv,
    ];

    pub(crate) fn index(self) -> u32 {
        Self::ALL.iter().position(|k| *k == self).unwrap() as u32
    }
}

/// Which typed null the engine's null templates stand for. The recipe writers pick a template
/// for an absent bank member: S from `qword_1475E7540[k]`, U from `qword_1475E7570[k]` with
/// `k = (entry >> 12) & 3`, or 4 when entry bit 15 is set; C from `qword_1475E7598`. The kinds
/// below are an assumption until those five records are decoded (open RE item); the adaptor
/// passes the decoded table when it has it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NullTemplates {
    pub srv: [NullKind; 5],
    pub uav: [NullKind; 5],
    pub cbv: NullKind,
    /// Table entries no recipe entry covers.
    pub hole: NullKind,
    /// Every slot at creation and the null slot.
    pub fill: NullKind,
}

impl Default for NullTemplates {
    fn default() -> Self {
        Self {
            srv: [NullKind::SrvTexture2D, NullKind::SrvTexture2DArray, NullKind::SrvTexture3D, NullKind::SrvTextureCube, NullKind::SrvBuffer],
            uav: [NullKind::UavTexture2D, NullKind::UavTexture2DArray, NullKind::UavTexture3D, NullKind::UavTexture2D, NullKind::UavBuffer],
            cbv: NullKind::Cbv,
            hole: NullKind::SrvBuffer,
            fill: NullKind::SrvBuffer,
        }
    }
}
