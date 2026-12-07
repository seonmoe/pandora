//! Shader binding contract for the native descriptor heap. Whole-heap
//! selectors resolve persistent console slot numbers through the recording's
//! directory. A transient recipe supplies an offset into a recorder's array
//! of persistent heap indices in the console's 32-byte units.

use std::cell::Cell;

/// Native surface scene geometry tables are indexed by DXR GeometryIndex.
/// Words in a row describe the position, index and transform inputs of
/// the same BLAS build, in that order. Descriptor slot zero marks absence.
pub mod ray_geometry {
    pub const ROW_WORDS: usize = 12;
    pub const ROW_BYTES: u32 = 4 * ROW_WORDS as u32;
    pub const INDEX_OFFSET: u32 = 16;
    pub const TRANSFORM_OFFSET: u32 = 32;
    pub const FLAGS_OFFSET: u32 = 44;
    pub const SCENE_INPUTS: u32 = 2;
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum BindingAbi {
    #[default]
    Legacy,
    NativeHeap,
}

impl BindingAbi {
    /// Appended to the translation and pipeline keys only for the native ABI.
    pub fn cache_tag(self) -> &'static [u8] {
        match self {
            Self::Legacy => b"",
            Self::NativeHeap => b"native-heap-v23\0",
        }
    }
}

thread_local! {
    static ABI: Cell<BindingAbi> = const { Cell::new(BindingAbi::Legacy) };
}

pub fn binding_abi() -> BindingAbi {
    ABI.get()
}

/// Selects the ABI for the translation and its cache lookups on this thread,
/// including linked stages and codegen retries.
pub fn with_binding_abi<T>(abi: BindingAbi, f: impl FnOnce() -> T) -> T {
    struct Restore(BindingAbi);
    impl Drop for Restore {
        fn drop(&mut self) {
            ABI.set(self.0);
        }
    }
    let _restore = Restore(ABI.replace(abi));
    f()
}

pub fn native_heap() -> bool {
    binding_abi() == BindingAbi::NativeHeap
}

/// First slot after the persistent views and tables.
pub const NATIVE_IDENTITY_SLOTS: u32 = 0x58000;
/// Last slot in the 1M-slot native heap.
pub const NATIVE_NULL_SLOT: u32 = 999_999;
/// The native heap's raw UAVs for title memory windows. The first is a raw
/// null UAV for missing and read-only pages. Directory copy numbers are
/// relative to this base. Table snapshots end before the window.
pub const NATIVE_MEMORY_SLOTS: u32 = 4096;
pub const NATIVE_MEMORY_BASE: u32 = NATIVE_NULL_SLOT - NATIVE_MEMORY_SLOTS;
/// A typed null for each DXIL resource kind and return type, per SRV/UAV.
pub const NATIVE_NULL_KINDS: u32 = 13;
pub const NATIVE_NULL_TYPES: u32 = 3;
pub const NATIVE_NULL_BANK: u32 = NATIVE_MEMORY_BASE - 2 * NATIVE_NULL_KINDS * NATIVE_NULL_TYPES;
/// The high bit of the meta record's address/stride word marks a slot that
/// had no published backing. Its other fields still describe an empty view.
pub const NATIVE_UNBOUND: u32 = 1 << 31;

pub const fn null_view_slot(kind: u32, scalar: u32, uav: bool) -> u32 {
    NATIVE_NULL_BANK + (kind + uav as u32 * NATIVE_NULL_KINDS) * NATIVE_NULL_TYPES + scalar
}
/// Raw root SRV in space 1. Entry N holds four little-endian dwords
/// (byte bias, address low, last logical byte, stride | address high).
pub const SLOT_NATIVE_META: u8 = 248;
pub const NATIVE_META_BYTES: u32 = 16;
/// A recording's page offsets, indexed by the high bits of a title slot.
/// The pages themselves are stored after the physical view metadata in t248.
pub const SLOT_NATIVE_DIRECTORY: u8 = 247;
pub const NATIVE_PAGE_SHIFT: u32 = 8;
/// Byte offset of the recipe index ring in t248, after the physical view
/// records and logical directory pages. Dword zero is a permanent null.
pub const NATIVE_DIRECTORY_PAGES: u32 = 32 * 1024;
pub const NATIVE_INDEX_BASE: u32 = (NATIVE_NULL_SLOT + 1) * NATIVE_META_BYTES
    + NATIVE_DIRECTORY_PAGES * (4 << NATIVE_PAGE_SHIFT);
pub const NATIVE_INDEX_WORDS: u32 = 8 * 1024 * 1024;
/// Byte offsets with this bit name a table in the logical persistent pool.
/// Untagged table offsets name dwords relative to `NATIVE_INDEX_BASE`.
pub const NATIVE_LOGICAL_TABLE_BIT: u32 = 1 << 31;
