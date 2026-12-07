//! Desired and applied state of a recorder, and the pending word of dirty bits.
//!
//! Setters write the desired side and OR a bit into the pending word when the value changed;
//! flushes compare each pending group with what the list already has and emit only differences.

use super::binding::{Access, BindingSnapshot, RootArg};
use super::{RootLayout, RootParam};
use std::sync::Arc;
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;

/// Bits of the pending word.
pub(crate) mod bits {
    pub const ARGS_G: u32 = 1 << 0;
    pub const ARGS_C: u32 = 1 << 1;
    pub const TOPOLOGY: u32 = 1 << 2;
    pub const VIEWPORTS: u32 = 1 << 3;
    pub const SCISSORS: u32 = 1 << 4;
    pub const BLEND: u32 = 1 << 5;
    pub const STENCIL: u32 = 1 << 6;
    pub const DEPTH_BOUNDS: u32 = 1 << 7;
    pub const TARGETS: u32 = 1 << 8;
    pub const VERTEX: u32 = 1 << 9;
    pub const INDEX: u32 = 1 << 10;
    pub const HEAPS: u32 = 1 << 11;
    /// Binding lanes 0..3 (graphics), like the console recipe lanes.
    pub const LANES_G_SHIFT: u32 = 16;
    /// Binding lanes 0..3 (compute).
    pub const LANES_C_SHIFT: u32 = 20;
    pub const LANES_G: u32 = 0xF << LANES_G_SHIFT;
    pub const LANES_C: u32 = 0xF << LANES_C_SHIFT;
}

pub(crate) const MAX_VIEWPORTS: usize = 16;
pub(crate) const MAX_TARGETS: usize = 8;
pub(crate) const MAX_VERTEX_BUFFERS: usize = 32;

/// Root signature, root arguments and root constants of one binding point.
#[derive(Default)]
pub(crate) struct RootState {
    /// Desired layout (from the desired pipeline).
    pub layout: Option<Arc<RootLayout>>,
    /// Key of the root signature on the list (0: none).
    pub applied_layout: u64,
    pub args: Vec<RootArg>,
    /// `None`: unknown on the list (after a root signature change or an indirect command).
    pub applied: Vec<Option<RootArg>>,
    pub consts: Vec<u32>,
    pub applied_consts: Vec<u32>,
    /// Constants parameters whose words on the list are known.
    pub const_valid: u64,
    pub offsets: Vec<u32>,
    /// Parameters that may differ from the list.
    pub dirty: u64,
    /// Accesses of root views set by direct leaves, per parameter.
    pub direct: Vec<Option<Access>>,
    /// The last snapshot applied and the layout it was for.
    pub snapshot: Option<Arc<dyn BindingSnapshot>>,
}

impl RootState {
    /// Takes `layout` as the desired one. Returns whether it changed (then every argument is
    /// unbound and every lane must be materialized again).
    pub fn set_layout(&mut self, layout: &Arc<RootLayout>) -> bool {
        if self.layout.as_ref().is_some_and(|l| l.key == layout.key) {
            return false;
        }
        let n = layout.params.len();
        let (offsets, words) = layout.constant_offsets();
        self.args = vec![RootArg::Unbound; n];
        self.consts = vec![0; words as usize];
        self.applied_consts.resize(words as usize, 0);
        self.offsets = offsets;
        self.direct = vec![None; n];
        self.snapshot = None;
        self.dirty = if n == 64 { u64::MAX } else { (1u64 << n) - 1 };
        self.layout = Some(layout.clone());
        true
    }

    /// Forgets what the list has (a new list, or a root signature change on it).
    pub fn invalidate_applied(&mut self) {
        self.applied_layout = 0;
        self.applied = vec![None; self.args.len()];
        self.const_valid = 0;
        self.dirty = if self.args.len() == 64 { u64::MAX } else { (1u64 << self.args.len()) - 1 };
    }

    /// Words of constants parameter `param`.
    pub fn words(&self, param: usize) -> std::ops::Range<usize> {
        let Some(RootParam::Constants { words }) = self.layout.as_ref().and_then(|l| l.params.get(param).copied()) else {
            return 0..0;
        };
        let at = self.offsets[param] as usize;
        at..at + words as usize
    }
}

/// Fixed-function graphics state (desired or applied).
#[derive(Clone, PartialEq)]
pub(crate) struct Fixed {
    pub topology: D3D_PRIMITIVE_TOPOLOGY,
    pub viewports: Vec<D3D12_VIEWPORT>,
    pub scissors: Vec<RECT>,
    pub blend: [f32; 4],
    pub stencil: u32,
    pub depth_bounds: (f32, f32),
    pub rtvs: Vec<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub dsv: Option<D3D12_CPU_DESCRIPTOR_HANDLE>,
    pub vbs: [D3D12_VERTEX_BUFFER_VIEW; MAX_VERTEX_BUFFERS],
    pub ib: Option<D3D12_INDEX_BUFFER_VIEW>,
}

impl Default for Fixed {
    fn default() -> Self {
        Self {
            topology: D3D_PRIMITIVE_TOPOLOGY(0),
            viewports: Vec::new(),
            scissors: Vec::new(),
            blend: [1.0; 4],
            stencil: 0,
            depth_bounds: (0.0, 1.0),
            rtvs: Vec::new(),
            dsv: None,
            vbs: [D3D12_VERTEX_BUFFER_VIEW::default(); MAX_VERTEX_BUFFERS],
            ib: None,
        }
    }
}

/// What the list has of the fixed-function state; a `false` flag means unknown (a new list or
/// after an indirect command that rewrote it).
#[derive(Default)]
pub(crate) struct Applied {
    pub fixed: Fixed,
    pub topology: bool,
    pub viewports: bool,
    pub scissors: bool,
    pub blend: bool,
    pub stencil: bool,
    pub depth_bounds: bool,
    pub targets: bool,
    /// Vertex buffer slots known on the list.
    pub vbs: u32,
    pub ib: bool,
    pub heaps: Vec<usize>,
    pub pso: u64,
}
