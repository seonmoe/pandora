//! The phase-2 binding interface the recorder consumes. Only the traits and the plain data they
//! return live here; phase 2 (logical bindings, `ProgramLayout`, `BindingState`) implements them.

use super::{BindPoint, RootLayout, State, Subs, TrackedResource};
use std::sync::Arc;

/// The value of one root parameter in a snapshot (or set directly by a leaf).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RootArg {
    /// The snapshot does not set this parameter (constants, or a parameter a direct leaf owns).
    Unbound,
    /// GPU descriptor handle of a table in the bound shader-visible heap.
    Table(u64),
    /// Root views by GPU virtual address.
    Cbv(u64),
    Srv(u64),
    Uav(u64),
}

/// Root constant words a snapshot carries for one constants parameter.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct RootConstants {
    pub param: u32,
    pub offset: u32,
    pub words: Vec<u32>,
}

/// One resource range a draw/dispatch reaches through its bindings, with the state the access
/// needs (from the phase-2 `BindingUseManifest`), e.g. `PIXEL_SHADER_RESOURCE` for a sampled
/// texture or `UNORDERED_ACCESS` with `write` for a UAV the shader stores to.
#[derive(Clone)]
pub struct Access {
    pub resource: Arc<TrackedResource>,
    pub subs: Subs,
    pub state: State,
    pub write: bool,
}

/// An immutable materialization of a binding state under one root layout: what the recorder
/// puts on the list for the lanes it asked for. Identity is `key` (layout, lane versions, view,
/// sampler and resource generations); a snapshot is retained by every list that used it, so
/// the views and descriptors it refers to stay valid until those lists retire.
pub trait BindingSnapshot: Send + Sync {
    /// Identity of this snapshot (equal keys mean equal root arguments and accesses).
    fn key(&self) -> u64;
    /// The root layout it was made for; the recorder ignores a snapshot for another layout.
    fn layout_key(&self) -> u64;
    /// One entry per root parameter of the layout (shorter means the rest are `Unbound`).
    fn root_args(&self) -> &[RootArg];
    /// Root constants the snapshot sets (engine constant setters usually go to the recorder
    /// directly instead).
    fn root_constants(&self) -> &[RootConstants] {
        &[]
    }
    /// Every resource range the bound views reach, with the state it needs.
    fn accesses(&self) -> &[Access];
}

/// The per-recorder binding state of phase 2 (engine setters write it; the recorder asks for a
/// snapshot only at a draw/dispatch whose lanes are dirty, or after a root layout change).
pub trait BindingSource: Send {
    /// Materializes `lanes` (bit per console recipe lane, 0..3; all four after a layout change)
    /// of `point` for `layout`. `None` means nothing to bind (the gate in phase 2 decides whether
    /// that is allowed); the recorder keeps the previous arguments then.
    fn materialize(&mut self, point: BindPoint, layout: &RootLayout, lanes: u8) -> Option<Arc<dyn BindingSnapshot>>;
}
