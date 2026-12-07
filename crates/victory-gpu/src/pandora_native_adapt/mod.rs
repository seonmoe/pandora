//! The title adaptor between the console engine (console build 1.0.2.1) and the native
//! recorder ([`crate::pandora_native_rec`]) and submit owner ([`crate::pandora_native_submit`]).
//! Title compute commands share the physical recording with graphics, with
//! a diagnostics observer available for checking the engine hand-offs.
//!
//! - [`states`]: the engine's resource state codes, scope bits and subresource selectors, the
//!   three decoded tables (sync / access / layout, the engine records D3D12 enhanced barriers
//!   itself), the "already compatible" rule, and the mapping to R1's [`ResState`](crate::pandora_native_rec::ResState)
//!   and legacy states.
//! - [`roots`]: the console root parameter numbering per program (tables, root views by VA,
//!   root constants) and the host [`RootLayout`](crate::pandora_native_rec::RootLayout) it maps to.
//! - [`sync`]: fence tokens, the classification of the title's fences and labels for S1, and the
//!   mirror of label values into the title's own memory (CPU stores at completion, never heaps at
//!   title addresses).
//! - [`manifest`]: the hook manifest keyed by the executable's SHA-256.
//! - [`observer`]: normalization of each hooked operation into R1/S1 calls, counted only, with
//!   the facade/leaf dedupe rule.
//! - [`shadow`]: diagnostics: the hooked barriers and first-use records fed into R1 recorders
//!   in shadow mode (null sink), compared per subresource with the engine's own states.

pub mod commands;
pub mod compute;
pub mod manifest;
pub mod observer;
#[cfg(windows)]
pub mod progress;
#[cfg(windows)]
pub mod queries;
pub mod roots;
#[cfg(any(feature = "diagnostics", test))]
pub mod shadow;
pub mod states;
pub mod sync;

#[cfg(test)]
mod tests;
