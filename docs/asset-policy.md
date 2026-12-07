# Asset policy

Keep all title files and anything derived from them outside the Pandora repository. This applies to every file, including comments, documentation, tests, string literals and Git history.

Prohibited material includes executable code and data, assets, archives, shaders, extracted tables, disassembly, screenshots, recordings and logs containing proprietary material.

Permitted material includes original interoperability code, build fingerprints, per-build offsets, byte-pattern signatures for locating functions or data, small interoperability constants and original synthetic test fixtures. Use neutral names for the title, its files and its runtime objects.

## BCPack format constants

`crates/victory-formats/src/bcpack-tables.rs` holds the constant
tables of the BCPack format (entropy models, index rank tables, control
codes, per-format dictionaries). A BCPack stream cannot be decoded without
exactly these tables and they cannot be derived, so they ship with VIctory
by the VIctory project owner's decision (2026-11-23). Pandora stores the same
constants as Rust source. The original notice treats them as part of the
format and outside the repository's licence. Nothing else of this kind is accepted.

## Enforcement

The example configuration gives each local path a separate purpose and keeps persistent data outside the cache. Pandora uses `ensure_outside_repo` to guard paths for title data and derived files. [Example configuration](../victory.example.toml) · [Runtime guard](../crates/victory-core/src/policy.rs)

`cargo xtask policy` scans tracked and non-ignored files. `cargo xtask policy --staged` scans the staged additions and modifications. The policy allowlists file types, limits files to 1 MiB and checks for binary signatures, NUL bytes and long encoded runs. Install the pre-commit hook with `cargo xtask install-hooks`. [Policy source](../xtask/src/policy.rs)

If prohibited material enters history, alert the maintainer so the affected history can be scrubbed.
