# Pandora repository guidelines

Keep all title files and game-derived data outside this repository. Use neutral names in source, comments, fixtures, documentation, paths and commits. Read the [asset policy](docs/asset-policy.md) before adding files.

Read the [architecture](docs/architecture.md) before changing code across crates. The [development guide](docs/development.md) records the current commands and test exclusions. Keep configuration readers, launch defaults and the [environment inventory](docs/environment.md) in sync.

- Use the pinned Windows MSVC toolchain and `--locked` for Cargo builds and checks. Keep release and diagnostics builds in their respective profiles.
- Always exclude `inplace::tests::warp_` and any other test that opens a D3D12 heap over existing addresses or file mappings. Keep `VICTORY_INPLACE` and `VICTORY_INPLACE_PROBE` off.
- Preserve existing formatting and line endings. Do not run `cargo fmt` over the repository.
- Preserve source provenance and licence notices. Use module docs and comments to explain why behaviour matters and which checks establish it. Give every new unsafe block a `SAFETY` comment.
- Return structured errors at tooling boundaries and HRESULTs at console API boundaries. Avoid unwinding through title calls and recover poisoned shared locks where the surrounding code does.
- Reuse shared switch readers when adding a switch. Keep opt-in diagnostics off by default and avoid work where their instrumentation is disabled.
- Use synthetic fixtures that run without title files. Before committing, confirm the staged asset policy and inspect the staged diff.
