# Developing Pandora

## Build and lint

Use the pinned Windows MSVC toolchain from the repository root. Build profiles keep separate output directories.

```powershell
cargo build --release --locked -p pandora
cargo build --locked --profile diag -p pandora --features diagnostics
cargo clippy --workspace --all-targets --locked -- -D warnings
cargo clippy --workspace --all-targets --all-features --locked -- -D warnings
```

The `diagnostics` feature enables debug and trace logging, GPU captures and additional instrumentation. Plain release logging is capped at INFO. Set `VICTORY_LOG` for a diagnostic run, with `RUST_LOG` as the fallback. See the [environment reference](environment.md) for individual readers and their defaults.

For GPU pass timestamps with release code generation, build with `cargo build --release --locked -p pandora --features victory-hle/gpu-profiling` and run with `VICTORY_GPU_PASSES=1`. The report gives GPU queue intervals, native acceleration-structure command counts and TLAS instance counts for each submission window. Its QPC boundaries align with DXGI Present traces. GPU intervals can overlap across queues, and timestamp insertion adds recording and GPU work. Add `VICTORY_GPU_PASSES_RT_ONLY=1` to group ordinary work into contiguous intervals and retain individual timestamps for native RT commands.

The full report totals pipeline intervals before limiting the ranked pipeline rows. It also times barrier batches, copies, clears, resolves, in-list synchronization and gaps between draws using the same pipeline and attachments. A barrier interval covers the original driver call, including all transitions in that batch. Fence waits at physical list splits execute on the queue. The report counts those waits and measures the gap across a wait edge when both adjacent submissions are timed. That gap can include submission delay.

For host frame attribution, set `VICTORY_CPU_FRAME_TRACE` to an existing empty directory outside the checkout and use the diagnostics build. The recorder writes per-thread QPC files with the render frame, packet publication, list checkout, native Execute, Present and known GPU waits. Run `python scripts/cpu_frame_path.py <trace-directory> <presents.csv>` with NumPy and the matching QPC-calibrated DXGI capture. The report counts frames whose recorded edges join and gives the reason when a join is incomplete. Time in uninstrumented engine scheduler edges and inside DXGI is reported separately from observed GPU waits.

## Tests

Use synthetic inputs. Leave optional title paths unset and run focused tests with the same exclusions as the workspace command.

```powershell
cargo test --release --workspace --locked -- --skip inplace::tests::warp_
cargo test --release --locked -p victory-gpu --features diagnostics -- --skip inplace::tests::warp_
```

Always skip tests that open D3D12 heaps over existing addresses or file mappings, including when selecting tests by name or running ignored tests. Keep `VICTORY_INPLACE` and `VICTORY_INPLACE_PROBE` off. GPU-dependent tests may skip when the required device is unavailable. The replay integration tests require Windows and `diagnostics`.

The parser and report tests can be run without title files.

```powershell
python -B -m unittest discover -s scripts -p 'test_*.py'
python -B -m unittest discover -s tests -p 'test_*.py'
Invoke-Pester .\scripts\tests
```

The cgroup sampler tests use Linux file-descriptor APIs and expect `/proc/pressure/memory` to be readable. On a Linux host with PSI enabled, run `python3 -B -m unittest discover -s tests/linux -p 'test_*.py'`.

## Streaming and texture uploads

Compare the same visible scene and camera movement with `--set VICTORY_GPU_DETILE=0` and `--set VICTORY_GPU_DETILE=1` after warming the shader cache. This switch also affects the existing staging path. The engine path keeps linear and small images on the CPU. For eligible tiled images with at least 64 KiB of linear footprints, it batches compute work ahead of the COPY queue. It falls back to CPU detiling for unsupported layouts, oversized sparse snapshots, preparation failures and diagnostic digest runs. An extra queue dependency and additional VRAM traffic can outweigh the CPU saving. The default remains off.

In a diagnostics build, the engine detile report separates snapshot and CPU detile time in nanoseconds, counts CPU and GPU uploads, and reports linear bytes and fallbacks. Set `VICTORY_LOG=info,victory_hle::modules::dstorage::stages=trace` to collect interval totals for file reads, zlib, BCPack, its scalar reference check, scatter and publication. The counters sum elapsed time on workers, including scheduling delays and retries. Parallel time overlaps, so these values cannot be added to frame time. Compare them with the frame trace and GPU queue timestamps.

## Console CPU bench

Set `VICTORY_BENCH_DIR` to an external directory when running a diagnostics build on the supported executable. The recorder samples up to twelve nonempty, replayable calls per descriptor builder. Run `pandora bench <snapshot> --image <executable>` on one captured file. It maps the original image, restores the captured CPU ranges, and compares the original writes with the native recipe decoder's group, destination slot and source handle. It also compares the resulting 32-byte records word by word. The persistent replay supplies the device's single-record copy operation through a local CPU shim.

The descriptor capture currently covers calls with clean referenced bank cells. Dirty cells require the engine's allocation, copy and view-creation state. Keep every snapshot and replay log outside the checkout.

The scene prebuild capture stores the engine's request and rows, buffer state, and the live instance and SDK input bytes. Replay runs the original CPU filtering and serialization. The bench supplies the captured lock, backing selection and SDK sizes at the respective boundaries. The recorder snapshot reports its four borrowed array counts. These checks cover CPU inputs to the SDK builder. A GPU build through the shader translator would be a translated result.

With the engine texture hooks active, the bench also captures streaming publication through the view-creation edge. It checks backing changes, publication counters and the live native mip request. This covers populated views and deferred publications. Copy completion, GPU sampling and the typed-null writeback remain outside this check.

## Input bindings

`pandora play` starts with [the default keymap](../config/keymap.txt) and a mouse look sensitivity of 0.15 degrees per raw mouse count. Use F9 to release or recapture the cursor. F1 can save the sensitivity and invert Y for the next start. Set `VICTORY_KEYMAP` to a custom file with one `KEY = TARGET` binding per line. A target can be a pad button, a movement direction or a hexadecimal action ID for a supported title build. Left and right mouse buttons provide right and left trigger input, including acceleration and brake in a vehicle. For the legacy `bindings.ini` format and its F1 editor, set `VICTORY_MNK_BINDINGS` to the file.

## Preload shaders

Play checks the selected adapter before opening the shader preparation window. The launch log records the adapter's PCI IDs, dedicated VRAM, the driver version, feature tiers, Enhanced Barriers and effective GPU upload heap support. The latter requires Resizable BAR on discrete GPUs and is shared with the host's memory code.

When a known GPU reports DXR 1.1 or later and runs ray tracing on shader cores, play shows a low-frame-rate warning with **Continue** and **Quit**.

Both play entry points check the standalone translations and try to load the recorded pipeline descriptions from the serialized D3D12 library. The play recipe book, observed pipeline keys and static sampler order live under `cache/pipelines/<game executable hash>`. The original supported build can import the previous unscoped recipe book. A missing inventory keeps preparation incomplete. The saved shader choice applies to the scanned game build and Pandora's version, translation settings, adapter and driver. Preparation checkpoints the driver library and reuses previously published translations after cancellation.

Use `pandora play <path> --preload` or F1's **Preload Shaders** to prepare before launch. Use `pandora play <path> --prepare-only` for the same preparation from a script. Pass the same profile and `--set` arguments as the intended play run. The separate `pandora preload <folder>` development command uses the environment and the recipe book from direct `run` sessions. It normally uses their used-pipeline list when present. `--all` selects every known recipe and `--jobs` limits parallel work. [Play preparation](../apps/pandora/src/setup_shaders.rs) · [Cache keys](../crates/victory-gpu/src/shader_cache.rs)

## Repository tools

- `scripts/bench.ps1` runs controlled diagnostics sessions and summarises frame intervals. Keep its input and result directories outside the checkout. Both this script and `scripts/summarize-frame-log.py` retain diagnostics and return a failing exit code if the measurement window lacks Present results, has a gap in the reported windows or contains a final result other than `S_OK`. The final result includes any retry. The separate occlusion count is unknown for older logs. A successful Present alone does not confirm scanout. Reprocess older summaries with `-From` before using `-Compare`. Run `python -B scripts/test_frame_summary.py` to check both readers against synthetic logs.
- `scripts/play-rig.ps1` provides Windows hardware checks and a session summary. `-Check` prints its selected settings and command. `scripts/watch-rig.ps1` monitors an active run.
- `scripts/summarize-frame-log.py`, `scripts/compute_pipeline_timing.py` and `scripts/faultbook.py` analyse local diagnostics. The [replay guide](replay.md) documents frame capture and replay.
- `pandora upscaler-check` probes Streamline with synthetic inputs. `--validate-framegen --combined` exercises both super resolution and frame generation on compatible hardware. See `pandora upscaler-check --help`.
- The [resource lifetime probe](research/resource-retention.md) checks D3D12 copies with synthetic buffers and documents a Linux cgroup observation method.
- SDK fetchers are used by the CLI and the `Get-*.cmd` wrappers. Install vendor files outside tracked paths and keep their original licence files.

## Contributing

Keep game names and game data out of source, tests, documentation, reports shared through the repository and commit messages. Submit original code and synthetic fixtures. Keep provenance and licence notices with the code they cover. See the [asset policy](asset-policy.md).

```powershell
cargo xtask install-hooks
cargo xtask policy
cargo xtask policy --staged
python scripts/generate_environment.py --check
```

Keep existing formatting in untouched code. Pandora does not run a repository-wide `cargo fmt` gate. Use small commits with a clear area and purpose.
