# Frame capture and replay

Pandora's Windows diagnostics build can record host D3D12 work and replay it from local files. Keep captures, replay output and any title data outside the repository. Capture drains the GPU at several points and can require substantial disk space and memory.

```powershell
cargo build --locked --profile diag -p pandora --features diagnostics
.\target\diag\pandora.exe play 'D:\TitleFiles' --set VICTORY_RECORD=D:\PandoraCaptures --set VICTORY_RECORD_AT=f120
.\target\diag\pandora.exe replay 'D:\PandoraCaptures' --loops 5 --timing lists
```

`VICTORY_RECORD_AT` accepts seconds or a present count prefixed with `f`. A `go` file in the capture root also triggers recording. `VICTORY_RECORD_FRAMES` defaults to one. The replay argument accepts the recording root or a capture directory.

Read `notes.txt` in the capture for omitted work and `failed.txt` if capture fails. Replay defaults to restoring changed inputs between loops and reporting list timing. Use `--timing detailed` for command-level timestamps, which add instrumentation overhead. The default image path is `replay.png` in the capture directory. Compare replay under the same driver and adapter. [Recorder](../crates/victory-gpu/src/replay/mod.rs) · [Replay options](../apps/pandora/src/replay.rs)
