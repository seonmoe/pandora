# Pandora

Pandora runs a supported Xbox Series X|S title's original x86-64 executable on Windows. It implements the console APIs the executable imports, translates D3D12.X work to host Direct3D 12 and compiles RDNA2 shaders to DXIL. The graphics backend uses the engine's own resource identity and publication points for supported texture and geometry uploads.

## A note from the developer

Pandora is a non-commercial project maintained by one developer. It does not collect money or donations, and it never will. The project does not distribute unlicensed game files, does not support their distribution and has nothing to do with any repacks. Pandora contains no copyrighted game code, shaders, or assets. Users must supply their own compatible binary and data packages. Pandora is an independent research project and is not affiliated with, endorsed by or connected to the game's developer or publisher.

## Requirements

- Windows 10 or 11 x64 and an x86-64 CPU with AVX2.
- GeForce RTX 20 series (Turing) or newer, or a GPU with equivalent Direct3D 12 support. The launcher checks for mesh shaders tier 1, DXR tier 1.1, Shader Model 6.6, Resource Binding Tier 3 and Enhanced Barriers. NVIDIA driver 526.98 or newer is required.
- RTX 30 or 40 series cards with 10–12 GiB or more dedicated VRAM are the comfortable target. With less than 10 GiB the launcher recommends the Performance preset. Resizable BAR is optional.
- A supported executable build and its matching console package files, supplied by you. Keep those files and all saves, caches and captures outside the checkout.
- For a source build, Rust via rustup and the MSVC C++ build tools with a Windows SDK. The checkout selects Rust 1.98.1 and the Windows MSVC target.

## Start Pandora

Double-click **pandora.exe**. If Pandora needs your game files, choose their folder in the window. Pick a graphics preset and, on a compatible NVIDIA card, choose whether to download DLSS. Frame generation starts off.

Double-click and `pandora play` both check translated shaders and the recorded Direct3D 12 pipelines for the active GPU and driver. **Prepare now** fills both caches and shows how much is ready, the rate and the estimated time remaining. You can cancel and resume on the next launch. **Start now** opens the game and continues preparation in the background. A game build needs a play session to record any pipelines Pandora has yet to encounter. Textures are converted and uploaded as the game requests them.

**F1** opens settings, including the graphics preset, upscaling, frame generation, controls and shader preload. Use **Save and Restart** to apply settings that require a restart. **F2** toggles the performance advisor and **F3** toggles the stats panel. The window title shows FPS, frame time and draws per frame.

Pandora keeps launcher settings and play logs in `%LOCALAPPDATA%\victory` by default. Launch errors show the log path. `VICTORY_HOME` relocates the directory. Use `pandora config` to see the resolved cache and data paths. See the [example configuration](victory.example.toml) and the [environment reference](docs/environment.md).

## Build from source

Run this in PowerShell from the checkout. Open `target\release\pandora.exe` when the build finishes.

```powershell
cargo build --release --locked -p pandora
```

The windowed launcher and `pandora play` select the hybrid backend with native bindless descriptors and async compute. Software ray tracing is the default. The launcher can offer the Microsoft D3D12 Agility SDK where needed. For command-line options and developer overrides, see `pandora play --help`.

## Known issues

- Cold pipeline caches can stall loading or leave draws missing while the game builds pipelines.
- Foliage, decals, distant geometry and texture transitions can show rendering defects. Frame generation can add visible noise.
- Performance varies by scene and can drop in fast-moving scenes. Compatibility depends on the executable build.

See the [architecture](docs/architecture.md), [development guide](docs/development.md) and [asset policy](docs/asset-policy.md).

## Credits

- Upstream contributors

- Claude Opus 5.5

- OpenAI GPT-6.2 Astra

## License and versioning

Pandora is built on top of the V codebase (GPL-3.0) and is distributed under GPL-3.0-or-later.

Original copyright and License notices remain in the source. See [LICENSE](LICENSE) and the [BCPack notice](docs/asset-policy.md#bcpack-format-constants).

Pandora uses semantic versioning starting at 0.2.0. See the [changelog](CHANGELOG.md).
