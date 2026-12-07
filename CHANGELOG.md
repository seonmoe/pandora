# Changelog

Pandora uses semantic versioning.

## 0.2.4

- Open a windowed first-run setup with graphics presets and resumable shader preparation.
- Publish engine-selected descriptor generations and bind resource views and bounded raw roots by native heap index.
- Submit eligible title compute packets to the host compute queue and publish title fences from their native producers.
- Add experimental native ray tracing and surface reflection diagnostics. Software ray tracing remains the default.

## 0.2.3

- Restore GPU heap relocation and the translated heat haze pass in the default play profile.
- Turn off shader NaN scrubbing by default.
- Enable on-demand texture levels and the small placement pool by default.
- Add diagnostics for full-size render targets, draw outputs before alias reuse and upscaler inputs.
- Fix diagnostics builds with mouse input enabled.

## 0.2.2

- Close texture generation publication on retirement while keeping existing views valid through GPU use.
- Expand native shader translation and census coverage to 183 previously blocked programs.
- Preserve scalar register bits when lowering Wave32 execution masks.
- Batch transient resource transitions when closing command lists.
- Enable mouse look at 0.15 degrees per raw count by default, add action key bindings and let F9 release or recapture the cursor.

## 0.2.1

- Restored live FPS, frame time and draws per frame in the window title.

## 0.2.0

- Released the Windows runtime as `pandora.exe` and adopted the Pandora name.
- Organised the source as a text-only repository. Retained the original licence notices and stored the BCPack format constants as Rust source.
- Included engine texture and geometry publication, GPU descriptor resolution, fence-based resource retirement and RDNA2-to-DXIL shader translation.
- Included standalone native recording, descriptor heap and submission components, plus development hooks for observing engine operations.
- Kept the F1 settings menu and accepted user-supplied executable or directory paths in the launcher.
