# Pandora environment reference

Regenerate this file with `python scripts/generate_environment.py`. Use `--check` to check for drift.

The **Fresh play** column shows what the built-in launcher supplies before title startup, on Series X
with default CLI options and no saved settings. It also names values the launcher can supply
conditionally. **Unset** means play supplies no value for that input. **Inherited** means the
parent environment can supply it. The **Reader when unset** column describes the value or result
at the reading site. A conditional default follows the linked code, for example when it depends
on another option, a device capability or a path lookup.

Play checks its startup actions, reads saved F1 choices and assembles the title environment.
It clears inherited `VICTORY_*` entries except the keep-list, then applies its settings.
Use F1 for user settings. For scoped development runs, `play --set NAME=value` overrides launcher
settings. F1 menu state and restart transport have their own inputs. [Launcher](../apps/pandora/src/play.rs)

**Keep `VICTORY_INPLACE` and `VICTORY_INPLACE_PROBE` off.**
Opening D3D12 heaps over existing addresses or file mappings has caused driver crashes.

F1 rows show the corresponding menu label. **Play** marks settings supplied by the built-in
launcher. **Dev** covers renderer experiments, diagnostics and internal switches, including
opt-in instrumentation that does no work while disabled. Host, Cargo and test inputs are also
listed. An **on** or **off** reader result refers to that check. Some settings have multiple
readers. The source links are representative. [Menu](../crates/victory-gpu/src/host/menu.rs) ·
[Switch conventions](../crates/victory-gpu/src/switch.rs)

| Variable | Use | Fresh play | Reader when unset | Read or assignment site |
| --- | --- | --- | --- | --- |
| `BG_COMMIT` | Tool input | inherited | off | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L647) |
| `BIG_FOLDER` | Test | inherited | unset | [`replay_big.rs`](../crates/victory-gpu/tests/replay_big.rs#L347) |
| `BIG_TEXTURES` | Test | inherited | `17_000` | [`replay_big.rs`](../crates/victory-gpu/tests/replay_big.rs#L332) |
| `BIND_MANY` | Tool input | inherited | off | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L536) |
| `CARGO` | Build | build-time | set by Cargo/build script | [`load_probe.rs`](../crates/victory-loader/tests/load_probe.rs#L29) |
| `CARGO_BIN_EXE_pandora` | Build | build-time | set by Cargo/build script | [`cache_paths.rs`](../apps/pandora/tests/cache_paths.rs#L11) · [`census.rs`](../apps/pandora/tests/census.rs#L10) |
| `CARGO_CFG_TARGET_ENV` | Build | build-time | conditional | [`build.rs`](../apps/pandora/build.rs#L20) |
| `CARGO_MANIFEST_DIR` | Build | build-time | set by Cargo/build script / type default | [`census.rs`](../apps/pandora/src/census.rs#L180) · [`main.rs`](../apps/pandora/src/main.rs#L999) · [`translate.rs`](../apps/pandora/src/translate.rs#L1175) |
| `CARGO_PKG_VERSION` | Build | build-time | set by Cargo/build script | [`setup_shaders.rs`](../apps/pandora/src/setup_shaders.rs#L184) |
| `CARGO_TARGET_TMPDIR` | Build | build-time | set by Cargo/build script | [`load_probe.rs`](../crates/victory-loader/tests/load_probe.rs#L28) |
| `COMPUTERNAME` | Host | inherited | unset | [`net.rs`](../crates/victory-hle/src/modules/net.rs#L73) |
| `DXC` | Tool input | inherited | conditional | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L74) |
| `FAKE_PLAY_SECONDS` | Test | inherited | unset | [`play-rig.Tests.ps1`](../scripts/tests/play-rig.Tests.ps1#L28) |
| `FAKE_PRELOAD_EXIT` | Test | inherited | unset | [`play-rig.Tests.ps1`](../scripts/tests/play-rig.Tests.ps1#L37) |
| `HOME` | Host | inherited | unset | [`config.rs`](../crates/victory-core/src/config.rs#L200) |
| `KEEP_UAV` | Tool input | inherited | on | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L560) |
| `LEGACY_SHADER_SOURCE_HASH` | Build | build-time | set by Cargo/build script | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L1036) |
| `LIB66_LOAD` | Tool input | inherited | unset | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L625) |
| `LIB66_STORE` | Tool input | inherited | unset | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L635) |
| `LIB_LOAD` | Tool input | inherited | unset | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L208) |
| `LIB_STORE` | Tool input | inherited | unset | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L227) |
| `LOCALAPPDATA` | Host | inherited | conditional | [`play.rs`](../apps/pandora/src/play.rs#L302) · [`config.rs`](../crates/victory-core/src/config.rs#L197) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L554) |
| `MANY_DROP` | Tool input | inherited | on | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L370) |
| `MANY_ROOTS` | Tool input | inherited | unset | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L240) |
| `MANY_SAME` | Tool input | inherited | off | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L244) |
| `MANY_TWIN` | Tool input | inherited | `0` | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L268) |
| `OUT_DIR` | Build | build-time | unset | [`build.rs`](../apps/pandora/build.rs#L31) |
| `PANDORA_FAST_INTRO` | Dev | inherited | type default | [`run.rs`](../apps/pandora/src/run.rs#L1567) |
| `PANDORA_TEST_ENGINE_LIST_KIND` | Test | inherited | on | [`list.rs`](../crates/victory-gpu/src/list.rs#L4817) |
| `PAST` | Tool input | inherited | `0` | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L507) |
| `RUST_LOG` | Host | inherited | unset | [`logging.rs`](../crates/victory-core/src/logging.rs#L121) |
| `SAMPLERS` | Tool input | inherited | conditional | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L489) |
| `SHIFT` | Tool input | inherited | `0` | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L156) |
| `SM66` | Tool input | inherited | unset | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L570) |
| `STEP` | Tool input | inherited | conditional | [`capture_probe.rs`](../crates/victory-gpu/examples/capture_probe.rs#L286) |
| `SWAP66` | Tool input | inherited | off | [`lut3d_probe.rs`](../crates/victory-gpu/examples/lut3d_probe.rs#L575) |
| `SystemDrive` | Host | inherited | conditional | [`residency.rs`](../crates/victory-gpu/src/residency.rs#L144) |
| `SystemRoot` | Host | inherited | conditional | [`main.rs`](../apps/pandora/src/main.rs#L118) |
| `TEST_UNWATCHED` | Test | inherited | off | [`card_steps.rs`](../crates/victory-gpu/src/host/card_steps.rs#L2232) |
| `USERDOMAIN` | Host | inherited | unset | [`net.rs`](../crates/victory-hle/src/modules/net.rs#L73) |
| `VICTORY_AB` | Dev · diagnostics | unset | unset | [`ab.rs`](../crates/victory-gpu/src/ab.rs#L26) |
| `VICTORY_ACCEPTANCE` | Test | unset | off | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L1731) |
| `VICTORY_ACTIVATE_RAYS` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L157) |
| `VICTORY_AC_ORDER_TEST_CHILD` | Dev | unset | on | [`pandora_async_compute.rs`](../crates/victory-gpu/src/host/pandora_async_compute.rs#L961) |
| `VICTORY_ADAPTER` | F1 · GPU | inherited | automatic adapter selection | [`host.rs`](../crates/victory-shader/src/emit/host.rs#L135) · [`play.rs`](../apps/pandora/src/play.rs#L126) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L186) |
| `VICTORY_ADVISOR` | F1 · WHAT LIMITS FPS (F2) (live) | unset | off | [`panel.rs`](../crates/victory-gpu/src/host/panel.rs#L644) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L233) |
| `VICTORY_ADVISOR_FIRST` | Dev | unset | off | [`panel.rs`](../crates/victory-gpu/src/host/panel.rs#L680) |
| `VICTORY_ALIAS_COPY` | Dev | unset | on | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L1844) |
| `VICTORY_ALIAS_DIRECT` | Dev | unset | off | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L346) |
| `VICTORY_ALIAS_TARGETS` | Dev | unset | off | [`alias_rt.rs`](../crates/victory-gpu/src/alias_rt.rs#L49) |
| `VICTORY_ALLOCATOR_TRIM` | Play | `1` | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L2118) · [`play.rs`](../apps/pandora/src/play.rs#L111) |
| `VICTORY_ALLOCATOR_TRIM_S` | Dev | unset | conditional | [`host.rs`](../crates/victory-gpu/src/host.rs#L2119) |
| `VICTORY_ALLOW_MODDED` | Launcher input | inherited | off | [`native_1440p.rs`](../apps/pandora/src/native_1440p.rs#L40) · [`play.rs`](../apps/pandora/src/play.rs#L134) |
| `VICTORY_ARCHIVE_CHECK` | Dev | unset | off | [`run.rs`](../apps/pandora/src/run.rs#L120) |
| `VICTORY_ASK_EARLY` | Dev | unset | conditional | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L886) |
| `VICTORY_ASK_FIRST` | Dev | unset | off | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L1090) |
| `VICTORY_ASK_HOLD_ALL` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L516) |
| `VICTORY_ASK_ONCE` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L1010) |
| `VICTORY_ASYNC_LOG` | Dev | unset | off | [`xasync.rs`](../crates/victory-hle/src/modules/xasync.rs#L1458) |
| `VICTORY_ASYNC_LOG_MS` | Dev | unset | `5000` | [`xasync.rs`](../crates/victory-hle/src/modules/xasync.rs#L1460) |
| `VICTORY_AUDIO_CAPTURE` | Dev | unset | off | [`main.rs`](../apps/pandora/src/main.rs#L642) · [`capture.rs`](../crates/victory-hle/src/modules/audio/capture.rs#L69) |
| `VICTORY_AUDIO_CAPTURE_OF` | Dev | unset | unset | [`capture.rs`](../crates/victory-hle/src/modules/audio/capture.rs#L84) |
| `VICTORY_BAKE_EXACT` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L284) |
| `VICTORY_BAKE_SOURCES` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L231) |
| `VICTORY_BAKE_TEXTURES_MS` | Dev | unset | unset | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L267) |
| `VICTORY_BARRIER_STATS` | Dev | unset | off | [`barstat.rs`](../crates/victory-gpu/src/barstat.rs#L26) |
| `VICTORY_BARRIER_TEST` | Dev | unset | conditional | [`copystat.rs`](../crates/victory-gpu/src/copystat.rs#L542) |
| `VICTORY_BARRIER_TEST_SECS` | Dev | unset | unset | [`copystat.rs`](../crates/victory-gpu/src/copystat.rs#L547) |
| `VICTORY_BCPACK_CASES` | Test | unset | unset | [`bcpack.rs`](../crates/victory-formats/src/bcpack.rs#L3913) |
| `VICTORY_BCPACK_TABLES` | Test | unset | unset | [`bcpack.rs`](../crates/victory-formats/src/bcpack.rs#L3912) |
| `VICTORY_BENCH_CHUNKS` | Test | unset | unset | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L3714) |
| `VICTORY_BENCH_CS` | Dev | unset | unset | [`indirect.rs`](../crates/victory-gpu/src/indirect.rs#L1134) |
| `VICTORY_BENCH_CSV` | Dev | unset | unset | [`frame_log.rs`](../crates/victory-gpu/src/host/frame_log.rs#L16) |
| `VICTORY_BENCH_DIR` | Dev · diagnostics | unset | unset | [`bench.rs`](../apps/pandora/src/bench.rs#L51) |
| `VICTORY_BENCH_FILE` | Test | unset | unset | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L3595) · [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L3663) |
| `VICTORY_BENCH_LOAD` | Test | unset | `0` | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L2253) |
| `VICTORY_BENCH_N` | Dev | unset | `3` | [`indirect.rs`](../crates/victory-gpu/src/indirect.rs#L1901) |
| `VICTORY_BENCH_S` | Dev | unset | conditional | [`indirect.rs`](../crates/victory-gpu/src/indirect.rs#L1324) |
| `VICTORY_BENCH_THREADS` | Dev | unset | `4` | [`indirect.rs`](../crates/victory-gpu/src/indirect.rs#L2035) |
| `VICTORY_BENCH_WARP` | Dev | unset | off | [`indirect.rs`](../crates/victory-gpu/src/indirect.rs#L1186) |
| `VICTORY_BIND_CACHE` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L2662) |
| `VICTORY_BLOCK_WAY` | Dev | unset | unset | [`indirect.rs`](../crates/victory-gpu/src/indirect.rs#L1898) |
| `VICTORY_BOOK` | Dev | unset | on | [`book.rs`](../crates/victory-gpu/src/book.rs#L77) |
| `VICTORY_BUDGET_PACK` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L2725) |
| `VICTORY_BUFFERS_AHEAD` | Dev | unset | unset | [`ahead.rs`](../crates/victory-gpu/src/ahead.rs#L55) |
| `VICTORY_BUFFER_POOL` | Dev | unset | off / conditional | [`recycle.rs`](../crates/victory-gpu/src/host/recycle.rs#L28) · [`pool.rs`](../crates/victory-gpu/src/pool.rs#L1432) |
| `VICTORY_BUILD` | Build | build-time | set by Cargo/build script | [`panel.rs`](../crates/victory-gpu/src/host/panel.rs#L323) |
| `VICTORY_BUILD_NAME` | Build | build-time | conditional | [`build.rs`](../crates/victory-gpu/build.rs#L64) |
| `VICTORY_BURY_LAG` | Dev | unset | conditional | [`host.rs`](../crates/victory-gpu/src/host.rs#L891) |
| `VICTORY_BVH_BOUNDS` | Dev | unset | on | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L899) |
| `VICTORY_BVH_FENCES` | Dev | unset | on | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L879) |
| `VICTORY_BVH_MISS` | Play | `1` | off | [`intersect.rs`](../crates/victory-shader/src/emit/intersect.rs#L106) · [`play.rs`](../apps/pandora/src/play.rs#L104) |
| `VICTORY_BVH_NO_HIT` | Dev | unset | off | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L905) |
| `VICTORY_CACHE_BVH_NO_HIT_KEY_CHILD` | Test | unset | off | [`shader_cache.rs`](../crates/victory-gpu/src/shader_cache.rs#L1256) |
| `VICTORY_CACHE_CORES` | Dev | unset | on | [`cores.rs`](../crates/victory-gpu/src/cores.rs#L187) |
| `VICTORY_CACHE_DIR` | User configuration | inherited | `[paths].cache_dir` or `<home>/cache` | [`config.rs`](../crates/victory-core/src/config.rs#L107) · [`play.rs`](../apps/pandora/src/play.rs#L129) |
| `VICTORY_CACHE_KEY_CHILD` | Test | unset | off | [`shader_cache.rs`](../crates/victory-gpu/src/shader_cache.rs#L1387) |
| `VICTORY_CALL_STATS` | Dev | unset | off | [`copystat.rs`](../crates/victory-gpu/src/copystat.rs#L1591) |
| `VICTORY_CAPTURE` | Dev · diagnostics | unset | off | [`run.rs`](../apps/pandora/src/run.rs#L830) · [`capture.rs`](../crates/victory-gpu/src/capture.rs#L20) |
| `VICTORY_CAPTURE_AHEAD` | Dev | unset | off | [`capture.rs`](../crates/victory-gpu/src/capture.rs#L411) |
| `VICTORY_CAPTURE_DISPATCHES` | Dev · diagnostics | unset | off | [`dispatch_capture.rs`](../crates/victory-gpu/src/draw/dispatch_capture.rs#L29) |
| `VICTORY_CAPTURE_FRAMES` | Dev | unset | type default | [`capture.rs`](../crates/victory-gpu/src/capture.rs#L92) |
| `VICTORY_CAPTURE_ON_REQUEST` | Dev | unset | off | [`capture.rs`](../crates/victory-gpu/src/capture.rs#L62) |
| `VICTORY_CAPTURE_WORLD` | Dev | unset | off | [`capture.rs`](../crates/victory-gpu/src/capture.rs#L216) |
| `VICTORY_CAPTURE_WORLD_ALSO` | Dev | unset | type default | [`capture.rs`](../crates/victory-gpu/src/capture.rs#L110) |
| `VICTORY_CAPTURE_WORLD_SECONDS` | Dev | unset | unset | [`capture.rs`](../crates/victory-gpu/src/capture.rs#L233) |
| `VICTORY_CARD_ACCOUNTING` | Dev | unset | off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L4921) |
| `VICTORY_CARD_ALL` | Test | unset | off | [`upcheck.rs`](../crates/victory-gpu/src/host/upcheck.rs#L916) |
| `VICTORY_CARD_AWAKE` | Dev | unset | unset | [`awake.rs`](../crates/victory-gpu/src/host/awake.rs#L123) |
| `VICTORY_CARD_BATCH` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L3811) |
| `VICTORY_CARD_BUFFERS` | Dev | unset | off with checked engine queues, on otherwise | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L256) |
| `VICTORY_CARD_BUFFERS_MB` | Dev | unset | unset | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L344) |
| `VICTORY_CARD_BUFFERS_MIN_KB` | F1 · CARD COMPARES FROM (KB) | `64` | unset | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L351) · [`play.rs`](../apps/pandora/src/play.rs#L71) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L282) |
| `VICTORY_CARD_BUFFERS_MIN_MB` | Dev | unset | unset | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L343) |
| `VICTORY_CARD_CPU_HEAP` | Dev | unset | off | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L137) |
| `VICTORY_CARD_FORWARD` | Dev | unset | off | [`card_steps.rs`](../crates/victory-gpu/src/host/card_steps.rs#L421) |
| `VICTORY_CARD_HASH_LEN` | Dev | unset | on | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L4465) |
| `VICTORY_CARD_METER` | Dev | unset | conditional | [`cardmeter.rs`](../crates/victory-gpu/src/cardmeter.rs#L234) |
| `VICTORY_CARD_METER_PASSES` | Dev | unset | off | [`cardmeter.rs`](../crates/victory-gpu/src/cardmeter.rs#L174) |
| `VICTORY_CARD_METER_PIPELINES` | Dev | unset | off | [`cardmeter.rs`](../crates/victory-gpu/src/cardmeter.rs#L394) |
| `VICTORY_CARD_REHASH_RUNS` | Play | `1` | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L3865) · [`play.rs`](../apps/pandora/src/play.rs#L65) |
| `VICTORY_CARD_ROOM_FOR_BUFFERS` | Dev | unset | on | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L402) |
| `VICTORY_CARD_ROOM_FOR_TARGETS_MB` | Dev | unset | off | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L2748) |
| `VICTORY_CARD_ROOM_FOR_TARGETS_SETTLE_MS` | Dev | unset | `20_000` | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L2759) |
| `VICTORY_CARD_SPANS` | Dev | unset | off | [`spans.rs`](../crates/victory-gpu/src/host/spans.rs#L92) |
| `VICTORY_CARD_STEPS` | F1 · CARD STEPS | `2` | conditional | [`card_steps.rs`](../crates/victory-gpu/src/host/card_steps.rs#L79) · [`play.rs`](../apps/pandora/src/play.rs#L67) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L278) |
| `VICTORY_CARD_STEPS_JOIN` | Dev | unset | `0` | [`card_steps.rs`](../crates/victory-gpu/src/host/card_steps.rs#L246) |
| `VICTORY_CARD_STEPS_LEARN` | Dev | unset | off | [`card_steps.rs`](../crates/victory-gpu/src/host/card_steps.rs#L1100) |
| `VICTORY_CARD_WINDOWS_IDLE_MS` | Dev | unset | `0` | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L544) |
| `VICTORY_CBV_ONCE` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L6174) |
| `VICTORY_CBV_WINDOWS` | Dev | unset | on | [`shader.rs`](../crates/victory-shader/src/emit/shader.rs#L350) |
| `VICTORY_CHARACTER_WAIT` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L422) |
| `VICTORY_CHECK_DEGRADE` | Dev | unset | off | [`fg.rs`](../crates/victory-gpu/src/streamline/probe/fg.rs#L41) |
| `VICTORY_CHECK_FG_CAP_2` | Dev | unset | off | [`fg.rs`](../crates/victory-gpu/src/streamline/probe/fg.rs#L67) |
| `VICTORY_CHECK_MOTION` | Dev | unset | off | [`combined.rs`](../crates/victory-gpu/src/streamline/probe/combined.rs#L199) |
| `VICTORY_CHECK_SKIP_EVALUATE` | Dev | unset | off | [`probe.rs`](../crates/victory-gpu/src/streamline/probe.rs#L192) · [`combined.rs`](../crates/victory-gpu/src/streamline/probe/combined.rs#L200) |
| `VICTORY_CHECK_SPLIT_TOKEN` | Dev | unset | off | [`combined.rs`](../crates/victory-gpu/src/streamline/probe/combined.rs#L299) |
| `VICTORY_CHECK_SR_ASYNC` | Dev | unset | off | [`combined.rs`](../crates/victory-gpu/src/streamline/probe/combined.rs#L293) |
| `VICTORY_CHECK_SR_INIT_FAIL` | Dev | unset | off | [`fg.rs`](../crates/victory-gpu/src/streamline/probe/fg.rs#L92) |
| `VICTORY_CHECK_TEARDOWN` | Dev | unset | off | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L2997) |
| `VICTORY_CLEAR_SHADERS` | Launcher input | inherited | off | [`main.rs`](../apps/pandora/src/main.rs#L656) |
| `VICTORY_CLOSE_LEAN` | Dev | unset | conditional | [`host.rs`](../crates/victory-gpu/src/host.rs#L2832) |
| `VICTORY_CLZERO_ASK` | Dev | unset | on | [`console_insn.rs`](../crates/victory-loader/src/console_insn.rs#L28) |
| `VICTORY_CODE_TABLE_AFTER` | Dev | unset | off | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L1475) |
| `VICTORY_COMING_AT_SUBMIT` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L12237) |
| `VICTORY_COMMITTED_QUERY` | Dev | unset | off | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L2827) |
| `VICTORY_COMMIT_FLOOR_MB` | Dev | unset | unset | [`memguard.rs`](../crates/victory-gpu/src/memguard.rs#L113) |
| `VICTORY_COMMIT_GROWTH` | Dev | unset | off | [`residency.rs`](../crates/victory-gpu/src/residency.rs#L50) |
| `VICTORY_COMPILE_MEMORY` | Dev | unset | on | [`compilemem.rs`](../crates/victory-gpu/src/compilemem.rs#L69) |
| `VICTORY_COMPOSER_ASIDE` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L2351) |
| `VICTORY_COMPOSE_NAN` | Dev | unset | on | [`compose.rs`](../crates/victory-gpu/src/compose.rs#L119) |
| `VICTORY_COMPUTE_AHEAD` | Dev | unset | unset | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1366) |
| `VICTORY_COMPUTE_FIRST` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1356) |
| `VICTORY_COMPUTE_KEEP` | Dev | unset | `0` | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1505) |
| `VICTORY_CONFIG` | User configuration | inherited | `victory.toml` in the working directory if present | [`config.rs`](../crates/victory-core/src/config.rs#L169) · [`play.rs`](../apps/pandora/src/play.rs#L127) |
| `VICTORY_CONSOLE_DXC` | Test · cache key | unset | off | [`diff_tests.rs`](../crates/victory-shader/src/emit/diff_tests.rs#L675) |
| `VICTORY_CONTROLS` | F1 · CONTROLS | unset | conditional | [`run.rs`](../apps/pandora/src/run.rs#L879) · [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L1068) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L249) |
| `VICTORY_COPIES_IN_PLACE` | Dev | unset | on | [`place.rs`](../crates/victory-gpu/src/host/place.rs#L43) |
| `VICTORY_COPY_ASK` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L12706) |
| `VICTORY_COPY_BESIDE` | Dev | unset | off | [`titlewrite.rs`](../crates/victory-gpu/src/titlewrite.rs#L48) |
| `VICTORY_COPY_MODE` | Dev | unset | conditional | [`copystat.rs`](../crates/victory-gpu/src/copystat.rs#L402) |
| `VICTORY_COPY_OVER_TITLE` | Dev | unset | conditional | [`list.rs`](../crates/victory-gpu/src/list.rs#L1865) |
| `VICTORY_CPU_FRAME_TRACE` | Dev · diagnostics | unset | unset | [`cpu_frame.rs`](../crates/victory-gpu/src/cpu_frame.rs#L59) |
| `VICTORY_CPU_LOG` | Dev | unset | off | [`cores.rs`](../crates/victory-gpu/src/cores.rs#L568) |
| `VICTORY_CRASH_SAVE` | Dev | unset | type default | [`run.rs`](../apps/pandora/src/run.rs#L938) |
| `VICTORY_D3D12_BACKGROUND` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L1441) |
| `VICTORY_D3D12_DEBUG` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L1348) · [`indirect.rs`](../crates/victory-gpu/src/indirect.rs#L3503) · [`host.rs`](../crates/victory-shader/src/emit/host.rs#L239) |
| `VICTORY_D3D12_DRED` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L2623) |
| `VICTORY_D3D12_GBV` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L1359) · [`host.rs`](../crates/victory-shader/src/emit/host.rs#L247) |
| `VICTORY_D3D12_NAMES` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L2874) |
| `VICTORY_D3D12_WARP` | Dev | unset | off | [`adapter.rs`](../crates/victory-gpu/src/adapter.rs#L34) · [`host.rs`](../crates/victory-gpu/src/host.rs#L1397) |
| `VICTORY_DARK_TITLE` | Dev | unset | unset | [`theme.rs`](../crates/victory-hle/src/modules/theme.rs#L84) |
| `VICTORY_DATA_DIR` | User configuration | inherited | `[paths].data_dir` or `<home>/data` | [`config.rs`](../crates/victory-core/src/config.rs#L110) · [`play.rs`](../apps/pandora/src/play.rs#L130) |
| `VICTORY_DESC_PUBLISH` | Dev | unset | follows `VICTORY_NATIVE` | [`pandora_desc_publish.rs`](../crates/victory-gpu/src/pandora_desc_publish.rs#L109) |
| `VICTORY_DESC_PUBLISH_AUDIT` | Dev | unset | off | [`pandora_desc_publish.rs`](../crates/victory-gpu/src/pandora_desc_publish.rs#L473) |
| `VICTORY_DESC_WHY` | Dev | unset | off | [`descriptor_data.rs`](../crates/victory-shader/src/emit/descriptor_data.rs#L333) |
| `VICTORY_DESERIALIZE_COMPUTE` | Dev | unset | off | [`pipeline.rs`](../crates/victory-gpu/src/pipeline.rs#L927) |
| `VICTORY_DESERIALIZE_DUMP` | Dev | unset | unset | [`device.rs`](../crates/victory-gpu/src/device.rs#L720) |
| `VICTORY_DIFF_ONLY` | Test · cache key | unset | unset | [`diff_tests.rs`](../crates/victory-shader/src/emit/diff_tests.rs#L826) |
| `VICTORY_DIRECT_WRITES` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L12957) |
| `VICTORY_DISPLAY_PROFILE_TEST_IMAGE` | Test | unset | unset | [`heap_budget.rs`](../apps/pandora/src/heap_budget.rs#L186) · [`native_1440p.rs`](../apps/pandora/src/native_1440p.rs#L294) |
| `VICTORY_DISPLAY_REFRESH` | Dev | unset | unset | [`dxgi.rs`](../crates/victory-gpu/src/dxgi.rs#L245) |
| `VICTORY_DLSS` | Play | 1 with DLSS selected and Streamline available | off | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L109) · [`play.rs`](../apps/pandora/src/play.rs#L453) |
| `VICTORY_DLSS_JITTER` | Dev | unset | unset | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L124) |
| `VICTORY_DLSS_MODE` | Play | `quality` with DLSS available | `quality`, or `dlaa` with frame generation alone | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L104) · [`play.rs`](../apps/pandora/src/play.rs#L447) |
| `VICTORY_DLSS_MV` | Dev | unset | unset | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L125) |
| `VICTORY_DLSS_PRESET` | F1 · DLSS MODEL | unset | SDK default (0) | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L112) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L268) |
| `VICTORY_DLSS_RANGE` | Dev | unset | on | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L2109) |
| `VICTORY_DLSS_REACTIVE` | Dev | unset | on | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L126) |
| `VICTORY_DPI_AWARE` | Dev | unset | off | [`lifecycle.rs`](../crates/victory-hle/src/modules/lifecycle.rs#L114) |
| `VICTORY_DRAW_COST` | Dev | unset | off | [`cardmeter.rs`](../crates/victory-gpu/src/cardmeter.rs#L100) |
| `VICTORY_DRAW_FAST` | Dev | unset | follows `VICTORY_NATIVE` | [`pandora_draw_fast.rs`](../crates/victory-gpu/src/pandora_draw_fast.rs#L40) |
| `VICTORY_DRIVER_CACHE` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L1457) |
| `VICTORY_DSP_CONVOLVE` | Dev | unset | on | [`dsp.rs`](../crates/victory-hle/src/modules/dsp.rs#L33) |
| `VICTORY_DSP_GAIN` | Dev | unset | `GAIN` | [`dsp.rs`](../crates/victory-hle/src/modules/dsp.rs#L45) |
| `VICTORY_DSTORAGE_BUFFERS` | Dev | unset | on | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L2604) |
| `VICTORY_DSTORAGE_BUFFER_BUDGET` | Dev | unset | `256` | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L2547) |
| `VICTORY_DSTORAGE_HALF` | Dev | unset | off | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L2105) |
| `VICTORY_DSTORAGE_IO` | Dev | unset | conditional | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L439) |
| `VICTORY_DSTORAGE_LOG` | Dev | unset | off | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L1183) |
| `VICTORY_DSTORAGE_PRIORITY` | Dev | unset | -1 | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L905) |
| `VICTORY_DSTORAGE_RETRIES` | Dev | unset | `12` | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L2860) |
| `VICTORY_DSTORAGE_STAGING_MB` | Dev | unset | `256` | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L358) |
| `VICTORY_DSTORAGE_STUCK_MS` | Dev | unset | `0` | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L1000) |
| `VICTORY_DSTORAGE_TRACE` | Dev | unset | `0` | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L1856) |
| `VICTORY_DSTORAGE_WORKERS` | Dev | unset | conditional | [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L901) |
| `VICTORY_DUALSENSE` | Dev | unset | conditional | [`playstation.rs`](../crates/victory-hle/src/modules/gameinput/playstation.rs#L271) |
| `VICTORY_DUE_INDEX` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L1323) |
| `VICTORY_DUMP_DRAW_SHADER` | Dev | unset | unset | [`capture.rs`](../crates/victory-gpu/src/capture.rs#L488) |
| `VICTORY_DUMP_MATCH` | Dev | unset | unset | [`translate.rs`](../apps/pandora/src/translate.rs#L668) |
| `VICTORY_DUMP_PSO` | Dev | unset | unset | [`device.rs`](../crates/victory-gpu/src/device.rs#L645) |
| `VICTORY_DUMP_RAW` | Dev | unset | off | [`capture.rs`](../crates/victory-gpu/src/capture.rs#L737) |
| `VICTORY_DUMP_READS` | Dev | unset | off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L8407) |
| `VICTORY_DUMP_TARGETS` | Dev | unset | off | [`capture.rs`](../crates/victory-gpu/src/capture.rs#L456) |
| `VICTORY_DUP_CENSUS` | Dev | unset | unset | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L3753) |
| `VICTORY_DXC` | Dev | unset | unset | [`hlsl.rs`](../crates/victory-gpu/src/hlsl.rs#L210) |
| `VICTORY_DXIL` | Dev | unset | unset | [`validator.rs`](../crates/victory-shader/src/emit/validator.rs#L122) |
| `VICTORY_DYNAMIC_SLOTS` | Dev | unset | unset | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L2810) |
| `VICTORY_EARLY_ALL` | Dev | unset | off | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L1544) |
| `VICTORY_EARLY_DEPTH` | F1 · EARLY DEPTH TEST | `1` | off | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L768) · [`play.rs`](../apps/pandora/src/play.rs#L106) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L273) |
| `VICTORY_EARLY_TEXTURES_MS` | Dev | unset | `12` | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L266) |
| `VICTORY_EFFICIENCY_MODE` | Dev | unset | off | [`runtime.rs`](../crates/victory-hle/src/runtime.rs#L284) |
| `VICTORY_EI_NATIVE` | Dev | unset | follows `VICTORY_NATIVE` | [`pandora_native.rs`](../crates/victory-gpu/src/indirect/pandora_native.rs#L34) |
| `VICTORY_EI_NATIVE_REUSE` | Dev | unset | on | [`pandora_native.rs`](../crates/victory-gpu/src/indirect/pandora_native.rs#L39) |
| `VICTORY_EMIT_DUMP` | Dev | unset | unset | [`translate.rs`](../apps/pandora/src/translate.rs#L264) |
| `VICTORY_EMIT_OUT` | Dev | unset | unset | [`translate.rs`](../apps/pandora/src/translate.rs#L787) |
| `VICTORY_ENGINE_BINDINGS_AUDIT` | Dev | unset | off | [`pandora_desc_publish.rs`](../crates/victory-gpu/src/pandora_desc_publish.rs#L131) · [`publication.rs`](../crates/victory-gpu/src/pandora_native_heap/publication.rs#L432) |
| `VICTORY_ENGINE_BINDINGS_PROFILE` | Dev | unset | off | [`profile.rs`](../crates/victory-gpu/src/pandora_native_heap/profile.rs#L59) |
| `VICTORY_ENGINE_DYNAMIC` | Dev | unset | off | [`pandora_engine_dynamic.rs`](../crates/victory-hle/src/pandora_engine_dynamic.rs#L13) |
| `VICTORY_ENGINE_GEOMETRY` | Play | 1 for play and double-click | follows `VICTORY_NATIVE` | [`pandora_engine_geo.rs`](../crates/victory-gpu/src/pandora_engine_geo.rs#L99) · [`play.rs`](../apps/pandora/src/play.rs#L436) |
| `VICTORY_ENGINE_GEOMETRY_CHECK` | Dev | unset | off | [`meter.rs`](../crates/victory-gpu/src/pandora_engine_geo/meter.rs#L66) |
| `VICTORY_ENGINE_TEXTURES` | Play | 1 for play and double-click | off | [`pandora_engine_tex.rs`](../crates/victory-hle/src/pandora_engine_tex.rs#L161) · [`play.rs`](../apps/pandora/src/play.rs#L435) |
| `VICTORY_EXACT_BACK` | Dev | unset | on | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L2885) |
| `VICTORY_EXACT_NO_WAIT` | Dev | unset | on | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L574) |
| `VICTORY_EXIT_CHILD` | Test | unset | on | [`threads.rs`](../crates/victory-loader/src/threads.rs#L421) |
| `VICTORY_F16_NEAREST` | Dev | unset | off | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L965) |
| `VICTORY_FACE_HEADROOM_MB` | Dev | unset | `256` | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L2925) |
| `VICTORY_FACE_WATCH` | Dev | unset | off | [`facewatch.rs`](../crates/victory-gpu/src/facewatch.rs#L54) |
| `VICTORY_FAIL_DUMP` | Dev | unset | unset | [`translate.rs`](../apps/pandora/src/translate.rs#L697) |
| `VICTORY_FAST_CORES` | Dev | unset | `2` | [`cores.rs`](../crates/victory-gpu/src/cores.rs#L405) |
| `VICTORY_FAULT_ASK` | Dev | unset | off | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L1836) |
| `VICTORY_FAULT_BOOK` | Dev · diagnostics | unset | unset | [`faultbook.rs`](../crates/victory-gpu/src/faultbook.rs#L91) |
| `VICTORY_FAULT_BOOK_AT` | Dev | unset | conditional | [`faultbook.rs`](../crates/victory-gpu/src/faultbook.rs#L92) |
| `VICTORY_FAULT_UNLOCKED` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L1921) |
| `VICTORY_FETCH_CHECK` | Dev | unset | off | [`torn.rs`](../crates/victory-gpu/src/host/torn.rs#L35) |
| `VICTORY_FETCH_STEPDOWN` | Dev | unset | on | [`fetchmem.rs`](../crates/victory-gpu/src/fetchmem.rs#L29) |
| `VICTORY_FFX_DLL` | Test | unset | unset | [`pipeline.rs`](../crates/victory-gpu/src/pipeline.rs#L1446) |
| `VICTORY_FG_BARS_CLEAR` | Dev | unset | off | [`fg_rect.rs`](../crates/victory-gpu/src/streamline/fg_rect.rs#L271) |
| `VICTORY_FG_RECT` | Dev | unset | conditional | [`fg_rect.rs`](../crates/victory-gpu/src/streamline/fg_rect.rs#L264) |
| `VICTORY_FIDELITYFX_DIR` | User configuration | SDK directory if discovered for the selected mode | conditional | [`play.rs`](../apps/pandora/src/play.rs#L354) · [`fsr.rs`](../crates/victory-gpu/src/streamline/fsr.rs#L379) |
| `VICTORY_FILE_BACKED_PAGES` | Dev | unset | `[paths].physical_pages_dir` if configured | [`config.rs`](../crates/victory-core/src/config.rs#L114) |
| `VICTORY_FILE_BUFFERED` | Dev | unset | on | [`files.rs`](../crates/victory-hle/src/modules/files.rs#L325) |
| `VICTORY_FILL_TITLE` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L4935) |
| `VICTORY_FILL_WAIT_CHECK` | Dev | unset | off | [`fill_wait.rs`](../crates/victory-gpu/src/host/fill_wait.rs#L14) |
| `VICTORY_FILTER_3D` | Dev | unset | off | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L994) |
| `VICTORY_FIRSTLANE_OWN` | Dev | unset | off | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L12777) |
| `VICTORY_FIRST_HALF` | Dev | unset | on | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L1843) |
| `VICTORY_FOLD_DUMP` | Dev | unset | unset | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L2130) |
| `VICTORY_FORCE_MFG_RTX40` | F1 · FORCE 3X ON RTX 40 (MOD) | unset | unset | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L118) |
| `VICTORY_FORWARD_PLACED` | Dev | unset | off | [`place.rs`](../crates/victory-gpu/src/host/place.rs#L358) |
| `VICTORY_FPS_LINE` | F1 · FPS AT THE TOP (live) | unset | on | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L645) |
| `VICTORY_FRAMEGEN` | Play | 1 if DLSS Frame Generation is selected or ready | off | [`play.rs`](../apps/pandora/src/play.rs#L858) · [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L102) |
| `VICTORY_FRAMEGEN_CYCLE` | Dev | unset | `0` / off | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L2586) · [`fg.rs`](../crates/victory-gpu/src/streamline/probe/fg.rs#L37) |
| `VICTORY_FRAMEGEN_HUDLESS` | Dev | unset | on | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L128) · [`fsr.rs`](../crates/victory-gpu/src/streamline/fsr.rs#L634) |
| `VICTORY_FRAMEGEN_REARM` | Dev | unset | `90` | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L2929) |
| `VICTORY_FRAMEGEN_ROOM_RESERVE` | Play | 1 with a launcher frame generation reserve | off | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L2946) · [`play.rs`](../apps/pandora/src/play.rs#L468) |
| `VICTORY_FRAMEGEN_X` | Play | chosen multiplier, or 0 when ready | `2` | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L2744) · [`play.rs`](../apps/pandora/src/play.rs#L463) |
| `VICTORY_FRAME_INTERVAL_MS` | Dev | unset | unset | [`frame_rate.rs`](../crates/victory-loader/src/frame_rate.rs#L47) |
| `VICTORY_FRAME_INTERVAL_US` | Play | 1000 (uncapped menu choice) | unset | [`frame_rate.rs`](../crates/victory-loader/src/frame_rate.rs#L58) · [`play.rs`](../apps/pandora/src/play.rs#L493) |
| `VICTORY_FRAME_SAMPLES` | Dev | unset | unset | [`host.rs`](../crates/victory-gpu/src/host.rs#L13677) |
| `VICTORY_FRESH_OPEN` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L2067) |
| `VICTORY_FSR_FRAMEGEN` | Play | 1 for eligible FSR 3, 4 for experimental FSR 4 | off | [`fsr.rs`](../crates/victory-gpu/src/streamline/fsr.rs#L361) · [`play.rs`](../apps/pandora/src/play.rs#L480) |
| `VICTORY_FSR_FRAMEGEN_DEBUG` | Dev | unset | off | [`fsr.rs`](../crates/victory-gpu/src/streamline/fsr.rs#L1088) |
| `VICTORY_FSR_PATH` | Dev | unset | off | [`run.rs`](../apps/pandora/src/run.rs#L397) |
| `VICTORY_FSR_STREAMLINE_PRESENT` | Dev | unset | off | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L1373) |
| `VICTORY_FULLSCREEN` | F1 · FULLSCREEN (NO BORDER) | unset | off | [`lifecycle.rs`](../crates/victory-hle/src/modules/lifecycle.rs#L136) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L248) |
| `VICTORY_FULLSCREEN_RES` | Dev | unset | conditional | [`lifecycle.rs`](../crates/victory-hle/src/modules/lifecycle.rs#L142) |
| `VICTORY_FULL_CARD_PASS` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1753) |
| `VICTORY_GAMEPAD_LOG` | Dev | unset | off | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L2711) |
| `VICTORY_GAMEPAD_SHIM` | Dev | unset | off | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L2563) |
| `VICTORY_GAME_DIR` | User configuration | inherited | `[paths].game_dir` if configured | [`config.rs`](../crates/victory-core/src/config.rs#L128) · [`play.rs`](../apps/pandora/src/play.rs#L128) |
| `VICTORY_GD_PROBE` | Dev | unset | type default | [`pandora_gdprobe.rs`](../crates/victory-gpu/src/draw/pandora_gdprobe.rs#L39) |
| `VICTORY_GD_WATCH_OFFSET` | Dev | unset | unset | [`pandora_gdprobe.rs`](../crates/victory-gpu/src/draw/pandora_gdprobe.rs#L21) |
| `VICTORY_GENERIC_PADS` | Dev | unset | on | [`generic.rs`](../crates/victory-hle/src/modules/gameinput/generic.rs#L311) |
| `VICTORY_GPU_DESCRIPTORS` | Play | 1 for play and double-click | off | [`pandora_gpu_desc.rs`](../crates/victory-gpu/src/pandora_gpu_desc.rs#L914) · [`play.rs`](../apps/pandora/src/play.rs#L434) |
| `VICTORY_GPU_DESCRIPTORS_VERIFY` | Dev | unset | off | [`pandora_gpu_desc.rs`](../crates/victory-gpu/src/pandora_gpu_desc.rs#L2258) |
| `VICTORY_GPU_DETILE` | Dev | unset | conditional | [`gpudetile.rs`](../crates/victory-gpu/src/gpudetile.rs#L41) · [`host.rs`](../crates/victory-gpu/src/host.rs#L13892) |
| `VICTORY_GPU_PASSES` | Dev | unset | off | [`pandora_gpupasses.rs`](../crates/victory-gpu/src/pandora_gpupasses.rs#L43) |
| `VICTORY_GPU_PASSES_RT_ONLY` | Dev | unset | off | [`pandora_gpupasses.rs`](../crates/victory-gpu/src/pandora_gpupasses.rs#L49) |
| `VICTORY_GPU_PASSES_WATCH` | Dev | unset | type default | [`pandora_gpupasses.rs`](../crates/victory-gpu/src/pandora_gpupasses.rs#L468) |
| `VICTORY_GPU_RO_CHECK` | Dev | unset | off | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L2589) |
| `VICTORY_GPU_RO_SKIP` | Dev | unset | on | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L2580) |
| `VICTORY_GPU_TIMES` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L2855) |
| `VICTORY_GPU_TIMING` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L2845) |
| `VICTORY_GROUP_SYNC` | Dev | unset | conditional | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L867) |
| `VICTORY_GROUP_WAITS` | Dev | unset | conditional | [`list.rs`](../crates/victory-gpu/src/list.rs#L3783) |
| `VICTORY_GUARD_ASK` | Dev | unset | off | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L3011) |
| `VICTORY_GUARD_HOLES` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L3140) |
| `VICTORY_GUARD_HOT` | Dev | unset | unset | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L2673) |
| `VICTORY_GUARD_REST` | Dev | unset | on / `3000` | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L2633) |
| `VICTORY_HDR_CLAMP` | Dev | unset | on | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L388) |
| `VICTORY_HEAP_HOOKS` | Dev | unset | off | [`heap_hooks.rs`](../crates/victory-gpu/src/heap_hooks.rs#L66) |
| `VICTORY_HEAP_HOOKS_STRICT` | Dev | unset | off | [`heap_hooks.rs`](../crates/victory-gpu/src/heap_hooks.rs#L697) |
| `VICTORY_HEAP_LOOK_QUIET` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L2330) |
| `VICTORY_HEAP_PASS_ASIDE` | Dev | unset | on | [`aside.rs`](../crates/victory-gpu/src/host/aside.rs#L41) |
| `VICTORY_HEAP_RECHECK` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1768) |
| `VICTORY_HEAP_SPREAD` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1354) |
| `VICTORY_HEAP_SYNC` | Dev | unset | on | [`descriptor.rs`](../crates/victory-gpu/src/descriptor.rs#L488) · [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L5378) |
| `VICTORY_HEAP_SYNC_ASIDE` | Dev | unset | on | [`descriptor.rs`](../crates/victory-gpu/src/descriptor.rs#L503) |
| `VICTORY_HEAP_SYNC_AT_SUBMIT` | Play | `1` | off | [`heap_marks.rs`](../crates/victory-gpu/src/heap_marks.rs#L35) · [`play.rs`](../apps/pandora/src/play.rs#L102) |
| `VICTORY_HEAP_SYNC_EARLY` | Dev | unset | conditional | [`descriptor.rs`](../crates/victory-gpu/src/descriptor.rs#L515) |
| `VICTORY_HEAP_SYNC_FIRST` | Play | `1` | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L12050) · [`play.rs`](../apps/pandora/src/play.rs#L98) |
| `VICTORY_HEAP_TEXTURES` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L5003) |
| `VICTORY_HEAP_WINDOWS` | Test | unset | unset | [`heap_sites.rs`](../crates/victory-loader/src/heap_sites.rs#L1861) |
| `VICTORY_HELD_FRAME_MS` | Dev | unset | unset | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L892) |
| `VICTORY_HELD_LEVELS` | Dev | unset | on | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L1554) |
| `VICTORY_HELPER_OWN` | Dev | unset | on | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L731) |
| `VICTORY_HELPER_PRIORITY` | Play | `1` | on | [`cores.rs`](../crates/victory-gpu/src/cores.rs#L469) · [`play.rs`](../apps/pandora/src/play.rs#L79) |
| `VICTORY_HID_PADS` | Dev | unset | on | [`stadia.rs`](../crates/victory-hle/src/modules/gameinput/stadia.rs#L83) |
| `VICTORY_HOME` | User configuration | inherited | Windows `%LOCALAPPDATA%/victory` | [`config.rs`](../crates/victory-core/src/config.rs#L188) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L553) · [`play.rs`](../apps/pandora/src/play.rs#L125) |
| `VICTORY_HOST_LOCK_CHILD` | Test | unset | on | [`host.rs`](../crates/victory-hle/src/host.rs#L218) |
| `VICTORY_HOST_MAX_WAVE` | Dev | unset | unset | [`translate.rs`](../apps/pandora/src/translate.rs#L270) |
| `VICTORY_HOST_RDNA` | Dev | unset | on / off | [`replay.rs`](../apps/pandora/src/replay.rs#L441) · [`translate.rs`](../apps/pandora/src/translate.rs#L274) · [`host.rs`](../crates/victory-gpu/src/host.rs#L1482) |
| `VICTORY_HOST_WAVE` | Dev | unset | `64` | [`main.rs`](../apps/pandora/src/main.rs#L718) · [`replay.rs`](../apps/pandora/src/replay.rs#L439) |
| `VICTORY_HOT_AB` | Dev | unset | unset | [`hot.rs`](../crates/victory-gpu/src/hot.rs#L142) |
| `VICTORY_ICON` | Dev | unset | unset | [`icon.rs`](../crates/victory-hle/src/modules/icon.rs#L189) |
| `VICTORY_IDLE_RECLAIM` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L738) |
| `VICTORY_IMAGE_HOLD` | Dev | unset | unset | [`image_watch.rs`](../crates/victory-hle/src/image_watch.rs#L68) |
| `VICTORY_IMAGE_WATCH` | Dev | unset | unset | [`image_watch.rs`](../crates/victory-hle/src/image_watch.rs#L114) |
| `VICTORY_IME_ENGLISH` | F1 · ENGLISH KEYBOARD | unset | off | [`lifecycle.rs`](../crates/victory-hle/src/modules/lifecycle.rs#L233) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L254) |
| `VICTORY_INDIRECT_BATCH` | F1 · INDIRECT BATCH | `2` | conditional | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L487) · [`play.rs`](../apps/pandora/src/play.rs#L72) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L281) |
| `VICTORY_INDIRECT_CARD_BUDGET` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L2701) |
| `VICTORY_INDIRECT_REST` | Dev | unset | off | [`indirect.rs`](../crates/victory-gpu/src/indirect.rs#L334) |
| `VICTORY_INDIRECT_WIDE` | Dev | unset | unset | [`indirect.rs`](../crates/victory-gpu/src/indirect.rs#L297) |
| `VICTORY_INITIAL_TEXTURE_TEST_CHILD` | Test | unset | on | [`pandora_engine_tex.rs`](../crates/victory-gpu/src/pandora_engine_tex.rs#L1693) |
| `VICTORY_INPLACE` | Dev · keep off | unset | `0` (keep off) | [`inplace.rs`](../crates/victory-gpu/src/inplace.rs#L88) |
| `VICTORY_INPLACE_MB` | Dev | unset | `4096` | [`inplace.rs`](../crates/victory-gpu/src/inplace.rs#L96) |
| `VICTORY_INPLACE_PROBE` | Dev · keep off | unset | off (keep off) | [`inplace.rs`](../crates/victory-gpu/src/inplace.rs#L62) |
| `VICTORY_INPLACE_PROBE_MB` | Dev | unset | conditional | [`inplace.rs`](../crates/victory-gpu/src/inplace.rs#L1592) |
| `VICTORY_INPUT_RECORD` | Dev | unset | unset | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L307) |
| `VICTORY_INPUT_REPLAY` | Dev | unset | unset | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L268) |
| `VICTORY_JOIN_COPIES` | Play | `1` | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L6149) · [`play.rs`](../apps/pandora/src/play.rs#L66) |
| `VICTORY_KEEP_AWAKE` | Dev | unset | unset | [`awake.rs`](../crates/victory-hle/src/awake.rs#L15) |
| `VICTORY_KEEP_FREED` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L681) |
| `VICTORY_KEEP_GUARD_LOCK` | Dev | unset | off | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L3033) |
| `VICTORY_KEEP_RAM_GB` | Dev | unset | unset | [`play.rs`](../apps/pandora/src/play.rs#L1387) |
| `VICTORY_KEEP_SHOWN` | Dev | unset | `1` / off | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L7116) |
| `VICTORY_KEEP_VIEWS` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L7038) |
| `VICTORY_KEYMAP` | Launcher input | inherited | shipped `config/keymap.txt` in mouse and keyboard mode, unless a legacy file is selected | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L1108) · [`mnk.rs`](../crates/victory-hle/src/modules/mnk.rs#L242) · [`play.rs`](../apps/pandora/src/play.rs#L137) |
| `VICTORY_KEYS` | Dev | unset | type default | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L3020) |
| `VICTORY_KEYS_FILE` | Dev | unset | unset | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L3083) |
| `VICTORY_KEYS_FROM` | Dev | unset | off | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L2998) |
| `VICTORY_KNOWN_HOLES` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L2253) |
| `VICTORY_LAND` | Dev | unset | on | [`land.rs`](../crates/victory-gpu/src/land.rs#L46) |
| `VICTORY_LAND_ANYTIME` | Dev | unset | on | [`land.rs`](../crates/victory-gpu/src/land.rs#L502) |
| `VICTORY_LAND_BEFORE_REMAP` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L5323) |
| `VICTORY_LAND_BESIDE` | Dev | unset | on | [`land.rs`](../crates/victory-gpu/src/land.rs#L62) |
| `VICTORY_LAND_ECHO` | Dev | unset | on | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L2500) |
| `VICTORY_LAND_LEAVE` | Dev | unset | unset | [`leave.rs`](../crates/victory-gpu/src/land/leave.rs#L17) |
| `VICTORY_LAND_READS` | Dev | unset | off | [`reads.rs`](../crates/victory-gpu/src/land/reads.rs#L39) |
| `VICTORY_LAND_SKIP` | Dev | unset | off | [`land.rs`](../crates/victory-gpu/src/land.rs#L69) |
| `VICTORY_LAND_TAKEN` | Dev | unset | on | [`land.rs`](../crates/victory-gpu/src/land.rs#L538) |
| `VICTORY_LAND_THREADS` | Dev | unset | unset | [`land.rs`](../crates/victory-gpu/src/land.rs#L54) |
| `VICTORY_LARGE_TEXTURE_FIRST` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L12600) |
| `VICTORY_LATE_WAIT` | Dev | unset | conditional | [`host.rs`](../crates/victory-gpu/src/host.rs#L4332) |
| `VICTORY_LATE_WAIT_LISTS` | Dev | unset | `256` | [`host.rs`](../crates/victory-gpu/src/host.rs#L4657) |
| `VICTORY_LAZY_COMPARE_MB` | Dev | unset | unset | [`lazy.rs`](../crates/victory-gpu/src/host/lazy.rs#L38) |
| `VICTORY_LAZY_HOT` | Dev | unset | `64` | [`lazy.rs`](../crates/victory-gpu/src/host/lazy.rs#L52) |
| `VICTORY_LAZY_NARROW` | Dev | unset | off | [`lazy.rs`](../crates/victory-gpu/src/host/lazy.rs#L71) |
| `VICTORY_LAZY_PRELUDE` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L2094) |
| `VICTORY_LAZY_SWEEP` | Dev | unset | `128` | [`lazy.rs`](../crates/victory-gpu/src/host/lazy.rs#L57) |
| `VICTORY_LAZY_TEXTURES` | Dev | unset | on | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L1967) |
| `VICTORY_LAZY_VIEWS` | Dev | unset | off | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L3327) |
| `VICTORY_LDS_BOUNDS` | Dev | unset | off | [`analysis.rs`](../crates/victory-shader/src/emit/lower/analysis.rs#L236) |
| `VICTORY_LDS_BOUNDS_EXEMPT` | Dev | unset | conditional | [`analysis.rs`](../crates/victory-shader/src/emit/lower/analysis.rs#L369) |
| `VICTORY_LDS_FIRST_INIT` | Dev | unset | off | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L8302) |
| `VICTORY_LDS_INIT_HOIST` | Dev | unset | on | [`analysis.rs`](../crates/victory-shader/src/emit/lower/analysis.rs#L1169) |
| `VICTORY_LDS_LAST_RESORT` | Dev | unset | conditional | [`analysis.rs`](../crates/victory-shader/src/emit/lower/analysis.rs#L344) |
| `VICTORY_LDS_LOOP_ATOMICS` | Dev | unset | on | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L1012) |
| `VICTORY_LDS_MESH_FREE` | Dev | unset | off | [`analysis.rs`](../crates/victory-shader/src/emit/lower/analysis.rs#L245) |
| `VICTORY_LDS_WRITE_ONLY_OK` | Dev | unset | off / on | [`lds.rs`](../crates/victory-shader/src/emit/lds.rs#L199) · [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L1353) |
| `VICTORY_LEAVE_OUT` | Dev | unset | type default | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L113) |
| `VICTORY_LEGACY_FMA` | Dev | unset | on | [`cost.rs`](../crates/victory-shader/src/emit/cost.rs#L36) |
| `VICTORY_LENT_HEAP` | Dev | unset | on | [`descriptor.rs`](../crates/victory-gpu/src/descriptor.rs#L1122) |
| `VICTORY_LEVELS_MIN_KB` | Dev | unset | unset | [`tiles.rs`](../crates/victory-gpu/src/tiles.rs#L152) |
| `VICTORY_LEVELS_ON_DEMAND` | Play | `1` | unset | [`tiles.rs`](../crates/victory-gpu/src/tiles.rs#L107) · [`play.rs`](../apps/pandora/src/play.rs#L90) |
| `VICTORY_LIBRARY_DIR` | Dev | unset | unset | [`warm.rs`](../apps/pandora/src/warm.rs#L129) · [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L94) |
| `VICTORY_LIBRARY_HANDLE` | Dev | unset | on | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L146) |
| `VICTORY_LIBRARY_KEEP_MB` | Dev | unset | `1024` for direct runs. Play retains its prepared library | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L1263) |
| `VICTORY_LIBRARY_LOADS` | Dev | unset | `0` / off | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L609) |
| `VICTORY_LIBRARY_LOAD_HOLD` | Dev | unset | off | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L639) |
| `VICTORY_LIBRARY_LOCK` | Dev | unset | off | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L653) |
| `VICTORY_LIBRARY_MAP` | Dev | unset | on | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L137) |
| `VICTORY_LIBRARY_SAVE_AFTER_LOADS` | Dev | unset | off | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L1015) |
| `VICTORY_LIBRARY_SAVE_BUSY_S` | Dev | unset | `180` | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L1038) |
| `VICTORY_LIBRARY_SAVE_MADE` | Dev | unset | `0` | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L1049) |
| `VICTORY_LIBRARY_SAVE_QUIET` | Dev | unset | `0` | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L646) |
| `VICTORY_LIBRARY_SAVE_S` | Dev | unset | unset | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L1391) |
| `VICTORY_LIBRARY_SAVE_TIMER_S` | Dev | unset | unset | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1691) |
| `VICTORY_LIBRARY_SHARDS` | Dev | unset | `1` | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L775) |
| `VICTORY_LIBRARY_STATIC_SAMPLERS` | Dev | unset | unset | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L419) |
| `VICTORY_LIBRARY_STORE_LATER` | Dev | unset | on | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L1093) |
| `VICTORY_LIBRARY_TRIM` | Dev | unset | on | [`library.rs`](../crates/victory-gpu/src/pipeline/library.rs#L538) |
| `VICTORY_LIGHT_REFRESH` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L1617) |
| `VICTORY_LIST_LAZY` | Dev | unset | on | [`list.rs`](../crates/victory-gpu/src/list.rs#L468) |
| `VICTORY_LIST_POOL` | Dev | unset | on | [`list.rs`](../crates/victory-gpu/src/list.rs#L445) |
| `VICTORY_LIST_POOL_IDLE_S` | Dev | unset | conditional | [`list.rs`](../crates/victory-gpu/src/list.rs#L425) |
| `VICTORY_LIST_PUT_CHECK` | Dev | unset | conditional | [`list.rs`](../crates/victory-gpu/src/list.rs#L869) |
| `VICTORY_LIST_SLOTS` | Dev | unset | type default | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L8463) |
| `VICTORY_LIST_VIEWS` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L10626) |
| `VICTORY_LOG` | User configuration | inherited | `RUST_LOG` or `info` | [`logging.rs`](../crates/victory-core/src/logging.rs#L120) · [`play.rs`](../apps/pandora/src/play.rs#L133) |
| `VICTORY_LOG_FILE` | Play | new play log under the launcher home | unset | [`logging.rs`](../crates/victory-core/src/logging.rs#L143) · [`play.rs`](../apps/pandora/src/play.rs#L1363) |
| `VICTORY_LOG_SYNC` | Dev | unset | off | [`logging.rs`](../crates/victory-core/src/logging.rs#L144) |
| `VICTORY_LOOPS_WAVE` | Dev | unset | conditional | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L2359) |
| `VICTORY_LOOSE_COMPUTE` | Dev | unset | off | [`pipeline.rs`](../crates/victory-gpu/src/pipeline.rs#L827) |
| `VICTORY_LOOSE_PIPELINES` | Dev | unset | off | [`device.rs`](../crates/victory-gpu/src/device.rs#L728) |
| `VICTORY_LOOSE_PSO_TRACE` | Dev | unset | on | [`loose_trace.rs`](../crates/victory-gpu/src/pipeline/loose_trace.rs#L44) |
| `VICTORY_LOOSE_PSO_TRACE_LIMIT` | Dev | unset | `DEFAULT_EVENTS` | [`loose_trace.rs`](../crates/victory-gpu/src/pipeline/loose_trace.rs#L47) |
| `VICTORY_LOWSPEC_ADAPTIVE` | Dev | unset | off | [`ahead.rs`](../crates/victory-gpu/src/ahead.rs#L115) |
| `VICTORY_MADE_ASIDE` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L1328) |
| `VICTORY_MAPPED_BY_PAGE` | Dev | unset | off | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L2924) |
| `VICTORY_MAPPED_BY_VIEWS` | Dev | unset | on | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L2772) |
| `VICTORY_MAP_LEAN` | Dev | unset | on | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L2082) |
| `VICTORY_MAP_RUNS` | Dev | unset | off | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L2489) |
| `VICTORY_MAP_THREADS` | Play | `1` | conditional | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L2700) · [`play.rs`](../apps/pandora/src/play.rs#L74) |
| `VICTORY_MASKED_BRANCH` | Dev | unset | off | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L1406) |
| `VICTORY_MED3_CLAMP` | Dev | unset | on | [`cost.rs`](../crates/victory-shader/src/emit/cost.rs#L35) |
| `VICTORY_MEMBENCH_STRICT` | Dev | unset | off | [`membench.rs`](../crates/victory-gpu/src/host/membench.rs#L826) |
| `VICTORY_MEMORY_CARD_MB` | Dev | unset | unset | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L504) |
| `VICTORY_MEMORY_FLOOR_MB` | Dev | unset | unset | [`memguard.rs`](../crates/victory-gpu/src/memguard.rs#L112) |
| `VICTORY_MEMORY_MAP` | Dev | unset | on | [`copystat.rs`](../crates/victory-gpu/src/copystat.rs#L880) |
| `VICTORY_MEMORY_NEAR` | Dev | unset | on | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L890) |
| `VICTORY_MEMORY_OWNED` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L146) |
| `VICTORY_MEMORY_PROBE` | Test | unset | on | [`pandora_owners.rs`](../crates/victory-gpu/src/procmem/pandora_owners.rs#L927) |
| `VICTORY_MEMORY_TRACE` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L6179) |
| `VICTORY_MEM_PROBE` | Dev | unset | unset | [`memprobe.rs`](../crates/victory-gpu/src/memprobe.rs#L17) |
| `VICTORY_MENU_ARGS` | Play | restart arguments | empty | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L1226) · [`play.rs`](../apps/pandora/src/play.rs#L1129) |
| `VICTORY_MENU_CONSOLE` | F1 · CONSOLE | graphics preset or `series-x` | off | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L132) · [`play.rs`](../apps/pandora/src/play.rs#L397) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L146) |
| `VICTORY_MENU_CWD` | Play | launcher working directory if available | unset | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L1236) · [`play.rs`](../apps/pandora/src/play.rs#L1125) |
| `VICTORY_MENU_DLSS` | F1 · DLSS | `quality` with Streamline, otherwise `off` | unset | [`play.rs`](../apps/pandora/src/play.rs#L399) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L130) |
| `VICTORY_MENU_EXE` | Play | selected title executable | unset | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L1895) · [`play.rs`](../apps/pandora/src/play.rs#L1118) |
| `VICTORY_MENU_FG_TYPE` | F1 · FRAME GEN TYPE | `auto` | unset | [`play.rs`](../apps/pandora/src/play.rs#L422) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L238) |
| `VICTORY_MENU_FILE` | Play | `victory-settings.txt` under the launcher home | `<home>/victory-settings.txt` | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L1194) · [`play.rs`](../apps/pandora/src/play.rs#L1342) |
| `VICTORY_MENU_FPS` | F1 · FRAME RATE CAP | 1000 (uncapped menu choice) | unset | [`panel.rs`](../crates/victory-gpu/src/host/panel.rs#L849) · [`play.rs`](../apps/pandora/src/play.rs#L424) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L245) |
| `VICTORY_MENU_FRAMEGEN` | F1 · FRAME GENERATION | 0 (off) | unset | [`play.rs`](../apps/pandora/src/play.rs#L415) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L144) |
| `VICTORY_MENU_KEY_BINDINGS` | F1 · KEY BINDINGS | unset | unset | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L509) |
| `VICTORY_MENU_OPEN` | Dev | unset | off | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L883) |
| `VICTORY_MENU_PAD` | Launcher input | inherited | conditional | [`lib.rs`](../crates/victory-gpu/src/lib.rs#L116) · [`play.rs`](../apps/pandora/src/play.rs#L135) |
| `VICTORY_MENU_PLAY` | Play | running Pandora executable | conditional | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L1223) · [`play.rs`](../apps/pandora/src/play.rs#L1114) |
| `VICTORY_MENU_PRESET` | F1 · GRAPHICS PRESET | saved graphics preset, otherwise `custom` | unset | [`play.rs`](../apps/pandora/src/play.rs#L526) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L149) |
| `VICTORY_MENU_RES` | F1 · SERIES X PICTURE | graphics preset or `1440` | unset | [`play.rs`](../apps/pandora/src/play.rs#L398) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L147) |
| `VICTORY_MENU_S_RES` | F1 · SERIES S PICTURE | `720` at default quality | unset | [`play.rs`](../apps/pandora/src/play.rs#L403) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L148) |
| `VICTORY_MENU_WINDOWED` | Play | 1 for a double-click launch and its F1 restarts | empty | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L1241) · [`play.rs`](../apps/pandora/src/play.rs#L1345) |
| `VICTORY_MESH_LINK` | Dev | unset | off | [`mesh_link.rs`](../crates/victory-shader/src/emit/mesh_link.rs#L16) |
| `VICTORY_MESH_OUTPUT_STRICT` | Dev | unset | off | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L7921) |
| `VICTORY_MESH_REST` | Dev | unset | conditional | [`mesh_rest.rs`](../crates/victory-gpu/src/mesh_rest.rs#L67) |
| `VICTORY_MESH_TEST` | Dev | unset | conditional | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1249) |
| `VICTORY_MFG_UNLOCKER` | F1 · MFG UNLOCKER (MOD, RTX 20/30) | 1 if enabled in the launcher's prompt | off | [`play.rs`](../apps/pandora/src/play.rs#L858) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L115) |
| `VICTORY_MFG_UNLOCKER_DLL` | Play | mod DLL path when enabled for DLSS Frame Generation | off | [`main.rs`](../apps/pandora/src/main.rs#L807) · [`play.rs`](../apps/pandora/src/play.rs#L874) · [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L640) |
| `VICTORY_MINMAX_NONZERO` | Dev | unset | on | [`cost.rs`](../crates/victory-shader/src/emit/cost.rs#L34) |
| `VICTORY_MNK` | F1 · MOUSE AND KEYBOARD | `1` | conditional | [`run.rs`](../apps/pandora/src/run.rs#L879) · [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L1106) · [`play.rs`](../apps/pandora/src/play.rs#L60) |
| `VICTORY_MNK_BINDINGS` | Launcher input | inherited | off | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L1661) · [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L1110) · [`mnk.rs`](../crates/victory-hle/src/modules/mnk.rs#L247) |
| `VICTORY_MOUSE_CAPTURE` | F1 · MOUSE CAPTURE | unset | off | [`lifecycle.rs`](../crates/victory-hle/src/modules/lifecycle.rs#L264) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L250) |
| `VICTORY_MOUSE_FLOOR` | Dev | unset | `0.25` | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L489) |
| `VICTORY_MOUSE_INVERT_Y` | F1 · INVERT MOUSE Y | inherited | off | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L490) · [`play.rs`](../apps/pandora/src/play.rs#L141) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L263) |
| `VICTORY_MOUSE_LOOK` | F1 · MOUSE LOOK SENSITIVITY | inherited | 0.15 degrees per raw mouse count, or `VICTORY_MOUSE_SENS` if set | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L1109) · [`play.rs`](../apps/pandora/src/play.rs#L139) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L262) |
| `VICTORY_MOUSE_SENS` | Launcher input | inherited | `0.06` | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L1865) · [`play.rs`](../apps/pandora/src/play.rs#L140) |
| `VICTORY_MOUSE_STICK` | Dev | unset | on | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L487) |
| `VICTORY_MOUSE_WARP` | Dev | unset | off | [`lifecycle.rs`](../crates/victory-hle/src/modules/lifecycle.rs#L325) |
| `VICTORY_MOVIE_GATE` | F1 · FRAME GEN PAUSED IN MOVIES | unset | off | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L1793) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L241) |
| `VICTORY_MOVIE_GATE_SCENE` | Dev | unset | on | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L1824) |
| `VICTORY_NAN_SCRUB` | Dev | unset | off | [`shader_cache.rs`](../crates/victory-gpu/src/shader_cache.rs#L150) · [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L313) |
| `VICTORY_NARROW_BARRIERS` | F1 · NARROW GPU BARRIERS | unset | unset | [`place.rs`](../crates/victory-gpu/src/host/place.rs#L113) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L280) |
| `VICTORY_NATIVE` | Play | 1 for play and double-click | off | [`pandora_native.rs`](../crates/victory-gpu/src/indirect/pandora_native.rs#L34) · [`inplace.rs`](../crates/victory-gpu/src/inplace.rs#L214) · [`pandora_desc_publish.rs`](../crates/victory-gpu/src/pandora_desc_publish.rs#L109) |
| `VICTORY_NATIVE_1440P` | Play | 1 for Series X at 1440p | off | [`run.rs`](../apps/pandora/src/run.rs#L475) · [`draw.rs`](../crates/victory-gpu/src/draw.rs#L6982) · [`play.rs`](../apps/pandora/src/play.rs#L439) |
| `VICTORY_NATIVE_4K` | Dev | unset | off | [`run.rs`](../apps/pandora/src/run.rs#L531) |
| `VICTORY_NATIVE_HEAP` | Dev | unset | on | [`publication.rs`](../crates/victory-gpu/src/pandora_native_heap/publication.rs#L935) |
| `VICTORY_NATIVE_HEAP_CHILD` | Test | unset | on | [`warp_tests.rs`](../crates/victory-gpu/src/pandora_native_heap/warp_tests.rs#L20) |
| `VICTORY_NATIVE_HEAP_TRACE` | Dev | unset | off | [`trace.rs`](../crates/victory-gpu/src/pandora_native_heap/trace.rs#L31) |
| `VICTORY_NATIVE_MOUSE` | Launcher input | inherited | on | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L1856) · [`play.rs`](../apps/pandora/src/play.rs#L136) |
| `VICTORY_NATIVE_OBSERVE` | Dev | unset | off | [`commands.rs`](../crates/victory-gpu/src/pandora_native_adapt/commands.rs#L162) · [`pandora_native_adapt.rs`](../crates/victory-hle/src/pandora_native_adapt.rs#L61) |
| `VICTORY_NATIVE_REC_CHILD` | Test | unset | on | [`warp_tests.rs`](../crates/victory-gpu/src/pandora_native_rec/warp_tests.rs#L19) |
| `VICTORY_NATIVE_SHADOW` | Dev · diagnostics | unset | off | [`directory.rs`](../crates/victory-gpu/src/pandora_native_heap/directory.rs#L590) · [`heap.rs`](../crates/victory-gpu/src/pandora_native_heap/heap.rs#L2071) · [`pandora_native_adapt.rs`](../crates/victory-hle/src/pandora_native_adapt.rs#L70) |
| `VICTORY_NATIVE_SUBMIT_CHILD` | Test | unset | on | [`tests.rs`](../crates/victory-gpu/src/pandora_native_submit/tests.rs#L96) |
| `VICTORY_NOT_ZEROED` | Dev | unset | `0` | [`host.rs`](../crates/victory-gpu/src/host.rs#L256) |
| `VICTORY_ONE_PAD` | Dev | unset | on | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L591) |
| `VICTORY_OPEN_ONE_VIEW` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L2611) |
| `VICTORY_OWNERLESS_VIEWS` | Dev | unset | conditional | [`descriptor.rs`](../crates/victory-gpu/src/descriptor.rs#L1537) |
| `VICTORY_PAD_BUTTONS` | Dev | unset | unset | [`generic.rs`](../crates/victory-hle/src/modules/gameinput/generic.rs#L317) |
| `VICTORY_PAD_LOG` | Dev | unset | off | [`stadia.rs`](../crates/victory-hle/src/modules/gameinput/stadia.rs#L141) |
| `VICTORY_PAD_SECONDS` | Test | unset | `20` | [`playstation.rs`](../crates/victory-hle/src/modules/gameinput/playstation.rs#L1172) |
| `VICTORY_PAGEPOOL_BUDGET_KB` | Dev | unset | `0` | [`pandora_pagebuf.rs`](../crates/victory-gpu/src/pandora_pagebuf.rs#L115) |
| `VICTORY_PAGEPOOL_CATCH` | Dev | unset | off | [`pandora_pagebuf.rs`](../crates/victory-gpu/src/pandora_pagebuf.rs#L1529) |
| `VICTORY_PAGEPOOL_CATCH_MOST` | Dev | unset | `64` | [`pandora_pagebuf.rs`](../crates/victory-gpu/src/pandora_pagebuf.rs#L1535) |
| `VICTORY_PAGEPOOL_CATCH_WRITES` | Dev | unset | `256` | [`pandora_pagebuf.rs`](../crates/victory-gpu/src/pandora_pagebuf.rs#L1541) |
| `VICTORY_PAGEPOOL_NATIVE` | Dev | unset | follows `VICTORY_NATIVE` | [`pandora_pagebuf.rs`](../crates/victory-gpu/src/pandora_pagebuf.rs#L73) |
| `VICTORY_PAGEPOOL_VERIFY` | Dev | unset | off | [`pandora_pagebuf.rs`](../crates/victory-gpu/src/pandora_pagebuf.rs#L124) |
| `VICTORY_PAGEPOOL_VERIFY_ALL` | Dev | unset | off | [`pandora_pagebuf.rs`](../crates/victory-gpu/src/pandora_pagebuf.rs#L1200) |
| `VICTORY_PAGE_PARTS` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L54) |
| `VICTORY_PAGE_WRITES` | Dev | unset | conditional | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L3551) |
| `VICTORY_PAINTED_EVERY` | F1 · REPAINTED TEXTURES | unset | `0` | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1697) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L276) |
| `VICTORY_PAIRS` | Dev | unset | type default | [`translate.rs`](../apps/pandora/src/translate.rs#L287) |
| `VICTORY_PANEL` | F1 · STATS PANEL (F3) (live) | unset | off | [`panel.rs`](../crates/victory-gpu/src/host/panel.rs#L50) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L247) |
| `VICTORY_PARK_TABLES` | Dev | unset | off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L7984) |
| `VICTORY_PARTIAL_WRITTEN` | Dev | unset | off | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L268) |
| `VICTORY_PASSES_HOT` | Play | `1` | `0` | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L1660) · [`play.rs`](../apps/pandora/src/play.rs#L77) |
| `VICTORY_PATCH_CLZERO` | Dev | unset | on | [`console_insn.rs`](../crates/victory-loader/src/console_insn.rs#L76) |
| `VICTORY_PATCH_SSE4A` | Dev | unset | on | [`console_insn.rs`](../crates/victory-loader/src/console_insn.rs#L118) |
| `VICTORY_PATCH_WAITS` | Dev | unset | on | [`console_insn.rs`](../crates/victory-loader/src/console_insn.rs#L57) |
| `VICTORY_PC_DXC` | Test · cache key | unset | conditional | [`host.rs`](../crates/victory-gpu/src/pipeline/host.rs#L1529) · [`opt.rs`](../crates/victory-shader/src/emit/bitcode/opt.rs#L6716) · [`diff_tests.rs`](../crates/victory-shader/src/emit/diff_tests.rs#L676) |
| `VICTORY_PC_FSR` | Play | 1 for the experimental FSR 4 selection | off | [`run.rs`](../apps/pandora/src/run.rs#L390) · [`play.rs`](../apps/pandora/src/play.rs#L446) |
| `VICTORY_PHASE1_DIGEST` | Dev | unset | off | [`pandora_engine_geo.rs`](../crates/victory-gpu/src/pandora_engine_geo.rs#L664) · [`pandora_engine_tex.rs`](../crates/victory-gpu/src/pandora_engine_tex.rs#L1299) |
| `VICTORY_PICKED_MB` | Dev | unset | unset | [`picked.rs`](../crates/victory-gpu/src/picked.rs#L76) |
| `VICTORY_PICKED_WRITES` | Dev | unset | conditional | [`picked.rs`](../crates/victory-gpu/src/picked.rs#L60) |
| `VICTORY_PIPELINE_ASKED_WORKERS` | Dev | unset | `0` | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1524) |
| `VICTORY_PIPELINE_BOOK` | Play | `1` | off | [`known.rs`](../crates/victory-gpu/src/pipeline/known.rs#L54) · [`play.rs`](../apps/pandora/src/play.rs#L108) |
| `VICTORY_PIPELINE_BOOST` | Dev | unset | on | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L824) |
| `VICTORY_PIPELINE_COMPUTE_WAIT` | Dev | unset | on | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L701) |
| `VICTORY_PIPELINE_COMPUTE_WAIT_MS` | Dev | unset | `3000` | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L614) |
| `VICTORY_PIPELINE_DROP_LOG` | Dev | unset | on | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L557) |
| `VICTORY_PIPELINE_FAST_CORES` | Dev | unset | unset | [`cores.rs`](../crates/victory-gpu/src/cores.rs#L357) |
| `VICTORY_PIPELINE_HITS_FIRST` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1406) |
| `VICTORY_PIPELINE_KEEP_FREE` | Dev | unset | `0` | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1139) |
| `VICTORY_PIPELINE_LOWEST` | Dev | unset | on | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L830) |
| `VICTORY_PIPELINE_MOST_DROPPED` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1427) |
| `VICTORY_PIPELINE_NOW_FIRST` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1384) |
| `VICTORY_PIPELINE_PREFETCH` | Dev | unset | on | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L719) |
| `VICTORY_PIPELINE_QUICK_FIRST` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1447) |
| `VICTORY_PIPELINE_SLOW` | Dev | unset | conditional | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1103) |
| `VICTORY_PIPELINE_SLOW_FIRST` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1175) |
| `VICTORY_PIPELINE_SLOW_QUIET` | Dev | unset | unset | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1157) |
| `VICTORY_PIPELINE_WAIT_FREE` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L932) |
| `VICTORY_PIPELINE_WAIT_MS` | Dev | unset | `500` | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L391) |
| `VICTORY_PIPELINE_WAIT_SHARED` | Dev | unset | on | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L807) |
| `VICTORY_PIPELINE_WORKERS` | Dev | unset | unset | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L1570) |
| `VICTORY_PLACED_CONSTANTS` | Dev | unset | on | [`place.rs`](../crates/victory-gpu/src/host/place.rs#L61) |
| `VICTORY_PLACED_COPIED` | Dev | unset | on | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L4762) |
| `VICTORY_PLACED_FILLER` | Dev | unset | off | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L4816) |
| `VICTORY_PLACED_FILLS` | F1 · CONSTANTS AFTER PLACED COPIES | unset | off | [`card_steps.rs`](../crates/victory-gpu/src/host/card_steps.rs#L132) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L279) |
| `VICTORY_PLACED_FOLD` | Dev | unset | off | [`descriptor.rs`](../crates/victory-gpu/src/descriptor.rs#L2332) |
| `VICTORY_PLACED_NORMAL` | Dev | unset | on | [`descriptor.rs`](../crates/victory-gpu/src/descriptor.rs#L2337) |
| `VICTORY_PLACED_ORDER` | Dev | unset | on | [`card_steps.rs`](../crates/victory-gpu/src/host/card_steps.rs#L100) |
| `VICTORY_PLACED_READS` | Dev | unset | off | [`card_steps.rs`](../crates/victory-gpu/src/host/card_steps.rs#L113) |
| `VICTORY_PLANE_PIN` | Dev | unset | off | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L1688) |
| `VICTORY_PLANE_SAME` | Dev | unset | on | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L238) |
| `VICTORY_POKE` | Dev | unset | unset | [`run.rs`](../apps/pandora/src/run.rs#L1076) |
| `VICTORY_POOL_FULLEST` | Dev | unset | on | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L618) |
| `VICTORY_POOL_SMALL` | Play | `1` | on | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L1124) · [`play.rs`](../apps/pandora/src/play.rs#L94) |
| `VICTORY_POOL_SMALL_APART` | Dev | unset | on | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L661) |
| `VICTORY_POOL_STATS` | Dev | unset | off | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L858) |
| `VICTORY_POP_ALL` | Dev | unset | off | [`popwatch.rs`](../crates/victory-gpu/src/popwatch.rs#L313) |
| `VICTORY_POP_FOLDER` | Dev | unset | unset | [`popwatch.rs`](../crates/victory-gpu/src/popwatch.rs#L294) |
| `VICTORY_POP_WATCH` | Dev | unset | type default | [`popwatch.rs`](../crates/victory-gpu/src/popwatch.rs#L46) |
| `VICTORY_PORT_CBV` | Dev | unset | off | [`port_cbv.rs`](../crates/victory-gpu/src/port_cbv.rs#L45) · [`shader.rs`](../crates/victory-shader/src/emit/shader.rs#L274) |
| `VICTORY_PORT_CBV_PLACE` | Dev | unset | on | [`port_cbv.rs`](../crates/victory-gpu/src/port_cbv.rs#L46) |
| `VICTORY_PRELOAD` | Launcher input | inherited | off | [`main.rs`](../apps/pandora/src/main.rs#L655) |
| `VICTORY_PRELOAD_JOBS` | Dev | unset | each preload step's worker limit | [`main.rs`](../apps/pandora/src/main.rs#L736) · [`setup_shaders.rs`](../apps/pandora/src/setup_shaders.rs#L194) |
| `VICTORY_PRELOAD_USED_MIN` | Dev | unset | `USED_LIST_MIN` | [`warm.rs`](../apps/pandora/src/warm.rs#L79) |
| `VICTORY_PRELUDE_POOL` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L2055) |
| `VICTORY_PRELUDE_RECHECK` | Dev | unset | on | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L1330) |
| `VICTORY_PRELUDE_UPLOADS` | Play | `1` | off | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L1291) · [`play.rs`](../apps/pandora/src/play.rs#L92) |
| `VICTORY_PROBE` | Test · cache key | unset | unset | [`probe_tests.rs`](../crates/victory-shader/src/emit/probe_tests.rs#L15) |
| `VICTORY_PROCESS_HEAPS` | Dev | unset | off | [`procmem.rs`](../crates/victory-gpu/src/procmem.rs#L298) · [`pandora_owners.rs`](../crates/victory-gpu/src/procmem/pandora_owners.rs#L625) |
| `VICTORY_PROCESS_MEMORY` | Dev | unset | off | [`procmem.rs`](../crates/victory-gpu/src/procmem.rs#L248) |
| `VICTORY_PROCESS_PRIORITY` | Dev | unset | off | [`runtime.rs`](../crates/victory-hle/src/runtime.rs#L318) |
| `VICTORY_PROFILE` | Dev | unset | unset | [`profile.rs`](../crates/victory-loader/src/profile.rs#L64) |
| `VICTORY_PROMPTS` | Launcher input | inherited | kept by play with no settings reader | [`play.rs`](../apps/pandora/src/play.rs#L145) |
| `VICTORY_QUAD_DIVERGENT` | Dev | unset | on | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L1031) |
| `VICTORY_QUEUE_BATCH` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1864) |
| `VICTORY_QUEUE_CENSUS` | Dev | unset | off | [`queue.rs`](../crates/victory-gpu/src/queue.rs#L67) |
| `VICTORY_QUEUE_GAPS` | Dev | unset | off | [`gaps.rs`](../crates/victory-gpu/src/host/gaps.rs#L87) |
| `VICTORY_QUEUE_HOST_TEXTURES` | Play | `0` | on | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L1280) · [`play.rs`](../apps/pandora/src/play.rs#L96) |
| `VICTORY_QUEUE_MARKS` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L1237) |
| `VICTORY_QUICK_MIRROR` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L7266) |
| `VICTORY_QUIET_WAITS` | Dev | unset | off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L512) |
| `VICTORY_RANGE_LOCK` | Dev | unset | off | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L3716) |
| `VICTORY_RAW_HIGH` | Dev | unset | off | [`resource.rs`](../crates/victory-shader/src/resource.rs#L67) |
| `VICTORY_RAW_VIEWS` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L2685) |
| `VICTORY_RAW_VIEW_CLAMP` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L29) |
| `VICTORY_RDNA_FLOAT` | Dev | unset | unset | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L985) |
| `VICTORY_READBACK_POOL` | Dev | unset | on | [`texback.rs`](../crates/victory-gpu/src/texback.rs#L57) |
| `VICTORY_READY_ONCE` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L7964) |
| `VICTORY_READ_BACK` | Dev | unset | on | [`list.rs`](../crates/victory-gpu/src/list.rs#L2090) |
| `VICTORY_READ_BACK_POOL` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L13068) |
| `VICTORY_READ_BOUNCE` | Dev | unset | off | [`files.rs`](../crates/victory-hle/src/modules/files.rs#L1320) |
| `VICTORY_RECHECK_SOON` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L292) |
| `VICTORY_RECORD` | Dev · diagnostics | unset | unset | [`record.rs`](../crates/victory-gpu/src/replay/record.rs#L61) |
| `VICTORY_RECORD_ALWAYS` | Dev · diagnostics | unset | off | [`record.rs`](../crates/victory-gpu/src/replay/record.rs#L67) |
| `VICTORY_RECORD_AT` | Dev · diagnostics | unset | type default | [`record.rs`](../crates/victory-gpu/src/replay/record.rs#L62) |
| `VICTORY_RECORD_FRAMES` | Dev · diagnostics | unset | `1` | [`record.rs`](../crates/victory-gpu/src/replay/record.rs#L63) |
| `VICTORY_REFRESH_AHEAD` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L12324) |
| `VICTORY_REFRESH_FRONT` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L12343) |
| `VICTORY_REFRESH_LOCKLESS` | Dev | unset | off | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L2255) |
| `VICTORY_REFUSED_KEEP` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L632) |
| `VICTORY_REF_PS` | Test · cache key | unset | unset | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L3486) |
| `VICTORY_REF_VS` | Test · cache key | unset | unset | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L3487) |
| `VICTORY_RELAUNCHED_FROM` | Dev | unset | unset | [`lifecycle.rs`](../crates/victory-hle/src/modules/lifecycle.rs#L830) |
| `VICTORY_RELAY` | F1 · RELAY (SPEED, TRIANGLES) | `2` | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L4448) · [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L1056) · [`play.rs`](../apps/pandora/src/play.rs#L62) |
| `VICTORY_RELAY_COPY` | Play | `1` | conditional | [`host.rs`](../crates/victory-gpu/src/host.rs#L4468) · [`play.rs`](../apps/pandora/src/play.rs#L63) |
| `VICTORY_RELAY_TIMING` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L5807) |
| `VICTORY_REMAP_SAME` | Dev | unset | on | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L2114) |
| `VICTORY_REMAP_TIMING` | Dev | unset | off | [`queue.rs`](../crates/victory-gpu/src/queue.rs#L742) |
| `VICTORY_RENDERER_TEMPORAL` | Dev | unset | off | [`run.rs`](../apps/pandora/src/run.rs#L520) |
| `VICTORY_RENDER_1080P` | Play | 1 for Series X with 1080p to 1440p selected | off | [`run.rs`](../apps/pandora/src/run.rs#L474) · [`play.rs`](../apps/pandora/src/play.rs#L440) |
| `VICTORY_REPLAY_GBV` | Dev | unset | off | [`play.rs`](../crates/victory-gpu/src/replay/play.rs#L3538) |
| `VICTORY_REPLAY_KEEP` | Dev | unset | unset | [`play.rs`](../crates/victory-gpu/src/replay/play.rs#L801) |
| `VICTORY_REPLAY_LEAN` | Dev | unset | off | [`play.rs`](../crates/victory-gpu/src/replay/play.rs#L799) |
| `VICTORY_REPLAY_PEEK` | Dev | unset | off | [`diverge.rs`](../crates/victory-gpu/src/replay/play/diverge.rs#L973) |
| `VICTORY_REPLAY_STEPS` | Dev | unset | off | [`play.rs`](../crates/victory-gpu/src/replay/play.rs#L1438) |
| `VICTORY_REPLAY_VENDOR` | Dev | unset | off / conditional | [`play.rs`](../crates/victory-gpu/src/replay/play.rs#L756) |
| `VICTORY_REQUIRE_HW_GPU` | Test · cache key | unset | off / on | [`opt.rs`](../crates/victory-shader/src/emit/bitcode/opt.rs#L5884) · [`wave64_tests.rs`](../crates/victory-shader/src/emit/wave64_tests.rs#L1672) |
| `VICTORY_RESIDENCY_HIGH` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L438) |
| `VICTORY_RESIDENT_LATER` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L476) |
| `VICTORY_REUPLOAD_WHEN_FULL` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1761) |
| `VICTORY_RIPE_BLOCKS` | Play | `0` | `DEFAULT_RIPE_BLOCKS` | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L226) · [`play.rs`](../apps/pandora/src/play.rs#L87) |
| `VICTORY_ROOM_REAL` | Dev | unset | on | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L2468) |
| `VICTORY_ROOT_CACHE` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/pipeline/host.rs#L1238) |
| `VICTORY_ROOT_SAME` | Dev | unset | off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L4215) |
| `VICTORY_ROOT_SRV_DIRECT` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/pipeline/host.rs#L395) |
| `VICTORY_ROOT_TAILS` | Dev | unset | off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L4246) |
| `VICTORY_ROOT_UAV_MB` | Dev | unset | `u64::MAX` | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L3878) |
| `VICTORY_ROOT_VIEW_MB` | Dev | unset | `u64::MAX` | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L2083) |
| `VICTORY_RT_AUDIT` | Dev | unset | off | [`audit.rs`](../crates/victory-gpu/src/dxr/audit.rs#L14) |
| `VICTORY_RT_HEAP_MB` | Dev | unset | unset | [`heap_budget.rs`](../apps/pandora/src/heap_budget.rs#L50) |
| `VICTORY_RT_SAMPLE` | Dev | unset | off | [`audit.rs`](../crates/victory-gpu/src/dxr/audit.rs#L111) |
| `VICTORY_RT_VISITS` | Dev | unset | off | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L171) |
| `VICTORY_RYZEN_PREP` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L4334) |
| `VICTORY_SAFE_COPY` | Dev | unset | on | [`safecopy.rs`](../crates/victory-gpu/src/safecopy.rs#L427) |
| `VICTORY_SAFE_SINGLE_WAVE` | Dev | unset | on | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L1639) |
| `VICTORY_SAME_RECORDS` | Dev | unset | on | [`heap_hooks.rs`](../crates/victory-gpu/src/heap_hooks.rs#L449) · [`titlewrite.rs`](../crates/victory-gpu/src/titlewrite.rs#L163) |
| `VICTORY_SAME_TABLES` | Dev | unset | off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L7995) |
| `VICTORY_SAMPLED_MARKS` | Play | `1` | off | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L1071) · [`play.rs`](../apps/pandora/src/play.rs#L109) |
| `VICTORY_SAMPLER_ORDER` | Dev | unset | on | [`samplers.rs`](../crates/victory-gpu/src/pipeline/samplers.rs#L81) |
| `VICTORY_SAMPLE_MASK` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1305) |
| `VICTORY_SAVE_CHILD` | Test | unset | unset | [`xgamesave.rs`](../crates/victory-hle/src/modules/xgamesave.rs#L1254) |
| `VICTORY_SAVE_DATA` | Dev | unset | unset | [`save_share.rs`](../crates/victory-gpu/src/save_share.rs#L77) |
| `VICTORY_SAVE_OP` | Test | unset | unset | [`xgamesave.rs`](../crates/victory-hle/src/modules/xgamesave.rs#L1254) |
| `VICTORY_SAVE_SHARE` | Dev | unset | unset | [`save_share.rs`](../crates/victory-gpu/src/save_share.rs#L82) |
| `VICTORY_SAVE_STOP` | Test | unset | unset | [`xgamesave.rs`](../crates/victory-hle/src/modules/xgamesave.rs#L1156) |
| `VICTORY_SCALAR_SPLITS` | Dev · cache key | unset | unset | [`shader_cache.rs`](../crates/victory-gpu/src/shader_cache.rs#L51) |
| `VICTORY_SCENE_POOL_MB` | Dev | unset | unset | [`heap_budget.rs`](../apps/pandora/src/heap_budget.rs#L82) |
| `VICTORY_SCISSOR_TEST` | Dev | unset | off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1240) |
| `VICTORY_SCRATCH_ANY_SIZE` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L3232) |
| `VICTORY_SCRATCH_AT_LANDING` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L3047) |
| `VICTORY_SCRATCH_E2E_CHILD` | Test | unset | unset | [`card_steps.rs`](../crates/victory-gpu/src/host/card_steps.rs#L2551) |
| `VICTORY_SCRATCH_POOL` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L3040) |
| `VICTORY_SCRATCH_SHARED` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L3136) |
| `VICTORY_SCRATCH_WB` | Dev | unset | conditional | [`host.rs`](../crates/victory-gpu/src/host.rs#L3148) |
| `VICTORY_SCREEN_EARLY` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L436) |
| `VICTORY_SCREEN_WAIT_MS` | Dev | unset | `10_000` | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L405) |
| `VICTORY_SCREEN_WAIT_ONCE` | Dev | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L943) |
| `VICTORY_SECTION_WINDOW` | Dev | unset | on | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L1233) |
| `VICTORY_SEND_BAR` | Dev | unset | conditional | [`send.rs`](../crates/victory-gpu/src/host/send.rs#L201) |
| `VICTORY_SEND_BESIDE` | Dev | unset | off | [`send.rs`](../crates/victory-gpu/src/host/send.rs#L284) |
| `VICTORY_SEND_CHANGED` | Dev | unset | off | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L2865) |
| `VICTORY_SEND_OWN` | Dev | unset | on | [`send.rs`](../crates/victory-gpu/src/host/send.rs#L27) |
| `VICTORY_SEND_PASS_ASIDE` | Dev | unset | unset | [`send.rs`](../crates/victory-gpu/src/host/send.rs#L95) |
| `VICTORY_SEND_PASS_AWAY` | Dev | unset | unset | [`send.rs`](../crates/victory-gpu/src/host/send.rs#L95) |
| `VICTORY_SEND_WB` | Dev | unset | off | [`send.rs`](../crates/victory-gpu/src/host/send.rs#L213) |
| `VICTORY_SETTLE_UNLOCKED` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L5313) |
| `VICTORY_SHADER_CAPS` | Dev | unset | off | [`refused.rs`](../crates/victory-gpu/src/pipeline/refused.rs#L212) |
| `VICTORY_SHADER_CENSUS` | Dev | unset | off | [`translate.rs`](../apps/pandora/src/translate.rs#L831) · [`census.rs`](../crates/victory-shader/src/emit/bitcode/census.rs#L86) |
| `VICTORY_SHADER_LOOP_LIMIT` | Dev | unset | unset | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L719) |
| `VICTORY_SHADER_ONLY` | Dev | unset | unset | [`shader.rs`](../apps/pandora/src/shader.rs#L104) |
| `VICTORY_SHADER_OPT` | Dev | unset | unset | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L945) |
| `VICTORY_SHADER_SAVE` | Dev | unset | unset | [`shader.rs`](../apps/pandora/src/shader.rs#L107) · [`translate.rs`](../apps/pandora/src/translate.rs#L188) · [`pipeline.rs`](../crates/victory-gpu/src/pipeline.rs#L207) |
| `VICTORY_SHADER_SOURCE_HASH` | Dev | unset | set by Cargo/build script | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L1034) |
| `VICTORY_SHADER_SWITCHES` | Dev | unset | set by Cargo/build script | [`cost.rs`](../crates/victory-shader/src/emit/cost.rs#L83) · [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L917) |
| `VICTORY_SHADOW_LIFT` | F1 · GRAY SHADOW LIFT (live) | unset | `0.0` | [`compose.rs`](../crates/victory-gpu/src/compose.rs#L18) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L269) |
| `VICTORY_SHARED_NATIVE` | Dev | unset | follows `VICTORY_NATIVE` | [`pandora_shared_native.rs`](../crates/victory-gpu/src/pandora_shared_native.rs#L58) |
| `VICTORY_SHARED_NATIVE_HEAP` | Dev | unset | unset | [`pandora_shared_native.rs`](../crates/victory-gpu/src/pandora_shared_native.rs#L88) |
| `VICTORY_SHARED_TABLES` | Dev | unset | off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L7972) |
| `VICTORY_SHARED_ZEROS` | Dev | unset | on | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L1814) |
| `VICTORY_SHOW_AFTER` | Play | `1` | off | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L372) · [`play.rs`](../apps/pandora/src/play.rs#L73) |
| `VICTORY_SKIP_BINK` | Dev | unset | unset | [`bink.rs`](../crates/victory-hle/src/modules/bink.rs#L142) |
| `VICTORY_SKIP_CPU_CHECK` | Dev | unset | unset | [`run.rs`](../apps/pandora/src/run.rs#L161) |
| `VICTORY_SKIP_FILE_CHECK` | Dev | unset | unset | [`run.rs`](../apps/pandora/src/run.rs#L464) |
| `VICTORY_SKIP_PIPELINES` | Dev | unset | type default | [`pipeline.rs`](../crates/victory-gpu/src/pipeline.rs#L570) |
| `VICTORY_SLOTS_BITMAP` | Dev | unset | on | [`slots.rs`](../crates/victory-gpu/src/descriptor/slots.rs#L43) |
| `VICTORY_SLOT_CHECK` | Dev | unset | off | [`book.rs`](../crates/victory-gpu/src/book.rs#L86) |
| `VICTORY_SLOT_HOLDS` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L5203) |
| `VICTORY_SMALL_COPY` | Dev | unset | `1024` | [`safecopy.rs`](../crates/victory-gpu/src/safecopy.rs#L455) |
| `VICTORY_SOFT_VIEWS` | F1 · SOFT VIEWS (NO CUT FREEZES) | `copies` | conditional / off | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L3399) · [`play.rs`](../apps/pandora/src/play.rs#L84) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L275) |
| `VICTORY_SPANS_QUICK` | Play | `1` | off | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L294) · [`play.rs`](../apps/pandora/src/play.rs#L100) |
| `VICTORY_SPARE_BLOCKS` | Dev | unset | `SPARE_KEPT` | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L165) |
| `VICTORY_SPARE_SCALE` | Dev | unset | off | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L105) |
| `VICTORY_STACKS` | Dev | unset | unset | [`stacks.rs`](../crates/victory-loader/src/stacks.rs#L36) |
| `VICTORY_STACKS_AT_KILL` | Dev | unset | off | [`crash.rs`](../crates/victory-loader/src/crash.rs#L530) |
| `VICTORY_STAGED_ASK_ALL` | Dev | unset | off | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L2750) |
| `VICTORY_STAGING_POOL` | Dev | unset | conditional | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L205) |
| `VICTORY_STAGING_REST` | Dev | unset | off | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L976) |
| `VICTORY_STALE_TEXTURES` | Dev | unset | conditional | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L1010) |
| `VICTORY_STARTUP_PRIORITIES` | Dev | unset | unset | [`kernel.rs`](../crates/victory-hle/src/modules/kernel.rs#L798) |
| `VICTORY_STORE_BESIDE` | Dev | unset | off | [`titlewrite.rs`](../crates/victory-gpu/src/titlewrite.rs#L56) |
| `VICTORY_STREAMLINE_DIR` | User configuration | Streamline directory if found for DLSS, otherwise inherited if set | off / conditional | [`play.rs`](../apps/pandora/src/play.rs#L335) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L931) · [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L123) |
| `VICTORY_STREAMLINE_LOG` | Dev | unset | unset | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L127) |
| `VICTORY_STREAMLINE_PRESENT` | Dev | unset | off | [`streamline.rs`](../crates/victory-gpu/src/streamline.rs#L129) |
| `VICTORY_STREAM_NOTICE` | Dev | unset | on | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L1517) |
| `VICTORY_STREAM_PRIORITY` | Dev | unset | on | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L2096) |
| `VICTORY_STRICT_JOINS` | Dev | unset | off | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L16800) |
| `VICTORY_SUBMISSION_TIMING` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L12066) |
| `VICTORY_SUBMIT_CORE` | Dev | unset | conditional | [`cores.rs`](../crates/victory-gpu/src/cores.rs#L123) |
| `VICTORY_SUBMIT_CORE_ALONE` | Dev | unset | on | [`cores.rs`](../crates/victory-gpu/src/cores.rs#L239) |
| `VICTORY_SUBMIT_ORDER_TEST_CHILD` | Test | unset | on | [`pandora_submitwork.rs`](../crates/victory-gpu/src/host/pandora_submitwork.rs#L344) |
| `VICTORY_SUBMIT_PRIORITY` | Dev | unset | conditional | [`cores.rs`](../crates/victory-gpu/src/cores.rs#L418) |
| `VICTORY_SWEEP` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L748) |
| `VICTORY_SWEEP_AHEAD` | Dev | unset | conditional | [`host.rs`](../crates/victory-gpu/src/host.rs#L4397) |
| `VICTORY_SWEEP_EVERY_MS` | Dev | unset | `15_000` | [`host.rs`](../crates/victory-gpu/src/host.rs#L15505) |
| `VICTORY_SWEEP_PRESS_BY_ROOM` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L15526) |
| `VICTORY_SYNC_FINE` | Play | `1` | off | [`descriptor.rs`](../crates/victory-gpu/src/descriptor.rs#L1012) · [`play.rs`](../apps/pandora/src/play.rs#L101) |
| `VICTORY_SYNC_IN_PLACE` | Play | `1` | off | [`descriptor.rs`](../crates/victory-gpu/src/descriptor.rs#L957) · [`play.rs`](../apps/pandora/src/play.rs#L99) |
| `VICTORY_TABLED_REREAD` | Play | `1` | off | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L1124) · [`play.rs`](../apps/pandora/src/play.rs#L95) |
| `VICTORY_TABLED_TEXTURES` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L1102) |
| `VICTORY_TABLE_SAME` | Dev | unset | off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L8200) |
| `VICTORY_TAKE_PARTS` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L1582) |
| `VICTORY_TEAM_FAST` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L5660) |
| `VICTORY_TEARING` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L13516) |
| `VICTORY_TEST_D3D_DEBUG` | Test | unset | off | [`replay.rs`](../crates/victory-gpu/tests/replay.rs#L1661) |
| `VICTORY_TEST_DEBUG_LAYER` | Test | unset | off | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L10928) · [`draw.rs`](../crates/victory-gpu/src/draw.rs#L8970) |
| `VICTORY_TEST_DYNAMIC_SLOTS_CHILD` | Test | unset | off | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L10089) |
| `VICTORY_TEST_LOAD` | Test | unset | unset | [`cores.rs`](../crates/victory-gpu/src/cores.rs#L741) |
| `VICTORY_TEST_PAGE_DIR` | Test | unset | unset | [`file_backing_tests.rs`](../crates/victory-gpu/src/shadow/file_backing_tests.rs#L17) |
| `VICTORY_TEST_PLACE` | Test | unset | on | [`cores.rs`](../crates/victory-gpu/src/cores.rs#L713) |
| `VICTORY_TEST_PRELOAD_RESTART_RESULT` | Test | unset | off | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L1864) |
| `VICTORY_TEST_PSO_DIR` | Test | unset | unset | [`pipeline.rs`](../crates/victory-gpu/src/pipeline.rs#L1301) |
| `VICTORY_TEST_REFUSE_MB` | Dev | unset | unset | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L318) |
| `VICTORY_TEST_TITLES` | Dev | unset | `[paths].test_titles` (empty by default) | [`config.rs`](../crates/victory-core/src/config.rs#L101) |
| `VICTORY_TEST_XMEM_MEMORY_STATUS` | Test | unset | on | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L4848) |
| `VICTORY_TEXBACK_SAME` | Dev | unset | off | [`texback.rs`](../crates/victory-gpu/src/texback.rs#L799) |
| `VICTORY_TEXTURE_AUDIT` | Dev | unset | off | [`pandora_texaudit.rs`](../crates/victory-gpu/src/pandora_texaudit.rs#L27) |
| `VICTORY_TEXTURE_BACK` | Dev | unset | conditional | [`texback.rs`](../crates/victory-gpu/src/texback.rs#L263) |
| `VICTORY_TEXTURE_BUDGET_MB` | Dev | unset | off | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L2403) |
| `VICTORY_TEXTURE_CATCHUP` | Play | `1` | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L5062) · [`play.rs`](../apps/pandora/src/play.rs#L88) |
| `VICTORY_TEXTURE_COPY` | Dev | unset | off | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L631) |
| `VICTORY_TEXTURE_FIRST_UPLOAD_MB` | Dev | unset | `128` | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L2521) |
| `VICTORY_TEXTURE_FIRST_UPLOAD_WINDOW_MB` | Dev | unset | `128` / off | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1573) |
| `VICTORY_TEXTURE_FIRST_UPLOAD_WINDOW_MS` | Dev | unset | `5000` | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L1562) |
| `VICTORY_TEXTURE_GUARD` | Dev | unset | on | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L2218) |
| `VICTORY_TEXTURE_HOT` | Dev | unset | on | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L285) |
| `VICTORY_TEXTURE_ONCE` | Dev | unset | on | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L942) |
| `VICTORY_TEXTURE_POOL` | Play | `1` | on | [`pool.rs`](../crates/victory-gpu/src/pool.rs#L189) · [`play.rs`](../apps/pandora/src/play.rs#L86) |
| `VICTORY_TEXTURE_ROOM_PERCENT` | Play | 80 with frame generation on, 86 when ready | `90` / off | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L2909) · [`play.rs`](../apps/pandora/src/play.rs#L467) |
| `VICTORY_TEXTURE_SAME` | Dev | unset | on | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L2654) |
| `VICTORY_TEXTURE_STAGE_MB` | Dev | unset | unset | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L5021) |
| `VICTORY_TEXTURE_TURN_SPREAD` | Dev | unset | off | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L295) |
| `VICTORY_THREAD_DIMENSIONS` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L7695) |
| `VICTORY_THREAD_TICKET` | Dev | unset | on | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L1127) |
| `VICTORY_TILES` | Dev | unset | follows `VICTORY_NATIVE` | [`pandora_pagetiles.rs`](../crates/victory-gpu/src/pandora_pagetiles.rs#L97) |
| `VICTORY_TILES_BUDGET_KB` | Dev | unset | `4096` | [`pandora_pagetiles.rs`](../crates/victory-gpu/src/pandora_pagetiles.rs#L1897) |
| `VICTORY_TILES_BUDGET_US` | Dev | unset | `1500` | [`pandora_pagetiles.rs`](../crates/victory-gpu/src/pandora_pagetiles.rs#L1897) |
| `VICTORY_TILES_CONVERT` | Dev | unset | on | [`pandora_pagetiles.rs`](../crates/victory-gpu/src/pandora_pagetiles.rs#L129) |
| `VICTORY_TILES_PAGE_CHECK` | Dev | unset | on | [`pandora_pagetiles.rs`](../crates/victory-gpu/src/pandora_pagetiles.rs#L1823) |
| `VICTORY_TILES_TEST_CARD` | Test | unset | off | [`pandora_pagebuf.rs`](../crates/victory-gpu/src/pandora_pagebuf.rs#L1840) · [`pandora_pagetiles.rs`](../crates/victory-gpu/src/pandora_pagetiles.rs#L3705) · [`tiles.rs`](../crates/victory-gpu/src/tiles.rs#L840) |
| `VICTORY_TILES_TEST_DEBUG` | Test | unset | off | [`pandora_pagebuf.rs`](../crates/victory-gpu/src/pandora_pagebuf.rs#L1841) · [`pandora_pagetiles.rs`](../crates/victory-gpu/src/pandora_pagetiles.rs#L3706) |
| `VICTORY_TILES_TRUST_LINEAR` | Dev | unset | off | [`pandora_pagetiles.rs`](../crates/victory-gpu/src/pandora_pagetiles.rs#L1793) |
| `VICTORY_TILES_VERIFY` | Dev | unset | off | [`pandora_pagetiles.rs`](../crates/victory-gpu/src/pandora_pagetiles.rs#L2567) |
| `VICTORY_TIMELINE` | Dev · diagnostics | unset | unset | [`record.rs`](../crates/victory-gpu/src/timeline/record.rs#L479) |
| `VICTORY_TIMELINE_AT` | Dev · diagnostics | unset | `60.0` | [`record.rs`](../crates/victory-gpu/src/timeline/record.rs#L485) |
| `VICTORY_TIMELINE_FRAMES` | Dev · diagnostics | unset | `3` | [`record.rs`](../crates/victory-gpu/src/timeline/record.rs#L486) |
| `VICTORY_TIMELINE_STALL` | Dev · diagnostics | unset | `10.0` | [`record.rs`](../crates/victory-gpu/src/timeline/record.rs#L493) |
| `VICTORY_TIMER_LOG` | Dev | unset | on | [`run.rs`](../apps/pandora/src/run.rs#L989) |
| `VICTORY_TITLE_AFFINITY` | Dev | unset | conditional | [`kernel.rs`](../crates/victory-hle/src/modules/kernel.rs#L952) |
| `VICTORY_TITLE_BREAK_TRACE` | Dev | unset | on | [`pandora_breaktrace.rs`](../crates/victory-loader/src/crash/pandora_breaktrace.rs#L31) |
| `VICTORY_TITLE_FPS` | Dev | unset | unset | [`run.rs`](../apps/pandora/src/run.rs#L749) |
| `VICTORY_TITLE_PATCH` | Dev | unset | type default | [`run.rs`](../apps/pandora/src/run.rs#L1555) |
| `VICTORY_TITLE_PATCHES` | Dev | unset | on | [`run.rs`](../apps/pandora/src/run.rs#L1549) |
| `VICTORY_TITLE_PRIORITIES` | Dev | unset | off | [`kernel.rs`](../crates/victory-hle/src/modules/kernel.rs#L885) |
| `VICTORY_TITLE_SPARE_MB` | Dev | unset | `10240` | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L237) |
| `VICTORY_TITLE_WATCHDOG` | Dev | unset | off | [`run.rs`](../apps/pandora/src/run.rs#L1036) |
| `VICTORY_TRAIL` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L961) |
| `VICTORY_TRANSFER_COST` | Dev | unset | off | [`cardmeter.rs`](../crates/victory-gpu/src/cardmeter.rs#L105) |
| `VICTORY_TRANSLATE_JOBS` | Dev | unset | unset | [`shader_cache.rs`](../crates/victory-gpu/src/shader_cache.rs#L307) |
| `VICTORY_TRANSLATE_ONLY` | Dev | unset | type default | [`translate.rs`](../apps/pandora/src/translate.rs#L643) |
| `VICTORY_TRANSLATOR` | Build | build-time | set by Cargo/build script | [`shader_cache.rs`](../crates/victory-gpu/src/shader_cache.rs#L122) |
| `VICTORY_TRANSLATOR_LEGACY` | Build | build-time | set by Cargo/build script | [`shader_cache.rs`](../crates/victory-gpu/src/shader_cache.rs#L124) |
| `VICTORY_TRANSLATOR_NATIVE` | Build | build-time | set by Cargo/build script | [`shader_cache.rs`](../crates/victory-gpu/src/shader_cache.rs#L120) |
| `VICTORY_TRAP_LOG` | Test | unset | unset | [`thunks.rs`](../crates/victory-loader/src/thunks.rs#L160) |
| `VICTORY_TR_HEAP` | Dev | unset | follows `VICTORY_NATIVE` | [`pandora_tr.rs`](../crates/victory-gpu/src/pandora_tr.rs#L57) |
| `VICTORY_UAV_POOL` | Dev | unset | on | [`uav_pool.rs`](../crates/victory-gpu/src/host/uav_pool.rs#L65) |
| `VICTORY_UNDER_THREADS` | Dev | unset | conditional | [`land.rs`](../crates/victory-gpu/src/land.rs#L363) |
| `VICTORY_UNDER_WIDE` | Dev | unset | on | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L3049) |
| `VICTORY_UNDER_WORDS` | Dev | unset | on | [`send.rs`](../crates/victory-gpu/src/host/send.rs#L60) |
| `VICTORY_UNIFIED` | Dev | unset | conditional | [`shader.rs`](../crates/victory-shader/src/emit/shader.rs#L285) |
| `VICTORY_UNIFIED_H2_WIDE_VA` | Dev | unset | off | [`pandora_unified.rs`](../crates/victory-gpu/src/pandora_unified.rs#L238) |
| `VICTORY_UNIFORM_LOADS` | Dev | unset | off | [`analysis.rs`](../crates/victory-shader/src/emit/lower/analysis.rs#L600) |
| `VICTORY_UNORDERED_NOW_KB` | Dev | unset | conditional | [`resource.rs`](../crates/victory-gpu/src/resource.rs#L2155) |
| `VICTORY_UNWATCHED_FRAMES` | Dev | unset | `1` | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L2316) |
| `VICTORY_UPCOPY_CHECK` | Dev | unset | off | [`upcheck.rs`](../crates/victory-gpu/src/host/upcheck.rs#L33) |
| `VICTORY_UPLOAD_GUARD` | Dev | unset | on | [`texture.rs`](../crates/victory-gpu/src/texture.rs#L1615) |
| `VICTORY_UPLOAD_POOL_MB` | Dev | unset | unset | [`host.rs`](../crates/victory-gpu/src/host.rs#L3361) |
| `VICTORY_UPLOAD_QUEUE` | Dev | unset | unset | [`upq.rs`](../crates/victory-gpu/src/host/upq.rs#L16) |
| `VICTORY_VEHICLE_AUTO_CENTER` | F1 · VEHICLE AUTO-CENTER (live) | inherited | on | [`mousehook.rs`](../crates/victory-hle/src/mousehook.rs#L102) · [`play.rs`](../apps/pandora/src/play.rs#L144) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L253) |
| `VICTORY_VIEW_COPY` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L5735) |
| `VICTORY_VIEW_EXTENT` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/descriptor/host.rs#L5898) |
| `VICTORY_VIEW_GUARD` | Dev | unset | on | [`watch.rs`](../crates/victory-gpu/src/watch.rs#L3187) |
| `VICTORY_VIEW_INLINE` | Dev | unset | on | [`descriptor.rs`](../crates/victory-gpu/src/descriptor.rs#L1573) |
| `VICTORY_VIEW_LIMIT` | Dev | unset | unset | [`main.rs`](../apps/pandora/src/main.rs#L714) |
| `VICTORY_VIEW_THREADS` | Dev | unset | unset | [`land.rs`](../crates/victory-gpu/src/land.rs#L378) |
| `VICTORY_VOICE_LOG` | Dev | unset | unset | [`audio.rs`](../crates/victory-hle/src/modules/audio.rs#L864) |
| `VICTORY_VRAM_BUDGET_MB` | Dev | unset | unset | [`host.rs`](../crates/victory-gpu/src/host.rs#L1291) |
| `VICTORY_WAIT_RESIDENT` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L214) |
| `VICTORY_WAIT_SPIN` | Dev | unset | conditional | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L1745) |
| `VICTORY_WALLS_TRACE` | Dev | unset | off / `0` | [`host.rs`](../crates/victory-gpu/src/host.rs#L6195) · [`dstorage.rs`](../crates/victory-hle/src/modules/dstorage.rs#L948) |
| `VICTORY_WARMUP_MARK` | Dev | unset | empty | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L1291) |
| `VICTORY_WARMUP_RESTART` | Dev | unset | empty | [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L569) |
| `VICTORY_WARM_BAD` | Dev | unset | off | [`warm.rs`](../apps/pandora/src/warm.rs#L144) |
| `VICTORY_WARM_LIBRARY_THREADS` | Dev | unset | `THREADS` | [`warm.rs`](../apps/pandora/src/warm.rs#L294) |
| `VICTORY_WARM_SECONDS` | Dev | unset | unset | [`translate.rs`](../apps/pandora/src/translate.rs#L179) |
| `VICTORY_WARM_SHARED` | Dev | unset | off | [`warm.rs`](../apps/pandora/src/warm.rs#L264) |
| `VICTORY_WARP` | Dev | unset | off | [`host.rs`](../crates/victory-shader/src/emit/host.rs#L234) |
| `VICTORY_WATCH` | Dev | unset | unset | [`run.rs`](../apps/pandora/src/run.rs#L958) |
| `VICTORY_WATCH_LARGE_XMEM` | Dev | unset | on | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L845) |
| `VICTORY_WATER_LIGHT` | F1 · WATER LIGHT | unset | off | [`make.rs`](../crates/victory-gpu/src/pipeline/make.rs#L137) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L272) |
| `VICTORY_WATER_VOLUME_PORTALS` | Dev | unset | off | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L1617) |
| `VICTORY_WAVE_DEEP_SKIPS` | Dev | unset | on | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L1670) |
| `VICTORY_WAVE_FOLDED` | Dev | unset | off / on | [`fold.rs`](../crates/victory-shader/src/fold.rs#L62) |
| `VICTORY_WAVE_FOLDED_ONLY` | Dev | unset | unset | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L2111) |
| `VICTORY_WAVE_FOLDED_SKIP` | Dev | unset | unset | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L2112) |
| `VICTORY_WAVE_LOCAL` | Dev | unset | on / off | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L1528) |
| `VICTORY_WAVE_OWN_BITS` | Dev | unset | on | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L1019) |
| `VICTORY_WAVE_PAIR` | Dev | unset | on | [`pair.rs`](../crates/victory-shader/src/emit/lower/pair.rs#L42) |
| `VICTORY_WAVE_PAIR_NOT` | Dev | unset | type default | [`pair.rs`](../crates/victory-shader/src/emit/lower/pair.rs#L74) |
| `VICTORY_WAVE_WHY` | Dev | unset | off | [`lower.rs`](../crates/victory-shader/src/emit/lower.rs#L1632) · [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L1356) · [`ir.rs`](../crates/victory-shader/src/ir.rs#L1048) |
| `VICTORY_WAVE_WIDE` | Dev | unset | on | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L1429) |
| `VICTORY_WAVE_WIDE_FALLBACK` | Dev | unset | on | [`mod.rs`](../crates/victory-shader/src/emit/mod.rs#L1466) |
| `VICTORY_WAVE_WIDE_FALLBACK_SKIP` | Dev | unset | conditional | [`analysis.rs`](../crates/victory-shader/src/emit/lower/analysis.rs#L320) |
| `VICTORY_WC_BAR` | Dev | unset | unset | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L2817) |
| `VICTORY_WC_NO_BACK` | F1 · SKIP BIG COPY-BACKS | `1` | off | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L2770) · [`play.rs`](../apps/pandora/src/play.rs#L81) · [`menu.rs`](../crates/victory-gpu/src/host/menu.rs#L274) |
| `VICTORY_WC_NO_BACK_MIN_KB` | Play | `1024` | `0` | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L2781) · [`play.rs`](../apps/pandora/src/play.rs#L82) |
| `VICTORY_WHEEL_SCROLL_INVERT` | Launcher input | inherited | off | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L1862) · [`play.rs`](../apps/pandora/src/play.rs#L143) |
| `VICTORY_WHEEL_SENS` | Launcher input | inherited | `DEFAULT_WHEEL_SENS` | [`gameinput.rs`](../crates/victory-hle/src/modules/gameinput.rs#L1877) · [`play.rs`](../apps/pandora/src/play.rs#L142) |
| `VICTORY_WIDE_BACK` | Play | `1` | unset | [`play.rs`](../apps/pandora/src/play.rs#L64) |
| `VICTORY_WIDE_FILLS` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L12536) |
| `VICTORY_WIDE_MERGE` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L3884) |
| `VICTORY_WIDE_REFRESH` | Dev | unset | unset | [`host.rs`](../crates/victory-gpu/src/host.rs#L12256) |
| `VICTORY_WIDE_SPIN` | Dev | unset | `0` | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L1712) |
| `VICTORY_WIDE_TEXTURES` | Dev | unset | on | [`host.rs`](../crates/victory-gpu/src/host.rs#L12554) |
| `VICTORY_WIDE_THREADS` | Dev | unset | unset | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L1765) |
| `VICTORY_WINDOWS_BUILD` | Dev | unset | unset | [`main.rs`](../apps/pandora/src/main.rs#L130) |
| `VICTORY_WINDOW_KB` | Dev | unset | unset | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L5087) |
| `VICTORY_WINDOW_MAX` | Dev | unset | unset | [`lifecycle.rs`](../crates/victory-hle/src/modules/lifecycle.rs#L461) |
| `VICTORY_WINDOW_OFFSCREEN` | Dev | unset | off | [`host.rs`](../crates/victory-gpu/src/host.rs#L16363) · [`lifecycle.rs`](../crates/victory-hle/src/modules/lifecycle.rs#L404) |
| `VICTORY_WINDOW_REACH_KB` | Dev | unset | unset | [`shadow.rs`](../crates/victory-gpu/src/shadow.rs#L5119) |
| `VICTORY_WRITE_SITES` | Dev | unset | unset | [`titlewrite.rs`](../crates/victory-gpu/src/titlewrite.rs#L251) · [`write_sites.rs`](../crates/victory-loader/src/write_sites.rs#L288) |
| `VICTORY_WRITE_SKIP` | Dev | unset | on | [`draw.rs`](../crates/victory-gpu/src/draw.rs#L450) |
| `VICTORY_XMA_DUMP` | Dev | unset | unset | [`audio.rs`](../crates/victory-hle/src/modules/audio.rs#L841) |
| `VICTORY_XMA_REFERENCE` | Test | unset | unset | [`xma.rs`](../crates/victory-formats/src/xma.rs#L2165) |
| `VICTORY_XMA_STREAMS` | Test | unset | unset | [`xma.rs`](../crates/victory-formats/src/xma.rs#L2120) |
| `VICTORY_XMEM_SECTIONS` | Dev | unset | off | [`xmem.rs`](../crates/victory-hle/src/modules/xmem.rs#L1117) |
| `WINEPREFIX` | Tool input | inherited | unset | [`sample_resource_retention.py`](../scripts/sample_resource_retention.py#L76) |
| `XDG_CACHE_HOME` | Host | inherited | unset | [`config.rs`](../crates/victory-core/src/config.rs#L198) |
