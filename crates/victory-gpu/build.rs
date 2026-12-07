//! Fingerprints the shader translator, so that cached translations
//! (`src/shader_cache.rs`) last until the translator itself changes and not
//! only until the next build of anything.

use std::path::{Path, PathBuf};

fn files(dir: &Path, out: &mut Vec<PathBuf>) {
    for entry in std::fs::read_dir(dir).into_iter().flatten().flatten() {
        let path = entry.path();
        if path.is_dir() {
            files(&path, out);
        } else {
            out.push(path);
        }
    }
}

fn main() {
    let here = PathBuf::from(std::env::var_os("CARGO_MANIFEST_DIR").unwrap_or_default());
    let crates = here.join("..");
    let root = crates.join("..");
    // The translator, what it is built from, and the form entries are kept in.
    let mut all = vec![
        crates.join("victory-shader/Cargo.toml"),
        crates.join("pandora-shader-abi/src/lib.rs"),
        here.join("src/shader_cache.rs"),
        root.join("Cargo.lock"),
        root.join("rust-toolchain.toml"),
    ];
    let source = crates.join("victory-shader/src");
    println!("cargo:rerun-if-changed={}", source.display());
    files(&source, &mut all);
    all.sort();
    let mut hash = blake3::Hasher::new();
    for path in &all {
        println!("cargo:rerun-if-changed={}", path.display());
        // Names and line endings as they are in every checkout.
        let name = path.file_name().unwrap_or_default().to_string_lossy().into_owned();
        let bytes: Vec<u8> = std::fs::read(path).unwrap_or_default().into_iter().filter(|&b| b != 13).collect();
        hash.update(name.as_bytes());
        hash.update(&(bytes.len() as u64).to_le_bytes());
        hash.update(&bytes);
    }
    println!("cargo:rerun-if-changed=build.rs");
    // The build the F3 panel names: `VICTORY_BUILD_NAME` when set, else the
    // release tag it was built at (v2026.11.28.03), with the commits since
    // when it was built later (v2026.11.28.03-290), else the commit.
    println!("cargo:rerun-if-env-changed=VICTORY_BUILD_NAME");
    let git = |args: &[&str]| {
        std::process::Command::new("git")
            .args(args)
            .current_dir(&here)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    for path in ["HEAD", "logs/HEAD", "packed-refs", "refs/tags"] {
        if let Some(p) = git(&["rev-parse", "--path-format=absolute", "--git-path", path]) {
            println!("cargo:rerun-if-changed={p}");
        }
    }
    let build = std::env::var("VICTORY_BUILD_NAME").ok().filter(|v| !v.trim().is_empty()).unwrap_or_else(|| {
        match git(&["describe", "--tags", "--match", "v20*", "--long", "HEAD"]) {
            // tag-commits-gHASH
            Some(d) => {
                let mut parts = d.rsplitn(3, '-');
                let (_, since, tag) = (parts.next(), parts.next().unwrap_or("0"), parts.next().unwrap_or(&d));
                if since == "0" { tag.to_owned() } else { format!("{tag}-{since}") }
            }
            None => git(&["rev-parse", "--short=8", "HEAD"]).unwrap_or_else(|| "unknown".to_owned()),
        }
    });
    println!("cargo:rustc-env=VICTORY_BUILD={build}");
    let translator = hash.finalize().to_hex();
    // Pandora 0.2.0 moved the binding contract and neutralised labels.
    // The audited rebrand emits the same shaders and can reuse the m9 cache.
    // Pandora 0.2.1 changes only the caption and package versions.
    let translator = match translator.as_str() {
        // A test-only change in shader_cache.rs leaves the translator and
        // cache records intact. Reuse the integrated v7 preload for this digest.
        "d2865bed8224466a0b241fe13a755779c608305d449fcb545290161c31b3d902"
        // The hit provenance tap is compiled into uncached diagnostics twins only.
        | "0abc27436d1064bd0a5758749619ab1056fa00b17461779d48f815da3a14d2db" =>
            "2cf32d648b20039030069b915b6cfeb9a94b8f553748d8af57917aed69f89b94",
        // The visibility visit audit keys its opt-in software shaders
        // separately. The legacy distance rule changes only explicit DXR
        // visibility translations, outside the software shader cache.
        "f92a2d8e3417da34a0b5cc50bf6a79457d861d9a0c00a4d20fd516edbafe9f9c"
        | "0a4aafaa11b94de3fd33f822791a9226cad94931f662e4adfaea5c5fe208721d" =>
            "fee97134f70077b61c285aa8788f3590a19f93c3f14bb3a47439803e7fe54292",
        // The matched shadow capture uses separate, uncached variants.
        // Keep the software key used by the warmed RT5 and RT6 binaries.
        "103f81412f73fd6204d5ba4d0d32f9f5cbaa73667c377e9ee8d0bcaf041e5446"
        | "1d483e60452156d22ad972c803a5b17d82e71d1f3cfe1668d9fb63d865d85c16"
        // The extra source words are read only by uncached native variants.
        | "afa28cfc648388385582632beb3d1c84243271f5edcf7236f22b28ae76b79fc5"
        // The surface query and shared candidate reader are also uncached.
        | "c25a75d1cd58b9d90cacf7650c32427042ac74e59ce1ec617c2e3dc84efab7be"
        // The engine-triangle query is an uncached A/B variant as well.
        | "479437581692a8c989c4c6566936dfa689d917edfc95c3b26328eed19696769a"
        | "62476daff04f4de59b2996359de24dc83fa845226e12a286d9c10c0d41727fc4"
        // The order experiment uses an explicit diagnostic shader variant.
        | "f0be86f38b14a739a9fd995c3499db064d7c4a0d22568875a52da751d0c6c619"
        | "a420f6ef00c8ef9954fdc695a384b2e600e4f0ec6df62f490208ad4280031eda"
        | "389581e129c15f70e6ce6dffcee5c8bd30c0b794b0e0b55b59fcf0cf4314d5f4" =>
            "0a4aafaa11b94de3fd33f822791a9226cad94931f662e4adfaea5c5fe208721d",
        "44296243deefd9598434ecea12d7e6df75b4a48a8f14f455e925ff7b8869f0ea"
        | "74d83a7c90ee349e24736a8667442bf8529dc17d5461983a0f18b92e8b01126b" =>
            "49e8a6ad5384247b591775bb0f07c4bd41b3b52ab2f352fb656b46ac337b444e",
        other => other,
    };
    println!("cargo:rustc-env=VICTORY_TRANSLATOR_NATIVE={translator}");
    // The unified CBV changes leave the old lowering and cache encoding
    // intact. Reuse the pre-unified key only for this audited source digest,
    // so subsequent translator changes still invalidate stale translations.
    // This digest only adds the umbrella to switch selection. Both emitted
    // shader variants and their cache encodings remain byte-identical.
    let translator = match translator {
        // Native heap v1 is separately keyed. Old shader hits get the
        // PSV name-table repair on read, so this exact change can keep
        // the staged int22 fingerprints for the legacy ABI.
        "cd4fe0f7aa30acf437f2b2068eb866ea493af335a09916dda8dd52f95dd0631f" =>
            "578e30d76ef322865f73a699d2b76c510af44ff6196b37035d32c4020c4c6b95",
        "be43f1d99c1bc9b6c8f8ac1ee0ac8bba67fb29e88b9fd24d6f40044d4eb61375" =>
            "e5484d1c7174cfda1b1abdc6e5a22b0718a49dab8a30a6d39cb6aaa677404288",
        other => other,
    };
    let legacy = match translator {
        "e5484d1c7174cfda1b1abdc6e5a22b0718a49dab8a30a6d39cb6aaa677404288" =>
            "c5774a4b51509aae931bcbecded96263b5f732641a0fa8e8882c38f5c3505abd",
        other => other,
    };
    println!("cargo:rustc-env=VICTORY_TRANSLATOR={translator}");
    println!("cargo:rustc-env=VICTORY_TRANSLATOR_LEGACY={legacy}");
}
