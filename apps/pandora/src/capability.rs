//! Launcher policy and the pipe used to probe D3D12 before preparation.
//! A new process lets the launcher install and retry the Agility SDK before
//! its own process loads Direct3D 12.

use std::collections::BTreeMap;
use std::fmt;
use std::io::{self, Write};
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};

use anyhow::{Context, Result, ensure};
use victory_hle::adapter::{self, MESH_SHADER_TIER_1, RAYTRACING_TIER_1_1, RESOURCE_BINDING_TIER_3};
use victory_hle::streamline::SHADER_MODEL_NEEDED;
use windows_sys::Win32::System::Threading::CREATE_NO_WINDOW;

pub use victory_hle::adapter::AdapterCapabilities;

const RECORD: &str = "adapter-capabilities-v2\t";
const GPU_REQUIREMENT: &str = "Pandora requires a GeForce RTX 20 series (Turing) or newer, or a GPU with equivalent Direct3D 12 support.";
const NVIDIA_VENDOR_ID: u32 = 0x10de;
// Microsoft's Agility SDK 1.608 release documents 526.98 for Enhanced
// Barriers, the newest required feature here. GPU upload heaps are optional.
// https://devblogs.microsoft.com/directx/agility-sdk-1-608-0/
const NVIDIA_MINIMUM: u32 = 52_698;

#[derive(Debug)]
pub struct Blocked(pub String);

impl fmt::Display for Blocked {
    fn fmt(&self, out: &mut fmt::Formatter<'_>) -> fmt::Result {
        out.write_str(&self.0)
    }
}

impl std::error::Error for Blocked {}

pub fn worker() -> Result<()> {
    let caps = adapter::probe()?;
    writeln!(io::stdout().lock(), "{RECORD}{}", record(&caps))?;
    Ok(())
}

pub fn probe(program: &Path, settings: &BTreeMap<String, String>) -> Result<AdapterCapabilities> {
    // Apply the same effective adapter override as the upcoming launch. The
    // normal settings clear inherited diagnostics switches and retain the adapter.
    let out = Command::new(program)
        .arg("adapter-capabilities")
        .env_remove("VICTORY_LOG_FILE")
        .env_remove("VICTORY_D3D12_WARP")
        .envs(settings.iter().filter(|(key, _)| {
            key.eq_ignore_ascii_case("VICTORY_ADAPTER") || key.eq_ignore_ascii_case("VICTORY_D3D12_WARP")
        }))
        .creation_flags(CREATE_NO_WINDOW)
        .stdin(Stdio::null())
        .output()
        .context("Starting the graphics capability check")?;
    ensure!(out.status.success(), "The graphics capability check failed ({})\n{}", out.status, String::from_utf8_lossy(&out.stderr).trim());
    read_record(&String::from_utf8_lossy(&out.stdout)).context("The graphics capability check returned an invalid result")
}

fn record(caps: &AdapterCapabilities) -> String {
    format!(
        "{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}",
        caps.vendor_id, caps.device_id, caps.dedicated_bytes, caps.driver_version, caps.device_error.unwrap_or(0),
        caps.mesh_shader_tier, caps.raytracing_tier, caps.shader_model.0, caps.shader_model.1,
        caps.resource_binding_tier, caps.enhanced_barriers, caps.gpu_upload_heap, caps.name.replace(['\n', '\r'], " "),
    )
}

fn read_record(text: &str) -> Option<AdapterCapabilities> {
    let mut fields = text.lines().find_map(|line| line.strip_prefix(RECORD))?.splitn(13, '\t');
    let vendor_id = fields.next()?.parse().ok()?;
    let device_id = fields.next()?.parse().ok()?;
    let dedicated_bytes = fields.next()?.parse().ok()?;
    let driver_version = fields.next()?.parse().ok()?;
    let hresult = fields.next()?.parse().ok()?;
    let mesh_shader_tier = fields.next()?.parse().ok()?;
    let raytracing_tier = fields.next()?.parse().ok()?;
    let shader_model = (fields.next()?.parse().ok()?, fields.next()?.parse().ok()?);
    let resource_binding_tier = fields.next()?.parse().ok()?;
    let enhanced_barriers = fields.next()?.parse().ok()?;
    let gpu_upload_heap = fields.next()?.parse().ok()?;
    let name = fields.next()?.to_owned();
    Some(AdapterCapabilities {
        name, vendor_id, device_id, dedicated_bytes, driver_version, device_error: (hresult != 0).then_some(hresult),
        mesh_shader_tier, raytracing_tier, shader_model, resource_binding_tier, enhanced_barriers, gpu_upload_heap,
    })
}

pub fn unavailable(error: anyhow::Error) -> Blocked {
    Blocked(format!("Pandora could not check the graphics adapter.\n\n{error:#}\n\n{GPU_REQUIREMENT}"))
}

fn driver_parts(caps: &AdapterCapabilities) -> [u16; 4] {
    let version = caps.driver_version;
    [(version >> 48) as u16, (version >> 32) as u16, (version >> 16) as u16, version as u16]
}

fn nvidia_version(caps: &AdapterCapabilities) -> Option<u32> {
    if caps.vendor_id != NVIDIA_VENDOR_ID || caps.driver_version == 0 {
        return None;
    }
    // For example, Windows package version 31.0.15.2698 is NVIDIA 526.98.
    let [_, _, branch, build] = driver_parts(caps);
    (build < 10_000).then_some(u32::from(branch.checked_sub(10)?) * 10_000 + u32::from(build))
}

fn driver_label(version: u32) -> String {
    format!("{}.{:02}", version / 100, version % 100)
}

pub fn old_driver(caps: &AdapterCapabilities) -> Option<u32> {
    nvidia_version(caps).filter(|&version| version < NVIDIA_MINIMUM)
}

/// DXR tiers describe the API exposed by the driver. NVIDIA documents shader
/// execution for DXR on GTX hardware. Match exact PCI IDs to keep nearby RTX
/// variants and unknown adapters out of the warning.
/// https://www.nvidia.com/en-us/geforce/news/geforce-gtx-dxr-ray-tracing-available-now/
/// https://download.nvidia.com/XFree86/Linux-x86_64/580.82.09/README/supportedchips.html
pub fn uses_shader_raytracing(caps: &AdapterCapabilities) -> bool {
    const SHADER_DXR_DEVICES: &[u32] = &[
        // GeForce GTX 16 series, including desktop, mobile, and OEM variants.
        0x1f0a, 0x1f82, 0x1f83, 0x1f91, 0x1f95, 0x1f96, 0x1f99, 0x1f9d, 0x1fdd,
        0x2182, 0x2184, 0x2187, 0x2188, 0x2191, 0x2192, 0x21c4, 0x21d1,
        // Pascal GeForce GTX 1060 6GB through 1080 Ti, and TITAN X / Xp.
        0x1b00, 0x1b02, 0x1b06, 0x1b80, 0x1b81, 0x1b82, 0x1b83, 0x1ba0, 0x1ba1, 0x1ba2,
        0x1be0, 0x1be1, 0x1c03, 0x1c06,
    ];
    caps.vendor_id == NVIDIA_VENDOR_ID
        && caps.raytracing_tier >= RAYTRACING_TIER_1_1
        && SHADER_DXR_DEVICES.contains(&caps.device_id)
}

pub fn log_result(log: &Path, caps: &AdapterCapabilities) -> Result<()> {
    let mut file = std::fs::OpenOptions::new().append(true).open(log)?;
    let [a, b, c, d] = driver_parts(caps);
    let driver = if caps.driver_version == 0 { "unknown".to_owned() } else { format!("{a}.{b}.{c}.{d}") };
    let nvidia = nvidia_version(caps).map_or_else(String::new, |v| format!(" nvidia_driver={}", driver_label(v)));
    writeln!(
        file, "# GPU: {} dedicated_vram_bytes={} driver={driver}{nvidia} device_error={:?} mesh_shader_tier={} raytracing_tier={} shader_model={}.{} resource_binding_tier={} enhanced_barriers={} gpu_upload_heap={} pci={:04x}:{:04x}",
        caps.name, caps.dedicated_bytes, caps.device_error, caps.mesh_shader_tier, caps.raytracing_tier,
        caps.shader_model.0, caps.shader_model.1, caps.resource_binding_tier, caps.enhanced_barriers, caps.gpu_upload_heap,
        caps.vendor_id, caps.device_id,
    )?;
    Ok(())
}

pub fn refusal(caps: &AdapterCapabilities, driver: Option<u32>, runtime_help: Option<&str>) -> Option<Blocked> {
    let mut missing = Vec::new();
    if let Some(code) = caps.device_error {
        missing.push(format!("• Direct3D 12 device at feature level 12_0 (0x{code:08X})"));
    } else {
        for (supported, name) in [
            (caps.mesh_shader_tier >= MESH_SHADER_TIER_1, "Mesh shaders tier 1"),
            (caps.raytracing_tier >= RAYTRACING_TIER_1_1, "DirectX Raytracing (DXR) tier 1.1"),
            (caps.shader_model >= SHADER_MODEL_NEEDED, "Shader Model 6.6"),
            (caps.resource_binding_tier >= RESOURCE_BINDING_TIER_3, "Resource Binding Tier 3"),
            (caps.enhanced_barriers, "Enhanced Barriers"),
        ] {
            if !supported {
                missing.push(format!("• {name}"));
            }
        }
    }
    if missing.is_empty() && driver.is_none() && runtime_help.is_none() {
        return None;
    }
    let mut message = format!("Pandora cannot start on the selected graphics adapter.\n\n{}\n", caps.name);
    if !missing.is_empty() {
        message.push_str(&format!("\nRequired features unavailable\n{}\n", missing.join("\n")));
    }
    if let Some(version) = driver {
        message.push_str(&format!(
            "\nInstalled NVIDIA driver {}. Install NVIDIA driver {} or newer for this GPU.\n",
            driver_label(version), driver_label(NVIDIA_MINIMUM),
        ));
    }
    if let Some(help) = runtime_help {
        message.push_str(&format!("\n{help}\n"));
    }
    message.push_str(&format!("\n{GPU_REQUIREMENT}"));
    Some(Blocked(message))
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn windows_driver(a: u16, b: u16, c: u16, d: u16) -> u64 {
        u64::from(a) << 48 | u64::from(b) << 32 | u64::from(c) << 16 | u64::from(d)
    }

    pub fn turing_without_rebar() -> AdapterCapabilities {
        AdapterCapabilities {
            name: "NVIDIA GeForce RTX 2080 Ti".to_owned(),
            vendor_id: NVIDIA_VENDOR_ID,
            device_id: 0x1e04,
            dedicated_bytes: 11 << 30,
            driver_version: windows_driver(31, 0, 15, 2698),
            device_error: None,
            mesh_shader_tier: MESH_SHADER_TIER_1,
            raytracing_tier: RAYTRACING_TIER_1_1,
            shader_model: SHADER_MODEL_NEEDED,
            resource_binding_tier: RESOURCE_BINDING_TIER_3,
            enhanced_barriers: true,
            gpu_upload_heap: false,
        }
    }

    pub fn ampere_8gb() -> AdapterCapabilities {
        AdapterCapabilities {
            name: "NVIDIA GeForce RTX 3070".to_owned(),
            device_id: 0x2484,
            dedicated_bytes: 8 << 30,
            driver_version: windows_driver(32, 0, 16, 2140),
            gpu_upload_heap: true,
            ..turing_without_rebar()
        }
    }

    pub fn shader_dxr() -> AdapterCapabilities {
        AdapterCapabilities {
            name: "NVIDIA GeForce GTX 1660 Ti".to_owned(),
            device_id: 0x2182,
            dedicated_bytes: 6 << 30,
            ..turing_without_rebar()
        }
    }

    pub fn without_dxr() -> AdapterCapabilities {
        AdapterCapabilities { raytracing_tier: 0, ..shader_dxr() }
    }

    pub fn older_driver() -> AdapterCapabilities {
        AdapterCapabilities {
            driver_version: windows_driver(31, 0, 15, 1694),
            enhanced_barriers: false,
            ..turing_without_rebar()
        }
    }

    #[test]
    fn probe_round_trips_the_selected_adapter_and_rejects_an_incomplete_record() {
        for caps in [turing_without_rebar(), ampere_8gb(), shader_dxr(), without_dxr(), older_driver()] {
            let answer = format!("loader status\r\n{RECORD}{}\r\n", record(&caps));
            assert_eq!(read_record(&answer), Some(caps));
        }
        assert!(read_record("loader status").is_none());
        assert!(read_record(&format!("{RECORD}4318\t8589934592")).is_none());
    }

    #[test]
    fn turing_without_rebar_passes_at_the_minimum_supported_driver() {
        let caps = turing_without_rebar();
        assert!(!caps.gpu_upload_heap);
        assert_eq!(nvidia_version(&caps), Some(NVIDIA_MINIMUM));
        assert!(refusal(&caps, old_driver(&caps), None).is_none());
    }

    #[test]
    fn a_gpu_without_dxr_is_refused_and_the_gpu_class_is_named() {
        let mut caps = without_dxr();
        for tier in [0, 10] {
            caps.raytracing_tier = tier;
            assert!(!uses_shader_raytracing(&caps));
            let text = refusal(&caps, old_driver(&caps), None).unwrap().0;
            assert!(text.contains(&caps.name));
            assert!(text.contains("DirectX Raytracing (DXR) tier 1.1"));
            assert!(text.contains("GeForce RTX 20 series (Turing)"));
            assert!(!text.contains("Install NVIDIA driver"));
        }
    }

    #[test]
    fn a_gtx_1660_ti_with_dxr_1_1_warns_and_passes_the_requirements() {
        let caps = shader_dxr();
        assert!(uses_shader_raytracing(&caps));
        assert!(refusal(&caps, old_driver(&caps), None).is_none());
    }

    #[test]
    fn known_shader_dxr_devices_match_by_pci_id() {
        for device_id in [0x1f0a, 0x1f91, 0x2187, 0x2191, 0x21c4, 0x1b06] {
            let caps = AdapterCapabilities { name: "Graphics Adapter".to_owned(), device_id, ..shader_dxr() };
            assert!(uses_shader_raytracing(&caps), "PCI device {device_id:04x}");
        }
    }

    #[test]
    fn rtx_and_unknown_adapters_do_not_warn() {
        for (name, device_id) in [
            ("RTX 2080 Ti", 0x1e04), ("RTX 2060", 0x1f08), ("RTX 3070", 0x2484),
            ("RTX 4070", 0x2786), ("RTX 5090", 0x2b85), ("Unknown NVIDIA adapter", 0xffff),
        ] {
            let caps = AdapterCapabilities { name: name.to_owned(), device_id, ..shader_dxr() };
            assert!(!uses_shader_raytracing(&caps), "{name}");
        }
        let caps = AdapterCapabilities { vendor_id: 0x1002, ..shader_dxr() };
        assert!(!uses_shader_raytracing(&caps));
    }

    #[test]
    fn an_old_driver_names_the_installed_version_and_the_floor() {
        let mut caps = older_driver();
        let text = refusal(&caps, old_driver(&caps), None).unwrap().0;
        assert!(text.contains("Installed NVIDIA driver 516.94"));
        assert!(text.contains("Install NVIDIA driver 526.98 or newer"));
        assert!(text.contains("Enhanced Barriers"));
        caps.enhanced_barriers = true;
        assert!(refusal(&caps, old_driver(&caps), None).is_some());
        caps.driver_version = 0;
        assert!(refusal(&caps, old_driver(&caps), None).is_none());
        caps.vendor_id = 0x1002;
        caps.driver_version = older_driver().driver_version;
        assert!(refusal(&caps, old_driver(&caps), None).is_none());
    }

    #[test]
    fn all_other_hard_requirements_are_named() {
        let caps = AdapterCapabilities {
            mesh_shader_tier: 0, shader_model: (6, 5), resource_binding_tier: 2,
            enhanced_barriers: false, ..ampere_8gb()
        };
        let text = refusal(&caps, old_driver(&caps), None).unwrap().0;
        for requirement in ["Mesh shaders tier 1", "Shader Model 6.6", "Resource Binding Tier 3", "Enhanced Barriers"] {
            assert!(text.contains(requirement));
        }
        let caps = AdapterCapabilities { device_error: Some(0x887a0004), ..caps };
        let text = refusal(&caps, old_driver(&caps), None).unwrap().0;
        assert!(text.contains("feature level 12_0 (0x887A0004)"));
    }
}
