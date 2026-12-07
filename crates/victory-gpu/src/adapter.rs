//! Read-only adapter queries for the launcher and the D3D12 backend.
//! A launcher probe creates a device without queues, heaps or title state.

use anyhow::{Context, Result};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_12_0;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::{IDXGIAdapter1, IDXGIDevice};
use windows::core::Interface;

pub const MESH_SHADER_TIER_1: i32 = D3D12_MESH_SHADER_TIER_1.0;
pub const RAYTRACING_TIER_1_1: i32 = D3D12_RAYTRACING_TIER_1_1.0;
pub const RESOURCE_BINDING_TIER_3: i32 = D3D12_RESOURCE_BINDING_TIER_3.0;

#[derive(Debug, PartialEq, Eq)]
pub struct AdapterCapabilities {
    pub name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub dedicated_bytes: u64,
    /// Packed Windows UMD version, or zero when DXGI cannot provide it.
    pub driver_version: u64,
    /// A failed feature-level 12_0 device creation leaves the feature fields unset.
    pub device_error: Option<u32>,
    pub mesh_shader_tier: i32,
    pub raytracing_tier: i32,
    pub shader_model: (u32, u32),
    pub resource_binding_tier: i32,
    pub enhanced_barriers: bool,
    pub gpu_upload_heap: bool,
}

/// Probe the adapter selected by the same hardware policy as the host and warm-up.
pub fn probe() -> Result<AdapterCapabilities> {
    let adapter = if cfg!(feature = "diagnostics") && crate::switch::on("VICTORY_D3D12_WARP") {
        crate::host::warp_adapter()?.cast()?
    } else {
        victory_shader::emit::host::hardware_adapter()
            .context("Windows did not report a hardware graphics adapter")?.0
    };
    // SAFETY: the adapter is an owned DXGI interface. The device out pointer has
    // the requested interface type. Each feature tag matches its output structure.
    unsafe {
        let desc = IDXGIAdapter1::GetDesc1(&adapter).context("Reading the graphics adapter description")?;
        let end = desc.Description.iter().position(|&c| c == 0).unwrap_or(desc.Description.len());
        let mut caps = AdapterCapabilities {
            name: String::from_utf16_lossy(&desc.Description[..end]),
            vendor_id: desc.VendorId,
            device_id: desc.DeviceId,
            dedicated_bytes: desc.DedicatedVideoMemory as u64,
            driver_version: driver_version(&adapter) as u64,
            device_error: None,
            mesh_shader_tier: 0,
            raytracing_tier: 0,
            shader_model: (0, 0),
            resource_binding_tier: 0,
            enhanced_barriers: false,
            gpu_upload_heap: false,
        };
        let mut device: Option<ID3D12Device> = None;
        if let Err(error) = D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_12_0, &mut device) {
            caps.device_error = Some(error.code().0 as u32);
            return Ok(caps);
        }
        let device = device.context("Direct3D 12 did not return a graphics device")?;
        if let Some(options) = feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS>(&device, D3D12_FEATURE_D3D12_OPTIONS) {
            caps.resource_binding_tier = options.ResourceBindingTier.0;
        }
        if let Some(options) = feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>(&device, D3D12_FEATURE_D3D12_OPTIONS5) {
            caps.raytracing_tier = options.RaytracingTier.0;
        }
        if let Some(options) = feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS7>(&device, D3D12_FEATURE_D3D12_OPTIONS7) {
            caps.mesh_shader_tier = options.MeshShaderTier.0;
        }
        caps.enhanced_barriers = feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS12>(&device, D3D12_FEATURE_D3D12_OPTIONS12)
            .is_some_and(|options| options.EnhancedBarriersSupported.as_bool());
        caps.shader_model = crate::streamline::device_shader_model(&device).unwrap_or_default();
        caps.gpu_upload_heap = gpu_upload_heap_supported(&device);
        Ok(caps)
    }
}

/// The caller must pair the feature tag with its D3D12 output structure.
unsafe fn feature<T: Default>(device: &ID3D12Device, feature: D3D12_FEATURE) -> Option<T> {
    let mut options = T::default();
    // SAFETY: the caller provided the matching type and the buffer is writable
    // for exactly the size passed to the driver.
    unsafe { device.CheckFeatureSupport(feature, (&raw mut options).cast(), size_of::<T>() as u32) }
        .ok()?;
    Some(options)
}

/// D3D12's effective GPU upload heap capability. For discrete GPUs it
/// requires ReBAR plus runtime and driver support. An unrecognized feature
/// query also requires ordinary upload heaps and copies to device-local memory.
pub fn gpu_upload_heap_supported(device: &ID3D12Device) -> bool {
    // SAFETY: OPTIONS16 matches the output structure.
    let options = unsafe { feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS16>(device, D3D12_FEATURE_D3D12_OPTIONS16) };
    options.is_some_and(|options| options.GPUUploadHeapSupported.as_bool())
}

pub(crate) fn inline_raytracing_supported(device: &ID3D12Device) -> bool {
    // SAFETY: OPTIONS5 matches the output structure.
    let options = unsafe { feature::<D3D12_FEATURE_DATA_D3D12_OPTIONS5>(device, D3D12_FEATURE_D3D12_OPTIONS5) };
    options.is_some_and(|options| options.RaytracingTier.0 >= RAYTRACING_TIER_1_1)
}

/// DXGI's UMD version query. All APIs share the package version from WDDM 2.3.
pub(crate) fn driver_version(adapter: &IDXGIAdapter1) -> i64 {
    // SAFETY: this is a read-only query on the caller's live adapter interface.
    unsafe { adapter.CheckInterfaceSupport(&IDXGIDevice::IID) }.unwrap_or(0)
}
