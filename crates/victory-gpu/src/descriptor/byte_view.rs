//! Retail D3D12 byte-offset buffer views. The workspace Windows bindings
//! predate these declarations from the Agility SDK 1.621 d3d12.h.

use std::ffi::c_void;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::{GUID, HRESULT, Interface, Result};

#[repr(transparent)]
#[derive(Clone)]
struct Device15(windows::core::IUnknown);

// SAFETY: this is the retail ID3D12Device15 IID and vtable prefix.
unsafe impl Interface for Device15 {
    type Vtable = Device15Vtable;
    const IID: GUID = GUID::from_u128(0x76cff76f_1e9b_4450_8cdc_34f1af788e5b);
}

#[repr(C)]
struct Device15Vtable {
    base: ID3D12Device14_Vtbl,
    register_trim_notification_callback: usize,
    unregister_trim_notification_callback: usize,
    try_create_srv: unsafe extern "system" fn(*mut c_void, *mut c_void, *const ByteSrv, D3D12_CPU_DESCRIPTOR_HANDLE) -> HRESULT,
    try_create_uav: unsafe extern "system" fn(*mut c_void, *mut c_void, *mut c_void, *const ByteUav, D3D12_CPU_DESCRIPTOR_HANDLE) -> HRESULT,
}

#[repr(C)]
struct ByteSrv {
    format: DXGI_FORMAT,
    dimension: D3D12_SRV_DIMENSION,
    mapping: u32,
    offset: u64,
    bytes: u64,
    stride: u32,
    flags: D3D12_BUFFER_SRV_FLAGS,
}

#[repr(C)]
struct ByteUav {
    format: DXGI_FORMAT,
    dimension: D3D12_UAV_DIMENSION,
    offset: u64,
    bytes: u64,
    stride: u32,
    counter_offset: u64,
    flags: D3D12_BUFFER_UAV_FLAGS,
}

const _: () = {
    assert!(size_of::<ByteSrv>() == 40);
    assert!(std::mem::offset_of!(ByteSrv, offset) == 16);
    assert!(size_of::<ByteUav>() == 48);
    assert!(std::mem::offset_of!(ByteUav, counter_offset) == 32);
};

/// A typed view at a byte offset that is not a whole element from the
/// backing's start. The runtime validates channel alignment and bounds.
pub(crate) unsafe fn write(
    device: &ID3D12Device,
    resource: &ID3D12Resource,
    at: D3D12_CPU_DESCRIPTOR_HANDLE,
    format: DXGI_FORMAT,
    offset: u64,
    bytes: u64,
    unordered: bool,
) -> Result<()> {
    let device: Device15 = device.cast()?;
    if unordered {
        let desc = ByteUav {
            format, dimension: D3D12_UAV_DIMENSION(9), offset, bytes, stride: 0,
            counter_offset: 0, flags: D3D12_BUFFER_UAV_FLAG_NONE,
        };
        // SAFETY: the caller owns the destination slot on this device. The
        // resource, ABI descriptor and Device15 interface live through the call.
        unsafe {
            (device.vtable().try_create_uav)(device.as_raw(), resource.as_raw(), std::ptr::null_mut(), &desc, at).ok()
        }
    } else {
        let desc = ByteSrv {
            format, dimension: D3D12_SRV_DIMENSION(12), mapping: D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING,
            offset, bytes, stride: 0, flags: D3D12_BUFFER_SRV_FLAG_NONE,
        };
        // SAFETY: the caller owns the destination slot on this device. The
        // resource, ABI descriptor and Device15 interface live through the call.
        unsafe { (device.vtable().try_create_srv)(device.as_raw(), resource.as_raw(), &desc, at).ok() }
    }
}
