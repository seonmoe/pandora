//! Console acceleration-structure hand-offs. The engine keeps its allocation
//! handles, while native D3D12 records work on the engine's command lists.

use std::ffi::c_void;

#[cfg(feature = "diagnostics")]
pub(crate) mod audit;
pub mod engine;
pub mod native;

/// `D3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC`, as the title
/// passes it (48 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BuildDesc {
    pub dest: u64,
    pub inputs: Inputs,
    /// A refit or update's source structure (0 for a build).
    pub source: u64,
    pub scratch: u64,
}

/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_INPUTS` (24 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Inputs {
    pub top: bool,
    pub flags: u32,
    /// Instances, or geometry descs.
    pub count: u32,
    /// The descs are an array of pointers (`DescsLayout` 1), else an array.
    pub pointers: bool,
    pub descs: u64,
}

/// `D3D12_RAYTRACING_GEOMETRY_DESC` (56 bytes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Geometry {
    Triangles {
        flags: u32,
        transform: u64,
        index_format: u32,
        vertex_format: u32,
        indices: u32,
        vertices: u32,
        index_buffer: u64,
        vertex_buffer: u64,
        vertex_stride: u64,
    },
    Boxes {
        flags: u32,
        count: u64,
        boxes: u64,
        stride: u64,
    },
}

/// One element of the batched build's array: the standard desc, at 48 the
/// number of postbuild-info descs, and at 56 their address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Element {
    pub desc: BuildDesc,
    pub postbuilds: u32,
    pub postbuild_descs: u64,
}

pub const BUILD_DESC_BYTES: usize = 48;
pub const INPUTS_BYTES: usize = 24;
pub const GEOMETRY_DESC_BYTES: usize = 56;
pub const ELEMENT_BYTES: usize = 80;
pub const POSTBUILD_DESC_BYTES: usize = 16;
/// `D3D12_RAYTRACING_ACCELERATION_STRUCTURE_POSTBUILD_INFO_COMPACTED_SIZE`.
pub const COMPACTED_SIZE: u32 = 0;
const PERFORM_UPDATE: u32 = 0x20;

fn dword(bytes: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([bytes[at], bytes[at + 1], bytes[at + 2], bytes[at + 3]])
}

fn qword(bytes: &[u8], at: usize) -> u64 {
    u64::from(dword(bytes, at)) | u64::from(dword(bytes, at + 4)) << 32
}

fn structure_address(address: u64) -> bool {
    address != 0 && address < 1 << 40 && address.is_multiple_of(256)
}

impl BuildDesc {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < BUILD_DESC_BYTES {
            return None;
        }
        Some(Self {
            dest: qword(bytes, 0),
            inputs: Inputs::parse(&bytes[8..])?,
            source: qword(bytes, 32),
            scratch: qword(bytes, 40),
        })
    }

    fn plausible(&self) -> bool {
        structure_address(self.dest)
            && self.inputs.flags < 0x100
            && self.inputs.count < 1 << 24
            && (self.inputs.count == 0 || self.inputs.descs != 0)
            && (self.source == 0 || structure_address(self.source))
            && (self.inputs.flags & PERFORM_UPDATE == 0 || self.source != 0)
    }
}

impl Inputs {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < INPUTS_BYTES {
            return None;
        }
        let (kind, layout) = (dword(bytes, 0), dword(bytes, 12));
        if kind > 1 || layout > 1 {
            return None;
        }
        Some(Self {
            top: kind == 0,
            flags: dword(bytes, 4),
            count: dword(bytes, 8),
            pointers: layout == 1,
            descs: qword(bytes, 16),
        })
    }


}

impl Geometry {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < GEOMETRY_DESC_BYTES {
            return None;
        }
        let flags = dword(bytes, 4);
        match dword(bytes, 0) {
            0 => Some(Self::Triangles {
                flags,
                transform: qword(bytes, 8),
                index_format: dword(bytes, 16),
                vertex_format: dword(bytes, 20),
                indices: dword(bytes, 24),
                vertices: dword(bytes, 28),
                index_buffer: qword(bytes, 32),
                vertex_buffer: qword(bytes, 40),
                vertex_stride: qword(bytes, 48),
            }),
            1 => Some(Self::Boxes {
                flags,
                count: qword(bytes, 8),
                boxes: qword(bytes, 16),
                stride: qword(bytes, 24),
            }),
            _ => None,
        }
    }
}

impl Element {
    fn parse(bytes: &[u8]) -> Option<Self> {
        if bytes.len() < ELEMENT_BYTES {
            return None;
        }
        Some(Self {
            desc: BuildDesc::parse(bytes)?,
            postbuilds: dword(bytes, 48),
            postbuild_descs: qword(bytes, 56),
        })
    }
}

/// `len` bytes of committed title CPU memory at `at`, if it can be read.
fn title_bytes(at: u64, len: usize) -> Option<Vec<u8>> {
    if at == 0 || len == 0 || !crate::texture::committed(at as *const u8, len) {
        return None;
    }
    // SAFETY: committed memory read while the title's calling thread waits
    // in one of the wrappers below.
    Some(unsafe { std::slice::from_raw_parts(at as *const u8, len) }.to_vec())
}

/// The geometry descs of bottom-level `inputs`, all or none.
fn geometries(inputs: &Inputs) -> Option<Vec<Geometry>> {
    if inputs.top {
        return Some(Vec::new());
    }
    let n = inputs.count as usize;
    if n == 0 || n > 4096 {
        return None;
    }
    if inputs.pointers {
        let pointers = title_bytes(inputs.descs, 8 * n)?;
        (0..n)
            .map(|k| Geometry::parse(&title_bytes(qword(&pointers, 8 * k), GEOMETRY_DESC_BYTES)?))
            .collect()
    } else {
        title_bytes(inputs.descs, GEOMETRY_DESC_BYTES * n)?
            .chunks_exact(GEOMETRY_DESC_BYTES)
            .map(Geometry::parse)
            .collect()
    }
}

/// The engine supplies both builds and refits in this batch. The list still
/// contains the engine's geometry producers and synchronization commands.
extern "system" fn batched(_: *mut c_void, list: *mut c_void, count: u32, descs: *const c_void) {
    if !engine::enabled() {
        return;
    }
    #[cfg(feature = "diagnostics")]
    audit::batch(count, descs as u64);
    engine::record(list.cast_const().cast(), engine::capture_builds(count, descs as u64), false);
}

extern "system" fn rehydrate(_: *mut c_void, list: *mut c_void, count: u32, descs: *const c_void, inputs: *const u64) -> i32 {
    use windows::Win32::Foundation::{E_FAIL, E_INVALIDARG, E_NOTIMPL, S_OK};
    if !engine::enabled() {
        return E_NOTIMPL.0;
    }
    if count == 0 {
        return S_OK.0;
    }
    let builds = engine::capture_rehydration(count, descs as u64, inputs as u64);
    if builds.len() != count as usize || builds.iter().any(|build| !matches!(build.input, engine::BuildInput::Bottom(Some(_)))) {
        return E_INVALIDARG.0;
    }
    if engine::record(list.cast_const().cast(), builds, true) { S_OK.0 } else { E_FAIL.0 }
}

extern "system" fn copy_structure(_: *mut c_void, list: *mut c_void, dest: u64, source: u64, mode: i32) {
    use windows::Win32::Graphics::Direct3D12::D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT;
    // The console entry records a copy only for COMPACT.
    if mode == D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE_COMPACT.0
        && structure_address(dest) && structure_address(source) && engine::enabled()
    {
        native::engine::record_compact(list.cast_const().cast(), dest, source);
    }
}

const BATCHED_SYMBOL: &str = "?BuildRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList6@@IPEBUD3D12XBOX_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_BATCHED_DESC2@@@Z";
const REHYDRATE_SYMBOL: &str = "?RehydrateRaytracingAccelerationStructureBatched2X@XboxBvhBuilder@@QEAAJPEAUID3D12GraphicsCommandList8@@IPEBUD3D12_BUILD_RAYTRACING_ACCELERATION_STRUCTURE_DESC@@PEB_K@Z";
const COPY_SYMBOL: &str = "?CopyRaytracingAccelerationStructure@XboxBvhBuilder@@QEAAXPEAUID3D12GraphicsCommandList4@@_K1W4D3D12_RAYTRACING_ACCELERATION_STRUCTURE_COPY_MODE@@@Z";

/// Bind the GPU recording imports directly to the host recorder. The
/// engine still uses its CPU prebuild routine to size its logical handles.
pub fn hook(symbol: &str) -> Option<usize> {
    Some(match symbol {
        BATCHED_SYMBOL => batched as *const () as usize,
        REHYDRATE_SYMBOL => rehydrate as *const () as usize,
        COPY_SYMBOL => copy_structure as *const () as usize,
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn desc_bytes(dest: u64, flags: u32, count: u32, descs: u64) -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(dest.to_le_bytes()); // result
        b.extend(1u32.to_le_bytes()); // bottom level
        b.extend(flags.to_le_bytes());
        b.extend(count.to_le_bytes());
        b.extend(0u32.to_le_bytes()); // desc layout: an array
        b.extend(descs.to_le_bytes());
        b.extend(0u64.to_le_bytes()); // source
        b.extend(0x1_dc00_0000u64.to_le_bytes()); // scratch
        assert_eq!(b.len(), BUILD_DESC_BYTES);
        b
    }

    fn element_bytes(desc: &[u8], postbuilds: u32, postbuild_descs: u64) -> Vec<u8> {
        let mut b = desc.to_vec();
        b.extend(u64::from(postbuilds).to_le_bytes());
        b.extend(postbuild_descs.to_le_bytes());
        b.extend([0u8; 16]);
        assert_eq!(b.len(), ELEMENT_BYTES);
        b
    }

    #[test]
    fn a_batched_element_holds_its_postbuild_descs() {
        let desc = desc_bytes(0xd_6000_8700, 0xa, 1, 0xd_1000_6ed0);
        let e = element_bytes(&desc, 1, 0x5f_f000_5d50);
        let got = Element::parse(&e).unwrap();
        assert_eq!(
            (got.desc.dest, got.postbuilds, got.postbuild_descs),
            (0xd_6000_8700, 1, 0x5f_f000_5d50)
        );
        assert!(got.desc.plausible());
        assert_eq!(got.desc.inputs, Inputs::parse(&desc[8..]).unwrap());
        assert_eq!(Element::parse(&e[..72]), None);
    }

}
