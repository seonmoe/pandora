//! The SDK consumes these identities from the engine's CPU packed-header
//! alias. Rehydrate at SDK RVA 0x14700 passes header +0x34 and +0x0C as the
//! leaf offset and total leaf count. Only the identity planes are needed
//! here. Original geometry still comes from the build's Inputs array.

use super::{Geometry, dword, qword, title_bytes};

const GROUP_BYTES: u32 = 1 << 17;
const GROUP_LEAVES: u32 = GROUP_BYTES / 64;
const IDENTITY_BYTES: usize = 11;

/// The bytes of a packed structure whose first two dwords these are: the
/// version (6) with the marks of a bottom level and of one that is packed,
/// and its size unpacked in 64-byte nodes.
fn packed_len(header: u64) -> Option<u64> {
    let (version, nodes) = (header as u32, header >> 32);
    let marks = version >> 16;
    // The header counts its nodes of 64 bytes without the last one: the
    // builder's own program of a structure's size stores one more.
    let len = (nodes + 1) * 64;
    (version & 0xFFFF == 6 && marks & 0x8100 == 0x8100 && nodes > 0 && len <= (64 << 20)).then_some(len)
}

#[derive(Debug, PartialEq, Eq)]
pub(in crate::dxr) struct StreamLeaf {
    pub geometry_and_flags: u32,
    pub primitives: [u32; 2],
    pub selectors: u32,
    pub offset: u32,
}

pub(in crate::dxr) struct StreamInput {
    pub leaves: Box<[StreamLeaf]>,
    pub transform_code: u32,
}

impl StreamInput {
    pub(in crate::dxr) fn has_geometry_transform(&self) -> bool {
        self.transform_code != 0x007f_7f7f
    }

    /// Keep each occurrence's metadata alongside its ordinal. Multiple
    /// streamed leaves can name the same authored primitive.
    pub(in crate::dxr) fn selections(&self, geometry_count: usize) -> Vec<Vec<[u32; 2]>> {
        let mut rows = vec![Vec::new(); geometry_count];
        for leaf in &self.leaves {
            let row = &mut rows[(leaf.geometry_and_flags >> 8) as usize];
            let flags = leaf.geometry_and_flags & 0xff;
            row.push([leaf.primitives[0], flags]);
            if leaf.primitives[1] != u32::MAX {
                row.push([leaf.primitives[1], flags]);
            }
        }
        for row in &mut rows {
            if row.is_empty() {
                row.push([u32::MAX, 0]);
            }
        }
        rows
    }

    pub(super) fn capture(at: u64, geometry: &[Geometry]) -> Option<Self> {
        let header = title_bytes(at, 64)?;
        let extent = packed_len(qword(&header, 0))?;
        Self::read(&header, extent, geometry, |offset, bytes| title_bytes(at.checked_add(offset.into())?, bytes))
    }

    fn read(header: &[u8], extent: u64, geometry: &[Geometry],
        mut source: impl FnMut(u32, usize) -> Option<Vec<u8>>,
    ) -> Option<Self> {
        let count = dword(header, 0x0c);
        let leaf_base = dword(header, 0x34);
        if !leaf_base.is_multiple_of(64) || leaf_base < 64
            || u64::from(leaf_base) + u64::from(count) * 64 > extent
        {
            return None;
        }
        let mut leaves = Vec::with_capacity(count as usize);
        for group in 0..count.div_ceil(GROUP_LEAVES) {
            let offset = leaf_base.checked_add(group.checked_mul(GROUP_BYTES)?)?;
            let n = (count - group * GROUP_LEAVES).min(GROUP_LEAVES) as usize;
            let data = source(offset, n * IDENTITY_BYTES)?;
            let u24 = |at: usize| u32::from_le_bytes([data[at], data[at + 1], data[at + 2], 0]);
            for i in 0..n {
                let index = u24(3 * i);
                let flags = u32::from(data[3 * n + i]);
                let a = u24(4 * n + 3 * i);
                let b = u24(7 * n + 3 * i);
                let b = if b == 0xff_ffff { u32::MAX } else { b };
                let Geometry::Triangles { indices, vertices, index_buffer, .. } = *geometry.get(index as usize)? else {
                    return None;
                };
                let prims = if index_buffer == 0 { vertices } else { indices } / 3;
                if a >= prims || b != u32::MAX && b >= prims {
                    return None;
                }
                let packed = u32::from(data[10 * n + i]);
                leaves.push(StreamLeaf {
                    geometry_and_flags: index << 8 | flags,
                    primitives: [a, b],
                    selectors: (packed & 15) | ((packed & 0xf0) << 4),
                    offset: offset + i as u32 * 64,
                });
            }
        }
        Some(Self { leaves: leaves.into_boxed_slice(), transform_code: dword(header, 0x3c) })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn original_stream_preserves_leaf_occurrences_and_primitive_selectors() {
        let mut header = [0; 64];
        header[0x0c..0x10].copy_from_slice(&2u32.to_le_bytes());
        header[0x34..0x38].copy_from_slice(&128u32.to_le_bytes());
        let triangles = |indices| Geometry::Triangles { flags: 1, transform: 0, index_format: 57,
            vertex_format: 6, indices, vertices: 15, index_buffer: 16, vertex_buffer: 64, vertex_stride: 12 };
        let data = [1, 0, 0, 0, 0, 0, 0x80, 0x10, 4, 0, 0, 2, 0, 0, 1, 0, 0, 255, 255, 255, 0x32, 0x01];
        let got = StreamInput::read(&header, 256, &[triangles(9), triangles(15)], |offset, bytes| {
            assert_eq!((offset, bytes), (128, 22));
            Some(data.to_vec())
        }).unwrap();
        assert_eq!(&*got.leaves, &[
            StreamLeaf { geometry_and_flags: 0x180, primitives: [4, 1], selectors: 0x302, offset: 128 },
            StreamLeaf { geometry_and_flags: 0x10, primitives: [2, u32::MAX], selectors: 1, offset: 192 },
        ]);
        assert_eq!(got.selections(3), [vec![[2, 0x10]], vec![[4, 0x80], [1, 0x80]], vec![[u32::MAX, 0]]]);
        assert!(StreamInput::read(&header, 255, &[triangles(9), triangles(15)], |_, _| unreachable!()).is_none());
        assert!(StreamInput::read(&header, 256, &[triangles(9), triangles(12)], |_, _| Some(data.to_vec())).is_none());
    }
}
