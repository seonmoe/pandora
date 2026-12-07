//! Sparse input bytes, indexed by the address the engine actually supplied.
//! The wire format carries no executable bytes or arbitrary patch instructions.

use anyhow::{Context, Result, ensure};
use std::collections::BTreeMap;
use std::io::{Cursor, Read, Write};
use std::path::Path;
use victory_loader::LoadedImage;
use windows_sys::Win32::System::Diagnostics::Debug::ReadProcessMemory;
use windows_sys::Win32::System::Memory::{PAGE_READWRITE, VirtualProtect};
use windows_sys::Win32::System::Threading::GetCurrentProcess;

const MAGIC: &[u8; 8] = b"PDBENCH1";
const WITNESS_MAGIC: &[u8; 8] = b"PDBENCH2";
const MAX_FILE: usize = 8 * 1024 * 1024;
const MAX_SPANS: usize = 8192;
const MIN_ADDRESS: u64 = 0x10000;
const ALIGN: usize = 4096;

pub struct Snapshot {
    pub entry: u32,
    pub args: [u64; 4],
    pub image: u64,
    pub witness: Vec<u8>,
    spans: BTreeMap<u64, Vec<u8>>,
    live: bool,
    size: usize,
}

fn end(address: u64, len: usize) -> Result<u64> {
    ensure!(address >= MIN_ADDRESS && len != 0 && len <= MAX_FILE, "invalid span {address:#x}+{len:#x}");
    address.checked_add(len as u64).context("span address overflow")
}

pub fn read_local(address: u64, len: usize) -> Result<Vec<u8>> {
    end(address, len)?;
    let mut bytes = vec![0; len];
    let mut read = 0;
    // SAFETY: the destination is a writable vector of len bytes. The OS
    // checks the source, including inaccessible or concurrently unmapped pages.
    let ok = unsafe {
        ReadProcessMemory(GetCurrentProcess(), address as _, bytes.as_mut_ptr().cast(), len, &mut read)
    };
    ensure!(ok != 0 && read == len, "cannot read engine span {address:#x}+{len:#x}");
    Ok(bytes)
}

impl Snapshot {
    pub fn live(entry: u32, args: [u64; 4], image: u64) -> Self {
        Self { entry, args, image, witness: Vec::new(), live: true, spans: BTreeMap::new(), size: 0 }
    }

    pub fn global(&self, rva: u64) -> Result<u64> {
        self.image.checked_add(rva).context("global address overflow")
    }

    pub fn read(&mut self, address: u64, len: usize) -> Result<Vec<u8>> {
        let last = end(address, len)?;
        for (&start, bytes) in self.spans.range(..=address).rev() {
            if last <= start + bytes.len() as u64 {
                let offset = (address - start) as usize;
                return Ok(bytes[offset..offset + len].to_vec());
            }
        }
        ensure!(self.live, "missing captured span {address:#x}+{len:#x}");
        let bytes = read_local(address, len)?;
        self.insert(address, bytes.clone())?;
        Ok(bytes)
    }

    fn insert(&mut self, address: u64, bytes: Vec<u8>) -> Result<()> {
        end(address, bytes.len())?;
        let previous = self.spans.get(&address).map_or(0, Vec::len);
        ensure!(self.size - previous + bytes.len() <= MAX_FILE - 128 - 12 * MAX_SPANS, "capture byte limit exceeded");
        ensure!(previous != 0 || self.spans.len() < MAX_SPANS, "capture span limit exceeded");
        if let Some(old) = self.spans.get(&address) {
            ensure!(bytes.starts_with(old), "engine span changed during capture at {address:#x}");
        }
        self.size = self.size - previous + bytes.len();
        self.spans.insert(address, bytes);
        Ok(())
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        let length = self.size + 60 + self.spans.len() * 12 + self.witness.len();
        ensure!(length <= MAX_FILE, "snapshot plus witness exceeds the wire limit");
        let mut bytes = Vec::with_capacity(length);
        bytes.extend(if self.witness.is_empty() { MAGIC } else { WITNESS_MAGIC });
        bytes.extend(self.entry.to_le_bytes());
        bytes.extend(self.image.to_le_bytes());
        for arg in self.args {
            bytes.extend(arg.to_le_bytes());
        }
        bytes.extend((self.spans.len() as u32).to_le_bytes());
        for (&address, span) in &self.spans {
            bytes.extend(address.to_le_bytes());
            bytes.extend((span.len() as u32).to_le_bytes());
            bytes.extend(span);
        }
        if !self.witness.is_empty() {
            bytes.extend((self.witness.len() as u32).to_le_bytes());
            bytes.extend(&self.witness);
        }
        victory_core::ensure_outside_repo(path)?;
        let mut file = std::fs::File::create_new(path)?;
        file.write_all(&bytes)?;
        Ok(())
    }

    pub fn open(path: &Path) -> Result<Self> {
        let mut bytes = Vec::new();
        std::fs::File::open(path)?.take((MAX_FILE + 1) as u64).read_to_end(&mut bytes)?;
        ensure!(bytes.len() <= MAX_FILE, "snapshot exceeds the wire limit");
        Self::decode(&bytes)
    }

    fn decode(bytes: &[u8]) -> Result<Self> {
        fn take<const N: usize>(source: &mut Cursor<&[u8]>) -> Result<[u8; N]> {
            let mut out = [0; N];
            source.read_exact(&mut out).context("incomplete snapshot header or span")?;
            Ok(out)
        }
        let mut source = Cursor::new(bytes);
        let magic = take::<8>(&mut source)?;
        ensure!(magic == *MAGIC || magic == *WITNESS_MAGIC, "invalid snapshot format");
        let entry = u32::from_le_bytes(take(&mut source)?);
        let image = u64::from_le_bytes(take(&mut source)?);
        let mut args = [0; 4];
        for arg in &mut args {
            *arg = u64::from_le_bytes(take(&mut source)?);
        }
        let count = u32::from_le_bytes(take(&mut source)?) as usize;
        ensure!(count <= MAX_SPANS, "snapshot has too many spans");
        let mut snapshot = Self { live: false, ..Self::live(entry, args, image) };
        let mut previous = 0;
        for _ in 0..count {
            let address = u64::from_le_bytes(take(&mut source)?);
            let len = u32::from_le_bytes(take(&mut source)?) as usize;
            let start = source.position() as usize;
            ensure!(address > previous && len <= bytes.len() - start, "invalid snapshot span order or length");
            snapshot.insert(address, bytes[start..start + len].to_vec())?;
            source.set_position((start + len) as u64);
            previous = address;
        }
        if magic == *WITNESS_MAGIC {
            let len = u32::from_le_bytes(take(&mut source)?) as usize;
            let start = source.position() as usize;
            ensure!(len != 0 && len == bytes.len() - start, "invalid snapshot witness length");
            snapshot.witness.extend(&bytes[start..]);
        } else {
            ensure!(source.position() as usize == bytes.len(), "trailing snapshot bytes");
        }
        Ok(snapshot)
    }
}

struct Region {
    address: u64,
    bytes: Box<[u8]>,
    padding: usize,
}

pub struct Frame(Vec<Region>);

impl Frame {
    pub fn restore(snapshot: &Snapshot) -> Result<Self> {
        let mut merged: Vec<(u64, Vec<u8>)> = Vec::new();
        for (&address, bytes) in &snapshot.spans {
            if let Some((start, prior)) = merged.last_mut()
                && address <= *start + prior.len() as u64
            {
                let offset = (address - *start) as usize;
                let overlap = (prior.len() - offset).min(bytes.len());
                ensure!(prior[offset..offset + overlap] == bytes[..overlap], "inconsistent overlapping span at {address:#x}");
                prior.extend(&bytes[overlap..]);
                continue;
            }
            merged.push((address, bytes.clone()));
        }
        let regions = merged.into_iter().map(|(address, bytes)| {
            let mut storage = vec![0; ALIGN + bytes.len()].into_boxed_slice();
            let padding = (address as usize).wrapping_sub(storage.as_ptr() as usize) & (ALIGN - 1);
            storage[padding..padding + bytes.len()].copy_from_slice(&bytes);
            // Trim the logical range by retaining its actual length separately
            // from the leading alignment padding.
            Region { address, bytes: storage, padding }
        }).collect();
        Ok(Self(regions))
    }

    fn locate(&self, address: u64, bytes: usize) -> Result<(usize, usize)> {
        let last = end(address, bytes)?;
        let index = self.0.partition_point(|region| region.address <= address)
            .checked_sub(1).context("address before all restored spans")?;
        let region = &self.0[index];
        let len = region.bytes.len() - ALIGN;
        ensure!(last <= region.address + len as u64, "address outside restored span {address:#x}+{bytes:#x}");
        Ok((index, region.padding + (address - region.address) as usize))
    }

    pub fn address(&mut self, address: u64, bytes: usize) -> Result<u64> {
        let (index, offset) = self.locate(address, bytes)?;
        Ok(self.0[index].bytes.as_mut_ptr().wrapping_add(offset) as u64)
    }

    pub fn read(&self, address: u64, bytes: usize) -> Result<&[u8]> {
        let (index, offset) = self.locate(address, bytes)?;
        Ok(&self.0[index].bytes[offset..offset + bytes])
    }

    pub fn write(&mut self, address: u64, bytes: &[u8]) -> Result<()> {
        let (index, offset) = self.locate(address, bytes.len())?;
        self.0[index].bytes[offset..offset + bytes.len()].copy_from_slice(bytes);
        Ok(())
    }
}

pub fn set_global(image: &LoadedImage, rva: u64, bytes: &[u8]) -> Result<()> {
    let last = rva.checked_add(bytes.len() as u64).context("global address overflow")?;
    ensure!(last <= u64::from(image.info().size_of_image), "global not in the mapped image");
    let ptr = (image.base() + rva as usize) as *mut u8;
    let mut previous = 0;
    // SAFETY: the complete range is in the quiescent mapped image. Callers
    // specify the exact audited data locations with uniform protection.
    let ok = unsafe { VirtualProtect(ptr.cast(), bytes.len(), PAGE_READWRITE, &mut previous) };
    ensure!(ok != 0, "could not make replay global {rva:#x} writable");
    // SAFETY: protection was changed successfully, and source and image are disjoint.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), ptr, bytes.len()) };
    // SAFETY: this restores the protection returned for the same range.
    let ok = unsafe { VirtualProtect(ptr.cast(), bytes.len(), previous, &mut previous) };
    ensure!(ok != 0, "could not restore protection of replay global {rva:#x}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bench_relocates_overlapping_inputs_as_one_allocation() {
        let mut snapshot = Snapshot::live(1, [0; 4], 0);
        snapshot.insert(0x12345, vec![1, 2, 3]).unwrap();
        snapshot.insert(0x12347, vec![3, 4, 5]).unwrap();
        let mut frame = Frame::restore(&snapshot).unwrap();
        assert_eq!(frame.address(0x12347, 2).unwrap() & 0xFFF, 0x347);
        frame.write(0x12347, &[10, 11]).unwrap();
        assert_eq!(frame.read(0x12345, 5).unwrap(), [1, 2, 10, 11, 5]);
        assert!(frame.read(0x12345, 6).is_err());
    }

    #[test]
    fn bench_rejects_torn_aliases() {
        let mut snapshot = Snapshot::live(1, [0; 4], 0);
        snapshot.insert(0x12345, vec![1, 2, 3]).unwrap();
        snapshot.insert(0x12347, vec![4, 4, 5]).unwrap();
        assert!(Frame::restore(&snapshot).is_err());
    }

    #[test]
    fn bench_wire_round_trip_preserves_bytes_and_checks_record_end() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("input.bench");
        let mut snapshot = Snapshot::live(42, [12, 34, 56, 78], 0x10000);
        snapshot.insert(0x12345, vec![1, 2, 3]).unwrap();
        snapshot.save(&path).unwrap();
        let mut decoded = Snapshot::open(&path).unwrap();
        assert_eq!(decoded.args, snapshot.args);
        assert_eq!(decoded.read(0x12346, 2).unwrap(), [2, 3]);
        assert!(decoded.read(0x12346, 3).is_err());
        let mut bytes = std::fs::read(path).unwrap();
        assert!(Snapshot::decode(&bytes[..bytes.len() - 1]).is_err());
        bytes.push(0);
        assert!(Snapshot::decode(&bytes).is_err());
    }
}
