//! Stable FNV-1a fingerprints for names read from a title's own files.
//! A build manifest may record a length and fingerprint in place of a name.

pub const fn hash(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64;
    let mut i = 0;
    while i < bytes.len() {
        hash = (hash ^ bytes[i] as u64).wrapping_mul(0x100_0000_01b3);
        i += 1;
    }
    hash
}

/// A case-sensitive name or prefix found in a file's metadata.
#[derive(Clone, Copy)]
pub struct Name {
    len: usize,
    first: u8,
    digest: u64,
}

impl Name {
    pub const fn new(len: usize, first: u8, digest: u64) -> Self {
        assert!(len != 0);
        Self { len, first, digest }
    }

    pub const fn from_bytes(bytes: &[u8]) -> Self {
        Self::new(bytes.len(), bytes[0], hash(bytes))
    }

    pub fn prefix_len(self) -> usize {
        self.len
    }

    pub fn is_prefix_of(self, bytes: &[u8]) -> bool {
        bytes.first() == Some(&self.first)
            && bytes.get(..self.len).is_some_and(|part| hash(part) == self.digest)
    }

    pub fn occurs_in(self, bytes: &[u8]) -> bool {
        bytes.windows(self.len).any(|window| self.is_prefix_of(window))
    }
}
