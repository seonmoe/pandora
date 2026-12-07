//! The 16-byte meta record of a native slot (side table `t248,space1`) and the host view that
//! carries a title buffer view whose start the host cannot express exactly.
//!
//! Record N (byte `16 * N`) is four little-endian dwords, matching the translator's
//! `record_word` (`lower.rs`, native ABI): byte bias from the host view's first byte to the title
//! view's (the feedback index for a texture), title address low dword, last logical byte (length - 1; `u32::MAX` for anything that
//! is not a buffer view: no bound), and the stride in bits 0..15 with title address bits 32..45
//! in bits 16..29. Shader accesses add the bias, read zero past `last`, and report `last + 1`
//! as the size.

use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;

/// In a stride word (`t255`/`t252`): the bits of the stride.
pub const VIEW_STRIDE_BITS: u32 = (1 << 30) - 1;
/// In a stride word: a typed view of an integer format (16-bit accesses pass bits).
pub const VIEW_INTEGER: u32 = 1 << 31;
/// With [`VIEW_INTEGER`]: a signed format.
pub const VIEW_SIGNED: u32 = 1 << 30;

/// Raw buffer views must start on 16 bytes (`D3D12_RAW_UAV_SRV_BYTE_ALIGNMENT`).
const RAW_ALIGN: u64 = 16;
/// Constant buffer views start on 256 bytes and cover a multiple of 256 up to 64 KiB.
const CBV_ALIGN: u64 = 256;
const CBV_MAX: u64 = 65536;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct MetaRecord {
    pub bias: u32,
    pub address_low: u32,
    pub last: u32,
    pub stride_high: u32,
}

impl Default for MetaRecord {
    fn default() -> Self {
        Self::NONE
    }
}

impl MetaRecord {
    /// A slot that is no buffer view (textures, nulls): no bias, no bound.
    pub const NONE: Self = Self { bias: 0, address_low: 0, last: u32::MAX, stride_high: 0 };
    /// An empty slot selects a typed null using the shader's resource kind.
    pub const UNBOUND: Self = Self { stride_high: victory_shader::emit::NATIVE_UNBOUND, ..Self::NONE };

    /// A buffer view of `bytes` logical bytes at title address `address`, `bias` bytes into its
    /// host view, `stride` bytes per element.
    pub fn buffer(address: u64, bytes: u64, bias: u32, stride: u32) -> Self {
        Self {
            bias,
            address_low: address as u32,
            last: bytes.saturating_sub(1).min(u64::from(u32::MAX - 1)) as u32,
            stride_high: (stride & 0xFFFF) | ((((address >> 32) & 0x3FFF) as u32) << 16),
        }
    }

    pub fn words(&self) -> [u32; 4] {
        [self.bias, self.address_low, self.last, self.stride_high]
    }

    pub fn stride(&self) -> u32 {
        self.stride_high & 0xFFFF
    }

    pub fn address(&self) -> u64 {
        u64::from(self.address_low) | (u64::from((self.stride_high >> 16) & 0x3FFF) << 32)
    }
}

/// The `t255`/`t252` word of a buffer view: bytes per element and integer-format bits.
pub fn stride_word(stride: u32, integer: bool, signed: bool) -> u32 {
    (stride & VIEW_STRIDE_BITS) | if integer { VIEW_INTEGER } else { 0 } | if integer && signed { VIEW_SIGNED } else { 0 }
}

/// How the title's buffer view is read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BufferKind {
    /// Byte address view.
    Raw,
    /// Structured view: a raw host view (the shader knows its stride and adds the bias).
    Structured,
    /// Typed view with `element` bytes per element of `format`.
    Typed { format: DXGI_FORMAT, element: u32, integer: bool, signed: bool },
    /// Constant buffer view.
    Constant,
}

/// A title buffer view on a host backing.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BufferWindow {
    /// Byte offset of the title view's first byte in the backing.
    pub offset: u64,
    /// Logical bytes of the title view.
    pub bytes: u64,
    /// Bytes of the backing resource.
    pub backing_bytes: u64,
    /// Title GPU address of the view (address-as-data lookups, meta record).
    pub address: u64,
    /// The title record's stride (structured views; typed views use their element size).
    pub stride: u32,
    pub kind: BufferKind,
}

/// The host view chosen for a [`BufferWindow`].
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct HostWindow {
    /// Byte offset of the host view's first byte in the backing.
    pub start: u64,
    /// `FirstElement` of the view (in `unit` bytes; constant views: 0).
    pub first: u64,
    /// `NumElements` (constant views: `SizeInBytes`).
    pub count: u32,
    pub unit: u32,
    /// Bytes from the host view's first byte to the title view's.
    pub bias: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WindowError {
    /// Zero bytes: the slot gets a typed null instead.
    Empty,
    /// The view starts at or past the end of its backing.
    OutOfBacking,
    /// A typed view's start does not meet the format's channel alignment.
    TypedUnaligned { offset: u64, element: u32 },
    BadElement,
}

/// The host view and meta record for `w`. The logical span is clamped to the backing; the host
/// view covers the span from its aligned start (raw/structured: 16 bytes, constant: 256 bytes)
/// rounded up to whole dwords, so multi-dword loads at the end stay inside the view.
pub fn host_window(w: &BufferWindow) -> Result<(HostWindow, MetaRecord), WindowError> {
    if w.bytes == 0 {
        return Err(WindowError::Empty);
    }
    if w.offset >= w.backing_bytes {
        return Err(WindowError::OutOfBacking);
    }
    let bytes = w.bytes.min(w.backing_bytes - w.offset);
    let (host, stride) = match w.kind {
        BufferKind::Raw | BufferKind::Structured => {
            let start = w.offset & !(RAW_ALIGN - 1);
            let end = (w.offset + bytes).next_multiple_of(4).min(w.backing_bytes & !3);
            let count = ((end - start) / 4) as u32;
            (HostWindow { start, first: start / 4, count, unit: 4, bias: (w.offset - start) as u32 }, w.stride)
        }
        BufferKind::Typed { element, .. } => {
            if element == 0 {
                return Err(WindowError::BadElement);
            }
            let e = u64::from(element);
            if !w.offset.is_multiple_of(1 << e.trailing_zeros()) {
                return Err(WindowError::TypedUnaligned { offset: w.offset, element });
            }
            let count = bytes.div_ceil(e).min((w.backing_bytes - w.offset) / e) as u32;
            if count == 0 {
                return Err(WindowError::Empty);
            }
            (HostWindow { start: w.offset, first: w.offset / e, count, unit: element, bias: 0 }, element)
        }
        BufferKind::Constant => {
            let start = w.offset & !(CBV_ALIGN - 1);
            let bias = w.offset - start;
            let room = (w.backing_bytes - start) & !(CBV_ALIGN - 1);
            let size = (bias + bytes).next_multiple_of(CBV_ALIGN).min(CBV_MAX).min(room);
            if size == 0 {
                return Err(WindowError::OutOfBacking);
            }
            (HostWindow { start, first: 0, count: size as u32, unit: 1, bias: bias as u32 }, w.stride)
        }
    };
    Ok((host, MetaRecord::buffer(w.address, bytes, host.bias, stride)))
}
