//! The recorder's resource state enum and its mapping tables.
//!
//! Like the reference PC backend (a 5-bit resource state mapped through three tables to pipeline stage,
//! access and image layout), a [`ResState`] is a small code mapped through tables: the legacy
//! D3D12 state the recorder's barriers use today, and the enhanced-barrier sync / access /
//! layout triple for hosts that take enhanced barriers. The engine adaptor maps the console's
//! own state words to these codes; everything below speaks `ResState` or D3D12 states.

use windows::Win32::Graphics::Direct3D12::*;

/// A resource state code (fits in 5 bits).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
#[repr(u8)]
pub enum ResState {
    Common = 0,
    VertexBuffer = 1,
    ConstantBuffer = 2,
    IndexBuffer = 3,
    RenderTarget = 4,
    UnorderedAccess = 5,
    DepthWrite = 6,
    DepthRead = 7,
    /// Read by non-pixel shader stages (compute, vertex, mesh, ...).
    ShaderReadNonPixel = 8,
    /// Read by pixel shaders.
    ShaderReadPixel = 9,
    /// Read by any shader stage.
    ShaderRead = 10,
    IndirectArgument = 11,
    CopyDest = 12,
    CopySource = 13,
    ResolveDest = 14,
    ResolveSource = 15,
    Present = 16,
    ShadingRateSource = 17,
    /// The upload-heap state (every read).
    GenericRead = 18,
    Predication = 19,
    AccelerationStructure = 20,
}

/// Number of codes the tables have rows for (5 bits).
pub const STATE_CODES: usize = 32;

const ALL_CODES: [ResState; 21] = [
    ResState::Common,
    ResState::VertexBuffer,
    ResState::ConstantBuffer,
    ResState::IndexBuffer,
    ResState::RenderTarget,
    ResState::UnorderedAccess,
    ResState::DepthWrite,
    ResState::DepthRead,
    ResState::ShaderReadNonPixel,
    ResState::ShaderReadPixel,
    ResState::ShaderRead,
    ResState::IndirectArgument,
    ResState::CopyDest,
    ResState::CopySource,
    ResState::ResolveDest,
    ResState::ResolveSource,
    ResState::Present,
    ResState::ShadingRateSource,
    ResState::GenericRead,
    ResState::Predication,
    ResState::AccelerationStructure,
];

/// Table 1: the legacy D3D12 state of each code (unused codes: COMMON).
static LEGACY: [D3D12_RESOURCE_STATES; STATE_CODES] = {
    let mut t = [D3D12_RESOURCE_STATE_COMMON; STATE_CODES];
    t[ResState::VertexBuffer as usize] = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    t[ResState::ConstantBuffer as usize] = D3D12_RESOURCE_STATE_VERTEX_AND_CONSTANT_BUFFER;
    t[ResState::IndexBuffer as usize] = D3D12_RESOURCE_STATE_INDEX_BUFFER;
    t[ResState::RenderTarget as usize] = D3D12_RESOURCE_STATE_RENDER_TARGET;
    t[ResState::UnorderedAccess as usize] = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    t[ResState::DepthWrite as usize] = D3D12_RESOURCE_STATE_DEPTH_WRITE;
    t[ResState::DepthRead as usize] = D3D12_RESOURCE_STATE_DEPTH_READ;
    t[ResState::ShaderReadNonPixel as usize] = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    t[ResState::ShaderReadPixel as usize] = D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE;
    t[ResState::ShaderRead as usize] =
        D3D12_RESOURCE_STATES(D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE.0 | D3D12_RESOURCE_STATE_PIXEL_SHADER_RESOURCE.0);
    t[ResState::IndirectArgument as usize] = D3D12_RESOURCE_STATE_INDIRECT_ARGUMENT;
    t[ResState::CopyDest as usize] = D3D12_RESOURCE_STATE_COPY_DEST;
    t[ResState::CopySource as usize] = D3D12_RESOURCE_STATE_COPY_SOURCE;
    t[ResState::ResolveDest as usize] = D3D12_RESOURCE_STATE_RESOLVE_DEST;
    t[ResState::ResolveSource as usize] = D3D12_RESOURCE_STATE_RESOLVE_SOURCE;
    t[ResState::Present as usize] = D3D12_RESOURCE_STATE_PRESENT;
    t[ResState::ShadingRateSource as usize] = D3D12_RESOURCE_STATE_SHADING_RATE_SOURCE;
    t[ResState::GenericRead as usize] = D3D12_RESOURCE_STATE_GENERIC_READ;
    t[ResState::Predication as usize] = D3D12_RESOURCE_STATE_PREDICATION;
    t[ResState::AccelerationStructure as usize] = D3D12_RESOURCE_STATE_RAYTRACING_ACCELERATION_STRUCTURE;
    t
};

/// Table 2: the enhanced-barrier sync scope (the pipeline stages) of each code.
static SYNC: [D3D12_BARRIER_SYNC; STATE_CODES] = {
    let mut t = [D3D12_BARRIER_SYNC_ALL; STATE_CODES];
    t[ResState::VertexBuffer as usize] = D3D12_BARRIER_SYNC_VERTEX_SHADING;
    t[ResState::ConstantBuffer as usize] = D3D12_BARRIER_SYNC_ALL_SHADING;
    t[ResState::IndexBuffer as usize] = D3D12_BARRIER_SYNC_INDEX_INPUT;
    t[ResState::RenderTarget as usize] = D3D12_BARRIER_SYNC_RENDER_TARGET;
    t[ResState::UnorderedAccess as usize] = D3D12_BARRIER_SYNC_ALL_SHADING;
    t[ResState::DepthWrite as usize] = D3D12_BARRIER_SYNC_DEPTH_STENCIL;
    t[ResState::DepthRead as usize] = D3D12_BARRIER_SYNC_DEPTH_STENCIL;
    t[ResState::ShaderReadNonPixel as usize] = D3D12_BARRIER_SYNC_NON_PIXEL_SHADING;
    t[ResState::ShaderReadPixel as usize] = D3D12_BARRIER_SYNC_PIXEL_SHADING;
    t[ResState::ShaderRead as usize] = D3D12_BARRIER_SYNC_ALL_SHADING;
    t[ResState::IndirectArgument as usize] = D3D12_BARRIER_SYNC_EXECUTE_INDIRECT;
    t[ResState::CopyDest as usize] = D3D12_BARRIER_SYNC_COPY;
    t[ResState::CopySource as usize] = D3D12_BARRIER_SYNC_COPY;
    t[ResState::ResolveDest as usize] = D3D12_BARRIER_SYNC_RESOLVE;
    t[ResState::ResolveSource as usize] = D3D12_BARRIER_SYNC_RESOLVE;
    t[ResState::ShadingRateSource as usize] = D3D12_BARRIER_SYNC_PIXEL_SHADING;
    t[ResState::Predication as usize] = D3D12_BARRIER_SYNC_PREDICATION;
    t[ResState::AccelerationStructure as usize] = D3D12_BARRIER_SYNC_RAYTRACING;
    t
};

/// Table 3: the enhanced-barrier access of each code.
static ACCESS: [D3D12_BARRIER_ACCESS; STATE_CODES] = {
    let mut t = [D3D12_BARRIER_ACCESS_COMMON; STATE_CODES];
    t[ResState::VertexBuffer as usize] = D3D12_BARRIER_ACCESS_VERTEX_BUFFER;
    t[ResState::ConstantBuffer as usize] = D3D12_BARRIER_ACCESS_CONSTANT_BUFFER;
    t[ResState::IndexBuffer as usize] = D3D12_BARRIER_ACCESS_INDEX_BUFFER;
    t[ResState::RenderTarget as usize] = D3D12_BARRIER_ACCESS_RENDER_TARGET;
    t[ResState::UnorderedAccess as usize] = D3D12_BARRIER_ACCESS_UNORDERED_ACCESS;
    t[ResState::DepthWrite as usize] = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE;
    t[ResState::DepthRead as usize] = D3D12_BARRIER_ACCESS_DEPTH_STENCIL_READ;
    t[ResState::ShaderReadNonPixel as usize] = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    t[ResState::ShaderReadPixel as usize] = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    t[ResState::ShaderRead as usize] = D3D12_BARRIER_ACCESS_SHADER_RESOURCE;
    t[ResState::IndirectArgument as usize] = D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT;
    t[ResState::CopyDest as usize] = D3D12_BARRIER_ACCESS_COPY_DEST;
    t[ResState::CopySource as usize] = D3D12_BARRIER_ACCESS_COPY_SOURCE;
    t[ResState::ResolveDest as usize] = D3D12_BARRIER_ACCESS_RESOLVE_DEST;
    t[ResState::ResolveSource as usize] = D3D12_BARRIER_ACCESS_RESOLVE_SOURCE;
    t[ResState::ShadingRateSource as usize] = D3D12_BARRIER_ACCESS_SHADING_RATE_SOURCE;
    t[ResState::GenericRead as usize] = D3D12_BARRIER_ACCESS(
        D3D12_BARRIER_ACCESS_VERTEX_BUFFER.0
            | D3D12_BARRIER_ACCESS_CONSTANT_BUFFER.0
            | D3D12_BARRIER_ACCESS_INDEX_BUFFER.0
            | D3D12_BARRIER_ACCESS_SHADER_RESOURCE.0
            | D3D12_BARRIER_ACCESS_INDIRECT_ARGUMENT.0
            | D3D12_BARRIER_ACCESS_COPY_SOURCE.0,
    );
    t[ResState::Predication as usize] = D3D12_BARRIER_ACCESS_PREDICATION;
    t[ResState::AccelerationStructure as usize] = D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_READ;
    t
};

/// Table 4: the texture layout of each code (buffers have none: UNDEFINED).
static LAYOUT: [D3D12_BARRIER_LAYOUT; STATE_CODES] = {
    let mut t = [D3D12_BARRIER_LAYOUT_COMMON; STATE_CODES];
    t[ResState::VertexBuffer as usize] = D3D12_BARRIER_LAYOUT_UNDEFINED;
    t[ResState::ConstantBuffer as usize] = D3D12_BARRIER_LAYOUT_UNDEFINED;
    t[ResState::IndexBuffer as usize] = D3D12_BARRIER_LAYOUT_UNDEFINED;
    t[ResState::RenderTarget as usize] = D3D12_BARRIER_LAYOUT_RENDER_TARGET;
    t[ResState::UnorderedAccess as usize] = D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS;
    t[ResState::DepthWrite as usize] = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_WRITE;
    t[ResState::DepthRead as usize] = D3D12_BARRIER_LAYOUT_DEPTH_STENCIL_READ;
    t[ResState::ShaderReadNonPixel as usize] = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    t[ResState::ShaderReadPixel as usize] = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    t[ResState::ShaderRead as usize] = D3D12_BARRIER_LAYOUT_SHADER_RESOURCE;
    t[ResState::IndirectArgument as usize] = D3D12_BARRIER_LAYOUT_UNDEFINED;
    t[ResState::CopyDest as usize] = D3D12_BARRIER_LAYOUT_COPY_DEST;
    t[ResState::CopySource as usize] = D3D12_BARRIER_LAYOUT_COPY_SOURCE;
    t[ResState::ResolveDest as usize] = D3D12_BARRIER_LAYOUT_RESOLVE_DEST;
    t[ResState::ResolveSource as usize] = D3D12_BARRIER_LAYOUT_RESOLVE_SOURCE;
    t[ResState::Present as usize] = D3D12_BARRIER_LAYOUT_PRESENT;
    t[ResState::ShadingRateSource as usize] = D3D12_BARRIER_LAYOUT_SHADING_RATE_SOURCE;
    t[ResState::GenericRead as usize] = D3D12_BARRIER_LAYOUT_GENERIC_READ;
    t[ResState::Predication as usize] = D3D12_BARRIER_LAYOUT_UNDEFINED;
    t[ResState::AccelerationStructure as usize] = D3D12_BARRIER_LAYOUT_UNDEFINED;
    t
};

const WRITE_ACCESS: i32 = D3D12_BARRIER_ACCESS_RENDER_TARGET.0
    | D3D12_BARRIER_ACCESS_UNORDERED_ACCESS.0
    | D3D12_BARRIER_ACCESS_DEPTH_STENCIL_WRITE.0
    | D3D12_BARRIER_ACCESS_COPY_DEST.0
    | D3D12_BARRIER_ACCESS_RESOLVE_DEST.0
    | D3D12_BARRIER_ACCESS_RAYTRACING_ACCELERATION_STRUCTURE_WRITE.0
    | D3D12_BARRIER_ACCESS_STREAM_OUTPUT.0;

impl ResState {
    /// The code of a 5-bit value (`None` for unused codes).
    pub fn from_bits(bits: u8) -> Option<Self> {
        ALL_CODES.get(usize::from(bits & 0x1F)).copied()
    }

    pub fn bits(self) -> u8 {
        self as u8
    }

    /// The legacy D3D12 state (table 1).
    pub fn legacy(self) -> D3D12_RESOURCE_STATES {
        LEGACY[self as usize]
    }

    /// Enhanced-barrier sync scope (table 2).
    pub fn sync(self) -> D3D12_BARRIER_SYNC {
        SYNC[self as usize]
    }

    /// Enhanced-barrier access (table 3).
    pub fn access(self) -> D3D12_BARRIER_ACCESS {
        ACCESS[self as usize]
    }

    /// Enhanced-barrier texture layout (table 4).
    pub fn layout(self) -> D3D12_BARRIER_LAYOUT {
        LAYOUT[self as usize]
    }

    /// Whether the state writes the resource.
    pub fn writes(self) -> bool {
        self.access().0 & WRITE_ACCESS != 0
    }

    /// Every code (tests, diagnostics).
    pub fn all() -> &'static [ResState] {
        &ALL_CODES
    }
}

impl From<ResState> for D3D12_RESOURCE_STATES {
    fn from(s: ResState) -> Self {
        s.legacy()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn state_tables_agree_with_each_other() {
        for (i, &s) in ResState::all().iter().enumerate() {
            assert_eq!(s as usize, i, "codes are dense");
            assert_eq!(ResState::from_bits(s.bits()), Some(s));
            // COMMON/PRESENT and the acceleration-structure state are neither: they never combine.
            if !matches!(s, ResState::Common | ResState::Present | ResState::AccelerationStructure) {
                assert_eq!(super::super::is_read(s.legacy()), !s.writes(), "{s:?}");
            }
        }
        assert_eq!(ResState::from_bits(21), None);
        assert_eq!(ResState::from_bits(0x20 | 4), Some(ResState::RenderTarget), "five bits");
        assert_eq!(D3D12_RESOURCE_STATES::from(ResState::ShaderRead).0, 0xC0);
        assert_eq!(ResState::UnorderedAccess.layout(), D3D12_BARRIER_LAYOUT_UNORDERED_ACCESS);
        assert_eq!(ResState::IndirectArgument.sync(), D3D12_BARRIER_SYNC_EXECUTE_INDIRECT);
    }
}
