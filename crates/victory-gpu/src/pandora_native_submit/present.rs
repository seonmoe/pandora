//! Frame pacing (the title's limiter) and the display: present tickets complete when the DIRECT
//! queue passes the fence value signalled after the present.

use crate::pandora_native_rec::{ResourceId, TrackedResource};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::*;
use windows::core::Interface;

/// Present tickets as the title sees them: frame numbers start at 1 and complete in order.
pub struct Pacing {
    latency: u64,
    /// (highest frame whose present was submitted, highest frame whose present completed).
    state: Mutex<(u64, u64)>,
    cv: Condvar,
    blocked: AtomicU64,
}

impl Pacing {
    /// `latency` finished frames may be queued (the console's limiter: 1).
    pub fn new(latency: u64) -> Arc<Self> {
        Arc::new(Self { latency: latency.max(1), state: Mutex::new((0, 0)), cv: Condvar::new(), blocked: AtomicU64::new(0) })
    }

    pub fn latency(&self) -> u64 {
        self.latency
    }

    /// The limiter: frame `frame` may start once present `frame - latency` completed. Returns
    /// whether it had to block, or `None` on timeout.
    pub fn wait_frame_start(&self, frame: u64, timeout: Duration) -> Option<bool> {
        let need = frame.saturating_sub(self.latency);
        let end = Instant::now() + timeout;
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if s.1 >= need {
            return Some(false);
        }
        self.blocked.fetch_add(1, Ordering::Relaxed);
        while s.1 < need {
            let left = end.checked_duration_since(Instant::now())?;
            s = self.cv.wait_timeout(s, left).unwrap_or_else(|e| e.into_inner()).0;
        }
        Some(true)
    }

    /// Highest frame whose present completed.
    pub fn done(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).1
    }

    /// Highest frame whose present was submitted.
    pub fn submitted(&self) -> u64 {
        self.state.lock().unwrap_or_else(|e| e.into_inner()).0
    }

    /// Limiter calls that blocked.
    pub fn blocked_waits(&self) -> u64 {
        self.blocked.load(Ordering::Relaxed)
    }

    pub(crate) fn submit(&self, frame: u64) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.0 = s.0.max(frame);
    }

    pub(crate) fn complete(&self, frame: u64) {
        let mut s = self.state.lock().unwrap_or_else(|e| e.into_inner());
        s.1 = s.1.max(frame);
        drop(s);
        self.cv.notify_all();
    }
}

/// The display the submit thread presents to.
pub trait Presenter: Send {
    fn buffers(&self) -> u32;
    fn size(&self) -> (u32, u32);
    /// The back buffer the next present shows.
    fn back_buffer(&self) -> Arc<TrackedResource>;
    /// Every back buffer (declared in PRESENT = COMMON by the owner).
    fn back_buffers(&self) -> Vec<Arc<TrackedResource>>;
    fn present(&mut self, sync_interval: u32) -> windows::core::Result<()>;
    /// Recreates the buffers at the new size. Every reference to the old back buffers must be
    /// gone (the owner drains and retires before calling it).
    fn resize(&mut self, width: u32, height: u32) -> windows::core::Result<()>;
}

fn back_buffer_resource(resource: ID3D12Resource) -> Arc<TrackedResource> {
    TrackedResource::texture(ResourceId::next(), 1, resource, 1, 1, 1, false)
}

fn still_referenced(buffers: &[Arc<TrackedResource>]) -> bool {
    buffers.iter().any(|b| Arc::strong_count(b) > 1)
}

fn in_use() -> windows::core::Error {
    windows::core::Error::new(windows::Win32::Foundation::E_ACCESSDENIED, "a back buffer is still referenced")
}

/// Back buffers that are plain textures (headless runs and tests): presenting rotates them.
pub struct OffscreenPresenter {
    device: ID3D12Device,
    format: DXGI_FORMAT,
    width: u32,
    height: u32,
    buffers: Vec<Arc<TrackedResource>>,
    index: usize,
    pub presents: u64,
}

impl OffscreenPresenter {
    pub fn new(device: &ID3D12Device, width: u32, height: u32, buffers: u32, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        let mut p = Self { device: device.clone(), format, width, height, buffers: Vec::new(), index: 0, presents: 0 };
        p.buffers = (0..buffers.max(2)).map(|_| p.make()).collect::<windows::core::Result<_>>()?;
        Ok(p)
    }

    fn make(&self) -> windows::core::Result<Arc<TrackedResource>> {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: u64::from(self.width),
            Height: self.height,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: self.format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_RENDER_TARGET,
            ..Default::default()
        };
        let mut out: Option<ID3D12Resource> = None;
        // SAFETY: plain committed texture creation (in COMMON = PRESENT).
        unsafe {
            self.device.CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() },
                D3D12_HEAP_FLAG_NONE,
                &desc,
                D3D12_RESOURCE_STATE_COMMON,
                None,
                &mut out,
            )?;
        }
        Ok(back_buffer_resource(out.ok_or_else(|| windows::core::Error::from(windows::Win32::Foundation::E_FAIL))?))
    }
}

impl Presenter for OffscreenPresenter {
    fn buffers(&self) -> u32 {
        self.buffers.len() as u32
    }

    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn back_buffer(&self) -> Arc<TrackedResource> {
        self.buffers[self.index].clone()
    }

    fn back_buffers(&self) -> Vec<Arc<TrackedResource>> {
        self.buffers.clone()
    }

    fn present(&mut self, _sync_interval: u32) -> windows::core::Result<()> {
        self.presents += 1;
        self.index = (self.index + 1) % self.buffers.len();
        Ok(())
    }

    fn resize(&mut self, width: u32, height: u32) -> windows::core::Result<()> {
        if still_referenced(&self.buffers) {
            return Err(in_use());
        }
        let n = self.buffers.len();
        self.buffers.clear();
        self.width = width;
        self.height = height;
        self.index = 0;
        self.buffers = (0..n).map(|_| self.make()).collect::<windows::core::Result<_>>()?;
        Ok(())
    }
}

/// A DXGI flip-model swap chain on the DIRECT host queue.
pub struct DxgiPresenter {
    swap_chain: IDXGISwapChain3,
    width: u32,
    height: u32,
    format: DXGI_FORMAT,
    count: u32,
    buffers: Vec<Arc<TrackedResource>>,
    pub presents: u64,
}

impl DxgiPresenter {
    fn desc(width: u32, height: u32, buffers: u32, format: DXGI_FORMAT) -> DXGI_SWAP_CHAIN_DESC1 {
        DXGI_SWAP_CHAIN_DESC1 {
            Width: width,
            Height: height,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            BufferUsage: DXGI_USAGE_RENDER_TARGET_OUTPUT,
            BufferCount: buffers,
            Scaling: DXGI_SCALING_STRETCH,
            SwapEffect: DXGI_SWAP_EFFECT_FLIP_DISCARD,
            AlphaMode: DXGI_ALPHA_MODE_IGNORE,
            ..Default::default()
        }
    }

    /// A swap chain without a window (DirectComposition target; headless tests).
    pub fn composition(queue: &ID3D12CommandQueue, width: u32, height: u32, buffers: u32, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        // SAFETY: plain DXGI object creation on our queue.
        let swap_chain = unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            factory.CreateSwapChainForComposition(queue, &Self::desc(width, height, buffers, format), None)?.cast::<IDXGISwapChain3>()?
        };
        Self::wrap(swap_chain, width, height, buffers, format)
    }

    /// A swap chain for a window.
    pub fn for_window(
        queue: &ID3D12CommandQueue,
        hwnd: windows::Win32::Foundation::HWND,
        width: u32,
        height: u32,
        buffers: u32,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<Self> {
        // SAFETY: plain DXGI object creation for a live window.
        let swap_chain = unsafe {
            let factory: IDXGIFactory2 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0))?;
            factory.CreateSwapChainForHwnd(queue, hwnd, &Self::desc(width, height, buffers, format), None, None)?.cast::<IDXGISwapChain3>()?
        };
        Self::wrap(swap_chain, width, height, buffers, format)
    }

    fn wrap(swap_chain: IDXGISwapChain3, width: u32, height: u32, count: u32, format: DXGI_FORMAT) -> windows::core::Result<Self> {
        let mut p = Self { swap_chain, width, height, format, count, buffers: Vec::new(), presents: 0 };
        p.acquire()?;
        Ok(p)
    }

    fn acquire(&mut self) -> windows::core::Result<()> {
        // SAFETY: buffers of our swap chain.
        self.buffers = (0..self.count)
            .map(|i| unsafe { self.swap_chain.GetBuffer::<ID3D12Resource>(i) }.map(back_buffer_resource))
            .collect::<windows::core::Result<_>>()?;
        Ok(())
    }
}

impl Presenter for DxgiPresenter {
    fn buffers(&self) -> u32 {
        self.count
    }

    fn size(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    fn back_buffer(&self) -> Arc<TrackedResource> {
        // SAFETY: a plain query.
        let i = unsafe { self.swap_chain.GetCurrentBackBufferIndex() } as usize;
        self.buffers[i % self.buffers.len()].clone()
    }

    fn back_buffers(&self) -> Vec<Arc<TrackedResource>> {
        self.buffers.clone()
    }

    fn present(&mut self, sync_interval: u32) -> windows::core::Result<()> {
        self.presents += 1;
        // SAFETY: a plain present of our swap chain.
        unsafe { self.swap_chain.Present(sync_interval, DXGI_PRESENT(0)).ok() }
    }

    fn resize(&mut self, width: u32, height: u32) -> windows::core::Result<()> {
        if still_referenced(&self.buffers) {
            return Err(in_use());
        }
        self.buffers.clear();
        // SAFETY: every back buffer reference was released above (the owner retired its lists).
        unsafe { self.swap_chain.ResizeBuffers(self.count, width, height, self.format, DXGI_SWAP_CHAIN_FLAG(0))? };
        self.width = width;
        self.height = height;
        self.acquire()
    }
}
