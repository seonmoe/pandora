//! Where recorded commands go. [`ListSink`] is the D3D12 command list (and counts every API call
//! it makes); tests put a logging sink in its place to check exact call sequences.

use super::BindPoint;
use std::sync::{Arc, Mutex};
use windows::Win32::Foundation::RECT;
use windows::Win32::Graphics::Direct3D::D3D_PRIMITIVE_TOPOLOGY;
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_FORMAT;
use windows::core::Interface;

/// The command list calls the recorder makes, for counting.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(usize)]
pub enum Api {
    ResourceBarrier,
    SetDescriptorHeaps,
    SetPipelineState,
    SetRootSignature,
    SetRootTable,
    SetRootView,
    SetRootConstants,
    SetTopology,
    SetViewports,
    SetScissors,
    SetBlendFactor,
    SetStencilRef,
    SetDepthBounds,
    SetRenderTargets,
    SetVertexBuffers,
    SetIndexBuffer,
    Draw,
    DrawIndexed,
    Dispatch,
    DispatchMesh,
    ExecuteIndirect,
    CopyBuffer,
    CopyTexture,
    CopyResource,
    ClearRtv,
    ClearDsv,
    ClearUav,
    Resolve,
    BeginQuery,
    EndQuery,
    ResolveQuery,
    EnhancedBarrier,
}

impl Api {
    pub const COUNT: usize = Api::EnhancedBarrier as usize + 1;

    /// Calls that do work (the rest set state or synchronize).
    pub fn is_work(self) -> bool {
        (self as usize) >= Api::Draw as usize && self != Api::EnhancedBarrier
    }
}

/// Command list calls by kind, plus barrier elements.
#[derive(Clone, Copy, Default, PartialEq, Eq, Debug)]
pub struct ApiCounts {
    pub calls: [u32; Api::COUNT],
    pub barrier_elements: u32,
    /// Graphics indirect calls also appear in the D3D12 ExecuteIndirect count.
    pub(crate) graphics_indirect: [u32; 3],
}

impl ApiCounts {
    pub fn add(&mut self, api: Api) {
        self.calls[api as usize] += 1;
    }

    pub fn get(&self, api: Api) -> u32 {
        self.calls[api as usize]
    }

    pub fn total(&self) -> u32 {
        self.calls.iter().sum()
    }

    pub(crate) fn compute_indirect(&self) -> u32 {
        self.get(Api::ExecuteIndirect) - self.graphics_indirect.iter().sum::<u32>()
    }

    /// Calls that set state or synchronize (everything but work).
    pub fn overhead(&self) -> u32 {
        self.calls[..Api::Draw as usize].iter().sum::<u32>() + self.get(Api::EnhancedBarrier)
    }
}

/// A command list as the recorder uses it. Every method is one command list call.
pub trait Sink {
    /// What closing gives back (a native list ready to execute).
    type Closed;

    fn barriers(&mut self, barriers: &[D3D12_RESOURCE_BARRIER]);
    fn set_heaps(&mut self, heaps: &[Option<ID3D12DescriptorHeap>]);
    fn set_pipeline(&mut self, pso: &ID3D12PipelineState);
    fn set_root_signature(&mut self, point: BindPoint, root: &ID3D12RootSignature);
    fn set_root_table(&mut self, point: BindPoint, param: u32, handle: u64);
    /// `kind` is the root view class: 0 CBV, 1 SRV, 2 UAV.
    fn set_root_view(&mut self, point: BindPoint, param: u32, kind: u8, va: u64);
    fn set_root_constants(&mut self, point: BindPoint, param: u32, offset: u32, words: &[u32]);
    fn set_topology(&mut self, topology: D3D_PRIMITIVE_TOPOLOGY);
    fn set_viewports(&mut self, viewports: &[D3D12_VIEWPORT]);
    fn set_scissors(&mut self, rects: &[RECT]);
    fn set_blend_factor(&mut self, factor: [f32; 4]);
    fn set_stencil_ref(&mut self, value: u32);
    fn set_depth_bounds(&mut self, min: f32, max: f32);
    fn set_render_targets(&mut self, rtvs: &[D3D12_CPU_DESCRIPTOR_HANDLE], dsv: Option<D3D12_CPU_DESCRIPTOR_HANDLE>);
    fn set_vertex_buffers(&mut self, start: u32, views: &[D3D12_VERTEX_BUFFER_VIEW]);
    fn set_index_buffer(&mut self, view: Option<&D3D12_INDEX_BUFFER_VIEW>);
    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32);
    fn draw_indexed(&mut self, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32);
    fn dispatch(&mut self, x: u32, y: u32, z: u32);
    fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32);
    fn execute_indirect(
        &mut self,
        signature: &ID3D12CommandSignature,
        max_count: u32,
        args: &ID3D12Resource,
        offset: u64,
        count: Option<(&ID3D12Resource, u64)>,
    );
    fn copy_buffer(&mut self, dst: &ID3D12Resource, dst_offset: u64, src: &ID3D12Resource, src_offset: u64, bytes: u64);
    fn copy_texture(
        &mut self,
        dst: &D3D12_TEXTURE_COPY_LOCATION,
        at: [u32; 3],
        src: &D3D12_TEXTURE_COPY_LOCATION,
        source_box: Option<&D3D12_BOX>,
    );
    fn copy_resource(&mut self, dst: &ID3D12Resource, src: &ID3D12Resource);
    fn clear_rtv(&mut self, rtv: D3D12_CPU_DESCRIPTOR_HANDLE, color: [f32; 4], rects: &[RECT]);
    fn clear_dsv(&mut self, dsv: D3D12_CPU_DESCRIPTOR_HANDLE, flags: D3D12_CLEAR_FLAGS, depth: f32, stencil: u8, rects: &[RECT]);
    /// `values` as raw bits; `float` picks the float clear.
    fn clear_uav(
        &mut self,
        gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
        cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: &ID3D12Resource,
        values: [u32; 4],
        float: bool,
        rects: &[RECT],
    );
    fn resolve(&mut self, dst: &ID3D12Resource, dst_sub: u32, src: &ID3D12Resource, src_sub: u32, format: DXGI_FORMAT);
    fn begin_query(&mut self, heap: &ID3D12QueryHeap, kind: D3D12_QUERY_TYPE, index: u32);
    fn end_query(&mut self, heap: &ID3D12QueryHeap, kind: D3D12_QUERY_TYPE, index: u32);
    fn resolve_query(&mut self, heap: &ID3D12QueryHeap, kind: D3D12_QUERY_TYPE, start: u32, count: u32, dst: &ID3D12Resource, offset: u64);
    /// Closes the list.
    fn finish(self) -> windows::core::Result<Self::Closed>;
}

/// Allocators and lists of one recorder (one engine context), recycled when their list retires.
pub struct ListPool {
    device: ID3D12Device,
    kind: D3D12_COMMAND_LIST_TYPE,
    free: Mutex<Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>>,
    created: std::sync::atomic::AtomicU32,
}

impl ListPool {
    pub fn new(device: &ID3D12Device, kind: D3D12_COMMAND_LIST_TYPE) -> Arc<Self> {
        Arc::new(Self { device: device.clone(), kind, free: Mutex::new(Vec::new()), created: Default::default() })
    }

    /// An open list on a reset allocator: a retired pair when there is one, else a new pair.
    pub fn checkout(self: &Arc<Self>) -> windows::core::Result<ListSink> {
        let reused = self.free.lock().unwrap_or_else(|e| e.into_inner()).pop();
        // SAFETY: a pair comes back only when the fence of its last execution has passed
        // (`NativeList` is dropped by the retirement queue), so resetting both is allowed.
        let (allocator, list) = unsafe {
            match reused {
                Some((allocator, list)) => {
                    allocator.Reset()?;
                    list.Reset(&allocator, None)?;
                    (allocator, list)
                }
                None => {
                    let allocator: ID3D12CommandAllocator = self.device.CreateCommandAllocator(self.kind)?;
                    let list: ID3D12GraphicsCommandList = self.device.CreateCommandList(0, self.kind, &allocator, None)?;
                    self.created.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                    (allocator, list)
                }
            }
        };
        Ok(ListSink {
            list1: list.cast().ok(),
            list6: list.cast().ok(),
            list,
            allocation: Some((allocator, self.clone())),
            counts: ApiCounts::default(),
        })
    }

    /// Pairs waiting for reuse.
    pub fn free_count(&self) -> usize {
        self.free.lock().unwrap_or_else(|e| e.into_inner()).len()
    }

    /// Pairs ever created.
    pub fn created(&self) -> u32 {
        self.created.load(std::sync::atomic::Ordering::Relaxed)
    }
}

/// A D3D12 command list being recorded, counting its calls.
pub struct ListSink {
    list: ID3D12GraphicsCommandList,
    list1: Option<ID3D12GraphicsCommandList1>,
    list6: Option<ID3D12GraphicsCommandList6>,
    allocation: Option<(ID3D12CommandAllocator, Arc<ListPool>)>,
    pub counts: ApiCounts,
}

impl ListSink {
    /// Encode on a list whose allocator is already owned by the engine's host flight.
    pub(crate) fn shared(list: &ID3D12GraphicsCommandList) -> Self {
        Self {
            list: list.clone(),
            list1: None,
            list6: None,
            allocation: None,
            counts: ApiCounts::default(),
        }
    }

    pub fn list(&self) -> &ID3D12GraphicsCommandList {
        &self.list
    }

    pub(crate) fn title_mesh(&mut self, groups: [u32; 3]) -> windows::core::Result<()> {
        if self.list6.is_none() {
            self.list6 = Some(self.list.cast()?);
        }
        let [x, y, z] = groups;
        self.dispatch_mesh(x, y, z);
        Ok(())
    }

    pub(crate) fn title_graphics_indirect(
        &mut self,
        kind: crate::pandora_native_adapt::commands::GraphicsIndirect,
        signature: &ID3D12CommandSignature,
        max: u32,
        (args, offset): (&ID3D12Resource, u64),
        count: Option<(&ID3D12Resource, u64)>,
    ) {
        self.execute_indirect(signature, max, args, offset, count);
        self.counts.graphics_indirect[kind as usize] += 1;
    }

    /// Resolve the portion of the source that fits the engine's destination.
    pub(crate) fn title_resolve_region(
        &mut self,
        (dst, dst_sub): (&ID3D12Resource, u32),
        (src, src_sub): (&ID3D12Resource, u32),
        rect: &RECT,
        format: DXGI_FORMAT,
    ) -> windows::core::Result<()> {
        if self.list1.is_none() {
            self.list1 = Some(self.list.cast()?);
        }
        let list = self.list1.as_ref().ok_or_else(windows::core::Error::empty)?;
        // SAFETY: the title's resources stay in the list's flight, and the
        // rectangle fits both subresources after adapting their host extents.
        unsafe {
            gpu_command!(list, true, Resolve, ResolveSubresourceRegion(dst, dst_sub, 0, 0, src, src_sub, Some(rect),
                format, D3D12_RESOLVE_MODE_AVERAGE))
        };
        self.counts.add(Api::Resolve);
        Ok(())
    }

    /// Record explicit title barriers for resources still using legacy D3D12
    /// states on the shared list. Keep the title barrier diagnostics here.
    pub(crate) fn title_barriers(&mut self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        self.counts.add(Api::ResourceBarrier);
        self.counts.barrier_elements += barriers.len() as u32;
        // SAFETY: the title adapter supplies live host resources and the
        // physical list keeps them through the flight.
        unsafe { crate::barstat::rb_title(&self.list, barriers) };
    }

    /// Records the barrier groups at the engine's flush point, in their original order.
    ///
    /// # Safety
    /// Each group points to a live array of the specified type and length. Every resource
    /// referenced by the groups must remain alive through GPU completion.
    pub(crate) unsafe fn enhanced_barriers(&mut self, groups: &[D3D12_BARRIER_GROUP], _title: bool) -> windows::core::Result<()> {
        let list: ID3D12GraphicsCommandList7 = self.list.cast()?;
        // SAFETY: the caller keeps the arrays and resources live.
        unsafe { gpu_barriers!(list, Barrier, groups, _title) };
        self.counts.add(Api::EnhancedBarrier);
        self.counts.barrier_elements += groups.iter().map(|group| group.NumBarriers).sum::<u32>();
        Ok(())
    }
}

/// A closed native list. Dropping it gives its allocator and list back to the pool, so it must
/// live until the GPU finished it (the submit owner keeps it in a [`super::RetireQueue`]).
pub struct NativeList {
    list: Option<ID3D12GraphicsCommandList>,
    allocation: Option<(ID3D12CommandAllocator, Arc<ListPool>)>,
    pub counts: ApiCounts,
}

impl NativeList {
    pub fn list(&self) -> &ID3D12GraphicsCommandList {
        self.list.as_ref().expect("a native list keeps its list until dropped")
    }

    /// The list as `ExecuteCommandLists` takes it.
    pub fn command_list(&self) -> Option<ID3D12CommandList> {
        self.list().cast().ok()
    }
}

impl Drop for NativeList {
    fn drop(&mut self) {
        if let (Some((allocator, pool)), Some(list)) = (self.allocation.take(), self.list.take()) {
            pool.free.lock().unwrap_or_else(|e| e.into_inner()).push((allocator, list));
        }
    }
}

impl Sink for ListSink {
    type Closed = NativeList;

    fn barriers(&mut self, barriers: &[D3D12_RESOURCE_BARRIER]) {
        self.counts.add(Api::ResourceBarrier);
        self.counts.barrier_elements += barriers.len() as u32;
        // SAFETY: the recorder keeps every resource named alive for the list.
        unsafe { gpu_barriers!(self.list, ResourceBarrier, barriers) }
    }

    fn set_heaps(&mut self, heaps: &[Option<ID3D12DescriptorHeap>]) {
        self.counts.add(Api::SetDescriptorHeaps);
        // SAFETY: the heaps are retained by the list.
        unsafe { record_call!(self.list, SetDescriptorHeaps(heaps)) }
    }

    fn set_pipeline(&mut self, pso: &ID3D12PipelineState) {
        self.counts.add(Api::SetPipelineState);
        // SAFETY: the pipeline is retained by the list.
        unsafe { record_call!(self.list, SetPipelineState(pso)) }
    }

    fn set_root_signature(&mut self, point: BindPoint, root: &ID3D12RootSignature) {
        self.counts.add(Api::SetRootSignature);
        // SAFETY: the root signature is retained by the list (through its pipeline).
        unsafe {
            match point {
                BindPoint::Graphics => record_call!(self.list, SetGraphicsRootSignature(root)),
                BindPoint::Compute => record_call!(self.list, SetComputeRootSignature(root)),
            }
        }
    }

    fn set_root_table(&mut self, point: BindPoint, param: u32, handle: u64) {
        self.counts.add(Api::SetRootTable);
        let handle = D3D12_GPU_DESCRIPTOR_HANDLE { ptr: handle };
        // SAFETY: a handle in the bound heap, as the binding snapshot promises.
        unsafe {
            match point {
                BindPoint::Graphics => record_call!(self.list, SetGraphicsRootDescriptorTable(param, handle)),
                BindPoint::Compute => record_call!(self.list, SetComputeRootDescriptorTable(param, handle)),
            }
        }
    }

    fn set_root_view(&mut self, point: BindPoint, param: u32, kind: u8, va: u64) {
        self.counts.add(Api::SetRootView);
        // SAFETY: plain root argument writes.
        unsafe {
            match (point, kind) {
                (BindPoint::Graphics, 0) => record_call!(self.list, SetGraphicsRootConstantBufferView(param, va)),
                (BindPoint::Graphics, 1) => record_call!(self.list, SetGraphicsRootShaderResourceView(param, va)),
                (BindPoint::Graphics, _) => record_call!(self.list, SetGraphicsRootUnorderedAccessView(param, va)),
                (BindPoint::Compute, 0) => record_call!(self.list, SetComputeRootConstantBufferView(param, va)),
                (BindPoint::Compute, 1) => record_call!(self.list, SetComputeRootShaderResourceView(param, va)),
                (BindPoint::Compute, _) => record_call!(self.list, SetComputeRootUnorderedAccessView(param, va)),
            }
        }
    }

    fn set_root_constants(&mut self, point: BindPoint, param: u32, offset: u32, words: &[u32]) {
        self.counts.add(Api::SetRootConstants);
        // SAFETY: `words` is read during the call.
        unsafe {
            match point {
                BindPoint::Graphics => {
                    record_call!(self.list, SetGraphicsRoot32BitConstants(param, words.len() as u32, words.as_ptr().cast(), offset))
                }
                BindPoint::Compute => {
                    record_call!(self.list, SetComputeRoot32BitConstants(param, words.len() as u32, words.as_ptr().cast(), offset))
                }
            }
        }
    }

    fn set_topology(&mut self, topology: D3D_PRIMITIVE_TOPOLOGY) {
        self.counts.add(Api::SetTopology);
        // SAFETY: plain state.
        unsafe { record_call!(self.list, IASetPrimitiveTopology(topology)) }
    }

    fn set_viewports(&mut self, viewports: &[D3D12_VIEWPORT]) {
        self.counts.add(Api::SetViewports);
        // SAFETY: plain state.
        unsafe { record_call!(self.list, RSSetViewports(viewports)) }
    }

    fn set_scissors(&mut self, rects: &[RECT]) {
        self.counts.add(Api::SetScissors);
        // SAFETY: plain state.
        unsafe { record_call!(self.list, RSSetScissorRects(rects)) }
    }

    fn set_blend_factor(&mut self, factor: [f32; 4]) {
        self.counts.add(Api::SetBlendFactor);
        // SAFETY: plain state.
        unsafe { record_call!(self.list, OMSetBlendFactor(Some(&factor))) }
    }

    fn set_stencil_ref(&mut self, value: u32) {
        self.counts.add(Api::SetStencilRef);
        // SAFETY: plain state.
        unsafe { record_call!(self.list, OMSetStencilRef(value)) }
    }

    fn set_depth_bounds(&mut self, min: f32, max: f32) {
        self.counts.add(Api::SetDepthBounds);
        if let Some(list1) = &self.list1 {
            // SAFETY: plain state.
            unsafe { record_call!(list1, OMSetDepthBounds(min, max)) }
        }
    }

    fn set_render_targets(&mut self, rtvs: &[D3D12_CPU_DESCRIPTOR_HANDLE], dsv: Option<D3D12_CPU_DESCRIPTOR_HANDLE>) {
        self.counts.add(Api::SetRenderTargets);
        let rtv_ptr = (!rtvs.is_empty()).then_some(rtvs.as_ptr());
        // SAFETY: the descriptors are read during the call.
        unsafe {
            record_call!(self.list, OMSetRenderTargets(rtvs.len() as u32, rtv_ptr, false, dsv.as_ref().map(|d| d as *const _)))
        }
    }

    fn set_vertex_buffers(&mut self, start: u32, views: &[D3D12_VERTEX_BUFFER_VIEW]) {
        self.counts.add(Api::SetVertexBuffers);
        // SAFETY: the buffers are retained by the list.
        unsafe { record_call!(self.list, IASetVertexBuffers(start, Some(views))) }
    }

    fn set_index_buffer(&mut self, view: Option<&D3D12_INDEX_BUFFER_VIEW>) {
        self.counts.add(Api::SetIndexBuffer);
        // SAFETY: the buffer is retained by the list.
        unsafe { record_call!(self.list, IASetIndexBuffer(view.map(|v| v as *const _))) }
    }

    fn draw(&mut self, vertices: u32, instances: u32, first_vertex: u32, first_instance: u32) {
        self.counts.add(Api::Draw);
        // SAFETY: plain work.
        unsafe { record_call!(self.list, DrawInstanced(vertices, instances, first_vertex, first_instance)) }
    }

    fn draw_indexed(&mut self, indices: u32, instances: u32, first_index: u32, base_vertex: i32, first_instance: u32) {
        self.counts.add(Api::DrawIndexed);
        // SAFETY: plain work.
        unsafe { record_call!(self.list, DrawIndexedInstanced(indices, instances, first_index, base_vertex, first_instance)) }
    }

    fn dispatch(&mut self, x: u32, y: u32, z: u32) {
        self.counts.add(Api::Dispatch);
        // SAFETY: plain work.
        unsafe { record_call!(self.list, Dispatch(x, y, z)) }
    }

    fn dispatch_mesh(&mut self, x: u32, y: u32, z: u32) {
        self.counts.add(Api::DispatchMesh);
        match &self.list6 {
            // SAFETY: plain work.
            Some(list6) => unsafe { record_call!(list6, DispatchMesh(x, y, z)) },
            None => tracing::error!("native recorder: DispatchMesh on a list without ID3D12GraphicsCommandList6"),
        }
    }

    fn execute_indirect(
        &mut self,
        signature: &ID3D12CommandSignature,
        max_count: u32,
        args: &ID3D12Resource,
        offset: u64,
        count: Option<(&ID3D12Resource, u64)>,
    ) {
        self.counts.add(Api::ExecuteIndirect);
        // SAFETY: signature and buffers are retained by the list.
        unsafe {
            record_call!(self.list, ExecuteIndirect(
                signature,
                max_count,
                args,
                offset,
                count.map(|c| c.0),
                count.map_or(0, |c| c.1),
            ))
        }
    }

    fn copy_buffer(&mut self, dst: &ID3D12Resource, dst_offset: u64, src: &ID3D12Resource, src_offset: u64, bytes: u64) {
        self.counts.add(Api::CopyBuffer);
        // SAFETY: both buffers are retained by the list.
        unsafe { gpu_command!(self.list, true, Copy, CopyBufferRegion(dst, dst_offset, src, src_offset, bytes)) }
    }

    fn copy_texture(
        &mut self,
        dst: &D3D12_TEXTURE_COPY_LOCATION,
        at: [u32; 3],
        src: &D3D12_TEXTURE_COPY_LOCATION,
        source_box: Option<&D3D12_BOX>,
    ) {
        self.counts.add(Api::CopyTexture);
        // SAFETY: the locations name resources retained by the list.
        unsafe { gpu_command!(self.list, true, Copy, CopyTextureRegion(dst, at[0], at[1], at[2], src, source_box.map(|b| b as *const _))) }
    }

    fn copy_resource(&mut self, dst: &ID3D12Resource, src: &ID3D12Resource) {
        self.counts.add(Api::CopyResource);
        // SAFETY: both resources are retained by the list.
        unsafe { gpu_command!(self.list, true, Copy, CopyResource(dst, src)) }
    }

    fn clear_rtv(&mut self, rtv: D3D12_CPU_DESCRIPTOR_HANDLE, color: [f32; 4], rects: &[RECT]) {
        self.counts.add(Api::ClearRtv);
        // SAFETY: a live descriptor of the caller's.
        unsafe { gpu_command!(self.list, true, Clear, ClearRenderTargetView(rtv, &color, (!rects.is_empty()).then_some(rects))) }
    }

    fn clear_dsv(&mut self, dsv: D3D12_CPU_DESCRIPTOR_HANDLE, flags: D3D12_CLEAR_FLAGS, depth: f32, stencil: u8, rects: &[RECT]) {
        self.counts.add(Api::ClearDsv);
        // SAFETY: a live descriptor of the caller's.
        unsafe { gpu_command!(self.list, true, Clear, ClearDepthStencilView(dsv, flags, depth, stencil, (!rects.is_empty()).then_some(rects))) }
    }

    fn clear_uav(
        &mut self,
        gpu: D3D12_GPU_DESCRIPTOR_HANDLE,
        cpu: D3D12_CPU_DESCRIPTOR_HANDLE,
        resource: &ID3D12Resource,
        values: [u32; 4],
        float: bool,
        rects: &[RECT],
    ) {
        self.counts.add(Api::ClearUav);
        // SAFETY: live descriptors of the caller's; the resource is retained by the list.
        unsafe {
            if float {
                let f = values.map(f32::from_bits);
                gpu_command!(self.list, true, Clear, ClearUnorderedAccessViewFloat(gpu, cpu, resource, &f, rects))
            } else {
                gpu_command!(self.list, true, Clear, ClearUnorderedAccessViewUint(gpu, cpu, resource, &values, rects))
            }
        }
    }

    fn resolve(&mut self, dst: &ID3D12Resource, dst_sub: u32, src: &ID3D12Resource, src_sub: u32, format: DXGI_FORMAT) {
        self.counts.add(Api::Resolve);
        // SAFETY: both resources are retained by the list.
        unsafe { gpu_command!(self.list, true, Resolve, ResolveSubresource(dst, dst_sub, src, src_sub, format)) }
    }

    fn begin_query(&mut self, heap: &ID3D12QueryHeap, kind: D3D12_QUERY_TYPE, index: u32) {
        self.counts.add(Api::BeginQuery);
        // SAFETY: the heap is retained by the list.
        unsafe { self.list.BeginQuery(heap, kind, index) }
    }

    fn end_query(&mut self, heap: &ID3D12QueryHeap, kind: D3D12_QUERY_TYPE, index: u32) {
        self.counts.add(Api::EndQuery);
        // SAFETY: the heap is retained by the list.
        unsafe { self.list.EndQuery(heap, kind, index) }
    }

    fn resolve_query(&mut self, heap: &ID3D12QueryHeap, kind: D3D12_QUERY_TYPE, start: u32, count: u32, dst: &ID3D12Resource, offset: u64) {
        self.counts.add(Api::ResolveQuery);
        // SAFETY: heap and destination are retained by the list.
        unsafe { gpu_command!(self.list, true, Sync, ResolveQueryData(heap, kind, start, count, dst, offset)) }
    }

    fn finish(self) -> windows::core::Result<NativeList> {
        // SAFETY: closing our open list.
        let closed = unsafe { gpu_close!(self.list) };
        let native = NativeList { list: Some(self.list), allocation: self.allocation, counts: self.counts };
        closed.map(|()| native)
    }
}
