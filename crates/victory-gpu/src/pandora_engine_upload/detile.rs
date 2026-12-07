//! Optional producer for tiled uploads. Its only consumer is the engine
//! COPY queue. One signal covers all dispatches on a recording, and the
//! existing COPY flight retains every input, output and allocator.

use crate::{gpudetile, host};
use windows::Win32::Graphics::Direct3D12::*;
use windows::Win32::Graphics::Dxgi::Common::DXGI_SAMPLE_DESC;
use windows::core::{Error, Interface, Result};

pub(crate) struct Plan {
    pub(crate) shader: &'static gpudetile::Detiler,
    pub(crate) jobs: Vec<gpudetile::Job>,
    pub(crate) bytes: u64,
}

pub(super) struct Producer {
    queue: ID3D12CommandQueue,
    fence: ID3D12Fence,
    spares: Vec<ID3D12Resource>,
    free_lists: Vec<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>,
}

const SLAB: u64 = 4 << 20;
const MAX_SPARES: usize = 16;
const MAX_LISTS: usize = 8;

impl Producer {
    pub(super) fn new(device: &ID3D12Device) -> Result<Self> {
        // SAFETY: plain creation of a private compute queue and fence.
        unsafe {
            Ok(Self {
                queue: device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                    Type: D3D12_COMMAND_LIST_TYPE_COMPUTE, ..Default::default()
                })?,
                fence: device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?,
                spares: Vec::new(),
                free_lists: Vec::new(),
            })
        }
    }

    pub(super) fn recycle(&mut self, batch: Batch) -> (Vec<ID3D12Resource>, Option<(ID3D12CommandAllocator, ID3D12GraphicsCommandList)>) {
        // A whole slab belongs to just one recording. Recycle only after
        // its COPY fence, and release idle slabs under VRAM pressure.
        let mut drop_buffers = Vec::new();
        let keep = crate::pandora_engine_alloc::keep_vram_blocks();
        if !keep {
            drop_buffers.append(&mut self.spares);
            drop_buffers.extend(batch.blocks.into_iter().map(|b| b.buffer));
        } else {
            for block in batch.blocks {
                if block.capacity == SLAB && self.spares.len() < MAX_SPARES {
                    self.spares.push(block.buffer);
                } else {
                    drop_buffers.push(block.buffer);
                }
            }
        }
        let drop_list = if self.free_lists.len() < MAX_LISTS {
            self.free_lists.push((batch.allocator, batch.list));
            None
        } else {
            Some((batch.allocator, batch.list))
        };
        (drop_buffers, drop_list)
    }

    pub(super) fn submit(&self, batch: &Batch, copy: &ID3D12CommandQueue, ticket: u64) -> Result<()> {
        if batch.blocks.is_empty() { return Ok(()); }
        // SAFETY: disjoint UAV writes finish before the transition. The
        // consumer cannot read the buffers before the signalled point.
        unsafe {
            for block in &batch.blocks {
                crate::barstat::rb(&batch.list, &[host::transition(&block.buffer,
                    D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COMMON)]);
            }
            batch.list.Close()?;
            let commands: ID3D12CommandList = batch.list.cast()?;
            host::before_send_point(&self.queue, batch.residency);
            self.queue.ExecuteCommandLists(&[Some(commands)]);
            // Submission owns the resources now. A failed signal or wait
            // must not return to the CPU fallback and release the flight.
            if let Err(error) = self.queue.Signal(&self.fence, ticket).and_then(|_| copy.Wait(&self.fence, ticket)) {
                host::fail(format_args!("engine detile handoff failed ({error})"));
            }
        }
        Ok(())
    }
}

fn make_slab(device: &ID3D12Device, capacity: u64) -> Result<(ID3D12Resource, u64)> {
    let heap = D3D12_HEAP_PROPERTIES { Type: D3D12_HEAP_TYPE_DEFAULT, ..Default::default() };
    let desc = D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: capacity.max(1),
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
        ..Default::default()
    };
    let mut buffer: Option<ID3D12Resource> = None;
    // SAFETY: private device-local output buffer for the detile compute queue.
    // Its residency point stays local to this queue so descriptor writers never stall.
    unsafe {
        device.CreateCommittedResource(
            &heap,
            host::not_resident(),
            &desc,
            D3D12_RESOURCE_STATE_COMMON,
            None,
            &mut buffer,
        )?;
        let buffer = buffer.ok_or_else(Error::empty)?;
        let residency = if host::host_made().is_some_and(|h| h.device.as_raw() == device.as_raw()) {
            host::enqueue_residency(device, &buffer, false)?
        } else {
            host::resident(device, &buffer)?;
            0
        };
        host::name(&buffer, || format!("engine detile slab {capacity:#x}"));
        Ok((buffer, residency))
    }
}

struct Block {
    buffer: ID3D12Resource,
    capacity: u64,
    used: u64,
}

pub(super) struct Batch {
    allocator: ID3D12CommandAllocator,
    list: ID3D12GraphicsCommandList,
    blocks: Vec<Block>,
    residency: u64,
}

impl Batch {
    pub(super) fn take(device: &ID3D12Device, producer: &mut Producer) -> Result<Self> {
        let kind = D3D12_COMMAND_LIST_TYPE_COMPUTE;
        // SAFETY: recycled allocators/lists only return after their COPY fence
        // completed, proving the dependent compute batch finished earlier.
        unsafe {
            if let Some((allocator, list)) = producer.free_lists.pop()
                && allocator.Reset().is_ok()
                && list.Reset(&allocator, None).is_ok()
            {
                return Ok(Self { allocator, list, blocks: Vec::new(), residency: 0 });
            }
            let allocator = device.CreateCommandAllocator(kind)?;
            let list = device.CreateCommandList(0, kind, &allocator, None)?;
            Ok(Self { allocator, list, blocks: Vec::new(), residency: 0 })
        }
    }

    pub(super) fn record(&mut self, device: &ID3D12Device, producer: &mut Producer, plan: &Plan, source: u64) -> Result<(&ID3D12Resource, u64)> {
        let bytes = plan.bytes.next_multiple_of(512);
        if self.blocks.last().is_none_or(|b| bytes > b.capacity - b.used) {
            let capacity = SLAB.max(bytes);
            let (buffer, residency) = if capacity == SLAB && let Some(spare) = producer.spares.pop() {
                (spare, 0)
            } else {
                make_slab(device, capacity)?
            };
            self.residency = self.residency.max(residency);
            self.blocks.push(Block { buffer, capacity, used: 0 });
        }
        let block = self.blocks.last_mut().expect("reserved a linear footprint");
        let offset = block.used;
        block.used += bytes;
        // SAFETY: the upload owns the source bytes and tables. The flight
        // retains both buffers. Distinct dispatches write disjoint ranges.
        unsafe {
            gpudetile::dispatch(&self.list, plan.shader, source, block.buffer.GetGPUVirtualAddress() + offset,
                source, &plan.jobs, u32::MAX);
        }
        Ok((&block.buffer, offset))
    }
}
