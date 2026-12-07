//! Issue the engine worker's closed packets on their native timelines.
//!
//! The title owns readiness and callback order. A physical list ends at a
//! recorded signal, and the next part begins with its exact queue waits.
//!
//! The earlier queue ownership work was introduced by fxceless/victory-fork,
//! commit f85101b6 (GPL-3.0-or-later).

use super::{Queue, This, lock, queue};
use crate::host::pandora_async_compute::{self, NativeWait, QueueWait};
use crate::object::{E_INVALIDARG, HRESULT, S_OK};
use crate::pandora_native_adapt::sync;
use windows::Win32::Graphics::Direct3D12::ID3D12Fence;

impl Queue {
    fn send_signal(&self, native: &ID3D12Fence, value: u64) -> windows::core::Result<()> {
        let Some(host) = crate::host::host_made() else { return Ok(()) };
        let waits = std::mem::take(&mut *lock(&self.native_waits));
        let prior = *lock(&self.packet);
        let next = pandora_async_compute::signal_title_fence(host, self.binding.as_ref(), prior, waits, native, value)?;
        lock(&self.native_waits).push(QueueWait::Packet(next));
        Ok(())
    }
}

pub(super) fn submit(this: This, lists: &[This]) {
    let Some(host) = crate::host::host_made() else { return };
    let queue = queue(this);
    for (waits, lists, order) in crate::list::detach_parts(lists) {
        {
            let mut pending = lock(&queue.native_waits);
            for wait in waits {
                #[cfg(feature = "diagnostics")]
                if wait.paired_label() && !wait.paired_label_ready() {
                    sync::observe_forward_label(queue.kind, wait);
                }
                let point = wait.cpu_gate_point().or_else(|| wait.paired_label_point())
                    .unwrap_or_else(|| crate::host::fail(format_args!("engine packet names an unclassified label wait: {wait:?}")));
                pending.push(QueueWait::Fence(point));
                #[cfg(feature = "diagnostics")]
                sync::label_wait_issued(wait.paired_label());
            }
        }
        let label = order.last().and_then(|&last| lists[last].host().native_label());
        let waits = lock(&queue.native_waits).clone();
        let prior = *lock(&queue.packet);
        let point = pandora_async_compute::with_dependencies(prior, waits, || {
            pandora_async_compute::for_title(Some(queue.kind), queue.binding.as_ref(), || host.execute_engine_packet(lists, order))
        });
        if let Some(point) = point {
            *lock(&queue.packet) = Some(point);
            lock(&queue.native_waits).clear();
        }
        if let Some(label) = label {
            let fence = sync::label_fence(label.address)
                .unwrap_or_else(|| crate::host::fail(format_args!("engine label has no host fence")));
            queue.send_signal(&fence, label.value)
                .unwrap_or_else(|error| crate::host::fail(format_args!("engine label signal failed ({error})")));
            sync::label_signal_issued(label);
        }
    }
}

pub(super) fn signal(this: This, fence: This, value: u64) -> HRESULT {
    let queue = queue(this);
    let fence = crate::fence::FenceRef::retain(fence);
    let Some(native) = fence.native() else {
        return crate::fence::signal(fence.as_this(), value);
    };
    if let Err(error) = queue.send_signal(native, value) {
        return error.code().0;
    }
    let mut present = lock(&queue.present_completion);
    if present.is_some_and(|ticket| ticket.fence == fence.as_this() as usize && ticket.sequence == value)
        && let Some(ticket) = present.take()
    {
        sync::present_signalled(ticket);
    }
    S_OK
}

pub(super) fn present(this: This, ticket: Option<sync::PresentTicket>, show: impl FnOnce()) {
    let queue = queue(this);
    let waits = lock(&queue.native_waits).clone();
    if let Some(ticket) = ticket {
        crate::timeline::point("engine present ticket", ticket.pipeline);
    }
    let prior = *lock(&queue.packet);
    pandora_async_compute::with_dependencies(prior, waits, || {
        // The swap chain was created on DIRECT. Its composition uses only
        // the producing graphics packet and this queue's explicit waits.
        pandora_async_compute::for_title(Some(queue.kind), None, show);
    });
    if ticket.is_some() && queue.binding.is_some() && let Some(host) = crate::host::host_made() {
        // DXGI submitted to DIRECT. An auxiliary queue must wait on that
        // point before it signals the engine's frame ticket.
        let display = pandora_async_compute::present_point(host)
            .unwrap_or_else(|error| crate::host::fail(format_args!("PC present queue signal failed ({error})")));
        lock(&queue.native_waits).push(QueueWait::Packet(display));
    }
}

pub(super) fn wait(this: This, fence: This, value: u64) -> HRESULT {
    let fence = crate::fence::FenceRef::retain(fence);
    if let Some(native) = fence.native() {
        lock(&queue(this).native_waits).push(QueueWait::Fence(NativeWait { fence: native.clone(), value }));
    } else if crate::host::host_made().is_some() && crate::fence::completed(fence.as_this()) < value {
        return E_INVALIDARG;
    }
    S_OK
}
