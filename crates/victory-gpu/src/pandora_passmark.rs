//! Compile the instrumentation sites out of ordinary Windows builds.

/// Place timestamps at the recorded command boundaries. The non-profiling
/// build expands to the original D3D12 call.
macro_rules! gpu_command {
    ($list:expr, $kind:ident, $method:ident($($args:tt)*)) => {
        gpu_command!($list, false, $kind, $method($($args)*))
    };
    ($list:expr, $title:expr, $kind:ident, $method:ident($($args:tt)*)) => {{
        let list = &$list;
        #[cfg(feature = "gpu-profiling")]
        let timed = $crate::pandora_gpupasses::commands();
        #[cfg(feature = "gpu-profiling")]
        if timed {
            use $crate::pandora_gpupasses::{Command, Work, mark};
            mark(list, Work::Command { title: $title, kind: Command::$kind, name: stringify!($method) }, false);
        }
        let result = list.$method($($args)*);
        #[cfg(feature = "gpu-profiling")]
        if timed {
            $crate::pandora_gpupasses::mark(list, $crate::pandora_gpupasses::Work::Other, false);
        }
        result
    }};
}

macro_rules! gpu_barriers {
    (@mark ResourceBarrier, $list:expr, $barriers:expr, $title:expr) => {
        $crate::pandora_gpupasses::legacy_barriers($list, $barriers, $title)
    };
    (@mark Barrier, $list:expr, $barriers:expr, $title:expr) => {
        $crate::pandora_gpupasses::enhanced_barriers($list, $barriers, $title)
    };
    ($list:expr, $method:ident, $barriers:expr) => {
        gpu_barriers!($list, $method, $barriers, false)
    };
    ($list:expr, $method:ident, $barriers:expr, $title:expr) => {{
        let list = &$list;
        let barriers = $barriers;
        #[cfg(feature = "gpu-profiling")]
        let timed = $crate::pandora_gpupasses::commands() && !barriers.is_empty();
        #[cfg(feature = "gpu-profiling")]
        if timed {
            gpu_barriers!(@mark $method, list, barriers, $title);
        }
        #[cfg(feature = "diagnostics")]
        {
            use windows::core::Interface as _;
            $crate::record_census::work(list.as_raw() as usize, stringify!($method));
        }
        list.$method(barriers);
        #[cfg(feature = "gpu-profiling")]
        if timed {
            $crate::pandora_gpupasses::mark(list, $crate::pandora_gpupasses::Work::Other, false);
        }
    }};
}

macro_rules! gpu_begin {
    ($list:expr, $owner:ident, $kind:literal, $reusable:expr) => {
        #[cfg(feature = "gpu-profiling")]
        if $crate::pandora_gpupasses::on() {
            $crate::pandora_gpupasses::begin($list, $crate::pandora_gpupasses::Work::$owner($kind), $reusable);
        }
    };
    ($list:expr) => {
        #[cfg(feature = "gpu-profiling")]
        if $crate::pandora_gpupasses::on() {
            $crate::pandora_gpupasses::begin($list, $crate::pandora_gpupasses::Work::Other, true);
        }
    };
}

macro_rules! gpu_mark {
    ($list:expr, $owner:ident, $kind:literal) => {
        #[cfg(feature = "gpu-profiling")]
        if $crate::pandora_gpupasses::on() {
            $crate::pandora_gpupasses::mark($list, $crate::pandora_gpupasses::Work::$owner($kind), false);
        }
    };
    ($list:expr) => {
        #[cfg(feature = "gpu-profiling")]
        if $crate::pandora_gpupasses::on() {
            $crate::pandora_gpupasses::mark($list, $crate::pandora_gpupasses::Work::Other, false);
        }
    };
}

macro_rules! gpu_title {
    ($list:expr, $pipeline:expr, $kind:expr) => {
        #[cfg(feature = "gpu-profiling")]
        if $crate::pandora_gpupasses::on() {
            let work = match $pipeline {
                Some(p) => p.pass_work($kind),
                None => $crate::pandora_gpupasses::Work::Title($kind),
            };
            $crate::pandora_gpupasses::mark($list, work, true);
        }
    };
}

macro_rules! gpu_as {
    ($list:expr, $pass:expr, $instances:expr) => {
        #[cfg(feature = "gpu-profiling")]
        if $crate::pandora_gpupasses::on() {
            $crate::pandora_gpupasses::acceleration_structure($list, $pass, $instances);
        }
    };
}

macro_rules! gpu_forget {
    ($list:expr) => {
        #[cfg(feature = "gpu-profiling")]
        if $crate::pandora_gpupasses::on() {
            $crate::pandora_gpupasses::forget($list);
        }
    };
}

macro_rules! gpu_close {
    ($list:expr) => {{
        #[cfg(feature = "gpu-profiling")]
        let closed = $crate::pandora_gpupasses::close(&$list);
        #[cfg(not(feature = "gpu-profiling"))]
        let closed = $list.Close();
        closed
    }};
}

macro_rules! gpu_execute {
    ($queue:expr, $lists:expr) => {{
        #[cfg(feature = "gpu-profiling")]
        $crate::pandora_gpupasses::execute(&$queue, $lists);
        #[cfg(not(feature = "gpu-profiling"))]
        $queue.ExecuteCommandLists($lists);
    }};
}

macro_rules! gpu_queue_wait {
    ($queue:expr, $fence:expr, $value:expr) => {{
        let queue = &$queue;
        let result = queue.Wait($fence, $value);
        #[cfg(feature = "gpu-profiling")]
        if result.is_ok() && $crate::pandora_gpupasses::commands() {
            $crate::pandora_gpupasses::queue_wait(queue);
        }
        result
    }};
}

/// Observe emitted setters and work on registered physical lists.
macro_rules! record_call {
    ($receiver:expr, $method:ident($($arg:expr),* $(,)?)) => {{
        let list = &$receiver;
        #[cfg(feature = "diagnostics")]
        {
            use windows::core::Interface as _;
            record_observe!(list.as_raw() as usize, $method $(, $arg)*);
        }
        list.$method($($arg),*)
    }};
}

#[cfg(feature = "diagnostics")]
macro_rules! record_observe {
    ($l:expr, SetPipelineState, $v:expr $(,)?) => {
        $crate::record_census::fixed($l, "SetPipelineState", [windows::core::Interface::as_raw($v) as u64])
    };
    ($l:expr, SetGraphicsRootSignature, $v:expr $(,)?) => {
        $crate::record_census::root($l, "SetGraphicsRootSignature", false, $v)
    };
    ($l:expr, SetGraphicsRootDescriptorTable, $p:expr, $v:expr $(,)?) => {
        $crate::record_census::args($l, "SetGraphicsRootDescriptorTable", false, 0, $p, 0, [($v).ptr])
    };
    ($l:expr, SetGraphicsRootConstantBufferView, $p:expr, $v:expr $(,)?) => {
        $crate::record_census::args($l, "SetGraphicsRootConstantBufferView", false, 1, $p, 0, [$v])
    };
    ($l:expr, SetGraphicsRootShaderResourceView, $p:expr, $v:expr $(,)?) => {
        $crate::record_census::args($l, "SetGraphicsRootShaderResourceView", false, 2, $p, 0, [$v])
    };
    ($l:expr, SetGraphicsRootUnorderedAccessView, $p:expr, $v:expr $(,)?) => {
        $crate::record_census::args($l, "SetGraphicsRootUnorderedAccessView", false, 3, $p, 0, [$v])
    };
    ($l:expr, SetGraphicsRoot32BitConstant, $p:expr, $v:expr, $o:expr $(,)?) => {
        $crate::record_census::args($l, "SetGraphicsRoot32BitConstant", false, 4, $p, $o, [u64::from($v)])
    };
    ($l:expr, SetGraphicsRoot32BitConstants, $p:expr, $n:expr, $v:expr, $o:expr $(,)?) => {
        $crate::record_census::root_words($l, "SetGraphicsRoot32BitConstants", false, $p, $n, $v, $o)
    };
    ($l:expr, SetComputeRootSignature, $v:expr $(,)?) => {
        $crate::record_census::root($l, "SetComputeRootSignature", true, $v)
    };
    ($l:expr, SetComputeRootDescriptorTable, $p:expr, $v:expr $(,)?) => {
        $crate::record_census::args($l, "SetComputeRootDescriptorTable", true, 0, $p, 0, [($v).ptr])
    };
    ($l:expr, SetComputeRootConstantBufferView, $p:expr, $v:expr $(,)?) => {
        $crate::record_census::args($l, "SetComputeRootConstantBufferView", true, 1, $p, 0, [$v])
    };
    ($l:expr, SetComputeRootShaderResourceView, $p:expr, $v:expr $(,)?) => {
        $crate::record_census::args($l, "SetComputeRootShaderResourceView", true, 2, $p, 0, [$v])
    };
    ($l:expr, SetComputeRootUnorderedAccessView, $p:expr, $v:expr $(,)?) => {
        $crate::record_census::args($l, "SetComputeRootUnorderedAccessView", true, 3, $p, 0, [$v])
    };
    ($l:expr, SetComputeRoot32BitConstant, $p:expr, $v:expr, $o:expr $(,)?) => {
        $crate::record_census::args($l, "SetComputeRoot32BitConstant", true, 4, $p, $o, [u64::from($v)])
    };
    ($l:expr, SetComputeRoot32BitConstants, $p:expr, $n:expr, $v:expr, $o:expr $(,)?) => {
        $crate::record_census::root_words($l, "SetComputeRoot32BitConstants", true, $p, $n, $v, $o)
    };
    ($l:expr, SetDescriptorHeaps, $v:expr $(,)?) => {
        $crate::record_census::heaps($l, $v)
    };
    ($l:expr, IASetPrimitiveTopology, $v:expr $(,)?) => {
        $crate::record_census::fixed($l, "IASetPrimitiveTopology", [($v).0 as u64])
    };
    ($l:expr, RSSetViewports, $v:expr $(,)?) => {
        $crate::record_census::viewports($l, $v)
    };
    ($l:expr, RSSetScissorRects, $v:expr $(,)?) => {
        $crate::record_census::scissors($l, $v)
    };
    ($l:expr, OMSetBlendFactor, $v:expr $(,)?) => {
        $crate::record_census::blend($l, $v)
    };
    ($l:expr, OMSetStencilRef, $v:expr $(,)?) => {
        $crate::record_census::fixed($l, "OMSetStencilRef", [u64::from($v)])
    };
    ($l:expr, OMSetDepthBounds, $min:expr, $max:expr $(,)?) => {
        $crate::record_census::fixed($l, "OMSetDepthBounds", [u64::from(($min).to_bits()), u64::from(($max).to_bits())])
    };
    ($l:expr, IASetVertexBuffers, $start:expr, $views:expr $(,)?) => {
        $crate::record_census::vertices($l, $start, $views)
    };
    ($l:expr, IASetIndexBuffer, $v:expr $(,)?) => {
        $crate::record_census::index($l, $v)
    };
    ($l:expr, $method:ident $(, $arg:expr)* $(,)?) => {
        $crate::record_census::work($l, stringify!($method))
    };
}
