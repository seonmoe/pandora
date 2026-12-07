//! Diagnostics for the engine scenes and selected resource generations
//! consumed by water passes. These observations leave the recorded work intact.

use victory_shader::RootType;
use windows::Win32::Graphics::Direct3D12::*;

use super::Root;
use crate::host::HostList;
use crate::pandora_native_heap::{ViewDesc, publication::Binding};
use crate::pipeline::host::HostPipeline;

const PROGRAM: &str = victory_shader::emit::SURFACE_TRACE;

pub(super) fn is_surface(pipeline: &HostPipeline) -> bool {
    pipeline.stages.first().is_some_and(|s| s.shader.hash == PROGRAM)
}

fn water_program(hash: &str) -> bool {
    matches!(hash,
        // Surface trace, water fallback, water SSR, temporal and final resolve.
        PROGRAM | "8673201660135e58" | "11276d0c8bbe180a" | "9a33a94e28209a2f"
        | "87e1b24c2ba5f304"
        // Ray cull and binning, shader binning, and budget history.
        | "03e3e26783a5799b" | "dd411d22d78b3625" | "f41afb810c1e29c6" | "09a73f5bcb3ee2e8"
        // Deferred material variants following the water shader bins.
        | "2bf91065944bcff4" | "b2ff2ef0d6c98dd7" | "6a19b6c520023886"
        // Both volumetric transmission lighting variants.
        | "5dc3b25986622949" | "6f225b641c5b0708"
    )
}

/// Observe the exact table views selected by the water passes. Record the
/// trace before address binding can reject it, since later passes may still
/// use the same resource generations.
pub(super) fn capture_water_bindings(list: &HostList, pipeline: &HostPipeline, binding: &Binding, roots: &[Root]) {
    let Some(stage) = pipeline.stages.iter().find(|stage| water_program(&stage.shader.hash)) else { return };
    let hash = stage.shader.hash.as_str();
    crate::capture::op(list as *const _ as usize, || {
        let mut identity_views = Vec::new();
        let views: Vec<_> = stage.translated().used.iter()
            .filter(|view| view.root == RootType::Table)
            .filter_map(|view| {
                let Root::Table(table) = *roots.get(usize::from(view.slot))? else { return None };
                let offset = u64::from(view.table_offset_dwords) * 4;
                let address = table.checked_add(offset)?;
                let Some(snapshot) = binding.table(table) else {
                    if let Some(meta) = binding.identity_metadata(address) {
                        identity_views.push((view.slot, offset / 32, view.kind, meta.address(), meta.stride(), meta.last));
                    }
                    return None;
                };
                let slot = snapshot.view(address)?;
                let resource = slot.backing.as_ref().map(|backing| {
                    // SAFETY: the retained view owns this resource for the query.
                    let shape = unsafe { backing.resource.GetDesc() };
                    (backing.id.0, backing.generation, shape.Width, shape.Height, shape.Format.0)
                });
                let buffer = match slot.desc {
                    ViewDesc::Srv(desc) if desc.ViewDimension == D3D12_SRV_DIMENSION_BUFFER => {
                        // SAFETY: the dimension selects the buffer member.
                        let b = unsafe { desc.Anonymous.Buffer };
                        Some((b.FirstElement, b.NumElements, b.StructureByteStride, desc.Format.0))
                    }
                    ViewDesc::Uav(desc) if desc.ViewDimension == D3D12_UAV_DIMENSION_BUFFER => {
                        // SAFETY: the dimension selects the buffer member.
                        let b = unsafe { desc.Anonymous.Buffer };
                        Some((b.FirstElement, b.NumElements, b.StructureByteStride, desc.Format.0))
                    }
                    _ => None,
                };
                Some((view.slot, offset / 32, view.kind, resource, slot.address, buffer))
            })
            .collect();
        format!("water pass bindings {hash}: {views:?} identity views: {identity_views:?}")
    });
}

/// Join the captured descriptor views to the recorder's outcome. A bind
/// can be followed by a refusal, so a descriptor record alone cannot prove
/// that a pass reached a D3D12 dispatch.
pub(super) fn capture_water_command(list: &HostList, pipeline: &HostPipeline,
    command: crate::pandora_native_adapt::commands::ComputeCommand<'_>, recorded: bool,
) {
    use crate::pandora_native_adapt::commands::ComputeCommand;
    if crate::capture::folder().is_none() {
        return;
    }
    let Some(stage) = pipeline.stages.iter().find(|stage| water_program(&stage.shader.hash)) else { return };
    crate::capture::op(list as *const _ as usize, || {
        let dispatch = match command {
            ComputeCommand::Direct(groups) => format!("direct {groups:?}"),
            ComputeCommand::Indirect { arguments, offset, max, count, .. } => format!(
                "indirect arguments {}/{} at {offset} max {max} count {:?}", arguments.id.0, arguments.generation,
                count.map(|(resource, offset)| (resource.id.0, resource.generation, offset))),
            ComputeCommand::TitleIndirect(command) => format!(
                "indirect arguments at {} max {} count {:?}", command.arguments.offset, command.max,
                command.count.map(|buffer| buffer.offset)),
        };
        format!("water pass command {} recorded={recorded} {dispatch}", stage.shader.hash)
    });
}

pub(super) fn capture_water_memory_refusal(list: &HostList, hash: &str) {
    if crate::capture::folder().is_some() && water_program(hash) {
        crate::capture::op(list as *const _ as usize, ||
            format!("water pass {hash} could not bind title address memory"));
    }
}

pub(super) fn probe_scenes(list: &HostList, binding: &Binding, table: u64) {
    let frame = crate::queue::presented();
    if crate::capture::folder().is_none() || !crate::capture::listed(frame + 1) {
        return;
    }
    let Some(addresses) = crate::dxr::native::engine::surface_addresses(binding, table) else {
        tracing::info!(frame, "engine surface scene views unavailable");
        return;
    };
    if crate::dxr::native::engine::published_scenes() {
        crate::dxr::native::engine::sample_surface_readiness(list, &binding.identity, addresses, frame + 1);
    }
    match crate::dxr::native::engine::pin_surface_scenes(list, addresses) {
        Ok(metadata) => tracing::info!(frame, ?addresses, ?metadata, "engine surface scenes pinned"),
        Err(error) => tracing::info!(frame, ?addresses, %error, "engine surface scene generations unavailable"),
    }
}
