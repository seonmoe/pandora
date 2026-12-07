//! SSA boundary for the tagged-hit walk of the near alpha probe. Its
//! class is selected after traversal, using both surviving distances.

use super::*;

pub(crate) struct Tagged {
    pub header: usize,
    pub latch: usize,
    pub exit: usize,
    pub blocks: Vec<usize>,
    pub setup: [Site; 3],
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub initial: [Value; 3],
    pub output: [Value; 3],
    pub material: Site,
    pub scratch: Vec<Value>,
    pub scene: u8,
}

pub(crate) const GATHER_STATE_REGS: [u16; 12] = [6, 5, 7, 11, 14, 15, 16, 17, 22, 23, 24, 29];
pub(crate) const SCREEN_GATHER_REGS: [u16; 11] = [27, 31, 25, 16, 29, 30, 26, 22, 38, 40, 20];

pub(crate) struct ScreenWalk<const N: usize> {
    pub header: usize,
    pub latch: usize,
    pub exit: usize,
    pub blocks: Vec<usize>,
    pub setup: [Site; 3],
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub initial: [Value; N],
    pub output: [Value; N],
    pub scratch: Vec<Value>,
}

pub(crate) struct ScreenGather {
    pub walk: ScreenWalk<{ SCREEN_GATHER_REGS.len() }>,
    pub present: [Value; 2],
    pub material: Site,
    pub resolve: [Site; 8],
    pub resolve_join: Option<ProbeHitJoin>,
    pub special_class_bias: u32,
}

#[derive(Clone, Copy)]
pub(crate) enum ScreenForm { Direct, Binned }

impl ScreenForm {
    pub fn views(self) -> &'static [u32] {
        match self {
            Self::Direct => &[8, 32],
            Self::Binned => &[24, 48],
        }
    }
}

pub(crate) fn screen_form(hash: &str) -> Option<ScreenForm> {
    match hash {
        "0f9382de73901605" | "f76abe011ea678b3" => Some(ScreenForm::Direct),
        "9ac4b1d124bf5473" => Some(ScreenForm::Binned),
        _ => None,
    }
}

fn screen_walk<const N: usize>(p: &Program, region: &Region, offsets: [usize; 6],
    [origin, direction]: [[u16; 3]; 2], words: [u16; N],
) -> Option<ScreenWalk<N>> {
    let [header_at, node_at, exit_at, root, stack, root_copy] = offsets;
    let [(preheader, header)] = *region.entries.as_slice() else { return None };
    let [(latch, exit)] = *region.exits.as_slice() else { return None };
    let [(node_block, node)] = *region.nodes.as_slice() else { return None };
    if p.blocks[header].offset != header_at || p.blocks[node_block].insts[node].machine.offset != node_at
        || p.blocks[exit].offset != exit_at
    {
        return None;
    }
    let setup = [site_at(p, root, "global_load_dword")?, site_at(p, stack, "ds_write_b32")?,
        site_at(p, root_copy, "v_mov_b32")?];
    let seed_edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let output = vector_words(p, latch, words, None)?;
    let scratch = region.live_out.iter().copied().filter(|value| !output.contains(value)).collect();
    Some(ScreenWalk { header, latch, exit, blocks: region.blocks.clone(), setup, output, scratch,
        origin: vector_words(p, header, origin, Some(seed_edge))?,
        direction: vector_words(p, header, direction, Some(seed_edge))?,
        initial: vector_words(p, header, words, Some(seed_edge))?,
    })
}

pub(crate) fn screen(p: &Program, regions: &[Region], form: ScreenForm) -> Option<(ScreenGather, [ScreenWalk<3>; 2])> {
    let [gather, second, third] = regions else { return None };
    let (mut walk, second, third, present, material_at, resolve_at, special_class_bias) = match form {
        ScreenForm::Direct => (
            screen_walk(p, gather, [0x868, 0xad0, 0x12f0, 0x7ec, 0x824, 0x854],
                [[23, 24, 37], [39, 41, 42]], SCREEN_GATHER_REGS)?,
            screen_walk(p, second, [0x1678, 0x18ec, 0x1e00, 0x15e4, 0x1658, 0x1664],
                [[31, 33, 40], [30, 32, 35]], [24, 25, 28])?,
            screen_walk(p, third, [0x1fc8, 0x223c, 0x2750, 0x1f34, 0x1fa8, 0x1fb4],
                [[33, 35, 42], [32, 34, 37]], [26, 27, 30])?,
            [28, 32], 0xf54, [0x13a0, 0x13cc, 0x13fc, 0x1448, 0x1478, 0x14cc, 0x14f8, 0x153c], 1,
        ),
        ScreenForm::Binned => (
            screen_walk(p, gather, [0x8d0, 0xb7c, 0x1430, 0x84c, 0x8b4, 0x8c0],
                [[36, 38, 45], [26, 35, 39]], [28, 29, 27, 20, 31, 30, 32, 22, 21, 19, 25])?,
            screen_walk(p, second, [0x1818, 0x1ab8, 0x2030, 0x1790, 0x17fc, 0x1808],
                [[33, 35, 42], [32, 34, 37]], [26, 27, 30])?,
            screen_walk(p, third, [0x2200, 0x246c, 0x2980, 0x2178, 0x21e4, 0x21f0],
                [[35, 37, 44], [34, 36, 39]], [28, 29, 32])?,
            [33, 34], 0x104c, [0x1508, 0x1534, 0x1568, 0x15b8, 0x15ec, 0x1648, 0x167c, 0x16c8], 0,
        ),
    };
    let present = vector_words(p, walk.latch, present, None)?;
    walk.scratch.retain(|v| !present.contains(v));
    let material = site_at(p, material_at, "buffer_load_dword")?;
    let [Some(a), Some(b), Some(c), Some(d), Some(e), Some(f), Some(g), Some(h)] =
        resolve_at.map(|offset| site_at(p, offset, "global_load_dword")) else { return None };
    Some((ScreenGather { walk, present, material, resolve: [a, b, c, d, e, f, g, h],
        resolve_join: None, special_class_bias }, [second, third]))
}

fn nested_screen_walk<const N: usize>(p: &Program, outer: &Region, inner: &Region,
    [header_at, inner_at, exit_at, join_at]: [usize; 4], [origin, direction]: [[Value; 3]; 2],
    regs: [u16; N], setup: [Site; 3],
) -> Option<(ScreenWalk<N>, usize, usize)> {
    let [(preheader, header)] = *outer.entries.as_slice() else { return None };
    if p.blocks[header].offset != header_at || p.blocks[inner.header].offset != inner_at
        || !outer.blocks.contains(&inner.header)
    {
        return None;
    }
    let &(latch, exit) = outer.exits.iter().find(|&&(_, exit)| p.blocks[exit].offset == exit_at)?;
    let ir::Exit::Jump(join) = p.blocks[exit].exit else { return None };
    if p.blocks[join].offset != join_at {
        return None;
    }
    let seed_edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let exit_edge = p.blocks[join].preds.iter().position(|&b| b == exit)?;
    let initial = vector_words(p, header, regs, Some(seed_edge))?;
    let output = vector_words(p, join, regs, Some(exit_edge))?;
    let mut blocks = outer.blocks.clone();
    for &(_, other) in &outer.exits {
        if other != exit {
            if !matches!(p.blocks[other].exit, ir::Exit::Jump(target) if target == join) {
                return None;
            }
            blocks.push(other);
        }
    }
    blocks.sort_unstable();
    let scratch = outer.live_out.iter().copied().filter(|value| !output.contains(value)).collect();
    Some((ScreenWalk { header, latch, exit, blocks, setup, origin, direction, initial, output, scratch }, join, exit_edge))
}

pub(crate) fn narrow_screen(p: &Program, regions: &[Region])
    -> Option<(ScreenGather, [ScreenWalk<3>; 2], [Site; 4])>
{
    let [gather, gather_inner, second, second_inner, third, third_inner] = regions else { return None };
    let inst = |offset, name| {
        let (block, i) = site_at(p, offset, name)?;
        Some(&p.blocks[block].insts[i])
    };
    let ray = |offsets: [usize; 3], origin: [u16; 3], direction: [u16; 3]| {
        let x = inst(offsets[0], "v_fmac_f32")?;
        let y = inst(offsets[1], "v_fmac_f32")?;
        let z = inst(offsets[2], "v_fmac_f32")?;
        Some([[x.write(Reg::V(origin[0]))?, y.write(Reg::V(origin[1]))?, z.write(Reg::V(origin[2]))?],
            [x.read(Reg::V(direction[0]))?, y.read(Reg::V(direction[1]))?, z.read(Reg::V(direction[2]))?]])
    };
    let occlusion_ray = |origin: [usize; 3], direction: [usize; 3]| {
        Some([[inst(origin[0], "v_fmac_f32")?.read(Reg::V(10))?,
            inst(origin[1], "v_fmac_f32")?.read(Reg::V(12))?, inst(origin[2], "v_fmac_f32")?.read(Reg::V(13))?],
            [inst(direction[0], "v_fmac_f32")?.read(Reg::V(7))?,
            inst(direction[1], "v_fmac_f32")?.read(Reg::V(8))?, inst(direction[2], "v_fmac_f32")?.read(Reg::V(9))?]])
    };
    let setup = |[a, b, c]: [usize; 3]| Some([site_at(p, a, "v_writelane_b32")?,
        site_at(p, b, "v_writelane_b32")?, site_at(p, c, "v_writelane_b32")?]);
    let (mut walk, join, edge) = nested_screen_walk(p, gather, gather_inner, [0x8b0, 0xfb0, 0x1798, 0x17c8],
        ray([0x88c, 0x884, 0x87c], [21, 22, 23], [7, 8, 9])?,
        [29, 30, 27, 15, 32, 31, 28, 26, 35, 36, 24], setup([0x7c8, 0x7d0, 0x7e8])?)?;
    let present = vector_words(p, join, [33, 34], Some(edge))?;
    walk.scratch.retain(|v| !present.contains(v));
    let (second, _, _) = nested_screen_walk(p, second, second_inner, [0x1b50, 0x2240, 0x2710, 0x2720],
        occlusion_ray([0x1e78, 0x1e74, 0x1e8c], [0x1e6c, 0x1e58, 0x1e80])?,
        [26, 27, 32], setup([0x1ad8, 0x1ae0, 0x1ae8])?)?;
    let (third, _, _) = nested_screen_walk(p, third, third_inner, [0x28c0, 0x2fb0, 0x3480, 0x3490],
        occlusion_ray([0x2be8, 0x2be4, 0x2bfc], [0x2bdc, 0x2bc8, 0x2bf0])?,
        [28, 29, 36], setup([0x2848, 0x2850, 0x2858])?)?;
    let [Some(a), Some(b), Some(c), Some(d), Some(e), Some(f), Some(g), Some(h)] =
        [0x1888, 0x18b4, 0x18e8, 0x1930, 0x1964, 0x19b4, 0x19e4, 0x1a24]
            .map(|offset| site_at(p, offset, "global_load_dword")) else { return None };
    let gather = ScreenGather { walk, present, material: site_at(p, 0x135c, "buffer_load_dword")?,
        resolve: [a, b, c, d, e, f, g, h],
        resolve_join: Some(ProbeHitJoin { block: join, traced: p.blocks[join].preds[edge] }),
        special_class_bias: 1 };
    let words = [site_at(p, 0x5f4, "s_buffer_load_dword")?, site_at(p, 0x7fc, "s_load_dword")?,
        site_at(p, 0x1acc, "s_load_dword")?, site_at(p, 0x283c, "s_load_dword")?];
    Some((gather, [second, third], words))
}

#[derive(Clone, Copy)]
pub(crate) enum FarScreenForm { Direct, Binned }

impl FarScreenForm {
    pub fn views(self) -> &'static [u32] {
        match self {
            Self::Direct => &[0, 8, 32],
            Self::Binned => &[8, 24],
        }
    }

    pub fn occlusion_scene(self) -> u8 {
        match self {
            Self::Direct => 2,
            Self::Binned => 0,
        }
    }
}

pub(crate) fn far_screen_form(hash: &str) -> Option<FarScreenForm> {
    match hash {
        "ca91c1392fd098a4" | "d5f6125b52723fc9" => Some(FarScreenForm::Direct),
        "f22a76fcb967ee59" => Some(FarScreenForm::Binned),
        _ => None,
    }
}

pub(crate) struct FarGather<const N: usize> {
    pub walk: ScreenWalk<0>,
    pub words: [Option<(Value, Value)>; N],
    pub present: [Value; 2],
    pub material: Site,
    pub scene: u8,
}

pub(crate) struct FarResolve {
    pub join: usize,
    pub retry_edge: usize,
    pub far_exit: usize,
    pub near: Option<(usize, [Site; 8])>,
    pub far: [Site; 8],
    pub nested: Option<[ProbeHitJoin; 3]>,
}

#[derive(Clone, Copy)]
pub(crate) struct ProbeHitJoin {
    pub block: usize,
    pub traced: usize,
}

const UNUSED: u16 = u16::MAX;

fn narrow_far_gather(p: &Program, [outer, inner]: [&Region; 2], edges: [usize; 4],
    ray: [[Value; 3]; 2], registers: [u16; SCREEN_GATHER_REGS.len()], present: [u16; 2],
    setup: [Site; 3], material: usize, scene: u8,
) -> Option<(FarGather<{ SCREEN_GATHER_REGS.len() }>, ProbeHitJoin)> {
    let (mut walk, join, edge) = nested_screen_walk(p, outer, inner, edges, ray, [], setup)?;
    let [(preheader, header)] = *outer.entries.as_slice() else { return None };
    let seed_edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let mut words = [None; SCREEN_GATHER_REGS.len()];
    for (pair, reg) in words.iter_mut().zip(registers) {
        if reg != UNUSED {
            let [initial] = vector_words(p, header, [reg], Some(seed_edge))?;
            let [output] = vector_words(p, join, [reg], Some(edge))?;
            *pair = Some((initial, output));
        }
    }
    let present = vector_words(p, join, present, Some(edge))?;
    walk.scratch.retain(|v| !present.contains(v) && !words.iter().flatten().any(|&(_, output)| v == &output));
    let hit = ProbeHitJoin { block: join, traced: walk.exit };
    Some((FarGather { walk, words, present, material: site_at(p, material, "buffer_load_dword")?, scene }, hit))
}

pub(crate) fn narrow_far_screen(p: &Program, regions: &[Region])
    -> Option<([FarGather<{ SCREEN_GATHER_REGS.len() }>; 3], [ScreenWalk<3>; 2], FarResolve, [Site; 6])>
{
    let [near, near_inner, far, far_inner, retry, retry_inner, second, second_inner, third, third_inner] = regions
        else { return None };
    let ray = |offset, origin: [u16; 3]| {
        let (b, i) = site_at(p, offset, "image_bvh_intersect_ray")?;
        let inst = &p.blocks[b].insts[i];
        Some([[inst.read(Reg::V(origin[0]))?, inst.read(Reg::V(origin[1]))?, inst.read(Reg::V(origin[2]))?],
            [inst.read(Reg::V(7))?, inst.read(Reg::V(8))?, inst.read(Reg::V(9))?]])
    };
    // The outer opcode names world-space operands. The inner opcode
    // reads their console instance-space equivalents.
    let setup = |[a, b, c]: [usize; 3]| Some([site_at(p, a, "v_writelane_b32")?,
        site_at(p, b, "v_writelane_b32")?, site_at(p, c, "v_writelane_b32")?]);
    let (near, near_hit) = narrow_far_gather(p, [near, near_inner], [0x8a8, 0xfa8, 0x1668, 0x1680],
        ray(0x900, [22, 23, 24])?, [27, 29, 28, 25, 35, UNUSED, 17, UNUSED, UNUSED, UNUSED, 32],
        [30, 31], setup([0x7f8, 0x800, 0x808])?, 0x1358, 0)?;
    let (far, far_hit) = narrow_far_gather(p, [far, far_inner], [0x1ba8, 0x22a8, 0x2a90, 0x2ac0],
        ray(0x1c00, [18, 19, 20])?, [31, 34, 37, 26, 30, 32, 29, 23, 24, 40, 39],
        [33, 35], setup([0x1ae8, 0x1af4, 0x1b0c])?, 0x2654, 1)?;
    let (retry, retry_hit) = narrow_far_gather(p, [retry, retry_inner], [0x2be8, 0x32d8, 0x3990, 0x39a0],
        ray(0x2c40, [18, 19, 20])?, [31, 34, 25, 24, 30, 32, 29, 23, UNUSED, UNUSED, UNUSED],
        [33, 35], setup([0x2b74, 0x2b7c, 0x2b84])?, 0x3684, 0)?;
    let (second, _, _) = nested_screen_walk(p, second, second_inner, [0x3d38, 0x4428, 0x48f8, 0x4908],
        ray(0x3d90, [10, 12, 13])?, [16, 28, 35], setup([0x3cc0, 0x3cc8, 0x3cd0])?)?;
    let (third, _, _) = nested_screen_walk(p, third, third_inner, [0x4ab0, 0x51a0, 0x5670, 0x5680],
        ray(0x4b08, [10, 12, 13])?, [28, 29, 32], setup([0x4a38, 0x4a40, 0x4a48])?)?;
    let ir::Exit::Jump(join) = p.blocks[retry_hit.block].exit else { return None };
    if p.blocks[join].offset != 0x39b0 || !p.blocks[join].preds.contains(&far_hit.block) {
        return None;
    }
    let resolve = FarResolve { join, retry_edge: retry_hit.block, far_exit: far.walk.exit,
        near: Some((near.walk.exit, hit_loads(p, [0x172c, 0x1758, 0x178c, 0x17d4, 0x1808, 0x1850, 0x1884, 0x18c4])?)),
        far: hit_loads(p, [0x3a68, 0x3a94, 0x3ac8, 0x3b10, 0x3b44, 0x3b90, 0x3bc4, 0x3c04])?,
        nested: Some([near_hit, far_hit, retry_hit]),
    };
    let words = [site_at(p, 0x608, "s_buffer_load_dword")?, site_at(p, 0x7f0, "s_load_dword")?,
        site_at(p, 0x1b20, "s_load_dword")?, site_at(p, 0x2b6c, "s_load_dword")?,
        site_at(p, 0x3cb4, "s_load_dword")?, site_at(p, 0x4a2c, "s_load_dword")?];
    Some(([near, far, retry], [second, third], resolve, words))
}

fn far_gather<const N: usize>(p: &Program, region: &Region, offsets: [usize; 6], ray: [[u16; 3]; 2],
    registers: [u16; N], present: [u16; 2], material: usize, scene: u8,
) -> Option<FarGather<N>> {
    let mut walk = screen_walk(p, region, offsets, ray, [])?;
    let [(preheader, header)] = *region.entries.as_slice() else { return None };
    let seed_edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let mut words = [None; N];
    for (pair, reg) in words.iter_mut().zip(registers) {
        if reg == UNUSED {
            continue;
        }
        let [initial] = vector_words(p, walk.header, [reg], Some(seed_edge))?;
        let [output] = vector_words(p, walk.latch, [reg], None)?;
        *pair = Some((initial, output));
    }
    let present = vector_words(p, walk.latch, present, None)?;
    walk.scratch.retain(|v| !present.contains(v) && !words.iter().flatten().any(|&(_, output)| v == &output));
    Some(FarGather { walk, words, present, material: site_at(p, material, "buffer_load_dword")?, scene })
}

fn far_resolve(p: &Program, [near_exit, far_exit, retry_edge]: [usize; 3],
    join_at: usize, near_sites: [usize; 8], far_sites: [usize; 8],
) -> Option<FarResolve> {
    let ir::Exit::Jump(join) = p.blocks[retry_edge].exit else { return None };
    if p.blocks[join].offset != join_at || !p.blocks[join].preds.contains(&far_exit) {
        return None;
    }
    Some(FarResolve { join, retry_edge, far_exit, near: Some((near_exit, hit_loads(p, near_sites)?)),
        far: hit_loads(p, far_sites)?, nested: None })
}

pub(crate) fn far_screen(p: &Program, regions: &[Region], form: FarScreenForm)
    -> Option<([FarGather<{ SCREEN_GATHER_REGS.len() }>; 3], [ScreenWalk<3>; 2], FarResolve)>
{
    let [near, far, retry, second, third] = regions else { return None };
    // The near walk and the sphere entry retry share one scene. The
    // unshifted far walk can hand its payload directly to the second resolve.
    let (near, far, retry, second, third, join_at, near_sites, far_sites) = match form {
        FarScreenForm::Direct => (
            far_gather(p, near, [0x868, 0xad0, 0x11c8, 0x798, 0x848, 0x854],
                [[30, 32, 38], [23, 29, 33]], [14, 24, 25, 18, UNUSED, UNUSED, 26, UNUSED, 21, UNUSED, 22],
                [27, 28], 0xf50, 0)?,
            far_gather(p, far, [0x16f8, 0x1950, 0x2170, 0x167c, 0x16dc, 0x16e8],
                [[26, 39, 40], [41, 42, 43]], [30, 31, 34, 23, 29, 28, 27, 20, 21, 47, 24],
                [32, 33], 0x1dd4, 1)?,
            far_gather(p, retry, [0x22a8, 0x2500, 0x2c00, 0x2240, 0x228c, 0x2298],
                [[26, 34, 40], [41, 42, 43]], [30, 31, 23, UNUSED, 29, 28, 27, 20, 21, UNUSED, UNUSED],
                [32, 33], 0x2984, 0)?,
            screen_walk(p, second, [0x2fb0, 0x321c, 0x3730, 0x2f1c, 0x2f90, 0x2f9c],
                [[32, 34, 41], [31, 33, 36]], [25, 26, 29])?,
            screen_walk(p, third, [0x38f8, 0x3b64, 0x4078, 0x3864, 0x38d8, 0x38e4],
                [[34, 36, 43], [33, 35, 38]], [27, 28, 31])?,
            0x2c1c, [0x1264, 0x1290, 0x12c0, 0x130c, 0x133c, 0x1388, 0x13bc, 0x13fc],
            [0x2cd0, 0x2cfc, 0x2d30, 0x2d78, 0x2dac, 0x2df8, 0x2e2c, 0x2e6c],
        ),
        FarScreenForm::Binned => (
            far_gather(p, near, [0x8b0, 0xb1c, 0x1210, 0x7e8, 0x890, 0x89c],
                [[33, 35, 41], [26, 32, 36]], [17, 27, 28, 21, UNUSED, UNUSED, 29, UNUSED, 24, UNUSED, 25],
                [30, 31], 0xf98, 0)?,
            far_gather(p, far, [0x1738, 0x1994, 0x21b0, 0x16c4, 0x171c, 0x1728],
                [[29, 42, 43], [44, 45, 46]], [33, 34, 37, 15, 32, 31, 30, 23, 24, 50, 27],
                [35, 36], 0x1e14, 1)?,
            far_gather(p, retry, [0x22e8, 0x2544, 0x2c40, 0x2280, 0x22cc, 0x22d8],
                [[29, 37, 43], [44, 45, 46]], [33, 34, 26, UNUSED, 32, 31, 30, 23, 24, UNUSED, UNUSED],
                [35, 36], 0x29c4, 0)?,
            screen_walk(p, second, [0x2ff0, 0x329c, 0x3818, 0x2f6c, 0x2fd4, 0x2fe0],
                [[34, 36, 43], [33, 35, 38]], [16, 28, 31])?,
            screen_walk(p, third, [0x39f8, 0x3ca4, 0x4220, 0x3974, 0x39dc, 0x39e8],
                [[36, 38, 45], [35, 37, 40]], [28, 30, 33])?,
            0x2c5c, [0x12ac, 0x12d8, 0x1308, 0x1354, 0x1384, 0x13d0, 0x1404, 0x1444],
            [0x2d10, 0x2d3c, 0x2d70, 0x2db8, 0x2dec, 0x2e38, 0x2e6c, 0x2eac],
        ),
    };
    let resolve = far_resolve(p, [near.walk.exit, far.walk.exit, retry.walk.exit], join_at, near_sites, far_sites)?;
    Some(([near, far, retry], [second, third], resolve))
}

pub(crate) fn far_alpha(p: &Program, regions: &[Region])
    -> Option<([FarGather<{ GATHER_STATE_REGS.len() }>; 3], Tagged, FarResolve)>
{
    let [near, far, retry, tagged] = regions else { return None };
    let near = far_gather(p, near, [0x518, 0x780, 0xef0, 0x470, 0x4f8, 0x504],
        [[25, 27, 30], [24, 26, 28]], [6, 5, 11, 10, 17, UNUSED, UNUSED, 16, UNUSED, 20, UNUSED, 23],
        [15, 18], 0xc00, 0)?;
    let far = far_gather(p, far, [0x1418, 0x1670, 0x1ee8, 0x1360, 0x13f8, 0x1404],
        [[33, 35, 37], [31, 34, 36]], [6, 5, 28, 16, 17, 21, 11, 20, 15, 24, 26, 32],
        [22, 23], 0x1aec, 1)?;
    let retry = far_gather(p, retry, [0x2020, 0x2278, 0x29e0, 0x1fb0, 0x2004, 0x2010],
        [[37, 38, 39], [40, 41, 42]], [6, 5, 27, UNUSED, 17, 21, 11, 20, 15, 24, UNUSED, UNUSED],
        [22, 23], 0x26f4, 0)?;
    let resolve = far_resolve(p, [near.walk.exit, far.walk.exit, retry.walk.exit], 0x29f8,
        [0x0f84, 0x0fb0, 0x0fe0, 0x1028, 0x1058, 0x109c, 0x10cc, 0x1114],
        [0x2aa0, 0x2acc, 0x2afc, 0x2b44, 0x2b74, 0x2bc4, 0x2bf0, 0x2c38])?;
    let walk = screen_walk(p, tagged, [0x3a58, 0x3cb8, 0x4348, 0x39cc, 0x3a38, 0x3a44],
        [[26, 27, 29], [13, 8, 28]], [4, 9, 25])?;
    let tagged = Tagged { header: walk.header, latch: walk.latch, exit: walk.exit, blocks: walk.blocks,
        setup: walk.setup, origin: walk.origin, direction: walk.direction, initial: walk.initial, output: walk.output,
        material: site_at(p, 0x40f0, "buffer_load_dword")?, scratch: walk.scratch, scene: 1 };
    Some(([near, far, retry], tagged, resolve))
}

pub(crate) struct PlanarWalk {
    pub walk: ScreenWalk<3>,
    pub material: Site,
    pub scene: u8,
}

pub(crate) type MaterialGather = FarGather<{ GATHER_STATE_REGS.len() }>;

pub(crate) struct IndirectGather {
    pub gather: MaterialGather,
    pub resolve: [Site; 8],
}

#[derive(Clone, Copy)]
pub(crate) enum NearIndirectForm { Irradiance, Primary }

pub(crate) fn near_indirect_form(hash: &str) -> Option<NearIndirectForm> {
    match hash {
        "a74a0746279f960d" => Some(NearIndirectForm::Irradiance),
        "aeb93e0888250bd3" => Some(NearIndirectForm::Primary),
        _ => None,
    }
}

/// Both gathers resolve a hit independently. The final ray only retains
/// the nearest distance on each face, as the screen probe does.
pub(crate) fn near_indirect(p: &Program, regions: &[Region], form: NearIndirectForm)
    -> Option<([IndirectGather; 2], ScreenWalk<3>)>
{
    let [first, second, occlusion] = regions else { return None };
    let (first, second, occlusion, first_sites, second_sites) = match form {
        NearIndirectForm::Irradiance => (
            far_gather(p, first, [0x8c0, 0xb28, 0x13a0, 0x7d4, 0x86c, 0x878],
                [[30, 32, 35], [29, 31, 33]], [23, 22, 5, 6, 17, 18, 11, 24, 16, 20, 26, 28],
                [15, 19], 0xfa4, 0)?,
            far_gather(p, second, [0x1918, 0x1b80, 0x23f8, 0x1864, 0x18f8, 0x1904],
                [[37, 39, 46], [36, 38, 40]], [23, 22, 5, 29, 17, 19, 18, 24, 30, 31, 33, 35],
                [15, 20], 0x1ffc, 0)?,
            screen_walk(p, occlusion, [0x38d0, 0x3b38, 0x4050, 0x3890, 0x38b4, 0x38c0],
                [[32, 34, 41], [31, 33, 36]], [23, 24, 28])?,
            [0x144c, 0x1478, 0x14a8, 0x14f0, 0x1520, 0x1568, 0x1598, 0x15e0],
            [0x24a4, 0x24d0, 0x2500, 0x2548, 0x2578, 0x25c0, 0x25f0, 0x2638],
        ),
        NearIndirectForm::Primary => (
            far_gather(p, first, [0x9a8, 0xc10, 0x1488, 0x8bc, 0x954, 0x960],
                [[29, 31, 34], [28, 30, 32]], [21, 20, 10, 11, 16, 17, 13, 22, 15, 19, 25, 27],
                [14, 18], 0x108c, 0)?,
            far_gather(p, second, [0x1a00, 0x1c68, 0x24e0, 0x1948, 0x19e0, 0x19ec],
                [[36, 38, 45], [34, 37, 39]], [21, 20, 10, 15, 16, 18, 17, 22, 29, 30, 31, 35],
                [14, 23], 0x20e4, 0)?,
            screen_walk(p, occlusion, [0x4070, 0x42d8, 0x47f0, 0x4030, 0x4054, 0x4060],
                [[30, 32, 39], [29, 31, 34]], [21, 22, 26])?,
            [0x1534, 0x1560, 0x1590, 0x15d8, 0x1608, 0x1650, 0x1680, 0x16c8],
            [0x258c, 0x25b8, 0x25e8, 0x2630, 0x2660, 0x26a8, 0x26d8, 0x2720],
        ),
    };
    let attach = |gather, sites| Some(IndirectGather { gather, resolve: hit_loads(p, sites)? });
    Some(([attach(first, first_sites)?, attach(second, second_sites)?], occlusion))
}

pub(crate) fn far_indirect_form(hash: &str) -> Option<NearIndirectForm> {
    match hash {
        "b58eb3ca6ee46427" => Some(NearIndirectForm::Irradiance),
        "3592426e3e9142d8" => Some(NearIndirectForm::Primary),
        _ => None,
    }
}

/// Three gathers resolve locally. The two other gathers can retry from
/// the sphere entry. Their two resolve blocks select the same path for
/// the native identity fields as for the original distance and weights.
pub(crate) fn far_indirect(p: &Program, regions: &[Region], form: NearIndirectForm)
    -> Option<([MaterialGather; 7], ScreenWalk<3>, [[Site; 8]; 3], [FarResolve; 2])>
{
    let [first, second, third, near_a, near_b, retry_a, occlusion, retry_b] = regions else { return None };
    let (gathers, occlusion, loads) = match form {
        NearIndirectForm::Irradiance => (
            [
                far_gather(p, first, [0xd80, 0xfe8, 0x1860, 0x7f0, 0x888, 0x894],
                    [[31, 33, 36], [30, 32, 34]], [13, 14, 21, 11, 25, 16, 20, 12, 24, 17, 26, 29],
                    [22, 23], 0x1464, 1)?,
                far_gather(p, second, [0x1b38, 0x1da0, 0x2510, 0xa54, 0xadc, 0xae8],
                    [[27, 29, 32], [26, 28, 30]], [13, 14, 21, 11, 16, UNUSED, UNUSED, 12, UNUSED, 22, UNUSED, 25],
                    [15, 17], 0x2220, 0)?,
                far_gather(p, third, [0x2a68, 0x2cd0, 0x3440, 0x29d4, 0x2a4c, 0x2a58],
                    [[33, 35, 42], [32, 34, 36]], [13, 14, 18, 25, 23, UNUSED, UNUSED, 12, UNUSED, 26, UNUSED, 31],
                    [21, 22], 0x3150, 0)?,
                far_gather(p, near_a, [0x3970, 0x3bc8, 0x4440, 0x38c8, 0x3954, 0x3960],
                    [[41, 43, 47], [40, 42, 45]], [13, 14, 37, 34, 25, 26, 27, 12, 22, 32, 35, 44],
                    [21, 31], 0x4044, 1)?,
                far_gather(p, near_b, [0x4570, 0x47c8, 0x5040, 0xc64, 0xcfc, 0xd08],
                    [[34, 37, 40], [33, 35, 39]], [13, 14, 29, 23, 25, 20, 16, 12, 15, 27, 31, 38],
                    [21, 26], 0x4c44, 1)?,
                far_gather(p, retry_a, [0x5178, 0x53d0, 0x5b38, 0x44f4, 0x4550, 0x455c],
                    [[37, 39, 40], [41, 42, 43]], [13, 14, 18, UNUSED, 25, 26, 27, 12, 22, 32, UNUSED, UNUSED],
                    [21, 31], 0x584c, 0)?,
                far_gather(p, retry_b, [0x84f0, 0x8748, 0x8eb0, 0x50f8, 0x5158, 0x5168],
                    [[35, 36, 37], [38, 39, 40]], [13, 14, 30, UNUSED, 25, 20, 16, 12, 15, 27, UNUSED, UNUSED],
                    [21, 26], 0x8bc4, 0)?,
            ],
            screen_walk(p, occlusion, [0x7050, 0x72b8, 0x77d0, 0x7010, 0x7034, 0x7040],
                [[33, 35, 42], [32, 34, 37]], [18, 19, 29])?,
            [
                [0x190c, 0x1938, 0x1968, 0x19b0, 0x19e0, 0x1a28, 0x1a50, 0x1aa0],
                [0x25a4, 0x25d0, 0x2600, 0x2648, 0x2678, 0x26c0, 0x26f0, 0x2734],
                [0x34d4, 0x3500, 0x3530, 0x3578, 0x35a8, 0x35ec, 0x3618, 0x3664],
                [0x5bf8, 0x5c24, 0x5c54, 0x5c9c, 0x5ccc, 0x5d18, 0x5d48, 0x5d90],
                [0x8f70, 0x8f9c, 0x8fcc, 0x9014, 0x9044, 0x9090, 0x90c4, 0x9108],
            ],
        ),
        NearIndirectForm::Primary => (
            [
                far_gather(p, first, [0xe60, 0x10c8, 0x1940, 0x8d8, 0x96c, 0x978],
                    [[30, 32, 35], [29, 31, 33]], [13, 14, 20, 11, 24, 19, 15, 12, 23, 26, 16, 28],
                    [21, 22], 0x1544, 1)?,
                far_gather(p, second, [0x1c18, 0x1e80, 0x25f0, 0xb38, 0xbc0, 0xbcc],
                    [[26, 28, 31], [25, 27, 29]], [13, 14, 20, 10, 15, UNUSED, UNUSED, 12, UNUSED, 21, UNUSED, 24],
                    [11, 16], 0x2300, 0)?,
                far_gather(p, third, [0x2b48, 0x2db0, 0x3520, 0x2ab4, 0x2b2c, 0x2b38],
                    [[32, 34, 41], [31, 33, 35]], [13, 14, 17, 24, 22, UNUSED, UNUSED, 12, UNUSED, 25, UNUSED, 30],
                    [20, 21], 0x3230, 0)?,
                far_gather(p, near_a, [0x3a50, 0x3ca8, 0x4520, 0x39a8, 0x3a34, 0x3a40],
                    [[40, 43, 46], [39, 41, 45]], [13, 14, 36, 33, 24, 26, 25, 12, 21, 31, 37, 42],
                    [20, 30], 0x4124, 1)?,
                far_gather(p, near_b, [0x4650, 0x48a8, 0x5120, 0xd48, 0xde0, 0xdec],
                    [[33, 36, 39], [32, 35, 37]], [13, 14, 28, 22, 24, 15, 19, 12, 11, 26, 16, 34],
                    [20, 25], 0x4d24, 1)?,
                far_gather(p, retry_a, [0x5258, 0x54b0, 0x5c18, 0x45d4, 0x4630, 0x463c],
                    [[36, 38, 39], [40, 41, 42]], [13, 14, 17, UNUSED, 24, 26, 25, 12, 21, 31, UNUSED, UNUSED],
                    [20, 30], 0x592c, 0)?,
                far_gather(p, retry_b, [0x8d28, 0x8f80, 0x96e8, 0x51d8, 0x5238, 0x5248],
                    [[34, 35, 36], [37, 38, 39]], [13, 14, 29, UNUSED, 24, 15, 19, 12, 11, 26, UNUSED, UNUSED],
                    [20, 25], 0x93fc, 0)?,
            ],
            screen_walk(p, occlusion, [0x77e8, 0x7a50, 0x7f68, 0x779c, 0x77c8, 0x77d4],
                [[31, 33, 40], [30, 32, 35]], [14, 17, 19])?,
            [
                [0x19ec, 0x1a18, 0x1a48, 0x1a90, 0x1ac0, 0x1b08, 0x1b3c, 0x1b80],
                [0x2684, 0x26b0, 0x26e0, 0x2728, 0x2758, 0x27a0, 0x27d0, 0x2814],
                [0x35b4, 0x35e0, 0x3610, 0x3658, 0x3688, 0x36cc, 0x36f8, 0x3744],
                [0x5cd8, 0x5d04, 0x5d34, 0x5d7c, 0x5dac, 0x5df8, 0x5e2c, 0x5e70],
                [0x97a8, 0x97d4, 0x9804, 0x984c, 0x987c, 0x98c8, 0x98f4, 0x9940],
            ],
        ),
    };
    let [a, b, c, d, e] = loads.map(|offsets| hit_loads(p, offsets));
    let paired = |first: usize, retry: usize, far: [Site; 8]| {
        let ir::Exit::Jump(join) = p.blocks[retry].exit else { return None };
        if !p.blocks[join].preds.contains(&first) {
            return None;
        }
        Some(FarResolve { join, retry_edge: retry, far_exit: first, near: None, far, nested: None })
    };
    let pair_a = paired(gathers[3].walk.exit, gathers[5].walk.exit, d?)?;
    let pair_b = paired(gathers[4].walk.exit, gathers[6].walk.exit, e?)?;
    Some((gathers, occlusion, [a?, b?, c?], [pair_a, pair_b]))
}

fn hit_loads(p: &Program, offsets: [usize; 8]) -> Option<[Site; 8]> {
    let [Some(a), Some(b), Some(c), Some(d), Some(e), Some(f), Some(g), Some(h)] =
        offsets.map(|offset| site_at(p, offset, "global_load_dword")) else { return None };
    Some([a, b, c, d, e, f, g, h])
}

pub(crate) struct PlanarResolve {
    pub budget: Site,
    pub loads: [(Site, Option<Value>); 4],
}

/// The planar resolve needs the hit distance and the selected triangle's
/// authored ordinal. Carry the ordinal through the same far/retry phi as
/// the packed instance reference, using its low bit for the presence test.
pub(crate) fn planar(p: &Program, regions: &[Region]) -> Option<([PlanarWalk; 3], PlanarResolve)> {
    let [near, far, retry] = regions else { return None };
    let near = screen_walk(p, near, [0xb98, 0xe00, 0x1468, 0xafc, 0xb78, 0xb84],
        [[20, 22, 23], [24, 25, 32]], [15, 16, 18])?;
    let far = screen_walk(p, far, [0x1728, 0x1980, 0x1fe8, 0x16e0, 0x1708, 0x1714],
        [[25, 27, 28], [29, 30, 32]], [23, 16, 19])?;
    let retry = screen_walk(p, retry, [0x2108, 0x2360, 0x29c8, 0x208c, 0x20e8, 0x20f4],
        [[25, 26, 27], [28, 29, 30]], [15, 16, 19])?;
    let near_payload = near.output[2];
    let ir::Exit::Jump(join) = p.blocks[retry.exit].exit else { return None };
    if p.blocks[join].offset != 0x29d8 || !p.blocks[join].preds.contains(&far.exit) {
        return None;
    }
    let [far_payload] = vector_words(p, join, [19], None)?;
    let resolve = PlanarResolve {
        budget: site_at(p, 0x940, "s_buffer_load_dword")?,
        loads: [
            (site_at(p, 0x14f0, "global_load_dword")?, None),
            (site_at(p, 0x1520, "global_load_dword")?, Some(near_payload)),
            (site_at(p, 0x2a68, "global_load_dword")?, None),
            (site_at(p, 0x2a9c, "global_load_dword")?, Some(far_payload)),
        ],
    };
    let walks = [
        PlanarWalk { walk: near, material: site_at(p, 0x1260, "buffer_load_dword")?, scene: 0 },
        PlanarWalk { walk: far, material: site_at(p, 0x1de0, "buffer_load_dword")?, scene: 1 },
        PlanarWalk { walk: retry, material: site_at(p, 0x27c0, "buffer_load_dword")?, scene: 0 },
    ];
    Some((walks, resolve))
}

pub(crate) struct Gather {
    pub header: usize,
    pub latch: usize,
    pub exit: usize,
    pub blocks: Vec<usize>,
    pub setup: [Site; 3],
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub initial: [Value; GATHER_STATE_REGS.len()],
    pub output: [Value; GATHER_STATE_REGS.len()],
    pub present: [Value; 2],
    pub scratch: Vec<Value>,
    pub material: Site,
    pub resolve: [Site; 8],
}

pub(crate) const DEFERRED_REGS: [u16; 4] = [17, 18, 19, 20];

pub(crate) struct Deferred {
    pub header: usize,
    pub latch: usize,
    pub exit: usize,
    pub blocks: Vec<usize>,
    pub setup: Vec<Site>,
    pub root_test: Option<Site>,
    pub origin: [Value; 3],
    pub direction: [Value; 3],
    pub initial: [Value; DEFERRED_REGS.len()],
    pub output: [Value; DEFERRED_REGS.len()],
    pub present: [Value; 2],
    pub scratch: Vec<Value>,
    pub resolve: [Site; 5],
}

#[derive(Clone, Copy)]
pub(crate) enum DeferredForm { MixedWave32, Shared, Nested }

pub(crate) fn deferred_form(hash: &str) -> Option<DeferredForm> {
    match hash {
        "645f920002a6a43f" => Some(DeferredForm::MixedWave32),
        "be1e7049f0bd75d0" | "c44697c4f620d86e" => Some(DeferredForm::Shared),
        "47c46db387f30d7e" => Some(DeferredForm::Nested),
        _ => None,
    }
}

pub(crate) fn deferred(p: &Program, regions: &[Region], form: DeferredForm) -> Option<Deferred> {
    let (header_at, node_at, exit_at, stack, root_copy, resolve_delta) = match form {
        DeferredForm::MixedWave32 => (0x708, 0x984, 0xea8, 0x6d0, 0x6f8, 0),
        DeferredForm::Shared => (0x710, 0x988, 0xeb0, 0x6d8, 0x700, 8),
        DeferredForm::Nested => return deferred_nested(p, regions),
    };
    let [region] = regions else { return None };
    let [(preheader, header)] = *region.entries.as_slice() else { return None };
    let [(latch, exit)] = *region.exits.as_slice() else { return None };
    let [(node_block, node)] = *region.nodes.as_slice() else { return None };
    if p.blocks[header].offset != header_at || p.blocks[node_block].insts[node].machine.offset != node_at
        || p.blocks[exit].offset != exit_at || p.blocks[preheader].offset != 0x610
    {
        return None;
    }
    let setup = vec![site_at(p, 0x6b4, "global_load_dword")?, site_at(p, stack, "ds_write_b32")?,
        site_at(p, root_copy, "v_mov_b32")?];
    let seed_edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let output = vector_words(p, latch, DEFERRED_REGS, None)?;
    let present = vector_words(p, latch, [21, 22], None)?;
    let scratch = region.live_out.iter().copied()
        .filter(|value| !output.contains(value) && !present.contains(value)).collect();
    let resolve = [0xf44, 0xf74, 0xfbc, 0xfe8, 0x1034]
        .map(|offset| site_at(p, offset + resolve_delta, "global_load_dword"));
    let [Some(a), Some(b), Some(c), Some(d), Some(e)] = resolve else { return None };
    Some(Deferred {
        header, latch, exit, blocks: region.blocks.clone(), setup, root_test: None, output, present, scratch,
        origin: vector_words(p, header, [28, 29, 30], Some(seed_edge))?,
        direction: vector_words(p, header, [31, 32, 33], Some(seed_edge))?,
        initial: vector_words(p, header, DEFERRED_REGS, Some(seed_edge))?,
        resolve: [a, b, c, d, e],
    })
}

/// The narrow reader has an outer instance loop with a BLAS loop inside.
/// Three arms deliver the same payload. Keep the final exit predecessor
/// so the path that bypasses tracing still reaches the original join.
fn deferred_nested(p: &Program, regions: &[Region]) -> Option<Deferred> {
    let [outer, inner] = regions else { return None };
    let [(preheader, header)] = *outer.entries.as_slice() else { return None };
    if p.blocks[header].offset != 0x6f8 || p.blocks[inner.header].offset != 0xde0
        || p.blocks[preheader].offset != 0x684 || !outer.blocks.contains(&inner.header)
    {
        return None;
    }
    let [(latch_a, edge_a), (latch_b, edge_b), (latch, exit)] = *outer.exits.as_slice() else { return None };
    if [latch_a, latch_b, latch].map(|b| p.blocks[b].offset) != [0xce8, 0x124c, 0x1268]
        || [edge_a, edge_b, exit].map(|b| p.blocks[b].offset) != [0xcf0, 0x1260, 0x1278]
    {
        return None;
    }
    let ir::Exit::Jump(join) = p.blocks[exit].exit else { return None };
    let exit_edge = p.blocks[join].preds.iter().position(|&b| b == exit)?;
    let output = vector_words(p, join, [12, 15, 14, 16], Some(exit_edge))?;
    let present = vector_words(p, join, [19, 22], Some(exit_edge))?;
    let scratch = outer.live_out.iter().copied()
        .filter(|value| !output.contains(value) && !present.contains(value)).collect();
    let mut blocks = outer.blocks.clone();
    blocks.extend([edge_a, edge_b]);
    blocks.sort_unstable();
    let setup = Vec::new();
    let root_test = Some(site_at(p, 0x664, "s_load_dword")?);
    let write = |offset, reg| {
        let (b, i) = site_at(p, offset, "v_fmac_f32")?;
        p.blocks[b].insts[i].write(Reg::V(reg))
    };
    let [Some(a), Some(b), Some(c), Some(d), Some(e)] = [0x1334, 0x1364, 0x13ac, 0x13d0, 0x1420]
        .map(|offset| site_at(p, offset, "global_load_dword")) else { return None };
    let instruction = |offset, name| {
        let (block, i) = site_at(p, offset, name)?;
        Some(&p.blocks[block].insts[i])
    };
    let distance = instruction(0x628, "v_cndmask_b32")?.write(Reg::V(12))?;
    let zero = instruction(0x684, "v_mov_b32")?.write(Reg::V(25))?;
    Some(Deferred {
        header, latch, exit, blocks, setup, root_test, output, present, scratch,
        origin: [write(0x6d8, 21)?, write(0x6d0, 23)?, write(0x6c4, 24)?],
        direction: [instruction(0x6d8, "v_fmac_f32")?.read(Reg::V(2))?,
            instruction(0x6d0, "v_fmac_f32")?.read(Reg::V(4))?, instruction(0x6c4, "v_fmac_f32")?.read(Reg::V(3))?],
        initial: [distance, zero, zero, zero], resolve: [a, b, c, d, e],
    })
}

fn site_at(p: &Program, offset: usize, name: &str) -> Option<Site> {
    p.blocks.iter().enumerate().find_map(|(b, block)| {
        block.insts.iter().position(|inst| inst.machine.offset == offset && inst.name() == name)
            .map(|i| (b, i))
    })
}

fn vector_words<const N: usize>(p: &Program, block: usize, regs: [u16; N], edge: Option<usize>) -> Option<[Value; N]> {
    let mut result = [Value(0); N];
    for (out, reg) in result.iter_mut().zip(regs) {
        let phi = p.blocks[block].phis.iter().find(|phi| phi.reg == Reg::V(reg))?;
        *out = edge.map_or(phi.value, |i| phi.args[i]);
    }
    Some(result)
}

/// Keep the material resolve's control flow and replace its node reads
/// with the identity of the selected native triangle. The program uses
/// the old pointers for presence tests and to address these eight reads.
pub(crate) fn gather(p: &Program, regions: &[Region]) -> Option<Gather> {
    let region = regions.iter().find(|region| p.blocks[region.header].offset == 0x520)?;
    let [(preheader, header)] = *region.entries.as_slice() else { return None };
    let [(latch, exit)] = *region.exits.as_slice() else { return None };
    let [(node_block, node)] = *region.nodes.as_slice() else { return None };
    if p.blocks[node_block].insts[node].machine.offset != 0x788
        || p.blocks[exit].offset != 0x1000 || p.blocks[preheader].offset != 0x438
    {
        return None;
    }
    let setup = [site_at(p, 0x468, "global_load_dword")?, site_at(p, 0x500, "ds_write_b32")?,
        site_at(p, 0x50c, "v_mov_b32")?];
    let material = site_at(p, 0xc04, "buffer_load_dword")?;
    let seed_edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    let output = vector_words(p, latch, GATHER_STATE_REGS, None)?;
    let present = vector_words(p, latch, [13, 18], None)?;
    let scratch = region.live_out.iter().copied()
        .filter(|value| !output.contains(value) && !present.contains(value)).collect();
    let resolve = [0x1098, 0x10d8, 0x1108, 0x1150, 0x1180, 0x11d0, 0x11f0, 0x1238]
        .map(|offset| site_at(p, offset, "global_load_dword"));
    let [Some(a), Some(b), Some(c), Some(d), Some(e), Some(f), Some(g), Some(h)] = resolve else { return None };
    Some(Gather {
        header, latch, exit, blocks: region.blocks.clone(), setup, material, output, present, scratch,
        origin: vector_words(p, header, [28, 31, 34], Some(seed_edge))?,
        direction: vector_words(p, header, [27, 30, 32], Some(seed_edge))?,
        initial: vector_words(p, header, GATHER_STATE_REGS, Some(seed_edge))?,
        resolve: [a, b, c, d, e, f, g, h],
    })
}

/// Match only the tagged walk in the fingerprinted near alpha reader.
/// The first walk feeds this one's initial opaque distance through the
/// original control flow. Keep the latch predecessor for the final join.
pub(crate) fn tagged(p: &Program, regions: &[Region]) -> Option<Tagged> {
    let region = regions.iter().find(|region| p.blocks[region.header].offset == 0x2058)?;
    let [(preheader, header)] = *region.entries.as_slice() else { return None };
    let [(latch, exit)] = *region.exits.as_slice() else { return None };
    let [(node_block, node)] = *region.nodes.as_slice() else { return None };
    if p.blocks[node_block].insts[node].machine.offset != 0x22b8
        || p.blocks[exit].offset != 0x2948 || p.blocks[preheader].offset != 0x1f94
    {
        return None;
    }
    let setup = [site_at(p, 0x1fcc, "global_load_dword")?, site_at(p, 0x2038, "ds_write_b32")?,
        site_at(p, 0x2044, "v_mov_b32")?];
    let material = site_at(p, 0x26f4, "buffer_load_dword")?;
    let seed_edge = p.blocks[header].preds.iter().position(|&b| b == preheader)?;
    Some(Tagged {
        header, latch, exit, blocks: region.blocks.clone(), setup, material,
        origin: vector_words(p, header, [25, 26, 28], Some(seed_edge))?,
        direction: vector_words(p, header, [20, 9, 27], Some(seed_edge))?,
        initial: vector_words(p, header, [4, 10, 24], Some(seed_edge))?,
        output: vector_words(p, latch, [4, 10, 24], None)?,
        // The class resolve overwrites V8 on the same lanes that start the
        // walk. V9 only crosses a dead phi in the following join.
        scratch: vector_words(p, latch, [8, 9], None)?.into(),
        scene: 0,
    })
}
