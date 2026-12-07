//! Boundaries of the directional shadow's binned walks. The BLAS selects
//! material in the candidate path and the far resolve uses the winning row.

use super::*;

mod cascades;

pub(crate) struct Directional {
    pub walk: Walk,
    pub scene: u8,
    pub projection: Option<Projection>,
    pub rejects_tagged: Option<Value>,
    pub tagged_leaf: bool,
    pub mask: u32,
    pub reverse_cull: bool,
    pub cull_mode: Option<Value>,
    pub class_mode: Option<Value>,
    pub barycentrics: Option<[Value; 2]>,
    pub resolve: Option<(Vec<Site>, Value)>,
    pub carried: Option<Carried>,
    pub carry_plan: Option<CarryPlan>,
}

pub(crate) struct Projection {
    pub material: [Site; 2],
    pub alpha: Site,
    pub alpha_inputs: [Value; 3],
    pub alpha_test: (usize, [Value; 2]),
}

struct Shape {
    header: usize,
    node: usize,
    root: usize,
    join: usize,
    distance: Option<u16>,
    marker: u16,
    scene: u8,
    acceptance: Acceptance,
    resolve: Option<(&'static [usize], u16)>,
    rich: Option<Rich>,
    carried: Option<CarryShape>,
}

struct Rich {
    cull: (usize, u16),
    class: (usize, u16),
    barycentrics: [u16; 2],
}

struct CarryShape {
    instance: u16,
    barycentrics: [u16; 2],
    face: Option<u16>,
    raw: Option<(usize, &'static [usize])>,
    mask: u32,
}

pub(crate) struct Carried {
    pub instance: Value,
    pub source: Value,
    pub marker: Value,
    pub barycentrics: [Value; 2],
    pub face: Option<(Value, Value)>,
}

#[derive(Default)]
pub(crate) struct CarryPlan {
    pub joins: std::collections::HashMap<usize, Vec<(Value, Vec<Option<Value>>)>>,
    pub loads: std::collections::HashMap<usize, Vec<(Site, Option<Value>, Option<usize>)>>,
    pub aliases: std::collections::HashMap<Value, Option<Value>>,
}

enum Acceptance {
    Projected(ProjectionShape),
    Masked(usize),
    TaggedLeaf,
}

struct ProjectionShape {
    material: [usize; 2],
    alpha_begin: usize,
    alpha_instance: usize,
    alpha_distance: u16,
    alpha_row: u16,
}

const PROJECTED: [Shape; 2] = [
    Shape { header: 0x970, node: 0x9d4, root: 0x88c, join: 0x17d8, distance: Some(30), marker: 28, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x1494, 0x14bc], alpha_begin: 0x14ec, alpha_instance: 0x150c,
        alpha_distance: 48, alpha_row: 46 }), resolve: Some((&[0x1830, 0x1850, 0x187c], 29)), rich: None, carried: None },
    Shape { header: 0x1a98, node: 0x1afc, root: 0x1a28, join: 0x28f0, distance: Some(26), marker: 28, scene: 1,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x25bc, 0x25e4], alpha_begin: 0x2614, alpha_instance: 0x2634,
        alpha_distance: 47, alpha_row: 45 }), resolve: None, rich: None, carried: None },
];

const UNSAMPLED: [Shape; 4] = [
    Shape { header: 0x1ab0, node: 0x1b08, root: 0x1a40, join: 0x2660, distance: Some(40), marker: 35, scene: 0,
        acceptance: Acceptance::Masked(0x2418), resolve: Some((&[0x26e0, 0x2708, 0x2738], 36)), rich: None, carried: None },
    Shape { header: 0x2808, node: 0x2860, root: 0x27a0, join: 0x33b0, distance: Some(33), marker: 35, scene: 1,
        acceptance: Acceptance::Masked(0x3178), resolve: Some((&[0x3428, 0x344c, 0x3480], 36)), rich: None, carried: None },
    Shape { header: 0x3af8, node: 0x3b50, root: 0x3a64, join: 0x46a8, distance: None, marker: 19, scene: 0,
        acceptance: Acceptance::Masked(0x446c), resolve: Some((&[0x4710, 0x4738, 0x4768], 20)), rich: None, carried: None },
    Shape { header: 0x4828, node: 0x4880, root: 0x47c0, join: 0x53d8, distance: None, marker: 19, scene: 1,
        acceptance: Acceptance::Masked(0x519c), resolve: Some((&[0x5438, 0x545c, 0x5490], 20)), rich: None, carried: None },
];

const RICH: [Shape; 2] = [
    Shape { header: 0x1cf8, node: 0x1d50, root: 0x1c78, join: 0x2bf8, distance: Some(36), marker: 38, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x2878, 0x28a0], alpha_begin: 0x28c8,
            alpha_instance: 0x2910, alpha_distance: 65, alpha_row: 69 }),
        resolve: Some((&[0x2c8c, 0x2cb8, 0x2ce8, 0x2d18, 0x2d64], 41)),
        rich: Some(Rich { cull: (0x23a0, 40), class: (0x270c, 29), barycentrics: [37, 35] }), carried: None },
    Shape { header: 0x7228, node: 0x7280, root: 0x71bc, join: 0x8110, distance: Some(25), marker: 28, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x7dac, 0x7dd4], alpha_begin: 0x7e04,
            alpha_instance: 0x7e20, alpha_distance: 55, alpha_row: 59 }),
        resolve: Some((&[0x81a4, 0x81d0, 0x8200, 0x8234, 0x827c], 31)),
        rich: Some(Rich { cull: (0x78e0, 30), class: (0x7c4c, 7), barycentrics: [27, 26] }), carried: None },
];

const RICH_HIGH: [Shape; 2] = [
    Shape { header: 0x1da8, node: 0x1e00, root: 0x1d28, join: 0x2ca8, distance: Some(44), marker: 46, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x2928, 0x2950], alpha_begin: 0x2978,
            alpha_instance: 0x29c0, alpha_distance: 73, alpha_row: 77 }),
        resolve: Some((&[0x2d3c, 0x2d68, 0x2d98, 0x2dcc, 0x2e14], 49)),
        rich: Some(Rich { cull: (0x2450, 48), class: (0x27bc, 30), barycentrics: [45, 43] }), carried: None },
    Shape { header: 0x94c8, node: 0x9520, root: 0x944c, join: 0xa3b0, distance: Some(35), marker: 36, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xa04c, 0xa074], alpha_begin: 0xa0a4,
            alpha_instance: 0xa0c0, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0xa444, 0xa470, 0xa4a0, 0xa4d0, 0xa51c], 39)),
        rich: Some(Rich { cull: (0x9b80, 38), class: (0x9eec, 7), barycentrics: [34, 33] }), carried: None },
];

const RICH_GROUP_1: [Shape; 4] = [
    Shape { header: 0x1d10, node: 0x1d68, root: 0x1c48, join: 0x2c20, distance: Some(26), marker: 27, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x2898, 0x28c0], alpha_begin: 0x28e8, alpha_instance: 0x2930, alpha_distance: 55, alpha_row: 59 }),
        resolve: Some((&[0x2cb4, 0x2ce0, 0x2d10, 0x2d40, 0x2d8c], 28)), rich: Some(Rich { cull: (0x23c0, 31), class: (0x272c, 20), barycentrics: [19, 18] }), carried: None },
    Shape { header: 0x4e80, node: 0x4ed8, root: 0x4db4, join: 0x5d58, distance: Some(29), marker: 30, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x59d8, 0x5a00], alpha_begin: 0x5a28, alpha_instance: 0x5a70, alpha_distance: 59, alpha_row: 63 }),
        resolve: Some((&[0x5dd4, 0x5e00, 0x5e30, 0x5e60, 0x5eac], 32)), rich: Some(Rich { cull: (0x5520, 35), class: (0x586c, 39), barycentrics: [19, 18] }), carried: None },
    Shape { header: 0x83e8, node: 0x8440, root: 0x8320, join: 0x9308, distance: Some(20), marker: 21, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x8f80, 0x8fa8], alpha_begin: 0x8fd0, alpha_instance: 0x9018, alpha_distance: 49, alpha_row: 53 }),
        resolve: Some((&[0x939c, 0x93c8, 0x93f8, 0x9428, 0x9474], 22)), rich: Some(Rich { cull: (0x8aa8, 25), class: (0x8e14, 14), barycentrics: [11, 10] }), carried: None },
    Shape { header: 0xb560, node: 0xb5b8, root: 0xb49c, join: 0xc448, distance: Some(21), marker: 22, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xc0c8, 0xc0f0], alpha_begin: 0xc118, alpha_instance: 0xc160, alpha_distance: 49, alpha_row: 53 }),
        resolve: Some((&[0xc4c4, 0xc4f0, 0xc520, 0xc550, 0xc59c], 24)), rich: Some(Rich { cull: (0xbc10, 27), class: (0xbf5c, 6), barycentrics: [11, 10] }), carried: None },
];

const RICH_GROUP_2: [Shape; 12] = [
    Shape { header: 0x1eb0, node: 0x1f08, root: 0x1de8, join: 0x2dc0, distance: Some(34), marker: 35, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x2a38, 0x2a60], alpha_begin: 0x2a88, alpha_instance: 0x2ad0, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0x2e54, 0x2e80, 0x2eb0, 0x2ee4, 0x2f2c], 37)), rich: Some(Rich { cull: (0x2560, 39), class: (0x28cc, 26), barycentrics: [24, 23] }), carried: None },
    Shape { header: 0x3c18, node: 0x3c70, root: 0x3b50, join: 0x4b38, distance: Some(34), marker: 35, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x47b0, 0x47d8], alpha_begin: 0x4800, alpha_instance: 0x4848, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0x4bcc, 0x4bf8, 0x4c28, 0x4c5c, 0x4ca4], 38)), rich: Some(Rich { cull: (0x42d8, 39), class: (0x4644, 26), barycentrics: [24, 23] }), carried: None },
    Shape { header: 0x6f08, node: 0x6f60, root: 0x6e48, join: 0x7de0, distance: Some(35), marker: 36, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x7a60, 0x7a88], alpha_begin: 0x7ab0, alpha_instance: 0x7af8, alpha_distance: 64, alpha_row: 68 }),
        resolve: Some((&[0x7e5c, 0x7e88, 0x7eb8, 0x7eec, 0x7f34], 37)), rich: Some(Rich { cull: (0x75a8, 41), class: (0x78f4, 25), barycentrics: [24, 23] }), carried: None },
    Shape { header: 0x8b98, node: 0x8bf0, root: 0x8ad8, join: 0x9a80, distance: Some(35), marker: 36, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x9700, 0x9728], alpha_begin: 0x9750, alpha_instance: 0x9798, alpha_distance: 64, alpha_row: 68 }),
        resolve: Some((&[0x9afc, 0x9b28, 0x9b58, 0x9b8c, 0x9bd4], 42)), rich: Some(Rich { cull: (0x9248, 40), class: (0x9594, 25), barycentrics: [24, 23] }), carried: None },
    Shape { header: 0xc1d8, node: 0xc230, root: 0xc114, join: 0xd0e8, distance: Some(34), marker: 35, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xcd60, 0xcd88], alpha_begin: 0xcdb0, alpha_instance: 0xcdf8, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0xd17c, 0xd1a8, 0xd1d8, 0xd20c, 0xd254], 36)), rich: Some(Rich { cull: (0xc888, 39), class: (0xcbf4, 26), barycentrics: [24, 23] }), carried: None },
    Shape { header: 0xdf40, node: 0xdf98, root: 0xde78, join: 0xee50, distance: Some(34), marker: 35, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xeac8, 0xeaf0], alpha_begin: 0xeb18, alpha_instance: 0xeb60, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0xeee4, 0xef10, 0xef40, 0xef74, 0xefbc], 38)), rich: Some(Rich { cull: (0xe5f0, 39), class: (0xe95c, 26), barycentrics: [24, 23] }), carried: None },
    Shape { header: 0x11220, node: 0x11278, root: 0x1115c, join: 0x120f8, distance: Some(35), marker: 36, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x11d78, 0x11da0], alpha_begin: 0x11dc8, alpha_instance: 0x11e10, alpha_distance: 64, alpha_row: 68 }),
        resolve: Some((&[0x12174, 0x121a0, 0x121d0, 0x12204, 0x1224c], 38)), rich: Some(Rich { cull: (0x118c0, 41), class: (0x11c0c, 25), barycentrics: [24, 23] }), carried: None },
    Shape { header: 0x12eb0, node: 0x12f08, root: 0x12dec, join: 0x13d88, distance: Some(35), marker: 36, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x13a08, 0x13a30], alpha_begin: 0x13a58, alpha_instance: 0x13aa0, alpha_distance: 64, alpha_row: 68 }),
        resolve: Some((&[0x13e04, 0x13e30, 0x13e60, 0x13e94, 0x13edc], 42)), rich: Some(Rich { cull: (0x13550, 40), class: (0x1389c, 25), barycentrics: [24, 23] }), carried: None },
    Shape { header: 0x16468, node: 0x164c0, root: 0x163a4, join: 0x17378, distance: Some(24), marker: 25, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x16ff0, 0x17018], alpha_begin: 0x17040, alpha_instance: 0x17088, alpha_distance: 52, alpha_row: 56 }),
        resolve: Some((&[0x1740c, 0x17438, 0x17468, 0x17498, 0x174e4], 26)), rich: Some(Rich { cull: (0x16b18, 29), class: (0x16e84, 13), barycentrics: [12, 11] }), carried: None },
    Shape { header: 0x181d0, node: 0x18228, root: 0x18108, join: 0x190e0, distance: Some(24), marker: 25, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x18d58, 0x18d80], alpha_begin: 0x18da8, alpha_instance: 0x18df0, alpha_distance: 52, alpha_row: 56 }),
        resolve: Some((&[0x19174, 0x191a0, 0x191d0, 0x19200, 0x1924c], 26)), rich: Some(Rich { cull: (0x18880, 29), class: (0x18bec, 13), barycentrics: [12, 11] }), carried: None },
    Shape { header: 0x1b4a8, node: 0x1b500, root: 0x1b3e4, join: 0x1c380, distance: Some(15), marker: 20, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x1c000, 0x1c028], alpha_begin: 0x1c050, alpha_instance: 0x1c098, alpha_distance: 49, alpha_row: 53 }),
        resolve: Some((&[0x1c3fc, 0x1c428, 0x1c458, 0x1c488, 0x1c4d4], 25)), rich: Some(Rich { cull: (0x1bb48, 28), class: (0x1be94, 6), barycentrics: [12, 11] }), carried: None },
    Shape { header: 0x1d140, node: 0x1d198, root: 0x1d080, join: 0x1e018, distance: Some(15), marker: 20, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x1dc98, 0x1dcc0], alpha_begin: 0x1dce8, alpha_instance: 0x1dd30, alpha_distance: 49, alpha_row: 53 }),
        resolve: Some((&[0x1e094, 0x1e0c0, 0x1e0f0, 0x1e120, 0x1e16c], 27)), rich: Some(Rich { cull: (0x1d7e0, 28), class: (0x1db2c, 6), barycentrics: [12, 11] }), carried: None },
];

const RICH_GROUP_3: [Shape; 12] = [
    Shape { header: 0x1ea0, node: 0x1ef8, root: 0x1dd8, join: 0x2db0, distance: Some(36), marker: 37, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x2a28, 0x2a50], alpha_begin: 0x2a78, alpha_instance: 0x2ac0, alpha_distance: 65, alpha_row: 69 }),
        resolve: Some((&[0x2e44, 0x2e70, 0x2ea0, 0x2ed4, 0x2f1c], 38)), rich: Some(Rich { cull: (0x2550, 41), class: (0x28bc, 28), barycentrics: [27, 26] }), carried: None },
    Shape { header: 0x3c10, node: 0x3c68, root: 0x3b48, join: 0x4b30, distance: Some(36), marker: 37, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x47a8, 0x47d0], alpha_begin: 0x47f8, alpha_instance: 0x4840, alpha_distance: 65, alpha_row: 69 }),
        resolve: Some((&[0x4bc4, 0x4bf0, 0x4c20, 0x4c54, 0x4c9c], 38)), rich: Some(Rich { cull: (0x42d0, 41), class: (0x463c, 28), barycentrics: [27, 26] }), carried: None },
    Shape { header: 0x6ef8, node: 0x6f50, root: 0x6e30, join: 0x7df8, distance: Some(38), marker: 39, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x7a78, 0x7aa0], alpha_begin: 0x7ac8, alpha_instance: 0x7b10, alpha_distance: 67, alpha_row: 71 }),
        resolve: Some((&[0x7e8c, 0x7eb8, 0x7ee8, 0x7f18, 0x7f64], 41)), rich: Some(Rich { cull: (0x75a0, 44), class: (0x790c, 29), barycentrics: [27, 26] }), carried: None },
    Shape { header: 0x8bc8, node: 0x8c20, root: 0x8afc, join: 0x9ab0, distance: Some(38), marker: 39, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x9730, 0x9758], alpha_begin: 0x9780, alpha_instance: 0x97c8, alpha_distance: 67, alpha_row: 71 }),
        resolve: Some((&[0x9b44, 0x9b70, 0x9ba0, 0x9bd0, 0x9c1c], 41)), rich: Some(Rich { cull: (0x9278, 44), class: (0x95c4, 29), barycentrics: [27, 26] }), carried: None },
    Shape { header: 0xc8e0, node: 0xc938, root: 0xc818, join: 0xd7f0, distance: Some(36), marker: 37, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xd468, 0xd490], alpha_begin: 0xd4b8, alpha_instance: 0xd500, alpha_distance: 65, alpha_row: 69 }),
        resolve: Some((&[0xd884, 0xd8b0, 0xd8e0, 0xd914, 0xd95c], 38)), rich: Some(Rich { cull: (0xcf90, 41), class: (0xd2fc, 28), barycentrics: [27, 26] }), carried: None },
    Shape { header: 0xe650, node: 0xe6a8, root: 0xe588, join: 0xf560, distance: Some(36), marker: 37, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xf1d8, 0xf200], alpha_begin: 0xf228, alpha_instance: 0xf270, alpha_distance: 65, alpha_row: 69 }),
        resolve: Some((&[0xf5f4, 0xf620, 0xf650, 0xf684, 0xf6cc], 38)), rich: Some(Rich { cull: (0xed00, 41), class: (0xf06c, 28), barycentrics: [27, 26] }), carried: None },
    Shape { header: 0x11930, node: 0x11988, root: 0x1186c, join: 0x12830, distance: Some(38), marker: 39, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x124b0, 0x124d8], alpha_begin: 0x12500, alpha_instance: 0x12548, alpha_distance: 67, alpha_row: 71 }),
        resolve: Some((&[0x128c4, 0x128f0, 0x12920, 0x12950, 0x1299c], 40)), rich: Some(Rich { cull: (0x11fd8, 44), class: (0x12344, 29), barycentrics: [27, 26] }), carried: None },
    Shape { header: 0x13600, node: 0x13658, root: 0x1353c, join: 0x144d8, distance: Some(38), marker: 39, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x14158, 0x14180], alpha_begin: 0x141a8, alpha_instance: 0x141f0, alpha_distance: 67, alpha_row: 71 }),
        resolve: Some((&[0x1456c, 0x14598, 0x145c8, 0x145f8, 0x14644], 40)), rich: Some(Rich { cull: (0x13ca0, 44), class: (0x13fec, 29), barycentrics: [27, 26] }), carried: None },
    Shape { header: 0x17280, node: 0x172d8, root: 0x171b8, join: 0x18190, distance: Some(26), marker: 27, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x17e08, 0x17e30], alpha_begin: 0x17e58, alpha_instance: 0x17ea0, alpha_distance: 54, alpha_row: 58 }),
        resolve: Some((&[0x18224, 0x18250, 0x18280, 0x182b8, 0x182fc], 28)), rich: Some(Rich { cull: (0x17930, 31), class: (0x17c9c, 13), barycentrics: [12, 11] }), carried: None },
    Shape { header: 0x18ff0, node: 0x19048, root: 0x18f24, join: 0x19f00, distance: Some(26), marker: 27, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x19b78, 0x19ba0], alpha_begin: 0x19bc8, alpha_instance: 0x19c10, alpha_distance: 54, alpha_row: 58 }),
        resolve: Some((&[0x19f94, 0x19fc0, 0x19ff0, 0x1a028, 0x1a06c], 28)), rich: Some(Rich { cull: (0x196a0, 31), class: (0x19a0c, 13), barycentrics: [12, 11] }), carried: None },
    Shape { header: 0x1c2c8, node: 0x1c320, root: 0x1c208, join: 0x1d1c8, distance: Some(23), marker: 26, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x1ce48, 0x1ce70], alpha_begin: 0x1ce98, alpha_instance: 0x1cee0, alpha_distance: 52, alpha_row: 56 }),
        resolve: Some((&[0x1d25c, 0x1d288, 0x1d2b8, 0x1d2e8, 0x1d334], 28)), rich: Some(Rich { cull: (0x1c970, 31), class: (0x1ccdc, 6), barycentrics: [12, 11] }), carried: None },
    Shape { header: 0x1df98, node: 0x1dff0, root: 0x1ded8, join: 0x1ee70, distance: Some(23), marker: 26, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x1eaf0, 0x1eb18], alpha_begin: 0x1eb40, alpha_instance: 0x1eb88, alpha_distance: 52, alpha_row: 56 }),
        resolve: Some((&[0x1ef04, 0x1ef30, 0x1ef60, 0x1ef90, 0x1efdc], 28)), rich: Some(Rich { cull: (0x1e638, 31), class: (0x1e984, 6), barycentrics: [12, 11] }), carried: None },
];

const RICH_GROUP_4: [Shape; 6] = [
    Shape { header: 0x1f20, node: 0x1f78, root: 0x1ea0, join: 0x2df8, distance: Some(45), marker: 47, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x2a94, 0x2abc], alpha_begin: 0x2aec, alpha_instance: 0x2b08, alpha_distance: 74, alpha_row: 78 }),
        resolve: Some((&[0x2e8c, 0x2eb8, 0x2ee8, 0x2f1c, 0x2f64], 50)), rich: Some(Rich { cull: (0x25c8, 49), class: (0x2934, 38), barycentrics: [46, 44] }), carried: None },
    Shape { header: 0x3bf8, node: 0x3c50, root: 0x3b7c, join: 0x4b08, distance: Some(45), marker: 47, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x4788, 0x47b0], alpha_begin: 0x47d8, alpha_instance: 0x4820, alpha_distance: 74, alpha_row: 78 }),
        resolve: Some((&[0x4b9c, 0x4bc8, 0x4bf8, 0x4c2c, 0x4c74], 50)), rich: Some(Rich { cull: (0x42b0, 49), class: (0x461c, 38), barycentrics: [46, 44] }), carried: None },
    Shape { header: 0xb378, node: 0xb3d0, root: 0xb2f4, join: 0xc228, distance: Some(45), marker: 47, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xbec4, 0xbeec], alpha_begin: 0xbf1c, alpha_instance: 0xbf38, alpha_distance: 74, alpha_row: 78 }),
        resolve: Some((&[0xc2bc, 0xc2e8, 0xc318, 0xc34c, 0xc394], 50)), rich: Some(Rich { cull: (0xba18, 49), class: (0xbd64, 38), barycentrics: [46, 44] }), carried: None },
    Shape { header: 0xd028, node: 0xd080, root: 0xcfac, join: 0xdf28, distance: Some(45), marker: 47, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xdba8, 0xdbd0], alpha_begin: 0xdbf8, alpha_instance: 0xdc40, alpha_distance: 74, alpha_row: 78 }),
        resolve: Some((&[0xdfbc, 0xdfe8, 0xe018, 0xe04c, 0xe094], 50)), rich: Some(Rich { cull: (0xd6d0, 49), class: (0xda3c, 38), barycentrics: [46, 44] }), carried: None },
    Shape { header: 0x147b0, node: 0x14808, root: 0x14730, join: 0x156b0, distance: Some(34), marker: 36, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x15330, 0x15358], alpha_begin: 0x15380, alpha_instance: 0x153c8, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0x15744, 0x15770, 0x157a0, 0x157d4, 0x1581c], 39)), rich: Some(Rich { cull: (0x14e58, 38), class: (0x151c4, 7), barycentrics: [35, 33] }), carried: None },
    Shape { header: 0x164d0, node: 0x16528, root: 0x1645c, join: 0x173a8, distance: Some(33), marker: 36, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x17044, 0x1706c], alpha_begin: 0x1709c, alpha_instance: 0x170b8, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0x1743c, 0x17468, 0x17498, 0x174cc, 0x17514], 39)), rich: Some(Rich { cull: (0x16b78, 38), class: (0x16ee4, 7), barycentrics: [35, 34] }), carried: None },
];

const RICH_GROUP_5: [Shape; 6] = [
    Shape { header: 0x1e68, node: 0x1ec0, root: 0x1dec, join: 0x2d40, distance: Some(37), marker: 39, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x29dc, 0x2a04], alpha_begin: 0x2a34, alpha_instance: 0x2a50, alpha_distance: 66, alpha_row: 70 }),
        resolve: Some((&[0x2dd4, 0x2e00, 0x2e30, 0x2e60, 0x2eac], 42)), rich: Some(Rich { cull: (0x2510, 41), class: (0x287c, 34), barycentrics: [38, 36] }), carried: None },
    Shape { header: 0x3b30, node: 0x3b88, root: 0x3ac4, join: 0x4a40, distance: Some(36), marker: 39, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x46c0, 0x46e8], alpha_begin: 0x4710, alpha_instance: 0x4758, alpha_distance: 66, alpha_row: 70 }),
        resolve: Some((&[0x4ad4, 0x4b00, 0x4b30, 0x4b60, 0x4bac], 42)), rich: Some(Rich { cull: (0x41e8, 41), class: (0x4554, 34), barycentrics: [38, 37] }), carried: None },
    Shape { header: 0x9130, node: 0x9188, root: 0x90b4, join: 0xa008, distance: Some(38), marker: 39, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x9ca4, 0x9ccc], alpha_begin: 0x9cfc, alpha_instance: 0x9d18, alpha_distance: 66, alpha_row: 70 }),
        resolve: Some((&[0xa09c, 0xa0c8, 0xa0f8, 0xa128, 0xa174], 42)), rich: Some(Rich { cull: (0x97d8, 41), class: (0x9b44, 34), barycentrics: [37, 36] }), carried: None },
    Shape { header: 0xadf8, node: 0xae50, root: 0xad7c, join: 0xbcf8, distance: Some(37), marker: 39, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xb978, 0xb9a0], alpha_begin: 0xb9c8, alpha_instance: 0xba10, alpha_distance: 66, alpha_row: 70 }),
        resolve: Some((&[0xbd8c, 0xbdb8, 0xbde8, 0xbe18, 0xbe64], 42)), rich: Some(Rich { cull: (0xb4a0, 41), class: (0xb80c, 34), barycentrics: [38, 36] }), carried: None },
    Shape { header: 0x10338, node: 0x10390, root: 0x102c4, join: 0x111e8, distance: Some(25), marker: 28, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x10e84, 0x10eac], alpha_begin: 0x10edc, alpha_instance: 0x10ef8, alpha_distance: 55, alpha_row: 59 }),
        resolve: Some((&[0x1127c, 0x112a8, 0x112d8, 0x11308, 0x11354], 31)), rich: Some(Rich { cull: (0x109d8, 30), class: (0x10d24, 23), barycentrics: [27, 26] }), carried: None },
    Shape { header: 0x11fd8, node: 0x12030, root: 0x11f4c, join: 0x12e80, distance: Some(26), marker: 28, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x12b24, 0x12b4c], alpha_begin: 0x12b7c, alpha_instance: 0x12b98, alpha_distance: 55, alpha_row: 59 }),
        resolve: Some((&[0x12f14, 0x12f40, 0x12f70, 0x12fa0, 0x12fec], 31)), rich: Some(Rich { cull: (0x12678, 30), class: (0x129c4, 23), barycentrics: [27, 25] }), carried: None },
];

const PROJECTED_SPLIT: [Shape; 4] = [
    Shape { header: 0x908, node: 0x96c, root: 0x7f8, join: 0x1720, distance: Some(27), marker: 24, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x13d4, 0x13fc], alpha_begin: 0x142c,
            alpha_instance: 0x144c, alpha_distance: 45, alpha_row: 43 }),
        resolve: Some((&[0x1778, 0x1798, 0x17c4], 25)), rich: None, carried: None },
    Shape { header: 0x19a0, node: 0x1a04, root: 0x1934, join: 0x27a8, distance: Some(21), marker: 25, scene: 1,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x246c, 0x2494], alpha_begin: 0x24c4,
            alpha_instance: 0x24e4, alpha_distance: 44, alpha_row: 42 }), resolve: None, rich: None, carried: None },
    Shape { header: 0x2d18, node: 0x2d7c, root: 0x2c10, join: 0x3b30, distance: Some(28), marker: 25, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x37e4, 0x380c], alpha_begin: 0x383c,
            alpha_instance: 0x385c, alpha_distance: 46, alpha_row: 44 }),
        resolve: Some((&[0x3b88, 0x3ba8, 0x3bd4], 26)), rich: None, carried: None },
    Shape { header: 0x3db0, node: 0x3e14, root: 0x3d40, join: 0x4bb8, distance: Some(22), marker: 26, scene: 1,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x487c, 0x48a4], alpha_begin: 0x48d4,
            alpha_instance: 0x48f4, alpha_distance: 45, alpha_row: 43 }), resolve: None, rich: None, carried: None },
];

const CASCADES: [Shape; 6] = [
    Shape { header: 0x1d08, node: 0x1d60, root: 0x1c6c, join: 0x2b80, distance: Some(46), marker: 43, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x281c, 0x2844], alpha_begin: 0x2874,
                alpha_instance: 0x2890, alpha_distance: 67, alpha_row: 70 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 44, barycentrics: [38, 39], face: Some(48), raw: Some((0x2b98, &[0x2bdc, 0x2c00, 0x2c34])), mask: 0xe5 }) },
        Shape { header: 0x2d60, node: 0x2db8, root: 0x2cdc, join: 0x3ba8, distance: Some(49), marker: 43, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x3844, 0x386c], alpha_begin: 0x389c,
                alpha_instance: 0x38b8, alpha_distance: 70, alpha_row: 72 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 44, barycentrics: [38, 39], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x3ca0, node: 0x3cf8, root: 0x3c24, join: 0x4b70, distance: Some(46), marker: 43, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x4814, 0x483c], alpha_begin: 0x486c,
                alpha_instance: 0x4888, alpha_distance: 67, alpha_row: 71 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 44, barycentrics: [38, 39], face: None, raw: Some((0x4bc0, &[0x4c04, 0x4c30, 0x4c60, 0x4c90, 0x4cdc])), mask: 0xa0 }) },
        Shape { header: 0x91f0, node: 0x9248, root: 0x9160, join: 0xa078, distance: Some(36), marker: 33, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x9d0c, 0x9d34], alpha_begin: 0x9d64,
                alpha_instance: 0x9d80, alpha_distance: 58, alpha_row: 61 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [29, 28], face: Some(38), raw: Some((0xa090, &[0xa0d4, 0xa0f8, 0xa12c])), mask: 0xe5 }) },
        Shape { header: 0xa258, node: 0xa2b0, root: 0xa1d4, join: 0xb0b8, distance: Some(40), marker: 33, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xad5c, 0xad84], alpha_begin: 0xadb4,
                alpha_instance: 0xadd0, alpha_distance: 61, alpha_row: 63 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [29, 28], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0xb1b0, node: 0xb208, root: 0xb134, join: 0xc090, distance: Some(36), marker: 33, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xbd34, 0xbd5c], alpha_begin: 0xbd8c,
                alpha_instance: 0xbda8, alpha_distance: 57, alpha_row: 61 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [29, 28], face: None, raw: Some((0xc0e0, &[0xc124, 0xc150, 0xc180, 0xc1b4, 0xc1fc])), mask: 0xa0 }) },
    ];

const CASCADES_WIDE: [Shape; 12] = [
    Shape { header: 0x1d20, node: 0x1d78, root: 0x1c54, join: 0x2c00, distance: Some(40), marker: 37, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x2868, 0x2890], alpha_begin: 0x28b8,
                alpha_instance: 0x2900, alpha_distance: 61, alpha_row: 64 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 38, barycentrics: [22, 21], face: Some(24), raw: Some((0x2c18, &[0x2c5c, 0x2c80, 0x2cb4])), mask: 0xe5 }) },
        Shape { header: 0x2df0, node: 0x2e48, root: 0x2d68, join: 0x3cc0, distance: Some(43), marker: 37, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x3930, 0x3958], alpha_begin: 0x3980,
                alpha_instance: 0x39c8, alpha_distance: 64, alpha_row: 67 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 38, barycentrics: [22, 21], face: Some(24), raw: None, mask: 0xe5 }) },
        Shape { header: 0x3db0, node: 0x3e08, root: 0x3d34, join: 0x4cf0, distance: Some(40), marker: 37, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x4960, 0x4988], alpha_begin: 0x49b0,
                alpha_instance: 0x49f8, alpha_distance: 61, alpha_row: 66 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 38, barycentrics: [22, 21], face: Some(24), raw: Some((0x4d40, &[0x4d84, 0x4db0, 0x4de0, 0x4e14, 0x4e5c])), mask: 0xa0 }) },
        Shape { header: 0x6f50, node: 0x6fa8, root: 0x6e94, join: 0x7df0, distance: Some(43), marker: 40, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x7a60, 0x7a88], alpha_begin: 0x7ab0,
                alpha_instance: 0x7af8, alpha_distance: 64, alpha_row: 67 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 41, barycentrics: [22, 21], face: Some(24), raw: Some((0x7e08, &[0x7e4c, 0x7e70, 0x7ea4])), mask: 0xe5 }) },
        Shape { header: 0x7fe0, node: 0x8038, root: 0x7f58, join: 0x8e70, distance: Some(46), marker: 40, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x8af0, 0x8b18], alpha_begin: 0x8b40,
                alpha_instance: 0x8b88, alpha_distance: 67, alpha_row: 69 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 41, barycentrics: [22, 21], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x8f58, node: 0x8fb0, root: 0x8ee8, join: 0x9e30, distance: Some(43), marker: 40, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x9ab0, 0x9ad8], alpha_begin: 0x9b00,
                alpha_instance: 0x9b48, alpha_distance: 64, alpha_row: 68 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 41, barycentrics: [22, 21], face: None, raw: Some((0x9e80, &[0x9ec0, 0x9ef0, 0x9f20, 0x9f54, 0x9f9c])), mask: 0xa0 }) },
        Shape { header: 0xcbb0, node: 0xcc08, root: 0xcae8, join: 0xdaa8, distance: Some(34), marker: 31, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xd708, 0xd730], alpha_begin: 0xd758,
                alpha_instance: 0xd7a0, alpha_distance: 55, alpha_row: 58 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 32, barycentrics: [16, 13], face: Some(18), raw: Some((0xdac0, &[0xdb04, 0xdb28, 0xdb5c])), mask: 0xe5 }) },
        Shape { header: 0xdc98, node: 0xdcf0, root: 0xdc10, join: 0xeb60, distance: Some(37), marker: 31, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xe7d0, 0xe7f8], alpha_begin: 0xe820,
                alpha_instance: 0xe868, alpha_distance: 59, alpha_row: 62 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 32, barycentrics: [16, 13], face: Some(18), raw: None, mask: 0xe5 }) },
        Shape { header: 0xec50, node: 0xeca8, root: 0xebd4, join: 0xfba0, distance: Some(34), marker: 31, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xf810, 0xf838], alpha_begin: 0xf860,
                alpha_instance: 0xf8a8, alpha_distance: 55, alpha_row: 60 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 32, barycentrics: [16, 13], face: Some(18), raw: Some((0xfbf0, &[0xfc30, 0xfc60, 0xfc90, 0xfcc4, 0xfd0c])), mask: 0xa0 }) },
        Shape { header: 0x11e00, node: 0x11e58, root: 0x11d48, join: 0x12cb8, distance: Some(33), marker: 30, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x12928, 0x12950], alpha_begin: 0x12978,
                alpha_instance: 0x129c0, alpha_distance: 55, alpha_row: 58 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 31, barycentrics: [16, 13], face: Some(18), raw: Some((0x12cd0, &[0x12d14, 0x12d38, 0x12d6c])), mask: 0xe5 }) },
        Shape { header: 0x12ea8, node: 0x12f00, root: 0x12e20, join: 0x13d38, distance: Some(36), marker: 30, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x139b8, 0x139e0], alpha_begin: 0x13a08,
                alpha_instance: 0x13a50, alpha_distance: 58, alpha_row: 60 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 31, barycentrics: [16, 13], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x13e20, node: 0x13e78, root: 0x13db0, join: 0x14d08, distance: Some(33), marker: 30, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x14988, 0x149b0], alpha_begin: 0x149d8,
                alpha_instance: 0x14a20, alpha_distance: 54, alpha_row: 58 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 31, barycentrics: [16, 13], face: None, raw: Some((0x14d58, &[0x14d9c, 0x14dc8, 0x14df8, 0x14e28, 0x14e74])), mask: 0xa0 }) },
    ];

const CASCADES_FAR: [Shape; 36] = [
    Shape { header: 0x1eb8, node: 0x1f10, root: 0x1df4, join: 0x2d98, distance: Some(47), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x2a00, 0x2a28], alpha_begin: 0x2a50,
                alpha_instance: 0x2a98, alpha_distance: 68, alpha_row: 71 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: Some((0x2db0, &[0x2df4, 0x2e18, 0x2e4c])), mask: 0xe5 }) },
        Shape { header: 0x2f88, node: 0x2fe0, root: 0x2f00, join: 0x3e58, distance: Some(49), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x3ac8, 0x3af0], alpha_begin: 0x3b18,
                alpha_instance: 0x3b60, alpha_distance: 71, alpha_row: 74 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: None, mask: 0xe5 }) },
        Shape { header: 0x3f48, node: 0x3fa0, root: 0x3ecc, join: 0x4e88, distance: Some(47), marker: 44, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x4af8, 0x4b20], alpha_begin: 0x4b48,
                alpha_instance: 0x4b90, alpha_distance: 68, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: Some((0x4ed8, &[0x4f1c, 0x4f48, 0x4f78, 0x4fac, 0x4ff4])), mask: 0xa0 }) },
        Shape { header: 0x5cf8, node: 0x5d50, root: 0x5c34, join: 0x6bf0, distance: Some(47), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x6850, 0x6878], alpha_begin: 0x68a0,
                alpha_instance: 0x68e8, alpha_distance: 68, alpha_row: 71 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: Some((0x6c08, &[0x6c4c, 0x6c70, 0x6ca4])), mask: 0xe5 }) },
        Shape { header: 0x6de0, node: 0x6e38, root: 0x6d58, join: 0x7cb0, distance: Some(49), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x7920, 0x7948], alpha_begin: 0x7970,
                alpha_instance: 0x79b8, alpha_distance: 71, alpha_row: 74 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: None, mask: 0xe5 }) },
        Shape { header: 0x7da0, node: 0x7df8, root: 0x7d24, join: 0x8cf0, distance: Some(47), marker: 44, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x8960, 0x8988], alpha_begin: 0x89b0,
                alpha_instance: 0x89f8, alpha_distance: 68, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: Some((0x8d40, &[0x8d84, 0x8db0, 0x8de0, 0x8e14, 0x8e5c])), mask: 0xa0 }) },
        Shape { header: 0xb0d0, node: 0xb128, root: 0xb00c, join: 0xbfa0, distance: Some(49), marker: 46, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xbc10, 0xbc38], alpha_begin: 0xbc60,
                alpha_instance: 0xbca8, alpha_distance: 70, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: Some(29), raw: Some((0xbfb8, &[0xbffc, 0xc020, 0xc054])), mask: 0xe5 }) },
        Shape { header: 0xc190, node: 0xc1e8, root: 0xc108, join: 0xd020, distance: Some(52), marker: 46, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xcca0, 0xccc8], alpha_begin: 0xccf0,
                alpha_instance: 0xcd38, alpha_distance: 72, alpha_row: 74 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0xd110, node: 0xd168, root: 0xd09c, join: 0xe010, distance: Some(49), marker: 46, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xdc90, 0xdcb8], alpha_begin: 0xdce0,
                alpha_instance: 0xdd28, alpha_distance: 69, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: None, raw: Some((0xe060, &[0xe0a0, 0xe0d0, 0xe100, 0xe130, 0xe17c])), mask: 0xa0 }) },
        Shape { header: 0xede8, node: 0xee40, root: 0xed28, join: 0xfca0, distance: Some(49), marker: 46, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xf910, 0xf938], alpha_begin: 0xf960,
                alpha_instance: 0xf9a8, alpha_distance: 70, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: Some(29), raw: Some((0xfcb8, &[0xfcfc, 0xfd20, 0xfd54])), mask: 0xe5 }) },
        Shape { header: 0xfe90, node: 0xfee8, root: 0xfe08, join: 0x10d00, distance: Some(51), marker: 46, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x10980, 0x109a8], alpha_begin: 0x109d0,
                alpha_instance: 0x10a18, alpha_distance: 72, alpha_row: 74 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x10de8, node: 0x10e40, root: 0x10d78, join: 0x11cc8, distance: Some(49), marker: 46, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x11940, 0x11968], alpha_begin: 0x11990,
                alpha_instance: 0x119d8, alpha_distance: 69, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: None, raw: Some((0x11d18, &[0x11d58, 0x11d88, 0x11db8, 0x11de8, 0x11e34])), mask: 0xa0 }) },
        Shape { header: 0x14b08, node: 0x14b60, root: 0x14a44, join: 0x159e8, distance: Some(47), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x15650, 0x15678], alpha_begin: 0x156a0,
                alpha_instance: 0x156e8, alpha_distance: 68, alpha_row: 71 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: Some((0x15a00, &[0x15a44, 0x15a68, 0x15a9c])), mask: 0xe5 }) },
        Shape { header: 0x15bd8, node: 0x15c30, root: 0x15b50, join: 0x16aa0, distance: Some(49), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x16710, 0x16738], alpha_begin: 0x16760,
                alpha_instance: 0x167a8, alpha_distance: 72, alpha_row: 75 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: None, mask: 0xe5 }) },
        Shape { header: 0x16b90, node: 0x16be8, root: 0x16b14, join: 0x17ad0, distance: Some(47), marker: 44, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x17740, 0x17768], alpha_begin: 0x17790,
                alpha_instance: 0x177d8, alpha_distance: 68, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: Some((0x17b20, &[0x17b64, 0x17b90, 0x17bc0, 0x17bf4, 0x17c3c])), mask: 0xa0 }) },
        Shape { header: 0x18940, node: 0x18998, root: 0x1887c, join: 0x19820, distance: Some(47), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x19488, 0x194b0], alpha_begin: 0x194d8,
                alpha_instance: 0x19520, alpha_distance: 68, alpha_row: 71 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: Some((0x19838, &[0x1987c, 0x198a0, 0x198d4])), mask: 0xe5 }) },
        Shape { header: 0x19a10, node: 0x19a68, root: 0x19988, join: 0x1a8d8, distance: Some(50), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1a548, 0x1a570], alpha_begin: 0x1a598,
                alpha_instance: 0x1a5e0, alpha_distance: 72, alpha_row: 75 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: None, mask: 0xe5 }) },
        Shape { header: 0x1a9c8, node: 0x1aa20, root: 0x1a94c, join: 0x1b908, distance: Some(47), marker: 44, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1b578, 0x1b5a0], alpha_begin: 0x1b5c8,
                alpha_instance: 0x1b610, alpha_distance: 68, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [27, 26], face: Some(29), raw: Some((0x1b958, &[0x1b99c, 0x1b9c8, 0x1b9f8, 0x1ba2c, 0x1ba74])), mask: 0xa0 }) },
        Shape { header: 0x1dcd8, node: 0x1dd30, root: 0x1dc14, join: 0x1eba8, distance: Some(49), marker: 46, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1e818, 0x1e840], alpha_begin: 0x1e868,
                alpha_instance: 0x1e8b0, alpha_distance: 70, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: Some(29), raw: Some((0x1ebc0, &[0x1ec04, 0x1ec28, 0x1ec5c])), mask: 0xe5 }) },
        Shape { header: 0x1ed98, node: 0x1edf0, root: 0x1ed10, join: 0x1fc28, distance: Some(29), marker: 46, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1f8a8, 0x1f8d0], alpha_begin: 0x1f8f8,
                alpha_instance: 0x1f940, alpha_distance: 72, alpha_row: 74 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x1fd18, node: 0x1fd70, root: 0x1fca4, join: 0x20c18, distance: Some(49), marker: 46, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x20898, 0x208c0], alpha_begin: 0x208e8,
                alpha_instance: 0x20930, alpha_distance: 69, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: None, raw: Some((0x20c68, &[0x20ca8, 0x20cd8, 0x20d08, 0x20d38, 0x20d84])), mask: 0xa0 }) },
        Shape { header: 0x219e0, node: 0x21a38, root: 0x21920, join: 0x22888, distance: Some(49), marker: 46, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x224f8, 0x22520], alpha_begin: 0x22548,
                alpha_instance: 0x22590, alpha_distance: 70, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: Some(29), raw: Some((0x228a0, &[0x228e4, 0x22908, 0x2293c])), mask: 0xe5 }) },
        Shape { header: 0x22a78, node: 0x22ad0, root: 0x229f0, join: 0x238e8, distance: Some(52), marker: 46, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x23568, 0x23590], alpha_begin: 0x235b8,
                alpha_instance: 0x23600, alpha_distance: 72, alpha_row: 74 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x239d0, node: 0x23a28, root: 0x23960, join: 0x248a8, distance: Some(49), marker: 46, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x24528, 0x24550], alpha_begin: 0x24578,
                alpha_instance: 0x245c0, alpha_distance: 69, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 47, barycentrics: [27, 26], face: None, raw: Some((0x248f8, &[0x24938, 0x24968, 0x24998, 0x249c8, 0x24a14])), mask: 0xa0 }) },
        Shape { header: 0x27658, node: 0x276b0, root: 0x27590, join: 0x28538, distance: Some(36), marker: 33, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x281a0, 0x281c8], alpha_begin: 0x281f0,
                alpha_instance: 0x28238, alpha_distance: 57, alpha_row: 60 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [12, 11], face: Some(14), raw: Some((0x28550, &[0x28594, 0x285b8, 0x285ec])), mask: 0xe5 }) },
        Shape { header: 0x28728, node: 0x28780, root: 0x286a0, join: 0x295f0, distance: Some(38), marker: 33, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x29260, 0x29288], alpha_begin: 0x292b0,
                alpha_instance: 0x292f8, alpha_distance: 61, alpha_row: 64 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [12, 11], face: Some(14), raw: None, mask: 0xe5 }) },
        Shape { header: 0x296e0, node: 0x29738, root: 0x29664, join: 0x2a620, distance: Some(36), marker: 33, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x2a290, 0x2a2b8], alpha_begin: 0x2a2e0,
                alpha_instance: 0x2a328, alpha_distance: 57, alpha_row: 62 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [12, 11], face: Some(14), raw: Some((0x2a670, &[0x2a6b0, 0x2a6e0, 0x2a710, 0x2a744, 0x2a78c])), mask: 0xa0 }) },
        Shape { header: 0x2b480, node: 0x2b4d8, root: 0x2b3b4, join: 0x2c360, distance: Some(36), marker: 33, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x2bfc8, 0x2bff0], alpha_begin: 0x2c018,
                alpha_instance: 0x2c060, alpha_distance: 57, alpha_row: 60 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [12, 11], face: Some(14), raw: Some((0x2c378, &[0x2c3bc, 0x2c3e0, 0x2c414])), mask: 0xe5 }) },
        Shape { header: 0x2c550, node: 0x2c5a8, root: 0x2c4c8, join: 0x2d418, distance: Some(39), marker: 33, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x2d088, 0x2d0b0], alpha_begin: 0x2d0d8,
                alpha_instance: 0x2d120, alpha_distance: 61, alpha_row: 64 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [12, 11], face: Some(14), raw: None, mask: 0xe5 }) },
        Shape { header: 0x2d508, node: 0x2d560, root: 0x2d48c, join: 0x2e448, distance: Some(36), marker: 33, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x2e0b8, 0x2e0e0], alpha_begin: 0x2e108,
                alpha_instance: 0x2e150, alpha_distance: 57, alpha_row: 62 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [12, 11], face: Some(14), raw: Some((0x2e498, &[0x2e4d8, 0x2e508, 0x2e538, 0x2e56c, 0x2e5b4])), mask: 0xa0 }) },
        Shape { header: 0x30810, node: 0x30868, root: 0x30750, join: 0x316c0, distance: Some(34), marker: 31, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x31330, 0x31358], alpha_begin: 0x31380,
                alpha_instance: 0x313c8, alpha_distance: 55, alpha_row: 58 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 32, barycentrics: [12, 11], face: Some(14), raw: Some((0x316d8, &[0x3171c, 0x31740, 0x31774])), mask: 0xe5 }) },
        Shape { header: 0x318b0, node: 0x31908, root: 0x31828, join: 0x32740, distance: Some(36), marker: 31, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x323c0, 0x323e8], alpha_begin: 0x32410,
                alpha_instance: 0x32458, alpha_distance: 58, alpha_row: 60 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 32, barycentrics: [12, 11], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x32830, node: 0x32888, root: 0x327bc, join: 0x33730, distance: Some(34), marker: 31, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x333b0, 0x333d8], alpha_begin: 0x33400,
                alpha_instance: 0x33448, alpha_distance: 54, alpha_row: 58 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 32, barycentrics: [12, 11], face: None, raw: Some((0x33780, &[0x337c4, 0x337f0, 0x33820, 0x33850, 0x3389c])), mask: 0xa0 }) },
        Shape { header: 0x344f8, node: 0x34550, root: 0x3443c, join: 0x353a8, distance: Some(34), marker: 31, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x35018, 0x35040], alpha_begin: 0x35068,
                alpha_instance: 0x350b0, alpha_distance: 55, alpha_row: 58 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 32, barycentrics: [12, 11], face: Some(14), raw: Some((0x353c0, &[0x35404, 0x35428, 0x3545c])), mask: 0xe5 }) },
        Shape { header: 0x35598, node: 0x355f0, root: 0x35510, join: 0x36400, distance: Some(36), marker: 31, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x36080, 0x360a8], alpha_begin: 0x360d0,
                alpha_instance: 0x36118, alpha_distance: 58, alpha_row: 60 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 32, barycentrics: [12, 11], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x364e8, node: 0x36540, root: 0x36478, join: 0x373b0, distance: Some(34), marker: 31, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x37030, 0x37058], alpha_begin: 0x37080,
                alpha_instance: 0x370c8, alpha_distance: 54, alpha_row: 58 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 32, barycentrics: [12, 11], face: None, raw: Some((0x37400, &[0x37444, 0x37470, 0x374a0, 0x374d0, 0x3751c])), mask: 0xa0 }) },
    ];

const CASCADES_DUAL: [Shape; 18] = [
    Shape { header: 0x1ea0, node: 0x1ef8, root: 0x1e20, join: 0x2d48, distance: Some(47), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x29b8, 0x29e0], alpha_begin: 0x2a08,
                alpha_instance: 0x2a50, alpha_distance: 69, alpha_row: 72 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [40, 39], face: Some(49), raw: Some((0x2d60, &[0x2da4, 0x2dc8, 0x2dfc])), mask: 0xe5 }) },
        Shape { header: 0x2f38, node: 0x2f90, root: 0x2eb0, join: 0x3dc0, distance: Some(49), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x3a48, 0x3a70], alpha_begin: 0x3a98,
                alpha_instance: 0x3ae0, alpha_distance: 71, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [40, 39], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x3eb8, node: 0x3f10, root: 0x3e3c, join: 0x4d88, distance: Some(47), marker: 44, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x4a10, 0x4a38], alpha_begin: 0x4a60,
                alpha_instance: 0x4aa8, alpha_distance: 68, alpha_row: 72 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [40, 39], face: None, raw: Some((0x4dd8, &[0x4e1c, 0x4e48, 0x4e78, 0x4ea8, 0x4ef4])), mask: 0xa0 }) },
        Shape { header: 0x5bc0, node: 0x5c18, root: 0x5b24, join: 0x6a48, distance: Some(47), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x66dc, 0x6704], alpha_begin: 0x6734,
                alpha_instance: 0x6750, alpha_distance: 69, alpha_row: 72 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [39, 40], face: Some(49), raw: Some((0x6a60, &[0x6aa4, 0x6ac8, 0x6afc])), mask: 0xe5 }) },
        Shape { header: 0x6c28, node: 0x6c80, root: 0x6ba4, join: 0x7a88, distance: Some(49), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x772c, 0x7754], alpha_begin: 0x7784,
                alpha_instance: 0x77a0, alpha_distance: 71, alpha_row: 73 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [39, 40], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x7b80, node: 0x7bd8, root: 0x7b04, join: 0x8a60, distance: Some(47), marker: 44, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x8704, 0x872c], alpha_begin: 0x875c,
                alpha_instance: 0x8778, alpha_distance: 68, alpha_row: 72 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [39, 40], face: None, raw: Some((0x8ab0, &[0x8af4, 0x8b20, 0x8b50, 0x8b80, 0x8bcc])), mask: 0xa0 }) },
        Shape { header: 0xd158, node: 0xd1b0, root: 0xd0dc, join: 0xe000, distance: Some(47), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xdc70, 0xdc98], alpha_begin: 0xdcc0,
                alpha_instance: 0xdd08, alpha_distance: 69, alpha_row: 72 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [40, 39], face: Some(49), raw: Some((0xe018, &[0xe05c, 0xe080, 0xe0b4])), mask: 0xe5 }) },
        Shape { header: 0xe1f0, node: 0xe248, root: 0xe168, join: 0xf078, distance: Some(50), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xed00, 0xed28], alpha_begin: 0xed50,
                alpha_instance: 0xed98, alpha_distance: 72, alpha_row: 74 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [40, 39], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0xf170, node: 0xf1c8, root: 0xf0f4, join: 0x10040, distance: Some(47), marker: 44, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0xfcc8, 0xfcf0], alpha_begin: 0xfd18,
                alpha_instance: 0xfd60, alpha_distance: 68, alpha_row: 72 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [40, 39], face: None, raw: Some((0x10090, &[0x100d4, 0x10100, 0x10130, 0x10160, 0x101ac])), mask: 0xa0 }) },
        Shape { header: 0x10e58, node: 0x10eb0, root: 0x10ddc, join: 0x11d00, distance: Some(47), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x11970, 0x11998], alpha_begin: 0x119c0,
                alpha_instance: 0x11a08, alpha_distance: 69, alpha_row: 72 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [40, 39], face: Some(49), raw: Some((0x11d18, &[0x11d5c, 0x11d80, 0x11db4])), mask: 0xe5 }) },
        Shape { header: 0x11ef0, node: 0x11f48, root: 0x11e68, join: 0x12d78, distance: Some(50), marker: 44, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x12a00, 0x12a28], alpha_begin: 0x12a50,
                alpha_instance: 0x12a98, alpha_distance: 72, alpha_row: 74 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [40, 39], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x12e70, node: 0x12ec8, root: 0x12df4, join: 0x13d68, distance: Some(47), marker: 44, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x139f0, 0x13a18], alpha_begin: 0x13a40,
                alpha_instance: 0x13a88, alpha_distance: 68, alpha_row: 72 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 45, barycentrics: [40, 39], face: None, raw: Some((0x13db8, &[0x13dfc, 0x13e28, 0x13e58, 0x13e88, 0x13ed4])), mask: 0xa0 }) },
        Shape { header: 0x18408, node: 0x18460, root: 0x18378, join: 0x19280, distance: Some(36), marker: 33, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x18f14, 0x18f3c], alpha_begin: 0x18f6c,
                alpha_instance: 0x18f88, alpha_distance: 58, alpha_row: 61 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [28, 29], face: Some(38), raw: Some((0x19298, &[0x192dc, 0x19300, 0x19334])), mask: 0xe5 }) },
        Shape { header: 0x19460, node: 0x194b8, root: 0x193dc, join: 0x1a2c0, distance: Some(38), marker: 33, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x19f64, 0x19f8c], alpha_begin: 0x19fbc,
                alpha_instance: 0x19fd8, alpha_distance: 61, alpha_row: 63 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [28, 29], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x1a3b8, node: 0x1a410, root: 0x1a33c, join: 0x1b288, distance: Some(36), marker: 33, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1af2c, 0x1af54], alpha_begin: 0x1af84,
                alpha_instance: 0x1afa0, alpha_distance: 57, alpha_row: 61 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [28, 29], face: None, raw: Some((0x1b2d8, &[0x1b31c, 0x1b348, 0x1b378, 0x1b3a8, 0x1b3f4])), mask: 0xa0 }) },
        Shape { header: 0x1c0a8, node: 0x1c100, root: 0x1c00c, join: 0x1cf18, distance: Some(36), marker: 33, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1cbb4, 0x1cbdc], alpha_begin: 0x1cc0c,
                alpha_instance: 0x1cc28, alpha_distance: 58, alpha_row: 61 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [29, 28], face: Some(38), raw: Some((0x1cf30, &[0x1cf74, 0x1cf98, 0x1cfcc])), mask: 0xe5 }) },
        Shape { header: 0x1d0f8, node: 0x1d150, root: 0x1d074, join: 0x1df58, distance: Some(40), marker: 33, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1dbfc, 0x1dc24], alpha_begin: 0x1dc54,
                alpha_instance: 0x1dc70, alpha_distance: 61, alpha_row: 63 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [29, 28], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x1e050, node: 0x1e0a8, root: 0x1dfd4, join: 0x1eef8, distance: Some(36), marker: 33, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1eb9c, 0x1ebc4], alpha_begin: 0x1ebf4,
                alpha_instance: 0x1ec10, alpha_distance: 57, alpha_row: 61 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 34, barycentrics: [29, 28], face: None, raw: Some((0x1ef48, &[0x1ef8c, 0x1efb8, 0x1efe8, 0x1f018, 0x1f064])), mask: 0xa0 }) },
    ];

const CASCADES_DUAL_WIDE: [Shape; 18] = [
    Shape { header: 0x1fc0, node: 0x2018, root: 0x1f34, join: 0x2e38, distance: Some(55), marker: 52, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x2acc, 0x2af4], alpha_begin: 0x2b24,
                alpha_instance: 0x2b40, alpha_distance: 77, alpha_row: 80 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [47, 48], face: Some(57), raw: Some((0x2e50, &[0x2e94, 0x2eb8, 0x2eec])), mask: 0xe5 }) },
        Shape { header: 0x3018, node: 0x3070, root: 0x2f94, join: 0x3e78, distance: Some(58), marker: 52, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x3b1c, 0x3b44], alpha_begin: 0x3b74,
                alpha_instance: 0x3b90, alpha_distance: 79, alpha_row: 81 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [47, 48], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x3f70, node: 0x3fc8, root: 0x3ef4, join: 0x4e18, distance: Some(55), marker: 52, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x4abc, 0x4ae4], alpha_begin: 0x4b14,
                alpha_instance: 0x4b30, alpha_distance: 76, alpha_row: 80 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [47, 48], face: None, raw: Some((0x4e68, &[0x4eac, 0x4ed8, 0x4f08, 0x4f38, 0x4f84])), mask: 0xa0 }) },
        Shape { header: 0x5c48, node: 0x5ca0, root: 0x5bac, join: 0x6ad0, distance: Some(55), marker: 52, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x6764, 0x678c], alpha_begin: 0x67bc,
                alpha_instance: 0x67d8, alpha_distance: 77, alpha_row: 80 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [48, 47], face: Some(57), raw: Some((0x6ae8, &[0x6b2c, 0x6b50, 0x6b84])), mask: 0xe5 }) },
        Shape { header: 0x6cb0, node: 0x6d08, root: 0x6c2c, join: 0x7b10, distance: Some(57), marker: 52, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x77b4, 0x77dc], alpha_begin: 0x780c,
                alpha_instance: 0x7828, alpha_distance: 79, alpha_row: 81 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [48, 47], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x7c08, node: 0x7c60, root: 0x7b8c, join: 0x8ae8, distance: Some(55), marker: 52, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x878c, 0x87b4], alpha_begin: 0x87e4,
                alpha_instance: 0x8800, alpha_distance: 76, alpha_row: 80 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [48, 47], face: None, raw: Some((0x8b38, &[0x8b7c, 0x8ba8, 0x8bd8, 0x8c08, 0x8c54])), mask: 0xa0 }) },
        Shape { header: 0xf4f8, node: 0xf550, root: 0xf47c, join: 0x103a0, distance: Some(55), marker: 52, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x10010, 0x10038], alpha_begin: 0x10060,
                alpha_instance: 0x100a8, alpha_distance: 77, alpha_row: 80 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [48, 47], face: Some(57), raw: Some((0x103b8, &[0x103fc, 0x10420, 0x10454])), mask: 0xe5 }) },
        Shape { header: 0x10590, node: 0x105e8, root: 0x10508, join: 0x11418, distance: Some(57), marker: 52, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x110a0, 0x110c8], alpha_begin: 0x110f0,
                alpha_instance: 0x11138, alpha_distance: 80, alpha_row: 82 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [48, 47], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x11510, node: 0x11568, root: 0x11494, join: 0x12408, distance: Some(55), marker: 52, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x12090, 0x120b8], alpha_begin: 0x120e0,
                alpha_instance: 0x12128, alpha_distance: 76, alpha_row: 80 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [48, 47], face: None, raw: Some((0x12458, &[0x1249c, 0x124c8, 0x124f8, 0x12528, 0x12574])), mask: 0xa0 }) },
        Shape { header: 0x13220, node: 0x13278, root: 0x131a4, join: 0x140c8, distance: Some(55), marker: 52, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x13d38, 0x13d60], alpha_begin: 0x13d88,
                alpha_instance: 0x13dd0, alpha_distance: 77, alpha_row: 80 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [48, 47], face: Some(57), raw: Some((0x140e0, &[0x14124, 0x14148, 0x1417c])), mask: 0xe5 }) },
        Shape { header: 0x142b8, node: 0x14310, root: 0x14230, join: 0x15140, distance: Some(58), marker: 52, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x14dc8, 0x14df0], alpha_begin: 0x14e18,
                alpha_instance: 0x14e60, alpha_distance: 80, alpha_row: 82 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [48, 47], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x15238, node: 0x15290, root: 0x151bc, join: 0x16130, distance: Some(55), marker: 52, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x15db8, 0x15de0], alpha_begin: 0x15e08,
                alpha_instance: 0x15e50, alpha_distance: 76, alpha_row: 80 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 53, barycentrics: [48, 47], face: None, raw: Some((0x16180, &[0x161c4, 0x161f0, 0x16220, 0x16250, 0x1629c])), mask: 0xa0 }) },
        Shape { header: 0x1cad8, node: 0x1cb30, root: 0x1ca54, join: 0x1d980, distance: Some(44), marker: 41, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1d5f0, 0x1d618], alpha_begin: 0x1d640,
                alpha_instance: 0x1d688, alpha_distance: 66, alpha_row: 69 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 42, barycentrics: [37, 36], face: Some(46), raw: Some((0x1d998, &[0x1d9dc, 0x1da00, 0x1da34])), mask: 0xe5 }) },
        Shape { header: 0x1db70, node: 0x1dbc8, root: 0x1dae8, join: 0x1e9f8, distance: Some(46), marker: 41, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1e680, 0x1e6a8], alpha_begin: 0x1e6d0,
                alpha_instance: 0x1e718, alpha_distance: 69, alpha_row: 71 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 42, barycentrics: [37, 36], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x1eaf0, node: 0x1eb48, root: 0x1ea74, join: 0x1f9e8, distance: Some(44), marker: 41, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x1f670, 0x1f698], alpha_begin: 0x1f6c0,
                alpha_instance: 0x1f708, alpha_distance: 65, alpha_row: 69 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 42, barycentrics: [37, 36], face: None, raw: Some((0x1fa38, &[0x1fa7c, 0x1faa8, 0x1fad8, 0x1fb08, 0x1fb54])), mask: 0xa0 }) },
        Shape { header: 0x20800, node: 0x20858, root: 0x2077c, join: 0x216a8, distance: Some(44), marker: 41, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x21318, 0x21340], alpha_begin: 0x21368,
                alpha_instance: 0x213b0, alpha_distance: 66, alpha_row: 69 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 42, barycentrics: [37, 36], face: Some(46), raw: Some((0x216c0, &[0x21704, 0x21728, 0x2175c])), mask: 0xe5 }) },
        Shape { header: 0x21898, node: 0x218f0, root: 0x21810, join: 0x22720, distance: Some(46), marker: 41, scene: 0,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x223a8, 0x223d0], alpha_begin: 0x223f8,
                alpha_instance: 0x22440, alpha_distance: 69, alpha_row: 71 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 42, barycentrics: [37, 36], face: None, raw: None, mask: 0xe5 }) },
        Shape { header: 0x22818, node: 0x22870, root: 0x2279c, join: 0x23710, distance: Some(44), marker: 41, scene: 1,
            acceptance: Acceptance::Projected(ProjectionShape { material: [0x23398, 0x233c0], alpha_begin: 0x233e8,
                alpha_instance: 0x23430, alpha_distance: 65, alpha_row: 69 }), resolve: None, rich: None,
            carried: Some(CarryShape { instance: 42, barycentrics: [37, 36], face: None, raw: Some((0x23760, &[0x237a4, 0x237d0, 0x23800, 0x23830, 0x2387c])), mask: 0xa0 }) },
    ];

// Both variants keep two barycentric words and an authored primitive ordinal.
const A96B: [Shape; 4] = [
    Shape { header: 0x1e08, node: 0x1e60, root: 0x1d44, join: 0x2d18, distance: Some(31), marker: 32, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x2990, 0x29b8], alpha_begin: 0x29e0, alpha_instance: 0x2a28, alpha_distance: 61, alpha_row: 65 }),
        resolve: Some((&[0x2dac, 0x2dd8, 0x2e08, 0x2e3c, 0x2e84], 35)), rich: Some(Rich { cull: (0x24b8, 37), class: (0x2824, 24), barycentrics: [26, 25] }), carried: None },
    Shape { header: 0x4fa0, node: 0x4ff8, root: 0x4ed4, join: 0x5ea0, distance: Some(38), marker: 39, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x5b20, 0x5b48], alpha_begin: 0x5b70, alpha_instance: 0x5bb8, alpha_distance: 68, alpha_row: 72 }),
        resolve: Some((&[0x5f34, 0x5f60, 0x5f90, 0x5fc4, 0x600c], 42)), rich: Some(Rich { cull: (0x5648, 44), class: (0x59b4, 49), barycentrics: [26, 25] }), carried: None },
    Shape { header: 0x9598, node: 0x95f0, root: 0x94d0, join: 0xa4b8, distance: Some(21), marker: 22, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xa130, 0xa158], alpha_begin: 0xa180, alpha_instance: 0xa1c8, alpha_distance: 51, alpha_row: 55 }),
        resolve: Some((&[0xa54c, 0xa578, 0xa5a8, 0xa5dc, 0xa624], 24)), rich: Some(Rich { cull: (0x9c58, 27), class: (0x9fc4, 8), barycentrics: [16, 15] }), carried: None },
    Shape { header: 0xc740, node: 0xc798, root: 0xc680, join: 0xd650, distance: Some(28), marker: 29, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xd2d0, 0xd2f8], alpha_begin: 0xd320, alpha_instance: 0xd368, alpha_distance: 58, alpha_row: 62 }),
        resolve: Some((&[0xd6e4, 0xd710, 0xd740, 0xd770, 0xd7bc], 31)), rich: Some(Rich { cull: (0xcdf8, 34), class: (0xd164, 39), barycentrics: [16, 15] }), carried: None },
];

const B1E1: [Shape; 4] = [
    Shape { header: 0x1d20, node: 0x1d78, root: 0x1c58, join: 0x2c30, distance: Some(29), marker: 30, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x28a8, 0x28d0], alpha_begin: 0x28f8, alpha_instance: 0x2940, alpha_distance: 58, alpha_row: 62 }),
        resolve: Some((&[0x2cc4, 0x2cf0, 0x2d20, 0x2d54, 0x2d9c], 31)), rich: Some(Rich { cull: (0x23d0, 34), class: (0x273c, 22), barycentrics: [23, 21] }), carried: None },
    Shape { header: 0x4e90, node: 0x4ee8, root: 0x4dcc, join: 0x5d68, distance: Some(32), marker: 33, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x59e8, 0x5a10], alpha_begin: 0x5a38, alpha_instance: 0x5a80, alpha_distance: 62, alpha_row: 66 }),
        resolve: Some((&[0x5dfc, 0x5e28, 0x5e58, 0x5e88, 0x5ed4], 35)), rich: Some(Rich { cull: (0x5530, 38), class: (0x587c, 43), barycentrics: [23, 21] }), carried: None },
    Shape { header: 0x8ad8, node: 0x8b30, root: 0x8a14, join: 0x99f8, distance: Some(23), marker: 24, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x9670, 0x9698], alpha_begin: 0x96c0, alpha_instance: 0x9708, alpha_distance: 52, alpha_row: 56 }),
        resolve: Some((&[0x9a8c, 0x9ab8, 0x9ae8, 0x9b1c, 0x9b64], 25)), rich: Some(Rich { cull: (0x9198, 28), class: (0x9504, 16), barycentrics: [17, 13] }), carried: None },
    Shape { header: 0xbc58, node: 0xbcb0, root: 0xbb94, join: 0xcb40, distance: Some(24), marker: 25, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xc7c0, 0xc7e8], alpha_begin: 0xc810, alpha_instance: 0xc858, alpha_distance: 52, alpha_row: 56 }),
        resolve: Some((&[0xcbd4, 0xcc00, 0xcc30, 0xcc60, 0xccac], 27)), rich: Some(Rich { cull: (0xc308, 30), class: (0xc654, 6), barycentrics: [17, 13] }), carried: None },
];

// The repeated walks carry the same material hit fields through different joins.
const A41F: [Shape; 12] = [
    Shape { header: 0x1fb0, node: 0x2008, root: 0x1ee8, join: 0x2ec0, distance: Some(33), marker: 34, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x2b38, 0x2b60], alpha_begin: 0x2b88, alpha_instance: 0x2bd0, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0x2f54, 0x2f80, 0x2fb0, 0x2fe4, 0x302c], 35)), rich: Some(Rich { cull: (0x2660, 39), class: (0x29cc, 26), barycentrics: [27, 25] }), carried: None },
    Shape { header: 0x3d30, node: 0x3d88, root: 0x3c68, join: 0x4c50, distance: Some(33), marker: 34, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x48c8, 0x48f0], alpha_begin: 0x4918, alpha_instance: 0x4960, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0x4ce4, 0x4d10, 0x4d40, 0x4d74, 0x4dbc], 35)), rich: Some(Rich { cull: (0x43f0, 39), class: (0x475c, 26), barycentrics: [27, 25] }), carried: None },
    Shape { header: 0x7030, node: 0x7088, root: 0x6f68, join: 0x7f30, distance: Some(41), marker: 42, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x7bb0, 0x7bd8], alpha_begin: 0x7c00, alpha_instance: 0x7c48, alpha_distance: 70, alpha_row: 74 }),
        resolve: Some((&[0x7fc4, 0x7ff0, 0x8020, 0x8054, 0x809c], 45)), rich: Some(Rich { cull: (0x76d8, 47), class: (0x7a44, 28), barycentrics: [27, 25] }), carried: None },
    Shape { header: 0x8d10, node: 0x8d68, root: 0x8c44, join: 0x9bf8, distance: Some(41), marker: 42, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x9878, 0x98a0], alpha_begin: 0x98c8, alpha_instance: 0x9910, alpha_distance: 70, alpha_row: 74 }),
        resolve: Some((&[0x9c8c, 0x9cb8, 0x9ce8, 0x9d18, 0x9d64], 44)), rich: Some(Rich { cull: (0x93c0, 47), class: (0x970c, 28), barycentrics: [27, 25] }), carried: None },
    Shape { header: 0xd3b8, node: 0xd410, root: 0xd2f0, join: 0xe2c8, distance: Some(33), marker: 34, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xdf40, 0xdf68], alpha_begin: 0xdf90, alpha_instance: 0xdfd8, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0xe35c, 0xe388, 0xe3b8, 0xe3ec, 0xe434], 37)), rich: Some(Rich { cull: (0xda68, 39), class: (0xddd4, 26), barycentrics: [27, 25] }), carried: None },
    Shape { header: 0xf128, node: 0xf180, root: 0xf060, join: 0x10038, distance: Some(33), marker: 34, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0xfcb0, 0xfcd8], alpha_begin: 0xfd00, alpha_instance: 0xfd48, alpha_distance: 63, alpha_row: 67 }),
        resolve: Some((&[0x100cc, 0x100f8, 0x10128, 0x1015c, 0x101a4], 35)), rich: Some(Rich { cull: (0xf7d8, 39), class: (0xfb44, 26), barycentrics: [27, 25] }), carried: None },
    Shape { header: 0x12418, node: 0x12470, root: 0x1234c, join: 0x13318, distance: Some(41), marker: 42, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x12f98, 0x12fc0], alpha_begin: 0x12fe8, alpha_instance: 0x13030, alpha_distance: 70, alpha_row: 74 }),
        resolve: Some((&[0x133ac, 0x133d8, 0x13408, 0x1343c, 0x13484], 45)), rich: Some(Rich { cull: (0x12ac0, 47), class: (0x12e2c, 28), barycentrics: [27, 25] }), carried: None },
    Shape { header: 0x140f8, node: 0x14150, root: 0x1402c, join: 0x14fd0, distance: Some(41), marker: 42, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x14c50, 0x14c78], alpha_begin: 0x14ca0, alpha_instance: 0x14ce8, alpha_distance: 70, alpha_row: 74 }),
        resolve: Some((&[0x15064, 0x15090, 0x150c0, 0x150f0, 0x1513c], 44)), rich: Some(Rich { cull: (0x14798, 47), class: (0x14ae4, 28), barycentrics: [27, 25] }), carried: None },
    Shape { header: 0x18700, node: 0x18758, root: 0x1863c, join: 0x19610, distance: Some(22), marker: 23, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x19288, 0x192b0], alpha_begin: 0x192d8, alpha_instance: 0x19320, alpha_distance: 52, alpha_row: 56 }),
        resolve: Some((&[0x196a4, 0x196d0, 0x19700, 0x19734, 0x1977c], 27)), rich: Some(Rich { cull: (0x18db0, 28), class: (0x1911c, 15), barycentrics: [16, 7] }), carried: None },
    Shape { header: 0x1a470, node: 0x1a4c8, root: 0x1a3a8, join: 0x1b380, distance: Some(22), marker: 23, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x1aff8, 0x1b020], alpha_begin: 0x1b048, alpha_instance: 0x1b090, alpha_distance: 52, alpha_row: 56 }),
        resolve: Some((&[0x1b414, 0x1b440, 0x1b470, 0x1b4a4, 0x1b4ec], 26)), rich: Some(Rich { cull: (0x1ab20, 28), class: (0x1ae8c, 15), barycentrics: [16, 7] }), carried: None },
    Shape { header: 0x1d760, node: 0x1d7b8, root: 0x1d6a0, join: 0x1e660, distance: Some(30), marker: 31, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x1e2e0, 0x1e308], alpha_begin: 0x1e330, alpha_instance: 0x1e378, alpha_distance: 59, alpha_row: 63 }),
        resolve: Some((&[0x1e6f4, 0x1e720, 0x1e750, 0x1e780, 0x1e7cc], 33)), rich: Some(Rich { cull: (0x1de08, 36), class: (0x1e174, 17), barycentrics: [16, 7] }), carried: None },
    Shape { header: 0x1f440, node: 0x1f498, root: 0x1f37c, join: 0x20318, distance: Some(30), marker: 31, scene: 0,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x1ff98, 0x1ffc0], alpha_begin: 0x1ffe8, alpha_instance: 0x20030, alpha_distance: 59, alpha_row: 63 }),
        resolve: Some((&[0x203ac, 0x203d8, 0x20408, 0x20438, 0x20484], 33)), rich: Some(Rich { cull: (0x1fae0, 36), class: (0x1fe2c, 17), barycentrics: [16, 7] }), carried: None },
];

// The first scene in each variant tests the authored leaf class directly.
// Later scenes use the projected material test and the existing retry joins.
const AFEE: [Shape; 3] = [
    Shape { header: 0x978, node: 0x9e4, root: 0x870, join: 0x15b8, distance: Some(36), marker: 33, scene: 0,
        acceptance: Acceptance::TaggedLeaf, resolve: None, rich: None, carried: None },
    Shape { header: 0x1788, node: 0x17e0, root: 0x1698, join: 0x25d8, distance: Some(38), marker: 30, scene: 1,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x229c, 0x22c4], alpha_begin: 0x22f4,
            alpha_instance: 0x230c, alpha_distance: 54, alpha_row: 52 }),
        resolve: Some((&[0x2630, 0x264c, 0x267c], 34)), rich: None, carried: None },
    Shape { header: 0x2888, node: 0x28e0, root: 0x281c, join: 0x36c8, distance: Some(25), marker: 30, scene: 2,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x339c, 0x33c4], alpha_begin: 0x33f4,
            alpha_instance: 0x340c, alpha_distance: 53, alpha_row: 51 }),
        resolve: None, rich: None, carried: None },
];

const E8C9: [Shape; 5] = [
    Shape { header: 0x908, node: 0x978, root: 0x810, join: 0x1500, distance: Some(33), marker: 31, scene: 0,
        acceptance: Acceptance::TaggedLeaf, resolve: None, rich: None, carried: None },
    Shape { header: 0x16d0, node: 0x1728, root: 0x15c4, join: 0x24e0, distance: Some(32), marker: 26, scene: 1,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x2194, 0x21bc], alpha_begin: 0x21ec,
            alpha_instance: 0x220c, alpha_distance: 50, alpha_row: 48 }),
        resolve: Some((&[0x2538, 0x2558, 0x2584], 27)), rich: None, carried: None },
    Shape { header: 0x2760, node: 0x27b8, root: 0x26f4, join: 0x3560, distance: Some(21), marker: 29, scene: 2,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x3224, 0x324c], alpha_begin: 0x327c,
            alpha_instance: 0x329c, alpha_distance: 49, alpha_row: 47 }),
        resolve: None, rich: None, carried: None },
    Shape { header: 0x3ad0, node: 0x3b28, root: 0x39cc, join: 0x48d8, distance: Some(31), marker: 25, scene: 1,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x458c, 0x45b4], alpha_begin: 0x45e4,
            alpha_instance: 0x4600, alpha_distance: 49, alpha_row: 47 }),
        resolve: Some((&[0x4930, 0x494c, 0x497c], 29)), rich: None, carried: None },
    Shape { header: 0x4b50, node: 0x4ba8, root: 0x4ae8, join: 0x5950, distance: Some(22), marker: 28, scene: 2,
        acceptance: Acceptance::Projected(ProjectionShape { material: [0x5614, 0x563c], alpha_begin: 0x566c,
            alpha_instance: 0x5688, alpha_distance: 48, alpha_row: 46 }),
        resolve: None, rich: None, carried: None },
];

fn site_at(p: &Program, offset: usize, name: &str) -> Option<Site> {
    p.blocks.iter().enumerate().find_map(|(b, block)| {
        block.insts.iter().position(|inst| inst.machine.offset == offset && inst.name() == name)
            .map(|i| (b, i))
    })
}

/// Some variants fold the two clip masks together with a facing test.
/// The compares still share the same candidate distance and run before
/// the first projected material sample in the inner walk.
fn projected_bounds(p: &Program, inner: &Region, node: Site) -> Option<(Value, Word)> {
    let [sample] = inner.samples.as_slice() else { return None };
    let extent = NodeTest::decode(&p.blocks[node.0].insts[node.1]).ok()?.extent;
    let limit = p.blocks[sample.0].insts[sample.1].machine.offset;
    let mut pairs = inner.blocks.iter().flat_map(|&b| {
        let insts = &p.blocks[b].insts;
        insts.iter().filter_map(|lower| {
            if lower.name() != "v_cmp_ge_f32" || lower.machine.offset >= limit { return None; }
            let [distance, minimum] = sources::<2>(lower)?;
            let clip = insts.iter().any(|upper| upper.name() == "v_cmp_lt_f32" && upper.machine.offset < limit
                && upper.machine.offset.abs_diff(lower.machine.offset) <= 0x20
                && sources::<2>(upper) == Some([distance, extent]));
            clip.then_some((distance, Word::Ssa(minimum)))
        })
    });
    let pair = pairs.next()?;
    pairs.next().is_none().then_some(pair)
}

fn shape(program: &str) -> Option<(&'static [u32], &'static [Shape])> {
    let plan: (&[u32], &[Shape]) = match program {
        "17829ac71aab4e8d" => (&[24, 8], &PROJECTED),
        "b0f711280e298008" => (&[16, 8], &UNSAMPLED),
        "9701445db7a7e2f9" => (&[8], &RICH),
        "f656e96a62bb116b" => (&[8], &RICH_HIGH),
        "a41f0b553a07e79d" => (&[8], &A41F),
        "afeea48bbb9913ad" => (&[40, 24, 8], &AFEE),
        "e8c962358d862e3f" => (&[40, 24, 8], &E8C9),
        "c2d3fdeffa839418" => (&[16, 8], &cascades::C2D3),
        "d50c03da6d935d87" => (&[16, 8], &cascades::D50C),
        "e9c39e7efe3c508d" => (&[16, 8], &cascades::E9C3),
        "fb515ca95d694c18" => (&[24, 8], &cascades::FB51),
        "ffd9788ba9fec033" => (&[24, 8], &cascades::FFD9),
        "a96bb7e19625fc8d" => (&[8], &A96B),
        "b1e1f8b58b12a8bb" => (&[8], &B1E1),
        "881646f629ed5b13" => (&[8], &RICH_GROUP_1),
        "534b3645dd344ab2" => (&[8], &RICH_GROUP_2),
        "813783478ebb80e6" => (&[8], &RICH_GROUP_3),
        "221925bf9ed4e06e" => (&[8], &RICH_GROUP_4),
        "22f3f0f74693bff9" => (&[8], &RICH_GROUP_5),
        "a1b20bc47e3c9597" => (&[24, 8], &PROJECTED_SPLIT),
        "9ad3577822ed8af2" => (&[16, 8], &CASCADES),
        "43ce3255529b200a" => (&[16, 8], &CASCADES_WIDE),
        "1250dc0656b3c091" => (&[24, 8], &CASCADES_FAR),
        "693d1d787d4a22eb" => (&[24, 8], &CASCADES_DUAL),
        "7ec122fc9eedf367" => (&[24, 8], &CASCADES_DUAL_WIDE),
        _ => return None,
    };
    Some(plan)
}

pub(crate) fn views(program: &str) -> &'static [u32] {
    shape(program).map_or(&[], |(views, _)| views)
}

pub(crate) fn matched(p: &Program, st: &Structured, res: &Resources, program: &str) -> Option<Vec<Directional>> {
    let (_, shapes) = shape(program)?;
    let regions = regions(p, st, res);
    if p.wave64 || !st.wide.is_empty() || regions.len() != shapes.len() * 2 || res.bvh.len() != regions.len() {
        return None;
    }
    let mut walks = regions.chunks_exact(2).zip(shapes).map(|(pair, shape)| {
        let [region, inner] = pair else { return None };
        let [(preheader, header)] = *region.entries.as_slice() else { return None };
        let &(from, last) = region.exits.last()?;
        let [inner_node] = *inner.nodes.as_slice() else { return None };
        let (latch, exit) = if let ir::Exit::Jump(join) = p.blocks[last].exit
            && p.blocks[last].preds == [from]
        {
            (last, join)
        } else {
            (from, last)
        };
        let (node_b, node_i) = site_at(p, shape.node, "image_bvh_intersect_ray")?;
        if p.blocks[header].offset != shape.header || p.blocks[exit].offset != shape.join
            || !region.blocks.contains(&inner.header) || !region.nodes.contains(&(node_b, node_i))
            || inner.samples.len() != usize::from(matches!(shape.acceptance, Acceptance::Projected(_)))
        {
            return None;
        }
        let shims = region.exits.iter().take(region.exits.len() - 1).map(|&(from, to)| {
            (p.blocks[to].preds == [from] && p.blocks[to].exit == ir::Exit::Jump(exit)).then_some(to)
        }).collect::<Option<Vec<_>>>()?;
        let node = NodeTest::decode(&p.blocks[node_b].insts[node_i]).ok()?;
        let direction = if matches!(shape.acceptance, Acceptance::TaggedLeaf) {
            // These walks copy the scalar direction into VGPRs beside the
            // outer node test. The query replaces that block, so read the
            // original SSA sources of those copies at the walk entry.
            let entry_word = |value| {
                if region.live_in.contains(&value) {
                    return Some(value);
                }
                let copy = p.blocks[node_b].insts[..node_i].iter().find(|inst| {
                    inst.name() == "v_mov_b32" && inst.writes.iter().any(|&(_, word)| word == value)
                })?;
                let [source] = sources::<1>(copy)?;
                region.live_in.contains(&source).then_some(source)
            };
            let [x, y, z] = node.direction;
            [entry_word(x)?, entry_word(y)?, entry_word(z)?]
        } else {
            node.direction
        };
        let incoming = |v| {
            let block = &p.blocks[header];
            let index = block.preds.iter().position(|&pred| pred == preheader)?;
            Some(block.phis.iter().find(|phi| phi.value == v).map_or(v, |phi| phi.args[index]))
        };
        let extent = incoming(node.extent)?;
        let (triangle_distance, minimum) = match region.intervals.as_slice() {
            [clip] if clip.node == inner_node && clip.lower_check.accepts && clip.upper_check.accepts =>
                (clip.distance, clip.minimum),
            [] if matches!(shape.acceptance, Acceptance::Projected(_)) => projected_bounds(p, inner, inner_node)?,
            _ => return None,
        };
        let join = &p.blocks[exit];
        let edge = join.preds.iter().position(|&pred| pred == latch)?;
        let output = |reg| join.phis.iter().find(|phi| phi.reg == Reg::V(reg)).map(|phi| phi.args[edge]);
        let hit = output(shape.marker)?;
        let distance = match shape.distance {
            Some(reg) => Some(output(reg)?),
            None => None,
        };
        let resolve = if let Some((loads, marker)) = shape.resolve {
            let loads = loads.iter().map(|&at| site_at(p, at, "global_load_dword")).collect::<Option<_>>()?;
            Some((loads, output(marker)?))
        } else {
            None
        };
        let incoming_reg = |reg| p.blocks[header].phis.iter().find(|phi| phi.reg == Reg::V(reg))
            .and_then(|phi| incoming(phi.value));
        let carried = if let Some(carry) = &shape.carried {
            let [u, v] = carry.barycentrics;
            let face = match carry.face {
                Some(reg) => Some((output(reg)?, incoming_reg(reg)?)),
                None => None,
            };
            Some(Carried { instance: output(carry.instance)?, source: incoming_reg(carry.instance)?,
                marker: incoming_reg(shape.marker)?, barycentrics: [incoming_reg(u)?, incoming_reg(v)?], face })
        } else { None };
        let (cull_mode, class_mode, barycentrics) = if let Some(rich) = &shape.rich {
            let read = |(offset, reg), name| {
                let (b, i) = site_at(p, offset, name)?;
                p.blocks[b].insts[i].read(Reg::V(reg))
            };
            let cull = read(rich.cull, "v_bfe_i32")?;
            let class = read(rich.class, "v_and_b32")?;
            let [i, j] = rich.barycentrics;
            (Some(cull), Some(class), Some([output(i)?, output(j)?]))
        } else if let Some(carry) = &shape.carried {
            let [u, v] = carry.barycentrics;
            (None, None, Some([output(u)?, output(v)?]))
        } else {
            (None, None, None)
        };
        let (projection, rejects_tagged, mask, reverse_cull) = match &shape.acceptance {
            Acceptance::Projected(projection) => {
                let alpha = site_at(p, projection.alpha_begin, "s_load_dwordx4")
                    .or_else(|| site_at(p, projection.alpha_begin, "v_mad_f32"))?;
                let identity = site_at(p, projection.alpha_instance, "global_load_dword")?;
                let cutoff = p.blocks[alpha.0].insts.iter().find(|inst| inst.name() == "buffer_load_dword")?;
                let alpha_test = p.blocks[alpha.0].insts.iter().enumerate().find_map(|(i, inst)| {
                    if inst.name() == "v_cmp_ge_f32" { Some((i, sources::<2>(inst)?)) } else { None }
                })?;
                let alpha_inputs = [p.blocks[identity.0].insts[identity.1].writes.first()?.1,
                    triangle_distance, cutoff.read(Reg::V(projection.alpha_row))?];
                let distance_is_used = p.blocks[alpha.0].insts.iter()
                    .any(|inst| inst.read(Reg::V(projection.alpha_distance)) == Some(triangle_distance));
                if !distance_is_used || alpha.0 != identity.0 || !inner.blocks.contains(&alpha.0) {
                    return None;
                }
                let material = [site_at(p, projection.material[0], "buffer_load_dword")?,
                    site_at(p, projection.material[1], "buffer_load_dword")?];
                (Some(Projection { material, alpha, alpha_inputs, alpha_test }), None, shape.carried.as_ref().map_or(0xa0, |carry| carry.mask), false)
            }
            Acceptance::TaggedLeaf => (None, None, 0xff, false),
            Acceptance::Masked(offset) => {
                let (b, i) = site_at(p, *offset, "v_and_b32")?;
                let mode = p.blocks[b].insts[i].read(Reg::V(14))?;
                (None, Some(mode), 0xc0, true)
            }
        };
        let mut blocks = region.blocks.clone();
        blocks.extend(shims);
        blocks.sort_unstable();
        let dead = region.live_out.iter().copied().filter(|v| {
            *v != hit && Some(*v) != distance && resolve.as_ref().is_none_or(|(_, marker)| *v != *marker)
                && barycentrics.is_none_or(|words| !words.contains(v))
                && carried.as_ref().is_none_or(|carry| carry.instance != *v && carry.face.is_none_or(|(out, _)| out != *v))
                && !st.masks.contains_key(v) && !st.highs.contains_key(v) && !st.scc_some.contains_key(v)
        }).collect();
        let walk = Walk { header, latch, exit, blocks, setup: Vec::new(),
            root_test: Some(site_at(p, shape.root, "s_load_dword")?),
            origin: node.origin, direction, minimum,
            extent, hit, distance, dead };
        Some(Directional { walk, scene: shape.scene, projection, rejects_tagged,
            tagged_leaf: matches!(shape.acceptance, Acceptance::TaggedLeaf), mask, reverse_cull, cull_mode, class_mode, barycentrics, resolve, carried, carry_plan: None })
    }).collect::<Option<Vec<_>>>()?;
    if shapes.iter().any(|shape| shape.carried.is_some()) {
        let plan = carry_plan(p, shapes, &walks)?;
        walks.first_mut()?.carry_plan = Some(plan);
    }
    Some(walks)
}

/// Follow the original instance pointer through the joins that select among
/// several rays. The native instance, geometry and primitive words take
/// exactly those edges, including when a later scene is absent.
fn carry_plan(p: &Program, shapes: &[Shape], walks: &[Directional]) -> Option<CarryPlan> {
    let mut plan = CarryPlan::default();
    let mut phis = std::collections::HashMap::new();
    let mut definitions = std::collections::HashMap::new();
    for (b, block) in p.blocks.iter().enumerate() {
        phis.extend(block.phis.iter().map(|phi| (phi.value, (b, &phi.args[..]))));
        for (i, inst) in block.insts.iter().enumerate() {
            definitions.extend(inst.writes.iter().map(|&(_, value)| (value, (b, i))));
        }
    }
    for walk in walks {
        let carry = walk.carried.as_ref()?;
        plan.aliases.insert(carry.instance, Some(carry.instance));
    }
    let mut requests = Vec::new();
    for (shape, walk) in shapes.iter().zip(walks) {
        requests.push(walk.carried.as_ref()?.source);
        if let Some((at, loads)) = shape.carried.as_ref()?.raw {
            let (b, i) = site_at(p, at, "v_lshrrev_b32")?;
            let Fields::Valu(alu) = &p.blocks[b].insts[i].fields else { return None };
            let [_, Operand::Vector { reg, dwords: 1 }] = *alu.src.as_slice() else { return None };
            let pointer = p.blocks[b].insts[i].read(Reg::V(reg))?;
            let fields = [Some(0), None, Some(1), None, Some(2)];
            for (&at, field) in loads.iter().zip(fields) {
                let site = site_at(p, at, "global_load_dword")?;
                plan.loads.entry(site.0).or_default().push((site, Some(pointer), field));
            }
            requests.push(pointer);
        }
    }
    let removed = walks.iter().flat_map(|pass| pass.walk.blocks.iter().copied()
        .filter(|&b| b != pass.walk.header && b != pass.walk.latch)).collect::<std::collections::HashSet<_>>();
    let mut pending = requests;
    while let Some(value) = pending.pop() {
        if plan.aliases.contains_key(&value) { continue; }
        if let Some(&(block, args)) = phis.get(&value) {
            // Insert this phi before visiting its inputs. Code generation
            // checks that every retained predecessor supplies the payload.
            plan.aliases.insert(value, Some(value));
            let args = p.blocks[block].preds.iter().zip(args).map(|(&pred, &arg)| {
                (!removed.contains(&pred)).then_some(arg)
            }).collect::<Vec<_>>();
            pending.extend(args.iter().flatten().copied());
            plan.joins.entry(block).or_default().push((value, args));
        } else {
            let &(b, i) = definitions.get(&value)?;
            let inst = &p.blocks[b].insts[i];
            if inst.name() != "v_mov_b32" { return None; }
            let Fields::Valu(alu) = &inst.fields else { return None };
            let alias = match *alu.src.as_slice() {
                [Operand::Vector { reg, dwords: 1 }] => Some(inst.read(Reg::V(reg))?),
                [Operand::Const(code)] if crate::resource::inline(code) == Some(0) => None,
                _ => return None,
            };
            plan.aliases.insert(value, alias);
            pending.extend(alias);
        }
    }
    Some(plan)
}
