//! The GPU pass meter normally ranks its busiest pipelines. With
//! `VICTORY_RT_AUDIT=1` it also reports every BVH builder or traversal
//! pipeline and gives each recorded command its own timestamp span.

use super::{ELEMENT_BYTES, Element, PERFORM_UPDATE, dword, title_bytes};
use std::sync::Mutex;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use victory_shader::{Container, FourCC, gfx10, native_programs, spill};

#[cfg(all(test, feature = "diagnostics"))]
pub(crate) mod scene;

pub(super) fn on() -> bool {
    crate::asked_for!("VICTORY_RT_AUDIT")
}

pub(crate) fn shader(hash: &str, stage: &str, bytes: &[u8]) -> Option<&'static str> {
    if !on() {
        return None;
    }
    let c = Container::parse(bytes).ok()?;
    let part = c.part(FourCC::DXIL).or_else(|| c.part(FourCC::ACCC))?;
    let programs = native_programs(part.data).ok()?;
    let mut narrow = 0;
    let mut wide = 0;
    for program in &programs {
        for inst in gfx10::decode(&program.code).into_iter().flatten() {
            match inst.name() {
                Some("image_bvh_intersect_ray") => narrow += 1,
                Some("image_bvh64_intersect_ray") => wide += 1,
                _ => {}
            }
        }
    }
    let pass = if wide + narrow != 0 {
        "BVH traversal"
    } else if stage == "compute" && programs.iter().any(spill::is_spilled) {
        "BVH builder"
    } else {
        return None;
    };
    tracing::info!(hash, stage, pass, narrow, wide, "RT shader inventory");
    Some(pass)
}

#[derive(Default)]
struct Builds {
    calls: u64,
    elements: u64,
    invalid: u64,
    top: u64,
    bottom: u64,
    updates: u64,
    postbuilds: u64,
    recent: [[(u64, u64); 2]; 2],
}

static BUILDS: Mutex<Builds> = Mutex::new(Builds {
    calls: 0, elements: 0, invalid: 0, top: 0, bottom: 0, updates: 0, postbuilds: 0,
    recent: [[(0, 0); 2]; 2],
});

pub(super) fn batch(n: u32, at: u64) {
    if !on() {
        return;
    }
    let bytes = title_bytes(at, (n as usize).min(4096) * ELEMENT_BYTES).unwrap_or_default();
    let mut builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
    builds.calls += 1;
    builds.elements += u64::from(n);
    builds.invalid += u64::from(n) - (bytes.len() / ELEMENT_BYTES) as u64;
    let frame = crate::frame::current();
    for bytes in bytes.chunks_exact(ELEMENT_BYTES) {
        let Some(element) = Element::parse(bytes).filter(|e| e.desc.plausible()) else {
            builds.invalid += 1;
            continue;
        };
        let inputs = element.desc.inputs;
        builds.top += u64::from(inputs.top);
        builds.bottom += u64::from(!inputs.top);
        builds.updates += u64::from(inputs.flags & PERFORM_UPDATE != 0);
        builds.postbuilds += u64::from(element.postbuilds);
        let history = &mut builds.recent[usize::from(inputs.top)];
        if history[0].0 < frame {
            history[1] = history[0];
            history[0] = (frame, element.desc.dest);
        }
        if builds.top + builds.bottom <= 12 {
            tracing::info!(desc = ?element.desc, posts = element.postbuilds, "RT batched build sample");
        }
    }
    if builds.calls == 1 || builds.calls.is_multiple_of(128) {
        tracing::info!(
            frame, calls = builds.calls, elements = builds.elements,
            invalid = builds.invalid, top = builds.top, bottom = builds.bottom,
            updates = builds.updates, postbuilds = builds.postbuilds, "RT batched build totals"
        );
    }
}

/// A bounded sample at the first by-address use on a list, read only after
/// that list's fence. Only aggregate bounds and reference results are logged.
pub(crate) struct Sample {
    pub(crate) buffer: crate::texback::ReadBack,
    pub(crate) frame: u64,
    pub(crate) kind: &'static str,
    pub(crate) len: usize,
}

pub(crate) fn sample_addresses(frame: u64) -> Option<[(u64, u64); 2]> {
    if !crate::asked_for!("VICTORY_RT_SAMPLE") || !frame.is_multiple_of(180) {
        return None;
    }
    let builds = BUILDS.lock().unwrap_or_else(|e| e.into_inner());
    (builds.elements != 0).then(|| builds.recent.map(|[latest, previous]| {
        if latest.0 < frame { latest } else { previous }
    }))
}

impl Sample {
    pub(crate) fn report(&self) {
        use victory_shader::bvh;
        // SAFETY: the submission containing this copy has landed.
        let b = unsafe { std::slice::from_raw_parts(self.buffer.data(), self.len) };
        let header = dword(b, 0);
        let nodes = dword(b, 4);
        let root = dword(b, 48);
        let version = header & 0xffff;
        let packed = header >> 16 & 0x100 != 0;
        let offset = u64::from(root >> 3) * 64;
        let kind = bvh::kind(u64::from(root));
        let required = if kind == 5 { 112 } else { 64 };
        let within = root != bvh::NONE && offset != 0 && offset + required <= u64::from(nodes) * 64;
        let mut finite_bounds = 0;
        let mut reference_box_hits = 0;
        let mut child_count = 0;
        let root_sampled = within && offset + required <= self.len as u64;
        if version == 6 && !packed && root_sampled && matches!(kind, 4 | 5) {
            let mut words = [0; 28];
            for (i, dst) in words.iter_mut().take(required as usize / 4).enumerate() {
                *dst = dword(b, offset as usize + i * 4);
            }
            let children = bvh::children(&words);
            let boxes = if kind == 4 { bvh::boxes16(&words) } else { bvh::boxes32(&words) };
            for (child, bounds) in children.into_iter().zip(boxes) {
                if child == bvh::NONE {
                    continue;
                }
                child_count += 1;
                if !bounds.iter().all(|v| v.is_finite()) || (0..3).any(|i| bounds[i] > bounds[i + 3]) {
                    continue;
                }
                finite_bounds += 1;
                let center = |i: usize| bounds[i].midpoint(bounds[i + 3]);
                let ray = bvh::Ray::new([bounds[0], center(1), center(2)], [1., 0.0001, 0.0001], f32::MAX);
                reference_box_hits += u32::from(bvh::intersect(&words, kind, &ray, true).contains(&child));
            }
        }
        tracing::info!(
            frame = self.frame, structure = self.kind, version, packed, nodes, root_kind = kind, root_sampled,
            child_count, finite_bounds, reference_box_hits, "RT GPU BVH sample"
        );
    }
}

pub(crate) fn feature(size: u32, hr: i32) {
    static QUERIES: AtomicU64 = AtomicU64::new(0);
    if on() && QUERIES.fetch_add(1, Relaxed) < 8 {
        tracing::info!(size, hr, tier = if hr == 0 { 11 } else { 0 }, "RT OPTIONS5 query");
    }
}
