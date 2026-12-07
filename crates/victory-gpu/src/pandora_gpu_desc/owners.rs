//! `GPU descriptors, the card's memory by owner` (diagnostics builds): what
//! the views of the bindless heap show, and what each kind of thing they
//! show holds of the card's memory. A view holds none: the line says what
//! the things viewed hold, so that a build in which views drag memory along
//! again (N212: 13 GB of host copies made for views and kept by their
//! slots) shows it by owner.

use std::collections::HashSet;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering::Relaxed};

use crate::descriptor::View;
use crate::object::This;

/// A kind of thing views show: how many views, and the distinct things and
/// their bytes on the card.
#[derive(Default)]
struct Kind {
    views: u64,
    things: HashSet<usize>,
    bytes: u64,
}

impl Kind {
    fn add(&mut self, thing: usize, bytes: u64) {
        self.views += 1;
        if thing != 0 && self.things.insert(thing) {
            self.bytes += bytes;
        }
    }

    fn text(&self) -> String {
        format!("{} views of {} ({} MB)", self.views, self.things.len(), self.bytes >> 20)
    }
}

/// Uploads by filled texture since the start (its memory): those uploaded
/// again and again say what tells of memory that did not change.
static UPLOADS: std::sync::Mutex<Option<std::collections::HashMap<usize, (u64, u64, u64)>>> = std::sync::Mutex::new(None);

/// Filled texture `resource` (its memory at `at`, `len` bytes) was uploaded.
pub(super) fn uploaded(resource: usize, at: u64, len: u64) {
    let mut uploads = UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
    let entry = uploads.get_or_insert_with(Default::default).entry(resource).or_insert((0, at, len));
    entry.0 += 1;
}

/// Every eighth line (the lines come once a second): the walk takes a lock
/// per view.
pub(super) fn line() {
    static LINES: AtomicU64 = AtomicU64::new(0);
    if LINES.fetch_add(1, Relaxed) % 8 != 0 {
        return;
    }
    {
        let uploads = UPLOADS.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(uploads) = uploads.as_ref() {
            let mut most: Vec<_> = uploads.iter().map(|(&r, &(n, at, len))| (n, r, at, len)).collect();
            most.sort_unstable_by_key(|m| std::cmp::Reverse(m.0));
            let again = most.iter().filter(|m| m.0 > 1).count();
            let text: Vec<String> = most
                .iter()
                .take(10)
                .map(|&(n, r, at, len)| {
                    let kind = crate::resource::texture_kind(r as This).map_or_else(|| "?".into(), |(w, h, f)| format!("{w}x{h} f{f}"));
                    let pages = match crate::pandora_pagetiles::signature(at as usize, len as usize) {
                        Some(_) => "certain",
                        None => "unavailable",
                    };
                    format!("{n}x {kind} at {at:#x}+{len:#x} pages {pages}")
                })
                .collect();
            tracing::info!(
                "GPU descriptors, uploads of filled textures since the start: {} textures, {again} of them more than once; the most: {}",
                most.len(),
                text.join("; ")
            );
        }
    }
    let started = std::time::Instant::now();
    let (slots, windows, spans, waiting) = {
        let book = super::read();
        let slots: Vec<(u64, super::Slot)> = book.views.iter().map(|(&key, &slot)| (key, slot)).collect();
        (slots, book.windows.len(), book.spans.len(), book.retired.len())
    };
    // Filled textures by what their views show, the title's own textures on
    // the card (TR, streamed over its pages, host-written), buffers with a
    // view of their own, and views of nothing.
    let [mut shown, mut stand_in, mut tr, mut streamed, mut written, mut buffers, mut none] =
        std::array::from_fn::<Kind, 7, _>(|_| Kind::default());
    for (key, slot) in &slots {
        let Some(view) = crate::descriptor::view_of_key(*key) else {
            none.add(0, 0);
            continue;
        };
        if matches!(&view, View::Placed(_, r, _) if r[0] == 1) {
            buffers.add(0, 0);
            continue;
        }
        let resource = slot.resources[0];
        if resource == 0 {
            none.add(0, 0);
            continue;
        }
        let this = resource as This;
        if crate::resource::buffer_bytes(this).is_some() {
            buffers.add(resource, 0);
            continue;
        }
        if super::fills_from_title(resource) {
            match super::shows(resource) {
                super::Shown::Copy(copy) => shown.add(Arc::as_ptr(&copy) as usize, copy.bytes),
                super::Shown::StandIn => stand_in.add(resource, 0),
                super::Shown::Other => match crate::resource::made_copy(this) {
                    Some(copy) => written.add(Arc::as_ptr(&copy) as usize, copy.bytes),
                    None => none.add(0, 0),
                },
            }
            continue;
        }
        match crate::resource::made_copy(this) {
            Some(copy) if copy.tr.is_some() => tr.add(Arc::as_ptr(&copy) as usize, copy.bytes),
            Some(copy) if copy.streamed.is_some() => streamed.add(Arc::as_ptr(&copy) as usize, copy.bytes),
            Some(copy) => written.add(Arc::as_ptr(&copy) as usize, copy.bytes),
            None => none.add(0, 0),
        }
    }
    // The queue's side: host copies made and not shown yet (their upload has
    // not run), and the stand-ins' textures by whether their memory is mapped.
    let tracked: Vec<(usize, u64, u64, bool)> = {
        let filled = super::FILLED.lock().unwrap_or_else(|e| e.into_inner());
        filled.tracked.iter().map(|(&r, w)| (r, w.at, w.len, w.shown.is_some())).collect()
    };
    let (mut coming, mut coming_bytes, mut older, mut older_bytes) = (0u64, 0u64, 0u64, 0u64);
    let (mut mapped, mut mapped_bytes, mut away, mut away_bytes) = (0u64, 0u64, 0u64, 0u64);
    for &(r, at, len, is_shown) in &tracked {
        let copy = crate::resource::made_copy(r as This);
        if !is_shown {
            if let Some(copy) = &copy {
                coming += 1;
                coming_bytes += copy.bytes;
            }
            if crate::texture::mapped_bytes(at as *const u8, len as usize) == 0 {
                away += 1;
                away_bytes += len;
            } else {
                mapped += 1;
                mapped_bytes += len;
            }
        } else if let (Some(copy), super::Shown::Copy(seen)) = (&copy, super::shows(r))
            && !Arc::ptr_eq(copy, &seen)
        {
            // A copy with more levels on its way: the one shown lives on
            // beside it until then.
            older += 1;
            older_bytes += seen.bytes;
        }
    }
    let [alive, alive_bytes] = [0, 1].map(|i| crate::resource::KINDS[i].load(Relaxed));
    let twins = crate::resource::TWINS[0].load(Relaxed);
    tracing::info!(
        "GPU descriptors, the card's memory by owner (views hold none): textures the title fills, shown by a host copy: {}; such textures showing the stand-in: {} views of {} ({} of them mapped now, {} MB of title memory; {} not mapped, {} MB), {coming} host copies of them made and not shown yet ({} MB), {older} copies shown beside a larger one being filled ({} MB); all host copies of textures the title fills alive: {alive} ({} MB); TR textures: {}; streamed textures over the title's pages: {}; textures the host renders to or writes: {}, {twins} depth twins; buffers with a view of their own: {} views; views of nothing (null, or a resource gone): {}; {windows} window views and {spans} span views of native buffers (no memory of their own); {waiting} slots waiting to be given back; {} filled textures tracked; the walk took {:.1} ms",
        shown.text(),
        stand_in.views,
        stand_in.things.len(),
        mapped,
        mapped_bytes >> 20,
        away,
        away_bytes >> 20,
        coming_bytes >> 20,
        older_bytes >> 20,
        alive_bytes >> 20,
        tr.text(),
        streamed.text(),
        written.text(),
        buffers.views,
        none.views,
        tracked.len(),
        started.elapsed().as_secs_f64() * 1e3,
    );
}
