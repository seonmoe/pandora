//! [nv-draw] What a recording's host list holds from its last draw or
//! dispatch, kept per title list (`crate::draw::State`) so that the next one
//! sets only what changed, the way a PC renderer binds: state set once and
//! reused while nothing it was made from changed (`VICTORY_DRAW_FAST=1`,
//! included in `VICTORY_NATIVE=1`; `VICTORY_DRAW_FAST=0` turns it off).
//!
//! Not the descriptor tables (`crate::draw::State::tables`,
//! `crate::pandora_desc_publish`): the rest of a draw's binding.
//!
//! - Vertex and index buffers: the title's views (of the slots the pipeline
//!   reads) and the host views made from them. Found, brought up to date
//!   (or kept, for a native copy) and set once; the next draw with the same
//!   views records nothing.
//! - The depth target's twin use, once per depth target.
//! - User data: the words the host list holds per root parameter; only a
//!   changed run of words is set.
//! - Root views: the host address found for a title address.
//! - Whether a draw is one of the title's bakes (`State::early_textures`).
//!
//! Every entry holds the environment it was made in ([`Env`]): the host
//! list it was set on, that list's moves ([`crate::host::HostList::moves`]:
//! every title write it records, TR state changes and alias handoffs,
//! texture state changes), and the generations of the maps the lookups read
//! ([`Globals`]: host copies, TR buffers, unified ranges). Any change of
//! those, a list reset, a replay (a cut onto another host list, internal
//! work that set its own state) or a resource recreated invalidates it.
//! The global generations are read before the lookups they guard, the
//! list's moves after them (only the recording thread moves its list), so
//! an entry is never newer than what it was made from.

#[cfg(windows)]
use crate::host::HostList;

/// `VICTORY_DRAW_FAST=1`, or `VICTORY_NATIVE=1` without `VICTORY_DRAW_FAST=0`.
pub(crate) fn on() -> bool {
    #[cfg(test)]
    if let Some(on) = FORCED.get() {
        return on;
    }
    let on = crate::asked_for!("VICTORY_DRAW_FAST", crate::asked_for!("VICTORY_NATIVE"));
    static SAID: std::sync::Once = std::sync::Once::new();
    if on {
        SAID.call_once(|| tracing::info!("draws set only the state that changed since the last one (VICTORY_DRAW_FAST)"));
    }
    on
}

#[cfg(test)]
thread_local! {
    static FORCED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Tests: [`on`] on this thread whatever the environment says.
#[cfg(test)]
pub(crate) fn force(on: Option<bool>) {
    FORCED.set(on);
}

/// The generations of the process-wide maps a draw's lookups read.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Globals {
    /// Host copies of title buffers ([`crate::shadow::changes`]).
    pub(crate) changes: u64,
    /// TR buffers and groups ([`crate::pandora_tr::generation`]).
    pub(crate) tr: u64,
    /// Unified ranges ([`crate::pandora_unified::generation`]).
    pub(crate) unified: u64,
    /// Immutable engine buffer generations used by IA bindings.
    pub(crate) geometry: u64,
}

impl Globals {
    #[cfg(windows)]
    pub(crate) fn now() -> Self {
        Globals {
            changes: crate::shadow::changes(), tr: crate::pandora_tr::generation(), unified: crate::pandora_unified::generation(),
            geometry: crate::pandora_engine_geo::version(),
        }
    }
}

/// What an entry was made in: the host list (its address), its moves, and
/// the global generations.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct Env {
    pub(crate) list: usize,
    pub(crate) moves: u64,
    pub(crate) globals: Globals,
}

impl Env {
    /// Now, on `list`.
    #[cfg(windows)]
    pub(crate) fn now(list: &HostList) -> Self {
        Env { list: std::ptr::from_ref(list) as usize, moves: list.moves(), globals: Globals::now() }
    }

    /// An entry begun at `self` (globals read before its lookups) is made:
    /// stamped with the list's moves after them.
    #[cfg(windows)]
    pub(crate) fn made(self, list: &HostList) -> Self {
        Env { moves: list.moves(), ..self }
    }
}

/// The title's vertex buffer views of the slots a pipeline reads, as they
/// were set on the host list ([`Input`]).
#[derive(Clone, Copy, Debug, PartialEq)]
pub(crate) struct VertexKey<V: Copy + PartialEq> {
    /// The input slots the pipeline reads (bit per slot).
    pub(crate) slots: u32,
    pub(crate) views: [V; 32],
}

impl<V: Copy + PartialEq> VertexKey<V> {
    /// Whether `views` show the same buffers in every slot of `slots`.
    fn same(&self, slots: u32, views: &[V; 32]) -> bool {
        self.slots == slots && (0..32).all(|i| slots & 1 << i == 0 || self.views[i] == views[i])
    }
}

/// What a draw's preparation did with one part of [`Input`].
#[derive(Clone, Copy)]
enum Part<K> {
    /// Not looked at (a draw without an index buffer).
    Untouched,
    /// Found held.
    Hit,
    /// Set afresh from `K`.
    Set(K),
}

/// The vertex and index buffers the host list holds and what they were made
/// from (`V`, `I`: the title's views), and the depth target whose twin use
/// was told.
pub(crate) struct Input<V: Copy + PartialEq, I: Copy + PartialEq> {
    vertex: Option<(Env, VertexKey<V>)>,
    index: Option<(Env, I)>,
    depth: Option<(Env, usize)>,
    /// What the draw being prepared did, stamped at the end of its input
    /// ([`Input::settle`]), and the env it began in (globals read before
    /// any lookup).
    pending: (Part<VertexKey<V>>, Part<I>),
    began: Option<Env>,
    /// Tests: vertex and index buffers found held.
    #[cfg(test)]
    pub(crate) hits: [u64; 2],
}

impl<V: Copy + PartialEq, I: Copy + PartialEq> Default for Input<V, I> {
    fn default() -> Self {
        Input {
            vertex: None,
            index: None,
            depth: None,
            pending: (Part::Untouched, Part::Untouched),
            began: None,
            #[cfg(test)]
            hits: [0; 2],
        }
    }
}

impl<V: Copy + PartialEq, I: Copy + PartialEq> Input<V, I> {
    /// A draw begins preparing its vertex and index buffers in `env` (read
    /// before any of their lookups).
    pub(crate) fn begin(&mut self, env: Env) {
        self.began = Some(env);
        self.pending = (Part::Untouched, Part::Untouched);
    }

    /// Whether the host list holds vertex buffers made from `views` of
    /// `slots`, in `env`. On a miss the entry is let go: what the host list
    /// holds is about to change.
    pub(crate) fn vertex_hit(&mut self, env: Env, slots: u32, views: &[V; 32]) -> bool {
        let hit = self.vertex.as_ref().is_some_and(|(e, k)| *e == env && k.same(slots, views));
        if hit {
            #[cfg(test)]
            {
                self.hits[0] += 1;
            }
            self.pending.0 = Part::Hit;
        } else {
            self.vertex = None;
        }
        hit
    }

    /// The vertex buffers of `slots` were set from `views` (all found).
    pub(crate) fn vertex_set(&mut self, slots: u32, views: &[V; 32]) {
        self.pending.0 = Part::Set(VertexKey { slots, views: *views });
    }

    /// As [`Input::vertex_hit`], for the index buffer.
    pub(crate) fn index_hit(&mut self, env: Env, view: &I) -> bool {
        let hit = self.index.as_ref().is_some_and(|(e, v)| *e == env && v == view);
        if hit {
            #[cfg(test)]
            {
                self.hits[1] += 1;
            }
            self.pending.1 = Part::Hit;
        } else {
            self.index = None;
        }
        hit
    }

    pub(crate) fn index_set(&mut self, view: &I) {
        self.pending.1 = Part::Set(*view);
    }

    /// The draw's vertex and index buffers are set: what it found or set
    /// holds from its begin's globals and the list's `moves` now (those its
    /// own lookups made: a TR buffer's first state in the list). Nothing
    /// after them (targets, tables) counts as theirs. A part it did not
    /// look at keeps the env it had.
    pub(crate) fn settle(&mut self, moves: u64) {
        let Some(began) = self.began.take() else {
            return;
        };
        let env = Env { moves, ..began };
        let (vertex, index) = std::mem::replace(&mut self.pending, (Part::Untouched, Part::Untouched));
        match vertex {
            Part::Set(k) => self.vertex = Some((env, k)),
            Part::Hit => {
                if let Some((e, _)) = &mut self.vertex {
                    *e = env;
                }
            }
            Part::Untouched => {}
        }
        match index {
            Part::Set(v) => self.index = Some((env, v)),
            Part::Hit => {
                if let Some((e, _)) = &mut self.index {
                    *e = env;
                }
            }
            Part::Untouched => {}
        }
    }

    /// Whether the use of depth target `depth` was told in `env`.
    pub(crate) fn depth_hit(&mut self, env: Env, depth: usize) -> bool {
        let hit = self.depth.as_ref().is_some_and(|&(e, d)| e == env && d == depth);
        if !hit {
            self.depth = None;
        }
        hit
    }

    /// The use of `depth` was told; `env` its begin's globals and the
    /// list's moves after it ([`Env::made`]).
    pub(crate) fn depth_told(&mut self, env: Env, depth: usize) {
        self.depth = Some((env, depth));
    }

    /// The host list holds other input state, or is another list: nothing
    /// held is known any more.
    pub(crate) fn forget(&mut self) {
        #[cfg(test)]
        let hits = self.hits;
        *self = Self::default();
        #[cfg(test)]
        {
            self.hits = hits;
        }
    }

    /// Something else set vertex buffers on the host list.
    pub(crate) fn forget_vertex(&mut self) {
        self.vertex = None;
        if matches!(self.pending.0, Part::Hit) {
            self.pending.0 = Part::Untouched;
        }
    }

    #[cfg(test)]
    fn held(&self) -> (bool, bool, bool) {
        (self.vertex.is_some(), self.index.is_some(), self.depth.is_some())
    }
}

/// The user data the host list holds per kind of work (graphics, compute)
/// and root parameter, while the root signature stays set.
#[derive(Default)]
pub(crate) struct UserWords {
    kinds: [Vec<(u32, Vec<u32>)>; 2],
}

impl UserWords {
    /// The words of `param` to set for `values`: the first changed word and
    /// how many from there (`None`: all are what the list holds). Noted as
    /// held.
    pub(crate) fn changed(&mut self, compute: bool, param: u32, values: &[u32]) -> Option<(u32, u32)> {
        let held = &mut self.kinds[usize::from(compute)];
        let words = match held.iter_mut().find(|h| h.0 == param) {
            Some((_, words)) => words,
            None => {
                held.push((param, values.to_vec()));
                return Some((0, values.len() as u32));
            }
        };
        if words.len() != values.len() {
            words.clear();
            words.extend_from_slice(values);
            return Some((0, values.len() as u32));
        }
        let first = words.iter().zip(values).position(|(a, b)| a != b)?;
        let last = words.iter().zip(values).rposition(|(a, b)| a != b).unwrap_or(first);
        words[first..=last].copy_from_slice(&values[first..=last]);
        Some((first as u32, (last - first + 1) as u32))
    }

    /// The root signature of `compute` work was set (or its words changed
    /// behind our back): it holds nothing known.
    pub(crate) fn forget(&mut self, compute: bool) {
        self.kinds[usize::from(compute)].clear();
    }

    pub(crate) fn forget_all(&mut self) {
        self.forget(false);
        self.forget(true);
    }
}

/// Whether the last draw's pipeline and targets were one of the title's
/// bakes (`State::is_bake_draw`): pipeline, host pipeline, first target,
/// targets, depth. (In a cell: asked where the state is only read.)
#[derive(Default)]
pub(crate) struct BakeKey {
    held: std::cell::Cell<Option<((usize, usize, usize, usize, usize), bool)>>,
}

impl BakeKey {
    pub(crate) fn find(&self, key: (usize, usize, usize, usize, usize)) -> Option<bool> {
        self.held.get().filter(|h| h.0 == key).map(|h| h.1)
    }

    pub(crate) fn note(&self, key: (usize, usize, usize, usize, usize), bake: bool) {
        self.held.set(Some((key, bake)));
    }

    pub(crate) fn forget(&self) {
        self.held.set(None);
    }
}

/// The host addresses root views were found at in this recording: title
/// address and whether it is a shader resource → env, host address, bytes
/// asked to be brought up to date (0: none).
pub(crate) type RootViews =
    std::collections::HashMap<(u64, bool), (Env, u64, u64), std::hash::BuildHasherDefault<RootViewHash>>;

/// A cheap hash of a root view's title address.
#[derive(Default)]
pub(crate) struct RootViewHash(u64);

impl std::hash::Hasher for RootViewHash {
    fn finish(&self) -> u64 {
        self.0
    }
    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0 ^ v).wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29);
    }
    fn write_u8(&mut self, v: u8) {
        self.write_u64(u64::from(v));
    }
}

/// All of a title list's ([`crate::draw::State`]).
#[cfg(windows)]
#[derive(Default)]
pub(crate) struct Memo {
    pub(crate) input: Input<crate::draw::VertexView, crate::draw::IndexView>,
    pub(crate) user: UserWords,
    pub(crate) bake: BakeKey,
    pub(crate) root_views: RootViews,
}

#[cfg(windows)]
impl Memo {
    /// The list was reset, or the state goes onto another host list
    /// (`State::replay`): nothing it holds is known.
    pub(crate) fn forget(&mut self) {
        self.input.forget();
        self.user.forget_all();
        self.bake.forget();
        self.root_views.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn env(list: usize, moves: u64) -> Env {
        Env { list, moves, globals: Globals::default() }
    }

    type In = Input<u64, u64>;

    fn views(first: u64) -> [u64; 32] {
        std::array::from_fn(|i| first + i as u64)
    }

    /// One draw's preparation, as `State::prepare_for` does it: whether the
    /// vertex and index buffers were found held.
    fn prepare(input: &mut In, at: Env, slots: u32, v: &[u64; 32], index: Option<u64>) -> (bool, bool) {
        input.begin(at);
        let vertex = input.vertex_hit(at, slots, v);
        if !vertex {
            input.vertex_set(slots, v);
        }
        let index = index.is_some_and(|i| {
            let hit = input.index_hit(at, &i);
            if !hit {
                input.index_set(&i);
            }
            hit
        });
        input.settle(at.moves);
        (vertex, index)
    }

    #[test]
    fn the_same_buffers_in_the_same_list_are_set_once() {
        let mut input = In::default();
        let v = views(0x1000);
        assert_eq!(prepare(&mut input, env(1, 5), 0b11, &v, Some(7)), (false, false));
        assert_eq!(prepare(&mut input, env(1, 5), 0b11, &v, Some(7)), (true, true));
        assert_eq!(prepare(&mut input, env(1, 5), 0b11, &v, Some(7)), (true, true));
        // A draw without an index buffer leaves the one held.
        assert_eq!(prepare(&mut input, env(1, 5), 0b11, &v, None), (true, false));
        assert_eq!(prepare(&mut input, env(1, 5), 0b11, &v, Some(7)), (true, true));
    }

    #[test]
    fn slots_the_pipeline_does_not_read_do_not_count() {
        let mut input = In::default();
        let v = views(0x1000);
        let mut other = v;
        other[5] = 0xdead;
        prepare(&mut input, env(1, 5), 0b11, &v, None);
        assert!(prepare(&mut input, env(1, 5), 0b11, &other, None).0, "slot 5 is not read");
        assert!(!prepare(&mut input, env(1, 5), 0b111, &other, None).0, "another set of slots");
        other[1] = 0xbeef;
        assert!(!prepare(&mut input, env(1, 5), 0b111, &other, None).0, "a slot read changed");
        assert!(prepare(&mut input, env(1, 5), 0b111, &other, None).0);
    }

    #[test]
    fn a_move_another_list_or_a_map_change_invalidates() {
        let mut input = In::default();
        let v = views(0x1000);
        prepare(&mut input, env(1, 5), 0b1, &v, Some(3));
        // A title write, a TR handoff, a state change in the list.
        assert_eq!(prepare(&mut input, env(1, 6), 0b1, &v, Some(3)), (false, false), "the list moved");
        assert_eq!(prepare(&mut input, env(1, 6), 0b1, &v, Some(3)), (true, true));
        // A cut: the state goes on another host list.
        assert_eq!(prepare(&mut input, env(2, 6), 0b1, &v, Some(3)), (false, false), "another host list");
        assert_eq!(prepare(&mut input, env(2, 6), 0b1, &v, Some(3)), (true, true));
        // A host copy, TR buffer or unified range made or let go.
        for g in [
            Globals { changes: 1, ..Globals::default() },
            Globals { tr: 1, ..Globals::default() },
            Globals { unified: 1, ..Globals::default() },
        ] {
            let at = Env { globals: g, ..env(2, 6) };
            assert_eq!(prepare(&mut input, at, 0b1, &v, Some(3)), (false, false), "{g:?}");
            assert_eq!(prepare(&mut input, at, 0b1, &v, Some(3)), (true, true));
            prepare(&mut input, env(2, 6), 0b1, &v, Some(3));
        }
    }

    #[test]
    fn moves_the_preparation_made_itself_are_part_of_it() {
        let mut input = In::default();
        let v = views(0x1000);
        // The lookups moved the list (a TR buffer's first state in it):
        // held from the end of the lookups.
        input.begin(env(1, 5));
        assert!(!input.vertex_hit(env(1, 5), 1, &v));
        input.vertex_set(1, &v);
        input.settle(9);
        assert!(prepare(&mut input, env(1, 9), 1, &v, None).0);
        // A hit whose index lookup then moved the list: held on.
        input.begin(env(1, 9));
        assert!(input.vertex_hit(env(1, 9), 1, &v));
        assert!(!input.index_hit(env(1, 9), &4));
        input.index_set(&4);
        input.settle(11);
        assert_eq!(prepare(&mut input, env(1, 11), 1, &v, Some(4)), (true, true));
    }

    #[test]
    fn a_part_not_looked_at_is_not_held_across_moves() {
        let mut input = In::default();
        let v = views(0x1000);
        prepare(&mut input, env(1, 5), 1, &v, Some(4));
        // A title write moves the list; a draw without an index buffer
        // settles after it.
        assert_eq!(prepare(&mut input, env(1, 6), 1, &v, None), (false, false));
        assert!(!prepare(&mut input, env(1, 6), 1, &v, Some(4)).1, "the index buffer is brought up to date again");
    }

    #[test]
    fn a_failed_preparation_leaves_nothing_held() {
        let mut input = In::default();
        let v = views(0x1000);
        prepare(&mut input, env(1, 5), 1, &v, Some(3));
        let w = views(0x2000);
        // Other buffers, and the draw dropped before its end (no settle).
        input.begin(env(1, 5));
        assert!(!input.vertex_hit(env(1, 5), 1, &w));
        input.vertex_set(1, &w);
        assert!(!input.index_hit(env(1, 5), &4));
        assert_eq!(input.held(), (false, false, false), "the host list may hold half of it");
        // The next draw of the first buffers sets them again.
        input.begin(env(1, 5));
        assert!(!input.vertex_hit(env(1, 5), 1, &v));
    }

    #[test]
    fn forgetting_lets_everything_go() {
        let mut input = In::default();
        let v = views(0x1000);
        prepare(&mut input, env(1, 5), 1, &v, Some(3));
        input.depth_told(env(1, 5), 0x77);
        assert_eq!(input.held(), (true, true, true));
        input.forget_vertex();
        assert_eq!(input.held(), (false, true, true), "rectangles set their own vertex buffers");
        input.forget();
        assert_eq!(input.held(), (false, false, false), "a reset or a replay");
    }

    #[test]
    fn the_depth_use_is_told_once_per_target() {
        let mut input = In::default();
        let tell = |input: &mut In, at: Env, d: usize| {
            let hit = input.depth_hit(at, d);
            if !hit {
                input.depth_told(at, d);
            }
            hit
        };
        assert!(!tell(&mut input, env(1, 1), 0x10));
        assert!(tell(&mut input, env(1, 1), 0x10));
        assert!(!tell(&mut input, env(1, 1), 0x20), "another depth target");
        assert!(!tell(&mut input, env(1, 2), 0x20), "a colour use of its twin moved the list");
        assert!(tell(&mut input, env(1, 2), 0x20));
    }

    #[test]
    fn only_changed_user_words_are_set() {
        let mut user = UserWords::default();
        assert_eq!(user.changed(false, 3, &[1, 2, 3, 4]), Some((0, 4)), "nothing held");
        assert_eq!(user.changed(false, 3, &[1, 2, 3, 4]), None, "the same words");
        assert_eq!(user.changed(false, 3, &[1, 9, 3, 4]), Some((1, 1)));
        assert_eq!(user.changed(false, 3, &[1, 9, 3, 4]), None);
        assert_eq!(user.changed(false, 3, &[0, 9, 3, 5]), Some((0, 4)), "first to last changed");
        assert_eq!(user.changed(false, 3, &[0, 9, 7, 5]), Some((2, 1)));
        // Another parameter, the other kind of work: held apart.
        assert_eq!(user.changed(false, 4, &[0, 9, 7, 5]), Some((0, 4)));
        assert_eq!(user.changed(true, 3, &[0, 9, 7, 5]), Some((0, 4)));
        assert_eq!(user.changed(false, 3, &[0, 9, 7, 5]), None);
        // Another count of words.
        assert_eq!(user.changed(false, 3, &[0, 9]), Some((0, 2)));
        // The root signature set again: nothing held.
        user.forget(false);
        assert_eq!(user.changed(false, 3, &[0, 9]), Some((0, 2)));
        assert_eq!(user.changed(true, 3, &[0, 9, 7, 5]), None, "compute held on");
        user.forget_all();
        assert_eq!(user.changed(true, 3, &[0, 9, 7, 5]), Some((0, 4)));
    }

    #[test]
    fn a_bake_is_found_for_the_same_pipeline_and_targets() {
        let bake = BakeKey::default();
        assert_eq!(bake.find((1, 2, 3, 4, 0)), None);
        bake.note((1, 2, 3, 4, 0), true);
        assert_eq!(bake.find((1, 2, 3, 4, 0)), Some(true));
        assert_eq!(bake.find((1, 2, 3, 4, 5)), None, "another depth target");
        bake.forget();
        assert_eq!(bake.find((1, 2, 3, 4, 0)), None, "targets set again");
    }
}
