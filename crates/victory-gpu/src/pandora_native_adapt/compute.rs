//! Compute input at the engine's dispatch hand-off.
//!
//! The prep routines at 0x248C2A0 and 0x248C6B0 select their pipeline,
//! recipe handles and constant bank before handing off to the list. The
//! translator assigns those inputs different root coordinates on PC.

use super::roots::ProgramRoots;
use crate::pandora_native_rec::EngineListEpoch;
use victory_shader::{emit::UserData, native::RootType};

#[derive(Clone, Copy)]
pub struct StreamedSrv {
    /// The buffer header selected by the engine's streaming dispatch producer.
    pub object: u64,
    /// The extent the setter stored alongside the first SRV in the context.
    pub bytes: u64,
}

/// Values selected by a single engine context at the command hand-off.
pub struct Inputs<'a> {
    pub roots: ProgramRoots,
    pub tables: [u64; 4],
    pub constants: &'a [u32],
    pub srvs: &'a [u64],
    pub uavs: &'a [u64],
    pub streamed_srv: Option<StreamedSrv>,
}

/// The checked hand-off and its owning physical list.
pub struct Selection<'a> {
    pub epoch: EngineListEpoch,
    pub pipeline: usize,
    pub root_bytes: [u8; 12],
    pub inputs: Inputs<'a>,
}

impl Selection<'_> {
    /// Copy the selected values into the list's command stream before the
    /// producer changes its context for the next dispatch.
    pub fn record(&self) {
        crate::list::compute_selection(self);
    }
}

impl Inputs<'_> {
    pub fn table(&self, slot: u8) -> Option<u64> {
        self.roots.tables.iter().position(|&root| root != u8::MAX && root == slot)
            .map(|lane| self.tables[lane])
    }

    pub fn root_address(&self, slot: u8, unordered: bool) -> Option<u64> {
        let ((first, count), addresses) = if unordered {
            (self.roots.uavs, self.uavs)
        } else {
            (self.roots.srvs, self.srvs)
        };
        let index = slot.checked_sub(first).filter(|&index| index < count)?;
        addresses.get(usize::from(index)).copied()
    }

    pub(crate) fn streamed_srv(&self) -> Option<(u8, u64, StreamedSrv)> {
        let slot = self.roots.srvs.0;
        let address = self.root_address(slot, false).filter(|&address| address != 0)?;
        let owner = self.streamed_srv.filter(|owner| owner.object != 0 && owner.bytes != 0)?;
        Some((slot, address, owner))
    }

    fn constant(&self, slot: u8, dword: u32) -> Option<u32> {
        let (root, count) = self.roots.constants?;
        if root == slot && dword < u32::from(count) {
            self.constants.get(dword as usize).copied()
        } else {
            None
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MissingWord {
    Coordinate(u32),
    Input(UserData),
}

/// Writes the engine's values into the translated PSO's root-constant span.
/// The caller supplies the offsets of its selected recipe generations and
/// the values the translated ABI requires from native resource owners.
pub fn marshal(
    inputs: &Inputs<'_>,
    layout: &[UserData],
    words: &mut [u32],
    mut table_offset: impl FnMut(u64) -> Option<u32>,
    mut native_word: impl FnMut(UserData) -> Option<u32>,
) -> Result<(), MissingWord> {
    words.fill(0);
    for &word in layout {
        let dest = words.get_mut(word.index as usize).ok_or(MissingWord::Coordinate(word.index))?;
        *dest = match word.root {
            RootType::Constants => inputs.constant(word.slot, word.dword),
            RootType::Table => inputs.table(word.slot).and_then(&mut table_offset),
            _ => native_word(word),
        }.ok_or(MissingWord::Input(word))?;
    }
    Ok(())
}

#[cfg(all(windows, feature = "diagnostics"))]
mod probe {
    use super::*;
    use crate::pandora_native_heap::{BufferKind, BufferWindow, IdentityRead, PersistentView, RawRootKey, SlotView};
    use crate::pandora_native_heap::publication::{self, IDENTITY_BYTES, TITLE_VIEW_BYTES};
    use crate::pandora_native_rec::{ResourceId, TrackedResource};
    use std::cell::RefCell;
    use std::collections::HashSet;
    use std::sync::{Arc, Mutex};
    use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
    use victory_shader::emit::{
        BindingAbi, NATIVE_LOGICAL_TABLE_BIT, SLOT_NATIVE_DIRECTORY, SLOT_NATIVE_META, SLOT_STRIDES,
        SLOT_TABLE_STRIDES, SLOT_VIEW_ADDRESSES, USER_DISPATCH_THREADS_X, USER_NATIVE_ROOT_SRV,
        USER_NATIVE_ROOT_UAV, USER_VIEW_BIAS, null_view_slot,
    };

    thread_local! {
        static READER: RefCell<publication::Reader> = RefCell::default();
        static WITNESSED: RefCell<HashSet<(usize, &'static str)>> = RefCell::default();
    }

    struct Counts {
        ready: AtomicU64,
        missing_pipeline: AtomicU64,
        other_abi: AtomicU64,
        missing_recipe: AtomicU64,
        missing_constant: AtomicU64,
        missing_raw_root: AtomicU64,
        other_word: AtomicU64,
    }

    static DIRECT: Counts = Counts::new();
    static INDIRECT: Counts = Counts::new();
    static INVALID: AtomicU64 = AtomicU64::new(0);
    static STREAMED_SELECTED: AtomicU64 = AtomicU64::new(0);
    static STREAMED_BOUND: AtomicU64 = AtomicU64::new(0);
    static MISSING: std::sync::LazyLock<Mutex<HashSet<String>>> =
        std::sync::LazyLock::new(|| Mutex::new(HashSet::new()));

    fn note_missing(pipeline: usize, category: &'static str, describe: impl FnOnce() -> String) {
        if !WITNESSED.with_borrow_mut(|seen| seen.insert((pipeline, category))) {
            return;
        }
        let reason = describe();
        if MISSING.lock().unwrap_or_else(|e| e.into_inner()).insert(reason.clone()) {
            tracing::info!(%reason, "engine compute input required");
        }
    }

    impl Counts {
        const fn new() -> Self {
            Self {
                ready: AtomicU64::new(0),
                missing_pipeline: AtomicU64::new(0),
                other_abi: AtomicU64::new(0),
                missing_recipe: AtomicU64::new(0),
                missing_constant: AtomicU64::new(0),
                missing_raw_root: AtomicU64::new(0),
                other_word: AtomicU64::new(0),
            }
        }

        fn snapshot(&self) -> [u64; 7] {
            [
                self.ready.load(Relaxed),
                self.missing_pipeline.load(Relaxed),
                self.other_abi.load(Relaxed),
                self.missing_recipe.load(Relaxed),
                self.missing_constant.load(Relaxed),
                self.missing_raw_root.load(Relaxed),
                self.other_word.load(Relaxed),
            ]
        }
    }

    fn table_offset(binding: &publication::Binding, address: u64) -> Option<u32> {
        let relative = address.checked_sub(binding.base)?;
        if relative < IDENTITY_BYTES && relative.is_multiple_of(32) {
            return Some(relative as u32 | NATIVE_LOGICAL_TABLE_BIT);
        }
        if relative >= TITLE_VIEW_BYTES {
            return None;
        }
        binding.captures().find_map(|capture| {
            let (start, first, len) = capture.span(&binding.identity)?;
            let skip = address.checked_sub(start)?;
            (skip < u64::from(len) * 32 && skip.is_multiple_of(32)).then(|| first * 32 + skip as u32)
        })
    }

    fn streamed_root(identity: &IdentityRead, address: u64, owner: StreamedSrv) -> Option<(Arc<PersistentView>, u32)> {
        let bytes = owner.bytes;
        let (generation, window, bias) =
            crate::pandora_engine_geo::views::resolve_owned_raw_buffer(owner.object, address, bytes)?;
        let buffer = generation.buffer().clone();
        // SAFETY: the retained publication owns this live PC backing.
        let backing_bytes = unsafe { buffer.GetDesc() }.Width;
        let offset = window.offset.checked_add(u64::from(bias))?;
        if offset.checked_add(bytes)? > backing_bytes {
            return None;
        }
        let ticket = generation.ticket;
        let backing = TrackedResource::buffer(ResourceId::next(), 1, buffer).retain_owner(generation);
        let window = BufferWindow { offset, bytes, backing_bytes, address, stride: 0, kind: BufferKind::Raw };
        let view = SlotView::buffer(&backing, &window, false).ok()?.after_copy(ticket);
        let owner = identity.heap().raw_root(RawRootKey::of(&view)?, &view)?;
        Some((owner, bias))
    }

    /// Checks the producer hand-off without starting PSO builds or issuing GPU work.
    ///
    /// # Safety
    /// The caller still owns the live context and the pipeline it selected.
    pub unsafe fn observe(pipeline: usize, inputs: &Inputs<'_>, indirect: bool) {
        let counts = if indirect { &INDIRECT } else { &DIRECT };
        if inputs.streamed_srv.is_some() {
            STREAMED_SELECTED.fetch_add(1, Relaxed);
        }
        let pso = match crate::pipeline::existing_host_pipeline(pipeline as _) {
            Ok(pso) => pso,
            Err(reason) => {
                note_missing(pipeline, "pipeline", || reason.to_owned());
                counts.missing_pipeline.fetch_add(1, Relaxed);
                return;
            }
        };
        let [stage] = pso.stages.as_slice() else {
            counts.other_abi.fetch_add(1, Relaxed);
            return;
        };
        if !pso.compute || pso.binding_abi != BindingAbi::NativeHeap {
            counts.other_abi.fetch_add(1, Relaxed);
            return;
        }
        let translated = stage.translated();
        let tables = stage.native_table_slots.iter().filter_map(|&slot| inputs.table(slot));
        let Some(binding) = READER.with_borrow_mut(|reader| reader.bind(translated.reads_identity, tables)) else {
            counts.missing_recipe.fetch_add(1, Relaxed);
            return;
        };
        let mut words = [0; 64];
        let words = words.get_mut(..stage.user_data.map_or(0, |(_, count)| count as usize));
        let mut streamed = None;
        let result = words.ok_or(MissingWord::Coordinate(64)).and_then(|words| {
            marshal(inputs, &translated.host.user_data, words, |address| table_offset(&binding, address), |word| {
                match word.root {
                    RootType::Other(USER_DISPATCH_THREADS_X) => Some(0),
                    RootType::Other(USER_NATIVE_ROOT_SRV) if inputs.root_address(word.slot, false) == Some(0) => {
                        Some(null_view_slot(11, 0, false))
                    }
                    RootType::Other(USER_NATIVE_ROOT_UAV) if inputs.root_address(word.slot, true) == Some(0) => {
                        Some(null_view_slot(11, 0, true))
                    }
                    RootType::Other(USER_NATIVE_ROOT_SRV | USER_VIEW_BIAS) => {
                        let (slot, address, owner) = inputs.streamed_srv()?;
                        if word.slot != slot {
                            return None;
                        }
                        if streamed.is_none() {
                            streamed = streamed_root(&binding.identity, address, owner);
                        }
                        let (owner, bias) = streamed.as_ref()?;
                        Some(if word.root == RootType::Other(USER_VIEW_BIAS) { *bias } else { owner.slot() })
                    }
                    _ => None,
                }
            })
        });
        if streamed.is_some() {
            STREAMED_BOUND.fetch_add(1, Relaxed);
        }
        let counter = match result {
            Err(MissingWord::Input(UserData { root: RootType::Table, .. })) => &counts.missing_recipe,
            Err(MissingWord::Input(UserData { root: RootType::Constants, .. })) => &counts.missing_constant,
            Err(MissingWord::Input(UserData {
                root: RootType::Other(USER_NATIVE_ROOT_SRV | USER_NATIVE_ROOT_UAV | USER_VIEW_BIAS), ..
            })) => &counts.missing_raw_root,
            Err(error) => {
                note_missing(pipeline, "word", || format!("{error:?}"));
                &counts.other_word
            }
            Ok(()) if !stage.root_cbvs.is_empty() || !stage.root_uavs.is_empty() || stage.root_srvs.iter().any(|r| {
                !matches!(r.slot, SLOT_NATIVE_DIRECTORY | SLOT_NATIVE_META | SLOT_STRIDES | SLOT_TABLE_STRIDES | SLOT_VIEW_ADDRESSES)
            }) => {
                let slots = |roots: &[crate::pipeline::host::RootViewBinding]| {
                    roots.iter().map(|root| root.slot).collect::<Vec<_>>()
                };
                note_missing(pipeline, "view", || format!(
                    "root descriptors cbv={:?} srv={:?} uav={:?}",
                    slots(&stage.root_cbvs), slots(&stage.root_srvs), slots(&stage.root_uavs),
                ));
                &counts.other_word
            }
            Ok(()) => &counts.ready,
        };
        counter.fetch_add(1, Relaxed);
    }

    pub fn invalid() {
        INVALID.fetch_add(1, Relaxed);
    }

    pub fn summary(presents: u64) {
        for (indirect, counts) in [(false, &DIRECT), (true, &INDIRECT)] {
            let [projected, missing_pipeline, other_abi, missing_recipe, missing_constant, missing_raw_root, other_word] =
                counts.snapshot();
            tracing::info!(
                presents, indirect, projected, missing_pipeline, other_abi, missing_recipe, missing_constant,
                missing_raw_root, other_word, invalid = INVALID.load(Relaxed), "engine compute hand-off"
            );
        }
        tracing::info!(presents, selected = STREAMED_SELECTED.load(Relaxed),
            projected = STREAMED_BOUND.load(Relaxed), "engine compute streamed root");
    }
}

#[cfg(all(windows, feature = "diagnostics"))]
pub use probe::{invalid, observe, summary};

#[cfg(test)]
mod tests {
    use super::*;
    use victory_shader::emit::{USER_NATIVE_ROOT_SRV, USER_NATIVE_ROOT_UAV};

    #[test]
    fn compute_words_follow_the_translated_coordinates() {
        let inputs = Inputs {
            roots: ProgramRoots {
                tables: [11, u8::MAX, 4, u8::MAX],
                constants: Some((7, 3)),
                srvs: (14, 2),
                uavs: (21, 1),
            },
            tables: [0x1000, 0, 0x2000, 0],
            constants: &[17, 0, 23],
            srvs: &[0x3000, 0x4000],
            uavs: &[0x8000],
            streamed_srv: Some(StreamedSrv { object: 0x9000, bytes: 64 }),
        };
        let layout = [
            UserData { index: 4, slot: 7, root: RootType::Constants, dword: 2 },
            UserData { index: 1, slot: 4, root: RootType::Table, dword: 0 },
            UserData { index: 3, slot: 15, root: RootType::Other(USER_NATIVE_ROOT_SRV), dword: 0 },
            UserData { index: 0, slot: 21, root: RootType::Other(USER_NATIVE_ROOT_UAV), dword: 0 },
            UserData { index: 5, slot: 7, root: RootType::Constants, dword: 1 },
        ];
        let mut words = [u32::MAX; 6];
        let result = marshal(&inputs, &layout, &mut words, |address| (address == 0x2000).then_some(64), |word| {
            let unordered = word.root == RootType::Other(USER_NATIVE_ROOT_UAV);
            match inputs.root_address(word.slot, unordered)? {
                0x4000 => Some(91),
                0x8000 => Some(92),
                _ => None,
            }
        });
        assert_eq!(result, Ok(()));
        assert_eq!(words, [92, 64, 0, 91, 23, 0]);
        assert_eq!(inputs.streamed_srv().map(|(slot, at, owner)| (slot, at, owner.object, owner.bytes)), Some((14, 0x3000, 0x9000, 64)));
        assert_eq!(inputs.root_address(16, false), None);
        assert_eq!(marshal(&inputs, &layout[..1], &mut words[..4], |_| None, |_| None),
            Err(MissingWord::Coordinate(4)));
        assert_eq!(marshal(&inputs, &layout[1..2], &mut words, |_| None, |_| None),
            Err(MissingWord::Input(layout[1])));
        let null = Inputs { srvs: &[0, 0x4000], ..inputs };
        assert_eq!(null.root_address(14, false), Some(0));
        assert!(null.streamed_srv().is_none());
    }
}
