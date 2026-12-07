//! Stable resource slots are assigned at owner creation. Each physical list
//! indexes its own touched pages and keeps the slot through GPU completion.

use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, Weak};
use windows::core::Interface;

#[cfg(feature = "diagnostics")]
pub(crate) mod memory;

#[cfg(feature = "diagnostics")]
pub(crate) type FirstUses<T> = memory::CountedVec<T, false>;
#[cfg(not(feature = "diagnostics"))]
pub(crate) type FirstUses<T> = Vec<T>;
#[cfg(feature = "diagnostics")]
pub(crate) type Owners<T> = memory::CountedVec<T, true>;
#[cfg(not(feature = "diagnostics"))]
pub(crate) type Owners<T> = Vec<T>;

#[derive(Default)]
struct Registry {
    objects: HashMap<usize, Weak<ObjectSlot>>,
    free: Vec<usize>,
    next: usize,
}

static SLOTS: LazyLock<Mutex<Registry>> = LazyLock::new(Mutex::default);

pub(crate) struct ObjectSlot {
    index: usize,
    object: Option<usize>,
}

impl ObjectSlot {
    pub(crate) fn for_object(object: &impl Interface) -> Arc<Self> {
        let object = object.as_raw() as usize;
        let mut registry = registry();
        if let Some(slot) = registry.objects.get(&object).and_then(Weak::upgrade) {
            return slot;
        }
        let slot = Arc::new(Self { index: Self::allocate(&mut registry), object: Some(object) });
        registry.objects.insert(object, Arc::downgrade(&slot));
        #[cfg(feature = "diagnostics")]
        memory::registry_capacity(&registry);
        slot
    }

    pub(crate) fn unique() -> Arc<Self> {
        let mut registry = registry();
        Arc::new(Self { index: Self::allocate(&mut registry), object: None })
    }

    fn allocate(registry: &mut Registry) -> usize {
        let recycled = registry.free.pop();
        #[cfg(feature = "diagnostics")]
        memory::slot_allocated(recycled.is_some());
        recycled.unwrap_or_else(|| {
            let index = registry.next;
            registry.next += 1;
            index
        })
    }
}

fn registry() -> std::sync::MutexGuard<'static, Registry> {
    #[cfg(feature = "diagnostics")]
    let guard = crate::record_census::lock(&SLOTS, "resource slot registry", false);
    #[cfg(not(feature = "diagnostics"))]
    let guard = SLOTS.lock().unwrap_or_else(|error| error.into_inner());
    guard
}

impl Drop for ObjectSlot {
    fn drop(&mut self) {
        let mut registry = registry();
        if let Some(object) = self.object
            && registry.objects.get(&object).is_some_and(|slot| std::ptr::eq(slot.as_ptr(), self))
        {
            registry.objects.remove(&object);
        }
        registry.free.push(self.index);
        #[cfg(feature = "diagnostics")]
        {
            memory::slot_released();
            memory::registry_capacity(&registry);
        }
    }
}

// A leaf covers adjacent slots. The directory adds only the branches that lead
// to touched pages. Its depth is bounded by the number of bits in a slot ID,
// including when the same thread interleaves multiple physical lists.
const BITS: u32 = 3;
const PAGE: usize = 1 << BITS;
const MASK: usize = PAGE - 1;
type Directory = [usize; PAGE];
type StampPage = [Entry; PAGE];

#[derive(Default)]
struct Entry {
    epoch: u32,
    flags: Use,
}

/// The low bit records retention. The other bits name the first-use vector
/// entry plus one. Vec's allocation limit leaves room for both encodings.
#[derive(Default)]
pub(crate) struct Use(usize);

impl Use {
    pub(crate) fn first_retain(&mut self) -> bool {
        let first = self.0 & 1 == 0;
        self.0 |= 1;
        first
    }

    pub(crate) fn access(&self) -> Option<usize> {
        (self.0 >> 1).checked_sub(1)
    }

    pub(crate) fn set_access(&mut self, index: usize) {
        self.0 = (self.0 & 1) | ((index + 1) << 1);
    }
}

#[derive(Default)]
struct Stamps {
    epoch: u32,
    /// A page in the span's first branch. Shared high bits need no directory.
    anchor: usize,
    root: usize,
    shift: u32,
    directories: Vec<Directory>,
    pages: Vec<StampPage>,
    used_directories: usize,
    used_pages: usize,
    slots: FirstUses<Arc<ObjectSlot>>,
}

impl Stamps {
    fn begin(&mut self) {
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            for page in &mut self.pages {
                for entry in page {
                    entry.epoch = 0;
                }
            }
            self.epoch = 1;
        }
        self.used_directories = 0;
        self.used_pages = 0;
        self.shift = 0;
    }

    fn new_directory(&mut self) -> usize {
        let index = self.used_directories;
        self.used_directories += 1;
        if index == self.directories.len() {
            self.directories.push([0; PAGE]);
        } else {
            self.directories[index].fill(0);
        }
        index
    }

    fn new_page(&mut self) -> usize {
        let index = self.used_pages;
        self.used_pages += 1;
        if index == self.pages.len() {
            self.pages.push(std::array::from_fn(|_| Entry::default()));
            #[cfg(feature = "diagnostics")]
            crate::record_census::count("allocation", "recording stamp page", 1);
        }
        index
    }

    fn page_for(&mut self, page: usize) -> usize {
        if self.used_directories == 0 {
            self.anchor = page;
            self.root = self.new_directory();
        }
        while ((page ^ self.anchor) >> self.shift) > MASK {
            self.shift += BITS;
            let root = self.new_directory();
            self.directories[root][(self.anchor >> self.shift) & MASK] = self.root + 1;
            self.root = root;
        }
        let mut directory = self.root;
        let mut shift = self.shift;
        loop {
            let branch = (page >> shift) & MASK;
            let child = self.directories[directory][branch];
            if shift == 0 {
                if child != 0 {
                    return child - 1;
                }
                let index = self.new_page();
                self.directories[directory][branch] = index + 1;
                return index;
            }
            directory = if child != 0 {
                child - 1
            } else {
                let index = self.new_directory();
                self.directories[directory][branch] = index + 1;
                index
            };
            shift -= BITS;
        }
    }

    #[cfg(any(test, feature = "diagnostics"))]
    fn bytes(&self) -> (usize, usize) {
        (self.pages.capacity() * size_of::<StampPage>(), self.directories.capacity() * size_of::<Directory>())
    }
}

#[derive(Default)]
struct StampPool(Mutex<Vec<Stamps>>);

static STAMPS: StampPool = StampPool(Mutex::new(Vec::new()));

impl StampPool {
    fn checkout(&self) -> Stamps {
        let mut spares = self.0.lock().unwrap_or_else(|error| error.into_inner());
        let mut stamps = spares.pop().unwrap_or_default();
        #[cfg(feature = "diagnostics")]
        if stamps.pages.capacity() != 0 {
            let (page_bytes, directory_bytes) = stamps.bytes();
            memory::pool_capacity(page_bytes + directory_bytes, 0);
            crate::record_census::count("reuse", "recording stamp bank", 1);
        }
        drop(spares);
        stamps.begin();
        stamps
    }

    fn put_back(&self, stamps: Stamps) {
        if stamps.pages.capacity() == 0 {
            return;
        }
        let mut spares = self.0.lock().unwrap_or_else(|error| error.into_inner());
        #[cfg(feature = "diagnostics")]
        let (page_bytes, directory_bytes) = stamps.bytes();
        #[cfg(feature = "diagnostics")]
        let previous = spares.capacity();
        spares.push(stamps);
        #[cfg(feature = "diagnostics")]
        memory::pool_capacity(0, page_bytes + directory_bytes + (spares.capacity() - previous) * size_of::<Stamps>());
    }
}

/// The open span has exclusive access to its directory and stamps. Retirement
/// returns them to the shared pool and releases the compact first-use vector's
/// references. A recycled bank starts with unreachable old pages and a new stamp.
#[derive(Default)]
pub(crate) struct Uses {
    stamps: Option<Stamps>,
    #[cfg(feature = "diagnostics")]
    memory: memory::ListPages,
}

impl Uses {
    pub(crate) fn begin(&mut self) {
        debug_assert!(self.stamps.is_none());
        let stamps = STAMPS.checkout();
        #[cfg(feature = "diagnostics")]
        {
            let (page_bytes, directory_bytes) = stamps.bytes();
            self.memory.set(stamps.pages.capacity(), page_bytes, directory_bytes);
        }
        self.stamps = Some(stamps);
    }

    pub(crate) fn get_mut(&mut self, slot: &Arc<ObjectSlot>) -> &mut Use {
        let stamps = self.stamps.as_mut().expect("an open list owns stamp storage");
        let page = stamps.page_for(slot.index / PAGE);
        #[cfg(feature = "diagnostics")]
        {
            let (page_bytes, directory_bytes) = stamps.bytes();
            self.memory.set(stamps.pages.capacity(), page_bytes, directory_bytes);
        }
        let entry = &mut stamps.pages[page][slot.index % PAGE];
        if entry.epoch != stamps.epoch {
            #[cfg(feature = "diagnostics")]
            crate::record_census::count("arc clone", "recording slot first use", 1);
            stamps.slots.push(slot.clone());
            *entry = Entry { epoch: stamps.epoch, flags: Use::default() };
        }
        &mut entry.flags
    }

    pub(crate) fn first_retain(&mut self, slot: &Arc<ObjectSlot>) -> bool {
        self.get_mut(slot).first_retain()
    }

    pub(crate) fn retire(&mut self) {
        self.retire_to(&STAMPS);
    }

    fn retire_to(&mut self, pool: &StampPool) {
        if let Some(mut stamps) = self.stamps.take() {
            stamps.slots.clear();
            #[cfg(feature = "diagnostics")]
            self.memory.clear();
            pool.put_back(stamps);
        }
    }
}

impl Drop for Uses {
    fn drop(&mut self) {
        self.retire();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reuse_does_not_inherit_stamps_including_at_wraparound() {
        let slot = ObjectSlot::unique();
        let pool = StampPool::default();
        let mut uses = Uses::default();
        uses.stamps = Some(pool.checkout());
        assert!(uses.first_retain(&slot));
        uses.get_mut(&slot).set_access(42);
        assert!(!uses.first_retain(&slot));
        assert_eq!(uses.get_mut(&slot).access(), Some(42));
        uses.stamps.as_mut().unwrap().epoch = u32::MAX;
        uses.retire_to(&pool);
        std::thread::scope(|scope| {
            scope.spawn(|| {
                let mut next = Uses::default();
                next.stamps = Some(pool.checkout());
                assert_eq!(next.stamps.as_ref().unwrap().epoch, 1);
                assert!(next.get_mut(&slot).access().is_none());
                assert!(next.first_retain(&slot));
                next.retire_to(&pool);
            }).join().unwrap();
        });
        uses.stamps = Some(pool.checkout());
        assert_eq!(uses.stamps.as_ref().unwrap().epoch, 2);
        assert!(uses.first_retain(&slot));
        uses.retire_to(&pool);
    }

    #[test]
    fn scattered_slots_in_many_lists_need_only_touched_pages() {
        let mut banks: Vec<_> = (0..640).map(|_| Stamps::default()).collect();
        for (i, stamps) in banks.iter_mut().enumerate() {
            stamps.begin();
            for j in 0..16 {
                let slot = (usize::MAX / (j + 1)) - i * PAGE;
                let page = stamps.page_for(slot / PAGE);
                stamps.pages[page][slot % PAGE].flags.set_access(j);
            }
        }
        for (i, stamps) in banks.iter_mut().enumerate() {
            for j in (0..16).rev() {
                let slot = (usize::MAX / (j + 1)) - i * PAGE;
                let page = stamps.page_for(slot / PAGE);
                assert_eq!(stamps.pages[page][slot % PAGE].flags.access(), Some(j));
            }
            assert_eq!(stamps.used_pages, 16);
        }
        let bytes: usize = banks.iter().map(|bank| { let (pages, directories) = bank.bytes(); pages + directories }).sum();
        assert!(bytes < 32 << 20, "{bytes} bytes for scattered slots");
    }

    #[test]
    fn retirement_returns_pages_for_a_different_list() {
        let pool = StampPool::default();
        let slot = ObjectSlot::unique();
        let mut first = Uses::default();
        first.stamps = Some(pool.checkout());
        assert!(first.first_retain(&slot));
        let address = first.stamps.as_ref().unwrap().pages.as_ptr();
        first.retire_to(&pool);
        assert!(first.stamps.is_none());
        let mut second = Uses::default();
        second.stamps = Some(pool.checkout());
        assert_eq!(second.stamps.as_ref().unwrap().pages.as_ptr(), address);
        assert!(second.stamps.as_ref().unwrap().slots.is_empty());
        assert!(second.first_retain(&slot));
        second.retire_to(&pool);
    }
}
