//! CPU ownership metadata for one GPU KV arena spanning all model layers.
//! Callers must finish writes before publication and finish reads before release.
use crate::radix::{NodeId, RadixIndex};
use crate::{Error, Namespace, Result, MAX_PAGES};
use std::collections::HashMap;

#[derive(Default, Clone)]
struct Page {
    owners: usize, // live leases only, excludes the index
    node: Option<NodeId>,
}

struct Active {
    // A cached leaf pins the whole path. Store its tip just once per lease.
    prefix: Option<NodeId>,
    // Every newly allocated page, including any subsequently published.
    allocated: Vec<usize>,
    // Only complete, previously private blocks, only until prefill finishes.
    pending: Option<(Namespace, Vec<u32>)>,
}

#[derive(Debug)]
pub struct Lease {
    pub id: u64,
    pub pages: Vec<usize>,
    pub reused: usize,
}

#[derive(Debug, PartialEq, Eq)]
pub struct Probe {
    pub reused: usize,
    pub extra: usize,
    pub fits: bool,
}

struct Plan {
    namespace: Namespace,
    path: Vec<NodeId>,
    count: usize,
    probe: Probe,
}

#[repr(C)]
#[derive(Debug, PartialEq, Eq)]
pub struct Stats {
    pub pages: u64,
    pub busy: u64,
    pub idle: u64,
    pub free: u64,
    pub evictions: u64,
    pub hits: u64,
    pub reused: u64,
    pub active: u64,
    pub cached: u64,
}

#[repr(u8)]
#[derive(Debug, PartialEq, Eq, Copy, Clone)]
pub enum State {
    Free,
    Cached,
    Private,
    Shared,
    Active,
}

/// One pool covers exactly one model, revision and KV configuration.
pub struct PagePool {
    size: usize,
    sharing: bool,
    pages: Vec<Page>,
    free: Vec<usize>,
    index: RadixIndex,
    active: HashMap<u64, Active>,
    next_id: u64,
    clock: u64,
    evictions: u64,
    hits: u64,
    reused: u64,
}

impl PagePool {
    pub fn new(pages: usize, page_size: usize, sharing: bool) -> Result<Self> {
        if !(1..=MAX_PAGES).contains(&pages) || !(1..=1024).contains(&page_size) {
            return Err(Error::InvalidConfig);
        }
        Ok(Self {
            size: page_size,
            sharing,
            pages: vec![Page::default(); pages],
            free: (0..pages).rev().collect(),
            index: RadixIndex::default(),
            active: HashMap::new(),
            next_id: 1,
            clock: 0,
            evictions: 0,
            hits: 0,
            reused: 0,
        })
    }

    fn plan(&self, tenant: &str, tokens: &[u32], total: usize) -> Result<Plan> {
        if tenant.is_empty() || tenant.len() > 256 {
            return Err(Error::InvalidNamespace);
        }
        if tokens.is_empty() || tokens.len() > total {
            return Err(Error::InvalidShape);
        }
        let namespace = Namespace {
            model: "gpu".into(),
            revision: "pool".into(),
            tenant: tenant.into(),
        };
        // Recompute the final token to recover logits even on an exact hit.
        let path = if self.sharing {
            self.index
                .walk(&namespace, None, &tokens[..tokens.len() - 1], self.size)
        } else {
            Vec::new()
        };
        let already_busy = path
            .iter()
            .filter(|&&node| self.pages[self.index.page(node)].owners > 0)
            .count();
        let count = total.div_ceil(self.size);
        let extra = count - already_busy;
        let probe = Probe {
            reused: path.len() * self.size,
            extra,
            fits: extra <= self.free.len() + self.index.idle(),
        };
        Ok(Plan {
            namespace,
            path,
            count,
            probe,
        })
    }

    pub fn probe(&self, tenant: &str, tokens: &[u32], total: usize) -> Result<Probe> {
        Ok(self.plan(tenant, tokens, total)?.probe)
    }

    /// A refusal leaves references, recency, counters and cache contents unchanged.
    pub fn reserve(&mut self, tenant: &str, tokens: &[u32], total: usize) -> Result<Option<Lease>> {
        let plan = self.plan(tenant, tokens, total)?;
        if !plan.probe.fits {
            return Ok(None);
        }
        self.commit(plan, tokens).map(Some)
    }

    fn commit(&mut self, plan: Plan, tokens: &[u32]) -> Result<Lease> {
        let id = self.next_id;
        self.next_id = id.checked_add(1).ok_or(Error::IdExhausted)?;
        let reused = plan.probe.reused;
        let mut pages = Vec::with_capacity(plan.count);
        let prefix = plan.path.last().copied();
        for node in plan.path {
            let p = self.index.page(node);
            if self.pages[p].owners == 0 {
                self.index.set_idle(node, false);
            }
            self.pages[p].owners += 1;
            pages.push(p);
        }
        if let Some(node) = prefix {
            self.clock = self.clock.saturating_add(1);
            self.index.touch(node, self.clock);
            self.hits += 1;
            self.reused = self.reused.saturating_add(reused as u64);
        }

        // Pin hits first. Every remaining idle node has only idle descendants,
        // so the preflight count guarantees enough reclaimable leaves.
        let first = pages.len();
        while pages.len() < plan.count {
            pages.push(self.take_private());
        }
        let end = tokens.len() / self.size * self.size;
        let pending =
            (self.sharing && end > reused).then(|| (plan.namespace, tokens[reused..end].to_vec()));
        self.active.insert(
            id,
            Active {
                prefix,
                allocated: pages[first..].to_vec(),
                pending,
            },
        );
        Ok(Lease { id, pages, reused })
    }

    // The caller has already checked free + idle capacity.
    fn take_private(&mut self) -> usize {
        let p = self.free.pop().unwrap_or_else(|| {
            self.evictions = self.evictions.saturating_add(1);
            self.index.evict().expect("reserved idle leaf")
        });
        self.pages[p] = Page {
            owners: 1,
            node: None,
        };
        p
    }

    /// Append private pages to a live lease, returning only the new IDs.
    /// The caller appends these IDs to its table. None leaves the pool unchanged.
    pub fn extend(&mut self, id: u64, additional_pages: usize) -> Result<Option<Vec<usize>>> {
        if !self.active.contains_key(&id) {
            return Err(Error::UnknownSequence);
        }
        if additional_pages > self.free.len() + self.index.idle() {
            return Ok(None);
        }
        let pages: Vec<_> = (0..additional_pages).map(|_| self.take_private()).collect();
        // Leave pending prompt tokens untouched. Publication is bounded by
        // their length even when prefill finishes after an extension.
        let lease = self.active.get_mut(&id).expect("live lease");
        lease.allocated.extend_from_slice(&pages);
        Ok(Some(pages))
    }

    /// Publish once after the caller has successfully filled every layer.
    pub fn publish(&mut self, id: u64) -> Result<()> {
        let lease = self.active.get_mut(&id).ok_or(Error::UnknownSequence)?;
        let Some((ns, tokens)) = lease.pending.take() else {
            return Ok(());
        };
        let mut parent = lease.prefix;
        // A concurrent cold miss can win publication. Never remap the loser's
        // physical IDs or attach children to a path that it doesn't hold.
        if !self
            .index
            .walk(&ns, parent, &tokens[..self.size], self.size)
            .is_empty()
        {
            return Ok(());
        }
        self.clock = self.clock.saturating_add(1);
        if let Some(node) = parent {
            self.index.touch(node, self.clock);
        }
        for (block, &page) in tokens.chunks_exact(self.size).zip(&lease.allocated) {
            let node = self.index.insert(&ns, parent, block, page, self.clock);
            self.pages[page].node = Some(node);
            parent = Some(node);
        }
        Ok(())
    }

    fn unpin(&mut self, page: usize) {
        let p = &mut self.pages[page];
        p.owners -= 1;
        if p.owners == 0 {
            if let Some(node) = p.node {
                self.index.set_idle(node, true);
            } else {
                self.free.push(page);
            }
        }
    }

    pub fn release(&mut self, id: u64) -> Result<()> {
        let lease = self.active.remove(&id).ok_or(Error::UnknownSequence)?;
        for p in lease.allocated.into_iter().rev() {
            self.unpin(p);
        }
        let mut prefix = lease.prefix;
        while let Some(node) = prefix {
            prefix = self.index.edge(node).0.and_then(|p| self.pages[p].node);
            self.unpin(self.index.page(node));
        }
        Ok(())
    }

    pub fn clear(&mut self) -> Result<()> {
        if !self.active.is_empty() {
            return Err(Error::SequenceLimit);
        }
        for p in self.index.drain() {
            self.pages[p].node = None;
            self.free.push(p);
        }
        Ok(())
    }

    pub fn stats(&self) -> Stats {
        Stats {
            pages: self.pages.len() as u64,
            busy: (self.pages.len() - self.free.len() - self.index.idle()) as u64,
            idle: self.index.idle() as u64,
            free: self.free.len() as u64,
            evictions: self.evictions,
            hits: self.hits,
            reused: self.reused,
            active: self.active.len() as u64,
            cached: self.index.len() as u64,
        }
    }

    pub fn snapshot(&self) -> Vec<State> {
        self.pages
            .iter()
            .map(|p| match (p.owners, p.node) {
                (0, None) => State::Free,
                (0, Some(_)) => State::Cached,
                (1, None) => State::Private,
                (1, Some(_)) => State::Active,
                _ => State::Shared,
            })
            .collect()
    }
}

// Trusted in-process ABI, following src/ffi.rs. Callers guarantee readable input
// and disjoint writable output of the specified lengths for the duration of each
// call. No caller pointer is retained. A panic invalidates that pool.
mod ffi {
    use super::{PagePool, Stats};
    use crate::{Error, Result};
    use std::collections::HashMap;
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use std::sync::{Mutex, MutexGuard, OnceLock};

    #[derive(Default)]
    struct Registry {
        last: u64,
        pools: HashMap<u64, PagePool>,
    }

    fn registry() -> MutexGuard<'static, Registry> {
        static REGISTRY: OnceLock<Mutex<Registry>> = OnceLock::new();
        REGISTRY
            .get_or_init(Default::default)
            .lock()
            .unwrap_or_else(|e| e.into_inner())
    }

    fn with_pool(handle: u64, f: impl FnOnce(&mut PagePool) -> Result<()>) -> i32 {
        let mut registry = registry();
        let Some(pool) = registry.pools.get_mut(&handle) else {
            return -1;
        };
        match catch_unwind(AssertUnwindSafe(|| f(pool))) {
            Ok(Ok(())) => 0,
            Ok(Err(Error::UnknownSequence)) => -2,
            Ok(Err(Error::SequenceLimit)) => -3,
            Ok(Err(_)) => -4,
            Err(_) => {
                registry.pools.remove(&handle);
                -5
            }
        }
    }

    #[no_mangle]
    pub extern "C" fn kw_gpu_new(pages: usize, size: usize, sharing: u8) -> u64 {
        let Ok(pool) = PagePool::new(pages, size, sharing != 0) else {
            return 0;
        };
        let mut registry = registry();
        let Some(id) = registry.last.checked_add(1) else {
            return 0;
        };
        registry.last = id;
        registry.pools.insert(id, pool);
        id
    }

    #[no_mangle]
    pub extern "C" fn kw_gpu_drop(handle: u64) -> i32 {
        if registry().pools.remove(&handle).is_some() {
            0
        } else {
            -1
        }
    }

    #[repr(C)]
    pub struct Reply {
        id: u64,
        reused: usize,
        extra: usize,
        fits: u8,
    }

    fn valid<T>(ptr: *const T) -> bool {
        !ptr.is_null() && ptr.is_aligned()
    }

    /// A null page table selects a read-only probe.
    /// # Safety
    /// tenant and tokens must be readable for the given lengths, reply writable
    /// for one Reply, and table (if non-null) writable for capacity u32s.
    #[no_mangle]
    pub unsafe extern "C" fn kw_gpu_request(
        handle: u64,
        tenant: *const u8,
        bytes: usize,
        tokens: *const u32,
        length: usize,
        total: usize,
        table: *mut u32,
        capacity: usize,
        reply: *mut Reply,
    ) -> i32 {
        with_pool(handle, |pool| {
            if !(1..=256).contains(&bytes)
                || !valid(tenant)
                || !valid(tokens)
                || !(1..=isize::MAX as usize / 4).contains(&length)
                || !valid(reply)
            {
                return Err(Error::InvalidShape);
            }
            // SAFETY: bounded, aligned readable buffers per caller contract.
            let ns = unsafe { std::slice::from_raw_parts(tenant, bytes) };
            let tenant = std::str::from_utf8(ns).map_err(|_| Error::InvalidNamespace)?;
            // SAFETY: as above. Token slices are borrowed only for this call.
            let tokens = unsafe { std::slice::from_raw_parts(tokens, length) };
            let plan = pool.plan(tenant, tokens, total)?;
            let mut out = Reply {
                id: 0,
                reused: plan.probe.reused,
                extra: plan.probe.extra,
                fits: plan.probe.fits.into(),
            };
            if !table.is_null() && plan.probe.fits {
                if !valid(table) || capacity < plan.count {
                    return Err(Error::InvalidShape);
                }
                let lease = pool.commit(plan, tokens)?;
                out.id = lease.id;
                for (i, p) in lease.pages.into_iter().enumerate() {
                    // SAFETY: capacity checked before commit, writable per caller.
                    unsafe { table.add(i).write(p as u32) };
                }
            }
            // SAFETY: reply is aligned and writable per caller.
            unsafe { reply.write(out) };
            Ok(())
        })
    }

    /// # Safety
    /// fits must be writable for one byte. For nonzero growth, table must
    /// be writable for capacity u32s. A refusal leaves table untouched.
    #[no_mangle]
    pub unsafe extern "C" fn kw_gpu_extend(
        handle: u64,
        id: u64,
        additional_pages: usize,
        table: *mut u32,
        capacity: usize,
        fits: *mut u8,
    ) -> i32 {
        with_pool(handle, |pool| {
            if !valid(fits)
                || capacity < additional_pages
                || (additional_pages != 0 && !valid(table))
            {
                return Err(Error::InvalidShape);
            }
            let pages = pool.extend(id, additional_pages)?;
            // SAFETY: fits is writable per caller, and its address was checked above.
            unsafe { fits.write(pages.is_some().into()) };
            if let Some(pages) = pages {
                for (i, p) in pages.into_iter().enumerate() {
                    // SAFETY: capacity checked before growth, writable per caller.
                    unsafe { table.add(i).write(p as u32) };
                }
            }
            Ok(())
        })
    }

    #[no_mangle]
    pub extern "C" fn kw_gpu_publish(handle: u64, id: u64) -> i32 {
        with_pool(handle, |pool| pool.publish(id))
    }

    #[no_mangle]
    pub extern "C" fn kw_gpu_release(handle: u64, id: u64) -> i32 {
        with_pool(handle, |pool| pool.release(id))
    }

    #[no_mangle]
    pub extern "C" fn kw_gpu_clear(handle: u64) -> i32 {
        with_pool(handle, PagePool::clear)
    }

    /// # Safety
    /// out must be writable for one Stats.
    #[no_mangle]
    pub unsafe extern "C" fn kw_gpu_stats(handle: u64, out: *mut Stats) -> i32 {
        with_pool(handle, |pool| {
            if !valid(out) {
                return Err(Error::InvalidShape);
            }
            // SAFETY: aligned and writable per caller.
            unsafe { out.write(pool.stats()) };
            Ok(())
        })
    }

    /// # Safety
    /// out must be writable for length bytes.
    #[no_mangle]
    pub unsafe extern "C" fn kw_gpu_snapshot(handle: u64, out: *mut u8, length: usize) -> i32 {
        with_pool(handle, |pool| {
            if !valid(out) || length != pool.pages.len() {
                return Err(Error::InvalidShape);
            }
            for (i, state) in pool.snapshot().into_iter().enumerate() {
                // SAFETY: length checked above, writable per caller.
                unsafe { out.add(i).write(state as u8) };
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[cfg_attr(miri, ignore)] // large native stress case
    fn long_shared_path_keeps_only_private_suffixes_per_lease() {
        const DEPTH: usize = 16_384;
        const CLIENTS: usize = 16;
        let mut pool = PagePool::new(DEPTH + CLIENTS, 2, true).unwrap();
        let mut tokens: Vec<_> = (0..(2 * DEPTH) as u32).collect();
        let a = pool.reserve("t", &tokens, tokens.len()).unwrap().unwrap();
        pool.publish(a.id).unwrap();
        assert!(pool.active[&a.id].pending.is_none());
        pool.release(a.id).unwrap();
        let mut ids = Vec::new();
        tokens.push(0);
        tokens.push(0);
        for i in 0..CLIENTS {
            tokens[2 * DEPTH] = i as u32;
            let b = pool.reserve("t", &tokens, tokens.len()).unwrap().unwrap();
            assert_eq!(b.reused, 2 * DEPTH);
            assert_eq!(&b.pages[..DEPTH], &a.pages);
            let state = &pool.active[&b.id];
            assert_eq!(state.allocated.len(), 1);
            assert_eq!(state.pending.as_ref().unwrap().1.len(), 2);
            ids.push(b.id);
        }
        assert_eq!(pool.stats().busy, pool.stats().pages);
        for id in ids {
            pool.publish(id).unwrap();
            assert!(pool.active[&id].pending.is_none());
            pool.release(id).unwrap();
        }
        assert!(pool.index.audit(2, |p| pool.pages[p].owners + 1));
        assert_eq!(pool.stats().idle, pool.stats().pages);
        let replacement = pool
            .reserve("other", &[0], 2 * (DEPTH + CLIENTS))
            .unwrap()
            .unwrap();
        assert_eq!(pool.index.len(), 0);
        pool.release(replacement.id).unwrap();
        assert_eq!(pool.stats().free, pool.stats().pages);
    }

    #[test]
    fn ffi_growth_rejects_short_output_before_mutation() {
        use super::ffi::*;
        let h = kw_gpu_new(3, 1, 1);
        let mut table = [99u32; 2];
        let mut out = std::mem::MaybeUninit::<Reply>::uninit();
        let mut fits = 7;
        let first_id = 1;
        // SAFETY: all buffers are live for the calls. The short capacity
        // deliberately advertises only the first element of table.
        unsafe {
            assert_eq!(
                kw_gpu_request(
                    h,
                    b"x".as_ptr(),
                    1,
                    [42u32].as_ptr(),
                    1,
                    1,
                    table.as_mut_ptr(),
                    1,
                    out.as_mut_ptr(),
                ),
                0
            );
            assert_eq!(
                kw_gpu_extend(h, first_id, 2, table.as_mut_ptr(), 1, &mut fits),
                -4
            );
            assert_eq!((fits, table), (7, [0, 99]));
            assert_eq!(
                kw_gpu_extend(h, first_id, 2, table.as_mut_ptr(), 2, &mut fits),
                0
            );
            assert_eq!((fits, table), (1, [1, 2]));
            assert_eq!(
                kw_gpu_extend(h, first_id, 1, table.as_mut_ptr(), 2, &mut fits),
                0
            );
            assert_eq!((fits, table), (0, [1, 2]));
        }
        assert_eq!(kw_gpu_release(h, first_id), 0);
        assert_eq!(kw_gpu_drop(h), 0);
    }

    #[test]
    fn short_ffi_table_is_rejected_before_mutation() {
        use super::ffi::*;
        let h = kw_gpu_new(2, 1, 1);
        let tokens = [42u32, 11];
        let mut table = [99u32];
        let mut out = std::mem::MaybeUninit::<Reply>::uninit();
        // SAFETY: the given lengths describe the real allocations, including
        // the undersized table. The caller never reads uninitialized output.
        let status = unsafe {
            kw_gpu_request(
                h,
                b"x".as_ptr(),
                1,
                tokens.as_ptr(),
                2,
                2,
                table.as_mut_ptr(),
                table.len(),
                out.as_mut_ptr(),
            )
        };
        assert_ne!(status, 0);
        assert_eq!(table, [99]);
        assert_eq!(kw_gpu_clear(h), 0);
        assert_eq!(kw_gpu_drop(h), 0);
        assert_ne!(kw_gpu_drop(h), 0);
        assert_ne!(kw_gpu_clear(h), 0);
    }
}
