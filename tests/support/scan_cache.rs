//! The linear prefix scan this repository shipped before the radix index
//! (`src/lib.rs` at commit 6d86047), kept as a differential-test oracle and
//! benchmark baseline. Lookup, publication, eviction and copy-on-write are
//! verbatim. Differences: shared types come from the library, attention and the
//! invariant audit are gone, `idle_pages` is added for measurement, and the
//! limits of 4096 pages and 128 entries are lifted so it can be measured beyond
//! them.
#![allow(dead_code)]
use kv_weave::{Config, Error, Namespace, Result};
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ScanSequence(u64);
#[derive(Clone)]
struct Sequence {
    pages: Vec<usize>,
    tokens: Vec<u32>,
    namespace: Namespace,
}
struct Page {
    refs: usize,
    data: Vec<f32>,
}
#[derive(Clone, PartialEq, Eq, Hash)]
struct Key {
    namespace: Namespace,
    tokens: Vec<u32>,
}
struct Prefix {
    pages: Vec<usize>,
    touched: u128,
}
#[derive(Debug, Clone, Copy)]
pub struct ScanStats {
    pub allocated_pages: usize,
    pub logical_tokens: usize,
    pub sequences: usize,
    pub cached_prefixes: usize,
    pub prefix_hits: u64,
    pub reused_tokens: u64,
    pub cow_copies: u64,
    pub evictions: u64,
    pub allocated_payload_bytes: usize,
}
pub struct ScanCache {
    config: Config,
    pages: Vec<Page>,
    free: Vec<usize>,
    sequences: HashMap<ScanSequence, Sequence>,
    prefixes: HashMap<Key, Prefix>,
    next_id: u64,
    clock: u128,
    hits: u64,
    reused: u64,
    copies: u64,
    evictions: u64,
}
impl ScanCache {
    pub fn new(config: Config) -> Result<Self> {
        let c = config;
        Ok(Self {
            config,
            pages: (0..c.pages)
                .map(|_| Page {
                    refs: 0,
                    data: Vec::new(),
                })
                .collect(),
            free: (0..c.pages).rev().collect(),
            sequences: HashMap::new(),
            prefixes: HashMap::new(),
            next_id: 1,
            clock: 0,
            hits: 0,
            reused: 0,
            copies: 0,
            evictions: 0,
        })
    }
    fn tick(&mut self) -> u128 {
        self.clock += 1;
        self.clock
    }
    fn new_id(&mut self) -> Result<ScanSequence> {
        if self.sequences.len() >= self.config.max_sequences {
            return Err(Error::SequenceLimit);
        }
        let next = self.next_id.checked_add(1).ok_or(Error::IdExhausted)?;
        let id = ScanSequence(self.next_id);
        self.next_id = next;
        Ok(id)
    }
    fn drop_page(&mut self, id: usize) {
        self.pages[id].refs -= 1;
        if self.pages[id].refs == 0 {
            self.pages[id].data = Vec::new();
            self.free.push(id)
        }
    }
    fn evict_one(&mut self) -> bool {
        let key = self
            .prefixes
            .iter()
            .min_by_key(|(_, v)| v.touched)
            .map(|(k, _)| k.clone());
        if let Some(key) = key {
            let old = self.prefixes.remove(&key).unwrap();
            for id in old.pages {
                self.drop_page(id)
            }
            self.evictions += 1;
            true
        } else {
            false
        }
    }
    fn allocate(&mut self) -> Result<usize> {
        while self.free.is_empty() {
            if !self.evict_one() {
                return Err(Error::OutOfPages);
            }
        }
        let id = self.free.pop().unwrap();
        let c = self.config;
        self.pages[id].data = vec![0.; c.page_tokens * c.kv_heads * c.head_dim * 2];
        self.pages[id].refs = 1;
        Ok(id)
    }
    /// Reuse the longest cached full-page prefix. Only reused tokens are installed;
    /// the caller must compute and append the uncached suffix of the prompt.
    pub fn checkout(
        &mut self,
        namespace: Namespace,
        prompt: &[u32],
    ) -> Result<(ScanSequence, usize)> {
        if [&namespace.model, &namespace.revision, &namespace.tenant]
            .iter()
            .any(|s| s.is_empty() || s.len() > 256)
        {
            return Err(Error::InvalidNamespace);
        }
        if prompt.len() > self.config.pages * self.config.page_tokens {
            return Err(Error::InvalidShape);
        }
        let id = self.new_id()?;
        // Bounded entry scan avoids allocating every possible prompt prefix on
        // misses. A radix index would be a separate scalability optimization.
        let matched = self
            .prefixes
            .keys()
            .filter(|key| key.namespace == namespace && prompt.starts_with(&key.tokens))
            .max_by_key(|key| key.tokens.len())
            .cloned();
        let (length, owned) = if let Some(key) = matched {
            let tick = self.tick();
            let entry = self.prefixes.get_mut(&key).unwrap();
            entry.touched = tick;
            (key.tokens.len(), entry.pages.clone())
        } else {
            (0, Vec::new())
        };
        for &page in &owned {
            self.pages[page].refs += 1
        }
        if length > 0 {
            self.hits += 1;
            self.reused += length as u64
        }
        self.sequences.insert(
            id,
            Sequence {
                pages: owned,
                tokens: prompt[..length].to_vec(),
                namespace,
            },
        );
        Ok((id, length))
    }
    pub fn fork(&mut self, parent: ScanSequence) -> Result<ScanSequence> {
        let sequence = self
            .sequences
            .get(&parent)
            .ok_or(Error::UnknownSequence)?
            .clone();
        let id = self.new_id()?;
        for &p in &sequence.pages {
            self.pages[p].refs += 1
        }
        self.sequences.insert(id, sequence);
        Ok(id)
    }
    /// On page exhaustion, active sequence contents stay unchanged. Cold prefix
    /// entries may have been evicted while attempting admission. Allocator OOM
    /// is still process-fatal, as with ordinary Rust Vec allocations.
    pub fn append(
        &mut self,
        id: ScanSequence,
        token: u32,
        key: &[f32],
        value: &[f32],
    ) -> Result<()> {
        let c = self.config;
        let width = c.kv_heads * c.head_dim;
        if key.len() != width || value.len() != width {
            return Err(Error::InvalidShape);
        }
        if key.iter().chain(value).any(|x| !x.is_finite()) {
            return Err(Error::NonFinite);
        }
        let seq = self.sequences.get(&id).ok_or(Error::UnknownSequence)?;
        let offset = seq.tokens.len() % c.page_tokens;
        let old = seq.pages.last().copied();
        let page = if offset == 0 {
            self.allocate()?
        } else if self.pages[old.unwrap()].refs > 1 {
            let new = self.allocate()?;
            let old = old.unwrap();
            // Copy only the initialized prefix of a partially filled shared page.
            let used = offset * width * 2;
            let (left, right) = if old < new {
                let (a, b) = self.pages.split_at_mut(new);
                (&a[old].data, &mut b[0].data)
            } else {
                let (a, b) = self.pages.split_at_mut(old);
                (&b[0].data, &mut a[new].data)
            };
            right[..used].copy_from_slice(&left[..used]);
            self.drop_page(old);
            self.copies += 1;
            new
        } else {
            old.unwrap()
        };
        let seq = self.sequences.get_mut(&id).unwrap();
        if offset == 0 {
            seq.pages.push(page)
        } else {
            *seq.pages.last_mut().unwrap() = page
        }
        let start = offset * width * 2;
        self.pages[page].data[start..start + width].copy_from_slice(key);
        self.pages[page].data[start + width..start + width * 2].copy_from_slice(value);
        seq.tokens.push(token);
        Ok(())
    }
    /// Cache the largest complete-page prefix. Namespace and exact token vectors
    /// are part of the key. Publishing conflicting KV values for the same key is
    /// rejected instead of silently poisoning future readers.
    pub fn publish_prefix(&mut self, id: ScanSequence) -> Result<usize> {
        if self.config.cache_entries == 0 {
            return Err(Error::CacheDisabled);
        }
        let seq = self.sequences.get(&id).ok_or(Error::UnknownSequence)?;
        let blocks = seq.tokens.len() / self.config.page_tokens;
        if blocks == 0 {
            return Err(Error::EmptyPrefix);
        }
        let length = blocks * self.config.page_tokens;
        let key = Key {
            namespace: seq.namespace.clone(),
            tokens: seq.tokens[..length].to_vec(),
        };
        let pages = seq.pages[..blocks].to_vec();
        if let Some(existing) = self.prefixes.get(&key) {
            let conflict = existing
                .pages
                .iter()
                .zip(&pages)
                .any(|(&a, &b)| self.pages[a].data != self.pages[b].data);
            // Even a rejected duplicate touched this exact key. Refresh its
            // recency without replacing tensors, so multi-layer publishers
            // cannot disagree on eviction solely due to floating-point ulps.
            let tick = self.tick();
            self.prefixes.get_mut(&key).unwrap().touched = tick;
            if conflict {
                return Err(Error::ConflictingPrefix);
            }
            return Ok(length);
        }
        // Pin first: eviction is allowed to remove other references to these pages.
        for &p in &pages {
            self.pages[p].refs += 1
        }
        if self.prefixes.len() >= self.config.cache_entries {
            self.evict_one();
        }
        let touched = self.tick();
        self.prefixes.insert(key, Prefix { pages, touched });
        Ok(length)
    }
    pub fn release(&mut self, id: ScanSequence) -> Result<()> {
        let seq = self.sequences.remove(&id).ok_or(Error::UnknownSequence)?;
        for p in seq.pages {
            self.drop_page(p)
        }
        Ok(())
    }
    pub fn clear_prefixes(&mut self) {
        while self.evict_one() {}
    }
    pub fn tokens(&self, id: ScanSequence) -> Result<&[u32]> {
        Ok(&self
            .sequences
            .get(&id)
            .ok_or(Error::UnknownSequence)?
            .tokens)
    }
    pub fn stats(&self) -> ScanStats {
        let allocated = self.pages.iter().filter(|p| p.refs > 0).count();
        let c = self.config;
        ScanStats {
            allocated_pages: allocated,
            logical_tokens: self.sequences.values().map(|s| s.tokens.len()).sum(),
            sequences: self.sequences.len(),
            cached_prefixes: self.prefixes.len(),
            prefix_hits: self.hits,
            reused_tokens: self.reused,
            cow_copies: self.copies,
            evictions: self.evictions,
            allocated_payload_bytes: allocated
                * c.page_tokens
                * c.kv_heads
                * c.head_dim
                * 2
                * std::mem::size_of::<f32>(),
        }
    }
    /// Pages held only by cache entries, found by brute force.
    pub fn idle_pages(&self) -> usize {
        let mut live = vec![false; self.pages.len()];
        for seq in self.sequences.values() {
            seq.pages.iter().for_each(|&p| live[p] = true)
        }
        (0..self.pages.len())
            .filter(|&p| self.pages[p].refs > 0 && !live[p])
            .count()
    }
}
