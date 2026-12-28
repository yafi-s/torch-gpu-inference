//! Bounded, single-layer KV storage and numerically stable CPU attention.
//! Ownership is explicit: sequences and cached prefixes each hold page references.
#![deny(unsafe_op_in_unsafe_fn)]
use std::collections::{HashMap, HashSet};
pub mod ffi;
pub mod gpu_pages;
mod radix;
use radix::{NodeId, RadixIndex};

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct Namespace {
    pub model: String,
    pub revision: String,
    pub tenant: String,
}
#[derive(Clone, Copy, Debug)]
pub struct Config {
    pub pages: usize,
    pub page_tokens: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub max_sequences: usize,
    /// Upper bound on cached pages. Each cached page is one matchable prefix.
    pub cache_entries: usize,
}
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Error {
    InvalidConfig,
    InvalidNamespace,
    InvalidShape,
    NonFinite,
    UnknownSequence,
    OutOfPages,
    SequenceLimit,
    EmptySequence,
    CacheDisabled,
    EmptyPrefix,
    ConflictingPrefix,
    IdExhausted,
    Invariant,
}
impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}
impl std::error::Error for Error {}
pub type Result<T> = std::result::Result<T, Error>;
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SequenceId(u64);
#[derive(Clone)]
struct Sequence {
    pages: Vec<usize>,
    tokens: Vec<u32>,
    namespace: Namespace,
}
struct Page {
    refs: usize,
    /// Radix node that publishes this page, if any.
    node: Option<NodeId>,
    data: Vec<f32>,
}
#[derive(Debug, Clone, Copy)]
pub struct Stats {
    pub allocated_pages: usize,
    pub logical_tokens: usize,
    pub sequences: usize,
    /// Distinct cached page-aligned prefixes, one page each.
    pub cached_prefixes: usize,
    /// Cached pages no sequence holds; eviction can reclaim all of them.
    pub idle_cached_pages: usize,
    pub prefix_hits: u64,
    pub reused_tokens: u64,
    pub cow_copies: u64,
    pub evictions: u64,
    pub allocated_payload_bytes: usize,
}
const MAX_PAGES: usize = 1 << 17;
pub struct Cache {
    config: Config,
    pages: Vec<Page>,
    free: Vec<usize>,
    sequences: HashMap<SequenceId, Sequence>,
    index: RadixIndex,
    next_id: u64,
    clock: u64,
    hits: u64,
    reused: u64,
    copies: u64,
    evictions: u64,
}
impl Cache {
    pub fn new(config: Config) -> Result<Self> {
        let c = config;
        if c.pages == 0
            || c.pages > MAX_PAGES
            || c.page_tokens == 0
            || c.page_tokens > 1024
            || c.kv_heads == 0
            || c.kv_heads > 128
            || c.head_dim == 0
            || c.head_dim > 512
            || c.max_sequences == 0
            || c.max_sequences > 128
            || c.cache_entries > MAX_PAGES
        {
            return Err(Error::InvalidConfig);
        }
        let slots = c.pages * c.page_tokens;
        let payload = slots
            .checked_mul(c.kv_heads)
            .and_then(|n| n.checked_mul(c.head_dim))
            .and_then(|n| n.checked_mul(2))
            .ok_or(Error::InvalidConfig)?;
        // The index stores each cached page's tokens once, however many cached
        // prefixes run through it, so it adds at most one copy of the slots.
        let token_copies = c.max_sequences + usize::from(c.cache_entries > 0);
        if payload > 64 * 1024 * 1024 || slots * token_copies > 16 * 1024 * 1024 {
            return Err(Error::InvalidConfig);
        }
        Ok(Self {
            config,
            pages: (0..c.pages)
                .map(|_| Page {
                    refs: 0,
                    node: None,
                    data: Vec::new(),
                })
                .collect(),
            free: (0..c.pages).rev().collect(),
            sequences: HashMap::new(),
            index: RadixIndex::default(),
            next_id: 1,
            clock: 0,
            hits: 0,
            reused: 0,
            copies: 0,
            evictions: 0,
        })
    }
    fn tick(&mut self) -> u64 {
        self.clock += 1;
        self.clock
    }
    fn new_id(&mut self) -> Result<SequenceId> {
        if self.sequences.len() >= self.config.max_sequences {
            return Err(Error::SequenceLimit);
        }
        let next = self.next_id.checked_add(1).ok_or(Error::IdExhausted)?;
        let id = SequenceId(self.next_id);
        self.next_id = next;
        Ok(id)
    }
    fn retain_page(&mut self, id: usize) {
        let page = &mut self.pages[id];
        page.refs += 1;
        if let (2, Some(node)) = (page.refs, page.node) {
            self.index.set_idle(node, false)
        }
    }
    fn drop_page(&mut self, id: usize) {
        let page = &mut self.pages[id];
        page.refs -= 1;
        if page.refs == 0 {
            page.data = Vec::new();
            self.free.push(id)
        } else if let (1, Some(node)) = (page.refs, page.node) {
            self.index.set_idle(node, true)
        }
    }
    /// Evict the coldest cached page that nothing else needs. Every success
    /// frees exactly one physical page; pages held by live sequences and
    /// interior pages with cached descendants are never candidates.
    fn evict_one(&mut self) -> bool {
        let Some(page) = self.index.evict() else {
            return false;
        };
        self.pages[page].node = None;
        self.drop_page(page);
        self.evictions += 1;
        true
    }
    fn allocate(&mut self) -> Result<usize> {
        if self.free.is_empty() && !self.evict_one() {
            return Err(Error::OutOfPages);
        }
        let id = self.free.pop().unwrap();
        let c = self.config;
        self.pages[id].data = vec![0.; c.page_tokens * c.kv_heads * c.head_dim * 2];
        self.pages[id].refs = 1;
        Ok(id)
    }
    /// Reuse the longest cached full-page prefix, including the shared part of a
    /// longer or diverging cached prompt. Only reused tokens are installed;
    /// the caller must compute and append the uncached suffix of the prompt.
    pub fn checkout(
        &mut self,
        namespace: Namespace,
        prompt: &[u32],
    ) -> Result<(SequenceId, usize)> {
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
        let path = self
            .index
            .walk(&namespace, None, prompt, self.config.page_tokens);
        let owned: Vec<_> = path.iter().map(|&n| self.index.page(n)).collect();
        let length = owned.len() * self.config.page_tokens;
        for &page in &owned {
            self.retain_page(page)
        }
        if let Some(&node) = path.last() {
            let tick = self.tick();
            self.index.touch(node, tick);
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
    pub fn fork(&mut self, parent: SequenceId) -> Result<SequenceId> {
        let sequence = self
            .sequences
            .get(&parent)
            .ok_or(Error::UnknownSequence)?
            .clone();
        let id = self.new_id()?;
        for &p in &sequence.pages {
            self.retain_page(p)
        }
        self.sequences.insert(id, sequence);
        Ok(id)
    }
    /// `OutOfPages` means every page is held by a live sequence; neither
    /// sequences nor cached prefixes have changed. Allocator OOM is still
    /// process-fatal, as with ordinary Rust Vec allocations.
    pub fn append(&mut self, id: SequenceId, token: u32, key: &[f32], value: &[f32]) -> Result<()> {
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
    /// Cache the sequence's complete pages and return how many tokens are now
    /// cached. Tokens are compared exactly within the namespace. If any cached
    /// page on the path has the same tokens but different KV values, nothing is
    /// published and `ConflictingPrefix` is returned.
    ///
    /// Pages that were already cached with equal values replace the sequence's
    /// own copies. The result is shorter than the sequence's complete pages when
    /// `cache_entries` is reached and every cached page is held by a live
    /// sequence, or when a fork shares the next page but not the cached page
    /// above it.
    pub fn publish_prefix(&mut self, id: SequenceId) -> Result<usize> {
        self.publish(id, false)
    }
    /// Like `publish_prefix`, but on a mismatch the first published values win
    /// and the sequence switches to them. For callers whose KV differs only by
    /// floating-point rounding, such as one token computed in different batches.
    pub fn publish_or_adopt(&mut self, id: SequenceId) -> Result<usize> {
        self.publish(id, true)
    }
    fn publish(&mut self, id: SequenceId, adopt: bool) -> Result<usize> {
        if self.config.cache_entries == 0 {
            return Err(Error::CacheDisabled);
        }
        let size = self.config.page_tokens;
        let mut seq = self.sequences.remove(&id).ok_or(Error::UnknownSequence)?;
        let blocks = seq.tokens.len() / size;
        let result = if blocks == 0 {
            Err(Error::EmptyPrefix)
        } else {
            self.publish_blocks(&mut seq, blocks, adopt)
        };
        self.sequences.insert(id, seq);
        result.map(|published| published * size)
    }
    fn publish_blocks(&mut self, seq: &mut Sequence, blocks: usize, adopt: bool) -> Result<usize> {
        let size = self.config.page_tokens;
        // A cached page in this sequence implies the cached path above it, so
        // publishing again after each new page only looks at what is new.
        let held = seq.pages[..blocks]
            .iter()
            .rposition(|&p| self.pages[p].node.is_some())
            .map_or(0, |i| i + 1);
        let above = held
            .checked_sub(1)
            .and_then(|i| self.pages[seq.pages[i]].node);
        let tokens = &seq.tokens[held * size..blocks * size];
        let found = self.index.walk(&seq.namespace, above, tokens, size);
        let mut parent = found.last().copied().or(above);
        // A rejected duplicate still counts as a use, so that per-layer caches
        // which disagree only by rounding keep the same eviction order.
        let tick = self.tick();
        if let Some(node) = parent {
            self.index.touch(node, tick);
        }
        let cached: Vec<_> = found.iter().map(|&n| self.index.page(n)).collect();
        if !adopt
            && cached
                .iter()
                .zip(&seq.pages[held..])
                .any(|(&a, &b)| self.pages[a].data != self.pages[b].data)
        {
            return Err(Error::ConflictingPrefix);
        }
        // A sequence holds the cached path itself, never equal copies of it.
        // Together with the fork check below this keeps every page above a live
        // page live, so no idle page is ever stuck behind a live descendant.
        for (own, &page) in seq.pages[held..].iter_mut().zip(&cached) {
            self.retain_page(page);
            self.drop_page(std::mem::replace(own, page));
        }
        for i in held + cached.len()..blocks {
            // A fork may still hold its own copy of the page above this one.
            let page = seq.pages[i];
            if i > 0 && self.pages[page].refs > 1 {
                let above = seq.pages[i - 1];
                let mut others = self.sequences.values();
                if others.any(|s| s.pages.get(i) == Some(&page) && s.pages[i - 1] != above) {
                    return Ok(i);
                }
            }
            if self.index.len() >= self.config.cache_entries && !self.evict_one() {
                return Ok(i);
            }
            let block = &seq.tokens[i * size..(i + 1) * size];
            let node = self.index.insert(&seq.namespace, parent, block, page, tick);
            self.pages[page].node = Some(node);
            self.pages[page].refs += 1;
            parent = Some(node);
        }
        Ok(blocks)
    }
    pub fn release(&mut self, id: SequenceId) -> Result<()> {
        let seq = self.sequences.remove(&id).ok_or(Error::UnknownSequence)?;
        for p in seq.pages {
            self.drop_page(p)
        }
        Ok(())
    }
    /// Forget every cached prefix. Pages held by live sequences stay valid.
    pub fn clear_prefixes(&mut self) {
        for page in self.index.drain() {
            self.pages[page].node = None;
            self.drop_page(page);
            self.evictions += 1;
        }
    }
    pub fn tokens(&self, id: SequenceId) -> Result<&[u32]> {
        Ok(&self
            .sequences
            .get(&id)
            .ok_or(Error::UnknownSequence)?
            .tokens)
    }
    /// Single-position causal attention over the sequence's stored prefix. GQA
    /// maps contiguous groups of query heads to one KV head. Accumulation uses
    /// f64 online softmax; storage and returned vectors use f32.
    pub fn attention(&self, id: SequenceId, query: &[f32]) -> Result<Vec<f32>> {
        let c = self.config;
        let seq = self.sequences.get(&id).ok_or(Error::UnknownSequence)?;
        if seq.tokens.is_empty() {
            return Err(Error::EmptySequence);
        }
        if query.is_empty() || query.len() % c.head_dim != 0 {
            return Err(Error::InvalidShape);
        }
        let qh = query.len() / c.head_dim;
        if qh > 128 || qh % c.kv_heads != 0 {
            return Err(Error::InvalidShape);
        }
        if query.iter().any(|v| !v.is_finite()) {
            return Err(Error::NonFinite);
        }
        let mut result = vec![0.; query.len()];
        let width = c.kv_heads * c.head_dim;
        let scale = 1. / (c.head_dim as f64).sqrt();
        for head in 0..qh {
            let kv = head / (qh / c.kv_heads);
            let mut maximum = f64::NEG_INFINITY;
            let mut denominator = 0.;
            let mut acc = vec![0.; c.head_dim];
            for position in 0..seq.tokens.len() {
                let data = &self.pages[seq.pages[position / c.page_tokens]].data;
                let base = position % c.page_tokens * width * 2 + kv * c.head_dim;
                let score = (0..c.head_dim)
                    .map(|j| f64::from(query[head * c.head_dim + j]) * f64::from(data[base + j]))
                    .sum::<f64>()
                    * scale;
                let new_max = maximum.max(score);
                let old_scale = (maximum - new_max).exp();
                let weight = (score - new_max).exp();
                denominator = denominator * old_scale + weight;
                for j in 0..c.head_dim {
                    acc[j] = acc[j] * old_scale + weight * f64::from(data[base + width + j])
                }
                maximum = new_max;
            }
            for j in 0..c.head_dim {
                result[head * c.head_dim + j] = (acc[j] / denominator) as f32
            }
        }
        Ok(result)
    }
    pub fn stats(&self) -> Stats {
        let allocated = self.pages.len() - self.free.len();
        let c = self.config;
        Stats {
            allocated_pages: allocated,
            logical_tokens: self.sequences.values().map(|s| s.tokens.len()).sum(),
            sequences: self.sequences.len(),
            cached_prefixes: self.index.len(),
            idle_cached_pages: self.index.idle(),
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
    pub fn check_invariants(&self) -> Result<()> {
        let mut expected = vec![0; self.pages.len()];
        let c = self.config;
        for seq in self.sequences.values() {
            if seq.pages.len() != seq.tokens.len().div_ceil(c.page_tokens) {
                return Err(Error::Invariant);
            }
            let unique: HashSet<_> = seq.pages.iter().collect();
            if unique.len() != seq.pages.len() {
                return Err(Error::Invariant);
            }
            for (i, &p) in seq.pages.iter().enumerate() {
                expected[p] += 1;
                // Holding a cached page means holding the cached path above it.
                if let Some(node) = self.pages[p].node {
                    let (above, block) = self.index.edge(node);
                    if above != i.checked_sub(1).map(|i| seq.pages[i])
                        || seq.tokens.chunks(c.page_tokens).nth(i) != Some(block)
                    {
                        return Err(Error::Invariant);
                    }
                }
            }
        }
        let mut nodes = vec![None; self.pages.len()];
        for (node, page) in self.index.pages() {
            expected[page] += 1;
            if nodes[page].replace(node).is_some() {
                return Err(Error::Invariant);
            }
        }
        if self.index.len() > c.cache_entries
            || !self.index.audit(c.page_tokens, |p| self.pages[p].refs)
        {
            return Err(Error::Invariant);
        }
        let free: HashSet<_> = self.free.iter().copied().collect();
        if free.len() != self.free.len() {
            return Err(Error::Invariant);
        }
        for (i, page) in self.pages.iter().enumerate() {
            if page.refs != expected[i]
                || page.node != nodes[i]
                || free.contains(&i) != (page.refs == 0)
            {
                return Err(Error::Invariant);
            }
            if page.refs > 0 && page.data.len() != c.page_tokens * c.kv_heads * c.head_dim * 2 {
                return Err(Error::Invariant);
            }
        }
        Ok(())
    }
}
