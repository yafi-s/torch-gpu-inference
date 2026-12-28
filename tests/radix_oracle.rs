//! Differential tests for the radix index: a brute-force model that recomputes
//! everything from first principles, and the linear scan it replaced.
use kv_weave::{Cache, Config, Error, Namespace, SequenceId};
#[path = "support/scan_cache.rs"]
mod scan_cache;
use scan_cache::ScanCache;

struct Rng(u64);
impl Rng {
    fn below(&mut self, n: usize) -> usize {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 11) as usize % n
    }
}
fn namespace(i: usize) -> Namespace {
    // Vary one field at a time: each must isolate on its own.
    let mut fields = ["m", "r", "t"].map(String::from);
    if i > 0 {
        fields[i - 1].push('2')
    }
    let [model, revision, tenant] = fields;
    Namespace {
        model,
        revision,
        tenant,
    }
}
type Kv = [f32; 2];

/// Reference semantics with no indexes, reference counts or cached flags. An
/// entry is one cached page keyed by its complete token prefix. Lookup is the
/// original scan: `starts_with` over all entries, longest wins.
struct Entry {
    ns: usize,
    tokens: Vec<u32>,
    kv: Vec<Kv>,
    page: u64,
    touched: u64,
}
#[derive(Clone)]
struct Seq {
    ns: usize,
    tokens: Vec<u32>,
    kv: Vec<Kv>,
    pages: Vec<u64>,
}
struct Model {
    config: Config,
    entries: Vec<Entry>,
    seqs: Vec<(SequenceId, Seq)>,
    clock: u64,
    next_page: u64,
    evictions: u64,
}
impl Model {
    fn live(&self, page: u64) -> bool {
        self.seqs.iter().any(|(_, s)| s.pages.contains(&page))
    }
    fn allocated(&self) -> usize {
        let pages = self.seqs.iter().flat_map(|(_, s)| s.pages.iter().copied());
        let all: std::collections::HashSet<_> =
            pages.chain(self.entries.iter().map(|e| e.page)).collect();
        all.len()
    }
    fn idle(&self) -> usize {
        self.entries.iter().filter(|e| !self.live(e.page)).count()
    }
    fn evict(&mut self) -> bool {
        let extended = |e: &Entry| {
            self.entries.iter().any(|x| {
                x.ns == e.ns && x.tokens.len() > e.tokens.len() && x.tokens.starts_with(&e.tokens)
            })
        };
        let victim = (0..self.entries.len())
            .filter(|&i| !extended(&self.entries[i]) && !self.live(self.entries[i].page))
            .min_by_key(|&i| self.entries[i].touched);
        victim.map(|i| self.entries.swap_remove(i)).is_some() && {
            self.evictions += 1;
            true
        }
    }
    fn allocate(&mut self) -> Result<u64, Error> {
        if self.allocated() == self.config.pages && !self.evict() {
            return Err(Error::OutOfPages);
        }
        self.next_page += 1;
        Ok(self.next_page)
    }
    fn touch(&mut self, ns: usize, tokens: &[u32]) {
        self.clock += 1;
        for e in &mut self.entries {
            if e.ns == ns && tokens.starts_with(&e.tokens) {
                e.touched = self.clock
            }
        }
    }
    fn checkout(&mut self, ns: usize, prompt: &[u32]) -> Seq {
        let hit = self
            .entries
            .iter()
            .filter(|e| e.ns == ns && prompt.starts_with(&e.tokens))
            .max_by_key(|e| e.tokens.len());
        let Some(hit) = hit else {
            return Seq {
                ns,
                tokens: vec![],
                kv: vec![],
                pages: vec![],
            };
        };
        let tokens = hit.tokens.clone();
        let mut path: Vec<_> = self
            .entries
            .iter()
            .filter(|e| e.ns == ns && tokens.starts_with(&e.tokens))
            .collect();
        path.sort_by_key(|e| e.tokens.len());
        let seq = Seq {
            ns,
            kv: path.iter().flat_map(|e| e.kv.iter().copied()).collect(),
            pages: path.iter().map(|e| e.page).collect(),
            tokens,
        };
        self.touch(ns, &seq.tokens);
        seq
    }
    fn append(&mut self, at: usize, token: u32, kv: Kv) -> Result<(), Error> {
        let seq = &self.seqs[at].1;
        let last = seq.pages.last().copied();
        if seq.tokens.len() % self.config.page_tokens == 0 {
            let page = self.allocate()?;
            self.seqs[at].1.pages.push(page);
        } else {
            let last = last.unwrap();
            let holders = self.seqs.iter().filter(|(_, s)| s.pages.contains(&last));
            if holders.count() > 1 {
                let page = self.allocate()?;
                *self.seqs[at].1.pages.last_mut().unwrap() = page;
            }
        }
        self.seqs[at].1.tokens.push(token);
        self.seqs[at].1.kv.push(kv);
        Ok(())
    }
    fn publish(&mut self, at: usize, adopt: bool) -> Result<usize, Error> {
        let size = self.config.page_tokens;
        let seq = self.seqs[at].1.clone();
        let full = seq.tokens.len() / size * size;
        if full == 0 {
            return Err(Error::EmptyPrefix);
        }
        self.touch(seq.ns, &seq.tokens[..full]);
        let find = |m: &Model, end: usize| {
            m.entries
                .iter()
                .position(|e| e.ns == seq.ns && e.tokens == seq.tokens[..end])
        };
        let ends = || (size..=full).step_by(size);
        if !adopt {
            for end in ends() {
                if let Some(i) = find(self, end) {
                    if self.entries[i].kv != seq.kv[end - size..end] {
                        return Err(Error::ConflictingPrefix);
                    }
                }
            }
        }
        for end in ends() {
            if let Some(i) = find(self, end) {
                self.seqs[at].1.pages[end / size - 1] = self.entries[i].page;
                let kv = self.entries[i].kv.clone();
                self.seqs[at].1.kv[end - size..end].copy_from_slice(&kv);
            }
        }
        for end in ends() {
            if find(self, end).is_some() {
                continue;
            }
            let own = &self.seqs[at].1.pages;
            let i = end / size - 1;
            let split = |s: &Seq| s.pages.get(i) == Some(&own[i]) && s.pages[i - 1] != own[i - 1];
            if i > 0 && self.seqs.iter().any(|(_, s)| split(s)) {
                return Ok(end - size);
            }
            if self.entries.len() >= self.config.cache_entries && !self.evict() {
                return Ok(end - size);
            }
            self.entries.push(Entry {
                ns: seq.ns,
                tokens: seq.tokens[..end].to_vec(),
                kv: seq.kv[end - size..end].to_vec(),
                page: seq.pages[end / size - 1],
                touched: self.clock,
            });
        }
        Ok(full)
    }
}
/// One head, dimension one, two tokens' worth of softmax: enough to detect any
/// page that holds the wrong tensors.
fn attend(kv: &[Kv], q: f32) -> f64 {
    let scores: Vec<f64> = kv.iter().map(|x| f64::from(q) * f64::from(x[0])).collect();
    let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let w: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
    let dot: f64 = w.iter().zip(kv).map(|(w, x)| w * f64::from(x[1])).sum();
    dot / w.iter().sum::<f64>()
}

fn run_against_model(seed: u64, config: Config, steps: usize, seen: &mut [u64; 6]) {
    let mut rng = Rng(seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1);
    let mut cache = Cache::new(config).unwrap();
    let mut model = Model {
        config,
        entries: vec![],
        seqs: vec![],
        clock: 0,
        next_page: 0,
        evictions: 0,
    };
    for step in 0..steps {
        let context = || format!("seed {seed} step {step} {config:?}");
        let op = rng.below(16);
        if model.seqs.is_empty() || op < 4 {
            let ns = rng.below(4);
            // Binary tokens: random prompts collide with cached prefixes often.
            let len = rng.below(config.page_tokens * 5 + 1);
            let len = len.min(config.pages * config.page_tokens);
            let mut prompt: Vec<u32> = (0..len).map(|_| rng.below(2) as u32).collect();
            // Half of the prompts extend or cut into something cached.
            if !model.entries.is_empty() && rng.below(2) == 0 {
                let known = &model.entries[rng.below(model.entries.len())].tokens;
                let keep = known.len().min(len);
                prompt[..keep].copy_from_slice(&known[..keep]);
            }
            let got = cache.checkout(namespace(ns), &prompt);
            if model.seqs.len() == config.max_sequences {
                assert_eq!(got, Err(Error::SequenceLimit));
                continue;
            }
            let (id, reused) = got.unwrap();
            let expected = model.checkout(ns, &prompt);
            assert_eq!(reused, expected.tokens.len(), "reuse, {}", context());
            seen[0] += u64::from(reused > 0);
            model.seqs.push((id, expected));
        } else {
            let at = rng.below(model.seqs.len());
            let id = model.seqs[at].0;
            match op {
                4 | 5 => {
                    cache.release(id).unwrap();
                    model.seqs.swap_remove(at);
                }
                6 if model.seqs.len() < config.max_sequences => {
                    let child = cache.fork(id).unwrap();
                    let copy = model.seqs[at].1.clone();
                    model.seqs.push((child, copy));
                }
                7 | 8 => {
                    let adopt = rng.below(4) == 0;
                    let got = if adopt {
                        cache.publish_or_adopt(id)
                    } else {
                        cache.publish_prefix(id)
                    };
                    let expected = model.publish(at, adopt);
                    assert_eq!(got, expected, "publish, {}", context());
                    seen[1] += u64::from(got == Err(Error::ConflictingPrefix));
                    let full = model.seqs[at].1.tokens.len() / config.page_tokens;
                    seen[2] += u64::from(got.is_ok_and(|n| n < full * config.page_tokens));
                }
                9 if rng.below(20) == 0 => {
                    model.evictions += model.entries.len() as u64;
                    model.entries.clear();
                    cache.clear_prefixes();
                }
                _ => {
                    let token = rng.below(2) as u32;
                    // Mostly a function of position and token, so equal prefixes
                    // usually carry equal KV; sometimes corrupted to conflict.
                    let position = model.seqs[at].1.tokens.len() as f32;
                    let noise = if rng.below(20) == 0 { 0.5 } else { 0. };
                    let kv = [token as f32 + noise, position + 100. * token as f32 + noise];
                    let got = cache.append(id, token, &kv[..1], &kv[1..]);
                    let expected = model.append(at, token, kv);
                    assert_eq!(got, expected, "append, {}", context());
                    seen[3] += u64::from(got == Err(Error::OutOfPages));
                }
            }
        }
        cache.check_invariants().unwrap();
        let stats = cache.stats();
        assert_eq!(
            (
                stats.allocated_pages,
                stats.cached_prefixes,
                stats.idle_cached_pages,
                stats.evictions,
            ),
            (
                model.allocated(),
                model.entries.len(),
                model.idle(),
                model.evictions,
            ),
            "{}",
            context()
        );
        for (id, seq) in &model.seqs {
            assert_eq!(cache.tokens(*id).unwrap(), seq.tokens);
            if !seq.kv.is_empty() {
                let got = f64::from(cache.attention(*id, &[0.7]).unwrap()[0]);
                let want = attend(&seq.kv, 0.7);
                assert!((got - want).abs() < 1e-3, "{got} {want} {}", context());
            }
        }
    }
    seen[4] += model.evictions;
    for (id, _) in model.seqs {
        cache.release(id).unwrap()
    }
    // Everything cached is now idle, so pressure alone must reclaim all of it.
    let stats = cache.stats();
    assert_eq!(stats.idle_cached_pages, stats.cached_prefixes);
    let (id, _) = cache.checkout(namespace(0), &[]).unwrap();
    for t in 0..config.pages * config.page_tokens {
        cache.append(id, t as u32 + 9, &[1.], &[1.]).unwrap()
    }
    assert_eq!(cache.stats().cached_prefixes, 0);
    cache.release(id).unwrap();
    assert_eq!(cache.stats().allocated_pages, 0);
    cache.check_invariants().unwrap();
    seen[5] += 1;
}
#[test]
fn random_operations_match_the_brute_force_model() {
    let (seeds, steps) = if cfg!(miri) { (2, 60) } else { (60, 2000) };
    let mut seen = [0; 6];
    for seed in 1..=seeds {
        let mut rng = Rng(seed);
        rng.below(2);
        let config = Config {
            pages: [6, 12, 24, 64][rng.below(4)],
            page_tokens: 1 + rng.below(4),
            kv_heads: 1,
            head_dim: 1,
            max_sequences: 1 + rng.below(8),
            cache_entries: [2, 5, 16, 64][rng.below(4)],
        };
        run_against_model(seed, config, steps, &mut seen);
    }
    println!(
        "hits {} conflicts {} truncated publications {} exhaustions {} evictions {} runs {}",
        seen[0], seen[1], seen[2], seen[3], seen[4], seen[5]
    );
    // The run is only evidence if it reached the interesting paths.
    if !cfg!(miri) {
        assert!(seen.iter().all(|&n| n > 50), "{seen:?}");
    }
}

/// With every page boundary published and room for everything, the replaced
/// scan and the radix index must agree on every lookup. When only complete
/// prompts are published, the radix index must reuse at least as much.
#[test]
fn random_lookups_match_the_linear_scan() {
    let rounds = if cfg!(miri) { 25 } else { 4000 };
    let limit = if cfg!(miri) { 256 } else { 1 << 16 };
    for every_boundary in [true, false] {
        let config = Config {
            // The scan keeps private pages for every overlapping entry.
            pages: limit,
            page_tokens: 3,
            kv_heads: 1,
            head_dim: 1,
            max_sequences: 4,
            cache_entries: limit,
        };
        let mut rng = Rng(77);
        let mut radix = Cache::new(config).unwrap();
        let mut scan = ScanCache::new(config).unwrap();
        let (mut radix_total, mut scan_total) = (0, 0);
        for round in 0..rounds {
            let ns = rng.below(4);
            let len = rng.below(25);
            let prompt: Vec<u32> = (0..len).map(|_| rng.below(2) as u32).collect();
            let (a, new) = radix.checkout(namespace(ns), &prompt).unwrap();
            let (b, old) = scan.checkout(namespace(ns), &prompt).unwrap();
            if every_boundary {
                assert_eq!(new, old, "round {round} {prompt:?}");
            } else {
                assert!(new >= old, "round {round} {prompt:?}");
            }
            radix_total += new;
            scan_total += old;
            for (i, &t) in prompt.iter().enumerate() {
                let kv = [t as f32 + i as f32];
                if i >= new {
                    radix.append(a, t, &kv, &kv).unwrap()
                }
                if i >= old {
                    scan.append(b, t, &kv, &kv).unwrap()
                }
                if every_boundary && (i + 1) % 3 == 0 && i >= old {
                    radix.publish_prefix(a).unwrap();
                    scan.publish_prefix(b).unwrap();
                }
            }
            if !every_boundary && prompt.len() >= 3 {
                radix.publish_prefix(a).unwrap();
                scan.publish_prefix(b).unwrap();
            }
            radix.release(a).unwrap();
            scan.release(b).unwrap();
        }
        radix.check_invariants().unwrap();
        assert_eq!((radix.stats().evictions, scan.stats().evictions), (0, 0));
        println!("every_boundary {every_boundary}: radix {radix_total} scan {scan_total}");
        if every_boundary {
            assert_eq!(radix.stats().cached_prefixes, scan.stats().cached_prefixes);
        } else if !cfg!(miri) {
            assert!(radix_total > scan_total);
        }
    }
}
