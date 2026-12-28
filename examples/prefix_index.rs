//! Radix index versus the linear scan it replaced: lookup latency as the number
//! of cached prefixes grows, then hit rate, payload and metadata on seeded
//! synthetic request traces. No model runs here.
//!
//!     cargo run --release --example prefix_index -- [output.jsonl]
use kv_weave::{Cache, Config, Namespace, Result, SequenceId};
use std::alloc::{GlobalAlloc, Layout, System};
use std::fmt::Write as _;
use std::hint::black_box;
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::time::{Duration, Instant};
#[path = "../tests/support/scan_cache.rs"]
mod scan_cache;
use scan_cache::{ScanCache, ScanSequence};

/// Counts requested heap bytes, so metadata is measured rather than estimated.
struct Counting;
static HEAP: AtomicUsize = AtomicUsize::new(0);
// SAFETY: every call is forwarded to the system allocator unchanged.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        HEAP.fetch_add(layout.size(), Relaxed);
        unsafe { System.alloc(layout) }
    }
    unsafe fn dealloc(&self, pointer: *mut u8, layout: Layout) {
        HEAP.fetch_sub(layout.size(), Relaxed);
        unsafe { System.dealloc(pointer, layout) }
    }
}
#[global_allocator]
static ALLOCATOR: Counting = Counting;

/// The operations both implementations share.
trait Kv {
    type Id: Copy;
    fn build(config: Config) -> Self;
    fn checkout(&mut self, ns: Namespace, prompt: &[u32]) -> Result<(Self::Id, usize)>;
    fn fork(&mut self, id: Self::Id) -> Result<Self::Id>;
    fn append(&mut self, id: Self::Id, token: u32, kv: &[f32]) -> Result<()>;
    fn publish(&mut self, id: Self::Id) -> Result<usize>;
    fn release(&mut self, id: Self::Id) -> Result<()>;
    /// Allocated payload bytes, cached prefixes, evictions.
    fn counters(&self) -> (usize, usize, u64);
    fn idle_pages(&self) -> usize;
}
macro_rules! kv {
    ($cache:ty, $id:ty, $idle:expr) => {
        impl Kv for $cache {
            type Id = $id;
            fn build(config: Config) -> Self {
                Self::new(config).unwrap()
            }
            fn checkout(&mut self, ns: Namespace, prompt: &[u32]) -> Result<($id, usize)> {
                self.checkout(ns, prompt)
            }
            fn fork(&mut self, id: $id) -> Result<$id> {
                self.fork(id)
            }
            fn append(&mut self, id: $id, token: u32, kv: &[f32]) -> Result<()> {
                self.append(id, token, kv, kv)
            }
            fn publish(&mut self, id: $id) -> Result<usize> {
                self.publish_prefix(id)
            }
            fn release(&mut self, id: $id) -> Result<()> {
                self.release(id)
            }
            fn counters(&self) -> (usize, usize, u64) {
                let s = self.stats();
                (s.allocated_payload_bytes, s.cached_prefixes, s.evictions)
            }
            fn idle_pages(&self) -> usize {
                $idle(self)
            }
        }
    };
}
kv!(Cache, SequenceId, |c: &Cache| c.stats().idle_cached_pages);
kv!(ScanCache, ScanSequence, ScanCache::idle_pages);

struct Rng(u64);
impl Rng {
    /// Uniform in `low..=high`.
    fn range(&mut self, low: usize, high: usize) -> usize {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        low + (z ^ (z >> 31)) as usize % (high - low + 1)
    }
    fn tokens(&mut self, low: usize, high: usize) -> Vec<u32> {
        let n = self.range(low, high);
        (0..n).map(|_| self.range(0, 31_999) as u32).collect()
    }
}
fn namespace() -> Namespace {
    Namespace {
        model: "synthetic-model".into(),
        revision: "v1".into(),
        tenant: "tenant-0".into(),
    }
}
fn median(mut v: Vec<f64>) -> (f64, f64, f64) {
    v.sort_by(f64::total_cmp);
    (v[v.len() / 2], v[0], v[v.len() - 1])
}

// ---- Lookup latency ----

const BLOCK: usize = 16;
const REPEATS: usize = 7;
/// Prompt number `i`: four pages. `shared` prompts have three pages in common,
/// `disjoint` prompts differ from the first token on.
fn prompt(shape: &str, i: usize) -> Vec<u32> {
    let i = i as u32;
    let common = if shape == "shared" { 0 } else { i + 1 };
    let mut p = vec![7; 4 * BLOCK];
    p[0] = common;
    p[3 * BLOCK] = i + 1;
    p
}
fn latency<C: Kv>(name: &str, shape: &str, count: usize, fast: bool, out: &mut String) {
    let before = HEAP.load(Relaxed);
    let mut cache = C::build(Config {
        pages: count + 64,
        page_tokens: BLOCK,
        kv_heads: 1,
        head_dim: 1,
        max_sequences: 4,
        cache_entries: count,
    });
    let empty = cache.checkout(namespace(), &[]).unwrap().0;
    // `count` distinct page-aligned prefixes, every page boundary published.
    let prompts = if shape == "shared" {
        count - 3
    } else {
        count / 4
    };
    let mut shared = empty;
    for i in 0..prompts {
        let p = prompt(shape, i);
        // Forking avoids timing out on the scan's own O(n) checkout.
        let from = if shape == "shared" && i > 0 {
            3 * BLOCK
        } else {
            0
        };
        let id = cache.fork(if from > 0 { shared } else { empty }).unwrap();
        for (j, &t) in p.iter().enumerate().skip(from) {
            cache.append(id, t, &[t as f32]).unwrap();
            if (j + 1) % BLOCK == 0 {
                cache.publish(id).unwrap();
            }
            if shape == "shared" && i == 0 && j + 1 == 3 * BLOCK {
                shared = cache.fork(id).unwrap();
            }
        }
        cache.release(id).unwrap();
    }
    if shape == "shared" {
        cache.release(shared).unwrap();
    }
    let (payload, cached, _) = cache.counters();
    assert_eq!(cached, count);
    let metadata = HEAP.load(Relaxed) - before - payload;
    let mut rng = Rng(9);
    let ops = if fast {
        20_000
    } else {
        (1_000_000 / count).clamp(10, 20_000)
    };
    for probe in ["hit", "miss"] {
        let mut samples = Vec::new();
        for repeat in 0..=REPEATS {
            let inputs: Vec<_> = (0..ops)
                .map(|_| {
                    let mut p = prompt(shape, rng.range(0, prompts - 1));
                    p.extend([5; BLOCK]);
                    if probe == "miss" {
                        p[0] = u32::MAX
                    }
                    (namespace(), p)
                })
                .collect();
            let mut reused = 0;
            let start = Instant::now();
            for (ns, p) in inputs.into_iter() {
                let (id, n) = cache.checkout(ns, black_box(&p)).unwrap();
                reused += n;
                cache.release(id).unwrap();
            }
            let elapsed = start.elapsed();
            assert_eq!(reused, if probe == "hit" { ops * 4 * BLOCK } else { 0 });
            // The first pass only warms the CPU caches.
            if repeat > 0 {
                samples.push(elapsed.as_nanos() as f64 / ops as f64);
            }
        }
        row(out, name, shape, count, probe, ops, metadata, samples);
    }
    // Steady state: a full index admits one page by evicting another.
    let mut samples = Vec::new();
    let mut fresh = 1_000_000_000;
    let ops = ops.min(2_000);
    for repeat in 0..=REPEATS {
        let mut elapsed = Duration::ZERO;
        for _ in 0..ops {
            let id = cache.fork(empty).unwrap();
            fresh += 1;
            // Appends are timed too: either index may evict there instead.
            let start = Instant::now();
            for _ in 0..BLOCK {
                cache.append(id, fresh, &[1.]).unwrap();
            }
            cache.publish(id).unwrap();
            elapsed += start.elapsed();
            cache.release(id).unwrap();
        }
        if repeat > 0 {
            samples.push(elapsed.as_nanos() as f64 / ops as f64);
        }
    }
    row(
        out,
        name,
        shape,
        count,
        "admit page",
        ops,
        metadata,
        samples,
    );
}
#[allow(clippy::too_many_arguments)]
fn row(
    out: &mut String,
    name: &str,
    shape: &str,
    count: usize,
    probe: &str,
    ops: usize,
    metadata: usize,
    samples: Vec<f64>,
) {
    let raw = format!("{samples:.1?}");
    let (mid, low, high) = median(samples);
    println!(
        "| {shape} | {count} | {probe} | {name} | {mid:.0} | {low:.0}–{high:.0} | {:.0} |",
        metadata as f64 / count as f64
    );
    writeln!(out, "{{\"experiment\":\"latency\",\"index\":\"{name}\",\"shape\":\"{shape}\",\"cached_prefixes\":{count},\"operation\":\"{probe}\",\"ops_per_repeat\":{ops},\"ns_per_op\":{raw},\"median_ns\":{mid:.1},\"metadata_bytes\":{metadata}}}").unwrap();
}

// ---- Request traces ----

struct Request {
    prompt: Vec<u32>,
    output: Vec<u32>,
}
const REQUESTS: usize = 2_000;
const IN_FLIGHT: usize = 8;
fn trace(workload: &str, seed: u64) -> Vec<Request> {
    let mut rng = Rng(seed);
    let r = &mut rng;
    let mut requests = Vec::new();
    match workload {
        // Four system prompts, half of the traffic on the first.
        "system-prompt" => {
            let systems: Vec<_> = (0..4).map(|_| r.tokens(100, 400)).collect();
            while requests.len() < REQUESTS {
                let pick = [0, 0, 0, 1, 2, 3][r.range(0, 5)];
                let mut prompt = systems[pick].clone();
                prompt.extend(r.tokens(10, 200));
                let output = r.tokens(16, 64);
                requests.push(Request { prompt, output });
            }
        }
        // 32 interleaved conversations. Each turn resends the whole history,
        // including the model's previous answers.
        "multi-turn" => {
            let mut chats: Vec<(Vec<u32>, usize)> = vec![(vec![], 0); 32];
            while requests.len() < REQUESTS {
                let chat = &mut chats[r.range(0, 31)];
                if chat.1 == 0 {
                    *chat = (r.tokens(20, 60), r.range(1, 8));
                }
                chat.0.extend(r.tokens(10, 60));
                let output = r.tokens(16, 60);
                let prompt = chat.0.clone();
                chat.0.extend(&output);
                chat.1 -= 1;
                requests.push(Request { prompt, output });
            }
        }
        // One instruction, 6 tasks, 3 of that task's 5 examples in random order,
        // then a private query. Branch points ignore page boundaries.
        "few-shot-tree" => {
            let instruction = r.tokens(40, 80);
            let tasks: Vec<Vec<_>> = (0..6)
                .map(|_| (0..6).map(|_| r.tokens(20, 70)).collect())
                .collect();
            while requests.len() < REQUESTS {
                let task = &tasks[r.range(0, 5)];
                let mut prompt = instruction.clone();
                prompt.extend(&task[0]);
                let mut examples = vec![1, 2, 3, 4, 5];
                for _ in 0..3 {
                    let pick = examples.swap_remove(r.range(0, examples.len() - 1));
                    prompt.extend(&task[pick]);
                }
                prompt.extend(r.tokens(10, 60));
                let output = r.tokens(8, 32);
                requests.push(Request { prompt, output });
            }
        }
        // Nothing repeats. The index can only cost.
        "no-sharing" => {
            for _ in 0..REQUESTS {
                let prompt = r.tokens(100, 500);
                let output = r.tokens(16, 64);
                requests.push(Request { prompt, output });
            }
        }
        _ => unreachable!(),
    }
    requests
}
#[derive(Default, Clone)]
struct Outcome {
    hit_rate: f64,
    reused: usize,
    prompt_tokens: usize,
    computed: usize,
    live_payload: usize,
    peak_payload: usize,
    metadata: usize,
    evictions: u64,
    index_us: f64,
    total_us: f64,
}
/// Pages hold 16 tokens of a 4-head, dimension-8 layer: 4096 bytes, the shape of
/// one stories260K layer. The pool is 1024 pages, 4 MiB.
fn replay<C: Kv>(requests: &[Request], entries: usize) -> Outcome {
    let mut o = Outcome::default();
    let mut active: std::collections::VecDeque<C::Id> =
        std::collections::VecDeque::with_capacity(IN_FLIGHT + 1);
    let mut kv = [0f32; 32];
    let names: Vec<_> = requests.iter().map(|_| namespace()).collect();
    let names_heap: usize = names
        .iter()
        .map(|n| n.model.len() + n.revision.len() + n.tenant.len())
        .sum();
    let mut names_left = names_heap;
    let before = HEAP.load(Relaxed) - names_heap;
    let started = Instant::now();
    let mut paused = Duration::ZERO;
    let mut index = Duration::ZERO;
    let mut cache = C::build(Config {
        pages: 1024,
        page_tokens: BLOCK,
        kv_heads: 4,
        head_dim: 8,
        max_sequences: IN_FLIGHT,
        cache_entries: entries,
    });
    for (request, ns) in requests.iter().zip(names) {
        if active.len() == IN_FLIGHT {
            let start = Instant::now();
            cache.release(active.pop_front().unwrap()).unwrap();
            index += start.elapsed();
        }
        names_left -= ns.model.len() + ns.revision.len() + ns.tenant.len();
        let prompt = &request.prompt;
        let start = Instant::now();
        // As in the serving engine: the last prompt token is always computed.
        let (id, reused) = cache.checkout(ns, &prompt[..prompt.len() - 1]).unwrap();
        index += start.elapsed();
        o.reused += reused;
        o.prompt_tokens += prompt.len();
        let all = prompt.iter().chain(&request.output).enumerate();
        for (i, &token) in all.skip(reused) {
            kv.fill(token as f32 + i as f32);
            cache.append(id, token, &kv).unwrap();
            o.computed += 1;
            // Also as in the serving engine: publish at every prompt page
            // boundary. This is the scan's best case; it only matches whole
            // published entries.
            if entries > 0 && (i + 1) % BLOCK == 0 && i < prompt.len() {
                let start = Instant::now();
                cache.publish(id).unwrap();
                index += start.elapsed();
            }
        }
        active.push_back(id);
        let start = Instant::now();
        let (payload, _, evictions) = cache.counters();
        let live = payload - cache.idle_pages() * 4096;
        // The names still queued belong to the driver, not the cache.
        let heap = HEAP.load(Relaxed) - before - names_left;
        o.metadata = o.metadata.max(heap - payload);
        o.live_payload = o.live_payload.max(live);
        o.peak_payload = o.peak_payload.max(payload);
        o.evictions = evictions;
        paused += start.elapsed();
    }
    o.total_us = (started.elapsed() - paused).as_secs_f64() * 1e6;
    o.index_us = index.as_secs_f64() * 1e6;
    o.hit_rate = o.reused as f64 / o.prompt_tokens as f64;
    o
}
fn traces(out: &mut String) {
    println!("\n| Workload | Index | Prompt tokens reused | Peak live payload KiB | Peak allocated payload KiB | Peak metadata KiB | Index µs/request | Total µs/request |");
    println!("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |");
    for workload in ["system-prompt", "multi-turn", "few-shot-tree", "no-sharing"] {
        let modes = ["off", "scan-128", "scan-uncapped", "radix"];
        let mut results: Vec<Vec<Outcome>> = vec![vec![]; modes.len()];
        for seed in 1..=5u64 {
            let requests = trace(workload, seed);
            for step in 0..modes.len() {
                // Rotate the order so no mode always runs first.
                let m = (step + seed as usize) % modes.len();
                let o = match modes[m] {
                    "off" => replay::<Cache>(&requests, 0),
                    "scan-128" => replay::<ScanCache>(&requests, 128),
                    "scan-uncapped" => replay::<ScanCache>(&requests, 1024),
                    _ => replay::<Cache>(&requests, 1024),
                };
                writeln!(out, "{{\"experiment\":\"trace\",\"workload\":\"{workload}\",\"index\":\"{}\",\"seed\":{seed},\"requests\":{REQUESTS},\"in_flight\":{IN_FLIGHT},\"prompt_tokens\":{},\"reused_tokens\":{},\"token_hit_rate\":{:.4},\"computed_tokens\":{},\"peak_live_payload_bytes\":{},\"peak_allocated_payload_bytes\":{},\"peak_metadata_bytes\":{},\"evictions\":{},\"index_us\":{:.0},\"total_us\":{:.0}}}",
                    modes[m], o.prompt_tokens, o.reused, o.hit_rate, o.computed, o.live_payload, o.peak_payload, o.metadata, o.evictions, o.index_us, o.total_us).unwrap();
                results[m].push(o);
            }
        }
        for (mode, runs) in modes.iter().zip(&results) {
            let of = |f: fn(&Outcome) -> f64| median(runs.iter().map(f).collect());
            let (hit, low, high) = of(|o| o.hit_rate * 100.);
            let kib = |f: fn(&Outcome) -> f64| of(f).0 / 1024.;
            let per = REQUESTS as f64;
            let (index, a, b) = of(|o| o.index_us);
            let (total, c, d) = of(|o| o.total_us);
            println!(
                "| {workload} | {mode} | {hit:.1}% ({low:.1}–{high:.1}) | {:.0} | {:.0} | {:.0} | {:.1} ({:.1}–{:.1}) | {:.1} ({:.1}–{:.1}) |",
                kib(|o| o.live_payload as f64),
                kib(|o| o.peak_payload as f64),
                kib(|o| o.metadata as f64),
                index / per, a / per, b / per,
                total / per, c / per, d / per,
            );
        }
    }
}
fn main() {
    let mut out = String::new();
    println!("| Shape | Cached prefixes | Operation | Index | Median ns | Range ns | Metadata bytes/prefix |");
    println!("| --- | ---: | --- | --- | ---: | ---: | ---: |");
    for shape in ["disjoint", "shared"] {
        for count in [8, 128, 1_000, 10_000, 100_000] {
            latency::<ScanCache>("scan", shape, count, false, &mut out);
            latency::<Cache>("radix", shape, count, true, &mut out);
        }
    }
    traces(&mut out);
    if let Some(path) = std::env::args().nth(1) {
        std::fs::write(&path, out).unwrap();
        println!("\nraw rows: {path}");
    }
}
