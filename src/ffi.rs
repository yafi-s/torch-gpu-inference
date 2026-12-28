//! Trusted in-process C ABI for the Python real-model evaluator.
//!
//! What this layer checks: stale and double-released handles, null pointers,
//! misaligned pointers, and declared lengths that do not match the cache
//! configuration. What it cannot check: that a pointer really addresses the
//! declared number of elements, and that nothing else writes to a buffer during
//! the call. Those remain the caller's obligation.
//!
//! No reference derived from a caller's pointer outlives the call; tensors and
//! tokens are copied. A Rust panic is caught at the boundary, reported as
//! `PANICKED`, and drops the affected cache because its state is suspect.
//! One process-wide lock serializes every call, across all caches.
use crate::{Cache, Config, Error, Namespace, SequenceId};
use std::collections::HashMap;
use std::panic::{catch_unwind, AssertUnwindSafe};
use std::sync::{Mutex, MutexGuard, OnceLock};

const UNKNOWN_HANDLE: i32 = -1;
const BAD_BUFFER: i32 = -2;
const REJECTED: i32 = -3;
const CONFLICT: i32 = -4;
const PANICKED: i32 = -5;

struct Registry {
    next: u64,
    caches: HashMap<u64, Cache>,
}
fn registry() -> MutexGuard<'static, Registry> {
    static VALUE: OnceLock<Mutex<Registry>> = OnceLock::new();
    VALUE
        .get_or_init(|| {
            Mutex::new(Registry {
                next: 1,
                caches: HashMap::new(),
            })
        })
        .lock()
        // Panics inside a cache operation are caught while the lock is held, so
        // poisoning says nothing about the map itself.
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}
/// Run `f` on one cache. An unwind must not cross the C boundary, and a cache
/// that panicked half way through a mutation must not be used again.
fn with_cache(handle: u64, f: impl FnOnce(&mut Cache) -> Result<i64, i32>) -> Result<i64, i32> {
    let mut registry = registry();
    let cache = registry.caches.get_mut(&handle).ok_or(UNKNOWN_HANDLE)?;
    catch_unwind(AssertUnwindSafe(|| f(cache))).unwrap_or_else(|_| {
        registry.caches.remove(&handle);
        Err(PANICKED)
    })
}
fn status(result: Result<i64, i32>) -> i32 {
    result.map_or_else(|code| code, |_| 0)
}
fn sequence(result: Result<i64, i32>) -> u64 {
    result.map_or(0, |id| id as u64)
}
fn usable<T>(pointer: *const T) -> bool {
    !pointer.is_null() && pointer.is_aligned()
}

#[no_mangle]
pub extern "C" fn kw_new(
    pages: usize,
    page_tokens: usize,
    heads: usize,
    dim: usize,
    sequences: usize,
    entries: usize,
) -> u64 {
    let Ok(cache) = Cache::new(Config {
        pages,
        page_tokens,
        kv_heads: heads,
        head_dim: dim,
        max_sequences: sequences,
        cache_entries: entries,
    }) else {
        return 0;
    };
    let mut r = registry();
    let Some(next) = r.next.checked_add(1) else {
        return 0;
    };
    let id = r.next;
    r.next = next;
    r.caches.insert(id, cache);
    id
}
#[no_mangle]
pub extern "C" fn kw_drop(handle: u64) -> i32 {
    if registry().caches.remove(&handle).is_some() {
        0
    } else {
        UNKNOWN_HANDLE
    }
}
/// Returns a sequence, or 0 on any failure.
/// # Safety
/// prompt must be readable for length u32 elements (it is not read when length
/// is zero), and reused writable for one usize.
#[no_mangle]
pub unsafe extern "C" fn kw_checkout(
    handle: u64,
    tenant: u64,
    prompt: *const u32,
    length: usize,
    reused: *mut usize,
) -> u64 {
    sequence(with_cache(handle, |cache| {
        if !usable(reused)
            || length > cache.config.pages * cache.config.page_tokens
            || (length > 0 && !usable(prompt))
        {
            return Err(BAD_BUFFER);
        }
        let tokens = if length == 0 {
            &[]
        } else {
            // SAFETY: non-null and aligned (checked); length is bounded by the
            // configuration, far below isize::MAX; readable per the contract.
            unsafe { std::slice::from_raw_parts(prompt, length) }
        };
        let namespace = Namespace {
            model: "stories260K-layer".into(),
            revision: "v1".into(),
            tenant: tenant.to_string(),
        };
        let (id, n) = cache.checkout(namespace, tokens).map_err(|_| REJECTED)?;
        // SAFETY: non-null and aligned (checked); writable per the contract.
        unsafe { reused.write(n) };
        Ok(id.0 as i64)
    }))
}
/// # Safety
/// key and value must be readable for width f32 elements.
#[no_mangle]
pub unsafe extern "C" fn kw_append(
    handle: u64,
    seq: u64,
    token: u32,
    key: *const f32,
    value: *const f32,
    width: usize,
) -> i32 {
    status(with_cache(handle, |cache| {
        if !usable(key) || !usable(value) || width != cache.config.kv_heads * cache.config.head_dim
        {
            return Err(BAD_BUFFER);
        }
        // SAFETY: non-null and aligned (checked); width equals the configured
        // tensor width; readable per the contract. Shared slices may overlap.
        let (key, value) = unsafe {
            (
                std::slice::from_raw_parts(key, width),
                std::slice::from_raw_parts(value, width),
            )
        };
        cache
            .append(SequenceId(seq), token, key, value)
            .map(|()| 0)
            .map_err(|_| REJECTED)
    }))
}
/// # Safety
/// query must be readable and out writable for width f32 elements. They may be
/// the same buffer: query is not read after the result is computed.
#[no_mangle]
pub unsafe extern "C" fn kw_attention(
    handle: u64,
    seq: u64,
    query: *const f32,
    width: usize,
    out: *mut f32,
) -> i32 {
    status(with_cache(handle, |cache| {
        if !usable(query) || !usable(out) || width == 0 || width > 128 * cache.config.head_dim {
            return Err(BAD_BUFFER);
        }
        // SAFETY: non-null and aligned (checked); width is bounded by the
        // configuration; readable per the contract.
        let query = unsafe { std::slice::from_raw_parts(query, width) };
        let values = cache
            .attention(SequenceId(seq), query)
            .map_err(|_| REJECTED)?;
        // SAFETY: attention returns exactly query.len() == width elements in a
        // fresh allocation, which cannot overlap out; writable per the contract.
        unsafe { std::ptr::copy_nonoverlapping(values.as_ptr(), out, values.len()) };
        Ok(0)
    }))
}
#[no_mangle]
pub extern "C" fn kw_release(handle: u64, seq: u64) -> i32 {
    status(with_cache(handle, |cache| {
        cache
            .release(SequenceId(seq))
            .map(|()| 0)
            .map_err(|_| REJECTED)
    }))
}
/// Returns a sequence, or 0 on any failure.
#[no_mangle]
pub extern "C" fn kw_fork(handle: u64, seq: u64) -> u64 {
    sequence(with_cache(handle, |cache| {
        cache
            .fork(SequenceId(seq))
            .map(|id| id.0 as i64)
            .map_err(|_| REJECTED)
    }))
}
/// Returns the number of cached tokens, or a negative status. With adopt equal
/// to zero, differing KV for already cached tokens is a conflict; otherwise the
/// sequence switches to the cached pages.
#[no_mangle]
pub extern "C" fn kw_publish(handle: u64, seq: u64, adopt: i32) -> i64 {
    with_cache(handle, |cache| {
        cache
            .publish(SequenceId(seq), adopt != 0)
            .map(|n| n as i64)
            .map_err(|error| match error {
                Error::ConflictingPrefix => CONFLICT,
                _ => REJECTED,
            })
    })
    .unwrap_or_else(i64::from)
}
#[no_mangle]
pub extern "C" fn kw_clear(handle: u64) -> i32 {
    status(with_cache(handle, |cache| {
        cache.clear_prefixes();
        Ok(0)
    }))
}
/// # Safety
/// out must be writable for length u64 elements.
#[no_mangle]
pub unsafe extern "C" fn kw_stats(handle: u64, out: *mut u64, length: usize) -> i32 {
    status(with_cache(handle, |cache| {
        if !usable(out) || length != 8 {
            return Err(BAD_BUFFER);
        }
        cache.check_invariants().map_err(|_| REJECTED)?;
        let s = cache.stats();
        let fields = [
            s.allocated_payload_bytes as u64,
            s.allocated_pages as u64,
            s.sequences as u64,
            s.cached_prefixes as u64,
            s.prefix_hits,
            s.reused_tokens,
            s.cow_copies,
            s.evictions,
        ];
        // SAFETY: non-null and aligned (checked); length == 8 == fields.len();
        // writable per the contract.
        unsafe { std::ptr::copy_nonoverlapping(fields.as_ptr(), out, fields.len()) };
        Ok(0)
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn stale_handles_and_null_buffers_fail_closed() {
        let h = kw_new(2, 4, 1, 2, 2, 1);
        assert_ne!(h, 0);
        assert_eq!(
            unsafe { kw_checkout(h, 0, std::ptr::null(), 1, std::ptr::null_mut()) },
            0
        );
        assert_eq!(
            unsafe { kw_append(h, 1, 0, std::ptr::null(), std::ptr::null(), 2) },
            -2
        );
        assert_eq!(kw_drop(h), 0);
        assert_eq!(kw_drop(h), -1);
        assert_eq!(kw_release(h, 1), -1);
    }
    fn cache_with_sequence(width: usize) -> (u64, u64) {
        let h = kw_new(2, 2, 1, width, 2, 2);
        let mut reused = 0;
        let s = unsafe { kw_checkout(h, 0, std::ptr::null(), 0, &mut reused) };
        assert!(h != 0 && s != 0);
        (h, s)
    }
    #[test]
    fn misaligned_buffers_are_rejected() {
        let (h, s) = cache_with_sequence(2);
        let mut raw = [0u64; 4];
        let odd = unsafe { raw.as_mut_ptr().cast::<u8>().add(1) };
        let good = [1f32; 2];
        let mut n = 0;
        unsafe {
            assert_eq!(kw_append(h, s, 1, odd.cast(), good.as_ptr(), 2), -2);
            assert_eq!(kw_append(h, s, 1, good.as_ptr(), odd.cast(), 2), -2);
            assert_eq!(kw_append(h, s, 1, good.as_ptr(), good.as_ptr(), 2), 0);
            assert_eq!(
                kw_attention(h, s, odd.cast(), 2, [0f32; 2].as_mut_ptr()),
                -2
            );
            assert_eq!(kw_attention(h, s, good.as_ptr(), 2, odd.cast()), -2);
            assert_eq!(kw_checkout(h, 0, odd.cast(), 1, &mut n), 0);
            assert_eq!(kw_checkout(h, 0, std::ptr::null(), 0, odd.cast()), 0);
            assert_eq!(kw_stats(h, odd.cast(), 8), -2);
        }
        assert_eq!(kw_drop(h), 0);
    }
    #[test]
    fn wrong_lengths_are_rejected_before_any_read() {
        let (h, s) = cache_with_sequence(2);
        // One readable element behind each pointer: Miri fails the test if a
        // rejected length is ever dereferenced.
        let (one, mut n) = ([1f32; 1], 0);
        let mut out = [0f32; 1];
        unsafe {
            for width in [0, 1, 3, usize::MAX] {
                assert_eq!(kw_append(h, s, 1, one.as_ptr(), one.as_ptr(), width), -2);
            }
            for width in [0, 257, usize::MAX] {
                assert_eq!(
                    kw_attention(h, s, one.as_ptr(), width, out.as_mut_ptr()),
                    -2
                );
            }
            for length in [5, usize::MAX] {
                assert_eq!(kw_checkout(h, 0, [1u32].as_ptr(), length, &mut n), 0);
            }
            assert_eq!(kw_stats(h, [0u64; 1].as_mut_ptr(), 1), -2);
        }
        assert_eq!(kw_drop(h), 0);
    }
    #[test]
    fn attention_may_write_over_its_query() {
        let (h, s) = cache_with_sequence(2);
        let (k, v) = ([1f32, 2.], [3f32, 4.]);
        unsafe {
            // Key and value overlapping each other is also fine: both are read.
            assert_eq!(kw_append(h, s, 1, k.as_ptr(), v.as_ptr(), 2), 0);
            assert_eq!(kw_append(h, s, 1, v.as_ptr(), v.as_ptr(), 2), 0);
            let mut separate = [0f32; 2];
            let mut inplace = [0.5f32, 1.];
            assert_eq!(
                kw_attention(h, s, inplace.as_ptr(), 2, separate.as_mut_ptr()),
                0
            );
            let p = inplace.as_mut_ptr();
            assert_eq!(kw_attention(h, s, p, 2, p), 0);
            assert_eq!(inplace, separate);
        }
        assert_eq!(kw_drop(h), 0);
    }
    #[test]
    fn caller_buffers_are_not_retained() {
        let (h, s) = cache_with_sequence(2);
        let mut n = 0;
        unsafe {
            for t in 0..2 {
                let k = Box::new([t as f32; 2]);
                assert_eq!(kw_append(h, s, t, k.as_ptr(), k.as_ptr(), 2), 0);
            }
            assert_eq!(kw_publish(h, s, 0), 2);
            assert_eq!(kw_release(h, s), 0);
            let prompt = vec![0u32, 1, 9];
            let again = kw_checkout(h, 0, prompt.as_ptr(), 3, &mut n);
            drop(prompt);
            assert!(again != 0 && n == 2);
            let mut out = [0f32; 2];
            assert_eq!(
                kw_attention(h, again, [0f32; 2].as_ptr(), 2, out.as_mut_ptr()),
                0
            );
            assert_eq!(out, [0.5; 2]);
            // Same tokens, other tenant.
            assert_ne!(kw_checkout(h, 1, [0u32, 1].as_ptr(), 2, &mut n), 0);
            assert_eq!(n, 0);
        }
        assert_eq!(kw_drop(h), 0);
    }
    #[test]
    fn a_panic_is_contained_to_its_own_cache() {
        let (broken, s) = cache_with_sequence(2);
        let (healthy, t) = cache_with_sequence(2);
        assert_eq!(with_cache(broken, |_| panic!("injected")), Err(PANICKED));
        assert_eq!(kw_release(broken, s), -1);
        assert_eq!(kw_release(healthy, t), 0);
        assert_eq!(kw_drop(healthy), 0);
    }
}
