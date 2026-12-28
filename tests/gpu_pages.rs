use kv_weave::gpu_pages::{PagePool, State};
use kv_weave::Error;

#[test]
fn exact_hit_leaves_a_final_token_and_reserves_growth() {
    let mut pool = PagePool::new(6, 2, true).unwrap();
    let prompt = [1, 2, 3, 4];
    let a = pool.reserve("A", &prompt, 6).unwrap().unwrap();
    assert_eq!(a.pages.len(), 3);
    assert_eq!(pool.probe("A", &prompt, 4).unwrap().reused, 0);
    pool.publish(a.id).unwrap();
    assert_eq!(pool.probe("A", &prompt, 4).unwrap().reused, 2);
    assert_eq!(pool.probe("a", &prompt, 4).unwrap().reused, 0);

    let longer = [1, 2, 3, 4, 5];
    let check = pool.probe("A", &longer, 10).unwrap();
    assert_eq!((check.reused, check.extra, check.fits), (4, 3, true));
    let b = pool.reserve("A", &longer, 10).unwrap().unwrap();
    assert_eq!(b.pages[..2], a.pages[..2]);
    assert!(!b.pages.contains(&a.pages[2]));
    assert_eq!(pool.stats().busy, 6);
    assert_eq!(pool.snapshot()[a.pages[0]], State::Shared);
    pool.publish(b.id).unwrap();
    assert_eq!(pool.stats().cached, 2); // no partial block or generated token
    pool.release(a.id).unwrap();
    assert_eq!(pool.snapshot()[a.pages[1]], State::Active);
    pool.release(b.id).unwrap();
    assert_eq!(pool.stats().idle, 2);
    assert_eq!(pool.probe("A", &longer, 10).unwrap().extra, 5);
    assert_eq!(pool.stats().hits, 1);
    assert_eq!(pool.stats().reused, 4);
}

#[test]
fn growth_spans_publication_and_keeps_shared_prefix_pinned() {
    let mut pool = PagePool::new(8, 2, true).unwrap();
    let seed = pool.reserve("t", &[1, 2], 2).unwrap().unwrap();
    pool.publish(seed.id).unwrap();
    let mut live = pool.reserve("t", &[1, 2, 3, 4, 5], 5).unwrap().unwrap();
    assert_eq!(live.reused, 2);
    assert_eq!(live.pages[0], seed.pages[0]);
    live.pages.extend(pool.extend(live.id, 2).unwrap().unwrap());
    pool.publish(live.id).unwrap();
    live.pages.extend(pool.extend(live.id, 1).unwrap().unwrap());
    pool.publish(live.id).unwrap();
    assert_eq!(pool.stats().cached, 2);
    assert_eq!(pool.stats().busy, 6);
    for &p in &live.pages[2..] {
        assert_eq!(pool.snapshot()[p], State::Private);
    }
    pool.release(seed.id).unwrap();
    let hit = pool
        .reserve("t", &[1, 2, 3, 4, 5, 6, 7], 7)
        .unwrap()
        .unwrap();
    assert_eq!(hit.reused, 4);
    assert_eq!(hit.pages[..2], live.pages[..2]);
    assert!(hit.pages[2..].iter().all(|p| !live.pages.contains(p)));
    pool.release(live.id).unwrap();
    assert_eq!(pool.stats().busy, 4);
    pool.release(hit.id).unwrap();
    assert_eq!(pool.stats().idle, 2);
    assert_eq!(pool.stats().free, 6);
}

#[test]
fn growth_refusal_preserves_free_order_and_lru() {
    let mut pool = PagePool::new(6, 1, true).unwrap();
    for tokens in [&[10, 11][..], &[20]] {
        let lease = pool.reserve("t", tokens, tokens.len()).unwrap().unwrap();
        pool.publish(lease.id).unwrap();
        pool.release(lease.id).unwrap();
    }
    let live = pool.reserve("t", &[40], 1).unwrap().unwrap();
    let before = (pool.stats(), pool.snapshot());
    assert_eq!(pool.extend(live.id, 0).unwrap(), Some(vec![]));
    assert_eq!(pool.extend(live.id, 6).unwrap(), None);
    assert_eq!(pool.extend(live.id, usize::MAX).unwrap(), None);
    assert_eq!(before, (pool.stats(), pool.snapshot()));
    // Free slots come first, then the oldest path from leaf to root.
    assert_eq!(pool.extend(live.id, 4).unwrap(), Some(vec![4, 5, 1, 0]));
    assert_eq!(pool.stats().evictions, 2);
    assert_eq!(pool.probe("t", &[20, 99], 2).unwrap().reused, 1);
    let next = pool.reserve("t", &[8], 1).unwrap().unwrap();
    assert_eq!(next.id, live.id + 1);
    assert_eq!(next.pages, [2]);
    pool.release(live.id).unwrap();
    assert_eq!(pool.extend(live.id, 0), Err(Error::UnknownSequence));
    assert_eq!(pool.extend(live.id, 1), Err(Error::UnknownSequence));
    pool.release(next.id).unwrap();
    assert_eq!(pool.stats().free, 6);
}

#[test]
fn failed_reservation_and_probes_leave_lru_and_counters_untouched() {
    let mut pool = PagePool::new(4, 1, true).unwrap();
    for token in [10, 20, 30] {
        let l = pool.reserve("t", &[token], 1).unwrap().unwrap();
        pool.publish(l.id).unwrap();
        pool.release(l.id).unwrap();
    }
    let live = pool.reserve("t", &[40], 1).unwrap().unwrap();
    let before = (pool.stats(), pool.snapshot());
    assert!(!pool.probe("t", &[10, 99], 4).unwrap().fits);
    assert!(pool.reserve("t", &[10, 99], 4).unwrap().is_none());
    assert!(pool.clear().is_err());
    assert_eq!(before, (pool.stats(), pool.snapshot()));
    let x = pool.reserve("t", &[50], 1).unwrap().unwrap();
    assert_eq!(pool.probe("t", &[10, 99], 2).unwrap().reused, 0);
    assert_eq!(pool.probe("t", &[20, 99], 2).unwrap().reused, 1);
    assert_eq!(pool.stats().evictions, 1);
    assert_ne!(live.pages, x.pages);
}

#[test]
fn late_duplicate_keeps_private_ids_even_after_first_publisher_releases() {
    let mut pool = PagePool::new(8, 1, true).unwrap();
    let a = pool.reserve("t", &[1, 2], 2).unwrap().unwrap();
    let mut b = pool.reserve("t", &[1, 2, 3], 3).unwrap().unwrap();
    b.pages.extend(pool.extend(b.id, 1).unwrap().unwrap());
    pool.publish(a.id).unwrap();
    pool.release(a.id).unwrap();
    pool.publish(b.id).unwrap();
    b.pages.extend(pool.extend(b.id, 1).unwrap().unwrap());
    pool.publish(b.id).unwrap();
    assert_eq!(pool.stats().cached, 2);
    for &p in &b.pages {
        assert_eq!(pool.snapshot()[p], State::Private);
    }
    let c = pool.reserve("t", &[1, 2, 3], 3).unwrap().unwrap();
    assert_eq!(c.pages[..2], a.pages);
    assert!(c.pages.iter().all(|p| !b.pages.contains(p)));
    pool.release(c.id).unwrap();
    pool.release(b.id).unwrap();
    assert_eq!(pool.stats().free, 6);
    assert_eq!(pool.stats().idle, 2);
}

#[test]
fn evicted_winner_or_cancelled_duplicate_does_not_block_late_publisher() {
    for publish in [false, true] {
        let mut pool = PagePool::new(5, 1, true).unwrap();
        let a = pool.reserve("t", &[1, 2], 2).unwrap().unwrap();
        let b = pool.reserve("t", &[1, 2], 2).unwrap().unwrap();
        if publish {
            pool.publish(a.id).unwrap();
        }
        pool.release(a.id).unwrap();
        let pressure = pool.reserve("cold", &[9], 3).unwrap().unwrap();
        assert_eq!(pool.stats().cached, 0);
        pool.publish(b.id).unwrap();
        pool.release(pressure.id).unwrap();
        let c = pool.reserve("t", &[1, 2, 3], 3).unwrap().unwrap();
        assert_eq!(c.pages[..2], b.pages);
        assert_eq!(pool.stats().busy, 3);
        assert_eq!(pool.stats().evictions, if publish { 2 } else { 0 });
    }
}

#[test]
fn stale_ids_errors_and_disabled_cache() {
    assert!(PagePool::new(0, 1, true).is_err());
    let mut pool = PagePool::new(2, 1, false).unwrap();
    assert_eq!(pool.probe("", &[7], 1), Err(Error::InvalidNamespace));
    assert_eq!(pool.probe("x", &[], 1), Err(Error::InvalidShape));
    assert_eq!(pool.probe("x", &[7], 0), Err(Error::InvalidShape));
    assert!(pool.reserve("x", &[7], usize::MAX).unwrap().is_none());
    let a = pool.reserve("x", &[7, 8], 2).unwrap().unwrap();
    pool.publish(a.id).unwrap();
    pool.release(a.id).unwrap();
    let b = pool.reserve("x", &[7, 8], 2).unwrap().unwrap();
    assert_eq!(b.reused, 0);
    assert_eq!(pool.publish(a.id), Err(Error::UnknownSequence));
    assert_eq!(pool.release(a.id), Err(Error::UnknownSequence));
    assert_eq!(pool.stats().cached, 0);
    assert_eq!(pool.stats().busy, 2);
}

#[test]
fn repeated_idle_churn_under_a_pinned_prefix() {
    let mut pool = PagePool::new(8, 2, true).unwrap();
    let anchor = pool.reserve("anchor", &[4, 5, 6, 7], 5).unwrap().unwrap();
    pool.publish(anchor.id).unwrap();
    for i in 0..5000 {
        let tenant = format!("tenant-{i}");
        let cold = pool
            .reserve(&tenant, &[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], 10)
            .unwrap()
            .unwrap();
        assert!(cold.pages.iter().all(|p| !anchor.pages.contains(p)));
        pool.publish(cold.id).unwrap();
        pool.release(cold.id).unwrap();
        assert_eq!(pool.stats().busy, 3);
        assert_eq!(pool.stats().idle, 5);
        assert_eq!(pool.probe("anchor", &[4, 5, 6, 7, 8], 6).unwrap().reused, 4);
    }
    assert_eq!(pool.stats().evictions, 4999 * 5);
    pool.release(anchor.id).unwrap();
    pool.clear().unwrap();
    assert_eq!(pool.snapshot(), vec![State::Free; 8]);
}
