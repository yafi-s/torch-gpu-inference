"""Differential tests against a full-prefix scan with no radix or refcounts."""

import random
import unittest
from collections import Counter
from dataclasses import dataclass

from torch_gpu.pages import Lease, PagePool


@dataclass
class Request:
    lease: Lease
    keys: list
    published: bool = False


class Scan:
    def __init__(self, pages, size, sharing):
        self.pages = pages
        self.size = size
        self.sharing = sharing
        self.entries = {}  # (tenant, full prompt prefix) -> (page, last access)
        self.live = {}
        self.clock = self.evictions = self.hits = self.reused = 0

    def counts(self):
        return Counter(p for request in self.live.values() for p in request.lease.pages)

    def states(self):
        owners = self.counts()
        cached = {page for page, _ in self.entries.values()}
        states = []
        for p in range(self.pages):
            if owners[p] > 1:
                states.append("shared")
            elif owners[p]:
                states.append("active" if p in cached else "private")
            else:
                states.append("cached" if p in cached else "free")
        return states

    def stats(self):
        states = self.states()
        return dict(
            pages=self.pages,
            busy=len(self.counts()),
            idle=states.count("cached"),
            free=states.count("free"),
            active=len(self.live),
            cached=len(self.entries),
            evictions=self.evictions,
            hits=self.hits,
            reused=self.reused,
        )

    def touch(self, keys):
        self.clock += 1
        for key in keys:
            self.entries[key] = (self.entries[key][0], self.clock)

    def admit(self, case, pool, tenant, prompt, total):
        keys = (
            [(tenant, tuple(prompt[:n])) for n in range(self.size, len(prompt) + 1, self.size)]
            if self.sharing
            else []
        )
        match = [k for k in keys if k in self.entries and len(k[1]) < len(prompt)]
        hit = [self.entries[k][0] for k in match]
        reused = len(hit) * self.size
        count = (total + self.size - 1) // self.size
        private = count - len(hit)
        pinned = set(self.counts()).union(hit)
        fits = len(pinned) + private <= self.pages
        probe = dict(reused=reused, extra=len(pinned) + private - len(self.counts()), fits=fits)
        case.assertEqual(pool.probe(tenant, prompt, total), probe)
        case.assertEqual(pool.stats(), self.stats())
        lease = pool.reserve(tenant, prompt, total)
        if not fits:
            case.assertIsNone(lease)
            return
        case.assertIsNotNone(lease)
        case.assertNotIn(lease.id, self.live)
        case.assertEqual(lease.reused, reused)
        case.assertEqual(lease.pages[: len(hit)], hit)
        case.assertEqual(len(lease.pages), count)
        case.assertEqual(len(set(lease.pages)), count)
        case.assertTrue(all(0 <= p < self.pages for p in lease.pages))
        if hit:
            self.touch(match)
            self.hits += 1
            self.reused += reused
        self.check_private(case, pinned, private, lease.pages[len(hit) :])
        self.live[lease.id] = Request(lease, keys)

    def extend(self, case, pool, request, count):
        lease = request.lease
        table = lease.pages
        before = table.copy()
        pinned = set(self.counts())
        fits = len(pinned) + count <= self.pages
        case.assertIs(pool.extend(lease, count), fits)
        case.assertIs(lease.pages, table)
        case.assertEqual(table[: len(before)], before)
        if fits:
            self.check_private(case, pinned, count, table[len(before) :])
        else:
            case.assertEqual(table, before)

    def check_private(self, case, pinned, private, added):
        case.assertEqual(len(added), private)
        case.assertEqual(len(set(added)), private)
        case.assertTrue(all(0 <= p < self.pages for p in added))
        # Discard cold leaves only while the union of all physical claims
        # exceeds capacity. Free-page order among interchangeable IDs is arbitrary.
        while len(pinned.union(p for p, _ in self.entries.values())) + private > self.pages:
            parents = {(t, s[: -self.size]) for t, s in self.entries}
            candidates = [
                (tick, key)
                for key, (p, tick) in self.entries.items()
                if p not in pinned and key not in parents
            ]
            _, victim = min(candidates)
            del self.entries[victim]
            self.evictions += 1
        occupied = pinned.union(p for p, _ in self.entries.values())
        case.assertTrue(occupied.isdisjoint(added))

    def publish(self, pool, request):
        pool.publish(request.lease)
        if request.published:
            return
        request.published = True
        before = request.lease.reused // self.size
        new_keys = request.keys[before:]
        if new_keys and not any(key in self.entries for key in new_keys):
            for i, key in enumerate(new_keys, before):
                self.entries[key] = (request.lease.pages[i], 0)
            self.touch(request.keys)


class RandomTrace(unittest.TestCase):
    def test_randomized_ownership_and_lru(self):
        for seed, (pages, size, sharing) in enumerate(
            [
                (1, 1, True),
                (7, 1, True),
                (12, 2, True),
                (17, 3, True),
                (9, 5, True),
                (15, 2, False),
            ]
        ):
            rng = random.Random(0xD00D + seed)
            scan = Scan(pages, size, sharing)
            with PagePool(pages, size, sharing) as pool:
                for step in range(4_000):
                    action = rng.random()
                    if scan.live and action < 0.32:
                        request = rng.choice(list(scan.live.values()))
                        del scan.live[request.lease.id]
                        pool.release(request.lease)
                    elif scan.live and action < 0.54:
                        scan.publish(pool, rng.choice(list(scan.live.values())))
                    elif scan.live and action < 0.66:
                        request = rng.choice(list(scan.live.values()))
                        scan.extend(self, pool, request, rng.randrange(5))
                    elif not scan.live and action < 0.04:
                        pool.clear()
                        scan.entries.clear()
                    else:
                        tenant = rng.choice(["A", "A", "A", "A\0B", "β"])
                        base = rng.choice([[1, 2, 3, 4], [1, 2, 3, 5], [1], [9, 1, 8]])
                        prompt = (base * size)[: rng.randint(1, size * 5)]
                        prompt += [rng.randrange(3) for _ in range(rng.randrange(size + 1))]
                        total = len(prompt) + rng.randrange(2 * size)
                        scan.admit(self, pool, tenant, prompt, total)
                    self.assertEqual(pool.stats(), scan.stats(), (seed, step))
                    self.assertEqual(pool.snapshot(), scan.states(), (seed, step))
                for request in scan.live.values():
                    pool.release(request.lease)
                pool.clear()
                self.assertEqual(pool.snapshot(), ["free"] * pages)
                if sharing and pages > 1:
                    self.assertGreater(scan.hits, 0)
                    self.assertGreater(scan.evictions, 0)


if __name__ == "__main__":
    unittest.main()
