"""CPU-only ABI and lifecycle checks for the GPU arena's page tables."""

import gc
import unittest
import weakref

from torch_gpu.pages import Lease, PagePool


class Pages(unittest.TestCase):
    def test_tenant_keys_are_exact_utf8_including_embedded_zero(self):
        with PagePool(4, 2) as pool:
            tenant = "客户\0blue"
            prompt = [0, (1 << 32) - 1, 9]
            lease = pool.reserve(tenant, prompt, 5)
            pool.publish(lease)
            pool.release(lease)
            self.assertEqual(pool.probe(tenant, prompt, 5)["reused"], 2)
            for other in ["客户", "客户\0red", "客户\0Blue"]:
                self.assertEqual(pool.probe(other, prompt, 5)["reused"], 0)
            self.assertEqual(pool.probe(tenant, [0, 0, 9], 5)["reused"], 0)

    def test_input_validation_and_oversized_probe(self):
        for pages, size in [(0, 1), (10, -1), (2**64, 1), (1, 1025)]:
            with self.assertRaises(ValueError):
                PagePool(pages, size)
        with PagePool(2, 2) as pool:
            lease = pool.reserve("t", [5, 6, 7, 8], 4)
            pool.publish(lease)
            before = pool.stats()
            for name, prompt, total in [
                ("", [1], 1),
                ("é" * 129, [1], 1),
                ("t", [], 1),
                ("t", [1], 0),
                ("t", [1], 2**64),
                ("t", [-1], 1),
                ("t", [1 << 32], 1),
                ("t", [1] * 10 + [-1], 11),
            ]:
                with self.assertRaises(ValueError):
                    pool.reserve(name, prompt, total)
            with self.assertRaises(TypeError):
                pool.probe("t", [1.3], 1)
            prompt = [5, 6, 7, 8] + [9] * 200
            self.assertEqual(pool.probe("t", prompt, 204), dict(reused=4, extra=100, fits=False))
            self.assertIsNone(pool.reserve("t", prompt, 204))
            self.assertEqual(pool.stats(), before)
            with self.assertRaises(RuntimeError):
                pool.clear()

    def test_lease_identity_and_teardown(self):
        with PagePool(2, 1) as a, PagePool(2, 1) as b:
            x = a.reserve("t", [5], 1)
            y = b.reserve("t", [5], 1)
            self.assertEqual(x.id, y.id)
            for invalid in [x, Lease(y.id, y.pages, y.reused)]:
                with self.assertRaises(ValueError):
                    b.release(invalid)
                with self.assertRaises(ValueError):
                    b.publish(invalid)
                with self.assertRaises(ValueError):
                    b.extend(invalid, 0)
            b.release(y)
            with self.assertRaises(ValueError):
                b.release(y)
            with self.assertRaises(ValueError):
                b.extend(y, 1)
            a.close()
            a.close()
            with self.assertRaises(RuntimeError):
                a.stats()
            with self.assertRaises(ValueError):
                a.publish(x)
            with self.assertRaises(ValueError):
                a.extend(x, 0)

    def test_extend_in_place_before_and_after_publication(self):
        with PagePool(6, 2) as pool:
            seed = pool.reserve("t", [1, 2], 2)
            pool.publish(seed)
            live = pool.reserve("t", [1, 2, 3, 4, 5], 5)
            table = live.pages
            prefix = table.copy()
            self.assertTrue(pool.extend(live, 2))
            self.assertIs(live.pages, table)
            self.assertEqual(table[:3], prefix)
            self.assertEqual(len(table), 5)
            pool.publish(live)
            before = (pool.stats(), pool.snapshot(), table.copy())
            self.assertIs(pool.extend(live, 2), False)
            self.assertIs(pool.extend(live, 0), True)
            self.assertEqual((pool.stats(), pool.snapshot(), table), before)
            self.assertTrue(pool.extend(live, 1))
            pool.publish(live)
            self.assertIs(live.pages, table)
            self.assertEqual(table[:5], before[2])
            self.assertEqual(len(set(table)), 6)
            self.assertEqual(live.reused, 2)
            self.assertEqual(pool.stats()["hits"], 1)
            self.assertEqual(pool.stats()["cached"], 2)
            self.assertEqual(
                [pool.snapshot()[p] for p in table],
                ["shared", "active"] + ["private"] * 4,
            )
            pool.release(live)
            pool.release(seed)
            self.assertEqual(pool.stats()["free"], 4)

    def test_extension_count_validation(self):
        with PagePool(3, 1, sharing=False) as pool:
            lease = pool.reserve("t", [1], 1)
            before = (pool.stats(), pool.snapshot(), lease.pages.copy())
            for invalid in (-1, 2**64):
                with self.assertRaises(ValueError):
                    pool.extend(lease, invalid)
            for invalid in (True, False, 1.0):
                with self.assertRaises(TypeError):
                    pool.extend(lease, invalid)
            self.assertFalse(pool.extend(lease, 2**32 - 1))
            self.assertEqual((pool.stats(), pool.snapshot(), lease.pages), before)
            self.assertTrue(pool.extend(lease, 2))
            pool.release(lease)
            self.assertEqual(pool.stats()["free"], 3)

    def test_prompt_and_released_lease_lifetimes(self):
        class Prompt(list):
            pass

        with PagePool(8, 2) as pool:
            prompt = Prompt([7, 8, 9, 10])
            original = weakref.ref(prompt)
            lease = pool.reserve("t", prompt, 6)
            outstanding = weakref.ref(lease)
            prompt.clear()
            del prompt
            gc.collect()
            self.assertIsNone(original())
            self.assertEqual(pool.probe("t", [7, 8, 9, 10, 11], 5)["reused"], 0)
            pool.publish(lease)
            pool.release(lease)
            del lease
            gc.collect()
            self.assertIsNone(outstanding())
            self.assertEqual(pool.probe("t", [7, 8, 9, 10, 11], 5)["reused"], 4)
            pool.clear()
            self.assertEqual(pool.stats()["free"], 8)


if __name__ == "__main__":
    unittest.main()
