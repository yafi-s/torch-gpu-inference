"""Real checkpoint tests are opt-in. Never fetch data, credentials or model code."""

import os
import random

import pytest
import torch

from torch_gpu.engine import Engine
from torch_gpu.model import Model
from torch_gpu.runner import Runner


@pytest.fixture(scope="module")
def small():
    folder = os.environ.get("TORCH_GPU_SMALL_DIR")
    if not folder or not torch.cuda.is_available():
        pytest.skip("set TORCH_GPU_SMALL_DIR for real 0.5B checkpoint verification")
    with torch.inference_mode():
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        yield Model(folder, 1024)


@pytest.mark.parametrize("dtype", ["fp16", "int8", "int4"])
@torch.inference_mode()
def test_graph_replay_can_change_rows_lengths_and_slots(small, dtype):
    r = Runner(small, pages=64, dtype=dtype, max_batch=8)
    rng = random.Random(6782)
    for turn in range(5):
        n = [3, 4, 3, 1, 4][turn]
        all_pages = rng.sample(range(64), n * 12)
        tables = [all_pages[i * 12 : (i + 1) * 12] for i in range(n)]
        positions = [rng.randrange(4, 125) for _ in range(n)]
        ids = [rng.randrange(80, 356) for _ in range(n)]
        for i in range(n):
            r.prefill([i + 91] * positions[i], 0, tables[i])
        r.graphs = False
        if n == 3:
            # Use the same four-row matmul shape as capture. The spare row
            # writes an unrelated page in eager mode and is masked in replay.
            spare = next(p for p in range(64) if p not in all_pages)
            expected = r.decode(ids + [0], positions + [0], tables + [[spare]])[:n].clone()
        else:
            expected = r.decode(ids, positions, tables).clone()
        r.graphs = True
        actual = r.decode(ids, positions, tables)
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)
        assert torch.isfinite(actual).all()
    assert r.graph_replays == 5 and len(r.captures) == 2


@pytest.mark.parametrize("dtype", ["fp16", "int8", "int4"])
@torch.inference_mode()
def test_batched_ragged_suffix_cannot_read_another_tenant(small, dtype):
    r = Runner(small, pages=32, dtype=dtype, max_batch=4)
    # Equal live table widths are *not* required.
    prompts = [[712 + i] * n for i, n in enumerate([69, 96, 129])]
    tables = [list(range(i * 10, (i + 1) * 10)) for i in range(3)]
    suffixes = []
    for tokens, pages, n in zip(prompts, tables, [32, 64, 0]):
        if n:
            r.prefill(tokens[:n], 0, pages)
        suffixes.append((tokens[n:], n, pages))
    first = r.prefill_group(suffixes).clone()
    changed = [(s[0].copy(), s[1], s[2]) for s in suffixes]
    changed[1][0][:] = [15] * len(changed[1][0])
    second = r.prefill_group(changed)
    assert torch.equal(first[[0, 2]], second[[0, 2]])
    assert not torch.equal(first[1], second[1])
    assert torch.isfinite(first).all() and torch.isfinite(second).all()


@torch.inference_mode()
def test_real_cache_replay_total_payload_bytes(small):
    runner = Runner(small, pages=32, dtype="int8", max_batch=4)
    e = Engine(runner, pack_prompts=True, chunk=128, host_mib=16, host_mode="always")
    try:
        a = small.codec.chat([{"role": "user", "content": "Count the available tools. " * 65}])
        assert 256 < len(a) < 480
        first = e.submit(a, 8, ignore_eos=True)
        e.run()
        # Evict every cold page under a disjoint tenant, leaving the archive.
        other = e.submit([95] * 492, 8, tenant="reader", ignore_eos=True)
        e.run()
        assert other.reused == 0
        assert e.pool.probe("local", a, len(a) + 7)["reused"] <= 16
        back = e.submit(a, 8, ignore_eos=True)
        e.run()
        assert back.restored > 0 and back.reused == (len(a) - 1) // 16 * 16
        assert back.output == first.output
        e.clear()
        assert e.pool.stats()["cached"] == 0
        assert e.archive.stats()["cached_pages"] == 0
    finally:
        e.close()
