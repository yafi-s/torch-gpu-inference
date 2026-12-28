"""Archive eviction, rollback, transport, and physical-page permutation."""

import random
from types import SimpleNamespace

import pytest
import torch

from torch_gpu.archive import Archive, PageTransfer
from torch_gpu.attention import PagedKV


class Memory:
    def __init__(self, cap=7):
        self.capacity = cap
        self.page_bytes = 100
        self.mapped_bytes = cap * self.page_bytes
        self.gpu = {}
        self.host = {}
        self.fail = False

    def move(self, gpu, cpu, *, recall):
        for g, c in zip(gpu, cpu):
            if recall:
                self.gpu[g] = self.host[c]
            else:
                self.host[c] = self.gpu[g]
            if self.fail:
                raise RuntimeError("copy interrupted")
        return 0.1


def test_host_membership_is_exact_and_refuses_cross_tenant():
    io = Memory()
    arch = Archive(io, 16, minimum=16, mode="always")
    lease = SimpleNamespace(reused=0, pages=[2, 4, 0, 7, 6])
    prefix = list(range(64))
    io.gpu = {2: 1, 4: 2, 0: 3, 7: 4}
    arch.save("a", prefix, lease, 0.2)
    assert arch.recall("b", prefix + [90], lease, 0.2) == 0
    assert arch.recall("a", [113] + prefix[1:], lease, 0.2) == 0
    io.gpu.clear()
    read = SimpleNamespace(reused=16, pages=[0, 3, 9, 10, 15])
    assert arch.recall("a", prefix, read, 0.2) == 32
    assert io.gpu == {3: 2, 9: 3}  # private suffix only, last token recomputed
    assert arch.recall("a", prefix + [20], read, 0.2) == 48
    assert io.gpu == {3: 2, 9: 3, 10: 4}
    arch.clear()
    assert arch.recall("a", prefix + [20], read, 0.2) == 0
    arch.close()


def test_interrupted_backup_does_not_publish():
    io = Memory()
    arch = Archive(io, 16, mode="always")
    lease = SimpleNamespace(reused=0, pages=[0, 1, 2, 3])
    io.gpu = {0: 0, 1: 1, 2: 2, 3: 3}
    io.fail = True
    with pytest.raises(RuntimeError):
        arch.save("x", list(range(64)), lease, 0.2)
    assert arch.stats()["cached_pages"] == 0
    assert arch.pool.stats()["busy"] == 0
    assert arch.recall("x", list(range(65)), lease, 0.2) == 0
    arch.close()


def test_adaptive_admission_avoids_first_touches_and_negative_value_reads():
    io = Memory()
    arch = Archive(io, 16)
    io.gpu = {i: i + 1 for i in range(4)}
    lease = SimpleNamespace(reused=0, pages=list(io.gpu))
    arch.save("a", [0] * 64, lease, 0.2)
    assert not io.host
    arch.save("a", [0] * 64, lease, 0.2)
    assert len(io.host) == 4
    assert arch.recall("a", [0] * 65, lease, 0.00001) == 0
    assert arch.recall("a", [0] * 65, lease, 0.2) == 64
    assert arch.stats()["cost_bypasses"] == 1
    arch.close()


def test_evictions_keep_paths_consistent():
    rand = random.Random(908)
    io = Memory(13)
    arch = Archive(io, 4, minimum=4, mode="always")
    for _ in range(1000):
        tenant = rand.choice("xy")
        n = rand.randrange(1, 19)
        seq = [0, 0, 0, 0] + [rand.randrange(2) for i in range(n * 4 - 4)]
        lease = SimpleNamespace(reused=0, pages=rand.sample(range(30), n))
        expect = {g: (tenant, tuple(seq[: (i + 1) * 4])) for i, g in enumerate(lease.pages)}
        io.gpu = {}
        hit = arch.recall(tenant, seq + [1], lease, 0.5)
        assert 0 <= hit <= min(48, len(seq))
        assert io.gpu == {g: expect[g] for g in lease.pages[: hit // 4]}
        io.gpu = expect
        arch.save(tenant, seq, lease, 0.5)
        assert arch.stats()["cached_pages"] <= 12
    assert arch.stats()["evictions"] > 5
    arch.close()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("format", ["fp16", "int8", "int4"])
@pytest.mark.parametrize("page_size,dim", [(16, 128), (32, 64)])
def test_mapped_roundtrip_bit_exact(format, page_size, dim):
    kv = PagedKV(3, 7, page_size, 2, dim, format)
    transfer = PageTransfer(kv, 1)
    gpu = [3, 0, 2, 6]
    cpu = [2, 1, 0, 5]
    dest = [5, 4, 1, 3]
    arrays = [x for x in (kv.k, kv.v, kv.k_scale, kv.v_scale) if x is not None]
    for x in arrays:
        x.view(torch.uint8).random_(0, 256)
    orig = [x.view(torch.uint8).clone() for x in arrays]
    transfer.move(gpu, cpu, recall=False)
    for x in arrays:
        x.zero_()
    transfer.move(dest, cpu, recall=True)
    for x, ref in zip(arrays, orig):
        assert torch.equal(x.view(torch.uint8)[:, dest], ref[:, gpu])
        assert not torch.count_nonzero(x.view(torch.uint8)[:, [0, 2, 6]])
    with pytest.raises(ValueError):
        transfer.move([3, 3], [0, 4], recall=True)
