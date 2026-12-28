"""Exercise slot reuse, graph exclusions and exact transfer of opaque packed bits."""

from types import SimpleNamespace

import pytest
import torch

from torch_gpu.layer_stream import LayerStream
from torch_gpu.linear import Q4Linear
from torch_gpu.model import ReadOnlyRows
from torch_gpu.refine import GatheredHead


def test_file_read_only_rows_copy(tmp_path):
    from safetensors.torch import save_file

    weight = torch.arange(10 * 16).view(10, 16).half()
    path = tmp_path / "model.safetensors"
    save_file({"matrix": weight}, path)
    source = ReadOnlyRows(path, "matrix", (10, 16))
    assert not source.rows.flags.writeable
    assert torch.equal(source.select([2, 1, 3]), weight[[2, 1, 3]])
    assert torch.equal(torch.cat(list(source.slabs(23))), weight.flatten())
    source[3].fill_(0)
    assert torch.equal(source[3], weight[3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("n", [1, 2, 3, 4, 7])
def test_double_buffered_weights_survive_repeated_calls(n, tmp_path):
    torch.manual_seed(7917 + n)
    stream = LayerStream(n, torch.device("cuda"), tmp_path)
    weights = []
    gold = []
    x = torch.randn(16, 1024, device="cuda", dtype=torch.float16)
    keys = ["qkv", "out", "gate_up", "down"]
    for i in range(n):
        layers = []
        for _ in keys:
            w = torch.randn(1024, 1024, device="cuda", dtype=torch.float16)
            layers.append(Q4Linear.from_fp(w))
        gold.append([a(x).clone() for a in layers])
        block = SimpleNamespace(**dict(zip(keys, layers)))
        stream.bind(i, block)
        weights.append(layers)
    outputs = []
    for _ in range(5):
        stream.begin()
        for i in range(n):
            stream.acquire(i)
            outputs.append((i, [w(x) for w in weights[i]]))
            stream.consumed(i)
    for i, output in outputs:
        for a, b in zip(output, gold[i], strict=True):
            assert torch.equal(a, b)
    assert stream.stats()["forward_calls"] == 5
    assert stream.stats()["file_bytes"] == sum(w.nbytes for ws in weights for w in ws)
    assert stream.stats()["device_staging_bytes"] == min(2, n) * sum(w.nbytes for w in weights[0])
    stream.close()
    assert not list(tmp_path.iterdir())
    with pytest.raises(RuntimeError):
        stream.begin()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_gather_head_shortlist_and_unselected_rows(tmp_path):
    from safetensors.torch import save_file

    torch.manual_seed(998)
    w = torch.randn(1024, 512).half()
    path = tmp_path / "x.safetensors"
    save_file({"lm_head.weight": w}, path)
    src = ReadOnlyRows(path, "lm_head.weight", tuple(w.shape))
    head = GatheredHead(src, shortlist=32)
    for n in [1, 3, 9, 16]:
        x = torch.randn(n, 512, dtype=torch.float16, device="cuda")
        base = head.coarse(x)
        idx = base.topk(32, dim=1, sorted=False).indices
        gold = (w[idx.cpu()].cuda().float() * x[:, None, :].float()).sum(-1).half()
        got = head(x)
        assert torch.equal(got.gather(1, idx), gold)
        assert torch.equal(got.scatter(1, idx, 0), base.scatter(1, idx, 0))
