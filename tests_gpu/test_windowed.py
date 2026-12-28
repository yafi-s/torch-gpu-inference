"""The streamed vocabulary must preserve the full-width Q4 reduction order."""

from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from torch_gpu.model import ReadOnlyRows
from torch_gpu.refine import GatheredHead
from torch_gpu.runner import Runner
from torch_gpu.windowed import WindowedHead

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")


@pytest.mark.parametrize("n,rows", [(7776, 512), (8224, 1536), (1040, 1024), (1024, 1024)])
def test_separate_row_windows_preserve_scores_and_release_files(tmp_path, n, rows):
    rng = torch.Generator().manual_seed(4114 + n)
    w = torch.randn((n, 512), generator=rng).mul(0.015).half()
    path = tmp_path / "model.safetensors"
    save_file({"vocab": w}, path)
    source = ReadOnlyRows(path, "vocab", tuple(w.shape))
    ref = GatheredHead(source, shortlist=16)
    streamed = WindowedHead(source, "cuda", tmp_path, 16, rows)
    try:
        traffic = 0
        for m in [1, 3, 4, 7, 16, 17, 32, 65, 1]:
            x = torch.randn((m, 512), generator=rng).half().cuda()
            x[0] = w[-1]
            a = streamed(x)
            b = ref(x)
            assert torch.equal(a, b)
            assert a[0].argmax().item() == n - 1
            traffic += ref.nbytes
            assert streamed.stats()["uploaded"] == traffic
        assert streamed.nbytes == min(2, (n + rows - 1) // rows) * rows * 512 * 17 // 32
        assert streamed.nbytes == streamed.host_nbytes
        assert streamed.stats()["file_bytes"] == ref.nbytes
    finally:
        streamed.close()
    streamed.close()
    assert list(tmp_path.iterdir()) == [path]
    with pytest.raises(RuntimeError, match="closed"):
        streamed(x)


def test_closed_model_never_enters_a_captured_graph():
    runner = Runner.__new__(Runner)
    runner.model = SimpleNamespace(closed=True)
    with pytest.raises(RuntimeError, match="closed"):
        runner._validate([1], 0, [0])
