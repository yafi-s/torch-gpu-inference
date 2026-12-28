"""Direct registration must read the same rows as the copied FP16 slabs."""

import hashlib

import pytest
import torch
from safetensors.torch import save_file

from torch_gpu.bounded import BoundedHead
from torch_gpu.cuda import _backend, _check
from torch_gpu.model import ReadOnlyRows
from torch_gpu.refine import RefinedHead


def require_support():
    import ctypes as c

    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    torch.cuda.current_stream()
    driver, _ = _backend()
    dev = c.c_int()
    _check(driver.cuCtxGetDevice(c.byref(dev)), "context")
    for key in (19, 99, 113):
        v = c.c_int()
        _check(driver.cuDeviceGetAttribute(c.byref(v), key, dev), "capability")
        if not v.value:
            pytest.skip("no read-only host mapping on this driver")


@pytest.mark.parametrize("factory", [RefinedHead, BoundedHead])
def test_readonly_mapping_and_capture_match_copied_rows(tmp_path, factory):
    require_support()
    torch.manual_seed(672911)
    w = (torch.randn(2512, 3584) * 0.018).half()
    path = tmp_path / "model.safetensors"
    save_file({"head": w}, path)

    def hash_file():
        with path.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest()

    digest = hash_file()
    rows = ReadOnlyRows(path, "head", tuple(w.shape))
    assert not rows.rows.flags.writeable
    copied = factory(rows)
    mapped = factory(rows, vocab_source="checkpoint")
    assert not mapped.slabs and len(mapped.mapped) == 2
    x = torch.randn((4, 3584), dtype=torch.float16, device="cuda")
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        mapped(x)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            got = mapped(x)
    torch.cuda.current_stream().wait_stream(stream)
    for i in [0, 2340, 2341, 2511, 2339]:
        # Row 2340 spans two 16 MiB address ranges. The last row
        # exercises the physical end of the file.
        x.normal_()
        x[0] = w[i]
        graph.replay()
        assert got[0].argmax().item() == i
        assert torch.equal(got, copied(x))
    del graph
    mapped.close()
    copied.close()
    mapped.close()
    with pytest.raises(RuntimeError, match="closed"):
        mapped(x)
    # Registration lifetime is limited to the owning inference head.
    replacement = factory(rows, vocab_source="checkpoint")
    replacement.close()
    assert hash_file() == digest


def test_refuse_writable_tensor_in_direct_file_mode():
    require_support()
    with pytest.raises(ValueError, match="read-only"):
        RefinedHead(torch.ones(128, 512, dtype=torch.float16), vocab_source="checkpoint")
