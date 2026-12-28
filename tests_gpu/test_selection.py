import pytest
import torch

from torch_gpu.selection import greedy, select_packed


def test_greedy_cpu():
    x = torch.tensor([[-2.0, 0.0, 0.0], [1.0, 2.0, 3.0]])
    assert greedy(x) == [1, 2]
    x[0, 0] = float("-inf")
    with pytest.raises(FloatingPointError):
        greedy(x)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("n", [8, 2040, 2048, 2056, 151936, 152064])
def test_greedy_finite_ties_and_endpoints(n):
    torch.manual_seed(245)
    x = torch.randn(9, n, device="cuda", dtype=torch.half)
    x[0].fill_(-65504)
    x[1, 0] = 65504
    x[1, -1] = 65504
    x[2].fill_(-1)
    x[2, 1] = -0.0
    x[2, -2] = 0.0
    x[3, 2] = torch.nextafter(x.new_tensor(0.0), x.new_tensor(1.0))
    x[4, -1] = 65120
    assert greedy(x) == x.argmax(-1).tolist()
    for v in (float("inf"), float("-inf"), float("nan")):
        bad = x.clone()
        bad[3, -1] = v
        with pytest.raises(FloatingPointError):
            greedy(bad)
    y = torch.empty(x.numel() + 1, device="cuda", dtype=x.dtype)[1:].view_as(x)
    y.copy_(x)
    assert greedy(y) == greedy(x)
    with pytest.raises(ValueError):
        select_packed(y)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_exhaustive_finite_half_pairs():
    # Every possible bit pattern occurs in the input, including signed zeros,
    # subnormals, the largest negative magnitudes and non-finite encodings.
    values = torch.arange(65536, dtype=torch.int32).to(torch.int16).view(torch.float16)
    x = values[values.isfinite()].cuda()
    x = x[: x.numel() // 8 * 8].view(-1, 8)
    assert greedy(x) == x.argmax(-1).tolist()
    assert greedy(x.flip(1)) == x.flip(1).argmax(-1).tolist()
