"""Optional, loading-only memory bound for vLLM's Windows AWQ conversion.

Call the *installed* conversion function on disjoint column ranges. The weight
and zero-point output axes differ, so the two outputs are reassembled along
different dimensions. The Marlin conversion and all inference paths are untouched.
No package files are changed. Run this module's verifier before using the adapter.
"""

from __future__ import annotations

import hashlib
from contextlib import contextmanager
from pathlib import Path


class ImmutableVocab:
    """Expose the two 1.04 GiB FP16 tensors as read-only host copy sources.

    Windows otherwise commits the entire pread buffer while GPU weights are
    resident. This wrapper is used only by the copy-to-device checkpoint load.
    It cannot replace vLLM's resident vocabulary or change the timed forward.
    """

    def __init__(self, path, file):
        self.path = path
        self.file = file

    def __getattr__(self, name):
        return getattr(self.file, name)

    def get_tensor(self, name):
        if name not in ("model.embed_tokens.weight", "lm_head.weight"):
            return self.file.get_tensor(name)
        view = self.file.get_slice(name)
        if view.get_dtype() != "F16":
            return self.file.get_tensor(name)
        import torch

        from torch_gpu.model import ReadOnlyRows

        rows = ReadOnlyRows(self.path, name, tuple(view.get_shape()))
        return torch.from_numpy(rows.rows)


def sliced_converter(upstream, stats):
    import torch

    convert = upstream._convert_awq_to_standard_format

    def prepare(layer, w_q_name, w_zp_name, size_bits):
        weight = getattr(layer, w_q_name).data
        if size_bits != 4 or weight.ndim != 2 or w_zp_name is None:
            return convert(layer, w_q_name, w_zp_name, size_bits)
        K, packed = weight.shape
        zero = getattr(layer, w_zp_name).data
        width = max(1, (1 << 23) // (K * 8))
        if packed <= width:
            return convert(layer, w_q_name, w_zp_name, size_bits)
        out = weight.new_empty((K // 8, packed * 8))
        zp = zero.new_empty((packed, zero.size(0)))
        for i in range(0, packed, width):
            block = torch.nn.Module()
            for name, value in ((w_q_name, weight), (w_zp_name, zero)):
                block.register_parameter(
                    name,
                    upstream.PackedvLLMParameter(
                        data=value[:, i : i + width].clone(memory_format=torch.contiguous_format),
                        input_dim=0,
                        output_dim=1,
                        packed_dim=1,
                        packed_factor=8,
                        weight_loader=lambda *args, **kwargs: None,
                    ),
                )
            convert(block, w_q_name, w_zp_name, size_bits)
            w, z = getattr(block, w_q_name), getattr(block, w_zp_name)
            out[:, i * 8 : (i + width) * 8].copy_(w.data)
            zp[i : i + width].copy_(z.data)
        # Retain the parameter classes, sharding axes and loader metadata
        # created by the original helper. No dtype or value conversion.
        w.data = out
        z.data = zp
        upstream.replace_parameter(layer, w_q_name, w)
        upstream.replace_parameter(layer, w_zp_name, z)
        stats["chunked_projections"] += 1
        if stats["chunked_projections"] % 8 == 0:
            torch.cuda.synchronize()
            torch.cuda.empty_cache()

    return prepare


@contextmanager
def loader(use_tiles):
    if not use_tiles:
        yield {}
        return
    from vllm.model_executor.layers.quantization import auto_awq

    original = auto_awq._convert_awq_to_standard_format
    stats = {
        "chunked_projections": 0,
        "conversion_source_sha256": hashlib.sha256(
            Path(auto_awq.__file__).read_bytes()
        ).hexdigest(),
    }
    auto_awq._convert_awq_to_standard_format = sliced_converter(auto_awq, stats)
    try:
        yield stats
    finally:
        auto_awq._convert_awq_to_standard_format = original


def validate(dest):
    import torch
    from vllm.model_executor.layers.quantization import auto_awq

    torch.manual_seed(4521)
    checks = []
    for n, k in [(4608, 3584), (3584, 3584), (37888, 3584), (3584, 18944)]:
        q = torch.randint(-(1 << 31), 1 << 31, (k, n // 8), device="cuda", dtype=torch.int32)
        z = torch.randint(-(1 << 31), 1 << 31, (k // 128, n // 8), device="cuda", dtype=torch.int32)

        def run(q, z):
            block = torch.nn.Module()
            for name, t in (("qweight", q), ("qzeros", z)):
                block.register_parameter(
                    name,
                    auto_awq.PackedvLLMParameter(
                        data=t.clone(),
                        input_dim=0,
                        output_dim=1,
                        packed_dim=1,
                        packed_factor=8,
                        weight_loader=lambda *args, **kwargs: None,
                    ),
                )
            auto_awq._convert_awq_to_standard_format(block, "qweight", "qzeros", 4)
            return block

        gold = run(q, z)
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        with loader(True) as info:
            other = run(q, z)
        for field in ("qweight", "qzeros"):
            a, b = getattr(gold, field), getattr(other, field)
            if type(a) is not type(b) or a.stride() != b.stride() or not torch.equal(a, b):
                raise AssertionError((field, k, n))
            for attr in ("input_dim", "output_dim", "packed_dim", "packed_factor"):
                if getattr(a, attr) != getattr(b, attr):
                    raise AssertionError((attr, k, n))
        checks.append(
            {"n": n, "k": k, "packed_words": q.numel() + z.numel(), "identical": True, **info}
        )
        del gold, other, q, z, a, b
        torch.cuda.empty_cache()
        print(checks[-1])
    import json

    with open(dest, "x", encoding="utf8") as f:
        json.dump(
            {
                "tests": checks,
                "seed": 4521,
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
            },
            f,
            indent=2,
        )


if __name__ == "__main__":
    import sys
    from unittest.mock import patch

    # A unit test in isolation has no distributed engine. Use single-device
    # metadata for both variants. Real model loading uses the actual TP group.
    with (
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_rank", return_value=0),
        patch("vllm.model_executor.parameter.get_tensor_model_parallel_world_size", return_value=1),
    ):
        validate(sys.argv[1])
