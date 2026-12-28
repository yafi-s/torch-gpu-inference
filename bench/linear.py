"""CUDA-event microbenchmark of W4A16 projection paths on Qwen 7B dimensions.

Run from the project root as python -m bench.linear. Output is JSON Lines.
"""

import argparse
import json
import platform
from statistics import median

import torch

from torch_gpu.linear import Q4Linear

# (output features, input features) after fusing projections.
SHAPES = dict(
    qkv=(4608, 3584),
    out=(3584, 3584),
    gate_up=(37888, 3584),
    down=(3584, 18944),
    head=(152064, 3584),
)


def synthetic(n, k):
    # Uniform nibble patterns, including bit 31. Time only projections.
    def words(r):
        return torch.randint(-(2**31), 2**31 - 1, (r, n // 8), dtype=torch.int32, device="cuda")

    scales = torch.rand((k // 128, n), dtype=torch.float16, device="cuda") * 0.005
    return Q4Linear.from_awq(words(k), words(k // 128), scales)


def measure(fn, repeats, inner):
    for _ in range(3):
        fn()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
        for _ in range(inner):
            fn()
    graph.replay()
    markers = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
    for event in markers:
        event.record()
    torch.cuda.synchronize()
    markers[0].record()
    for event in markers[1:]:
        graph.replay()
        event.record()
    markers[-1].synchronize()
    return [round(a.elapsed_time(b) * 1000 / inner, 3) for a, b in zip(markers, markers[1:])]


def trial(name, options):
    n, k = SHAPES[name]
    w = synthetic(n, k)
    dense = w.dequantize() if "fp16" in options.paths else None
    for m in options.batch:
        x = torch.randn((m, k), device="cuda", dtype=torch.float16)
        tile = 1 if m == 1 else 8 if m <= 8 else 16 if m <= 16 else 32
        for path in options.paths:
            if path == "dispatch":

                def fn():
                    return w(x)
            elif path == "fp16":

                def fn():
                    return torch.nn.functional.linear(x, dense)
            elif path == "expand":

                def fn():
                    return w._dense(x)
            elif path.startswith("m"):
                mtile, warps = map(int, path[1:].split("w"))

                def fn():
                    return w._fused(x, mtile, warps)
            else:
                warps = int(path[1:])

                def fn():
                    return w._fused(x, tile, warps)

            times = measure(fn, options.repeats, options.inner)
            size = dense.nbytes if path == "fp16" else w.nbytes
            print(
                json.dumps(
                    dict(
                        shape=name,
                        m=m,
                        n=n,
                        k=k,
                        path=path,
                        payload_bytes=size,
                        median_us=round(median(times), 3),
                        measurements_us=times,
                        payload_GB_s=round(size / median(times) / 1000, 1),
                    )
                ),
                flush=True,
            )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shapes", nargs="+", choices=SHAPES, default=list(SHAPES))
    parser.add_argument("--batch", nargs="+", type=int, default=[1, 8, 16, 32, 128])
    parser.add_argument(
        "--paths",
        nargs="+",
        choices=["dispatch", "fp16", "expand", "w4", "w8", "m32w2"],
        default=["dispatch", "fp16", "expand"],
    )
    parser.add_argument("--repeats", type=int, default=9)
    parser.add_argument("--inner", type=int, default=8)
    parser.add_argument("--seed", type=int, default=737)
    options = parser.parse_args()
    if min(*options.batch, options.repeats, options.inner) <= 0:
        parser.error("batch size, repeats and inner must be positive")
    torch.manual_seed(options.seed)
    print(
        json.dumps(
            dict(
                gpu=torch.cuda.get_device_name(),
                torch=torch.__version__,
                cuda=torch.version.cuda,
                platform=platform.platform(),
                methodology="graph, CUDA events, synthetic packed weights",
                **vars(options),
            )
        )
    )
    with torch.inference_mode(), torch.cuda.stream(torch.cuda.Stream()):
        for name in options.shapes:
            trial(name, options)
            torch.cuda.synchronize()
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
