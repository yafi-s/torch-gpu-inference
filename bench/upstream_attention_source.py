"""Verify and optionally fetch vLLM's historical CUDA PagedAttention sources.

No vLLM install or prebuilt third-party extension. The CPU-only smoke test uses
the toolkit's NVRTC library without initializing the CUDA driver or loading code.
"""

from __future__ import annotations

import argparse
import ctypes as ct
import hashlib
from pathlib import Path
from urllib.request import urlopen

VERSION = "v0.24.0"
COMMIT = "ee0da84ab9e04ac7610e28580af62c365e898389"
REPO = "vllm-project/vllm"
CACHE = Path.home() / ".cache" / "torch-gpu" / f"vllm-{COMMIT}"
THREADS = 128
PARTITION = 512
PAGE = 16
# Includes their Apache-2.0 license and both host launchers for inspection.
SHA256 = {
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "csrc/attention/attention_dtypes.h": "adbf81937188baa7a4215e51dd4f3ae7ce74f92a90b54f7cdf783d96ea483d53",
    "csrc/attention/attention_generic.cuh": "a9eed8b72c93948c71c90784eaacddf6dafd229cdf12f5df0ce1f05cd21aa41e",
    "csrc/attention/dtype_bfloat16.cuh": "eb5118767d89e5f9de1bf6953ab5cd0e80cdb3040c2bb9001130d1b2ccb92e43",
    "csrc/attention/dtype_float16.cuh": "fb6eb4daeb98fc1c4eeb6ea55ebb7f76d2fb725e17c1cab63e5f4b1c4298dbe2",
    "csrc/attention/dtype_float32.cuh": "5d9b84448e6886650f7456606cddc812f0d9a014ef17ed98a92e24b5d4464e00",
    "csrc/attention/dtype_fp8.cuh": "dde54da39de7b1e439d700109f18fd79d8ceb4ed03425bfee2e2a9d8337412ca",
    "csrc/cuda_compat.h": "959bc9e0e73e020d777530b18bf12160d35cc4eb976335955395729700b2f975",
    "csrc/libtorch_stable/attention/attention_kernels.cuh": "e8e7ce8d636949938af031ad127248de5d62b7b91c5a8aef8566b3b597b7b338",
    "csrc/libtorch_stable/attention/attention_utils.cuh": "c1c92a570d473de8e389730a732cfd9c89ccfee22e7cf5926470fc2d179a5431",
    "csrc/libtorch_stable/attention/paged_attention_v1.cu": "d99d3c88a334b69759b9cd233f6034e751e0340108180fe96d54d0a7336f3fb9",
    "csrc/libtorch_stable/attention/paged_attention_v2.cu": "e93c1a4ca834061f9f6f03b3315170ace71e6d997f4d6df0dabef1c2805cc7de",
    "csrc/quantization/w8a8/fp8/nvidia/quant_utils.cuh": "3f0acec78e38454612dd3ac50ef45e845e5b823069bba9aba97c487334e16667",
}


def sources(cache: Path, fetch=False):
    """Only the pinned, hash-verified bytes reach NVRTC. Never rewrite the cache."""
    result = {}
    for path, expected in SHA256.items():
        dest = cache / path
        missing = not dest.exists()
        if missing and fetch:
            url = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{path}"
            with urlopen(url, timeout=30) as response:
                data = response.read(1024 * 1024)
        elif missing:
            raise FileNotFoundError(
                f"{dest} missing. Run python -m bench.upstream_attention_source "
                "--fetch with the same --cache first."
            )
        else:
            data = dest.read_bytes()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError(f"SHA-256 mismatch for {path}. Refusing this source.")
        if missing:
            dest.parent.mkdir(parents=True, exist_ok=True)
            with dest.open("xb") as fp:
                fp.write(data)
        result[Path(path).name] = data
    return result


def _headers(files):
    """Resolve quoted includes in memory. No kernel source edits."""
    headers = {k: v for k, v in files.items() if k.endswith((".cuh", ".h"))}
    for name, path in {
        "attention_dtypes.h": "../../attention/attention_dtypes.h",
        "cuda_compat.h": "../../cuda_compat.h",
        "quant_utils.cuh": "../../quantization/w8a8/fp8/nvidia/quant_utils.cuh",
    }.items():
        headers[path] = headers.pop(name)

    # The sole upstream edit drops the *host* std::string -> enum converter
    # in the FP8 header. We instantiate the FP16 kAuto specialization directly.
    body = headers["dtype_fp8.cuh"]
    start = body.index(b"inline Fp8KVCacheDataType get_fp8_kv_cache_data_type")
    end = body.index(b"// fp8 vector types", start)
    headers["dtype_fp8.cuh"] = (
        body[:start] + b"// Modified for NVRTC: host parser omitted.\n" + body[end:]
    )
    # NVRTC has a built-in assert and no system C++ include path on Windows.
    # The second spelling of attention_dtypes.h is already covered by pragma once.
    for name in (
        "algorithm",
        "type_traits",
        "torch_utils.h",
        "torch/headeronly/core/ScalarType.h",
        "assert.h",
        "../../../../attention/attention_dtypes.h",
    ):
        headers[name] = b"// Unused or already provided.\n"
    headers["stdint.h"] = (
        b"#pragma once\nusing uint8_t = unsigned char; using uint16_t = unsigned short; "
        b"using uint32_t = unsigned int; using int64_t = long long;\n"
    )
    headers["float.h"] = b"#pragma once\n#define FLT_MAX 0x1.fffffep127f\n"
    return headers


def _expressions():
    # Match the two paged_attention_v*.cu launchers and FP16 dispatch macro.
    expressions = {}
    for d in (64, 128):
        template = f"uint16_t,uint16_t,{d},{PAGE},{THREADS},vllm::Fp8KVCacheDataType::kAuto,false"
        expressions[f"v1_{d}"] = f"&vllm::paged_attention_v1_kernel<{template}>"
        expressions[f"v2_{d}"] = f"&vllm::paged_attention_v2_kernel<{template},{PARTITION}>"
        expressions[f"reduce_{d}"] = (
            f"&vllm::paged_attention_v2_reduce_kernel<uint16_t,{d},{THREADS},{PARTITION}>"
        )
    return expressions


def compile_kernels(files, sm: int):
    """Compile both entry points and v2's reduction using NVRTC name expressions."""
    from torch_gpu import cuda

    rtc = cuda._lib("nvrtc")
    rtc.nvrtcGetErrorString.restype = ct.c_char_p

    def check(status):
        if status:
            raise RuntimeError(rtc.nvrtcGetErrorString(status).decode())

    def array(values):
        return (ct.c_char_p * len(values))(*values)

    headers = _headers(files)
    options = [
        f"--gpu-architecture=sm_{sm}",
        "--std=c++17",
        "--restrict",
        "--no-source-include",
        f"--include-path={cuda._include()}",
    ]
    program = ct.c_void_p()
    check(
        rtc.nvrtcCreateProgram(
            ct.byref(program),
            b'#include "attention_kernels.cuh"\n',
            b"paged.cu",
            len(headers),
            array(headers.values()),
            array([k.encode() for k in headers]),
        )
    )
    try:
        expressions = _expressions()
        for expression in expressions.values():
            check(rtc.nvrtcAddNameExpression(program, expression.encode()))
        status = rtc.nvrtcCompileProgram(
            program, len(options), array([o.encode() for o in options])
        )
        size = ct.c_size_t()
        check(rtc.nvrtcGetProgramLogSize(program, ct.byref(size)))
        log = ct.create_string_buffer(size.value)
        check(rtc.nvrtcGetProgramLog(program, log))
        if status:
            raise RuntimeError(f"NVRTC {status}\n{log.value.decode(errors='replace')}")
        symbols = {}
        for name, expression in expressions.items():
            symbol = ct.c_char_p()
            check(rtc.nvrtcGetLoweredName(program, expression.encode(), ct.byref(symbol)))
            symbols[name] = symbol.value.decode()
        check(rtc.nvrtcGetCUBINSize(program, ct.byref(size)))
        cubin = ct.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(program, cubin))
        major, minor = ct.c_int(), ct.c_int()
        check(rtc.nvrtcVersion(ct.byref(major), ct.byref(minor)))
        build = {
            "nvrtc": f"{major.value}.{minor.value}",
            "flags": [*options[:-1], "--include-path=<CUDA runtime headers>"],
            "compiler_log": log.value.decode(errors="replace"),
            "cubin_sha256": hashlib.sha256(cubin.raw).hexdigest(),
            "expressions": expressions,
        }
        return cubin.raw, symbols, build
    finally:
        rtc.nvrtcDestroyProgram(ct.byref(program))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=CACHE)
    parser.add_argument("--fetch", action="store_true", help="Download missing pinned files")
    parser.add_argument("--compile-sm", type=int, help="Compile only, e.g. 86 for Ampere RTX 3070")
    args = parser.parse_args()
    files = sources(args.cache, fetch=args.fetch)
    print(f"Verified {len(files)} files for vLLM {VERSION} ({COMMIT})")
    if args.compile_sm is not None:
        cubin, symbols, build = compile_kernels(files, args.compile_sm)
        print(f"NVRTC {build['nvrtc']} compiled {len(symbols)} kernels, {len(cubin)} bytes")
        if build["compiler_log"]:
            print(build["compiler_log"])


if __name__ == "__main__":
    main()
