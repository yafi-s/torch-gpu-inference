"""Tiny NVRTC + CUDA driver bridge. Compiles our bundled .cu files for this GPU.

No nvcc, host compiler, torch extension build, or foreign CUDA context. The
caller owns tensor lifetimes and validation. Operations are enqueued on the
current PyTorch stream, which also makes capture under CUDAGraph possible.
"""

from __future__ import annotations

import ctypes as c
import functools
import os
import sys
import threading
from pathlib import Path

import torch

from . import kernel_cache

ptr = c.c_void_p
pchar = c.c_char_p
u32 = c.c_uint
_THIS = Path(__file__).resolve().parent
_LOCK = threading.RLock()


def _lib(name):
    paths = [Path(torch.__file__).parent / "lib"]
    for base in [Path(p) / "nvidia" for p in sys.path]:
        paths.extend([base / "cuda_nvrtc" / "lib", base / "cuda_nvrtc" / "bin"])
    if sys.platform == "win32":
        if name == "cuda":
            return c.WinDLL("nvcuda.dll")
        paths = [p for p in paths if p.is_dir()]
        candidates = [
            f
            for p in paths
            for f in sorted(p.glob("nvrtc64_*.dll"), reverse=True)
            if ".alt." not in f.name
        ]
        for f in candidates:
            with os.add_dll_directory(str(f.parent)):
                return c.WinDLL(str(f))
    else:
        if name == "cuda":
            return c.CDLL("libcuda.so.1")
        for p in paths:
            for f in sorted(p.glob("libnvrtc.so*"), reverse=True):
                return c.CDLL(str(f))
        return c.CDLL("libnvrtc.so.12")
    raise RuntimeError("NVRTC library missing. Install the CUDA-enabled PyTorch wheel.")


def _include():
    paths = [Path(p) / "nvidia" / "cuda_runtime" / "include" for p in sys.path]
    if str(torch.version.cuda or "").startswith("13."):
        paths = [Path(p) / "nvidia" / "cu13" / "include" for p in sys.path] + paths
    if os.getenv("CUDA_PATH"):
        paths.append(Path(os.environ["CUDA_PATH"]) / "include")
    paths.extend([Path("/usr/local/cuda/include"), Path(torch.__file__).parent / "include"])
    for directory in paths:
        if (directory / "cuda_fp16.h").is_file():
            return directory
    raise RuntimeError("CUDA headers missing. Install nvidia-cuda-runtime-cu12.")


@functools.cache
def _backend():
    driver = _lib("cuda")
    rtc = _lib("nvrtc")
    driver.cuLaunchKernel.argtypes = [
        ptr,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        u32,
        ptr,
        c.POINTER(ptr),
        ptr,
    ]
    driver.cuModuleLoadData.argtypes = [c.POINTER(ptr), ptr]
    driver.cuModuleGetFunction.argtypes = [c.POINTER(ptr), ptr, pchar]
    driver.cuGetErrorString.argtypes = [c.c_int, c.POINTER(pchar)]
    rtc.nvrtcGetErrorString.restype = pchar
    return driver, rtc


def _check(code, op):
    if code:
        message = pchar()
        _backend()[0].cuGetErrorString(code, c.byref(message))
        raise RuntimeError(f"{op} ({code}) {(message.value or b'unknown driver error').decode()}")


def compile_source(path, capability):
    """Return a cubin compiled for an actual architecture, never portable PTX."""
    rtc = _backend()[1]

    def check(code):
        if code:
            raise RuntimeError(f"{path.name} NVRTC {rtc.nvrtcGetErrorString(code).decode()}")

    options = [
        f"--gpu-architecture=sm_{capability[0]}{capability[1]}",
        "--std=c++17",
        "--restrict",
        f"--include-path={_include()}",
    ]
    options = (pchar * len(options))(*(o.encode() for o in options))
    program = ptr()
    check(
        rtc.nvrtcCreateProgram(
            c.byref(program), path.read_bytes(), path.name.encode(), 0, None, None
        )
    )
    try:
        status = rtc.nvrtcCompileProgram(program, len(options), options)
        if status:
            size = c.c_size_t()
            check(rtc.nvrtcGetProgramLogSize(program, c.byref(size)))
            log = c.create_string_buffer(size.value)
            check(rtc.nvrtcGetProgramLog(program, log))
            raise RuntimeError(f"{path.name} NVRTC {status}\n{log.value.decode(errors='replace')}")
        size = c.c_size_t()
        check(rtc.nvrtcGetCUBINSize(program, c.byref(size)))
        buf = c.create_string_buffer(size.value)
        check(rtc.nvrtcGetCUBIN(program, buf))
        return buf.raw
    finally:
        rtc.nvrtcDestroyProgram(c.byref(program))


class Module:
    def __init__(self, path, device):
        self.device = device
        self.driver, _ = _backend()
        capability = torch.cuda.get_device_capability(device)
        cache = kernel_cache.configured()
        if cache is None:
            cubin = compile_source(path, capability)
            kernel_cache.events["compiled"] += 1
        else:
            major, minor, driver_revision = c.c_int(), c.c_int(), c.c_int()
            _check(self.driver.cuDriverGetVersion(c.byref(driver_revision)), "cuDriverGetVersion")
            if _backend()[1].nvrtcVersion(c.byref(major), c.byref(minor)) != 0:
                raise RuntimeError("could not identify NVRTC compiler version")
            key = kernel_cache.fingerprint(
                path,
                capability,
                [
                    sys.platform,
                    torch.__version__,
                    torch.version.cuda,
                    major.value,
                    minor.value,
                    driver_revision.value,
                ],
                Path(__file__),
                _include() / "cuda_fp16.h",
            )
            cubin = kernel_cache.cached(
                cache, path.name, key, lambda: compile_source(path, capability)
            )
        # CUDA lazy loading does not guarantee a context on this thread yet.
        torch.cuda.current_stream(device)
        self.handle = ptr()
        _check(self.driver.cuModuleLoadData(c.byref(self.handle), cubin), "cuModuleLoadData")
        self.functions = {}

    def function(self, name):
        if name not in self.functions:
            handle = ptr()
            _check(
                self.driver.cuModuleGetFunction(c.byref(handle), self.handle, name.encode()), name
            )
            self.functions[name] = handle
        return self.functions[name]

    def launch(self, name, grid, block, args, shared=0):
        # Kernel arguments are copied by the driver before cuLaunchKernel returns.
        # All tensor shape / dtype validation lives in each op's public binding.
        vals = [
            ptr(a.data_ptr())
            if isinstance(a, torch.Tensor)
            else c.c_int32(a)
            if isinstance(a, int)
            else c.c_float(a)
            if isinstance(a, float)
            else ptr()
            if a is None
            else a
            for a in args
        ]
        argp = (ptr * len(vals))(*(c.addressof(v) for v in vals))
        stream = torch.cuda.current_stream(self.device).cuda_stream
        _check(
            self.driver.cuLaunchKernel(
                self.function(name), *grid, *block, shared, stream, argp, None
            ),
            name,
        )


@functools.cache
def _module(filename, device):
    return Module(_THIS / "kernels" / filename, device)


def module(filename):
    if Path(filename).name != filename or not filename.endswith(".cu"):
        raise ValueError("expected a bundled kernel name")
    with _LOCK:
        return _module(filename, torch.cuda.current_device())
