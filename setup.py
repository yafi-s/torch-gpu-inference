"""Bundle the dependency-free Rust cdylib with a platform-specific wheel."""

import shutil
import subprocess
import sys
from pathlib import Path

from setuptools import Distribution, setup
from setuptools.command.bdist_wheel import bdist_wheel
from setuptools.command.build_py import build_py

ROOT = Path(__file__).resolve().parent


class NativeDistribution(Distribution):
    def has_ext_modules(self):
        return True


class PlatformWheel(bdist_wheel):
    def get_tag(self):
        # Rust exports a C ABI, independent of Python's extension ABI.
        _, _, platform = super().get_tag()
        return "py3", "none", platform


class WithPageManager(build_py):
    def run(self):
        super().run()
        native = {"win32": "kv_weave.dll", "linux": "libkv_weave.so"}
        if sys.platform not in native:
            raise RuntimeError("A Windows or Linux NVIDIA CUDA machine is required")
        out = Path(self.build_lib).resolve().parent / "cargo"
        subprocess.run(
            ["cargo", "build", "--release", "--locked", "--offline", "--target-dir", str(out)],
            cwd=ROOT,
            check=True,
        )
        library = native[sys.platform]
        shutil.copyfile(out / "release" / library, Path(self.build_lib) / "torch_gpu" / library)


setup(
    distclass=NativeDistribution,
    cmdclass={"build_py": WithPageManager, "bdist_wheel": PlatformWheel},
)
