"""Build for AMD GPUs. setup.py runs this file instead of its own build when PyTorch is a ROCm build.

hipcc compiles every source with instantgs/hip/compat.h force-included, which maps the CUDA names the code uses
onto HIP; instantgs/hip/include stands in for the CUDA headers. The viewer is not built.
"""
import os
import re
import shutil
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from setuptools import Extension, setup
from setuptools.command.build_ext import build_ext

import torch

here = Path(__file__).resolve().parent
prefix = Path(sys.prefix)
binary = prefix / "bin"
if (binary / "x86_64-conda-linux-gnu-gcc").is_file():
    os.environ.setdefault("CC", str(binary / "x86_64-conda-linux-gnu-gcc"))
    os.environ.setdefault("CXX", str(binary / "x86_64-conda-linux-gnu-g++"))

hipcc = os.environ.get("HIPCC") or shutil.which("hipcc") or "/opt/rocm/bin/hipcc"
if not Path(hipcc).is_file():
    sys.exit("hipcc not found: install the ROCm HIP SDK, or set HIPCC to the compiler")

# The kernels are compiled for one GPU architecture. INSTANTGS_HIP_ARCH overrides the visible GPUs' own.
architectures = {os.environ["INSTANTGS_HIP_ARCH"]} if os.environ.get("INSTANTGS_HIP_ARCH") else {
    torch.cuda.get_device_properties(i).gcnArchName.split(":")[0] for i in range(torch.cuda.device_count())}
if len(architectures) != 1:
    sys.exit("visible AMD GPUs must share one architecture, got {}: set HIP_VISIBLE_DEVICES or INSTANTGS_HIP_ARCH"
             .format(", ".join(sorted(architectures)) or "no GPU"))
architecture = architectures.pop()
if not re.fullmatch(r"gfx1\d{3}", architecture):
    sys.exit(f"the kernels need 32-lane waves (gfx10 or newer), got {architecture}")

package, hip = Path("instantgs"), Path("instantgs/hip")
loader_source = package / "interface/image_loader.cpp"
# context.cpp retains the CUDA context through the NVIDIA driver, which HIP has no need for, and the sort in
# hip/radix_sort.cu replaces common/radix_sort.cu, which is built on CUB internals that hipcub does not have.
skipped = {package / "interface/context.cpp", loader_source, package / "common/radix_sort.cu"}
files = list(package.rglob("*"))
sources = sorted(str(path) for path in files if path.suffix in {".cpp", ".cu"} and path not in skipped)
headers = sorted(str(path) for path in files if path.suffix in {".h", ".cuh"} or path.parent.name == "cuda")
torch_root = Path(torch.__file__).parent
include_dirs = [here / hip / "include", here / package, torch_root / "include",
                torch_root / "include/torch/csrc/api/include", sysconfig.get_paths()["include"], prefix / "include"]
# Contraction stays off: HIP's __fmul_rn and friends are plain operators, which the compiler would otherwise fuse.
compile_flags = [f"--offload-arch={architecture}", "-x", "hip", "-std=c++20", "-O3", "-fPIC", "-w",
                 "-ffp-contract=off", "-include", str(here / hip / "compat.h"), "-D__HIP_PLATFORM_AMD__=1",
                 "-DUSE_ROCM=1", "-DHIPBLAS_V2", "-DCUDA_HAS_FP16=1", "-DHIP_ENABLE_WARP_SYNC_BUILTINS=1",
                 "-DTORCH_EXTENSION_NAME=_instantgs", "-DNDEBUG", *(f"-I{path}" for path in include_dirs)]
# The extension links PyTorch's own HIP runtime, so one copy of it is loaded.
link_flags = [f"-L{torch_root / 'lib'}", "-lc10", "-lc10_hip", "-ltorch", "-ltorch_cpu", "-ltorch_hip",
              "-ltorch_python", "-lamdhip64", f"-Wl,-rpath,{torch_root / 'lib'}"]

# Compile one file per CPU, at most one per GiB of free memory. MAX_JOBS overrides it.
free_kib = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
jobs = int(os.environ.get("MAX_JOBS", max(1, min(len(os.sched_getaffinity(0)), free_kib // 1024**2))))


class BuildWithHipcc(build_ext):
    """hipcc compiles and links _instantgs; the image loader takes the usual host-compiler path."""

    def build_extension(self, extension):
        if extension.name != "_instantgs":
            return super().build_extension(extension)
        newest = max(os.path.getmtime(path) for path in (*headers, __file__))
        # Objects made by another compiler, PyTorch or set of flags (another architecture, a CUDA build) are stale.
        compiler = subprocess.run([hipcc, "--version"], capture_output=True, text=True, check=True).stdout
        stamp, made_by = Path(self.build_temp, "hipcc.stamp"), "\n".join([compiler, torch.__version__, *compile_flags])
        fresh = stamp.is_file() and stamp.read_text() == made_by and not self.force
        stamp.parent.mkdir(parents=True, exist_ok=True)
        stamp.write_text(made_by)

        def compile_source(source):
            target = Path(self.build_temp, source).with_suffix(".o")
            if not fresh or not target.is_file() or target.stat().st_mtime < max(newest, os.path.getmtime(source)):
                target.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run([hipcc, *compile_flags, "-c", source, "-o", str(target)], check=True)
            return str(target)

        with ThreadPoolExecutor(jobs) as pool:
            objects = list(pool.map(compile_source, extension.sources))
        output = Path(self.get_ext_fullpath(extension.name))
        output.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([hipcc, "-shared", "-o", str(output), *objects, *link_flags], check=True)


extension = Extension("_instantgs", sources=sources, depends=headers)
image_loader = Extension("instantgs_image_loader", sources=[str(loader_source)], language="c++",
                         include_dirs=[str(here / package), str(torch_root / "include"), str(prefix / "include")],
                         library_dirs=[str(prefix / "lib")], libraries=["jpeg", "deflate"],
                         extra_compile_args=["-std=c++17", "-O3", "-ffp-contract=off"])
setup(name="instantgs", packages=["instantgs"], ext_modules=[extension, image_loader],
      cmdclass={"build_ext": BuildWithHipcc})
