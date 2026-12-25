import ctypes
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
from setuptools import Extension, setup

IS_WINDOWS = sys.platform == "win32"
here = Path(__file__).resolve().parent
prefix = Path(sys.prefix)
if IS_WINDOWS:
    if not os.environ.get("CUDA_HOME"):
        cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        cuda_home = os.environ.get("CUDA_PATH") or next(iter(sorted(cuda_root.glob("v*"), reverse=True)), "")
        if cuda_home:
            os.environ["CUDA_HOME"] = str(cuda_home)
    cuda_bin = Path(os.environ.get("CUDA_HOME", "")) / "bin"
    if cuda_bin.is_dir():
        os.environ["PATH"] = f"{cuda_bin}{os.pathsep}{os.environ['PATH']}"
    win_root = Path(os.environ.get("INSTANTGS_WIN_DEPS", prefix / "Library"))
else:
    binary = prefix / "bin"
    if (binary / "x86_64-conda-linux-gnu-gcc").is_file() and (binary / "nvcc").is_file():
        os.environ["CUDA_HOME"] = str(prefix)
        os.environ["CUDA_INC_PATH"] = str(prefix / "targets" / "x86_64-linux" / "include")
        os.environ["PATH"] = str(binary) + os.pathsep + os.environ["PATH"]
        os.environ["CC"] = str(binary / "x86_64-conda-linux-gnu-gcc")
        os.environ["CXX"] = str(binary / "x86_64-conda-linux-gnu-g++")
        os.environ["CUDAHOSTCXX"] = os.environ["CXX"]

import torch
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

# Compile one file per CPU, at most one per GiB of free memory (the largest needs 0.93 GiB). MAX_JOBS overrides it.
if IS_WINDOWS:
    class _MemStatus(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("pad", ctypes.c_ulonglong * 5)]
    _mem = _MemStatus(dwLength=ctypes.sizeof(_MemStatus))
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(_mem))
    max_jobs = max(1, min(os.cpu_count() or 1, int(_mem.ullAvailPhys // 1024**3)))
else:
    free_kib = int(re.search(r"MemAvailable:\s+(\d+)", Path("/proc/meminfo").read_text())[1])
    max_jobs = max(1, min(len(os.sched_getaffinity(0)), free_kib // 1024**2))
os.environ.setdefault("MAX_JOBS", str(max_jobs))

if not os.environ.get("TORCH_CUDA_ARCH_LIST"):
    capabilities = [torch.cuda.get_device_capability(i) for i in range(torch.cuda.device_count())]
    if not capabilities:
        sys.exit("visible CUDA GPUs must be at least 1, got 0")
    if min(capabilities) < (8, 0):
        sys.exit("compute capability must be at least 8.0, got {}.{}".format(*min(capabilities)))


class BuildWithViewer(BuildExtension):
    """One Ninja run compiles the extension and the viewer, which links the same rasterizer objects."""

    def build_extensions(self):
        root = Path(self.build_temp).resolve()
        is_viewer = lambda p: "viewer" in Path(p).resolve().relative_to(root).parts[:2]
        link = self.compiler.link_shared_object
        self.compiler.link_shared_object = lambda objects, *args, **options: link(
            [path for path in objects if not is_viewer(path)], *args, **options)
        super().build_extensions()

        destination = Path(self.build_lib, "instantgs/viewer")
        destination.mkdir(parents=True, exist_ok=True)
        obj_root = root / "Release" if IS_WINDOWS and (root / "Release" / viewer).is_dir() else root
        ext = ".obj" if IS_WINDOWS else ".o"
        shared = (f"{viewer}{os.sep}", f"instantgs{os.sep}rasterizer{os.sep}", f"instantgs{os.sep}common{os.sep}")
        objects = [str(obj_root / Path(path).with_suffix(ext)) for path in sources if path.startswith(shared)]
        if IS_WINDOWS:
            cuda_home = Path(os.environ["CUDA_HOME"])
            self.compiler.link_executable(objects, "instantgs-viewer", str(destination),
                libraries=["cudart", glfw_lib, "vulkan-1", "gdi32", "user32", "shell32"],
                library_dirs=[str(cuda_home / "lib/x64"), str(win_root / "lib")], target_lang="c++")
            for dll in [*(cuda_home / "bin").glob("cudart64_*.dll"), *(win_root / "bin").glob("glfw3.dll")]:
                shutil.copy2(dll, destination / dll.name)
        else:
            self.compiler.link_executable(objects, "instantgs-viewer", str(destination),
                libraries=["cudart", "glfw", "vulkan"], library_dirs=[str(prefix / "lib")],
                extra_postargs=["-Wl,-rpath,$ORIGIN/../../../..", "-pthread"], target_lang="c++")
        shutil.copytree(viewer / "third_party/inter", destination / "fonts", dirs_exist_ok=True)
        shutil.copy(viewer / "third_party/imgui/LICENSE.txt", destination / "ImGui-LICENSE.txt")
        (destination / "shaders").mkdir(exist_ok=True)
        search_path = f"{win_root / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}" if IS_WINDOWS else None
        glslang = shutil.which("glslang", path=search_path)
        glslc = None if glslang else shutil.which("glslc", path=search_path)
        compiler = [glslc] if glslc else [glslang or "glslang", "-V"]
        for path in viewer.glob("shaders/*"):
            subprocess.run([*compiler, path, "-o", destination / f"shaders/{path.name}.spv"], check=True)


package, viewer = Path("instantgs"), Path("viewer")
context_source, loader_source = package / "interface/context.cpp", package / "interface/image_loader.cpp"
files = [*package.rglob("*"), *viewer.glob("*"), *viewer.glob("third_party/**/*")]
# Ninja starts jobs in this order: the CUDA files take longest.
sources = sorted((str(path) for path in files
                  if path.suffix in {".cpp", ".cu"} and path not in (context_source, loader_source)),
                 key=lambda path: (path.endswith(".cpp"), path))
headers = sorted(str(path) for path in files if path.suffix in {".h", ".cuh"})
no_half = ("__CUDA_NO_HALF_OPERATORS__", "__CUDA_NO_HALF_CONVERSIONS__",
           "__CUDA_NO_BFLOAT16_CONVERSIONS__", "__CUDA_NO_HALF2_OPERATORS__")
include_dirs = [str(here / path) for path in (package, viewer, viewer / "third_party/imgui")]
define_macros = [("GLFW_INCLUDE_NONE", None), ("IMGUI_IMPL_GLFW_DISABLE_X11", None)]
if IS_WINDOWS:
    glfw_lib = "glfw3dll" if (win_root / "lib/glfw3dll.lib").is_file() else "glfw3"
    if glfw_lib == "glfw3dll":
        define_macros.append(("GLFW_DLL", None))
    include_dirs.append(str(win_root / "include"))
    host_flags = ("/O2", "/GL-", "/EHsc", "/utf-8", "/std:c++20", "/permissive-", "/Zc:__cplusplus",
                  "/D_USE_MATH_DEFINES", "/DNOMINMAX", "/DWIN32_LEAN_AND_MEAN", "/wd4244", "/wd4267",
                  *(f"/D{m}" for m in no_half))
    nvcc_flags = ["-O3", "-allow-unsupported-compiler",
                  *(a for f in host_flags if not f.startswith(("/GL", "/std:")) for a in ("-Xcompiler", f))]
    lib_dir, context_libs, loader_flags = str(win_root / "lib"), [], [*host_flags, "/arch:AVX2"]
    cli_args = {"entry_points": {"console_scripts": ["instantgs-viewer=instantgs._viewer:main"]}}
else:
    host_flags = ("-O3", *(f"-D{m}" for m in no_half), "-ffp-contract=off")
    nvcc_flags = ["-O3"]
    lib_dir, context_libs, loader_flags = str(prefix / "lib"), ["dl"], list(host_flags)
    cli_args = {"scripts": ["viewer/instantgs-viewer"]}

extension = CUDAExtension(name="_instantgs", sources=sources,
    include_dirs=include_dirs, define_macros=define_macros,
    depends=headers, extra_compile_args={"nvcc": nvcc_flags, "cxx": list(host_flags)})
context = Extension("instantgs_cuda_context", sources=[str(context_source)], language="c++",
                    include_dirs=list(extension.include_dirs), libraries=context_libs, extra_compile_args=list(host_flags))
image_loader = Extension("instantgs_image_loader", sources=[str(loader_source)], language="c++",
                         include_dirs=list(extension.include_dirs), library_dirs=[lib_dir],
                         libraries=["jpeg", "deflate"], extra_compile_args=loader_flags)
setup(name="instantgs", packages=["instantgs"],
      ext_modules=[extension, context, image_loader], **cli_args,
      cmdclass={"build_ext": BuildWithViewer})
