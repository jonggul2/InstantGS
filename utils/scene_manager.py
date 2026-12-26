import os
import re
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from importlib.util import find_spec
from pathlib import Path
from utils.image_prefetch import ImagePrefetch, decode_pool


class SceneManager:
    def __init__(self, jobs, training):
        self.jobs = jobs
        self.training = training
        self.pool = decode_pool()
        self.prefetched = {0: self.start_prefetch(jobs[0])}

    def start_prefetch(self, job):
        prefetch = ImagePrefetch(self.pool, job.resolution)
        cam_extrinsics = prefetch.start(os.path.abspath(job.source_path), job.images) if self.training else None
        return prefetch, cam_extrinsics

    def __iter__(self):
        # A ROCm build keeps PyTorch's default allocator (on ROCm 7.1, PyTorch returns wrong data the first time
        # an expandable segment grows) and has no driver context to retain.
        rocm = rocm_build()
        if not rocm:
            os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
        with ThreadPoolExecutor(max_workers=1) as pool:
            ready = pool.submit((lambda: None) if rocm else retain_cuda_context)
            import torch
            ready.result()
        from utils.general_utils import safe_state

        for index, job in enumerate(self.jobs):
            if index:
                from instantgs import device

                torch.cuda.synchronize()
                device.reset_rasterizer_state()
            self.index = index
            self.prefetch, self.cam_extrinsics = self.prefetched.pop(index, None) or self.start_prefetch(job)
            safe_state(job.quiet)
            yield job

    def prefetch_next(self):
        if self.index + 1 < len(self.jobs):
            with suppress(Exception):
                self.prefetched[self.index + 1] = self.start_prefetch(self.jobs[self.index + 1])


def rocm_build():
    """True when PyTorch is a ROCm build. Read from torch/version.py, so torch itself is not imported yet."""
    spec = find_spec("torch")
    if spec is None or spec.origin is None:
        return False  # importing torch reports what is missing
    version = Path(spec.origin).with_name("version.py").read_text()
    return re.search(r"^hip\b[^=]*=\s*['\"]", version, re.MULTILINE) is not None


def retain_cuda_context():
    import instantgs_cuda_context

    instantgs_cuda_context.retain_cuda_context(0)
