import ctypes
import errno
import math
import mmap
import multiprocessing
import os
import shutil
import signal
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, wait
from functools import lru_cache
from multiprocessing import get_context
import numpy as np
from PIL import Image

IS_WINDOWS = sys.platform == "win32"
if IS_WINDOWS and os.path.isdir(dll_dir := os.path.join(sys.prefix, "Library", "bin")):
    os.add_dll_directory(dll_dir)

from instantgs_image_loader import decode_image
from utils.colmap import read_extrinsics_binary, sparse_directory
from utils.system_utils import cpu_count


def decode_pool():
    if IS_WINDOWS:
        pool = ThreadPoolExecutor(max_workers=cpu_count())
        pool.submit(int)
        return pool
    pool = ProcessPoolExecutor(max_workers=cpu_count(), mp_context=get_context("fork"),
                               initializer=decode_worker_init)
    pool.submit(int)
    return pool


def decode_worker_init():
    ctypes.CDLL(None).prctl(1, signal.SIGKILL, 0, 0, 0)
    if os.getppid() != multiprocessing.parent_process().pid:
        os._exit(0)


def image_shape(size, resolution):
    width, height = size
    if resolution in (1, 2, 4, 8):
        return 3, max(1, round(height / resolution)), max(1, round(width / resolution))
    scale = width / resolution if resolution != -1 else max(1, width / 1600)
    return 3, max(1, int(height / scale)), int(width / scale)


def decode_rgb(image, output):
    if not decode_image(np.fromfile(image.filename, np.uint8), output):
        output[:] = np.asarray(image.convert("RGB").resize(output.shape[:0:-1])).transpose(2, 0, 1)


@lru_cache(maxsize=1)
def shared_block(descriptor_path, inode):
    descriptor = os.open(descriptor_path, os.O_RDWR)
    block = mmap.mmap(descriptor, 0)
    os.close(descriptor)
    return block


def decode_worker(block, index, path, size, resolution):
    with Image.open(path) as image:
        if image.size != size:
            return False
        shape = image_shape(size, resolution)
        buf = block if IS_WINDOWS else shared_block(*block)
        decode_rgb(image, np.ndarray(shape, np.uint8, buffer=buf, offset=index * math.prod(shape)))
    return True


class ImagePrefetch:
    def __init__(self, pool, resolution):
        self.pool = pool
        self.resolution = resolution
        self.pending = {}

    def start(self, source, images):
        cam_extrinsics = read_extrinsics_binary(os.path.join(sparse_directory(source), "images.bin"))
        self.decode(os.path.join(source, images), [extr.name for extr in cam_extrinsics.values()])
        return cam_extrinsics

    def decode(self, folder, names):
        paths = sorted({os.path.join(folder, name) for name in names})
        if not paths:
            return
        with Image.open(paths[0]) as image:
            size = image.size
        self.shape = image_shape(size, self.resolution)
        needed = len(paths) * math.prod(self.shape)
        if IS_WINDOWS:
            self.file = None
            self.block = block = mmap.mmap(-1, needed)
        else:
            folder = "/dev/shm"
            free = shutil.disk_usage(folder).free
            if needed > free:
                raise OSError(errno.ENOSPC, f"Free space must be at least {needed} bytes, got {free}", folder)
            self.file = tempfile.TemporaryFile(dir=folder)
            self.file.truncate(needed)
            self.block = mmap.mmap(self.file.fileno(), 0)
            block = f"/proc/{os.getpid()}/fd/{self.file.fileno()}", os.fstat(self.file.fileno()).st_ino
        for index, path in enumerate(paths):
            self.pending[path] = index, self.pool.submit(decode_worker, block, index, path, size, self.resolution)

    def take(self, path):
        index, future = self.pending[path]
        if not future.result():
            return None
        return np.ndarray(self.shape, np.uint8, buffer=self.block, offset=index * math.prod(self.shape))

    def close(self):
        if self.pending:
            wait([future for _, future in self.pending.values()])
            self.block.close()
            if self.file is not None:
                self.file.close()
