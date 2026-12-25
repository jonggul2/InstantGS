import errno
import os
import sys


CFG_ARGS_FILENAME = "config.json"
POINT_CLOUD_DIR = "point_cloud"

# Read once, when NumPy loads: OpenBLAS threads stall while the decode processes fill the cores.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")


def point_cloud_path(model_path, iteration):
    return os.path.join(model_path, POINT_CLOUD_DIR, f"iteration_{iteration}", "point_cloud.ply")


def search_for_max_iteration(model_path):
    root = os.path.join(model_path, POINT_CLOUD_DIR)
    prefix = "iteration_"
    names = os.listdir(root) if os.path.isdir(root) else []
    iterations = [int(suffix) for name in names if name.startswith(prefix)
                  and (suffix := name.removeprefix(prefix)).isdecimal()
                  and os.path.isfile(point_cloud_path(model_path, int(suffix)))]
    if not iterations:
        raise FileNotFoundError(errno.ENOENT, "No saved Gaussian checkpoint", root)
    return max(iterations)


def cpu_count():
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def worker_count(jobs):
    return max(1, min(cpu_count(), jobs))


def exit_process():
    sys.stdout.flush()
    os._exit(0)
