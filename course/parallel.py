"""Execute independent study units while preserving a stable result order."""
from concurrent.futures import ProcessPoolExecutor
import multiprocessing


def run_units(function, tasks, jobs):
    if jobs == 1:
        yield from map(function, tasks)
        return
    # Spawn keeps PyTorch state isolated between model training processes.
    with ProcessPoolExecutor(max_workers=jobs, mp_context=multiprocessing.get_context("spawn")) as pool:
        yield from pool.map(function, tasks, chunksize=1)
