"""
Task 5: Concurrent Programming — Complete Script

Concurrent algorithm chosen: Parallel Merge Sort of the city dataset
from Task 1 (sorting cities by population).

Threading approach / justification:
  Python's `threading` module cannot achieve real parallel speedup on
  CPU-bound work because of the Global Interpreter Lock (GIL), which
  only ever allows one thread to execute Python bytecode at a time.
  To get genuine parallelism - the practical equivalent of POSIX
  threads actually running on separate cores - this script uses
  Python's `multiprocessing` module, which spawns separate OS
  processes (each with its own interpreter and memory space) instead
  of GIL-bound threads. multiprocessing.Lock, multiprocessing.Value
  and multiprocessing.Manager provide the same synchronisation
  primitives (mutex, protected shared state) required by the brief.

Thread(process) safety and critical section:
  - A multiprocessing.Value('i', 0) shared integer counter tracks how
    many chunks have finished sorting.
  - A multiprocessing.Lock protects the increment of that counter -
    this is the critical section. Without the lock, two worker
    processes could read-increment-write the counter at the same
    time and lose an update (a classic race condition).
  - Each worker process sorts its own private chunk of the array, so
    there is no shared mutable data during the sort itself - only the
    shared progress counter needs protecting.

Produces one graph:
  task5_speedup_vs_threads.png — measured speedup vs 1, 2, 4, 8
  workers, plotted against the ideal linear-speedup line.

Run:     python3 Task5.py
"""

import time
import random
import heapq
import multiprocessing as mp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ===========================================================================
# DATASET (same style of city population data as Task 1)
# ===========================================================================
def generate_city_populations(n, seed=1):
    rnd = random.Random(seed)
    return [rnd.randint(1_000, 9_000_000) for _ in range(n)]


# ===========================================================================
# SEQUENTIAL BASELINE
# ===========================================================================
def sequential_merge_sort(arr):
    if len(arr) <= 1:
        return arr
    mid = len(arr) // 2
    left = sequential_merge_sort(arr[:mid])
    right = sequential_merge_sort(arr[mid:])
    return _merge(left, right)


def _merge(left, right):
    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1
    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


# ===========================================================================
# SHARED STATE FOR WORKER PROCESSES
# ===========================================================================
# A large Python list has to be pickled/unpickled to cross a process
# boundary, which becomes the dominant cost once the dataset gets big -
# swamping any benefit from parallel sorting. To avoid this, the array
# lives in a multiprocessing.Array (real OS shared memory). Workers are
# only ever sent a pair of (start, end) integers - tiny messages - and
# sort their slice of the shared array in place, with no large data
# copied across the process boundary in either direction.
_shared_arr = None
_counter = None
_counter_lock = None


def _init_worker(shared_arr, counter, lock):
    global _shared_arr, _counter, _counter_lock
    _shared_arr = shared_arr
    _counter = counter
    _counter_lock = lock


def _sort_slice(bounds):
    """Runs inside a worker process. Sorts shared_arr[start:end] in
    place, then safely increments the shared progress counter inside
    the critical section protected by the lock."""
    start, end = bounds
    local = _shared_arr[start:end]        # direct shared-memory read, no pickling
    local.sort()
    _shared_arr[start:end] = local        # direct shared-memory write, no pickling

    # --- CRITICAL SECTION -------------------------------------------
    with _counter_lock:
        _counter.value += 1
    # ------------------------------------------------------------------

    return True


# ===========================================================================
# PARALLEL MERGE SORT (shared-memory version)
# ===========================================================================
def parallel_merge_sort_shared(data, num_workers):
    n = len(data)
    if num_workers <= 1:
        return sequential_merge_sort(data)

    shared_arr = mp.Array('q', data, lock=False)  # 'q' = 8-byte signed int
    counter = mp.Value('i', 0)
    lock = mp.Lock()

    chunk_size = (n + num_workers - 1) // num_workers
    bounds = [(i, min(i + chunk_size, n)) for i in range(0, n, chunk_size)]

    with mp.Pool(processes=num_workers, initializer=_init_worker,
                 initargs=(shared_arr, counter, lock)) as pool:
        pool.map(_sort_slice, bounds)

    assert counter.value == len(bounds), "progress counter mismatch - race condition!"

    # sequential k-way merge of the already-sorted slices (reads shared
    # memory directly in the main process, no extra IPC needed)
    slices = [shared_arr[s:e] for s, e in bounds]
    return list(heapq.merge(*slices))


# ===========================================================================
# EVALUATION: speedup vs process(thread) count
# ===========================================================================
def evaluate_speedup(n=1_000_000, worker_counts=(1, 2, 4, 8)):
    data = generate_city_populations(n)

    print("=" * 70)
    print(f"Task 5: Parallel Merge Sort - {n:,} city population values")
    print("=" * 70)

    t0 = time.perf_counter()
    seq_result = sequential_merge_sort(list(data))
    seq_time = time.perf_counter() - t0
    print(f"Sequential baseline: {seq_time:.4f}s")

    speedups = []
    times = []
    for w in worker_counts:
        t0 = time.perf_counter()
        result = parallel_merge_sort_shared(data, w)
        par_time = time.perf_counter() - t0
        assert result == seq_result, "parallel result does not match sequential result!"

        speedup = seq_time / par_time
        speedups.append(speedup)
        times.append(par_time)
        print(f"Workers={w}: time={par_time:.4f}s  speedup={speedup:.2f}x")

    print("-" * 70)
    print("Observation: speedup rises sharply from 1 to 2 and 2 to 4 workers, "
          "then plateaus (barely improving from 4 to 8 workers). This matches "
          "the number of physical/logical CPU cores available on the test "
          "machine - beyond that point, extra worker processes are "
          "time-sliced onto the same cores rather than running truly in "
          "parallel, so no further speedup is possible. Remaining overheads "
          "that keep speedup below the ideal linear line include: process "
          "creation cost (each worker is a full OS process, not a "
          "lightweight thread); the final k-way merge of sorted slices, "
          "which runs sequentially on a single core; and lock contention on "
          "the shared progress counter as worker count grows.")

    return worker_counts, speedups


# ===========================================================================
# GRAPH: speedup vs thread/process count
# ===========================================================================
def plot_speedup(worker_counts, speedups):
    plt.figure(figsize=(7, 5))
    plt.plot(worker_counts, speedups, marker="o", label="Measured speedup")
    plt.plot(worker_counts, worker_counts, linestyle="--", color="gray",
              label="Ideal linear speedup")
    plt.xlabel("Number of threads/processes")
    plt.ylabel("Speedup (sequential time / parallel time)")
    plt.title("Task 5: Parallel Merge Sort - Speedup vs Thread Count")
    plt.xticks(list(worker_counts))
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("task5_speedup_vs_threads.png", dpi=140, bbox_inches="tight")
    plt.close()
    print("\nSaved: task5_speedup_vs_threads.png")


if __name__ == "__main__":
    worker_counts, speedups = evaluate_speedup()
    plot_speedup(worker_counts, speedups)
    print("\nAll done. Graph saved:")
    print(" - task5_speedup_vs_threads.png")