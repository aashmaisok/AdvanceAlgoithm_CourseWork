"""
Task 3: Algorithmic Strategies for Complex Problems — Complete Script
(with graphs)

Chosen problems:
  Dynamic Programming : Weighted Job Scheduling with time windows
  Greedy               : Minimum Number of Platforms
  Backtracking          : Knight's Tour

Produces 3 graphs:
  1. task3_knights_tour_pruning.png — nodes explored with vs without
     Warnsdorff pruning (log scale)
  2. task3_dp_vs_bruteforce.png — DP vs brute-force runtime as number
     of jobs grows (shows polynomial vs exponential scaling)
  3. task3_greedy_vs_bruteforce.png — Greedy vs exact brute-force runtime
     as number of trains grows (shows O(n log n) vs O(n^2) scaling)

Install: pip3 install matplotlib --break-system-packages
Run:     python3 Task3_with_graphs.py
"""

from bisect import bisect_right
import time
import random
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ===========================================================================
# 1. DYNAMIC PROGRAMMING: Weighted Job Scheduling
# ===========================================================================
def weighted_job_scheduling(jobs):
    jobs = sorted(jobs, key=lambda j: j[1])
    n = len(jobs)
    ends = [j[1] for j in jobs]

    def last_non_conflict(i):
        idx = bisect_right(ends, jobs[i][0]) - 1
        return idx

    dp = [0] * (n + 1)
    choice = [False] * (n + 1)

    for i in range(1, n + 1):
        job = jobs[i - 1]
        incl_profit = job[2]
        k = last_non_conflict(i - 1)
        if k >= 0:
            incl_profit += dp[k + 1]
        if incl_profit > dp[i - 1]:
            dp[i] = incl_profit
            choice[i] = True
        else:
            dp[i] = dp[i - 1]
            choice[i] = False

    chosen = []
    i = n
    while i > 0:
        if choice[i]:
            chosen.append(jobs[i - 1])
            k = last_non_conflict(i - 1)
            i = k + 1
        else:
            i -= 1
    chosen.reverse()
    return dp[n], chosen


def weighted_job_scheduling_bruteforce(jobs):
    n = len(jobs)
    best = 0
    best_subset = []

    def overlaps(a, b):
        return a[0] < b[1] and b[0] < a[1]

    def backtrack(i, chosen, profit):
        nonlocal best, best_subset
        if i == n:
            if profit > best:
                best = profit
                best_subset = list(chosen)
            return
        backtrack(i + 1, chosen, profit)
        if all(not overlaps(jobs[i], c) for c in chosen):
            chosen.append(jobs[i])
            backtrack(i + 1, chosen, profit + jobs[i][2])
            chosen.pop()

    backtrack(0, [], 0)
    return best, best_subset


# ===========================================================================
# 2. GREEDY: Minimum Number of Platforms
# ===========================================================================
def min_platforms(arrivals, departures):
    arr = sorted(arrivals)
    dep = sorted(departures)
    n = len(arr)
    platforms_needed, max_platforms = 0, 0
    i = j = 0
    while i < n and j < n:
        if arr[i] <= dep[j]:
            platforms_needed += 1
            i += 1
            max_platforms = max(max_platforms, platforms_needed)
        else:
            platforms_needed -= 1
            j += 1
    return max_platforms


def min_platforms_exact_bruteforce(arrivals, departures):
    n = len(arrivals)
    max_overlap = 0
    for i in range(n):
        overlap = 0
        for j in range(n):
            if arrivals[i] <= departures[j] and arrivals[j] <= departures[i]:
                overlap += 1
        max_overlap = max(max_overlap, overlap)
    return max_overlap


# ===========================================================================
# 3. BACKTRACKING: Knight's Tour
# ===========================================================================
MOVES = [(1, 2), (2, 1), (2, -1), (1, -2),
         (-1, -2), (-2, -1), (-2, 1), (-1, 2)]


def knights_tour(n, start=(0, 0), use_pruning=True):
    board = [[-1] * n for _ in range(n)]
    board[start[0]][start[1]] = 0
    nodes_explored = [0]

    def degree(pos):
        r, c = pos
        count = 0
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and board[nr][nc] == -1:
                count += 1
        return count

    def next_moves(pos):
        r, c = pos
        candidates = []
        for dr, dc in MOVES:
            nr, nc = r + dr, c + dc
            if 0 <= nr < n and 0 <= nc < n and board[nr][nc] == -1:
                candidates.append((nr, nc))
        if use_pruning:
            candidates.sort(key=degree)
        return candidates

    def backtrack(pos, move_count):
        nodes_explored[0] += 1
        if move_count == n * n:
            return True
        for nxt in next_moves(pos):
            r, c = nxt
            board[r][c] = move_count
            if backtrack(nxt, move_count + 1):
                return True
            board[r][c] = -1
        return False

    success = backtrack(start, 1)
    return board, success, nodes_explored[0]


# ===========================================================================
# DEMOS (text output)
# ===========================================================================
def demo_dynamic_programming():
    print("=" * 70)
    print("1. DYNAMIC PROGRAMMING: Weighted Job Scheduling")
    print("=" * 70)
    jobs = [(1, 3, 50), (3, 5, 20), (6, 19, 100), (2, 100, 200), (2, 4, 30)]
    print("Jobs (start, end, profit):", jobs)
    dp_profit, dp_chosen = weighted_job_scheduling(jobs)
    bf_profit, bf_chosen = weighted_job_scheduling_bruteforce(jobs)
    print(f"\nDP result:          max profit = {dp_profit}, jobs = {dp_chosen}")
    print(f"Brute-force result:  max profit = {bf_profit}, jobs = {bf_chosen}")
    assert dp_profit == bf_profit
    print("Verified: DP matches exhaustive brute-force search exactly.")


def demo_greedy():
    print("\n" + "=" * 70)
    print("2. GREEDY: Minimum Number of Platforms")
    print("=" * 70)
    arrivals = [900, 940, 950, 1100, 1500, 1800]
    departures = [910, 1200, 1120, 1130, 1900, 2000]
    greedy_result = min_platforms(arrivals, departures)
    exact_result = min_platforms_exact_bruteforce(arrivals, departures)
    print(f"Greedy result:       {greedy_result} platforms")
    print(f"Exact brute-force:   {exact_result} platforms")
    assert greedy_result == exact_result
    print("Verified: greedy result matches the exact answer.")


def demo_backtracking():
    print("\n" + "=" * 70)
    print("3. BACKTRACKING: Knight's Tour")
    print("=" * 70)
    for n in [5, 6]:
        _, success_p, nodes_p = knights_tour(n, use_pruning=True)
        _, success_np, nodes_np = knights_tour(n, use_pruning=False)
        print(f"{n}x{n}: WITH pruning nodes={nodes_p}  WITHOUT pruning nodes={nodes_np}")


# ===========================================================================
# GRAPH 1: Knight's Tour — pruning effect on nodes explored
# ===========================================================================
def plot_pruning_effect():
    print("\n--- Generating Graph 1: pruning effect on Knight's Tour ---")
    sizes = [5, 6]  # 7x7+ without pruning becomes extremely slow — kept small intentionally
    nodes_with = []
    nodes_without = []

    for n in sizes:
        _, _, np_ = knights_tour(n, use_pruning=True)
        _, _, nnp = knights_tour(n, use_pruning=False)
        nodes_with.append(np_)
        nodes_without.append(nnp)
        print(f"  {n}x{n}: with pruning={np_}, without pruning={nnp}")

    x = range(len(sizes))
    width = 0.35
    plt.figure(figsize=(7, 5))
    plt.bar([i - width/2 for i in x], nodes_with, width, label="With Warnsdorff pruning")
    plt.bar([i + width/2 for i in x], nodes_without, width, label="Without pruning")
    plt.yscale("log")
    plt.xticks(list(x), [f"{n}x{n}" for n in sizes])
    plt.xlabel("Board size")
    plt.ylabel("Nodes explored (log scale)")
    plt.title("Task 3: Knight's Tour — Effect of Pruning on Search Space")
    plt.legend()
    plt.grid(True, alpha=0.3, axis="y")
    plt.savefig("task3_knights_tour_pruning.png", dpi=140, bbox_inches="tight")
    plt.close()
    print("Saved: task3_knights_tour_pruning.png")


# ===========================================================================
# GRAPH 2: DP vs brute-force runtime as job count grows
# ===========================================================================
def plot_dp_vs_bruteforce():
    print("\n--- Generating Graph 2: DP vs brute-force runtime ---")
    job_counts = [5, 10, 15, 18, 20]  # brute force becomes too slow beyond ~20
    dp_times = []
    bf_times = []

    for n in job_counts:
        rnd = random.Random(7)
        jobs = []
        for _ in range(n):
            s = rnd.randint(0, 50)
            e = s + rnd.randint(1, 20)
            p = rnd.randint(10, 100)
            jobs.append((s, e, p))

        t0 = time.perf_counter()
        weighted_job_scheduling(jobs)
        dp_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        weighted_job_scheduling_bruteforce(jobs)
        bf_times.append(time.perf_counter() - t0)

        print(f"  n={n}: DP={dp_times[-1]:.6f}s  BruteForce={bf_times[-1]:.6f}s")

    plt.figure(figsize=(7, 5))
    plt.plot(job_counts, dp_times, marker="o", label="Dynamic Programming O(n log n)")
    plt.plot(job_counts, bf_times, marker="s", label="Brute Force O(2^n)")
    plt.yscale("log")
    plt.xlabel("Number of jobs (n)")
    plt.ylabel("Runtime in seconds (log scale)")
    plt.title("Task 3: DP vs Brute Force — Weighted Job Scheduling")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("task3_dp_vs_bruteforce.png", dpi=140, bbox_inches="tight")
    plt.close()
    print("Saved: task3_dp_vs_bruteforce.png")


# ===========================================================================
# GRAPH 3: Greedy vs exact brute-force runtime as train count grows
# ===========================================================================
def plot_greedy_vs_bruteforce():
    print("\n--- Generating Graph 3: Greedy vs brute-force runtime (Min Platforms) ---")
    train_counts = [50, 200, 500, 1000, 2000, 4000]
    greedy_times = []
    bf_times = []

    for n in train_counts:
        rnd = random.Random(11)
        arrivals = []
        departures = []
        for _ in range(n):
            a = rnd.randint(0, 2359)
            d = a + rnd.randint(1, 300)
            arrivals.append(a)
            departures.append(d)

        t0 = time.perf_counter()
        min_platforms(arrivals, departures)
        greedy_times.append(time.perf_counter() - t0)

        t0 = time.perf_counter()
        min_platforms_exact_bruteforce(arrivals, departures)
        bf_times.append(time.perf_counter() - t0)

        print(f"  n={n}: Greedy={greedy_times[-1]:.6f}s  BruteForce={bf_times[-1]:.6f}s")

    plt.figure(figsize=(7, 5))
    plt.plot(train_counts, greedy_times, marker="o", label="Greedy (sort-and-sweep) O(n log n)")
    plt.plot(train_counts, bf_times, marker="s", label="Exact Brute Force O(n^2)")
    plt.yscale("log")
    plt.xlabel("Number of trains (n)")
    plt.ylabel("Runtime in seconds (log scale)")
    plt.title("Task 3: Greedy vs Brute Force — Minimum Number of Platforms")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("task3_greedy_vs_bruteforce.png", dpi=140, bbox_inches="tight")
    plt.close()
    print("Saved: task3_greedy_vs_bruteforce.png")


if __name__ == "__main__":
    demo_dynamic_programming()
    demo_greedy()
    demo_backtracking()
    plot_pruning_effect()
    plot_dp_vs_bruteforce()
    plot_greedy_vs_bruteforce()
    print("\nAll done. Graphs saved:")
    print(" - task3_knights_tour_pruning.png")
    print(" - task3_dp_vs_bruteforce.png")
    print(" - task3_greedy_vs_bruteforce.png")