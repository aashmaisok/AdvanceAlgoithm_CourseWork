# Advanced Algorithms Coursework

Five self-contained Python scripts covering data structures, graph
algorithms, algorithmic problem-solving strategies, NP-hard heuristics,
and concurrent programming. Each script runs standalone, prints a
demo/benchmark to the console, and saves its result graphs as `.png`
files in the same folder.

## Requirements

- Python 3.8+
- `matplotlib`
- `networkx` (Task 2 only)

Install everything with:

```bash
pip3 install matplotlib networkx --break-system-packages
```

(Drop `--break-system-packages` if you're using a virtual environment.)

## Repository layout

```
AdvanceCW/
├── Task1.py   # Advanced data structures
├── Task2.py   # Graph algorithms and pathfinding
├── task3.py   # Algorithmic strategies (DP / Greedy / Backtracking)
├── task4.py   # NP-hard problem and heuristics
├── task5.py   # Concurrent programming
└── *.png      # Generated output graphs
```

## Task 1 — Advanced Data Structures (`Task1.py`)

Implements a Binary Search Tree, AVL Tree, Min-Heap, and Hash Table
(open addressing), then benchmarks them against each other.

Run:
```bash
python3 Task1.py
```

Produces:
- `task1_insertion.png` — insertion time vs. dataset size
- `task1_search.png` — search/pop time vs. dataset size
- `task1_height_comparison.png` — BST vs. AVL height, random vs. sorted insert order

## Task 2 — Graph Algorithms and Pathfinding (`Task2.py`)

Implements Dijkstra's algorithm, Prim's MST, and Bellman-Ford (with
negative-cycle detection) on a weighted transportation-network graph.

Run:
```bash
python3 Task2.py
```

On execution it will:
1. Print a functional demo of all three algorithms on small graphs.
2. Run a full benchmark (sparse vs. dense graphs, V = 50/100/200/400) and save runtime graphs.
3. Generate a step-by-step visualisation of Dijkstra's execution.

Produces: `task2_dijkstra_runtime.png`, `task2_prim_runtime.png`,
`task2_bellman_runtime.png`, `task2_dijkstra_steps.png`, plus
supplementary graph/tree visualisations (`task2_prim.png`,
`task2_prim_mst.png`, `task2_dijkstra_tree.png`, `task2_dijkstra_bf.png`).

## Task 3 — Algorithmic Strategies (`task3.py`)

Compares three problem-solving strategies against brute-force baselines:
- **Dynamic Programming** — Weighted Job Scheduling with time windows
- **Greedy** — Minimum Number of Platforms
- **Backtracking** — Knight's Tour (with and without Warnsdorff pruning)

Run:
```bash
python3 task3.py
```

Produces:
- `task3_knights_tour_pruning.png` — nodes explored, with vs. without pruning (log scale)
- `task3_dp_vs_bruteforce.png` — DP vs. brute-force runtime scaling
- `task3_greedy_vs_bruteforce.png` — Greedy vs. exact brute-force runtime scaling

## Task 4 — NP-Hard Problem and Heuristics (`task4.py`)

Chosen problem: **Multi-dimensional Bin Packing** (items with CPU and
RAM demands, packed into the minimum number of capacity-constrained
bins). Implements two heuristics:
1. **Greedy construction** — First-Fit Decreasing
2. **Local search** — hill climbing with relocate/swap moves

Run:
```bash
python3 task4.py
```

Produces:
- `task4_solution_quality.png` — bins used, Greedy vs. Local Search
- `task4_runtime.png` — runtime, Greedy vs. Local Search

## Task 5 — Concurrent Programming (`task5.py`)

Implements a **parallel merge sort** over the city dataset from Task 1
(sorting cities by population), using `multiprocessing` (rather than
`threading`) to bypass Python's GIL and achieve genuine parallelism.
A shared counter protected by a `multiprocessing.Lock` tracks
completed chunks as a demonstration of a critical section.

Run:
```bash
python3 task5.py
```

Produces:
- `task5_speedup_vs_threads.png` — speedup vs. number of worker processes

## Notes

- All scripts use `matplotlib.use("Agg")` where needed so they run
  headlessly (no display required) and save plots directly to disk.
