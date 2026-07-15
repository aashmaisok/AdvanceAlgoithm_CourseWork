"""
Task 2: Graph Algorithms and Pathfinding for a transportation network.
Implements: Dijkstra, Prim's MST, Bellman-Ford (+ negative cycle detection).

Running this file will:
  1. Print a functional demo (Dijkstra, Prim, Bellman-Ford on small graphs).
  2. Run the full benchmark (sparse vs dense, V = 50/100/200/400) + save:
       - task2_dijkstra_runtime.png (Dijkstra runtime, sparse vs dense)
       - task2_prim_runtime.png     (Prim runtime, sparse vs dense)
       - task2_bellman_runtime.png  (Bellman-Ford runtime, sparse vs dense)
  3. Generate a step-by-step visualisation (satisfies the brief's explicit
     "visualisations of algorithm execution" requirement):
       - task2_dijkstra_steps.png

Install: pip install matplotlib networkx
Run:     python task2.py
"""

import heapq
import random
import time
import matplotlib.pyplot as plt
import networkx as nx


class Graph:
    """Weighted directed graph using an adjacency list: {u: [(v, w), ...]}."""

    def __init__(self, directed=True):
        self.adj = {}
        self.directed = directed

    def add_vertex(self, v):
        self.adj.setdefault(v, [])

    def add_edge(self, u, v, w):
        self.add_vertex(u)
        self.add_vertex(v)
        self.adj[u].append((v, w))
        if not self.directed:
            self.adj[v].append((u, w))

    def vertices(self):
        return list(self.adj.keys())

    def edges(self):
        result = []
        for u in self.adj:
            for v, w in self.adj[u]:
                result.append((u, v, w))
        return result

    def num_edges(self):
        return sum(len(v) for v in self.adj.values())


def generate_random_graph(n, density="sparse", directed=True, seed=None, negative=False):
    """density: 'sparse' -> ~2n edges, 'dense' -> ~n^2/4 edges."""
    rng = random.Random(seed)
    g = Graph(directed=directed)
    for i in range(n):
        g.add_vertex(i)
    if density == "sparse":
        target_edges = min(2 * n, n * (n - 1))
    else:
        target_edges = min(n * n // 4, n * (n - 1))
    existing = set()
    attempts = 0
    while len(existing) < target_edges and attempts < target_edges * 10:
        attempts += 1
        u, v = rng.randrange(n), rng.randrange(n)
        if u == v or (u, v) in existing:
            continue
        w = rng.randint(-5, 20) if negative else rng.randint(1, 50)
        g.add_edge(u, v, w)
        existing.add((u, v))
    return g


# ---------------------------------------------------------------------------
# Dijkstra's algorithm - single-source shortest path, non-negative weights
# ---------------------------------------------------------------------------
def dijkstra(g: Graph, source):
    dist = {v: float('inf') for v in g.adj}
    prev = {v: None for v in g.adj}
    dist[source] = 0
    pq = [(0, source)]
    visited = set()
    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        for v, w in g.adj[u]:
            if w < 0:
                raise ValueError("Dijkstra requires non-negative edge weights")
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, prev


def dijkstra_steps(g: Graph, source):
    """Same as dijkstra but records the order vertices are finalised in (for visualisation)."""
    dist = {v: float('inf') for v in g.adj}
    prev = {v: None for v in g.adj}
    dist[source] = 0
    pq = [(0, source)]
    visited = set()
    order = []
    while pq:
        d, u = heapq.heappop(pq)
        if u in visited:
            continue
        visited.add(u)
        order.append(u)
        for v, w in g.adj[u]:
            nd = d + w
            if nd < dist[v]:
                dist[v] = nd
                prev[v] = u
                heapq.heappush(pq, (nd, v))
    return dist, prev, order


# ---------------------------------------------------------------------------
# Prim's algorithm - Minimum Spanning Tree (undirected graphs)
# ---------------------------------------------------------------------------
def prim_mst(g: Graph, source=None):
    vertices = g.vertices()
    if not vertices:
        return [], 0
    if source is None:
        source = vertices[0]
    visited = {source}
    heap = [(w, source, v) for v, w in g.adj[source]]
    heapq.heapify(heap)
    mst_edges = []
    total_weight = 0
    while heap and len(visited) < len(vertices):
        w, u, v = heapq.heappop(heap)
        if v in visited:
            continue
        visited.add(v)
        mst_edges.append((u, v, w))
        total_weight += w
        for nv, nw in g.adj[v]:
            if nv not in visited:
                heapq.heappush(heap, (nw, v, nv))
    return mst_edges, total_weight


# ---------------------------------------------------------------------------
# Bellman-Ford - handles negative weights, detects negative cycles
# ---------------------------------------------------------------------------
def bellman_ford(g: Graph, source):
    dist = {v: float('inf') for v in g.adj}
    prev = {v: None for v in g.adj}
    dist[source] = 0
    edges = g.edges()
    V = len(g.adj)

    for _ in range(V - 1):
        updated = False
        for u, v, w in edges:
            if dist[u] != float('inf') and dist[u] + w < dist[v]:
                dist[v] = dist[u] + w
                prev[v] = u
                updated = True
        if not updated:
            break

    negative_cycle = False
    for u, v, w in edges:
        if dist[u] != float('inf') and dist[u] + w < dist[v]:
            negative_cycle = True
            break

    return dist, prev, negative_cycle


# ---------------------------------------------------------------------------
# PART A: Functional demo
# ---------------------------------------------------------------------------
def run_demo():
    print("=" * 60)
    print("PART A: FUNCTIONAL DEMO")
    print("=" * 60)

    print("\n--- Dijkstra demo (sparse random graph, 15 vertices) ---")
    g = generate_random_graph(15, density="sparse", directed=True, seed=1)
    dist, prev = dijkstra(g, 0)
    for v in sorted(dist):
        print(f"  dist[0 -> {v}] = {dist[v]}")

    print("\n--- Prim's MST demo (undirected graph, 10 vertices) ---")
    gu = generate_random_graph(10, density="dense", directed=False, seed=2)
    mst_edges, total = prim_mst(gu, 0)
    for u, v, w in mst_edges:
        print(f"  edge {u} - {v} (weight {w})")
    print(f"  Total MST weight: {total}")

    print("\n--- Bellman-Ford demo (with negative weights, no cycle) ---")
    gn = generate_random_graph(8, density="sparse", seed=3, negative=True)
    dist2, prev2, neg = bellman_ford(gn, 0)
    print(f"  Negative cycle detected: {neg}")
    for v in sorted(dist2):
        print(f"  dist[0 -> {v}] = {dist2[v]}")

    print("\n--- Bellman-Ford demo (forced negative cycle) ---")
    gc = Graph()
    gc.add_edge(0, 1, 1)
    gc.add_edge(1, 2, -3)
    gc.add_edge(2, 0, 1)
    d, p, neg2 = bellman_ford(gc, 0)
    print(f"  Negative cycle detected: {neg2}  (expected: True)")
    print()


# ---------------------------------------------------------------------------
# PART B: Benchmark (sparse vs dense) + THREE separate runtime figures
# ---------------------------------------------------------------------------
def run_benchmark_and_plot():
    print("=" * 60)
    print("PART B: BENCHMARK (sparse vs dense, V = 50/100/200/400) + FIGURES")
    print("=" * 60)

    sizes = [50, 100, 200, 400]
    results = []

    for n in sizes:
        for density in ["sparse", "dense"]:
            g = generate_random_graph(n, density=density, directed=True, seed=1)
            gu = generate_random_graph(n, density=density, directed=False, seed=2)

            t0 = time.perf_counter()
            dijkstra(g, 0)
            dij_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            prim_mst(gu, 0)
            prim_time = time.perf_counter() - t0

            t0 = time.perf_counter()
            bellman_ford(g, 0)
            bf_time = time.perf_counter() - t0

            results.append((n, g.num_edges(), density, dij_time, prim_time, bf_time))
            print(f"n={n} density={density} E={g.num_edges()}: "
                  f"Dijkstra={dij_time:.4f}s  Prim={prim_time:.4f}s  BellmanFord={bf_time:.4f}s")

    sparse = [r for r in results if r[2] == "sparse"]
    dense = [r for r in results if r[2] == "dense"]

    # ---- Figure 1: Dijkstra Runtime ----
    plt.figure(figsize=(7, 5))
    plt.plot([r[0] for r in sparse], [r[3] for r in sparse], marker='o', label="Dijkstra (sparse)")
    plt.plot([r[0] for r in dense], [r[3] for r in dense], marker='o', label="Dijkstra (dense)")
    plt.xlabel("Number of vertices (V)"); plt.ylabel("Time (s)")
    plt.title("Task 2: Dijkstra's Runtime, Sparse vs Dense")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("task2_dijkstra_runtime.png", dpi=140)
    print("\nSaved: task2_dijkstra_runtime.png")

    # ---- Figure 2: Prim's Runtime ----
    plt.figure(figsize=(7, 5))
    plt.plot([r[0] for r in sparse], [r[4] for r in sparse], marker='o', label="Prim (sparse)")
    plt.plot([r[0] for r in dense], [r[4] for r in dense], marker='o', label="Prim (dense)")
    plt.xlabel("Number of vertices (V)"); plt.ylabel("Time (s)")
    plt.title("Task 2: Prim's MST Runtime, Sparse vs Dense")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("task2_prim_runtime.png", dpi=140)
    print("Saved: task2_prim_runtime.png")

    # ---- Figure 3: Bellman-Ford Runtime ----
    plt.figure(figsize=(7, 5))
    plt.plot([r[0] for r in sparse], [r[5] for r in sparse], marker='o', label="Bellman-Ford (sparse)")
    plt.plot([r[0] for r in dense], [r[5] for r in dense], marker='o', label="Bellman-Ford (dense)")
    plt.xlabel("Number of vertices (V)"); plt.ylabel("Time (s)")
    plt.title("Task 2: Bellman-Ford Runtime, Sparse vs Dense")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("task2_bellman_runtime.png", dpi=140)
    print("Saved: task2_bellman_runtime.png")


# ---------------------------------------------------------------------------
# PART C: Step-by-step Dijkstra visualisation
# (satisfies the brief's "visualisations of algorithm execution" requirement)
# ---------------------------------------------------------------------------
def run_dijkstra_visualisation():
    print("\n" + "=" * 60)
    print("PART C: STEP-BY-STEP DIJKSTRA VISUALISATION")
    print("=" * 60)

    g = Graph(directed=True)
    edges = [
        (0, 1, 4), (0, 2, 1), (2, 1, 2), (1, 3, 1),
        (2, 3, 5), (3, 4, 3), (2, 4, 8), (1, 4, 6),
    ]
    for u, v, w in edges:
        g.add_edge(u, v, w)

    dist, prev, order = dijkstra_steps(g, 0)

    G = nx.DiGraph()
    for u, v, w in edges:
        G.add_edge(u, v, weight=w)
    pos = nx.spring_layout(G, seed=3)

    fig, axes = plt.subplots(1, len(order), figsize=(4 * len(order), 4))
    if len(order) == 1:
        axes = [axes]

    for i, finalized_node in enumerate(order):
        ax = axes[i]
        finalized_so_far = set(order[:i + 1])
        colors = ["#4CAF50" if n in finalized_so_far else "#BBDEFB" for n in G.nodes()]
        nx.draw(G, pos, ax=ax, with_labels=True, node_color=colors, node_size=500,
                font_weight='bold', arrows=True)
        labels = nx.get_edge_attributes(G, 'weight')
        nx.draw_networkx_edge_labels(G, pos, edge_labels=labels, ax=ax, font_size=8)
        ax.set_title(f"Step {i+1}: finalize {finalized_node}\ndist={dist[finalized_node]}")

    fig.suptitle("Dijkstra's Algorithm - Step-by-Step Shortest Path Tree Construction", fontsize=13)
    plt.tight_layout()
    plt.savefig("task2_dijkstra_steps.png", dpi=130)
    print("Saved: task2_dijkstra_steps.png")

    print("\nFinal shortest distances from source:")
    for v in sorted(dist):
        print(f"  dist[0 -> {v}] = {dist[v]}")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    run_demo()
    run_benchmark_and_plot()
    run_dijkstra_visualisation()
    plt.show()