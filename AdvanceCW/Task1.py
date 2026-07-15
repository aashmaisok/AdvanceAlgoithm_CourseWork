"""
Task 1: Advanced Data Structures — Complete Script
Implements BST, AVL Tree, Min-Heap, Hash Table, benchmarks them,
and produces 3 graphs:
  1. Insertion time vs dataset size
  2. Search/pop time vs dataset size
  3. BST vs AVL tree height comparison (random vs sorted insert order)

Requires: pip3 install matplotlib --break-system-packages
"""

import random
import time
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


# ===========================================================================
# City record
# ===========================================================================
class City:
    def __init__(self, city_id, x, y, population, distance):
        self.city_id = city_id
        self.x = x
        self.y = y
        self.population = population
        self.distance = distance

    def __repr__(self):
        return f"City({self.city_id}, dist={self.distance})"


# ===========================================================================
# 1. Binary Search Tree — iterative insert/height (avoids recursion-depth
#    crashes when the tree degenerates into a long chain on sorted input)
# ===========================================================================
class BSTNode:
    __slots__ = ("key", "data", "left", "right")

    def __init__(self, key, data=None):
        self.key = key
        self.data = data
        self.left = None
        self.right = None


class BST:
    def __init__(self):
        self.root = None

    def insert(self, key, data=None):
        if self.root is None:
            self.root = BSTNode(key, data)
            return
        node = self.root
        while True:
            if key < node.key:
                if node.left is None:
                    node.left = BSTNode(key, data)
                    return
                node = node.left
            elif key > node.key:
                if node.right is None:
                    node.right = BSTNode(key, data)
                    return
                node = node.right
            else:
                node.data = data
                return

    def search(self, key):
        node = self.root
        while node is not None:
            if key == node.key:
                return node.data
            node = node.left if key < node.key else node.right
        return None

    def height(self):
        if self.root is None:
            return 0
        max_h = 0
        stack = [(self.root, 1)]
        while stack:
            node, depth = stack.pop()
            max_h = max(max_h, depth)
            if node.left:
                stack.append((node.left, depth + 1))
            if node.right:
                stack.append((node.right, depth + 1))
        return max_h


# ===========================================================================
# 2. AVL Tree (self-balancing)
# ===========================================================================
class AVLNode:
    __slots__ = ("key", "data", "left", "right", "height")

    def __init__(self, key, data=None):
        self.key = key
        self.data = data
        self.left = None
        self.right = None
        self.height = 1


class AVLTree:
    def __init__(self):
        self.root = None

    @staticmethod
    def _h(node):
        return node.height if node else 0

    def _balance_factor(self, node):
        return self._h(node.left) - self._h(node.right)

    def _update_height(self, node):
        node.height = 1 + max(self._h(node.left), self._h(node.right))

    def _rotate_right(self, y):
        x = y.left
        y.left = x.right
        x.right = y
        self._update_height(y)
        self._update_height(x)
        return x

    def _rotate_left(self, x):
        y = x.right
        x.right = y.left
        y.left = x
        self._update_height(x)
        self._update_height(y)
        return y

    def insert(self, key, data=None):
        self.root = self._insert(self.root, key, data)

    def _insert(self, node, key, data):
        if node is None:
            return AVLNode(key, data)
        if key < node.key:
            node.left = self._insert(node.left, key, data)
        elif key > node.key:
            node.right = self._insert(node.right, key, data)
        else:
            node.data = data
            return node

        self._update_height(node)
        balance = self._balance_factor(node)

        if balance > 1 and key < node.left.key:
            return self._rotate_right(node)
        if balance < -1 and key > node.right.key:
            return self._rotate_left(node)
        if balance > 1 and key > node.left.key:
            node.left = self._rotate_left(node.left)
            return self._rotate_right(node)
        if balance < -1 and key < node.right.key:
            node.right = self._rotate_right(node.right)
            return self._rotate_left(node)
        return node

    def search(self, key):
        node = self.root
        while node is not None:
            if key == node.key:
                return node.data
            node = node.left if key < node.key else node.right
        return None

    def height(self):
        return self._h(self.root)


# ===========================================================================
# 3. Min-Heap
# ===========================================================================
class MinHeap:
    def __init__(self):
        self.data = []

    def _swap(self, i, j):
        self.data[i], self.data[j] = self.data[j], self.data[i]

    def push(self, priority, item):
        self.data.append((priority, item))
        self._sift_up(len(self.data) - 1)

    def pop(self):
        if not self.data:
            raise IndexError("pop from empty heap")
        top = self.data[0]
        last = self.data.pop()
        if self.data:
            self.data[0] = last
            self._sift_down(0)
        return top

    def _sift_up(self, i):
        while i > 0:
            parent = (i - 1) // 2
            if self.data[i][0] < self.data[parent][0]:
                self._swap(i, parent)
                i = parent
            else:
                break

    def _sift_down(self, i):
        n = len(self.data)
        while True:
            left, right, smallest = 2 * i + 1, 2 * i + 2, i
            if left < n and self.data[left][0] < self.data[smallest][0]:
                smallest = left
            if right < n and self.data[right][0] < self.data[smallest][0]:
                smallest = right
            if smallest == i:
                break
            self._swap(i, smallest)
            i = smallest

    def __len__(self):
        return len(self.data)


# ===========================================================================
# 4. Hash Table (separate chaining)
# ===========================================================================
class HashTable:
    def __init__(self, capacity=1024):
        self.capacity = capacity
        self.size = 0
        self.buckets = [[] for _ in range(self.capacity)]

    def _hash(self, key):
        return hash(key) % self.capacity

    def _resize(self):
        old_buckets = self.buckets
        self.capacity *= 2
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0
        for bucket in old_buckets:
            for key, value in bucket:
                self.insert(key, value)

    def insert(self, key, value):
        if self.size / self.capacity > 0.75:
            self._resize()
        idx = self._hash(key)
        bucket = self.buckets[idx]
        for i, (k, _) in enumerate(bucket):
            if k == key:
                bucket[i] = (key, value)
                return
        bucket.append((key, value))
        self.size += 1

    def search(self, key):
        idx = self._hash(key)
        for k, v in self.buckets[idx]:
            if k == key:
                return v
        return None


def make_random_cities(n, seed=42):
    rnd = random.Random(seed)
    ids = list(range(n))
    rnd.shuffle(ids)
    return [
        City(i, rnd.uniform(0, 1000), rnd.uniform(0, 1000),
             rnd.randint(1000, 500000), rnd.uniform(0, 5000))
        for i in ids
    ]


# ===========================================================================
# BENCHMARK 1 & 2: Insertion / Search timing + graphs
# ===========================================================================
def benchmark_timing():
    sizes = [100, 1000, 10000]
    results = {ds: {"insert": [], "search": []} for ds in ["BST", "AVL", "HashTable", "MinHeap"]}

    for n in sizes:
        cities = make_random_cities(n)
        search_ids = random.Random(1).sample(range(n), min(200, n))

        bst = BST()
        t0 = time.perf_counter()
        for c in cities:
            bst.insert(c.city_id, c)
        results["BST"]["insert"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        for sid in search_ids:
            bst.search(sid)
        results["BST"]["search"].append(time.perf_counter() - t0)

        avl = AVLTree()
        t0 = time.perf_counter()
        for c in cities:
            avl.insert(c.city_id, c)
        results["AVL"]["insert"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        for sid in search_ids:
            avl.search(sid)
        results["AVL"]["search"].append(time.perf_counter() - t0)

        ht = HashTable(capacity=max(16, n // 2))
        t0 = time.perf_counter()
        for c in cities:
            ht.insert(c.city_id, c)
        results["HashTable"]["insert"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        for sid in search_ids:
            ht.search(sid)
        results["HashTable"]["search"].append(time.perf_counter() - t0)

        heap = MinHeap()
        t0 = time.perf_counter()
        for c in cities:
            heap.push(c.distance, c)
        results["MinHeap"]["insert"].append(time.perf_counter() - t0)
        t0 = time.perf_counter()
        for _ in range(min(200, n)):
            heap.pop()
        results["MinHeap"]["search"].append(time.perf_counter() - t0)

    print("\n--- Insertion time (seconds) ---")
    print(f"{'n':>8}", *[f"{ds:>12}" for ds in results])
    for i, n in enumerate(sizes):
        print(f"{n:>8}", *[f"{results[ds]['insert'][i]:>12.6f}" for ds in results])

    print("\n--- Search/Pop time for 200 ops (seconds) ---")
    print(f"{'n':>8}", *[f"{ds:>12}" for ds in results])
    for i, n in enumerate(sizes):
        print(f"{n:>8}", *[f"{results[ds]['search'][i]:>12.6f}" for ds in results])

    plt.figure(figsize=(7, 5))
    for ds in results:
        plt.plot(sizes, results[ds]["insert"], marker="o", label=ds)
    plt.xlabel("Number of cities (n)")
    plt.ylabel("Total insertion time (s)")
    plt.title("Task 1: Insertion Time vs Dataset Size")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("task1_insertion.png", dpi=140, bbox_inches="tight")
    plt.close()

    plt.figure(figsize=(7, 5))
    for ds in results:
        plt.plot(sizes, results[ds]["search"], marker="o", label=ds)
    plt.xlabel("Number of cities (n)")
    plt.ylabel("Time for 200 search/pop operations (s)")
    plt.title("Task 1: Search Time vs Dataset Size")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("task1_search.png", dpi=140, bbox_inches="tight")
    plt.close()

    print("\nGraphs saved: task1_insertion.png, task1_search.png")


# ===========================================================================
# BENCHMARK 3: BST vs AVL height comparison + graph
# ===========================================================================
def benchmark_height():
    sizes = [10, 50, 100, 500, 1000, 5000, 10000]
    bst_random_h, avl_random_h = [], []
    bst_sorted_h, avl_sorted_h = [], []

    for n in sizes:
        # Random insertion order
        keys = list(range(n))
        random.Random(42).shuffle(keys)
        bst = BST(); avl = AVLTree()
        for k in keys:
            bst.insert(k); avl.insert(k)
        bst_random_h.append(bst.height())
        avl_random_h.append(avl.height())

        # Sorted insertion order — BST worst case
        bst2 = BST(); avl2 = AVLTree()
        for k in range(n):
            bst2.insert(k); avl2.insert(k)
        bst_sorted_h.append(bst2.height())
        avl_sorted_h.append(avl2.height())

    print("\n--- BST vs AVL tree height ---")
    print(f"{'n':>8} {'BST(rand)':>10} {'AVL(rand)':>10} {'BST(sorted)':>12} {'AVL(sorted)':>12}")
    for i, n in enumerate(sizes):
        print(f"{n:>8} {bst_random_h[i]:>10} {avl_random_h[i]:>10} {bst_sorted_h[i]:>12} {avl_sorted_h[i]:>12}")

    plt.figure(figsize=(7, 5))
    plt.plot(sizes, bst_random_h, marker="o", label="BST height (random insert)")
    plt.plot(sizes, avl_random_h, marker="o", label="AVL height (random insert)")
    plt.plot(sizes, bst_sorted_h, marker="s", linestyle="--", label="BST height (sorted insert - worst case)")
    plt.plot(sizes, avl_sorted_h, marker="s", linestyle="--", label="AVL height (sorted insert)")
    plt.xlabel("Number of nodes (n)")
    plt.ylabel("Tree height")
    plt.title("Task 1: BST vs AVL Tree Height Comparison")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.savefig("task1_height_comparison.png", dpi=140, bbox_inches="tight")
    plt.close()

    print("\nGraph saved: task1_height_comparison.png")


if __name__ == "__main__":
    benchmark_timing()
    benchmark_height()
    print("\nAll done. 3 graphs saved in the current folder:")
    print(" - task1_insertion.png")
    print(" - task1_search.png")
    print(" - task1_height_comparison.png")