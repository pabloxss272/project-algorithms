"""
api_bridge.py

Persistent JSON-lines bridge that connects the exact Python modules from
https://github.com/pabloxss272/project-algorithms.git:
  - hash_table.py   (HashTable + load_dataset on data/vocabulary.csv)
  - trie.py         (Trie + TrieNode)
  - Search&Sort.py  (linear_search_prefix, merge_sort, quick_sort)
  - Heap.py         (Heap min-heap top-K selection)
  - preprocessing.py (single-char English word filter rule)

Reads one JSON request per line from stdin and writes one JSON response per
line to stdout. Startup emits a {"type": "ready", ...} event once all data
structures are built in memory.
"""

import importlib.util
import json
import os
import re
import sys
import time
import tracemalloc

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

sys.setrecursionlimit(max(sys.getrecursionlimit(), 20000))

from hash_table import load_dataset
from trie import Trie
from Heap import Heap


def _load_search_and_sort_module():
    path = os.path.join(HERE, "Search&Sort.py")
    spec = importlib.util.spec_from_file_location("search_and_sort", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


search_sort = _load_search_and_sort_module()
linear_search_prefix = search_sort.linear_search_prefix
merge_sort = search_sort.merge_sort
quick_sort = search_sort.quick_sort


def _clean_prefix(raw_prefix):
    return re.sub(r"[^a-z]", "", str(raw_prefix or "").strip().lower())


def _measure_call(func, *args, measure_mem=True):
    t0 = time.perf_counter()
    result = func(*args)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    peak_kb = 0.0
    if measure_mem:
        tracemalloc.start()
        try:
            _ = func(*args)
            _, peak_bytes = tracemalloc.get_traced_memory()
            peak_kb = peak_bytes / 1024.0
        finally:
            tracemalloc.stop()

    return result, elapsed_ms, peak_kb


class AutocompleteEngine:
    def __init__(self, csv_path):
        self.csv_path = csv_path

        # 1. Load dataset using hash_table.py (HashTable with separate chaining)
        t0 = time.perf_counter()
        self.hash_table = load_dataset(csv_path)
        self.hash_build_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        # 2. Apply preprocessing.py rule: keep words len > 1 or in ("a", "i")
        self.vocabulary = [
            (word, count)
            for word, count in self.hash_table.items()
            if len(word) > 1 or word in ("a", "i")
        ]
        self.words_dict = dict(self.vocabulary)

        # 3. Build Trie using trie.py
        t1 = time.perf_counter()
        self.trie = Trie()
        for word, count in self.vocabulary:
            self.trie.insert(word, count)
        self.trie_build_ms = round((time.perf_counter() - t1) * 1000.0, 2)

        self.modules = [
            "hash_table.py",
            "preprocessing.py",
            "trie.py",
            "Search&Sort.py",
            "Heap.py",
        ]

    def get_status(self):
        return {
            "ready": True,
            "vocabularySize": len(self.vocabulary),
            "datasetFile": "data/vocabulary.csv",
            "hashTable": {
                "size": self.hash_table.size,
                "capacity": self.hash_table.capacity,
                "collisions": self.hash_table.collisions,
                "buildTimeMs": self.hash_build_ms,
            },
            "trie": {
                "buildTimeMs": self.trie_build_ms,
            },
            "modules": self.modules,
        }

    def query(self, raw_prefix, top_k=5):
        prefix = _clean_prefix(raw_prefix)
        try:
            k = max(1, min(20, int(top_k)))
        except (ValueError, TypeError):
            k = 5

        if not prefix:
            return {
                "prefix": str(raw_prefix or ""),
                "cleanPrefix": "",
                "topK": k,
                "matchCount": 0,
                "exactMatch": None,
                "pipelines": {},
                "hashTableSize": self.hash_table.size,
            }

        # Exact O(1) lookup via hash_table.py HashTable.get()
        exact_freq = self.hash_table.get(prefix)
        exact_match = (
            {"word": prefix, "frequency": exact_freq} if exact_freq > 0 else None
        )

        # Run Trie prefix search (trie.py)
        trie_matches, trie_search_ms, trie_search_kb = _measure_call(
            self.trie.prefix_search, prefix, measure_mem=True
        )

        # Run Linear prefix search (Search&Sort.py)
        linear_matches, linear_search_ms, linear_search_kb = _measure_call(
            linear_search_prefix, self.vocabulary, prefix, measure_mem=True
        )

        # Skip heavy duplicate memory traces only when a single-char query matches > 5000 words
        measure_sort_mem = len(trie_matches) <= 5000

        # Sorting on Trie matches (Search&Sort.py merge_sort & quick_sort)
        trie_merged, trie_merge_ms, trie_merge_kb = _measure_call(
            merge_sort, trie_matches, measure_mem=measure_sort_mem
        )
        trie_quick, trie_quick_ms, trie_quick_kb = _measure_call(
            quick_sort, trie_matches, measure_mem=measure_sort_mem
        )

        # Sorting on Linear matches (Search&Sort.py merge_sort & quick_sort)
        linear_merged, linear_merge_ms, linear_merge_kb = _measure_call(
            merge_sort, linear_matches, measure_mem=measure_sort_mem
        )
        linear_quick, linear_quick_ms, linear_quick_kb = _measure_call(
            quick_sort, linear_matches, measure_mem=measure_sort_mem
        )

        # Heap Top-K (Heap.py)
        heap_instance = Heap(capacity=k)
        heap_top, heap_total_ms, heap_peak_kb = _measure_call(
            heap_instance.top_words, self.words_dict, prefix, measure_mem=True
        )

        def fmt(pairs):
            return [
                {"word": w, "frequency": c}
                for w, c in pairs[:k]
            ]

        match_count = len(trie_matches)

        return {
            "prefix": str(raw_prefix or ""),
            "cleanPrefix": prefix,
            "topK": k,
            "matchCount": match_count,
            "exactMatch": exact_match,
            "hashTableSize": self.hash_table.size,
            "pipelines": {
                "trie_merge": {
                    "id": "trie_merge",
                    "label": "Trie + Merge Sort",
                    "complexity": "O(P + M log M)",
                    "sourceFiles": "trie.py + Search&Sort.py",
                    "searchTimeMs": round(trie_search_ms, 3),
                    "sortTimeMs": round(trie_merge_ms, 3),
                    "totalTimeMs": round(trie_search_ms + trie_merge_ms, 3),
                    "peakMemoryKb": round(max(trie_search_kb, trie_merge_kb), 2),
                    "suggestions": fmt(trie_merged),
                },
                "trie_quick": {
                    "id": "trie_quick",
                    "label": "Trie + Quick Sort",
                    "complexity": "O(P + M log M)",
                    "sourceFiles": "trie.py + Search&Sort.py",
                    "searchTimeMs": round(trie_search_ms, 3),
                    "sortTimeMs": round(trie_quick_ms, 3),
                    "totalTimeMs": round(trie_search_ms + trie_quick_ms, 3),
                    "peakMemoryKb": round(max(trie_search_kb, trie_quick_kb), 2),
                    "suggestions": fmt(trie_quick),
                },
                "linear_merge": {
                    "id": "linear_merge",
                    "label": "Linear + Merge Sort",
                    "complexity": "O(N + M log M)",
                    "sourceFiles": "Search&Sort.py",
                    "searchTimeMs": round(linear_search_ms, 3),
                    "sortTimeMs": round(linear_merge_ms, 3),
                    "totalTimeMs": round(linear_search_ms + linear_merge_ms, 3),
                    "peakMemoryKb": round(max(linear_search_kb, linear_merge_kb), 2),
                    "suggestions": fmt(linear_merged),
                },
                "linear_quick": {
                    "id": "linear_quick",
                    "label": "Linear + Quick Sort",
                    "complexity": "O(N + M log M)",
                    "sourceFiles": "Search&Sort.py",
                    "searchTimeMs": round(linear_search_ms, 3),
                    "sortTimeMs": round(linear_quick_ms, 3),
                    "totalTimeMs": round(linear_search_ms + linear_quick_ms, 3),
                    "peakMemoryKb": round(max(linear_search_kb, linear_quick_kb), 2),
                    "suggestions": fmt(linear_quick),
                },
                "heap": {
                    "id": "heap",
                    "label": "Min-Heap Top-K",
                    "complexity": "O(N log K)",
                    "sourceFiles": "Heap.py + hash_table.py",
                    "searchTimeMs": round(heap_total_ms, 3),
                    "sortTimeMs": 0.0,
                    "totalTimeMs": round(heap_total_ms, 3),
                    "peakMemoryKb": round(heap_peak_kb, 2),
                    "suggestions": fmt(heap_top),
                },
            },
        }


def _emit(payload):
    sys.stdout.write(json.dumps(payload) + "\n")
    sys.stdout.flush()


def main():
    csv_path = os.path.join(HERE, "data", "vocabulary.csv")
    engine = AutocompleteEngine(csv_path)
    _emit({"type": "ready", "data": engine.get_status()})

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req_id = None
        try:
            req = json.loads(line)
            req_id = req.get("id")
            action = req.get("action")
            if action == "status":
                _emit({"id": req_id, "ok": True, "data": engine.get_status()})
            elif action == "search":
                data = engine.query(req.get("prefix", ""), req.get("topK", 5))
                _emit({"id": req_id, "ok": True, "data": data})
            else:
                _emit({"id": req_id, "ok": False, "error": f"Unknown action: {action}"})
        except Exception as exc:
            _emit({"id": req_id, "ok": False, "error": str(exc)})


if __name__ == "__main__":
    main()
