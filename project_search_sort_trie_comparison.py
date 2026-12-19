"""
PROJECT: Prefix Search + Sorting Algorithm Comparison

Dataset:
    data/vocabulary.csv

Expected CSV columns:
    word, count

Algorithms compared:
    1. Linear Search + Merge Sort
    2. Linear Search + Quick Sort
    3. Trie Search + Merge Sort
    4. Trie Search + Quick Sort

For every combination, the program reports:
    - Search time and memory
    - Sorting time and memory
    - Complete query-pipeline time and memory
    - Number of prefix matches
    - Top 5 matches by descending frequency

Trie construction is measured separately because it is a preprocessing
cost. The Trie is built once per vocabulary size and then reused for
prefix queries, as it normally would be in an application.

No built-in sorted() or list.sort() is used.
"""

import gc
import os
import re
import time
import tracemalloc
import pandas as pd


# =====================================================================
# 1. PROJECT CONFIGURATION
# =====================================================================

DATA_FILE = os.path.join("data", "vocabulary.csv")

# Change this value to test another prefix.
TEST_PREFIX = "comp"

# Vocabulary sizes to benchmark. The full dataset is always included.
REQUESTED_SIZES = [20_000, 100_000]

TOP_K = 5


# =====================================================================
# 2. TIME AND MEMORY MEASUREMENT
# =====================================================================

def measure_time_and_memory(func, *args, **kwargs):
    """
    Measures:
        execution_time_ms: elapsed time for one normal execution
        current_memory_kb: currently allocated traced memory after execution
        peak_memory_kb: peak traced memory during execution

    The function is run once for timing and once for memory measurement,
    so tracemalloc overhead does not affect the timing measurement.
    """
    gc.collect()

    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    end_time = time.perf_counter()

    execution_time_ms = (end_time - start_time) * 1000.0

    gc.collect()
    tracemalloc.start()

    memory_result = func(*args, **kwargs)

    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    del memory_result

    metrics = {
        "execution_time_ms": execution_time_ms,
        "current_memory_kb": current_bytes / 1024.0,
        "peak_memory_kb": peak_bytes / 1024.0
    }

    return result, metrics


# =====================================================================
# 3. DATA LOADING AND PREPROCESSING
# =====================================================================

def clean_word(raw_word):
    """Convert a word to lowercase English letters."""
    return re.sub(r"[^a-z]", "", str(raw_word).strip().lower())


def load_vocabulary(filepath):
    """
    Load (word, frequency) pairs from a CSV file.

    Expected columns:
        word
        count

    Removes null values, empty words, and duplicate words.
    """
    if not os.path.exists(filepath):
        raise FileNotFoundError(
            f"Dataset not found: {filepath}\n"
            "Place vocabulary.csv inside the data folder."
        )

    dataframe = pd.read_csv(filepath)

    if "word" not in dataframe.columns or "count" not in dataframe.columns:
        raise ValueError(
            "CSV must contain columns named 'word' and 'count'."
        )

    vocabulary = []
    seen_words = set()

    for raw_word, raw_count in zip(
        dataframe["word"], dataframe["count"]
    ):
        if pd.isna(raw_word) or pd.isna(raw_count):
            continue

        word = clean_word(raw_word)

        if word == "" or word in seen_words:
            continue

        try:
            frequency = int(raw_count)
        except (ValueError, TypeError):
            continue

        seen_words.add(word)
        vocabulary.append((word, frequency))

    return vocabulary


def clean_prefix(prefix):
    """Normalize the user's prefix before searching."""
    return clean_word(prefix)


# =====================================================================
# 4. ALGORITHM 1: LINEAR PREFIX SEARCH
# =====================================================================

def linear_search_prefix(vocabulary, prefix):
    """
    Scan every vocabulary entry and collect words starting with prefix.

    Returns:
        List of (word, frequency) tuples.
    """
    matches = []

    for word, frequency in vocabulary:
        if word.startswith(prefix):
            matches.append((word, frequency))

    return matches


# =====================================================================
# 5. ALGORITHM 2: TRIE PREFIX SEARCH
# =====================================================================

class TrieNode:
    def __init__(self):
        self.children = {}
        self.is_end_of_word = False
        self.frequency = 0


class Trie:
    def __init__(self):
        self.root = TrieNode()

    def insert(self, word, frequency):
        """Insert a word and its frequency into the Trie."""
        current = self.root

        for character in word:
            if character not in current.children:
                current.children[character] = TrieNode()

            current = current.children[character]

        current.is_end_of_word = True
        current.frequency = frequency

    def _find_node(self, prefix):
        """Find and return the node corresponding to a prefix."""
        current = self.root

        for character in prefix:
            if character not in current.children:
                return None

            current = current.children[character]

        return current

    def search(self, word):
        """Check whether a complete word exists."""
        node = self._find_node(word)

        return node is not None and node.is_end_of_word

    def starts_with(self, prefix):
        """Check whether the Trie contains the given prefix."""
        return self._find_node(prefix) is not None

    def prefix_search(self, prefix):
        """
        Retrieve all words beginning with prefix.

        Iterative DFS is used to avoid recursive traversal depth limits.
        Results are NOT sorted here.
        """
        prefix_node = self._find_node(prefix)

        if prefix_node is None:
            return []

        matches = []
        stack = [(prefix_node, prefix)]

        while len(stack) > 0:
            current_node, current_word = stack.pop()

            if current_node.is_end_of_word:
                matches.append(
                    (current_word, current_node.frequency)
                )

            for character, child_node in current_node.children.items():
                stack.append(
                    (child_node, current_word + character)
                )

        return matches


def build_trie(vocabulary):
    """Build a Trie containing the complete vocabulary."""
    trie = Trie()

    for word, frequency in vocabulary:
        trie.insert(word, frequency)

    return trie


def trie_search_prefix(trie, prefix):
    """Search the already-built Trie using a prefix."""
    return trie.prefix_search(prefix)


# =====================================================================
# 6. SORTING ALGORITHM 1: MERGE SORT
# =====================================================================

def merge_sort(items):
    """
    Sort by:
        1. Frequency descending
        2. Word ascending for equal frequencies

    Returns a new list.
    """
    if len(items) <= 1:
        return list(items)

    middle = len(items) // 2

    left = merge_sort(items[:middle])
    right = merge_sort(items[middle:])

    merged = []
    left_index = 0
    right_index = 0

    while left_index < len(left) and right_index < len(right):
        left_item = left[left_index]
        right_item = right[right_index]

        if (
            left_item[1] > right_item[1]
            or (
                left_item[1] == right_item[1]
                and left_item[0] <= right_item[0]
            )
        ):
            merged.append(left_item)
            left_index += 1
        else:
            merged.append(right_item)
            right_index += 1

    while left_index < len(left):
        merged.append(left[left_index])
        left_index += 1

    while right_index < len(right):
        merged.append(right[right_index])
        right_index += 1

    return merged


# =====================================================================
# 7. SORTING ALGORITHM 2: QUICK SORT
# =====================================================================

def comes_before(first_item, second_item):
    """
    Return True if first_item should appear before second_item:
        Higher frequency first.
        Alphabetical order for equal frequencies.
    """
    if first_item[1] != second_item[1]:
        return first_item[1] > second_item[1]

    return first_item[0] < second_item[0]


def quick_sort(items):
    """
    Three-way Quick Sort.

    Returns a new list and does not modify the original list.
    """
    array = list(items)

    if len(array) <= 1:
        return array

    def partition_and_sort(low, high):
        if low >= high:
            return

        pivot = array[low + (high - low) // 2]

        less = low
        current = low
        greater = high

        while current <= greater:
            if comes_before(array[current], pivot):
                array[less], array[current] = (
                    array[current], array[less]
                )
                less += 1
                current += 1

            elif comes_before(pivot, array[current]):
                array[current], array[greater] = (
                    array[greater], array[current]
                )
                greater -= 1

            else:
                current += 1

        partition_and_sort(low, less - 1)
        partition_and_sort(greater + 1, high)

    partition_and_sort(0, len(array) - 1)

    return array


# =====================================================================
# 8. COMPLETE PIPELINE FUNCTIONS
# =====================================================================

def linear_merge_pipeline(vocabulary, prefix):
    """Linear Search followed by Merge Sort."""
    matches = linear_search_prefix(vocabulary, prefix)
    sorted_matches = merge_sort(matches)

    return sorted_matches[:TOP_K]


def linear_quick_pipeline(vocabulary, prefix):
    """Linear Search followed by Quick Sort."""
    matches = linear_search_prefix(vocabulary, prefix)
    sorted_matches = quick_sort(matches)

    return sorted_matches[:TOP_K]


def trie_merge_pipeline(trie, prefix):
    """Trie Search followed by Merge Sort."""
    matches = trie_search_prefix(trie, prefix)
    sorted_matches = merge_sort(matches)

    return sorted_matches[:TOP_K]


def trie_quick_pipeline(trie, prefix):
    """Trie Search followed by Quick Sort."""
    matches = trie_search_prefix(trie, prefix)
    sorted_matches = quick_sort(matches)

    return sorted_matches[:TOP_K]


# =====================================================================
# 9. DISPLAY FUNCTIONS
# =====================================================================

def print_metrics(title, metrics):
    print(
        f"{title:<28}"
        f"Time: {metrics['execution_time_ms']:>10.3f} ms | "
        f"Current Memory: {metrics['current_memory_kb']:>10.2f} KB | "
        f"Peak Memory: {metrics['peak_memory_kb']:>10.2f} KB"
    )


def print_top_matches(matches):
    if len(matches) == 0:
        print("No matching words found.")
        return

    for rank, (word, frequency) in enumerate(matches, start=1):
        print(
            f"{rank}. {word:<25} Frequency: {frequency:,}"
        )


# =====================================================================
# 10. RUN ONE BENCHMARK
# =====================================================================

def run_benchmark(vocabulary, prefix):
    """
    Run all algorithm combinations for one vocabulary size.

    Search and sorting are measured independently.
    Complete pipeline measurements are also reported.
    Trie construction is measured separately.
    """
    print("\n" + "=" * 115)
    print(
        f"VOCABULARY SIZE: {len(vocabulary):,} | "
        f"PREFIX: '{prefix}' | TOP RESULTS: {TOP_K}"
    )
    print("=" * 115)

    # -------------------------------------------------------------
    # A. Build Trie and measure construction cost
    # -------------------------------------------------------------
    trie, trie_build_metrics = measure_time_and_memory(
        build_trie, vocabulary
    )

    print("\n[TRIE PREPROCESSING]")
    print_metrics("Trie Construction", trie_build_metrics)

    # -------------------------------------------------------------
    # B. Measure both search algorithms independently
    # -------------------------------------------------------------
    linear_matches, linear_search_metrics = measure_time_and_memory(
        linear_search_prefix, vocabulary, prefix
    )

    trie_matches, trie_search_metrics = measure_time_and_memory(
        trie_search_prefix, trie, prefix
    )

    print("\n[SEARCH ALGORITHMS]")
    print_metrics("Linear Prefix Search", linear_search_metrics)
    print_metrics("Trie Prefix Search", trie_search_metrics)

    # -------------------------------------------------------------
    # C. Verify that both search algorithms return the same words
    # -------------------------------------------------------------
    if len(linear_matches) != len(trie_matches):
        raise AssertionError(
            "Linear Search and Trie Search returned different match counts."
        )

    # -------------------------------------------------------------
    # D. Measure sorting algorithms on the same search results
    # -------------------------------------------------------------
    linear_merge_result, linear_merge_metrics = measure_time_and_memory(
        merge_sort, linear_matches
    )

    linear_quick_result, linear_quick_metrics = measure_time_and_memory(
        quick_sort, linear_matches
    )

    trie_merge_result, trie_merge_metrics = measure_time_and_memory(
        merge_sort, trie_matches
    )

    trie_quick_result, trie_quick_metrics = measure_time_and_memory(
        quick_sort, trie_matches
    )

    # Verify sorting correctness.
    if linear_merge_result != linear_quick_result:
        raise AssertionError("Linear + Merge and Linear + Quick differ.")

    if trie_merge_result != trie_quick_result:
        raise AssertionError("Trie + Merge and Trie + Quick differ.")

    if linear_merge_result != trie_merge_result:
        raise AssertionError(
            "Different search/sort combinations produced different results."
        )

    print("\n[SORTING ALGORITHMS]")
    print_metrics("Linear Matches + Merge", linear_merge_metrics)
    print_metrics("Linear Matches + Quick", linear_quick_metrics)
    print_metrics("Trie Matches + Merge", trie_merge_metrics)
    print_metrics("Trie Matches + Quick", trie_quick_metrics)

    # -------------------------------------------------------------
    # E. Measure complete query pipelines
    # -------------------------------------------------------------
    linear_merge_top5, lm_total_metrics = measure_time_and_memory(
        linear_merge_pipeline, vocabulary, prefix
    )

    linear_quick_top5, lq_total_metrics = measure_time_and_memory(
        linear_quick_pipeline, vocabulary, prefix
    )

    trie_merge_top5, tm_total_metrics = measure_time_and_memory(
        trie_merge_pipeline, trie, prefix
    )

    trie_quick_top5, tq_total_metrics = measure_time_and_memory(
        trie_quick_pipeline, trie, prefix
    )

    print("\n[COMPLETE QUERY PIPELINES: SEARCH + SORT + TOP 5]")
    print_metrics("Linear Search + Merge", lm_total_metrics)
    print_metrics("Linear Search + Quick", lq_total_metrics)
    print_metrics("Trie Search + Merge", tm_total_metrics)
    print_metrics("Trie Search + Quick", tq_total_metrics)

    # -------------------------------------------------------------
    # F. Display Top 5
    # -------------------------------------------------------------
    print("\n[TOP 5 MATCHES]")
    print_top_matches(trie_merge_top5)

    # -------------------------------------------------------------
    # G. Summary comparison
    # -------------------------------------------------------------
    print("\n[PIPELINE TIME COMPARISON]")
    combinations = [
        ("Linear + Merge", lm_total_metrics),
        ("Linear + Quick", lq_total_metrics),
        ("Trie + Merge", tm_total_metrics),
        ("Trie + Quick", tq_total_metrics)
    ]

    best_name = combinations[0][0]
    best_time = combinations[0][1]["execution_time_ms"]

    for name, metrics in combinations:
        elapsed = metrics["execution_time_ms"]
        print(f"{name:<20} {elapsed:>10.3f} ms")

        if elapsed < best_time:
            best_time = elapsed
            best_name = name

    print(f"\nFastest measured query pipeline: {best_name}")

    return {
        "match_count": len(linear_matches),
        "trie_build_metrics": trie_build_metrics,
        "linear_search_metrics": linear_search_metrics,
        "trie_search_metrics": trie_search_metrics,
        "linear_merge_metrics": linear_merge_metrics,
        "linear_quick_metrics": linear_quick_metrics,
        "trie_merge_metrics": trie_merge_metrics,
        "trie_quick_metrics": trie_quick_metrics,
        "linear_merge_total": lm_total_metrics,
        "linear_quick_total": lq_total_metrics,
        "trie_merge_total": tm_total_metrics,
        "trie_quick_total": tq_total_metrics
    }


# =====================================================================
# 11. MAIN
# =====================================================================

def main():
    print("Loading vocabulary...")

    full_vocabulary = load_vocabulary(DATA_FILE)

    if len(full_vocabulary) == 0:
        print("The vocabulary file contains no valid words.")
        return

    prefix = clean_prefix(TEST_PREFIX)

    if prefix == "":
        print("Please set TEST_PREFIX to a non-empty English prefix.")
        return

    print(f"Dataset loaded successfully: {len(full_vocabulary):,} words")
    print(f"Testing prefix: '{prefix}'")

    # Use requested sizes that are available, then always include full data.
    test_sizes = []

    for size in REQUESTED_SIZES:
        actual_size = min(size, len(full_vocabulary))

        if actual_size not in test_sizes:
            test_sizes.append(actual_size)

    if len(full_vocabulary) not in test_sizes:
        test_sizes.append(len(full_vocabulary))

    all_results = []

    for size in test_sizes:
        subset = full_vocabulary[:size]

        result = run_benchmark(subset, prefix)
        all_results.append((size, result))

    # Final summary across dataset sizes.
    print("\n" + "=" * 115)
    print("FINAL SUMMARY")
    print("=" * 115)

    for size, result in all_results:
        print(
            f"N = {size:,} | "
            f"Matches = {result['match_count']:,} | "
            f"Trie Build = "
            f"{result['trie_build_metrics']['execution_time_ms']:.3f} ms"
        )

        print(
            f"  Linear + Merge: "
            f"{result['linear_merge_total']['execution_time_ms']:.3f} ms"
        )
        print(
            f"  Linear + Quick: "
            f"{result['linear_quick_total']['execution_time_ms']:.3f} ms"
        )
        print(
            f"  Trie + Merge:   "
            f"{result['trie_merge_total']['execution_time_ms']:.3f} ms"
        )
        print(
            f"  Trie + Quick:   "
            f"{result['trie_quick_total']['execution_time_ms']:.3f} ms"
        )


if __name__ == "__main__":
    main()
