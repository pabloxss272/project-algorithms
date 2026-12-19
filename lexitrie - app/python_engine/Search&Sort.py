import gc
import re
import time
import tracemalloc
try:
    import pandas as pd
except ImportError:
    pd = None


# =====================================================================
# 1. TIME & MEMORY MEASUREMENT FUNCTION
# =====================================================================
def measure_time_and_memory(func, *args, **kwargs):
    """
    Measures execution time (in ms) and memory usage (in KB: current and peak)
    for any callable.

    Execution time is measured first without tracemalloc active so tracing
    overhead does not skew runtime benchmarks; memory is measured on a clean run.
    """
    gc.collect()
    start_time = time.perf_counter()
    result = func(*args, **kwargs)
    end_time = time.perf_counter()
    execution_time_ms = (end_time - start_time) * 1000.0

    gc.collect()
    tracemalloc.start()
    _ = func(*args, **kwargs)
    current_bytes, peak_bytes = tracemalloc.get_traced_memory()
    tracemalloc.stop()

    metrics = {
        "execution_time_ms": execution_time_ms,
        "current_memory_kb": current_bytes / 1024.0,
        "peak_memory_kb": peak_bytes / 1024.0,
    }
    return result, metrics


# =====================================================================
# 2. DATA LOADING & PREPROCESSING
# =====================================================================
def load_vocabulary(filepath="unigram_freq.csv", limit=None):
    """
    Loads (word, frequency) pairs from CSV, normalizes words to lowercase
    letters, removes null/empty/duplicate entries, and optionally slices to `limit`.
    """
    df = pd.read_csv(filepath)
    vocab = []
    seen = set()

    for raw_word, raw_count in zip(df["word"], df["count"]):
        if pd.isna(raw_word) or pd.isna(raw_count):
            continue
        word = re.sub(r"[^a-z]", "", str(raw_word).strip().lower())
        if not word or word in seen:
            continue
        seen.add(word)
        vocab.append((word, int(raw_count)))
        if limit is not None and len(vocab) >= limit:
            break

    return vocab


# =====================================================================
# 3. LINEAR SEARCH FOR PREFIX MATCHING
# =====================================================================
def linear_search_prefix(vocab, prefix):
    """
    Scans `vocab` sequentially from index 0 to N-1 and collects all
    (word, count) entries whose word starts with `prefix`.
    """
    cleaned_prefix = re.sub(r"[^a-z]", "", prefix.strip().lower())
    if not cleaned_prefix:
        return []

    matches = []
    for word, count in vocab:
        if word.startswith(cleaned_prefix):
            matches.append((word, count))
    return matches


# =====================================================================
# 4. SORTING ALGORITHM 1: MERGE SORT (DESCENDING FREQUENCY)
# =====================================================================
def merge_sort(items):
    """
    Stable divide-and-conquer sort returning a new list of (word, count)
    ordered by highest frequency first (alphabetical tie-breaker).
    """
    n = len(items)
    if n <= 1:
        return list(items)

    mid = n // 2
    left = merge_sort(items[:mid])
    right = merge_sort(items[mid:])

    merged = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i][1] > right[j][1] or (
            left[i][1] == right[j][1] and left[i][0] <= right[j][0]
        ):
            merged.append(left[i])
            i += 1
        else:
            merged.append(right[j])
            j += 1

    merged.extend(left[i:])
    merged.extend(right[j:])
    return merged


# =====================================================================
# 5. SORTING ALGORITHM 2: QUICK SORT (DESCENDING FREQUENCY)
# =====================================================================
def _comes_before(a, b):
    """Returns True if tuple `a` should rank ahead of tuple `b`."""
    if a[1] != b[1]:
        return a[1] > b[1]
    return a[0] < b[0]


def quick_sort(items):
    """
    Three-way Quick Sort returning a new list of (word, count) ordered by
    highest frequency first (alphabetical tie-breaker).
    """
    arr = list(items)
    if len(arr) <= 1:
        return arr

    def _partition_and_sort(low, high):
        if low >= high:
            return
        pivot = arr[low + (high - low) // 2]
        lt, i, gt = low, low, high

        while i <= gt:
            if _comes_before(arr[i], pivot):
                arr[lt], arr[i] = arr[i], arr[lt]
                lt += 1
                i += 1
            elif _comes_before(pivot, arr[i]):
                arr[i], arr[gt] = arr[gt], arr[i]
                gt -= 1
            else:
                i += 1

        _partition_and_sort(low, lt - 1)
        _partition_and_sort(gt + 1, high)

    _partition_and_sort(0, len(arr) - 1)
    return arr


# =====================================================================
# 6. BENCHMARK RUNNER
# =====================================================================
if __name__ == "__main__":
    full_vocab = load_vocabulary("unigram_freq.csv")
    test_prefix = "comp"

    for size in [20_000, 100_000, len(full_vocab)]:
        subset = full_vocab[:size]
        matches, search_stats = measure_time_and_memory(
            linear_search_prefix, subset, test_prefix
        )
        ms_result, ms_stats = measure_time_and_memory(merge_sort, matches)
        qs_result, qs_stats = measure_time_and_memory(quick_sort, matches)

        assert ms_result == qs_result

        print(f"=== Vocabulary Size N = {size:,} | Matches for '{test_prefix}': {len(matches)} ===")
        print(
            f"  Linear Search : {search_stats['execution_time_ms']:.3f} ms | "
            f"Peak Mem: {search_stats['peak_memory_kb']:.2f} KB"
        )
        print(
            f"  Merge Sort    : {ms_stats['execution_time_ms']:.3f} ms | "
            f"Peak Mem: {ms_stats['peak_memory_kb']:.2f} KB"
        )
        print(
            f"  Quick Sort    : {qs_stats['execution_time_ms']:.3f} ms | "
            f"Peak Mem: {qs_stats['peak_memory_kb']:.2f} KB"
        )

    top_5 = merge_sort(linear_search_prefix(full_vocab, test_prefix))[:5]
    print(f"\nTop 5 suggestions for '{test_prefix}': {top_5}")