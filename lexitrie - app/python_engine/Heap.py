import time
import tracemalloc
import gc


class Heap:

    def __init__(self, capacity=5):
        self.heap = []
        self.capacity = capacity

    # Insert an item into the min-heap
    def insert(self, item):

        self.heap.append(item)
        index = len(self.heap) - 1

        while index > 0:

            parent = (index - 1) // 2

            if self.heap[index][1] < self.heap[parent][1]:

                self.heap[index], self.heap[parent] = (
                    self.heap[parent], self.heap[index]
                )

                index = parent

            else:
                break

    # Remove the item with the smallest frequency
    def extract_min(self):

        if not self.heap:
            return None

        if len(self.heap) == 1:
            return self.heap.pop()

        minimum = self.heap[0]

        self.heap[0] = self.heap.pop()

        index = 0

        while True:

            left = 2 * index + 1
            right = 2 * index + 2

            smallest = index

            if (left < len(self.heap) and
                    self.heap[left][1] < self.heap[smallest][1]):

                smallest = left

            if (right < len(self.heap) and
                    self.heap[right][1] < self.heap[smallest][1]):

                smallest = right

            if smallest != index:

                self.heap[index], self.heap[smallest] = (
                    self.heap[smallest], self.heap[index]
                )

                index = smallest

            else:
                break

        return minimum

    # Find the top K words matching the prefix
    def top_words(self, words_dict, prefix):

        self.heap = []

        for word, frequency in words_dict.items():

            if word.startswith(prefix):

                if len(self.heap) < self.capacity:

                    self.insert((word, frequency))

                elif frequency > self.heap[0][1]:

                    self.extract_min()
                    self.insert((word, frequency))

        result = []

        while self.heap:

            result.append(self.extract_min())

        result.reverse()

        return result

    # Measure execution time and memory usage
    def measure_time_and_memory(self, words_dict, prefix):

        # Measure execution time
        gc.collect()

        start_time = time.perf_counter()

        result = self.top_words(words_dict, prefix)

        end_time = time.perf_counter()

        execution_time_ms = (end_time - start_time) * 1000

        # Measure memory usage separately
        gc.collect()

        tracemalloc.start()

        try:
            self.top_words(words_dict, prefix)

            current_bytes, peak_bytes = tracemalloc.get_traced_memory()

        finally:
            tracemalloc.stop()

        metrics = {
            "execution_time_ms": execution_time_ms,
            "current_memory_kb": current_bytes / 1024,
            "peak_memory_kb": peak_bytes / 1024
        }

        return result, metrics

#Usage
if __name__ == "__main__":
    from preprocessing import load_vocabulary

    words_df = load_vocabulary("data/vocabulary.csv")

    if isinstance(words_df, list):
        words_dict = dict(words_df)
    else:
        words_dict = dict(
            zip(words_df["word"], words_df["count"])
        )

    my_heap = Heap(capacity=5)

    result, metrics = my_heap.measure_time_and_memory(
        words_dict, "i"
    )

    print("Top 5 Matching Words:")

    for word, count in result:
        print(f"{word}: {count}")

    print("\nPerformance Report:")

    for metric, value in metrics.items():
        print(f"{metric}: {value:.4f}")