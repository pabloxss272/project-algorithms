class Heap:

    def __init__(self, capacity=5):
        self.heap = []
        self.capacity = capacity

    # Insert a new word into the heap
    def insert(self, item):

        self.heap.append(item)
        i = len(self.heap) - 1

        # Heapify Up
        while i > 0:

            parent = (i - 1) // 2

            if self.heap[i][1] < self.heap[parent][1]:

                self.heap[i], self.heap[parent] = (
                    self.heap[parent], self.heap[i]
                )

                i = parent

            else:
                break

    # Remove the word with the lowest frequency
    def extract_min(self):

        if not self.heap:
            return None

        if len(self.heap) == 1:
            return self.heap.pop()

        minimum = self.heap[0]

        self.heap[0] = self.heap.pop()

        i = 0

        # Heapify Down
        while True:

            left = 2 * i + 1
            right = 2 * i + 2

            smallest = i

            if left < len(self.heap) and self.heap[left][1] < self.heap[smallest][1]:
                smallest = left

            if right < len(self.heap) and self.heap[right][1] < self.heap[smallest][1]:
                smallest = right

            if smallest != i:

                self.heap[i], self.heap[smallest] = (
                    self.heap[smallest], self.heap[i]
                )

                i = smallest

            else:
                break

        return minimum

    # Find the top K words matching a prefix
    def top_words(self, words, prefix):

        for word, frequency in words.items():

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


'''
Usage

my_heap = Heap(capacity=5)
result = my_heap.top_words(words, "com") where (words) variable is the dictionary of words with there frequencies

for word, frequency in result:
    print(word, frequency)

'''
