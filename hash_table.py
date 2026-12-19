"""
hash_table.py

Hash table (separate chaining) that maps each word to its frequency, plus a
loader for the Kaggle English word-frequency CSV (Dataset 1).

Interface for other project parts:
    from hash_table import load_dataset
    vocab = load_dataset("unigram_freq.csv")   # returns a HashTable
    vocab.get("computer")                      # frequency, or 0 if absent
    vocab.items()                              # yields (word, count) pairs
    vocab.size                                 # number of distinct words

Requires Python 3.8 or newer.
"""

import csv
import os
import sys


class HashTable:
    """Hash table mapping words to integer counts, using separate chaining."""

    MAX_LOAD = 0.75  # resize when size / capacity exceeds this

    def __init__(self, capacity=1024):
        if capacity < 1:
            raise ValueError("capacity must be at least 1")
        self.capacity = capacity
        self.buckets = [[] for _ in range(capacity)]  # each bucket is a list of [word, count]
        self.size = 0          # number of distinct words stored
        self.collisions = 0    # new words inserted into an already non-empty bucket

    def _hash(self, word):
        """djb2 string hash, reduced to a bucket index."""
        h = 5381
        for ch in word:
            h = ((h << 5) + h + ord(ch)) & 0xFFFFFFFF  # h * 33 + code, kept to 32 bits
        return h % self.capacity

    def _resize(self):
        """Double the number of buckets and redistribute every entry."""
        old_buckets = self.buckets
        self.capacity *= 2
        self.buckets = [[] for _ in range(self.capacity)]
        self.size = 0
        for bucket in old_buckets:
            for word, count in bucket:
                # Words are already distinct, so no duplicate check is needed here.
                self.buckets[self._hash(word)].append([word, count])
                self.size += 1

    def insert(self, word, count=1):
        """Add count to the word's frequency, creating the entry if needed."""
        if self.size / self.capacity > self.MAX_LOAD:
            self._resize()

        bucket = self.buckets[self._hash(word)]

        for entry in bucket:          # word already present: update its count
            if entry[0] == word:
                entry[1] += count
                return

        if bucket:                    # new word, but its bucket is occupied: collision
            self.collisions += 1
        bucket.append([word, count])
        self.size += 1

    def get(self, word):
        """Return the frequency of a word, or 0 if it is not in the table."""
        for stored_word, count in self.buckets[self._hash(word)]:
            if stored_word == word:
                return count
        return 0

    def items(self):
        """Yield every (word, count) pair."""
        for bucket in self.buckets:
            for word, count in bucket:
                yield word, count


def load_dataset(path):
    """
    Read the Kaggle word-frequency CSV (columns: word,count) into a HashTable.

    Preprocessing: words are lowercased and trimmed. Rows that are blank,
    malformed, non-alphabetic, or have a non-numeric count are skipped.
    Duplicate words after lowercasing have their counts added together.
    """
    table = HashTable()
    with open(path, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader, None)                 # skip header row
        for row in reader:
            if len(row) < 2:               # blank or malformed line
                continue
            word = row[0].strip().lower()
            if not word or not word.isalpha():
                continue
            try:
                count = int(row[1])
            except ValueError:
                continue
            table.insert(word, count)
    return table


if __name__ == "__main__":
    # Look for the CSV in the same folder as this file, unless a path is given.
    here = os.path.dirname(os.path.abspath(__file__))
    default_path = os.path.join(here, "unigram_freq.csv")
    path = sys.argv[1] if len(sys.argv) > 1 else default_path
    try:
        vocab = load_dataset(path)
    except FileNotFoundError:
        sys.exit(f"File not found: {path}")
    print("Distinct words:", vocab.size)
    print("Table capacity:", vocab.capacity)
    print("Collisions during build:", vocab.collisions)
    print("Frequency of 'computer':", vocab.get("computer"))