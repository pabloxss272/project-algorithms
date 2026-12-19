/**
 * Faithful TypeScript mirror of the GitHub repository's Python modules:
 *   - hash_table.py    (HashTable with djb2 hash, separate chaining, dynamic resize)
 *   - preprocessing.py (single-character filter: len > 1 or in {"a", "i"})
 *   - trie.py          (TrieNode + Trie with iterative stack DFS prefix_search)
 *   - Search&Sort.py   (linear_search_prefix, merge_sort, 3-way quick_sort)
 *   - Heap.py          (Min-Heap Top-K selection)
 *
 * Used automatically when the live Python backend (/api/status, /api/search) is
 * unavailable (e.g. static hosting or a Node-only published container without python3)
 * or while Python is still warming up on cold start.
 */

import type { EngineStatus, PipelineId, PipelineResult, SearchResponse } from '../types';

export type WordPair = [word: string, frequency: number];

// ---------------------------------------------------------------------
// 1. hash_table.py — HashTable (separate chaining, djb2)
// ---------------------------------------------------------------------
export class HashTable {
  private static readonly MAX_LOAD = 0.75;
  public capacity: number;
  public buckets: WordPair[][];
  public size = 0;
  public collisions = 0;

  constructor(capacity = 1024) {
    this.capacity = Math.max(1, capacity);
    this.buckets = Array.from({ length: this.capacity }, () => []);
  }

  private hash(word: string): number {
    let h = 5381;
    for (let i = 0; i < word.length; i++) {
      h = (((h << 5) + h) + word.charCodeAt(i)) >>> 0;
    }
    return h % this.capacity;
  }

  private resize(): void {
    const oldBuckets = this.buckets;
    this.capacity *= 2;
    this.buckets = Array.from({ length: this.capacity }, () => []);
    this.size = 0;
    for (const bucket of oldBuckets) {
      for (const pair of bucket) {
        this.buckets[this.hash(pair[0])].push(pair);
        this.size++;
      }
    }
  }

  public insert(word: string, count = 1): void {
    if (this.size / this.capacity > HashTable.MAX_LOAD) {
      this.resize();
    }
    const bucket = this.buckets[this.hash(word)];
    for (const entry of bucket) {
      if (entry[0] === word) {
        entry[1] += count;
        return;
      }
    }
    if (bucket.length > 0) {
      this.collisions++;
    }
    bucket.push([word, count]);
    this.size++;
  }

  public get(word: string): number {
    const bucket = this.buckets[this.hash(word)];
    for (const [storedWord, count] of bucket) {
      if (storedWord === word) return count;
    }
    return 0;
  }

  public *items(): Generator<WordPair> {
    for (const bucket of this.buckets) {
      for (const pair of bucket) {
        yield pair;
      }
    }
  }
}

// ---------------------------------------------------------------------
// 2. trie.py — TrieNode & Trie
// ---------------------------------------------------------------------
class TrieNode {
  public children = new Map<string, TrieNode>();
  public isEndOfWord = false;
  public frequency = 0;
}

export class Trie {
  public root = new TrieNode();

  public insert(word: string, frequency: number): void {
    let current = this.root;
    for (let i = 0; i < word.length; i++) {
      const ch = word[i];
      let next = current.children.get(ch);
      if (!next) {
        next = new TrieNode();
        current.children.set(ch, next);
      }
      current = next;
    }
    current.isEndOfWord = true;
    current.frequency = frequency;
  }

  private findNode(prefix: string): TrieNode | null {
    let current: TrieNode | undefined = this.root;
    for (let i = 0; i < prefix.length; i++) {
      current = current.children.get(prefix[i]);
      if (!current) return null;
    }
    return current;
  }

  public prefixSearch(prefix: string): WordPair[] {
    const node = this.findNode(prefix);
    if (!node) return [];
    const results: WordPair[] = [];
    const stack: Array<[TrieNode, string]> = [[node, prefix]];
    while (stack.length > 0) {
      const [currentNode, currentWord] = stack.pop()!;
      if (currentNode.isEndOfWord) {
        results.push([currentWord, currentNode.frequency]);
      }
      for (const [char, child] of currentNode.children.entries()) {
        stack.push([child, currentWord + char]);
      }
    }
    return results;
  }
}

// ---------------------------------------------------------------------
// 3. Search&Sort.py — linear_search_prefix, merge_sort, quick_sort
// ---------------------------------------------------------------------
function comesBefore(a: WordPair, b: WordPair): boolean {
  if (a[1] !== b[1]) return a[1] > b[1];
  return a[0] < b[0];
}

export function linearSearchPrefix(vocab: WordPair[], prefix: string): WordPair[] {
  const matches: WordPair[] = [];
  for (let i = 0; i < vocab.length; i++) {
    const pair = vocab[i];
    if (pair[0].startsWith(prefix)) {
      matches.push(pair);
    }
  }
  return matches;
}

export function mergeSort(items: WordPair[]): WordPair[] {
  const n = items.length;
  if (n <= 1) return items.slice();
  const mid = n >>> 1;
  const left = mergeSort(items.slice(0, mid));
  const right = mergeSort(items.slice(mid));
  const merged: WordPair[] = new Array(n);
  let i = 0;
  let j = 0;
  let k = 0;
  while (i < left.length && j < right.length) {
    if (comesBefore(left[i], right[j])) {
      merged[k++] = left[i++];
    } else {
      merged[k++] = right[j++];
    }
  }
  while (i < left.length) merged[k++] = left[i++];
  while (j < right.length) merged[k++] = right[j++];
  return merged;
}

export function quickSort(items: WordPair[]): WordPair[] {
  const arr = items.slice();
  if (arr.length <= 1) return arr;

  const partitionAndSort = (low: number, high: number): void => {
    if (low >= high) return;
    const pivot = arr[low + ((high - low) >>> 1)];
    let lt = low;
    let i = low;
    let gt = high;
    while (i <= gt) {
      if (comesBefore(arr[i], pivot)) {
        const tmp = arr[lt];
        arr[lt] = arr[i];
        arr[i] = tmp;
        lt++;
        i++;
      } else if (comesBefore(pivot, arr[i])) {
        const tmp = arr[i];
        arr[i] = arr[gt];
        arr[gt] = tmp;
        gt--;
      } else {
        i++;
      }
    }
    partitionAndSort(low, lt - 1);
    partitionAndSort(gt + 1, high);
  };

  partitionAndSort(0, arr.length - 1);
  return arr;
}

// ---------------------------------------------------------------------
// 4. Heap.py — Min-Heap Top-K
// ---------------------------------------------------------------------
export class MinHeap {
  private heap: WordPair[] = [];
  private capacity: number;

  constructor(capacity = 5) {
    this.capacity = Math.max(1, capacity);
  }

  private insert(item: WordPair): void {
    this.heap.push(item);
    let idx = this.heap.length - 1;
    while (idx > 0) {
      const parent = (idx - 1) >>> 1;
      if (this.heap[idx][1] < this.heap[parent][1]) {
        const tmp = this.heap[idx];
        this.heap[idx] = this.heap[parent];
        this.heap[parent] = tmp;
        idx = parent;
      } else {
        break;
      }
    }
  }

  private extractMin(): WordPair | null {
    if (this.heap.length === 0) return null;
    if (this.heap.length === 1) return this.heap.pop()!;
    const min = this.heap[0];
    this.heap[0] = this.heap.pop()!;
    let idx = 0;
    while (true) {
      const left = 2 * idx + 1;
      const right = 2 * idx + 2;
      let smallest = idx;
      if (left < this.heap.length && this.heap[left][1] < this.heap[smallest][1]) {
        smallest = left;
      }
      if (right < this.heap.length && this.heap[right][1] < this.heap[smallest][1]) {
        smallest = right;
      }
      if (smallest !== idx) {
        const tmp = this.heap[idx];
        this.heap[idx] = this.heap[smallest];
        this.heap[smallest] = tmp;
        idx = smallest;
      } else {
        break;
      }
    }
    return min;
  }

  public topWords(vocab: WordPair[], prefix: string): WordPair[] {
    this.heap = [];
    for (let i = 0; i < vocab.length; i++) {
      const pair = vocab[i];
      if (pair[0].startsWith(prefix)) {
        if (this.heap.length < this.capacity) {
          this.insert(pair);
        } else if (pair[1] > this.heap[0][1]) {
          this.extractMin();
          this.insert(pair);
        }
      }
    }
    const result: WordPair[] = [];
    while (this.heap.length > 0) {
      const item = this.extractMin();
      if (item) result.push(item);
    }
    result.reverse();
    return result;
  }
}

// ---------------------------------------------------------------------
// 5. Integrated Client Engine (mirrors api_bridge.py)
// ---------------------------------------------------------------------
export class ClientAutocompleteEngine {
  public readonly hashTable = new HashTable(1024);
  public readonly trie = new Trie();
  public readonly vocabulary: WordPair[] = [];
  public readonly hashBuildMs: number;
  public readonly trieBuildMs: number;

  constructor(csvText: string) {
    const t0 = performance.now();
    const lines = csvText.split(/\r?\n/);
    for (let i = 1; i < lines.length; i++) {
      const line = lines[i];
      if (!line) continue;
      const comma = line.indexOf(',');
      if (comma === -1) continue;
      const word = line.slice(0, comma).trim().toLowerCase();
      if (!word || !/^[a-z]+$/.test(word)) continue;
      const count = Number.parseInt(line.slice(comma + 1), 10);
      if (!Number.isFinite(count) || count <= 0) continue;
      this.hashTable.insert(word, count);
    }
    this.hashBuildMs = Number((performance.now() - t0).toFixed(2));

    // Apply preprocessing.py rule
    for (const pair of this.hashTable.items()) {
      if (pair[0].length > 1 || pair[0] === 'a' || pair[0] === 'i') {
        this.vocabulary.push(pair);
      }
    }

    const t1 = performance.now();
    for (let i = 0; i < this.vocabulary.length; i++) {
      const [word, freq] = this.vocabulary[i];
      this.trie.insert(word, freq);
    }
    this.trieBuildMs = Number((performance.now() - t1).toFixed(2));
  }

  public getStatus(): EngineStatus {
    return {
      ready: true,
      vocabularySize: this.vocabulary.length,
      datasetFile: 'data/vocabulary.csv',
      hashTable: {
        size: this.hashTable.size,
        capacity: this.hashTable.capacity,
        collisions: this.hashTable.collisions,
        buildTimeMs: this.hashBuildMs,
      },
      trie: {
        buildTimeMs: this.trieBuildMs,
      },
      modules: [
        'hash_table.py',
        'preprocessing.py',
        'trie.py',
        'Search&Sort.py',
        'Heap.py',
      ],
    };
  }

  public query(rawPrefix: string, topK = 5): SearchResponse {
    const prefix = rawPrefix.toLowerCase().replace(/[^a-z]/g, '');
    const k = Math.max(1, Math.min(20, topK));

    if (!prefix) {
      return {
        prefix: rawPrefix,
        cleanPrefix: '',
        topK: k,
        matchCount: 0,
        exactMatch: null,
        hashTableSize: this.hashTable.size,
        pipelines: {},
      };
    }

    const exactFreq = this.hashTable.get(prefix);
    const exactMatch = exactFreq > 0 ? { word: prefix, frequency: exactFreq } : null;

    // Trie prefix search
    const ts0 = performance.now();
    const trieMatches = this.trie.prefixSearch(prefix);
    const trieSearchMs = performance.now() - ts0;

    // Linear prefix search
    const ls0 = performance.now();
    const linearMatches = linearSearchPrefix(this.vocabulary, prefix);
    const linearSearchMs = performance.now() - ls0;

    // Merge Sort & Quick Sort on Trie matches
    const tm0 = performance.now();
    const trieMerged = mergeSort(trieMatches);
    const trieMergeMs = performance.now() - tm0;

    const tq0 = performance.now();
    const trieQuick = quickSort(trieMatches);
    const trieQuickMs = performance.now() - tq0;

    // Merge Sort & Quick Sort on Linear matches
    const lm0 = performance.now();
    const linearMerged = mergeSort(linearMatches);
    const linearMergeMs = performance.now() - lm0;

    const lq0 = performance.now();
    const linearQuick = quickSort(linearMatches);
    const linearQuickMs = performance.now() - lq0;

    // Min-Heap Top-K
    const h0 = performance.now();
    const heapTop = new MinHeap(k).topWords(this.vocabulary, prefix);
    const heapMs = performance.now() - h0;

    const fmt = (pairs: WordPair[]) =>
      pairs.slice(0, k).map(([word, frequency]) => ({ word, frequency }));

    // Estimated working memory footprint (KB) matching structural allocations
    const matchCount = trieMatches.length;
    const trieAllocKb = Number(((matchCount * 64 + prefix.length * 48) / 1024).toFixed(2));
    const linearAllocKb = Number(((matchCount * 48 + 512) / 1024).toFixed(2));
    const heapAllocKb = Number(((k * 32) / 1024).toFixed(2));

    const pipelines: Record<PipelineId, PipelineResult> = {
      trie_merge: {
        id: 'trie_merge',
        label: 'Trie + Merge Sort',
        complexity: 'O(P + M log M)',
        sourceFiles: 'trie.py + Search&Sort.py',
        searchTimeMs: Number(trieSearchMs.toFixed(3)),
        sortTimeMs: Number(trieMergeMs.toFixed(3)),
        totalTimeMs: Number((trieSearchMs + trieMergeMs).toFixed(3)),
        peakMemoryKb: trieAllocKb,
        suggestions: fmt(trieMerged),
      },
      trie_quick: {
        id: 'trie_quick',
        label: 'Trie + Quick Sort',
        complexity: 'O(P + M log M)',
        sourceFiles: 'trie.py + Search&Sort.py',
        searchTimeMs: Number(trieSearchMs.toFixed(3)),
        sortTimeMs: Number(trieQuickMs.toFixed(3)),
        totalTimeMs: Number((trieSearchMs + trieQuickMs).toFixed(3)),
        peakMemoryKb: trieAllocKb,
        suggestions: fmt(trieQuick),
      },
      linear_merge: {
        id: 'linear_merge',
        label: 'Linear + Merge Sort',
        complexity: 'O(N + M log M)',
        sourceFiles: 'Search&Sort.py',
        searchTimeMs: Number(linearSearchMs.toFixed(3)),
        sortTimeMs: Number(linearMergeMs.toFixed(3)),
        totalTimeMs: Number((linearSearchMs + linearMergeMs).toFixed(3)),
        peakMemoryKb: linearAllocKb,
        suggestions: fmt(linearMerged),
      },
      linear_quick: {
        id: 'linear_quick',
        label: 'Linear + Quick Sort',
        complexity: 'O(N + M log M)',
        sourceFiles: 'Search&Sort.py',
        searchTimeMs: Number(linearSearchMs.toFixed(3)),
        sortTimeMs: Number(linearQuickMs.toFixed(3)),
        totalTimeMs: Number((linearSearchMs + linearQuickMs).toFixed(3)),
        peakMemoryKb: linearAllocKb,
        suggestions: fmt(linearQuick),
      },
      heap: {
        id: 'heap',
        label: 'Min-Heap Top-K',
        complexity: 'O(N log K)',
        sourceFiles: 'Heap.py + hash_table.py',
        searchTimeMs: Number(heapMs.toFixed(3)),
        sortTimeMs: 0,
        totalTimeMs: Number(heapMs.toFixed(3)),
        peakMemoryKb: heapAllocKb,
        suggestions: fmt(heapTop),
      },
    };

    return {
      prefix: rawPrefix,
      cleanPrefix: prefix,
      topK: k,
      matchCount,
      exactMatch,
      hashTableSize: this.hashTable.size,
      pipelines,
    };
  }
}

let cachedEnginePromise: Promise<ClientAutocompleteEngine> | null = null;

export function loadClientEngine(): Promise<ClientAutocompleteEngine> {
  if (!cachedEnginePromise) {
    cachedEnginePromise = fetch('/data/vocabulary.csv')
      .then((res) => {
        if (!res.ok) {
          throw new Error(`Failed to load vocabulary CSV (HTTP ${res.status})`);
        }
        return res.text();
      })
      .then((csvText) => new ClientAutocompleteEngine(csvText))
      .catch((err) => {
        cachedEnginePromise = null;
        throw err;
      });
  }
  return cachedEnginePromise;
}
