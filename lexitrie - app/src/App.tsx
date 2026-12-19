/**
 * @license
 * SPDX-License-Identifier: Apache-2.0
 */

import React, { useEffect, useRef, useState } from 'react';
import { Loader2, Search, X } from 'lucide-react';
import { loadClientEngine, type ClientAutocompleteEngine } from './lib/repoAlgorithms';
import type { EngineStatus, PipelineId, SearchResponse, SuggestionItem } from './types';

const SAMPLE_PREFIXES = ['comp', 'prog', 'alg', 'wat', 'sys', 'net'];

const PIPELINE_OPTIONS: Array<{ id: PipelineId; shortLabel: string }> = [
  { id: 'trie_merge', shortLabel: 'Trie + Merge' },
  { id: 'trie_quick', shortLabel: 'Trie + Quick' },
  { id: 'linear_merge', shortLabel: 'Linear + Merge' },
  { id: 'linear_quick', shortLabel: 'Linear + Quick' },
  { id: 'heap', shortLabel: 'Heap Top-K' },
];

type EngineMode = 'loading' | 'python' | 'browser';

export default function App() {
  const [query, setQuery] = useState<string>('');
  const [activePipeline, setActivePipeline] = useState<PipelineId>('trie_merge');
  const [topK, setTopK] = useState<number>(5);
  const [highlightedIndex, setHighlightedIndex] = useState<number>(-1);

  const [mode, setMode] = useState<EngineMode>('loading');
  const [status, setStatus] = useState<EngineStatus>({ ready: false });
  const [clientEngine, setClientEngine] = useState<ClientAutocompleteEngine | null>(null);
  const [searchData, setSearchData] = useState<SearchResponse | null>(null);
  const [isSearching, setIsSearching] = useState<boolean>(false);
  const [error, setError] = useState<string | null>(null);

  const inputRef = useRef<HTMLInputElement | null>(null);
  const pythonReadyRef = useRef<boolean>(false);

  // Initialize: prefer live Python backend (/api/status), and automatically activate
  // the in-browser mirror of the exact same repo algorithms & CSV if Python is
  // unavailable (static publish / Node-only container) or still cold-starting.
  useEffect(() => {
    let active = true;
    let pollTimer: number | undefined;
    let polls = 0;

    const activateBrowserEngine = async () => {
      try {
        const engine = await loadClientEngine();
        if (!active) return;
        setClientEngine(engine);
        if (!pythonReadyRef.current) {
          setStatus(engine.getStatus());
          setMode('browser');
          setError(null);
        }
      } catch (err) {
        if (!active || pythonReadyRef.current) return;
        setError(err instanceof Error ? err.message : 'Unable to load vocabulary dataset.');
      }
    };

    const checkPythonBackend = async () => {
      if (!active) return;
      polls++;
      try {
        const res = await fetch('/api/status', {
          headers: { Accept: 'application/json' },
        });
        const contentType = res.headers.get('content-type') || '';
        if (!res.ok || !contentType.includes('application/json')) {
          // Published as static site (no API server) — switch immediately to browser engine
          await activateBrowserEngine();
          return;
        }
        const data = (await res.json()) as EngineStatus & { fallbackRequired?: boolean };
        if (!active) return;

        if (data.ready) {
          pythonReadyRef.current = true;
          setStatus(data);
          setMode('python');
          setError(null);
          return;
        }

        if (data.fallbackRequired) {
          await activateBrowserEngine();
          return;
        }

        // Python is still warming up — load browser engine immediately so search works right away,
        // and keep polling briefly to upgrade seamlessly when Python finishes indexing all 333K words.
        if (polls === 1) {
          void activateBrowserEngine();
        }
        if (polls < 20) {
          pollTimer = window.setTimeout(checkPythonBackend, 750);
        }
      } catch {
        await activateBrowserEngine();
      }
    };

    void checkPythonBackend();

    return () => {
      active = false;
      if (pollTimer) window.clearTimeout(pollTimer);
    };
  }, []);

  const cleanedPrefix = query.trim().toLowerCase().replace(/[^a-z]/g, '');

  // Execute search on the active engine (Python backend if ready, otherwise browser mirror)
  useEffect(() => {
    if (mode === 'loading') return;

    if (!cleanedPrefix) {
      setSearchData(null);
      setIsSearching(false);
      setError(null);
      return;
    }

    if (mode === 'browser') {
      if (!clientEngine) return;
      try {
        setSearchData(clientEngine.query(cleanedPrefix, topK));
        setError(null);
      } catch (err) {
        setError(err instanceof Error ? err.message : 'Search failed.');
      }
      setIsSearching(false);
      return;
    }

    // mode === 'python'
    const controller = new AbortController();
    const timer = window.setTimeout(async () => {
      setIsSearching(true);
      setError(null);
      try {
        const params = new URLSearchParams({
          prefix: cleanedPrefix,
          topK: String(topK),
        });
        const res = await fetch(`/api/search?${params.toString()}`, {
          signal: controller.signal,
          headers: { Accept: 'application/json' },
        });
        const contentType = res.headers.get('content-type') || '';
        if (!res.ok || !contentType.includes('application/json')) {
          throw new Error('Python API unavailable');
        }
        const payload = (await res.json()) as SearchResponse & { error?: string };
        if (payload.error) {
          throw new Error(payload.error);
        }
        setSearchData(payload);
      } catch (err) {
        if (err instanceof DOMException && err.name === 'AbortError') return;
        // Seamless fallback to browser engine if Python server drops after publish
        try {
          const engine = clientEngine ?? (await loadClientEngine());
          if (controller.signal.aborted) return;
          setClientEngine(engine);
          setStatus(engine.getStatus());
          setMode('browser');
          setSearchData(engine.query(cleanedPrefix, topK));
          setError(null);
        } catch (fallbackErr) {
          setError(
            fallbackErr instanceof Error ? fallbackErr.message : 'Search failed.'
          );
        }
      } finally {
        if (!controller.signal.aborted) {
          setIsSearching(false);
        }
      }
    }, 80);

    return () => {
      window.clearTimeout(timer);
      controller.abort();
    };
  }, [cleanedPrefix, topK, mode, clientEngine]);

  const activeResult = searchData?.pipelines?.[activePipeline] ?? null;
  const suggestions: SuggestionItem[] = activeResult?.suggestions ?? [];

  const handleSelectWord = (word: string) => {
    setQuery(word);
    setHighlightedIndex(-1);
    inputRef.current?.focus();
  };

  const handleKeyDown = (e: React.KeyboardEvent<HTMLInputElement>) => {
    if (suggestions.length === 0) return;
    if (e.key === 'ArrowDown') {
      e.preventDefault();
      setHighlightedIndex((prev) => (prev + 1) % suggestions.length);
    } else if (e.key === 'ArrowUp') {
      e.preventDefault();
      setHighlightedIndex((prev) => (prev <= 0 ? suggestions.length - 1 : prev - 1));
    } else if (e.key === 'Enter' && highlightedIndex >= 0 && highlightedIndex < suggestions.length) {
      e.preventDefault();
      handleSelectWord(suggestions[highlightedIndex].word);
    } else if (e.key === 'Escape') {
      setHighlightedIndex(-1);
    }
  };

  const renderHighlightedWord = (item: SuggestionItem) => {
    if (!cleanedPrefix || !item.word.startsWith(cleanedPrefix)) {
      return <span className="font-mono text-[15px] text-slate-900">{item.word}</span>;
    }
    const matched = item.word.slice(0, cleanedPrefix.length);
    const rest = item.word.slice(cleanedPrefix.length);
    return (
      <span className="font-mono text-[15px]">
        <span className="font-semibold text-sky-700 bg-sky-50 px-0.5 rounded">{matched}</span>
        <span className="text-slate-900">{rest}</span>
      </span>
    );
  };

  const vocabCountLabel =
    status.ready && status.vocabularySize
      ? `${status.vocabularySize.toLocaleString()} words · ${mode === 'python' ? 'Python engine' : 'Browser engine'}`
      : 'Loading vocabulary...';

  return (
    <div className="min-h-screen flex flex-col bg-[#F8FAFC] text-slate-900">
      {/* Minimal Single-Row Header */}
      <header className="border-b border-slate-200 bg-white">
        <div className="max-w-4xl mx-auto px-4 sm:px-6 h-14 flex items-center justify-between gap-8">
          <span className="text-base font-bold tracking-tight text-slate-900 whitespace-nowrap shrink-0">
            LexiTrie
          </span>
          <span className="text-xs font-mono text-slate-500 tabular-nums whitespace-nowrap shrink-0">
            {vocabCountLabel}
          </span>
        </div>
      </header>

      {/* Focused Centered Search Workspace */}
      <main className="flex-1 flex flex-col items-center justify-start px-4 sm:px-6 pt-12 sm:pt-16 pb-12">
        <div className="w-full max-w-3xl">
          <div className="text-center mb-8">
            <h1 className="text-2xl sm:text-3xl font-semibold tracking-tight text-slate-900 [text-wrap:balance]">
              English Word Autocomplete
            </h1>
            <p className="mt-2 text-sm text-slate-600">
              Combines HashTable, Trie, Linear Search, Merge Sort, Quick Sort, and Min-Heap Top-K on the English word-frequency dataset.
            </p>
          </div>

          {/* Combined Pipeline Selector & Top-K Limit */}
          <div className="flex flex-wrap items-center justify-between gap-3 mb-3">
            <div className="flex flex-wrap items-center gap-1 p-1 bg-slate-200/70 rounded-lg">
              {PIPELINE_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  onClick={() => setActivePipeline(opt.id)}
                  className={`px-2.5 sm:px-3 py-1.5 text-xs font-medium rounded-md transition-colors whitespace-nowrap shrink-0 ${
                    activePipeline === opt.id
                      ? 'bg-white text-slate-900 shadow-sm'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  {opt.shortLabel}
                </button>
              ))}
            </div>

            <div className="flex items-center gap-1 p-1 bg-slate-200/70 rounded-lg shrink-0">
              {[5, 8].map((k) => (
                <button
                  key={k}
                  type="button"
                  onClick={() => setTopK(k)}
                  className={`px-2.5 py-1.5 text-xs font-mono rounded-md transition-colors whitespace-nowrap shrink-0 ${
                    topK === k
                      ? 'bg-white text-slate-900 shadow-sm font-medium'
                      : 'text-slate-600 hover:text-slate-900'
                  }`}
                >
                  Top {k}
                </button>
              ))}
            </div>
          </div>

          {/* Search Input + Live Suggestions Surface */}
          <div className="bg-white border border-slate-200 rounded-xl shadow-xs overflow-hidden">
            <div className="relative flex items-center">
              <Search
                className="w-5 h-5 text-slate-400 absolute left-4 pointer-events-none"
                aria-hidden="true"
              />
              <input
                ref={inputRef}
                type="text"
                autoFocus
                value={query}
                onChange={(e) => {
                  setQuery(e.target.value);
                  setHighlightedIndex(-1);
                }}
                onKeyDown={handleKeyDown}
                placeholder="Start typing a word prefix (e.g. comp, prog, wat)..."
                aria-label="Search English words by prefix"
                autoComplete="off"
                spellCheck={false}
                className="w-full pl-12 pr-12 py-4 text-base font-mono text-slate-900 placeholder:text-slate-400 bg-transparent focus:outline-none"
              />
              {isSearching || mode === 'loading' ? (
                <Loader2
                  className="w-4 h-4 text-sky-600 animate-spin absolute right-3.5"
                  aria-label="Loading"
                />
              ) : query.length > 0 ? (
                <button
                  type="button"
                  onClick={() => {
                    setQuery('');
                    setHighlightedIndex(-1);
                    inputRef.current?.focus();
                  }}
                  aria-label="Clear search input"
                  className="absolute right-3 p-1.5 text-slate-400 hover:text-slate-700 rounded-md transition-colors"
                >
                  <X className="w-4 h-4" />
                </button>
              ) : null}
            </div>

            {error && (
              <div className="border-t border-red-100 bg-red-50 px-4 py-2.5 text-xs text-red-700">
                {error}
              </div>
            )}

            {/* Empty State / Prompt Hints */}
            {!cleanedPrefix ? (
              <div className="border-t border-slate-100 px-4 py-3.5 bg-slate-50/60 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-500">
                <div className="flex flex-wrap items-center gap-1.5">
                  <span>Try typing:</span>
                  {SAMPLE_PREFIXES.map((sample) => (
                    <button
                      key={sample}
                      type="button"
                      onClick={() => {
                        setQuery(sample);
                        setHighlightedIndex(-1);
                        inputRef.current?.focus();
                      }}
                      className="px-2 py-0.5 font-mono text-slate-700 bg-white border border-slate-200 rounded hover:border-sky-500 hover:text-sky-700 transition-colors"
                    >
                      {sample}
                    </button>
                  ))}
                </div>
                <span className="font-mono tabular-nums">
                  {status.ready && status.vocabularySize
                    ? `${status.vocabularySize.toLocaleString()} words ready`
                    : 'Building HashTable & Trie...'}
                </span>
              </div>
            ) : mode === 'loading' ? (
              <div className="border-t border-slate-100 px-4 py-8 text-center text-sm text-slate-500">
                Building HashTable &amp; Trie from data/vocabulary.csv...
              </div>
            ) : searchData && suggestions.length === 0 && !isSearching ? (
              <div className="border-t border-slate-100 px-4 py-8 text-center">
                <p className="text-sm text-slate-700 font-medium">
                  No English words found starting with &ldquo;{cleanedPrefix}&rdquo;
                </p>
                <p className="mt-1 text-xs text-slate-500">
                  Try another prefix such as comp, alg, or prog.
                </p>
              </div>
            ) : activeResult ? (
              <div className="border-t border-slate-100">
                <ul
                  role="listbox"
                  aria-label="Autocomplete suggestions"
                  className="divide-y divide-slate-100"
                >
                  {suggestions.map((item, idx) => {
                    const isHighlighted = idx === highlightedIndex;
                    return (
                      <li key={item.word}>
                        <button
                          type="button"
                          onClick={() => handleSelectWord(item.word)}
                          className={`w-full px-4 py-3 text-left flex items-center justify-between gap-4 transition-colors ${
                            isHighlighted ? 'bg-sky-50' : 'hover:bg-slate-50'
                          }`}
                        >
                          <div className="flex items-center gap-3 min-w-0">
                            <span className="text-xs font-mono text-slate-400 tabular-nums w-4 shrink-0">
                              {idx + 1}
                            </span>
                            <div className="truncate">{renderHighlightedWord(item)}</div>
                          </div>
                          <span className="text-xs font-mono text-slate-500 tabular-nums shrink-0">
                            {item.frequency.toLocaleString()}
                          </span>
                        </button>
                      </li>
                    );
                  })}
                </ul>
                <div className="px-4 py-2 bg-slate-50 border-t border-slate-100 flex flex-wrap items-center justify-between gap-2 text-[11px] font-mono text-slate-500 tabular-nums">
                  <span>
                    {activeResult.label} ({activeResult.sourceFiles}) ·{' '}
                    {searchData?.matchCount.toLocaleString()} matches
                    {searchData?.exactMatch
                      ? ` · exact "${searchData.exactMatch.word}" = ${searchData.exactMatch.frequency.toLocaleString()}`
                      : ''}
                  </span>
                  <span>
                    {activeResult.totalTimeMs.toFixed(3)} ms · {activeResult.peakMemoryKb.toFixed(2)} KB peak
                  </span>
                </div>
              </div>
            ) : null}
          </div>

          {/* Live 5-Pipeline Comparison Strip */}
          {searchData && cleanedPrefix && (
            <div className="mt-5 grid grid-cols-2 sm:grid-cols-3 lg:grid-cols-5 gap-2.5">
              {PIPELINE_OPTIONS.map((opt) => {
                const res = searchData.pipelines?.[opt.id];
                if (!res) return null;
                const isSelected = activePipeline === opt.id;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    onClick={() => setActivePipeline(opt.id)}
                    className={`text-left bg-white rounded-lg p-3 border transition-colors ${
                      isSelected ? 'border-sky-600' : 'border-slate-200 hover:border-slate-300'
                    }`}
                  >
                    <div className="flex items-center justify-between text-[11px] font-mono text-slate-500">
                      <span className="truncate">{res.complexity}</span>
                    </div>
                    <div className="mt-1 text-xs font-semibold text-slate-900 truncate">
                      {opt.shortLabel}
                    </div>
                    <div className="mt-2 text-xs font-mono text-slate-800 tabular-nums">
                      {res.totalTimeMs.toFixed(2)} ms
                    </div>
                    <div className="text-[11px] font-mono text-slate-500 tabular-nums truncate">
                      {res.peakMemoryKb.toFixed(2)} KB peak
                    </div>
                  </button>
                );
              })}
            </div>
          )}

          {/* Quiet Connected Modules Line */}
          <div className="mt-8 text-center text-[11px] font-mono text-slate-400">
            Connected modules: hash_table.py · preprocessing.py · trie.py · Search&amp;Sort.py · Heap.py
            {status.ready && status.hashTable
              ? ` · HashTable(${status.hashTable.capacity.toLocaleString()} buckets, ${status.hashTable.collisions.toLocaleString()} collisions)`
              : ''}
          </div>
        </div>
      </main>
    </div>
  );
}
