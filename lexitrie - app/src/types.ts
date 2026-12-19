export type PipelineId =
  | 'trie_merge'
  | 'trie_quick'
  | 'linear_merge'
  | 'linear_quick'
  | 'heap';

export interface SuggestionItem {
  word: string;
  frequency: number;
}

export interface PipelineResult {
  id: PipelineId;
  label: string;
  complexity: string;
  sourceFiles: string;
  searchTimeMs: number;
  sortTimeMs: number;
  totalTimeMs: number;
  peakMemoryKb: number;
  suggestions: SuggestionItem[];
}

export interface SearchResponse {
  prefix: string;
  cleanPrefix: string;
  topK: number;
  matchCount: number;
  exactMatch: SuggestionItem | null;
  hashTableSize: number;
  pipelines: Partial<Record<PipelineId, PipelineResult>>;
}

export interface EngineStatus {
  ready: boolean;
  vocabularySize?: number;
  datasetFile?: string;
  hashTable?: {
    size: number;
    capacity: number;
    collisions: number;
    buildTimeMs: number;
  };
  trie?: {
    buildTimeMs: number;
  };
  modules?: string[];
  error?: string | null;
}
