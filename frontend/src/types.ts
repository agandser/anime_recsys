export interface Reason {
  kind: string;
  anime_id?: number;
  title?: string;
  names?: string[];
  [key: string]: unknown;
}

export interface Anime {
  anime_id: number;
  title: string;
  title_original: string;
  year: number | null;
  format: string | null;
  episodes: number | null;
  genres: string[];
  cover_url: string | null;
  anilist_score: number | null;
  is_adult: boolean;
  synopsis: string | null;
  in_collaborative_vocab: boolean;
  score?: number;
  similarity?: number;
  personal?: number | null;
  tag_match?: number;
  reasons?: Reason[];
  explanation?: string;
  why?: string;          // the vibe agent's reason for this title
}

export interface QueryPlan {
  search_text: string;
  tags: string[];
  exclude_tags: string[];
  year_min: number | null;
  year_max: number | null;
  formats: string[];
  reference_titles: string[];
  exclude_references: string[];
  parser: "llm" | "rules";
}

export interface ListResponse {
  request_id: string;
  model_version: string;
  mode: string;
  cached: boolean;
  latency_ms: number;
  items: Anime[];
  meta?: {
    plan?: QueryPlan;
    references?: { anime_id: number; title: string }[];
    n_allowed?: number | null;
  } | null;
}

export interface Health {
  status: string;
  model_version: string;
  ranker: boolean;
  sources: string[];
  models?: string[];
  rankers?: Record<string, string[]>;
  model_metrics?: Record<string, Record<string, number>>;
  cache: string;
  events: string;
  llm: boolean;
  byok?: string[];       // providers a visitor may use with their own key in /agent
}

export interface AgentReply {
  request_id: string;
  message: string;
  items: Anime[];
  steps: { tool: string; args: Record<string, unknown>; n_results: number }[];
  dropped_ids: number[];
  fallback?: boolean;
  latency_ms: number;
}

export type Profile = Record<number, { rating: number; title: string; cover_url: string | null }>;
