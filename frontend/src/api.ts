import { discoveryPreset, type FeedConfig } from "./components/FeedSettings";
import type { AgentReply, Anime, Health, ListResponse, Profile } from "./types";

// a visitor's own OpenAI-compatible key for the vibe agent; sent as headers, per request
export interface LlmKey {
  key: string;
  baseUrl: string;
  model: string;
}

const BASE = import.meta.env.VITE_API_URL ?? "/api";

// one id per browser tab: groups impressions and clicks into a session in ClickHouse
export const SESSION_ID =
  sessionStorage.getItem("session_id") ??
  (() => {
    const id = crypto.randomUUID();
    sessionStorage.setItem("session_id", id);
    return id;
  })();

async function call<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${BASE}${path}`, {
    ...init,
    headers: { "Content-Type": "application/json", ...(init?.headers ?? {}) },
  });
  if (!res.ok) {
    const text = await res.text();
    throw new Error(`${res.status}: ${text.slice(0, 200)}`);
  }
  return res.json() as Promise<T>;
}

const ratings = (profile: Profile) =>
  Object.entries(profile).map(([id, v]) => ({ anime_id: Number(id), rating: v.rating }));

export const api = {
  health: () => call<Health>("/health"),

  lookup: (q: string, includeAdult: boolean) =>
    call<Anime[]>(
      `/anime/lookup?q=${encodeURIComponent(q)}&limit=8&include_adult=${includeAdult}`,
    ),

  card: (id: number) => call<Anime>(`/anime/${id}`),

  recommend: (profile: Profile, opts: { k: number } & FeedConfig) =>
    call<ListResponse>("/recommend", {
      method: "POST",
      body: JSON.stringify({
        ratings: ratings(profile),
        k: opts.k,
        filters: { include_adult: opts.includeAdult, max_per_franchise: opts.perFranchise,
                   hide_disliked_franchises: opts.hideDisliked,
                   franchise_order: opts.franchiseOrder, discovery: discoveryPreset(opts),
                   genre_diversity: opts.genreDiversity, finds_depth: opts.findsDepth },
        model: opts.model,
        session_id: SESSION_ID,
      }),
    }),

  similar: (id: number, includeAdult: boolean) =>
    call<ListResponse>(
      `/anime/${id}/similar?k=12&include_adult=${includeAdult}&session_id=${SESSION_ID}`,
    ),

  ask: (query: string, profile: Profile, opts: { includeAdult: boolean; personalize: number; useLlm: boolean }) =>
    call<ListResponse>("/ask", {
      method: "POST",
      body: JSON.stringify({
        query,
        k: 20,
        include_adult: opts.includeAdult,
        ratings: ratings(profile),
        personalize: opts.personalize,
        use_llm: opts.useLlm,
        session_id: SESSION_ID,
      }),
    }),

  agent: (messages: { role: "user" | "assistant"; content: string }[], profile: Profile,
          includeAdult: boolean, llm: LlmKey | null) =>
    call<AgentReply>("/agent", {
      method: "POST",
      headers: llm
        ? { "X-LLM-Key": llm.key.trim(), "X-LLM-Base-Url": llm.baseUrl, "X-LLM-Model": llm.model.trim() }
        : {},
      body: JSON.stringify({
        messages,
        ratings: ratings(profile),
        include_adult: includeAdult,
        session_id: SESSION_ID,
      }),
    }),

  event: (body: {
    event: "click" | "rate";
    anime_id: number;
    request_id?: string;
    position?: number;
    rating?: number;
    mode?: string;
  }) =>
    call<{ accepted: boolean }>("/events", {
      method: "POST",
      body: JSON.stringify({ ...body, session_id: SESSION_ID }),
    }).catch(() => undefined), // feedback must never break the UI
};
