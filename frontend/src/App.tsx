import { useCallback, useEffect, useState } from "react";
import { api } from "./api";
import { AgentChat } from "./components/AgentChat";
import { AnimeCard } from "./components/AnimeCard";
import { DetailPanel } from "./components/DetailPanel";
import { DEFAULT_FEED, FeedSettings, pipelineSummary, type FeedConfig } from "./components/FeedSettings";
import { ProfileBuilder } from "./components/ProfileBuilder";
import type { Anime, Health, ListResponse } from "./types";
import { useProfile } from "./useProfile";

type Tab = "feed" | "ask" | "agent";

const FEED_KEY = "anime-recsys.feed";

function loadFeed(): FeedConfig {
  try {
    return { ...DEFAULT_FEED, ...JSON.parse(localStorage.getItem(FEED_KEY) ?? "{}") };
  } catch {
    return DEFAULT_FEED;
  }
}

const ASK_EXAMPLES = [
  "парень находит тетрадь, которая убивает людей",
  "мрачный детектив в духе Monster, сериал не старше 2010 года",
  "спокойное аниме про деревенскую жизнь, фильм",
  "романтика про старшеклассников, без этти",
  "space opera with political intrigue from the 80s",
];

export default function App() {
  const { profile, rate, remove, replace } = useProfile();
  const [tab, setTab] = useState<Tab>("feed");
  const [health, setHealth] = useState<Health | null>(null);
  const [feedCfg, setFeedCfg] = useState<FeedConfig>(loadFeed);
  const includeAdult = feedCfg.includeAdult;
  const [feed, setFeed] = useState<ListResponse | null>(null);
  const [ask, setAsk] = useState<ListResponse | null>(null);
  const [query, setQuery] = useState(ASK_EXAMPLES[0]);
  const [personalize, setPersonalize] = useState(0.5);
  const [useLlm, setUseLlm] = useState(true);
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [open, setOpen] = useState<Anime | null>(null);

  useEffect(() => {
    api.health().then(setHealth).catch((e) => setError(`API недоступен: ${e.message}`));
  }, []);

  useEffect(() => localStorage.setItem(FEED_KEY, JSON.stringify(feedCfg)), [feedCfg]);

  // a saved model that the server no longer serves falls back to the default ranker
  useEffect(() => {
    if (health?.models && !health.models.includes(feedCfg.model))
      setFeedCfg((c) => ({ ...c, model: DEFAULT_FEED.model }));
  }, [health, feedCfg.model]);

  // the feed follows the profile: every new rating re-ranks immediately
  useEffect(() => {
    if (tab !== "feed") return;
    const t = window.setTimeout(() => {
      setBusy(true);
      api
        .recommend(profile, { k: 24, ...feedCfg })
        .then((r) => {
          setFeed(r);
          setError(null);
        })
        .catch((e) => setError(e.message))
        .finally(() => setBusy(false));
    }, 250);
    return () => window.clearTimeout(t);
  }, [profile, feedCfg, tab]);

  const runAsk = useCallback(() => {
    if (query.trim().length < 2) return;
    setBusy(true);
    api
      .ask(query, profile, { includeAdult, personalize, useLlm })
      .then((r) => {
        setAsk(r);
        setError(null);
      })
      .catch((e) => setError(e.message))
      .finally(() => setBusy(false));
  }, [query, profile, includeAdult, personalize, useLlm]);

  const current = tab === "feed" ? feed : tab === "ask" ? ask : null;
  const openCard = (anime: Anime, rank?: number) => {
    setOpen(anime);
    if (current && rank !== undefined)
      api.event({ event: "click", anime_id: anime.anime_id, request_id: current.request_id,
                  position: rank, mode: current.mode });
  };
  const onRate = (anime: Anime, rating: number) => {
    rate(anime, rating);
    api.event({ event: "rate", anime_id: anime.anime_id, rating, mode: current?.mode });
  };
  const nRated = Object.keys(profile).length;
  const plan = ask?.meta?.plan;

  return (
    <div className="app">
      <header className="topbar">
        <div className="brand">
          <span className="logo">◆</span> anime-recsys
        </div>
        <nav className="tabs">
          <button className={tab === "feed" ? "active" : ""} onClick={() => setTab("feed")}>
            Лента
          </button>
          <button className={tab === "ask" ? "active" : ""} onClick={() => setTab("ask")}>
            Запрос своими словами
          </button>
          <button className={tab === "agent" ? "active" : ""} onClick={() => setTab("agent")}>
            Агент
          </button>
        </nav>
        {health && (
          <div className="status" title={`источники: ${health.sources.join(", ")}`}>
            <span className={health.ranker ? "ok" : "warn"}>ranker</span>
            <span className={health.llm ? "ok" : "warn"}>LLM {health.llm ? "on" : "rules"}</span>
            <span className={health.cache === "redis" ? "ok" : "warn"}>redis</span>
            <span className={health.events === "clickhouse" ? "ok" : "warn"}>clickhouse</span>
            <span className="muted">{health.model_version}</span>
          </div>
        )}
      </header>

      <main className="layout">
        <aside className="side">
          <ProfileBuilder profile={profile} includeAdult={includeAdult} onRate={onRate}
            onRemove={remove} onReplace={replace} />
          <FeedSettings cfg={feedCfg} health={health} onChange={setFeedCfg} />
        </aside>

        <section className="content">
          {tab === "ask" && (
            <section className="panel ask">
              <textarea value={query} rows={2} onChange={(e) => setQuery(e.target.value)}
                onKeyDown={(e) => e.key === "Enter" && (e.ctrlKey || e.metaKey) && runAsk()}
                placeholder="Опишите, что хотите посмотреть: сюжет, настроение, годы, «как X»…" />
              <div className="ask-row">
                <div className="examples">
                  {ASK_EXAMPLES.map((q) => (
                    <button key={q} className="chip small" onClick={() => setQuery(q)}>
                      {q}
                    </button>
                  ))}
                </div>
                <label className="slider" title="0 — только смысл запроса; выше — сильнее вкус профиля">
                  учесть профиль
                  <input type="range" min={0} max={1.5} step={0.25} value={personalize}
                    disabled={nRated === 0} onChange={(e) => setPersonalize(Number(e.target.value))} />
                  <b>{nRated ? personalize : "—"}</b>
                </label>
                <label className="toggle llm-toggle"
                  title={health?.llm
                    ? "выкл. — запрос разбирают правила, поиск всё равно по эмбеддингам bge-m3"
                    : "LLM не настроена на сервере (нет LLM_API_KEY): работают правила"}>
                  <input type="checkbox" checked={useLlm && !!health?.llm} disabled={!health?.llm}
                    onChange={(e) => setUseLlm(e.target.checked)} />
                  LLM-разбор
                </label>
                <button className="primary" onClick={runAsk} disabled={busy}>
                  Найти
                </button>
              </div>
              {plan && (
                <div className="plan" title="как запрос понял парсер: это фильтры и текст для FAISS">
                  <span className={`chip small ${plan.parser}`}>
                    {plan.parser === "llm" ? "LLM-разбор" : "правила"}
                  </span>
                  <span className="chip small text">🔎 {plan.search_text}</span>
                  {(plan.year_min || plan.year_max) && (
                    <span className="chip small">
                      {plan.year_min ?? "…"}–{plan.year_max ?? "…"}
                    </span>
                  )}
                  {plan.formats.map((f) => <span key={f} className="chip small">{f}</span>)}
                  {plan.tags.map((t) => <span key={t} className="chip small tag">+{t}</span>)}
                  {plan.exclude_tags.map((t) => <span key={t} className="chip small neg">−{t}</span>)}
                  {ask?.meta?.references?.map((r) => {
                    // strong reference ("like X"): X and its franchise are hidden;
                    // weak one (a common word the LLM mapped to a title) only steers the vector
                    const hidden = plan.exclude_references.some(
                      (t) => t.toLowerCase() === r.title.toLowerCase());
                    return (
                      <span key={r.anime_id} className="chip small ref"
                        title={hidden ? "пример: сам тайтл и его франшиза скрыты" : "ориентир для поиска"}>
                        {hidden ? `как «${r.title}», но не он` : `ориентир «${r.title}»`}
                      </span>
                    );
                  })}
                </div>
              )}
            </section>
          )}

          {/* stays mounted on other tabs, so the dialogue survives a tab switch */}
          <AgentChat hidden={tab !== "agent"} health={health} profile={profile}
            includeAdult={includeAdult} onOpen={(a) => setOpen(a)} />

          {error && tab !== "agent" && <div className="error">{error}</div>}

          {current && (
            <div className="result-meta">
              {tab === "feed" && nRated === 0 && <span>Пустой профиль — показываю популярное. </span>}
              {tab === "feed" && nRated > 0 && (
                <span className="pipeline">{pipelineSummary(feedCfg, health)} · </span>
              )}
              <span>
                {current.items.length} тайтлов · {current.latency_ms} мс
                {current.cached ? " · из кэша Redis" : ""}
              </span>
              {busy && <span className="spinner" />}
            </div>
          )}

          <div className="grid">
            {current?.items.map((a, i) => (
              <AnimeCard key={a.anime_id} anime={a} rank={i} userRating={profile[a.anime_id]?.rating}
                onOpen={openCard} />
            ))}
          </div>
          {tab === "ask" && !ask && !busy && (
            <p className="muted hint">
              LLM только разбирает запрос (годы, формат, темы, «как X») и переводит его для
              поиска по английским описаниям — тайтлы выбирают FAISS и модели.
            </p>
          )}
        </section>
      </main>

      {open && (
        <DetailPanel anime={open} includeAdult={includeAdult} userRating={profile[open.anime_id]?.rating}
          onRate={onRate} onOpen={(a) => setOpen(a)} onClose={() => setOpen(null)} />
      )}
    </div>
  );
}
