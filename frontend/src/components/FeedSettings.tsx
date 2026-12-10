import { SOURCE_LABEL } from "./AnimeCard";
import type { Health } from "../types";

export type FranchiseOrder = "model" | "release" | "grouped";
export type FindsDepth = "known" | "deeper" | "underground";

export interface FeedConfig {
  model: string;
  perFranchise: number;
  franchiseOrder: FranchiseOrder;
  surprise: boolean;      // 2 reserved find slots ("удиви меня")
  findsOnly: boolean;     // the whole feed is finds (needs surprise on)
  genreDiversity: boolean;
  findsDepth: FindsDepth;
  hideDisliked: boolean;
  includeAdult: boolean;
}

export const DEFAULT_FEED: FeedConfig = {
  model: "ranker",
  perFranchise: 2,
  franchiseOrder: "model",
  surprise: false,
  findsOnly: false,
  genreDiversity: false,
  findsDepth: "known",
  hideDisliked: false,
  includeAdult: false,
};

const ORDER_LABEL: Record<FranchiseOrder, string> = {
  model: "как решила модель",
  release: "по году выхода",
  grouped: "рядом, по году выхода",
};

/** API preset: "balanced" is always on (it costs no accuracy on held-out users);
 *  the user only switches surprise on or off, optionally for the whole feed. */
export function discoveryPreset(cfg: FeedConfig): string {
  if (!cfg.surprise) return "balanced";
  return cfg.findsOnly ? "finds" : "surprise";
}

// finds-only, full profile, held-out users: finds per 100 users / median popularity rank shown
const DEPTH_INFO: Record<FindsDepth, { label: string; hint: string }> = {
  known: { label: "известные", hint: "не из 178 самых популярных: ≈108 угаданных находок на 100 человек, медиана ~360-е место по популярности" },
  deeper: { label: "поглубже", hint: "не из 413 самых популярных: ≈78 находок, медиана ~700-е место" },
  underground: { label: "андеграунд", hint: "не из 872 самых популярных: ≈46 находок, медиана ~1600-е место" },
};

export function modelLabel(id: string, health: Health | null): string {
  if (id === "ranker") return "CatBoost, рабочий";
  if (health?.rankers?.[id]) return `CatBoost-кандидат «${id.replace(/^ranker_/, "")}»`;
  return SOURCE_LABEL[id] ?? id;
}

/** One line that says which pipeline produced the feed. */
export function pipelineSummary(cfg: FeedConfig, health: Health | null): string {
  const pool = health?.rankers?.[cfg.model];
  const head = pool
    ? `${modelLabel(cfg.model, health)} · ${pool.length} источников`
    : `только ${modelLabel(cfg.model, health)}`;
  const steps = [
    head,
    cfg.includeAdult ? "с 18+" : "без 18+",
    cfg.hideDisliked ? "без нелюбимых франшиз" : null,
    cfg.perFranchise >= 100 ? "франшизы без лимита" : `≤${cfg.perFranchise} на франшизу`,
    cfg.franchiseOrder !== "model" ? `части ${ORDER_LABEL[cfg.franchiseOrder]}` : null,
  ];
  if (pool) {
    const surprise = cfg.surprise
      ? `${cfg.findsOnly ? "только находки" : "неожиданность"}${cfg.findsDepth !== "known" ? ` (${DEPTH_INFO[cfg.findsDepth].label})` : ""}`
      : null;
    steps.splice(1, 0, surprise, cfg.genreDiversity ? "разнообразие жанров" : null);
  }
  return steps.filter(Boolean).join(" → ");
}

interface Props {
  cfg: FeedConfig;
  health: Health | null;
  onChange: (cfg: FeedConfig) => void;
}

export function FeedSettings({ cfg, health, onChange }: Props) {
  const set = <K extends keyof FeedConfig>(key: K, value: FeedConfig[K]) =>
    onChange({ ...cfg, [key]: value });
  const rankers = Object.keys(health?.rankers ?? { ranker: [] });
  const singles = (health?.models ?? []).filter((m) => !rankers.includes(m));
  const metrics = health?.model_metrics?.[cfg.model];
  const pool = health?.rankers?.[cfg.model];

  return (
    <section className="panel settings">
      <div className="panel-head">
        <b>Настройка выдачи</b>
        <span className="muted">ранжировщик и правила после него</span>
      </div>

      <label>
        Ранжировщик
        <select value={cfg.model} onChange={(e) => set("model", e.target.value)}>
          <optgroup label="Ранкеры (все источники → CatBoost)">
            {rankers.map((m) => <option key={m} value={m}>{modelLabel(m, health)}</option>)}
          </optgroup>
          <optgroup label="Одна модель (бейзлайн)">
            {singles.map((m) => <option key={m} value={m}>{modelLabel(m, health)}</option>)}
          </optgroup>
        </select>
      </label>
      <div className="hint muted">
        {pool && <div>источники: {pool.map((s) => SOURCE_LABEL[s] ?? s).join(", ")}</div>}
        {metrics?.test !== undefined && (
          <div title="NDCG@10 на тестовых пользователях: полный профиль / 5 / 20 оценок">
            NDCG@10 на тесте: {metrics.test?.toFixed(3)} · 5 оценок{" "}
            {metrics.test_short5?.toFixed(3) ?? "—"} · 20 оценок{" "}
            {metrics.test_short20?.toFixed(3) ?? "—"}
          </div>
        )}
      </div>

      <div className="settings-group">Правила после ранжирования</div>
      <label className="toggle" title={pool
        ? "2 места в топе (#4 и #7) под находки: новые для вас франшизы не из топа популярного. На отложенных пользователях: находок ×2,8 ценой −4 % NDCG"
        : "работает только с ранкерами: нужны признаки франшиз кандидата"}>
        <input type="checkbox" checked={cfg.surprise} disabled={!pool}
          onChange={(e) => set("surprise", e.target.checked)} />
        Неожиданность
      </label>
      {pool && cfg.surprise && (
        <div className="sub-settings">
          <label className="toggle" title="Вся лента — находки, порядок по ранкеру: угаданных находок ×7, зато без сиквелов и хитов">
            <input type="checkbox" checked={cfg.findsOnly}
              onChange={(e) => set("findsOnly", e.target.checked)} />
            Вся лента из находок
          </label>
          <label title={DEPTH_INFO[cfg.findsDepth].hint}>
            Глубина
            <select value={cfg.findsDepth}
              onChange={(e) => set("findsDepth", e.target.value as FindsDepth)}>
              {(Object.keys(DEPTH_INFO) as FindsDepth[]).map((d) => (
                <option key={d} value={d}>{DEPTH_INFO[d].label}</option>
              ))}
            </select>
          </label>
          <div className="hint muted">{DEPTH_INFO[cfg.findsDepth].hint}</div>
        </div>
      )}
      <label className="toggle" title="MMR по тегам AniList: соседние тайтлы меньше похожи друг на друга. Точность почти не меняется (−0,1…0,2 %)">
        <input type="checkbox" checked={cfg.genreDiversity} disabled={!pool}
          onChange={(e) => set("genreDiversity", e.target.checked)} />
        Разнообразие жанров
      </label>
      <label>
        Тайтлов одной франшизы
        <select value={cfg.perFranchise}
          onChange={(e) => set("perFranchise", Number(e.target.value))}>
          <option value={1}>1</option>
          <option value={2}>2</option>
          <option value={3}>3</option>
          <option value={100}>без ограничений</option>
        </select>
      </label>
      <label title="Если в ленте несколько частей одной франшизы">
        Части франшизы
        <select value={cfg.franchiseOrder}
          onChange={(e) => set("franchiseOrder", e.target.value as FranchiseOrder)}>
          {(Object.keys(ORDER_LABEL) as FranchiseOrder[]).map((o) => (
            <option key={o} value={o}>{ORDER_LABEL[o]}</option>
          ))}
        </select>
      </label>
      <label className="toggle" title="Тайтлы из франшиз, которые вы оценили заметно ниже своего среднего. По умолчанию они остаются: на тестовых пользователях такие тайтлы в топе чаще оказываются удачными, чем случайные">
        <input type="checkbox" checked={cfg.hideDisliked}
          onChange={(e) => set("hideDisliked", e.target.checked)} />
        Скрывать франшизы, которые я оценил низко
      </label>
      <label className="toggle">
        <input type="checkbox" checked={cfg.includeAdult}
          onChange={(e) => set("includeAdult", e.target.checked)} />
        Показывать 18+
      </label>
      <button className="link" onClick={() => onChange(DEFAULT_FEED)}>сбросить настройки</button>
    </section>
  );
}
