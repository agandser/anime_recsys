import { useEffect, useRef, useState } from "react";
import { api } from "../api";
import type { Anime, Profile } from "../types";
import { RatingPicker } from "./RatingPicker";

interface Props {
  profile: Profile;
  includeAdult: boolean;
  onRate: (anime: Anime, rating: number) => void;
  onRemove: (id: number) => void;
  onReplace: (p: Profile) => void;
}

// Presets are resolved by title at click time, so they never depend on internal ids.
const PRESETS: Record<string, [string, number][]> = {
  "Психологические триллеры": [
    ["Death Note", 10], ["Monster", 9], ["Steins;Gate", 9], ["Psycho-Pass", 8], ["Sword Art Online", 3],
  ],
  "Уютная повседневность": [
    ["Non Non Biyori", 9], ["Mushishi", 10], ["Natsume's Book of Friends", 9], ["Yuru Camp", 8],
    ["Attack on Titan", 4],
  ],
  "Сёнэн-экшен": [
    ["Naruto", 8], ["Hunter x Hunter (2011)", 10], ["Jujutsu Kaisen", 9], ["Demon Slayer", 8],
    ["Clannad", 4],
  ],
};

export function ProfileBuilder({ profile, includeAdult, onRate, onRemove, onReplace }: Props) {
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<Anime[]>([]);
  const [picked, setPicked] = useState<Anime | null>(null);
  const [loadingPreset, setLoadingPreset] = useState<string | null>(null);
  const timer = useRef<number>();

  useEffect(() => {
    window.clearTimeout(timer.current);
    if (query.trim().length < 2) {
      setHits([]);
      return;
    }
    timer.current = window.setTimeout(() => {
      api.lookup(query, includeAdult).then(setHits).catch(() => setHits([]));
    }, 200);
  }, [query, includeAdult]);

  const loadPreset = async (name: string) => {
    setLoadingPreset(name);
    const next: Profile = {};
    for (const [title, rating] of PRESETS[name]) {
      const [hit] = await api.lookup(title, false).catch(() => [] as Anime[]);
      if (hit) next[hit.anime_id] = { rating, title: hit.title, cover_url: hit.cover_url };
    }
    onReplace(next);
    setLoadingPreset(null);
  };

  const rated = Object.entries(profile).sort((a, b) => b[1].rating - a[1].rating);

  return (
    <section className="panel profile">
      <header className="panel-head">
        <h2>Ваш профиль</h2>
        <span className="muted">{rated.length} оценок · хранится только в браузере</span>
      </header>

      <div className="search-box">
        <input
          value={query}
          placeholder="Найдите тайтл, который смотрели…"
          onChange={(e) => {
            setQuery(e.target.value);
            setPicked(null);
          }}
        />
        {hits.length > 0 && !picked && (
          <ul className="dropdown">
            {hits.map((h) => (
              <li key={h.anime_id} onClick={() => setPicked(h)}>
                {h.cover_url && <img src={h.cover_url} alt="" />}
                <span>
                  {h.title}
                  <small>
                    {h.year ?? "—"} · {h.format ?? "?"}
                    {profile[h.anime_id] ? ` · ваша оценка ${profile[h.anime_id].rating}` : ""}
                  </small>
                </span>
              </li>
            ))}
          </ul>
        )}
        {picked && (
          <div className="pick-rating">
            <span>
              Оценка для <b>{picked.title}</b>:
            </span>
            <RatingPicker
              value={profile[picked.anime_id]?.rating}
              onPick={(r) => {
                onRate(picked, r);
                setPicked(null);
                setQuery("");
              }}
            />
          </div>
        )}
      </div>

      {rated.length === 0 ? (
        <div className="presets">
          <span className="muted">Или начните с примера:</span>
          {Object.keys(PRESETS).map((name) => (
            <button key={name} className="chip" onClick={() => loadPreset(name)} disabled={!!loadingPreset}>
              {loadingPreset === name ? "…" : name}
            </button>
          ))}
        </div>
      ) : (
        <ul className="rated">
          {rated.map(([id, v]) => (
            <li key={id} className={v.rating >= 7 ? "pos" : v.rating <= 4 ? "neg" : "mid"}>
              <b>{v.rating}</b>
              <span title={v.title}>{v.title}</span>
              <button aria-label="удалить" onClick={() => onRemove(Number(id))}>
                ×
              </button>
            </li>
          ))}
          <li className="clear">
            <button onClick={() => onReplace({})}>очистить</button>
          </li>
        </ul>
      )}
    </section>
  );
}
