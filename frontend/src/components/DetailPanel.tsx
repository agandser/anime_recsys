import { useEffect, useState } from "react";
import { api } from "../api";
import type { Anime, ListResponse } from "../types";
import { RatingPicker } from "./RatingPicker";

interface Props {
  anime: Anime;
  includeAdult: boolean;
  userRating?: number;
  onRate: (anime: Anime, rating: number) => void;
  onOpen: (anime: Anime) => void;
  onClose: () => void;
}

export function DetailPanel({ anime, includeAdult, userRating, onRate, onOpen, onClose }: Props) {
  const [full, setFull] = useState<Anime>(anime);
  const [similar, setSimilar] = useState<ListResponse | null>(null);

  useEffect(() => {
    setFull(anime);
    setSimilar(null);
    api.card(anime.anime_id).then(setFull).catch(() => undefined);
    api.similar(anime.anime_id, includeAdult).then(setSimilar).catch(() => undefined);
  }, [anime, includeAdult]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => e.key === "Escape" && onClose();
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const similarKind = similar?.items[0]?.reasons?.[0]?.kind;

  return (
    <div className="overlay" onClick={onClose}>
      <aside className="detail" onClick={(e) => e.stopPropagation()}>
        <button className="close" onClick={onClose} aria-label="закрыть">
          ×
        </button>
        <div className="detail-head">
          {full.cover_url && <img src={full.cover_url} alt="" />}
          <div>
            <h2>{full.title}</h2>
            {full.title_original !== full.title && <p className="muted">{full.title_original}</p>}
            <p className="meta">
              {full.year ?? "—"} · {full.format ?? "?"}
              {full.episodes ? ` · ${full.episodes} эп.` : ""}
              {full.anilist_score ? ` · AniList ★ ${full.anilist_score}` : ""}
            </p>
            <div className="genres">
              {full.genres.map((g) => (
                <span key={g} className="chip small">
                  {g}
                </span>
              ))}
            </div>
            <div className="rate-here">
              <span className="muted">Ваша оценка:</span>
              <RatingPicker value={userRating} onPick={(r) => onRate(full, r)} compact />
            </div>
          </div>
        </div>

        {anime.explanation && (
          <p className="why big">
            <b>Почему в выдаче:</b> {anime.explanation}
          </p>
        )}
        {full.synopsis && <p className="synopsis">{full.synopsis}</p>}

        <h3>
          Похожие{" "}
          <span className="muted">
            {similarKind === "watched_together"
              ? "· по совместным просмотрам (EASE, без своей франшизы)"
              : similarKind === "similar_description"
                ? "· по описанию (e5 + FAISS)"
                : ""}
          </span>
        </h3>
        <div className="mini-grid">
          {similar?.items.map((s) => (
            <button key={s.anime_id} className="mini" onClick={() => onOpen(s)}>
              {s.cover_url ? <img src={s.cover_url} alt="" loading="lazy" /> : <div className="no-cover" />}
              <span>{s.title}</span>
            </button>
          )) ?? <p className="muted">загрузка…</p>}
        </div>
      </aside>
    </div>
  );
}
