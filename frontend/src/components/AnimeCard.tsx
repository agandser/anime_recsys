import type { Anime } from "../types";

export const SOURCE_LABEL: Record<string, string> = {
  ease: "EASE",
  als: "ALS",
  multivae: "MultVAE",
  bert: "BERT",
  popular: "Popular",
  text: "Описание",
  tags: "Теги",
  itemknn: "ItemKNN",
  rp3beta: "RP3beta",
};

interface Props {
  anime: Anime;
  rank: number;
  userRating?: number;
  onOpen: (anime: Anime, rank: number) => void;
}

export function AnimeCard({ anime, rank, userRating, onOpen }: Props) {
  const sources = anime.reasons?.find((r) => r.kind === "sources")?.names ?? [];
  const isFind = anime.reasons?.some((r) => r.kind === "find");
  return (
    <article className="card" onClick={() => onOpen(anime, rank)} tabIndex={0}
      onKeyDown={(e) => e.key === "Enter" && onOpen(anime, rank)}>
      <div className="cover">
        {anime.cover_url ? <img src={anime.cover_url} alt="" loading="lazy" /> : <div className="no-cover" />}
        <span className="rank">#{rank + 1}</span>
        {isFind && <span className="find-badge" title="место в ленте зарезервировано под новую для вас франшизу не из топа популярного">находка</span>}
        {userRating && <span className="your-rating">ваша {userRating}</span>}
      </div>
      <div className="card-body">
        <h3 title={anime.title_original}>{anime.title}</h3>
        <p className="meta">
          {anime.year ?? "—"} · {anime.format ?? "?"}
          {anime.episodes ? ` · ${anime.episodes} эп.` : ""}
          {anime.anilist_score ? ` · ★ ${anime.anilist_score}` : ""}
        </p>
        {anime.explanation && <p className="why">{anime.explanation}</p>}
        {sources.length > 0 && (
          <div className="sources" title="модели, номинировавшие тайтл в пул кандидатов">
            {sources.map((s) => (
              <span key={s} className={`src src-${s}`}>
                {SOURCE_LABEL[s] ?? s}
              </span>
            ))}
          </div>
        )}
      </div>
    </article>
  );
}
