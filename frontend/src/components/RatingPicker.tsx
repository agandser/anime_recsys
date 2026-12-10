interface Props {
  value?: number;
  onPick: (rating: number) => void;
  compact?: boolean;
}

// 1..10 like the source dataset; colour hints where "liked" starts (>= 7)
export function RatingPicker({ value, onPick, compact }: Props) {
  return (
    <div className={`rating-picker ${compact ? "compact" : ""}`} role="radiogroup">
      {Array.from({ length: 10 }, (_, i) => i + 1).map((r) => (
        <button
          key={r}
          type="button"
          role="radio"
          aria-checked={value === r}
          className={`rate ${r >= 7 ? "pos" : r <= 4 ? "neg" : "mid"} ${value === r ? "active" : ""}`}
          onClick={(e) => {
            e.stopPropagation();
            onPick(r);
          }}
        >
          {r}
        </button>
      ))}
    </div>
  );
}
