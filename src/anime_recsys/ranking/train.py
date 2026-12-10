"""Train the CatBoost YetiRank ranker, evaluate it, run leave-one-source-out ablation.

Run:
    python -m anime_recsys.ranking.train --run-id v2-baselines [--ablation]

Protocol
  train    val users (profile-length augmented), a user-disjoint share for early stopping
  report   test users: full profile, 5 and 20 random ratings (anonymous visitor)
  metrics  full catalog: hidden positives the pool missed still count as misses
Ablation
  for each source: remove its features and the candidates only it nominated, retrain
  with fewer iterations, report the NDCG drop. Answers "what does each model add on top
  of all the others", which per-feature SHAP cannot (it splits credit among correlated
  features arbitrarily).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from anime_recsys.config import PipelineConfig, load_config
from anime_recsys.data.matrices import SplitData, load_split
from anime_recsys.evaluation.metrics import catalog_coverage, evaluate
from anime_recsys.models.base import load_pickle, save_pickle
from anime_recsys.ranking.context import ItemContext
from anime_recsys.ranking.features import Source, build_frame, feature_columns


def load_sources(run_dir: Path, cfg: PipelineConfig, only: list[str] | None = None
                 ) -> list[Source]:
    sources = []
    for name, sc in cfg.ranker.sources.items():
        if only and name not in only:
            continue
        path = run_dir / f"{name}.pkl"
        if not path.exists():
            path = run_dir / "content" / f"{name}.pkl"
        if not path.exists():
            logger.warning(f"source {name}: no artifact, skipped")
            continue
        sources.append(Source(name, load_pickle(path), sc.input, sc.top_n))
    logger.info(f"sources: {[s.name for s in sources]}")
    return sources


def augmented_train_frame(val: SplitData, sources: list[Source], ctx: ItemContext,
                          cfg: PipelineConfig) -> pd.DataFrame:
    """Split val users into profile-length groups and build one frame per group."""
    rng = np.random.default_rng(cfg.seed)
    order = rng.permutation(val.n_users)
    mix = cfg.ranker.profile_mix
    shares = np.array(list(mix.values()), dtype=float)
    cuts = np.floor(np.cumsum(shares / shares.sum()) * len(order)).astype(int)
    frames, offset, start = [], 0, 0
    for (variant, _), end in zip(mix.items(), cuts, strict=True):
        part = val.subset(np.sort(order[start:end]), name=f"val_{variant}")
        if variant != "full":
            part = part.truncated(int(variant), seed=cfg.seed)
        t = time.time()
        f = build_frame(part, sources, ctx, user_offset=offset)
        f["profile_variant"] = variant
        logger.info(f"train frame {variant}: {part.n_users:,} users, {len(f):,} rows, "
                    f"positives in pool={f['label'].gt(0).mean():.4f} ({time.time() - t:.0f}s)")
        frames.append(f)
        offset += part.n_users
        start = end
    return pd.concat(frames, ignore_index=True)


def _pool(frame: pd.DataFrame, features: list[str]):
    from catboost import Pool

    x = frame[features].astype(np.float32)
    return Pool(x, label=frame["label"].to_numpy(), group_id=frame["user"].to_numpy())


def fit_ranker(train: pd.DataFrame, features: list[str], params: dict, share: float, seed: int):
    from catboost import CatBoostRanker

    users = train["user"].unique()
    rng = np.random.default_rng(seed)
    stop_users = set(rng.choice(users, size=max(1, int(len(users) * share)), replace=False))
    is_stop = train["user"].isin(stop_users)
    # groups without any positive carry no ranking signal for YetiRank
    has_pos = train.groupby("user")["label"].transform("max") > 0
    fit_df, stop_df = train.loc[~is_stop & has_pos], train.loc[is_stop & has_pos]
    model = CatBoostRanker(**params, verbose=200)
    model.fit(_pool(fit_df, features), eval_set=_pool(stop_df, features), use_best_model=True)
    return model


def feature_importance(model, frame: pd.DataFrame, features: list[str], seed: int,
                       max_users: int = 3000) -> pd.Series:
    """LossFunctionChange importance (the ranking-aware type) on a user sample."""
    users = frame.loc[frame["label"] > 0, "user"].unique()
    rng = np.random.default_rng(seed)
    pick = rng.choice(users, size=min(max_users, len(users)), replace=False)
    sample = frame.loc[frame["user"].isin(pick)]
    imp = model.get_feature_importance(_pool(sample, features), type="LossFunctionChange")
    return pd.Series(imp, index=features).sort_values(ascending=False)


def rank_frame(frame: pd.DataFrame, scores: np.ndarray, k: int = 100) -> dict[int, list[int]]:
    f = frame[["user", "anime_idx"]].assign(s=scores)
    f = f.sort_values(["user", "s"], ascending=[True, False])
    f = f.groupby("user", sort=False).head(k)
    return f.groupby("user", sort=False)["anime_idx"].apply(list).to_dict()


def evaluate_frames(model, features: list[str], tests: dict[str, tuple[SplitData, pd.DataFrame]],
                    ks: tuple[int, ...]) -> dict[str, dict]:
    out = {}
    for name, (data, frame) in tests.items():
        scores = model.predict(frame[features].astype(np.float32))
        rankings = rank_frame(frame, scores, k=max(ks))
        res = evaluate(rankings, data.holdout, ks=ks)
        res["coverage@10"] = catalog_coverage(rankings, data.n_items, 10)
        res["pool_recall"] = float(
            frame.groupby("user")["label"].apply(lambda s: s.gt(0).sum()).sum()
            / max(sum(len(v) for v in data.holdout.values() if v), 1)
        )
        out[name] = res
        logger.info(f"ranker {name:12s}: ndcg@10={res['ndcg@10']:.4f} "
                    f"recall@10={res['recall@10']:.4f} recall@100={res['recall@100']:.4f} "
                    f"pool_recall={res['pool_recall']:.3f} cov@10={res['coverage@10']:.3f}")
    return out


def drop_source(frame: pd.DataFrame, name: str) -> pd.DataFrame:
    """Frame as if source `name` never existed: its features and sole nominations removed."""
    only_it = (frame[f"{name}_in_top"] == 1) & (frame["n_sources"] == 1)
    out = frame.loc[~only_it].drop(columns=[c for c in frame.columns
                                            if c.startswith(f"{name}_")])
    out = out.assign(n_sources=(out["n_sources"] - frame.loc[~only_it, f"{name}_in_top"]))
    return out


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--sources", nargs="+", default=None)
    parser.add_argument("--ablate", nargs="+", default=None,
                        help="leave-one-out only for these sources (implies --ablation)")
    parser.add_argument("--out", default="ranker",
                        help="artifact dir inside the run; a candidate ranker goes next to "
                             "the serving one instead of overwriting it")
    args = parser.parse_args()

    cfg = load_config()
    run_dir = Path(cfg.paths.artifacts) / args.run_id
    out_dir = run_dir / args.out
    out_dir.mkdir(parents=True, exist_ok=True)
    ks = tuple(cfg.eval.ks)

    ctx = ItemContext.build(cfg.paths.lake)
    sources = load_sources(run_dir, cfg, args.sources)

    val = load_split(cfg.paths.lake, "val", max_users=cfg.ranker.train_users, seed=cfg.seed)
    train = augmented_train_frame(val, sources, ctx, cfg)
    del val
    features = [c for c in feature_columns(train) if c != "profile_variant"]

    test = load_split(cfg.paths.lake, "test", max_users=cfg.eval.max_users, seed=cfg.seed)
    tests: dict[str, tuple[SplitData, pd.DataFrame]] = {"test": (test, build_frame(test, sources,
                                                                                    ctx))}
    for n in cfg.eval.short_profiles:
        short = test.truncated(n, seed=cfg.seed)
        tests[short.split] = (short, build_frame(short, sources, ctx))

    t = time.time()
    model = fit_ranker(train, features, dict(cfg.ranker.catboost),
                       cfg.ranker.early_stop_share, cfg.seed)
    logger.info(f"ranker trained in {time.time() - t:.0f}s, best iter {model.get_best_iteration()}")
    report = {"features": features, "sources": [s.name for s in sources],
              "train_rows": len(train), "ranker": evaluate_frames(model, features, tests, ks)}

    # the source list is part of the model: serving builds the pool from exactly these
    save_pickle({"model": model, "features": features, "sources": [s.name for s in sources]},
                out_dir / "ranker.pkl")
    imp = feature_importance(model, train, features, cfg.seed)
    imp.to_csv(out_dir / "feature_importance.csv", header=["importance"])

    if args.ablation or args.ablate:
        params = dict(cfg.ranker.catboost, iterations=cfg.ranker.ablation_iterations)
        base = fit_ranker(train, features, params, cfg.ranker.early_stop_share, cfg.seed)
        report["ablation"] = {"all": evaluate_frames(base, features, tests, ks)}
        for s in sources:
            if args.ablate and s.name not in args.ablate:
                continue
            tr = drop_source(train, s.name)
            feats = [c for c in features if not c.startswith(f"{s.name}_")]
            m = fit_ranker(tr, feats, params, cfg.ranker.early_stop_share, cfg.seed)
            sub = {k: (d, drop_source(f, s.name)) for k, (d, f) in tests.items()}
            report["ablation"][f"-{s.name}"] = evaluate_frames(m, feats, sub, ks)
            (out_dir / "report.json").write_text(json.dumps(report, indent=2))

    (out_dir / "report.json").write_text(json.dumps(report, indent=2))
    logger.info(f"ranker artifacts -> {out_dir}")


if __name__ == "__main__":
    main()
