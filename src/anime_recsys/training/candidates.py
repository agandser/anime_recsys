"""Train candidate models and report honest val/test metrics.

Run:
    python -m anime_recsys.training.candidates --models popular ease als multivae bert

Every model is trained on train users only, picks its best epoch on a small val
sample (neural models), and is reported on val and test users it has never seen.
Artifacts: artifacts/runs/<run_id>/{<model>.pkl, metrics.json}
"""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from loguru import logger
from scipy.sparse import csr_matrix

from anime_recsys.config import PipelineConfig, load_config
from anime_recsys.data.matrices import SplitData, load_split
from anime_recsys.evaluation.protocol import evaluate_model
from anime_recsys.models.als import ALS
from anime_recsys.models.base import save_pickle
from anime_recsys.models.ease import EASE
from anime_recsys.models.masked_set import MaskedSetTransformer
from anime_recsys.models.multivae import MultiVAE
from anime_recsys.models.neighbors import ItemKNN, RP3beta
from anime_recsys.models.popular import Popular

REGISTRY = {
    "popular": Popular,
    "ease": EASE,
    "als": ALS,
    "multivae": MultiVAE,
    "bert": MaskedSetTransformer,
    "itemknn": ItemKNN,
    "rp3beta": RP3beta,
}
# The masked set model reads raw 1..10 ratings (dislikes are signal), content models a
# signed z-score profile, collaborative models the configured positive signal.
RAW_RATING_MODELS = {"bert"}
SIGNED_PROFILE_MODELS = {"text", "tags"}


def model_input(name: str, data: SplitData, kind: str) -> csr_matrix:
    if name in RAW_RATING_MODELS:
        return data.rating
    if name in SIGNED_PROFILE_MODELS:
        return data.z
    return data.model_input(kind)


def evaluate_all(name: str, model, evals: dict[str, SplitData], kind: str,
                 popularity: np.ndarray, cfg: PipelineConfig) -> dict[str, dict]:
    """Full-profile metrics on val/test + anonymous short-profile metrics on test."""
    out: dict[str, dict] = {}
    variants = dict(evals)
    for n in cfg.eval.short_profiles:
        short = evals["test"].truncated(n, seed=cfg.seed)
        variants[short.split] = short
    for split, data in variants.items():
        t = time.time()
        res = evaluate_model(model.score, data, model_input(name, data, kind), popularity,
                             ks=cfg.eval.ks)
        res["eval_seconds"] = round(time.time() - t, 1)
        out[split] = res
        logger.info(
            f"{name:8s} {split:12s}: ndcg@10={res['ndcg@10']:.4f} "
            f"recall@10={res['recall@10']:.4f} recall@100={res['recall@100']:.4f} "
            f"cov@10={res['coverage@10']:.3f} nov@10={res['novelty@10']:.2f}"
        )
    return out


def make_val_callback(name: str, val: SplitData, kind: str, popularity: np.ndarray,
                      metric: str = "ndcg@20") -> Callable:
    x = model_input(name, val, kind)

    def callback(model) -> float:
        return evaluate_model(model.score, val, x, popularity, ks=(20,))[metric]

    return callback


def merge_metrics(run_dir: Path) -> dict:
    """Combine per-model metric files written by parallel tasks into metrics.json."""
    merged_path = run_dir / "metrics.json"
    merged = json.loads(merged_path.read_text()) if merged_path.exists() else {}
    for part in sorted(run_dir.glob("metrics_*.json")):
        merged.update(json.loads(part.read_text()))
    merged_path.write_text(json.dumps(merged, indent=2))
    logger.info(f"{merged_path}: {sorted(merged)}")
    return merged


def apply_overrides(cfg: PipelineConfig, overrides: list[str]) -> None:
    """`bert.lr=0.0005` -> cfg.models["bert"]["lr"] = 0.0005 (values parsed as YAML)."""
    import yaml

    for item in overrides:
        key, _, value = item.partition("=")
        model, _, param = key.partition(".")
        if not param:
            raise ValueError(f"override must look like model.param=value: {item}")
        cfg.models.setdefault(model, {})
        cfg.models[model][param] = yaml.safe_load(value)
        logger.info(f"override: {model}.{param} = {cfg.models[model][param]!r}")


def train_one(name: str, cfg: PipelineConfig, train: SplitData, kind: str,
              val_small: SplitData, popularity: np.ndarray, run_dir: Path):
    params = dict(cfg.models.get(name, {}) or {})
    params.pop("input", None)          # per-model interaction signal, see main()
    model = REGISTRY[name](**params)
    if name == "bert":
        cb = make_val_callback(name, val_small, kind, popularity)
        return model.fit(train.rating, train.grade, val_callback=cb,
                         checkpoint=run_dir / f"{name}.ckpt.pt"), params
    if name == "multivae":
        cb = make_val_callback(name, val_small, kind, popularity)
        return model.fit(train.model_input(kind), val_callback=cb), params
    return model.fit(train.model_input(kind)), params


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=list(REGISTRY))
    parser.add_argument("--run-id", default=None)
    parser.add_argument("--set", nargs="*", default=[], metavar="MODEL.PARAM=VALUE",
                        help="override model params for this run, e.g. bert.lr=0.0005")
    parser.add_argument("--metrics-file", default="metrics.json",
                        help="per-task file when models train in parallel (Airflow)")
    parser.add_argument("--merge-metrics", action="store_true",
                        help="merge metrics_*.json of a run into metrics.json and exit")
    args = parser.parse_args()

    cfg = load_config()
    apply_overrides(cfg, args.set)
    if args.merge_metrics:
        if not args.run_id:
            parser.error("--merge-metrics needs --run-id")
        merge_metrics(Path(cfg.paths.artifacts) / args.run_id)
        return
    run_id = args.run_id or datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S")
    run_dir = Path(cfg.paths.artifacts) / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    kind = cfg.models.get("input", "positives_graded")

    t = time.time()
    train = load_split(cfg.paths.lake, "train")
    logger.info(f"train: {train.n_users:,} users x {train.n_items:,} items, "
                f"visible ratings={train.rating.nnz:,} ({time.time() - t:.0f}s)")
    popularity = np.asarray((train.model_input(kind) > 0).sum(axis=0), np.float64).ravel() + 1.0

    evals = {
        s: load_split(cfg.paths.lake, s, max_users=cfg.eval.max_users, seed=cfg.seed)
        for s in ("val", "test")
    }
    val_small = load_split(cfg.paths.lake, "val", max_users=5000, seed=cfg.seed + 1)

    metrics_path = run_dir / args.metrics_file
    report = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for name in args.models:
        t = time.time()
        # a model may override the interaction signal (tuned neighbour models: binary)
        kind_m = (cfg.models.get(name) or {}).get("input", kind)
        model, params = train_one(name, cfg, train, kind_m, val_small, popularity, run_dir)
        fit_s = time.time() - t
        report[name] = {"params": params, "fit_seconds": round(fit_s, 1), "input": kind_m}
        if hasattr(model, "history"):
            report[name]["history"] = model.history
        logger.info(f"{name}: fit {fit_s:.0f}s")
        report[name].update(evaluate_all(name, model, evals, kind_m, popularity, cfg))
        save_pickle(model, run_dir / f"{name}.pkl")
        metrics_path.write_text(json.dumps(report, indent=2))

    logger.info(f"run {run_id} -> {run_dir}")


if __name__ == "__main__":
    main()
