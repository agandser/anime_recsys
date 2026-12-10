"""Re-evaluate already trained models of a run (no retraining).

    python -m anime_recsys.evaluation.evaluate_run --run-id v2-baselines --models ease als
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from anime_recsys.config import load_config
from anime_recsys.data.matrices import load_split
from anime_recsys.models.base import load_pickle
from anime_recsys.training.candidates import evaluate_all


def model_path(run_dir: Path, name: str) -> Path:
    direct = run_dir / f"{name}.pkl"
    return direct if direct.exists() else run_dir / "content" / f"{name}.pkl"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--models", nargs="+", required=True)
    args = parser.parse_args()
    cfg = load_config()
    run_dir = Path(cfg.paths.artifacts) / args.run_id
    kind = cfg.models.get("input", "positives_graded")

    train = load_split(cfg.paths.lake, "train")
    popularity = np.asarray((train.model_input(kind) > 0).sum(axis=0), np.float64).ravel() + 1.0
    del train
    evals = {s: load_split(cfg.paths.lake, s, max_users=cfg.eval.max_users, seed=cfg.seed)
             for s in ("val", "test")}

    metrics_path = run_dir / "metrics.json"
    report = json.loads(metrics_path.read_text()) if metrics_path.exists() else {}
    for name in args.models:
        model = load_pickle(model_path(run_dir, name))
        report.setdefault(name, {}).update(
            evaluate_all(name, model, evals, kind, popularity, cfg))
        metrics_path.write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
