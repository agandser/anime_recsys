"""Grid search for the neighbourhood baselines, on val users only (test stays untouched).

    python -m anime_recsys.training.tune_neighbors --run-id v2-baselines

The expensive part, the item x item product over all train users, depends only on the
input signal (and alpha for RP3beta), so it is computed once per such setting and every
(k, shrink) / (beta, k) variant is derived from it. Writes <run>/neighbors_tuning.csv;
copy the winners into configs/pipeline.yaml, then train them with training.candidates.
"""

from __future__ import annotations

import argparse
import itertools
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from loguru import logger

from anime_recsys.config import load_config
from anime_recsys.data.matrices import load_split
from anime_recsys.evaluation.protocol import evaluate_model
from anime_recsys.models.base import load_pickle
from anime_recsys.models.neighbors import ItemKNN, RP3beta, cross_gram

GRID = {
    "inputs": ["positives_graded", "positives"],
    "itemknn": {"k": [50, 100, 200, 400], "shrink": [0.0, 10.0, 100.0]},
    "rp3beta": {"alpha": [0.5, 0.75, 1.0], "beta": [0.0, 0.2, 0.35, 0.5, 0.65],
                "k": [100, 200, 400]},
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", default="v2-baselines")
    parser.add_argument("--val-users", type=int, default=5000)
    parser.add_argument("--grid", default=None,
                        help='JSON override of GRID, e.g. to extend a range whose edge won')
    parser.add_argument("--out", default="neighbors_tuning.csv")
    parser.add_argument("--reference", nargs="*", default=["ease"],
                        help="trained models of the run to score on the same val users")
    args = parser.parse_args()
    grid = {**GRID, **json.loads(args.grid)} if args.grid else GRID
    cfg = load_config()
    run_dir = Path(cfg.paths.artifacts) / args.run_id

    t = time.time()
    train = load_split(cfg.paths.lake, "train")
    val = load_split(cfg.paths.lake, "val", max_users=args.val_users, seed=cfg.seed + 1)
    logger.info(f"loaded in {time.time() - t:.0f}s")
    popularity = np.asarray((train.grade > 0).sum(axis=0), np.float64).ravel() + 1.0

    rows = []
    for name in args.reference:
        m = load_pickle(run_dir / f"{name}.pkl")
        res = evaluate_model(m.score, val, val.model_input("positives_graded"), popularity,
                             ks=(10, 20))
        rows.append({"model": name, "input": "positives_graded", "ndcg@10": res["ndcg@10"],
                     "ndcg@20": res["ndcg@20"], "recall@20": res["recall@20"],
                     "cov@10": res["coverage@10"]})
        logger.info(f"reference {name}: ndcg@10={res['ndcg@10']:.4f}")

    def record(model: str, inp: str, params: dict, m) -> None:
        t0 = time.time()
        res = evaluate_model(m.score, val, val.model_input(inp), popularity, ks=(10, 20))
        rows.append({"model": model, "input": inp, **params,
                     "ndcg@10": res["ndcg@10"], "ndcg@20": res["ndcg@20"],
                     "recall@20": res["recall@20"], "cov@10": res["coverage@10"]})
        logger.info(f"{model} {inp} {params}: ndcg@10={res['ndcg@10']:.4f} "
                    f"({time.time() - t0:.0f}s)")

    for inp in grid["inputs"]:
        x = train.model_input(inp)
        t = time.time()
        gram = cross_gram(x, x)
        logger.info(f"item gram ({inp}) in {time.time() - t:.0f}s")
        g = grid["itemknn"]
        for k, shrink in itertools.product(g["k"], g["shrink"]):
            record("itemknn", inp, {"k": k, "shrink": shrink},
                   ItemKNN(k=k, shrink=shrink).from_gram(gram))
        del gram

        deg_i = np.asarray((x > 0).sum(axis=0), np.float64).ravel()
        g = grid["rp3beta"]
        for alpha in g["alpha"]:
            t = time.time()
            walk = RP3beta.walk_gram(x, alpha)
            logger.info(f"walk gram ({inp}, alpha={alpha}) in {time.time() - t:.0f}s")
            for beta, k in itertools.product(g["beta"], g["k"]):
                record("rp3beta", inp, {"alpha": alpha, "beta": beta, "k": k},
                       RP3beta(alpha=alpha, beta=beta, k=k).from_gram(walk, deg_i))
            del walk
        pd.DataFrame(rows).to_csv(run_dir / args.out, index=False)

    table = pd.DataFrame(rows)
    for model, part in table.groupby("model"):
        best = part.sort_values("ndcg@10", ascending=False).head(5)
        print(f"\n{model}: top-5 on val\n{best.round(4).to_string(index=False)}")


if __name__ == "__main__":
    main()
