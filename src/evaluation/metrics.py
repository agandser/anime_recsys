"""Ranking evaluation metrics: NDCG, MAP, HitRate, MRR.

All metrics operate on per-user ranked lists.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from loguru import logger


def ndcg_at_k(relevances: np.ndarray, k: int) -> float:
    """Normalized Discounted Cumulative Gain at position k."""
    relevances = relevances[:k]
    if len(relevances) == 0:
        return 0.0
    dcg = np.sum(relevances / np.log2(np.arange(2, len(relevances) + 2)))
    ideal = np.sort(relevances)[::-1]
    idcg = np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2)))
    if idcg == 0:
        return 0.0
    return float(dcg / idcg)


def ap_at_k(relevances: np.ndarray, k: int) -> float:
    """Average Precision at position k."""
    relevances = relevances[:k]
    if len(relevances) == 0 or relevances.sum() == 0:
        return 0.0
    cumsum = np.cumsum(relevances)
    precision_at_i = cumsum / np.arange(1, len(relevances) + 1)
    return float(np.sum(precision_at_i * relevances) / relevances.sum())


def hitrate_at_k(relevances: np.ndarray, k: int) -> float:
    """Hit Rate at position k: 1 if at least one relevant in top-k, else 0."""
    return float(np.any(relevances[:k] > 0))


def mrr_at_k(relevances: np.ndarray, k: int) -> float:
    """Mean Reciprocal Rank at position k."""
    relevances = relevances[:k]
    nonzero = np.nonzero(relevances)[0]
    if len(nonzero) == 0:
        return 0.0
    return float(1.0 / (nonzero[0] + 1))


METRIC_FUNCTIONS = {
    "ndcg": ndcg_at_k,
    "map": ap_at_k,
    "hitrate": hitrate_at_k,
    "mrr": mrr_at_k,
}


def evaluate_ranking(
    eval_df: pd.DataFrame,
    score_column: str = "score",
    top_k_values: list[int] | None = None,
    metrics: list[str] | None = None,
) -> pd.DataFrame:
    """Evaluate ranking quality across all users.

    Parameters
    ----------
    eval_df : DataFrame with columns [user_idx, anime_idx, label, score]
        - label: 1 for positive, 0 for negative
        - score: model's predicted relevance score
    score_column : column name for the predicted score
    top_k_values : list of K values to evaluate at
    metrics : list of metric names from METRIC_FUNCTIONS

    Returns
    -------
    DataFrame with metrics at each K value
    """
    if top_k_values is None:
        top_k_values = [5, 10, 20]
    if metrics is None:
        metrics = ["ndcg", "map", "hitrate", "mrr"]

    results: list[dict[str, float | int | str]] = []

    for user_idx, group in eval_df.groupby("user_idx"):
        # Sort by predicted score (descending)
        sorted_group = group.sort_values(score_column, ascending=False)
        relevances = sorted_group["label"].values.astype(float)

        for k in top_k_values:
            for metric_name in metrics:
                func = METRIC_FUNCTIONS[metric_name]
                value = func(relevances, k)
                results.append({
                    "user_idx": user_idx,
                    "metric": metric_name,
                    "k": k,
                    "value": value,
                })

    results_df = pd.DataFrame(results)

    # Aggregate: mean across users for each (metric, k)
    agg = results_df.groupby(["metric", "k"])["value"].mean().reset_index()
    agg.columns = ["metric", "k", "mean_value"]

    logger.info("Evaluation results:")
    for _, row in agg.iterrows():
        logger.info(f"  {row['metric']}@{int(row['k'])}: {row['mean_value']:.4f}")

    return agg


def compare_models(
    results: dict[str, pd.DataFrame],
) -> pd.DataFrame:
    """Compare evaluation results across multiple models.

    Parameters
    ----------
    results : dict mapping model_name → evaluation DataFrame from evaluate_ranking()

    Returns
    -------
    Wide-format comparison table
    """
    frames = []
    for name, df in results.items():
        df = df.copy()
        df["model"] = name
        frames.append(df)

    combined = pd.concat(frames, ignore_index=True)
    pivot = combined.pivot_table(
        index=["metric", "k"],
        columns="model",
        values="mean_value",
    ).reset_index()

    return pivot
