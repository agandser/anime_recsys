"""CatBoost ranker for the final recommendation list.

The model receives candidates with retrieval scores and user/item features,
then learns a YetiRank objective.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoost, Pool
from loguru import logger

_META_COLUMNS = {"user_idx", "anime_idx", "label", "user_id", "anime_id", "group_id"}


class RankerModel:
    """CatBoost Learning-to-Rank model."""

    def __init__(
        self,
        iterations: int = 500,
        learning_rate: float = 0.05,
        depth: int = 6,
        loss_function: str = "YetiRank",
        eval_metric: str = "NDCG:top=10",
        early_stopping_rounds: int | None = 50,
        task_type: str = "CPU",
        devices: str | None = None,
        random_seed: int = 42,
        verbose: int = 100,
    ) -> None:
        self.early_stopping_rounds = early_stopping_rounds
        self.params = {
            "iterations": iterations,
            "learning_rate": learning_rate,
            "depth": depth,
            "loss_function": loss_function,
            "eval_metric": eval_metric,
            "random_seed": random_seed,
            "verbose": verbose,
            "allow_writing_files": False,
            "task_type": task_type,
        }
        if devices is not None:
            self.params["devices"] = devices
        if early_stopping_rounds is not None:
            self.params["od_type"] = "Iter"
            self.params["od_wait"] = early_stopping_rounds
        self.model: CatBoost | None = None
        self.feature_columns: list[str] = []

    def _get_feature_columns(self, df: pd.DataFrame) -> list[str]:
        return [c for c in df.columns if c not in _META_COLUMNS]

    def _sanitize_feature_frame(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for col in self.feature_columns:
            if col not in df.columns:
                df[col] = 0.0
            df[col] = np.nan_to_num(
                df[col].to_numpy(dtype=np.float32),
                nan=0.0,
                posinf=0.0,
                neginf=0.0,
            )
        return df

    def fit(
        self,
        train_features: pd.DataFrame,
        eval_features: pd.DataFrame | None = None,
    ) -> None:
        """Train CatBoost on per-user candidate groups."""
        train_features = train_features.sort_values("user_idx").reset_index(drop=True)
        if eval_features is not None:
            eval_features = eval_features.sort_values("user_idx").reset_index(drop=True)

        self.feature_columns = self._get_feature_columns(train_features)
        train_features = self._sanitize_feature_frame(train_features)
        if eval_features is not None:
            eval_features = self._sanitize_feature_frame(eval_features)
        logger.info(
            f"Training ranker with {len(self.feature_columns)} features: {self.feature_columns}"
        )

        train_pool = Pool(
            data=train_features[self.feature_columns],
            label=train_features["label"],
            group_id=train_features["user_idx"].values,
        )

        eval_pool = None
        if eval_features is not None:
            eval_pool = Pool(
                data=eval_features[self.feature_columns],
                label=eval_features["label"],
                group_id=eval_features["user_idx"].values,
            )

        self.model = CatBoost(self.params)
        fit_kwargs = {}
        if eval_pool is not None:
            fit_kwargs["use_best_model"] = True
        self.model.fit(train_pool, eval_set=eval_pool, **fit_kwargs)

        best_iteration = self.model.get_best_iteration()
        if best_iteration is not None:
            logger.info(f"Ranker training complete, best_iteration={best_iteration}")
        else:
            logger.info("Ranker training complete")

    def predict(self, features: pd.DataFrame) -> np.ndarray:
        """Predict relevance scores for candidates."""
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        missing_cols = [c for c in self.feature_columns if c not in features.columns]
        if missing_cols:
            logger.warning(f"Missing ranker features filled with 0: {missing_cols}")
            features = features.copy()
            for col in missing_cols:
                features[col] = 0.0
        features = self._sanitize_feature_frame(features)
        pool = Pool(data=features[self.feature_columns])
        return self.model.predict(pool)

    def get_feature_importance(self, train_pool: Pool | None = None) -> pd.DataFrame:
        """Return feature importance as a DataFrame."""
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        try:
            importance = self.model.get_feature_importance(data=train_pool)
        except Exception:
            importance = self.model.get_feature_importance(
                type="PredictionValuesChange",
                data=train_pool,
            )
        return pd.DataFrame({
            "feature": self.feature_columns,
            "importance": importance,
        }).sort_values("importance", ascending=False).reset_index(drop=True)

    def save(self, path: str) -> None:
        if self.model is None:
            raise RuntimeError("Model not fitted. Call fit() first.")
        p = Path(path)
        p.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(p / "ranker.cbm"))
        import json

        with open(p / "ranker_features.json", "w") as f:
            json.dump(self.feature_columns, f)
        logger.info(f"Ranker saved to {p}")

    @classmethod
    def load(cls, path: str) -> RankerModel:
        import json

        p = Path(path)
        instance = cls()
        instance.model = CatBoost()
        instance.model.load_model(str(p / "ranker.cbm"))
        with open(p / "ranker_features.json") as f:
            instance.feature_columns = json.load(f)
        logger.info(f"Ranker loaded from {p}")
        return instance
