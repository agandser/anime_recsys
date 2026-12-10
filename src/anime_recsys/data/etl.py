"""PySpark ETL: raw MAL ratings -> cleaned, split and labelled parquet lake.

Run:
    docker compose run --rm etl python -m anime_recsys.data.etl

Stages (each is a pure DataFrame -> DataFrame function, unit-tested in tests/test_etl.py):

1. clean          drop score 0 ("watched, not scored" on MAL) and duplicate (user, anime) pairs
2. kcore          iterative user/item frequency filter until both thresholds hold
3. split_users    deterministic hash split of *users* into train / val / test
4. split_holdout  for val/test users hide a share of ratings (holdout) and keep the rest as
                  the visible fold-in profile; train users are fully visible
5. restrict_vocab item vocabulary = items rated by enough *train* users (models are trained
                  on train users only, an item they never saw cannot be scored)
6. add_labels     user stats from *visible* ratings only (no leakage from holdout) ->
                  binary label and graded relevance 0..3
7. index          dense user_idx / anime_idx for sparse matrices and embeddings

Why Spark: the full dataset is 148M ratings / 2.25 GB CSV. Pandas needs the whole
frame plus copies in RAM for groupby-heavy steps like the k-core loop; Spark streams and
spills, and the same job scales out unchanged with spark-submit.
"""

from __future__ import annotations

import json
import os
import time
from pathlib import Path

from loguru import logger
from pyspark.sql import DataFrame, SparkSession, Window
from pyspark.sql import functions as F
from pyspark.sql import types as T

from anime_recsys.config import EtlConfig, LabelConfig, PipelineConfig, load_config

RATINGS_SCHEMA = T.StructType(
    [
        T.StructField("userID", T.IntegerType(), False),
        T.StructField("animeID", T.IntegerType(), False),
        T.StructField("rating", T.IntegerType(), False),
    ]
)

_HASH_BUCKETS = 1_000_000


def build_spark(app_name: str = "anime-recsys-etl") -> SparkSession:
    return (
        SparkSession.builder.appName(app_name)
        .master(os.environ.get("SPARK_MASTER", "local[*]"))
        .config("spark.driver.memory", os.environ.get("SPARK_DRIVER_MEMORY", "8g"))
        .config("spark.sql.shuffle.partitions", os.environ.get("SPARK_SHUFFLE_PARTITIONS", "64"))
        .config("spark.sql.adaptive.enabled", "true")
        .config("spark.sql.session.timeZone", "UTC")
        .getOrCreate()
    )


def read_ratings(spark: SparkSession, path: str | Path) -> DataFrame:
    return (
        spark.read.csv(str(path), header=True, schema=RATINGS_SCHEMA)
        .withColumnRenamed("userID", "user_id")
        .withColumnRenamed("animeID", "anime_id")
    )


# ---------------------------------------------------------------- stages


def clean(ratings: DataFrame) -> DataFrame:
    """Keep explicit 1..10 scores, one row per (user, anime)."""
    return ratings.where(F.col("rating").between(1, 10)).dropDuplicates(["user_id", "anime_id"])


def kcore(ratings: DataFrame, min_user: int, min_item: int, max_iter: int) -> DataFrame:
    """Iteratively drop sparse users and items.

    Removing a sparse item can push a user below the threshold and vice versa,
    so a single pass is not enough. Stops when a pass removes nothing.
    """
    df = ratings
    for it in range(1, max_iter + 1):
        before = df.count()
        good_items = (
            df.groupBy("anime_id").count().where(F.col("count") >= min_item).select("anime_id")
        )
        df = df.join(F.broadcast(good_items), "anime_id")
        good_users = (
            df.groupBy("user_id").count().where(F.col("count") >= min_user).select("user_id")
        )
        df = df.join(good_users, "user_id").cache()
        after = df.count()
        logger.info(f"k-core pass {it}: {before:,} -> {after:,} ratings")
        if after == before:
            break
    return df


def _unit_hash(*cols: str, seed: int) -> F.Column:
    """Deterministic pseudo-uniform value in [0, 1) from column values and a seed."""
    h = F.xxhash64(F.lit(seed), *[F.col(c) for c in cols])
    return F.pmod(h, F.lit(_HASH_BUCKETS)) / F.lit(float(_HASH_BUCKETS))


def split_users(ratings: DataFrame, fractions: dict[str, float], seed: int) -> DataFrame:
    """Assign every user to train / val / test. Users never cross splits."""
    u = _unit_hash("user_id", seed=seed)
    train_end = fractions["train"]
    val_end = train_end + fractions["val"]
    split = (
        F.when(u < train_end, F.lit("train"))
        .when(u < val_end, F.lit("val"))
        .otherwise(F.lit("test"))
    )
    return ratings.withColumn("split", split)


def split_holdout(ratings: DataFrame, holdout_fraction: float, seed: int) -> DataFrame:
    """Mark hidden holdout ratings for val/test users.

    The holdout is a random share of each user's ratings (the dataset has no
    timestamps, so a temporal split is impossible). Train users are fully visible.
    """
    r = _unit_hash("user_id", "anime_id", seed=seed + 1)
    is_holdout = (F.col("split") != "train") & (r < holdout_fraction)
    return ratings.withColumn("is_holdout", is_holdout)


def restrict_vocab(ratings: DataFrame, min_train_ratings: int) -> DataFrame:
    """Keep items with enough ratings from train users only."""
    vocab = (
        ratings.where(F.col("split") == "train")
        .groupBy("anime_id")
        .count()
        .where(F.col("count") >= min_train_ratings)
        .select("anime_id")
    )
    return ratings.join(F.broadcast(vocab), "anime_id")


def add_labels(ratings: DataFrame, cfg: LabelConfig) -> DataFrame:
    """Binary label + graded relevance from user-normalised z-score.

    User mean/std are computed on *visible* ratings only, so holdout labels never
    leak into the statistics a model could see at inference time.
    """
    visible = ratings.where(~F.col("is_holdout"))
    stats = visible.groupBy("user_id").agg(
        F.mean("rating").alias("user_mean"),
        F.coalesce(F.stddev_pop("rating"), F.lit(0.0)).alias("user_std"),
        F.count("*").alias("user_n_visible"),
    )
    df = ratings.join(stats, "user_id")
    z = F.when(F.col("user_std") > 0, (F.col("rating") - F.col("user_mean")) / F.col("user_std"))
    df = df.withColumn("z", F.coalesce(z, F.lit(0.0)).cast("float"))

    label = (F.col("rating") >= cfg.positive_threshold).cast("tinyint")
    grade = label
    for cutoff in cfg.grade_z_cutoffs:
        grade = grade + (label * (F.col("z") > cutoff).cast("int"))
    return df.withColumn("label", label).withColumn("grade", grade.cast("tinyint"))


def drop_unevaluable_users(ratings: DataFrame, min_holdout_positives: int) -> DataFrame:
    """Val/test users need a non-empty profile and at least N holdout positives."""
    per_user = ratings.groupBy("user_id", "split").agg(
        F.sum((~F.col("is_holdout")).cast("int")).alias("n_visible"),
        F.sum((F.col("is_holdout") & (F.col("label") == 1)).cast("int")).alias("n_hold_pos"),
    )
    keep = per_user.where(
        (F.col("split") == "train")
        | ((F.col("n_visible") > 0) & (F.col("n_hold_pos") >= min_holdout_positives))
    ).select("user_id")
    return ratings.join(keep, "user_id")


def build_item_index(ratings: DataFrame) -> DataFrame:
    """anime_idx ordered by train popularity (idx 0 = most rated)."""
    counts = ratings.where(F.col("split") == "train").groupBy("anime_id").count()
    w = Window.orderBy(F.col("count").desc(), F.col("anime_id"))
    return counts.withColumn("anime_idx", (F.row_number().over(w) - 1).cast("int")).select(
        "anime_id", "anime_idx"
    )


def build_user_index(ratings: DataFrame) -> DataFrame:
    """Contiguous user_idx *within each split*, so each split maps to its own matrix."""
    users = ratings.select("user_id", "split").distinct()
    w = Window.partitionBy("split").orderBy("user_id")
    return users.withColumn("user_idx", (F.row_number().over(w) - 1).cast("int"))


def item_stats(ratings: DataFrame) -> DataFrame:
    """Item statistics from train users only (safe to use as ranker features)."""
    train = ratings.where(F.col("split") == "train")
    return train.groupBy("anime_idx", "anime_id").agg(
        F.count("*").alias("n_ratings"),
        F.mean("rating").cast("float").alias("mean_rating"),
        F.coalesce(F.stddev_pop("rating"), F.lit(0.0)).cast("float").alias("std_rating"),
        F.mean("label").cast("float").alias("positive_share"),
        F.mean("z").cast("float").alias("mean_user_z"),
    )


# ---------------------------------------------------------------- driver


def run(cfg: PipelineConfig, spark: SparkSession) -> dict:
    etl: EtlConfig = cfg.etl
    out = Path(cfg.paths.lake)
    report: dict = {"config": etl.model_dump(), "labels": cfg.labels.model_dump()}
    t0 = time.time()

    raw = read_ratings(spark, cfg.paths.raw_ratings)
    report["raw_ratings"] = raw.count()

    df = clean(raw)
    report["clean_ratings"] = df.count()

    df = kcore(df, etl.min_ratings_per_user, etl.min_ratings_per_item, etl.max_kcore_iterations)
    df = split_users(df, etl.split_fractions, cfg.seed)
    df = split_holdout(df, etl.holdout_fraction, cfg.seed)
    df = restrict_vocab(df, etl.min_ratings_per_item)
    df = add_labels(df, cfg.labels)
    df = drop_unevaluable_users(df, etl.min_holdout_positives).cache()

    items = build_item_index(df).cache()
    users = build_user_index(df).cache()
    df = df.join(F.broadcast(items), "anime_id").join(users, ["user_id", "split"])

    (
        df.select(
            "split", "user_idx", "anime_idx", "user_id", "anime_id", "rating",
            "is_holdout", "label", "grade", "z",
        )
        .repartition(48, "split", "user_idx")
        .sortWithinPartitions("user_idx", "anime_idx")
        .write.mode("overwrite")
        .partitionBy("split")
        .parquet(str(out / "interactions"))
    )

    user_table = df.groupBy("split", "user_idx", "user_id").agg(
        F.first("user_mean").cast("float").alias("user_mean"),
        F.first("user_std").cast("float").alias("user_std"),
        F.first("user_n_visible").alias("n_visible"),
        F.sum(F.col("is_holdout").cast("int")).alias("n_holdout"),
    )
    user_table.coalesce(4).write.mode("overwrite").parquet(str(out / "users"))
    item_stats(df).coalesce(1).write.mode("overwrite").parquet(str(out / "items"))

    summary = (
        df.groupBy("split")
        .agg(
            F.countDistinct("user_id").alias("users"),
            F.count("*").alias("ratings"),
            F.sum(F.col("is_holdout").cast("int")).alias("holdout_ratings"),
            F.mean("label").alias("positive_share"),
        )
        .toPandas()
    )
    report["splits"] = summary.set_index("split").to_dict(orient="index")
    report["n_items"] = items.count()
    report["grade_distribution"] = {
        str(r["grade"]): r["count"] for r in df.groupBy("grade").count().collect()
    }
    report["seconds"] = round(time.time() - t0, 1)

    with open(out / "etl_report.json", "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, default=float)
    logger.info(f"ETL done in {report['seconds']}s: {json.dumps(report['splits'], default=float)}")
    return report


def main() -> None:
    cfg = load_config()
    spark = build_spark()
    try:
        run(cfg, spark)
    finally:
        spark.stop()


if __name__ == "__main__":
    main()
