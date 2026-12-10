from __future__ import annotations

import pytest

pyspark = pytest.importorskip("pyspark")

from pyspark.sql import Row, SparkSession  # noqa: E402

from anime_recsys.config import LabelConfig  # noqa: E402
from anime_recsys.data import etl  # noqa: E402

pytestmark = pytest.mark.spark


@pytest.fixture(scope="module")
def spark():
    session = (
        SparkSession.builder.master("local[2]")
        .appName("etl-tests")
        .config("spark.sql.shuffle.partitions", "4")
        .config("spark.ui.enabled", "false")
        .getOrCreate()
    )
    yield session
    session.stop()


def _ratings(spark, rows):
    return spark.createDataFrame([Row(user_id=u, anime_id=a, rating=r) for u, a, r in rows])


def test_clean_drops_unscored_and_duplicates(spark):
    df = _ratings(spark, [(1, 1, 0), (1, 2, 8), (1, 2, 8), (1, 3, 11), (2, 1, 5)])
    out = {(r.user_id, r.anime_id) for r in etl.clean(df).collect()}
    assert out == {(1, 2), (2, 1)}


def test_kcore_iterates_until_stable(spark):
    # item 3 has one rating -> removed; then user 2 drops to 1 rating -> removed;
    # then item 2 drops to 1 rating -> removed. A single pass would keep user 2.
    rows = [(1, 1, 8), (1, 2, 8), (2, 2, 8), (2, 3, 8), (3, 1, 8), (3, 4, 8), (4, 4, 8),
            (4, 1, 8)]
    out = etl.kcore(_ratings(spark, rows), min_user=2, min_item=2, max_iter=10)
    users = {r.user_id for r in out.select("user_id").distinct().collect()}
    items = {r.anime_id for r in out.select("anime_id").distinct().collect()}
    assert 2 not in users
    assert items == {1, 4}


def test_user_split_is_deterministic_and_disjoint(spark):
    rows = [(u, a, 8) for u in range(200) for a in range(3)]
    df = _ratings(spark, rows)
    fr = {"train": 0.6, "val": 0.2, "test": 0.2}
    a = etl.split_users(df, fr, seed=7).select("user_id", "split").distinct()
    b = etl.split_users(df, fr, seed=7).select("user_id", "split").distinct()
    assert sorted(a.collect()) == sorted(b.collect())
    per_user = a.groupBy("user_id").count().where("count > 1").count()
    assert per_user == 0
    shares = {r.split: r["count"] / 200 for r in a.groupBy("split").count().collect()}
    assert shares["train"] == pytest.approx(0.6, abs=0.12)


def test_train_users_have_no_holdout(spark):
    rows = [(u, a, 8) for u in range(100) for a in range(10)]
    df = etl.split_users(_ratings(spark, rows), {"train": 0.5, "val": 0.25, "test": 0.25}, 1)
    df = etl.split_holdout(df, 0.3, seed=1)
    assert df.where("split = 'train' AND is_holdout").count() == 0
    assert df.where("split != 'train' AND is_holdout").count() > 0


def test_labels_use_visible_ratings_only(spark):
    rows = [
        Row(user_id=1, anime_id=1, rating=6, is_holdout=False),
        Row(user_id=1, anime_id=2, rating=8, is_holdout=False),
        Row(user_id=1, anime_id=3, rating=10, is_holdout=True),  # must not move the mean
        Row(user_id=2, anime_id=1, rating=9, is_holdout=False),  # std 0 -> z 0
    ]
    df = etl.add_labels(spark.createDataFrame(rows), LabelConfig(positive_threshold=7))
    got = {(r.user_id, r.anime_id): r for r in df.collect()}
    assert got[(1, 1)].user_mean == pytest.approx(7.0)
    assert got[(1, 1)].label == 0 and got[(1, 1)].grade == 0
    assert got[(1, 2)].label == 1 and got[(1, 2)].grade == 2   # z = +1 -> > 0, not > 1
    assert got[(1, 3)].grade == 3                              # z = +3
    assert got[(2, 1)].z == 0.0 and got[(2, 1)].grade == 1


def test_item_index_is_dense_and_popularity_ordered(spark):
    rows = [Row(anime_id=a, split="train") for a in [5] * 3 + [9] * 2 + [7]]
    idx = {r.anime_id: r.anime_idx for r in etl.build_item_index(spark.createDataFrame(rows))
           .collect()}
    assert idx == {5: 0, 9: 1, 7: 2}
