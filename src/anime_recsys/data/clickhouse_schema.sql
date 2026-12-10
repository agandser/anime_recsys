-- ClickHouse is the analytical store of the project:
--   * offline: the cleaned lake is loaded here, ranker features are aggregated with SQL
--   * online : the API writes every served recommendation and user action to `events`,
--              which is what you would use for CTR / coverage dashboards and the next
--              training set in a real product.

CREATE TABLE IF NOT EXISTS recsys.ratings
(
    split       LowCardinality(String),
    user_idx    UInt32,
    anime_idx   UInt16,
    user_id     UInt32,
    anime_id    UInt32,
    rating      UInt8,
    is_holdout  Bool,
    label       UInt8,
    grade       UInt8,
    z           Float32
)
ENGINE = MergeTree
PARTITION BY split
ORDER BY (split, user_idx, anime_idx);

CREATE TABLE IF NOT EXISTS recsys.items
(
    anime_idx      UInt16,
    anime_id       UInt32,
    n_ratings      UInt32,
    mean_rating    Float32,
    std_rating     Float32,
    positive_share Float32,
    mean_user_z    Float32
)
ENGINE = MergeTree
ORDER BY anime_idx;

CREATE TABLE IF NOT EXISTS recsys.anime_tags
(
    anime_id UInt32,
    tag      LowCardinality(String),
    weight   Float32,
    source   LowCardinality(String)
)
ENGINE = MergeTree
ORDER BY (tag, anime_id);

CREATE TABLE IF NOT EXISTS recsys.anime_relations
(
    anime_id         UInt32,
    related_anime_id UInt32,
    relation         LowCardinality(String)
)
ENGINE = MergeTree
ORDER BY (anime_id, related_anime_id);

CREATE TABLE IF NOT EXISTS recsys.anime_staff
(
    anime_id UInt32,
    staff_id UInt32,
    name     String,
    role     LowCardinality(String)
)
ENGINE = MergeTree
ORDER BY (staff_id, anime_id);

CREATE TABLE IF NOT EXISTS recsys.anime_studios
(
    anime_id  UInt32,
    studio_id UInt32,
    studio    LowCardinality(String)
)
ENGINE = MergeTree
ORDER BY (studio_id, anime_id);

-- Online event log written by the API (batched inserts).
CREATE TABLE IF NOT EXISTS recsys.events
(
    ts           DateTime64(3, 'UTC'),
    request_id   UUID,
    session_id   String,
    event        LowCardinality(String),   -- impression | click | rate | query
    anime_id     Nullable(UInt32),
    position     Nullable(UInt16),
    score        Nullable(Float32),
    mode         LowCardinality(String),   -- feed | similar | search | ask
    model_version LowCardinality(String),
    payload      String                    -- JSON with request details
)
ENGINE = MergeTree
PARTITION BY toYYYYMM(ts)
ORDER BY (event, ts)
TTL toDateTime(ts) + INTERVAL 180 DAY;

-- Item-level aggregates the ranker uses, refreshed on every pipeline run.
-- Kept as a view so the SQL is the single definition of the feature.
CREATE OR REPLACE VIEW recsys.item_features AS
SELECT
    i.anime_idx,
    i.anime_id,
    i.n_ratings,
    log1p(i.n_ratings)                         AS log_n_ratings,
    i.mean_rating,
    i.std_rating,
    i.positive_share,
    i.mean_user_z,
    countDistinct(r.related_anime_id)          AS n_related,
    countDistinctIf(r.related_anime_id, r.relation = 'PREQUEL') > 0 AS has_prequel
FROM recsys.items AS i
LEFT JOIN recsys.anime_relations AS r ON r.anime_id = i.anime_id
GROUP BY i.anime_idx, i.anime_id, i.n_ratings, i.mean_rating, i.std_rating,
         i.positive_share, i.mean_user_z;
