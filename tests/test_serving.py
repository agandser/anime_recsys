from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scipy.sparse import csr_matrix

from anime_recsys.config import LabelConfig, load_config
from anime_recsys.models.ease import EASE
from anime_recsys.models.popular import Popular
from anime_recsys.ranking.context import ItemContext
from anime_recsys.ranking.features import Source
from anime_recsys.retrieval.filters import RequestFilters
from anime_recsys.serving.cache import NullCache, request_key
from anime_recsys.serving.profile import profile_split
from anime_recsys.serving.recommender import Recommender, diversify

N = 8


def test_profile_split_matches_etl_label_definition():
    labels = LabelConfig(positive_threshold=7, grade_z_cutoffs=[0.0, 1.0])
    ratings = {10: 10, 11: 8, 12: 7, 13: 3, 999: 9}          # 999 is outside the vocab
    d = profile_split(ratings, {10: 0, 11: 1, 12: 2, 13: 3}, 5, labels)
    r = np.array([10, 8, 7, 3], np.float32)
    z = (r - r.mean()) / r.std()                              # population std, as in Spark
    # grade = label * (1 + [z>0] + [z>1]); 10: z=1.18 -> 3, 8: z=0.39 -> 2, 7: z=0 -> 1
    assert d.grade.toarray()[0].tolist() == [3, 2, 1, 0, 0]
    np.testing.assert_allclose(d.z.toarray()[0, :4], z, rtol=1e-5, atol=1e-5)
    assert d.rating.nnz == 4 and d.holdout == {}


def test_profile_split_constant_ratings_has_zero_z_but_keeps_entries():
    d = profile_split({1: 8, 2: 8}, {1: 0, 2: 1}, 3, LabelConfig())
    assert d.z.nnz == 2 and np.allclose(d.z.data, 0, atol=1e-5)
    assert d.grade.toarray()[0].tolist() == [1, 1, 0]


def test_diversify_caps_titles_per_franchise():
    franchise = np.array([0, 0, 0, 1, -1, -1])
    out = diversify(np.arange(6), franchise, k=4, max_per_franchise=1)
    assert out.tolist() == [0, 3, 4, 5]
    assert diversify(np.arange(6), franchise, k=3, max_per_franchise=None).tolist() == [0, 1, 2]


def test_request_key_is_order_insensitive_and_versioned():
    a = request_key("feed", "v1", {"k": 10, "r": [[1, 9]]})
    b = request_key("feed", "v1", {"r": [[1, 9]], "k": 10})
    assert a == b and a != request_key("feed", "v2", {"k": 10, "r": [[1, 9]]})


# ------------------------------------------------------------------ synthetic recommender


def _catalog() -> pd.DataFrame:
    return pd.DataFrame({
        "anime_id": np.arange(100, 100 + N),
        "title": [f"Title {i}" for i in range(N)],
        "title_english": [f"Show {i}" for i in range(N)],
        "title_romaji": [None] * N, "alternative_title": [None] * N,
        "synonyms": [[] for _ in range(N)],
        "is_adult": [False] * (N - 1) + [True],
        "franchise_id": [0, 0, 1, 2, 3, 4, 5, 6],
        "year": pd.array([2000 + i for i in range(N)], dtype="Int64"),
        "format": ["TV"] * N, "mal_type": ["TV"] * N,
        "episodes": pd.array([12] * N, dtype="Int64"),
        "genres": [["Drama"] for _ in range(N)], "cover_url": [None] * N,
        "anilist_score": [70.0] * N, "synopsis": ["A long enough synopsis. " * 5] * N,
        "anilist_popularity": np.arange(N, dtype=float),
    })


def _recommender() -> Recommender:
    # two co-watch blocks: {0,1,2,3} and {4,5,6,7}
    x = np.zeros((40, N), np.float32)
    x[:20, :4] = 1
    x[20:, 4:] = 1
    train = csr_matrix(x)
    feats = pd.DataFrame({"item_log_n_ratings": np.log1p(np.arange(N, dtype=float))},
                         index=np.arange(N))
    one = lambda rows, cols, shape: csr_matrix(  # noqa: E731
        (np.ones(len(rows), np.float32), (rows, cols)), shape=shape)
    ctx = ItemContext(anime_ids=np.arange(100, 100 + N), item_features=feats,
                      studio=one(range(N), [0] * N, (N, 1)), director=one([0], [0], (N, 1)),
                      franchise=one(range(N), [0, 0, 1, 2, 3, 4, 5, 6], (N, 7)),
                      prequel=one([1], [0], (N, N)))
    sources = [Source("ease", EASE(l2=1.0, device="cpu").fit(train), "graded", 4),
               Source("popular", Popular().fit(train), "graded", 2)]
    return Recommender(load_config(), _catalog(), ctx, sources, ranker=None,
                       text_index=None, model_version="test")


class _FakeEncoder:
    """Maps every query to one fixed direction and records what it was asked to encode."""

    def __init__(self, vec: np.ndarray) -> None:
        self.vec, self.seen = vec, []

    def encode(self, texts, normalize_embeddings=True):
        self.seen.extend(texts)
        return self.vec[None, :]


def test_search_uses_spec_prefix_and_popularity_prior():
    from anime_recsys.retrieval.faiss_index import ItemIndex

    rec = _recommender()
    # titles 100 and 101 are equally close to the query; 101 is more popular
    emb = np.eye(N, dtype=np.float32)
    emb[1] = emb[0]
    rec.search_index = ItemIndex(emb, np.arange(100, 100 + N))
    rec._encoder = _FakeEncoder(emb[0])
    pop = np.log1p(np.arange(N, dtype=float))
    rec.search_spec.update(query_prefix="", popularity_weight=0.0)
    rec._pop_z = pd.Series((pop - pop.mean()) / pop.std(), index=rec.catalog.index)

    assert {o["anime_id"] for o in rec.search("q", k=2)} == {100, 101}
    rec.search_spec["popularity_weight"] = 0.05
    out = rec.search("q", k=2)
    assert [o["anime_id"] for o in out] == [101, 100]      # the tie goes to popularity
    assert out[0]["similarity"] == pytest.approx(1.0)      # raw cosine is still reported
    assert rec._encoder.seen[-1] == "q"                    # bge-m3: no "query: " prefix


def test_low_rated_franchise_is_explained_and_can_be_hidden():
    from anime_recsys.serving.explain import template_text

    rec = _recommender()
    # 100 and 101 share franchise 0 (101 is the sequel); 101 is rated far below the rest
    profile = {101: 2, 102: 10, 103: 9}
    out = {o["anime_id"]: o for o in rec.recommend(profile, k=5)}
    assert 100 in out
    low = [r for r in out[100]["reasons"] if r["kind"] == "franchise_rated_low"]
    assert low and low[0]["anime_id"] == 101 and low[0]["rating"] == 2
    assert "из этой франшизы вы оценили на 2" in template_text(out[100]["reasons"])

    hidden = rec.recommend(profile, k=5,
                           filters=RequestFilters(hide_disliked_franchises=True))
    assert 100 not in {o["anime_id"] for o in hidden}

    # the sequel of a disliked title already says so via "continuation": no duplicate
    seq = {o["anime_id"]: o for o in rec.recommend({100: 2, 102: 10, 103: 9}, k=5)}[101]
    kinds = [r["kind"] for r in seq["reasons"]]
    assert "continuation" in kinds and "franchise_rated_low" not in kinds


def test_single_model_mode_ranks_by_that_model_and_explains_linear_ones():
    rec = _recommender()
    profile = {104: 9, 105: 10}
    ease = rec.recommend(profile, k=3, model="ease")
    assert ease[0]["anime_id"] == 106                       # same co-watch block
    assert ease[0]["reasons"][0]["kind"] == "because_you_liked"
    assert ease[0]["reasons"][-1] == {"kind": "sources", "names": ["ease"]}
    pop = rec.recommend(profile, k=3, model="popular")
    assert [o["anime_id"] for o in pop] != [o["anime_id"] for o in ease]
    with pytest.raises(KeyError):
        rec.recommend(profile, k=3, model="nope")


def test_api_model_selector_validates_and_separates_cache():
    from fastapi.testclient import TestClient

    from anime_recsys.serving.api import create_app
    from anime_recsys.serving.events import NullEventLogger
    from anime_recsys.serving.settings import Settings

    app = create_app(recommender=_recommender(), cache=DictCache(), events=NullEventLogger(),
                     settings=Settings.from_env(), llm=None)
    with TestClient(app) as client:
        assert client.get("/health").json()["models"] == ["ranker", "ease", "popular"]
        body = {"ratings": [{"anime_id": 104, "rating": 9}], "k": 3}
        a = client.post("/recommend", json=body).json()
        b = client.post("/recommend", json={**body, "model": "popular"}).json()
        assert not b["cached"] and a["items"] != b["items"]
        assert client.post("/recommend", json={**body, "model": "nope"}).status_code == 422


def test_recommend_excludes_rated_and_adult_and_explains():
    rec = _recommender()
    out = rec.recommend({104: 9, 105: 10}, k=5)
    ids = [o["anime_id"] for o in out]
    assert 104 not in ids and 105 not in ids
    assert 107 not in ids                          # adult title filtered by default
    assert ids[0] == 106                           # same co-watch block wins
    because = [r for r in out[0]["reasons"] if r["kind"] == "because_you_liked"]
    assert because and {b["anime_id"] for b in because} <= {104, 105}

    adult = rec.recommend({104: 9, 105: 10}, k=5, filters=RequestFilters(include_adult=True))
    assert 107 in [o["anime_id"] for o in adult]


def test_recommend_empty_profile_falls_back_to_popular_with_diversity():
    out = _recommender().recommend({}, k=3, max_per_franchise=1)
    assert out[0]["reasons"] == [{"kind": "popular"}]
    fr = [_catalog().set_index("anime_id").loc[o["anime_id"], "franchise_id"] for o in out]
    assert len(set(fr)) == len(fr)


def test_similar_skips_own_franchise():
    out = _recommender().similar(100, k=3)
    assert 101 not in [o["anime_id"] for o in out]          # 101 shares franchise 0
    assert out[0]["anime_id"] in {102, 103}


def test_lookup_prefers_prefix_matches():
    out = _recommender().lookup("show 3")
    assert out[0]["anime_id"] == 103


# ------------------------------------------------------------------ API


class DictCache:
    def __init__(self):
        self.store = {}

    def get(self, key):
        return self.store.get(key)

    def set(self, key, value):
        self.store[key] = value


def test_api_recommend_caches_and_logs_impressions():
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from anime_recsys.serving.api import create_app
    from anime_recsys.serving.events import NullEventLogger
    from anime_recsys.serving.settings import Settings

    events = NullEventLogger()
    app = create_app(recommender=_recommender(), cache=DictCache(), events=events,
                     settings=Settings.from_env(), llm=None)
    with TestClient(app) as client:
        body = {"ratings": [{"anime_id": 104, "rating": 9}], "k": 3}
        first = client.post("/recommend", json=body).json()
        second = client.post("/recommend", json=body).json()
        assert not first["cached"] and second["cached"]
        assert first["items"] == second["items"] and len(first["items"]) == 3
        assert sum(r[3] == "impression" for r in events.rows) == 6

        assert client.post("/recommend", json={"ratings": [{"anime_id": 1, "rating": 11}]}
                           ).status_code == 422
        assert client.get("/anime/1").status_code == 404
        assert client.get("/anime/lookup", params={"q": "show"}).status_code == 200
        assert client.post("/events", json={"event": "click", "anime_id": 104}
                           ).status_code == 202
        health = client.get("/health").json()
        assert health["model_version"] == "test" and health["llm"] is False
        assert all(it["explanation"] for it in first["items"])


def test_null_cache_is_always_a_miss():
    c = NullCache()
    c.set("k", {"items": []})
    assert c.get("k") is None


# ------------------------------------------------------------------ ask / LLM


def test_rule_plan_extracts_named_example_titles():
    from anime_recsys.llm.query_parser import rule_plan

    p = rule_plan("мрачный детектив в духе Monster, сериал не старше 2010 года")
    assert p.reference_titles == ["Monster"] and p.exclude_references == ["Monster"]
    assert "Monster" not in p.search_text and p.search_text.startswith("мрачный детектив")
    assert rule_plan("что-то как «Тетрадь смерти» но про школу").reference_titles == [
        "Тетрадь смерти"]
    bebop = rule_plan("like Cowboy Bebop but in a fantasy world")
    assert bebop.reference_titles == ["Cowboy Bebop"]
    assert bebop.search_text == "but in a fantasy world"
    # a lowercase word after "как" is not a title
    assert rule_plan("аниме, где герои живут как обычные люди").reference_titles == []


def test_rule_plan_extracts_years_formats_and_known_tags():
    from anime_recsys.llm.query_parser import rule_plan

    p = rule_plan("психологический фильм после 2015 про mecha", {"mecha", "romance"})
    assert p.year_min == 2015 and p.formats == ["MOVIE"] and p.tags == ["mecha"]
    assert p.parser == "rules" and p.search_text.startswith("психологический")
    d = rule_plan("романтика 90-х")
    assert (d.year_min, d.year_max) == (1990, 1999)


class StubLLM:
    available = True

    def __init__(self, reply=None, error=None):
        self.reply, self.error = reply, error

    def chat_json(self, messages, **kw):
        if self.error:
            raise self.error
        return self.reply


def test_llm_parser_validates_tags_and_falls_back_on_errors():
    from anime_recsys.llm.query_parser import QueryParser

    vocab = ["mecha", "romance", "psychological"]
    good = StubLLM({"search_text": "a pilot and a giant robot", "tags": ["Mecha", "made up"],
                    "formats": ["tv", "cartoon"], "year_min": 2000})
    plan = QueryParser(good, vocab).parse("меха сериал")
    assert plan.parser == "llm" and plan.tags == ["mecha"] and plan.formats == ["TV"]

    broken = QueryParser(StubLLM(error=TimeoutError("boom")), vocab).parse("меха 2010-х")
    assert broken.parser == "rules" and broken.year_min == 2010
    assert QueryParser(None, vocab).parse("romance").tags == ["romance"]
    # the user switched the LLM off: rules even though a client is configured
    assert QueryParser(good, vocab).parse("меха сериал", use_llm=False).parser == "rules"


def test_plan_filter_keeps_explicit_constraints_and_tags_only_boost():
    from anime_recsys.llm.query_parser import QueryPlan

    tags = pd.DataFrame({"anime_id": [100, 101, 102, 103], "tag": ["mecha", "mecha", "romance",
                                                                   "gore"],
                         "weight": [1.0, 0.9, 0.2, 1.0]})
    rec = _recommender()
    rec.__init__(rec.cfg, _catalog(), rec.ctx, rec.sources, None, None, "test", tags=tags)
    assert rec.plan_filter(QueryPlan(search_text="x", tags=["mecha"])) is None   # no filter
    allowed = rec.plan_filter(QueryPlan(search_text="x", year_min=2002, year_max=2005,
                                        exclude_tags=["gore"], formats=["tv"]))
    assert set(allowed) == {102, 104, 105}            # 2002..2005 minus gore title 103
    match = rec.tag_match(np.array([100, 101, 102]), ["mecha", "romance"])
    assert match.tolist() == [0.5, 0.5, 0.0]          # romance on 102 is below the weight cut
    assert "romance" not in rec.tag_titles


def test_template_explanations_merge_liked_titles():
    from anime_recsys.serving.explain import template_text

    text = template_text([{"kind": "because_you_liked", "title": "Monster"},
                          {"kind": "because_you_liked", "title": "Death Note"},
                          {"kind": "studio_you_rate_high"}])
    assert text.startswith("Вам понравились «Monster» и «Death Note»")


def test_llm_references_must_be_written_in_the_request():
    from anime_recsys.llm.query_parser import QueryParser

    reply = {"search_text": "a boy finds a deadly notebook",
             "references": [{"as_written": "Тетради смерти", "title": "Death Note"},
                            {"as_written": "", "title": "Monster"},
                            {"as_written": "Another", "title": "Another"}]}
    plan = QueryParser(StubLLM(reply), []).parse("что-то в духе Тетради смерти")
    assert plan.reference_titles == ["Death Note"] and plan.exclude_references == ["Death Note"]

    # a common word the LLM mapped to a title steers the search but hides nothing
    weak = {"search_text": "x", "references": [{"as_written": "тетрадь", "title": "Death Note"}]}
    plan = QueryParser(StubLLM(weak), []).parse("парень находит тетрадь, которая убивает")
    assert plan.reference_titles == ["Death Note"] and plan.exclude_references == []


def test_admin_reload_is_disabled_without_token_and_checks_it():
    pytest.importorskip("fastapi")
    import dataclasses

    from fastapi.testclient import TestClient

    from anime_recsys.serving.api import create_app
    from anime_recsys.serving.settings import Settings

    base = dataclasses.replace(Settings.from_env(), admin_token=None)
    with TestClient(create_app(recommender=_recommender(), cache=DictCache(), settings=base,
                               llm=None)) as client:
        assert client.post("/admin/reload").status_code == 404
    locked = dataclasses.replace(base, admin_token="s3cret")
    with TestClient(create_app(recommender=_recommender(), cache=DictCache(), settings=locked,
                               llm=None)) as client:
        assert client.post("/admin/reload", headers={"X-Admin-Token": "nope"}).status_code == 403


def test_order_franchises_release_and_grouped():
    from anime_recsys.serving.recommender import order_franchises

    # items 0..5; franchise A = {0, 2, 4} released 2010, 2005, 2015; B = {1}; -1 = {3, 5}
    franchise = np.array([7, 8, 7, -1, 7, -1])
    year = np.array([2010, 2000, 2005, np.nan, 2015, 1999], dtype=float)
    order = np.array([4, 1, 0, 3, 2, 5])
    assert order_franchises(order, franchise, year, "model").tolist() == [4, 1, 0, 3, 2, 5]
    # A keeps its slots 0, 2, 4 but fills them oldest first
    assert order_franchises(order, franchise, year, "release").tolist() == [2, 1, 0, 3, 4, 5]
    # A is pulled together at its first slot, oldest first
    assert order_franchises(order, franchise, year, "grouped").tolist() == [2, 0, 4, 1, 3, 5]


def test_extra_ranker_uses_its_own_candidate_pool():
    class ByPopularity:
        def predict(self, x):
            return x["popular_score"].to_numpy()

    base = _recommender()
    rec = Recommender(base.cfg, _catalog(), base.ctx, base.sources, ranker=None,
                      text_index=None, model_version="test",
                      extra_rankers={"ranker_pop": {"model": ByPopularity(),
                                                    "features": ["popular_score"],
                                                    "sources": ["popular"]}})
    assert list(rec.rankers) == ["ranker", "ranker_pop"]
    assert [s.name for s in rec.ranker_pools["ranker_pop"]] == ["popular"]
    out = rec.recommend({104: 9, 105: 10}, k=2, model="ranker_pop")
    names = {n for o in out for r in o["reasons"] if r["kind"] == "sources" for n in r["names"]}
    assert names <= {"popular"}


def test_discovery_scores_penalise_popularity_and_known_franchises():
    from anime_recsys.serving.recommender import discovery_scores

    scores = np.array([3.0, 2.0, 1.0, -np.inf])
    log_pop = np.array([9.0, 1.0, 1.0, 5.0])
    cont = np.array([False, False, True, False])
    assert np.array_equal(discovery_scores(scores, log_pop, cont, 0.0, 0.0), scores)
    out = discovery_scores(scores, log_pop, cont, 2.0, 0.0)
    assert np.isneginf(out[3])
    assert out[1] > out[0]                         # a big popularity penalty flips the leader
    out = discovery_scores(scores, log_pop, cont, 0.0, 5.0)
    assert out[2] < out[1] - 4                     # sequel of a rated franchise pushed down


def test_insert_finds_and_head_mask():
    from anime_recsys.serving.recommender import head_mask, insert_finds

    # the two biggest titles hold 30 % of all ratings (<= 1/3): they are the head
    pop = np.array([10.0, 15, 10, 15, 10, 10, 10, 10, 10])
    assert np.flatnonzero(head_mask(pop)).tolist() == [1, 3]
    order = np.arange(10)
    is_find = np.zeros(10, bool)
    is_find[[7, 9]] = True
    out, finds = insert_finds(order, is_find, 2, positions=(1, 3))
    assert finds == {7, 9}
    assert out.tolist() == [0, 7, 1, 9, 2, 3, 4, 5, 6, 8]
    same, none = insert_finds(order, is_find, 0)
    assert same is order and none == set()


def test_mmr_order_trades_relevance_for_novelty():
    from anime_recsys.serving.recommender import mmr_order

    # items 0 and 1 are identical in content, 2 is different and slightly less relevant
    v = csr_matrix(np.array([[1, 0], [1, 0], [0, 1]], np.float32))
    order, rel = np.array([0, 1, 2]), np.array([1.0, 0.95, 0.9])
    assert mmr_order(order, rel, v, lam=1.0, n=3).tolist() == [0, 1, 2]
    assert mmr_order(order, rel, v, lam=0.5, n=3).tolist() == [0, 2, 1]


def test_api_discovery_presets_validate_and_separate_cache():
    from fastapi.testclient import TestClient

    from anime_recsys.serving.api import create_app
    from anime_recsys.serving.events import NullEventLogger
    from anime_recsys.serving.settings import Settings

    app = create_app(recommender=_recommender(), cache=DictCache(), events=NullEventLogger(),
                     settings=Settings.from_env(), llm=None)
    with TestClient(app) as client:
        body = {"ratings": [{"anime_id": 104, "rating": 9}], "k": 3}
        client.post("/recommend", json=body)
        for preset in ("off", "more", "surprise", "finds"):
            r = client.post("/recommend", json={**body, "filters": {"discovery": preset,
                                                                     "genre_diversity": True}})
            assert r.status_code == 200 and not r.json()["cached"]
        bad = client.post("/recommend", json={**body, "filters": {"discovery": "max"}})
        assert bad.status_code == 422


def test_finds_only_mode_puts_new_non_head_franchises_first():
    rec = _recommender()
    out = rec.recommend({104: 9, 105: 10}, k=4, discovery="finds")
    flags = [any(r["kind"] == "find" for r in o["reasons"]) for o in out]
    # finds come first, anything after them is only filler when the pool runs out
    assert flags == sorted(flags, reverse=True)
    with pytest.raises(ValueError):
        rec.recommend({104: 9}, k=4, discovery="max")
    with pytest.raises(ValueError):
        rec.recommend({104: 9}, k=4, discovery="finds", finds_depth="abyss")


def test_deeper_finds_exclude_more_popular_titles():
    rec = _recommender()
    heads = [rec.vocab_heads[d].sum() for d in ("known", "deeper", "underground")]
    assert heads == sorted(heads)                    # deeper = a bigger head is excluded
    assert all(rec.vocab_heads["underground"][rec.vocab_heads["known"]])
    deep = rec.recommend({104: 9, 105: 10}, k=4, discovery="finds", finds_depth="underground")
    pos = {int(a): i for i, a in enumerate(rec.vocab_ids)}
    for o in deep:
        if any(r["kind"] == "find" for r in o["reasons"]):
            assert not rec.vocab_heads["underground"][pos[o["anime_id"]]]
