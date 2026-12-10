import numpy as np
import pytest

from anime_recsys.retrieval.filters import RequestFilters, VocabularyFilter

faiss = pytest.importorskip("faiss")

from anime_recsys.retrieval.faiss_index import ItemIndex  # noqa: E402


def _index() -> ItemIndex:
    # item 10 is the best match but adult, item 11 has no synopsis, 12 and 13 are fine
    emb = np.array([[1.0, 0.0], [0.95, 0.05], [0.9, 0.1], [0.0, 1.0]], np.float32)
    return ItemIndex(emb, ids=np.array([10, 11, 12, 13]),
                     is_adult=np.array([True, False, False, False]),
                     has_synopsis=np.array([True, False, True, True]))


def test_adult_hidden_by_default_and_shown_on_request():
    idx = _index()
    q = np.array([[1.0, 0.0]], np.float32)
    assert idx.search(q, k=1)[0][0, 0] == 11
    assert idx.search(q, k=1, include_adult=True)[0][0, 0] == 10


def test_plot_search_requires_synopsis_and_is_exact_among_allowed():
    idx = _index()
    ids, scores = idx.search(np.array([[1.0, 0.0]], np.float32), k=3, require_synopsis=True)
    assert ids[0].tolist() == [12, 13, -1]          # only two allowed items exist
    assert scores[0, 2] == -np.inf


def test_index_roundtrip_keeps_flags(tmp_path):
    _index().save(tmp_path / "ix")
    idx = ItemIndex.load(tmp_path / "ix")
    assert idx.search(np.array([[1.0, 0.0]], np.float32), k=1)[0][0, 0] == 11


def test_vocabulary_filter_masks_adult_and_excluded():
    vf = VocabularyFilter(np.array([10, 11, 12]), np.array([True, False, False]))
    scores = np.array([[3.0, 2.0, 1.0]])
    out = vf.apply(scores, RequestFilters(exclude_ids=frozenset({11})))
    assert np.isneginf(out[0, 0]) and np.isneginf(out[0, 1]) and out[0, 2] == 1.0
    assert vf.apply(scores, RequestFilters(include_adult=True))[0, 0] == 3.0
