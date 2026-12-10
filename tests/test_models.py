from __future__ import annotations

import numpy as np
import pytest
from scipy.sparse import csr_matrix

from anime_recsys.evaluation.protocol import top_k_unseen
from anime_recsys.models.popular import Popular


def _blocks(n_users: int = 60) -> csr_matrix:
    """Two taste clusters: users like items {0,1,2} or items {3,4,5}."""
    rows, cols = [], []
    for u in range(n_users):
        group = [0, 1, 2] if u % 2 == 0 else [3, 4, 5]
        for i in group:
            rows.append(u)
            cols.append(i)
    return csr_matrix((np.ones(len(rows), np.float32), (rows, cols)), shape=(n_users, 6))


def test_top_k_unseen_masks_seen_items():
    scores = np.array([[5.0, 4.0, 3.0, 2.0]])
    seen = csr_matrix(np.array([[1, 0, 1, 0]], dtype=np.float32))
    assert top_k_unseen(scores, seen, 2).tolist() == [[1, 3]]


def test_popular_ignores_profile():
    m = Popular().fit(_blocks())
    s = m.score(csr_matrix((2, 6), dtype=np.float32))
    assert s.shape == (2, 6) and np.allclose(s[0], s[1])


@pytest.mark.parametrize("model_name", ["ease", "als"])
def test_fold_in_recovers_cluster(model_name):
    pytest.importorskip("torch")
    if model_name == "ease":
        from anime_recsys.models.ease import EASE

        model = EASE(l2=1.0, device="cpu")
    else:
        pytest.importorskip("implicit")
        from anime_recsys.models.als import ALS

        model = ALS(factors=4, iterations=10, regularization=0.01, alpha=5.0)
    model.fit(_blocks())
    # anonymous profile that only liked item 0 -> items 1, 2 must outrank 3, 4, 5
    profile = csr_matrix(np.array([[1, 0, 0, 0, 0, 0]], dtype=np.float32))
    top = top_k_unseen(model.score(profile), profile, 2)[0]
    assert set(top.tolist()) == {1, 2}


def test_multivae_recovers_cluster():
    pytest.importorskip("torch")
    from anime_recsys.models.multivae import MultiVAE

    model = MultiVAE(hidden=16, latent=4, epochs=60, batch_size=16, lr=1e-2,
                     anneal_steps=10, device="cpu", dropout=0.2)
    model.fit(_blocks(120))
    profile = csr_matrix(np.array([[0, 0, 0, 1, 0, 0]], dtype=np.float32))
    top = top_k_unseen(model.score(profile), profile, 2)[0]
    assert set(top.tolist()) == {4, 5}


def test_masked_set_recovers_cluster_and_ignores_order():
    pytest.importorskip("torch")
    from anime_recsys.models.masked_set import MaskedSetTransformer

    ratings = _blocks(200)
    ratings.data[:] = 9.0
    grades = ratings.copy()
    grades.data[:] = 2.0
    model = MaskedSetTransformer(d=32, heads=2, layers=1, ff=64, max_len=4, epochs=40,
                                 batch_size=50, lr=5e-3, dropout=0.0, device="cpu")
    model.fit(ratings, grades)
    profile = csr_matrix(np.array([[9, 0, 0, 0, 0, 0]], dtype=np.float32))
    top = top_k_unseen(model.score(profile), profile, 2)[0]
    assert set(top.tolist()) == {1, 2}

    # permutation invariance: no positional signal, so a profile's item order is irrelevant
    import torch

    model.net.eval()
    with torch.no_grad():
        a = model.net(torch.tensor([[0, 1, 7]]), torch.tensor([[9, 8, 0]]))[0, 2]
        b = model.net(torch.tensor([[1, 0, 7]]), torch.tensor([[8, 9, 0]]))[0, 2]
    assert torch.allclose(a, b, atol=1e-5)


def test_masked_set_plateau_stops_early_and_keeps_best(tmp_path):
    pytest.importorskip("torch")
    from anime_recsys.models.masked_set import MaskedSetTransformer

    ratings = _blocks(100)
    ratings.data[:] = 9.0
    grades = ratings.copy()
    grades.data[:] = 2.0
    model = MaskedSetTransformer(d=16, heads=2, layers=1, ff=32, max_len=4, epochs=50,
                                 batch_size=50, lr=5e-3, dropout=0.0, device="cpu",
                                 schedule="plateau", warmup_steps=1, patience=3,
                                 lr_patience=1, lr_factor=0.5)
    vals = iter([0.1, 0.3, 0.2, 0.2, 0.2, 0.9, 0.9])     # best at epoch 2, then flat
    ckpt = tmp_path / "bert.ckpt.pt"
    model.fit(ratings, grades, val_callback=lambda m: next(vals), checkpoint=ckpt)
    assert len(model.history) == 5                        # 2 + patience 3
    lrs = [h["lr"] for h in model.history]
    assert lrs[4] < lrs[3] < lrs[2] == lrs[1]             # halved after each stale epoch
    import torch

    assert torch.load(ckpt)["epoch"] == 2

    with pytest.raises(ValueError):
        MaskedSetTransformer(schedule="plateau", device="cpu").fit(ratings, grades)


def test_masked_set_warm_start_continues_and_never_ends_worse(tmp_path):
    pytest.importorskip("torch")
    import torch

    from anime_recsys.models.masked_set import MaskedSetTransformer

    ratings = _blocks(100)
    ratings.data[:] = 9.0
    grades = ratings.copy()
    grades.data[:] = 2.0
    kw = dict(d=16, heads=2, layers=1, ff=32, max_len=4, batch_size=50, lr=5e-3,
              dropout=0.0, device="cpu", schedule="plateau", warmup_steps=1, patience=2)
    ckpt = tmp_path / "bert.ckpt.pt"
    first = MaskedSetTransformer(epochs=3, **kw)
    first.fit(ratings, grades, val_callback=lambda m: 0.5, checkpoint=ckpt)   # best = epoch 1
    assert torch.load(ckpt)["epoch"] == 1

    vals = iter([0.5, 0.4, 0.45, 0.3])        # loaded state scores 0.5, nothing beats it
    resumed = MaskedSetTransformer(epochs=10, init_from=str(ckpt), **kw)
    resumed.fit(ratings, grades, val_callback=lambda m: next(vals))
    assert resumed.history[0]["epoch"] == 1 and "init_from" in resumed.history[0]
    assert [h["epoch"] for h in resumed.history[1:]] == [2, 3]     # numbering continues
    loaded = torch.load(ckpt)["state"]
    for k, v in resumed.net.state_dict().items():                  # kept the loaded weights
        assert torch.equal(v.cpu(), loaded[k].cpu())


def test_candidate_overrides_parse_yaml_values():
    from anime_recsys.config import load_config
    from anime_recsys.training.candidates import apply_overrides

    cfg = load_config()
    apply_overrides(cfg, ["bert.lr=0.0005", "bert.init_from=a/b.pt", "ease.l2=100"])
    assert cfg.models["bert"]["lr"] == 0.0005 and cfg.models["bert"]["init_from"] == "a/b.pt"
    assert cfg.models["ease"]["l2"] == 100


def test_merge_metrics_combines_parallel_task_outputs(tmp_path):
    import json

    from anime_recsys.training.candidates import merge_metrics

    (tmp_path / "metrics.json").write_text(json.dumps({"old": {"x": 1}}))
    (tmp_path / "metrics_ease.json").write_text(json.dumps({"ease": {"test": {"ndcg@10": 0.5}}}))
    (tmp_path / "metrics_bert.json").write_text(json.dumps({"bert": {"test": {"ndcg@10": 0.6}}}))
    merged = merge_metrics(tmp_path)
    assert set(merged) == {"old", "ease", "bert"}
    assert json.loads((tmp_path / "metrics.json").read_text()) == merged


def _random_interactions(seed: int = 0, users: int = 60, items: int = 12):
    rng = np.random.default_rng(seed)
    dense = (rng.random((users, items)) < 0.3) * rng.integers(1, 4, (users, items))
    return csr_matrix(dense.astype(np.float32))


def test_cross_gram_matches_scipy_in_chunks():
    from anime_recsys.models.neighbors import cross_gram

    x = _random_interactions()
    w = np.linspace(0.5, 2.0, x.shape[0])
    expected = (x.T @ csr_matrix(x.multiply(w[:, None]))).toarray()
    np.testing.assert_allclose(cross_gram(x, x, w, device="cpu", chunk=7), expected,
                               rtol=1e-5, atol=1e-5)


def test_itemknn_is_shrunk_cosine_with_top_k_neighbours_per_target():
    from anime_recsys.models.neighbors import ItemKNN

    x = _random_interactions(1)
    m = ItemKNN(k=3, shrink=2.0, device="cpu").fit(x)
    g = (x.T @ x).toarray()
    n = np.sqrt(np.diag(g))
    s = g / (np.outer(n, n) + 2.0)
    np.fill_diagonal(s, 0)
    w = m.W.toarray()
    for j in range(x.shape[1]):                      # each target keeps its 3 best items
        top = np.sort(np.argsort(-s[:, j])[:3])
        assert set(np.flatnonzero(w[:, j])) <= set(top)
        np.testing.assert_allclose(w[top, j][w[top, j] > 0], s[top, j][w[top, j] > 0],
                                   rtol=1e-5)
    assert m.score(x[:5]).shape == (5, x.shape[1])


def test_rp3beta_matches_the_random_walk_formula():
    from anime_recsys.models.neighbors import RP3beta

    x = _random_interactions(2)
    alpha, beta = 0.8, 0.4
    m = RP3beta(alpha=alpha, beta=beta, k=x.shape[1], device="cpu").fit(x)
    d = x.toarray()
    b = (d > 0).astype(float)
    deg_i = b.sum(0)
    p_ui = (d / np.maximum(d.sum(1, keepdims=True), 1e-9)) ** alpha   # P(j | u)^a
    p_iu = (b / np.maximum(deg_i, 1)).T ** alpha            # P(u | i)^a, binary
    w = p_iu @ p_ui / np.maximum(deg_i, 1)[None, :] ** beta
    np.fill_diagonal(w, 0)
    np.testing.assert_allclose(m.W.toarray(), w, rtol=1e-4, atol=1e-6)
