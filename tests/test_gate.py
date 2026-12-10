from __future__ import annotations

import json

from anime_recsys.config import GateConfig
from anime_recsys.pipeline.gate import evaluate_gate, promote, read_pointer

CFG = GateConfig(variants=["test", "test_short5"], max_relative_drop=0.01,
                 min_metric={"test": 0.3}, min_coverage=0.05, must_beat="popular")


def report(full: float, short: float, cov: float = 0.2) -> dict:
    return {"test": {"ndcg@10": full, "coverage@10": cov}, "test_short5": {"ndcg@10": short}}


BASE = {"popular": {"test": {"ndcg@10": 0.19}, "test_short5": {"ndcg@10": 0.19}}}


def test_gate_passes_a_better_run():
    checks = evaluate_gate(report(0.52, 0.30), report(0.51, 0.29), BASE, CFG)
    assert all(c.passed for c in checks)


def test_gate_catches_regression_on_short_profiles_hidden_by_full_gain():
    checks = evaluate_gate(report(0.55, 0.27), report(0.51, 0.29), BASE, CFG)
    failed = [c.name for c in checks if not c.passed]
    assert failed == ["test_short5: ndcg@10 vs production"]


def test_gate_floors_coverage_and_baseline_without_production():
    checks = evaluate_gate(report(0.25, 0.18, cov=0.01), None, BASE, CFG)
    failed = {c.name for c in checks if not c.passed}
    assert failed == {"test: ndcg@10 floor", "coverage@10", "test_short5: beats popular"}
    assert not any("vs production" in c.name for c in checks)   # first run: no comparison


def test_missing_variant_fails():
    checks = evaluate_gate({"test": {"ndcg@10": 0.5, "coverage@10": 0.2}}, None, None, CFG)
    assert not all(c.passed for c in checks)


def test_promote_swaps_pointer_and_remembers_previous(tmp_path):
    assert read_pointer(tmp_path) is None
    promote(tmp_path, "run-a")
    promote(tmp_path, "run-b", {"passed": True})
    body = json.loads((tmp_path / "production.json").read_text())
    assert body["run_id"] == "run-b" and body["previous_run_id"] == "run-a"
    assert read_pointer(tmp_path) == "run-b"


def test_api_follows_the_production_pointer(tmp_path):
    from anime_recsys.serving.settings import resolve_run_dir

    assert resolve_run_dir(None, tmp_path) == tmp_path / "v2-baselines"
    promote(tmp_path, "20261211")
    assert resolve_run_dir(None, tmp_path) == tmp_path / "20261211"
    assert str(resolve_run_dir("pinned/run", tmp_path)) == str(tmp_path.__class__("pinned/run"))


def _etl_report() -> dict:
    return json.loads(open("tests/fixtures/etl_report.json", encoding="utf-8").read())


def test_data_checks_pass_on_the_real_report_shape():
    from anime_recsys.config import load_config
    from anime_recsys.pipeline.data_checks import check_etl_report

    assert check_etl_report(_etl_report(), load_config()) == []


def test_data_checks_catch_broken_etl():
    from anime_recsys.config import load_config
    from anime_recsys.pipeline.data_checks import check_etl_report

    bad = _etl_report()
    bad["splits"]["test"]["holdout_ratings"] = 0
    bad["clean_ratings"] = bad["raw_ratings"] // 2
    problems = check_etl_report(bad, load_config())
    assert any("no holdout" in p for p in problems) and any("survived" in p for p in problems)
