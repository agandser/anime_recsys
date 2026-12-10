"""Quality gate + promotion: the last two steps of the retraining DAG.

    python -m anime_recsys.pipeline.gate --run-id 20261210 [--promote]

A retrained run replaces production only if, on the held-out test users:
  1. it is not more than `max_relative_drop` worse than the production run, separately
     for full profiles and for anonymous short profiles (a model can get better on
     heavy users and worse on newcomers — the average would hide it);
  2. it clears absolute floors (catches a silently broken ETL: empty splits, label bugs);
  3. its catalog coverage did not collapse (a "recommend the top-50 to everyone" model
     can still have decent NDCG);
  4. it beats the popularity baseline trained in the same run on every variant.

Production is a pointer file, artifacts/production.json -> {"run_id": ...}. Promotion
rewrites it atomically; the API resolves its model directory through it on start, so a
rollback is "point back to the previous run id and restart".
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

from loguru import logger

from anime_recsys.config import GateConfig, load_config

POINTER = "production.json"


@dataclass
class Check:
    name: str
    value: float | None
    threshold: float | None
    passed: bool


def _metric(report: dict, variant: str, metric: str) -> float | None:
    v = report.get(variant, {}).get(metric)
    return None if v is None else float(v)


def evaluate_gate(candidate: dict, production: dict | None, baselines: dict | None,
                  cfg: GateConfig) -> list[Check]:
    """`candidate` / `production`: ranker reports {variant: {metric: value}};
    `baselines`: the candidate run's metrics.json {model: {variant: {...}}}."""
    checks: list[Check] = []
    for variant in cfg.variants:
        value = _metric(candidate, variant, cfg.metric)
        if value is None:
            checks.append(Check(f"{variant}: {cfg.metric} reported", None, None, False))
            continue
        if production is not None and (prod := _metric(production, variant, cfg.metric)):
            limit = prod * (1 - cfg.max_relative_drop)
            checks.append(Check(f"{variant}: {cfg.metric} vs production", value, limit,
                                value >= limit))
        if variant in cfg.min_metric:
            floor = cfg.min_metric[variant]
            checks.append(Check(f"{variant}: {cfg.metric} floor", value, floor, value >= floor))
        if cfg.must_beat and baselines and cfg.must_beat in baselines:
            base = _metric(baselines[cfg.must_beat], variant, cfg.metric)
            if base is not None:
                checks.append(Check(f"{variant}: beats {cfg.must_beat}", value, base,
                                    value > base))
    cov = _metric(candidate, cfg.variants[0], "coverage@10")
    checks.append(Check("coverage@10", cov, cfg.min_coverage,
                        cov is not None and cov >= cfg.min_coverage))
    return checks


def read_pointer(artifacts: Path) -> str | None:
    p = artifacts / POINTER
    return json.loads(p.read_text())["run_id"] if p.exists() else None


def promote(artifacts: Path, run_id: str, gate_report: dict | None = None) -> None:
    """Atomic pointer swap: write a temp file, then rename over the old pointer."""
    previous = read_pointer(artifacts)
    body = {"run_id": run_id, "previous_run_id": previous,
            "promoted_at": datetime.now(timezone.utc).isoformat(),
            "gate": gate_report}
    tmp = artifacts / f".{POINTER}.tmp"
    tmp.write_text(json.dumps(body, indent=2))
    os.replace(tmp, artifacts / POINTER)
    logger.info(f"promoted {run_id} (previous: {previous})")


def _ranker_report(run_dir: Path) -> dict | None:
    p = run_dir / "ranker" / "report.json"
    return json.loads(p.read_text())["ranker"] if p.exists() else None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--promote", action="store_true", help="promote if the gate passes")
    args = parser.parse_args()

    cfg = load_config()
    artifacts = Path(cfg.paths.artifacts)
    run_dir = artifacts / args.run_id
    candidate = _ranker_report(run_dir)
    if candidate is None:
        logger.error(f"{run_dir}: no ranker report, nothing to gate")
        sys.exit(1)
    prod_id = read_pointer(artifacts)
    production = _ranker_report(artifacts / prod_id) if prod_id and prod_id != args.run_id else None
    metrics_path = run_dir / "metrics.json"
    baselines = json.loads(metrics_path.read_text()) if metrics_path.exists() else None

    checks = evaluate_gate(candidate, production, baselines, cfg.gate)
    passed = all(c.passed for c in checks)
    report = {"run_id": args.run_id, "production_run_id": prod_id, "passed": passed,
              "checks": [asdict(c) for c in checks]}
    (run_dir / "gate.json").write_text(json.dumps(report, indent=2))
    for c in checks:
        mark = "ok  " if c.passed else "FAIL"
        logger.info(f"[{mark}] {c.name}: {c.value} (threshold {c.threshold})")
    if not passed:
        logger.error(f"gate FAILED for {args.run_id}; production stays at {prod_id}")
        sys.exit(1)
    logger.info(f"gate passed for {args.run_id}")
    if args.promote:
        promote(artifacts, args.run_id, report)


if __name__ == "__main__":
    main()
