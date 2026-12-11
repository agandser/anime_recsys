"""Pack the files the API needs to serve (no training data, no user ratings) and upload
them to a Hugging Face model repo. The demo Space and `make demo` download that repo.

    python deploy/hf/bundle.py --repo <hf-user>/anime-recsys-artifacts            # upload
    python deploy/hf/bundle.py --repo <hf-user>/anime-recsys-artifacts --dry-run  # list only

Paths inside the repo mirror the project, so `hf download <repo> --local-dir .` puts
everything where `Settings.from_env()` looks by default.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from anime_recsys.config import load_config

RUN = Path("artifacts/runs/v2-baselines")
LAKE = Path("data/lake")


def serving_files(run: Path = RUN, lake: Path = LAKE) -> list[Path]:
    """Exactly what Recommender.load reads: the ranker's sources, the rankers, the search
    and "similar by description" indexes, offline metrics for /health, item-side lake."""
    cfg = load_config(Path("configs/pipeline.yaml"))
    files = []
    for name in cfg.ranker.sources:
        path = run / f"{name}.pkl"
        files.append(path if path.exists() else run / "content" / f"{name}.pkl")
    files += [run / "metrics.json", run / "content" / "search.json"]
    for d in [*sorted(run.glob("ranker*")), run / "content" / "faiss_search",
              run / "content" / "faiss_text", lake / "catalog", lake / "items"]:
        files += sorted(p for p in d.rglob("*") if p.is_file())
    missing = [p for p in files if not p.exists()]
    if missing:
        raise SystemExit(f"missing artifacts: {missing}")
    return files


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True, help="HF model repo, e.g. user/anime-recsys-artifacts")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    files = serving_files()
    total = sum(p.stat().st_size for p in files)
    for p in files:
        print(f"{p.stat().st_size / 2**20:9.1f} MB  {p.as_posix()}")
    print(f"{len(files)} files, {total / 2**30:.2f} GB")
    if args.dry_run:
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="model", exist_ok=True)
    api.upload_folder(
        repo_id=args.repo, repo_type="model", folder_path=".",
        allow_patterns=[p.as_posix() for p in files],
        commit_message="serving artifacts for the anime-recsys demo",
    )
    print(f"uploaded to https://huggingface.co/{args.repo}")


if __name__ == "__main__":
    main()
