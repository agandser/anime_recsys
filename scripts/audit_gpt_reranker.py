"""Audit local candidate signals and the GPT reranker endpoint.

This script intentionally reads no secrets from files. To run the live GPT part,
start the API with ANIME_RECSYS_LLM_API_KEY configured and then execute:

    python scripts/audit_gpt_reranker.py
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import requests

API_URL = "http://localhost:8000"
OUT_PATH = Path("artifacts/gpt_reranker_audit.json")

RANKERS = [
    "catboost",
    "ease",
    "als",
    "bert4rec",
    "external_animerecbert",
    "multivae",
    "content",
    "text_description",
    "popular",
]

MODEL_ALIASES = {
    "ease": "ease",
    "ease_score": "ease",
    "als": "als",
    "als_score": "als",
    "catboost": "catboost",
    "popular": "popular",
    "bert4rec": "bert4rec",
    "external_animerecbert": "external_animerecbert",
    "anime_rec_bert": "external_animerecbert",
    "animerecbert": "external_animerecbert",
    "external_bert": "external_animerecbert",
    "multivae": "multivae",
    "content": "content",
    "text_description": "text_description",
    "gpt_candidate": "gpt_candidate",
}

TASKS = [
    {
        "name": "dark_psychological",
        "query": (
            "Хочу мрачный психологический триллер после Death Note и Monster, "
            "без боевого сёнена и без комедии."
        ),
        "ratings": [{"anime_id": 2, "score": 10}, {"anime_id": 217, "score": 10}],
        "expected_primary": ["text_description", "gpt_candidate", "als"],
        "expected_support": ["ease", "catboost"],
        "expected_seed_strategy": ["profile_and_prompt", "prompt_titles_only"],
    },
    {
        "name": "space_adult_cool",
        "query": (
            "Хочу взрослую стильную космическую фантастику после Cowboy Bebop: "
            "нуар, приключения, без школьной романтики."
        ),
        "ratings": [{"anime_id": 12, "score": 10}, {"anime_id": 122, "score": 8}],
        "expected_primary": ["text_description", "als", "gpt_candidate"],
        "expected_support": ["catboost", "ease"],
        "expected_seed_strategy": ["profile_and_prompt", "prompt_titles_only"],
    },
    {
        "name": "battle_franchise",
        "query": (
            "Хочу бодрый баттл-сёнен или продолжения после Naruto, Attack on Titan "
            "и One Punch Man. Можно популярное, главное драйв."
        ),
        "ratings": [
            {"anime_id": 36, "score": 9},
            {"anime_id": 20, "score": 9},
            {"anime_id": 92, "score": 8},
        ],
        "expected_primary": ["als", "ease", "gpt_candidate"],
        "expected_support": ["catboost", "popular", "text_description"],
        "expected_seed_strategy": ["profile_and_prompt", "prompt_titles_only"],
    },
    {
        "name": "cozy_music",
        "query": (
            "Хочу уютное музыкальное или школьное slice of life после K-ON!, "
            "без тяжелого насилия и без мрачного триллера."
        ),
        "ratings": [
            {"anime_id": 521, "score": 9},
            {"anime_id": 781, "score": 9},
            {"anime_id": 140, "score": 8},
        ],
        "expected_primary": ["text_description", "als", "gpt_candidate"],
        "expected_support": ["content", "ease"],
        "expected_seed_strategy": ["profile_and_prompt", "prompt_titles_only"],
    },
    {
        "name": "mainstream_beginner",
        "query": (
            "Посоветуй максимально надежные популярные аниме для новичка, "
            "чтобы почти наверняка зашло."
        ),
        "ratings": [],
        "expected_primary": ["popular", "catboost", "gpt_candidate"],
        "expected_support": ["ease"],
        "expected_seed_strategy": ["gpt_candidates_only", "prompt_titles_only"],
    },
    {
        "name": "ignore_profile_prompt_titles",
        "query": (
            "Не ориентируйся на мой профиль. Хочу рекомендации строго по Monster "
            "и Death Note: мрачный психологический триллер без комедии."
        ),
        "ratings": [
            {"anime_id": 521, "score": 10},
            {"anime_id": 781, "score": 10},
            {"anime_id": 36, "score": 9},
        ],
        "expected_primary": ["text_description", "gpt_candidate", "als"],
        "expected_support": ["ease", "catboost"],
        "expected_seed_strategy": ["prompt_titles_only"],
    },
]


def post_json(path: str, payload: dict[str, Any], timeout: int = 90) -> tuple[int, Any]:
    response = requests.post(f"{API_URL}{path}", json=payload, timeout=timeout)
    try:
        body = response.json()
    except ValueError:
        body = response.text
    return response.status_code, body


def local_ranker_audit(task: dict[str, Any]) -> dict[str, Any]:
    result = {}
    if not task["ratings"]:
        return result
    for rank_by in RANKERS:
        status, body = post_json(
            "/recommend",
            {
                "user_ratings": task["ratings"],
                "top_k": 8,
                "rank_by": rank_by,
            },
            timeout=60,
        )
        result[rank_by] = {
            "status": status,
            "top_titles": [
                item["title"]
                for item in body.get("recommendations", [])[:8]
            ]
            if isinstance(body, dict)
            else [],
            "raw": body,
        }
    return result


def gpt_audit(task: dict[str, Any]) -> dict[str, Any]:
    status, body = post_json(
        "/recommend/gpt",
        {
            "query": task["query"],
            "user_ratings": task["ratings"],
            "top_k": 8,
            "candidate_pool_size": 80,
            "gpt_candidate_limit": 24,
            "fallback_rank_by": "catboost",
        },
        timeout=180,
    )
    if status != 200 or not isinstance(body, dict):
        return {"status": status, "body": body, "signal_eval": "skipped"}

    selected_models = [_normalize_model_name(name) for name in body.get("selected_models", [])]
    selected = set(selected_models)
    weights = {
        _normalize_model_name(model_name): weight
        for model_name, weight in body.get("model_weights", {}).items()
    }
    expected_primary = set(task["expected_primary"])
    expected_support = set(task["expected_support"])
    missing_primary = sorted(expected_primary - selected)
    unexpected_primary = sorted(
        model_name
        for model_name in selected - expected_primary - expected_support
        if float(weights.get(model_name, 0.0)) >= 0.15
    )
    return {
        "status": status,
        "summary": body.get("summary", ""),
        "intent": body.get("intent", ""),
        "seed_strategy": body.get("seed_strategy", ""),
        "profile_usage_reason": body.get("profile_usage_reason", ""),
        "selected_models": selected_models,
        "model_weights": weights,
        "missing_expected_primary": missing_primary,
        "unexpected_signals": unexpected_primary,
        "seed_strategy_ok": _seed_strategy_ok(
            body.get("seed_strategy", ""),
            task.get("expected_seed_strategy", []),
        ),
        "recommendations": [
            {
                "title": item["title"],
                "genres": item.get("genres", ""),
                "reason": item.get("reason", ""),
            }
            for item in body.get("recommendations", [])
        ],
        "gpt_candidate_matches": [
            item.get("title", "")
            for item in body.get("gpt_candidate_matches", [])
        ],
    }


def _normalize_model_name(name: Any) -> str:
    raw = str(name).strip().lower()
    return MODEL_ALIASES.get(raw, raw)


def _seed_strategy_ok(value: Any, expected: list[str]) -> bool | None:
    if not expected:
        return None
    base = str(value).split(":", 1)[0].strip().lower()
    return base in set(expected)


def main() -> None:
    audit = {"tasks": []}
    for task in TASKS:
        print(f"auditing {task['name']}...")
        audit["tasks"].append({
            "name": task["name"],
            "query": task["query"],
            "expected_primary": task["expected_primary"],
            "expected_support": task["expected_support"],
            "expected_seed_strategy": task.get("expected_seed_strategy", []),
            "local_rankers": local_ranker_audit(task),
            "gpt": gpt_audit(task),
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(audit, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"saved {OUT_PATH}")


if __name__ == "__main__":
    main()
