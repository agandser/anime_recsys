"""LLM-based intent interpretation and candidate reranking."""

from __future__ import annotations

import json
import os
import re
from typing import Any


class LLMConfigError(RuntimeError):
    """Raised when the LLM reranker is requested without API credentials."""


class GPTReranker:
    """Small OpenAI-compatible client for query-aware reranking.

    The recommender remains retrieval-first: the LLM only sees candidates that
    local models already found, plus compact model-rank signals and metadata.
    """

    def __init__(
        self,
        api_key: str | None = None,
        base_url: str | None = None,
        model: str | None = None,
    ) -> None:
        self.api_key = api_key or os.getenv("ANIME_RECSYS_LLM_API_KEY") or os.getenv(
            "OPENAI_API_KEY"
        )
        self.base_url = base_url or os.getenv(
            "ANIME_RECSYS_LLM_BASE_URL",
            "https://api.vsellm.ru/v1",
        )
        self.model = model or os.getenv(
            "ANIME_RECSYS_LLM_MODEL",
            "anthropic/claude-haiku-4.5",
        )

    @property
    def is_configured(self) -> bool:
        return bool(self.api_key)

    def rerank(
        self,
        query: str,
        context: dict[str, Any],
        top_k: int,
        plan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Interpret a request, rerank supplied candidates, and explain picks."""
        if not self.is_configured:
            raise LLMConfigError(
                "LLM API key is not configured. Set ANIME_RECSYS_LLM_API_KEY."
            )

        plan = plan or self._interpret_query(query, context)
        ranked = self._rank_candidates(query, context, plan, top_k)
        ranked.setdefault("intent", plan.get("intent", ""))
        ranked.setdefault("selected_models", plan.get("selected_models", []))
        ranked.setdefault("model_weights", plan.get("model_weights", {}))
        return _normalize_signal_report(ranked, context)

    def interpret_query(self, query: str, context: dict[str, Any]) -> dict[str, Any]:
        """Run the dedicated intent-planning LLM pass."""
        if not self.is_configured:
            raise LLMConfigError(
                "LLM API key is not configured. Set ANIME_RECSYS_LLM_API_KEY."
            )
        return self._interpret_query(query, context)

    def generate_candidates(
        self,
        query: str,
        context: dict[str, Any],
        limit: int = 24,
        plan: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Ask a separate LLM pass to propose title-level candidates."""
        if not self.is_configured:
            raise LLMConfigError(
                "LLM API key is not configured. Set ANIME_RECSYS_LLM_API_KEY."
            )

        payload = {
            "query": query,
            "profile": context.get("profile", [])[:20],
            "matched_seeds": context.get("matched_seeds", []),
            "local_candidate_examples": context.get("candidates", [])[:20],
            "model_guide": context.get("model_guide", {}),
            "intent_plan": plan or {},
            "limit": limit,
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are a separate GPT candidate generator for an anime "
                    "recommender. Propose anime titles that satisfy the user "
                    "request, including useful candidates that collaborative "
                    "models may miss. Return only valid JSON. Do not explain."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Generate candidate anime titles. Prefer canonical English "
                    "or romanized titles and include MAL ids only if you are "
                    "confident. JSON schema: "
                    '{"candidates": [{"title": string, "anime_id": integer|null, '
                    '"why_candidate": string}]}. '
                    f"Payload:\n{json.dumps(payload, ensure_ascii=False)}"
                ),
            },
        ]
        result = self._chat_json(messages)
        candidates = result.get("candidates", [])
        if not isinstance(candidates, list):
            result["candidates"] = []
        return result

    def _interpret_query(self, query: str, context: dict[str, Any]) -> dict[str, Any]:
        payload = {
            "query": query,
            "profile": context.get("profile", [])[:20],
            "matched_seeds": context.get("matched_seeds", []),
            "candidate_source": context.get("candidate_source"),
            "model_guide": context.get("model_guide", {}),
            "seed_strategy_guide": context.get("seed_strategy_guide", {}),
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an intent parser for an anime recommender. "
                    "Return only valid JSON. Choose which candidate model "
                    "signals matter for the user's need, including the "
                    "gpt_candidate signal when the query is semantic, niche, "
                    "or asks for mood/theme/story constraints. Do not invent "
                    "titles outside the provided profile or matched seeds. "
                    "Policy: for mood, plot, atmosphere, trope, or exclusion "
                    "requests, prefer text_description, gpt_candidate, and ALS; "
                    "for broad 'more like my ratings' requests, prefer catboost "
                    "and ALS; for franchise/continuation/co-watch requests, "
                    "prefer EASE and ALS; for beginner/mainstream requests, "
                    "allow popular and catboost. For anonymous prompt/profile "
                    "requests, do not select bert4rec, external_animerecbert, "
                    "or multivae as primary signals unless they are present in "
                    "the provided candidate signal_ranks. selected_models keys "
                    "must use exactly these lowercase ids only: catboost, ease, "
                    "als, bert4rec, external_animerecbert, multivae, content, "
                    "text_description, popular, gpt_candidate. "
                    "Model weights must use the same lowercase ids and values "
                    "between 0 and 1. If you expect GPT-proposed catalog matches "
                    "to help the final answer, include gpt_candidate explicitly. "
                    "Also choose seed_strategy before retrieval: profile_only, "
                    "prompt_titles_only, profile_and_prompt, or gpt_candidates_only. "
                    "If the prompt names specific anime as the desired basis and the "
                    "broader profile may distract, choose prompt_titles_only. If the "
                    "prompt asks for the user's general taste, choose profile_only. "
                    "If both profile and prompt titles matter, choose profile_and_prompt. "
                    "Only choose gpt_candidates_only when local seeds are weak or absent."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Interpret this recommendation request. JSON schema: "
                    '{"intent": string, "must_have": [string], '
                    '"avoid": [string], "tone": string, '
                    '"selected_models": [string], '
                    '"model_weights": {"model_name": number}, '
                    '"seed_strategy": string, '
                    '"selected_seed_anime_ids": [integer], '
                    '"profile_usage_reason": string, '
                    '"reasoning": string}. '
                    f"Request payload:\n{json.dumps(payload, ensure_ascii=False)}"
                ),
            },
        ]
        return self._chat_json(messages)

    def _rank_candidates(
        self,
        query: str,
        context: dict[str, Any],
        plan: dict[str, Any],
        top_k: int,
    ) -> dict[str, Any]:
        payload = {
            "query": query,
            "intent_plan": plan,
            "profile": context.get("profile", [])[:20],
            "available_profile": context.get("available_profile", [])[:20],
            "candidate_source": context.get("candidate_source"),
            "seed_strategy": context.get("seed_strategy"),
            "fallback_rank_by": context.get("fallback_rank_by"),
            "model_guide": context.get("model_guide", {}),
            "candidates": context.get("candidates", []),
            "top_k": top_k,
        }
        messages = [
            {
                "role": "system",
                "content": (
                    "You are an anime GPT reranker. You must choose only from "
                    "the provided candidates. Use signal_ranks as model evidence: "
                    "rank 1 is strongest inside this candidate pool. Prefer "
                    "titles matching the natural-language request over merely "
                    "high baseline scores, but keep weakly supported obscure "
                    "matches below strong supported matches. Use the supplied "
                    "intent_plan, but you may refine selected_models and weights "
                    "if the actual candidate pool suggests a better balance. "
                    "Never let popular, bert4rec, external_animerecbert, or "
                    "multivae dominate a precise mood/story request unless the "
                    "title also fits the text. "
                    "For each recommendation, explain the user-intent fit, not "
                    "just that a model scored it highly. selected_models and "
                    "model_weights must use exact lowercase model ids only. If "
                    "any selected item is supported by signal_ranks.gpt_candidate "
                    "or candidate_sources contains gpt_candidate, include "
                    "gpt_candidate in selected_models and model_weights. "
                    "Respect user exclusions strictly; do not justify a title "
                    "as matching if its genre/tone obviously violates an exclusion. "
                    "Return only valid JSON."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Rerank candidates and write short Russian explanations. "
                    "JSON schema: "
                    '{"summary": string, "intent": string, '
                    '"selected_models": [string], '
                    '"model_weights": {"model_name": number}, '
                    '"recommendations": ['
                    '{"anime_id": integer, "score": number, "reason": string}'
                    "]}. "
                    f"Payload:\n{json.dumps(payload, ensure_ascii=False)}"
                ),
            },
        ]
        result = self._chat_json(messages)
        recommendations = result.get("recommendations", [])
        if not isinstance(recommendations, list):
            result["recommendations"] = []
        return result

    def _chat_json(self, messages: list[dict[str, str]]) -> dict[str, Any]:
        try:
            from openai import OpenAI
        except ImportError as exc:
            raise LLMConfigError(
                "The openai package is not installed. Install project dependencies first."
            ) from exc

        client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        response = client.chat.completions.create(
            model=self.model,
            messages=messages,
            temperature=0.2,
        )
        content = response.choices[0].message.content or "{}"
        return _parse_json_object(content)


def _parse_json_object(content: str) -> dict[str, Any]:
    try:
        value = json.loads(content)
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", content, flags=re.DOTALL)
        if match is None:
            raise ValueError("LLM response did not contain a JSON object")
        value = json.loads(match.group(0))
    if not isinstance(value, dict):
        raise ValueError("LLM response JSON must be an object")
    return value


def _normalize_signal_report(result: dict[str, Any], context: dict[str, Any]) -> dict[str, Any]:
    """Normalize model ids and repair obvious source-reporting omissions."""
    aliases = {
        "ease_score": "ease",
        "als_score": "als",
        "text": "text_description",
        "semantic": "text_description",
        "anime_rec_bert": "external_animerecbert",
        "animerecbert": "external_animerecbert",
        "external_bert": "external_animerecbert",
    }
    allowed = {
        "catboost",
        "ease",
        "als",
        "bert4rec",
        "external_animerecbert",
        "multivae",
        "content",
        "text_description",
        "popular",
        "gpt_candidate",
    }

    def normalize_name(value: Any) -> str:
        raw = str(value).strip().lower()
        return aliases.get(raw, raw)

    selected = []
    for model_name in result.get("selected_models", []):
        normalized = normalize_name(model_name)
        if normalized in allowed and normalized not in selected:
            selected.append(normalized)

    weights = {}
    for model_name, weight in result.get("model_weights", {}).items():
        normalized = normalize_name(model_name)
        if normalized not in allowed:
            continue
        try:
            weights[normalized] = float(weight)
        except (TypeError, ValueError):
            continue

    candidate_by_id = {
        int(candidate["anime_id"]): candidate
        for candidate in context.get("candidates", [])
        if "anime_id" in candidate
    }
    uses_gpt_candidate = False
    for item in result.get("recommendations", []):
        try:
            anime_id = int(item["anime_id"])
        except (KeyError, TypeError, ValueError):
            continue
        candidate = candidate_by_id.get(anime_id, {})
        signal_ranks = candidate.get("signal_ranks", {})
        sources = candidate.get("candidate_sources", [])
        if "gpt_candidate" in signal_ranks or "gpt_candidate" in sources:
            uses_gpt_candidate = True
            break

    if uses_gpt_candidate and "gpt_candidate" not in selected:
        selected.append("gpt_candidate")
    if uses_gpt_candidate and "gpt_candidate" not in weights:
        weights["gpt_candidate"] = 0.2

    result["selected_models"] = selected
    result["model_weights"] = weights
    return result
