"""Vibe agent: the LLM talks to the user and our trained models are its tools.

The search box embeds a synopsis-like text, so it finds plots, not moods. A user asking
for "something quiet and sad, like a rainy evening, but warm in the end" needs judgement:
read candidates, compare them with what they liked, refine. That is what an LLM is good at.
Picking titles from memory is what it is bad at. Hence the split (cf. InteRecAgent,
Huang et al. 2023):

  * the LLM plans and judges: which tool to call, how to phrase the search, which of the
    returned titles fit the mood, and how to say why;
  * the tools are our models: plot search (bge-m3 FAISS), co-watch neighbours (EASE),
    the CatBoost ranker on the user's profile, per-user CF scores, catalog details;
  * the answer may contain only titles that a tool returned in this conversation. Any
    other id is dropped server-side, so the agent cannot invent an anime.

The user's ratings are passed to the tools by the server, never through the LLM, so the
model cannot alter the profile. Budget: at most `max_steps` LLM turns; on the last one the
model is forced to answer.
"""

from __future__ import annotations

import json
import time
from types import SimpleNamespace
from typing import Any

import numpy as np
from loguru import logger

from anime_recsys.ranking.features import INPUTS
from anime_recsys.serving.profile import profile_split

SYSTEM = """You are an anime guide inside a recommender system. You talk with the user in
their language (usually Russian) and find titles that fit their MOOD and wishes.

You cannot recommend from memory. You may only recommend titles returned by your tools in
this conversation; any other title is discarded. Your own knowledge of anime is still
useful: to judge which of the returned titles really fit the mood, and to explain why.

Tools:
- search_by_mood: semantic search over English synopses. Write the description in
  English, like a fragment of a synopsis or a review about mood, pacing and themes.
  Use filters only for what the user said explicitly (years, format, episodes).
- similar_to: titles watched by the same people as a given title, plus similar plots.
- recommend_for_user: the personal feed of our ranker for the user's ratings.
- score_for_user: how likely the user is to like given titles (percentile among the whole
  catalog: 99 = top 1 % for this user). Use it to tailor the final choice.
- get_details: synopsis and tags, to check the vibe before recommending.
- final_answer: your answer. 5-8 titles, each with one sentence on why it fits the mood
  (and the user's taste, when the profile supports it). Plus a short message.

Work in a few steps: search (maybe twice with different phrasings), check details and the
user's scores, then answer. Do not recommend titles the user already rated."""

TOOLS: list[dict] = [
    {"type": "function", "function": {
        "name": "search_by_mood",
        "description": "Semantic search over anime synopses (English). Returns up to k titles.",
        "parameters": {"type": "object", "properties": {
            "description": {"type": "string",
                            "description": "English text about mood, pacing, themes, setting"},
            "k": {"type": "integer", "minimum": 1, "maximum": 20},
            "year_min": {"type": "integer"}, "year_max": {"type": "integer"},
            "formats": {"type": "array", "items": {
                "type": "string", "enum": ["TV", "MOVIE", "OVA", "ONA", "SPECIAL", "TV_SHORT"]}},
            "max_episodes": {"type": "integer"},
        }, "required": ["description"]}}},
    {"type": "function", "function": {
        "name": "similar_to",
        "description": "Titles similar to a given title (watched together, or similar plot).",
        "parameters": {"type": "object", "properties": {
            "title": {"type": "string"}, "k": {"type": "integer", "minimum": 1, "maximum": 20},
        }, "required": ["title"]}}},
    {"type": "function", "function": {
        "name": "recommend_for_user",
        "description": "Personal recommendations of the trained ranker for the user's ratings.",
        "parameters": {"type": "object", "properties": {
            "k": {"type": "integer", "minimum": 1, "maximum": 20},
            "surprise": {"type": "boolean",
                         "description": "reserve places for less-known titles from new franchises"},
        }}}},
    {"type": "function", "function": {
        "name": "score_for_user",
        "description": "Personal fit of titles for this user, as a catalog percentile.",
        "parameters": {"type": "object", "properties": {
            "anime_ids": {"type": "array", "items": {"type": "integer"}, "maxItems": 30},
        }, "required": ["anime_ids"]}}},
    {"type": "function", "function": {
        "name": "get_details",
        "description": "Synopsis, tags, year, format and episodes of titles.",
        "parameters": {"type": "object", "properties": {
            "anime_ids": {"type": "array", "items": {"type": "integer"}, "maxItems": 10},
        }, "required": ["anime_ids"]}}},
    {"type": "function", "function": {
        "name": "final_answer",
        "description": "Finish: the recommended titles with a reason each.",
        "parameters": {"type": "object", "properties": {
            "message": {"type": "string"},
            "items": {"type": "array", "items": {"type": "object", "properties": {
                "anime_id": {"type": "integer"}, "why": {"type": "string"},
            }, "required": ["anime_id", "why"]}},
        }, "required": ["message", "items"]}}},
]


class Toolbox:
    """Our models behind the tool schemas. Every result is compact JSON-able data."""

    def __init__(self, rec, ratings: dict[int, float], include_adult: bool = False) -> None:
        self.rec = rec
        self.ratings = {int(a): float(r) for a, r in ratings.items()}
        self.include_adult = include_adult
        self.seen: set[int] = set()            # ids any tool returned: the answer whitelist
        self._tags: dict[int, list[str]] | None = None
        self._personal: np.ndarray | None = None

    # -- helpers
    def _tags_of(self, anime_id: int) -> list[str]:
        if self._tags is None:
            order = {t: k for k, t in enumerate(self.rec.tag_vocabulary)}
            tags: dict[int, list[str]] = {}
            for t, ids in self.rec.tag_titles.items():
                for a in ids:
                    tags.setdefault(int(a), []).append(t)
            self._tags = {a: sorted(ts, key=lambda t: order.get(t, 1e9)) for a, ts in tags.items()}
        return self._tags.get(int(anime_id), [])[:6]

    def _brief(self, item: dict) -> dict:
        a = int(item["anime_id"])
        self.seen.add(a)
        return {"anime_id": a, "title": item["title"], "year": item.get("year"),
                "format": item.get("format"), "episodes": item.get("episodes"),
                "tags": self._tags_of(a)}

    def _personal_scores(self) -> np.ndarray | None:
        """Per-item CF score for the user over the collaborative vocabulary."""
        if self._personal is None and self.ratings:
            from anime_recsys.serving.recommender import PERSONAL_SOURCE_PREFERENCE

            name = next((n for n in PERSONAL_SOURCE_PREFERENCE if n in self.rec.models), None)
            data = profile_split(self.ratings, self.rec.vocab_pos, self.rec.n_items,
                                 self.rec.cfg.labels)
            if name is not None and data.rating.nnz:
                src = self.rec.models[name]
                self._personal = np.asarray(src.model.score(INPUTS[src.input](data))[0],
                                            np.float64)
        return self._personal

    # -- tools
    def search_by_mood(self, description: str, k: int = 10, year_min: int | None = None,
                       year_max: int | None = None, formats: list[str] | None = None,
                       max_episodes: int | None = None) -> list[dict]:
        plan = SimpleNamespace(year_min=year_min, year_max=year_max, formats=formats or [],
                               exclude_tags=[])
        allowed = self.rec.plan_filter(plan)
        if max_episodes:
            eps = self.rec.catalog["episodes"].astype("float")
            ok = self.rec.catalog["anime_id"].to_numpy()[(eps <= max_episodes).to_numpy()]
            allowed = ok if allowed is None else np.intersect1d(allowed, ok)
        k = int(min(max(k, 1), 20))
        items = self.rec.search(description, k + len(self.ratings), self.include_adult,
                                ratings=None, personalize=0.0, allowed_ids=allowed)
        items = [it for it in items if int(it["anime_id"]) not in self.ratings][:k]
        return [self._brief(it) for it in items]

    def similar_to(self, title: str, k: int = 10) -> list[dict] | dict:
        hit = self.rec.lookup(title, limit=1, include_adult=self.include_adult)
        if not hit:
            return {"error": f"title not found: {title}"}
        k = int(min(max(k, 1), 20))
        items = self.rec.similar(hit[0]["anime_id"], k + len(self.ratings), self.include_adult)
        items = [it for it in items if int(it["anime_id"]) not in self.ratings][:k]
        return [self._brief(it) for it in items]

    def recommend_for_user(self, k: int = 10, surprise: bool = False) -> list[dict] | dict:
        if not self.ratings:
            return {"error": "the user has no ratings yet"}
        from anime_recsys.retrieval.filters import RequestFilters

        items = self.rec.recommend(self.ratings, int(min(max(k, 1), 20)),
                                   RequestFilters(include_adult=self.include_adult),
                                   explain=False,
                                   discovery="surprise" if surprise else "balanced")
        return [self._brief(it) for it in items]

    def score_for_user(self, anime_ids: list[int]) -> list[dict] | dict:
        scores = self._personal_scores()
        if scores is None:
            return {"error": "the user has no ratings yet"}
        rated = {self.rec.vocab_pos[a] for a in self.ratings if a in self.rec.vocab_pos}
        pool = np.delete(scores, list(rated)) if rated else scores
        out = []
        for a in anime_ids[:30]:
            a = int(a)
            pos = self.rec.vocab_pos.get(a)
            pct = None if pos is None else round(100 * float((pool < scores[pos]).mean()), 1)
            out.append({"anime_id": a, "percentile": pct})
        return out

    def get_details(self, anime_ids: list[int]) -> list[dict]:
        out = []
        for a in anime_ids[:10]:
            a = int(a)
            if not self.rec.exists(a):
                out.append({"anime_id": a, "error": "unknown id"})
                continue
            card = self.rec.card(a, synopsis_chars=450)
            out.append(dict(self._brief(card), synopsis=card.get("synopsis"),
                            anilist_score=card.get("anilist_score")))
        return out

    def call(self, name: str, args: dict) -> Any:
        fn = {"search_by_mood": self.search_by_mood, "similar_to": self.similar_to,
              "recommend_for_user": self.recommend_for_user,
              "score_for_user": self.score_for_user, "get_details": self.get_details}.get(name)
        if fn is None:
            return {"error": f"unknown tool {name}"}
        try:
            return fn(**args)
        except TypeError as e:                  # wrong / missing arguments from the model
            return {"error": f"bad arguments: {e}"}


class VibeAgent:
    def __init__(self, rec, llm, max_steps: int = 6) -> None:
        self.rec, self.llm, self.max_steps = rec, llm, max_steps

    def run(self, messages: list[dict], ratings: dict[int, float] | None = None,
            include_adult: bool = False) -> dict:
        """`messages`: the dialogue so far, [{"role": "user"|"assistant", "content": str}]."""
        tools = Toolbox(self.rec, ratings or {}, include_adult)
        profile = ", ".join(f"{self.rec.card(a, 0)['title']} = {r:g}"
                            for a, r in list(tools.ratings.items())[:40]
                            if self.rec.exists(a)) or "no ratings yet"
        conv = [{"role": "system", "content": SYSTEM},
                {"role": "system", "content": f"User's ratings (1-10): {profile}"},
                *[{"role": m["role"], "content": m["content"]} for m in messages]]
        steps, usage, t0 = [], {"prompt_tokens": 0, "completion_tokens": 0}, time.time()

        for step in range(self.max_steps):
            last = step == self.max_steps - 1
            choice = ({"type": "function", "function": {"name": "final_answer"}} if last
                      else "auto")
            msg, u = self.llm.chat_tools(conv, TOOLS, tool_choice=choice)
            for key in usage:
                usage[key] += int(u.get(key, 0))
            calls = msg.get("tool_calls") or []
            conv.append({"role": "assistant", "content": msg.get("content"),
                         **({"tool_calls": calls} if calls else {})})
            if not calls:                       # plain text: the model chose not to answer
                return self._finish(msg.get("content") or "", [], tools, steps, usage, t0)
            for call in calls:
                name = call["function"]["name"]
                try:
                    args = json.loads(call["function"].get("arguments") or "{}")
                except json.JSONDecodeError:
                    args = {}
                if name == "final_answer":
                    return self._finish(args.get("message", ""), args.get("items", []),
                                        tools, steps, usage, t0)
                result = tools.call(name, args)
                n = len(result) if isinstance(result, list) else 0
                steps.append({"tool": name, "args": args, "n_results": n})
                logger.info(f"agent step {step + 1}: {name}({args}) -> {n} results")
                conv.append({"role": "tool", "tool_call_id": call["id"],
                             "content": json.dumps(result, ensure_ascii=False)})
        return self._finish("", [], tools, steps, usage, t0)

    def _finish(self, message: str, items: list, tools: Toolbox, steps: list, usage: dict,
                t0: float) -> dict:
        out, dropped = [], []
        for it in items:
            try:
                a = int(it.get("anime_id"))
            except (TypeError, ValueError):
                continue
            # only titles a tool returned, never one the user already rated
            if a not in tools.seen or a in tools.ratings or not self.rec.exists(a):
                dropped.append(a)
                continue
            card = self.rec.card(a)
            card["why"] = str(it.get("why", ""))[:400]
            card["reasons"] = [{"kind": "agent"}]
            out.append(card)
        return {"message": message, "items": out, "steps": steps, "dropped_ids": dropped,
                "usage": usage, "latency_s": round(time.time() - t0, 1)}
