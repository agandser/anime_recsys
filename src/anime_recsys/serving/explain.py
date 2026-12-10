"""Human-readable explanations from the structured reasons the recommender returns.

Two tiers:
  templates  deterministic, instant, always available — the default;
  llm        one call for the whole list that rephrases the *same facts* into a short
             natural sentence per title. The prompt forbids adding facts, so the LLM is
             a writer here, not a source of truth.
"""

from __future__ import annotations

import json

from loguru import logger

SOURCE_NAMES = {
    "ease": "похожие зрители", "als": "похожие зрители", "multivae": "ваш профиль в целом",
    "bert": "чего не хватает в вашем списке", "popular": "популярное",
    "text": "похожие описания", "tags": "похожие жанры и темы",
    "itemknn": "похожие тайтлы по зрителям", "rp3beta": "связи через зрителей",
}


def template_text(reasons: list[dict]) -> str:
    parts: list[str] = []
    fallback = ""   # used only when nothing more specific is known
    caveat = ""     # said after the reasons: "but you rated X from this franchise 4"
    for r in reasons:
        kind = r.get("kind")
        if kind == "because_you_liked":
            parts.append(f"вам понравилось «{r['title']}»")
        elif kind == "continuation":
            parts.append(f"продолжение «{r['title']}»"
                         + ("" if r.get("liked", True) else ", хотя оригинал вы оценили ниже"))
        elif kind == "studio_you_rate_high":
            parts.append("студия, которую вы оцениваете выше среднего")
        elif kind == "director_you_rate_high":
            parts.append("режиссёр, которого вы оцениваете выше среднего")
        elif kind == "watched_together":
            parts.append("часто смотрят вместе")
        elif kind == "similar_description":
            parts.append("похожий сюжет")
        elif kind == "matches_query":
            parts.append("подходит под запрос")
        elif kind == "franchise_rated_low":
            rating = r.get("rating")
            caveat = (f"хотя «{r['title']}» из этой франшизы вы оценили"
                      + (f" на {rating:g}" if isinstance(rating, (int, float)) else " низко"))
        elif kind == "find":
            parts.append("находка: новая для вас франшиза не из топа популярного")
        elif kind == "popular":
            parts.append("одно из самых популярных")
        elif kind == "sources":
            names = dict.fromkeys(SOURCE_NAMES.get(n, n) for n in r.get("names", []))
            if names:
                fallback = "подходит по сигналам: " + ", ".join(names)
    liked = [p for p in parts if p.startswith("вам понравилось")]
    if len(liked) > 1:   # "вам понравилось «A» и «B»"
        titles = " и ".join(p.removeprefix("вам понравилось ") for p in liked)
        parts = [f"вам понравились {titles}"] + [p for p in parts if p not in liked]
    text = "; ".join(parts) or fallback
    if caveat:
        text = f"{text}, {caveat}" if text else caveat
    return text[:1].upper() + text[1:] if text else ""


EXPLAIN_PROMPT = """Ты пишешь короткие пояснения к рекомендациям аниме на русском.
Для каждого тайтла дано: название, фрагмент описания и ФАКТЫ — почему система его
выбрала. Напиши одно предложение до 25 слов на тайтл, опираясь только на факты и
описание. Не придумывай фактов, не пересказывай сюжет целиком, без спойлеров.
{query_line}
Верни только JSON: {{"<anime_id>": "<пояснение>", ...}}

Тайтлы:
{items}"""


def llm_texts(client, items: list[dict], query: str | None = None) -> dict[int, str]:
    payload = [{"anime_id": it["anime_id"], "title": it["title"],
                "synopsis": (it.get("synopsis") or "")[:300],
                "facts": template_text(it.get("reasons", []))} for it in items]
    prompt = EXPLAIN_PROMPT.format(
        query_line=f"Запрос пользователя: «{query}»." if query else "",
        items=json.dumps(payload, ensure_ascii=False, indent=1))
    try:
        raw = client.chat_json([{"role": "user", "content": prompt}], temperature=0.3,
                               max_tokens=120 * len(items) + 100)
        return {int(k): str(v) for k, v in raw.items()}
    except Exception as exc:  # noqa: BLE001
        logger.warning(f"LLM explanations failed, using templates: {exc}")
        return {}


def add_explanations(items: list[dict], client=None, query: str | None = None,
                     use_llm: bool = False) -> list[dict]:
    texts = llm_texts(client, items, query) if (use_llm and client and client.available) else {}
    for it in items:
        it["explanation"] = texts.get(it["anime_id"]) or template_text(it.get("reasons", []))
    return items
