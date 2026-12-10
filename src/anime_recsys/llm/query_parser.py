"""Natural-language request -> structured search plan.

    "мрачный детектив в духе Monster, только не старше 2010 года, сериал"
    -> search_text   "dark psychological detective thriller, a doctor hunts a serial killer"
       reference     ["Monster"]
       year_min      2010
       formats       ["TV"]

Division of labour (the whole point of keeping the LLM small):
  * the LLM only *parses*: it never picks titles, so it cannot hallucinate anime;
  * tags must come from our taxonomy (validated, unknown ones dropped);
  * retrieval and ranking stay in FAISS + the trained models.

`search_text` is English on purpose: synopses are English, and the measured gap
between Russian and English queries on the search benchmark is what translation closes.
Without an API key (or on any LLM error) a rule-based parser produces a plan with the
raw query as search text, so the endpoint never depends on a third party.
"""

from __future__ import annotations

import re
from typing import Literal

from loguru import logger
from pydantic import BaseModel, Field, field_validator

FORMATS = ("TV", "MOVIE", "OVA", "ONA", "SPECIAL", "TV_SHORT")

PROMPT = """You turn an anime request into a JSON search plan for a recommender.
The user may write in Russian or English.

Return only JSON with these keys:
  "search_text": English description of the wanted plot / setting / mood, 5-30 words,
                 written like a synopsis fragment. Do not include constraints that are
                 captured by other keys (years, format). Never invent titles.
  "tags": up to 3 tags from the allowed list that the user explicitly names as a genre
          or theme ("романтика", "меха", "про спорт"); [] if they only describe a plot.
          They boost matching titles, they do not filter.
  "exclude_tags": tags the user explicitly does not want, from the allowed list.
  "year_min", "year_max": integers or null. Careful with Russian: "не старше 2010" /
                 "не раньше 2010" / "после 2010" mean year_min=2010; "до 2010" /
                 "старше 2010" mean year_max=2010; "90-х" means 1990..1999.
  "formats": subset of {formats}, or [] if not specified ("film" -> MOVIE,
             "series"/"сериал" -> TV).
  "references": titles the user literally WRITES in the request as examples ("как
                Monster", "в духе Тетради смерти"): a list of
                {{"as_written": "<exact substring of the request>",
                  "title": "<usual English or romaji title>"}}.
                Never add a title the user did not write, even if you recognise the
                plot they describe; [] if none.

Allowed tags:
{tags}

Request: {query}"""


class QueryPlan(BaseModel):
    search_text: str
    tags: list[str] = Field(default_factory=list)
    exclude_tags: list[str] = Field(default_factory=list)
    year_min: int | None = None
    year_max: int | None = None
    formats: list[str] = Field(default_factory=list)
    reference_titles: list[str] = Field(default_factory=list)   # steer the query vector
    exclude_references: list[str] = Field(default_factory=list)  # "like X": hide X itself
    parser: Literal["llm", "rules"] = "rules"

    @field_validator("formats")
    @classmethod
    def _formats(cls, v: list[str]) -> list[str]:
        return [f.upper() for f in v if f and f.upper() in FORMATS]

    def restrict_tags(self, vocabulary: set[str]) -> QueryPlan:
        """Drop tags the taxonomy does not know (LLM output is validated, not trusted)."""
        keep = [t.lower() for t in self.tags if t.lower() in vocabulary]
        drop = [t.lower() for t in self.exclude_tags if t.lower() in vocabulary]
        return self.model_copy(update={"tags": keep, "exclude_tags": drop})


# ------------------------------------------------------------------ rules fallback

_DECADE = re.compile(r"\b((?:19|20)?\d0)(?:-?х|-?е|-?e|'?s)\b", re.I)
_YEAR = re.compile(r"\b((?:19|20)\d{2})\b")
_AFTER = re.compile(r"(?:после|позже|новее|не старше|after|since|newer than)\s+(\d{4})", re.I)
_BEFORE = re.compile(r"(?:\bдо|раньше|(?<!не )старше|before|older than)\s+(\d{4})", re.I)
# "в духе Monster", "как «Тетрадь смерти»", "like Cowboy Bebop but ...": the trigger is
# case-insensitive, the title must be capitalised or quoted, so "как люди" is not a title
_LIKE = re.compile(
    r"(?i:в духе|в стиле|похож\w*\s+на|как|типа|like|similar to|in the vein of)\s+"
    r"(?:[«\"“']([^»\"”']{2,60})[»\"”']|([A-ZА-ЯЁ0-9][^,.;:!?()]{0,60}))")
_LIKE_STOP = re.compile(r"\s+(?:но|а|и|с|из|без|только|про|but|and|with|from|about)\s.*$",
                        re.I)


def like_references(query: str) -> tuple[list[str], str]:
    """Titles named as examples in the request (no-LLM path), and the request without
    them. The title enters the search through its own vector; left in the text, the
    encoder matches the literal word ("Monster" -> "Monster Girl Doctor")."""
    out, rest = [], query
    for m in _LIKE.finditer(query):
        title = m.group(1) or _LIKE_STOP.sub("", m.group(2))
        title = " ".join(title.split()[:6]).strip()
        if len(title) >= 2:
            out.append(title)
            rest = rest.replace(m.group(0), " ", 1) if m.group(1) else \
                rest.replace(m.group(0)[: m.start(2) - m.start(0)] + title, " ", 1)
    rest = re.sub(r"\s+([,.;:!?])", r"\1", " ".join(rest.split())).strip(" ,.;:")
    return out[:3], rest or query


_FORMAT_WORDS = {
    "MOVIE": ("фильм", "полнометраж", "movie", "film"),
    "TV": ("сериал", "series", "tv"),
    "OVA": ("ova",),
}


def rule_plan(query: str, vocabulary: set[str] | None = None) -> QueryPlan:
    q = query.lower()
    year_min = year_max = None
    if m := _AFTER.search(q):
        year_min = int(m.group(1))
    if m := _BEFORE.search(q):
        year_max = int(m.group(1))
    if year_min is None and year_max is None and (m := _DECADE.search(q)):
        d = m.group(1)
        if len(d) == 4:
            start = int(d)
        else:   # "90-х" -> 1990; two-digit 00/10/20 mean this century for anime
            start = 2000 + int(d) if d in ("00", "10", "20") else 1900 + int(d)
        year_min, year_max = start, start + 9
    elif year_min is None and year_max is None and (m := _YEAR.search(q)):
        year_min = year_max = int(m.group(1))
    formats = [f for f, words in _FORMAT_WORDS.items() if any(w in q for w in words)]
    tags = sorted(t for t in (vocabulary or set()) if len(t) > 3 and
                  re.search(rf"\b{re.escape(t)}\b", q))[:4]
    refs, text = like_references(query)
    return QueryPlan(search_text=text, tags=tags, year_min=year_min,
                     year_max=year_max, formats=formats, reference_titles=refs,
                     exclude_references=refs, parser="rules")


# ------------------------------------------------------------------ LLM parser


def grounded_references(refs: list, query: str) -> tuple[list[str], list[str]]:
    """(all grounded references, the ones strong enough to exclude from results).

    Measured failure this guards against: for "парень находит тетрадь, которая убивает
    людей" the LLM returned reference "Death Note" (as_written "тетрадь"), and the ask
    mode excluded it as an example title — removing the very answer.

      grounded  `as_written` really occurs in the request (no invented titles)
      strong    and looks like a title, not a common word: 2+ words or capitalised
                in the request ("Monster", "Тетради смерти"); only strong references
                are hidden from the results, weak ones just steer the query vector
    """
    q = query.lower()
    grounded, strong = [], []
    for r in refs:
        if not isinstance(r, dict):
            continue
        written, title = str(r.get("as_written", "")).strip(), str(r.get("title", "")).strip()
        if len(written) < 2 or not title or written.lower() not in q:
            continue
        grounded.append(title)
        at = q.index(written.lower())
        if len(written.split()) >= 2 or query[at:at + 1].isupper():
            strong.append(title)
    return grounded, strong


class QueryParser:
    def __init__(self, client=None, tag_vocabulary: list[str] | None = None,
                 prompt_tags: int = 300) -> None:
        """`tag_vocabulary` sorted by frequency; the most common go into the prompt."""
        self.client = client
        self.vocabulary = set(tag_vocabulary or [])
        self.prompt_tags = ", ".join((tag_vocabulary or [])[:prompt_tags])

    @property
    def uses_llm(self) -> bool:
        return self.client is not None and self.client.available

    def parse(self, query: str, use_llm: bool = True) -> QueryPlan:
        """`use_llm=False` forces the rules (a user switch, or to compare both)."""
        if not (use_llm and self.uses_llm):
            return rule_plan(query, self.vocabulary)
        try:
            raw = self.client.chat_json(
                [{"role": "user", "content": PROMPT.format(
                    formats=", ".join(FORMATS), tags=self.prompt_tags, query=query)}],
                temperature=0.0, max_tokens=400)
            refs = raw.pop("references", None) or []
            raw.pop("reference_titles", None)
            grounded, strong = grounded_references(refs, query)
            plan = QueryPlan(**{**raw, "parser": "llm", "reference_titles": grounded,
                                "exclude_references": strong})
            if not plan.search_text.strip():
                plan.search_text = query
            return plan.restrict_tags(self.vocabulary)
        except Exception as exc:  # noqa: BLE001 - the endpoint must survive any LLM failure
            logger.warning(f"LLM parse failed, using rules: {exc}")
            return rule_plan(query, self.vocabulary)
