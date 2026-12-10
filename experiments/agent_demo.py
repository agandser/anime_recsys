"""One real run of the vibe agent for a hypothetical user. Writes docs/agent_demo.md.
The key comes from the environment only; nothing secret is printed or written."""
import json
import sys
from pathlib import Path

from anime_recsys.llm.agent import Toolbox, VibeAgent
from anime_recsys.llm.client import LLMClient
from anime_recsys.serving.recommender import Recommender
from anime_recsys.serving.settings import Settings

# (lookup query, token the resolved title must contain, rating)
PROFILE = [("Mushishi", "mushi", 9), ("Natsume", ("natsume", "friends"), 9),
           ("Violet Evergarden", "violet", 10), ("Clannad: After Story", "after story", 9),
           ("Koe no Katachi", ("katachi", "silent voice"), 8), ("Death Note", "death note", 6),
           ("Sword Art Online", "sword art", 4)]
QUERY = ("Хочу что-то тихое и меланхоличное, как дождливый вечер, но чтобы в конце стало "
         "тепло. Не очень длинное, до 26 серий.")

rec = Recommender.load(Settings.from_env())
ratings, shown = {}, []
for title, token, r in PROFILE:
    hit = rec.lookup(title, limit=1)
    name = hit[0]["title"].lower() if hit else ""
    if not any(t in name for t in ([token] if isinstance(token, str) else token)):
        sys.exit(f"profile title not resolved: {title} -> {hit[:1]}")
    ratings[hit[0]["anime_id"]] = r
    shown.append(f"{hit[0]['title']} — {r}")
print("profile:", shown)

# dry check of every tool on the real models before any paid call
tb = Toolbox(rec, ratings)
probe = tb.search_by_mood("quiet melancholic slice of life", k=3, max_episodes=26)
assert probe and tb.score_for_user([probe[0]["anime_id"]])[0]["percentile"] is not None
assert tb.similar_to("Mushishi", k=2) and tb.recommend_for_user(k=2)
assert tb.get_details([probe[0]["anime_id"]])[0]["synopsis"]
print("tools ok:", [p["title"] for p in probe])

llm = LLMClient(timeout=90)
print("model:", llm.model)
out = VibeAgent(rec, llm, max_steps=6).run([{"role": "user", "content": QUERY}], ratings)

lines = ["# Vibe agent: one real run", "",
         f"Model: `{llm.model}` · tool calls: {len(out['steps'])}",
         "", "**Hypothetical user's ratings:** " + "; ".join(shown), "",
         f"**Request:** {QUERY}", "", "**Tool calls (our models):**", ""]
for i, s in enumerate(out["steps"], 1):
    lines.append(f"{i}. `{s['tool']}({json.dumps(s['args'], ensure_ascii=False)})` → "
                 f"{s['n_results']} results")
lines += ["", f"**Agent:** {out['message']}", ""]
for it in out["items"]:
    lines.append(f"- **{it['title']}** ({it.get('year')}, {it.get('format')}, "
                 f"{it.get('episodes')} эп.) — {it['why']}")
lines += ["", f"Dropped ids (not returned by tools / already rated): {out['dropped_ids'] or 'none'}",
          f"Tokens: {out['usage']['prompt_tokens']} in / {out['usage']['completion_tokens']} out · "
          f"{out['latency_s']} s"]
Path("docs/agent_demo.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
print("\n".join(lines))
