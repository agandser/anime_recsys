---
title: anime-recsys
emoji: 🎴
colorFrom: indigo
colorTo: green
sdk: docker
app_port: 7860
pinned: false
license: mit
short_description: Two-stage anime recommender with an LLM vibe agent
---

# anime-recsys: live demo

Rate a few titles and get a personalised feed, "more like this", plot search in Russian or
English and a vibe agent. Code, results and how it works:
[github.com/agandser/anime_recsys](https://github.com/agandser/anime_recsys).

This Space runs the same API and UI on a free CPU, without Redis and ClickHouse. The vibe
agent uses the visitor's own OpenAI-compatible key, sent with each request and never stored.
Without a key it answers with plain plot search.
