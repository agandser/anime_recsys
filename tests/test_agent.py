from __future__ import annotations

import json

from anime_recsys.llm.agent import TOOLS, Toolbox, VibeAgent
from test_serving import _recommender


def _call(name: str, args: dict, cid: str = "c1") -> dict:
    return {"id": cid, "type": "function",
            "function": {"name": name, "arguments": json.dumps(args)}}


class ScriptedLLM:
    """Replays assistant turns and records what the agent sent."""

    def __init__(self, turns: list[dict]) -> None:
        self.turns, self.calls = list(turns), []

    def chat_tools(self, messages, tools, tool_choice="auto", **kw):
        self.calls.append({"messages": list(messages), "tool_choice": tool_choice})
        return self.turns.pop(0), {"prompt_tokens": 100, "completion_tokens": 20}


def test_toolbox_wraps_models_and_tracks_returned_ids():
    rec = _recommender()
    tb = Toolbox(rec, {104: 9, 105: 10})
    feed = tb.recommend_for_user(k=3)
    ids = [x["anime_id"] for x in feed]
    assert ids and not {104, 105} & set(ids)
    near = tb.similar_to("Show 4", k=3)
    assert all(x["anime_id"] not in (104, 105) for x in near)
    assert tb.seen == set(ids) | {x["anime_id"] for x in near}
    pct = {x["anime_id"]: x["percentile"] for x in tb.score_for_user([106, 101])}
    assert pct[106] > pct[101]                     # same co-watch block as the profile
    assert tb.similar_to("no such title")["error"].startswith("title not found")
    assert tb.call("rm_rf", {})["error"].startswith("unknown tool")
    assert tb.call("get_details", {"wrong": 1})["error"].startswith("bad arguments")
    assert {t["function"]["name"] for t in TOOLS} >= {"search_by_mood", "final_answer"}


def test_agent_answers_only_with_titles_its_tools_returned():
    rec = _recommender()
    llm = ScriptedLLM([
        {"content": None, "tool_calls": [_call("recommend_for_user", {"k": 3})]},
        {"content": None, "tool_calls": [_call("final_answer", {
            "message": "вот", "items": [
                {"anime_id": 106, "why": "тот же круг зрителей"},
                {"anime_id": 999, "why": "выдуманный тайтл"},
                {"anime_id": 104, "why": "уже оценён"}]}, "c2")]},
    ])
    out = VibeAgent(rec, llm).run([{"role": "user", "content": "что-нибудь тихое"}],
                                  ratings={104: 9, 105: 10})
    assert [x["anime_id"] for x in out["items"]] == [106]
    assert out["items"][0]["why"] == "тот же круг зрителей"
    assert set(out["dropped_ids"]) == {999, 104}
    assert out["steps"][0]["tool"] == "recommend_for_user"
    assert out["usage"]["prompt_tokens"] == 200
    # the profile reaches the model as text; tool results come back as tool messages
    sent = llm.calls[1]["messages"]
    assert "Show 4 = 9" in sent[1]["content"]
    assert sent[-1]["role"] == "tool" and sent[-1]["tool_call_id"] == "c1"


def test_agent_is_forced_to_answer_on_the_last_step():
    rec = _recommender()
    loop = {"content": None, "tool_calls": [_call("similar_to", {"title": "Show 4"})]}
    llm = ScriptedLLM([loop, loop, {"content": None, "tool_calls": [
        _call("final_answer", {"message": "ok", "items": []})]}])
    out = VibeAgent(rec, llm, max_steps=3).run([{"role": "user", "content": "x"}])
    assert llm.calls[-1]["tool_choice"]["function"]["name"] == "final_answer"
    assert len(out["steps"]) == 2 and out["message"] == "ok"


def test_agent_endpoint_falls_back_to_search_without_llm():
    from fastapi.testclient import TestClient

    from anime_recsys.serving.api import create_app
    from anime_recsys.serving.events import NullEventLogger
    from anime_recsys.serving.settings import Settings
    from test_serving import DictCache

    app = create_app(recommender=_recommender(), cache=DictCache(), events=NullEventLogger(),
                     settings=Settings.from_env(), llm=None)
    with TestClient(app) as client:
        r = client.post("/agent", json={"messages": [{"role": "user", "content": "тихое"}]})
        assert r.status_code == 200 and r.json()["fallback"] is True
        assert client.post("/agent", json={"messages": []}).status_code == 422
        only_bot = {"messages": [{"role": "assistant", "content": "привет"}]}
        assert client.post("/agent", json=only_bot).status_code == 422


def test_agent_endpoint_runs_the_agent_with_an_llm():
    from fastapi.testclient import TestClient

    from anime_recsys.serving.api import create_app
    from anime_recsys.serving.events import NullEventLogger
    from anime_recsys.serving.settings import Settings
    from test_serving import DictCache

    llm = ScriptedLLM([{"content": None, "tool_calls": [_call("final_answer", {
        "message": "пусто", "items": []})]}])
    llm.available = True
    app = create_app(recommender=_recommender(), cache=DictCache(), events=NullEventLogger(),
                     settings=Settings.from_env(), llm=llm)
    with TestClient(app) as client:
        r = client.post("/agent", json={"messages": [{"role": "user", "content": "x"}],
                                        "ratings": [{"anime_id": 104, "rating": 9}]})
        assert r.status_code == 200 and r.json()["message"] == "пусто"


def test_agent_endpoint_uses_the_visitors_own_key(monkeypatch):
    from fastapi.testclient import TestClient

    from anime_recsys.llm import client as client_mod
    from anime_recsys.serving.api import create_app
    from anime_recsys.serving.events import NullEventLogger
    from anime_recsys.serving.settings import Settings
    from test_serving import DictCache

    sent = []

    class FakeResponse:
        def __init__(self, status, body):
            self.status_code, self._body = status, body

        def raise_for_status(self):
            if self.status_code >= 400:
                raise client_mod.requests.HTTPError(response=self)

        def json(self):
            return self._body

    answer = {"choices": [{"message": {"content": None, "tool_calls": [_call(
        "final_answer", {"message": "свой ключ", "items": []})]}}], "usage": {}}

    def fake_post(url, headers, json, timeout):
        sent.append((url, headers["Authorization"], json["model"]))
        return FakeResponse(401 if headers["Authorization"].endswith("bad") else 200, answer)

    monkeypatch.setattr(client_mod.requests, "post", fake_post)
    events = NullEventLogger()
    app = create_app(recommender=_recommender(), cache=DictCache(), events=events,
                     settings=Settings.from_env(), llm=None)
    body = {"messages": [{"role": "user", "content": "тихое"}]}
    byok = {"X-LLM-Key": "sk-visitor", "X-LLM-Base-Url": "https://openrouter.ai/api/v1/",
            "X-LLM-Model": "some/model"}
    with TestClient(app) as client:
        assert "https://openrouter.ai/api/v1" in client.get("/health").json()["byok"]
        r = client.post("/agent", json=body, headers=byok)
        assert r.status_code == 200 and r.json()["message"] == "свой ключ"
        assert sent == [("https://openrouter.ai/api/v1/chat/completions", "Bearer sk-visitor",
                         "some/model")]
        # the server never posts the key to a URL the client made up
        evil = {**byok, "X-LLM-Base-Url": "http://169.254.169.254/latest"}
        assert client.post("/agent", json=body, headers=evil).status_code == 400
        assert client.post("/agent", json=body,
                           headers={**byok, "X-LLM-Model": ""}).status_code == 400
        r = client.post("/agent", json=body, headers={**byok, "X-LLM-Key": "sk-bad"})
        assert r.status_code == 502 and "401" in r.json()["detail"]
        assert "sk-bad" not in r.text
        # without a key the endpoint still answers, by plain search
        assert client.post("/agent", json=body).json()["fallback"] is True
    assert len(sent) == 2
