"""The TV check: what goes to Jev, what comes back, who may ask, and where the key lives. TypeSafe is faked."""
import importlib
import json
import os
import stat

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def media(tmp_path, monkeypatch):
    monkeypatch.setenv("BOSWELL_SERVER_DATA", str(tmp_path))
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    import boswell_server.config, boswell_server.auth, boswell_server.media
    importlib.reload(boswell_server.config)
    importlib.reload(boswell_server.auth)
    return importlib.reload(boswell_server.media)


def voice(id_="a", target="B"):
    return {"id": id_, "target": target, "sounds": ["Speech", "Music"],
            "lines": [{"speaker": "A", "text": "Did you feed the dog?"},
                      {"speaker": "B", "text": "This video is sponsored by a VPN, use my link in the description."}]}


def fake_jev(seen: list, broadcast=0.97, status=200):
    def handler(request: httpx.Request):
        assert request.url == httpx.URL("https://api.typesafe.ai/v1/systemone")
        assert request.headers["authorization"] == "Bearer secret-key"
        body = json.loads(request.content)
        seen.append(body)
        if status != 200:
            return httpx.Response(status, text="no")
        return httpx.Response(200, json={"model": "jev-1.13.0", "usage": {"input_tokens": 900}, "answers": {
            "source": {"type": "choice", "choice": "broadcast" if broadcast >= .5 else "live",
                       "probabilities": {"live": 1 - broadcast, "broadcast": broadcast}, "confidence": 0.9},
            "medium": {"type": "choice", "choice": "youtube",
                       "probabilities": {"tv": .1, "youtube": .8, "radio_podcast": .1, "music": 0, "not_a_device": 0},
                       "confidence": 0.7}}})
    return handler


@pytest.fixture
def client(media, monkeypatch):
    real = httpx.AsyncClient
    seen = []
    handler = {"h": fake_jev(seen)}
    monkeypatch.setattr(media.httpx, "AsyncClient",
                        lambda **kw: real(transport=httpx.MockTransport(lambda r: handler["h"](r)), **kw))
    app = FastAPI()
    app.include_router(media.router)
    token = media.auth.pair(media.auth.new_code(), "Pixel")
    return TestClient(app), {"Authorization": f"Bearer {token}"}, seen, handler


def test_what_jev_sees_is_the_lines_the_letter_and_the_sounds(media):
    s = media.state(voice())
    assert s["target_speaker"] == "B" and len(s["lines"]) == 2
    assert s["background_sounds_heard"] == ["Speech", "Music"]
    long = voice() | {"lines": [{"speaker": "B", "text": "word " * 500}] * 40}
    assert sum(len(l["text"]) for l in media.state(long)["lines"]) <= media.MAX_CHARS


def test_a_voice_with_no_lines_of_its_own_is_not_asked_about(media):
    assert media.valid(voice()) is None
    assert media.valid(voice(target="C")) == "the target speaker has no lines"
    assert media.valid({"target": "B"}) == "no id"


def test_without_a_key_it_says_so(client):
    c, phone, _, _ = client
    assert c.get("/v1/media").json()["available"] is False
    r = c.post("/v1/media/judge", json={"items": [voice()]}, headers=phone)
    assert r.status_code == 503 and "typesafe-key" in r.json()["detail"]


def test_only_paired_phones_may_ask(client, media):
    c, _, _, _ = client
    media.save_key("secret-key")
    assert c.post("/v1/media/judge", json={"items": [voice()]}).status_code == 401
    assert c.post("/v1/media/judge", json={"items": [voice()]}, headers={"Authorization": "Bearer nope"}).status_code == 401


def test_answers_come_back_by_id(client, media):
    c, phone, seen, _ = client
    media.save_key("secret-key")
    assert c.get("/v1/media").json()["available"] is True
    r = c.post("/v1/media/judge", json={"items": [voice("a"), voice("b"), voice("bad", target="Z")]}, headers=phone)
    assert r.status_code == 200
    out = r.json()
    assert set(out["answers"]) == {"a", "b"} and out["errors"] == {"bad": "the target speaker has no lines"}
    assert out["answers"]["a"]["broadcast"] == 0.97 and out["answers"]["a"]["medium"] == "youtube"
    assert out["model"] == "jev-1.13.0" and out["input_tokens"] == 1800
    assert len(seen) == 2 and set(seen[0]["questions"]) == {"source", "medium"}
    assert seen[0]["state"]["target_speaker"] == "B"


def test_a_refused_key_is_the_servers_problem_not_the_voices(client, media):
    c, phone, seen, handler = client
    media.save_key("secret-key")
    handler["h"] = fake_jev(seen, status=401)
    r = c.post("/v1/media/judge", json={"items": [voice()]}, headers=phone)
    assert r.status_code == 503 and "refused" in r.json()["detail"]


def test_too_many_at_once_is_refused(client, media):
    c, phone, _, _ = client
    media.save_key("secret-key")
    r = c.post("/v1/media/judge", json={"items": [voice(str(i)) for i in range(media.MAX_ITEMS + 1)]}, headers=phone)
    assert r.status_code == 400


def test_the_key_file_is_private(media):
    media.save_key("  secret-key \n")
    assert media.key() == "secret-key"
    assert stat.S_IMODE(os.stat(media.KEY_FILE).st_mode) == 0o600
