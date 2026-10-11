"""Is a voice someone in the room, or a TV, video or radio? Asked of TypeSafe's Jev.

  GET  /v1/media          no key: whether this computer can answer (a TypeSafe key is set)
  POST /v1/media/judge    (key) {"items": [{"id", "lines": [{"speaker", "text"}], "target", "sounds"}]}
                          -> {"model", "answers": {id: {"broadcast", "medium", "media"}}, "errors": {id: why}}

The phone sends each voice it hasn't got a label for, with the lines around it
(every speaker in that stretch, by letter) and the sounds it heard there, and
gets back the probability that the voice comes from a device. The phone decides
what to do with it: the key and the questions stay here.

Measured 2026-10-11 on 208 voices from the owner's archive (each voice over up
to 20 clips, ~130-240 words of it): above 0.5 every voice called a broadcast was
one (67 of 67, the one "miss" turned out to be the radio); it found about 60% of
them. The rest, mostly hosts chatting casually, it called live with confidence,
so a lower bar doesn't find them. Which kind of device (TV, YouTube, radio) it
can't tell from text: it says radio or YouTube for nearly everything.

The key: `boswell-server typesafe-key` saves it in DATA/typesafe.key (only this
user can read it), or TYPESAFE_API_KEY in the server's environment. Never sent
anywhere but api.typesafe.ai, never logged.
"""
import asyncio
import os

import httpx
from fastapi import APIRouter, Body, Header, HTTPException

from . import auth, config

URL = "https://api.typesafe.ai/v1/systemone"
MODEL = os.environ.get("BOSWELL_JEV_MODEL", "jev-latest")
KEY_FILE = config.DATA / "typesafe.key"
MAX_ITEMS = 50
# Jev reads 32k tokens of state; a voice's stretch is a few hundred words, so this is a guard, not a limit.
MAX_LINES, MAX_CHARS = 400, 12_000
PARALLEL = 8

CONTEXT = ("A wearable microphone records its owner's day. Speech is transcribed automatically, so words "
           "may be garbled, and speakers are separated automatically and labeled with letters. Nearby "
           "audio is recorded too: TV, YouTube or other videos, radio, podcasts and music playing in the room.")

QUESTIONS = {
    "source": {
        "type": "choice",
        "instructions": {
            "recording": CONTEXT,
            "question": "Is the speaker labeled `target_speaker` a person actually present and talking in the room, "
                        "or a voice coming from a screen or speaker (a broadcast or recording)?",
        },
        "criteria": {
            "live": "A real person in the room: the owner or someone with them, in person or on a phone call. "
                    "Casual, unscripted, reacts to the people present, everyday or household topics.",
            "broadcast": "A voice played from a device: TV show, YouTube or other video, radio, podcast, audiobook, "
                         "song lyrics, ads, narration, a presenter addressing an audience.",
        },
    },
    "medium": {
        "type": "choice",
        "instructions": {
            "recording": CONTEXT,
            "question": "If the speaker labeled `target_speaker` is coming from a device, what kind of source is it most likely?",
        },
        "criteria": {
            "tv": "A TV program: news, sitcom, drama, sports, game show, TV ads.",
            "youtube": "A YouTube or online video: creator talking to the camera, reviews, tutorials, vlogs, sponsor reads.",
            "radio_podcast": "Radio, a podcast or an audiobook: audio-only talk, call-ins, hosts, station IDs.",
            "music": "Song lyrics or singing.",
            "not_a_device": "Not from a device: a person present in the room.",
        },
    },
}

router = APIRouter()


def key() -> str | None:
    """The TypeSafe key, from the server's environment or its key file."""
    k = os.environ.get("TYPESAFE_API_KEY", "").strip()
    if k:
        return k
    try:
        return KEY_FILE.read_text().strip() or None
    except OSError:
        return None


def save_key(value: str):
    """Write the key where only this user can read it."""
    KEY_FILE.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(KEY_FILE, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w") as f:
        f.write(value.strip() + "\n")
    os.chmod(KEY_FILE, 0o600)


def _phone(authorization: str | None) -> dict:
    token = authorization[7:] if authorization and authorization.startswith("Bearer ") else None
    phone = auth.check(token)
    if phone is None:
        raise HTTPException(401, "not paired")
    return phone


def state(item: dict) -> dict:
    """What Jev sees for one voice: the lines (trimmed to fit), which letter it is, and the sounds heard."""
    lines, chars = [], 0
    for l in item.get("lines") or []:
        text = str(l.get("text") or "").strip()
        if not text:
            continue
        if len(lines) >= MAX_LINES or chars + len(text) > MAX_CHARS:
            break
        lines.append({"speaker": str(l.get("speaker") or "?"), "text": text})
        chars += len(text)
    s = {"lines": lines, "target_speaker": str(item.get("target") or "")}
    sounds = [str(x) for x in item.get("sounds") or []][:12]
    if sounds:
        s["background_sounds_heard"] = sounds
    return s


def valid(item) -> str | None:
    """Why an item can't be asked about (None: it can)."""
    if not isinstance(item, dict) or not item.get("id"):
        return "no id"
    s = state(item)
    if not s["target_speaker"]:
        return "no target speaker"
    if not any(l["speaker"] == s["target_speaker"] for l in s["lines"]):
        return "the target speaker has no lines"
    return None


def answer(out: dict) -> dict:
    """Jev's answers as the phone wants them."""
    src = out["answers"]["source"]
    med = out["answers"]["medium"]
    return {"broadcast": round(float(src["probabilities"]["broadcast"]), 4),
            "medium": med["choice"],
            "media": {k: round(float(v), 4) for k, v in med["probabilities"].items()}}


async def ask(client: httpx.AsyncClient, k: str, item: dict) -> dict:
    """One voice. Retries what TypeSafe says to retry (busy, rate-limited), then gives up with the reason."""
    body = {"model": MODEL, "state": state(item), "questions": QUESTIONS}
    why = "no answer"
    for attempt in range(5):
        try:
            r = await client.post(URL, json=body, headers={"Authorization": f"Bearer {k}"})
        except httpx.HTTPError as e:
            why = f"couldn't reach TypeSafe ({type(e).__name__})"
            await asyncio.sleep(2 ** attempt)
            continue
        if r.status_code in (429, 500, 502, 503, 529):
            why = f"TypeSafe busy ({r.status_code})"
            await asyncio.sleep(float(r.headers.get("retry-after", 2 ** attempt)))
            continue
        if r.status_code == 401:
            raise HTTPException(503, "the TypeSafe key on this computer was refused")
        if r.status_code >= 400:
            return {"error": f"TypeSafe refused it ({r.status_code}): {r.text[:200]}"}
        out = r.json()
        return {"model": out.get("model"), "tokens": (out.get("usage") or {}).get("input_tokens", 0)} | answer(out)
    return {"error": why}


def _note(msg: str):
    try:
        from .api import note
        note(msg)
    except Exception:
        pass


@router.get("/v1/media")
def media_status():
    return {"available": key() is not None, "model": MODEL}


@router.post("/v1/media/judge")
async def judge(body: dict = Body(...), authorization: str | None = Header(None)):
    _phone(authorization)
    k = key()
    if k is None:
        raise HTTPException(503, "no TypeSafe key on this computer: run  boswell-server typesafe-key")
    items = body.get("items")
    if not isinstance(items, list) or not items:
        raise HTTPException(400, "expected {\"items\": [...]}")
    if len(items) > MAX_ITEMS:
        raise HTTPException(400, f"at most {MAX_ITEMS} voices at a time")
    errors = {}
    todo = []
    for it in items:
        why = valid(it)
        if why:
            errors[str(it.get("id") if isinstance(it, dict) else "?")] = why
        else:
            todo.append(it)
    gate = asyncio.Semaphore(PARALLEL)
    async with httpx.AsyncClient(timeout=httpx.Timeout(30.0, connect=5.0)) as c:
        async def one(it):
            async with gate:
                return str(it["id"]), await ask(c, k, it)
        results = await asyncio.gather(*(one(it) for it in todo))
    answers, model, tokens = {}, None, 0
    for id_, r in results:
        if "error" in r:
            errors[id_] = r["error"]
        else:
            model = r.pop("model") or model
            tokens += r.pop("tokens") or 0
            answers[id_] = r
    _note(f"TV check: {len(answers)} voices asked, {sum(a['broadcast'] >= 0.5 for a in answers.values())} sound like a device"
          + (f", {len(errors)} not asked" if errors else ""))
    return {"model": model or MODEL, "answers": answers, "errors": errors, "input_tokens": tokens}
