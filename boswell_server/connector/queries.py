"""What the connector's tools answer, as plain functions over the index (read-only SQLite).

Every time shown is local time (the index's time zone); every list is capped, and long
transcripts come a page at a time.
"""
import json
import re
import sqlite3
import time
from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo


class Refused(ValueError):
    """A question the index can't answer as asked; the message says why, for the assistant."""


MAX_LINES = 500
MAX_TEXT = 60_000        # characters of transcript in one answer, at most


def connect(path) -> sqlite3.Connection:
    db = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True, check_same_thread=False)
    db.row_factory = sqlite3.Row
    return db


def meta(db) -> dict:
    out = {}
    for k, v in db.execute("SELECT key, value FROM meta"):
        try:
            out[k] = json.loads(v)
        except Exception:
            out[k] = v
    return out


def zone(db) -> ZoneInfo:
    try:
        return ZoneInfo(meta(db).get("zone") or "UTC")
    except Exception:
        return ZoneInfo("UTC")


# --- times ------------------------------------------------------------------------------------

def _dt(t: float, tz) -> datetime:
    return datetime.fromtimestamp(t, tz)


def stamp(t: float | None, tz) -> str | None:
    return None if t is None else _dt(t, tz).strftime("%Y-%m-%d %H:%M")


def as_of(db) -> dict:
    """How current the data is: the backup it came from (the phone backs up about once a day)."""
    m = meta(db)
    tz = zone(db)
    return {"data_through": stamp(m.get("backup_created"), tz), "timezone": str(tz)}


def parse_day(s: str | None, tz, default: date | None = None) -> date | None:
    if s is None or str(s).strip() == "":
        return default
    s = str(s).strip().lower()
    today = datetime.now(tz).date()
    if s == "today":
        return today
    if s == "yesterday":
        return today - timedelta(days=1)
    try:
        return date.fromisoformat(s[:10])
    except ValueError:
        raise Refused(f"not a date: {s!r}; use YYYY-MM-DD, 'today' or 'yesterday'")


def day_bounds(d: date, tz) -> tuple[float, float]:
    start = datetime(d.year, d.month, d.day, tzinfo=tz)
    end = start + timedelta(days=1)
    # Built from the date, not by adding 24 hours, so days with a clock change are whole.
    end = datetime(end.year, end.month, end.day, tzinfo=tz)
    return start.timestamp(), end.timestamp()


def date_range(db, start_date, end_date, default_days: int, max_days: int = 400) -> tuple[date, date, float, float]:
    tz = zone(db)
    last = datetime.fromtimestamp(meta(db).get("backup_created") or time.time(), tz).date()
    end = parse_day(end_date, tz, last)
    start = parse_day(start_date, tz, end - timedelta(days=default_days - 1))
    if start > end:
        raise Refused("start_date is after end_date")
    if (end - start).days >= max_days:
        raise Refused(f"at most {max_days} days at a time")
    return start, end, day_bounds(start, tz)[0], day_bounds(end, tz)[1]


def _clamp(n, lo: int, hi: int, name: str) -> int:
    try:
        n = int(n)
    except (TypeError, ValueError):
        raise Refused(f"{name} must be a whole number")
    return max(lo, min(hi, n))


# --- people -----------------------------------------------------------------------------------

def find_person(db, name_or_id) -> sqlite3.Row:
    """A person by id ("12", "#12"), by name (exact, then the start of a name or of a word in it),
    or "me"/"owner" for the owner. Merged ids lead to whoever they became."""
    s = str(name_or_id or "").strip()
    if not s:
        raise Refused("say who: a name or a person id")
    if s.lower() in ("me", "owner", "myself", "i"):
        row = db.execute("SELECT * FROM people WHERE owner = 1").fetchone()
        if row:
            return row
    m = re.fullmatch(r"(?:#|p|id\s*)?(\d{1,12})", s, re.I)
    if m:
        pid = int(m.group(1))
        into = db.execute("SELECT into_id FROM merged WHERE from_id = ?", (pid,)).fetchone()
        row = db.execute("SELECT * FROM people WHERE id = ?", (into[0] if into else pid,)).fetchone()
        if row:
            return row
        raise Refused(f"no person with id {pid}")
    row = db.execute("SELECT * FROM people WHERE name = ? COLLATE NOCASE", (s,)).fetchone()
    if row:
        return row
    like = s.replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
    rows = db.execute("""SELECT * FROM people WHERE name IS NOT NULL AND (name LIKE ? ESCAPE '\\' OR name LIKE ? ESCAPE '\\')
        ORDER BY conversations DESC LIMIT 6""", (like + "%", "% " + like + "%")).fetchall()
    if len(rows) == 1:
        return rows[0]
    if rows:
        raise Refused(f"{s!r} could be: " + ", ".join(f"{r['name']} (id {r['id']})" for r in rows))
    if s.lower() in ("tv", "media", "tv / media"):
        raise Refused("TV and video voices are listed by list_people with is_media true; ask for one by id")
    raise Refused(f"nobody named {s!r}; list_people shows everyone named")


def _person(r: sqlite3.Row, tz) -> dict:
    return {"id": r["id"], "name": r["display"], "named": bool(r["named"]), "is_owner": bool(r["owner"]),
            "is_media": r["kind"] == "media", "conversations": r["conversations"] or 0,
            "talk_minutes": round((r["seconds"] or 0) / 60, 1),
            "first_heard": stamp(r["first_heard"], tz), "last_heard": stamp(r["last_heard"], tz)}


def list_people(db, include_unnamed: bool = False, limit: int = 100) -> dict:
    tz = zone(db)
    limit = _clamp(limit, 1, 500, "limit")
    named = db.execute("SELECT * FROM people WHERE named = 1 ORDER BY owner DESC, last_heard IS NULL, last_heard DESC, name LIMIT ?",
                       (limit,)).fetchall()
    out = {"people": [_person(r, tz) for r in named], **as_of(db)}
    if include_unnamed:
        rows = db.execute("SELECT * FROM people WHERE named = 0 AND conversations > 0 ORDER BY conversations DESC, last_heard DESC LIMIT ?",
                          (limit,)).fetchall()
        out["unnamed_voices"] = [_person(r, tz) for r in rows]
        out["unnamed_voices_total"] = db.execute("SELECT COUNT(*) FROM people WHERE named = 0 AND conversations > 0").fetchone()[0]
    return out


def get_person(db, name_or_id, limit: int = 10) -> dict:
    tz = zone(db)
    limit = _clamp(limit, 1, 50, "limit")
    p = find_person(db, name_or_id)
    key = f"p{p['id']}"
    now = meta(db).get("backup_created") or time.time()
    recent = db.execute("""SELECT c.*, cp.seconds AS mine FROM conv_people cp JOIN conversations c ON c.id = cp.conversation
        WHERE cp.key = ? ORDER BY c.started DESC LIMIT ?""", (key, limit)).fetchall()

    def count(since):
        return db.execute("SELECT COUNT(*), COALESCE(SUM(seconds), 0) FROM conv_people WHERE key = ? AND started >= ?", (key, since)).fetchone()

    w, m = count(now - 7 * 86400), count(now - 30 * 86400)
    days = db.execute("SELECT COUNT(DISTINCT day) FROM conv_people WHERE key = ?", (key,)).fetchone()[0]
    together = db.execute("""SELECT o.name, o.person, COUNT(*) AS n FROM conv_people me JOIN conv_people o
        ON o.conversation = me.conversation AND o.key != me.key WHERE me.key = ? AND o.person IS NOT NULL
        GROUP BY o.key ORDER BY n DESC LIMIT 6""", (key,)).fetchall()
    facts = []
    if p["name"]:
        first = p["name"].split()[0]
        facts = db.execute("""SELECT person, fact, at FROM facts WHERE person = ? COLLATE NOCASE OR person LIKE ? OR ? LIKE person || '%'
            ORDER BY at DESC LIMIT 100""", (p["name"], f"%{first}%", p["name"])).fetchall()
    return {"person": _person(p, tz),
            "how_often": {"conversations_last_7_days": w[0], "talk_minutes_last_7_days": round(w[1] / 60, 1),
                          "conversations_last_30_days": m[0], "talk_minutes_last_30_days": round(m[1] / 60, 1),
                          "days_heard": days},
            "often_together_with": [{"name": r["name"], "id": r["person"], "conversations": r["n"]} for r in together],
            "life_facts": [{"about": r["person"], "fact": r["fact"], "noted": stamp(r["at"], tz)} for r in facts],
            "recent_conversations": [_conv(r, tz, extra={"their_talk_minutes": round((r["mine"] or 0) / 60, 1)}) for r in recent],
            **as_of(db)}


# --- conversations ----------------------------------------------------------------------------

def _names(r) -> list[str]:
    return [n for n in (r["names"] or "").split("|") if n]


def _conv(r: sqlite3.Row, tz, snippet: int = 200, extra: dict | None = None) -> dict:
    start, end = _dt(r["started"], tz), _dt(r["ended"], tz)
    out = {"conversation_id": r["id"], "date": start.strftime("%Y-%m-%d"), "start": start.strftime("%H:%M"),
           "end": end.strftime("%H:%M"), "minutes": round((r["ended"] - r["started"]) / 60, 1), "people": _names(r),
           "title": r["title"], "summary": r["summary"], "lines": r["lines"]}
    if snippet:
        s = r["snippet"] or ""
        out["snippet"] = s[:snippet] + ("…" if len(s) > snippet else "")
    if extra:
        out.update(extra)
    return {k: v for k, v in out.items() if v is not None}


def get_day(db, day: str, limit: int = 100, offset: int = 0) -> dict:
    tz = zone(db)
    d = parse_day(day, tz)
    if d is None:
        raise Refused("which day? YYYY-MM-DD, 'today' or 'yesterday'")
    limit, offset = _clamp(limit, 1, 200, "limit"), _clamp(offset, 0, 10**6, "offset")
    total = db.execute("SELECT COUNT(*), COALESCE(SUM(speech_seconds), 0) FROM conversations WHERE day = ?", (d.isoformat(),)).fetchone()
    rows = db.execute("SELECT * FROM conversations WHERE day = ? ORDER BY started LIMIT ? OFFSET ?", (d.isoformat(), limit, offset)).fetchall()
    people = db.execute("""SELECT name, SUM(seconds) AS s, COUNT(*) AS n FROM conv_people WHERE day = ? AND key != 'boswell'
        GROUP BY key ORDER BY s DESC LIMIT 30""", (d.isoformat(),)).fetchall()
    out = {"date": d.isoformat(), "weekday": d.strftime("%A"), "conversations_total": total[0],
           "talk_minutes": round(total[1] / 60, 1),
           "people_heard": [{"name": r["name"], "talk_minutes": round(r["s"] / 60, 1), "conversations": r["n"]} for r in people],
           "conversations": [_conv(r, tz) for r in rows], **as_of(db)}
    if offset + len(rows) < total[0]:
        out["next_offset"] = offset + len(rows)
    return out


def recent_conversations(db, days: float = 1, limit: int = 50) -> dict:
    tz = zone(db)
    try:
        days = max(0.04, min(float(days), 31.0))
    except (TypeError, ValueError):
        raise Refused("days must be a number")
    limit = _clamp(limit, 1, 200, "limit")
    since = time.time() - days * 86400
    rows = db.execute("SELECT * FROM conversations WHERE ended >= ? ORDER BY started DESC LIMIT ?", (since, limit)).fetchall()
    total = db.execute("SELECT COUNT(*) FROM conversations WHERE ended >= ?", (since,)).fetchone()[0]
    return {"since": stamp(since, tz), "conversations_total": total, "conversations": [_conv(r, tz) for r in rows], **as_of(db)}


def get_conversation(db, conversation_id, offset: int = 0, limit: int = 200) -> dict:
    tz = zone(db)
    try:
        cid = int(str(conversation_id).strip())
    except ValueError:
        raise Refused("conversation_id is the number search_conversations, get_day or recent_conversations gave")
    offset, limit = _clamp(offset, 0, 10**7, "offset"), _clamp(limit, 1, MAX_LINES, "limit")
    r = db.execute("SELECT * FROM conversations WHERE id = ?", (cid,)).fetchone()
    if r is None:
        raise Refused(f"no conversation {cid} (ids can change when the phone regroups a day; search again)")
    people = db.execute("SELECT name, person, seconds FROM conv_people WHERE conversation = ? ORDER BY seconds DESC", (cid,)).fetchall()
    rows = db.execute("SELECT t0, speaker, text FROM lines WHERE conversation = ? ORDER BY t0, id LIMIT ? OFFSET ?",
                      (cid, limit, offset)).fetchall()
    lines, size = [], 0
    for x in rows:
        s = f"{_dt(x['t0'], tz).strftime('%H:%M:%S')} {x['speaker']}: {x['text']}"
        if lines and size + len(s) > MAX_TEXT:
            break
        lines.append(s)
        size += len(s)
    out = _conv(r, tz, snippet=0)
    out["people"] = [{"name": p["name"], "id": p["person"], "talk_minutes": round(p["seconds"] / 60, 1)} for p in people]
    out.update({"total_lines": r["lines"], "offset": offset, "transcript": lines,
                "format": "each line: local time (HH:MM:SS), speaker, what they said", **as_of(db)})
    if offset + len(lines) < r["lines"]:
        out["next_offset"] = offset + len(lines)
    return out


def _fts_query(q: str) -> str:
    """The words of [q] for FTS5: each a prefix ("word"*), "quoted phrases" kept whole, all required."""
    parts = []
    for phrase, word in re.findall(r'"([^"]+)"|(\S+)', q or ""):
        if phrase:
            words = re.findall(r"\w+", phrase)
            if words:
                parts.append('"' + " ".join(words) + '"')
        else:
            # Quoted, so AND, OR, NEAR and the like are only words here.
            parts += [f'"{w}"*' for w in re.findall(r"\w+", word)]
    if not parts:
        raise Refused("search for some words")
    return " ".join(parts[:20])


def search_conversations(db, query: str, person=None, start_date=None, end_date=None, limit: int = 20, offset: int = 0) -> dict:
    tz = zone(db)
    q = _fts_query(query)
    limit, offset = _clamp(limit, 1, 50, "limit"), _clamp(offset, 0, 10_000, "offset")
    where, args = ["lines_fts MATCH ?"], [q]
    dated = bool(start_date or end_date)
    if dated:
        _, _, lo, hi = date_range(db, start_date, end_date, default_days=3650, max_days=3700)
        where.append("l.t0 >= ? AND l.t0 < ?")
        args += [lo, hi]
    who = None
    if person not in (None, ""):
        who = find_person(db, person)
        where.append("l.conversation IN (SELECT conversation FROM conv_people WHERE key = ?)")
        args.append(f"p{who['id']}")
    cond = " AND ".join(where)
    total = db.execute(f"SELECT COUNT(*) FROM lines_fts JOIN lines l ON l.id = lines_fts.rowid WHERE {cond}", args).fetchone()[0]
    rows = db.execute(f"""SELECT l.id, l.conversation, l.t0, l.speaker, l.text,
            (SELECT COUNT(*) FROM lines x WHERE x.conversation = l.conversation AND (x.t0 < l.t0 OR (x.t0 = l.t0 AND x.id < l.id))) AS line_index
        FROM lines_fts JOIN lines l ON l.id = lines_fts.rowid WHERE {cond} ORDER BY l.t0 DESC LIMIT ? OFFSET ?""",
                      args + [limit, offset]).fetchall()
    titles = {r["conversation"] for r in rows}
    convs = {c["id"]: c for c in db.execute(
        f"SELECT id, title FROM conversations WHERE id IN ({','.join('?' * len(titles))})", list(titles))} if titles else {}
    hits = [{"conversation_id": r["conversation"], "time": _dt(r["t0"], tz).strftime("%Y-%m-%d %H:%M:%S"), "speaker": r["speaker"],
             "text": r["text"][:400], "line_index": r["line_index"],
             **({"conversation_title": convs[r["conversation"]]["title"]} if r["conversation"] in convs and convs[r["conversation"]]["title"] else {})}
            for r in rows]
    # Titles and summaries the assistant wrote that match, too.
    nwhere, nargs = ["notes_fts MATCH ?"], [q]
    if who is not None:
        nwhere.append("c.id IN (SELECT conversation FROM conv_people WHERE key = ?)")
        nargs.append(f"p{who['id']}")
    if dated:
        nwhere.append("c.started >= ? AND c.started < ?")
        nargs += [lo, hi]
    notes = db.execute(f"""SELECT c.* FROM notes_fts JOIN conversations c ON c.id = notes_fts.rowid WHERE {' AND '.join(nwhere)}
        ORDER BY c.started DESC LIMIT 10""", nargs).fetchall()
    out = {"query": query, "matching_lines_total": total, "lines": hits,
           "conversations_whose_title_or_summary_match": [_conv(r, tz, snippet=0) for r in notes],
           "tip": "get_conversation(conversation_id, offset=max(0, line_index - 10)) reads around a line", **as_of(db)}
    if offset + len(rows) < total:
        out["next_offset"] = offset + len(rows)
    return out


# --- everything else --------------------------------------------------------------------------

def list_todos(db, include_done: bool = False) -> dict:
    tz = zone(db)
    rows = db.execute(f"SELECT * FROM todos {'' if include_done else 'WHERE done = 0'} ORDER BY done, due IS NULL, due, created DESC LIMIT 500").fetchall()
    return {"todos": [{k: v for k, v in {"id": r["id"], "text": r["text"], "category": r["category"], "due": stamp(r["due"], tz),
                                         "done": bool(r["done"]), "done_at": stamp(r["done_at"], tz), "created": stamp(r["created"], tz),
                                         "source": r["source"]}.items() if v is not None} for r in rows], **as_of(db)}


def list_memories(db, person: str | None = None, query: str | None = None, limit: int = 100) -> dict:
    tz = zone(db)
    limit = _clamp(limit, 1, 500, "limit")
    where, args = [], []
    if person:
        where.append("person LIKE ?")
        args.append(f"%{person.strip()}%")
    if query:
        where.append("fact LIKE ?")
        args.append(f"%{query.strip()}%")
    facts = db.execute(f"SELECT * FROM facts {'WHERE ' + ' AND '.join(where) if where else ''} ORDER BY person, at LIMIT ?", args + [limit]).fetchall()
    lwhere, largs = [], []
    if query:
        lwhere.append("(kind LIKE ? OR note LIKE ?)")
        largs += [f"%{query.strip()}%"] * 2
    logs = [] if person else db.execute(f"SELECT * FROM logs {'WHERE ' + ' AND '.join(lwhere) if lwhere else ''} ORDER BY at DESC LIMIT ?",
                                        largs + [limit]).fetchall()
    return {"life_facts": [{"about": r["person"], "fact": r["fact"], "noted": stamp(r["at"], tz)} for r in facts],
            "logs": [{k: v for k, v in {"kind": r["kind"], "note": r["note"], "amount": r["amount"], "at": stamp(r["at"], tz)}.items()
                      if v is not None} for r in logs], **as_of(db)}


def assistant_history(db, start_date=None, end_date=None, limit: int = 20) -> dict:
    tz = zone(db)
    limit = _clamp(limit, 1, 100, "limit")
    _, _, lo, hi = date_range(db, start_date, end_date, default_days=30, max_days=3700)
    rows = db.execute("SELECT * FROM exchanges WHERE at >= ? AND at < ? AND error = 0 ORDER BY at DESC LIMIT ?", (lo, hi, limit)).fetchall()
    return {"exchanges": [{k: v for k, v in {"at": stamp(r["at"], tz), "how": r["source"], "question": r["question"],
                                             "answer": (r["answer"] or "")[:2000]}.items() if v} for r in rows], **as_of(db)}


def stats(db, start_date=None, end_date=None) -> dict:
    start, end, lo, hi = date_range(db, start_date, end_date, default_days=30)
    people = db.execute("""SELECT name, person, COUNT(DISTINCT conversation) AS n, SUM(seconds) AS s FROM conv_people
        WHERE started >= ? AND started < ? AND key != 'boswell' GROUP BY key ORDER BY s DESC""", (lo, hi)).fetchall()
    days = db.execute("""SELECT day, COUNT(*) AS n, SUM(speech_seconds) AS s, SUM(ended - started) AS span FROM conversations
        WHERE started >= ? AND started < ? GROUP BY day ORDER BY day""", (lo, hi)).fetchall()
    named = [p for p in people if p["person"] is not None and not p["name"].startswith(("Unknown voice", "TV / media"))]
    others = [p for p in people if p not in named]
    return {"start_date": start.isoformat(), "end_date": end.isoformat(),
            "conversations": sum(d["n"] for d in days), "talk_minutes": round(sum(d["s"] or 0 for d in days) / 60, 1),
            "talk_time_by_person": [{"name": p["name"], "id": p["person"], "talk_minutes": round(p["s"] / 60, 1), "conversations": p["n"]}
                                    for p in named[:40]],
            "unnamed_voices_and_media": {"voices": len(others), "talk_minutes": round(sum(p["s"] for p in others) / 60, 1)},
            "by_day": [{"date": d["day"], "conversations": d["n"], "talk_minutes": round((d["s"] or 0) / 60, 1),
                        "conversation_minutes": round((d["span"] or 0) / 60, 1)} for d in days],
            "note": "talk minutes are how long each voice spoke; conversation minutes are first word to last", **as_of(db)}
