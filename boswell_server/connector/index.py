"""The connector's index: one SQLite file built from the newest backup, with full-text search.

It follows the phone's own archive (Archive.kt) so the conversations and names an assistant
sees are the ones the phone shows:

  - a clip is a sidecar (files/clips/<stem>.json) and, once transcribed, its transcript; it has
    speech when the transcript has lines;
  - speech clips, in order of when they started, are one conversation while each starts within
    CONVERSATION_GAP (60 s) of the last one ending; a conversation's id is its first clip's
    start in milliseconds;
  - a clip's voice is a person by SpeakerStore.currentPerson: the voiceprint filed from that
    voice, else a hand assignment, else the person its transcript recorded, through merges;
  - inside a conversation, a voice nobody is filed under takes the key of an earlier voice it
    sounds like (SAME_VOICE, the voice model's own threshold), else a new "Unknown voice N";
  - Boswell's own spoken answers are their own speaker, never a person.

Unchanged clips are carried over from the previous index (a backup's files are named by their
content), so a day's new backup reads only the transcripts that are new or changed.
"""
import json
import os
import sqlite3
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from . import local_zone
from .source import DATABASES, Backup

SCHEMA = 3
CONVERSATION_GAP = 60.0
BOSWELL_LABEL, BOSWELL_KEY, BOSWELL_DECISION, BOSWELL_NAME = "BOSWELL", "boswell", "boswell", "Boswell"
MEDIA_NAME = "TV / media"
UNATTRIBUTED = "Unknown speaker"
# VoiceModel.kt: (embedding size, sameVoice) by the id the phone files its model under.
SAME_VOICE = {"wespeaker-resnet34-lm": (256, 0.60), "redimnet2-b6-vb2vox2-lm": (192, 0.69)}

TABLES = """
CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE clips (name TEXT PRIMARY KEY, started REAL, ended REAL, seconds REAL, time_known INTEGER,
    speech INTEGER, engine TEXT, side_key TEXT, tr_key TEXT, conversation INTEGER);
CREATE INDEX clips_started ON clips(started);
CREATE INDEX clips_conv ON clips(conversation);
CREATE TABLE voices (clip TEXT, label TEXT, ord INTEGER, recorded INTEGER, decision TEXT, seconds REAL, emb BLOB,
    person INTEGER, conv_key TEXT, PRIMARY KEY (clip, label));
CREATE TABLE lines (id INTEGER PRIMARY KEY, clip TEXT, t0 REAL, t1 REAL, label TEXT, text TEXT,
    conversation INTEGER, key TEXT, speaker TEXT);
CREATE INDEX lines_clip ON lines(clip);
CREATE INDEX lines_conv ON lines(conversation, t0);
CREATE TABLE people (id INTEGER PRIMARY KEY, name TEXT, kind TEXT, display TEXT, named INTEGER, owner INTEGER,
    conversations INTEGER DEFAULT 0, seconds REAL DEFAULT 0, first_heard REAL, last_heard REAL);
CREATE TABLE merged (from_id INTEGER PRIMARY KEY, into_id INTEGER);
CREATE TABLE conversations (id INTEGER PRIMARY KEY, started REAL, ended REAL, day TEXT, clips INTEGER,
    speech_seconds REAL, lines INTEGER, speakers TEXT, names TEXT, snippet TEXT, title TEXT, summary TEXT);
CREATE INDEX conv_day ON conversations(day);
CREATE INDEX conv_started ON conversations(started);
CREATE TABLE conv_people (conversation INTEGER, key TEXT, person INTEGER, name TEXT, seconds REAL, day TEXT, started REAL);
CREATE INDEX cp_person ON conv_people(person, started);
CREATE INDEX cp_conv ON conv_people(conversation);
CREATE TABLE todos (id INTEGER PRIMARY KEY, text TEXT, category TEXT, due REAL, done INTEGER, created REAL, done_at REAL, source TEXT);
CREATE TABLE facts (id INTEGER PRIMARY KEY, person TEXT, fact TEXT, at REAL);
CREATE TABLE logs (id INTEGER PRIMARY KEY, kind TEXT, note TEXT, amount REAL, at REAL);
CREATE TABLE exchanges (id INTEGER PRIMARY KEY, at REAL, source TEXT, question TEXT, answer TEXT, error INTEGER);
CREATE VIRTUAL TABLE lines_fts USING fts5(text, content='lines', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2');
CREATE VIRTUAL TABLE notes_fts USING fts5(title, summary, content='conversations', content_rowid='id', tokenize='porter unicode61 remove_diacritics 2');
"""


def _setting(settings: dict, key: str):
    """A value from the phone's settings.json ({"t": type, "v": value})."""
    v = settings.get(key)
    return v.get("v") if isinstance(v, dict) else v


def _unit(b: bytes | None) -> np.ndarray | None:
    if not b:
        return None
    """Matching.unit: scaled to length 1 in float32, then compared in double precision as the phone does."""
    v = np.frombuffer(b, dtype="<f4").astype(np.float64)
    n = float(np.sqrt(np.dot(v, v)))
    return (v / n).astype(np.float32).astype(np.float64) if n > 0 else v


def _ro(path: Path) -> sqlite3.Connection:
    return sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)


def _rows(db: sqlite3.Connection, sql: str) -> list:
    """A query on one of the phone's databases; nothing if the table isn't there (an older app)."""
    try:
        return db.execute(sql).fetchall()
    except sqlite3.Error:
        return []


def build(backup: Backup, out: Path, previous: Path | None = None, cache: Path | None = None) -> dict:
    """Write the index for [backup] to [out] (replaced whole, at the end). [previous] is the
    last index, whose unchanged clips are carried over. Returns what it did."""
    t0 = time.time()
    zone = local_zone()
    cache = cache or out.parent / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    cache.chmod(0o700)
    tmp = out.with_name(out.name + ".building")
    for p in (tmp, Path(str(tmp) + "-journal")):
        p.unlink(missing_ok=True)
    db = sqlite3.connect(tmp.resolve().as_uri(), uri=True)
    db.executescript("PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; PRAGMA temp_store=MEMORY;" + TABLES)

    # The phone's databases, copied first (SQLite never opens anything in the backup).
    dbs = {}
    for name in DATABASES:
        dest = cache / name
        if backup.copy(f"databases/{name}", dest):
            dbs[name] = dest
    settings = {}
    if backup.key("settings.json"):
        try:
            settings = json.loads(backup.read("settings.json"))
        except Exception:
            pass
    model = str(_setting(settings, "voice_model") or "wespeaker-resnet34-lm")
    dim, same_voice = SAME_VOICE.get(model, SAME_VOICE["wespeaker-resnet34-lm"])

    # --- clips: carried over when neither file changed, read otherwise -----------------------
    sidecars = backup.stems("clips", "json")
    transcripts = backup.stems("transcripts", "json")
    wanted = {stem + ".wav": (backup.key(p), backup.key(transcripts[stem]) if stem in transcripts else None)
              for stem, p in sidecars.items()}
    carried = 0
    if previous and previous.exists():
        try:
            db.execute("ATTACH DATABASE ? AS old", (previous.resolve().as_uri() + "?mode=ro",))
            if db.execute("SELECT value FROM old.meta WHERE key = 'schema'").fetchone() == (str(SCHEMA),):
                db.execute("CREATE TEMP TABLE keep (name TEXT PRIMARY KEY, side_key TEXT, tr_key TEXT)")
                db.executemany("INSERT INTO keep VALUES (?, ?, ?)", [(n, s, t) for n, (s, t) in wanted.items()])
                db.execute("""INSERT INTO clips (name, started, ended, seconds, time_known, speech, engine, side_key, tr_key)
                    SELECT c.name, c.started, c.ended, c.seconds, c.time_known, c.speech, c.engine, c.side_key, c.tr_key
                    FROM old.clips c JOIN keep k ON k.name = c.name AND k.side_key IS c.side_key AND k.tr_key IS c.tr_key""")
                db.execute("""INSERT INTO voices (clip, label, ord, recorded, decision, seconds, emb)
                    SELECT clip, label, ord, recorded, decision, seconds, emb FROM old.voices WHERE clip IN (SELECT name FROM main.clips)""")
                db.execute("""INSERT INTO lines (clip, t0, t1, label, text)
                    SELECT clip, t0, t1, label, text FROM old.lines WHERE clip IN (SELECT name FROM main.clips) ORDER BY id""")
                carried = db.execute("SELECT COUNT(*) FROM clips").fetchone()[0]
            db.commit()
            db.execute("DETACH old")
        except sqlite3.Error:
            db.rollback()
            for t in ("clips", "voices", "lines"):
                db.execute(f"DELETE FROM {t}")
            carried = 0
    have = {r[0] for r in db.execute("SELECT name FROM clips")}
    read = 0
    for stem, side_path in sidecars.items():
        name = stem + ".wav"
        if name in have:
            continue
        side_key, tr_key = wanted[name]
        try:
            times = json.loads(backup.read(side_path))
            started, ended = float(times["started"]), float(times["ended"])
        except Exception:
            continue      # a sidecar that can't be read: the phone skips it too
        t = None
        if stem in transcripts:
            try:
                t = json.loads(backup.read(transcripts[stem]))
                if not isinstance(t.get("segments"), list) or not isinstance(t.get("speakers"), dict):
                    t = None    # a transcript that only says why it failed ("error")
            except Exception:
                t = None
        read += 1
        segs = t["segments"] if t else []
        db.execute("INSERT INTO clips (name, started, ended, seconds, time_known, speech, engine, side_key, tr_key) VALUES (?,?,?,?,?,?,?,?,?)",
                   (name, started, ended, float(times.get("seconds") or ended - started), 1 if times.get("time_known") else 0,
                    1 if segs else 0, (t or {}).get("engine"), side_key, tr_key))
        if not t:
            continue
        embs = t.get("embeddings") or {}
        for i, (label, sp) in enumerate(t["speakers"].items()):
            sp = sp if isinstance(sp, dict) else {}
            e = embs.get(label)
            emb = np.asarray(e, dtype="<f4").tobytes() if isinstance(e, list) and e else None
            db.execute("INSERT OR REPLACE INTO voices (clip, label, ord, recorded, decision, seconds, emb) VALUES (?,?,?,?,?,?,?)",
                       (name, label, i, sp.get("person_id"), sp.get("decision"), float(sp.get("seconds") or 0), emb))
        db.executemany("INSERT INTO lines (clip, t0, t1, label, text) VALUES (?,?,?,?,?)",
                       [(name, started + float(s.get("start", 0)), started + float(s.get("end", 0)), s.get("speaker"), str(s.get("text") or ""))
                        for s in segs if isinstance(s, dict)])
    db.commit()

    # --- who each voice is (SpeakerStore.currentPeople) ---------------------------------------
    merges, filed, assigned, people = {}, {}, {}, []
    if "speakers.db" in dbs:
        sdb = _ro(dbs["speakers.db"])
        merges = dict(_rows(sdb, "SELECT from_id, into_id FROM merges"))
        for clip, speaker, pid in _rows(sdb, "SELECT clip, speaker, person_id FROM voiceprints WHERE clip IS NOT NULL AND speaker IS NOT NULL ORDER BY id"):
            filed.setdefault((clip, speaker), pid)
        assigned = {(c, s): p for c, s, p in _rows(sdb, "SELECT clip, speaker, person_id FROM assigned")}
        people = _rows(sdb, "SELECT id, name, kind FROM people")
        sdb.close()

    def follow(pid):
        for _ in range(32):
            nxt = merges.get(pid)
            if nxt is None:
                return pid
            pid = nxt
        return pid

    def who(clip, label, recorded):
        pid = filed.get((clip, label))
        if pid is None:
            pid = assigned.get((clip, label))
        if pid is None:
            pid = recorded
        return follow(pid) if pid is not None else None

    owner = _setting(settings, "owner_person")
    owner = follow(int(owner)) if isinstance(owner, (int, float)) and owner >= 0 else None
    person = {pid: (name, kind) for pid, name, kind in people}

    def display(key: str | None) -> str:
        if key is None:
            return UNATTRIBUTED
        if key == BOSWELL_KEY:
            return BOSWELL_NAME
        if key.startswith("p"):
            pid = int(key[1:])
            name, kind = person.get(pid, (None, None))
            if name:
                return name
            return MEDIA_NAME if kind == "media" else f"Unknown voice #{pid}"
        return f"Unknown voice {key[1:]}"

    # --- conversations (Archive.rebuildConversations and linkSpeakers) ------------------------
    speech = db.execute("SELECT name, started, ended FROM clips WHERE speech = 1 ORDER BY started, name").fetchall()
    voices_by_clip: dict[str, list] = {}
    for clip, label, recorded, decision, seconds, emb in db.execute(
            "SELECT clip, label, recorded, decision, seconds, emb FROM voices ORDER BY clip, ord"):
        voices_by_clip.setdefault(clip, []).append((label, recorded, decision, seconds, emb))
    with_lines = set(db.execute("SELECT DISTINCT clip, label FROM lines WHERE label IS NOT NULL").fetchall())
    keys_out, conv_rows, conv_people, clip_conv = [], [], [], []
    i = 0
    while i < len(speech):
        j = i
        while j + 1 < len(speech) and speech[j + 1][1] - speech[j][2] <= CONVERSATION_GAP:
            j += 1
        group = speech[i:j + 1]
        cid = int(group[0][1] * 1000)
        heard: list[tuple[str, np.ndarray]] = []
        anon = 0
        talk: dict[str, float] = {}
        for clip, _, _ in group:
            clip_conv.append((cid, clip))
            for label, recorded, decision, seconds, emb in voices_by_clip.get(clip, []):
                if decision == BOSWELL_DECISION:
                    keys_out.append((None, BOSWELL_KEY, clip, label))
                    continue
                pid = who(clip, label, recorded)
                v = _unit(emb)
                if pid is not None:
                    key = f"p{pid}"
                else:
                    best = None
                    if v is not None and heard:
                        # Matching.dot: prints from different models (sizes) score -1; the first best wins a tie.
                        scores = [float(np.dot(v, h)) if h.shape == v.shape else -1.0 for _, h in heard]
                        k = int(np.argmax(scores))
                        best = heard[k][0] if scores[k] >= same_voice else None
                    if best is None:
                        anon += 1
                        best = f"v{anon}"
                    key = best
                if v is not None:
                    heard.append((key, v))
                keys_out.append((pid, key, clip, label))
                if (clip, label) in with_lines:
                    talk[key] = talk.get(key, 0.0) + (seconds or 0.0)
        ranked = sorted(talk.items(), key=lambda kv: -kv[1])
        started, ended = group[0][1], group[-1][2]
        day = datetime.fromtimestamp(started, zone).date().isoformat()
        conv_rows.append((cid, started, ended, day, len(group), sum(talk.values()),
                          "|".join(k for k, _ in ranked), "|".join(display(k) for k, _ in ranked)))
        for k, s in ranked:
            conv_people.append((cid, k, int(k[1:]) if k.startswith("p") else None, display(k), s, day, started))
        i = j + 1
    db.executemany("UPDATE voices SET person = ?, conv_key = ? WHERE clip = ? AND label = ?", keys_out)
    db.executemany("UPDATE clips SET conversation = ? WHERE name = ?", clip_conv)
    db.executemany("INSERT INTO conversations (id, started, ended, day, clips, speech_seconds, speakers, names) VALUES (?,?,?,?,?,?,?,?)", conv_rows)
    db.executemany("INSERT INTO conv_people VALUES (?,?,?,?,?,?,?)", conv_people)

    # Each line: its conversation, its voice's key and the name to show.
    db.execute("""UPDATE lines SET conversation = (SELECT conversation FROM clips WHERE clips.name = lines.clip),
        key = CASE WHEN label = ? THEN ? ELSE (SELECT conv_key FROM voices v WHERE v.clip = lines.clip AND v.label = lines.label) END""",
               (BOSWELL_LABEL, BOSWELL_KEY))
    names = {k: display(k) for (k,) in db.execute("SELECT DISTINCT key FROM lines WHERE key IS NOT NULL")}
    db.executemany("UPDATE lines SET speaker = ? WHERE key = ?", [(n, k) for k, n in names.items()])
    db.execute("UPDATE lines SET speaker = ? WHERE key IS NULL", (UNATTRIBUTED,))
    # The snippet is the first three lines, as the phone shows it.
    snippets = []
    for (cid,) in db.execute("SELECT id FROM conversations").fetchall():
        rows = db.execute("SELECT text FROM lines WHERE conversation = ? ORDER BY t0, id LIMIT 3", (cid,)).fetchall()
        snippets.append((" ".join(r[0] for r in rows)[:240], cid))
    db.executemany("UPDATE conversations SET snippet = ? WHERE id = ?", snippets)
    db.execute("UPDATE conversations SET lines = (SELECT COUNT(*) FROM lines WHERE lines.conversation = conversations.id)")

    # --- people ------------------------------------------------------------------------------
    db.executemany("INSERT INTO people (id, name, kind, display, named, owner) VALUES (?,?,?,?,?,?)",
                   [(pid, name, kind, display(f"p{pid}"), 1 if name else 0, 1 if pid == owner else 0) for pid, name, kind in people])
    db.executemany("INSERT INTO merged VALUES (?, ?)", [(f, follow(f)) for f in merges])
    db.execute("""UPDATE people SET conversations = s.n, seconds = s.secs, first_heard = s.first, last_heard = s.last FROM
        (SELECT cp.person AS pid, COUNT(DISTINCT cp.conversation) AS n, SUM(cp.seconds) AS secs, MIN(c.started) AS first, MAX(c.ended) AS last
         FROM conv_people cp JOIN conversations c ON c.id = cp.conversation WHERE cp.person IS NOT NULL GROUP BY cp.person) s
        WHERE people.id = s.pid""")

    # --- what the assistant keeps -------------------------------------------------------------
    notes = 0
    if "assistant.db" in dbs:
        adb = _ro(dbs["assistant.db"])
        rows = _rows(adb, "SELECT id, title, summary FROM conv_notes")
        db.executemany("UPDATE conversations SET title = ?, summary = ? WHERE id = ?",
                       [(t, s if s and s.strip() else None, i) for i, t, s in rows])
        notes = db.execute("SELECT COUNT(*) FROM conversations WHERE title IS NOT NULL OR summary IS NOT NULL").fetchone()[0]
        db.executemany("INSERT INTO exchanges VALUES (?,?,?,?,?,?)",
                       _rows(adb, "SELECT id, at, source, question, answer, error FROM exchanges"))
        adb.close()
    if "life.db" in dbs:
        ldb = _ro(dbs["life.db"])
        db.executemany("INSERT INTO facts VALUES (?,?,?,?)", _rows(ldb, "SELECT id, person, fact, at FROM facts"))
        db.executemany("INSERT INTO logs VALUES (?,?,?,?,?)", _rows(ldb, "SELECT id, kind, note, amount, at FROM logs"))
        ldb.close()
    if "todo.db" in dbs:
        tdb = _ro(dbs["todo.db"])
        db.executemany("INSERT INTO todos VALUES (?,?,?,?,?,?,?,?)",
                       _rows(tdb, "SELECT id, text, category, due, done, created, done_at, source FROM todos"))
        tdb.close()

    db.execute("INSERT INTO lines_fts(lines_fts) VALUES ('rebuild')")
    db.execute("INSERT INTO notes_fts(notes_fts) VALUES ('rebuild')")
    counts = {t: db.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0]
              for t in ("clips", "conversations", "lines", "people", "todos", "facts")}
    counts["named_people"] = db.execute("SELECT COUNT(*) FROM people WHERE named = 1").fetchone()[0]
    stats = {"backup": backup.name, "backup_created": backup.created, "built": time.time(), "seconds": round(time.time() - t0, 2),
             "clips_read": read, "clips_carried": carried, "notes": notes, "voice_model": model, "zone": str(zone),
             "owner": owner, **counts}
    meta = {"schema": SCHEMA, **stats}
    db.executemany("INSERT INTO meta VALUES (?, ?)", [(k, json.dumps(v) if not isinstance(v, str) else v) for k, v in meta.items()])
    db.commit()
    db.execute("PRAGMA journal_mode=DELETE")
    db.execute("ANALYZE")
    db.commit()
    db.close()
    tmp.chmod(0o600)
    os.replace(tmp, out)
    for name in dbs.values():
        name.unlink(missing_ok=True)    # private copies of the phone's databases: not kept once read
    return stats
