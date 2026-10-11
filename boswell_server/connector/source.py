"""Reading a phone backup, without changing it: an incremental one (a manifest and its
content-addressed blobs) or an older full zip.

Every file is opened for reading only. The databases are copied into the connector's own
cache before SQLite sees them, so nothing (not even a lock or a journal) touches the backup.
"""
import json
import shutil
import zipfile
from pathlib import Path

from .. import backups

DATABASES = ("speakers.db", "assistant.db", "life.db", "todo.db")


class Backup:
    """One backup. [key] says which version of a file it holds (a sha256, or a zip entry's
    CRC and size), so the index can tell what changed between two backups without reading it."""

    def __init__(self, path: Path, created: float):
        self.path = path
        self.created = created
        self.name = path.name
        self._zip = None
        if path.suffix == ".json":
            m = json.loads(path.read_text())
            self.store = backups.blobs_dir(path.parent)
            self.entries = {e["path"]: e["sha256"] for e in m["entries"]}
        else:
            self._zip = zipfile.ZipFile(path)
            self.entries = {i.filename: f"{i.CRC:08x}-{i.file_size}" for i in self._zip.infolist() if not i.is_dir()}

    def close(self):
        if self._zip:
            self._zip.close()
            self._zip = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def key(self, path: str) -> str | None:
        return self.entries.get(path)

    def read(self, path: str) -> bytes:
        if self._zip:
            return self._zip.read(path)
        sha = self.entries[path]
        if not backups.SHA.fullmatch(sha):
            raise ValueError(f"bad sha256 for {path}")
        with open(self.store / sha, "rb") as f:
            return f.read()

    def copy(self, path: str, dest: Path) -> bool:
        """A copy of [path] at [dest] (for SQLite to open); False if the backup hasn't got it."""
        if path not in self.entries:
            return False
        part = dest.with_name(dest.name + ".part")
        if self._zip:
            with self._zip.open(path) as src, open(part, "wb") as out:
                shutil.copyfileobj(src, out, 1 << 20)
        else:
            shutil.copyfile(self.store / self.entries[path], part)
        part.chmod(0o600)
        part.replace(dest)
        return True

    def stems(self, folder: str, ext: str) -> dict[str, str]:
        """files/<folder>/<stem>.<ext> in this backup: stem -> path."""
        pre, suf = f"files/{folder}/", f".{ext}"
        return {p[len(pre):-len(suf)]: p for p in self.entries if p.startswith(pre) and p.endswith(suf)}


def newest(root: Path) -> tuple[Path, float] | None:
    """The newest backup of any phone under [root] (DATA/backups): (its manifest or zip, when made).
    A manifest whose files aren't all there (a backup being cleaned up) is passed over."""
    found = []
    if not root.is_dir():
        return None
    for d in root.iterdir():
        if d.is_dir():
            for _, f, created, _ in backups.listing(d):
                found.append((created, f))
    for created, f in sorted(found, key=lambda x: x[0], reverse=True):
        if f.suffix == ".zip" or _complete(f):
            return f, created
    return None


_complete_seen: dict[tuple[str, int], bool] = {}


def _complete(manifest: Path) -> bool:
    try:
        key = (str(manifest), manifest.stat().st_mtime_ns)
        if _complete_seen.get(key):
            return True      # a kept backup's files stay until the backup itself goes
        store = backups.blobs_dir(manifest.parent)
        ok = all((store / e["sha256"]).is_file() for e in json.loads(manifest.read_text())["entries"])
        _complete_seen[key] = ok
        return ok
    except Exception:
        return False
