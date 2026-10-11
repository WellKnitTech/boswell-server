"""The connector: a read-only remote MCP server over the phone's backups, for an AI assistant
in the cloud (Meta's Muse) to read the owner's lifelog.

It runs as its own process on 127.0.0.1:8770, apart from the phone's server, and holds nothing
but a search index built from the newest backup. Nothing is public until Tailscale Funnel
passes it on (README: "The connector").

    DATA/connector/
      index.db          the search index (rebuilt from the newest backup; never the only copy of anything)
      cache/            the backup's databases, copied before they're opened
      secrets.json      the approval passphrase and the static bearer token (mode 600)
      auth.db           OAuth clients, codes and tokens (tokens only as SHA-256 hashes)
      audit.jsonl       every tool call: when, who, what, how much came back
"""
import os
from pathlib import Path
from zoneinfo import ZoneInfo

from .. import config

PORT = int(os.environ.get("BOSWELL_CONNECTOR_PORT", "8770"))
def _public_url() -> str:
    """BOSWELL_CONNECTOR_URL, or this computer's Tailscale name on Funnel's port 8443."""
    if os.environ.get("BOSWELL_CONNECTOR_URL"):
        return os.environ["BOSWELL_CONNECTOR_URL"].rstrip("/")
    name = config.tailscale_name()
    return f"https://{name}:8443" if name else f"http://127.0.0.1:{PORT}"


PUBLIC_URL = _public_url()
MCP_PATH = "/mcp"
# Who wears the microphone, for the assistant's instructions (BOSWELL_OWNER_NAME; else "the owner").
OWNER = os.environ.get("BOSWELL_OWNER_NAME", "").strip() or None
# How often the index looks for a newer backup, in seconds.
REFRESH = float(os.environ.get("BOSWELL_CONNECTOR_REFRESH", "600"))


def home() -> Path:
    """DATA/connector, private to this user. Read each time, so tests can point DATA elsewhere."""
    d = Path(os.environ.get("BOSWELL_SERVER_DATA", config.DATA)) / "connector"
    d.mkdir(parents=True, exist_ok=True)
    d.chmod(0o700)
    return d


def backups_root() -> Path:
    return Path(os.environ.get("BOSWELL_SERVER_DATA", config.DATA)) / "backups"


def local_zone() -> ZoneInfo:
    """This computer's time zone (America/New_York here): BOSWELL_TZ or TZ if set, else the system's."""
    for name in (os.environ.get("BOSWELL_TZ"), os.environ.get("TZ", "").lstrip(":")):
        if name:
            try:
                return ZoneInfo(name)
            except Exception:
                pass
    try:
        link = os.readlink("/etc/localtime")
        if "zoneinfo/" in link:
            return ZoneInfo(link.split("zoneinfo/", 1)[1])
    except OSError:
        pass
    try:
        return ZoneInfo(Path("/etc/timezone").read_text().strip())
    except Exception:
        return ZoneInfo("UTC")
