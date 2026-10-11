"""boswell-server connector [serve | status | passphrase | rotate-passphrase | token | revoke | audit | reindex |
                            install-service | uninstall-service]

(also `boswell-connector …`)"""
import argparse
import json
import sys

from . import MCP_PATH, PORT, PUBLIC_URL, home

ACTIONS = ["serve", "status", "passphrase", "rotate-passphrase", "token", "revoke", "audit", "reindex",
           "install-service", "uninstall-service"]


def serve():
    import logging
    import uvicorn
    from . import app
    from ..local import running
    if running(PORT):
        sys.exit(f"Port {PORT} is already in use (the connector service? `systemctl --user status boswell-connector`).")
    gate = app.create_app()
    app.library.watch()
    print(f"Boswell connector on http://127.0.0.1:{PORT}{MCP_PATH}, public as {PUBLIC_URL}{MCP_PATH} once Funnel passes it on", flush=True)
    # Paths only, never query strings (an approval's request id) or bodies, in the journal.
    logging.getLogger("uvicorn.access").disabled = True
    uvicorn.Server(uvicorn.Config(gate, host="127.0.0.1", port=PORT, proxy_headers=False, server_header=False,
                                  log_level="info", access_log=False, limit_concurrency=64, timeout_keep_alive=15)).run()


def audit(n: int):
    from .app import audit_path
    p = audit_path()
    if not p.exists():
        print("(nothing yet)")
        return
    lines = p.read_text().splitlines()[-n:]
    for line in lines:
        try:
            e = json.loads(line)
        except Exception:
            continue
        at = e.pop("at", "")[:19].replace("T", " ")
        if "tool" in e:
            args = {k: v for k, v in (e.get("args") or {}).items() if v not in (None, "")}
            what = f"{e['tool']}({', '.join(f'{k}={v!r}' for k, v in args.items())})"
            res = f"error: {e['error']}" if e.get("error") else f"{e.get('bytes', 0):,} bytes"
            print(f"{at}  {e.get('ip', '?'):<15} {str(e.get('client', '?'))[:14]:<14} {what}  -> {res}, {e.get('ms', 0)} ms")
        else:
            event = e.pop("event", "?")
            print(f"{at}  {e.pop('ip', '-'):<15} {event} {json.dumps(e) if e else ''}")


def status():
    from .. import service
    from . import oauth, queries
    print(f"Connector: {PUBLIC_URL}{MCP_PATH} (public only while Funnel passes it on), listening on 127.0.0.1:{PORT}")
    print(f"Service: {service.state(service.CONNECTOR)}")
    p = home() / "index.db"
    if p.exists():
        db = queries.connect(p)
        m = queries.meta(db)
        db.close()
        print(f"Index: {m.get('backup')}: {m.get('conversations')} conversations, {m.get('lines')} lines, "
              f"{m.get('named_people')} named people; built in {m.get('seconds')} s")
    else:
        print("Index: not built yet")
    s = oauth.status()
    print(f"OAuth: {s['clients']} registered clients, {s['access_tokens']} live access tokens, {s['refresh_tokens']} refresh tokens, "
          f"{s['wrong_passphrases_last_hour']} wrong passphrases in the last hour")


def run(action: str | None, n: int = 40):
    action = action or "status"
    if action == "serve":
        serve()
    elif action == "status":
        status()
    elif action == "passphrase":
        from . import oauth
        print(oauth.load_secrets()["passphrase"])
    elif action == "rotate-passphrase":
        from . import oauth
        print(oauth.rotate_passphrase())
        print("(new passphrase; the old one no longer works, and lockouts are cleared)", file=sys.stderr)
    elif action == "token":
        from . import oauth
        print(oauth.load_secrets()["bearer"])
        print(f"(a static token: send it as `Authorization: Bearer …` to {PUBLIC_URL}{MCP_PATH})", file=sys.stderr)
    elif action == "revoke":
        from . import oauth
        k = oauth.revoke_all()
        oauth.rotate_bearer()
        print(f"Revoked {k} OAuth tokens and replaced the static token (`boswell-server connector token` shows the new one). "
              "Clients must be approved again with the passphrase.")
    elif action == "audit":
        audit(n)
    elif action == "reindex":
        from .app import Library
        lib = Library()
        if not lib.refresh(wait=True):
            print(lib.error or f"the index is already from the newest backup ({lib.built_from()})")
        else:
            print(json.dumps(lib.last, indent=1) if lib.last else lib.error)
    elif action == "install-service":
        from .. import service
        service.install(name=service.CONNECTOR, connector=True)
    elif action == "uninstall-service":
        from .. import service
        service.uninstall(service.CONNECTOR)
    else:
        sys.exit(f"unknown: {action}; one of {', '.join(ACTIONS)}")


def main():
    ap = argparse.ArgumentParser(prog="boswell-connector", description="Boswell's read-only MCP connector")
    ap.add_argument("action", nargs="?", default="status", choices=ACTIONS)
    ap.add_argument("-n", type=int, default=40, help="audit: how many lines")
    a = ap.parse_args()
    run(a.action, a.n)


if __name__ == "__main__":
    sys.exit(main())
