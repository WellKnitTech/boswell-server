import pytest
from fastapi.testclient import TestClient


@pytest.fixture
def admin_client(tmp_path, monkeypatch):
    from boswell_server import api, config, llm

    monkeypatch.setattr(config, "DATA", tmp_path)
    monkeypatch.delenv("BOSWELL_LLM_MODEL", raising=False)
    monkeypatch.setattr(llm, "MODEL", llm.DEFAULT_MODEL)
    monkeypatch.setattr(llm, "installed_models", lambda: ["example-model:latest"])

    async def fake_llm_status():
        return {"available": True, "model": llm.MODEL, "loaded": False, "reason": "not loaded"}

    monkeypatch.setattr(llm, "llm_status", fake_llm_status)
    monkeypatch.setenv("BOSWELL_ADMIN_TAILSCALE_USERS", "operator@example.test")
    monkeypatch.setenv("BOSWELL_TRUSTED_PROXY_IPS", "192.0.2.10")
    monkeypatch.setenv("BOSWELL_ADMIN_LAN_CIDRS", "198.51.100.17/32")
    local = TestClient(api.app, base_url="http://127.0.0.1:8765", client=("127.0.0.1", 50000))
    remote = TestClient(api.app, base_url="https://server.example.test", client=("198.51.100.25", 50001))
    tailnet = TestClient(api.app, base_url="https://server.example.test", client=("127.0.0.1", 50002))
    lan = TestClient(api.app, base_url="https://server.example.test", client=("192.0.2.10", 50003))
    lan_headers = {"X-Forwarded-For": "198.51.100.17", "X-Forwarded-Proto": "https"}
    return llm, local, remote, tailnet, lan, lan_headers, tmp_path


def test_local_model_setting_is_saved_and_unauthorized_remote_access_is_denied(admin_client):
    llm, local, remote, tailnet, lan, lan_headers, tmp_path = admin_client

    changed = local.put("/admin/api/settings", json={"llm_model": "example-model:latest"})
    assert changed.status_code == 200, changed.text
    assert changed.json()["llm_model"] == "example-model:latest"
    assert llm.MODEL == "example-model:latest"
    assert (tmp_path / "webui-settings.json").exists()
    assert remote.get("/admin/api/settings").status_code == 403
    assert tailnet.get("/admin/api/settings", headers={"Tailscale-User-Login": "operator@example.test"}).status_code == 200
    assert tailnet.get("/admin/api/settings", headers={"Tailscale-User-Login": "blocked@example.test"}).status_code == 403
    assert lan.get("/admin/api/settings", headers=lan_headers).status_code == 200


def test_status_api_is_guarded_and_contains_llm_status(admin_client):
    llm, local, remote, tailnet, *_ = admin_client
    response = local.get("/admin/api/status")
    assert response.status_code == 200
    assert response.headers["cache-control"] == "no-store"
    assert response.json()["llm"]["model"] == llm.MODEL
    assert remote.get("/admin/api/status").status_code == 403
    assert tailnet.get("/admin/api/status", headers={"Tailscale-User-Login": "operator@example.test"}).status_code == 200


def test_uninstalled_model_is_rejected_without_changing_the_active_model(admin_client):
    llm, local, *_ = admin_client
    response = local.put("/admin/api/settings", json={"llm_model": "not-installed"})
    assert response.status_code == 400
    assert llm.MODEL == llm.DEFAULT_MODEL


def test_environment_model_is_read_only(admin_client, monkeypatch):
    _, local, _, _, _, _, tmp_path = admin_client
    monkeypatch.setenv("BOSWELL_LLM_MODEL", "environment-model:latest")
    response = local.put("/admin/api/settings", json={"llm_model": "example-model:latest"})
    assert response.status_code == 409
    assert not (tmp_path / "webui-settings.json").exists()


def test_null_clears_dashboard_override(admin_client):
    llm, local, _, _, _, _, tmp_path = admin_client
    assert local.put("/admin/api/settings", json={"llm_model": "example-model:latest"}).status_code == 200
    reset = local.put("/admin/api/settings", json={"llm_model": None})
    assert reset.status_code == 200
    assert reset.json() == {"llm_model": llm.DEFAULT_MODEL, "source": "default"}
    assert not (tmp_path / "webui-settings.json").exists()


def test_cross_origin_model_change_is_rejected(admin_client):
    _, local, *_ = admin_client
    response = local.put(
        "/admin/api/settings",
        json={"llm_model": "example-model:latest"},
        headers={"Origin": "https://attacker.example.test"},
    )
    assert response.status_code == 403


def test_remote_model_change_requires_https_same_origin(admin_client):
    _, _, _, tailnet, *_ = admin_client
    allowed = {"Tailscale-User-Login": "operator@example.test"}
    payload = {"llm_model": "example-model:latest"}
    assert tailnet.put("/admin/api/settings", json=payload, headers=allowed).status_code == 403
    allowed["Origin"] = "https://server.example.test"
    assert tailnet.put("/admin/api/settings", json=payload, headers=allowed).status_code == 200


def test_admin_page_is_available_locally_and_to_allowed_tailnet_user(admin_client):
    _, local, remote, tailnet, *_ = admin_client

    page = local.get("/admin")
    assert page.status_code == 200
    assert page.headers["content-type"].startswith("text/html")
    assert b"Boswell Server" in page.content
    assert remote.get("/admin").status_code == 403
    assert tailnet.get("/admin", headers={"Tailscale-User-Login": "operator@example.test"}).status_code == 200


def test_admin_page_contains_same_origin_status_and_model_controls(admin_client):
    _, client, *_ = admin_client
    page = client.get("/admin").text
    assert 'id="home-ai-model"' in page
    assert 'id="recent-jobs"' in page
    assert 'id="event-log"' in page
    assert "/admin/api/status" in page
    assert "/admin/api/settings" in page
    assert "setInterval(refresh, 5000)" in page
    assert "modelDirty" in page
    assert "innerHTML" not in page


def test_admin_allows_tailnet_identity_through_server_uvicorn_config(admin_client):
    from boswell_server import api

    config = api.uvicorn_config(api.app, host="127.0.0.1", port=0, log_level="critical")
    config.load()
    client = TestClient(config.loaded_app, base_url="https://server.example.test", client=("127.0.0.1", 50004))
    headers = {
        "Tailscale-User-Login": "operator@example.test",
        "X-Forwarded-For": "100.64.0.25",
        "X-Forwarded-Proto": "https",
    }
    assert client.get("/admin/api/status", headers=headers).status_code == 200


def test_admin_allows_lan_proxy_through_server_uvicorn_config(admin_client, monkeypatch):
    from boswell_server import api

    monkeypatch.setenv("BOSWELL_TRUSTED_PROXY_IPS", "127.0.0.1")
    config = api.uvicorn_config(api.app, host="127.0.0.1", port=0, log_level="critical")
    config.load()
    client = TestClient(config.loaded_app, base_url="https://server.example.test", client=("127.0.0.1", 50005))
    headers = {"X-Forwarded-For": "198.51.100.17", "X-Forwarded-Proto": "https"}
    assert client.get("/admin/api/status", headers=headers).status_code == 200


def test_readme_documents_console_access_modes_and_model_precedence():
    from pathlib import Path

    text = (Path(__file__).parents[1] / "README.md").read_text(encoding="utf-8")
    assert "http://127.0.0.1:8765/admin" in text
    assert "BOSWELL_ADMIN_TAILSCALE_USERS" in text
    assert "BOSWELL_ADMIN_LAN_CIDRS" in text
    assert "HTTPS reverse proxy" in text
    assert "strips all incoming `Tailscale-User-*` headers" in text
    assert "Tailscale Funnel" in text
    assert "BOSWELL_LLM_MODEL" in text
    assert "does not download" in text
