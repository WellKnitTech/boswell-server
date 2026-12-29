def test_model_override_round_trips_privately_and_can_be_cleared(tmp_path, monkeypatch):
    from boswell_server import config, settings

    monkeypatch.setattr(config, "DATA", tmp_path)
    path = tmp_path / "webui-settings.json"

    assert settings.model_override() is None
    settings.save_model_override("example-model:latest")
    assert settings.model_override() == "example-model:latest"
    assert path.stat().st_mode & 0o077 == 0

    settings.clear_model_override()
    assert settings.model_override() is None
    assert not path.exists()
