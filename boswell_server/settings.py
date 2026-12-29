"""The single non-secret preference managed by the local web console."""
import json
import threading

from . import config

_lock = threading.Lock()


def _path():
    return config.DATA / "webui-settings.json"


def model_override() -> str | None:
    try:
        data = json.loads(_path().read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(data, dict):
        return None
    value = data.get("llm_model")
    return value if isinstance(value, str) and value.strip() else None


def save_model_override(model: str) -> None:
    if not isinstance(model, str) or not model or model != model.strip():
        raise ValueError("model must be a non-empty exact model name")
    path = _path()
    path.parent.mkdir(parents=True, exist_ok=True)
    with _lock:
        temp = path.with_name(path.name + ".tmp")
        temp.write_text(json.dumps({"llm_model": model}), encoding="utf-8")
        temp.chmod(0o600)
        temp.replace(path)


def clear_model_override() -> None:
    with _lock:
        _path().unlink(missing_ok=True)
