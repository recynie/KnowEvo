from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from ..toml_compat import load


def _parse_bool(value: str) -> bool:
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"Unsupported boolean value: {value!r}")


def _default_config_path() -> Path:
    override_path = os.getenv("KNOWEVO_CONFIG_PATH")
    if override_path:
        return Path(override_path).expanduser()
    return Path(__file__).parents[1] / "config" / "config.toml"


def _load_file(config_path: str | Path) -> dict[str, Any]:
    resolved_path = Path(config_path).expanduser()
    with open(resolved_path, "rb") as handle:
        return load(handle)


def _apply_env_overrides(config: dict[str, Any]) -> dict[str, Any]:
    merged = dict(config)

    esmfold_config = dict(merged.get("esmfold", {}))
    rosetta_config = dict(merged.get("rosetta_calc", {}))
    saprot_config = dict(merged.get("saprot", {}))

    devices_raw = os.getenv("ESMFOLD_DEVICES")
    if devices_raw:
        devices = [device.strip() for device in devices_raw.split(",") if device.strip()]
        if devices:
            esmfold_config["devices"] = devices

    for env_key, config_key in (
        ("ROSETTA_CACHE_DIR", "cache_dir"),
        ("ROSETTA_MODEL_LOCAL_PATH", "model_local_path"),
    ):
        env_value = os.getenv(env_key)
        if env_value:
            rosetta_config[config_key] = env_value

    remove_cache_raw = os.getenv("ROSETTA_REMOVE_CACHE")
    if remove_cache_raw is not None:
        rosetta_config["remove_cache"] = _parse_bool(remove_cache_raw)

    saprot_url = os.getenv("SAPROT_SERVER_URL")
    if saprot_url:
        saprot_config["server_url"] = saprot_url

    saprot_timeout = os.getenv("SAPROT_TIMEOUT")
    if saprot_timeout:
        saprot_config["timeout"] = float(saprot_timeout)

    if esmfold_config:
        merged["esmfold"] = esmfold_config
    if rosetta_config:
        merged["rosetta_calc"] = rosetta_config
    if saprot_config:
        merged["saprot"] = saprot_config
    return merged


def _load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    source_path = config_path if config_path is not None else _default_config_path()
    return _apply_env_overrides(_load_file(source_path))


class Config:
    config = _load_config()

    def __init__(self, config_path: str):
        self.config = _load_config(config_path)

    def get_local(self, key, default=None):
        return self.config.get(key, default)

    @classmethod
    def __class_getitem__(cls, key):
        return cls.config[key]

    @classmethod
    def get(cls, key, default=None):
        return cls.config.get(key, default)

    @classmethod
    def set_config(cls, **kwargs):
        cls.config.update(kwargs)

    @classmethod
    def reload(cls, config_path: str | None = None):
        cls.config = _load_config(config_path)
