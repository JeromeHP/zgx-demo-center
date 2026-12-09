"""Fraud Sentinel settings — pydantic v2, mirroring Grant Machine conventions.

Load order: config/default.yaml -> config/local.yaml (gitignored, machine overrides)
-> GM_<SECTION>__<KEY> environment variables. extra="forbid" so unknown keys fail loudly.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field, ValidationError

REPO_ROOT = Path(__file__).resolve().parents[1]


class SettingsError(Exception):
    pass


def _deep_merge(base: dict, override: dict) -> dict:
    result = dict(base)
    for key, value in override.items():
        if (
            key in result
            and isinstance(result[key], dict)
            and isinstance(value, dict)
        ):
            result[key] = _deep_merge(result[key], value)
        else:
            result[key] = value
    return result


def _load_yaml(path: Path) -> dict:
    if not path.exists():
        return {}
    with path.open("r", encoding="utf-8") as fh:
        data = yaml.safe_load(fh) or {}
    if not isinstance(data, dict):
        raise SettingsError(f"{path} must contain a YAML mapping at top level")
    return data


class LLMModel(BaseModel):
    base_url: str = "http://127.0.0.1:11434/v1"
    model: str = "qwen3.6:35b"
    thinking_control: str = "reasoning_effort"  # "chat_template" | "reasoning_effort"
    context_tokens: int = 65536
    temperature: float = 0.2
    max_tokens: int = 4096


class Server(BaseModel):
    host: str = "0.0.0.0"
    port: int = 8091


class Demo(BaseModel):
    device_label: str = "this AI Station"
    human_baseline_minutes: int | None = None
    cloud_pricing: str | None = None


class Egress(BaseModel):
    searxng_url: str | None = None
    max_requests_per_run: int = 50


class ModelServer(BaseModel):
    llama_server_bin: str | None = None
    model_path: str | None = None


class Settings(BaseModel):
    llm: LLMModel = Field(default_factory=LLMModel)
    server: Server = Field(default_factory=Server)
    demo: Demo = Field(default_factory=Demo)
    egress: Egress = Field(default_factory=Egress)
    model_server: ModelServer = Field(default_factory=ModelServer)

    model_config = {"extra": "forbid"}

    @classmethod
    def load(cls, repo_root: Path = REPO_ROOT) -> "Settings":
        merged: dict[str, Any] = {}
        merged = _deep_merge(merged, _load_yaml(repo_root / "config" / "default.yaml"))
        merged = _deep_merge(merged, _load_yaml(repo_root / "config" / "local.yaml"))

        # GM_<SECTION>__<KEY> env overrides, parsed as YAML scalars.
        for env_key, raw in os.environ.items():
            if not env_key.startswith("GM_"):
                continue
            remainder = env_key[len("GM_") :]
            if "__" not in remainder:
                continue
            section, _, key = remainder.partition("__")
            section = section.lower()
            key = key.lower()
            try:
                value: Any = yaml.safe_load(raw)
            except Exception:
                value = raw
            merged.setdefault(section, {})[key] = value

        try:
            return cls(**merged)
        except ValidationError as exc:
            raise SettingsError(str(exc)) from exc

    def resolve_path(self, path: str | Path) -> Path:
        p = Path(path)
        if p.is_absolute():
            return p
        return (REPO_ROOT / p).resolve()
