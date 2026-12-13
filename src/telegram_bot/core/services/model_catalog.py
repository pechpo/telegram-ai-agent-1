"""Read the operator's OpenAI-compatible model catalog for the Codex picker."""

import asyncio
import json
import logging
import os
import time
import tomllib
from dataclasses import dataclass
from typing import Literal
from urllib.parse import urlsplit

import aiohttp

from telegram_bot.core.services.providers import codex_home_path
from telegram_bot.core.services.topic_config import _normalize_model

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class ModelList:
    ids: tuple[str, ...]
    source: Literal["presets", "gateway", "unavailable"]


def _table(value: object) -> dict[str, object]:
    if not isinstance(value, dict):
        raise ValueError("Invalid Codex table")
    return value


def _gateway() -> tuple[str, str]:
    """Only use the bot user's active provider. Never load project or chat credentials."""
    home = codex_home_path()
    with (home / "config.toml").open("rb") as stream:
        config = tomllib.load(stream)
    profile = {}
    if "profile" in config:
        profile = _table(_table(config.get("profiles")).get(config["profile"]))
    name = profile.get("model_provider", config.get("model_provider", "openai"))
    if not isinstance(name, str):
        raise ValueError("Invalid provider")
    providers = _table(config.get("model_providers", {}))
    provider = _table(providers.get(name, {}))
    base = provider.get("base_url")
    if name == "openai" and not base:
        base = profile.get("openai_base_url", config.get("openai_base_url"))
    if not isinstance(base, str) or not base.strip():
        raise ValueError("No gateway configured")

    key = provider.get("experimental_bearer_token", "")
    env_name = provider.get("env_key")
    if env_name is not None:
        if not isinstance(env_name, str) or env_name.upper() in {
            "TELEGRAM_BOT_TOKEN",
            "DEEPGRAM_API_KEY",
        }:
            raise ValueError("Invalid provider credential")
        key = os.getenv(env_name)
    elif not key and (name == "openai" or provider.get("requires_openai_auth") is True):
        auth = _table(json.loads((home / "auth.json").read_text(encoding="utf-8")))
        key = auth.get("OPENAI_API_KEY")
    if not isinstance(key, str):
        raise ValueError("Missing provider API key")
    return base.strip().rstrip("/"), key


class ModelCatalog:
    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._expires = 0.0
        self._result = ModelList((), "unavailable")

    async def choices(self, engine: str, *, refresh: bool = False) -> ModelList:
        if engine == "claude":
            return ModelList(("sonnet", "opus", "haiku"), "presets")
        async with self._lock:
            # Every /model fetches afresh. Only button clicks reuse the last list.
            if not refresh and time.monotonic() < self._expires:
                return self._result
            try:
                ids = await self._fetch()
            except (aiohttp.ClientError, OSError, ValueError, TypeError, RecursionError) as exc:
                logger.warning("Model catalog unavailable (%s)", type(exc).__name__)
                self._result = ModelList((), "unavailable")
                self._expires = 0.0
            else:
                self._result = ModelList(ids, "gateway")
                self._expires = time.monotonic() + 300
            return self._result

    async def _fetch(self) -> tuple[str, ...]:
        base, key = await asyncio.to_thread(_gateway)
        url = urlsplit(base)
        if (
            url.scheme not in {"https", "http"}
            or not url.hostname
            or url.username is not None
            or url.query
            or url.fragment
        ):
            raise ValueError("Invalid catalog base URL")
        endpoint = base + ("/models" if url.path else "/v1/models")
        headers = {"Authorization": f"Bearer {key}"} if key else {}
        body = bytearray()
        async with (
            aiohttp.ClientSession(timeout=aiohttp.ClientTimeout(total=4)) as client,
            client.get(endpoint, headers=headers, allow_redirects=False) as response,
        ):
            if response.status != 200:
                raise ValueError(f"Catalog HTTP {response.status}")
            async for chunk in response.content.iter_chunked(65536):
                body.extend(chunk)
                if len(body) > 2_000_000:
                    raise ValueError("Catalog too large")
        payload = json.loads(body)
        rows = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(rows, list):
            raise ValueError("Invalid model list")
        ids = dict.fromkeys(
            model
            for row in rows
            if isinstance(row, dict)
            and (model := _normalize_model(row.get("id")))
            and model.lower() != "default"
        )
        if not ids:
            raise ValueError("Empty model list")
        return tuple(ids)
