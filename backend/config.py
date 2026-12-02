"""Runtime configuration for the Babel web backend.

All values are environment driven so the same artifact can run in development,
staging, and production. See ``.env.example`` for the supported variables.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

VALID_ENVIRONMENTS = {"development", "staging", "production", "test"}


def _env_str(name: str, default: str) -> str:
    value = os.getenv(name)
    return default if value is None or not value.strip() else value.strip()


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError(f"{name} must be an integer, got {raw!r}") from exc


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    normalized = raw.strip().lower()
    if normalized in {"1", "true", "yes", "on"}:
        return True
    if normalized in {"0", "false", "no", "off"}:
        return False
    raise ValueError(f"{name} must be a boolean, got {raw!r}")


def _env_list(name: str, default: tuple[str, ...] = ()) -> tuple[str, ...]:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    return tuple(item.strip() for item in raw.split(",") if item.strip())


@dataclass(frozen=True)
class Settings:
    """Validated, immutable runtime settings."""

    environment: str = "development"
    app_version: str = "1.1.0"
    host: str = "127.0.0.1"
    port: int = 8000
    seed: int = 42
    log_level: str = "INFO"
    json_logs: bool = True
    log_dir: Path = field(default_factory=lambda: Path("runs"))
    allowed_origins: tuple[str, ...] = ()
    max_ws_connections: int = 32
    max_ws_message_bytes: int = 16_384
    ws_rate_limit_messages: int = 60
    ws_rate_limit_window_seconds: float = 10.0
    max_skip_steps: int = 500
    operation_timeout_seconds: float = 30.0
    request_timeout_seconds: float = 30.0
    readiness_require_models: bool = True
    otel_enabled: bool = False
    otel_service_name: str = "babel-backend"
    otel_exporter_endpoint: str = ""

    @classmethod
    def from_env(cls) -> Settings:
        settings = cls(
            environment=_env_str("BABEL_ENV", "development").lower(),
            app_version=_env_str("BABEL_APP_VERSION", "1.1.0"),
            host=_env_str("BABEL_HOST", "127.0.0.1"),
            port=_env_int("BABEL_PORT", 8000),
            seed=_env_int("BABEL_SEED", 42),
            log_level=_env_str("BABEL_LOG_LEVEL", "INFO").upper(),
            json_logs=_env_bool("BABEL_JSON_LOGS", True),
            log_dir=Path(_env_str("BABEL_LOG_DIR", "runs")),
            allowed_origins=_env_list("BABEL_ALLOWED_ORIGINS"),
            max_ws_connections=_env_int("BABEL_MAX_WS_CONNECTIONS", 32),
            max_ws_message_bytes=_env_int("BABEL_MAX_WS_MESSAGE_BYTES", 16_384),
            ws_rate_limit_messages=_env_int("BABEL_WS_RATE_LIMIT_MESSAGES", 60),
            ws_rate_limit_window_seconds=float(
                _env_str("BABEL_WS_RATE_LIMIT_WINDOW_SECONDS", "10")
            ),
            max_skip_steps=_env_int("BABEL_MAX_SKIP_STEPS", 500),
            operation_timeout_seconds=float(_env_str("BABEL_OPERATION_TIMEOUT_SECONDS", "30")),
            request_timeout_seconds=float(_env_str("BABEL_REQUEST_TIMEOUT_SECONDS", "30")),
            readiness_require_models=_env_bool("BABEL_READINESS_REQUIRE_MODELS", True),
            otel_enabled=_env_bool("OTEL_ENABLED", False),
            otel_service_name=_env_str("OTEL_SERVICE_NAME", "babel-backend"),
            otel_exporter_endpoint=_env_str("OTEL_EXPORTER_OTLP_ENDPOINT", ""),
        )
        settings.validate()
        return settings

    def validate(self) -> None:
        if self.environment not in VALID_ENVIRONMENTS:
            raise ValueError(
                f"BABEL_ENV must be one of {sorted(VALID_ENVIRONMENTS)}, got {self.environment!r}"
            )
        if not 1 <= self.port <= 65_535:
            raise ValueError("BABEL_PORT must be in 1..65535")
        if self.max_ws_connections < 1:
            raise ValueError("BABEL_MAX_WS_CONNECTIONS must be >= 1")
        if not 128 <= self.max_ws_message_bytes <= 1_048_576:
            raise ValueError("BABEL_MAX_WS_MESSAGE_BYTES must be in 128..1048576")
        if self.ws_rate_limit_messages < 1:
            raise ValueError("BABEL_WS_RATE_LIMIT_MESSAGES must be >= 1")
        if self.ws_rate_limit_window_seconds <= 0:
            raise ValueError("BABEL_WS_RATE_LIMIT_WINDOW_SECONDS must be > 0")
        if not 1 <= self.max_skip_steps <= 100_000:
            raise ValueError("BABEL_MAX_SKIP_STEPS must be in 1..100000")
        if self.operation_timeout_seconds <= 0 or self.request_timeout_seconds <= 0:
            raise ValueError("timeouts must be > 0")
        if self.log_level not in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}:
            raise ValueError("BABEL_LOG_LEVEL must be a standard Python log level")

    @property
    def is_production(self) -> bool:
        return self.environment == "production"


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()


def reset_settings_cache() -> None:
    """Clear the process cache (used by tests and embedding applications)."""
    get_settings.cache_clear()
