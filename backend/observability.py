"""Structured logging, Prometheus metrics, request correlation, and tracing."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
import uuid
from collections.abc import Awaitable, Callable, Mapping
from contextlib import contextmanager
from contextvars import ContextVar, Token
from typing import Any

from fastapi import Request
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, Counter, Gauge, Histogram, generate_latest

from .config import Settings, get_settings

_service = "babel-backend"
_logging_configured = False

HTTP_REQUESTS = Counter(
    "babel_http_requests_total",
    "HTTP requests processed by the backend.",
    ("method", "path", "status"),
)
HTTP_LATENCY = Histogram(
    "babel_http_request_duration_seconds",
    "HTTP request latency in seconds.",
    ("method", "path"),
    buckets=(0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
HTTP_EXCEPTIONS = Counter(
    "babel_http_exceptions_total",
    "Unhandled HTTP exceptions.",
    ("method", "path"),
)
WS_CONNECTIONS_ACTIVE = Gauge(
    "babel_ws_connections_active", "Currently connected WebSocket clients."
)
WS_CONNECTIONS_TOTAL = Counter(
    "babel_ws_connections_total", "Accepted WebSocket connections.", ("outcome",)
)
WS_COMMANDS = Counter(
    "babel_ws_commands_total",
    "WebSocket commands by command name and outcome.",
    ("command", "outcome"),
)
WS_COMMAND_LATENCY = Histogram(
    "babel_ws_command_duration_seconds",
    "WebSocket command handling latency in seconds.",
    ("command",),
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5, 5, 10),
)
TRAINING_STEPS = Counter("babel_training_steps_total", "Completed gradient updates.")
TRAINING_STEP_LATENCY = Histogram(
    "babel_training_step_duration_seconds",
    "Time spent in one training step.",
    buckets=(0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1, 2.5),
)
LISTENER_ACCURACY = Gauge("babel_listener_accuracy", "Latest listener accuracy.")
RIVAL_ACCURACY = Gauge("babel_rival_accuracy", "Latest rival accuracy.")
LEXICON_CONSISTENCY = Gauge("babel_lexicon_consistency", "Latest emergent lexicon consistency.")
ERRORS = Counter(
    "babel_errors_total", "Errors by component and error type.", ("component", "error")
)

_request_id: ContextVar[str] = ContextVar("babel_request_id", default="-")
_SENSITIVE_KEYS = re.compile(
    r"(password|passwd|secret|token|authorization|api[_-]?key|cookie)", re.IGNORECASE
)
_TEXT_SECRETS = re.compile(
    r"(?i)\b(password|passwd|secret|token|authorization|api[_-]?key|cookie)"
    r"(\s*[:=]\s*)((?:(?:bearer|basic)\s+)?[^\s,;\]}]+)"
)
_SAFE_REQUEST_ID = re.compile(r"[^A-Za-z0-9._:-]")


def get_request_id() -> str:
    return _request_id.get()


def new_request_id(value: str | None = None) -> str:
    candidate = value or uuid.uuid4().hex
    candidate = _SAFE_REQUEST_ID.sub("", candidate)[:128]
    return candidate or uuid.uuid4().hex


def set_request_id(value: str | None = None) -> str:
    request_id = new_request_id(value)
    _request_id.set(request_id)
    return request_id


def bind_request_id(value: str | None = None) -> tuple[str, Token]:
    """Set the request ID and return both the value and the reset token."""
    request_id = new_request_id(value)
    return request_id, _request_id.set(request_id)


def reset_request_id(token: Token) -> None:
    _request_id.reset(token)


def redact(value: Any) -> Any:
    """Recursively remove values whose keys look sensitive."""
    if isinstance(value, Mapping):
        return {
            key: "***REDACTED***" if _SENSITIVE_KEYS.search(str(key)) else redact(item)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [redact(item) for item in value]
    if isinstance(value, str):
        return _TEXT_SECRETS.sub(
            lambda match: f"{match.group(1)}{match.group(2)}***REDACTED***", value
        )
    return value


class JsonFormatter(logging.Formatter):
    """One JSON object per log record, including the correlation ID."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": self.formatTime(record, datefmt="%Y-%m-%dT%H:%M:%S%z"),
            "level": record.levelname,
            "logger": record.name,
            "message": redact(record.getMessage()),
            "request_id": get_request_id(),
            "service": _service,
        }
        for key in ("component", "command", "outcome", "path", "method", "duration_ms"):
            if hasattr(record, key):
                payload[key] = redact(getattr(record, key))
        if record.exc_info:
            payload["exception"] = redact(self.formatException(record.exc_info))
        return json.dumps(payload, ensure_ascii=False)


def configure_logging(settings: Settings | None = None) -> None:
    global _service, _logging_configured
    settings = settings or get_settings()
    _service = (
        settings.otel_service_name if "backend" in settings.otel_service_name else "babel-backend"
    )
    formatter: logging.Formatter
    if settings.json_logs:
        formatter = JsonFormatter()
    else:
        formatter = logging.Formatter(
            "%(asctime)s %(levelname)s [%(request_id)s] %(name)s: %(message)s"
        )
        formatter = _ContextFormatter(formatter)

    root = logging.getLogger()
    root.setLevel(settings.log_level)
    handler = next((item for item in root.handlers if getattr(item, "_babel_handler", False)), None)
    if handler is None:
        handler = logging.StreamHandler()
        handler.__dict__["_babel_handler"] = True
        root.addHandler(handler)
    handler.setFormatter(formatter)
    handler.setLevel(settings.log_level)
    _logging_configured = True


class _ContextFormatter(logging.Formatter):
    def __init__(self, base: logging.Formatter) -> None:
        super().__init__()
        self._base = base

    def format(self, record: logging.LogRecord) -> str:
        if not hasattr(record, "request_id"):
            record.request_id = get_request_id()
        return self._base.format(record)


def _request_path(request: Request) -> str:
    route = request.scope.get("route")
    return getattr(route, "path", "<unmatched>")


def _security_headers(request: Request, response) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    response.headers.setdefault("Permissions-Policy", "camera=(), microphone=(), geolocation=()")
    response.headers.setdefault(
        "Content-Security-Policy",
        "default-src 'self'; "
        "script-src 'self' 'unsafe-inline'; "
        "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
        "font-src 'self' https://fonts.gstatic.com; "
        "img-src 'self' data:; connect-src 'self' ws: wss:; "
        "frame-ancestors 'none'; base-uri 'self'; object-src 'none'",
    )
    forwarded = request.headers.get("x-forwarded-proto", request.url.scheme)
    if forwarded == "https":
        response.headers.setdefault(
            "Strict-Transport-Security", "max-age=31536000; includeSubDomains"
        )


async def http_observability_middleware(
    request: Request,
    call_next: Callable[[Request], Awaitable[Any]],
) -> Any:
    settings: Settings = getattr(request.app.state, "settings", get_settings())
    request_id = new_request_id(request.headers.get("x-request-id"))
    token = _request_id.set(request_id)
    start = time.perf_counter()
    path = "<matched>"
    response = None
    try:
        try:
            response = await asyncio.wait_for(
                call_next(request), timeout=settings.request_timeout_seconds
            )
        except asyncio.TimeoutError:
            HTTP_EXCEPTIONS.labels(method=request.method, path=path).inc()
            ERRORS.labels(component="http", error="timeout").inc()
            response = JSONResponse(
                {"detail": "request timed out", "request_id": request_id}, status_code=504
            )
        path = _request_path(request)
        response.headers["X-Request-ID"] = request_id
        _security_headers(request, response)
        return response
    except Exception as exc:
        path = _request_path(request)
        HTTP_EXCEPTIONS.labels(method=request.method, path=path).inc()
        ERRORS.labels(component="http", error=type(exc).__name__).inc()
        logging.getLogger("babel.http").exception(
            "Unhandled HTTP error", extra={"path": request.url.path, "method": request.method}
        )
        raise
    finally:
        elapsed = time.perf_counter() - start
        status = str(response.status_code) if response is not None else "500"
        HTTP_REQUESTS.labels(method=request.method, path=path, status=status).inc()
        HTTP_LATENCY.labels(method=request.method, path=path).observe(elapsed)
        _request_id.reset(token)


def metrics_payload() -> bytes:
    return generate_latest()


def metrics_content_type() -> str:
    return CONTENT_TYPE_LATEST


def record_training(stats, duration: float, steps: int = 1) -> None:
    TRAINING_STEPS.inc(max(1, steps))
    TRAINING_STEP_LATENCY.observe(duration)
    LISTENER_ACCURACY.set(stats.listener_acc)
    RIVAL_ACCURACY.set(stats.rival_acc)
    LEXICON_CONSISTENCY.set(stats.consistency)


def record_ws_command(command: str, outcome: str, duration: float) -> None:
    WS_COMMANDS.labels(command=command, outcome=outcome).inc()
    WS_COMMAND_LATENCY.labels(command=command).observe(duration)


@contextmanager
def tracer_span(name: str, attributes: Mapping[str, Any] | None = None):
    """Create a real OpenTelemetry span; it is a no-op until an SDK is configured."""
    try:
        from opentelemetry import trace

        tracer = trace.get_tracer("babel.backend")
        with tracer.start_as_current_span(name) as span:
            for key, value in (attributes or {}).items():
                span.set_attribute(key, value)
            yield span
    except Exception:
        yield None


def configure_tracing(settings: Settings):
    """Configure an OTLP exporter when enabled; return a provider for shutdown."""
    if not settings.otel_enabled:
        return None
    try:
        from opentelemetry import trace
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.resources import Resource
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
    except ImportError:
        logging.getLogger("babel.tracing").warning(
            "OTEL_ENABLED is set but OpenTelemetry SDK/exporter is not installed"
        )
        return None

    resource = Resource.create({"service.name": settings.otel_service_name})
    provider = TracerProvider(resource=resource)
    if settings.otel_exporter_endpoint:
        exporter = OTLPSpanExporter(endpoint=settings.otel_exporter_endpoint)
    else:
        exporter = OTLPSpanExporter()
    provider.add_span_processor(BatchSpanProcessor(exporter))
    trace.set_tracer_provider(provider)
    return provider


def shutdown_tracing(provider) -> None:
    if provider is not None:
        try:
            provider.shutdown()
        except Exception:
            logging.getLogger("babel.tracing").exception("Failed to shutdown tracer provider")
