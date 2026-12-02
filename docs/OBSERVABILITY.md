# Observability

## Implemented signals

The FastAPI service emits JSON logs by default, carries a sanitized request ID from HTTP/WebSocket connections, and redacts common secret-like fields. HTTP middleware records request count, latency, exceptions, and response status. WebSocket instrumentation records accepted/rejected connections, active connections, command outcomes and latency. Training commands record update count, duration, and latest Listener/Rival accuracy and lexicon consistency.

`/metrics` exposes Prometheus text format. `/health/live` is a process liveness probe, `/health/ready` checks the frontend bundle, required model dependencies, and logging setup, and `/health/dependencies` provides a dependency snapshot. The readiness probe is dependency-based because model instances are created per WebSocket session.

OpenTelemetry spans are optional and enabled with `OTEL_ENABLED=true`; set `OTEL_EXPORTER_OTLP_ENDPOINT` and install the `otel` extra to export spans. Without the SDK/exporter, tracing remains a no-op and startup logs a warning if enabled.

## Local monitoring stack

```powershell
docker compose -f docker-compose.yml -f docker-compose.monitoring.yml --profile monitoring up --build
```

Set `GRAFANA_ADMIN_PASSWORD` in the untracked `.env` file before starting the monitoring profile. Prometheus scrapes the actual Babel endpoint; the provisioned Grafana dashboard queries the exposed metric names. The stack is intended for local evaluation and is not a hardened public deployment.

## Initial alert thresholds

The bundled Prometheus rules alert when the target is unavailable for one minute, when the five-minute HTTP 5xx ratio exceeds 5% with at least 20 requests, or when five-minute p95 HTTP latency exceeds 1 second. These are starting thresholds, not validated SLOs; tune them with observed traffic and user impact. No database metrics are defined because the application has no database.

## Proposed reliability objectives

Use these as initial service objectives once a deployment supplies durable monitoring: 99.5% monthly availability by `/health/ready`; under 1% HTTP 5xx responses over 30 days; p95 latency below 1 second for ordinary HTTP routes; and recovery within 30 minutes from a failed app instance. Track data recovery separately: back up run artifacts daily (24-hour RPO) and verify a restore at least quarterly. These targets have not been measured in a hosted environment and are not yet SLO commitments.

## Limits

Metrics are process-local and reset when the process restarts. Run logs are local JSONL files. There is no collector, hosted error-tracking account, long-term metrics store, or distributed deployment configured. Do not treat these endpoints as substitutes for secured network access and durable monitoring in production.

The WebSocket limiter and active-session cap are process-local. Training operations run in worker threads; an asyncio timeout stops waiting for the result but cannot forcibly stop an already running PyTorch call. Dataset downloads have bounded connection timeouts but no checksum verification, retry/backoff, or circuit breaker yet. There are no database transactions or business operations with durable side effects requiring idempotency; repeated `skip`/`whisper` commands intentionally perform additional training.
