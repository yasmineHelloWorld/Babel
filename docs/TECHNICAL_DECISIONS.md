# Technical Decisions (ADR Log)

## ADR-001: Preserve Dual-Surface Monorepo Without Microservices Split
- **Context:** Repository contains both the research CLI/package (`src/babel/`) and the real-time web backend (`backend/`) + HTML5 frontend (`frontend/`).
- **Decision:** Keep both in a single well-structured monorepo; do not split into microservices and do not rewrite working `src/babel/` research modules.
- **Rationale:** Matches strict engineering rule #3 and #4, keeps local execution zero-friction, and allows shared test/CI/DX standards across both surfaces.

## ADR-002: Zero-Build Single-File Pixel-Art Frontend Preserved
- **Context:** `frontend/babel-whispering-dart.html` renders all pixel art via Canvas 2D + Web Audio + vanilla JS adapter.
- **Decision:** Keep the zero-build single HTML file intact; fix only functional bugs in the adapter (`judge` blocked by `busy/dart` while Evolve is active, `wss://` protocol detection, stale timeout guard) and add a server config handshake/parity check without altering visuals or layout.
- **Rationale:** Preserves visual fidelity and offline simulation fallback.

## ADR-003: Per-Trainer `threading.Lock` + Explicit Lifecycle Close
- **Context:** FastAPI runs async WS handlers and delegates PyTorch training to `run_in_executor` thread pools.
- **Decision:** Guard all stateful `BabelTrainer` mutations (`train_step`, `skip`, `sample_round`, `start_judge`, `answer_judge`, `judge_next_round`, `reset`, `close`) with a per-instance `threading.Lock`, make file logging lazy/explicitly closed on WS disconnect & FastAPI lifespan shutdown, and replace deprecated `asyncio.get_event_loop()` with `asyncio.get_running_loop()`.
- **Rationale:** Prevents ATen/C++ multithreaded race conditions and eliminates file descriptor leaks.

## ADR-004: Pydantic Settings + Strict WebSocket Schema Validation
- **Context:** Raw `json.loads` and unvalidated `skip.n` / `judge_answer.index` / `reset.seed` caused crashes and potential CPU DoS.
- **Decision:** Centralize runtime settings (`backend/config.py`) backed by environment variables (`BABEL_*`) and validate every incoming WebSocket command through discriminated Pydantic v2 models with bounded ranges (`1 <= n <= 500`, `0 <= index <= 3`, payload byte cap, sliding-window rate limit).
- **Rationale:** Prevents unhandled exceptions, prevents DoS, and follows OWASP API Security Top 10 recommendations.

## ADR-005: Lightweight Standards-Compliant Observability (Structured JSON + Prometheus Format + OpenTelemetry API)
- **Context:** `opentelemetry-api` and FastAPI/Starlette are already installed; installing heavy external collectors or SaaS agents adds unnecessary dependencies and breaks offline environments.
- **Decision:** Implement:
  1. Structured JSON logging with `contextvars` correlation IDs and sensitive-field redaction.
  2. Real in-process Prometheus exposition (`/metrics` in standard `text/plain; version=0.0.4`) directly backed by atomic/thread-safe counters, gauges, and latency histograms observing real HTTP requests, WS connections/commands, training steps, and model accuracies.
  3. Optional OpenTelemetry tracing (`opentelemetry-api` with an OTLP exporter) creating spans around WebSocket commands when an SDK/exporter is installed.
  4. Kubernetes-style `/health/live`, `/health/ready`, and `/health` probes.
  5. Real Prometheus alert rules and Grafana dashboard JSON matching exact metric names exposed by `/metrics`.
- **Rationale:** Every exposed metric and trace comes from live instrumentation with zero fake placeholders and minimal dependency footprint.

## ADR-006: Testing Pyramid Strategy Using Native Stack
- **Context:** `pytest` + `anyio` + FastAPI/Starlette `TestClient` already exist in the environment.
- **Decision:** Use `pytest` and Starlette `TestClient` (including `websocket_connect`) for unit and backend integration/security coverage, with Ruff and Bandit in CI. Browser E2E and load tests are documented as gaps until a browser/deployment environment is selected. CI runs the complete pytest suite, including slow convergence tests.
- **Rationale:** Validate real HTTP/WebSocket/trainer behavior in process without claiming browser or load coverage that is not present.

## ADR-007: Non-root backend container
- **Context:** Target deployment requires consistent container builds, though Docker Engine is not installed on the current Windows host (`docker` binary missing).
- **Decision:** Build a non-root backend image with Compose persistence and an optional Prometheus/Grafana profile. CI performs an actual Docker image build. Local Docker validation is reported only if the engine is unavailable.
- **Rationale:** Keep the backend reproducible and expose real metrics without coupling the research package to the service image.

## ADR-008: Keep deployment publishing separate from deployment execution
- **Context:** The repository has no selected hosting platform, production URL, cluster configuration, or deployment credentials.
- **Decision:** CI builds the backend container on each change and publishes a versioned GitHub Container Registry image for version tags. Do not add a production deploy command until the target platform and its health-check/rollback contract are known. Document protected GitHub Environments for eventual staging and production jobs.
- **Rationale:** Image publication is concrete and can be verified here. A deploy workflow with invented commands would report success without delivering the application.

## ADR-009: Add local Prometheus/Grafana and measured backend latency baseline
- **Context:** The backend exports process-local Prometheus metrics and has no database or production collector configured.
- **Decision:** Provide an optional local Compose monitoring profile whose dashboards and alerts query those live metrics. Add a repeatable benchmark for the trainer's `train_step()` and `sample_round()` methods. Label initial thresholds and measurements as baselines that require environment-specific validation.
- **Rationale:** This connects existing instrumentation to useful local views without suggesting a hosted or durable observability service already exists.

## ADR-010: Slow Rival default based on the existing acceptance criterion
- **Context:** With `rival_lr_mult=0.2`, the 2,000-step acceptance test measured Listener and Rival accuracy both at 0.999, failing the documented >10 percentage point gap. A measured run with `rival_lr_mult=0.001` produced Listener 0.999 and Rival 0.661 (gap 0.338).
- **Decision:** Set the default Rival learning-rate multiplier to `0.001`, while retaining the CLI/config override for experiments.
- **Rationale:** The default now satisfies the repository's stated role for the Rival and its existing acceptance criterion. The multiplier remains explicit and configurable so experiments can compare learning rates.
