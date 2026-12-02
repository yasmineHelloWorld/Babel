# Engineering Audit

**Audit Date:** 2026-12-02  
**Audit status:** Initial findings below describe defects before the backend hardening changes in this working tree.  
**Scope:** Full repository (`backend/`, `frontend/`, `src/babel/`, `tests/`, `configs/`, `Makefile`, `pyproject.toml`).

---

## 1. Identified Defects, Risks, and Technical Debt

### 1.1 Critical Reliability & Concurrency Defects

| ID | Severity | Location | Finding | Impact |
|---|---|---|---|---|
| **REL-01** | **High** | `backend/trainer.py`, `backend/main.py` | **Data race in `BabelTrainer` during concurrent executor calls.** `train_step()` docstring claims `"Thread-safe (GIL holds)"`. PyTorch ATen C++ kernels release the GIL, and `main.py` does `evolve_task.cancel()` without awaiting completion or holding a lock before `skip()`, `reset()`, or `whisper()` run in `run_in_executor`. | Concurrent `opt.zero_grad()`, `opt.step()`, `self.epoch += 1`, and `_logfile.write()` can corrupt weights, metrics, or JSONL lines. |
| **REL-02** | **High** | `frontend/babel-whispering-dart.html` (L384-391) | **"Begin the judgment" silently fails during Evolve.** `judge()` checks `if(J.on || busy || dart) return;` *before* halting `_evolveActive`. While evolving, `busy` or `dart` is nearly always truthy, so clicking "Begin the judgment" returns immediately with no action. Additionally, if the 1600 ms timer fires after disconnect, `J.on` stays `true`, locking out all buttons. | Core game mode is unreachable while Evolve is active; UI can wedge permanently on WS drop during Judge startup. |
| **REL-03** | **High** | `backend/main.py` (L86-143) | **Missing input validation & malformed JSON crash.** Unchecked `json.loads(raw)` throws `JSONDecodeError`, crashing the socket. `skip` accepts arbitrary `n` (e.g., `n=10_000_000` causes CPU DoS; `n<=0` is unrejected). `judge_answer` without an active session raises `RuntimeError`, tearing down the connection; out-of-bounds `index` (not in `0..3`) is accepted silently as wrong. | Single malformed frame disconnects client; unbounded `skip` freezes server worker threads. |
| **REL-04** | **Medium** | `backend/trainer.py` (L97-102), `backend/main.py` (L60, L153) | **Unbounded JSONL file handle proliferation & reset leak.** Every WebSocket connection unconditionally creates `runs/<ts>_seed42.jsonl` even if no training runs; `reset()` does not rotate or close/flush cleanly if reconfigured; `runs/` is not gitignored (30+ untracked `.jsonl` files pollute `git status`). | File descriptor churn and repository clutter on repeated connects/tests. |
| **REL-05** | **Medium** | `backend/main.py` (L63, L107) | **Deprecated `asyncio.get_event_loop()` & unawaited task cancellation.** Uses `asyncio.get_event_loop()` instead of `asyncio.get_running_loop()`, and lacks FastAPI `lifespan` hook to cleanly cancel active sessions and flush buffers on SIGTERM/SIGINT. | Abrupt shutdown risk and future Python compatibility warnings. |

### 1.2 Security Risks (OWASP Alignment)

| ID | Severity | Location | Finding | Impact |
|---|---|---|---|---|
| **SEC-01** | **High** | `backend/main.py` | **No WebSocket payload bounds, rate limiting, or origin validation.** Arbitrary-size frames, unbounded message bursts, and unconstrained concurrent WebSocket sessions can exhaust memory and CPU. | Resource exhaustion / DoS vulnerability. |
| **SEC-02** | **Medium** | `backend/main.py` | **Missing HTTP security headers & CORS policy.** Responses from `/` and `/health` omit `X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, and `Content-Security-Policy`. | Reduced defense-in-depth against clickjacking/MIME sniffing. |
| **SEC-03** | **Medium** | `frontend/babel-whispering-dart.html` (L250) | **Hardcoded insecure `ws://` and port `:8000`.** Fails under TLS (`https://` requires `wss://`) and breaks behind reverse proxies mapping port 80/443. | Broken TLS deployments and mixed-content blocking. |
| **SEC-04** | **Medium** | `src/babel/datasets/tabular.py`, `vision.py` | **Unverified remote downloads without retry or checksum.** `urlopen()` downloads external UCI / GitHub IDX archives without SHA-256 integrity checks or exponential-backoff retries on transient HTTP failures. | Fragile dataset acquisition and lack of tamper verification. |

### 1.3 Architecture & Technical Debt

| ID | Severity | Location | Finding |
|---|---|---|---|
| **DEBT-01** | **Medium** | `backend/train.py` (L38), `backend/trainer.py` | Global module mutation (`_t_mod.BATCH_SIZE = args.batch_size`) instead of dependency-injected configuration (`Settings` / `batch_size` arg). |
| **DEBT-02** | **Medium** | `backend/env.py`, `model.py`, `trainer.py`, `frontend/` | Magic constants (`VOCAB=16`, `MSG_LEN=2`, `BATCH_SIZE=64`, `BASE_LR=3e-3`) scattered without centralized validated config or contract test verifying backend/frontend parity. |
| **DEBT-03** | **Low** | `backend/trainer.py` vs `src/babel/metrics.py` | Duplicate `_topsim()` implementation rather than sharing or keeping consistent mathematical semantics. |
| **DEBT-04** | **Low** | Repository root | No `.gitignore` for generated artifacts (`runs/*.jsonl`, `.coverage`, `htmlcov/`, `.mypy_cache/`). |

### 1.4 Testing, Observability, CI/CD & Ops Gaps

1. **Zero API/WebSocket/E2E Tests**: `backend/main.py` (HTTP + `/ws`) and `backend/train.py` have **0%** automated test coverage. No frontend adapter tests or contract tests exist.
2. **Zero Observability**: `backend/main.py` uses basic Python `logging` without JSON structured logs, request/correlation IDs, Prometheus metrics (`/metrics`), OpenTelemetry tracing, or `/health/live` & `/health/ready` probes.
3. **Zero CI/CD & Quality Automation**: No `.github/workflows/`, no `ruff`/`mypy`/`bandit`/`pip-audit`, no pre-commit hooks, no `Dockerfile`/`docker-compose.yml` for reproducible container deployment.
4. **No Performance Baseline**: No measured latency/throughput benchmark for `train_step()`, `sample_round()`, `_topsim()`, or WebSocket roundtrips.

---

## 2. Prioritized Engineering Improvement Plan

| Priority | Phase | Deliverables & Validation |
|---|---|---|
| **P0** | Phase 1 (Done here) | Baseline audit, `docs/ARCHITECTURE.md`, `docs/ENGINEERING_AUDIT.md`, `docs/TECHNICAL_DECISIONS.md` |
| **P0** | Phase 5 & 6 (Backend Core, Config, Reliability & Security) | Centralized Pydantic config (`backend/config.py`), `threading.Lock` + clean lifecycle in `BabelTrainer`, centralized WS/HTTP validation & error schemas, rate/size/session limits, security headers, dataset retry/backoff + checksums in `src/babel/`, fix Judge-during-Evolve & `wss://` bug in `frontend/babel-whispering-dart.html`, add `.gitignore` |
| **P0** | Phase 4 (Observability) | Structured JSON logger + correlation IDs (`backend/observability.py`), OpenTelemetry spans (using installed `opentelemetry-api` + lightweight exporter/in-memory/OTLP hook), Prometheus text-format `/metrics` endpoint (without bloated dependencies or fake metrics), `/health/live` & `/health/ready`, real Grafana dashboard JSON & Prometheus alert rules (`monitoring/`) |
| **P0** | Phase 3 (Testing Pyramid) | Comprehensive unit tests (config, validation, rate limiter, metrics), integration tests (`TestClient` HTTP + WS lifecycle, error handling, concurrent commands, observability endpoints, CLI), contract & security tests, real headless WS/UI integration & E2E journey tests |
| **P1** | Phase 2 & 8 (CI/CD & DX) | `ruff`, `mypy`, `bandit`, `pytest-cov` / `pip-audit` config in `pyproject.toml`, `.pre-commit-config.yaml`, GitHub Actions CI + CD workflows (`.github/workflows/ci.yml`, `cd.yml`), PR/Issue templates, `CONTRIBUTING.md`, `SECURITY.md`, `docs/TESTING.md`, `docs/OBSERVABILITY.md`, `docs/DEPLOYMENT.md` |
| **P1** | Phase 7 (Reproducibility & Containerization) | Multi-stage `Dockerfile`, `docker-compose.yml` (with optional Prometheus/Grafana profile), `.dockerignore`, pinned lockfile / clean `requirements_backend.txt` & `Makefile` targets |
| **P2** | Phase 9 (Performance Engineering) | Benchmark harness (`scripts/benchmark.py`), measure before/after latency & throughput, optimize hot paths where justified (e.g., cached tensor/distance matrices in `_topsim()` & buffered JSONL flushing), document measured results |
| **P0** | Phase 10 (Validation & Report) | Execute full test suite, linters, type checks, security scans, benchmark suite, server live probe, and compile honest `docs/ENGINEERING_READINESS_REPORT.md` |

## 3. Revalidation against the current working tree

The repository now includes backend configuration, input validation, rate limiting, structured logs, Prometheus metrics, optional OTLP tracing, health routes, trainer locking/lifecycle, and HTTP/WebSocket integration tests. Treat these as implemented code with test coverage, rather than outstanding work. The remaining plan is CI/reproducible packaging, developer/security/deployment docs, frontend regression fixes, monitoring views, and final validation.

The initial local fast-suite attempt on 2026-12-02 reported 114 passed and 2 slow tests deselected, plus one setup error because pytest could not enumerate the host's protected `D:\Temp\pytest-of-Lenovo` directory. The error occurred before the test body ran. Baseline Ruff lint was not clean (31 findings), formatting check reported 38 files requiring formatting, and mypy reported 43 existing type errors in eight files. Dependency consistency (`pip check`) passed. Final results belong in `ENGINEERING_READINESS_REPORT.md` after fixes and reruns.
