# Engineering Readiness Report

**Date:** 2026-12-02  
**Scope:** Research package, FastAPI/WebSocket service, standalone browser client, test suite, packaging, and local operations.  
**Assessment:** **Not ready for public production deployment.** The repository now has meaningful quality gates and a reproducible backend image definition, but no hosting target, configured production environment approval, hosted monitoring, or browser/load validation. It is suitable for local development and a controlled staging trial after deployment-specific controls are configured.

## Original architecture

Babel is a dual-surface Python monorepo. The `src/babel/` package provides seeded experiments, datasets and train-only preprocessing, agent training, metrics, reporting, and an artifact-reading Streamlit UI. The `backend/` service provides FastAPI HTTP and WebSocket APIs, with PyTorch Speaker/Listener/Rival models and one in-memory trainer per WebSocket. The one-file HTML5 Canvas/Web Audio client connects to the service and retains an offline simulation fallback. There is no database or durable shared session store.

See [ARCHITECTURE.md](ARCHITECTURE.md), [ENGINEERING_AUDIT.md](ENGINEERING_AUDIT.md), and [TECHNICAL_DECISIONS.md](TECHNICAL_DECISIONS.md) for the component map, findings, and design choices.

## Engineering improvements

- Added GitHub Actions checks for pushes and pull requests: dependency consistency, repository-wide Ruff lint/format, scoped mypy checks, Bandit, the full pytest suite with coverage, pip-audit, Python distributions, and a Docker build. Version tags publish the tested image to GHCR with SBOM/provenance metadata.
- Added `.gitignore`, `.dockerignore`, an environment example, pre-commit hooks, contribution/security guidance, PR and bug-report templates, and weekly Dependabot updates.
- Added a non-root FastAPI container and Compose persistence. A second Compose file provides optional Prometheus/Grafana provisioning using the service's actual metrics.
- Included the standalone HTML client in Python distributions and added an installed-package fallback path for the backend's `/` route.
- Fixed the frontend's Evolve-to-Judgment transition by stopping evolution and queuing judgment until the current dart animation finishes. HTTPS pages use `wss://` (already implemented in the current client).
- The backend applies bounded command parsing, per-session rate limiting, global connection limits, configured Uvicorn frame-size limits, WebSocket Origin allowlisting when configured, HTTP security headers, structured/redacted logs, correlation IDs, trainer locking, and explicit cleanup.
- The readiness probe now checks model dependencies rather than returning a constant success value. Worker-thread operations copy the request context so correlation and tracing context can flow into blocking work.
- Changed the default Rival learning-rate multiplier from `0.2` to `0.001` after the 2,000-step acceptance test failed with equal Listener/Rival accuracy at `0.2`. With `0.001`, the calibration run measured Listener `0.999`, Rival `0.661`, a `0.338` gap; the regression test now passes.
- Applied Ruff formatting and lint fixes. Paired `zip` operations now explicitly enforce matching lengths, and invalid world-object indexes raise `ValueError` rather than relying on assertions.
- Raised the build-system setuptools minimum to `84.1.0` and updated the local project tools to patched pip/setuptools releases after the first dependency scan found advisories in the old environment tools.

## Validation results

| Check | Result |
|---|---|
| Full pytest suite, including slow acceptance tests | **122 passed** in 146.87 seconds on D: after the final packaged-frontend path change |
| Combined statement coverage | **69%** across `src` and `backend` (no arbitrary threshold) |
| Ruff lint | Passed |
| Ruff format check | Passed; 74 Python files checked |
| Mypy for backend configuration, validation, rate limiting, and observability | Passed; 4 files |
| Bandit (`src`, `backend`) | Passed; no findings |
| `pip check` | Passed; no broken requirements |
| `pip-audit` | Passed; no known vulnerabilities in resolvable installed packages |
| Python source and wheel distributions | Built successfully with setuptools `84.2.1`; the final wheel contains the browser client |
| YAML/JSON configuration parsing | Compose, GitHub workflow/dependabot, Prometheus, and Grafana files parsed successfully |
| Docker image build / Compose validation | Not run locally: Docker and actionlint are not installed. The CI job performs a real image build once this workflow runs on GitHub. |
| Live browser E2E and load test | Not implemented; there is no selected browser automation or deployment environment. |

The local pip-audit scan skipped the editable `babel-symbolic-language` project and `torch 2.15.0+cpu` because those distributions are not available on PyPI under those identifiers. It found no advisories in the packages it could resolve after pip and setuptools were updated. CI also runs pip-audit against its installed environment; this is not a hash-locked dependency audit.

The full-repository mypy command still reports **41 existing type errors** in `split_guard.py`, `baselines.py`, `agents/neural.py`, `experiments.py`, `cli.py`, `ui/app.py`, and `backend/main.py`. CI type-checks the backend control modules that are currently clean. The full mypy debt remains visible rather than being suppressed.

The final full-suite rerun used a D:-hosted validation copy, pytest temporary directory, coverage output, and Python bytecode cache because C: had no free space. All **122 tests passed** after the packaged-frontend path fallback change, with **69% combined statement coverage**. The run took 146.87 seconds and emitted one Starlette deprecation warning about HTTPX integration. The focused backend integration suite had also passed all **7 tests** after the path change.

## CI/CD and deployment

`.github/workflows/ci.yml` blocks pull requests on real tests, lint/security checks, packaging, and container build. It uploads coverage and Python distribution artifacts. Version tags publish an image to GHCR after CI succeeds. Dependabot proposes weekly Python and GitHub Actions updates.

There is **no automated deployment job**. The repository does not identify a staging/production host, deploy protocol, credentials, or environment owner. A production deployment command or approval gate would be invented without those details. Configure protected GitHub Environments and deployment-specific secrets after selecting a target. Roll back by redeploying the previous immutable image tag; named volumes retain local run logs.

## Observability and reliability

The backend exposes process-local request, latency, exception, WebSocket, training, and model-accuracy metrics at `/metrics`, with `/health/live`, `/health/ready`, and `/health/dependencies`. The optional local dashboard and alerts query those exact metrics. JSON logs redact common secret fields and include request IDs. OTLP tracing is opt-in and requires the `otel` extra plus a collector endpoint.

Proposed initial targets are 99.5% monthly readiness availability, under 1% HTTP 5xx over 30 days, ordinary-route p95 below 1 second, and 30-minute recovery from an app instance failure. A daily backup implies a 24-hour data RPO. These are planning targets, not measured commitments. There is no database, so database metrics/transactions are not applicable. Run artifacts are local JSONL/files and require an external backup policy.

## Performance baseline

The initial 20-sample backend microbenchmark is recorded in [performance-baseline-2026-12-02.json](performance-baseline-2026-12-02.json), on Python 3.12.7 / Windows 11:

- `train_step()`: mean **13.95 ms**, p50 **14.46 ms**, p95 **15.73 ms**.
- `sample_round()`: mean **1.74 ms**, p50 **1.63 ms**, p95 **2.37 ms**.

This is a local microbenchmark, not a service-load result. No performance optimization was made, so there is no before/after comparison. The next step is to measure HTTP/WebSocket latency and memory under representative concurrency after a deployment target is selected.

## Remaining risks and technical debt

- No lockfile or fully pinned/hash-verified dependency set; project requirements use lower bounds. `pip check` checks installed consistency, while pip-audit checks advisories.
- Dataset downloads use fixed HTTPS URLs and timeouts, but do not yet verify archive hashes, retry transient failures, or use a circuit breaker.
- The WebSocket rate limiter and session cap are process-local. Prometheus metrics reset on process restart. Training state is memory-local per socket.
- An asyncio operation timeout stops waiting on a worker thread but cannot forcibly interrupt an active PyTorch operation.
- No hosted logs/metrics retention, alert receiver, error-tracking service, production secrets configuration, or tested restore procedure exists.
- Browser E2E, API contract generation, and load testing are absent. Backend WebSocket journeys are covered in-process with FastAPI TestClient.
- Coverage is concentrated in tested modules; the CLI, standalone backend trainer entry point, and Streamlit UI have little or no direct coverage.
- Full-package mypy has 41 errors noted above. Starlette's test client also emits one deprecation warning about its current HTTPX integration.
- The repository already tracks generated bytecode and contains pre-existing worktree changes. `.gitignore` prevents new untracked runtime artifacts but does not untrack those existing files.

## Production readiness conclusion

The codebase now has useful engineering safeguards, repeatable local setup, an executable CI definition, real instrumentation, and a tested backend acceptance path. Do not expose it as a public production service yet. First select and configure the deployment target, protect the production environment, run the hosted CI/container build, validate TLS/origin/network controls, arrange durable monitoring and backups, and close the documented dependency-lock, dataset-integrity, browser/load-test, and type-check gaps.
