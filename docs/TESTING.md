# Testing Babel

## Test layers

- **Unit:** configuration parsing, command validation, rate limiting, data splits/preprocessing, metrics, agents, and trainer state.
- **Integration:** FastAPI HTTP endpoints and WebSocket command journeys run against the real trainer and local in-process app. Dataset download tests use local archives/fixtures.
- **Regression:** the complete pytest suite includes experiment/reporting and discrete-message/leakage safeguards.
- **Slow acceptance:** convergence tests marked `slow` train for thousands of epochs and run in the full suite; keep them out of quick edit loops only when needed.
- **Browser E2E / load / API schema contract:** not currently automated. WebSocket payload behavior is covered through TestClient, but the visual client and real network/proxy behavior need a browser and deployment environment before claiming E2E coverage.

## Commands

```powershell
python -m pytest -m "not slow" --cov=src --cov=backend --cov-report=term-missing
python -m pytest -v --cov=src --cov=backend --cov-report=xml
python -m ruff check backend src tests
python -m bandit -q -r src backend
python -m pip_audit
python scripts/benchmark.py --warmup 5 --steps 50 --output docs/performance-baseline.json
```

CI runs the full suite, including slow tests, so critical failures block pull requests. Coverage is reported to support review; no arbitrary percentage gate is applied. Tests that need external datasets must be explicitly marked and must not be required for the normal offline test suite.

## Test data and determinism

Prefer fixed seeds and temporary directories. Never let ordinary tests download datasets. Validate persisted arrays with `allow_pickle=False` and test train/validation/test boundaries independently. The model's stochastic policy means assertions should focus on invariants and statistical acceptance criteria rather than exact random trajectories except where a seed-specific contract is intended.
