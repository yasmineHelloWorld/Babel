# Contributing to Babel

## Local setup

Use Python 3.12 for the supported development path. Create a virtual environment, install the editable package and web/test extras, then validate the checkout:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip setuptools
python -m pip install -e ".[web,dev]" build
python -m pip check
python -m ruff check backend src tests
python -m pytest
pre-commit install
```

On macOS/Linux, activate with `source .venv/bin/activate`. If the repository or model dependencies do not fit on the system drive, place the environment and pip cache on a drive with adequate free space. Set `BABEL_LOG_DIR` to a writable directory for backend run logs.

Copy `.env.example` to `.env` for local backend configuration. Do not put credentials in `.env.example`, source code, experiment manifests, or run artifacts. The research CLI and Streamlit UI are separate from the FastAPI service; see the two READMEs for their entry points.

## Changes and review

- Keep the research framework and interactive service in the existing monorepo unless a measured need justifies a boundary change.
- Add behavior-focused tests for bug fixes and changes to validation, model training, persistence, or WebSocket contracts.
- Keep network-dependent experiments out of ordinary tests. Use fixtures and local data for deterministic checks.
- Run Ruff on changed Python files and the full pytest suite. Explain any check that cannot run locally.
- Use Conventional Commit subjects such as `fix(backend): bound websocket commands` or `docs: explain run artifact retention`.
- Open a pull request using the template. Include the user impact, validation commands/results, rollout needs, and rollback approach.
- Reviewers should check security-sensitive input handling, data leakage, reproducibility/seeds, artifact compatibility, and whether observability measures real behavior.

## Branch protection

For the default branch, require pull requests and the `quality-and-tests` and `container-build` CI jobs. Require at least one review, dismiss stale approvals after new commits, and prevent force pushes/deletion. Configure GitHub environment protection separately if a deployment destination is selected.
