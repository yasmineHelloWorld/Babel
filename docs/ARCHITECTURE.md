# Babel System Architecture

## 1. System Overview

Babel is a dual-surface machine learning and interactive application repository studying **emergent discrete symbolic communication** under a strict discrete-channel bottleneck (a Speaker emits integer symbol IDs $m \in \{0,\dots,K-1\}^L$; a Listener and Rival observe *only* those discrete IDs).

The repository comprises two cohesive subsystems:

1. **Interactive Web Application (`backend/` + `frontend/`)** — *"Babel – the whispering dart"*
   - A real-time FastAPI + WebSocket service (`backend/main.py`) driving live PyTorch Speaker, Listener, and slower-learning Rival agents (`backend/model.py`, `backend/trainer.py`) on a 16-object world (`backend/env.py`) with a sliding-window lexicon tracker (`backend/lexicon.py`), plus a standalone CLI training runner (`backend/train.py`).
   - A single-file, pixel-art HTML5 Canvas + Web Audio frontend (`frontend/babel-whispering-dart.html`) connected via `/ws`, with automatic fallback to standalone client-side simulation when the backend is offline.

2. **Reproducible Research Framework (`src/babel/`)**
   - Packaged via `pyproject.toml` as `babel-symbolic-language` with CLI entry point `babel` (`src/babel/cli.py`).
   - Supports tabular agents (`src/babel/agents/tabular.py`), neural REINFORCE/hybrid-CE agents (`src/babel/agents/neural.py`), dataset loaders (`synthetic.py`, `tabular.py`, `vision.py`), leakage-guarded data splits (`SplitGuard` in `split_guard.py`), classical VQ/tree/oracle baselines (`baselines.py`), information-theoretic metrics (`metrics.py`), YAML experiment sweeps (`experiments.py`), markdown reporting (`reporting.py`), and an artifact-only Streamlit Observatory (`src/babel/ui/app.py`).

---

## 2. High-Level Component Diagram

```mermaid
flowchart LR
    subgraph Client ["Browser Client (frontend/babel-whispering-dart.html)"]
        UI["HTML5 Canvas + Web Audio UI"]
        Adapter["WebSocket Adapter + Offline Fallback"]
        UI <--> Adapter
    end

    subgraph Backend ["FastAPI Real-Time Service (backend/)"]
        API["FastAPI App & /ws Endpoint (main.py)"]
        Trainer["BabelTrainer + _JudgeSession (trainer.py)"]
        Models["Speaker / Listener / Rival (model.py)"]
        Env["WorldObject 4x4 (env.py)"]
        Lex["LexiconTracker (lexicon.py)"]
        RunLog["runs/*.jsonl"]
        CLI_B["Standalone CLI (backend.train)"]

        API --> Trainer
        CLI_B --> Trainer
        Trainer --> Models
        Trainer --> Env
        Trainer --> Lex
        Trainer --> RunLog
    end

    subgraph Research ["Research Package (src/babel/)"]
        CLI_R["babel CLI (cli.py)"]
        Exp["Experiment Runner (experiments.py)"]
        Agents["Neural & Tabular Agents"]
        Data["Synthetic / UCI Tabular / Fashion-MNIST"]
        Guard["SplitGuard (SHA-256) & Preprocessing"]
        Metrics["Entropy / MI / PosDis / TopSim"]
        Store["RunStore (runs/<run>/)"]
        ST["Streamlit Observatory (ui/app.py)"]

        CLI_R --> Exp
        Exp --> Agents
        Exp --> Data
        Exp --> Guard
        Exp --> Metrics
        Exp --> Store
        ST --> Store
    end

    Adapter <-->|"WS JSON frames (/ws)"| API
```

---

## 3. Module & Dependency Inventory

### 3.1 Real-Time Web Backend (`backend/`)

| Module | Responsibility | External Dependencies |
|---|---|---|
| `backend/env.py` | `WorldObject(s, c)` (4 shapes x 4 colors = 16 objects), 8-dim one-hot tensor encoding, uniform sampler | `numpy`, `torch` |
| `backend/model.py` | Autoregressive `Speaker` (2-layer MLP + `sym_embed` conditioning for symbol 2; REINFORCE & Gumbel-softmax), `Listener` (embedding lookup / soft matmul + shape/color heads). Constants `VOCAB=16`, `MSG_LEN=2` | `torch` |
| `backend/lexicon.py` | `LexiconTracker`: deque-backed sliding window (`window=200`) tracking `(meaning, position, symbol)` co-occurrences and `consistency()` | `numpy` |
| `backend/trainer.py` | `BabelTrainer` (REINFORCE with EMA baseline + annealed entropy bonus, optional Gumbel-softmax, Rival at `lr * rival_lr_mult`, TopSim), `_JudgeSession` (8-round human-vs-rival game) | `numpy`, `torch`, `backend.*` |
| `backend/main.py` | FastAPI health/metrics routes and bounded `/ws` handler; each connection owns a `BabelTrainer` | `fastapi`, `uvicorn`, `websockets`, `prometheus-client` |
| `backend/train.py` | Headless training CLI (`python -m backend.train`) + optional `matplotlib` curve plotter | `argparse`, `matplotlib` (optional) |

### 3.2 Research Package (`src/babel/`)

| Package Area | Modules | Responsibility |
|---|---|---|
| Core & Config | `config.py`, `types.py`, `seeds.py`, `env.py`, `store.py` | Typed configs (`RunConfig`, `TabularConfig`, `ExperimentConfig`), discrete boundary assertion, RNG stream factory, run artifact persistence |
| Agents & Training | `agents/tabular.py`, `agents/neural.py`, `train.py`, `baselines.py` | Tabular REINFORCE, Neural REINFORCE / hybrid CE (`holistic` & `structured` listeners), K-Means VQ & Decision Tree baselines |
| Data & Integrity | `datasets/synthetic.py`, `datasets/tabular.py`, `datasets/vision.py`, `split_guard.py`, `preprocessing.py`, `data_cards.py` | UCI & Fashion-MNIST download/cache, deterministic SHA-256 verified splits, train-only scalers/OHE/PCA |
| Evaluation & UI | `metrics.py`, `experiments.py`, `tabular_experiment.py`, `reporting.py`, `cli.py`, `ui/app.py`, `ui/loader.py` | PosDis, TopSim (with p-value), MI, ambiguity/synonymy, YAML sweep runner, markdown reports, Streamlit read-only viewer |

---

## 4. Runtime Data Flows

### 4.1 Interactive WebSocket Flow (`/ws`)

1. Client loads `GET /` -> `frontend/babel-whispering-dart.html` renders the 320x180 pixel-art scene and opens `ws://` or `wss://` according to the page scheme.
2. Backend accepts connection and instantiates a `BabelTrainer` per socket, opening `runs/<timestamp>_seed<seed>.jsonl`.
3. Client commands:
   - `{"cmd": "whisper"}` -> runs 1 `train_step()` + 1 `sample_round()`, emits `round` + `stats`.
   - `{"cmd": "evolve", "on": true|false}` -> starts/stops background `_evolve_loop` streaming `round` + `stats` every ~80 ms.
   - `{"cmd": "skip", "n": 25}` -> runs `n` silent training steps, emits `stats`.
   - `{"cmd": "judge_start"}` -> cancels evolve, starts 8-round `_JudgeSession`, emits `judge_round`.
   - `{"cmd": "judge_answer", "index": 0..3}` -> grades human vs Rival, emits `judge_result`, and auto-advances to next `judge_round` until round 8.
   - `{"cmd": "reset", "seed": int}` -> resets trainer weights/epoch/lexicon and emits fresh `stats`.

### 4.2 Technology Stack

- **Runtime:** Python 3.12 locally (project supports Python >= 3.10)
- **ML / Numeric:** PyTorch, NumPy, SciPy, scikit-learn
- **Web / API:** FastAPI, Uvicorn, WebSockets, Pydantic, Prometheus client
- **Frontend:** Vanilla HTML5 Canvas, Web Audio API, CSS Grid
- **Experiment UI / Viz:** Streamlit, Plotly, Pandas
- **Testing:** pytest, FastAPI TestClient, pytest-cov

### 4.3 Operational boundaries

- The interactive service has no database. Each WebSocket owns an in-memory trainer; JSONL training records are written under the configured run directory.
- `/metrics` reports process-local Prometheus counters, gauges, and histograms. They reset on restart and need an external Prometheus instance for retention.
- `/health/ready` verifies the served frontend, required model dependencies, and logging setup. It does not imply that an external dataset or hosted monitoring system is reachable.
- The Streamlit Observatory reads experiment artifacts; it is not part of the FastAPI WebSocket runtime.
- The Docker image and Compose monitoring profile package the backend only. The research CLI and UI are installed from the Python project and have separate data-download requirements.
