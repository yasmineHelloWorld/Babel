# Babel: technical judge preparation

## How to use this guide

This guide follows one engineering story: define a communication task, prepare data, train two agents, put them behind an interactive backend, save evidence, then state exactly what that evidence supports. Read sections 1–8 before rehearsing the slide deck. Use the file maps and question bank to prepare for follow-ups.

The repository contains several related systems. Keep these distinctions clear during the presentation:

1. **Fashion-MNIST web game:** the introductory page links to the real-data mode. It loads a saved neural Speaker and Listener, continues learning during play, and logs sessions.
2. **Classic web game:** the WebSocket endpoint defaults to this mode when the URL has no `?mode=fashion`. It uses a synthetic 4-by-4 world and a different model implementation.
3. **Research package:** `src/babel/` contains CLI and YAML-driven synthetic, tabular, and vision experiments, baselines, metrics, artifact storage, and a read-only Streamlit viewer.
4. **Research Lab web page:** `frontend/research-lab.html` analyzes saved web-game traces and also contains a scripted island game. Its island generations are not generations of trained AI agents.

The Fashion-MNIST baseline is real and has a saved evaluation record. The newly added fresh-listener transfer experiment is present in the current worktree, but it has not been run or verified. Do not present it as a completed result.

---

## 1. Babel in one minute

**Research question:** Can two task-solving agents coordinate through a narrow channel of discrete symbols, and what properties does the learned code have?

In the Fashion-MNIST experiment, the speaker sees a clothing image represented by 32 numeric features. It emits two integer symbols from a vocabulary of 16. The listener sees only those two integers and predicts one of ten clothing labels. The learner receives the known class label during training. The system is therefore supervised at the task level while the speaker learns its messages through a reward-based policy gradient.

The engineering contribution is the end-to-end path: public image data, leakage-aware preprocessing, two communicating neural agents, live online updates, a FastAPI/WebSocket service, a browser game, saved session artifacts, and post-game analysis. The experiment is about **learned task communication**. It does not establish that the agents created a human language, that people can learn the code, or that it survives generations.

### Architecture map

```mermaid
flowchart LR
  U[Presenter or player] --> F[Vanilla HTML, CSS, Canvas, Web Audio]
  F <-->|JSON over WebSocket /ws| A[FastAPI app]
  A --> V[Schema validation, limits, request context]
  V --> T[Per-connection trainer]
  T --> S[Speaker model]
  S -->|two integer symbol IDs| L[Listener model]
  L --> P[Ten class logits]
  T --> R[Frozen Rival copy]
  T -->|stats and rounds| F
  T --> J[JSONL, metrics, session checkpoint]
  F -->|HTTP research APIs| X[Research Lab]
  X --> Y[Saved trace analysis]
  X -. candidate, unverified .-> N[Fresh-listener transfer run]
  D[Fashion-MNIST] --> Q[Scale and PCA, fitted on train only]
  Q --> T
  G[src/babel experiment package] --> H[CLI, baselines, metrics, run store]
```

The dashed transfer path represents code in the present worktree that has not been exercised. The Streamlit Observatory is a separate artifact viewer, not a page served by the WebSocket game.

### Request-to-session lifecycle

1. `GET /` serves `intro.html` when it exists. Its primary game links include `?mode=fashion`.
2. `babel-whispering-dart.html` selects a mode from the URL and opens `ws://…/ws?mode=fashion` or `mode=classic`.
3. FastAPI validates mode and origin policy, applies a connection limit, creates a trainer for that socket, and sends initial stats.
4. The browser sends JSON commands. The server validates them, rate-limits them, runs model work in an executor, and sends round/stat messages.
5. In Fashion mode, the trainer loads the baseline checkpoint and fixed preprocessed arrays. It updates on training examples and samples visible rounds from validation examples.
6. On close, the trainer saves. The Research Lab can list and analyze saved Fashion game sessions.

If the WebSocket backend is unavailable, the game has a client-side fallback. Check the connection before attributing a displayed result to a real model run.

---

## 2. The actual engineering workflow

### Stage 1: Define the communication task

The project makes “language” operational: a message is a length-`L` sequence of integer IDs from a finite vocabulary of size `K`. In the Fashion baseline, `L=2` and `K=16`. The shared objective is classification: identify the correct Fashion-MNIST class from the message.

This design makes the communication channel inspectable. It also restricts what the listener can use: the listener receives symbol IDs, not the image, speaker logits, or a natural-language explanation.

### Stage 2: Separate the software responsibilities

The repository is a Python monorepo with two web-facing implementations and a research package:

- `frontend/` provides static pages. The primary game is a single vanilla JavaScript HTML file using Canvas and Web Audio.
- `backend/` contains the FastAPI service, command handlers, game trainers, persistence, and research endpoints.
- `src/babel/` is an installable Python package for datasets, agents, training, experiment manifests, metrics, and artifacts.
- `tests/`, `.github/workflows/`, `Dockerfile`, Compose files, and `monitoring/` cover quality and local operations.

The web frontend and backend communicate over a long-lived WebSocket because a user action needs a quick response and Evolve streams repeated updates. The research package is not imported as a microservice. The FastAPI app calls Python code in-process.

### Stage 3: Acquire and prepare data

Fashion-MNIST comes from the Zalando Research dataset URL recorded in `src/babel/datasets/vision.py` and the experiment summary. The saved baseline uses all 60,000 official training images, divided into 51,000 train and 9,000 validation examples. It keeps the official 10,000 test images separate.

The loader checks the compressed IDX file headers, reads images as bytes, flattens 28×28 images to 784 features, and scales pixels to `[0,1]`. The vision preprocessing fits `StandardScaler` and PCA on the training rows and transforms validation/test rows with those fitted objects. The 32 PCA components explain 75.1524% of the training variance in this saved run.

The split metadata records a SHA-256 split hash. The broader `SplitGuard` utility persists indices, rejects overlaps, and can compare label/feature hashes. The Fashion web trainer reads precomputed arrays from `online_game_data.npz`, so it does not have to download Fashion-MNIST on every game launch.

#### Whiteboard trace for one image

```text
one Fashion-MNIST image
28 × 28 grayscale pixels, uint8 0–255
  ↓ divide by 255
784 float values in [0, 1]
  ↓ train-fitted StandardScaler, then train-fitted PCA
32 numeric components (some values can be negative after centering/PCA)
  ↓ Speaker MLP
two categorical distributions, each over 16 symbols
  ↓ sample one symbol per position
message such as [5, 2]  ← these are IDs, not words
  ↓ Listener embeddings + MLP
10 class logits
  ↓ argmax at inference / cross-entropy during listener training
class prediction, e.g. “Sandal”
```

`StandardScaler` centers each feature around the training mean and divides by its training standard deviation. PCA rotates the standardized feature space into directions ordered by explained variance. Neither transformation learns clothing labels. The neural agents receive the resulting 32 values, not the raw 784 pixel vector.

#### Leakage controls and their limits

- The saved official Fashion test portion is not used to fit the scaler or PCA.
- The original train pool is stratified before train/validation use.
- Validation supports model selection and game rounds; the official test supports the saved final baseline metric.
- Split hashes help detect altered row assignments or label ordering.
- The browser’s live per-step metric is typically a recent training-batch hit rate, not a new official-test score.

### Stage 4: Build the agents

In the Fashion experiment the model code lives in `src/babel/agents/neural.py`.

```text
Speaker
32 input features → Linear(64) → ReLU → Linear(64) → ReLU
               → two separate Linear(16) message-position heads

Channel
two sampled IDs, each in {0,…,15}

Listener
two Embedding(16,32) lookups → concatenate to 64
→ Linear(64) → ReLU → Linear(64) → ReLU → Linear(10) class logits
```

The Fashion Speaker has 8,352 trainable parameters. The Listener has 9,994. Together they have 18,346. Each symbol position has its own output head, both based on the shared Speaker trunk. This neural Speaker does not condition its second message head on the first sampled symbol. The **classic** `backend/model.py` Speaker is a different autoregressive architecture that conditions its second symbol on the first.

A model is the parameterized function, such as the Speaker MLP. An agent is the task participant that uses a model and has a role, such as “see image and send message.” A Speaker agent and Listener agent have different roles and models here. The Rival in Fashion mode is a frozen copy of the baseline Listener, not a third independently trained model. The scaler and PCA are fitted transformations, not neural agents.

### Stage 5: Train the baseline

The saved baseline configuration records seed 1, 20 epochs, batch size 128, hidden size 64, embedding size 32, vocabulary 16, message length 2, holistic Listener, and `hybrid_ce`. Speaker and Listener use Adam, at learning rates 0.003 and 0.005. The entropy coefficient starts at 0.02 and anneals to one-quarter of that value over training. The reward baseline uses EMA rate 0.05.

For a batch, the Speaker produces two categorical distributions and samples discrete IDs. The Listener sees only the integer message and returns class logits. In `hybrid_ce`, the Listener minimizes cross-entropy against the known class. A reward based on the Listener’s probability assigned to the correct class then trains the Speaker using REINFORCE. A moving reward baseline reduces variance. Entropy encourages the Speaker to explore symbols early.

The listener update and speaker update have different gradients. Cross-entropy gives a direct differentiable signal to the Listener. Sampling discrete symbols blocks ordinary backpropagation into the Speaker, so REINFORCE uses the sampled-message log probability and reward advantage. This is reward-guided policy learning in a one-step communication task, not a long-horizon game with a trajectory of state transitions.

#### One batch, step by step

1. Load a batch of 128 prepared feature vectors and labels.
2. Run the Speaker and sample two symbol IDs per row.
3. Run the Listener on those IDs and calculate cross-entropy against the labels.
4. Backpropagate Listener loss and update Listener parameters with Adam.
5. Measure each example’s correct-class probability from the forward result. Average those probabilities as rewards.
6. Compute advantage as reward minus the moving baseline. Multiply it by the log probability of the sampled message, add the entropy term, and optimize Speaker parameters.
7. After each epoch, calculate training and validation metrics. After training, run deterministic argmax messages through the complete Speaker→message→Listener path on the untouched official test set.

Cross-entropy for a correct target class `y` is `−log p(y | message)`. REINFORCE uses a term proportional to `−(reward − baseline) × log p(message | image)`. The baseline reduces gradient variance; it does not change the optimal policy. Entropy `H(p)=−Σ p log p` rewards uncertainty and exploration, then its weight is reduced.

### Stage 6: Integrate a trained checkpoint into play

`backend/fashion_trainer.py` loads the saved baseline Speaker and Listener from `artifacts/fashion_mnist/.../checkpoint.pt`. It creates the frozen Rival from the same Listener weights. The game’s update counter subtracts the pretrained epoch count, so a new web session starts at zero **additional** updates even though its models already contain baseline training.

Fashion game training uses batch size 64, Speaker LR 0.0008, Listener LR 0.001, and REINFORCE reward based on the Listener’s correct-class probability. The frozen Rival receives the same current messages for comparison but does not update. A new game session starts from the fixed baseline checkpoint, not the previous session’s final checkpoint. Session checkpoint/summary/metrics files are saved periodically and when the trainer closes.

The initial listener/rival scores are evaluation on the validation split. Later rolling statistics can be training-batch hit rates and can fluctuate because of the sampled batch. The official test score is a separate baseline evaluation.

### Stage 7: Serve game actions

`backend/main.py` serves pages, HTTP research routes, health endpoints, metrics, and `/ws`. It validates the mode and optional origin, reserves a connection slot, creates a per-socket trainer, and sends initial stats. It calls stateful PyTorch work via `run_in_executor` so the async event loop can still handle socket traffic. The trainer’s re-entrant lock serializes mutations to model and session state.

The server parses commands with strict Pydantic models. Extra fields are forbidden, numeric fields are strict integers, and skip counts are bounded. A per-connection sliding window rate limiter limits messages. Operations have a timeout. On disconnect, the server cancels Evolve, closes the trainer, and releases the connection slot.

| Command | Browser sends | Backend action | Typical response |
|---|---|---|---|
| `whisper` | `{"cmd":"whisper"}` | One train step, then sample a round | `round` and `stats` |
| `evolve` | `{"cmd":"evolve","on":true}` or `false` | Start/stop an async loop that updates, samples, sends, then sleeps about 80 ms | Repeated `round` and `stats` while on |
| `skip` | `{"cmd":"skip","n":25}` | Perform bounded updates without individual rounds | Final `stats` |
| `judge_start` | `{"cmd":"judge_start"}` | Stop Evolve and start an eight-round judgment session | `judge_round` |
| `judge_answer` | `{"cmd":"judge_answer","index":2}` | Score the selected option against the target and Rival | `judge_result`, then next `judge_round` if needed |
| `reset` | `{"cmd":"reset","seed":42}` | Stop Evolve and create a clean trainer state with a deterministic seed | New `stats` |

Fashion judge rounds display the image alongside the message and answer choices. Because the visible image can reveal the class directly, the current human score does not isolate a person’s ability to learn the rune code.

### Stage 8: Analyze evidence

The Research Lab’s HTTP routes list saved game sessions and analyze a selected summary. It computes message-trace measures from symbol counts. The page also has a local scripted survival island with random word-strength decay. Those visual generations are game mechanics, not model generations.

There is a separate `POST /api/research/training` endpoint that starts Fashion-MNIST baseline training on a background thread; its status and example routes are separate from the main-game language analysis. The current Lab’s main language-analysis workflow reads saved game traces.

---

## 3. Scientific metrics and claims

### Research Lab web metrics

The current Fashion Lab uses a trace tensor with dimensions `class × message position × vocabulary symbol`.

- **Pattern regularity:** for every observed class/position pair, take the count of its most common symbol divided by the total, then average. A high value means a class tends to use the same symbol in that position in recorded examples.
- **Ambiguity:** at each position and symbol, form the empirical distribution over classes. Compute the label entropy, normalize by `log₂(10)`, then weight by how often the symbol occurred. High ambiguity means a symbol at that position is associated with many classes.
- **Vocabulary load:** `used symbols / configured vocabulary size`.
- **Message load:** `message length / 3`, capped at 1.
- **Estimated learning load:** `100 × (0.35 ambiguity + 0.30 × (1−regularity) + 0.20 vocabulary load + 0.15 message load)`.
- **Arabic-inspired score:** `100 × (0.75 × (1−regularity) + 0.25 message load)`.
- **Mandarin-inspired score:** `100 × (0.55 vocabulary load + 0.45 ambiguity)`.

These are hand-weighted structural proxies. Their thresholds and weights are not validated against people, real Arabic/Mandarin, or published human difficulty scales. The Mandarin proxy has no tones. The Arabic proxy does not encode Arabic roots, patterns, or agreement. There is no comparable English score. Call them Babel’s experimental lenses, never real-language difficulty scores.

### Research-package metrics

The separate package computes information-theoretic and communication metrics such as message entropy, mutual information between messages and attributes, ambiguity `H(object | message)`, synonymy `H(message | object)`, active vocabulary, positional disentanglement (PosDis), topographic similarity, predictive accuracy/F1, and cross-dialect matrices. These metrics are not identical to the Research Lab’s weighted learning-load score.

Topographic similarity asks whether similar meanings tend to have similar messages, using rank correlation of pairwise distances. Mutual information measures reduction in uncertainty about an attribute after observing a message. PosDis checks whether message positions align selectively with different attributes. These are empirical summaries of the tested messages and labels; a positive score alone does not prove compositional language in a human sense.

### Feature status

| Idea | Repository evidence | Safe claim |
|---|---|---|
| Two agents communicate on Fashion-MNIST | Saved baseline artifacts and Fashion trainer | Implemented; 20-epoch baseline and live session updates exist |
| Arabic/Mandarin-inspired comparison | `backend/language_analysis.py` | Heuristic structural lenses only; not real-language tests |
| Generational language survival/extinction | Scripted island mechanics in `frontend/research-lab.html` | Proposed AI experiment; current island simulation is not generational model transfer |
| New listener learnability | `backend/transfer_learning.py` and API/UI additions in current worktree | Candidate implementation, not yet run or verified; no result claim |
| Human learning difficulty | Current judge shows target image | Not measured cleanly; image itself reveals the answer |
| English-inspired comparison | No corresponding current lens | Proposed only |

The candidate transfer experiment pairs deterministic messages from one saved Speaker with known labels, trains fresh Listeners on nested budgets, and evaluates on held-out validation data. It is supervised label teaching, not dialogue-only language acquisition. It should be reviewed, tested, run over multiple seeds, and reported with limitations before being described as a verified feature.

---

## 4. Results you can defend

The saved Fashion-MNIST baseline summary records:

| Item | Recorded result |
|---|---:|
| Official dataset total | 70,000 images |
| Official training pool selected | 60,000 |
| Train / validation split | 51,000 / 9,000 |
| Official held-out test set | 10,000 |
| Input image | 28 × 28 grayscale, flattened to 784 values |
| PCA representation | 32 components |
| Training variance explained by PCA | 75.1524% |
| Epochs / batch size | 20 / 128 |
| Vocabulary / message length | 16 symbols / 2 positions |
| Official test accuracy | 81.27% |
| Official test macro-F1 | 80.5943% |
| Split hash | `eba71fb5a23ee438a2430f62c1ea288437dd6cb34579a9bc4cadae3a78c32269` |

Accuracy is the fraction of test examples classified correctly. Macro-F1 calculates F1 per class and gives each class equal weight, which helps reveal uneven performance across labels. Training metrics describe fitted examples; validation helps choose settings and inspect progress; the test set estimates performance after decisions are finished. Do not replace test accuracy with the live game HUD’s rolling batch score.

The saved run artifacts do not identify the exact laptop CPU/RAM in `summary.json` or `config.json`. Do not guess hardware based only on the project setup. State that the repository records the model configuration, data split, and result; show the machine provenance only if you can verify it from the original run environment.

The repository also documents experiments on UCI Congressional Voting Records, UCI Car Evaluation, and generated synthetic worlds. These are separate studies from the Fashion web-game run. For example, the checked-in result tables report held-out grammar experiments with very low or zero exact accuracy in several settings. Discuss these as evidence that in-distribution task accuracy and compositional generalization are different, not as Fashion-MNIST results.

---

## 5. Core concepts, explained through Babel

| Term | Technical meaning | Plain explanation and Babel example |
|---|---|---|
| Artificial intelligence | Broad field of systems that perform tasks associated with intelligent behavior | Babel’s agents map data to actions/messages and predictions |
| Machine learning | Methods that fit behavior from examples or feedback | Speaker and Listener weights change during training |
| Deep learning | Machine learning with multi-layer neural networks | Babel’s MLPs have two hidden layers |
| Supervised learning | Fitting predictions against known targets | Listener’s class logits are trained against Fashion labels |
| Reinforcement learning | Updating a policy from reward feedback | Speaker uses REINFORCE; this task is a one-step reward problem |
| Neural network | Parameterized layers composed into a function | Speaker maps 32 PCA values to two symbol distributions |
| Model | The learned function plus fitted weights | The Fashion Listener maps `[5,2]` to ten class scores |
| Agent | A participant with a role, input, action, and objective | Speaker is an agent because it sees an image and chooses a message |
| Parameter | A learned numeric weight or bias | A Listener embedding value can change during training |
| Hyperparameter | A training/design choice set outside the learned weights | Vocabulary 16, batch 128, learning rate 0.003 |
| Logit | An unnormalized class score | Listener returns ten logits before softmax or argmax |
| Activation | Nonlinear operation between layers | ReLU clips negative hidden activations to zero |
| Forward pass | Compute outputs from inputs using current parameters | Image features pass through Speaker, symbols, Listener logits |
| Loss | Scalar objective measuring prediction mismatch | Cross-entropy penalizes low probability on the true class |
| Backpropagation | Apply chain rule to calculate parameter gradients | Listener loss gradients update Listener weights |
| Gradient descent / Adam | Optimizer methods that move weights using gradients | Adam updates Speaker and Listener at different learning rates |
| Learning rate | Step scale used by an optimizer | Baseline Speaker LR is 0.003 |
| Batch | A set of examples used for one optimizer step | Baseline batch size 128; online game 64 |
| Epoch | One pass over the selected training pool | The baseline records 20 epochs |
| Inference | Use a fitted model to produce an output without training | Deterministic Speaker argmax creates test messages |
| Generalization | Performance on examples not used to fit weights | Official test score estimates image-class generalization |
| Overfitting | Learning training specifics that do not transfer | A Listener could memorize messages from a tiny teaching set |
| Checkpoint | Saved model parameters and architecture metadata | `checkpoint.pt` loads baseline agents into the game |
| Pretrained | A model already trained before a later use | Here “pretrained” means the project’s own 20-epoch checkpoint, not ImageNet or a foundation model |
| Vocabulary | Set of distinct symbols available to the channel | IDs 0 through 15; not 16 human words |
| Compositionality | Reusable message parts combine systematically to express new meanings | Must be tested on held-out combinations; a two-symbol format alone does not prove it |

Agents do not always need separate models: multiple agents can share weights. Babel gives Speaker and Listener distinct networks because they perform different mappings. The Rival is a second Listener instance whose weights are frozen in Fashion mode. The classic game's Rival instead learns more slowly.

---

## 6. Backend: modules and execution path

### Backend file map

| File | Role in execution |
|---|---|
| `backend/__main__.py` | Starts Uvicorn for `python -m backend` |
| `backend/main.py` | FastAPI app, static pages, HTTP APIs, health/metrics routes, WebSocket accept/dispatch/cleanup |
| `backend/config.py` | Environment-backed immutable settings, defaults, and range validation |
| `backend/validation.py` | Pydantic command union; strict types, no extra fields, byte limits, command ranges |
| `backend/rate_limit.py` | Thread-safe sliding-window command limiter |
| `backend/observability.py` | JSON logs, request IDs, redaction, security headers, Prometheus metrics, optional OTEL tracing |
| `backend/env.py` | Classic synthetic world: shape/color objects and one-hot features |
| `backend/model.py` | Classic Speaker and Listener architectures; separate from Fashion neural models |
| `backend/lexicon.py` | Sliding-window class/position/symbol counts and consistency statistics for classic mode |
| `backend/trainer.py` | Classic training loop, Listener and Rival updates, metrics, judge state machine, JSONL log |
| `backend/fashion_trainer.py` | Loads Fashion baseline, online batch training, frozen Rival, validation rounds, session artifacts |
| `backend/research.py` | Starts/stops independent Fashion baseline training and returns saved test examples |
| `backend/language_analysis.py` | Lists Fashion web sessions and derives trace metrics and heuristic lenses |
| `backend/transfer_learning.py` | Recent candidate few-shot listener transfer experiment; unverified in this worktree |
| `backend/train.py` | Headless classic-mode training/plot command |

The Fashion model definitions are in `src/babel/agents/neural.py`, not `backend/model.py`. This is a common judge question because both paths are called “Speaker” and “Listener.”

### HTTP routes

- Page routes: `/`, `/game`, `/babel-whispering-dart.html`, `/finale.html`, `/research-lab.html`.
- Research: `GET /api/research/training`, `POST/DELETE /api/research/training`, `GET /api/research/examples/{index}`, `GET /api/research/game-languages`, and `GET /api/research/game-languages/{session_id}`.
- Candidate transfer API: `GET/POST /api/research/transfers` and `GET /api/research/transfers/{transfer_id}`. It must not be claimed as validated until its code is tested and a run completes.
- Health: `/health`, `/health/live`, `/health/ready`, `/health/dependencies`.
- Metrics: `/metrics` in Prometheus exposition format.

There is no application database. Trainer weights live in process memory during a session. JSONL metrics and JSON/PT session artifacts persist on disk. Prometheus counters are process-local unless a Prometheus server scrapes and retains them.

### API versus WebSocket

HTTP request/response fits asking for saved runs, starting a background research job, or retrieving one result. WebSocket fits the game because it stays open while the user sends actions and the server streams rounds/statistics. An executor moves blocking model training off the async event loop. It does not distribute model training to other machines.

### Limits and security controls

Defaults include a 32-WebSocket connection limit, 16,384-byte WebSocket frame maximum, 60 messages per 10 seconds, maximum 500 skip steps, and 30-second operation/request timeouts. Pydantic commands reject wrong types and extra fields. CORS and WebSocket origins must be configured for the actual deployment; in development an empty allowlist has looser behavior. The service has no user authentication. Keep it on a trusted local network unless TLS, origin restrictions, network controls, and an operator are in place.

The HTTP middleware assigns request IDs, adds headers, records latency/exception metrics, and enforces request timeouts. Logs can redact fields that look like passwords, tokens, cookies, and API keys. The Content Security Policy permits inline scripts/styles because the frontend is a single-page inline asset, reducing the strictness of that policy. OpenTelemetry is optional and disabled by default.

---

## 7. Engineering quality, CI/CD, and deployment

### What exists in the repository

- **Unit tests:** pytest covers configuration, discrete message validation, data splits, metrics, model/agent behavior, trainers, rate limiting, and observability.
- **Integration tests:** FastAPI `TestClient` exercises HTTP and WebSocket command flows, disconnect/evolve behavior, origins, readiness, and headers.
- **Model evaluation:** saved run summaries report train/validation curves and an official test result. Slow convergence tests are marked and included in full CI.
- **Not implemented in automation:** browser end-to-end tests and load tests. The visual Canvas client and real proxy/network deployment need separate browser/deployment validation.
- **CI:** `.github/workflows/ci.yml` runs on push and pull request. It installs the web/dev extras; checks dependencies; runs Ruff lint/format, a limited mypy set, Bandit, pytest with coverage, pip-audit, Python package build, and a Docker build.
- **Release packaging:** version tags publish a versioned image to GHCR with SBOM/provenance enabled. The workflow does not deploy that image to a production host.
- **Local containerization:** Dockerfile and Compose files configure a non-root service, local named volume for `runs`, health check, and optional Prometheus/Grafana profile.
- **No production platform:** repository deployment docs explicitly state that there is no configured production hosting target or deployment credential.

CI means the checks run automatically on code changes. CD may publish a versioned artifact. Continuous deployment would install that artifact into a live environment automatically; Babel has no such job configured.

### A concrete container risk to disclose

The current Dockerfile copies `backend/` and `frontend/`, but not `src/babel/` and does not install the project package. `backend/main.py` imports `backend.research`, which imports `sklearn`; `requirements_backend.txt` does not list scikit-learn. The container workflow builds the image but does not launch it for a runtime smoke test. This is a likely image-startup blocker that should be resolved and tested before claiming the container is runnable. The code and CI configuration exist; a successful image build alone does not prove the app starts.

### Reliability is more than “it runs”

Reliable engineering combines reproducible inputs, tested behavior, bounded resource use, safe cleanup, observable failures, persistent evidence, and a deployment procedure with recovery. Babel has meaningful controls in several areas, but still needs browser E2E, a working image startup check, a real host, TLS/origin/auth decisions, and operational ownership before production claims.

---

## 8. Full repository map

### Research package (`src/babel/`)

| Path | Purpose and place in flow |
|---|---|
| `config.py` | Dataclass configs and validation for synthetic/tabular experiments |
| `types.py` | Batch/protocol types and discrete message ID assertions |
| `seeds.py` | Independent reproducible random streams |
| `env.py` | Small synthetic environment abstraction |
| `datasets/synthetic.py` | Rule-generated worlds and held-out synthetic splits |
| `datasets/tabular.py` | Car Evaluation and Congressional Voting Record loaders |
| `datasets/vision.py` | Fashion-MNIST IDX download/cache and image/label parsing |
| `preprocessing.py` | Train-only one-hot encoding, StandardScaler and PCA |
| `split_guard.py` | Persisted stratified/held-out splits with hash and overlap checks |
| `agents/tabular.py` | Tabular Speaker/Listener policies |
| `agents/neural.py` | Fashion and experiment neural Speaker/Listener, objectives, evaluation, checkpoint serialization |
| `train.py` | Synthetic/tabular and neural training orchestration; records artifacts |
| `tabular_experiment.py` | Prepares categorical data for controlled tabular experiments |
| `baselines.py` | Classical VQ/tree and related comparison baselines |
| `metrics.py` | Classification, entropy, MI, ambiguity, synonymy, PosDis, TopSim, dialect metrics |
| `experiments.py` | YAML-manifest runners for rate/accuracy, grammar, dialect, and ablation studies |
| `store.py` | Run directory, config, metrics, predictions, and checkpoint persistence |
| `reporting.py` | Programmatic Markdown results rendering |
| `data_cards.py` | Dataset provenance/data-card outputs |
| `cli.py` | `babel` command-line entry point |
| `ui/app.py` | Streamlit artifact/results viewer, not the FastAPI game |
| `ui/loader.py` | Loads summaries, checkpoints, and predictions for the viewer |
| `ui/components/stage_svg.py` | SVG representation for synthetic object stages |

### Frontend pages

- `frontend/intro.html`: entry page; its primary link selects Fashion mode.
- `frontend/babel-whispering-dart.html`: single-file Canvas game, Web Audio, mode selection, WebSocket adapter and fallback behavior.
- `frontend/research-lab.html`: scripted island game plus API-driven saved-language analysis and candidate transfer controls.
- `frontend/finale.html`: ending page.

### Project/operations files

- `pyproject.toml`: package metadata, dependencies, extras, entry points, test/lint/type-check settings.
- `requirements_backend.txt`: container-oriented server dependencies; currently omits imports noted in the Docker risk above.
- `.env.example`, `backend/config.py`: runtime environment configuration.
- `.github/workflows/ci.yml`: quality/test/package/container automation and tag-based GHCR publication.
- `Dockerfile`, `docker-compose.yml`, `docker-compose.monitoring.yml`: local container and monitoring stack.
- `monitoring/prometheus.yml`, `monitoring/alerts.yml`, `monitoring/grafana/`: scrape target, alert rules, dashboard provisioning.
- `docs/ARCHITECTURE.md`, `TECHNICAL_DECISIONS.md`, `TESTING.md`, `DEPLOYMENT.md`, `OBSERVABILITY.md`, `results.md`: design and evidence documents. Verify claims against active source because docs may describe a broader or older architecture.
- `configs/*.yaml`: experiment manifests for Fashion rate/accuracy, Congress voting, synthetic/Car Evaluation grammar, dialect comparisons, held-out attributes, and objective ablations.
- `scripts/benchmark.py`: trainer performance benchmark.
- `tests/`: unit, integration, security, reliability, and slow acceptance coverage.

---

## 9. Judge-ready presentation narrative

The slide deck is designed for a short technical presentation. Speak to one point per slide; use this deeper guide for challenges.

| Slide | What to say | Likely challenge and answer |
|---|---|---|
| 1. Can agents coordinate with no human words? | State the research question and task. | **Is this a real language?** It is a learned discrete code for a classification task, not natural language. |
| 2. A 2-symbol channel turns pixels into a shared task | Trace image → 32 features → two IDs → class. | **Does the Listener see pixels?** No. Its model accepts only integer symbol IDs. |
| 3. Babel has two execution paths | Separate web game, classic mode, Fashion mode, experiment package. | **Are all results from one model?** No. Classic uses another model and synthetic objects. |
| 4. We reduce each image from 784 to 32 | Explain image dimensions, split, scaling, PCA, no leakage. | **Why only 32 features?** To reduce compute/input size; the compression retains 75.15% of measured variance in this run. |
| 5. The models learn roles, not words | Explain architecture and discrete bottleneck. | **Are symbol 5 and 2 words?** No, they are arbitrary category IDs. |
| 6. Listener gets cross-entropy; Speaker gets reward | Explain the two update signals and baseline/entropy. | **Why different losses?** CE differentiates through class logits; sampled discrete actions need a policy-gradient signal for the Speaker. |
| 7. WebSockets keep the game responsive | Trace command parser, executor, trainer, response, files. | **Why WebSocket?** The session is interactive and streams repeated events. |
| 8. Fashion and classic are different modes | State what the current intro uses and how classic differs. | **Is the rival trained?** Fashion Rival is frozen. Classic Rival learns at a much smaller LR. |
| 9. The Lab measures code structure | Give actual metrics and proxy limitations. | **Does the Arabic score rate Arabic?** No. It is an internal feature-weighted heuristic over Babel traces. |
| 10. The saved baseline gets 81.27% on test | Show exact test accuracy and macro-F1 with split. | **Is that language ability?** It is image-classification accuracy through the learned channel. |
| 11. CI checks code; production deployment remains open | Mention pytest/CI/Docker/monitoring and the unverified container risk. | **Is it deployed?** No production host is configured. CI publishes the release image on version tags. |
| 12. The next test is transfer to a fresh listener | Describe the candidate experiment, then disclose it is unverified. | **Do you already have transfer results?** No. The current candidate code has not been run or validated. |
| 13. State the bounded conclusion | End with what exists and the next scientific test. | **What is the strongest claim?** A reproducible discrete communication system was trained on a real image dataset and integrated into an interactive app, with the recorded test result. |

### Opening script

“Babel asks whether two agents can coordinate through a tiny communication channel without being assigned human words. In our Fashion-MNIST experiment, one neural network sees a compressed clothing image and sends two symbol IDs. A second network receives only those IDs and predicts the clothing class. We trained the pair on a real dataset, measured the complete channel on a held-out test set, and connected the models to a live web game. I’ll show how the data, learning objective, and application fit together, then I’ll separate what the current results prove from what remains a research question.”

### Closing script

“The current result is an end-to-end learned code that supports Fashion-MNIST classification through a discrete two-symbol channel, with 81.27% accuracy on the recorded official test set. Our next research step is to measure transfer to a fresh listener across repeated seeds, followed by controlled human learning and true multi-generation transmission experiments. Babel gives us the working system to ask those questions; it does not yet answer all of them.”

---

## 10. Technical defense questions

### Research and model questions

**1. What problem does Babel investigate?**  
It studies whether task-solving agents can learn to communicate through a discrete symbolic channel. The Fashion task uses messages to transmit enough information to identify a clothing class.  
*Simpler:* Can a sender and receiver invent a useful code?  
*Code:* `src/babel/agents/neural.py`, `backend/fashion_trainer.py`.  
*Follow-up:* How would you test if that code has reusable compositional structure?

**2. What is a model, and what is an agent?**  
A model is the learned function and its weights. An agent is the participant that uses the model in a role and interacts with the task. The Speaker model maps image features to symbol distributions; the Speaker agent uses it to send a message.  
*Simpler:* Model = learned machinery; agent = task participant using that machinery.  
*Code:* `src/babel/agents/neural.py`.  
*Follow-up:* Could two agents share weights? Yes, but Babel assigns separate role-specific models here.

**3. How many models did you train?**  
The baseline has two trainable neural networks: Speaker and Listener. The Fashion game copies the Listener to create a frozen Rival. The Rival is not a third independently trained network. The scaler and PCA are fitted transformations, not neural models.  
*Code:* baseline `checkpoint.pt`; `backend/fashion_trainer.py`.  
*Follow-up:* Does the Rival ever change? Its weights remain frozen, though its measured accuracy can change when the Speaker’s messages change.

**4. Is this reinforcement learning?**  
The Speaker uses REINFORCE, a policy-gradient algorithm that adjusts sampled messages using reward. The Listener uses supervised cross-entropy. The task is a one-step reward setup rather than long-horizon reinforcement learning with trajectories.  
*Simpler:* The sender learns from reward; the receiver learns from labeled answers.  
*Code:* `src/babel/agents/neural.py`.  
*Follow-up:* Why is REINFORCE needed? Sampling discrete IDs prevents ordinary gradients from passing through the sampled action.

**5. Did the agents get human words?**  
No. They select IDs from a vocabulary of 16 symbols. We know the intended class labels for training and evaluation, but the symbols have no preset human-language meanings.  
*Code:* `NeuralSpeaker`, `NeuralListener`, saved config.  
*Follow-up:* Are IDs interpretable? Only by their empirical association with classes and message positions.

**6. Is the system fully unsupervised?**  
No. Listener training uses known Fashion labels, and the Speaker receives reward derived from the Listener’s correct-class probability. The agents do not receive natural-language descriptions for the symbols.  
*Follow-up:* What is emergent? The mapping between inputs and discrete symbols is learned, while the task and architecture are specified.

**7. What is the Rival?**  
Fashion mode starts it as a copy of the baseline Listener and freezes its weights. It provides a fixed model reference while the live pair evolves. In classic mode the Rival is initialized separately and learns at a much smaller learning rate.  
*Code:* `backend/fashion_trainer.py`; `backend/trainer.py`.  
*Follow-up:* Is it a controlled scientific comparison? It is a useful reference, but a rigorous experiment should specify identical message samples and evaluation protocols.

### Data and evaluation questions

**8. Which dataset did you use?**  
Fashion-MNIST, 70,000 grayscale 28×28 clothing images across ten classes. The recorded baseline uses 60,000 official training images and the official 10,000-image test portion.  
*Code:* `src/babel/datasets/vision.py`, artifact summary.  
*Follow-up:* Are Arabic or Mandarin datasets included? No.

**9. Why use PCA?**  
The flattened image has 784 pixel features. The saved pipeline standardizes training pixels and keeps 32 principal components. This reduces model input size and compute. It retained 75.15% of training variance in this run, so it also discards some information.  
*Follow-up:* Could PCA remove class-relevant detail? Yes; compare against raw pixels or other representations in a controlled ablation.

**10. How did you prevent data leakage?**  
The official test set remains separate. The scaler and PCA fit only on training rows; validation and test use transform only. The split is stratified and its indices are hash-checked.  
*Code:* `backend/research.py`, `src/babel/preprocessing.py`, `src/babel/split_guard.py`.  
*Follow-up:* Do the live game metrics use the test set? No. The game samples validation rounds and reports rolling training-batch metrics.

**11. What does 81.27% mean?**  
It is the fraction of the 10,000 official test examples for which the deterministic Speaker→two-symbol message→Listener path predicts the correct class. Macro-F1 is 80.59%.  
*Code:* saved Fashion summary and `src/babel/train.py`.  
*Follow-up:* Does this prove people can decode the messages? No.

**12. What’s the difference between validation and test?**  
Validation is used to monitor/select design choices during development. The official test set is held back for final evaluation after those choices. Train metrics measure data used to fit weights.  
*Follow-up:* Could repeatedly inspecting test scores cause leakage? Yes; that is why the test set should be reserved.

**13. Why report macro-F1?**  
Accuracy weights every example. Macro-F1 computes F1 per class and averages classes equally, so class-specific weaknesses receive more visibility.  
*Follow-up:* Why is it lower than accuracy here? Different class balance and precision/recall behavior affect F1.

### Model and learning questions

**14. Walk through a message.**  
The image becomes a 32-value PCA vector. The Speaker outputs two 16-way logits, then samples an ID at each position. The Listener embeds the IDs, concatenates the embeddings, applies its MLP, and outputs ten class logits.  
*Follow-up:* Is the second Fashion symbol conditioned on the first? No. Both heads use the shared image representation. Classic mode is autoregressive.

**15. What is cross-entropy?**  
It penalizes the Listener when it assigns low probability to the correct class: `−log p(correct class)`. A confident correct prediction gives a small loss.  
*Follow-up:* What receives its gradient? The Listener’s weights.

**16. What is the REINFORCE baseline?**  
The training loop tracks an exponential moving average of reward and subtracts it from the current reward. That creates an advantage signal that reduces gradient variance.  
*Follow-up:* Does the baseline make the classifier better by itself? No; it stabilizes the policy-gradient estimate.

**17. What is an entropy bonus?**  
It rewards a policy for keeping some uncertainty over possible symbols, which encourages exploration. Its weight decays during baseline training.  
*Follow-up:* What if it is too large? The Speaker may keep randomizing instead of settling into useful messages.

**18. What is an epoch?**  
One pass through the selected training set in batches. Twenty epochs means the baseline reused the 51,000 training examples across 20 passes.  
*Follow-up:* Does 20 epochs mean 20 models? No, it means repeated updates to the same pair of networks.

**19. What does “pretrained” mean in this app?**  
The game loads the project’s own saved 20-epoch Fashion-MNIST checkpoint. It is not an externally pretrained foundation or ImageNet model. The live-game counter starts at zero additional updates.  
*Code:* `backend/fashion_trainer.py`.  
*Follow-up:* Does a new session continue the previous session? No, it reloads the fixed baseline.

### Backend and engineering questions

**20. Why use FastAPI?**  
It provides HTTP routing, WebSocket support, middleware, validation integration, and an async server that fits the interactive backend. The repository runs it with Uvicorn.  
*Code:* `backend/main.py`, `backend/__main__.py`.  
*Follow-up:* Is the model served as a separate service? No, model code runs in the backend process.

**21. Why WebSockets?**  
The browser sends actions while the server returns rounds and statistics over a persistent connection. Evolve streams updates without creating a new HTTP request for each frame.  
*Follow-up:* What if the socket disconnects? The handler cancels Evolve, closes the trainer, and releases its slot.

**22. Why use an executor?**  
PyTorch training is blocking work. The WebSocket handler delegates it to a thread executor so the async event loop can continue servicing socket operations. A trainer lock protects state.  
*Follow-up:* Does this scale model training horizontally? No. It is local thread offloading, not distributed training.

**23. How are commands validated?**  
The parser checks byte size and UTF-8/JSON, then validates a discriminated Pydantic schema. Commands restrict fields and value ranges, and skip steps are capped by settings.  
*Code:* `backend/validation.py`.  
*Follow-up:* Why forbid extra fields? It reduces ambiguity and rejects unexpected input.

**24. How are runs saved?**  
Classic sessions write JSONL logs. Fashion sessions write `checkpoint.pt`, `summary.json`, and `metrics.jsonl` under a per-session directory. The wider research package saves config, metrics, predictions, and checkpoints under run directories.  
*Follow-up:* Is there a database? No.

**25. What is tested?**  
Pytest covers units and FastAPI HTTP/WebSocket integration, reliability, security, model behavior, and split/metric logic. CI runs the full suite. Browser E2E and load tests are documented as gaps.  
*Follow-up:* Have you run tests for the new transfer code? No; it is not yet verified and has no demonstrated output.

**26. Does Babel have CI/CD?**  
It has GitHub Actions CI on pushes and pull requests for linting, type checks on a subset, Bandit, pytest/coverage, pip-audit, package build, and container build. Version tags publish an image to GHCR. There is no configured production deployment job or hosting target.  
*Follow-up:* Is publishing an image deployment? No; it creates a release artifact.

**27. Does Docker work?**  
The repository has a Dockerfile and CI image-build job, but code inspection found a likely startup issue: the image omits `src/babel` and the backend requirements omit scikit-learn even though backend imports use both. The CI job builds the image but does not run a startup smoke test. I would verify and fix that before claiming the container works.  
*Follow-up:* What proves runtime readiness? Start the image and check `/health/ready` plus a Fashion WebSocket session.

**28. Is the app production-ready?**  
It has validation, limits, health checks, logs, metrics, and tests. It lacks a configured production host, deployment automation, authentication, and verified container startup; browser E2E and operational processes also remain. So I would call it an engineered project prototype, not a production service.  
*Follow-up:* What would you implement first? Fix container dependencies and add container runtime integration tests, then select deployment/security requirements.

### Research and limitation questions

**29. Does the project measure Arabic or Mandarin difficulty?**  
No. Its current proxy scores combine Babel message ambiguity, regularity, vocabulary load, and length. The project does not model all the proposed language properties or test human learners.  
*Follow-up:* What would be needed? Explicit controlled structures, real-language reference data where justified, and human-subject methods for human claims.

**30. Does Babel test language extinction?**  
The Research Lab’s local island game decays word strengths through scripted random rules. It does not transfer agent-learned languages to new generations. The actual AI experiment is a proposal.  
*Follow-up:* How would you implement it? Freeze a generation’s speaker, train a fresh receiver only from transmitted examples, remove the old pair, and measure communication on held-out meanings across handoffs.

**31. Is compositionality demonstrated because messages have two symbols?**  
No. Length two only creates an opportunity for structure. Compositionality needs tests showing message parts map to reusable attributes and that held-out combinations generalize. The research package has PosDis and held-out grammar experiments; their results vary and some are poor.  
*Follow-up:* What is a strong test? Hold out combinations during training and measure exact and per-attribute accuracy on those combinations.

**32. What would the new-listener experiment add?**  
It would ask how accuracy changes as a fresh listener receives more labeled messages from a saved Speaker. It should use multiple seeds, a held-out evaluation set, a fixed optimizer-step budget, and compare against the saved listener and majority baseline. Current candidate code describes this design but must be validated before results are claimed.  
*Follow-up:* Is label-supervised transfer the same as dialogue learning? No. The labels explicitly teach the mapping.

---

## 11. Rehearsal checklist

Before the panel, practice explaining these without looking:

1. What the two-symbol bottleneck is and what it prevents the Listener from seeing.
2. Why 784 pixel values become 32 components and which split fitted PCA.
3. Why Listener CE and Speaker REINFORCE are different.
4. What 81.27% measures and which 10,000 images formed its denominator.
5. Why the main game's Fashion counter can start at zero despite a trained checkpoint.
6. How Fashion and classic modes differ.
7. Which Research Lab measures are calculations and which are heuristic scores.
8. Why the game’s scripted “generations” are not the survival experiment.
9. Which tests and CI jobs actually exist, and why no production deployment is configured.
10. The known Docker startup risk and what check would resolve it.

If a result or feature is not in the artifacts or source, say so directly. A precise limitation usually strengthens a technical defense because it shows that you know what the evidence can support.

---

## Repository references used

The guide was checked against active code and saved artifacts, especially `backend/main.py`, `backend/fashion_trainer.py`, `backend/model.py`, `backend/trainer.py`, `backend/validation.py`, `backend/config.py`, `backend/research.py`, `backend/language_analysis.py`, `backend/transfer_learning.py`, `src/babel/agents/neural.py`, `src/babel/datasets/vision.py`, `src/babel/preprocessing.py`, `src/babel/split_guard.py`, `src/babel/metrics.py`, `src/babel/train.py`, `frontend/intro.html`, `frontend/babel-whispering-dart.html`, `frontend/research-lab.html`, the Fashion-MNIST saved run summary/config, tests, CI, Docker/Compose, and operations documentation.
