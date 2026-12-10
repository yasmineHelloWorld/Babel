"""Few-shot transfer experiments for Babel's saved Fashion-MNIST languages."""

from __future__ import annotations

import hashlib
import json
import re
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from babel.agents.neural import NeuralListener, NeuralSpeaker

from .fashion_trainer import ARTIFACT_DIR

SESSION_ID = re.compile(r"fashion_mnist_game_[0-9]{8}T[0-9]{6}_[0-9]{6}Z_[a-f0-9]{8}\Z")
TRANSFER_ID = re.compile(r"transfer_[a-f0-9]{12}\Z")
EXAMPLE_BUDGETS = (25, 50, 100, 250, 500, 1000)
TRAINING_STEPS_PER_BUDGET = 100
BATCH_SIZE = 64

_lock = threading.Lock()
_jobs: dict[str, dict] = {}
_active_job: str | None = None


def list_transfers(log_dir: Path) -> list[dict]:
    root = Path(log_dir) / "language_transfer"
    runs = []
    for path in root.glob("transfer_*/summary.json"):
        try:
            summary = json.loads(path.read_text(encoding="utf-8"))
            if TRANSFER_ID.fullmatch(summary.get("id", "")):
                runs.append(summary)
        except (OSError, ValueError, TypeError):
            continue
    runs.sort(key=lambda item: item.get("created_at", ""), reverse=True)
    return runs[:20]


def get_transfer(log_dir: Path, transfer_id: str) -> dict:
    if not TRANSFER_ID.fullmatch(transfer_id):
        raise ValueError("Invalid transfer experiment identifier")
    with _lock:
        if transfer_id in _jobs:
            return _public(_jobs[transfer_id])
    path = Path(log_dir) / "language_transfer" / transfer_id / "summary.json"
    if not path.is_file():
        raise FileNotFoundError("That transfer experiment was not found")
    return json.loads(path.read_text(encoding="utf-8"))


def start_transfer(log_dir: Path, session_id: str, seed: int = 17, replicates: int = 3) -> dict:
    global _active_job
    if not SESSION_ID.fullmatch(session_id):
        raise ValueError("Choose a valid saved Fashion-MNIST game session")
    if not 0 <= seed <= 2**31 - 1:
        raise ValueError("Seed must be a nonnegative 32-bit integer")
    if not 1 <= replicates <= 5 or seed + replicates - 1 > 2**31 - 1:
        raise ValueError("Replicates must be 1..5 and fit within the 32-bit seed range")
    source_dir = Path(log_dir) / "fashion_game_sessions" / session_id
    if not (source_dir / "checkpoint.pt").is_file():
        raise FileNotFoundError("The selected game session has no saved model checkpoint")
    with _lock:
        if _active_job is not None and _jobs.get(_active_job, {}).get("state") in {
            "queued", "preparing", "training"
        }:
            raise RuntimeError("A language-transfer experiment is already running")
        transfer_id = f"transfer_{uuid.uuid4().hex[:12]}"
        _jobs[transfer_id] = {
            "id": transfer_id,
            "state": "queued",
            "message": "Preparing the saved speaker and Fashion-MNIST splits",
            "source_session_id": session_id,
            "seed": seed,
            "replicates": replicates,
            "progress": 0.0,
            "curve": [],
        }
        _active_job = transfer_id
    thread = threading.Thread(
        target=_run,
        args=(Path(log_dir), transfer_id, session_id, seed, replicates),
        daemon=True,
    )
    thread.start()
    with _lock:
        return _public(_jobs[transfer_id])


def _public(job: dict) -> dict:
    return {key: value for key, value in job.items() if key != "error_detail"}


def _update(transfer_id: str, **changes) -> None:
    with _lock:
        if transfer_id in _jobs:
            _jobs[transfer_id].update(changes)


def _accuracy(listener: NeuralListener, messages: np.ndarray, labels: np.ndarray) -> tuple[float, float]:
    confusion = np.zeros((10, 10), dtype=np.int64)
    listener.eval()
    with torch.no_grad():
        for start in range(0, len(labels), 512):
            end = start + 512
            x = torch.from_numpy(messages[start:end].astype(np.int64, copy=False))
            y = labels[start:end]
            pred = listener.forward_logits(x)[0].argmax(dim=-1).cpu().numpy()
            np.add.at(confusion, (y, pred), 1)
    correct = int(np.trace(confusion))
    class_total = confusion.sum(axis=1)
    active = class_total > 0
    f1_values = []
    for label in np.flatnonzero(active):
        tp = confusion[label, label]
        denominator = 2 * tp + confusion[:, label].sum() - tp + confusion[label, :].sum() - tp
        f1_values.append((2 * tp / denominator) if denominator else 0.0)
    macro_f1 = float(np.mean(f1_values)) if f1_values else 0.0
    return correct / len(labels), macro_f1


def _run(log_dir: Path, transfer_id: str, session_id: str, seed: int, replicates: int) -> None:
    global _active_job
    try:
        _update(transfer_id, state="preparing", message="Loading the selected game speaker and held-out data")
        artifact_data = ARTIFACT_DIR / "online_game_data.npz"
        source_checkpoint = log_dir / "fashion_game_sessions" / session_id / "checkpoint.pt"
        if not artifact_data.is_file():
            raise FileNotFoundError("The prepared Fashion-MNIST training and validation data are missing")
        with np.load(artifact_data, allow_pickle=False) as data:
            train_x = np.asarray(data["train_features"], dtype=np.float32)
            train_y = np.asarray(data["train_labels"], dtype=np.int64)
            validation_x = np.asarray(data["validation_features"], dtype=np.float32)
            validation_y = np.asarray(data["validation_labels"], dtype=np.int64)

        source = torch.load(source_checkpoint, map_location="cpu", weights_only=True)
        checkpoint_hash = hashlib.sha256(source_checkpoint.read_bytes()).hexdigest()
        speaker = NeuralSpeaker(**source["speaker_meta"], seed=seed)
        speaker.load_state_dict(source["speaker_state"])
        source_listener = NeuralListener(**source["listener_meta"], seed=seed + 1)
        source_listener.load_state_dict(source["listener_state"])

        train_messages = speaker.act(train_x, deterministic=True).astype(np.int64, copy=False)
        validation_messages = speaker.act(validation_x, deterministic=True).astype(np.int64, copy=False)
        source_accuracy, source_macro_f1 = _accuracy(source_listener, validation_messages, validation_y)
        majority_class = int(np.bincount(train_y, minlength=10).argmax())
        majority_accuracy = float(np.mean(validation_y == majority_class))
        if len(train_y) < EXAMPLE_BUDGETS[-1]:
            raise ValueError("The available training split is smaller than the largest teaching set")

        all_runs = []
        _update(transfer_id, state="training", message=f"Training fresh listeners across {replicates} random seeds")
        points_per_seed = len(EXAMPLE_BUDGETS) + 1
        for replicate in range(replicates):
            run_seed = seed + replicate
            rng = np.random.default_rng(run_seed)
            order = rng.permutation(len(train_y))
            curve = []
            torch.manual_seed(run_seed)
            untrained_listener = NeuralListener(**source["listener_meta"], seed=run_seed)
            zero_accuracy, zero_macro_f1 = _accuracy(
                untrained_listener, validation_messages, validation_y
            )
            curve.append({
                "teaching_examples": 0, "optimizer_steps": 0,
                "validation_accuracy": zero_accuracy, "validation_macro_f1": zero_macro_f1,
            })
            for index, budget in enumerate(EXAMPLE_BUDGETS):
                torch.manual_seed(run_seed)
                learner = NeuralListener(**source["listener_meta"], seed=run_seed)
                optimizer = torch.optim.Adam(learner.parameters(), lr=0.003)
                chosen = order[:budget]
                learner.train()
                for _ in range(TRAINING_STEPS_PER_BUDGET):
                    batch = rng.choice(chosen, size=BATCH_SIZE, replace=True)
                    messages = torch.from_numpy(train_messages[batch])
                    labels = torch.from_numpy(train_y[batch])
                    loss = F.cross_entropy(learner.forward_logits(messages)[0], labels)
                    optimizer.zero_grad()
                    loss.backward()
                    optimizer.step()
                accuracy, macro_f1 = _accuracy(learner, validation_messages, validation_y)
                curve.append({
                    "teaching_examples": budget,
                    "optimizer_steps": TRAINING_STEPS_PER_BUDGET,
                    "validation_accuracy": accuracy,
                    "validation_macro_f1": macro_f1,
                })
                done = replicate * points_per_seed + index + 2
                _update(
                    transfer_id,
                    progress=done / (replicates * points_per_seed),
                    message=f"Seed {run_seed}: evaluated {budget:,} teaching examples",
                )
            reached_for_seed = next(
                (row["teaching_examples"] for row in curve if row["validation_accuracy"] >= 0.70),
                None,
            )
            all_runs.append({"seed": run_seed, "curve": curve, "examples_to_target": reached_for_seed})

        budgets = (0, *EXAMPLE_BUDGETS)
        aggregate_curve = []
        for point_index, budget in enumerate(budgets):
            rows = [run["curve"][point_index] for run in all_runs]
            accuracies = [row["validation_accuracy"] for row in rows]
            f1_scores = [row["validation_macro_f1"] for row in rows]
            aggregate_curve.append({
                "teaching_examples": budget,
                "optimizer_steps": rows[0]["optimizer_steps"],
                "validation_accuracy": float(np.mean(accuracies)),
                "accuracy_min": float(np.min(accuracies)),
                "accuracy_max": float(np.max(accuracies)),
                "validation_macro_f1": float(np.mean(f1_scores)),
            })

        threshold = 0.70
        reached = next(
            (row["teaching_examples"] for row in aggregate_curve if row["validation_accuracy"] >= threshold),
            None,
        )
        created_at = datetime.now(timezone.utc).isoformat()
        result = {
            "id": transfer_id,
            "state": "completed",
            "created_at": created_at,
            "dataset": "Fashion-MNIST",
            "source_session_id": session_id,
            "source_checkpoint_sha256": checkpoint_hash,
            "seed": seed,
            "replicates": replicates,
            "speaker_messages": "deterministic argmax messages from the selected game session's saved speaker",
            "teaching_split_rows": int(len(train_y)),
            "held_out_validation_rows": int(len(validation_y)),
            "vocabulary_size": int(speaker.vocab_size),
            "message_length": int(speaker.message_length),
            "optimizer_steps_per_budget": TRAINING_STEPS_PER_BUDGET,
            "optimizer": "Adam, learning rate 0.003, batch size 64, cross-entropy",
            "target_accuracy": threshold,
            "examples_to_target": reached,
            "majority_baseline_accuracy": majority_accuracy,
            "saved_game_listener_accuracy": source_accuracy,
            "source_listener_macro_f1": source_macro_f1,
            "curve": aggregate_curve,
            "individual_runs": all_runs,
            "method": (
                "Each budget uses a fresh listener with the same architecture. Repeated runs use "
                "consecutive seeds, independent training-example permutations, and matching initial "
                "weights across budgets within each seed. "
                "Teaching messages are generated by the selected saved speaker from the training split; "
                "the original labels provide supervision. The held-out validation split is used only "
                "for evaluation. Each listener receives the same 100 optimizer updates with batch "
                "size 64; examples are sampled with replacement from its nested teaching subset. "
                "This holds update count constant while increasing the number of distinct examples. The "
                "reported curve averages validation accuracy and macro F1 over replicates and shows "
                "the accuracy range. "
                "Messages use deterministic argmax decoding. This is supervised few-shot transfer, "
                "not human learning or multi-generation language transmission."
            ),
        }
        out_dir = log_dir / "language_transfer" / transfer_id
        out_dir.mkdir(parents=True, exist_ok=False)
        (out_dir / "summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        _update(transfer_id, **result, message="Transfer experiment complete", progress=1.0)
    except Exception as exc:  # persist a user-readable failure state for asynchronous jobs
        _update(transfer_id, state="failed", message=f"Transfer experiment failed: {exc}", error_detail=repr(exc))
    finally:
        with _lock:
            if _active_job == transfer_id:
                _active_job = None
