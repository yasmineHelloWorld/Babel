"""Background real-data experiments exposed to the Research Lab UI."""

from __future__ import annotations

import hashlib
import json
import threading
import uuid
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

from babel.agents.neural import NeuralTrainingConfig
from babel.datasets.vision import load_fashion_mnist
from babel.metrics import compute_classification_metrics
from babel.preprocessing import prepare_vision_pca_data
from babel.split_guard import DataSplit
from babel.train import train_neural_run

_lock = threading.Lock()
_job: dict | None = None
_stop = threading.Event()


def public_job() -> dict:
    with _lock:
        if _job is None:
            latest_runs = _saved_run_summaries()
            if latest_runs:
                summary_path = latest_runs[0]
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                return {
                    "state": "completed",
                    "dataset": "Fashion-MNIST",
                    "message": "Latest saved real-data training run",
                    "progress": 1.0,
                    "history": summary.get("history", []),
                    "results": summary,
                    "run_dir": str(summary_path.parent),
                }
            return {"state": "idle"}
        return {key: value for key, value in _job.items() if key != "error_detail"}


def start_training(options: dict) -> dict:
    global _job
    with _lock:
        if _job and _job["state"] in {"queued", "downloading", "preparing", "training"}:
            raise RuntimeError("A research training run is already active.")
        _stop.clear()
        job_id = uuid.uuid4().hex[:12]
        _job = {
            "id": job_id,
            "state": "queued",
            "dataset": "Fashion-MNIST",
            "message": "Queued real-data training run",
            "epoch": 0,
            "epochs": options["epochs"],
            "progress": 0.0,
            "history": [],
            "options": options,
        }
    threading.Thread(target=_run_training, args=(job_id, options), daemon=True).start()
    return public_job()


def stop_training() -> dict:
    with _lock:
        if _job and _job["state"] in {"queued", "downloading", "preparing", "training"}:
            _stop.set()
            _job["message"] = "Stop requested; finishing the current epoch and saving the model"
    return public_job()


def latest_test_example(index: int) -> dict:
    """Return a saved Fashion-MNIST test image and the trained channel's prediction."""
    if not 0 <= index < 40:
        raise IndexError("Example index must be between 0 and 39")
    run_dirs = sorted(
        [
            *Path("runs").glob("fashion_mnist_research_lab_seed-*"),
            *Path("artifacts/fashion_mnist").glob("fashion_mnist_research_lab_seed-*"),
        ],
        key=lambda item: item.stat().st_mtime,
        reverse=True,
    )
    for run_dir in run_dirs:
        examples_path = run_dir / "test_examples.npz"
        summary_path = run_dir / "summary.json"
        if not examples_path.is_file() or not summary_path.is_file():
            continue
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
        with np.load(examples_path, allow_pickle=False) as examples:
            pixels = np.asarray(examples["images"][index], dtype=np.float32)
            truth = int(examples["labels"][index])
            prediction = int(examples["predictions"][index])
            message = np.asarray(examples["messages"][index], dtype=np.int64).tolist()
        return {
            "index": index,
            "image": np.rint(np.clip(pixels, 0.0, 1.0) * 255).astype(np.uint8).tolist(),
            "true_label": summary["class_names"][truth],
            "predicted_label": summary["class_names"][prediction],
            "message": message,
            "correct": truth == prediction,
            "run_name": run_dir.name,
        }
    raise FileNotFoundError("No saved Fashion-MNIST test examples are available yet")


def _saved_run_summaries() -> list[Path]:
    candidates = [
        *Path("runs").glob("fashion_mnist_research_lab_seed-*/summary.json"),
        *Path("artifacts/fashion_mnist").glob("fashion_mnist_research_lab_seed-*/summary.json"),
    ]
    return sorted(candidates, key=lambda item: item.stat().st_mtime, reverse=True)


def _update(job_id: str, **changes) -> None:
    with _lock:
        if _job and _job["id"] == job_id:
            _job.update(changes)


def _run_training(job_id: str, options: dict) -> None:
    try:
        _update(
            job_id,
            state="downloading",
            message="Loading Fashion-MNIST from the official dataset source",
        )
        dataset = load_fashion_mnist("data", download=True)
        official_train = dataset.official_train_count
        split = _get_official_split(dataset.labels, official_train, options)
        _update(
            job_id,
            state="preparing",
            message="Fitting scaler and PCA on training images only; official test set stays untouched",
            samples={
                "train": len(split.train),
                "validation": len(split.validation),
                "test": len(split.test),
            },
        )
        prepared = prepare_vision_pca_data(
            dataset.features,
            dataset.labels,
            split,
            n_components=32,
            seed=options["seed"],
        )
        _update(
            job_id,
            state="training",
            message="Training the neural Speaker and Listener on real Fashion-MNIST images",
        )

        def on_epoch(metrics: dict) -> None:
            history = public_job().get("history", [])
            history.append(
                {
                    key: value.item() if isinstance(value, np.generic) else value
                    for key, value in metrics.items()
                }
            )
            _update(
                job_id,
                state="training",
                epoch=int(metrics["epoch"]),
                progress=float(metrics["epoch"]) / options["epochs"],
                message=f"Epoch {metrics['epoch']} of {options['epochs']} · validation accuracy {metrics.get('val_accuracy', 0):.1%}",
                history=history,
            )

        result = train_neural_run(
            run_name="fashion_mnist_research_lab",
            train_features=prepared.train_features,
            train_labels=prepared.train_labels,
            val_features=prepared.validation_features,
            val_labels=prepared.validation_labels,
            test_features=prepared.test_features,
            test_labels=prepared.test_labels,
            target_cardinalities=(10,),
            config=NeuralTrainingConfig(
                vocab_size=options["vocab_size"],
                message_length=options["message_length"],
                hidden_dim=64,
                embed_dim=32,
                listener_mode="holistic",
                training_mode="hybrid_ce",
                epochs=options["epochs"],
                batch_size=128,
                speaker_lr=0.003,
                listener_lr=0.005,
                entropy_bonus=0.02,
                baseline_ema=0.05,
                log_every=1,
            ),
            seed=options["seed"],
            runs_dir="runs",
            metadata={
                "dataset": "fashion_mnist",
                "dataset_source": dataset.source_url,
                "dataset_rows": len(dataset.labels),
                "official_test_set": True,
                "message_length": options["message_length"],
                "vocab_size": options["vocab_size"],
                "pca_components": 32,
                "pca_explained_variance": prepared.explained_variance_ratio_sum,
                "split_sha256": split.sha256,
            },
            metrics_callback=on_epoch,
            stop_requested=_stop.is_set,
        )
        test_eval = result["test_eval"]
        classification = compute_classification_metrics(
            prepared.test_labels,
            test_eval["preds"][:, 0],
            test_eval["probs"][0],
            labels=list(range(10)),
        )
        run_dir = Path(result["run_dir"])
        summary = {
            "dataset": "Fashion-MNIST",
            "dataset_source": dataset.source_url,
            "selected_official_training_pool": options["training_samples"],
            "message_length": options["message_length"],
            "vocab_size": options["vocab_size"],
            "train_rows": len(prepared.train_labels),
            "validation_rows": len(prepared.validation_labels),
            "official_test_rows": len(prepared.test_labels),
            "split_sha256": split.sha256,
            "class_names": list(dataset.label_names),
            "test_accuracy": classification["accuracy"],
            "test_macro_f1": classification["f1_macro"],
            "pca_components": 32,
            "pca_explained_variance": prepared.explained_variance_ratio_sum,
            "checkpoint": "checkpoint.pt",
            "history": result["history"],
            "test_examples": 40,
        }
        (run_dir / "summary.json").write_text(
            json.dumps(summary, indent=2) + "\n", encoding="utf-8"
        )
        example_indices = np.linspace(0, len(prepared.test_labels) - 1, 40, dtype=np.int64)
        np.savez_compressed(
            run_dir / "test_examples.npz",
            images=dataset.features[split.test[example_indices]],
            labels=prepared.test_labels[example_indices],
            predictions=test_eval["preds"][example_indices, 0],
            messages=test_eval["messages"][example_indices],
        )
        import joblib

        joblib.dump(
            {"scaler": prepared.scaler, "pca": prepared.pca},
            run_dir / "preprocessor.joblib",
        )
        _update(
            job_id,
            state="stopped" if _stop.is_set() else "completed",
            progress=min(1.0, len(result["history"]) / options["epochs"]),
            message="Training stopped and checkpoint saved"
            if _stop.is_set()
            else "Training complete · evaluated on Fashion-MNIST's untouched official test set",
            run_dir=str(run_dir),
            results=summary,
        )
    except Exception as exc:
        _update(job_id, state="failed", message=f"Training failed: {exc}", error_detail=repr(exc))


def _get_official_split(labels: np.ndarray, official_train: int, options: dict) -> DataSplit:
    """Persist a deterministic split while preserving Fashion-MNIST's official test set."""
    selected = options["training_samples"]
    seed = options["seed"]
    labels_hash = hashlib.sha256(np.asarray(labels, dtype=np.uint8).tobytes()).hexdigest()
    split_root = Path("data/splits")
    split_root.mkdir(parents=True, exist_ok=True)
    split_path = split_root / f"fashion_mnist_official_{selected}_seed_{seed}.npz"
    metadata_path = split_path.with_suffix(".json")
    if split_path.exists() or metadata_path.exists():
        if not split_path.exists() or not metadata_path.exists():
            raise ValueError(
                "Fashion-MNIST split files are incomplete; remove the partial split and retry"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        if metadata.get("labels_sha256") != labels_hash:
            raise ValueError(
                "Fashion-MNIST labels differ from those used to create this saved split"
            )
        with np.load(split_path, allow_pickle=False) as saved:
            fit_idx, val_idx, test_idx = (
                np.asarray(saved[key], dtype=np.int64) for key in ("train", "validation", "test")
            )
        split_hash = _split_hash(fit_idx, val_idx, test_idx)
        if split_hash != metadata.get("split_sha256"):
            raise ValueError("Saved Fashion-MNIST split failed its SHA-256 integrity check")
    else:
        pool = np.arange(official_train)
        if selected < len(pool):
            pool, _ = train_test_split(
                pool,
                train_size=selected,
                random_state=seed,
                stratify=labels[pool],
            )
        fit_idx, val_idx = train_test_split(
            pool,
            test_size=0.15,
            random_state=seed,
            stratify=labels[pool],
        )
        test_idx = np.arange(official_train, len(labels))
        fit_idx, val_idx, test_idx = (
            np.asarray(idx, dtype=np.int64) for idx in (fit_idx, val_idx, test_idx)
        )
        split_hash = _split_hash(fit_idx, val_idx, test_idx)
        np.savez_compressed(split_path, train=fit_idx, validation=val_idx, test=test_idx)
        metadata_path.write_text(
            json.dumps(
                {
                    "seed": seed,
                    "selected_official_training_pool": selected,
                    "official_train_count": official_train,
                    "official_test_count": len(test_idx),
                    "labels_sha256": labels_hash,
                    "split_sha256": split_hash,
                    "test_source": "Fashion-MNIST official t10k split",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
    return DataSplit(fit_idx, val_idx, test_idx, split_hash)


def _split_hash(*indices: np.ndarray) -> str:
    digest = hashlib.sha256()
    for index in indices:
        digest.update(np.asarray(index, dtype="<i8").tobytes())
    return digest.hexdigest()
