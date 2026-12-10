"""Live Babel game trainer initialized from the saved Fashion-MNIST agents."""

from __future__ import annotations

import json
import logging
import random
import threading
import uuid
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from babel.agents.neural import NeuralListener, NeuralSpeaker, save_neural_checkpoint
from babel.datasets.vision import FASHION_MNIST_LABELS

log = logging.getLogger(__name__)

ARTIFACT_DIR = Path("artifacts/fashion_mnist/fashion_mnist_research_lab_seed-1_20261209T205858_826834Z")


class FashionGameStats:
    """Stats compatible with the existing WebSocket game HUD."""

    def __init__(self, trainer: FashionTrainer) -> None:
        self.epoch = trainer.epoch
        self.listener_acc = trainer._mean(trainer._listener_history)
        self.rival_acc = trainer._mean(trainer._rival_history)
        self.entropy = trainer._last_entropy
        self.topsim = 0.0
        self.consistency = self.listener_acc
        self.lexicon = trainer._lexicon()
        self.dataset = "fashion_mnist"
        self.pretrained_test_accuracy = trainer.pretrained_test_accuracy
        self.pretrained_epochs = trainer.pretrained_epochs
        self.message_length = trainer.message_length
        self.vocab_size = trainer.vocab_size
        self.training_rows = len(trainer.train_y)
        self.validation_rows = len(trainer.validation_y)
        self.session_id = trainer.session_id


class FashionTrainer:
    """Continue the pretrained agents on real Fashion-MNIST batches during play."""

    batch_size = 64

    def __init__(self, seed: int = 0, log_dir: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._seed = seed
        self._rng = np.random.default_rng(seed)
        torch.manual_seed(seed)
        random.seed(seed)
        self._closed = False

        data_path = ARTIFACT_DIR / "online_game_data.npz"
        split_path = ARTIFACT_DIR / "fashion_mnist_official_60000_seed_1.npz"
        checkpoint_path = ARTIFACT_DIR / "checkpoint.pt"
        summary_path = ARTIFACT_DIR / "summary.json"
        if not all(path.is_file() for path in (data_path, split_path, checkpoint_path, summary_path)):
            raise FileNotFoundError("The included Fashion-MNIST model and game data are incomplete")

        with np.load(data_path, allow_pickle=False) as data:
            self.train_x = np.asarray(data["train_features"], dtype=np.float32)
            self.train_y = np.asarray(data["train_labels"], dtype=np.int64)
            self.validation_x = np.asarray(data["validation_features"], dtype=np.float32)
            self.validation_y = np.asarray(data["validation_labels"], dtype=np.int64)
            self.validation_images = np.asarray(data["validation_images"], dtype=np.uint8)
        self._train_order = self._rng.permutation(len(self.train_y))
        self._train_cursor = 0

        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        speaker_meta = checkpoint["speaker_meta"]
        listener_meta = checkpoint["listener_meta"]
        self.speaker = NeuralSpeaker(**speaker_meta, seed=seed)
        self.listener = NeuralListener(**listener_meta, seed=seed)
        self.speaker.load_state_dict(checkpoint["speaker_state"])
        self.listener.load_state_dict(checkpoint["listener_state"])
        self.rival = NeuralListener(**listener_meta, seed=seed + 1)
        self.rival.load_state_dict(checkpoint["listener_state"])
        self.rival.eval()
        for parameter in self.rival.parameters():
            parameter.requires_grad_(False)

        self.vocab_size = self.speaker.vocab_size
        self.message_length = self.speaker.message_length
        pretrained_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        self.pretrained_test_accuracy = float(pretrained_summary["test_accuracy"])
        self.pretrained_epochs = len(pretrained_summary.get("history", [])) or 20
        self.epoch = self.pretrained_epochs
        self.baseline = 0.0
        self._last_entropy = 0.0
        self._listener_history: deque[float] = deque(maxlen=50)
        self._rival_history: deque[float] = deque(maxlen=50)
        self._symbol_counts = np.zeros((10, self.message_length, self.vocab_size), dtype=np.int64)
        self._optimizer_speaker = torch.optim.Adam(self.speaker.parameters(), lr=0.0008)
        self._optimizer_listener = torch.optim.Adam(self.listener.parameters(), lr=0.001)

        self._log_dir = Path(log_dir or "runs") / "fashion_game_sessions"
        self._log_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        self.session_id = f"fashion_mnist_game_{stamp}_{uuid.uuid4().hex[:8]}"
        self.session_dir = self._log_dir / self.session_id
        self.session_dir.mkdir(parents=True, exist_ok=False)
        self._metrics_path = self.session_dir / "metrics.jsonl"
        self._save()

        initial = self._evaluate(self.listener)
        self._listener_history.append(initial)
        self._rival_history.append(self._evaluate(self.rival))

    def train_step(self):
        with self._lock:
            indices = self._next_train_indices()
            x = torch.from_numpy(self.train_x[indices])
            y = torch.from_numpy(self.train_y[indices])

            messages, log_probs, entropy = self.speaker.sample_messages(x)
            logits = self.listener.forward_logits(messages.detach())[0]
            rival_logits = self.rival.forward_logits(messages.detach())[0]
            loss_listener = F.cross_entropy(logits, y)
            with torch.no_grad():
                target_probability = F.softmax(logits, dim=-1).gather(1, y[:, None]).squeeze(1)
                reward = target_probability
                listener_hits = (logits.argmax(-1) == y).float()
                rival_hits = (rival_logits.argmax(-1) == y).float()

            self._optimizer_listener.zero_grad()
            loss_listener.backward()
            torch.nn.utils.clip_grad_norm_(self.listener.parameters(), 1.0)
            self._optimizer_listener.step()

            mean_reward = float(reward.mean())
            self.baseline = 0.95 * self.baseline + 0.05 * mean_reward
            speaker_loss = -((reward - self.baseline).detach() * log_probs).mean() - 0.01 * entropy.mean()
            self._optimizer_speaker.zero_grad()
            speaker_loss.backward()
            torch.nn.utils.clip_grad_norm_(self.speaker.parameters(), 1.0)
            self._optimizer_speaker.step()

            self.epoch += 1
            self._last_entropy = float(entropy.detach().mean())
            self._listener_history.append(float(listener_hits.mean()))
            self._rival_history.append(float(rival_hits.mean()))
            self._record_symbols(self.train_y[indices], messages.detach().cpu().numpy())
            stats = FashionGameStats(self)
            self._write_metrics(stats, float(loss_listener.detach()), float(speaker_loss.detach()))
            if self.epoch % 25 == 0:
                self._save()
            return stats

    def skip(self, n: int):
        if n < 1:
            raise ValueError("n must be >= 1")
        with self._lock:
            stats = None
            for _ in range(n):
                stats = self.train_step()
            return stats or self.current_stats()

    def sample_round(self) -> dict:
        with self._lock, torch.no_grad():
            index = int(self._rng.integers(len(self.validation_y)))
            label = int(self.validation_y[index])
            x = self.validation_x[index : index + 1]
            message = self.speaker.act(x, deterministic=False)[0].tolist()
            listener_probabilities = self.listener.predict(np.asarray([message], dtype=np.int64))
            rival_probabilities = self.rival.predict(np.asarray([message], dtype=np.int64))
            listener_id = int(np.argmax(listener_probabilities[0]))
            rival_id = int(np.argmax(rival_probabilities[0]))
            item = self._fashion_item(label, self.validation_images[index].tolist())
            return {
                "epoch": self.epoch,
                "object": item,
                "fashion": {"image": item["image"], "class_id": label, "class_name": FASHION_MNIST_LABELS[label]},
                "message": message,
                "listener_guess": self._fashion_item(listener_id),
                "rival_guess": self._fashion_item(rival_id),
            }

    def start_judge(self) -> dict:
        with self._lock:
            self._judge = {"index": 0, "you": 0, "rival": 0, "answers": [], "pending": None}
            return self.judge_next_round()

    def judge_next_round(self) -> dict | None:
        with self._lock, torch.no_grad():
            judge = getattr(self, "_judge", None)
            if judge is None or judge["index"] >= 8:
                return None
            judge["index"] += 1
            index = int(self._rng.integers(len(self.validation_y)))
            label = int(self.validation_y[index])
            x = self.validation_x[index : index + 1]
            message = self.speaker.act(x, deterministic=False)[0].tolist()
            candidates = [label]
            distractors = [i for i in range(10) if i != label]
            candidates.extend(int(i) for i in self._rng.choice(distractors, 3, replace=False))
            self._rng.shuffle(candidates)
            options = [self._fashion_item(i) for i in candidates]
            judge["pending"] = {"label": label, "index": index, "message": message, "options": candidates}
            return {
                "type": "judge_round",
                "index": judge["index"],
                "message": message,
                "options": options,
                "fashion": {"image": self.validation_images[index].tolist(), "class_id": label},
            }

    def answer_judge(self, option_index: int) -> dict:
        if not 0 <= option_index < 4:
            raise ValueError("option_index must be in 0..3")
        with self._lock, torch.no_grad():
            pending = self._judge["pending"]
            if pending is None:
                raise RuntimeError("No active Fashion-MNIST judgment round")
            self._judge["pending"] = None
            label = pending["label"]
            human_correct = pending["options"][option_index] == label
            image = self.validation_x[pending["index"] : pending["index"] + 1]
            message = np.asarray([pending["message"]], dtype=np.int64)
            rival = self.rival.predict(message)
            rival_id = int(np.argmax(rival[0]))
            rival_correct = rival_id == label
            self._judge["you"] += int(human_correct)
            self._judge["rival"] += int(rival_correct)
            self._judge["answers"].append(int(human_correct))
            self._judge["last_validation_row"] = image
            self._save()
            return {
                "type": "judge_result",
                "index": self._judge["index"],
                "correct": human_correct,
                "truth": self._fashion_item(label),
                "rival_guess": self._fashion_item(rival_id),
                "rival_correct": rival_correct,
                "you": self._judge["you"],
                "rival": self._judge["rival"],
                "finished": self._judge["index"] >= 8,
            }

    def current_stats(self):
        with self._lock:
            return FashionGameStats(self)

    def reset(self, seed: int | None = None) -> None:
        """Start a clean interactive session from the same pretrained checkpoint."""
        self.close()
        self.__init__(seed=self._seed if seed is None else seed, log_dir=self._log_dir.parent)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._save()
            self._closed = True

    def _next_train_indices(self) -> np.ndarray:
        if self._train_cursor + self.batch_size > len(self._train_order):
            self._train_order = self._rng.permutation(len(self.train_y))
            self._train_cursor = 0
        indices = self._train_order[self._train_cursor : self._train_cursor + self.batch_size]
        self._train_cursor += self.batch_size
        return indices

    def _evaluate(self, listener: NeuralListener) -> float:
        scores = []
        for start in range(0, len(self.validation_y), 512):
            x = self.validation_x[start : start + 512]
            y = self.validation_y[start : start + 512]
            messages = self.speaker.act(x, deterministic=True)
            predictions = listener.predict(messages)
            scores.extend((np.argmax(predictions, axis=1) == y).tolist())
        return float(np.mean(scores))

    def _record_symbols(self, labels: np.ndarray, messages: np.ndarray) -> None:
        for label, message in zip(labels, messages, strict=True):
            for position, symbol in enumerate(message):
                self._symbol_counts[int(label), position, int(symbol)] += 1

    def _lexicon(self) -> list[dict]:
        entries = []
        for label, name in enumerate(FASHION_MNIST_LABELS):
            symbols = []
            stabilities = []
            for position in range(self.message_length):
                counts = self._symbol_counts[label, position]
                total = int(counts.sum())
                symbols.append(int(np.argmax(counts)) if total else -1)
                stabilities.append(float(counts.max() / total) if total else 0.0)
            entries.append(
                {
                    "meaning": label,
                    "label": name,
                    "symbol": symbols[0],
                    "symbols": symbols,
                    "stability": float(np.mean(stabilities)),
                }
            )
        return entries

    @staticmethod
    def _mean(values: deque[float]) -> float:
        return float(np.mean(values)) if values else 0.0

    @staticmethod
    def _fashion_item(label: int, image: list[int] | None = None) -> dict:
        return {
            "s": label % 4,
            "c": label // 4,
            "fashion": True,
            "class_id": label,
            "class_name": FASHION_MNIST_LABELS[label],
            "image": image or [],
        }

    def _write_metrics(self, stats: FashionGameStats, listener_loss: float, speaker_loss: float) -> None:
        row = {
            "epoch": stats.epoch,
            "dataset": "fashion_mnist",
            "listener_accuracy": stats.listener_acc,
            "frozen_rival_accuracy": stats.rival_acc,
            "listener_loss": listener_loss,
            "speaker_loss": speaker_loss,
            "message_entropy": stats.entropy,
        }
        with self._metrics_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(row) + "\n")

    def _save(self) -> None:
        save_neural_checkpoint(self.session_dir / "checkpoint.pt", self.speaker, self.listener)
        (self.session_dir / "summary.json").write_text(
            json.dumps(
                {
                    "dataset": "Fashion-MNIST",
                    "session_id": self.session_id,
                    "source": "Zalando Research Fashion-MNIST",
                    "pretrained_checkpoint": str(ARTIFACT_DIR / "checkpoint.pt"),
                    "pretrained_official_test_accuracy": self.pretrained_test_accuracy,
                    "online_updates": max(0, self.epoch - 20),
                    "online_examples": max(0, self.epoch - 20) * self.batch_size,
                    "training_rows": len(self.train_y),
                    "validation_rows": len(self.validation_y),
                    "message_length": self.message_length,
                    "vocab_size": self.vocab_size,
                    "human_judgment": getattr(self, "_judge", {}).get("you", 0),
                    "rival_judgment": getattr(self, "_judge", {}).get("rival", 0),
                    "final_listener_accuracy": self._mean(self._listener_history),
                    "final_rival_accuracy": self._mean(self._rival_history),
                    "lexicon": self._lexicon(),
                    "symbol_counts": self._symbol_counts.tolist(),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )
