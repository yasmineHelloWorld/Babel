"""Human-readable analysis of saved Fashion-MNIST game languages."""

from __future__ import annotations

import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

SESSION_ID = re.compile(r"fashion_mnist_game_[0-9]{8}T[0-9]{6}_[0-9]{6}Z_[a-f0-9]{8}\Z")


def list_game_sessions(log_dir: Path) -> list[dict]:
    """List saved game runs, newest first, without exposing filesystem paths."""
    root = Path(log_dir) / "fashion_game_sessions"
    sessions = []
    for summary_path in root.glob("fashion_mnist_game_*/summary.json"):
        try:
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            session_id = summary.get("session_id", summary_path.parent.name)
            if not SESSION_ID.fullmatch(session_id):
                continue
            sessions.append(
                {
                    "session_id": session_id,
                    "online_updates": int(summary.get("online_updates", 0)),
                    "human_judgment": int(summary.get("human_judgment", 0)),
                    "rival_judgment": int(summary.get("rival_judgment", 0)),
                    "saved_at": datetime.fromtimestamp(
                        summary_path.stat().st_mtime, tz=timezone.utc
                    ).isoformat(),
                }
            )
        except (OSError, ValueError, TypeError):
            continue
    sessions.sort(key=lambda item: item["saved_at"], reverse=True)
    return sessions[:30]


def analyze_game_session(log_dir: Path, session_id: str) -> dict:
    """Turn one saved game run into measured traits and cautious human analogies."""
    if not SESSION_ID.fullmatch(session_id):
        raise ValueError("Invalid game session identifier")
    summary_path = Path(log_dir) / "fashion_game_sessions" / session_id / "summary.json"
    if not summary_path.is_file():
        raise FileNotFoundError("That saved game language was not found")
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    lexicon = summary.get("lexicon", [])
    vocab_size = max(1, int(summary.get("vocab_size", 16)))
    message_length = max(1, int(summary.get("message_length", 2)))
    counts = np.asarray(summary.get("symbol_counts", []), dtype=np.float64)
    has_trace = counts.ndim == 3 and counts.shape == (10, message_length, vocab_size)

    if has_trace:
        class_position_totals = counts.sum(axis=2)
        observed = class_position_totals > 0
        regularity = float(
            (counts.max(axis=2)[observed] / class_position_totals[observed]).mean()
        ) if observed.any() else 0.0
        slot_counts = counts.sum(axis=0)
        ambiguity_terms = []
        for position in range(message_length):
            for symbol in range(vocab_size):
                symbol_total = float(slot_counts[position, symbol])
                if symbol_total <= 0:
                    continue
                probabilities = counts[:, position, symbol] / symbol_total
                probabilities = probabilities[probabilities > 0]
                entropy = -float(np.sum(probabilities * np.log2(probabilities)))
                ambiguity_terms.append((symbol_total, min(1.0, entropy / math.log2(10))))
        total_weight = sum(weight for weight, _ in ambiguity_terms)
        ambiguity = (
            sum(weight * value for weight, value in ambiguity_terms) / total_weight
            if total_weight
            else 0.0
        )
        used_symbols = int((counts.sum(axis=0).sum(axis=0) > 0).sum())
        covered_classes = int(observed.any(axis=1).sum())
        trace_examples = int(counts.sum() / message_length)
        evidence = "full online message counts"
    else:
        entries = [item for item in lexicon if isinstance(item, dict)]
        valid = [item for item in entries if any(int(s) >= 0 for s in item.get("symbols", []))]
        regularity = (
            float(np.mean([float(item.get("stability", 0)) for item in valid])) if valid else 0.0
        )
        associations: dict[tuple[int, int], set[int]] = {}
        used = set()
        for item in valid:
            meaning = int(item.get("meaning", 0))
            for position, symbol in enumerate(item.get("symbols", [])):
                symbol = int(symbol)
                if symbol < 0:
                    continue
                used.add(symbol)
                associations.setdefault((position, symbol), set()).add(meaning)
        ambiguity = (
            float(np.mean([(len(classes) - 1) / 9 for classes in associations.values()]))
            if associations
            else 0.0
        )
        used_symbols = len(used)
        covered_classes = len(valid)
        trace_examples = int(summary.get("online_examples", summary.get("online_updates", 0) * 64))
        evidence = "saved lexicon snapshot only; detailed message counts were not recorded for this older run"

    inventory_load = min(1.0, used_symbols / vocab_size)
    message_load = min(1.0, message_length / 3)
    enough_evidence = trace_examples > 0 and covered_classes > 0
    difficulty = (
        round(
            100
            * (
                0.35 * ambiguity
                + 0.30 * (1 - regularity)
                + 0.20 * inventory_load
                + 0.15 * message_load
            )
        )
        if enough_evidence
        else None
    )
    return {
        "session": {
            "id": session_id,
            "online_updates": int(summary.get("online_updates", 0)),
            "training_rows": int(summary.get("training_rows", 0)),
            "validation_rows": int(summary.get("validation_rows", 0)),
            "pretrained_official_test_accuracy": float(
                summary.get("pretrained_official_test_accuracy", 0)
            ),
            "human_judgment": int(summary.get("human_judgment", 0)),
            "rival_judgment": int(summary.get("rival_judgment", 0)),
            "message_length": message_length,
            "vocab_size": vocab_size,
        },
        "language": {
            "lexicon": lexicon,
            "used_symbols": used_symbols,
            "covered_classes": covered_classes,
            "ambiguity": round(ambiguity * 100),
            "pattern_regularity": round(regularity * 100),
            "inventory_load": round(inventory_load * 100),
            "message_load": round(message_load * 100),
            "estimated_learning_load": difficulty,
            "learning_load_label": (
                "lighter" if difficulty < 34 else "moderate" if difficulty < 67 else "heavier"
            ) if difficulty is not None else "not enough play data",
            "trace_examples": trace_examples,
            "evidence": evidence,
        },
        "lenses": {
            "arabic_inspired": {
                "score": round(100 * (0.75 * (1 - regularity) + 0.25 * message_load))
                if enough_evidence
                else None,
                "metric": "Pattern-learning effort proxy",
                "direction": "Higher means rune patterns are less consistent or messages are longer.",
                "explanation": "A simplified structural analogy to Arabic root-and-pattern morphology. Babel's runes are not Arabic roots or Arabic words.",
            },
            "mandarin_inspired": {
                "score": round(100 * (0.55 * inventory_load + 0.45 * ambiguity))
                if enough_evidence
                else None,
                "metric": "Symbol-and-ambiguity learning load",
                "direction": "Higher means more symbols to remember or more meanings sharing a rune.",
                "explanation": "A simplified analogy to learning a symbol inventory such as characters. This game has no Mandarin tones, so tone difficulty is not measured.",
            },
        },
        "method": "Estimated learning load is a transparent heuristic from rune ambiguity (35%), inconsistency (30%), used-vocabulary load (20%), and message length (15%). The Arabic and Mandarin lens scores use different feature axes, so do not compare them as a ranking of the two real languages. They describe structural features of this Babel run only, not real-language difficulty or human proficiency.",
    }
