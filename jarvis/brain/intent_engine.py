"""High-level IntentEngine combining the custom neural net, macros, and teach mode."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..config import AssistantConfig
from .entities import extract_entities
from .memory import AssistantMemory
from .neural_net import NeuralIntentClassifier, Prediction, TrainingMetrics
from .tokenizer import FeatureTokenizer

_CHAIN_SPLIT_RE = re.compile(r"\s+(?:and\s+then|then)\s+|;\s*", re.IGNORECASE)
_AND_ACTION_RE = re.compile(
    r"\s+and\s+(?=(?:open|launch|start|go\s+to|visit|search|google|look\s+up|create|make|read|list|find|delete|remove|type|press|set|turn|mute|unmute|take|copy|run|execute|calculate|remind|remember|note|lock|sleep|stop)\b)",
    re.IGNORECASE,
)


@dataclass
class ParsedCommand:
    raw_text: str
    intent: str
    confidence: float
    entities: Dict[str, Any] = field(default_factory=dict)
    source: str = "neural"  # "neural" | "macro" | "fallback"
    prediction: Optional[Prediction] = None


def load_intent_dataset(base_path: Path, user_path: Optional[Path] = None) -> Tuple[List[str], List[str], List[str]]:
    """Load (texts, labels, sorted_unique_labels) from base + optional user dataset."""
    intent_examples: Dict[str, List[str]] = {}

    def _merge(path: Path) -> None:
        if not path.exists():
            return
        data = json.loads(path.read_text(encoding="utf-8"))
        for item in data.get("intents", []):
            name = item["name"].strip()
            ex = [str(e).strip() for e in item.get("examples", []) if str(e).strip()]
            intent_examples.setdefault(name, []).extend(ex)

    _merge(base_path)
    if user_path is not None:
        _merge(user_path)

    labels = sorted(intent_examples.keys())
    texts: List[str] = []
    targets: List[str] = []
    for lbl in labels:
        for ex in intent_examples[lbl]:
            texts.append(ex)
            targets.append(lbl)
    return texts, targets, labels


def split_chained_commands(text: str) -> List[str]:
    """Split 'open chrome and search for python' into sequential sub-commands.

    Avoids splitting phrases that contain 'and' inside quotes, math, notes, or
    'open youtube and search ...' (which is a single youtube_search intent).
    """
    raw = text.strip()
    if not raw:
        return []
    low = raw.lower()

    # Keep single-intent constructs intact
    if any(low.startswith(p) for p in ("teach ", "when i say ", "remember command ", "type ", "dictate ", "run ", "execute ", "shell ", "add ", "calculate ", "compute ", "take a note", "save a note", "remember to", "jot down")):
        return [raw]
    if "youtube" in low and "search" in low:
        return [raw]

    parts: List[str] = []
    for chunk in _CHAIN_SPLIT_RE.split(raw):
        chunk = re.sub(r"^(?:and\s+then|then)\s+", "", chunk.strip(), flags=re.IGNORECASE).strip()
        if not chunk:
            continue
        subparts = [p.strip() for p in _AND_ACTION_RE.split(chunk) if p.strip()]
        parts.extend(subparts)
    return parts or [raw]


class IntentEngine:
    """Wraps the from-scratch NeuralIntentClassifier with entity extraction & teach mode."""

    def __init__(self, config: AssistantConfig, memory: Optional[AssistantMemory] = None) -> None:
        self.config = config
        self.memory = memory
        self.model: Optional[NeuralIntentClassifier] = None
        self.last_metrics: Optional[TrainingMetrics] = None
        self.load_or_train()

    def load_or_train(self) -> None:
        self.config.ensure_dirs()
        if self.config.model_weights_path.exists():
            try:
                self.model = NeuralIntentClassifier.load(self.config.model_weights_path)
                return
            except Exception:
                pass
        self.train_and_save()

    def train_and_save(self, val_ratio: float = 0.2) -> TrainingMetrics:
        texts, targets, labels = load_intent_dataset(
            self.config.intents_path, self.config.user_intents_path
        )
        tokenizer = FeatureTokenizer(min_freq=1, max_features=1800, use_char_ngrams=True)
        tokenizer.fit(texts)
        model = NeuralIntentClassifier(
            labels=labels,
            tokenizer=tokenizer,
            hidden_size=self.config.hidden_size,
            seed=self.config.random_seed,
        )
        metrics = model.fit(
            texts=texts,
            labels=targets,
            epochs=self.config.epochs,
            learning_rate=self.config.learning_rate,
            weight_decay=self.config.weight_decay,
            dropout=self.config.dropout,
            label_smoothing=self.config.label_smoothing,
            val_ratio=val_ratio,
        )
        model.save(self.config.model_weights_path)
        self.model = model
        self.last_metrics = metrics
        return metrics

    def add_training_example(self, intent: str, phrase: str, retrain: bool = True) -> Optional[TrainingMetrics]:
        """Persist a new labeled training example and optionally retrain the local brain."""
        self.config.ensure_dirs()
        data = {"version": "1.0", "intents": []}
        if self.config.user_intents_path.exists():
            try:
                data = json.loads(self.config.user_intents_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        found = None
        for item in data["intents"]:
            if item["name"] == intent:
                found = item
                break
        if found is None:
            found = {"name": intent, "examples": []}
            data["intents"].append(found)

        cleaned = phrase.strip()
        if cleaned and cleaned not in found["examples"]:
            found["examples"].append(cleaned)
        self.config.user_intents_path.write_text(json.dumps(data, indent=2), encoding="utf-8")

        if retrain:
            return self.train_and_save()
        return None

    def parse_single(self, text: str) -> ParsedCommand:
        raw = text.strip()
        if not raw:
            return ParsedCommand(raw_text="", intent="unknown", confidence=0.0)

        # 1. Check exact user-taught macro first
        if self.memory is not None:
            macro_target = self.memory.get_macro(raw)
            if macro_target:
                parsed = self.parse_single(macro_target)
                parsed.source = "macro"
                parsed.raw_text = raw
                return parsed

        assert self.model is not None
        pred = self.model.predict(raw, top_k=4)
        margin = pred.confidence - pred.second_confidence

        if pred.confidence >= self.config.confidence_threshold and (
            margin >= self.config.min_margin or pred.confidence >= 0.72
        ):
            entities = extract_entities(pred.intent, raw)
            return ParsedCommand(
                raw_text=raw,
                intent=pred.intent,
                confidence=pred.confidence,
                entities=entities,
                source="neural",
                prediction=pred,
            )

        # Unknown / low-confidence — refuse to guess risky actions
        return ParsedCommand(
            raw_text=raw,
            intent="unknown",
            confidence=pred.confidence,
            entities={},
            source="fallback",
            prediction=pred,
        )

    def parse(self, text: str) -> List[ParsedCommand]:
        """Parse a user utterance into one or more sequential ParsedCommands."""
        raw = text.strip()
        if not raw:
            return []
        # Full-utterance macro check before splitting
        if self.memory is not None and self.memory.get_macro(raw):
            return [self.parse_single(raw)]

        parts = split_chained_commands(raw)
        return [self.parse_single(p) for p in parts]
