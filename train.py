"""Train the from-scratch pure-Python neural intent classifier and display metrics."""

from __future__ import annotations

import time

from jarvis.brain.intent_engine import IntentEngine, load_intent_dataset
from jarvis.config import AssistantConfig


def main() -> None:
    cfg = AssistantConfig()
    texts, targets, labels = load_intent_dataset(cfg.intents_path, cfg.user_intents_path)

    print("=" * 64)
    print("  JARVIS — Pure-Python Neural Intent Network Trainer")
    print("=" * 64)
    print(f"Dataset   : {len(texts)} utterances across {len(labels)} intents")
    print(f"Hidden    : {cfg.hidden_size} units (LayerNorm + LeakyReLU + Dropout + Adam)")
    print(f"Epochs    : {cfg.epochs} (cosine LR schedule, label smoothing={cfg.label_smoothing})")

    t0 = time.monotonic()
    engine = IntentEngine.__new__(IntentEngine)
    engine.config = cfg
    engine.memory = None
    engine.model = None
    engine.last_metrics = None
    metrics = engine.train_and_save(val_ratio=0.2)
    elapsed = time.monotonic() - t0

    assert engine.model is not None
    print("-" * 64)
    print(f"Vocab size: {engine.model.tokenizer.vocab_size} features (word + bigram + char 3-gram)")
    print(f"Best epoch: {metrics.best_epoch}/{metrics.epochs_run}")
    print(f"Train acc : {metrics.train_accuracy * 100:.2f}%  (loss {metrics.train_loss:.4f})")
    print(f"Val acc   : {metrics.val_accuracy * 100:.2f}%  (loss {metrics.val_loss:.4f})")
    print(f"Time      : {elapsed:.2f}s")
    print(f"Saved to  : {cfg.model_weights_path}")
    print("-" * 64)
    print("Sample generalization checks:")
    probes = [
        "please fire up spotify",
        "google latest ai papers",
        "create a file called agenda.md saying sprint review",
        "remove old_backup.txt",
        "what is 25 times 8",
        "remind me in 10 minutes to stretch",
        "execute git status",
        "stop everything right now",
        "teach when i say coding time do open vs code",
        "banana purple galaxy zephyr",
    ]
    for q in probes:
        parsed = engine.parse_single(q)
        print(f"  {q:<54s} -> {parsed.intent:<16s} ({parsed.confidence * 100:5.1f}%)")


if __name__ == "__main__":
    main()
