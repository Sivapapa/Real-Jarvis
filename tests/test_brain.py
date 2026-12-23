"""Tests for tokenizer, from-scratch neural network backprop, convergence, save/load, and intent engine."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from jarvis.brain.intent_engine import IntentEngine, split_chained_commands
from jarvis.brain.neural_net import NeuralIntentClassifier, softmax
from jarvis.brain.tokenizer import FeatureTokenizer
from jarvis.config import AssistantConfig


class TestBrain(unittest.TestCase):
    def test_softmax_sums_to_one_and_is_stable(self) -> None:
        probs = softmax([1000.0, 1001.0, 999.0])
        self.assertAlmostEqual(sum(probs), 1.0, places=9)
        self.assertGreater(probs[1], probs[0])
        self.assertGreater(probs[0], probs[2])

    def test_tokenizer_handles_typos_via_char_ngrams(self) -> None:
        tok = FeatureTokenizer(use_char_ngrams=True)
        tok.fit(["open chrome", "search python tutorials", "set timer five minutes"])
        v_clean = tok.encode_sparse("open chrome")
        v_typo = tok.encode_sparse("opne chrom")
        # Cosine similarity between L2-normalized sparse vectors
        dot = sum(v_clean[i] * v_typo.get(i, 0.0) for i in v_clean)
        self.assertGreater(dot, 0.25)

    def test_neural_net_analytical_gradients_match_numerical(self) -> None:
        texts = ["open chrome", "launch spotify", "delete file temp.txt", "remove old.log"]
        labels = ["open_app", "open_app", "delete_file", "delete_file"]
        tok = FeatureTokenizer(use_char_ngrams=False).fit(texts)
        net = NeuralIntentClassifier(labels=["open_app", "delete_file"], tokenizer=tok, hidden_size=8, seed=7)
        max_err = net.check_gradients("open chrome", "open_app", eps=1e-5)
        self.assertLess(max_err, 1e-4, f"Gradient check error too large: {max_err}")

    def test_neural_net_converges_and_roundtrips_json(self) -> None:
        texts = [
            "open chrome", "launch firefox", "start safari", "open vs code",
            "set timer 5 minutes", "remind me in 10 seconds", "countdown 30 seconds", "timer 2 minutes",
            "delete temp.txt", "remove old.log", "erase draft.md", "trash junk.tmp",
        ]
        labels = ["open_app"] * 4 + ["set_timer"] * 4 + ["delete_file"] * 4
        tok = FeatureTokenizer().fit(texts)
        net = NeuralIntentClassifier(labels=["open_app", "set_timer", "delete_file"], tokenizer=tok, hidden_size=16, seed=1)
        metrics = net.fit(texts, labels, epochs=45, learning_rate=0.03, val_ratio=0.0, batch_size=6)
        self.assertGreaterEqual(metrics.train_accuracy, 0.99)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "weights.json"
            net.save(p)
            loaded = NeuralIntentClassifier.load(p)
            self.assertEqual(loaded.predict("launch safari").intent, "open_app")
            self.assertEqual(loaded.predict("erase draft.md").intent, "delete_file")

    def test_split_chained_commands(self) -> None:
        self.assertEqual(
            split_chained_commands("open chrome and search for python tutorials"),
            ["open chrome", "search for python tutorials"],
        )
        self.assertEqual(
            split_chained_commands("create file a.txt; then read file a.txt"),
            ["create file a.txt", "read file a.txt"],
        )
        # Keep YouTube search intact
        self.assertEqual(
            split_chained_commands("open youtube and search lofi beats"),
            ["open youtube and search lofi beats"],
        )

    def test_intent_engine_uses_trained_model_and_rejects_gibberish(self) -> None:
        cfg = AssistantConfig()
        engine = IntentEngine(cfg)
        self.assertEqual(engine.parse_single("open chrome").intent, "open_app")
        self.assertEqual(engine.parse_single("remove backup.log").intent, "delete_file")
        self.assertEqual(engine.parse_single("execute git status").intent, "run_shell")
        # Nonsense shouldn't blindly trigger a confident action
        unk = engine.parse_single("xkcdq zzzq plmnb")
        self.assertEqual(unk.intent, "unknown")


if __name__ == "__main__":
    unittest.main()
