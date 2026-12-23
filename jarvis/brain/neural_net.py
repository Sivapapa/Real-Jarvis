"""From-scratch neural network intent classifier implemented in pure Python.

Zero external ML frameworks (no PyTorch, TensorFlow, scikit-learn, or NumPy).

Architecture:
    Sparse TF-IDF input (D)
      -> Sparse-aware Linear Layer W1 (D -> H) + b1
      -> Layer Normalization (gamma, beta)
      -> LeakyReLU (alpha=0.05)
      -> Inverted Dropout (training only)
      -> Linear Output Layer W2 (H -> C) + b2
      -> Numerically Stable Softmax -> P(intent | text)

Optimization:
    - Cross-entropy loss with optional label smoothing (improves calibration)
    - Exact analytical backpropagation through every op (including LayerNorm)
    - Global L2 gradient clipping + weight decay
    - Bias-corrected Adam optimizer
    - Stratified train/validation split & best-checkpoint restoration
"""

from __future__ import annotations

import json
import math
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from .tokenizer import FeatureTokenizer

LEAKY_ALPHA = 0.05
LN_EPS = 1e-5


def softmax(logits: Sequence[float]) -> List[float]:
    if not logits:
        return []
    m = max(logits)
    exps = [math.exp(x - m) for x in logits]
    s = sum(exps) or 1.0
    return [e / s for e in exps]


def _layer_norm_forward(
    x: Sequence[float], gamma: Sequence[float], beta: Sequence[float]
) -> Tuple[List[float], List[float], float, float]:
    n = len(x)
    mean = sum(x) / n
    var = sum((xi - mean) ** 2 for xi in x) / n
    inv_std = 1.0 / math.sqrt(var + LN_EPS)
    x_hat = [(xi - mean) * inv_std for xi in x]
    y = [gamma[i] * x_hat[i] + beta[i] for i in range(n)]
    return y, x_hat, mean, inv_std


def _layer_norm_backward(
    dy: Sequence[float],
    x_hat: Sequence[float],
    gamma: Sequence[float],
    inv_std: float,
) -> Tuple[List[float], List[float], List[float]]:
    n = len(dy)
    dgamma = [dy[i] * x_hat[i] for i in range(n)]
    dbeta = list(dy)
    dx_hat = [dy[i] * gamma[i] for i in range(n)]
    mean_dx_hat = sum(dx_hat) / n
    mean_dx_hat_xhat = sum(dx_hat[i] * x_hat[i] for i in range(n)) / n
    dx = [inv_std * (dx_hat[i] - mean_dx_hat - x_hat[i] * mean_dx_hat_xhat) for i in range(n)]
    return dx, dgamma, dbeta


@dataclass
class TrainingMetrics:
    epochs_run: int
    best_epoch: int
    train_loss: float
    train_accuracy: float
    val_loss: float
    val_accuracy: float
    history: List[Dict[str, float]]


@dataclass
class Prediction:
    intent: str
    confidence: float
    second_intent: str
    second_confidence: float
    probabilities: List[Tuple[str, float]]


class NeuralIntentClassifier:
    """Two-layer LayerNorm MLP with Adam optimizer, written from scratch."""

    def __init__(
        self,
        labels: List[str],
        tokenizer: FeatureTokenizer,
        hidden_size: int = 64,
        seed: int = 42,
    ) -> None:
        self.labels = list(labels)
        self.label_to_id = {lbl: i for i, lbl in enumerate(self.labels)}
        self.tokenizer = tokenizer
        self.input_size = tokenizer.vocab_size
        self.hidden_size = hidden_size
        self.output_size = len(self.labels)
        self.rng = random.Random(seed)

        # He/Xavier initialization
        scale1 = math.sqrt(2.0 / max(self.input_size, 1))
        scale2 = math.sqrt(1.0 / max(self.hidden_size, 1))

        # Sparse-friendly layout: W1[in_idx][hidden_idx]
        self.W1: List[List[float]] = [
            [self.rng.gauss(0.0, scale1) for _ in range(self.hidden_size)]
            for _ in range(self.input_size)
        ]
        self.b1: List[float] = [0.0] * self.hidden_size
        self.gamma: List[float] = [1.0] * self.hidden_size
        self.beta: List[float] = [0.0] * self.hidden_size

        # W2[hidden_idx][class_idx]
        self.W2: List[List[float]] = [
            [self.rng.gauss(0.0, scale2) for _ in range(self.output_size)]
            for _ in range(self.hidden_size)
        ]
        self.b2: List[float] = [0.0] * self.output_size

    def _forward_sparse(
        self,
        x_sparse: Dict[int, float],
        training: bool = False,
        dropout: float = 0.0,
    ) -> Tuple[List[float], dict]:
        H = self.hidden_size
        C = self.output_size

        # Linear 1 (sparse dot product — only active features touched!)
        z1 = list(self.b1)
        for idx, val in x_sparse.items():
            row = self.W1[idx]
            for h in range(H):
                z1[h] += val * row[h]

        # LayerNorm
        ln_out, x_hat, _, inv_std = _layer_norm_forward(z1, self.gamma, self.beta)

        # LeakyReLU
        act = [v if v > 0.0 else LEAKY_ALPHA * v for v in ln_out]

        # Inverted dropout
        mask: Optional[List[float]] = None
        if training and dropout > 0.0:
            keep = 1.0 - dropout
            scale = 1.0 / keep
            mask = [scale if self.rng.random() < keep else 0.0 for _ in range(H)]
            act_drop = [act[h] * mask[h] for h in range(H)]
        else:
            act_drop = act

        # Linear 2
        logits = list(self.b2)
        for h in range(H):
            ah = act_drop[h]
            if ah == 0.0:
                continue
            row = self.W2[h]
            for c in range(C):
                logits[c] += ah * row[c]

        probs = softmax(logits)
        cache = {
            "x_sparse": x_sparse,
            "x_hat": x_hat,
            "inv_std": inv_std,
            "ln_out": ln_out,
            "act_drop": act_drop,
            "mask": mask,
            "probs": probs,
        }
        return probs, cache

    def _sample_loss_and_grads(
        self,
        x_sparse: Dict[int, float],
        target_id: int,
        label_smoothing: float = 0.05,
        dropout: float = 0.15,
    ) -> Tuple[float, dict]:
        probs, cache = self._forward_sparse(x_sparse, training=True, dropout=dropout)
        C = self.output_size
        H = self.hidden_size

        # Label-smoothed target distribution
        if label_smoothing > 0.0 and C > 1:
            smooth = label_smoothing / C
            target = [smooth] * C
            target[target_id] += 1.0 - label_smoothing
        else:
            target = [0.0] * C
            target[target_id] = 1.0

        loss = -sum(target[c] * math.log(max(probs[c], 1e-12)) for c in range(C))

        # dL/dlogits = probs - target
        dlogits = [probs[c] - target[c] for c in range(C)]

        # Gradients for W2 and b2
        act_drop = cache["act_drop"]
        db2 = dlogits
        dW2 = [[act_drop[h] * dlogits[c] for c in range(C)] for h in range(H)]

        # Backprop to act_drop
        dact_drop = [
            sum(self.W2[h][c] * dlogits[c] for c in range(C))
            for h in range(H)
        ]

        # Backprop through dropout
        mask = cache["mask"]
        dact = [dact_drop[h] * mask[h] for h in range(H)] if mask is not None else dact_drop

        # Backprop through LeakyReLU
        ln_out = cache["ln_out"]
        dln = [dact[h] * (1.0 if ln_out[h] > 0.0 else LEAKY_ALPHA) for h in range(H)]

        # Backprop through LayerNorm
        dz1, dgamma, dbeta = _layer_norm_backward(dln, cache["x_hat"], self.gamma, cache["inv_std"])

        # Gradients for active rows of W1 and b1
        db1 = dz1
        dW1_sparse: Dict[int, List[float]] = {
            idx: [val * dz1[h] for h in range(H)] for idx, val in x_sparse.items()
        }

        grads = {
            "dW1_sparse": dW1_sparse,
            "db1": db1,
            "dgamma": dgamma,
            "dbeta": dbeta,
            "dW2": dW2,
            "db2": db2,
        }
        return loss, grads

    def _snapshot_weights(self) -> dict:
        return {
            "W1": [list(r) for r in self.W1],
            "b1": list(self.b1),
            "gamma": list(self.gamma),
            "beta": list(self.beta),
            "W2": [list(r) for r in self.W2],
            "b2": list(self.b2),
        }

    def _restore_weights(self, snap: dict) -> None:
        self.W1 = [list(r) for r in snap["W1"]]
        self.b1 = list(snap["b1"])
        self.gamma = list(snap["gamma"])
        self.beta = list(snap["beta"])
        self.W2 = [list(r) for r in snap["W2"]]
        self.b2 = list(snap["b2"])

    def evaluate(self, samples: Sequence[Tuple[Dict[int, float], int]]) -> Tuple[float, float]:
        if not samples:
            return 0.0, 0.0
        total_loss = 0.0
        correct = 0
        for x_sparse, target_id in samples:
            probs, _ = self._forward_sparse(x_sparse, training=False, dropout=0.0)
            total_loss += -math.log(max(probs[target_id], 1e-12))
            pred_id = max(range(len(probs)), key=lambda i: probs[i])
            if pred_id == target_id:
                correct += 1
        n = len(samples)
        return total_loss / n, correct / n

    def fit(
        self,
        texts: Sequence[str],
        labels: Sequence[str],
        epochs: int = 85,
        learning_rate: float = 0.015,
        weight_decay: float = 1e-4,
        dropout: float = 0.15,
        label_smoothing: float = 0.05,
        val_ratio: float = 0.2,
        batch_size: int = 16,
    ) -> TrainingMetrics:
        """Train using mini-batch Adam with stratified train/val split."""
        if len(texts) != len(labels):
            raise ValueError("texts and labels must have the same length")

        # Group by label for stratified split
        by_class: Dict[int, List[Tuple[Dict[int, float], int]]] = {}
        for t, lbl in zip(texts, labels):
            cid = self.label_to_id[lbl]
            x = self.tokenizer.encode_sparse(t)
            if not x:
                continue
            by_class.setdefault(cid, []).append((x, cid))

        train_set: List[Tuple[Dict[int, float], int]] = []
        val_set: List[Tuple[Dict[int, float], int]] = []
        for cid, items in by_class.items():
            shuffled = list(items)
            self.rng.shuffle(shuffled)
            if val_ratio > 0 and len(shuffled) >= 4:
                n_val = max(1, int(round(len(shuffled) * val_ratio)))
                val_set.extend(shuffled[:n_val])
                train_set.extend(shuffled[n_val:])
            else:
                train_set.extend(shuffled)

        # Adam state buffers
        H = self.hidden_size
        C = self.output_size
        D = self.input_size

        mW1 = [[0.0] * H for _ in range(D)]
        vW1 = [[0.0] * H for _ in range(D)]
        mb1 = [0.0] * H
        vb1 = [0.0] * H
        mgamma = [0.0] * H
        vgamma = [0.0] * H
        mbeta = [0.0] * H
        vbeta = [0.0] * H
        mW2 = [[0.0] * C for _ in range(H)]
        vW2 = [[0.0] * C for _ in range(H)]
        mb2 = [0.0] * C
        vb2 = [0.0] * C

        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        best_score = (-1.0, -1e9)  # (val_acc, -val_loss)
        best_epoch = 0
        best_weights = self._snapshot_weights()
        history: List[Dict[str, float]] = []

        for epoch in range(1, epochs + 1):
            self.rng.shuffle(train_set)
            # Cosine LR decay down to 15% of initial LR
            progress = (epoch - 1) / max(epochs - 1, 1)
            lr = learning_rate * (0.15 + 0.85 * 0.5 * (1.0 + math.cos(math.pi * progress)))

            for start in range(0, len(train_set), batch_size):
                batch = train_set[start : start + batch_size]
                bsz = float(len(batch))

                gW1_sparse: Dict[int, List[float]] = {}
                gb1 = [0.0] * H
                ggamma = [0.0] * H
                gbeta = [0.0] * H
                gW2 = [[0.0] * C for _ in range(H)]
                gb2 = [0.0] * C

                for x_sparse, tid in batch:
                    _, grads = self._sample_loss_and_grads(
                        x_sparse, tid, label_smoothing=label_smoothing, dropout=dropout
                    )
                    for idx, row in grads["dW1_sparse"].items():
                        acc = gW1_sparse.get(idx)
                        if acc is None:
                            gW1_sparse[idx] = list(row)
                        else:
                            for h in range(H):
                                acc[h] += row[h]
                    for h in range(H):
                        gb1[h] += grads["db1"][h]
                        ggamma[h] += grads["dgamma"][h]
                        gbeta[h] += grads["dbeta"][h]
                        gr = grads["dW2"][h]
                        ar = gW2[h]
                        for c in range(C):
                            ar[c] += gr[c]
                    for c in range(C):
                        gb2[c] += grads["db2"][c]

                # Average gradients & compute global norm for clipping
                norm_sq = 0.0
                for row in gW1_sparse.values():
                    for h in range(H):
                        row[h] /= bsz
                        norm_sq += row[h] * row[h]
                for h in range(H):
                    gb1[h] /= bsz
                    ggamma[h] /= bsz
                    gbeta[h] /= bsz
                    norm_sq += gb1[h] ** 2 + ggamma[h] ** 2 + gbeta[h] ** 2
                    for c in range(C):
                        gW2[h][c] /= bsz
                        norm_sq += gW2[h][c] ** 2
                for c in range(C):
                    gb2[c] /= bsz
                    norm_sq += gb2[c] ** 2

                max_norm = 5.0
                grad_norm = math.sqrt(norm_sq)
                clip = (max_norm / grad_norm) if grad_norm > max_norm else 1.0

                step += 1
                bc1 = 1.0 - (beta1 ** step)
                bc2 = 1.0 - (beta2 ** step)

                # Update sparse active W1 rows with Adam + decoupled weight decay
                for idx, row in gW1_sparse.items():
                    w_row = self.W1[idx]
                    m_row = mW1[idx]
                    v_row = vW1[idx]
                    for h in range(H):
                        g = row[h] * clip
                        m_row[h] = beta1 * m_row[h] + (1.0 - beta1) * g
                        v_row[h] = beta2 * v_row[h] + (1.0 - beta2) * (g * g)
                        m_hat = m_row[h] / bc1
                        v_hat = v_row[h] / bc2
                        w_row[h] = w_row[h] * (1.0 - lr * weight_decay) - lr * m_hat / (math.sqrt(v_hat) + eps)

                # Update b1, gamma, beta
                for h in range(H):
                    g = gb1[h] * clip
                    mb1[h] = beta1 * mb1[h] + (1.0 - beta1) * g
                    vb1[h] = beta2 * vb1[h] + (1.0 - beta2) * (g * g)
                    self.b1[h] -= lr * (mb1[h] / bc1) / (math.sqrt(vb1[h] / bc2) + eps)

                    gg = ggamma[h] * clip
                    mgamma[h] = beta1 * mgamma[h] + (1.0 - beta1) * gg
                    vgamma[h] = beta2 * vgamma[h] + (1.0 - beta2) * (gg * gg)
                    self.gamma[h] -= lr * (mgamma[h] / bc1) / (math.sqrt(vgamma[h] / bc2) + eps)

                    gb = gbeta[h] * clip
                    mbeta[h] = beta1 * mbeta[h] + (1.0 - beta1) * gb
                    vbeta[h] = beta2 * vbeta[h] + (1.0 - beta2) * (gb * gb)
                    self.beta[h] -= lr * (mbeta[h] / bc1) / (math.sqrt(vbeta[h] / bc2) + eps)

                # Update W2
                for h in range(H):
                    w_row = self.W2[h]
                    m_row = mW2[h]
                    v_row = vW2[h]
                    g_row = gW2[h]
                    for c in range(C):
                        g = g_row[c] * clip
                        m_row[c] = beta1 * m_row[c] + (1.0 - beta1) * g
                        v_row[c] = beta2 * v_row[c] + (1.0 - beta2) * (g * g)
                        m_hat = m_row[c] / bc1
                        v_hat = v_row[c] / bc2
                        w_row[c] = w_row[c] * (1.0 - lr * weight_decay) - lr * m_hat / (math.sqrt(v_hat) + eps)

                # Update b2
                for c in range(C):
                    g = gb2[c] * clip
                    mb2[c] = beta1 * mb2[c] + (1.0 - beta1) * g
                    vb2[c] = beta2 * vb2[c] + (1.0 - beta2) * (g * g)
                    self.b2[c] -= lr * (mb2[c] / bc1) / (math.sqrt(vb2[c] / bc2) + eps)

            tr_loss, tr_acc = self.evaluate(train_set)
            va_loss, va_acc = self.evaluate(val_set) if val_set else (tr_loss, tr_acc)
            history.append(
                {
                    "epoch": float(epoch),
                    "lr": round(lr, 6),
                    "train_loss": round(tr_loss, 4),
                    "train_acc": round(tr_acc, 4),
                    "val_loss": round(va_loss, 4),
                    "val_acc": round(va_acc, 4),
                }
            )

            score = (va_acc, -va_loss)
            if score > best_score:
                best_score = score
                best_epoch = epoch
                best_weights = self._snapshot_weights()

        self._restore_weights(best_weights)
        tr_loss, tr_acc = self.evaluate(train_set)
        va_loss, va_acc = self.evaluate(val_set) if val_set else (tr_loss, tr_acc)
        return TrainingMetrics(
            epochs_run=epochs,
            best_epoch=best_epoch,
            train_loss=tr_loss,
            train_accuracy=tr_acc,
            val_loss=va_loss,
            val_accuracy=va_acc,
            history=history,
        )

    def predict(self, text: str, top_k: int = 4) -> Prediction:
        x_sparse = self.tokenizer.encode_sparse(text)
        if not x_sparse or self.output_size == 0:
            return Prediction(
                intent="unknown",
                confidence=0.0,
                second_intent="unknown",
                second_confidence=0.0,
                probabilities=[],
            )
        probs, _ = self._forward_sparse(x_sparse, training=False, dropout=0.0)
        ranked = sorted(
            [(self.labels[i], probs[i]) for i in range(self.output_size)],
            key=lambda item: item[1],
            reverse=True,
        )
        top_intent, top_conf = ranked[0]
        sec_intent, sec_conf = ranked[1] if len(ranked) > 1 else ("unknown", 0.0)
        return Prediction(
            intent=top_intent,
            confidence=top_conf,
            second_intent=sec_intent,
            second_confidence=sec_conf,
            probabilities=ranked[:top_k],
        )

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0",
            "architecture": "SparseTFIDF-Linear-LayerNorm-LeakyReLU-Dropout-Linear-Softmax",
            "labels": self.labels,
            "hidden_size": self.hidden_size,
            "tokenizer": self.tokenizer.to_dict(),
            "weights": {
                "W1": [[round(x, 6) for x in row] for row in self.W1],
                "b1": [round(x, 6) for x in self.b1],
                "gamma": [round(x, 6) for x in self.gamma],
                "beta": [round(x, 6) for x in self.beta],
                "W2": [[round(x, 6) for x in row] for row in self.W2],
                "b2": [round(x, 6) for x in self.b2],
            },
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: Path) -> "NeuralIntentClassifier":
        data = json.loads(path.read_text(encoding="utf-8"))
        tokenizer = FeatureTokenizer.from_dict(data["tokenizer"])
        model = cls(
            labels=data["labels"],
            tokenizer=tokenizer,
            hidden_size=int(data["hidden_size"]),
        )
        w = data["weights"]
        model.W1 = w["W1"]
        model.b1 = w["b1"]
        model.gamma = w["gamma"]
        model.beta = w["beta"]
        model.W2 = w["W2"]
        model.b2 = w["b2"]
        return model

    def check_gradients(self, text: str, target_label: str, eps: float = 1e-5) -> float:
        """Finite-difference check verifying analytical backprop matches numerical grads."""
        x_sparse = self.tokenizer.encode_sparse(text)
        tid = self.label_to_id[target_label]
        _, grads = self._sample_loss_and_grads(x_sparse, tid, label_smoothing=0.0, dropout=0.0)

        def _loss_only() -> float:
            p, _ = self._forward_sparse(x_sparse, training=False, dropout=0.0)
            return -math.log(max(p[tid], 1e-12))

        max_rel_err = 0.0

        # Sample checks across b2, W2, gamma, beta, b1, and active W1 rows
        checks: List[Tuple[str, Tuple[int, ...], float]] = []
        for c in range(min(3, self.output_size)):
            checks.append(("b2", (c,), grads["db2"][c]))
        for h in range(min(2, self.hidden_size)):
            checks.append(("gamma", (h,), grads["dgamma"][h]))
            checks.append(("beta", (h,), grads["dbeta"][h]))
            checks.append(("b1", (h,), grads["db1"][h]))
            for c in range(min(2, self.output_size)):
                checks.append(("W2", (h, c), grads["dW2"][h][c]))
        for idx in list(grads["dW1_sparse"].keys())[:2]:
            for h in range(min(2, self.hidden_size)):
                checks.append(("W1", (idx, h), grads["dW1_sparse"][idx][h]))

        for name, coord, ana_grad in checks:
            if name in ("b2", "gamma", "beta", "b1"):
                arr = getattr(self, name)
                orig = arr[coord[0]]
                arr[coord[0]] = orig + eps
                lp = _loss_only()
                arr[coord[0]] = orig - eps
                lm = _loss_only()
                arr[coord[0]] = orig
            else:
                mat = getattr(self, name)
                orig = mat[coord[0]][coord[1]]
                mat[coord[0]][coord[1]] = orig + eps
                lp = _loss_only()
                mat[coord[0]][coord[1]] = orig - eps
                lm = _loss_only()
                mat[coord[0]][coord[1]] = orig
            num_grad = (lp - lm) / (2.0 * eps)
            denom = max(1e-7, abs(ana_grad) + abs(num_grad))
            rel = abs(ana_grad - num_grad) / denom
            max_rel_err = max(max_rel_err, rel)

        return max_rel_err
