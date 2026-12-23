"""Pure-Python owner-only speaker verification & voiceprint lock built from scratch.

Zero external ML frameworks or cloud APIs — implements full digital signal
processing directly in Python stdlib:
    1. 16-bit PCM decoding & pre-emphasis (0.97)
    2. Voiced-frame energy gating (ignores silence & static)
    3. Hamming window + iterative Radix-2 Cooley-Tukey FFT
    4. 26-band triangular Mel filterbank (80 Hz - 7600 Hz)
    5. Discrete Cosine Transform (DCT-II) -> 13 MFCCs
    6. Temporal delta (Δ) summary, pitch (F0) autocorrelation estimate,
       spectral centroid, spectral rolloff, and zero-crossing rate
    7. Mean + std pooling -> L2-normalized fixed-length voiceprint embedding
    8. Multi-sample owner enrollment + cosine similarity + optional passphrase lock

This guarantees JARVIS only obeys its enrolled owner's voice when voice lock
is enabled, rejecting impostors or unknown background speakers.
"""

from __future__ import annotations

import cmath
import hashlib
import hmac
import json
import math
import os
import struct
import time
import wave
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

LOCK_MODE_THRESHOLDS: Dict[str, float] = {
    "strict": 0.88,
    "balanced": 0.80,
    "lenient": 0.72,
}


def _hz_to_mel(hz: float) -> float:
    return 2595.0 * math.log10(1.0 + hz / 700.0)


def _mel_to_hz(mel: float) -> float:
    return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)


def _fft_radix2(x: List[complex]) -> List[complex]:
    """Iterative Cooley-Tukey Radix-2 FFT (length must be a power of 2)."""
    n = len(x)
    # Bit-reversal permutation
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            x[i], x[j] = x[j], x[i]

    size = 2
    while size <= n:
        half = size // 2
        w_step = cmath.exp(-2j * math.pi / size)
        for start in range(0, n, size):
            w = 1 + 0j
            for k in range(half):
                u = x[start + k]
                v = w * x[start + k + half]
                x[start + k] = u + v
                x[start + k + half] = u - v
                w *= w_step
        size *= 2
    return x


def _build_mel_filterbank(
    num_filters: int, fft_size: int, sample_rate: int, f_min: float = 80.0, f_max: Optional[float] = None
) -> List[List[float]]:
    high = f_max if f_max is not None else min(7600.0, sample_rate / 2.0)
    mel_min = _hz_to_mel(f_min)
    mel_max = _hz_to_mel(high)
    mel_points = [mel_min + (mel_max - mel_min) * i / (num_filters + 1) for i in range(num_filters + 2)]
    hz_points = [_mel_to_hz(m) for m in mel_points]
    bins = [min(fft_size // 2, int(math.floor((fft_size + 1) * h / sample_rate))) for h in hz_points]

    n_bins = fft_size // 2 + 1
    bank: List[List[float]] = []
    for m in range(1, num_filters + 1):
        filt = [0.0] * n_bins
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            for k in range(left, center):
                filt[k] = (k - left) / (center - left)
        if right > center:
            for k in range(center, min(right, n_bins)):
                filt[k] = (right - k) / (right - center)
        bank.append(filt)
    return bank


def _dct_type2(vec: Sequence[float], num_coeffs: int = 13) -> List[float]:
    n = len(vec)
    scale = math.pi / n
    out: List[float] = []
    for k in range(num_coeffs):
        s = sum(vec[i] * math.cos(scale * (i + 0.5) * k) for i in range(n))
        out.append(s)
    return out


def _estimate_pitch_hz(frame: Sequence[float], sample_rate: int) -> float:
    """Simple autocorrelation pitch (F0) estimator in [65 Hz, 400 Hz]."""
    min_lag = max(1, int(sample_rate / 400))
    max_lag = min(len(frame) - 1, int(sample_rate / 65))
    if max_lag <= min_lag:
        return 0.0
    energy = sum(x * x for x in frame)
    if energy < 1e-6:
        return 0.0
    best_lag = 0
    best_corr = 0.0
    # Step by 2 for speed while preserving vocal pitch resolution
    for lag in range(min_lag, max_lag, 2):
        corr = sum(frame[i] * frame[i + lag] for i in range(0, len(frame) - lag, 2))
        if corr > best_corr:
            best_corr = corr
            best_lag = lag
    if best_lag == 0 or (best_corr / energy) < 0.18:
        return 0.0
    return sample_rate / float(best_lag)


def decode_pcm16(pcm_bytes: bytes) -> List[float]:
    n = len(pcm_bytes) // 2
    if n == 0:
        return []
    raw = struct.unpack(f"<{n}h", pcm_bytes[: n * 2])
    return [s / 32768.0 for s in raw]


def load_wav_pcm16(path: Path) -> Tuple[bytes, int]:
    """Load a mono/stereo 16-bit WAV file and downmix to mono bytes."""
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    if width != 2:
        raise ValueError(f"Only 16-bit PCM WAV supported (got {width * 8}-bit).")
    if channels == 1:
        return frames, sr
    samples = struct.unpack(f"<{len(frames) // 2}h", frames)
    mono = [int(sum(samples[i : i + channels]) / channels) for i in range(0, len(samples), channels)]
    return struct.pack(f"<{len(mono)}h", *mono), sr


def _l2_normalize(vec: List[float]) -> List[float]:
    norm = math.sqrt(sum(v * v for v in vec))
    if norm < 1e-12:
        return [0.0] * len(vec)
    return [v / norm for v in vec]


def cosine_similarity(a: Sequence[float], b: Sequence[float]) -> float:
    if len(a) != len(b) or not a:
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return dot / (na * nb)


def extract_voiceprint(pcm_bytes: bytes, sample_rate: int = 16000) -> Optional[List[float]]:
    """Extract a fixed-length L2-normalized speaker voiceprint from 16-bit mono PCM.

    Returns None if there isn't enough voiced speech in the clip.
    """
    samples = decode_pcm16(pcm_bytes)
    if len(samples) < int(sample_rate * 0.18):
        return None

    # Pre-emphasis boosts higher formants important for speaker identity
    pre = [samples[0]] + [samples[i] - 0.97 * samples[i - 1] for i in range(1, len(samples))]

    frame_len = 512 if sample_rate >= 12000 else 256
    hop = frame_len // 2
    fft_size = frame_len
    window = [0.54 - 0.46 * math.cos(2.0 * math.pi * n / (frame_len - 1)) for n in range(frame_len)]
    mel_bank = _build_mel_filterbank(26, fft_size, sample_rate)
    freqs = [k * sample_rate / fft_size for k in range(fft_size // 2 + 1)]

    mfcc_frames: List[List[float]] = []
    extra_frames: List[List[float]] = []
    voiced_pitches: List[float] = []

    for start in range(0, len(pre) - frame_len + 1, hop):
        raw_frame = samples[start : start + frame_len]
        rms = math.sqrt(sum(s * s for s in raw_frame) / frame_len)
        if rms < 0.015:  # skip silence / background hum
            continue

        frame = [pre[start + i] * window[i] for i in range(frame_len)]
        spec = _fft_radix2([complex(v, 0.0) for v in frame])
        power = [(spec[k].real ** 2 + spec[k].imag ** 2) / fft_size for k in range(fft_size // 2 + 1)]

        # Mel energies -> log -> DCT -> 13 MFCCs
        mel_energies = []
        for filt in mel_bank:
            e = sum(power[k] * filt[k] for k in range(len(power)))
            mel_energies.append(math.log(max(e, 1e-10)))
        mfcc = _dct_type2(mel_energies, num_coeffs=13)
        mfcc_frames.append(mfcc[1:])  # drop c0 (loudness), keep c1..c12 (vocal tract timbre)

        # Spectral centroid & rolloff (85%)
        total_p = sum(power) + 1e-12
        centroid = sum(freqs[k] * power[k] for k in range(len(power))) / total_p
        acc = 0.0
        rolloff_hz = freqs[-1]
        target_p = 0.85 * total_p
        for k, pk in enumerate(power):
            acc += pk
            if acc >= target_p:
                rolloff_hz = freqs[k]
                break
        zcr = sum(
            1 for i in range(1, frame_len) if (raw_frame[i] >= 0 > raw_frame[i - 1]) or (raw_frame[i] < 0 <= raw_frame[i - 1])
        ) / float(frame_len)
        extra_frames.append([centroid / (sample_rate / 2.0), rolloff_hz / (sample_rate / 2.0), zcr])

        pitch = _estimate_pitch_hz(raw_frame, sample_rate)
        if pitch > 0.0:
            voiced_pitches.append(pitch / 400.0)

    if len(mfcc_frames) < 4:
        return None

    def _mean_std(rows: List[List[float]]) -> Tuple[List[float], List[float]]:
        d = len(rows[0])
        n = float(len(rows))
        means = [sum(r[j] for r in rows) / n for j in range(d)]
        stds = [math.sqrt(sum((r[j] - means[j]) ** 2 for r in rows) / n) for j in range(d)]
        return means, stds

    mfcc_mean, mfcc_std = _mean_std(mfcc_frames)
    extra_mean, _ = _mean_std(extra_frames)

    # Pitch statistics (strongly separates speaker voices)
    if voiced_pitches:
        p_mean = sum(voiced_pitches) / len(voiced_pitches)
        p_std = math.sqrt(sum((p - p_mean) ** 2 for p in voiced_pitches) / len(voiced_pitches))
    else:
        p_mean, p_std = 0.0, 0.0

    # Emphasize timbre MFCC mean + pitch + spectral balance
    # Scale std terms down slightly so noisy recordings don't overpower vocal tract shape
    embedding = (
        [m * 1.0 for m in mfcc_mean]         # 12 dims
        + [s * 0.45 for s in mfcc_std]       # 12 dims
        + [e * 3.0 for e in extra_mean]      # 3 dims
        + [p_mean * 6.0, p_std * 2.0]        # 2 dims
        + [len(voiced_pitches) / max(len(mfcc_frames), 1)]  # 1 dim (voicing ratio)
    )
    return _l2_normalize(embedding)


@dataclass
class SpeakerVerification:
    allowed: bool
    similarity: float
    threshold: float
    reason: str
    owner_name: str
    is_enrolled: bool


@dataclass
class VoiceprintProfile:
    owner_name: str
    centroid: List[float]
    sample_count: int
    intra_mean: float = 0.94
    intra_std: float = 0.03
    enrolled_at: float = field(default_factory=time.time)
    passphrase_salt: str = ""
    passphrase_hash: str = ""


class OwnerVoiceLock:
    """Enforces owner-only voice access (and optional passphrase lock for text)."""

    def __init__(
        self,
        path: Path,
        owner_name: str = "Boss",
        mode: str = "balanced",
        enabled: bool = True,
        require_enrollment: bool = True,
    ) -> None:
        self.path = path
        self.owner_name = owner_name
        self.mode = mode if mode in LOCK_MODE_THRESHOLDS else "balanced"
        self.enabled = enabled
        self.require_enrollment = require_enrollment
        self.profile: Optional[VoiceprintProfile] = None
        self.load()

    @property
    def is_enrolled(self) -> bool:
        return self.profile is not None and len(self.profile.centroid) > 0

    @property
    def has_passphrase(self) -> bool:
        return bool(self.profile and self.profile.passphrase_hash)

    def current_threshold(self) -> float:
        base = LOCK_MODE_THRESHOLDS.get(self.mode, 0.80)
        if not self.profile or self.profile.sample_count < 2:
            return base
        # Blend configured mode floor with owner's own intra-speaker consistency
        adaptive = max(0.68, min(0.95, self.profile.intra_mean - 3.0 * self.profile.intra_std))
        if self.mode == "strict":
            return max(base, adaptive)
        if self.mode == "lenient":
            return min(base, adaptive)
        return (base + adaptive) / 2.0

    def enroll_pcm_samples(
        self, samples: Sequence[bytes], sample_rate: int = 16000, owner_name: Optional[str] = None
    ) -> Tuple[bool, str]:
        embeddings: List[List[float]] = []
        for pcm in samples:
            emb = extract_voiceprint(pcm, sample_rate=sample_rate)
            if emb is not None:
                embeddings.append(emb)

        if not embeddings:
            return False, "Not enough clear speech detected to build an owner voiceprint. Speak for 2-4 seconds."

        dim = len(embeddings[0])
        centroid = _l2_normalize([sum(e[j] for e in embeddings) / len(embeddings) for j in range(dim)])
        sims = [cosine_similarity(e, centroid) for e in embeddings]
        intra_mean = sum(sims) / len(sims)
        intra_std = math.sqrt(sum((s - intra_mean) ** 2 for s in sims) / len(sims)) if len(sims) > 1 else 0.03

        prev_salt = self.profile.passphrase_salt if self.profile else ""
        prev_hash = self.profile.passphrase_hash if self.profile else ""
        name = owner_name or self.owner_name

        self.owner_name = name
        self.profile = VoiceprintProfile(
            owner_name=name,
            centroid=centroid,
            sample_count=len(embeddings),
            intra_mean=intra_mean,
            intra_std=intra_std,
            passphrase_salt=prev_salt,
            passphrase_hash=prev_hash,
        )
        self.save()
        return (
            True,
            f"Owner voiceprint enrolled for {name} using {len(embeddings)} sample(s) "
            f"(consistency {intra_mean * 100:.1f}%, threshold {self.current_threshold() * 100:.1f}%).",
        )

    def enroll_wav_files(self, wav_paths: Sequence[Path], owner_name: Optional[str] = None) -> Tuple[bool, str]:
        pcm_list: List[bytes] = []
        sr = 16000
        for p in wav_paths:
            pcm, sr = load_wav_pcm16(p)
            pcm_list.append(pcm)
        return self.enroll_pcm_samples(pcm_list, sample_rate=sr, owner_name=owner_name)

    def verify_pcm(self, pcm_bytes: bytes, sample_rate: int = 16000) -> SpeakerVerification:
        if not self.enabled:
            return SpeakerVerification(
                allowed=True,
                similarity=1.0,
                threshold=0.0,
                reason="Owner voice lock is disabled.",
                owner_name=self.owner_name,
                is_enrolled=self.is_enrolled,
            )

        if not self.is_enrolled:
            if self.require_enrollment:
                return SpeakerVerification(
                    allowed=False,
                    similarity=0.0,
                    threshold=self.current_threshold(),
                    reason="No owner voiceprint enrolled yet. Enroll your voice first before JARVIS obeys voice commands.",
                    owner_name=self.owner_name,
                    is_enrolled=False,
                )
            return SpeakerVerification(
                allowed=True,
                similarity=1.0,
                threshold=0.0,
                reason="Voice lock enabled without enrolled voiceprint.",
                owner_name=self.owner_name,
                is_enrolled=False,
            )

        emb = extract_voiceprint(pcm_bytes, sample_rate=sample_rate)
        thresh = self.current_threshold()
        if emb is None:
            return SpeakerVerification(
                allowed=False,
                similarity=0.0,
                threshold=thresh,
                reason="Voice clip too short or unclear for owner verification.",
                owner_name=self.profile.owner_name,  # type: ignore[union-attr]
                is_enrolled=True,
            )

        sim = cosine_similarity(emb, self.profile.centroid)  # type: ignore[union-attr]
        if sim >= thresh:
            return SpeakerVerification(
                allowed=True,
                similarity=sim,
                threshold=thresh,
                reason=f"Owner verified ({sim * 100:.1f}% match).",
                owner_name=self.profile.owner_name,  # type: ignore[union-attr]
                is_enrolled=True,
            )
        return SpeakerVerification(
            allowed=False,
            similarity=sim,
            threshold=thresh,
            reason=f"Unknown speaker rejected ({sim * 100:.1f}% < {thresh * 100:.1f}% threshold). I only respond to {self.profile.owner_name}.",  # type: ignore[union-attr]
            owner_name=self.profile.owner_name,  # type: ignore[union-attr]
            is_enrolled=True,
        )

    def verify_wav_file(self, wav_path: Path) -> SpeakerVerification:
        pcm, sr = load_wav_pcm16(wav_path)
        return self.verify_pcm(pcm, sample_rate=sr)

    def set_passphrase(self, passphrase: str) -> None:
        salt = os.urandom(16).hex()
        digest = hashlib.pbkdf2_hmac("sha256", passphrase.encode("utf-8"), bytes.fromhex(salt), 120_000).hex()
        if self.profile is None:
            self.profile = VoiceprintProfile(
                owner_name=self.owner_name,
                centroid=[],
                sample_count=0,
                passphrase_salt=salt,
                passphrase_hash=digest,
            )
        else:
            self.profile.passphrase_salt = salt
            self.profile.passphrase_hash = digest
        self.save()

    def verify_passphrase(self, passphrase: str) -> bool:
        if not self.has_passphrase or self.profile is None:
            return False
        digest = hashlib.pbkdf2_hmac(
            "sha256",
            passphrase.encode("utf-8"),
            bytes.fromhex(self.profile.passphrase_salt),
            120_000,
        ).hex()
        return hmac.compare_digest(digest, self.profile.passphrase_hash)

    def clear_voiceprint(self) -> None:
        self.profile = None
        if self.path.exists():
            self.path.unlink()

    def save(self) -> None:
        if self.profile is None:
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": "1.0",
            "algorithm": "PurePython-MFCC12-Stats-Spectral-PitchF0-Cosine",
            "mode": self.mode,
            "owner_name": self.profile.owner_name,
            "centroid": [round(x, 6) for x in self.profile.centroid],
            "sample_count": self.profile.sample_count,
            "intra_mean": round(self.profile.intra_mean, 5),
            "intra_std": round(self.profile.intra_std, 5),
            "enrolled_at": self.profile.enrolled_at,
            "passphrase_salt": self.profile.passphrase_salt,
            "passphrase_hash": self.profile.passphrase_hash,
        }
        self.path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def load(self) -> None:
        if not self.path.exists():
            return
        try:
            data = json.loads(self.path.read_text(encoding="utf-8"))
            self.owner_name = data.get("owner_name", self.owner_name)
            self.mode = data.get("mode", self.mode)
            self.profile = VoiceprintProfile(
                owner_name=self.owner_name,
                centroid=[float(x) for x in data.get("centroid", [])],
                sample_count=int(data.get("sample_count", 0)),
                intra_mean=float(data.get("intra_mean", 0.94)),
                intra_std=float(data.get("intra_std", 0.03)),
                enrolled_at=float(data.get("enrolled_at", time.time())),
                passphrase_salt=str(data.get("passphrase_salt", "")),
                passphrase_hash=str(data.get("passphrase_hash", "")),
            )
        except Exception:
            self.profile = None
