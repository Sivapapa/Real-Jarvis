"""Cross-platform configuration for JARVIS personal AI assistant."""

from __future__ import annotations

import os
import platform
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
LOGS_DIR = BASE_DIR / "logs"
MODELS_DIR = DATA_DIR / "models"
DOWNLOADS_DIR = DATA_DIR / "downloads"

SYSTEM_OS = platform.system().lower()  # "darwin", "windows", "linux"


@dataclass
class AssistantConfig:
    # Identity
    assistant_name: str = "JARVIS"
    owner_name: str = field(default_factory=lambda: os.environ.get("JARVIS_OWNER", "Boss"))

    # Paths
    intents_path: Path = DATA_DIR / "intents.json"
    user_intents_path: Path = DATA_DIR / "user_intents.json"
    model_weights_path: Path = DATA_DIR / "model_weights.json"
    voiceprint_path: Path = DATA_DIR / "owner_voiceprint.json"
    memory_path: Path = DATA_DIR / "memory.json"
    memory_db_path: Path = DATA_DIR / "jarvis_memory.db"
    notes_path: Path = DATA_DIR / "notes.json"
    audit_log_path: Path = LOGS_DIR / "audit.jsonl"
    downloads_dir: Path = DOWNLOADS_DIR
    monitors_path: Path = DATA_DIR / "monitors.json"

    # Neural model hyperparameters
    hidden_size: int = 56
    epochs: int = 40
    learning_rate: float = 0.022
    weight_decay: float = 2e-3
    dropout: float = 0.25
    label_smoothing: float = 0.08
    confidence_threshold: float = 0.50
    min_margin: float = 0.12
    random_seed: int = 42

    # Owner-only speaker verification settings
    owner_voice_lock_enabled: bool = True
    voice_lock_mode: str = "balanced"  # "strict" | "balanced" | "lenient"
    require_enrollment_for_voice: bool = True

    # Safety settings
    dry_run: bool = False
    require_confirmation: bool = True
    double_esc_window_sec: float = 0.85
    confirm_timeout_sec: float = 60.0
    workspace_root: Path = field(default_factory=lambda: Path.home())
    max_download_mb: int = 25

    # Online / offline mode
    offline_mode: bool = False
    request_timeout_sec: int = 8

    # Voice & Indian-English STT settings
    voice_enabled: bool = True
    tts_enabled: bool = True
    sample_rate: int = 16000
    chunk_ms: int = 30
    vad_threshold: float = 0.018
    vad_silence_ms: int = 750
    max_utterance_sec: float = 15.0
    stt_backend: str = "auto"  # "auto", "vosk", "faster_whisper", "none"
    stt_language_hint: str = "en-IN"  # Indian-accented English
    vosk_model_path: str = field(
        default_factory=lambda: os.environ.get(
            "VOSK_MODEL_PATH",
            str(MODELS_DIR / "vosk-model-en-in")
            if (MODELS_DIR / "vosk-model-en-in").exists()
            else str(DATA_DIR / "vosk-model"),
        )
    )
    whisper_model_size: str = "base"

    # Desktop <-> Android LAN sync settings
    sync_host: str = "0.0.0.0"
    sync_port: int = 8765
    sync_token_path: Path = DATA_DIR / "sync_token.txt"

    # Hotkeys & HUD
    summon_hotkey: str = "<ctrl>+<space>"
    toggle_input_hotkey: str = "<ctrl>+d"
    hud_alpha: float = 0.95
    hud_width: int = 620

    def ensure_dirs(self) -> None:
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        LOGS_DIR.mkdir(parents=True, exist_ok=True)
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        DOWNLOADS_DIR.mkdir(parents=True, exist_ok=True)
