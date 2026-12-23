"""Extension interfaces for future JARVIS capabilities (custom TTS, vision, screen, camera, multi-model)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List


class JarvisPlugin(ABC):
    """Base plugin contract for future independently trained specialized models."""
    name: str
    modality: str  # "voice" | "vision" | "screen" | "camera" | "reasoning"

    @abstractmethod
    def available(self) -> bool:
        raise NotImplementedError

    @abstractmethod
    def run(self, payload: dict) -> dict:
        raise NotImplementedError


class PluginManager:
    """Registry allowing future vision/camera/voice models to plug in cleanly."""

    def __init__(self) -> None:
        self._plugins: Dict[str, JarvisPlugin] = {}

    def register(self, plugin: JarvisPlugin) -> None:
        self._plugins[plugin.name] = plugin

    def list_plugins(self) -> List[Dict[str, str]]:
        return [
            {"name": p.name, "modality": p.modality, "status": "ready" if p.available() else "offline"}
            for p in self._plugins.values()
        ]
