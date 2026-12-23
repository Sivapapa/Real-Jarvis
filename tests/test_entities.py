"""Tests for deterministic entity/slot extraction."""

from __future__ import annotations

import unittest

from jarvis.brain.entities import extract_entities


class TestEntities(unittest.TestCase):
    def test_open_app_and_url(self) -> None:
        self.assertEqual(extract_entities("open_app", "please launch Google Chrome")["app"].lower(), "google chrome")
        self.assertEqual(extract_entities("open_url", "open gmail")["url"], "https://mail.google.com")
        self.assertEqual(extract_entities("open_url", "go to localhost:3000")["url"], "http://localhost:3000")

    def test_search_and_youtube(self) -> None:
        self.assertEqual(extract_entities("web_search", "google python tutorials")["query"], "python tutorials")
        yt = extract_entities("youtube_search", "search youtube for lofi beats")["query"]
        self.assertEqual(yt, "lofi beats")

    def test_files_and_content(self) -> None:
        e = extract_entities("create_file", "save a file named summary.md with hello world")
        self.assertEqual(e["path"], "summary.md")
        self.assertEqual(e["content"], "hello world")
        d = extract_entities("delete_file", "remove temp.log")
        self.assertEqual(d["path"], "temp.log")

    def test_math_and_timers(self) -> None:
        self.assertEqual(extract_entities("calculate", "what is twenty five times four")["expression"], "25 * 4")
        t = extract_entities("set_timer", "remind me in 2 minutes to stretch")
        self.assertEqual(t["seconds"], 120)
        self.assertEqual(t["label"], "stretch")

    def test_hotkeys_volume_and_teach(self) -> None:
        self.assertEqual(extract_entities("press_hotkey", "close this window")["hotkey"], "alt+f4")
        self.assertEqual(extract_entities("set_volume", "set volume to 45")["level"], 45)
        self.assertEqual(extract_entities("set_volume", "mute audio")["mode"], "mute")
        tc = extract_entities("teach_command", "when i say check mail do open gmail")
        self.assertEqual(tc["phrase"], "check mail")
        self.assertEqual(tc["target"], "open gmail")


if __name__ == "__main__":
    unittest.main()
