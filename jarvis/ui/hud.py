"""JARVIS floating top-center desktop HUD overlay built with Tkinter (zero extra GUI installs).

Features:
    - Frameless translucent dark HUD pill (draggable, always-on-top)
    - Owner-only Voice ID shield badge (ENROLL / OWNER LOCKED / REJECTED)
    - One-click Voice ID enrollment modal (mic recording or WAV files + sensitivity mode)
    - Online / Offline mode toggle right in the HUD
    - Animated 16-bar live voice waveform driven by VAD RMS amplitude
    - Seamless Voice <-> Text toggle (Ctrl+D) & global Ctrl+Space summon
    - Double-Esc kill switch (in-HUD always + global via pynput)
    - Inline Amber Risk Confirmation card ([Allow Once] / [Cancel])
    - Teach modal & local Audit Log drawer
"""

from __future__ import annotations

import math
import queue
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, font as tkfont
from typing import Optional

from ..core.assistant import AssistantEvent, JarvisAssistant
from ..safety.kill_switch import DoubleEscDetector, GlobalHotkeyListener
from ..voice.pipeline import VoicePipeline
from ..voice.speaker_id import SpeakerVerification

BG_MAIN = "#060B18"
BG_SURFACE = "#0F172A"
BG_INPUT = "#16223D"
BORDER = "#1E3A5F"
TEXT_PRIMARY = "#F1F5F9"
TEXT_MUTED = "#94A3B8"
ACCENT_CYAN = "#22D3EE"
ACCENT_INDIGO = "#6366F1"
STATUS_IDLE = "#38BDF8"
STATUS_LISTEN = "#22C55E"
STATUS_THINK = "#818CF8"
STATUS_CONFIRM = "#F59E0B"
STATUS_ACT = "#06B6D4"
STATUS_STOP = "#EF4444"
CONFIRM_BG = "#2A1F0A"
CONFIRM_BORDER = "#F59E0B"


class JarvisHUD:
    """Floating top-center HUD wrapping JarvisAssistant."""

    def __init__(self, assistant: JarvisAssistant, enable_voice: bool = True) -> None:
        self.assistant = assistant
        self.enable_voice = enable_voice

        self._events: "queue.Queue[AssistantEvent]" = queue.Queue()
        self._esc_detector = DoubleEscDetector(window_sec=assistant.config.double_esc_window_sec)
        self._mic_rms = 0.0
        self._mic_speaking = False
        self._state = "idle"
        self._phase = 0.0
        self._audit_open = False
        self._drag_x = 0
        self._drag_y = 0
        self._active_confirm_id: Optional[str] = None
        self._hidden = False

        self.root = tk.Tk()
        self.root.title("JARVIS")
        self.root.configure(bg=BG_MAIN)
        self.root.overrideredirect(True)
        self.root.attributes("-topmost", True)
        try:
            self.root.attributes("-alpha", assistant.config.hud_alpha)
        except Exception:
            pass

        self.width = assistant.config.hud_width
        self._position_top_center()

        self.f_title = tkfont.Font(family="Helvetica", size=11, weight="bold")
        self.f_body = tkfont.Font(family="Helvetica", size=10)
        self.f_small = tkfont.Font(family="Helvetica", size=8)
        self.f_mono = tkfont.Font(family="Courier", size=9)

        self.voice = VoicePipeline(
            config=assistant.config,
            on_transcript=self._on_voice_transcript,
            voice_lock=assistant.voice_lock,
            on_voice_rejected=lambda v: self._events.put(
                AssistantEvent("voice_rejected_raw", {"verdict": v})
            ),
            on_level=self._on_voice_level,
            on_status=lambda msg: self._events.put(
                AssistantEvent("message", {"role": "system", "text": msg, "intent": "voice"})
            ),
        )

        self.hotkeys = GlobalHotkeyListener(
            on_kill=lambda: self._events.put(AssistantEvent("trigger_kill", {})),
            on_summon=lambda: self._events.put(AssistantEvent("toggle_summon", {})),
            on_toggle_input=lambda: self._events.put(AssistantEvent("toggle_input", {})),
            window_sec=assistant.config.double_esc_window_sec,
        )

        self._build_ui()
        self._bind_keys()
        assistant.add_listener(self._events.put)

        lock_label = "ENROLLED" if assistant.voice_lock.is_enrolled else "NOT ENROLLED"
        net_label = "OFFLINE" if assistant.config.offline_mode else "ONLINE"
        self._append_message(
            "system",
            f"J.A.R.V.I.S. ready ({net_label} • Owner Voice ID: {lock_label}). Ctrl+Space summon • Ctrl+D mic • Esc Esc STOP.",
            intent="ready",
        )

    def _position_top_center(self) -> None:
        sw = self.root.winfo_screenwidth()
        x = max(12, (sw - self.width) // 2)
        self.root.geometry(f"{self.width}x380+{x}+22")

    def _build_ui(self) -> None:
        self.outer = tk.Frame(self.root, bg=BG_MAIN, highlightbackground=BORDER, highlightthickness=1)
        self.outer.pack(fill="both", expand=True)

        self.top_bar = tk.Frame(self.outer, bg=BG_MAIN, padx=12, pady=10)
        self.top_bar.pack(fill="x")
        self.top_bar.bind("<ButtonPress-1>", self._start_drag)
        self.top_bar.bind("<B1-Motion>", self._on_drag)

        self.status_dot = tk.Canvas(self.top_bar, width=14, height=14, bg=BG_MAIN, highlightthickness=0)
        self.status_dot.pack(side="left", padx=(0, 6))
        self.dot_id = self.status_dot.create_oval(2, 2, 12, 12, fill=STATUS_IDLE, outline="")

        self.brand_lbl = tk.Label(self.top_bar, text="J.A.R.V.I.S.", bg=BG_MAIN, fg=ACCENT_CYAN, font=self.f_title)
        self.brand_lbl.pack(side="left")
        self.brand_lbl.bind("<ButtonPress-1>", self._start_drag)
        self.brand_lbl.bind("<B1-Motion>", self._on_drag)

        self.state_lbl = tk.Label(self.top_bar, text="READY", bg=BG_SURFACE, fg=STATUS_IDLE, font=self.f_small, padx=7, pady=2)
        self.state_lbl.pack(side="left", padx=(8, 8))

        self.wave = tk.Canvas(self.top_bar, width=112, height=24, bg=BG_MAIN, highlightthickness=0)
        self.wave.pack(side="left", padx=(0, 6))
        self.bars = []
        for i in range(14):
            x0 = i * 8 + 2
            self.bars.append(self.wave.create_rectangle(x0, 10, x0 + 4, 14, fill=ACCENT_CYAN, outline=""))

        self.close_btn = self._pill_btn(self.top_bar, "✕", self.close, fg=TEXT_MUTED, bg=BG_MAIN)
        self.close_btn.pack(side="right", padx=(2, 0))

        self.audit_btn = self._pill_btn(self.top_bar, "Log", self._toggle_audit, fg=TEXT_MUTED)
        self.audit_btn.pack(side="right", padx=2)

        self.net_btn = self._pill_btn(
            self.top_bar,
            "Off" if self.assistant.config.offline_mode else "Net",
            self._toggle_offline,
            fg=STATUS_CONFIRM if self.assistant.config.offline_mode else ACCENT_CYAN,
        )
        self.net_btn.pack(side="right", padx=2)

        self.voice_id_btn = self._pill_btn(
            self.top_bar,
            "VoiceID",
            self._open_voice_id_modal,
            fg=STATUS_LISTEN if self.assistant.voice_lock.is_enrolled else STATUS_CONFIRM,
        )
        self.voice_id_btn.pack(side="right", padx=2)

        self.teach_btn = self._pill_btn(self.top_bar, "Teach", self._open_teach_modal, fg=ACCENT_CYAN)
        self.teach_btn.pack(side="right", padx=2)

        self.stop_btn = self._pill_btn(self.top_bar, "STOP", self._trigger_stop, fg="#FFFFFF", bg=STATUS_STOP)
        self.stop_btn.pack(side="right", padx=2)

        self.mic_btn = self._pill_btn(self.top_bar, "Mic", self._toggle_mic, fg=STATUS_LISTEN)
        self.mic_btn.pack(side="right", padx=2)

        # Inline Risk Confirmation Card
        self.confirm_frame = tk.Frame(
            self.outer, bg=CONFIRM_BG, highlightbackground=CONFIRM_BORDER, highlightthickness=1, padx=12, pady=8
        )
        tk.Label(self.confirm_frame, text="Confirmation Required", bg=CONFIRM_BG, fg=CONFIRM_BORDER, font=self.f_title, anchor="w").pack(fill="x")
        self.confirm_summary = tk.Label(self.confirm_frame, text="", bg=CONFIRM_BG, fg=TEXT_PRIMARY, font=self.f_body, wraplength=self.width - 52, justify="left", anchor="w")
        self.confirm_summary.pack(fill="x", pady=(2, 2))
        self.confirm_reason = tk.Label(self.confirm_frame, text="", bg=CONFIRM_BG, fg="#FDE68A", font=self.f_small, wraplength=self.width - 52, justify="left", anchor="w")
        self.confirm_reason.pack(fill="x", pady=(0, 6))
        brow = tk.Frame(self.confirm_frame, bg=CONFIRM_BG)
        brow.pack(fill="x")
        tk.Button(brow, text="Allow Once (Yes)", command=lambda: self._resolve_confirm(True), bg="#D97706", fg="#FFFFFF", relief="flat", font=self.f_small, padx=12, pady=4).pack(side="left", padx=(0, 8))
        tk.Button(brow, text="Cancel (No)", command=lambda: self._resolve_confirm(False), bg=BG_SURFACE, fg=TEXT_PRIMARY, relief="flat", font=self.f_small, padx=12, pady=4).pack(side="left")

        # Transcript
        self.body_frame = tk.Frame(self.outer, bg=BG_MAIN, padx=12, pady=4)
        self.body_frame.pack(fill="both", expand=True)
        self.transcript = tk.Text(
            self.body_frame, bg=BG_SURFACE, fg=TEXT_PRIMARY, insertbackground=ACCENT_CYAN,
            font=self.f_body, wrap="word", relief="flat", padx=10, pady=8, state="disabled", height=10
        )
        self.transcript.pack(fill="both", expand=True)
        self.transcript.tag_configure("user", foreground=ACCENT_CYAN, font=self.f_body)
        self.transcript.tag_configure("assistant", foreground=TEXT_PRIMARY, font=self.f_body)
        self.transcript.tag_configure("system", foreground=TEXT_MUTED, font=self.f_small)
        self.transcript.tag_configure("blocked", foreground=STATUS_STOP, font=self.f_body)
        self.transcript.tag_configure("badge", foreground=ACCENT_INDIGO, font=self.f_small)

        # Audit Drawer
        self.audit_frame = tk.Frame(self.outer, bg=BG_MAIN, padx=12, pady=4)
        self.audit_text = tk.Text(self.audit_frame, bg="#0A1124", fg=TEXT_MUTED, font=self.f_mono, wrap="word", relief="flat", padx=8, pady=6, height=6, state="disabled")
        self.audit_text.pack(fill="both", expand=True)

        # Input Bar
        self.input_frame = tk.Frame(self.outer, bg=BG_MAIN, padx=12, pady=10)
        self.input_frame.pack(fill="x")
        self.entry = tk.Entry(
            self.input_frame, bg=BG_INPUT, fg=TEXT_PRIMARY, insertbackground=ACCENT_CYAN,
            font=self.f_body, relief="flat", highlightbackground=BORDER, highlightthickness=1, highlightcolor=ACCENT_CYAN
        )
        self.entry.pack(side="left", fill="x", expand=True, ipady=6, padx=(0, 8))
        self.entry.bind("<Return>", self._on_submit)
        self.entry.focus_set()
        self._pill_btn(self.input_frame, "Run", self._on_submit, fg="#FFFFFF", bg=ACCENT_INDIGO).pack(side="right")

        self.footer = tk.Label(
            self.outer,
            text="Independent Local AI (No External LLM APIs)  •  Owner Voice Lock  •  Esc Esc STOP",
            bg=BG_MAIN, fg="#64748B", font=self.f_small, pady=3
        )
        self.footer.pack(fill="x")

    def _pill_btn(self, parent, text, cmd, fg=TEXT_PRIMARY, bg=BG_SURFACE) -> tk.Button:
        return tk.Button(
            parent, text=text, command=cmd, bg=bg, fg=fg, activebackground=BORDER,
            activeforeground="#FFFFFF", relief="flat", font=self.f_small, padx=7, pady=3, cursor="hand2", bd=0
        )

    def _bind_keys(self) -> None:
        self.root.bind_all("<Escape>", self._on_escape)
        self.root.bind_all("<Control-d>", lambda e: self._toggle_mic())
        self.root.bind_all("<Control-D>", lambda e: self._toggle_mic())

    def _start_drag(self, event) -> None:
        self._drag_x = event.x
        self._drag_y = event.y

    def _on_drag(self, event) -> None:
        self.root.geometry(f"+{self.root.winfo_x() + event.x - self._drag_x}+{self.root.winfo_y() + event.y - self._drag_y}")

    def _on_escape(self, event=None) -> None:
        if self._esc_detector.record_escape():
            self._trigger_stop()

    def _trigger_stop(self) -> None:
        self.voice.set_muted(True)
        self.mic_btn.configure(text="Muted", fg=TEXT_MUTED)
        self.assistant.emergency_stop("Emergency stop triggered (Esc Esc)")

    def _toggle_offline(self) -> None:
        self.assistant.config.offline_mode = not self.assistant.config.offline_mode
        if self.assistant.config.offline_mode:
            self.net_btn.configure(text="Off", fg=STATUS_CONFIRM)
            self._append_message("system", "Switched to OFFLINE mode (local AI & memory only).")
        else:
            self.net_btn.configure(text="Net", fg=ACCENT_CYAN)
            self._append_message("system", "Switched to ONLINE mode (research & web enabled).")

    def _toggle_mic(self) -> None:
        if not self.voice.running:
            started = self.voice.start()
            if started:
                self.voice.set_muted(False)
                self.mic_btn.configure(text="Mic ON", fg=STATUS_LISTEN)
                self._update_state_ui("listening")
            else:
                self.mic_btn.configure(text="Text", fg=TEXT_MUTED)
                self.entry.focus_set()
            return
        new_muted = not self.voice.muted
        self.voice.set_muted(new_muted)
        if new_muted:
            self.mic_btn.configure(text="Muted", fg=TEXT_MUTED)
            self._update_state_ui("idle")
            self.entry.focus_set()
        else:
            self.assistant.resume_from_stop()
            self.mic_btn.configure(text="Mic ON", fg=STATUS_LISTEN)
            self._update_state_ui("listening")

    def _toggle_summon(self) -> None:
        if self._hidden:
            self.root.deiconify()
            self.root.lift()
            self.entry.focus_set()
            self._hidden = False
        else:
            self.root.withdraw()
            self._hidden = True

    def _on_voice_level(self, rms: float, speaking: bool) -> None:
        self._mic_rms = rms
        self._mic_speaking = speaking

    def _on_voice_transcript(self, text: str, verdict: SpeakerVerification) -> None:
        threading.Thread(
            target=self.assistant.handle_verified_voice,
            args=(text, verdict),
            daemon=True,
        ).start()

    def _on_submit(self, event=None) -> None:
        text = self.entry.get().strip()
        if not text:
            return
        self.entry.delete(0, tk.END)
        threading.Thread(target=self.assistant.handle_input, args=(text, False, True), daemon=True).start()

    def _resolve_confirm(self, approved: bool) -> None:
        cid = self._active_confirm_id
        threading.Thread(target=self.assistant.resolve_confirmation, args=(approved, cid), daemon=True).start()

    def _append_message(self, role: str, text: str, intent: str = "", confidence: float = 0.0, risk: str = "safe") -> None:
        self.transcript.configure(state="normal")
        if role == "user":
            self.transcript.insert("end", "Owner: ", "user")
            self.transcript.insert("end", f"{text}", "assistant")
            if intent and intent not in ("confirm_yes", "confirm_no"):
                self.transcript.insert("end", f"  [{intent} {confidence * 100:.0f}%]", "badge")
            self.transcript.insert("end", "\n")
        elif role == "assistant":
            tag = "blocked" if risk == "blocked" else "assistant"
            self.transcript.insert("end", "JARVIS: ", "badge")
            self.transcript.insert("end", f"{text}\n", tag)
        else:
            self.transcript.insert("end", f"• {text}\n", "system")
        self.transcript.see("end")
        self.transcript.configure(state="disabled")

    def _update_state_ui(self, state: str) -> None:
        self._state = state
        colors = {
            "idle": STATUS_IDLE,
            "listening": STATUS_LISTEN,
            "thinking": STATUS_THINK,
            "confirming": STATUS_CONFIRM,
            "acting": STATUS_ACT,
            "locked": STATUS_STOP,
            "stopped": STATUS_STOP,
        }
        color = colors.get(state, STATUS_IDLE)
        self.status_dot.itemconfig(self.dot_id, fill=color)
        self.state_lbl.configure(text=state.upper(), fg=color)

    def _show_confirm(self, payload: dict) -> None:
        self._active_confirm_id = payload.get("id")
        self.confirm_summary.configure(text=payload.get("summary", ""))
        self.confirm_reason.configure(text=f"Risk: {payload.get('reason', '')}")
        self.confirm_frame.pack(fill="x", padx=12, pady=(2, 6), before=self.body_frame)
        self._update_state_ui("confirming")
        self.root.geometry(f"{self.width}x470")

    def _hide_confirm(self) -> None:
        self._active_confirm_id = None
        self.confirm_frame.pack_forget()
        self.root.geometry(f"{self.width}x{480 if self._audit_open else 380}")

    def _toggle_audit(self) -> None:
        self._audit_open = not self._audit_open
        if self._audit_open:
            self._refresh_audit()
            self.audit_frame.pack(fill="x", before=self.input_frame)
            self.root.geometry(f"{self.width}x490")
        else:
            self.audit_frame.pack_forget()
            self.root.geometry(f"{self.width}x380")

    def _refresh_audit(self) -> None:
        entries = self.assistant.audit.read_recent(limit=12)
        self.audit_text.configure(state="normal")
        self.audit_text.delete("1.0", "end")
        if not entries:
            self.audit_text.insert("end", "No actions logged yet.\n")
        for e in entries:
            t = e.get("iso", "").split(" ")[-1]
            self.audit_text.insert("end", f"[{t}] {e.get('risk','').upper():7s} {e.get('status',''):16s} {e.get('intent','')}\n")
        self.audit_text.configure(state="disabled")

    def _open_voice_id_modal(self) -> None:
        vl = self.assistant.voice_lock
        win = tk.Toplevel(self.root)
        win.title("JARVIS Owner Voice ID")
        win.configure(bg=BG_MAIN, padx=16, pady=14)
        win.attributes("-topmost", True)
        win.geometry("430x270")

        tk.Label(win, text="Owner-Only Voice Lock (MFCC + Pitch)", bg=BG_MAIN, fg=ACCENT_CYAN, font=self.f_title).pack(anchor="w")
        status_msg = f"Enrolled: {vl.owner_name} ({vl.profile.sample_count} samples, thr {vl.current_threshold() * 100:.1f}%)" if vl.is_enrolled else "Not enrolled yet — voice commands stay LOCKED."
        status_lbl = tk.Label(win, text=status_msg, bg=BG_MAIN, fg=TEXT_MUTED, font=self.f_small)
        status_lbl.pack(anchor="w", pady=(4, 10))

        tk.Label(win, text="Owner name:", bg=BG_MAIN, fg=TEXT_MUTED, font=self.f_small).pack(anchor="w")
        name_e = tk.Entry(win, bg=BG_INPUT, fg=TEXT_PRIMARY, relief="flat", font=self.f_body)
        name_e.insert(0, vl.owner_name)
        name_e.pack(fill="x", ipady=4, pady=(2, 8))

        def _enroll_wav():
            paths = filedialog.askopenfilenames(title="Select 2-5 owner WAV clips", filetypes=[("WAV Audio", "*.wav")])
            if not paths:
                return
            ok, msg = vl.enroll_wav_files([Path(p) for p in paths], owner_name=name_e.get().strip() or vl.owner_name)
            status_lbl.configure(text=msg, fg=STATUS_LISTEN if ok else STATUS_STOP)
            self.voice_id_btn.configure(fg=STATUS_LISTEN if vl.is_enrolled else STATUS_CONFIRM)
            self._append_message("system", msg, intent="voice_lock")

        def _enroll_mic():
            status_lbl.configure(text="Recording 3s sample — speak naturally...", fg=STATUS_CONFIRM)
            def _rec():
                clip = self.voice.record_clip(3.0)
                if clip is None:
                    self._events.put(AssistantEvent("message", {"role": "system", "text": "Mic recording unavailable; select WAV files or install sounddevice."}))
                    return
                ok, msg = vl.enroll_pcm_samples([clip], self.assistant.config.sample_rate, owner_name=name_e.get().strip() or vl.owner_name)
                self._events.put(AssistantEvent("message", {"role": "system", "text": msg, "intent": "voice_lock"}))
            threading.Thread(target=_rec, daemon=True).start()

        row = tk.Frame(win, bg=BG_MAIN)
        row.pack(fill="x", pady=8)
        tk.Button(row, text="Record from Mic (3s)", command=_enroll_mic, bg=ACCENT_INDIGO, fg="#FFFFFF", relief="flat", font=self.f_small, padx=10, pady=5).pack(side="left", padx=(0, 8))
        tk.Button(row, text="Enroll from WAV Files", command=_enroll_wav, bg=BG_SURFACE, fg=ACCENT_CYAN, relief="flat", font=self.f_small, padx=10, pady=5).pack(side="left")

        mode_var = tk.StringVar(value=vl.mode)
        mrow = tk.Frame(win, bg=BG_MAIN)
        mrow.pack(fill="x", pady=6)
        tk.Label(mrow, text="Strictness:", bg=BG_MAIN, fg=TEXT_MUTED, font=self.f_small).pack(side="left", padx=(0, 6))
        for m in ("strict", "balanced", "lenient"):
            tk.Radiobutton(mrow, text=m.title(), value=m, variable=mode_var, command=lambda: setattr(vl, "mode", mode_var.get()), bg=BG_MAIN, fg=TEXT_PRIMARY, selectcolor=BG_SURFACE, font=self.f_small).pack(side="left", padx=4)

    def _open_teach_modal(self) -> None:
        win = tk.Toplevel(self.root)
        win.title("Teach JARVIS")
        win.configure(bg=BG_MAIN, padx=16, pady=14)
        win.attributes("-topmost", True)
        win.geometry("420x210")
        tk.Label(win, text="Teach a new voice/text shortcut", bg=BG_MAIN, fg=TEXT_PRIMARY, font=self.f_title).pack(anchor="w")
        tk.Label(win, text="When I say:", bg=BG_MAIN, fg=TEXT_MUTED, font=self.f_small).pack(anchor="w", pady=(10, 2))
        pe = tk.Entry(win, bg=BG_INPUT, fg=TEXT_PRIMARY, relief="flat", font=self.f_body)
        pe.pack(fill="x", ipady=5)
        tk.Label(win, text="Run command:", bg=BG_MAIN, fg=TEXT_MUTED, font=self.f_small).pack(anchor="w", pady=(8, 2))
        te = tk.Entry(win, bg=BG_INPUT, fg=TEXT_PRIMARY, relief="flat", font=self.f_body)
        te.pack(fill="x", ipady=5)
        retrain_var = tk.BooleanVar(value=True)
        tk.Checkbutton(win, text="Retrain local neural brain", variable=retrain_var, bg=BG_MAIN, fg=TEXT_MUTED, selectcolor=BG_SURFACE, font=self.f_small).pack(anchor="w", pady=(6, 4))

        def _save():
            p, t = pe.get().strip(), te.get().strip()
            if p and t:
                win.destroy()
                threading.Thread(
                    target=lambda: self._events.put(AssistantEvent("message", {"role": "assistant", "text": self.assistant.teach_phrase(p, t, retrain=retrain_var.get()).message, "intent": "teach_command"})),
                    daemon=True,
                ).start()

        tk.Button(win, text="Save & Learn", command=_save, bg=ACCENT_INDIGO, fg="#FFFFFF", relief="flat", font=self.f_small, padx=12, pady=5).pack(anchor="e")

    def _animate(self) -> None:
        self._phase += 0.28
        color = {
            "idle": STATUS_IDLE,
            "listening": STATUS_LISTEN,
            "thinking": STATUS_THINK,
            "confirming": STATUS_CONFIRM,
            "acting": STATUS_ACT,
            "locked": STATUS_STOP,
            "stopped": STATUS_STOP,
        }.get(self._state, STATUS_IDLE)
        for i, bar in enumerate(self.bars):
            x0 = i * 8 + 2
            if self._state in ("stopped", "locked"):
                h = 2
            elif self._mic_speaking or self._state == "listening":
                boost = min(1.0, self._mic_rms * 14.0) if self._mic_speaking else 0.22
                h = 2 + int(abs(math.sin(self._phase + i * 0.55)) * 18 * max(0.35, boost))
            elif self._state in ("thinking", "acting"):
                h = 3 + int(abs(math.sin(self._phase * 1.4 + i * 0.45)) * 14)
            else:
                h = 2 + int(abs(math.sin(self._phase * 0.45 + i * 0.4)) * 4)
            y0, y1 = 12 - h // 2, 12 + h // 2
            self.wave.coords(bar, x0, y0, x0 + 4, max(y0 + 2, y1))
            self.wave.itemconfig(bar, fill=color)
        self.root.after(60, self._animate)

    def _poll_events(self) -> None:
        while True:
            try:
                ev = self._events.get_nowait()
            except queue.Empty:
                break
            if ev.kind == "state":
                self._update_state_ui(ev.payload.get("state", "idle"))
            elif ev.kind == "message":
                self._append_message(ev.payload.get("role", "system"), ev.payload.get("text", ""), ev.payload.get("intent", ""), float(ev.payload.get("confidence", 0.0)), ev.payload.get("risk", "safe"))
                if self._audit_open:
                    self._refresh_audit()
            elif ev.kind == "confirm_request":
                self._show_confirm(ev.payload)
            elif ev.kind == "confirm_clear":
                self._hide_confirm()
            elif ev.kind == "voice_rejected_raw":
                self.assistant.handle_voice_rejected(ev.payload["verdict"])
            elif ev.kind == "emergency_stop":
                self._update_state_ui("stopped")
            elif ev.kind == "trigger_kill":
                self._trigger_stop()
            elif ev.kind == "toggle_summon":
                self._toggle_summon()
            elif ev.kind == "toggle_input":
                self._toggle_mic()
        self.root.after(45, self._poll_events)

    def run(self) -> None:
        self.hotkeys.start()
        if self.enable_voice:
            threading.Thread(target=lambda: self.voice.start() and self._events.put(AssistantEvent("state", {"state": "listening"})), daemon=True).start()
        self._poll_events()
        self._animate()
        self.root.mainloop()

    def close(self) -> None:
        self.voice.stop()
        self.hotkeys.stop()
        self.assistant.tts.stop()
        self.root.destroy()
