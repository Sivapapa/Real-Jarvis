# J.A.R.V.I.S. — Owner-Locked Personal AI Assistant (Desktop & Android)

A personal AI assistant for **Windows, macOS, Linux, and Android** that operates through **our own independent pure-Python AI models** — **zero ChatGPT, Gemini, or Claude APIs**.

> **Honest scope note:** Training a frontier GPT-class LLM or full Wav2Vec/Whisper speech recognizer from scratch requires huge GPU clusters and massive datasets. Right now, JARVIS ships with a **real, working, 100% independent local AI stack** built from scratch in pure Python:
> - A custom trainable neural intent classifier (`SparseTFIDF → Linear → LayerNorm → LeakyReLU → Dropout → Softmax`, Adam, analytical backprop) across **45 intents** including Indian-English phrasing
> - A pure-Python **MFCC + pitch (F0) + spectral speaker verification engine** that **locks voice control strictly to its enrolled owner**
> - SQLite **long-term semantic memory** (TF-IDF cosine recall) + tasks, goals, schedules & daily briefings
> - Pure-Python **TextRank extractive summarizer**, topic comparator, local Q&A reasoner, and follow-up context resolver
> - Online/offline research, Playwright browser automation, coding/project scaffolding, DOCX/XLSX/CSV/MD/HTML intelligence, **Desktop ↔ Android LAN sync server**, and a **Kotlin + Jetpack Compose Android companion app**.

---

## Key Highlights

### 1. Owner-Only Voice Lock (`jarvis/voice/speaker_id.py`)
- Pure-Python DSP pipeline (pre-emphasis → Hamming window → Radix-2 FFT → 26-band Mel filterbank → DCT-II 13 MFCCs → spectral centroid/rolloff/ZCR → autocorrelation F0 pitch → L2-normalized voiceprint embedding).
- **Blocks unknown speakers BEFORE transcription** (`LOCKED — Unknown speaker rejected`).
- Supports `strict`, `balanced`, and `lenient` thresholds, multi-sample enrollment, and optional PBKDF2-HMAC-SHA256 passphrase lock.
- Enroll from HUD (**VoiceID** button) or CLI:
  ```bash
  python3 main.py --enroll-wav sample1.wav sample2.wav --owner "YourName"
  python3 main.py --verify-wav test.wav
  ```

### 2. Independent AI Brain & Long-Term Memory (`jarvis/brain/`)
- **45 intents** covering all 13 capability domains, including Indian-English phrases (`"do one thing"`, `"kindly open"`, `"namaste jarvis"`, `"rupees"`).
- **SQLite Long-Term Memory** (`data/jarvis_memory.db`): stores personal facts, preferences, conversation history, tasks, goals (%), schedules & important dates — retrieved offline with TF-IDF cosine similarity.
- **Local Reasoner** (`reasoner.py`): extractive TextRank summarization, side-by-side topic comparison, grounded Q&A, and pronoun follow-up expansion (`"summarize that file"`).
- **Controlled Training & Teach Mode**: add phrases via HUD **Teach** button or say `"when I say <phrase> do <command>"`, and retrain anytime with `python3 train.py`.

### 3. Indian-English Offline Voice & Future Custom TTS (`jarvis/voice/`)
- Pure-Python adaptive VAD + owner speaker gate.
- Offline STT: download the **Vosk Indian English** model (`vosk-model-en-in-0.5`) into `data/models/vosk-model-en-in/`, or install `faster-whisper` (pre-configured with `en-IN` prompt biasing).
- Pluggable `TTSProvider` interface in `jarvis/voice/tts.py` so you can drop in your own locally trained Piper/VITS/Coqui voice later.

### 4. Capabilities Built Across All 13 Domains
| Domain | Module | Status |
|---|---|---|
| AI Intelligence & Long-Term Memory | `jarvis/brain/` | Pure-Python NeuralNet, SQLite LTM, TextRank, Q&A, Teach Mode |
| Voice & Indian-English | `jarvis/voice/` | Pure-Python VAD + MFCC Owner Lock + Vosk `en-IN` / faster-whisper |
| Internet & Research | `jarvis/actions/research_actions.py` | Multi-source Wikipedia + DuckDuckGo summary, compare, download, topic monitor |
| Computer Control | `jarvis/actions/os_actions.py`, `file_actions.py`, `input_actions.py` | Apps, URLs, volume, screenshots, clipboard, files, typing, hotkeys, shell |
| Browser Automation | `jarvis/actions/browser_actions.py` | Playwright extract, headings, and page screenshot modes |
| Coding & Development | `jarvis/actions/dev_actions.py` | Python/Web/FastAPI/Android scaffolding, tests, Git inspector, error hints |
| Personal Assistant | `jarvis/actions/personal_actions.py` | Tasks, goals (%), schedules, important dates, timers, notes, daily briefing |
| File & Document Intelligence | `jarvis/actions/doc_actions.py` | Pure-Python `.docx`/`.xlsx`, optional `.pdf`, Download organizer, format converter |
| Android Companion | `android/` | Kotlin + Jetpack Compose app (offline mode + Desktop LAN sync) |
| Offline Capabilities | `--offline` / HUD `Net`/`Off` toggle | Full local brain, memory, docs, coding & voice without internet |
| Online Capabilities | Default online mode | Live research, URL summaries, downloads, Android LAN sync |
| Safety & Multi-Step Control | `jarvis/safety/` | `SAFE`/`CONFIRM`/`BLOCKED` policy, double-`Esc` kill switch, JSONL audit log |
| Future Expansion Hooks | `jarvis/plugins/__init__.py` | Clean `JarvisPlugin` interface for custom TTS, vision, screen, camera models |

---

## Quick Start

### Desktop (Windows, macOS, Linux)

```bash
cd jarvis

# 1. Train the independent 45-intent pure-Python neural network
python3 train.py

# 2. Launch the floating J.A.R.V.I.S. HUD (use --dry-run to test safely)
python3 main.py --dry-run

# 3. Run strictly offline
python3 main.py --offline

# 4. Run CLI mode
python3 main.py --cli --dry-run
```

### Enable Voice, Browser Automation, PDFs & Android Sync

```bash
pip install -r requirements.txt
# Optional for browser automation:
playwright install chromium
```

### Start Desktop ↔ Android Sync Server (Local Wi-Fi, No Cloud)

```bash
python3 main.py --sync
```
It prints a LAN URL (e.g. `http://<your-pc-ip>:8765`) and a pairing token saved in `data/sync_token.txt`.

### Android Companion App (`android/`)
Open `/home/antigravity/jarvis/android` in **Android Studio** (JDK 17, Android SDK 35), build/install on your phone, tap **Pair**, and enter your desktop LAN URL + `X-JARVIS-Token`.
When offline or away from Wi-Fi, Android JARVIS automatically switches to `OfflineCommandEngine` (time, timers/alarms, offline notes, app launches).

---

## Running Tests

```bash
python3 -m unittest discover -s tests -v
```
