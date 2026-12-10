# OneTrueDutchie

**Private, GPU-accelerated real-time meeting transcription, speaker fingerprinting, translation, and AI assistant for macOS.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)
[![macOS 13+](https://img.shields.io/badge/macOS-13%2B-lightgrey.svg?style=for-the-badge)](#prerequisites)
[![v1.1.0](https://img.shields.io/badge/Release-v1.1.0-f97316?style=for-the-badge)](#quick-start)

Built originally to translate Dutch standups into English — now a complete, privacy-first live meeting copilot running **100% on your own GPU server** over Tailscale (or optionally with cloud providers).

---

## Highlights (v1.1)

- **100% Private GPU Processing (`server/`)**: Run full 32-layer **Whisper `large-v3`**, **WeSpeaker ResNet293-LM**, **Silero VAD v5**, and an on-demand local **CUDA LLM (`Qwen3-4B-Instruct-2507` via `llama.cpp`)** on your own NVIDIA GPU server (fits inside 4 GB VRAM!). Zero cloud APIs, zero per-minute cost, encrypted end-to-end over Tailscale Serve HTTPS + Bearer token.
- **0 MiB Idle GPU Footprint**: Models load on demand in ~2–3 seconds when you start a meeting or ask a question, and automatically unload back to **0 MiB VRAM** after 3 minutes of inactivity (plus a manual **Free GPU Now** button).
- **Crisp, Accurate Transcription**:
  - Dual-channel **stereo audio capture** (`Mic` + `System Audio` kept separate) with O(1) glitch-free 40 ms ring buffers, 80 Hz mic high-pass filtering, automatic AirPods/audio-route recovery, and cross-channel echo-bleed suppression.
  - Two-pass GPU streaming: stabilized live previews (`LocalAgreement`) + high-accuracy beam-search finals with custom vocabulary (`hotwords` + prompt context) and Whisper hallucination filtering.
  - Context-aware live translation (uses preceding turns so pronouns, idioms, and Dutch/English code-switching read naturally).
- **Persistent Speaker Detection & Voice Fingerprinting**:
  - Separates **You** (microphone) from **Remote speakers** (system audio) in Online Call mode, or clusters multiple voices on the mic in In-Person Room mode.
  - Extracts 256-dim WeSpeaker voiceprints (never stores raw audio!) in SQLite on your server.
  - Click any speaker badge once (e.g. `Speaker 2` → `Klaas`) — retroactively updates the meeting and **automatically recognizes Klaas in all future meetings**.
  - Built-in **Voices manager** with 5-second `"Enroll My Voice"`, speaker renaming, merging, color tags, and mid-utterance speaker-change splitting.
- **Smooth, Responsive macOS UI (Zero Choppiness)**:
  - GPU-composited zero-re-render VU meter, memoized transcript rows with `content-visibility: auto`, 120 fps RAF pane resizing, grouped speaker turns, floating `↓ Jump to live` pill, live search (`⌘F`), and speaker filter chips.
  - Smooth floating translucent **subtitle overlay** with colored speaker badges, always-on-top across macOS Spaces, click-through lock.
  - Speaker-attributed **Summaries**, streaming **Ask Meeting** chat with quick prompts, **Notes**, **History** with drag-to-merge, and Raw / Cleaned / JSON exports.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│  macOS Tauri App (React + Rust + Swift ScreenCaptureKit sidecar)   │
│  40 ms ring-buffered Stereo 16 kHz PCM: Ch0 = Mic · Ch1 = System   │
└─────────────────────────────────┬──────────────────────────────────┘
                                  │ WSS / HTTPS (Tailscale WireGuard + TLS + Bearer)
                                  ▼
┌────────────────────────────────────────────────────────────────────┐
│  Your Private GPU Server (server/docker-compose.yml — 0 MiB idle!) │
│  └── dutchie-api (FastAPI + WebSocket, 127.0.0.1:18765)            │
│       ├── Wide-lag Echo-Bleed Suppressor + Semantic Dedup          │
│       ├── Silero VAD v5 (ONNX CPU, 0 MiB VRAM)                     │
│       ├── WeSpeaker ResNet293-LM (ONNX CPU, 0 MiB VRAM, AHC + DB)  │
│       ├── On-demand Whisper large-v3 worker (CUDA INT8, ~1.98 GB)  │
│       └── On-demand llama-server (Qwen3-4B, 12k ctx, ~1.12 GB)     │
└────────────────────────────────────────────────────────────────────┘
```

Occupies **0 MiB VRAM** when idle, wakes on demand in ~2–5 s, and fits comfortably inside **4 GB VRAM** (~3.1 GB peak) even during simultaneous Dutch→English transcription and translation.

---

## Quick Start

### 1. Deploy the Private GPU Server

On any Linux machine with an NVIDIA GPU (4 GB+ VRAM), Docker + NVIDIA Container Toolkit, and Tailscale:

```bash
git clone https://github.com/pawan0305/onetruedutchie.git
cd onetruedutchie
bash server/deploy.sh <your-ssh-host> 8448
```

This syncs `server/`, generates a secure Bearer token at `/etc/onetruedutchie/api_token`, downloads the quantized local LLM, builds and starts the GPU containers bound strictly to `127.0.0.1:18765`, and exposes them privately over Tailscale Serve HTTPS (`https://<your-server>.<your-tailnet>.ts.net:8448`).

### 2. Build & Install the macOS App

```bash
bash scripts/install.sh
```

Launch `/Applications/OneTrueDutchie.app`:
1. Open **Settings (`⌘,`) → Private GPU Server**
2. Paste your Tailscale Serve URL + Bearer token and click **⚡ Test Connection**
3. Open **Voices** → **🎙 Record 5s** to enroll your own voiceprint
4. Press **Start (`⌘⇧R`)** and grant macOS **Screen Recording** + **Microphone** permissions (quit `⌘Q` and relaunch once after first TCC grant)

*(Optional cloud fallback for Deepgram Nova-3 + Anthropic Claude / OpenAI / Ollama remains available under Settings → Cloud / External Fallback.)*

---

## Keyboard Shortcuts

| Shortcut | Action |
|----------|--------|
| `⌘⇧R` | Start / Stop meeting |
| `⌘⇧P` | Pause / Resume recording |
| `⌘⇧S` | Cycle floating subtitle overlay (`Off → Dual → Target`) |
| `⌘F` | Search transcript |
| `⌘,` | Open Settings |

---

## Prerequisites

| Tool | Min version |
|------|-------------|
| macOS | 13 Ventura (Apple Silicon recommended) |
| Xcode Command Line Tools | `xcode-select --install` |
| Rust | stable (auto-installed by `scripts/setup.sh`) |
| Node.js | 20+ |
| GPU Server (optional for cloud mode) | Linux + NVIDIA GPU (4 GB+ VRAM) + Docker + NVIDIA Container Toolkit |

---

## License

MIT — see [LICENSE](LICENSE).
