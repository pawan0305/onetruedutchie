# OneTrueDutchie

**Private, GPU-accelerated real-time meeting transcription, speaker fingerprinting, translation, and AI assistant for macOS.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)
[![macOS 13+](https://img.shields.io/badge/macOS-13%2B-lightgrey.svg?style=for-the-badge)](#prerequisites)
[![v1.2.0](https://img.shields.io/badge/Release-v1.2.0-f97316?style=for-the-badge)](#quick-start)

Built originally to translate Dutch standups into English — now a complete, privacy-first live meeting copilot running **100% on your own GPU server** over Tailscale (or optionally with cloud providers).

---

## Highlights (v1.2)

- **3 Selectable STT Models in Settings (Hot-Switchable)**: Pick speed vs accuracy right from **Settings (`⌘,`) → Private GPU Server** without restarting or waking an idle GPU:

  | Preset | Tier | Backend | Interim / Final | STT VRAM | LLM GPU Offload | Languages & Notes |
  |---|---|---|---|---:|---:|---|
  | **Parakeet TDT v3** | ⚡ Ultra-Fast | ONNX INT8 CPU (AVX-512) + Lingua LID | ~185 ms / ~450 ms | **0 MiB** | Full GPU (`ngl=36`, ~660 ms) | 25 EU languages (NL, EN, DE, FR…) — leaves 100% of VRAM for instant local translation |
  | **Whisper Large-v3 Turbo** *(default)* | ⚖ Balanced | CUDA `int8_float16`, 1-pass LID | ~440 ms / ~500 ms | ~1.1 GB | High (`ngl=24`) | 99+ languages + NL/EN code-switching + custom vocab hotwords |
  | **Whisper Large-v3** | 🎯 Max Accuracy | CUDA `int8_float16`, 1-pass LID | ~635 ms / ~820 ms | ~2.0 GB | Safe (`ngl=10`) | 99+ languages + custom vocab hotwords — best for heavy accents & tough jargon |

- **0 MiB Idle GPU Footprint & Cold-Wake UX**: Models run inside isolated worker processes, wake on demand with clear **`Waking GPU…`** status banners in the top bar and transcript, and automatically unload back to **0 MiB VRAM** after inactivity (including silent abandoned sessions, plus a manual **Free GPU Now** button).
- **Ultra-Fast, Zero-OOM Streaming Pipeline**:
  - Single-pass Whisper encoder reuse during auto language detection (~390 ms saved per utterance), final-priority locking with pre-flight stale-interim cancellation, and dynamic local LLM GPU offload sized to the active STT model (zero OOMs inside 4 GB VRAM).
  - Dual-channel **stereo audio capture** (`Mic` + `System Audio` kept separate) with hard-gated cross-channel speaker-bleed suppression before VAD, automatic ScreenCaptureKit stream recovery on display changes, and debounced AirPods/audio-route recovery.
  - Context-aware live translation with automatic same-language skipping.
- **Persistent Speaker Detection & Voice Fingerprinting**:
  - Separates **You** (microphone) from **Remote speakers** (system audio) in Online Call mode, or clusters multiple voices on the mic in In-Person Room mode.
  - Extracts 256-dim WeSpeaker ResNet293-LM voiceprints (never stores raw audio!) in SQLite on your server, overlapping speaker-change analysis concurrently with STT.
  - Click any speaker badge once (e.g. `Speaker 2` → `Klaas`) — retroactively updates the meeting and **automatically recognizes Klaas in all future meetings**.
  - Built-in **Voices manager** with 5-second `"Enroll My Voice"`, speaker renaming, merging, color tags, and safe two-step deletion.
- **Native macOS Windowing & Rock-Solid Floating Subtitle Overlay**:
  - **Dock click always opens the main window** (`RunEvent::Reopen` restores/unminimizes/focuses `main` even after closing with the red `×` or when subtitles are floating on another Space).
  - **Fullscreen-aware floating overlay** (`NSStatusWindowLevel` + `FullScreenAuxiliary | CanJoinAllSpaces | Stationary | IgnoresCycle`) floats above fullscreen Zoom/Teams/Meet without stealing focus or cluttering Mission Control / `⌘~`.
  - Smooth drag bar, custom macOS corner resizing, `⌖` one-click position reset, monitor-bounds clamping across mixed-DPI displays, per-channel live previews without flicker, dynamic height-aware caption slotting, and automatic silence fade.
- **120 fps Zero-Jank UI & Targeted IPC**:
  - Isolated zero-parent-rerender `AudioMeter`, per-channel `LivePendingSection`, and `ChatPane` token streaming; virtualized long transcripts (>150 segments); GPU-composited animations; deferred live search (`⌘F`); speaker filter chips; and Markdown rendering in **Summary** and **Ask Meeting**.
  - Targeted per-window Rust IPC (`emit_to`), delta speaker updates, bounded WebSocket queues with reconnect watchdogs, race-free atomic persistence, **Notes** with flush-on-switch safety, **History** with drag-to-merge, and Raw / Cleaned / JSON exports.

---

## Architecture

```
┌────────────────────────────────────────────────────────────────────┐
│  macOS Tauri App (React + Rust + Swift ScreenCaptureKit sidecar)   │
│  Auto-recovering Stereo 16 kHz PCM: Ch0 = Mic · Ch1 = System       │
│  Targeted IPC · Native Dock Reopen · Fullscreen Floating Overlay   │
└─────────────────────────────────┬──────────────────────────────────┘
                                  │ WSS / HTTPS (Tailscale WireGuard + TLS + Bearer)
                                  ▼
┌────────────────────────────────────────────────────────────────────┐
│  Your Private GPU Server (server/docker-compose.yml — 0 MiB idle!) │
│  └── dutchie-api (FastAPI + WebSocket, 127.0.0.1:18765)            │
│       ├── Hard-Gated Echo-Bleed Suppressor + Semantic Dedup        │
│       ├── Silero VAD v5 (ONNX CPU, 0 MiB VRAM)                     │
│       ├── WeSpeaker ResNet293-LM (ONNX CPU, 0 MiB VRAM, AHC + DB)  │
│       ├── Hot-Switchable STT Worker (isolated process, 0 MiB idle) │
│       │    • Parakeet TDT v3 (ONNX CPU, 0 MiB VRAM)                │
│       │    • Whisper Large-v3 Turbo (CUDA int8_float16, ~1.1 GB)   │
│       │    • Whisper Large-v3 (CUDA int8_float16, ~2.0 GB)         │
│       └── On-Demand llama-server (Qwen3-4B, dynamic GPU offload)   │
└────────────────────────────────────────────────────────────────────┘
```

Occupies **0 MiB VRAM** when idle, wakes on demand in ~2–5 s, and fits comfortably inside **4 GB VRAM** (~2.8–3.2 GB peak depending on preset) during simultaneous Dutch→English transcription and translation.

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
3. Pick your preferred **Transcription Model** (`Parakeet TDT v3`, `Whisper Large-v3 Turbo`, or `Whisper Large-v3`)
4. Open **Voices** → **🎙 Record 5s** to enroll your own voiceprint
5. Press **Start (`⌘⇧R`)** and grant macOS **Screen Recording** + **Microphone** permissions (quit `⌘Q` and relaunch once after first TCC grant)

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
