# OneTrueDutchie

**Sovereign, Apple Silicon + private GPU live meeting copilot for macOS.**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg?style=for-the-badge)](LICENSE)
[![macOS 13+](https://img.shields.io/badge/macOS-13%2B-lightgrey.svg?style=for-the-badge)](#prerequisites)
[![v2.2.0](https://img.shields.io/badge/Release-v2.2.0-f07d32?style=for-the-badge)](#quick-start)

Built to keep you effortlessly sharp in real-time multilingual (Dutch ↔ English and beyond) meetings — running privately on your Mac and your self-hosted GPU server over Tailscale, with **zero meeting bots** and **0 MiB idle GPU VRAM**.

---

## What’s New in v2.2 — Dutchie Flow (System-Wide Private Dictation)

- **Dictate Into Any App — Idle or Mid-Meeting**: Hold **Right `⌥`** (push-to-talk) or press **`⌘⇧D`** (hands-free) from Slack, Teams, Outlook, VS Code, Chrome, Notion, or Terminal.
- **3 Dictation Modes**: **`Clean`** (removes fillers & fixes spoken self-corrections, gently adapted to the active app), **`Raw`** (instant verbatim STT, zero LLM wait), and **`Translate`** (speak Dutch/mixed and paste clean English).
- **Zero-Leak Mid-Meeting Capture**: When a meeting is active, Dutchie taps your raw pre-mute mic and temporarily mutes the meeting feed so private dictation never leaks into your transcript — then restores your exact mic mute state. When idle, uses mic-only capture (zero purple screen-recording dot) and optional CPU Parakeet (`0 MiB` idle GPU VRAM).
- **Clipboard-Safe Auto-Paste & History**: Saves/restores your clipboard cleanly via Accessibility `⌘V` (falls back to `Copied · ⌘V` without Accessibility access). Last 50 dictations live in **`⌘K` → Recent dictations**.

---

## What’s New in v2.1 — Personal Agent & Context Connectors

- **Embedded Read-Only Personal Agent Harness**: Replaces simple single-turn chat with a bounded, read-only tool-calling agent (max 4 steps, strict allowlist/denylist blocking all write/send/exec tools, `<untrusted_content>` delimiters).
- **Per-Task Model Routing & Live Model Picker**: Keep live captions/translation on your private GPU server while routing **Personal Agent, Rescue & Summaries** to your **Private Server**, **OpenAI-compatible / enterprise gateway** (dynamic `GET /models` picker + parameter fallback), **Official GitHub Copilot CLI** (`copilot --server --stdio` for `*.ghe.com` SSO + `models.list`, zero token scraping or header spoofing), or **Anthropic**.
- **Read-Only Personal Context Connectors**: Attach **Local Context Folders** (indexed locally in SQLite + FTS5 + vectors — zero IT wait) plus generic **HTTP / stdio Read-Only MCP Connectors** (with presets for Microsoft 365 Web Mail+Teams, Slack, Notion, Linear) and a built-in **Test Tools** audit showing allowed read vs blocked write tools.
- **Honest Privacy Controls**: Per-meeting **`Keep 100% local`** (`no_external_llm` + `no_external_context`) and **`Exclude from MCP`** toggles, amber **External AI** indicator badge whenever a non-local endpoint is active, and honest local token storage copy (`0600`).

---

## Highlights from v2.0

- **Mode-Adaptive Workspace (Zero Cockpit Clutter)**
  - **Pre-Call Home**: Collapsible Library Sidebar (grouped by date, human durations, read-only browsing even while recording!), Calendar opt-in pre-call brief with attendee context, and one-click `Start` (`⌘⇧R`).
  - **Live Focus (62 / 38)**: Target-first live transcript paired with a calm **Live Rescue Rail** — a lazy 2–3 line *Right Now* pulse, instant chips (*Catch up 2m*, *Explain last*, *Draft reply*), multi-turn Q&A, and an opt-in Notes tab.
  - **Post-Call Editorial Canvas**: Clean 68ch recap document, collapsible key chapters, `/` Recipes (Executive Recap, Follow-up Email, Action List, 1:1, Tech Brief — cached separately per template in SQLite!), Top-3 unknown voice cluster triage, hover-only snippet audio replay, and a collapsible Transcript/Ask/Slides Inspector (`⌘\`).
- **Global Ambient HUD & Rescue Sheet (`⌘⇧Space`)**
  - Click-through target-first floating captions hidden from screen sharing by default (`NSWindowSharingType::None`).
  - Hold **`⌥`** (or press **`⌘⇧L`**) to move, resize, mute, flag, or hide captions without leaving Zoom/Teams/Meet.
  - Press **`⌘⇧Space`** from anywhere to summon the non-activating **Live Rescue Sheet** directly under your captions.
- **Universal `⌘K` Command Palette & Hybrid Cross-Meeting Memory**
  - Backed by **SQLite (WAL) + FTS5 + local vector embeddings**, searching transcripts, summaries, notes, and OCR'd slides in milliseconds.
- **Opt-In / Auto-Expiring Local `.m4a` Audio Archive (Privacy-Honest)**
  - Dual-track local `.m4a` recording (`0o600`, excluded from Time Machine) with configurable retention (**Off**, **Delete after polish**, **7 days** default rolling window, **30 days**, **Keep**) and a **1-click Wipe** control. Powers hover snippet replay, non-destructive post-call refinement, and retroactive voiceprint learning.
  - Note: Unlike v1.x (which never persisted audio), v2.0 keeps a **local-only, auto-expiring** rolling buffer by default — set **Local Audio Archive → Off** in Settings anytime to disable disk recording completely.
- **Shared-Screen Slide Recognition (Allowlisted On-Device Vision OCR)**
  - Captures visual diffs strictly from allowlisted meeting windows (paused instantly via **Audio only for this call**), indexes slide text locally, and automatically enriches terminology for translation and search.
- **Hybrid Compute Mode (`Automatic` | `Server Only` | `On-Device`)**
  - Uses your private GPU server for zero-battery-drain live calls and optionally bursts to Apple Silicon (`llama-server` Metal) when plugged in for deeper post-call synthesis.
- **Read-Only Local MCP Server**
  - Loopback-only (`127.0.0.1`), Bearer-authed, `SQLITE_OPEN_READ_ONLY` JSON-RPC server honoring per-meeting `no_mcp` flags — with 1-click **Copy Claude / Cursor Config** in Settings. *(External cloud MCP clients may transmit retrieved snippets to their API.)*
- **Global macOS Shortcuts & Runaway Protection**
  - System-wide Carbon hotkeys (`⌘⇧Space`, `⌘⇧R`, `⌘⇧P`, `⌘⇧M`, `⌘⇧B`, `⌘⇧S`, `⌘⇧L`), silence auto-stop countdown, sleep observer, macOS Keychain secret storage, and strict CSP.

---

## Keyboard Shortcuts

| Shortcut | Scope | Action |
|---|---|---|
| `⌘⇧Space` | Global | Open / close Live Rescue Sheet |
| `Hold Right ⌥` | Global | Push-to-talk dictation (Dutchie Flow) |
| `⌘⇧D` | Global | Start / Stop hands-free dictation (Dutchie Flow) |
| `⌘⇧R` | Global | Start / End meeting |
| `⌘⇧P` | Global | Pause / Resume recording |
| `⌘⇧M` | Global | Mute / Unmute your mic |
| `⌘⇧B` | Global | Flag key moment |
| `⌘⇧S` | Global | Cycle floating captions (`Off → Dual → Target`) |
| `⌘⇧L` | Global | Unlock / Lock floating captions (or hold `⌥`) |
| `⌘K` | App | Command Palette & hybrid search |
| `⌘[` | App | Toggle Library Sidebar |
| `⌘\` | App | Toggle Post-Call Inspector |
| `⌘F` | App | Filter transcript |
| `⌘Z` | App | Undo last speaker edit |
| `⌘,` | App | Open Settings |

---

## Quick Start

### 1. Deploy the Private GPU Server

```bash
git clone https://github.com/pawan0305/onetruedutchie.git
cd onetruedutchie
bash server/deploy.sh <your-ssh-host> 8448
```

### 2. Build & Install the macOS App

```bash
bash scripts/install.sh
```

Launch `/Applications/OneTrueDutchie.app`, open **Settings (`⌘,`) → Privacy & Integrations**, paste your Tailscale Serve URL and Bearer token (saved in macOS Keychain), grant Screen Recording + Microphone permissions when prompted, and press **`⌘⇧R`** to start.

---

## Prerequisites

| Tool | Min version |
|---|---|
| macOS | 13 Ventura (Apple Silicon recommended) |
| Xcode Command Line Tools | `xcode-select --install` |
| Rust | stable |
| Node.js | 20+ |
| GPU Server (optional for local/cloud mode) | Linux + NVIDIA GPU (4 GB+ VRAM) + Docker + NVIDIA Container Toolkit |

---

## License

MIT — see [LICENSE](LICENSE).
