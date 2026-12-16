import { memo, useEffect, useState } from "react";
import { langShort } from "../lib/lang";
import { shortModelLabel } from "../lib/models";
import type {
  DgStatus,
  MeetingCost,
  ServerHealth,
  SettingsView,
} from "../lib/types";
import { AudioMeter } from "./AudioMeter";

interface Props {
  meetingId: string | null;
  meetingTitle: string | null;
  meetingStartedAt: string | null;
  hasTranscript: boolean;
  autoTitling: boolean;
  running: boolean;
  starting: boolean;
  paused: boolean;
  micMuted: boolean;
  settings: SettingsView | null;
  dgStatus: DgStatus;
  serverState: string;
  activeModel: string;
  lastSttMs: number | null;
  serverHealth: ServerHealth | null;
  speakersCount: number;
  cost: MeetingCost | null;
  onStart: () => void;
  onStop: () => void;
  onTogglePause: () => void;
  onToggleMicMute: () => void;
  onOpenSettings: () => void;
  onOpenSpeakers: () => void;
  onOpenHistory: () => void;
  onRenameMeeting: (title: string) => void;
  onAutoTitle: () => void;
  onToggleTranslate: (enabled: boolean) => void;
  onToggleAudioMode: () => void;
  onCycleOverlay: () => void;
  onChangeOverlayFontSize: (delta: number) => void;
  onToggleOverlayLocked: () => void;
}

function estimateCost(c: MeetingCost): number {
  const dg = (c.deepgram_audio_secs / 60) * 0.0043;
  const an =
    (c.anthropic_input_tokens / 1_000_000) * 1.0 +
    (c.anthropic_output_tokens / 1_000_000) * 5.0 +
    (c.anthropic_cache_read_tokens / 1_000_000) * 0.1;
  return dg + an;
}

/** Isolated 1Hz elapsed clock so TopBar/App never re-render every second. */
const ElapsedClock = memo(function ElapsedClock({
  startedAt,
  running,
  paused,
}: {
  startedAt: string;
  running: boolean;
  paused: boolean;
}) {
  const [elapsedSec, setElapsedSec] = useState(0);

  useEffect(() => {
    const startMs = new Date(startedAt).getTime();
    const update = () => {
      setElapsedSec(Math.max(0, Math.floor((Date.now() - startMs) / 1000)));
    };
    update();
    if (!running || paused) return;
    const id = window.setInterval(update, 1000);
    return () => window.clearInterval(id);
  }, [startedAt, running, paused]);

  const hh = Math.floor(elapsedSec / 3600);
  const mm = Math.floor((elapsedSec % 3600) / 60);
  const ss = elapsedSec % 60;
  const label =
    hh > 0
      ? `${String(hh).padStart(2, "0")}:${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`
      : `${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;

  return <span className="elapsed-clock">{label}</span>;
});

export const TopBar = memo(function TopBar({
  meetingId,
  meetingTitle,
  meetingStartedAt,
  hasTranscript,
  autoTitling,
  running,
  starting,
  paused,
  micMuted,
  settings,
  dgStatus,
  serverState,
  activeModel,
  lastSttMs,
  serverHealth,
  speakersCount,
  cost,
  onStart,
  onStop,
  onTogglePause,
  onToggleMicMute,
  onOpenSettings,
  onOpenSpeakers,
  onOpenHistory,
  onRenameMeeting,
  onAutoTitle,
  onToggleTranslate,
  onToggleAudioMode,
  onCycleOverlay,
  onChangeOverlayFontSize,
  onToggleOverlayLocked,
}: Props) {
  const [editingTitle, setEditingTitle] = useState<string | null>(null);

  useEffect(() => {
    setEditingTitle(null);
  }, [meetingId]);

  const ready = settings?.ready_to_start ?? false;
  const isPrivate = settings?.is_fully_private ?? false;
  const usingServer = settings?.stt_provider === "server";
  const audioMode = settings?.audio_mode === "room" ? "room" : "call";
  const targetShort = langShort(settings?.target_language, "EN");
  const modelShort = shortModelLabel(activeModel);

  const isSleeping = serverHealth?.ok && serverHealth.gpu_state === "sleeping";
  const isWaking =
    running && (serverState === "waking" || serverState === "downloading");
  const isReconnecting =
    running && (dgStatus === "reconnecting" || serverState === "reconnecting");

  const statusDotClass = (() => {
    if (running) {
      if (isWaking || isReconnecting) return "dg-status-reconnecting";
      if (serverState === "error") return "dg-status-disconnected";
      return `dg-status-${dgStatus === "disconnected" && serverState === "ready" ? "connected" : dgStatus}`;
    }
    if (serverHealth?.ok) return "dg-status-connected";
    return isPrivate ? "dg-status-idle" : "dg-status-cloud";
  })();

  const pillLabel = (() => {
    if (!isPrivate) return "Cloud API";
    if (running) {
      if (serverState === "downloading") return `Downloading ${modelShort}…`;
      if (serverState === "waking") return `Waking GPU…`;
      if (isReconnecting) return "Reconnecting…";
      if (lastSttMs && lastSttMs > 0) return `${modelShort} · ${lastSttMs}ms`;
      if (serverHealth?.ok) return `${modelShort} · ${serverHealth.latency_ms}ms`;
      return modelShort;
    }
    if (serverHealth?.ok) {
      return isSleeping
        ? `GPU Idle · ${modelShort}`
        : `${modelShort} · ${serverHealth.latency_ms}ms`;
    }
    return `Private · ${modelShort}`;
  })();

  const serverTitle = serverHealth
    ? `${serverHealth.gpu?.name || "Private GPU"} (${isSleeping ? "Sleeping · 0 MiB VRAM — wakes on Start" : `Active · ${serverHealth.gpu?.vram_used_mib ?? 0}/${serverHealth.gpu?.vram_total_mib ?? 0} MiB`}) · STT ${serverHealth.stt_model} · Voices ${serverHealth.speaker_model || "WeSpeaker"} · ${serverHealth.latency_ms}ms — click to configure`
    : isPrivate
      ? `Private GPU Server (${settings?.server_url || "configured"}) — click to configure`
      : "Cloud API mode (click Settings to switch to Private GPU Server)";

  return (
    <header className="topbar">
      <div className="topbar-left">
        <span className="brand" title="OneTrueDutchie v1.3">
          <span className="brand-dot" />
          <span className="brand-name">OneTrueDutchie</span>
        </span>
        {meetingId && meetingTitle !== null ? (
          editingTitle !== null ? (
            <input
              className="title-input"
              value={editingTitle}
              autoFocus
              onChange={(e) => setEditingTitle(e.target.value)}
              onBlur={() => {
                const next = editingTitle.trim();
                if (next && next !== meetingTitle) onRenameMeeting(next);
                setEditingTitle(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                if (e.key === "Escape") setEditingTitle(null);
              }}
            />
          ) : (
            <div className="title-cluster">
              <span
                className="title"
                onClick={() => setEditingTitle(meetingTitle)}
                title="Click to rename meeting"
              >
                <span className="title-text">{meetingTitle}</span>
                {running && !paused && <span className="rec-dot" title="Recording live" />}
                {running && meetingStartedAt && (
                  <ElapsedClock
                    startedAt={meetingStartedAt}
                    running={running}
                    paused={paused}
                  />
                )}
                {running && paused && <span className="paused-badge">PAUSED</span>}
              </span>
              {hasTranscript && (
                <button
                  className={`title-auto-btn${autoTitling ? " busy" : ""}`}
                  onClick={onAutoTitle}
                  disabled={autoTitling}
                  title="Auto-generate meeting title & tags from transcript"
                  aria-label="Auto-generate meeting title and tags"
                >
                  {autoTitling ? "…" : "✨"}
                </button>
              )}
            </div>
          )
        ) : (
          <span className="title muted">Ready</span>
        )}
      </div>

      <div className="topbar-right">
        {running && <AudioMeter active={running && !paused} micMuted={micMuted} />}

        <button
          className={`privacy-pill ${isPrivate ? (isWaking ? "waking" : "private") : "cloud"}`}
          onClick={onOpenSettings}
          title={serverTitle}
        >
          <span className={`status-dot ${statusDotClass}`} />
          <span>{pillLabel}</span>
        </button>

        {!isPrivate &&
          cost &&
          (cost.deepgram_audio_secs > 0 || cost.anthropic_output_tokens > 0) && (
            <span
              className="pane-sub"
              title={`Deepgram ${(cost.deepgram_audio_secs / 60).toFixed(1)} min · LLM ${cost.anthropic_input_tokens} in / ${cost.anthropic_output_tokens} out`}
            >
              ${estimateCost(cost).toFixed(3)}
            </span>
          )}

        {!ready && (
          <button className="warn" onClick={onOpenSettings}>
            ⚠ Configure
          </button>
        )}

        <div className="pill-group">
          {usingServer && (
            <button
              className="pill-btn"
              onClick={onToggleAudioMode}
              title={
                audioMode === "call"
                  ? "Call Mode: Mic = You, System Audio = Remote speakers (echo-suppressed). Click for In-Person Room Mode."
                  : "Room Mode: Multi-speaker voice fingerprinting on Microphone. Click for Online Call Mode."
              }
            >
              {audioMode === "call" ? "🎧 Call" : "🎙 Room"}
            </button>
          )}
          <button
            className={`pill-btn${settings?.translate ? " active" : ""}`}
            onClick={() => onToggleTranslate(!(settings?.translate ?? true))}
            title={
              settings?.translate
                ? `Live translation to ${settings?.target_language || "English"} is ON`
                : "Live translation is OFF"
            }
          >
            🌐 {settings?.translate ? targetShort : "Off"}
          </button>
          <button
            className={`pill-btn${settings?.overlay_mode !== "off" ? " active" : ""}`}
            onClick={onCycleOverlay}
            title="Floating subtitle overlay: Off → Dual → Translated only (⌘⇧S)"
          >
            CC:{" "}
            {settings?.overlay_mode === "dual"
              ? "Dual"
              : settings?.overlay_mode === "en"
                ? targetShort
                : "Off"}
          </button>
          {settings?.overlay_mode !== "off" && (
            <>
              <button
                className="pill-btn compact"
                onClick={() => onChangeOverlayFontSize(-2)}
                title="Smaller subtitles"
              >
                A−
              </button>
              <button
                className="pill-btn compact"
                onClick={() => onChangeOverlayFontSize(2)}
                title="Larger subtitles"
              >
                A+
              </button>
              <button
                className={`pill-btn compact${settings?.overlay_locked ? "" : " active"}`}
                onClick={onToggleOverlayLocked}
                title={
                  settings?.overlay_locked
                    ? "Overlay locked (click-through). Click to unlock & reposition."
                    : "Overlay unlocked. Click to lock click-through."
                }
              >
                {settings?.overlay_locked ? "🔒" : "🔓"}
              </button>
            </>
          )}
        </div>

        {usingServer && (
          <button
            className="ghost-btn"
            onClick={onOpenSpeakers}
            title="Manage learned speaker voiceprints & enroll your voice"
          >
            Voices{speakersCount > 0 ? ` (${speakersCount})` : ""}
          </button>
        )}
        <button className="ghost-btn" onClick={onOpenHistory} title="Past meetings">
          History
        </button>

        <div className="live-controls">
          <button
            className={`mic-mute-btn${micMuted ? " muted" : ""}`}
            onClick={onToggleMicMute}
            aria-pressed={micMuted}
            aria-label={micMuted ? "Unmute your microphone" : "Mute your microphone"}
            title={
              micMuted
                ? audioMode === "room"
                  ? "Microphone is muted (Room Mode captures mic only). Click to unmute (⌘⇧M)"
                  : "Your mic is muted — remote call audio is still recorded. Click to unmute (⌘⇧M)"
                : audioMode === "room"
                  ? "Mute microphone capture (⌘⇧M)"
                  : "Mute your mic only — remote call audio stays recorded (⌘⇧M)"
            }
          >
            {micMuted ? (
              <svg
                className="mic-svg"
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.2"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <line x1="2" y1="2" x2="22" y2="22" />
                <path d="M18.89 13.23A7.12 7.12 0 0 0 19 12v-2" />
                <path d="M5 10v2a7 7 0 0 0 12 5" />
                <path d="M15 9.34V5a3 3 0 0 0-5.68-1.33" />
                <path d="M9 9v3a3 3 0 0 0 5.12 2.12" />
                <line x1="12" y1="19" x2="12" y2="22" />
              </svg>
            ) : (
              <svg
                className="mic-svg"
                width="13"
                height="13"
                viewBox="0 0 24 24"
                fill="none"
                stroke="currentColor"
                strokeWidth="2.1"
                strokeLinecap="round"
                strokeLinejoin="round"
                aria-hidden="true"
              >
                <path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z" />
                <path d="M19 10v2a7 7 0 0 1-14 0v-2" />
                <line x1="12" y1="19" x2="12" y2="22" />
              </svg>
            )}
            <span className="mic-mute-label">{micMuted ? "Muted" : "Mic"}</span>
          </button>

          {running ? (
            <>
              <button
                className={paused ? "primary" : "ghost-btn"}
                onClick={onTogglePause}
                title={paused ? "Resume recording (⌘⇧P)" : "Pause recording (⌘⇧P)"}
              >
                {paused ? "▶ Resume" : "⏸ Pause"}
              </button>
              <button
                className="primary danger"
                onClick={onStop}
                title="Stop & save meeting (⌘⇧R)"
              >
                ◼ Stop
              </button>
            </>
          ) : (
            <button
              className="primary"
              onClick={onStart}
              disabled={!ready || starting}
              title={
                ready
                  ? "Start live meeting (⌘⇧R)"
                  : "Configure Private GPU Server or API keys first"
              }
            >
              {starting ? "Starting…" : "● Start"}
            </button>
          )}
        </div>

        <button className="icon-btn" onClick={onOpenSettings} title="Settings (⌘,)">
          ⚙
        </button>
      </div>
    </header>
  );
});
