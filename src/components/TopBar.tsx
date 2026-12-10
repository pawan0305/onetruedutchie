import { memo, useEffect, useState } from "react";
import type {
  DgStatus,
  Meeting,
  MeetingCost,
  ServerHealth,
  SettingsView,
} from "../lib/types";
import { AudioMeter } from "./AudioMeter";

interface Props {
  meeting: Meeting | null;
  running: boolean;
  paused: boolean;
  settings: SettingsView | null;
  dgStatus: DgStatus;
  serverHealth: ServerHealth | null;
  speakersCount: number;
  cost: MeetingCost | null;
  onStart: () => void;
  onStop: () => void;
  onTogglePause: () => void;
  onOpenSettings: () => void;
  onOpenSpeakers: () => void;
  onOpenHistory: () => void;
  onRenameMeeting: (title: string) => void;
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
  meeting,
  running,
  paused,
  settings,
  dgStatus,
  serverHealth,
  speakersCount,
  cost,
  onStart,
  onStop,
  onTogglePause,
  onOpenSettings,
  onOpenSpeakers,
  onOpenHistory,
  onRenameMeeting,
  onToggleTranslate,
  onToggleAudioMode,
  onCycleOverlay,
  onChangeOverlayFontSize,
  onToggleOverlayLocked,
}: Props) {
  const [editingTitle, setEditingTitle] = useState<string | null>(null);

  useEffect(() => {
    if (!running) setEditingTitle(null);
  }, [running, meeting?.id]);

  const ready = settings?.ready_to_start ?? false;
  const isPrivate = settings?.is_fully_private ?? false;
  const usingServer = settings?.stt_provider === "server";
  const audioMode = settings?.audio_mode === "room" ? "room" : "call";
  const targetShort = (settings?.target_language || "EN")
    .slice(0, 2)
    .toUpperCase();

  const isSleeping = serverHealth?.ok && serverHealth.gpu_state === "sleeping";
  const serverTitle = serverHealth
    ? `${serverHealth.gpu?.name || "Private GPU"} (${isSleeping ? "Sleeping · 0 MiB VRAM — wakes on Start" : `Active · ${serverHealth.gpu?.vram_used_mib ?? 0}/${serverHealth.gpu?.vram_total_mib ?? 0} MiB`}) · STT ${serverHealth.stt_model} · Voices ${serverHealth.speaker_model || "WeSpeaker"} · ${serverHealth.latency_ms}ms`
    : isPrivate
      ? `Private GPU Server (${settings?.server_url || "configured"})`
      : "Cloud API mode (click Settings to switch to Private GPU Server)";

  return (
    <header className="topbar">
      <div className="topbar-left">
        <span className="brand" title="OneTrueDutchie v1.0">
          <span className="brand-dot" />
          OneTrueDutchie
        </span>
        {meeting ? (
          editingTitle !== null ? (
            <input
              className="title-input"
              value={editingTitle}
              autoFocus
              onChange={(e) => setEditingTitle(e.target.value)}
              onBlur={() => {
                if (editingTitle.trim()) onRenameMeeting(editingTitle.trim());
                setEditingTitle(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                if (e.key === "Escape") setEditingTitle(null);
              }}
            />
          ) : (
            <span
              className="title"
              onClick={() => running && setEditingTitle(meeting.title)}
              title={running ? "Click to rename meeting" : ""}
            >
              <span className="title-text">{meeting.title}</span>
              {running && !paused && <span className="rec-dot" title="Recording live" />}
              {running && (
                <ElapsedClock
                  startedAt={meeting.started_at}
                  running={running}
                  paused={paused}
                />
              )}
              {running && paused && <span className="paused-badge">PAUSED</span>}
            </span>
          )
        ) : (
          <span className="title muted">Ready</span>
        )}
      </div>

      <div className="topbar-right">
        {running && <AudioMeter active={running && !paused} />}

        <button
          className={`privacy-pill ${isPrivate ? "private" : "cloud"}`}
          onClick={onOpenSettings}
          title={serverTitle}
        >
          <span
            className={`status-dot ${
              running
                ? `dg-status-${dgStatus}`
                : serverHealth?.ok
                  ? "dg-status-connected"
                  : isPrivate
                    ? "dg-status-idle"
                    : "dg-status-cloud"
            }`}
          />
          <span>
            {isPrivate
              ? serverHealth?.ok
                ? isSleeping
                  ? "Private GPU · Idle"
                  : `Private GPU · ${serverHealth.latency_ms}ms`
                : "Private GPU"
              : "Cloud API"}
          </span>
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
            ⚠ Configure server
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

        {running ? (
          <div className="live-controls">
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
          </div>
        ) : (
          <button
            className="primary"
            onClick={onStart}
            disabled={!ready}
            title={ready ? "Start live meeting (⌘⇧R)" : "Configure Private GPU Server or API keys first"}
          >
            ● Start
          </button>
        )}

        <button className="icon-btn" onClick={onOpenSettings} title="Settings (⌘,)">
          ⚙
        </button>
      </div>
    </header>
  );
});
