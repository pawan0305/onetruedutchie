import { memo, useEffect, useRef, useState } from "react";
import { langShort } from "../lib/lang";
import { shortModelLabel } from "../lib/models";
import type {
  DgStatus,
  PolishStatus,
  SettingsView,
  SttModelInfo,
} from "../lib/types";
import {
  CaptionsIcon,
  CheckIcon,
  DownloadIcon,
  EyeOffIcon,
  FlagIcon,
  GlobeIcon,
  HeadphonesIcon,
  MicIcon,
  MicOffIcon,
  MoreIcon,
  PauseIcon,
  PlayIcon,
  SearchIcon,
  SettingsIcon,
  ShieldIcon,
  SidebarIcon,
  StopIcon,
  UsersIcon,
  WifiOffIcon,
} from "./Icons";

interface Props {
  sidebarOpen: boolean;
  onToggleSidebar: () => void;
  meetingId: string | null;
  meetingTitle: string | null;
  meetingStartedAt: string | null;
  running: boolean;
  starting: boolean;
  paused: boolean;
  micMuted: boolean;
  audioOnly: boolean;
  visualCapturing: boolean;
  keepLocal?: boolean;
  externalAgentActive?: boolean;
  settings: SettingsView | null;
  dgStatus: DgStatus;
  serverState: string;
  activeModel: string;
  availableModels: SttModelInfo[];
  polishStatus: PolishStatus | null;
  isPeekingPast: boolean;
  onBackToLive: () => void;
  onStart: () => void;
  onStop: () => void;
  onTogglePause: () => void;
  onToggleMicMute: () => void;
  onToggleAudioOnly: () => void;
  onToggleVisualOcr: () => void;
  onToggleKeepLocal?: () => void;
  onFlagMoment: () => void;
  onRenameMeeting: (title: string) => void;
  onToggleTranslate: (enabled: boolean) => void;
  onToggleAudioMode: () => void;
  onCycleOverlay: () => void;
  onSelectModel: (presetId: string) => void;
  onOpenCommandPalette: () => void;
  onOpenSpeakers: () => void;
  onOpenSettings: () => void;
  onExportMarkdown: () => void;
}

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

/**
 * Calm 5-control native macOS titlebar:
 *   Left:  [Sidebar toggle] · [Title + quiet live/refining/offline dot]
 *   Right: [Mic Mute] · [Start / End] · [⌘K] · [⋯ Overflow Popover]
 */
export const TopBar = memo(function TopBar({
  sidebarOpen,
  onToggleSidebar,
  meetingId,
  meetingTitle,
  meetingStartedAt,
  running,
  starting,
  paused,
  micMuted,
  audioOnly,
  visualCapturing,
  keepLocal = false,
  externalAgentActive = false,
  settings,
  dgStatus,
  serverState,
  activeModel,
  availableModels,
  polishStatus,
  isPeekingPast,
  onBackToLive,
  onStart,
  onStop,
  onTogglePause,
  onToggleMicMute,
  onToggleAudioOnly,
  onToggleVisualOcr,
  onToggleKeepLocal,
  onFlagMoment,
  onRenameMeeting,
  onToggleTranslate,
  onToggleAudioMode,
  onCycleOverlay,
  onSelectModel,
  onOpenCommandPalette,
  onOpenSpeakers,
  onOpenSettings,
  onExportMarkdown,
}: Props) {
  const [editingTitle, setEditingTitle] = useState<string | null>(null);
  const [menuOpen, setMenuOpen] = useState(false);
  const menuRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setEditingTitle(null);
  }, [meetingId]);

  useEffect(() => {
    if (!menuOpen) return;
    const onDown = (e: MouseEvent) => {
      if (menuRef.current && !menuRef.current.contains(e.target as Node)) {
        setMenuOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setMenuOpen(false);
    };
    window.addEventListener("mousedown", onDown);
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("mousedown", onDown);
      window.removeEventListener("keydown", onKey);
    };
  }, [menuOpen]);

  const ready = settings?.ready_to_start ?? false;
  const usingServer = settings?.stt_provider === "server";
  const audioMode = settings?.audio_mode === "room" ? "room" : "call";
  const targetShort = langShort(settings?.target_language, "EN");
  const modelLabel = shortModelLabel(activeModel);
  const isReconnecting =
    running && (dgStatus === "reconnecting" || serverState === "reconnecting");
  const isWaking =
    running && (serverState === "waking" || serverState === "downloading");
  const isPolishing =
    !running &&
    polishStatus &&
    polishStatus.meeting_id === meetingId &&
    (polishStatus.state === "running" || polishStatus.state === "queued");

  return (
    <header className="topbar" data-tauri-drag-region>
      <div className="topbar-left" data-tauri-drag-region>
        <button
          type="button"
          className={`tb-icon-btn${sidebarOpen ? " active" : ""}`}
          onClick={onToggleSidebar}
          title="Toggle library sidebar (⌘[)"
          aria-label="Toggle library sidebar"
        >
          <SidebarIcon size={15} />
        </button>

        {meetingId && meetingTitle !== null ? (
          editingTitle !== null ? (
            <input
              className="tb-title-input"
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
            <div className="tb-title-group">
              <button
                type="button"
                className="tb-title"
                onClick={() => setEditingTitle(meetingTitle)}
                title="Click to rename"
              >
                {running && !isPeekingPast && (
                  <span
                    className={`tb-live-dot${paused ? " paused" : isReconnecting || isWaking ? " warn" : ""}`}
                  />
                )}
                <span className="tb-title-text">{meetingTitle}</span>
              </button>

              {running && meetingStartedAt && !isPeekingPast && (
                <ElapsedClock
                  startedAt={meetingStartedAt}
                  running={running}
                  paused={paused}
                />
              )}

              {isPeekingPast && (
                <button
                  type="button"
                  className="tb-status-pill live-return"
                  onClick={onBackToLive}
                >
                  <span className="tb-live-dot" />
                  <span>Return to live</span>
                </button>
              )}

              {!isPeekingPast && isWaking && (
                <span className="tb-status-pill warn">
                  <span className="mini-spinner" />
                  <span>Starting…</span>
                </span>
              )}

              {!isPeekingPast && isReconnecting && (
                <span className="tb-status-pill warn">
                  <WifiOffIcon size={11} />
                  <span>Buffered locally</span>
                </span>
              )}

              {!isPeekingPast && paused && (
                <span className="tb-status-pill warn">Paused</span>
              )}

              {!isPeekingPast && externalAgentActive && !keepLocal && (
                <span
                  className="gov-micro-badge"
                  title="External AI model active — audio & voiceprints remain private"
                >
                  <ShieldIcon size={10} />
                  <span>External AI</span>
                </span>
              )}

              {isPolishing && (
                <span className="tb-status-pill quiet">
                  <span className="mini-spinner" />
                  <span>Refining…</span>
                </span>
              )}
            </div>
          )
        ) : (
          <span className="tb-wordmark" data-tauri-drag-region>
            OneTrueDutchie
          </span>
        )}
      </div>

      <div className="topbar-right">
        {!ready && (
          <button
            type="button"
            className="tb-warn-btn"
            onClick={onOpenSettings}
          >
            Set up
          </button>
        )}

        <button
          type="button"
          className={`tb-icon-btn${micMuted ? " muted" : ""}`}
          onClick={onToggleMicMute}
          aria-pressed={micMuted}
          title={
            micMuted
              ? "Unmute your mic (⌘⇧M)"
              : "Mute your mic only — call audio continues (⌘⇧M)"
          }
        >
          {micMuted ? <MicOffIcon size={15} /> : <MicIcon size={15} />}
        </button>

        {running ? (
          <button
            type="button"
            className="tb-primary-btn stop"
            onClick={onStop}
            title="End & save meeting (⌘⇧R)"
          >
            <StopIcon size={11} />
            <span>End</span>
          </button>
        ) : (
          <button
            type="button"
            className="tb-primary-btn start"
            onClick={onStart}
            disabled={!ready || starting}
            title={ready ? "Start meeting (⌘⇧R)" : "Configure Settings first"}
          >
            <span className="rec-circle" />
            <span>{starting ? "Starting…" : "Start"}</span>
          </button>
        )}

        <button
          type="button"
          className="tb-kbd-btn"
          onClick={onOpenCommandPalette}
          title="Command palette & search (⌘K)"
        >
          <SearchIcon size={13} />
          <span className="kbd-hint">⌘K</span>
        </button>

        <div className="tb-menu-anchor" ref={menuRef}>
          <button
            type="button"
            className={`tb-icon-btn${menuOpen ? " active" : ""}`}
            onClick={() => setMenuOpen((v) => !v)}
            title="More controls"
            aria-label="More controls"
            aria-expanded={menuOpen}
          >
            <MoreIcon size={16} />
          </button>

          {menuOpen && (
            <div className="popover-menu" role="menu">
              {running && (
                <>
                  <button
                    type="button"
                    className="menu-item"
                    onClick={() => {
                      onTogglePause();
                      setMenuOpen(false);
                    }}
                  >
                    {paused ? <PlayIcon size={13} /> : <PauseIcon size={13} />}
                    <span>{paused ? "Resume recording" : "Pause recording"}</span>
                    <kbd>⌘⇧P</kbd>
                  </button>
                  <button
                    type="button"
                    className="menu-item"
                    onClick={() => {
                      onFlagMoment();
                      setMenuOpen(false);
                    }}
                  >
                    <FlagIcon size={13} />
                    <span>Flag moment</span>
                    <kbd>⌘⇧B</kbd>
                  </button>
                  <div className="menu-sep" />
                </>
              )}

              {usingServer && (
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onToggleAudioMode();
                    setMenuOpen(false);
                  }}
                >
                  <HeadphonesIcon size={13} />
                  <span>
                    {audioMode === "call"
                      ? "Switch to In-Person Room"
                      : "Switch to Online Call"}
                  </span>
                </button>
              )}

              <button
                type="button"
                className="menu-item"
                onClick={() => {
                  onToggleAudioOnly();
                  setMenuOpen(false);
                }}
              >
                <EyeOffIcon size={13} />
                <span>Audio only for this call</span>
                {audioOnly && <CheckIcon size={13} className="menu-check" />}
              </button>

              {meetingId && onToggleKeepLocal && (
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onToggleKeepLocal();
                    setMenuOpen(false);
                  }}
                >
                  <ShieldIcon size={13} />
                  <span>Keep 100% local (no external AI)</span>
                  {keepLocal && <CheckIcon size={13} className="menu-check" />}
                </button>
              )}

              {!audioOnly && settings?.visual_ocr_enabled && running && (
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onToggleVisualOcr();
                    setMenuOpen(false);
                  }}
                >
                  <EyeOffIcon size={13} />
                  <span>
                    {visualCapturing
                      ? "Pause slide capture"
                      : "Resume slide capture"}
                  </span>
                </button>
              )}

              <button
                type="button"
                className="menu-item"
                onClick={() => {
                  onToggleTranslate(!(settings?.translate ?? true));
                  setMenuOpen(false);
                }}
              >
                <GlobeIcon size={13} />
                <span>Translate to {targetShort}</span>
                {settings?.translate && (
                  <CheckIcon size={13} className="menu-check" />
                )}
              </button>

              <button
                type="button"
                className="menu-item"
                onClick={() => {
                  onCycleOverlay();
                  setMenuOpen(false);
                }}
              >
                <CaptionsIcon size={13} />
                <span>
                  Subtitles:{" "}
                  {settings?.overlay_mode === "dual"
                    ? "Dual"
                    : settings?.overlay_mode === "en"
                      ? targetShort
                      : "Off"}
                </span>
                <kbd>⌘⇧S</kbd>
              </button>

              {usingServer && availableModels.length > 0 && (
                <>
                  <div className="menu-sep" />
                  <div className="menu-section-label">
                    Speed · {modelLabel}
                  </div>
                  {availableModels.map((m) => {
                    const active = (settings?.stt_model || activeModel) === m.id;
                    return (
                      <button
                        key={m.id}
                        type="button"
                        className="menu-item"
                        onClick={() => {
                          onSelectModel(m.id);
                          setMenuOpen(false);
                        }}
                      >
                        <span className="menu-spacer" />
                        <span>{shortModelLabel(m.id)}</span>
                        {active && <CheckIcon size={13} className="menu-check" />}
                      </button>
                    );
                  })}
                </>
              )}

              <div className="menu-sep" />

              {meetingId && (
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onExportMarkdown();
                    setMenuOpen(false);
                  }}
                >
                  <DownloadIcon size={13} />
                  <span>Copy Markdown</span>
                </button>
              )}

              {usingServer && (
                <button
                  type="button"
                  className="menu-item"
                  onClick={() => {
                    onOpenSpeakers();
                    setMenuOpen(false);
                  }}
                >
                  <UsersIcon size={13} />
                  <span>Voices &amp; Profiles</span>
                </button>
              )}

              <button
                type="button"
                className="menu-item"
                onClick={() => {
                  onOpenSettings();
                  setMenuOpen(false);
                }}
              >
                <SettingsIcon size={13} />
                <span>Settings</span>
                <kbd>⌘,</kbd>
              </button>
            </div>
          )}
        </div>
      </div>
    </header>
  );
});
