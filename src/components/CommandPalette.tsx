import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/tauri";
import type { MeetingSearchHit, MeetingSummaryRow } from "../lib/types";
import {
  CaptionsIcon,
  DownloadIcon,
  FlagIcon,
  HeadphonesIcon,
  ImageIcon,
  MergeIcon,
  MicIcon,
  SearchIcon,
  SettingsIcon,
  SparkleIcon,
  StopIcon,
  UsersIcon,
} from "./Icons";

interface CommandAction {
  id: string;
  label: string;
  hint?: string;
  shortcut?: string;
  icon: React.ReactNode;
  run: () => void;
}

interface Props {
  open: boolean;
  running: boolean;
  meetings: MeetingSummaryRow[];
  onClose: () => void;
  onOpenMeeting: (id: string, focusSegmentId?: string | null) => void;
  onStartStop: () => void;
  onToggleMute: () => void;
  onFlagMoment: () => void;
  onCycleOverlay: () => void;
  onToggleAudioMode: () => void;
  onToggleAudioOnly: () => void;
  onExportMarkdown: () => void;
  onOpenSpeakers: () => void;
  onOpenSettings: () => void;
  onSwitchModel: (preset: string) => void;
  onMergeCurrent?: () => void;
  onAskCurrent?: (q: string) => void;
}

export function CommandPalette({
  open,
  running,
  meetings,
  onClose,
  onOpenMeeting,
  onStartStop,
  onToggleMute,
  onFlagMoment,
  onCycleOverlay,
  onToggleAudioMode,
  onToggleAudioOnly,
  onExportMarkdown,
  onOpenSpeakers,
  onOpenSettings,
  onSwitchModel,
  onMergeCurrent,
  onAskCurrent,
}: Props) {
  const [query, setQuery] = useState("");
  const [hits, setHits] = useState<MeetingSearchHit[]>([]);
  const [searching, setSearching] = useState(false);
  const [activeIdx, setActiveIdx] = useState(0);
  const inputRef = useRef<HTMLInputElement>(null);
  const seqRef = useRef(0);

  useEffect(() => {
    if (!open) return;
    setQuery("");
    setHits([]);
    setActiveIdx(0);
    window.setTimeout(() => inputRef.current?.focus(), 10);
  }, [open]);

  // Debounced hybrid cross-meeting search (`FTS5` + local semantic vectors).
  useEffect(() => {
    if (!open) return;
    const trimmed = query.trim();
    if (!trimmed) {
      seqRef.current += 1;
      setHits([]);
      setSearching(false);
      return;
    }

    const seq = ++seqRef.current;
    setSearching(true);
    const timer = window.setTimeout(async () => {
      try {
        const res = await api.hybridSearchMeetings(trimmed, undefined, 12);
        if (seqRef.current === seq) {
          setHits(res);
          setActiveIdx(0);
        }
      } catch {
        try {
          const fallback = await api.searchMeetings(trimmed);
          if (seqRef.current === seq) {
            setHits(fallback.slice(0, 12));
            setActiveIdx(0);
          }
        } catch {
          if (seqRef.current === seq) setHits([]);
        }
      } finally {
        if (seqRef.current === seq) setSearching(false);
      }
    }, 160);

    return () => window.clearTimeout(timer);
  }, [open, query]);

  const actions = useMemo<CommandAction[]>(() => {
    const base: CommandAction[] = [
      {
        id: "start-stop",
        label: running ? "End current meeting" : "Start new meeting",
        shortcut: "⌘⇧R",
        icon: running ? <StopIcon size={13} /> : <SparkleIcon size={13} />,
        run: onStartStop,
      },
      {
        id: "mute",
        label: "Toggle microphone mute",
        shortcut: "⌘⇧M",
        icon: <MicIcon size={13} />,
        run: onToggleMute,
      },
      {
        id: "overlay",
        label: "Cycle floating subtitles",
        shortcut: "⌘⇧S",
        icon: <CaptionsIcon size={13} />,
        run: onCycleOverlay,
      },
      {
        id: "audio-mode",
        label: "Switch Call / Room audio mode",
        icon: <HeadphonesIcon size={13} />,
        run: onToggleAudioMode,
      },
      {
        id: "audio-only",
        label: "Toggle Audio-Only mode (pause slide OCR)",
        icon: <ImageIcon size={13} />,
        run: onToggleAudioOnly,
      },
      {
        id: "model-fast",
        label: "Speed: Fast (Parakeet TDT v3)",
        icon: <SparkleIcon size={13} />,
        run: () => onSwitchModel("parakeet-v3"),
      },
      {
        id: "model-balanced",
        label: "Speed: Balanced (Whisper Turbo)",
        icon: <SparkleIcon size={13} />,
        run: () => onSwitchModel("whisper-turbo"),
      },
      {
        id: "model-accurate",
        label: "Speed: Max Accuracy (Whisper Large-v3)",
        icon: <SparkleIcon size={13} />,
        run: () => onSwitchModel("whisper-large-v3"),
      },
      {
        id: "export-md",
        label: "Copy meeting Markdown",
        icon: <DownloadIcon size={13} />,
        run: onExportMarkdown,
      },
      {
        id: "voices",
        label: "Open Voices & Profiles",
        icon: <UsersIcon size={13} />,
        run: onOpenSpeakers,
      },
      {
        id: "settings",
        label: "Open Settings",
        shortcut: "⌘,",
        icon: <SettingsIcon size={13} />,
        run: onOpenSettings,
      },
    ];
    if (onMergeCurrent) {
      base.push({
        id: "merge-current",
        label: "Merge current meeting into…",
        icon: <MergeIcon size={13} />,
        run: onMergeCurrent,
      });
    }
    if (running) {
      base.splice(1, 0, {
        id: "flag",
        label: "Flag current moment",
        shortcut: "⌘⇧B",
        icon: <FlagIcon size={13} />,
        run: onFlagMoment,
      });
    }
    return base;
  }, [
    running,
    onStartStop,
    onToggleMute,
    onFlagMoment,
    onCycleOverlay,
    onToggleAudioMode,
    onToggleAudioOnly,
    onSwitchModel,
    onExportMarkdown,
    onOpenSpeakers,
    onOpenSettings,
    onMergeCurrent,
  ]);

  const trimmed = query.trim().toLowerCase();
  const filteredActions = useMemo(() => {
    if (!trimmed) return actions.slice(0, 8);
    return actions.filter((a) => a.label.toLowerCase().includes(trimmed));
  }, [actions, trimmed]);

  const recentFallback = useMemo(
    () => (trimmed ? [] : meetings.slice(0, 5)),
    [meetings, trimmed],
  );

  type Entry =
    | { kind: "ask"; text: string }
    | { kind: "hit"; hit: MeetingSearchHit }
    | { kind: "meeting"; row: MeetingSummaryRow }
    | { kind: "action"; action: CommandAction };

  const entries = useMemo<Entry[]>(() => {
    const out: Entry[] = [];
    if (trimmed && onAskCurrent) {
      out.push({ kind: "ask", text: query.trim() });
    }
    for (const h of hits) out.push({ kind: "hit", hit: h });
    for (const r of recentFallback) out.push({ kind: "meeting", row: r });
    for (const a of filteredActions) out.push({ kind: "action", action: a });
    return out;
  }, [trimmed, query, onAskCurrent, hits, recentFallback, filteredActions]);

  if (!open) return null;

  const execute = (entry: Entry | undefined) => {
    if (!entry) return;
    onClose();
    if (entry.kind === "ask") onAskCurrent?.(entry.text);
    else if (entry.kind === "hit") onOpenMeeting(entry.hit.meeting_id, entry.hit.matched_segment_id);
    else if (entry.kind === "meeting") onOpenMeeting(entry.row.id);
    else entry.action.run();
  };

  return (
    <div className="palette-backdrop" onClick={onClose}>
      <div
        className="palette-dialog"
        role="dialog"
        aria-modal="true"
        aria-label="Command Palette"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="palette-input-row">
          <SearchIcon size={15} className="palette-icon" />
          <input
            ref={inputRef}
            type="text"
            placeholder="Search meetings, slides, quotes — or run a command…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Escape") {
                e.preventDefault();
                onClose();
              } else if (e.key === "ArrowDown") {
                e.preventDefault();
                setActiveIdx((i) => Math.min(entries.length - 1, i + 1));
              } else if (e.key === "ArrowUp") {
                e.preventDefault();
                setActiveIdx((i) => Math.max(0, i - 1));
              } else if (e.key === "Enter") {
                e.preventDefault();
                execute(entries[activeIdx]);
              }
            }}
          />
          {searching && <span className="mini-spinner" />}
          <kbd>Esc</kbd>
        </div>

        <div className="palette-results scroll">
          {entries.length === 0 ? (
            <div className="palette-empty">
              {searching ? "Searching…" : "No matching meetings or commands."}
            </div>
          ) : (
            entries.map((entry, idx) => {
              const selected = idx === activeIdx;
              const key =
                entry.kind === "ask"
                  ? "ask"
                  : entry.kind === "hit"
                    ? `hit-${entry.hit.meeting_id}-${entry.hit.matched_segment_id ?? idx}`
                    : entry.kind === "meeting"
                      ? `mtg-${entry.row.id}`
                      : `act-${entry.action.id}`;

              return (
                <button
                  key={key}
                  type="button"
                  className={`palette-item${selected ? " selected" : ""}`}
                  onMouseEnter={() => setActiveIdx(idx)}
                  onClick={() => execute(entry)}
                >
                  {entry.kind === "ask" && (
                    <>
                      <SparkleIcon size={13} className="pal-accent" />
                      <span className="pal-main">
                        Ask {running ? "live meeting" : "current meeting"}: &ldquo;{entry.text}&rdquo;
                      </span>
                    </>
                  )}
                  {entry.kind === "hit" && (
                    <div className="pal-hit">
                      <div className="pal-hit-top">
                        <span className="pal-main">{entry.hit.title}</span>
                        {entry.hit.match_source && (
                          <span className="pal-source-badge">{entry.hit.match_source}</span>
                        )}
                      </div>
                      {entry.hit.snippet && (
                        <div className="pal-snippet">{entry.hit.snippet}</div>
                      )}
                    </div>
                  )}
                  {entry.kind === "meeting" && (
                    <>
                      <span className="pal-main">{entry.row.title}</span>
                      <span className="pal-meta">
                        {new Date(entry.row.started_at).toLocaleDateString(undefined, {
                          month: "short",
                          day: "numeric",
                        })}
                      </span>
                    </>
                  )}
                  {entry.kind === "action" && (
                    <>
                      <span className="pal-icon">{entry.action.icon}</span>
                      <span className="pal-main">{entry.action.label}</span>
                      {entry.action.shortcut && <kbd>{entry.action.shortcut}</kbd>}
                    </>
                  )}
                </button>
              );
            })
          )}
        </div>
      </div>
    </div>
  );
}
