import React, { useCallback, useEffect, useRef, useState } from "react";
import { api, on } from "./lib/tauri";
import type {
  DgStatus,
  Meeting,
  MeetingCost,
  MeetingSummaryRow,
  Segment,
  ServerHealth,
  SettingsView,
  SpeakerProfile,
} from "./lib/types";
import { TopBar } from "./components/TopBar";
import { TranscriptPane } from "./components/TranscriptPane";
import { SummaryPane } from "./components/SummaryPane";
import { ChatPane } from "./components/ChatPane";
import { NotesPane } from "./components/NotesPane";
import { SettingsModal } from "./components/SettingsModal";
import { SpeakersModal } from "./components/SpeakersModal";
import { HistoryDrawer } from "./components/HistoryDrawer";
import { Splitter } from "./components/Splitter";

function usePersistedNumber(
  key: string,
  fallback: number,
): [number, (n: number) => void] {
  const [value, setValue] = useState<number>(() => {
    try {
      const v = localStorage.getItem(key);
      const n = v ? Number(v) : NaN;
      return Number.isFinite(n) ? n : fallback;
    } catch {
      return fallback;
    }
  });
  const set = useCallback(
    (n: number) => {
      setValue(n);
      try {
        localStorage.setItem(key, String(n));
      } catch {
        /* noop */
      }
    },
    [key],
  );
  return [value, set];
}

function usePersistedBool(
  key: string,
  fallback: boolean,
): [boolean, (v: boolean) => void] {
  const [value, setValue] = useState<boolean>(() => {
    try {
      const v = localStorage.getItem(key);
      if (v === null) return fallback;
      return v === "1" || v === "true";
    } catch {
      return fallback;
    }
  });
  const set = useCallback(
    (v: boolean) => {
      setValue(v);
      try {
        localStorage.setItem(key, v ? "1" : "0");
      } catch {
        /* noop */
      }
    },
    [key],
  );
  return [value, set];
}

function langShort(name: string | undefined, fallback: string): string {
  if (!name) return fallback;
  const map: Record<string, string> = {
    multi: "AUTO",
    auto: "AUTO",
    nl: "NL",
    "nl-BE": "NL",
    en: "EN",
    de: "DE",
    fr: "FR",
    es: "ES",
    English: "EN",
    Dutch: "NL",
    German: "DE",
    French: "FR",
    Spanish: "ES",
    Italian: "IT",
    Portuguese: "PT",
    Polish: "PL",
    Russian: "RU",
    Ukrainian: "UA",
    Turkish: "TR",
    Arabic: "AR",
    Hindi: "HI",
    Japanese: "JA",
    Korean: "KO",
  };
  return (
    map[name] ||
    name
      .replace(/[^A-Za-z]/g, "")
      .slice(0, 2)
      .toUpperCase() ||
    fallback
  );
}

export function App() {
  const [settings, setSettings] = useState<SettingsView | null>(null);
  const [serverHealth, setServerHealth] = useState<ServerHealth | null>(null);
  const [speakers, setSpeakers] = useState<SpeakerProfile[]>([]);
  const [meeting, setMeeting] = useState<Meeting | null>(null);
  const [pending, setPending] = useState<Segment | null>(null);
  const [running, setRunning] = useState(false);
  const [streamingChatId, setStreamingChatId] = useState<string | null>(null);
  const [streamingChatText, setStreamingChatText] = useState("");
  const [showSettings, setShowSettings] = useState(false);
  const [showSpeakers, setShowSpeakers] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const [history, setHistory] = useState<MeetingSummaryRow[]>([]);
  const [errors, setErrors] = useState<string[]>([]);
  const [dgStatus, setDgStatus] = useState<DgStatus>("disconnected");
  const [cost, setCost] = useState<MeetingCost | null>(null);
  const [paused, setPaused] = useState(false);
  const [searchTrigger, setSearchTrigger] = useState(0);

  const [transcriptCollapsed, setTranscriptCollapsed] = usePersistedBool(
    "paneCollapsed.transcript",
    false,
  );
  const [summaryCollapsed, setSummaryCollapsed] = usePersistedBool(
    "paneCollapsed.summary",
    false,
  );
  const [chatCollapsed, setChatCollapsed] = usePersistedBool(
    "paneCollapsed.chat",
    false,
  );
  const [notesCollapsed, setNotesCollapsed] = usePersistedBool(
    "paneCollapsed.notes",
    true,
  );

  const meetingRef = useRef<Meeting | null>(null);
  meetingRef.current = meeting;
  const runningRef = useRef(false);
  runningRef.current = running;
  const pausedRef = useRef(false);
  pausedRef.current = paused;
  const settingsRef = useRef<SettingsView | null>(null);
  settingsRef.current = settings;

  const pushError = useCallback((msg: string) => {
    setErrors((prev) => [...prev.slice(-3), msg]);
  }, []);

  const refreshSpeakers = useCallback(async () => {
    if (!settingsRef.current?.server_url) return;
    try {
      setSpeakers(await api.listSpeakers());
    } catch {
      /* server might be offline */
    }
  }, []);

  // Load initial state.
  useEffect(() => {
    (async () => {
      try {
        const s = await api.getSettings();
        setSettings(s);
        settingsRef.current = s;
        if (!s.ready_to_start) {
          setShowSettings(true);
        }
        if (s.server_url) {
          api
            .checkServerHealth()
            .then((h) => {
              setServerHealth(h);
              api.listSpeakers().then(setSpeakers).catch(() => {});
            })
            .catch(() => setServerHealth(null));
        }
      } catch (err) {
        pushError(`load settings: ${err}`);
      }
      try {
        const m = await api.currentMeeting();
        if (m) {
          setMeeting(m);
          setRunning(true);
        }
      } catch (err) {
        pushError(`load current: ${err}`);
      }
      try {
        setHistory(await api.listMeetings());
      } catch (err) {
        pushError(`list meetings: ${err}`);
      }
    })();
  }, [pushError]);

  // Periodic lightweight health probe when Private Server is configured.
  useEffect(() => {
    if (!settings?.server_url) return;
    const probe = () => {
      api
        .checkServerHealth()
        .then(setServerHealth)
        .catch(() => setServerHealth(null));
    };
    const id = window.setInterval(probe, 30_000);
    return () => window.clearInterval(id);
  }, [settings?.server_url]);

  // Subscribe to backend events (notice: audio:level is NOT subscribed here —
  // AudioMeter owns it directly so VU ticks never re-render App!).
  useEffect(() => {
    const unlisteners: Promise<() => void>[] = [];
    unlisteners.push(
      on("meeting:started", (m) => {
        setMeeting(m);
        setRunning(true);
        setPaused(false);
        setPending(null);
        setStreamingChatId(null);
        setStreamingChatText("");
        setCost(null);
      }),
      on("meeting:stopped", (m) => {
        setMeeting(m);
        setRunning(false);
        setPaused(false);
        setPending(null);
        setDgStatus("disconnected");
        api.listMeetings().then(setHistory).catch(() => {});
      }),
      on("meeting:update", (m) => setMeeting(m)),
      on("segment:pending", (seg) => setPending(seg)),
      on("segment:upsert", (seg) => {
        setPending((cur) => (cur?.id === seg.id ? null : cur));
        setMeeting((prev) => {
          if (!prev) return prev;
          const idx = prev.segments.findIndex((s) => s.id === seg.id);
          const segments =
            idx >= 0
              ? prev.segments.map((s, i) => (i === idx ? seg : s))
              : [...prev.segments, seg];
          return { ...prev, segments };
        });
      }),
      on("segment:translated", ({ id, english, error }) => {
        if (error) pushError(error);
        setMeeting((prev) =>
          prev
            ? {
                ...prev,
                segments: prev.segments.map((s) =>
                  s.id === id ? { ...s, english } : s,
                ),
              }
            : prev,
        );
      }),
      on("segment:retract", ({ id }) => {
        setPending((cur) => (cur?.id === id ? null : cur));
        setMeeting((prev) =>
          prev
            ? { ...prev, segments: prev.segments.filter((s) => s.id !== id) }
            : prev,
        );
      }),
      on("summary:update", ({ summary, updated_at }) =>
        setMeeting((prev) =>
          prev ? { ...prev, summary, summary_updated_at: updated_at } : prev,
        ),
      ),
      on("chat:user", ({ stream_id, question }) => {
        setStreamingChatId(stream_id);
        setStreamingChatText("");
        setMeeting((prev) =>
          prev
            ? {
                ...prev,
                chat: [
                  ...prev.chat,
                  {
                    role: "user",
                    content: question,
                    at: new Date().toISOString(),
                  },
                ],
              }
            : prev,
        );
      }),
      on("chat:delta", ({ delta }) => {
        setStreamingChatText((prev) => prev + delta);
      }),
      on("chat:done", ({ answer }) => {
        setMeeting((prev) =>
          prev
            ? {
                ...prev,
                chat: [
                  ...prev.chat,
                  {
                    role: "assistant",
                    content: answer,
                    at: new Date().toISOString(),
                  },
                ],
              }
            : prev,
        );
        setStreamingChatId(null);
        setStreamingChatText("");
      }),
      on("chat:error", ({ error }) => {
        pushError(`chat: ${error}`);
        setStreamingChatId(null);
        setStreamingChatText("");
      }),
      on("server:ready", () => {
        setDgStatus("connected");
        api.checkServerHealth().then(setServerHealth).catch(() => {});
        refreshSpeakers();
      }),
      on("error", ({ message }) => pushError(message)),
      on("dg:status", ({ status }) => setDgStatus(status)),
      on("cost:update", (c) => setCost(c)),
      on("meeting:paused", ({ paused }) => setPaused(paused)),
    );

    return () => {
      unlisteners.forEach((p) => p.then((fn) => fn()).catch(() => {}));
    };
  }, [pushError, refreshSpeakers]);

  const start = useCallback(async () => {
    try {
      const m = await api.startMeeting();
      setMeeting(m);
      setRunning(true);
    } catch (err) {
      pushError(`start: ${err}`);
    }
  }, [pushError]);

  const stop = useCallback(async () => {
    try {
      await api.stopMeeting();
    } catch (err) {
      pushError(`stop: ${err}`);
    }
  }, [pushError]);

  const togglePause = useCallback(async () => {
    try {
      const next = !pausedRef.current;
      await api.setPaused(next);
      setPaused(next);
    } catch (err) {
      pushError(`pause: ${err}`);
    }
  }, [pushError]);

  const cycleOverlay = useCallback(async () => {
    const cur = settingsRef.current?.overlay_mode ?? "off";
    const next = cur === "off" ? "dual" : cur === "dual" ? "en" : "off";
    try {
      setSettings(await api.setOverlayMode(next));
    } catch (err) {
      pushError(`overlay: ${err}`);
    }
  }, [pushError]);

  // Global macOS keyboard shortcuts:
  //   ⌘⇧R: Start / Stop meeting
  //   ⌘⇧P: Pause / Resume
  //   ⌘⇧S: Cycle subtitles overlay
  //   ⌘F:  Search transcript
  //   ⌘,:  Open Settings
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!e.metaKey) return;
      const key = e.key.toLowerCase();
      if (key === ",") {
        e.preventDefault();
        setShowSettings((v) => !v);
      } else if (key === "f" && !e.shiftKey) {
        e.preventDefault();
        setTranscriptCollapsed(false);
        setSearchTrigger((n) => n + 1);
      } else if (e.shiftKey && key === "r") {
        e.preventDefault();
        if (runningRef.current) stop();
        else if (settingsRef.current?.ready_to_start) start();
      } else if (e.shiftKey && key === "p" && runningRef.current) {
        e.preventDefault();
        togglePause();
      } else if (e.shiftKey && key === "s") {
        e.preventDefault();
        cycleOverlay();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [start, stop, togglePause, cycleOverlay, setTranscriptCollapsed]);

  const ask = useCallback(
    async (q: string) => {
      try {
        await api.askQuestion(q, meetingRef.current?.id);
      } catch (err) {
        pushError(`ask: ${err}`);
      }
    },
    [pushError],
  );

  const renameMeeting = useCallback(
    async (title: string) => {
      try {
        await api.setMeetingTitle(title);
      } catch (err) {
        pushError(`rename: ${err}`);
      }
    },
    [pushError],
  );

  const regenerateSummary = useCallback(async () => {
    try {
      await api.regenerateSummary(meetingRef.current?.id);
    } catch (err) {
      pushError(`summary: ${err}`);
    }
  }, [pushError]);

  const openMeeting = useCallback(
    async (id: string) => {
      try {
        const m = await api.loadMeeting(id);
        setMeeting(m);
        setRunning(false);
        setPending(null);
        setShowHistory(false);
      } catch (err) {
        pushError(`load: ${err}`);
      }
    },
    [pushError],
  );

  const toggleTranslate = useCallback(
    async (enabled: boolean) => {
      try {
        setSettings(await api.setTranslateEnabled(enabled));
      } catch (err) {
        pushError(`translate toggle: ${err}`);
      }
    },
    [pushError],
  );

  const toggleAudioMode = useCallback(async () => {
    const cur = settingsRef.current?.audio_mode === "room" ? "room" : "call";
    const next = cur === "call" ? "room" : "call";
    try {
      setSettings(await api.setServerConfig({ audioMode: next }));
    } catch (err) {
      pushError(`audio mode: ${err}`);
    }
  }, [pushError]);

  const changeOverlayFont = useCallback(
    async (delta: number) => {
      const cur = settingsRef.current?.overlay_font_size ?? 24;
      const next = Math.max(12, Math.min(64, cur + delta));
      try {
        setSettings(await api.setOverlayFontSize(next));
      } catch (err) {
        pushError(`overlay font: ${err}`);
      }
    },
    [pushError],
  );

  const toggleOverlayLocked = useCallback(async () => {
    try {
      setSettings(
        await api.setOverlayLocked(
          !(settingsRef.current?.overlay_locked ?? true),
        ),
      );
    } catch (err) {
      pushError(`overlay lock: ${err}`);
    }
  }, [pushError]);

  const sourceLabel = langShort(settings?.source_language, "SRC");
  const targetLabel = langShort(settings?.target_language, "EN");

  return (
    <div className="app">
      <TopBar
        meeting={meeting}
        running={running}
        paused={paused}
        settings={settings}
        dgStatus={dgStatus}
        serverHealth={serverHealth}
        speakersCount={speakers.length}
        cost={cost ?? meeting?.cost ?? null}
        onStart={start}
        onStop={stop}
        onTogglePause={togglePause}
        onOpenSettings={() => setShowSettings(true)}
        onOpenSpeakers={() => setShowSpeakers(true)}
        onOpenHistory={() => setShowHistory(true)}
        onRenameMeeting={renameMeeting}
        onToggleTranslate={toggleTranslate}
        onToggleAudioMode={toggleAudioMode}
        onCycleOverlay={cycleOverlay}
        onChangeOverlayFontSize={changeOverlayFont}
        onToggleOverlayLocked={toggleOverlayLocked}
      />

      <ResizableMain
        panes={[
          {
            id: "transcript",
            title: "Transcript",
            collapsed: transcriptCollapsed,
            onToggle: () => setTranscriptCollapsed(!transcriptCollapsed),
            content: (
              <TranscriptPane
                segments={meeting?.segments ?? []}
                pending={pending}
                running={running}
                meetingId={meeting?.id}
                showEnglish={settings?.translate ?? true}
                sourceLabel={sourceLabel}
                targetLabel={targetLabel}
                knownSpeakers={speakers}
                searchTrigger={searchTrigger}
                onSpeakerAssigned={refreshSpeakers}
                onError={pushError}
                onCollapse={() => setTranscriptCollapsed(true)}
              />
            ),
          },
          {
            id: "summary",
            title: "Summary",
            collapsed: summaryCollapsed,
            onToggle: () => setSummaryCollapsed(!summaryCollapsed),
            content: (
              <SummaryPane
                summary={meeting?.summary ?? null}
                updatedAt={meeting?.summary_updated_at ?? null}
                onRegenerate={meeting ? regenerateSummary : undefined}
                onCollapse={() => setSummaryCollapsed(true)}
              />
            ),
          },
          {
            id: "chat",
            title: "Ask Meeting",
            collapsed: chatCollapsed,
            onToggle: () => setChatCollapsed(!chatCollapsed),
            content: (
              <ChatPane
                history={meeting?.chat ?? []}
                streamingId={streamingChatId}
                streamingText={streamingChatText}
                disabled={!meeting}
                onAsk={ask}
                onCollapse={() => setChatCollapsed(true)}
              />
            ),
          },
          {
            id: "notes",
            title: "Notes",
            collapsed: notesCollapsed,
            onToggle: () => setNotesCollapsed(!notesCollapsed),
            content: (
              <NotesPane
                meetingId={meeting?.id}
                notes={meeting?.notes ?? ""}
                disabled={!meeting}
                onError={pushError}
                onCollapse={() => setNotesCollapsed(true)}
              />
            ),
          },
        ]}
      />

      {errors.length > 0 && (
        <div className="errors">
          {errors.map((e, i) => (
            <div key={i} className="error">
              {e}
            </div>
          ))}
          <button onClick={() => setErrors([])}>Dismiss</button>
        </div>
      )}

      {showSettings && (
        <SettingsModal
          settings={settings}
          serverHealth={serverHealth}
          onSettingsChanged={(s) => {
            setSettings(s);
            if (s.server_url) refreshSpeakers();
          }}
          onServerHealthChanged={setServerHealth}
          onError={pushError}
          onClose={() => setShowSettings(false)}
        />
      )}

      {showSpeakers && (
        <SpeakersModal
          serverConfigured={!!settings?.server_url}
          meetingRunning={running}
          speakers={speakers}
          onSpeakersChanged={setSpeakers}
          onError={pushError}
          onClose={() => setShowSpeakers(false)}
        />
      )}

      {showHistory && (
        <HistoryDrawer
          rows={history}
          onOpen={openMeeting}
          onClose={() => setShowHistory(false)}
          onRefresh={async () => {
            try {
              setHistory(await api.listMeetings());
            } catch (err) {
              pushError(`history: ${err}`);
            }
          }}
          onDelete={async (id) => {
            try {
              await api.deleteMeeting(id);
              setHistory(await api.listMeetings());
            } catch (err) {
              pushError(`delete: ${err}`);
            }
          }}
          onRename={async (id, title) => {
            try {
              await api.renameMeeting(id, title);
              setHistory(await api.listMeetings());
            } catch (err) {
              pushError(`rename: ${err}`);
            }
          }}
          onMerge={async (source, target) => {
            try {
              await api.mergeMeetings(source, target);
              setHistory(await api.listMeetings());
              if (meeting) {
                if (meeting.id === source) {
                  setMeeting(null);
                } else if (meeting.id === target) {
                  try {
                    setMeeting(await api.loadMeeting(target));
                  } catch (err) {
                    pushError(`reload: ${err}`);
                  }
                }
              }
            } catch (err) {
              pushError(`merge: ${err}`);
            }
          }}
          onError={pushError}
        />
      )}
    </div>
  );
}

function CollapsedStrip({
  title,
  onExpand,
}: {
  title: string;
  onExpand: () => void;
}) {
  return (
    <button
      className="pane-collapsed"
      title={`Expand ${title}`}
      onClick={onExpand}
    >
      <span className="pane-collapsed-label">▶ {title}</span>
    </button>
  );
}

interface PaneSpec {
  id: "transcript" | "summary" | "chat" | "notes";
  title: string;
  content: React.ReactNode;
  collapsed: boolean;
  onToggle: () => void;
}

function ResizableMain({ panes }: { panes: PaneSpec[] }) {
  const [transcriptW, setTranscriptW] = usePersistedNumber("paneW.transcript", 640);
  const [summaryW, setSummaryW] = usePersistedNumber("paneW.summary", 360);
  const [chatW, setChatW] = usePersistedNumber("paneW.chat", 340);

  const widths: Record<PaneSpec["id"], number> = {
    transcript: transcriptW,
    summary: summaryW,
    chat: chatW,
    notes: 0,
  };
  const setWidth: Record<PaneSpec["id"], (n: number) => void> = {
    transcript: setTranscriptW,
    summary: setSummaryW,
    chat: setChatW,
    notes: () => {},
  };
  const refs = {
    transcript: useRef<HTMLDivElement>(null),
    summary: useRef<HTMLDivElement>(null),
    chat: useRef<HTMLDivElement>(null),
    notes: useRef<HTMLDivElement>(null),
  };

  const lastExpandedIdx = (() => {
    for (let i = panes.length - 1; i >= 0; i--) {
      if (!panes[i].collapsed) return i;
    }
    return -1;
  })();

  return (
    <div className="main">
      {panes.map((p, i) => {
        if (p.collapsed) {
          return (
            <CollapsedStrip key={p.id} title={p.title} onExpand={p.onToggle} />
          );
        }
        const isLast = i === lastExpandedIdx;
        const prev = i > 0 ? panes[i - 1] : null;
        const leftSplitter = prev && !prev.collapsed ? prev : null;
        return (
          <React.Fragment key={p.id}>
            {leftSplitter && (
              <Splitter
                onResize={(w) => setWidth[leftSplitter.id]?.(w)}
                leftPaneRef={refs[leftSplitter.id]}
              />
            )}
            <div
              ref={refs[p.id]}
              className="pane-wrap"
              style={
                isLast
                  ? { flex: "1 1 0" }
                  : { flex: `0 0 ${widths[p.id]}px` }
              }
            >
              {p.content}
            </div>
          </React.Fragment>
        );
      })}
    </div>
  );
}
