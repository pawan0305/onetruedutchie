import React, { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, on } from "./lib/tauri";
import { langShort } from "./lib/lang";
import type {
  ChatMessage,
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

const EMPTY_SEGMENTS: Segment[] = [];
const EMPTY_CHAT: ChatMessage[] = [];

const DEFAULT_WIDTHS = {
  transcript: 640,
  summary: 360,
  chat: 340,
} as const;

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

function sameHealth(a: ServerHealth | null, b: ServerHealth | null): boolean {
  if (a === b) return true;
  if (!a || !b) return false;
  return (
    a.ok === b.ok &&
    a.gpu_state === b.gpu_state &&
    a.stt_loaded === b.stt_loaded &&
    a.stt_loading === b.stt_loading &&
    a.stt_preset === b.stt_preset &&
    a.stt_model === b.stt_model &&
    a.llm_loaded === b.llm_loaded &&
    a.llm_model === b.llm_model &&
    a.speakers_count === b.speakers_count &&
    a.active_sessions === b.active_sessions &&
    (a.gpu?.vram_used_mib ?? 0) === (b.gpu?.vram_used_mib ?? 0) &&
    Math.abs((a.latency_ms ?? 0) - (b.latency_ms ?? 0)) < 12 &&
    (a.available_stt_models?.length ?? 0) === (b.available_stt_models?.length ?? 0)
  );
}

/** Tail-first search — upserts & translations almost always hit the newest segments. */
function findSegmentIndexFromEnd(segments: Segment[], id: string): number {
  for (let i = segments.length - 1; i >= 0; i--) {
    if (segments[i].id === id) return i;
  }
  return -1;
}

export function App() {
  const [settings, setSettings] = useState<SettingsView | null>(null);
  const [serverHealth, setServerHealth] = useState<ServerHealth | null>(null);
  const [speakers, setSpeakers] = useState<SpeakerProfile[]>([]);
  const [meeting, setMeeting] = useState<Meeting | null>(null);
  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [showSpeakers, setShowSpeakers] = useState(false);
  const [showHistory, setShowHistory] = useState(false);
  const [history, setHistory] = useState<MeetingSummaryRow[]>([]);
  const [errors, setErrors] = useState<string[]>([]);
  const [dgStatus, setDgStatus] = useState<DgStatus>("disconnected");
  const [serverState, setServerState] = useState<string>("idle");
  const [serverStatusDetail, setServerStatusDetail] = useState<string | null>(null);
  const [lastSttMs, setLastSttMs] = useState<number | null>(null);
  const [activeSttModel, setActiveSttModel] = useState<string>("");
  const [cost, setCost] = useState<MeetingCost | null>(null);
  const [paused, setPaused] = useState(false);
  const [searchTrigger, setSearchTrigger] = useState(0);
  const [summaryErrorTick, setSummaryErrorTick] = useState(0);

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
  const startingRef = useRef(false);
  startingRef.current = starting;
  const pausedRef = useRef(false);
  pausedRef.current = paused;
  const settingsRef = useRef<SettingsView | null>(null);
  settingsRef.current = settings;
  const lastSttMsUpdateRef = useRef<number>(0);

  const pushError = useCallback((msg: string) => {
    setErrors((prev) => [...prev.slice(-3), msg]);
  }, []);

  const updateServerHealth = useCallback((next: ServerHealth | null) => {
    setServerHealth((prev) => (sameHealth(prev, next) ? prev : next));
    if (next?.stt_preset || next?.stt_model) {
      setActiveSttModel(next.stt_preset || next.stt_model);
    }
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
        if (s.stt_model) setActiveSttModel(s.stt_model);
        if (!s.ready_to_start) {
          setShowSettings(true);
        }
        if (s.server_url) {
          api
            .checkServerHealth()
            .then((h) => {
              updateServerHealth(h);
              api.listSpeakers().then(setSpeakers).catch(() => {});
            })
            .catch(() => updateServerHealth(null));
        }
      } catch (err) {
        pushError(`load settings: ${err}`);
      }
      try {
        const [m, isP] = await Promise.all([api.currentMeeting(), api.isPaused()]);
        if (m) {
          setMeeting(m);
          setRunning(true);
          setPaused(!!isP);
          setServerState("ready");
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
  }, [pushError, updateServerHealth]);

  // Periodic lightweight health probe — paused while document is hidden.
  useEffect(() => {
    if (!settings?.server_url) return;
    const probe = () => {
      if (document.hidden) return;
      api
        .checkServerHealth()
        .then(updateServerHealth)
        .catch(() => updateServerHealth(null));
    };
    const id = window.setInterval(probe, 30_000);
    const onVis = () => {
      if (!document.hidden) probe();
    };
    document.addEventListener("visibilitychange", onVis);
    return () => {
      window.clearInterval(id);
      document.removeEventListener("visibilitychange", onVis);
    };
  }, [settings?.server_url, updateServerHealth]);

  // Subscribe to backend events.
  // High-frequency streams (`audio:level`, `segment:pending`, `chat:delta`) are
  // handled directly inside `AudioMeter`, `TranscriptPane`'s `LivePendingSection`,
  // and `ChatPane` so they cause ZERO root `App` re-renders.
  useEffect(() => {
    let cancelled = false;
    const unlisteners: (() => void)[] = [];
    const register = (p: Promise<() => void>) => {
      p.then((fn) => {
        if (cancelled) fn();
        else unlisteners.push(fn);
      }).catch(() => {});
    };

    register(
      on("meeting:started", (m) => {
        setMeeting(m);
        setRunning(true);
        setStarting(false);
        setPaused(false);
        setCost(null);
        setLastSttMs(null);
        if (settingsRef.current?.stt_provider === "server") {
          setServerState("waking");
          setServerStatusDetail(null);
        } else {
          setServerState("ready");
        }
      }),
    );

    register(
      on("meeting:stopped", (m) => {
        setMeeting(m);
        setRunning(false);
        setStarting(false);
        setPaused(false);
        setDgStatus("disconnected");
        setServerState("idle");
        setServerStatusDetail(null);
        setLastSttMs(null);
        api.listMeetings().then(setHistory).catch(() => {});
        if (settingsRef.current?.server_url) {
          api.checkServerHealth().then(updateServerHealth).catch(() => {});
        }
      }),
    );

    register(
      on("meeting:update", (m) => {
        setMeeting((prev) => (!prev || prev.id === m.id ? m : prev));
      }),
    );

    register(
      on("segment:upsert", (seg) => {
        if (typeof seg.stt_ms === "number" && seg.stt_ms > 0) {
          setLastSttMs(Math.round(seg.stt_ms));
        }
        setServerState((st) => (st === "waking" || st === "downloading" ? "ready" : st));
        setMeeting((prev) => {
          if (!prev) return prev;
          const idx = findSegmentIndexFromEnd(prev.segments, seg.id);
          if (idx >= 0) {
            const segments = prev.segments.slice();
            segments[idx] = seg;
            return { ...prev, segments };
          }
          return { ...prev, segments: [...prev.segments, seg] };
        });
      }),
    );

    register(
      on("segment:translated", ({ id, english, error }) => {
        if (error) pushError(error);
        setMeeting((prev) => {
          if (!prev) return prev;
          const idx = findSegmentIndexFromEnd(prev.segments, id);
          if (idx < 0) return prev;
          const cur = prev.segments[idx];
          const nextErr = !!error && !english;
          if (cur.english === english && !!cur.translation_error === nextErr) {
            return prev;
          }
          const segments = prev.segments.slice();
          segments[idx] = { ...cur, english, translation_error: nextErr };
          return { ...prev, segments };
        });
      }),
    );

    register(
      on("segment:retract", ({ id }) => {
        setMeeting((prev) => {
          if (!prev) return prev;
          const idx = findSegmentIndexFromEnd(prev.segments, id);
          if (idx < 0) return prev;
          const segments = prev.segments.slice();
          segments.splice(idx, 1);
          return { ...prev, segments };
        });
      }),
    );

    register(
      on("segment:speaker_updated", (p) => {
        const idSet = new Set(p.segment_ids);
        setMeeting((prev) => {
          if (!prev) return prev;
          let changed = false;
          const segments = prev.segments.map((s) => {
            const matched =
              idSet.size > 0
                ? idSet.has(s.id)
                : !!p.speaker_cluster_id &&
                  s.speaker_cluster_id === p.speaker_cluster_id;
            if (!matched) return s;
            changed = true;
            return {
              ...s,
              speaker: p.speaker,
              speaker_profile_id: p.speaker_profile_id ?? s.speaker_profile_id,
              speaker_cluster_id: p.speaker_cluster_id ?? s.speaker_cluster_id,
              speaker_color: p.speaker_color ?? s.speaker_color,
              speaker_confidence: p.speaker_confidence ?? s.speaker_confidence,
              is_self: p.is_self,
            };
          });
          return changed ? { ...prev, segments } : prev;
        });
      }),
    );

    register(
      on("summary:update", ({ summary, updated_at }) =>
        setMeeting((prev) =>
          prev ? { ...prev, summary, summary_updated_at: updated_at } : prev,
        ),
      ),
    );

    register(
      on("chat:user", ({ question }) => {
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
    );

    register(
      on("chat:done", ({ answer }) => {
        if (!answer || !answer.trim()) return;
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
      }),
    );

    register(
      on("chat:error", ({ error }) => {
        pushError(`chat: ${error}`);
      }),
    );

    register(
      on("server:ready", (payload) => {
        setDgStatus("connected");
        if (payload.stt_loaded !== false) {
          setServerState("ready");
          setServerStatusDetail(null);
        }
        if (payload.stt_preset || payload.stt_model) {
          setActiveSttModel(payload.stt_preset || payload.stt_model);
        }
        api.checkServerHealth().then(updateServerHealth).catch(() => {});
        refreshSpeakers();
      }),
    );

    register(
      on("server:status", (payload) => {
        setServerState((prev) => {
          // Don't prematurely clear waking/downloading on intermediate WS "connected" tick.
          if (
            payload.state === "connected" &&
            (prev === "waking" || prev === "downloading")
          ) {
            return prev;
          }
          return payload.state === prev ? prev : payload.state;
        });
        if (payload.detail !== undefined) {
          setServerStatusDetail(payload.detail ?? null);
        } else if (payload.state === "ready") {
          setServerStatusDetail(null);
        }
        if (payload.stt_preset || payload.stt_model) {
          const nextModel = payload.stt_preset || payload.stt_model || "";
          setActiveSttModel((prev) => (prev === nextModel ? prev : nextModel));
        }
        if (typeof payload.stt_ms === "number" && payload.stt_ms > 0) {
          const now = Date.now();
          if (now - lastSttMsUpdateRef.current >= 2000) {
            lastSttMsUpdateRef.current = now;
            const rounded = Math.round(payload.stt_ms);
            setLastSttMs((prev) =>
              prev !== null && Math.abs(prev - rounded) < 25 ? prev : rounded,
            );
          }
        }
        if (payload.state === "reconnecting") {
          setDgStatus("reconnecting");
        } else if (payload.state === "ready" || payload.state === "connected") {
          setDgStatus("connected");
        }
      }),
    );

    register(
      on("server:model", ({ preset, model }) => {
        setActiveSttModel(preset || model);
        setSettings((prev) => (prev ? { ...prev, stt_model: preset } : prev));
        if (settingsRef.current?.server_url) {
          api.checkServerHealth().then(updateServerHealth).catch(() => {});
        }
      }),
    );

    // Sync overlay toolbar changes (mode, font size, lock) back into main window state.
    register(
      on("overlay:mode", ({ mode }) => {
        setSettings((prev) =>
          prev && prev.overlay_mode !== mode ? { ...prev, overlay_mode: mode } : prev,
        );
      }),
    );

    register(
      on("overlay:settings", ({ font_size, locked }) => {
        setSettings((prev) => {
          if (!prev) return prev;
          const clamped = font_size
            ? Math.max(12, Math.min(64, font_size))
            : prev.overlay_font_size;
          const nextLocked = typeof locked === "boolean" ? locked : prev.overlay_locked;
          if (
            prev.overlay_font_size === clamped &&
            prev.overlay_locked === nextLocked
          ) {
            return prev;
          }
          return {
            ...prev,
            overlay_font_size: clamped,
            overlay_locked: nextLocked,
          };
        });
      }),
    );

    register(
      on("error", ({ message }) => {
        pushError(message);
        if (message.toLowerCase().includes("summary")) {
          setSummaryErrorTick((n) => n + 1);
        }
      }),
    );

    register(on("dg:status", ({ status }) => setDgStatus(status)));
    register(on("cost:update", (c) => setCost(c)));
    register(on("meeting:paused", ({ paused }) => setPaused(paused)));

    return () => {
      cancelled = true;
      unlisteners.forEach((fn) => fn());
    };
  }, [pushError, refreshSpeakers, updateServerHealth]);

  const start = useCallback(async () => {
    if (runningRef.current || startingRef.current) return;
    setStarting(true);
    if (settingsRef.current?.stt_provider === "server") {
      setServerState("waking");
      setServerStatusDetail(null);
    }
    try {
      const m = await api.startMeeting();
      setMeeting((prev) => (prev?.id === m.id ? prev : m));
      setRunning(true);
    } catch (err) {
      setServerState("idle");
      pushError(`start: ${err}`);
    } finally {
      setStarting(false);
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
        else if (settingsRef.current?.ready_to_start && !startingRef.current) start();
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
        throw err;
      }
    },
    [pushError],
  );

  const renameMeeting = useCallback(
    async (title: string) => {
      const cur = meetingRef.current;
      if (!cur) return;
      try {
        if (runningRef.current) {
          await api.setMeetingTitle(title);
        } else {
          await api.renameMeeting(cur.id, title);
          setMeeting((prev) => (prev && prev.id === cur.id ? { ...prev, title } : prev));
          api.listMeetings().then(setHistory).catch(() => {});
        }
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
      throw err;
    }
  }, [pushError]);

  const openMeeting = useCallback(
    async (id: string) => {
      if (runningRef.current) {
        pushError("Stop the active recording before opening a past meeting.");
        return;
      }
      try {
        const m = await api.loadMeeting(id);
        setMeeting(m);
        setRunning(false);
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

  // Stable modal/pane callbacks so React.memo holds across all child panes.
  const openSettings = useCallback(() => setShowSettings(true), []);
  const closeSettings = useCallback(() => setShowSettings(false), []);
  const openSpeakers = useCallback(() => setShowSpeakers(true), []);
  const closeSpeakers = useCallback(() => setShowSpeakers(false), []);
  const openHistory = useCallback(() => setShowHistory(true), []);
  const closeHistory = useCallback(() => setShowHistory(false), []);

  const collapseTranscript = useCallback(
    () => setTranscriptCollapsed(true),
    [setTranscriptCollapsed],
  );
  const expandTranscript = useCallback(
    () => setTranscriptCollapsed(false),
    [setTranscriptCollapsed],
  );
  const collapseSummary = useCallback(
    () => setSummaryCollapsed(true),
    [setSummaryCollapsed],
  );
  const expandSummary = useCallback(
    () => setSummaryCollapsed(false),
    [setSummaryCollapsed],
  );
  const collapseChat = useCallback(
    () => setChatCollapsed(true),
    [setChatCollapsed],
  );
  const expandChat = useCallback(
    () => setChatCollapsed(false),
    [setChatCollapsed],
  );
  const collapseNotes = useCallback(
    () => setNotesCollapsed(true),
    [setNotesCollapsed],
  );
  const expandNotes = useCallback(
    () => setNotesCollapsed(false),
    [setNotesCollapsed],
  );

  const handleSettingsChanged = useCallback(
    (s: SettingsView) => {
      setSettings(s);
      if (s.stt_model) setActiveSttModel(s.stt_model);
      if (s.server_url) refreshSpeakers();
    },
    [refreshSpeakers],
  );

  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await api.listMeetings());
    } catch (err) {
      pushError(`history: ${err}`);
    }
  }, [pushError]);

  const deleteHistoryMeeting = useCallback(
    async (id: string) => {
      try {
        await api.deleteMeeting(id);
        setHistory(await api.listMeetings());
        setMeeting((prev) => (prev?.id === id ? null : prev));
      } catch (err) {
        pushError(`delete: ${err}`);
      }
    },
    [pushError],
  );

  const renameHistoryMeeting = useCallback(
    async (id: string, title: string) => {
      try {
        await api.renameMeeting(id, title);
        setHistory(await api.listMeetings());
        setMeeting((prev) => (prev?.id === id ? { ...prev, title } : prev));
      } catch (err) {
        pushError(`rename: ${err}`);
      }
    },
    [pushError],
  );

  const mergeHistoryMeetings = useCallback(
    async (source: string, target: string) => {
      try {
        await api.mergeMeetings(source, target);
        setHistory(await api.listMeetings());
        const cur = meetingRef.current;
        if (cur) {
          if (cur.id === source) {
            setMeeting(null);
          } else if (cur.id === target) {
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
    },
    [pushError],
  );

  const sourceLabel = langShort(settings?.source_language, "SRC");
  const targetLabel = langShort(settings?.target_language, "EN");
  const resolvedModel =
    activeSttModel ||
    settings?.stt_model ||
    serverHealth?.stt_preset ||
    serverHealth?.stt_model ||
    "";
  const hasMeeting = meeting !== null;
  const hasTranscriptText = useMemo(
    () => (meeting?.segments ?? EMPTY_SEGMENTS).some((s) => s.is_final && s.dutch.trim().length > 0),
    [meeting?.segments],
  );

  const panes = useMemo<PaneSpec[]>(
    () => [
      {
        id: "transcript",
        title: "Transcript",
        collapsed: transcriptCollapsed,
        onExpand: expandTranscript,
        content: (
          <TranscriptPane
            segments={meeting?.segments ?? EMPTY_SEGMENTS}
            running={running}
            meetingId={meeting?.id}
            showEnglish={settings?.translate ?? true}
            sourceLabel={sourceLabel}
            targetLabel={targetLabel}
            knownSpeakers={speakers}
            searchTrigger={searchTrigger}
            serverState={serverState}
            serverStatusDetail={serverStatusDetail}
            activeModel={resolvedModel}
            onSpeakerAssigned={refreshSpeakers}
            onError={pushError}
            onCollapse={collapseTranscript}
          />
        ),
      },
      {
        id: "summary",
        title: "Summary",
        collapsed: summaryCollapsed,
        onExpand: expandSummary,
        content: (
          <SummaryPane
            meetingId={meeting?.id}
            summary={meeting?.summary ?? null}
            updatedAt={meeting?.summary_updated_at ?? null}
            hasTranscript={hasTranscriptText}
            errorTick={summaryErrorTick}
            onRegenerate={hasMeeting ? regenerateSummary : undefined}
            onCollapse={collapseSummary}
          />
        ),
      },
      {
        id: "chat",
        title: "Ask Meeting",
        collapsed: chatCollapsed,
        onExpand: expandChat,
        content: (
          <ChatPane
            meetingId={meeting?.id}
            history={meeting?.chat ?? EMPTY_CHAT}
            disabled={!hasMeeting}
            onAsk={ask}
            onCollapse={collapseChat}
          />
        ),
      },
      {
        id: "notes",
        title: "Notes",
        collapsed: notesCollapsed,
        onExpand: expandNotes,
        content: (
          <NotesPane
            meetingId={meeting?.id}
            notes={meeting?.notes ?? ""}
            disabled={!hasMeeting}
            onError={pushError}
            onCollapse={collapseNotes}
          />
        ),
      },
    ],
    [
      transcriptCollapsed,
      expandTranscript,
      collapseTranscript,
      summaryCollapsed,
      expandSummary,
      collapseSummary,
      chatCollapsed,
      expandChat,
      collapseChat,
      notesCollapsed,
      expandNotes,
      collapseNotes,
      meeting?.id,
      meeting?.segments,
      meeting?.summary,
      meeting?.summary_updated_at,
      meeting?.chat,
      meeting?.notes,
      hasMeeting,
      hasTranscriptText,
      summaryErrorTick,
      running,
      settings?.translate,
      sourceLabel,
      targetLabel,
      speakers,
      searchTrigger,
      serverState,
      serverStatusDetail,
      resolvedModel,
      refreshSpeakers,
      pushError,
      regenerateSummary,
      ask,
    ],
  );

  return (
    <div className="app">
      <TopBar
        meetingId={meeting?.id ?? null}
        meetingTitle={meeting?.title ?? null}
        meetingStartedAt={meeting?.started_at ?? null}
        running={running}
        starting={starting}
        paused={paused}
        settings={settings}
        dgStatus={dgStatus}
        serverState={serverState}
        activeModel={resolvedModel}
        lastSttMs={lastSttMs}
        serverHealth={serverHealth}
        speakersCount={speakers.length}
        cost={cost ?? meeting?.cost ?? null}
        onStart={start}
        onStop={stop}
        onTogglePause={togglePause}
        onOpenSettings={openSettings}
        onOpenSpeakers={openSpeakers}
        onOpenHistory={openHistory}
        onRenameMeeting={renameMeeting}
        onToggleTranslate={toggleTranslate}
        onToggleAudioMode={toggleAudioMode}
        onCycleOverlay={cycleOverlay}
        onChangeOverlayFontSize={changeOverlayFont}
        onToggleOverlayLocked={toggleOverlayLocked}
      />

      <ResizableMain panes={panes} />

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
          meetingRunning={running}
          onSettingsChanged={handleSettingsChanged}
          onServerHealthChanged={updateServerHealth}
          onError={pushError}
          onClose={closeSettings}
        />
      )}

      {showSpeakers && (
        <SpeakersModal
          serverConfigured={!!settings?.server_url}
          meetingRunning={running}
          speakers={speakers}
          onSpeakersChanged={setSpeakers}
          onError={pushError}
          onClose={closeSpeakers}
        />
      )}

      {showHistory && (
        <HistoryDrawer
          rows={history}
          meetingRunning={running}
          onOpen={openMeeting}
          onClose={closeHistory}
          onRefresh={refreshHistory}
          onDelete={deleteHistoryMeeting}
          onRename={renameHistoryMeeting}
          onMerge={mergeHistoryMeetings}
          onError={pushError}
        />
      )}
    </div>
  );
}

const CollapsedStrip = memo(function CollapsedStrip({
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
});

interface PaneSpec {
  id: "transcript" | "summary" | "chat" | "notes";
  title: string;
  content: React.ReactNode;
  collapsed: boolean;
  onExpand: () => void;
}

const ResizableMain = memo(function ResizableMain({ panes }: { panes: PaneSpec[] }) {
  const [transcriptW, setTranscriptW] = usePersistedNumber(
    "paneW.transcript",
    DEFAULT_WIDTHS.transcript,
  );
  const [summaryW, setSummaryW] = usePersistedNumber(
    "paneW.summary",
    DEFAULT_WIDTHS.summary,
  );
  const [chatW, setChatW] = usePersistedNumber("paneW.chat", DEFAULT_WIDTHS.chat);

  const resetTranscriptW = useCallback(
    () => setTranscriptW(DEFAULT_WIDTHS.transcript),
    [setTranscriptW],
  );
  const resetSummaryW = useCallback(
    () => setSummaryW(DEFAULT_WIDTHS.summary),
    [setSummaryW],
  );
  const resetChatW = useCallback(() => setChatW(DEFAULT_WIDTHS.chat), [setChatW]);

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
    notes: useCallback(() => {}, []),
  };
  const resetWidth: Record<PaneSpec["id"], (() => void) | undefined> = {
    transcript: resetTranscriptW,
    summary: resetSummaryW,
    chat: resetChatW,
    notes: undefined,
  };

  const transcriptRef = useRef<HTMLDivElement>(null);
  const summaryRef = useRef<HTMLDivElement>(null);
  const chatRef = useRef<HTMLDivElement>(null);
  const notesRef = useRef<HTMLDivElement>(null);
  const refs = {
    transcript: transcriptRef,
    summary: summaryRef,
    chat: chatRef,
    notes: notesRef,
  };

  let lastExpandedIdx = -1;
  for (let i = panes.length - 1; i >= 0; i--) {
    if (!panes[i].collapsed) {
      lastExpandedIdx = i;
      break;
    }
  }

  return (
    <div className="main">
      {panes.map((p, i) => {
        if (p.collapsed) {
          return (
            <CollapsedStrip key={p.id} title={p.title} onExpand={p.onExpand} />
          );
        }
        const isLast = i === lastExpandedIdx;
        const prev = i > 0 ? panes[i - 1] : null;
        const leftSplitter = prev && !prev.collapsed ? prev : null;
        return (
          <React.Fragment key={p.id}>
            {leftSplitter && (
              <Splitter
                onResize={setWidth[leftSplitter.id]}
                onReset={resetWidth[leftSplitter.id]}
                leftPaneRef={refs[leftSplitter.id]}
              />
            )}
            <div
              ref={refs[p.id]}
              className="pane-wrap"
              style={
                isLast ? { flex: "1 1 0" } : { flex: `0 0 ${widths[p.id]}px` }
              }
            >
              {p.content}
            </div>
          </React.Fragment>
        );
      })}
    </div>
  );
});
