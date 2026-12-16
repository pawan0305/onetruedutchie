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
  SummaryTemplateId,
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

const TEMPLATE_LABELS: Record<string, string> = {
  executive: "Executive Brief",
  actions: "Action Items",
  one_on_one: "1:1 Check-in",
  technical: "Technical Notes",
  followup_email: "Follow-Up Email",
};

function formatClock(iso: string): string {
  const d = new Date(iso);
  if (!Number.isFinite(d.getTime())) return "--:--:--";
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}:${String(d.getSeconds()).padStart(2, "0")}`;
}

function buildMeetingMarkdown(m: Meeting): string {
  const lines: string[] = [];
  lines.push(`# ${m.title}`);
  lines.push("");
  lines.push(`- **Date:** ${new Date(m.started_at).toLocaleString()}`);

  const seenSpeakers = new Set<string>();
  const speakers: string[] = [];
  for (const s of m.segments) {
    if (s.is_final && s.speaker && !seenSpeakers.has(s.speaker)) {
      seenSpeakers.add(s.speaker);
      speakers.push(s.speaker);
    }
  }
  if (speakers.length > 0) {
    lines.push(`- **Speakers:** ${speakers.join(", ")}`);
  }
  if (m.tags && m.tags.length > 0) {
    lines.push(`- **Tags:** ${m.tags.map((t) => `#${t}`).join(" ")}`);
  }

  if (m.summary && m.summary.trim()) {
    const tpl = m.summary_template ? TEMPLATE_LABELS[m.summary_template] : null;
    lines.push("");
    lines.push(tpl ? `## Summary (${tpl})` : "## Summary");
    lines.push("");
    lines.push(m.summary.trim());
  }

  if (m.notes && m.notes.trim()) {
    lines.push("");
    lines.push("## Notes");
    lines.push("");
    lines.push(m.notes.trim());
  }

  const bookmarked = m.segments.filter((s) => s.is_final && s.bookmarked);
  if (bookmarked.length > 0) {
    lines.push("");
    lines.push("## ★ Bookmarked Moments");
    lines.push("");
    for (const s of bookmarked) {
      const who = s.speaker || (s.is_self ? "You" : "Speaker");
      const src = s.dutch.trim();
      const tr = s.english?.trim();
      const hasDistinctTr =
        !!tr && tr.toLowerCase() !== src.toLowerCase();
      lines.push(
        hasDistinctTr
          ? `- **[${formatClock(s.started_at)}] ${who}:** ${tr} *(original: ${src})*`
          : `- **[${formatClock(s.started_at)}] ${who}:** ${src}`,
      );
    }
  }

  return `${lines.join("\n")}\n`;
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
  const [micMuted, setMicMuted] = useState(false);
  const [searchTrigger, setSearchTrigger] = useState(0);
  const [summaryErrorTick, setSummaryErrorTick] = useState(0);
  const [autoTitling, setAutoTitling] = useState(false);
  const [appToast, setAppToast] = useState<string | null>(null);
  const [silenceAlert, setSilenceAlert] = useState<{ silentSecs: number } | null>(null);
  const [callAlert, setCallAlert] = useState<{ appHint: string } | null>(null);
  const [highlightSegment, setHighlightSegment] = useState<{
    id: string;
    tick: number;
  } | null>(null);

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
  const micMutedRef = useRef(false);
  micMutedRef.current = micMuted;
  const settingsRef = useRef<SettingsView | null>(null);
  settingsRef.current = settings;
  const lastSttMsUpdateRef = useRef<number>(0);
  const appToastTimerRef = useRef<number | null>(null);

  const pushError = useCallback((msg: string) => {
    setErrors((prev) => [...prev.slice(-3), msg]);
  }, []);

  const showAppToast = useCallback((msg: string) => {
    setAppToast(msg);
    if (appToastTimerRef.current) window.clearTimeout(appToastTimerRef.current);
    appToastTimerRef.current = window.setTimeout(() => {
      appToastTimerRef.current = null;
      setAppToast((cur) => (cur === msg ? null : cur));
    }, 2600);
  }, []);

  useEffect(() => {
    return () => {
      if (appToastTimerRef.current) window.clearTimeout(appToastTimerRef.current);
    };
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
        const [m, isP, isMuted] = await Promise.all([
          api.currentMeeting(),
          api.isPaused(),
          api.isMicMuted(),
        ]);
        setMicMuted(!!isMuted);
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
        setSilenceAlert(null);
        setCallAlert(null);
        setHighlightSegment(null);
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
        setSilenceAlert(null);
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
        setMeeting((prev) => {
          if (!prev) return m;
          if (prev.id !== m.id) return prev;
          if (runningRef.current && m.segments.length < prev.segments.length) {
            const incomingIds = new Set(m.segments.map((s) => s.id));
            const missing = prev.segments.filter((s) => !incomingIds.has(s.id));
            if (missing.length > 0) {
              return { ...m, segments: [...m.segments, ...missing] };
            }
          }
          return m;
        });
        if (!runningRef.current) {
          api.listMeetings().then(setHistory).catch(() => {});
        }
      }),
    );

    register(
      on("segment:upsert", (seg) => {
        setSilenceAlert(null);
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
      on("segment:updated", ({ meeting_id, segment }) => {
        setMeeting((prev) => {
          if (!prev || prev.id !== meeting_id) return prev;
          const idx = findSegmentIndexFromEnd(prev.segments, segment.id);
          if (idx < 0) return prev;
          const segments = prev.segments.slice();
          segments[idx] = segment;
          return { ...prev, segments };
        });
      }),
    );

    register(
      on("summary:update", ({ meeting_id, summary, updated_at, template }) =>
        setMeeting((prev) => {
          if (!prev || (meeting_id && prev.id !== meeting_id)) return prev;
          return {
            ...prev,
            summary,
            summary_updated_at: updated_at,
            ...(template !== undefined ? { summary_template: template } : {}),
          };
        }),
      ),
    );

    register(
      on("meeting:silence_alert", ({ silent_secs }) => {
        if (runningRef.current && !pausedRef.current) {
          setSilenceAlert({ silentSecs: silent_secs });
        }
      }),
    );

    register(
      on("call:detected", ({ app_hint }) => {
        if (!runningRef.current && !startingRef.current) {
          setCallAlert({ appHint: app_hint || "" });
        }
      }),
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
        } else if (payload.state === "sleeping" && settingsRef.current?.server_url) {
          api.checkServerHealth().then(updateServerHealth).catch(() => {});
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
    register(
      on("meeting:paused", ({ paused: isPaused }) => {
        setPaused(isPaused);
        if (isPaused) setSilenceAlert(null);
      }),
    );
    register(
      on("meeting:mic_muted", ({ muted }) => {
        setMicMuted(!!muted);
      }),
    );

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

  const toggleMicMute = useCallback(async () => {
    try {
      const next = !micMutedRef.current;
      await api.setMicMuted(next);
      setMicMuted(next);
      showAppToast(
        next
          ? settingsRef.current?.audio_mode === "room"
            ? "🔇 Microphone muted"
            : "🔇 Your mic is muted — call audio stays recorded"
          : "🎙 Microphone unmuted",
      );
    } catch (err) {
      pushError(`mic mute: ${err}`);
    }
  }, [pushError, showAppToast]);

  const cycleOverlay = useCallback(async () => {
    const cur = settingsRef.current?.overlay_mode ?? "off";
    const next = cur === "off" ? "dual" : cur === "dual" ? "en" : "off";
    try {
      setSettings(await api.setOverlayMode(next));
    } catch (err) {
      pushError(`overlay: ${err}`);
    }
  }, [pushError]);

  const toggleBookmark = useCallback(
    async (segmentId: string, showFeedback = false) => {
      const cur = meetingRef.current;
      if (!cur) return;
      const targetMeetingId = cur.id;
      let optimisticNext = true;
      setMeeting((prev) => {
        if (!prev || prev.id !== targetMeetingId) return prev;
        const idx = findSegmentIndexFromEnd(prev.segments, segmentId);
        if (idx < 0) return prev;
        const seg = prev.segments[idx];
        optimisticNext = !seg.bookmarked;
        const segments = prev.segments.slice();
        segments[idx] = { ...seg, bookmarked: optimisticNext };
        return { ...prev, segments };
      });
      try {
        const bookmarked = await api.toggleSegmentBookmark(targetMeetingId, segmentId);
        setMeeting((prev) => {
          if (!prev || prev.id !== targetMeetingId) return prev;
          const idx = findSegmentIndexFromEnd(prev.segments, segmentId);
          if (idx < 0 || !!prev.segments[idx].bookmarked === bookmarked) return prev;
          const segments = prev.segments.slice();
          segments[idx] = { ...prev.segments[idx], bookmarked };
          return { ...prev, segments };
        });
        if (showFeedback) {
          showAppToast(bookmarked ? "★ Bookmarked" : "☆ Bookmark removed");
        }
      } catch (err) {
        setMeeting((prev) => {
          if (!prev || prev.id !== targetMeetingId) return prev;
          const idx = findSegmentIndexFromEnd(prev.segments, segmentId);
          if (idx < 0) return prev;
          const segments = prev.segments.slice();
          segments[idx] = { ...prev.segments[idx], bookmarked: !optimisticNext };
          return { ...prev, segments };
        });
        pushError(`bookmark: ${err}`);
      }
    },
    [pushError, showAppToast],
  );

  // Global macOS keyboard shortcuts:
  //   ⌘⇧R: Start / Stop meeting
  //   ⌘⇧P: Pause / Resume
  //   ⌘⇧M: Mute / Unmute your mic (call audio stays recorded)
  //   ⌘⇧S: Cycle subtitles overlay
  //   ⌘B:  Bookmark latest finalized segment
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
      } else if (key === "b" && !e.shiftKey && !e.altKey) {
        const cur = meetingRef.current;
        if (!cur) return;
        let latestFinal: Segment | null = null;
        for (let i = cur.segments.length - 1; i >= 0; i--) {
          if (cur.segments[i].is_final) {
            latestFinal = cur.segments[i];
            break;
          }
        }
        if (latestFinal) {
          e.preventDefault();
          toggleBookmark(latestFinal.id, true);
        }
      } else if (e.shiftKey && key === "r") {
        e.preventDefault();
        if (runningRef.current) stop();
        else if (settingsRef.current?.ready_to_start && !startingRef.current) start();
      } else if (e.shiftKey && key === "p" && runningRef.current) {
        e.preventDefault();
        togglePause();
      } else if (e.shiftKey && key === "m") {
        e.preventDefault();
        toggleMicMute();
      } else if (e.shiftKey && key === "s") {
        e.preventDefault();
        cycleOverlay();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [start, stop, togglePause, toggleMicMute, cycleOverlay, toggleBookmark, setTranscriptCollapsed]);

  // Listen for optional tray:action events from macOS menu bar tray.
  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | null = null;
    on("tray:action", ({ action }) => {
      if (cancelled) return;
      if (action === "start") {
        if (!runningRef.current && !startingRef.current && settingsRef.current?.ready_to_start) {
          start();
        }
      } else if (action === "stop") {
        if (runningRef.current) stop();
      } else if (action === "toggle_pause") {
        if (runningRef.current) togglePause();
      } else if (action === "toggle_overlay") {
        cycleOverlay();
      }
    })
      .then((fn) => {
        if (cancelled) fn();
        else unlisten = fn;
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, [start, stop, togglePause, cycleOverlay]);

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
          setMeeting((prev) =>
            prev && prev.id === cur.id ? { ...prev, title, title_edited: true } : prev,
          );
        } else {
          await api.renameMeeting(cur.id, title);
          setMeeting((prev) =>
            prev && prev.id === cur.id ? { ...prev, title, title_edited: true } : prev,
          );
          api.listMeetings().then(setHistory).catch(() => {});
        }
      } catch (err) {
        pushError(`rename: ${err}`);
      }
    },
    [pushError],
  );

  const autoTitleMeeting = useCallback(async () => {
    const cur = meetingRef.current;
    if (!cur) return;
    setAutoTitling(true);
    try {
      const res = await api.autoTitleMeeting(cur.id);
      setMeeting((prev) =>
        prev && prev.id === res.id
          ? { ...prev, title: res.title, tags: res.tags }
          : prev,
      );
      api.listMeetings().then(setHistory).catch(() => {});
      showAppToast(`✨ Title updated: ${res.title}`);
    } catch (err) {
      pushError(`auto-title: ${err}`);
    } finally {
      setAutoTitling(false);
    }
  }, [pushError, showAppToast]);

  const summarizeMeeting = useCallback(
    async (template: SummaryTemplateId) => {
      const targetId = meetingRef.current?.id;
      try {
        const res = await api.summarize(targetId, template);
        setMeeting((prev) =>
          prev && (!targetId || prev.id === targetId)
            ? {
                ...prev,
                summary: res.summary,
                summary_updated_at: res.updated_at,
                summary_template: res.template,
              }
            : prev,
        );
      } catch (err) {
        pushError(`summary: ${err}`);
        throw err;
      }
    },
    [pushError],
  );

  const updateSummaryText = useCallback(
    async (nextMarkdown: string) => {
      const targetId = meetingRef.current?.id;
      if (!targetId) return;
      setMeeting((prev) =>
        prev && prev.id === targetId ? { ...prev, summary: nextMarkdown } : prev,
      );
      try {
        await api.updateSummaryText(targetId, nextMarkdown);
      } catch (err) {
        pushError(`save summary: ${err}`);
      }
    },
    [pushError],
  );

  const copyMeetingMarkdown = useCallback(async (): Promise<boolean> => {
    const cur = meetingRef.current;
    if (!cur) return false;
    try {
      await navigator.clipboard.writeText(buildMeetingMarkdown(cur));
      return true;
    } catch {
      return false;
    }
  }, []);

  const handleSegmentEdited = useCallback(
    (updated: Segment, addedKeyword?: string) => {
      setMeeting((prev) => {
        if (!prev) return prev;
        const idx = findSegmentIndexFromEnd(prev.segments, updated.id);
        if (idx < 0) return prev;
        const segments = prev.segments.slice();
        segments[idx] = updated;
        return { ...prev, segments };
      });
      if (addedKeyword) {
        api.getSettings().then(setSettings).catch(() => {});
      }
    },
    [],
  );

  const reidentifySpeakers = useCallback(async (): Promise<number> => {
    const cur = meetingRef.current;
    if (!cur) return 0;
    const prevMap = new Map<string, { speaker?: string | null; profile?: string | null }>();
    for (const s of cur.segments) {
      prevMap.set(s.id, { speaker: s.speaker, profile: s.speaker_profile_id });
    }
    const updated = await api.reidentifyMeetingSpeakers(cur.id);
    let updatedCount = 0;
    for (const s of updated.segments) {
      const prev = prevMap.get(s.id);
      if (prev && (prev.speaker !== s.speaker || prev.profile !== s.speaker_profile_id)) {
        updatedCount += 1;
      }
    }
    setMeeting((prev) => (prev && prev.id === updated.id ? updated : prev));
    refreshSpeakers();
    api.listMeetings().then(setHistory).catch(() => {});
    return updatedCount;
  }, [refreshSpeakers]);

  const stopAndSummarize = useCallback(async () => {
    setSilenceAlert(null);
    try {
      const stopped = await api.stopMeeting();
      const finalCount = (stopped?.segments ?? []).filter(
        (s) => s.is_final && s.dutch.trim().length > 0,
      ).length;
      if (
        stopped?.id &&
        finalCount > 0 &&
        (!settingsRef.current?.auto_summarize || finalCount < 4)
      ) {
        const res = await api.summarize(
          stopped.id,
          (stopped.summary_template as SummaryTemplateId) || "executive",
        );
        setMeeting((prev) =>
          prev && prev.id === stopped.id
            ? {
                ...prev,
                summary: res.summary,
                summary_updated_at: res.updated_at,
                summary_template: res.template,
              }
            : prev,
        );
      }
    } catch (err) {
      pushError(`stop & summarize: ${err}`);
    }
  }, [pushError]);

  const dismissCallBanner = useCallback(async () => {
    setCallAlert(null);
    try {
      await api.dismissCallAlert();
    } catch {
      /* noop */
    }
  }, []);

  const openMeeting = useCallback(
    async (id: string, focusSegmentId?: string | null) => {
      if (meetingRef.current?.id === id) {
        setShowHistory(false);
        if (focusSegmentId) {
          setTranscriptCollapsed(false);
          setHighlightSegment({ id: focusSegmentId, tick: Date.now() });
        }
        return;
      }
      if (runningRef.current) {
        pushError("Stop the active recording before opening a past meeting.");
        return;
      }
      try {
        const m = await api.loadMeeting(id);
        setMeeting(m);
        setRunning(false);
        setShowHistory(false);
        if (focusSegmentId) {
          setTranscriptCollapsed(false);
          setHighlightSegment({ id: focusSegmentId, tick: Date.now() });
        } else {
          setHighlightSegment(null);
        }
      } catch (err) {
        pushError(`load: ${err}`);
      }
    },
    [pushError, setTranscriptCollapsed],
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
  const serverConfigured = !!settings?.server_url;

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
            serverConfigured={serverConfigured}
            searchTrigger={searchTrigger}
            highlightSegmentId={highlightSegment?.id ?? null}
            highlightTick={highlightSegment?.tick ?? 0}
            serverState={serverState}
            serverStatusDetail={serverStatusDetail}
            activeModel={resolvedModel}
            onSpeakerAssigned={refreshSpeakers}
            onToggleBookmark={toggleBookmark}
            onSegmentEdited={handleSegmentEdited}
            onReidentifySpeakers={reidentifySpeakers}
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
            summaryTemplate={meeting?.summary_template ?? null}
            updatedAt={meeting?.summary_updated_at ?? null}
            titleEdited={meeting?.title_edited ?? false}
            hasTranscript={hasTranscriptText}
            autoTitling={autoTitling}
            errorTick={summaryErrorTick}
            onSummarize={hasMeeting ? summarizeMeeting : undefined}
            onSummaryTextChange={hasMeeting ? updateSummaryText : undefined}
            onCopyMarkdown={hasMeeting ? copyMeetingMarkdown : undefined}
            onAutoTitle={hasMeeting ? autoTitleMeeting : undefined}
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
      meeting?.summary_template,
      meeting?.summary_updated_at,
      meeting?.title_edited,
      meeting?.chat,
      meeting?.notes,
      hasMeeting,
      hasTranscriptText,
      autoTitling,
      summaryErrorTick,
      running,
      settings?.translate,
      serverConfigured,
      sourceLabel,
      targetLabel,
      speakers,
      searchTrigger,
      highlightSegment,
      serverState,
      serverStatusDetail,
      resolvedModel,
      refreshSpeakers,
      toggleBookmark,
      handleSegmentEdited,
      reidentifySpeakers,
      pushError,
      summarizeMeeting,
      updateSummaryText,
      copyMeetingMarkdown,
      autoTitleMeeting,
      ask,
    ],
  );

  const hasCurrentMeetingMicSegments = showSpeakers
    ? (meeting?.segments ?? EMPTY_SEGMENTS).some(
        (s) =>
          s.is_final &&
          (s.channel === "mic" || (!!s.is_self && !!s.speaker_cluster_id)),
      )
    : false;

  return (
    <div className="app">
      <TopBar
        meetingId={meeting?.id ?? null}
        meetingTitle={meeting?.title ?? null}
        meetingStartedAt={meeting?.started_at ?? null}
        hasTranscript={hasTranscriptText}
        autoTitling={autoTitling}
        running={running}
        starting={starting}
        paused={paused}
        micMuted={micMuted}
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
        onToggleMicMute={toggleMicMute}
        onOpenSettings={openSettings}
        onOpenSpeakers={openSpeakers}
        onOpenHistory={openHistory}
        onRenameMeeting={renameMeeting}
        onAutoTitle={autoTitleMeeting}
        onToggleTranslate={toggleTranslate}
        onToggleAudioMode={toggleAudioMode}
        onCycleOverlay={cycleOverlay}
        onChangeOverlayFontSize={changeOverlayFont}
        onToggleOverlayLocked={toggleOverlayLocked}
      />

      {silenceAlert && running && !paused && (
        <div className="smart-banner silence" role="status">
          <div className="smart-banner-msg">
            <span className="smart-banner-icon">🔕</span>
            <span>
              No speech detected for{" "}
              <strong>{Math.max(1, Math.round(silenceAlert.silentSecs / 60))} min</strong> — Still in a meeting?
            </span>
          </div>
          <div className="smart-banner-actions">
            <button onClick={() => setSilenceAlert(null)}>Keep Recording</button>
            <button
              onClick={() => {
                setSilenceAlert(null);
                togglePause();
              }}
            >
              ⏸ Pause
            </button>
            <button className="primary" onClick={stopAndSummarize}>
              ◼ Stop &amp; Summarize
            </button>
          </div>
        </div>
      )}

      {callAlert && !running && (
        <div className="smart-banner call" role="status">
          <div className="smart-banner-msg">
            <span className="smart-banner-icon">📞</span>
            <span>
              {callAlert.appHint
                ? `Active call detected (${callAlert.appHint}) — Start recording?`
                : "Active microphone/call detected — Start recording?"}
            </span>
          </div>
          <div className="smart-banner-actions">
            <button
              className="primary"
              disabled={!settings?.ready_to_start || starting}
              onClick={() => {
                setCallAlert(null);
                start();
              }}
            >
              ● Start Recording
            </button>
            <button onClick={dismissCallBanner}>Dismiss</button>
          </div>
        </div>
      )}

      <ResizableMain panes={panes} />

      {appToast && <div className="app-toast">{appToast}</div>}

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
          serverConfigured={serverConfigured}
          meetingRunning={running}
          currentMeetingId={meeting?.id ?? null}
          hasCurrentMeetingMicSegments={hasCurrentMeetingMicSegments}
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
          currentMeetingId={meeting?.id ?? null}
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
