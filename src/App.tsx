import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, on } from "./lib/tauri";
import { langShort } from "./lib/lang";
import {
  buildMeetingMarkdown,
  findSegmentIndexFromEnd,
} from "./lib/format";
import { DEFAULT_STT_MODELS } from "./lib/models";
import type {
  CallDetectedPayload,
  CallPreBriefPayload,
  ContextPack,
  DgStatus,
  LivePulse,
  Meeting,
  MeetingSlide,
  MeetingSummaryRow,
  PolishStatus,
  Segment,
  ServerHealth,
  SettingsView,
  SilenceCountdownPayload,
  SpeakerProfile,
  SttModelInfo,
  SummaryTemplateId,
  UpcomingMeeting,
} from "./lib/types";
import { TopBar } from "./components/TopBar";
import { LibrarySidebar } from "./components/LibrarySidebar";
import { PreCallHome } from "./components/PreCallHome";
import { LiveFocusView } from "./components/LiveFocusView";
import { PostCallView } from "./components/PostCallView";
import { CommandPalette } from "./components/CommandPalette";
import { SettingsModal } from "./components/SettingsModal";
import { SpeakersModal } from "./components/SpeakersModal";
import { SpeakerDossierPopover } from "./components/SpeakerDossierPopover";
import { SlidePreviewModal } from "./components/SlidePreviewModal";
import { MergeMeetingModal } from "./components/MergeMeetingModal";
import { ToastBar, type ToastAction } from "./components/ToastBar";

const EMPTY_SEGMENTS: Segment[] = [];
const EMPTY_SLIDES: MeetingSlide[] = [];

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
    Math.abs((a.latency_ms ?? 0) - (b.latency_ms ?? 0)) < 12
  );
}

interface ToastState {
  message: string;
  tone: "default" | "warn" | "error" | "success";
  action?: ToastAction;
}

export function App() {
  const [settings, setSettings] = useState<SettingsView | null>(null);
  const [serverHealth, setServerHealth] = useState<ServerHealth | null>(null);
  const [speakers, setSpeakers] = useState<SpeakerProfile[]>([]);
  const [history, setHistory] = useState<MeetingSummaryRow[]>([]);
  const [upcoming, setUpcoming] = useState<UpcomingMeeting[]>([]);
  const [calendarStatus, setCalendarStatus] = useState("not_determined");
  const [preBrief, setPreBrief] = useState<CallPreBriefPayload | null>(null);

  // Separate live meeting from viewed meeting so History stays browsable while recording!
  const [liveMeeting, setLiveMeeting] = useState<Meeting | null>(null);
  const [viewedMeeting, setViewedMeeting] = useState<Meeting | null>(null);
  const [running, setRunning] = useState(false);
  const [starting, setStarting] = useState(false);
  const [paused, setPaused] = useState(false);
  const [micMuted, setMicMuted] = useState(false);
  const [audioOnly, setAudioOnly] = useState(false);
  const [visualCapturing, setVisualCapturing] = useState(false);

  const [dgStatus, setDgStatus] = useState<DgStatus>("disconnected");
  const [serverState, setServerState] = useState("idle");
  const [serverStatusDetail, setServerStatusDetail] = useState<string | null>(null);
  const [activeSttModel, setActiveSttModel] = useState("");
  const [polishStatus, setPolishStatus] = useState<PolishStatus | null>(null);
  const [livePulse, setLivePulse] = useState<LivePulse | null>(null);
  const [liveSlides, setLiveSlides] = useState<MeetingSlide[]>([]);
  const [contextPack, setContextPack] = useState<ContextPack | null>(null);
  const [autoTitling, setAutoTitling] = useState(false);

  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [paletteOpen, setPaletteOpen] = useState(false);
  const [showSettings, setShowSettings] = useState(false);
  const [showSpeakers, setShowSpeakers] = useState(false);
  const [previewSlide, setPreviewSlide] = useState<MeetingSlide | null>(null);
  const previewListRef = useRef<MeetingSlide[]>([]);
  const [mergeSource, setMergeSource] = useState<MeetingSummaryRow | null>(null);
  const [dossierAnchor, setDossierAnchor] = useState<{
    name: string;
    rect: DOMRect;
  } | null>(null);

  const [searchTrigger, setSearchTrigger] = useState(0);
  const [highlightSegment, setHighlightSegment] = useState<{
    id: string;
    tick: number;
  } | null>(null);
  const [toast, setToast] = useState<ToastState | null>(null);
  const [callAlert, setCallAlert] = useState<CallDetectedPayload | null>(null);
  const [silenceCountdown, setSilenceCountdown] =
    useState<SilenceCountdownPayload | null>(null);

  const liveMeetingRef = useRef<Meeting | null>(null);
  liveMeetingRef.current = liveMeeting;
  const viewedMeetingRef = useRef<Meeting | null>(null);
  viewedMeetingRef.current = viewedMeeting;
  const runningRef = useRef(false);
  runningRef.current = running;
  const startingRef = useRef(false);
  startingRef.current = starting;
  const pausedRef = useRef(false);
  pausedRef.current = paused;
  const micMutedRef = useRef(false);
  micMutedRef.current = micMuted;
  const audioOnlyRef = useRef(false);
  audioOnlyRef.current = audioOnly;
  const settingsRef = useRef<SettingsView | null>(null);
  settingsRef.current = settings;
  const toastTimerRef = useRef<number | null>(null);

  const showToast = useCallback(
    (
      message: string,
      tone: ToastState["tone"] = "default",
      action?: ToastAction,
      ttlMs = 3200,
    ) => {
      setToast({ message, tone, action });
      if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
      toastTimerRef.current = window.setTimeout(() => {
        toastTimerRef.current = null;
        setToast((cur) => (cur?.message === message ? null : cur));
      }, ttlMs);
    },
    [],
  );

  const pushError = useCallback(
    (msg: string) => {
      const clean = msg.replace(/^Error:\s*/i, "").trim();
      showToast(clean, "error", undefined, 4800);
    },
    [showToast],
  );

  useEffect(() => {
    return () => {
      if (toastTimerRef.current) window.clearTimeout(toastTimerRef.current);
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
      /* server might be sleeping/offline */
    }
  }, []);

  const refreshHistory = useCallback(async () => {
    try {
      setHistory(await api.listMeetings());
    } catch {
      /* noop */
    }
  }, []);

  // Load initial app state.
  useEffect(() => {
    (async () => {
      try {
        const s = await api.getSettings();
        setSettings(s);
        settingsRef.current = s;
        setAudioOnly(Boolean(s.audio_only_default));
        if (s.stt_model) setActiveSttModel(s.stt_model);
        if (!s.ready_to_start) setShowSettings(true);
        if (s.server_url) {
          api
            .checkServerHealth()
            .then((h) => {
              updateServerHealth(h);
              api.listSpeakers().then(setSpeakers).catch(() => {});
            })
            .catch(() => updateServerHealth(null));
        }
        api
          .getCalendarStatus()
          .then((cs) => {
            setCalendarStatus(cs.status);
            if (cs.enabled) {
              api.getUpcomingMeetings(120).then(setUpcoming).catch(() => {});
            }
          })
          .catch(() => {});
      } catch (err) {
        pushError(`Load settings: ${err}`);
      }

      try {
        const [m, isP, isMuted] = await Promise.all([
          api.currentMeeting(),
          api.isPaused(),
          api.isMicMuted(),
        ]);
        setMicMuted(Boolean(isMuted));
        if (m) {
          setLiveMeeting(m);
          setViewedMeeting(m);
          setRunning(true);
          setPaused(Boolean(isP));
          setServerState("ready");
        }
      } catch (err) {
        pushError(`Load meeting: ${err}`);
      }
      refreshHistory();
    })();
  }, [pushError, refreshHistory, updateServerHealth]);

  // Lightweight periodic server health poll (paused while hidden).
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

  // Helper to update a meeting state slot matching `id`.
  const patchMeeting = useCallback(
    (id: string | undefined, updater: (prev: Meeting) => Meeting) => {
      setLiveMeeting((prev) =>
        prev && (!id || prev.id === id) ? updater(prev) : prev,
      );
      setViewedMeeting((prev) =>
        prev && (!id || prev.id === id) ? updater(prev) : prev,
      );
    },
    [],
  );

  // Subscribe to backend events (high-frequency streams handled in child leaves).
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
        setLiveMeeting(m);
        setViewedMeeting(m);
        setRunning(true);
        setStarting(false);
        setPaused(false);
        setSilenceCountdown(null);
        setCallAlert(null);
        setHighlightSegment(null);
        setLivePulse(null);
        setLiveSlides([]);
        setServerState(settingsRef.current?.stt_provider === "server" ? "waking" : "ready");
        setServerStatusDetail(null);
      }),
    );

    register(
      on("meeting:stopped", (m) => {
        setLiveMeeting(null);
        setViewedMeeting((cur) => (!cur || cur.id === m.id ? m : cur));
        setRunning(false);
        setStarting(false);
        setPaused(false);
        setVisualCapturing(false);
        setSilenceCountdown(null);
        setDgStatus("disconnected");
        setServerState("idle");
        setServerStatusDetail(null);
        refreshHistory();
        if (settingsRef.current?.server_url) {
          api.checkServerHealth().then(updateServerHealth).catch(() => {});
        }
      }),
    );

    register(
      on("meeting:update", (m) => {
        patchMeeting(m.id, (prev) => {
          if (runningRef.current && m.id === liveMeetingRef.current?.id && m.segments.length < prev.segments.length) {
            const incomingIds = new Set(m.segments.map((s) => s.id));
            const missing = prev.segments.filter((s) => !incomingIds.has(s.id));
            if (missing.length > 0) return { ...m, segments: [...m.segments, ...missing] };
          }
          return m;
        });
        if (!runningRef.current) refreshHistory();
      }),
    );

    register(
      on("segment:upsert", (seg) => {
        setSilenceCountdown(null);
        setServerState((st) => (st === "waking" || st === "downloading" ? "ready" : st));
        const liveId = liveMeetingRef.current?.id;
        patchMeeting(liveId, (prev) => {
          const idx = findSegmentIndexFromEnd(prev.segments, seg.id);
          if (idx >= 0) {
            const cur = prev.segments[idx];
            const segments = prev.segments.slice();
            const keepEnglish =
              (!seg.english || !seg.english.trim()) &&
              !!cur.english &&
              seg.dutch === cur.dutch;
            segments[idx] = keepEnglish
              ? { ...seg, english: cur.english, translation_error: cur.translation_error }
              : seg;
            return { ...prev, segments };
          }
          return { ...prev, segments: [...prev.segments, seg] };
        });
      }),
    );

    register(
      on("segment:translated", ({ id, english, error }) => {
        if (error) pushError(error);
        const liveId = liveMeetingRef.current?.id;
        patchMeeting(liveId, (prev) => {
          const idx = findSegmentIndexFromEnd(prev.segments, id);
          if (idx < 0) return prev;
          const cur = prev.segments[idx];
          const nextErr = !!error && !english;
          if (cur.english === english && !!cur.translation_error === nextErr) return prev;
          const segments = prev.segments.slice();
          segments[idx] = { ...cur, english, translation_error: nextErr };
          return { ...prev, segments };
        });
      }),
    );

    register(
      on("segment:retract", ({ id }) => {
        const liveId = liveMeetingRef.current?.id;
        patchMeeting(liveId, (prev) => {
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
        const update = (prev: Meeting): Meeting => {
          let changed = false;
          const segments = prev.segments.map((s) => {
            const matched =
              idSet.size > 0
                ? idSet.has(s.id)
                : !!p.speaker_cluster_id && s.speaker_cluster_id === p.speaker_cluster_id;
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
        };
        patchMeeting(undefined, update);
      }),
    );

    register(
      on("segment:updated", ({ meeting_id, segment }) => {
        patchMeeting(meeting_id, (prev) => {
          const idx = findSegmentIndexFromEnd(prev.segments, segment.id);
          if (idx < 0) return prev;
          const segments = prev.segments.slice();
          segments[idx] = segment;
          return { ...prev, segments };
        });
      }),
    );

    register(
      on("context:pack_ready", (pack) => {
        setContextPack(pack);
      }),
    );

    register(
      on("summary:update", ({ meeting_id, summary, updated_at, template }) => {
        patchMeeting(meeting_id, (prev) => ({
          ...prev,
          summary,
          summary_updated_at: updated_at,
          ...(template !== undefined ? { summary_template: template } : {}),
        }));
      }),
    );

    register(
      on("chat:user", ({ question }) => {
        const targetId = viewedMeetingRef.current?.id;
        patchMeeting(targetId, (prev) => ({
          ...prev,
          chat: [...prev.chat, { role: "user", content: question, at: new Date().toISOString() }],
        }));
      }),
    );

    register(
      on("chat:done", ({ answer }) => {
        if (!answer?.trim()) return;
        const targetId = viewedMeetingRef.current?.id;
        patchMeeting(targetId, (prev) => ({
          ...prev,
          chat: [...prev.chat, { role: "assistant", content: answer, at: new Date().toISOString() }],
        }));
      }),
    );

    register(on("chat:error", ({ error }) => pushError(`Ask: ${error}`)));

    register(
      on("live:pulse", (pulse) => {
        setLivePulse(pulse);
      }),
    );

    register(
      on("slide:captured", (slide) => {
        setLiveSlides((prev) =>
          prev.some((s) => s.id === slide.id) ? prev : [...prev, slide],
        );
        if (
          previewListRef.current.length > 0 &&
          previewListRef.current[0].meeting_id === slide.meeting_id &&
          !previewListRef.current.some((s) => s.id === slide.id)
        ) {
          previewListRef.current = [...previewListRef.current, slide];
        }
      }),
    );

    register(
      on("slide:deleted", ({ meeting_id, slide_id }) => {
        setLiveSlides((prev) =>
          prev.filter((s) => !(s.meeting_id === meeting_id && s.id === slide_id)),
        );
        const list = previewListRef.current;
        const idx = list.findIndex((s) => s.meeting_id === meeting_id && s.id === slide_id);
        const nextList = idx >= 0 ? list.filter((s) => !(s.meeting_id === meeting_id && s.id === slide_id)) : list;
        previewListRef.current = nextList;
        setPreviewSlide((cur) => {
          if (!cur || cur.meeting_id !== meeting_id || cur.id !== slide_id) return cur;
          if (nextList.length === 0) return null;
          return nextList[Math.min(Math.max(0, idx), nextList.length - 1)] ?? null;
        });
      }),
    );

    register(
      on("slides:cleared", ({ meeting_id }) => {
        setLiveSlides((prev) => prev.filter((s) => s.meeting_id !== meeting_id));
        if (previewListRef.current.some((s) => s.meeting_id === meeting_id)) {
          previewListRef.current = [];
        }
        setPreviewSlide((cur) => (cur?.meeting_id === meeting_id ? null : cur));
      }),
    );

    register(
      on("meeting:visual_state", ({ capturing }) => {
        setVisualCapturing(capturing);
      }),
    );

    register(
      on("polish:status", (status) => {
        setPolishStatus(status);
        if (status.state === "completed" && status.meeting_id) {
          showToast("Transcript refined", "success");
        }
      }),
    );

    register(
      on("meeting:polish_applied", ({ meeting_id, beats }) => {
        api
          .loadMeeting(meeting_id)
          .then((m) => {
            patchMeeting(meeting_id, () => ({ ...m, beats }));
          })
          .catch(() => {});
      }),
    );

    register(
      on("call:detected", (payload) => {
        if (!runningRef.current && !startingRef.current) {
          setCallAlert(payload);
        }
      }),
    );

    register(
      on("call:pre_brief", (payload) => {
        setPreBrief(payload);
      }),
    );

    register(
      on("meeting:silence_countdown", (payload) => {
        if (payload.cancelled) setSilenceCountdown(null);
        else if (runningRef.current && !pausedRef.current) setSilenceCountdown(payload);
      }),
    );

    register(
      on("meeting:flag_flash", () => {
        showToast("Moment flagged", "default", undefined, 1600);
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
          if (payload.state === "connected" && (prev === "waking" || prev === "downloading")) {
            return prev;
          }
          return payload.state === prev ? prev : payload.state;
        });
        if (payload.detail !== undefined) setServerStatusDetail(payload.detail ?? null);
        else if (payload.state === "ready") setServerStatusDetail(null);
        if (payload.stt_preset || payload.stt_model) {
          setActiveSttModel(payload.stt_preset || payload.stt_model || "");
        }
        if (payload.state === "reconnecting") setDgStatus("reconnecting");
        else if (payload.state === "ready" || payload.state === "connected") setDgStatus("connected");
      }),
    );

    register(
      on("server:model", ({ preset, model }) => {
        setActiveSttModel(preset || model);
        setSettings((prev) => (prev ? { ...prev, stt_model: preset } : prev));
      }),
    );

    register(
      on("overlay:mode", ({ mode }) => {
        setSettings((prev) => (prev && prev.overlay_mode !== mode ? { ...prev, overlay_mode: mode } : prev));
      }),
    );

    register(
      on("overlay:settings", ({ font_size, locked }) => {
        setSettings((prev) => {
          if (!prev) return prev;
          const clamped = font_size ? Math.max(12, Math.min(64, font_size)) : prev.overlay_font_size;
          const nextLocked = typeof locked === "boolean" ? locked : prev.overlay_locked;
          if (prev.overlay_font_size === clamped && prev.overlay_locked === nextLocked) return prev;
          return { ...prev, overlay_font_size: clamped, overlay_locked: nextLocked };
        });
      }),
    );

    register(on("dg:status", ({ status }) => setDgStatus(status)));
    register(
      on("meeting:paused", ({ paused: isPaused }) => {
        setPaused(isPaused);
        if (isPaused) setSilenceCountdown(null);
      }),
    );
    register(on("meeting:mic_muted", ({ muted }) => setMicMuted(Boolean(muted))));
    register(on("error", ({ message }) => pushError(message)));

    return () => {
      cancelled = true;
      unlisteners.forEach((fn) => fn());
    };
  }, [patchMeeting, pushError, refreshHistory, refreshSpeakers, showToast, updateServerHealth]);

  const start = useCallback(
    async (title?: string) => {
      if (runningRef.current || startingRef.current) return;
      setStarting(true);
      if (settingsRef.current?.stt_provider === "server") setServerState("waking");
      try {
        const m = await api.startMeeting(title);
        setLiveMeeting(m);
        setViewedMeeting(m);
        setRunning(true);
      } catch (err) {
        setServerState("idle");
        pushError(`Start: ${err}`);
      } finally {
        setStarting(false);
      }
    },
    [pushError],
  );

  const stop = useCallback(async () => {
    try {
      await api.stopMeeting();
    } catch (err) {
      pushError(`Stop: ${err}`);
    }
  }, [pushError]);

  const togglePause = useCallback(async () => {
    try {
      const next = !pausedRef.current;
      await api.setPaused(next);
      setPaused(next);
    } catch (err) {
      pushError(`Pause: ${err}`);
    }
  }, [pushError]);

  const toggleMicMute = useCallback(async () => {
    try {
      const next = !micMutedRef.current;
      await api.setMicMuted(next);
      setMicMuted(next);
      showToast(next ? "Mic muted — call audio continues" : "Mic unmuted", "default", undefined, 1800);
    } catch (err) {
      pushError(`Mic mute: ${err}`);
    }
  }, [pushError, showToast]);

  const toggleAudioOnly = useCallback(async () => {
    const next = !audioOnlyRef.current;
    setAudioOnly(next);
    try {
      await api.setMeetingAudioOnly(next);
      showToast(next ? "Audio only for this call" : "Slide recognition enabled", "default", undefined, 1800);
    } catch (err) {
      pushError(`Audio only: ${err}`);
    }
  }, [pushError, showToast]);

  const toggleVisualOcr = useCallback(async () => {
    const nextPaused = visualCapturing;
    try {
      await api.setVisualOcrPaused(nextPaused);
      setVisualCapturing(!nextPaused);
    } catch (err) {
      pushError(`Slide capture: ${err}`);
    }
  }, [pushError, visualCapturing]);

  const cycleOverlay = useCallback(async () => {
    const cur = settingsRef.current?.overlay_mode ?? "off";
    const next = cur === "off" ? "dual" : cur === "dual" ? "en" : "off";
    try {
      setSettings(await api.setOverlayMode(next));
    } catch (err) {
      pushError(`Subtitles: ${err}`);
    }
  }, [pushError]);

  const toggleBookmark = useCallback(
    async (segmentId: string) => {
      const cur = viewedMeetingRef.current;
      if (!cur) return;
      const targetId = cur.id;
      try {
        const bookmarked = await api.toggleSegmentBookmark(targetId, segmentId);
        patchMeeting(targetId, (prev) => {
          const idx = findSegmentIndexFromEnd(prev.segments, segmentId);
          if (idx < 0) return prev;
          const segments = prev.segments.slice();
          segments[idx] = { ...segments[idx], bookmarked };
          return { ...prev, segments };
        });
      } catch (err) {
        pushError(`Flag: ${err}`);
      }
    },
    [patchMeeting, pushError],
  );

  const flagLatestMoment = useCallback(() => {
    const cur = liveMeetingRef.current ?? viewedMeetingRef.current;
    if (!cur) return;
    for (let i = cur.segments.length - 1; i >= 0; i--) {
      if (cur.segments[i].is_final) {
        toggleBookmark(cur.segments[i].id);
        showToast("Moment flagged", "default", undefined, 1500);
        return;
      }
    }
  }, [showToast, toggleBookmark]);

  // Listen to tray actions (incl. v2 `catch_up` & `flag`).
  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | null = null;
    on("tray:action", ({ action }) => {
      if (cancelled) return;
      if (action === "start") {
        if (!runningRef.current && !startingRef.current && settingsRef.current?.ready_to_start) {
          start();
        }
      } else if (action === "stop" && runningRef.current) stop();
      else if (action === "toggle_pause" && runningRef.current) togglePause();
      else if (action === "toggle_overlay") cycleOverlay();
      else if (action === "flag") flagLatestMoment();
      else if (action === "catch_up") {
        api.setOverlayRescueOpen(true).catch(() => {});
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
  }, [cycleOverlay, flagLatestMoment, start, stop, togglePause]);

  // Local window keyboard shortcuts (Rust handles global Carbon hotkeys over Zoom/Teams).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (!e.metaKey) return;
      const key = e.key.toLowerCase();
      if (key === "k" && !e.shiftKey) {
        e.preventDefault();
        setPaletteOpen((v) => !v);
      } else if (key === "[" && !e.shiftKey) {
        e.preventDefault();
        setSidebarOpen((v) => !v);
      } else if (key === ",") {
        e.preventDefault();
        setShowSettings((v) => !v);
      } else if (key === "f" && !e.shiftKey) {
        e.preventDefault();
        setSearchTrigger((n) => n + 1);
      } else if (key === "z" && !e.shiftKey && viewedMeetingRef.current) {
        // Undo last speaker edit only when not inside a text input
        const tag = (e.target as HTMLElement | null)?.tagName;
        if (tag === "INPUT" || tag === "TEXTAREA") return;
        const id = viewedMeetingRef.current.id;
        api
          .undoLastSpeakerEdit(id)
          .then((restored) => {
            if (restored) {
              patchMeeting(id, () => restored);
              showToast("Undid speaker change");
            }
          })
          .catch(() => {});
      } else if (e.shiftKey && key === "r") {
        e.preventDefault();
        if (runningRef.current) stop();
        else if (settingsRef.current?.ready_to_start) start();
      } else if (e.shiftKey && key === "p" && runningRef.current) {
        e.preventDefault();
        togglePause();
      } else if (e.shiftKey && key === "m") {
        e.preventDefault();
        toggleMicMute();
      } else if (e.shiftKey && key === "b") {
        e.preventDefault();
        flagLatestMoment();
      } else if (e.shiftKey && key === "s") {
        e.preventDefault();
        cycleOverlay();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [cycleOverlay, flagLatestMoment, patchMeeting, showToast, start, stop, toggleMicMute, togglePause]);

  // Open ANY past meeting — works read-only even while a live recording runs!
  const openMeeting = useCallback(
    async (id: string, focusSegmentId?: string | null) => {
      if (liveMeetingRef.current?.id === id) {
        setViewedMeeting(liveMeetingRef.current);
      } else {
        try {
          const m = await api.loadMeeting(id);
          setViewedMeeting(m);
        } catch (err) {
          pushError(`Open meeting: ${err}`);
          return;
        }
      }
      if (focusSegmentId) setHighlightSegment({ id: focusSegmentId, tick: Date.now() });
      else setHighlightSegment(null);
    },
    [pushError],
  );

  const backToLive = useCallback(() => {
    if (liveMeetingRef.current) {
      setViewedMeeting(liveMeetingRef.current);
      setHighlightSegment(null);
    }
  }, []);

  const renameMeeting = useCallback(
    async (title: string) => {
      const cur = viewedMeetingRef.current;
      if (!cur) return;
      try {
        if (runningRef.current && cur.id === liveMeetingRef.current?.id) {
          await api.setMeetingTitle(title);
        } else {
          await api.renameMeeting(cur.id, title);
        }
        patchMeeting(cur.id, (prev) => ({ ...prev, title, title_edited: true }));
        refreshHistory();
      } catch (err) {
        pushError(`Rename: ${err}`);
      }
    },
    [patchMeeting, pushError, refreshHistory],
  );

  const renameHistoryMeeting = useCallback(
    async (id: string, title: string) => {
      try {
        await api.renameMeeting(id, title);
        patchMeeting(id, (prev) => ({ ...prev, title, title_edited: true }));
        refreshHistory();
      } catch (err) {
        pushError(`Rename: ${err}`);
      }
    },
    [patchMeeting, pushError, refreshHistory],
  );

  const deleteHistoryMeeting = useCallback(
    async (id: string) => {
      try {
        await api.deleteMeeting(id);
        setViewedMeeting((prev) => (prev?.id === id ? liveMeetingRef.current : prev));
        refreshHistory();
      } catch (err) {
        pushError(`Delete: ${err}`);
      }
    },
    [pushError, refreshHistory],
  );

  const openSlidePreview = useCallback((slide: MeetingSlide, list?: MeetingSlide[]) => {
    if (list && list.length > 0) {
      previewListRef.current = list;
    } else if (liveMeetingRef.current?.id === slide.meeting_id) {
      previewListRef.current = [];
    } else {
      previewListRef.current = [slide];
    }
    setPreviewSlide(slide);
  }, []);

  const deleteSlide = useCallback(
    async (meetingId: string, slideId: string) => {
      try {
        await api.deleteMeetingSlide(meetingId, slideId);
        setLiveSlides((prev) =>
          prev.filter((s) => !(s.meeting_id === meetingId && s.id === slideId)),
        );
        const list = previewListRef.current;
        const idx = list.findIndex((s) => s.meeting_id === meetingId && s.id === slideId);
        if (idx >= 0) {
          const nextList = list.filter((s) => !(s.meeting_id === meetingId && s.id === slideId));
          previewListRef.current = nextList;
          setPreviewSlide((cur) => {
            if (!cur || cur.meeting_id !== meetingId || cur.id !== slideId) return cur;
            if (nextList.length === 0) return null;
            return nextList[Math.min(idx, nextList.length - 1)] ?? null;
          });
        } else {
          setPreviewSlide((cur) =>
            cur?.meeting_id === meetingId && cur.id === slideId ? null : cur,
          );
        }
        refreshHistory();
        showToast("Slide deleted", "success");
      } catch (err) {
        pushError(`Delete slide: ${err}`);
      }
    },
    [pushError, refreshHistory, showToast],
  );

  const clearAllSlides = useCallback(
    async (meetingId: string) => {
      try {
        const res = await api.deleteAllMeetingSlides(meetingId);
        setLiveSlides((prev) => prev.filter((s) => s.meeting_id !== meetingId));
        if (previewListRef.current.some((s) => s.meeting_id === meetingId)) {
          previewListRef.current = [];
        }
        setPreviewSlide((cur) => (cur?.meeting_id === meetingId ? null : cur));
        refreshHistory();
        const n = res.deleted_count;
        showToast(`Cleared ${n} ${n === 1 ? "slide" : "slides"}`, "success");
      } catch (err) {
        pushError(`Clear slides: ${err}`);
      }
    },
    [pushError, refreshHistory, showToast],
  );

  const mergeHistoryMeetings = useCallback(
    async (source: string, target: string) => {
      try {
        await api.mergeMeetings(source, target);
        refreshHistory();
        if (viewedMeetingRef.current?.id === source || viewedMeetingRef.current?.id === target) {
          setViewedMeeting(await api.loadMeeting(target));
        }
        showToast("Meetings merged — ready to refresh recap", "success");
      } catch (err) {
        pushError(`Merge: ${err}`);
      }
    },
    [pushError, refreshHistory, showToast],
  );

  const autoTitleMeeting = useCallback(async () => {
    const cur = viewedMeetingRef.current;
    if (!cur) return;
    setAutoTitling(true);
    try {
      const res = await api.autoTitleMeeting(cur.id);
      patchMeeting(res.id, (prev) => ({ ...prev, title: res.title, tags: res.tags }));
      refreshHistory();
      showToast(`Title updated: ${res.title}`);
    } catch (err) {
      pushError(`Auto-title: ${err}`);
    } finally {
      setAutoTitling(false);
    }
  }, [patchMeeting, pushError, refreshHistory, showToast]);

  const summarizeMeeting = useCallback(
    async (template: SummaryTemplateId) => {
      const targetId = viewedMeetingRef.current?.id;
      if (!targetId) return;
      try {
        const res = await api.summarize(targetId, template);
        patchMeeting(targetId, (prev) => ({
          ...prev,
          summary: res.summary,
          summary_updated_at: res.updated_at,
          summary_template: res.template,
        }));
      } catch (err) {
        pushError(`Summary: ${err}`);
        throw err;
      }
    },
    [patchMeeting, pushError],
  );

  const updateSummaryText = useCallback(
    async (nextMarkdown: string) => {
      const targetId = viewedMeetingRef.current?.id;
      if (!targetId) return;
      patchMeeting(targetId, (prev) => ({ ...prev, summary: nextMarkdown }));
      try {
        await api.updateSummaryText(targetId, nextMarkdown);
      } catch (err) {
        pushError(`Save summary: ${err}`);
      }
    },
    [patchMeeting, pushError],
  );

  const copyMeetingMarkdown = useCallback(async (): Promise<boolean> => {
    const cur = viewedMeetingRef.current;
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
      const targetId = viewedMeetingRef.current?.id;
      patchMeeting(targetId, (prev) => {
        const idx = findSegmentIndexFromEnd(prev.segments, updated.id);
        if (idx < 0) return prev;
        const segments = prev.segments.slice();
        segments[idx] = updated;
        return { ...prev, segments };
      });
      if (addedKeyword) {
        api.getSettings().then(setSettings).catch(() => {});
        showToast(`Learned "${addedKeyword}"`);
      }
    },
    [patchMeeting, showToast],
  );

  const reidentifySpeakers = useCallback(async (): Promise<number> => {
    const cur = viewedMeetingRef.current;
    if (!cur) return 0;
    const prevNames = new Map(cur.segments.map((s) => [s.id, s.speaker]));
    const updated = await api.reidentifyMeetingSpeakers(cur.id);
    let count = 0;
    for (const s of updated.segments) {
      if (prevNames.get(s.id) !== s.speaker) count += 1;
    }
    patchMeeting(updated.id, () => updated);
    refreshSpeakers();
    showToast(count > 0 ? `Updated ${count} line${count === 1 ? "" : "s"}` : "Speakers up to date");
    return count;
  }, [patchMeeting, refreshSpeakers, showToast]);

  const ask = useCallback(
    async (q: string) => {
      const cur = viewedMeetingRef.current;
      if (!cur) return;
      try {
        await api.askQuestion(q, cur.id);
      } catch (err) {
        pushError(`Ask: ${err}`);
        throw err;
      }
    },
    [pushError],
  );

  const toggleTranslate = useCallback(
    async (enabled: boolean) => {
      try {
        setSettings(await api.setTranslateEnabled(enabled));
      } catch (err) {
        pushError(`Translate: ${err}`);
      }
    },
    [pushError],
  );

  const toggleAudioMode = useCallback(async () => {
    const next = settingsRef.current?.audio_mode === "room" ? "call" : "room";
    try {
      setSettings(await api.setServerConfig({ audioMode: next }));
    } catch (err) {
      pushError(`Audio mode: ${err}`);
    }
  }, [pushError]);

  const selectModelPreset = useCallback(
    async (preset: string) => {
      try {
        const res = await api.setSttModel(preset);
        if (res.settings) setSettings(res.settings);
        else setSettings(await api.getSettings());
        setActiveSttModel(preset);
        showToast("Speed preset updated");
      } catch (err) {
        pushError(`Model: ${err}`);
      }
    },
    [pushError, showToast],
  );

  const connectCalendar = useCallback(async () => {
    try {
      const res = await api.connectCalendar();
      setCalendarStatus(res.status);
      if (res.enabled) {
        setSettings(await api.getSettings());
        if (res.upcoming) setUpcoming(res.upcoming);
        showToast("Calendar connected", "success");
      }
    } catch (err) {
      pushError(`Calendar: ${err}`);
    }
  }, [pushError, showToast]);

  const toggleKeepLocal = useCallback(async () => {
    const cur = viewedMeetingRef.current;
    if (!cur) return;
    const next = !(cur.no_external_llm && cur.no_external_context);
    try {
      const res = await api.setMeetingPrivacyFlags({
        id: cur.id,
        noExternalLlm: next,
        noExternalContext: next,
      });
      patchMeeting(cur.id, (prev) => ({
        ...prev,
        no_external_llm: res.no_external_llm,
        no_external_context: res.no_external_context,
      }));
      showToast(next ? "Keep 100% local enabled" : "External AI & context allowed");
    } catch (err) {
      pushError(`Privacy: ${err}`);
    }
  }, [patchMeeting, pushError, showToast]);

  const externalAgentActive = Boolean(
    settings?.agent_provider && settings.agent_provider !== "server",
  );
  const openMergeForCurrent = useCallback(() => {
    const cur = viewedMeetingRef.current;
    if (!cur || (runningRef.current && cur.id === liveMeetingRef.current?.id)) return;
    const row = history.find((r) => r.id === cur.id) ?? {
      id: cur.id,
      title: cur.title,
      started_at: cur.started_at,
      ended_at: cur.ended_at,
      segment_count: cur.segments.length,
      tags: cur.tags,
      speakers: [],
      has_bookmarks: cur.segments.some((s) => s.bookmarked),
    };
    setMergeSource(row);
  }, [history]);

  const currentKeepLocal = Boolean(
    viewedMeeting?.no_external_llm && viewedMeeting?.no_external_context,
  );

  const sourceLabel = langShort(settings?.source_language, "SRC");
  const targetLabel = langShort(settings?.target_language, "EN");
  const resolvedModel = activeSttModel || settings?.stt_model || serverHealth?.stt_preset || "";
  const availableModels: SttModelInfo[] =
    serverHealth?.available_stt_models?.length
      ? serverHealth.available_stt_models
      : DEFAULT_STT_MODELS;

  const isPeekingPast = Boolean(
    running && liveMeeting && viewedMeeting && viewedMeeting.id !== liveMeeting.id,
  );
  const isShowingLive = Boolean(
    running && liveMeeting && viewedMeeting && viewedMeeting.id === liveMeeting.id,
  );

  const hasCurrentMeetingMicSegments = useMemo(
    () =>
      showSpeakers && viewedMeeting
        ? viewedMeeting.segments.some((s) => s.is_final && (s.channel === "mic" || s.is_self))
        : false,
    [showSpeakers, viewedMeeting],
  );

  return (
    <div className="app-shell">
      <TopBar
        sidebarOpen={sidebarOpen}
        onToggleSidebar={() => setSidebarOpen((v) => !v)}
        meetingId={viewedMeeting?.id ?? null}
        meetingTitle={viewedMeeting?.title ?? null}
        meetingStartedAt={viewedMeeting?.started_at ?? null}
        running={running}
        starting={starting}
        paused={paused}
        micMuted={micMuted}
        audioOnly={audioOnly}
        visualCapturing={visualCapturing}
        keepLocal={currentKeepLocal}
        externalAgentActive={externalAgentActive}
        settings={settings}
        dgStatus={dgStatus}
        serverState={serverState}
        activeModel={resolvedModel}
        availableModels={availableModels}
        polishStatus={polishStatus}
        isPeekingPast={isPeekingPast}
        onBackToLive={backToLive}
        onStart={() => start()}
        onStop={stop}
        onTogglePause={togglePause}
        onToggleMicMute={toggleMicMute}
        onToggleAudioOnly={toggleAudioOnly}
        onToggleVisualOcr={toggleVisualOcr}
        onToggleKeepLocal={toggleKeepLocal}
        onFlagMoment={flagLatestMoment}
        onRenameMeeting={renameMeeting}
        onToggleTranslate={toggleTranslate}
        onToggleAudioMode={toggleAudioMode}
        onCycleOverlay={cycleOverlay}
        onSelectModel={selectModelPreset}
        onOpenCommandPalette={() => setPaletteOpen(true)}
        onOpenSpeakers={() => setShowSpeakers(true)}
        onOpenSettings={() => setShowSettings(true)}
        onExportMarkdown={async () => {
          const ok = await copyMeetingMarkdown();
          if (ok) showToast("Copied Markdown");
        }}
      />

      <div className="app-body">
        {sidebarOpen && (
          <LibrarySidebar
            rows={history}
            activeMeetingId={viewedMeeting?.id ?? null}
            liveMeetingId={running ? liveMeeting?.id ?? null : null}
            serverHealth={serverHealth}
            isPrivate={settings?.is_fully_private ?? true}
            computeMode={settings?.compute_mode ?? "auto"}
            onSelectMeeting={(id) => openMeeting(id)}
            onOpenCommandPalette={() => setPaletteOpen(true)}
            onOpenSpeakers={() => setShowSpeakers(true)}
            onOpenSettings={() => setShowSettings(true)}
            onRename={renameHistoryMeeting}
            onDelete={deleteHistoryMeeting}
            onMerge={mergeHistoryMeetings}
            onRequestMerge={setMergeSource}
          />
        )}

        <div className="workspace">
          {!viewedMeeting && (
            <PreCallHome
              settings={settings}
              upcoming={upcoming}
              preBrief={preBrief}
              calendarStatus={calendarStatus}
              recentMeetings={history}
              audioOnly={audioOnly}
              starting={starting}
              onStart={start}
              onToggleAudioOnly={toggleAudioOnly}
              onConnectCalendar={connectCalendar}
              onOpenMeeting={(id) => openMeeting(id)}
              onOpenCommandPalette={() => setPaletteOpen(true)}
              onOpenSettings={() => setShowSettings(true)}
              onClickSpeaker={(name, rect) => setDossierAnchor({ name, rect })}
            />
          )}

          {isShowingLive && viewedMeeting && (
            <LiveFocusView
              meetingId={viewedMeeting.id}
              segments={viewedMeeting.segments ?? EMPTY_SEGMENTS}
              notes={viewedMeeting.notes ?? ""}
              slides={liveSlides.length > 0 ? liveSlides : EMPTY_SLIDES}
              pulse={livePulse}
              contextPack={contextPack?.meeting_id === viewedMeeting.id ? contextPack : null}
              externalAgentActive={externalAgentActive && !currentKeepLocal}
              showEnglish={settings?.translate ?? true}
              sourceLabel={sourceLabel}
              targetLabel={targetLabel}
              knownSpeakers={speakers}
              serverConfigured={Boolean(settings?.server_url)}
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
              onCiteSegment={(sid) =>
                setHighlightSegment({ id: sid, tick: Date.now() })
              }
              onOpenSlide={openSlidePreview}
              onError={pushError}
            />
          )}

          {viewedMeeting && !isShowingLive && (
            <PostCallView
              meeting={viewedMeeting}
              showEnglish={settings?.translate ?? true}
              externalAgentActive={externalAgentActive}
              sourceLabel={sourceLabel}
              targetLabel={targetLabel}
              knownSpeakers={speakers}
              serverConfigured={Boolean(settings?.server_url)}
              polishStatus={polishStatus}
              searchTrigger={searchTrigger}
              highlightSegmentId={highlightSegment?.id ?? null}
              highlightTick={highlightSegment?.tick ?? 0}
              onRenameMeeting={renameMeeting}
              onAutoTitle={autoTitleMeeting}
              autoTitling={autoTitling}
              onSummarize={summarizeMeeting}
              onUpdateSummaryText={updateSummaryText}
              onCopyMarkdown={copyMeetingMarkdown}
              onSpeakerAssigned={refreshSpeakers}
              onToggleBookmark={toggleBookmark}
              onSegmentEdited={handleSegmentEdited}
              onReidentifySpeakers={reidentifySpeakers}
              onAsk={ask}
              onClickSpeakerPill={(name, rect) => setDossierAnchor({ name, rect })}
              onOpenSlide={openSlidePreview}
              onDeleteSlide={deleteSlide}
              onClearSlides={clearAllSlides}
              onRequestMerge={
                !running || viewedMeeting.id !== liveMeeting?.id
                  ? openMergeForCurrent
                  : undefined
              }
              onToast={(msg) => showToast(msg)}
              onError={pushError}
            />
          )}
        </div>
      </div>

      {/* Transient calm status pills (only one prominent alert at a time) */}
      {silenceCountdown && running && !paused ? (
        <ToastBar
          tone="warn"
          message={`Silent for ${Math.max(1, Math.round(silenceCountdown.silent_secs / 60))}m — ending in ${silenceCountdown.stopping_in_secs}s`}
          action={{
            label: "Keep going",
            primary: true,
            onClick: () => setSilenceCountdown(null),
          }}
        />
      ) : callAlert && !running ? (
        <ToastBar
          tone="default"
          message={
            callAlert.meeting_title
              ? `${callAlert.meeting_title} detected`
              : callAlert.app_hint
                ? `Active call detected (${callAlert.app_hint})`
                : "Active call detected"
          }
          action={{
            label: "Start",
            primary: true,
            onClick: () => {
              const t = callAlert.meeting_title ?? undefined;
              setCallAlert(null);
              start(t);
            },
          }}
          onDismiss={() => {
            setCallAlert(null);
            api.dismissCallAlert().catch(() => {});
          }}
        />
      ) : toast ? (
        <ToastBar
          tone={toast.tone}
          message={toast.message}
          action={toast.action}
          onDismiss={() => setToast(null)}
        />
      ) : null}

      <CommandPalette
        open={paletteOpen}
        running={running}
        meetings={history}
        onClose={() => setPaletteOpen(false)}
        onOpenMeeting={(id, sid) => openMeeting(id, sid)}
        onStartStop={() => (running ? stop() : start())}
        onToggleMute={toggleMicMute}
        onFlagMoment={flagLatestMoment}
        onCycleOverlay={cycleOverlay}
        onToggleAudioMode={toggleAudioMode}
        onToggleAudioOnly={toggleAudioOnly}
        onExportMarkdown={async () => {
          const ok = await copyMeetingMarkdown();
          if (ok) showToast("Copied Markdown");
        }}
        onOpenSpeakers={() => setShowSpeakers(true)}
        onOpenSettings={() => setShowSettings(true)}
        onSwitchModel={selectModelPreset}
        onMergeCurrent={
          viewedMeeting && (!running || viewedMeeting.id !== liveMeeting?.id)
            ? openMergeForCurrent
            : undefined
        }
        onToggleDictation={() => {
          api.toggleDictation().catch((err) => pushError(`Dictation: ${err}`));
        }}
        onDictationCopied={() => showToast("Dictation copied", "success")}
        onAskCurrent={viewedMeeting ? (q) => ask(q).catch(() => {}) : undefined}
      />

      {showSettings && (
        <SettingsModal
          settings={settings}
          serverHealth={serverHealth}
          meetingRunning={running}
          onSettingsChanged={(s) => {
            setSettings(s);
            if (s.stt_model) setActiveSttModel(s.stt_model);
            if (s.server_url) refreshSpeakers();
          }}
          onServerHealthChanged={updateServerHealth}
          onError={pushError}
          onClose={() => setShowSettings(false)}
        />
      )}

      {showSpeakers && (
        <SpeakersModal
          serverConfigured={Boolean(settings?.server_url)}
          meetingRunning={running}
          currentMeetingId={viewedMeeting?.id ?? null}
          hasCurrentMeetingMicSegments={hasCurrentMeetingMicSegments}
          speakers={speakers}
          onSpeakersChanged={setSpeakers}
          onError={pushError}
          onClose={() => setShowSpeakers(false)}
        />
      )}

      {dossierAnchor && (
        <SpeakerDossierPopover
          name={dossierAnchor.name}
          anchorRect={dossierAnchor.rect}
          onOpenMeeting={(id) => openMeeting(id)}
          onClose={() => setDossierAnchor(null)}
        />
      )}

      {previewSlide && (
        <SlidePreviewModal
          slide={previewSlide}
          onDelete={(sl) => deleteSlide(sl.meeting_id, sl.id)}
          onClose={() => {
            previewListRef.current = [];
            setPreviewSlide(null);
          }}
        />
      )}

      {mergeSource && (
        <MergeMeetingModal
          source={mergeSource}
          rows={history}
          liveMeetingId={running ? liveMeeting?.id ?? null : null}
          onConfirm={mergeHistoryMeetings}
          onClose={() => setMergeSource(null)}
        />
      )}
    </div>
  );
}
