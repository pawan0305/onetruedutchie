import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { getCurrentWebviewWindow } from "@tauri-apps/api/webviewWindow";
import { langShort } from "../lib/lang";
import { shortModelLabel } from "../lib/models";
import type {
  AgentAskResult,
  AgentTraceStep,
  FlagFlashPayload,
  HudOptionHeldPayload,
  HudRescueTogglePayload,
  LivePulse,
  LiveRescueMode,
  LiveRescueResult,
  Meeting,
  OverlayHydratePayload,
  Segment,
  SegmentRepairedPayload,
  SegmentSpeakerUpdatedPayload,
  ServerReadyPayload,
  ServerStatusPayload,
  SettingsView,
} from "../lib/types";
import { AgentTracePill } from "../components/AgentTracePill";

interface TimedSegment extends Segment {
  _updatedAt: number;
}

interface PendingEntry {
  seg: Segment;
  updatedAt: number;
}

const MAX_STORED_SEGMENTS = 6;
const PENDING_STALE_MS = 6_000;
const CAPTION_IDLE_DIM_MS = 14_000;
const MIN_FONT_SIZE = 14;
const MAX_FONT_SIZE = 48;
const MIN_OVERLAY_W = 340;
const MIN_OVERLAY_H = 88;
const MAX_OVERLAY_W = 2400;
const MAX_OVERLAY_H = 900;

export function Overlay() {
  const [segments, setSegments] = useState<TimedSegment[]>([]);
  const [pendingMap, setPendingMap] = useState<Record<string, PendingEntry>>({});
  const [mode, setMode] = useState("dual");
  const [fontSize, setFontSize] = useState(18);
  const [locked, setLocked] = useState(true);
  const [optionHeld, setOptionHeld] = useState(false);
  const [rescueOpen, setRescueOpen] = useState(false);
  const [rescueQuestion, setRescueQuestion] = useState("");
  const [rescueAnswer, setRescueAnswer] = useState<LiveRescueResult | null>(null);
  const [rescueAgent, setRescueAgent] = useState<AgentAskResult | null>(null);
  const [rescueTrace, setRescueTrace] = useState<AgentTraceStep[]>([]);
  const [rescueLoading, setRescueLoading] = useState(false);
  const [pulse, setPulse] = useState<LivePulse | null>(null);
  const [flagFlash, setFlagFlash] = useState(false);
  const [targetLang, setTargetLang] = useState("English");
  const [running, setRunning] = useState(false);
  const [paused, setPaused] = useState(false);
  const [micMuted, setMicMuted] = useState(false);
  const [serverState, setServerState] = useState("idle");
  const [activeModel, setActiveModel] = useState("");
  const [lastActivityAt, setLastActivityAt] = useState(0);
  const [nowTick, setNowTick] = useState(() => Date.now());
  const [linesHeight, setLinesHeight] = useState(160);

  const linesRef = useRef<HTMLDivElement>(null);
  const rescueInputRef = useRef<HTMLInputElement>(null);
  const modeRef = useRef(mode);
  modeRef.current = mode;
  const runRescueRef = useRef<(m: LiveRescueMode, q?: string) => void>(() => {});
  const interactiveRef = useRef(false);
  const interactive = !locked || optionHeld || rescueOpen;
  interactiveRef.current = interactive;
  const stopClearTimerRef = useRef<number | null>(null);
  const flagTimerRef = useRef<number | null>(null);

  const isVisibleMode = mode !== "off";
  useEffect(() => {
    if (!isVisibleMode) return;
    const el = linesRef.current;
    if (!el) return;
    if (el.clientHeight > 0) setLinesHeight(el.clientHeight);
    if (typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver((entries) => {
      for (const entry of entries) {
        const h = Math.round(entry.contentRect.height);
        if (h > 0) setLinesHeight(h);
      }
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [isVisibleMode]);

  const runRescue = useCallback(
    async (rescueMode: LiveRescueMode, q?: string) => {
      if (rescueLoading) return;
      const clean = q?.trim();
      if (rescueMode === "ask" && !clean) return;
      setRescueLoading(true);
      setRescueTrace([]);
      setRescueAgent(null);
      if (rescueMode === "ask") setRescueQuestion("");
      try {
        const res = await invoke<AgentAskResult>("agent_ask", {
          mode: rescueMode,
          question:
            rescueMode === "ask"
              ? clean
              : rescueMode === "catch_up"
                ? "Catch me up on the last 2 minutes"
                : rescueMode === "explain_last"
                  ? "Explain the last point"
                  : "Draft a concise 1-line reply",
        });
        setRescueAgent(res);
        setRescueAnswer({
          mode: rescueMode,
          answer: res.answer,
          cited_segment_ids: res.cited_segment_ids,
          source_segment_id: null,
          source: res.provider,
          latency_ms: res.latency_ms,
        });
      } catch {
        try {
          const fallback = await invoke<LiveRescueResult>("live_rescue", {
            mode: rescueMode,
            question: rescueMode === "ask" ? clean : undefined,
          });
          setRescueAnswer(fallback);
        } catch (err) {
          setRescueAnswer({
            mode: rescueMode,
            answer: `Unable to answer: ${err}`,
            cited_segment_ids: [],
            source_segment_id: null,
            source: "local",
            latency_ms: 0,
          });
        }
      } finally {
        setRescueLoading(false);
      }
    },
    [rescueLoading],
  );
  runRescueRef.current = runRescue;

  const closeRescue = useCallback(() => {
    setRescueOpen(false);
    setRescueAnswer(null);
    invoke("set_overlay_rescue_open", { open: false }).catch(() => {});
  }, []);

  useEffect(() => {
    let cancelled = false;
    const unlisteners: UnlistenFn[] = [];
    const register = (p: Promise<UnlistenFn>) => {
      p.then((fn) => {
        if (cancelled) fn();
        else unlisteners.push(fn);
      }).catch(() => {});
    };

    invoke<SettingsView>("get_settings")
      .then((s) => {
        if (cancelled) return;
        setMode(s.overlay_mode || "dual");
        const sz = s.overlay_font_size && s.overlay_font_size >= 14 ? s.overlay_font_size : 18;
        setFontSize(Math.max(MIN_FONT_SIZE, Math.min(MAX_FONT_SIZE, sz)));
        if (typeof s.overlay_locked === "boolean") setLocked(s.overlay_locked);
        if (s.target_language) setTargetLang(s.target_language);
        if (s.stt_model) setActiveModel(s.stt_model);
      })
      .catch(() => {});

    invoke<Meeting | null>("current_meeting")
      .then((m) => {
        if (cancelled || !m) return;
        setRunning(true);
        const now = Date.now();
        const finals = m.segments
          .filter((s) => s.is_final)
          .slice(-MAX_STORED_SEGMENTS)
          .map((s) => ({ ...s, _updatedAt: now }));
        if (finals.length > 0) {
          setSegments(finals);
          setLastActivityAt(now);
        }
      })
      .catch(() => {});

    invoke<boolean>("is_paused").then((p) => !cancelled && setPaused(!!p)).catch(() => {});
    invoke<boolean>("is_mic_muted").then((m) => !cancelled && setMicMuted(!!m)).catch(() => {});

    register(
      listen<Segment>("segment:pending", (e) => {
        const seg = e.payload;
        if (!seg.dutch?.trim()) return;
        const ch = seg.channel || "default";
        const now = Date.now();
        setPendingMap((prev) => ({ ...prev, [ch]: { seg, updatedAt: now } }));
        setLastActivityAt(now);
        setServerState((st) => (st === "waking" || st === "downloading" ? "ready" : st));
      }),
    );

    register(
      listen<Segment>("segment:upsert", (e) => {
        const seg = e.payload;
        const now = Date.now();
        const ch = seg.channel || "default";
        setPendingMap((prev) => {
          let changed = false;
          const next: Record<string, PendingEntry> = {};
          for (const [k, entry] of Object.entries(prev)) {
            if (entry.seg.id === seg.id || k === ch) changed = true;
            else next[k] = entry;
          }
          return changed ? next : prev;
        });
        setSegments((prev) => {
          const item: TimedSegment = { ...seg, _updatedAt: now };
          const idx = prev.findIndex((s) => s.id === seg.id);
          const next =
            idx >= 0 ? prev.map((s, i) => (i === idx ? item : s)) : [...prev, item];
          return next.length > MAX_STORED_SEGMENTS
            ? next.slice(next.length - MAX_STORED_SEGMENTS)
            : next;
        });
        setLastActivityAt(now);
        setServerState((st) => (st === "waking" || st === "downloading" ? "ready" : st));
      }),
    );

    register(
      listen<{ id: string; english: string | null; error?: string }>(
        "segment:translated",
        (e) => {
          const { id, english, error } = e.payload;
          const now = Date.now();
          setSegments((prev) =>
            prev.map((s) =>
              s.id === id
                ? { ...s, english, translation_error: !!error && !english, _updatedAt: now }
                : s,
            ),
          );
          setLastActivityAt(now);
        },
      ),
    );

    register(
      listen<SegmentRepairedPayload>("segment:repaired", (e) => {
        // Overlay shows clean repaired text only — ZERO underlines, %, or diff chips.
        const { segment_id, dutch, english } = e.payload;
        setSegments((prev) =>
          prev.map((s) =>
            s.id === segment_id
              ? {
                  ...s,
                  dutch,
                  ...(typeof english === "string" && english.trim().length > 0 ? { english } : {}),
                }
              : s,
          ),
        );
      }),
    );

    register(
      listen<AgentTraceStep>("agent:trace", (e) => {
        const step = e.payload;
        setRescueTrace((prev) => {
          const idx = prev.findIndex((p) => p.run_id === step.run_id && p.step === step.step);
          if (idx >= 0) {
            const next = prev.slice();
            next[idx] = step;
            return next;
          }
          return [...prev.slice(-5), step];
        });
      }),
    );

    register(
      listen<{ id: string }>("segment:retract", (e) => {
        const id = e.payload.id;
        setPendingMap((prev) => {
          const next: Record<string, PendingEntry> = {};
          let changed = false;
          for (const [k, entry] of Object.entries(prev)) {
            if (entry.seg.id === id) changed = true;
            else next[k] = entry;
          }
          return changed ? next : prev;
        });
        setSegments((prev) => prev.filter((s) => s.id !== id));
      }),
    );

    register(
      listen<SegmentSpeakerUpdatedPayload>("segment:speaker_updated", (e) => {
        const p = e.payload;
        const idSet = new Set(p.segment_ids);
        setSegments((prev) =>
          prev.map((s) => {
            const matched =
              idSet.size > 0
                ? idSet.has(s.id)
                : !!p.speaker_cluster_id && s.speaker_cluster_id === p.speaker_cluster_id;
            return matched
              ? {
                  ...s,
                  speaker: p.speaker,
                  speaker_color: p.speaker_color ?? s.speaker_color,
                  is_self: p.is_self,
                }
              : s;
          }),
        );
      }),
    );

    register(
      listen<unknown>("meeting:started", () => {
        if (stopClearTimerRef.current) {
          window.clearTimeout(stopClearTimerRef.current);
          stopClearTimerRef.current = null;
        }
        setRunning(true);
        setPaused(false);
        setSegments([]);
        setPendingMap({});
        setPulse(null);
        setRescueAnswer(null);
        setServerState("idle");
        setLastActivityAt(Date.now());
      }),
    );

    register(
      listen<unknown>("meeting:stopped", () => {
        setRunning(false);
        setPaused(false);
        setPendingMap({});
        setRescueOpen(false);
        setServerState("idle");
        if (stopClearTimerRef.current) window.clearTimeout(stopClearTimerRef.current);
        stopClearTimerRef.current = window.setTimeout(() => {
          stopClearTimerRef.current = null;
          setSegments([]);
          setLastActivityAt(0);
        }, 3_500);
      }),
    );

    register(listen<{ paused: boolean }>("meeting:paused", (e) => {
      setPaused(e.payload.paused);
      if (e.payload.paused) setPendingMap({});
    }));
    register(listen<{ muted: boolean }>("meeting:mic_muted", (e) => setMicMuted(!!e.payload.muted)));
    register(listen<LivePulse>("live:pulse", (e) => setPulse(e.payload)));

    register(
      listen<FlagFlashPayload>("meeting:flag_flash", () => {
        setFlagFlash(true);
        if (flagTimerRef.current) window.clearTimeout(flagTimerRef.current);
        flagTimerRef.current = window.setTimeout(() => {
          flagTimerRef.current = null;
          setFlagFlash(false);
        }, 900);
      }),
    );

    register(
      listen<HudOptionHeldPayload>("hud:option_held", (e) => {
        setOptionHeld(Boolean(e.payload.held));
      }),
    );

    register(
      listen<HudRescueTogglePayload>("hud:rescue_toggle", (e) => {
        const nextOpen = Boolean(e.payload.open);
        setRescueOpen(nextOpen);
        if (nextOpen) {
          if (modeRef.current === "off") setMode("dual");
          window.setTimeout(() => rescueInputRef.current?.focus(), 40);
          if (e.payload.initial_mode) {
            runRescueRef.current(e.payload.initial_mode as LiveRescueMode);
          }
        }
      }),
    );

    register(listen<ServerReadyPayload>("server:ready", (e) => {
      if (e.payload.stt_loaded !== false) setServerState("ready");
      if (e.payload.stt_preset || e.payload.stt_model) {
        setActiveModel(e.payload.stt_preset || e.payload.stt_model);
      }
    }));

    register(listen<ServerStatusPayload>("server:status", (e) => {
      setServerState((prev) =>
        e.payload.state === "connected" && (prev === "waking" || prev === "downloading")
          ? prev
          : e.payload.state,
      );
      if (e.payload.stt_preset || e.payload.stt_model) {
        setActiveModel(e.payload.stt_preset || e.payload.stt_model || "");
      }
    }));

    register(listen<{ mode: string }>("overlay:mode", (e) => setMode(e.payload.mode)));
    register(
      listen<{ font_size: number; locked: boolean }>("overlay:settings", (e) => {
        if (e.payload.font_size) {
          setFontSize(Math.max(MIN_FONT_SIZE, Math.min(MAX_FONT_SIZE, e.payload.font_size)));
        }
        if (typeof e.payload.locked === "boolean") setLocked(e.payload.locked);
      }),
    );
    register(
      listen<{ target_language: string }>("overlay:target_language", (e) => {
        if (e.payload.target_language) setTargetLang(e.payload.target_language);
      }),
    );
    register(
      listen<OverlayHydratePayload>("overlay:hydrate", (e) => {
        const h = e.payload;
        const now = Date.now();
        setRunning(h.running);
        setPaused(h.paused);
        if (h.mode) setMode(h.mode);
        if (h.target_language) setTargetLang(h.target_language);
        if (!h.running) {
          setSegments([]);
          setPendingMap({});
          setLastActivityAt(0);
        } else {
          setSegments(
            h.segments
              .filter((s) => s.is_final)
              .slice(-MAX_STORED_SEGMENTS)
              .map((s) => ({ ...s, _updatedAt: now })),
          );
          setLastActivityAt(now);
        }
      }),
    );

    return () => {
      cancelled = true;
      if (stopClearTimerRef.current) window.clearTimeout(stopClearTimerRef.current);
      if (flagTimerRef.current) window.clearTimeout(flagTimerRef.current);
      unlisteners.forEach((fn) => fn());
    };
  }, []);

  // Dismiss Rescue Sheet on Esc.
  useEffect(() => {
    if (!rescueOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") closeRescue();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [closeRescue, rescueOpen]);

  // 1s housekeeping: expire stale pending utterances & dim old captions (NEVER vanish dot!).
  const hasAny = segments.length > 0 || Object.keys(pendingMap).length > 0;
  useEffect(() => {
    if (!hasAny) return;
    const id = window.setInterval(() => {
      const now = Date.now();
      setNowTick(now);
      setPendingMap((prev) => {
        let changed = false;
        const next: Record<string, PendingEntry> = {};
        for (const [k, entry] of Object.entries(prev)) {
          if (now - entry.updatedAt > PENDING_STALE_MS) changed = true;
          else next[k] = entry;
        }
        return changed ? next : prev;
      });
    }, 1000);
    return () => window.clearInterval(id);
  }, [hasAny]);

  // Save geometry only when unlocked / dragging.
  const saveTimer = useRef<number | null>(null);
  useEffect(() => {
    let cancelled = false;
    const win = getCurrentWebviewWindow();
    const unlisteners: UnlistenFn[] = [];
    const persist = async () => {
      try {
        if (!(await win.isVisible())) return;
        const [pos, size, scale] = await Promise.all([
          win.outerPosition(),
          win.outerSize(),
          win.scaleFactor(),
        ]);
        const s = scale > 0 ? scale : 1;
        await invoke("save_overlay_geometry", {
          x: Math.round(pos.x / s),
          y: Math.round(pos.y / s),
          w: Math.max(MIN_OVERLAY_W, Math.round(size.width / s)),
          h: Math.max(MIN_OVERLAY_H, Math.round(size.height / s)),
        });
      } catch {
        /* ignore */
      }
    };
    const schedule = () => {
      if (!interactiveRef.current || rescueOpen) return;
      if (saveTimer.current) window.clearTimeout(saveTimer.current);
      saveTimer.current = window.setTimeout(persist, 400);
    };
    win.onMoved(schedule).then((u) => (cancelled ? u() : unlisteners.push(u))).catch(() => {});
    win.onResized(schedule).then((u) => (cancelled ? u() : unlisteners.push(u))).catch(() => {});
    return () => {
      cancelled = true;
      unlisteners.forEach((u) => u());
      if (saveTimer.current) window.clearTimeout(saveTimer.current);
    };
  }, [rescueOpen]);

  const onStartDrag = useCallback((e: React.MouseEvent) => {
    if (!interactiveRef.current || e.button !== 0) return;
    if ((e.target as HTMLElement | null)?.closest("button, input, .resize-handle, .rescue-sheet")) {
      return;
    }
    e.preventDefault();
    getCurrentWebviewWindow().startDragging().catch(() => {});
  }, []);

  const onStartResize = useCallback((e: React.MouseEvent) => {
    if (!interactiveRef.current || e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    const startX = e.screenX;
    const startY = e.screenY;
    const startW = window.innerWidth;
    const startH = window.innerHeight;
    let raf = 0;
    let targetW = startW;
    let targetH = startH;
    const flush = () => {
      raf = 0;
      invoke("resize_overlay", { width: targetW, height: targetH }).catch(() => {});
    };
    const onMove = (ev: MouseEvent) => {
      targetW = Math.round(Math.max(MIN_OVERLAY_W, Math.min(MAX_OVERLAY_W, startW + (ev.screenX - startX))));
      targetH = Math.round(Math.max(MIN_OVERLAY_H, Math.min(MAX_OVERLAY_H, startH + (ev.screenY - startY))));
      if (!raf) raf = window.requestAnimationFrame(flush);
    };
    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      if (raf) window.cancelAnimationFrame(raf);
      invoke("resize_overlay", { width: targetW, height: targetH }).catch(() => {});
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
  }, []);

  const pendingList = useMemo(
    () =>
      Object.values(pendingMap)
        .sort((a, b) => a.updatedAt - b.updatedAt)
        .map((p) => p.seg),
    [pendingMap],
  );

  const showSource = mode === "dual";
  const showTarget = mode === "dual" || mode === "en";

  const visibleSegments = useMemo(() => {
    const lineFactor = showSource && showTarget ? 2.15 : 1.35;
    const perSegPx = lineFactor * fontSize * 1.36 + 12;
    const budget = Math.max(1, Math.min(3, Math.floor((linesHeight + 6) / perSegPx)));
    if (pendingList.length > 0 && budget > 1) return segments.slice(-(budget - 1));
    if (pendingList.length > 0) return [];
    return segments.slice(-budget);
  }, [segments, showSource, showTarget, fontSize, linesHeight, pendingList.length]);

  if (mode === "off" && !rescueOpen) return null;

  const tCode = langShort(targetLang, "EN");
  const isDimmed =
    !interactive &&
    pendingList.length === 0 &&
    segments.length > 0 &&
    lastActivityAt > 0 &&
    nowTick - lastActivityAt > CAPTION_IDLE_DIM_MS;

  const dotClass = flagFlash
    ? "flag"
    : paused
      ? "paused"
      : serverState === "waking" || serverState === "downloading" || serverState === "reconnecting"
        ? "warn"
        : running
          ? "live"
          : "idle";

  return (
    <div
      className={`hud-shell${interactive ? " interactive" : ""}${rescueOpen ? " rescue-active" : ""}`}
      style={{ ["--hud-size" as string]: `${fontSize}px` }}
      onMouseDown={onStartDrag}
    >
      {/* Razor-thin control strip shown only when holding Option or unlocked (⌘⇧L) */}
      {interactive && !rescueOpen && (
        <div className="hud-bar" onMouseDown={(e) => e.stopPropagation()}>
          <span className="hud-bar-hint">Drag to move</span>
          <div className="hud-bar-actions">
            <button
              className={`hud-btn${micMuted ? " muted" : ""}`}
              onClick={() => invoke("set_mic_muted", { muted: !micMuted }).catch(() => {})}
            >
              {micMuted ? "Unmute" : "Mute"}
            </button>
            <button
              className="hud-btn"
              onClick={() => {
                const lastId = segments[segments.length - 1]?.id;
                if (!lastId) return;
                invoke("toggle_segment_bookmark", { segmentId: lastId }).catch(() => {});
              }}
              disabled={segments.length === 0}
            >
              Flag
            </button>
            <button
              className="hud-btn"
              onClick={() => {
                const next = mode === "dual" ? "en" : "dual";
                setMode(next);
                invoke("set_overlay_mode", { mode: next }).catch(() => {});
              }}
            >
              {mode === "dual" ? `Dual·${tCode}` : tCode}
            </button>
            <button
              className="hud-btn"
              onClick={() => {
                const next = Math.max(MIN_FONT_SIZE, fontSize - 2);
                setFontSize(next);
                invoke("set_overlay_font_size", { size: next }).catch(() => {});
              }}
            >
              A−
            </button>
            <button
              className="hud-btn"
              onClick={() => {
                const next = Math.min(MAX_FONT_SIZE, fontSize + 2);
                setFontSize(next);
                invoke("set_overlay_font_size", { size: next }).catch(() => {});
              }}
            >
              A+
            </button>
            <button
              className="hud-btn"
              onClick={() => invoke("reset_overlay_position").catch(() => {})}
              title="Reset position"
            >
              Reset
            </button>
            <button
              className="hud-btn accent"
              onClick={() => {
                setLocked(true);
                invoke("set_overlay_locked", { locked: true }).catch(() => {});
              }}
            >
              Lock
            </button>
            <button
              className="hud-btn"
              onClick={() => {
                setMode("off");
                invoke("set_overlay_mode", { mode: "off" }).catch(() => {});
              }}
            >
              Hide
            </button>
          </div>
        </div>
      )}

      {/* Target-first caption strip with persistent 4px breathing status dot */}
      <div
        ref={linesRef}
        className={`hud-lines${isDimmed ? " dimmed" : ""}`}
      >
        <span className={`hud-status-dot ${dotClass}`} />

        {visibleSegments.length === 0 && pendingList.length === 0 && (
          <div className="hud-status-copy">
            <span className="hud-pill status">
              {serverState === "waking" || serverState === "downloading"
                ? `Starting ${shortModelLabel(activeModel)}…`
                : serverState === "reconnecting"
                  ? "Reconnecting — buffered locally"
                  : paused
                    ? "Paused"
                    : running
                      ? "Listening…"
                      : "Hold ⌥ or ⌘⇧L to move · ⌘⇧Space for Live Rescue"}
            </span>
          </div>
        )}

        {visibleSegments.map((s) => {
          const spkColor = s.speaker_color || (s.is_self ? "#2ec28b" : "#58b8ff");
          const same =
            !!s.english &&
            s.english.trim().toLowerCase() === s.dutch.trim().toLowerCase();
          const primary = showTarget && s.english ? s.english : s.dutch;
          const showDimSource = showSource && !same && Boolean(s.english);

          return (
            <div key={s.id} className="hud-segment">
              <div className="hud-primary-line">
                <span className="hud-pill primary">
                  {s.speaker && (
                    <span className="hud-spk" style={{ color: spkColor }}>
                      {s.speaker}:{" "}
                    </span>
                  )}
                  {primary}
                </span>
              </div>
              {showDimSource && (
                <div className="hud-source-line">
                  <span className="hud-pill source">{s.dutch}</span>
                </div>
              )}
            </div>
          );
        })}

        {pendingList.map((p) => {
          const spkColor = p.speaker_color || (p.is_self ? "#2ec28b" : "#58b8ff");
          const stable = p.stable_text || "";
          const full = p.dutch || "";
          const split =
            stable.length > 0 && full.toLowerCase().startsWith(stable.toLowerCase());
          return (
            <div key={`p-${p.channel || p.id}`} className="hud-segment">
              <div className="hud-primary-line">
                <span className="hud-pill pending">
                  {p.speaker && (
                    <span className="hud-spk" style={{ color: spkColor }}>
                      {p.speaker}:{" "}
                    </span>
                  )}
                  {split && <span>{full.slice(0, stable.length)}</span>}
                  <span className="hud-tail">{split ? full.slice(stable.length) : full}</span>
                </span>
              </div>
            </div>
          );
        })}
      </div>

      {/* On-demand Global Rescue Sheet (`⌘⇧Space` — works over Zoom/Teams!) */}
      {rescueOpen && (
        <div
          className="rescue-sheet"
          onMouseDown={(e) => e.stopPropagation()}
        >
          {pulse && (pulse.now_topic || pulse.rolling_2m_digest) && (
            <div className="rs-pulse">
              {pulse.now_topic && <span className="rs-topic">{pulse.now_topic}</span>}
              <p className="rs-digest">{pulse.rolling_2m_digest}</p>
            </div>
          )}

          <div className="rs-chips">
            <button
              type="button"
              onClick={() => runRescue("catch_up")}
              disabled={rescueLoading}
            >
              1 · Catch up 2m
            </button>
            <button
              type="button"
              onClick={() => runRescue("explain_last")}
              disabled={rescueLoading}
            >
              2 · Explain last
            </button>
            <button
              type="button"
              onClick={() => runRescue("draft_reply")}
              disabled={rescueLoading}
            >
              3 · Draft reply
            </button>
            <button type="button" className="rs-close" onClick={closeRescue}>
              Esc
            </button>
          </div>

          <form
            className="rs-input-row"
            onSubmit={(e) => {
              e.preventDefault();
              runRescue("ask", rescueQuestion);
            }}
          >
            <input
              ref={rescueInputRef}
              type="text"
              placeholder="Ask anything about this live call…"
              value={rescueQuestion}
              onChange={(e) => setRescueQuestion(e.target.value)}
            />
          </form>

          {(rescueLoading || rescueAnswer) && (
            <div className="rs-answer">
              {rescueLoading ? (
                <AgentTracePill trace={rescueTrace} running compact />
              ) : (
                <>
                  {rescueAgent && (rescueAgent.trace.length > 0 || rescueAgent.citations.length > 0) && (
                    <AgentTracePill
                      trace={rescueAgent.trace}
                      citations={rescueAgent.citations}
                      latencyMs={rescueAgent.latency_ms}
                      compact
                    />
                  )}
                  <div>{rescueAnswer?.answer}</div>
                </>
              )}
            </div>
          )}
        </div>
      )}

      {interactive && !rescueOpen && (
        <div
          className="resize-handle"
          title="Drag corner to resize"
          onMouseDown={onStartResize}
        />
      )}
    </div>
  );
}
