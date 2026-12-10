import React, { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { invoke } from "@tauri-apps/api/core";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { getCurrentWebviewWindow } from "@tauri-apps/api/webviewWindow";
import { langShort } from "../lib/lang";
import { shortModelLabel } from "../lib/models";
import type {
  Meeting,
  OverlayHydratePayload,
  Segment,
  SegmentSpeakerUpdatedPayload,
  ServerReadyPayload,
  ServerStatusPayload,
  SettingsView,
} from "../lib/types";

interface TimedSegment extends Segment {
  _updatedAt: number;
}

interface PendingEntry {
  seg: Segment;
  updatedAt: number;
}

const MAX_STORED_SEGMENTS = 6;
const PENDING_STALE_MS = 6_000;
const CAPTION_IDLE_FADE_MS = 18_000;
const MIN_FONT_SIZE = 12;
const MAX_FONT_SIZE = 64;
const MIN_OVERLAY_W = 320;
const MIN_OVERLAY_H = 96;
const MAX_OVERLAY_W = 1920;
const MAX_OVERLAY_H = 720;

export function Overlay() {
  const [segments, setSegments] = useState<TimedSegment[]>([]);
  const [pendingMap, setPendingMap] = useState<Record<string, PendingEntry>>({});
  const [mode, setMode] = useState<string>("dual");
  const [fontSize, setFontSize] = useState<number>(24);
  const [locked, setLocked] = useState<boolean>(true);
  const [targetLang, setTargetLang] = useState<string>("English");
  const [running, setRunning] = useState<boolean>(false);
  const [paused, setPaused] = useState<boolean>(false);
  const [isPrivate, setIsPrivate] = useState<boolean>(true);
  const [serverState, setServerState] = useState<string>("idle");
  const [activeModel, setActiveModel] = useState<string>("");
  const [lastActivityAt, setLastActivityAt] = useState<number>(0);
  const [nowTick, setNowTick] = useState<number>(() => Date.now());
  const [linesHeight, setLinesHeight] = useState<number>(170);

  const linesRef = useRef<HTMLDivElement>(null);
  const lockedRef = useRef<boolean>(locked);
  lockedRef.current = locked;
  const stopClearTimerRef = useRef<number | null>(null);

  // Track container height so caption count fits cleanly without top-slicing.
  // Re-attach whenever overlay switches between hidden ("off") and visible modes.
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

  // StrictMode-safe Tauri event subscriptions + initial hydration.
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
        if (s.overlay_font_size) {
          setFontSize(Math.max(MIN_FONT_SIZE, Math.min(MAX_FONT_SIZE, s.overlay_font_size)));
        }
        if (typeof s.overlay_locked === "boolean") setLocked(s.overlay_locked);
        if (s.target_language) setTargetLang(s.target_language);
        setIsPrivate(!!s.is_fully_private);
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

    invoke<boolean>("is_paused")
      .then((p) => {
        if (!cancelled) setPaused(!!p);
      })
      .catch(() => {});

    register(
      listen<Segment>("segment:pending", (e) => {
        const seg = e.payload;
        if (!seg.dutch?.trim()) return;
        const ch = seg.channel || "default";
        const now = Date.now();
        setPendingMap((prev) => ({
          ...prev,
          [ch]: { seg, updatedAt: now },
        }));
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
            if (entry.seg.id === seg.id || k === ch) {
              changed = true;
            } else {
              next[k] = entry;
            }
          }
          return changed ? next : prev;
        });
        setSegments((prev) => {
          const item: TimedSegment = { ...seg, _updatedAt: now };
          const idx = prev.findIndex((s) => s.id === seg.id);
          let next =
            idx >= 0 ? prev.map((s, i) => (i === idx ? item : s)) : [...prev, item];
          if (next.length > MAX_STORED_SEGMENTS) {
            next = next.slice(next.length - MAX_STORED_SEGMENTS);
          }
          return next;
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
          setSegments((prev) => {
            let found = false;
            const next = prev.map((s) => {
              if (s.id !== id) return s;
              found = true;
              return {
                ...s,
                english,
                translation_error: !!error && !english,
                _updatedAt: now,
              };
            });
            return found ? next : prev;
          });
          setLastActivityAt(now);
        },
      ),
    );

    register(
      listen<{ id: string }>("segment:retract", (e) => {
        const id = e.payload.id;
        setPendingMap((prev) => {
          let changed = false;
          const next: Record<string, PendingEntry> = {};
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
        setSegments((prev) => {
          let changed = false;
          const next = prev.map((s) => {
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
          return changed ? next : prev;
        });
      }),
    );

    // Fallback sync if a full meeting:update is emitted (e.g. speaker relabel).
    register(
      listen<Meeting>("meeting:update", (e) => {
        const byId = new Map(e.payload.segments.map((s) => [s.id, s]));
        setSegments((prev) => {
          if (prev.length === 0) return prev;
          let changed = false;
          const next = prev.map((s) => {
            const fresh = byId.get(s.id);
            if (!fresh) return s;
            if (
              fresh.speaker === s.speaker &&
              fresh.speaker_color === s.speaker_color &&
              fresh.english === s.english
            ) {
              return s;
            }
            changed = true;
            return { ...fresh, _updatedAt: s._updatedAt };
          });
          return changed ? next : prev;
        });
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
        // Rely on `server:status` ("waking") emitted exclusively for private GPU server
        // so Deepgram cloud mode never flashes "Waking GPU…".
        setServerState("idle");
        setLastActivityAt(Date.now());
      }),
    );

    register(
      listen<unknown>("meeting:stopped", () => {
        setRunning(false);
        setPaused(false);
        setPendingMap({});
        setServerState("idle");
        if (stopClearTimerRef.current) {
          window.clearTimeout(stopClearTimerRef.current);
        }
        // Let the final line linger briefly (~4s) then clear completely so no stale text sticks.
        stopClearTimerRef.current = window.setTimeout(() => {
          stopClearTimerRef.current = null;
          setSegments([]);
          setLastActivityAt(0);
        }, 4_000);
      }),
    );

    register(
      listen<{ paused: boolean }>("meeting:paused", (e) => {
        setPaused(e.payload.paused);
        if (e.payload.paused) {
          setPendingMap({});
        }
      }),
    );

    register(
      listen<ServerReadyPayload>("server:ready", (e) => {
        if (e.payload.stt_loaded !== false) setServerState("ready");
        if (e.payload.stt_preset || e.payload.stt_model) {
          setActiveModel(e.payload.stt_preset || e.payload.stt_model);
        }
      }),
    );

    register(
      listen<ServerStatusPayload>("server:status", (e) => {
        setServerState((prev) => {
          if (
            e.payload.state === "connected" &&
            (prev === "waking" || prev === "downloading")
          ) {
            return prev;
          }
          return prev === e.payload.state ? prev : e.payload.state;
        });
        if (e.payload.stt_preset || e.payload.stt_model) {
          const nextModel = e.payload.stt_preset || e.payload.stt_model || "";
          setActiveModel((prev) => (prev === nextModel ? prev : nextModel));
        }
      }),
    );

    register(
      listen<{ preset: string; model: string }>("server:model", (e) => {
        const nextModel = e.payload.preset || e.payload.model || "";
        if (nextModel) {
          setActiveModel((prev) => (prev === nextModel ? prev : nextModel));
        }
      }),
    );

    register(
      listen<{ mode: string }>("overlay:mode", (e) => {
        setMode(e.payload.mode);
      }),
    );

    register(
      listen<{ font_size: number; locked: boolean }>("overlay:settings", (e) => {
        if (e.payload.font_size) {
          setFontSize(
            Math.max(MIN_FONT_SIZE, Math.min(MAX_FONT_SIZE, e.payload.font_size)),
          );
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
        setIsPrivate(h.is_private);
        if (!h.running) {
          setSegments([]);
          setPendingMap({});
          setServerState("idle");
          setLastActivityAt(0);
        } else {
          const finals = h.segments
            .filter((s) => s.is_final)
            .slice(-MAX_STORED_SEGMENTS)
            .map((s) => ({ ...s, _updatedAt: now }));
          setSegments(finals);
          if (finals.length > 0) setLastActivityAt(now);
        }
      }),
    );

    return () => {
      cancelled = true;
      if (stopClearTimerRef.current) {
        window.clearTimeout(stopClearTimerRef.current);
        stopClearTimerRef.current = null;
      }
      unlisteners.forEach((fn) => fn());
    };
  }, []);

  // Periodic 1s timer to expire stale pending utterances (6s) and fade idle captions (18s).
  const hasAnyContent =
    segments.length > 0 || Object.keys(pendingMap).length > 0;
  useEffect(() => {
    if (!hasAnyContent) return;
    const id = window.setInterval(() => {
      const now = Date.now();
      setNowTick(now);
      setPendingMap((prev) => {
        let changed = false;
        const next: Record<string, PendingEntry> = {};
        for (const [k, entry] of Object.entries(prev)) {
          if (now - entry.updatedAt > PENDING_STALE_MS) {
            changed = true;
          } else {
            next[k] = entry;
          }
        }
        return changed ? next : prev;
      });
    }, 1000);
    return () => window.clearInterval(id);
  }, [hasAnyContent]);

  // StrictMode-safe geometry persistence — only saves when overlay is visible & unlocked.
  const saveTimer = useRef<number | null>(null);
  useEffect(() => {
    let cancelled = false;
    const win = getCurrentWebviewWindow();
    const unlisteners: UnlistenFn[] = [];

    const persist = async () => {
      try {
        const visible = await win.isVisible();
        if (!visible) return;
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
      if (lockedRef.current) return;
      if (saveTimer.current) window.clearTimeout(saveTimer.current);
      saveTimer.current = window.setTimeout(persist, 400);
    };

    win
      .onMoved(schedule)
      .then((u) => {
        if (cancelled) u();
        else unlisteners.push(u);
      })
      .catch(() => {});
    win
      .onResized(schedule)
      .then((u) => {
        if (cancelled) u();
        else unlisteners.push(u);
      })
      .catch(() => {});

    return () => {
      cancelled = true;
      unlisteners.forEach((fn) => fn());
      if (saveTimer.current) window.clearTimeout(saveTimer.current);
    };
  }, []);

  // Explicit window drag handler (works on both the drag bar and caption body when unlocked).
  const onStartDrag = useCallback((e: React.MouseEvent) => {
    if (lockedRef.current || e.button !== 0) return;
    const target = e.target as HTMLElement | null;
    if (target?.closest("button, .resize-handle")) return;
    e.preventDefault();
    getCurrentWebviewWindow()
      .startDragging()
      .catch(() => {});
  }, []);

  // Custom pointer-delta resize (Tao's startResizeDragging is NotSupported on macOS).
  const onStartResize = useCallback((e: React.MouseEvent) => {
    if (lockedRef.current || e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();

    const startX = e.screenX;
    const startY = e.screenY;
    const startW = window.innerWidth;
    const startH = window.innerHeight;

    let raf = 0;
    let targetW = startW;
    let targetH = startH;

    const flushResize = () => {
      raf = 0;
      invoke("resize_overlay", { width: targetW, height: targetH }).catch(() => {});
    };

    const onMove = (ev: MouseEvent) => {
      targetW = Math.round(
        Math.max(MIN_OVERLAY_W, Math.min(MAX_OVERLAY_W, startW + (ev.screenX - startX))),
      );
      targetH = Math.round(
        Math.max(MIN_OVERLAY_H, Math.min(MAX_OVERLAY_H, startH + (ev.screenY - startY))),
      );
      if (!raf) raf = window.requestAnimationFrame(flushResize);
    };

    const onUp = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
      window.removeEventListener("blur", onUp);
      if (raf) {
        window.cancelAnimationFrame(raf);
        raf = 0;
      }
      invoke("resize_overlay", { width: targetW, height: targetH }).catch(() => {});
    };

    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    window.addEventListener("blur", onUp);
  }, []);

  const cycleMode = async () => {
    const next = mode === "off" ? "dual" : mode === "dual" ? "en" : "off";
    setMode(next);
    try {
      await invoke("set_overlay_mode", { mode: next });
    } catch {
      /* ignore */
    }
  };

  const bumpFont = async (delta: number) => {
    const next = Math.max(MIN_FONT_SIZE, Math.min(MAX_FONT_SIZE, fontSize + delta));
    setFontSize(next);
    try {
      await invoke("set_overlay_font_size", { size: next });
    } catch {
      /* ignore */
    }
  };

  const resetPosition = async () => {
    try {
      await invoke("reset_overlay_position");
    } catch {
      /* ignore */
    }
  };

  const lockOverlay = async () => {
    setLocked(true);
    try {
      await invoke("set_overlay_locked", { locked: true });
    } catch {
      /* ignore */
    }
  };

  const hideOverlay = async () => {
    setMode("off");
    try {
      await invoke("set_overlay_mode", { mode: "off" });
    } catch {
      /* ignore */
    }
  };

  const pendingList = useMemo(
    () =>
      Object.values(pendingMap)
        .sort((a, b) => a.updatedAt - b.updatedAt)
        .map((p) => p.seg),
    [pendingMap],
  );

  // Dynamically budget how many final segments fit cleanly inside the current overlay height.
  const showNL = mode === "dual";
  const showEN = mode === "dual" || mode === "en";

  const visibleSegments = useMemo(() => {
    if (!showNL && !showEN) return [];
    const perSegPx = (showNL && showEN ? 2.55 : 1.4) * fontSize * 1.38 + 14;
    const totalSlots = Math.max(1, Math.min(4, Math.floor((linesHeight + 8) / perSegPx)));
    if (pendingList.length > 0) {
      const finalSlots =
        totalSlots <= 1 && linesHeight < perSegPx * 1.45 ? 0 : Math.max(1, totalSlots - 1);
      return finalSlots === 0 ? [] : segments.slice(-finalSlots);
    }
    return segments.slice(-totalSlots);
  }, [segments, showNL, showEN, fontSize, linesHeight, pendingList.length]);

  const isIdleFaded =
    locked &&
    pendingList.length === 0 &&
    segments.length > 0 &&
    lastActivityAt > 0 &&
    nowTick - lastActivityAt > CAPTION_IDLE_FADE_MS;

  if (mode === "off") {
    return null;
  }

  const tCode = langShort(targetLang, "EN");
  const modeLabel = mode === "dual" ? `DUAL·${tCode}` : tCode;

  const statusText = (() => {
    if (running && (serverState === "waking" || serverState === "downloading")) {
      const mLabel = activeModel ? ` (${shortModelLabel(activeModel)})` : "";
      return serverState === "downloading"
        ? `Downloading STT model${mLabel}…`
        : `Waking GPU & loading model${mLabel}…`;
    }
    if (running && serverState === "reconnecting") {
      return "Reconnecting to transcription server…";
    }
    if (running && paused) {
      return "Paused";
    }
    if (running) {
      return isPrivate ? "Listening privately…" : "Listening…";
    }
    return !locked
      ? "Drag top bar to reposition · resize bottom-right corner · 🔒 to lock"
      : null;
  })();

  const showStatusLine =
    visibleSegments.length === 0 &&
    pendingList.length === 0 &&
    statusText !== null &&
    (!locked ||
      serverState === "waking" ||
      serverState === "downloading" ||
      serverState === "reconnecting" ||
      paused);

  return (
    <div
      className={`overlay-shell${locked ? " locked" : " unlocked"}`}
      style={{ ["--overlay-font-size" as string]: `${fontSize}px` }}
      onMouseDown={onStartDrag}
    >
      {!locked && (
        <div className="overlay-dragbar">
          <span className="overlay-drag-hint">⠿ Subtitles · Drag to move</span>
          <div
            className="overlay-controls"
            onMouseDown={(e) => e.stopPropagation()}
          >
            <button
              className="ovc-btn"
              title="Cycle subtitles: Dual / Target only / Off"
              onClick={cycleMode}
            >
              🌐 {modeLabel}
            </button>
            <button
              className="ovc-btn"
              title="Smaller text"
              onClick={() => bumpFont(-2)}
              disabled={fontSize <= MIN_FONT_SIZE}
            >
              A−
            </button>
            <button
              className="ovc-btn"
              title="Larger text"
              onClick={() => bumpFont(+2)}
              disabled={fontSize >= MAX_FONT_SIZE}
            >
              A+
            </button>
            <button
              className="ovc-btn"
              title="Reset overlay position & size to bottom center"
              onClick={resetPosition}
            >
              ⌖
            </button>
            <button
              className="ovc-btn ovc-lock"
              title="Lock overlay (click-through)"
              onClick={lockOverlay}
            >
              🔒 Lock
            </button>
            <button
              className="ovc-btn"
              title="Hide subtitles"
              onClick={hideOverlay}
            >
              ✕
            </button>
          </div>
        </div>
      )}

      <div
        ref={linesRef}
        className={`overlay-lines${isIdleFaded ? " idle-faded" : ""}`}
      >
        {showStatusLine && (
          <div className="overlay-line status">
            <div className="line">
              <span className="hl muted">{statusText}</span>
            </div>
          </div>
        )}

        {visibleSegments.map((s) => {
          const spkColor = s.speaker_color || (s.is_self ? "#34d399" : "#58b8ff");
          const sameText =
            !!s.english &&
            s.english.trim().toLowerCase() === s.dutch.trim().toLowerCase();
          const showSourceLine = showNL && !sameText;
          const isTranslating =
            showEN && s.english == null && !s.translation_error;

          return (
            <div key={s.id} className="overlay-line settle">
              {showSourceLine && (
                <div className="line">
                  <span className="hl nl">
                    {s.speaker && (
                      <span className="ov-speaker" style={{ color: spkColor }}>
                        {s.speaker}:{" "}
                      </span>
                    )}
                    {s.dutch}
                  </span>
                </div>
              )}
              {showEN && (
                <div className="line">
                  <span className={`hl ${isTranslating && !showSourceLine ? "pending-src" : "en"}`}>
                    {!showSourceLine && s.speaker && (
                      <span className="ov-speaker" style={{ color: spkColor }}>
                        {s.speaker}:{" "}
                      </span>
                    )}
                    {s.english ? (
                      s.english
                    ) : s.translation_error ? (
                      s.dutch
                    ) : showSourceLine ? (
                      <span className="ov-translating">···</span>
                    ) : (
                      <>
                        <span className="ov-tentative">{s.dutch}</span>
                        <span className="ov-translating"> ···</span>
                      </>
                    )}
                  </span>
                </div>
              )}
            </div>
          );
        })}

        {pendingList.map((p) => {
          const spkColor =
            p.speaker_color || (p.is_self ? "#34d399" : "#58b8ff");
          const stable = p.stable_text || "";
          const full = p.dutch || "";
          const hasSplit =
            stable.length > 0 &&
            full.toLowerCase().startsWith(stable.toLowerCase());
          const stablePart = hasSplit ? full.slice(0, stable.length) : "";
          const tailPart = hasSplit ? full.slice(stable.length) : full;

          return (
            <div key={`pending-${p.channel || p.id}`} className="overlay-line pending">
              <div className="line">
                <span className={`hl ${showNL ? "nl" : "pending-src"}`}>
                  {p.speaker && (
                    <span className="ov-speaker" style={{ color: spkColor }}>
                      {p.speaker}:{" "}
                    </span>
                  )}
                  {stablePart && <span className="ov-stable">{stablePart}</span>}
                  <span className="ov-tentative">{tailPart}</span>
                </span>
              </div>
            </div>
          );
        })}
      </div>

      {!locked && (
        <div
          className="resize-handle"
          title="Drag corner to resize"
          onMouseDown={onStartResize}
        />
      )}
    </div>
  );
}
