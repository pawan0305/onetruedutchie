import { useEffect, useRef, useState } from "react";
import { listen, type UnlistenFn } from "@tauri-apps/api/event";
import { api } from "../lib/tauri";
import type {
  DictationLevelPayload,
  DictationMode,
  DictationStatePayload,
} from "../lib/types";

const BAR_WEIGHTS = [0.42, 0.72, 0.96, 1.0, 0.88, 0.64, 0.38];

const INITIAL_STATE: DictationStatePayload = {
  phase: "idle",
  mode: "clean",
  trigger: "both",
  during_meeting: false,
  accessibility_trusted: true,
};

function modeBadge(mode: DictationMode | string): string {
  if (mode === "raw") return "Raw";
  if (mode === "translate") return "EN";
  return "Clean";
}

function truncate(s: string | null | undefined, max: number): string {
  const clean = (s ?? "").trim().replace(/\s+/g, " ");
  if (!clean) return "";
  return clean.length > max ? `${clean.slice(0, max - 1)}…` : clean;
}

export function DictationPill() {
  const [state, setState] = useState<DictationStatePayload>(INITIAL_STATE);
  const barRefs = useRef<(HTMLSpanElement | null)[]>([]);
  const targetLevelRef = useRef(0);
  const smoothLevelRef = useRef(0);
  const phaseRef = useRef(state.phase);

  useEffect(() => {
    phaseRef.current = state.phase;
  }, [state.phase]);

  // Single-mount listeners; rAF waveform runs ONLY while listening (0% CPU when idle/hidden).
  useEffect(() => {
    const unsubs: UnlistenFn[] = [];
    let cancelled = false;
    let sawEvent = false;
    let raf = 0;

    const tick = (now: number) => {
      if (cancelled || phaseRef.current !== "listening") {
        raf = 0;
        smoothLevelRef.current = 0;
        return;
      }
      const goal = Math.max(0.08, targetLevelRef.current);
      const prev = smoothLevelRef.current;
      const alpha = goal > prev ? 0.36 : 0.16;
      const level = prev + (goal - prev) * alpha;
      smoothLevelRef.current = level;

      const t = now * 0.008;
      for (let i = 0; i < BAR_WEIGHTS.length; i++) {
        const el = barRefs.current[i];
        if (!el) continue;
        const ripple = 0.72 + 0.28 * Math.sin(t + i * 0.9);
        const scale = Math.max(0.18, Math.min(1, 0.18 + level * BAR_WEIGHTS[i] * ripple * 0.92));
        el.style.transform = `scaleY(${scale.toFixed(3)})`;
      }
      raf = window.requestAnimationFrame(tick);
    };

    const ensureLoop = () => {
      if (!raf && !cancelled && phaseRef.current === "listening") {
        raf = window.requestAnimationFrame(tick);
      }
    };

    const applyState = (next: DictationStatePayload) => {
      phaseRef.current = next.phase;
      setState(next);
      if (next.phase === "listening") {
        ensureLoop();
      } else {
        targetLevelRef.current = 0;
        if (raf) {
          window.cancelAnimationFrame(raf);
          raf = 0;
        }
        smoothLevelRef.current = 0;
      }
    };

    const register = (p: Promise<UnlistenFn>) => {
      p.then((fn) => {
        if (cancelled) fn();
        else unsubs.push(fn);
      }).catch(() => {});
    };

    register(
      listen<DictationStatePayload>("dictation:state", (e) => {
        sawEvent = true;
        applyState(e.payload);
      }),
    );

    register(
      listen<DictationLevelPayload>("dictation:level", (e) => {
        const raw = Number.isFinite(e.payload.level) ? e.payload.level : 0;
        targetLevelRef.current = Math.max(0, Math.min(1, raw));
      }),
    );

    // Hydrate current state on first mount so early phase transitions are never missed.
    api
      .getDictationState()
      .then((snap) => {
        if (!cancelled && !sawEvent && snap) {
          applyState(snap);
        }
      })
      .catch(() => {});

    return () => {
      cancelled = true;
      if (raf) window.cancelAnimationFrame(raf);
      for (const fn of unsubs) fn();
    };
  }, []);

  const { phase, mode, during_meeting, text, error, accessibility_trusted } = state;
  const preview = truncate(text, 22);
  const showAxHint = phase === "copied" && !accessibility_trusted;

  return (
    <div className="flow-shell" aria-live="polite" aria-atomic="true">
      <div className={`flow-pill ${phase}${showAxHint ? " with-hint" : ""}`}>
        {phase === "listening" && (
          <>
            <span className="flow-dot listening" />
            <div className="flow-wave" aria-hidden="true">
              {BAR_WEIGHTS.map((_, i) => (
                <span
                  key={i}
                  ref={(el) => {
                    barRefs.current[i] = el;
                  }}
                  className="flow-bar"
                />
              ))}
            </div>
            {during_meeting && <span className="flow-badge meeting">Mic muted</span>}
            <span className="flow-badge">{modeBadge(mode)}</span>
          </>
        )}

        {phase === "polishing" && (
          <>
            <span className="flow-spinner" />
            <span className="flow-label">
              {mode === "raw" ? "Transcribing…" : mode === "translate" ? "Translating…" : "Polishing…"}
            </span>
          </>
        )}

        {phase === "pasted" && (
          <>
            <svg className="flow-check" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <polyline points="5 12.5 9.5 17 19 7.5" />
            </svg>
            <span className="flow-label">Pasted</span>
            {preview && <span className="flow-preview">{preview}</span>}
          </>
        )}

        {phase === "copied" && (
          <>
            <svg className="flow-check copied" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth={2.5} strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <polyline points="5 12.5 9.5 17 19 7.5" />
            </svg>
            {showAxHint ? (
              <div className="flow-copied-stack">
                <span className="flow-label">Copied · ⌘V</span>
                <span className="flow-subhint">Grant Accessibility to auto-paste</span>
              </div>
            ) : (
              <span className="flow-label">Copied · ⌘V</span>
            )}
          </>
        )}

        {phase === "error" && (
          <>
            <span className="flow-dot error" />
            <span className="flow-label">{truncate(error, 34) || "Dictation failed"}</span>
          </>
        )}
      </div>
    </div>
  );
}
