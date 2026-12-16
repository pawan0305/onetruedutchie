import { memo, useEffect, useRef } from "react";
import { on } from "../lib/tauri";

interface Props {
  active: boolean;
  /** When true, only render the single Mic meter (e.g. during voice enrollment). */
  micOnly?: boolean;
  /** When true, microphone input is muted (M bar forced to 0 and visually dimmed). */
  micMuted?: boolean;
}

/**
 * Self-contained GPU-composited VU meter that subscribes directly to `audio:level`
 * and mutates `transform: scaleX(...)` via DOM refs — ZERO React re-renders of the
 * parent tree on incoming audio frames.
 */
export const AudioMeter = memo(function AudioMeter({
  active,
  micOnly = false,
  micMuted = false,
}: Props) {
  const micBarRef = useRef<HTMLDivElement>(null);
  const sysBarRef = useRef<HTMLDivElement>(null);
  const micMutedRef = useRef(micMuted);
  micMutedRef.current = micMuted;

  useEffect(() => {
    if (micMuted && micBarRef.current) {
      micBarRef.current.style.transform = "scaleX(0)";
    }
  }, [micMuted]);

  useEffect(() => {
    if (!active) {
      if (micBarRef.current) micBarRef.current.style.transform = "scaleX(0)";
      if (sysBarRef.current) sysBarRef.current.style.transform = "scaleX(0)";
      return;
    }

    let cancelled = false;
    let unlisten: (() => void) | null = null;
    let raf = 0;
    let latestMic = 0;
    let latestSys = 0;

    const paint = () => {
      raf = 0;
      if (cancelled) return;
      const m = micMutedRef.current
        ? 0
        : Math.min(1, Math.sqrt(Math.max(0, latestMic)) * 1.45);
      const s = Math.min(1, Math.sqrt(Math.max(0, latestSys)) * 1.45);
      if (micBarRef.current) micBarRef.current.style.transform = `scaleX(${m.toFixed(3)})`;
      if (sysBarRef.current) sysBarRef.current.style.transform = `scaleX(${s.toFixed(3)})`;
    };

    on("audio:level", (lvl) => {
      if (cancelled) return;
      latestMic = lvl.mic;
      latestSys = lvl.sys;
      if (!raf) raf = window.requestAnimationFrame(paint);
    })
      .then((fn) => {
        if (cancelled) fn();
        else unlisten = fn;
      })
      .catch(() => {});

    return () => {
      cancelled = true;
      if (raf) window.cancelAnimationFrame(raf);
      if (unlisten) unlisten();
    };
  }, [active]);

  return (
    <div
      className={`vu-meters${micOnly ? " vu-single" : ""}`}
      title={
        micMuted
          ? "Mic muted · System audio active"
          : "Live audio input levels (Mic / System)"
      }
    >
      <div className={`vu-row${micMuted ? " vu-row-muted" : ""}`}>
        <span className="vu-label">M</span>
        <div className="vu-track">
          <div ref={micBarRef} className="vu-fill vu-mic" />
        </div>
      </div>
      {!micOnly && (
        <div className="vu-row">
          <span className="vu-label">S</span>
          <div className="vu-track">
            <div ref={sysBarRef} className="vu-fill vu-sys" />
          </div>
        </div>
      )}
    </div>
  );
});
