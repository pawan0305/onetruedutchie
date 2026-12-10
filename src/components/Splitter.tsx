import { memo, useEffect, useRef } from "react";

interface Props {
  onResize: (newLeftPaneWidthPx: number) => void;
  onReset?: () => void;
  leftPaneRef: React.RefObject<HTMLDivElement | null>;
  minPx?: number;
  maxPx?: number;
}

/**
 * 120fps pane splitter: attaches global mouse listeners ONLY while dragging,
 * mutates the DOM pane width inside requestAnimationFrame, and commits to
 * React state / localStorage on mouseup. Never re-binds listeners on re-render.
 */
export const Splitter = memo(function Splitter({
  onResize,
  onReset,
  leftPaneRef,
  minPx = 220,
  maxPx = 1200,
}: Props) {
  const onResizeRef = useRef(onResize);
  onResizeRef.current = onResize;

  const cleanupRef = useRef<(() => void) | null>(null);

  useEffect(() => {
    return () => {
      cleanupRef.current?.();
    };
  }, []);

  const handleMouseDown = (e: React.MouseEvent) => {
    if (e.button !== 0) return;
    e.preventDefault();
    cleanupRef.current?.();

    let lastWidth: number | null = null;
    let raf = 0;

    document.body.style.cursor = "col-resize";
    document.body.style.userSelect = "none";

    const onMove = (ev: MouseEvent) => {
      const el = leftPaneRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      lastWidth = Math.round(Math.max(minPx, Math.min(maxPx, ev.clientX - rect.left)));
      if (!raf) {
        raf = window.requestAnimationFrame(() => {
          raf = 0;
          if (leftPaneRef.current && lastWidth !== null) {
            leftPaneRef.current.style.flex = `0 0 ${lastWidth}px`;
          }
        });
      }
    };

    const stopDrag = () => {
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", stopDrag);
      if (raf) {
        window.cancelAnimationFrame(raf);
        raf = 0;
      }
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      cleanupRef.current = null;
      if (lastWidth !== null) {
        onResizeRef.current(lastWidth);
        lastWidth = null;
      }
    };

    cleanupRef.current = stopDrag;
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", stopDrag);
  };

  return (
    <div
      className="splitter"
      title={onReset ? "Drag to resize · double-click to reset" : "Drag to resize"}
      onMouseDown={handleMouseDown}
      onDoubleClick={onReset}
    />
  );
});
