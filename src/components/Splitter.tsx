import { useEffect, useRef } from "react";

interface Props {
  onResize: (newLeftPaneWidthPx: number) => void;
  leftPaneRef: React.RefObject<HTMLDivElement | null>;
  minPx?: number;
  maxPx?: number;
}

/**
 * 120fps pane splitter: mutates the DOM pane width directly inside
 * requestAnimationFrame during drag and commits to React state / localStorage
 * only on mouseup, eliminating layout jank while resizing.
 */
export function Splitter({ onResize, leftPaneRef, minPx = 220, maxPx = 1200 }: Props) {
  const dragging = useRef(false);
  const lastWidth = useRef<number | null>(null);
  const rafRef = useRef<number>(0);

  useEffect(() => {
    const onMove = (e: MouseEvent) => {
      if (!dragging.current) return;
      const el = leftPaneRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      const w = Math.round(Math.max(minPx, Math.min(maxPx, e.clientX - rect.left)));
      lastWidth.current = w;
      if (!rafRef.current) {
        rafRef.current = window.requestAnimationFrame(() => {
          rafRef.current = 0;
          if (leftPaneRef.current && lastWidth.current !== null) {
            leftPaneRef.current.style.flex = `0 0 ${lastWidth.current}px`;
          }
        });
      }
    };
    const onUp = () => {
      if (!dragging.current) return;
      dragging.current = false;
      if (rafRef.current) {
        window.cancelAnimationFrame(rafRef.current);
        rafRef.current = 0;
      }
      document.body.style.cursor = "";
      document.body.style.userSelect = "";
      if (lastWidth.current !== null) {
        onResize(lastWidth.current);
        lastWidth.current = null;
      }
    };
    window.addEventListener("mousemove", onMove);
    window.addEventListener("mouseup", onUp);
    return () => {
      if (rafRef.current) window.cancelAnimationFrame(rafRef.current);
      window.removeEventListener("mousemove", onMove);
      window.removeEventListener("mouseup", onUp);
    };
  }, [onResize, leftPaneRef, minPx, maxPx]);

  return (
    <div
      className="splitter"
      onMouseDown={(e) => {
        e.preventDefault();
        dragging.current = true;
        document.body.style.cursor = "col-resize";
        document.body.style.userSelect = "none";
      }}
    />
  );
}
