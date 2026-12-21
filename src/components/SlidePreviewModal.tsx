import { useEffect } from "react";
import { formatOffsetMs } from "../lib/format";
import type { MeetingSlide } from "../lib/types";
import { CloseIcon } from "./Icons";

interface Props {
  slide: MeetingSlide;
  onClose: () => void;
}

export function SlidePreviewModal({ slide, onClose }: Props) {
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="slide-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Captured slide"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <div>
            <h2>{slide.window_title || "Captured slide"}</h2>
            <span className="sr-sub">{formatOffsetMs(slide.offset_ms)}</span>
          </div>
          <button type="button" className="icon-ghost" onClick={onClose} aria-label="Close">
            <CloseIcon size={15} />
          </button>
        </div>
        {slide.thumb_url && (
          <div className="slide-modal-img-wrap">
            <img src={slide.thumb_url} alt={slide.window_title || "Slide"} />
          </div>
        )}
        {slide.text && (
          <div className="slide-modal-text scroll">{slide.text}</div>
        )}
      </div>
    </div>
  );
}
