import { useEffect, useState } from "react";
import { formatOffsetMs } from "../lib/format";
import type { MeetingSlide } from "../lib/types";
import { CloseIcon, TrashIcon } from "./Icons";

interface Props {
  slide: MeetingSlide;
  onDelete?: (slide: MeetingSlide) => Promise<void> | void;
  onClose: () => void;
}

export function SlidePreviewModal({ slide, onDelete, onClose }: Props) {
  const [deleting, setDeleting] = useState(false);

  useEffect(() => {
    setDeleting(false);
  }, [slide.id]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const handleDelete = async () => {
    if (!onDelete || deleting) return;
    setDeleting(true);
    try {
      await onDelete(slide);
    } finally {
      setDeleting(false);
    }
  };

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
        {onDelete && (
          <div className="modal-foot slide-modal-foot">
            <button
              type="button"
              className="btn-ghost-xs slide-delete-btn"
              disabled={deleting}
              onClick={handleDelete}
            >
              <TrashIcon size={12} />
              <span>{deleting ? "Deleting…" : "Delete slide"}</span>
            </button>
            <button type="button" className="btn-ghost-sm" onClick={onClose}>
              Close
            </button>
          </div>
        )}
      </div>
    </div>
  );
}
