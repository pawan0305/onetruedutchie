import { useEffect, useMemo, useRef, useState } from "react";
import { computeMeetingDurationMs, formatClock, formatDuration } from "../lib/format";
import type { MeetingSummaryRow } from "../lib/types";
import { CloseIcon, MergeIcon, SearchIcon } from "./Icons";

interface Props {
  source: MeetingSummaryRow;
  rows: MeetingSummaryRow[];
  liveMeetingId: string | null;
  onConfirm: (sourceId: string, targetId: string) => Promise<void> | void;
  onClose: () => void;
}

export function MergeMeetingModal({
  source,
  rows,
  liveMeetingId,
  onConfirm,
  onClose,
}: Props) {
  const [query, setQuery] = useState("");
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [merging, setMerging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);

  useEffect(() => {
    window.setTimeout(() => inputRef.current?.focus(), 15);
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const candidates = useMemo(() => {
    const q = query.trim().toLowerCase();
    return rows.filter((r) => {
      if (r.id === source.id || r.id === liveMeetingId) return false;
      if (!q) return true;
      const inTitle = r.title.toLowerCase().includes(q);
      const inSpeakers = (r.speakers ?? []).some((s) => s.toLowerCase().includes(q));
      const inTags = (r.tags ?? []).some((t) => t.toLowerCase().includes(q));
      return inTitle || inSpeakers || inTags;
    });
  }, [rows, source.id, liveMeetingId, query]);

  const selected = useMemo(
    () => candidates.find((c) => c.id === selectedId) ?? null,
    [candidates, selectedId],
  );

  const handleConfirm = async () => {
    if (!selected || merging) return;
    setMerging(true);
    try {
      await onConfirm(source.id, selected.id);
      onClose();
    } finally {
      setMerging(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-v2 merge-modal"
        role="dialog"
        aria-modal="true"
        aria-label="Merge meeting"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <div className="sr-label-inline">
            <MergeIcon size={15} />
            <h2>Merge meeting into…</h2>
          </div>
          <button type="button" className="icon-ghost" onClick={onClose} aria-label="Close">
            <CloseIcon size={15} />
          </button>
        </div>

        <div className="modal-body" style={{ gap: 12 }}>
          <div className="merge-source-card">
            <span className="merge-kicker">Merging from</span>
            <strong>{source.title}</strong>
            <span className="sr-sub" style={{ margin: 0 }}>
              {new Date(source.started_at).toLocaleDateString(undefined, {
                month: "short",
                day: "numeric",
              })}{" "}
              · {formatClock(source.started_at)}
            </span>
          </div>

          <div className="merge-note">
            Combines transcripts, notes, tags, slides, and key chapters chronologically into the selected meeting. The summary resets so you can generate a fresh recap.
          </div>

          <div className="merge-search-wrap">
            <SearchIcon size={13} />
            <input
              ref={inputRef}
              type="text"
              placeholder="Search target meeting…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
          </div>

          <div className="merge-target-list scroll">
            {candidates.length === 0 ? (
              <div className="palette-empty">No other meetings available.</div>
            ) : (
              candidates.map((r) => {
                const dur = formatDuration(computeMeetingDurationMs(r));
                const active = r.id === selectedId;
                return (
                  <button
                    key={r.id}
                    type="button"
                    className={`merge-target-row${active ? " active" : ""}`}
                    onClick={() => setSelectedId(r.id)}
                  >
                    <div className="merge-target-main">
                      <span className="recent-title">{r.title}</span>
                      <span className="recent-meta">
                        {new Date(r.started_at).toLocaleDateString(undefined, {
                          weekday: "short",
                          month: "short",
                          day: "numeric",
                        })}{" "}
                        · {formatClock(r.started_at)}
                        {dur ? ` · ${dur}` : ""}
                      </span>
                    </div>
                  </button>
                );
              })
            )}
          </div>
        </div>

        <div className="modal-foot" style={{ gap: 8 }}>
          <button type="button" className="btn-ghost-sm" onClick={onClose} disabled={merging}>
            Cancel
          </button>
          <button
            type="button"
            className="btn-accent-sm"
            disabled={!selected || merging}
            onClick={handleConfirm}
          >
            {merging ? "Merging…" : "Merge meetings"}
          </button>
        </div>
      </div>
    </div>
  );
}
