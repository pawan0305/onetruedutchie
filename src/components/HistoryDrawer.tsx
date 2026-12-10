import { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/tauri";
import type { MeetingSummaryRow } from "../lib/types";

interface Props {
  rows: MeetingSummaryRow[];
  meetingRunning?: boolean;
  onOpen: (id: string) => void;
  onDelete: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onMerge: (source: string, target: string) => void;
  onClose: () => void;
  onRefresh: () => void;
  onError?: (msg: string) => void;
}

export function HistoryDrawer({
  rows,
  meetingRunning = false,
  onOpen,
  onDelete,
  onRename,
  onMerge,
  onClose,
  onRefresh,
  onError,
}: Props) {
  const [armedDeleteId, setArmedDeleteId] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [editingTagsId, setEditingTagsId] = useState<string | null>(null);
  const [tagsDraft, setTagsDraft] = useState("");
  const [query, setQuery] = useState("");

  // GPU-composited ref-driven drag ghost (ZERO React re-renders per mousemove!).
  const [draggingRow, setDraggingRow] = useState<{
    id: string;
    title: string;
  } | null>(null);
  const [hoverTarget, setHoverTarget] = useState<string | null>(null);
  const ghostRef = useRef<HTMLDivElement>(null);
  const rowsRef = useRef(rows);
  rowsRef.current = rows;
  const hoverTargetRef = useRef<string | null>(null);
  const dragCleanupRef = useRef<(() => void) | null>(null);

  const [pendingMerge, setPendingMerge] = useState<{
    source: string;
    sourceTitle: string;
    target: string;
    targetTitle: string;
  } | null>(null);

  useEffect(() => {
    onRefresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Clean up any active drag listeners on unmount.
  useEffect(() => {
    return () => {
      dragCleanupRef.current?.();
    };
  }, []);

  // Close drawer on Escape (unless inline editing).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && renamingId === null && editingTagsId === null) {
        onClose();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, renamingId, editingTagsId]);

  const startDrag = (
    e: React.MouseEvent<HTMLSpanElement>,
    row: MeetingSummaryRow,
  ) => {
    if (e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    dragCleanupRef.current?.();

    const startX = e.clientX;
    const startY = e.clientY;
    let started = false;
    let raf = 0;
    let lastX = startX;
    let lastY = startY;

    const updateGhostAndTarget = () => {
      raf = 0;
      if (ghostRef.current) {
        ghostRef.current.style.transform = `translate3d(${lastX + 12}px, ${lastY + 12}px, 0)`;
      }
      const el = document.elementFromPoint(lastX, lastY) as HTMLElement | null;
      const li = el?.closest("li[data-meeting-id]") as HTMLElement | null;
      const tid = li?.dataset.meetingId ?? null;
      const nextTarget = tid && tid !== row.id ? tid : null;
      if (nextTarget !== hoverTargetRef.current) {
        hoverTargetRef.current = nextTarget;
        setHoverTarget(nextTarget);
      }
    };

    const onMove = (ev: MouseEvent) => {
      lastX = ev.clientX;
      lastY = ev.clientY;
      if (!started) {
        if (Math.abs(lastX - startX) < 4 && Math.abs(lastY - startY) < 4) {
          return;
        }
        started = true;
        document.body.style.cursor = "grabbing";
        setDraggingRow({ id: row.id, title: row.title });
      }
      if (!raf) raf = window.requestAnimationFrame(updateGhostAndTarget);
    };

    const cleanup = () => {
      document.removeEventListener("mousemove", onMove);
      document.removeEventListener("mouseup", onUp);
      if (raf) {
        window.cancelAnimationFrame(raf);
        raf = 0;
      }
      document.body.style.cursor = "";
      dragCleanupRef.current = null;
      hoverTargetRef.current = null;
      setDraggingRow(null);
      setHoverTarget(null);
    };

    const onUp = (ev: MouseEvent) => {
      const wasStarted = started;
      cleanup();
      if (!wasStarted) return;
      const el = document.elementFromPoint(
        ev.clientX,
        ev.clientY,
      ) as HTMLElement | null;
      const li = el?.closest("li[data-meeting-id]") as HTMLElement | null;
      const tid = li?.dataset.meetingId;
      if (!tid || tid === row.id) return;
      const tgtRow = rowsRef.current.find((x) => x.id === tid);
      setPendingMerge({
        source: row.id,
        sourceTitle: row.title,
        target: tid,
        targetTitle: tgtRow?.title ?? "that meeting",
      });
    };

    dragCleanupRef.current = cleanup;
    document.addEventListener("mousemove", onMove);
    document.addEventListener("mouseup", onUp);
  };

  useEffect(() => {
    if (!armedDeleteId) return;
    const t = window.setTimeout(() => setArmedDeleteId(null), 3000);
    return () => window.clearTimeout(t);
  }, [armedDeleteId]);

  const visible = useMemo(() => {
    const q = query.trim().toLowerCase();
    if (!q) return rows;
    return rows.filter((r) => {
      const inTitle = r.title.toLowerCase().includes(q);
      const inTags = (r.tags ?? []).some((t) => t.toLowerCase().includes(q));
      return inTitle || inTags;
    });
  }, [rows, query]);

  const commitTags = async (id: string) => {
    const tags = tagsDraft
      .split(",")
      .map((s) => s.trim())
      .filter((s) => s.length > 0);
    setEditingTagsId(null);
    try {
      await api.setMeetingTags(id, tags);
      onRefresh();
    } catch (err) {
      onError?.(`tags: ${err}`);
    }
  };

  return (
    <div className="drawer-backdrop" onClick={onClose}>
      {draggingRow && (
        <div
          ref={ghostRef}
          className="drag-ghost"
          style={{ left: 0, top: 0, transform: "translate3d(-9999px, -9999px, 0)" }}
        >
          {draggingRow.title}
        </div>
      )}
      <aside className="drawer" onClick={(e) => e.stopPropagation()}>
        <header className="drawer-header">
          <h2>Meeting history</h2>
          <button onClick={onClose} title="Close (Esc)">
            ✕
          </button>
        </header>
        {meetingRunning && (
          <div className="drawer-live-note">
            Recording in progress — stop the active meeting before opening a past
            meeting.
          </div>
        )}
        <div className="drawer-search">
          <input
            type="text"
            placeholder="Search title or tag…"
            value={query}
            onChange={(e) => setQuery(e.target.value)}
          />
        </div>
        <div className="drawer-hint">
          Grab ⋮⋮ and drop onto another meeting to combine them.
        </div>
        {pendingMerge && (
          <div className="merge-confirm">
            <div className="merge-confirm-text">
              Merge <strong>{pendingMerge.sourceTitle}</strong> into{" "}
              <strong>{pendingMerge.targetTitle}</strong>?{" "}
              <span className="muted">
                Source will be deleted; summary will be cleared.
              </span>
            </div>
            <div className="merge-confirm-actions">
              <button
                className="primary"
                onClick={() => {
                  onMerge(pendingMerge.source, pendingMerge.target);
                  setPendingMerge(null);
                }}
              >
                Merge
              </button>
              <button onClick={() => setPendingMerge(null)}>Cancel</button>
            </div>
          </div>
        )}
        {visible.length === 0 && (
          <div className="empty">
            {rows.length === 0 ? "No saved meetings yet." : "No matches."}
          </div>
        )}
        <ul className="history-list">
          {visible.map((r) => {
            const armed = armedDeleteId === r.id;
            const renaming = renamingId === r.id;
            const editingTags = editingTagsId === r.id;
            const isDragging = draggingRow?.id === r.id;
            const isDropTarget =
              hoverTarget === r.id &&
              draggingRow != null &&
              draggingRow.id !== r.id;
            return (
              <li
                key={r.id}
                data-meeting-id={r.id}
                className={
                  (isDragging ? "history-dragging" : "") +
                  (isDropTarget ? " history-drop-target" : "")
                }
              >
                <span
                  className="drag-handle"
                  title="Drag onto another meeting to combine"
                  onMouseDown={(e) => {
                    if (renaming || editingTags) return;
                    startDrag(e, r);
                  }}
                  onClick={(e) => e.stopPropagation()}
                >
                  ⋮⋮
                </span>
                {renaming ? (
                  <input
                    className="title-input history-rename"
                    autoFocus
                    value={renameDraft}
                    onChange={(e) => setRenameDraft(e.target.value)}
                    onClick={(e) => e.stopPropagation()}
                    onBlur={() => {
                      const v = renameDraft.trim();
                      if (v && v !== r.title) onRename(r.id, v);
                      setRenamingId(null);
                    }}
                    onKeyDown={(e) => {
                      if (e.key === "Enter")
                        (e.target as HTMLInputElement).blur();
                      if (e.key === "Escape") setRenamingId(null);
                    }}
                  />
                ) : (
                  <button
                    className="history-row"
                    disabled={meetingRunning}
                    title={
                      meetingRunning
                        ? "Stop active meeting before opening"
                        : "Open meeting"
                    }
                    onClick={() => onOpen(r.id)}
                  >
                    <div className="history-title">{r.title}</div>
                    <div className="history-meta">
                      {new Date(r.started_at).toLocaleString()} ·{" "}
                      {r.segment_count} segments
                    </div>
                    {editingTags ? (
                      <input
                        className="history-tags-input"
                        autoFocus
                        value={tagsDraft}
                        onChange={(e) => setTagsDraft(e.target.value)}
                        onClick={(e) => e.stopPropagation()}
                        onBlur={() => commitTags(r.id)}
                        onKeyDown={(e) => {
                          e.stopPropagation();
                          if (e.key === "Enter")
                            (e.target as HTMLInputElement).blur();
                          if (e.key === "Escape") setEditingTagsId(null);
                        }}
                        placeholder="tags, comma-separated"
                      />
                    ) : (
                      <div
                        className="history-tags"
                        onClick={(e) => {
                          e.stopPropagation();
                          setTagsDraft((r.tags ?? []).join(", "));
                          setEditingTagsId(r.id);
                        }}
                        title="Click to edit tags"
                      >
                        {(r.tags ?? []).length === 0 ? (
                          <span className="muted">+ tags</span>
                        ) : (
                          (r.tags ?? []).map((t) => (
                            <span key={t} className="tag-pill">
                              {t}
                            </span>
                          ))
                        )}
                      </div>
                    )}
                  </button>
                )}
                <button
                  className="ghost"
                  title="rename"
                  onClick={() => {
                    setArmedDeleteId(null);
                    setRenameDraft(r.title);
                    setRenamingId(r.id);
                  }}
                >
                  ✏︎
                </button>
                <button
                  className="ghost danger"
                  title={armed ? "click again to confirm" : "delete"}
                  onClick={() => {
                    if (armed) {
                      setArmedDeleteId(null);
                      onDelete(r.id);
                    } else {
                      setArmedDeleteId(r.id);
                    }
                  }}
                >
                  {armed ? "delete?" : "🗑"}
                </button>
              </li>
            );
          })}
        </ul>
      </aside>
    </div>
  );
}
