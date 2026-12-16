import React, { useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/tauri";
import type { MeetingSearchHit, MeetingSummaryRow } from "../lib/types";

interface Props {
  rows: MeetingSummaryRow[];
  meetingRunning?: boolean;
  currentMeetingId?: string | null;
  onOpen: (id: string, focusSegmentId?: string | null) => void;
  onDelete: (id: string) => void;
  onRename: (id: string, title: string) => void;
  onMerge: (source: string, target: string) => void;
  onClose: () => void;
  onRefresh: () => void;
  onError?: (msg: string) => void;
}

function highlightQuery(text: string, query: string): React.ReactNode {
  const q = query.trim();
  if (!q) return text;
  const lower = text.toLowerCase();
  const ql = q.toLowerCase();
  let start = 0;
  let idx = lower.indexOf(ql, start);
  if (idx === -1) return text;

  const parts: React.ReactNode[] = [];
  let key = 0;
  while (idx !== -1) {
    if (idx > start) parts.push(text.slice(start, idx));
    parts.push(
      <mark key={key++} className="search-hl">
        {text.slice(idx, idx + q.length)}
      </mark>,
    );
    start = idx + q.length;
    idx = lower.indexOf(ql, start);
  }
  if (start < text.length) parts.push(text.slice(start));
  return parts;
}

export function HistoryDrawer({
  rows,
  meetingRunning = false,
  currentMeetingId = null,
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
  const [selectedSpeaker, setSelectedSpeaker] = useState<string | null>(null);
  const [searchHits, setSearchHits] = useState<MeetingSearchHit[] | null>(null);
  const [searching, setSearching] = useState(false);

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
  const searchSeqRef = useRef(0);
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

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

  // Unique speakers across saved meeting history, sorted by meeting frequency.
  const allSpeakers = useMemo(() => {
    const counts = new Map<string, number>();
    for (const r of rows) {
      for (const sp of r.speakers ?? []) {
        const clean = sp.trim();
        if (!clean) continue;
        counts.set(clean, (counts.get(clean) ?? 0) + 1);
      }
    }
    return Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .map(([name, count]) => ({ name, count }));
  }, [rows]);

  const rowById = useMemo(() => {
    const m = new Map<string, MeetingSummaryRow>();
    for (const r of rows) m.set(r.id, r);
    return m;
  }, [rows]);

  // Debounced cross-meeting full-text search across transcripts, notes & summaries (200ms).
  const trimmedQuery = query.trim();
  const isSearchMode = trimmedQuery.length > 0;

  useEffect(() => {
    if (!isSearchMode) {
      searchSeqRef.current += 1;
      setSearchHits(null);
      setSearching(false);
      return;
    }

    const seq = ++searchSeqRef.current;
    setSearching(true);
    const timer = window.setTimeout(async () => {
      try {
        const hits = await api.searchMeetings(
          trimmedQuery,
          selectedSpeaker ?? undefined,
        );
        if (searchSeqRef.current === seq) {
          setSearchHits(hits);
        }
      } catch (err) {
        if (searchSeqRef.current === seq) {
          setSearchHits([]);
          onErrorRef.current?.(`search meetings: ${err}`);
        }
      } finally {
        if (searchSeqRef.current === seq) {
          setSearching(false);
        }
      }
    }, 200);

    return () => window.clearTimeout(timer);
  }, [isSearchMode, trimmedQuery, selectedSpeaker]);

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

  const visibleRows = useMemo(() => {
    if (!selectedSpeaker) return rows;
    return rows.filter((r) => (r.speakers ?? []).includes(selectedSpeaker));
  }, [rows, selectedSpeaker]);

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
          <div className="drawer-search-input-wrap">
            <input
              type="text"
              placeholder="Search transcripts, summaries, notes & tags…"
              value={query}
              onChange={(e) => setQuery(e.target.value)}
            />
            {searching && <span className="drawer-search-spinner" title="Searching…" />}
            {query && (
              <button
                type="button"
                className="ghost drawer-search-clear"
                onClick={() => setQuery("")}
                title="Clear search"
              >
                ✕
              </button>
            )}
          </div>
          {allSpeakers.length > 0 && (
            <div className="drawer-speaker-bar" aria-label="Filter by speaker">
              <button
                type="button"
                className={`filter-chip${selectedSpeaker === null ? " active" : ""}`}
                onClick={() => setSelectedSpeaker(null)}
              >
                All
              </button>
              {allSpeakers.map((sp) => (
                <button
                  key={sp.name}
                  type="button"
                  className={`filter-chip${selectedSpeaker === sp.name ? " active" : ""}`}
                  onClick={() =>
                    setSelectedSpeaker((cur) => (cur === sp.name ? null : sp.name))
                  }
                >
                  <span>{sp.name}</span>
                  <span className="chip-count">{sp.count}</span>
                </button>
              ))}
            </div>
          )}
        </div>

        {isSearchMode ? (
          <>
            <div className="drawer-hint">
              {searching
                ? "Searching across all saved meetings…"
                : `${searchHits?.length ?? 0} matching meeting${
                    (searchHits?.length ?? 0) === 1 ? "" : "s"
                  }${selectedSpeaker ? ` with ${selectedSpeaker}` : ""} — click to jump to match`}
            </div>
            {!searching && (searchHits?.length ?? 0) === 0 && (
              <div className="empty">No matching transcripts, summaries, or notes.</div>
            )}
            <ul className="history-list search-hit-list">
              {(searchHits ?? []).map((hit) => {
                const rowMeta = rowById.get(hit.meeting_id);
                return (
                  <li key={`${hit.meeting_id}:${hit.matched_segment_id ?? "meta"}`}>
                    <button
                      className="history-row search-hit-row"
                      disabled={meetingRunning && hit.meeting_id !== currentMeetingId}
                      title={
                        meetingRunning && hit.meeting_id !== currentMeetingId
                          ? "Stop active meeting before opening"
                          : hit.matched_segment_id
                            ? "Open meeting & jump straight to matching segment"
                            : "Open meeting"
                      }
                      onClick={() => onOpen(hit.meeting_id, hit.matched_segment_id)}
                    >
                      <div className="history-title-row">
                        <span className="history-title">
                          {highlightQuery(hit.title, trimmedQuery)}
                        </span>
                        {rowMeta?.has_bookmarks && (
                          <span
                            className="history-star"
                            title="Contains bookmarked moments"
                          >
                            ★
                          </span>
                        )}
                        <span className="search-match-pill">
                          {hit.match_count}{" "}
                          {hit.match_count === 1 ? "match" : "matches"}
                        </span>
                      </div>
                      <div className="history-meta search-hit-meta">
                        <span>{new Date(hit.started_at).toLocaleString()}</span>
                        {hit.matched_speaker && (
                          <span className="search-speaker-badge">
                            {hit.matched_speaker}
                          </span>
                        )}
                      </div>
                      {hit.snippet && (
                        <div className="search-hit-snippet">
                          {highlightQuery(hit.snippet, trimmedQuery)}
                        </div>
                      )}
                      {(hit.tags ?? []).length > 0 && (
                        <div className="history-tags">
                          {hit.tags.map((t) => (
                            <span key={t} className="tag-pill">
                              {t}
                            </span>
                          ))}
                        </div>
                      )}
                    </button>
                  </li>
                );
              })}
            </ul>
          </>
        ) : (
          <>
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
            {visibleRows.length === 0 && (
              <div className="empty">
                {rows.length === 0
                  ? "No saved meetings yet."
                  : `No meetings with speaker "${selectedSpeaker}".`}
              </div>
            )}
            <ul className="history-list">
              {visibleRows.map((r) => {
                const armed = armedDeleteId === r.id;
                const renaming = renamingId === r.id;
                const editingTags = editingTagsId === r.id;
                const isDragging = draggingRow?.id === r.id;
                const isDropTarget =
                  hoverTarget === r.id &&
                  draggingRow != null &&
                  draggingRow.id !== r.id;
                const spList = r.speakers ?? [];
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
                        <div className="history-title-row">
                          <span className="history-title">{r.title}</span>
                          {r.has_bookmarks && (
                            <span
                              className="history-star"
                              title="Contains bookmarked moments"
                            >
                              ★
                            </span>
                          )}
                        </div>
                        <div className="history-meta">
                          {new Date(r.started_at).toLocaleString()} ·{" "}
                          {r.segment_count} segments
                          {spList.length > 0 && (
                            <>
                              {" · "}
                              <span className="history-speakers">
                                {spList.slice(0, 3).join(", ")}
                                {spList.length > 3 ? ` +${spList.length - 3}` : ""}
                              </span>
                            </>
                          )}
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
          </>
        )}
      </aside>
    </div>
  );
}
