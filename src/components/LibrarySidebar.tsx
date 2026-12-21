import { memo, useEffect, useMemo, useRef, useState } from "react";
import {
  computeMeetingDurationMs,
  dateGroupLabel,
  formatClock,
  formatDuration,
} from "../lib/format";
import type { MeetingSummaryRow, ServerHealth } from "../lib/types";
import {
  EditIcon,
  ImageIcon,
  SearchIcon,
  TrashIcon,
  UsersIcon,
} from "./Icons";

interface Props {
  rows: MeetingSummaryRow[];
  activeMeetingId: string | null;
  liveMeetingId: string | null;
  serverHealth: ServerHealth | null;
  isPrivate: boolean;
  computeMode: string;
  onSelectMeeting: (id: string) => void;
  onOpenCommandPalette: () => void;
  onOpenSpeakers: () => void;
  onOpenSettings: () => void;
  onRename: (id: string, title: string) => void;
  onDelete: (id: string) => void;
  onMerge: (source: string, target: string) => void;
}

export const LibrarySidebar = memo(function LibrarySidebar({
  rows,
  activeMeetingId,
  liveMeetingId,
  serverHealth,
  isPrivate,
  computeMode,
  onSelectMeeting,
  onOpenCommandPalette,
  onOpenSpeakers,
  onOpenSettings,
  onRename,
  onDelete,
  onMerge,
}: Props) {
  const [speakerFilter, setSpeakerFilter] = useState<string | null>(null);
  const [renamingId, setRenamingId] = useState<string | null>(null);
  const [renameDraft, setRenameDraft] = useState("");
  const [armedDeleteId, setArmedDeleteId] = useState<string | null>(null);
  const [draggingId, setDraggingId] = useState<string | null>(null);
  const [dropTargetId, setDropTargetId] = useState<string | null>(null);
  const [pendingMerge, setPendingMerge] = useState<{
    source: string;
    sourceTitle: string;
    target: string;
    targetTitle: string;
  } | null>(null);

  const dropRef = useRef<string | null>(null);
  const rowsRef = useRef(rows);
  rowsRef.current = rows;

  useEffect(() => {
    if (!armedDeleteId) return;
    const t = window.setTimeout(() => setArmedDeleteId(null), 3000);
    return () => window.clearTimeout(t);
  }, [armedDeleteId]);

  const topSpeakers = useMemo(() => {
    const counts = new Map<string, number>();
    for (const r of rows) {
      for (const sp of r.speakers ?? []) {
        const clean = sp.trim();
        if (!clean || /^Speaker \d+$/i.test(clean)) continue;
        counts.set(clean, (counts.get(clean) ?? 0) + 1);
      }
    }
    return Array.from(counts.entries())
      .sort((a, b) => b[1] - a[1] || a[0].localeCompare(b[0]))
      .slice(0, 6)
      .map(([name]) => name);
  }, [rows]);

  const grouped = useMemo(() => {
    const filtered = speakerFilter
      ? rows.filter((r) => (r.speakers ?? []).includes(speakerFilter))
      : rows;
    const groups: { label: string; items: MeetingSummaryRow[] }[] = [];
    const indexByLabel = new Map<string, number>();
    for (const r of filtered) {
      const label = dateGroupLabel(r.started_at);
      const existing = indexByLabel.get(label);
      if (existing !== undefined) {
        groups[existing].items.push(r);
      } else {
        indexByLabel.set(label, groups.length);
        groups.push({ label, items: [r] });
      }
    }
    return groups;
  }, [rows, speakerFilter]);

  const handleRowPointerDown = (e: React.PointerEvent, row: MeetingSummaryRow) => {
    if (e.button !== 0 || renamingId === row.id) return;
    if ((e.target as HTMLElement).closest("button")) return;
    const startY = e.clientY;
    let started = false;

    const onMove = (ev: PointerEvent) => {
      if (!started && Math.abs(ev.clientY - startY) < 12) return;
      if (!started) {
        started = true;
        setDraggingId(row.id);
      }
      const el = document.elementFromPoint(ev.clientX, ev.clientY) as HTMLElement | null;
      const item = el?.closest("[data-sidebar-meeting]") as HTMLElement | null;
      const tid = item?.dataset.sidebarMeeting ?? null;
      const valid = tid && tid !== row.id ? tid : null;
      if (valid !== dropRef.current) {
        dropRef.current = valid;
        setDropTargetId(valid);
      }
    };

    const cleanup = () => {
      window.removeEventListener("pointermove", onMove);
      window.removeEventListener("pointerup", onUp);
      const targetId = dropRef.current;
      dropRef.current = null;
      setDraggingId(null);
      setDropTargetId(null);
      if (started && targetId) {
        const tgt = rowsRef.current.find((r) => r.id === targetId);
        if (tgt) {
          setPendingMerge({
            source: row.id,
            sourceTitle: row.title,
            target: targetId,
            targetTitle: tgt.title,
          });
        }
      }
    };

    const onUp = () => cleanup();
    window.addEventListener("pointermove", onMove);
    window.addEventListener("pointerup", onUp);
  };

  const statusTone = serverHealth?.ok
    ? "ok"
    : computeMode === "local"
      ? "local"
      : isPrivate
        ? "idle"
        : "cloud";

  const statusLabel =
    computeMode === "local"
      ? "On-Device Ready"
      : serverHealth?.ok
        ? "Private & Ready"
        : isPrivate
          ? "Server Offline"
          : "Cloud Mode";

  return (
    <aside className="sidebar" aria-label="Meeting library">
      <div className="sidebar-top">
        <button
          type="button"
          className="sidebar-search-btn"
          onClick={onOpenCommandPalette}
        >
          <SearchIcon size={13} />
          <span>Search meetings…</span>
          <kbd>⌘K</kbd>
        </button>

        {topSpeakers.length > 0 && (
          <div className="sidebar-speakers" role="tablist" aria-label="Filter by person">
            <button
              type="button"
              className={`sb-chip${speakerFilter === null ? " active" : ""}`}
              onClick={() => setSpeakerFilter(null)}
            >
              All
            </button>
            {topSpeakers.map((name) => (
              <button
                key={name}
                type="button"
                className={`sb-chip${speakerFilter === name ? " active" : ""}`}
                onClick={() =>
                  setSpeakerFilter((cur) => (cur === name ? null : name))
                }
              >
                {name.split(" ")[0]}
              </button>
            ))}
          </div>
        )}
      </div>

      {pendingMerge && (
        <div className="sidebar-merge-banner">
          <div className="sb-merge-text">
            Merge <strong>{pendingMerge.sourceTitle}</strong> into{" "}
            <strong>{pendingMerge.targetTitle}</strong>?
          </div>
          <div className="sb-merge-actions">
            <button
              type="button"
              className="btn-accent-xs"
              onClick={() => {
                onMerge(pendingMerge.source, pendingMerge.target);
                setPendingMerge(null);
              }}
            >
              Merge
            </button>
            <button
              type="button"
              className="btn-ghost-xs"
              onClick={() => setPendingMerge(null)}
            >
              Cancel
            </button>
          </div>
        </div>
      )}

      <div className="sidebar-list scroll">
        {grouped.length === 0 ? (
          <div className="sidebar-empty">
            {rows.length === 0
              ? "Your recordings appear here."
              : "No meetings match this filter."}
          </div>
        ) : (
          grouped.map((g) => (
            <div key={g.label} className="sb-group">
              <div className="sb-group-label">{g.label}</div>
              {g.items.map((r) => {
                const isActive = r.id === activeMeetingId;
                const isLive = r.id === liveMeetingId;
                const dur = formatDuration(computeMeetingDurationMs(r));
                const namedSpeakers = (r.speakers ?? []).filter(
                  (s) => s && !/^Speaker \d+$/i.test(s),
                );
                const metaParts = [formatClock(r.started_at)];
                if (dur) metaParts.push(dur);
                else if (isLive) metaParts.push("Live");

                return (
                  <div
                    key={r.id}
                    data-sidebar-meeting={r.id}
                    className={`sb-item${isActive ? " active" : ""}${
                      draggingId === r.id ? " dragging" : ""
                    }${dropTargetId === r.id ? " drop-target" : ""}`}
                    onPointerDown={(e) => handleRowPointerDown(e, r)}
                  >
                    {renamingId === r.id ? (
                      <input
                        className="sb-rename-input"
                        autoFocus
                        value={renameDraft}
                        onChange={(e) => setRenameDraft(e.target.value)}
                        onBlur={() => {
                          const v = renameDraft.trim();
                          if (v && v !== r.title) onRename(r.id, v);
                          setRenamingId(null);
                        }}
                        onKeyDown={(e) => {
                          if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                          if (e.key === "Escape") setRenamingId(null);
                        }}
                      />
                    ) : (
                      <button
                        type="button"
                        className="sb-item-btn"
                        onClick={() => onSelectMeeting(r.id)}
                      >
                        <div className="sb-item-title-row">
                          {isLive && <span className="sb-live-dot" />}
                          <span className="sb-item-title">{r.title}</span>
                          {r.has_slides && (
                            <ImageIcon size={11} className="sb-subtle-icon" />
                          )}
                        </div>
                        <div className="sb-item-meta">
                          <span>{metaParts.join(" · ")}</span>
                          {namedSpeakers.length > 0 && (
                            <span className="sb-item-speakers">
                              · {namedSpeakers.slice(0, 2).join(", ")}
                              {namedSpeakers.length > 2
                                ? ` +${namedSpeakers.length - 2}`
                                : ""}
                            </span>
                          )}
                        </div>
                      </button>
                    )}

                    {renamingId !== r.id && !isLive && (
                      <div className="sb-item-actions">
                        <button
                          type="button"
                          className="sb-action-icon"
                          title="Rename"
                          onClick={(e) => {
                            e.stopPropagation();
                            setRenameDraft(r.title);
                            setRenamingId(r.id);
                          }}
                        >
                          <EditIcon size={12} />
                        </button>
                        <button
                          type="button"
                          className={`sb-action-icon${armedDeleteId === r.id ? " danger-armed" : ""}`}
                          title={armedDeleteId === r.id ? "Click again to delete" : "Delete"}
                          onClick={(e) => {
                            e.stopPropagation();
                            if (armedDeleteId === r.id) {
                              setArmedDeleteId(null);
                              onDelete(r.id);
                            } else {
                              setArmedDeleteId(r.id);
                            }
                          }}
                        >
                          <TrashIcon size={12} />
                        </button>
                      </div>
                    )}
                  </div>
                );
              })}
            </div>
          ))
        )}
      </div>

      <footer className="sidebar-footer">
        <button
          type="button"
          className="sb-footer-status"
          onClick={onOpenSettings}
          title="Open Settings"
        >
          <span className={`sb-status-dot ${statusTone}`} />
          <span>{statusLabel}</span>
        </button>
        <button
          type="button"
          className="icon-ghost"
          onClick={onOpenSpeakers}
          title="Voices & Profiles"
        >
          <UsersIcon size={14} />
        </button>
      </footer>
    </aside>
  );
});
