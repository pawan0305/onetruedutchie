import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api } from "../lib/tauri";
import type { Segment, SpeakerProfile } from "../lib/types";

interface Props {
  segments: Segment[];
  pending: Segment | null;
  running: boolean;
  meetingId?: string;
  showEnglish?: boolean;
  sourceLabel?: string;
  targetLabel?: string;
  knownSpeakers: SpeakerProfile[];
  searchTrigger?: number;
  onSpeakerAssigned?: () => void;
  onError?: (msg: string) => void;
  onCollapse?: () => void;
}

function fmtTime(iso: string): string {
  const d = new Date(iso);
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  return `${hh}:${mm}:${ss}`;
}

function buildSourceTranscript(segments: Segment[]): string {
  return segments
    .filter((s) => s.is_final)
    .map((s) => {
      const txt = s.dutch.trim();
      if (!txt) return "";
      return s.speaker ? `${s.speaker}: ${txt}` : txt;
    })
    .filter((line) => line.length > 0)
    .join("\n");
}

function buildTargetTranscript(segments: Segment[]): string {
  return segments
    .filter((s) => s.is_final)
    .map((s) => {
      const txt = (s.english ?? s.dutch).trim();
      if (!txt) return "";
      return s.speaker ? `${s.speaker}: ${txt}` : txt;
    })
    .filter((line) => line.length > 0)
    .join("\n");
}

function highlightMatch(text: string, query: string): React.ReactNode {
  if (!query) return text;
  const lower = text.toLowerCase();
  const q = query.toLowerCase();
  const idx = lower.indexOf(q);
  if (idx === -1) return text;
  return (
    <>
      {text.slice(0, idx)}
      <mark className="search-hl">{text.slice(idx, idx + query.length)}</mark>
      {text.slice(idx + query.length)}
    </>
  );
}

interface SegmentRowProps {
  seg: Segment;
  groupedWithPrev: boolean;
  showEnglish: boolean;
  sourceLabel: string;
  targetLabel: string;
  searchQuery: string;
  onClickSpeaker: (seg: Segment, anchor: DOMRect) => void;
}

/**
 * Memoized segment row — finalized rows NEVER re-render when new live interims
 * or later segments arrive, eliminating jank even in 2,000+ segment meetings.
 */
const SegmentRow = memo(function SegmentRow({
  seg,
  groupedWithPrev,
  showEnglish,
  sourceLabel,
  targetLabel,
  searchQuery,
  onClickSpeaker,
}: SegmentRowProps) {
  const color = seg.speaker_color || (seg.is_self ? "#34d399" : "#58b8ff");
  const speakerName = seg.speaker || (seg.is_self ? "You" : "Speaker");
  const isRecognized = !!seg.speaker_profile_id;
  const srcTag = seg.language ? seg.language.toUpperCase() : sourceLabel;
  // Only split into 2 columns when translation is enabled AND differs from the source text
  // (or is still translating). Avoids duplicating identical EN | EN text side-by-side!
  const isTranslatedPair =
    showEnglish &&
    (seg.english === null ||
      seg.english === undefined ||
      seg.english.trim().toLowerCase() !== seg.dutch.trim().toLowerCase());

  return (
    <div
      className={`segment final${groupedWithPrev ? " grouped" : ""}${
        seg.is_self ? " is-self" : ""
      }`}
      style={{ ["--spk-color" as string]: color }}
    >
      {!groupedWithPrev && (
        <div className="segment-header">
          <button
            className="speaker-badge"
            onClick={(e) =>
              onClickSpeaker(seg, e.currentTarget.getBoundingClientRect())
            }
            title={
              isRecognized
                ? `Recognized voiceprint (${Math.round((seg.speaker_confidence ?? 0.85) * 100)}% match) — click to reassign`
                : "Click to name this speaker & remember their voice for future meetings"
            }
          >
            <span className="speaker-dot" style={{ background: color }} />
            <span className="speaker-label">{speakerName}</span>
            {isRecognized && (
              <span className="voiceprint-check" title="Saved voiceprint">
                ✓
              </span>
            )}
          </button>
          <span className="segment-meta">
            {seg.channel === "mic" ? "mic" : seg.channel === "sys" ? "call" : ""}
            {isTranslatedPair
              ? ` · ${srcTag} → ${targetLabel}`
              : seg.language
                ? ` · ${srcTag}`
                : ""}
          </span>
          <span className="segment-time">{fmtTime(seg.started_at)}</span>
        </div>
      )}
      <div className="segment-body-row">
        {groupedWithPrev && (
          <div className="segment-time-gutter">{fmtTime(seg.started_at)}</div>
        )}
        <div className={`segment-cols${isTranslatedPair ? "" : " single"}`}>
          <div className="col nl">
            {isTranslatedPair && !groupedWithPrev && (
              <div className="lang-label">{srcTag}</div>
            )}
            <div className="text">
              {highlightMatch(seg.dutch, searchQuery)}
            </div>
          </div>
          {isTranslatedPair && (
            <div className="col en">
              {!groupedWithPrev && (
                <div className="lang-label">{targetLabel}</div>
              )}
              <div className="text">
                {seg.english ? (
                  highlightMatch(seg.english, searchQuery)
                ) : (
                  <span className="translating-shimmer">translating…</span>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
});

/** Isolated live pending utterance block — renders confirmed prefix solid & tentative tail gently faded. */
const LivePendingRow = memo(function LivePendingRow({
  pending,
}: {
  pending: Segment;
}) {
  const color = pending.speaker_color || (pending.is_self ? "#34d399" : "#58b8ff");
  const stable = pending.stable_text || "";
  const full = pending.dutch || "";
  const hasSplit =
    stable.length > 0 && full.toLowerCase().startsWith(stable.toLowerCase());
  const stablePart = hasSplit ? full.slice(0, stable.length) : "";
  const tailPart = hasSplit ? full.slice(stable.length) : full;

  return (
    <div
      className="segment pending"
      style={{ ["--spk-color" as string]: color }}
    >
      <div className="segment-header">
        <span className="speaker-badge static">
          <span className="speaker-dot pulse-dot" style={{ background: color }} />
          <span className="speaker-label">
            {pending.speaker || (pending.is_self ? "You" : "Listening…")}
          </span>
        </span>
        <span className="segment-meta">live</span>
      </div>
      <div className="segment-body-row">
        <div className="segment-cols single">
          <div className="col en">
            <div className="text">
              {stablePart && <span className="live-stable">{stablePart}</span>}
              <span className="live-tentative">{tailPart || "…"}</span>
              <span className="live-cursor" />
            </div>
          </div>
        </div>
      </div>
    </div>
  );
});

type CopyKind = "nl" | "en";
type DownloadKind = "raw" | "cleaned" | "json";

export function TranscriptPane({
  segments,
  pending,
  running,
  meetingId,
  showEnglish = true,
  sourceLabel = "SRC",
  targetLabel = "EN",
  knownSpeakers,
  searchTrigger = 0,
  onSpeakerAssigned,
  onError,
  onCollapse,
}: Props) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const stickToBottomRef = useRef(true);

  const [copied, setCopied] = useState<CopyKind | null>(null);
  const [downloading, setDownloading] = useState<DownloadKind | null>(null);
  const [toast, setToast] = useState<string | null>(null);
  const [atBottom, setAtBottom] = useState(true);
  const [unreadCount, setUnreadCount] = useState(0);

  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const [speakerFilter, setSpeakerFilter] = useState<string | null>(null);

  // Speaker labeling popover state
  const [popover, setPopover] = useState<{
    seg: Segment;
    top: number;
    left: number;
  } | null>(null);
  const [popName, setPopName] = useState("");
  const [popApplyCluster, setPopApplyCluster] = useState(true);
  const [popRemember, setPopRemember] = useState(true);
  const [popIsSelf, setPopIsSelf] = useState(false);
  const [popSaving, setPopSaving] = useState(false);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? null : cur));
    }, 4500);
  }, []);

  // Open search on Cmd+F trigger from App.
  useEffect(() => {
    if (searchTrigger > 0) {
      setSearchOpen(true);
      window.setTimeout(() => searchInputRef.current?.focus(), 20);
    }
  }, [searchTrigger]);

  // Reset filters when switching meetings.
  useEffect(() => {
    setSpeakerFilter(null);
    setPopover(null);
    setUnreadCount(0);
    stickToBottomRef.current = true;
    setAtBottom(true);
  }, [meetingId]);

  // Unique speakers present in this meeting (for quick filter chips).
  const meetingSpeakers = useMemo(() => {
    const map = new Map<string, { name: string; color: string; count: number }>();
    for (const s of segments) {
      if (!s.is_final || !s.speaker) continue;
      const prev = map.get(s.speaker);
      if (prev) {
        prev.count += 1;
      } else {
        map.set(s.speaker, {
          name: s.speaker,
          color: s.speaker_color || (s.is_self ? "#34d399" : "#58b8ff"),
          count: 1,
        });
      }
    }
    return Array.from(map.values());
  }, [segments]);

  const filteredSegments = useMemo(() => {
    const q = searchQuery.trim().toLowerCase();
    return segments.filter((s) => {
      if (!s.is_final) return false;
      if (speakerFilter && s.speaker !== speakerFilter) return false;
      if (q) {
        const inSrc = s.dutch.toLowerCase().includes(q);
        const inEn = (s.english ?? "").toLowerCase().includes(q);
        const inSpk = (s.speaker ?? "").toLowerCase().includes(q);
        return inSrc || inEn || inSpk;
      }
      return true;
    });
  }, [segments, speakerFilter, searchQuery]);

  const prevLenRef = useRef(segments.length);
  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const grew = segments.length > prevLenRef.current;
    prevLenRef.current = segments.length;

    if (stickToBottomRef.current) {
      window.requestAnimationFrame(() => {
        if (scrollRef.current && stickToBottomRef.current) {
          scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
        }
      });
    } else if (grew) {
      setUnreadCount((c) => c + 1);
    }
  }, [segments.length, pending?.dutch]);

  const jumpToBottom = () => {
    const el = scrollRef.current;
    if (!el) return;
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
    stickToBottomRef.current = true;
    setAtBottom(true);
    setUnreadCount(0);
  };

  const onScroll = () => {
    const el = scrollRef.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 48;
    stickToBottomRef.current = nearBottom;
    setAtBottom(nearBottom);
    if (nearBottom) setUnreadCount(0);
  };

  const openSpeakerPopover = useCallback((seg: Segment, rect: DOMRect) => {
    const maxLeft = Math.max(12, window.innerWidth - 310);
    const maxTop = Math.max(60, window.innerHeight - 320);
    setPopover({
      seg,
      top: Math.min(rect.bottom + 6, maxTop),
      left: Math.min(rect.left, maxLeft),
    });
    const isAnon = !seg.speaker_profile_id && /^Speaker \d+$/i.test(seg.speaker ?? "");
    setPopName(isAnon ? "" : seg.speaker || "");
    setPopApplyCluster(!!seg.speaker_cluster_id);
    setPopRemember(true);
    setPopIsSelf(!!seg.is_self);
  }, []);

  const submitSpeaker = async (targetProfileId?: string, overrideName?: string) => {
    if (!popover || popSaving) return;
    const nameToUse = (overrideName ?? popName).trim();
    if (!targetProfileId && !nameToUse) return;
    setPopSaving(true);
    try {
      const res = await api.assignSegmentSpeaker({
        meetingId,
        segmentId: popover.seg.id,
        targetProfileId,
        newName: targetProfileId ? undefined : nameToUse,
        isSelf: targetProfileId ? undefined : popIsSelf,
        applyToCluster: popApplyCluster,
        remember: popRemember,
      });
      setPopover(null);
      onSpeakerAssigned?.();
      if (res.learned_samples > 0) {
        showToast(
          `✓ Learned voiceprint for "${res.name}" (${res.learned_samples} samples) — recognized in future meetings`,
        );
      } else {
        showToast(`✓ Updated ${res.updated_count} segment(s) to "${res.name}"`);
      }
    } catch (err) {
      onError?.(`speaker label: ${err}`);
    } finally {
      setPopSaving(false);
    }
  };

  const doCopy = async (kind: CopyKind) => {
    const text =
      kind === "nl"
        ? buildSourceTranscript(filteredSegments)
        : buildTargetTranscript(filteredSegments);
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(kind);
      window.setTimeout(() => setCopied((c) => (c === kind ? null : c)), 1500);
    } catch {
      /* ignore */
    }
  };

  const doDownload = async (kind: DownloadKind) => {
    if (downloading) return;
    setDownloading(kind);
    try {
      const path =
        kind === "raw"
          ? await api.exportRawTranscriptFile(meetingId)
          : kind === "cleaned"
            ? await api.exportCleanedTranslatedTranscriptFile(meetingId)
            : await api.exportMeetingJson(meetingId);
      const display = path.replace(/^\/Users\/[^/]+/, "~");
      showToast(`✓ Saved to ${display}`);
    } catch (err) {
      onError?.(`download ${kind}: ${err}`);
    } finally {
      setDownloading(null);
    }
  };

  const hasFinal = segments.some((s) => s.is_final);

  return (
    <section className="pane transcript-pane">
      <header className="pane-header">
        <div className="pane-header-left">
          <h2>Transcript</h2>
          <span className="pane-count">{filteredSegments.length}</span>
        </div>
        <div className="pane-sub-row">
          <button
            className={`ghost${searchOpen ? " active" : ""}`}
            onClick={() => {
              setSearchOpen((v) => !v);
              if (!searchOpen) {
                window.setTimeout(() => searchInputRef.current?.focus(), 20);
              } else {
                setSearchQuery("");
              }
            }}
            title="Search transcript (⌘F)"
          >
            ⌕
          </button>
          <button
            className="ghost"
            onClick={() => doCopy("nl")}
            disabled={!hasFinal}
            title="Copy source-language transcript"
          >
            {copied === "nl" ? "✓" : `Copy ${sourceLabel}`}
          </button>
          {showEnglish && (
            <button
              className="ghost"
              onClick={() => doCopy("en")}
              disabled={!hasFinal}
              title="Copy translated transcript"
            >
              {copied === "en" ? "✓" : `Copy ${targetLabel}`}
            </button>
          )}
          <button
            className="ghost"
            onClick={() => doDownload("raw")}
            disabled={!hasFinal || downloading !== null}
            title="Download timestamped raw transcript (.txt) to ~/Downloads"
          >
            {downloading === "raw" ? "…" : "↓ Raw"}
          </button>
          <button
            className="ghost"
            onClick={() => doDownload("cleaned")}
            disabled={!hasFinal || downloading !== null}
            title="LLM cleans & translates transcript (.txt) to ~/Downloads"
          >
            {downloading === "cleaned" ? "Cleaning…" : "↓ Cleaned"}
          </button>
          <button
            className="ghost"
            onClick={() => doDownload("json")}
            disabled={!hasFinal || downloading !== null}
            title="Export full meeting backup (.json) to ~/Downloads"
          >
            {downloading === "json" ? "…" : "↓ JSON"}
          </button>
          {onCollapse && (
            <button className="ghost" onClick={onCollapse} title="Collapse pane">
              ◀
            </button>
          )}
        </div>
      </header>

      {(searchOpen || meetingSpeakers.length > 1) && (
        <div className="transcript-toolbar">
          {searchOpen && (
            <div className="search-box">
              <input
                ref={searchInputRef}
                type="text"
                placeholder="Filter transcript text or speaker…"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    setSearchQuery("");
                    setSearchOpen(false);
                  }
                }}
              />
              {searchQuery && (
                <button
                  className="ghost"
                  onClick={() => setSearchQuery("")}
                  title="Clear search"
                >
                  ✕
                </button>
              )}
            </div>
          )}
          {meetingSpeakers.length > 1 && (
            <div className="speaker-filter-bar">
              <button
                className={`filter-chip${speakerFilter === null ? " active" : ""}`}
                onClick={() => setSpeakerFilter(null)}
              >
                All
              </button>
              {meetingSpeakers.map((sp) => (
                <button
                  key={sp.name}
                  className={`filter-chip${speakerFilter === sp.name ? " active" : ""}`}
                  onClick={() =>
                    setSpeakerFilter((cur) => (cur === sp.name ? null : sp.name))
                  }
                >
                  <span
                    className="speaker-dot"
                    style={{ background: sp.color }}
                  />
                  <span>{sp.name}</span>
                  <span className="chip-count">{sp.count}</span>
                </button>
              ))}
            </div>
          )}
        </div>
      )}

      {toast && <div className="pane-toast">{toast}</div>}

      <div className="transcript-scroll-wrap">
        <div className="pane-body scroll" ref={scrollRef} onScroll={onScroll}>
          {filteredSegments.length === 0 && !pending && (
            <div className="empty-state">
              <div className="empty-title">
                {segments.length === 0
                  ? running
                    ? "Listening for speech…"
                    : "Ready to transcribe"
                  : "No matching segments"}
              </div>
              <p className="muted">
                {segments.length === 0
                  ? running
                    ? "Your private GPU server will transcribe, identify speakers, and translate live."
                    : "Press Start (⌘⇧R) to begin live private transcription and translation."
                  : "Try clearing the search query or speaker filter."}
              </p>
            </div>
          )}

          {filteredSegments.map((s, idx) => {
            const prev = idx > 0 ? filteredSegments[idx - 1] : null;
            const sameSpeaker =
              !!prev &&
              !!s.speaker &&
              prev.speaker === s.speaker &&
              Math.abs(
                new Date(s.started_at).getTime() -
                  new Date(prev.started_at).getTime(),
              ) < 45_000;

            return (
              <SegmentRow
                key={s.id}
                seg={s}
                groupedWithPrev={sameSpeaker}
                showEnglish={showEnglish}
                sourceLabel={sourceLabel}
                targetLabel={targetLabel}
                searchQuery={searchQuery.trim()}
                onClickSpeaker={openSpeakerPopover}
              />
            );
          })}

          {running && pending && !speakerFilter && !searchQuery && (
            <LivePendingRow pending={pending} />
          )}
        </div>

        {!atBottom && (
          <button className="jump-live-btn" onClick={jumpToBottom}>
            ↓ Jump to live{unreadCount > 0 ? ` · ${unreadCount} new` : ""}
          </button>
        )}
      </div>

      {popover && (
        <div
          className="popover-backdrop"
          onClick={() => setPopover(null)}
        >
          <div
            className="speaker-popover"
            style={{ top: popover.top, left: popover.left }}
            onClick={(e) => e.stopPropagation()}
          >
            <div className="popover-title">Identify Speaker</div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                submitSpeaker();
              }}
            >
              <input
                type="text"
                autoFocus
                placeholder="Type speaker name (e.g. Klaas)…"
                value={popName}
                onChange={(e) => setPopName(e.target.value)}
                disabled={popSaving}
              />

              {knownSpeakers.length > 0 && (
                <div className="known-speakers-list">
                  <div className="popover-sub">Or pick a remembered voice:</div>
                  <div className="known-chips">
                    {knownSpeakers.map((ks) => (
                      <button
                        key={ks.id}
                        type="button"
                        className="known-chip"
                        disabled={popSaving}
                        onClick={() => submitSpeaker(ks.id, ks.name)}
                      >
                        <span
                          className="speaker-dot"
                          style={{ background: ks.color }}
                        />
                        <span>{ks.name}</span>
                        {ks.is_self && <span className="pill-tiny">You</span>}
                      </button>
                    ))}
                  </div>
                </div>
              )}

              <div className="popover-checks">
                {popover.seg.speaker_cluster_id && (
                  <label className="inline-check">
                    <input
                      type="checkbox"
                      checked={popApplyCluster}
                      onChange={(e) => setPopApplyCluster(e.target.checked)}
                    />
                    <span>Apply to all segments from this voice</span>
                  </label>
                )}
                <label className="inline-check">
                  <input
                    type="checkbox"
                    checked={popRemember}
                    onChange={(e) => setPopRemember(e.target.checked)}
                  />
                  <span>Remember voiceprint for future meetings</span>
                </label>
                <label className="inline-check">
                  <input
                    type="checkbox"
                    checked={popIsSelf}
                    onChange={(e) => setPopIsSelf(e.target.checked)}
                  />
                  <span>This is me (You)</span>
                </label>
              </div>

              <div className="popover-actions">
                <button type="button" onClick={() => setPopover(null)}>
                  Cancel
                </button>
                <button
                  type="submit"
                  className="primary"
                  disabled={popSaving || !popName.trim()}
                >
                  {popSaving ? "Learning…" : "Save & Learn"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}
    </section>
  );
}
