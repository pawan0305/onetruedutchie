import React, {
  memo,
  useCallback,
  useDeferredValue,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import { api, on } from "../lib/tauri";
import { shortModelLabel } from "../lib/models";
import type { Segment, SpeakerProfile } from "../lib/types";

interface Props {
  segments: Segment[];
  running: boolean;
  meetingId?: string;
  showEnglish?: boolean;
  sourceLabel?: string;
  targetLabel?: string;
  knownSpeakers: SpeakerProfile[];
  serverConfigured?: boolean;
  searchTrigger?: number;
  highlightSegmentId?: string | null;
  highlightTick?: number;
  serverState?: string;
  serverStatusDetail?: string | null;
  activeModel?: string;
  onSpeakerAssigned?: () => void;
  onToggleBookmark?: (segmentId: string) => Promise<void> | void;
  onSegmentEdited?: (updated: Segment, addedKeyword?: string) => void;
  onReidentifySpeakers?: () => Promise<number>;
  onError?: (msg: string) => void;
  onCollapse?: () => void;
}

const VIRTUAL_THRESHOLD = 150;
const OVERSCAN = 28;
const EST_ROW_HEIGHT = 76;
const PENDING_STALE_MS = 6_000;

/** Bounded cache for ISO timestamp -> { ms, HH:MM:SS } so render loops never allocate Date objects. */
const timeCache = new Map<string, { ms: number; label: string }>();
function parseSegmentTime(iso: string): { ms: number; label: string } {
  const hit = timeCache.get(iso);
  if (hit) return hit;
  const d = new Date(iso);
  const ms = d.getTime();
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const ss = String(d.getSeconds()).padStart(2, "0");
  const entry = {
    ms: Number.isFinite(ms) ? ms : 0,
    label: Number.isFinite(ms) ? `${hh}:${mm}:${ss}` : "--:--:--",
  };
  if (timeCache.size > 6000) timeCache.clear();
  timeCache.set(iso, entry);
  return entry;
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

/** Highlights ALL case-insensitive occurrences of `query` in `text`. */
function highlightMatch(text: string, query: string): React.ReactNode {
  if (!query) return text;
  const lower = text.toLowerCase();
  const q = query.toLowerCase();
  let start = 0;
  let idx = lower.indexOf(q, start);
  if (idx === -1) return text;

  const parts: React.ReactNode[] = [];
  let key = 0;
  while (idx !== -1) {
    if (idx > start) parts.push(text.slice(start, idx));
    parts.push(
      <mark key={key++} className="search-hl">
        {text.slice(idx, idx + query.length)}
      </mark>,
    );
    start = idx + query.length;
    idx = lower.indexOf(q, start);
  }
  if (start < text.length) parts.push(text.slice(start));
  return parts;
}

const STOP_WORDS = new Set([
  "the", "and", "for", "that", "with", "this", "from", "they", "have", "were",
  "been", "just", "will", "what", "when", "your", "about", "would", "there",
  "their", "which", "could", "should", "into", "also", "then", "than", "some",
  "very", "more", "most", "only", "over", "such", "here", "does", "done",
  "van", "het", "een", "dat", "met", "voor", "niet", "ook", "maar", "zijn",
  "naar", "aan", "nog", "wel", "bij", "wat", "die", "als", "dan", "heb",
  "kan", "was", "den", "der", "een", "ons", "onze", "jullie", "deze", "door",
  "over", "waar", "meer", "geen", "heel", "goed", "echt", "dus", "want",
]);

function extractWordTokens(text: string): string[] {
  const matches = text.match(/[\p{L}\p{N}][\p{L}\p{N}'’.-]*/gu) ?? [];
  return matches
    .map((w) => w.replace(/^['’.-]+|['’.-]+$/g, ""))
    .filter((w) => w.length >= 2);
}

/**
 * Detects newly typed or corrected words in an inline transcript edit so we can
 * offer a 1-click "+ Add '<word>' to vocabulary" action.
 */
function detectNewVocabularyWords(
  origDutch: string,
  origEnglish: string | null | undefined,
  nextDutch: string,
  nextEnglish: string,
): string[] {
  const origSet = new Set<string>();
  for (const w of extractWordTokens(origDutch)) origSet.add(w.toLowerCase());
  if (origEnglish) {
    for (const w of extractWordTokens(origEnglish)) origSet.add(w.toLowerCase());
  }

  const candidates: string[] = [];
  const seen = new Set<string>();
  const addCandidate = (term: string) => {
    const key = term.toLowerCase();
    if (seen.has(key) || candidates.length >= 3) return;
    seen.add(key);
    candidates.push(term);
  };

  const nextDutchTokens = extractWordTokens(nextDutch);
  const isProperOrAcronym = (w: string) =>
    /^\p{Lu}/u.test(w) || /[A-Z0-9]{2,}/.test(w);

  // First check for adjacent newly typed capitalized proper nouns (e.g. "Van Dijk").
  for (let i = 0; i < nextDutchTokens.length - 1; i++) {
    const a = nextDutchTokens[i];
    const b = nextDutchTokens[i + 1];
    if (
      !origSet.has(a.toLowerCase()) &&
      !origSet.has(b.toLowerCase()) &&
      /^\p{Lu}/u.test(a) &&
      /^\p{Lu}/u.test(b)
    ) {
      addCandidate(`${a} ${b}`);
    }
  }

  const scan = (tokens: string[]) => {
    for (const w of tokens) {
      const lower = w.toLowerCase();
      if (origSet.has(lower)) continue;
      if (/^\d+$/.test(w)) continue;
      if (!isProperOrAcronym(w) && (w.length < 3 || STOP_WORDS.has(lower))) continue;
      addCandidate(w);
    }
  };

  scan(nextDutchTokens);
  if (nextEnglish && nextEnglish.trim() !== (origEnglish ?? "").trim()) {
    scan(extractWordTokens(nextEnglish));
  }
  return candidates;
}

interface SegmentInlineEditorProps {
  seg: Segment;
  meetingId?: string;
  showEnglishEditor: boolean;
  sourceLabel: string;
  targetLabel: string;
  onCancel: () => void;
  onSaved: (updated: Segment, addedKeyword?: string) => void;
  onError?: (msg: string) => void;
}

const SegmentInlineEditor = memo(function SegmentInlineEditor({
  seg,
  meetingId,
  showEnglishEditor,
  sourceLabel,
  targetLabel,
  onCancel,
  onSaved,
  onError,
}: SegmentInlineEditorProps) {
  const [draftDutch, setDraftDutch] = useState(seg.dutch);
  const [draftEnglish, setDraftEnglish] = useState(seg.english ?? "");
  const [saving, setSaving] = useState(false);

  const vocabCandidates = useMemo(
    () =>
      detectNewVocabularyWords(
        seg.dutch,
        seg.english,
        draftDutch,
        showEnglishEditor ? draftEnglish : "",
      ),
    [seg.dutch, seg.english, draftDutch, draftEnglish, showEnglishEditor],
  );

  const commit = async (addKeyword?: string) => {
    const cleanDutch = draftDutch.trim();
    if (!cleanDutch || saving) return;
    setSaving(true);
    try {
      const sameLangMirror =
        !showEnglishEditor &&
        !!seg.english &&
        seg.english.trim().toLowerCase() === seg.dutch.trim().toLowerCase();
      const cleanEnglish = showEnglishEditor
        ? draftEnglish.trim() || undefined
        : sameLangMirror
          ? cleanDutch
          : undefined;
      const updated = await api.editSegmentText({
        meetingId,
        segmentId: seg.id,
        dutch: cleanDutch,
        english: cleanEnglish,
        addKeyword,
      });
      onSaved(updated, addKeyword);
    } catch (err) {
      onError?.(`edit segment: ${err}`);
    } finally {
      setSaving(false);
    }
  };

  const onKeyDown = (e: React.KeyboardEvent<HTMLTextAreaElement>) => {
    if (e.key === "Escape") {
      e.preventDefault();
      e.stopPropagation();
      onCancel();
    } else if (e.key === "Enter" && !e.shiftKey) {
      e.preventDefault();
      commit();
    }
  };

  return (
    <div className="seg-editor" onClick={(e) => e.stopPropagation()}>
      <div className={`seg-editor-grid${showEnglishEditor ? "" : " single"}`}>
        <div className="seg-editor-col">
          {showEnglishEditor && <div className="lang-label">{sourceLabel}</div>}
          <textarea
            className="seg-edit-input"
            autoFocus
            rows={Math.max(2, Math.min(5, Math.ceil(draftDutch.length / 64)))}
            value={draftDutch}
            onChange={(e) => setDraftDutch(e.target.value)}
            onKeyDown={onKeyDown}
            disabled={saving}
          />
        </div>
        {showEnglishEditor && (
          <div className="seg-editor-col">
            <div className="lang-label">{targetLabel}</div>
            <textarea
              className="seg-edit-input"
              rows={Math.max(2, Math.min(5, Math.ceil(draftEnglish.length / 64)))}
              value={draftEnglish}
              onChange={(e) => setDraftEnglish(e.target.value)}
              onKeyDown={onKeyDown}
              disabled={saving}
              placeholder="Translated text (optional)"
            />
          </div>
        )}
      </div>
      <div className="seg-editor-bar">
        <div className="seg-editor-vocab-row">
          {vocabCandidates.map((word) => (
            <button
              key={word}
              type="button"
              className="seg-vocab-chip"
              disabled={saving || !draftDutch.trim()}
              onClick={() => commit(word)}
              title={`Save edit and add "${word}" to custom STT vocabulary`}
            >
              + Add &ldquo;{word}&rdquo; to vocabulary
            </button>
          ))}
        </div>
        <div className="seg-editor-actions">
          <button type="button" className="ghost" onClick={onCancel} disabled={saving}>
            Cancel
          </button>
          <button
            type="button"
            className="primary"
            onClick={() => commit()}
            disabled={saving || !draftDutch.trim()}
          >
            {saving ? "Saving…" : "Save"}
          </button>
        </div>
      </div>
    </div>
  );
});

interface PreparedRow {
  seg: Segment;
  groupedWithPrev: boolean;
  timeLabel: string;
}

interface SegmentRowProps {
  seg: Segment;
  meetingId?: string;
  groupedWithPrev: boolean;
  timeLabel: string;
  showEnglish: boolean;
  sourceLabel: string;
  targetLabel: string;
  searchQuery: string;
  isEditing: boolean;
  highlighted: boolean;
  onClickSpeaker: (seg: Segment, anchor: DOMRect, groupedWithPrev: boolean) => void;
  onToggleBookmark?: (segmentId: string) => void;
  onStartEdit: (segmentId: string) => void;
  onCancelEdit: () => void;
  onSavedEdit: (updated: Segment, addedKeyword?: string) => void;
  onError?: (msg: string) => void;
  onMeasureHeight?: (id: string, height: number) => void;
}

/**
 * Memoized segment row — finalized rows NEVER re-render when new live interims
 * or later segments arrive, eliminating jank even in 2,000+ segment meetings.
 */
const SegmentRow = memo(function SegmentRow({
  seg,
  meetingId,
  groupedWithPrev,
  timeLabel,
  showEnglish,
  sourceLabel,
  targetLabel,
  searchQuery,
  isEditing,
  highlighted,
  onClickSpeaker,
  onToggleBookmark,
  onStartEdit,
  onCancelEdit,
  onSavedEdit,
  onError,
  onMeasureHeight,
}: SegmentRowProps) {
  const rowRef = useCallback(
    (el: HTMLDivElement | null) => {
      if (el && onMeasureHeight) {
        const h = el.offsetHeight;
        if (h > 0) onMeasureHeight(seg.id, h);
      }
    },
    [onMeasureHeight, seg.id],
  );

  const color = seg.speaker_color || (seg.is_self ? "#34d399" : "#58b8ff");
  const speakerName = seg.speaker || (seg.is_self ? "You" : "Speaker");
  const isRecognized = !!seg.speaker_profile_id;
  const srcTag = seg.language ? seg.language.toUpperCase() : sourceLabel;
  // Only split into 2 columns when translation is enabled AND differs from source
  // (or is still translating without error).
  const isTranslatedPair =
    showEnglish &&
    !seg.translation_error &&
    (seg.english === null ||
      seg.english === undefined ||
      seg.english.trim().toLowerCase() !== seg.dutch.trim().toLowerCase());

  const actionButtons = (
    <div
      className={`segment-actions${groupedWithPrev ? " grouped-actions" : ""}${
        seg.bookmarked ? " has-star" : ""
      }`}
    >
      {!isEditing && (
        <button
          type="button"
          className="seg-icon-btn seg-spk-btn"
          onClick={(e) =>
            onClickSpeaker(
              seg,
              e.currentTarget.getBoundingClientRect(),
              groupedWithPrev,
            )
          }
          title={
            groupedWithPrev
              ? "Split turn here & assign a different speaker"
              : "Reassign or split speaker"
          }
          aria-label="Reassign or split speaker"
        >
          👤
        </button>
      )}
      {!isEditing && (
        <button
          type="button"
          className="seg-icon-btn seg-edit-btn"
          onClick={() => onStartEdit(seg.id)}
          title="Edit text & add new terms to vocabulary"
          aria-label="Edit segment text"
        >
          ✎
        </button>
      )}
      {onToggleBookmark && (
        <button
          type="button"
          className={`seg-icon-btn seg-star-btn${seg.bookmarked ? " starred" : ""}`}
          onClick={() => onToggleBookmark(seg.id)}
          title={seg.bookmarked ? "Remove bookmark (⌘B)" : "Bookmark moment (⌘B)"}
          aria-label={seg.bookmarked ? "Remove bookmark" : "Bookmark moment"}
        >
          {seg.bookmarked ? "★" : "☆"}
        </button>
      )}
    </div>
  );

  return (
    <div
      ref={rowRef}
      data-segment-id={seg.id}
      className={`segment final${groupedWithPrev ? " grouped" : ""}${
        seg.is_self ? " is-self" : ""
      }${seg.bookmarked ? " bookmarked" : ""}${
        highlighted ? " search-jump-highlight" : ""
      }${isEditing ? " editing" : ""}`}
      style={{ ["--spk-color" as string]: color }}
    >
      {!groupedWithPrev && (
        <div className="segment-header">
          <button
            className="speaker-badge"
            onClick={(e) =>
              onClickSpeaker(
                seg,
                e.currentTarget.getBoundingClientRect(),
                false,
              )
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
            {seg.translation_error ? " · translation failed" : ""}
          </span>
          <span className="segment-time">{timeLabel}</span>
          {actionButtons}
        </div>
      )}
      <div className="segment-body-row">
        {groupedWithPrev && (
          <div className="segment-time-gutter">{timeLabel}</div>
        )}
        {isEditing ? (
          <SegmentInlineEditor
            seg={seg}
            meetingId={meetingId}
            showEnglishEditor={isTranslatedPair}
            sourceLabel={srcTag}
            targetLabel={targetLabel}
            onCancel={onCancelEdit}
            onSaved={onSavedEdit}
            onError={onError}
          />
        ) : (
          <div className={`segment-cols${isTranslatedPair ? "" : " single"}`}>
            <div className="col nl">
              {isTranslatedPair && !groupedWithPrev && (
                <div className="lang-label">{srcTag}</div>
              )}
              <div
                className="text editable-text"
                onDoubleClick={() => onStartEdit(seg.id)}
                title="Double-click to edit"
              >
                {highlightMatch(seg.dutch, searchQuery)}
              </div>
            </div>
            {isTranslatedPair && (
              <div className="col en">
                {!groupedWithPrev && (
                  <div className="lang-label">{targetLabel}</div>
                )}
                <div
                  className="text editable-text"
                  onDoubleClick={() => onStartEdit(seg.id)}
                  title="Double-click to edit"
                >
                  {seg.english ? (
                    highlightMatch(seg.english, searchQuery)
                  ) : (
                    <span className="translating-shimmer">translating…</span>
                  )}
                </div>
              </div>
            )}
          </div>
        )}
        {groupedWithPrev && actionButtons}
      </div>
    </div>
  );
});

interface PendingEntry {
  seg: Segment;
  updatedAt: number;
}

/**
 * Self-subscribed live pending utterance block — owns `segment:pending` directly
 * (per-channel map `mic` + `sys` with 6s staleness cleanup) so high-frequency
 * interim ticks cause ZERO re-renders of `App`, `TopBar`, or finalized `SegmentRow`s!
 */
const LivePendingSection = memo(function LivePendingSection({
  running,
  hidden,
  onActivity,
  onHasPendingChange,
}: {
  running: boolean;
  hidden: boolean;
  onActivity: () => void;
  onHasPendingChange: (hasPending: boolean) => void;
}) {
  const [pendingMap, setPendingMap] = useState<Record<string, PendingEntry>>({});
  const onActivityRef = useRef(onActivity);
  onActivityRef.current = onActivity;
  const onHasPendingRef = useRef(onHasPendingChange);
  onHasPendingRef.current = onHasPendingChange;

  useEffect(() => {
    if (!running) {
      setPendingMap({});
      onHasPendingRef.current(false);
      return;
    }

    let cancelled = false;
    const unlisteners: (() => void)[] = [];
    const register = (p: Promise<() => void>) => {
      p.then((fn) => {
        if (cancelled) fn();
        else unlisteners.push(fn);
      }).catch(() => {});
    };

    register(
      on("segment:pending", (seg) => {
        if (cancelled || !seg.dutch?.trim()) return;
        const ch = seg.channel || "default";
        const now = Date.now();
        setPendingMap((prev) => ({
          ...prev,
          [ch]: { seg, updatedAt: now },
        }));
        onActivityRef.current();
      }),
    );

    register(
      on("segment:upsert", (seg) => {
        if (cancelled) return;
        const ch = seg.channel || "default";
        setPendingMap((prev) => {
          let changed = false;
          const next: Record<string, PendingEntry> = {};
          for (const [k, entry] of Object.entries(prev)) {
            if (entry.seg.id === seg.id || k === ch) changed = true;
            else next[k] = entry;
          }
          return changed ? next : prev;
        });
      }),
    );

    register(
      on("segment:retract", ({ id }) => {
        if (cancelled) return;
        setPendingMap((prev) => {
          let changed = false;
          const next: Record<string, PendingEntry> = {};
          for (const [k, entry] of Object.entries(prev)) {
            if (entry.seg.id === id) changed = true;
            else next[k] = entry;
          }
          return changed ? next : prev;
        });
      }),
    );

    register(
      on("meeting:started", () => {
        if (!cancelled) setPendingMap({});
      }),
    );

    register(
      on("meeting:stopped", () => {
        if (!cancelled) setPendingMap({});
      }),
    );

    register(
      on("meeting:paused", ({ paused }) => {
        if (!cancelled && paused) setPendingMap({});
      }),
    );

    return () => {
      cancelled = true;
      unlisteners.forEach((fn) => fn());
    };
  }, [running]);

  const entries = useMemo(
    () => Object.values(pendingMap).sort((a, b) => a.updatedAt - b.updatedAt),
    [pendingMap],
  );

  useEffect(() => {
    onHasPendingRef.current(entries.length > 0);
  }, [entries.length]);

  // Clear stale pending entries automatically after 6s of no updates.
  useEffect(() => {
    if (entries.length === 0) return;
    const id = window.setInterval(() => {
      const now = Date.now();
      setPendingMap((prev) => {
        let changed = false;
        const next: Record<string, PendingEntry> = {};
        for (const [k, entry] of Object.entries(prev)) {
          if (now - entry.updatedAt > PENDING_STALE_MS) changed = true;
          else next[k] = entry;
        }
        return changed ? next : prev;
      });
    }, 1500);
    return () => window.clearInterval(id);
  }, [entries.length]);

  if (!running || hidden || entries.length === 0) return null;

  return (
    <>
      {entries.map(({ seg: pending }) => {
        const color =
          pending.speaker_color || (pending.is_self ? "#34d399" : "#58b8ff");
        const stable = pending.stable_text || "";
        const full = pending.dutch || "";
        const hasSplit =
          stable.length > 0 &&
          full.toLowerCase().startsWith(stable.toLowerCase());
        const stablePart = hasSplit ? full.slice(0, stable.length) : "";
        const tailPart = hasSplit ? full.slice(stable.length) : full;

        return (
          <div
            key={`pending-${pending.channel || pending.id}`}
            className="segment pending"
            style={{ ["--spk-color" as string]: color }}
          >
            <div className="segment-header">
              <span className="speaker-badge static">
                <span
                  className="speaker-dot pulse-dot"
                  style={{ background: color }}
                />
                <span className="speaker-label">
                  {pending.speaker || (pending.is_self ? "You" : "Listening…")}
                </span>
              </span>
              <span className="segment-meta">
                {pending.channel === "mic"
                  ? "mic · live"
                  : pending.channel === "sys"
                    ? "call · live"
                    : "live"}
              </span>
            </div>
            <div className="segment-body-row">
              <div className="segment-cols single">
                <div className="col en">
                  <div className="text">
                    {stablePart && (
                      <span className="live-stable">{stablePart}</span>
                    )}
                    <span className="live-tentative">{tailPart || "…"}</span>
                    <span className="live-cursor" />
                  </div>
                </div>
              </div>
            </div>
          </div>
        );
      })}
    </>
  );
});

type CopyKind = "nl" | "en";
type DownloadKind = "raw" | "cleaned" | "json";

export const TranscriptPane = memo(function TranscriptPane({
  segments,
  running,
  meetingId,
  showEnglish = true,
  sourceLabel = "SRC",
  targetLabel = "EN",
  knownSpeakers,
  serverConfigured = false,
  searchTrigger = 0,
  highlightSegmentId = null,
  highlightTick = 0,
  serverState = "idle",
  serverStatusDetail = null,
  activeModel = "",
  onSpeakerAssigned,
  onToggleBookmark,
  onSegmentEdited,
  onReidentifySpeakers,
  onError,
  onCollapse,
}: Props) {
  const scrollRef = useRef<HTMLDivElement>(null);
  const searchInputRef = useRef<HTMLInputElement>(null);
  const stickToBottomRef = useRef(true);
  const jumpingRef = useRef(false);
  const jumpTimerRef = useRef<number | null>(null);
  const pulseTimerRef = useRef<number | null>(null);
  const pendingJumpIdRef = useRef<string | null>(null);
  const highlightSegmentIdRef = useRef<string | null>(highlightSegmentId);
  highlightSegmentIdRef.current = highlightSegmentId;
  const scrollRafRef = useRef(0);
  const rowHeightsRef = useRef<Map<string, number>>(new Map());

  const [copied, setCopied] = useState<CopyKind | null>(null);
  const [downloading, setDownloading] = useState<DownloadKind | null>(null);
  const [reidentifying, setReidentifying] = useState(false);
  const [toast, setToast] = useState<string | null>(null);
  const [atBottom, setAtBottom] = useState(true);
  const [unreadCount, setUnreadCount] = useState(0);
  const [hasLivePending, setHasLivePending] = useState(false);

  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const deferredQuery = useDeferredValue(searchQuery.trim());
  const [speakerFilter, setSpeakerFilter] = useState<string | null>(null);
  const [starredOnly, setStarredOnly] = useState(false);
  const [editingSegmentId, setEditingSegmentId] = useState<string | null>(null);
  const [pulsingSegmentId, setPulsingSegmentId] = useState<string | null>(null);

  // Virtual window state (active only when preparedRows.length > VIRTUAL_THRESHOLD).
  const [scrollWindow, setScrollWindow] = useState<{ top: number; height: number }>({
    top: 0,
    height: 700,
  });

  // Speaker labeling / split popover state
  const [popover, setPopover] = useState<{
    seg: Segment;
    top: number;
    left: number;
    fromHereCount: number;
    fromHereAllCount: number;
    clusterCount: number;
    isMidTurn: boolean;
  } | null>(null);
  const [popName, setPopName] = useState("");
  const [popScope, setPopScope] = useState<
    "single" | "from_here" | "from_here_all" | "cluster"
  >("cluster");
  const [popRemember, setPopRemember] = useState(true);
  const [popIsSelf, setPopIsSelf] = useState(false);
  const [popSaving, setPopSaving] = useState(false);

  const showToast = useCallback((msg: string) => {
    setToast(msg);
    window.setTimeout(() => {
      setToast((cur) => (cur === msg ? null : cur));
    }, 4500);
  }, []);

  // Close speaker popover on Escape.
  useEffect(() => {
    if (!popover) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setPopover(null);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [popover]);

  // Open search on Cmd+F trigger from App.
  useEffect(() => {
    if (searchTrigger > 0) {
      setSearchOpen(true);
      window.setTimeout(() => searchInputRef.current?.focus(), 20);
    }
  }, [searchTrigger]);

  // Reset filters & height caches ONLY when switching meetings (preserves measured
  // heights when jumping to a search hit inside an already-open virtualized meeting).
  useEffect(() => {
    setSpeakerFilter(null);
    setStarredOnly(false);
    setEditingSegmentId(null);
    setPopover(null);
    setUnreadCount(0);
    jumpingRef.current = false;
    rowHeightsRef.current.clear();
    if (!pendingJumpIdRef.current && !highlightSegmentIdRef.current) {
      stickToBottomRef.current = true;
      setAtBottom(true);
    }
  }, [meetingId]);

  useEffect(() => {
    return () => {
      if (jumpTimerRef.current) window.clearTimeout(jumpTimerRef.current);
      if (pulseTimerRef.current) window.clearTimeout(pulseTimerRef.current);
      if (scrollRafRef.current) window.cancelAnimationFrame(scrollRafRef.current);
    };
  }, []);

  // Unique speakers + bookmark count present in this meeting (for quick filter chips).
  const { meetingSpeakers, bookmarkedCount } = useMemo(() => {
    const map = new Map<string, { name: string; color: string; count: number }>();
    let starred = 0;
    for (const s of segments) {
      if (!s.is_final) continue;
      if (s.bookmarked) starred += 1;
      if (!s.speaker) continue;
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
    return { meetingSpeakers: Array.from(map.values()), bookmarkedCount: starred };
  }, [segments]);

  // Single O(N) memoized pass computing filtered list, precomputed timestamps, and grouping.
  const preparedRows = useMemo<PreparedRow[]>(() => {
    const q = deferredQuery.toLowerCase();
    const out: PreparedRow[] = [];
    let prevSeg: Segment | null = null;
    let prevMs = 0;

    for (let i = 0; i < segments.length; i++) {
      const s = segments[i];
      if (!s.is_final) continue;
      if (starredOnly && !s.bookmarked) continue;
      if (speakerFilter && s.speaker !== speakerFilter) continue;
      if (q) {
        const inSrc = s.dutch.toLowerCase().includes(q);
        const inEn = (s.english ?? "").toLowerCase().includes(q);
        const inSpk = (s.speaker ?? "").toLowerCase().includes(q);
        if (!inSrc && !inEn && !inSpk) continue;
      }

      const { ms, label } = parseSegmentTime(s.started_at);
      const groupedWithPrev =
        !!prevSeg &&
        !!s.speaker &&
        prevSeg.speaker === s.speaker &&
        Math.abs(ms - prevMs) < 45_000;

      out.push({ seg: s, groupedWithPrev, timeLabel: label });
      prevSeg = s;
      prevMs = ms;
    }
    return out;
  }, [segments, speakerFilter, starredOnly, deferredQuery]);

  const hasFinal = useMemo(
    () => segments.some((s) => s.is_final),
    [segments],
  );

  // Measure individual row heights for accurate virtual spacer math.
  const measureRowHeight = useCallback((id: string, h: number) => {
    rowHeightsRef.current.set(id, h);
  }, []);

  const scrollToBottomNow = useCallback(() => {
    if (!stickToBottomRef.current) return;
    window.requestAnimationFrame(() => {
      if (scrollRef.current && stickToBottomRef.current) {
        scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
      }
    });
  }, []);

  // Auto-scroll when new segments arrive OR when the newest segment receives its translation!
  const lastSeg = segments.length > 0 ? segments[segments.length - 1] : null;
  const lastSegSig = lastSeg
    ? `${lastSeg.id}:${lastSeg.dutch.length}:${lastSeg.english?.length ?? -1}`
    : "";
  const prevLenRef = useRef(segments.length);

  useEffect(() => {
    const el = scrollRef.current;
    if (!el) return;
    const delta = segments.length - prevLenRef.current;
    prevLenRef.current = segments.length;

    if (stickToBottomRef.current) {
      scrollToBottomNow();
    } else if (delta > 0) {
      setUnreadCount((c) => c + delta);
    }
  }, [segments.length, lastSegSig, scrollToBottomNow]);

  const jumpToBottom = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    stickToBottomRef.current = true;
    setAtBottom(true);
    setUnreadCount(0);

    const distance = el.scrollHeight - el.scrollTop - el.clientHeight;
    if (distance > 2500) {
      el.scrollTop = el.scrollHeight;
      return;
    }
    jumpingRef.current = true;
    if (jumpTimerRef.current) window.clearTimeout(jumpTimerRef.current);
    el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
    jumpTimerRef.current = window.setTimeout(() => {
      jumpingRef.current = false;
      if (scrollRef.current && stickToBottomRef.current) {
        scrollRef.current.scrollTop = scrollRef.current.scrollHeight;
      }
    }, 450);
  }, []);

  const isVirtualized = preparedRows.length > VIRTUAL_THRESHOLD;

  // Record requested jump target (e.g. clicking a global search hit in HistoryDrawer).
  useEffect(() => {
    if (!highlightSegmentId) return;
    pendingJumpIdRef.current = highlightSegmentId;
    setSpeakerFilter(null);
    setStarredOnly(false);
    setSearchQuery("");
  }, [highlightSegmentId, highlightTick]);

  // Execute scroll + pulse highlight once the target segment exists in preparedRows
  // (works seamlessly both with and without virtualization!).
  useEffect(() => {
    const targetId = pendingJumpIdRef.current;
    if (!targetId) return;
    const idx = preparedRows.findIndex((r) => r.seg.id === targetId);
    if (idx < 0) return;

    pendingJumpIdRef.current = null;
    stickToBottomRef.current = false;
    setAtBottom(false);
    setPulsingSegmentId(targetId);
    if (pulseTimerRef.current) window.clearTimeout(pulseTimerRef.current);
    pulseTimerRef.current = window.setTimeout(() => {
      pulseTimerRef.current = null;
      setPulsingSegmentId((cur) => (cur === targetId ? null : cur));
    }, 2600);

    const scrollToNode = (smooth: boolean) => {
      const container = scrollRef.current;
      if (!container) return;
      const escaped =
        typeof CSS !== "undefined" && CSS.escape
          ? CSS.escape(targetId)
          : targetId.replace(/"/g, '\\"');
      const node = container.querySelector(
        `[data-segment-id="${escaped}"]`,
      ) as HTMLElement | null;
      if (node) {
        node.scrollIntoView({
          block: "center",
          behavior: smooth ? "smooth" : "auto",
        });
      }
    };

    if (isVirtualized) {
      const heights = rowHeightsRef.current;
      let offset = 0;
      for (let i = 0; i < idx; i++) {
        offset += heights.get(preparedRows[i].seg.id) ?? EST_ROW_HEIGHT;
      }
      const viewH = scrollRef.current?.clientHeight || 700;
      const targetTop = Math.max(0, Math.round(offset - viewH / 3));
      if (scrollRef.current) {
        scrollRef.current.scrollTop = targetTop;
      }
      setScrollWindow({ top: targetTop, height: viewH });
      // Wait for virtual slice mount, then fine-center exact DOM element.
      window.requestAnimationFrame(() => {
        window.requestAnimationFrame(() => scrollToNode(true));
      });
    } else {
      window.requestAnimationFrame(() => scrollToNode(true));
    }
  }, [preparedRows, highlightSegmentId, highlightTick, isVirtualized]);

  const onScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    const nearBottom = el.scrollHeight - el.scrollTop - el.clientHeight < 52;

    if (jumpingRef.current) {
      if (nearBottom) {
        jumpingRef.current = false;
        if (jumpTimerRef.current) window.clearTimeout(jumpTimerRef.current);
      }
    } else if (nearBottom !== stickToBottomRef.current) {
      stickToBottomRef.current = nearBottom;
      setAtBottom(nearBottom);
      if (nearBottom) {
        setUnreadCount(0);
      } else if (isVirtualized) {
        setScrollWindow({ top: el.scrollTop, height: el.clientHeight || 700 });
      }
    }

    if (isVirtualized && !scrollRafRef.current) {
      scrollRafRef.current = window.requestAnimationFrame(() => {
        scrollRafRef.current = 0;
        const node = scrollRef.current;
        if (!node) return;
        const top = node.scrollTop;
        const height = node.clientHeight || 700;
        setScrollWindow((prev) =>
          Math.abs(prev.top - top) > 120 || Math.abs(prev.height - height) > 40
            ? { top, height }
            : prev,
        );
      });
    }
  }, [isVirtualized]);

  // Compute virtualized slice `[startIdx, endIdx]` + spacer heights when meeting > 150 segments.
  const virtualSlice = useMemo(() => {
    const n = preparedRows.length;
    if (n <= VIRTUAL_THRESHOLD) {
      return { startIdx: 0, endIdx: n, topPad: 0, bottomPad: 0 };
    }

    // Build prefix sums of cached (or estimated) row heights.
    const heights = rowHeightsRef.current;
    const offsets = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) {
      offsets[i + 1] = offsets[i] + (heights.get(preparedRows[i].seg.id) ?? EST_ROW_HEIGHT);
    }
    const totalH = offsets[n];

    // While stuck to bottom during a live meeting, always keep the tail window pinned cleanly.
    if (atBottom) {
      const startIdx = Math.max(0, n - 70);
      return {
        startIdx,
        endIdx: n,
        topPad: Math.round(offsets[startIdx]),
        bottomPad: 0,
      };
    }

    // Binary search for first visible row near scrollWindow.top.
    const viewTop = Math.max(0, scrollWindow.top);
    const viewBottom = viewTop + scrollWindow.height;

    let lo = 0;
    let hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (offsets[mid + 1] < viewTop) lo = mid + 1;
      else hi = mid;
    }
    const startIdx = Math.max(0, lo - OVERSCAN);

    lo = startIdx;
    hi = n;
    while (lo < hi) {
      const mid = (lo + hi) >>> 1;
      if (offsets[mid] <= viewBottom) lo = mid + 1;
      else hi = mid;
    }
    const endIdx = Math.min(n, lo + OVERSCAN);

    return {
      startIdx,
      endIdx,
      topPad: Math.round(offsets[startIdx]),
      bottomPad: Math.max(0, Math.round(totalH - offsets[endIdx])),
    };
  }, [preparedRows, atBottom, scrollWindow.top, scrollWindow.height]);

  const segmentsRef = useRef(segments);
  segmentsRef.current = segments;

  const openSpeakerPopover = useCallback(
    (seg: Segment, rect: DOMRect, groupedWithPrev: boolean) => {
      const allSegs = segmentsRef.current;
      const idx = allSegs.findIndex((s) => s.id === seg.id);
      const sameGroup = (a: Segment, b: Segment) => {
        if (a.channel !== b.channel) return false;
        if (a.speaker_cluster_id && b.speaker_cluster_id) {
          return a.speaker_cluster_id === b.speaker_cluster_id;
        }
        return a.speaker === b.speaker && a.is_self === b.is_self;
      };

      let fromHereCount = 1;
      let fromHereAllCount = 1;
      let clusterCount = 1;
      if (idx >= 0) {
        fromHereCount = 0;
        for (let i = idx; i < allSegs.length; i++) {
          const s = allSegs[i];
          if (!s.is_final) continue;
          if (s.id === seg.id || sameGroup(seg, s)) fromHereCount += 1;
          else break;
        }
        if (fromHereCount === 0) fromHereCount = 1;
        if (seg.speaker_cluster_id) {
          fromHereAllCount = allSegs
            .slice(idx)
            .filter(
              (s) => s.speaker_cluster_id === seg.speaker_cluster_id,
            ).length;
          clusterCount = allSegs.filter(
            (s) => s.speaker_cluster_id === seg.speaker_cluster_id,
          ).length;
        } else {
          fromHereAllCount = fromHereCount;
          clusterCount = fromHereCount;
        }
      }

      const maxLeft = Math.max(12, window.innerWidth - 325);
      const maxTop = Math.max(60, window.innerHeight - 400);
      setPopover({
        seg,
        top: Math.min(rect.bottom + 6, maxTop),
        left: Math.min(rect.left, maxLeft),
        fromHereCount,
        fromHereAllCount,
        clusterCount,
        isMidTurn: groupedWithPrev,
      });

      const isAnon =
        !seg.speaker_profile_id && /^Speaker \d+$/i.test(seg.speaker ?? "");
      // When splitting mid-turn, clear name so user can immediately type the new speaker!
      setPopName(groupedWithPrev || isAnon ? "" : seg.speaker || "");
      setPopScope(
        groupedWithPrev
          ? fromHereCount > 1
            ? "from_here"
            : "single"
          : seg.speaker_cluster_id
            ? "cluster"
            : "single",
      );
      setPopRemember(true);
      setPopIsSelf(groupedWithPrev ? false : !!seg.is_self);
    },
    [],
  );

  const submitSpeaker = async (
    targetProfileId?: string,
    overrideName?: string,
  ) => {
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
        applyToCluster: popScope === "cluster",
        scope: popScope,
        remember: popRemember,
      });
      setPopover(null);
      onSpeakerAssigned?.();
      if (res.learned_samples > 0) {
        showToast(
          `✓ Assigned "${res.name}" to ${res.updated_count} line(s) & learned voiceprint (${res.learned_samples} samples)`,
        );
      } else {
        showToast(`✓ Assigned "${res.name}" to ${res.updated_count} line(s)`);
      }
    } catch (err) {
      onError?.(`speaker label: ${err}`);
    } finally {
      setPopSaving(false);
    }
  };

  const doCopy = async (kind: CopyKind) => {
    const filteredSegs = preparedRows.map((r) => r.seg);
    const text =
      kind === "nl"
        ? buildSourceTranscript(filteredSegs)
        : buildTargetTranscript(filteredSegs);
    if (!text) return;
    try {
      await navigator.clipboard.writeText(text);
      setCopied(kind);
      window.setTimeout(() => setCopied((c) => (c === kind ? null : c)), 1500);
    } catch {
      /* ignore */
    }
  };

  const handleStartEdit = useCallback((segmentId: string) => {
    setEditingSegmentId(segmentId);
  }, []);

  const handleCancelEdit = useCallback(() => {
    setEditingSegmentId(null);
  }, []);

  const handleSavedEdit = useCallback(
    (updated: Segment, addedKeyword?: string) => {
      setEditingSegmentId(null);
      onSegmentEdited?.(updated, addedKeyword);
      if (addedKeyword) {
        showToast(`✓ Saved & added "${addedKeyword}" to vocabulary`);
      } else {
        showToast("✓ Segment updated");
      }
    },
    [onSegmentEdited, showToast],
  );

  const doReidentify = async () => {
    if (!onReidentifySpeakers || reidentifying || !hasFinal) return;
    setReidentifying(true);
    try {
      const count = await onReidentifySpeakers();
      if (count > 0) {
        showToast(
          `✓ Re-identified speakers — updated ${count} segment${count === 1 ? "" : "s"}`,
        );
      } else {
        showToast("✓ Speakers checked — all segments already up to date");
      }
    } catch (err) {
      onError?.(`re-identify speakers: ${err}`);
    } finally {
      setReidentifying(false);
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

  const isWaking =
    running && (serverState === "waking" || serverState === "downloading");
  const modelDisplay = shortModelLabel(activeModel);
  const renderedRows = preparedRows.slice(
    virtualSlice.startIdx,
    virtualSlice.endIdx,
  );

  return (
    <section className="pane transcript-pane">
      <header className="pane-header">
        <div className="pane-header-left">
          <h2>Transcript</h2>
          <span className="pane-count">{preparedRows.length}</span>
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
          {serverConfigured && hasFinal && onReidentifySpeakers && (
            <button
              className={`ghost reid-btn${reidentifying ? " busy" : ""}`}
              onClick={doReidentify}
              disabled={reidentifying}
              title="Re-identify speakers using your latest saved voiceprints (CPU-only, 0 MiB VRAM)"
            >
              {reidentifying ? (
                <>
                  <span className="btn-spinner" /> Re-ID…
                </>
              ) : (
                "🔄 Re-ID"
              )}
            </button>
          )}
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

      {(searchOpen || meetingSpeakers.length > 1 || bookmarkedCount > 0 || starredOnly) && (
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
          {(meetingSpeakers.length > 1 || bookmarkedCount > 0 || starredOnly) && (
            <div className="speaker-filter-bar">
              <button
                className={`filter-chip${speakerFilter === null && !starredOnly ? " active" : ""}`}
                onClick={() => {
                  setSpeakerFilter(null);
                  setStarredOnly(false);
                }}
              >
                All
              </button>
              {(bookmarkedCount > 0 || starredOnly) && (
                <button
                  className={`filter-chip star-chip${starredOnly ? " active" : ""}`}
                  onClick={() => setStarredOnly((v) => !v)}
                  title="Show only bookmarked moments (⌘B to bookmark)"
                >
                  <span className="star-glyph">★</span>
                  <span>Starred</span>
                  <span className="chip-count">{bookmarkedCount}</span>
                </button>
              )}
              {meetingSpeakers.length > 1 &&
                meetingSpeakers.map((sp) => (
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

      {isWaking && (
        <div className="wake-banner">
          <span className="wake-spinner" />
          <div className="wake-banner-text">
            <strong>
              {serverState === "downloading"
                ? `Downloading ${modelDisplay} on private server…`
                : `Waking private GPU & loading ${modelDisplay}…`}
            </strong>
            <span>
              {serverStatusDetail ||
                (serverState === "downloading"
                  ? "One-time weight download — cached for instant future starts."
                  : "Cold-starting from 0 MiB idle VRAM (~2–4 seconds).")}
            </span>
          </div>
        </div>
      )}

      {toast && <div className="pane-toast">{toast}</div>}

      <div className="transcript-scroll-wrap">
        <div className="pane-body scroll" ref={scrollRef} onScroll={onScroll}>
          {preparedRows.length === 0 && !hasLivePending && (
            <div className="empty-state">
              <div className="empty-title">
                {segments.length === 0
                  ? running
                    ? isWaking
                      ? `Loading ${modelDisplay}…`
                      : "Listening for speech…"
                    : "Ready to transcribe"
                  : "No matching segments"}
              </div>
              <p className="muted">
                {segments.length === 0
                  ? running
                    ? isWaking
                      ? "Audio capture is active — live captions will appear as soon as the model finishes loading."
                      : "Your private GPU server will transcribe, identify speakers, and translate live."
                    : "Press Start (⌘⇧R) to begin live private transcription and translation."
                  : "Try clearing the search query or speaker filter."}
              </p>
            </div>
          )}

          {virtualSlice.topPad > 0 && (
            <div style={{ height: virtualSlice.topPad }} aria-hidden="true" />
          )}

          {renderedRows.map(({ seg, groupedWithPrev, timeLabel }) => (
            <SegmentRow
              key={seg.id}
              seg={seg}
              meetingId={meetingId}
              groupedWithPrev={groupedWithPrev}
              timeLabel={timeLabel}
              showEnglish={showEnglish}
              sourceLabel={sourceLabel}
              targetLabel={targetLabel}
              searchQuery={deferredQuery}
              isEditing={editingSegmentId === seg.id}
              highlighted={pulsingSegmentId === seg.id}
              onClickSpeaker={openSpeakerPopover}
              onToggleBookmark={onToggleBookmark}
              onStartEdit={handleStartEdit}
              onCancelEdit={handleCancelEdit}
              onSavedEdit={handleSavedEdit}
              onError={onError}
              onMeasureHeight={isVirtualized ? measureRowHeight : undefined}
            />
          ))}

          {virtualSlice.bottomPad > 0 && (
            <div style={{ height: virtualSlice.bottomPad }} aria-hidden="true" />
          )}

          <LivePendingSection
            running={running}
            hidden={!!speakerFilter || starredOnly || !!deferredQuery}
            onActivity={scrollToBottomNow}
            onHasPendingChange={setHasLivePending}
          />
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
            <div className="popover-title">
              {popover.isMidTurn ? "Split & Identify Speaker Here" : "Identify Speaker"}
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                submitSpeaker();
              }}
            >
              <input
                type="text"
                autoFocus
                placeholder="Type speaker name (e.g. David)…"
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

              <div className="popover-scope">
                <div className="popover-sub">Apply to:</div>
                {popover.fromHereCount > 1 && (
                  <label className={`scope-option${popScope === "from_here" ? " active" : ""}`}>
                    <input
                      type="radio"
                      name="spk-scope"
                      checked={popScope === "from_here"}
                      onChange={() => setPopScope("from_here")}
                    />
                    <span>
                      Split from here in this turn{" "}
                      <span className="muted">({popover.fromHereCount} lines)</span>
                    </span>
                  </label>
                )}
                {popover.seg.speaker_cluster_id &&
                  popover.fromHereAllCount > popover.fromHereCount && (
                    <label
                      className={`scope-option${popScope === "from_here_all" ? " active" : ""}`}
                    >
                      <input
                        type="radio"
                        name="spk-scope"
                        checked={popScope === "from_here_all"}
                        onChange={() => setPopScope("from_here_all")}
                      />
                      <span>
                        From here onward for this voice{" "}
                        <span className="muted">({popover.fromHereAllCount} lines)</span>
                      </span>
                    </label>
                  )}
                <label className={`scope-option${popScope === "single" ? " active" : ""}`}>
                  <input
                    type="radio"
                    name="spk-scope"
                    checked={popScope === "single"}
                    onChange={() => setPopScope("single")}
                  />
                  <span>Only this line</span>
                </label>
                {popover.seg.speaker_cluster_id && popover.clusterCount > 1 && (
                  <label className={`scope-option${popScope === "cluster" ? " active" : ""}`}>
                    <input
                      type="radio"
                      name="spk-scope"
                      checked={popScope === "cluster"}
                      onChange={() => setPopScope("cluster")}
                    />
                    <span>
                      All &ldquo;{popover.seg.speaker || "Speaker"}&rdquo; in meeting{" "}
                      <span className="muted">({popover.clusterCount} lines)</span>
                    </span>
                  </label>
                )}
              </div>

              <div className="popover-checks">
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
});
