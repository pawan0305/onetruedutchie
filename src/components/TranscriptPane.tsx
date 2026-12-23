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
import { formatOffsetMs } from "../lib/format";
import { shortModelLabel } from "../lib/models";
import type {
  AiCorrection,
  IdiomNote,
  MeetingSlide,
  Segment,
  SpeakerProfile,
  WordTiming,
} from "../lib/types";
import {
  ArrowDownIcon,
  CheckIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  CloseIcon,
  EditIcon,
  FlagIcon,
  ImageIcon,
  PlayIcon,
  RefreshIcon,
  SearchIcon,
  UsersIcon,
} from "./Icons";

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
  slides?: MeetingSlide[];
  idiomNotes?: IdiomNote[];
  hasAudio?: boolean;
  playingOffsetMs?: number | null;
  onPlayAudioAt?: (offsetMs: number) => void;
  onSpeakerAssigned?: () => void;
  onToggleBookmark?: (segmentId: string) => Promise<void> | void;
  onSegmentEdited?: (updated: Segment, addedKeyword?: string) => void;
  onReidentifySpeakers?: () => Promise<number>;
  onOpenSlide?: (slide: MeetingSlide) => void;
  onError?: (msg: string) => void;
}

const VIRTUAL_THRESHOLD = 150;
const OVERSCAN = 28;
const EST_ROW_HEIGHT = 74;
const PENDING_STALE_MS = 6_000;

const timeCache = new Map<string, { ms: number; label: string }>();
function parseSegmentTime(iso: string): { ms: number; label: string } {
  const hit = timeCache.get(iso);
  if (hit) return hit;
  const d = new Date(iso);
  const ms = d.getTime();
  const hh = String(d.getHours()).padStart(2, "0");
  const mm = String(d.getMinutes()).padStart(2, "0");
  const entry = {
    ms: Number.isFinite(ms) ? ms : 0,
    label: Number.isFinite(ms) ? `${hh}:${mm}` : "--:--",
  };
  if (timeCache.size > 6000) timeCache.clear();
  timeCache.set(iso, entry);
  return entry;
}

const STOP_WORDS = new Set([
  "the", "and", "for", "that", "with", "this", "from", "they", "have", "were",
  "been", "just", "will", "what", "when", "your", "about", "would", "there",
  "their", "which", "could", "should", "into", "also", "then", "than", "some",
  "very", "more", "most", "only", "over", "such", "here", "does", "done",
  "van", "het", "een", "dat", "met", "voor", "niet", "ook", "maar", "zijn",
  "naar", "aan", "nog", "wel", "bij", "wat", "die", "als", "dan", "heb",
  "kan", "was", "den", "der", "ons", "onze", "jullie", "deze", "door", "waar",
  "meer", "geen", "heel", "goed", "echt", "dus", "want",
]);

function extractWordTokens(text: string): string[] {
  const matches = text.match(/[\p{L}\p{N}][\p{L}\p{N}'’.-]*/gu) ?? [];
  return matches
    .map((w) => w.replace(/^['’.-]+|['’.-]+$/g, ""))
    .filter((w) => w.length >= 2);
}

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
  const add = (term: string) => {
    const key = term.toLowerCase();
    if (seen.has(key) || candidates.length >= 3) return;
    seen.add(key);
    candidates.push(term);
  };
  const scan = (tokens: string[]) => {
    for (const w of tokens) {
      const lower = w.toLowerCase();
      if (origSet.has(lower) || /^\d+$/.test(w)) continue;
      const isProper = /^\p{Lu}/u.test(w) || /[A-Z0-9]{2,}/.test(w);
      if (!isProper && (w.length < 3 || STOP_WORDS.has(lower))) continue;
      add(w);
    }
  };
  scan(extractWordTokens(nextDutch));
  if (nextEnglish && nextEnglish.trim() !== (origEnglish ?? "").trim()) {
    scan(extractWordTokens(nextEnglish));
  }
  return candidates;
}

function highlightWithRepairs(
  text: string,
  query: string,
  idioms: IdiomNote[],
  repairs: AiCorrection[],
  words: WordTiming[],
  onClickRepair?: (corr: AiCorrection, rect: DOMRect) => void,
  enableWordHints = true,
): React.ReactNode {
  if (!query && idioms.length === 0 && repairs.length === 0 && (!enableWordHints || words.length === 0)) {
    return text;
  }

  // Search highlight takes precedence while actively filtering.
  if (query) {
    const lower = text.toLowerCase();
    const q = query.toLowerCase();
    let start = 0;
    let idx = lower.indexOf(q, start);
    if (idx !== -1) {
      const parts: React.ReactNode[] = [];
      let k = 0;
      while (idx !== -1) {
        if (idx > start) parts.push(text.slice(start, idx));
        parts.push(
          <mark key={k++} className="search-hl">
            {text.slice(idx, idx + query.length)}
          </mark>,
        );
        start = idx + query.length;
        idx = lower.indexOf(q, start);
      }
      if (start < text.length) parts.push(text.slice(start));
      return parts;
    }
  }

  // Collect non-overlapping annotated ranges: AI repairs (emerald dotted), idioms (accent dotted), low-conf words (muted).
  type Span = {
    start: number;
    end: number;
    kind: "repair" | "idiom" | "lowconf";
    repair?: AiCorrection;
    note?: string;
  };
  const spans: Span[] = [];
  const lowerText = text.toLowerCase();
  const overlaps = (s: number, e: number) =>
    spans.some((x) => s < x.end && e > x.start);

  for (const r of repairs) {
    if (r.reverted || !r.to || r.to.length < 1) continue;
    const idx = lowerText.indexOf(r.to.toLowerCase());
    if (idx >= 0 && !overlaps(idx, idx + r.to.length)) {
      spans.push({ start: idx, end: idx + r.to.length, kind: "repair", repair: r });
    }
  }

  for (const note of idioms) {
    const term = note.term?.trim();
    if (!term || term.length < 2) continue;
    const idx = lowerText.indexOf(term.toLowerCase());
    if (idx >= 0 && !overlaps(idx, idx + term.length)) {
      spans.push({ start: idx, end: idx + term.length, kind: "idiom", note: note.explanation });
    }
  }

  if (enableWordHints) {
    for (const wt of words) {
      const clean = wt.w.trim();
      if (clean.length < 3 || typeof wt.p !== "number" || wt.p >= 0.55) continue;
      const idx = lowerText.indexOf(clean.toLowerCase());
      if (idx >= 0 && !overlaps(idx, idx + clean.length)) {
        const pct = Math.round(wt.p * 100);
        spans.push({
          start: idx,
          end: idx + clean.length,
          kind: "lowconf",
          note: `Low confidence (${pct}%) — double-click to edit`,
        });
      }
    }
  }

  if (spans.length === 0) return text;
  spans.sort((a, b) => a.start - b.start);

  const out: React.ReactNode[] = [];
  let cursor = 0;
  for (let i = 0; i < spans.length; i++) {
    const sp = spans[i];
    if (sp.start > cursor) out.push(text.slice(cursor, sp.start));
    const slice = text.slice(sp.start, sp.end);
    if (sp.kind === "repair" && sp.repair) {
      const corr = sp.repair;
      out.push(
        <button
          key={`rep-${corr.id}-${i}`}
          type="button"
          className="ai-repaired-word"
          onClick={(e) => {
            e.stopPropagation();
            onClickRepair?.(corr, e.currentTarget.getBoundingClientRect());
          }}
          title={`Repaired from “${corr.from}” — click for diff or revert`}
        >
          {slice}
        </button>,
      );
    } else if (sp.kind === "idiom") {
      out.push(
        <span key={`idm-${i}`} className="idiom-term" title={sp.note}>
          {slice}
        </span>,
      );
    } else {
      out.push(
        <span key={`lc-${i}`} className="low-conf-word" title={sp.note}>
          {slice}
        </span>,
      );
    }
    cursor = sp.end;
  }
  if (cursor < text.length) out.push(text.slice(cursor));
  return out;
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
}: {
  seg: Segment;
  meetingId?: string;
  showEnglishEditor: boolean;
  sourceLabel: string;
  targetLabel: string;
  onCancel: () => void;
  onSaved: (updated: Segment, addedKeyword?: string) => void;
  onError?: (msg: string) => void;
}) {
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
      const sameLang =
        !showEnglishEditor &&
        !!seg.english &&
        seg.english.trim().toLowerCase() === seg.dutch.trim().toLowerCase();
      const updated = await api.editSegmentText({
        meetingId,
        segmentId: seg.id,
        dutch: cleanDutch,
        english: showEnglishEditor
          ? draftEnglish.trim() || undefined
          : sameLang
            ? cleanDutch
            : undefined,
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
      {showEnglishEditor && <div className="seg-edit-label">{targetLabel}</div>}
      {showEnglishEditor && (
        <textarea
          className="seg-edit-input"
          rows={Math.max(2, Math.min(4, Math.ceil(draftEnglish.length / 64)))}
          value={draftEnglish}
          onChange={(e) => setDraftEnglish(e.target.value)}
          onKeyDown={onKeyDown}
          disabled={saving}
          placeholder="Translated text"
        />
      )}
      {showEnglishEditor && <div className="seg-edit-label">{sourceLabel}</div>}
      <textarea
        className="seg-edit-input"
        autoFocus
        rows={Math.max(2, Math.min(4, Math.ceil(draftDutch.length / 64)))}
        value={draftDutch}
        onChange={(e) => setDraftDutch(e.target.value)}
        onKeyDown={onKeyDown}
        disabled={saving}
      />
      <div className="seg-editor-bar">
        <div className="seg-vocab-list">
          {vocabCandidates.map((w) => (
            <button
              key={w}
              type="button"
              className="vocab-suggest-chip"
              disabled={saving}
              onClick={() => commit(w)}
            >
              + Learn &ldquo;{w}&rdquo;
            </button>
          ))}
        </div>
        <div className="seg-editor-actions">
          <button type="button" className="btn-ghost-xs" onClick={onCancel} disabled={saving}>
            Cancel
          </button>
          <button
            type="button"
            className="btn-accent-xs"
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
  attachedSlides: MeetingSlide[];
}

const SegmentRow = memo(function SegmentRow({
  seg,
  meetingId,
  groupedWithPrev,
  timeLabel,
  attachedSlides,
  idiomNotes,
  showEnglish,
  showSource,
  sourceLabel,
  targetLabel,
  searchQuery,
  isEditing,
  highlighted,
  hasAudio,
  isPlaying,
  onPlayAudioAt,
  onClickSpeaker,
  onToggleBookmark,
  onStartEdit,
  onCancelEdit,
  onSavedEdit,
  onClickRepair,
  onOpenSlide,
  onError,
  onMeasureHeight,
}: {
  seg: Segment;
  meetingId?: string;
  groupedWithPrev: boolean;
  timeLabel: string;
  attachedSlides: MeetingSlide[];
  idiomNotes: IdiomNote[];
  showEnglish: boolean;
  showSource: boolean;
  sourceLabel: string;
  targetLabel: string;
  searchQuery: string;
  isEditing: boolean;
  highlighted: boolean;
  hasAudio: boolean;
  isPlaying: boolean;
  onPlayAudioAt?: (offsetMs: number) => void;
  onClickSpeaker: (seg: Segment, anchor: DOMRect, groupedWithPrev: boolean) => void;
  onToggleBookmark?: (segmentId: string) => void;
  onStartEdit: (segmentId: string) => void;
  onCancelEdit: () => void;
  onSavedEdit: (updated: Segment, addedKeyword?: string) => void;
  onClickRepair?: (seg: Segment, corr: AiCorrection, rect: DOMRect) => void;
  onOpenSlide?: (slide: MeetingSlide) => void;
  onError?: (msg: string) => void;
  onMeasureHeight?: (id: string, height: number) => void;
}) {
  const rowRef = useCallback(
    (el: HTMLDivElement | null) => {
      if (el && onMeasureHeight) {
        const h = el.offsetHeight;
        if (h > 0) onMeasureHeight(seg.id, h);
      }
    },
    [onMeasureHeight, seg.id],
  );

  const color = seg.speaker_color || (seg.is_self ? "#2ec28b" : "#58b8ff");
  const speakerName = seg.speaker || (seg.is_self ? "You" : "Speaker");
  const isRecognized = !!seg.speaker_profile_id;
  const isTranslatedPair =
    showEnglish &&
    !seg.translation_error &&
    (seg.english === null ||
      seg.english === undefined ||
      seg.english.trim().toLowerCase() !== seg.dutch.trim().toLowerCase());

  const primaryText = isTranslatedPair ? seg.english : seg.dutch;
  const showSecondarySource = isTranslatedPair && showSource;

  return (
    <>
      {attachedSlides.map((sl) => (
        <button
          key={sl.id}
          type="button"
          className="inline-slide-chip"
          onClick={() => onOpenSlide?.(sl)}
          title="View captured slide"
        >
          <ImageIcon size={12} />
          <span>Slide updated · {formatOffsetMs(sl.offset_ms)}</span>
        </button>
      ))}

      <div
        ref={rowRef}
        data-segment-id={seg.id}
        className={`seg-row${groupedWithPrev ? " grouped" : ""}${
          seg.bookmarked ? " flagged" : ""
        }${highlighted ? " jump-highlight" : ""}${isEditing ? " editing" : ""}`}
        style={{ ["--spk-color" as string]: color }}
      >
        {!groupedWithPrev && (
          <div className="seg-head">
            <button
              type="button"
              className="seg-speaker"
              onClick={(e) =>
                onClickSpeaker(seg, e.currentTarget.getBoundingClientRect(), false)
              }
              title={
                isRecognized
                  ? "Recognized voice — click to reassign"
                  : "Click to name speaker"
              }
            >
              <span className="spk-dot" style={{ background: color }} />
              <span className="seg-speaker-name">{speakerName}</span>
              {isRecognized && <CheckIcon size={11} className="spk-verified" />}
            </button>

            <span className="seg-time">
              {typeof seg.offset_ms === "number" ? formatOffsetMs(seg.offset_ms) : timeLabel}
            </span>

            {hasAudio && onPlayAudioAt && typeof seg.offset_ms === "number" && (
              <button
                type="button"
                className={`seg-hover-btn${isPlaying ? " visible active" : ""}`}
                onClick={() => onPlayAudioAt(seg.offset_ms!)}
                title="Play audio snippet"
                aria-label="Play audio snippet"
              >
                <PlayIcon size={10} />
              </button>
            )}

            {!isEditing && (
              <div className={`seg-hover-actions${seg.bookmarked ? " has-flag" : ""}`}>
                <button
                  type="button"
                  className="seg-hover-btn"
                  onClick={() => onStartEdit(seg.id)}
                  title="Edit text"
                  aria-label="Edit text"
                >
                  <EditIcon size={11} />
                </button>
                {onToggleBookmark && (
                  <button
                    type="button"
                    className={`seg-hover-btn${seg.bookmarked ? " flagged" : ""}`}
                    onClick={() => onToggleBookmark(seg.id)}
                    title={seg.bookmarked ? "Remove flag" : "Flag moment (⌘⇧B)"}
                    aria-label="Flag moment"
                  >
                    <FlagIcon size={11} />
                  </button>
                )}
              </div>
            )}
          </div>
        )}

        <div className="seg-content">
          {isEditing ? (
            <SegmentInlineEditor
              seg={seg}
              meetingId={meetingId}
              showEnglishEditor={isTranslatedPair}
              sourceLabel={seg.language?.toUpperCase() || sourceLabel}
              targetLabel={targetLabel}
              onCancel={onCancelEdit}
              onSaved={onSavedEdit}
              onError={onError}
            />
          ) : (
            <>
              <div
                className="seg-primary"
                onDoubleClick={() => onStartEdit(seg.id)}
              >
                {primaryText ? (
                  highlightWithRepairs(
                    primaryText,
                    searchQuery,
                    idiomNotes,
                    isTranslatedPair ? [] : (seg.ai_corrections ?? []),
                    isTranslatedPair ? [] : (seg.words ?? []),
                    (corr, rect) => onClickRepair?.(seg, corr, rect),
                    !isTranslatedPair,
                  )
                ) : (
                  <span className="seg-translating">{seg.dutch}</span>
                )}
              </div>
              {showEnglish && seg.translation_error && (
                <div className="seg-tr-error">Translation unavailable</div>
              )}
              {showSecondarySource && (
                <div
                  className="seg-secondary"
                  onDoubleClick={() => onStartEdit(seg.id)}
                >
                  {highlightWithRepairs(
                    seg.dutch,
                    searchQuery,
                    idiomNotes,
                    seg.ai_corrections ?? [],
                    seg.words ?? [],
                    (corr, rect) => onClickRepair?.(seg, corr, rect),
                    true,
                  )}
                </div>
              )}
            </>
          )}

          {groupedWithPrev && !isEditing && (
            <div className={`seg-grouped-actions${seg.bookmarked ? " has-flag" : ""}`}>
              <button
                type="button"
                className="seg-hover-btn"
                onClick={(e) =>
                  onClickSpeaker(seg, e.currentTarget.getBoundingClientRect(), true)
                }
                title="Reassign or split speaker here"
              >
                <UsersIcon size={11} />
              </button>
              {hasAudio && onPlayAudioAt && typeof seg.offset_ms === "number" && (
                <button
                  type="button"
                  className={`seg-hover-btn${isPlaying ? " visible active" : ""}`}
                  onClick={() => onPlayAudioAt(seg.offset_ms!)}
                  title="Play snippet"
                >
                  <PlayIcon size={10} />
                </button>
              )}
              {onToggleBookmark && (
                <button
                  type="button"
                  className={`seg-hover-btn${seg.bookmarked ? " flagged" : ""}`}
                  onClick={() => onToggleBookmark(seg.id)}
                  title="Flag moment"
                >
                  <FlagIcon size={11} />
                </button>
              )}
            </div>
          )}
        </div>
      </div>
    </>
  );
});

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
  const [pendingMap, setPendingMap] = useState<
    Record<string, { seg: Segment; updatedAt: number }>
  >({});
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
        setPendingMap((prev) => ({ ...prev, [ch]: { seg, updatedAt: Date.now() } }));
        onActivityRef.current();
      }),
    );
    register(
      on("segment:upsert", (seg) => {
        if (cancelled) return;
        const ch = seg.channel || "default";
        setPendingMap((prev) => {
          let changed = false;
          const next: Record<string, { seg: Segment; updatedAt: number }> = {};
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
          const next: Record<string, { seg: Segment; updatedAt: number }> = {};
          for (const [k, entry] of Object.entries(prev)) {
            if (entry.seg.id === id) changed = true;
            else next[k] = entry;
          }
          return changed ? next : prev;
        });
      }),
    );
    register(on("meeting:stopped", () => !cancelled && setPendingMap({})));
    register(on("meeting:paused", ({ paused }) => !cancelled && paused && setPendingMap({})));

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

  useEffect(() => {
    if (entries.length === 0) return;
    const id = window.setInterval(() => {
      const now = Date.now();
      setPendingMap((prev) => {
        let changed = false;
        const next: Record<string, { seg: Segment; updatedAt: number }> = {};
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
      {entries.map(({ seg: p }) => {
        const color = p.speaker_color || (p.is_self ? "#2ec28b" : "#58b8ff");
        const stable = p.stable_text || "";
        const full = p.dutch || "";
        const split =
          stable.length > 0 && full.toLowerCase().startsWith(stable.toLowerCase());
        return (
          <div
            key={`pending-${p.channel || p.id}`}
            className="seg-row pending"
            style={{ ["--spk-color" as string]: color }}
          >
            <div className="seg-head">
              <span className="seg-speaker static">
                <span className="spk-dot pulse" style={{ background: color }} />
                <span className="seg-speaker-name">
                  {p.speaker || (p.is_self ? "You" : "Listening…")}
                </span>
              </span>
            </div>
            <div className="seg-primary live-draft">
              {split && <span className="draft-stable">{full.slice(0, stable.length)}</span>}
              <span className="draft-tail">{split ? full.slice(stable.length) : full}</span>
            </div>
          </div>
        );
      })}
    </>
  );
});

const EMPTY_SLIDES: MeetingSlide[] = [];
const EMPTY_IDIOMS: IdiomNote[] = [];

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
  slides = EMPTY_SLIDES,
  idiomNotes = EMPTY_IDIOMS,
  hasAudio = false,
  playingOffsetMs = null,
  onPlayAudioAt,
  onSpeakerAssigned,
  onToggleBookmark,
  onSegmentEdited,
  onReidentifySpeakers,
  onOpenSlide,
  onError,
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

  const [showSource, setShowSource] = useState(true);
  const [searchOpen, setSearchOpen] = useState(false);
  const [searchQuery, setSearchQuery] = useState("");
  const deferredQuery = useDeferredValue(searchQuery.trim());
  const [speakerFilter, setSpeakerFilter] = useState<string | null>(null);
  const [flaggedOnly, setFlaggedOnly] = useState(false);
  const [editingSegmentId, setEditingSegmentId] = useState<string | null>(null);
  const [pulsingSegmentId, setPulsingSegmentId] = useState<string | null>(null);
  const [reidentifying, setReidentifying] = useState(false);
  const [atBottom, setAtBottom] = useState(true);
  const [unreadCount, setUnreadCount] = useState(0);
  const [hasLivePending, setHasLivePending] = useState(false);
  const [scrollWindow, setScrollWindow] = useState({ top: 0, height: 700 });

  // Streamlined 2-choice speaker popover + collapsed Advanced split
  const [popover, setPopover] = useState<{
    seg: Segment;
    top: number;
    left: number;
    fromHereCount: number;
    clusterCount: number;
    isMidTurn: boolean;
  } | null>(null);
  const [popName, setPopName] = useState("");
  const [popScope, setPopScope] = useState<"single" | "cluster" | "from_here">("cluster");
  const [popAdvanced, setPopAdvanced] = useState(false);
  const [popSaving, setPopSaving] = useState(false);
  const [repairPop, setRepairPop] = useState<{
    seg: Segment;
    corr: AiCorrection;
    top: number;
    left: number;
  } | null>(null);
  const [repairBusy, setRepairBusy] = useState(false);

  useEffect(() => {
    if (!popover && !repairPop) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        setPopover(null);
        setRepairPop(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [popover, repairPop]);

  useEffect(() => {
    if (searchTrigger > 0) {
      setSearchOpen(true);
      window.setTimeout(() => searchInputRef.current?.focus(), 20);
    }
  }, [searchTrigger]);

  useEffect(() => {
    setSpeakerFilter(null);
    setFlaggedOnly(false);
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

  const { meetingSpeakers, flaggedCount } = useMemo(() => {
    const map = new Map<string, { name: string; color: string }>();
    let flagged = 0;
    for (const s of segments) {
      if (!s.is_final) continue;
      if (s.bookmarked) flagged += 1;
      if (s.speaker && !map.has(s.speaker)) {
        map.set(s.speaker, {
          name: s.speaker,
          color: s.speaker_color || (s.is_self ? "#2ec28b" : "#58b8ff"),
        });
      }
    }
    return { meetingSpeakers: Array.from(map.values()), flaggedCount: flagged };
  }, [segments]);

  const idiomBySegId = useMemo(() => {
    const m = new Map<string, IdiomNote[]>();
    for (const n of idiomNotes) {
      if (!n.seg_id) continue;
      const list = m.get(n.seg_id) ?? [];
      list.push(n);
      m.set(n.seg_id, list);
    }
    return m;
  }, [idiomNotes]);

  const preparedRows = useMemo<PreparedRow[]>(() => {
    const q = deferredQuery.toLowerCase();
    const out: PreparedRow[] = [];
    let prevSeg: Segment | null = null;
    let prevMs = 0;
    let slideIdx = 0;
    const sortedSlides = [...slides].sort((a, b) => a.offset_ms - b.offset_ms);

    for (let i = 0; i < segments.length; i++) {
      const s = segments[i];
      if (!s.is_final) continue;
      if (flaggedOnly && !s.bookmarked) continue;
      if (speakerFilter && s.speaker !== speakerFilter) continue;
      if (q) {
        const hit =
          s.dutch.toLowerCase().includes(q) ||
          (s.english ?? "").toLowerCase().includes(q) ||
          (s.speaker ?? "").toLowerCase().includes(q);
        if (!hit) continue;
      }

      const { ms, label } = parseSegmentTime(s.started_at);
      const groupedWithPrev =
        !!prevSeg &&
        !!s.speaker &&
        prevSeg.speaker === s.speaker &&
        Math.abs(ms - prevMs) < 45_000;

      const attachedSlides: MeetingSlide[] = [];
      if (typeof s.offset_ms === "number" && !q && !speakerFilter && !flaggedOnly) {
        while (slideIdx < sortedSlides.length && sortedSlides[slideIdx].offset_ms <= s.offset_ms) {
          attachedSlides.push(sortedSlides[slideIdx]);
          slideIdx += 1;
        }
      }

      out.push({ seg: s, groupedWithPrev, timeLabel: label, attachedSlides });
      prevSeg = s;
      prevMs = ms;
    }
    return out;
  }, [segments, slides, speakerFilter, flaggedOnly, deferredQuery]);

  const hasFinal = useMemo(() => segments.some((s) => s.is_final), [segments]);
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

  const lastSeg = segments.length > 0 ? segments[segments.length - 1] : null;
  const lastSegSig = lastSeg
    ? `${lastSeg.id}:${lastSeg.dutch.length}:${lastSeg.english?.length ?? -1}`
    : "";
  const prevLenRef = useRef(segments.length);

  useEffect(() => {
    if (!scrollRef.current) return;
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

  useEffect(() => {
    if (!highlightSegmentId) return;
    pendingJumpIdRef.current = highlightSegmentId;
    setSpeakerFilter(null);
    setFlaggedOnly(false);
    setSearchQuery("");
  }, [highlightSegmentId, highlightTick]);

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
    }, 2400);

    const scrollToNode = () => {
      const container = scrollRef.current;
      if (!container) return;
      const esc =
        typeof CSS !== "undefined" && CSS.escape
          ? CSS.escape(targetId)
          : targetId.replace(/"/g, '\\"');
      const node = container.querySelector(`[data-segment-id="${esc}"]`) as HTMLElement | null;
      if (node) node.scrollIntoView({ block: "center", behavior: "smooth" });
    };

    if (isVirtualized) {
      let offset = 0;
      for (let i = 0; i < idx; i++) {
        offset += rowHeightsRef.current.get(preparedRows[i].seg.id) ?? EST_ROW_HEIGHT;
      }
      const viewH = scrollRef.current?.clientHeight || 700;
      const targetTop = Math.max(0, Math.round(offset - viewH / 3));
      if (scrollRef.current) scrollRef.current.scrollTop = targetTop;
      setScrollWindow({ top: targetTop, height: viewH });
      window.requestAnimationFrame(() => window.requestAnimationFrame(scrollToNode));
    } else {
      window.requestAnimationFrame(scrollToNode);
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
      if (nearBottom) setUnreadCount(0);
      else if (isVirtualized) {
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

  const virtualSlice = useMemo(() => {
    const n = preparedRows.length;
    if (n <= VIRTUAL_THRESHOLD) {
      return { startIdx: 0, endIdx: n, topPad: 0, bottomPad: 0 };
    }
    const heights = rowHeightsRef.current;
    const offsets = new Float64Array(n + 1);
    for (let i = 0; i < n; i++) {
      offsets[i + 1] = offsets[i] + (heights.get(preparedRows[i].seg.id) ?? EST_ROW_HEIGHT);
    }
    const totalH = offsets[n];
    if (atBottom) {
      const startIdx = Math.max(0, n - 70);
      return { startIdx, endIdx: n, topPad: Math.round(offsets[startIdx]), bottomPad: 0 };
    }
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
      const all = segmentsRef.current;
      const idx = all.findIndex((s) => s.id === seg.id);
      let fromHereCount = 1;
      let clusterCount = 1;
      if (idx >= 0) {
        fromHereCount = 0;
        for (let i = idx; i < all.length; i++) {
          const s = all[i];
          if (!s.is_final) continue;
          const same =
            s.channel === seg.channel &&
            (seg.speaker_cluster_id
              ? s.speaker_cluster_id === seg.speaker_cluster_id
              : s.speaker === seg.speaker);
          if (s.id === seg.id || same) fromHereCount += 1;
          else break;
        }
        if (fromHereCount === 0) fromHereCount = 1;
        clusterCount = seg.speaker_cluster_id
          ? all.filter((s) => s.speaker_cluster_id === seg.speaker_cluster_id).length
          : fromHereCount;
      }
      setPopover({
        seg,
        top: Math.max(54, Math.min(window.innerHeight - 300, rect.bottom + 6)),
        left: Math.max(12, Math.min(window.innerWidth - 296, rect.left)),
        fromHereCount,
        clusterCount,
        isMidTurn: groupedWithPrev,
      });
      const isAnon = !seg.speaker_profile_id && /^Speaker \d+$/i.test(seg.speaker ?? "");
      setPopName(groupedWithPrev || isAnon ? "" : seg.speaker || "");
      setPopScope(groupedWithPrev ? "single" : seg.speaker_cluster_id ? "cluster" : "single");
      setPopAdvanced(false);
    },
    [],
  );

  const submitSpeaker = async (targetProfileId?: string, overrideName?: string) => {
    if (!popover || popSaving) return;
    const nameToUse = (overrideName ?? popName).trim();
    if (!targetProfileId && !nameToUse) return;
    setPopSaving(true);
    try {
      await api.assignSegmentSpeaker({
        meetingId,
        segmentId: popover.seg.id,
        targetProfileId,
        newName: targetProfileId ? undefined : nameToUse,
        applyToCluster: popScope === "cluster",
        scope: popScope,
        remember: true,
      });
      setPopover(null);
      onSpeakerAssigned?.();
    } catch (err) {
      onError?.(`speaker label: ${err}`);
    } finally {
      setPopSaving(false);
    }
  };

  const handleClickRepair = useCallback(
    (seg: Segment, corr: AiCorrection, rect: DOMRect) => {
      setPopover(null);
      setRepairPop({
        seg,
        corr,
        top: Math.max(54, Math.min(window.innerHeight - 190, rect.bottom + 6)),
        left: Math.max(12, Math.min(window.innerWidth - 310, rect.left)),
      });
    },
    [],
  );

  const handleRevertRepair = async () => {
    if (!repairPop || repairBusy) return;
    setRepairBusy(true);
    try {
      const updated = await api.revertSegmentCorrection({
        meetingId,
        segmentId: repairPop.seg.id,
        correctionId: repairPop.corr.id,
      });
      setRepairPop(null);
      onSegmentEdited?.(updated);
    } catch (err) {
      onError?.(`revert repair: ${err}`);
    } finally {
      setRepairBusy(false);
    }
  };

  const handleConfirmRepairVocab = async () => {
    if (!repairPop || repairBusy) return;
    setRepairBusy(true);
    try {
      const updated = await api.confirmSegmentCorrection({
        meetingId,
        segmentId: repairPop.seg.id,
        correctionId: repairPop.corr.id,
        addToVocab: true,
      });
      const added = repairPop.corr.to;
      setRepairPop(null);
      onSegmentEdited?.(updated, added);
    } catch (err) {
      onError?.(`confirm repair: ${err}`);
    } finally {
      setRepairBusy(false);
    }
  };

  const handleReidentify = async () => {
    if (!onReidentifySpeakers || reidentifying || !hasFinal) return;
    setReidentifying(true);
    try {
      await onReidentifySpeakers();
    } catch (err) {
      onError?.(`re-identify: ${err}`);
    } finally {
      setReidentifying(false);
    }
  };

  const isWaking =
    running && (serverState === "waking" || serverState === "downloading");
  const renderedRows = preparedRows.slice(virtualSlice.startIdx, virtualSlice.endIdx);

  return (
    <section className="transcript-surface">
      {/* Ultra-lean single toolbar: Search · Source toggle · Re-ID */}
      <div className="tr-toolbar">
        <div className="tr-toolbar-left">
          {searchOpen ? (
            <div className="tr-search-input-wrap">
              <SearchIcon size={12} />
              <input
                ref={searchInputRef}
                type="text"
                placeholder="Filter transcript…"
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Escape") {
                    setSearchQuery("");
                    setSearchOpen(false);
                  }
                }}
              />
              <button
                type="button"
                className="icon-ghost"
                onClick={() => {
                  setSearchQuery("");
                  setSearchOpen(false);
                }}
                aria-label="Close search"
              >
                <CloseIcon size={11} />
              </button>
            </div>
          ) : (
            <button
              type="button"
              className="tr-tool-btn"
              onClick={() => {
                setSearchOpen(true);
                window.setTimeout(() => searchInputRef.current?.focus(), 15);
              }}
              title="Search transcript (⌘F)"
            >
              <SearchIcon size={12} />
              <span>Filter</span>
            </button>
          )}
        </div>

        <div className="tr-toolbar-right">
          {showEnglish && (
            <button
              type="button"
              className={`tr-tool-btn${showSource ? " active" : ""}`}
              onClick={() => setShowSource((v) => !v)}
              title="Toggle original source line"
            >
              <span>{showSource ? `${targetLabel} + ${sourceLabel}` : targetLabel}</span>
            </button>
          )}
          {serverConfigured && hasFinal && onReidentifySpeakers && (
            <button
              type="button"
              className="tr-tool-btn"
              disabled={reidentifying}
              onClick={handleReidentify}
              title="Re-match voices against saved profiles"
            >
              <RefreshIcon size={11} className={reidentifying ? "spin" : undefined} />
              <span>{reidentifying ? "Matching…" : "Re-ID"}</span>
            </button>
          )}
        </div>
      </div>

      {(meetingSpeakers.length > 1 || flaggedCount > 0 || flaggedOnly) && (
        <div className="tr-filter-strip">
          <button
            type="button"
            className={`sb-chip${speakerFilter === null && !flaggedOnly ? " active" : ""}`}
            onClick={() => {
              setSpeakerFilter(null);
              setFlaggedOnly(false);
            }}
          >
            All
          </button>
          {(flaggedCount > 0 || flaggedOnly) && (
            <button
              type="button"
              className={`sb-chip${flaggedOnly ? " active" : ""}`}
              onClick={() => setFlaggedOnly((v) => !v)}
            >
              <FlagIcon size={10} />
              <span>{flaggedCount}</span>
            </button>
          )}
          {meetingSpeakers.slice(0, 8).map((sp) => (
            <button
              key={sp.name}
              type="button"
              className={`sb-chip${speakerFilter === sp.name ? " active" : ""}`}
              onClick={() =>
                setSpeakerFilter((cur) => (cur === sp.name ? null : sp.name))
              }
            >
              <span className="spk-dot" style={{ background: sp.color }} />
              <span>{sp.name}</span>
            </button>
          ))}
        </div>
      )}

      {isWaking && (
        <div className="tr-wake-pill">
          <span className="mini-spinner" />
          <span>
            {serverStatusDetail ||
              `Preparing ${shortModelLabel(activeModel)} transcription…`}
          </span>
        </div>
      )}

      <div className="tr-scroll-wrap">
        <div className="tr-scroll scroll" ref={scrollRef} onScroll={onScroll}>
          {preparedRows.length === 0 && !hasLivePending && (
            <div className="tr-empty">
              {segments.length === 0
                ? running
                  ? isWaking
                    ? "Waking transcription engine…"
                    : "Listening for speech…"
                  : "No transcript recorded."
                : "No matching lines."}
            </div>
          )}

          {virtualSlice.topPad > 0 && (
            <div style={{ height: virtualSlice.topPad }} aria-hidden="true" />
          )}

          {renderedRows.map(({ seg, groupedWithPrev, timeLabel, attachedSlides }) => (
            <SegmentRow
              key={seg.id}
              seg={seg}
              meetingId={meetingId}
              groupedWithPrev={groupedWithPrev}
              timeLabel={timeLabel}
              attachedSlides={attachedSlides}
              idiomNotes={idiomBySegId.get(seg.id) ?? EMPTY_IDIOMS}
              showEnglish={showEnglish}
              showSource={showSource}
              sourceLabel={sourceLabel}
              targetLabel={targetLabel}
              searchQuery={deferredQuery}
              isEditing={editingSegmentId === seg.id}
              highlighted={pulsingSegmentId === seg.id}
              hasAudio={hasAudio}
              isPlaying={
                playingOffsetMs !== null &&
                typeof seg.offset_ms === "number" &&
                Math.abs(playingOffsetMs - seg.offset_ms) < 500
              }
              onPlayAudioAt={onPlayAudioAt}
              onClickSpeaker={openSpeakerPopover}
              onToggleBookmark={onToggleBookmark}
              onStartEdit={setEditingSegmentId}
              onCancelEdit={() => setEditingSegmentId(null)}
              onSavedEdit={(updated, kw) => {
                setEditingSegmentId(null);
                onSegmentEdited?.(updated, kw);
              }}
              onClickRepair={handleClickRepair}
              onOpenSlide={onOpenSlide}
              onError={onError}
              onMeasureHeight={isVirtualized ? measureRowHeight : undefined}
            />
          ))}

          {virtualSlice.bottomPad > 0 && (
            <div style={{ height: virtualSlice.bottomPad }} aria-hidden="true" />
          )}

          <LivePendingSection
            running={running}
            hidden={!!speakerFilter || flaggedOnly || !!deferredQuery}
            onActivity={scrollToBottomNow}
            onHasPendingChange={setHasLivePending}
          />
        </div>

        {!atBottom && (
          <button type="button" className="jump-live-btn" onClick={jumpToBottom}>
            <ArrowDownIcon size={12} />
            <span>Jump to live{unreadCount > 0 ? ` · ${unreadCount}` : ""}</span>
          </button>
        )}
      </div>

      {/* Plain-English 2-choice speaker popover (with quiet Advanced split) */}
      {popover && (
        <div className="popover-backdrop subtle" onClick={() => setPopover(null)}>
          <div
            className="speaker-popover-v2"
            style={{ top: popover.top, left: popover.left }}
            role="dialog"
            aria-label="Identify speaker"
            onClick={(e) => e.stopPropagation()}
          >
            <form
              onSubmit={(e) => {
                e.preventDefault();
                submitSpeaker();
              }}
            >
              <input
                type="text"
                autoFocus
                placeholder="Speaker name…"
                value={popName}
                onChange={(e) => setPopName(e.target.value)}
                disabled={popSaving}
              />

              {knownSpeakers.length > 0 && (
                <div className="spk-quick-chips">
                  {knownSpeakers.slice(0, 5).map((ks) => (
                    <button
                      key={ks.id}
                      type="button"
                      className="sb-chip"
                      disabled={popSaving}
                      onClick={() => submitSpeaker(ks.id, ks.name)}
                    >
                      <span className="spk-dot" style={{ background: ks.color }} />
                      <span>{ks.name}</span>
                    </button>
                  ))}
                </div>
              )}

              <div className="spk-seg-toggle" role="radiogroup">
                <button
                  type="button"
                  className={popScope === "single" ? "active" : ""}
                  onClick={() => setPopScope("single")}
                >
                  Just this turn
                </button>
                <button
                  type="button"
                  className={popScope === "cluster" ? "active" : ""}
                  onClick={() => setPopScope("cluster")}
                >
                  All ({popover.clusterCount})
                </button>
              </div>

              {popover.fromHereCount > 1 && (
                <button
                  type="button"
                  className="spk-adv-link"
                  onClick={() => setPopAdvanced((v) => !v)}
                >
                  {popAdvanced ? <ChevronDownIcon size={11} /> : <ChevronRightIcon size={11} />}
                  <span>Advanced: split from here</span>
                </button>
              )}

              {popAdvanced && popover.fromHereCount > 1 && (
                <button
                  type="button"
                  className={`spk-split-btn${popScope === "from_here" ? " active" : ""}`}
                  onClick={() => setPopScope("from_here")}
                >
                  Split turn here onward ({popover.fromHereCount} lines)
                </button>
              )}

              <div className="spk-pop-actions">
                <button type="button" className="btn-ghost-xs" onClick={() => setPopover(null)}>
                  Cancel
                </button>
                <button
                  type="submit"
                  className="btn-accent-xs"
                  disabled={popSaving || !popName.trim()}
                >
                  {popSaving ? "Saving…" : "Save"}
                </button>
              </div>
            </form>
          </div>
        </div>
      )}

      {/* Calm diff popover for self-healed words */}
      {repairPop && (
        <div className="popover-backdrop subtle" onClick={() => setRepairPop(null)}>
          <div
            className="repair-popover"
            style={{ top: repairPop.top, left: repairPop.left }}
            role="dialog"
            aria-label="Transcript repair diff"
            onClick={(e) => e.stopPropagation()}
          >
            <div className="repair-diff-line">
              <span className="repair-from">&ldquo;{repairPop.corr.from}&rdquo;</span>
              <span className="repair-pct">
                {Math.round(Math.max(0, Math.min(1, repairPop.corr.confidence)) * 100)}%
              </span>
              <span className="repair-arrow">→</span>
              <span className="repair-to">&ldquo;{repairPop.corr.to}&rdquo;</span>
            </div>
            <div className="repair-source-line">
              Source: <strong>{repairPop.corr.source}</strong>
              {repairPop.corr.evidence_ref ? ` · ${repairPop.corr.evidence_ref}` : ""}
            </div>
            <div className="repair-actions">
              <button
                type="button"
                className="btn-ghost-xs"
                disabled={repairBusy}
                onClick={handleRevertRepair}
              >
                Revert
              </button>
              <button
                type="button"
                className="btn-ghost-xs"
                onClick={() => {
                  const sid = repairPop.seg.id;
                  setRepairPop(null);
                  setEditingSegmentId(sid);
                }}
              >
                Edit
              </button>
              <button
                type="button"
                className="btn-accent-xs"
                disabled={repairBusy}
                onClick={handleConfirmRepairVocab}
              >
                + Keep in vocab
              </button>
            </div>
          </div>
        </div>
      )}
    </section>
  );
});
