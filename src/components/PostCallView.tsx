import { memo, useCallback, useEffect, useMemo, useRef, useState } from "react";
import { api, on } from "../lib/tauri";
import {
  computeMeetingDurationMs,
  formatClock,
  formatDuration,
  formatOffsetMs,
  templateDisplayName,
} from "../lib/format";
import { MarkdownText, toggleMarkdownTaskLine } from "../lib/markdown";
import type {
  AgentAskResult,
  AgentTraceStep,
  Meeting,
  MeetingAudioInfo,
  MeetingBeat,
  MeetingSlide,
  PolishStatus,
  Segment,
  SpeakerProfile,
  SummaryRecord,
  SummaryTemplateId,
  UnknownSpeakerCluster,
} from "../lib/types";
import { TranscriptPane } from "./TranscriptPane";
import { NotesPane } from "./NotesPane";
import { AgentTracePill } from "./AgentTracePill";
import {
  CheckIcon,
  ChevronDownIcon,
  ChevronRightIcon,
  CopyIcon,
  DownloadIcon,
  ImageIcon,
  InspectorIcon,
  MergeIcon,
  MessageIcon,
  PlayIcon,
  RefreshIcon,
  SendIcon,
  ShieldIcon,
  SparkleIcon,
  TrashIcon,
  UsersIcon,
} from "./Icons";

interface Props {
  meeting: Meeting;
  showEnglish: boolean;
  externalAgentActive?: boolean;
  sourceLabel: string;
  targetLabel: string;
  knownSpeakers: SpeakerProfile[];
  serverConfigured: boolean;
  polishStatus: PolishStatus | null;
  searchTrigger: number;
  highlightSegmentId: string | null;
  highlightTick: number;
  onRenameMeeting: (title: string) => void;
  onAutoTitle: () => Promise<void>;
  autoTitling: boolean;
  onSummarize: (template: SummaryTemplateId) => Promise<void>;
  onUpdateSummaryText: (markdown: string) => Promise<void>;
  onCopyMarkdown: () => Promise<boolean>;
  onSpeakerAssigned: () => void;
  onToggleBookmark: (segmentId: string) => Promise<void> | void;
  onSegmentEdited: (updated: Segment, addedKeyword?: string) => void;
  onReidentifySpeakers: () => Promise<number>;
  onAsk: (question: string) => Promise<void>;
  onClickSpeakerPill: (name: string, rect: DOMRect) => void;
  onOpenSlide: (slide: MeetingSlide, list?: MeetingSlide[]) => void;
  onDeleteSlide?: (meetingId: string, slideId: string) => Promise<void> | void;
  onClearSlides?: (meetingId: string) => Promise<void> | void;
  onRequestMerge?: () => void;
  onToast: (msg: string) => void;
  onError: (msg: string) => void;
}

const RECIPES: { id: SummaryTemplateId; label: string; desc: string }[] = [
  { id: "executive", label: "Executive Recap", desc: "Key takeaways & next steps" },
  { id: "followup_email", label: "Follow-up Email", desc: "Ready-to-send recap email" },
  { id: "actions", label: "Action List", desc: "Owners & commitments" },
  { id: "one_on_one", label: "1:1 Check-in", desc: "Topics, blockers & feedback" },
  { id: "technical", label: "Tech Brief", desc: "Architecture & trade-offs" },
];

/**
 * 68ch Editorial Post-Call Document Canvas + collapsible Right Inspector (`⌘\`).
 * - Single clean Executive Recap immediately on Stop (zero 5-tab template bar clutter!)
 * - `/` Recipes dropdown backed by SQLite `(meeting_id, template)` PK (never overwrites!)
 * - 5–7 collapsible Living Beat Chapters
 * - Top-3 Unknown Voice Cluster quick-label pill
 * - Hover-only `▶` local `.m4a` snippet replay via hidden `<audio>` element
 */
export const PostCallView = memo(function PostCallView({
  meeting,
  showEnglish,
  externalAgentActive = false,
  sourceLabel,
  targetLabel,
  knownSpeakers,
  serverConfigured,
  polishStatus,
  searchTrigger,
  highlightSegmentId,
  highlightTick,
  onRenameMeeting,
  onAutoTitle,
  autoTitling,
  onSummarize,
  onUpdateSummaryText,
  onCopyMarkdown,
  onSpeakerAssigned,
  onToggleBookmark,
  onSegmentEdited,
  onReidentifySpeakers,
  onAsk,
  onClickSpeakerPill,
  onOpenSlide,
  onDeleteSlide,
  onClearSlides,
  onRequestMerge,
  onToast,
  onError,
}: Props) {
  const [inspectorOpen, setInspectorOpen] = useState(true);
  const [inspectorTab, setInspectorTab] = useState<"transcript" | "ask" | "slides">("transcript");
  const [activeTemplate, setActiveTemplate] = useState<SummaryTemplateId>("executive");
  const [summariesMap, setSummariesMap] = useState<Record<string, SummaryRecord>>(
    meeting.summaries_by_template ?? {},
  );
  const [beats, setBeats] = useState<MeetingBeat[]>(meeting.beats ?? []);
  const [slides, setSlides] = useState<MeetingSlide[]>([]);
  const [audioInfo, setAudioInfo] = useState<MeetingAudioInfo | null>(null);
  const [clusters, setClusters] = useState<UnknownSpeakerCluster[]>([]);
  const [triageOpen, setTriageOpen] = useState(false);
  const [triageIdx, setTriageIdx] = useState(0);
  const [triageName, setTriageName] = useState("");
  const [beatsExpanded, setBeatsExpanded] = useState(false);
  const [notesExpanded, setNotesExpanded] = useState(Boolean(meeting.notes?.trim()));
  const [recipesOpen, setRecipesOpen] = useState(false);
  const [exportOpen, setExportOpen] = useState(false);
  const [generating, setGenerating] = useState(false);
  const [editingTitle, setEditingTitle] = useState<string | null>(null);
  const [copied, setCopied] = useState(false);
  const [noMcp, setNoMcp] = useState(Boolean(meeting.no_mcp));
  const [keepLocal, setKeepLocal] = useState(
    Boolean(meeting.no_external_llm && meeting.no_external_context),
  );
  const [askInput, setAskInput] = useState("");
  const [asking, setAsking] = useState(false);
  const [liveTrace, setLiveTrace] = useState<AgentTraceStep[]>([]);
  const [agentTurns, setAgentTurns] = useState<
    { question: string; res: AgentAskResult }[]
  >([]);
  const [playingOffsetMs, setPlayingOffsetMs] = useState<number | null>(null);
  const [localHighlight, setLocalHighlight] = useState<{ id: string; tick: number } | null>(null);
  const [confirmClearSlides, setConfirmClearSlides] = useState(false);

  const audioRef = useRef<HTMLAudioElement>(null);
  const recipesRef = useRef<HTMLDivElement>(null);
  const exportRef = useRef<HTMLDivElement>(null);
  const audioStopTimer = useRef<number | null>(null);
  const clearSlidesTimer = useRef<number | null>(null);

  useEffect(() => {
    return () => {
      if (clearSlidesTimer.current) window.clearTimeout(clearSlidesTimer.current);
    };
  }, []);

  useEffect(() => {
    const unsubs: (() => void)[] = [];
    let cancelled = false;
    on("slide:deleted", ({ meeting_id, slide_id }) => {
      if (meeting_id !== meeting.id) return;
      setSlides((prev) => {
        const next = prev.filter((s) => s.id !== slide_id);
        if (next.length === 0) {
          setInspectorTab((t) => (t === "slides" ? "transcript" : t));
          setConfirmClearSlides(false);
        }
        return next;
      });
    }).then((fn) => {
      if (cancelled) fn();
      else unsubs.push(fn);
    });
    on("slides:cleared", ({ meeting_id }) => {
      if (meeting_id !== meeting.id) return;
      setSlides([]);
      setConfirmClearSlides(false);
      setInspectorTab((t) => (t === "slides" ? "transcript" : t));
    }).then((fn) => {
      if (cancelled) fn();
      else unsubs.push(fn);
    });
    return () => {
      cancelled = true;
      for (const fn of unsubs) fn();
    };
  }, [meeting.id]);

  const handleOpenSlide = useCallback(
    (sl: MeetingSlide) => onOpenSlide(sl, slides),
    [onOpenSlide, slides],
  );

  const handleDeleteSlide = useCallback(
    async (sl: MeetingSlide) => {
      if (!onDeleteSlide) return;
      await onDeleteSlide(meeting.id, sl.id);
    },
    [meeting.id, onDeleteSlide],
  );

  const handleClearSlidesClick = useCallback(async () => {
    if (!onClearSlides || slides.length === 0) return;
    if (!confirmClearSlides) {
      setConfirmClearSlides(true);
      if (clearSlidesTimer.current) window.clearTimeout(clearSlidesTimer.current);
      clearSlidesTimer.current = window.setTimeout(() => {
        setConfirmClearSlides(false);
        clearSlidesTimer.current = null;
      }, 4000);
      return;
    }
    if (clearSlidesTimer.current) {
      window.clearTimeout(clearSlidesTimer.current);
      clearSlidesTimer.current = null;
    }
    setConfirmClearSlides(false);
    await onClearSlides(meeting.id);
  }, [confirmClearSlides, meeting.id, onClearSlides, slides.length]);

  // Sync per-meeting async metadata (summaries cache, beats, slides, audio, unknown clusters).
  useEffect(() => {
    let cancelled = false;
    setEditingTitle(null);
    setNoMcp(Boolean(meeting.no_mcp));
    setKeepLocal(Boolean(meeting.no_external_llm && meeting.no_external_context));
    setAgentTurns([]);
    setLiveTrace([]);
    setActiveTemplate(
      (meeting.summary_template as SummaryTemplateId) || "executive",
    );
    setSummariesMap(meeting.summaries_by_template ?? {});
    setBeats(meeting.beats ?? []);
    setNotesExpanded(Boolean(meeting.notes?.trim()));
    setTriageOpen(false);
    setTriageIdx(0);
    setLocalHighlight(null);
    setConfirmClearSlides(false);
    if (clearSlidesTimer.current) {
      window.clearTimeout(clearSlidesTimer.current);
      clearSlidesTimer.current = null;
    }

    api
      .getMeetingSummaries(meeting.id)
      .then((list) => {
        if (cancelled) return;
        const next: Record<string, SummaryRecord> = {};
        for (const r of list) next[r.template] = r;
        setSummariesMap(next);
      })
      .catch(() => {});

    api
      .getMeetingBeats(meeting.id)
      .then((b) => {
        if (!cancelled && b.length > 0) setBeats(b);
      })
      .catch(() => {});

    api
      .getMeetingSlides(meeting.id)
      .then((s) => {
        if (!cancelled) setSlides(s);
      })
      .catch(() => {});

    api
      .getMeetingAudioInfo(meeting.id)
      .then((a) => {
        if (!cancelled) setAudioInfo(a);
      })
      .catch(() => {});

    api
      .getUnknownSpeakerClusters(meeting.id)
      .then((c) => {
        if (!cancelled) setClusters(c.slice(0, 3));
      })
      .catch(() => {});

    return () => {
      cancelled = true;
    };
  }, [meeting.id, meeting.summary_template, meeting.summaries_by_template, meeting.beats, meeting.notes]);

  // Keyboard toggle `⌘\` for Right Inspector.
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.metaKey && e.key === "\\") {
        e.preventDefault();
        setInspectorOpen((v) => !v);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);

  useEffect(() => {
    if (highlightSegmentId) {
      setInspectorOpen(true);
      setInspectorTab("transcript");
    }
  }, [highlightSegmentId, highlightTick]);

  useEffect(() => {
    if (!recipesOpen && !exportOpen) return;
    const onDown = (e: MouseEvent) => {
      if (recipesOpen && recipesRef.current && !recipesRef.current.contains(e.target as Node)) {
        setRecipesOpen(false);
      }
      if (exportOpen && exportRef.current && !exportRef.current.contains(e.target as Node)) {
        setExportOpen(false);
      }
    };
    window.addEventListener("mousedown", onDown);
    return () => window.removeEventListener("mousedown", onDown);
  }, [recipesOpen, exportOpen]);

  useEffect(() => {
    return () => {
      if (audioStopTimer.current) window.clearTimeout(audioStopTimer.current);
    };
  }, []);

  const playAudioAt = useCallback(
    (offsetMs: number) => {
      const el = audioRef.current;
      if (!el || !audioInfo?.exists || !audioInfo.url) return;
      if (audioStopTimer.current) window.clearTimeout(audioStopTimer.current);
      el.currentTime = Math.max(0, offsetMs / 1000);
      setPlayingOffsetMs(offsetMs);
      el.play().catch(() => {});
      // Play a crisp ~12s context snippet; pause cleanly after.
      audioStopTimer.current = window.setTimeout(() => {
        el.pause();
        setPlayingOffsetMs(null);
      }, 12_000);
    },
    [audioInfo],
  );

  const jumpToSegment = useCallback((segId: string) => {
    setInspectorOpen(true);
    setInspectorTab("transcript");
    setLocalHighlight({ id: segId, tick: Date.now() });
  }, []);

  const runRecipe = async (tpl: SummaryTemplateId, forceRefresh = false) => {
    setActiveTemplate(tpl);
    setRecipesOpen(false);
    const cached = summariesMap[tpl];
    if (cached && !forceRefresh) return;
    setGenerating(true);
    try {
      await onSummarize(tpl);
      const fresh = await api.getMeetingSummaries(meeting.id);
      const next: Record<string, SummaryRecord> = {};
      for (const r of fresh) next[r.template] = r;
      setSummariesMap(next);
    } catch {
      /* parent reports error */
    } finally {
      setGenerating(false);
    }
  };

  const handleToggleTask = useCallback(
    (lineIdx: number, checked: boolean) => {
      const current = summariesMap[activeTemplate]?.summary ?? meeting.summary ?? "";
      if (!current) return;
      const next = toggleMarkdownTaskLine(current, lineIdx, checked);
      if (next !== current) {
        setSummariesMap((prev) => ({
          ...prev,
          [activeTemplate]: {
            template: activeTemplate,
            summary: next,
            updated_at: new Date().toISOString(),
          },
        }));
        onUpdateSummaryText(next);
      }
    },
    [summariesMap, activeTemplate, meeting.summary, onUpdateSummaryText],
  );

  const handleCopy = async () => {
    const ok = await onCopyMarkdown();
    if (ok) {
      setCopied(true);
      onToast("Copied Markdown");
      window.setTimeout(() => setCopied(false), 1600);
    }
  };

  const handleExportFile = async (kind: "md" | "raw" | "cleaned" | "json") => {
    setExportOpen(false);
    try {
      const path =
        kind === "md"
          ? await api.exportMeetingMarkdown(meeting.id)
          : kind === "raw"
            ? await api.exportRawTranscriptFile(meeting.id)
            : kind === "cleaned"
              ? await api.exportCleanedTranslatedTranscriptFile(meeting.id)
              : await api.exportMeetingJson(meeting.id);
      onToast(`Saved ${path.replace(/^\/Users\/[^/]+/, "~")}`);
    } catch (err) {
      onError(`export: ${err}`);
    }
  };

  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | null = null;
    on("agent:trace", (step) => {
      if (cancelled) return;
      setLiveTrace((prev) => {
        const idx = prev.findIndex((p) => p.run_id === step.run_id && p.step === step.step);
        if (idx >= 0) {
          const next = prev.slice();
          next[idx] = step;
          return next;
        }
        return [...prev.slice(-7), step];
      });
    })
      .then((fn) => {
        if (cancelled) fn();
        else unlisten = fn;
      })
      .catch(() => {});
    return () => {
      cancelled = true;
      unlisten?.();
    };
  }, []);

  const submitAsk = async () => {
    const q = askInput.trim();
    if (!q || asking) return;
    setAsking(true);
    setLiveTrace([]);
    setAskInput("");
    try {
      const res = await api.agentAsk({
        question: q,
        mode: "ask",
        meetingId: meeting.id,
      });
      setAgentTurns((prev) => [...prev, { question: q, res }]);
    } catch {
      try {
        await onAsk(q);
      } catch {
        /* parent surfaces error */
      }
    } finally {
      setAsking(false);
    }
  };

  const activeCluster = clusters[triageIdx] ?? null;

  const confirmClusterLabel = async (nameOverride?: string, profileId?: string) => {
    if (!activeCluster || activeCluster.sample_segment_ids.length === 0) return;
    const clean = (nameOverride ?? triageName).trim();
    if (!profileId && !clean) return;
    try {
      await api.assignSegmentSpeaker({
        meetingId: meeting.id,
        segmentId: activeCluster.sample_segment_ids[0],
        targetProfileId: profileId,
        newName: profileId ? undefined : clean,
        applyToCluster: true,
        remember: true,
        scope: "cluster",
      });
      onSpeakerAssigned();
      const remaining = clusters.filter((_, i) => i !== triageIdx);
      setClusters(remaining);
      setTriageName("");
      setTriageIdx(0);
      if (remaining.length === 0) setTriageOpen(false);
      onToast(`Labeled voice as ${clean || "speaker"}`);
    } catch (err) {
      onError(`label voice: ${err}`);
    }
  };

  const namedSpeakers = useMemo(() => {
    const seen = new Map<string, string>();
    for (const s of meeting.segments) {
      if (!s.is_final || !s.speaker) continue;
      if (!seen.has(s.speaker)) {
        seen.set(s.speaker, s.speaker_color || (s.is_self ? "#2ec28b" : "#58b8ff"));
      }
    }
    return Array.from(seen.entries()).map(([name, color]) => ({ name, color }));
  }, [meeting.segments]);

  const dur = formatDuration(
    computeMeetingDurationMs({
      started_at: meeting.started_at,
      ended_at: meeting.ended_at,
      duration_ms: audioInfo?.duration_ms ?? meeting.audio_duration_ms,
    }),
  );

  const hasFinal = meeting.segments.some((s) => s.is_final && s.dutch.trim().length > 0);
  const displayedSummary =
    summariesMap[activeTemplate]?.summary ??
    (activeTemplate === (meeting.summary_template || "executive") ? meeting.summary : null);
  const isPolishing =
    polishStatus &&
    polishStatus.meeting_id === meeting.id &&
    (polishStatus.state === "running" || polishStatus.state === "queued");
  const isRefined =
    meeting.polish_state === "completed" ||
    (polishStatus?.meeting_id === meeting.id && polishStatus.state === "completed");

  const effectiveHighlightId = localHighlight?.id ?? highlightSegmentId;
  const effectiveHighlightTick = localHighlight?.tick ?? highlightTick;

  return (
    <div className="postcall-shell">
      {audioInfo?.exists && audioInfo.url && (
        <audio
          ref={audioRef}
          src={audioInfo.url}
          preload="none"
          onEnded={() => setPlayingOffsetMs(null)}
        />
      )}

      <main className="doc-canvas scroll">
        <article className="doc-article">
          <div className="doc-meta-top">
            <span className="doc-date">
              {new Date(meeting.started_at).toLocaleDateString(undefined, {
                weekday: "short",
                month: "short",
                day: "numeric",
                year: "numeric",
              })}
              {" · "}
              {formatClock(meeting.started_at)}
              {dur ? ` · ${dur}` : ""}
            </span>

            {isPolishing && (
              <span className="doc-state-pill">
                <span className="mini-spinner" />
                <span>Refining transcript…</span>
              </span>
            )}
            {!isPolishing && isRefined && (
              <span className="doc-state-pill done">
                <CheckIcon size={11} />
                <span>Refined</span>
              </span>
            )}
            {externalAgentActive && !keepLocal && (
              <span
                className="gov-micro-badge"
                title="Summaries & Ask route text to your configured external endpoint."
              >
                <ShieldIcon size={10} />
                <span>External AI</span>
              </span>
            )}
          </div>

          {editingTitle !== null ? (
            <input
              className="doc-title-input"
              autoFocus
              value={editingTitle}
              onChange={(e) => setEditingTitle(e.target.value)}
              onBlur={() => {
                const next = editingTitle.trim();
                if (next && next !== meeting.title) onRenameMeeting(next);
                setEditingTitle(null);
              }}
              onKeyDown={(e) => {
                if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                if (e.key === "Escape") setEditingTitle(null);
              }}
            />
          ) : (
            <h1
              className="doc-title"
              onClick={() => setEditingTitle(meeting.title)}
              title="Click to rename"
            >
              {meeting.title}
            </h1>
          )}

          <div className="doc-participants">
            {namedSpeakers.slice(0, 8).map((sp) => (
              <button
                key={sp.name}
                type="button"
                className="doc-speaker-pill"
                onClick={(e) =>
                  onClickSpeakerPill(sp.name, e.currentTarget.getBoundingClientRect())
                }
                title="View speaker history"
              >
                <span className="spk-dot" style={{ background: sp.color }} />
                <span>{sp.name}</span>
              </button>
            ))}
            {(meeting.tags ?? []).map((t) => (
              <span key={t} className="doc-tag">
                #{t}
              </span>
            ))}
          </div>

          {/* Action bar: clean single row, `/` Recipes instead of 5-tab template bar */}
          <div className="doc-action-bar">
            <div className="menu-anchor" ref={recipesRef}>
              <button
                type="button"
                className="doc-action-btn"
                onClick={() => setRecipesOpen((v) => !v)}
              >
                <SparkleIcon size={13} />
                <span>{templateDisplayName(activeTemplate)}</span>
                <ChevronDownIcon size={12} />
              </button>
              {recipesOpen && (
                <div className="popover-menu left" role="menu">
                  {RECIPES.map((r) => (
                    <button
                      key={r.id}
                      type="button"
                      className="menu-item stacked"
                      onClick={() => runRecipe(r.id)}
                    >
                      <span className="menu-item-top">
                        <span>{r.label}</span>
                        {summariesMap[r.id] && (
                          <CheckIcon size={12} className="menu-check" />
                        )}
                      </span>
                      <span className="menu-item-sub">{r.desc}</span>
                    </button>
                  ))}
                  {hasFinal && (
                    <>
                      <div className="menu-sep" />
                      <button
                        type="button"
                        className="menu-item"
                        onClick={() => {
                          setRecipesOpen(false);
                          onAutoTitle();
                        }}
                        disabled={autoTitling}
                      >
                        <SparkleIcon size={12} />
                        <span>{autoTitling ? "Updating title…" : "Refresh title & tags"}</span>
                      </button>
                    </>
                  )}
                </div>
              )}
            </div>

            {hasFinal && (
              <button
                type="button"
                className="doc-action-btn ghost"
                disabled={generating}
                onClick={() => runRecipe(activeTemplate, true)}
                title="Regenerate current view"
              >
                <RefreshIcon size={12} />
                <span>{generating ? "Generating…" : displayedSummary ? "Refresh" : "Generate"}</span>
              </button>
            )}

            <button
              type="button"
              className="doc-action-btn ghost"
              onClick={handleCopy}
            >
              {copied ? <CheckIcon size={12} /> : <CopyIcon size={12} />}
              <span>{copied ? "Copied" : "Copy"}</span>
            </button>

            {onRequestMerge && (
              <button
                type="button"
                className="doc-action-btn ghost"
                onClick={onRequestMerge}
                title="Merge this meeting into another"
              >
                <MergeIcon size={12} />
                <span>Merge</span>
              </button>
            )}

            <div className="menu-anchor" ref={exportRef}>
              <button
                type="button"
                className="doc-action-btn ghost"
                onClick={() => setExportOpen((v) => !v)}
              >
                <DownloadIcon size={12} />
                <span>Export</span>
              </button>
              {exportOpen && (
                <div className="popover-menu left" role="menu">
                  <button
                    type="button"
                    className="menu-item"
                    onClick={() => handleExportFile("md")}
                  >
                    <span>Markdown (.md)</span>
                  </button>
                  <button
                    type="button"
                    className="menu-item"
                    onClick={() => handleExportFile("raw")}
                  >
                    <span>Raw transcript (.txt)</span>
                  </button>
                  <button
                    type="button"
                    className="menu-item"
                    onClick={() => handleExportFile("cleaned")}
                  >
                    <span>Cleaned &amp; translated (.txt)</span>
                  </button>
                  <button
                    type="button"
                    className="menu-item"
                    onClick={() => handleExportFile("json")}
                  >
                    <span>Full backup (.json)</span>
                  </button>
                  <div className="menu-sep" />
                  <button
                    type="button"
                    className="menu-item"
                    onClick={async () => {
                      const next = !keepLocal;
                      setKeepLocal(next);
                      setExportOpen(false);
                      try {
                        await api.setMeetingPrivacyFlags({
                          id: meeting.id,
                          noExternalLlm: next,
                          noExternalContext: next,
                        });
                        onToast(
                          next
                            ? "100% local — external AI & context disabled"
                            : "External AI & context allowed",
                        );
                      } catch (err) {
                        setKeepLocal(!next);
                        onError(`privacy flag: ${err}`);
                      }
                    }}
                  >
                    <span>Keep 100% local (no external AI)</span>
                    {keepLocal && <CheckIcon size={12} className="menu-check" />}
                  </button>
                  <button
                    type="button"
                    className="menu-item"
                    onClick={async () => {
                      const next = !noMcp;
                      setNoMcp(next);
                      setExportOpen(false);
                      try {
                        await api.setMeetingPrivacyFlags({
                          id: meeting.id,
                          noMcp: next,
                        });
                        onToast(next ? "Hidden from MCP clients" : "Visible to MCP clients");
                      } catch (err) {
                        setNoMcp(!next);
                        onError(`MCP flag: ${err}`);
                      }
                    }}
                  >
                    <span>Exclude from MCP</span>
                    {noMcp && <CheckIcon size={12} className="menu-check" />}
                  </button>
                </div>
              )}
            </div>

            <div className="doc-action-spacer" />

            <button
              type="button"
              className={`doc-action-btn ghost${inspectorOpen ? " active" : ""}`}
              onClick={() => setInspectorOpen((v) => !v)}
              title="Toggle transcript & Q&A inspector (⌘\)"
            >
              <InspectorIcon size={13} />
              <span>Transcript</span>
            </button>
          </div>

          {/* Top-3 Unknown Voice Cluster Triage Pill (never "Review 42 lines"!) */}
          {clusters.length > 0 && (
            <div className="triage-banner">
              {!triageOpen ? (
                <div className="triage-row">
                  <UsersIcon size={14} />
                  <span>
                    Name <strong>{clusters.length}</strong> recurring{" "}
                    {clusters.length === 1 ? "voice" : "voices"} to complete attribution
                  </span>
                  <button
                    type="button"
                    className="btn-accent-xs"
                    onClick={() => {
                      setTriageOpen(true);
                      setTriageName(clusters[0]?.suggested_name || "");
                    }}
                  >
                    Review
                  </button>
                </div>
              ) : activeCluster ? (
                <div className="triage-card">
                  <div className="triage-card-head">
                    <span>
                      Voice {triageIdx + 1} of {clusters.length} ·{" "}
                      {activeCluster.segment_count} turns
                    </span>
                    <button
                      type="button"
                      className="btn-ghost-xs"
                      onClick={() => setTriageOpen(false)}
                    >
                      Done
                    </button>
                  </div>
                  <p className="triage-sample">&ldquo;{activeCluster.sample_text}&rdquo;</p>
                  <div className="triage-controls">
                    <input
                      type="text"
                      value={triageName}
                      onChange={(e) => setTriageName(e.target.value)}
                      placeholder={activeCluster.suggested_name || "Who is speaking?"}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") confirmClusterLabel();
                      }}
                    />
                    <button
                      type="button"
                      className="btn-accent-xs"
                      onClick={() => confirmClusterLabel()}
                      disabled={!triageName.trim()}
                    >
                      Save
                    </button>
                    {clusters.length > 1 && (
                      <button
                        type="button"
                        className="btn-ghost-xs"
                        onClick={() => {
                          const next = (triageIdx + 1) % clusters.length;
                          setTriageIdx(next);
                          setTriageName(clusters[next]?.suggested_name || "");
                        }}
                      >
                        Skip
                      </button>
                    )}
                  </div>
                  {knownSpeakers.length > 0 && (
                    <div className="triage-chips">
                      {knownSpeakers.slice(0, 6).map((ks) => (
                        <button
                          key={ks.id}
                          type="button"
                          className="sb-chip"
                          onClick={() => confirmClusterLabel(ks.name, ks.id)}
                        >
                          {ks.name}
                        </button>
                      ))}
                    </div>
                  )}
                </div>
              ) : null}
            </div>
          )}

          {/* Primary Executive Recap / Selected Recipe */}
          <section className="doc-section">
            {generating && !displayedSummary ? (
              <div className="doc-empty">
                <span className="mini-spinner" />
                <span>Synthesizing {templateDisplayName(activeTemplate)}…</span>
              </div>
            ) : displayedSummary ? (
              <div className={`doc-prose${generating ? " refreshing" : ""}`}>
                <MarkdownText
                  text={displayedSummary}
                  onToggleTask={handleToggleTask}
                />
              </div>
            ) : (
              <div className="doc-empty-card">
                <p>No {templateDisplayName(activeTemplate).toLowerCase()} yet.</p>
                {hasFinal && (
                  <button
                    type="button"
                    className="btn-accent-xs"
                    disabled={generating}
                    onClick={() => runRecipe(activeTemplate, true)}
                  >
                    Generate now
                  </button>
                )}
              </div>
            )}
          </section>

          {/* 5–7 Collapsible Living Beat Chapters */}
          {beats.length > 0 && (
            <section className="doc-section">
              <button
                type="button"
                className="doc-disclosure"
                onClick={() => setBeatsExpanded((v) => !v)}
              >
                {beatsExpanded ? <ChevronDownIcon size={13} /> : <ChevronRightIcon size={13} />}
                <span>Key chapters</span>
                <span className="disclosure-count">{beats.length}</span>
              </button>

              {beatsExpanded && (
                <div className="beats-list">
                  {beats.slice(0, 7).map((b) => (
                    <div key={b.id} className="beat-row">
                      <button
                        type="button"
                        className="beat-time"
                        onClick={() => {
                          if (b.cited_segment_ids[0]) {
                            jumpToSegment(b.cited_segment_ids[0]);
                          } else if (audioInfo?.exists) {
                            playAudioAt(b.start_ms);
                          }
                        }}
                      >
                        {formatOffsetMs(b.start_ms)}
                      </button>
                      <div className="beat-body">
                        <div className="beat-title">{b.title}</div>
                        <div className="beat-summary">{b.summary}</div>
                      </div>
                      {audioInfo?.exists && (
                        <button
                          type="button"
                          className="icon-ghost beat-play"
                          onClick={() => playAudioAt(b.start_ms)}
                          title="Play snippet"
                        >
                          <PlayIcon size={11} />
                        </button>
                      )}
                    </div>
                  ))}
                </div>
              )}
            </section>
          )}

          {/* Post-call slide strip (only shown when slides exist!) */}
          {slides.length > 0 && (
            <section className="doc-section">
              <div className="doc-section-head">
                <div className="doc-section-label">
                  <ImageIcon size={13} />
                  <span>Captured slides ({slides.length})</span>
                </div>
                {onClearSlides && (
                  <button
                    type="button"
                    className={`btn-ghost-xs${confirmClearSlides ? " danger-armed" : ""}`}
                    onClick={handleClearSlidesClick}
                    title={
                      confirmClearSlides
                        ? "Click again to delete all captured slides"
                        : "Delete all captured slides"
                    }
                  >
                    <TrashIcon size={11} />
                    <span>{confirmClearSlides ? `Confirm (${slides.length})?` : "Clear all"}</span>
                  </button>
                )}
              </div>
              <div className="slide-strip">
                {slides.map((sl) => (
                  <div key={sl.id} className="slide-thumb-wrap">
                    <button
                      type="button"
                      className="slide-thumb-card"
                      onClick={() => handleOpenSlide(sl)}
                    >
                      {sl.thumb_url ? (
                        <img src={sl.thumb_url} alt={sl.window_title || "Slide"} loading="lazy" />
                      ) : (
                        <div className="slide-thumb-placeholder">
                          <ImageIcon size={18} />
                        </div>
                      )}
                      <span className="slide-thumb-time">{formatOffsetMs(sl.offset_ms)}</span>
                    </button>
                    {onDeleteSlide && (
                      <button
                        type="button"
                        className="slide-delete-fab"
                        onClick={(e) => {
                          e.stopPropagation();
                          handleDeleteSlide(sl);
                        }}
                        title="Delete slide"
                        aria-label="Delete slide"
                      >
                        <TrashIcon size={11} />
                      </button>
                    )}
                  </div>
                ))}
              </div>
            </section>
          )}

          {/* Optional collapsed Notes disclosure */}
          <section className="doc-section">
            <button
              type="button"
              className="doc-disclosure"
              onClick={() => setNotesExpanded((v) => !v)}
            >
              {notesExpanded ? <ChevronDownIcon size={13} /> : <ChevronRightIcon size={13} />}
              <span>Personal notes</span>
            </button>
            {notesExpanded && (
              <div className="doc-notes-wrap">
                <NotesPane
                  meetingId={meeting.id}
                  notes={meeting.notes ?? ""}
                  onError={onError}
                />
              </div>
            )}
          </section>
        </article>
      </main>

      {inspectorOpen && (
        <aside className="doc-inspector">
          <header className="rail-header">
            <div className="segmented-tabs" role="tablist">
              <button
                type="button"
                role="tab"
                aria-selected={inspectorTab === "transcript"}
                className={`seg-tab${inspectorTab === "transcript" ? " active" : ""}`}
                onClick={() => setInspectorTab("transcript")}
              >
                Transcript
              </button>
              <button
                type="button"
                role="tab"
                aria-selected={inspectorTab === "ask"}
                className={`seg-tab${inspectorTab === "ask" ? " active" : ""}`}
                onClick={() => setInspectorTab("ask")}
              >
                <MessageIcon size={12} />
                <span>Ask</span>
              </button>
              {slides.length > 0 && (
                <button
                  type="button"
                  role="tab"
                  aria-selected={inspectorTab === "slides"}
                  className={`seg-tab${inspectorTab === "slides" ? " active" : ""}`}
                  onClick={() => setInspectorTab("slides")}
                >
                  Slides
                </button>
              )}
            </div>
          </header>

          {inspectorTab === "transcript" && (
            <TranscriptPane
              segments={meeting.segments}
              running={false}
              meetingId={meeting.id}
              showEnglish={showEnglish}
              sourceLabel={sourceLabel}
              targetLabel={targetLabel}
              knownSpeakers={knownSpeakers}
              serverConfigured={serverConfigured}
              searchTrigger={searchTrigger}
              highlightSegmentId={effectiveHighlightId}
              highlightTick={effectiveHighlightTick}
              slides={slides}
              hasAudio={Boolean(audioInfo?.exists && audioInfo.url)}
              playingOffsetMs={playingOffsetMs}
              onPlayAudioAt={audioInfo?.exists ? playAudioAt : undefined}
              onSpeakerAssigned={onSpeakerAssigned}
              onToggleBookmark={onToggleBookmark}
              onSegmentEdited={onSegmentEdited}
              onReidentifySpeakers={onReidentifySpeakers}
              onOpenSlide={handleOpenSlide}
              onError={onError}
            />
          )}

          {inspectorTab === "ask" && (
            <div className="rail-rescue-body">
              <div className="rescue-thread scroll">
                {meeting.chat.length === 0 && agentTurns.length === 0 && !asking && (
                  <div className="rescue-empty">
                    Ask anything across this meeting and your connected context.
                  </div>
                )}
                {meeting.chat.map((m, i) => (
                  <div key={i} className={`rescue-msg ${m.role}`}>
                    {m.role === "assistant" ? (
                      <MarkdownText text={m.content} />
                    ) : (
                      <span>{m.content}</span>
                    )}
                  </div>
                ))}
                {agentTurns.map((t, i) => (
                  <div key={`ag-${i}`} className="agent-turn-pair">
                    <div className="rescue-msg user">{t.question}</div>
                    <div className="rescue-msg assistant">
                      <AgentTracePill
                        trace={t.res.trace}
                        citations={t.res.citations}
                        latencyMs={t.res.latency_ms}
                        onJumpSegment={jumpToSegment}
                      />
                      <MarkdownText text={t.res.answer} />
                    </div>
                  </div>
                ))}
                {asking && (
                  <div className="rescue-msg assistant thinking">
                    <AgentTracePill trace={liveTrace} running />
                  </div>
                )}
              </div>
              <form
                className="rescue-input-bar"
                onSubmit={(e) => {
                  e.preventDefault();
                  submitAsk();
                }}
              >
                <input
                  type="text"
                  placeholder="Ask about this meeting…"
                  value={askInput}
                  onChange={(e) => setAskInput(e.target.value)}
                  disabled={asking}
                />
                <button
                  type="submit"
                  className="rescue-send-btn"
                  disabled={asking || !askInput.trim()}
                  aria-label="Send"
                >
                  <SendIcon size={14} />
                </button>
              </form>
            </div>
          )}

          {inspectorTab === "slides" && (
            <div className="inspector-slides scroll">
              <div className="inspector-slides-head">
                <span className="doc-section-label">
                  <ImageIcon size={12} />
                  <span>Captured slides ({slides.length})</span>
                </span>
                {onClearSlides && slides.length > 0 && (
                  <button
                    type="button"
                    className={`btn-ghost-xs${confirmClearSlides ? " danger-armed" : ""}`}
                    onClick={handleClearSlidesClick}
                    title={
                      confirmClearSlides
                        ? "Click again to delete all captured slides"
                        : "Delete all captured slides"
                    }
                  >
                    <TrashIcon size={11} />
                    <span>{confirmClearSlides ? `Confirm (${slides.length})?` : "Clear all"}</span>
                  </button>
                )}
              </div>
              {slides.map((sl) => (
                <div key={sl.id} className="inspector-slide-wrap">
                  <button
                    type="button"
                    className="inspector-slide-card"
                    onClick={() => handleOpenSlide(sl)}
                  >
                    {sl.thumb_url && (
                      <img src={sl.thumb_url} alt={sl.window_title || "Slide"} loading="lazy" />
                    )}
                    <div className="inspector-slide-meta">
                      <span>{formatOffsetMs(sl.offset_ms)}</span>
                      <span>{sl.window_title}</span>
                    </div>
                    {sl.text && (
                      <div className="inspector-slide-text">
                        {sl.text.slice(0, 140)}
                      </div>
                    )}
                  </button>
                  {onDeleteSlide && (
                    <button
                      type="button"
                      className="slide-delete-fab"
                      onClick={(e) => {
                        e.stopPropagation();
                        handleDeleteSlide(sl);
                      }}
                      title="Delete slide"
                      aria-label="Delete slide"
                    >
                      <TrashIcon size={11} />
                    </button>
                  )}
                </div>
              ))}
            </div>
          )}
        </aside>
      )}
    </div>
  );
});
