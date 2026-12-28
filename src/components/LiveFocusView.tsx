import { memo, useEffect, useRef, useState } from "react";
import { api, on } from "../lib/tauri";
import { MarkdownText } from "../lib/markdown";
import type {
  AgentCitation,
  AgentTraceStep,
  ContextPack,
  LivePulse,
  LiveRescueMode,
  MeetingSlide,
  Segment,
  SpeakerProfile,
} from "../lib/types";
import { TranscriptPane } from "./TranscriptPane";
import { NotesPane } from "./NotesPane";
import { AgentTracePill } from "./AgentTracePill";
import {
  NoteIcon,
  RefreshIcon,
  SendIcon,
  ShieldIcon,
  SparkleIcon,
} from "./Icons";

interface Props {
  meetingId: string;
  segments: Segment[];
  notes: string;
  slides: MeetingSlide[];
  pulse: LivePulse | null;
  contextPack?: ContextPack | null;
  externalAgentActive?: boolean;
  showEnglish: boolean;
  sourceLabel: string;
  targetLabel: string;
  knownSpeakers: SpeakerProfile[];
  serverConfigured: boolean;
  searchTrigger: number;
  highlightSegmentId: string | null;
  highlightTick: number;
  serverState: string;
  serverStatusDetail: string | null;
  activeModel: string;
  onSpeakerAssigned: () => void;
  onToggleBookmark: (segmentId: string) => Promise<void> | void;
  onSegmentEdited: (updated: Segment, addedKeyword?: string) => void;
  onReidentifySpeakers: () => Promise<number>;
  onCiteSegment: (segmentId: string) => void;
  onOpenSlide: (slide: MeetingSlide, list?: MeetingSlide[]) => void;
  onError: (msg: string) => void;
}

interface RescueTurn {
  id: string;
  role: "user" | "assistant";
  mode?: string;
  text: string;
  citedSegmentIds?: string[];
  citations?: AgentCitation[];
  trace?: AgentTraceStep[];
  latencyMs?: number;
}

const RESCUE_CHIPS: { mode: LiveRescueMode; label: string }[] = [
  { mode: "catch_up", label: "Catch up 2m" },
  { mode: "explain_last", label: "Explain last" },
  { mode: "draft_reply", label: "Draft reply" },
];

/**
 * 62/38 Live Focus workspace driven by real usage data:
 *   Left  (62%): Target-first live transcript with inline idiom notes & slide chips
 *   Right (38%): Live Rescue Rail (calm 3-line Live Pulse + multi-turn Ask + 3 chips)
 *   Notes: Opt-in tab inside the right rail (never steals 65% of live space!)
 */
export const LiveFocusView = memo(function LiveFocusView({
  meetingId,
  segments,
  notes,
  slides,
  pulse,
  contextPack = null,
  externalAgentActive = false,
  showEnglish,
  sourceLabel,
  targetLabel,
  knownSpeakers,
  serverConfigured,
  searchTrigger,
  highlightSegmentId,
  highlightTick,
  serverState,
  serverStatusDetail,
  activeModel,
  onSpeakerAssigned,
  onToggleBookmark,
  onSegmentEdited,
  onReidentifySpeakers,
  onCiteSegment,
  onOpenSlide,
  onError,
}: Props) {
  const [railTab, setRailTab] = useState<"rescue" | "notes">("rescue");
  const [question, setQuestion] = useState("");
  const [turns, setTurns] = useState<RescueTurn[]>([]);
  const [asking, setAsking] = useState(false);
  const [liveTrace, setLiveTrace] = useState<AgentTraceStep[]>([]);
  const [refreshingPulse, setRefreshingPulse] = useState(false);
  const [localPulse, setLocalPulse] = useState<LivePulse | null>(pulse);
  const threadRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    setLocalPulse(pulse);
  }, [pulse]);

  useEffect(() => {
    setTurns([]);
    setQuestion("");
    setLiveTrace([]);
  }, [meetingId]);

  useEffect(() => {
    let cancelled = false;
    let unlisten: (() => void) | null = null;
    on("agent:trace", (step) => {
      if (cancelled) return;
      setLiveTrace((prev) => {
        const idx = prev.findIndex(
          (p) => p.run_id === step.run_id && p.step === step.step,
        );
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

  useEffect(() => {
    const el = threadRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [turns.length, asking]);

  const runRescue = async (mode: LiveRescueMode, promptText?: string) => {
    if (asking) return;
    const clean = promptText?.trim() ?? "";
    if (mode === "ask" && !clean) return;
    setAsking(true);
    setLiveTrace([]);
    const label =
      mode === "ask"
        ? clean
        : mode === "catch_up"
          ? "Catch me up (last 2 min)"
          : mode === "explain_last"
            ? "Explain the last point"
            : "Draft a 1-line reply";
    const userTurn: RescueTurn = {
      id: `u-${Date.now()}`,
      role: "user",
      mode,
      text: label,
    };
    setTurns((prev) => [...prev, userTurn]);
    if (mode === "ask") setQuestion("");

    try {
      const res = await api.agentAsk({
        mode,
        question: label,
        meetingId,
      });
      setTurns((prev) => [
        ...prev,
        {
          id: `a-${Date.now()}`,
          role: "assistant",
          mode,
          text: res.answer,
          citedSegmentIds: res.cited_segment_ids,
          citations: res.citations,
          trace: res.trace,
          latencyMs: res.latency_ms,
        },
      ]);
    } catch {
      try {
        const fallback = await api.liveRescue({
          mode,
          question: mode === "ask" ? clean : undefined,
          meetingId,
        });
        setTurns((prev) => [
          ...prev,
          {
            id: `a-${Date.now()}`,
            role: "assistant",
            mode: fallback.mode,
            text: fallback.answer,
            citedSegmentIds: fallback.cited_segment_ids,
            latencyMs: fallback.latency_ms,
          },
        ]);
      } catch (err) {
        onError(`live rescue: ${err}`);
      }
    } finally {
      setAsking(false);
    }
  };

  const refreshPulse = async () => {
    if (refreshingPulse) return;
    setRefreshingPulse(true);
    try {
      const p = await api.requestLivePulse(meetingId);
      setLocalPulse(p);
    } catch (err) {
      onError(`live pulse: ${err}`);
    } finally {
      setRefreshingPulse(false);
    }
  };

  const activePulse = localPulse && localPulse.meeting_id === meetingId ? localPulse : null;
  const idiomNotes = activePulse?.idiom_notes ?? [];

  return (
    <div className="live-focus">
      <div className="live-stream-col">
        <TranscriptPane
          segments={segments}
          running
          meetingId={meetingId}
          showEnglish={showEnglish}
          sourceLabel={sourceLabel}
          targetLabel={targetLabel}
          knownSpeakers={knownSpeakers}
          serverConfigured={serverConfigured}
          searchTrigger={searchTrigger}
          highlightSegmentId={highlightSegmentId}
          highlightTick={highlightTick}
          serverState={serverState}
          serverStatusDetail={serverStatusDetail}
          activeModel={activeModel}
          slides={slides}
          idiomNotes={idiomNotes}
          onSpeakerAssigned={onSpeakerAssigned}
          onToggleBookmark={onToggleBookmark}
          onSegmentEdited={onSegmentEdited}
          onReidentifySpeakers={onReidentifySpeakers}
          onOpenSlide={(sl) => onOpenSlide(sl, slides)}
          onError={onError}
        />
      </div>

      <aside className="live-rescue-rail">
        <header className="rail-header">
          <div className="segmented-tabs" role="tablist">
            <button
              type="button"
              role="tab"
              aria-selected={railTab === "rescue"}
              className={`seg-tab${railTab === "rescue" ? " active" : ""}`}
              onClick={() => setRailTab("rescue")}
            >
              <SparkleIcon size={12} />
              <span>Live Rescue</span>
            </button>
            <button
              type="button"
              role="tab"
              aria-selected={railTab === "notes"}
              className={`seg-tab${railTab === "notes" ? " active" : ""}`}
              onClick={() => setRailTab("notes")}
            >
              <NoteIcon size={12} />
              <span>Notes</span>
            </button>
          </div>

          {railTab === "rescue" && (
            <div className="rail-head-right">
              {externalAgentActive && (
                <span
                  className="gov-micro-badge"
                  title="Text queries use your configured external endpoint. Audio stays private."
                >
                  <ShieldIcon size={10} />
                  <span>External AI</span>
                </span>
              )}
              <button
                type="button"
                className={`icon-ghost${refreshingPulse ? " spin" : ""}`}
                onClick={refreshPulse}
                disabled={refreshingPulse || segments.length === 0}
                title="Refresh Live Pulse"
                aria-label="Refresh Live Pulse"
              >
                <RefreshIcon size={13} />
              </button>
            </div>
          )}
        </header>

        {railTab === "notes" ? (
          <div className="rail-notes-wrap">
            <NotesPane meetingId={meetingId} notes={notes} onError={onError} />
          </div>
        ) : (
          <div className="rail-rescue-body">
            {/* Hard-capped 2–3 calm static lines — zero streaming shimmer! */}
            <div className="pulse-card">
              <div className="pulse-card-head">
                <span className="pulse-kicker">RIGHT NOW</span>
                {activePulse?.now_topic && (
                  <span className="pulse-topic">{activePulse.now_topic}</span>
                )}
              </div>
              {activePulse?.rolling_2m_digest ? (
                <p className="pulse-digest">{activePulse.rolling_2m_digest}</p>
              ) : contextPack?.brief_md ? (
                <p className="pulse-digest">{contextPack.brief_md}</p>
              ) : (
                <p className="pulse-placeholder">
                  A calm 2-minute summary updates automatically as the conversation progresses.
                </p>
              )}
              {activePulse?.open_question_for_me && (
                <div className="pulse-ask-callout">
                  <span className="pulse-ask-label">Asked of you</span>
                  <span>{activePulse.open_question_for_me}</span>
                </div>
              )}
            </div>

            <div className="rescue-chips">
              {RESCUE_CHIPS.map((c) => (
                <button
                  key={c.mode}
                  type="button"
                  className="rescue-chip"
                  disabled={asking || segments.length === 0}
                  onClick={() => runRescue(c.mode)}
                >
                  {c.label}
                </button>
              ))}
            </div>

            <div className="rescue-thread scroll" ref={threadRef}>
              {turns.length === 0 && !asking && (
                <div className="rescue-empty">
                  Ask anything mid-call — or press <kbd>⌘⇧Space</kbd> from Zoom/Teams without switching windows.
                </div>
              )}
              {turns.map((t) => (
                <div key={t.id} className={`rescue-msg ${t.role}`}>
                  {t.role === "assistant" ? (
                    <>
                      {((t.trace && t.trace.length > 0) ||
                        (t.citations && t.citations.length > 0)) && (
                        <AgentTracePill
                          trace={t.trace ?? []}
                          citations={t.citations ?? []}
                          latencyMs={t.latencyMs}
                          onJumpSegment={onCiteSegment}
                        />
                      )}
                      <MarkdownText text={t.text} />
                      {t.citedSegmentIds && t.citedSegmentIds.length > 0 && (
                        <div className="cite-row">
                          {t.citedSegmentIds.slice(0, 4).map((sid, idx) => (
                            <button
                              key={sid}
                              type="button"
                              className="cite-chip"
                              onClick={() => onCiteSegment(sid)}
                              title="Jump to quote"
                            >
                              Quote {idx + 1}
                            </button>
                          ))}
                        </div>
                      )}
                    </>
                  ) : (
                    <span>{t.text}</span>
                  )}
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
                runRescue("ask", question);
              }}
            >
              <input
                type="text"
                placeholder="Ask or catch up…"
                value={question}
                onChange={(e) => setQuestion(e.target.value)}
                disabled={asking}
              />
              <button
                type="submit"
                className="rescue-send-btn"
                disabled={asking || !question.trim()}
                aria-label="Send"
              >
                <SendIcon size={14} />
              </button>
            </form>
          </div>
        )}
      </aside>
    </div>
  );
});
