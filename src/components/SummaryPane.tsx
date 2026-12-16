import { memo, useCallback, useEffect, useRef, useState } from "react";
import { MarkdownText, toggleMarkdownTaskLine } from "../lib/markdown";
import type { SummaryTemplateId } from "../lib/types";

const TEMPLATES: {
  id: SummaryTemplateId;
  label: string;
  desc: string;
}[] = [
  { id: "executive", label: "Executive", desc: "Key takeaways, decisions & next steps" },
  { id: "actions", label: "Actions", desc: "Action items checklist with owners & deadlines" },
  { id: "one_on_one", label: "1:1", desc: "Check-in notes, feedback, blockers & follow-ups" },
  { id: "technical", label: "Tech", desc: "Architecture decisions, trade-offs & specs" },
  { id: "followup_email", label: "Email", desc: "Ready-to-send recap email" },
];

function isValidTemplate(t?: string | null): t is SummaryTemplateId {
  return TEMPLATES.some((x) => x.id === t);
}

function templateLabel(t?: string | null): string | null {
  const hit = TEMPLATES.find((x) => x.id === t);
  return hit ? hit.label : null;
}

interface Props {
  meetingId?: string;
  summary: string | null;
  summaryTemplate?: SummaryTemplateId | string | null;
  updatedAt: string | null;
  titleEdited?: boolean;
  hasTranscript: boolean;
  autoTitling?: boolean;
  errorTick?: number;
  onSummarize?: (template: SummaryTemplateId) => Promise<void> | void;
  onSummaryTextChange?: (nextMarkdown: string) => Promise<void> | void;
  onCopyMarkdown?: () => Promise<boolean>;
  onAutoTitle?: () => Promise<void> | void;
  onCollapse?: () => void;
}

export const SummaryPane = memo(function SummaryPane({
  meetingId,
  summary,
  summaryTemplate,
  updatedAt,
  titleEdited = false,
  hasTranscript,
  autoTitling = false,
  errorTick = 0,
  onSummarize,
  onSummaryTextChange,
  onCopyMarkdown,
  onAutoTitle,
  onCollapse,
}: Props) {
  const [selectedTemplate, setSelectedTemplate] = useState<SummaryTemplateId>(
    isValidTemplate(summaryTemplate) ? summaryTemplate : "executive",
  );
  const [generating, setGenerating] = useState(false);
  const [copied, setCopied] = useState(false);
  const timeoutRef = useRef<number | null>(null);
  const summaryRef = useRef(summary);
  summaryRef.current = summary;

  useEffect(() => {
    setSelectedTemplate(
      isValidTemplate(summaryTemplate) ? summaryTemplate : "executive",
    );
  }, [meetingId, summaryTemplate]);

  useEffect(() => {
    setGenerating(false);
    if (timeoutRef.current) {
      window.clearTimeout(timeoutRef.current);
      timeoutRef.current = null;
    }
  }, [meetingId, summary, updatedAt, errorTick]);

  useEffect(() => {
    return () => {
      if (timeoutRef.current) window.clearTimeout(timeoutRef.current);
    };
  }, []);

  const trigger = useCallback(
    async (templateOverride?: SummaryTemplateId) => {
      const tpl = templateOverride ?? selectedTemplate;
      if (!onSummarize || generating || !hasTranscript) return;
      setGenerating(true);
      if (timeoutRef.current) window.clearTimeout(timeoutRef.current);
      // Safety fallback so UI can never stay stuck if backend exits quietly.
      timeoutRef.current = window.setTimeout(() => {
        setGenerating(false);
        timeoutRef.current = null;
      }, 90_000);
      try {
        await onSummarize(tpl);
        setGenerating(false);
        if (timeoutRef.current) {
          window.clearTimeout(timeoutRef.current);
          timeoutRef.current = null;
        }
      } catch {
        setGenerating(false);
        if (timeoutRef.current) {
          window.clearTimeout(timeoutRef.current);
          timeoutRef.current = null;
        }
      }
    },
    [onSummarize, generating, hasTranscript, selectedTemplate],
  );

  const handleSelectTemplate = (tpl: SummaryTemplateId) => {
    setSelectedTemplate(tpl);
    if (hasTranscript && onSummarize && !generating && (tpl !== summaryTemplate || !summary)) {
      trigger(tpl);
    }
  };

  const handleToggleTask = useCallback(
    (lineIndex: number, checked: boolean) => {
      const current = summaryRef.current;
      if (!current || !onSummaryTextChange) return;
      const next = toggleMarkdownTaskLine(current, lineIndex, checked);
      if (next !== current) {
        onSummaryTextChange(next);
      }
    },
    [onSummaryTextChange],
  );

  const copyMd = async () => {
    if (!onCopyMarkdown) return;
    const ok = await onCopyMarkdown();
    if (ok) {
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1800);
    }
  };

  const activeTemplateBadge = summary ? templateLabel(summaryTemplate || selectedTemplate) : null;

  return (
    <section className="pane summary-pane">
      <header className="pane-header">
        <div className="pane-header-left">
          <h2>Summary</h2>
          {activeTemplateBadge && (
            <span
              className="summary-template-badge"
              title="Active summary template"
            >
              {activeTemplateBadge}
            </span>
          )}
        </div>
        <div className="pane-sub-row">
          {updatedAt && (
            <span className="pane-sub">
              {new Date(updatedAt).toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
              })}
            </span>
          )}
          {onAutoTitle && hasTranscript && (
            <button
              className={`ghost auto-title-btn${!titleEdited ? " highlight" : ""}`}
              onClick={() => onAutoTitle()}
              disabled={autoTitling}
              title="Generate smart meeting title & tags from transcript"
            >
              {autoTitling ? "Titling…" : "✨ Auto-Title"}
            </button>
          )}
          {onCopyMarkdown && (
            <button
              className="ghost"
              onClick={copyMd}
              disabled={!hasTranscript && !summary}
              title="Copy full meeting Markdown (Title, Date, Speakers, Summary, Notes & ★ Bookmarks) for Notion / Obsidian / Slack"
            >
              {copied ? "Copied!" : "Copy MD"}
            </button>
          )}
          {onSummarize && (
            <button
              className="ghost"
              onClick={() => trigger()}
              disabled={generating || !hasTranscript}
              title={
                hasTranscript
                  ? "Generate or refresh meeting summary"
                  : "Record some transcript first"
              }
            >
              {generating ? "Generating…" : summary ? "↻ Refresh" : "✦ Generate"}
            </button>
          )}
          {onCollapse && (
            <button className="ghost" onClick={onCollapse} title="Collapse pane">
              ◀
            </button>
          )}
        </div>
      </header>

      <div className="summary-template-bar" role="tablist" aria-label="Summary template">
        {TEMPLATES.map((tpl) => {
          const active = selectedTemplate === tpl.id;
          return (
            <button
              key={tpl.id}
              type="button"
              role="tab"
              aria-selected={active}
              className={`template-chip${active ? " active" : ""}`}
              disabled={generating}
              onClick={() => handleSelectTemplate(tpl.id)}
              title={tpl.desc}
            >
              {tpl.label}
            </button>
          );
        })}
      </div>

      <div className="pane-body scroll">
        {generating && !summary ? (
          <div className="empty-state">
            <div className="empty-title">Synthesizing meeting summary…</div>
            <p className="muted">Processing transcript privately on your GPU.</p>
          </div>
        ) : summary ? (
          <div className={`summary-content${generating ? " refreshing" : ""}`}>
            <MarkdownText
              text={summary}
              className="summary-md"
              onToggleTask={onSummaryTextChange ? handleToggleTask : undefined}
            />
          </div>
        ) : (
          <div className="empty-state">
            <div className="empty-title">No summary yet</div>
            <p className="muted">
              Pick a template above or click <strong>✦ Generate</strong> anytime to
              capture decisions, action items, notes, and ★ bookmarked moments.
            </p>
          </div>
        )}
      </div>
    </section>
  );
});
