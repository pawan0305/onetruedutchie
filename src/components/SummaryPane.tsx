import { memo, useEffect, useRef, useState } from "react";
import { MarkdownText } from "../lib/markdown";

interface Props {
  meetingId?: string;
  summary: string | null;
  updatedAt: string | null;
  hasTranscript: boolean;
  errorTick?: number;
  onRegenerate?: () => Promise<void> | void;
  onCollapse?: () => void;
}

export const SummaryPane = memo(function SummaryPane({
  meetingId,
  summary,
  updatedAt,
  hasTranscript,
  errorTick = 0,
  onRegenerate,
  onCollapse,
}: Props) {
  const [generating, setGenerating] = useState(false);
  const [copied, setCopied] = useState(false);
  const timeoutRef = useRef<number | null>(null);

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

  const trigger = async () => {
    if (!onRegenerate || generating || !hasTranscript) return;
    setGenerating(true);
    if (timeoutRef.current) window.clearTimeout(timeoutRef.current);
    // Safety fallback so UI can never stay stuck if backend exits quietly.
    timeoutRef.current = window.setTimeout(() => {
      setGenerating(false);
      timeoutRef.current = null;
    }, 90_000);
    try {
      await onRegenerate();
    } catch {
      setGenerating(false);
      if (timeoutRef.current) {
        window.clearTimeout(timeoutRef.current);
        timeoutRef.current = null;
      }
    }
  };

  const copySummary = async () => {
    if (!summary) return;
    try {
      await navigator.clipboard.writeText(summary);
      setCopied(true);
      window.setTimeout(() => setCopied(false), 1500);
    } catch {
      /* ignore */
    }
  };

  return (
    <section className="pane summary-pane">
      <header className="pane-header">
        <h2>Summary</h2>
        <div className="pane-sub-row">
          {updatedAt && (
            <span className="pane-sub">
              {new Date(updatedAt).toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
              })}
            </span>
          )}
          {summary && (
            <button className="ghost" onClick={copySummary} title="Copy summary">
              {copied ? "✓" : "Copy"}
            </button>
          )}
          {onRegenerate && (
            <button
              className="ghost"
              onClick={trigger}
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
      <div className="pane-body scroll">
        {generating && !summary ? (
          <div className="empty-state">
            <div className="empty-title">Synthesizing meeting summary…</div>
            <p className="muted">Processing transcript privately on your GPU.</p>
          </div>
        ) : summary ? (
          <div className="summary-content">
            <MarkdownText text={summary} className="summary-md" />
          </div>
        ) : (
          <div className="empty-state">
            <div className="empty-title">No summary yet</div>
            <p className="muted">
              Click <strong>✦ Generate</strong> anytime to capture decisions, topics, and action items with speaker attribution.
            </p>
          </div>
        )}
      </div>
    </section>
  );
});
