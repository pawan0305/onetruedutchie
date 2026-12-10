import { memo, useEffect, useState } from "react";

interface Props {
  summary: string | null;
  updatedAt: string | null;
  onRegenerate?: () => Promise<void> | void;
  onCollapse?: () => void;
}

export const SummaryPane = memo(function SummaryPane({
  summary,
  updatedAt,
  onRegenerate,
  onCollapse,
}: Props) {
  const [generating, setGenerating] = useState(false);
  const [copied, setCopied] = useState(false);

  useEffect(() => {
    setGenerating(false);
  }, [summary, updatedAt]);

  const trigger = async () => {
    if (!onRegenerate || generating) return;
    setGenerating(true);
    try {
      await onRegenerate();
    } catch {
      setGenerating(false);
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
            <button className="ghost" onClick={trigger} disabled={generating}>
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
            {summary.split(/\n\n+/).map((para, i) => (
              <p key={i} className="summary-para">
                {para}
              </p>
            ))}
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
