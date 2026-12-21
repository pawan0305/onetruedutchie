import { memo, useMemo, useState } from "react";
import type { AgentCitation, AgentTraceStep } from "../lib/types";
import { ChevronDownIcon, ChevronRightIcon } from "./Icons";

interface Props {
  trace: AgentTraceStep[];
  citations?: AgentCitation[];
  running?: boolean;
  latencyMs?: number;
  compact?: boolean;
  onJumpSegment?: (segmentId: string) => void;
}

function sourceLabel(src: string): string {
  const s = src.toLowerCase();
  if (s.includes("m365") || s.includes("teams")) return "Teams";
  if (s.includes("mail") || s.includes("outlook") || s.includes("email")) return "Email";
  if (s.includes("calendar")) return "Calendar";
  if (s.includes("slide")) return "Slides";
  if (s.includes("doc") || s.includes("folder")) return "Docs";
  if (s.includes("meeting") || s.includes("transcript")) return "Past calls";
  if (s.includes("slack")) return "Slack";
  if (s.includes("notion")) return "Notion";
  if (s.includes("linear")) return "Linear";
  return src || "Context";
}

/**
 * Ultra-calm 1-line Agent Tool Trace:
 * - While running: single replacing status line (zero log spam!)
 * - Once done: collapsed hairline pill `▸ Used: Teams (1) · Past calls (2) · 0.8s`
 */
export const AgentTracePill = memo(function AgentTracePill({
  trace,
  citations = [],
  running = false,
  latencyMs,
  compact = false,
  onJumpSegment,
}: Props) {
  const [expanded, setExpanded] = useState(false);

  const summary = useMemo(() => {
    const counts = new Map<string, number>();
    for (const step of trace) {
      if (step.status === "blocked") continue;
      const lbl = sourceLabel(step.source);
      counts.set(lbl, (counts.get(lbl) ?? 0) + 1);
    }
    if (counts.size === 0 && citations.length > 0) {
      for (const c of citations) {
        const lbl = sourceLabel(c.source);
        counts.set(lbl, (counts.get(lbl) ?? 0) + 1);
      }
    }
    return Array.from(counts.entries())
      .map(([lbl, n]) => (n > 1 ? `${lbl} (${n})` : lbl))
      .join(" · ");
  }, [trace, citations]);

  const activeStep = useMemo(() => {
    for (let i = trace.length - 1; i >= 0; i--) {
      if (trace[i].status === "running") return trace[i];
    }
    return trace[trace.length - 1] ?? null;
  }, [trace]);

  if (running) {
    return (
      <div className={`agent-trace-live${compact ? " compact" : ""}`}>
        <span className="mini-spinner" />
        <span>
          {activeStep
            ? `Searching ${sourceLabel(activeStep.source)}…`
            : "Checking context…"}
        </span>
      </div>
    );
  }

  if (!summary && citations.length === 0) return null;

  const timing =
    typeof latencyMs === "number" && latencyMs > 0
      ? ` · ${(latencyMs / 1000).toFixed(1)}s`
      : "";

  return (
    <div className={`agent-trace-wrap${compact ? " compact" : ""}`}>
      <button
        type="button"
        className="agent-trace-pill"
        onClick={() => setExpanded((v) => !v)}
        aria-expanded={expanded}
      >
        {expanded ? <ChevronDownIcon size={11} /> : <ChevronRightIcon size={11} />}
        <span className="agent-trace-text">
          Used: {summary || `${citations.length} source${citations.length === 1 ? "" : "s"}`}
          {timing}
        </span>
      </button>

      {expanded && (
        <div className="agent-trace-list">
          {citations.length > 0
            ? citations.slice(0, 6).map((c, i) => {
                const isJumpable =
                  Boolean(onJumpSegment && c.ref_id) &&
                  (c.source.includes("meeting") || c.source.includes("transcript"));
                return (
                  <button
                    key={`${c.source}-${c.ref_id ?? i}`}
                    type="button"
                    className={`agent-cite-row${isJumpable ? " clickable" : ""}`}
                    onClick={() => isJumpable && onJumpSegment?.(c.ref_id!)}
                    disabled={!isJumpable}
                  >
                    <span className="agent-cite-src">{sourceLabel(c.source)}</span>
                    <span className="agent-cite-title">{c.title}</span>
                    {c.snippet && (
                      <span className="agent-cite-snip">{c.snippet}</span>
                    )}
                  </button>
                );
              })
            : trace
                .filter((s) => s.status !== "running")
                .slice(0, 6)
                .map((s) => (
                  <div key={`${s.run_id}-${s.step}`} className="agent-cite-row">
                    <span className="agent-cite-src">{sourceLabel(s.source)}</span>
                    <span className="agent-cite-title">{s.summary || s.tool}</span>
                  </div>
                ))}
        </div>
      )}
    </div>
  );
});
