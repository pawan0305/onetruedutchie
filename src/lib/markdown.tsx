import React, { memo } from "react";

/**
 * Zero-dependency, XSS-safe Markdown renderer (pure React nodes).
 * Supports headings, bullet/numbered lists, inline **bold**, *italic*, `code`,
 * and clickable evidence citations like `[S42]` when `onCiteAlias` is supplied.
 */

const TASK_ITEM_RE = /^[-*•]\s+\[([ xX])\]\s*(.*)$/;

export function toggleMarkdownTaskLine(
  markdown: string,
  lineIndex: number,
  checked: boolean,
): string {
  const lines = markdown.replace(/\r\n/g, "\n").split("\n");
  if (lineIndex < 0 || lineIndex >= lines.length) return markdown;
  lines[lineIndex] = lines[lineIndex].replace(
    /^(\s*[-*•]\s+)\[[ xX]\]/,
    `$1[${checked ? "x" : " "}]`,
  );
  return lines.join("\n");
}

function renderInline(
  text: string,
  onCiteAlias?: (alias: string) => void,
): React.ReactNode[] {
  const nodes: React.ReactNode[] = [];
  const regex =
    /(`[^`\n]+`|\*\*[^*\n]+\*\*|\*[^*\n]+\*|\[S\d+\])/g;
  let last = 0;
  let match: RegExpExecArray | null;
  let key = 0;

  while ((match = regex.exec(text)) !== null) {
    if (match.index > last) {
      nodes.push(text.slice(last, match.index));
    }
    const token = match[0];
    if (token.startsWith("`")) {
      nodes.push(
        <code key={key++} className="md-code">
          {token.slice(1, -1)}
        </code>,
      );
    } else if (token.startsWith("**")) {
      nodes.push(<strong key={key++}>{token.slice(2, -2)}</strong>);
    } else if (token.startsWith("*")) {
      nodes.push(<em key={key++}>{token.slice(1, -1)}</em>);
    } else if (/^\[S\d+\]$/.test(token)) {
      const alias = token.slice(1, -1);
      if (onCiteAlias) {
        nodes.push(
          <button
            key={key++}
            type="button"
            className="cite-chip"
            onClick={() => onCiteAlias(alias)}
            title="Jump to spoken evidence"
          >
            {alias}
          </button>,
        );
      } else {
        nodes.push(
          <span key={key++} className="cite-chip static">
            {alias}
          </span>,
        );
      }
    }
    last = match.index + token.length;
  }

  if (last < text.length) {
    nodes.push(text.slice(last));
  }
  return nodes;
}

interface MarkdownTextProps {
  text: string;
  className?: string;
  onToggleTask?: (lineIndex: number, checked: boolean) => void;
  onCiteAlias?: (alias: string) => void;
}

export const MarkdownText = memo(function MarkdownText({
  text,
  className,
  onToggleTask,
  onCiteAlias,
}: MarkdownTextProps) {
  const lines = text.replace(/\r\n/g, "\n").split("\n");
  const blocks: React.ReactNode[] = [];
  let i = 0;
  let key = 0;

  while (i < lines.length) {
    const trimmed = lines[i].trim();
    if (!trimmed) {
      i++;
      continue;
    }

    const headingMatch = trimmed.match(/^(#{1,3})\s+(.+)$/);
    if (headingMatch) {
      const level = headingMatch[1].length;
      blocks.push(
        <div key={key++} className={`md-h md-h${level}`}>
          {renderInline(headingMatch[2], onCiteAlias)}
        </div>,
      );
      i++;
      continue;
    }

    if (/^[-*•]\s+/.test(trimmed)) {
      const items: React.ReactNode[] = [];
      while (i < lines.length && /^[-*•]\s+/.test(lines[i].trim())) {
        const lineIdx = i;
        const rawTrimmed = lines[i].trim();
        const taskMatch = rawTrimmed.match(TASK_ITEM_RE);
        if (taskMatch) {
          const isChecked = taskMatch[1].toLowerCase() === "x";
          const taskBody = taskMatch[2];
          items.push(
            <li
              key={items.length}
              className={`md-task-item${isChecked ? " checked" : ""}`}
            >
              {onToggleTask ? (
                <label className="md-task-label">
                  <input
                    type="checkbox"
                    className="md-task-checkbox"
                    checked={isChecked}
                    onChange={(e) => onToggleTask(lineIdx, e.target.checked)}
                  />
                  <span className="md-task-text">
                    {renderInline(taskBody, onCiteAlias)}
                  </span>
                </label>
              ) : (
                <span className="md-task-label static">
                  <span
                    className={`md-task-box${isChecked ? " checked" : ""}`}
                    aria-hidden="true"
                  >
                    {isChecked ? "✓" : ""}
                  </span>
                  <span className="md-task-text">
                    {renderInline(taskBody, onCiteAlias)}
                  </span>
                </span>
              )}
            </li>,
          );
        } else {
          const itemText = rawTrimmed.replace(/^[-*•]\s+/, "");
          items.push(
            <li key={items.length}>{renderInline(itemText, onCiteAlias)}</li>,
          );
        }
        i++;
      }
      blocks.push(
        <ul key={key++} className="md-list">
          {items}
        </ul>,
      );
      continue;
    }

    if (/^\d+\.\s+/.test(trimmed)) {
      const items: React.ReactNode[] = [];
      while (i < lines.length && /^\d+\.\s+/.test(lines[i].trim())) {
        const itemText = lines[i].trim().replace(/^\d+\.\s+/, "");
        items.push(
          <li key={items.length}>{renderInline(itemText, onCiteAlias)}</li>,
        );
        i++;
      }
      blocks.push(
        <ol key={key++} className="md-list md-olist">
          {items}
        </ol>,
      );
      continue;
    }

    const paraLines: string[] = [];
    while (
      i < lines.length &&
      lines[i].trim() !== "" &&
      !/^#{1,3}\s+/.test(lines[i].trim()) &&
      !/^[-*•]\s+/.test(lines[i].trim()) &&
      !/^\d+\.\s+/.test(lines[i].trim())
    ) {
      paraLines.push(lines[i]);
      i++;
    }
    blocks.push(
      <p key={key++} className="md-p">
        {paraLines.map((pl, idx) => (
          <React.Fragment key={idx}>
            {idx > 0 && <br />}
            {renderInline(pl, onCiteAlias)}
          </React.Fragment>
        ))}
      </p>,
    );
  }

  return (
    <div className={className ? `md-root ${className}` : "md-root"}>
      {blocks}
    </div>
  );
});
