import { memo, useEffect, useRef, useState } from "react";
import type { ChatMessage } from "../lib/types";

interface Props {
  history: ChatMessage[];
  streamingId: string | null;
  streamingText: string;
  disabled: boolean;
  onAsk: (q: string) => void;
  onCollapse?: () => void;
}

const QUICK_PROMPTS = [
  "What are the action items?",
  "What decisions were made?",
  "Catch me up on the last few minutes",
];

export const ChatPane = memo(function ChatPane({
  history,
  streamingId,
  streamingText,
  disabled,
  onAsk,
  onCollapse,
}: Props) {
  const [input, setInput] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTop = el.scrollHeight;
  }, [history.length, streamingText]);

  const submit = (override?: string) => {
    const q = (override ?? input).trim();
    if (!q || disabled || !!streamingId) return;
    onAsk(q);
    if (!override) setInput("");
  };

  return (
    <section className="pane chat-pane">
      <header className="pane-header">
        <h2>Ask Meeting</h2>
        <div className="pane-sub-row">
          <span className="pane-sub">
            {disabled ? "idle" : `${history.length} msgs`}
          </span>
          {onCollapse && (
            <button className="ghost" onClick={onCollapse} title="Collapse pane">
              ◀
            </button>
          )}
        </div>
      </header>
      <div className="pane-body scroll" ref={scrollRef}>
        {history.length === 0 && !streamingId && (
          <div className="empty-state">
            <div className="empty-title">Ask anything about this meeting</div>
            <p className="muted">
              Uses speaker-attributed transcript privately on your server.
            </p>
            {!disabled && (
              <div className="quick-prompts">
                {QUICK_PROMPTS.map((q) => (
                  <button
                    key={q}
                    className="quick-prompt-chip"
                    onClick={() => submit(q)}
                  >
                    {q}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}
        {history.map((m, i) => (
          <div key={i} className={`chat-msg ${m.role}`}>
            <div className="chat-role">{m.role === "user" ? "You" : "Assistant"}</div>
            <div className="chat-content">{m.content}</div>
          </div>
        ))}
        {streamingId && (
          <div className="chat-msg assistant streaming">
            <div className="chat-role">Assistant</div>
            <div className="chat-content">
              {streamingText || <em className="muted">thinking…</em>}
            </div>
          </div>
        )}
      </div>
      <form
        className="chat-input"
        onSubmit={(e) => {
          e.preventDefault();
          submit();
        }}
      >
        <input
          type="text"
          placeholder={disabled ? "Start or open a meeting first…" : "Ask a question…"}
          value={input}
          onChange={(e) => setInput(e.target.value)}
          disabled={disabled}
        />
        <button
          type="submit"
          className="primary"
          disabled={disabled || !input.trim() || !!streamingId}
        >
          {streamingId ? "…" : "Ask"}
        </button>
      </form>
    </section>
  );
});
