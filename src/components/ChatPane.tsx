import { memo, useCallback, useEffect, useRef, useState } from "react";
import { on } from "../lib/tauri";
import { MarkdownText } from "../lib/markdown";
import type { ChatMessage } from "../lib/types";

interface Props {
  meetingId?: string;
  history: ChatMessage[];
  disabled: boolean;
  onAsk: (q: string) => Promise<void> | void;
  onCollapse?: () => void;
}

const QUICK_PROMPTS = [
  "What are the action items?",
  "What decisions were made?",
  "Catch me up on the last few minutes",
];

/**
 * Self-subscribes to `chat:user`, `chat:delta`, `chat:done`, and `chat:error`
 * so 30–60Hz streaming LLM tokens NEVER re-render root `App` or sibling panes!
 */
export const ChatPane = memo(function ChatPane({
  meetingId,
  history,
  disabled,
  onAsk,
  onCollapse,
}: Props) {
  const [input, setInput] = useState("");
  const [streamingId, setStreamingId] = useState<string | null>(null);
  const [streamingText, setStreamingText] = useState("");

  const scrollRef = useRef<HTMLDivElement>(null);
  const stickRef = useRef(true);
  const rafRef = useRef(0);
  const streamingIdRef = useRef<string | null>(null);
  streamingIdRef.current = streamingId;

  // Reset streaming view when switching meetings.
  useEffect(() => {
    setStreamingId(null);
    setStreamingText("");
    stickRef.current = true;
  }, [meetingId]);

  useEffect(() => {
    let cancelled = false;
    const unlisteners: (() => void)[] = [];
    const register = (p: Promise<() => void>) => {
      p.then((fn) => {
        if (cancelled) fn();
        else unlisteners.push(fn);
      }).catch(() => {});
    };

    register(
      on("meeting:started", () => {
        if (cancelled) return;
        setStreamingId(null);
        setStreamingText("");
      }),
    );

    register(
      on("chat:user", ({ stream_id }) => {
        if (cancelled) return;
        setStreamingId(stream_id);
        setStreamingText("");
        stickRef.current = true;
      }),
    );

    register(
      on("chat:delta", ({ stream_id, delta }) => {
        if (cancelled) return;
        if (streamingIdRef.current && stream_id !== streamingIdRef.current) return;
        setStreamingId((cur) => cur ?? stream_id);
        setStreamingText((prev) => prev + delta);
      }),
    );

    register(
      on("chat:done", ({ stream_id }) => {
        if (cancelled) return;
        if (streamingIdRef.current && stream_id !== streamingIdRef.current) return;
        setStreamingId(null);
        setStreamingText("");
      }),
    );

    register(
      on("chat:error", ({ stream_id }) => {
        if (cancelled) return;
        if (streamingIdRef.current && stream_id !== streamingIdRef.current) return;
        setStreamingId(null);
        setStreamingText("");
      }),
    );

    return () => {
      cancelled = true;
      if (rafRef.current) window.cancelAnimationFrame(rafRef.current);
      unlisteners.forEach((fn) => fn());
    };
  }, []);

  // Coalesced rAF auto-scroll that respects user scrolling up to read earlier messages.
  useEffect(() => {
    if (!stickRef.current) return;
    if (!rafRef.current) {
      rafRef.current = window.requestAnimationFrame(() => {
        rafRef.current = 0;
        const el = scrollRef.current;
        if (el && stickRef.current) {
          el.scrollTop = el.scrollHeight;
        }
      });
    }
  }, [history.length, streamingText, streamingId]);

  const onScroll = useCallback(() => {
    const el = scrollRef.current;
    if (!el) return;
    stickRef.current = el.scrollHeight - el.scrollTop - el.clientHeight < 56;
  }, []);

  const submit = async (override?: string) => {
    const q = (override ?? input).trim();
    if (!q || disabled || !!streamingId) return;
    stickRef.current = true;
    if (!override) setInput("");
    try {
      await onAsk(q);
    } catch {
      setStreamingId(null);
      setStreamingText("");
    }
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
      <div className="pane-body scroll" ref={scrollRef} onScroll={onScroll}>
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
            <div className="chat-role">
              {m.role === "user" ? "You" : "Assistant"}
            </div>
            <div className="chat-content">
              {m.role === "assistant" ? (
                <MarkdownText text={m.content} />
              ) : (
                m.content
              )}
            </div>
          </div>
        ))}
        {streamingId && (
          <div className="chat-msg assistant streaming">
            <div className="chat-role">Assistant</div>
            <div className="chat-content">
              {streamingText ? (
                <MarkdownText text={streamingText} />
              ) : (
                <em className="muted">thinking…</em>
              )}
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
          placeholder={
            disabled ? "Start or open a meeting first…" : "Ask a question…"
          }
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
