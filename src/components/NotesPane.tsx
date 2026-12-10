import { memo, useEffect, useRef, useState } from "react";
import { api } from "../lib/tauri";

interface Props {
  meetingId: string | undefined;
  notes: string;
  disabled?: boolean;
  onError?: (msg: string) => void;
  onCollapse?: () => void;
}

const SAVE_DELAY_MS = 600;

export const NotesPane = memo(function NotesPane({
  meetingId,
  notes,
  disabled,
  onError,
  onCollapse,
}: Props) {
  const [value, setValue] = useState(notes);
  const [dirty, setDirty] = useState(false);

  const savedRef = useRef(notes);
  const valueRef = useRef(notes);
  const dirtyRef = useRef(false);
  const meetingIdRef = useRef<string | undefined>(meetingId);
  const timerRef = useRef<number | null>(null);
  const onErrorRef = useRef(onError);
  onErrorRef.current = onError;

  const flushPendingSave = () => {
    if (timerRef.current) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (dirtyRef.current && meetingIdRef.current) {
      const targetId = meetingIdRef.current;
      const textToSave = valueRef.current;
      dirtyRef.current = false;
      savedRef.current = textToSave;
      api.setMeetingNotes(targetId, textToSave).catch((err) => {
        onErrorRef.current?.(`notes: ${err}`);
      });
    }
  };

  // Flush unsaved draft to the PREVIOUS meeting before switching to a new meetingId.
  useEffect(() => {
    if (meetingId !== meetingIdRef.current) {
      flushPendingSave();
      meetingIdRef.current = meetingId;
      savedRef.current = notes;
      valueRef.current = notes;
      dirtyRef.current = false;
      setValue(notes);
      setDirty(false);
    }
  }, [meetingId, notes]);

  // External update for the SAME meeting — sync only when user is not mid-edit.
  useEffect(() => {
    if (
      meetingId === meetingIdRef.current &&
      !dirtyRef.current &&
      notes !== savedRef.current
    ) {
      savedRef.current = notes;
      valueRef.current = notes;
      setValue(notes);
    }
  }, [meetingId, notes]);

  // Flush unsaved notes on unmount instead of silently dropping the last 600ms of typing.
  useEffect(() => {
    return () => {
      flushPendingSave();
    };
  }, []);

  const scheduleSave = (next: string) => {
    valueRef.current = next;
    dirtyRef.current = true;
    setValue(next);
    setDirty(true);

    if (timerRef.current) window.clearTimeout(timerRef.current);
    const targetId = meetingIdRef.current;
    timerRef.current = window.setTimeout(async () => {
      timerRef.current = null;
      if (!targetId) return;
      try {
        await api.setMeetingNotes(targetId, next);
        if (meetingIdRef.current === targetId && valueRef.current === next) {
          savedRef.current = next;
          dirtyRef.current = false;
          setDirty(false);
        }
      } catch (err) {
        onErrorRef.current?.(`notes: ${err}`);
      }
    }, SAVE_DELAY_MS);
  };

  return (
    <section className="pane notes-pane">
      <header className="pane-header">
        <h2>Notes</h2>
        <div className="pane-sub-row">
          <span className="pane-sub">
            {dirty ? "saving…" : value ? "saved" : ""}
          </span>
          {onCollapse && (
            <button className="ghost" onClick={onCollapse} title="Collapse">
              ◀
            </button>
          )}
        </div>
      </header>
      <div className="pane-body">
        <textarea
          className="notes-textarea"
          value={value}
          disabled={disabled}
          placeholder={
            disabled
              ? "Start or open a meeting to take notes"
              : "Your private notes for this meeting — saved automatically."
          }
          onChange={(e) => scheduleSave(e.target.value)}
        />
      </div>
    </section>
  );
});
