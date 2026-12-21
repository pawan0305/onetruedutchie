import { memo, useEffect, useRef, useState } from "react";
import { api } from "../lib/tauri";

interface Props {
  meetingId: string | undefined;
  notes: string;
  disabled?: boolean;
  onError?: (msg: string) => void;
}

const SAVE_DELAY_MS = 500;

export const NotesPane = memo(function NotesPane({
  meetingId,
  notes,
  disabled,
  onError,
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

  const flush = () => {
    if (timerRef.current) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (dirtyRef.current && meetingIdRef.current) {
      const targetId = meetingIdRef.current;
      const text = valueRef.current;
      dirtyRef.current = false;
      savedRef.current = text;
      api.setMeetingNotes(targetId, text).catch((err) => {
        onErrorRef.current?.(`notes: ${err}`);
      });
    }
  };

  useEffect(() => {
    if (meetingId !== meetingIdRef.current) {
      flush();
      meetingIdRef.current = meetingId;
      savedRef.current = notes;
      valueRef.current = notes;
      dirtyRef.current = false;
      setValue(notes);
      setDirty(false);
    }
  }, [meetingId, notes]);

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

  useEffect(() => flush, []);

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
    <div className="notes-surface">
      <textarea
        className="notes-input"
        value={value}
        disabled={disabled}
        placeholder="Jot quick personal thoughts — saved automatically."
        onChange={(e) => scheduleSave(e.target.value)}
      />
      {dirty && <span className="notes-status">Saving…</span>}
    </div>
  );
});
