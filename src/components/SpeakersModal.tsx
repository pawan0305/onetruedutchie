import { useEffect, useRef, useState } from "react";
import { api } from "../lib/tauri";
import type { SpeakerProfile } from "../lib/types";
import { AudioMeter } from "./AudioMeter";

const PALETTE = [
  "#34d399",
  "#58b8ff",
  "#f4a261",
  "#c084fc",
  "#fb7185",
  "#facc15",
  "#38bdf8",
  "#a3e635",
  "#fb923c",
  "#e879f9",
];

interface Props {
  serverConfigured: boolean;
  meetingRunning: boolean;
  currentMeetingId?: string | null;
  hasCurrentMeetingMicSegments?: boolean;
  speakers: SpeakerProfile[];
  onSpeakersChanged: (list: SpeakerProfile[]) => void;
  onError: (msg: string) => void;
  onClose: () => void;
}

export function SpeakersModal({
  serverConfigured,
  meetingRunning,
  currentMeetingId = null,
  hasCurrentMeetingMicSegments = false,
  speakers,
  onSpeakersChanged,
  onError,
  onClose,
}: Props) {
  const [loading, setLoading] = useState(false);
  const [enrolling, setEnrolling] = useState(false);
  const [enrollingFromMeeting, setEnrollingFromMeeting] = useState(false);
  const [countdown, setCountdown] = useState(0);
  const [enrollName, setEnrollName] = useState("Me");
  const [enrollIsSelf, setEnrollIsSelf] = useState(true);
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editName, setEditName] = useState("");
  const [mergeSourceId, setMergeSourceId] = useState<string | null>(null);
  const [armedDeleteId, setArmedDeleteId] = useState<string | null>(null);
  const [statusMsg, setStatusMsg] = useState<string | null>(null);

  const mountedRef = useRef(true);
  const countdownIntervalRef = useRef<number | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (countdownIntervalRef.current) {
        window.clearInterval(countdownIntervalRef.current);
        countdownIntervalRef.current = null;
      }
    };
  }, []);

  // Close modal on Escape (unless currently renaming inline).
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && editingId === null) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, editingId]);

  // Auto-disarm delete confirmation after 3s.
  useEffect(() => {
    if (!armedDeleteId) return;
    const t = window.setTimeout(() => setArmedDeleteId(null), 3000);
    return () => window.clearTimeout(t);
  }, [armedDeleteId]);

  const refresh = async () => {
    if (!serverConfigured) return;
    setLoading(true);
    try {
      const list = await api.listSpeakers();
      if (mountedRef.current) onSpeakersChanged(list);
    } catch (err) {
      if (mountedRef.current) onError(`speakers: ${err}`);
    } finally {
      if (mountedRef.current) setLoading(false);
    }
  };

  useEffect(() => {
    refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [serverConfigured]);

  const startEnroll = async () => {
    const clean = enrollName.trim();
    if (!clean) {
      onError("Enter a name before recording a voiceprint.");
      return;
    }
    setEnrolling(true);
    setStatusMsg(null);
    setCountdown(5);
    if (countdownIntervalRef.current) {
      window.clearInterval(countdownIntervalRef.current);
    }
    countdownIntervalRef.current = window.setInterval(() => {
      setCountdown((c) => (c > 1 ? c - 1 : 0));
    }, 1000);
    try {
      const existingSelf = enrollIsSelf
        ? speakers.find((s) => s.is_self)
        : undefined;
      const prof = await api.enrollVoiceSample({
        name: clean,
        isSelf: enrollIsSelf,
        seconds: 5,
        targetProfileId: existingSelf?.id,
      });
      if (!mountedRef.current) return;
      setStatusMsg(
        `Saved voiceprint for "${prof.name}" (${prof.sample_count} samples).`,
      );
      await refresh();
    } catch (err) {
      if (mountedRef.current) onError(`voice enrollment: ${err}`);
    } finally {
      if (countdownIntervalRef.current) {
        window.clearInterval(countdownIntervalRef.current);
        countdownIntervalRef.current = null;
      }
      if (mountedRef.current) {
        setCountdown(0);
        setEnrolling(false);
      }
    }
  };

  const selfProfile = speakers.find((s) => s.is_self);

  const enrollFromCurrentMeeting = async () => {
    if (!currentMeetingId || enrollingFromMeeting || !hasCurrentMeetingMicSegments) {
      return;
    }
    setEnrollingFromMeeting(true);
    setStatusMsg(null);
    try {
      const nameToUse =
        enrollName.trim() && enrollName.trim() !== "Me"
          ? enrollName.trim()
          : selfProfile?.name || enrollName.trim() || "Me";
      const prof = await api.enrollSelfFromMeeting(currentMeetingId, nameToUse);
      if (!mountedRef.current) return;
      setStatusMsg(
        `✓ Learned your voiceprint "${prof.name}" (${prof.sample_count} samples) from current meeting.`,
      );
      await refresh();
    } catch (err) {
      if (mountedRef.current) onError(`learn from meeting: ${err}`);
    } finally {
      if (mountedRef.current) setEnrollingFromMeeting(false);
    }
  };

  const commitRename = async (id: string) => {
    const clean = editName.trim();
    setEditingId(null);
    if (!clean) return;
    try {
      await api.updateSpeakerProfile({ speakerId: id, name: clean });
      await refresh();
    } catch (err) {
      onError(`rename speaker: ${err}`);
    }
  };

  const setColor = async (id: string, color: string) => {
    try {
      await api.updateSpeakerProfile({ speakerId: id, color });
      await refresh();
    } catch (err) {
      onError(`speaker color: ${err}`);
    }
  };

  const markSelf = async (id: string, isSelf: boolean) => {
    try {
      await api.updateSpeakerProfile({ speakerId: id, isSelf });
      await refresh();
    } catch (err) {
      onError(`update speaker: ${err}`);
    }
  };

  const doMerge = async (sourceId: string, targetId: string) => {
    setMergeSourceId(null);
    try {
      const merged = await api.mergeSpeakerProfiles(sourceId, targetId);
      setStatusMsg(
        `Merged voiceprints into "${merged.name}" (${merged.sample_count} samples).`,
      );
      await refresh();
    } catch (err) {
      onError(`merge speakers: ${err}`);
    }
  };

  const doDelete = async (id: string) => {
    try {
      await api.deleteSpeakerProfile(id);
      await refresh();
    } catch (err) {
      onError(`delete speaker: ${err}`);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div className="modal modal-wide" onClick={(e) => e.stopPropagation()}>
        <div className="modal-header">
          <div>
            <h2>Speaker Voiceprints</h2>
            <p className="muted modal-subtitle">
              Voice fingerprints stay 100% private on your GPU server. Once
              named, speakers are recognized automatically in future meetings.
            </p>
          </div>
          <button className="ghost" onClick={onClose} title="Close (Esc)">
            ✕
          </button>
        </div>

        <div className="modal-scroll">
          {!serverConfigured ? (
            <div className="info-card warn-card">
              Configure your Private GPU Server in{" "}
              <strong>Settings → Private GPU Server</strong> to enable persistent
              speaker fingerprinting.
            </div>
          ) : (
            <>
              <div className="enroll-card">
                <div className="enroll-top">
                  <div>
                    <div className="card-title">
                      Quick Voice Enrollment (5 seconds)
                    </div>
                    <div className="muted small">
                      Read a natural sentence aloud so OneTrueDutchie learns your
                      voiceprint immediately.
                    </div>
                  </div>
                  {enrolling && <AudioMeter active micOnly />}
                </div>
                <div className="enroll-row">
                  <input
                    type="text"
                    value={enrollName}
                    onChange={(e) => setEnrollName(e.target.value)}
                    placeholder="Speaker name (e.g. Alex)"
                    disabled={enrolling || enrollingFromMeeting}
                  />
                  <label className="inline-check">
                    <input
                      type="checkbox"
                      checked={enrollIsSelf}
                      onChange={(e) => setEnrollIsSelf(e.target.checked)}
                      disabled={enrolling || enrollingFromMeeting}
                    />
                    <span>This is me</span>
                  </label>
                  <button
                    className="primary"
                    onClick={startEnroll}
                    disabled={enrolling || enrollingFromMeeting || meetingRunning}
                    title={
                      meetingRunning
                        ? "Stop the active meeting before mic enrollment"
                        : "Record 5s mic clip"
                    }
                  >
                    {enrolling
                      ? `🎙 Listening… ${countdown}s`
                      : "🎙 Record 5s"}
                  </button>
                </div>
                {enrolling && (
                  <div className="enroll-prompt">
                    Speak naturally now:{" "}
                    <em>
                      “Hi, my name is {enrollName || "Alex"}, and I’m testing
                      live meeting transcription and speaker recognition.”
                    </em>
                  </div>
                )}
              </div>

              {(!selfProfile || hasCurrentMeetingMicSegments) && (
                <div className="enroll-meeting-card">
                  <div className="enroll-meeting-info">
                    <div className="card-title">
                      Learn My Voice from Current Meeting
                    </div>
                    <div className="muted small">
                      {!selfProfile
                        ? hasCurrentMeetingMicSegments
                          ? "No self voiceprint saved yet — extract clean voice samples directly from your microphone segments in this meeting (0 MiB VRAM)."
                          : "Open or record a meeting with microphone speech to automatically learn your voiceprint in one click."
                        : `Refine "${selfProfile.name}" using clean microphone segments from this meeting (CPU-only, 0 MiB VRAM).`}
                    </div>
                  </div>
                  <button
                    className="primary"
                    onClick={enrollFromCurrentMeeting}
                    disabled={
                      enrolling ||
                      enrollingFromMeeting ||
                      !currentMeetingId ||
                      !hasCurrentMeetingMicSegments
                    }
                    title={
                      !currentMeetingId
                        ? "Open or start a meeting first"
                        : !hasCurrentMeetingMicSegments
                          ? "Current meeting has no finalized microphone segments yet"
                          : "Extract your voiceprint from microphone segments in this meeting"
                    }
                  >
                    {enrollingFromMeeting
                      ? "Learning…"
                      : "✨ Learn My Voice from Current Meeting"}
                  </button>
                </div>
              )}

              {statusMsg && (
                <div className="info-card ok-card">{statusMsg}</div>
              )}

              <div className="section-row">
                <span className="section-label">
                  Remembered Voices ({speakers.length})
                </span>
                <button className="ghost" onClick={refresh} disabled={loading}>
                  {loading ? "Refreshing…" : "↻ Refresh"}
                </button>
              </div>

              {speakers.length === 0 ? (
                <div className="empty">
                  No voiceprints yet. Record your own voice above, or click any
                  speaker badge in a transcript to teach OneTrueDutchie who’s
                  talking.
                </div>
              ) : (
                <div className="speaker-list">
                  {speakers.map((s) => {
                    const armed = armedDeleteId === s.id;
                    return (
                      <div key={s.id} className="speaker-row">
                        <div className="speaker-row-left">
                          <span
                            className="speaker-swatch"
                            style={{ background: s.color }}
                            title="Click a color on the right to change"
                          />
                          {editingId === s.id ? (
                            <input
                              className="speaker-inline-input"
                              autoFocus
                              value={editName}
                              onChange={(e) => setEditName(e.target.value)}
                              onBlur={() => commitRename(s.id)}
                              onKeyDown={(e) => {
                                if (e.key === "Enter")
                                  (e.target as HTMLInputElement).blur();
                                if (e.key === "Escape") setEditingId(null);
                              }}
                            />
                          ) : (
                            <div className="speaker-meta">
                              <div className="speaker-name-line">
                                <strong>{s.name}</strong>
                                {s.is_self && (
                                  <span className="pill pill-self">You</span>
                                )}
                              </div>
                              <div className="muted small">
                                {s.sample_count}{" "}
                                {s.sample_count === 1 ? "sample" : "samples"} ·
                                last seen{" "}
                                {new Date(s.last_seen_at).toLocaleDateString()}
                              </div>
                            </div>
                          )}
                        </div>

                        <div className="speaker-row-actions">
                          <div className="color-dots">
                            {PALETTE.slice(0, 6).map((c) => (
                              <button
                                key={c}
                                className={`color-dot${s.color === c ? " active" : ""}`}
                                style={{ background: c }}
                                onClick={() => setColor(s.id, c)}
                                title="Set badge color"
                              />
                            ))}
                          </div>
                          <button
                            className="ghost"
                            onClick={() => {
                              setArmedDeleteId(null);
                              setEditingId(s.id);
                              setEditName(s.name);
                            }}
                            title="Rename speaker"
                          >
                            Rename
                          </button>
                          {!s.is_self && (
                            <button
                              className="ghost"
                              onClick={() => markSelf(s.id, true)}
                              title="Mark this voiceprint as you"
                            >
                              Set as Me
                            </button>
                          )}
                          {speakers.length > 1 &&
                            (mergeSourceId === s.id ? (
                              <select
                                className="mini-select"
                                defaultValue=""
                                onChange={(e) => {
                                  if (e.target.value)
                                    doMerge(s.id, e.target.value);
                                }}
                                onBlur={() => setMergeSourceId(null)}
                              >
                                <option value="" disabled>
                                  Merge into…
                                </option>
                                {speakers
                                  .filter((other) => other.id !== s.id)
                                  .map((other) => (
                                    <option key={other.id} value={other.id}>
                                      {other.name}
                                    </option>
                                  ))}
                              </select>
                            ) : (
                              <button
                                className="ghost"
                                onClick={() => setMergeSourceId(s.id)}
                                title="Combine voice samples into another speaker"
                              >
                                Merge
                              </button>
                            ))}
                          <button
                            className="ghost danger"
                            onClick={() => {
                              if (armed) {
                                setArmedDeleteId(null);
                                doDelete(s.id);
                              } else {
                                setArmedDeleteId(s.id);
                              }
                            }}
                            title={
                              armed
                                ? "Click again to confirm deletion"
                                : "Delete voiceprint"
                            }
                          >
                            {armed ? "Delete?" : "🗑"}
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </>
          )}
        </div>

        <div className="modal-actions">
          <button onClick={onClose}>Done</button>
        </div>
      </div>
    </div>
  );
}
