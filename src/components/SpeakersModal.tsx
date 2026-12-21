import { useEffect, useRef, useState } from "react";
import { api } from "../lib/tauri";
import type { SpeakerProfile } from "../lib/types";
import { AudioMeter } from "./AudioMeter";
import { CloseIcon, MicIcon, SparkleIcon, TrashIcon } from "./Icons";

const PALETTE = ["#2ec28b", "#58b8ff", "#f07d32", "#a78bfa", "#f06a7a", "#e5a93b"];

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
  const timerRef = useRef<number | null>(null);

  useEffect(() => {
    mountedRef.current = true;
    return () => {
      mountedRef.current = false;
      if (timerRef.current) window.clearInterval(timerRef.current);
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape" && editingId === null) onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose, editingId]);

  useEffect(() => {
    if (!armedDeleteId) return;
    const t = window.setTimeout(() => setArmedDeleteId(null), 3000);
    return () => window.clearTimeout(t);
  }, [armedDeleteId]);

  const refresh = async () => {
    if (!serverConfigured) return;
    try {
      const list = await api.listSpeakers();
      if (mountedRef.current) onSpeakersChanged(list);
    } catch (err) {
      if (mountedRef.current) onError(`speakers: ${err}`);
    }
  };

  useEffect(() => {
    refresh();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [serverConfigured]);

  const selfProfile = speakers.find((s) => s.is_self);

  const startEnroll = async () => {
    const clean = enrollName.trim();
    if (!clean) return;
    setEnrolling(true);
    setStatusMsg(null);
    setCountdown(5);
    if (timerRef.current) window.clearInterval(timerRef.current);
    timerRef.current = window.setInterval(() => {
      setCountdown((c) => (c > 1 ? c - 1 : 0));
    }, 1000);
    try {
      const existingSelf = enrollIsSelf ? selfProfile : undefined;
      const prof = await api.enrollVoiceSample({
        name: clean,
        isSelf: enrollIsSelf,
        seconds: 5,
        targetProfileId: existingSelf?.id,
      });
      if (!mountedRef.current) return;
      setStatusMsg(`Saved voiceprint for "${prof.name}".`);
      await refresh();
    } catch (err) {
      if (mountedRef.current) onError(`enrollment: ${err}`);
    } finally {
      if (timerRef.current) {
        window.clearInterval(timerRef.current);
        timerRef.current = null;
      }
      if (mountedRef.current) {
        setCountdown(0);
        setEnrolling(false);
      }
    }
  };

  const enrollFromMeeting = async () => {
    if (!currentMeetingId || enrollingFromMeeting || !hasCurrentMeetingMicSegments) return;
    setEnrollingFromMeeting(true);
    try {
      const nameToUse = selfProfile?.name || enrollName.trim() || "Me";
      const prof = await api.enrollSelfFromMeeting(currentMeetingId, nameToUse);
      if (mountedRef.current) setStatusMsg(`Updated voiceprint for "${prof.name}".`);
      await refresh();
    } catch (err) {
      if (mountedRef.current) onError(`learn voice: ${err}`);
    } finally {
      if (mountedRef.current) setEnrollingFromMeeting(false);
    }
  };

  return (
    <div className="modal-backdrop" onClick={onClose}>
      <div
        className="modal-v2"
        role="dialog"
        aria-modal="true"
        aria-label="Voices and Profiles"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="modal-head">
          <h2>Voices &amp; Profiles</h2>
          <button type="button" className="icon-ghost" onClick={onClose} aria-label="Close">
            <CloseIcon size={15} />
          </button>
        </div>

        <div className="modal-body scroll">
          {!serverConfigured ? (
            <div className="settings-notice">
              Connect your private server in Settings to enable voice recognition.
            </div>
          ) : (
            <>
              {statusMsg && <div className="settings-notice">{statusMsg}</div>}

              <div className="settings-group">
                <div className="settings-group-title">Quick Enrollment</div>
                <div className="enroll-bar">
                  <input
                    type="text"
                    value={enrollName}
                    onChange={(e) => setEnrollName(e.target.value)}
                    placeholder="Name…"
                    disabled={enrolling}
                  />
                  <label className="check-inline">
                    <input
                      type="checkbox"
                      checked={enrollIsSelf}
                      onChange={(e) => setEnrollIsSelf(e.target.checked)}
                    />
                    <span>Me</span>
                  </label>
                  <button
                    type="button"
                    className="btn-accent-sm"
                    disabled={enrolling || meetingRunning}
                    onClick={startEnroll}
                  >
                    <MicIcon size={12} />
                    <span>{enrolling ? `${countdown}s…` : "Record 5s"}</span>
                  </button>
                </div>
                {enrolling && <AudioMeter active micOnly />}

                {currentMeetingId && hasCurrentMeetingMicSegments && (
                  <button
                    type="button"
                    className="btn-ghost-sm"
                    style={{ marginTop: 8 }}
                    disabled={enrollingFromMeeting}
                    onClick={enrollFromMeeting}
                  >
                    <SparkleIcon size={12} />
                    <span>
                      {enrollingFromMeeting
                        ? "Learning…"
                        : "Learn my voice from this meeting"}
                    </span>
                  </button>
                )}
              </div>

              <div className="settings-group">
                <div className="settings-group-title">
                  Saved Voices ({speakers.length})
                </div>
                {speakers.length === 0 ? (
                  <p className="sr-sub">
                    Click any speaker name in a transcript to save their voiceprint.
                  </p>
                ) : (
                  <div className="spk-list-v2">
                    {speakers.map((s) => (
                      <div key={s.id} className="spk-row-v2">
                        <span className="spk-dot lg" style={{ background: s.color }} />
                        {editingId === s.id ? (
                          <input
                            className="spk-inline-edit"
                            autoFocus
                            value={editName}
                            onChange={(e) => setEditName(e.target.value)}
                            onBlur={async () => {
                              const clean = editName.trim();
                              setEditingId(null);
                              if (clean && clean !== s.name) {
                                await api.updateSpeakerProfile({ speakerId: s.id, name: clean });
                                await refresh();
                              }
                            }}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") (e.target as HTMLInputElement).blur();
                              if (e.key === "Escape") setEditingId(null);
                            }}
                          />
                        ) : (
                          <button
                            type="button"
                            className="spk-name-btn"
                            onClick={() => {
                              setEditingId(s.id);
                              setEditName(s.name);
                            }}
                          >
                            <span>{s.name}</span>
                            {s.is_self && <span className="spk-self-pill">You</span>}
                          </button>
                        )}

                        <div className="spk-row-right">
                          <div className="color-dot-row">
                            {PALETTE.map((c) => (
                              <button
                                key={c}
                                type="button"
                                className={`mini-swatch${s.color === c ? " active" : ""}`}
                                style={{ background: c }}
                                onClick={async () => {
                                  await api.updateSpeakerProfile({ speakerId: s.id, color: c });
                                  await refresh();
                                }}
                                aria-label="Set color"
                              />
                            ))}
                          </div>
                          {speakers.length > 1 &&
                            (mergeSourceId === s.id ? (
                              <select
                                className="sr-select compact"
                                defaultValue=""
                                onChange={async (e) => {
                                  if (!e.target.value) return;
                                  setMergeSourceId(null);
                                  await api.mergeSpeakerProfiles(s.id, e.target.value);
                                  await refresh();
                                }}
                                onBlur={() => setMergeSourceId(null)}
                              >
                                <option value="" disabled>
                                  Into…
                                </option>
                                {speakers
                                  .filter((o) => o.id !== s.id)
                                  .map((o) => (
                                    <option key={o.id} value={o.id}>
                                      {o.name}
                                    </option>
                                  ))}
                              </select>
                            ) : (
                              <button
                                type="button"
                                className="btn-ghost-xs"
                                onClick={() => setMergeSourceId(s.id)}
                              >
                                Merge
                              </button>
                            ))}
                          <button
                            type="button"
                            className={`icon-ghost${armedDeleteId === s.id ? " danger-armed" : ""}`}
                            onClick={async () => {
                              if (armedDeleteId === s.id) {
                                setArmedDeleteId(null);
                                await api.deleteSpeakerProfile(s.id);
                                await refresh();
                              } else {
                                setArmedDeleteId(s.id);
                              }
                            }}
                            title={armedDeleteId === s.id ? "Click to confirm" : "Delete"}
                          >
                            <TrashIcon size={12} />
                          </button>
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </>
          )}
        </div>

        <div className="modal-foot">
          <button type="button" className="btn-ghost-sm" onClick={onClose}>
            Done
          </button>
        </div>
      </div>
    </div>
  );
}
