import { useEffect, useState } from "react";
import { api } from "../lib/tauri";
import type { SpeakerDossier } from "../lib/types";
import { speakerInitials } from "../lib/format";
import { CloseIcon } from "./Icons";

interface Props {
  profileId?: string;
  name: string;
  color?: string;
  anchorRect: DOMRect;
  onOpenMeeting: (meetingId: string) => void;
  onClose: () => void;
}

/**
 * Lightweight just-in-time speaker dossier popover (no CRM tab!).
 * Shows recent meetings and open items for a speaker on click.
 */
export function SpeakerDossierPopover({
  profileId,
  name,
  color = "#58b8ff",
  anchorRect,
  onOpenMeeting,
  onClose,
}: Props) {
  const [dossier, setDossier] = useState<SpeakerDossier | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    let cancelled = false;
    setLoading(true);
    setError(null);
    api
      .getSpeakerDossier({ profileId, name })
      .then((d) => {
        if (!cancelled) setDossier(d);
      })
      .catch((err) => {
        if (!cancelled) setError(String(err));
      })
      .finally(() => {
        if (!cancelled) setLoading(false);
      });
    return () => {
      cancelled = true;
    };
  }, [profileId, name]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [onClose]);

  const width = 320;
  const left = Math.max(12, Math.min(window.innerWidth - width - 12, anchorRect.left));
  const top = Math.max(52, Math.min(window.innerHeight - 360, anchorRect.bottom + 8));

  return (
    <div className="popover-backdrop subtle" onClick={onClose}>
      <div
        className="dossier-popover"
        style={{ top, left, width }}
        role="dialog"
        aria-label={`${name} dossier`}
        onClick={(e) => e.stopPropagation()}
      >
        <div className="dossier-head">
          <div className="dossier-identity">
            <span className="avatar-circle" style={{ background: color }}>
              {speakerInitials(name)}
            </span>
            <div className="dossier-name-col">
              <div className="dossier-name">{dossier?.name || name}</div>
              <div className="dossier-meta">
                {loading
                  ? "Loading context…"
                  : dossier
                    ? `${dossier.meeting_count} meeting${dossier.meeting_count === 1 ? "" : "s"}${
                        dossier.last_seen_at
                          ? ` · last ${new Date(dossier.last_seen_at).toLocaleDateString()}`
                          : ""
                      }`
                    : "No history yet"}
              </div>
            </div>
          </div>
          <button type="button" className="icon-ghost" onClick={onClose} aria-label="Close">
            <CloseIcon size={13} />
          </button>
        </div>

        {error && <div className="dossier-empty">{error}</div>}

        {!loading && !error && dossier && (
          <>
            {dossier.open_items.length > 0 && (
              <div className="dossier-section">
                <div className="dossier-section-label">Open items</div>
                <ul className="dossier-items">
                  {dossier.open_items.slice(0, 3).map((item, i) => (
                    <li key={i}>{item}</li>
                  ))}
                </ul>
              </div>
            )}

            {dossier.recent_meetings.length > 0 ? (
              <div className="dossier-section">
                <div className="dossier-section-label">Recent meetings</div>
                <div className="dossier-meetings">
                  {dossier.recent_meetings.slice(0, 4).map((rm) => (
                    <button
                      key={rm.meeting_id}
                      type="button"
                      className="dossier-meeting-row"
                      onClick={() => {
                        onOpenMeeting(rm.meeting_id);
                        onClose();
                      }}
                    >
                      <div className="dossier-meeting-top">
                        <span className="dossier-meeting-title">{rm.title}</span>
                        <span className="dossier-meeting-date">
                          {new Date(rm.started_at).toLocaleDateString(undefined, {
                            month: "short",
                            day: "numeric",
                          })}
                        </span>
                      </div>
                      {rm.snippet && (
                        <div className="dossier-meeting-snippet">{rm.snippet}</div>
                      )}
                    </button>
                  ))}
                </div>
              </div>
            ) : (
              dossier.open_items.length === 0 && (
                <div className="dossier-empty">
                  No shared meetings indexed yet.
                </div>
              )
            )}
          </>
        )}
      </div>
    </div>
  );
}
