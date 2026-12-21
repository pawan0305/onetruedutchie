import { memo } from "react";
import {
  computeMeetingDurationMs,
  formatClock,
  formatDuration,
  formatRelativeTime,
} from "../lib/format";
import type {
  CallPreBriefPayload,
  MeetingSummaryRow,
  SettingsView,
  UpcomingMeeting,
} from "../lib/types";
import {
  CalendarIcon,
  EyeOffIcon,
  HeadphonesIcon,
  SearchIcon,
  SparkleIcon,
} from "./Icons";

interface Props {
  settings: SettingsView | null;
  upcoming: UpcomingMeeting[];
  preBrief: CallPreBriefPayload | null;
  calendarStatus: string;
  recentMeetings: MeetingSummaryRow[];
  audioOnly: boolean;
  starting: boolean;
  onStart: (title?: string) => void;
  onToggleAudioOnly: () => void;
  onConnectCalendar: () => void;
  onOpenMeeting: (id: string) => void;
  onOpenCommandPalette: () => void;
  onOpenSettings: () => void;
  onClickSpeaker: (name: string, rect: DOMRect) => void;
}

export const PreCallHome = memo(function PreCallHome({
  settings,
  upcoming,
  preBrief,
  calendarStatus,
  recentMeetings,
  audioOnly,
  starting,
  onStart,
  onToggleAudioOnly,
  onConnectCalendar,
  onOpenMeeting,
  onOpenCommandPalette,
  onOpenSettings,
  onClickSpeaker,
}: Props) {
  const ready = settings?.ready_to_start ?? false;
  const audioMode = settings?.audio_mode === "room" ? "In-person room" : "Online call";
  const nextMeeting = preBrief?.meeting ?? upcoming[0] ?? null;
  const calendarConnected = Boolean(settings?.calendar_enabled);

  return (
    <div className="home-canvas scroll">
      <div className="home-inner">
        <div className="home-greeting">
          <h1>Ready when your call starts</h1>
          <p className="home-sub">
            Private real-time transcription, Dutch ↔ English translation, and live rescue — right on your Mac.
          </p>
        </div>

        <section className="hero-card">
          {nextMeeting ? (
            <>
              <div className="hero-top">
                <div className="hero-meta">
                  <CalendarIcon size={13} />
                  <span>{formatRelativeTime(nextMeeting.starts_at)}</span>
                  <span className="dot-sep">·</span>
                  <span>{formatClock(nextMeeting.starts_at)}</span>
                </div>
                <button
                  type="button"
                  className={`pill-toggle${audioOnly ? " active" : ""}`}
                  onClick={onToggleAudioOnly}
                  title="Skip slide capture for this call"
                >
                  <EyeOffIcon size={12} />
                  <span>{audioOnly ? "Audio only" : "Visuals on"}</span>
                </button>
              </div>

              <h2 className="hero-title">{nextMeeting.title}</h2>

              {nextMeeting.attendees.length > 0 && (
                <div className="hero-attendees">
                  {nextMeeting.attendees.slice(0, 6).map((a) => (
                    <button
                      key={a}
                      type="button"
                      className="attendee-chip"
                      onClick={(e) =>
                        onClickSpeaker(a, e.currentTarget.getBoundingClientRect())
                      }
                      title="View recent context"
                    >
                      {a}
                    </button>
                  ))}
                  {nextMeeting.attendees.length > 6 && (
                    <span className="attendee-more">
                      +{nextMeeting.attendees.length - 6}
                    </span>
                  )}
                </div>
              )}

              {preBrief && preBrief.bullets.length > 0 && (
                <div className="prebrief-box">
                  <div className="prebrief-label">
                    <SparkleIcon size={12} />
                    <span>Pre-call brief</span>
                  </div>
                  <ul>
                    {preBrief.bullets.slice(0, 3).map((b, i) => (
                      <li key={i}>{b}</li>
                    ))}
                  </ul>
                </div>
              )}

              <div className="hero-actions">
                <button
                  type="button"
                  className="btn-primary-lg"
                  disabled={!ready || starting}
                  onClick={() => (ready ? onStart(nextMeeting.title) : onOpenSettings())}
                >
                  <span className="rec-circle" />
                  <span>{starting ? "Starting…" : "Start Meeting"}</span>
                  <kbd>⌘⇧R</kbd>
                </button>
                <span className="hero-mode-note">
                  <HeadphonesIcon size={13} />
                  <span>{audioMode}</span>
                </span>
              </div>
            </>
          ) : (
            <>
              <div className="hero-top">
                <span className="hero-ready-badge">
                  <span className="sb-status-dot ok" />
                  <span>{ready ? `${audioMode} · Ready` : "Setup needed"}</span>
                </span>
                <button
                  type="button"
                  className={`pill-toggle${audioOnly ? " active" : ""}`}
                  onClick={onToggleAudioOnly}
                  title="Skip slide capture for this call"
                >
                  <EyeOffIcon size={12} />
                  <span>{audioOnly ? "Audio only" : "Visuals on"}</span>
                </button>
              </div>

              <div className="hero-actions solo">
                <button
                  type="button"
                  className="btn-primary-lg"
                  disabled={starting}
                  onClick={() => (ready ? onStart() : onOpenSettings())}
                >
                  <span className="rec-circle" />
                  <span>
                    {!ready
                      ? "Connect Server or API Key"
                      : starting
                        ? "Starting…"
                        : "Start Meeting"}
                  </span>
                  {ready && <kbd>⌘⇧R</kbd>}
                </button>

                <button
                  type="button"
                  className="btn-secondary-lg"
                  onClick={onOpenCommandPalette}
                >
                  <SearchIcon size={14} />
                  <span>Search or ask</span>
                  <kbd>⌘K</kbd>
                </button>
              </div>

              {!calendarConnected && (
                <div className="calendar-optin">
                  <div className="calendar-optin-copy">
                    <CalendarIcon size={14} />
                    <span>
                      <strong>Connect Calendar</strong> — stays on your Mac, auto-titles calls &amp; improves speaker matching.
                    </span>
                  </div>
                  <button
                    type="button"
                    className="btn-ghost-sm"
                    onClick={onConnectCalendar}
                  >
                    {calendarStatus === "denied" ? "Denied in System Settings" : "Connect"}
                  </button>
                </div>
              )}
            </>
          )}
        </section>

        <div className="home-shortcuts">
          <div className="shortcut-tile">
            <kbd>⌘⇧Space</kbd>
            <span>Live rescue sheet</span>
          </div>
          <div className="shortcut-tile">
            <kbd>⌘⇧L</kbd>
            <span>Move or adjust captions</span>
          </div>
          <div className="shortcut-tile">
            <kbd>⌘⇧B</kbd>
            <span>Flag key moment</span>
          </div>
          <div className="shortcut-tile">
            <kbd>⌘K</kbd>
            <span>Search past calls</span>
          </div>
        </div>

        {recentMeetings.length > 0 && (
          <section className="home-recent">
            <div className="section-heading">Recent meetings</div>
            <div className="recent-list">
              {recentMeetings.slice(0, 4).map((r) => {
                const dur = formatDuration(computeMeetingDurationMs(r));
                return (
                  <button
                    key={r.id}
                    type="button"
                    className="recent-row"
                    onClick={() => onOpenMeeting(r.id)}
                  >
                    <div className="recent-main">
                      <span className="recent-title">{r.title}</span>
                      <span className="recent-meta">
                        {new Date(r.started_at).toLocaleDateString(undefined, {
                          weekday: "short",
                          month: "short",
                          day: "numeric",
                        })}
                        {" · "}
                        {formatClock(r.started_at)}
                        {dur ? ` · ${dur}` : ""}
                      </span>
                    </div>
                    {r.speakers && r.speakers.length > 0 && (
                      <span className="recent-speakers">
                        {r.speakers
                          .filter((s) => !/^Speaker \d+$/i.test(s))
                          .slice(0, 3)
                          .join(", ")}
                      </span>
                    )}
                  </button>
                );
              })}
            </div>
          </section>
        )}
      </div>
    </div>
  );
});
