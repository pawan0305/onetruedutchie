import type { Meeting, MeetingSummaryRow } from "./types";

const TEMPLATE_LABELS: Record<string, string> = {
  executive: "Executive Recap",
  actions: "Action Items",
  one_on_one: "1:1 Check-in",
  technical: "Tech Brief",
  followup_email: "Follow-Up Email",
};

export function templateDisplayName(t?: string | null): string {
  if (!t) return "Summary";
  return TEMPLATE_LABELS[t] ?? t;
}

export function formatClock(iso: string): string {
  const d = new Date(iso);
  if (!Number.isFinite(d.getTime())) return "--:--";
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}`;
}

export function formatClockFull(iso: string): string {
  const d = new Date(iso);
  if (!Number.isFinite(d.getTime())) return "--:--:--";
  return `${String(d.getHours()).padStart(2, "0")}:${String(d.getMinutes()).padStart(2, "0")}:${String(d.getSeconds()).padStart(2, "0")}`;
}

export function formatOffsetMs(ms: number | null | undefined): string {
  if (typeof ms !== "number" || !Number.isFinite(ms) || ms < 0) return "0:00";
  const totalSec = Math.floor(ms / 1000);
  const hh = Math.floor(totalSec / 3600);
  const mm = Math.floor((totalSec % 3600) / 60);
  const ss = totalSec % 60;
  if (hh > 0) {
    return `${hh}:${String(mm).padStart(2, "0")}:${String(ss).padStart(2, "0")}`;
  }
  return `${mm}:${String(ss).padStart(2, "0")}`;
}

export function formatDuration(ms: number | null | undefined): string {
  if (typeof ms !== "number" || !Number.isFinite(ms) || ms <= 0) return "";
  const totalMin = Math.round(ms / 60_000);
  if (totalMin < 1) {
    const secs = Math.max(1, Math.round(ms / 1000));
    return `${secs}s`;
  }
  if (totalMin < 60) return `${totalMin}m`;
  const hh = Math.floor(totalMin / 60);
  const mm = totalMin % 60;
  return mm > 0 ? `${hh}h ${mm}m` : `${hh}h`;
}

export function computeMeetingDurationMs(
  row: Pick<MeetingSummaryRow, "started_at" | "ended_at" | "duration_ms">,
): number | null {
  if (typeof row.duration_ms === "number" && row.duration_ms > 0) {
    return row.duration_ms;
  }
  if (row.ended_at) {
    const a = new Date(row.started_at).getTime();
    const b = new Date(row.ended_at).getTime();
    if (Number.isFinite(a) && Number.isFinite(b) && b > a) {
      return b - a;
    }
  }
  return null;
}

export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes <= 0) return "0 MB";
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
  if (bytes < 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)} GB`;
}

export function dateGroupLabel(iso: string): string {
  const d = new Date(iso);
  if (!Number.isFinite(d.getTime())) return "Earlier";
  const now = new Date();
  const startOfToday = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  const startOfDay = new Date(d.getFullYear(), d.getMonth(), d.getDate()).getTime();
  const diffDays = Math.round((startOfToday - startOfDay) / 86_400_000);
  if (diffDays <= 0) return "Today";
  if (diffDays === 1) return "Yesterday";
  if (diffDays < 7) return "This Week";
  if (diffDays < 30) return "Earlier This Month";
  return d.toLocaleDateString(undefined, { month: "long", year: "numeric" });
}

export function speakerInitials(name: string): string {
  const parts = name.trim().split(/\s+/).filter(Boolean);
  if (parts.length === 0) return "?";
  if (parts.length === 1) return parts[0].slice(0, 2).toUpperCase();
  return `${parts[0][0]}${parts[parts.length - 1][0]}`.toUpperCase();
}

export function formatRelativeTime(iso: string): string {
  const ms = new Date(iso).getTime() - Date.now();
  const mins = Math.round(ms / 60_000);
  if (mins <= -1) return "In progress";
  if (mins <= 0) return "Starting now";
  if (mins === 1) return "In 1 min";
  if (mins < 60) return `In ${mins} min`;
  const hrs = Math.round(mins / 60);
  return `In ${hrs}h`;
}

export function buildMeetingMarkdown(m: Meeting): string {
  const lines: string[] = [];
  lines.push(`# ${m.title}`);
  lines.push("");
  const metaBits = [new Date(m.started_at).toLocaleString()];
  const dur = computeMeetingDurationMs({
    started_at: m.started_at,
    ended_at: m.ended_at,
    duration_ms: m.audio_duration_ms,
  });
  if (dur) metaBits.push(formatDuration(dur));
  lines.push(`- **Date:** ${metaBits.join(" · ")}`);

  const seenSpeakers = new Set<string>();
  const speakers: string[] = [];
  for (const s of m.segments) {
    if (s.is_final && s.speaker && !seenSpeakers.has(s.speaker)) {
      seenSpeakers.add(s.speaker);
      speakers.push(s.speaker);
    }
  }
  if (speakers.length > 0) {
    lines.push(`- **Speakers:** ${speakers.join(", ")}`);
  }
  if (m.tags && m.tags.length > 0) {
    lines.push(`- **Tags:** ${m.tags.map((t) => `#${t}`).join(" ")}`);
  }

  if (m.summary && m.summary.trim()) {
    const label = templateDisplayName(m.summary_template);
    lines.push("");
    lines.push(`## ${label}`);
    lines.push("");
    lines.push(m.summary.trim());
  }

  if (m.beats && m.beats.length > 0) {
    lines.push("");
    lines.push("## Key Chapters");
    lines.push("");
    for (const b of m.beats) {
      lines.push(`- **[${formatOffsetMs(b.start_ms)}] ${b.title}:** ${b.summary}`);
    }
  }

  if (m.notes && m.notes.trim()) {
    lines.push("");
    lines.push("## Notes");
    lines.push("");
    lines.push(m.notes.trim());
  }

  const flagged = m.segments.filter((s) => s.is_final && s.bookmarked);
  if (flagged.length > 0) {
    lines.push("");
    lines.push("## Flagged Moments");
    lines.push("");
    for (const s of flagged) {
      const who = s.speaker || (s.is_self ? "You" : "Speaker");
      const src = s.dutch.trim();
      const tr = s.english?.trim();
      const distinct = !!tr && tr.toLowerCase() !== src.toLowerCase();
      lines.push(
        distinct
          ? `- **[${formatClockFull(s.started_at)}] ${who}:** ${tr} *(original: ${src})*`
          : `- **[${formatClockFull(s.started_at)}] ${who}:** ${src}`,
      );
    }
  }

  return `${lines.join("\n")}\n`;
}

export function findSegmentIndexFromEnd(
  segments: { id: string }[],
  id: string,
): number {
  for (let i = segments.length - 1; i >= 0; i--) {
    if (segments[i].id === id) return i;
  }
  return -1;
}
