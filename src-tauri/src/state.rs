use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter};
use tokio::sync::{mpsc, Notify};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::audio::{DictationTap, SidecarControl};
use crate::db::Database;
use crate::settings;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SummaryRecord {
    pub template: String,
    pub summary: String,
    pub updated_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeetingBeat {
    pub id: String,
    pub meeting_id: Uuid,
    pub title: String,
    pub summary: String,
    pub start_ms: i64,
    #[serde(default)]
    pub cited_segment_ids: Vec<Uuid>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeetingSlide {
    pub id: String,
    pub meeting_id: Uuid,
    pub offset_ms: i64,
    pub captured_at: DateTime<Utc>,
    #[serde(default)]
    pub app_bundle: String,
    #[serde(default)]
    pub window_title: String,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub terms: Vec<String>,
    #[serde(default)]
    pub thumb_path: String,
    #[serde(default)]
    pub thumb_url: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct IdiomNote {
    pub term: String,
    pub explanation: String,
    #[serde(default)]
    pub seg_id: Option<Uuid>,
    #[serde(default)]
    pub seg_alias: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LivePulse {
    pub meeting_id: Uuid,
    pub now_topic: String,
    pub rolling_2m_digest: String,
    #[serde(default)]
    pub open_question_for_me: Option<String>,
    #[serde(default)]
    pub idiom_notes: Vec<IdiomNote>,
    #[serde(default)]
    pub cited_segment_ids: Vec<Uuid>,
    pub updated_at: DateTime<Utc>,
    #[serde(default)]
    pub source: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LiveRescueResult {
    pub mode: String,
    pub answer: String,
    #[serde(default)]
    pub cited_segment_ids: Vec<Uuid>,
    #[serde(default)]
    pub source_segment_id: Option<Uuid>,
    pub source: String,
    #[serde(default)]
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolishStatus {
    #[serde(default)]
    pub meeting_id: Option<Uuid>,
    pub state: String,
    #[serde(default)]
    pub engine: Option<String>,
    #[serde(default)]
    pub detail: Option<String>,
    #[serde(default)]
    pub progress_pct: Option<u8>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub queued_count: usize,
}

impl Default for PolishStatus {
    fn default() -> Self {
        Self {
            meeting_id: None,
            state: "idle".to_string(),
            engine: None,
            detail: None,
            progress_pct: None,
            reason: None,
            queued_count: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UnknownSpeakerCluster {
    pub cluster_id: String,
    #[serde(default)]
    pub suggested_name: Option<String>,
    pub segment_count: usize,
    pub total_ms: i64,
    #[serde(default)]
    pub sample_segment_ids: Vec<Uuid>,
    #[serde(default)]
    pub sample_text: String,
    #[serde(default)]
    pub speaker_confidence: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DossierMeetingRef {
    pub meeting_id: Uuid,
    pub title: String,
    pub started_at: DateTime<Utc>,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerDossier {
    #[serde(default)]
    pub profile_id: Option<String>,
    pub name: String,
    pub meeting_count: usize,
    #[serde(default)]
    pub last_seen_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub recent_meetings: Vec<DossierMeetingRef>,
    #[serde(default)]
    pub open_items: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeetingAudioInfo {
    pub exists: bool,
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub duration_ms: Option<i64>,
    pub size_bytes: u64,
    pub retention: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SystemComputeStatus {
    pub compute_mode: String,
    pub ac_power: bool,
    pub available_ram_mb: u64,
    pub thermal_state: String,
    pub local_llm_detected: bool,
    pub local_llm_bin: String,
    pub server_reachable: bool,
    pub active_route: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerUndoEntry {
    pub meeting_id: Uuid,
    pub snapshots: Vec<SegmentSpeakerSnapshot>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentSpeakerSnapshot {
    pub segment_id: Uuid,
    pub speaker: Option<String>,
    pub speaker_profile_id: Option<String>,
    pub speaker_cluster_id: Option<String>,
    pub speaker_color: Option<String>,
    pub speaker_confidence: Option<f32>,
    pub is_self: bool,
    pub manual_speaker_lock: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WordConfidence {
    pub w: String,
    /// Start offset in ms relative to segment onset.
    pub s: i64,
    /// End offset in ms relative to segment onset.
    pub e: i64,
    /// Probability / confidence score (0..1).
    pub p: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTraceStep {
    pub run_id: String,
    pub step: usize,
    pub tool: String,
    pub source: String,
    pub status: String,
    pub summary: String,
    pub ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentCitation {
    pub source: String,
    pub title: String,
    #[serde(default)]
    pub ref_id: Option<String>,
    pub snippet: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentAskResult {
    pub run_id: String,
    pub answer: String,
    #[serde(default)]
    pub cited_segment_ids: Vec<Uuid>,
    #[serde(default)]
    pub citations: Vec<AgentCitation>,
    #[serde(default)]
    pub trace: Vec<AgentTraceStep>,
    pub model: String,
    pub provider: String,
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelOption {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub owned_by: Option<String>,
    #[serde(default)]
    pub tier: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CopilotCliStatus {
    pub installed: bool,
    pub bin_path: String,
    #[serde(default)]
    pub version: Option<String>,
    pub host: String,
    pub authenticated: bool,
    #[serde(default)]
    pub detail: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpConnectorTestResult {
    pub ok: bool,
    pub connector_id: String,
    #[serde(default)]
    pub server_name: Option<String>,
    #[serde(default)]
    pub read_only_tools: Vec<String>,
    #[serde(default)]
    pub blocked_write_tools: Vec<String>,
    #[serde(default)]
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextFolderInfo {
    pub path: String,
    pub doc_count: usize,
    pub chunk_count: usize,
    #[serde(default)]
    pub last_indexed_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContextPack {
    pub meeting_id: Uuid,
    #[serde(default)]
    pub terms: Vec<String>,
    #[serde(default)]
    pub people: Vec<String>,
    #[serde(default)]
    pub brief_md: String,
    #[serde(default)]
    pub sources: Vec<AgentCitation>,
    pub created_at: DateTime<Utc>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictationRecord {
    pub id: String,
    pub created_at: String,
    pub mode: String,
    pub raw_text: String,
    pub text: String,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub app_name: String,
    #[serde(default)]
    pub app_bundle: String,
    #[serde(default)]
    pub duration_ms: i64,
    #[serde(default)]
    pub latency_ms: i64,
    #[serde(default)]
    pub pasted: bool,
    #[serde(default)]
    pub during_meeting: bool,
    #[serde(default)]
    pub stt_engine: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictationStatePayload {
    pub phase: String,
    pub mode: String,
    pub trigger: String,
    pub during_meeting: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error: Option<String>,
    pub accessibility_trusted: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DictationLevelPayload {
    pub level: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Segment {
    pub id: Uuid,
    pub started_at: DateTime<Utc>,
    /// Source-language transcription (kept named `dutch` for backward compat with saved meetings).
    pub dutch: String,
    /// Target-language translation.
    #[serde(default)]
    pub english: Option<String>,
    /// Human-readable speaker label (e.g. "You", "Speaker 1").
    #[serde(default)]
    pub speaker: Option<String>,
    /// Legacy Deepgram speaker id (kept for backward compat).
    #[serde(default)]
    pub speaker_id: Option<u32>,
    /// Persistent server voiceprint profile UUID (if recognized/enrolled).
    #[serde(default)]
    pub speaker_profile_id: Option<String>,
    /// Session-local cluster ID (used to retroactively relabel all turns of a voice).
    #[serde(default)]
    pub speaker_cluster_id: Option<String>,
    /// Display accent color for this speaker badge.
    #[serde(default)]
    pub speaker_color: Option<String>,
    /// Voiceprint match confidence (0..1).
    #[serde(default)]
    pub speaker_confidence: Option<f32>,
    /// Capture source channel ("mic" | "sys").
    #[serde(default)]
    pub channel: Option<String>,
    /// Detected ISO-639-1 language code ("nl", "en", ...).
    #[serde(default)]
    pub language: Option<String>,
    /// True if this segment is the local user ("You").
    #[serde(default)]
    pub is_self: bool,
    /// Optional stabilized word prefix for live interims (never persisted for finals).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stable_text: Option<String>,
    /// True if the user starred/flagged this moment.
    #[serde(default)]
    pub bookmarked: bool,
    /// True once the user manually edited the transcript text (never overwritten by polish).
    #[serde(default)]
    pub user_edited: bool,
    /// True once the user manually locked/assigned the speaker (never overwritten by polish).
    #[serde(default)]
    pub manual_speaker_lock: bool,
    /// Millisecond offset from meeting start (aligns audio replay & slides).
    #[serde(default)]
    pub offset_ms: Option<i64>,
    /// Revision source ("draft" | "polished").
    #[serde(default)]
    pub revision: Option<String>,
    /// Per-word confidence scores emitted on finals (when provided by STT).
    #[serde(default)]
    pub words: Vec<WordConfidence>,
    /// Segment-level Whisper average logprob (free telemetry).
    #[serde(default)]
    pub avg_logprob: Option<f32>,
    /// Confidence provenance ("whisper_dtw" | "tdt_logprob" | "segment_only").
    #[serde(default)]
    pub confidence_source: Option<String>,
    pub is_final: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub at: DateTime<Utc>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MeetingCost {
    #[serde(default)]
    pub deepgram_audio_secs: f64,
    #[serde(default)]
    pub anthropic_input_tokens: u64,
    #[serde(default)]
    pub anthropic_output_tokens: u64,
    #[serde(default)]
    pub anthropic_cache_read_tokens: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Meeting {
    pub id: Uuid,
    pub title: String,
    pub started_at: DateTime<Utc>,
    #[serde(default)]
    pub ended_at: Option<DateTime<Utc>>,
    #[serde(default)]
    pub segments: Vec<Segment>,
    #[serde(default)]
    pub summary: Option<String>,
    #[serde(default)]
    pub summary_updated_at: Option<DateTime<Utc>>,
    /// Summary template ID last used ("executive" | "actions" | "one_on_one" | "technical" | "followup_email").
    #[serde(default)]
    pub summary_template: Option<String>,
    /// True once the user manually edited/renamed the meeting title.
    #[serde(default)]
    pub title_edited: bool,
    #[serde(default)]
    pub chat: Vec<ChatMessage>,
    #[serde(default)]
    pub notes: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub speaker_names: HashMap<String, String>,
    #[serde(default)]
    pub cost: MeetingCost,
    /// When true, the read-only MCP server hides this meeting completely.
    #[serde(default)]
    pub no_mcp: bool,
    /// When true, blocks routing any text from this meeting to external/enterprise LLMs.
    #[serde(default)]
    pub no_external_llm: bool,
    /// When true, blocks querying external MCP connectors (M365/Slack/Notion/etc.) for this meeting.
    #[serde(default)]
    pub no_external_context: bool,
    #[serde(default)]
    pub has_audio: bool,
    #[serde(default)]
    pub audio_duration_ms: Option<i64>,
    #[serde(default)]
    pub polish_state: Option<String>,
    #[serde(default)]
    pub beats: Vec<MeetingBeat>,
    #[serde(default)]
    pub calendar_event_id: Option<String>,
    #[serde(default)]
    pub attendees: Vec<String>,
    #[serde(default)]
    pub summaries_by_template: HashMap<String, SummaryRecord>,
}

impl Meeting {
    pub fn new(title: String) -> Self {
        Self {
            id: Uuid::new_v4(),
            title,
            started_at: Utc::now(),
            ended_at: None,
            segments: vec![],
            summary: None,
            summary_updated_at: None,
            summary_template: None,
            title_edited: false,
            chat: vec![],
            notes: String::new(),
            tags: vec![],
            speaker_names: HashMap::new(),
            cost: MeetingCost::default(),
            no_mcp: false,
            no_external_llm: false,
            no_external_context: false,
            has_audio: false,
            audio_duration_ms: None,
            polish_state: None,
            beats: vec![],
            calendar_event_id: None,
            attendees: vec![],
            summaries_by_template: HashMap::new(),
        }
    }

    /// Source-language transcript with speaker names (when present) for Summary & Chat prompts.
    pub fn source_text(&self) -> String {
        let mut out = String::new();
        for seg in self.segments.iter().filter(|s| s.is_final) {
            let line = seg.dutch.trim();
            if line.is_empty() {
                continue;
            }
            if let Some(spk) = seg.speaker.as_deref().filter(|s| !s.trim().is_empty()) {
                out.push_str(&format!("{spk}: {line}\n"));
            } else {
                out.push_str(line);
                out.push('\n');
            }
        }
        out
    }

    /// Bookmarked final segments formatted with timestamps and speaker labels for summary prioritization.
    pub fn bookmarked_text(&self) -> String {
        let mut out = String::new();
        for seg in self.segments.iter().filter(|s| s.is_final && s.bookmarked) {
            let line = seg.dutch.trim();
            if line.is_empty() {
                continue;
            }
            let ts = seg.started_at.format("%H:%M:%S");
            if let Some(spk) = seg.speaker.as_deref().filter(|s| !s.trim().is_empty()) {
                out.push_str(&format!("[{ts}] {spk}: {line}\n"));
            } else {
                out.push_str(&format!("[{ts}] {line}\n"));
            }
        }
        out
    }

    /// Human-readable transcript with [HH:MM:SS] timestamps and speaker names for export.
    pub fn formatted_transcript(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!("# {}\n", self.title));
        out.push_str(&format!(
            "# Started: {}\n",
            self.started_at.format("%Y-%m-%d %H:%M:%S %Z"),
        ));
        if let Some(end) = self.ended_at {
            out.push_str(&format!(
                "# Ended:   {}\n",
                end.format("%Y-%m-%d %H:%M:%S %Z"),
            ));
        }
        if !self.attendees.is_empty() {
            out.push_str(&format!("# Attendees: {}\n", self.attendees.join(", ")));
        }
        out.push('\n');

        for seg in self.segments.iter().filter(|s| s.is_final) {
            let line = seg.dutch.trim();
            if line.is_empty() {
                continue;
            }
            let ts = seg.started_at.format("%H:%M:%S");
            if let Some(spk) = seg.speaker.as_deref().filter(|s| !s.trim().is_empty()) {
                out.push_str(&format!("[{ts}] {spk}: {line}\n"));
            } else {
                out.push_str(&format!("[{ts}] {line}\n"));
            }
        }
        out
    }

    /// Rich Markdown document export including summary, notes, beats, and timestamped transcript.
    pub fn formatted_markdown(&self, slides: &[MeetingSlide]) -> String {
        let mut out = String::new();
        out.push_str(&format!("# {}\n\n", self.title));
        out.push_str(&format!(
            "- **Started:** {}\n",
            self.started_at.format("%Y-%m-%d %H:%M:%S %Z"),
        ));
        if let Some(end) = self.ended_at {
            let mins = (end - self.started_at).num_minutes().max(0);
            out.push_str(&format!("- **Duration:** {} min\n", mins));
        }
        if !self.tags.is_empty() {
            out.push_str(&format!("- **Tags:** {}\n", self.tags.join(", ")));
        }
        if !self.attendees.is_empty() {
            out.push_str(&format!("- **Attendees:** {}\n", self.attendees.join(", ")));
        }
        out.push('\n');

        if let Some(summary) = self.summary.as_deref().filter(|s| !s.trim().is_empty()) {
            out.push_str("## Summary\n\n");
            out.push_str(summary.trim());
            out.push_str("\n\n");
        }
        if !self.beats.is_empty() {
            out.push_str("## Key Moments\n\n");
            for b in &self.beats {
                let secs = (b.start_ms / 1000).max(0);
                out.push_str(&format!(
                    "- **[{:02}:{:02}] {}** — {}\n",
                    secs / 60,
                    secs % 60,
                    b.title,
                    b.summary
                ));
            }
            out.push('\n');
        }
        if !self.notes.trim().is_empty() {
            out.push_str("## Notes\n\n");
            out.push_str(self.notes.trim());
            out.push_str("\n\n");
        }
        if !slides.is_empty() {
            out.push_str("## Shared Screen Context\n\n");
            for sl in slides {
                let secs = (sl.offset_ms / 1000).max(0);
                let excerpt: String = sl.text.split_whitespace().collect::<Vec<_>>().join(" ");
                let short: String = excerpt.chars().take(240).collect();
                if !short.is_empty() {
                    out.push_str(&format!("- **[{:02}:{:02}]** {}\n", secs / 60, secs % 60, short));
                }
            }
            out.push('\n');
        }

        out.push_str("## Transcript\n\n");
        for seg in self.segments.iter().filter(|s| s.is_final) {
            let line = seg.dutch.trim();
            if line.is_empty() {
                continue;
            }
            let ts = seg.started_at.format("%H:%M:%S");
            let star = if seg.bookmarked { " ★" } else { "" };
            if let Some(spk) = seg.speaker.as_deref().filter(|s| !s.trim().is_empty()) {
                out.push_str(&format!("- `[{ts}]` **{spk}**{star}: {line}\n"));
            } else {
                out.push_str(&format!("- `[{ts}]`{star} {line}\n"));
            }
            if let Some(en) = seg.english.as_deref().filter(|e| !e.trim().is_empty() && e.trim() != line) {
                out.push_str(&format!("  > {}\n", en.trim()));
            }
        }
        out
    }

    pub fn unique_speakers(&self) -> Vec<String> {
        let mut out = Vec::new();
        let mut seen = HashSet::new();
        for raw in self.segments.iter().filter_map(|s| s.speaker.as_deref()) {
            let t = raw.trim();
            if t.is_empty() {
                continue;
            }
            if seen.insert(t.to_lowercase()) {
                out.push(t.to_string());
            }
        }
        out
    }

    pub fn dominant_languages(&self) -> Vec<String> {
        let mut counts: HashMap<String, usize> = HashMap::new();
        for seg in self.segments.iter().filter(|s| s.is_final) {
            if let Some(lang) = seg.language.as_deref() {
                let code = lang.trim().to_ascii_lowercase();
                if !code.is_empty() {
                    *counts.entry(code).or_insert(0) += 1;
                }
            }
        }
        let mut pairs: Vec<(String, usize)> = counts.into_iter().collect();
        pairs.sort_by(|a, b| b.1.cmp(&a.1));
        pairs.into_iter().take(3).map(|(k, _)| k).collect()
    }
}

/// Live control commands sent to an active private-server WebSocket session.
#[derive(Debug, Clone)]
pub enum LiveSessionControl {
    UpdateConfig {
        translate: Option<bool>,
        target_language: Option<String>,
        source_language: Option<String>,
        audio_mode: Option<String>,
        keywords: Option<Vec<String>>,
        stt_model: Option<String>,
        allowed_languages: Option<Vec<String>>,
        attendee_names: Option<Vec<String>>,
        glossary_terms: Option<Vec<String>>,
        context_terms: Option<Vec<String>>,
    },
    Flush,
}

pub struct MeetingHandle {
    pub meeting: Arc<RwLock<Meeting>>,
    pub cancel: CancellationToken,
    pub paused: Arc<AtomicBool>,
    /// Monotonically bumped on every pause/resume so silence guard notices short toggles between ticks.
    pub pause_epoch: Arc<AtomicU64>,
    /// Set whenever `meeting` mutates so periodic autosave skips unchanged/paused meetings.
    pub dirty: Arc<AtomicBool>,
    /// Signaled once the orchestrator completes final save and clears `state.current()`.
    pub finished: Arc<Notify>,
    pub is_finished: Arc<AtomicBool>,
    pub control_tx: Option<mpsc::UnboundedSender<LiveSessionControl>>,
    pub sidecar_ctrl: Arc<RwLock<Option<SidecarControl>>>,
    pub glossary_terms: Arc<RwLock<Vec<String>>>,
    pub attendee_names: Arc<RwLock<Vec<String>>>,
    pub last_pulse: Arc<RwLock<Option<LivePulse>>>,
    pub silence_countdown_active: Arc<AtomicBool>,
    pub silence_extend_notify: Arc<Notify>,
    pub context_terms: Arc<RwLock<Vec<String>>>,
}

impl MeetingHandle {
    pub fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    pub fn signal_finished(&self) {
        self.is_finished.store(true, Ordering::Release);
        self.finished.notify_waiters();
    }

    pub fn push_glossary_terms(&self, new_terms: &[String]) -> Vec<String> {
        let mut g = self.glossary_terms.write();
        let mut changed = false;
        for raw in new_terms {
            let t = raw.trim();
            if t.len() < 2 || t.len() > 64 {
                continue;
            }
            if !g.iter().any(|existing| existing.eq_ignore_ascii_case(t)) {
                g.push(t.to_string());
                changed = true;
            }
        }
        if g.len() > 40 {
            let excess = g.len() - 40;
            g.drain(0..excess);
        }
        if changed {
            if let Some(tx) = &self.control_tx {
                let _ = tx.send(LiveSessionControl::UpdateConfig {
                    translate: None,
                    target_language: None,
                    source_language: None,
                    audio_mode: None,
                    keywords: None,
                    stt_model: None,
                    allowed_languages: None,
                    attendee_names: None,
                    glossary_terms: Some(g.clone()),
                    context_terms: None,
                });
            }
        }
        g.clone()
    }
}

/// Per-session stop signal for Dutchie Flow dictation so a release/stop from one
/// session can never race with or leak into a subsequent session.
#[derive(Clone)]
pub struct DictationStopSignal {
    pub session_id: u64,
    stop: Arc<AtomicBool>,
    pub notify: Arc<Notify>,
}

impl DictationStopSignal {
    pub fn new(session_id: u64) -> Self {
        Self {
            session_id,
            stop: Arc::new(AtomicBool::new(false)),
            notify: Arc::new(Notify::new()),
        }
    }

    pub fn request_stop(&self) {
        self.stop.store(true, Ordering::Release);
        self.notify.notify_waiters();
    }

    pub fn is_stopped(&self) -> bool {
        self.stop.load(Ordering::Acquire)
    }
}

pub struct AppState {
    pub app_handle: AppHandle,
    pub data_dir: PathBuf,
    pub db: Arc<Database>,
    enrolling_mic_count: AtomicUsize,
    mic_muted: Arc<AtomicBool>,
    overlay_rescue_open: AtomicBool,
    visual_ocr_paused: AtomicBool,
    meeting_audio_only: AtomicBool,
    sleep_requested: AtomicBool,
    pub polish_notify: Arc<Notify>,
    pub polish_cancel: Mutex<Option<CancellationToken>>,
    pub polish_status: RwLock<PolishStatus>,
    pub mcp_cancel: Mutex<Option<CancellationToken>>,
    pub mcp_running: AtomicBool,
    pub speaker_undo: Mutex<Option<SpeakerUndoEntry>>,
    pub dictation_tap: Arc<DictationTap>,
    pub dictation_phase: RwLock<String>,
    pub dictation_last_state: RwLock<Option<DictationStatePayload>>,
    pub dictation_session_seq: std::sync::atomic::AtomicU64,
    pub dictation_cancel: Mutex<Option<(u64, CancellationToken)>>,
    pub dictation_stop: Mutex<Option<DictationStopSignal>>,
    pub dictation_ptt_active: AtomicBool,
    pub dictation_ptt_restart_queued: AtomicBool,
    #[allow(dead_code)]
    pub last_pre_brief_id: Mutex<Option<String>>,
    inner: RwLock<Inner>,
}

/// RAII guard that suppresses CoreAudio call detection while the app itself is capturing
/// a microphone voice-enrollment sample.
pub struct MicEnrollGuard {
    state: Arc<AppState>,
}

impl Drop for MicEnrollGuard {
    fn drop(&mut self) {
        self.state
            .enrolling_mic_count
            .fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Default)]
struct Inner {
    current: Option<Arc<MeetingHandle>>,
    call_detected: bool,
    call_dismissed_until: Option<Instant>,
}

impl AppState {
    pub fn new(app_handle: AppHandle, data_dir: PathBuf, db: Arc<Database>) -> Self {
        Self {
            app_handle,
            data_dir,
            db,
            enrolling_mic_count: AtomicUsize::new(0),
            mic_muted: Arc::new(AtomicBool::new(false)),
            overlay_rescue_open: AtomicBool::new(false),
            visual_ocr_paused: AtomicBool::new(false),
            meeting_audio_only: AtomicBool::new(settings::read_audio_only_default()),
            sleep_requested: AtomicBool::new(false),
            polish_notify: Arc::new(Notify::new()),
            polish_cancel: Mutex::new(None),
            polish_status: RwLock::new(PolishStatus::default()),
            mcp_cancel: Mutex::new(None),
            mcp_running: AtomicBool::new(false),
            speaker_undo: Mutex::new(None),
            dictation_tap: DictationTap::new(),
            dictation_phase: RwLock::new("idle".to_string()),
            dictation_last_state: RwLock::new(None),
            dictation_session_seq: std::sync::atomic::AtomicU64::new(0),
            dictation_cancel: Mutex::new(None),
            dictation_stop: Mutex::new(None),
            dictation_ptt_active: AtomicBool::new(false),
            dictation_ptt_restart_queued: AtomicBool::new(false),
            last_pre_brief_id: Mutex::new(None),
            inner: RwLock::new(Inner::default()),
        }
    }

    pub fn is_mic_muted(&self) -> bool {
        self.mic_muted.load(Ordering::Relaxed)
    }

    pub fn set_mic_muted(&self, muted: bool) {
        self.mic_muted.store(muted, Ordering::Relaxed);
    }

    pub fn mic_muted_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.mic_muted)
    }

    pub fn dictation_tap(&self) -> Arc<DictationTap> {
        Arc::clone(&self.dictation_tap)
    }

    pub fn current_dictation_phase(&self) -> String {
        self.dictation_phase.read().clone()
    }

    pub fn set_dictation_phase(&self, phase: &str) {
        *self.dictation_phase.write() = phase.to_string();
    }

    pub fn next_dictation_session_id(&self) -> u64 {
        self.dictation_session_seq.fetch_add(1, Ordering::AcqRel) + 1
    }

    pub fn current_dictation_session_id(&self) -> u64 {
        self.dictation_session_seq.load(Ordering::Acquire)
    }

    pub fn set_dictation_last_state(&self, payload: DictationStatePayload) {
        *self.dictation_last_state.write() = Some(payload);
    }

    pub fn current_dictation_state(&self) -> DictationStatePayload {
        if let Some(mut s) = self.dictation_last_state.read().clone() {
            s.during_meeting = self.current().is_some();
            s.accessibility_trusted = crate::macos_window::is_accessibility_trusted();
            return s;
        }
        DictationStatePayload {
            phase: self.current_dictation_phase(),
            mode: settings::read_dictation_mode(),
            trigger: settings::read_dictation_trigger(),
            during_meeting: self.current().is_some(),
            text: None,
            error: None,
            accessibility_trusted: crate::macos_window::is_accessibility_trusted(),
        }
    }

    pub fn is_overlay_rescue_open(&self) -> bool {
        self.overlay_rescue_open.load(Ordering::Relaxed)
    }

    pub fn set_overlay_rescue_open(&self, open: bool) {
        self.overlay_rescue_open.store(open, Ordering::Relaxed);
    }

    pub fn is_visual_ocr_paused(&self) -> bool {
        self.visual_ocr_paused.load(Ordering::Relaxed)
    }

    pub fn set_visual_ocr_paused(&self, paused: bool) {
        self.visual_ocr_paused.store(paused, Ordering::Relaxed);
    }

    pub fn is_meeting_audio_only(&self) -> bool {
        self.meeting_audio_only.load(Ordering::Relaxed)
    }

    pub fn is_audio_only(&self) -> bool {
        self.is_meeting_audio_only()
    }

    pub fn set_meeting_audio_only(&self, audio_only: bool) {
        self.meeting_audio_only.store(audio_only, Ordering::Relaxed);
    }

    pub fn set_audio_only(&self, audio_only: bool) {
        self.set_meeting_audio_only(audio_only);
    }

    /// Invoked by `macos_window::register_sleep_observer` right before macOS sleeps.
    pub fn request_sleep_stop(&self) {
        self.sleep_requested.store(true, Ordering::Release);
        if let Some(handle) = self.current() {
            tracing::info!("macOS will sleep — stopping active meeting gracefully");
            handle.cancel.cancel();
        }
        self.preempt_polish();
        self.dictation_ptt_restart_queued.store(false, Ordering::Release);
        if let Some((_, tok)) = self.dictation_cancel.lock().take() {
            tok.cancel();
        }
        if let Some(sig) = self.dictation_stop.lock().take() {
            sig.request_stop();
        }
    }

    pub fn take_sleep_requested(&self) -> bool {
        self.sleep_requested.swap(false, Ordering::AcqRel)
    }

    pub fn preempt_polish(&self) {
        if let Some(tok) = self.polish_cancel.lock().take() {
            tok.cancel();
        }
    }

    pub fn set_polish_status(&self, status: PolishStatus) {
        *self.polish_status.write() = status.clone();
        self.emit_main("polish:status", status);
    }

    pub fn current_polish_status(&self) -> PolishStatus {
        self.polish_status.read().clone()
    }

    pub fn begin_mic_enroll(self: &Arc<Self>) -> MicEnrollGuard {
        self.enrolling_mic_count.fetch_add(1, Ordering::AcqRel);
        MicEnrollGuard {
            state: Arc::clone(self),
        }
    }

    pub fn is_enrolling_mic(&self) -> bool {
        self.enrolling_mic_count.load(Ordering::Acquire) > 0
    }

    #[allow(dead_code)]
    pub fn meetings_dir(&self) -> PathBuf {
        self.data_dir.join("meetings")
    }

    pub fn spool_dir(&self) -> PathBuf {
        self.data_dir.join("spool")
    }

    pub fn current(&self) -> Option<Arc<MeetingHandle>> {
        self.inner.read().current.clone()
    }

    pub fn set_current(&self, handle: Arc<MeetingHandle>) {
        let mut inner = self.inner.write();
        inner.current = Some(handle);
        inner.call_detected = false;
        drop(inner);
        self.preempt_polish();
        self.dictation_ptt_restart_queued.store(false, Ordering::Release);
        if let Some((_, tok)) = self.dictation_cancel.lock().take() {
            tok.cancel();
        }
        if let Some(sig) = self.dictation_stop.lock().take() {
            sig.request_stop();
        }
    }

    pub fn clear_current(&self) {
        self.inner.write().current = None;
        self.polish_notify.notify_one();
    }

    pub fn is_call_detected(&self) -> bool {
        self.inner.read().call_detected
    }

    pub fn set_call_detected(&self, detected: bool) {
        self.inner.write().call_detected = detected;
    }

    pub fn clear_call_detected(&self) {
        self.inner.write().call_detected = false;
    }

    pub fn is_call_in_cooldown(&self) -> bool {
        self.inner
            .read()
            .call_dismissed_until
            .map(|until| Instant::now() < until)
            .unwrap_or(false)
    }

    pub fn dismiss_call_alert(&self) {
        let mut inner = self.inner.write();
        inner.call_detected = false;
        inner.call_dismissed_until = Some(Instant::now() + Duration::from_secs(20 * 60));
    }

    /// Emit strictly to the main application window (avoids flooding hidden/overlay WebView).
    pub fn emit_main<S: Serialize + Clone>(&self, event: &str, payload: S) {
        if let Err(err) = self.app_handle.emit_to("main", event, payload) {
            tracing::debug!(?err, %event, "emit_main failed");
        }
    }

    /// Emit strictly to the subtitle overlay window.
    pub fn emit_overlay<S: Serialize + Clone>(&self, event: &str, payload: S) {
        if let Err(err) = self.app_handle.emit_to("overlay", event, payload) {
            tracing::debug!(?err, %event, "emit_overlay failed");
        }
    }

    /// Emit to `main` and also to `overlay` when subtitle overlay is active (`mode != "off"`)
    /// OR when the Rescue Sheet HUD is currently open.
    pub fn emit_live<S: Serialize + Clone>(&self, event: &str, payload: S) {
        let overlay_active =
            settings::read_overlay_mode() != "off" || self.is_overlay_rescue_open();
        if overlay_active {
            if let Err(err) = self.app_handle.emit_to("main", event, payload.clone()) {
                tracing::debug!(?err, %event, "emit_live(main) failed");
            }
            if let Err(err) = self.app_handle.emit_to("overlay", event, payload) {
                tracing::debug!(?err, %event, "emit_live(overlay) failed");
            }
        } else {
            self.emit_main(event, payload);
        }
    }

    /// Emit to both `main` and `overlay` unconditionally.
    pub fn emit_both<S: Serialize + Clone>(&self, event: &str, payload: S) {
        if let Err(err) = self.app_handle.emit_to("main", event, payload.clone()) {
            tracing::debug!(?err, %event, "emit_both(main) failed");
        }
        if let Err(err) = self.app_handle.emit_to("overlay", event, payload) {
            tracing::debug!(?err, %event, "emit_both(overlay) failed");
        }
    }

    /// Emit to both `main` and the floating `dictation` pill window.
    pub fn emit_dictation<S: Serialize + Clone>(&self, event: &str, payload: S) {
        if let Err(err) = self.app_handle.emit_to("main", event, payload.clone()) {
            tracing::debug!(?err, %event, "emit_dictation(main) failed");
        }
        if let Err(err) = self.app_handle.emit_to("dictation", event, payload) {
            tracing::debug!(?err, %event, "emit_dictation(dictation) failed");
        }
    }
}
