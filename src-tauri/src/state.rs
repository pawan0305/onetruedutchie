use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use tauri::{AppHandle, Emitter};
use tokio::sync::{mpsc, Notify};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::settings;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Segment {
    pub id: Uuid,
    pub started_at: DateTime<Utc>,
    /// Source-language transcription (kept named `dutch` for backward compat with saved meetings).
    pub dutch: String,
    /// Target-language translation.
    #[serde(default)]
    pub english: Option<String>,
    /// Human-readable speaker label (e.g. "You", "Klaas", "Speaker 1").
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
    /// True if the user starred/bookmarked this moment.
    #[serde(default)]
    pub bookmarked: bool,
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
}

impl MeetingHandle {
    pub fn mark_dirty(&self) {
        self.dirty.store(true, Ordering::Release);
    }

    pub fn signal_finished(&self) {
        self.is_finished.store(true, Ordering::Release);
        self.finished.notify_waiters();
    }
}

pub struct AppState {
    pub app_handle: AppHandle,
    pub data_dir: PathBuf,
    enrolling_mic_count: AtomicUsize,
    mic_muted: Arc<AtomicBool>,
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
    pub fn new(app_handle: AppHandle, data_dir: PathBuf) -> Self {
        Self {
            app_handle,
            data_dir,
            enrolling_mic_count: AtomicUsize::new(0),
            mic_muted: Arc::new(AtomicBool::new(false)),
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

    pub fn begin_mic_enroll(self: &Arc<Self>) -> MicEnrollGuard {
        self.enrolling_mic_count.fetch_add(1, Ordering::AcqRel);
        MicEnrollGuard {
            state: Arc::clone(self),
        }
    }

    pub fn is_enrolling_mic(&self) -> bool {
        self.enrolling_mic_count.load(Ordering::Acquire) > 0
    }

    pub fn meetings_dir(&self) -> PathBuf {
        self.data_dir.join("meetings")
    }

    pub fn current(&self) -> Option<Arc<MeetingHandle>> {
        self.inner.read().current.clone()
    }

    pub fn set_current(&self, handle: Arc<MeetingHandle>) {
        let mut inner = self.inner.write();
        inner.current = Some(handle);
        inner.call_detected = false;
    }

    pub fn clear_current(&self) {
        self.inner.write().current = None;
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

    /// Emit to `main` and also to `overlay` ONLY when the subtitle overlay is active (`mode != "off"`).
    pub fn emit_live<S: Serialize + Clone>(&self, event: &str, payload: S) {
        let overlay_active = settings::read_overlay_mode() != "off";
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

    /// Emit to both `main` and `overlay` unconditionally (e.g. `overlay:mode`, `overlay:settings`).
    pub fn emit_both<S: Serialize + Clone>(&self, event: &str, payload: S) {
        if let Err(err) = self.app_handle.emit_to("main", event, payload.clone()) {
            tracing::debug!(?err, %event, "emit_both(main) failed");
        }
        if let Err(err) = self.app_handle.emit_to("overlay", event, payload) {
            tracing::debug!(?err, %event, "emit_both(overlay) failed");
        }
    }
}
