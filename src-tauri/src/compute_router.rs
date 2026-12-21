//! Hybrid Apple Silicon (M5) + Private GPU Server compute router,
//! offline disk spooler, and preemptible `polish_queue` worker.
//!
//! Tiered M5 16 GB unified memory policy (prevents SSD swap alongside Zoom/Chrome):
//!   - `available_ram_mb >= 8192`: eligible for large local synthesis (e.g. 9B Q4)
//!   - `available_ram_mb >= 4096`: eligible for medium local model (e.g. 4B Q4)
//!   - `< 4096`: offload to private server when idle, or defer until next plug-in
//! Live calls ALWAYS hold Priority 0 and cancel any active polish job in `< 1.5 s`.

use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use chrono::Utc;
use tokio::io::AsyncWriteExt;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::audio_archive;
use crate::db::StoredPolishRevision;
use crate::macos_window;
use crate::private_server::{self, PolishExistingSegment, PolishMetadata};
use crate::settings;
use crate::state::{AppState, MeetingBeat, PolishStatus, Segment, SystemComputeStatus};

/// Auto-detect a local `llama-server` Metal binary (user setting takes priority).
pub fn detect_local_llama_server() -> Option<PathBuf> {
    let custom = settings::read_local_llm_path();
    if !custom.trim().is_empty() {
        let p = PathBuf::from(custom.trim());
        if p.exists() {
            return Some(p);
        }
    }
    let candidates = [
        "/opt/homebrew/bin/llama-server",
        "/usr/local/bin/llama-server",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            let sidecar = dir.join("llama-server");
            if sidecar.exists() {
                return Some(sidecar);
            }
        }
    }
    None
}

pub fn resolve_active_route(
    compute_mode: &str,
    ac_power: bool,
    available_ram_mb: u64,
    server_configured: bool,
    local_bin_present: bool,
) -> &'static str {
    match compute_mode {
        "local" => {
            if local_bin_present && available_ram_mb >= 4096 {
                "local-metal"
            } else if local_bin_present {
                "local-deferred-ram"
            } else {
                "local-offline-draft"
            }
        }
        "server" => {
            if server_configured {
                "server"
            } else {
                "unconfigured"
            }
        }
        _ => {
            if server_configured {
                if ac_power && settings::read_m5_ac_synthesis_enabled() && local_bin_present && available_ram_mb >= 8192 {
                    "hybrid-server-live+m5-ac"
                } else {
                    "server"
                }
            } else if local_bin_present && available_ram_mb >= 4096 {
                "local-metal"
            } else {
                "local-offline-draft"
            }
        }
    }
}

pub async fn gather_compute_status(state: &Arc<AppState>) -> SystemComputeStatus {
    let compute_mode = settings::read_compute_mode();
    let ac_power = macos_window::is_ac_power();
    let available_ram_mb = macos_window::available_memory_mb();
    let thermal_state = macos_window::thermal_level();
    let local_bin = detect_local_llama_server();
    let local_llm_detected = local_bin.is_some();
    let local_llm_bin = local_bin
        .map(|p| p.to_string_lossy().to_string())
        .unwrap_or_default();

    let (server_url, server_tok) = settings::read_server_config();
    let server_configured = !server_url.trim().is_empty();
    let server_reachable = if server_configured {
        tokio::time::timeout(
            Duration::from_secs(3),
            private_server::check_health(&server_url, &server_tok),
        )
        .await
        .ok()
        .and_then(|r| r.ok())
        .map(|h| h.ok)
        .unwrap_or(false)
    } else {
        false
    };

    let active_route = resolve_active_route(
        &compute_mode,
        ac_power,
        available_ram_mb,
        server_configured && (server_reachable || compute_mode == "server"),
        local_llm_detected,
    )
    .to_string();

    let _ = state;
    SystemComputeStatus {
        compute_mode,
        ac_power,
        available_ram_mb,
        thermal_state,
        local_llm_detected,
        local_llm_bin,
        server_reachable,
        active_route,
    }
}

/// Offline PCM spool writer — stores un-ACKed stereo PCM chunks on disk during
/// network drops so zero words are lost on Wi-Fi/Tailscale blips.
pub struct DiskSpool {
    path: PathBuf,
    file: Option<tokio::fs::File>,
    bytes_written: u64,
    max_bytes: u64,
}

impl DiskSpool {
    pub fn new(spool_dir: &Path, session_id: &str) -> Self {
        let _ = std::fs::create_dir_all(spool_dir);
        Self {
            path: spool_dir.join(format!("{session_id}.spool.pcm")),
            file: None,
            bytes_written: 0,
            max_bytes: 128 * 1024 * 1024, // cap at ~33 min stereo PCM
        }
    }

    pub async fn append(&mut self, chunk: &[u8]) {
        if self.bytes_written + chunk.len() as u64 > self.max_bytes {
            return;
        }
        if self.file.is_none() {
            if let Ok(f) = tokio::fs::OpenOptions::new()
                .create(true)
                .append(true)
                .open(&self.path)
                .await
            {
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    let _ = std::fs::set_permissions(&self.path, std::fs::Permissions::from_mode(0o600));
                }
                self.file = Some(f);
            }
        }
        if let Some(f) = &mut self.file {
            if f.write_all(chunk).await.is_ok() {
                self.bytes_written += chunk.len() as u64;
            }
        }
    }

    pub fn has_spooled(&self) -> bool {
        self.bytes_written > 0
    }

    #[allow(dead_code)]
    pub fn path(&self) -> &Path {
        &self.path
    }

    pub async fn clear(&mut self) {
        self.file = None;
        self.bytes_written = 0;
        let _ = tokio::fs::remove_file(&self.path).await;
    }

    pub fn cleanup_file(&self) {
        let _ = std::fs::remove_file(&self.path);
    }
}

/// Spawn the background preemptible post-call `polish_queue` worker.
pub fn spawn_polish_worker(state: Arc<AppState>) {
    let notify = Arc::clone(&state.polish_notify);
    tauri::async_runtime::spawn(async move {
        // Periodic sweep for newly-plugged AC or deferred jobs.
        let mut tick = tokio::time::interval(Duration::from_secs(45));
        tick.tick().await;
        loop {
            tokio::select! {
                _ = notify.notified() => {}
                _ = tick.tick() => {}
            }

            // Never compete with an active live call.
            if state.current().is_some() {
                continue;
            }

            let job = match state.db.next_polish_job() {
                Ok(Some(j)) => j,
                _ => continue,
            };

            let queued_count = state.db.queued_polish_count();
            let thermal = macos_window::thermal_level();
            if thermal == "serious" || thermal == "critical" {
                state.set_polish_status(PolishStatus {
                    meeting_id: Some(job.meeting_id),
                    state: "deferred".to_string(),
                    reason: Some(format!("Thermal throttling ({thermal}) — deferred")),
                    queued_count,
                    ..Default::default()
                });
                continue;
            }

            let compute_mode = settings::read_compute_mode();
            let ac_power = macos_window::is_ac_power();
            let (server_url, server_tok) = settings::read_server_config();
            let has_server = !server_url.trim().is_empty() && compute_mode != "local";

            // On battery with no remote server, defer heavy polish unless high-priority explicit click.
            if !has_server && !ac_power && job.priority < 10 {
                state.set_polish_status(PolishStatus {
                    meeting_id: Some(job.meeting_id),
                    state: "deferred".to_string(),
                    reason: Some("On battery — deferred until plugged in".to_string()),
                    queued_count,
                    ..Default::default()
                });
                continue;
            }

            let cancel = CancellationToken::new();
            *state.polish_cancel.lock() = Some(cancel.clone());

            let res = run_one_polish_job(&state, job.meeting_id, &server_url, &server_tok, has_server, cancel.clone()).await;
            let _ = state.polish_cancel.lock().take();

            match res {
                Ok(()) => {
                    // Sweep expired audio right after polish completes if retention == "after_polish".
                    let retention = settings::read_archive_retention();
                    let polished = state.db.completed_polish_ids();
                    let _ = audio_archive::sweep_expired(&state.data_dir, &retention, &polished);
                }
                Err(_err) if cancel.is_cancelled() => {
                    tracing::info!(meeting_id = %job.meeting_id, "polish job preempted cleanly");
                    let _ = state.db.update_polish_job_state(job.meeting_id, "queued", None);
                    state.set_polish_status(PolishStatus {
                        meeting_id: Some(job.meeting_id),
                        state: "preempted".to_string(),
                        reason: Some("Paused for active meeting".to_string()),
                        queued_count: state.db.queued_polish_count(),
                        ..Default::default()
                    });
                }
                Err(err) if err.to_string().contains("live_session_active") || err.to_string().contains("HTTP 409") => {
                    tracing::info!(meeting_id = %job.meeting_id, "polish deferred (server live session active)");
                    let _ = state.db.update_polish_job_state(job.meeting_id, "queued", None);
                    state.set_polish_status(PolishStatus {
                        meeting_id: Some(job.meeting_id),
                        state: "preempted".to_string(),
                        reason: Some("Paused while live meeting runs on server".to_string()),
                        queued_count: state.db.queued_polish_count(),
                        ..Default::default()
                    });
                }
                Err(err) => {
                    tracing::warn!(?err, meeting_id = %job.meeting_id, "polish job failed");
                    let _ = state
                        .db
                        .update_polish_job_state(job.meeting_id, "error", Some(&err.to_string()));
                    state.set_polish_status(PolishStatus {
                        meeting_id: Some(job.meeting_id),
                        state: "error".to_string(),
                        detail: Some(err.to_string()),
                        queued_count: state.db.queued_polish_count(),
                        ..Default::default()
                    });
                }
            }
        }
    });
}

async fn run_one_polish_job(
    state: &Arc<AppState>,
    meeting_id: Uuid,
    server_url: &str,
    server_tok: &str,
    has_server: bool,
    cancel: CancellationToken,
) -> Result<()> {
    let audio_path = audio_archive::meeting_audio_path(&state.data_dir, meeting_id);
    if !audio_path.exists() {
        let _ = state
            .db
            .update_polish_job_state(meeting_id, "completed", Some("No local audio archive"));
        state.set_polish_status(PolishStatus {
            meeting_id: Some(meeting_id),
            state: "completed".to_string(),
            detail: Some("Skipped audio polish (no archive)".to_string()),
            queued_count: state.db.queued_polish_count(),
            ..Default::default()
        });
        return Ok(());
    }
    if !has_server {
        let _ = state
            .db
            .update_polish_job_state(meeting_id, "deferred", Some("Server unavailable"));
        state.set_polish_status(PolishStatus {
            meeting_id: Some(meeting_id),
            state: "deferred".to_string(),
            reason: Some("Waiting for server connection".to_string()),
            queued_count: state.db.queued_polish_count(),
            ..Default::default()
        });
        return Ok(());
    }

    state.db.update_polish_job_state(meeting_id, "running", None)?;
    state.set_polish_status(PolishStatus {
        meeting_id: Some(meeting_id),
        state: "running".to_string(),
        engine: Some("server".to_string()),
        progress_pct: Some(15),
        queued_count: state.db.queued_polish_count(),
        ..Default::default()
    });

    let meeting = state.db.load_meeting(meeting_id)?;
    let slides = state.db.get_slides(meeting_id).unwrap_or_default();
    let mut glossary = settings::read_keywords();
    for sl in &slides {
        for t in &sl.terms {
            if !glossary.iter().any(|g| g.eq_ignore_ascii_case(t)) {
                glossary.push(t.clone());
            }
        }
    }
    glossary.truncate(40);

    let existing_segments: Vec<PolishExistingSegment> = meeting
        .segments
        .iter()
        .filter(|s| s.is_final)
        .map(|s| {
            let start_ms = s
                .offset_ms
                .unwrap_or_else(|| (s.started_at - meeting.started_at).num_milliseconds().max(0));
            PolishExistingSegment {
                id: s.id.to_string(),
                start_ms,
                end_ms: start_ms + 3000,
                text: s.dutch.clone(),
                speaker: s.speaker.clone(),
                user_edited: s.user_edited,
                manual_speaker_lock: s.manual_speaker_lock,
            }
        })
        .collect();

    let meta = PolishMetadata {
        attendee_names: meeting.attendees.clone(),
        glossary_terms: glossary,
        allowed_languages: settings::read_allowed_languages(),
        target_language: settings::read_target_language(),
        re_transcribe: true,
        existing_segments,
    };

    let url_c = server_url.to_string();
    let tok_c = server_tok.to_string();
    let mid_s = meeting_id.to_string();

    let resp = tokio::select! {
        _ = cancel.cancelled() => {
            let _ = private_server::cancel_polish(&url_c, &tok_c, &mid_s).await;
            return Err(anyhow::anyhow!("cancelled"));
        }
        r = private_server::polish_meeting(&url_c, &tok_c, &mid_s, &audio_path, &meta) => {
            r.context("server polish failed")?
        }
    };

    // Map polished segments preserving matched_existing_id so human edits/locks match 1:1.
    let mut alias_to_uuid: std::collections::HashMap<String, Uuid> = std::collections::HashMap::new();
    let mut polished_segs: Vec<Segment> = Vec::with_capacity(resp.segments.len());
    for (idx, ps) in resp.segments.iter().enumerate() {
        let seg_id = ps
            .matched_existing_id
            .as_deref()
            .or(ps.id.as_deref())
            .and_then(|s| Uuid::parse_str(s).ok())
            .unwrap_or_else(Uuid::new_v4);
        alias_to_uuid.insert(format!("S{}", idx + 1), seg_id);
        let started_at = meeting.started_at + chrono::Duration::milliseconds(ps.start_ms.max(0));
        polished_segs.push(Segment {
            id: seg_id,
            started_at,
            dutch: ps.text.clone(),
            english: ps.english.clone(),
            speaker: ps.speaker.clone(),
            speaker_id: None,
            speaker_profile_id: ps.speaker_profile_id.clone(),
            speaker_cluster_id: ps.speaker_cluster_id.clone(),
            speaker_color: ps.speaker_color.clone(),
            speaker_confidence: ps.speaker_confidence,
            channel: Some(ps.channel.clone()),
            language: ps.language.clone(),
            is_self: ps.is_self,
            stable_text: None,
            bookmarked: false,
            user_edited: false,
            manual_speaker_lock: false,
            offset_ms: Some(ps.start_ms),
            revision: Some("polished".to_string()),
            raw_dutch: Some(ps.text.clone()),
            raw_english: ps.english.clone(),
            words: Vec::new(),
            avg_logprob: None,
            confidence_source: None,
            ai_corrections: Vec::new(),
            is_final: true,
        });
    }

    let beats: Vec<MeetingBeat> = resp
        .beats
        .iter()
        .enumerate()
        .map(|(i, b)| MeetingBeat {
            id: format!("{meeting_id}:beat:{i}"),
            meeting_id,
            title: b.title.clone(),
            summary: b.summary.clone(),
            start_ms: b.start_ms,
            cited_segment_ids: b
                .cited_aliases
                .iter()
                .filter_map(|a| alias_to_uuid.get(a).copied())
                .collect(),
        })
        .collect();

    let clusters: Vec<crate::state::UnknownSpeakerCluster> = resp
        .clusters
        .iter()
        .take(3)
        .map(|c| {
            let sample_segment_ids: Vec<Uuid> = c
                .sample_aliases
                .iter()
                .filter_map(|a| alias_to_uuid.get(a).copied())
                .collect();
            let sample_text = sample_segment_ids
                .first()
                .and_then(|sid| polished_segs.iter().find(|s| s.id == *sid))
                .map(|s| s.dutch.clone())
                .unwrap_or_default();
            crate::state::UnknownSpeakerCluster {
                cluster_id: c.cluster_id.clone(),
                suggested_name: c.suggested_name.clone(),
                segment_count: c.segment_count,
                total_ms: c.total_ms,
                sample_segment_ids,
                sample_text,
                speaker_confidence: c.speaker_confidence,
            }
        })
        .collect();

    let rev = StoredPolishRevision {
        meeting_id,
        engine: resp.engine.clone(),
        diarize_engine: resp.diarize_engine.clone(),
        segments: polished_segs,
        clusters: clusters.clone(),
        beats: beats.clone(),
        created_at: Utc::now(),
    };
    state.db.save_polish_revision(&rev)?;

    // Automatically apply non-destructively (preserving `user_edited` & `manual_speaker_lock`!).
    let updated = state.db.apply_polish_revision(meeting_id, true, true)?;
    if !beats.is_empty() {
        let _ = state.db.save_beats(meeting_id, &beats);
    }
    state.emit_main(
        "meeting:polish_applied",
        serde_json::json!({
            "meeting_id": meeting_id,
            "clusters": clusters,
            "beats": beats,
        }),
    );
    state.emit_main("meeting:update", updated);
    state.set_polish_status(PolishStatus {
        meeting_id: Some(meeting_id),
        state: "completed".to_string(),
        engine: Some(format!("{} + {}", resp.engine, resp.diarize_engine)),
        progress_pct: Some(100),
        queued_count: state.db.queued_polish_count(),
        ..Default::default()
    });
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn route_resolution_respects_mode_and_memory_tiers() {
        assert_eq!(resolve_active_route("server", false, 2000, true, false), "server");
        assert_eq!(resolve_active_route("local", true, 9000, true, true), "local-metal");
        assert_eq!(resolve_active_route("local", false, 2500, true, true), "local-deferred-ram");
        assert_eq!(resolve_active_route("local", false, 8192, true, false), "local-offline-draft");
        assert_eq!(resolve_active_route("auto", false, 8192, true, true), "server");
        assert_eq!(resolve_active_route("auto", true, 9000, true, true), "hybrid-server-live+m5-ac");
        assert_eq!(resolve_active_route("auto", false, 6000, false, false), "local-offline-draft");
    }
}
