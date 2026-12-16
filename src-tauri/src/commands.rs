use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use base64::Engine as _;
use chrono::{DateTime, Utc};
use parking_lot::RwLock;
use serde::Serialize;
use serde_json::json;
use tauri::{AppHandle, Manager, State};
use tokio::sync::{mpsc, Notify};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::anthropic::ChatStreamEvent;
use crate::audio;
use crate::deepgram::{self, DeepgramConfig, DeepgramEvent};
use crate::llm::{self, LlmClient};
use crate::macos_window;
use crate::private_server::{
    self, AssignSpeakerPayload, PrivateServerConfig, ReidentifySegmentUpdate, ServerEvent,
    ServerHealth, SpeakerProfile, SttModelsResponse,
};
use crate::settings::{self, SettingsView};
use crate::state::{AppState, ChatMessage, LiveSessionControl, Meeting, MeetingHandle, Segment};
use crate::storage::{self, MeetingSearchHit, MeetingSummaryRow};
use crate::tray;

#[derive(Serialize)]
pub struct AskHandle {
    pub stream_id: Uuid,
}

#[derive(Debug, Clone, Serialize)]
pub struct AutoTitleResult {
    pub id: Uuid,
    pub title: String,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct SummaryResult {
    pub summary: String,
    pub updated_at: DateTime<Utc>,
    pub template: String,
}

#[derive(Serialize)]
pub struct AssignSpeakerResult {
    pub profile_id: Option<String>,
    pub name: String,
    pub color: String,
    pub is_self: bool,
    pub learned_samples: u32,
    pub updated_count: usize,
}

#[derive(Serialize)]
pub struct SttModelSwitchResult {
    pub ok: bool,
    pub preset: String,
    pub model: String,
    pub gpu_state: String,
    pub reloaded: bool,
    pub settings: SettingsView,
}

// ------- settings & server config -------

#[tauri::command]
pub async fn get_settings() -> Result<SettingsView, String> {
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_api_keys(
    deepgram: Option<String>,
    anthropic: Option<String>,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || {
        settings::write_keys(deepgram.as_deref(), anthropic.as_deref())
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_server_config(
    stt_provider: Option<String>,
    llm_provider: Option<String>,
    server_url: Option<String>,
    server_token: Option<String>,
    audio_mode: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<SettingsView, String> {
    let audio_mode_for_ws = audio_mode.clone();
    tokio::task::spawn_blocking(move || {
        settings::set_server_config(
            stt_provider.as_deref(),
            llm_provider.as_deref(),
            server_url.as_deref(),
            server_token.as_deref(),
            audio_mode.as_deref(),
        )
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    if let Some(mode) = audio_mode_for_ws {
        if let Some(h) = state.current() {
            if let Some(tx) = &h.control_tx {
                let _ = tx.send(LiveSessionControl::UpdateConfig {
                    translate: None,
                    target_language: None,
                    source_language: None,
                    audio_mode: Some(mode),
                    keywords: None,
                    stt_model: None,
                    allowed_languages: None,
                });
            }
        }
    }

    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_copilot_settings(
    auto_title: bool,
    auto_summarize: bool,
    allowed_languages: Vec<String>,
    silence_alert_mins: u32,
    call_detect_enabled: bool,
    state: State<'_, Arc<AppState>>,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || {
        settings::set_copilot_settings(
            auto_title,
            auto_summarize,
            allowed_languages,
            silence_alert_mins,
            call_detect_enabled,
        )
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let resolved_langs = settings::read_allowed_languages();
    if let Some(h) = state.current() {
        if let Some(tx) = &h.control_tx {
            let _ = tx.send(LiveSessionControl::UpdateConfig {
                translate: None,
                target_language: None,
                source_language: None,
                audio_mode: None,
                keywords: None,
                stt_model: None,
                allowed_languages: Some(resolved_langs),
            });
        }
    }
    if !call_detect_enabled {
        state.clear_call_detected();
        tray::sync_tray(&state.app_handle);
    }

    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn dismiss_call_alert(state: State<'_, Arc<AppState>>) -> Result<(), String> {
    state.dismiss_call_alert();
    tray::sync_tray(&state.app_handle);
    Ok(())
}

#[tauri::command]
pub async fn check_server_health(
    server_url: Option<String>,
    server_token: Option<String>,
) -> Result<ServerHealth, String> {
    let (saved_url, saved_token) = settings::read_server_config();
    let url = server_url
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(saved_url);
    let tok = server_token
        .filter(|s| !s.trim().is_empty())
        .unwrap_or(saved_token);
    if url.trim().is_empty() {
        return Err("Server URL is empty".into());
    }
    private_server::check_health(&url, &tok)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn list_server_stt_models() -> Result<SttModelsResponse, String> {
    let (url, tok) = settings::require_server().map_err(|e| e.to_string())?;
    private_server::list_stt_models(&url, &tok)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_stt_model(
    preset: String,
    state: State<'_, Arc<AppState>>,
) -> Result<SttModelSwitchResult, String> {
    let preset_trimmed = preset.trim().to_string();
    if preset_trimmed.is_empty() {
        return Err("STT preset cannot be empty".into());
    }

    let (url, tok) = settings::read_server_config();
    let switch_resp = if !url.trim().is_empty() {
        private_server::set_stt_model(&url, &tok, &preset_trimmed)
            .await
            .map_err(|e| e.to_string())?
    } else {
        private_server::SttModelSwitchResponse {
            ok: true,
            preset: preset_trimmed.clone(),
            model: preset_trimmed.clone(),
            gpu_state: "offline".to_string(),
            reloaded: false,
        }
    };

    let saved_preset = if switch_resp.preset.is_empty() {
        preset_trimmed.clone()
    } else {
        switch_resp.preset.clone()
    };
    let saved_preset_for_disk = saved_preset.clone();
    tokio::task::spawn_blocking(move || settings::set_stt_model(&saved_preset_for_disk))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;

    if let Some(h) = state.current() {
        if let Some(tx) = &h.control_tx {
            let _ = tx.send(LiveSessionControl::UpdateConfig {
                translate: None,
                target_language: None,
                source_language: None,
                audio_mode: None,
                keywords: None,
                stt_model: Some(saved_preset.clone()),
                allowed_languages: None,
            });
        }
    }

    let model_name = if switch_resp.model.is_empty() {
        saved_preset.clone()
    } else {
        switch_resp.model.clone()
    };
    state.emit_both(
        "server:model",
        json!({ "preset": saved_preset, "model": model_name }),
    );

    let view = settings::settings_view().map_err(|e| e.to_string())?;
    Ok(SttModelSwitchResult {
        ok: switch_resp.ok,
        preset: saved_preset,
        model: model_name,
        gpu_state: switch_resp.gpu_state,
        reloaded: switch_resp.reloaded,
        settings: view,
    })
}

#[tauri::command]
pub async fn unload_server_gpu() -> Result<ServerHealth, String> {
    let (url, tok) = settings::require_server().map_err(|e| e.to_string())?;
    private_server::unload_gpu(&url, &tok)
        .await
        .map_err(|e| e.to_string())?;
    private_server::check_health(&url, &tok)
        .await
        .map_err(|e| e.to_string())
}

pub async fn unload_server_gpu_from_tray(state: Arc<AppState>) {
    let (url, tok) = match settings::require_server() {
        Ok(v) => v,
        Err(err) => {
            state.emit_main("error", json!({ "message": err.to_string() }));
            return;
        }
    };
    match private_server::unload_gpu(&url, &tok).await {
        Ok(()) => {
            state.emit_live("server:status", json!({ "state": "sleeping" }));
        }
        Err(err) => {
            state.emit_main(
                "error",
                json!({ "message": format!("Free GPU failed: {err}") }),
            );
        }
    }
}

#[tauri::command]
pub async fn set_translate_enabled(
    enabled: bool,
    state: State<'_, Arc<AppState>>,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || settings::set_translate_enabled(enabled))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    if let Some(h) = state.current() {
        if let Some(tx) = &h.control_tx {
            let _ = tx.send(LiveSessionControl::UpdateConfig {
                translate: Some(enabled),
                target_language: None,
                source_language: None,
                audio_mode: None,
                keywords: None,
                stt_model: None,
                allowed_languages: None,
            });
        }
    }
    settings::settings_view().map_err(|e| e.to_string())
}

pub async fn set_overlay_mode_internal(
    mode: String,
    state: &Arc<AppState>,
    app: &AppHandle,
) -> Result<SettingsView, String> {
    let mode_for_disk = mode.clone();
    tokio::task::spawn_blocking(move || settings::set_overlay_mode(&mode_for_disk))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;

    if let Some(win) = app.get_webview_window("overlay") {
        if mode == "off" {
            macos_window::hide_overlay(&win);
        } else {
            let locked = settings::read_overlay_locked();
            macos_window::show_overlay_non_activating(app, &win, locked);
        }
    }

    state.emit_both("overlay:mode", json!({ "mode": mode }));
    tray::sync_tray(app);

    let view = settings::settings_view().map_err(|e| e.to_string())?;
    if mode != "off" {
        emit_overlay_hydrate(state, &view);
    }
    Ok(view)
}

#[tauri::command]
pub async fn set_overlay_mode(
    mode: String,
    state: State<'_, Arc<AppState>>,
    app: AppHandle,
) -> Result<SettingsView, String> {
    set_overlay_mode_internal(mode, state.inner(), &app).await
}

fn emit_overlay_hydrate(state: &Arc<AppState>, view: &SettingsView) {
    let (segments, running, paused) = if let Some(handle) = state.current() {
        let m = handle.meeting.read();
        let finals: Vec<Segment> = m
            .segments
            .iter()
            .rev()
            .filter(|s| s.is_final)
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .collect();
        (finals, true, handle.paused.load(Ordering::Relaxed))
    } else {
        (Vec::new(), false, false)
    };

    state.emit_overlay(
        "overlay:hydrate",
        json!({
            "segments": segments,
            "running": running,
            "paused": paused,
            "mode": view.overlay_mode,
            "target_language": view.target_language,
            "is_private": view.is_fully_private,
        }),
    );
}

#[tauri::command]
pub async fn set_vocab(
    words: Vec<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || settings::set_keywords(words))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    if let Some(h) = state.current() {
        if let Some(tx) = &h.control_tx {
            let _ = tx.send(LiveSessionControl::UpdateConfig {
                translate: None,
                target_language: None,
                source_language: None,
                audio_mode: None,
                keywords: Some(settings::read_keywords()),
                stt_model: None,
                allowed_languages: None,
            });
        }
    }
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_llm_provider(provider: String) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || settings::set_llm_provider(&provider))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_openai_config(
    api_key: Option<String>,
    base_url: Option<String>,
    model: Option<String>,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || {
        settings::set_openai_config(api_key.as_deref(), base_url.as_deref(), model.as_deref())
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_source_language(
    code: String,
    state: State<'_, Arc<AppState>>,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || settings::set_source_language(&code))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    if let Some(h) = state.current() {
        if let Some(tx) = &h.control_tx {
            let _ = tx.send(LiveSessionControl::UpdateConfig {
                translate: None,
                target_language: None,
                source_language: Some(settings::read_source_language()),
                audio_mode: None,
                keywords: None,
                stt_model: None,
                allowed_languages: None,
            });
        }
    }
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_target_language(
    language: String,
    state: State<'_, Arc<AppState>>,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || settings::set_target_language(&language))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let resolved = settings::read_target_language();
    if let Some(h) = state.current() {
        if let Some(tx) = &h.control_tx {
            let _ = tx.send(LiveSessionControl::UpdateConfig {
                translate: None,
                target_language: Some(resolved.clone()),
                source_language: None,
                audio_mode: None,
                keywords: None,
                stt_model: None,
                allowed_languages: None,
            });
        }
    }
    state.emit_overlay(
        "overlay:target_language",
        json!({ "target_language": resolved }),
    );
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn save_overlay_geometry(
    _x: Option<f64>,
    _y: Option<f64>,
    _w: Option<f64>,
    _h: Option<f64>,
    app: AppHandle,
) -> Result<(), String> {
    tokio::task::spawn_blocking(move || macos_window::capture_and_save_overlay_geometry(&app))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn resize_overlay(width: f64, height: f64, app: AppHandle) -> Result<(), String> {
    macos_window::resize_overlay_window(&app, width, height)
}

#[tauri::command]
pub async fn reset_overlay_position(app: AppHandle) -> Result<(), String> {
    tokio::task::spawn_blocking(move || macos_window::reset_overlay_position(&app))
        .await
        .map_err(|e| e.to_string())?
}

#[tauri::command]
pub async fn set_overlay_font_size(
    size: u32,
    state: State<'_, Arc<AppState>>,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || settings::set_overlay_font_size(size))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let view = settings::settings_view().map_err(|e| e.to_string())?;
    state.emit_both(
        "overlay:settings",
        json!({ "font_size": view.overlay_font_size, "locked": view.overlay_locked }),
    );
    Ok(view)
}

#[tauri::command]
pub async fn set_overlay_locked(
    locked: bool,
    state: State<'_, Arc<AppState>>,
    app: AppHandle,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || settings::set_overlay_locked(locked))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    if let Some(win) = app.get_webview_window("overlay") {
        macos_window::set_overlay_locked_native(&win, locked);
    }
    let view = settings::settings_view().map_err(|e| e.to_string())?;
    state.emit_both(
        "overlay:settings",
        json!({ "font_size": view.overlay_font_size, "locked": view.overlay_locked }),
    );
    Ok(view)
}

// ------- persistent speaker voiceprints -------

#[tauri::command]
pub async fn list_speakers() -> Result<Vec<SpeakerProfile>, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    private_server::list_speakers(&url, &token)
        .await
        .map_err(|e| e.to_string())
}

/// Record a short mic clip using the signed audio sidecar and enroll it on the
/// private GPU server as a persistent voiceprint (e.g. "Enroll My Voice").
#[tauri::command]
pub async fn enroll_voice_sample(
    name: String,
    is_self: bool,
    seconds: Option<f32>,
    target_profile_id: Option<String>,
    app: AppHandle,
    state: State<'_, Arc<AppState>>,
) -> Result<SpeakerProfile, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    let _enroll_guard = state.inner().begin_mic_enroll();
    let pcm = audio::capture_mic_sample(&app, seconds.unwrap_or(5.0))
        .await
        .map_err(|e| e.to_string())?;
    drop(_enroll_guard);
    let audio_b64 = base64::engine::general_purpose::STANDARD.encode(&pcm);
    private_server::enroll_speaker(
        &url,
        &token,
        &name,
        &audio_b64,
        is_self,
        None,
        target_profile_id,
    )
    .await
    .map_err(|e| e.to_string())
}

fn same_visual_speaker_group(a: &Segment, b: &Segment) -> bool {
    if a.channel != b.channel {
        return false;
    }
    match (&a.speaker_cluster_id, &b.speaker_cluster_id) {
        (Some(ca), Some(cb)) => ca == cb,
        _ => a.speaker == b.speaker && a.is_self == b.is_self,
    }
}

/// Resolve which segment IDs should be updated for a speaker reassignment / mid-turn split.
/// Supported scopes:
/// - `"single"`: only `segment_id`
/// - `"from_here"`: from `segment_id` through the end of its contiguous same-speaker turn block
/// - `"from_here_all"`: `segment_id` and all subsequent segments sharing its cluster
/// - `"cluster"`: all segments in the meeting sharing its cluster
fn collect_speaker_assign_ids(
    segments: &[Segment],
    segment_id: Uuid,
    scope: &str,
) -> Option<(Option<String>, String, HashSet<Uuid>)> {
    let idx = segments.iter().rposition(|s| s.id == segment_id)?;
    let target = &segments[idx];
    let cid = target.speaker_cluster_id.clone();
    let color = target
        .speaker_color
        .clone()
        .unwrap_or_else(|| "#58b8ff".into());

    let ids: HashSet<Uuid> = match scope {
        "cluster" => {
            if let Some(c) = &cid {
                segments
                    .iter()
                    .filter(|s| s.speaker_cluster_id.as_deref() == Some(c.as_str()))
                    .map(|s| s.id)
                    .collect()
            } else {
                HashSet::from([segment_id])
            }
        }
        "from_here_all" => {
            if let Some(c) = &cid {
                segments[idx..]
                    .iter()
                    .filter(|s| s.speaker_cluster_id.as_deref() == Some(c.as_str()))
                    .map(|s| s.id)
                    .collect()
            } else {
                HashSet::from([segment_id])
            }
        }
        "from_here" => {
            let mut set = HashSet::new();
            for s in &segments[idx..] {
                if !s.is_final {
                    continue;
                }
                if s.id == segment_id || same_visual_speaker_group(target, s) {
                    set.insert(s.id);
                } else {
                    break;
                }
            }
            if set.is_empty() {
                set.insert(segment_id);
            }
            set
        }
        _ => HashSet::from([segment_id]),
    };

    Some((cid, color, ids))
}

/// Assign / rename / split a speaker on a live or historical meeting, supporting
/// single-line, split-from-here, from-here-all, or whole-cluster scopes, and
/// teaching the persistent voiceprint database on the private GPU server.
#[tauri::command]
pub async fn assign_segment_speaker(
    meeting_id: Option<Uuid>,
    segment_id: Uuid,
    target_profile_id: Option<String>,
    new_name: Option<String>,
    is_self: Option<bool>,
    apply_to_cluster: bool,
    remember: bool,
    scope: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<AssignSpeakerResult, String> {
    let resolved_scope = match scope.as_deref().map(str::trim) {
        Some("single") => "single",
        Some("from_here") => "from_here",
        Some("from_here_all") => "from_here_all",
        Some("cluster") => "cluster",
        _ => {
            if apply_to_cluster {
                "cluster"
            } else {
                "single"
            }
        }
    };
    let is_whole_cluster = resolved_scope == "cluster";

    let is_live = state
        .current()
        .map(|h| meeting_id.map(|id| id == h.meeting.read().id).unwrap_or(true))
        .unwrap_or(false);

    let (resolved_meeting_id, cluster_id, target_color, affected_ids, mut historical_meeting) =
        if is_live {
            let handle = state.current().ok_or_else(|| "no live meeting".to_string())?;
            let m = handle.meeting.read();
            let (cid, color, ids) = collect_speaker_assign_ids(&m.segments, segment_id, resolved_scope)
                .ok_or_else(|| "segment not found".to_string())?;
            (m.id, cid, color, ids, None)
        } else {
            let Some(mid) = meeting_id else {
                return Err("no meeting selected".into());
            };
            let dir = state.meetings_dir();
            let m = tokio::task::spawn_blocking(move || storage::load_meeting(&dir, mid))
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            let (cid, color, ids) = collect_speaker_assign_ids(&m.segments, segment_id, resolved_scope)
                .ok_or_else(|| "segment not found".to_string())?;
            (m.id, cid, color, ids, Some(m))
        };

    // Teach the private GPU server if configured.
    let (server_url, server_token) = settings::read_server_config();
    let (profile_id, final_name, final_color, final_self, learned_samples, server_cluster_id) =
        if !server_url.trim().is_empty() {
            let payload = AssignSpeakerPayload {
                session_id: Some(resolved_meeting_id.to_string()),
                segment_ids: affected_ids.iter().map(|id| id.to_string()).collect(),
                cluster_id: if is_whole_cluster {
                    cluster_id.clone()
                } else {
                    None
                },
                target_profile_id: target_profile_id.clone(),
                new_name: new_name.clone(),
                is_self,
                color: None,
                remember,
            };
            let resp = private_server::assign_speaker(&server_url, &server_token, &payload)
                .await
                .map_err(|e| e.to_string())?;
            (
                resp.speaker.id,
                resp.speaker.name,
                resp.speaker.color,
                resp.speaker.is_self,
                resp.learned_samples,
                resp.cluster_id,
            )
        } else {
            let fallback_name = new_name
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "Speaker".into());
            (
                target_profile_id.clone(),
                fallback_name,
                target_color,
                is_self.unwrap_or(false),
                0,
                None,
            )
        };

    // When splitting a subset out of an existing cluster, give the split segments their own
    // distinct cluster ID so future edits/reassignments on the split speaker never touch the old one!
    let new_cluster_id = if is_whole_cluster {
        server_cluster_id.or_else(|| cluster_id.clone())
    } else {
        server_cluster_id
            .or_else(|| profile_id.as_ref().map(|pid| format!("profile_{pid}")))
            .or_else(|| Some(format!("split_{}", Uuid::new_v4().simple())))
    };

    let mut updated_ids: Vec<Uuid> = Vec::with_capacity(affected_ids.len());
    let mut apply_updates = |m: &mut Meeting| {
        for seg in &mut m.segments {
            if affected_ids.contains(&seg.id) {
                seg.speaker = Some(final_name.clone());
                seg.speaker_profile_id = profile_id.clone();
                seg.speaker_cluster_id = new_cluster_id.clone();
                seg.speaker_color = Some(final_color.clone());
                seg.is_self = final_self;
                updated_ids.push(seg.id);
            }
        }
    };

    let emit_cluster_id = new_cluster_id.clone();

    if is_live {
        if let Some(handle) = state.current() {
            {
                let mut m = handle.meeting.write();
                apply_updates(&mut m);
            }
            handle.mark_dirty();
            state.emit_live(
                "segment:speaker_updated",
                json!({
                    "segment_ids": updated_ids,
                    "speaker": final_name,
                    "speaker_profile_id": profile_id,
                    "speaker_cluster_id": emit_cluster_id,
                    "speaker_color": final_color,
                    "speaker_confidence": Option::<f32>::None,
                    "is_self": final_self,
                }),
            );
        }
    } else if let Some(mut meeting) = historical_meeting.take() {
        apply_updates(&mut meeting);
        let dir = state.meetings_dir();
        let to_save = meeting.clone();
        tokio::task::spawn_blocking(move || storage::save_meeting(&dir, &to_save))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        state.emit_main(
            "segment:speaker_updated",
            json!({
                "segment_ids": updated_ids,
                "speaker": final_name,
                "speaker_profile_id": profile_id,
                "speaker_cluster_id": emit_cluster_id,
                "speaker_color": final_color,
                "speaker_confidence": Option::<f32>::None,
                "is_self": final_self,
            }),
        );
        state.emit_main("meeting:update", meeting);
    }

    Ok(AssignSpeakerResult {
        profile_id,
        name: final_name,
        color: final_color,
        is_self: final_self,
        learned_samples,
        updated_count: updated_ids.len(),
    })
}

#[tauri::command]
pub async fn update_speaker_profile(
    speaker_id: String,
    name: Option<String>,
    color: Option<String>,
    is_self: Option<bool>,
) -> Result<SpeakerProfile, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    private_server::update_speaker(&url, &token, &speaker_id, name, color, is_self)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn merge_speaker_profiles(
    source_id: String,
    target_id: String,
) -> Result<SpeakerProfile, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    private_server::merge_speakers(&url, &token, &source_id, &target_id)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_speaker_profile(speaker_id: String) -> Result<(), String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    private_server::delete_speaker(&url, &token, &speaker_id)
        .await
        .map_err(|e| e.to_string())
}

/// Apply retroactive server speaker re-identification updates and propagate speaker labels
/// to adjacent short utterances (without their own embedding) on the same channel within 7s.
fn apply_reidentify_updates(
    segments: &mut [Segment],
    updates: &HashMap<String, ReidentifySegmentUpdate>,
) -> usize {
    let n = segments.len();
    let mut directly_updated = vec![false; n];
    let mut updated_count = 0usize;

    for (idx, seg) in segments.iter_mut().enumerate() {
        let key = seg.id.to_string();
        if let Some(upd) = updates.get(&key) {
            seg.speaker = Some(upd.speaker.clone());
            seg.speaker_profile_id = upd.speaker_profile_id.clone();
            if let Some(cid) = &upd.speaker_cluster_id {
                seg.speaker_cluster_id = Some(cid.clone());
            }
            if let Some(col) = &upd.speaker_color {
                seg.speaker_color = Some(col.clone());
            }
            if let Some(conf) = upd.speaker_confidence {
                seg.speaker_confidence = Some(conf);
            }
            seg.is_self = upd.is_self;
            directly_updated[idx] = true;
            updated_count += 1;
        }
    }

    if updated_count == 0 {
        return 0;
    }

    // 7-second short-utterance inheritance on the same audio channel.
    const INHERIT_WINDOW_MS: i64 = 7_000;
    let mut inherited: Vec<(
        usize,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<String>,
        Option<f32>,
        bool,
    )> = Vec::new();

    for i in 0..n {
        if directly_updated[i] || !segments[i].is_final {
            continue;
        }
        let target_ts = segments[i].started_at;
        let target_ch = segments[i].channel.as_deref();

        let mut best: Option<(i64, usize)> = None;
        for j in 0..n {
            if !directly_updated[j] {
                continue;
            }
            if segments[j].channel.as_deref() != target_ch {
                continue;
            }
            let diff_ms = (target_ts - segments[j].started_at).num_milliseconds().abs();
            if diff_ms <= INHERIT_WINDOW_MS {
                match best {
                    None => best = Some((diff_ms, j)),
                    Some((best_ms, best_j)) => {
                        // Prefer strictly closer neighbor; on ties prefer preceding segment.
                        if diff_ms < best_ms || (diff_ms == best_ms && j < i && best_j > i) {
                            best = Some((diff_ms, j));
                        }
                    }
                }
            }
        }

        if let Some((_, donor_idx)) = best {
            let donor = &segments[donor_idx];
            inherited.push((
                i,
                donor.speaker.clone(),
                donor.speaker_profile_id.clone(),
                donor.speaker_cluster_id.clone(),
                donor.speaker_color.clone(),
                donor.speaker_confidence,
                donor.is_self,
            ));
        }
    }

    for (idx, speaker, profile_id, cluster_id, color, conf, is_self) in inherited {
        let seg = &mut segments[idx];
        seg.speaker = speaker;
        seg.speaker_profile_id = profile_id;
        seg.speaker_cluster_id = cluster_id;
        seg.speaker_color = color;
        seg.speaker_confidence = conf;
        seg.is_self = is_self;
        updated_count += 1;
    }

    updated_count
}

#[tauri::command]
pub async fn reidentify_meeting_speakers(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<Meeting, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    let audio_mode = settings::read_audio_mode();

    let live_handle = state.current().filter(|h| match id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let meeting_id = if let Some(h) = &live_handle {
        h.meeting.read().id
    } else if let Some(mid) = id {
        mid
    } else {
        return Err("no meeting selected".into());
    };

    let resp = private_server::reidentify_session(
        &url,
        &token,
        &meeting_id.to_string(),
        Some(&audio_mode),
    )
    .await
    .map_err(|e| e.to_string())?;

    // Re-check if live meeting is still active & matching.
    if let Some(h) = state.current().filter(|h| h.meeting.read().id == meeting_id) {
        let snap = {
            let mut m = h.meeting.write();
            apply_reidentify_updates(&mut m.segments, &resp.updates);
            m.clone()
        };
        h.mark_dirty();
        state.emit_main("meeting:update", snap.clone());
        return Ok(snap);
    }

    let dir = state.meetings_dir();
    let updates = resp.updates;
    let updated = tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = storage::load_meeting(&dir, meeting_id)?;
        apply_reidentify_updates(&mut m.segments, &updates);
        storage::save_meeting(&dir, &m)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    state.emit_main("meeting:update", updated.clone());
    Ok(updated)
}

/// Decide whether to enroll self from the dedicated `"mic"` channel or from an explicit
/// `is_self` cluster (essential for Room mode where every participant is recorded on `"mic"`).
fn select_self_enroll_target(segments: &[Segment]) -> (Option<&'static str>, Option<String>) {
    if segments
        .iter()
        .any(|s| s.is_final && s.is_self && s.speaker_cluster_id.as_deref() == Some("mic_self"))
    {
        return (Some("mic"), None);
    }
    let mut counts: Vec<(String, usize)> = Vec::new();
    for seg in segments.iter().filter(|s| s.is_final && s.is_self) {
        if let Some(cid) = seg
            .speaker_cluster_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(entry) = counts.iter_mut().find(|(id, _)| id == cid) {
                entry.1 += 1;
            } else {
                counts.push((cid.to_string(), 1));
            }
        }
    }
    if let Some((best_cid, _)) = counts.into_iter().max_by_key(|(_, c)| *c) {
        return (None, Some(best_cid));
    }
    (Some("mic"), None)
}

#[tauri::command]
pub async fn enroll_self_from_meeting(
    id: Option<Uuid>,
    name: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<SpeakerProfile, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    let meeting = load_meeting_for_export(id, &state).await?;

    let (channel, self_cluster_id) = select_self_enroll_target(&meeting.segments);

    let resolved_name = name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(Some("You"));

    let resp = private_server::enroll_from_session(
        &url,
        &token,
        &meeting.id.to_string(),
        channel,
        self_cluster_id.as_deref(),
        resolved_name,
        true,
    )
    .await
    .map_err(|e| e.to_string())?;

    Ok(resp.speaker)
}

#[tauri::command]
pub async fn toggle_segment_bookmark(
    meeting_id: Option<Uuid>,
    segment_id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<bool, String> {
    let live_handle = state.current().filter(|h| match meeting_id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    if let Some(handle) = live_handle {
        let (mid, updated_seg) = {
            let mut m = handle.meeting.write();
            let mid = m.id;
            let seg = m
                .segments
                .iter_mut()
                .rev()
                .find(|s| s.id == segment_id)
                .ok_or_else(|| "segment not found".to_string())?;
            seg.bookmarked = !seg.bookmarked;
            (mid, seg.clone())
        };
        handle.mark_dirty();
        let bookmarked = updated_seg.bookmarked;
        state.emit_main(
            "segment:updated",
            json!({ "meeting_id": mid, "segment": updated_seg }),
        );
        return Ok(bookmarked);
    }

    let Some(mid) = meeting_id else {
        return Err("no meeting selected".into());
    };
    let dir = state.meetings_dir();
    let updated_seg = tokio::task::spawn_blocking(move || -> anyhow::Result<Segment> {
        let mut m = storage::load_meeting(&dir, mid)?;
        let seg = m
            .segments
            .iter_mut()
            .find(|s| s.id == segment_id)
            .ok_or_else(|| anyhow::anyhow!("segment not found"))?;
        seg.bookmarked = !seg.bookmarked;
        let cloned = seg.clone();
        storage::save_meeting(&dir, &m)?;
        Ok(cloned)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let bookmarked = updated_seg.bookmarked;
    state.emit_main(
        "segment:updated",
        json!({ "meeting_id": mid, "segment": updated_seg }),
    );
    Ok(bookmarked)
}

#[tauri::command]
pub async fn edit_segment_text(
    meeting_id: Option<Uuid>,
    segment_id: Uuid,
    dutch: String,
    english: Option<String>,
    add_keyword: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<Segment, String> {
    let clean_dutch = dutch.trim().to_string();
    if clean_dutch.is_empty() {
        return Err("segment text cannot be empty".into());
    }
    let clean_english = english.map(|e| e.trim().to_string());

    let live_handle = state.current().filter(|h| match meeting_id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let (resolved_mid, updated_seg) = if let Some(handle) = live_handle {
        let res = {
            let mut m = handle.meeting.write();
            let mid = m.id;
            let seg = m
                .segments
                .iter_mut()
                .rev()
                .find(|s| s.id == segment_id)
                .ok_or_else(|| "segment not found".to_string())?;
            seg.dutch = clean_dutch;
            if let Some(en) = clean_english {
                seg.english = if en.is_empty() { None } else { Some(en) };
            }
            (mid, seg.clone())
        };
        handle.mark_dirty();
        res
    } else {
        let Some(mid) = meeting_id else {
            return Err("no meeting selected".into());
        };
        let dir = state.meetings_dir();
        let seg = tokio::task::spawn_blocking(move || -> anyhow::Result<Segment> {
            let mut m = storage::load_meeting(&dir, mid)?;
            let seg = m
                .segments
                .iter_mut()
                .find(|s| s.id == segment_id)
                .ok_or_else(|| anyhow::anyhow!("segment not found"))?;
            seg.dutch = clean_dutch;
            if let Some(en) = clean_english {
                seg.english = if en.is_empty() { None } else { Some(en) };
            }
            let cloned = seg.clone();
            storage::save_meeting(&dir, &m)?;
            Ok(cloned)
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
        (mid, seg)
    };

    if let Some(kw) = add_keyword
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    {
        let updated_keywords = tokio::task::spawn_blocking(move || settings::add_keyword(&kw))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        if let Some(h) = state.current() {
            if let Some(tx) = &h.control_tx {
                let _ = tx.send(LiveSessionControl::UpdateConfig {
                    translate: None,
                    target_language: None,
                    source_language: None,
                    audio_mode: None,
                    keywords: Some(updated_keywords),
                    stt_model: None,
                    allowed_languages: None,
                });
            }
        }
    }

    state.emit_main(
        "segment:updated",
        json!({ "meeting_id": resolved_mid, "segment": updated_seg }),
    );
    Ok(updated_seg)
}

// ------- meeting notes & tags -------

#[tauri::command]
pub async fn set_meeting_notes(
    id: Option<Uuid>,
    notes: String,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    if let Some(handle) = state.current() {
        let live_id = handle.meeting.read().id;
        if id.map(|i| i == live_id).unwrap_or(true) {
            handle.meeting.write().notes = notes;
            handle.mark_dirty();
            let snap = handle.meeting.read().clone();
            state.emit_main("meeting:update", snap);
            return Ok(());
        }
    }
    let Some(meeting_id) = id else {
        return Err("no meeting".into());
    };
    let dir = state.meetings_dir();
    let state_clone = state.inner().clone();
    tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = storage::load_meeting(&dir, meeting_id)?;
        m.notes = notes;
        storage::save_meeting(&dir, &m)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
    .map(|m| state_clone.emit_main("meeting:update", m))
}

#[tauri::command]
pub async fn set_meeting_tags(
    id: Option<Uuid>,
    tags: Vec<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    let tags: Vec<String> = tags
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if let Some(handle) = state.current() {
        let live_id = handle.meeting.read().id;
        if id.map(|i| i == live_id).unwrap_or(true) {
            handle.meeting.write().tags = tags;
            handle.mark_dirty();
            let snap = handle.meeting.read().clone();
            state.emit_main("meeting:update", snap);
            return Ok(());
        }
    }
    let Some(meeting_id) = id else {
        return Err("no meeting".into());
    };
    let dir = state.meetings_dir();
    let state_clone = state.inner().clone();
    tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = storage::load_meeting(&dir, meeting_id)?;
        m.tags = tags;
        storage::save_meeting(&dir, &m)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
    .map(|m| state_clone.emit_main("meeting:update", m))
}

// ------- meetings -------

pub async fn start_meeting_internal(
    title: Option<String>,
    state: Arc<AppState>,
) -> Result<Meeting, String> {
    if state.current().is_some() {
        return Err("a meeting is already running".into());
    }

    let stt_provider = settings::read_stt_provider();
    let llm_provider = settings::read_llm_provider();

    // Validate credentials for the selected backends only.
    if stt_provider == "server" {
        settings::require_server().map_err(|e| e.to_string())?;
    } else {
        settings::require_deepgram().map_err(|e| e.to_string())?;
    }
    let an_key = settings::require_llm_credentials().map_err(|e| e.to_string())?;

    let title = title.unwrap_or_else(default_title);
    let meeting = Meeting::new(title);
    let cancel = CancellationToken::new();
    let (ctrl_tx, ctrl_rx) = mpsc::unbounded_channel::<LiveSessionControl>();

    let handle = Arc::new(MeetingHandle {
        meeting: Arc::new(RwLock::new(meeting.clone())),
        cancel: cancel.clone(),
        paused: Arc::new(AtomicBool::new(false)),
        pause_epoch: Arc::new(AtomicU64::new(0)),
        dirty: Arc::new(AtomicBool::new(true)),
        finished: Arc::new(Notify::new()),
        is_finished: Arc::new(AtomicBool::new(false)),
        control_tx: if stt_provider == "server" {
            Some(ctrl_tx)
        } else {
            None
        },
    });
    state.set_current(handle.clone());
    tray::sync_tray(&state.app_handle);

    // Emit `meeting:started` BEFORE `server:status: waking` so Overlay resets cleanly first.
    state.emit_live("meeting:started", meeting.clone());

    if stt_provider == "server" {
        let stt_preset = settings::read_stt_model();
        state.emit_live(
            "server:status",
            json!({
                "state": "waking",
                "stt_preset": if stt_preset.is_empty() { None } else { Some(stt_preset) },
            }),
        );
    }

    let app_state = state.clone();
    tokio::spawn(async move {
        let res = if stt_provider == "server" {
            run_meeting_private_server(
                app_state.clone(),
                handle.clone(),
                ctrl_rx,
                an_key,
                llm_provider,
            )
            .await
        } else {
            let dg_key = settings::require_deepgram().unwrap_or_default();
            run_meeting_deepgram(app_state.clone(), handle.clone(), dg_key, an_key).await
        };

        if let Err(err) = res {
            tracing::error!(?err, "meeting loop failed");
            app_state.emit_main("error", json!({ "message": format!("meeting failed: {err}") }));
            app_state.emit_live(
                "server:status",
                json!({ "state": "error", "detail": format!("{err}") }),
            );
            handle.cancel.cancel();
            let final_meeting = handle.meeting.read().clone();
            app_state.emit_live("meeting:stopped", final_meeting);
            app_state.emit_main("audio:level", json!({ "mic": 0.0, "sys": 0.0 }));
            app_state.clear_current();
            handle.signal_finished();
            tray::sync_tray(&app_state.app_handle);
        }
    });

    Ok(meeting)
}

#[tauri::command]
pub async fn start_meeting(
    title: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<Meeting, String> {
    start_meeting_internal(title, state.inner().clone()).await
}

pub async fn stop_meeting_internal(state: Arc<AppState>) -> Result<Meeting, String> {
    let Some(handle) = state.current() else {
        return Err("no meeting in progress".into());
    };
    if let Some(tx) = &handle.control_tx {
        let _ = tx.send(LiveSessionControl::Flush);
        tokio::time::sleep(Duration::from_millis(200)).await;
    }
    let notified = handle.finished.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    handle.cancel.cancel();
    if !handle.is_finished.load(Ordering::Acquire) {
        let _ = tokio::time::timeout(Duration::from_secs(3), notified).await;
    }
    let m = handle.meeting.read().clone();
    Ok(m)
}

#[tauri::command]
pub async fn stop_meeting(state: State<'_, Arc<AppState>>) -> Result<Meeting, String> {
    stop_meeting_internal(state.inner().clone()).await
}

#[tauri::command]
pub async fn current_meeting(state: State<'_, Arc<AppState>>) -> Result<Option<Meeting>, String> {
    Ok(state.current().map(|h| h.meeting.read().clone()))
}

pub fn set_paused_internal(paused: bool, state: &Arc<AppState>) -> Result<bool, String> {
    let Some(handle) = state.current() else {
        return Err("no meeting in progress".into());
    };
    if paused {
        if let Some(tx) = &handle.control_tx {
            let _ = tx.send(LiveSessionControl::Flush);
        }
        state.emit_main("audio:level", json!({ "mic": 0.0, "sys": 0.0 }));
    }
    handle.paused.store(paused, Ordering::Relaxed);
    handle.pause_epoch.fetch_add(1, Ordering::AcqRel);
    state.emit_live("meeting:paused", json!({ "paused": paused }));
    tray::sync_tray(&state.app_handle);
    Ok(paused)
}

#[tauri::command]
pub async fn set_paused(paused: bool, state: State<'_, Arc<AppState>>) -> Result<bool, String> {
    set_paused_internal(paused, state.inner())
}

#[tauri::command]
pub async fn is_paused(state: State<'_, Arc<AppState>>) -> Result<bool, String> {
    Ok(state
        .current()
        .map(|h| h.paused.load(Ordering::Relaxed))
        .unwrap_or(false))
}

pub fn set_mic_muted_internal(muted: bool, state: &Arc<AppState>) -> bool {
    state.set_mic_muted(muted);
    tracing::info!(muted, "microphone mute updated");
    state.emit_main("meeting:mic_muted", json!({ "muted": muted }));
    tray::sync_tray(&state.app_handle);
    muted
}

#[tauri::command]
pub async fn set_mic_muted(muted: bool, state: State<'_, Arc<AppState>>) -> Result<bool, String> {
    Ok(set_mic_muted_internal(muted, state.inner()))
}

#[tauri::command]
pub async fn is_mic_muted(state: State<'_, Arc<AppState>>) -> Result<bool, String> {
    Ok(state.is_mic_muted())
}

#[tauri::command]
pub async fn set_meeting_title(
    title: String,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    let Some(handle) = state.current() else {
        return Err("no meeting in progress".into());
    };
    {
        let mut m = handle.meeting.write();
        m.title = title;
        m.title_edited = true;
    }
    handle.mark_dirty();
    let snapshot = handle.meeting.read().clone();
    state.emit_main("meeting:update", snapshot);
    Ok(())
}

#[tauri::command]
pub async fn list_meetings(
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<MeetingSummaryRow>, String> {
    let dir = state.meetings_dir();
    tokio::task::spawn_blocking(move || storage::list_meetings(&dir))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn search_meetings(
    query: String,
    speaker: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<MeetingSearchHit>, String> {
    let dir = state.meetings_dir();
    let live_snap = state.current().map(|h| h.meeting.read().clone());
    tokio::task::spawn_blocking(move || {
        storage::search_meetings(&dir, &query, speaker.as_deref(), live_snap.as_ref())
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn load_meeting(id: Uuid, state: State<'_, Arc<AppState>>) -> Result<Meeting, String> {
    let dir = state.meetings_dir();
    tokio::task::spawn_blocking(move || storage::load_meeting(&dir, id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_meeting(id: Uuid, state: State<'_, Arc<AppState>>) -> Result<(), String> {
    let dir = state.meetings_dir();
    tokio::task::spawn_blocking(move || storage::delete_meeting(&dir, id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn export_english_transcript(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<String, String> {
    let an_key = settings::require_llm_credentials().map_err(|e| e.to_string())?;
    let llm = LlmClient::from_settings(an_key, settings::read_target_language());
    let meeting = load_meeting_for_export(id, &state).await?;
    let transcript = meeting.source_text();
    if transcript.trim().is_empty() {
        return Ok(String::new());
    }
    const CHUNK_LINES: usize = 120;
    let mut parts: Vec<String> = Vec::new();
    for chunk in transcript.lines().collect::<Vec<_>>().chunks(CHUNK_LINES) {
        let chunk_text = chunk.join("\n");
        if chunk_text.trim().is_empty() {
            continue;
        }
        let (text, _usage) = llm
            .translate_full(&chunk_text)
            .await
            .map_err(|e| e.to_string())?;
        let text = text.trim_matches('\n').to_string();
        if !text.is_empty() {
            parts.push(text);
        }
    }
    Ok(parts.join("\n\n"))
}

// --- Transcript downloads -----------------------------------------------

async fn load_meeting_for_export(
    id: Option<Uuid>,
    state: &State<'_, Arc<AppState>>,
) -> Result<Meeting, String> {
    if let Some(handle) = state.current() {
        let live_id = handle.meeting.read().id;
        if id.map(|i| i == live_id).unwrap_or(true) {
            return Ok(handle.meeting.read().clone());
        }
    }
    let Some(meeting_id) = id else {
        return Err("no meeting".into());
    };
    let dir = state.meetings_dir();
    tokio::task::spawn_blocking(move || storage::load_meeting(&dir, meeting_id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

fn safe_filename(s: &str) -> String {
    s.chars()
        .map(|c| match c {
            '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' | '\n' | '\r' | '\t' => '_',
            c if c.is_control() => '_',
            c => c,
        })
        .collect::<String>()
        .trim()
        .trim_matches('.')
        .to_string()
}

fn write_to_downloads(
    title: &str,
    suffix: &str,
    content: &str,
) -> Result<std::path::PathBuf, String> {
    let home = std::env::var("HOME").map_err(|_| "HOME unset".to_string())?;
    let dir = std::path::PathBuf::from(home).join("Downloads");
    std::fs::create_dir_all(&dir).map_err(|e| format!("create downloads dir: {e}"))?;
    let stem = safe_filename(title);
    let stem = if stem.is_empty() {
        "meeting".to_string()
    } else {
        stem
    };
    let path = dir.join(format!("{stem}-{suffix}.txt"));
    std::fs::write(&path, content).map_err(|e| format!("write {path:?}: {e}"))?;
    Ok(path)
}

#[tauri::command]
pub async fn export_raw_transcript_file(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<String, String> {
    let meeting = load_meeting_for_export(id, &state).await?;
    let text = meeting.formatted_transcript();
    if text.trim().is_empty() {
        return Err("transcript is empty".into());
    }
    let title = meeting.title;
    let path = tokio::task::spawn_blocking(move || write_to_downloads(&title, "raw", &text))
        .await
        .map_err(|e| e.to_string())??;
    Ok(path.to_string_lossy().to_string())
}

#[tauri::command]
pub async fn export_meeting_json(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<String, String> {
    let meeting = load_meeting_for_export(id, &state).await?;
    let path = tokio::task::spawn_blocking(move || -> Result<std::path::PathBuf, String> {
        let bytes = serde_json::to_vec_pretty(&meeting).map_err(|e| e.to_string())?;
        let home = std::env::var("HOME").map_err(|_| "HOME unset".to_string())?;
        let downloads = std::path::PathBuf::from(home).join("Downloads");
        std::fs::create_dir_all(&downloads)
            .map_err(|e| format!("create downloads dir: {e}"))?;
        let stem = safe_filename(&meeting.title);
        let stem = if stem.is_empty() {
            "meeting".to_string()
        } else {
            stem
        };
        let path = downloads.join(format!("{stem}-meeting.json"));
        std::fs::write(&path, bytes).map_err(|e| format!("write {path:?}: {e}"))?;
        Ok(path)
    })
    .await
    .map_err(|e| e.to_string())??;
    Ok(path.to_string_lossy().to_string())
}

#[tauri::command]
pub async fn export_cleaned_translated_transcript_file(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<String, String> {
    let an_key = settings::require_llm_credentials().map_err(|e| e.to_string())?;
    let target = settings::read_target_language();
    let llm = LlmClient::from_settings(an_key, target.clone());

    let meeting = load_meeting_for_export(id, &state).await?;
    let formatted = meeting.formatted_transcript();
    if formatted.trim().is_empty() {
        return Err("transcript is empty".into());
    }

    let mut header_lines: Vec<&str> = Vec::new();
    let mut body_lines: Vec<&str> = Vec::new();
    let mut in_header = true;
    for line in formatted.lines() {
        if in_header && (line.starts_with('#') || line.trim().is_empty()) {
            header_lines.push(line);
        } else {
            in_header = false;
            body_lines.push(line);
        }
    }

    const CHUNK_LINES: usize = 80;
    let mut cleaned_parts: Vec<String> = Vec::new();
    for chunk in body_lines.chunks(CHUNK_LINES) {
        let chunk_text = chunk.join("\n");
        if chunk_text.trim().is_empty() {
            continue;
        }
        let (text, _usage) = llm
            .clean_and_translate(&chunk_text)
            .await
            .map_err(|e| e.to_string())?;
        let text = text.trim_matches('\n').to_string();
        if !text.is_empty() {
            cleaned_parts.push(text);
        }
    }

    if cleaned_parts.is_empty() {
        return Err("LLM returned an empty translation".into());
    }

    let header = header_lines.join("\n");
    let body = cleaned_parts.join("\n");
    let out = if header.trim().is_empty() {
        body
    } else {
        format!("{}\n{}\n", header.trim_end(), body)
    };

    let title = meeting.title;
    let suffix = format!("cleaned-{}", target.to_lowercase().replace(' ', "-"));
    let path = tokio::task::spawn_blocking(move || write_to_downloads(&title, &suffix, &out))
        .await
        .map_err(|e| e.to_string())??;
    Ok(path.to_string_lossy().to_string())
}

#[tauri::command]
pub async fn rename_meeting(
    id: Uuid,
    title: String,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    if let Some(handle) = state.current() {
        if handle.meeting.read().id == id {
            {
                let mut m = handle.meeting.write();
                m.title = title.clone();
                m.title_edited = true;
            }
            handle.mark_dirty();
            let snap = handle.meeting.read().clone();
            state.emit_main("meeting:update", snap);
            return Ok(());
        }
    }
    let dir = state.meetings_dir();
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let mut m = storage::load_meeting(&dir, id)?;
        m.title = title;
        m.title_edited = true;
        storage::save_meeting(&dir, &m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn merge_meetings(
    source: Uuid,
    target: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    if source == target {
        return Err("cannot merge a meeting into itself".into());
    }
    if let Some(handle) = state.current() {
        let live = handle.meeting.read().id;
        if live == source || live == target {
            return Err("stop the active meeting before merging".into());
        }
    }
    let dir = state.meetings_dir();
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let src = storage::load_meeting(&dir, source)?;
        let mut tgt = storage::load_meeting(&dir, target)?;

        if src.started_at < tgt.started_at {
            tgt.started_at = src.started_at;
        }
        tgt.ended_at = match (tgt.ended_at, src.ended_at) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        tgt.segments.extend(src.segments);
        tgt.segments.sort_by(|a, b| a.started_at.cmp(&b.started_at));
        tgt.chat.extend(src.chat);
        tgt.chat.sort_by(|a, b| a.at.cmp(&b.at));

        if !src.notes.trim().is_empty() {
            if tgt.notes.trim().is_empty() {
                tgt.notes = src.notes;
            } else {
                tgt.notes.push_str("\n\n---\n\n");
                tgt.notes.push_str(&src.notes);
            }
        }
        for t in src.tags {
            if !tgt.tags.iter().any(|x| x.eq_ignore_ascii_case(&t)) {
                tgt.tags.push(t);
            }
        }
        for (k, v) in src.speaker_names {
            tgt.speaker_names.entry(k).or_insert(v);
        }
        tgt.cost.deepgram_audio_secs += src.cost.deepgram_audio_secs;
        tgt.cost.anthropic_input_tokens += src.cost.anthropic_input_tokens;
        tgt.cost.anthropic_output_tokens += src.cost.anthropic_output_tokens;
        tgt.cost.anthropic_cache_read_tokens += src.cost.anthropic_cache_read_tokens;
        tgt.summary = None;
        tgt.summary_updated_at = None;

        storage::save_meeting(&dir, &tgt)?;
        storage::delete_meeting(&dir, source)?;
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

fn merge_tags(existing: &mut Vec<String>, generated: &[String]) {
    for tag in generated {
        let clean = tag.trim().to_ascii_lowercase();
        if !clean.is_empty() && !existing.iter().any(|t| t.eq_ignore_ascii_case(&clean)) {
            existing.push(clean);
        }
    }
}

async fn run_auto_title(
    state: Arc<AppState>,
    id: Option<Uuid>,
    force_overwrite: bool,
) -> Result<AutoTitleResult, String> {
    let an_key = settings::require_llm_credentials().map_err(|e| e.to_string())?;
    let llm = LlmClient::from_settings(an_key, settings::read_target_language());

    let live_handle = state.current().filter(|h| match id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let (target_id, transcript) = if let Some(handle) = live_handle {
        let m = handle.meeting.read();
        if !force_overwrite && m.title_edited {
            return Ok(AutoTitleResult {
                id: m.id,
                title: m.title.clone(),
                tags: m.tags.clone(),
            });
        }
        (m.id, m.source_text())
    } else {
        let Some(mid) = id else {
            return Err("no meeting selected".into());
        };
        let dir = state.meetings_dir();
        let m = tokio::task::spawn_blocking(move || storage::load_meeting(&dir, mid))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        if !force_overwrite && m.title_edited {
            return Ok(AutoTitleResult {
                id: m.id,
                title: m.title,
                tags: m.tags,
            });
        }
        (m.id, m.source_text())
    };

    if transcript.trim().is_empty() {
        return Err("transcript is empty".into());
    }

    let (gen_title, gen_tags) = llm
        .generate_title_and_tags(&transcript)
        .await
        .map_err(|e| e.to_string())?;

    // Re-check live state after async LLM call so a stop or manual edit during generation is respected.
    if let Some(handle) = state.current().filter(|h| h.meeting.read().id == target_id) {
        let (final_title, final_tags, snap) = {
            let mut m = handle.meeting.write();
            if force_overwrite || !m.title_edited {
                m.title = gen_title;
            }
            merge_tags(&mut m.tags, &gen_tags);
            (m.title.clone(), m.tags.clone(), m.clone())
        };
        handle.mark_dirty();
        state.emit_main("meeting:update", snap);
        return Ok(AutoTitleResult {
            id: target_id,
            title: final_title,
            tags: final_tags,
        });
    }

    let dir = state.meetings_dir();
    let updated = tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = storage::load_meeting(&dir, target_id)?;
        if force_overwrite || !m.title_edited {
            m.title = gen_title;
        }
        merge_tags(&mut m.tags, &gen_tags);
        storage::save_meeting(&dir, &m)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let result = AutoTitleResult {
        id: updated.id,
        title: updated.title.clone(),
        tags: updated.tags.clone(),
    };
    state.emit_main("meeting:update", updated);
    Ok(result)
}

#[tauri::command]
pub async fn auto_title_meeting(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<AutoTitleResult, String> {
    run_auto_title(state.inner().clone(), id, true).await
}

async fn run_summarize(
    state: Arc<AppState>,
    id: Option<Uuid>,
    template: Option<String>,
    skip_if_exists: bool,
) -> Result<SummaryResult, String> {
    let an_key = settings::require_llm_credentials().map_err(|e| e.to_string())?;
    let llm = LlmClient::from_settings(an_key, settings::read_target_language());
    let template_id = llm::normalize_summary_template(template.as_deref()).to_string();

    let live_handle = state.current().filter(|h| match id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let (target_id, transcript, bookmarks, notes) = if let Some(handle) = live_handle {
        let m = handle.meeting.read();
        if skip_if_exists {
            if let Some(existing) = &m.summary {
                return Ok(SummaryResult {
                    summary: existing.clone(),
                    updated_at: m.summary_updated_at.unwrap_or_else(Utc::now),
                    template: m
                        .summary_template
                        .clone()
                        .unwrap_or_else(|| template_id.clone()),
                });
            }
        }
        (m.id, m.source_text(), m.bookmarked_text(), m.notes.clone())
    } else {
        let Some(mid) = id else {
            return Err("no meeting".into());
        };
        let dir = state.meetings_dir();
        let m = tokio::task::spawn_blocking(move || storage::load_meeting(&dir, mid))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        if skip_if_exists {
            if let Some(existing) = m.summary {
                return Ok(SummaryResult {
                    summary: existing,
                    updated_at: m.summary_updated_at.unwrap_or_else(Utc::now),
                    template: m
                        .summary_template
                        .unwrap_or_else(|| template_id.clone()),
                });
            }
        }
        (m.id, m.source_text(), m.bookmarked_text(), m.notes.clone())
    };

    if transcript.trim().is_empty() {
        return Err("transcript is empty".into());
    }

    let (summary_text, usage) =
        summarize_chunked(&llm, &transcript, &template_id, &bookmarks, &notes)
            .await
            .map_err(|e| e.to_string())?;
    let now = Utc::now();

    if let Some(handle) = state.current().filter(|h| h.meeting.read().id == target_id) {
        let skipped = {
            let mut m = handle.meeting.write();
            if skip_if_exists && m.summary.is_some() {
                Some(SummaryResult {
                    summary: m.summary.clone().unwrap_or_default(),
                    updated_at: m.summary_updated_at.unwrap_or(now),
                    template: m
                        .summary_template
                        .clone()
                        .unwrap_or_else(|| template_id.clone()),
                })
            } else {
                m.summary = Some(summary_text.clone());
                m.summary_updated_at = Some(now);
                m.summary_template = Some(template_id.clone());
                m.cost.anthropic_input_tokens +=
                    usage.input_tokens + usage.cache_creation_input_tokens;
                m.cost.anthropic_output_tokens += usage.output_tokens;
                m.cost.anthropic_cache_read_tokens += usage.cache_read_input_tokens;
                None
            }
        };
        if let Some(existing) = skipped {
            return Ok(existing);
        }
        handle.mark_dirty();
        emit_cost(&state, &handle.meeting);
        state.emit_main(
            "summary:update",
            json!({
                "meeting_id": target_id,
                "summary": summary_text,
                "updated_at": now,
                "template": template_id,
            }),
        );
        return Ok(SummaryResult {
            summary: summary_text,
            updated_at: now,
            template: template_id,
        });
    }

    let dir = state.meetings_dir();
    let s_for_save = summary_text.clone();
    let t_for_save = template_id.clone();
    let save_outcome = tokio::task::spawn_blocking(
        move || -> anyhow::Result<(bool, Meeting)> {
            let mut m = storage::load_meeting(&dir, target_id)?;
            if skip_if_exists && m.summary.is_some() {
                return Ok((false, m));
            }
            m.summary = Some(s_for_save);
            m.summary_updated_at = Some(now);
            m.summary_template = Some(t_for_save);
            m.cost.anthropic_input_tokens += usage.input_tokens + usage.cache_creation_input_tokens;
            m.cost.anthropic_output_tokens += usage.output_tokens;
            m.cost.anthropic_cache_read_tokens += usage.cache_read_input_tokens;
            storage::save_meeting(&dir, &m)?;
            Ok((true, m))
        },
    )
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let (wrote, updated) = save_outcome;
    if !wrote {
        return Ok(SummaryResult {
            summary: updated.summary.unwrap_or_default(),
            updated_at: updated.summary_updated_at.unwrap_or(now),
            template: updated.summary_template.unwrap_or(template_id),
        });
    }

    state.emit_main(
        "summary:update",
        json!({
            "meeting_id": target_id,
            "summary": summary_text,
            "updated_at": now,
            "template": template_id,
        }),
    );
    state.emit_main("meeting:update", updated);

    Ok(SummaryResult {
        summary: summary_text,
        updated_at: now,
        template: template_id,
    })
}

#[tauri::command]
pub async fn summarize(
    id: Option<Uuid>,
    template: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<SummaryResult, String> {
    run_summarize(state.inner().clone(), id, template, false).await
}

#[tauri::command]
pub async fn regenerate_summary(
    id: Option<Uuid>,
    template: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    let app_state = state.inner().clone();
    tokio::spawn(async move {
        if let Err(err) = run_summarize(app_state.clone(), id, template, false).await {
            if err != "transcript is empty" {
                app_state.emit_main(
                    "error",
                    json!({ "message": format!("summary failed: {err}") }),
                );
            }
        }
    });
    Ok(())
}

#[tauri::command]
pub async fn update_summary_text(
    id: Option<Uuid>,
    summary: String,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    if let Some(handle) = state.current() {
        let live_id = handle.meeting.read().id;
        if id.map(|i| i == live_id).unwrap_or(true) {
            let (updated_at, template) = {
                let mut m = handle.meeting.write();
                m.summary = Some(summary.clone());
                let at = *m.summary_updated_at.get_or_insert_with(Utc::now);
                let tpl = m
                    .summary_template
                    .clone()
                    .unwrap_or_else(|| "executive".to_string());
                (at, tpl)
            };
            handle.mark_dirty();
            state.emit_main(
                "summary:update",
                json!({
                    "meeting_id": live_id,
                    "summary": summary,
                    "updated_at": updated_at,
                    "template": template,
                }),
            );
            return Ok(());
        }
    }
    let Some(meeting_id) = id else {
        return Err("no meeting".into());
    };
    let dir = state.meetings_dir();
    let updated = tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = storage::load_meeting(&dir, meeting_id)?;
        m.summary = Some(summary);
        if m.summary_updated_at.is_none() {
            m.summary_updated_at = Some(Utc::now());
        }
        storage::save_meeting(&dir, &m)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    if let Some(sum) = &updated.summary {
        state.emit_main(
            "summary:update",
            json!({
                "meeting_id": updated.id,
                "summary": sum,
                "updated_at": updated.summary_updated_at.unwrap_or_else(Utc::now),
                "template": updated.summary_template.clone().unwrap_or_else(|| "executive".to_string()),
            }),
        );
    }
    state.emit_main("meeting:update", updated);
    Ok(())
}

// ------- chat -------

#[tauri::command]
pub async fn ask_question(
    question: String,
    meeting_id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<AskHandle, String> {
    if question.trim().is_empty() {
        return Err("empty question".into());
    }
    let an_key = settings::require_llm_credentials().map_err(|e| e.to_string())?;

    let (meeting_arc, live_dirty): (Arc<RwLock<Meeting>>, Option<Arc<AtomicBool>>) =
        if let Some(id) = meeting_id {
            if let Some(handle) = state.current().filter(|h| h.meeting.read().id == id) {
                (handle.meeting.clone(), Some(handle.dirty.clone()))
            } else {
                let dir = state.meetings_dir();
                let m = tokio::task::spawn_blocking(move || storage::load_meeting(&dir, id))
                    .await
                    .map_err(|e| e.to_string())?
                    .map_err(|e| e.to_string())?;
                (Arc::new(RwLock::new(m)), None)
            }
        } else if let Some(handle) = state.current() {
            (handle.meeting.clone(), Some(handle.dirty.clone()))
        } else {
            return Err("no current meeting and no meeting_id given".into());
        };

    let stream_id = Uuid::new_v4();
    let app_state = state.inner().clone();
    let llm = LlmClient::from_settings(an_key, settings::read_target_language());

    let (raw_transcript, summary_opt, history): (String, Option<String>, Vec<(String, String)>) = {
        let m = meeting_arc.read();
        (
            m.source_text(),
            m.summary.clone(),
            m.chat
                .iter()
                .map(|c| (c.role.clone(), c.content.clone()))
                .collect(),
        )
    };
    // Keep local GPU chat within comfortable context (~22k chars ≈ 6k tokens) while preserving
    // any generated meeting summary + the most recent portion of the transcript.
    let transcript = if settings::read_llm_provider() == "server" && raw_transcript.len() > 22_000 {
        let tail_start = raw_transcript
            .char_indices()
            .rev()
            .nth(20_000)
            .map(|(i, _)| i)
            .unwrap_or(0);
        let tail = &raw_transcript[tail_start..];
        if let Some(sum) = summary_opt {
            format!("Earlier meeting summary:\n{sum}\n\nRecent transcript:\n{tail}")
        } else {
            format!("(Earlier portion truncated for local GPU context)\n{tail}")
        }
    } else {
        raw_transcript
    };

    {
        let mut m = meeting_arc.write();
        m.chat.push(ChatMessage {
            role: "user".into(),
            content: question.clone(),
            at: Utc::now(),
        });
    }
    if let Some(d) = &live_dirty {
        d.store(true, Ordering::Release);
    }
    app_state.emit_main(
        "chat:user",
        json!({ "stream_id": stream_id, "question": question }),
    );

    let q = question.clone();
    let meeting_for_save = meeting_arc.clone();
    let dir_for_save = state.meetings_dir();
    let app_for_task = app_state.clone();
    tokio::spawn(async move {
        let (tx, mut rx) = mpsc::channel::<ChatStreamEvent>(32);
        let llm_task =
            tokio::spawn(async move { llm.chat_stream(&transcript, &history, &q, tx).await });

        let mut full = String::new();
        let mut saw_error = false;
        while let Some(evt) = rx.recv().await {
            match evt {
                ChatStreamEvent::Delta(d) => {
                    full.push_str(&d);
                    app_for_task.emit_main(
                        "chat:delta",
                        json!({ "stream_id": stream_id, "delta": d }),
                    );
                }
                ChatStreamEvent::Done(text) => {
                    full = text;
                }
                ChatStreamEvent::Error(err) => {
                    saw_error = true;
                    app_for_task.emit_main(
                        "chat:error",
                        json!({ "stream_id": stream_id, "error": err }),
                    );
                }
            }
        }
        match llm_task.await {
            Ok(Err(err)) if !saw_error => {
                saw_error = true;
                app_for_task.emit_main(
                    "chat:error",
                    json!({ "stream_id": stream_id, "error": err.to_string() }),
                );
            }
            Err(join_err) if !saw_error => {
                saw_error = true;
                app_for_task.emit_main(
                    "chat:error",
                    json!({ "stream_id": stream_id, "error": join_err.to_string() }),
                );
            }
            _ => {}
        }

        if !full.is_empty() {
            {
                let mut m = meeting_for_save.write();
                m.chat.push(ChatMessage {
                    role: "assistant".into(),
                    content: full.clone(),
                    at: Utc::now(),
                });
            }
            if let Some(d) = &live_dirty {
                d.store(true, Ordering::Release);
            }
            let snap = meeting_for_save.read().clone();
            let _ = tokio::task::spawn_blocking(move || storage::save_meeting(&dir_for_save, &snap))
                .await;
            app_for_task.emit_main(
                "chat:done",
                json!({ "stream_id": stream_id, "answer": full }),
            );
        } else if !saw_error {
            app_for_task.emit_main(
                "chat:done",
                json!({ "stream_id": stream_id, "answer": "" }),
            );
        }
    });

    Ok(AskHandle { stream_id })
}

// ------- meeting orchestrator: Private GPU Server (stereo + STT + WeSpeaker + Local LLM) -------

async fn run_meeting_private_server(
    state: Arc<AppState>,
    handle: Arc<MeetingHandle>,
    mut ctrl_rx: mpsc::UnboundedReceiver<LiveSessionControl>,
    an_key: String,
    llm_provider: String,
) -> Result<()> {
    let cancel = handle.cancel.clone();
    let meeting = handle.meeting.clone();
    let dirty = handle.dirty.clone();
    let session_id = meeting.read().id.to_string();
    let (server_url, server_token) = settings::require_server()?;

    // 1. Stereo dual-channel audio capture (ch0 = Mic, ch1 = System Audio).
    let audio_rx = audio::start_capture(
        &state.app_handle,
        cancel.clone(),
        true,
        true,
        state.mic_muted_flag(),
    )
    .await?;

    // 2. Tight broadcast channel (~1.9s) so reconnects never restart the sidecar
    //    and network stalls never accumulate multi-second stale audio backlog.
    let (audio_bcast, _) = tokio::sync::broadcast::channel::<bytes::Bytes>(48);
    {
        let bcast = audio_bcast.clone();
        let fwd_cancel = cancel.clone();
        let paused = handle.paused.clone();
        tokio::spawn(async move {
            let mut rx = audio_rx;
            loop {
                tokio::select! {
                    _ = fwd_cancel.cancelled() => break,
                    chunk = rx.recv() => match chunk {
                        Some(bytes) => {
                            if !paused.load(Ordering::Relaxed) {
                                let _ = bcast.send(bytes);
                            }
                        }
                        None => break,
                    }
                }
            }
        });
    }

    let (ctrl_bcast, _) = tokio::sync::broadcast::channel::<LiveSessionControl>(32);
    {
        let bcast = ctrl_bcast.clone();
        let fwd_cancel = cancel.clone();
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    _ = fwd_cancel.cancelled() => break,
                    msg = ctrl_rx.recv() => match msg {
                        Some(c) => { let _ = bcast.send(c); }
                        None => break,
                    }
                }
            }
        });
    }

    // 3. Server WebSocket reconnect loop with drop-oldest ~0.8s audio queue & backoff reset.
    let (srv_tx, mut srv_rx) = mpsc::channel::<ServerEvent>(256);
    let server_does_translation = llm_provider == "server";
    {
        let bcast_audio = audio_bcast.clone();
        let bcast_ctrl = ctrl_bcast.clone();
        let cancel_ws = cancel.clone();
        let srv_tx_loop = srv_tx.clone();
        let session_id = session_id.clone();

        tokio::spawn(async move {
            let mut attempt: u32 = 0;
            loop {
                if cancel_ws.is_cancelled() {
                    break;
                }
                let cfg = PrivateServerConfig {
                    base_url: server_url.clone(),
                    token: server_token.clone(),
                    session_id: session_id.clone(),
                    channels: 2,
                    sample_rate: 16_000,
                    audio_mode: settings::read_audio_mode(),
                    source_language: settings::read_source_language(),
                    target_language: settings::read_target_language(),
                    translate: server_does_translation && settings::read_translate_enabled(),
                    keywords: settings::read_keywords(),
                    allowed_languages: settings::read_allowed_languages(),
                    stt_model: settings::read_stt_model(),
                };

                let mut a_rx = bcast_audio.subscribe();
                // 5.0s buffer (125 x 40ms frames): absorbs Wi-Fi/Tailscale jitter and cold-wake
                // bursts without dropping rapid speech, while capping worst-case lag at 5s.
                let (a_tx, a_mpsc_rx) = mpsc::channel::<bytes::Bytes>(125);
                let adapter_cancel = cancel_ws.clone();
                let audio_fwd = tokio::spawn(async move {
                    let mut dropped_frames: u64 = 0;
                    loop {
                        tokio::select! {
                            _ = adapter_cancel.cancelled() => break,
                            r = a_rx.recv() => match r {
                                Ok(b) => {
                                    match a_tx.try_send(b) {
                                        Ok(()) => {}
                                        Err(mpsc::error::TrySendError::Full(_)) => {
                                            dropped_frames += 1;
                                            if dropped_frames == 1 || dropped_frames % 25 == 0 {
                                                tracing::warn!(dropped_frames, "private server audio queue full; dropping frame");
                                            }
                                        }
                                        Err(mpsc::error::TrySendError::Closed(_)) => break,
                                    }
                                }
                                Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                                    tracing::warn!(skipped, "audio broadcast lagged behind private server sender");
                                    continue;
                                }
                                Err(_) => break,
                            }
                        }
                    }
                });

                let mut c_rx = bcast_ctrl.subscribe();
                let (c_tx, c_mpsc_rx) = mpsc::unbounded_channel::<LiveSessionControl>();
                let ctrl_cancel = cancel_ws.clone();
                let ctrl_fwd = tokio::spawn(async move {
                    loop {
                        tokio::select! {
                            _ = ctrl_cancel.cancelled() => break,
                            r = c_rx.recv() => match r {
                                Ok(mut msg) => {
                                    if !server_does_translation {
                                        if let LiveSessionControl::UpdateConfig { ref mut translate, .. } = msg {
                                            *translate = Some(false);
                                        }
                                    }
                                    if c_tx.send(msg).is_err() { break; }
                                }
                                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                                Err(_) => break,
                            }
                        }
                    }
                });

                let conn_started = Instant::now();
                let res = private_server::run_ws(
                    cfg,
                    a_mpsc_rx,
                    c_mpsc_rx,
                    srv_tx_loop.clone(),
                    cancel_ws.clone(),
                )
                .await;
                audio_fwd.abort();
                ctrl_fwd.abort();

                if cancel_ws.is_cancelled() {
                    break;
                }
                // Reset reconnect backoff if connection stayed healthy for >= 5s.
                if conn_started.elapsed() >= Duration::from_secs(5) {
                    attempt = 0;
                }
                tracing::warn!(?res, attempt, "private server ws ended, reconnecting");
                if let Err(err) = res {
                    let _ = srv_tx_loop.send(ServerEvent::Error(err.to_string())).await;
                }
                attempt = attempt.saturating_add(1);
                let delay_ms = (500u64).saturating_mul(1u64 << attempt.min(4)).min(15_000);
                let _ = srv_tx_loop
                    .send(ServerEvent::Status(deepgram::DgStatus::Reconnecting {
                        attempt,
                        retry_in_ms: delay_ms,
                    }))
                    .await;
                tokio::select! {
                    _ = cancel_ws.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_millis(delay_ms)) => {}
                }
            }
            let _ = srv_tx_loop
                .send(ServerEvent::Status(deepgram::DgStatus::Disconnected))
                .await;
        });
    }

    // Fallback external LLM translator (only used if user configured Private STT + Cloud LLM).
    let external_llm = if !server_does_translation {
        Some(Arc::new(LlmClient::from_settings(
            an_key,
            settings::read_target_language(),
        )))
    } else {
        None
    };

    let mut save_timer = tokio::time::interval(Duration::from_secs(15));
    save_timer.tick().await;
    let mut stt_ready_emitted = false;
    let mut last_speech_at = Instant::now();
    let mut silence_alert_sent = false;
    let mut was_paused = false;
    let mut last_pause_epoch = handle.pause_epoch.load(Ordering::Acquire);
    let mut auto_titled_live = false;

    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            evt = srv_rx.recv() => {
                let Some(evt) = evt else { break };
                let (saw_speech, added_final) = handle_server_event(
                    evt,
                    &state,
                    &meeting,
                    &dirty,
                    &external_llm,
                    &mut stt_ready_emitted,
                )
                .await;
                if saw_speech {
                    last_speech_at = Instant::now();
                    silence_alert_sent = false;
                }
                if added_final && !auto_titled_live {
                    maybe_trigger_live_auto_title(&state, &meeting, &mut auto_titled_live);
                }
            }
            _ = save_timer.tick() => {
                if dirty.swap(false, Ordering::AcqRel) {
                    let snap = meeting.read().clone();
                    let dir = state.meetings_dir();
                    tokio::task::spawn_blocking(move || {
                        if let Err(err) = storage::save_meeting(&dir, &snap) {
                            tracing::warn!(?err, "save failed");
                        }
                    });
                }
                check_silence_guard(
                    &state,
                    handle.paused.load(Ordering::Relaxed),
                    handle.pause_epoch.load(Ordering::Acquire),
                    &mut last_pause_epoch,
                    &mut last_speech_at,
                    &mut silence_alert_sent,
                    &mut was_paused,
                );
            }
        }
    }

    // Final save & deterministic completion signal.
    {
        let mut m = meeting.write();
        m.ended_at = Some(Utc::now());
    }
    let snap = meeting.read().clone();
    let dir = state.meetings_dir();
    let save_snap = snap.clone();
    let _ = tokio::task::spawn_blocking(move || storage::save_meeting(&dir, &save_snap)).await;
    state.emit_live("meeting:stopped", snap.clone());
    state.emit_main("audio:level", json!({ "mic": 0.0, "sys": 0.0 }));
    state.clear_current();
    handle.signal_finished();
    tray::sync_tray(&state.app_handle);
    spawn_post_stop_copilot(state.clone(), snap);
    Ok(())
}

async fn handle_server_event(
    evt: ServerEvent,
    state: &Arc<AppState>,
    meeting: &Arc<RwLock<Meeting>>,
    dirty: &Arc<AtomicBool>,
    external_llm: &Option<Arc<LlmClient>>,
    stt_ready_emitted: &mut bool,
) -> (bool, bool) {
    let mut saw_speech = false;
    let mut added_final = false;
    match evt {
        ServerEvent::Ready {
            stt_preset,
            stt_model,
            stt_loaded,
            llm_model,
            gpu,
            known_speakers,
        } => {
            if stt_loaded {
                *stt_ready_emitted = true;
            }
            state.emit_main(
                "server:ready",
                json!({
                    "stt_preset": stt_preset,
                    "stt_model": stt_model,
                    "stt_loaded": stt_loaded,
                    "llm_model": llm_model,
                    "gpu": gpu,
                    "known_speakers": known_speakers,
                }),
            );
            state.emit_live(
                "server:status",
                json!({
                    "state": if stt_loaded { "ready" } else { "waking" },
                    "stt_preset": if stt_preset.is_empty() { None } else { Some(&stt_preset) },
                    "stt_model": if stt_model.is_empty() { None } else { Some(&stt_model) },
                }),
            );
            if !stt_preset.is_empty() || !stt_model.is_empty() {
                state.emit_both(
                    "server:model",
                    json!({ "preset": stt_preset, "model": stt_model }),
                );
            }
        }
        ServerEvent::SttStatus {
            state: st,
            stt_preset,
            stt_model,
            detail,
        } => {
            if st == "ready" {
                *stt_ready_emitted = true;
            }
            state.emit_live(
                "server:status",
                json!({
                    "state": st,
                    "stt_preset": stt_preset,
                    "stt_model": stt_model,
                    "detail": detail,
                }),
            );
            if st == "ready" && (stt_preset.is_some() || stt_model.is_some()) {
                state.emit_both(
                    "server:model",
                    json!({
                        "preset": stt_preset.unwrap_or_default(),
                        "model": stt_model.unwrap_or_default(),
                    }),
                );
            }
        }
        ServerEvent::Status(s) => {
            let label = match s {
                deepgram::DgStatus::Connected => "connected",
                deepgram::DgStatus::Reconnecting { .. } => "reconnecting",
                deepgram::DgStatus::Disconnected => "disconnected",
            };
            let payload = match s {
                deepgram::DgStatus::Reconnecting {
                    attempt,
                    retry_in_ms,
                } => json!({ "status": label, "attempt": attempt, "retry_in_ms": retry_in_ms }),
                _ => json!({ "status": label }),
            };
            state.emit_main("dg:status", payload);
            match s {
                deepgram::DgStatus::Connected => {
                    state.emit_live("server:status", json!({ "state": "connected" }));
                }
                deepgram::DgStatus::Reconnecting { .. } => {
                    state.emit_live("server:status", json!({ "state": "reconnecting" }));
                }
                deepgram::DgStatus::Disconnected => {}
            }
        }
        ServerEvent::Interim {
            segment_id,
            channel,
            text,
            stable_text,
            language,
            speaker,
            speaker_color,
            is_self,
            stt_ms,
        } => {
            if !text.trim().is_empty() {
                saw_speech = true;
            }
            let id = Uuid::parse_str(&segment_id).unwrap_or_else(|_| Uuid::new_v4());
            let seg = Segment {
                id,
                started_at: Utc::now(),
                dutch: text,
                english: None,
                speaker,
                speaker_id: None,
                speaker_profile_id: None,
                speaker_cluster_id: None,
                speaker_color,
                speaker_confidence: None,
                channel: Some(channel),
                language,
                is_self,
                stable_text: if stable_text.is_empty() {
                    None
                } else {
                    Some(stable_text)
                },
                bookmarked: false,
                is_final: false,
            };
            state.emit_live("segment:pending", seg);
            // Dismiss cold-wake banner on first live interim without spamming TopBar at 3Hz.
            if !*stt_ready_emitted {
                *stt_ready_emitted = true;
                state.emit_live(
                    "server:status",
                    json!({ "state": "ready", "stt_ms": stt_ms }),
                );
            }
        }
        ServerEvent::Final {
            segment_id,
            channel,
            started_at,
            text,
            language,
            speaker,
            speaker_profile_id,
            speaker_cluster_id,
            speaker_color,
            speaker_confidence,
            is_self,
            needs_translation,
            stt_ms,
        } => {
            if text.trim().is_empty() {
                return (saw_speech, added_final);
            }
            saw_speech = true;
            added_final = true;
            let id = Uuid::parse_str(&segment_id).unwrap_or_else(|_| Uuid::new_v4());
            let ts = DateTime::parse_from_rfc3339(&started_at)
                .map(|d| d.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());

            let translate_on = settings::read_translate_enabled();
            let will_translate_externally = external_llm.is_some()
                && translate_on
                && !lang_matches_target(&language, &settings::read_target_language());

            let english = if !translate_on || (!needs_translation && !will_translate_externally) {
                Some(text.clone())
            } else {
                None
            };

            let done = Segment {
                id,
                started_at: ts,
                dutch: text,
                english,
                speaker,
                speaker_id: None,
                speaker_profile_id,
                speaker_cluster_id,
                speaker_color,
                speaker_confidence,
                channel: Some(channel),
                language,
                is_self,
                stable_text: None,
                bookmarked: false,
                is_final: true,
            };
            {
                let mut m = meeting.write();
                m.segments.push(done.clone());
            }
            dirty.store(true, Ordering::Release);
            state.emit_live("segment:upsert", done.clone());

            if stt_ms.is_some() || !*stt_ready_emitted {
                *stt_ready_emitted = true;
                state.emit_main(
                    "server:status",
                    json!({ "state": "ready", "stt_ms": stt_ms }),
                );
            }

            if will_translate_externally {
                if let Some(llm) = external_llm {
                    spawn_translate(
                        state.clone(),
                        meeting.clone(),
                        dirty.clone(),
                        llm.clone(),
                        done,
                    );
                }
            }
        }
        ServerEvent::Translated {
            segment_id,
            translation,
            error,
        } => {
            if let Ok(id) = Uuid::parse_str(&segment_id) {
                if let Some(en) = &translation {
                    let mut m = meeting.write();
                    // Translation almost always arrives for one of the newest segments -> O(1) reverse find.
                    if let Some(s) = m.segments.iter_mut().rev().find(|s| s.id == id) {
                        s.english = Some(en.clone());
                        dirty.store(true, Ordering::Release);
                    }
                }
                state.emit_live(
                    "segment:translated",
                    json!({
                        "id": id,
                        "english": translation,
                        "error": error,
                    }),
                );
            }
        }
        ServerEvent::SpeakerUpdated {
            speaker_cluster_id,
            speaker_profile_id,
            speaker,
            speaker_color,
            speaker_confidence,
            is_self,
            segment_ids,
        } => {
            let id_set: HashSet<Uuid> = segment_ids
                .iter()
                .filter_map(|s| Uuid::parse_str(s).ok())
                .collect();
            let mut updated_ids: Vec<Uuid> = Vec::new();
            {
                let mut m = meeting.write();
                for seg in &mut m.segments {
                    if seg.speaker_cluster_id.as_deref() == Some(speaker_cluster_id.as_str())
                        || id_set.contains(&seg.id)
                    {
                        seg.speaker = Some(speaker.clone());
                        seg.speaker_profile_id = speaker_profile_id.clone();
                        seg.speaker_cluster_id = Some(speaker_cluster_id.clone());
                        seg.speaker_color = Some(speaker_color.clone());
                        if let Some(conf) = speaker_confidence {
                            seg.speaker_confidence = Some(conf);
                        }
                        seg.is_self = is_self;
                        updated_ids.push(seg.id);
                    }
                }
            }
            if !updated_ids.is_empty() {
                dirty.store(true, Ordering::Release);
                // Emit lightweight delta instead of cloning and serializing the entire Meeting!
                state.emit_live(
                    "segment:speaker_updated",
                    json!({
                        "segment_ids": updated_ids,
                        "speaker": speaker,
                        "speaker_profile_id": speaker_profile_id,
                        "speaker_cluster_id": speaker_cluster_id,
                        "speaker_color": speaker_color,
                        "speaker_confidence": speaker_confidence,
                        "is_self": is_self,
                    }),
                );
            }
        }
        ServerEvent::Retract { segment_id } => {
            if let Ok(id) = Uuid::parse_str(&segment_id) {
                let removed = {
                    let mut m = meeting.write();
                    let before = m.segments.len();
                    m.segments.retain(|s| s.id != id);
                    m.segments.len() != before
                };
                if removed {
                    dirty.store(true, Ordering::Release);
                    state.emit_live("segment:retract", json!({ "id": id }));
                }
            }
        }
        ServerEvent::Error(msg) => {
            state.emit_main("error", json!({ "message": msg }));
            state.emit_live(
                "server:status",
                json!({ "state": "error", "detail": msg }),
            );
        }
        ServerEvent::Closed => {
            tracing::info!("private server session closed");
        }
    }
    (saw_speech, added_final)
}

// ------- meeting orchestrator: Deepgram cloud fallback -------

async fn run_meeting_deepgram(
    state: Arc<AppState>,
    handle: Arc<MeetingHandle>,
    dg_key: String,
    an_key: String,
) -> Result<()> {
    let cancel = handle.cancel.clone();
    let meeting = handle.meeting.clone();
    let dirty = handle.dirty.clone();

    let audio_rx = audio::start_capture(
        &state.app_handle,
        cancel.clone(),
        true,
        false,
        state.mic_muted_flag(),
    )
    .await?;

    let (audio_bcast, _) = tokio::sync::broadcast::channel::<bytes::Bytes>(48);
    {
        let bcast = audio_bcast.clone();
        let fwd_cancel = cancel.clone();
        let paused = handle.paused.clone();
        tokio::spawn(async move {
            let mut rx = audio_rx;
            loop {
                tokio::select! {
                    _ = fwd_cancel.cancelled() => break,
                    chunk = rx.recv() => match chunk {
                        Some(bytes) => {
                            if !paused.load(Ordering::Relaxed) {
                                let _ = bcast.send(bytes);
                            }
                        }
                        None => break,
                    }
                }
            }
        });
    }

    let (dg_tx, mut dg_rx) = mpsc::channel::<DeepgramEvent>(256);
    {
        let cfg_template = DeepgramConfig {
            api_key: dg_key,
            language: settings::read_source_language(),
            keyterms: settings::read_keywords(),
            ..Default::default()
        };
        let bcast = audio_bcast.clone();
        let cancel_dg = cancel.clone();
        let dg_tx_for_loop = dg_tx.clone();
        tokio::spawn(async move {
            let mut attempt: u32 = 0;
            loop {
                if cancel_dg.is_cancelled() {
                    break;
                }

                let mut bcast_rx = bcast.subscribe();
                let (audio_mpsc_tx, audio_mpsc_rx) = mpsc::channel::<bytes::Bytes>(20);
                let adapter_cancel = cancel_dg.clone();
                let fwd = tokio::spawn(async move {
                    loop {
                        tokio::select! {
                            _ = adapter_cancel.cancelled() => break,
                            r = bcast_rx.recv() => match r {
                                Ok(bytes) => {
                                    match audio_mpsc_tx.try_send(bytes) {
                                        Ok(()) => {}
                                        Err(mpsc::error::TrySendError::Full(_)) => {}
                                        Err(mpsc::error::TrySendError::Closed(_)) => break,
                                    }
                                }
                                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                                Err(_) => break,
                            }
                        }
                    }
                });

                let conn_started = Instant::now();
                let res = deepgram::run(
                    cfg_template.clone(),
                    audio_mpsc_rx,
                    dg_tx_for_loop.clone(),
                    cancel_dg.clone(),
                )
                .await;
                fwd.abort();

                if cancel_dg.is_cancelled() {
                    break;
                }
                if conn_started.elapsed() >= Duration::from_secs(5) {
                    attempt = 0;
                }
                tracing::warn!(?res, attempt, "deepgram session ended, retrying");

                attempt = attempt.saturating_add(1);
                let delay_ms: u64 = (500u64)
                    .saturating_mul(1u64 << attempt.min(5))
                    .min(30_000);
                let _ = dg_tx_for_loop
                    .send(DeepgramEvent::Status(deepgram::DgStatus::Reconnecting {
                        attempt,
                        retry_in_ms: delay_ms,
                    }))
                    .await;

                tokio::select! {
                    _ = cancel_dg.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_millis(delay_ms)) => {}
                }
            }
            let _ = dg_tx_for_loop
                .send(DeepgramEvent::Status(deepgram::DgStatus::Disconnected))
                .await;
        });
    }

    let llm = Arc::new(LlmClient::from_settings(
        an_key,
        settings::read_target_language(),
    ));
    let mut pending_id: Option<(Uuid, DateTime<Utc>, String)> = None;
    let mut save_timer = tokio::time::interval(Duration::from_secs(15));
    save_timer.tick().await;
    let mut last_speech_at = Instant::now();
    let mut silence_alert_sent = false;
    let mut was_paused = false;
    let mut last_pause_epoch = handle.pause_epoch.load(Ordering::Acquire);
    let mut auto_titled_live = false;

    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            evt = dg_rx.recv() => {
                let Some(evt) = evt else { break };
                let (saw_speech, added_final) =
                    handle_dg_event(evt, &mut pending_id, &state, &meeting, &dirty, &llm).await;
                if saw_speech {
                    last_speech_at = Instant::now();
                    silence_alert_sent = false;
                }
                if added_final && !auto_titled_live {
                    maybe_trigger_live_auto_title(&state, &meeting, &mut auto_titled_live);
                }
            }
            _ = save_timer.tick() => {
                if dirty.swap(false, Ordering::AcqRel) {
                    let snap = meeting.read().clone();
                    let dir = state.meetings_dir();
                    tokio::task::spawn_blocking(move || {
                        if let Err(err) = storage::save_meeting(&dir, &snap) {
                            tracing::warn!(?err, "save failed");
                        }
                    });
                }
                check_silence_guard(
                    &state,
                    handle.paused.load(Ordering::Relaxed),
                    handle.pause_epoch.load(Ordering::Acquire),
                    &mut last_pause_epoch,
                    &mut last_speech_at,
                    &mut silence_alert_sent,
                    &mut was_paused,
                );
            }
        }
    }

    {
        let mut m = meeting.write();
        m.ended_at = Some(Utc::now());
    }
    let snap = meeting.read().clone();
    let dir = state.meetings_dir();
    let save_snap = snap.clone();
    let _ = tokio::task::spawn_blocking(move || storage::save_meeting(&dir, &save_snap)).await;
    state.emit_live("meeting:stopped", snap.clone());
    state.emit_main("audio:level", json!({ "mic": 0.0, "sys": 0.0 }));
    state.clear_current();
    handle.signal_finished();
    tray::sync_tray(&state.app_handle);
    spawn_post_stop_copilot(state.clone(), snap);
    Ok(())
}

fn lang_matches_target(lang: &Option<String>, target: &str) -> bool {
    let Some(code) = lang.as_deref() else {
        return false;
    };
    let det = code.trim().to_ascii_lowercase();
    let det_base = det.split('-').next().unwrap_or(&det);
    let tgt = target.trim().to_ascii_lowercase();
    let tgt_code = match tgt.as_str() {
        "english" => "en",
        "dutch" | "flemish" => "nl",
        "german" => "de",
        "french" => "fr",
        "spanish" => "es",
        "italian" => "it",
        "portuguese" => "pt",
        "polish" => "pl",
        "russian" => "ru",
        "hindi" => "hi",
        "japanese" => "ja",
        "korean" => "ko",
        _ => tgt.get(..2).unwrap_or(""),
    };
    det_base == tgt_code
}

async fn handle_dg_event(
    evt: DeepgramEvent,
    pending: &mut Option<(Uuid, DateTime<Utc>, String)>,
    state: &Arc<AppState>,
    meeting: &Arc<RwLock<Meeting>>,
    dirty: &Arc<AtomicBool>,
    llm: &Arc<LlmClient>,
) -> (bool, bool) {
    let mut saw_speech = false;
    let mut added_final = false;
    match evt {
        DeepgramEvent::Stats { bytes_since_last } => {
            let seconds = bytes_since_last as f64 / 32_000.0;
            {
                let mut m = meeting.write();
                m.cost.deepgram_audio_secs += seconds;
            }
            if bytes_since_last > 0 {
                dirty.store(true, Ordering::Release);
            }
            emit_cost(state, meeting);
        }
        DeepgramEvent::Status(s) => {
            let label = match s {
                deepgram::DgStatus::Connected => "connected",
                deepgram::DgStatus::Reconnecting { .. } => "reconnecting",
                deepgram::DgStatus::Disconnected => "disconnected",
            };
            let payload = match s {
                deepgram::DgStatus::Reconnecting {
                    attempt,
                    retry_in_ms,
                } => json!({ "status": label, "attempt": attempt, "retry_in_ms": retry_in_ms }),
                _ => json!({ "status": label }),
            };
            state.emit_main("dg:status", payload);
        }
        DeepgramEvent::Interim { text, .. } => {
            if text.trim().is_empty() {
                return (saw_speech, added_final);
            }
            saw_speech = true;
            let (id, started_at, last_text) =
                pending.get_or_insert_with(|| (Uuid::new_v4(), Utc::now(), String::new()));
            *last_text = text.clone();
            let seg = Segment {
                id: *id,
                started_at: *started_at,
                dutch: text,
                english: None,
                speaker: None,
                speaker_id: None,
                speaker_profile_id: None,
                speaker_cluster_id: None,
                speaker_color: None,
                speaker_confidence: None,
                channel: Some("sys".to_string()),
                language: None,
                is_self: false,
                stable_text: None,
                bookmarked: false,
                is_final: false,
            };
            state.emit_live("segment:pending", seg);
        }
        DeepgramEvent::Final { text, language, .. } => {
            let trimmed = text.trim().to_string();
            let (id, started_at, _) = pending
                .take()
                .unwrap_or_else(|| (Uuid::new_v4(), Utc::now(), String::new()));
            if trimmed.is_empty() {
                return (saw_speech, added_final);
            }
            saw_speech = true;
            added_final = true;
            let translate_on = settings::read_translate_enabled();
            let target = settings::read_target_language();
            let skip_translate = !translate_on || lang_matches_target(&language, &target);

            let done = Segment {
                id,
                started_at,
                dutch: trimmed.clone(),
                english: if skip_translate { Some(trimmed) } else { None },
                speaker: None,
                speaker_id: None,
                speaker_profile_id: None,
                speaker_cluster_id: None,
                speaker_color: None,
                speaker_confidence: None,
                channel: Some("sys".to_string()),
                language,
                is_self: false,
                stable_text: None,
                bookmarked: false,
                is_final: true,
            };
            {
                let mut m = meeting.write();
                m.segments.push(done.clone());
            }
            dirty.store(true, Ordering::Release);
            state.emit_live("segment:upsert", done.clone());
            if !skip_translate {
                spawn_translate(
                    state.clone(),
                    meeting.clone(),
                    dirty.clone(),
                    llm.clone(),
                    done,
                );
            }
        }
        DeepgramEvent::UtteranceEnd => {
            if let Some((id, started_at, text)) = pending.take() {
                let trimmed = text.trim().to_string();
                if !trimmed.is_empty() {
                    saw_speech = true;
                    added_final = true;
                    let translate_on = settings::read_translate_enabled();
                    let done = Segment {
                        id,
                        started_at,
                        dutch: trimmed.clone(),
                        english: if translate_on { None } else { Some(trimmed) },
                        speaker: None,
                        speaker_id: None,
                        speaker_profile_id: None,
                        speaker_cluster_id: None,
                        speaker_color: None,
                        speaker_confidence: None,
                        channel: Some("sys".to_string()),
                        language: None,
                        is_self: false,
                        stable_text: None,
                        bookmarked: false,
                        is_final: true,
                    };
                    {
                        let mut m = meeting.write();
                        m.segments.push(done.clone());
                    }
                    dirty.store(true, Ordering::Release);
                    state.emit_live("segment:upsert", done.clone());
                    if translate_on {
                        spawn_translate(
                            state.clone(),
                            meeting.clone(),
                            dirty.clone(),
                            llm.clone(),
                            done,
                        );
                    }
                }
            }
        }
        DeepgramEvent::Error(msg) => {
            state.emit_main("error", json!({ "message": msg }));
        }
        DeepgramEvent::Closed => {
            tracing::info!("deepgram session closed");
        }
    }
    (saw_speech, added_final)
}

fn spawn_translate(
    state: Arc<AppState>,
    meeting: Arc<RwLock<Meeting>>,
    dirty: Arc<AtomicBool>,
    llm: Arc<LlmClient>,
    seg: Segment,
) {
    tokio::spawn(async move {
        match llm.translate(&seg.dutch).await {
            Ok((en, usage)) => {
                let en = en.trim().to_string();
                {
                    let mut m = meeting.write();
                    if let Some(s) = m.segments.iter_mut().rev().find(|s| s.id == seg.id) {
                        s.english = Some(en.clone());
                    }
                    m.cost.anthropic_input_tokens +=
                        usage.input_tokens + usage.cache_creation_input_tokens;
                    m.cost.anthropic_output_tokens += usage.output_tokens;
                    m.cost.anthropic_cache_read_tokens += usage.cache_read_input_tokens;
                }
                dirty.store(true, Ordering::Release);
                emit_cost(&state, &meeting);
                state.emit_live("segment:translated", json!({ "id": seg.id, "english": en }));
            }
            Err(err) => {
                tracing::warn!(?err, "translate failed");
                state.emit_live(
                    "segment:translated",
                    json!({
                        "id": seg.id,
                        "english": null,
                        "error": format!("{err}"),
                    }),
                );
            }
        }
    });
}

/// Summarize transcripts of any length cleanly: single pass when under the
/// context budget, or map-reduce hierarchical summary for long 1+ hour meetings.
async fn summarize_chunked(
    llm: &LlmClient,
    transcript: &str,
    template: &str,
    bookmarks: &str,
    notes: &str,
) -> Result<(String, crate::anthropic::Usage)> {
    const MAX_SINGLE_CHARS: usize = 18_000;
    if transcript.len() <= MAX_SINGLE_CHARS {
        return llm
            .summarize_with_template(transcript, template, bookmarks, notes)
            .await;
    }
    let mut chunks: Vec<String> = Vec::new();
    let mut cur = String::new();
    for line in transcript.lines() {
        if !cur.is_empty() && cur.len() + line.len() + 1 > 14_000 {
            chunks.push(std::mem::take(&mut cur));
        }
        cur.push_str(line);
        cur.push('\n');
    }
    if !cur.trim().is_empty() {
        chunks.push(cur);
    }

    let mut total_usage = crate::anthropic::Usage::default();
    let mut partials: Vec<String> = Vec::new();
    for (idx, chunk) in chunks.iter().enumerate() {
        let (part, u) = llm
            .summarize_with_template(chunk, "executive", "", "")
            .await?;
        total_usage.input_tokens += u.input_tokens + u.cache_creation_input_tokens;
        total_usage.output_tokens += u.output_tokens;
        total_usage.cache_read_input_tokens += u.cache_read_input_tokens;
        partials.push(format!("Part {}:\n{}", idx + 1, part.trim()));
    }
    let combined = partials.join("\n\n");
    let (final_sum, u) = llm
        .summarize_with_template(&combined, template, bookmarks, notes)
        .await?;
    total_usage.input_tokens += u.input_tokens + u.cache_creation_input_tokens;
    total_usage.output_tokens += u.output_tokens;
    total_usage.cache_read_input_tokens += u.cache_read_input_tokens;
    Ok((final_sum, total_usage))
}

fn check_silence_guard(
    state: &Arc<AppState>,
    paused: bool,
    pause_epoch: u64,
    last_pause_epoch: &mut u64,
    last_speech_at: &mut Instant,
    silence_alert_sent: &mut bool,
    was_paused: &mut bool,
) {
    if pause_epoch != *last_pause_epoch {
        *last_pause_epoch = pause_epoch;
        *last_speech_at = Instant::now();
        *silence_alert_sent = false;
        *was_paused = paused;
        return;
    }
    if paused {
        *last_speech_at = Instant::now();
        *was_paused = true;
        return;
    }
    if *was_paused {
        *last_speech_at = Instant::now();
        *was_paused = false;
        *silence_alert_sent = false;
        return;
    }
    let threshold_mins = settings::read_silence_alert_mins();
    if threshold_mins == 0 || *silence_alert_sent {
        return;
    }
    let silent_secs = last_speech_at.elapsed().as_secs();
    if silent_secs >= (threshold_mins as u64) * 60 {
        *silence_alert_sent = true;
        state.emit_main("meeting:silence_alert", json!({ "silent_secs": silent_secs }));
    }
}

fn maybe_trigger_live_auto_title(
    state: &Arc<AppState>,
    meeting: &Arc<RwLock<Meeting>>,
    auto_titled_live: &mut bool,
) {
    if *auto_titled_live || !settings::read_auto_title() {
        return;
    }
    let maybe_id = {
        let m = meeting.read();
        let final_count = m.segments.iter().filter(|s| s.is_final).count();
        if final_count >= 15 && !m.title_edited && is_default_title(&m.title) {
            Some(m.id)
        } else {
            None
        }
    };
    if let Some(mid) = maybe_id {
        *auto_titled_live = true;
        let st = state.clone();
        tokio::spawn(async move {
            if let Err(err) = run_auto_title(st, Some(mid), false).await {
                tracing::warn!(%err, "live auto-title failed");
            }
        });
    }
}

/// Non-blocking post-stop copilot pipeline: runs auto-title and optional auto-summarize
/// immediately after stopping while the local GPU is still warm.
fn spawn_post_stop_copilot(state: Arc<AppState>, snap: Meeting) {
    let final_count = snap.segments.iter().filter(|s| s.is_final).count();
    if final_count < 4 {
        return;
    }
    let want_title =
        settings::read_auto_title() && !snap.title_edited && is_default_title(&snap.title);
    let want_summary = settings::read_auto_summarize() && snap.summary.is_none();
    if !want_title && !want_summary {
        return;
    }
    if settings::require_llm_credentials().is_err() {
        return;
    }

    let meeting_id = snap.id;
    tokio::spawn(async move {
        if want_title {
            if let Err(err) = run_auto_title(state.clone(), Some(meeting_id), false).await {
                tracing::warn!(%err, "post-stop auto-title failed");
            }
        }
        if want_summary {
            if let Err(err) = run_summarize(state.clone(), Some(meeting_id), None, true).await {
                tracing::warn!(%err, "post-stop auto-summarize failed");
            }
        }
    });
}

fn emit_cost(state: &Arc<AppState>, meeting: &Arc<RwLock<Meeting>>) {
    let cost = meeting.read().cost.clone();
    state.emit_main("cost:update", cost);
}

fn default_title() -> String {
    Utc::now().format("Meeting · %Y-%m-%d %H:%M").to_string()
}

fn is_default_title(title: &str) -> bool {
    let t = title.trim();
    t.is_empty()
        || t.starts_with("Meeting · ")
        || t.starts_with("Meeting - ")
        || t == "Untitled Meeting"
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration as ChronoDuration;

    fn seg(ts: DateTime<Utc>, channel: &str, text: &str) -> Segment {
        Segment {
            id: Uuid::new_v4(),
            started_at: ts,
            dutch: text.into(),
            english: None,
            speaker: Some("Speaker 1".into()),
            speaker_id: None,
            speaker_profile_id: None,
            speaker_cluster_id: Some("c0".into()),
            speaker_color: Some("#888888".into()),
            speaker_confidence: None,
            channel: Some(channel.into()),
            language: Some("nl".into()),
            is_self: false,
            stable_text: None,
            bookmarked: false,
            is_final: true,
        }
    }

    #[test]
    fn reidentify_propagates_within_7s_on_same_channel_only() {
        let t0 = Utc::now();
        let s0 = seg(t0, "sys", "Long utterance by Klaas");
        let s1 = seg(t0 + ChronoDuration::seconds(5), "sys", "Ja klopt");
        let s2 = seg(t0 + ChronoDuration::seconds(5), "mic", "Okay");
        let s3 = seg(t0 + ChronoDuration::seconds(15), "sys", "Later short");

        let mut segs = vec![s0.clone(), s1, s2, s3];
        let mut updates = HashMap::new();
        updates.insert(
            s0.id.to_string(),
            ReidentifySegmentUpdate {
                speaker: "Klaas".into(),
                speaker_profile_id: Some("prof-1".into()),
                speaker_cluster_id: Some("c1".into()),
                speaker_color: Some("#22c55e".into()),
                speaker_confidence: Some(0.91),
                is_self: false,
            },
        );

        let updated = apply_reidentify_updates(&mut segs, &updates);
        assert_eq!(updated, 2);
        assert_eq!(segs[0].speaker.as_deref(), Some("Klaas"));
        // Within 7s on same "sys" channel -> inherits Klaas.
        assert_eq!(segs[1].speaker.as_deref(), Some("Klaas"));
        assert_eq!(segs[1].speaker_profile_id.as_deref(), Some("prof-1"));
        // Different channel "mic" -> does NOT inherit.
        assert_eq!(segs[2].speaker.as_deref(), Some("Speaker 1"));
        // > 7s away (15s) -> does NOT inherit.
        assert_eq!(segs[3].speaker.as_deref(), Some("Speaker 1"));
    }

    #[test]
    fn default_title_detection() {
        assert!(is_default_title(&default_title()));
        assert!(is_default_title("Meeting · 2026-12-16 14:00"));
        assert!(!is_default_title("Q4 Architecture Review"));
    }

    #[test]
    fn self_enroll_target_handles_call_room_and_fallback() {
        let t0 = Utc::now();

        // 1. Call mode with mic_self -> channel="mic", cluster_id=None
        let mut s_call = seg(t0, "mic", "Hello");
        s_call.is_self = true;
        s_call.speaker_cluster_id = Some("mic_self".into());
        assert_eq!(select_self_enroll_target(&[s_call]), (Some("mic"), None));

        // 2. Room mode where all participants are on "mic" and user is labeled is_self on c2
        let mut s_other = seg(t0, "mic", "Colleague talking");
        s_other.speaker_cluster_id = Some("c1".into());
        let mut s_room_self = seg(t0 + ChronoDuration::seconds(2), "mic", "Me talking");
        s_room_self.is_self = true;
        s_room_self.speaker_cluster_id = Some("c2".into());
        assert_eq!(
            select_self_enroll_target(&[s_other, s_room_self]),
            (None, Some("c2".into()))
        );

        // 3. Unlabeled fallback -> channel="mic", cluster_id=None
        let s_unlabeled = seg(t0, "mic", "Unlabeled");
        assert_eq!(select_self_enroll_target(&[s_unlabeled]), (Some("mic"), None));
    }
}
