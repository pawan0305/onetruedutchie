//! Modular Tauri command & orchestrator layer (refactored from v1.3's 3,698-line monolith).

pub mod agent;
pub mod ai;
pub mod meetings;
pub mod orchestrator;
pub mod settings;
pub mod speakers;

use std::sync::Arc;

use chrono::{DateTime, Utc};
use serde::Serialize;
use serde_json::json;
use uuid::Uuid;

use crate::settings::SettingsView;
use crate::state::{AppState, LiveSessionControl, Segment};

// Re-export internal helpers called by `lib.rs` and `tray.rs`.
pub use meetings::{
    flag_current_moment, set_mic_muted_internal, set_paused_internal, start_meeting_internal,
    stop_meeting_internal,
};
pub use settings::{set_overlay_mode_internal, unload_server_gpu_from_tray};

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

pub fn set_audio_only_internal(audio_only: bool, state: &Arc<AppState>) -> bool {
    state.set_audio_only(audio_only);
    if let Some(h) = state.current() {
        let ctrl_opt = h.sidecar_ctrl.read().clone();
        if let Some(ctrl) = ctrl_opt {
            tauri::async_runtime::spawn(async move {
                let _ = ctrl
                    .send_json(json!({ "cmd": "set_audio_only", "audio_only": audio_only }))
                    .await;
            });
        }
    }
    state.emit_main(
        "meeting:visual_state",
        json!({
            "capturing": !audio_only && !state.is_visual_ocr_paused(),
            "reason": if audio_only { "audio_only" } else { "active" }
        }),
    );
    crate::tray::sync_tray(&state.app_handle);
    audio_only
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn send_live_update(
    state: &Arc<AppState>,
    translate: Option<bool>,
    target_language: Option<String>,
    source_language: Option<String>,
    audio_mode: Option<String>,
    keywords: Option<Vec<String>>,
    stt_model: Option<String>,
    allowed_languages: Option<Vec<String>>,
    attendee_names: Option<Vec<String>>,
    glossary_terms: Option<Vec<String>>,
    auto_repair: Option<bool>,
    context_terms: Option<Vec<String>>,
    repair_denylist: Option<Vec<(String, String)>>,
) {
    if let Some(h) = state.current() {
        if let Some(tx) = &h.control_tx {
            let _ = tx.send(LiveSessionControl::UpdateConfig {
                translate,
                target_language,
                source_language,
                audio_mode,
                keywords,
                stt_model,
                allowed_languages,
                attendee_names,
                glossary_terms,
                auto_repair,
                context_terms,
                repair_denylist,
            });
        }
    }
}

pub(crate) fn emit_overlay_hydrate(state: &Arc<AppState>, view: &SettingsView) {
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
        (
            finals,
            true,
            handle.paused.load(std::sync::atomic::Ordering::Relaxed),
        )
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

pub(crate) fn default_title() -> String {
    Utc::now().format("Meeting · %Y-%m-%d %H:%M").to_string()
}

pub(crate) fn is_default_title(title: &str) -> bool {
    let t = title.trim();
    t.is_empty()
        || t.starts_with("Meeting · ")
        || t.starts_with("Meeting - ")
        || t == "Untitled Meeting"
}

pub(crate) fn merge_tags(existing: &mut Vec<String>, generated: &[String]) {
    for tag in generated {
        let clean = tag.trim().to_ascii_lowercase();
        if !clean.is_empty() && !existing.iter().any(|t| t.eq_ignore_ascii_case(&clean)) {
            existing.push(clean);
        }
    }
}

pub(crate) fn asset_url_for_path(path: &str) -> String {
    if path.trim().is_empty() {
        return String::new();
    }
    let encoded: String = path
        .bytes()
        .flat_map(|b| match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' => vec![b as char],
            _ => format!("%{b:02X}").chars().collect(),
        })
        .collect();
    if cfg!(target_os = "windows") || cfg!(target_os = "android") {
        format!("https://asset.localhost/{encoded}")
    } else {
        format!("asset://localhost/{encoded}")
    }
}

pub(crate) fn safe_filename(s: &str) -> String {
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

pub(crate) fn write_to_downloads_unique(
    title: &str,
    suffix: &str,
    ext: &str,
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
    let mut path = dir.join(format!("{stem}-{suffix}.{ext}"));
    let mut idx = 2usize;
    while path.exists() && idx < 1000 {
        path = dir.join(format!("{stem}-{suffix}-{idx}.{ext}"));
        idx += 1;
    }
    std::fs::write(&path, content).map_err(|e| format!("write {path:?}: {e}"))?;
    Ok(path)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asset_url_encodes_slashes_for_macos_wkwebview() {
        let u = asset_url_for_path("/Users/demo/Library/Application Support/app/media/m1/audio.m4a");
        if cfg!(target_os = "macos") {
            assert!(u.starts_with("asset://localhost/%2FUsers%2Fdemo%2F"));
            assert!(u.contains("Application%20Support"));
            assert!(u.ends_with("audio%2Em4a"));
        }
    }
}
