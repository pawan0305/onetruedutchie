//! Tauri IPC commands & tray/hotkey helpers for Dutchie Flow (`v2.2.0`).

use std::sync::Arc;

use serde_json::json;
use tauri::State;

use crate::dictation;
use crate::macos_window;
use crate::settings::{self, DictationSettingsPatch, SettingsView};
use crate::state::{AppState, DictationRecord, DictationStatePayload};

pub fn toggle_dictation_from_tray(state: &Arc<AppState>) {
    let st = Arc::clone(state);
    tauri::async_runtime::spawn(async move {
        let _ = dictation::toggle_dictation(st, None, "hotkey").await;
    });
}

#[tauri::command]
pub async fn set_dictation_settings(
    enabled: Option<bool>,
    mode: Option<String>,
    trigger: Option<String>,
    auto_paste: Option<bool>,
    instant_cpu: Option<bool>,
    sound_enabled: Option<bool>,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || {
        settings::set_dictation_settings(DictationSettingsPatch {
            enabled,
            mode,
            trigger,
            auto_paste,
            instant_cpu,
            sound_enabled,
        })
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn get_dictation_state(
    state: State<'_, Arc<AppState>>,
) -> Result<DictationStatePayload, String> {
    Ok(state.current_dictation_state())
}

#[tauri::command]
pub async fn get_accessibility_status() -> Result<serde_json::Value, String> {
    Ok(json!({ "trusted": macos_window::is_accessibility_trusted() }))
}

#[tauri::command]
pub async fn request_accessibility_access() -> Result<serde_json::Value, String> {
    let trusted = tokio::task::spawn_blocking(macos_window::request_accessibility_prompt)
        .await
        .map_err(|e| e.to_string())?;
    Ok(json!({ "trusted": trusted }))
}

#[tauri::command]
pub async fn open_accessibility_settings() -> Result<(), String> {
    macos_window::open_accessibility_settings();
    Ok(())
}

#[tauri::command]
pub async fn toggle_dictation(
    mode: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<serde_json::Value, String> {
    let phase = dictation::toggle_dictation(state.inner().clone(), mode, "hotkey").await?;
    Ok(json!({ "phase": phase }))
}

#[tauri::command]
pub async fn stop_dictation(state: State<'_, Arc<AppState>>) -> Result<(), String> {
    dictation::request_stop(state.inner());
    Ok(())
}

#[tauri::command]
pub async fn cancel_dictation(state: State<'_, Arc<AppState>>) -> Result<(), String> {
    dictation::request_cancel(state.inner());
    Ok(())
}

#[tauri::command]
pub async fn list_dictations(
    limit: Option<usize>,
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<DictationRecord>, String> {
    let db = Arc::clone(&state.db);
    let cap = limit.unwrap_or(50);
    tokio::task::spawn_blocking(move || db.list_dictations(cap))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn copy_dictation(
    id: String,
    state: State<'_, Arc<AppState>>,
) -> Result<String, String> {
    let db = Arc::clone(&state.db);
    let rec = tokio::task::spawn_blocking(move || db.get_dictation(&id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?
        .ok_or_else(|| "Dictation not found".to_string())?;
    let txt = rec.text.clone();
    tokio::task::spawn_blocking(move || dictation::copy_only_to_clipboard(&txt))
        .await
        .map_err(|e| e.to_string())??;
    Ok(rec.text)
}

#[tauri::command]
pub async fn delete_dictation(
    id: String,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || db.delete_dictation(&id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn clear_dictations(state: State<'_, Arc<AppState>>) -> Result<(), String> {
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || db.clear_dictations())
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}
