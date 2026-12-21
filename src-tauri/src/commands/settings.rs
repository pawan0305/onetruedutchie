use std::sync::Arc;

use serde_json::json;
use tauri::{AppHandle, Manager, State};

use crate::commands::{emit_overlay_hydrate, send_live_update, SttModelSwitchResult};
use crate::macos_window;
use crate::mcp::{self, McpClientConfig};
use crate::private_server::{self, ServerHealth, SttModelsResponse};
use crate::settings::{self, SettingsView, V2SettingsPatch};
use crate::state::AppState;
use crate::tray;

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
        send_live_update(
            state.inner(),
            None,
            None,
            None,
            Some(mode),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        );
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
    send_live_update(
        state.inner(),
        None,
        None,
        None,
        None,
        None,
        None,
        Some(resolved_langs),
        None,
        None,
        None,
        None,
        None,
    );
    if !call_detect_enabled {
        state.clear_call_detected();
        tray::sync_tray(&state.app_handle);
    }

    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn set_v2_settings(
    compute_mode: Option<String>,
    m5_ac_synthesis_enabled: Option<bool>,
    local_llm_path: Option<String>,
    local_llm_model_path: Option<String>,
    archive_retention: Option<String>,
    visual_ocr_enabled: Option<bool>,
    audio_only_default: Option<bool>,
    calendar_enabled: Option<bool>,
    silence_auto_stop_mins: Option<u32>,
    overlay_sharing_hidden: Option<bool>,
    state: State<'_, Arc<AppState>>,
    app: AppHandle,
) -> Result<SettingsView, String> {
    let sharing_opt = overlay_sharing_hidden;
    let visual_opt = visual_ocr_enabled;
    tokio::task::spawn_blocking(move || {
        settings::set_v2_settings(V2SettingsPatch {
            compute_mode,
            m5_ac_synthesis_enabled,
            local_llm_path,
            local_llm_model_path,
            archive_retention,
            visual_ocr_enabled,
            audio_only_default,
            calendar_enabled,
            silence_auto_stop_mins,
            overlay_sharing_hidden,
        })
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    if let Some(hidden) = sharing_opt {
        if let Some(win) = app.get_webview_window("overlay") {
            macos_window::set_overlay_sharing_hidden(&win, hidden);
        }
    }
    if let Some(vis) = visual_opt {
        if let Some(h) = state.current() {
            let ctrl_opt = h.sidecar_ctrl.read().clone();
            if let Some(ctrl) = ctrl_opt {
                let effective = vis && !state.is_meeting_audio_only() && !state.is_visual_ocr_paused();
                tauri::async_runtime::spawn(async move {
                    let _ = ctrl
                        .send_json(json!({ "cmd": "set_visual_ocr", "enabled": effective }))
                        .await;
                });
            }
        }
    }

    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_mcp_config(
    enabled: bool,
    port: Option<u16>,
    rotate_token: Option<bool>,
    state: State<'_, Arc<AppState>>,
) -> Result<SettingsView, String> {
    let rot = rotate_token.unwrap_or(false);
    tokio::task::spawn_blocking(move || settings::set_mcp_config(enabled, port, rot))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    mcp::start_or_reload(state.inner().clone());
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn get_mcp_client_config(state: State<'_, Arc<AppState>>) -> Result<McpClientConfig, String> {
    // Ensure a CSPRNG token exists once the user explicitly opens Copy Config.
    let (_en, _p, tok) = settings::read_mcp_config();
    if tok.trim().is_empty() {
        tokio::task::spawn_blocking(|| settings::set_mcp_config(false, None, true))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
    }
    Ok(mcp::build_client_config(state.inner()))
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

    send_live_update(
        state.inner(),
        None,
        None,
        None,
        None,
        None,
        Some(saved_preset.clone()),
        None,
        None,
        None,
        None,
        None,
        None,
    );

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
        Ok(()) => state.emit_live("server:status", json!({ "state": "sleeping" })),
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
    send_live_update(
        state.inner(),
        Some(enabled),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    );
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
        if mode == "off" && !state.is_overlay_rescue_open() {
            macos_window::hide_overlay(&win);
        } else {
            let locked = settings::read_overlay_locked();
            macos_window::show_overlay_non_activating(app, &win, locked);
            macos_window::set_overlay_sharing_hidden(&win, settings::read_overlay_sharing_hidden());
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

#[tauri::command]
pub async fn set_overlay_sharing_hidden(
    hidden: bool,
    app: AppHandle,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || settings::set_overlay_sharing_hidden(hidden))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    if let Some(win) = app.get_webview_window("overlay") {
        macos_window::set_overlay_sharing_hidden(&win, hidden);
    }
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn set_overlay_rescue_open(
    open: bool,
    state: State<'_, Arc<AppState>>,
    app: AppHandle,
) -> Result<bool, String> {
    state.set_overlay_rescue_open(open);
    if let Some(win) = app.get_webview_window("overlay") {
        if open {
            macos_window::show_overlay_non_activating(&app, &win, false);
            macos_window::set_overlay_sharing_hidden(&win, settings::read_overlay_sharing_hidden());
            macos_window::set_overlay_rescue_expanded(&win, true);
        } else {
            macos_window::set_overlay_rescue_expanded(&win, false);
            let locked = settings::read_overlay_locked();
            macos_window::set_overlay_locked_native(&win, locked);
            if settings::read_overlay_mode() == "off" {
                macos_window::hide_overlay(&win);
            }
        }
    }
    state.emit_both("hud:rescue_toggle", json!({ "open": open }));
    Ok(open)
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
    send_live_update(
        state.inner(),
        None,
        None,
        None,
        None,
        Some(settings::read_keywords()),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    );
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
    send_live_update(
        state.inner(),
        None,
        None,
        Some(settings::read_source_language()),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    );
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
    send_live_update(
        state.inner(),
        None,
        Some(resolved.clone()),
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
    );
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
