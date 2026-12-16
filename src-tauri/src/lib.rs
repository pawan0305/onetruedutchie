mod anthropic;
mod audio;
mod call_detector;
mod commands;
mod deepgram;
mod llm;
mod macos_window;
mod openai;
mod private_server;
mod settings;
mod state;
mod storage;
mod tray;

use std::sync::{Arc, Mutex};

use tauri::{Manager, WindowEvent};
use tracing_subscriber::EnvFilter;

use crate::state::AppState;

const MAX_LOG_BYTES: u64 = 5 * 1024 * 1024; // 5 MiB rotation cap

fn open_log_file() -> Option<std::fs::File> {
    let home = std::env::var("HOME").ok()?;
    let dir = std::path::PathBuf::from(home).join("Library/Logs/com.onetruedutchie.app");
    std::fs::create_dir_all(&dir).ok()?;
    let path = dir.join("onetrue.log");
    if let Ok(meta) = std::fs::metadata(&path) {
        if meta.len() > MAX_LOG_BYTES {
            let backup = dir.join("onetrue.log.1");
            let _ = std::fs::rename(&path, &backup);
        }
    }
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .ok()
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    let env_filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("info,onetruedutchie_lib=info"));
    if let Some(file) = open_log_file() {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .with_writer(Mutex::new(file))
            .with_ansi(false)
            .try_init();
    } else {
        let _ = tracing_subscriber::fmt()
            .with_env_filter(env_filter)
            .try_init();
    }
    tracing::info!("OneTrueDutchie v1.3.0 starting");

    let app = tauri::Builder::default()
        .setup(|app| {
            let app_handle = app.handle().clone();
            let data_dir = app
                .path()
                .app_data_dir()
                .expect("could not resolve app data dir");
            std::fs::create_dir_all(&data_dir).ok();

            let state = Arc::new(AppState::new(app_handle.clone(), data_dir));
            app.manage(state.clone());

            if let Err(err) = tray::setup_tray(&app_handle) {
                tracing::warn!(?err, "failed to initialize macOS menu bar tray");
            }
            call_detector::spawn_call_detector(state);

            let mode = settings::read_overlay_mode();
            let locked = settings::read_overlay_locked();
            if let Some(win) = app.get_webview_window("overlay") {
                macos_window::restore_overlay_geometry(&app_handle, &win);
                if mode != "off" {
                    macos_window::show_overlay_non_activating(&app_handle, &win, locked);
                } else {
                    macos_window::configure_overlay_window(&win, locked);
                }
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                match window.label() {
                    // On macOS, clicking the red close button hides `main` to the Dock
                    // instead of destroying it (so live recordings survive and clicking
                    // the Dock icon immediately reopens `main` via RunEvent::Reopen).
                    "main" => {
                        #[cfg(target_os = "macos")]
                        {
                            api.prevent_close();
                            let _ = window.hide();
                        }
                        #[cfg(not(target_os = "macos"))]
                        {
                            let _ = api;
                        }
                    }
                    "overlay" => {
                        api.prevent_close();
                        if let Some(win) = window.app_handle().get_webview_window("overlay") {
                            macos_window::hide_overlay(&win);
                        }
                    }
                    _ => {}
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            commands::get_settings,
            commands::set_api_keys,
            commands::set_server_config,
            commands::set_copilot_settings,
            commands::dismiss_call_alert,
            commands::check_server_health,
            commands::list_server_stt_models,
            commands::set_stt_model,
            commands::unload_server_gpu,
            commands::set_translate_enabled,
            commands::set_overlay_mode,
            commands::set_overlay_font_size,
            commands::set_overlay_locked,
            commands::resize_overlay,
            commands::reset_overlay_position,
            commands::set_vocab,
            commands::set_target_language,
            commands::set_source_language,
            commands::set_llm_provider,
            commands::set_openai_config,
            commands::save_overlay_geometry,
            commands::list_speakers,
            commands::enroll_voice_sample,
            commands::enroll_self_from_meeting,
            commands::reidentify_meeting_speakers,
            commands::assign_segment_speaker,
            commands::update_speaker_profile,
            commands::merge_speaker_profiles,
            commands::delete_speaker_profile,
            commands::toggle_segment_bookmark,
            commands::edit_segment_text,
            commands::set_meeting_notes,
            commands::set_meeting_tags,
            commands::start_meeting,
            commands::stop_meeting,
            commands::set_paused,
            commands::is_paused,
            commands::set_mic_muted,
            commands::is_mic_muted,
            commands::current_meeting,
            commands::list_meetings,
            commands::search_meetings,
            commands::load_meeting,
            commands::delete_meeting,
            commands::rename_meeting,
            commands::merge_meetings,
            commands::export_english_transcript,
            commands::export_raw_transcript_file,
            commands::export_cleaned_translated_transcript_file,
            commands::export_meeting_json,
            commands::ask_question,
            commands::auto_title_meeting,
            commands::summarize,
            commands::update_summary_text,
            commands::regenerate_summary,
            commands::set_meeting_title,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| match event {
        #[cfg(target_os = "macos")]
        tauri::RunEvent::Reopen { .. } => {
            // Always restore, unminimize, and focus `main` on Dock icon click,
            // regardless of `has_visible_windows` (which can be true when the floating
            // subtitle overlay is visible, or false when `main` is minimized/hidden).
            macos_window::bring_main_window_to_front(app_handle);
        }
        tauri::RunEvent::Exit => {
            // Ensure any active meeting and Swift audio sidecar shut down cleanly.
            if let Some(state) = app_handle.try_state::<Arc<AppState>>() {
                if let Some(handle) = state.current() {
                    handle.cancel.cancel();
                }
            }
        }
        _ => {}
    });
}
