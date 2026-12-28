mod agent;
mod anthropic;
mod audio;
mod audio_archive;
mod calendar;
mod call_detector;
mod commands;
mod compute_router;
mod copilot_provider;
mod db;
mod deepgram;
mod dictation;
mod embeddings;
mod llm;
mod macos_window;
mod mcp;
mod openai;
mod private_server;
mod settings;
mod state;
mod storage;
mod tray;

use std::sync::{Arc, Mutex};

use tauri::{Manager, WindowEvent};
use tauri_plugin_global_shortcut::{Code, GlobalShortcutExt, Modifiers, Shortcut, ShortcutState};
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

fn register_global_hotkeys(app: &tauri::AppHandle, state: Arc<AppState>) {
    let bindings: &[(&str, Modifiers, Code)] = &[
        ("rescue", Modifiers::SUPER | Modifiers::SHIFT, Code::Space),
        ("record", Modifiers::SUPER | Modifiers::SHIFT, Code::KeyR),
        ("pause", Modifiers::SUPER | Modifiers::SHIFT, Code::KeyP),
        ("mute", Modifiers::SUPER | Modifiers::SHIFT, Code::KeyM),
        ("flag", Modifiers::SUPER | Modifiers::SHIFT, Code::KeyB),
        ("overlay_mode", Modifiers::SUPER | Modifiers::SHIFT, Code::KeyS),
        ("overlay_lock", Modifiers::SUPER | Modifiers::SHIFT, Code::KeyL),
        ("dictate", Modifiers::SUPER | Modifiers::SHIFT, Code::KeyD),
    ];

    for &(action, mods, code) in bindings {
        let sc = Shortcut::new(Some(mods), code);
        let st = Arc::clone(&state);
        let app_h = app.clone();
        let res = app.global_shortcut().on_shortcut(sc, move |_app, _sc, event| {
            if event.state() != ShortcutState::Pressed {
                return;
            }
            match action {
                "rescue" => {
                    let next = !st.is_overlay_rescue_open();
                    st.set_overlay_rescue_open(next);
                    if let Some(win) = app_h.get_webview_window("overlay") {
                        if next {
                            macos_window::show_overlay_non_activating(&app_h, &win, false);
                            macos_window::set_overlay_sharing_hidden(
                                &win,
                                settings::read_overlay_sharing_hidden(),
                            );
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
                    st.emit_both("hud:rescue_toggle", serde_json::json!({ "open": next }));
                }
                "record" => {
                    let st_c = Arc::clone(&st);
                    tauri::async_runtime::spawn(async move {
                        if st_c.current().is_some() {
                            let _ = commands::stop_meeting_internal(st_c).await;
                        } else {
                            let _ = commands::start_meeting_internal(None, st_c).await;
                        }
                    });
                }
                "pause" => {
                    if let Some(h) = st.current() {
                        let next = !h.paused.load(std::sync::atomic::Ordering::Relaxed);
                        let _ = commands::set_paused_internal(next, &st);
                    }
                }
                "mute" => {
                    let next = !st.is_mic_muted();
                    commands::set_mic_muted_internal(next, &st);
                }
                "flag" => {
                    commands::flag_current_moment(&st);
                }
                "overlay_mode" => {
                    let st_c = Arc::clone(&st);
                    let ah = app_h.clone();
                    tauri::async_runtime::spawn(async move {
                        let next = match settings::read_overlay_mode().as_str() {
                            "off" => "dual",
                            "dual" => "en",
                            _ => "off",
                        };
                        let _ = commands::set_overlay_mode_internal(next.to_string(), &st_c, &ah)
                            .await;
                    });
                }
                "overlay_lock" => {
                    let next = !settings::read_overlay_locked();
                    let _ = settings::set_overlay_locked(next);
                    if let Some(win) = app_h.get_webview_window("overlay") {
                        macos_window::set_overlay_locked_native(&win, next);
                    }
                    if let Ok(view) = settings::settings_view() {
                        st.emit_both(
                            "overlay:settings",
                            serde_json::json!({
                                "font_size": view.overlay_font_size,
                                "locked": view.overlay_locked
                            }),
                        );
                    }
                }
                "dictate" => {
                    let st_c = Arc::clone(&st);
                    tauri::async_runtime::spawn(async move {
                        let _ = dictation::toggle_dictation(st_c, None, "hotkey").await;
                    });
                }
                _ => {}
            }
        });
        if let Err(err) = res {
            tracing::warn!(?err, action, "global hotkey already owned or unavailable; continuing");
        }
    }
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
    tracing::info!("OneTrueDutchie v2.2.1 starting");

    let app = tauri::Builder::default()
        .plugin(tauri_plugin_global_shortcut::Builder::new().build())
        .setup(|app| {
            let app_handle = app.handle().clone();
            let data_dir = app
                .path()
                .app_data_dir()
                .expect("could not resolve app data dir");
            std::fs::create_dir_all(&data_dir).ok();

            let database = db::Database::open_and_migrate(&data_dir)
                .expect("failed to initialize SQLite database");

            let state = Arc::new(AppState::new(app_handle.clone(), data_dir.clone(), database));
            app.manage(state.clone());

            // Sweep expired local `.m4a` archives on startup according to user retention policy.
            let ret = settings::read_archive_retention();
            let polished = state.db.completed_polish_ids();
            let dir_sweep = data_dir.clone();
            tauri::async_runtime::spawn_blocking(move || {
                let _ = audio_archive::sweep_expired(&dir_sweep, &ret, &polished);
            });

            if let Err(err) = tray::setup_tray(&app_handle) {
                tracing::warn!(?err, "failed to initialize macOS menu bar tray");
            }
            call_detector::spawn_call_detector(state.clone());
            macos_window::spawn_option_key_monitor(state.clone());
            let st_ptt = state.clone();
            macos_window::spawn_dictation_ptt_monitor(
                state.clone(),
                Arc::new(move |held| dictation::on_ptt_change(st_ptt.clone(), held)),
            );
            macos_window::register_sleep_observer(state.clone());
            compute_router::spawn_polish_worker(state.clone());
            mcp::start_or_reload(state.clone());
            register_global_hotkeys(&app_handle, state.clone());

            let mode = settings::read_overlay_mode();
            let locked = settings::read_overlay_locked();
            let sharing_hidden = settings::read_overlay_sharing_hidden();
            if let Some(win) = app.get_webview_window("overlay") {
                macos_window::restore_overlay_geometry(&app_handle, &win);
                if mode != "off" {
                    macos_window::show_overlay_non_activating(&app_handle, &win, locked);
                } else {
                    macos_window::configure_overlay_window(&win, locked);
                }
                macos_window::set_overlay_sharing_hidden(&win, sharing_hidden);
            }
            Ok(())
        })
        .on_window_event(|window, event| {
            if let WindowEvent::CloseRequested { api, .. } = event {
                match window.label() {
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
                    "dictation" => {
                        api.prevent_close();
                        macos_window::hide_dictation_pill(window.app_handle());
                    }
                    _ => {}
                }
            }
        })
        .invoke_handler(tauri::generate_handler![
            // Settings & Server & v2
            commands::settings::get_settings,
            commands::settings::set_api_keys,
            commands::settings::set_server_config,
            commands::settings::set_copilot_settings,
            commands::settings::set_v2_settings,
            commands::settings::set_mcp_config,
            commands::settings::get_mcp_client_config,
            commands::settings::dismiss_call_alert,
            commands::settings::check_server_health,
            commands::settings::list_server_stt_models,
            commands::settings::set_stt_model,
            commands::settings::unload_server_gpu,
            commands::settings::set_translate_enabled,
            commands::settings::set_overlay_mode,
            commands::settings::set_overlay_font_size,
            commands::settings::set_overlay_locked,
            commands::settings::set_overlay_sharing_hidden,
            commands::settings::set_overlay_rescue_open,
            commands::settings::resize_overlay,
            commands::settings::reset_overlay_position,
            commands::settings::set_vocab,
            commands::settings::set_target_language,
            commands::settings::set_source_language,
            commands::settings::set_llm_provider,
            commands::settings::set_openai_config,
            commands::settings::save_overlay_geometry,
            // Speakers & Dossiers
            commands::speakers::list_speakers,
            commands::speakers::enroll_voice_sample,
            commands::speakers::enroll_self_from_meeting,
            commands::speakers::reidentify_meeting_speakers,
            commands::speakers::assign_segment_speaker,
            commands::speakers::undo_last_speaker_edit,
            commands::speakers::update_speaker_profile,
            commands::speakers::merge_speaker_profiles,
            commands::speakers::delete_speaker_profile,
            commands::speakers::apply_meeting_polish,
            commands::speakers::get_unknown_speaker_clusters,
            commands::speakers::get_speaker_dossier,
            // Meetings, Archive, Slides, Calendar & Search
            commands::meetings::toggle_segment_bookmark,
            commands::meetings::edit_segment_text,
            commands::meetings::set_meeting_notes,
            commands::meetings::set_meeting_tags,
            commands::meetings::set_meeting_no_mcp,
            commands::meetings::set_meeting_audio_only,
            commands::meetings::set_visual_ocr_paused,
            commands::meetings::start_meeting,
            commands::meetings::stop_meeting,
            commands::meetings::set_paused,
            commands::meetings::is_paused,
            commands::meetings::set_mic_muted,
            commands::meetings::is_mic_muted,
            commands::meetings::current_meeting,
            commands::meetings::list_meetings,
            commands::meetings::search_meetings,
            commands::meetings::hybrid_search_meetings,
            commands::meetings::reindex_embeddings,
            commands::meetings::load_meeting,
            commands::meetings::delete_meeting,
            commands::meetings::rename_meeting,
            commands::meetings::merge_meetings,
            commands::meetings::get_meeting_summaries,
            commands::meetings::get_meeting_beats,
            commands::meetings::get_meeting_slides,
            commands::meetings::delete_meeting_slide,
            commands::meetings::delete_all_meeting_slides,
            commands::meetings::get_meeting_audio_info,
            commands::meetings::delete_meeting_audio,
            commands::meetings::wipe_all_audio,
            commands::meetings::get_archive_stats,
            commands::meetings::enqueue_meeting_polish,
            commands::meetings::cancel_meeting_polish,
            commands::meetings::get_polish_status,
            commands::meetings::get_calendar_status,
            commands::meetings::connect_calendar,
            commands::meetings::get_upcoming_meetings,
            commands::meetings::get_system_compute_status,
            // AI, Live Pulse/Rescue & Exports
            commands::ai::export_english_transcript,
            commands::ai::export_raw_transcript_file,
            commands::ai::export_cleaned_translated_transcript_file,
            commands::ai::export_meeting_json,
            commands::ai::export_meeting_markdown,
            commands::ai::ask_question,
            commands::ai::request_live_pulse,
            commands::ai::live_rescue,
            commands::ai::auto_title_meeting,
            commands::ai::summarize,
            commands::ai::update_summary_text,
            commands::ai::regenerate_summary,
            commands::meetings::set_meeting_title,
            // v2.1 Personal Agent, Model Picker, Self-Healing Repairs & Context Connectors
            commands::agent::set_agent_settings,
            commands::agent::fetch_agent_models,
            commands::agent::check_copilot_cli_status,
            commands::agent::agent_ask,
            commands::agent::set_meeting_privacy_flags,
            commands::agent::upsert_mcp_connector,
            commands::agent::delete_mcp_connector,
            commands::agent::test_mcp_connector,
            commands::agent::add_context_folder,
            commands::agent::remove_context_folder,
            commands::agent::get_context_folders,
            commands::agent::reindex_context_folders,
            commands::agent::get_context_pack,
            commands::agent::build_context_pack,
            // v2.2 Dutchie Flow (system-wide dictation)
            commands::dictation::set_dictation_settings,
            commands::dictation::get_dictation_state,
            commands::dictation::get_accessibility_status,
            commands::dictation::request_accessibility_access,
            commands::dictation::open_accessibility_settings,
            commands::dictation::toggle_dictation,
            commands::dictation::stop_dictation,
            commands::dictation::cancel_dictation,
            commands::dictation::list_dictations,
            commands::dictation::copy_dictation,
            commands::dictation::delete_dictation,
            commands::dictation::clear_dictations,
        ])
        .build(tauri::generate_context!())
        .expect("error while building tauri application");

    app.run(|app_handle, event| match event {
        #[cfg(target_os = "macos")]
        tauri::RunEvent::Reopen { .. } => {
            macos_window::bring_main_window_to_front(app_handle);
        }
        tauri::RunEvent::Exit => {
            if let Some(state) = app_handle.try_state::<Arc<AppState>>() {
                if let Some(handle) = state.current() {
                    handle.cancel.cancel();
                }
                state.preempt_polish();
                if let Some((_, tok)) = state.dictation_cancel.lock().take() {
                    tok.cancel();
                }
                if let Some(sig) = state.dictation_stop.lock().take() {
                    sig.request_stop();
                }
                state.dictation_tap.end();
                if let Some(tok) = state.mcp_cancel.lock().take() {
                    tok.cancel();
                }
            }
        }
        _ => {}
    });
}
