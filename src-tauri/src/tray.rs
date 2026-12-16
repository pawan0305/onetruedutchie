//! Native macOS menu bar tray icon with live recording status, quick controls, and zero idle wakeups.

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem};
use tauri::tray::{TrayIcon, TrayIconBuilder};
use tauri::{AppHandle, Manager, Wry};
use tokio::sync::Notify;

use crate::commands;
use crate::macos_window;
use crate::settings;
use crate::state::AppState;

const TRAY_ID: &str = "onetruedutchie-tray";
const ID_SHOW: &str = "tray_show";
const ID_START_STOP: &str = "tray_start_stop";
const ID_PAUSE_RESUME: &str = "tray_pause_resume";
const ID_TOGGLE_MIC: &str = "tray_toggle_mic";
const ID_TOGGLE_OVERLAY: &str = "tray_toggle_overlay";
const ID_FREE_GPU: &str = "tray_free_gpu";
const ID_QUIT: &str = "tray_quit";

pub struct TrayController {
    tray: TrayIcon<Wry>,
    start_stop: MenuItem<Wry>,
    pause_resume: MenuItem<Wry>,
    toggle_mic: MenuItem<Wry>,
    toggle_overlay: MenuItem<Wry>,
    notify: Arc<Notify>,
}

#[derive(Default, PartialEq, Eq)]
struct TraySnapshot {
    running: bool,
    paused: bool,
    mic_muted: bool,
    overlay_active: bool,
    title: String,
    tooltip: String,
}

fn format_elapsed(secs: i64) -> String {
    let total = secs.max(0);
    let hh = total / 3600;
    let mm = (total % 3600) / 60;
    let ss = total % 60;
    if hh > 0 {
        format!("{hh:02}:{mm:02}:{ss:02}")
    } else {
        format!("{mm:02}:{ss:02}")
    }
}

/// Signal the tray updater to immediately refresh labels, title, and tooltip.
pub fn sync_tray(app: &AppHandle) {
    if let Some(ctrl) = app.try_state::<Arc<TrayController>>() {
        ctrl.notify.notify_one();
    }
}

/// Build the native system tray icon + menu and spawn its lightweight status sync task.
pub fn setup_tray(app: &AppHandle) -> tauri::Result<()> {
    let show = MenuItem::with_id(app, ID_SHOW, "Show OneTrueDutchie", true, None::<&str>)?;
    let sep1 = PredefinedMenuItem::separator(app)?;
    let start_stop = MenuItem::with_id(app, ID_START_STOP, "Start Meeting", true, None::<&str>)?;
    let pause_resume =
        MenuItem::with_id(app, ID_PAUSE_RESUME, "Pause Recording", false, None::<&str>)?;
    let toggle_mic = MenuItem::with_id(app, ID_TOGGLE_MIC, "Mute My Mic", true, None::<&str>)?;
    let overlay_label = if settings::read_overlay_mode() != "off" {
        "Hide Subtitles"
    } else {
        "Show Subtitles"
    };
    let toggle_overlay =
        MenuItem::with_id(app, ID_TOGGLE_OVERLAY, overlay_label, true, None::<&str>)?;
    let free_gpu = MenuItem::with_id(app, ID_FREE_GPU, "Free GPU Now", true, None::<&str>)?;
    let sep2 = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, ID_QUIT, "Quit OneTrueDutchie", true, None::<&str>)?;

    let menu = Menu::with_items(
        app,
        &[
            &show,
            &sep1,
            &start_stop,
            &pause_resume,
            &toggle_mic,
            &toggle_overlay,
            &free_gpu,
            &sep2,
            &quit,
        ],
    )?;

    let mut builder = TrayIconBuilder::with_id(TRAY_ID)
        .tooltip("OneTrueDutchie")
        .menu(&menu)
        .show_menu_on_left_click(true)
        .on_menu_event(|app_handle, event| {
            handle_menu_event(app_handle, event.id().as_ref());
        });

    if let Some(icon) = app.default_window_icon().cloned() {
        builder = builder.icon(icon);
    }

    let tray = builder.build(app)?;
    let notify = Arc::new(Notify::new());

    let controller = Arc::new(TrayController {
        tray,
        start_stop,
        pause_resume,
        toggle_mic,
        toggle_overlay,
        notify: notify.clone(),
    });
    app.manage(controller.clone());

    let app_clone = app.clone();
    tauri::async_runtime::spawn(async move {
        run_tray_sync_loop(app_clone, controller, notify).await;
    });

    // Trigger an initial sync so labels reflect initial overlay/settings state.
    sync_tray(app);
    Ok(())
}

fn handle_menu_event(app: &AppHandle, id: &str) {
    match id {
        ID_SHOW => {
            macos_window::bring_main_window_to_front(app);
        }
        ID_START_STOP => {
            let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
                return;
            };
            tauri::async_runtime::spawn(async move {
                if state.current().is_some() {
                    if let Err(err) = commands::stop_meeting_internal(state.clone()).await {
                        tracing::warn!(%err, "tray stop_meeting failed");
                    }
                } else if let Err(err) = commands::start_meeting_internal(None, state.clone()).await
                {
                    tracing::warn!(%err, "tray start_meeting failed");
                    macos_window::bring_main_window_to_front(&state.app_handle);
                    state.emit_main("error", serde_json::json!({ "message": err }));
                }
            });
        }
        ID_PAUSE_RESUME => {
            let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
                return;
            };
            let next_paused = state
                .current()
                .map(|h| !h.paused.load(Ordering::Relaxed))
                .unwrap_or(false);
            if let Err(err) = commands::set_paused_internal(next_paused, &state) {
                tracing::warn!(%err, "tray toggle pause failed");
            }
        }
        ID_TOGGLE_MIC => {
            let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
                return;
            };
            let next_muted = !state.is_mic_muted();
            commands::set_mic_muted_internal(next_muted, &state);
        }
        ID_TOGGLE_OVERLAY => {
            let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
                return;
            };
            let app_handle = app.clone();
            tauri::async_runtime::spawn(async move {
                let next_mode = if settings::read_overlay_mode() == "off" {
                    "dual".to_string()
                } else {
                    "off".to_string()
                };
                if let Err(err) =
                    commands::set_overlay_mode_internal(next_mode, &state, &app_handle).await
                {
                    tracing::warn!(%err, "tray toggle overlay failed");
                }
            });
        }
        ID_FREE_GPU => {
            let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
                return;
            };
            tauri::async_runtime::spawn(async move {
                commands::unload_server_gpu_from_tray(state).await;
            });
        }
        ID_QUIT => {
            if let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) {
                if state.current().is_some() {
                    let app_handle = app.clone();
                    tauri::async_runtime::spawn(async move {
                        if let Err(err) = commands::stop_meeting_internal(state).await {
                            tracing::warn!(%err, "tray quit stop_meeting failed");
                        }
                        app_handle.exit(0);
                    });
                    return;
                }
            }
            app.exit(0);
        }
        _ => {}
    }
}

async fn run_tray_sync_loop(app: AppHandle, ctrl: Arc<TrayController>, notify: Arc<Notify>) {
    let mut last = TraySnapshot::default();
    let mut frozen_pause_elapsed: Option<String> = None;

    loop {
        let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
            notify.notified().await;
            continue;
        };

        let overlay_active = settings::read_overlay_mode() != "off";
        let mic_muted = state.is_mic_muted();
        let current = state.current();

        let (running, paused, title, tooltip) = if let Some(handle) = current {
            let is_paused = handle.paused.load(Ordering::Relaxed);
            let elapsed_secs = {
                let m = handle.meeting.read();
                (Utc::now() - m.started_at).num_seconds()
            };
            let mute_badge = if mic_muted { " 🔇" } else { "" };
            let mute_note = if mic_muted { ", Mic Muted" } else { "" };
            if is_paused {
                let label = frozen_pause_elapsed
                    .get_or_insert_with(|| format_elapsed(elapsed_secs))
                    .clone();
                (
                    true,
                    true,
                    format!("⏸ {label}{mute_badge}"),
                    format!("OneTrueDutchie — Paused ({label}{mute_note})"),
                )
            } else {
                frozen_pause_elapsed = None;
                let label = format_elapsed(elapsed_secs);
                (
                    true,
                    false,
                    format!("● {label}{mute_badge}"),
                    format!("OneTrueDutchie — Recording ({label}{mute_note})"),
                )
            }
        } else {
            frozen_pause_elapsed = None;
            if state.is_call_detected() {
                (
                    false,
                    false,
                    "📞".to_string(),
                    "OneTrueDutchie — Active call detected".to_string(),
                )
            } else if mic_muted {
                (
                    false,
                    false,
                    "🔇".to_string(),
                    "OneTrueDutchie — Mic Muted".to_string(),
                )
            } else {
                (
                    false,
                    false,
                    String::new(),
                    "OneTrueDutchie".to_string(),
                )
            }
        };

        let next = TraySnapshot {
            running,
            paused,
            mic_muted,
            overlay_active,
            title,
            tooltip,
        };

        if next.running != last.running {
            let _ = ctrl.start_stop.set_text(if next.running {
                "Stop Meeting"
            } else {
                "Start Meeting"
            });
            let _ = ctrl.pause_resume.set_enabled(next.running);
        }
        if next.running != last.running || next.paused != last.paused {
            let _ = ctrl.pause_resume.set_text(if next.paused {
                "Resume Recording"
            } else {
                "Pause Recording"
            });
        }
        if next.mic_muted != last.mic_muted {
            let _ = ctrl.toggle_mic.set_text(if next.mic_muted {
                "Unmute My Mic"
            } else {
                "Mute My Mic"
            });
        }
        if next.overlay_active != last.overlay_active {
            let _ = ctrl.toggle_overlay.set_text(if next.overlay_active {
                "Hide Subtitles"
            } else {
                "Show Subtitles"
            });
        }
        if next.title != last.title {
            #[cfg(target_os = "macos")]
            {
                let _ = ctrl.tray.set_title(Some(next.title.as_str()));
            }
        }
        if next.tooltip != last.tooltip {
            let _ = ctrl.tray.set_tooltip(Some(next.tooltip.as_str()));
        }

        let should_tick = next.running && !next.paused;
        last = next;

        if should_tick {
            tokio::select! {
                _ = notify.notified() => {}
                _ = tokio::time::sleep(Duration::from_secs(1)) => {}
            }
        } else {
            notify.notified().await;
        }
    }
}
