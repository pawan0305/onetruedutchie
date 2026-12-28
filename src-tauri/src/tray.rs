//! Native macOS menu bar tray icon with live status, calendar next-call row,
//! Flag Moment, Catch Me Up, Audio Only toggle, and Advanced submenu (`Free GPU Now`).

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use chrono::{DateTime, Utc};
use serde_json::json;
use tauri::menu::{Menu, MenuItem, PredefinedMenuItem, Submenu};
use tauri::tray::{TrayIcon, TrayIconBuilder};
use tauri::{AppHandle, Manager, Wry};
use tokio::sync::Notify;

use crate::calendar;
use crate::commands;
use crate::macos_window;
use crate::settings;
use crate::state::AppState;

const TRAY_ID: &str = "onetruedutchie-tray";
const ID_SHOW: &str = "tray_show";
const ID_NEXT_CALL: &str = "tray_next_call";
const ID_START_STOP: &str = "tray_start_stop";
const ID_PAUSE_RESUME: &str = "tray_pause_resume";
const ID_TOGGLE_MIC: &str = "tray_toggle_mic";
const ID_FLAG_MOMENT: &str = "tray_flag_moment";
const ID_CATCH_UP: &str = "tray_catch_up";
const ID_DICTATE: &str = "tray_dictate";
const ID_AUDIO_ONLY: &str = "tray_audio_only";
const ID_TOGGLE_OVERLAY: &str = "tray_toggle_overlay";
const ID_FREE_GPU: &str = "tray_free_gpu";
const ID_QUIT: &str = "tray_quit";

pub struct TrayController {
    tray: TrayIcon<Wry>,
    next_call: MenuItem<Wry>,
    start_stop: MenuItem<Wry>,
    pause_resume: MenuItem<Wry>,
    toggle_mic: MenuItem<Wry>,
    flag_moment: MenuItem<Wry>,
    catch_up: MenuItem<Wry>,
    audio_only: MenuItem<Wry>,
    toggle_overlay: MenuItem<Wry>,
    notify: Arc<Notify>,
}

#[derive(Default, PartialEq, Eq)]
struct TraySnapshot {
    running: bool,
    paused: bool,
    mic_muted: bool,
    audio_only: bool,
    overlay_active: bool,
    next_call_label: String,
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

fn format_next_call_label(ev: Option<&calendar::UpcomingMeeting>) -> String {
    let Some(m) = ev else {
        return "No upcoming calls".to_string();
    };
    let short_title: String = m.title.trim().chars().take(34).collect();
    if let Ok(dt) = DateTime::parse_from_rfc3339(&m.starts_at) {
        let mins = (dt.with_timezone(&Utc) - Utc::now()).num_minutes();
        if mins <= 0 {
            return format!("Now: {short_title}");
        }
        if mins < 60 {
            return format!("In {mins}m: {short_title}");
        }
    }
    format!("Next: {short_title}")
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
    let next_call = MenuItem::with_id(app, ID_NEXT_CALL, "No upcoming calls", false, None::<&str>)?;
    let sep1 = PredefinedMenuItem::separator(app)?;
    let start_stop = MenuItem::with_id(app, ID_START_STOP, "Start Meeting (⌘⇧R)", true, None::<&str>)?;
    let pause_resume =
        MenuItem::with_id(app, ID_PAUSE_RESUME, "Pause Recording", false, None::<&str>)?;
    let toggle_mic = MenuItem::with_id(app, ID_TOGGLE_MIC, "Mute My Mic", true, None::<&str>)?;
    let flag_moment =
        MenuItem::with_id(app, ID_FLAG_MOMENT, "Flag Moment (⌘⇧B)", false, None::<&str>)?;
    let catch_up =
        MenuItem::with_id(app, ID_CATCH_UP, "Catch Me Up (⌘⇧Space)", false, None::<&str>)?;
    let dictate =
        MenuItem::with_id(app, ID_DICTATE, "Dictate (⌘⇧D)", true, None::<&str>)?;
    let sep2 = PredefinedMenuItem::separator(app)?;
    let audio_only_init = settings::settings_view()
        .map(|v| v.audio_only_default)
        .unwrap_or(false);
    let audio_only = MenuItem::with_id(
        app,
        ID_AUDIO_ONLY,
        if audio_only_init {
            "Audio Only: On"
        } else {
            "Audio Only: Off"
        },
        true,
        None::<&str>,
    )?;
    let overlay_label = if settings::read_overlay_mode() != "off" {
        "Hide Subtitles"
    } else {
        "Show Subtitles"
    };
    let toggle_overlay =
        MenuItem::with_id(app, ID_TOGGLE_OVERLAY, overlay_label, true, None::<&str>)?;
    let free_gpu = MenuItem::with_id(app, ID_FREE_GPU, "Free GPU Now", true, None::<&str>)?;
    let advanced_menu = Submenu::with_items(app, "Advanced", true, &[&free_gpu])?;
    let sep3 = PredefinedMenuItem::separator(app)?;
    let quit = MenuItem::with_id(app, ID_QUIT, "Quit OneTrueDutchie", true, None::<&str>)?;

    let menu = Menu::with_items(
        app,
        &[
            &show,
            &next_call,
            &sep1,
            &start_stop,
            &pause_resume,
            &toggle_mic,
            &flag_moment,
            &catch_up,
            &dictate,
            &sep2,
            &audio_only,
            &toggle_overlay,
            &advanced_menu,
            &sep3,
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
        next_call,
        start_stop,
        pause_resume,
        toggle_mic,
        flag_moment,
        catch_up,
        audio_only,
        toggle_overlay,
        notify: notify.clone(),
    });
    app.manage(controller.clone());

    let app_clone = app.clone();
    tauri::async_runtime::spawn(async move {
        run_tray_sync_loop(app_clone, controller, notify).await;
    });

    sync_tray(app);
    Ok(())
}

fn handle_menu_event(app: &AppHandle, id: &str) {
    match id {
        ID_SHOW | ID_NEXT_CALL => {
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
                    state.emit_main("error", json!({ "message": err }));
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
        ID_FLAG_MOMENT => {
            let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
                return;
            };
            if let Some(handle) = state.current() {
                let flagged_id = {
                    let mut m = handle.meeting.write();
                    m.segments.iter_mut().rev().find(|s| s.is_final).map(|seg| {
                        seg.bookmarked = true;
                        seg.id
                    })
                };
                if flagged_id.is_some() {
                    handle.mark_dirty();
                }
                state.emit_both(
                    "meeting:flag_flash",
                    json!({
                        "segment_id": flagged_id.map(|u| u.to_string()),
                        "at": Utc::now().to_rfc3339(),
                    }),
                );
            }
        }
        ID_CATCH_UP => {
            let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
                return;
            };
            if let Some(win) = app.get_webview_window("overlay") {
                macos_window::show_overlay_non_activating(
                    app,
                    &win,
                    settings::read_overlay_locked(),
                );
                macos_window::set_overlay_rescue_expanded(&win, true);
            }
            state.emit_both(
                "hud:rescue_toggle",
                json!({ "open": true, "initial_mode": "catch_up" }),
            );
        }
        ID_DICTATE => {
            let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
                return;
            };
            commands::dictation::toggle_dictation_from_tray(&state);
        }
        ID_AUDIO_ONLY => {
            let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
                return;
            };
            let next = !state.is_audio_only();
            state.set_audio_only(next);
            state.emit_main(
                "meeting:visual_state",
                json!({
                    "capturing": !next,
                    "reason": if next { "audio_only" } else { "resumed" },
                }),
            );
            sync_tray(app);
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
    let mut last_cal_fetch = tokio::time::Instant::now() - Duration::from_secs(120);
    let mut cached_next_call: String = "No upcoming calls".to_string();

    loop {
        let Some(state) = app.try_state::<Arc<AppState>>().map(|s| s.inner().clone()) else {
            notify.notified().await;
            continue;
        };

        let view = settings::settings_view().ok();
        let overlay_active = settings::read_overlay_mode() != "off";
        let mic_muted = state.is_mic_muted();
        let audio_only = state.is_audio_only();
        let current = state.current();

        // Refresh upcoming calendar row at most every 90s when idle & opted in.
        let cal_enabled = view.as_ref().map(|v| v.calendar_enabled).unwrap_or(false);
        if cal_enabled && current.is_none() && last_cal_fetch.elapsed() >= Duration::from_secs(90) {
            last_cal_fetch = tokio::time::Instant::now();
            if let Ok(events) = calendar::list_upcoming(90).await {
                let next_ev = calendar::active_or_next_meeting(&events, "")
                    .or_else(|| events.into_iter().next());
                cached_next_call = format_next_call_label(next_ev.as_ref());
            }
        } else if !cal_enabled {
            cached_next_call = "No upcoming calls".to_string();
        }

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
                    "●".to_string(),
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
            audio_only,
            overlay_active,
            next_call_label: cached_next_call.clone(),
            title,
            tooltip,
        };

        if next.next_call_label != last.next_call_label {
            let _ = ctrl.next_call.set_text(next.next_call_label.as_str());
            let _ = ctrl
                .next_call
                .set_enabled(next.next_call_label != "No upcoming calls");
        }
        if next.running != last.running {
            let _ = ctrl.start_stop.set_text(if next.running {
                "Stop Meeting (⌘⇧R)"
            } else {
                "Start Meeting (⌘⇧R)"
            });
            let _ = ctrl.pause_resume.set_enabled(next.running);
            let _ = ctrl.flag_moment.set_enabled(next.running);
            let _ = ctrl.catch_up.set_enabled(next.running);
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
        if next.audio_only != last.audio_only {
            let _ = ctrl.audio_only.set_text(if next.audio_only {
                "Audio Only: On"
            } else {
                "Audio Only: Off"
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
