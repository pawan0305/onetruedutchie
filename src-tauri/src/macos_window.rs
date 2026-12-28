//! Native macOS window lifecycle, Dock reopen activation, floating subtitle HUD,
//! zero-TCC Option-key polling, sleep observation, power/RAM/thermal probes, and
//! Time Machine exclusion helpers.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use anyhow::Result;
use serde_json::json;
use tauri::{AppHandle, LogicalPosition, LogicalSize, Manager, WebviewWindow};

use crate::settings;
use crate::state::AppState;

const DEFAULT_OVERLAY_W: f64 = 900.0;
const DEFAULT_OVERLAY_H: f64 = 160.0;
const MIN_OVERLAY_W: f64 = 320.0;
const MIN_OVERLAY_H: f64 = 80.0;
const MAX_OVERLAY_W: f64 = 2400.0;
const MAX_OVERLAY_H: f64 = 900.0;
const BOTTOM_MARGIN: f64 = 112.0; // Clears Zoom/Teams/Meet bottom control bars cleanly.
const RESCUE_EXPAND_DELTA_H: f64 = 260.0;
const RESCUE_MIN_W: f64 = 520.0;

#[derive(Debug, Clone, Copy)]
struct LogicalRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
}

static BASE_COLLAPSED_RECT: OnceLock<Mutex<Option<LogicalRect>>> = OnceLock::new();
static RESCUE_EXPANDED: AtomicBool = AtomicBool::new(false);
static OPTION_TEMP_UNLOCKED: AtomicBool = AtomicBool::new(false);
static SLEEP_OBSERVER_STARTED: AtomicBool = AtomicBool::new(false);

fn base_rect_slot() -> &'static Mutex<Option<LogicalRect>> {
    BASE_COLLAPSED_RECT.get_or_init(|| Mutex::new(None))
}

fn monitor_rects(app: &AppHandle) -> (Vec<LogicalRect>, Option<LogicalRect>) {
    let mut rects = Vec::new();
    if let Ok(monitors) = app.available_monitors() {
        for m in monitors {
            let scale = m.scale_factor().max(1.0);
            let pos = m.position().to_logical::<f64>(scale);
            let size = m.size().to_logical::<f64>(scale);
            if size.width > 0.0 && size.height > 0.0 {
                rects.push(LogicalRect {
                    x: pos.x,
                    y: pos.y,
                    w: size.width,
                    h: size.height,
                });
            }
        }
    }
    let primary = app
        .primary_monitor()
        .ok()
        .flatten()
        .map(|m| {
            let scale = m.scale_factor().max(1.0);
            let pos = m.position().to_logical::<f64>(scale);
            let size = m.size().to_logical::<f64>(scale);
            LogicalRect {
                x: pos.x,
                y: pos.y,
                w: size.width,
                h: size.height,
            }
        })
        .or_else(|| rects.first().copied());
    (rects, primary)
}

fn default_rect_for(primary: Option<LogicalRect>) -> LogicalRect {
    if let Some(m) = primary {
        let w = DEFAULT_OVERLAY_W.min((m.w * 0.85).max(MIN_OVERLAY_W));
        let h = DEFAULT_OVERLAY_H.min((m.h * 0.30).max(MIN_OVERLAY_H));
        let x = m.x + ((m.w - w) * 0.5).max(16.0);
        let y = (m.y + m.h - h - BOTTOM_MARGIN).max(m.y + 32.0);
        LogicalRect { x, y, w, h }
    } else {
        LogicalRect {
            x: 180.0,
            y: 620.0,
            w: DEFAULT_OVERLAY_W,
            h: DEFAULT_OVERLAY_H,
        }
    }
}

fn intersection_area(a: LogicalRect, b: LogicalRect) -> (f64, f64) {
    let ix = (a.x + a.w).min(b.x + b.w) - a.x.max(b.x);
    let iy = (a.y + a.h).min(b.y + b.h) - a.y.max(b.y);
    (ix.max(0.0), iy.max(0.0))
}

fn clamp_to_monitor(app: &AppHandle, candidate: LogicalRect) -> LogicalRect {
    let (rects, primary) = monitor_rects(app);
    let fallback = default_rect_for(primary);
    let w = candidate.w.clamp(MIN_OVERLAY_W, MAX_OVERLAY_W);
    let h = candidate.h.clamp(MIN_OVERLAY_H, MAX_OVERLAY_H);
    if rects.is_empty() {
        return LogicalRect {
            x: candidate.x,
            y: candidate.y,
            w,
            h,
        };
    }
    let test = LogicalRect {
        x: candidate.x,
        y: candidate.y,
        w,
        h,
    };
    let best_monitor = rects
        .iter()
        .filter_map(|m| {
            let (ix, iy) = intersection_area(test, *m);
            if ix >= 80.0 && iy >= 40.0 {
                Some((*m, ix * iy))
            } else {
                None
            }
        })
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(m, _)| m);

    let Some(mon) = best_monitor else {
        return fallback;
    };

    let clamped_w = w.clamp(MIN_OVERLAY_W, (mon.w * 0.95).max(MIN_OVERLAY_W));
    let clamped_h = h.clamp(MIN_OVERLAY_H, (mon.h * 0.80).max(MIN_OVERLAY_H));
    let max_x = (mon.x + mon.w - clamped_w).max(mon.x);
    let max_y = (mon.y + mon.h - clamped_h).max(mon.y);
    LogicalRect {
        x: candidate.x.clamp(mon.x, max_x),
        y: candidate.y.clamp(mon.y, max_y),
        w: clamped_w,
        h: clamped_h,
    }
}

fn clamp_geometry(
    app: &AppHandle,
    saved: (Option<f64>, Option<f64>, Option<f64>, Option<f64>, bool),
) -> LogicalRect {
    let (_, primary) = monitor_rects(app);
    let fallback = default_rect_for(primary);

    let (Some(mut x), Some(mut y), Some(mut w), Some(mut h), is_logical) = saved else {
        return fallback;
    };

    if !is_logical {
        let primary_scale = app
            .primary_monitor()
            .ok()
            .flatten()
            .map(|m| m.scale_factor().max(1.0))
            .unwrap_or(1.0);
        if primary_scale > 1.01 {
            x /= primary_scale;
            y /= primary_scale;
            w /= primary_scale;
            h /= primary_scale;
        }
    }

    if !x.is_finite() || !y.is_finite() || !w.is_finite() || !h.is_finite() {
        return fallback;
    }

    clamp_to_monitor(app, LogicalRect { x, y, w, h })
}

fn read_current_rect(win: &WebviewWindow) -> Option<LogicalRect> {
    let scale = win.scale_factor().unwrap_or(1.0).max(1.0);
    let pos = win.outer_position().ok()?.to_logical::<f64>(scale);
    let size = win.outer_size().ok()?.to_logical::<f64>(scale);
    if !pos.x.is_finite()
        || !pos.y.is_finite()
        || !size.width.is_finite()
        || !size.height.is_finite()
        || size.width < MIN_OVERLAY_W - 1.0
        || size.height < MIN_OVERLAY_H - 1.0
    {
        return None;
    }
    Some(LogicalRect {
        x: pos.x,
        y: pos.y,
        w: size.width,
        h: size.height,
    })
}

fn read_sharing_hidden_setting() -> bool {
    settings::settings_view()
        .map(|v| v.overlay_sharing_hidden)
        .unwrap_or(true)
}

/// Apply saved (or default) overlay position & size safely clamped to connected displays.
pub fn restore_overlay_geometry(app: &AppHandle, win: &WebviewWindow) {
    let saved = settings::read_overlay_geometry_logical();
    let rect = clamp_geometry(app, saved);
    let _ = win.set_position(LogicalPosition::new(rect.x, rect.y));
    let _ = win.set_size(LogicalSize::new(rect.w, rect.h));
    if let Ok(mut slot) = base_rect_slot().lock() {
        *slot = Some(rect);
    }
    RESCUE_EXPANDED.store(false, Ordering::Release);
}

/// Reset overlay to the centered bottom-of-primary-screen default and persist it.
pub fn reset_overlay_position(app: &AppHandle) -> Result<(), String> {
    let (_, primary) = monitor_rects(app);
    let rect = default_rect_for(primary);
    if let Some(win) = app.get_webview_window("overlay") {
        let _ = win.set_position(LogicalPosition::new(rect.x, rect.y));
        let _ = win.set_size(LogicalSize::new(rect.w, rect.h));
    }
    if let Ok(mut slot) = base_rect_slot().lock() {
        *slot = Some(rect);
    }
    RESCUE_EXPANDED.store(false, Ordering::Release);
    settings::set_overlay_geometry_logical(rect.x, rect.y, rect.w, rect.h)
        .map_err(|e| e.to_string())
}

/// Resize the overlay window programmatically (required on macOS because Tao's
/// `startResizeDragging` returns `NotSupported`).
pub fn resize_overlay_window(app: &AppHandle, width: f64, height: f64) -> Result<(), String> {
    let Some(win) = app.get_webview_window("overlay") else {
        return Err("overlay window not found".into());
    };
    let w = width.clamp(MIN_OVERLAY_W, MAX_OVERLAY_W);
    let h = height.clamp(MIN_OVERLAY_H, MAX_OVERLAY_H);
    win.set_size(LogicalSize::new(w, h))
        .map_err(|e| e.to_string())?;
    if !RESCUE_EXPANDED.load(Ordering::Acquire) {
        if let Some(cur) = read_current_rect(&win) {
            if let Ok(mut slot) = base_rect_slot().lock() {
                *slot = Some(LogicalRect { w, h, ..cur });
            }
        }
    }
    Ok(())
}

/// Read authoritative current logical overlay geometry (only when visible and collapsed)
/// and save if valid.
pub fn capture_and_save_overlay_geometry(app: &AppHandle) -> Result<(), String> {
    let Some(win) = app.get_webview_window("overlay") else {
        return Ok(());
    };
    if !win.is_visible().unwrap_or(false) || RESCUE_EXPANDED.load(Ordering::Acquire) {
        return Ok(());
    }
    let Some(rect) = read_current_rect(&win) else {
        return Ok(());
    };
    if let Ok(mut slot) = base_rect_slot().lock() {
        *slot = Some(rect);
    }
    settings::set_overlay_geometry_logical(rect.x, rect.y, rect.w, rect.h)
        .map_err(|e| e.to_string())
}

#[cfg(target_os = "macos")]
fn apply_macos_overlay_props(win: &WebviewWindow, locked: bool, sharing_hidden: bool) {
    let win_clone = win.clone();
    let _ = win.run_on_main_thread(move || {
        use objc2_app_kit::{
            NSStatusWindowLevel, NSWindow, NSWindowAnimationBehavior, NSWindowCollectionBehavior,
            NSWindowSharingType,
        };
        if let Ok(ptr) = win_clone.ns_window() {
            if ptr.is_null() {
                return;
            }
            // SAFETY: Running on the macOS main thread with a live Tauri NSWindow pointer.
            let ns_win = unsafe { &*(ptr as *const NSWindow) };
            ns_win.setLevel(NSStatusWindowLevel);
            ns_win.setCollectionBehavior(
                NSWindowCollectionBehavior::CanJoinAllSpaces
                    | NSWindowCollectionBehavior::FullScreenAuxiliary
                    | NSWindowCollectionBehavior::Stationary
                    | NSWindowCollectionBehavior::IgnoresCycle,
            );
            ns_win.setHidesOnDeactivate(false);
            ns_win.setHasShadow(false);
            ns_win.setMovableByWindowBackground(false);
            ns_win.setAnimationBehavior(NSWindowAnimationBehavior::None);
            ns_win.setIgnoresMouseEvents(locked);
            // NSWindowSharingType(0) = NSWindowSharingNone (excluded from Zoom/Teams screen share)
            // NSWindowSharingType(1) = NSWindowSharingReadOnly (visible in screen share)
            ns_win.setSharingType(if sharing_hidden {
                NSWindowSharingType(0)
            } else {
                NSWindowSharingType(1)
            });
        }
    });
}

/// Hide or reveal the floating overlay from screen-sharing/screen-capture tools
/// (`NSWindowSharingType::None`). Default is `hidden = true` for privacy during calls.
pub fn set_overlay_sharing_hidden(win: &WebviewWindow, hidden: bool) {
    #[cfg(target_os = "macos")]
    {
        let win_clone = win.clone();
        let _ = win.run_on_main_thread(move || {
            use objc2_app_kit::{NSWindow, NSWindowSharingType};
            if let Ok(ptr) = win_clone.ns_window() {
                if ptr.is_null() {
                    return;
                }
                // SAFETY: Running on the macOS main thread with a live Tauri NSWindow pointer.
                let ns_win = unsafe { &*(ptr as *const NSWindow) };
                ns_win.setSharingType(if hidden {
                    NSWindowSharingType(0)
                } else {
                    NSWindowSharingType(1)
                });
            }
        });
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = (win, hidden);
    }
}

/// Expand or collapse the floating overlay window to host the `⌘⇧Space` Rescue Sheet
/// cleanly beneath the caption strip without drifting the user's saved caption bounds.
pub fn set_overlay_rescue_expanded(win: &WebviewWindow, expanded: bool) {
    let app = win.app_handle().clone();
    if expanded {
        if !RESCUE_EXPANDED.swap(true, Ordering::AcqRel) {
            if let Some(cur) = read_current_rect(win) {
                if let Ok(mut slot) = base_rect_slot().lock() {
                    *slot = Some(cur);
                }
            }
        }
        let base = base_rect_slot()
            .lock()
            .ok()
            .and_then(|s| *s)
            .or_else(|| read_current_rect(win))
            .unwrap_or_else(|| default_rect_for(monitor_rects(&app).1));
        let target_w = base.w.max(RESCUE_MIN_W);
        let target_h = (base.h + RESCUE_EXPAND_DELTA_H).min(MAX_OVERLAY_H);
        let clamped = clamp_to_monitor(
            &app,
            LogicalRect {
                x: base.x + (base.w - target_w) * 0.5,
                y: base.y,
                w: target_w,
                h: target_h,
            },
        );
        let _ = win.set_position(LogicalPosition::new(clamped.x, clamped.y));
        let _ = win.set_size(LogicalSize::new(clamped.w, clamped.h));
        let _ = win.set_focusable(true);
        set_overlay_sharing_hidden(win, read_sharing_hidden_setting());
        #[cfg(target_os = "macos")]
        {
            let win_clone = win.clone();
            let _ = win.run_on_main_thread(move || {
                use objc2_app_kit::NSWindow;
                if let Ok(ptr) = win_clone.ns_window() {
                    if ptr.is_null() {
                        return;
                    }
                    // SAFETY: Running on macOS main thread with live NSWindow pointer.
                    let ns_win = unsafe { &*(ptr as *const NSWindow) };
                    ns_win.setIgnoresMouseEvents(false);
                    ns_win.makeKeyAndOrderFront(None);
                }
            });
        }
        #[cfg(not(target_os = "macos"))]
        {
            let _ = win.set_ignore_cursor_events(false);
            let _ = win.show();
            let _ = win.set_focus();
        }
    } else {
        RESCUE_EXPANDED.store(false, Ordering::Release);
        let saved_locked = settings::read_overlay_locked();
        if let Some(base) = base_rect_slot().lock().ok().and_then(|s| *s) {
            let clamped = clamp_to_monitor(&app, base);
            let _ = win.set_position(LogicalPosition::new(clamped.x, clamped.y));
            let _ = win.set_size(LogicalSize::new(clamped.w, clamped.h));
        }
        let effective_locked = saved_locked && !OPTION_TEMP_UNLOCKED.load(Ordering::Acquire);
        set_overlay_locked_native(win, effective_locked);
    }
}

/// Configure native NSWindow properties on the subtitle overlay.
pub fn configure_overlay_window(win: &WebviewWindow, locked: bool) {
    let _ = win.set_focusable(!locked);
    let sharing_hidden = read_sharing_hidden_setting();

    #[cfg(target_os = "macos")]
    {
        apply_macos_overlay_props(win, locked, sharing_hidden);
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = win.set_always_on_top(true);
        let _ = win.set_ignore_cursor_events(locked);
    }
}

/// Show the subtitle overlay WITHOUT stealing key focus from `main` or active meeting apps.
pub fn show_overlay_non_activating(app: &AppHandle, win: &WebviewWindow, locked: bool) {
    restore_overlay_geometry(app, win);
    let _ = win.set_focusable(!locked);
    let sharing_hidden = read_sharing_hidden_setting();

    #[cfg(target_os = "macos")]
    {
        let win_clone = win.clone();
        let _ = win.run_on_main_thread(move || {
            use objc2_app_kit::{
                NSStatusWindowLevel, NSWindow, NSWindowAnimationBehavior,
                NSWindowCollectionBehavior, NSWindowSharingType,
            };
            if let Ok(ptr) = win_clone.ns_window() {
                if ptr.is_null() {
                    return;
                }
                // SAFETY: Running on the macOS main thread with a live Tauri NSWindow pointer.
                let ns_win = unsafe { &*(ptr as *const NSWindow) };
                ns_win.setLevel(NSStatusWindowLevel);
                ns_win.setCollectionBehavior(
                    NSWindowCollectionBehavior::CanJoinAllSpaces
                        | NSWindowCollectionBehavior::FullScreenAuxiliary
                        | NSWindowCollectionBehavior::Stationary
                        | NSWindowCollectionBehavior::IgnoresCycle,
                );
                ns_win.setHidesOnDeactivate(false);
                ns_win.setHasShadow(false);
                ns_win.setMovableByWindowBackground(false);
                ns_win.setAnimationBehavior(NSWindowAnimationBehavior::None);
                ns_win.setIgnoresMouseEvents(locked);
                ns_win.setSharingType(if sharing_hidden {
                    NSWindowSharingType(0)
                } else {
                    NSWindowSharingType(1)
                });
                // Order front WITHOUT calling makeKeyAndOrderFront — never steals focus!
                ns_win.orderFrontRegardless();
            }
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = win.show();
        let _ = win.set_always_on_top(true);
        let _ = win.set_ignore_cursor_events(locked);
    }
}

/// Hide the subtitle overlay cleanly without stealing focus.
pub fn hide_overlay(win: &WebviewWindow) {
    RESCUE_EXPANDED.store(false, Ordering::Release);
    OPTION_TEMP_UNLOCKED.store(false, Ordering::Release);

    #[cfg(target_os = "macos")]
    {
        let win_clone = win.clone();
        let _ = win.run_on_main_thread(move || {
            use objc2_app_kit::NSWindow;
            if let Ok(ptr) = win_clone.ns_window() {
                if ptr.is_null() {
                    return;
                }
                // SAFETY: Running on the macOS main thread with a live Tauri NSWindow pointer.
                let ns_win = unsafe { &*(ptr as *const NSWindow) };
                ns_win.orderOut(None);
            }
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = win.hide();
    }
}

/// Toggle click-through lock on the overlay synchronously on the macOS main thread.
pub fn set_overlay_locked_native(win: &WebviewWindow, locked: bool) {
    let _ = win.set_focusable(!locked);

    #[cfg(target_os = "macos")]
    {
        let win_clone = win.clone();
        let _ = win.run_on_main_thread(move || {
            use objc2_app_kit::NSWindow;
            if let Ok(ptr) = win_clone.ns_window() {
                if ptr.is_null() {
                    return;
                }
                // SAFETY: Running on the macOS main thread with a live Tauri NSWindow pointer.
                let ns_win = unsafe { &*(ptr as *const NSWindow) };
                ns_win.setIgnoresMouseEvents(locked);
            }
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = win.set_ignore_cursor_events(locked);
    }
}

/// Reliably unminimize, unhide, raise, and focus the `main` window on macOS Dock click.
pub fn bring_main_window_to_front(app: &AppHandle) {
    let Some(main) = app.get_webview_window("main") else {
        return;
    };

    #[cfg(target_os = "macos")]
    {
        let main_clone = main.clone();
        let _ = main.run_on_main_thread(move || {
            use objc2::MainThreadMarker;
            use objc2_app_kit::{NSApplication, NSWindow};

            if let Some(mtm) = MainThreadMarker::new() {
                let ns_app = NSApplication::sharedApplication(mtm);
                ns_app.unhide(None);
                #[allow(deprecated)]
                ns_app.activateIgnoringOtherApps(true);
            }
            if let Ok(ptr) = main_clone.ns_window() {
                if !ptr.is_null() {
                    // SAFETY: Running on the macOS main thread with a live Tauri NSWindow pointer.
                    let ns_win = unsafe { &*(ptr as *const NSWindow) };
                    if ns_win.isMiniaturized() {
                        ns_win.deminiaturize(None);
                    }
                    ns_win.makeKeyAndOrderFront(None);
                }
            }
        });
    }

    let _ = main.unminimize();
    let _ = main.show();
    let _ = main.set_focus();
}

// ---------- Zero-TCC Option-key monitor (`CGEventSourceFlagsState` / `CGEventSourceKeyState`) ----------

#[cfg(target_os = "macos")]
pub fn spawn_option_key_monitor(state: Arc<AppState>) {
    const K_CG_EVENT_SOURCE_STATE_COMBINED_SESSION: i32 = 0;
    const K_CG_EVENT_FLAG_MASK_LEFT_ALTERNATE: u64 = 0x0000_0020; // NX_DEVICELALTKEYMASK
    const K_CG_EVENT_FLAG_MASK_RIGHT_ALTERNATE: u64 = 0x0000_0040; // NX_DEVICERALTKEYMASK
    const K_CG_EVENT_FLAG_MASK_ALTERNATE: u64 = 0x0008_0000;
    const K_VK_LEFT_OPTION: u16 = 58; // kVK_Option

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventSourceFlagsState(state_id: i32) -> u64;
        fn CGEventSourceKeyState(state_id: i32, key: u16) -> bool;
    }

    tauri::async_runtime::spawn(async move {
        let mut last_held = false;
        loop {
            let overlay_active = settings::read_overlay_mode() != "off";
            if !overlay_active {
                if last_held {
                    last_held = false;
                    OPTION_TEMP_UNLOCKED.store(false, Ordering::Release);
                    state.emit_overlay("hud:option_held", json!({ "held": false }));
                }
                tokio::time::sleep(Duration::from_millis(500)).await;
                continue;
            }

            // Use LEFT Option specifically so holding Right Option for Dutchie Flow PTT never unlocks overlay!
            // SAFETY: Pure read-only CoreGraphics modifier-flag query (zero TCC required).
            let flags = unsafe { CGEventSourceFlagsState(K_CG_EVENT_SOURCE_STATE_COMBINED_SESSION) };
            let left_key = unsafe { CGEventSourceKeyState(K_CG_EVENT_SOURCE_STATE_COMBINED_SESSION, K_VK_LEFT_OPTION) };
            let only_right = (flags & K_CG_EVENT_FLAG_MASK_RIGHT_ALTERNATE) != 0
                && (flags & K_CG_EVENT_FLAG_MASK_LEFT_ALTERNATE) == 0
                && !left_key;
            let held = left_key
                || ((flags & K_CG_EVENT_FLAG_MASK_LEFT_ALTERNATE) != 0)
                || (((flags & K_CG_EVENT_FLAG_MASK_ALTERNATE) != 0) && !only_right);

            if held != last_held {
                last_held = held;
                OPTION_TEMP_UNLOCKED.store(held, Ordering::Release);
                if let Some(win) = state.app_handle.get_webview_window("overlay") {
                    if settings::read_overlay_locked() && !RESCUE_EXPANDED.load(Ordering::Acquire) {
                        set_overlay_locked_native(&win, !held);
                    }
                }
                state.emit_overlay("hud:option_held", json!({ "held": held }));
            }

            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    });
}

#[cfg(not(target_os = "macos"))]
pub fn spawn_option_key_monitor(_state: Arc<AppState>) {}

// ---------- Dutchie Flow v2.2: Frontmost App, Accessibility, Clipboard Paste, Dictation Pill & Right-Option PTT ----------

#[derive(Debug, Clone, Default)]
pub struct FrontmostApp {
    pub bundle_id: String,
    pub name: String,
}

#[cfg(target_os = "macos")]
pub fn frontmost_app() -> FrontmostApp {
    use std::ffi::{c_char, CStr};
    use objc2::rc::autoreleasepool;
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};

    autoreleasepool(|_| {
        // SAFETY: NSWorkspace.sharedWorkspace.frontmostApplication is read-only AppKit metadata (zero TCC).
        unsafe {
            let ws: *mut AnyObject = msg_send![class!(NSWorkspace), sharedWorkspace];
            if ws.is_null() {
                return FrontmostApp::default();
            }
            let app: *mut AnyObject = msg_send![ws, frontmostApplication];
            if app.is_null() {
                return FrontmostApp::default();
            }
            let ns_bundle: *mut AnyObject = msg_send![app, bundleIdentifier];
            let ns_name: *mut AnyObject = msg_send![app, localizedName];
            let bundle_id = if !ns_bundle.is_null() {
                let p: *const c_char = msg_send![ns_bundle, UTF8String];
                if !p.is_null() {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            let name = if !ns_name.is_null() {
                let p: *const c_char = msg_send![ns_name, UTF8String];
                if !p.is_null() {
                    CStr::from_ptr(p).to_string_lossy().into_owned()
                } else {
                    String::new()
                }
            } else {
                String::new()
            };
            FrontmostApp { bundle_id, name }
        }
    })
}

#[cfg(not(target_os = "macos"))]
pub fn frontmost_app() -> FrontmostApp {
    FrontmostApp::default()
}

/// Check macOS Accessibility permission WITHOUT triggering any TCC prompt.
#[cfg(target_os = "macos")]
pub fn is_accessibility_trusted() -> bool {
    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrusted() -> bool;
    }
    // SAFETY: Read-only TCC status query.
    unsafe { AXIsProcessTrusted() }
}

#[cfg(not(target_os = "macos"))]
pub fn is_accessibility_trusted() -> bool {
    false
}

/// Trigger the macOS Accessibility permission prompt. Call ONLY on explicit user button click!
#[cfg(target_os = "macos")]
pub fn request_accessibility_prompt() -> bool {
    use std::ffi::c_void;

    #[link(name = "ApplicationServices", kind = "framework")]
    extern "C" {
        fn AXIsProcessTrustedWithOptions(options: *const c_void) -> bool;
        static kAXTrustedCheckOptionPrompt: *const c_void;
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFDictionaryCreate(
            allocator: *const c_void,
            keys: *const *const c_void,
            values: *const *const c_void,
            num_values: isize,
            key_callbacks: *const c_void,
            value_callbacks: *const c_void,
        ) -> *const c_void;
        fn CFRelease(cf: *const c_void);
        static kCFBooleanTrue: *const c_void;
        static kCFTypeDictionaryKeyCallBacks: u8;
        static kCFTypeDictionaryValueCallBacks: u8;
    }

    // SAFETY: Standard CFDictionary containing {kAXTrustedCheckOptionPrompt: true}.
    unsafe {
        let keys = [kAXTrustedCheckOptionPrompt];
        let vals = [kCFBooleanTrue];
        let dict = CFDictionaryCreate(
            std::ptr::null(),
            keys.as_ptr(),
            vals.as_ptr(),
            1,
            (&kCFTypeDictionaryKeyCallBacks as *const u8).cast::<c_void>(),
            (&kCFTypeDictionaryValueCallBacks as *const u8).cast::<c_void>(),
        );
        if dict.is_null() {
            return is_accessibility_trusted();
        }
        let trusted = AXIsProcessTrustedWithOptions(dict);
        CFRelease(dict);
        trusted
    }
}

#[cfg(not(target_os = "macos"))]
pub fn request_accessibility_prompt() -> bool {
    false
}

/// Open System Settings -> Privacy & Security -> Accessibility.
pub fn open_accessibility_settings() {
    #[cfg(target_os = "macos")]
    {
        let _ = std::process::Command::new("open")
            .arg("x-apple.systempreferences:com.apple.preference.security?Privacy_Accessibility")
            .spawn();
    }
}

#[cfg(target_os = "macos")]
unsafe fn nsstring_from_str(s: &str) -> *mut objc2::runtime::AnyObject {
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};

    let alloc: *mut AnyObject = msg_send![class!(NSString), alloc];
    msg_send![
        alloc,
        initWithBytes: s.as_ptr(),
        length: s.len(),
        encoding: 4usize // NSUTF8StringEncoding
    ]
}

#[cfg(target_os = "macos")]
unsafe fn snapshot_pasteboard(pb: *mut objc2::runtime::AnyObject) -> Vec<Vec<(String, Vec<u8>)>> {
    use std::ffi::{c_char, CStr};
    use objc2::runtime::AnyObject;
    use objc2::msg_send;

    let mut saved = Vec::new();
    let items: *mut AnyObject = msg_send![pb, pasteboardItems];
    if items.is_null() {
        return saved;
    }
    let item_count: usize = msg_send![items, count];
    for i in 0..item_count {
        let item: *mut AnyObject = msg_send![items, objectAtIndex: i];
        if item.is_null() {
            continue;
        }
        let types: *mut AnyObject = msg_send![item, types];
        if types.is_null() {
            continue;
        }
        let type_count: usize = msg_send![types, count];
        let mut entries = Vec::new();
        for j in 0..type_count {
            let uti: *mut AnyObject = msg_send![types, objectAtIndex: j];
            if uti.is_null() {
                continue;
            }
            let data: *mut AnyObject = msg_send![item, dataForType: uti];
            if data.is_null() {
                continue;
            }
            let utf8: *const c_char = msg_send![uti, UTF8String];
            if utf8.is_null() {
                continue;
            }
            let uti_str = CStr::from_ptr(utf8).to_string_lossy().into_owned();
            let len: usize = msg_send![data, length];
            let ptr: *const u8 = msg_send![data, bytes];
            let bytes = if len > 0 && !ptr.is_null() {
                std::slice::from_raw_parts(ptr, len).to_vec()
            } else {
                Vec::new()
            };
            entries.push((uti_str, bytes));
        }
        if !entries.is_empty() {
            saved.push(entries);
        }
    }
    saved
}

#[cfg(target_os = "macos")]
unsafe fn restore_pasteboard(pb: *mut objc2::runtime::AnyObject, saved: Vec<Vec<(String, Vec<u8>)>>) {
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};

    let _: isize = msg_send![pb, clearContents];
    if saved.is_empty() {
        return;
    }
    let arr: *mut AnyObject = msg_send![class!(NSMutableArray), arrayWithCapacity: saved.len()];
    if arr.is_null() {
        return;
    }
    for item_entries in saved {
        let pb_item_alloc: *mut AnyObject = msg_send![class!(NSPasteboardItem), alloc];
        let pb_item: *mut AnyObject = msg_send![pb_item_alloc, init];
        if pb_item.is_null() {
            continue;
        }
        for (uti, bytes) in item_entries {
            let ns_uti = nsstring_from_str(&uti);
            let ns_data: *mut AnyObject = msg_send![
                class!(NSData),
                dataWithBytes: bytes.as_ptr(),
                length: bytes.len()
            ];
            if !ns_uti.is_null() && !ns_data.is_null() {
                let _: bool = msg_send![pb_item, setData: ns_data, forType: ns_uti];
            }
            if !ns_uti.is_null() {
                let _: () = msg_send![ns_uti, release];
            }
        }
        let _: () = msg_send![arr, addObject: pb_item];
        let _: () = msg_send![pb_item, release];
    }
    let _: bool = msg_send![pb, writeObjects: arr];
}

/// Copy `text` into the macOS pasteboard and paste via synthetic `⌘V` if Accessibility is trusted.
/// Preserves and restores all prior pasteboard items ~180 ms later (only if clipboard hasn't changed).
/// Returns `Ok(true)` if pasted via `⌘V`, or `Ok(false)` if left on clipboard (Accessibility needed).
#[cfg(target_os = "macos")]
pub fn paste_text_via_clipboard(text: &str) -> Result<bool, String> {
    use std::ffi::c_void;
    use objc2::rc::autoreleasepool;
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};

    if text.is_empty() {
        return Ok(true);
    }

    let trusted = is_accessibility_trusted();
    let (saved, my_change_count) = autoreleasepool(|_| {
        // SAFETY: Valid AppKit NSPasteboard operations inside an autorelease pool.
        unsafe {
            let pb: *mut AnyObject = msg_send![class!(NSPasteboard), generalPasteboard];
            if pb.is_null() {
                return Err("NSPasteboard unavailable".to_string());
            }
            let saved = if trusted {
                snapshot_pasteboard(pb)
            } else {
                Vec::new()
            };
            let _: isize = msg_send![pb, clearContents];
            let ns_text = nsstring_from_str(text);
            let ns_type = nsstring_from_str("public.utf8-plain-text");
            let ok: bool = msg_send![pb, setString: ns_text, forType: ns_type];
            let _: () = msg_send![ns_text, release];
            let _: () = msg_send![ns_type, release];
            if !ok {
                return Err("Failed writing text to pasteboard".to_string());
            }
            let change_count: isize = msg_send![pb, changeCount];
            Ok((saved, change_count))
        }
    })?;

    if !trusted {
        return Ok(false);
    }

    // Small settle delay so target app registers the updated pasteboard.
    std::thread::sleep(Duration::from_millis(25));

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventCreateKeyboardEvent(
            source: *const c_void,
            virtual_key: u16,
            key_down: bool,
        ) -> *mut c_void;
        fn CGEventSetFlags(event: *mut c_void, flags: u64);
        fn CGEventPost(tap: u32, event: *mut c_void);
    }
    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(cf: *const c_void);
    }

    const K_VK_ANSI_V: u16 = 9;
    const K_CG_EVENT_FLAG_MASK_COMMAND: u64 = 0x0010_0000;
    const K_CG_HID_EVENT_TAP: u32 = 0;

    // SAFETY: Creating and posting standard Cmd+V key events with Accessibility verified.
    unsafe {
        let down = CGEventCreateKeyboardEvent(std::ptr::null(), K_VK_ANSI_V, true);
        let up = CGEventCreateKeyboardEvent(std::ptr::null(), K_VK_ANSI_V, false);
        if down.is_null() || up.is_null() {
            if !down.is_null() {
                CFRelease(down);
            }
            if !up.is_null() {
                CFRelease(up);
            }
            return Ok(false);
        }
        CGEventSetFlags(down, K_CG_EVENT_FLAG_MASK_COMMAND);
        CGEventSetFlags(up, K_CG_EVENT_FLAG_MASK_COMMAND);
        CGEventPost(K_CG_HID_EVENT_TAP, down);
        std::thread::sleep(Duration::from_millis(12));
        CGEventPost(K_CG_HID_EVENT_TAP, up);
        CFRelease(down);
        CFRelease(up);
    }

    // Restore original clipboard asynchronously after the target app finishes reading Cmd+V,
    // ONLY if nothing else modified the clipboard in the meantime.
    std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(180));
        autoreleasepool(|_| {
            // SAFETY: Valid AppKit NSPasteboard restore inside an autorelease pool.
            unsafe {
                let pb: *mut AnyObject = msg_send![class!(NSPasteboard), generalPasteboard];
                if pb.is_null() {
                    return;
                }
                let cur: isize = msg_send![pb, changeCount];
                if cur == my_change_count {
                    restore_pasteboard(pb, saved);
                }
            }
        });
    });

    Ok(true)
}

#[cfg(not(target_os = "macos"))]
pub fn paste_text_via_clipboard(_text: &str) -> Result<bool, String> {
    Ok(false)
}

fn target_monitor_for_cursor(app: &AppHandle) -> Option<LogicalRect> {
    let (rects, primary) = monitor_rects(app);
    #[cfg(target_os = "macos")]
    {
        use std::ffi::c_void;
        #[repr(C)]
        struct CGPoint {
            x: f64,
            y: f64,
        }
        #[link(name = "CoreGraphics", kind = "framework")]
        extern "C" {
            fn CGEventCreate(source: *const c_void) -> *mut c_void;
            fn CGEventGetLocation(event: *const c_void) -> CGPoint;
        }
        #[link(name = "CoreFoundation", kind = "framework")]
        extern "C" {
            fn CFRelease(cf: *const c_void);
        }
        // SAFETY: Read-only CoreGraphics cursor position lookup (zero TCC).
        let pt = unsafe {
            let ev = CGEventCreate(std::ptr::null());
            if ev.is_null() {
                None
            } else {
                let p = CGEventGetLocation(ev);
                CFRelease(ev);
                Some(p)
            }
        };
        if let Some(p) = pt {
            if let Some(m) = rects
                .iter()
                .find(|m| p.x >= m.x && p.x < m.x + m.w && p.y >= m.y && p.y < m.y + m.h)
            {
                return Some(*m);
            }
        }
    }
    primary
}

/// Show the tiny non-activating Dutchie Flow dictation pill bottom-center above the Dock,
/// hidden from screen shares (`NSWindowSharingType::None`) and click-through.
pub fn show_dictation_pill(app: &AppHandle) {
    const PILL_W: f64 = 340.0;
    const PILL_H: f64 = 56.0;
    const PILL_BOTTOM_MARGIN: f64 = 84.0;

    let Some(win) = app.get_webview_window("dictation") else {
        tracing::warn!("dictation pill window not found");
        return;
    };
    if let Some(mon) = target_monitor_for_cursor(app) {
        let x = mon.x + (mon.w - PILL_W) * 0.5;
        let y = (mon.y + mon.h - PILL_H - PILL_BOTTOM_MARGIN).max(mon.y + 24.0);
        let _ = win.set_position(LogicalPosition::new(x, y));
        let _ = win.set_size(LogicalSize::new(PILL_W, PILL_H));
    }
    let _ = win.set_focusable(false);
    let _ = win.show();

    #[cfg(target_os = "macos")]
    {
        let win_clone = win.clone();
        let _ = win.run_on_main_thread(move || {
            use objc2_app_kit::{
                NSStatusWindowLevel, NSWindow, NSWindowAnimationBehavior,
                NSWindowCollectionBehavior, NSWindowSharingType,
            };
            if let Ok(ptr) = win_clone.ns_window() {
                if ptr.is_null() {
                    return;
                }
                // SAFETY: Running on macOS main thread with live Tauri NSWindow pointer.
                let ns_win = unsafe { &*(ptr as *const NSWindow) };
                ns_win.setLevel(NSStatusWindowLevel);
                ns_win.setCollectionBehavior(
                    NSWindowCollectionBehavior::CanJoinAllSpaces
                        | NSWindowCollectionBehavior::FullScreenAuxiliary
                        | NSWindowCollectionBehavior::Stationary
                        | NSWindowCollectionBehavior::IgnoresCycle,
                );
                ns_win.setHidesOnDeactivate(false);
                ns_win.setHasShadow(false);
                ns_win.setMovableByWindowBackground(false);
                ns_win.setAnimationBehavior(NSWindowAnimationBehavior::None);
                ns_win.setAlphaValue(1.0);
                ns_win.setIgnoresMouseEvents(true);
                ns_win.setSharingType(NSWindowSharingType(0)); // Always hidden from screen shares.
                ns_win.orderFrontRegardless();
            }
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = win.set_always_on_top(true);
        let _ = win.set_ignore_cursor_events(true);
        let _ = win.show();
    }
}

/// Hide the Dutchie Flow dictation pill cleanly without stealing focus.
pub fn hide_dictation_pill(app: &AppHandle) {
    let Some(win) = app.get_webview_window("dictation") else {
        return;
    };
    hide_overlay(&win);
}

/// Zero-TCC Right-Option push-to-talk monitor (`kVK_RightOption = 61` / `NX_DEVICERALTKEYMASK = 0x40`)
/// reading hardware state via `kCGEventSourceStateHIDSystemState (1)`.
/// Ignores chords containing Cmd/Ctrl/Shift and requires a 70 ms hold before firing (cuts start-clip
/// while still ignoring stray quick taps) with a snappy 50 ms release debounce.
#[cfg(target_os = "macos")]
pub fn spawn_dictation_ptt_monitor(
    _state: Arc<AppState>,
    on_change: Arc<dyn Fn(bool) + Send + Sync>,
) {
    use std::time::Instant;

    const K_CG_EVENT_SOURCE_STATE_HID_SYSTEM: i32 = 1;
    const K_VK_RIGHT_OPTION: u16 = 61; // kVK_RightOption (0x3D)
    const NX_DEVICERALTKEYMASK: u64 = 0x0000_0040;
    const CHORD_MASKS: u64 = 0x0010_0000 | 0x0004_0000 | 0x0002_0000; // Cmd | Ctrl | Shift
    const HOLD_DEBOUNCE: Duration = Duration::from_millis(70);
    const RELEASE_DEBOUNCE: Duration = Duration::from_millis(50);

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGEventSourceFlagsState(state_id: i32) -> u64;
        fn CGEventSourceKeyState(state_id: i32, key: u16) -> bool;
    }

    tauri::async_runtime::spawn(async move {
        let mut active = false;
        let mut down_since: Option<Instant> = None;
        let mut up_since: Option<Instant> = None;

        loop {
            let enabled = settings::read_dictation_enabled();
            let trigger = settings::read_dictation_trigger();
            let ptt_enabled = enabled && matches!(trigger.as_str(), "right_option" | "both");

            if !ptt_enabled {
                if active {
                    active = false;
                    tracing::info!(held = false, "dictation right-option edge");
                    on_change(false);
                }
                down_since = None;
                up_since = None;
                tokio::time::sleep(Duration::from_millis(500)).await;
                continue;
            }

            // SAFETY: Pure read-only CoreGraphics hardware HID key/modifier queries (zero TCC required).
            let flags = unsafe { CGEventSourceFlagsState(K_CG_EVENT_SOURCE_STATE_HID_SYSTEM) };
            let r_key = unsafe {
                CGEventSourceKeyState(K_CG_EVENT_SOURCE_STATE_HID_SYSTEM, K_VK_RIGHT_OPTION)
            };
            let has_chord = (flags & CHORD_MASKS) != 0;
            let raw_down = (r_key || (flags & NX_DEVICERALTKEYMASK) != 0) && !has_chord;

            if raw_down {
                up_since = None;
                if !active {
                    let start = *down_since.get_or_insert_with(Instant::now);
                    if start.elapsed() >= HOLD_DEBOUNCE {
                        active = true;
                        tracing::info!(held = true, "dictation right-option edge");
                        on_change(true);
                    }
                }
            } else {
                down_since = None;
                if active {
                    let start = *up_since.get_or_insert_with(Instant::now);
                    if start.elapsed() >= RELEASE_DEBOUNCE {
                        active = false;
                        tracing::info!(held = false, "dictation right-option edge");
                        on_change(false);
                    }
                }
            }

            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    });
}

#[cfg(not(target_os = "macos"))]
pub fn spawn_dictation_ptt_monitor(
    _state: Arc<AppState>,
    _on_change: Arc<dyn Fn(bool) + Send + Sync>,
) {
}

// ---------- Synthesized In-Memory Tactile Wooden Knock Cue (`v2.2.2`) ----------

fn build_knock_wav(is_start: bool) -> Vec<u8> {
    const SR: u32 = 44_100;
    const DURATION_MS: usize = 24;
    let num_samples: usize = (SR as usize * DURATION_MS) / 1000; // 1058 samples (~24 ms)

    let (f_start, f_end, tau_s, pitch_tau_s, peak, harm_mix, harm_ratio) = if is_start {
        (520.0f64, 210.0f64, 0.0055f64, 0.0060f64, 0.35f64, 0.18f64, 2.08f64)
    } else {
        (360.0f64, 150.0f64, 0.0065f64, 0.0070f64, 0.28f64, 0.14f64, 2.04f64)
    };

    let attack_s = 0.0015f64;
    let tail_taper_samples = (SR as usize * 2) / 1000; // 2 ms clean zero-fade tail
    let mut phase = 0.0f64;
    let mut phase_h = 0.0f64;
    let two_pi = std::f64::consts::TAU;

    let mut samples = Vec::with_capacity(num_samples);
    for i in 0..num_samples {
        let t = i as f64 / SR as f64;
        let freq = f_end + (f_start - f_end) * (-t / pitch_tau_s).exp();
        phase += two_pi * freq / SR as f64;
        phase_h += two_pi * (freq * harm_ratio) / SR as f64;

        let attack = if t < attack_s {
            (0.5 * std::f64::consts::PI * (t / attack_s)).sin()
        } else {
            1.0
        };
        let decay = (-t / tau_s).exp();
        let rem = num_samples.saturating_sub(i);
        let tail = if rem <= tail_taper_samples {
            (rem.saturating_sub(1)) as f64 / tail_taper_samples as f64
        } else {
            1.0
        };

        let body = (1.0 - harm_mix) * phase.sin() + harm_mix * phase_h.sin();
        let val = (body * attack * decay * tail * peak).clamp(-0.98, 0.98);
        samples.push((val * i16::MAX as f64).round() as i16);
    }

    let data_len = (samples.len() * 2) as u32;
    let mut wav = Vec::with_capacity(44 + data_len as usize);
    wav.extend_from_slice(b"RIFF");
    wav.extend_from_slice(&(36 + data_len).to_le_bytes());
    wav.extend_from_slice(b"WAVE");
    wav.extend_from_slice(b"fmt ");
    wav.extend_from_slice(&16u32.to_le_bytes()); // PCM chunk size
    wav.extend_from_slice(&1u16.to_le_bytes()); // PCM format
    wav.extend_from_slice(&1u16.to_le_bytes()); // mono
    wav.extend_from_slice(&SR.to_le_bytes());
    wav.extend_from_slice(&(SR * 2).to_le_bytes()); // byte rate
    wav.extend_from_slice(&2u16.to_le_bytes()); // block align
    wav.extend_from_slice(&16u16.to_le_bytes()); // bits per sample
    wav.extend_from_slice(b"data");
    wav.extend_from_slice(&data_len.to_le_bytes());
    for s in samples {
        wav.extend_from_slice(&s.to_le_bytes());
    }
    wav
}

/// Play a tiny, subtle synthesized wooden knock on dictation start (`true`) or release (`false`).
/// Non-blocking, zero asset files, zero subprocesses, zero extra crates.
#[cfg(target_os = "macos")]
pub fn play_dictation_cue(is_start: bool) {
    static START_WAV: OnceLock<Vec<u8>> = OnceLock::new();
    static STOP_WAV: OnceLock<Vec<u8>> = OnceLock::new();

    let wav: &'static [u8] = if is_start {
        START_WAV.get_or_init(|| build_knock_wav(true))
    } else {
        STOP_WAV.get_or_init(|| build_knock_wav(false))
    };
    let vol: f32 = if is_start { 0.28 } else { 0.24 };

    let _ = std::thread::Builder::new()
        .name("dictation-cue".into())
        .spawn(move || {
            use objc2::rc::autoreleasepool;
            use objc2::runtime::AnyObject;
            use objc2::{class, msg_send};

            autoreleasepool(|_| {
                // SAFETY: Valid AppKit NSData + NSSound lifecycle; keeps NSSound retained
                // across playback duration so CoreAudio never cuts off the 24 ms knock.
                unsafe {
                    let data: *mut AnyObject = msg_send![
                        class!(NSData),
                        dataWithBytes: wav.as_ptr(),
                        length: wav.len()
                    ];
                    if data.is_null() {
                        return;
                    }
                    let alloc: *mut AnyObject = msg_send![class!(NSSound), alloc];
                    let sound: *mut AnyObject = msg_send![alloc, initWithData: data];
                    if sound.is_null() {
                        return;
                    }
                    let _: () = msg_send![sound, setVolume: vol];
                    let started: bool = msg_send![sound, play];
                    if started {
                        std::thread::sleep(Duration::from_millis(90));
                    }
                    let _: () = msg_send![sound, release];
                }
            });
        });
}

#[cfg(not(target_os = "macos"))]
pub fn play_dictation_cue(_is_start: bool) {}

// ---------- macOS System Sleep Observer (`IORegisterForSystemPower`) ----------

#[cfg(target_os = "macos")]
pub fn register_sleep_observer(state: Arc<AppState>) {
    use std::ffi::c_void;

    if SLEEP_OBSERVER_STARTED.swap(true, Ordering::AcqRel) {
        return;
    }

    type IoConnect = u32;
    type IoObject = u32;
    type IONotificationPortRef = *mut c_void;
    type CFRunLoopSourceRef = *mut c_void;
    type CFRunLoopRef = *mut c_void;
    type CFStringRef = *const c_void;
    type IoServiceInterestCallback = extern "C" fn(
        refcon: *mut c_void,
        service: IoObject,
        message_type: u32,
        message_argument: *mut c_void,
    );

    const K_IO_MESSAGE_CAN_SYSTEM_SLEEP: u32 = 0xe000_0270;
    const K_IO_MESSAGE_SYSTEM_WILL_SLEEP: u32 = 0xe000_0280;

    #[link(name = "IOKit", kind = "framework")]
    extern "C" {
        fn IORegisterForSystemPower(
            refcon: *mut c_void,
            the_port_ref: *mut IONotificationPortRef,
            callback: IoServiceInterestCallback,
            notifier: *mut IoObject,
        ) -> IoConnect;
        fn IONotificationPortGetRunLoopSource(notify: IONotificationPortRef) -> CFRunLoopSourceRef;
        fn IOAllowPowerChange(kernel_port: IoConnect, notification_id: isize) -> i32;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRunLoopGetCurrent() -> CFRunLoopRef;
        fn CFRunLoopAddSource(rl: CFRunLoopRef, source: CFRunLoopSourceRef, mode: CFStringRef);
        fn CFRunLoopRun();
        static kCFRunLoopDefaultMode: CFStringRef;
    }

    struct SleepCtx {
        state: Arc<AppState>,
        root_port: IoConnect,
    }

    extern "C" fn power_callback(
        refcon: *mut c_void,
        _service: IoObject,
        message_type: u32,
        message_argument: *mut c_void,
    ) {
        if refcon.is_null() {
            return;
        }
        // SAFETY: `refcon` points to leaked static-lifetime `SleepCtx` owned by the observer thread.
        let ctx = unsafe { &*(refcon as *const SleepCtx) };
        let notif_id = message_argument as isize;

        match message_type {
            K_IO_MESSAGE_CAN_SYSTEM_SLEEP => {
                // SAFETY: Valid kernel port and notification ID from IOKit callback.
                unsafe {
                    let _ = IOAllowPowerChange(ctx.root_port, notif_id);
                }
            }
            K_IO_MESSAGE_SYSTEM_WILL_SLEEP => {
                tracing::info!("macOS system will sleep — requesting clean recording stop");
                ctx.state.request_sleep_stop();
                // SAFETY: Acknowledge immediately so macOS never blocks lid-close/sleep.
                unsafe {
                    let _ = IOAllowPowerChange(ctx.root_port, notif_id);
                }
            }
            _ => {}
        }
    }

    let _ = std::thread::Builder::new()
        .name("macos-sleep-observer".into())
        .spawn(move || {
            let ctx = Box::into_raw(Box::new(SleepCtx {
                state,
                root_port: 0,
            }));
            let mut notify_port: IONotificationPortRef = std::ptr::null_mut();
            let mut notifier: IoObject = 0;

            // SAFETY: Valid pointers passed to IOKit power registration on a dedicated CFRunLoop thread.
            let root_port = unsafe {
                IORegisterForSystemPower(
                    ctx.cast::<c_void>(),
                    &mut notify_port,
                    power_callback,
                    &mut notifier,
                )
            };
            if root_port == 0 || notify_port.is_null() {
                tracing::warn!("IORegisterForSystemPower failed");
                // SAFETY: Clean up unused heap allocation since callback will never fire.
                unsafe {
                    drop(Box::from_raw(ctx));
                }
                return;
            }
            // SAFETY: Single-threaded initialization before starting CFRunLoop.
            unsafe {
                (*ctx).root_port = root_port;
                let source = IONotificationPortGetRunLoopSource(notify_port);
                if !source.is_null() {
                    CFRunLoopAddSource(CFRunLoopGetCurrent(), source, kCFRunLoopDefaultMode);
                    CFRunLoopRun();
                }
            }
        });
}

#[cfg(not(target_os = "macos"))]
pub fn register_sleep_observer(_state: Arc<AppState>) {}

// ---------- Power, Available Memory, Thermal & Time Machine Helpers ----------

/// Returns `true` when connected to AC power (or on desktop Macs without a battery).
#[cfg(target_os = "macos")]
pub fn is_ac_power() -> bool {
    use std::ffi::{c_char, c_void, CStr};

    #[link(name = "IOKit", kind = "framework")]
    extern "C" {
        fn IOPSCopyPowerSourcesInfo() -> *const c_void;
        fn IOPSGetProvidingPowerSourceType(snapshot: *const c_void) -> *const c_void;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFRelease(cf: *const c_void);
        fn CFStringGetCStringPtr(the_string: *const c_void, encoding: u32) -> *const c_char;
        fn CFStringGetCString(
            the_string: *const c_void,
            buffer: *mut c_char,
            buffer_size: isize,
            encoding: u32,
        ) -> bool;
    }

    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    // SAFETY: Standard CoreFoundation ownership — release snapshot returned by IOPSCopyPowerSourcesInfo.
    unsafe {
        let info = IOPSCopyPowerSourcesInfo();
        if info.is_null() {
            return true;
        }
        let src_type = IOPSGetProvidingPowerSourceType(info);
        let mut is_ac = true;
        if !src_type.is_null() {
            let ptr = CFStringGetCStringPtr(src_type, K_CF_STRING_ENCODING_UTF8);
            if !ptr.is_null() {
                if let Ok(s) = CStr::from_ptr(ptr).to_str() {
                    is_ac = s == "AC Power";
                }
            } else {
                let mut buf = [0u8; 64];
                if CFStringGetCString(
                    src_type,
                    buf.as_mut_ptr().cast::<c_char>(),
                    buf.len() as isize,
                    K_CF_STRING_ENCODING_UTF8,
                ) {
                    if let Ok(s) = CStr::from_ptr(buf.as_ptr().cast::<c_char>()).to_str() {
                        is_ac = s == "AC Power";
                    }
                }
            }
        }
        CFRelease(info);
        is_ac
    }
}

#[cfg(not(target_os = "macos"))]
pub fn is_ac_power() -> bool {
    true
}

/// Returns approximate available RAM (`free + inactive + purgeable`) in MiB via Mach `host_statistics64`.
#[cfg(target_os = "macos")]
pub fn available_memory_mb() -> u64 {
    #[repr(C)]
    #[derive(Default)]
    struct VmStatistics64 {
        free_count: u32,
        active_count: u32,
        inactive_count: u32,
        wire_count: u32,
        zero_fill_count: u64,
        reactivations: u64,
        pageins: u64,
        pageouts: u64,
        faults: u64,
        cow_faults: u64,
        lookups: u64,
        hits: u64,
        purges: u64,
        purgeable_count: u32,
        speculative_count: u32,
        decompressions: u64,
        compressions: u64,
        swapins: u64,
        swapouts: u64,
        compressor_page_count: u32,
        throttled_count: u32,
        external_page_count: u32,
        internal_page_count: u32,
        total_uncompressed_pages_in_compressor: u64,
    }

    const HOST_VM_INFO64: i32 = 4;
    const HOST_VM_INFO64_COUNT: u32 =
        (std::mem::size_of::<VmStatistics64>() / std::mem::size_of::<u32>()) as u32;

    extern "C" {
        fn mach_host_self() -> u32;
        fn host_page_size(host: u32, out_page_size: *mut usize) -> i32;
        fn host_statistics64(
            host_priv: u32,
            flavor: i32,
            host_info64_out: *mut i32,
            host_info64_out_cnt: *mut u32,
        ) -> i32;
    }

    // SAFETY: Properly sized stack struct passed to Mach kernel host_statistics64.
    unsafe {
        let host = mach_host_self();
        let mut page_size: usize = 16_384;
        let _ = host_page_size(host, &mut page_size);
        let mut vm = VmStatistics64::default();
        let mut count = HOST_VM_INFO64_COUNT;
        let kr = host_statistics64(
            host,
            HOST_VM_INFO64,
            (&mut vm as *mut VmStatistics64).cast::<i32>(),
            &mut count,
        );
        if kr != 0 {
            return 0;
        }
        // Note: `speculative_count` is already included in `free_count` on macOS.
        let avail_pages = vm.free_count as u64
            + vm.inactive_count as u64
            + vm.purgeable_count as u64;
        (avail_pages.saturating_mul(page_size as u64)) / (1024 * 1024)
    }
}

#[cfg(not(target_os = "macos"))]
pub fn available_memory_mb() -> u64 {
    0
}

/// Returns `"nominal" | "fair" | "serious" | "critical"` from `NSProcessInfo.processInfo.thermalState`.
#[cfg(target_os = "macos")]
pub fn thermal_level() -> String {
    use objc2::runtime::AnyObject;
    use objc2::{class, msg_send};

    // SAFETY: NSProcessInfo.processInfo.thermalState is thread-safe and returns NSInteger (0..=3).
    let state_val: isize = unsafe {
        let info: *mut AnyObject = msg_send![class!(NSProcessInfo), processInfo];
        if info.is_null() {
            0
        } else {
            msg_send![info, thermalState]
        }
    };
    match state_val {
        1 => "fair".to_string(),
        2 => "serious".to_string(),
        3 => "critical".to_string(),
        _ => "nominal".to_string(),
    }
}

#[cfg(not(target_os = "macos"))]
pub fn thermal_level() -> String {
    "nominal".to_string()
}

/// Mark a file or directory as excluded from macOS Time Machine backups via
/// `com.apple.metadata:com_apple_backup_excludeItem`.
#[cfg(target_os = "macos")]
pub fn exclude_from_backup(path: &Path) -> Result<()> {
    use std::ffi::{c_char, c_int, c_void, CString};
    use std::os::unix::ffi::OsStrExt;

    extern "C" {
        fn setxattr(
            path: *const c_char,
            name: *const c_char,
            value: *const c_void,
            size: usize,
            position: u32,
            options: c_int,
        ) -> c_int;
    }

    const XATTR_NAME: &[u8] = b"com.apple.metadata:com_apple_backup_excludeItem\0";
    // Canonical Apple plist recognized by tmutil / Time Machine backupd.
    const PLIST_VAL: &[u8] =
        b"<?xml version=\"1.0\" encoding=\"UTF-8\"?><plist version=\"1.0\"><string>com.apple.backupd</string></plist>";

    let c_path = CString::new(path.as_os_str().as_bytes())?;
    // SAFETY: Null-terminated UTF-8/FS path & attr name and valid static plist slice.
    let rc = unsafe {
        setxattr(
            c_path.as_ptr(),
            XATTR_NAME.as_ptr().cast::<c_char>(),
            PLIST_VAL.as_ptr().cast::<c_void>(),
            PLIST_VAL.len(),
            0,
            0,
        )
    };
    if rc != 0 {
        return Err(std::io::Error::last_os_error().into());
    }
    Ok(())
}

#[cfg(not(target_os = "macos"))]
pub fn exclude_from_backup(_path: &Path) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn power_memory_thermal_probes_work() {
        let _ = is_ac_power();
        let mem = available_memory_mb();
        let therm = thermal_level();
        assert!(mem > 0);
        assert!(matches!(
            therm.as_str(),
            "nominal" | "fair" | "serious" | "critical"
        ));
    }

    #[test]
    fn dictation_knock_wavs_are_valid_subtle_and_short() {
        fn inspect(wav: &[u8]) -> (usize, i16, i16, usize) {
            assert!(wav.len() > 44);
            assert_eq!(&wav[0..4], b"RIFF");
            assert_eq!(&wav[8..12], b"WAVE");
            assert_eq!(&wav[36..40], b"data");
            let data_len = u32::from_le_bytes([wav[40], wav[41], wav[42], wav[43]]) as usize;
            assert_eq!(data_len, wav.len() - 44);
            let samples: Vec<i16> = wav[44..]
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect();
            let peak = samples.iter().map(|s| s.saturating_abs()).max().unwrap_or(0);
            let last = samples.last().copied().unwrap_or(0);
            let zc = samples
                .windows(2)
                .filter(|w| (w[0] < 0 && w[1] >= 0) || (w[0] >= 0 && w[1] < 0))
                .count();
            (samples.len(), peak, last, zc)
        }

        let (n_start, peak_start, last_start, zc_start) = inspect(&build_knock_wav(true));
        let (n_stop, peak_stop, last_stop, zc_stop) = inspect(&build_knock_wav(false));

        assert!((1000..=1150).contains(&n_start)); // ~24 ms @ 44.1 kHz
        assert!((1000..=1150).contains(&n_stop));
        assert!(peak_start > 2_000 && peak_start < 15_000); // subtle, never clipping
        assert!(peak_stop > 1_500 && peak_stop < peak_start); // release gentler than start
        assert_eq!(last_start, 0);
        assert_eq!(last_stop, 0);
        assert!(zc_start > zc_stop); // start knock higher pitched than release knock
    }
}
