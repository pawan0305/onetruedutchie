//! Native macOS window lifecycle, Dock reopen activation, and floating subtitle overlay helpers.

use tauri::{AppHandle, LogicalPosition, LogicalSize, Manager, WebviewWindow};

use crate::settings;

const DEFAULT_OVERLAY_W: f64 = 900.0;
const DEFAULT_OVERLAY_H: f64 = 200.0;
const MIN_OVERLAY_W: f64 = 320.0;
const MIN_OVERLAY_H: f64 = 80.0;
const MAX_OVERLAY_W: f64 = 2400.0;
const MAX_OVERLAY_H: f64 = 900.0;
const BOTTOM_MARGIN: f64 = 72.0;

#[derive(Debug, Clone, Copy)]
struct LogicalRect {
    x: f64,
    y: f64,
    w: f64,
    h: f64,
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
        let h = DEFAULT_OVERLAY_H.min((m.h * 0.35).max(MIN_OVERLAY_H));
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

fn clamp_geometry(
    app: &AppHandle,
    saved: (Option<f64>, Option<f64>, Option<f64>, Option<f64>, bool),
) -> LogicalRect {
    let (rects, primary) = monitor_rects(app);
    let fallback = default_rect_for(primary);

    let (Some(mut x), Some(mut y), Some(mut w), Some(mut h), is_logical) = saved else {
        return fallback;
    };

    // Migrate legacy v1.0 physical coordinates on Retina displays so the overlay never
    // restores at 2x size or off-screen after upgrading.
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

    w = w.clamp(MIN_OVERLAY_W, MAX_OVERLAY_W);
    h = h.clamp(MIN_OVERLAY_H, MAX_OVERLAY_H);

    if rects.is_empty() {
        return LogicalRect { x, y, w, h };
    }

    let candidate = LogicalRect { x, y, w, h };
    // Pick the connected monitor with the largest intersection area (at least 80x40 logical px).
    let best_monitor = rects
        .iter()
        .filter_map(|m| {
            let (ix, iy) = intersection_area(candidate, *m);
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
    let clamped_h = h.clamp(MIN_OVERLAY_H, (mon.h * 0.70).max(MIN_OVERLAY_H));
    let max_x = (mon.x + mon.w - clamped_w).max(mon.x);
    let max_y = (mon.y + mon.h - clamped_h).max(mon.y);
    let clamped_x = x.clamp(mon.x, max_x);
    let clamped_y = y.clamp(mon.y, max_y);

    LogicalRect {
        x: clamped_x,
        y: clamped_y,
        w: clamped_w,
        h: clamped_h,
    }
}

/// Apply saved (or default) overlay position & size safely clamped to connected displays.
/// Sets position FIRST, then size, so mixed-DPI Retina + external monitor scale factors resolve accurately.
pub fn restore_overlay_geometry(app: &AppHandle, win: &WebviewWindow) {
    let saved = settings::read_overlay_geometry_logical();
    let rect = clamp_geometry(app, saved);
    let _ = win.set_position(LogicalPosition::new(rect.x, rect.y));
    let _ = win.set_size(LogicalSize::new(rect.w, rect.h));
}

/// Reset overlay to the centered bottom-of-primary-screen default and persist it.
pub fn reset_overlay_position(app: &AppHandle) -> Result<(), String> {
    let (_, primary) = monitor_rects(app);
    let rect = default_rect_for(primary);
    if let Some(win) = app.get_webview_window("overlay") {
        let _ = win.set_position(LogicalPosition::new(rect.x, rect.y));
        let _ = win.set_size(LogicalSize::new(rect.w, rect.h));
    }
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
    Ok(())
}

/// Read authoritative current logical overlay geometry (only when visible) and save if valid.
pub fn capture_and_save_overlay_geometry(app: &AppHandle) -> Result<(), String> {
    let Some(win) = app.get_webview_window("overlay") else {
        return Ok(());
    };
    if !win.is_visible().unwrap_or(false) {
        return Ok(());
    }
    let scale = win.scale_factor().unwrap_or(1.0).max(1.0);
    let pos = win
        .outer_position()
        .map_err(|e| e.to_string())?
        .to_logical::<f64>(scale);
    let size = win
        .outer_size()
        .map_err(|e| e.to_string())?
        .to_logical::<f64>(scale);

    if !pos.x.is_finite()
        || !pos.y.is_finite()
        || !size.width.is_finite()
        || !size.height.is_finite()
        || size.width < MIN_OVERLAY_W - 1.0
        || size.height < MIN_OVERLAY_H - 1.0
    {
        return Ok(());
    }

    settings::set_overlay_geometry_logical(pos.x, pos.y, size.width, size.height)
        .map_err(|e| e.to_string())
}

/// Configure native NSWindow properties on the subtitle overlay so it:
/// - floats above normal & fullscreen apps (`NSStatusWindowLevel` + `FullScreenAuxiliary`)
/// - joins all Spaces without polluting Mission Control / App Exposé / `⌘~` (`CanJoinAllSpaces | Stationary | IgnoresCycle`)
/// - stays visible when other apps are active (`hidesOnDeactivate = false`)
/// - has zero shadow artifacts or show/hide zoom animation flicker
/// - applies click-through (`ignoresMouseEvents`) & `focusable` synchronously without stealing focus
pub fn configure_overlay_window(win: &WebviewWindow, locked: bool) {
    let _ = win.set_focusable(!locked);

    #[cfg(target_os = "macos")]
    {
        let win_clone = win.clone();
        let _ = win.run_on_main_thread(move || {
            use objc2_app_kit::{
                NSStatusWindowLevel, NSWindow, NSWindowAnimationBehavior,
                NSWindowCollectionBehavior,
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
            }
        });
    }

    #[cfg(not(target_os = "macos"))]
    {
        let _ = win.set_always_on_top(true);
        let _ = win.set_ignore_cursor_events(locked);
    }
}

/// Show the subtitle overlay WITHOUT stealing key focus from `main` or active meeting apps
/// (Zoom, Teams, Chrome, etc.).
pub fn show_overlay_non_activating(app: &AppHandle, win: &WebviewWindow, locked: bool) {
    restore_overlay_geometry(app, win);
    let _ = win.set_focusable(!locked);

    #[cfg(target_os = "macos")]
    {
        let win_clone = win.clone();
        let _ = win.run_on_main_thread(move || {
            use objc2_app_kit::{
                NSStatusWindowLevel, NSWindow, NSWindowAnimationBehavior,
                NSWindowCollectionBehavior,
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

/// Reliably unminimize, unhide, raise, and focus the `main` window on macOS Dock click
/// (`RunEvent::Reopen`), even if `main` was hidden, minimized, on another Space, or while
/// the floating subtitle `overlay` is visible.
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
