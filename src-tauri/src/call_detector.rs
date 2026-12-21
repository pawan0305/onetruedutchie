//! Event-driven macOS CoreAudio call detector with app-hint & EventKit pre-call briefing.
//!
//! Uses `AudioObjectAddPropertyListener` (zero idle polling!) on the default input device's
//! `kAudioDevicePropertyDeviceIsRunningSomewhere` property, plus `CGWindowListCopyWindowInfo`
//! to identify the active meeting app (Zoom, Teams, Google Meet, Slack Huddle, FaceTime, Webex).
//! When Calendar is opted-in, attaches matching EventKit meeting context and emits
//! `call:pre_brief` without ever prompting for Calendar TCC automatically.

use std::sync::Arc;

use crate::state::AppState;

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::{c_char, c_void, CStr};
    use std::mem::size_of;
    use std::sync::{Arc, Mutex, OnceLock};
    use std::time::{Duration, Instant};

    use serde_json::json;
    use tokio::sync::Notify;

    use crate::calendar;
    use crate::settings;
    use crate::state::AppState;
    use crate::tray;

    const K_AUDIO_OBJECT_SYSTEM_OBJECT: u32 = 1;
    const K_AUDIO_OBJECT_UNKNOWN: u32 = 0;
    const K_AUDIO_HARDWARE_PROPERTY_DEFAULT_INPUT_DEVICE: u32 = u32::from_be_bytes(*b"dIn ");
    const K_AUDIO_DEVICE_PROPERTY_DEVICE_IS_RUNNING_SOMEWHERE: u32 = u32::from_be_bytes(*b"gone");
    const K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL: u32 = u32::from_be_bytes(*b"glob");
    const K_AUDIO_OBJECT_PROPERTY_SCOPE_INPUT: u32 = u32::from_be_bytes(*b"inpt");
    const K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN: u32 = 0;

    const K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY: u32 = 1 << 0;
    const K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS: u32 = 1 << 4;
    const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AudioObjectPropertyAddress {
        m_selector: u32,
        m_scope: u32,
        m_element: u32,
    }

    type AudioObjectPropertyListenerProc = extern "C" fn(
        in_object_id: u32,
        in_number_addresses: u32,
        in_addresses: *const AudioObjectPropertyAddress,
        in_client_data: *mut c_void,
    ) -> i32;

    #[link(name = "CoreAudio", kind = "framework")]
    extern "C" {
        fn AudioObjectGetPropertyData(
            in_object_id: u32,
            in_address: *const AudioObjectPropertyAddress,
            in_qualifier_data_size: u32,
            in_qualifier_data: *const c_void,
            io_data_size: *mut u32,
            out_data: *mut c_void,
        ) -> i32;
        fn AudioObjectAddPropertyListener(
            in_object_id: u32,
            in_address: *const AudioObjectPropertyAddress,
            in_listener: AudioObjectPropertyListenerProc,
            in_client_data: *mut c_void,
        ) -> i32;
        fn AudioObjectRemovePropertyListener(
            in_object_id: u32,
            in_address: *const AudioObjectPropertyAddress,
            in_listener: AudioObjectPropertyListenerProc,
            in_client_data: *mut c_void,
        ) -> i32;
    }

    #[link(name = "CoreGraphics", kind = "framework")]
    extern "C" {
        fn CGWindowListCopyWindowInfo(option: u32, relative_to_window: u32) -> *const c_void;
    }

    #[link(name = "CoreFoundation", kind = "framework")]
    extern "C" {
        fn CFArrayGetCount(the_array: *const c_void) -> isize;
        fn CFArrayGetValueAtIndex(the_array: *const c_void, idx: isize) -> *const c_void;
        fn CFDictionaryGetValue(the_dict: *const c_void, key: *const c_void) -> *const c_void;
        fn CFStringCreateWithCString(
            alloc: *const c_void,
            c_str: *const c_char,
            encoding: u32,
        ) -> *const c_void;
        fn CFStringGetCString(
            the_string: *const c_void,
            buffer: *mut c_char,
            buffer_size: isize,
            encoding: u32,
        ) -> bool;
        fn CFRelease(cf: *const c_void);
    }

    static WAKE_NOTIFY: OnceLock<Arc<Notify>> = OnceLock::new();
    static LISTENED_DEVICE: OnceLock<Mutex<u32>> = OnceLock::new();

    fn wake_notify() -> Arc<Notify> {
        WAKE_NOTIFY.get_or_init(|| Arc::new(Notify::new())).clone()
    }

    extern "C" fn ca_listener(
        _in_object_id: u32,
        _in_number_addresses: u32,
        _in_addresses: *const AudioObjectPropertyAddress,
        _in_client_data: *mut c_void,
    ) -> i32 {
        if let Some(n) = WAKE_NOTIFY.get() {
            n.notify_one();
        }
        0
    }

    fn default_input_device() -> u32 {
        let mut device_id: u32 = K_AUDIO_OBJECT_UNKNOWN;
        let mut dev_size: u32 = size_of::<u32>() as u32;
        let dev_addr = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_HARDWARE_PROPERTY_DEFAULT_INPUT_DEVICE,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        // SAFETY: Valid stack-allocated property address and u32 output buffer.
        let status = unsafe {
            AudioObjectGetPropertyData(
                K_AUDIO_OBJECT_SYSTEM_OBJECT,
                &dev_addr,
                0,
                std::ptr::null(),
                &mut dev_size,
                (&mut device_id as *mut u32).cast::<c_void>(),
            )
        };
        if status != 0 {
            K_AUDIO_OBJECT_UNKNOWN
        } else {
            device_id
        }
    }

    fn sync_device_listener(new_dev: u32) {
        let slot = LISTENED_DEVICE.get_or_init(|| Mutex::new(K_AUDIO_OBJECT_UNKNOWN));
        let Ok(mut cur) = slot.lock() else {
            return;
        };
        if *cur == new_dev {
            return;
        }
        let addrs = [
            AudioObjectPropertyAddress {
                m_selector: K_AUDIO_DEVICE_PROPERTY_DEVICE_IS_RUNNING_SOMEWHERE,
                m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_INPUT,
                m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
            },
            AudioObjectPropertyAddress {
                m_selector: K_AUDIO_DEVICE_PROPERTY_DEVICE_IS_RUNNING_SOMEWHERE,
                m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
                m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
            },
        ];
        if *cur != K_AUDIO_OBJECT_UNKNOWN {
            for addr in &addrs {
                // SAFETY: Removing previously registered static listener function pointer.
                unsafe {
                    let _ = AudioObjectRemovePropertyListener(*cur, addr, ca_listener, std::ptr::null_mut());
                }
            }
        }
        if new_dev != K_AUDIO_OBJECT_UNKNOWN {
            for addr in &addrs {
                // SAFETY: Registering static listener function pointer backed by OnceLock Notify.
                unsafe {
                    let _ = AudioObjectAddPropertyListener(new_dev, addr, ca_listener, std::ptr::null_mut());
                }
            }
        }
        *cur = new_dev;
    }

    pub fn is_default_input_running() -> bool {
        let device_id = default_input_device();
        if device_id == K_AUDIO_OBJECT_UNKNOWN {
            return false;
        }

        let mut running: u32 = 0;
        let mut run_size: u32 = size_of::<u32>() as u32;
        let input_addr = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_DEVICE_PROPERTY_DEVICE_IS_RUNNING_SOMEWHERE,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_INPUT,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        // SAFETY: Valid CoreAudio device ID and u32 output buffer.
        let mut run_status = unsafe {
            AudioObjectGetPropertyData(
                device_id,
                &input_addr,
                0,
                std::ptr::null(),
                &mut run_size,
                (&mut running as *mut u32).cast::<c_void>(),
            )
        };
        if run_status != 0 {
            let global_addr = AudioObjectPropertyAddress {
                m_selector: K_AUDIO_DEVICE_PROPERTY_DEVICE_IS_RUNNING_SOMEWHERE,
                m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
                m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
            };
            run_size = size_of::<u32>() as u32;
            running = 0;
            // SAFETY: Valid CoreAudio device ID and u32 output buffer.
            run_status = unsafe {
                AudioObjectGetPropertyData(
                    device_id,
                    &global_addr,
                    0,
                    std::ptr::null(),
                    &mut run_size,
                    (&mut running as *mut u32).cast::<c_void>(),
                )
            };
        }
        run_status == 0 && running != 0
    }

    fn cf_dict_string(dict: *const c_void, key: *const c_void) -> Option<String> {
        if dict.is_null() || key.is_null() {
            return None;
        }
        // SAFETY: Valid CFDictionary and CFString key.
        let val = unsafe { CFDictionaryGetValue(dict, key) };
        if val.is_null() {
            return None;
        }
        let mut buf = [0u8; 256];
        // SAFETY: Valid CFString value copied into stack buffer.
        let ok = unsafe {
            CFStringGetCString(
                val,
                buf.as_mut_ptr().cast::<c_char>(),
                buf.len() as isize,
                K_CF_STRING_ENCODING_UTF8,
            )
        };
        if !ok {
            return None;
        }
        unsafe { CStr::from_ptr(buf.as_ptr().cast::<c_char>()) }
            .to_str()
            .ok()
            .map(str::to_string)
    }

    /// Best-effort detection of the active meeting application via on-screen window list.
    /// Zero new TCC required (owner names are always visible; titles are available under
    /// our existing Screen Recording grant).
    pub fn detect_meeting_app_hint() -> Option<String> {
        let opts = K_CG_WINDOW_LIST_OPTION_ON_SCREEN_ONLY | K_CG_WINDOW_LIST_EXCLUDE_DESKTOP_ELEMENTS;
        // SAFETY: CoreGraphics owns returned CFArray, released before returning.
        unsafe {
            let list = CGWindowListCopyWindowInfo(opts, 0);
            if list.is_null() {
                return None;
            }
            let owner_key = CFStringCreateWithCString(
                std::ptr::null(),
                b"kCGWindowOwnerName\0".as_ptr().cast::<c_char>(),
                K_CF_STRING_ENCODING_UTF8,
            );
            let name_key = CFStringCreateWithCString(
                std::ptr::null(),
                b"kCGWindowName\0".as_ptr().cast::<c_char>(),
                K_CF_STRING_ENCODING_UTF8,
            );

            let count = CFArrayGetCount(list);
            let mut found: Option<(u8, String)> = None;
            for i in 0..count {
                let entry = CFArrayGetValueAtIndex(list, i);
                if entry.is_null() {
                    continue;
                }
                let owner = cf_dict_string(entry, owner_key).unwrap_or_default();
                let owner_l = owner.to_ascii_lowercase();
                let title = cf_dict_string(entry, name_key).unwrap_or_default();
                let title_l = title.to_ascii_lowercase();

                let candidate = if owner_l.contains("zoom") {
                    Some((10, "Zoom".to_string()))
                } else if owner_l.contains("teams") {
                    Some((10, "Microsoft Teams".to_string()))
                } else if owner_l.contains("facetime") {
                    Some((9, "FaceTime".to_string()))
                } else if owner_l.contains("webex") {
                    Some((9, "Webex".to_string()))
                } else if owner_l.contains("slack") && title_l.contains("huddle") {
                    Some((9, "Slack Huddle".to_string()))
                } else if owner_l.contains("discord") {
                    Some((7, "Discord".to_string()))
                } else if (owner_l.contains("chrome")
                    || owner_l.contains("arc")
                    || owner_l.contains("safari")
                    || owner_l.contains("brave")
                    || owner_l.contains("edge")
                    || owner_l.contains("firefox"))
                    && (title_l.contains("meet - ")
                        || title_l.contains("google meet")
                        || title_l.contains("microsoft teams"))
                {
                    let label = if title_l.contains("teams") {
                        "Microsoft Teams"
                    } else {
                        "Google Meet"
                    };
                    Some((8, label.to_string()))
                } else {
                    None
                };

                if let Some((prio, label)) = candidate {
                    if found.as_ref().map(|(bp, _)| prio > *bp).unwrap_or(true) {
                        found = Some((prio, label));
                    }
                }
            }

            if !owner_key.is_null() {
                CFRelease(owner_key);
            }
            if !name_key.is_null() {
                CFRelease(name_key);
            }
            CFRelease(list);
            found.map(|(_, s)| s)
        }
    }

    pub fn spawn_call_detector(state: Arc<AppState>) {
        let notify = wake_notify();

        // Register listener on default-input-device changes so hot-swapping AirPods/USB mic
        // re-hooks the active device immediately with zero polling.
        let dev_change_addr = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_HARDWARE_PROPERTY_DEFAULT_INPUT_DEVICE,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };
        // SAFETY: Static callback backed by OnceLock Notify.
        unsafe {
            let _ = AudioObjectAddPropertyListener(
                K_AUDIO_OBJECT_SYSTEM_OBJECT,
                &dev_change_addr,
                ca_listener,
                std::ptr::null_mut(),
            );
        }
        sync_device_listener(default_input_device());

        tauri::async_runtime::spawn(async move {
            let mut mic_active_since: Option<Instant> = None;
            let mut last_pre_brief_event_id: Option<String> = None;
            // Allow UI to settle briefly at launch.
            tokio::time::sleep(Duration::from_secs(3)).await;

            loop {
                sync_device_listener(default_input_device());

                if !settings::read_call_detect_enabled()
                    || state.current().is_some()
                    || state.is_enrolling_mic()
                    || state.is_call_in_cooldown()
                {
                    mic_active_since = None;
                    if state.is_call_detected() {
                        state.clear_call_detected();
                        tray::sync_tray(&state.app_handle);
                    }
                    // Sleep passively until CoreAudio signals a change (60s safety check for cooldown expiry).
                    tokio::select! {
                        _ = notify.notified() => {}
                        _ = tokio::time::sleep(Duration::from_secs(60)) => {}
                    }
                    continue;
                }

                if is_default_input_running() {
                    let since = *mic_active_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= Duration::from_secs(4) {
                        if !state.is_call_detected() {
                            let app_hint =
                                detect_meeting_app_hint().unwrap_or_else(|| "Microphone active".into());
                            let calendar_on = settings::settings_view()
                                .map(|v| v.calendar_enabled)
                                .unwrap_or(false);
                            let matched_cal = if calendar_on {
                                calendar::list_upcoming(60)
                                    .await
                                    .ok()
                                    .and_then(|evs| calendar::active_or_next_meeting(&evs, &app_hint))
                            } else {
                                None
                            };

                            state.set_call_detected(true);
                            state.emit_main(
                                "call:detected",
                                json!({
                                    "app_hint": app_hint,
                                    "meeting_title": matched_cal.as_ref().map(|m| m.title.clone()),
                                    "attendees": matched_cal.as_ref().map(|m| m.attendees.clone()).unwrap_or_default(),
                                }),
                            );
                            if let Some(ev) = matched_cal {
                                if last_pre_brief_event_id.as_deref() != Some(ev.id.as_str()) {
                                    last_pre_brief_event_id = Some(ev.id.clone());
                                    let count = ev.attendees.len();
                                    let mut bullets = Vec::new();
                                    if count > 0 {
                                        bullets.push(format!("{count} attendees on invite (soft priors ready)"));
                                    }
                                    if let Some(hint) = ev.notes_hint.as_deref().filter(|s| !s.trim().is_empty()) {
                                        let short: String = hint.trim().chars().take(120).collect();
                                        bullets.push(short);
                                    }
                                    state.emit_main(
                                        "call:pre_brief",
                                        json!({
                                            "meeting": ev,
                                            "bullets": bullets,
                                            "attendees_known": count,
                                        }),
                                    );
                                }
                            }
                            tray::sync_tray(&state.app_handle);
                        }
                        // Active call already surfaced — wake on CoreAudio stop event.
                        tokio::select! {
                            _ = notify.notified() => {}
                            _ = tokio::time::sleep(Duration::from_secs(30)) => {}
                        }
                    } else {
                        // Still inside 4s debounce confirm window.
                        tokio::select! {
                            _ = notify.notified() => {}
                            _ = tokio::time::sleep(Duration::from_secs(1)) => {}
                        }
                    }
                } else {
                    mic_active_since = None;
                    if state.is_call_detected() {
                        state.clear_call_detected();
                        tray::sync_tray(&state.app_handle);
                    }
                    // Completely idle — zero polling until CoreAudio notifies or 60s safety check.
                    tokio::select! {
                        _ = notify.notified() => {}
                        _ = tokio::time::sleep(Duration::from_secs(60)) => {}
                    }
                }
            }
        });
    }
}

#[cfg(not(target_os = "macos"))]
mod imp {
    use std::sync::Arc;
    use crate::state::AppState;

    pub fn is_default_input_running() -> bool {
        false
    }

    pub fn spawn_call_detector(_state: Arc<AppState>) {}
}

pub fn spawn_call_detector(state: Arc<AppState>) {
    imp::spawn_call_detector(state);
}

#[cfg(test)]
mod tests {
    use super::imp::is_default_input_running;

    #[test]
    fn coreaudio_probe_does_not_panic() {
        let _ = is_default_input_running();
    }
}
