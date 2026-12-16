//! Zero-subprocess macOS CoreAudio microphone/call activity detector.
//!
//! Polls CoreAudio's default input device `kAudioDevicePropertyDeviceIsRunningSomewhere`
//! every 5 seconds ONLY when `call_detect_enabled` is true, no meeting is currently
//! recording, and the 20-minute post-dismissal cooldown has expired. After a 4-second
//! debounce confirming sustained microphone use, emits `call:detected` to the `main`
//! window and updates the menu bar tray indicator.

use std::sync::Arc;

use crate::state::AppState;

#[cfg(target_os = "macos")]
mod imp {
    use std::ffi::c_void;
    use std::mem::size_of;
    use std::sync::Arc;
    use std::time::{Duration, Instant};

    use serde_json::json;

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

    #[repr(C)]
    struct AudioObjectPropertyAddress {
        m_selector: u32,
        m_scope: u32,
        m_element: u32,
    }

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
    }

    /// Returns `true` if macOS reports that the default audio input device is currently
    /// running in any process (e.g. Zoom, Teams, Meet, FaceTime, Slack Huddle).
    pub fn is_default_input_running() -> bool {
        let mut device_id: u32 = K_AUDIO_OBJECT_UNKNOWN;
        let mut dev_size: u32 = size_of::<u32>() as u32;
        let dev_addr = AudioObjectPropertyAddress {
            m_selector: K_AUDIO_HARDWARE_PROPERTY_DEFAULT_INPUT_DEVICE,
            m_scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
            m_element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
        };

        // SAFETY: Valid stack-allocated property address and u32 output buffer passed to CoreAudio.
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
        if status != 0 || device_id == K_AUDIO_OBJECT_UNKNOWN {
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

    pub fn spawn_call_detector(state: Arc<AppState>) {
        tauri::async_runtime::spawn(async move {
            let mut ticker = tokio::time::interval(Duration::from_secs(5));
            // Skip immediate startup tick so the UI settles first.
            ticker.tick().await;
            let mut mic_active_since: Option<Instant> = None;

            loop {
                ticker.tick().await;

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
                    continue;
                }

                if is_default_input_running() {
                    let since = *mic_active_since.get_or_insert_with(Instant::now);
                    if since.elapsed() >= Duration::from_secs(4) && !state.is_call_detected() {
                        state.set_call_detected(true);
                        state.emit_main(
                            "call:detected",
                            json!({ "app_hint": "Microphone active" }),
                        );
                        tray::sync_tray(&state.app_handle);
                    }
                } else {
                    mic_active_since = None;
                    if state.is_call_detected() {
                        state.clear_call_detected();
                        tray::sync_tray(&state.app_handle);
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
