//! Dutchie Flow (`v2.2.1`): system-wide private voice dictation engine.
//!
//! - Works IDLE (lightweight `AVAudioEngine` `--mic-only-stream`, zero `ScreenCaptureKit`!)
//!   AND MID-MEETING (raw pre-mute `ch0` tap via `DictationTap`, suppressing meeting `ch0`
//!   so private dictation never leaks into the live meeting transcript — RAII guaranteed!).
//! - Supports `clean` (Wispr Flow style), `raw` (instant verbatim, 0 LLM), and `translate`.
//! - Supports Push-to-Talk (`Right ⌥`) and Hands-Free (`⌘⇧D` / tray) with 90 s safety cap,
//!   0.22 s minimum clip threshold, 200 ms trailing-audio tail on release/stop (no clipped
//!   final syllable), and ~2.5 s trailing-silence stop in hands-free mode.
//! - Uses per-session `DictationStopSignal` created synchronously before spawning async work
//!   so rapid Right-`⌥` taps can never race or overwrite a stop signal.
//! - Auto-pastes via `NSPasteboard` + synthetic `⌘V` (with clipboard fallback if Accessibility
//!   is not yet granted). NEVER logs dictated text!

use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::{Duration, Instant};

use base64::Engine as _;
use bytes::Bytes;
use chrono::Utc;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::audio::{self, DictationTap};
use crate::macos_window;
use crate::private_server::{self, DictateRequest};
use crate::settings;
use crate::state::{
    AppState, DictationLevelPayload, DictationRecord, DictationStatePayload, DictationStopSignal,
};
use crate::tray;

const SAMPLE_RATE: u32 = 16_000;
const BYTES_PER_SEC: usize = 32_000; // 16 kHz mono Int16 LE
const MIN_CLIP_BYTES: usize = 7_040; // 0.22 s minimum before hitting server
const MAX_CLIP_BYTES: usize = 90 * BYTES_PER_SEC; // 90 s safety cap
const MAX_RECORD_SECS: u64 = 90;
const TAIL_DRAIN_MS: u64 = 200; // keep capturing briefly after stop so final syllable never clips
const HANDS_FREE_SILENCE_STOP_MS: u64 = 2_500;
const SPEECH_RMS_THRESHOLD: f32 = 0.025;
const AUTO_HIDE_DELAY_MS: u64 = 1_400;
const COPIED_HIDE_DELAY_MS: u64 = 3_200;

/// RAII guard guaranteeing `dictation_tap.end()` ALWAYS executes on exit, cancel, timeout, or panic.
struct DictationTapGuard {
    tap: Arc<DictationTap>,
    state: Arc<AppState>,
    session_id: u64,
}

impl Drop for DictationTapGuard {
    fn drop(&mut self) {
        self.tap.end();
        clear_session_handles(&self.state, self.session_id);
        tray::sync_tray(&self.state.app_handle);
    }
}

fn clear_session_handles(state: &Arc<AppState>, session_id: u64) {
    let mut c = state.dictation_cancel.lock();
    if c.as_ref().map(|(id, _)| *id) == Some(session_id) {
        *c = None;
    }
    drop(c);
    let mut s = state.dictation_stop.lock();
    if s.as_ref().map(|sig| sig.session_id) == Some(session_id) {
        *s = None;
    }
}

fn emit_state(
    state: &Arc<AppState>,
    phase: &str,
    mode: &str,
    trigger: &str,
    during_meeting: bool,
    text: Option<String>,
    error: Option<String>,
) {
    let payload = DictationStatePayload {
        phase: phase.to_string(),
        mode: mode.to_string(),
        trigger: trigger.to_string(),
        during_meeting,
        text,
        error,
        accessibility_trusted: macos_window::is_accessibility_trusted(),
    };
    state.set_dictation_phase(phase);
    state.set_dictation_last_state(payload.clone());
    state.emit_dictation("dictation:state", payload);
    tray::sync_tray(&state.app_handle);
}

fn compute_rms_level(pcm: &[u8]) -> f32 {
    if pcm.len() < 2 {
        return 0.0;
    }
    let mut sum_sq = 0.0f64;
    let mut count = 0usize;
    for ch in pcm.chunks_exact(2) {
        let s = i16::from_le_bytes([ch[0], ch[1]]) as f64 / 32768.0;
        sum_sq += s * s;
        count += 1;
    }
    if count == 0 {
        return 0.0;
    }
    let rms = (sum_sq / count as f64).sqrt() as f32;
    (rms * 4.5).clamp(0.0, 1.0)
}

fn can_start_from_phase(phase: &str) -> bool {
    matches!(phase, "idle" | "pasted" | "copied" | "error")
}

/// Entry point invoked by the zero-TCC Right-Option PTT monitor in `macos_window.rs`.
/// Creates the per-session stop handle synchronously on press so fast releases never race.
pub fn on_ptt_change(state: Arc<AppState>, held: bool) {
    if !settings::read_dictation_enabled() {
        if !held {
            state.dictation_ptt_active.store(false, Ordering::Release);
            state
                .dictation_ptt_restart_queued
                .store(false, Ordering::Release);
        }
        return;
    }
    let trigger = settings::read_dictation_trigger();
    if trigger == "hotkey" {
        if !held {
            state.dictation_ptt_active.store(false, Ordering::Release);
            state
                .dictation_ptt_restart_queued
                .store(false, Ordering::Release);
        }
        return;
    }

    let phase = state.current_dictation_phase();
    tracing::info!(held, %phase, trigger = "right_option", "dictation ptt edge");

    if held {
        state.dictation_ptt_active.store(true, Ordering::Release);
        if can_start_from_phase(&phase) {
            state
                .dictation_ptt_restart_queued
                .store(false, Ordering::Release);
            let _ = start_dictation_sync(&state, None, "right_option");
        } else if phase == "polishing" {
            // Do not swallow a fresh hold pressed while the previous clip is polishing.
            state
                .dictation_ptt_restart_queued
                .store(true, Ordering::Release);
        }
    } else {
        state
            .dictation_ptt_restart_queued
            .store(false, Ordering::Release);
        let was_active = state.dictation_ptt_active.swap(false, Ordering::AcqRel);
        if was_active && phase == "listening" {
            request_stop(&state);
        } else if was_active {
            // If a listening session registered between reading `phase` and clearing `ptt_active`, stop it.
            if state.current_dictation_phase() == "listening" {
                request_stop(&state);
            }
        }
    }
}

pub fn request_stop(state: &Arc<AppState>) {
    if let Some(sig) = state.dictation_stop.lock().as_ref().cloned() {
        sig.request_stop();
    }
}

pub fn request_cancel(state: &Arc<AppState>) {
    state
        .dictation_ptt_restart_queued
        .store(false, Ordering::Release);
    if let Some((_, tok)) = state.dictation_cancel.lock().take() {
        tok.cancel();
    }
    if let Some(sig) = state.dictation_stop.lock().take() {
        sig.request_stop();
    }
    state.dictation_tap.end();
    macos_window::hide_dictation_pill(&state.app_handle);
    emit_state(
        state,
        "idle",
        &settings::read_dictation_mode(),
        &settings::read_dictation_trigger(),
        state.current().is_some(),
        None,
        None,
    );
}

fn maybe_start_queued_ptt(state: &Arc<AppState>) {
    if state
        .dictation_ptt_restart_queued
        .swap(false, Ordering::AcqRel)
        && state.dictation_ptt_active.load(Ordering::Acquire)
        && settings::read_dictation_enabled()
        && settings::read_dictation_trigger() != "hotkey"
    {
        tracing::info!(trigger = "right_option", "starting queued dictation ptt hold");
        let _ = start_dictation_sync(state, None, "right_option");
    }
}

pub async fn toggle_dictation(
    state: Arc<AppState>,
    mode_override: Option<String>,
    trigger: &'static str,
) -> Result<String, String> {
    if !settings::read_dictation_enabled() {
        return Err("Dictation is disabled in Settings → General".into());
    }
    match state.current_dictation_phase().as_str() {
        "listening" => {
            request_stop(&state);
            Ok("polishing".to_string())
        }
        "polishing" => Ok("polishing".to_string()),
        _ => {
            start_dictation_sync(&state, mode_override, trigger)?;
            Ok("listening".to_string())
        }
    }
}

/// Atomically claim the listening slot, install the per-session cancel/stop signals,
/// show the floating pill, emit `listening`, and spawn `run_session`.
pub fn start_dictation_sync(
    state: &Arc<AppState>,
    mode_override: Option<String>,
    trigger: &'static str,
) -> Result<(), String> {
    if !settings::read_dictation_enabled() {
        return Err("Dictation is disabled".into());
    }
    let (server_url, server_token) = settings::read_server_config();
    if server_url.trim().is_empty() {
        emit_state(
            state,
            "error",
            &settings::read_dictation_mode(),
            trigger,
            state.current().is_some(),
            None,
            Some("Private GPU Server URL not configured".into()),
        );
        return Err("Private GPU Server URL not configured".into());
    }

    let (session_id, cancel, stop_signal) = {
        let mut phase_w = state.dictation_phase.write();
        if !can_start_from_phase(phase_w.as_str()) {
            return Ok(());
        }
        let session_id = state.next_dictation_session_id();
        let cancel = CancellationToken::new();
        let stop_signal = DictationStopSignal::new(session_id);
        *phase_w = "listening".to_string();
        *state.dictation_cancel.lock() = Some((session_id, cancel.clone()));
        *state.dictation_stop.lock() = Some(stop_signal.clone());
        (session_id, cancel, stop_signal)
    };

    let mode = mode_override
        .as_deref()
        .map(settings::normalize_dictation_mode)
        .map(str::to_string)
        .unwrap_or_else(settings::read_dictation_mode);
    let during_meeting = state.current().is_some();
    let front_app = macos_window::frontmost_app();

    tracing::info!(session_id, trigger, %mode, during_meeting, "dictation started");

    if settings::read_dictation_sound_enabled() {
        macos_window::play_dictation_cue(true);
    }

    // Always order pill front BEFORE emitting listening state.
    macos_window::show_dictation_pill(&state.app_handle);
    emit_state(state, "listening", &mode, trigger, during_meeting, None, None);

    let st = Arc::clone(state);
    tauri::async_runtime::spawn(async move {
        let res = run_session(
            st.clone(),
            session_id,
            cancel,
            stop_signal,
            mode.clone(),
            trigger,
            during_meeting,
            front_app,
            server_url,
            server_token,
        )
        .await;
        if let Err(err) = res {
            tracing::warn!(session_id, trigger, %err, %mode, during_meeting, "dictation session failed");
            clear_session_handles(&st, session_id);
            emit_state(&st, "error", &mode, trigger, during_meeting, None, Some(err));
            maybe_start_queued_ptt(&st);
            tokio::time::sleep(Duration::from_millis(AUTO_HIDE_DELAY_MS + 400)).await;
            if st.current_dictation_session_id() == session_id
                && st.current_dictation_phase() == "error"
            {
                macos_window::hide_dictation_pill(&st.app_handle);
                emit_state(&st, "idle", &mode, trigger, st.current().is_some(), None, None);
            }
        }
    });

    Ok(())
}

#[allow(clippy::too_many_arguments)]
async fn run_session(
    state: Arc<AppState>,
    session_id: u64,
    cancel: CancellationToken,
    stop_signal: DictationStopSignal,
    mode: String,
    trigger: &'static str,
    during_meeting: bool,
    front_app: macos_window::FrontmostApp,
    server_url: String,
    server_token: String,
) -> Result<(), String> {
    let t_start = Instant::now();
    let is_hands_free = trigger != "right_option";
    let mut pcm: Vec<u8> = Vec::with_capacity(BYTES_PER_SEC * 10);

    // Choose audio path:
    // - MID-MEETING: tap raw pre-mute ch0 from the live sidecar (zero AirPods HFP glitch, zero SCK churn!)
    // - IDLE: spawn lightweight `--mic-only-stream` (AVAudioEngine ONLY, zero purple screen dot!)
    let mut sidecar_cancel_guard = None;
    let mut idle_ctrl = None;
    let mut _tap_guard = None;

    let mut tap_rx: Option<mpsc::UnboundedReceiver<Bytes>> = None;
    let mut idle_rx: Option<mpsc::Receiver<Bytes>> = None;
    let mut idle_level_rx: Option<mpsc::Receiver<f32>> = None;

    if during_meeting {
        let tap = state.dictation_tap();
        tap_rx = Some(tap.begin());
        _tap_guard = Some(DictationTapGuard {
            tap,
            state: Arc::clone(&state),
            session_id,
        });
    } else {
        let sidecar_cancel = cancel.child_token();
        let stream = audio::start_mic_only_stream(&state.app_handle, sidecar_cancel.clone())
            .await
            .map_err(|e| format!("mic capture failed: {e}"))?;
        idle_rx = Some(stream.pcm_rx);
        idle_level_rx = Some(stream.level_rx);
        idle_ctrl = Some(stream.control);
        sidecar_cancel_guard = Some(sidecar_cancel);
    }

    let mut saw_speech = false;
    let mut last_speech_at = Instant::now();
    let mut last_level_emit = Instant::now();
    let mut silence_tick = tokio::time::interval(Duration::from_millis(200));
    silence_tick.tick().await;
    let max_deadline = tokio::time::Instant::now() + Duration::from_secs(MAX_RECORD_SECS);
    let stop_fut = stop_signal.notify.notified();
    tokio::pin!(stop_fut);
    stop_fut.as_mut().enable();

    let mut draining_until: Option<tokio::time::Instant> = None;
    let mut stop_cue_played = false;
    let mut cancelled = false;
    loop {
        if cancel.is_cancelled() {
            cancelled = true;
            break;
        }
        if pcm.len() >= MAX_CLIP_BYTES {
            if !stop_cue_played && settings::read_dictation_sound_enabled() {
                macos_window::play_dictation_cue(false);
            }
            break;
        }
        if draining_until.is_none() && stop_signal.is_stopped() {
            if !stop_cue_played && settings::read_dictation_sound_enabled() {
                stop_cue_played = true;
                macos_window::play_dictation_cue(false);
            }
            draining_until = Some(tokio::time::Instant::now() + Duration::from_millis(TAIL_DRAIN_MS));
        }
        tokio::select! {
            _ = cancel.cancelled() => {
                cancelled = true;
                break;
            }
            _ = &mut stop_fut, if draining_until.is_none() => {
                if !stop_cue_played && settings::read_dictation_sound_enabled() {
                    stop_cue_played = true;
                    macos_window::play_dictation_cue(false);
                }
                draining_until = Some(tokio::time::Instant::now() + Duration::from_millis(TAIL_DRAIN_MS));
            }
            _ = async {
                match draining_until {
                    Some(deadline) => tokio::time::sleep_until(deadline).await,
                    None => std::future::pending().await,
                }
            } => {
                break;
            }
            _ = tokio::time::sleep_until(max_deadline) => {
                if !stop_cue_played && settings::read_dictation_sound_enabled() {
                    macos_window::play_dictation_cue(false);
                }
                break;
            }
            _ = silence_tick.tick() => {
                if draining_until.is_none()
                    && is_hands_free
                    && saw_speech
                    && last_speech_at.elapsed() >= Duration::from_millis(HANDS_FREE_SILENCE_STOP_MS)
                {
                    if settings::read_dictation_sound_enabled() {
                        macos_window::play_dictation_cue(false);
                    }
                    break;
                }
            }
            lvl = async {
                match idle_level_rx.as_mut() {
                    Some(rx) => rx.recv().await,
                    None => std::future::pending().await,
                }
            } => {
                if let Some(level) = lvl {
                    if level >= SPEECH_RMS_THRESHOLD {
                        saw_speech = true;
                        last_speech_at = Instant::now();
                    }
                    if last_level_emit.elapsed() >= Duration::from_millis(45) {
                        last_level_emit = Instant::now();
                        state.emit_dictation("dictation:level", DictationLevelPayload { level });
                    }
                }
            }
            chunk = async {
                if let Some(rx) = tap_rx.as_mut() {
                    rx.recv().await
                } else if let Some(rx) = idle_rx.as_mut() {
                    rx.recv().await
                } else {
                    std::future::pending().await
                }
            } => {
                let Some(bytes) = chunk else { break };
                let remaining = MAX_CLIP_BYTES.saturating_sub(pcm.len());
                let slice_len = bytes.len().min(remaining);
                pcm.extend_from_slice(&bytes[..slice_len]);

                let lvl = compute_rms_level(&bytes[..slice_len]);
                if lvl >= SPEECH_RMS_THRESHOLD {
                    saw_speech = true;
                    last_speech_at = Instant::now();
                }
                if last_level_emit.elapsed() >= Duration::from_millis(45) {
                    last_level_emit = Instant::now();
                    state.emit_dictation("dictation:level", DictationLevelPayload { level: lvl });
                }
            }
        }
    }

    // Release mid-meeting ch0 suppression & stop idle mic-only sidecar IMMEDIATELY after tail drain.
    drop(_tap_guard);
    if let Some(ctrl) = idle_ctrl {
        let _ = tokio::time::timeout(
            Duration::from_millis(200),
            ctrl.send_json(serde_json::json!({ "cmd": "stop" })),
        )
        .await;
    }
    if let Some(sc) = sidecar_cancel_guard {
        sc.cancel();
    }
    clear_session_handles(&state, session_id);

    state.emit_dictation("dictation:level", DictationLevelPayload { level: 0.0 });

    let duration_ms = ((pcm.len() as f64 / BYTES_PER_SEC as f64) * 1000.0).round() as i64;
    if cancelled {
        tracing::info!(
            session_id,
            trigger,
            duration_ms,
            bytes = pcm.len(),
            during_meeting,
            reason = "cancelled",
            "dictation ended"
        );
        macos_window::hide_dictation_pill(&state.app_handle);
        emit_state(&state, "idle", &mode, trigger, state.current().is_some(), None, None);
        return Ok(());
    }

    if pcm.len() < MIN_CLIP_BYTES {
        tracing::info!(
            session_id,
            trigger,
            duration_ms,
            bytes = pcm.len(),
            min_bytes = MIN_CLIP_BYTES,
            during_meeting,
            reason = "too_short",
            "dictation ended"
        );
        macos_window::hide_dictation_pill(&state.app_handle);
        emit_state(&state, "idle", &mode, trigger, state.current().is_some(), None, None);
        maybe_start_queued_ptt(&state);
        return Ok(());
    }

    emit_state(&state, "polishing", &mode, trigger, during_meeting, None, None);

    let mut glossary = settings::read_keywords();
    if let Some(h) = state.current() {
        for g in h.glossary_terms.read().iter() {
            if !glossary.iter().any(|x| x.eq_ignore_ascii_case(g)) {
                glossary.push(g.clone());
            }
        }
        glossary.truncate(40);
    }

    let req = DictateRequest {
        audio_b64: base64::engine::general_purpose::STANDARD.encode(&pcm),
        sample_rate: SAMPLE_RATE,
        format: "pcm_s16le".to_string(),
        mode: mode.clone(),
        target_language: Some(settings::read_target_language()),
        app_name: if front_app.name.is_empty() { None } else { Some(front_app.name.clone()) },
        app_bundle: if front_app.bundle_id.is_empty() { None } else { Some(front_app.bundle_id.clone()) },
        allowed_languages: settings::read_allowed_languages(),
        glossary_terms: glossary,
        use_cpu_when_idle: settings::read_dictation_instant_cpu(),
    };

    let t_req = Instant::now();
    let resp = private_server::dictate(&server_url, &server_token, &req)
        .await
        .map_err(|e| e.to_string())?;
    let latency_ms = if resp.latency_ms > 0 {
        resp.latency_ms
    } else {
        t_req.elapsed().as_millis() as i64
    };

    let final_text = resp.text.trim().to_string();
    if !resp.ok && final_text.is_empty() {
        let err_msg = resp
            .error
            .unwrap_or_else(|| "No speech recognized".to_string());
        return Err(err_msg);
    }
    if final_text.is_empty() {
        tracing::info!(
            session_id,
            trigger,
            duration_ms,
            bytes = pcm.len(),
            latency_ms,
            during_meeting,
            reason = "empty_text",
            stt_engine = %resp.stt_engine,
            "dictation ended"
        );
        macos_window::hide_dictation_pill(&state.app_handle);
        emit_state(&state, "idle", &mode, trigger, state.current().is_some(), None, None);
        maybe_start_queued_ptt(&state);
        return Ok(());
    }

    let auto_paste = settings::read_dictation_auto_paste();
    let pasted = if auto_paste {
        let txt = final_text.clone();
        tokio::task::spawn_blocking(move || macos_window::paste_text_via_clipboard(&txt))
            .await
            .map_err(|e| e.to_string())??
    } else {
        let txt = final_text.clone();
        let _ = tokio::task::spawn_blocking(move || copy_only_to_clipboard(&txt)).await;
        false
    };

    let rec = DictationRecord {
        id: Uuid::new_v4().to_string(),
        created_at: Utc::now().to_rfc3339(),
        mode: mode.clone(),
        raw_text: resp.raw_text,
        text: final_text.clone(),
        language: resp.language,
        app_name: front_app.name,
        app_bundle: front_app.bundle_id,
        duration_ms,
        latency_ms,
        pasted,
        during_meeting,
        stt_engine: resp.stt_engine,
    };

    // Never log dictated text — metadata only.
    tracing::info!(
        session_id,
        trigger,
        mode = %rec.mode,
        server_mode = %resp.mode,
        llm_used = resp.llm_used,
        duration_ms = rec.duration_ms,
        bytes = pcm.len(),
        latency_ms = rec.latency_ms,
        total_ms = t_start.elapsed().as_millis() as u64,
        pasted = rec.pasted,
        during_meeting = rec.during_meeting,
        stt_engine = %rec.stt_engine,
        "dictation completed"
    );

    let db = Arc::clone(&state.db);
    let rec_save = rec.clone();
    let _ = tokio::task::spawn_blocking(move || db.save_dictation(&rec_save)).await;
    state.emit_dictation("dictation:result", rec);

    let end_phase = if pasted { "pasted" } else { "copied" };
    emit_state(
        &state,
        end_phase,
        &mode,
        trigger,
        state.current().is_some(),
        Some(final_text),
        None,
    );

    maybe_start_queued_ptt(&state);

    let hide_delay = if pasted {
        AUTO_HIDE_DELAY_MS
    } else {
        COPIED_HIDE_DELAY_MS
    };
    tokio::time::sleep(Duration::from_millis(hide_delay)).await;
    if state.current_dictation_session_id() == session_id
        && state.current_dictation_phase() == end_phase
    {
        macos_window::hide_dictation_pill(&state.app_handle);
        emit_state(&state, "idle", &mode, trigger, state.current().is_some(), None, None);
    }

    Ok(())
}

/// Write UTF-8 text to clipboard cleanly without pasting (used for copy history / auto_paste=false).
pub fn copy_only_to_clipboard(text: &str) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        use std::io::Write;
        use std::process::{Command, Stdio};
        let mut child = Command::new("/usr/bin/pbcopy")
            .stdin(Stdio::piped())
            .spawn()
            .map_err(|e| format!("pbcopy spawn: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            stdin
                .write_all(text.as_bytes())
                .map_err(|e| format!("pbcopy write: {e}"))?;
        }
        let _ = child.wait();
        Ok(())
    }
    #[cfg(not(target_os = "macos"))]
    {
        let _ = text;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_level_handles_silence_and_loud_pcm() {
        let silent = vec![0u8; 640];
        assert_eq!(compute_rms_level(&silent), 0.0);

        let mut loud = Vec::with_capacity(640);
        for _ in 0..320 {
            loud.extend_from_slice(&12000i16.to_le_bytes());
        }
        let lvl = compute_rms_level(&loud);
        assert!(lvl > 0.5 && lvl <= 1.0, "expected loud rms in (0.5, 1.0], got {lvl}");
    }

    #[test]
    fn stop_signals_are_isolated_per_session() {
        let s1 = DictationStopSignal::new(1);
        let s2 = DictationStopSignal::new(2);
        assert!(!s1.is_stopped());
        assert!(!s2.is_stopped());
        s1.request_stop();
        assert!(s1.is_stopped());
        assert!(!s2.is_stopped());
    }
}
