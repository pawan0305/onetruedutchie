//! Unified meeting orchestrator:
//! - Dual-channel sidecar capture (`CaptureOptions`: shared-clock mic, `.m4a` archive, allowlisted OCR)
//! - Offline disk spooling during Wi-Fi/Tailscale blips
//! - EventKit attendee soft-prior + live filtered OCR glossary propagation
//! - Lazy P2 `Live Pulse` background trigger (only when Rescue HUD is visible)
//! - Silence alert + auto-stop countdown (`meeting:silence_countdown`) killing runaway recordings
//! - Non-destructive final SQLite save + post-stop copilot + preemptible `polish_queue` enqueue

use std::collections::HashSet;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

use anyhow::Result;
use chrono::{DateTime, Utc};
use parking_lot::RwLock;
use serde_json::json;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::audio::{self, CaptureOptions, SidecarMeta};
use crate::audio_archive;
use crate::commands::ai::{
    compute_live_pulse, emit_cost, maybe_trigger_live_auto_title, spawn_post_stop_copilot,
};
use crate::commands::asset_url_for_path;
use crate::compute_router::DiskSpool;
use crate::deepgram::{self, DeepgramConfig, DeepgramEvent};
use crate::llm::LlmClient;
use crate::private_server::{self, PrivateServerConfig, ServerEvent};
use crate::settings;
use crate::state::{
    AiCorrection, AppState, LiveSessionControl, Meeting, MeetingHandle, MeetingSlide,
    PolishStatus, Segment, WordConfidence,
};
use crate::tray;

const DEFAULT_OCR_ALLOWLIST: &[&str] = &[
    "us.zoom.xos",
    "com.microsoft.teams2",
    "com.microsoft.teams",
    "com.google.Chrome",
    "company.thebrowser.Browser",
    "com.apple.Safari",
    "com.tinyspeck.slackmacgap",
    "com.cisco.webexmeetingsapp",
    "com.brave.Browser",
    "org.mozilla.firefox",
];

fn build_capture_options(state: &Arc<AppState>, meeting_id: Uuid) -> CaptureOptions {
    let audio_only = state.is_meeting_audio_only();
    let visual_ocr_enabled =
        settings::read_visual_ocr_enabled() && !audio_only && !state.is_visual_ocr_paused();
    let retention = settings::read_archive_retention();
    let archive_path = if retention != "off" {
        let _ = audio_archive::prepare_meeting_media_dir(&state.data_dir, meeting_id);
        Some(audio_archive::meeting_audio_path(&state.data_dir, meeting_id))
    } else {
        None
    };

    CaptureOptions {
        session_id: meeting_id.to_string(),
        include_mic: true,
        stereo: true,
        audio_only,
        visual_ocr_enabled,
        ocr_allowlist: DEFAULT_OCR_ALLOWLIST
            .iter()
            .map(|s| (*s).to_string())
            .collect(),
        archive_path,
    }
}

fn spawn_meta_consumer(
    state: Arc<AppState>,
    handle: Arc<MeetingHandle>,
    mut meta_rx: mpsc::Receiver<SidecarMeta>,
    meeting_id: Uuid,
) {
    let cancel = handle.cancel.clone();
    tauri::async_runtime::spawn(async move {
        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                meta = meta_rx.recv() => match meta {
                    Some(SidecarMeta::Level { .. }) => {
                        // `audio.rs` already emits throttled `audio:level` to main.
                    }
                    Some(SidecarMeta::Slide {
                        offset_ms,
                        app_bundle,
                        window_title,
                        text,
                        terms,
                        thumb_path,
                        hash,
                    }) => {
                        let slide_id = if hash.trim().is_empty() {
                            format!("{meeting_id}:sl:{offset_ms}")
                        } else {
                            format!("{meeting_id}:sl:{}", hash.chars().take(16).collect::<String>())
                        };
                        let thumb_url = asset_url_for_path(&thumb_path);
                        let slide = MeetingSlide {
                            id: slide_id,
                            meeting_id,
                            offset_ms,
                            captured_at: Utc::now(),
                            app_bundle,
                            window_title,
                            text,
                            terms: terms.clone(),
                            thumb_path,
                            thumb_url,
                        };
                        let db = Arc::clone(&state.db);
                        let sl_save = slide.clone();
                        let _ = tokio::task::spawn_blocking(move || db.insert_slide(&sl_save)).await;
                        if !terms.is_empty() {
                            handle.push_glossary_terms(&terms);
                        }
                        state.emit_main("slide:captured", slide);
                    }
                    Some(SidecarMeta::VisualState { capturing, reason }) => {
                        state.emit_main(
                            "meeting:visual_state",
                            json!({ "capturing": capturing, "reason": reason }),
                        );
                    }
                    Some(SidecarMeta::AudioClock { mode, offset_ms }) => {
                        tracing::info!(%mode, offset_ms, "audio capture clock active");
                    }
                    Some(SidecarMeta::ArchiveDone {
                        path,
                        duration_ms,
                        size_bytes,
                        channels,
                    }) => {
                        tracing::info!(%path, duration_ms, size_bytes, channels, "local .m4a archive finalized");
                        let _ = audio_archive::finalize_audio_file(std::path::Path::new(&path));
                        {
                            let mut m = handle.meeting.write();
                            m.has_audio = true;
                            m.audio_duration_ms = Some(duration_ms);
                        }
                        handle.mark_dirty();
                        let db = Arc::clone(&state.db);
                        let _ = tokio::task::spawn_blocking(move || {
                            db.set_audio_metadata(meeting_id, true, Some(duration_ms))
                        })
                        .await;
                    }
                    Some(SidecarMeta::Log(msg)) => {
                        tracing::info!(target: "audio_sidecar", "{}", msg);
                    }
                    Some(SidecarMeta::Err(msg)) => {
                        tracing::warn!(target: "audio_sidecar", "{}", msg);
                    }
                    None => break,
                }
            }
        }
    });
}

pub async fn run_private_server(
    state: Arc<AppState>,
    handle: Arc<MeetingHandle>,
    mut ctrl_rx: mpsc::UnboundedReceiver<LiveSessionControl>,
    an_key: String,
    llm_provider: String,
) -> Result<()> {
    let cancel = handle.cancel.clone();
    let meeting = handle.meeting.clone();
    let dirty = handle.dirty.clone();
    let meeting_id = meeting.read().id;
    let session_id = meeting_id.to_string();
    let (server_url, server_token) = settings::read_server_config();
    let compute_mode = settings::read_compute_mode();

    // 1. Capture via v2 Swift sidecar (shared clock, optional .m4a archive, allowlisted OCR).
    let opts = build_capture_options(&state, meeting_id);
    let capture = audio::start_capture_v2(
        &state.app_handle,
        cancel.clone(),
        opts,
        state.mic_muted_flag(),
    )
    .await?;
    *handle.sidecar_ctrl.write() = Some(capture.control.clone());
    spawn_meta_consumer(state.clone(), handle.clone(), capture.meta_rx, meeting_id);

    // 2. Broadcast PCM + spool offline during disconnects.
    let (audio_bcast, _) = tokio::sync::broadcast::channel::<bytes::Bytes>(48);
    let connected_flag = Arc::new(AtomicBool::new(false));
    {
        let bcast = audio_bcast.clone();
        let fwd_cancel = cancel.clone();
        let paused = handle.paused.clone();
        let connected = Arc::clone(&connected_flag);
        let spool_dir = state.spool_dir();
        let sid_spool = session_id.clone();
        tauri::async_runtime::spawn(async move {
            let mut rx = capture.pcm_rx;
            let mut spool = DiskSpool::new(&spool_dir, &sid_spool);
            loop {
                tokio::select! {
                    _ = fwd_cancel.cancelled() => break,
                    chunk = rx.recv() => match chunk {
                        Some(bytes) => {
                            if !paused.load(Ordering::Relaxed) {
                                if !connected.load(Ordering::Acquire) {
                                    spool.append(&bytes).await;
                                } else if spool.has_spooled() {
                                    // Connection restored; archive holds full audio for polish backfill.
                                    spool.clear().await;
                                }
                                let _ = bcast.send(bytes);
                            }
                        }
                        None => break,
                    }
                }
            }
            spool.cleanup_file();
        });
    }

    let (ctrl_bcast, _) = tokio::sync::broadcast::channel::<LiveSessionControl>(32);
    {
        let bcast = ctrl_bcast.clone();
        let fwd_cancel = cancel.clone();
        tauri::async_runtime::spawn(async move {
            loop {
                tokio::select! {
                    _ = fwd_cancel.cancelled() => break,
                    msg = ctrl_rx.recv() => match msg {
                        Some(c) => { let _ = bcast.send(c); }
                        None => break,
                    }
                }
            }
        });
    }

    // 3. Connect WS loop (skip when user explicitly picked `local` mode with no server URL).
    let (srv_tx, mut srv_rx) = mpsc::channel::<ServerEvent>(256);
    let server_does_translation = llm_provider == "server";
    if compute_mode != "local" && !server_url.trim().is_empty() {
        let bcast_audio = audio_bcast.clone();
        let bcast_ctrl = ctrl_bcast.clone();
        let cancel_ws = cancel.clone();
        let srv_tx_loop = srv_tx.clone();
        let session_id = session_id.clone();
        let handle_for_ws = handle.clone();
        let connected_ws = Arc::clone(&connected_flag);

        tauri::async_runtime::spawn(async move {
            let mut attempt: u32 = 0;
            loop {
                if cancel_ws.is_cancelled() {
                    break;
                }
                let cfg = PrivateServerConfig {
                    base_url: server_url.clone(),
                    token: server_token.clone(),
                    session_id: session_id.clone(),
                    channels: 2,
                    sample_rate: 16_000,
                    audio_mode: settings::read_audio_mode(),
                    source_language: settings::read_source_language(),
                    target_language: settings::read_target_language(),
                    translate: server_does_translation && settings::read_translate_enabled(),
                    keywords: settings::read_keywords(),
                    allowed_languages: settings::read_allowed_languages(),
                    stt_model: settings::read_stt_model(),
                    attendee_names: handle_for_ws.attendee_names.read().clone(),
                    glossary_terms: handle_for_ws.glossary_terms.read().clone(),
                    auto_repair: settings::read_auto_repair_enabled(),
                    context_terms: handle_for_ws.context_terms.read().clone(),
                    repair_denylist: handle_for_ws.repair_denylist.read().clone(),
                };

                let mut a_rx = bcast_audio.subscribe();
                let (a_tx, a_mpsc_rx) = mpsc::channel::<bytes::Bytes>(125);
                let adapter_cancel = cancel_ws.clone();
                let audio_fwd = tauri::async_runtime::spawn(async move {
                    let mut dropped_frames: u64 = 0;
                    loop {
                        tokio::select! {
                            _ = adapter_cancel.cancelled() => break,
                            r = a_rx.recv() => match r {
                                Ok(b) => {
                                    match a_tx.try_send(b) {
                                        Ok(()) => {}
                                        Err(mpsc::error::TrySendError::Full(_)) => {
                                            dropped_frames += 1;
                                            if dropped_frames == 1 || dropped_frames % 25 == 0 {
                                                tracing::warn!(dropped_frames, "audio queue full; dropping frame");
                                            }
                                        }
                                        Err(mpsc::error::TrySendError::Closed(_)) => break,
                                    }
                                }
                                Err(tokio::sync::broadcast::error::RecvError::Lagged(skipped)) => {
                                    tracing::warn!(skipped, "audio broadcast lagged");
                                    continue;
                                }
                                Err(_) => break,
                            }
                        }
                    }
                });

                let mut c_rx = bcast_ctrl.subscribe();
                let (c_tx, c_mpsc_rx) = mpsc::unbounded_channel::<LiveSessionControl>();
                let ctrl_cancel = cancel_ws.clone();
                let ctrl_fwd = tauri::async_runtime::spawn(async move {
                    loop {
                        tokio::select! {
                            _ = ctrl_cancel.cancelled() => break,
                            r = c_rx.recv() => match r {
                                Ok(mut msg) => {
                                    if !server_does_translation {
                                        if let LiveSessionControl::UpdateConfig { ref mut translate, .. } = msg {
                                            *translate = Some(false);
                                        }
                                    }
                                    if c_tx.send(msg).is_err() { break; }
                                }
                                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                                Err(_) => break,
                            }
                        }
                    }
                });

                let conn_started = Instant::now();
                let res = private_server::run_ws(
                    cfg,
                    a_mpsc_rx,
                    c_mpsc_rx,
                    srv_tx_loop.clone(),
                    cancel_ws.clone(),
                )
                .await;
                connected_ws.store(false, Ordering::Release);
                audio_fwd.abort();
                ctrl_fwd.abort();

                if cancel_ws.is_cancelled() {
                    break;
                }
                if conn_started.elapsed() >= Duration::from_secs(5) {
                    attempt = 0;
                }
                tracing::warn!(?res, attempt, "private server ws ended, reconnecting");
                if let Err(err) = res {
                    let _ = srv_tx_loop.send(ServerEvent::Error(err.to_string())).await;
                }
                attempt = attempt.saturating_add(1);
                let delay_ms = (500u64).saturating_mul(1u64 << attempt.min(4)).min(15_000);
                let _ = srv_tx_loop
                    .send(ServerEvent::Status(deepgram::DgStatus::Reconnecting {
                        attempt,
                        retry_in_ms: delay_ms,
                    }))
                    .await;
                tokio::select! {
                    _ = cancel_ws.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_millis(delay_ms)) => {}
                }
            }
            let _ = srv_tx_loop
                .send(ServerEvent::Status(deepgram::DgStatus::Disconnected))
                .await;
        });
    } else {
        state.emit_live(
            "server:status",
            json!({ "state": "ready", "detail": "On-device local recording active" }),
        );
    }

    let external_llm = if !server_does_translation && compute_mode != "local" {
        Some(Arc::new(LlmClient::from_settings(
            an_key,
            settings::read_target_language(),
        )))
    } else {
        None
    };

    let mut save_timer = tokio::time::interval(Duration::from_secs(15));
    save_timer.tick().await;
    let mut pulse_timer = tokio::time::interval(Duration::from_secs(30));
    pulse_timer.tick().await;

    let mut stt_ready_emitted = false;
    let mut last_speech_at = Instant::now();
    let mut silence_alert_sent = false;
    let mut auto_stop_deadline: Option<Instant> = None;
    let mut last_countdown_sec: Option<u64> = None;
    let mut was_paused = false;
    let mut last_pause_epoch = handle.pause_epoch.load(Ordering::Acquire);
    let mut auto_titled_live = false;
    let mut finals_since_pulse = 0usize;
    let meeting_started_at = meeting.read().started_at;

    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            _ = handle.silence_extend_notify.notified() => {
                last_speech_at = Instant::now();
                silence_alert_sent = false;
                auto_stop_deadline = None;
                last_countdown_sec = None;
                handle.silence_countdown_active.store(false, Ordering::Release);
            }
            evt = srv_rx.recv() => {
                let Some(evt) = evt else { break };
                if matches!(evt, ServerEvent::Status(deepgram::DgStatus::Connected) | ServerEvent::Ready { .. }) {
                    connected_flag.store(true, Ordering::Release);
                }
                let (saw_speech, added_final) = handle_server_event(
                    evt,
                    &state,
                    &meeting,
                    &dirty,
                    &external_llm,
                    &mut stt_ready_emitted,
                    meeting_started_at,
                )
                .await;
                if saw_speech {
                    last_speech_at = Instant::now();
                    silence_alert_sent = false;
                    if auto_stop_deadline.take().is_some() {
                        last_countdown_sec = None;
                        handle.silence_countdown_active.store(false, Ordering::Release);
                        state.emit_main(
                            "meeting:silence_countdown",
                            json!({ "silent_secs": 0, "stopping_in_secs": 0, "cancelled": true }),
                        );
                    }
                }
                if added_final {
                    finals_since_pulse += 1;
                    if !auto_titled_live {
                        maybe_trigger_live_auto_title(&state, &meeting, &mut auto_titled_live);
                    }
                }
            }
            _ = pulse_timer.tick() => {
                // Lazy P2 Live Pulse: fire ONLY when Rescue HUD is visible and >= 3 new finals arrived.
                if state.is_overlay_rescue_open() && finals_since_pulse >= 3 && !handle.paused.load(Ordering::Relaxed) {
                    finals_since_pulse = 0;
                    let st = state.clone();
                    tauri::async_runtime::spawn(async move {
                        let _ = compute_live_pulse(st, Some(meeting_id), true).await;
                    });
                }
            }
            _ = save_timer.tick() => {
                if dirty.swap(false, Ordering::AcqRel) {
                    let snap = meeting.read().clone();
                    let db = Arc::clone(&state.db);
                    tokio::task::spawn_blocking(move || {
                        if let Err(err) = db.save_meeting(&snap) {
                            tracing::warn!(?err, "SQLite autosave failed");
                        }
                    });
                }
                let should_stop = check_silence_and_auto_stop(
                    &state,
                    &handle,
                    handle.paused.load(Ordering::Relaxed),
                    handle.pause_epoch.load(Ordering::Acquire),
                    &mut last_pause_epoch,
                    &mut last_speech_at,
                    &mut silence_alert_sent,
                    &mut was_paused,
                    &mut auto_stop_deadline,
                    &mut last_countdown_sec,
                );
                if should_stop {
                    tracing::info!(meeting_id = %meeting_id, "auto-stopping silent runaway recording");
                    handle.cancel.cancel();
                    break;
                }
            }
        }
    }

    finalize_meeting(&state, &handle, &meeting, meeting_id).await;
    Ok(())
}

pub async fn run_deepgram(
    state: Arc<AppState>,
    handle: Arc<MeetingHandle>,
    dg_key: String,
    an_key: String,
) -> Result<()> {
    let cancel = handle.cancel.clone();
    let meeting = handle.meeting.clone();
    let dirty = handle.dirty.clone();
    let meeting_id = meeting.read().id;
    let meeting_started_at = meeting.read().started_at;

    let mut opts = build_capture_options(&state, meeting_id);
    opts.stereo = false;
    let capture = audio::start_capture_v2(
        &state.app_handle,
        cancel.clone(),
        opts,
        state.mic_muted_flag(),
    )
    .await?;
    *handle.sidecar_ctrl.write() = Some(capture.control.clone());
    spawn_meta_consumer(state.clone(), handle.clone(), capture.meta_rx, meeting_id);

    let (audio_bcast, _) = tokio::sync::broadcast::channel::<bytes::Bytes>(48);
    {
        let bcast = audio_bcast.clone();
        let fwd_cancel = cancel.clone();
        let paused = handle.paused.clone();
        tauri::async_runtime::spawn(async move {
            let mut rx = capture.pcm_rx;
            loop {
                tokio::select! {
                    _ = fwd_cancel.cancelled() => break,
                    chunk = rx.recv() => match chunk {
                        Some(bytes) => {
                            if !paused.load(Ordering::Relaxed) {
                                let _ = bcast.send(bytes);
                            }
                        }
                        None => break,
                    }
                }
            }
        });
    }

    let (dg_tx, mut dg_rx) = mpsc::channel::<DeepgramEvent>(256);
    {
        let cfg_template = DeepgramConfig {
            api_key: dg_key,
            language: settings::read_source_language(),
            keyterms: settings::read_keywords(),
            ..Default::default()
        };
        let bcast = audio_bcast.clone();
        let cancel_dg = cancel.clone();
        let dg_tx_for_loop = dg_tx.clone();
        tauri::async_runtime::spawn(async move {
            let mut attempt: u32 = 0;
            loop {
                if cancel_dg.is_cancelled() {
                    break;
                }
                let mut bcast_rx = bcast.subscribe();
                let (audio_mpsc_tx, audio_mpsc_rx) = mpsc::channel::<bytes::Bytes>(20);
                let adapter_cancel = cancel_dg.clone();
                let fwd = tauri::async_runtime::spawn(async move {
                    loop {
                        tokio::select! {
                            _ = adapter_cancel.cancelled() => break,
                            r = bcast_rx.recv() => match r {
                                Ok(bytes) => { let _ = audio_mpsc_tx.try_send(bytes); }
                                Err(tokio::sync::broadcast::error::RecvError::Lagged(_)) => continue,
                                Err(_) => break,
                            }
                        }
                    }
                });

                let conn_started = Instant::now();
                let res = deepgram::run(
                    cfg_template.clone(),
                    audio_mpsc_rx,
                    dg_tx_for_loop.clone(),
                    cancel_dg.clone(),
                )
                .await;
                fwd.abort();

                if cancel_dg.is_cancelled() {
                    break;
                }
                if conn_started.elapsed() >= Duration::from_secs(5) {
                    attempt = 0;
                }
                tracing::warn!(?res, attempt, "deepgram session ended, retrying");
                attempt = attempt.saturating_add(1);
                let delay_ms: u64 = (500u64)
                    .saturating_mul(1u64 << attempt.min(5))
                    .min(30_000);
                let _ = dg_tx_for_loop
                    .send(DeepgramEvent::Status(deepgram::DgStatus::Reconnecting {
                        attempt,
                        retry_in_ms: delay_ms,
                    }))
                    .await;
                tokio::select! {
                    _ = cancel_dg.cancelled() => break,
                    _ = tokio::time::sleep(Duration::from_millis(delay_ms)) => {}
                }
            }
            let _ = dg_tx_for_loop
                .send(DeepgramEvent::Status(deepgram::DgStatus::Disconnected))
                .await;
        });
    }

    let llm = Arc::new(LlmClient::from_settings(
        an_key,
        settings::read_target_language(),
    ));
    let mut pending_id: Option<(Uuid, DateTime<Utc>, String)> = None;
    let mut save_timer = tokio::time::interval(Duration::from_secs(15));
    save_timer.tick().await;
    let mut last_speech_at = Instant::now();
    let mut silence_alert_sent = false;
    let mut auto_stop_deadline: Option<Instant> = None;
    let mut last_countdown_sec: Option<u64> = None;
    let mut was_paused = false;
    let mut last_pause_epoch = handle.pause_epoch.load(Ordering::Acquire);
    let mut auto_titled_live = false;

    loop {
        tokio::select! {
            _ = cancel.cancelled() => break,
            evt = dg_rx.recv() => {
                let Some(evt) = evt else { break };
                let (saw_speech, added_final) = handle_dg_event(
                    evt,
                    &mut pending_id,
                    &state,
                    &meeting,
                    &dirty,
                    &llm,
                    meeting_started_at,
                )
                .await;
                if saw_speech {
                    last_speech_at = Instant::now();
                    silence_alert_sent = false;
                    auto_stop_deadline = None;
                    last_countdown_sec = None;
                }
                if added_final && !auto_titled_live {
                    maybe_trigger_live_auto_title(&state, &meeting, &mut auto_titled_live);
                }
            }
            _ = save_timer.tick() => {
                if dirty.swap(false, Ordering::AcqRel) {
                    let snap = meeting.read().clone();
                    let db = Arc::clone(&state.db);
                    tokio::task::spawn_blocking(move || {
                        if let Err(err) = db.save_meeting(&snap) {
                            tracing::warn!(?err, "SQLite autosave failed");
                        }
                    });
                }
                if check_silence_and_auto_stop(
                    &state,
                    &handle,
                    handle.paused.load(Ordering::Relaxed),
                    handle.pause_epoch.load(Ordering::Acquire),
                    &mut last_pause_epoch,
                    &mut last_speech_at,
                    &mut silence_alert_sent,
                    &mut was_paused,
                    &mut auto_stop_deadline,
                    &mut last_countdown_sec,
                ) {
                    tracing::info!(meeting_id = %meeting_id, "auto-stopping silent runaway recording");
                    handle.cancel.cancel();
                    break;
                }
            }
        }
    }

    finalize_meeting(&state, &handle, &meeting, meeting_id).await;
    Ok(())
}

async fn finalize_meeting(
    state: &Arc<AppState>,
    handle: &Arc<MeetingHandle>,
    meeting: &Arc<RwLock<Meeting>>,
    meeting_id: Uuid,
) {
    // Always stop the sidecar and cancel background WS/forwarder/OCR loops on EVERY exit path
    // (including silence auto-stop or stream EOF) so no orphan sidecar or reconnect storm lingers.
    let ctrl_opt = handle.sidecar_ctrl.read().clone();
    if let Some(ctrl) = ctrl_opt {
        let _ = tokio::time::timeout(
            Duration::from_millis(250),
            ctrl.send_json(json!({ "cmd": "stop" })),
        )
        .await;
    }
    handle.cancel.cancel();

    {
        let mut m = meeting.write();
        m.ended_at = Some(Utc::now());
        if audio_archive::meeting_audio_path(&state.data_dir, meeting_id).exists() {
            m.has_audio = true;
        }
    }
    let snap = meeting.read().clone();
    let db = Arc::clone(&state.db);
    let save_snap = snap.clone();
    let _ = tokio::task::spawn_blocking(move || db.save_meeting(&save_snap)).await;

    state.emit_live("meeting:stopped", snap.clone());
    state.emit_main("audio:level", json!({ "mic": 0.0, "sys": 0.0 }));
    state.clear_current();
    handle.signal_finished();
    tray::sync_tray(&state.app_handle);

    let slept = state.take_sleep_requested();
    spawn_post_stop_copilot(state.clone(), snap.clone());

    // Enqueue preemptible studio polish when local archive exists and meeting wasn't empty.
    let final_count = snap.segments.iter().filter(|s| s.is_final).count();
    if !slept && final_count >= 4 && audio_archive::meeting_audio_path(&state.data_dir, meeting_id).exists() {
        let db_q = Arc::clone(&state.db);
        if let Ok(Ok(queued_count)) = tokio::task::spawn_blocking(move || db_q.enqueue_polish(meeting_id, 1)).await {
            state.set_polish_status(PolishStatus {
                meeting_id: Some(meeting_id),
                state: "queued".to_string(),
                queued_count,
                ..Default::default()
            });
            state.polish_notify.notify_one();
        }
    }

    // Enforce retention policy (`off` | `after_polish` | `7d` | `30d` | `forever`).
    let data_dir = state.data_dir.clone();
    let retention = settings::read_archive_retention();
    let polished = state.db.completed_polish_ids();
    let _ = tokio::task::spawn_blocking(move || {
        audio_archive::sweep_expired(&data_dir, &retention, &polished)
    })
    .await;
}

async fn handle_server_event(
    evt: ServerEvent,
    state: &Arc<AppState>,
    meeting: &Arc<RwLock<Meeting>>,
    dirty: &Arc<AtomicBool>,
    external_llm: &Option<Arc<LlmClient>>,
    stt_ready_emitted: &mut bool,
    meeting_started_at: DateTime<Utc>,
) -> (bool, bool) {
    let mut saw_speech = false;
    let mut added_final = false;
    match evt {
        ServerEvent::Ready {
            stt_preset,
            stt_model,
            stt_loaded,
            llm_model,
            gpu,
            known_speakers,
        } => {
            if stt_loaded {
                *stt_ready_emitted = true;
            }
            state.emit_main(
                "server:ready",
                json!({
                    "stt_preset": stt_preset,
                    "stt_model": stt_model,
                    "stt_loaded": stt_loaded,
                    "llm_model": llm_model,
                    "gpu": gpu,
                    "known_speakers": known_speakers,
                }),
            );
            state.emit_live(
                "server:status",
                json!({
                    "state": if stt_loaded { "ready" } else { "waking" },
                    "stt_preset": if stt_preset.is_empty() { None } else { Some(&stt_preset) },
                    "stt_model": if stt_model.is_empty() { None } else { Some(&stt_model) },
                }),
            );
            if !stt_preset.is_empty() || !stt_model.is_empty() {
                state.emit_both("server:model", json!({ "preset": stt_preset, "model": stt_model }));
            }
        }
        ServerEvent::SttStatus {
            state: st,
            stt_preset,
            stt_model,
            detail,
        } => {
            if st == "ready" {
                *stt_ready_emitted = true;
            }
            state.emit_live(
                "server:status",
                json!({
                    "state": st,
                    "stt_preset": stt_preset,
                    "stt_model": stt_model,
                    "detail": detail,
                }),
            );
            if st == "ready" && (stt_preset.is_some() || stt_model.is_some()) {
                state.emit_both(
                    "server:model",
                    json!({
                        "preset": stt_preset.unwrap_or_default(),
                        "model": stt_model.unwrap_or_default(),
                    }),
                );
            }
        }
        ServerEvent::Status(s) => {
            let label = match s {
                deepgram::DgStatus::Connected => "connected",
                deepgram::DgStatus::Reconnecting { .. } => "reconnecting",
                deepgram::DgStatus::Disconnected => "disconnected",
            };
            let payload = match s {
                deepgram::DgStatus::Reconnecting {
                    attempt,
                    retry_in_ms,
                } => json!({ "status": label, "attempt": attempt, "retry_in_ms": retry_in_ms }),
                _ => json!({ "status": label }),
            };
            state.emit_main("dg:status", payload);
            match s {
                deepgram::DgStatus::Connected => {
                    state.emit_live("server:status", json!({ "state": "connected" }));
                }
                deepgram::DgStatus::Reconnecting { .. } => {
                    state.emit_live("server:status", json!({ "state": "reconnecting" }));
                }
                deepgram::DgStatus::Disconnected => {}
            }
        }
        ServerEvent::Interim {
            segment_id,
            channel,
            text,
            stable_text,
            language,
            speaker,
            speaker_color,
            is_self,
            stt_ms,
        } => {
            if !text.trim().is_empty() {
                saw_speech = true;
            }
            let id = Uuid::parse_str(&segment_id).unwrap_or_else(|_| Uuid::new_v4());
            let now = Utc::now();
            let seg = Segment {
                id,
                started_at: now,
                dutch: text,
                english: None,
                speaker,
                speaker_id: None,
                speaker_profile_id: None,
                speaker_cluster_id: None,
                speaker_color,
                speaker_confidence: None,
                channel: Some(channel),
                language,
                is_self,
                stable_text: if stable_text.is_empty() {
                    None
                } else {
                    Some(stable_text)
                },
                bookmarked: false,
                user_edited: false,
                manual_speaker_lock: false,
                offset_ms: Some((now - meeting_started_at).num_milliseconds().max(0)),
                revision: Some("draft".to_string()),
                raw_dutch: None,
                raw_english: None,
                words: Vec::new(),
                avg_logprob: None,
                confidence_source: None,
                ai_corrections: Vec::new(),
                is_final: false,
            };
            state.emit_live("segment:pending", seg);
            if !*stt_ready_emitted {
                *stt_ready_emitted = true;
                state.emit_live("server:status", json!({ "state": "ready", "stt_ms": stt_ms }));
            }
        }
        ServerEvent::Final {
            segment_id,
            channel,
            started_at,
            text,
            language,
            speaker,
            speaker_profile_id,
            speaker_cluster_id,
            speaker_color,
            speaker_confidence,
            is_self,
            needs_translation,
            stt_ms,
            words,
            avg_logprob,
            confidence_source,
        } => {
            if text.trim().is_empty() {
                return (saw_speech, added_final);
            }
            saw_speech = true;
            added_final = true;
            let id = Uuid::parse_str(&segment_id).unwrap_or_else(|_| Uuid::new_v4());
            let ts = DateTime::parse_from_rfc3339(&started_at)
                .map(|d| d.with_timezone(&Utc))
                .unwrap_or_else(|_| Utc::now());

            let translate_on = settings::read_translate_enabled();
            let will_translate_externally = external_llm.is_some()
                && translate_on
                && !lang_matches_target(&language, &settings::read_target_language());

            let english = if !translate_on || (!needs_translation && !will_translate_externally) {
                Some(text.clone())
            } else {
                None
            };

            let mapped_words: Vec<WordConfidence> = words
                .into_iter()
                .map(|rw| WordConfidence {
                    w: rw.w,
                    s: (rw.start.max(0.0) * 1000.0).round() as i64,
                    e: (rw.end.max(0.0) * 1000.0).round() as i64,
                    p: rw.p,
                })
                .collect();

            let done = Segment {
                id,
                started_at: ts,
                dutch: text.clone(),
                english,
                speaker,
                speaker_id: None,
                speaker_profile_id,
                speaker_cluster_id,
                speaker_color,
                speaker_confidence,
                channel: Some(channel),
                language,
                is_self,
                stable_text: None,
                bookmarked: false,
                user_edited: false,
                manual_speaker_lock: false,
                offset_ms: Some((ts - meeting_started_at).num_milliseconds().max(0)),
                revision: Some("draft".to_string()),
                raw_dutch: Some(text),
                raw_english: None,
                words: mapped_words,
                avg_logprob,
                confidence_source,
                ai_corrections: Vec::new(),
                is_final: true,
            };
            {
                let mut m = meeting.write();
                m.segments.push(done.clone());
            }
            dirty.store(true, Ordering::Release);
            state.emit_live("segment:upsert", done.clone());

            if stt_ms.is_some() || !*stt_ready_emitted {
                *stt_ready_emitted = true;
                state.emit_main("server:status", json!({ "state": "ready", "stt_ms": stt_ms }));
            }

            if will_translate_externally {
                if let Some(llm) = external_llm {
                    spawn_translate(state.clone(), meeting.clone(), dirty.clone(), llm.clone(), done);
                }
            }
        }
        ServerEvent::SegmentRepaired {
            segment_id,
            edits,
            repaired_text,
            english,
            needs_agent_lookup,
            flagged_spans,
        } => {
            if let Ok(id) = Uuid::parse_str(&segment_id) {
                let now_s = Utc::now().to_rfc3339();
                let (mid, emit_opt, raw_for_tier2) = {
                    let mut m = meeting.write();
                    let mid = m.id;
                    if let Some(seg) = m.segments.iter_mut().rev().find(|s| s.id == id) {
                        // NEVER clobber a human edit.
                        if seg.user_edited {
                            (mid, None, None)
                        } else {
                            let raw_snap = apply_repaired_fields(seg, &repaired_text, english);
                            for e in edits {
                                let cid = if e.id.trim().is_empty() {
                                    Uuid::new_v4().to_string()
                                } else {
                                    e.id
                                };
                                if !seg.ai_corrections.iter().any(|c| c.id == cid) {
                                    seg.ai_corrections.push(AiCorrection {
                                        id: cid,
                                        from: e.from,
                                        to: e.to,
                                        confidence: e.confidence,
                                        reason: e.reason,
                                        source: e.source,
                                        evidence_ref: e.evidence_ref,
                                        applied_at: now_s.clone(),
                                        reverted: false,
                                    });
                                }
                            }
                            let payload = build_segment_repaired_payload(mid, seg, needs_agent_lookup);
                            (mid, Some(payload), Some(raw_snap))
                        }
                    } else {
                        (mid, None, None)
                    }
                };
                if let Some(payload) = emit_opt {
                    dirty.store(true, Ordering::Release);
                    state.emit_live("segment:repaired", payload);
                }
                if needs_agent_lookup && !flagged_spans.is_empty() {
                    if let Some(raw_txt) = raw_for_tier2 {
                        let st_c = state.clone();
                        tauri::async_runtime::spawn(async move {
                            crate::agent::maybe_escalate_repair(
                                st_c,
                                mid,
                                id,
                                raw_txt,
                                flagged_spans,
                            )
                            .await;
                        });
                    }
                }
            }
        }
        ServerEvent::Translated {
            segment_id,
            translation,
            error,
        } => {
            if let Ok(id) = Uuid::parse_str(&segment_id) {
                if let Some(err) = error.as_deref().filter(|s| !s.trim().is_empty()) {
                    tracing::warn!(segment_id = %id, error = %err, "server translation failed");
                }
                if let Some(en) = translation.as_deref().filter(|s| !s.trim().is_empty()) {
                    let mut m = meeting.write();
                    if let Some(s) = m.segments.iter_mut().rev().find(|s| s.id == id) {
                        s.english = Some(en.to_string());
                        dirty.store(true, Ordering::Release);
                    }
                }
                state.emit_live(
                    "segment:translated",
                    json!({
                        "id": id,
                        "english": translation,
                        "error": error,
                    }),
                );
            }
        }
        ServerEvent::SpeakerUpdated {
            speaker_cluster_id,
            speaker_profile_id,
            speaker,
            speaker_color,
            speaker_confidence,
            is_self,
            segment_ids,
        } => {
            let id_set: HashSet<Uuid> = segment_ids
                .iter()
                .filter_map(|s| Uuid::parse_str(s).ok())
                .collect();
            let mut updated_ids: Vec<Uuid> = Vec::new();
            {
                let mut m = meeting.write();
                for seg in &mut m.segments {
                    if seg.manual_speaker_lock {
                        continue;
                    }
                    if seg.speaker_cluster_id.as_deref() == Some(speaker_cluster_id.as_str())
                        || id_set.contains(&seg.id)
                    {
                        seg.speaker = Some(speaker.clone());
                        seg.speaker_profile_id = speaker_profile_id.clone();
                        seg.speaker_cluster_id = Some(speaker_cluster_id.clone());
                        seg.speaker_color = Some(speaker_color.clone());
                        if let Some(conf) = speaker_confidence {
                            seg.speaker_confidence = Some(conf);
                        }
                        seg.is_self = is_self;
                        updated_ids.push(seg.id);
                    }
                }
            }
            if !updated_ids.is_empty() {
                dirty.store(true, Ordering::Release);
                state.emit_live(
                    "segment:speaker_updated",
                    json!({
                        "segment_ids": updated_ids,
                        "speaker": speaker,
                        "speaker_profile_id": speaker_profile_id,
                        "speaker_cluster_id": speaker_cluster_id,
                        "speaker_color": speaker_color,
                        "speaker_confidence": speaker_confidence,
                        "is_self": is_self,
                    }),
                );
            }
        }
        ServerEvent::Retract { segment_id } => {
            if let Ok(id) = Uuid::parse_str(&segment_id) {
                let removed = {
                    let mut m = meeting.write();
                    let before = m.segments.len();
                    m.segments.retain(|s| s.id != id);
                    m.segments.len() != before
                };
                if removed {
                    dirty.store(true, Ordering::Release);
                    state.emit_live("segment:retract", json!({ "id": id }));
                }
            }
        }
        ServerEvent::Error(msg) => {
            state.emit_main("error", json!({ "message": msg }));
            state.emit_live("server:status", json!({ "state": "error", "detail": msg }));
        }
        ServerEvent::Closed => {
            tracing::info!("private server session closed");
        }
    }
    (saw_speech, added_final)
}

async fn handle_dg_event(
    evt: DeepgramEvent,
    pending: &mut Option<(Uuid, DateTime<Utc>, String)>,
    state: &Arc<AppState>,
    meeting: &Arc<RwLock<Meeting>>,
    dirty: &Arc<AtomicBool>,
    llm: &Arc<LlmClient>,
    meeting_started_at: DateTime<Utc>,
) -> (bool, bool) {
    let mut saw_speech = false;
    let mut added_final = false;
    match evt {
        DeepgramEvent::Stats { bytes_since_last } => {
            let seconds = bytes_since_last as f64 / 32_000.0;
            meeting.write().cost.deepgram_audio_secs += seconds;
            if bytes_since_last > 0 {
                dirty.store(true, Ordering::Release);
            }
            emit_cost(state, meeting);
        }
        DeepgramEvent::Status(s) => {
            let label = match s {
                deepgram::DgStatus::Connected => "connected",
                deepgram::DgStatus::Reconnecting { .. } => "reconnecting",
                deepgram::DgStatus::Disconnected => "disconnected",
            };
            let payload = match s {
                deepgram::DgStatus::Reconnecting {
                    attempt,
                    retry_in_ms,
                } => json!({ "status": label, "attempt": attempt, "retry_in_ms": retry_in_ms }),
                _ => json!({ "status": label }),
            };
            state.emit_main("dg:status", payload);
        }
        DeepgramEvent::Interim { text, .. } => {
            if text.trim().is_empty() {
                return (saw_speech, added_final);
            }
            saw_speech = true;
            let (id, started_at, last_text) =
                pending.get_or_insert_with(|| (Uuid::new_v4(), Utc::now(), String::new()));
            *last_text = text.clone();
            let seg = Segment {
                id: *id,
                started_at: *started_at,
                dutch: text,
                english: None,
                speaker: None,
                speaker_id: None,
                speaker_profile_id: None,
                speaker_cluster_id: None,
                speaker_color: None,
                speaker_confidence: None,
                channel: Some("sys".to_string()),
                language: None,
                is_self: false,
                stable_text: None,
                bookmarked: false,
                user_edited: false,
                manual_speaker_lock: false,
                offset_ms: Some((*started_at - meeting_started_at).num_milliseconds().max(0)),
                revision: Some("draft".to_string()),
                raw_dutch: None,
                raw_english: None,
                words: Vec::new(),
                avg_logprob: None,
                confidence_source: None,
                ai_corrections: Vec::new(),
                is_final: false,
            };
            state.emit_live("segment:pending", seg);
        }
        DeepgramEvent::Final { text, language, .. } => {
            let trimmed = text.trim().to_string();
            let (id, started_at, _) = pending
                .take()
                .unwrap_or_else(|| (Uuid::new_v4(), Utc::now(), String::new()));
            if trimmed.is_empty() {
                return (saw_speech, added_final);
            }
            saw_speech = true;
            added_final = true;
            let translate_on = settings::read_translate_enabled();
            let target = settings::read_target_language();
            let skip_translate = !translate_on || lang_matches_target(&language, &target);
            let done = Segment {
                id,
                started_at,
                dutch: trimmed.clone(),
                english: if skip_translate { Some(trimmed.clone()) } else { None },
                speaker: None,
                speaker_id: None,
                speaker_profile_id: None,
                speaker_cluster_id: None,
                speaker_color: None,
                speaker_confidence: None,
                channel: Some("sys".to_string()),
                language,
                is_self: false,
                stable_text: None,
                bookmarked: false,
                user_edited: false,
                manual_speaker_lock: false,
                offset_ms: Some((started_at - meeting_started_at).num_milliseconds().max(0)),
                revision: Some("draft".to_string()),
                raw_dutch: Some(trimmed),
                raw_english: None,
                words: Vec::new(),
                avg_logprob: None,
                confidence_source: None,
                ai_corrections: Vec::new(),
                is_final: true,
            };
            meeting.write().segments.push(done.clone());
            dirty.store(true, Ordering::Release);
            state.emit_live("segment:upsert", done.clone());
            if !skip_translate {
                spawn_translate(state.clone(), meeting.clone(), dirty.clone(), llm.clone(), done);
            }
        }
        DeepgramEvent::UtteranceEnd => {
            if let Some((id, started_at, text)) = pending.take() {
                let trimmed = text.trim().to_string();
                if !trimmed.is_empty() {
                    saw_speech = true;
                    added_final = true;
                    let translate_on = settings::read_translate_enabled();
                    let done = Segment {
                        id,
                        started_at,
                        dutch: trimmed.clone(),
                        english: if translate_on { None } else { Some(trimmed.clone()) },
                        speaker: None,
                        speaker_id: None,
                        speaker_profile_id: None,
                        speaker_cluster_id: None,
                        speaker_color: None,
                        speaker_confidence: None,
                        channel: Some("sys".to_string()),
                        language: None,
                        is_self: false,
                        stable_text: None,
                        bookmarked: false,
                        user_edited: false,
                        manual_speaker_lock: false,
                        offset_ms: Some((started_at - meeting_started_at).num_milliseconds().max(0)),
                        revision: Some("draft".to_string()),
                        raw_dutch: Some(trimmed),
                        raw_english: None,
                        words: Vec::new(),
                        avg_logprob: None,
                        confidence_source: None,
                        ai_corrections: Vec::new(),
                        is_final: true,
                    };
                    meeting.write().segments.push(done.clone());
                    dirty.store(true, Ordering::Release);
                    state.emit_live("segment:upsert", done.clone());
                    if translate_on {
                        spawn_translate(state.clone(), meeting.clone(), dirty.clone(), llm.clone(), done);
                    }
                }
            }
        }
        DeepgramEvent::Error(msg) => {
            state.emit_main("error", json!({ "message": msg }));
        }
        DeepgramEvent::Closed => {
            tracing::info!("deepgram session closed");
        }
    }
    (saw_speech, added_final)
}

fn spawn_translate(
    state: Arc<AppState>,
    meeting: Arc<RwLock<Meeting>>,
    dirty: Arc<AtomicBool>,
    llm: Arc<LlmClient>,
    seg: Segment,
) {
    tauri::async_runtime::spawn(async move {
        match llm.translate(&seg.dutch).await {
            Ok((en, usage)) => {
                let en = en.trim().to_string();
                {
                    let mut m = meeting.write();
                    if let Some(s) = m.segments.iter_mut().rev().find(|s| s.id == seg.id) {
                        s.english = Some(en.clone());
                    }
                    m.cost.anthropic_input_tokens +=
                        usage.input_tokens + usage.cache_creation_input_tokens;
                    m.cost.anthropic_output_tokens += usage.output_tokens;
                    m.cost.anthropic_cache_read_tokens += usage.cache_read_input_tokens;
                }
                dirty.store(true, Ordering::Release);
                emit_cost(&state, &meeting);
                state.emit_live("segment:translated", json!({ "id": seg.id, "english": en }));
            }
            Err(err) => {
                tracing::warn!(?err, "translate failed");
                state.emit_live(
                    "segment:translated",
                    json!({
                        "id": seg.id,
                        "english": null,
                        "error": format!("{err}"),
                    }),
                );
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn check_silence_and_auto_stop(
    state: &Arc<AppState>,
    handle: &Arc<MeetingHandle>,
    paused: bool,
    pause_epoch: u64,
    last_pause_epoch: &mut u64,
    last_speech_at: &mut Instant,
    silence_alert_sent: &mut bool,
    was_paused: &mut bool,
    auto_stop_deadline: &mut Option<Instant>,
    last_countdown_sec: &mut Option<u64>,
) -> bool {
    if pause_epoch != *last_pause_epoch {
        *last_pause_epoch = pause_epoch;
        *last_speech_at = Instant::now();
        *silence_alert_sent = false;
        *was_paused = paused;
        *auto_stop_deadline = None;
        *last_countdown_sec = None;
        return false;
    }
    if paused {
        *last_speech_at = Instant::now();
        *was_paused = true;
        *auto_stop_deadline = None;
        return false;
    }
    if *was_paused {
        *last_speech_at = Instant::now();
        *was_paused = false;
        *silence_alert_sent = false;
        *auto_stop_deadline = None;
        return false;
    }

    let silent_secs = last_speech_at.elapsed().as_secs();
    let alert_mins = settings::read_silence_alert_mins();
    if alert_mins > 0 && !*silence_alert_sent && silent_secs >= (alert_mins as u64) * 60 {
        *silence_alert_sent = true;
        state.emit_main("meeting:silence_alert", json!({ "silent_secs": silent_secs }));
    }

    let stop_mins = settings::read_silence_auto_stop_mins();
    if stop_mins > 0 && silent_secs >= (stop_mins as u64) * 60 {
        if auto_stop_deadline.is_none() {
            *auto_stop_deadline = Some(Instant::now() + Duration::from_secs(60));
            handle.silence_countdown_active.store(true, Ordering::Release);
        }
        if let Some(deadline) = *auto_stop_deadline {
            let now = Instant::now();
            if now >= deadline {
                return true;
            }
            let remaining = (deadline - now).as_secs();
            if *last_countdown_sec != Some(remaining) {
                *last_countdown_sec = Some(remaining);
                state.emit_main(
                    "meeting:silence_countdown",
                    json!({
                        "silent_secs": silent_secs,
                        "stopping_in_secs": remaining,
                        "cancelled": false,
                    }),
                );
            }
        }
    }
    false
}

fn lang_matches_target(lang: &Option<String>, target: &str) -> bool {
    let Some(code) = lang.as_deref() else {
        return false;
    };
    let det = code.trim().to_ascii_lowercase();
    let det_base = det.split('-').next().unwrap_or(&det);
    let tgt = target.trim().to_ascii_lowercase();
    let tgt_code = match tgt.as_str() {
        "english" => "en",
        "dutch" | "flemish" => "nl",
        "german" => "de",
        "french" => "fr",
        "spanish" => "es",
        "italian" => "it",
        "portuguese" => "pt",
        "polish" => "pl",
        "russian" => "ru",
        "hindi" => "hi",
        "japanese" => "ja",
        "korean" => "ko",
        _ => tgt.get(..2).unwrap_or(""),
    };
    det_base == tgt_code
}

pub(crate) fn apply_repaired_fields(
    seg: &mut Segment,
    repaired_text: &str,
    english: Option<String>,
) -> String {
    let prev_dutch = seg.dutch.clone();
    if seg.raw_dutch.is_none() {
        seg.raw_dutch = Some(prev_dutch.clone());
    }
    if seg.raw_english.is_none() && seg.english.is_some() {
        seg.raw_english = seg.english.clone();
    }
    let raw_snap = seg.raw_dutch.clone().unwrap_or_else(|| prev_dutch.clone());
    if !repaired_text.trim().is_empty() {
        seg.dutch = repaired_text.to_string();
    }
    if let Some(en) = english.filter(|s| !s.trim().is_empty()) {
        seg.english = Some(en);
    } else if !repaired_text.trim().is_empty() && seg.english.as_deref() == Some(prev_dutch.as_str()) {
        // Keep same-language English segments synchronized with repaired text.
        seg.english = Some(seg.dutch.clone());
    }
    raw_snap
}

pub(crate) fn build_segment_repaired_payload(
    meeting_id: Uuid,
    seg: &Segment,
    needs_agent_lookup: bool,
) -> serde_json::Value {
    let mut obj = serde_json::Map::new();
    obj.insert("meeting_id".into(), json!(meeting_id));
    obj.insert("segment_id".into(), json!(seg.id));
    obj.insert("dutch".into(), json!(seg.dutch));
    if let Some(en) = seg.english.as_deref().filter(|s| !s.trim().is_empty()) {
        obj.insert("english".into(), json!(en));
    }
    obj.insert("ai_corrections".into(), json!(seg.ai_corrections));
    obj.insert("needs_agent_lookup".into(), json!(needs_agent_lookup));
    serde_json::Value::Object(obj)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_seg(dutch: &str, english: Option<&str>) -> Segment {
        Segment {
            id: Uuid::new_v4(),
            started_at: Utc::now(),
            dutch: dutch.into(),
            english: english.map(str::to_string),
            speaker: None,
            speaker_id: None,
            speaker_profile_id: None,
            speaker_cluster_id: None,
            speaker_color: None,
            speaker_confidence: None,
            channel: Some("sys".into()),
            language: Some("nl".into()),
            is_self: false,
            stable_text: None,
            bookmarked: false,
            user_edited: false,
            manual_speaker_lock: false,
            offset_ms: Some(0),
            revision: Some("draft".into()),
            raw_dutch: None,
            raw_english: None,
            words: vec![],
            avg_logprob: None,
            confidence_source: None,
            ai_corrections: vec![],
            is_final: true,
        }
    }

    #[test]
    fn repaired_payload_omits_null_english_and_preserves_existing_translation() {
        let mid = Uuid::new_v4();
        let mut pending = mk_seg("We testen Kubernetis", None);
        apply_repaired_fields(&mut pending, "We testen Kubernetes", None);
        let p1 = build_segment_repaired_payload(mid, &pending, false);
        assert!(p1.get("english").is_none(), "must omit english when None");

        let mut translated = mk_seg("We testen Kubernetis", Some("We are testing Kubernetes"));
        apply_repaired_fields(&mut translated, "We testen Kubernetes", None);
        assert_eq!(translated.english.as_deref(), Some("We are testing Kubernetes"));
        let p2 = build_segment_repaired_payload(mid, &translated, false);
        assert_eq!(p2["english"], "We are testing Kubernetes");

        let mut same_lang = mk_seg("We deploy Kubernetis", Some("We deploy Kubernetis"));
        apply_repaired_fields(&mut same_lang, "We deploy Kubernetes", None);
        assert_eq!(same_lang.english.as_deref(), Some("We deploy Kubernetes"));
        assert_eq!(same_lang.raw_dutch.as_deref(), Some("We deploy Kubernetis"));
    }
}
