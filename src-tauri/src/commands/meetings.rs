use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Duration;

use chrono::Utc;
use serde_json::json;
use tauri::{AppHandle, State};
use tokio::sync::{mpsc, Notify};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::audio_archive::{self, ArchiveStats};
use crate::calendar::{self, UpcomingMeeting};
use crate::commands::orchestrator;
use crate::commands::{default_title, send_live_update, set_audio_only_internal};
use crate::compute_router;
use crate::embeddings;
use crate::private_server;
use crate::settings;
use crate::state::{
    AppState, LiveSessionControl, Meeting, MeetingAudioInfo, MeetingBeat, MeetingHandle,
    MeetingSlide, PolishStatus, Segment, SummaryRecord, SystemComputeStatus,
};
use crate::storage::{MeetingSearchHit, MeetingSummaryRow};
use crate::tray;

pub async fn start_meeting_internal(
    title: Option<String>,
    state: Arc<AppState>,
) -> Result<Meeting, String> {
    if state.current().is_some() {
        return Err("a meeting is already running".into());
    }

    let stt_provider = settings::read_stt_provider();
    let llm_provider = settings::read_llm_provider();
    let compute_mode = settings::read_compute_mode();

    if stt_provider == "server" && compute_mode != "local" {
        settings::require_server().map_err(|e| e.to_string())?;
    } else if stt_provider != "server" {
        settings::require_deepgram().map_err(|e| e.to_string())?;
    }
    let an_key = settings::require_llm_credentials().map_err(|e| e.to_string())?;

    // Pull EventKit pre-call context ONLY if user explicitly opted into Calendar.
    let mut cal_event: Option<UpcomingMeeting> = None;
    if settings::read_calendar_enabled() && calendar::auth_status() == "authorized" {
        if let Ok(events) = calendar::list_upcoming(60).await {
            let now_iso = Utc::now().to_rfc3339();
            cal_event = calendar::active_or_next_meeting(&events, &now_iso);
        }
    }

    let resolved_title = title
        .filter(|t| !t.trim().is_empty())
        .or_else(|| cal_event.as_ref().map(|e| e.title.clone()))
        .unwrap_or_else(default_title);

    let mut meeting = Meeting::new(resolved_title);
    let mut attendee_names = Vec::new();
    let mut seed_glossary = settings::read_keywords();
    if let Some(ev) = &cal_event {
        meeting.calendar_event_id = Some(ev.id.clone());
        meeting.attendees = ev.attendees.clone();
        attendee_names = ev.attendees.clone();
        // Seed title words (capitalized / acronyms >= 3 chars) into glossary safely.
        for word in ev.title.split(|c: char| !c.is_alphanumeric() && c != '-') {
            if word.len() >= 3 && word.chars().any(|c| c.is_uppercase()) {
                if !seed_glossary.iter().any(|g| g.eq_ignore_ascii_case(word)) {
                    seed_glossary.push(word.to_string());
                }
            }
        }
        seed_glossary.truncate(40);
    }

    let cancel = CancellationToken::new();
    let (ctrl_tx, ctrl_rx) = mpsc::unbounded_channel::<LiveSessionControl>();
    let audio_only_default = settings::read_audio_only_default();
    state.set_audio_only(audio_only_default);
    state.set_visual_ocr_paused(false);

    let handle = Arc::new(MeetingHandle {
        meeting: Arc::new(parking_lot::RwLock::new(meeting.clone())),
        cancel: cancel.clone(),
        paused: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        pause_epoch: Arc::new(std::sync::atomic::AtomicU64::new(0)),
        dirty: Arc::new(std::sync::atomic::AtomicBool::new(true)),
        finished: Arc::new(Notify::new()),
        is_finished: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        control_tx: if stt_provider == "server" {
            Some(ctrl_tx)
        } else {
            None
        },
        sidecar_ctrl: Arc::new(parking_lot::RwLock::new(None)),
        glossary_terms: Arc::new(parking_lot::RwLock::new(seed_glossary)),
        attendee_names: Arc::new(parking_lot::RwLock::new(attendee_names)),
        last_pulse: Arc::new(parking_lot::RwLock::new(None)),
        silence_countdown_active: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        silence_extend_notify: Arc::new(Notify::new()),
        context_terms: Arc::new(parking_lot::RwLock::new(Vec::new())),
    });

    // Save initial meeting row immediately so slides/FKs always find it.
    let db = Arc::clone(&state.db);
    let m_init = meeting.clone();
    let meeting_id_for_pack = meeting.id;
    let _ = tokio::task::spawn_blocking(move || db.save_meeting(&m_init)).await;

    state.set_current(handle.clone());
    tray::sync_tray(&state.app_handle);
    state.emit_live("meeting:started", meeting.clone());

    // Build Pre-Call Context Pack asynchronously so startup stays instant.
    let state_for_pack = Arc::clone(&state);
    tauri::async_runtime::spawn(async move {
        let _ = crate::agent::context_pack::build_context_pack(
            &state_for_pack,
            Some(meeting_id_for_pack),
        )
        .await;
    });

    if stt_provider == "server" {
        let stt_preset = settings::read_stt_model();
        state.emit_live(
            "server:status",
            json!({
                "state": if compute_mode == "local" { "ready" } else { "waking" },
                "stt_preset": if stt_preset.is_empty() { None } else { Some(stt_preset) },
            }),
        );
    }

    let app_state = state.clone();
    tauri::async_runtime::spawn(async move {
        let res = if stt_provider == "server" {
            orchestrator::run_private_server(
                app_state.clone(),
                handle.clone(),
                ctrl_rx,
                an_key,
                llm_provider,
            )
            .await
        } else {
            let dg_key = settings::require_deepgram().unwrap_or_default();
            orchestrator::run_deepgram(app_state.clone(), handle.clone(), dg_key, an_key).await
        };

        if let Err(err) = res {
            tracing::error!(?err, "meeting loop failed");
            app_state.emit_main("error", json!({ "message": format!("meeting failed: {err}") }));
            app_state.emit_live(
                "server:status",
                json!({ "state": "error", "detail": format!("{err}") }),
            );
            handle.cancel.cancel();
            let final_meeting = handle.meeting.read().clone();
            app_state.emit_live("meeting:stopped", final_meeting);
            app_state.emit_main("audio:level", json!({ "mic": 0.0, "sys": 0.0 }));
            app_state.clear_current();
            handle.signal_finished();
            tray::sync_tray(&app_state.app_handle);
        }
    });

    Ok(meeting)
}

#[tauri::command]
pub async fn start_meeting(
    title: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<Meeting, String> {
    start_meeting_internal(title, state.inner().clone()).await
}

pub async fn stop_meeting_internal(state: Arc<AppState>) -> Result<Meeting, String> {
    let Some(handle) = state.current() else {
        return Err("no meeting in progress".into());
    };
    if let Some(tx) = &handle.control_tx {
        let _ = tx.send(LiveSessionControl::Flush);
        // Drain >= 1.5s gracefully so the final utterance isn't clipped on Stop.
        tokio::time::sleep(Duration::from_millis(1500)).await;
    }
    let ctrl_opt = handle.sidecar_ctrl.read().clone();
    if let Some(ctrl) = ctrl_opt {
        let _ = ctrl.send_json(json!({ "cmd": "stop" })).await;
    }
    let notified = handle.finished.notified();
    tokio::pin!(notified);
    notified.as_mut().enable();
    handle.cancel.cancel();
    if !handle.is_finished.load(Ordering::Acquire) {
        let _ = tokio::time::timeout(Duration::from_secs(4), notified).await;
    }
    let m = handle.meeting.read().clone();
    Ok(m)
}

#[tauri::command]
pub async fn stop_meeting(state: State<'_, Arc<AppState>>) -> Result<Meeting, String> {
    stop_meeting_internal(state.inner().clone()).await
}

#[tauri::command]
pub async fn current_meeting(state: State<'_, Arc<AppState>>) -> Result<Option<Meeting>, String> {
    Ok(state.current().map(|h| h.meeting.read().clone()))
}

pub fn set_paused_internal(paused: bool, state: &Arc<AppState>) -> Result<bool, String> {
    let Some(handle) = state.current() else {
        return Err("no meeting in progress".into());
    };
    if paused {
        if let Some(tx) = &handle.control_tx {
            let _ = tx.send(LiveSessionControl::Flush);
        }
        state.emit_main("audio:level", json!({ "mic": 0.0, "sys": 0.0 }));
    }
    handle.paused.store(paused, Ordering::Relaxed);
    handle.pause_epoch.fetch_add(1, Ordering::AcqRel);
    let ctrl_opt = handle.sidecar_ctrl.read().clone();
    if let Some(ctrl) = ctrl_opt {
        tauri::async_runtime::spawn(async move {
            let _ = ctrl
                .send_json(json!({ "cmd": "set_paused", "paused": paused }))
                .await;
        });
    }
    state.emit_live("meeting:paused", json!({ "paused": paused }));
    tray::sync_tray(&state.app_handle);
    Ok(paused)
}

#[tauri::command]
pub async fn set_paused(paused: bool, state: State<'_, Arc<AppState>>) -> Result<bool, String> {
    set_paused_internal(paused, state.inner())
}

#[tauri::command]
pub async fn is_paused(state: State<'_, Arc<AppState>>) -> Result<bool, String> {
    Ok(state
        .current()
        .map(|h| h.paused.load(Ordering::Relaxed))
        .unwrap_or(false))
}

pub fn set_mic_muted_internal(muted: bool, state: &Arc<AppState>) -> bool {
    state.set_mic_muted(muted);
    if let Some(h) = state.current() {
        let ctrl_opt = h.sidecar_ctrl.read().clone();
        if let Some(ctrl) = ctrl_opt {
            tauri::async_runtime::spawn(async move {
                let _ = ctrl
                    .send_json(json!({ "cmd": "set_mic_muted", "muted": muted }))
                    .await;
            });
        }
    }
    tracing::info!(muted, "microphone mute updated");
    state.emit_main("meeting:mic_muted", json!({ "muted": muted }));
    tray::sync_tray(&state.app_handle);
    muted
}

#[tauri::command]
pub async fn set_mic_muted(muted: bool, state: State<'_, Arc<AppState>>) -> Result<bool, String> {
    Ok(set_mic_muted_internal(muted, state.inner()))
}

#[tauri::command]
pub async fn is_mic_muted(state: State<'_, Arc<AppState>>) -> Result<bool, String> {
    Ok(state.is_mic_muted())
}

/// Silently flag the most recent final segment during a live call (bound to global `⌘⇧B`).
pub fn flag_current_moment(state: &Arc<AppState>) -> Option<Uuid> {
    let handle = state.current()?;
    handle.silence_extend_notify.notify_waiters();
    let (mid, updated_seg) = {
        let mut m = handle.meeting.write();
        let mid = m.id;
        let seg = m.segments.iter_mut().rev().find(|s| s.is_final)?;
        seg.bookmarked = true;
        (mid, seg.clone())
    };
    let sid = updated_seg.id;
    handle.mark_dirty();
    state.emit_main(
        "segment:updated",
        json!({ "meeting_id": mid, "segment": updated_seg }),
    );
    state.emit_both(
        "meeting:flag_flash",
        json!({ "segment_id": sid, "at": Utc::now() }),
    );
    Some(sid)
}

#[tauri::command]
pub async fn set_meeting_audio_only(
    audio_only: bool,
    state: State<'_, Arc<AppState>>,
) -> Result<bool, String> {
    Ok(set_audio_only_internal(audio_only, state.inner()))
}

#[tauri::command]
pub async fn set_visual_ocr_paused(
    paused: bool,
    state: State<'_, Arc<AppState>>,
) -> Result<bool, String> {
    state.set_visual_ocr_paused(paused);
    if let Some(h) = state.current() {
        let ctrl_opt = h.sidecar_ctrl.read().clone();
        if let Some(ctrl) = ctrl_opt {
            let effective =
                settings::read_visual_ocr_enabled() && !state.is_meeting_audio_only() && !paused;
            tauri::async_runtime::spawn(async move {
                let _ = ctrl
                    .send_json(json!({ "cmd": "set_visual_ocr", "enabled": effective }))
                    .await;
            });
        }
    }
    state.emit_main(
        "meeting:visual_state",
        json!({
            "capturing": !paused && !state.is_meeting_audio_only() && settings::read_visual_ocr_enabled(),
            "reason": if paused { "paused" } else { "active" }
        }),
    );
    Ok(paused)
}

#[tauri::command]
pub async fn set_meeting_title(
    title: String,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    let Some(handle) = state.current() else {
        return Err("no meeting in progress".into());
    };
    {
        let mut m = handle.meeting.write();
        m.title = title;
        m.title_edited = true;
    }
    handle.mark_dirty();
    let snapshot = handle.meeting.read().clone();
    state.emit_main("meeting:update", snapshot);
    Ok(())
}

#[tauri::command]
pub async fn set_meeting_notes(
    id: Option<Uuid>,
    notes: String,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    if let Some(handle) = state.current() {
        let live_id = handle.meeting.read().id;
        if id.map(|i| i == live_id).unwrap_or(true) {
            handle.meeting.write().notes = notes;
            handle.mark_dirty();
            let snap = handle.meeting.read().clone();
            state.emit_main("meeting:update", snap);
            return Ok(());
        }
    }
    let Some(meeting_id) = id else {
        return Err("no meeting".into());
    };
    let db = Arc::clone(&state.db);
    let state_clone = state.inner().clone();
    tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = db.load_meeting(meeting_id)?;
        m.notes = notes;
        db.save_meeting(&m)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
    .map(|m| state_clone.emit_main("meeting:update", m))
}

#[tauri::command]
pub async fn set_meeting_tags(
    id: Option<Uuid>,
    tags: Vec<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    let tags: Vec<String> = tags
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    if let Some(handle) = state.current() {
        let live_id = handle.meeting.read().id;
        if id.map(|i| i == live_id).unwrap_or(true) {
            handle.meeting.write().tags = tags;
            handle.mark_dirty();
            let snap = handle.meeting.read().clone();
            state.emit_main("meeting:update", snap);
            return Ok(());
        }
    }
    let Some(meeting_id) = id else {
        return Err("no meeting".into());
    };
    let db = Arc::clone(&state.db);
    let state_clone = state.inner().clone();
    tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = db.load_meeting(meeting_id)?;
        m.tags = tags;
        db.save_meeting(&m)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
    .map(|m| state_clone.emit_main("meeting:update", m))
}

#[tauri::command]
pub async fn set_meeting_no_mcp(
    id: Uuid,
    no_mcp: bool,
    state: State<'_, Arc<AppState>>,
) -> Result<bool, String> {
    if let Some(h) = state.current().filter(|h| h.meeting.read().id == id) {
        h.meeting.write().no_mcp = no_mcp;
        h.mark_dirty();
    }
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || db.set_no_mcp(id, no_mcp))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn toggle_segment_bookmark(
    meeting_id: Option<Uuid>,
    segment_id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<bool, String> {
    let live_handle = state.current().filter(|h| match meeting_id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    if let Some(handle) = live_handle {
        let (mid, updated_seg) = {
            let mut m = handle.meeting.write();
            let mid = m.id;
            let seg = m
                .segments
                .iter_mut()
                .rev()
                .find(|s| s.id == segment_id)
                .ok_or_else(|| "segment not found".to_string())?;
            seg.bookmarked = !seg.bookmarked;
            (mid, seg.clone())
        };
        handle.mark_dirty();
        let bookmarked = updated_seg.bookmarked;
        state.emit_main(
            "segment:updated",
            json!({ "meeting_id": mid, "segment": updated_seg }),
        );
        return Ok(bookmarked);
    }

    let Some(mid) = meeting_id else {
        return Err("no meeting selected".into());
    };
    let db = Arc::clone(&state.db);
    let updated_seg = tokio::task::spawn_blocking(move || -> anyhow::Result<Segment> {
        let mut m = db.load_meeting(mid)?;
        let seg = m
            .segments
            .iter_mut()
            .find(|s| s.id == segment_id)
            .ok_or_else(|| anyhow::anyhow!("segment not found"))?;
        seg.bookmarked = !seg.bookmarked;
        let cloned = seg.clone();
        db.save_meeting(&m)?;
        Ok(cloned)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let bookmarked = updated_seg.bookmarked;
    state.emit_main(
        "segment:updated",
        json!({ "meeting_id": mid, "segment": updated_seg }),
    );
    Ok(bookmarked)
}

#[tauri::command]
pub async fn edit_segment_text(
    meeting_id: Option<Uuid>,
    segment_id: Uuid,
    dutch: String,
    english: Option<String>,
    add_keyword: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<Segment, String> {
    let clean_dutch = dutch.trim().to_string();
    if clean_dutch.is_empty() {
        return Err("segment text cannot be empty".into());
    }
    let clean_english = english.map(|e| e.trim().to_string());

    let live_handle = state.current().filter(|h| match meeting_id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let (resolved_mid, updated_seg) = if let Some(handle) = live_handle {
        let res = {
            let mut m = handle.meeting.write();
            let mid = m.id;
            let seg = m
                .segments
                .iter_mut()
                .rev()
                .find(|s| s.id == segment_id)
                .ok_or_else(|| "segment not found".to_string())?;
            seg.dutch = clean_dutch;
            if let Some(en) = clean_english {
                seg.english = if en.is_empty() { None } else { Some(en) };
            }
            seg.user_edited = true;
            (mid, seg.clone())
        };
        handle.mark_dirty();
        res
    } else {
        let Some(mid) = meeting_id else {
            return Err("no meeting selected".into());
        };
        let db = Arc::clone(&state.db);
        let seg = tokio::task::spawn_blocking(move || -> anyhow::Result<Segment> {
            let mut m = db.load_meeting(mid)?;
            let seg = m
                .segments
                .iter_mut()
                .find(|s| s.id == segment_id)
                .ok_or_else(|| anyhow::anyhow!("segment not found"))?;
            seg.dutch = clean_dutch;
            if let Some(en) = clean_english {
                seg.english = if en.is_empty() { None } else { Some(en) };
            }
            seg.user_edited = true;
            let cloned = seg.clone();
            db.save_meeting(&m)?;
            Ok(cloned)
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
        (mid, seg)
    };

    if let Some(kw) = add_keyword
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
    {
        let updated_keywords = tokio::task::spawn_blocking(move || settings::add_keyword(&kw))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        send_live_update(
            state.inner(),
            None,
            None,
            None,
            None,
            Some(updated_keywords),
            None,
            None,
            None,
            None,
            None,
        );
    }

    state.emit_main(
        "segment:updated",
        json!({ "meeting_id": resolved_mid, "segment": updated_seg }),
    );
    Ok(updated_seg)
}

#[tauri::command]
pub async fn list_meetings(
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<MeetingSummaryRow>, String> {
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || db.list_meetings())
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn search_meetings(
    query: String,
    speaker: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<MeetingSearchHit>, String> {
    let db = Arc::clone(&state.db);
    let live_snap = state.current().map(|h| h.meeting.read().clone());
    tokio::task::spawn_blocking(move || {
        db.search_meetings_fast(&query, speaker.as_deref(), live_snap.as_ref())
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn hybrid_search_meetings(
    query: String,
    speaker: Option<String>,
    limit: Option<usize>,
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<MeetingSearchHit>, String> {
    let max_hits = limit.unwrap_or(30).clamp(1, 100);
    let q_trim = query.trim().to_string();

    // Try server neural embedding for query (0 MiB VRAM CPU ONNX) if reachable; fallback to local-ngram-v1.
    let (server_url, server_tok) = settings::read_server_config();
    let neural_vec = if !q_trim.is_empty()
        && !server_url.trim().is_empty()
        && settings::read_compute_mode() != "local"
    {
        tokio::time::timeout(
            Duration::from_millis(900),
            private_server::embed_texts(&server_url, &server_tok, &[q_trim.clone()], "query"),
        )
        .await
        .ok()
        .and_then(|r| r.ok())
        .and_then(|resp| {
            resp.vectors.into_iter().next().map(|v| {
                (format!("neural:{}", resp.model), embeddings::normalize_copy(v))
            })
        })
    } else {
        None
    };

    let db = Arc::clone(&state.db);
    let live_snap = state.current().map(|h| h.meeting.read().clone());
    tokio::task::spawn_blocking(move || {
        if let Some((model, qv)) = neural_vec {
            db.hybrid_search(
                &q_trim,
                speaker.as_deref(),
                Some((&model, &qv)),
                max_hits,
                false,
                live_snap.as_ref(),
            )
        } else {
            let qv = embeddings::embed_local(&q_trim);
            db.hybrid_search(
                &q_trim,
                speaker.as_deref(),
                if q_trim.is_empty() {
                    None
                } else {
                    Some((embeddings::LOCAL_MODEL_ID, &qv))
                },
                max_hits,
                false,
                live_snap.as_ref(),
            )
        }
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn reindex_embeddings(
    state: State<'_, Arc<AppState>>,
) -> Result<serde_json::Value, String> {
    let db = Arc::clone(&state.db);
    let ids = tokio::task::spawn_blocking(move || db.list_all_meeting_ids())
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;

    let (server_url, server_tok) = settings::read_server_config();
    let use_server = !server_url.trim().is_empty() && settings::read_compute_mode() != "local";
    let mut indexed_chunks = 0usize;
    let mut used_model = embeddings::LOCAL_MODEL_ID.to_string();

    for mid in ids {
        let db_l = Arc::clone(&state.db);
        let Ok(Ok((meeting, slides))) = tokio::task::spawn_blocking(move || -> anyhow::Result<_> {
            Ok((db_l.load_meeting(mid)?, db_l.get_slides(mid)?))
        })
        .await
        else {
            continue;
        };

        let chunks = embeddings::build_meeting_chunks(&meeting, &slides);
        if chunks.is_empty() {
            continue;
        }
        let texts: Vec<String> = chunks.iter().map(|c| c.4.clone()).collect();

        // Always build local offline index so airplane/offline search works immediately.
        let local_rows: Vec<_> = chunks
            .iter()
            .map(|(cid, src, sid, off, txt)| {
                (
                    cid.clone(),
                    src.clone(),
                    sid.clone(),
                    *off,
                    txt.clone(),
                    embeddings::embed_local(txt),
                )
            })
            .collect();
        let db_s = Arc::clone(&state.db);
        let _ = tokio::task::spawn_blocking(move || {
            db_s.upsert_embeddings(mid, embeddings::LOCAL_MODEL_ID, &local_rows)
        })
        .await;
        indexed_chunks += chunks.len();

        if use_server {
            if let Ok(resp) =
                private_server::embed_texts(&server_url, &server_tok, &texts, "passage").await
            {
                if resp.vectors.len() == chunks.len() {
                    let model_tag = format!("neural:{}", resp.model);
                    used_model = model_tag.clone();
                    let neural_rows: Vec<_> = chunks
                        .iter()
                        .zip(resp.vectors.into_iter())
                        .map(|((cid, src, sid, off, txt), v)| {
                            (
                                cid.clone(),
                                src.clone(),
                                sid.clone(),
                                *off,
                                txt.clone(),
                                embeddings::normalize_copy(v),
                            )
                        })
                        .collect();
                    let db_n = Arc::clone(&state.db);
                    let _ = tokio::task::spawn_blocking(move || {
                        db_n.upsert_embeddings(mid, &model_tag, &neural_rows)
                    })
                    .await;
                }
            }
        }
    }

    Ok(json!({ "indexed_chunks": indexed_chunks, "model": used_model }))
}

#[tauri::command]
pub async fn load_meeting(id: Uuid, state: State<'_, Arc<AppState>>) -> Result<Meeting, String> {
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || db.load_meeting(id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_meeting(id: Uuid, state: State<'_, Arc<AppState>>) -> Result<(), String> {
    let db = Arc::clone(&state.db);
    let data_dir = state.data_dir.clone();
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        db.delete_meeting(id)?;
        // Wipe both audio archive and slide thumbnails cleanly.
        let _ = audio_archive::delete_meeting_media(&data_dir, id);
        Ok(())
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn rename_meeting(
    id: Uuid,
    title: String,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    if let Some(handle) = state.current() {
        if handle.meeting.read().id == id {
            {
                let mut m = handle.meeting.write();
                m.title = title.clone();
                m.title_edited = true;
            }
            handle.mark_dirty();
            let snap = handle.meeting.read().clone();
            state.emit_main("meeting:update", snap);
            return Ok(());
        }
    }
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let mut m = db.load_meeting(id)?;
        m.title = title;
        m.title_edited = true;
        db.save_meeting(&m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn merge_meetings(
    source: Uuid,
    target: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    if source == target {
        return Err("cannot merge a meeting into itself".into());
    }
    if let Some(handle) = state.current() {
        let live = handle.meeting.read().id;
        if live == source || live == target {
            return Err("stop the active meeting before merging".into());
        }
    }
    let db = Arc::clone(&state.db);
    let data_dir = state.data_dir.clone();
    tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
        let (rewrites, adopted_audio, staged_files) =
            audio_archive::stage_copy_media_for_merge(&data_dir, source, target)?;
        match db.merge_meetings_tx(source, target, &rewrites, adopted_audio) {
            Ok(_merged) => {
                let _ = audio_archive::delete_meeting_media(&data_dir, source);
                Ok(())
            }
            Err(err) => {
                for p in staged_files {
                    let _ = std::fs::remove_file(p);
                }
                Err(err)
            }
        }
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    // Schedule non-blocking local embedding reindex for the merged meeting.
    let db_idx = Arc::clone(&state.db);
    tauri::async_runtime::spawn(async move {
        let _ = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            let m = db_idx.load_meeting(target)?;
            let slides = db_idx.get_slides(target)?;
            let chunks = embeddings::build_meeting_chunks(&m, &slides);
            let rows: Vec<_> = chunks
                .into_iter()
                .map(|(cid, src, sid, off, txt)| {
                    let v = embeddings::embed_local(&txt);
                    (cid, src, sid, off, txt, v)
                })
                .collect();
            db_idx.upsert_embeddings(target, embeddings::LOCAL_MODEL_ID, &rows)?;
            Ok(())
        })
        .await;
    });

    Ok(())
}

#[tauri::command]
pub async fn get_meeting_summaries(
    id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<SummaryRecord>, String> {
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || db.get_summaries(id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn get_meeting_beats(
    id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<MeetingBeat>, String> {
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || db.get_beats(id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn get_meeting_slides(
    id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<MeetingSlide>, String> {
    let db = Arc::clone(&state.db);
    let mut slides = tokio::task::spawn_blocking(move || db.get_slides(id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    for sl in &mut slides {
        sl.thumb_url = crate::commands::asset_url_for_path(&sl.thumb_path);
    }
    Ok(slides)
}

#[tauri::command]
pub async fn delete_meeting_slide(
    meeting_id: Uuid,
    slide_id: String,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    let db = Arc::clone(&state.db);
    let data_dir = state.data_dir.clone();
    let sid_db = slide_id.clone();
    let thumb_opt = tokio::task::spawn_blocking(move || db.delete_slide(meeting_id, &sid_db))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    if let Some(thumb_path) = thumb_opt {
        let _ = tokio::task::spawn_blocking(move || {
            if let Err(err) = audio_archive::delete_slide_thumb(&data_dir, meeting_id, &thumb_path)
            {
                tracing::warn!(?err, %meeting_id, "failed to unlink deleted slide thumbnail");
            }
        })
        .await;
    }
    state.emit_main(
        "slide:deleted",
        json!({ "meeting_id": meeting_id, "slide_id": slide_id }),
    );
    Ok(())
}

#[tauri::command]
pub async fn delete_all_meeting_slides(
    meeting_id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<serde_json::Value, String> {
    let db = Arc::clone(&state.db);
    let data_dir = state.data_dir.clone();
    let (deleted_count, paths) =
        tokio::task::spawn_blocking(move || db.delete_meeting_slides(meeting_id))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
    let _ = tokio::task::spawn_blocking(move || {
        for p in paths {
            let _ = audio_archive::delete_slide_thumb(&data_dir, meeting_id, &p);
        }
        if let Err(err) = audio_archive::delete_meeting_slides_dir(&data_dir, meeting_id) {
            tracing::warn!(?err, %meeting_id, "failed to remove meeting slides dir");
        }
    })
    .await;
    state.emit_main("slides:cleared", json!({ "meeting_id": meeting_id }));
    Ok(json!({ "deleted_count": deleted_count }))
}

#[tauri::command]
pub async fn get_meeting_audio_info(
    id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<MeetingAudioInfo, String> {
    let path = audio_archive::meeting_audio_path(&state.data_dir, id);
    let retention = settings::read_archive_retention();
    if !path.exists() {
        return Ok(MeetingAudioInfo {
            exists: false,
            path: None,
            url: None,
            duration_ms: None,
            size_bytes: 0,
            retention,
        });
    }
    let size_bytes = std::fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
    let path_str = path.to_string_lossy().to_string();
    let url = crate::commands::asset_url_for_path(&path_str);
    let db = Arc::clone(&state.db);
    let duration_ms = tokio::task::spawn_blocking(move || {
        db.load_meeting(id).ok().and_then(|m| m.audio_duration_ms)
    })
    .await
    .ok()
    .flatten();
    Ok(MeetingAudioInfo {
        exists: true,
        path: Some(path_str),
        url: Some(url),
        duration_ms,
        size_bytes,
        retention,
    })
}

#[tauri::command]
pub async fn delete_meeting_audio(
    id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    audio_archive::delete_meeting_audio(&state.data_dir, id).map_err(|e| e.to_string())?;
    let db = Arc::clone(&state.db);
    let _ = tokio::task::spawn_blocking(move || db.clear_audio_flag(id)).await;
    Ok(())
}

#[tauri::command]
pub async fn wipe_all_audio(state: State<'_, Arc<AppState>>) -> Result<serde_json::Value, String> {
    let freed_bytes = audio_archive::wipe_all_audio(&state.data_dir).map_err(|e| e.to_string())?;
    let db = Arc::clone(&state.db);
    let _ = tokio::task::spawn_blocking(move || db.clear_all_audio_flags()).await;
    Ok(json!({ "freed_bytes": freed_bytes }))
}

#[tauri::command]
pub async fn get_archive_stats(state: State<'_, Arc<AppState>>) -> Result<serde_json::Value, String> {
    let ArchiveStats {
        total_bytes,
        file_count,
    } = audio_archive::stats(&state.data_dir);
    Ok(json!({
        "total_bytes": total_bytes,
        "file_count": file_count,
        "retention": settings::read_archive_retention(),
    }))
}

#[tauri::command]
pub async fn enqueue_meeting_polish(
    id: Uuid,
    priority: Option<i32>,
    state: State<'_, Arc<AppState>>,
) -> Result<PolishStatus, String> {
    let db = Arc::clone(&state.db);
    let prio = priority.unwrap_or(5);
    let queued_count = tokio::task::spawn_blocking(move || db.enqueue_polish(id, prio))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let st = PolishStatus {
        meeting_id: Some(id),
        state: "queued".to_string(),
        queued_count,
        ..Default::default()
    };
    state.set_polish_status(st.clone());
    state.polish_notify.notify_one();
    Ok(st)
}

#[tauri::command]
pub async fn cancel_meeting_polish(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<PolishStatus, String> {
    state.preempt_polish();
    if let Some(mid) = id {
        let db = Arc::clone(&state.db);
        let _ = tokio::task::spawn_blocking(move || {
            db.update_polish_job_state(mid, "idle", None)
        })
        .await;
    }
    let st = PolishStatus {
        meeting_id: id,
        state: "idle".to_string(),
        queued_count: state.db.queued_polish_count(),
        ..Default::default()
    };
    state.set_polish_status(st.clone());
    Ok(st)
}

#[tauri::command]
pub async fn get_polish_status(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<PolishStatus, String> {
    let cur = state.current_polish_status();
    if id.is_none() || cur.meeting_id == id {
        return Ok(cur);
    }
    Ok(PolishStatus {
        meeting_id: id,
        state: "idle".to_string(),
        queued_count: state.db.queued_polish_count(),
        ..Default::default()
    })
}

#[tauri::command]
pub async fn get_calendar_status() -> Result<serde_json::Value, String> {
    Ok(json!({
        "status": calendar::auth_status(),
        "enabled": settings::read_calendar_enabled(),
    }))
}

#[tauri::command]
pub async fn connect_calendar() -> Result<serde_json::Value, String> {
    let granted = calendar::request_access().await?;
    tokio::task::spawn_blocking(move || {
        settings::set_v2_settings(settings::V2SettingsPatch {
            calendar_enabled: Some(granted),
            ..Default::default()
        })
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    let upcoming = if granted {
        calendar::list_upcoming(180).await.unwrap_or_default()
    } else {
        vec![]
    };
    Ok(json!({
        "status": calendar::auth_status(),
        "enabled": granted,
        "upcoming": upcoming,
    }))
}

#[tauri::command]
pub async fn get_upcoming_meetings(
    window_mins: Option<u32>,
) -> Result<Vec<UpcomingMeeting>, String> {
    if !settings::read_calendar_enabled() || calendar::auth_status() != "authorized" {
        return Ok(vec![]);
    }
    calendar::list_upcoming(window_mins.unwrap_or(180)).await
}

#[tauri::command]
pub async fn get_system_compute_status(
    state: State<'_, Arc<AppState>>,
) -> Result<SystemComputeStatus, String> {
    Ok(compute_router::gather_compute_status(state.inner()).await)
}

pub async fn load_meeting_for_export(
    id: Option<Uuid>,
    state: &State<'_, Arc<AppState>>,
) -> Result<Meeting, String> {
    if let Some(handle) = state.current() {
        let live_id = handle.meeting.read().id;
        if id.map(|i| i == live_id).unwrap_or(true) {
            return Ok(handle.meeting.read().clone());
        }
    }
    let Some(meeting_id) = id else {
        return Err("no meeting".into());
    };
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || db.load_meeting(meeting_id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[allow(dead_code)]
pub fn unused_app_handle_anchor(_: &AppHandle) {}
