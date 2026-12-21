use std::sync::atomic::Ordering;
use std::sync::Arc;
use std::time::Instant;

use anyhow::Result;
use chrono::Utc;
use parking_lot::RwLock;
use serde_json::json;
use tauri::State;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::anthropic::ChatStreamEvent;
use crate::commands::meetings::load_meeting_for_export;
use crate::commands::{is_default_title, merge_tags, write_to_downloads_unique, AskHandle, AutoTitleResult, SummaryResult};
use crate::llm::{self, LlmClient};
use crate::private_server;
use crate::settings;
use crate::state::{AppState, ChatMessage, IdiomNote, LivePulse, LiveRescueResult, Meeting, SummaryRecord};

/// Triggered from the tray or global shortcut: opens the Rescue Sheet and emits initial mode.
#[allow(dead_code)]
pub fn trigger_rescue_from_tray(state: &Arc<AppState>) {
    state.set_overlay_rescue_open(true);
    state.emit_both(
        "hud:rescue_toggle",
        json!({ "open": true, "initial_mode": "catch_up" }),
    );
}

#[tauri::command]
pub async fn request_live_pulse(
    meeting_id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<LivePulse, String> {
    compute_live_pulse(state.inner().clone(), meeting_id, false).await
}

pub async fn compute_live_pulse(
    state: Arc<AppState>,
    meeting_id: Option<Uuid>,
    skip_if_busy: bool,
) -> Result<LivePulse, String> {
    let target_lang = settings::read_target_language();
    let (mid, aliased, alias_map, prev_topic, glossary, no_external_llm) = if let Some(h) = state.current().filter(|h| {
        meeting_id.map(|id| id == h.meeting.read().id).unwrap_or(true)
    }) {
        let m = h.meeting.read();
        let (a, map) = llm::build_aliased_window(&m.segments, 30);
        let prev = h.last_pulse.read().as_ref().map(|p| p.now_topic.clone());
        let g = h.glossary_terms.read().clone();
        (m.id, a, map, prev, g, m.no_external_llm)
    } else if let Some(mid) = meeting_id {
        let db = Arc::clone(&state.db);
        let m = tokio::task::spawn_blocking(move || db.load_meeting(mid))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let (a, map) = llm::build_aliased_window(&m.segments, 30);
        (m.id, a, map, None, settings::read_keywords(), m.no_external_llm)
    } else {
        return Err("no active meeting".into());
    };

    if aliased.is_empty() {
        return Err("no finalized transcript yet".into());
    }

    let (server_url, server_tok) = settings::read_server_config();
    let use_server = (no_external_llm || settings::read_llm_live_provider() == "server")
        && settings::read_compute_mode() != "local"
        && !server_url.trim().is_empty();

    let pulse = if use_server {
        match private_server::live_pulse(
            &server_url,
            &server_tok,
            Some(&mid.to_string()),
            &aliased,
            &target_lang,
            prev_topic.as_deref(),
            &glossary,
        )
        .await
        {
            Ok(Some(resp)) => LivePulse {
                meeting_id: mid,
                now_topic: resp.now_topic,
                rolling_2m_digest: resp.rolling_2m_digest,
                open_question_for_me: resp.open_question_for_me,
                idiom_notes: resp
                    .idiom_notes
                    .into_iter()
                    .map(|n| IdiomNote {
                        seg_id: llm::resolve_aliases(std::slice::from_ref(&n.seg_alias), &alias_map)
                            .into_iter()
                            .next(),
                        term: n.term,
                        explanation: n.explanation,
                        seg_alias: n.seg_alias,
                    })
                    .collect(),
                cited_segment_ids: llm::resolve_aliases(&resp.cited_aliases, &alias_map),
                updated_at: Utc::now(),
                source: "server".to_string(),
            },
            Ok(None) => {
                // HTTP 429 — higher-priority P0/P1 work active; return previous pulse cleanly.
                if let Some(h) = state.current() {
                    if let Some(prev) = h.last_pulse.read().clone() {
                        return Ok(prev);
                    }
                }
                if skip_if_busy {
                    return Err("server busy with higher-priority translation".into());
                }
                return Err("server busy, try again in a moment".into());
            }
            Err(err) => return Err(err.to_string()),
        }
    } else {
        let an_key = settings::require_anthropic().unwrap_or_default();
        let client = LlmClient::from_settings_for_task("live", an_key, target_lang.clone(), no_external_llm, None);
        let parsed = client
            .live_pulse_fallback(&aliased, &target_lang, prev_topic.as_deref(), &glossary)
            .await
            .map_err(|e| e.to_string())?;
        LivePulse {
            meeting_id: mid,
            now_topic: parsed.now_topic,
            rolling_2m_digest: parsed.rolling_2m_digest,
            open_question_for_me: parsed.open_question_for_me,
            idiom_notes: parsed
                .idiom_notes
                .into_iter()
                .map(|n| IdiomNote {
                    seg_id: llm::resolve_aliases(std::slice::from_ref(&n.seg_alias), &alias_map)
                        .into_iter()
                        .next(),
                    term: n.term,
                    explanation: n.explanation,
                    seg_alias: n.seg_alias,
                })
                .collect(),
            cited_segment_ids: llm::resolve_aliases(&parsed.cited_aliases, &alias_map),
            updated_at: Utc::now(),
            source: "fallback".to_string(),
        }
    };

    if let Some(h) = state.current().filter(|h| h.meeting.read().id == mid) {
        *h.last_pulse.write() = Some(pulse.clone());
    }
    state.emit_live("live:pulse", pulse.clone());
    Ok(pulse)
}

#[tauri::command]
pub async fn live_rescue(
    mode: String,
    question: Option<String>,
    meeting_id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<LiveRescueResult, String> {
    let t0 = Instant::now();
    let mode_norm = match mode.trim().to_ascii_lowercase().as_str() {
        "catch_up" => "catch_up",
        "explain_last" => "explain_last",
        "draft_reply" => "draft_reply",
        _ => "ask",
    };
    let max_finals = match mode_norm {
        "explain_last" | "draft_reply" => 15,
        _ => 60,
    };
    let target_lang = settings::read_target_language();

    let live_handle = state.current().filter(|h| match meeting_id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let (mid, aliased, alias_map, history, glossary, no_external_llm) = if let Some(h) = &live_handle {
        let m = h.meeting.read();
        let (a, map) = llm::build_aliased_window(&m.segments, max_finals);
        let hist: Vec<(String, String)> = m
            .chat
            .iter()
            .rev()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .map(|c| (c.role, c.content))
            .collect();
        let g = h.glossary_terms.read().clone();
        (m.id, a, map, hist, g, m.no_external_llm)
    } else if let Some(mid) = meeting_id {
        let db = Arc::clone(&state.db);
        let m = tokio::task::spawn_blocking(move || db.load_meeting(mid))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        let (a, map) = llm::build_aliased_window(&m.segments, max_finals);
        let hist: Vec<(String, String)> = m
            .chat
            .iter()
            .rev()
            .take(8)
            .cloned()
            .collect::<Vec<_>>()
            .into_iter()
            .rev()
            .map(|c| (c.role, c.content))
            .collect();
        (m.id, a, map, hist, settings::read_keywords(), m.no_external_llm)
    } else {
        return Err("no active meeting".into());
    };

    if aliased.is_empty() {
        return Err("no transcript segments available yet".into());
    }

    let (server_url, server_tok) = settings::read_server_config();
    let use_server = (no_external_llm || settings::read_agent_provider() == "server")
        && settings::read_compute_mode() != "local"
        && !server_url.trim().is_empty();

    let result = if use_server {
        let resp = private_server::live_rescue(
            &server_url,
            &server_tok,
            Some(&mid.to_string()),
            mode_norm,
            question.as_deref(),
            &aliased,
            &history,
            &target_lang,
            &glossary,
        )
        .await
        .map_err(|e| e.to_string())?;
        LiveRescueResult {
            mode: mode_norm.to_string(),
            answer: resp.answer,
            cited_segment_ids: llm::resolve_aliases(&resp.cited_aliases, &alias_map),
            source_segment_id: resp
                .source_alias
                .as_deref()
                .and_then(|a| llm::resolve_aliases(&[a.to_string()], &alias_map).into_iter().next()),
            source: "server".to_string(),
            latency_ms: resp.latency_ms.unwrap_or_else(|| t0.elapsed().as_millis() as u64),
        }
    } else {
        let an_key = settings::require_anthropic().unwrap_or_default();
        let agent_model = settings::read_agent_model();
        let client = LlmClient::from_settings_for_task(
            "agent",
            an_key,
            target_lang.clone(),
            no_external_llm,
            Some(&agent_model),
        );
        let parsed = client
            .live_rescue_fallback(mode_norm, question.as_deref(), &aliased, &target_lang, &glossary)
            .await
            .map_err(|e| e.to_string())?;
        LiveRescueResult {
            mode: mode_norm.to_string(),
            answer: parsed.answer,
            cited_segment_ids: llm::resolve_aliases(&parsed.cited_aliases, &alias_map),
            source_segment_id: parsed
                .source_alias
                .as_deref()
                .and_then(|a| llm::resolve_aliases(&[a.to_string()], &alias_map).into_iter().next()),
            source: "cloud".to_string(),
            latency_ms: t0.elapsed().as_millis() as u64,
        }
    };

    // Persist Live Rescue turn into meeting chat history so multi-turn threads survive close/reopen.
    let user_prompt_label = question
        .clone()
        .filter(|q| !q.trim().is_empty())
        .unwrap_or_else(|| match mode_norm {
            "catch_up" => "Catch me up (last 2 min)".to_string(),
            "explain_last" => "Explain last utterance".to_string(),
            "draft_reply" => "Draft a 1-line reply".to_string(),
            _ => "Quick question".to_string(),
        });

    if let Some(h) = live_handle {
        {
            let mut m = h.meeting.write();
            m.chat.push(ChatMessage {
                role: "user".into(),
                content: user_prompt_label,
                at: Utc::now(),
            });
            m.chat.push(ChatMessage {
                role: "assistant".into(),
                content: result.answer.clone(),
                at: Utc::now(),
            });
        }
        h.mark_dirty();
    } else {
        let db = Arc::clone(&state.db);
        let ans = result.answer.clone();
        let _ = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            let mut m = db.load_meeting(mid)?;
            m.chat.push(ChatMessage {
                role: "user".into(),
                content: user_prompt_label,
                at: Utc::now(),
            });
            m.chat.push(ChatMessage {
                role: "assistant".into(),
                content: ans,
                at: Utc::now(),
            });
            db.save_meeting(&m)?;
            Ok(())
        })
        .await;
    }

    Ok(result)
}

pub async fn run_auto_title(
    state: Arc<AppState>,
    id: Option<Uuid>,
    force_overwrite: bool,
) -> Result<AutoTitleResult, String> {
    let live_handle = state.current().filter(|h| match id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let (target_id, transcript, no_external_llm) = if let Some(handle) = live_handle {
        let m = handle.meeting.read();
        if !force_overwrite && m.title_edited {
            return Ok(AutoTitleResult {
                id: m.id,
                title: m.title.clone(),
                tags: m.tags.clone(),
            });
        }
        (m.id, m.source_text(), m.no_external_llm)
    } else {
        let Some(mid) = id else {
            return Err("no meeting selected".into());
        };
        let db = Arc::clone(&state.db);
        let m = tokio::task::spawn_blocking(move || db.load_meeting(mid))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        if !force_overwrite && m.title_edited {
            return Ok(AutoTitleResult {
                id: m.id,
                title: m.title,
                tags: m.tags,
            });
        }
        (m.id, m.source_text(), m.no_external_llm)
    };

    if transcript.trim().is_empty() {
        return Err("transcript is empty".into());
    }

    let llm = LlmClient::from_settings_for_task(
        "reasoning",
        settings::require_anthropic().unwrap_or_default(),
        settings::read_target_language(),
        no_external_llm,
        Some(&settings::read_agent_model()),
    );

    let (gen_title, gen_tags) = llm
        .generate_title_and_tags(&transcript)
        .await
        .map_err(|e| e.to_string())?;

    if let Some(handle) = state.current().filter(|h| h.meeting.read().id == target_id) {
        let (final_title, final_tags, snap) = {
            let mut m = handle.meeting.write();
            if force_overwrite || !m.title_edited {
                m.title = gen_title;
            }
            merge_tags(&mut m.tags, &gen_tags);
            (m.title.clone(), m.tags.clone(), m.clone())
        };
        handle.mark_dirty();
        state.emit_main("meeting:update", snap);
        return Ok(AutoTitleResult {
            id: target_id,
            title: final_title,
            tags: final_tags,
        });
    }

    let db = Arc::clone(&state.db);
    let updated = tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = db.load_meeting(target_id)?;
        if force_overwrite || !m.title_edited {
            m.title = gen_title;
        }
        merge_tags(&mut m.tags, &gen_tags);
        db.save_meeting(&m)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    let result = AutoTitleResult {
        id: updated.id,
        title: updated.title.clone(),
        tags: updated.tags.clone(),
    };
    state.emit_main("meeting:update", updated);
    Ok(result)
}

#[tauri::command]
pub async fn auto_title_meeting(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<AutoTitleResult, String> {
    run_auto_title(state.inner().clone(), id, true).await
}

pub async fn run_summarize(
    state: Arc<AppState>,
    id: Option<Uuid>,
    template: Option<String>,
    skip_if_exists: bool,
) -> Result<SummaryResult, String> {
    let template_id = llm::normalize_summary_template(template.as_deref()).to_string();

    let live_handle = state.current().filter(|h| match id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let (target_id, transcript, bookmarks, notes, no_external_llm) = if let Some(handle) = live_handle {
        let m = handle.meeting.read();
        if skip_if_exists {
            if let Some(rec) = m.summaries_by_template.get(&template_id) {
                return Ok(SummaryResult {
                    summary: rec.summary.clone(),
                    updated_at: rec.updated_at,
                    template: template_id,
                });
            }
            if template.is_none() {
                if let Some(existing) = &m.summary {
                    return Ok(SummaryResult {
                        summary: existing.clone(),
                        updated_at: m.summary_updated_at.unwrap_or_else(Utc::now),
                        template: m.summary_template.clone().unwrap_or(template_id),
                    });
                }
            }
        }
        (m.id, m.source_text(), m.bookmarked_text(), m.notes.clone(), m.no_external_llm)
    } else {
        let Some(mid) = id else {
            return Err("no meeting".into());
        };
        let db = Arc::clone(&state.db);
        let m = tokio::task::spawn_blocking(move || db.load_meeting(mid))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        if skip_if_exists {
            if let Some(rec) = m.summaries_by_template.get(&template_id) {
                return Ok(SummaryResult {
                    summary: rec.summary.clone(),
                    updated_at: rec.updated_at,
                    template: template_id,
                });
            }
            if template.is_none() {
                if let Some(existing) = m.summary {
                    return Ok(SummaryResult {
                        summary: existing,
                        updated_at: m.summary_updated_at.unwrap_or_else(Utc::now),
                        template: m.summary_template.unwrap_or(template_id),
                    });
                }
            }
        }
        (m.id, m.source_text(), m.bookmarked_text(), m.notes, m.no_external_llm)
    };

    if transcript.trim().is_empty() {
        return Err("transcript is empty".into());
    }

    let llm = LlmClient::from_settings_for_task(
        "reasoning",
        settings::require_anthropic().unwrap_or_default(),
        settings::read_target_language(),
        no_external_llm,
        Some(&settings::read_agent_model()),
    );

    let (summary_text, usage) =
        summarize_chunked(&llm, &transcript, &template_id, &bookmarks, &notes)
            .await
            .map_err(|e| e.to_string())?;
    let now = Utc::now();
    let rec = SummaryRecord {
        template: template_id.clone(),
        summary: summary_text.clone(),
        updated_at: now,
    };

    if let Some(handle) = state.current().filter(|h| h.meeting.read().id == target_id) {
        {
            let mut m = handle.meeting.write();
            m.summary = Some(summary_text.clone());
            m.summary_updated_at = Some(now);
            m.summary_template = Some(template_id.clone());
            m.summaries_by_template.insert(template_id.clone(), rec.clone());
            m.cost.anthropic_input_tokens += usage.input_tokens + usage.cache_creation_input_tokens;
            m.cost.anthropic_output_tokens += usage.output_tokens;
            m.cost.anthropic_cache_read_tokens += usage.cache_read_input_tokens;
        }
        handle.mark_dirty();
        let db = Arc::clone(&state.db);
        let _ = tokio::task::spawn_blocking(move || db.save_summary(target_id, &rec)).await;
        emit_cost(&state, &handle.meeting);
        state.emit_main(
            "summary:update",
            json!({
                "meeting_id": target_id,
                "summary": summary_text,
                "updated_at": now,
                "template": template_id,
            }),
        );
        return Ok(SummaryResult {
            summary: summary_text,
            updated_at: now,
            template: template_id,
        });
    }

    let db = Arc::clone(&state.db);
    let rec_save = rec.clone();
    let s_for_save = summary_text.clone();
    let t_for_save = template_id.clone();
    let updated = tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = db.load_meeting(target_id)?;
        m.summary = Some(s_for_save);
        m.summary_updated_at = Some(now);
        m.summary_template = Some(t_for_save.clone());
        m.summaries_by_template.insert(t_for_save, rec_save.clone());
        m.cost.anthropic_input_tokens += usage.input_tokens + usage.cache_creation_input_tokens;
        m.cost.anthropic_output_tokens += usage.output_tokens;
        m.cost.anthropic_cache_read_tokens += usage.cache_read_input_tokens;
        db.save_meeting(&m)?;
        db.save_summary(target_id, &rec_save)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    state.emit_main(
        "summary:update",
        json!({
            "meeting_id": target_id,
            "summary": summary_text,
            "updated_at": now,
            "template": template_id,
        }),
    );
    state.emit_main("meeting:update", updated);
    Ok(SummaryResult {
        summary: summary_text,
        updated_at: now,
        template: template_id,
    })
}

#[tauri::command]
pub async fn summarize(
    id: Option<Uuid>,
    template: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<SummaryResult, String> {
    run_summarize(state.inner().clone(), id, template, false).await
}

#[tauri::command]
pub async fn regenerate_summary(
    id: Option<Uuid>,
    template: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    let app_state = state.inner().clone();
    tauri::async_runtime::spawn(async move {
        if let Err(err) = run_summarize(app_state.clone(), id, template, false).await {
            if err != "transcript is empty" {
                app_state.emit_main("error", json!({ "message": format!("summary failed: {err}") }));
            }
        }
    });
    Ok(())
}

#[tauri::command]
pub async fn update_summary_text(
    id: Option<Uuid>,
    summary: String,
    state: State<'_, Arc<AppState>>,
) -> Result<(), String> {
    if let Some(handle) = state.current() {
        let live_id = handle.meeting.read().id;
        if id.map(|i| i == live_id).unwrap_or(true) {
            let (updated_at, template) = {
                let mut m = handle.meeting.write();
                m.summary = Some(summary.clone());
                let at = *m.summary_updated_at.get_or_insert_with(Utc::now);
                let tpl = m.summary_template.clone().unwrap_or_else(|| "executive".to_string());
                m.summaries_by_template.insert(
                    tpl.clone(),
                    SummaryRecord {
                        template: tpl.clone(),
                        summary: summary.clone(),
                        updated_at: at,
                    },
                );
                (at, tpl)
            };
            handle.mark_dirty();
            state.emit_main(
                "summary:update",
                json!({
                    "meeting_id": live_id,
                    "summary": summary,
                    "updated_at": updated_at,
                    "template": template,
                }),
            );
            return Ok(());
        }
    }
    let Some(meeting_id) = id else {
        return Err("no meeting".into());
    };
    let db = Arc::clone(&state.db);
    let updated = tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = db.load_meeting(meeting_id)?;
        let at = *m.summary_updated_at.get_or_insert_with(Utc::now);
        let tpl = m.summary_template.clone().unwrap_or_else(|| "executive".to_string());
        m.summary = Some(summary.clone());
        let rec = SummaryRecord {
            template: tpl.clone(),
            summary,
            updated_at: at,
        };
        m.summaries_by_template.insert(tpl, rec.clone());
        db.save_summary(meeting_id, &rec)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    if let Some(sum) = &updated.summary {
        state.emit_main(
            "summary:update",
            json!({
                "meeting_id": updated.id,
                "summary": sum,
                "updated_at": updated.summary_updated_at.unwrap_or_else(Utc::now),
                "template": updated.summary_template.clone().unwrap_or_else(|| "executive".to_string()),
            }),
        );
    }
    state.emit_main("meeting:update", updated);
    Ok(())
}

#[tauri::command]
pub async fn ask_question(
    question: String,
    meeting_id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<AskHandle, String> {
    if question.trim().is_empty() {
        return Err("empty question".into());
    }
    let an_key = settings::require_llm_credentials().map_err(|e| e.to_string())?;

    let (meeting_arc, live_dirty): (Arc<RwLock<Meeting>>, Option<Arc<std::sync::atomic::AtomicBool>>) =
        if let Some(id) = meeting_id {
            if let Some(handle) = state.current().filter(|h| h.meeting.read().id == id) {
                (handle.meeting.clone(), Some(handle.dirty.clone()))
            } else {
                let db = Arc::clone(&state.db);
                let m = tokio::task::spawn_blocking(move || db.load_meeting(id))
                    .await
                    .map_err(|e| e.to_string())?
                    .map_err(|e| e.to_string())?;
                (Arc::new(RwLock::new(m)), None)
            }
        } else if let Some(handle) = state.current() {
            (handle.meeting.clone(), Some(handle.dirty.clone()))
        } else {
            return Err("no current meeting and no meeting_id given".into());
        };

    let stream_id = Uuid::new_v4();
    let app_state = state.inner().clone();
    let no_ext_llm = meeting_arc.read().no_external_llm;
    let llm = LlmClient::from_settings_for_task(
        "agent",
        an_key,
        settings::read_target_language(),
        no_ext_llm,
        Some(&settings::read_agent_model()),
    );

    let (raw_transcript, summary_opt, history): (String, Option<String>, Vec<(String, String)>) = {
        let m = meeting_arc.read();
        (
            m.source_text(),
            m.summary.clone(),
            m.chat
                .iter()
                .map(|c| (c.role.clone(), c.content.clone()))
                .collect(),
        )
    };
    let transcript = if settings::read_llm_provider() == "server" && raw_transcript.len() > 22_000 {
        let tail_start = raw_transcript
            .char_indices()
            .rev()
            .nth(20_000)
            .map(|(i, _)| i)
            .unwrap_or(0);
        let tail = &raw_transcript[tail_start..];
        if let Some(sum) = summary_opt {
            format!("Earlier meeting summary:\n{sum}\n\nRecent transcript:\n{tail}")
        } else {
            format!("(Earlier portion truncated for local GPU context)\n{tail}")
        }
    } else {
        raw_transcript
    };

    {
        let mut m = meeting_arc.write();
        m.chat.push(ChatMessage {
            role: "user".into(),
            content: question.clone(),
            at: Utc::now(),
        });
    }
    if let Some(d) = &live_dirty {
        d.store(true, Ordering::Release);
    }
    app_state.emit_main("chat:user", json!({ "stream_id": stream_id, "question": question }));

    let q = question.clone();
    let meeting_for_save = meeting_arc.clone();
    let db_for_save = Arc::clone(&state.db);
    let app_for_task = app_state.clone();
    tauri::async_runtime::spawn(async move {
        let (tx, mut rx) = mpsc::channel::<ChatStreamEvent>(32);
        let llm_task = tauri::async_runtime::spawn(async move { llm.chat_stream(&transcript, &history, &q, tx).await });

        let mut full = String::new();
        let mut saw_error = false;
        while let Some(evt) = rx.recv().await {
            match evt {
                ChatStreamEvent::Delta(d) => {
                    full.push_str(&d);
                    app_for_task.emit_main("chat:delta", json!({ "stream_id": stream_id, "delta": d }));
                }
                ChatStreamEvent::Done(text) => {
                    full = text;
                }
                ChatStreamEvent::Error(err) => {
                    saw_error = true;
                    app_for_task.emit_main("chat:error", json!({ "stream_id": stream_id, "error": err }));
                }
            }
        }
        match llm_task.await {
            Ok(Err(err)) if !saw_error => {
                saw_error = true;
                app_for_task.emit_main("chat:error", json!({ "stream_id": stream_id, "error": err.to_string() }));
            }
            Err(join_err) if !saw_error => {
                saw_error = true;
                app_for_task.emit_main("chat:error", json!({ "stream_id": stream_id, "error": join_err.to_string() }));
            }
            _ => {}
        }

        if !full.is_empty() {
            {
                let mut m = meeting_for_save.write();
                m.chat.push(ChatMessage {
                    role: "assistant".into(),
                    content: full.clone(),
                    at: Utc::now(),
                });
            }
            if let Some(d) = &live_dirty {
                d.store(true, Ordering::Release);
            }
            let snap = meeting_for_save.read().clone();
            let _ = tokio::task::spawn_blocking(move || db_for_save.save_meeting(&snap)).await;
            app_for_task.emit_main("chat:done", json!({ "stream_id": stream_id, "answer": full }));
        } else if !saw_error {
            app_for_task.emit_main("chat:done", json!({ "stream_id": stream_id, "answer": "" }));
        }
    });

    Ok(AskHandle { stream_id })
}

#[tauri::command]
pub async fn export_english_transcript(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<String, String> {
    let an_key = settings::require_llm_credentials().map_err(|e| e.to_string())?;
    let llm = LlmClient::from_settings(an_key, settings::read_target_language());
    let meeting = load_meeting_for_export(id, &state).await?;
    let transcript = meeting.source_text();
    if transcript.trim().is_empty() {
        return Ok(String::new());
    }
    const CHUNK_LINES: usize = 120;
    let mut parts = Vec::new();
    for chunk in transcript.lines().collect::<Vec<_>>().chunks(CHUNK_LINES) {
        let chunk_text = chunk.join("\n");
        if chunk_text.trim().is_empty() {
            continue;
        }
        let (text, _usage) = llm.translate_full(&chunk_text).await.map_err(|e| e.to_string())?;
        let text = text.trim_matches('\n').to_string();
        if !text.is_empty() {
            parts.push(text);
        }
    }
    Ok(parts.join("\n\n"))
}

#[tauri::command]
pub async fn export_raw_transcript_file(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<String, String> {
    let meeting = load_meeting_for_export(id, &state).await?;
    let text = meeting.formatted_transcript();
    if text.trim().is_empty() {
        return Err("transcript is empty".into());
    }
    let title = meeting.title;
    let path = tokio::task::spawn_blocking(move || write_to_downloads_unique(&title, "raw", "txt", &text))
        .await
        .map_err(|e| e.to_string())??;
    Ok(path.to_string_lossy().to_string())
}

#[tauri::command]
pub async fn export_meeting_json(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<String, String> {
    let meeting = load_meeting_for_export(id, &state).await?;
    let path = tokio::task::spawn_blocking(move || -> Result<std::path::PathBuf, String> {
        let json = serde_json::to_string_pretty(&meeting).map_err(|e| e.to_string())?;
        write_to_downloads_unique(&meeting.title, "meeting", "json", &json)
    })
    .await
    .map_err(|e| e.to_string())??;
    Ok(path.to_string_lossy().to_string())
}

#[tauri::command]
pub async fn export_meeting_markdown(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<String, String> {
    let meeting = load_meeting_for_export(id, &state).await?;
    let mid = meeting.id;
    let db = Arc::clone(&state.db);
    let slides = tokio::task::spawn_blocking(move || db.get_slides(mid).unwrap_or_default())
        .await
        .unwrap_or_default();
    Ok(meeting.formatted_markdown(&slides))
}

#[tauri::command]
pub async fn export_cleaned_translated_transcript_file(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<String, String> {
    let an_key = settings::require_llm_credentials().map_err(|e| e.to_string())?;
    let target = settings::read_target_language();
    let llm = LlmClient::from_settings(an_key, target.clone());
    let meeting = load_meeting_for_export(id, &state).await?;
    let formatted = meeting.formatted_transcript();
    if formatted.trim().is_empty() {
        return Err("transcript is empty".into());
    }
    let mut header_lines = Vec::new();
    let mut body_lines = Vec::new();
    let mut in_header = true;
    for line in formatted.lines() {
        if in_header && (line.starts_with('#') || line.trim().is_empty()) {
            header_lines.push(line);
        } else {
            in_header = false;
            body_lines.push(line);
        }
    }
    const CHUNK_LINES: usize = 80;
    let mut cleaned_parts = Vec::new();
    for chunk in body_lines.chunks(CHUNK_LINES) {
        let chunk_text = chunk.join("\n");
        if chunk_text.trim().is_empty() {
            continue;
        }
        let (text, _usage) = llm.clean_and_translate(&chunk_text).await.map_err(|e| e.to_string())?;
        let text = text.trim_matches('\n').to_string();
        if !text.is_empty() {
            cleaned_parts.push(text);
        }
    }
    if cleaned_parts.is_empty() {
        return Err("LLM returned an empty translation".into());
    }
    let header = header_lines.join("\n");
    let body = cleaned_parts.join("\n");
    let out = if header.trim().is_empty() {
        body
    } else {
        format!("{}\n{}\n", header.trim_end(), body)
    };
    let title = meeting.title;
    let suffix = format!("cleaned-{}", target.to_lowercase().replace(' ', "-"));
    let path = tokio::task::spawn_blocking(move || write_to_downloads_unique(&title, &suffix, "txt", &out))
        .await
        .map_err(|e| e.to_string())??;
    Ok(path.to_string_lossy().to_string())
}

async fn summarize_chunked(
    llm: &LlmClient,
    transcript: &str,
    template: &str,
    bookmarks: &str,
    notes: &str,
) -> Result<(String, crate::anthropic::Usage)> {
    const MAX_SINGLE_CHARS: usize = 18_000;
    if transcript.len() <= MAX_SINGLE_CHARS {
        return llm.summarize_with_template(transcript, template, bookmarks, notes).await;
    }
    let mut chunks = Vec::new();
    let mut cur = String::new();
    for line in transcript.lines() {
        if !cur.is_empty() && cur.len() + line.len() + 1 > 14_000 {
            chunks.push(std::mem::take(&mut cur));
        }
        cur.push_str(line);
        cur.push('\n');
    }
    if !cur.trim().is_empty() {
        chunks.push(cur);
    }
    let mut total_usage = crate::anthropic::Usage::default();
    let mut partials = Vec::new();
    for (idx, chunk) in chunks.iter().enumerate() {
        let (part, u) = llm.summarize_with_template(chunk, "executive", "", "").await?;
        total_usage.input_tokens += u.input_tokens + u.cache_creation_input_tokens;
        total_usage.output_tokens += u.output_tokens;
        total_usage.cache_read_input_tokens += u.cache_read_input_tokens;
        partials.push(format!("Part {}:\n{}", idx + 1, part.trim()));
    }
    let combined = partials.join("\n\n");
    let (final_sum, u) = llm.summarize_with_template(&combined, template, bookmarks, notes).await?;
    total_usage.input_tokens += u.input_tokens + u.cache_creation_input_tokens;
    total_usage.output_tokens += u.output_tokens;
    total_usage.cache_read_input_tokens += u.cache_read_input_tokens;
    Ok((final_sum, total_usage))
}

pub fn emit_cost(state: &Arc<AppState>, meeting: &Arc<RwLock<Meeting>>) {
    let cost = meeting.read().cost.clone();
    state.emit_main("cost:update", cost);
}

pub fn maybe_trigger_live_auto_title(
    state: &Arc<AppState>,
    meeting: &Arc<RwLock<Meeting>>,
    auto_titled_live: &mut bool,
) {
    if *auto_titled_live || !settings::read_auto_title() {
        return;
    }
    let maybe_id = {
        let m = meeting.read();
        let final_count = m.segments.iter().filter(|s| s.is_final).count();
        if final_count >= 15 && !m.title_edited && is_default_title(&m.title) {
            Some(m.id)
        } else {
            None
        }
    };
    if let Some(mid) = maybe_id {
        *auto_titled_live = true;
        let st = state.clone();
        tauri::async_runtime::spawn(async move {
            if let Err(err) = run_auto_title(st, Some(mid), false).await {
                tracing::warn!(%err, "live auto-title failed");
            }
        });
    }
}

pub fn spawn_post_stop_copilot(state: Arc<AppState>, snap: Meeting) {
    let final_count = snap.segments.iter().filter(|s| s.is_final).count();
    if final_count < 4 {
        return;
    }
    let meeting_id = snap.id;
    let want_title = settings::read_auto_title() && !snap.title_edited && is_default_title(&snap.title);
    let want_summary = settings::read_auto_summarize() && snap.summary.is_none();
    let has_creds = settings::require_llm_credentials().is_ok();

    tauri::async_runtime::spawn(async move {
        if has_creds && want_title {
            if let Err(err) = run_auto_title(state.clone(), Some(meeting_id), false).await {
                tracing::warn!(%err, "post-stop auto-title failed");
            }
        }
        if has_creds && want_summary {
            if let Err(err) = run_summarize(state.clone(), Some(meeting_id), None, true).await {
                tracing::warn!(%err, "post-stop auto-summarize failed");
            }
        }
        // Index local offline embeddings immediately so instant ⌘K search works on stop.
        let db = Arc::clone(&state.db);
        let _ = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            let m = db.load_meeting(meeting_id)?;
            let slides = db.get_slides(meeting_id)?;
            let chunks = crate::embeddings::build_meeting_chunks(&m, &slides);
            let rows: Vec<_> = chunks
                .into_iter()
                .map(|(cid, src, sid, off, txt)| {
                    let v = crate::embeddings::embed_local(&txt);
                    (cid, src, sid, off, txt, v)
                })
                .collect();
            db.upsert_embeddings(meeting_id, crate::embeddings::LOCAL_MODEL_ID, &rows)?;
            Ok(())
        })
        .await;
    });
}
