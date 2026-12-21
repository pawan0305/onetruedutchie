//! Deterministic Pre-Call Context Pack builder.
//!
//! Combines past meetings, local context folders, and (ONLY when `!no_external_context`)
//! enabled read-only external MCP connectors to extract high-signal vocabulary terms,
//! people, and a brief saved to `context_packs` and pushed to the live WS session.

use std::collections::HashSet;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Result};
use chrono::Utc;
use serde_json::json;
use uuid::Uuid;

use crate::agent::mcp_client;
use crate::embeddings;
use crate::settings;
use crate::state::{AgentCitation, AppState, ContextPack, LiveSessionControl};

const STOP_TERMS: &[&str] = &[
    "Meeting", "Sync", "Weekly", "Daily", "Monthly", "Review", "Update", "Call", "Chat",
    "Notes", "Today", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Summary",
    "Action", "Items", "Agenda", "Follow", "Check", "Team", "Project", "Status", "Overview",
    "Discussion", "Planning", "Sprint", "Session", "Hello", "Please", "Thanks",
];

fn extract_terms(texts: &[&str], limit: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for text in texts {
        for raw in text.split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_') {
            let tok = raw.trim_matches(|c: char| c == '-' || c == '_');
            if tok.len() < 2 || tok.len() > 40 {
                continue;
            }
            if STOP_TERMS.iter().any(|s| s.eq_ignore_ascii_case(tok)) {
                continue;
            }
            let all_caps = tok.len() >= 2 && tok.chars().filter(|c| c.is_alphabetic()).count() >= 2
                && tok.chars().filter(|c| c.is_alphabetic()).all(|c| c.is_uppercase());
            let camel_or_cap = tok.len() >= 4
                && tok.chars().next().map(|c| c.is_uppercase()).unwrap_or(false)
                && tok.chars().any(|c| c.is_lowercase());
            let has_digit_alpha = tok.len() >= 3
                && tok.chars().any(|c| c.is_ascii_digit())
                && tok.chars().any(|c| c.is_alphabetic());
            if (all_caps || camel_or_cap || has_digit_alpha)
                && seen.insert(tok.to_ascii_lowercase())
            {
                out.push(tok.to_string());
                if out.len() >= limit {
                    return out;
                }
            }
        }
    }
    out
}

pub async fn build_context_pack(
    state: &Arc<AppState>,
    meeting_id: Option<Uuid>,
) -> Result<ContextPack> {
    let live_handle = state.current().filter(|h| match meeting_id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let (mid, title, attendees, no_external_context) = if let Some(h) = &live_handle {
        let m = h.meeting.read();
        (m.id, m.title.clone(), m.attendees.clone(), m.no_external_context)
    } else if let Some(id) = meeting_id {
        let db = Arc::clone(&state.db);
        let m = tokio::task::spawn_blocking(move || db.load_meeting(id)).await??;
        (m.id, m.title, m.attendees, m.no_external_context)
    } else {
        return Err(anyhow!("no meeting selected or running"));
    };

    let query = if attendees.is_empty() {
        title.clone()
    } else {
        format!("{title} {}", attendees.join(" "))
    };
    let clean_query = query
        .trim()
        .trim_start_matches("Meeting · ")
        .to_string();

    let mut sources: Vec<AgentCitation> = Vec::new();
    let mut term_corpus: Vec<String> = vec![title.clone()];
    let mut people: Vec<String> = attendees.clone();
    let mut brief_lines: Vec<String> = Vec::new();

    // 1. Past meetings via local hybrid search (fast, offline-ready).
    let db_m = Arc::clone(&state.db);
    let q_for_m = clean_query.clone();
    let past_hits = tokio::task::spawn_blocking(move || {
        let qv = embeddings::embed_local(&q_for_m);
        db_m.hybrid_search(
            &q_for_m,
            None,
            Some((embeddings::LOCAL_MODEL_ID, &qv)),
            6,
            false,
            None,
        )
        .unwrap_or_default()
    })
    .await
    .unwrap_or_default();

    let mut meeting_bullets = Vec::new();
    for hit in past_hits.into_iter().filter(|h| h.meeting_id != mid).take(4) {
        for spk in &hit.speakers {
            if !spk.starts_with("Speaker ") && !people.iter().any(|p| p.eq_ignore_ascii_case(spk)) {
                people.push(spk.clone());
            }
        }
        term_corpus.push(hit.title.clone());
        term_corpus.push(hit.snippet.clone());
        meeting_bullets.push(format!("- **{}**: {}", hit.title, hit.snippet));
        sources.push(AgentCitation {
            source: "meeting".to_string(),
            title: hit.title,
            ref_id: Some(hit.meeting_id.to_string()),
            snippet: hit.snippet,
        });
    }
    if !meeting_bullets.is_empty() {
        brief_lines.push("## Related Past Meetings".to_string());
        brief_lines.extend(meeting_bullets);
    }

    // 2. Local context docs (offline, Day 1).
    let db_d = Arc::clone(&state.db);
    let q_for_d = clean_query.clone();
    let doc_hits = tokio::task::spawn_blocking(move || {
        db_d.search_context_docs(&q_for_d, 4).unwrap_or_default()
    })
    .await
    .unwrap_or_default();

    let mut doc_bullets = Vec::new();
    for hit in doc_hits {
        term_corpus.push(hit.title.clone());
        term_corpus.push(hit.snippet.clone());
        doc_bullets.push(format!("- **{}**: {}", hit.title, hit.snippet));
        sources.push(AgentCitation {
            source: "local_doc".to_string(),
            title: hit.title,
            ref_id: Some(hit.file_path),
            snippet: hit.snippet,
        });
    }
    if !doc_bullets.is_empty() {
        if !brief_lines.is_empty() {
            brief_lines.push(String::new());
        }
        brief_lines.push("## Local Context Docs".to_string());
        brief_lines.extend(doc_bullets);
    }

    // 3. External enabled read-only MCP connectors — STRICTLY skipped when `no_external_context == true`!
    if !no_external_context && !clean_query.is_empty() {
        let connectors: Vec<_> = settings::read_mcp_connectors_stored()
            .into_iter()
            .filter(|c| c.enabled)
            .take(2)
            .collect();
        let mut ext_bullets = Vec::new();
        for conn in connectors {
            let Ok(Ok(tools)) = tokio::time::timeout(
                Duration::from_secs(6),
                mcp_client::list_read_only_tools(&conn),
            )
            .await
            else {
                continue;
            };
            let preferred = tools
                .iter()
                .find(|t| {
                    let l = t.name.to_ascii_lowercase();
                    l.contains("search") || l.contains("find") || l.contains("query")
                })
                .or_else(|| tools.first());
            let Some(tool) = preferred else { continue };
            let args = json!({ "query": clean_query, "q": clean_query, "limit": 5 });
            if let Ok(Ok(wrapped)) = tokio::time::timeout(
                Duration::from_secs(8),
                mcp_client::call_read_only_tool(&conn, &tool.name, args),
            )
            .await
            {
                let snippet: String = wrapped.chars().take(240).collect();
                term_corpus.push(snippet.clone());
                ext_bullets.push(format!("- **{} ({})**: external context loaded", conn.name, tool.name));
                sources.push(AgentCitation {
                    source: format!("mcp:{}", conn.preset),
                    title: format!("{} · {}", conn.name, tool.name),
                    ref_id: Some(conn.id.clone()),
                    snippet,
                });
            }
        }
        if !ext_bullets.is_empty() {
            if !brief_lines.is_empty() {
                brief_lines.push(String::new());
            }
            brief_lines.push("## External Read-Only Context".to_string());
            brief_lines.extend(ext_bullets);
        }
    }

    let term_refs: Vec<&str> = term_corpus.iter().map(String::as_str).collect();
    let terms = extract_terms(&term_refs, 40);
    people.truncate(16);

    let brief_md = if brief_lines.is_empty() {
        "No matching prior meetings or local context docs found yet.".to_string()
    } else {
        brief_lines.join("\n")
    };

    let pack = ContextPack {
        meeting_id: mid,
        terms: terms.clone(),
        people,
        brief_md,
        sources,
        created_at: Utc::now(),
    };

    let db_save = Arc::clone(&state.db);
    let pack_save = pack.clone();
    let _ = tokio::task::spawn_blocking(move || db_save.save_context_pack(&pack_save)).await;

    // Push context terms to live meeting handle + active server WS immediately.
    if let Some(h) = live_handle {
        *h.context_terms.write() = terms.clone();
        if let Some(tx) = &h.control_tx {
            let _ = tx.send(LiveSessionControl::UpdateConfig {
                translate: None,
                target_language: None,
                source_language: None,
                audio_mode: None,
                keywords: None,
                stt_model: None,
                allowed_languages: None,
                attendee_names: None,
                glossary_terms: None,
                auto_repair: None,
                context_terms: Some(terms),
                repair_denylist: None,
            });
        }
    }

    state.emit_main("context:pack_ready", pack.clone());
    Ok(pack)
}
