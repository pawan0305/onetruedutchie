//! Tauri IPC commands for OneTrueDutchie v2.1 Personal Agent, model picker,
//! Copilot CLI status, self-healing transcript repairs, privacy DLP flags,
//! read-only MCP connectors, local context folders, and pre-call Context Packs.

use std::sync::Arc;

use serde_json::json;
use tauri::State;
use uuid::Uuid;

use crate::agent::{self, context_pack, local_docs, mcp_client};
use crate::commands::send_live_update;
use crate::copilot_provider;
use crate::openai::OpenAIClient;
use crate::settings::{self, SettingsView};
use crate::state::{
    AgentAskResult, AppState, ContextFolderInfo, ContextPack, CopilotCliStatus,
    McpConnectorTestResult, ModelOption, Segment,
};

#[tauri::command]
pub async fn set_agent_settings(
    llm_live_provider: Option<String>,
    agent_provider: Option<String>,
    agent_model: Option<String>,
    copilot_host: Option<String>,
    auto_repair_enabled: Option<bool>,
    state: State<'_, Arc<AppState>>,
) -> Result<SettingsView, String> {
    let repair_opt = auto_repair_enabled;
    tokio::task::spawn_blocking(move || {
        settings::set_agent_settings(
            llm_live_provider.as_deref(),
            agent_provider.as_deref(),
            agent_model.as_deref(),
            copilot_host.as_deref(),
            auto_repair_enabled,
        )
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    if let Some(enabled) = repair_opt {
        send_live_update(
            state.inner(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(enabled),
            None,
            None,
        );
    }

    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn fetch_agent_models(
    provider: Option<String>,
    base_url: Option<String>,
    api_key: Option<String>,
    copilot_host: Option<String>,
) -> Result<Vec<ModelOption>, String> {
    let eff_provider = provider
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(settings::read_agent_provider);

    match eff_provider.as_str() {
        "copilot_sdk" | "copilot" => {
            let host = copilot_host
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)
                .unwrap_or_else(settings::read_copilot_host);
            copilot_provider::list_models(&host)
                .await
                .map_err(|e| e.to_string())
        }
        "server" => {
            let (srv_url, srv_tok) = settings::read_server_config();
            if srv_url.trim().is_empty() {
                return Err("Private GPU server URL not configured".into());
            }
            let base = format!("{}/v1", srv_url.trim_end_matches('/'));
            OpenAIClient::list_models(&base, &srv_tok)
                .await
                .map_err(|e| e.to_string())
        }
        "anthropic" => Ok(vec![ModelOption {
            id: "claude-haiku-4-5".to_string(),
            label: "Claude Haiku 4.5".to_string(),
            owned_by: Some("anthropic".to_string()),
            tier: Some("fast".to_string()),
        }]),
        _ => {
            let (saved_key, saved_base, _) = settings::read_openai_config();
            let eff_base = base_url
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&saved_base);
            let eff_key = api_key
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or(&saved_key);
            OpenAIClient::list_models(eff_base, eff_key)
                .await
                .map_err(|e| e.to_string())
        }
    }
}

#[tauri::command]
pub async fn check_copilot_cli_status(host: Option<String>) -> Result<CopilotCliStatus, String> {
    let eff_host = host
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(settings::read_copilot_host);
    Ok(copilot_provider::check_cli_status(&eff_host).await)
}

#[tauri::command]
pub async fn agent_ask(
    question: String,
    mode: Option<String>,
    meeting_id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<AgentAskResult, String> {
    if question.trim().is_empty() {
        return Err("Question cannot be empty".into());
    }
    agent::run_agent_ask(state.inner().clone(), question, mode, meeting_id)
        .await
        .map_err(|e| e.to_string())
}

/// Revert an AI self-healing span correction cleanly, push the `(from, to)` pair into
/// the live WS `repair_denylist`, and re-index SQLite `meetings_fts`.
#[tauri::command]
pub async fn revert_segment_correction(
    meeting_id: Option<Uuid>,
    segment_id: Uuid,
    correction_id: String,
    state: State<'_, Arc<AppState>>,
) -> Result<Segment, String> {
    let live_handle = state.current().filter(|h| match meeting_id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let (resolved_mid, updated_seg, denied_pair) = if let Some(handle) = &live_handle {
        let res = {
            let mut m = handle.meeting.write();
            let mid = m.id;
            let seg = m
                .segments
                .iter_mut()
                .rev()
                .find(|s| s.id == segment_id)
                .ok_or_else(|| "segment not found".to_string())?;
            let pair = revert_one_correction(seg, &correction_id)?;
            (mid, seg.clone(), pair)
        };
        handle.mark_dirty();
        // Record denylist on live handle & push immediately to active WS so server won't re-apply.
        let denylist_snapshot = {
            let mut dl = handle.repair_denylist.write();
            if !dl
                .iter()
                .any(|(f, t)| f.eq_ignore_ascii_case(&res.2 .0) && t.eq_ignore_ascii_case(&res.2 .1))
            {
                dl.push(res.2.clone());
            }
            dl.clone()
        };
        send_live_update(
            state.inner(),
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            Some(denylist_snapshot),
        );
        // Persist immediately so SQLite `meetings_fts` reflects the reverted wording right away.
        let snap = handle.meeting.read().clone();
        let db = Arc::clone(&state.db);
        let _ = tokio::task::spawn_blocking(move || db.save_meeting(&snap)).await;
        res
    } else {
        let Some(mid) = meeting_id else {
            return Err("no meeting selected".into());
        };
        let db = Arc::clone(&state.db);
        let corr_id = correction_id.clone();
        let (seg, pair) = tokio::task::spawn_blocking(move || -> anyhow::Result<(Segment, (String, String))> {
            let mut m = db.load_meeting(mid)?;
            let seg = m
                .segments
                .iter_mut()
                .find(|s| s.id == segment_id)
                .ok_or_else(|| anyhow::anyhow!("segment not found"))?;
            let pair = revert_one_correction(seg, &corr_id).map_err(|e| anyhow::anyhow!(e))?;
            let cloned = seg.clone();
            db.save_meeting(&m)?;
            Ok((cloned, pair))
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
        (mid, seg, pair)
    };

    tracing::info!(
        meeting_id = %resolved_mid,
        segment_id = %segment_id,
        from = %denied_pair.0,
        to = %denied_pair.1,
        "reverted AI correction and added to repair denylist"
    );
    state.emit_main(
        "segment:updated",
        json!({ "meeting_id": resolved_mid, "segment": updated_seg }),
    );
    Ok(updated_seg)
}

pub(crate) fn revert_one_correction(
    seg: &mut Segment,
    correction_id: &str,
) -> Result<(String, String), String> {
    let idx = seg
        .ai_corrections
        .iter()
        .position(|c| c.id == correction_id)
        .ok_or_else(|| "correction not found".to_string())?;
    let from = seg.ai_corrections[idx].from.clone();
    let to = seg.ai_corrections[idx].to.clone();
    if !seg.ai_corrections[idx].reverted {
        if seg.dutch.contains(&to) {
            seg.dutch = seg.dutch.replacen(&to, &from, 1);
        } else if let Some(raw) = seg.raw_dutch.clone() {
            seg.dutch = raw;
        }
        seg.ai_corrections[idx].reverted = true;
    }
    Ok((from, to))
}

#[tauri::command]
pub async fn confirm_segment_correction(
    meeting_id: Option<Uuid>,
    segment_id: Uuid,
    correction_id: String,
    add_to_vocab: Option<bool>,
    state: State<'_, Arc<AppState>>,
) -> Result<Segment, String> {
    let live_handle = state.current().filter(|h| match meeting_id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let (resolved_mid, updated_seg, confirmed_term) = if let Some(handle) = &live_handle {
        let res = {
            let mut m = handle.meeting.write();
            let mid = m.id;
            let seg = m
                .segments
                .iter_mut()
                .rev()
                .find(|s| s.id == segment_id)
                .ok_or_else(|| "segment not found".to_string())?;
            let corr = seg
                .ai_corrections
                .iter()
                .find(|c| c.id == correction_id)
                .ok_or_else(|| "correction not found".to_string())?;
            let term = corr.to.clone();
            (mid, seg.clone(), term)
        };
        handle.mark_dirty();
        res
    } else {
        let Some(mid) = meeting_id else {
            return Err("no meeting selected".into());
        };
        let db = Arc::clone(&state.db);
        let corr_id = correction_id.clone();
        let (seg, term) = tokio::task::spawn_blocking(move || -> anyhow::Result<(Segment, String)> {
            let m = db.load_meeting(mid)?;
            let seg = m
                .segments
                .iter()
                .find(|s| s.id == segment_id)
                .ok_or_else(|| anyhow::anyhow!("segment not found"))?;
            let corr = seg
                .ai_corrections
                .iter()
                .find(|c| c.id == corr_id)
                .ok_or_else(|| anyhow::anyhow!("correction not found"))?;
            Ok((seg.clone(), corr.to.clone()))
        })
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
        (mid, seg, term)
    };

    if add_to_vocab.unwrap_or(false) && !confirmed_term.trim().is_empty() {
        let term_owned = confirmed_term.clone();
        let updated_keywords = tokio::task::spawn_blocking(move || settings::add_keyword(&term_owned))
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
pub async fn set_meeting_privacy_flags(
    id: Uuid,
    no_external_llm: Option<bool>,
    no_external_context: Option<bool>,
    no_mcp: Option<bool>,
    state: State<'_, Arc<AppState>>,
) -> Result<serde_json::Value, String> {
    let db = Arc::clone(&state.db);
    let (llm, ctx, mcp) = tokio::task::spawn_blocking(move || {
        db.set_privacy_flags(id, no_external_llm, no_external_context, no_mcp)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    if let Some(h) = state.current().filter(|h| h.meeting.read().id == id) {
        {
            let mut m = h.meeting.write();
            m.no_external_llm = llm;
            m.no_external_context = ctx;
            m.no_mcp = mcp;
        }
        h.mark_dirty();
        let snap = h.meeting.read().clone();
        state.emit_main("meeting:update", snap);
    }

    Ok(json!({
        "no_external_llm": llm,
        "no_external_context": ctx,
        "no_mcp": mcp,
    }))
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn upsert_mcp_connector(
    id: Option<String>,
    name: String,
    kind: String,
    preset: String,
    url_or_cmd: String,
    args: Option<Vec<String>>,
    auth_token: Option<String>,
    enabled: bool,
) -> Result<SettingsView, String> {
    let args_vec = args.unwrap_or_default();
    tokio::task::spawn_blocking(move || {
        settings::upsert_mcp_connector(
            id,
            name,
            kind,
            preset,
            url_or_cmd,
            args_vec,
            auth_token,
            enabled,
        )
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_mcp_connector(id: String) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || settings::delete_mcp_connector(&id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn test_mcp_connector(id: String) -> Result<McpConnectorTestResult, String> {
    let conn = settings::read_mcp_connectors_stored()
        .into_iter()
        .find(|c| c.id == id)
        .ok_or_else(|| "MCP connector not found".to_string())?;
    Ok(mcp_client::inspect_connector(&conn).await)
}

#[tauri::command]
pub async fn add_context_folder(
    path: String,
    state: State<'_, Arc<AppState>>,
) -> Result<ContextFolderInfo, String> {
    let clean = path.trim().to_string();
    let db = Arc::clone(&state.db);
    let clean_idx = clean.clone();
    let info = tokio::task::spawn_blocking(move || local_docs::index_folder(&db, &clean_idx))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    let clean_save = clean;
    tokio::task::spawn_blocking(move || settings::add_context_folder(&clean_save))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    Ok(info)
}

#[tauri::command]
pub async fn remove_context_folder(
    path: String,
    state: State<'_, Arc<AppState>>,
) -> Result<SettingsView, String> {
    let clean = path.trim().to_string();
    let clean_db = clean.clone();
    let db = Arc::clone(&state.db);
    let _ = tokio::task::spawn_blocking(move || db.remove_folder_docs(&clean_db)).await;
    tokio::task::spawn_blocking(move || settings::remove_context_folder(&clean))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;
    settings::settings_view().map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn get_context_folders(
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<ContextFolderInfo>, String> {
    let folders = settings::read_context_folders();
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || db.context_folder_stats(&folders))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn reindex_context_folders(
    state: State<'_, Arc<AppState>>,
) -> Result<serde_json::Value, String> {
    let folders = settings::read_context_folders();
    let db = Arc::clone(&state.db);
    let (doc_count, chunk_count) = tokio::task::spawn_blocking(move || {
        local_docs::reindex_all_folders(&db, &folders)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    Ok(json!({ "doc_count": doc_count, "chunk_count": chunk_count }))
}

#[tauri::command]
pub async fn get_context_pack(
    meeting_id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<Option<ContextPack>, String> {
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || db.load_context_pack(meeting_id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn build_context_pack(
    meeting_id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<ContextPack, String> {
    context_pack::build_context_pack(state.inner(), meeting_id)
        .await
        .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::AiCorrection;
    use chrono::Utc;

    #[test]
    fn revert_one_correction_restores_text_and_marks_reverted() {
        let mut seg = Segment {
            id: Uuid::new_v4(),
            started_at: Utc::now(),
            dutch: "We deploy Envoy tomorrow".into(),
            english: None,
            speaker: Some("Alex".into()),
            speaker_id: None,
            speaker_profile_id: None,
            speaker_cluster_id: None,
            speaker_color: None,
            speaker_confidence: None,
            channel: Some("sys".into()),
            language: Some("en".into()),
            is_self: false,
            stable_text: None,
            bookmarked: false,
            user_edited: false,
            manual_speaker_lock: false,
            offset_ms: Some(1000),
            revision: Some("draft".into()),
            raw_dutch: Some("We deploy envoyy tomorrow".into()),
            raw_english: None,
            words: vec![],
            avg_logprob: Some(-0.4),
            confidence_source: Some("whisper_dtw".into()),
            ai_corrections: vec![AiCorrection {
                id: "c1".into(),
                from: "envoyy".into(),
                to: "Envoy".into(),
                confidence: 0.91,
                reason: "context term".into(),
                source: "context_pack".into(),
                evidence_ref: None,
                applied_at: Utc::now().to_rfc3339(),
                reverted: false,
            }],
            is_final: true,
        };

        let pair = revert_one_correction(&mut seg, "c1").unwrap();
        assert_eq!(pair, ("envoyy".to_string(), "Envoy".to_string()));
        assert_eq!(seg.dutch, "We deploy envoyy tomorrow");
        assert!(seg.ai_corrections[0].reverted);
    }
}
