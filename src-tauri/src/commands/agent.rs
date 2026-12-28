//! Tauri IPC commands for OneTrueDutchie v2.1 Personal Agent, model picker,
//! Copilot CLI status, privacy DLP flags, read-only MCP connectors,
//! local context folders, and pre-call Context Packs.

use std::sync::Arc;

use serde_json::json;
use tauri::State;
use uuid::Uuid;

use crate::agent::{self, context_pack, local_docs, mcp_client};
use crate::copilot_provider;
use crate::openai::OpenAIClient;
use crate::settings::{self, SettingsView};
use crate::state::{
    AgentAskResult, AppState, ContextFolderInfo, ContextPack, CopilotCliStatus,
    McpConnectorTestResult, ModelOption,
};

#[tauri::command]
pub async fn set_agent_settings(
    llm_live_provider: Option<String>,
    agent_provider: Option<String>,
    agent_model: Option<String>,
    copilot_host: Option<String>,
) -> Result<SettingsView, String> {
    tokio::task::spawn_blocking(move || {
        settings::set_agent_settings(
            llm_live_provider.as_deref(),
            agent_provider.as_deref(),
            agent_model.as_deref(),
            copilot_host.as_deref(),
        )
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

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
