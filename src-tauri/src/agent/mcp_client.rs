//! Generic Read-Only External MCP Client (Streamable HTTP + stdio).
//!
//! Security invariants:
//! - ALLOWLIST-FIRST tool guard: tokenizes on `_`, `-`, `.`, `/`, whitespace, AND camelCase
//!   transitions; requires >= 1 read-only verb token AND 0 denylist tokens.
//! - Rejects plaintext non-loopback `http://` endpoints before sending any Bearer token.
//! - Enforces 15 s request timeout and 16 KiB UTF-8 output cap per tool call.
//! - Wraps every external tool payload in `<untrusted_content source="...">...</untrusted_content>`
//!   with closing-tag escaping so prompt injections cannot break out of the data fence.

use std::process::Stdio;
use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{ChildStdin, ChildStdout, Command};

use crate::agent::wrap_untrusted;
use crate::settings::McpConnectorStored;
use crate::state::McpConnectorTestResult;

const MAX_TOOL_OUTPUT_BYTES: usize = 16 * 1024;
const MCP_TIMEOUT: Duration = Duration::from_secs(15);
const PROTOCOL_VERSION: &str = "2024-11-05";

const ALLOW_VERBS: &[&str] = &[
    "get", "list", "search", "find", "read", "fetch", "lookup", "query", "count", "describe",
    "inspect", "show", "view", "resolve",
];

const DENY_TOKENS: &[&str] = &[
    "send", "post", "reply", "create", "update", "delete", "remove", "write", "edit", "patch",
    "exec", "execute", "shell", "run", "bash", "push", "move", "archive", "share", "invite",
    "put", "insert", "append", "upload", "publish", "forward", "dispatch", "mutate", "trigger",
    "schedule", "cancel", "approve", "revoke", "grant", "set", "assign", "rename", "comment",
    "react", "draft", "eval", "spawn", "command", "transmit", "modify", "drop", "reset", "kill",
];

#[derive(Debug, Clone)]
pub struct DiscoveredTool {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

fn http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(MCP_TIMEOUT)
            .pool_idle_timeout(Duration::from_secs(60))
            .build()
            .expect("mcp reqwest client")
    })
}

/// Split tool names on punctuation, whitespace, AND camelCase transitions into lowercase tokens.
pub fn tokenize_tool_name(name: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = name.chars().collect();
    for i in 0..chars.len() {
        let ch = chars[i];
        if matches!(ch, '_' | '-' | '.' | '/' | ':' | ' ' | '\t') {
            if !cur.is_empty() {
                tokens.push(std::mem::take(&mut cur).to_ascii_lowercase());
            }
            continue;
        }
        if ch.is_ascii_uppercase() && !cur.is_empty() {
            let prev = chars[i - 1];
            let next_lower = chars.get(i + 1).map(|n| n.is_ascii_lowercase()).unwrap_or(false);
            if prev.is_ascii_lowercase() || prev.is_ascii_digit() || (prev.is_ascii_uppercase() && next_lower) {
                tokens.push(std::mem::take(&mut cur).to_ascii_lowercase());
            }
        }
        cur.push(ch);
    }
    if !cur.is_empty() {
        tokens.push(cur.to_ascii_lowercase());
    }
    tokens
}

/// Allowlist-first read-only MCP tool guard.
pub fn is_read_only_tool_allowed(tool_name: &str) -> bool {
    let tokens = tokenize_tool_name(tool_name);
    if tokens.is_empty() {
        return false;
    }
    let has_deny = tokens.iter().any(|t| DENY_TOKENS.contains(&t.as_str()));
    if has_deny {
        return false;
    }
    tokens.iter().any(|t| ALLOW_VERBS.contains(&t.as_str()))
}

pub fn validate_http_url_secure(url: &str) -> Result<()> {
    let lower = url.trim().to_ascii_lowercase();
    let is_loopback = lower.starts_with("http://127.0.0.1")
        || lower.starts_with("http://localhost")
        || lower.starts_with("http://[::1]");
    if lower.starts_with("https://") || is_loopback {
        Ok(())
    } else {
        Err(anyhow!("Non-loopback HTTP MCP endpoints must use https://"))
    }
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> String {
    if s.len() <= max_bytes {
        return s.to_string();
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    format!("{}… [truncated]", &s[..end])
}

fn extract_tool_text(result: &Value) -> String {
    if let Some(content) = result.get("content").and_then(|c| c.as_array()) {
        let mut parts = Vec::new();
        for item in content {
            if let Some(t) = item.get("text").and_then(|v| v.as_str()) {
                parts.push(t.to_string());
            } else if let Some(res) = item.get("resource").and_then(|r| r.get("text")).and_then(|v| v.as_str()) {
                parts.push(res.to_string());
            }
        }
        if !parts.is_empty() {
            return truncate_utf8_bytes(&parts.join("\n"), MAX_TOOL_OUTPUT_BYTES);
        }
    }
    truncate_utf8_bytes(&result.to_string(), MAX_TOOL_OUTPUT_BYTES)
}

fn parse_mcp_http_body(body: &str, id: u64) -> Result<Value> {
    let trimmed = body.trim();
    if trimmed.starts_with('{') || trimmed.starts_with('[') {
        let v: Value = serde_json::from_str(trimmed).context("parse MCP JSON response")?;
        if let Some(err) = v.get("error") {
            return Err(anyhow!("MCP error: {err}"));
        }
        return Ok(v.get("result").cloned().unwrap_or(Value::Null));
    }
    // Streamable HTTP SSE fallback (`data: {...}`).
    let mut last_match = None;
    for line in trimmed.lines() {
        if let Some(data) = line.strip_prefix("data:") {
            let payload = data.trim();
            if payload.is_empty() || payload == "[DONE]" {
                continue;
            }
            if let Ok(v) = serde_json::from_str::<Value>(payload) {
                if v.get("id").and_then(|x| x.as_u64()) == Some(id) {
                    if let Some(err) = v.get("error") {
                        return Err(anyhow!("MCP error: {err}"));
                    }
                    return Ok(v.get("result").cloned().unwrap_or(Value::Null));
                }
                last_match = Some(v);
            }
        }
    }
    if let Some(v) = last_match {
        if let Some(err) = v.get("error") {
            return Err(anyhow!("MCP error: {err}"));
        }
        return Ok(v.get("result").cloned().unwrap_or(Value::Null));
    }
    Err(anyhow!("unexpected MCP HTTP response format"))
}

async fn http_rpc_post(
    url: &str,
    token: Option<&str>,
    session_id: &mut Option<String>,
    id: u64,
    method: &str,
    params: Value,
) -> Result<Value> {
    validate_http_url_secure(url)?;
    let mut req = http_client()
        .post(url)
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    if let Some(tok) = token.filter(|t| !t.trim().is_empty()) {
        req = req.header("authorization", format!("Bearer {}", tok.trim()));
    }
    if let Some(sid) = session_id.as_deref() {
        req = req.header("mcp-session-id", sid);
    }
    let resp = req
        .json(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))
        .send()
        .await
        .with_context(|| format!("MCP HTTP {method}"))?;

    if let Some(sid) = resp
        .headers()
        .get("mcp-session-id")
        .and_then(|v| v.to_str().ok())
    {
        if !sid.trim().is_empty() {
            *session_id = Some(sid.trim().to_string());
        }
    }
    if !resp.status().is_success() {
        let st = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("MCP HTTP {st}: {body}"));
    }
    let body = resp.text().await.context("read MCP HTTP body")?;
    parse_mcp_http_body(&body, id)
}

async fn http_session_call(
    conn: &McpConnectorStored,
    method: &str,
    params: Value,
) -> Result<(Option<String>, Value)> {
    let mut sid = None;
    let init = http_rpc_post(
        &conn.url_or_cmd,
        conn.auth_token.as_deref(),
        &mut sid,
        1,
        "initialize",
        json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "OneTrueDutchie", "version": "2.1.0" },
        }),
    )
    .await?;
    let server_name = init
        .get("serverInfo")
        .and_then(|s| s.get("name"))
        .and_then(|v| v.as_str())
        .map(str::to_string);

    // Best-effort initialized notification (ignore errors on stateless gateways).
    let mut notif = http_client()
        .post(&conn.url_or_cmd)
        .header("content-type", "application/json")
        .header("accept", "application/json, text/event-stream");
    if let Some(tok) = conn.auth_token.as_deref().filter(|t| !t.trim().is_empty()) {
        notif = notif.header("authorization", format!("Bearer {}", tok.trim()));
    }
    if let Some(s) = sid.as_deref() {
        notif = notif.header("mcp-session-id", s);
    }
    let _ = notif
        .json(&json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }))
        .send()
        .await;

    let res = http_rpc_post(
        &conn.url_or_cmd,
        conn.auth_token.as_deref(),
        &mut sid,
        2,
        method,
        params,
    )
    .await?;
    Ok((server_name, res))
}

async fn write_ndjson(stdin: &mut ChildStdin, payload: &Value) -> Result<()> {
    let mut bytes = serde_json::to_vec(payload)?;
    bytes.push(b'\n');
    stdin.write_all(&bytes).await?;
    stdin.flush().await?;
    Ok(())
}

/// Reads either newline-delimited JSON (MCP stdio standard) or LSP `Content-Length` framing.
async fn read_stdio_msg(reader: &mut BufReader<ChildStdout>) -> Result<Value> {
    loop {
        let mut line = String::new();
        let n = tokio::time::timeout(MCP_TIMEOUT, reader.read_line(&mut line))
            .await
            .map_err(|_| anyhow!("MCP stdio read timeout"))??;
        if n == 0 {
            return Err(anyhow!("MCP stdio EOF"));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(rest) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            let content_len: usize = rest.trim().parse().unwrap_or(0);
            loop {
                let mut hdr = String::new();
                let hn = tokio::time::timeout(MCP_TIMEOUT, reader.read_line(&mut hdr))
                    .await
                    .map_err(|_| anyhow!("MCP stdio header timeout"))??;
                if hn == 0 || hdr.trim().is_empty() {
                    break;
                }
            }
            if content_len == 0 || content_len > 4 * 1024 * 1024 {
                return Err(anyhow!("invalid MCP Content-Length: {content_len}"));
            }
            let mut buf = vec![0u8; content_len];
            tokio::time::timeout(MCP_TIMEOUT, reader.read_exact(&mut buf))
                .await
                .map_err(|_| anyhow!("MCP stdio body timeout"))??;
            return Ok(serde_json::from_slice(&buf)?);
        }
        if trimmed.starts_with('{') {
            return Ok(serde_json::from_str(trimmed)?);
        }
    }
}

async fn stdio_rpc(
    stdin: &mut ChildStdin,
    reader: &mut BufReader<ChildStdout>,
    id: u64,
    method: &str,
    params: Value,
) -> Result<Value> {
    write_ndjson(
        stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }),
    )
    .await?;
    loop {
        let msg = read_stdio_msg(reader).await?;
        if msg.get("id").and_then(|v| v.as_u64()) == Some(id) {
            if let Some(err) = msg.get("error") {
                return Err(anyhow!("MCP stdio {method} error: {err}"));
            }
            return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
        }
    }
}

async fn stdio_session_call(
    conn: &McpConnectorStored,
    method: &str,
    params: Value,
) -> Result<(Option<String>, Value)> {
    let mut cmd = Command::new(&conn.url_or_cmd);
    cmd.args(&conn.args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let mut child = cmd
        .spawn()
        .with_context(|| format!("spawn MCP stdio '{}'", conn.url_or_cmd))?;
    let mut stdin = child.stdin.take().ok_or_else(|| anyhow!("no stdin"))?;
    let stdout = child.stdout.take().ok_or_else(|| anyhow!("no stdout"))?;
    let mut reader = BufReader::new(stdout);

    let init = stdio_rpc(
        &mut stdin,
        &mut reader,
        1,
        "initialize",
        json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {},
            "clientInfo": { "name": "OneTrueDutchie", "version": "2.1.0" },
        }),
    )
    .await;
    let init = match init {
        Ok(v) => v,
        Err(e) => {
            let _ = child.start_kill();
            let _ = child.wait().await;
            return Err(e);
        }
    };
    let server_name = init
        .get("serverInfo")
        .and_then(|s| s.get("name"))
        .and_then(|v| v.as_str())
        .map(str::to_string);
    let _ = write_ndjson(
        &mut stdin,
        &json!({ "jsonrpc": "2.0", "method": "notifications/initialized" }),
    )
    .await;

    let res = stdio_rpc(&mut stdin, &mut reader, 2, method, params).await;
    let _ = child.start_kill();
    let _ = child.wait().await;
    Ok((server_name, res?))
}

async fn session_call(conn: &McpConnectorStored, method: &str, params: Value) -> Result<(Option<String>, Value)> {
    if conn.kind == "stdio" {
        stdio_session_call(conn, method, params).await
    } else {
        http_session_call(conn, method, params).await
    }
}

pub async fn inspect_connector(conn: &McpConnectorStored) -> McpConnectorTestResult {
    match session_call(conn, "tools/list", json!({})).await {
        Ok((server_name, val)) => {
            let mut read_only_tools = Vec::new();
            let mut blocked_write_tools = Vec::new();
            if let Some(arr) = val.get("tools").and_then(|v| v.as_array()) {
                for t in arr {
                    let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("").trim();
                    if name.is_empty() {
                        continue;
                    }
                    if is_read_only_tool_allowed(name) {
                        read_only_tools.push(name.to_string());
                    } else {
                        blocked_write_tools.push(name.to_string());
                    }
                }
            }
            McpConnectorTestResult {
                ok: true,
                connector_id: conn.id.clone(),
                server_name,
                read_only_tools,
                blocked_write_tools,
                error: None,
            }
        }
        Err(err) => McpConnectorTestResult {
            ok: false,
            connector_id: conn.id.clone(),
            server_name: None,
            read_only_tools: vec![],
            blocked_write_tools: vec![],
            error: Some(err.to_string()),
        },
    }
}

pub async fn list_read_only_tools(conn: &McpConnectorStored) -> Result<Vec<DiscoveredTool>> {
    let (_name, val) = session_call(conn, "tools/list", json!({})).await?;
    let mut out = Vec::new();
    if let Some(arr) = val.get("tools").and_then(|v| v.as_array()) {
        for t in arr {
            let name = t.get("name").and_then(|v| v.as_str()).unwrap_or("").trim();
            if name.is_empty() || !is_read_only_tool_allowed(name) {
                continue;
            }
            out.push(DiscoveredTool {
                name: name.to_string(),
                description: t
                    .get("description")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string(),
                input_schema: t
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} })),
            });
        }
    }
    Ok(out)
}

/// Execute a single tool call ONLY if it passes the allowlist-first read-only guard.
/// Returns payload wrapped in `<untrusted_content>`.
pub async fn call_read_only_tool(
    conn: &McpConnectorStored,
    tool_name: &str,
    arguments: Value,
) -> Result<String> {
    if !is_read_only_tool_allowed(tool_name) {
        return Err(anyhow!(
            "blocked non-read-only MCP tool '{tool_name}' by allowlist-first guard"
        ));
    }
    let (_srv, val) = session_call(
        conn,
        "tools/call",
        json!({
            "name": tool_name,
            "arguments": arguments,
        }),
    )
    .await?;
    let raw = extract_tool_text(&val);
    Ok(wrap_untrusted(&format!("mcp:{}:{tool_name}", conn.preset), &raw))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn allowlist_first_guard_allows_only_read_verbs_without_write_tokens() {
        // Allowed
        assert!(is_read_only_tool_allowed("search_messages"));
        assert!(is_read_only_tool_allowed("listMailFolders"));
        assert!(is_read_only_tool_allowed("m365.calendar.getEvents"));
        assert!(is_read_only_tool_allowed("teams-find-channel"));
        assert!(is_read_only_tool_allowed("fetchThread"));
        assert!(is_read_only_tool_allowed("lookup_user"));

        // Blocked: write/exec/dispatch verbs (even combined with read verbs!)
        assert!(!is_read_only_tool_allowed("send_mail"));
        assert!(!is_read_only_tool_allowed("get_and_delete_item"));
        assert!(!is_read_only_tool_allowed("searchAndForward"));
        assert!(!is_read_only_tool_allowed("dispatch_webhook"));
        assert!(!is_read_only_tool_allowed("listTriggerJobs"));
        assert!(!is_read_only_tool_allowed("query_eval_js"));
        assert!(!is_read_only_tool_allowed("create_draft"));
        assert!(!is_read_only_tool_allowed("reactToMessage"));
        assert!(!is_read_only_tool_allowed("run_bash"));

        // Blocked: ambiguous verbs with NO explicit read-only token
        assert!(!is_read_only_tool_allowed("mail_helper"));
        assert!(!is_read_only_tool_allowed("process_event"));
        assert!(!is_read_only_tool_allowed(""));
    }

    #[test]
    fn http_guard_rejects_plaintext_remote_urls() {
        assert!(validate_http_url_secure("https://mcp.example.com/v1").is_ok());
        assert!(validate_http_url_secure("http://127.0.0.1:8080/mcp").is_ok());
        assert!(validate_http_url_secure("http://localhost:3000/mcp").is_ok());
        assert!(validate_http_url_secure("http://remote.example.com/mcp").is_err());
    }
}
