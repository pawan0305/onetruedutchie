//! Sovereign Read-Only Loopback MCP Server (JSON-RPC 2.0 over Streamable HTTP).
//!
//! Security invariants:
//! - Strictly binds `127.0.0.1:<port>` (never exposed to LAN/WAN).
//! - Constant-time Bearer token validation against CSPRNG `mcp_token`.
//! - Opens `dutchie.db` exclusively via `SQLITE_OPEN_READ_ONLY` (WAL allows concurrent readers).
//! - Strictly hides every meeting where `no_mcp = 1`.
//! - Zero GPU VRAM usage (pure SQLite FTS5 + pure-Rust cosine vector search).

use std::sync::atomic::Ordering;
use std::sync::Arc;

use anyhow::{anyhow, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio_util::sync::CancellationToken;
use uuid::Uuid;

use crate::embeddings;
use crate::settings;
use crate::state::AppState;

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 256 * 1024;
const PROTOCOL_VERSION: &str = "2024-11-05";

#[derive(Debug, serde::Serialize)]
pub struct McpClientConfig {
    pub url: String,
    pub token: String,
    pub port: u16,
    pub running: bool,
    pub claude_json: String,
    pub cursor_json: String,
}

pub fn build_client_config(state: &AppState) -> McpClientConfig {
    let (_enabled, port, token) = settings::read_mcp_config();
    let url = format!("http://127.0.0.1:{port}/mcp");
    let cfg = json!({
        "mcpServers": {
            "onetruedutchie": {
                "url": url,
                "headers": {
                    "Authorization": format!("Bearer {token}")
                }
            }
        }
    });
    let pretty = serde_json::to_string_pretty(&cfg).unwrap_or_default();
    McpClientConfig {
        url,
        token,
        port,
        running: state.mcp_running.load(Ordering::Acquire),
        claude_json: pretty.clone(),
        cursor_json: pretty,
    }
}

/// Start or reload the loopback MCP server based on current settings.
pub fn start_or_reload(state: Arc<AppState>) {
    if let Some(prev) = state.mcp_cancel.lock().take() {
        prev.cancel();
    }
    state.mcp_running.store(false, Ordering::Release);

    let (enabled, port, token) = settings::read_mcp_config();
    if !enabled || token.trim().is_empty() {
        return;
    }

    let cancel = CancellationToken::new();
    *state.mcp_cancel.lock() = Some(cancel.clone());

    tauri::async_runtime::spawn(async move {
        let addr = format!("127.0.0.1:{port}");
        let listener = match TcpListener::bind(&addr).await {
            Ok(l) => l,
            Err(err) => {
                tracing::warn!(?err, %addr, "failed to bind MCP loopback listener");
                state.mcp_running.store(false, Ordering::Release);
                return;
            }
        };
        tracing::info!(%addr, "sovereign read-only MCP server listening");
        state.mcp_running.store(true, Ordering::Release);

        loop {
            tokio::select! {
                _ = cancel.cancelled() => break,
                accepted = listener.accept() => match accepted {
                    Ok((stream, _peer)) => {
                        let st = Arc::clone(&state);
                        let tok = token.clone();
                        tauri::async_runtime::spawn(async move {
                            if let Err(err) = handle_connection(stream, st, tok).await {
                                tracing::debug!(?err, "mcp connection ended");
                            }
                        });
                    }
                    Err(err) => {
                        tracing::debug!(?err, "mcp accept error");
                        tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                    }
                }
            }
        }

        state.mcp_running.store(false, Ordering::Release);
        tracing::info!("MCP server stopped");
    });
}

fn constant_time_eq(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for (&x, &y) in ab.iter().zip(bb.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

async fn handle_connection(
    mut stream: TcpStream,
    state: Arc<AppState>,
    expected_token: String,
) -> Result<()> {
    let (method, path, auth_header, body) = read_http_request(&mut stream).await?;

    if method == "OPTIONS" {
        write_response(&mut stream, "204 No Content", "text/plain", b"").await?;
        return Ok(());
    }
    if path == "/healthz" && method == "GET" {
        let body = json!({ "ok": true, "read_only": true, "service": "onetruedutchie-mcp" });
        let bytes = serde_json::to_vec(&body)?;
        write_response(&mut stream, "200 OK", "application/json", &bytes).await?;
        return Ok(());
    }

    if path != "/mcp" {
        write_response(
            &mut stream,
            "404 Not Found",
            "application/json",
            br#"{"error":"not found"}"#,
        )
        .await?;
        return Ok(());
    }

    let provided = auth_header
        .as_deref()
        .and_then(|h| h.strip_prefix("Bearer ").or_else(|| h.strip_prefix("bearer ")))
        .map(str::trim)
        .unwrap_or("");
    if provided.is_empty() || !constant_time_eq(provided, &expected_token) {
        write_response(
            &mut stream,
            "401 Unauthorized",
            "application/json",
            br#"{"error":"unauthorized"}"#,
        )
        .await?;
        return Ok(());
    }

    if method != "POST" {
        write_response(
            &mut stream,
            "405 Method Not Allowed",
            "application/json",
            br#"{"error":"method not allowed"}"#,
        )
        .await?;
        return Ok(());
    }

    let req: Value = match serde_json::from_slice(&body) {
        Ok(v) => v,
        Err(err) => {
            let resp = jsonrpc_error(Value::Null, -32700, &format!("parse error: {err}"));
            let bytes = serde_json::to_vec(&resp)?;
            write_response(&mut stream, "400 Bad Request", "application/json", &bytes).await?;
            return Ok(());
        }
    };

    let rpc_resp = dispatch_jsonrpc(&state, req).await;
    match rpc_resp {
        Some(v) => {
            let bytes = serde_json::to_vec(&v)?;
            write_response(&mut stream, "200 OK", "application/json", &bytes).await?;
        }
        None => {
            // Notification (no `id`) -> 202 Accepted empty body.
            write_response(&mut stream, "202 Accepted", "application/json", b"").await?;
        }
    }
    Ok(())
}

async fn read_http_request(stream: &mut TcpStream) -> Result<(String, String, Option<String>, Vec<u8>)> {
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];
    let header_end = loop {
        let n = tokio::time::timeout(std::time::Duration::from_secs(10), stream.read(&mut tmp))
            .await
            .map_err(|_| anyhow!("read timeout"))??;
        if n == 0 {
            return Err(anyhow!("unexpected EOF"));
        }
        buf.extend_from_slice(&tmp[..n]);
        if let Some(pos) = find_header_end(&buf) {
            break pos;
        }
        if buf.len() > MAX_HEADER_BYTES {
            return Err(anyhow!("headers too large"));
        }
    };

    let header_str = std::str::from_utf8(&buf[..header_end])?;
    let mut lines = header_str.split("\r\n");
    let req_line = lines.next().ok_or_else(|| anyhow!("missing request line"))?;
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let raw_path = parts.next().unwrap_or("/");
    let path = raw_path.split('?').next().unwrap_or("/").to_string();

    let mut content_len: usize = 0;
    let mut is_chunked = false;
    let mut auth_header = None;
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            let kl = k.trim().to_ascii_lowercase();
            let val = v.trim();
            match kl.as_str() {
                "content-length" => content_len = val.parse().unwrap_or(0),
                "transfer-encoding" => {
                    is_chunked = val.to_ascii_lowercase().contains("chunked");
                }
                "authorization" => auth_header = Some(val.to_string()),
                _ => {}
            }
        }
    }

    if content_len > MAX_BODY_BYTES {
        return Err(anyhow!("body too large"));
    }

    let mut body = buf[header_end + 4..].to_vec();
    if is_chunked {
        while !body.windows(5).any(|w| w == b"0\r\n\r\n") && body.len() < MAX_BODY_BYTES {
            let n = tokio::time::timeout(std::time::Duration::from_secs(10), stream.read(&mut tmp))
                .await
                .map_err(|_| anyhow!("body timeout"))??;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
        }
        body = decode_chunked(&body)?;
    } else {
        while body.len() < content_len {
            let n = tokio::time::timeout(std::time::Duration::from_secs(10), stream.read(&mut tmp))
                .await
                .map_err(|_| anyhow!("body timeout"))??;
            if n == 0 {
                break;
            }
            body.extend_from_slice(&tmp[..n]);
            if body.len() > MAX_BODY_BYTES {
                return Err(anyhow!("body too large"));
            }
        }
        body.truncate(content_len);
    }

    Ok((method, path, auth_header, body))
}

fn find_header_end(buf: &[u8]) -> Option<usize> {
    buf.windows(4).position(|w| w == b"\r\n\r\n")
}

fn decode_chunked(input: &[u8]) -> Result<Vec<u8>> {
    let mut out = Vec::new();
    let mut pos = 0usize;
    while pos < input.len() {
        let Some(rel_crlf) = input[pos..].windows(2).position(|w| w == b"\r\n") else {
            break;
        };
        let size_str = std::str::from_utf8(&input[pos..pos + rel_crlf])?.trim();
        let size_hex = size_str.split(';').next().unwrap_or("0").trim();
        let size = usize::from_str_radix(size_hex, 16).unwrap_or(0);
        pos += rel_crlf + 2;
        if size == 0 {
            break;
        }
        if pos + size > input.len() || out.len() + size > MAX_BODY_BYTES {
            return Err(anyhow!("invalid chunked body"));
        }
        out.extend_from_slice(&input[pos..pos + size]);
        pos += size + 2; // skip trailing CRLF
    }
    Ok(out)
}

async fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &[u8],
) -> Result<()> {
    let head = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\nAccess-Control-Allow-Origin: http://127.0.0.1\r\nAccess-Control-Allow-Headers: Authorization, Content-Type\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes()).await?;
    if !body.is_empty() {
        stream.write_all(body).await?;
    }
    stream.flush().await?;
    Ok(())
}

fn jsonrpc_ok(id: Value, result: Value) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "result": result
    })
}

fn jsonrpc_error(id: Value, code: i64, message: &str) -> Value {
    json!({
        "jsonrpc": "2.0",
        "id": id,
        "error": { "code": code, "message": message }
    })
}

async fn dispatch_jsonrpc(state: &Arc<AppState>, req: Value) -> Option<Value> {
    let id = req.get("id").cloned();
    let method = req.get("method").and_then(|v| v.as_str()).unwrap_or("");
    let params = req.get("params").cloned().unwrap_or_else(|| json!({}));

    let Some(req_id) = id else {
        return None;
    };

    let result = match method {
        "initialize" => Ok(json!({
            "protocolVersion": PROTOCOL_VERSION,
            "capabilities": {
                "tools": { "listChanged": false }
            },
            "serverInfo": {
                "name": "onetruedutchie-mcp",
                "version": "2.0.0"
            }
        })),
        "ping" => Ok(json!({})),
        "tools/list" => Ok(json!({
            "tools": [
                {
                    "name": "list_recent_meetings",
                    "description": "List recent meetings stored locally in OneTrueDutchie (excludes meetings marked private/no_mcp).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "limit": { "type": "integer", "minimum": 1, "maximum": 50, "default": 20 }
                        }
                    }
                },
                {
                    "name": "search_meetings",
                    "description": "Hybrid BM25 + semantic search across transcripts, notes, summaries, and shared slide OCR (0 GPU VRAM, read-only).",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "query": { "type": "string" },
                            "speaker": { "type": "string" },
                            "limit": { "type": "integer", "minimum": 1, "maximum": 30, "default": 10 }
                        },
                        "required": ["query"]
                    }
                },
                {
                    "name": "get_meeting",
                    "description": "Fetch full metadata, summary, beats, notes, and cited transcript snippets for a meeting ID.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "meeting_id": { "type": "string" },
                            "max_segments": { "type": "integer", "minimum": 10, "maximum": 400, "default": 160 }
                        },
                        "required": ["meeting_id"]
                    }
                },
                {
                    "name": "get_speaker_dossier",
                    "description": "Get cross-meeting dossier (recent appearances, snippets, open action items) for a speaker name or profile ID.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "name": { "type": "string" },
                            "profile_id": { "type": "string" }
                        }
                    }
                },
                {
                    "name": "get_meeting_slides",
                    "description": "Get OCR text extracted from shared screens/slides aligned to transcript timestamps for a meeting.",
                    "inputSchema": {
                        "type": "object",
                        "properties": {
                            "meeting_id": { "type": "string" }
                        },
                        "required": ["meeting_id"]
                    }
                }
            ]
        })),
        "tools/call" => {
            let name = params.get("name").and_then(|v| v.as_str()).unwrap_or("");
            let args = params.get("arguments").cloned().unwrap_or_else(|| json!({}));
            run_tool(state, name, args).await
        }
        other => Err((-32601, format!("method not found: {other}"))),
    };

    Some(match result {
        Ok(val) => jsonrpc_ok(req_id, val),
        Err((code, msg)) => jsonrpc_error(req_id, code, &msg),
    })
}

async fn run_tool(
    state: &Arc<AppState>,
    name: &str,
    args: Value,
) -> std::result::Result<Value, (i64, String)> {
    let db = Arc::clone(&state.db);
    let name = name.to_string();
    let out = tokio::task::spawn_blocking(move || -> Result<Value> {
        match name.as_str() {
            "list_recent_meetings" => {
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(20) as usize;
                let rows = db.list_recent_meetings_for_mcp(limit)?;
                Ok(serde_json::to_value(rows)?)
            }
            "search_meetings" => {
                let query = args.get("query").and_then(|v| v.as_str()).unwrap_or("");
                let speaker = args.get("speaker").and_then(|v| v.as_str());
                let limit = args.get("limit").and_then(|v| v.as_u64()).unwrap_or(10) as usize;
                let qv = embeddings::embed_local(query);
                let hits = db.hybrid_search(
                    query,
                    speaker,
                    Some((embeddings::LOCAL_MODEL_ID, &qv)),
                    limit,
                    true,
                    None,
                )?;
                Ok(serde_json::to_value(hits)?)
            }
            "get_meeting" => {
                let mid_s = args
                    .get("meeting_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("meeting_id required"))?;
                let mid = Uuid::parse_str(mid_s)?;
                let max_segs = args
                    .get("max_segments")
                    .and_then(|v| v.as_u64())
                    .unwrap_or(160) as usize;
                let conn = db.open_read_only()?;
                let m = crate::db::load_meeting_from_conn(&conn, mid)?;
                if m.no_mcp {
                    return Err(anyhow!("meeting is marked private (no_mcp)"));
                }
                let segs: Vec<Value> = m
                    .segments
                    .iter()
                    .filter(|s| s.is_final)
                    .take(max_segs)
                    .map(|s| {
                        json!({
                            "id": s.id,
                            "offset_ms": s.offset_ms,
                            "speaker": s.speaker,
                            "language": s.language,
                            "text": s.dutch,
                            "english": s.english,
                            "bookmarked": s.bookmarked,
                        })
                    })
                    .collect();
                Ok(json!({
                    "id": m.id,
                    "title": m.title,
                    "started_at": m.started_at,
                    "ended_at": m.ended_at,
                    "tags": m.tags,
                    "attendees": m.attendees,
                    "summary": m.summary,
                    "beats": m.beats,
                    "notes": m.notes,
                    "segment_count_total": m.segments.len(),
                    "segments": segs,
                }))
            }
            "get_speaker_dossier" => {
                let name = args.get("name").and_then(|v| v.as_str());
                let pid = args.get("profile_id").and_then(|v| v.as_str());
                let d = db.speaker_dossier(pid, name, true)?;
                Ok(serde_json::to_value(d)?)
            }
            "get_meeting_slides" => {
                let mid_s = args
                    .get("meeting_id")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| anyhow!("meeting_id required"))?;
                let mid = Uuid::parse_str(mid_s)?;
                let conn = db.open_read_only()?;
                let m = crate::db::load_meeting_from_conn(&conn, mid)?;
                if m.no_mcp {
                    return Err(anyhow!("meeting is marked private (no_mcp)"));
                }
                let slides = crate::db::get_slides_from_conn(&conn, mid)?;
                Ok(serde_json::to_value(slides)?)
            }
            other => Err(anyhow!("unknown tool: {other}")),
        }
    })
    .await
    .map_err(|e| (-32000, e.to_string()))?;

    match out {
        Ok(val) => {
            let text = serde_json::to_string_pretty(&val).unwrap_or_default();
            Ok(json!({
                "content": [{ "type": "text", "text": text }],
                "isError": false
            }))
        }
        Err(err) => Ok(json!({
            "content": [{ "type": "text", "text": err.to_string() }],
            "isError": true
        })),
    }
}
