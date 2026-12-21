//! Official GitHub Copilot CLI (`copilot --server --stdio`) adapter.
//!
//! Security & compliance invariants:
//! - Strictly spawns the user's already-installed, already-authenticated official
//!   `copilot` CLI binary via documented LSP `Content-Length` JSON-RPC 2.0 over stdio.
//! - NEVER extracts tokens, NEVER mimics IDE headers, NEVER calls undocumented endpoints.
//! - Disables all built-in shell / filesystem / edit tools inside meeting sessions so
//!   spoken transcripts and external snippets remain strictly `<untrusted_content>`.
//! - Zero hardcoded tenant/company hostnames — host comes strictly from user config.

use std::path::PathBuf;
use std::process::Stdio;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use serde_json::{json, Value};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::{ChildStdin, ChildStdout, Command};

use crate::state::{CopilotCliStatus, ModelOption};

pub fn detect_copilot_bin() -> Option<PathBuf> {
    let candidates = [
        "/opt/homebrew/bin/copilot",
        "/usr/local/bin/copilot",
    ];
    for c in candidates {
        let p = PathBuf::from(c);
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(home) = std::env::var("HOME") {
        let local = PathBuf::from(home).join(".local/bin/copilot");
        if local.exists() {
            return Some(local);
        }
    }
    if let Ok(path_env) = std::env::var("PATH") {
        for dir in path_env.split(':') {
            let p = PathBuf::from(dir).join("copilot");
            if p.exists() {
                return Some(p);
            }
        }
    }
    None
}

fn normalized_host(raw: &str) -> String {
    let h = raw
        .trim()
        .trim_start_matches("https://")
        .trim_start_matches("http://")
        .trim_end_matches('/');
    if h.is_empty() {
        "github.com".to_string()
    } else {
        h.to_string()
    }
}

fn spawn_copilot_stdio(host: &str) -> Result<tokio::process::Child> {
    let bin = detect_copilot_bin().ok_or_else(|| {
        anyhow!("GitHub Copilot CLI (`copilot`) not installed. Install it and run `copilot login`.")
    })?;
    let mut cmd = Command::new(&bin);
    cmd.args(["--server", "--stdio"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .kill_on_drop(true);
    let h = normalized_host(host);
    cmd.env("GH_HOST", &h);
    cmd.spawn().with_context(|| format!("spawn {:?}", bin))
}

async fn write_lsp_msg(stdin: &mut ChildStdin, payload: &Value) -> Result<()> {
    let bytes = serde_json::to_vec(payload)?;
    let header = format!("Content-Length: {}\r\n\r\n", bytes.len());
    stdin.write_all(header.as_bytes()).await?;
    stdin.write_all(&bytes).await?;
    stdin.flush().await?;
    Ok(())
}

async fn read_lsp_msg(reader: &mut BufReader<ChildStdout>) -> Result<Value> {
    let mut content_len: usize = 0;
    loop {
        let mut line = String::new();
        let n = tokio::time::timeout(Duration::from_secs(15), reader.read_line(&mut line))
            .await
            .map_err(|_| anyhow!("copilot stdio read timeout"))??;
        if n == 0 {
            return Err(anyhow!("copilot stdio EOF"));
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            break;
        }
        if let Some(rest) = trimmed
            .strip_prefix("Content-Length:")
            .or_else(|| trimmed.strip_prefix("content-length:"))
        {
            content_len = rest.trim().parse().unwrap_or(0);
        }
    }
    if content_len == 0 || content_len > 4 * 1024 * 1024 {
        return Err(anyhow!("invalid Content-Length: {content_len}"));
    }
    let mut buf = vec![0u8; content_len];
    tokio::time::timeout(Duration::from_secs(15), reader.read_exact(&mut buf))
        .await
        .map_err(|_| anyhow!("copilot stdio body timeout"))??;
    Ok(serde_json::from_slice(&buf)?)
}

async fn rpc_call(
    stdin: &mut ChildStdin,
    reader: &mut BufReader<ChildStdout>,
    id: u64,
    method: &str,
    params: Value,
) -> Result<Value> {
    write_lsp_msg(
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
        let msg = read_lsp_msg(reader).await?;
        if msg.get("id").and_then(|v| v.as_u64()) == Some(id) {
            if let Some(err) = msg.get("error") {
                return Err(anyhow!("copilot rpc {method} error: {err}"));
            }
            return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
        }
    }
}

pub async fn check_cli_status(host: &str) -> CopilotCliStatus {
    let resolved_host = normalized_host(host);
    let Some(bin) = detect_copilot_bin() else {
        return CopilotCliStatus {
            installed: false,
            bin_path: String::new(),
            version: None,
            host: resolved_host,
            authenticated: false,
            detail: Some("Install the official GitHub Copilot CLI (`copilot`) to enable GHE SSO.".into()),
        };
    };
    let bin_path = bin.to_string_lossy().to_string();
    let version = Command::new(&bin)
        .arg("--version")
        .output()
        .await
        .ok()
        .filter(|o| o.status.success())
        .map(|o| String::from_utf8_lossy(&o.stdout).trim().to_string())
        .filter(|s| !s.is_empty());

    match list_models(&resolved_host).await {
        Ok(models) => CopilotCliStatus {
            installed: true,
            bin_path,
            version,
            host: resolved_host,
            authenticated: true,
            detail: Some(format!("{} permitted model(s) available", models.len())),
        },
        Err(err) => CopilotCliStatus {
            installed: true,
            bin_path,
            version,
            host: resolved_host,
            authenticated: false,
            detail: Some(err.to_string()),
        },
    }
}

/// Query permitted models from `copilot --server --stdio` via documented `models.list`.
pub async fn list_models(host: &str) -> Result<Vec<ModelOption>> {
    let mut child = spawn_copilot_stdio(host)?;
    let mut stdin = child.stdin.take().ok_or_else(|| anyhow!("no copilot stdin"))?;
    let stdout = child.stdout.take().ok_or_else(|| anyhow!("no copilot stdout"))?;
    let mut reader = BufReader::new(stdout);

    let _ = rpc_call(
        &mut stdin,
        &mut reader,
        1,
        "ping",
        json!({}),
    )
    .await;

    let res = rpc_call(&mut stdin, &mut reader, 2, "models.list", json!({})).await;
    let _ = child.start_kill();
    let _ = child.wait().await;

    let val = res?;
    let arr = val
        .get("models")
        .and_then(|v| v.as_array())
        .or_else(|| val.as_array())
        .cloned()
        .unwrap_or_default();

    let mut out = Vec::new();
    for item in arr {
        let id = item
            .get("id")
            .or_else(|| item.get("model"))
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .trim()
            .to_string();
        if id.is_empty() {
            continue;
        }
        let label = item
            .get("name")
            .or_else(|| item.get("displayName"))
            .and_then(|v| v.as_str())
            .unwrap_or(&id)
            .to_string();
        let owned_by = item
            .get("vendor")
            .or_else(|| item.get("provider"))
            .and_then(|v| v.as_str())
            .map(str::to_string);
        let tier = infer_model_tier(&id);
        out.push(ModelOption {
            id,
            label,
            owned_by,
            tier,
        });
    }
    Ok(out)
}

/// Run a sandboxed, tool-free single completion through `copilot --server --stdio`.
/// Disables all built-in shell/fs/edit tools so untrusted speech can never execute actions.
pub async fn complete_no_tools(
    host: &str,
    model: &str,
    system: &str,
    user: &str,
) -> Result<String> {
    let mut child = spawn_copilot_stdio(host)?;
    let mut stdin = child.stdin.take().ok_or_else(|| anyhow!("no copilot stdin"))?;
    let stdout = child.stdout.take().ok_or_else(|| anyhow!("no copilot stdout"))?;
    let mut reader = BufReader::new(stdout);

    let mut params = json!({
        "systemMessage": { "mode": "replace", "content": system },
        "availableTools": [],
        "excludeTools": ["bash", "shell", "edit", "write", "read", "grep", "glob"],
    });
    if !model.trim().is_empty() {
        params["model"] = json!(model.trim());
    }

    let created = rpc_call(&mut stdin, &mut reader, 1, "session.create", params).await?;
    let session_id = created
        .get("sessionId")
        .or_else(|| created.get("id"))
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_string();
    if session_id.is_empty() {
        let _ = child.start_kill();
        return Err(anyhow!("copilot session.create returned no sessionId"));
    }

    write_lsp_msg(
        &mut stdin,
        &json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "session.send",
            "params": {
                "sessionId": session_id,
                "prompt": user,
            }
        }),
    )
    .await?;

    let mut answer = String::new();
    let deadline = tokio::time::Instant::now() + Duration::from_secs(45);
    loop {
        if tokio::time::Instant::now() >= deadline {
            break;
        }
        let msg = match read_lsp_msg(&mut reader).await {
            Ok(m) => m,
            Err(_) => break,
        };
        let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
        if method == "session.event" {
            let evt = msg.get("params").and_then(|p| p.get("event")).unwrap_or(&Value::Null);
            let etype = evt.get("type").and_then(|v| v.as_str()).unwrap_or("");
            if etype == "assistant.message_delta" {
                if let Some(d) = evt
                    .get("data")
                    .and_then(|d| d.get("deltaContent"))
                    .and_then(|v| v.as_str())
                {
                    answer.push_str(d);
                }
            } else if etype == "assistant.message" && answer.is_empty() {
                if let Some(c) = evt
                    .get("data")
                    .and_then(|d| d.get("content"))
                    .and_then(|v| v.as_str())
                {
                    answer = c.to_string();
                }
            } else if etype == "session.idle" || etype == "session.error" {
                break;
            }
        }
    }

    let _ = child.start_kill();
    let _ = child.wait().await;
    Ok(answer.trim().to_string())
}

pub fn infer_model_tier(id: &str) -> Option<String> {
    let lower = id.to_ascii_lowercase();
    if lower.contains("mini") || lower.contains("haiku") || lower.contains("flash") || lower.contains("nano") {
        Some("fast".to_string())
    } else if lower.contains("opus")
        || lower.contains("sonnet")
        || lower.contains("pro")
        || lower.contains("o3")
        || lower.contains("o4")
        || lower.contains("r1")
        || lower.contains("reasoning")
    {
        Some("reasoning".to_string())
    } else {
        Some("general".to_string())
    }
}
