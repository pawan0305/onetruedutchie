use std::path::PathBuf;
use std::process::Stdio;

use anyhow::{anyhow, Context, Result};
use bytes::Bytes;
use tauri::path::BaseDirectory;
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const READ_CHUNK: usize = 4096;

/// Spawn the Swift `audio-capture` sidecar.
/// - `stereo == true` → 16 kHz 2-channel interleaved Int16 LE PCM ([mic, sys, ...])
/// - `stereo == false` → 16 kHz mono Int16 LE PCM (mixed mic + sys)
pub async fn start_capture(
    app: &AppHandle,
    cancel: CancellationToken,
    include_mic: bool,
    stereo: bool,
) -> Result<mpsc::Receiver<Bytes>> {
    let app_for_meta = app.clone();
    let bin = resolve_sidecar(app)?;
    tracing::info!(?bin, stereo, include_mic, "spawning audio sidecar");

    let mut cmd = Command::new(&bin);
    if !include_mic {
        cmd.arg("--no-mic");
    }
    if stereo {
        cmd.arg("--stereo");
    }
    cmd.stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd.spawn().with_context(|| format!("spawn {:?}", bin))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("no stdout from sidecar"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("no stderr from sidecar"))?;
    let stdin = child.stdin.take();

    let (tx, rx) = mpsc::channel::<Bytes>(128);

    // Pipe stderr -> tracing & audio:level events.
    tokio::spawn(async move {
        let mut reader = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = reader.next_line().await {
            if let Some(rest) = line.strip_prefix("META:level ") {
                emit_level(&app_for_meta, rest);
            } else if let Some(rest) = line.strip_prefix("ERR ") {
                tracing::warn!(target: "audio_sidecar", "{}", rest);
            } else if let Some(rest) = line.strip_prefix("LOG ") {
                tracing::info!(target: "audio_sidecar", "{}", rest);
            } else {
                tracing::info!(target: "audio_sidecar", "{}", line);
            }
        }
    });

    // Pipe stdout (raw PCM) -> mpsc channel.
    {
        let cancel = cancel.clone();
        tokio::spawn(async move {
            let mut buf = vec![0u8; READ_CHUNK];
            let mut stdout = stdout;
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    res = stdout.read(&mut buf) => match res {
                        Ok(0) => break,
                        Ok(n) => {
                            if tx.send(Bytes::copy_from_slice(&buf[..n])).await.is_err() {
                                break;
                            }
                        }
                        Err(err) => {
                            tracing::warn!(?err, "audio stdout read error");
                            break;
                        }
                    }
                }
            }
            tracing::info!("audio stdout pipe closed");
        });
    }

    // Cancel-on-shutdown: close stdin & ensure child exits cleanly.
    tokio::spawn(async move {
        cancel.cancelled().await;
        drop(stdin);
        tokio::time::sleep(std::time::Duration::from_millis(250)).await;
        let _ = child.start_kill();
        let _ = child.wait().await;
    });

    Ok(rx)
}

/// Record a short microphone-only sample (16 kHz mono Int16 LE PCM) using the
/// signed audio-capture sidecar, for 5-second voiceprint enrollment.
pub async fn capture_mic_sample(app: &AppHandle, seconds: f32) -> Result<Vec<u8>> {
    let secs = seconds.clamp(2.0, 12.0);
    let bin = resolve_sidecar(app)?;
    let app_for_meta = app.clone();
    tracing::info!(?bin, secs, "capturing mic voice enrollment sample");

    let mut cmd = Command::new(&bin);
    cmd.arg("--mic-only")
        .arg(format!("{secs:.1}"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd.spawn().with_context(|| format!("spawn {:?}", bin))?;
    let mut stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("no stdout from sidecar"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("no stderr from sidecar"))?;
    let _stdin = child.stdin.take();

    let meta_task = tokio::spawn(async move {
        let mut reader = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = reader.next_line().await {
            if let Some(rest) = line.strip_prefix("META:level ") {
                emit_level(&app_for_meta, rest);
            } else if let Some(rest) = line.strip_prefix("ERR ") {
                tracing::warn!(target: "audio_enroll", "{}", rest);
            }
        }
    });

    let mut pcm = Vec::with_capacity((secs as usize + 1) * 32_000);
    let read_res = tokio::time::timeout(
        std::time::Duration::from_secs_f32(secs + 4.0),
        stdout.read_to_end(&mut pcm),
    )
    .await;

    let _ = child.start_kill();
    let _ = child.wait().await;
    meta_task.abort();
    let _ = app.emit("audio:level", serde_json::json!({ "mic": 0.0, "sys": 0.0 }));

    match read_res {
        Ok(Ok(_)) if !pcm.is_empty() => Ok(pcm),
        Ok(Ok(_)) => Err(anyhow!("Microphone produced no audio. Check macOS Microphone permission.")),
        Ok(Err(e)) => Err(anyhow!("Failed reading mic audio: {e}")),
        Err(_) => {
            if !pcm.is_empty() {
                Ok(pcm)
            } else {
                Err(anyhow!("Timed out waiting for microphone audio."))
            }
        }
    }
}

fn emit_level(app: &AppHandle, rest: &str) {
    let mut mic: f32 = 0.0;
    let mut sys: f32 = 0.0;
    for kv in rest.split_whitespace() {
        if let Some(v) = kv.strip_prefix("mic=") {
            mic = v.parse().unwrap_or(0.0);
        } else if let Some(v) = kv.strip_prefix("sys=") {
            sys = v.parse().unwrap_or(0.0);
        }
    }
    let _ = app.emit("audio:level", serde_json::json!({ "mic": mic, "sys": sys }));
}

fn resolve_sidecar(app: &AppHandle) -> Result<PathBuf> {
    let triple = if cfg!(target_arch = "aarch64") {
        "aarch64-apple-darwin"
    } else if cfg!(target_arch = "x86_64") {
        "x86_64-apple-darwin"
    } else {
        return Err(anyhow!("unsupported architecture for audio sidecar"));
    };
    let bundled_name = format!("audio-capture-{triple}");

    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            for name in [bundled_name.as_str(), "audio-capture"] {
                let p = dir.join(name);
                if p.exists() {
                    return Ok(p);
                }
            }
        }
    }
    if let Ok(p) = app.path().resolve(&bundled_name, BaseDirectory::Resource) {
        if p.exists() {
            return Ok(p);
        }
    }
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("binaries")
        .join(&bundled_name);
    if dev.exists() {
        return Ok(dev);
    }
    Err(anyhow!(
        "audio sidecar not found. Expected `{}` next to the app binary or under `src-tauri/binaries/`. Run `npm run build:swift`.",
        bundled_name
    ))
}
