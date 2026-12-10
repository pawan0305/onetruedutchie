use std::path::PathBuf;
use std::process::Stdio;

use anyhow::{anyhow, Context, Result};
use bytes::{Bytes, BytesMut};
use tauri::path::BaseDirectory;
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const READ_CHUNK: usize = 4096;

/// Spawn the Swift `audio-capture` sidecar.
/// - `stereo == true` → 16 kHz 2-channel interleaved Int16 LE PCM ([mic, sys, ...], 4 bytes/frame)
/// - `stereo == false` → 16 kHz mono Int16 LE PCM (mixed mic + sys, 2 bytes/frame)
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

    // Tight bounded channel (~1.2s max) so capture never builds large stale audio lag.
    let (tx, rx) = mpsc::channel::<Bytes>(32);

    // Pipe stderr -> tracing & main-only throttled audio:level events.
    {
        let meta_cancel = cancel.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr).lines();
            let mut level_state = LevelThrottle::default();
            loop {
                tokio::select! {
                    _ = meta_cancel.cancelled() => break,
                    line = reader.next_line() => match line {
                        Ok(Some(line)) => {
                            if let Some(rest) = line.strip_prefix("META:level ") {
                                level_state.maybe_emit(&app_for_meta, rest);
                            } else if let Some(rest) = line.strip_prefix("ERR ") {
                                tracing::warn!(target: "audio_sidecar", "{}", rest);
                            } else if let Some(rest) = line.strip_prefix("LOG ") {
                                tracing::info!(target: "audio_sidecar", "{}", rest);
                            } else {
                                tracing::info!(target: "audio_sidecar", "{}", line);
                            }
                        }
                        Ok(None) | Err(_) => break,
                    }
                }
            }
            // Reset VU meter to zero when sidecar stops.
            let _ = app_for_meta.emit_to("main", "audio:level", serde_json::json!({ "mic": 0.0, "sys": 0.0 }));
        });
    }

    // Pipe stdout (raw PCM) -> mpsc channel, enforcing exact sample/frame alignment
    // (4 bytes/frame stereo, 2 bytes/frame mono) so partial OS pipe reads can never
    // split an Int16 sample or swap mic/sys channels.
    {
        let cancel = cancel.clone();
        let frame_align = if stereo { 4usize } else { 2usize };
        tokio::spawn(async move {
            let mut buf = vec![0u8; READ_CHUNK];
            let mut carry = BytesMut::with_capacity(READ_CHUNK + frame_align);
            let mut stdout = stdout;
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => break,
                    res = stdout.read(&mut buf) => match res {
                        Ok(0) => break,
                        Ok(n) => {
                            carry.extend_from_slice(&buf[..n]);
                            let aligned_len = (carry.len() / frame_align) * frame_align;
                            if aligned_len > 0 {
                                let chunk = carry.split_to(aligned_len).freeze();
                                if tx.send(chunk).await.is_err() {
                                    break;
                                }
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
        tokio::time::sleep(std::time::Duration::from_millis(200)).await;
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
        let mut level_state = LevelThrottle::default();
        while let Ok(Some(line)) = reader.next_line().await {
            if let Some(rest) = line.strip_prefix("META:level ") {
                level_state.maybe_emit(&app_for_meta, rest);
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
    let _ = app.emit_to("main", "audio:level", serde_json::json!({ "mic": 0.0, "sys": 0.0 }));

    match read_res {
        Ok(Ok(_)) if !pcm.is_empty() => Ok(pcm),
        Ok(Ok(_)) => Err(anyhow!(
            "Microphone produced no audio. Check macOS Microphone permission."
        )),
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

#[derive(Default)]
struct LevelThrottle {
    last_mic: f32,
    last_sys: f32,
    sent_zero: bool,
}

impl LevelThrottle {
    fn maybe_emit(&mut self, app: &AppHandle, rest: &str) {
        let mut mic: f32 = 0.0;
        let mut sys: f32 = 0.0;
        for kv in rest.split_whitespace() {
            if let Some(v) = kv.strip_prefix("mic=") {
                mic = v.parse().unwrap_or(0.0);
            } else if let Some(v) = kv.strip_prefix("sys=") {
                sys = v.parse().unwrap_or(0.0);
            }
        }
        let is_silent = mic < 0.002 && sys < 0.002;
        if is_silent {
            if self.sent_zero {
                return;
            }
            self.last_mic = 0.0;
            self.last_sys = 0.0;
            self.sent_zero = true;
            let _ = app.emit_to("main", "audio:level", serde_json::json!({ "mic": 0.0, "sys": 0.0 }));
            return;
        }
        if (mic - self.last_mic).abs() < 0.004 && (sys - self.last_sys).abs() < 0.004 && !self.sent_zero {
            return;
        }
        self.last_mic = mic;
        self.last_sys = sys;
        self.sent_zero = false;
        let _ = app.emit_to("main", "audio:level", serde_json::json!({ "mic": mic, "sys": sys }));
    }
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
