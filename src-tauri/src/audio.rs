use std::path::PathBuf;
use std::process::Stdio;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use anyhow::{anyhow, Context, Result};
use bytes::{Bytes, BytesMut};
use serde::{Deserialize, Serialize};
use tauri::path::BaseDirectory;
use tauri::{AppHandle, Emitter, Manager};
use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};
use tokio::process::Command;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;

const READ_CHUNK: usize = 4096;

#[derive(Debug, Clone)]
pub struct CaptureOptions {
    pub session_id: String,
    pub include_mic: bool,
    pub stereo: bool,
    pub audio_only: bool,
    pub visual_ocr_enabled: bool,
    pub ocr_allowlist: Vec<String>,
    pub archive_path: Option<PathBuf>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum SidecarMeta {
    Level {
        mic: f32,
        sys: f32,
    },
    Slide {
        offset_ms: i64,
        app_bundle: String,
        window_title: String,
        text: String,
        terms: Vec<String>,
        thumb_path: String,
        hash: String,
    },
    VisualState {
        capturing: bool,
        reason: String,
    },
    AudioClock {
        mode: String,
        offset_ms: i64,
    },
    ArchiveDone {
        path: String,
        duration_ms: i64,
        size_bytes: u64,
        channels: u16,
    },
    Log(String),
    Err(String),
}

#[derive(Clone)]
pub struct SidecarControl {
    tx: mpsc::Sender<String>,
}

impl SidecarControl {
    pub async fn send_json(&self, v: serde_json::Value) -> Result<()> {
        let mut line = serde_json::to_string(&v).context("serialize sidecar control")?;
        line.push('\n');
        self.tx
            .send(line)
            .await
            .map_err(|_| anyhow!("sidecar control channel closed"))
    }
}

pub struct DictationTap {
    active: AtomicBool,
    tx: parking_lot::Mutex<Option<mpsc::UnboundedSender<Bytes>>>,
}

impl DictationTap {
    pub fn new() -> Arc<Self> {
        Arc::new(Self {
            active: AtomicBool::new(false),
            tx: parking_lot::Mutex::new(None),
        })
    }

    pub fn is_active(&self) -> bool {
        self.active.load(Ordering::Acquire)
    }

    pub fn begin(&self) -> mpsc::UnboundedReceiver<Bytes> {
        let (tx, rx) = mpsc::unbounded_channel();
        *self.tx.lock() = Some(tx);
        self.active.store(true, Ordering::Release);
        rx
    }

    pub fn end(&self) {
        self.active.store(false, Ordering::Release);
        *self.tx.lock() = None;
    }

    pub fn send_mono_pcm(&self, pcm: Bytes) {
        if let Some(tx) = self.tx.lock().as_ref() {
            let _ = tx.send(pcm);
        }
    }
}

pub struct MicStreamHandle {
    pub pcm_rx: mpsc::Receiver<Bytes>,
    pub level_rx: mpsc::Receiver<f32>,
    pub control: SidecarControl,
}

pub struct CaptureHandle {
    pub pcm_rx: mpsc::Receiver<Bytes>,
    pub meta_rx: mpsc::Receiver<SidecarMeta>,
    pub control: SidecarControl,
}

/// Backward-compatible v1 wrapper returning only the PCM receiver.
#[allow(dead_code)]
pub async fn start_capture(
    app: &AppHandle,
    cancel: CancellationToken,
    include_mic: bool,
    stereo: bool,
    mic_muted: Arc<AtomicBool>,
) -> Result<mpsc::Receiver<Bytes>> {
    let handle = start_capture_v2(
        app,
        cancel,
        CaptureOptions {
            session_id: String::new(),
            include_mic,
            stereo,
            audio_only: true,
            visual_ocr_enabled: false,
            ocr_allowlist: Vec::new(),
            archive_path: None,
        },
        mic_muted,
        DictationTap::new(),
    )
    .await?;
    Ok(handle.pcm_rx)
}

/// Spawn the signed Swift `audio-capture` sidecar with full v2.2 support:
/// - Shared-clock macOS 15+ `SCStream.captureMicrophone` (auto-fallback to `AVAudioEngine`)
/// - Optional local dual-track `.m4a` AAC archive (`--archive`)
/// - Optional allowlisted, diff-gated Vision OCR slide capture (`--ocr`)
/// - Bidirectional NDJSON stdin control (`set_visual_ocr`, `set_audio_only`, `set_paused`, `set_mic_muted`, `stop`)
/// - Mid-meeting raw pre-mute `ch0` dictation tap (`dictation_tap`) suppressing meeting `ch0` while active
pub async fn start_capture_v2(
    app: &AppHandle,
    cancel: CancellationToken,
    opts: CaptureOptions,
    mic_muted: Arc<AtomicBool>,
    dictation_tap: Arc<DictationTap>,
) -> Result<CaptureHandle> {
    let app_for_meta = app.clone();
    let bin = resolve_sidecar(app)?;
    let sidecar_stereo = opts.stereo || opts.include_mic;

    let derived_slides_dir: Option<PathBuf> = if opts.visual_ocr_enabled && !opts.audio_only {
        if let Some(ap) = &opts.archive_path {
            ap.parent().map(|p| p.join("slides"))
        } else if !opts.session_id.trim().is_empty() {
            app.path()
                .app_data_dir()
                .ok()
                .map(|d| d.join("media").join(opts.session_id.trim()).join("slides"))
        } else {
            None
        }
    } else {
        None
    };
    if let Some(ref sdir) = derived_slides_dir {
        let _ = std::fs::create_dir_all(sdir);
        let _ = crate::macos_window::exclude_from_backup(sdir);
    }

    tracing::info!(
        ?bin,
        stereo = opts.stereo,
        sidecar_stereo,
        include_mic = opts.include_mic,
        audio_only = opts.audio_only,
        visual_ocr = opts.visual_ocr_enabled && !opts.audio_only,
        has_archive = opts.archive_path.is_some(),
        mic_muted = mic_muted.load(Ordering::Relaxed),
        "spawning audio sidecar v2"
    );

    let mut cmd = Command::new(&bin);
    if !opts.include_mic {
        cmd.arg("--no-mic");
    } else {
        cmd.arg("--sck-mic");
    }
    if sidecar_stereo {
        cmd.arg("--stereo");
    }
    if opts.audio_only {
        cmd.arg("--audio-only");
    }
    if opts.visual_ocr_enabled && !opts.audio_only {
        cmd.arg("--ocr");
        if !opts.ocr_allowlist.is_empty() {
            cmd.arg("--ocr-allowlist")
                .arg(opts.ocr_allowlist.join(","));
        }
    }
    if let Some(ref ap) = opts.archive_path {
        cmd.arg("--archive").arg(ap);
    }
    if let Some(ref sdir) = derived_slides_dir {
        cmd.arg("--slides-dir").arg(sdir);
    }
    if !opts.session_id.trim().is_empty() {
        cmd.arg("--session-id").arg(opts.session_id.trim());
    }
    cmd.arg("--ctrl-stdin");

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

    let (pcm_tx, pcm_rx) = mpsc::channel::<Bytes>(32);
    let (meta_tx, meta_rx) = mpsc::channel::<SidecarMeta>(64);
    let (ctrl_tx, mut ctrl_rx) = mpsc::channel::<String>(64);

    // Sync initial mic-muted state to the sidecar archive encoder immediately.
    if mic_muted.load(Ordering::Relaxed) {
        let _ = ctrl_tx.try_send("{\"cmd\":\"set_mic_muted\",\"muted\":true}\n".to_string());
    }

    // Stdin NDJSON writer + graceful stop drain (gives AVAssetWriter up to 2.2s to finalize `moov`).
    let has_archive = opts.archive_path.is_some();
    let cancel_for_ctrl = cancel.clone();
    tokio::spawn(async move {
        let Some(mut stdin) = stdin else {
            cancel_for_ctrl.cancelled().await;
            let _ = child.start_kill();
            let _ = child.wait().await;
            return;
        };
        loop {
            tokio::select! {
                _ = cancel_for_ctrl.cancelled() => {
                    let _ = stdin.write_all(b"{\"cmd\":\"stop\"}\n").await;
                    let _ = stdin.flush().await;
                    drop(stdin);
                    break;
                }
                msg = ctrl_rx.recv() => match msg {
                    Some(line) => {
                        if stdin.write_all(line.as_bytes()).await.is_err() {
                            break;
                        }
                        let _ = stdin.flush().await;
                    }
                    None => {
                        drop(stdin);
                        break;
                    }
                }
            }
        }
        let grace = if has_archive {
            std::time::Duration::from_millis(2400)
        } else {
            std::time::Duration::from_millis(450)
        };
        if tokio::time::timeout(grace, child.wait()).await.is_err() {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(std::time::Duration::from_millis(500), child.wait()).await;
        }
    });

    // Stderr parser -> tracing + throttled main VU levels + typed SidecarMeta channel.
    // Do NOT exit on cancel before stderr drains META:archive_done — exit naturally on EOF!
    {
        let meta_mic_muted = Arc::clone(&mic_muted);
        let meta_tx_loop = meta_tx.clone();
        tokio::spawn(async move {
            let mut reader = BufReader::new(stderr).lines();
            let mut level_state = LevelThrottle::default();
            while let Ok(Some(line)) = reader.next_line().await {
                if let Some(rest) = line.strip_prefix("META:level ") {
                    let (mic, sys) = parse_levels(rest, meta_mic_muted.load(Ordering::Relaxed));
                    level_state.maybe_emit_vals(&app_for_meta, mic, sys);
                    let _ = meta_tx_loop.try_send(SidecarMeta::Level { mic, sys });
                } else if let Some(rest) = line.strip_prefix("META:slide ") {
                    if let Ok(v) = serde_json::from_str::<SlideWire>(rest) {
                        let _ = meta_tx_loop.try_send(SidecarMeta::Slide {
                            offset_ms: v.offset_ms,
                            app_bundle: v.app_bundle,
                            window_title: v.window_title,
                            text: v.text,
                            terms: v.terms,
                            thumb_path: v.thumb_path,
                            hash: v.hash,
                        });
                    } else {
                        tracing::warn!(target: "audio_sidecar", "malformed META:slide");
                    }
                } else if let Some(rest) = line.strip_prefix("META:visual_state ") {
                    if let Ok(v) = serde_json::from_str::<VisualStateWire>(rest) {
                        let _ = meta_tx_loop.try_send(SidecarMeta::VisualState {
                            capturing: v.capturing,
                            reason: v.reason,
                        });
                    }
                } else if let Some(rest) = line.strip_prefix("META:audio_clock ") {
                    if let Ok(v) = serde_json::from_str::<AudioClockWire>(rest) {
                        let _ = meta_tx_loop.try_send(SidecarMeta::AudioClock {
                            mode: v.mode,
                            offset_ms: v.offset_ms,
                        });
                    }
                } else if let Some(rest) = line.strip_prefix("META:archive_done ") {
                    if let Ok(v) = serde_json::from_str::<ArchiveDoneWire>(rest) {
                        // Use send (not try_send) so final archive metadata is never dropped!
                        let _ = meta_tx_loop
                            .send(SidecarMeta::ArchiveDone {
                                path: v.path,
                                duration_ms: v.duration_ms,
                                size_bytes: v.size_bytes,
                                channels: v.channels,
                            })
                            .await;
                    }
                } else if let Some(rest) = line.strip_prefix("ERR ") {
                    tracing::warn!(target: "audio_sidecar", "{}", rest);
                    let _ = meta_tx_loop.try_send(SidecarMeta::Err(rest.to_string()));
                } else if let Some(rest) = line.strip_prefix("LOG ") {
                    tracing::info!(target: "audio_sidecar", "{}", rest);
                    let _ = meta_tx_loop.try_send(SidecarMeta::Log(rest.to_string()));
                } else {
                    tracing::info!(target: "audio_sidecar", "{}", line);
                }
            }
            let _ = app_for_meta.emit_to(
                "main",
                "audio:level",
                serde_json::json!({ "mic": 0.0, "sys": 0.0 }),
            );
        });
    }

    // Stdout PCM pipe -> exact frame-aligned mpsc channel.
    {
        let cancel = cancel.clone();
        let pcm_mic_muted = Arc::clone(&mic_muted);
        let stereo_out = opts.stereo;
        let frame_align = if sidecar_stereo { 4usize } else { 2usize };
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
                                let mut raw = carry.split_to(aligned_len);
                                let dictating = dictation_tap.is_active();
                                if dictating {
                                    // Tap raw PRE-MUTE ch0 (mic) so Flow works even if meeting mic is muted.
                                    let mono_mic = if sidecar_stereo {
                                        extract_stereo_mic_mono(&raw)
                                    } else {
                                        Bytes::copy_from_slice(&raw)
                                    };
                                    dictation_tap.send_mono_pcm(mono_mic);
                                }
                                // Suppress ch0 going to meeting WS while dictating (restores prior mute state on end).
                                let muted = pcm_mic_muted.load(Ordering::Relaxed) || dictating;
                                let chunk = if stereo_out {
                                    if muted {
                                        mute_stereo_mic_in_place(&mut raw);
                                    }
                                    raw.freeze()
                                } else if sidecar_stereo {
                                    downmix_stereo_to_mono(&raw, muted)
                                } else {
                                    raw.freeze()
                                };
                                if pcm_tx.send(chunk).await.is_err() {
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

    Ok(CaptureHandle {
        pcm_rx,
        meta_rx,
        control: SidecarControl { tx: ctrl_tx },
    })
}

#[derive(Deserialize)]
struct SlideWire {
    offset_ms: i64,
    #[serde(default)]
    app_bundle: String,
    #[serde(default)]
    window_title: String,
    #[serde(default)]
    text: String,
    #[serde(default)]
    terms: Vec<String>,
    #[serde(default)]
    thumb_path: String,
    #[serde(default)]
    hash: String,
}

#[derive(Deserialize)]
struct VisualStateWire {
    capturing: bool,
    #[serde(default)]
    reason: String,
}

#[derive(Deserialize)]
struct AudioClockWire {
    #[serde(default)]
    mode: String,
    #[serde(default)]
    offset_ms: i64,
}

#[derive(Deserialize)]
struct ArchiveDoneWire {
    path: String,
    #[serde(default)]
    duration_ms: i64,
    #[serde(default)]
    size_bytes: u64,
    #[serde(default)]
    channels: u16,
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
                let (mic, sys) = parse_levels(rest, false);
                level_state.maybe_emit_vals(&app_for_meta, mic, sys);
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
    let _ = app.emit_to(
        "main",
        "audio:level",
        serde_json::json!({ "mic": 0.0, "sys": 0.0 }),
    );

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

/// Spawn lightweight mic-only streaming capture (`AVAudioEngine` only — zero `ScreenCaptureKit`,
/// zero purple screen-recording dot!) for idle system-wide dictation ("Dutchie Flow").
pub async fn start_mic_only_stream(
    app: &AppHandle,
    cancel: CancellationToken,
) -> Result<MicStreamHandle> {
    let bin = resolve_sidecar(app)?;
    tracing::info!(?bin, "spawning mic-only dictation stream");

    let mut cmd = Command::new(&bin);
    cmd.arg("--mic-only-stream")
        .arg("--ctrl-stdin")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .kill_on_drop(true);

    let mut child = cmd.spawn().with_context(|| format!("spawn {:?}", bin))?;
    let stdout = child
        .stdout
        .take()
        .ok_or_else(|| anyhow!("no stdout from dictation sidecar"))?;
    let stderr = child
        .stderr
        .take()
        .ok_or_else(|| anyhow!("no stderr from dictation sidecar"))?;
    let stdin = child.stdin.take();

    let (pcm_tx, pcm_rx) = mpsc::channel::<Bytes>(64);
    let (level_tx, level_rx) = mpsc::channel::<f32>(16);
    let (ctrl_tx, mut ctrl_rx) = mpsc::channel::<String>(16);

    let cancel_for_ctrl = cancel.clone();
    tokio::spawn(async move {
        let Some(mut stdin) = stdin else {
            cancel_for_ctrl.cancelled().await;
            let _ = child.start_kill();
            let _ = child.wait().await;
            return;
        };
        loop {
            tokio::select! {
                _ = cancel_for_ctrl.cancelled() => {
                    let _ = stdin.write_all(b"{\"cmd\":\"stop\"}\n").await;
                    let _ = stdin.flush().await;
                    drop(stdin);
                    break;
                }
                msg = ctrl_rx.recv() => match msg {
                    Some(line) => {
                        if stdin.write_all(line.as_bytes()).await.is_err() {
                            break;
                        }
                        let _ = stdin.flush().await;
                    }
                    None => {
                        drop(stdin);
                        break;
                    }
                }
            }
        }
        if tokio::time::timeout(std::time::Duration::from_millis(450), child.wait())
            .await
            .is_err()
        {
            let _ = child.start_kill();
            let _ = tokio::time::timeout(std::time::Duration::from_millis(300), child.wait()).await;
        }
    });

    tokio::spawn(async move {
        let mut reader = BufReader::new(stderr).lines();
        while let Ok(Some(line)) = reader.next_line().await {
            if let Some(rest) = line.strip_prefix("META:level ") {
                let (mic, _sys) = parse_levels(rest, false);
                let _ = level_tx.try_send(mic);
            } else if let Some(rest) = line.strip_prefix("ERR ") {
                tracing::warn!(target: "dictation_sidecar", "{}", rest);
            } else if let Some(rest) = line.strip_prefix("LOG ") {
                tracing::info!(target: "dictation_sidecar", "{}", rest);
            }
        }
    });

    let cancel_for_pcm = cancel.clone();
    tokio::spawn(async move {
        let mut buf = vec![0u8; READ_CHUNK];
        let mut carry = BytesMut::with_capacity(READ_CHUNK + 2);
        let mut stdout = stdout;
        loop {
            tokio::select! {
                _ = cancel_for_pcm.cancelled() => break,
                res = stdout.read(&mut buf) => match res {
                    Ok(0) => break,
                    Ok(n) => {
                        carry.extend_from_slice(&buf[..n]);
                        let aligned_len = (carry.len() / 2) * 2;
                        if aligned_len > 0 {
                            let chunk = carry.split_to(aligned_len).freeze();
                            if pcm_tx.send(chunk).await.is_err() {
                                break;
                            }
                        }
                    }
                    Err(err) => {
                        tracing::warn!(?err, "dictation stdout read error");
                        break;
                    }
                }
            }
        }
    });

    Ok(MicStreamHandle {
        pcm_rx,
        level_rx,
        control: SidecarControl { tx: ctrl_tx },
    })
}

/// Extract channel 0 (microphone) from 4-byte interleaved stereo Int16 LE frames `[mic, sys]`
/// as contiguous 2-byte mono Int16 LE samples.
pub(crate) fn extract_stereo_mic_mono(stereo: &[u8]) -> Bytes {
    let frames = stereo.len() / 4;
    let mut out = BytesMut::with_capacity(frames * 2);
    for frame in stereo.chunks_exact(4) {
        out.extend_from_slice(&frame[0..2]);
    }
    out.freeze()
}

/// Zero out channel 0 (microphone) in-place across 4-byte stereo Int16 LE frames `[mic, sys]`.
pub(crate) fn mute_stereo_mic_in_place(buf: &mut [u8]) {
    for frame in buf.chunks_exact_mut(4) {
        frame[0] = 0;
        frame[1] = 0;
    }
}

/// Downmix 4-byte stereo Int16 LE frames `[mic, sys]` into 2-byte mono Int16 LE frames.
pub(crate) fn downmix_stereo_to_mono(stereo: &[u8], mute_mic: bool) -> Bytes {
    let frames = stereo.len() / 4;
    let mut out = BytesMut::with_capacity(frames * 2);
    if mute_mic {
        for frame in stereo.chunks_exact(4) {
            out.extend_from_slice(&frame[2..4]);
        }
    } else {
        for frame in stereo.chunks_exact(4) {
            let mic = i16::from_le_bytes([frame[0], frame[1]]) as i32;
            let sys = i16::from_le_bytes([frame[2], frame[3]]) as i32;
            let mixed = (mic + sys).clamp(i16::MIN as i32, i16::MAX as i32) as i16;
            out.extend_from_slice(&mixed.to_le_bytes());
        }
    }
    out.freeze()
}

fn parse_levels(rest: &str, mic_muted: bool) -> (f32, f32) {
    let mut mic: f32 = 0.0;
    let mut sys: f32 = 0.0;
    for kv in rest.split_whitespace() {
        if let Some(v) = kv.strip_prefix("mic=") {
            mic = v.parse().unwrap_or(0.0);
        } else if let Some(v) = kv.strip_prefix("sys=") {
            sys = v.parse().unwrap_or(0.0);
        }
    }
    if mic_muted {
        mic = 0.0;
    }
    (mic, sys)
}

#[derive(Default)]
struct LevelThrottle {
    last_mic: f32,
    last_sys: f32,
    sent_zero: bool,
}

impl LevelThrottle {
    fn maybe_emit_vals(&mut self, app: &AppHandle, mic: f32, sys: f32) {
        let is_silent = mic < 0.002 && sys < 0.002;
        if is_silent {
            if self.sent_zero {
                return;
            }
            self.last_mic = 0.0;
            self.last_sys = 0.0;
            self.sent_zero = true;
            let _ = app.emit_to(
                "main",
                "audio:level",
                serde_json::json!({ "mic": 0.0, "sys": 0.0 }),
            );
            return;
        }
        if (mic - self.last_mic).abs() < 0.004
            && (sys - self.last_sys).abs() < 0.004
            && !self.sent_zero
        {
            return;
        }
        self.last_mic = mic;
        self.last_sys = sys;
        self.sent_zero = false;
        let _ = app.emit_to(
            "main",
            "audio:level",
            serde_json::json!({ "mic": mic, "sys": sys }),
        );
    }
}

fn bundled_sidecar_name() -> Result<String> {
    let triple = if cfg!(target_arch = "aarch64") {
        "aarch64-apple-darwin"
    } else if cfg!(target_arch = "x86_64") {
        "x86_64-apple-darwin"
    } else {
        return Err(anyhow!("unsupported architecture for audio sidecar"));
    };
    Ok(format!("audio-capture-{triple}"))
}

pub(crate) fn resolve_sidecar_best_effort() -> Result<PathBuf> {
    let bundled_name = bundled_sidecar_name()?;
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
    let dev = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("binaries")
        .join(&bundled_name);
    if dev.exists() {
        return Ok(dev);
    }
    Err(anyhow!(
        "audio sidecar not found. Expected `{}` next to the app binary or under `src-tauri/binaries/`.",
        bundled_name
    ))
}

fn resolve_sidecar(app: &AppHandle) -> Result<PathBuf> {
    if let Ok(p) = resolve_sidecar_best_effort() {
        return Ok(p);
    }
    let bundled_name = bundled_sidecar_name()?;
    if let Ok(p) = app.path().resolve(&bundled_name, BaseDirectory::Resource) {
        if p.exists() {
            return Ok(p);
        }
    }
    Err(anyhow!(
        "audio sidecar not found. Expected `{}` next to the app binary or under `src-tauri/binaries/`. Run `npm run build:swift`.",
        bundled_name
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn pack_stereo(pairs: &[(i16, i16)]) -> Vec<u8> {
        let mut out = Vec::with_capacity(pairs.len() * 4);
        for &(m, s) in pairs {
            out.extend_from_slice(&m.to_le_bytes());
            out.extend_from_slice(&s.to_le_bytes());
        }
        out
    }

    fn unpack_stereo(bytes: &[u8]) -> Vec<(i16, i16)> {
        bytes
            .chunks_exact(4)
            .map(|c| {
                (
                    i16::from_le_bytes([c[0], c[1]]),
                    i16::from_le_bytes([c[2], c[3]]),
                )
            })
            .collect()
    }

    fn unpack_mono(bytes: &[u8]) -> Vec<i16> {
        bytes
            .chunks_exact(2)
            .map(|c| i16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    #[test]
    fn mute_stereo_zeroes_only_mic_channel() {
        let mut raw = pack_stereo(&[
            (1234, -5678),
            (i16::MAX, i16::MIN),
            (-42, 0),
            (0, 9999),
        ]);
        mute_stereo_mic_in_place(&mut raw);
        assert_eq!(
            unpack_stereo(&raw),
            vec![(0, -5678), (0, i16::MIN), (0, 0), (0, 9999)]
        );
    }

    #[test]
    fn downmix_stereo_respects_mic_mute_and_clamping() {
        let raw = pack_stereo(&[
            (1000, 2000),
            (25000, 20000),
            (-25000, -20000),
            (-500, 1200),
        ]);

        let unmuted = downmix_stereo_to_mono(&raw, false);
        assert_eq!(
            unpack_mono(&unmuted),
            vec![3000, i16::MAX, i16::MIN, 700]
        );

        let muted = downmix_stereo_to_mono(&raw, true);
        assert_eq!(unpack_mono(&muted), vec![2000, 20000, -20000, 1200]);
    }

    #[test]
    fn dictation_tap_extracts_ch0_and_suppresses_meeting_mic() {
        let tap = DictationTap::new();
        assert!(!tap.is_active());
        let mut rx = tap.begin();
        assert!(tap.is_active());

        let mut raw = pack_stereo(&[(111, 222), (-333, 444), (555, -666)]);
        tap.send_mono_pcm(extract_stereo_mic_mono(&raw));
        mute_stereo_mic_in_place(&mut raw);

        let got = rx.try_recv().unwrap();
        assert_eq!(unpack_mono(&got), vec![111, -333, 555]);
        assert_eq!(unpack_stereo(&raw), vec![(0, 222), (0, 444), (0, -666)]);

        tap.end();
        assert!(!tap.is_active());
    }
}
