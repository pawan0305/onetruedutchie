//! Client for the self-hosted private GPU server (WebSocket STT + Speaker Fingerprinting + REST).

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};
use std::time::{Duration, Instant};

use anyhow::{anyhow, Context, Result};
use bytes::Bytes;
use futures_util::{SinkExt, StreamExt};
use serde::{Deserialize, Serialize};
use serde_json::json;
use tokio::sync::mpsc;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::protocol::Message;
use tokio_util::sync::CancellationToken;

use crate::deepgram::DgStatus;
use crate::state::LiveSessionControl;

#[derive(Clone)]
pub struct PrivateServerConfig {
    pub base_url: String,
    pub token: String,
    pub session_id: String,
    pub channels: u16,
    pub sample_rate: u32,
    pub audio_mode: String,
    pub source_language: String,
    pub target_language: String,
    pub translate: bool,
    pub keywords: Vec<String>,
    /// Allowed ISO-639-1 language codes for auto-LID (empty = unrestricted).
    pub allowed_languages: Vec<String>,
    /// Optional curated STT preset ID (e.g. "parakeet-v3" | "whisper-turbo" | "whisper-large-v3").
    pub stt_model: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SttModelInfo {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub tier: String,
    #[serde(default)]
    pub backend: String,
    #[serde(default)]
    pub model_name: String,
    #[serde(default)]
    pub vram_mib_est: u32,
    #[serde(default)]
    pub latency_est: String,
    #[serde(default)]
    pub languages: String,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub supports_keywords: bool,
    #[serde(default)]
    pub cached: bool,
    #[serde(default)]
    pub recommended: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SttModelsResponse {
    #[serde(default)]
    pub active_preset: String,
    #[serde(default)]
    pub stt_loaded: bool,
    #[serde(default)]
    pub models: Vec<SttModelInfo>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SttModelSwitchResponse {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub preset: String,
    #[serde(default)]
    pub model: String,
    #[serde(default)]
    pub gpu_state: String,
    #[serde(default)]
    pub reloaded: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuInfo {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub vram_used_mib: u32,
    #[serde(default)]
    pub vram_total_mib: u32,
    #[serde(default)]
    pub utilization_pct: u32,
    #[serde(default)]
    pub temp_c: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerHealth {
    pub ok: bool,
    #[serde(default)]
    pub version: String,
    #[serde(default)]
    pub gpu_state: String,
    #[serde(default)]
    pub stt_loaded: bool,
    #[serde(default)]
    pub stt_loading: bool,
    #[serde(default)]
    pub llm_loaded: bool,
    #[serde(default)]
    pub idle_unload_s: u32,
    #[serde(default)]
    pub stt_preset: String,
    #[serde(default)]
    pub stt_model: String,
    #[serde(default)]
    pub stt_device: String,
    #[serde(default)]
    pub available_stt_models: Vec<SttModelInfo>,
    #[serde(default)]
    pub speaker_model: String,
    #[serde(default)]
    pub llm_ok: bool,
    #[serde(default)]
    pub llm_model: String,
    #[serde(default)]
    pub gpu: Option<GpuInfo>,
    #[serde(default)]
    pub speakers_count: u32,
    #[serde(default)]
    pub active_sessions: u32,
    #[serde(default)]
    pub latency_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SpeakerProfile {
    pub id: String,
    pub name: String,
    pub color: String,
    #[serde(default)]
    pub is_self: bool,
    #[serde(default)]
    pub sample_count: u32,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub last_seen_at: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AssignSpeakerPayload {
    pub session_id: Option<String>,
    pub segment_ids: Vec<String>,
    pub cluster_id: Option<String>,
    pub target_profile_id: Option<String>,
    pub new_name: Option<String>,
    pub is_self: Option<bool>,
    pub color: Option<String>,
    pub remember: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AssignSpeakerResponse {
    pub speaker: AssignedSpeakerDescriptor,
    #[serde(default)]
    pub learned_samples: u32,
    #[serde(default)]
    pub cluster_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AssignedSpeakerDescriptor {
    pub id: Option<String>,
    pub name: String,
    pub color: String,
    #[serde(default)]
    pub is_self: bool,
    #[serde(default)]
    pub sample_count: u32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReidentifySegmentUpdate {
    pub speaker: String,
    #[serde(default)]
    pub speaker_profile_id: Option<String>,
    #[serde(default)]
    pub speaker_cluster_id: Option<String>,
    #[serde(default)]
    pub speaker_color: Option<String>,
    #[serde(default)]
    pub speaker_confidence: Option<f32>,
    #[serde(default)]
    pub is_self: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReidentifyResponse {
    #[serde(default)]
    pub ok: bool,
    #[serde(default)]
    pub session_id: String,
    #[serde(default)]
    pub matched_segments: usize,
    #[serde(default)]
    pub updates: HashMap<String, ReidentifySegmentUpdate>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EnrollFromSessionResponse {
    pub speaker: SpeakerProfile,
    #[serde(default)]
    pub learned_samples: u32,
}

#[derive(Debug, Clone)]
pub enum ServerEvent {
    Ready {
        stt_preset: String,
        stt_model: String,
        stt_loaded: bool,
        llm_model: String,
        gpu: String,
        known_speakers: u32,
    },
    SttStatus {
        state: String,
        stt_preset: Option<String>,
        stt_model: Option<String>,
        detail: Option<String>,
    },
    Interim {
        segment_id: String,
        channel: String,
        text: String,
        stable_text: String,
        language: Option<String>,
        speaker: Option<String>,
        speaker_color: Option<String>,
        is_self: bool,
        stt_ms: Option<u64>,
    },
    Final {
        segment_id: String,
        channel: String,
        started_at: String,
        text: String,
        language: Option<String>,
        speaker: Option<String>,
        speaker_profile_id: Option<String>,
        speaker_cluster_id: Option<String>,
        speaker_color: Option<String>,
        speaker_confidence: Option<f32>,
        is_self: bool,
        needs_translation: bool,
        stt_ms: Option<u64>,
    },
    Translated {
        segment_id: String,
        translation: Option<String>,
        error: Option<String>,
    },
    SpeakerUpdated {
        speaker_cluster_id: String,
        speaker_profile_id: Option<String>,
        speaker: String,
        speaker_color: String,
        speaker_confidence: Option<f32>,
        is_self: bool,
        segment_ids: Vec<String>,
    },
    Retract {
        segment_id: String,
    },
    Status(DgStatus),
    Error(String),
    Closed,
}

#[derive(Debug, Deserialize)]
struct RawServerMsg {
    #[serde(default, rename = "type")]
    typ: String,
    #[serde(default)]
    segment_id: Option<String>,
    #[serde(default)]
    channel: Option<String>,
    #[serde(default)]
    started_at: Option<String>,
    #[serde(default)]
    text: Option<String>,
    #[serde(default)]
    stable_text: Option<String>,
    #[serde(default)]
    language: Option<String>,
    #[serde(default)]
    speaker: Option<String>,
    #[serde(default)]
    speaker_profile_id: Option<String>,
    #[serde(default)]
    speaker_cluster_id: Option<String>,
    #[serde(default)]
    speaker_color: Option<String>,
    #[serde(default)]
    speaker_confidence: Option<f32>,
    #[serde(default)]
    is_self: bool,
    #[serde(default)]
    needs_translation: bool,
    #[serde(default)]
    translation: Option<String>,
    #[serde(default)]
    error: Option<String>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    state: Option<String>,
    #[serde(default)]
    detail: Option<String>,
    #[serde(default)]
    stt_preset: Option<String>,
    #[serde(default)]
    stt_model: Option<String>,
    #[serde(default)]
    stt_loaded: bool,
    #[serde(default)]
    stt_ms: Option<u64>,
    #[serde(default)]
    inference_ms: Option<u64>,
    #[serde(default)]
    llm_model: Option<String>,
    #[serde(default)]
    gpu: Option<String>,
    #[serde(default)]
    known_speakers: u32,
    #[serde(default)]
    segment_ids: Vec<String>,
}

fn to_ws_url(base_url: &str) -> String {
    let trimmed = base_url.trim().trim_end_matches('/');
    let ws_base = if let Some(rest) = trimmed.strip_prefix("https://") {
        format!("wss://{rest}")
    } else if let Some(rest) = trimmed.strip_prefix("http://") {
        format!("ws://{rest}")
    } else if trimmed.starts_with("wss://") || trimmed.starts_with("ws://") {
        trimmed.to_string()
    } else {
        format!("wss://{trimmed}")
    };
    format!("{ws_base}/v1/transcribe")
}

pub async fn run_ws(
    cfg: PrivateServerConfig,
    mut audio_rx: mpsc::Receiver<Bytes>,
    mut ctrl_rx: mpsc::UnboundedReceiver<LiveSessionControl>,
    out: mpsc::Sender<ServerEvent>,
    cancel: CancellationToken,
) -> Result<()> {
    let url = to_ws_url(&cfg.base_url);
    let mut req = url
        .clone()
        .into_client_request()
        .context("build private ws request")?;
    if !cfg.token.is_empty() {
        req.headers_mut().insert(
            "Authorization",
            HeaderValue::from_str(&format!("Bearer {}", cfg.token)).context("invalid token")?,
        );
    }

    let (ws, _) = tokio::time::timeout(
        Duration::from_secs(10),
        tokio_tungstenite::connect_async(req),
    )
    .await
    .map_err(|_| anyhow!("timed out connecting to private server {url}"))?
    .with_context(|| format!("connecting to private server {url}"))?;

    tracing::info!(%url, "private GPU server connected");
    let (mut sink, mut stream) = ws.split();

    // Send initial config frame immediately.
    let mut init_obj = serde_json::Map::new();
    init_obj.insert("type".into(), json!("config"));
    init_obj.insert("session_id".into(), json!(cfg.session_id));
    init_obj.insert("channels".into(), json!(cfg.channels));
    init_obj.insert("sample_rate".into(), json!(cfg.sample_rate));
    init_obj.insert("audio_mode".into(), json!(cfg.audio_mode));
    init_obj.insert("source_language".into(), json!(cfg.source_language));
    init_obj.insert("target_language".into(), json!(cfg.target_language));
    init_obj.insert("translate".into(), json!(cfg.translate));
    init_obj.insert("keywords".into(), json!(cfg.keywords));
    init_obj.insert("allowed_languages".into(), json!(cfg.allowed_languages));
    if !cfg.stt_model.trim().is_empty() {
        init_obj.insert("stt_model".into(), json!(cfg.stt_model.trim()));
    }
    sink.send(Message::Text(serde_json::Value::Object(init_obj).to_string()))
        .await
        .context("send initial config")?;

    // Emit Connected ONLY after handshake & initial config actually succeed.
    let _ = out.send(ServerEvent::Status(DgStatus::Connected)).await;

    // Per-connection child cancellation token ensures when EITHER sender or receiver exits,
    // the sibling task terminates immediately (zero half-open zombie hangs).
    let conn_cancel = cancel.child_token();
    let started_at = Instant::now();
    let last_rx_ms = Arc::new(AtomicU64::new(0));

    let send_cancel = conn_cancel.clone();
    let send_last_rx = last_rx_ms.clone();
    let mut sender = tokio::spawn(async move {
        let mut ping = tokio::time::interval(Duration::from_secs(15));
        ping.tick().await;
        const WATCHDOG_TIMEOUT_MS: u64 = 35_000;
        loop {
            tokio::select! {
                _ = send_cancel.cancelled() => {
                    let _ = tokio::time::timeout(
                        Duration::from_millis(250),
                        sink.send(Message::Text(r#"{"type":"close"}"#.into())),
                    ).await;
                    break;
                }
                _ = ping.tick() => {
                    let elapsed_ms = started_at.elapsed().as_millis() as u64;
                    let last = send_last_rx.load(Ordering::Acquire);
                    if elapsed_ms.saturating_sub(last) > WATCHDOG_TIMEOUT_MS {
                        tracing::warn!("private server ws pong/rx watchdog expired; reconnecting");
                        break;
                    }
                    if tokio::time::timeout(
                        Duration::from_secs(5),
                        sink.send(Message::Text(r#"{"type":"ping"}"#.into())),
                    ).await.map(|r| r.is_err()).unwrap_or(true) {
                        break;
                    }
                }
                ctrl = ctrl_rx.recv() => match ctrl {
                    Some(LiveSessionControl::UpdateConfig {
                        translate,
                        target_language,
                        source_language,
                        audio_mode,
                        keywords,
                        stt_model,
                        allowed_languages,
                    }) => {
                        let mut obj = serde_json::Map::new();
                        obj.insert("type".into(), json!("update_config"));
                        if let Some(v) = translate { obj.insert("translate".into(), json!(v)); }
                        if let Some(v) = target_language { obj.insert("target_language".into(), json!(v)); }
                        if let Some(v) = source_language { obj.insert("source_language".into(), json!(v)); }
                        if let Some(v) = audio_mode { obj.insert("audio_mode".into(), json!(v)); }
                        if let Some(v) = keywords { obj.insert("keywords".into(), json!(v)); }
                        if let Some(v) = allowed_languages {
                            obj.insert("allowed_languages".into(), json!(v));
                        }
                        if let Some(v) = stt_model {
                            if !v.trim().is_empty() {
                                obj.insert("stt_model".into(), json!(v.trim()));
                            }
                        }
                        if sink.send(Message::Text(serde_json::Value::Object(obj).to_string())).await.is_err() {
                            break;
                        }
                    }
                    Some(LiveSessionControl::Flush) => {
                        if sink.send(Message::Text(r#"{"type":"flush"}"#.into())).await.is_err() {
                            break;
                        }
                    }
                    None => {}
                },
                chunk = audio_rx.recv() => match chunk {
                    Some(bytes) => {
                        if tokio::time::timeout(
                            Duration::from_secs(5),
                            sink.send(Message::Binary(bytes.to_vec())),
                        ).await.map(|r| r.is_err()).unwrap_or(true) {
                            break;
                        }
                    }
                    None => {
                        let _ = sink.send(Message::Text(r#"{"type":"close"}"#.into())).await;
                        break;
                    }
                }
            }
        }
        let _ = tokio::time::timeout(Duration::from_millis(250), sink.close()).await;
    });

    let recv_cancel = conn_cancel.clone();
    let recv_out = out.clone();
    let recv_last_rx = last_rx_ms.clone();
    let mut receiver = tokio::spawn(async move {
        loop {
            tokio::select! {
                _ = recv_cancel.cancelled() => break,
                msg = stream.next() => match msg {
                    Some(Ok(Message::Text(txt))) => {
                        recv_last_rx.store(started_at.elapsed().as_millis() as u64, Ordering::Release);
                        match serde_json::from_str::<RawServerMsg>(&txt) {
                            Ok(m) => {
                                if let Some(evt) = parse_event(m) {
                                    if recv_out.send(evt).await.is_err() { break; }
                                }
                            }
                            Err(err) => {
                                tracing::warn!(?err, "private server parse error");
                            }
                        }
                    }
                    Some(Ok(Message::Close(_))) => break,
                    Some(Ok(_)) => {
                        recv_last_rx.store(started_at.elapsed().as_millis() as u64, Ordering::Release);
                    }
                    Some(Err(err)) => {
                        let _ = recv_out.send(ServerEvent::Error(format!("ws error: {err}"))).await;
                        break;
                    }
                    None => break,
                }
            }
        }
        let _ = recv_out.send(ServerEvent::Closed).await;
    });

    tokio::select! {
        _ = &mut sender => {
            conn_cancel.cancel();
            let _ = tokio::time::timeout(Duration::from_millis(500), receiver).await;
        }
        _ = &mut receiver => {
            conn_cancel.cancel();
            let _ = tokio::time::timeout(Duration::from_millis(500), sender).await;
        }
    }
    Ok(())
}

fn parse_event(m: RawServerMsg) -> Option<ServerEvent> {
    match m.typ.as_str() {
        "ready" => Some(ServerEvent::Ready {
            stt_preset: m.stt_preset.unwrap_or_default(),
            stt_model: m.stt_model.unwrap_or_default(),
            stt_loaded: m.stt_loaded,
            llm_model: m.llm_model.unwrap_or_default(),
            gpu: m.gpu.unwrap_or_default(),
            known_speakers: m.known_speakers,
        }),
        "stt_status" => Some(ServerEvent::SttStatus {
            state: m.state.unwrap_or_else(|| "waking".into()),
            stt_preset: m.stt_preset,
            stt_model: m.stt_model,
            detail: m.detail.or(m.message),
        }),
        "interim" => Some(ServerEvent::Interim {
            segment_id: m.segment_id.unwrap_or_default(),
            channel: m.channel.unwrap_or_else(|| "sys".into()),
            text: m.text.unwrap_or_default(),
            stable_text: m.stable_text.unwrap_or_default(),
            language: m.language,
            speaker: m.speaker,
            speaker_color: m.speaker_color,
            is_self: m.is_self,
            stt_ms: m.stt_ms.or(m.inference_ms),
        }),
        "final" => Some(ServerEvent::Final {
            segment_id: m.segment_id.unwrap_or_default(),
            channel: m.channel.unwrap_or_else(|| "sys".into()),
            started_at: m.started_at.unwrap_or_default(),
            text: m.text.unwrap_or_default(),
            language: m.language,
            speaker: m.speaker,
            speaker_profile_id: m.speaker_profile_id,
            speaker_cluster_id: m.speaker_cluster_id,
            speaker_color: m.speaker_color,
            speaker_confidence: m.speaker_confidence,
            is_self: m.is_self,
            needs_translation: m.needs_translation,
            stt_ms: m.stt_ms.or(m.inference_ms),
        }),
        "translated" => Some(ServerEvent::Translated {
            segment_id: m.segment_id.unwrap_or_default(),
            translation: m.translation,
            error: m.error,
        }),
        "speaker_updated" => Some(ServerEvent::SpeakerUpdated {
            speaker_cluster_id: m.speaker_cluster_id.unwrap_or_default(),
            speaker_profile_id: m.speaker_profile_id,
            speaker: m.speaker.unwrap_or_default(),
            speaker_color: m.speaker_color.unwrap_or_else(|| "#58b8ff".into()),
            speaker_confidence: m.speaker_confidence,
            is_self: m.is_self,
            segment_ids: m.segment_ids,
        }),
        "retract" => Some(ServerEvent::Retract {
            segment_id: m.segment_id.unwrap_or_default(),
        }),
        "error" => Some(ServerEvent::Error(
            m.message.or(m.error).unwrap_or_else(|| "server error".into()),
        )),
        "pong" => None,
        _ => None,
    }
}

// ---------- Shared pooled REST client ----------

fn http_client() -> &'static reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT.get_or_init(|| {
        reqwest::Client::builder()
            .connect_timeout(Duration::from_secs(8))
            .timeout(Duration::from_secs(25))
            .pool_idle_timeout(Duration::from_secs(90))
            .build()
            .expect("reqwest client")
    })
}

fn with_auth(req: reqwest::RequestBuilder, token: &str) -> reqwest::RequestBuilder {
    if token.trim().is_empty() {
        req
    } else {
        req.header("Authorization", format!("Bearer {}", token.trim()))
    }
}

pub async fn check_health(base_url: &str, token: &str) -> Result<ServerHealth> {
    let url = format!("{}/v1/health", base_url.trim().trim_end_matches('/'));
    let t0 = Instant::now();
    let resp = with_auth(http_client().get(&url), token)
        .send()
        .await
        .with_context(|| format!("could not reach {url}"))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("server health HTTP {st}: {body}"));
    }
    let mut h: ServerHealth = resp.json().await.context("decode health")?;
    h.latency_ms = t0.elapsed().as_millis() as u64;
    Ok(h)
}

pub async fn list_stt_models(base_url: &str, token: &str) -> Result<SttModelsResponse> {
    let url = format!("{}/v1/stt/models", base_url.trim().trim_end_matches('/'));
    let resp = with_auth(http_client().get(&url), token)
        .send()
        .await
        .with_context(|| format!("list_stt_models send {url}"))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("list_stt_models HTTP {st}: {body}"));
    }
    resp.json().await.context("decode stt models")
}

pub async fn set_stt_model(
    base_url: &str,
    token: &str,
    preset: &str,
) -> Result<SttModelSwitchResponse> {
    let url = format!("{}/v1/stt/model", base_url.trim().trim_end_matches('/'));
    // Switching an active loaded model may take ~10-45s if downloading weights for the first time.
    let resp = with_auth(http_client().post(&url), token)
        .timeout(Duration::from_secs(120))
        .json(&json!({ "preset": preset }))
        .send()
        .await
        .with_context(|| format!("set_stt_model send {url}"))?;
    if !resp.status().is_success() {
        let st = resp.status();
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("set_stt_model HTTP {st}: {body}"));
    }
    resp.json().await.context("decode set_stt_model")
}

pub async fn unload_gpu(base_url: &str, token: &str) -> Result<()> {
    let url = format!("{}/v1/gpu/unload", base_url.trim().trim_end_matches('/'));
    let resp = with_auth(http_client().post(&url), token)
        .send()
        .await
        .context("unload_gpu send")?;
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("unload GPU failed: {body}"));
    }
    Ok(())
}

pub async fn list_speakers(base_url: &str, token: &str) -> Result<Vec<SpeakerProfile>> {
    #[derive(Deserialize)]
    struct Wrap {
        speakers: Vec<SpeakerProfile>,
    }
    let url = format!("{}/v1/speakers", base_url.trim().trim_end_matches('/'));
    let resp = with_auth(http_client().get(&url), token)
        .send()
        .await
        .context("list_speakers send")?;
    if !resp.status().is_success() {
        return Err(anyhow!("list_speakers HTTP {}", resp.status()));
    }
    let w: Wrap = resp.json().await.context("decode speakers")?;
    Ok(w.speakers)
}

pub async fn enroll_speaker(
    base_url: &str,
    token: &str,
    name: &str,
    audio_b64: &str,
    is_self: bool,
    color: Option<String>,
    target_profile_id: Option<String>,
) -> Result<SpeakerProfile> {
    #[derive(Deserialize)]
    struct Wrap {
        speaker: SpeakerProfile,
    }
    let url = format!("{}/v1/speakers/enroll", base_url.trim().trim_end_matches('/'));
    let resp = with_auth(http_client().post(&url), token)
        .json(&json!({
            "name": name,
            "audio_b64": audio_b64,
            "is_self": is_self,
            "color": color,
            "target_profile_id": target_profile_id,
        }))
        .send()
        .await
        .context("enroll_speaker send")?;
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("enroll failed: {body}"));
    }
    let w: Wrap = resp.json().await.context("decode enroll")?;
    Ok(w.speaker)
}

pub async fn assign_speaker(
    base_url: &str,
    token: &str,
    payload: &AssignSpeakerPayload,
) -> Result<AssignSpeakerResponse> {
    let url = format!("{}/v1/speakers/assign", base_url.trim().trim_end_matches('/'));
    let resp = with_auth(http_client().post(&url), token)
        .json(payload)
        .send()
        .await
        .context("assign_speaker send")?;
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("assign speaker failed: {body}"));
    }
    resp.json().await.context("decode assign_speaker")
}

pub async fn update_speaker(
    base_url: &str,
    token: &str,
    speaker_id: &str,
    name: Option<String>,
    color: Option<String>,
    is_self: Option<bool>,
) -> Result<SpeakerProfile> {
    #[derive(Deserialize)]
    struct Wrap {
        speaker: SpeakerProfile,
    }
    let url = format!(
        "{}/v1/speakers/{speaker_id}",
        base_url.trim().trim_end_matches('/')
    );
    let resp = with_auth(http_client().patch(&url), token)
        .json(&json!({ "name": name, "color": color, "is_self": is_self }))
        .send()
        .await
        .context("update_speaker send")?;
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("update speaker failed: {body}"));
    }
    let w: Wrap = resp.json().await.context("decode update_speaker")?;
    Ok(w.speaker)
}

pub async fn merge_speakers(
    base_url: &str,
    token: &str,
    source_id: &str,
    target_id: &str,
) -> Result<SpeakerProfile> {
    #[derive(Deserialize)]
    struct Wrap {
        speaker: SpeakerProfile,
    }
    let url = format!("{}/v1/speakers/merge", base_url.trim().trim_end_matches('/'));
    let resp = with_auth(http_client().post(&url), token)
        .json(&json!({ "source_id": source_id, "target_id": target_id }))
        .send()
        .await
        .context("merge_speakers send")?;
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("merge speakers failed: {body}"));
    }
    let w: Wrap = resp.json().await.context("decode merge_speakers")?;
    Ok(w.speaker)
}

pub async fn delete_speaker(base_url: &str, token: &str, speaker_id: &str) -> Result<()> {
    let url = format!(
        "{}/v1/speakers/{speaker_id}",
        base_url.trim().trim_end_matches('/')
    );
    let resp = with_auth(http_client().delete(&url), token)
        .send()
        .await
        .context("delete_speaker send")?;
    if !resp.status().is_success() {
        let body = resp.text().await.unwrap_or_default();
        return Err(anyhow!("delete speaker failed: {body}"));
    }
    Ok(())
}

pub async fn reidentify_session(
    base_url: &str,
    token: &str,
    session_id: &str,
    audio_mode: Option<&str>,
) -> Result<ReidentifyResponse> {
    let url = format!(
        "{}/v1/speakers/reidentify",
        base_url.trim().trim_end_matches('/')
    );
    let mut body = serde_json::Map::new();
    body.insert("session_id".into(), json!(session_id));
    if let Some(mode) = audio_mode.filter(|m| !m.trim().is_empty()) {
        body.insert("audio_mode".into(), json!(mode));
    }
    let resp = with_auth(http_client().post(&url), token)
        .json(&serde_json::Value::Object(body))
        .send()
        .await
        .context("reidentify_session send")?;
    if !resp.status().is_success() {
        let st = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("reidentify failed HTTP {st}: {text}"));
    }
    resp.json().await.context("decode reidentify_session")
}

pub async fn enroll_from_session(
    base_url: &str,
    token: &str,
    session_id: &str,
    channel: Option<&str>,
    cluster_id: Option<&str>,
    name: Option<&str>,
    is_self: bool,
) -> Result<EnrollFromSessionResponse> {
    let url = format!(
        "{}/v1/speakers/enroll_from_session",
        base_url.trim().trim_end_matches('/')
    );
    let mut body = serde_json::Map::new();
    body.insert("session_id".into(), json!(session_id));
    body.insert("is_self".into(), json!(is_self));
    if let Some(ch) = channel.filter(|s| !s.trim().is_empty()) {
        body.insert("channel".into(), json!(ch));
    }
    if let Some(cid) = cluster_id.filter(|s| !s.trim().is_empty()) {
        body.insert("cluster_id".into(), json!(cid));
    }
    if let Some(n) = name.filter(|s| !s.trim().is_empty()) {
        body.insert("name".into(), json!(n));
    }
    let resp = with_auth(http_client().post(&url), token)
        .json(&serde_json::Value::Object(body))
        .send()
        .await
        .context("enroll_from_session send")?;
    if !resp.status().is_success() {
        let st = resp.status();
        let text = resp.text().await.unwrap_or_default();
        return Err(anyhow!("enroll_from_session failed HTTP {st}: {text}"));
    }
    resp.json().await.context("decode enroll_from_session")
}
