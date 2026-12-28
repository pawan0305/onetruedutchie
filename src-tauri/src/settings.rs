use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use anyhow::{Context, Result};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ApiKeys {
    pub deepgram: Option<String>,
    pub anthropic: Option<String>,
    /// Per-chunk live translation toggle.
    #[serde(default = "default_translate")]
    pub translate: bool,
    /// Subtitle overlay mode: "off" | "dual" | "en".
    #[serde(default = "default_overlay")]
    pub overlay_mode: String,
    /// Subtitle font size in px (clamped to 12..=64).
    #[serde(default = "default_overlay_size")]
    pub overlay_font_size: u32,
    /// Click-through lock for subtitle overlay.
    #[serde(default = "default_overlay_locked")]
    pub overlay_locked: bool,
    /// Hide overlay/HUD from macOS screen-sharing & Zoom/Teams capture (`NSWindowSharingType::None`).
    #[serde(default = "default_overlay_sharing_hidden")]
    pub overlay_sharing_hidden: bool,
    /// Custom vocabulary boosted in STT (Whisper hotwords/prompt or Deepgram keyterms).
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub overlay_x: Option<i32>,
    #[serde(default)]
    pub overlay_y: Option<i32>,
    #[serde(default)]
    pub overlay_w: Option<u32>,
    #[serde(default)]
    pub overlay_h: Option<u32>,
    /// True once overlay_x/y/w/h are stored in logical screen points (v1.1+); false for legacy physical px.
    #[serde(default)]
    pub overlay_coords_logical: bool,
    /// Target language for translation, summary, and chat.
    #[serde(default = "default_target_language")]
    pub target_language: String,
    /// Source language code ("multi" / "auto" = auto-detect, or "nl", "en", "de", ...).
    #[serde(default = "default_source_language")]
    pub source_language: String,
    /// STT backend: "server" (private GPU server) or "deepgram" (cloud).
    #[serde(default = "default_stt_provider")]
    pub stt_provider: String,
    /// Selected private GPU server STT preset ID ("" = server default).
    #[serde(default)]
    pub stt_model: String,
    /// LLM backend: "server" (private GPU server), "anthropic", or "openai".
    #[serde(default = "default_llm_provider")]
    pub llm_provider: String,
    /// Private GPU server base URL.
    #[serde(default)]
    pub server_url: String,
    /// Private GPU server Bearer auth token.
    #[serde(default)]
    pub server_token: Option<String>,
    /// Audio mode for speaker identification: "call" | "room".
    #[serde(default = "default_audio_mode")]
    pub audio_mode: String,
    /// OpenAI-compatible external endpoint settings.
    #[serde(default)]
    pub openai_api_key: Option<String>,
    #[serde(default)]
    pub openai_base_url: String,
    #[serde(default)]
    pub openai_model: String,
    /// Automatically generate meeting title & tags via LLM.
    #[serde(default = "default_auto_title")]
    pub auto_title: bool,
    /// Automatically generate summary right after stopping a meeting.
    #[serde(default = "default_auto_summarize")]
    pub auto_summarize: bool,
    /// Allowed ISO-639-1 language codes for auto-LID (empty = all languages).
    #[serde(default = "default_allowed_languages")]
    pub allowed_languages: Vec<String>,
    /// Minutes of unpaused silence before emitting a silence alert (0 = off).
    #[serde(default = "default_silence_alert_mins")]
    pub silence_alert_mins: u32,
    /// Minutes of unpaused silence before auto-stopping a runaway recording (0 = off).
    #[serde(default = "default_silence_auto_stop_mins")]
    pub silence_auto_stop_mins: u32,
    /// Detect active microphone/call usage when idle via macOS CoreAudio.
    #[serde(default = "default_call_detect_enabled")]
    pub call_detect_enabled: bool,
    // --- v2.0 fields ---
    /// Compute mode: "auto" | "server" | "local".
    #[serde(default = "default_compute_mode")]
    pub compute_mode: String,
    /// Allow AC-powered Apple Silicon local synthesis when free RAM permits.
    #[serde(default = "default_m5_ac_synthesis")]
    pub m5_ac_synthesis_enabled: bool,
    /// Optional explicit path to local `llama-server` Metal binary ("" = auto-detect).
    #[serde(default)]
    pub local_llm_path: String,
    /// Optional explicit path to local `.gguf` model file.
    #[serde(default)]
    pub local_llm_model_path: String,
    /// Dual-track `.m4a` local audio archive retention: "off" | "after_polish" | "7d" | "30d" | "forever".
    #[serde(default = "default_archive_retention")]
    pub archive_retention: String,
    /// Diff-gated shared-screen Vision OCR during meetings (allowlisted meeting apps only).
    #[serde(default = "default_visual_ocr_enabled")]
    pub visual_ocr_enabled: bool,
    /// Default new calls to Audio Only (no visual capture).
    #[serde(default)]
    pub audio_only_default: bool,
    /// Progressive opt-in EventKit Calendar pre-call context (never prompts on cold launch).
    #[serde(default)]
    pub calendar_enabled: bool,
    /// Local read-only loopback MCP server toggle.
    #[serde(default)]
    pub mcp_enabled: bool,
    /// Loopback port for the embedded MCP HTTP JSON-RPC 2.0 server.
    #[serde(default = "default_mcp_port")]
    pub mcp_port: u16,
    /// CSPRNG Bearer token for the embedded MCP server.
    #[serde(default)]
    pub mcp_token: Option<String>,
    // --- v2.1.0 Personal Agent & Self-Healing fields ---
    /// Provider for live per-sentence translation ("server" | "openai" | "anthropic").
    #[serde(default = "default_llm_provider")]
    pub llm_live_provider: String,
    /// Provider for Personal Agent, Rescue, Summaries & Tier-2 Repair ("server" | "openai" | "copilot_sdk" | "anthropic").
    #[serde(default = "default_llm_provider")]
    pub agent_provider: String,
    /// Selected model ID for the Personal Agent (from live `GET /models` or `copilot models.list`).
    #[serde(default)]
    pub agent_model: String,
    /// Generic host for official GitHub Copilot CLI (user configures e.g. `github.com` or `*.ghe.com`).
    #[serde(default)]
    pub copilot_host: String,
    /// Local context folders indexed read-only into `context_docs` + FTS5 + embeddings.
    #[serde(default)]
    pub context_folders: Vec<String>,
    /// External read-only MCP connectors (raw `auth_token` never exposed in `SettingsView`).
    #[serde(default)]
    pub mcp_connectors: Vec<McpConnectorStored>,
    // --- v2.2.0 Dutchie Flow (system-wide dictation) ---
    #[serde(default = "default_true")]
    pub dictation_enabled: bool,
    #[serde(default = "default_dictation_mode")]
    pub dictation_mode: String,
    #[serde(default = "default_dictation_trigger")]
    pub dictation_trigger: String,
    #[serde(default = "default_true")]
    pub dictation_auto_paste: bool,
    #[serde(default = "default_true")]
    pub dictation_instant_cpu: bool,
    #[serde(default = "default_true")]
    pub dictation_sound_enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpConnectorStored {
    pub id: String,
    pub name: String,
    /// "http" | "stdio"
    pub kind: String,
    /// "custom" | "m365_web" | "slack" | "notion" | "linear"
    #[serde(default = "default_connector_preset")]
    pub preset: String,
    pub url_or_cmd: String,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub auth_token: Option<String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct McpConnectorConfig {
    pub id: String,
    pub name: String,
    pub kind: String,
    pub preset: String,
    pub url_or_cmd: String,
    pub args: Vec<String>,
    pub enabled: bool,
    pub auth_token_set: bool,
}

fn default_connector_preset() -> String { "custom".to_string() }
fn default_true() -> bool { true }
fn default_dictation_mode() -> String { "clean".to_string() }
fn default_dictation_trigger() -> String { "both".to_string() }

pub fn normalize_dictation_mode(mode: &str) -> &'static str {
    match mode.trim().to_ascii_lowercase().as_str() {
        "raw" => "raw",
        "translate" => "translate",
        _ => "clean",
    }
}

pub fn normalize_dictation_trigger(trigger: &str) -> &'static str {
    match trigger.trim().to_ascii_lowercase().as_str() {
        "right_option" | "option" => "right_option",
        "hotkey" => "hotkey",
        _ => "both",
    }
}

impl Default for ApiKeys {
    fn default() -> Self {
        Self {
            deepgram: None,
            anthropic: None,
            translate: default_translate(),
            overlay_mode: default_overlay(),
            overlay_font_size: default_overlay_size(),
            overlay_locked: default_overlay_locked(),
            overlay_sharing_hidden: default_overlay_sharing_hidden(),
            keywords: vec![],
            overlay_x: None,
            overlay_y: None,
            overlay_w: None,
            overlay_h: None,
            overlay_coords_logical: true,
            target_language: default_target_language(),
            source_language: default_source_language(),
            stt_provider: default_stt_provider(),
            stt_model: String::new(),
            llm_provider: default_llm_provider(),
            server_url: String::new(),
            server_token: None,
            audio_mode: default_audio_mode(),
            openai_api_key: None,
            openai_base_url: String::new(),
            openai_model: String::new(),
            auto_title: default_auto_title(),
            auto_summarize: default_auto_summarize(),
            allowed_languages: default_allowed_languages(),
            silence_alert_mins: default_silence_alert_mins(),
            silence_auto_stop_mins: default_silence_auto_stop_mins(),
            call_detect_enabled: default_call_detect_enabled(),
            compute_mode: default_compute_mode(),
            m5_ac_synthesis_enabled: default_m5_ac_synthesis(),
            local_llm_path: String::new(),
            local_llm_model_path: String::new(),
            archive_retention: default_archive_retention(),
            visual_ocr_enabled: default_visual_ocr_enabled(),
            audio_only_default: false,
            calendar_enabled: false,
            mcp_enabled: false,
            mcp_port: default_mcp_port(),
            mcp_token: None,
            llm_live_provider: default_llm_provider(),
            agent_provider: default_llm_provider(),
            agent_model: String::new(),
            copilot_host: String::new(),
            context_folders: vec![],
            mcp_connectors: vec![],
            dictation_enabled: true,
            dictation_mode: default_dictation_mode(),
            dictation_trigger: default_dictation_trigger(),
            dictation_auto_paste: true,
            dictation_instant_cpu: true,
            dictation_sound_enabled: true,
        }
    }
}

fn default_translate() -> bool { true }
fn default_overlay() -> String { "off".to_string() }
fn default_overlay_size() -> u32 { 18 }
fn default_overlay_locked() -> bool { true }
fn default_overlay_sharing_hidden() -> bool { true }
fn default_target_language() -> String { "English".to_string() }
fn default_source_language() -> String { "multi".to_string() }
fn default_stt_provider() -> String { "server".to_string() }
fn default_llm_provider() -> String { "server".to_string() }
fn default_audio_mode() -> String { "call".to_string() }
fn default_auto_title() -> bool { true }
fn default_auto_summarize() -> bool { true }
fn default_allowed_languages() -> Vec<String> { vec!["nl".to_string(), "en".to_string()] }
fn default_silence_alert_mins() -> u32 { 10 }
fn default_silence_auto_stop_mins() -> u32 { 15 }
fn default_call_detect_enabled() -> bool { true }
fn default_compute_mode() -> String { "auto".to_string() }
fn default_m5_ac_synthesis() -> bool { true }
fn default_archive_retention() -> String { "7d".to_string() }
fn default_visual_ocr_enabled() -> bool { true }
fn default_mcp_port() -> u16 { 18769 }

pub fn generate_csprng_token() -> String {
    format!("{}{}", Uuid::new_v4().simple(), Uuid::new_v4().simple())
}

pub fn normalize_compute_mode(mode: &str) -> &'static str {
    match mode.trim().to_ascii_lowercase().as_str() {
        "server" => "server",
        "local" | "offline" => "local",
        _ => "auto",
    }
}

pub fn normalize_archive_retention(ret: &str) -> &'static str {
    match ret.trim().to_ascii_lowercase().as_str() {
        "off" | "none" => "off",
        "after_polish" => "after_polish",
        "30d" => "30d",
        "forever" => "forever",
        _ => "7d",
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettingsView {
    pub deepgram_set: bool,
    pub anthropic_set: bool,
    pub translate: bool,
    pub overlay_mode: String,
    pub overlay_font_size: u32,
    pub overlay_locked: bool,
    pub overlay_sharing_hidden: bool,
    pub keywords: Vec<String>,
    pub target_language: String,
    pub source_language: String,
    pub stt_provider: String,
    pub stt_model: String,
    pub llm_provider: String,
    pub server_url: String,
    pub server_token_set: bool,
    pub audio_mode: String,
    pub openai_set: bool,
    pub openai_base_url: String,
    pub openai_model: String,
    #[serde(default = "default_auto_title")]
    pub auto_title: bool,
    #[serde(default = "default_auto_summarize")]
    pub auto_summarize: bool,
    #[serde(default = "default_allowed_languages")]
    pub allowed_languages: Vec<String>,
    #[serde(default = "default_silence_alert_mins")]
    pub silence_alert_mins: u32,
    #[serde(default = "default_silence_auto_stop_mins")]
    pub silence_auto_stop_mins: u32,
    #[serde(default = "default_call_detect_enabled")]
    pub call_detect_enabled: bool,
    #[serde(default = "default_compute_mode")]
    pub compute_mode: String,
    #[serde(default = "default_m5_ac_synthesis")]
    pub m5_ac_synthesis_enabled: bool,
    #[serde(default)]
    pub local_llm_path: String,
    #[serde(default)]
    pub local_llm_model_path: String,
    #[serde(default = "default_archive_retention")]
    pub archive_retention: String,
    #[serde(default = "default_visual_ocr_enabled")]
    pub visual_ocr_enabled: bool,
    #[serde(default)]
    pub audio_only_default: bool,
    #[serde(default)]
    pub calendar_enabled: bool,
    #[serde(default)]
    pub mcp_enabled: bool,
    #[serde(default = "default_mcp_port")]
    pub mcp_port: u16,
    #[serde(default)]
    pub mcp_token_set: bool,
    #[serde(default = "default_llm_provider")]
    pub llm_live_provider: String,
    #[serde(default = "default_llm_provider")]
    pub agent_provider: String,
    #[serde(default)]
    pub agent_model: String,
    #[serde(default)]
    pub copilot_host: String,
    #[serde(default)]
    pub context_folders: Vec<String>,
    #[serde(default)]
    pub mcp_connectors: Vec<McpConnectorConfig>,
    #[serde(default = "default_true")]
    pub dictation_enabled: bool,
    #[serde(default = "default_dictation_mode")]
    pub dictation_mode: String,
    #[serde(default = "default_dictation_trigger")]
    pub dictation_trigger: String,
    #[serde(default = "default_true")]
    pub dictation_auto_paste: bool,
    #[serde(default = "default_true")]
    pub dictation_instant_cpu: bool,
    #[serde(default = "default_true")]
    pub dictation_sound_enabled: bool,
    #[serde(default)]
    pub accessibility_trusted: bool,
    /// True when BOTH STT and LLM are routed strictly to private / local endpoints.
    pub is_fully_private: bool,
    /// True when the active STT + LLM providers have enough config to start a meeting.
    pub ready_to_start: bool,
}

fn keys_path() -> PathBuf {
    let base = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(base)
        .join("Library/Application Support/com.onetruedutchie.app")
        .join("keys.json")
}

/// In-memory settings cache so hot paths (every segment/event) never hit disk.
fn cache() -> &'static RwLock<ApiKeys> {
    static CACHE: OnceLock<RwLock<ApiKeys>> = OnceLock::new();
    CACHE.get_or_init(|| RwLock::new(load_from_disk().unwrap_or_default()))
}

fn write_lock() -> &'static Mutex<()> {
    static LOCK: OnceLock<Mutex<()>> = OnceLock::new();
    LOCK.get_or_init(|| Mutex::new(()))
}

static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

fn load_from_disk() -> Result<ApiKeys> {
    let path = keys_path();
    if !path.exists() {
        return Ok(ApiKeys::default());
    }
    let data = fs::read_to_string(&path).context("read keys file")?;
    let mut parsed: ApiKeys = serde_json::from_str(&data).context("parse keys file")?;
    parsed.overlay_font_size = parsed.overlay_font_size.clamp(12, 64);
    parsed.compute_mode = normalize_compute_mode(&parsed.compute_mode).to_string();
    parsed.archive_retention = normalize_archive_retention(&parsed.archive_retention).to_string();
    if parsed.mcp_port == 0 {
        parsed.mcp_port = default_mcp_port();
    }
    if parsed.server_url.trim().is_empty()
        && parsed
            .deepgram
            .as_deref()
            .map(|s| !s.is_empty())
            .unwrap_or(false)
        && !data.contains("\"stt_provider\"")
    {
        parsed.stt_provider = "deepgram".to_string();
        if !data.contains("\"llm_provider\"") {
            parsed.llm_provider = "anthropic".to_string();
        }
    }
    Ok(parsed)
}

fn update_keys<F>(mutate: F) -> Result<()>
where
    F: FnOnce(&mut ApiKeys),
{
    let _guard = write_lock().lock();
    let mut keys = cache().read().clone();
    mutate(&mut keys);
    keys.overlay_font_size = keys.overlay_font_size.clamp(12, 64);
    keys.compute_mode = normalize_compute_mode(&keys.compute_mode).to_string();
    keys.archive_retention = normalize_archive_retention(&keys.archive_retention).to_string();
    if keys.mcp_port == 0 {
        keys.mcp_port = default_mcp_port();
    }

    let path = keys_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).context("create config dir")?;
    }
    let data = serde_json::to_string_pretty(&keys).context("serialize keys")?;
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("json.tmp.{}.{seq}", std::process::id()));
    fs::write(&tmp, &data).context("write tmp keys file")?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&tmp, fs::Permissions::from_mode(0o600));
    }
    fs::rename(&tmp, &path).context("rename keys file")?;
    *cache().write() = keys;
    Ok(())
}

pub fn read_keys() -> Result<ApiKeys> {
    Ok(cache().read().clone())
}

fn is_local_or_private_url(url: &str) -> bool {
    let u = url.trim().to_ascii_lowercase();
    if u.is_empty() {
        return false;
    }
    u.contains("localhost")
        || u.contains("127.0.0.1")
        || u.contains(".ts.net")
        || u.contains("100.")
        || u.contains("192.168.")
        || u.contains("10.")
        || u.contains(".local")
}

pub fn settings_view() -> Result<SettingsView> {
    let keys = read_keys()?;
    let deepgram_set = keys.deepgram.as_deref().map(|s| !s.is_empty()).unwrap_or(false);
    let anthropic_set = keys.anthropic.as_deref().map(|s| !s.is_empty()).unwrap_or(false);
    let openai_set = keys
        .openai_api_key
        .as_deref()
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    let server_url_set = !keys.server_url.trim().is_empty();
    let server_token_set = keys
        .server_token
        .as_deref()
        .map(|s| !s.is_empty())
        .unwrap_or(false);
    let mcp_token = keys.mcp_token.clone().unwrap_or_default();
    let mcp_token_set = !mcp_token.is_empty();

    let stt_ready = match keys.stt_provider.as_str() {
        "server" => server_url_set || keys.compute_mode == "local",
        _ => deepgram_set,
    };
    let llm_ready = match keys.llm_provider.as_str() {
        "server" => server_url_set || keys.compute_mode == "local",
        "openai" => {
            let base = if keys.openai_base_url.is_empty() {
                "https://api.openai.com/v1"
            } else {
                &keys.openai_base_url
            };
            !base.starts_with("https://api.openai.com") || openai_set
        }
        _ => anthropic_set,
    };

    let stt_private = (keys.stt_provider == "server" && server_url_set)
        || keys.compute_mode == "local";
    let llm_live_private = (keys.llm_live_provider == "server" && server_url_set)
        || keys.compute_mode == "local"
        || (keys.llm_live_provider == "openai" && is_local_or_private_url(&keys.openai_base_url));
    let agent_private = (keys.agent_provider == "server" && server_url_set)
        || keys.compute_mode == "local"
        || (keys.agent_provider == "openai" && is_local_or_private_url(&keys.openai_base_url));
    let any_external_mcp = keys.mcp_connectors.iter().any(|c| {
        c.enabled && (c.kind == "stdio" || !is_local_or_private_url(&c.url_or_cmd))
    });
    let llm_private = llm_live_private && agent_private && !any_external_mcp;
    let mcp_connectors_view: Vec<McpConnectorConfig> = keys
        .mcp_connectors
        .iter()
        .map(|c| McpConnectorConfig {
            id: c.id.clone(),
            name: c.name.clone(),
            kind: c.kind.clone(),
            preset: c.preset.clone(),
            url_or_cmd: c.url_or_cmd.clone(),
            args: c.args.clone(),
            enabled: c.enabled,
            auth_token_set: c.auth_token.as_deref().map(|t| !t.trim().is_empty()).unwrap_or(false),
        })
        .collect();

    Ok(SettingsView {
        deepgram_set,
        anthropic_set,
        translate: keys.translate,
        overlay_mode: keys.overlay_mode,
        overlay_font_size: keys.overlay_font_size.clamp(12, 64),
        overlay_locked: keys.overlay_locked,
        overlay_sharing_hidden: keys.overlay_sharing_hidden,
        keywords: keys.keywords,
        target_language: keys.target_language,
        source_language: keys.source_language,
        stt_provider: keys.stt_provider,
        stt_model: keys.stt_model,
        llm_provider: keys.llm_provider,
        server_url: keys.server_url,
        server_token_set,
        audio_mode: keys.audio_mode,
        openai_set,
        openai_base_url: keys.openai_base_url,
        openai_model: keys.openai_model,
        auto_title: keys.auto_title,
        auto_summarize: keys.auto_summarize,
        allowed_languages: keys.allowed_languages,
        silence_alert_mins: keys.silence_alert_mins,
        silence_auto_stop_mins: keys.silence_auto_stop_mins,
        call_detect_enabled: keys.call_detect_enabled,
        compute_mode: keys.compute_mode,
        m5_ac_synthesis_enabled: keys.m5_ac_synthesis_enabled,
        local_llm_path: keys.local_llm_path,
        local_llm_model_path: keys.local_llm_model_path,
        archive_retention: keys.archive_retention,
        visual_ocr_enabled: keys.visual_ocr_enabled,
        audio_only_default: keys.audio_only_default,
        calendar_enabled: keys.calendar_enabled,
        mcp_enabled: keys.mcp_enabled,
        mcp_port: keys.mcp_port,
        mcp_token_set,
        llm_live_provider: keys.llm_live_provider,
        agent_provider: keys.agent_provider,
        agent_model: keys.agent_model,
        copilot_host: keys.copilot_host,
        context_folders: keys.context_folders,
        mcp_connectors: mcp_connectors_view,
        dictation_enabled: keys.dictation_enabled,
        dictation_mode: normalize_dictation_mode(&keys.dictation_mode).to_string(),
        dictation_trigger: normalize_dictation_trigger(&keys.dictation_trigger).to_string(),
        dictation_auto_paste: keys.dictation_auto_paste,
        dictation_instant_cpu: keys.dictation_instant_cpu,
        dictation_sound_enabled: keys.dictation_sound_enabled,
        accessibility_trusted: crate::macos_window::is_accessibility_trusted(),
        is_fully_private: stt_private && llm_private,
        ready_to_start: stt_ready && llm_ready,
    })
}

pub fn read_auto_title() -> bool { cache().read().auto_title }
pub fn read_auto_summarize() -> bool { cache().read().auto_summarize }
pub fn read_allowed_languages() -> Vec<String> { cache().read().allowed_languages.clone() }
pub fn read_silence_alert_mins() -> u32 { cache().read().silence_alert_mins }
pub fn read_silence_auto_stop_mins() -> u32 { cache().read().silence_auto_stop_mins }
pub fn read_call_detect_enabled() -> bool { cache().read().call_detect_enabled }
pub fn read_compute_mode() -> String { cache().read().compute_mode.clone() }
pub fn read_m5_ac_synthesis_enabled() -> bool { cache().read().m5_ac_synthesis_enabled }
pub fn read_local_llm_path() -> String { cache().read().local_llm_path.clone() }
#[allow(dead_code)]
pub fn read_local_llm_model_path() -> String { cache().read().local_llm_model_path.clone() }
pub fn read_archive_retention() -> String { cache().read().archive_retention.clone() }
pub fn read_visual_ocr_enabled() -> bool { cache().read().visual_ocr_enabled }
pub fn read_audio_only_default() -> bool { cache().read().audio_only_default }
pub fn read_calendar_enabled() -> bool { cache().read().calendar_enabled }
pub fn read_mcp_config() -> (bool, u16, String) {
    let k = cache().read();
    (k.mcp_enabled, k.mcp_port, k.mcp_token.clone().unwrap_or_default())
}
pub fn read_overlay_sharing_hidden() -> bool { cache().read().overlay_sharing_hidden }

pub fn set_overlay_sharing_hidden(hidden: bool) -> Result<()> {
    update_keys(|keys| {
        keys.overlay_sharing_hidden = hidden;
    })
}

#[derive(Default)]
pub struct V2SettingsPatch {
    pub compute_mode: Option<String>,
    pub m5_ac_synthesis_enabled: Option<bool>,
    pub local_llm_path: Option<String>,
    pub local_llm_model_path: Option<String>,
    pub archive_retention: Option<String>,
    pub visual_ocr_enabled: Option<bool>,
    pub audio_only_default: Option<bool>,
    pub calendar_enabled: Option<bool>,
    pub silence_auto_stop_mins: Option<u32>,
    pub overlay_sharing_hidden: Option<bool>,
}

pub fn set_v2_settings(patch: V2SettingsPatch) -> Result<()> {
    update_keys(|keys| {
        if let Some(m) = patch.compute_mode {
            keys.compute_mode = normalize_compute_mode(&m).to_string();
        }
        if let Some(v) = patch.m5_ac_synthesis_enabled {
            keys.m5_ac_synthesis_enabled = v;
        }
        if let Some(v) = patch.local_llm_path {
            keys.local_llm_path = v.trim().to_string();
        }
        if let Some(v) = patch.local_llm_model_path {
            keys.local_llm_model_path = v.trim().to_string();
        }
        if let Some(v) = patch.archive_retention {
            keys.archive_retention = normalize_archive_retention(&v).to_string();
        }
        if let Some(v) = patch.visual_ocr_enabled {
            keys.visual_ocr_enabled = v;
        }
        if let Some(v) = patch.audio_only_default {
            keys.audio_only_default = v;
        }
        if let Some(v) = patch.calendar_enabled {
            keys.calendar_enabled = v;
        }
        if let Some(v) = patch.silence_auto_stop_mins {
            keys.silence_auto_stop_mins = v.min(240);
        }
        if let Some(v) = patch.overlay_sharing_hidden {
            keys.overlay_sharing_hidden = v;
        }
    })
}

pub fn set_mcp_config(enabled: bool, port: Option<u16>, rotate_token: bool) -> Result<(bool, u16, String)> {
    let mut out = (false, default_mcp_port(), String::new());
    update_keys(|keys| {
        keys.mcp_enabled = enabled;
        if let Some(p) = port {
            if p >= 1024 {
                keys.mcp_port = p;
            }
        }
        let needs_token = rotate_token
            || keys
                .mcp_token
                .as_deref()
                .map(|t| t.trim().is_empty())
                .unwrap_or(true);
        if needs_token {
            keys.mcp_token = Some(generate_csprng_token());
        }
        out = (
            keys.mcp_enabled,
            keys.mcp_port,
            keys.mcp_token.clone().unwrap_or_default(),
        );
    })?;
    Ok(out)
}

pub fn normalize_allowed_languages(langs: Vec<String>) -> Vec<String> {
    let mut cleaned = Vec::new();
    for raw in langs {
        let code = raw.trim().to_ascii_lowercase();
        if !code.is_empty() && !cleaned.iter().any(|c: &String| c == &code) {
            cleaned.push(code);
        }
    }
    cleaned
}

pub fn set_copilot_settings(
    auto_title: bool,
    auto_summarize: bool,
    allowed_languages: Vec<String>,
    silence_alert_mins: u32,
    call_detect_enabled: bool,
) -> Result<()> {
    let cleaned = normalize_allowed_languages(allowed_languages);
    let clamped_mins = silence_alert_mins.min(180);
    update_keys(|keys| {
        keys.auto_title = auto_title;
        keys.auto_summarize = auto_summarize;
        keys.allowed_languages = cleaned;
        keys.silence_alert_mins = clamped_mins;
        keys.call_detect_enabled = call_detect_enabled;
    })
}

pub fn read_stt_provider() -> String { cache().read().stt_provider.clone() }
pub fn read_stt_model() -> String { cache().read().stt_model.clone() }

pub fn set_stt_model(model: &str) -> Result<()> {
    let trimmed = model.trim().to_string();
    update_keys(|keys| {
        keys.stt_model = trimmed;
    })
}

pub fn read_llm_provider() -> String { cache().read().llm_provider.clone() }
pub fn read_llm_live_provider() -> String { cache().read().llm_live_provider.clone() }
pub fn read_agent_provider() -> String { cache().read().agent_provider.clone() }
pub fn read_agent_model() -> String { cache().read().agent_model.clone() }
pub fn read_copilot_host() -> String { cache().read().copilot_host.clone() }
pub fn read_context_folders() -> Vec<String> { cache().read().context_folders.clone() }
pub fn read_mcp_connectors_stored() -> Vec<McpConnectorStored> {
    cache().read().mcp_connectors.clone()
}
pub fn read_dictation_enabled() -> bool { cache().read().dictation_enabled }
pub fn read_dictation_mode() -> String {
    normalize_dictation_mode(&cache().read().dictation_mode).to_string()
}
pub fn read_dictation_trigger() -> String {
    normalize_dictation_trigger(&cache().read().dictation_trigger).to_string()
}
pub fn read_dictation_auto_paste() -> bool { cache().read().dictation_auto_paste }
pub fn read_dictation_instant_cpu() -> bool { cache().read().dictation_instant_cpu }
pub fn read_dictation_sound_enabled() -> bool { cache().read().dictation_sound_enabled }

#[derive(Default)]
pub struct DictationSettingsPatch {
    pub enabled: Option<bool>,
    pub mode: Option<String>,
    pub trigger: Option<String>,
    pub auto_paste: Option<bool>,
    pub instant_cpu: Option<bool>,
    pub sound_enabled: Option<bool>,
}

pub fn set_dictation_settings(patch: DictationSettingsPatch) -> Result<()> {
    update_keys(|keys| {
        if let Some(v) = patch.enabled {
            keys.dictation_enabled = v;
        }
        if let Some(m) = patch.mode {
            keys.dictation_mode = normalize_dictation_mode(&m).to_string();
        }
        if let Some(t) = patch.trigger {
            keys.dictation_trigger = normalize_dictation_trigger(&t).to_string();
        }
        if let Some(v) = patch.auto_paste {
            keys.dictation_auto_paste = v;
        }
        if let Some(v) = patch.instant_cpu {
            keys.dictation_instant_cpu = v;
        }
        if let Some(v) = patch.sound_enabled {
            keys.dictation_sound_enabled = v;
        }
    })
}

pub fn set_agent_settings(
    llm_live_provider: Option<&str>,
    agent_provider: Option<&str>,
    agent_model: Option<&str>,
    copilot_host: Option<&str>,
) -> Result<()> {
    update_keys(|keys| {
        if let Some(p) = llm_live_provider {
            keys.llm_live_provider = match p.trim() {
                "anthropic" => "anthropic".to_string(),
                "openai" => "openai".to_string(),
                _ => "server".to_string(),
            };
            keys.llm_provider = keys.llm_live_provider.clone();
        }
        if let Some(p) = agent_provider {
            keys.agent_provider = match p.trim() {
                "anthropic" => "anthropic".to_string(),
                "openai" => "openai".to_string(),
                "copilot_sdk" | "copilot" => "copilot_sdk".to_string(),
                _ => "server".to_string(),
            };
        }
        if let Some(m) = agent_model {
            keys.agent_model = m.trim().to_string();
        }
        if let Some(h) = copilot_host {
            let clean = h
                .trim()
                .trim_start_matches("https://")
                .trim_start_matches("http://")
                .trim_end_matches('/')
                .to_string();
            keys.copilot_host = clean;
        }
    })
}

pub fn upsert_mcp_connector(
    id: Option<String>,
    name: String,
    kind: String,
    preset: String,
    url_or_cmd: String,
    args: Vec<String>,
    auth_token: Option<String>,
    enabled: bool,
) -> Result<String> {
    let clean_kind = if kind.trim().eq_ignore_ascii_case("stdio") {
        "stdio".to_string()
    } else {
        "http".to_string()
    };
    let clean_url_or_cmd = url_or_cmd.trim().to_string();
    if clean_url_or_cmd.is_empty() {
        anyhow::bail!("MCP connector URL or command cannot be empty");
    }
    if clean_kind == "http" {
        let lower = clean_url_or_cmd.to_ascii_lowercase();
        let is_loopback = lower.starts_with("http://127.0.0.1")
            || lower.starts_with("http://localhost")
            || lower.starts_with("http://[::1]");
        if !lower.starts_with("https://") && !is_loopback {
            anyhow::bail!("Non-loopback HTTP MCP endpoints must use https://");
        }
    }
    let clean_preset = match preset.trim().to_ascii_lowercase().as_str() {
        "m365_web" => "m365_web",
        "slack" => "slack",
        "notion" => "notion",
        "linear" => "linear",
        _ => "custom",
    }
    .to_string();
    let cid = id
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| Uuid::new_v4().to_string());
    let ret = cid.clone();
    update_keys(|keys| {
        if let Some(existing) = keys.mcp_connectors.iter_mut().find(|c| c.id == cid) {
            existing.name = name.trim().to_string();
            existing.kind = clean_kind;
            existing.preset = clean_preset;
            existing.url_or_cmd = clean_url_or_cmd;
            existing.args = args;
            existing.enabled = enabled;
            // Preserve existing token if omitted/blank so toggling enabled never wipes auth!
            if let Some(tok) = auth_token.filter(|t| !t.trim().is_empty()) {
                existing.auth_token = Some(tok.trim().to_string());
            }
        } else {
            keys.mcp_connectors.push(McpConnectorStored {
                id: cid,
                name: name.trim().to_string(),
                kind: clean_kind,
                preset: clean_preset,
                url_or_cmd: clean_url_or_cmd,
                args,
                auth_token: auth_token
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty()),
                enabled,
            });
        }
    })?;
    Ok(ret)
}

pub fn delete_mcp_connector(id: &str) -> Result<()> {
    update_keys(|keys| {
        keys.mcp_connectors.retain(|c| c.id != id);
    })
}

pub fn add_context_folder(path: &str) -> Result<()> {
    let clean = path.trim().to_string();
    if clean.is_empty() {
        anyhow::bail!("folder path cannot be empty");
    }
    update_keys(|keys| {
        if !keys.context_folders.iter().any(|p| p == &clean) {
            keys.context_folders.push(clean);
        }
    })
}

pub fn remove_context_folder(path: &str) -> Result<()> {
    let clean = path.trim();
    update_keys(|keys| {
        keys.context_folders.retain(|p| p != clean);
    })
}

pub fn read_server_config() -> (String, String) {
    let k = cache().read();
    (
        k.server_url.trim_end_matches('/').to_string(),
        k.server_token.clone().unwrap_or_default(),
    )
}

pub fn read_audio_mode() -> String { cache().read().audio_mode.clone() }

pub fn read_openai_config() -> (String, String, String) {
    let k = cache().read();
    (
        k.openai_api_key.clone().unwrap_or_default(),
        if k.openai_base_url.is_empty() {
            "https://api.openai.com/v1".to_string()
        } else {
            k.openai_base_url.clone()
        },
        if k.openai_model.is_empty() {
            "gpt-4o-mini".to_string()
        } else {
            k.openai_model.clone()
        },
    )
}

pub fn set_server_config(
    stt_provider: Option<&str>,
    llm_provider: Option<&str>,
    server_url: Option<&str>,
    server_token: Option<&str>,
    audio_mode: Option<&str>,
) -> Result<()> {
    update_keys(|keys| {
        if let Some(p) = stt_provider {
            keys.stt_provider = match p {
                "deepgram" => "deepgram".to_string(),
                _ => "server".to_string(),
            };
        }
        if let Some(p) = llm_provider {
            keys.llm_provider = match p {
                "anthropic" => "anthropic".to_string(),
                "openai" => "openai".to_string(),
                _ => "server".to_string(),
            };
        }
        if let Some(u) = server_url {
            keys.server_url = u.trim().trim_end_matches('/').to_string();
        }
        if let Some(t) = server_token {
            let trimmed = t.trim();
            keys.server_token = if trimmed.is_empty() {
                None
            } else {
                Some(trimmed.to_string())
            };
        }
        if let Some(m) = audio_mode {
            keys.audio_mode = match m {
                "room" => "room".to_string(),
                _ => "call".to_string(),
            };
        }
    })
}

pub fn set_llm_provider(provider: &str) -> Result<()> {
    update_keys(|keys| {
        keys.llm_provider = match provider {
            "server" => "server".to_string(),
            "openai" | "OpenAI" | "openai-compatible" => "openai".to_string(),
            _ => "anthropic".to_string(),
        };
    })
}

pub fn set_openai_config(
    api_key: Option<&str>,
    base_url: Option<&str>,
    model: Option<&str>,
) -> Result<()> {
    update_keys(|keys| {
        if let Some(k) = api_key {
            keys.openai_api_key = if k.is_empty() { None } else { Some(k.to_string()) };
        }
        if let Some(u) = base_url {
            keys.openai_base_url = u.trim_end_matches('/').to_string();
        }
        if let Some(m) = model {
            keys.openai_model = m.to_string();
        }
    })
}

pub fn read_target_language() -> String { cache().read().target_language.clone() }

pub fn set_target_language(lang: &str) -> Result<()> {
    let trimmed = lang.trim().to_string();
    update_keys(|keys| {
        keys.target_language = if trimmed.is_empty() {
            "English".into()
        } else {
            trimmed
        };
    })
}

pub fn read_source_language() -> String { cache().read().source_language.clone() }

pub fn set_source_language(code: &str) -> Result<()> {
    let trimmed = code.trim().to_string();
    update_keys(|keys| {
        keys.source_language = if trimmed.is_empty() {
            "multi".into()
        } else {
            trimmed
        };
    })
}

pub fn read_keywords() -> Vec<String> { cache().read().keywords.clone() }

pub fn set_keywords(words: Vec<String>) -> Result<()> {
    let cleaned: Vec<String> = words
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    update_keys(|keys| {
        keys.keywords = cleaned;
    })
}

pub fn add_keyword(word: &str) -> Result<Vec<String>> {
    let trimmed = word.trim().to_string();
    if trimmed.is_empty() {
        return Ok(read_keywords());
    }
    let mut updated = Vec::new();
    update_keys(|keys| {
        if !keys.keywords.iter().any(|k| k.eq_ignore_ascii_case(&trimmed)) {
            keys.keywords.push(trimmed);
        }
        updated = keys.keywords.clone();
    })?;
    Ok(updated)
}

pub fn read_overlay_geometry_logical() -> (Option<f64>, Option<f64>, Option<f64>, Option<f64>, bool)
{
    let k = cache().read();
    (
        k.overlay_x.map(|v| v as f64),
        k.overlay_y.map(|v| v as f64),
        k.overlay_w.map(|v| v as f64),
        k.overlay_h.map(|v| v as f64),
        k.overlay_coords_logical,
    )
}

pub fn set_overlay_geometry_logical(x: f64, y: f64, w: f64, h: f64) -> Result<()> {
    let xi = x.round() as i32;
    let yi = y.round() as i32;
    let wi = w.round().clamp(320.0, 2400.0) as u32;
    let hi = h.round().clamp(80.0, 900.0) as u32;
    update_keys(|keys| {
        keys.overlay_x = Some(xi);
        keys.overlay_y = Some(yi);
        keys.overlay_w = Some(wi);
        keys.overlay_h = Some(hi);
        keys.overlay_coords_logical = true;
    })
}

pub fn read_overlay_mode() -> String { cache().read().overlay_mode.clone() }
pub fn read_overlay_locked() -> bool { cache().read().overlay_locked }

pub fn set_overlay_mode(mode: &str) -> Result<()> {
    let mode_str = mode.to_string();
    update_keys(|keys| {
        keys.overlay_mode = mode_str;
    })
}

pub fn set_overlay_font_size(size: u32) -> Result<()> {
    update_keys(|keys| {
        keys.overlay_font_size = size.clamp(12, 64);
    })
}

pub fn set_overlay_locked(locked: bool) -> Result<()> {
    update_keys(|keys| {
        keys.overlay_locked = locked;
    })
}

pub fn read_translate_enabled() -> bool { cache().read().translate }

pub fn set_translate_enabled(enabled: bool) -> Result<()> {
    update_keys(|keys| {
        keys.translate = enabled;
    })
}

pub fn write_keys(deepgram: Option<&str>, anthropic: Option<&str>) -> Result<()> {
    update_keys(|keys| {
        if let Some(v) = deepgram {
            keys.deepgram = if v.is_empty() { None } else { Some(v.to_string()) };
        }
        if let Some(v) = anthropic {
            keys.anthropic = if v.is_empty() { None } else { Some(v.to_string()) };
        }
    })
}

pub fn require_deepgram() -> Result<String> {
    read_keys()?
        .deepgram
        .filter(|s| !s.is_empty())
        .context("Deepgram API key not set. Open Settings and add it, or switch to Private GPU Server.")
}

pub fn require_server() -> Result<(String, String)> {
    let (url, token) = read_server_config();
    if url.trim().is_empty() {
        anyhow::bail!("Private GPU Server URL not set. Open Settings → Privacy & Server.");
    }
    Ok((url, token))
}

pub fn require_anthropic() -> Result<String> {
    read_keys()?
        .anthropic
        .filter(|s| !s.is_empty())
        .context("Anthropic API key not set. Open Settings and add it.")
}

pub fn require_llm_credentials() -> Result<String> {
    match read_llm_provider().as_str() {
        "server" => {
            if read_compute_mode() == "local" {
                return Ok(String::new());
            }
            let (_url, _tok) = require_server()?;
            Ok(String::new())
        }
        "openai" => {
            let (key, base, _model) = read_openai_config();
            if base.starts_with("https://api.openai.com") && key.is_empty() {
                anyhow::bail!(
                    "OpenAI API key not set. Open Settings and add it, or switch to Private GPU Server."
                );
            }
            Ok(String::new())
        }
        _ => require_anthropic(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn legacy_keys_json_deserializes_with_v2_defaults() {
        let legacy = r#"{"deepgram":null,"anthropic":null,"translate":true,"overlay_mode":"off"}"#;
        let parsed: ApiKeys = serde_json::from_str(legacy).unwrap();
        assert!(parsed.auto_title);
        assert!(parsed.auto_summarize);
        assert_eq!(parsed.allowed_languages, vec!["nl", "en"]);
        assert_eq!(parsed.silence_alert_mins, 10);
        assert_eq!(parsed.silence_auto_stop_mins, 15);
        assert!(parsed.call_detect_enabled);
        assert_eq!(parsed.compute_mode, "auto");
        assert_eq!(parsed.archive_retention, "7d");
        assert!(parsed.overlay_sharing_hidden);
        assert!(parsed.visual_ocr_enabled);
        assert!(!parsed.calendar_enabled);
        assert!(!parsed.mcp_enabled);
        assert_eq!(parsed.mcp_port, 18769);
    }

    #[test]
    fn normalize_allowed_languages_dedups_and_lowercases() {
        let out = normalize_allowed_languages(vec![
            " NL ".into(),
            "en".into(),
            "nl".into(),
            "".into(),
            "DE".into(),
        ]);
        assert_eq!(out, vec!["nl", "en", "de"]);
        assert!(normalize_allowed_languages(vec![]).is_empty());
    }

    #[test]
    fn normalize_v2_enums() {
        assert_eq!(normalize_compute_mode("SERVER"), "server");
        assert_eq!(normalize_compute_mode("offline"), "local");
        assert_eq!(normalize_compute_mode("weird"), "auto");
        assert_eq!(normalize_archive_retention("after_polish"), "after_polish");
        assert_eq!(normalize_archive_retention("30d"), "30d");
        assert_eq!(normalize_archive_retention("off"), "off");
        assert_eq!(normalize_archive_retention("unknown"), "7d");
    }
}
