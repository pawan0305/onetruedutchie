use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::OnceLock;

use anyhow::{Context, Result};
use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};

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
    /// Selected private GPU server STT preset ID (e.g. "parakeet-v3" | "whisper-turbo" | "whisper-large-v3"; "" = server default).
    #[serde(default)]
    pub stt_model: String,
    /// LLM backend: "server" (private GPU server), "anthropic", or "openai".
    #[serde(default = "default_llm_provider")]
    pub llm_provider: String,
    /// Private GPU server base URL (e.g. "https://my-server.ts.net:8448").
    #[serde(default)]
    pub server_url: String,
    /// Private GPU server Bearer auth token.
    #[serde(default)]
    pub server_token: Option<String>,
    /// Audio mode for speaker identification:
    ///   "call" = online call (ch0 mic = You, ch1 sys = remote speakers)
    ///   "room" = in-person room mic (multi-speaker fingerprinting on mic)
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
    /// Detect active microphone/call usage when idle via macOS CoreAudio.
    #[serde(default = "default_call_detect_enabled")]
    pub call_detect_enabled: bool,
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
            call_detect_enabled: default_call_detect_enabled(),
        }
    }
}

fn default_translate() -> bool { true }
fn default_overlay() -> String { "off".to_string() }
fn default_overlay_size() -> u32 { 24 }
fn default_overlay_locked() -> bool { true }
fn default_target_language() -> String { "English".to_string() }
fn default_source_language() -> String { "multi".to_string() }
fn default_stt_provider() -> String { "server".to_string() }
fn default_llm_provider() -> String { "server".to_string() }
fn default_audio_mode() -> String { "call".to_string() }
fn default_auto_title() -> bool { true }
fn default_auto_summarize() -> bool { true }
fn default_allowed_languages() -> Vec<String> { vec!["nl".to_string(), "en".to_string()] }
fn default_silence_alert_mins() -> u32 { 10 }
fn default_call_detect_enabled() -> bool { true }

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SettingsView {
    pub deepgram_set: bool,
    pub anthropic_set: bool,
    pub translate: bool,
    pub overlay_mode: String,
    pub overlay_font_size: u32,
    pub overlay_locked: bool,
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
    #[serde(default = "default_call_detect_enabled")]
    pub call_detect_enabled: bool,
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

/// Serializes read-modify-write + atomic file replacement so concurrent commands
/// (e.g. `save_overlay_geometry` + `set_overlay_locked`) never clobber updates or collide on `.tmp`.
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
    // Backward compatibility: if upgrading from v0.5 where user had Deepgram set
    // and has not configured a private server URL yet, preserve their working mode.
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

    let stt_ready = match keys.stt_provider.as_str() {
        "server" => server_url_set,
        _ => deepgram_set,
    };
    let llm_ready = match keys.llm_provider.as_str() {
        "server" => server_url_set,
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

    let stt_private = keys.stt_provider == "server" && server_url_set;
    let llm_private = (keys.llm_provider == "server" && server_url_set)
        || (keys.llm_provider == "openai" && is_local_or_private_url(&keys.openai_base_url));

    Ok(SettingsView {
        deepgram_set,
        anthropic_set,
        translate: keys.translate,
        overlay_mode: keys.overlay_mode,
        overlay_font_size: keys.overlay_font_size.clamp(12, 64),
        overlay_locked: keys.overlay_locked,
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
        call_detect_enabled: keys.call_detect_enabled,
        is_fully_private: stt_private && llm_private,
        ready_to_start: stt_ready && llm_ready,
    })
}

pub fn read_auto_title() -> bool {
    cache().read().auto_title
}

pub fn read_auto_summarize() -> bool {
    cache().read().auto_summarize
}

pub fn read_allowed_languages() -> Vec<String> {
    cache().read().allowed_languages.clone()
}

pub fn read_silence_alert_mins() -> u32 {
    cache().read().silence_alert_mins
}

pub fn read_call_detect_enabled() -> bool {
    cache().read().call_detect_enabled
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

pub fn read_stt_provider() -> String {
    cache().read().stt_provider.clone()
}

pub fn read_stt_model() -> String {
    cache().read().stt_model.clone()
}

pub fn set_stt_model(model: &str) -> Result<()> {
    let trimmed = model.trim().to_string();
    update_keys(|keys| {
        keys.stt_model = trimmed;
    })
}

pub fn read_llm_provider() -> String {
    cache().read().llm_provider.clone()
}

pub fn read_server_config() -> (String, String) {
    let k = cache().read();
    (
        k.server_url.trim_end_matches('/').to_string(),
        k.server_token.clone().unwrap_or_default(),
    )
}

pub fn read_audio_mode() -> String {
    cache().read().audio_mode.clone()
}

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

pub fn read_target_language() -> String {
    cache().read().target_language.clone()
}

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

pub fn read_source_language() -> String {
    cache().read().source_language.clone()
}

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

pub fn read_keywords() -> Vec<String> {
    cache().read().keywords.clone()
}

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

/// Add a single custom vocabulary keyword (case-insensitively deduplicated) and return the updated list.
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

pub fn read_overlay_mode() -> String {
    cache().read().overlay_mode.clone()
}

pub fn read_overlay_locked() -> bool {
    cache().read().overlay_locked
}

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

pub fn read_translate_enabled() -> bool {
    cache().read().translate
}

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
        anyhow::bail!("Private GPU Server URL not set. Open Settings → Server & Privacy.");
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
    fn legacy_keys_json_deserializes_with_v13_defaults() {
        let legacy = r#"{"deepgram":null,"anthropic":null,"translate":true,"overlay_mode":"off"}"#;
        let parsed: ApiKeys = serde_json::from_str(legacy).unwrap();
        assert!(parsed.auto_title);
        assert!(parsed.auto_summarize);
        assert_eq!(parsed.allowed_languages, vec!["nl", "en"]);
        assert_eq!(parsed.silence_alert_mins, 10);
        assert!(parsed.call_detect_enabled);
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
}
