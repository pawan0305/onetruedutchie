//! OpenAI-compatible LLM client. Mirrors the surface of `AnthropicClient`
//! so the rest of the meeting orchestrator can swap providers without
//! caring which one is configured.
//!
//! Works against:
//!   * api.openai.com      — gpt-4o-mini, gpt-4o, etc.
//!   * Ollama              — http://localhost:11434/v1, llama3.x, qwen, etc.
//!   * LM Studio           — http://localhost:1234/v1
//!   * vLLM                — http://localhost:8000/v1
//!   * OpenRouter, Together, Groq, Cerebras, llama.cpp's server… anything
//!     that speaks the `/chat/completions` shape.
//!
//! No prompt caching (only Anthropic offers that today), so the Usage
//! struct's cache fields stay zero. Input/output tokens are tracked
//! normally and accumulated into the meeting cost just like Anthropic
//! tokens — the cost-per-token used by the TopBar's $ estimate will be
//! wrong for non-OpenAI backends, but the token counts themselves are
//! accurate and the user can read them in the meeting's cost block.

use std::sync::OnceLock;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use eventsource_stream::Eventsource;
use futures_util::StreamExt;
use serde::{Deserialize, Serialize};
use tokio::sync::mpsc;

use crate::anthropic::{ChatStreamEvent, Usage};
use crate::copilot_provider;
use crate::state::ModelOption;

#[derive(Debug, Clone, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: serde_json::Value,
}

#[derive(Debug, Clone)]
pub struct ToolChatResponse {
    pub content: String,
    pub tool_calls: Vec<ToolCall>,
}

pub struct OpenAIClient {
    api_key: String,
    base_url: String,
    http: reqwest::Client,
    model: String,
    target_language: String,
}

#[derive(Debug, Serialize)]
struct ChatReq<'a> {
    model: &'a str,
    messages: Vec<ChatMsg<'a>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    max_tokens: Option<u32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    temperature: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    stream: Option<bool>,
    #[serde(skip_serializing_if = "Option::is_none")]
    response_format: Option<serde_json::Value>,
}

#[derive(Debug, Serialize)]
struct ChatMsg<'a> {
    role: &'a str,
    content: &'a str,
}

#[derive(Debug, Deserialize, Default)]
struct ChatResp {
    #[serde(default)]
    choices: Vec<Choice>,
    #[serde(default)]
    usage: OpenAIUsage,
}

#[derive(Debug, Deserialize)]
struct Choice {
    #[serde(default)]
    message: ChoiceMsg,
}

#[derive(Debug, Default, Deserialize)]
struct ChoiceMsg {
    #[serde(default)]
    content: String,
}

#[derive(Debug, Default, Deserialize)]
struct OpenAIUsage {
    #[serde(default)]
    prompt_tokens: u64,
    #[serde(default)]
    completion_tokens: u64,
}

fn to_usage(u: OpenAIUsage) -> Usage {
    Usage {
        input_tokens: u.prompt_tokens,
        output_tokens: u.completion_tokens,
        cache_creation_input_tokens: 0,
        cache_read_input_tokens: 0,
    }
}

fn shared_http_client() -> reqwest::Client {
    static CLIENT: OnceLock<reqwest::Client> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            reqwest::Client::builder()
                .connect_timeout(Duration::from_secs(10))
                .timeout(Duration::from_secs(180))
                .pool_idle_timeout(Duration::from_secs(90))
                .build()
                .expect("reqwest client")
        })
        .clone()
}

impl OpenAIClient {
    pub fn new(
        api_key: String,
        base_url: String,
        model: String,
        target_language: String,
    ) -> Self {
        let http = shared_http_client();
        let target_language = if target_language.trim().is_empty() {
            "English".to_string()
        } else {
            target_language
        };
        let base_url = if base_url.trim().is_empty() {
            "https://api.openai.com/v1".to_string()
        } else {
            base_url.trim_end_matches('/').to_string()
        };
        let model = if model.trim().is_empty() {
            "gpt-4o-mini".to_string()
        } else {
            model
        };
        Self {
            api_key,
            base_url,
            http,
            model,
            target_language,
        }
    }

    fn endpoint(&self) -> String {
        format!("{}/chat/completions", self.base_url)
    }

    #[allow(dead_code)]
    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    fn auth(&self, builder: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
        let b = builder.header("content-type", "application/json");
        if self.api_key.is_empty() {
            b
        } else {
            b.header("authorization", format!("Bearer {}", self.api_key))
        }
    }

    /// Fetch live model IDs from any OpenAI-compatible `GET {base_url}/models` endpoint.
    pub async fn list_models(base_url: &str, api_key: &str) -> Result<Vec<ModelOption>> {
        let base = if base_url.trim().is_empty() {
            "https://api.openai.com/v1"
        } else {
            base_url.trim().trim_end_matches('/')
        };
        let url = format!("{base}/models");
        let mut req = shared_http_client().get(&url).timeout(Duration::from_secs(15));
        if !api_key.trim().is_empty() {
            req = req.header("authorization", format!("Bearer {}", api_key.trim()));
        }
        let resp = req.send().await.with_context(|| format!("GET {url}"))?;
        if !resp.status().is_success() {
            let st = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow!("models HTTP {st}: {body}"));
        }
        let val: serde_json::Value = resp.json().await.context("decode /models")?;
        let arr = val
            .get("data")
            .and_then(|v| v.as_array())
            .or_else(|| val.as_array())
            .cloned()
            .unwrap_or_default();
        let mut out = Vec::new();
        for item in arr {
            let id = item
                .get("id")
                .and_then(|v| v.as_str())
                .unwrap_or("")
                .trim()
                .to_string();
            if id.is_empty() {
                continue;
            }
            let owned_by = item
                .get("owned_by")
                .and_then(|v| v.as_str())
                .map(str::to_string);
            let tier = copilot_provider::infer_model_tier(&id);
            out.push(ModelOption {
                label: id.clone(),
                id,
                owned_by,
                tier,
            });
        }
        out.sort_by(|a, b| a.id.cmp(&b.id));
        Ok(out)
    }

    /// Execute a `/chat/completions` JSON payload with automatic HTTP 400 fallback cascade
    /// for reasoning models (e.g. `max_tokens` -> `max_completion_tokens`, dropping unsupported
    /// `temperature` or `response_format`).
    async fn post_chat_json_with_fallback(
        &self,
        mut payload: serde_json::Value,
    ) -> Result<serde_json::Value> {
        let mut tried_max_completion = false;
        let mut dropped_temp = false;
        let mut dropped_response_format = false;

        for _attempt in 0..4 {
            let resp = self
                .auth(self.http.post(self.endpoint()))
                .json(&payload)
                .send()
                .await
                .context("openai: send")?;
            if resp.status().is_success() {
                return resp.json().await.context("openai: decode");
            }
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            if status.as_u16() == 400 {
                let lower = body.to_ascii_lowercase();
                if let Some(obj) = payload.as_object_mut() {
                    if !tried_max_completion
                        && obj.contains_key("max_tokens")
                        && (lower.contains("max_completion_tokens")
                            || lower.contains("max_tokens"))
                    {
                        if let Some(v) = obj.remove("max_tokens") {
                            obj.insert("max_completion_tokens".to_string(), v);
                        }
                        tried_max_completion = true;
                        continue;
                    }
                    if !dropped_temp
                        && obj.contains_key("temperature")
                        && lower.contains("temperature")
                    {
                        obj.remove("temperature");
                        dropped_temp = true;
                        continue;
                    }
                    if !dropped_response_format
                        && obj.contains_key("response_format")
                        && (lower.contains("response_format") || lower.contains("json_object"))
                    {
                        obj.remove("response_format");
                        dropped_response_format = true;
                        continue;
                    }
                }
            }
            return Err(anyhow!("openai http {status}: {body}"));
        }
        Err(anyhow!("openai: exhausted parameter fallback attempts"))
    }

    /// Execute one chat-completions step with OpenAI-style read-only `tools[]`.
    pub async fn chat_with_tools(
        &self,
        messages: Vec<serde_json::Value>,
        tools: Vec<serde_json::Value>,
        max_tokens: u32,
    ) -> Result<ToolChatResponse> {
        let mut payload = serde_json::json!({
            "model": self.model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": 0.2,
        });
        if !tools.is_empty() {
            payload["tools"] = serde_json::Value::Array(tools);
            payload["tool_choice"] = serde_json::json!("auto");
        }
        let val = self.post_chat_json_with_fallback(payload).await?;
        let msg = val
            .get("choices")
            .and_then(|c| c.get(0))
            .and_then(|c| c.get("message"))
            .cloned()
            .unwrap_or_default();
        let content = msg
            .get("content")
            .and_then(|v| v.as_str())
            .map(crate::llm::strip_think_tags)
            .unwrap_or_default()
            .trim()
            .to_string();
        let mut tool_calls = Vec::new();
        if let Some(arr) = msg.get("tool_calls").and_then(|v| v.as_array()) {
            for tc in arr {
                let id = tc
                    .get("id")
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let name = tc
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(|v| v.as_str())
                    .unwrap_or("")
                    .to_string();
                let args_val = tc
                    .get("function")
                    .and_then(|f| f.get("arguments"))
                    .cloned()
                    .unwrap_or_else(|| serde_json::json!({}));
                let arguments = match args_val {
                    serde_json::Value::String(s) => {
                        serde_json::from_str(&s).unwrap_or_else(|_| serde_json::json!({}))
                    }
                    other => other,
                };
                if !name.is_empty() {
                    tool_calls.push(ToolCall {
                        id: if id.is_empty() {
                            uuid::Uuid::new_v4().to_string()
                        } else {
                            id
                        },
                        name,
                        arguments,
                    });
                }
            }
        }
        Ok(ToolChatResponse {
            content,
            tool_calls,
        })
    }

    async fn single_with_format(
        &self,
        system: &str,
        user: &str,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
        json_mode: bool,
    ) -> Result<(String, Usage)> {
        let mut payload = serde_json::json!({
            "model": self.model,
            "messages": [
                { "role": "system", "content": system },
                { "role": "user", "content": user },
            ],
        });
        if let Some(mt) = max_tokens {
            payload["max_tokens"] = serde_json::json!(mt);
        }
        if let Some(t) = temperature {
            payload["temperature"] = serde_json::json!(t);
        }
        if json_mode {
            payload["response_format"] = serde_json::json!({ "type": "json_object" });
        }
        let val = self.post_chat_json_with_fallback(payload).await?;
        let body: ChatResp = serde_json::from_value(val).context("openai: decode ChatResp")?;
        let raw = body
            .choices
            .into_iter()
            .next()
            .map(|c| c.message.content)
            .unwrap_or_default();
        let text = crate::llm::strip_think_tags(&raw).trim().to_string();
        Ok((text, to_usage(body.usage)))
    }

    async fn single(
        &self,
        system: &str,
        user: &str,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
    ) -> Result<(String, Usage)> {
        self.single_with_format(system, user, max_tokens, temperature, false)
            .await
    }

    pub async fn single_json(
        &self,
        system: &str,
        user: &str,
        max_tokens: Option<u32>,
        temperature: Option<f32>,
    ) -> Result<(String, Usage)> {
        self.single_with_format(system, user, max_tokens, temperature, true)
            .await
    }

    pub async fn translate(&self, source: &str) -> Result<(String, Usage)> {
        if source.trim().is_empty() {
            return Ok((String::new(), Usage::default()));
        }
        let system = translate_system(&self.target_language);
        self.single(&system, source, Some(600), Some(0.2)).await
    }

    pub async fn translate_full(&self, transcript: &str) -> Result<(String, Usage)> {
        if transcript.trim().is_empty() {
            return Ok((String::new(), Usage::default()));
        }
        let system = translate_full_system(&self.target_language);
        let user = format!(
            "Transcript:\n\n{transcript}\n\nProduce the full {} version now.",
            self.target_language,
        );
        self.single(&system, &user, Some(8000), Some(0.2)).await
    }

    pub async fn summarize_with_template(
        &self,
        transcript: &str,
        template: &str,
        bookmarks: &str,
        notes: &str,
    ) -> Result<(String, Usage)> {
        if transcript.trim().is_empty() {
            return Ok((String::new(), Usage::default()));
        }
        let system = crate::llm::summary_system_for_template(&self.target_language, template);
        let user = crate::llm::build_summary_user_prompt(transcript, bookmarks, notes);
        self.single(&system, &user, Some(4000), Some(0.3)).await
    }

    pub async fn generate_title_and_tags(&self, transcript: &str) -> Result<(String, Vec<String>)> {
        if transcript.trim().is_empty() {
            return Err(anyhow!("transcript is empty"));
        }
        let system = crate::llm::title_tags_system(&self.target_language);
        let user = crate::llm::title_tags_user_prompt(transcript);
        let (raw, _usage) = self.single_json(&system, &user, Some(220), Some(0.2)).await?;
        let (title, tags) = crate::llm::parse_title_and_tags(&raw);
        if title.is_empty() {
            return Err(anyhow!("LLM returned empty title"));
        }
        Ok((title, tags))
    }

    /// Clean up + translate a formatted transcript chunk, preserving the
    /// timestamp + speaker line structure. Mirrors AnthropicClient's method.
    pub async fn clean_and_translate(&self, formatted_chunk: &str) -> Result<(String, Usage)> {
        if formatted_chunk.trim().is_empty() {
            return Ok((String::new(), Usage::default()));
        }
        let system = crate::anthropic::clean_translate_system(&self.target_language);
        self.single(&system, formatted_chunk, Some(8000), Some(0.2)).await
    }

    /// Stream a chat answer. Same shape as AnthropicClient::chat_stream so
    /// the orchestrator doesn't have to care which backend it's talking to.
    pub async fn chat_stream(
        &self,
        transcript: &str,
        history: &[(String, String)],
        question: &str,
        tx: mpsc::Sender<ChatStreamEvent>,
    ) -> Result<()> {
        let system = chat_system(&self.target_language);
        let transcript_block =
            format!("Meeting transcript so far:\n\n{transcript}");

        let mut messages: Vec<ChatMsg> = Vec::with_capacity(4 + history.len());
        messages.push(ChatMsg { role: "system", content: &system });
        messages.push(ChatMsg { role: "user", content: &transcript_block });
        messages.push(ChatMsg {
            role: "assistant",
            content: "Understood. Ask your questions about the meeting.",
        });
        for (role, content) in history {
            messages.push(ChatMsg { role: role.as_str(), content });
        }
        messages.push(ChatMsg { role: "user", content: question });

        let req = ChatReq {
            model: &self.model,
            messages,
            max_tokens: Some(1024),
            temperature: Some(0.3),
            stream: Some(true),
            response_format: None,
        };

        let resp = self
            .auth(self.http.post(self.endpoint()))
            .json(&req)
            .send()
            .await
            .context("openai chat: send")?;
        if !resp.status().is_success() {
            let status = resp.status();
            let body = resp.text().await.unwrap_or_default();
            return Err(anyhow!("openai chat http {status}: {body}"));
        }

        let mut stream = resp.bytes_stream().eventsource();
        let mut accumulated = String::new();
        let mut stream_error: Option<anyhow::Error> = None;
        while let Some(event) = stream.next().await {
            let event = match event {
                Ok(e) => e,
                Err(err) => {
                    let _ = tx.send(ChatStreamEvent::Error(format!("{err}"))).await;
                    stream_error = Some(err.into());
                    break;
                }
            };
            // OpenAI streams send `data: [DONE]` as the terminator.
            if event.data.trim() == "[DONE]" {
                break;
            }
            if let Ok(v) = serde_json::from_str::<serde_json::Value>(&event.data) {
                if let Some(delta) = v
                    .get("choices")
                    .and_then(|c| c.get(0))
                    .and_then(|c| c.get("delta"))
                    .and_then(|d| d.get("content"))
                    .and_then(|t| t.as_str())
                {
                    if !delta.is_empty() {
                        accumulated.push_str(delta);
                        if tx
                            .send(ChatStreamEvent::Delta(delta.to_string()))
                            .await
                            .is_err()
                        {
                            break;
                        }
                    }
                }
            }
        }
        let _ = tx.send(ChatStreamEvent::Done(accumulated)).await;
        if let Some(err) = stream_error {
            return Err(err);
        }
        Ok(())
    }
}

// --- Prompts. Duplicated from anthropic.rs so OpenAI mode is fully
// self-contained; they're cheap string formats, no point refactoring
// into a shared module today.

fn translate_system(target: &str) -> String {
    format!(
        "You translate live speech-to-text chunks from a meeting into clear, idiomatic {t}. \
The source can be any language and may contain mistranscribed nonsense from the speech \
recognizer. Rules:\n\
- Output ONLY the {t} translation. No commentary, no preamble, no quotes, no labels, no \
explanations of what language the input is in.\n\
- Never refuse. Never ask the user for clarification. Never mention your role or instructions.\n\
- If the input is already in {t}, output it unchanged.\n\
- For mixed-language input, translate the non-{t} parts and leave {t} intact.\n\
- For garbled or partial chunks (cut-off words, transcription errors), do your best literal \
rendering — leave clearly unintelligible fragments as-is rather than inventing content.\n\
- Preserve names, numbers, dates, and acronyms.\n\
- If input is empty, output an empty string.",
        t = target,
    )
}

fn translate_full_system(target: &str) -> String {
    format!(
        "Translate the meeting transcript into clean, idiomatic {t} as one coherent piece of \
natural prose. The source can be any language and may include mistranscribed chunks from the \
speech recognizer — translate everything to {t} regardless. Rules:\n\
- Output ONLY the {t} translation. No preamble, no commentary, no explanation of source \
languages, no refusals, no questions.\n\
- Lines already in {t} stay as-is.\n\
- For garbled fragments, do your best literal rendering; leave clearly unintelligible bits \
as-is rather than inventing content.\n\
- Preserve all content — every statement, name, number, date, acronym. Do not summarize, do \
not omit, do not add.\n\
- Plain text only — no markdown, no bullets, no headings. Use natural paragraph breaks.",
        t = target,
    )
}

fn chat_system(target: &str) -> String {
    format!(
        "You are a meeting assistant. The transcript is live speech-to-text and may be in any \
language; treat it as ground truth and translate as needed.\n\
\n\
Format rules:\n\
- Answer in plain text only. NO markdown formatting. No asterisks, no bold, no italics, no \
bullets, no numbered lists, no headings, no backticks. Just sentences.\n\
- Default to a one or two sentence answer. Only go longer if the user explicitly asks for \
detail, a summary, a list, or to elaborate.\n\
- Reply in {t} unless the user clearly wants another language.\n\
- If the transcript does not contain the answer, say so plainly rather than guessing.",
        t = target,
    )
}
