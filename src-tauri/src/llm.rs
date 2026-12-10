//! Unified dispatcher across LLM backends:
//!   - "server"    -> Private GPU server's /v1/chat/completions (100% private)
//!   - "anthropic" -> Anthropic Claude Haiku 4.5
//!   - "openai"    -> Any external OpenAI-compatible endpoint (OpenAI, Ollama, LM Studio...)

use anyhow::Result;
use tokio::sync::mpsc;

use crate::anthropic::{AnthropicClient, ChatStreamEvent, Usage};
use crate::openai::OpenAIClient;
use crate::settings;

pub enum LlmClient {
    Anthropic(AnthropicClient),
    OpenAI(OpenAIClient),
}

impl LlmClient {
    pub fn from_settings(anthropic_key: String, target_language: String) -> Self {
        match settings::read_llm_provider().as_str() {
            "server" => {
                let (server_url, token) = settings::read_server_config();
                let base = format!("{}/v1", server_url.trim_end_matches('/'));
                LlmClient::OpenAI(OpenAIClient::new(
                    token,
                    base,
                    "local-gpu".to_string(),
                    target_language,
                ))
            }
            "openai" => {
                let (key, base, model) = settings::read_openai_config();
                LlmClient::OpenAI(OpenAIClient::new(key, base, model, target_language))
            }
            _ => LlmClient::Anthropic(AnthropicClient::new(anthropic_key, target_language)),
        }
    }

    pub async fn translate(&self, source: &str) -> Result<(String, Usage)> {
        match self {
            LlmClient::Anthropic(c) => c.translate(source).await,
            LlmClient::OpenAI(c) => c.translate(source).await,
        }
    }

    pub async fn translate_full(&self, transcript: &str) -> Result<(String, Usage)> {
        match self {
            LlmClient::Anthropic(c) => c.translate_full(transcript).await,
            LlmClient::OpenAI(c) => c.translate_full(transcript).await,
        }
    }

    pub async fn summarize(&self, transcript: &str) -> Result<(String, Usage)> {
        match self {
            LlmClient::Anthropic(c) => c.summarize(transcript).await,
            LlmClient::OpenAI(c) => c.summarize(transcript).await,
        }
    }

    pub async fn clean_and_translate(&self, formatted_chunk: &str) -> Result<(String, Usage)> {
        match self {
            LlmClient::Anthropic(c) => c.clean_and_translate(formatted_chunk).await,
            LlmClient::OpenAI(c) => c.clean_and_translate(formatted_chunk).await,
        }
    }

    pub async fn chat_stream(
        &self,
        transcript: &str,
        history: &[(String, String)],
        question: &str,
        tx: mpsc::Sender<ChatStreamEvent>,
    ) -> Result<()> {
        match self {
            LlmClient::Anthropic(c) => c.chat_stream(transcript, history, question, tx).await,
            LlmClient::OpenAI(c) => c.chat_stream(transcript, history, question, tx).await,
        }
    }
}
