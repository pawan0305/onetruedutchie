//! Unified dispatcher across LLM backends:
//!   - "server"    -> Private GPU server's /v1/chat/completions (100% private)
//!   - "anthropic" -> Anthropic Claude Haiku 4.5
//!   - "openai"    -> Any external OpenAI-compatible endpoint (OpenAI, Ollama, LM Studio...)

use std::collections::HashMap;

use anyhow::Result;
use serde::Deserialize;
use tokio::sync::mpsc;
use uuid::Uuid;

use crate::anthropic::{AnthropicClient, ChatStreamEvent, Usage};
use crate::openai::OpenAIClient;
use crate::private_server::AliasedSegment;
use crate::settings;
use crate::state::Segment;

pub enum LlmClient {
    Anthropic(AnthropicClient),
    OpenAI(OpenAIClient),
}

impl LlmClient {
    pub fn from_settings(anthropic_key: String, target_language: String) -> Self {
        Self::from_settings_for_task("live", anthropic_key, target_language, false, None)
    }

    /// Route an LLM call by task (`"live"` vs `"reasoning"`/`"agent"`), enforcing the
    /// per-meeting `no_external_llm` DLP lock and `compute_mode == "local"`.
    pub fn from_settings_for_task(
        task: &str,
        anthropic_key: String,
        target_language: String,
        no_external_llm: bool,
        model_override: Option<&str>,
    ) -> Self {
        let provider = if no_external_llm || settings::read_compute_mode() == "local" {
            "server".to_string()
        } else if task == "reasoning" || task == "agent" {
            let p = settings::read_agent_provider();
            if p == "copilot_sdk" {
                "server".to_string()
            } else {
                p
            }
        } else {
            settings::read_llm_live_provider()
        };

        match provider.as_str() {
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
                let (key, base, default_model) = settings::read_openai_config();
                let model = model_override
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .unwrap_or(default_model);
                LlmClient::OpenAI(OpenAIClient::new(key, base, model, target_language))
            }
            _ => LlmClient::Anthropic(AnthropicClient::new(anthropic_key, target_language)),
        }
    }

    pub async fn single_json_text(
        &self,
        system: &str,
        user: &str,
        max_tokens: u32,
    ) -> Result<String> {
        match self {
            LlmClient::OpenAI(c) => Ok(c.single_json(system, user, Some(max_tokens), Some(0.15)).await?.0),
            LlmClient::Anthropic(c) => Ok(c.summarize_with_template(user, "executive", "", system).await?.0),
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

    pub async fn summarize_with_template(
        &self,
        transcript: &str,
        template: &str,
        bookmarks: &str,
        notes: &str,
    ) -> Result<(String, Usage)> {
        match self {
            LlmClient::Anthropic(c) => {
                c.summarize_with_template(transcript, template, bookmarks, notes)
                    .await
            }
            LlmClient::OpenAI(c) => {
                c.summarize_with_template(transcript, template, bookmarks, notes)
                    .await
            }
        }
    }

    pub async fn generate_title_and_tags(&self, transcript: &str) -> Result<(String, Vec<String>)> {
        match self {
            LlmClient::Anthropic(c) => c.generate_title_and_tags(transcript).await,
            LlmClient::OpenAI(c) => c.generate_title_and_tags(transcript).await,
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

    pub async fn live_pulse_fallback(
        &self,
        segments: &[AliasedSegment],
        target_language: &str,
        prev_topic: Option<&str>,
        glossary_terms: &[String],
    ) -> Result<ParsedPulse> {
        let system = live_pulse_system(target_language);
        let user = live_pulse_user_prompt(segments, prev_topic, glossary_terms);
        let raw = match self {
            LlmClient::OpenAI(c) => c.single_json(&system, &user, Some(380), Some(0.2)).await?.0,
            LlmClient::Anthropic(c) => c.summarize_with_template(&user, "executive", "", &system).await?.0,
        };
        Ok(parse_live_pulse_json(&raw))
    }

    pub async fn live_rescue_fallback(
        &self,
        mode: &str,
        question: Option<&str>,
        segments: &[AliasedSegment],
        target_language: &str,
        glossary_terms: &[String],
    ) -> Result<ParsedRescue> {
        let system = live_rescue_system(target_language, mode);
        let user = live_rescue_user_prompt(mode, question, segments, glossary_terms);
        let raw = match self {
            LlmClient::OpenAI(c) => c.single_json(&system, &user, Some(420), Some(0.25)).await?.0,
            LlmClient::Anthropic(c) => c.summarize_with_template(&user, "executive", "", &system).await?.0,
        };
        Ok(parse_live_rescue_json(&raw))
    }
}

/// Build a capped `[S1..SN]` alias window over recent final segments plus deterministic `alias -> Uuid` map.
pub fn build_aliased_window(
    segments: &[Segment],
    max_finals: usize,
) -> (Vec<AliasedSegment>, HashMap<String, Uuid>) {
    let finals: Vec<&Segment> = segments
        .iter()
        .rev()
        .filter(|s| s.is_final && (!s.dutch.trim().is_empty() || s.english.as_deref().map(|e| !e.trim().is_empty()).unwrap_or(false)))
        .take(max_finals)
        .collect::<Vec<_>>()
        .into_iter()
        .rev()
        .collect();

    let mut out = Vec::with_capacity(finals.len());
    let mut map = HashMap::with_capacity(finals.len());
    for (idx, seg) in finals.iter().enumerate() {
        let alias = format!("S{}", idx + 1);
        map.insert(alias.clone(), seg.id);
        out.push(AliasedSegment {
            alias,
            speaker: seg.speaker.clone(),
            text: seg.dutch.clone(),
            english: seg.english.clone(),
            is_self: seg.is_self,
            started_at: Some(seg.started_at.to_rfc3339()),
        });
    }
    (out, map)
}

pub fn resolve_aliases(aliases: &[String], map: &HashMap<String, Uuid>) -> Vec<Uuid> {
    let mut out = Vec::new();
    for a in aliases {
        let clean = a.trim().trim_matches(|c| c == '[' || c == ']').to_ascii_uppercase();
        if let Some(&id) = map.get(&clean) {
            if !out.contains(&id) {
                out.push(id);
            }
        }
    }
    out
}

#[derive(Debug, Default, Deserialize)]
pub struct ParsedIdiom {
    #[serde(default)]
    pub term: String,
    #[serde(default)]
    pub explanation: String,
    #[serde(default)]
    pub seg_alias: String,
}

#[derive(Debug, Default, Deserialize)]
pub struct ParsedPulse {
    #[serde(default)]
    pub now_topic: String,
    #[serde(default)]
    pub rolling_2m_digest: String,
    #[serde(default)]
    pub open_question_for_me: Option<String>,
    #[serde(default)]
    pub idiom_notes: Vec<ParsedIdiom>,
    #[serde(default)]
    pub cited_aliases: Vec<String>,
}

#[derive(Debug, Default, Deserialize)]
pub struct ParsedRescue {
    #[serde(default)]
    pub answer: String,
    #[serde(default)]
    pub cited_aliases: Vec<String>,
    #[serde(default)]
    pub source_alias: Option<String>,
}

fn extract_json_object(raw: &str) -> Option<&str> {
    let s = raw.trim();
    if let (Some(start), Some(end)) = (s.find('{'), s.rfind('}')) {
        if end > start {
            return Some(&s[start..=end]);
        }
    }
    None
}

pub fn parse_live_pulse_json(raw: &str) -> ParsedPulse {
    let no_think = strip_think_tags(raw);
    let unfenced = strip_code_fences(&no_think);
    if let Some(cand) = extract_json_object(&unfenced) {
        if let Ok(parsed) = serde_json::from_str::<ParsedPulse>(cand) {
            return parsed;
        }
    }
    ParsedPulse {
        now_topic: "Live conversation".to_string(),
        rolling_2m_digest: unfenced.chars().take(240).collect(),
        ..Default::default()
    }
}

pub fn parse_live_rescue_json(raw: &str) -> ParsedRescue {
    let no_think = strip_think_tags(raw);
    let unfenced = strip_code_fences(&no_think);
    if let Some(cand) = extract_json_object(&unfenced) {
        if let Ok(parsed) = serde_json::from_str::<ParsedRescue>(cand) {
            if !parsed.answer.trim().is_empty() {
                return parsed;
            }
        }
    }
    ParsedRescue {
        answer: unfenced.trim().to_string(),
        cited_aliases: vec![],
        source_alias: None,
    }
}

fn live_pulse_system(target: &str) -> String {
    format!(
        "Output ONLY valid JSON in {target} summarizing the live meeting right now:\n\
{{\"now_topic\":\"3-6 word topic\",\"rolling_2m_digest\":\"1-2 crisp sentences\",\"open_question_for_me\":null,\"idiom_notes\":[{{\"term\":\"\",\"explanation\":\"\",\"seg_alias\":\"S1\"}}],\"cited_aliases\":[\"S1\"]}}\n\
Cite ONLY provided [S#] aliases. Never invent quotes."
    )
}

fn live_pulse_user_prompt(
    segments: &[AliasedSegment],
    prev_topic: Option<&str>,
    glossary_terms: &[String],
) -> String {
    let mut out = String::new();
    if let Some(t) = prev_topic.filter(|s| !s.trim().is_empty()) {
        out.push_str(&format!("Previous topic: {t}\n"));
    }
    if !glossary_terms.is_empty() {
        out.push_str(&format!("Glossary terms: {}\n", glossary_terms.join(", ")));
    }
    out.push_str("\nRecent transcript:\n");
    for s in segments {
        let spk = s.speaker.as_deref().unwrap_or("Speaker");
        out.push_str(&format!("[{}] {}: {}\n", s.alias, spk, s.text));
    }
    out
}

fn live_rescue_system(target: &str, mode: &str) -> String {
    let task = match mode {
        "catch_up" => "Summarize what happened in the last ~2 minutes in 2-3 crisp sentences.",
        "explain_last" => "Explain/clarify the last utterance (meaning, Dutch idiom, or technical context) in 1-2 crisp sentences.",
        "draft_reply" => "Draft ONE concise, natural reply sentence the user can say next.",
        _ => "Answer the user's question about the meeting in 1-2 direct sentences.",
    };
    format!(
        "{task} Reply in {target}. Output ONLY valid JSON:\n\
{{\"answer\":\"...\",\"cited_aliases\":[\"S1\"],\"source_alias\":\"S1\"}}\n\
Cite ONLY provided [S#] aliases."
    )
}

fn live_rescue_user_prompt(
    mode: &str,
    question: Option<&str>,
    segments: &[AliasedSegment],
    glossary_terms: &[String],
) -> String {
    let mut out = String::new();
    if !glossary_terms.is_empty() {
        out.push_str(&format!("Glossary: {}\n", glossary_terms.join(", ")));
    }
    out.push_str("Transcript:\n");
    for s in segments {
        let spk = s.speaker.as_deref().unwrap_or("Speaker");
        out.push_str(&format!("[{}] {}: {}\n", s.alias, spk, s.text));
    }
    if let Some(q) = question.filter(|s| !s.trim().is_empty()) {
        out.push_str(&format!("\nUser question ({mode}): {q}\n"));
    } else {
        out.push_str(&format!("\nMode: {mode}\n"));
    }
    out
}

/// Normalize any requested summary template ID to one of the 5 supported templates.
pub fn normalize_summary_template(template: Option<&str>) -> &'static str {
    match template.map(|s| s.trim().to_ascii_lowercase()).as_deref() {
        Some("actions") => "actions",
        Some("one_on_one") | Some("1on1") | Some("1:1") => "one_on_one",
        Some("technical") | Some("tech") => "technical",
        Some("followup_email") | Some("email") => "followup_email",
        _ => "executive",
    }
}

/// Strip `<think>...</think>` reasoning blocks emitted by local reasoning LLMs (e.g. Qwen3/DeepSeek).
pub fn strip_think_tags(s: &str) -> String {
    let mut cur = s.to_string();
    while let Some(start) = cur.find("<think>") {
        if let Some(rel_end) = cur[start..].find("</think>") {
            let end = start + rel_end + "</think>".len();
            let mut next = String::with_capacity(cur.len());
            next.push_str(&cur[..start]);
            next.push_str(&cur[end..]);
            cur = next;
        } else {
            // Unclosed `<think>`: keep whatever preceded it if non-empty, else strip just the tag.
            let before = cur[..start].trim();
            if !before.is_empty() {
                cur = before.to_string();
            } else {
                cur = cur[start + "<think>".len()..].to_string();
            }
            break;
        }
    }
    cur
}

fn strip_code_fences(s: &str) -> String {
    let trimmed = s.trim();
    if let Some(rest) = trimmed.strip_prefix("```") {
        // Drop optional language tag on the opening fence line (e.g. ```json\n).
        let body = match rest.find('\n') {
            Some(nl) => &rest[nl + 1..],
            None => rest,
        };
        let body = body.trim();
        let body = body.strip_suffix("```").unwrap_or(body);
        return body.trim().to_string();
    }
    trimmed.to_string()
}

fn sanitize_title(raw: &str) -> String {
    let cleaned = raw
        .trim()
        .trim_matches(|c| matches!(c, '"' | '\'' | '`' | '*' | '#'))
        .trim();
    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let mut out = String::new();
    for ch in collapsed.chars().take(80) {
        out.push(ch);
    }
    out.trim().to_string()
}

fn sanitize_tags(raw_tags: Vec<String>) -> Vec<String> {
    let mut out = Vec::new();
    for t in raw_tags {
        let cleaned = t
            .trim()
            .trim_start_matches('#')
            .trim_matches(|c| matches!(c, '"' | '\'' | '`'))
            .to_ascii_lowercase();
        let slug: String = cleaned
            .split_whitespace()
            .collect::<Vec<_>>()
            .join("-")
            .chars()
            .filter(|c| c.is_alphanumeric() || *c == '-' || *c == '_')
            .take(24)
            .collect();
        let slug = slug.trim_matches('-').to_string();
        if !slug.is_empty() && !out.iter().any(|existing: &String| existing == &slug) {
            out.push(slug);
            if out.len() >= 3 {
                break;
            }
        }
    }
    out
}

#[derive(Deserialize)]
struct TitleTagsPayload {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
}

/// Parse `{ "title": "...", "tags": ["..."] }` from an LLM response, stripping `<think>`
/// blocks and markdown code fences cleanly with a plain-text fallback.
pub fn parse_title_and_tags(raw: &str) -> (String, Vec<String>) {
    let no_think = strip_think_tags(raw);
    let unfenced = strip_code_fences(&no_think);

    // 1. Direct JSON parse or extracted `{ ... }` object.
    let json_candidate = if unfenced.starts_with('{') && unfenced.ends_with('}') {
        Some(unfenced.as_str())
    } else if let (Some(start), Some(end)) = (unfenced.find('{'), unfenced.rfind('}')) {
        if end > start {
            Some(&unfenced[start..=end])
        } else {
            None
        }
    } else {
        None
    };

    if let Some(candidate) = json_candidate {
        if let Ok(parsed) = serde_json::from_str::<TitleTagsPayload>(candidate) {
            if let Some(t) = parsed.title {
                let title = sanitize_title(&t);
                if !title.is_empty() {
                    return (title, sanitize_tags(parsed.tags));
                }
            }
        }
    }

    // 2. Plain-text fallback: first meaningful non-empty line, stripped of labels/markdown.
    for line in unfenced.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty()
            || trimmed.starts_with("```")
            || trimmed == "{"
            || trimmed == "}"
        {
            continue;
        }
        let stripped = trimmed
            .strip_prefix("Title:")
            .or_else(|| trimmed.strip_prefix("title:"))
            .or_else(|| trimmed.strip_prefix("TITLE:"))
            .unwrap_or(trimmed)
            .trim_start_matches(|c| matches!(c, '#' | '-' | '*' | '•' | ' '))
            .trim();
        let words: Vec<&str> = stripped.split_whitespace().take(8).collect();
        let candidate = sanitize_title(&words.join(" "));
        if !candidate.is_empty() {
            return (candidate, vec![]);
        }
    }

    (String::new(), vec![])
}

pub(crate) fn title_tags_system(target: &str) -> String {
    format!(
        "You generate a concise meeting title and topic tags from a meeting transcript.\n\
Output ONLY valid JSON matching this exact schema:\n\
{{\"title\": \"3 to 6 Word Title\", \"tags\": [\"tag1\", \"tag2\"]}}\n\
Rules:\n\
- Write the title in {target}: 3 to 6 words, specific to the main subject discussed (never generic like \"Meeting\" or dates/timestamps).\n\
- Provide 2 to 3 concise lowercase topic tags (single words or hyphenated, no # prefix).\n\
- Output ONLY the raw JSON object. No markdown fences, no commentary, no extra text."
    )
}

pub(crate) fn title_tags_user_prompt(transcript: &str) -> String {
    let trimmed = transcript.trim();
    let char_count = trimmed.chars().count();
    let excerpt = if char_count > 5_200 {
        let head: String = trimmed.chars().take(3_400).collect();
        let tail: String = trimmed
            .chars()
            .skip(char_count.saturating_sub(1_600))
            .collect();
        format!("{head}\n\n[...]\n\n{tail}")
    } else {
        trimmed.to_string()
    };
    format!("Transcript:\n\n{excerpt}\n\nReturn the JSON title and tags now.")
}

pub(crate) fn summary_system_for_template(target: &str, template: &str) -> String {
    let common = format!(
        "You summarize meeting transcripts in {target}. The transcript is live speech-to-text \
and may be in any language — translate and synthesize everything cleanly into {target}. \
Keep all specific names, numbers, dates, decisions, and commitments accurate. Never invent \
facts not supported by the transcript or user notes.\n\
If `[BOOKMARKED MOMENTS]` or `[USER NOTES]` appear at the top of the prompt, treat them as \
highest-priority anchors and make sure every starred point and note is clearly reflected.\n\
Format using clean Markdown (`##` headings, `- ` bullets, `**bold**` for emphasis, and \
`- [ ] **Owner**: concrete task` checkboxes for action items). Do not wrap the response in code fences."
    );

    let structure = match normalize_summary_template(Some(template)) {
        "actions" => {
            "Use this exact structure (concise and scannable):\n\
## Action Items\n\
List every commitment or follow-up as a Markdown checkbox: `- [ ] **Owner**: concrete action (due date if mentioned)`.\n\
## Decisions Made\n\
Bullet every concrete decision agreed upon and brief rationale.\n\
## Open Blockers & Follow-Ups\n\
Bullet unresolved questions, dependencies, or risks."
        }
        "one_on_one" => {
            "Use this exact structure for a 1:1 check-in:\n\
## Highlights & Wins\n\
Key progress, achievements, and positive updates.\n\
## Challenges & Feedback\n\
Roadblocks, concerns, and feedback shared.\n\
## Growth & Support\n\
Career goals, priorities, or help requested.\n\
## Agreed Next Steps\n\
List every follow-up as a Markdown checkbox: `- [ ] **Owner**: next step`."
        }
        "technical" => {
            "Use this exact structure for an engineering/technical discussion:\n\
## Problem & Context\n\
Core technical problem, goal, or incident context.\n\
## Architecture & Technical Decisions\n\
Concrete design choices, preserving exact system names, APIs, metrics, and constraints.\n\
## Trade-offs, Risks & Edge Cases\n\
Key constraints, performance/reliability risks, and alternatives considered.\n\
## Implementation Tasks\n\
List every engineering task as a Markdown checkbox: `- [ ] **Owner**: task`."
        }
        "followup_email" => {
            "Write a clean, ready-to-send follow-up email based on the meeting:\n\
Start with `**Subject:** <concise email subject>` on its own line, followed by a brief \
professional greeting and a 2-3 sentence recap.\n\
Then include:\n\
## Key Decisions & Takeaways\n\
Short, crisp bullet points.\n\
## Next Steps\n\
List each action item as a Markdown checkbox: `- [ ] **Owner**: action (deadline if mentioned)`.\n\
End with a short, warm sign-off."
        }
        _ => {
            "Use this exact structure for an executive meeting summary:\n\
## Overview\n\
A concise 2-4 sentence executive recap of the meeting's purpose and main outcome.\n\
## Key Discussion Points\n\
Thorough bullets covering every important topic and specific facts discussed.\n\
## Decisions\n\
Clear bullet list of decisions made.\n\
## Action Items\n\
List every action item as a Markdown checkbox: `- [ ] **Owner**: concrete task (deadline if mentioned)`.\n\
## Open Questions & Risks\n\
Unresolved items, risks, or topics deferred to later."
        }
    };

    format!("{common}\n\n{structure}")
}

pub(crate) fn build_summary_user_prompt(
    transcript: &str,
    bookmarks: &str,
    notes: &str,
) -> String {
    let mut out = String::new();
    if !bookmarks.trim().is_empty() {
        out.push_str(
            "[BOOKMARKED MOMENTS]\n\
The user starred these moments during the meeting — prioritize and include them clearly:\n",
        );
        out.push_str(bookmarks.trim());
        out.push_str("\n\n");
    }
    if !notes.trim().is_empty() {
        out.push_str(
            "[USER NOTES]\n\
Personal notes captured by the user — incorporate these key points:\n",
        );
        out.push_str(notes.trim());
        out.push_str("\n\n");
    }
    out.push_str("Transcript:\n\n");
    out.push_str(transcript);
    out.push_str("\n\nWrite the summary now.");
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strip_think_removes_blocks() {
        let s = "<think>reasoning here</think>\n{\"title\": \"Sprint Demo\", \"tags\": [\"sprint\"]}";
        assert_eq!(
            strip_think_tags(s).trim(),
            "{\"title\": \"Sprint Demo\", \"tags\": [\"sprint\"]}"
        );
    }

    #[test]
    fn parse_title_and_tags_handles_think_and_fences() {
        let raw = "<think>Let me think...</think>\n```json\n{\"title\": \"Q4 Budget Review\", \"tags\": [\"#Finance\", \"Q4 Planning\", \"finance\", \"extra\", \"fourth\"]}\n```";
        let (title, tags) = parse_title_and_tags(raw);
        assert_eq!(title, "Q4 Budget Review");
        assert_eq!(tags, vec!["finance", "q4-planning", "extra"]);
    }

    #[test]
    fn parse_title_and_tags_plain_text_fallback() {
        let raw = "<think>hmm</think>\nTitle: Weekly Engineering Sync Notes\nSome extra prose";
        let (title, tags) = parse_title_and_tags(raw);
        assert_eq!(title, "Weekly Engineering Sync Notes");
        assert!(tags.is_empty());
    }

    #[test]
    fn summary_prompt_injects_bookmarks_and_notes_at_top() {
        let prompt = build_summary_user_prompt(
            "Alice: Hello",
            "[00:01:10] Alice: Ship Friday",
            "Check budget approval",
        );
        let bm_pos = prompt.find("[BOOKMARKED MOMENTS]").unwrap();
        let notes_pos = prompt.find("[USER NOTES]").unwrap();
        let tr_pos = prompt.find("Transcript:").unwrap();
        assert!(bm_pos < notes_pos && notes_pos < tr_pos);
    }

    #[test]
    fn normalize_summary_template_maps_all_five() {
        assert_eq!(normalize_summary_template(None), "executive");
        assert_eq!(normalize_summary_template(Some("executive")), "executive");
        assert_eq!(normalize_summary_template(Some("actions")), "actions");
        assert_eq!(normalize_summary_template(Some("one_on_one")), "one_on_one");
        assert_eq!(normalize_summary_template(Some("technical")), "technical");
        assert_eq!(
            normalize_summary_template(Some("followup_email")),
            "followup_email"
        );
        assert_eq!(normalize_summary_template(Some("unknown")), "executive");
    }
}
