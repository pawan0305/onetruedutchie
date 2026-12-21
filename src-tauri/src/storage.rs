use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::state::Meeting;

#[cfg_attr(not(test), allow(dead_code))]
static TMP_SEQ: AtomicU64 = AtomicU64::new(1);

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeetingSummaryRow {
    pub id: Uuid,
    pub title: String,
    pub started_at: chrono::DateTime<chrono::Utc>,
    pub ended_at: Option<chrono::DateTime<chrono::Utc>>,
    pub segment_count: usize,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub speakers: Vec<String>,
    #[serde(default)]
    pub has_bookmarks: bool,
    #[serde(default)]
    pub duration_ms: Option<i64>,
    #[serde(default)]
    pub has_audio: bool,
    #[serde(default)]
    pub has_slides: bool,
    #[serde(default)]
    pub no_mcp: bool,
    #[serde(default)]
    pub no_external_llm: bool,
    #[serde(default)]
    pub no_external_context: bool,
    #[serde(default)]
    pub polish_state: Option<String>,
    #[serde(default)]
    pub dominant_languages: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MeetingSearchHit {
    pub meeting_id: Uuid,
    pub title: String,
    pub started_at: chrono::DateTime<chrono::Utc>,
    pub tags: Vec<String>,
    pub speakers: Vec<String>,
    pub matched_segment_id: Option<Uuid>,
    pub matched_speaker: Option<String>,
    pub snippet: String,
    pub match_count: usize,
    #[serde(default)]
    pub score: f32,
    #[serde(default = "default_match_source")]
    pub match_source: String,
    #[serde(default)]
    pub offset_ms: Option<i64>,
}

fn default_match_source() -> String {
    "transcript".to_string()
}

#[cfg_attr(not(test), allow(dead_code))]
pub fn ensure_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("create dir {dir:?}"))
}

/// Atomic JSON writer (used for legacy backup compatibility & test fixtures).
#[cfg_attr(not(test), allow(dead_code))]
pub fn save_meeting(dir: &Path, meeting: &Meeting) -> Result<()> {
    ensure_dir(dir)?;
    let path = meeting_path(dir, meeting.id);
    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp = path.with_extension(format!("json.tmp.{}.{seq}", std::process::id()));
    let bytes = serde_json::to_vec(meeting).context("serialize meeting")?;
    std::fs::write(&tmp, &bytes).with_context(|| format!("write {tmp:?}"))?;
    std::fs::rename(&tmp, &path).with_context(|| format!("rename to {path:?}"))?;
    Ok(())
}

#[allow(dead_code)]
pub fn load_meeting(dir: &Path, id: Uuid) -> Result<Meeting> {
    let path = meeting_path(dir, id);
    let bytes = std::fs::read(&path).with_context(|| format!("read {path:?}"))?;
    serde_json::from_slice(&bytes).context("deserialize meeting")
}

#[allow(dead_code)]
pub fn delete_meeting(dir: &Path, id: Uuid) -> Result<()> {
    let path = meeting_path(dir, id);
    if path.exists() {
        std::fs::remove_file(&path).with_context(|| format!("remove {path:?}"))?;
    }
    Ok(())
}

fn collect_unique_speakers<'a, I>(iter: I) -> Vec<String>
where
    I: IntoIterator<Item = Option<&'a str>>,
{
    let mut speakers = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for raw in iter.into_iter().flatten() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let key = trimmed.to_lowercase();
        if seen.insert(key) {
            speakers.push(trimmed.to_string());
        }
    }
    speakers
}

fn find_ci_char_index(text: &str, needle_lower: &str) -> Option<usize> {
    if needle_lower.is_empty() {
        return Some(0);
    }
    let mut lower = String::with_capacity(text.len());
    let mut byte_to_char: Vec<(usize, usize)> = Vec::with_capacity(text.len());
    for (ci, ch) in text.chars().enumerate() {
        let start_b = lower.len();
        for lch in ch.to_lowercase() {
            lower.push(lch);
        }
        byte_to_char.push((start_b, ci));
    }
    let found_b = lower.find(needle_lower)?;
    let char_idx = match byte_to_char.binary_search_by_key(&found_b, |(b, _)| *b) {
        Ok(i) => byte_to_char[i].1,
        Err(i) => byte_to_char
            .get(i.saturating_sub(1))
            .map(|(_, ci)| *ci)
            .unwrap_or(0),
    };
    Some(char_idx)
}

fn extract_snippet(text: &str, needle_lower: &str, max_chars: usize) -> String {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = normalized.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    if chars.len() <= max_chars {
        return normalized;
    }
    let match_pos = find_ci_char_index(&normalized, needle_lower).unwrap_or(0);
    let prefix_window = max_chars / 3;
    let start = match_pos.saturating_sub(prefix_window);
    let end = (start + max_chars).min(chars.len());
    let start = if end == chars.len() {
        end.saturating_sub(max_chars)
    } else {
        start
    };
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    for ch in &chars[start..end] {
        out.push(*ch);
    }
    if end < chars.len() {
        out.push('…');
    }
    out
}

/// In-memory search used for the active live meeting during hybrid SQLite queries.
pub fn search_one_meeting_mem(
    m: &Meeting,
    query_lower: &str,
    speaker_lower: Option<&str>,
) -> Option<MeetingSearchHit> {
    let speakers = collect_unique_speakers(m.segments.iter().map(|s| s.speaker.as_deref()));

    if let Some(spk) = speaker_lower {
        if !speakers.iter().any(|s| s.to_lowercase() == spk) {
            return None;
        }
    }

    if query_lower.is_empty() {
        let spk = speaker_lower?;
        let mut count = 0usize;
        let mut first_seg: Option<(Uuid, Option<String>, String, Option<i64>)> = None;
        for seg in m.segments.iter().filter(|s| s.is_final) {
            let matches_spk = seg
                .speaker
                .as_deref()
                .map(|s| s.trim().to_lowercase() == spk)
                .unwrap_or(false);
            if matches_spk {
                count += 1;
                if first_seg.is_none() {
                    let preview_src = if !seg.dutch.trim().is_empty() {
                        seg.dutch.as_str()
                    } else {
                        seg.english.as_deref().unwrap_or("")
                    };
                    first_seg = Some((
                        seg.id,
                        seg.speaker.clone(),
                        extract_snippet(preview_src, "", 140),
                        seg.offset_ms,
                    ));
                }
            }
        }
        let (matched_segment_id, matched_speaker, snippet, offset_ms) = match first_seg {
            Some(v) => (Some(v.0), v.1, v.2, v.3),
            None => (None, None, m.title.clone(), None),
        };
        return Some(MeetingSearchHit {
            meeting_id: m.id,
            title: m.title.clone(),
            started_at: m.started_at,
            tags: m.tags.clone(),
            speakers,
            matched_segment_id,
            matched_speaker,
            snippet,
            match_count: count.max(1),
            score: 1.0,
            match_source: "transcript".to_string(),
            offset_ms,
        });
    }

    let mut match_count = 0usize;
    let mut best_seg_speaker: Option<(Uuid, Option<String>, String, Option<i64>)> = None;
    let mut best_seg_any: Option<(Uuid, Option<String>, String, Option<i64>)> = None;
    let mut meta_snippet: Option<(String, String)> = None;

    if find_ci_char_index(&m.title, query_lower).is_some() {
        match_count += 1;
        meta_snippet = Some(("title".into(), extract_snippet(&m.title, query_lower, 140)));
    }
    for tag in &m.tags {
        if find_ci_char_index(tag, query_lower).is_some() {
            match_count += 1;
            if meta_snippet.is_none() {
                meta_snippet = Some(("title".into(), format!("#{tag}")));
            }
        }
    }
    if !m.notes.trim().is_empty() && find_ci_char_index(&m.notes, query_lower).is_some() {
        match_count += 1;
        if meta_snippet.is_none() {
            meta_snippet = Some(("notes".into(), extract_snippet(&m.notes, query_lower, 140)));
        }
    }
    if let Some(sum) = m.summary.as_deref() {
        if !sum.trim().is_empty() && find_ci_char_index(sum, query_lower).is_some() {
            match_count += 1;
            if meta_snippet.is_none() {
                meta_snippet = Some(("summary".into(), extract_snippet(sum, query_lower, 140)));
            }
        }
    }

    for seg in m.segments.iter().filter(|s| s.is_final) {
        let hit_text: Option<&str> = if find_ci_char_index(&seg.dutch, query_lower).is_some() {
            Some(seg.dutch.as_str())
        } else if let Some(en) = seg.english.as_deref() {
            if find_ci_char_index(en, query_lower).is_some() {
                Some(en)
            } else {
                None
            }
        } else {
            None
        };

        if let Some(text) = hit_text {
            match_count += 1;
            let spk_matches = speaker_lower
                .map(|sf| {
                    seg.speaker
                        .as_deref()
                        .map(|s| s.trim().to_lowercase() == sf)
                        .unwrap_or(false)
                })
                .unwrap_or(false);
            if spk_matches && best_seg_speaker.is_none() {
                best_seg_speaker = Some((
                    seg.id,
                    seg.speaker.clone(),
                    extract_snippet(text, query_lower, 140),
                    seg.offset_ms,
                ));
            } else if best_seg_any.is_none() {
                best_seg_any = Some((
                    seg.id,
                    seg.speaker.clone(),
                    extract_snippet(text, query_lower, 140),
                    seg.offset_ms,
                ));
            }
        }
    }

    if match_count == 0 {
        return None;
    }

    let (matched_segment_id, matched_speaker, snippet, match_source, offset_ms) =
        if let Some((sid, sp, snip, off)) = best_seg_speaker.or(best_seg_any) {
            (Some(sid), sp, snip, "transcript".to_string(), off)
        } else {
            let (src, snip) = meta_snippet.unwrap_or_else(|| ("title".into(), m.title.clone()));
            (None, None, snip, src, None)
        };

    Some(MeetingSearchHit {
        meeting_id: m.id,
        title: m.title.clone(),
        started_at: m.started_at,
        tags: m.tags.clone(),
        speakers,
        matched_segment_id,
        matched_speaker,
        snippet,
        match_count,
        score: 1.0,
        match_source,
        offset_ms,
    })
}

fn meeting_path(dir: &Path, id: Uuid) -> PathBuf {
    dir.join(format!("{id}.json"))
}
