use std::collections::HashSet;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::state::Meeting;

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
}

/// Lightweight per-segment metadata reader for `list_meetings`: skips `dutch`/`english`
/// text allocations while extracting speaker names and bookmark flags cleanly.
#[derive(Deserialize)]
struct SegmentHeader {
    #[serde(default)]
    speaker: Option<String>,
    #[serde(default)]
    bookmarked: bool,
}

/// Lightweight header-only deserializer for `list_meetings`: skips allocating strings/maps
/// inside `chat`, `summary`, `notes`, and segment transcript text for fast History loading.
#[derive(Deserialize)]
struct MeetingHeader {
    id: Uuid,
    title: String,
    started_at: chrono::DateTime<chrono::Utc>,
    #[serde(default)]
    ended_at: Option<chrono::DateTime<chrono::Utc>>,
    #[serde(default)]
    segments: Vec<SegmentHeader>,
    #[serde(default)]
    tags: Vec<String>,
}

pub fn ensure_dir(dir: &Path) -> Result<()> {
    std::fs::create_dir_all(dir).with_context(|| format!("create dir {dir:?}"))
}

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

pub fn load_meeting(dir: &Path, id: Uuid) -> Result<Meeting> {
    let path = meeting_path(dir, id);
    let bytes = std::fs::read(&path).with_context(|| format!("read {path:?}"))?;
    serde_json::from_slice(&bytes).context("deserialize meeting")
}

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

pub fn list_meetings(dir: &Path) -> Result<Vec<MeetingSummaryRow>> {
    if !dir.exists() {
        return Ok(vec![]);
    }
    let mut rows = Vec::new();
    for entry in std::fs::read_dir(dir).with_context(|| format!("read_dir {dir:?}"))? {
        let entry = entry?;
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let bytes = match std::fs::read(&p) {
            Ok(b) => b,
            Err(err) => {
                tracing::warn!(?err, ?p, "skip unreadable meeting file");
                continue;
            }
        };
        match serde_json::from_slice::<MeetingHeader>(&bytes) {
            Ok(m) => {
                let speakers =
                    collect_unique_speakers(m.segments.iter().map(|s| s.speaker.as_deref()));
                let has_bookmarks = m.segments.iter().any(|s| s.bookmarked);
                rows.push(MeetingSummaryRow {
                    id: m.id,
                    title: m.title,
                    started_at: m.started_at,
                    ended_at: m.ended_at,
                    segment_count: m.segments.len(),
                    tags: m.tags,
                    speakers,
                    has_bookmarks,
                });
            }
            Err(err) => {
                tracing::warn!(?err, ?p, "skip malformed meeting file");
            }
        }
    }
    rows.sort_by(|a, b| b.started_at.cmp(&a.started_at));
    Ok(rows)
}

/// Case-insensitive substring check returning the char offset in `text` (Unicode-safe).
fn find_ci_char_index(text: &str, needle_lower: &str) -> Option<usize> {
    if needle_lower.is_empty() {
        return Some(0);
    }
    // Map each char of `text` to its lowercased sequence so multi-char lowercasing (e.g. 'İ')
    // never causes out-of-bounds byte slicing.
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
        Err(i) => byte_to_char.get(i.saturating_sub(1)).map(|(_, ci)| *ci).unwrap_or(0),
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

fn search_one_meeting(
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

    // Speaker-only filter with empty text query.
    if query_lower.is_empty() {
        let spk = speaker_lower?;
        let mut count = 0usize;
        let mut first_seg: Option<(Uuid, Option<String>, String)> = None;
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
                    ));
                }
            }
        }
        let (matched_segment_id, matched_speaker, snippet) = match first_seg {
            Some((sid, sp, snip)) => (Some(sid), sp, snip),
            None => (None, None, m.title.clone()),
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
        });
    }

    let mut match_count = 0usize;
    let mut best_seg_speaker: Option<(Uuid, Option<String>, String)> = None;
    let mut best_seg_any: Option<(Uuid, Option<String>, String)> = None;
    let mut meta_snippet: Option<String> = None;

    if find_ci_char_index(&m.title, query_lower).is_some() {
        match_count += 1;
        meta_snippet = Some(extract_snippet(&m.title, query_lower, 140));
    }
    for tag in &m.tags {
        if find_ci_char_index(tag, query_lower).is_some() {
            match_count += 1;
            if meta_snippet.is_none() {
                meta_snippet = Some(format!("#{tag}"));
            }
        }
    }
    if !m.notes.trim().is_empty() && find_ci_char_index(&m.notes, query_lower).is_some() {
        match_count += 1;
        if meta_snippet.is_none() {
            meta_snippet = Some(extract_snippet(&m.notes, query_lower, 140));
        }
    }
    if let Some(sum) = m.summary.as_deref() {
        if !sum.trim().is_empty() && find_ci_char_index(sum, query_lower).is_some() {
            match_count += 1;
            if meta_snippet.is_none() {
                meta_snippet = Some(extract_snippet(sum, query_lower, 140));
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
                ));
            } else if best_seg_any.is_none() {
                best_seg_any = Some((
                    seg.id,
                    seg.speaker.clone(),
                    extract_snippet(text, query_lower, 140),
                ));
            }
        }
    }

    if match_count == 0 {
        return None;
    }

    let (matched_segment_id, matched_speaker, snippet) =
        if let Some((sid, sp, snip)) = best_seg_speaker.or(best_seg_any) {
            (Some(sid), sp, snip)
        } else {
            (None, None, meta_snippet.unwrap_or_else(|| m.title.clone()))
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
    })
}

/// Full-text case-insensitive search across all saved meetings (and an optional active live
/// meeting) covering title, tags, notes, summary, and segment transcripts. Returns up to 50 hits.
pub fn search_meetings(
    dir: &Path,
    query: &str,
    speaker: Option<&str>,
    live_meeting: Option<&Meeting>,
) -> Result<Vec<MeetingSearchHit>> {
    const MAX_HITS: usize = 50;
    let query_lower = query.trim().to_lowercase();
    let speaker_lower_owned = speaker
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty());
    let speaker_lower = speaker_lower_owned.as_deref();

    if query_lower.is_empty() && speaker_lower.is_none() {
        return Ok(vec![]);
    }

    let mut hits = Vec::new();
    let mut live_id: Option<Uuid> = None;

    if let Some(live) = live_meeting {
        live_id = Some(live.id);
        if let Some(hit) = search_one_meeting(live, &query_lower, speaker_lower) {
            hits.push(hit);
        }
    }

    if dir.exists() {
        for entry in std::fs::read_dir(dir).with_context(|| format!("read_dir {dir:?}"))? {
            let entry = entry?;
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) != Some("json") {
                continue;
            }
            let bytes = match std::fs::read(&p) {
                Ok(b) => b,
                Err(_) => continue,
            };
            let m = match serde_json::from_slice::<Meeting>(&bytes) {
                Ok(m) => m,
                Err(_) => continue,
            };
            if live_id == Some(m.id) {
                continue;
            }
            if let Some(hit) = search_one_meeting(&m, &query_lower, speaker_lower) {
                hits.push(hit);
            }
        }
    }

    hits.sort_by(|a, b| b.started_at.cmp(&a.started_at));
    hits.truncate(MAX_HITS);
    Ok(hits)
}

fn meeting_path(dir: &Path, id: Uuid) -> PathBuf {
    dir.join(format!("{id}.json"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::state::Segment;
    use chrono::Utc;

    fn make_seg(dutch: &str, english: Option<&str>, speaker: Option<&str>, bookmarked: bool) -> Segment {
        Segment {
            id: Uuid::new_v4(),
            started_at: Utc::now(),
            dutch: dutch.to_string(),
            english: english.map(str::to_string),
            speaker: speaker.map(str::to_string),
            speaker_id: None,
            speaker_profile_id: None,
            speaker_cluster_id: None,
            speaker_color: None,
            speaker_confidence: None,
            channel: Some("sys".into()),
            language: Some("nl".into()),
            is_self: false,
            stable_text: None,
            bookmarked,
            is_final: true,
        }
    }

    #[test]
    fn list_and_search_meetings_extracts_speakers_bookmarks_and_snippets() {
        let dir = std::env::temp_dir().join(format!("otd_test_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        let mut m1 = Meeting::new("Architecture Sync".into());
        m1.tags = vec!["backend".into(), "gpu".into()];
        m1.notes = "Check memory budget before release".into();
        let target_seg = make_seg(
            "We moeten de database migratie vrijdag afronden",
            Some("We need to finish the database migration on Friday"),
            Some("Alice"),
            true,
        );
        let target_seg_id = target_seg.id;
        m1.segments.push(target_seg);
        m1.segments
            .push(make_seg("Akkoord, ik regel dat", Some("Agreed, I will handle that"), Some("Bob"), false));
        m1.segments
            .push(make_seg("Top!", Some("Great!"), Some("alice"), false));
        save_meeting(&dir, &m1).unwrap();

        let rows = list_meetings(&dir).unwrap();
        assert_eq!(rows.len(), 1);
        assert!(rows[0].has_bookmarks);
        assert_eq!(rows[0].speakers, vec!["Alice", "Bob"]);

        // Search English translation
        let hits = search_meetings(&dir, "migration", None, None).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].meeting_id, m1.id);
        assert_eq!(hits[0].matched_segment_id, Some(target_seg_id));
        assert_eq!(hits[0].matched_speaker.as_deref(), Some("Alice"));
        assert!(hits[0].snippet.contains("migration"));

        // Search with speaker filter mismatch
        let none_hits = search_meetings(&dir, "migration", Some("Charlie"), None).unwrap();
        assert!(none_hits.is_empty());

        // Search notes
        let note_hits = search_meetings(&dir, "memory budget", None, None).unwrap();
        assert_eq!(note_hits.len(), 1);
        assert_eq!(note_hits[0].matched_segment_id, None);
        assert!(note_hits[0].snippet.contains("memory budget"));

        // Speaker-only filter
        let spk_hits = search_meetings(&dir, "", Some("bob"), None).unwrap();
        assert_eq!(spk_hits.len(), 1);
        assert_eq!(spk_hits[0].matched_speaker.as_deref(), Some("Bob"));

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn search_handles_unicode_and_caps_at_50_hits() {
        let dir = std::env::temp_dir().join(format!("otd_test_cap_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&dir).unwrap();

        for i in 0..55 {
            let mut m = Meeting::new(format!("Café Roadmap #{i} — İstanbul"));
            m.segments.push(make_seg(
                &format!("Discussie over café strategie nummer {i} met extra context voor snippet"),
                None,
                Some("Speaker"),
                false,
            ));
            save_meeting(&dir, &m).unwrap();
        }

        let hits = search_meetings(&dir, "CAFÉ", None, None).unwrap();
        assert_eq!(hits.len(), 50);
        assert!(hits[0].snippet.to_lowercase().contains("café"));

        let _ = std::fs::remove_dir_all(&dir);
    }
}
