//! Pure-Rust multilingual embedding utilities & SQLite cosine vector search.
//!
//! Uses L2-normalized `f32` vectors stored as little-endian BLOBs in `dutchie.db`
//! (zero C-extension codesigning issues on macOS; `<5 ms` scan on 50K chunks).
//! Supports:
//!   1. Server neural embeddings (`POST /v1/embed`, CPU ONNX, 0 MiB VRAM) stored
//!      under `model = "neural:<name>"`.
//!   2. Deterministic offline multilingual subword+word signed-hash projection
//!      (`model = "local-ngram-v1"`, 384 dims) so hybrid search works on planes,
//!      trains, and offline sessions with zero downloads.
//! Vectors from different `model` tags are NEVER mixed in cosine scoring.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

pub const LOCAL_MODEL_ID: &str = "local-ngram-v1";
pub const LOCAL_EMBED_DIM: usize = 384;

/// Chunk size (chars) for transcript embedding passages.
const CHUNK_TARGET_CHARS: usize = 600;

/// Compute a deterministic, L2-normalized 384-d multilingual subword/word embedding
/// using signed feature hashing (char 3-grams + 4-grams + Unicode word tokens).
/// Works identically for Dutch, English, German, French, and mixed code-switched text.
pub fn embed_local(text: &str) -> Vec<f32> {
    let mut vec = vec![0.0f32; LOCAL_EMBED_DIM];
    let lower = text.trim().to_lowercase();
    if lower.is_empty() {
        return vec;
    }

    for word in lower
        .split(|c: char| !c.is_alphanumeric())
        .filter(|w| !w.is_empty())
    {
        add_hashed_feature(&mut vec, "w", word, 2.0);
        let chars: Vec<char> = word.chars().collect();
        if chars.len() >= 3 {
            let mut buf = String::with_capacity(16);
            for win in chars.windows(3) {
                buf.clear();
                for ch in win {
                    buf.push(*ch);
                }
                add_hashed_feature(&mut vec, "c3", &buf, 0.75);
            }
        }
        if chars.len() >= 4 {
            let mut buf = String::with_capacity(20);
            for win in chars.windows(4) {
                buf.clear();
                for ch in win {
                    buf.push(*ch);
                }
                add_hashed_feature(&mut vec, "c4", &buf, 0.9);
            }
        }
    }

    l2_normalize_in_place(&mut vec);
    vec
}

fn add_hashed_feature(vec: &mut [f32], prefix: &str, token: &str, weight: f32) {
    let mut h1 = DefaultHasher::new();
    prefix.hash(&mut h1);
    token.hash(&mut h1);
    let idx = (h1.finish() as usize) % vec.len();

    let mut h2 = DefaultHasher::new();
    "sign".hash(&mut h2);
    prefix.hash(&mut h2);
    token.hash(&mut h2);
    let sign = if (h2.finish() & 1) == 0 { 1.0 } else { -1.0 };

    vec[idx] += sign * weight;
}

pub fn l2_normalize_in_place(vec: &mut [f32]) {
    let norm_sq: f32 = vec.iter().map(|v| v * v).sum();
    if norm_sq > 1e-12 {
        let inv = 1.0 / norm_sq.sqrt();
        for v in vec.iter_mut() {
            *v *= inv;
        }
    }
}

pub fn normalize_copy(mut vec: Vec<f32>) -> Vec<f32> {
    l2_normalize_in_place(&mut vec);
    vec
}

/// Encode an `f32` vector into little-endian raw bytes for SQLite BLOB storage.
pub fn encode_f32_blob(vec: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vec.len() * 4);
    for &v in vec {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Dot product of two equal-length L2-normalized vectors decoded directly from LE BLOB bytes.
/// Returns `0.0` safely on length mismatch.
#[inline]
pub fn dot_blob_query(blob: &[u8], query: &[f32]) -> f32 {
    if blob.len() != query.len() * 4 {
        return 0.0;
    }
    let mut sum = 0.0f32;
    for (bytes, &q) in blob.chunks_exact(4).zip(query.iter()) {
        let val = f32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        sum += val * q;
    }
    sum
}

/// Build semantic embedding chunks `(chunk_id, source, segment_id, offset_ms, text)`
/// for a meeting (title+summary, slides, and grouped final transcript turns).
pub fn build_meeting_chunks(
    meeting: &crate::state::Meeting,
    slides: &[crate::state::MeetingSlide],
) -> Vec<(String, String, Option<String>, Option<i64>, String)> {
    let mut chunks = Vec::new();
    let mid = meeting.id.to_string();

    let mut header = meeting.title.clone();
    if !meeting.tags.is_empty() {
        header.push_str(" | ");
        header.push_str(&meeting.tags.join(" "));
    }
    if !meeting.notes.trim().is_empty() {
        header.push('\n');
        header.push_str(meeting.notes.trim());
    }
    if let Some(sum) = meeting.summary.as_deref().filter(|s| !s.trim().is_empty()) {
        header.push('\n');
        let trimmed: String = sum.chars().take(1200).collect();
        header.push_str(&trimmed);
    }
    if !header.trim().is_empty() {
        chunks.push((
            format!("{mid}:meta"),
            "summary".to_string(),
            None,
            Some(0),
            header,
        ));
    }

    let mut cur_text = String::new();
    let mut cur_seg_id: Option<String> = None;
    let mut cur_offset: Option<i64> = None;
    let mut chunk_idx = 0usize;

    for seg in meeting.segments.iter().filter(|s| s.is_final) {
        let src = seg.dutch.trim();
        let en = seg.english.as_deref().unwrap_or("").trim();
        if src.is_empty() && en.is_empty() {
            continue;
        }
        let line = if !en.is_empty() && en != src {
            format!(
                "{}: {} ({})",
                seg.speaker.as_deref().unwrap_or("Speaker"),
                src,
                en
            )
        } else {
            format!("{}: {}", seg.speaker.as_deref().unwrap_or("Speaker"), src)
        };

        if !cur_text.is_empty() && cur_text.len() + line.len() + 1 > CHUNK_TARGET_CHARS {
            chunks.push((
                format!("{mid}:t:{chunk_idx}"),
                "transcript".to_string(),
                cur_seg_id.take(),
                cur_offset.take(),
                std::mem::take(&mut cur_text),
            ));
            chunk_idx += 1;
        }
        if cur_seg_id.is_none() {
            cur_seg_id = Some(seg.id.to_string());
            cur_offset = seg
                .offset_ms
                .or_else(|| Some((seg.started_at - meeting.started_at).num_milliseconds().max(0)));
        }
        if !cur_text.is_empty() {
            cur_text.push('\n');
        }
        cur_text.push_str(&line);
    }
    if !cur_text.trim().is_empty() {
        chunks.push((
            format!("{mid}:t:{chunk_idx}"),
            "transcript".to_string(),
            cur_seg_id,
            cur_offset,
            cur_text,
        ));
    }

    for slide in slides {
        let clean = slide.text.trim();
        if clean.is_empty() {
            continue;
        }
        let capped: String = clean.chars().take(1200).collect();
        chunks.push((
            format!("{mid}:sl:{}", slide.id),
            "slide".to_string(),
            None,
            Some(slide.offset_ms),
            capped,
        ));
    }

    chunks
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn local_embeddings_score_related_dutch_english_higher() {
        let q = embed_local("database migratie planning vrijdag");
        let a = embed_local("We moeten de database migratie vrijdag afronden voor release");
        let b = embed_local("Koffie pauze met collega op het dakterras");
        let sa = dot_blob_query(&encode_f32_blob(&a), &q);
        let sb = dot_blob_query(&encode_f32_blob(&b), &q);
        assert!(sa > sb, "expected related {sa} > unrelated {sb}");
        assert!(sa > 0.25);
    }

    #[test]
    fn dot_blob_query_handles_mismatch_safely() {
        let q = vec![1.0f32, 0.0];
        let short_blob = vec![0u8; 4];
        assert_eq!(dot_blob_query(&short_blob, &q), 0.0);
    }
}
