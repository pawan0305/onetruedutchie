//! SQLite (WAL + FTS5 + vector BLOBs) storage engine for OneTrueDutchie v2.0.
//!
//! Guarantees:
//! - Lossless one-shot migration from v1 `meetings/*.json` with read-only backup
//!   at `meetings_backup_v1/` and exact meeting + segment count verification.
//! - Immutable `draft_segments` + mutable `segments` overlay preserving `user_edited`
//!   and `manual_speaker_lock` across post-call studio polish passes.
//! - Per-template summary cache (`summaries(meeting_id, template)` PK).
//! - Read-only connection helper (`open_read_only`) for the embedded MCP server.
//! - Hybrid FTS5 BM25 + normalized f32 cosine vector search with RRF fusion.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{anyhow, Context, Result};
use chrono::{DateTime, Utc};
use parking_lot::Mutex;
use rusqlite::{params, Connection, OpenFlags, OptionalExtension};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::embeddings;
use crate::state::{
    AgentCitation, ChatMessage, ContextFolderInfo, ContextPack, DictationRecord,
    DossierMeetingRef, Meeting, MeetingBeat, MeetingCost, MeetingSlide, Segment, SpeakerDossier,
    SummaryRecord, UnknownSpeakerCluster, WordConfidence,
};
use crate::storage::{MeetingSearchHit, MeetingSummaryRow};

const SCHEMA_VERSION: i32 = 5;
const MAX_DICTATION_ROWS: i64 = 50;

#[derive(Debug, Clone)]
pub struct ContextDocRecord {
    pub doc_id: String,
    pub folder_path: String,
    pub file_path: String,
    pub title: String,
    pub content: String,
    pub mtime_unix: i64,
    pub indexed_at: String,
}

#[derive(Debug, Clone)]
pub struct ContextDocChunkRow {
    pub chunk_id: String,
    pub doc_id: String,
    pub folder_path: String,
    pub model: String,
    pub text: String,
    pub vec: Vec<f32>,
}

#[derive(Debug, Clone)]
pub struct ContextDocHit {
    pub doc_id: String,
    pub file_path: String,
    pub title: String,
    pub snippet: String,
    pub score: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PolishQueueItem {
    pub meeting_id: Uuid,
    pub priority: i32,
    pub state: String,
    pub attempts: i32,
    pub last_error: Option<String>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StoredPolishRevision {
    pub meeting_id: Uuid,
    pub engine: String,
    pub diarize_engine: String,
    pub segments: Vec<Segment>,
    pub clusters: Vec<UnknownSpeakerCluster>,
    pub beats: Vec<MeetingBeat>,
    pub created_at: DateTime<Utc>,
}

pub struct Database {
    db_path: PathBuf,
    writer: Mutex<Connection>,
}

impl Database {
    #[allow(dead_code)]
    pub fn db_path(&self) -> &Path {
        &self.db_path
    }

    /// Open (or create) `{data_dir}/dutchie.db`, apply schema, and losslessly migrate
    /// any legacy v1 `{data_dir}/meetings/*.json` files when the DB has not been migrated yet.
    pub fn open_and_migrate(data_dir: &Path) -> Result<Arc<Self>> {
        std::fs::create_dir_all(data_dir)
            .with_context(|| format!("create data dir {data_dir:?}"))?;
        let db_path = data_dir.join("dutchie.db");
        let conn = open_rw_connection(&db_path)?;
        init_schema(&conn)?;

        let db = Arc::new(Self {
            db_path,
            writer: Mutex::new(conn),
        });

        let legacy_dir = data_dir.join("meetings");
        if legacy_dir.exists() && !db.is_migration_done()? {
            let backup_dir = data_dir.join("meetings_backup_v1");
            match db.migrate_legacy_json_dir(&legacy_dir, &backup_dir) {
                Ok((m_cnt, s_cnt)) => {
                    tracing::info!(
                        meetings = m_cnt,
                        segments = s_cnt,
                        "migrated legacy v1 JSON meetings into SQLite"
                    );
                }
                Err(err) => {
                    tracing::error!(?err, "legacy JSON migration failed; keeping originals intact");
                    return Err(err);
                }
            }
        }
        Ok(db)
    }

    /// Open an isolated SQLite database at a specific path (useful for tests & migration dry runs).
    #[allow(dead_code)]
    pub fn open_at(db_path: &Path) -> Result<Arc<Self>> {
        if let Some(parent) = db_path.parent() {
            std::fs::create_dir_all(parent)?;
        }
        let conn = open_rw_connection(db_path)?;
        init_schema(&conn)?;
        Ok(Arc::new(Self {
            db_path: db_path.to_path_buf(),
            writer: Mutex::new(conn),
        }))
    }

    /// Open a separate read-only WAL connection for the sovereign MCP server.
    pub fn open_read_only(&self) -> Result<Connection> {
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(&self.db_path, flags)
            .with_context(|| format!("open read-only db {:?}", self.db_path))?;
        conn.busy_timeout(Duration::from_secs(3))?;
        Ok(conn)
    }

    fn is_migration_done(&self) -> Result<bool> {
        let conn = self.writer.lock();
        let val: Option<String> = conn
            .query_row(
                "SELECT value FROM kv_meta WHERE key = 'v1_json_migrated'",
                [],
                |r| r.get(0),
            )
            .optional()?;
        Ok(val.as_deref() == Some("1"))
    }

    /// Idempotent, transactional migration with backup copy & exact meeting+segment verification.
    pub fn migrate_legacy_json_dir(
        &self,
        legacy_dir: &Path,
        backup_dir: &Path,
    ) -> Result<(usize, usize)> {
        let mut json_files = Vec::new();
        for entry in std::fs::read_dir(legacy_dir)
            .with_context(|| format!("read_dir {legacy_dir:?}"))?
        {
            let entry = entry?;
            let path = entry.path();
            if path.extension().and_then(|e| e.to_str()) == Some("json") {
                json_files.push(path);
            }
        }

        // 1. Copy every JSON file into backup_dir before touching DB (skip if already backed up).
        if !json_files.is_empty() && !backup_dir.exists() {
            std::fs::create_dir_all(backup_dir)
                .with_context(|| format!("create backup dir {backup_dir:?}"))?;
            for src in &json_files {
                if let Some(name) = src.file_name() {
                    let dst = backup_dir.join(name);
                    if !dst.exists() {
                        std::fs::copy(src, &dst)
                            .with_context(|| format!("backup {src:?} -> {dst:?}"))?;
                    }
                }
            }
        }

        let mut parsed_meetings: Vec<Meeting> = Vec::with_capacity(json_files.len());
        let mut expected_segments = 0usize;
        for path in &json_files {
            let bytes = match std::fs::read(path) {
                Ok(b) => b,
                Err(err) => {
                    tracing::warn!(?err, ?path, "skip unreadable legacy meeting");
                    continue;
                }
            };
            match serde_json::from_slice::<Meeting>(&bytes) {
                Ok(m) => {
                    expected_segments += m.segments.len();
                    parsed_meetings.push(m);
                }
                Err(err) => {
                    tracing::warn!(?err, ?path, "skip malformed legacy meeting");
                }
            }
        }

        let expected_meetings = parsed_meetings.len();
        let mut conn = self.writer.lock();
        let tx = conn.transaction().context("begin migration tx")?;
        for m in &parsed_meetings {
            upsert_meeting_tx(&tx, m, true)?;
        }

        let actual_meetings: i64 = tx.query_row("SELECT COUNT(*) FROM meetings", [], |r| r.get(0))?;
        let actual_segments: i64 = tx.query_row("SELECT COUNT(*) FROM segments", [], |r| r.get(0))?;
        if (actual_meetings as usize) < expected_meetings
            || (actual_segments as usize) < expected_segments
        {
            return Err(anyhow!(
                "migration count mismatch: expected {expected_meetings} meetings/{expected_segments} segs, got {actual_meetings}/{actual_segments}"
            ));
        }

        tx.execute(
            "INSERT INTO kv_meta (key, value) VALUES ('v1_json_migrated', '1')
             ON CONFLICT(key) DO UPDATE SET value = '1'",
            [],
        )?;
        tx.commit().context("commit migration tx")?;

        Ok((expected_meetings, expected_segments))
    }

    pub fn save_meeting(&self, meeting: &Meeting) -> Result<()> {
        let mut conn = self.writer.lock();
        let tx = conn.transaction().context("begin save_meeting tx")?;
        upsert_meeting_tx(&tx, meeting, false)?;
        tx.commit().context("commit save_meeting tx")?;
        Ok(())
    }

    pub fn load_meeting(&self, id: Uuid) -> Result<Meeting> {
        let conn = self.writer.lock();
        load_meeting_from_conn(&conn, id)
    }

    pub fn delete_meeting(&self, id: Uuid) -> Result<()> {
        let mid = id.to_string();
        let mut conn = self.writer.lock();
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM meetings_fts WHERE meeting_id = ?1", [&mid])?;
        tx.execute("DELETE FROM embeddings WHERE meeting_id = ?1", [&mid])?;
        tx.execute("DELETE FROM polish_queue WHERE meeting_id = ?1", [&mid])?;
        tx.execute("DELETE FROM polish_revisions WHERE meeting_id = ?1", [&mid])?;
        tx.execute("DELETE FROM meetings WHERE id = ?1", [&mid])?;
        tx.commit()?;
        Ok(())
    }

    /// Atomically merge `source` into `target` in a single SQLite transaction:
    /// - Re-parents `draft_segments`, `slides`, and `beats` BEFORE deleting `source`.
    /// - Unions `segments` (sorted chronologically, deduped, `offset_ms` recomputed),
    ///   `notes`, `tags`, `attendees`, `speaker_names`, `chat`, and `cost`.
    /// - Clears stale cached `summaries` rows on both meetings so summary resets cleanly.
    /// - Rewrites copied slide thumbnail paths and clears stale embeddings for reindex.
    pub fn merge_meetings_tx(
        &self,
        source: Uuid,
        target: Uuid,
        slide_path_rewrites: &[(String, String)],
        adopted_audio: bool,
    ) -> Result<Meeting> {
        if source == target {
            return Err(anyhow!("cannot merge a meeting into itself"));
        }
        let src_id = source.to_string();
        let tgt_id = target.to_string();
        let mut conn = self.writer.lock();
        let tx = conn.transaction().context("begin merge_meetings tx")?;

        let src = load_meeting_from_conn(&tx, source)?;
        let mut tgt = load_meeting_from_conn(&tx, target)?;
        let old_tgt_start = tgt.started_at;
        let old_src_start = src.started_at;
        let new_start = old_src_start.min(old_tgt_start);
        let tgt_shift_ms = (old_tgt_start - new_start).num_milliseconds().max(0);
        let src_shift_ms = (old_src_start - new_start).num_milliseconds().max(0);

        tgt.started_at = new_start;
        tgt.ended_at = match (tgt.ended_at, src.ended_at) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) => Some(a),
            (None, Some(b)) => Some(b),
            (None, None) => None,
        };

        // Union & dedup segments by UUID, sort chronologically, recompute offset_ms.
        let mut seen_segs: HashSet<Uuid> = tgt.segments.iter().map(|s| s.id).collect();
        for seg in src.segments {
            if seen_segs.insert(seg.id) {
                tgt.segments.push(seg);
            }
        }
        tgt.segments.sort_by(|a, b| a.started_at.cmp(&b.started_at));
        for seg in &mut tgt.segments {
            seg.offset_ms = Some((seg.started_at - new_start).num_milliseconds().max(0));
        }

        // Union chat messages chronologically.
        tgt.chat.extend(src.chat);
        tgt.chat.sort_by(|a, b| a.at.cmp(&b.at));

        // Union notes, tags, attendees, speaker_names, cost.
        if !src.notes.trim().is_empty() {
            if tgt.notes.trim().is_empty() {
                tgt.notes = src.notes;
            } else {
                tgt.notes.push_str("\n\n---\n\n");
                tgt.notes.push_str(&src.notes);
            }
        }
        for t in src.tags {
            if !tgt.tags.iter().any(|x| x.eq_ignore_ascii_case(&t)) {
                tgt.tags.push(t);
            }
        }
        for a in src.attendees {
            if !tgt.attendees.iter().any(|x| x.eq_ignore_ascii_case(&a)) {
                tgt.attendees.push(a);
            }
        }
        for (k, v) in src.speaker_names {
            tgt.speaker_names.entry(k).or_insert(v);
        }
        tgt.cost.deepgram_audio_secs += src.cost.deepgram_audio_secs;
        tgt.cost.anthropic_input_tokens += src.cost.anthropic_input_tokens;
        tgt.cost.anthropic_output_tokens += src.cost.anthropic_output_tokens;
        tgt.cost.anthropic_cache_read_tokens += src.cost.anthropic_cache_read_tokens;

        // Union beats (chapters) with shifted start_ms & target meeting_id.
        for b in &mut tgt.beats {
            b.start_ms = b.start_ms.saturating_add(tgt_shift_ms);
        }
        let mut seen_beats: HashSet<String> = tgt.beats.iter().map(|b| b.id.clone()).collect();
        for mut b in src.beats {
            if seen_beats.insert(b.id.clone()) {
                b.meeting_id = target;
                b.start_ms = b.start_ms.saturating_add(src_shift_ms);
                tgt.beats.push(b);
            }
        }
        tgt.beats.sort_by_key(|b| b.start_ms);

        // Adopt source audio when target has none.
        if adopted_audio {
            tgt.has_audio = true;
            if tgt.audio_duration_ms.is_none() {
                tgt.audio_duration_ms = src.audio_duration_ms;
            }
        }

        // Preserve strictest privacy flags across merged meetings.
        tgt.no_mcp = tgt.no_mcp || src.no_mcp;
        tgt.no_external_llm = tgt.no_external_llm || src.no_external_llm;
        tgt.no_external_context = tgt.no_external_context || src.no_external_context;

        // Clear stale summaries on both target and source.
        tgt.summary = None;
        tgt.summary_updated_at = None;
        tgt.summary_template = None;
        tgt.summaries_by_template.clear();

        // Re-parent immutable `draft_segments` and `slides` BEFORE deleting `source`!
        tx.execute(
            "UPDATE draft_segments SET meeting_id = ?1 WHERE meeting_id = ?2",
            params![tgt_id, src_id],
        )?;
        if tgt_shift_ms > 0 {
            tx.execute(
                "UPDATE slides SET offset_ms = offset_ms + ?1 WHERE meeting_id = ?2",
                params![tgt_shift_ms, tgt_id],
            )?;
        }
        tx.execute(
            "UPDATE slides SET meeting_id = ?1, offset_ms = offset_ms + ?2 WHERE meeting_id = ?3",
            params![tgt_id, src_shift_ms, src_id],
        )?;
        for (old_p, new_p) in slide_path_rewrites {
            tx.execute(
                "UPDATE slides SET thumb_path = ?1 WHERE meeting_id = ?2 AND thumb_path = ?3",
                params![new_p, tgt_id, old_p],
            )?;
        }

        // Remove stale summaries, embeddings, queues, and finally source meeting row.
        tx.execute("DELETE FROM summaries WHERE meeting_id IN (?1, ?2)", params![tgt_id, src_id])?;
        tx.execute("DELETE FROM meetings_fts WHERE meeting_id IN (?1, ?2)", params![tgt_id, src_id])?;
        tx.execute("DELETE FROM embeddings WHERE meeting_id IN (?1, ?2)", params![tgt_id, src_id])?;
        tx.execute("DELETE FROM polish_queue WHERE meeting_id = ?1", [&src_id])?;
        tx.execute("DELETE FROM polish_revisions WHERE meeting_id = ?1", [&src_id])?;
        tx.execute("DELETE FROM context_packs WHERE meeting_id = ?1", [&src_id])?;
        tx.execute("DELETE FROM meetings WHERE id = ?1", [&src_id])?;

        // Persist merged target meeting (also updates `has_slides`, `segment_count`, and rebuilds FTS5).
        upsert_meeting_tx(&tx, &tgt, false)?;
        tx.commit().context("commit merge_meetings tx")?;
        Ok(tgt)
    }

    pub fn list_meetings(&self) -> Result<Vec<MeetingSummaryRow>> {
        let conn = self.writer.lock();
        list_meetings_from_conn(&conn, false)
    }

    pub fn list_recent_meetings_for_mcp(&self, limit: usize) -> Result<Vec<MeetingSummaryRow>> {
        let conn = self.open_read_only()?;
        let mut rows = list_meetings_from_conn(&conn, true)?;
        rows.truncate(limit.clamp(1, 100));
        Ok(rows)
    }

    pub fn set_no_mcp(&self, id: Uuid, no_mcp: bool) -> Result<bool> {
        let conn = self.writer.lock();
        let updated = conn.execute(
            "UPDATE meetings SET no_mcp = ?1 WHERE id = ?2",
            params![if no_mcp { 1 } else { 0 }, id.to_string()],
        )?;
        if updated == 0 {
            return Err(anyhow!("meeting not found"));
        }
        Ok(no_mcp)
    }

    pub fn set_privacy_flags(
        &self,
        id: Uuid,
        no_external_llm: Option<bool>,
        no_external_context: Option<bool>,
        no_mcp: Option<bool>,
    ) -> Result<(bool, bool, bool)> {
        let mid = id.to_string();
        let conn = self.writer.lock();
        let (mut llm, mut ctx, mut mcp): (i64, i64, i64) = conn
            .query_row(
                "SELECT no_external_llm, no_external_context, no_mcp FROM meetings WHERE id = ?1",
                [&mid],
                |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
            )
            .with_context(|| format!("meeting {id} not found"))?;
        if let Some(v) = no_external_llm {
            llm = if v { 1 } else { 0 };
        }
        if let Some(v) = no_external_context {
            ctx = if v { 1 } else { 0 };
        }
        if let Some(v) = no_mcp {
            mcp = if v { 1 } else { 0 };
        }
        conn.execute(
            "UPDATE meetings SET no_external_llm = ?1, no_external_context = ?2, no_mcp = ?3 WHERE id = ?4",
            params![llm, ctx, mcp, mid],
        )?;
        Ok((llm != 0, ctx != 0, mcp != 0))
    }

    // ------- v2.1 context packs & local context docs -------

    pub fn save_context_pack(&self, pack: &ContextPack) -> Result<()> {
        let mid = pack.meeting_id.to_string();
        let terms_json = serde_json::to_string(&pack.terms).unwrap_or_else(|_| "[]".into());
        let people_json = serde_json::to_string(&pack.people).unwrap_or_else(|_| "[]".into());
        let sources_json = serde_json::to_string(&pack.sources).unwrap_or_else(|_| "[]".into());
        let conn = self.writer.lock();
        conn.execute(
            "INSERT INTO context_packs (meeting_id, terms_json, people_json, brief_md, sources_json, created_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6)
             ON CONFLICT(meeting_id) DO UPDATE SET
               terms_json = excluded.terms_json,
               people_json = excluded.people_json,
               brief_md = excluded.brief_md,
               sources_json = excluded.sources_json,
               created_at = excluded.created_at",
            params![
                mid,
                terms_json,
                people_json,
                pack.brief_md,
                sources_json,
                pack.created_at.to_rfc3339()
            ],
        )?;
        Ok(())
    }

    pub fn load_context_pack(&self, meeting_id: Uuid) -> Result<Option<ContextPack>> {
        let conn = self.open_read_only()?;
        let row = conn
            .query_row(
                "SELECT terms_json, people_json, brief_md, sources_json, created_at
                 FROM context_packs WHERE meeting_id = ?1",
                [meeting_id.to_string()],
                |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                        r.get::<_, String>(4)?,
                    ))
                },
            )
            .optional()?;
        Ok(row.map(|(terms_j, people_j, brief_md, sources_j, created_s)| ContextPack {
            meeting_id,
            terms: serde_json::from_str(&terms_j).unwrap_or_default(),
            people: serde_json::from_str(&people_j).unwrap_or_default(),
            brief_md,
            sources: serde_json::from_str::<Vec<AgentCitation>>(&sources_j).unwrap_or_default(),
            created_at: parse_dt(&created_s),
        }))
    }

    pub fn replace_folder_docs(
        &self,
        folder_path: &str,
        docs: &[ContextDocRecord],
        chunks: &[ContextDocChunkRow],
    ) -> Result<(usize, usize)> {
        let mut conn = self.writer.lock();
        let tx = conn.transaction().context("begin replace_folder_docs tx")?;
        tx.execute("DELETE FROM context_docs_fts WHERE folder_path = ?1", [folder_path])?;
        tx.execute("DELETE FROM context_doc_embeddings WHERE folder_path = ?1", [folder_path])?;
        tx.execute("DELETE FROM context_docs WHERE folder_path = ?1", [folder_path])?;

        {
            let mut ins_doc = tx.prepare_cached(
                "INSERT INTO context_docs (doc_id, folder_path, file_path, title, content, mtime_unix, indexed_at)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            let mut ins_fts = tx.prepare_cached(
                "INSERT INTO context_docs_fts (doc_id, folder_path, title, content)
                 VALUES (?1, ?2, ?3, ?4)",
            )?;
            for d in docs {
                ins_doc.execute(params![
                    d.doc_id,
                    d.folder_path,
                    d.file_path,
                    d.title,
                    d.content,
                    d.mtime_unix,
                    d.indexed_at,
                ])?;
                ins_fts.execute(params![d.doc_id, d.folder_path, d.title, d.content])?;
            }
        }
        {
            let mut ins_emb = tx.prepare_cached(
                "INSERT INTO context_doc_embeddings (chunk_id, doc_id, folder_path, model, dim, text, vec_blob)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
            )?;
            for c in chunks {
                let blob = embeddings::encode_f32_blob(&c.vec);
                ins_emb.execute(params![
                    c.chunk_id,
                    c.doc_id,
                    c.folder_path,
                    c.model,
                    c.vec.len() as i64,
                    c.text,
                    blob,
                ])?;
            }
        }
        tx.commit().context("commit replace_folder_docs tx")?;
        Ok((docs.len(), chunks.len()))
    }

    pub fn remove_folder_docs(&self, folder_path: &str) -> Result<()> {
        let mut conn = self.writer.lock();
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM context_docs_fts WHERE folder_path = ?1", [folder_path])?;
        tx.execute("DELETE FROM context_doc_embeddings WHERE folder_path = ?1", [folder_path])?;
        tx.execute("DELETE FROM context_docs WHERE folder_path = ?1", [folder_path])?;
        tx.commit()?;
        Ok(())
    }

    pub fn context_folder_stats(&self, folders: &[String]) -> Result<Vec<ContextFolderInfo>> {
        let conn = self.open_read_only()?;
        let mut out = Vec::with_capacity(folders.len());
        for path in folders {
            let (doc_count, last_indexed_at): (i64, Option<String>) = conn
                .query_row(
                    "SELECT COUNT(*), MAX(indexed_at) FROM context_docs WHERE folder_path = ?1",
                    [path],
                    |r| Ok((r.get(0)?, r.get(1)?)),
                )
                .unwrap_or((0, None));
            let chunk_count: i64 = conn
                .query_row(
                    "SELECT COUNT(*) FROM context_doc_embeddings WHERE folder_path = ?1",
                    [path],
                    |r| r.get(0),
                )
                .unwrap_or(0);
            out.push(ContextFolderInfo {
                path: path.clone(),
                doc_count: doc_count as usize,
                chunk_count: chunk_count as usize,
                last_indexed_at,
            });
        }
        Ok(out)
    }

    // ------- v2.2 Dutchie Flow dictations (capped to latest 50 rows) -------

    pub fn save_dictation(&self, rec: &DictationRecord) -> Result<()> {
        let mut conn = self.writer.lock();
        let tx = conn.transaction().context("begin save_dictation tx")?;
        tx.execute(
            "INSERT INTO dictations (
                id, created_at, mode, raw_text, text, language, app_name, app_bundle,
                duration_ms, latency_ms, pasted, during_meeting, stt_engine
             ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13)
             ON CONFLICT(id) DO UPDATE SET
                text = excluded.text,
                raw_text = excluded.raw_text,
                pasted = excluded.pasted,
                latency_ms = excluded.latency_ms",
            params![
                rec.id,
                rec.created_at,
                rec.mode,
                rec.raw_text,
                rec.text,
                rec.language,
                rec.app_name,
                rec.app_bundle,
                rec.duration_ms,
                rec.latency_ms,
                if rec.pasted { 1 } else { 0 },
                if rec.during_meeting { 1 } else { 0 },
                rec.stt_engine,
            ],
        )?;
        tx.execute(
            "DELETE FROM dictations WHERE id NOT IN (
                SELECT id FROM dictations ORDER BY created_at DESC LIMIT ?1
             )",
            [MAX_DICTATION_ROWS],
        )?;
        tx.commit().context("commit save_dictation tx")?;
        Ok(())
    }

    pub fn list_dictations(&self, limit: usize) -> Result<Vec<DictationRecord>> {
        let conn = self.open_read_only()?;
        let cap = limit.clamp(1, 50) as i64;
        let mut stmt = conn.prepare(
            "SELECT id, created_at, mode, raw_text, text, language, app_name, app_bundle,
                    duration_ms, latency_ms, pasted, during_meeting, stt_engine
             FROM dictations ORDER BY created_at DESC LIMIT ?1",
        )?;
        let rows = stmt.query_map([cap], |r| {
            Ok(DictationRecord {
                id: r.get(0)?,
                created_at: r.get(1)?,
                mode: r.get(2)?,
                raw_text: r.get(3)?,
                text: r.get(4)?,
                language: r.get(5)?,
                app_name: r.get(6)?,
                app_bundle: r.get(7)?,
                duration_ms: r.get(8)?,
                latency_ms: r.get(9)?,
                pasted: r.get::<_, i64>(10)? != 0,
                during_meeting: r.get::<_, i64>(11)? != 0,
                stt_engine: r.get(12)?,
            })
        })?;
        let mut out = Vec::new();
        for r in rows {
            out.push(r?);
        }
        Ok(out)
    }

    pub fn get_dictation(&self, id: &str) -> Result<Option<DictationRecord>> {
        let conn = self.open_read_only()?;
        let row = conn
            .query_row(
                "SELECT id, created_at, mode, raw_text, text, language, app_name, app_bundle,
                        duration_ms, latency_ms, pasted, during_meeting, stt_engine
                 FROM dictations WHERE id = ?1",
                [id],
                |r| {
                    Ok(DictationRecord {
                        id: r.get(0)?,
                        created_at: r.get(1)?,
                        mode: r.get(2)?,
                        raw_text: r.get(3)?,
                        text: r.get(4)?,
                        language: r.get(5)?,
                        app_name: r.get(6)?,
                        app_bundle: r.get(7)?,
                        duration_ms: r.get(8)?,
                        latency_ms: r.get(9)?,
                        pasted: r.get::<_, i64>(10)? != 0,
                        during_meeting: r.get::<_, i64>(11)? != 0,
                        stt_engine: r.get(12)?,
                    })
                },
            )
            .optional()?;
        Ok(row)
    }

    pub fn delete_dictation(&self, id: &str) -> Result<()> {
        let conn = self.writer.lock();
        conn.execute("DELETE FROM dictations WHERE id = ?1", [id])?;
        Ok(())
    }

    pub fn clear_dictations(&self) -> Result<()> {
        let conn = self.writer.lock();
        conn.execute("DELETE FROM dictations", [])?;
        Ok(())
    }

    pub fn search_context_docs(&self, query: &str, limit: usize) -> Result<Vec<ContextDocHit>> {
        let q = query.trim();
        if q.is_empty() {
            return Ok(vec![]);
        }
        let max_hits = limit.clamp(1, 30);
        let conn = self.open_read_only()?;
        let mut hit_map: HashMap<String, ContextDocHit> = HashMap::new();
        let mut score_map: HashMap<String, f32> = HashMap::new();
        let q_lower = q.to_lowercase();

        // 1. FTS5 BM25
        let fts_q = build_fts_query(q);
        if !fts_q.is_empty() {
            if let Ok(mut stmt) = conn.prepare(
                "SELECT f.doc_id, d.file_path, d.title, d.content, bm25(context_docs_fts) AS rank
                 FROM context_docs_fts f
                 JOIN context_docs d ON d.doc_id = f.doc_id
                 WHERE context_docs_fts MATCH ?1
                 ORDER BY rank ASC
                 LIMIT 40",
            ) {
                if let Ok(rows) = stmt.query_map([&fts_q], |r| {
                    Ok((
                        r.get::<_, String>(0)?,
                        r.get::<_, String>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, String>(3)?,
                    ))
                }) {
                    for (idx, row) in rows.flatten().enumerate() {
                        let (doc_id, file_path, title, content) = row;
                        let rrf = 1.0 / (60.0 + idx as f32 + 1.0);
                        *score_map.entry(doc_id.clone()).or_insert(0.0) += rrf * 1.4;
                        hit_map.entry(doc_id.clone()).or_insert_with(|| ContextDocHit {
                            doc_id,
                            file_path,
                            title,
                            snippet: truncate_snippet(&content, &q_lower, 220),
                            score: 0.0,
                        });
                    }
                }
            }
        }

        // 2. Local embedding cosine scan
        let q_vec = embeddings::embed_local(q);
        if let Ok(mut stmt) = conn.prepare(
            "SELECT e.doc_id, d.file_path, d.title, e.text, e.vec_blob
             FROM context_doc_embeddings e
             JOIN context_docs d ON d.doc_id = e.doc_id
             WHERE e.model = ?1",
        ) {
            let mut scored: Vec<(f32, String, String, String, String)> = Vec::new();
            if let Ok(rows) = stmt.query_map([embeddings::LOCAL_MODEL_ID], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, Vec<u8>>(4)?,
                ))
            }) {
                for row in rows.flatten() {
                    let (doc_id, file_path, title, text, blob) = row;
                    let sim = embeddings::dot_blob_query(&blob, &q_vec);
                    if sim >= 0.2 {
                        scored.push((sim, doc_id, file_path, title, text));
                    }
                }
            }
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            for (rank, (sim, doc_id, file_path, title, text)) in scored.into_iter().take(25).enumerate() {
                let rrf = 1.0 / (60.0 + rank as f32 + 1.0);
                *score_map.entry(doc_id.clone()).or_insert(0.0) += rrf + sim * 0.01;
                hit_map.entry(doc_id.clone()).or_insert_with(|| ContextDocHit {
                    doc_id,
                    file_path,
                    title,
                    snippet: truncate_snippet(&text, &q_lower, 220),
                    score: sim,
                });
            }
        }

        let mut hits: Vec<ContextDocHit> = hit_map
            .into_values()
            .map(|mut h| {
                h.score = *score_map.get(&h.doc_id).unwrap_or(&h.score);
                h
            })
            .collect();
        hits.sort_by(|a, b| b.score.total_cmp(&a.score));
        hits.truncate(max_hits);
        Ok(hits)
    }

    pub fn set_audio_metadata(
        &self,
        id: Uuid,
        has_audio: bool,
        duration_ms: Option<i64>,
    ) -> Result<()> {
        let conn = self.writer.lock();
        conn.execute(
            "UPDATE meetings SET has_audio = ?1, audio_duration_ms = COALESCE(?2, audio_duration_ms) WHERE id = ?3",
            params![if has_audio { 1 } else { 0 }, duration_ms, id.to_string()],
        )?;
        Ok(())
    }

    pub fn clear_audio_flag(&self, id: Uuid) -> Result<()> {
        let conn = self.writer.lock();
        conn.execute(
            "UPDATE meetings SET has_audio = 0, audio_duration_ms = NULL WHERE id = ?1",
            [id.to_string()],
        )?;
        Ok(())
    }

    pub fn clear_all_audio_flags(&self) -> Result<()> {
        let conn = self.writer.lock();
        conn.execute("UPDATE meetings SET has_audio = 0, audio_duration_ms = NULL", [])?;
        Ok(())
    }

    pub fn save_summary(&self, meeting_id: Uuid, rec: &SummaryRecord) -> Result<()> {
        let mid = meeting_id.to_string();
        let mut conn = self.writer.lock();
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO summaries (meeting_id, template, summary, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(meeting_id, template) DO UPDATE SET
               summary = excluded.summary,
               updated_at = excluded.updated_at",
            params![mid, rec.template, rec.summary, rec.updated_at.to_rfc3339()],
        )?;
        tx.execute(
            "UPDATE meetings SET summary = ?1, summary_updated_at = ?2, summary_template = ?3 WHERE id = ?4",
            params![rec.summary, rec.updated_at.to_rfc3339(), rec.template, mid],
        )?;
        rebuild_fts_for_meeting_tx(&tx, meeting_id)?;
        tx.commit()?;
        Ok(())
    }

    pub fn get_summaries(&self, meeting_id: Uuid) -> Result<Vec<SummaryRecord>> {
        let conn = self.writer.lock();
        get_summaries_from_conn(&conn, meeting_id)
    }

    pub fn save_beats(&self, meeting_id: Uuid, beats: &[MeetingBeat]) -> Result<()> {
        let mid = meeting_id.to_string();
        let mut conn = self.writer.lock();
        let tx = conn.transaction()?;
        tx.execute("DELETE FROM beats WHERE meeting_id = ?1", [&mid])?;
        for (idx, b) in beats.iter().enumerate() {
            let cited = serde_json::to_string(&b.cited_segment_ids).unwrap_or_else(|_| "[]".into());
            tx.execute(
                "INSERT INTO beats (id, meeting_id, seq, title, summary, start_ms, cited_segment_ids_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![b.id, mid, idx as i64, b.title, b.summary, b.start_ms, cited],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn get_beats(&self, meeting_id: Uuid) -> Result<Vec<MeetingBeat>> {
        let conn = self.writer.lock();
        get_beats_from_conn(&conn, meeting_id)
    }

    pub fn insert_slide(&self, slide: &MeetingSlide) -> Result<()> {
        let mid = slide.meeting_id.to_string();
        let terms_json = serde_json::to_string(&slide.terms).unwrap_or_else(|_| "[]".into());
        let mut conn = self.writer.lock();
        let tx = conn.transaction()?;
        tx.execute(
            "INSERT INTO slides (id, meeting_id, offset_ms, captured_at, app_bundle, window_title, text, terms_json, thumb_path)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
             ON CONFLICT(id) DO UPDATE SET text = excluded.text, terms_json = excluded.terms_json",
            params![
                slide.id,
                mid,
                slide.offset_ms,
                slide.captured_at.to_rfc3339(),
                slide.app_bundle,
                slide.window_title,
                slide.text,
                terms_json,
                slide.thumb_path
            ],
        )?;
        tx.execute("UPDATE meetings SET has_slides = 1 WHERE id = ?1", [&mid])?;
        if !slide.text.trim().is_empty() {
            tx.execute(
                "INSERT INTO meetings_fts (meeting_id, segment_id, source, speaker, text)
                 VALUES (?1, ?2, 'slide', '', ?3)",
                params![mid, slide.id, slide.text],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn get_slides(&self, meeting_id: Uuid) -> Result<Vec<MeetingSlide>> {
        let conn = self.writer.lock();
        get_slides_from_conn(&conn, meeting_id)
    }

    /// Delete a single captured slide for `meeting_id`, cleaning slide-linked FTS5 &
    /// embedding rows and updating `meetings.has_slides`. Returns the deleted `thumb_path`.
    pub fn delete_slide(&self, meeting_id: Uuid, slide_id: &str) -> Result<Option<String>> {
        let mid = meeting_id.to_string();
        let mut conn = self.writer.lock();
        let tx = conn.transaction().context("begin delete_slide tx")?;
        let thumb_path: Option<String> = tx
            .query_row(
                "SELECT thumb_path FROM slides WHERE id = ?1 AND meeting_id = ?2",
                params![slide_id, mid],
                |r| r.get(0),
            )
            .optional()?;
        let Some(path) = thumb_path else {
            return Ok(None);
        };
        tx.execute(
            "DELETE FROM slides WHERE id = ?1 AND meeting_id = ?2",
            params![slide_id, mid],
        )?;
        tx.execute(
            "DELETE FROM meetings_fts WHERE meeting_id = ?1 AND source = 'slide' AND segment_id = ?2",
            params![mid, slide_id],
        )?;
        let emb_chunk_id = format!("{mid}:sl:{slide_id}");
        tx.execute(
            "DELETE FROM embeddings WHERE meeting_id = ?1 AND source = 'slide' AND chunk_id = ?2",
            params![mid, emb_chunk_id],
        )?;
        let remaining: i64 = tx.query_row(
            "SELECT COUNT(*) FROM slides WHERE meeting_id = ?1",
            [&mid],
            |r| r.get(0),
        )?;
        tx.execute(
            "UPDATE meetings SET has_slides = ?1 WHERE id = ?2",
            params![if remaining > 0 { 1 } else { 0 }, mid],
        )?;
        tx.commit().context("commit delete_slide tx")?;
        Ok(Some(path))
    }

    /// Delete every captured slide for `meeting_id` while preserving transcript segments,
    /// summaries, notes, and `.m4a` audio. Returns `(deleted_count, thumb_paths)`.
    pub fn delete_meeting_slides(&self, meeting_id: Uuid) -> Result<(usize, Vec<String>)> {
        let mid = meeting_id.to_string();
        let mut conn = self.writer.lock();
        let tx = conn.transaction().context("begin delete_meeting_slides tx")?;
        let mut paths = Vec::new();
        {
            let mut stmt = tx.prepare("SELECT thumb_path FROM slides WHERE meeting_id = ?1")?;
            let rows = stmt.query_map([&mid], |r| r.get::<_, String>(0))?;
            for p in rows.flatten() {
                paths.push(p);
            }
        }
        let deleted = tx.execute("DELETE FROM slides WHERE meeting_id = ?1", [&mid])?;
        tx.execute(
            "DELETE FROM meetings_fts WHERE meeting_id = ?1 AND source = 'slide'",
            [&mid],
        )?;
        tx.execute(
            "DELETE FROM embeddings WHERE meeting_id = ?1 AND source = 'slide'",
            [&mid],
        )?;
        tx.execute("UPDATE meetings SET has_slides = 0 WHERE id = ?1", [&mid])?;
        tx.commit().context("commit delete_meeting_slides tx")?;
        Ok((deleted, paths))
    }

    // ------- polish queue & non-destructive revision storage -------

    pub fn enqueue_polish(&self, meeting_id: Uuid, priority: i32) -> Result<usize> {
        let now = Utc::now().to_rfc3339();
        let mid = meeting_id.to_string();
        let conn = self.writer.lock();
        conn.execute(
            "INSERT INTO polish_queue (meeting_id, priority, state, attempts, last_error, updated_at)
             VALUES (?1, ?2, 'queued', 0, NULL, ?3)
             ON CONFLICT(meeting_id) DO UPDATE SET
               priority = MAX(priority, excluded.priority),
               state = 'queued',
               last_error = NULL,
               updated_at = excluded.updated_at",
            params![mid, priority, now],
        )?;
        conn.execute(
            "UPDATE meetings SET polish_state = 'queued' WHERE id = ?1",
            [&mid],
        )?;
        let count: i64 = conn.query_row(
            "SELECT COUNT(*) FROM polish_queue WHERE state = 'queued'",
            [],
            |r| r.get(0),
        )?;
        Ok(count as usize)
    }

    pub fn queued_polish_count(&self) -> usize {
        let conn = self.writer.lock();
        conn.query_row(
            "SELECT COUNT(*) FROM polish_queue WHERE state = 'queued'",
            [],
            |r| r.get::<_, i64>(0),
        )
        .unwrap_or(0) as usize
    }

    pub fn next_polish_job(&self) -> Result<Option<PolishQueueItem>> {
        let conn = self.writer.lock();
        let row = conn
            .query_row(
                "SELECT meeting_id, priority, state, attempts, last_error, updated_at
                 FROM polish_queue
                 WHERE state = 'queued'
                 ORDER BY priority DESC, updated_at ASC
                 LIMIT 1",
                [],
                |r| {
                    let mid: String = r.get(0)?;
                    Ok((
                        mid,
                        r.get::<_, i32>(1)?,
                        r.get::<_, String>(2)?,
                        r.get::<_, i32>(3)?,
                        r.get::<_, Option<String>>(4)?,
                        r.get::<_, String>(5)?,
                    ))
                },
            )
            .optional()?;
        Ok(row.and_then(|(mid, priority, state, attempts, last_error, updated_at)| {
            Uuid::parse_str(&mid).ok().map(|meeting_id| PolishQueueItem {
                meeting_id,
                priority,
                state,
                attempts,
                last_error,
                updated_at,
            })
        }))
    }

    pub fn update_polish_job_state(
        &self,
        meeting_id: Uuid,
        state: &str,
        error: Option<&str>,
    ) -> Result<()> {
        let mid = meeting_id.to_string();
        let now = Utc::now().to_rfc3339();
        let conn = self.writer.lock();
        let bump_attempt = if state == "running" { 1 } else { 0 };
        conn.execute(
            "UPDATE polish_queue
             SET state = ?1, attempts = attempts + ?2, last_error = ?3, updated_at = ?4
             WHERE meeting_id = ?5",
            params![state, bump_attempt, error, now, mid],
        )?;
        conn.execute(
            "UPDATE meetings SET polish_state = ?1 WHERE id = ?2",
            params![state, mid],
        )?;
        Ok(())
    }

    pub fn completed_polish_ids(&self) -> HashSet<Uuid> {
        let conn = self.writer.lock();
        let mut out = HashSet::new();
        if let Ok(mut stmt) = conn.prepare(
            "SELECT id FROM meetings WHERE polish_state = 'completed'",
        ) {
            if let Ok(rows) = stmt.query_map([], |r| r.get::<_, String>(0)) {
                for id_str in rows.flatten() {
                    if let Ok(u) = Uuid::parse_str(&id_str) {
                        out.insert(u);
                    }
                }
            }
        }
        out
    }

    pub fn save_polish_revision(&self, rev: &StoredPolishRevision) -> Result<()> {
        let payload = serde_json::to_string(rev)?;
        let conn = self.writer.lock();
        conn.execute(
            "INSERT INTO polish_revisions (meeting_id, payload_json, created_at)
             VALUES (?1, ?2, ?3)
             ON CONFLICT(meeting_id) DO UPDATE SET
               payload_json = excluded.payload_json,
               created_at = excluded.created_at",
            params![
                rev.meeting_id.to_string(),
                payload,
                rev.created_at.to_rfc3339()
            ],
        )?;
        Ok(())
    }

    pub fn load_polish_revision(&self, meeting_id: Uuid) -> Result<Option<StoredPolishRevision>> {
        let conn = self.writer.lock();
        let payload: Option<String> = conn
            .query_row(
                "SELECT payload_json FROM polish_revisions WHERE meeting_id = ?1",
                [meeting_id.to_string()],
                |r| r.get(0),
            )
            .optional()?;
        match payload {
            Some(s) => Ok(Some(serde_json::from_str(&s)?)),
            None => Ok(None),
        }
    }

    /// Non-destructively merge a stored polish revision onto a meeting:
    /// - Preserves `user_edited` transcript text.
    /// - Preserves `manual_speaker_lock` speaker assignments.
    /// - Preserves `bookmarked` flags via ID/timestamp overlap.
    pub fn apply_polish_revision(
        &self,
        meeting_id: Uuid,
        apply_text: bool,
        apply_speakers: bool,
    ) -> Result<Meeting> {
        let rev = self
            .load_polish_revision(meeting_id)?
            .ok_or_else(|| anyhow!("no polish revision available for this meeting"))?;
        let mut meeting = self.load_meeting(meeting_id)?;
        merge_polished_segments(&mut meeting, &rev.segments, apply_text, apply_speakers);
        if !rev.beats.is_empty() {
            meeting.beats = rev.beats.clone();
        }
        meeting.polish_state = Some("completed".to_string());
        self.save_meeting(&meeting)?;
        self.update_polish_job_state(meeting_id, "completed", None)?;
        Ok(meeting)
    }

    // ------- embeddings & hybrid search -------

    pub fn upsert_embeddings(
        &self,
        meeting_id: Uuid,
        model: &str,
        rows: &[(String, String, Option<String>, Option<i64>, String, Vec<f32>)],
    ) -> Result<()> {
        let mid = meeting_id.to_string();
        let mut conn = self.writer.lock();
        let tx = conn.transaction()?;
        tx.execute(
            "DELETE FROM embeddings WHERE meeting_id = ?1 AND model = ?2",
            params![mid, model],
        )?;
        for (chunk_id, source, seg_id, offset_ms, text, vec) in rows {
            let blob = embeddings::encode_f32_blob(vec);
            tx.execute(
                "INSERT INTO embeddings (chunk_id, meeting_id, source, segment_id, offset_ms, model, dim, text, vec_blob)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?8, ?9)
                 ON CONFLICT(chunk_id) DO UPDATE SET
                   model = excluded.model,
                   dim = excluded.dim,
                   text = excluded.text,
                   vec_blob = excluded.vec_blob",
                params![
                    chunk_id,
                    mid,
                    source,
                    seg_id,
                    offset_ms,
                    model,
                    vec.len() as i64,
                    text,
                    blob
                ],
            )?;
        }
        tx.commit()?;
        Ok(())
    }

    pub fn list_all_meeting_ids(&self) -> Result<Vec<Uuid>> {
        let conn = self.writer.lock();
        let mut stmt = conn.prepare("SELECT id FROM meetings ORDER BY started_at DESC")?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        let mut out = Vec::new();
        for r in rows {
            if let Ok(u) = Uuid::parse_str(&r?) {
                out.push(u);
            }
        }
        Ok(out)
    }

    /// Hybrid BM25 (FTS5) + vector cosine search fused with Reciprocal Rank Fusion (RRF).
    /// Also respects `exclude_no_mcp` for the sovereign MCP server.
    pub fn hybrid_search(
        &self,
        query: &str,
        speaker: Option<&str>,
        query_vec: Option<(&str, &[f32])>,
        limit: usize,
        exclude_no_mcp: bool,
        live_meeting: Option<&Meeting>,
    ) -> Result<Vec<MeetingSearchHit>> {
        let conn = if exclude_no_mcp {
            self.open_read_only()?
        } else {
            // Short read under lock cloned out immediately — actually open_read_only on WAL
            // avoids holding the writer mutex during vector cosine scans!
            self.open_read_only()?
        };
        hybrid_search_on_conn(
            &conn,
            query,
            speaker,
            query_vec,
            limit,
            exclude_no_mcp,
            live_meeting,
        )
    }

    pub fn search_meetings_fast(
        &self,
        query: &str,
        speaker: Option<&str>,
        live_meeting: Option<&Meeting>,
    ) -> Result<Vec<MeetingSearchHit>> {
        let q = query.trim();
        let q_vec = if !q.is_empty() {
            Some((embeddings::LOCAL_MODEL_ID, embeddings::embed_local(q)))
        } else {
            None
        };
        let q_ref = q_vec.as_ref().map(|(m, v)| (*m, v.as_slice()));
        self.hybrid_search(query, speaker, q_ref, 50, false, live_meeting)
    }

    pub fn speaker_dossier(
        &self,
        profile_id: Option<&str>,
        name: Option<&str>,
        exclude_no_mcp: bool,
    ) -> Result<SpeakerDossier> {
        let conn = self.open_read_only()?;
        speaker_dossier_on_conn(&conn, profile_id, name, exclude_no_mcp)
    }
}

pub fn open_rw_connection(db_path: &Path) -> Result<Connection> {
    let conn = Connection::open(db_path).with_context(|| format!("open sqlite {db_path:?}"))?;
    conn.busy_timeout(Duration::from_secs(5))?;
    conn.execute_batch(
        "PRAGMA journal_mode = WAL;
         PRAGMA synchronous = NORMAL;
         PRAGMA foreign_keys = ON;
         PRAGMA temp_store = MEMORY;",
    )?;
    Ok(conn)
}

pub fn init_schema(conn: &Connection) -> Result<()> {
    conn.execute_batch(
        "
        CREATE TABLE IF NOT EXISTS kv_meta (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS meetings (
            id TEXT PRIMARY KEY,
            title TEXT NOT NULL,
            started_at TEXT NOT NULL,
            ended_at TEXT,
            summary TEXT,
            summary_updated_at TEXT,
            summary_template TEXT,
            title_edited INTEGER NOT NULL DEFAULT 0,
            notes TEXT NOT NULL DEFAULT '',
            tags_json TEXT NOT NULL DEFAULT '[]',
            speaker_names_json TEXT NOT NULL DEFAULT '{}',
            chat_json TEXT NOT NULL DEFAULT '[]',
            cost_json TEXT NOT NULL DEFAULT '{}',
            no_mcp INTEGER NOT NULL DEFAULT 0,
            has_audio INTEGER NOT NULL DEFAULT 0,
            has_slides INTEGER NOT NULL DEFAULT 0,
            audio_duration_ms INTEGER,
            polish_state TEXT,
            calendar_event_id TEXT,
            attendees_json TEXT NOT NULL DEFAULT '[]',
            segment_count INTEGER NOT NULL DEFAULT 0,
            has_bookmarks INTEGER NOT NULL DEFAULT 0,
            speakers_json TEXT NOT NULL DEFAULT '[]',
            languages_json TEXT NOT NULL DEFAULT '[]'
        );
        CREATE INDEX IF NOT EXISTS idx_meetings_started_at ON meetings(started_at DESC);

        CREATE TABLE IF NOT EXISTS segments (
            id TEXT PRIMARY KEY,
            meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
            seq INTEGER NOT NULL,
            started_at TEXT NOT NULL,
            dutch TEXT NOT NULL,
            english TEXT,
            speaker TEXT,
            speaker_id INTEGER,
            speaker_profile_id TEXT,
            speaker_cluster_id TEXT,
            speaker_color TEXT,
            speaker_confidence REAL,
            channel TEXT,
            language TEXT,
            is_self INTEGER NOT NULL DEFAULT 0,
            bookmarked INTEGER NOT NULL DEFAULT 0,
            user_edited INTEGER NOT NULL DEFAULT 0,
            manual_speaker_lock INTEGER NOT NULL DEFAULT 0,
            offset_ms INTEGER,
            revision TEXT,
            is_final INTEGER NOT NULL DEFAULT 1
        );
        CREATE INDEX IF NOT EXISTS idx_segments_meeting_seq ON segments(meeting_id, seq);
        CREATE INDEX IF NOT EXISTS idx_segments_speaker_lower ON segments(lower(speaker));
        CREATE INDEX IF NOT EXISTS idx_segments_profile_id ON segments(speaker_profile_id);

        CREATE TABLE IF NOT EXISTS draft_segments (
            id TEXT PRIMARY KEY,
            meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
            seq INTEGER NOT NULL,
            started_at TEXT NOT NULL,
            dutch TEXT NOT NULL,
            english TEXT,
            speaker TEXT,
            speaker_cluster_id TEXT,
            channel TEXT,
            language TEXT,
            offset_ms INTEGER
        );
        CREATE INDEX IF NOT EXISTS idx_draft_segments_meeting ON draft_segments(meeting_id, seq);

        CREATE TABLE IF NOT EXISTS summaries (
            meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
            template TEXT NOT NULL,
            summary TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            PRIMARY KEY (meeting_id, template)
        );

        CREATE TABLE IF NOT EXISTS beats (
            id TEXT PRIMARY KEY,
            meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
            seq INTEGER NOT NULL,
            title TEXT NOT NULL,
            summary TEXT NOT NULL,
            start_ms INTEGER NOT NULL,
            cited_segment_ids_json TEXT NOT NULL DEFAULT '[]'
        );
        CREATE INDEX IF NOT EXISTS idx_beats_meeting ON beats(meeting_id, seq);

        CREATE TABLE IF NOT EXISTS slides (
            id TEXT PRIMARY KEY,
            meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
            offset_ms INTEGER NOT NULL,
            captured_at TEXT NOT NULL,
            app_bundle TEXT NOT NULL DEFAULT '',
            window_title TEXT NOT NULL DEFAULT '',
            text TEXT NOT NULL DEFAULT '',
            terms_json TEXT NOT NULL DEFAULT '[]',
            thumb_path TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_slides_meeting_offset ON slides(meeting_id, offset_ms);

        CREATE TABLE IF NOT EXISTS polish_queue (
            meeting_id TEXT PRIMARY KEY REFERENCES meetings(id) ON DELETE CASCADE,
            priority INTEGER NOT NULL DEFAULT 0,
            state TEXT NOT NULL DEFAULT 'queued',
            attempts INTEGER NOT NULL DEFAULT 0,
            last_error TEXT,
            updated_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS polish_revisions (
            meeting_id TEXT PRIMARY KEY REFERENCES meetings(id) ON DELETE CASCADE,
            payload_json TEXT NOT NULL,
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS embeddings (
            chunk_id TEXT PRIMARY KEY,
            meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
            source TEXT NOT NULL,
            segment_id TEXT,
            offset_ms INTEGER,
            model TEXT NOT NULL,
            dim INTEGER NOT NULL,
            text TEXT NOT NULL,
            vec_blob BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_embeddings_model_meeting ON embeddings(model, meeting_id);

        CREATE VIRTUAL TABLE IF NOT EXISTS meetings_fts USING fts5(
            meeting_id UNINDEXED,
            segment_id UNINDEXED,
            source UNINDEXED,
            speaker,
            text,
            tokenize='unicode61 remove_diacritics 2'
        );

        CREATE TABLE IF NOT EXISTS context_packs (
            meeting_id TEXT PRIMARY KEY REFERENCES meetings(id) ON DELETE CASCADE,
            terms_json TEXT NOT NULL DEFAULT '[]',
            people_json TEXT NOT NULL DEFAULT '[]',
            brief_md TEXT NOT NULL DEFAULT '',
            sources_json TEXT NOT NULL DEFAULT '[]',
            created_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS context_docs (
            doc_id TEXT PRIMARY KEY,
            folder_path TEXT NOT NULL,
            file_path TEXT NOT NULL,
            title TEXT NOT NULL,
            content TEXT NOT NULL,
            mtime_unix INTEGER NOT NULL,
            indexed_at TEXT NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_context_docs_folder ON context_docs(folder_path);

        CREATE TABLE IF NOT EXISTS context_doc_embeddings (
            chunk_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL REFERENCES context_docs(doc_id) ON DELETE CASCADE,
            folder_path TEXT NOT NULL,
            model TEXT NOT NULL,
            dim INTEGER NOT NULL,
            text TEXT NOT NULL,
            vec_blob BLOB NOT NULL
        );
        CREATE INDEX IF NOT EXISTS idx_context_doc_emb_folder ON context_doc_embeddings(folder_path);

        CREATE VIRTUAL TABLE IF NOT EXISTS context_docs_fts USING fts5(
            doc_id UNINDEXED,
            folder_path UNINDEXED,
            title,
            content,
            tokenize='unicode61 remove_diacritics 2'
        );

        CREATE TABLE IF NOT EXISTS dictations (
            id TEXT PRIMARY KEY,
            created_at TEXT NOT NULL,
            mode TEXT NOT NULL,
            raw_text TEXT NOT NULL,
            text TEXT NOT NULL,
            language TEXT,
            app_name TEXT NOT NULL DEFAULT '',
            app_bundle TEXT NOT NULL DEFAULT '',
            duration_ms INTEGER NOT NULL DEFAULT 0,
            latency_ms INTEGER NOT NULL DEFAULT 0,
            pasted INTEGER NOT NULL DEFAULT 0,
            during_meeting INTEGER NOT NULL DEFAULT 0,
            stt_engine TEXT NOT NULL DEFAULT ''
        );
        CREATE INDEX IF NOT EXISTS idx_dictations_created_at ON dictations(created_at DESC);
        ",
    )?;
    migrate_v2_to_v3(conn)?;
    migrate_v3_to_v4(conn)?;
    conn.pragma_update(None, "user_version", SCHEMA_VERSION)?;
    Ok(())
}

fn table_has_column(conn: &Connection, table: &str, column: &str) -> Result<bool> {
    let pragma = format!("PRAGMA table_info({table})");
    let mut stmt = conn.prepare(&pragma)?;
    let mut rows = stmt.query([])?;
    while let Some(row) = rows.next()? {
        let name: String = row.get(1)?;
        if name == column {
            return Ok(true);
        }
    }
    Ok(false)
}

fn add_column_if_missing(conn: &Connection, table: &str, column: &str, decl: &str) -> Result<()> {
    if !table_has_column(conn, table, column)? {
        let sql = format!("ALTER TABLE {table} ADD COLUMN {column} {decl}");
        conn.execute_batch(&sql)
            .with_context(|| format!("alter {table} add {column}"))?;
    }
    Ok(())
}

/// Idempotent additive schema upgrade from v2 -> v3 (never drops or rewrites existing data).
fn migrate_v2_to_v3(conn: &Connection) -> Result<()> {
    add_column_if_missing(conn, "segments", "raw_dutch", "TEXT")?;
    add_column_if_missing(conn, "segments", "raw_english", "TEXT")?;
    add_column_if_missing(conn, "segments", "words_json", "TEXT NOT NULL DEFAULT '[]'")?;
    add_column_if_missing(conn, "segments", "avg_logprob", "REAL")?;
    add_column_if_missing(conn, "segments", "confidence_source", "TEXT")?;
    add_column_if_missing(conn, "segments", "ai_corrections_json", "TEXT NOT NULL DEFAULT '[]'")?;

    add_column_if_missing(conn, "meetings", "no_external_llm", "INTEGER NOT NULL DEFAULT 0")?;
    add_column_if_missing(conn, "meetings", "no_external_context", "INTEGER NOT NULL DEFAULT 0")?;
    Ok(())
}

/// Idempotent v3 -> v4 cleanup: restores any transcript segment auto-mutated by v2.1's
/// removed word-repair feature back to its immutable raw STT snapshot (never touching
/// `user_edited = 1` segments!) and rebuilds `meetings_fts` for affected meetings.
fn migrate_v3_to_v4(conn: &Connection) -> Result<()> {
    let mut affected_ids: Vec<Uuid> = Vec::new();
    {
        let mut stmt = conn.prepare(
            "SELECT DISTINCT meeting_id FROM segments
             WHERE user_edited = 0
               AND raw_dutch IS NOT NULL
               AND raw_dutch != ''
               AND ai_corrections_json != '[]'",
        )?;
        let rows = stmt.query_map([], |r| r.get::<_, String>(0))?;
        for id_s in rows.flatten() {
            if let Ok(u) = Uuid::parse_str(&id_s) {
                affected_ids.push(u);
            }
        }
    }
    if affected_ids.is_empty() {
        return Ok(());
    }
    let tx = conn.unchecked_transaction()?;
    let restored = tx.execute(
        "UPDATE segments
         SET dutch = raw_dutch,
             english = CASE
                 WHEN raw_english IS NOT NULL AND raw_english != '' THEN raw_english
                 ELSE english
             END,
             ai_corrections_json = '[]'
         WHERE user_edited = 0
           AND raw_dutch IS NOT NULL
           AND raw_dutch != ''
           AND ai_corrections_json != '[]'",
        [],
    )?;
    for mid in &affected_ids {
        rebuild_fts_for_meeting_tx(&tx, *mid)?;
    }
    tx.commit()?;
    tracing::info!(
        restored_rows = restored,
        affected_meetings = affected_ids.len(),
        "v3->v4 migration restored auto-repaired segments to raw STT text"
    );
    Ok(())
}

fn upsert_meeting_tx(tx: &rusqlite::Transaction<'_>, m: &Meeting, is_legacy_import: bool) -> Result<()> {
    let mid = m.id.to_string();
    let tags_json = serde_json::to_string(&m.tags).unwrap_or_else(|_| "[]".into());
    let spk_names_json = serde_json::to_string(&m.speaker_names).unwrap_or_else(|_| "{}".into());
    let chat_json = serde_json::to_string(&m.chat).unwrap_or_else(|_| "[]".into());
    let cost_json = serde_json::to_string(&m.cost).unwrap_or_else(|_| "{}".into());
    let attendees_json = serde_json::to_string(&m.attendees).unwrap_or_else(|_| "[]".into());
    let speakers = m.unique_speakers();
    let speakers_json = serde_json::to_string(&speakers).unwrap_or_else(|_| "[]".into());
    let langs = m.dominant_languages();
    let langs_json = serde_json::to_string(&langs).unwrap_or_else(|_| "[]".into());
    let has_bookmarks = m.segments.iter().any(|s| s.bookmarked);

    let has_slides_existing: i64 = tx
        .query_row(
            "SELECT COUNT(*) FROM slides WHERE meeting_id = ?1",
            [&mid],
            |r| r.get(0),
        )
        .unwrap_or(0);

    tx.execute(
        "INSERT INTO meetings (
            id, title, started_at, ended_at, summary, summary_updated_at, summary_template,
            title_edited, notes, tags_json, speaker_names_json, chat_json, cost_json,
            no_mcp, no_external_llm, no_external_context,
            has_audio, has_slides, audio_duration_ms, polish_state,
            calendar_event_id, attendees_json, segment_count, has_bookmarks,
            speakers_json, languages_json
        ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24,?25,?26)
        ON CONFLICT(id) DO UPDATE SET
            title = excluded.title,
            started_at = excluded.started_at,
            ended_at = excluded.ended_at,
            summary = excluded.summary,
            summary_updated_at = excluded.summary_updated_at,
            summary_template = excluded.summary_template,
            title_edited = excluded.title_edited,
            notes = excluded.notes,
            tags_json = excluded.tags_json,
            speaker_names_json = excluded.speaker_names_json,
            chat_json = excluded.chat_json,
            cost_json = excluded.cost_json,
            no_mcp = excluded.no_mcp,
            no_external_llm = excluded.no_external_llm,
            no_external_context = excluded.no_external_context,
            has_audio = excluded.has_audio,
            has_slides = MAX(meetings.has_slides, excluded.has_slides),
            audio_duration_ms = COALESCE(excluded.audio_duration_ms, meetings.audio_duration_ms),
            polish_state = COALESCE(excluded.polish_state, meetings.polish_state),
            calendar_event_id = COALESCE(excluded.calendar_event_id, meetings.calendar_event_id),
            attendees_json = excluded.attendees_json,
            segment_count = excluded.segment_count,
            has_bookmarks = excluded.has_bookmarks,
            speakers_json = excluded.speakers_json,
            languages_json = excluded.languages_json",
        params![
            mid,
            m.title,
            m.started_at.to_rfc3339(),
            m.ended_at.map(|d| d.to_rfc3339()),
            m.summary,
            m.summary_updated_at.map(|d| d.to_rfc3339()),
            m.summary_template,
            if m.title_edited { 1 } else { 0 },
            m.notes,
            tags_json,
            spk_names_json,
            chat_json,
            cost_json,
            if m.no_mcp { 1 } else { 0 },
            if m.no_external_llm { 1 } else { 0 },
            if m.no_external_context { 1 } else { 0 },
            if m.has_audio { 1 } else { 0 },
            if has_slides_existing > 0 { 1 } else { 0 },
            m.audio_duration_ms,
            m.polish_state,
            m.calendar_event_id,
            attendees_json,
            m.segments.len() as i64,
            if has_bookmarks { 1 } else { 0 },
            speakers_json,
            langs_json,
        ],
    )?;

    // Replace active segments cleanly while keeping `draft_segments` strictly immutable.
    tx.execute("DELETE FROM segments WHERE meeting_id = ?1", [&mid])?;
    {
        let mut ins_seg = tx.prepare_cached(
            "INSERT INTO segments (
                id, meeting_id, seq, started_at, dutch, english, speaker, speaker_id,
                speaker_profile_id, speaker_cluster_id, speaker_color, speaker_confidence,
                channel, language, is_self, bookmarked, user_edited, manual_speaker_lock,
                offset_ms, revision, words_json, avg_logprob, confidence_source, is_final
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11,?12,?13,?14,?15,?16,?17,?18,?19,?20,?21,?22,?23,?24)
            ON CONFLICT(id) DO UPDATE SET
                meeting_id = excluded.meeting_id,
                seq = excluded.seq,
                dutch = excluded.dutch,
                english = excluded.english,
                speaker = excluded.speaker,
                speaker_profile_id = excluded.speaker_profile_id,
                speaker_cluster_id = excluded.speaker_cluster_id,
                speaker_color = excluded.speaker_color,
                speaker_confidence = excluded.speaker_confidence,
                channel = excluded.channel,
                language = excluded.language,
                is_self = excluded.is_self,
                bookmarked = excluded.bookmarked,
                user_edited = excluded.user_edited,
                manual_speaker_lock = excluded.manual_speaker_lock,
                offset_ms = excluded.offset_ms,
                revision = excluded.revision,
                words_json = excluded.words_json,
                avg_logprob = excluded.avg_logprob,
                confidence_source = excluded.confidence_source,
                is_final = excluded.is_final",
        )?;
        let mut ins_draft = tx.prepare_cached(
            "INSERT OR IGNORE INTO draft_segments (
                id, meeting_id, seq, started_at, dutch, english, speaker,
                speaker_cluster_id, channel, language, offset_ms
            ) VALUES (?1,?2,?3,?4,?5,?6,?7,?8,?9,?10,?11)",
        )?;

        for (seq, seg) in m.segments.iter().enumerate() {
            let sid = seg.id.to_string();
            let offset_ms = seg
                .offset_ms
                .or_else(|| Some((seg.started_at - m.started_at).num_milliseconds().max(0)));
            let rev = seg.revision.as_deref().unwrap_or("draft");
            let words_json = serde_json::to_string(&seg.words).unwrap_or_else(|_| "[]".into());
            ins_seg.execute(params![
                sid,
                mid,
                seq as i64,
                seg.started_at.to_rfc3339(),
                seg.dutch,
                seg.english,
                seg.speaker,
                seg.speaker_id,
                seg.speaker_profile_id,
                seg.speaker_cluster_id,
                seg.speaker_color,
                seg.speaker_confidence,
                seg.channel,
                seg.language,
                if seg.is_self { 1 } else { 0 },
                if seg.bookmarked { 1 } else { 0 },
                if seg.user_edited { 1 } else { 0 },
                if seg.manual_speaker_lock { 1 } else { 0 },
                offset_ms,
                rev,
                words_json,
                seg.avg_logprob.map(|v| v as f64),
                seg.confidence_source,
                if seg.is_final { 1 } else { 0 },
            ])?;
            if is_legacy_import || rev == "draft" {
                ins_draft.execute(params![
                    sid,
                    mid,
                    seq as i64,
                    seg.started_at.to_rfc3339(),
                    seg.dutch,
                    seg.english,
                    seg.speaker,
                    seg.speaker_cluster_id,
                    seg.channel,
                    seg.language,
                    offset_ms,
                ])?;
            }
        }
    }

    // Sync cached summaries map.
    if let Some(sum) = m.summary.as_deref().filter(|s| !s.trim().is_empty()) {
        let tpl = m
            .summary_template
            .as_deref()
            .unwrap_or("executive");
        let at = m.summary_updated_at.unwrap_or(m.started_at);
        tx.execute(
            "INSERT INTO summaries (meeting_id, template, summary, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(meeting_id, template) DO UPDATE SET
               summary = excluded.summary,
               updated_at = excluded.updated_at",
            params![mid, tpl, sum, at.to_rfc3339()],
        )?;
    }
    for (tpl, rec) in &m.summaries_by_template {
        tx.execute(
            "INSERT INTO summaries (meeting_id, template, summary, updated_at)
             VALUES (?1, ?2, ?3, ?4)
             ON CONFLICT(meeting_id, template) DO UPDATE SET
               summary = excluded.summary,
               updated_at = excluded.updated_at",
            params![mid, tpl, rec.summary, rec.updated_at.to_rfc3339()],
        )?;
    }

    if !m.beats.is_empty() {
        tx.execute("DELETE FROM beats WHERE meeting_id = ?1", [&mid])?;
        for (idx, b) in m.beats.iter().enumerate() {
            let cited = serde_json::to_string(&b.cited_segment_ids).unwrap_or_else(|_| "[]".into());
            tx.execute(
                "INSERT INTO beats (id, meeting_id, seq, title, summary, start_ms, cited_segment_ids_json)
                 VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7)",
                params![b.id, mid, idx as i64, b.title, b.summary, b.start_ms, cited],
            )?;
        }
    }

    rebuild_fts_for_meeting_tx(tx, m.id)?;
    Ok(())
}

fn rebuild_fts_for_meeting_tx(tx: &rusqlite::Transaction<'_>, meeting_id: Uuid) -> Result<()> {
    let mid = meeting_id.to_string();
    tx.execute("DELETE FROM meetings_fts WHERE meeting_id = ?1", [&mid])?;

    let (title, notes, tags_json): (String, String, String) = tx.query_row(
        "SELECT title, notes, tags_json FROM meetings WHERE id = ?1",
        [&mid],
        |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
    )?;

    let mut ins = tx.prepare_cached(
        "INSERT INTO meetings_fts (meeting_id, segment_id, source, speaker, text)
         VALUES (?1, ?2, ?3, ?4, ?5)",
    )?;
    if !title.trim().is_empty() {
        ins.execute(params![mid, "", "title", "", title])?;
    }
    let tags: Vec<String> = serde_json::from_str(&tags_json).unwrap_or_default();
    if !tags.is_empty() {
        ins.execute(params![mid, "", "title", "", tags.join(" ")])?;
    }
    if !notes.trim().is_empty() {
        ins.execute(params![mid, "", "notes", "", notes])?;
    }

    {
        let mut sstmt =
            tx.prepare("SELECT summary FROM summaries WHERE meeting_id = ?1")?;
        let srows = sstmt.query_map([&mid], |r| r.get::<_, String>(0))?;
        for sr in srows.flatten() {
            if !sr.trim().is_empty() {
                ins.execute(params![mid, "", "summary", "", sr])?;
            }
        }
    }
    {
        let mut seg_stmt = tx.prepare(
            "SELECT id, COALESCE(speaker, ''), dutch, COALESCE(english, '')
             FROM segments WHERE meeting_id = ?1 AND is_final = 1",
        )?;
        let seg_rows = seg_stmt.query_map([&mid], |r| {
            Ok((
                r.get::<_, String>(0)?,
                r.get::<_, String>(1)?,
                r.get::<_, String>(2)?,
                r.get::<_, String>(3)?,
            ))
        })?;
        for row in seg_rows.flatten() {
            let (sid, spk, du, en) = row;
            let combined = if !en.trim().is_empty() && en.trim() != du.trim() {
                format!("{du}\n{en}")
            } else {
                du
            };
            if !combined.trim().is_empty() {
                ins.execute(params![mid, sid, "transcript", spk, combined])?;
            }
        }
    }
    {
        let mut sl_stmt = tx.prepare(
            "SELECT id, text FROM slides WHERE meeting_id = ?1",
        )?;
        let sl_rows = sl_stmt.query_map([&mid], |r| {
            Ok((r.get::<_, String>(0)?, r.get::<_, String>(1)?))
        })?;
        for row in sl_rows.flatten() {
            if !row.1.trim().is_empty() {
                ins.execute(params![mid, row.0, "slide", "", row.1])?;
            }
        }
    }
    Ok(())
}

pub fn load_meeting_from_conn(conn: &Connection, id: Uuid) -> Result<Meeting> {
    let mid = id.to_string();
    let mut meeting = conn
        .query_row(
            "SELECT id, title, started_at, ended_at, summary, summary_updated_at, summary_template,
                    title_edited, notes, tags_json, speaker_names_json, chat_json, cost_json,
                    no_mcp, no_external_llm, no_external_context,
                    has_audio, audio_duration_ms, polish_state, calendar_event_id, attendees_json
             FROM meetings WHERE id = ?1",
            [&mid],
            |r| {
                let id_s: String = r.get(0)?;
                let started_s: String = r.get(2)?;
                let ended_s: Option<String> = r.get(3)?;
                let sum_at_s: Option<String> = r.get(5)?;
                let tags_j: String = r.get(9)?;
                let spk_j: String = r.get(10)?;
                let chat_j: String = r.get(11)?;
                let cost_j: String = r.get(12)?;
                let att_j: String = r.get(20)?;
                Ok(Meeting {
                    id: Uuid::parse_str(&id_s).unwrap_or(id),
                    title: r.get(1)?,
                    started_at: parse_dt(&started_s),
                    ended_at: ended_s.as_deref().map(parse_dt),
                    segments: Vec::new(),
                    summary: r.get(4)?,
                    summary_updated_at: sum_at_s.as_deref().map(parse_dt),
                    summary_template: r.get(6)?,
                    title_edited: r.get::<_, i64>(7)? != 0,
                    notes: r.get(8)?,
                    tags: serde_json::from_str(&tags_j).unwrap_or_default(),
                    speaker_names: serde_json::from_str(&spk_j).unwrap_or_default(),
                    chat: serde_json::from_str::<Vec<ChatMessage>>(&chat_j).unwrap_or_default(),
                    cost: serde_json::from_str::<MeetingCost>(&cost_j).unwrap_or_default(),
                    no_mcp: r.get::<_, i64>(13)? != 0,
                    no_external_llm: r.get::<_, i64>(14)? != 0,
                    no_external_context: r.get::<_, i64>(15)? != 0,
                    has_audio: r.get::<_, i64>(16)? != 0,
                    audio_duration_ms: r.get(17)?,
                    polish_state: r.get(18)?,
                    beats: Vec::new(),
                    calendar_event_id: r.get(19)?,
                    attendees: serde_json::from_str(&att_j).unwrap_or_default(),
                    summaries_by_template: HashMap::new(),
                })
            },
        )
        .with_context(|| format!("meeting {id} not found"))?;

    {
        let mut stmt = conn.prepare(
            "SELECT id, started_at, dutch, english, speaker, speaker_id,
                    speaker_profile_id, speaker_cluster_id, speaker_color, speaker_confidence,
                    channel, language, is_self, bookmarked, user_edited, manual_speaker_lock,
                    offset_ms, revision, words_json, avg_logprob, confidence_source, is_final
             FROM segments WHERE meeting_id = ?1 ORDER BY seq ASC",
        )?;
        let rows = stmt.query_map([&mid], |r| {
            let sid: String = r.get(0)?;
            let ts: String = r.get(1)?;
            let words_j: String = r.get(18)?;
            Ok(Segment {
                id: Uuid::parse_str(&sid).unwrap_or_else(|_| Uuid::new_v4()),
                started_at: parse_dt(&ts),
                dutch: r.get(2)?,
                english: r.get(3)?,
                speaker: r.get(4)?,
                speaker_id: r.get(5)?,
                speaker_profile_id: r.get(6)?,
                speaker_cluster_id: r.get(7)?,
                speaker_color: r.get(8)?,
                speaker_confidence: r.get::<_, Option<f64>>(9)?.map(|v| v as f32),
                channel: r.get(10)?,
                language: r.get(11)?,
                is_self: r.get::<_, i64>(12)? != 0,
                stable_text: None,
                bookmarked: r.get::<_, i64>(13)? != 0,
                user_edited: r.get::<_, i64>(14)? != 0,
                manual_speaker_lock: r.get::<_, i64>(15)? != 0,
                offset_ms: r.get(16)?,
                revision: r.get(17)?,
                words: serde_json::from_str::<Vec<WordConfidence>>(&words_j).unwrap_or_default(),
                avg_logprob: r.get::<_, Option<f64>>(19)?.map(|v| v as f32),
                confidence_source: r.get(20)?,
                is_final: r.get::<_, i64>(21)? != 0,
            })
        })?;
        for seg in rows {
            meeting.segments.push(seg?);
        }
    }

    for rec in get_summaries_from_conn(conn, id)? {
        meeting.summaries_by_template.insert(rec.template.clone(), rec);
    }
    meeting.beats = get_beats_from_conn(conn, id)?;
    Ok(meeting)
}

fn get_summaries_from_conn(conn: &Connection, meeting_id: Uuid) -> Result<Vec<SummaryRecord>> {
    let mut stmt = conn.prepare(
        "SELECT template, summary, updated_at FROM summaries WHERE meeting_id = ?1 ORDER BY updated_at DESC",
    )?;
    let rows = stmt.query_map([meeting_id.to_string()], |r| {
        let at_s: String = r.get(2)?;
        Ok(SummaryRecord {
            template: r.get(0)?,
            summary: r.get(1)?,
            updated_at: parse_dt(&at_s),
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

fn get_beats_from_conn(conn: &Connection, meeting_id: Uuid) -> Result<Vec<MeetingBeat>> {
    let mut stmt = conn.prepare(
        "SELECT id, title, summary, start_ms, cited_segment_ids_json
         FROM beats WHERE meeting_id = ?1 ORDER BY seq ASC, start_ms ASC",
    )?;
    let rows = stmt.query_map([meeting_id.to_string()], |r| {
        let cited_j: String = r.get(4)?;
        Ok(MeetingBeat {
            id: r.get(0)?,
            meeting_id,
            title: r.get(1)?,
            summary: r.get(2)?,
            start_ms: r.get(3)?,
            cited_segment_ids: serde_json::from_str(&cited_j).unwrap_or_default(),
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

pub fn get_slides_from_conn(conn: &Connection, meeting_id: Uuid) -> Result<Vec<MeetingSlide>> {
    let mut stmt = conn.prepare(
        "SELECT id, offset_ms, captured_at, app_bundle, window_title, text, terms_json, thumb_path
         FROM slides WHERE meeting_id = ?1 ORDER BY offset_ms ASC",
    )?;
    let rows = stmt.query_map([meeting_id.to_string()], |r| {
        let captured_s: String = r.get(2)?;
        let terms_j: String = r.get(6)?;
        let thumb_path: String = r.get(7)?;
        Ok(MeetingSlide {
            id: r.get(0)?,
            meeting_id,
            offset_ms: r.get(1)?,
            captured_at: parse_dt(&captured_s),
            app_bundle: r.get(3)?,
            window_title: r.get(4)?,
            text: r.get(5)?,
            terms: serde_json::from_str(&terms_j).unwrap_or_default(),
            thumb_url: String::new(),
            thumb_path,
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

fn list_meetings_from_conn(conn: &Connection, exclude_no_mcp: bool) -> Result<Vec<MeetingSummaryRow>> {
    let sql = if exclude_no_mcp {
        "SELECT id, title, started_at, ended_at, segment_count, tags_json, speakers_json,
                has_bookmarks, no_mcp, no_external_llm, no_external_context,
                has_audio, has_slides, audio_duration_ms, polish_state, languages_json
         FROM meetings WHERE no_mcp = 0 ORDER BY started_at DESC"
    } else {
        "SELECT id, title, started_at, ended_at, segment_count, tags_json, speakers_json,
                has_bookmarks, no_mcp, no_external_llm, no_external_context,
                has_audio, has_slides, audio_duration_ms, polish_state, languages_json
         FROM meetings ORDER BY started_at DESC"
    };
    let mut stmt = conn.prepare(sql)?;
    let rows = stmt.query_map([], |r| {
        let id_s: String = r.get(0)?;
        let started_s: String = r.get(2)?;
        let ended_s: Option<String> = r.get(3)?;
        let tags_j: String = r.get(5)?;
        let spk_j: String = r.get(6)?;
        let langs_j: String = r.get(15)?;
        let started_at = parse_dt(&started_s);
        let ended_at = ended_s.as_deref().map(parse_dt);
        let audio_dur: Option<i64> = r.get(13)?;
        let duration_ms = audio_dur.or_else(|| {
            ended_at.map(|e| (e - started_at).num_milliseconds().max(0))
        });
        Ok(MeetingSummaryRow {
            id: Uuid::parse_str(&id_s).unwrap_or_else(|_| Uuid::new_v4()),
            title: r.get(1)?,
            started_at,
            ended_at,
            segment_count: r.get::<_, i64>(4)? as usize,
            tags: serde_json::from_str(&tags_j).unwrap_or_default(),
            speakers: serde_json::from_str(&spk_j).unwrap_or_default(),
            has_bookmarks: r.get::<_, i64>(7)? != 0,
            duration_ms,
            has_audio: r.get::<_, i64>(11)? != 0,
            has_slides: r.get::<_, i64>(12)? != 0,
            no_mcp: r.get::<_, i64>(8)? != 0,
            no_external_llm: r.get::<_, i64>(9)? != 0,
            no_external_context: r.get::<_, i64>(10)? != 0,
            polish_state: r.get(14)?,
            dominant_languages: serde_json::from_str(&langs_j).unwrap_or_default(),
        })
    })?;
    let mut out = Vec::new();
    for r in rows {
        out.push(r?);
    }
    Ok(out)
}

pub fn build_fts_query(raw: &str) -> String {
    let tokens: Vec<String> = raw
        .split(|c: char| !c.is_alphanumeric())
        .filter(|t| !t.is_empty())
        .take(12)
        .map(|t| format!("\"{}\"*", t.to_lowercase()))
        .collect();
    tokens.join(" ")
}

fn hybrid_search_on_conn(
    conn: &Connection,
    query: &str,
    speaker: Option<&str>,
    query_vec: Option<(&str, &[f32])>,
    limit: usize,
    exclude_no_mcp: bool,
    live_meeting: Option<&Meeting>,
) -> Result<Vec<MeetingSearchHit>> {
    let max_hits = limit.clamp(1, 100);
    let q_trimmed = query.trim();
    let spk_lower = speaker
        .map(|s| s.trim().to_lowercase())
        .filter(|s| !s.is_empty());

    if q_trimmed.is_empty() && spk_lower.is_none() {
        return Ok(vec![]);
    }

    let mut hit_map: HashMap<Uuid, MeetingSearchHit> = HashMap::new();
    let mut score_map: HashMap<Uuid, f32> = HashMap::new();

    // 1. Optional live in-memory meeting search.
    if let Some(live) = live_meeting {
        if !(exclude_no_mcp && live.no_mcp) {
            if let Some(hit) = crate::storage::search_one_meeting_mem(
                live,
                &q_trimmed.to_lowercase(),
                spk_lower.as_deref(),
            ) {
                score_map.insert(hit.meeting_id, 1.5);
                hit_map.insert(hit.meeting_id, hit);
            }
        }
    }

    // Speaker-only filter shortcut.
    if q_trimmed.is_empty() {
        let spk = spk_lower.as_deref().unwrap_or_default();
        let rows = list_meetings_from_conn(conn, exclude_no_mcp)?;
        for row in rows {
            if hit_map.contains_key(&row.id) {
                continue;
            }
            if !row.speakers.iter().any(|s| s.to_lowercase() == spk) {
                continue;
            }
            let first_seg: Option<(String, String, Option<i64>)> = conn
                .query_row(
                    "SELECT id, dutch, offset_ms FROM segments
                     WHERE meeting_id = ?1 AND lower(speaker) = ?2 AND is_final = 1
                     ORDER BY seq ASC LIMIT 1",
                    params![row.id.to_string(), spk],
                    |r| Ok((r.get(0)?, r.get(1)?, r.get(2)?)),
                )
                .optional()?;
            let (matched_segment_id, snippet, offset_ms) = match first_seg {
                Some((sid, txt, off)) => (
                    Uuid::parse_str(&sid).ok(),
                    truncate_snippet(&txt, "", 140),
                    off,
                ),
                None => (None, row.title.clone(), None),
            };
            hit_map.insert(
                row.id,
                MeetingSearchHit {
                    meeting_id: row.id,
                    title: row.title,
                    started_at: row.started_at,
                    tags: row.tags,
                    speakers: row.speakers,
                    matched_segment_id,
                    matched_speaker: Some(spk.to_string()),
                    snippet,
                    match_count: 1,
                    score: 1.0,
                    match_source: "transcript".to_string(),
                    offset_ms,
                },
            );
            score_map.insert(row.id, 1.0);
        }
        let mut out: Vec<MeetingSearchHit> = hit_map.into_values().collect();
        out.sort_by(|a, b| b.started_at.cmp(&a.started_at));
        out.truncate(max_hits);
        return Ok(out);
    }

    // 2. FTS5 BM25 lexical ranking.
    let fts_q = build_fts_query(q_trimmed);
    if !fts_q.is_empty() {
        let sql = if exclude_no_mcp {
            "SELECT f.meeting_id, f.segment_id, f.source, f.speaker, f.text,
                    m.title, m.started_at, m.tags_json, m.speakers_json, bm25(meetings_fts) AS rank
             FROM meetings_fts f
             JOIN meetings m ON m.id = f.meeting_id
             WHERE meetings_fts MATCH ?1 AND m.no_mcp = 0
             ORDER BY rank ASC
             LIMIT 120"
        } else {
            "SELECT f.meeting_id, f.segment_id, f.source, f.speaker, f.text,
                    m.title, m.started_at, m.tags_json, m.speakers_json, bm25(meetings_fts) AS rank
             FROM meetings_fts f
             JOIN meetings m ON m.id = f.meeting_id
             WHERE meetings_fts MATCH ?1
             ORDER BY rank ASC
             LIMIT 120"
        };
        if let Ok(mut stmt) = conn.prepare(sql) {
            if let Ok(rows) = stmt.query_map([&fts_q], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, String>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, String>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, String>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, String>(8)?,
                ))
            }) {
                let q_lower = q_trimmed.to_lowercase();
                for (idx, row) in rows.flatten().enumerate() {
                    let (mid_s, sid_s, source, spk, txt, title, started_s, tags_j, spks_j) = row;
                    let Ok(mid) = Uuid::parse_str(&mid_s) else {
                        continue;
                    };
                    let speakers: Vec<String> = serde_json::from_str(&spks_j).unwrap_or_default();
                    if let Some(filter_spk) = spk_lower.as_deref() {
                        if !speakers.iter().any(|s| s.to_lowercase() == filter_spk) {
                            continue;
                        }
                    }
                    let rrf = 1.0 / (60.0 + idx as f32 + 1.0);
                    *score_map.entry(mid).or_insert(0.0) += rrf * 1.4;
                    let entry = hit_map.entry(mid).or_insert_with(|| {
                        let matched_segment_id = if source == "transcript" {
                            Uuid::parse_str(&sid_s).ok()
                        } else {
                            None
                        };
                        let matched_speaker = if !spk.trim().is_empty() {
                            Some(spk.clone())
                        } else {
                            None
                        };
                        let offset_ms = if source == "transcript" && !sid_s.is_empty() {
                            conn.query_row(
                                "SELECT offset_ms FROM segments WHERE id = ?1",
                                [&sid_s],
                                |rr| rr.get::<_, Option<i64>>(0),
                            )
                            .ok()
                            .flatten()
                        } else if source == "slide" && !sid_s.is_empty() {
                            conn.query_row(
                                "SELECT offset_ms FROM slides WHERE id = ?1",
                                [&sid_s],
                                |rr| rr.get::<_, i64>(0),
                            )
                            .ok()
                        } else {
                            None
                        };
                        MeetingSearchHit {
                            meeting_id: mid,
                            title,
                            started_at: parse_dt(&started_s),
                            tags: serde_json::from_str(&tags_j).unwrap_or_default(),
                            speakers,
                            matched_segment_id,
                            matched_speaker,
                            snippet: truncate_snippet(&txt, &q_lower, 140),
                            match_count: 0,
                            score: 0.0,
                            match_source: source,
                            offset_ms,
                        }
                    });
                    entry.match_count += 1;
                }
            }
        }
    }

    // 3. Vector cosine scan over matching embedding model space (never mixes models!).
    if let Some((model, q_vec)) = query_vec {
        let sql = if exclude_no_mcp {
            "SELECT e.meeting_id, e.segment_id, e.source, e.offset_ms, e.text, e.vec_blob,
                    m.title, m.started_at, m.tags_json, m.speakers_json
             FROM embeddings e
             JOIN meetings m ON m.id = e.meeting_id
             WHERE e.model = ?1 AND m.no_mcp = 0"
        } else {
            "SELECT e.meeting_id, e.segment_id, e.source, e.offset_ms, e.text, e.vec_blob,
                    m.title, m.started_at, m.tags_json, m.speakers_json
             FROM embeddings e
             JOIN meetings m ON m.id = e.meeting_id
             WHERE e.model = ?1"
        };
        if let Ok(mut stmt) = conn.prepare(sql) {
            let mut scored: Vec<(f32, Uuid, Option<Uuid>, String, Option<i64>, String, String, String, String, String)> =
                Vec::new();
            if let Ok(rows) = stmt.query_map([model], |r| {
                Ok((
                    r.get::<_, String>(0)?,
                    r.get::<_, Option<String>>(1)?,
                    r.get::<_, String>(2)?,
                    r.get::<_, Option<i64>>(3)?,
                    r.get::<_, String>(4)?,
                    r.get::<_, Vec<u8>>(5)?,
                    r.get::<_, String>(6)?,
                    r.get::<_, String>(7)?,
                    r.get::<_, String>(8)?,
                    r.get::<_, String>(9)?,
                ))
            }) {
                for row in rows.flatten() {
                    let (mid_s, sid_s, src, off, txt, blob, title, started_s, tags_j, spks_j) = row;
                    let sim = embeddings::dot_blob_query(&blob, q_vec);
                    if sim < 0.22 {
                        continue;
                    }
                    let Ok(mid) = Uuid::parse_str(&mid_s) else {
                        continue;
                    };
                    if let Some(filter_spk) = spk_lower.as_deref() {
                        let spks: Vec<String> = serde_json::from_str(&spks_j).unwrap_or_default();
                        if !spks.iter().any(|s| s.to_lowercase() == filter_spk) {
                            continue;
                        }
                    }
                    scored.push((
                        sim,
                        mid,
                        sid_s.and_then(|s| Uuid::parse_str(&s).ok()),
                        src,
                        off,
                        txt,
                        title,
                        started_s,
                        tags_j,
                        spks_j,
                    ));
                }
            }
            scored.sort_by(|a, b| b.0.total_cmp(&a.0));
            let q_lower = q_trimmed.to_lowercase();
            for (rank, (sim, mid, sid, src, off, txt, title, started_s, tags_j, spks_j)) in
                scored.into_iter().take(60).enumerate()
            {
                let rrf = 1.0 / (60.0 + rank as f32 + 1.0);
                *score_map.entry(mid).or_insert(0.0) += rrf + sim * 0.01;
                hit_map.entry(mid).or_insert_with(|| MeetingSearchHit {
                    meeting_id: mid,
                    title,
                    started_at: parse_dt(&started_s),
                    tags: serde_json::from_str(&tags_j).unwrap_or_default(),
                    speakers: serde_json::from_str(&spks_j).unwrap_or_default(),
                    matched_segment_id: sid,
                    matched_speaker: None,
                    snippet: truncate_snippet(&txt, &q_lower, 140),
                    match_count: 1,
                    score: sim,
                    match_source: if src == "slide" {
                        "slide".to_string()
                    } else {
                        "semantic".to_string()
                    },
                    offset_ms: off,
                });
            }
        }
    }

    let mut hits: Vec<MeetingSearchHit> = hit_map
        .into_values()
        .map(|mut h| {
            h.score = *score_map.get(&h.meeting_id).unwrap_or(&h.score);
            h
        })
        .collect();
    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| b.started_at.cmp(&a.started_at))
    });
    hits.truncate(max_hits);
    Ok(hits)
}

fn speaker_dossier_on_conn(
    conn: &Connection,
    profile_id: Option<&str>,
    name: Option<&str>,
    exclude_no_mcp: bool,
) -> Result<SpeakerDossier> {
    let clean_name = name.map(str::trim).filter(|s| !s.is_empty());
    let clean_pid = profile_id.map(str::trim).filter(|s| !s.is_empty());
    if clean_name.is_none() && clean_pid.is_none() {
        return Err(anyhow!("profile_id or name is required"));
    }

    let where_no_mcp = if exclude_no_mcp { "AND m.no_mcp = 0" } else { "" };
    let sql = if clean_pid.is_some() {
        format!(
            "SELECT DISTINCT m.id, m.title, m.started_at, COALESCE(m.summary, '')
             FROM segments s
             JOIN meetings m ON m.id = s.meeting_id
             WHERE s.speaker_profile_id = ?1 {where_no_mcp}
             ORDER BY m.started_at DESC"
        )
    } else {
        format!(
            "SELECT DISTINCT m.id, m.title, m.started_at, COALESCE(m.summary, '')
             FROM segments s
             JOIN meetings m ON m.id = s.meeting_id
             WHERE lower(s.speaker) = lower(?1) {where_no_mcp}
             ORDER BY m.started_at DESC"
        )
    };
    let needle = clean_pid.or(clean_name).unwrap_or_default().to_string();
    let mut stmt = conn.prepare(&sql)?;
    let rows = stmt.query_map([&needle], |r| {
        Ok((
            r.get::<_, String>(0)?,
            r.get::<_, String>(1)?,
            r.get::<_, String>(2)?,
            r.get::<_, String>(3)?,
        ))
    })?;

    let mut recent_meetings = Vec::new();
    let mut open_items = Vec::new();
    let mut last_seen_at = None;
    let mut total_count = 0usize;
    let name_lower = clean_name.unwrap_or(&needle).to_lowercase();

    for row in rows.flatten() {
        let (mid_s, title, started_s, summary) = row;
        total_count += 1;
        let started_at = parse_dt(&started_s);
        if last_seen_at.is_none() {
            last_seen_at = Some(started_at);
        }
        if recent_meetings.len() < 8 {
            let snippet = if !summary.trim().is_empty() {
                truncate_snippet(&summary, "", 140)
            } else {
                let first_line: Option<String> = conn
                    .query_row(
                        "SELECT dutch FROM segments WHERE meeting_id = ?1 AND (speaker_profile_id = ?2 OR lower(speaker) = lower(?2)) ORDER BY seq DESC LIMIT 1",
                        params![mid_s, needle],
                        |rr| rr.get(0),
                    )
                    .ok();
                truncate_snippet(&first_line.unwrap_or_default(), "", 140)
            };
            if let Ok(meeting_id) = Uuid::parse_str(&mid_s) {
                recent_meetings.push(DossierMeetingRef {
                    meeting_id,
                    title,
                    started_at,
                    snippet,
                });
            }
        }
        if open_items.len() < 6 && !summary.is_empty() {
            for line in summary.lines() {
                let t = line.trim();
                if (t.starts_with("- [ ]") || t.starts_with("* [ ]"))
                    && (t.to_lowercase().contains(&name_lower) || open_items.len() < 3)
                {
                    let cleaned = t
                        .trim_start_matches("- [ ]")
                        .trim_start_matches("* [ ]")
                        .trim()
                        .to_string();
                    if !cleaned.is_empty() && !open_items.contains(&cleaned) {
                        open_items.push(cleaned);
                        if open_items.len() >= 6 {
                            break;
                        }
                    }
                }
            }
        }
    }

    Ok(SpeakerDossier {
        profile_id: clean_pid.map(str::to_string),
        name: clean_name.unwrap_or(&needle).to_string(),
        meeting_count: total_count,
        last_seen_at,
        recent_meetings,
        open_items,
    })
}

/// Non-destructive merge preserving `user_edited` text, `manual_speaker_lock` speakers,
/// and `bookmarked` flags from the existing meeting.
pub fn merge_polished_segments(
    meeting: &mut Meeting,
    polished: &[Segment],
    apply_text: bool,
    apply_speakers: bool,
) {
    if polished.is_empty() {
        return;
    }
    let existing_by_id: HashMap<Uuid, Segment> = meeting
        .segments
        .iter()
        .cloned()
        .map(|s| (s.id, s))
        .collect();
    let bookmarked_offsets: Vec<i64> = meeting
        .segments
        .iter()
        .filter(|s| s.bookmarked)
        .filter_map(|s| {
            s.offset_ms
                .or_else(|| Some((s.started_at - meeting.started_at).num_milliseconds().max(0)))
        })
        .collect();

    if apply_text {
        let mut merged = Vec::with_capacity(polished.len());
        for p in polished {
            let mut next = p.clone();
            next.revision = Some("polished".to_string());
            if let Some(old) = existing_by_id.get(&p.id) {
                if old.user_edited {
                    next.dutch = old.dutch.clone();
                    next.english = old.english.clone();
                    next.user_edited = true;
                }
                if old.manual_speaker_lock || !apply_speakers {
                    next.speaker = old.speaker.clone();
                    next.speaker_profile_id = old.speaker_profile_id.clone();
                    next.speaker_cluster_id = old.speaker_cluster_id.clone();
                    next.speaker_color = old.speaker_color.clone();
                    next.speaker_confidence = old.speaker_confidence;
                    next.is_self = old.is_self;
                    next.manual_speaker_lock = old.manual_speaker_lock;
                }
                next.bookmarked = old.bookmarked;
            } else if let Some(off) = next.offset_ms {
                if bookmarked_offsets.iter().any(|&b| (b - off).abs() <= 2500) {
                    next.bookmarked = true;
                }
            }
            merged.push(next);
        }
        meeting.segments = merged;
    } else if apply_speakers {
        for seg in &mut meeting.segments {
            if seg.manual_speaker_lock {
                continue;
            }
            let seg_off = seg
                .offset_ms
                .unwrap_or_else(|| (seg.started_at - meeting.started_at).num_milliseconds().max(0));
            let matched = polished.iter().find(|p| p.id == seg.id).or_else(|| {
                polished
                    .iter()
                    .filter(|p| p.channel == seg.channel)
                    .min_by_key(|p| (p.offset_ms.unwrap_or(0) - seg_off).abs())
                    .filter(|p| (p.offset_ms.unwrap_or(0) - seg_off).abs() <= 3000)
            });
            if let Some(p) = matched {
                seg.speaker = p.speaker.clone();
                seg.speaker_profile_id = p.speaker_profile_id.clone();
                seg.speaker_cluster_id = p.speaker_cluster_id.clone();
                seg.speaker_color = p.speaker_color.clone();
                seg.speaker_confidence = p.speaker_confidence;
                seg.is_self = p.is_self;
            }
        }
    }
}

fn parse_dt(s: &str) -> DateTime<Utc> {
    DateTime::parse_from_rfc3339(s)
        .map(|d| d.with_timezone(&Utc))
        .unwrap_or_else(|_| Utc::now())
}

fn truncate_snippet(text: &str, needle_lower: &str, max_chars: usize) -> String {
    let normalized = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let chars: Vec<char> = normalized.chars().collect();
    if chars.is_empty() {
        return String::new();
    }
    if chars.len() <= max_chars {
        return normalized;
    }
    let pos = if needle_lower.is_empty() {
        0
    } else {
        normalized
            .to_lowercase()
            .find(needle_lower)
            .map(|b| normalized[..b].chars().count())
            .unwrap_or(0)
    };
    let start = pos.saturating_sub(max_chars / 3);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_seg(dutch: &str, speaker: &str, offset_ms: i64) -> Segment {
        Segment {
            id: Uuid::new_v4(),
            started_at: Utc::now(),
            dutch: dutch.into(),
            english: Some(format!("EN: {dutch}")),
            speaker: Some(speaker.into()),
            speaker_id: None,
            speaker_profile_id: Some("p1".into()),
            speaker_cluster_id: Some("c1".into()),
            speaker_color: Some("#58b8ff".into()),
            speaker_confidence: Some(0.8),
            channel: Some("sys".into()),
            language: Some("nl".into()),
            is_self: false,
            stable_text: None,
            bookmarked: false,
            user_edited: false,
            manual_speaker_lock: false,
            offset_ms: Some(offset_ms),
            revision: Some("draft".into()),
            words: Vec::new(),
            avg_logprob: None,
            confidence_source: None,
            is_final: true,
        }
    }

    #[test]
    fn lossless_migration_and_hybrid_search_and_no_mcp() {
        let root = std::env::temp_dir().join(format!("otd_db_test_{}", Uuid::new_v4()));
        let legacy_dir = root.join("meetings");
        let backup_dir = root.join("meetings_backup_v1");
        std::fs::create_dir_all(&legacy_dir).unwrap();

        let mut m1 = Meeting::new("Roadmap Sync".into());
        m1.tags = vec!["backend".into()];
        let mut s1 = mk_seg("We moeten de database migratie vrijdag afronden", "Alice", 1000);
        s1.bookmarked = true;
        m1.segments.push(s1);
        m1.segments.push(mk_seg("Prima, ik regel de tests", "Bob", 5000));
        crate::storage::save_meeting(&legacy_dir, &m1).unwrap();

        let mut m2 = Meeting::new("Private HR Review".into());
        m2.no_mcp = true;
        m2.segments.push(mk_seg("Confidential salary discussion migratie", "Alice", 500));
        crate::storage::save_meeting(&legacy_dir, &m2).unwrap();

        let db = Database::open_and_migrate(&root).unwrap();
        assert!(backup_dir.exists());
        let rows = db.list_meetings().unwrap();
        assert_eq!(rows.len(), 2);

        let mcp_rows = db.list_recent_meetings_for_mcp(10).unwrap();
        assert_eq!(mcp_rows.len(), 1);
        assert_eq!(mcp_rows[0].title, "Roadmap Sync");

        // Index embeddings
        let chunks = embeddings::build_meeting_chunks(&m1, &[]);
        let emb_rows: Vec<_> = chunks
            .into_iter()
            .map(|(cid, src, sid, off, txt)| {
                let v = embeddings::embed_local(&txt);
                (cid, src, sid, off, txt, v)
            })
            .collect();
        db.upsert_embeddings(m1.id, embeddings::LOCAL_MODEL_ID, &emb_rows)
            .unwrap();

        let qv = embeddings::embed_local("migratie");
        let hits = db
            .hybrid_search("migratie", None, Some((embeddings::LOCAL_MODEL_ID, &qv)), 10, false, None)
            .unwrap();
        assert_eq!(hits.len(), 2);

        let mcp_hits = db
            .hybrid_search("migratie", None, Some((embeddings::LOCAL_MODEL_ID, &qv)), 10, true, None)
            .unwrap();
        assert_eq!(mcp_hits.len(), 1);
        assert_eq!(mcp_hits[0].meeting_id, m1.id);

        // Cached per-template summaries
        db.save_summary(
            m1.id,
            &SummaryRecord {
                template: "executive".into(),
                summary: "Exec summary".into(),
                updated_at: Utc::now(),
            },
        )
        .unwrap();
        db.save_summary(
            m1.id,
            &SummaryRecord {
                template: "actions".into(),
                summary: "- [ ] **Bob**: tests".into(),
                updated_at: Utc::now(),
            },
        )
        .unwrap();
        let sums = db.get_summaries(m1.id).unwrap();
        assert_eq!(sums.len(), 2);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn polish_merge_preserves_user_edits_and_manual_locks() {
        let mut m = Meeting::new("Sync".into());
        let mut edited_seg = mk_seg("Custom corrected term", "Speaker 1", 1000);
        edited_seg.user_edited = true;
        edited_seg.manual_speaker_lock = true;
        edited_seg.bookmarked = true;
        let orig_id = edited_seg.id;

        let plain_seg = mk_seg("rough draft", "Speaker 2", 4000);
        let plain_id = plain_seg.id;
        m.segments = vec![edited_seg, plain_seg];

        let mut p1 = mk_seg("machine rewrite should NOT clobber", "Wrong Auto", 1050);
        p1.id = orig_id;
        let mut p2 = mk_seg("Crisp polished line", "Alice", 4020);
        p2.id = plain_id;

        merge_polished_segments(&mut m, &[p1, p2], true, true);
        assert_eq!(m.segments[0].dutch, "Custom corrected term");
        assert_eq!(m.segments[0].speaker.as_deref(), Some("Speaker 1"));
        assert!(m.segments[0].bookmarked);
        assert_eq!(m.segments[1].dutch, "Crisp polished line");
        assert_eq!(m.segments[1].speaker.as_deref(), Some("Alice"));
    }

    #[test]
    fn fts_query_sanitizes_punctuation() {
        assert_eq!(build_fts_query("C++ API: Q3-plan!"), "\"c\"* \"api\"* \"q3\"* \"plan\"*");
        assert_eq!(build_fts_query("   "), "");
    }

    #[test]
    fn v2_to_v3_migration_preserves_data_and_supports_context_tables() {
        let root = std::env::temp_dir().join(format!("otd_v3_mig_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let db_path = root.join("dutchie.db");
        let mid = Uuid::new_v4();
        let sid = Uuid::new_v4();
        let now = Utc::now().to_rfc3339();

        // Build an authentic v2.0 schema database without v3 columns or tables.
        {
            let conn = open_rw_connection(&db_path).unwrap();
            conn.execute_batch(
                "CREATE TABLE kv_meta (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                 CREATE TABLE meetings (
                    id TEXT PRIMARY KEY, title TEXT NOT NULL, started_at TEXT NOT NULL,
                    ended_at TEXT, summary TEXT, summary_updated_at TEXT, summary_template TEXT,
                    title_edited INTEGER NOT NULL DEFAULT 0, notes TEXT NOT NULL DEFAULT '',
                    tags_json TEXT NOT NULL DEFAULT '[]', speaker_names_json TEXT NOT NULL DEFAULT '{}',
                    chat_json TEXT NOT NULL DEFAULT '[]', cost_json TEXT NOT NULL DEFAULT '{}',
                    no_mcp INTEGER NOT NULL DEFAULT 0, has_audio INTEGER NOT NULL DEFAULT 0,
                    has_slides INTEGER NOT NULL DEFAULT 0, audio_duration_ms INTEGER,
                    polish_state TEXT, calendar_event_id TEXT, attendees_json TEXT NOT NULL DEFAULT '[]',
                    segment_count INTEGER NOT NULL DEFAULT 0, has_bookmarks INTEGER NOT NULL DEFAULT 0,
                    speakers_json TEXT NOT NULL DEFAULT '[]', languages_json TEXT NOT NULL DEFAULT '[]'
                 );
                 CREATE TABLE segments (
                    id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL REFERENCES meetings(id) ON DELETE CASCADE,
                    seq INTEGER NOT NULL, started_at TEXT NOT NULL, dutch TEXT NOT NULL, english TEXT,
                    speaker TEXT, speaker_id INTEGER, speaker_profile_id TEXT, speaker_cluster_id TEXT,
                    speaker_color TEXT, speaker_confidence REAL, channel TEXT, language TEXT,
                    is_self INTEGER NOT NULL DEFAULT 0, bookmarked INTEGER NOT NULL DEFAULT 0,
                    user_edited INTEGER NOT NULL DEFAULT 0, manual_speaker_lock INTEGER NOT NULL DEFAULT 0,
                    offset_ms INTEGER, revision TEXT, is_final INTEGER NOT NULL DEFAULT 1
                 );
                 CREATE TABLE draft_segments (
                    id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL, seq INTEGER NOT NULL,
                    started_at TEXT NOT NULL, dutch TEXT NOT NULL, english TEXT, speaker TEXT,
                    speaker_cluster_id TEXT, channel TEXT, language TEXT, offset_ms INTEGER
                 );
                 CREATE TABLE summaries (
                    meeting_id TEXT NOT NULL, template TEXT NOT NULL, summary TEXT NOT NULL,
                    updated_at TEXT NOT NULL, PRIMARY KEY (meeting_id, template)
                 );
                 CREATE TABLE beats (
                    id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL, seq INTEGER NOT NULL,
                    title TEXT NOT NULL, summary TEXT NOT NULL, start_ms INTEGER NOT NULL,
                    cited_segment_ids_json TEXT NOT NULL DEFAULT '[]'
                 );
                 CREATE TABLE slides (
                    id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL, offset_ms INTEGER NOT NULL,
                    captured_at TEXT NOT NULL, app_bundle TEXT NOT NULL DEFAULT '',
                    window_title TEXT NOT NULL DEFAULT '', text TEXT NOT NULL DEFAULT '',
                    terms_json TEXT NOT NULL DEFAULT '[]', thumb_path TEXT NOT NULL DEFAULT ''
                 );
                 CREATE TABLE polish_queue (
                    meeting_id TEXT PRIMARY KEY, priority INTEGER NOT NULL DEFAULT 0,
                    state TEXT NOT NULL DEFAULT 'queued', attempts INTEGER NOT NULL DEFAULT 0,
                    last_error TEXT, updated_at TEXT NOT NULL
                 );
                 CREATE TABLE polish_revisions (
                    meeting_id TEXT PRIMARY KEY, payload_json TEXT NOT NULL, created_at TEXT NOT NULL
                 );
                 CREATE TABLE embeddings (
                    chunk_id TEXT PRIMARY KEY, meeting_id TEXT NOT NULL, source TEXT NOT NULL,
                    segment_id TEXT, offset_ms INTEGER, model TEXT NOT NULL, dim INTEGER NOT NULL,
                    text TEXT NOT NULL, vec_blob BLOB NOT NULL
                 );
                 CREATE VIRTUAL TABLE meetings_fts USING fts5(
                    meeting_id UNINDEXED, segment_id UNINDEXED, source UNINDEXED, speaker, text,
                    tokenize='unicode61 remove_diacritics 2'
                 );
                 PRAGMA user_version = 2;",
            )
            .unwrap();
            conn.execute(
                "INSERT INTO meetings (id, title, started_at, segment_count) VALUES (?1, 'Legacy V2', ?2, 1)",
                params![mid.to_string(), now],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO segments (id, meeting_id, seq, started_at, dutch, is_final) VALUES (?1, ?2, 0, ?3, 'Hallo wereld', 1)",
                params![sid.to_string(), mid.to_string(), now],
            )
            .unwrap();
        }

        // Open with v3 schema migration (run twice to verify idempotency).
        let db = Database::open_at(&db_path).unwrap();
        let _db2 = Database::open_at(&db_path).unwrap();
        let ver: i32 = db
            .open_read_only()
            .unwrap()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ver, SCHEMA_VERSION);

        let loaded = db.load_meeting(mid).unwrap();
        assert_eq!(loaded.title, "Legacy V2");
        assert!(!loaded.no_external_llm);
        assert!(!loaded.no_external_context);
        assert_eq!(loaded.segments.len(), 1);
        assert_eq!(loaded.segments[0].dutch, "Hallo wereld");

        let (llm, ctx, mcp) = db.set_privacy_flags(mid, Some(true), Some(true), None).unwrap();
        assert!(llm && ctx && !mcp);

        let pack = ContextPack {
            meeting_id: mid,
            terms: vec!["Kubernetes".into()],
            people: vec!["Alex".into()],
            brief_md: "Rollout notes".into(),
            sources: vec![],
            created_at: Utc::now(),
        };
        db.save_context_pack(&pack).unwrap();
        let got = db.load_context_pack(mid).unwrap().unwrap();
        assert_eq!(got.terms, vec!["Kubernetes"]);

        let doc_txt = "Sprint migration checklist for Q4 gateway rollout.";
        let (dc, cc) = db
            .replace_folder_docs(
                "/tmp/demo",
                &[ContextDocRecord {
                    doc_id: "d1".into(),
                    folder_path: "/tmp/demo".into(),
                    file_path: "/tmp/demo/notes.md".into(),
                    title: "notes.md".into(),
                    content: doc_txt.into(),
                    mtime_unix: 100,
                    indexed_at: now.clone(),
                }],
                &[ContextDocChunkRow {
                    chunk_id: "d1:0".into(),
                    doc_id: "d1".into(),
                    folder_path: "/tmp/demo".into(),
                    model: embeddings::LOCAL_MODEL_ID.into(),
                    text: doc_txt.into(),
                    vec: embeddings::embed_local(doc_txt),
                }],
            )
            .unwrap();
        assert_eq!((dc, cc), (1, 1));
        let hits = db.search_context_docs("gateway rollout", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].title, "notes.md");

        db.remove_folder_docs("/tmp/demo").unwrap();
        assert!(db.search_context_docs("gateway rollout", 5).unwrap().is_empty());
        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn merge_meetings_tx_preserves_slides_beats_drafts_notes_and_clears_stale_summaries() {
        let root = std::env::temp_dir().join(format!("otd_merge_tx_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let db = Database::open_at(&root.join("test.db")).unwrap();

        let t0 = Utc::now() - chrono::Duration::minutes(30);
        let t1 = t0 + chrono::Duration::minutes(10);

        let mut src = Meeting::new("Part 1".into());
        src.started_at = t0;
        src.ended_at = Some(t0 + chrono::Duration::minutes(8));
        src.notes = "Notes from part one".into();
        src.tags = vec!["alpha".into(), "shared".into()];
        src.attendees = vec!["Alex".into()];
        src.no_external_llm = true;
        let mut s_pol = mk_seg("First sentence", "Alex", 1000);
        s_pol.started_at = t0 + chrono::Duration::seconds(1);
        s_pol.revision = Some("polished".into());
        let s_pol_id = s_pol.id;
        src.segments = vec![s_pol];
        src.beats = vec![MeetingBeat {
            id: "b1".into(),
            meeting_id: src.id,
            title: "Opening".into(),
            summary: "Intro".into(),
            start_ms: 2000,
            cited_segment_ids: vec![s_pol_id],
        }];
        db.save_meeting(&src).unwrap();
        // Ensure immutable draft_segments row exists for polished source segment.
        {
            let conn = db.writer.lock();
            conn.execute(
                "INSERT INTO draft_segments (id, meeting_id, seq, started_at, dutch, offset_ms)
                 VALUES (?1, ?2, 0, ?3, 'Original raw first', 1000)",
                params![s_pol_id.to_string(), src.id.to_string(), t0.to_rfc3339()],
            )
            .unwrap();
        }
        db.insert_slide(&MeetingSlide {
            id: "sl_src".into(),
            meeting_id: src.id,
            offset_ms: 3000,
            captured_at: t0,
            app_bundle: "us.zoom.xos".into(),
            window_title: "Deck".into(),
            text: "Architecture diagram".into(),
            terms: vec!["Envoy".into()],
            thumb_path: "/tmp/old/sl.jpg".into(),
            thumb_url: String::new(),
        })
        .unwrap();
        db.save_summary(
            src.id,
            &SummaryRecord {
                template: "executive".into(),
                summary: "Stale src summary".into(),
                updated_at: t0,
            },
        )
        .unwrap();

        let mut tgt = Meeting::new("Part 2".into());
        tgt.started_at = t1;
        tgt.ended_at = Some(t1 + chrono::Duration::minutes(12));
        tgt.notes = "Notes from part two".into();
        tgt.tags = vec!["Shared".into(), "beta".into()];
        tgt.attendees = vec!["Sam".into()];
        let mut s2 = mk_seg("Second sentence", "Sam", 5000);
        s2.started_at = t1 + chrono::Duration::seconds(5);
        tgt.segments = vec![s2];
        tgt.beats = vec![MeetingBeat {
            id: "b2".into(),
            meeting_id: tgt.id,
            title: "Follow-up".into(),
            summary: "Next steps".into(),
            start_ms: 5000,
            cited_segment_ids: vec![],
        }];
        db.save_meeting(&tgt).unwrap();
        db.save_summary(
            tgt.id,
            &SummaryRecord {
                template: "executive".into(),
                summary: "Stale tgt summary".into(),
                updated_at: t1,
            },
        )
        .unwrap();

        let merged = db
            .merge_meetings_tx(
                src.id,
                tgt.id,
                &[("/tmp/old/sl.jpg".into(), "/tmp/new/sl.jpg".into())],
                true,
            )
            .unwrap();

        assert!(db.load_meeting(src.id).is_err(), "source must be deleted");
        assert_eq!(merged.started_at, t0);
        assert_eq!(merged.segments.len(), 2);
        assert_eq!(merged.segments[0].dutch, "First sentence");
        assert_eq!(merged.segments[0].offset_ms, Some(1000));
        assert_eq!(merged.segments[1].offset_ms, Some(605_000));
        assert_eq!(merged.notes, "Notes from part two\n\n---\n\nNotes from part one");
        assert_eq!(merged.tags, vec!["Shared", "beta", "alpha"]);
        assert_eq!(merged.attendees, vec!["Sam", "Alex"]);
        assert!(merged.has_audio);
        assert!(merged.no_external_llm, "strictest privacy flag preserved");
        assert!(merged.summary.is_none());
        assert!(db.get_summaries(tgt.id).unwrap().is_empty(), "stale summaries cleared");

        let beats = db.get_beats(tgt.id).unwrap();
        assert_eq!(beats.len(), 2);
        assert_eq!(beats[0].id, "b1");
        assert_eq!(beats[0].start_ms, 2000);
        assert_eq!(beats[1].id, "b2");
        assert_eq!(beats[1].start_ms, 605_000);

        let slides = db.get_slides(tgt.id).unwrap();
        assert_eq!(slides.len(), 1);
        assert_eq!(slides[0].id, "sl_src");
        assert_eq!(slides[0].thumb_path, "/tmp/new/sl.jpg");

        let draft_count: i64 = db
            .open_read_only()
            .unwrap()
            .query_row(
                "SELECT COUNT(*) FROM draft_segments WHERE meeting_id = ?1 AND id = ?2",
                params![tgt.id.to_string(), s_pol_id.to_string()],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(draft_count, 1, "source draft_segments preserved across merge");

        let hits = db
            .hybrid_search("Architecture diagram", None, None, 5, false, None)
            .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].meeting_id, tgt.id);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn v3_to_v4_restores_auto_repaired_segments_without_touching_user_edits() {
        let root = std::env::temp_dir().join(format!("otd_v4_heal_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let db_path = root.join("test.db");
        let mid = Uuid::new_v4();
        let s_auto = Uuid::new_v4();
        let s_human = Uuid::new_v4();
        let s_nl_keep_en = Uuid::new_v4();
        let now = Utc::now().to_rfc3339();

        // Populate a v3 DB with 2 auto-mutated segments (one EN with raw_english, one NL without)
        // and 1 user_edited segment that MUST NOT be touched.
        {
            let db = Database::open_at(&db_path).unwrap();
            let conn = db.writer.lock();
            conn.execute(
                "INSERT INTO meetings (id, title, started_at, segment_count) VALUES (?1, 'Call', ?2, 3)",
                params![mid.to_string(), now],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO segments (id, meeting_id, seq, started_at, dutch, english, raw_dutch, raw_english, ai_corrections_json, user_edited, is_final)
                 VALUES (?1, ?2, 0, ?3, 'WrongTerm spoken', 'WrongTerm spoken', 'CorrectWord spoken', 'CorrectWord spoken', '[{\"id\":\"c1\",\"from\":\"CorrectWord\",\"to\":\"WrongTerm\"}]', 0, 1)",
                params![s_auto.to_string(), mid.to_string(), now],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO segments (id, meeting_id, seq, started_at, dutch, english, raw_dutch, raw_english, ai_corrections_json, user_edited, is_final)
                 VALUES (?1, ?2, 1, ?3, 'FoutWoord gezegd', 'English stays intact', 'GoedWoord gezegd', NULL, '[{\"id\":\"c2\",\"from\":\"GoedWoord\",\"to\":\"FoutWoord\"}]', 0, 1)",
                params![s_nl_keep_en.to_string(), mid.to_string(), now],
            )
            .unwrap();
            conn.execute(
                "INSERT INTO segments (id, meeting_id, seq, started_at, dutch, english, raw_dutch, raw_english, ai_corrections_json, user_edited, is_final)
                 VALUES (?1, ?2, 2, ?3, 'Human Edit', 'Human Edit', 'Old Raw', 'Old Raw', '[{\"id\":\"c3\",\"from\":\"Old\",\"to\":\"Human\"}]', 1, 1)",
                params![s_human.to_string(), mid.to_string(), now],
            )
            .unwrap();
            conn.pragma_update(None, "user_version", 3).unwrap();
        }

        // Reopen triggers migrate_v3_to_v4 idempotently.
        let db = Database::open_at(&db_path).unwrap();
        let loaded = db.load_meeting(mid).unwrap();
        assert_eq!(loaded.segments[0].dutch, "CorrectWord spoken");
        assert_eq!(loaded.segments[0].english.as_deref(), Some("CorrectWord spoken"));
        assert_eq!(loaded.segments[1].dutch, "GoedWoord gezegd");
        assert_eq!(loaded.segments[1].english.as_deref(), Some("English stays intact"));
        assert_eq!(loaded.segments[2].dutch, "Human Edit");

        let remaining_auto: i64 = db
            .open_read_only()
            .unwrap()
            .query_row(
                "SELECT COUNT(*) FROM segments WHERE user_edited = 0 AND ai_corrections_json != '[]'",
                [],
                |r| r.get(0),
            )
            .unwrap();
        assert_eq!(remaining_auto, 0);

        let fts_hits = db.hybrid_search("CorrectWord", None, None, 5, false, None).unwrap();
        assert_eq!(fts_hits.len(), 1);
        assert_eq!(fts_hits[0].meeting_id, mid);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn delete_single_and_all_slides_cleans_fts_and_preserves_meeting() {
        let root = std::env::temp_dir().join(format!("otd_slide_db_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let db = Database::open_at(&root.join("test.db")).unwrap();

        let mut m = Meeting::new("Deck Review".into());
        m.has_audio = true;
        m.segments.push(mk_seg("Spoken transcript stays intact", "Alex", 1000));
        db.save_meeting(&m).unwrap();

        let sl1 = MeetingSlide {
            id: "sl_1".into(),
            meeting_id: m.id,
            offset_ms: 2000,
            captured_at: Utc::now(),
            app_bundle: "us.zoom.xos".into(),
            window_title: "Slide 1".into(),
            text: "UnicornTokenOne architecture".into(),
            terms: vec![],
            thumb_path: "/tmp/s1.jpg".into(),
            thumb_url: String::new(),
        };
        let sl2 = MeetingSlide {
            id: "sl_2".into(),
            meeting_id: m.id,
            offset_ms: 5000,
            captured_at: Utc::now(),
            app_bundle: "us.zoom.xos".into(),
            window_title: "Slide 2".into(),
            text: "UnicornTokenTwo roadmap".into(),
            terms: vec![],
            thumb_path: "/tmp/s2.jpg".into(),
            thumb_url: String::new(),
        };
        db.insert_slide(&sl1).unwrap();
        db.insert_slide(&sl2).unwrap();
        let emb_rows = vec![
            (
                format!("{}:sl:sl_1", m.id),
                "slide".to_string(),
                None,
                Some(2000),
                sl1.text.clone(),
                embeddings::embed_local(&sl1.text),
            ),
            (
                format!("{}:sl:sl_2", m.id),
                "slide".to_string(),
                None,
                Some(5000),
                sl2.text.clone(),
                embeddings::embed_local(&sl2.text),
            ),
        ];
        db.upsert_embeddings(m.id, embeddings::LOCAL_MODEL_ID, &emb_rows)
            .unwrap();

        // Single delete removes sl_1, keeps sl_2 & has_slides = true.
        assert_eq!(db.delete_slide(m.id, "sl_1").unwrap().as_deref(), Some("/tmp/s1.jpg"));
        assert!(db.delete_slide(m.id, "missing").unwrap().is_none());
        assert_eq!(db.get_slides(m.id).unwrap().len(), 1);
        assert!(db.hybrid_search("UnicornTokenOne", None, None, 5, false, None).unwrap().is_empty());
        assert_eq!(db.hybrid_search("UnicornTokenTwo", None, None, 5, false, None).unwrap().len(), 1);
        assert!(db.list_meetings().unwrap()[0].has_slides);

        // Clear-all removes sl_2, clears has_slides, preserves transcript & has_audio.
        let (deleted, paths) = db.delete_meeting_slides(m.id).unwrap();
        assert_eq!(deleted, 1);
        assert_eq!(paths, vec!["/tmp/s2.jpg"]);
        assert!(db.get_slides(m.id).unwrap().is_empty());
        assert!(db.hybrid_search("UnicornTokenTwo", None, None, 5, false, None).unwrap().is_empty());
        let row = &db.list_meetings().unwrap()[0];
        assert!(!row.has_slides);
        assert!(row.has_audio);
        assert_eq!(db.load_meeting(m.id).unwrap().segments.len(), 1);

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn v4_to_v5_dictations_crud_and_50_row_cap() {
        let root = std::env::temp_dir().join(format!("otd_dict_db_{}", Uuid::new_v4()));
        std::fs::create_dir_all(&root).unwrap();
        let db = Database::open_at(&root.join("test.db")).unwrap();
        let ver: i32 = db
            .open_read_only()
            .unwrap()
            .query_row("PRAGMA user_version", [], |r| r.get(0))
            .unwrap();
        assert_eq!(ver, 5);

        let base = Utc::now();
        for i in 0..55 {
            let rec = DictationRecord {
                id: format!("d_{i:02}"),
                created_at: (base + chrono::Duration::seconds(i)).to_rfc3339(),
                mode: "clean".into(),
                raw_text: format!("raw {i}"),
                text: format!("clean {i}"),
                language: Some("en".into()),
                app_name: "Slack".into(),
                app_bundle: "com.tinyspeck.slackmacgap".into(),
                duration_ms: 2100,
                latency_ms: 340,
                pasted: true,
                during_meeting: i % 2 == 0,
                stt_engine: "parakeet-v3".into(),
            };
            db.save_dictation(&rec).unwrap();
        }
        let rows = db.list_dictations(50).unwrap();
        assert_eq!(rows.len(), 50, "must auto-prune to latest 50 rows");
        assert_eq!(rows[0].id, "d_54");
        assert_eq!(rows[49].id, "d_05");
        assert!(db.get_dictation("d_00").unwrap().is_none());
        assert_eq!(db.get_dictation("d_54").unwrap().unwrap().text, "clean 54");

        db.delete_dictation("d_54").unwrap();
        assert_eq!(db.list_dictations(50).unwrap().len(), 49);
        db.clear_dictations().unwrap();
        assert!(db.list_dictations(50).unwrap().is_empty());

        let _ = std::fs::remove_dir_all(&root);
    }
}
