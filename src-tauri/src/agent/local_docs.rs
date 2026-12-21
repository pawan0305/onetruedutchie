//! Read-only local context folder indexer (`.md`, `.txt`, `.json`, `.csv`, `.eml`).
//! Works Day 1 without external IT connectors — indexes notes, saved emails, and docs
//! into SQLite `context_docs` + `context_docs_fts` + `context_doc_embeddings`.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};
use std::path::Path;
use std::time::UNIX_EPOCH;

use anyhow::{anyhow, Result};
use chrono::Utc;

use crate::db::{ContextDocChunkRow, ContextDocRecord, Database};
use crate::embeddings;
use crate::state::ContextFolderInfo;

const ALLOWED_EXTS: &[&str] = &["md", "txt", "json", "csv", "eml"];
const MAX_DEPTH: usize = 6;
const MAX_FILES_PER_FOLDER: usize = 500;
const MAX_FILE_BYTES: u64 = 256 * 1024;
const CHUNK_CHARS: usize = 600;

fn doc_id_for_path(path: &str) -> String {
    let mut h = DefaultHasher::new();
    path.hash(&mut h);
    format!("doc_{:016x}", h.finish())
}

fn should_skip_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "node_modules" | "target" | "dist" | "build" | "__pycache__" | ".git"
        )
}

fn collect_files(dir: &Path, depth: usize, out: &mut Vec<std::path::PathBuf>) {
    if depth > MAX_DEPTH || out.len() >= MAX_FILES_PER_FOLDER {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= MAX_FILES_PER_FOLDER {
            break;
        }
        let path = entry.path();
        let name = entry.file_name();
        let name_s = name.to_string_lossy();
        if path.is_dir() {
            if !should_skip_dir(&name_s) {
                collect_files(&path, depth + 1, out);
            }
            continue;
        }
        if name_s.starts_with('.') {
            continue;
        }
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        if !ALLOWED_EXTS.contains(&ext.as_str()) {
            continue;
        }
        if let Ok(meta) = std::fs::metadata(&path) {
            if meta.is_file() && meta.len() > 0 && meta.len() <= MAX_FILE_BYTES {
                out.push(path);
            }
        }
    }
}

fn strip_eml_headers(raw: &str) -> String {
    // Keep Subject/From/Date plus body text cleanly for search.
    let mut header_summary = Vec::new();
    let mut body_start = 0usize;
    for (idx, line) in raw.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            body_start = idx + 1;
            break;
        }
        let lower = trimmed.to_ascii_lowercase();
        if lower.starts_with("subject:") || lower.starts_with("from:") || lower.starts_with("date:") {
            header_summary.push(trimmed.to_string());
        }
    }
    let body: String = raw
        .lines()
        .skip(body_start)
        .take(400)
        .collect::<Vec<_>>()
        .join("\n");
    if header_summary.is_empty() {
        body
    } else {
        format!("{}\n\n{body}", header_summary.join("\n"))
    }
}

fn chunk_text(text: &str) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut cur = String::new();
    for para in text.split('\n') {
        let line = para.trim();
        if line.is_empty() {
            continue;
        }
        if !cur.is_empty() && cur.len() + line.len() + 1 > CHUNK_CHARS {
            chunks.push(std::mem::take(&mut cur));
        }
        if !cur.is_empty() {
            cur.push('\n');
        }
        let capped: String = line.chars().take(CHUNK_CHARS).collect();
        cur.push_str(&capped);
    }
    if !cur.trim().is_empty() {
        chunks.push(cur);
    }
    chunks
}

pub fn index_folder(db: &Database, folder_path: &str) -> Result<ContextFolderInfo> {
    let root = Path::new(folder_path);
    if !root.exists() || !root.is_dir() {
        return Err(anyhow!("context folder does not exist or is not a directory: {folder_path}"));
    }
    let mut files = Vec::new();
    collect_files(root, 0, &mut files);
    let now = Utc::now().to_rfc3339();
    let mut docs = Vec::new();
    let mut chunks = Vec::new();

    for path in files {
        let Ok(bytes) = std::fs::read(&path) else {
            continue;
        };
        let raw = String::from_utf8_lossy(&bytes).to_string();
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .map(|e| e.to_ascii_lowercase())
            .unwrap_or_default();
        let content = if ext == "eml" {
            strip_eml_headers(&raw)
        } else {
            raw
        };
        let content_capped: String = content.chars().take(24_000).collect();
        if content_capped.trim().is_empty() {
            continue;
        }
        let file_path = path.to_string_lossy().to_string();
        let title = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("document")
            .to_string();
        let mtime_unix = std::fs::metadata(&path)
            .ok()
            .and_then(|m| m.modified().ok())
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        let doc_id = doc_id_for_path(&file_path);

        for (i, ch) in chunk_text(&content_capped).into_iter().take(24).enumerate() {
            let vec = embeddings::embed_local(&ch);
            chunks.push(ContextDocChunkRow {
                chunk_id: format!("{doc_id}:{i}"),
                doc_id: doc_id.clone(),
                folder_path: folder_path.to_string(),
                model: embeddings::LOCAL_MODEL_ID.to_string(),
                text: ch,
                vec,
            });
        }
        docs.push(ContextDocRecord {
            doc_id,
            folder_path: folder_path.to_string(),
            file_path,
            title,
            content: content_capped,
            mtime_unix,
            indexed_at: now.clone(),
        });
    }

    let (doc_count, chunk_count) = db.replace_folder_docs(folder_path, &docs, &chunks)?;
    Ok(ContextFolderInfo {
        path: folder_path.to_string(),
        doc_count,
        chunk_count,
        last_indexed_at: Some(now),
    })
}

pub fn reindex_all_folders(db: &Database, folders: &[String]) -> Result<(usize, usize)> {
    let mut total_docs = 0usize;
    let mut total_chunks = 0usize;
    for folder in folders {
        if let Ok(info) = index_folder(db, folder) {
            total_docs += info.doc_count;
            total_chunks += info.chunk_count;
        }
    }
    Ok((total_docs, total_chunks))
}

#[cfg(test)]
mod tests {
    use super::*;
    use uuid::Uuid;

    #[test]
    fn indexes_supported_files_and_skips_dotfiles_and_binaries() {
        let root = std::env::temp_dir().join(format!("otd_ctx_docs_{}", Uuid::new_v4()));
        std::fs::create_dir_all(root.join(".hidden")).unwrap();
        std::fs::write(root.join("architecture.md"), "# API Gateway\nMigrating ingress routes to Envoy.").unwrap();
        std::fs::write(
            root.join("thread.eml"),
            "From: alex@example.com\nSubject: Release Window\nDate: Mon\n\nTarget deploy is Tuesday 10:00 CET.",
        )
        .unwrap();
        std::fs::write(root.join(".hidden/secret.md"), "Should not be indexed").unwrap();
        std::fs::write(root.join("image.png"), vec![0u8, 159, 146, 150]).unwrap();

        let db_path = root.join("test.db");
        let db = Database::open_at(&db_path).unwrap();
        let info = index_folder(&db, root.to_str().unwrap()).unwrap();
        assert_eq!(info.doc_count, 2);
        assert!(info.chunk_count >= 2);

        let hits = db.search_context_docs("Envoy ingress", 5).unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].title, "architecture.md");

        let eml_hits = db.search_context_docs("Tuesday deploy", 5).unwrap();
        assert_eq!(eml_hits.len(), 1);
        assert_eq!(eml_hits[0].title, "thread.eml");

        let _ = std::fs::remove_dir_all(&root);
    }
}
