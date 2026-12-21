//! Local opt-in / auto-expiring dual-track audio (.m4a) and slide thumbnail media store.
//!
//! All media lives strictly outside SQLite under `<app_data_dir>/media/{meeting_id}/`
//! with restrictive Unix permissions (`0o700` dirs, `0o600` files) and macOS Time Machine
//! exclusion (`NSURLIsExcludedFromBackupKey`).

use std::collections::HashSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{Duration, SystemTime};

use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use uuid::Uuid;

use crate::macos_window;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ArchiveStats {
    pub total_bytes: u64,
    pub file_count: usize,
}

pub fn archive_dir(data_dir: &Path) -> PathBuf {
    data_dir.join("media")
}

pub fn meeting_media_dir(data_dir: &Path, id: Uuid) -> PathBuf {
    archive_dir(data_dir).join(id.to_string())
}

pub fn meeting_audio_path(data_dir: &Path, id: Uuid) -> PathBuf {
    meeting_media_dir(data_dir, id).join("audio.m4a")
}

#[allow(dead_code)]
pub fn slides_dir(data_dir: &Path, id: Uuid) -> PathBuf {
    meeting_media_dir(data_dir, id).join("slides")
}

#[cfg(unix)]
fn set_mode(path: &Path, mode: u32) {
    use std::os::unix::fs::PermissionsExt;
    let _ = fs::set_permissions(path, fs::Permissions::from_mode(mode));
}

#[cfg(not(unix))]
fn set_mode(_path: &Path, _mode: u32) {}

/// Ensure `media/`, `media/{id}/`, and `media/{id}/slides/` exist with `0o700` permissions
/// and Time Machine exclusion set.
pub fn prepare_meeting_media_dir(data_dir: &Path, id: Uuid) -> Result<PathBuf> {
    let root = archive_dir(data_dir);
    fs::create_dir_all(&root).with_context(|| format!("create archive root {root:?}"))?;
    set_mode(&root, 0o700);
    let _ = macos_window::exclude_from_backup(&root);

    let mdir = meeting_media_dir(data_dir, id);
    fs::create_dir_all(&mdir).with_context(|| format!("create meeting media dir {mdir:?}"))?;
    set_mode(&mdir, 0o700);
    let _ = macos_window::exclude_from_backup(&mdir);

    let sdir = mdir.join("slides");
    fs::create_dir_all(&sdir).with_context(|| format!("create slides dir {sdir:?}"))?;
    set_mode(&sdir, 0o700);
    let _ = macos_window::exclude_from_backup(&sdir);

    Ok(mdir)
}

/// Apply `0o600` permissions + Time Machine exclusion to a finished `.m4a` recording
/// and return its exact byte size.
pub fn finalize_audio_file(path: &Path) -> Result<u64> {
    let meta = fs::metadata(path).with_context(|| format!("stat audio file {path:?}"))?;
    set_mode(path, 0o600);
    let _ = macos_window::exclude_from_backup(path);
    Ok(meta.len())
}

/// Delete all local media (audio + slide thumbnails) for a single meeting.
pub fn delete_meeting_media(data_dir: &Path, id: Uuid) -> Result<()> {
    let mdir = meeting_media_dir(data_dir, id);
    if mdir.exists() {
        fs::remove_dir_all(&mdir).with_context(|| format!("remove media dir {mdir:?}"))?;
    }
    Ok(())
}

/// Delete only the `.m4a` recording (keeping transcript and slide thumbnails intact).
pub fn delete_meeting_audio(data_dir: &Path, id: Uuid) -> Result<()> {
    let path = meeting_audio_path(data_dir, id);
    if path.exists() {
        fs::remove_file(&path).with_context(|| format!("remove audio file {path:?}"))?;
    }
    // Also clean up any incomplete temp file left after an unclean exit.
    let tmp = path.with_extension("m4a.tmp");
    if tmp.exists() {
        let _ = fs::remove_file(&tmp);
    }
    Ok(())
}

/// Delete every stored `.m4a` audio file across all meetings, returning total bytes freed.
/// Leaves transcripts and slide thumbnails intact.
pub fn wipe_all_audio(data_dir: &Path) -> Result<u64> {
    let root = archive_dir(data_dir);
    if !root.exists() {
        return Ok(0);
    }
    let mut freed = 0u64;
    for entry in fs::read_dir(&root).with_context(|| format!("read_dir {root:?}"))? {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        for name in ["audio.m4a", "audio.m4a.tmp"] {
            let f = p.join(name);
            if f.exists() {
                if let Ok(meta) = fs::metadata(&f) {
                    freed = freed.saturating_add(meta.len());
                }
                let _ = fs::remove_file(&f);
            }
        }
    }
    Ok(freed)
}

/// Aggregate byte size and file count of retained `.m4a` audio files.
pub fn stats(data_dir: &Path) -> ArchiveStats {
    let root = archive_dir(data_dir);
    if !root.exists() {
        return ArchiveStats::default();
    }
    let mut total_bytes = 0u64;
    let mut file_count = 0usize;
    if let Ok(entries) = fs::read_dir(&root) {
        for entry in entries.flatten() {
            let audio = entry.path().join("audio.m4a");
            if let Ok(meta) = fs::metadata(&audio) {
                if meta.is_file() {
                    total_bytes = total_bytes.saturating_add(meta.len());
                    file_count += 1;
                }
            }
        }
    }
    ArchiveStats {
        total_bytes,
        file_count,
    }
}

/// Enforce retention policy across all stored `.m4a` files, returning bytes freed.
/// Supported policies:
/// - `"off"`: keep zero audio files (removes existing recordings immediately)
/// - `"after_polish"`: delete recordings whose UUID is in `polished_ids`
/// - `"7d"`: delete recordings older than 7 days
/// - `"30d"`: delete recordings older than 30 days
/// - `"forever"`: keep all recordings
pub fn sweep_expired(
    data_dir: &Path,
    retention: &str,
    polished_ids: &HashSet<Uuid>,
) -> Result<u64> {
    let root = archive_dir(data_dir);
    if !root.exists() {
        return Ok(0);
    }
    let policy = retention.trim().to_ascii_lowercase();
    if policy == "forever" {
        return Ok(0);
    }
    if policy == "off" {
        return wipe_all_audio(data_dir);
    }

    let max_age = match policy.as_str() {
        "7d" => Some(Duration::from_secs(7 * 24 * 3600)),
        "30d" => Some(Duration::from_secs(30 * 24 * 3600)),
        "after_polish" => None,
        _ => Some(Duration::from_secs(7 * 24 * 3600)),
    };

    let now = SystemTime::now();
    let mut freed = 0u64;
    for entry in fs::read_dir(&root).with_context(|| format!("read_dir {root:?}"))? {
        let entry = match entry {
            Ok(e) => e,
            Err(_) => continue,
        };
        let p = entry.path();
        if !p.is_dir() {
            continue;
        }
        let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        let Ok(meeting_id) = Uuid::parse_str(name) else {
            continue;
        };
        let audio = p.join("audio.m4a");
        if !audio.exists() {
            continue;
        }
        let meta = match fs::metadata(&audio) {
            Ok(m) => m,
            Err(_) => continue,
        };
        let should_delete = if policy == "after_polish" {
            polished_ids.contains(&meeting_id)
        } else if let Some(limit) = max_age {
            meta.modified()
                .ok()
                .and_then(|m| now.duration_since(m).ok())
                .map(|age| age > limit)
                .unwrap_or(false)
        } else {
            false
        };
        if should_delete {
            let sz = meta.len();
            if fs::remove_file(&audio).is_ok() {
                freed = freed.saturating_add(sz);
            }
        }
    }
    Ok(freed)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prepare_stats_sweep_and_wipe_work_cleanly() {
        let dir = std::env::temp_dir().join(format!("otd_archive_{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();

        let id1 = Uuid::new_v4();
        let id2 = Uuid::new_v4();
        prepare_meeting_media_dir(&dir, id1).unwrap();
        prepare_meeting_media_dir(&dir, id2).unwrap();

        let a1 = meeting_audio_path(&dir, id1);
        let a2 = meeting_audio_path(&dir, id2);
        fs::write(&a1, vec![1u8; 1024]).unwrap();
        fs::write(&a2, vec![2u8; 2048]).unwrap();
        let s1 = finalize_audio_file(&a1).unwrap();
        let s2 = finalize_audio_file(&a2).unwrap();
        assert_eq!(s1, 1024);
        assert_eq!(s2, 2048);

        let st = stats(&dir);
        assert_eq!(st.file_count, 2);
        assert_eq!(st.total_bytes, 3072);

        // after_polish only removes polished meeting id1
        let polished = HashSet::from([id1]);
        let freed = sweep_expired(&dir, "after_polish", &polished).unwrap();
        assert_eq!(freed, 1024);
        assert!(!a1.exists());
        assert!(a2.exists());

        // wipe removes remainder
        let freed_all = wipe_all_audio(&dir).unwrap();
        assert_eq!(freed_all, 2048);
        assert_eq!(stats(&dir).file_count, 0);

        let _ = fs::remove_dir_all(&dir);
    }
}
