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

/// Stage-copy `source`'s slide thumbnails (and `.m4a` audio if `target` has none) into
/// `media/{target}/` so `merge_meetings_tx` is rollback-safe before deleting `source`.
/// Returns `(thumb_path_rewrites, adopted_audio, staged_files_for_rollback)`.
pub fn stage_copy_media_for_merge(
    data_dir: &Path,
    source: Uuid,
    target: Uuid,
) -> Result<(Vec<(String, String)>, bool, Vec<PathBuf>)> {
    let src_dir = meeting_media_dir(data_dir, source);
    if !src_dir.exists() {
        return Ok((Vec::new(), false, Vec::new()));
    }
    let mut rewrites = Vec::new();
    let mut staged = Vec::new();
    let mut adopted_audio = false;

    let src_slides = src_dir.join("slides");
    let src_audio = src_dir.join("audio.m4a");
    let tgt_audio = meeting_audio_path(data_dir, target);

    let has_slides_to_copy = src_slides.exists()
        && fs::read_dir(&src_slides)
            .map(|mut d| d.next().is_some())
            .unwrap_or(false);
    let need_audio_copy = src_audio.exists() && !tgt_audio.exists();

    if !has_slides_to_copy && !need_audio_copy {
        return Ok((rewrites, false, staged));
    }

    prepare_meeting_media_dir(data_dir, target)?;

    if has_slides_to_copy {
        let tgt_slides = slides_dir(data_dir, target);
        let prefix = &source.to_string()[..8];
        for entry in fs::read_dir(&src_slides)?.flatten() {
            let old_path = entry.path();
            if !old_path.is_file() {
                continue;
            }
            let Some(name) = old_path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let mut dst = tgt_slides.join(name);
            if dst.exists() {
                dst = tgt_slides.join(format!("{prefix}_{name}"));
            }
            fs::copy(&old_path, &dst)
                .with_context(|| format!("copy slide {old_path:?} -> {dst:?}"))?;
            set_mode(&dst, 0o600);
            let _ = macos_window::exclude_from_backup(&dst);
            rewrites.push((
                old_path.to_string_lossy().to_string(),
                dst.to_string_lossy().to_string(),
            ));
            staged.push(dst);
        }
    }

    if need_audio_copy {
        fs::copy(&src_audio, &tgt_audio)
            .with_context(|| format!("copy audio {src_audio:?} -> {tgt_audio:?}"))?;
        let _ = finalize_audio_file(&tgt_audio);
        adopted_audio = true;
        staged.push(tgt_audio);
    }

    Ok((rewrites, adopted_audio, staged))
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

/// Safely unlink a single slide thumbnail strictly inside `media/{id}/slides/`.
/// Refuses any path outside that directory to prevent path traversal.
pub fn delete_slide_thumb(data_dir: &Path, id: Uuid, thumb_path: &str) -> Result<bool> {
    let raw = thumb_path.trim();
    if raw.is_empty() {
        return Ok(false);
    }
    let sdir = slides_dir(data_dir, id);
    if !sdir.exists() {
        return Ok(false);
    }
    let candidate = Path::new(raw);
    if !candidate.exists() {
        return Ok(false);
    }
    let sdir_canon = fs::canonicalize(&sdir).with_context(|| format!("canonicalize {sdir:?}"))?;
    let target_canon =
        fs::canonicalize(candidate).with_context(|| format!("canonicalize {candidate:?}"))?;
    if !target_canon.starts_with(&sdir_canon) {
        anyhow::bail!("refusing to delete file outside meeting slides dir");
    }
    if target_canon.is_file() {
        fs::remove_file(&target_canon)
            .with_context(|| format!("remove slide thumb {target_canon:?}"))?;
        return Ok(true);
    }
    Ok(false)
}

/// Delete all slide thumbnails for a meeting (`media/{id}/slides/`), leaving `audio.m4a` intact.
pub fn delete_meeting_slides_dir(data_dir: &Path, id: Uuid) -> Result<()> {
    let sdir = slides_dir(data_dir, id);
    if sdir.exists() {
        fs::remove_dir_all(&sdir).with_context(|| format!("remove slides dir {sdir:?}"))?;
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

    #[test]
    fn delete_slide_thumb_blocks_traversal_and_preserves_audio() {
        let dir = std::env::temp_dir().join(format!("otd_slide_del_{}", Uuid::new_v4()));
        fs::create_dir_all(&dir).unwrap();
        let mid = Uuid::new_v4();
        prepare_meeting_media_dir(&dir, mid).unwrap();

        let audio = meeting_audio_path(&dir, mid);
        fs::write(&audio, b"audio-bytes").unwrap();
        let s1 = slides_dir(&dir, mid).join("slide1.jpg");
        fs::write(&s1, b"img1").unwrap();
        let outside = dir.join("secret.txt");
        fs::write(&outside, b"keep").unwrap();

        assert!(delete_slide_thumb(&dir, mid, outside.to_str().unwrap()).is_err());
        assert!(outside.exists(), "outside file must never be deleted");

        let traversal = format!("{}/../../../secret.txt", slides_dir(&dir, mid).to_string_lossy());
        assert!(delete_slide_thumb(&dir, mid, &traversal).is_err() || outside.exists());
        assert!(outside.exists());

        assert!(delete_slide_thumb(&dir, mid, s1.to_str().unwrap()).unwrap());
        assert!(!s1.exists());
        assert!(audio.exists());

        let s2 = slides_dir(&dir, mid).join("slide2.jpg");
        fs::write(&s2, b"img2").unwrap();
        delete_meeting_slides_dir(&dir, mid).unwrap();
        assert!(!s2.exists());
        assert!(audio.exists(), "clearing slides must preserve audio.m4a");

        let _ = fs::remove_dir_all(&dir);
    }
}
