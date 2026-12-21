use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use base64::Engine as _;
use serde_json::json;
use tauri::{AppHandle, State};
use uuid::Uuid;

use crate::audio;
use crate::commands::AssignSpeakerResult;
use crate::private_server::{self, AssignSpeakerPayload, ReidentifySegmentUpdate, SpeakerProfile};
use crate::settings;
use crate::state::{
    AppState, Meeting, Segment, SegmentSpeakerSnapshot, SpeakerDossier, SpeakerUndoEntry,
    UnknownSpeakerCluster,
};

#[tauri::command]
pub async fn list_speakers() -> Result<Vec<SpeakerProfile>, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    private_server::list_speakers(&url, &token)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn enroll_voice_sample(
    name: String,
    is_self: bool,
    seconds: Option<f32>,
    target_profile_id: Option<String>,
    app: AppHandle,
    state: State<'_, Arc<AppState>>,
) -> Result<SpeakerProfile, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    let _enroll_guard = state.inner().begin_mic_enroll();
    let pcm = audio::capture_mic_sample(&app, seconds.unwrap_or(5.0))
        .await
        .map_err(|e| e.to_string())?;
    drop(_enroll_guard);
    let audio_b64 = base64::engine::general_purpose::STANDARD.encode(&pcm);
    private_server::enroll_speaker(
        &url,
        &token,
        &name,
        &audio_b64,
        is_self,
        None,
        target_profile_id,
    )
    .await
    .map_err(|e| e.to_string())
}

fn same_visual_speaker_group(a: &Segment, b: &Segment) -> bool {
    if a.channel != b.channel {
        return false;
    }
    match (&a.speaker_cluster_id, &b.speaker_cluster_id) {
        (Some(ca), Some(cb)) => ca == cb,
        _ => a.speaker == b.speaker && a.is_self == b.is_self,
    }
}

pub(crate) fn collect_speaker_assign_ids(
    segments: &[Segment],
    segment_id: Uuid,
    scope: &str,
) -> Option<(Option<String>, String, HashSet<Uuid>)> {
    let idx = segments.iter().rposition(|s| s.id == segment_id)?;
    let target = &segments[idx];
    let cid = target.speaker_cluster_id.clone();
    let color = target
        .speaker_color
        .clone()
        .unwrap_or_else(|| "#58b8ff".into());

    let ids: HashSet<Uuid> = match scope {
        "cluster" => {
            if let Some(c) = &cid {
                segments
                    .iter()
                    .filter(|s| s.speaker_cluster_id.as_deref() == Some(c.as_str()))
                    .map(|s| s.id)
                    .collect()
            } else {
                HashSet::from([segment_id])
            }
        }
        "from_here_all" => {
            if let Some(c) = &cid {
                segments[idx..]
                    .iter()
                    .filter(|s| s.speaker_cluster_id.as_deref() == Some(c.as_str()))
                    .map(|s| s.id)
                    .collect()
            } else {
                HashSet::from([segment_id])
            }
        }
        "from_here" => {
            let mut set = HashSet::new();
            for s in &segments[idx..] {
                if !s.is_final {
                    continue;
                }
                if s.id == segment_id || same_visual_speaker_group(target, s) {
                    set.insert(s.id);
                } else {
                    break;
                }
            }
            if set.is_empty() {
                set.insert(segment_id);
            }
            set
        }
        _ => HashSet::from([segment_id]),
    };

    Some((cid, color, ids))
}

#[tauri::command]
#[allow(clippy::too_many_arguments)]
pub async fn assign_segment_speaker(
    meeting_id: Option<Uuid>,
    segment_id: Uuid,
    target_profile_id: Option<String>,
    new_name: Option<String>,
    is_self: Option<bool>,
    apply_to_cluster: bool,
    remember: bool,
    scope: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<AssignSpeakerResult, String> {
    let resolved_scope = match scope.as_deref().map(str::trim) {
        Some("single") => "single",
        Some("from_here") => "from_here",
        Some("from_here_all") => "from_here_all",
        Some("cluster") => "cluster",
        _ => {
            if apply_to_cluster {
                "cluster"
            } else {
                "single"
            }
        }
    };
    let is_whole_cluster = resolved_scope == "cluster";

    let is_live = state
        .current()
        .map(|h| meeting_id.map(|id| id == h.meeting.read().id).unwrap_or(true))
        .unwrap_or(false);

    let (resolved_meeting_id, cluster_id, target_color, affected_ids, mut historical_meeting) =
        if is_live {
            let handle = state.current().ok_or_else(|| "no live meeting".to_string())?;
            let m = handle.meeting.read();
            let (cid, color, ids) =
                collect_speaker_assign_ids(&m.segments, segment_id, resolved_scope)
                    .ok_or_else(|| "segment not found".to_string())?;
            (m.id, cid, color, ids, None)
        } else {
            let Some(mid) = meeting_id else {
                return Err("no meeting selected".into());
            };
            let db = Arc::clone(&state.db);
            let m = tokio::task::spawn_blocking(move || db.load_meeting(mid))
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
            let (cid, color, ids) =
                collect_speaker_assign_ids(&m.segments, segment_id, resolved_scope)
                    .ok_or_else(|| "segment not found".to_string())?;
            (m.id, cid, color, ids, Some(m))
        };

    let (server_url, server_token) = settings::read_server_config();
    let (profile_id, final_name, final_color, final_self, learned_samples, server_cluster_id) =
        if !server_url.trim().is_empty() && settings::read_compute_mode() != "local" {
            let payload = AssignSpeakerPayload {
                session_id: Some(resolved_meeting_id.to_string()),
                segment_ids: affected_ids.iter().map(|id| id.to_string()).collect(),
                cluster_id: if is_whole_cluster {
                    cluster_id.clone()
                } else {
                    None
                },
                target_profile_id: target_profile_id.clone(),
                new_name: new_name.clone(),
                is_self,
                color: None,
                remember,
            };
            let resp = private_server::assign_speaker(&server_url, &server_token, &payload)
                .await
                .map_err(|e| e.to_string())?;
            (
                resp.speaker.id,
                resp.speaker.name,
                resp.speaker.color,
                resp.speaker.is_self,
                resp.learned_samples,
                resp.cluster_id,
            )
        } else {
            let fallback_name = new_name
                .clone()
                .filter(|s| !s.trim().is_empty())
                .unwrap_or_else(|| "Speaker".into());
            (
                target_profile_id.clone(),
                fallback_name,
                target_color,
                is_self.unwrap_or(false),
                0,
                None,
            )
        };

    let new_cluster_id = if is_whole_cluster {
        server_cluster_id.or_else(|| cluster_id.clone())
    } else {
        server_cluster_id
            .or_else(|| profile_id.as_ref().map(|pid| format!("profile_{pid}")))
            .or_else(|| Some(format!("split_{}", Uuid::new_v4().simple())))
    };

    let mut updated_ids: Vec<Uuid> = Vec::with_capacity(affected_ids.len());
    let mut undo_snaps: Vec<SegmentSpeakerSnapshot> = Vec::with_capacity(affected_ids.len());
    let mut apply_updates = |m: &mut Meeting| {
        for seg in &mut m.segments {
            if affected_ids.contains(&seg.id) {
                undo_snaps.push(SegmentSpeakerSnapshot {
                    segment_id: seg.id,
                    speaker: seg.speaker.clone(),
                    speaker_profile_id: seg.speaker_profile_id.clone(),
                    speaker_cluster_id: seg.speaker_cluster_id.clone(),
                    speaker_color: seg.speaker_color.clone(),
                    speaker_confidence: seg.speaker_confidence,
                    is_self: seg.is_self,
                    manual_speaker_lock: seg.manual_speaker_lock,
                });
                seg.speaker = Some(final_name.clone());
                seg.speaker_profile_id = profile_id.clone();
                seg.speaker_cluster_id = new_cluster_id.clone();
                seg.speaker_color = Some(final_color.clone());
                seg.is_self = final_self;
                seg.manual_speaker_lock = true;
                updated_ids.push(seg.id);
            }
        }
    };

    let emit_cluster_id = new_cluster_id.clone();

    if is_live {
        if let Some(handle) = state.current() {
            {
                let mut m = handle.meeting.write();
                apply_updates(&mut m);
            }
            *state.speaker_undo.lock() = Some(SpeakerUndoEntry {
                meeting_id: resolved_meeting_id,
                snapshots: undo_snaps,
            });
            handle.mark_dirty();
            state.emit_live(
                "segment:speaker_updated",
                json!({
                    "segment_ids": updated_ids,
                    "speaker": final_name,
                    "speaker_profile_id": profile_id,
                    "speaker_cluster_id": emit_cluster_id,
                    "speaker_color": final_color,
                    "speaker_confidence": Option::<f32>::None,
                    "is_self": final_self,
                }),
            );
        }
    } else if let Some(mut meeting) = historical_meeting.take() {
        apply_updates(&mut meeting);
        *state.speaker_undo.lock() = Some(SpeakerUndoEntry {
            meeting_id: resolved_meeting_id,
            snapshots: undo_snaps,
        });
        let db = Arc::clone(&state.db);
        let to_save = meeting.clone();
        tokio::task::spawn_blocking(move || db.save_meeting(&to_save))
            .await
            .map_err(|e| e.to_string())?
            .map_err(|e| e.to_string())?;
        state.emit_main(
            "segment:speaker_updated",
            json!({
                "segment_ids": updated_ids,
                "speaker": final_name,
                "speaker_profile_id": profile_id,
                "speaker_cluster_id": emit_cluster_id,
                "speaker_color": final_color,
                "speaker_confidence": Option::<f32>::None,
                "is_self": final_self,
            }),
        );
        state.emit_main("meeting:update", meeting);
    }

    Ok(AssignSpeakerResult {
        profile_id,
        name: final_name,
        color: final_color,
        is_self: final_self,
        learned_samples,
        updated_count: updated_ids.len(),
    })
}

#[tauri::command]
pub async fn undo_last_speaker_edit(
    meeting_id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<Option<Meeting>, String> {
    let entry = {
        let mut guard = state.speaker_undo.lock();
        if guard.as_ref().map(|e| e.meeting_id) == Some(meeting_id) {
            guard.take()
        } else {
            return Ok(None);
        }
    };
    let Some(undo) = entry else {
        return Ok(None);
    };
    let map: HashMap<Uuid, SegmentSpeakerSnapshot> = undo
        .snapshots
        .into_iter()
        .map(|s| (s.segment_id, s))
        .collect();

    if let Some(handle) = state.current().filter(|h| h.meeting.read().id == meeting_id) {
        let snap = {
            let mut m = handle.meeting.write();
            for seg in &mut m.segments {
                if let Some(prev) = map.get(&seg.id) {
                    seg.speaker = prev.speaker.clone();
                    seg.speaker_profile_id = prev.speaker_profile_id.clone();
                    seg.speaker_cluster_id = prev.speaker_cluster_id.clone();
                    seg.speaker_color = prev.speaker_color.clone();
                    seg.speaker_confidence = prev.speaker_confidence;
                    seg.is_self = prev.is_self;
                    seg.manual_speaker_lock = prev.manual_speaker_lock;
                }
            }
            m.clone()
        };
        handle.mark_dirty();
        state.emit_main("meeting:update", snap.clone());
        return Ok(Some(snap));
    }

    let db = Arc::clone(&state.db);
    let updated = tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = db.load_meeting(meeting_id)?;
        for seg in &mut m.segments {
            if let Some(prev) = map.get(&seg.id) {
                seg.speaker = prev.speaker.clone();
                seg.speaker_profile_id = prev.speaker_profile_id.clone();
                seg.speaker_cluster_id = prev.speaker_cluster_id.clone();
                seg.speaker_color = prev.speaker_color.clone();
                seg.speaker_confidence = prev.speaker_confidence;
                seg.is_self = prev.is_self;
                seg.manual_speaker_lock = prev.manual_speaker_lock;
            }
        }
        db.save_meeting(&m)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    state.emit_main("meeting:update", updated.clone());
    Ok(Some(updated))
}

#[tauri::command]
pub async fn update_speaker_profile(
    speaker_id: String,
    name: Option<String>,
    color: Option<String>,
    is_self: Option<bool>,
) -> Result<SpeakerProfile, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    private_server::update_speaker(&url, &token, &speaker_id, name, color, is_self)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn merge_speaker_profiles(
    source_id: String,
    target_id: String,
) -> Result<SpeakerProfile, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    private_server::merge_speakers(&url, &token, &source_id, &target_id)
        .await
        .map_err(|e| e.to_string())
}

#[tauri::command]
pub async fn delete_speaker_profile(speaker_id: String) -> Result<(), String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    private_server::delete_speaker(&url, &token, &speaker_id)
        .await
        .map_err(|e| e.to_string())
}

pub(crate) fn apply_reidentify_updates(
    segments: &mut [Segment],
    updates: &HashMap<String, ReidentifySegmentUpdate>,
) -> usize {
    let n = segments.len();
    let mut directly_updated = vec![false; n];
    let mut updated_count = 0usize;

    for (idx, seg) in segments.iter_mut().enumerate() {
        if seg.manual_speaker_lock {
            continue;
        }
        let key = seg.id.to_string();
        if let Some(upd) = updates.get(&key) {
            seg.speaker = Some(upd.speaker.clone());
            seg.speaker_profile_id = upd.speaker_profile_id.clone();
            if let Some(cid) = &upd.speaker_cluster_id {
                seg.speaker_cluster_id = Some(cid.clone());
            }
            if let Some(col) = &upd.speaker_color {
                seg.speaker_color = Some(col.clone());
            }
            if let Some(conf) = upd.speaker_confidence {
                seg.speaker_confidence = Some(conf);
            }
            seg.is_self = upd.is_self;
            directly_updated[idx] = true;
            updated_count += 1;
        }
    }

    if updated_count == 0 {
        return 0;
    }

    const INHERIT_WINDOW_MS: i64 = 7_000;
    let mut inherited = Vec::new();
    for i in 0..n {
        if directly_updated[i] || !segments[i].is_final || segments[i].manual_speaker_lock {
            continue;
        }
        let target_ts = segments[i].started_at;
        let target_ch = segments[i].channel.as_deref();
        let mut best: Option<(i64, usize)> = None;
        for j in 0..n {
            if !directly_updated[j] || segments[j].channel.as_deref() != target_ch {
                continue;
            }
            let diff_ms = (target_ts - segments[j].started_at).num_milliseconds().abs();
            if diff_ms <= INHERIT_WINDOW_MS {
                match best {
                    None => best = Some((diff_ms, j)),
                    Some((best_ms, best_j)) => {
                        if diff_ms < best_ms || (diff_ms == best_ms && j < i && best_j > i) {
                            best = Some((diff_ms, j));
                        }
                    }
                }
            }
        }
        if let Some((_, donor_idx)) = best {
            let donor = &segments[donor_idx];
            inherited.push((
                i,
                donor.speaker.clone(),
                donor.speaker_profile_id.clone(),
                donor.speaker_cluster_id.clone(),
                donor.speaker_color.clone(),
                donor.speaker_confidence,
                donor.is_self,
            ));
        }
    }

    for (idx, speaker, profile_id, cluster_id, color, conf, is_self) in inherited {
        let seg = &mut segments[idx];
        seg.speaker = speaker;
        seg.speaker_profile_id = profile_id;
        seg.speaker_cluster_id = cluster_id;
        seg.speaker_color = color;
        seg.speaker_confidence = conf;
        seg.is_self = is_self;
        updated_count += 1;
    }

    updated_count
}

#[tauri::command]
pub async fn reidentify_meeting_speakers(
    id: Option<Uuid>,
    state: State<'_, Arc<AppState>>,
) -> Result<Meeting, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    let audio_mode = settings::read_audio_mode();

    let live_handle = state.current().filter(|h| match id {
        None => true,
        Some(want) => h.meeting.read().id == want,
    });

    let meeting_id = if let Some(h) = &live_handle {
        h.meeting.read().id
    } else if let Some(mid) = id {
        mid
    } else {
        return Err("no meeting selected".into());
    };

    let resp = private_server::reidentify_session(
        &url,
        &token,
        &meeting_id.to_string(),
        Some(&audio_mode),
    )
    .await
    .map_err(|e| e.to_string())?;

    if let Some(h) = state.current().filter(|h| h.meeting.read().id == meeting_id) {
        let snap = {
            let mut m = h.meeting.write();
            apply_reidentify_updates(&mut m.segments, &resp.updates);
            m.clone()
        };
        h.mark_dirty();
        state.emit_main("meeting:update", snap.clone());
        return Ok(snap);
    }

    let db = Arc::clone(&state.db);
    let updates = resp.updates;
    let updated = tokio::task::spawn_blocking(move || -> anyhow::Result<Meeting> {
        let mut m = db.load_meeting(meeting_id)?;
        apply_reidentify_updates(&mut m.segments, &updates);
        db.save_meeting(&m)?;
        Ok(m)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;

    state.emit_main("meeting:update", updated.clone());
    Ok(updated)
}

pub(crate) fn select_self_enroll_target(segments: &[Segment]) -> (Option<&'static str>, Option<String>) {
    if segments
        .iter()
        .any(|s| s.is_final && s.is_self && s.speaker_cluster_id.as_deref() == Some("mic_self"))
    {
        return (Some("mic"), None);
    }
    let mut counts: Vec<(String, usize)> = Vec::new();
    for seg in segments.iter().filter(|s| s.is_final && s.is_self) {
        if let Some(cid) = seg
            .speaker_cluster_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if let Some(entry) = counts.iter_mut().find(|(id, _)| id == cid) {
                entry.1 += 1;
            } else {
                counts.push((cid.to_string(), 1));
            }
        }
    }
    if let Some((best_cid, _)) = counts.into_iter().max_by_key(|(_, c)| *c) {
        return (None, Some(best_cid));
    }
    (Some("mic"), None)
}

#[tauri::command]
pub async fn enroll_self_from_meeting(
    id: Option<Uuid>,
    name: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<SpeakerProfile, String> {
    let (url, token) = settings::require_server().map_err(|e| e.to_string())?;
    let meeting = crate::commands::meetings::load_meeting_for_export(id, &state).await?;
    let (channel, self_cluster_id) = select_self_enroll_target(&meeting.segments);
    let resolved_name = name
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or(Some("You"));

    let resp = private_server::enroll_from_session(
        &url,
        &token,
        &meeting.id.to_string(),
        channel,
        self_cluster_id.as_deref(),
        resolved_name,
        true,
    )
    .await
    .map_err(|e| e.to_string())?;

    Ok(resp.speaker)
}

#[tauri::command]
pub async fn apply_meeting_polish(
    id: Uuid,
    apply_text: bool,
    apply_speakers: bool,
    state: State<'_, Arc<AppState>>,
) -> Result<Meeting, String> {
    let db = Arc::clone(&state.db);
    let updated = tokio::task::spawn_blocking(move || {
        db.apply_polish_revision(id, apply_text, apply_speakers)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())?;
    state.emit_main("meeting:update", updated.clone());
    Ok(updated)
}

/// Return Top 3 unknown / low-confidence voice clusters for calm post-call triage.
#[tauri::command]
pub async fn get_unknown_speaker_clusters(
    id: Uuid,
    state: State<'_, Arc<AppState>>,
) -> Result<Vec<UnknownSpeakerCluster>, String> {
    let db = Arc::clone(&state.db);
    let meeting = tokio::task::spawn_blocking(move || db.load_meeting(id))
        .await
        .map_err(|e| e.to_string())?
        .map_err(|e| e.to_string())?;

    // Group unmatched / low-confidence segments by cluster_id (fallback speaker label).
    let mut map: HashMap<String, (usize, i64, Vec<Uuid>, String, Option<f32>)> = HashMap::new();
    for seg in meeting.segments.iter().filter(|s| s.is_final && !s.is_self && !s.manual_speaker_lock) {
        let is_unknown = seg.speaker_profile_id.is_none()
            || seg.speaker_confidence.map(|c| c < 0.55).unwrap_or(false)
            || seg
                .speaker
                .as_deref()
                .map(|s| s.starts_with("Speaker ") || s.trim().is_empty())
                .unwrap_or(true);
        if !is_unknown {
            continue;
        }
        let cid = seg
            .speaker_cluster_id
            .clone()
            .or_else(|| seg.speaker.clone())
            .unwrap_or_else(|| "unknown".to_string());
        let entry = map.entry(cid).or_insert_with(|| (0, 0, Vec::new(), seg.dutch.clone(), seg.speaker_confidence));
        entry.0 += 1;
        entry.1 += 3000;
        if entry.2.len() < 3 {
            entry.2.push(seg.id);
        }
    }

    let mut clusters: Vec<UnknownSpeakerCluster> = map
        .into_iter()
        .map(|(cluster_id, (segment_count, total_ms, sample_segment_ids, sample_text, speaker_confidence))| {
            UnknownSpeakerCluster {
                cluster_id,
                suggested_name: None,
                segment_count,
                total_ms,
                sample_segment_ids,
                sample_text,
                speaker_confidence,
            }
        })
        .collect();
    clusters.sort_by(|a, b| b.segment_count.cmp(&a.segment_count));
    clusters.truncate(3);

    // Pre-fill suggestions from un-matched meeting attendees.
    let existing_lower: HashSet<String> = meeting
        .unique_speakers()
        .into_iter()
        .map(|s| s.to_lowercase())
        .collect();
    let unused_attendees: Vec<String> = meeting
        .attendees
        .iter()
        .filter(|a| !existing_lower.contains(&a.to_lowercase()))
        .cloned()
        .collect();
    for (cluster, att) in clusters.iter_mut().zip(unused_attendees.iter()) {
        cluster.suggested_name = Some(att.clone());
    }
    Ok(clusters)
}

#[tauri::command]
pub async fn get_speaker_dossier(
    profile_id: Option<String>,
    name: Option<String>,
    state: State<'_, Arc<AppState>>,
) -> Result<SpeakerDossier, String> {
    let db = Arc::clone(&state.db);
    tokio::task::spawn_blocking(move || {
        db.speaker_dossier(profile_id.as_deref(), name.as_deref(), false)
    })
    .await
    .map_err(|e| e.to_string())?
    .map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{DateTime, Duration as ChronoDuration, Utc};

    fn seg(ts: DateTime<Utc>, channel: &str, text: &str) -> Segment {
        Segment {
            id: Uuid::new_v4(),
            started_at: ts,
            dutch: text.into(),
            english: None,
            speaker: Some("Speaker 1".into()),
            speaker_id: None,
            speaker_profile_id: None,
            speaker_cluster_id: Some("c0".into()),
            speaker_color: Some("#888888".into()),
            speaker_confidence: None,
            channel: Some(channel.into()),
            language: Some("nl".into()),
            is_self: false,
            stable_text: None,
            bookmarked: false,
            user_edited: false,
            manual_speaker_lock: false,
            offset_ms: None,
            revision: None,
            raw_dutch: None,
            raw_english: None,
            words: Vec::new(),
            avg_logprob: None,
            confidence_source: None,
            ai_corrections: Vec::new(),
            is_final: true,
        }
    }

    #[test]
    fn reidentify_respects_manual_lock_and_7s_window() {
        let t0 = Utc::now();
        let s0 = seg(t0, "sys", "Long turn");
        let mut s1 = seg(t0 + ChronoDuration::seconds(5), "sys", "Ja klopt");
        s1.manual_speaker_lock = true;
        let s2 = seg(t0 + ChronoDuration::seconds(4), "sys", "Ok");
        let s3 = seg(t0 + ChronoDuration::seconds(4), "mic", "Hi");
        let s4 = seg(t0 + ChronoDuration::seconds(15), "sys", "Later");

        let mut segs = vec![s0.clone(), s1, s2, s3, s4];
        let mut updates = HashMap::new();
        updates.insert(
            s0.id.to_string(),
            ReidentifySegmentUpdate {
                speaker: "Alice".into(),
                speaker_profile_id: Some("prof-1".into()),
                speaker_cluster_id: Some("c1".into()),
                speaker_color: Some("#22c55e".into()),
                speaker_confidence: Some(0.91),
                is_self: false,
            },
        );
        let updated = apply_reidentify_updates(&mut segs, &updates);
        assert_eq!(updated, 2);
        assert_eq!(segs[0].speaker.as_deref(), Some("Alice"));
        assert_eq!(segs[1].speaker.as_deref(), Some("Speaker 1")); // locked!
        assert_eq!(segs[2].speaker.as_deref(), Some("Alice"));
        assert_eq!(segs[3].speaker.as_deref(), Some("Speaker 1")); // diff channel
        assert_eq!(segs[4].speaker.as_deref(), Some("Speaker 1")); // > 7s
    }

    #[test]
    fn self_enroll_target_handles_call_room_and_fallback() {
        let t0 = Utc::now();
        let mut s_call = seg(t0, "mic", "Hello");
        s_call.is_self = true;
        s_call.speaker_cluster_id = Some("mic_self".into());
        assert_eq!(select_self_enroll_target(&[s_call]), (Some("mic"), None));

        let mut s_other = seg(t0, "mic", "Colleague");
        s_other.speaker_cluster_id = Some("c1".into());
        let mut s_room_self = seg(t0 + ChronoDuration::seconds(2), "mic", "Me");
        s_room_self.is_self = true;
        s_room_self.speaker_cluster_id = Some("c2".into());
        assert_eq!(
            select_self_enroll_target(&[s_other, s_room_self]),
            (None, Some("c2".into()))
        );
    }
}
