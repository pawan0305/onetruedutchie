//! Progressive opt-in macOS EventKit calendar integration.
//!
//! Uses the signed `audio-capture` Swift sidecar (`--calendar-status`, `--calendar-request`,
//! `--calendar-upcoming <mins>`) so Calendar TCC belongs strictly to OneTrueDutchie.app and
//! zero EventKit C/ObjC bindings are needed in Rust. Calendar data NEVER leaves the Mac and
//! access is NEVER prompted on cold launch.

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use tokio::process::Command;

use crate::audio;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct UpcomingMeeting {
    pub id: String,
    pub title: String,
    pub starts_at: String,
    pub ends_at: String,
    #[serde(default)]
    pub attendees: Vec<String>,
    #[serde(default)]
    pub meeting_url: Option<String>,
    #[serde(default)]
    pub notes_hint: Option<String>,
}

/// Check EventKit authorization status WITHOUT triggering any macOS TCC prompt.
/// Returns `"authorized" | "denied" | "restricted" | "not_determined" | "unsupported"`.
pub fn auth_status() -> String {
    #[cfg(not(target_os = "macos"))]
    {
        return "unsupported".to_string();
    }

    #[cfg(target_os = "macos")]
    {
        let Ok(bin) = audio::resolve_sidecar_best_effort() else {
            return "not_determined".to_string();
        };
        let Ok(out) = std::process::Command::new(&bin)
            .arg("--calendar-status")
            .output()
        else {
            return "not_determined".to_string();
        };
        if !out.status.success() {
            return "not_determined".to_string();
        }
        #[derive(Deserialize)]
        struct Resp {
            status: String,
        }
        serde_json::from_slice::<Resp>(&out.stdout)
            .map(|r| r.status)
            .unwrap_or_else(|_| "not_determined".to_string())
    }
}

/// Trigger the macOS `requestFullAccessToEvents()` TCC prompt.
/// Call ONLY from an explicit user action ("Connect Calendar"), never on cold launch.
pub async fn request_access() -> Result<bool, String> {
    #[cfg(not(target_os = "macos"))]
    {
        return Ok(false);
    }

    #[cfg(target_os = "macos")]
    {
        let bin = audio::resolve_sidecar_best_effort().map_err(|e| e.to_string())?;
        let out = tokio::time::timeout(
            std::time::Duration::from_secs(60),
            Command::new(&bin).arg("--calendar-request").output(),
        )
        .await
        .map_err(|_| "Calendar permission request timed out".to_string())?
        .map_err(|e| format!("spawn calendar helper: {e}"))?;

        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(if err.is_empty() {
                "Calendar access request failed".to_string()
            } else {
                err
            });
        }

        #[derive(Deserialize)]
        struct Resp {
            granted: bool,
        }
        let resp: Resp = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("parse calendar response: {e}"))?;
        Ok(resp.granted)
    }
}

/// Read upcoming (and currently active) meetings within `window_mins` minutes.
/// Never prompts — returns an empty list if authorization has not been granted.
pub async fn list_upcoming(window_mins: u32) -> Result<Vec<UpcomingMeeting>, String> {
    #[cfg(not(target_os = "macos"))]
    {
        let _ = window_mins;
        return Ok(vec![]);
    }

    #[cfg(target_os = "macos")]
    {
        let clamped = window_mins.clamp(5, 24 * 60);
        let bin = audio::resolve_sidecar_best_effort().map_err(|e| e.to_string())?;
        let out = tokio::time::timeout(
            std::time::Duration::from_secs(8),
            Command::new(&bin)
                .arg("--calendar-upcoming")
                .arg(clamped.to_string())
                .output(),
        )
        .await
        .map_err(|_| "Calendar query timed out".to_string())?
        .map_err(|e| format!("spawn calendar helper: {e}"))?;

        if !out.status.success() {
            let err = String::from_utf8_lossy(&out.stderr).trim().to_string();
            return Err(if err.is_empty() {
                "Calendar query failed".to_string()
            } else {
                err
            });
        }

        let events: Vec<UpcomingMeeting> = serde_json::from_slice(&out.stdout)
            .map_err(|e| format!("parse calendar events: {e}"))?;
        Ok(events)
    }
}

fn parse_rfc3339(s: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(s)
        .ok()
        .map(|d| d.with_timezone(&Utc))
}

fn url_matches_app_hint(url: Option<&str>, app_hint_lower: &str) -> bool {
    let Some(u) = url.map(|s| s.to_ascii_lowercase()) else {
        return false;
    };
    if app_hint_lower.contains("zoom") && u.contains("zoom.us") {
        return true;
    }
    if app_hint_lower.contains("teams") && (u.contains("teams.microsoft.com") || u.contains("teams.live.com")) {
        return true;
    }
    if (app_hint_lower.contains("meet") || app_hint_lower.contains("chrome") || app_hint_lower.contains("arc") || app_hint_lower.contains("safari"))
        && u.contains("meet.google.com")
    {
        return true;
    }
    if app_hint_lower.contains("webex") && u.contains("webex.com") {
        return true;
    }
    false
}

/// Pick the best currently-active or imminent (within 15 min) calendar meeting,
/// preferring meetings whose URL matches `app_hint` (e.g. `"Zoom"`, `"Teams"`, `"Google Meet"`).
pub fn active_or_next_meeting(
    events: &[UpcomingMeeting],
    app_hint: &str,
) -> Option<UpcomingMeeting> {
    let now = Utc::now();
    let hint_lower = app_hint.trim().to_ascii_lowercase();

    let mut best: Option<(i32, i64, &UpcomingMeeting)> = None;
    for ev in events {
        let Some(start) = parse_rfc3339(&ev.starts_at) else {
            continue;
        };
        let end = parse_rfc3339(&ev.ends_at).unwrap_or_else(|| start + chrono::Duration::hours(1));

        let is_active = now >= start - chrono::Duration::minutes(5) && now <= end;
        let mins_until = (start - now).num_minutes();
        let is_soon = mins_until >= -5 && mins_until <= 15;
        if !is_active && !is_soon {
            continue;
        }

        let mut score = if is_active { 100 } else { 50 };
        if !hint_lower.is_empty() && url_matches_app_hint(ev.meeting_url.as_deref(), &hint_lower) {
            score += 40;
        }
        if ev.meeting_url.is_some() {
            score += 10;
        }
        if !ev.attendees.is_empty() {
            score += 5;
        }
        let dist = (start - now).num_seconds().abs();

        match best {
            None => best = Some((score, dist, ev)),
            Some((bs, bd, _)) if score > bs || (score == bs && dist < bd) => {
                best = Some((score, dist, ev));
            }
            _ => {}
        }
    }
    best.map(|(_, _, ev)| ev.clone())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn active_or_next_prefers_matching_active_meeting() {
        let now = Utc::now();
        let e1 = UpcomingMeeting {
            id: "1".into(),
            title: "Other Call".into(),
            starts_at: (now - chrono::Duration::minutes(2)).to_rfc3339(),
            ends_at: (now + chrono::Duration::minutes(28)).to_rfc3339(),
            attendees: vec!["Alex".into()],
            meeting_url: Some("https://meet.google.com/abc-defg-hij".into()),
            notes_hint: None,
        };
        let e2 = UpcomingMeeting {
            id: "2".into(),
            title: "Product Sync".into(),
            starts_at: (now - chrono::Duration::minutes(1)).to_rfc3339(),
            ends_at: (now + chrono::Duration::minutes(29)).to_rfc3339(),
            attendees: vec!["Sam".into()],
            meeting_url: Some("https://example.zoom.us/j/12345".into()),
            notes_hint: None,
        };
        let picked = active_or_next_meeting(&[e1, e2], "Zoom").unwrap();
        assert_eq!(picked.id, "2");
    }
}
