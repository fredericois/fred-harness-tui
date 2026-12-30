//! Sessions: conversations persisted as JSON under the config directory
//! (`<config dir>/sessions/<id>.json`). The id doubles as the file name and
//! is a timestamp, so a plain sort is chronological. `-r` reopens the most
//! recent one; `/session` lists them all.

use crate::config::config_dir;
use crate::ui::Item;
use openai_compatible_rs::ToolMessage;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

/// One saved conversation, exactly as stored on disk.
#[derive(Serialize, Deserialize)]
pub struct SessionFile {
    /// The session id — also the file name without `.json`.
    pub id: String,
    /// The transcript as rendered (user messages, replies, tool calls…).
    pub transcript: Vec<Item>,
    /// The conversation fed to the model.
    pub history: Vec<ToolMessage>,
    /// Messages recalled with Up/Down in the chatbox.
    pub input_history: Vec<String>,
    /// The context token count last reported (or estimated) for the
    /// conversation, so the footer readout survives a restart.
    #[serde(default)]
    pub context_tokens: Option<usize>,
    /// The active model's context window in tokens, when known at save time.
    #[serde(default)]
    pub context_window: Option<usize>,
    /// Input tokens across the session's finished requests (provider-reported
    /// or estimated), so the footer counters survive a restart.
    #[serde(default)]
    pub input_tokens: usize,
    /// Output tokens across the session's finished requests.
    #[serde(default)]
    pub output_tokens: usize,
}

/// A session as the list page shows it.
#[derive(Clone)]
pub struct SessionMeta {
    pub id: String,
    /// The first user message (truncated), or a placeholder.
    pub name: String,
    pub path: PathBuf,
}

/// Where sessions live.
pub fn sessions_dir() -> Option<PathBuf> {
    Some(config_dir()?.join("sessions"))
}

/// A fresh, human-ordered id (`2026-12-29_14-03-05`), made unique on disk.
pub fn new_session_id() -> String {
    let now = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    let base = timestamp_id(now as u64);
    let Some(dir) = sessions_dir() else {
        return base;
    };
    let mut id = base.clone();
    let mut n = 2;
    while dir.join(format!("{id}.json")).exists() {
        id = format!("{base}-{n}");
        n += 1;
    }
    id
}

/// All saved sessions, newest first. Unreadable files are skipped.
pub fn list_sessions() -> Vec<SessionMeta> {
    let Some(dir) = sessions_dir() else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut metas: Vec<SessionMeta> = entries
        .flatten()
        .filter(|e| e.path().extension().map(|x| x == "json").unwrap_or(false))
        .filter_map(|e| {
            let text = std::fs::read_to_string(e.path()).ok()?;
            let file: SessionFile = serde_json::from_str(&text).ok()?;
            let name = file
                .transcript
                .iter()
                .find_map(|item| match item {
                    Item::User(s) => Some(s.chars().take(60).collect()),
                    _ => None,
                })
                .unwrap_or_else(|| "(no messages)".to_string());
            Some(SessionMeta {
                id: file.id,
                name,
                path: e.path(),
            })
        })
        .collect();
    // Ids are timestamp-prefixed, so lexicographic order is chronological.
    metas.sort_by(|a, b| b.id.cmp(&a.id));
    metas
}

/// The most recent session's file, when one exists (`-r` resumes it).
pub fn latest_session_path() -> Option<PathBuf> {
    list_sessions().first().map(|m| m.path.clone())
}

/// A timestamp as `YYYY-MM-DD_HH-MM-SS` (UTC), the session-id shape.
fn timestamp_id(ms: u64) -> String {
    let secs = ms / 1000;
    let (y, m, d) = civil_from_days((secs / 86400) as i64);
    let rem = secs % 86400;
    format!(
        "{y:04}-{m:02}-{d:02}_{:02}-{:02}-{:02}",
        rem / 3600,
        (rem % 3600) / 60,
        rem % 60
    )
}

/// Days since the Unix epoch → (year, month, day); Hinnant's civil algorithm.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719468;
    let era = if z >= 0 { z } else { z - 146096 } / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    (if m <= 2 { y + 1 } else { y }, m, d)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn civil_dates_match_known_anchors() {
        assert_eq!(civil_from_days(0), (1970, 1, 1));
        // 2000-01-01 is 10957 days after the epoch.
        assert_eq!(civil_from_days(10957), (2000, 1, 1));
        // 2024 is a leap year: Feb 29 exists.
        assert_eq!(civil_from_days(19782), (2024, 2, 29));
    }

    #[test]
    fn timestamp_id_has_the_right_shape() {
        // 2026-12-29T00:00:00Z-ish sanity: format is fixed-width.
        let id = timestamp_id(1_799_000_000_000);
        assert_eq!(id.len(), 19, "{id}");
        assert!(id.contains('_'), "{id}");
        assert!(id.starts_with("202"), "{id}");
    }

    #[test]
    fn session_file_round_trips() {
        let file = SessionFile {
            id: "2026-12-29_10-00-00".to_string(),
            transcript: vec![
                Item::User("hi".to_string()),
                Item::Reasoning("hmm".to_string()),
                Item::ToolCall {
                    name: "read".to_string(),
                    arguments: "{\"path\":\"x\"}".to_string(),
                    collapsed: false,
                },
            ],
            history: vec![ToolMessage {
                role: "user".to_string(),
                content: "hi".to_string(),
                tool_calls: None,
                tool_call_id: None,
            }],
            input_history: vec!["hi".to_string()],
            context_tokens: Some(1200),
            context_window: Some(32_000),
            input_tokens: 900,
            output_tokens: 300,
        };
        let text = serde_json::to_string(&file).unwrap();
        let back: SessionFile = serde_json::from_str(&text).unwrap();
        assert_eq!(back.id, file.id);
        assert_eq!(back.transcript.len(), 3);
        assert!(matches!(back.transcript[2], Item::ToolCall { .. }));
        assert_eq!(back.history[0].content, "hi");
        assert_eq!(back.input_history, vec!["hi".to_string()]);
        assert_eq!(back.context_tokens, Some(1200));
        assert_eq!(back.context_window, Some(32_000));
        assert_eq!(back.input_tokens, 900);
        assert_eq!(back.output_tokens, 300);
        // Old session files without the context or token fields still load.
        let legacy = r#"{"id":"x","transcript":[],"history":[],"input_history":[]}"#;
        let back: SessionFile = serde_json::from_str(legacy).unwrap();
        assert_eq!(back.context_tokens, None);
        assert_eq!(back.context_window, None);
        assert_eq!(back.input_tokens, 0);
        assert_eq!(back.output_tokens, 0);
    }
}
