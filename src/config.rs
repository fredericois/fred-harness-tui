//! The on-disk configuration: multiple providers (each an OpenAI-compatible
//! endpoint with its own key), the active one, the active model, and the
//! reasoning effort. Stored as JSON in `~/.fred-harness-tui` and written back
//! on every change made in the settings view.

use crate::mcp::McpServerConfig;
use serde::{Deserialize, Serialize};
use std::path::PathBuf;

/// One OpenAI-compatible endpoint the harness can talk to.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Provider {
    pub name: String,
    pub base_url: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub api_key: Option<String>,
}

/// Everything the harness remembers between runs.
#[derive(Clone, Debug, Default, Serialize, Deserialize)]
pub struct Config {
    #[serde(default)]
    pub providers: Vec<Provider>,
    /// Index into `providers` of the endpoint new requests go to.
    #[serde(default)]
    pub active_provider: Option<usize>,
    /// The model id sent with requests (from the active provider's catalog).
    #[serde(default)]
    pub active_model: Option<String>,
    /// `reasoning_effort` value, when the user set one.
    #[serde(default)]
    pub reasoning_effort: Option<String>,
    /// Context-usage percent (1–100) at which the history is auto-compacted
    /// (summarized by the model); `None` means the default of 85.
    #[serde(default)]
    pub compaction_threshold: Option<u32>,
    /// MCP servers (stdio or Streamable HTTP) whose tools the model may call.
    #[serde(default)]
    pub mcp_servers: Vec<McpServerConfig>,
}

/// The directory holding everything the harness persists — `config.json`,
/// `sessions/`, `tools.lua`, `skills/` — at `~/.fred-harness-tui`.
pub fn config_dir() -> Option<PathBuf> {
    std::env::var("HOME")
        .ok()
        .filter(|h| !h.trim().is_empty())
        .map(|h| PathBuf::from(h).join(".fred-harness-tui"))
}

impl Config {
    pub fn path() -> Option<PathBuf> {
        Some(config_dir()?.join("config.json"))
    }

    /// Load the saved configuration; a missing or unreadable file simply
    /// yields the default (empty) one — first run opens the settings view.
    pub fn load() -> Self {
        let Some(path) = Self::path() else {
            return Self::default();
        };
        std::fs::read_to_string(&path)
            .ok()
            .and_then(|text| serde_json::from_str(&text).ok())
            .unwrap_or_default()
    }

    /// Write the configuration back, creating the directory if needed.
    pub fn save(&self) -> Result<(), String> {
        let path = Self::path().ok_or("no config directory (HOME unset)")?;
        if let Some(parent) = path.parent() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("could not create {}: {e}", parent.display()))?;
        }
        let text = serde_json::to_string_pretty(self)
            .map_err(|e| format!("could not serialize config: {e}"))?;
        std::fs::write(&path, text).map_err(|e| format!("could not write {}: {e}", path.display()))
    }

    /// The provider new requests go to, if one is selected and exists.
    pub fn active_provider(&self) -> Option<&Provider> {
        self.active_provider.and_then(|i| self.providers.get(i))
    }

    /// The conventional custom-tools script, when it exists.
    pub fn tools_path() -> Option<PathBuf> {
        let path = config_dir()?.join("tools.lua");
        path.exists().then_some(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn config_round_trips_through_json() {
        let config = Config {
            providers: vec![
                Provider {
                    name: "local".to_string(),
                    base_url: "http://localhost:8000/v1".to_string(),
                    api_key: None,
                },
                Provider {
                    name: "openai".to_string(),
                    base_url: "https://api.openai.com/v1".to_string(),
                    api_key: Some("sk-test".to_string()),
                },
            ],
            active_provider: Some(1),
            active_model: Some("gpt-4o".to_string()),
            reasoning_effort: None,
            compaction_threshold: Some(90),
            mcp_servers: Vec::new(),
        };
        let text = serde_json::to_string_pretty(&config).unwrap();
        let loaded: Config = serde_json::from_str(&text).unwrap();
        assert_eq!(loaded.providers.len(), 2);
        assert_eq!(loaded.active_provider(), config.providers.get(1));
        assert_eq!(loaded.active_model.as_deref(), Some("gpt-4o"));
        assert_eq!(loaded.compaction_threshold, Some(90));
        // A key-less provider serializes without an api_key field at all.
        let first = serde_json::to_string(&config.providers[0]).unwrap();
        assert!(!first.contains("api_key"), "{first}");
    }

    #[test]
    fn missing_fields_default_to_empty() {
        let loaded: Config = serde_json::from_str("{}").unwrap();
        assert!(loaded.providers.is_empty());
        assert_eq!(loaded.active_provider, None);
        assert_eq!(loaded.active_provider(), None);
    }

    #[test]
    fn active_provider_out_of_range_is_none() {
        let config = Config {
            providers: vec![Provider {
                name: "only".to_string(),
                base_url: "http://x/v1".to_string(),
                api_key: None,
            }],
            active_provider: Some(5),
            ..Default::default()
        };
        assert_eq!(config.active_provider(), None);
    }
}
