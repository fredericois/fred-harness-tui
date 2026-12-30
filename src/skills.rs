//! Skills, Pi-style: a directory of folders, each with a `SKILL.md` whose
//! frontmatter (`name`, `description`) tells the model when the skill
//! applies. The harness lists the available skills in the system prompt;
//! the model loads a skill's full instructions on demand with the `read`
//! tool.

use std::path::PathBuf;

use crate::config::config_dir;

/// One discovered skill.
pub struct Skill {
    pub name: String,
    pub description: String,
    /// Path to the skill's `SKILL.md` (what the model should `read`).
    pub path: PathBuf,
}

/// Where skills live: `<config dir>/skills/<name>/SKILL.md`.
pub fn skills_dir() -> Option<PathBuf> {
    Some(config_dir()?.join("skills"))
}

/// Scan the skills directory for `SKILL.md` folders.
pub fn scan_skills() -> Vec<Skill> {
    let Some(dir) = skills_dir() else {
        return Vec::new();
    };
    let Ok(entries) = std::fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut skills = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        let manifest = path.join("SKILL.md");
        if !path.is_dir() || !manifest.is_file() {
            continue;
        }
        let Ok(text) = std::fs::read_to_string(&manifest) else {
            continue;
        };
        let fallback = entry.file_name().to_string_lossy().into_owned();
        let (name, description) = parse_frontmatter(&text, &fallback);
        skills.push(Skill { name, description, path: manifest });
    }
    skills.sort_by(|a, b| a.name.cmp(&b.name));
    skills
}

/// Parse the leading `---` frontmatter block for `name`/`description`;
/// fall back to the folder name and the first non-empty line.
fn parse_frontmatter(text: &str, fallback_name: &str) -> (String, String) {
    let rest = text
        .strip_prefix("---\n")
        .or_else(|| text.strip_prefix("---\r\n"));
    if let Some(rest) = rest
        && let Some(end) = rest.find("\n---")
    {
        let mut name = None;
        let mut description = None;
        for line in rest[..end].lines() {
            if let Some((key, value)) = line.split_once(':') {
                let value = value.trim().to_string();
                match key.trim() {
                    "name" if !value.is_empty() => name = Some(value),
                    "description" if !value.is_empty() => description = Some(value),
                    _ => {}
                }
            }
        }
        return (
            name.unwrap_or_else(|| fallback_name.to_string()),
            description.unwrap_or_default(),
        );
    }
    let first_line = text
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with('#'))
        .unwrap_or("");
    (
        fallback_name.to_string(),
        first_line.chars().take(200).collect(),
    )
}

/// The bundled `harness-settings` skill, written on first run so the model
/// can always teach itself to change the configuration.
const DEFAULT_SETTINGS_SKILL: &str = r#"---
name: harness-settings
description: Inspect and change the fred-harness-tui configuration (providers, active model, reasoning effort, MCP servers) stored in ~/.fred-harness-tui/config.json. Use whenever the user asks to add, remove, or switch providers or models, configure MCP servers, or otherwise change how the harness behaves.
---

# Changing harness settings

The configuration lives in `~/.fred-harness-tui/config.json`. The harness
holds it in memory but **reloads it from disk before every turn and whenever
the user opens the settings view (Ctrl+S)** — so editing the file with your
tools takes effect immediately, no restart needed.

## Schema

```json
{
  "providers": [
    { "name": "local", "base_url": "http://localhost:8000/v1", "api_key": "optional" }
  ],
  "active_provider": 0,
  "active_model": "model-id",
  "reasoning_effort": null,
  "mcp_servers": [
    { "name": "fs", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"], "env": {}, "enabled": true }
  ]
}
```

- `providers` — list of OpenAI-compatible endpoints; `api_key` optional.
- `active_provider` — 0-based index into `providers` for new requests.
- `active_model` — the model id sent to the active provider.
- `reasoning_effort` — a string (`"low"`, `"medium"`, `"high"`, …) or `null`.
- `mcp_servers` — stdio MCP servers; their tools reach you named
  `server__tool`.
- `compaction_threshold` — context-usage percent (1–100) at which the
  history is auto-summarized by the model; omitted means 85.

## How to change it

1. `read` the current config file.
2. Apply the smallest possible change with `edit` (or `write` for a full
   rewrite), keeping the JSON valid.
3. Done — the next turn picks it up. The user sees it in the settings view.

## Rules

- Never delete or overwrite `api_key` values unless the user asks; they are
  stored in plaintext.
- After removing a provider, keep `active_provider` within range (e.g. set
  it to `0` or another valid index).
- If unsure the JSON is still valid, verify it before finishing (e.g. with
  `codemode` or by re-reading the file).
- Custom Lua tools live in `~/.fred-harness-tui/tools.lua` and are
  reloaded every turn; skills live in `~/.fred-harness-tui/skills/`.
"#;

/// The bundled `harness-lua` skill, teaching the model to call tools from
/// inside a `codemode` script.
const DEFAULT_LUA_SKILL: &str = r#"---
name: harness-lua
description: Call harness tools programmatically from inside a codemode script with harness.call — built-in file/shell tools, custom tools.lua tools, and MCP tools (server__tool). Use when a task is easier as one Lua program that loops over files, batches operations, or transforms tool output, instead of many separate tool calls.
---

# Calling tools from Lua

Inside a `codemode` script the global `harness` table gives programmatic
access to every tool you have:

- `harness.list_tools()` — an array of all available tool names
  (built-ins, custom, and MCP).
- `harness.call(name, args)` — runs a tool and returns its output as a
  string. `args` is a Lua table with the tool's parameters (same names and
  types as the JSON arguments you would send directly).

## Examples

```lua
-- built-in file tools
harness.call("write", { path = "/tmp/a.txt", content = "hello" })
print(harness.call("read", { path = "/tmp/a.txt" }))
print(harness.call("ls", { path = "/tmp" }))

-- shell
print(harness.call("shell", { command = "git status --short" }))

-- loop over hits instead of making one tool call per line
local hits = harness.call("shell", { command = "rg -n TODO src" })
for line in hits:gmatch("[^\n]+") do
    print(line)
end

-- MCP tools are named server__tool
print(harness.call("fs__read_file", { path = "/tmp/a.txt" }))

-- custom tools from tools.lua work the same way
print(harness.call("my_tool", { arg = 1 }))
```

## Rules

- `codemode` itself cannot be called from a script — no recursion.
- Tool failures come back as strings (or raise a Lua error for unknown
  tools); check results before trusting them.
- Prefer one `codemode` call that loops internally over dozens of separate
  tool calls: fewer round-trips, and intermediate data never leaves the
  script.
- Keep output bounded — print selectively; huge results get trimmed.
"#;

/// Write the bundled default skills if they aren't there yet (first run).
/// Existing user edits are never touched.
pub fn seed_default_skills() -> Result<(), String> {
    seed_skill("harness-settings", DEFAULT_SETTINGS_SKILL)?;
    seed_skill("harness-lua", DEFAULT_LUA_SKILL)
}

fn seed_skill(folder: &str, content: &str) -> Result<(), String> {
    let dir = skills_dir().ok_or("no config directory (HOME unset)")?;
    let manifest = dir.join(folder).join("SKILL.md");
    if manifest.exists() {
        return Ok(());
    }
    std::fs::create_dir_all(manifest.parent().unwrap())
        .map_err(|e| format!("could not create {}: {e}", manifest.parent().unwrap().display()))?;
    std::fs::write(&manifest, content)
        .map_err(|e| format!("could not write {}: {e}", manifest.display()))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn frontmatter_is_parsed() {
        let (name, description) = parse_frontmatter(
            "---\nname: my-skill\ndescription: does things\n---\n# Body\n",
            "folder",
        );
        assert_eq!(name, "my-skill");
        assert_eq!(description, "does things");
    }

    #[test]
    fn missing_frontmatter_falls_back() {
        let (name, description) = parse_frontmatter("# Title\nfirst real line\n", "folder");
        assert_eq!(name, "folder");
        assert_eq!(description, "first real line");
    }
}
