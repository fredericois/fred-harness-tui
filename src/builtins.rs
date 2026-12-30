//! The harness's native file tools — the equivalents of Pi's `read`,
//! `write`, `edit`, `ls`, and `find`, implemented in Rust and offered to
//! the model alongside `codemode` and `shell`. Content search lives in
//! `shell` (`rg`/`grep`) instead of a built-in tool.
//!
//! All of them take their arguments as parsed JSON and return a plain
//! string (what gets fed back to the model), with output capped so one
//! huge result can't blow up the context.

use globset::{Glob, GlobSetBuilder};
use serde_json::Value as Json;
use std::path::Path;

/// Cap on any single tool result.
const MAX_OUTPUT_CHARS: usize = 30_000;

/// Directories never descended into (or listed) by `ls`/`find`.
const SKIP_DIRS: [&str; 4] = [".git", "target", "node_modules", ".venv"];

// ---- read ----

/// Read a file with 1-based line numbers, honoring optional `offset`/`limit`.
pub fn read(args: &Json) -> String {
    let path = match args.get("path").and_then(Json::as_str) {
        Some(path) => path,
        None => return "read: missing 'path'".to_string(),
    };
    let offset = args.get("offset").and_then(Json::as_u64).unwrap_or(1).max(1);
    let limit = args.get("limit").and_then(Json::as_u64).unwrap_or(2000);

    match std::fs::read_to_string(path) {
        Err(e) => format!("read failed: {e}"),
        Ok(text) => {
            let lines: Vec<&str> = text.lines().collect();
            let total = lines.len();
            let start = (offset - 1) as usize;
            if start >= total {
                return format!("read failed: offset {offset} is past the end ({total} lines)");
            }
            let end = (start + limit as usize).min(total);
            let mut out = String::new();
            for (i, line) in lines[start..end].iter().enumerate() {
                out.push_str(&format!("{:>6}\t{}\n", start + i + 1, line));
            }
            if end < total {
                out.push_str(&format!(
                    "[showing lines {}-{} of {total}; use offset/limit for more]\n",
                    start + 1,
                    end
                ));
            }
            if out.is_empty() {
                "(empty file)".to_string()
            } else {
                cap_output(out)
            }
        }
    }
}

// ---- write ----

/// Write (or overwrite) a file, creating parent directories as needed.
pub fn write(args: &Json) -> String {
    let (Some(path), Some(content)) = (
        args.get("path").and_then(Json::as_str),
        args.get("content").and_then(Json::as_str),
    ) else {
        return "write: missing 'path' or 'content'".to_string();
    };
    if let Some(parent) = Path::new(path).parent()
        && !parent.as_os_str().is_empty()
        && let Err(e) = std::fs::create_dir_all(parent)
    {
        return format!("write failed: could not create {}: {e}", parent.display());
    }
    match std::fs::write(path, content) {
        Err(e) => format!("write failed: {e}"),
        Ok(()) => format!("wrote {} bytes to {path}", content.len()),
    }
}

// ---- edit ----

/// Replace the first exact occurrence of `old_text` with `new_text`.
pub fn edit(args: &Json) -> String {
    let (Some(path), Some(old), Some(new)) = (
        args.get("path").and_then(Json::as_str),
        args.get("old_text").and_then(Json::as_str),
        args.get("new_text").and_then(Json::as_str),
    ) else {
        return "edit: missing 'path', 'old_text', or 'new_text'".to_string();
    };
    if old.is_empty() {
        return "edit: 'old_text' must not be empty".to_string();
    }
    let text = match std::fs::read_to_string(path) {
        Ok(text) => text,
        Err(e) => return format!("edit failed: {e}"),
    };
    if !text.contains(old) {
        return format!("edit failed: old_text not found in {path}");
    }
    let updated = text.replacen(old, new, 1);
    match std::fs::write(path, &updated) {
        Err(e) => format!("edit failed: {e}"),
        Ok(()) => format!(
            "edited {path} ({} -> {} bytes)",
            text.len(),
            updated.len()
        ),
    }
}

// ---- ls ----

/// List a directory: one entry per line, `name/` for directories.
pub fn ls(args: &Json) -> String {
    let path = args.get("path").and_then(Json::as_str).unwrap_or(".");
    let entries = match std::fs::read_dir(path) {
        Ok(entries) => entries,
        Err(e) => return format!("ls failed: {e}"),
    };
    let mut lines = Vec::new();
    let mut truncated = false;
    for entry in entries.flatten() {
        if lines.len() >= 500 {
            truncated = true;
            break;
        }
        let name = entry.file_name().to_string_lossy().into_owned();
        let meta = entry.metadata().ok();
        match meta {
            Some(m) if m.is_dir() => lines.push(format!("{name}/")),
            Some(m) if m.is_file() => lines.push(format!("{name} ({} B)", m.len())),
            _ => lines.push(name),
        }
    }
    lines.sort();
    if lines.is_empty() {
        return "(empty directory)".to_string();
    }
    if truncated {
        lines.push("... (truncated at 500 entries)".to_string());
    }
    lines.join("\n")
}

// ---- find ----

/// Find paths matching a glob pattern (e.g. `*.rs` or `src/**/*.lua`).
pub fn find(args: &Json) -> String {
    let Some(pattern) = args.get("pattern").and_then(Json::as_str) else {
        return "find: missing 'pattern'".to_string();
    };
    let root = Path::new(args.get("path").and_then(Json::as_str).unwrap_or("."));
    let Ok(glob) = Glob::new(pattern) else {
        return format!("find: invalid glob pattern '{pattern}'");
    };
    let Ok(globset) = GlobSetBuilder::new().add(glob).build() else {
        return format!("find: invalid glob pattern '{pattern}'");
    };

    let mut matches = Vec::new();
    walk(root, &mut |path| {
        if matches.len() < 500 && globset.is_match(path) {
            matches.push(path.to_string_lossy().into_owned());
        }
    });
    matches.sort();
    if matches.is_empty() {
        "(no matches)".to_string()
    } else {
        let mut out = matches.join("\n");
        if matches.len() >= 500 {
            out.push_str("\n... (truncated at 500 matches)");
        }
        out
    }
}

// ---- helpers ----

/// Walk a tree (skipping [`SKIP_DIRS`]), calling `visit` on every path.
fn walk(root: &Path, visit: &mut impl FnMut(&Path)) {
    if root.is_file() {
        visit(root);
        return;
    }
    let Ok(entries) = std::fs::read_dir(root) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if SKIP_DIRS.contains(&name.as_str()) {
            continue;
        }
        let Ok(meta) = entry.metadata() else { continue };
        if meta.is_dir() {
            walk(&path, visit);
        } else if meta.is_file() {
            visit(&path);
        }
    }
}

/// Keep a tool result within [`MAX_OUTPUT_CHARS`].
fn cap_output(text: String) -> String {
    if text.len() <= MAX_OUTPUT_CHARS {
        return text;
    }
    let mut cut = MAX_OUTPUT_CHARS;
    while !text.is_char_boundary(cut) {
        cut -= 1;
    }
    format!(
        "{}\n[... output truncated at {MAX_OUTPUT_CHARS} characters ...]",
        &text[..cut]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;

    fn temp_dir(name: &str) -> PathBuf {
        let dir = std::env::temp_dir().join("fred-harness-tui-builtins").join(name);
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn write_read_edit_round_trip() {
        let dir = temp_dir("round_trip");
        let path = dir.join("sub").join("note.txt");

        assert!(write(&json!({"path": path.display().to_string(), "content": "alpha\nbeta\n gamma\n"}))
            .starts_with("wrote"));

        let read_out = read(&json!({"path": path.display().to_string()}));
        assert!(read_out.contains("alpha"), "{read_out}");
        assert!(read_out.contains('\t'), "line numbers missing: {read_out}");

        // offset skips the first line
        let read_out = read(&json!({"path": path.display().to_string(), "offset": 2}));
        assert!(read_out.contains("beta") && !read_out.contains("alpha"), "{read_out}");

        let edit_out = edit(&json!({
            "path": path.display().to_string(),
            "old_text": "beta",
            "new_text": "BETA",
        }));
        assert!(edit_out.starts_with("edited"), "{edit_out}");
        assert!(read(&json!({"path": path.display().to_string()})).contains("BETA"));

        // editing text that isn't there fails cleanly
        let edit_out = edit(&json!({
            "path": path.display().to_string(),
            "old_text": "nope",
            "new_text": "x",
        }));
        assert!(edit_out.contains("not found"), "{edit_out}");

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn ls_lists_entries() {
        let dir = temp_dir("ls");
        std::fs::write(dir.join("a.txt"), "hi").unwrap();
        std::fs::create_dir(dir.join("d")).unwrap();
        let out = ls(&json!({"path": dir.display().to_string()}));
        assert!(out.contains("a.txt"), "{out}");
        assert!(out.contains("d/"), "{out}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn find_matches_globs() {
        let dir = temp_dir("find");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src").join("a.lua"), "").unwrap();
        std::fs::write(dir.join("b.txt"), "").unwrap();
        let out = find(&json!({"pattern": "*.lua", "path": dir.display().to_string()}));
        assert!(out.contains("a.lua"), "{out}");
        assert!(!out.contains("b.txt"), "{out}");
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
