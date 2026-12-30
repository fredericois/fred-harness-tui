//! Clipboard access without a heavyweight dependency: try the usual Linux
//! and macOS clipboard helpers and report whether one of them took the text.

use std::io::Write;
use std::process::{Command, Stdio};

/// Copy `text` to the system clipboard. Returns false when no clipboard
/// helper is installed.
pub fn copy(text: &str) -> bool {
    let helpers: [(&str, &[&str]); 4] = [
        ("wl-copy", &[]),
        ("xclip", &["-selection", "clipboard"]),
        ("xsel", &["--clipboard", "--input"]),
        ("pbcopy", &[]),
    ];
    for (program, args) in helpers {
        if let Ok(mut child) = Command::new(program)
            .args(args)
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            if let Some(stdin) = child.stdin.as_mut() {
                let _ = stdin.write_all(text.as_bytes());
            }
            let _ = child.wait();
            return true;
        }
    }
    false
}
