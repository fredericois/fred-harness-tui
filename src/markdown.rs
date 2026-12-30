//! A small terminal markdown renderer for assistant messages, in Pi's
//! spirit: headings marked and bold, fenced code on a subtle band with
//! lightweight syntax highlighting, tables rendered as aligned columns,
//! bullets/quotes/task boxes marked, inline code on a dim background.
//! Exotic nesting degrades to plain text, which is the honest limit of a
//! terminal.

use ratatui::{
    style::{Color, Modifier, Style},
    text::{Line, Span},
};
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};

/// Accent steel blue (matches the app palette): bullets, links, keywords.
const ACCENT: Style = Style::new().fg(Color::Rgb(96, 139, 190));
const MUTED: Style = Style::new().fg(Color::DarkGray);
/// Inline code: a dim band around light text.
const CODE: Style = Style::new()
    .fg(Color::Rgb(190, 195, 205))
    .bg(Color::Rgb(38, 40, 48));
/// The band behind fenced code blocks.
const BAND: Color = Color::Rgb(34, 36, 44);
/// The band behind fenced code blocks. Renderers that frame code inside
/// their own band pass that band to `render_code_block_on` instead.
const CODE_BAND: Style = Style::new().bg(BAND);
/// Plain code text on the block band.
const CODE_TEXT: Style = Style::new().fg(Color::Rgb(190, 195, 205)).bg(BAND);
/// Syntax-token styles, all on the block band — a calm palette: comments
/// recede, strings and numbers whisper, keywords carry the accent.
const COMMENT: Style = Style::new()
    .fg(Color::DarkGray)
    .add_modifier(Modifier::ITALIC)
    .bg(BAND);
const STRING: Style = Style::new().fg(Color::Rgb(150, 175, 140)).bg(BAND);
const NUMBER: Style = Style::new().fg(Color::Rgb(190, 160, 120)).bg(BAND);
const KEYWORD: Style = Style::new().fg(Color::Rgb(96, 139, 190)).bg(BAND);
/// Link text.
const LINK: Style = ACCENT.add_modifier(Modifier::UNDERLINED);
/// First- and second-level headings: Pi-style amber, bold, no bar.
const HEADING: Style = Style::new().fg(Color::Rgb(215, 143, 95));
/// Quote gutter bar.
const QUOTE: Style = ACCENT;
/// Checked task boxes.
const DONE: Style = Style::new().fg(Color::Rgb(125, 160, 125));

/// Render `text` as markdown into `out`, wrapping to `width` columns.
pub fn render(text: &str, width: usize, out: &mut Vec<Line<'static>>) {
    let width = width.max(8);
    let source: Vec<&str> = text.lines().collect();
    let mut para: Vec<String> = Vec::new();
    let mut i = 0;

    while i < source.len() {
        let line = source[i];
        let trimmed = line.trim();

        // Fenced code block: 3+ backticks (or tildes), closed by a line of
        // at least that many fence chars and no info string. A 4-backtick
        // fence may therefore wrap 3-backtick fences inside it.
        if let Some((ch, flen, info)) = fence_open(line) {
            flush_para(&mut para, width, out);
            let mut code: Vec<String> = Vec::new();
            i += 1;
            while i < source.len() && !fence_close(source[i], ch, flen) {
                code.push(source[i].to_string());
                i += 1;
            }
            i += 1; // skip the closing fence (if present)
            ensure_gap(out);
            let cfg = lang_for(&info);
            let highlighted = highlight(&code.join("\n"), cfg.as_ref());
            // The language rides on the first code line's right edge, so
            // the block needs no separate header row. No built-in indent:
            // code starts at the band's left edge, aligned with prose.
            for (idx, line) in highlighted.iter().enumerate() {
                let tag = if idx == 0 && !info.is_empty() {
                    Some(info.as_str())
                } else {
                    None
                };
                code_line(line, tag, width, CODE_BAND, out);
            }
            continue;
        }

        // Heading.
        let hashes = trimmed.chars().take_while(|&c| c == '#').count();
        if (1..=6).contains(&hashes) && trimmed[hashes..].starts_with(' ') {
            flush_para(&mut para, width, out);
            ensure_gap(out);
            let base = if hashes <= 2 { HEADING } else { Style::new() };
            let spans = inline(trimmed[hashes..].trim())
                .into_iter()
                .map(|(t, s)| (t, s.patch(base).add_modifier(Modifier::BOLD)))
                .collect::<Vec<_>>();
            flow(&[], &spans, width, 0, out);
            // Headings always leave a gap after them, so the block below
            // reads as separate; the next block's ensure_gap sees the blank
            // line and adds no second one.
            out.push(Line::from(""));
            i += 1;
            continue;
        }

        // Pipe table: a header row followed by a |---|---| separator.
        if line.contains('|')
            && i + 1 < source.len()
            && is_table_separator(source[i + 1])
        {
            flush_para(&mut para, width, out);
            let aligns = parse_alignment(source[i + 1]);
            let mut rows = vec![split_row(line)];
            i += 2;
            while i < source.len() && !source[i].trim().is_empty() && source[i].contains('|') {
                rows.push(split_row(source[i]));
                i += 1;
            }
            ensure_gap(out);
            render_table(&rows, &aligns, width, out);
            continue;
        }

        // Horizontal rule.
        if trimmed.len() >= 3
            && trimmed.chars().all(|c| matches!(c, '-' | '*' | '_' | ' '))
            && trimmed.chars().any(|c| matches!(c, '-' | '*' | '_'))
        {
            flush_para(&mut para, width, out);
            ensure_gap(out);
            out.push(Line::from(Span::styled("─".repeat(width), MUTED)));
            i += 1;
            continue;
        }

        // List item (unordered, ordered, or a task box; nesting via indent).
        if let Some((marker, content, marker_style)) = list_item(line) {
            flush_para(&mut para, width, out);
            let indent = (line.len() - line.trim_start().len()).min(width.saturating_sub(6));
            flow(&[(marker, marker_style)], &inline(content), width, indent, out);
            i += 1;
            continue;
        }

        // Block quote: consecutive '>' lines with an accent bar per
        // nesting level (no background band).
        if trimmed.starts_with('>') {
            flush_para(&mut para, width, out);
            let mut raw: Vec<String> = Vec::new();
            while i < source.len() && source[i].trim().starts_with('>') {
                raw.push(source[i].trim().to_string());
                i += 1;
            }
            let depth = raw
                .iter()
                .map(|l| l.chars().take_while(|&c| c == '>').count())
                .min()
                .unwrap_or(1)
                .max(1);
            let body: Vec<String> = raw
                .iter()
                .map(|l| l.trim_start_matches('>').trim_start().to_string())
                .collect();
            ensure_gap(out);
            let gutter_w = depth + 1; // bars plus one space
            let mut sub: Vec<Line<'static>> = Vec::new();
            flow(
                &[],
                &inline(&body.join(" ")),
                width.saturating_sub(gutter_w + 1),
                gutter_w,
                &mut sub,
            );
            let gutter: String = "▎".repeat(depth) + " ";
            for l in sub {
                // The flow's leading indent span becomes the gutter bar;
                // everything else keeps its own styling. No band behind it.
                let mut spans: Vec<Span> = Vec::with_capacity(l.spans.len());
                for (i, s) in l.spans.iter().enumerate() {
                    if i == 0 {
                        spans.push(Span::styled(gutter.clone(), QUOTE));
                    } else {
                        spans.push(Span::styled(s.content.clone(), s.style));
                    }
                }
                out.push(Line::from(spans));
            }
            continue;
        }

        // Blank line ends a paragraph; anything else continues it.
        if trimmed.is_empty() {
            flush_para(&mut para, width, out);
        } else {
            para.push(line.to_string());
        }
        i += 1;
    }
    flush_para(&mut para, width, out);
}

/// Flush accumulated paragraph lines as one flowed block.
/// If `line` opens a fenced code block, return `(fence char, fence length,
/// info string)`. A fence is 3+ backticks or tildes with at most 3 leading
/// spaces; a backtick fence's info string may not itself contain a backtick
/// (CommonMark), so ` ```rust ```` opens but ` ```a``` ```` does not.
fn fence_open(line: &str) -> Option<(char, usize, String)> {
    let indent = line.len() - line.trim_start().len();
    if indent > 3 {
        return None; // 4+ spaces is an indented code block, not a fence
    }
    let trimmed = line.trim_start();
    let ch = trimmed.chars().next()?;
    if ch != '`' && ch != '~' {
        return None;
    }
    let flen = trimmed.chars().take_while(|&c| c == ch).count();
    if flen < 3 {
        return None;
    }
    // Fence chars are ASCII, so the char count is a valid byte offset.
    let info = trimmed[flen..].trim().to_string();
    if ch == '`' && info.contains('`') {
        return None;
    }
    Some((ch, flen, info))
}

/// Whether `line` closes an open fence of `ch` repeated `flen` times: at
/// least `flen` fence chars and nothing but trailing whitespace after them.
fn fence_close(line: &str, ch: char, flen: usize) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    let count = trimmed.chars().take_while(|&c| c == ch).count();
    count >= flen && trimmed[count..].trim().is_empty()
}

fn flush_para(para: &mut Vec<String>, width: usize, out: &mut Vec<Line<'static>>) {
    if para.is_empty() {
        return;
    }
    let joined = std::mem::take(para).join(" ");
    ensure_gap(out);
    flow(&[], &inline(&joined), width, 0, out);
}

/// A blank line between blocks, unless one is already there.
fn ensure_gap(out: &mut Vec<Line<'static>>) {
    let last_blank = out
        .last()
        .map(|l| l.spans.iter().all(|s| s.content.trim().is_empty()))
        .unwrap_or(true);
    if !out.is_empty() && !last_blank {
        out.push(Line::from(""));
    }
}

/// Like `render_code_block` was: render `code` as a syntax-highlighted block
/// on `bg`. No gap is inserted before the block — callers decide the
/// surrounding spacing, which lets the tool-call renderer pack it tight
/// under its name.
pub fn render_code_block_on(
    code: &str,
    info: &str,
    width: usize,
    bg: Style,
    out: &mut Vec<Line<'static>>,
) {
    let width = width.max(8);
    let cfg = lang_for(info);
    let highlighted = highlight(code, cfg.as_ref());
    for (idx, line) in highlighted.iter().enumerate() {
        let tag = if idx == 0 && !info.is_empty() {
            Some(info)
        } else {
            None
        };
        code_line(line, tag, width, bg, out);
    }
}

/// One code line: styled token spans on `bg`, padded to full width. `tag`
/// (the fence language) rides right-aligned on the first line, in the gaps
/// the code left over.
fn code_line(
    spans: &[(String, Style)],
    tag: Option<&str>,
    width: usize,
    bg: Style,
    out: &mut Vec<Line<'static>>,
) {
    let on = bg;
    let mut all = Vec::with_capacity(spans.len() + 2);
    let mut used = 0;
    for (t, s) in spans {
        all.push(Span::styled(t.clone(), s.patch(on)));
        used += t.width();
    }
    let remaining = width.saturating_sub(used);
    // " rust " only fits when the line leaves room for it plus a gap.
    if let Some(tag) = tag {
        let tag_w = tag.width() + 2;
        if remaining > tag_w {
            all.push(Span::styled(" ".repeat(remaining - tag_w), on));
            all.push(Span::styled(format!(" {tag} "), MUTED.patch(on)));
            out.push(Line::from(all));
            return;
        }
    }
    if remaining > 0 {
        all.push(Span::styled(" ".repeat(remaining), on));
    }
    out.push(Line::from(all));
}

// ---- syntax highlighting ----

/// What the lightweight highlighter needs to know about a language.
struct Lang {
    line_comment: Option<&'static str>,
    block_comment: Option<(&'static str, &'static str)>,
    /// Single-char string delimiters, e.g. `"'` or `"'\``.
    quotes: &'static str,
    /// Triple-quote character for python-style long strings.
    triple: Option<char>,
    keywords: &'static [&'static str],
}

const RUST_KW: &[&str] = &[
    "fn", "let", "mut", "struct", "enum", "impl", "trait", "pub", "use", "mod", "match", "if",
    "else", "while", "for", "loop", "return", "break", "continue", "const", "static", "async",
    "await", "move", "ref", "where", "as", "in", "dyn", "crate", "super", "self", "Self", "type",
];
const C_LIKE_KW: &[&str] = &[
    "if", "else", "for", "while", "do", "return", "break", "continue", "switch", "case",
    "default", "function", "var", "let", "const", "class", "extends", "new", "delete", "typeof",
    "instanceof", "try", "catch", "finally", "throw", "async", "await", "interface", "type",
    "enum", "struct", "impl", "fn", "pub", "use", "mod", "match", "func", "void", "int", "bool",
    "static", "public", "private", "protected", "import", "export", "from", "package",
];
const LUA_KW: &[&str] = &[
    "local", "function", "end", "if", "then", "else", "elseif", "for", "while", "do", "return",
    "break", "nil", "true", "false", "and", "or", "not", "in", "repeat", "until", "goto",
];
const PYTHON_KW: &[&str] = &[
    "def", "class", "return", "if", "elif", "else", "for", "while", "in", "not", "and", "or",
    "is", "None", "True", "False", "import", "from", "as", "with", "try", "except", "finally",
    "raise", "lambda", "pass", "break", "continue", "global", "nonlocal", "yield", "async",
    "await", "del", "assert",
];
const BASH_KW: &[&str] = &[
    "if", "then", "else", "elif", "fi", "for", "while", "do", "done", "case", "esac", "function",
    "export", "local", "return", "in", "select", "until", "time", "source", "set", "unset",
];
const JSON_KW: &[&str] = &["true", "false", "null"];

/// The highlighter config for a fence label; `None` means plain text.
fn lang_for(info: &str) -> Option<Lang> {
    let name = info.split_whitespace().next()?.to_ascii_lowercase();
    Some(match name.as_str() {
        "rust" | "rs" => Lang {
            line_comment: Some("//"),
            block_comment: Some(("/*", "*/")),
            quotes: "\"'",
            triple: None,
            keywords: RUST_KW,
        },
        "go" | "golang" => Lang {
            line_comment: Some("//"),
            block_comment: Some(("/*", "*/")),
            quotes: "\"'`",
            triple: None,
            keywords: C_LIKE_KW,
        },
        "c" | "cpp" | "c++" | "cs" | "csharp" | "java" | "kotlin" | "swift" | "javascript"
        | "js" | "typescript" | "ts" | "jsx" | "tsx" => Lang {
            line_comment: Some("//"),
            block_comment: Some(("/*", "*/")),
            quotes: "\"'`",
            triple: None,
            keywords: C_LIKE_KW,
        },
        "lua" => Lang {
            line_comment: Some("--"),
            block_comment: None,
            quotes: "\"'",
            triple: None,
            keywords: LUA_KW,
        },
        "python" | "py" => Lang {
            line_comment: Some("#"),
            block_comment: None,
            quotes: "\"'",
            triple: Some('"'),
            keywords: PYTHON_KW,
        },
        "bash" | "sh" | "shell" | "zsh" => Lang {
            line_comment: Some("#"),
            block_comment: None,
            quotes: "\"'",
            triple: None,
            keywords: BASH_KW,
        },
        "json" => Lang {
            line_comment: None,
            block_comment: None,
            quotes: "\"",
            triple: None,
            keywords: JSON_KW,
        },
        "yaml" | "yml" | "toml" | "ini" | "ruby" | "rb" | "perl" | "r" => Lang {
            line_comment: Some("#"),
            block_comment: None,
            quotes: "\"'",
            triple: None,
            keywords: &[],
        },
        "html" | "xml" => Lang {
            line_comment: None,
            block_comment: Some(("<!--", "-->")),
            quotes: "\"'",
            triple: None,
            keywords: &[],
        },
        _ => return None,
    })
}

/// Tokenize a whole code block into styled spans, one vector per line.
/// Block comments and triple-quoted strings keep their state across lines.
fn highlight(code: &str, lang: Option<&Lang>) -> Vec<Vec<(String, Style)>> {
    let mut lines: Vec<Vec<(String, Style)>> = vec![Vec::new()];
    let mut plain = String::new();
    let chars: Vec<char> = code.chars().collect();
    let mut i = 0;

    enum Mode {
        Code,
        Block(String),
        Str(char),
        Triple(char),
    }
    let mut mode = Mode::Code;

    while i < chars.len() {
        match mode {
            Mode::Code => {
                let c = chars[i];
                if c == '\n' {
                    flush_plain(&mut plain, CODE_TEXT, &mut lines);
                    lines.push(Vec::new());
                    i += 1;
                    continue;
                }
                if let Some(lc) = lang.and_then(|l| l.line_comment)
                    && text_starts_with(&chars, i, lc) {
                        let mut j = i;
                        while j < chars.len() && chars[j] != '\n' {
                            j += 1;
                        }
                        flush_plain(&mut plain, CODE_TEXT, &mut lines);
                        push_text(&chars[i..j], COMMENT, &mut lines);
                        i = j;
                        continue;
                    }
                if let Some((open, close)) = lang.and_then(|l| l.block_comment)
                    && text_starts_with(&chars, i, open) {
                        flush_plain(&mut plain, CODE_TEXT, &mut lines);
                        // The opening delimiter is part of the comment.
                        push_text(&chars[i..i + open.chars().count()], COMMENT, &mut lines);
                        i += open.chars().count();
                        mode = Mode::Block(close.to_string());
                        continue;
                    }
                if let Some(t) = lang.and_then(|l| l.triple)
                    && c == t && chars[i..].iter().take(3).all(|&x| x == t) {
                        flush_plain(&mut plain, CODE_TEXT, &mut lines);
                        mode = Mode::Triple(t);
                        continue;
                    }
                if lang.map(|l| l.quotes.contains(c)).unwrap_or(false) {
                    flush_plain(&mut plain, CODE_TEXT, &mut lines);
                    mode = Mode::Str(c);
                    continue;
                }
                if c.is_ascii_digit() {
                    let mut j = i;
                    while j < chars.len()
                        && (chars[j].is_alphanumeric() || chars[j] == '.' || chars[j] == '_')
                    {
                        j += 1;
                    }
                    let num: String = chars[i..j].iter().collect();
                    flush_plain(&mut plain, CODE_TEXT, &mut lines);
                    lines.last_mut().unwrap().push((num, NUMBER));
                    i = j;
                    continue;
                }
                if c.is_alphanumeric() || c == '_' {
                    let mut j = i;
                    while j < chars.len() && (chars[j].is_alphanumeric() || chars[j] == '_') {
                        j += 1;
                    }
                    let word: String = chars[i..j].iter().collect();
                    flush_plain(&mut plain, CODE_TEXT, &mut lines);
                    let style = if lang
                        .map(|l| l.keywords.contains(&word.as_str()))
                        .unwrap_or(false)
                    {
                        KEYWORD
                    } else {
                        CODE_TEXT
                    };
                    lines.last_mut().unwrap().push((word, style));
                    i = j;
                    continue;
                }
                plain.push(c);
                i += 1;
            }
            Mode::Block(ref close) => {
                // Scan forward for the closing delimiter; an unclosed
                // comment runs to the end of the block.
                let mut j = i;
                let mut end = chars.len();
                while j < chars.len() {
                    if text_starts_with(&chars, j, close) {
                        end = j + close.chars().count();
                        break;
                    }
                    j += 1;
                }
                push_text(&chars[i..end], COMMENT, &mut lines);
                i = end;
                mode = Mode::Code;
            }
            Mode::Str(q) => {
                // `i` sits on the opening quote, so the span includes it.
                let mut j = i + 1;
                while j < chars.len() && chars[j] != '\n' {
                    if chars[j] == '\\' && j + 1 < chars.len() {
                        j += 2;
                        continue;
                    }
                    if chars[j] == q {
                        j += 1;
                        break;
                    }
                    j += 1;
                }
                push_text(&chars[i..j], STRING, &mut lines);
                i = j;
                mode = Mode::Code;
            }
            Mode::Triple(t) => {
                // `i` sits on the first quote of the opening triple.
                let mut j = i + 3;
                let mut end = chars.len();
                while j + 2 < chars.len() {
                    if chars[j] == t && chars[j + 1] == t && chars[j + 2] == t {
                        end = j + 3;
                        break;
                    }
                    j += 1;
                }
                push_text(&chars[i..end], STRING, &mut lines);
                i = end;
                mode = Mode::Code;
            }
        }
    }
    flush_plain(&mut plain, CODE_TEXT, &mut lines);
    lines
}

/// Append text as one styled span, splitting on newlines into fresh lines.
fn push_text(chars: &[char], style: Style, lines: &mut Vec<Vec<(String, Style)>>) {
    let text: String = chars.iter().collect();
    for (k, part) in text.split('\n').enumerate() {
        if k > 0 {
            lines.push(Vec::new());
        }
        if !part.is_empty() {
            lines.last_mut().unwrap().push((part.to_string(), style));
        }
    }
}

/// Flush buffered plain code characters as one span.
fn flush_plain(plain: &mut String, style: Style, lines: &mut [Vec<(String, Style)>]) {
    if !plain.is_empty() {
        lines
            .last_mut()
            .unwrap()
            .push((std::mem::take(plain), style));
    }
}

/// Parse a list-item line into (marker, content, marker style), covering
/// bullets, ordered lists, and task boxes.
fn list_item(line: &str) -> Option<(String, &str, Style)> {
    let trimmed = line.trim();
    for bullet in ["- ", "* ", "+ "] {
        if let Some(rest) = trimmed.strip_prefix(bullet) {
            // Task boxes first: "- [ ] todo" / "- [x] done".
            if let Some(rest) = rest.strip_prefix("[ ] ") {
                return Some(("☐ ".to_string(), rest, MUTED));
            }
            if let Some(rest) = rest
                .strip_prefix("[x] ")
                .or_else(|| rest.strip_prefix("[X] "))
            {
                return Some(("☑ ".to_string(), rest, DONE));
            }
            return Some(("- ".to_string(), rest, Style::new()));
        }
    }
    let digits: String = trimmed.chars().take_while(|c| c.is_ascii_digit()).collect();
    if !digits.is_empty() && trimmed[digits.len()..].starts_with(". ") {
        return Some((
            format!("{digits}. "),
            &trimmed[digits.chars().count() + 2..],
            ACCENT,
        ));
    }
    None
}

/// Whether a line is a table's `| --- | :--: |` separator row.
fn is_table_separator(line: &str) -> bool {
    let t = line.trim();
    !t.is_empty()
        && t.contains('-')
        && t.contains('|')
        && t.chars().all(|c| matches!(c, '|' | '-' | ':' | ' '))
}

/// Split a table row into trimmed cells, dropping the outer pipes.
fn split_row(line: &str) -> Vec<String> {
    let t = line.trim();
    let t = t.strip_prefix('|').unwrap_or(t);
    let t = t.strip_suffix('|').unwrap_or(t);
    t.split('|').map(|c| c.trim().to_string()).collect()
}

/// Column alignment from a separator row's `:---:` markers.
#[derive(Clone, Copy, PartialEq)]
enum Align {
    Left,
    Center,
    Right,
}

fn parse_alignment(sep: &str) -> Vec<Align> {
    split_row(sep)
        .into_iter()
        .map(|cell| match (cell.starts_with(':'), cell.ends_with(':')) {
            (true, true) => Align::Center,
            (false, true) => Align::Right,
            _ => Align::Left,
        })
        .collect()
}

/// Render collected table rows as aligned columns: bold header over a dim
/// rule, cells shrunk to fit the terminal.
fn render_table(rows: &[Vec<String>], aligns: &[Align], width: usize, out: &mut Vec<Line<'static>>) {
    let cols = rows.iter().map(|r| r.len()).max().unwrap_or(0);
    if cols == 0 {
        return;
    }
    let mut widths: Vec<usize> = vec![3; cols];
    for row in rows {
        for (ci, cell) in row.iter().enumerate().take(cols) {
            widths[ci] = widths[ci].max(cell.width());
        }
    }
    // Shrink the widest columns until the table fits.
    loop {
        let total: usize = widths.iter().sum::<usize>() + 3 * (cols - 1);
        if total <= width {
            break;
        }
        let widest = match widths.iter().enumerate().max_by_key(|(_, w)| **w) {
            Some((i, _)) => i,
            None => break,
        };
        if widths[widest] <= 3 {
            break;
        }
        widths[widest] -= 1;
    }

    for (ri, row) in rows.iter().enumerate() {
        let mut spans = Vec::with_capacity(3 * cols);
        for (ci, &w) in widths.iter().enumerate().take(cols) {
            if ci > 0 {
                spans.push(Span::styled(" │ ", MUTED));
            }
            // Cells carry inline formatting (bold, italic, code, links);
            // truncation happens on the plain text before parsing.
            let cell = row.get(ci).map(String::as_str).unwrap_or("");
            let fitted = fit_cell(cell, w);
            let mut cell_spans: Vec<(String, Style)> = inline(&fitted)
                .into_iter()
                .map(|(t, s)| {
                    if ri == 0 {
                        (t, s.add_modifier(Modifier::BOLD))
                    } else {
                        (t, s)
                    }
                })
                .collect();
            // Pad to the column width by display cells, per alignment.
            let used: usize = cell_spans.iter().map(|(t, _)| t.width()).sum();
            let pad = w.saturating_sub(used);
            match aligns.get(ci).copied().unwrap_or(Align::Left) {
                Align::Left => cell_spans.push((" ".repeat(pad), Style::new())),
                Align::Right => cell_spans.insert(0, (" ".repeat(pad), Style::new())),
                Align::Center => {
                    let left = pad / 2;
                    cell_spans.insert(0, (" ".repeat(left), Style::new()));
                    cell_spans.push((" ".repeat(pad - left), Style::new()));
                }
            }
            for (t, s) in cell_spans {
                spans.push(Span::styled(t, s));
            }
        }
        out.push(Line::from(spans));
        if ri == 0 {
            let total: usize = widths.iter().sum::<usize>() + 3 * (cols - 1);
            out.push(Line::from(Span::styled("─".repeat(total), MUTED)));
        }
    }
}

/// Truncate a cell to `w` display cells, marking what was cut.
fn fit_cell(s: &str, w: usize) -> String {
    if s.width() <= w {
        return s.to_string();
    }
    let mut out = String::new();
    let mut used = 0;
    for ch in s.chars() {
        let cw = UnicodeWidthChar::width(ch).unwrap_or(1).max(1);
        if used + cw > w.saturating_sub(1) {
            break;
        }
        out.push(ch);
        used += cw;
    }
    out.push('…');
    out
}

/// Greedily wrap `body` spans into lines of at most `width` cells. The
/// first line may carry `head` spans (e.g. a list marker); continuation
/// lines start at `indent` cells.
fn flow(
    head: &[(String, Style)],
    body: &[(String, Style)],
    width: usize,
    indent: usize,
    out: &mut Vec<Line<'static>>,
) {
    let mut words: Vec<(String, Style)> = head
        .iter()
        .flat_map(|(t, s)| t.split_whitespace().map(|w| (w.to_string(), *s)))
        .collect();
    words.extend(
        body.iter()
            .flat_map(|(t, s)| t.split_whitespace().map(|w| (w.to_string(), *s))),
    );
    if words.is_empty() {
        return;
    }

    let mut cur: Vec<(String, Style)> = Vec::new();
    let mut cur_w = indent;
    for (w, s) in &words {
        let ww = w.width().max(1);
        if !cur.is_empty() && cur_w + 1 + ww > width {
            out.push(line_from(&cur, indent));
            cur.clear();
            cur_w = indent;
        }
        if !cur.is_empty() {
            cur.push((" ".to_string(), Style::new()));
            cur_w += 1;
        }
        cur.push((w.clone(), *s));
        cur_w += ww;
    }
    if !cur.is_empty() {
        out.push(line_from(&cur, indent));
    }
}

/// Assemble one rendered line: indent spaces, then the styled spans.
fn line_from(spans: &[(String, Style)], indent: usize) -> Line<'static> {
    let mut all = Vec::new();
    if indent > 0 {
        all.push(Span::styled(" ".repeat(indent), Style::new()));
    }
    all.extend(spans.iter().map(|(t, s)| Span::styled(t.clone(), *s)));
    Line::from(all)
}

/// Split text into styled spans: `**bold**`, `*italic*`, `` `code` `` and
/// `[label](url)`. Unmatched markers stay literal.
fn inline(text: &str) -> Vec<(String, Style)> {
    let chars: Vec<char> = text.chars().collect();
    let mut out: Vec<(String, Style)> = Vec::new();
    let mut plain = String::new();
    let mut i = 0;

    while i < chars.len() {
        let c = chars[i];

        // `code`
        if c == '`'
            && let Some(rel) = (i + 1..chars.len()).find(|&j| chars[j] == '`') {
                push_plain(&mut plain, &mut out);
                let code: String = chars[i + 1..rel].iter().collect();
                out.push((format!(" {code} "), CODE));
                i = rel + 1;
                continue;
            }

        // ***bold italic***
        if c == '*' && chars.get(i + 1) == Some(&'*') && chars.get(i + 2) == Some(&'*')
            && let Some(rel) = (i + 3..chars.len()).find(|&j| {
                chars[j] == '*' && chars.get(j + 1) == Some(&'*') && chars.get(j + 2) == Some(&'*')
            }) {
                push_plain(&mut plain, &mut out);
                let inner: String = chars[i + 3..rel].iter().collect();
                out.push((
                    inner,
                    Style::new().add_modifier(Modifier::BOLD | Modifier::ITALIC),
                ));
                i = rel + 3;
                continue;
            }

        // **bold**
        if c == '*' && chars.get(i + 1) == Some(&'*')
            && let Some(rel) = (i + 2..chars.len())
                .find(|&j| chars[j] == '*' && chars.get(j + 1) == Some(&'*'))
            {
                push_plain(&mut plain, &mut out);
                let inner: String = chars[i + 2..rel].iter().collect();
                out.push((inner, Style::new().add_modifier(Modifier::BOLD)));
                i = rel + 2;
                continue;
            }

        // *italic*
        if c == '*' && chars.get(i + 1) != Some(&'*')
            && let Some(rel) = (i + 1..chars.len())
                .find(|&j| chars[j] == '*' && chars.get(j + 1) != Some(&'*'))
            {
                push_plain(&mut plain, &mut out);
                let inner: String = chars[i + 1..rel].iter().collect();
                out.push((inner, Style::new().add_modifier(Modifier::ITALIC)));
                i = rel + 1;
                continue;
            }

        // ~~strikethrough~~
        if c == '~' && chars.get(i + 1) == Some(&'~')
            && let Some(rel) = (i + 2..chars.len())
                .find(|&j| chars[j] == '~' && chars.get(j + 1) == Some(&'~'))
            {
                push_plain(&mut plain, &mut out);
                let inner: String = chars[i + 2..rel].iter().collect();
                out.push((inner, Style::new().add_modifier(Modifier::CROSSED_OUT)));
                i = rel + 2;
                continue;
            }

        // [label](url)
        if c == '['
            && let Some(close) = (i + 1..chars.len()).find(|&j| chars[j] == ']')
                && chars.get(close + 1) == Some(&'(')
                    && let Some(end) = (close + 2..chars.len()).find(|&j| chars[j] == ')') {
                        push_plain(&mut plain, &mut out);
                        let label: String = chars[i + 1..close].iter().collect();
                        let url: String = chars[close + 2..end].iter().collect();
                        out.push((label, LINK));
                        out.push((format!(" {url}"), MUTED));
                        i = end + 1;
                        continue;
                    }

        // A bare URL autolinks.
        if c == 'h' && (text_starts_with(&chars, i, "http://") || text_starts_with(&chars, i, "https://")) {
            let mut end = i;
            while end < chars.len() && !chars[end].is_whitespace() {
                end += 1;
            }
            push_plain(&mut plain, &mut out);
            let url: String = chars[i..end].iter().collect();
            out.push((url, LINK));
            i = end;
            continue;
        }

        plain.push(c);
        i += 1;
    }
    push_plain(&mut plain, &mut out);
    out
}

/// Whether `chars` at `start` begins with `prefix`.
fn text_starts_with(chars: &[char], start: usize, prefix: &str) -> bool {
    chars[start..]
        .iter()
        .zip(prefix.chars())
        .all(|(c, p)| c == &p)
}

fn push_plain(plain: &mut String, out: &mut Vec<(String, Style)>) {
    // Whitespace-only runs carry no style; the flow re-joins words anyway.
    if !plain.trim().is_empty() {
        out.push((std::mem::take(plain), Style::new()));
    } else {
        plain.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inline_parses_markers() {
        let spans = inline("a **b** `c` [d](e)");
        let texts: Vec<&str> = spans.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(texts, vec!["a ", "b", " c ", "d", " e"]);
        assert_eq!(spans[1].1, Style::new().add_modifier(Modifier::BOLD));
        assert_eq!(spans[3].1, LINK);
    }

    #[test]
    fn unmatched_markers_stay_literal() {
        let spans = inline("2 * 3 = 6 and a_b_c");
        let joined: String = spans.iter().map(|(t, _)| t.as_str()).collect();
        assert_eq!(joined, "2 * 3 = 6 and a_b_c");
    }

    #[test]
    fn headings_leave_a_gap_after_them() {
        let mut out = Vec::new();
        render("# Title\nsome text", 40, &mut out);
        // The heading line, then a blank line, then the paragraph.
        assert!(out.len() >= 3, "expected heading + gap + text: {out:?}");
        let heading = out
            .iter()
            .position(|l| l.spans.iter().any(|s| s.content.contains("Title")))
            .unwrap();
        assert!(
            out[heading + 1].spans.iter().all(|s| s.content.trim().is_empty()),
            "expected a blank line right after the heading"
        );
        // Words are separate spans, so compare the joined line text.
        let line_text: String = out[heading + 2]
            .spans
            .iter()
            .map(|s| s.content.as_ref())
            .collect();
        assert!(line_text.contains("some text"), "got: {line_text:?}");
    }

    #[test]
    fn code_block_gets_its_own_lines() {
        let mut out = Vec::new();
        render("text\n```rs\nfn main() {}\n```", 40, &mut out);
        // The language tag rides on the first code line's right edge —
        // there is no separate header row anymore.
        assert!(out
            .iter()
            .any(|l| l.spans.iter().any(|s| s.content == " rs ")));
        assert!(out.iter().any(|l| l.spans.iter().any(|s| s.content.contains("main"))));
        // No line is a bare "── rs ──" header.
        assert!(out
            .iter()
            .all(|l| !l.spans.iter().any(|s| s.content.starts_with("  ── "))));
    }

    #[test]
    fn code_blocks_highlight_tokens() {
        let mut out = Vec::new();
        render(
            "```rust\nfn main() { let x = \"hi\"; /* c */ let n = 42; }\n```",
            80,
            &mut out,
        );
        let styles: Vec<Style> = out
            .iter()
            .flat_map(|l| l.spans.iter().map(|s| s.style))
            .collect();
        assert!(styles.contains(&KEYWORD), "keyword style missing");
        assert!(styles.contains(&STRING), "string style missing");
        assert!(styles.contains(&COMMENT), "comment style missing");
        assert!(styles.contains(&NUMBER), "number style missing");
    }

    #[test]
    fn table_cells_support_inline_formatting() {
        let mut out = Vec::new();
        render(
            "| tool | note |\n|------|------|\n| **harness.call** | runs `code` |\n| *it* | plain |",
            60,
            &mut out,
        );
        let all_spans: Vec<&Span> = out.iter().flat_map(|l| l.spans.iter()).collect();
        // Bold cell text keeps its bold modifier.
        assert!(all_spans.iter().any(|s| s.content == "harness.call"
            && s.style == Style::new().add_modifier(Modifier::BOLD)));
        // Italic cell text keeps its italic modifier.
        assert!(all_spans.iter().any(|s| s.content == "it"
            && s.style == Style::new().add_modifier(Modifier::ITALIC)));
        // Inline code carries its dim band.
        assert!(all_spans
            .iter()
            .any(|s| s.content == " code " && s.style.bg == Some(Color::Rgb(38, 40, 48))));
    }

    #[test]
    fn blockquotes_get_a_gutter_and_no_band() {
        let mut out = Vec::new();
        render("> quoted text", 40, &mut out);
        let quote_lines: Vec<_> = out
            .iter()
            .filter(|l| l.spans.iter().any(|s| s.content.starts_with('▎')))
            .collect();
        assert!(!quote_lines.is_empty(), "no gutter bar rendered");
        // No background band: quote cells carry no bg of their own.
        assert!(out
            .iter()
            .flat_map(|l| l.spans.iter())
            .all(|s| s.style.bg.is_none()));
    }

    #[test]
    fn tables_render_as_aligned_columns() {
        let mut out = Vec::new();
        render("| name | qty |\n|------|----:|\n| apple | 3 |", 40, &mut out);
        let text: Vec<String> = out
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert!(text.iter().any(|l| l.contains('│') && l.contains("name")));
        assert!(text.iter().any(|l| l.contains('─')), "missing header rule");
        assert!(text.iter().any(|l| l.contains("apple") && l.contains('3')));
    }

    #[test]
    fn tables_have_no_left_margin() {
        // Tables used to carry a built-in two-column margin that no other
        // block has; rows and the header rule must start at column 0.
        let mut out = Vec::new();
        render("| name | qty |\n|------|----:|\n| apple | 3 |", 40, &mut out);
        assert!(!out.is_empty());
        for line in &out {
            let text: String = line.spans.iter().map(|s| s.content.as_ref()).collect();
            assert!(
                !text.starts_with(' '),
                "table line carries a left margin: {text:?}"
            );
        }
        // The header rule spans exactly the table's content width.
        let rule = out
            .iter()
            .find(|l| l.spans.iter().any(|s| s.content.starts_with('─')))
            .expect("no header rule");
        let rule_w: usize = rule.spans.iter().map(|s| s.content.width()).sum();
        // Each column is as wide as its widest cell: "apple" (5) and "qty" (3).
        assert_eq!(rule_w, "apple".width() + " │ ".width() + "qty".width());
    }

    #[test]
    fn task_lists_use_boxes() {
        let mut out = Vec::new();
        render("- [x] done\n- [ ] todo", 40, &mut out);
        let joined: String = out
            .iter()
            .flat_map(|l| l.spans.iter().map(|s| s.content.as_ref()))
            .collect();
        assert!(joined.contains('☑') && joined.contains('☐'), "{joined}");
    }

    #[test]
    fn inline_handles_strike_bold_italic_and_urls() {
        let spans = inline("~~x~~ ***y*** https://a.dev");
        let styles: Vec<Style> = spans.iter().map(|(_, s)| *s).collect();
        assert!(styles.contains(&Style::new().add_modifier(Modifier::CROSSED_OUT)));
        assert!(styles.contains(&Style::new().add_modifier(Modifier::BOLD | Modifier::ITALIC)));
        assert!(spans.iter().any(|(t, s)| t == "https://a.dev" && *s == LINK));
    }

    #[test]
    fn fence_open_and_close_rules() {
        // A backtick fence whose info string holds a backtick is not a fence.
        assert!(fence_open("```a``` x").is_none());
        assert_eq!(fence_open("```rust"), Some(('`', 3, "rust".to_string())));
        assert_eq!(fence_open("````"), Some(('`', 4, "".to_string())));
        assert_eq!(fence_open("~~~py"), Some(('~', 3, "py".to_string())));
        // Two backticks are not a fence; 4-space indent is an indented block.
        assert!(fence_open("`` x").is_none());
        assert!(fence_open("    ```").is_none());

        assert!(fence_close("```", '`', 3));
        assert!(fence_close("````", '`', 3)); // a longer close is fine
        assert!(!fence_close("```", '`', 4)); // too short to close
        assert!(!fence_close("``` rust", '`', 3)); // info on the close line
        assert!(fence_close("  ~~~  ", '~', 3)); // surrounding space is ok
        assert!(!fence_close("", '`', 3));
    }

    #[test]
    fn four_backtick_fence_wraps_three_backtick_fences() {
        // The screenshot bug: a 4-backtick fence containing literal
        // 3-backtick fences. The old parser closed early on the inner
        // ```, spilling the rest as plain text.
        let mut out = Vec::new();
        render("````markdown\n```\ncode\n```\n````", 40, &mut out);
        let text_of = |l: &Line| -> String {
            l.spans.iter().map(|s| s.content.as_ref()).collect()
        };
        // "code" renders as a code-block line (it carries the band bg).
        let code_line = out
            .iter()
            .find(|l| text_of(l).contains("code"))
            .expect("no line with 'code'");
        assert!(
            code_line.spans.iter().any(|s| s.style.bg == Some(Color::Rgb(34, 36, 44))),
            "'code' is not rendered as a code-block line"
        );
        // Both inner ``` fences survive as code lines, not terminators.
        let backtick_lines = out.iter().filter(|l| text_of(l).contains("```")).count();
        assert_eq!(backtick_lines, 2, "inner fences should be code lines");
    }

    #[test]
    fn tilde_fence_and_unclosed_fence() {
        let mut out = Vec::new();
        render("~~~\ncode here\n~~~", 40, &mut out);
        let joined: String = out
            .iter()
            .flat_map(|l| l.spans.iter().map(|s| s.content.as_ref()))
            .collect();
        assert!(joined.contains("code here"), "{joined}");

        // An unclosed fence runs to the end without panicking.
        let mut out = Vec::new();
        render("```rs\nlet x = 1;", 40, &mut out);
        let joined: String = out
            .iter()
            .flat_map(|l| l.spans.iter().map(|s| s.content.as_ref()))
            .collect();
        assert!(joined.contains("let x = 1;"), "{joined}");
    }
}
