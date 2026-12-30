//! Rendering in Pi's style: no borders anywhere. A scrolling transcript of
//! colored full-width bands (user messages, tool calls) and plain text
//! (assistant, thinking), a violet working line, a bare block-cursor
//! editor, and a two-line footer.

use crate::app::{App, Modal, ModalKind, Page, PageSection};
use crate::markdown;
use ratatui::{
    Frame,
    layout::{Alignment, Constraint, Direction, Layout, Rect},
    style::{Color, Modifier, Style},
    text::{Line, Span, Text},
    widgets::{Block, Paragraph, Wrap},
};
use serde::{Deserialize, Serialize};
use std::time::Instant;
use unicode_width::UnicodeWidthStr;

/// One entry of the transcript, in the order it happened. Serializable so
/// sessions can persist the full conversation for display.
#[derive(Clone, Serialize, Deserialize)]
pub enum Item {
    User(String),
    Assistant(String),
    Reasoning(String),
    ToolCall {
        name: String,
        arguments: String,
        /// Whether the call's body is hidden behind its name line. Runtime
        /// only — never persisted; a resumed session starts expanded.
        /// Toggled by clicking the chevron on the name line. Older session
        /// files ignore the field.
        #[serde(default, skip)]
        collapsed: bool,
    },
    ToolResult {
        #[serde(default)]
        name: String,
        output: String,
        /// Runtime-only: whether a truncated tail is shown in full. Never
        /// persisted; Ctrl+O expands every collapsed truncation before it
        /// toggles the global result view.
        #[serde(default, skip)]
        expanded: bool,
    },
    Error(String),
    Info(String),
    /// Splash art line, rendered in pure white.
    Art(String),
}

const SPINNER: [&str; 10] = ["⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "", "⠧", "", ""];

/// Full-width band behind user messages (Pi's dark slate).
fn user_bg() -> Style {
    Style::new().bg(Color::Rgb(44, 47, 58))
}
/// The tool band's background: a deeper green than the old one, per the
/// Pi comparison. Shared by the band and the argument text so they never
/// drift apart.
const TOOL_BG: Color = Color::Rgb(37, 65, 49);
/// Full-width band behind tool calls and their output.
fn tool_bg() -> Style {
    Style::new().bg(TOOL_BG)
}
/// Tool-call arguments (a path, a query): a muted sage green in the band's
/// own hue family — readable and calm, without saturated green's shout or
/// a cool gray clashing against the warm band.
const ARG_TEXT: Style =
    Style::new().bg(TOOL_BG).fg(Color::Rgb(148, 175, 148));
fn dim() -> Style {
    Style::new().fg(Color::DarkGray)
}
/// The thin steel-blue rules Pi draws above and below the editor.
const RULE: Style = Style::new().fg(Color::Rgb(70, 105, 140));

pub fn render(frame: &mut Frame, app: &mut App) -> Rect {
    let area = frame.area();
    let menu = if app.cmd_menu_active() {
        app.cmd_candidates()
            .into_iter()
            .map(|(name, desc)| (name.to_string(), desc.to_string()))
            .collect()
    } else if app.file_menu_active() {
        app.file_candidates()
            .into_iter()
            .map(|path| (path, String::new()))
            .collect()
    } else {
        Vec::new()
    };
    // A layout change (terminal resize, menu opening, the working row
    // toggling, the editor growing) shifts every area. Widgets only write
    // their own glyphs, so cells the new layout never touches would keep
    // the previous frame's content — green band stubs, stray numbers.
    // Reset the buffer whenever the layout key moves; steady frames are
    // unaffected.
    let key = [
        area.width,
        area.height,
        menu.len() as u16,
        app.busy as u16,
        editor_height(app, area.width),
    ];
    if app.last_layout != key {
        frame.buffer_mut().reset();
        app.last_layout = key;
    }
    let [transcript, working, menu_area, editor, footer] =
        areas(area, app.busy, menu.len() as u16, editor_height(app, area.width));

    if let Some(page) = app.page {
        render_page(frame, transcript, app, page);
    } else {
        render_transcript(frame, transcript, app);
    }
    if app.busy {
        render_working(frame, working, app);
    }
    render_menu(frame, menu_area, &menu, app.cmd_selected);
    render_editor(frame, editor, app);
    render_footer(frame, footer, app);
    if app.help_open {
        render_help(frame, area);
    } else if let (Some(message), Some(until)) = (&app.toast, app.toast_until) {
        if Instant::now() < until {
            render_toast(frame, transcript, message);
        } else {
            app.toast = None;
            app.toast_until = None;
        }
    }
    if let Some(modal) = &app.modal {
        render_modal(frame, area, app, modal);
    }
    transcript
}

/// Whether the caret is lit this frame (blinks on a phase, stays lit
/// briefly after the last keystroke).
fn caret_lit(app: &App) -> bool {
    let now = Instant::now();
    let typing = now.duration_since(app.last_key)
        < std::time::Duration::from_millis(CARET_BLINK_MS);
    let phase = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis())
        .unwrap_or(0);
    typing || (phase / CARET_BLINK_MS as u128).is_multiple_of(2)
}

/// The editor caret over a character: reverse video, so it reads as a
/// caret, not a selection.
const CARET: Style = Style::new().add_modifier(Modifier::REVERSED);
/// Caret blink period per half-cycle, in milliseconds (slow and calm).
pub(crate) const CARET_BLINK_MS: u64 = 900;
/// The editor caret where there is no character (empty or end of line):
/// a solid block, like Pi's empty editor.
const CARET_BLOCK: Style = Style::new().fg(Color::White);

/// The tint drawn over selected transcript lines.
const SELECT_BG: Color = Color::Rgb(62, 66, 84);

/// A small transient notification in the transcript's top-right corner.
fn render_toast(frame: &mut Frame, transcript: Rect, message: &str) {
    let width = message.chars().count() as u16 + 2;
    let area = Rect {
        x: transcript.x + transcript.width.saturating_sub(width + 1),
        y: transcript.y,
        width: width.min(transcript.width),
        height: 1,
    };
    frame.render_widget(
        Paragraph::new(Line::from(Span::styled(
            format!(" {message} "),
            Style::new().fg(Color::Black).bg(Color::Green),
        )))
        .alignment(Alignment::Center),
        area,
    );
}

// ---- pages ----

/// Accent color: selection bar, keys, enabled tags. A muted steel blue —
/// calm, never cyan.
const ACCENT: Style = Style::new().fg(Color::Rgb(96, 139, 190));
/// Success color: active provider/model, enabled tag. Muted green.
const OK: Style = Style::new().fg(Color::Rgb(125, 160, 125));
/// De-emphasized color: headers, details, hints.
const MUTED: Style = Style::new().fg(Color::DarkGray);

/// An in-TUI page (`/provider`, `/mcp`) shown in place of the transcript.
/// Modern layout: uppercase section labels with right-aligned counts, an
/// accent bar for the selected row, aligned columns with right-aligned
/// status tags, and a styled key bar at the bottom.
fn render_page(frame: &mut Frame, area: Rect, app: &App, page: Page) {
    let width = area.width as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();

    match page {
        Page::Providers => {
            lines.extend(section_header(
                "providers",
                Some(app.config.providers.len()),
                width,
            ));
            if app.config.providers.is_empty() {
                lines.push(empty_row("none — a to add"));
            } else {
                for (i, provider) in app.config.providers.iter().enumerate() {
                    let active = app.config.active_provider == Some(i);
                    lines.push(page_row(
                        app.page_section == PageSection::Providers && app.cursor_providers == i,
                        active,
                        &provider.name,
                        &provider.base_url,
                        if active { "active" } else { "" },
                        width,
                    ));
                }
            }

            lines.push(Line::from(""));
            let name = app
                .config
                .active_provider()
                .map(|p| p.name.clone())
                .unwrap_or_else(|| "—".to_string());
            lines.extend(section_header(
                &format!("models · {name}"),
                if app.models_loading {
                    None
                } else {
                    Some(app.detected_models.len())
                },
                width,
            ));
            if app.models_loading {
                lines.push(Line::from(Span::styled(
                    "  detecting models…",
                    Style::default().fg(Color::Yellow),
                )));
            } else if app.detected_models.is_empty() {
                lines.push(empty_row("none detected — m to refresh"));
            } else {
                for (i, model) in app.detected_models.iter().enumerate() {
                    let active = app.config.active_model.as_deref() == Some(model.as_str());
                    lines.push(page_row(
                        app.page_section == PageSection::Models && app.cursor_models == i,
                        active,
                        model,
                        "",
                        if active { "active" } else { "" },
                        width,
                    ));
                }
            }

            lines.push(Line::from(""));
            lines.push(help_bar(
                "a add · d del · enter activate · tab section · m refresh · esc back",
            ));
        }
        Page::Mcp => {
            lines.extend(section_header(
                "mcp servers",
                Some(app.config.mcp_servers.len()),
                width,
            ));
            if app.config.mcp_servers.is_empty() {
                lines.push(empty_row("none — a to add"));
            } else {
                for (i, server) in app.config.mcp_servers.iter().enumerate() {
                    let tag = if server.enabled { "on" } else { "off" };
                    // HTTP servers show their endpoint; stdio servers show the
                    // command and its args.
                    let detail = if server.is_http() {
                        format!("→ {}", server.url.as_deref().unwrap_or(""))
                    } else {
                        format!(
                            "{} {}",
                            server.command.as_deref().unwrap_or(""),
                            server.args.join(" ")
                        )
                        .trim()
                        .to_string()
                    };
                    lines.push(page_row(
                        app.cursor_mcp == i,
                        server.enabled,
                        &server.name,
                        &detail,
                        tag,
                        width,
                    ));
                }
            }

            lines.push(Line::from(""));
            lines.push(help_bar("a add · d del · enter toggle · esc back"));
        }
        Page::Sessions => {
            lines.extend(section_header(
                "sessions",
                Some(app.sessions.len()),
                width,
            ));
            if app.sessions.is_empty() {
                lines.push(empty_row("none — conversations save here automatically"));
            } else {
                for (i, session) in app.sessions.iter().enumerate() {
                    let active = app.session_id == session.id;
                    // The name column is 24 wide; keep labels inside it.
                    let name: String = session.name.chars().take(22).collect();
                    lines.push(page_row(
                        app.cursor_sessions == i,
                        active,
                        &name,
                        &session.id,
                        if active { "active" } else { "" },
                        width,
                    ));
                }
            }

            lines.push(Line::from(""));
            lines.push(help_bar("enter open · esc back"));
        }
        Page::Skills => {
            lines.extend(section_header(
                "skills",
                Some(app.skills.len()),
                width,
            ));
            if app.skills.is_empty() {
                lines.push(empty_row("none — add SKILL.md folders under ~/.fred-harness-tui/skills/"));
            } else {
                for (i, skill) in app.skills.iter().enumerate() {
                    // Show name (bold) and description (dim), with path in lighter color
                    let name = &skill.name;
                    let desc = &skill.description;
                    let path = skill.path.display().to_string();

                    // Truncate description if too long
                    let desc_display: String = if desc.chars().count() > 60 {
                        let truncated: String = desc.chars().take(57).collect();
                        format!("{truncated}...")
                    } else {
                        desc.clone()
                    };

                    lines.push(Line::from(vec![
                        Span::styled(
                            format!("  {} ", if app.cursor_skills == i { "▸" } else { " " }),
                            Style::new().fg(Color::Cyan),
                        ),
                        Span::styled(name.clone(), Style::new().fg(Color::White).add_modifier(Modifier::BOLD)),
                        Span::styled(" — ", Style::new().fg(Color::DarkGray)),
                        Span::styled(desc_display, Style::new().fg(Color::Gray)),
                    ]));

                    // Show path on next line, indented and dimmed
                    lines.push(Line::from(vec![
                        Span::styled(
                            "    ",
                            Style::new(),
                        ),
                        Span::styled(path, Style::new().fg(Color::DarkGray)),
                    ]));
                }
            }

            lines.push(Line::from(""));
            lines.push(help_bar("esc back"));
        }
    }

    frame.render_widget(Paragraph::new(Text::from(lines)).wrap(Wrap { trim: false }), area);
}

/// An uppercase section label with its count right-aligned.
fn section_header(title: &str, count: Option<usize>, width: usize) -> Vec<Line<'static>> {
    let title = title.to_uppercase();
    let count = count.map(|c| c.to_string()).unwrap_or_default();
    let pad = width.saturating_sub(title.chars().count() + 2 + count.chars().count());
    vec![Line::from(vec![
        Span::styled(format!("  {title}"), MUTED.add_modifier(Modifier::BOLD)),
        Span::styled(" ".repeat(pad), Style::new()),
        Span::styled(count, MUTED),
    ])]
}

/// One page row: accent bar when selected, dot for active, aligned columns,
/// right-aligned status tag.
fn page_row(
    selected: bool,
    active: bool,
    name: &str,
    detail: &str,
    tag: &str,
    width: usize,
) -> Line<'static> {
    let accent = if selected { "┃" } else { " " };
    let accent_style = if selected { ACCENT } else { Style::new() };
    let (dot, dot_style) = if active {
        ("●", OK)
    } else {
        ("·", MUTED)
    };
    let name_style = if selected {
        Style::new().add_modifier(Modifier::BOLD)
    } else {
        Style::new()
    };
    let tag_style = match tag {
        "" => Style::new(),
        "off" => MUTED,
        _ => OK,
    };

    // Columns: indent 2 · accent 2 · dot 2 · name 24 · detail … · tag right.
    let name_w = 24;
    let tag_w = tag.chars().count();
    let detail_w = width.saturating_sub(2 + 2 + 2 + name_w + tag_w + 1);
    let detail = trunc(detail, detail_w);
    let gap = width.saturating_sub(2 + 2 + 2 + name_w + detail.chars().count() + 1 + tag_w);

    Line::from(vec![
        Span::styled(format!("  {accent} "), accent_style),
        Span::styled(format!("{dot} "), dot_style),
        Span::styled(format!("{name:<name_w$}"), name_style),
        Span::styled(detail, MUTED),
        Span::styled(" ".repeat(gap), Style::new()),
        Span::styled(tag.to_string(), tag_style),
    ])
}

/// A dim placeholder line.
fn empty_row(text: &str) -> Line<'static> {
    Line::from(Span::styled(format!("  ({text})"), MUTED))
}

/// The key bar at the bottom of a page: keys in accent, descriptions dim.
fn help_bar(text: &str) -> Line<'static> {
    let mut spans = vec![Span::styled("  ", Style::new())];
    for (i, chunk) in text.split(" · ").enumerate() {
        if i > 0 {
            spans.push(Span::styled("  ·  ", MUTED));
        }
        let (key, desc) = chunk.split_once(' ').unwrap_or((chunk, ""));
        spans.push(Span::styled(key.to_string(), ACCENT));
        if !desc.is_empty() {
            spans.push(Span::styled(format!(" {desc}"), MUTED));
        }
    }
    Line::from(spans)
}

/// Truncate to `w` characters.
fn trunc(s: &str, w: usize) -> String {
    s.chars().take(w).collect()
}


/// A modal dialog (add flows), centered over everything. Each field renders
/// as an input row with an underline: dim when idle, accent when focused,
/// with a blinking caret in the focused field.
fn render_modal(frame: &mut Frame, area: Rect, app: &App, modal: &Modal) {
    let width = 56.min(area.width.saturating_sub(4));
    let height = (modal.fields.len() as u16 * 2 + 4).min(area.height.saturating_sub(2));
    let x = area.x + area.width.saturating_sub(width) / 2;
    let y = area.y + area.height.saturating_sub(height) / 2;
    let popup = Rect {
        width,
        height,
        x,
        y,
    };
    // Match the text rows' 2-space margins: the underline starts and ends
    // with the same padding as the labels and values.
    let dashes = width.saturating_sub(6) as usize;

    let title = match modal.kind {
        ModalKind::AddProvider => "new provider",
        ModalKind::AddMcp => "new mcp server",
    };
    let mut lines = Vec::new();
    for (i, (label, value)) in modal.fields.iter().enumerate() {
        let focused = i == modal.focus;
        let label_style = if focused {
            ACCENT.add_modifier(Modifier::BOLD)
        } else {
            MUTED
        };
        let value_style = if focused {
            Style::new().add_modifier(Modifier::BOLD)
        } else {
            Style::new()
        };

        let mut row = vec![
            Span::styled(format!("  {label:<10}"), label_style),
            Span::styled(value.clone(), value_style),
        ];
        if focused && caret_lit(app) {
            row.push(Span::styled("█", CARET_BLOCK));
        }
        lines.push(Line::from(row));

        // The input underline: accent under the focused field, dim elsewhere.
        let underline = if focused {
            ACCENT
        } else {
            Style::new().fg(Color::Rgb(60, 64, 78))
        };
        lines.push(Line::from(Span::styled(
            format!("  {}", "─".repeat(dashes)),
            underline,
        )));
    }
    lines.push(Line::from(""));
    lines.push(Line::from(Span::styled(
        "  tab field · enter confirm · esc cancel",
        MUTED,
    )));

    let block = Block::bordered()
        .title(format!(" {title} "))
        .title_style(ACCENT.add_modifier(Modifier::BOLD));
    frame.render_widget(Paragraph::new(Text::from(lines)).block(block), popup);
}

/// The completion menu above the editor: slash commands or `@` file tags.
fn render_menu(frame: &mut Frame, area: Rect, menu: &[(String, String)], selected: usize) {
    if menu.is_empty() {
        return;
    }
    let sel = selected.min(menu.len() - 1);
    let lines: Vec<Line> = menu
        .iter()
        .enumerate()
        .map(|(i, (name, desc))| {
            let on = i == sel;
            let name_style = if on {
                ACCENT.add_modifier(Modifier::BOLD)
            } else {
                ACCENT
            };
            Line::from(vec![
                Span::styled(
                    if on { "▸ " } else { "  " },
                    Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD),
                ),
                Span::styled(name.as_str(), name_style),
                Span::styled(format!("  {desc}"), dim()),
            ])
        })
        .collect();
    frame.render_widget(Paragraph::new(Text::from(lines)), area);
}

// ---- transcript ----

/// One transcript entry's rendered lines plus the hash that validates them.
/// A rebuild only re-renders entries whose hash changed, so a streaming
/// delta or a collapse toggle costs one item, not the whole transcript.
#[derive(Clone)]
pub struct ItemCache {
    pub(crate) hash: u64,
    pub(crate) width: u16,
    pub(crate) lines: Vec<Line<'static>>,
}

/// Hash of everything one transcript entry's render depends on: kind,
/// content lengths, and runtime flags. Content-equal items hash equal.
fn item_hash(item: &Item) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    std::mem::discriminant(item).hash(&mut h);
    match item {
        Item::User(s)
        | Item::Assistant(s)
        | Item::Reasoning(s)
        | Item::Error(s)
        | Item::Info(s)
        | Item::Art(s) => s.len().hash(&mut h),
        Item::ToolCall {
            name,
            arguments,
            collapsed,
        } => {
            name.len().hash(&mut h);
            arguments.len().hash(&mut h);
            collapsed.hash(&mut h);
        }
        Item::ToolResult { name, output, expanded } => {
            name.len().hash(&mut h);
            output.len().hash(&mut h);
            expanded.hash(&mut h);
        }
    }
    h.finish()
}

/// A shell call and its result render as one block, so they share one cache
/// entry (under the call) and the result's entry stays empty.
fn pair_hash(a: &Item, b: &Item) -> u64 {
    item_hash(a) ^ item_hash(b).rotate_left(17)
}

/// The transcript's rendered lines plus everything derived from them, kept
/// between frames so a mouse drag re-tints instead of rebuilding markdown
/// and highlighting from scratch.
#[derive(Clone, Default)]
pub struct TranscriptCache {
    pub(crate) fingerprint: u64,
    pub(crate) width: u16,
    pub(crate) total_lines: u16,
    /// Start line of each transcript entry in the rendered transcript;
    /// the last element is the total. Lets a frame slice its window
    /// straight from the per-entry cache without materializing everything.
    pub(crate) offsets: Vec<usize>,
    /// Lines past every entry range (hidden-thinking notice, trailing
    /// padding), rendered verbatim at the bottom.
    pub(crate) tail: Vec<Line<'static>>,
    pub(crate) tool_call_lines: Vec<(usize, usize)>,
}

/// A cheap fingerprint of everything the transcript render depends on:
/// item kinds, content lengths, and the runtime collapse flags. Rebuilding
/// markdown and highlighting is expensive, so frames that only move a
/// selection reuse the cached lines instead.
fn transcript_fingerprint(
    transcript: &[Item],
    show_reasoning: bool,
    show_tool_results: bool,
) -> u64 {
    use std::collections::hash_map::DefaultHasher;
    use std::hash::{Hash, Hasher};
    let mut h = DefaultHasher::new();
    show_reasoning.hash(&mut h);
    show_tool_results.hash(&mut h);
    for item in transcript {
        std::mem::discriminant(item).hash(&mut h);
        match item {
            Item::User(s)
            | Item::Assistant(s)
            | Item::Reasoning(s)
            | Item::Error(s)
            | Item::Info(s)
            | Item::Art(s) => s.len().hash(&mut h),
            Item::ToolCall {
                name,
                arguments,
                collapsed,
            } => {
                (name.len() + arguments.len()).hash(&mut h);
                collapsed.hash(&mut h);
            }
            Item::ToolResult { name, output, .. } => {
                (name.len() + output.len()).hash(&mut h);
            }
        }
    }
    h.finish()
}

fn render_transcript(frame: &mut Frame, area: Rect, app: &mut App) {
    let width = area.width.max(10) as usize;
    // Rebuild only when the content fingerprint or the wrap width changed;
    // a selection drag otherwise reuses the cached lines.
    let fingerprint =
        transcript_fingerprint(&app.transcript, app.show_reasoning, app.show_tool_results);
    if app.transcript_cache.fingerprint != fingerprint
        || app.transcript_cache.width != area.width
    {
        let mut lines: Vec<Line<'static>> = Vec::new();
        let mut tool_call_lines: Vec<(usize, usize)> = Vec::new();
        // Start line of each entry in the rendered transcript; the last
        // element is the total. Lets a frame slice its window straight from
        // the per-entry cache.
        let mut offsets: Vec<usize> = Vec::new();
        // Where the rendered tail (hidden-thinking notice, trailing padding)
        // starts; set in each branch below.
        let tail_start;
        if app.transcript.is_empty() {
            lines.push(Line::from(Span::styled(
                "message?  (!cmd runs a shell command)",
                dim(),
            )));
            tail_start = lines.len();
        } else {
            let hidden_reasoning = !app.show_reasoning
                && app.transcript
                    .iter()
                    .any(|item| matches!(item, Item::Reasoning(_)));
            // A blank line between items of different kinds, so messages and
            // tool exchanges read as separate beats; related items stay tight.
            let mut prev_kind: Option<&str> = None;
            // Set after rendering a collapsed tool call: its result disappears
            // with it, so the whole exchange collapses as one beat.
            let mut hide_result = false;
            // A shell call consumes its paired result: the two render as one
            // Pi-style block, so the result is skipped when we reach it.
            let mut pending_skip = false;
            // Per-entry cache: entries whose hash still matches are reused
            // as-is, so a rebuild only re-renders what changed.
            if app.item_cache.len() > app.transcript.len() {
                app.item_cache.clear();
            }
            app.item_cache.resize(app.transcript.len(), None);
            for (item_idx, item) in app.transcript.iter().enumerate() {
                // The entry's true first line: captured before the kind-gap
                // blank is pushed, so the entry's cache covers the gap too
                // and the window gather stays aligned with the offsets.
                let entry_start = lines.len();
                offsets.push(entry_start);
                if pending_skip {
                    pending_skip = false;
                    continue;
                }
                if !app.show_reasoning && matches!(item, Item::Reasoning(_)) {
                    continue;
                }
                // Tool results render unless Ctrl+O hides them.
                if !app.show_tool_results && matches!(item, Item::ToolResult { .. }) {
                    continue;
                }
                if hide_result && matches!(item, Item::ToolResult { .. }) {
                    continue;
                }
                hide_result = matches!(item, Item::ToolCall { collapsed: true, .. });
                // A blank line between items of different kinds, so messages
                // and tool exchanges read as separate beats. Reasoning owns
                // its padding exclusively — exactly one blank row above and
                // below — so kind transitions can never double or drop it.
                let kind = item_kind(item);
                let is_reasoning = matches!(item, Item::Reasoning(_));
                // A tool call that follows another tool item opens a fresh
                // band: parallel calls are separate exchanges, and without a
                // blank between them their green edges merge into one block.
                // A call's own result is not a ToolCall, so call+result still
                // stay tight as a single beat.
                let new_tool_band =
                    matches!(item, Item::ToolCall { .. }) && prev_kind == Some("tool");
                if is_reasoning {
                    // One row above whenever something precedes it. Two
                    // adjacent blocks share this single row: the upper one
                    // suppresses its own bottom row (next visible is
                    // reasoning), so the pair never doubles the separator.
                    if prev_kind.is_some() {
                        lines.push(Line::from(""));
                    }
                } else if new_tool_band
                    || (prev_kind.is_some()
                        && prev_kind != Some(kind)
                        && prev_kind != Some("reasoning")
                        && kind != "reasoning")
                {
                    lines.push(Line::from(""));
                }
                prev_kind = Some(kind);
                // A collapsible call registers its name line as a click target;
                // small-argument calls stay plain text. codemode is always
                // collapsible — its argument is a script, however short. The
                // name line sits one row below the band's top edge.
                if let Item::ToolCall { name, arguments, .. } = item
                    && (is_codemode(name) || (!small_inline(arguments) && name != "shell"))
                {
                    tool_call_lines.push((lines.len() + 1, item_idx));
                }
                // Shell and codemode calls consume their paired result: the
                // two render as one Pi-style block — the command on a bright
                // $ line, or the script on the band with its output below —
                // one band. The paired result is consumed here, exempt from
                // the hide-results mode — it *is* the command's stdout or the
                // script's printed output.
                if let Item::ToolCall { name, arguments, collapsed } = item
                    && (name == "shell" || is_codemode(name))
                {
                    let command = strip_arg_label(name, arguments).to_string();
                    let output = match app.transcript.get(item_idx + 1) {
                        Some(Item::ToolResult { name, output, expanded })
                            if name == "shell" || is_codemode(name) =>
                        {
                            Some((output, *expanded))
                        }
                        _ => None,
                    };
                    if let Some((output, expanded)) = output {
                        let hash = pair_hash(item, &app.transcript[item_idx + 1]);
                        let start = entry_start;
                        let reuse = app.item_cache[item_idx]
                            .as_ref()
                            .map(|e| e.hash == hash && e.width == area.width)
                            .unwrap_or(false);
                        if reuse {
                            if let Some(e) = &app.item_cache[item_idx] {
                                lines.extend(e.lines.iter().cloned());
                            }
                        } else {
                            if name == "shell" {
                                render_shell_exchange(&command, output, expanded, width, &mut lines);
                            } else {
                                render_codemode_exchange(
                                    name,
                                    &command,
                                    Some((output, expanded)),
                                    *collapsed,
                                    width,
                                    &mut lines,
                                );
                            }
                            if let Some(e) = app.item_cache.get_mut(item_idx) {
                                *e = Some(ItemCache {
                                    hash,
                                    width: area.width,
                                    lines: lines[start..].to_vec(),
                                });
                            }
                        }
                        // The result is consumed by the call.
                        if item_idx + 1 < app.item_cache.len() {
                            app.item_cache[item_idx + 1] = None;
                        }
                        pending_skip = true;
                        continue;
                    }
                }
                let hash = item_hash(item);
                let entry = app.item_cache[item_idx].take();
                let reuse = entry
                    .as_ref()
                    .map(|e| e.hash == hash && e.width == area.width)
                    .unwrap_or(false);
                if reuse {
                    if let Some(e) = &entry {
                        lines.extend(e.lines.iter().cloned());
                    }
                    app.item_cache[item_idx] = entry;
                } else {
                    let mut rendered: Vec<Line<'static>> = Vec::new();
                    item_lines(item, width, &mut rendered);
                    lines.extend(rendered);
                    // Cache from the entry's first line (including any
                    // leading gap blank) so gather ranges line up exactly.
                    app.item_cache[item_idx] = Some(ItemCache {
                        hash,
                        width: area.width,
                        lines: lines[entry_start..].to_vec(),
                    });
                }
                // Reasoning closes its own bottom padding: one blank row
                // unless the next *visible* item is another reasoning block.
                // Hidden items (hidden thinking, hidden or collapsed results)
                // don't consume the padding — the row below reasoning must
                // land before whatever the reader actually sees next.
                let hide_next_result = matches!(item, Item::ToolCall { collapsed: true, .. });
                let next_visible = app.transcript[item_idx + 1..].iter().find(|it| {
                    !(!app.show_reasoning && matches!(it, Item::Reasoning(_))
                        || hide_next_result && matches!(it, Item::ToolResult { .. }))
                });
                if is_reasoning && !matches!(next_visible, Some(Item::Reasoning(_))) {
                    lines.push(Line::from(""));
                }
            }
            tail_start = lines.len();
            if hidden_reasoning {
                lines.push(Line::from(Span::styled("thinking hidden · ctrl+t", dim())));
            }
            // A trailing blank line so the last item never sits flush against
            // the editor below.
            lines.push(Line::from(""));
        }
        // Everything past the last item (hidden-thinking notice, trailing
        // padding) belongs to no entry: it lives in its own tail segment so
        // item ranges stay exact.
        let tail = lines[tail_start..].to_vec();
        app.rendered_text_cache = None;
        offsets.push(tail_start);
        app.transcript_cache = TranscriptCache {
            fingerprint,
            width: area.width,
            total_lines: lines.len() as u16,
            offsets,
            tail,
            tool_call_lines,
        };
    }

    // Per-frame copy of just the visible window: tinting mutates these,
    // the cache stays pristine, and hidden lines never cost anything.
    app.total_lines = app.transcript_cache.total_lines;
    // The offset never runs past the end of the transcript. Clamping to
    // (total - viewport height) keeps the last line on the bottom edge;
    // clamping only to (total - 1) would let the reader scroll a full screen
    // of blank rows below the final message.
    let max_scroll = app.total_lines.saturating_sub(area.height);
    if app.auto_scroll {
        app.scroll = max_scroll;
    } else {
        app.scroll = app.scroll.min(max_scroll);
        // Scrolled down to the very bottom: re-stick so the view follows
        // new content instead of stranding it below the fold. (The height is
        // only known here, so the stick is decided at render time.)
        if app.scroll >= max_scroll {
            app.auto_scroll = true;
        }
    }
    let window_start = (app.scroll as usize).min(app.total_lines as usize);
    let window_end = window_start
        .saturating_add(area.height as usize)
        .min(app.total_lines as usize);
    // Gather the visible window straight from the per-entry cache: only the
    // lines on screen are cloned, hidden content never costs anything.
    let offsets = &app.transcript_cache.offsets;
    let mut lines: Vec<Line<'static>> = Vec::new();
    if app.transcript.is_empty() {
        // The placeholder line has no transcript entry to cache under.
        lines.push(Line::from(Span::styled(
            "message?  (!cmd runs a shell command)",
            dim(),
        )));
    } else {
        for i in 0..offsets.len().saturating_sub(1) {
            let start = offsets[i];
            let count = offsets[i + 1].saturating_sub(start);
            if count == 0 || start >= window_end || start + count <= window_start {
                continue;
            }
            let Some(entry) = app.item_cache.get(i).and_then(|e| e.as_ref()) else {
                continue;
            };
            let local_start = window_start.saturating_sub(start);
            let local_end = count.min(window_end.saturating_sub(start));
            // Lines past the entry's own rows are the transcript's trailing
            // padding blank, which belongs to no entry.
            for local in local_start..local_end {
                match entry.lines.get(local) {
                    Some(line) => lines.push(line.clone()),
                    None => lines.push(Line::from("")),
                }
            }
        }
    }
    // The tail segment (hidden-thinking notice, trailing padding) sits past
    // every entry range.
    let coverage = app.transcript_cache.offsets.last().copied().unwrap_or(0);
    if window_end > coverage {
        lines.extend(
            app.transcript_cache
                .tail
                .iter()
                .take(window_end - coverage)
                .cloned(),
        );
    }
    app.tool_call_lines = app.transcript_cache.tool_call_lines.clone();

    // Tint the selected lines within the window, in window coordinates.
    if let Some(((a_line, a_col), (b_line, b_col))) = app.selection {
        // A drag can run upward; normalize to start → end.
        let ((a_line, a_col), (b_line, b_col)) = if (a_line, a_col) <= (b_line, b_col) {
            ((a_line, a_col), (b_line, b_col))
        } else {
            ((b_line, b_col), (a_line, a_col))
        };
        for (i, line) in lines.iter_mut().enumerate() {
            let global = window_start + i;
            if global < a_line || global > b_line {
                continue;
            }
            // Only the selected character range gets tinted — middle
            // lines fully, the endpoint lines up to their column.
            let len: usize = line
                .spans
                .iter()
                .map(|s| s.content.chars().count())
                .sum();
            let (start, end) = if a_line == b_line {
                (a_col, b_col)
            } else if global == a_line {
                (a_col, len)
            } else if global == b_line {
                (0, b_col)
            } else {
                (0, len)
            };
            tint_selection(line, start.min(len), end.min(len), SELECT_BG);
        }
    }

    frame.render_widget(
        // Lines arrive pre-wrapped from item_lines and only the visible
        // window is passed in — together that is what makes drawing a huge
        // transcript cheap.
        Paragraph::new(Text::from(lines)),
        area,
    );
    // Affordance while scrolled away from the bottom: a floating hint at
    // the viewport edge, right-aligned and naming how much content hides
    // below — not part of the scrolling content.
    if !app.auto_scroll {
        let hidden = (app.total_lines as usize)
            .saturating_sub(window_start + area.height as usize);
        let text = if hidden > 0 {
            format!("↓ {hidden} lines below · ctrl+end")
        } else {
            "↓ jump to latest · ctrl+end".to_string()
        };
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(text, dim())))
                .alignment(Alignment::Right),
            Rect::new(
                area.x,
                area.y + area.height.saturating_sub(1),
                area.width,
                1,
            ),
        );
    }
}

/// Render a shell call and its result as one Pi-style block: the command on
/// a bright $ line, the output below it in dim gray, all inside one band.
fn render_shell_exchange(
    command: &str,
    output: &str,
    expanded: bool,
    width: usize,
    lines: &mut Vec<Line<'static>>,
) {
    lines.push(band_line(width, tool_bg()));
    let inner = width.saturating_sub(4).max(4);
    // Command and output share one left margin, like Pi. The command wraps
    // on its own so continuation rows hang under the prompt instead of
    // losing the indent at the wrap.
    for (i, line) in wrap_lines(command, inner).into_iter().enumerate() {
        let used = 4 + line.width();
        let mut spans = Vec::new();
        if i == 0 {
            spans.push(Span::styled(
                "  $ ".to_string(),
                tool_bg().fg(Color::White).add_modifier(Modifier::BOLD),
            ));
            spans.push(Span::styled(line.to_string(), tool_bg().fg(Color::White)));
        } else {
            spans.push(Span::styled(
                format!("    {line}"),
                tool_bg().fg(Color::White),
            ));
        }
        push_pad(&mut spans, used, width, tool_bg());
        lines.push(Line::from(spans));
    }
    // A one-line gap between command and output, like Pi — on the band so
    // the block stays continuous.
    lines.push(band_line(width, tool_bg()));
    // The output below, soft light gray on the same band — bright enough
    // to read like Pi's, without shouting; truncated tail-style with a
    // notice when it runs long.
    push_result_body(
        output,
        expanded,
        width,
        tool_bg().fg(Color::Rgb(190, 195, 205)),
        lines,
    );
    lines.push(band_line(width, tool_bg()));
}

/// Tint the characters in `[start, end)` of a line with `bg`, keeping every
/// other character's original style. Consecutive characters sharing an
/// effective style collapse into one span.
fn tint_selection(line: &mut Line<'static>, start: usize, end: usize, bg: Color) {
    let mut chars: Vec<(char, Style)> = Vec::new();
    for span in &line.spans {
        for c in span.content.chars() {
            chars.push((c, span.style));
        }
    }
    let mut out: Vec<Span<'static>> = Vec::new();
    for (idx, (c, style)) in chars.into_iter().enumerate() {
        let style = if idx >= start && idx < end {
            style.bg(bg)
        } else {
            style
        };
        match out.last_mut() {
            Some(last) if last.style == style => last.content.to_mut().push(c),
            _ => out.push(Span::styled(c.to_string(), style)),
        }
    }
    line.spans = out;
}

/// Strip the redundant `key: ` label from single-key tool calls saved before
/// the change, so old transcripts render the same as new ones.
fn strip_arg_label<'a>(name: &str, arguments: &'a str) -> &'a str {
    let key = match name {
        "read" | "ls" => "path: ",
        "shell" => "command: ",
        "run_lua" | "codemode" => "script: ",
        _ => return arguments,
    };
    arguments.strip_prefix(key).unwrap_or(arguments)
}

/// Whether a call's arguments are small enough to stay visible while the
/// call is collapsed: a single line of modest length (a path, a simple
/// query) — not a script or a wall of JSON.
fn small_inline(arguments: &str) -> bool {
    arguments.lines().count() == 1 && arguments.chars().count() <= 120
}

/// Which "beat" an item belongs to: items sharing a kind render without a
/// separating blank line (a tool call and its result stay together).
fn item_kind(item: &Item) -> &'static str {
    match item {
        Item::User(_) => "user",
        Item::Assistant(_) => "assistant",
        Item::Reasoning(_) => "reasoning",
        Item::ToolCall { .. } | Item::ToolResult { .. } => "tool",
        Item::Error(_) => "error",
        Item::Info(_) => "info",
        Item::Art(_) => "art",
    }
}

/// A full-width blank band row, used to pad banded items like cards.
fn band_line(width: usize, bg: Style) -> Line<'static> {
    Line::from(vec![Span::styled(" ".repeat(width), bg)])
}

/// Add one transcript item's lines, Pi-style: user messages and tool calls
/// get full-width colored bands; everything else is plain text.
/// The Lua code-mode tool, under its current name (`codemode`) or the old
/// one saved in transcripts from before the rename.
fn is_codemode(name: &str) -> bool {
    name == "codemode" || name == "run_lua"
}

/// Render a codemode call: the script on lines below the tool name, not
/// beside it — a script is a multi-line program, not an argument. The code
/// is syntax-highlighted but sits directly on the tool band, with no code
/// block band of its own.
fn render_codemode(
    name: &str,
    script: &str,
    collapsed: bool,
    width: usize,
    lines: &mut Vec<Line<'static>>,
) {
    lines.push(band_line(width, tool_bg()));
    push_codemode_name(name, width, lines);
    if !collapsed {
        push_codemode_script(script, width, lines);
    }
    lines.push(band_line(width, tool_bg()));
}

/// Render a codemode call and its result as one Pi-style block: the script
/// on the band, then the script's output below it in the same band, ending
/// with the run's `Took X.Xs` footer when it ran long enough. A collapsed
/// call shows only the name; the result vanishes with it.
fn render_codemode_exchange(
    name: &str,
    script: &str,
    result: Option<(&str, bool)>,
    collapsed: bool,
    width: usize,
    lines: &mut Vec<Line<'static>>,
) {
    lines.push(band_line(width, tool_bg()));
    push_codemode_name(name, width, lines);
    if !collapsed {
        push_codemode_script(script, width, lines);
        if let Some((output, expanded)) = result {
            // A one-row gap between script and output, on the band so the
            // block stays continuous — like the shell exchange.
            lines.push(band_line(width, tool_bg()));
            push_result_body(
                output,
                expanded,
                width,
                tool_bg().fg(Color::Rgb(190, 195, 205)),
                lines,
            );
        }
    }
    lines.push(band_line(width, tool_bg()));
}

/// The bold, bare tool-name line at the band's top — Pi shows no chevron;
/// clicking the name still collapses the call. One column of indent, like
/// Pi.
fn push_codemode_name(name: &str, width: usize, lines: &mut Vec<Line<'static>>) {
    let name_line = format!(" {name}");
    let mut spans = vec![Span::styled(
        name_line.clone(),
        tool_bg().fg(Color::White).add_modifier(Modifier::BOLD),
    )];
    push_pad(&mut spans, name_line.width(), width, tool_bg());
    lines.push(Line::from(spans));
}

/// The script part of a codemode call: highlighted Lua on the tool band
/// itself — syntax colors, but no second background inside the band, and no
/// spacer row: the code starts right under the name, like Pi. The block is
/// inset one column so the green band frames it on every side, like the top
/// and bottom band lines.
fn push_codemode_script(script: &str, width: usize, lines: &mut Vec<Line<'static>>) {
    const MAX_SCRIPT_LINES: usize = 16;
    let all_lines: Vec<&str> = script.lines().collect();
    let shown = all_lines.len().min(MAX_SCRIPT_LINES);
    let inner = width.saturating_sub(2).max(4);
    let mut buf: Vec<Line<'static>> = Vec::new();
    markdown::render_code_block_on(
        &all_lines[..shown].join("\n"),
        "lua",
        inner,
        tool_bg(),
        &mut buf,
    );
    for line in buf {
        let mut spans = vec![Span::styled(" ", tool_bg())];
        spans.extend(line.spans);
        let used: usize = spans.iter().map(|s| s.content.width()).sum();
        push_pad(&mut spans, used, width, tool_bg());
        lines.push(Line::from(spans));
    }
    if all_lines.len() > shown {
        // The notice rides inside the band as its last
        // row, so the block ends on one background instead of
        // switching backgrounds mid-flow.
        let text = format!(" ⋯ {} more lines", all_lines.len() - shown);
        let pad = inner.saturating_sub(text.width());
        let spans = vec![
            Span::styled(" ", tool_bg()),
            Span::styled(text, tool_bg().fg(Color::DarkGray)),
            Span::styled(" ".repeat(pad), tool_bg()),
            Span::styled(" ", tool_bg()),
        ];
        lines.push(Line::from(spans));
    }
}

fn item_lines(item: &Item, width: usize, lines: &mut Vec<Line<'static>>) {
    match item {
        Item::User(text) => {
            let inner = width.saturating_sub(4).max(4);
            lines.push(band_line(width, user_bg()));
            for line in wrap_lines(text, inner) {
                let mut spans = vec![Span::styled(format!("  {line}"), user_bg())];
                push_pad(&mut spans, line.width() + 2, width, user_bg());
                lines.push(Line::from(spans));
            }
            lines.push(band_line(width, user_bg()));
        }
        Item::Assistant(text) => {
            // Assistant replies render as markdown, Pi-style, indented on
            // both sides so wrapped lines never touch a terminal wall.
            const INDENT: usize = 2;
            let mut buf: Vec<Line<'static>> = Vec::new();
            markdown::render(
                &sanitize_output(text),
                width.saturating_sub(INDENT * 2),
                &mut buf,
            );
            for line in buf {
                let mut spans = vec![Span::raw(" ".repeat(INDENT))];
                spans.extend(line.spans);
                lines.push(Line::from(spans));
            }
        }
        // Thinking: indented italic dim text, no band, no label.
        Item::Reasoning(text) => {
            let text = sanitize_output(text);
            for line in wrap_lines(&text, width.saturating_sub(2).max(4)) {
                lines.push(Line::from(Span::styled(
                    format!("  {line}"),
                    dim().add_modifier(Modifier::ITALIC),
                )));
            }
        }
        // A codemode call renders its script on lines below the tool name,
        // not beside it — a script is a multi-line program, not an argument.
        Item::ToolCall { name, arguments, collapsed } if is_codemode(name) => {
            let script = arguments.strip_prefix("script: ").unwrap_or(arguments);
            render_codemode(name, script, *collapsed, width, lines);
        }
        Item::ToolCall { name, arguments, collapsed } => {
            // Sessions saved before the label drop still carry "key: …";
            // strip it at render time so old transcripts read like new ones.
            let arguments = strip_arg_label(name, arguments);
            // shell renders Pi-style: the command rides a $ prompt and is
            // never collapsed — it is the call's whole content.
            if name == "shell" {
                lines.push(band_line(width, tool_bg()));
                let inner = width.saturating_sub(4).max(4);
                // Wrap the command on its own: the "  $ " prompt rides the
                // first row and continuation rows hang under it, so the
                // indent survives the wrap.
                for (i, line) in wrap_lines(arguments, inner).into_iter().enumerate() {
                    let used = 4 + line.width();
                    let mut spans = Vec::new();
                    if i == 0 {
                        spans.push(Span::styled(
                            "  $ ".to_string(),
                            tool_bg().fg(Color::White).add_modifier(Modifier::BOLD),
                        ));
                        spans.push(Span::styled(line.to_string(), tool_bg().fg(Color::White)));
                    } else {
                        spans.push(Span::styled(
                            format!("    {line}"),
                            tool_bg().fg(Color::White),
                        ));
                    }
                    push_pad(&mut spans, used, width, tool_bg());
                    lines.push(Line::from(spans));
                }
                lines.push(band_line(width, tool_bg()));
                return;
            }
            let inner = width.saturating_sub(4).max(4);
            // Small arguments (a read path, a simple query) stay readable
            // always — no chevron, nothing to collapse. Only bodies big
            // enough to hide get a chevron; their output is viewed through
            // the global result mode (Ctrl+O), not a per-item toggle.
            let collapsible = !small_inline(arguments);
            let prefix = if collapsible {
                format!("  {} ", if *collapsed { "▸" } else { "▾" })
            } else {
                "  ".to_string()
            };
            lines.push(band_line(width, tool_bg()));
            if collapsible && *collapsed {
                // Name only — big arguments stay hidden behind the chevron.
                let name_only = format!("{prefix}{name}");
                let mut spans = vec![Span::styled(
                    name_only.clone(),
                    tool_bg().fg(Color::White).add_modifier(Modifier::BOLD),
                )];
                push_pad(&mut spans, name_only.width(), width, tool_bg());
                lines.push(Line::from(spans));
            } else if arguments.contains('\n') {
                // Pi layout: the first `key: value` rides the name line,
                // the rest align under it in their own column.
                let mut arg_lines = arguments.lines();
                let first = arg_lines.next().unwrap_or("");
                let head = format!("{prefix}{name} {first}");
                let name_end = prefix.chars().count() + name.chars().count();
                for (i, line) in wrap_lines(&head, inner).into_iter().enumerate() {
                    let used = line.width();
                    let mut spans = Vec::new();
                    if i == 0 {
                        spans.push(Span::styled(
                            line.chars().take(name_end).collect::<String>(),
                            tool_bg().fg(Color::White).add_modifier(Modifier::BOLD),
                        ));
                        spans.push(Span::styled(
                            line.chars().skip(name_end).collect::<String>(),
                            ARG_TEXT,
                        ));
                    } else {
                        spans.push(Span::styled(line, ARG_TEXT));
                    }
                    push_pad(&mut spans, used, width, tool_bg());
                    lines.push(Line::from(spans));
                }
                // Long values wrap at their own indent, hanging under the
                // first argument rather than reflowing into the tool name.
                let arg_indent = name_end + 1;
                let wrap_w = width.saturating_sub(arg_indent).max(4);
                let indent = " ".repeat(arg_indent);
                for arg_line in arg_lines {
                    for wrapped in wrap_lines(arg_line, wrap_w) {
                        let text = format!("{indent}{wrapped}");
                        let used = Span::raw(&text).width();
                        let mut spans = vec![Span::styled(text, ARG_TEXT)];
                        push_pad(&mut spans, used, width, tool_bg());
                        lines.push(Line::from(spans));
                    }
                }
            } else {
                let head = format!("{prefix}{name} {arguments}");
                // The prefix (spaces, plus a chevron when collapsible) sits
                // before the name.
                let name_end = prefix.chars().count() + name.chars().count();
                for (i, line) in wrap_lines(&head, inner).into_iter().enumerate() {
                    let used = line.width();
                    let mut spans = Vec::new();
                    if i == 0 {
                        spans.push(Span::styled(
                            line.chars().take(name_end).collect::<String>(),
                            tool_bg().fg(Color::White).add_modifier(Modifier::BOLD),
                        ));
                        spans.push(Span::styled(
                            line.chars().skip(name_end).collect::<String>(),
                            ARG_TEXT,
                        ));
                    } else {
                        spans.push(Span::styled(line, ARG_TEXT));
                    }
                    push_pad(&mut spans, used, width, tool_bg());
                    lines.push(Line::from(spans));
                }
            }
            lines.push(band_line(width, tool_bg()));
        }
        Item::ToolResult { name, output, expanded } => {
            let line_count = output.lines().count();
            let label = if name.is_empty() {
                "result".to_string()
            } else {
                format!("{name} result")
            };
            // A plain header line with the body right below it. There is no
            // per-item toggle: viewing results is a global mode (Ctrl+O),
            // and this arm only runs while that mode is on.
            let mut head = vec![
                Span::styled(
                    format!("  {label}"),
                    tool_bg().fg(Color::White).add_modifier(Modifier::BOLD),
                ),
                Span::styled(
                    format!(" · {line_count} lines"),
                    tool_bg().fg(Color::DarkGray),
                ),
            ];
            let used: usize = head.iter().map(|s| s.content.width()).sum();
            push_pad(&mut head, used, width, tool_bg());
            lines.push(Line::from(head));
            // The body stays on the tool band — one uniform card — with the
            // same dim gray as the header's meta text.
            push_result_body(
                output,
                *expanded,
                width,
                tool_bg().fg(Color::DarkGray),
                lines,
            );
            // Close the band like a tool call does, so the result reads as
            // one framed block instead of a lone tinted row.
            lines.push(band_line(width, tool_bg()));
        }
        Item::Error(text) => {
            for line in wrap_lines(text, width) {
                lines.push(Line::from(Span::styled(
                    format!("✗ {line}"),
                    Style::default().fg(Color::Red).add_modifier(Modifier::BOLD),
                )));
            }
        }
        Item::Info(text) => {
            for line in wrap_lines(text, width) {
                lines.push(Line::from(Span::styled(line, dim())));
            }
        }
        Item::Art(text) => {
            lines.push(Line::from(Span::styled(
                text.clone(),
                Style::new().fg(Color::White),
            )));
        }
    }
}

/// Pad a band row with background-colored spaces to the full width.
fn push_pad(spans: &mut Vec<Span>, used: usize, width: usize, bg: Style) {
    let remaining = width.saturating_sub(used);
    if remaining > 0 {
        spans.push(Span::styled(" ".repeat(remaining), bg));
    }
}

/// The output to show for a result, plus a trimming notice
/// for oversized ones (huge outputs are capped so one `cat` can't blow up
/// the transcript).
fn display_output(output: &str) -> (String, Option<String>) {
    const MAX: usize = 30_000;
    if output.len() <= MAX {
        return (output.to_string(), None);
    }
    let mut cut = MAX;
    while !output.is_char_boundary(cut) {
        cut -= 1;
    }
    let notice = format!("… showing {cut} of {} characters", output.len());
    (output[..cut].to_string(), Some(notice))
}

/// Lines beyond this keep only their tail, Pi-style: the dropped head is
/// replaced by a notice naming how many earlier lines were cut.
pub(crate) const MAX_OUTPUT_LINES: usize = 100;

/// Keep only the tail of a long output. Returns the kept text and the
/// number of dropped leading lines.
fn truncate_tail(text: &str, max_lines: usize) -> (String, usize) {
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() <= max_lines {
        return (text.to_string(), 0);
    }
    let dropped = lines.len() - max_lines;
    (lines[dropped..].join("\n"), dropped)
}

/// Tabs and stray carriage returns render as black blocks in ratatui's
/// cell buffer (shell output like `time`'s is full of tabs), so text gets
/// cleaned before it reaches the screen: tabs become spaces, CRs vanish.
fn sanitize_output(text: &str) -> String {
    if !text.contains('\t') && !text.contains('\r') {
        return text.to_string();
    }
    text.replace('\t', "    ").replace('\r', "")
}

/// Push a result body onto `lines` on the tool band: the trimmed text,
/// preceded by a Pi-style truncation notice when the head was dropped and
/// the body is not expanded, followed by the character-cap notice.
fn push_result_body(
    output: &str,
    expanded: bool,
    width: usize,
    body_style: Style,
    lines: &mut Vec<Line<'static>>,
) {
    let inner = width.saturating_sub(4).max(4);
    let (body, trimmed) = display_output(&sanitize_output(output));
    // Trailing newlines would wrap into an extra empty row, stacking a
    // second padding line above the closing band.
    let body = body.trim_end().to_string();
    // Expanding shows the whole body; collapsed keeps only the tail.
    let (tail, dropped) = truncate_tail(&body, MAX_OUTPUT_LINES);
    let shown = if expanded { body.as_str() } else { tail.as_str() };
    if dropped > 0 && !expanded {
        let text = format!("  ... ({dropped} earlier lines, ctrl+o to expand)");
        let mut spans = vec![Span::styled(text.clone(), tool_bg().fg(Color::DarkGray))];
        push_pad(&mut spans, text.width(), width, tool_bg());
        lines.push(Line::from(spans));
    }
    if shown.is_empty() {
        // An empty result still shows one framed row.
        let mut spans = vec![Span::styled("  ", tool_bg())];
        push_pad(&mut spans, 2, width, tool_bg());
        lines.push(Line::from(spans));
    }
    for line in wrap_lines(shown, inner) {
        let mut spans = vec![Span::styled(format!("  {line}"), body_style)];
        push_pad(&mut spans, line.width() + 2, width, tool_bg());
        lines.push(Line::from(spans));
    }
    if let Some(info) = trimmed {
        let mut spans = vec![Span::styled(
            format!("  {info}"),
            tool_bg().fg(Color::DarkGray),
        )];
        push_pad(&mut spans, info.width() + 2, width, tool_bg());
        lines.push(Line::from(spans));
    }
}

// ---- working line ----

fn render_working(frame: &mut Frame, area: Rect, app: &App) {
    let frame_char = SPINNER[(app.tick / 4) as usize % SPINNER.len()];
    frame.render_widget(
        Paragraph::new(Line::from(vec![
            Span::styled(format!("{frame_char} "), Style::default().fg(Color::Magenta)),
            Span::styled(
                "working",
                Style::default().fg(Color::White).add_modifier(Modifier::BOLD),
            ),
        ])),
        area,
    );
}

// ---- editor ----

fn render_editor(frame: &mut Frame, area: Rect, app: &App) {
    // The two framing rules, top and bottom.
    let rule = Paragraph::new(Line::from(Span::styled(
        "─".repeat(area.width as usize),
        RULE,
    )));
    frame.render_widget(rule.clone(), Rect::new(area.x, area.y, area.width, 1));
    frame.render_widget(
        rule,
        Rect::new(area.x, area.y + area.height.saturating_sub(1), area.width, 1),
    );
    // The input lives between them.
    let area = Rect::new(
        area.x,
        area.y + 1,
        area.width,
        area.height.saturating_sub(2),
    );

    let width = area.width.max(1) as usize;
    let mut lines: Vec<Line<'static>> = Vec::new();

    // Blink the caret on a half-second phase, but keep it lit for half a
    // second after the last keystroke so typing never strobes it. The
    // chatbox is not focused while a modal is open, so no caret then.
    let caret_on = app.modal.is_none() && caret_lit(app);

    if app.input.is_empty() {
        // An empty editor shows just the caret (blinking).
        if caret_on {
            lines.push(Line::from(Span::styled("█", CARET_BLOCK)));
        } else {
            lines.push(Line::from(""));
        }
    } else {
        // The caret replaces the character under it (reverse video), so it
        // never shifts text or reads as a selection.
        let cursor = app.cursor.min(app.input.len());
        let wrapped = wrap_with_positions(&app.input, width);
        let line_index = wrapped
            .iter()
            .rposition(|(_, start)| *start <= cursor)
            .unwrap_or(0);
        let line_start = wrapped[line_index].1;
        // Trailing spaces are trimmed for display, but the caret must still
        // see them: rebuild the cursor's line untrimmed so pressing space
        // visibly advances it.
        let line_end = wrapped
            .get(line_index + 1)
            .map(|(_, s)| *s)
            .unwrap_or(app.input.len());
        let column = app.input[line_start..cursor].chars().count();

        for (i, (line, _)) in wrapped.iter().enumerate() {
            if i == line_index && !app.busy {
                let chars: Vec<char> = app.input[line_start..line_end.min(app.input.len())]
                    .chars()
                    .collect();
                let before: String = chars[..column.min(chars.len())].iter().collect();
                let (at, at_style) = match chars.get(column) {
                    // A character under the caret: invert it.
                    Some(c) => (c.to_string(), CARET),
                    // End of line: a solid block, like a real cursor.
                    None => ("█".to_string(), CARET_BLOCK),
                };
                let after: String = if column < chars.len() {
                    chars[column + 1..].iter().collect()
                } else {
                    String::new()
                };
                if caret_on {
                    lines.push(Line::from(vec![
                        Span::raw(before),
                        Span::styled(at, at_style),
                        Span::raw(after),
                    ]));
                } else {
                    // Caret between blinks: the line renders untouched.
                    lines.push(Line::from(Span::raw(format!(
                        "{before}{at}{after}"
                    ))));
                }
            } else {
                lines.push(Line::from(Span::raw(line.clone())));
            }
        }
    }

    frame.render_widget(
        Paragraph::new(Text::from(lines)).wrap(Wrap { trim: false }),
        area,
    );
}

/// The five vertical bands, in one place so the event loop can compute the
/// transcript rect on frames it skips drawing.
fn areas(area: Rect, busy: bool, menu_len: u16, editor_h: u16) -> [Rect; 5] {
    Layout::default()
        .direction(Direction::Vertical)
        .constraints([
            Constraint::Min(1),
            Constraint::Length(if busy { 1 } else { 0 }),
            Constraint::Length(menu_len.min(8)),
            // Two rule lines frame the editor, like Pi.
            Constraint::Length(editor_h + 2),
            Constraint::Length(2),
        ])
        .areas(area)
}

/// The transcript's rectangle for a given terminal area — the event loop
/// uses it to map mouse positions on frames it skips drawing.
pub fn transcript_rect(area: Rect, busy: bool, menu_len: u16, editor_h: u16) -> Rect {
    areas(area, busy, menu_len, editor_h)[0]
}

/// How many editor lines the input needs (clamped).
pub fn editor_height(app: &App, area_width: u16) -> u16 {
    let width = area_width.max(1) as usize;
    let lines = wrap_lines(&app.input, width).len().max(1);
    (lines as u16).clamp(1, 6)
}

// ---- footer ----

/// Compact token counts for the footer readout: 999 → "999", 1500 →
/// "1.5k", 1_500_000 → "1.5m".
fn abbrev_tokens(n: usize) -> String {
    if n < 1_000 {
        return n.to_string();
    }
    let (div, suffix) = if n < 1_000_000 {
        (1_000.0, "k")
    } else {
        (1_000_000.0, "m")
    };
    let v = (n as f64 / div * 10.0).round() / 10.0;
    let body = format!("{v:.1}");
    let body = body.strip_suffix(".0").unwrap_or(&body);
    format!("{body}{suffix}")
}

fn render_footer(frame: &mut Frame, area: Rect, app: &App) {
    let [cwd_line, stats_line] = Layout::default()
        .direction(Direction::Vertical)
        .constraints([Constraint::Length(1), Constraint::Length(1)])
        .areas(area);

    if let Ok(cwd) = std::env::current_dir() {
        frame.render_widget(
            Paragraph::new(Line::from(Span::styled(cwd.display().to_string(), dim()))),
            cwd_line,
        );
    }

    // Context usage with the session token counters on one line, compacted:
    // "Context usage 11% (55k/500k) · tokens in 105k · out 10k". The
    // counters move once per finished request and persist with the session.
    let mut left = vec![Span::styled("Context usage ", MUTED)];
    match (app.context_tokens, app.context_window) {
        (Some(used), Some(max)) if max > 0 => {
            let pct = used.saturating_mul(100) / max;
            left.push(Span::styled(
                format!(
                    "{pct}% ({}/{})",
                    abbrev_tokens(used),
                    abbrev_tokens(max)
                ),
                ACCENT,
            ));
        }
        (Some(used), _) => left.push(Span::styled(
            format!("{} tokens", abbrev_tokens(used)),
            ACCENT,
        )),
        _ => left.push(Span::styled("—", MUTED)),
    }
    if app.session_input_tokens > 0 || app.session_output_tokens > 0 {
        left.push(Span::styled(" · tokens ", MUTED));
        left.push(Span::styled(
            format!(
                "in {} · out {}",
                abbrev_tokens(app.session_input_tokens),
                abbrev_tokens(app.session_output_tokens)
            ),
            ACCENT,
        ));
    }
    frame.render_widget(Paragraph::new(Line::from(left)), stats_line);

    // The selected model and reasoning effort live on the stats line,
    // right-aligned, whether or not a provider is picked yet.
    let model = app.config.active_model.as_deref().unwrap_or("—");
    let effort = app.config.reasoning_effort.as_deref().unwrap_or("default");
    let spans = vec![
        Span::styled("(", MUTED),
        Span::styled(
            app.config.active_provider().map(|p| p.name.as_str()).unwrap_or("no provider"),
            MUTED,
        ),
        Span::styled(") ", MUTED),
        Span::styled(model, OK),
        Span::styled(" · ", MUTED),
        Span::styled(effort, MUTED),
    ];
    frame.render_widget(
        Paragraph::new(Line::from(spans)).alignment(ratatui::layout::Alignment::Right),
        stats_line,
    );
}

// ---- help overlay ----

fn render_help(frame: &mut Frame, area: Rect) {
    const WIDTH: u16 = 52;
    const HEIGHT: u16 = 16;
    let x = area.x + area.width.saturating_sub(WIDTH) / 2;
    let y = area.y + area.height.saturating_sub(HEIGHT) / 2;
    let popup = Rect {
        width: WIDTH.min(area.width),
        height: HEIGHT.min(area.height),
        x,
        y,
    };

    let keys = [
        ("Enter", "send message"),
        ("Alt+Enter", "newline"),
        ("Up/Down", "recall messages (empty input)"),
        ("!cmd / !!cmd", "run shell (with / without model)"),
        ("@path", "tag a file or folder into the message"),
        ("/help", "commands: /settings /provider /model /mcp …"),
        ("Ctrl+T", "show/hide thinking"),
        ("Ctrl+O", "show/hide tool results"),
        ("PgUp/PgDn", "scroll transcript"),
        ("Ctrl+L", "clear transcript"),
        ("Ctrl+D", "exit"),
        ("Ctrl+C / Esc", "interrupt the run"),
        ("Enter while busy", "steer the run"),
        ("F1", "open this help"),
        ("Esc / ?", "close this help"),
    ];
    let lines: Vec<Line> = keys
        .iter()
        .map(|(key, desc)| {
            Line::from(vec![
                Span::styled(
                    format!("{key:<14}"),
                    ACCENT.add_modifier(Modifier::BOLD),
                ),
                Span::styled(*desc, Style::default().fg(Color::Gray)),
            ])
        })
        .collect();

    let block = Block::bordered()
        .title(" keys ")
        .title_style(Style::default().fg(Color::Magenta).add_modifier(Modifier::BOLD))
        .title_alignment(Alignment::Center);
    frame.render_widget(
        Paragraph::new(Text::from(lines))
            .block(block)
            .alignment(Alignment::Left),
        popup,
    );
}

// ---- text wrapping helpers ----

/// Split `text` into lines of at most `width` characters (counting chars,
/// not bytes), honoring explicit newlines.
fn wrap_lines(text: &str, width: usize) -> Vec<String> {
    wrap_with_positions(text, width)
        .into_iter()
        .map(|(line, _)| line)
        .collect()
}

/// Like [`wrap_lines`], but each line also reports its byte offset in the
/// original text (so the cursor can be mapped back onto it). Wraps at word
/// boundaries when possible, so long prose doesn't split mid-word.
fn wrap_with_positions(text: &str, width: usize) -> Vec<(String, usize)> {
    let mut out = Vec::new();
    let mut line = String::new();
    let mut line_start = 0usize;
    let mut count = 0usize;
    // (char position in the current line, byte offset just past the space)
    let mut last_space: Option<(usize, usize)> = None;

    // Emit the current line (trailing whitespace trimmed).
    macro_rules! flush {
        () => {
            out.push((std::mem::take(&mut line).trim_end().to_string(), line_start));
            count = 0;
            last_space = None;
        };
    }

    for (byte, c) in text.char_indices() {
        if count == width {
            if c == ' ' {
                // A space is the natural break: drop it, start a new line.
                flush!();
                line_start = byte + 1;
                continue;
            }
            match last_space.filter(|(sp, _)| *sp >= 1) {
                Some((sp, after)) => {
                    // Break before the last space; the remainder continues.
                    let keep: String = line.chars().take(sp).collect();
                    let rest: String = line.chars().skip(sp + 1).collect();
                    out.push((keep.trim_end().to_string(), line_start));
                    line = rest;
                    line_start = after;
                    count = line.chars().count();
                    last_space = None;
                }
                None => {
                    // No space to break at: hard-break (long token).
                    flush!();
                    line_start = byte;
                }
            }
        }
        if c == '\n' {
            flush!();
            line_start = byte + 1;
            continue;
        }
        line.push(c);
        count += 1;
        if c == ' ' {
            last_space = Some((count - 1, byte + 1));
        }
    }
    out.push((line.trim_end().to_string(), line_start));
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wraps_at_word_boundaries() {
        let wrapped = wrap_with_positions("hello world foo", 11);
        assert_eq!(wrapped[0].0, "hello world");
        assert_eq!(wrapped[1].0, "foo");
        // Byte offsets point back into the original text.
        assert_eq!(&"hello world foo"[wrapped[1].1..], "foo");
    }

    #[test]
    fn hard_breaks_long_tokens() {
        let wrapped = wrap_with_positions("abcdefghij k", 5);
        assert_eq!(wrapped[0].0, "abcde");
        assert_eq!(wrapped[1].0, "fghij");
        assert_eq!(wrapped[2].0, "k");
    }

    #[test]
    fn keeps_explicit_newlines() {
        let wrapped = wrap_with_positions("a\nb", 10);
        assert_eq!(wrapped.len(), 2);
        assert_eq!(wrapped[0].0, "a");
        assert_eq!(wrapped[1].0, "b");
    }

    #[test]
    fn greedy_fills_each_line() {
        // "aaa bbb ccc" at width 7: "aaa bbb" fits exactly, "ccc" follows.
        let wrapped = wrap_with_positions("aaa bbb ccc", 7);
        assert_eq!(wrapped[0].0, "aaa bbb");
        assert_eq!(wrapped[1].0, "ccc");
    }

    #[test]
    fn run_lua_renders_its_script_on_its_own_line() {
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "run_lua".to_string(),
                arguments: "script: print(1 + 1)".to_string(),
                collapsed: false,
            },
            40,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        // The tool name sits on its own line and the script starts below it.
        let name_idx = texts
            .iter()
            .position(|t| t.contains("run_lua"))
            .expect("no run_lua line");
        let script_idx = texts
            .iter()
            .position(|t| t.contains("print(1 + 1)"))
            .expect("no script line");
        assert_eq!(
            script_idx,
            name_idx + 1,
            "script must start right below the tool name, like Pi"
        );
        // The name line carries no script text.
        assert!(!texts[name_idx].contains("print"));
    }

    #[test]
    fn codemode_renders_on_the_tool_band_without_a_code_block_bg() {
        // The new name gets the same treatment as the old one, and the
        // script's syntax colors sit directly on the tool band — the old
        // code-block band must not show up inside it.
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "codemode".to_string(),
                arguments: "script: local x = 1 return x".to_string(),
                collapsed: false,
            },
            40,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert!(texts.iter().any(|t| t.contains("codemode")));
        let code_band = Color::Rgb(34, 36, 44);
        for line in &lines {
            for span in &line.spans {
                assert_ne!(span.style.bg, Some(code_band), "code block band leaked in");
            }
        }
    }

    #[test]
    fn long_run_lua_scripts_are_truncated() {
        let script: Vec<String> = (0..30).map(|i| format!("print({i})")).collect();
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "run_lua".to_string(),
                arguments: format!("script: {}", script.join("\n")),
                collapsed: false,
            },
            60,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        // Only the first 16 script lines render…
        let shown = texts.iter().filter(|t| t.contains("print(")).count();
        assert_eq!(shown, 16, "expected 16 shown script lines, got {shown}");
        // …and the remainder is summarized in one notice.
        assert!(
            texts.iter().any(|t| t.contains("14 more lines")),
            "missing truncation notice"
        );
    }

    #[test]
    fn expanded_result_ends_with_single_band_line() {
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolResult {
                name: "x".to_string(),
                output: "line one\nline two\n".to_string(),
                expanded: false,
            },
            40,
            &mut lines,
        );
        // The final row is the closing band…
        let last = lines.last().unwrap();
        assert!(last.spans.iter().all(|s| s.content.trim().is_empty()));
        // …and the body's last line sits directly above it, with no
        // stray blank row from a trailing newline.
        let prev: String = lines[lines.len() - 2]
            .spans
            .iter()
            .map(|s| s.content.as_ref())
            .collect();
        assert!(prev.contains("line two"), "got {prev:?}");
    }

    #[test]
    fn transcript_ends_with_padding_below_last_item() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.push(Item::ToolCall {
            name: "run_lua".to_string(),
            arguments: "script: print(1)".to_string(),
            collapsed: false,
        });
        app.transcript.push(Item::ToolResult {
            name: "run_lua".to_string(),
            output: "1\n".to_string(),
            expanded: false,
        });
        app.busy = false;
        // The padding tests are about result rows, so show them.
        app.show_tool_results = true;
        let mut term = Terminal::new(TestBackend::new(60, 20)).unwrap();
        let mut transcript_area = Rect::default();
        term.draw(|f| transcript_area = render(f, &mut app))
            .unwrap();
        // Scan the transcript buffer from the bottom up: the last visible
        // non-blank row must be the result header, and at least one blank
        // row must sit below it.
        let area = transcript_area;
        let buf = term.backend().buffer();
        let mut last_content_row = None;
        for y in (0..area.height).rev() {
            let blank = (0..area.width)
                .all(|x| buf[(area.x + x, area.y + y)].symbol() == " ");
            if !blank {
                last_content_row = Some(area.y + y);
                break;
            }
        }
        let row = last_content_row.expect("transcript has content");
        assert!(
            app.rendered_text().iter().any(|l| l.contains("print(1)")),
            "the call block should render"
        );
        assert!(
            row < area.y + area.height - 1,
            "result block sits flush against the bottom of the transcript"
        );
    }

    #[test]
    fn padding_survives_scrolled_overflow_transcripts() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        // A long assistant reply pushes the transcript past the viewport so
        // auto-scroll is exercised, then a collapsed tool result ends it.
        let long: String = (0..40)
            .map(|i| format!("line {i} of a long assistant reply\n"))
            .collect();
        app.transcript.push(Item::Assistant(long));
        app.transcript.push(Item::ToolCall {
            name: "run_lua".to_string(),
            arguments: "script: print(1)".to_string(),
            collapsed: false,
        });
        app.transcript.push(Item::ToolResult {
            name: "run_lua".to_string(),
            output: "1\n".to_string(),
            expanded: false,
        });
        app.busy = false;
        app.auto_scroll = true;
        app.show_tool_results = true;
        let mut term = Terminal::new(TestBackend::new(60, 12)).unwrap();
        let mut transcript_area = Rect::default();
        term.draw(|f| transcript_area = render(f, &mut app))
            .unwrap();
        let area = transcript_area;
        let buf = term.backend().buffer();
        let mut last_content_row = None;
        for y in (0..area.height).rev() {
            let blank = (0..area.width)
                .all(|x| buf[(area.x + x, area.y + y)].symbol() == " ");
            if !blank {
                last_content_row = Some(area.y + y);
                break;
            }
        }
        let row = last_content_row.expect("transcript has content");
        assert!(
            app.rendered_text().iter().any(|l| l.contains("print(1)")),
            "the call block should render"
        );
        assert!(
            row < area.y + area.height - 1,
            "scrolled transcript ends flush: scroll={} total={}",
            app.scroll,
            app.total_lines
        );
    }

    #[test]
    fn wheel_scrolls_up_and_resticks_at_the_bottom() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        for i in 0..40 {
            app.transcript
                .push(Item::Assistant(format!("line {i} of the transcript")));
        }
        app.busy = false;
        let mut term = Terminal::new(TestBackend::new(60, 12)).unwrap();
        let mut area = Rect::default();
        term.draw(|f| area = render(f, &mut app)).unwrap();
        let bottom = app.total_lines.saturating_sub(area.height);
        assert_eq!(app.scroll, bottom, "starts stuck at the bottom");
        assert!(app.auto_scroll);
        let wheel = |kind, row| crossterm::event::MouseEvent {
            kind,
            column: 5,
            row,
            modifiers: crossterm::event::KeyModifiers::NONE,
        };
        // Wheel up: the view must actually move off the bottom, un-sticking.
        for _ in 0..3 {
            let row = area.y + 1;
            app.handle_mouse(wheel(crossterm::event::MouseEventKind::ScrollUp, row), area);
            term.draw(|f| area = render(f, &mut app)).unwrap();
        }
        assert!(
            !app.auto_scroll && app.scroll < bottom,
            "wheel up moved the view: scroll={} bottom={} auto={}",
            app.scroll,
            bottom,
            app.auto_scroll
        );
        // Wheel back down past the bottom: the view returns and re-sticks.
        for _ in 0..5 {
            let row = area.y + 1;
            app.handle_mouse(wheel(crossterm::event::MouseEventKind::ScrollDown, row), area);
            term.draw(|f| area = render(f, &mut app)).unwrap();
        }
        assert!(
            app.auto_scroll && app.scroll == bottom,
            "wheel down re-stuck: scroll={} bottom={} auto={}",
            app.scroll,
            bottom,
            app.auto_scroll
        );
    }

    #[test]
    fn footer_shows_the_session_token_counters() {
        use crate::app::UiEvent;
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.busy = false;
        // Wide enough that the left readout and the right-aligned model
        // info never fight over cells.
        let mut term = Terminal::new(TestBackend::new(100, 12)).unwrap();
        let mut frame_area = Rect::default();
        term.draw(|f| {
            frame_area = f.area();
            render(f, &mut app);
        })
        .unwrap();
        let bottom_row = |term: &Terminal<TestBackend>, y: u16| -> String {
            let buf = term.backend().buffer();
            (0..100u16)
                .map(|x| buf[(x, y)].symbol().to_string())
                .collect()
        };
        // A fresh session has counted nothing: the counters stay hidden.
        let fresh = bottom_row(&term, frame_area.height - 1);
        assert!(fresh.contains("Context usage"), "fresh footer: {fresh:?}");
        assert!(!fresh.contains("tokens in"), "{fresh:?}");
        // Finished requests accumulate into compact counters on the same
        // line as the context readout.
        app.handle_event(UiEvent::Usage {
            context: 55_000,
            input: 50_000,
            output: 5_000,
        });
        app.handle_event(UiEvent::Usage {
            context: 110_000,
            input: 55_000,
            output: 5_000,
        });
        term.draw(|f| {
            frame_area = f.area();
            render(f, &mut app);
        })
        .unwrap();
        let shown = bottom_row(&term, frame_area.height - 1);
        assert!(shown.contains("110k tokens"), "{shown:?}");
        assert!(shown.contains("tokens in 105k · out 10k"), "{shown:?}");
    }

    #[test]
    fn abbrev_tokens_compacts_large_counts() {
        assert_eq!(abbrev_tokens(0), "0");
        assert_eq!(abbrev_tokens(340), "340");
        assert_eq!(abbrev_tokens(999), "999");
        assert_eq!(abbrev_tokens(1_000), "1k");
        assert_eq!(abbrev_tokens(1_500), "1.5k");
        assert_eq!(abbrev_tokens(12_345), "12.3k");
        assert_eq!(abbrev_tokens(55_000), "55k");
        assert_eq!(abbrev_tokens(500_000), "500k");
        assert_eq!(abbrev_tokens(1_000_000), "1m");
        assert_eq!(abbrev_tokens(1_500_000), "1.5m");
        assert_eq!(abbrev_tokens(12_345_678), "12.3m");
    }

    #[test]
    fn cannot_scroll_past_the_end_into_blank() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        // Comfortably taller than the viewport below.
        for i in 0..40 {
            app.transcript
                .push(Item::Assistant(format!("line {i} of the transcript")));
        }
        app.busy = false;
        app.auto_scroll = false;
        // Wind the wheel all the way down, past the end of the messages.
        app.scroll = u16::MAX;
        let mut term = Terminal::new(TestBackend::new(60, 12)).unwrap();
        let mut area = Rect::default();
        term.draw(|f| area = render(f, &mut app))
            .unwrap();
        // The offset is clamped to the transcript's end, so the viewport
        // bottom lands on the last message instead of a screen of blank.
        let max_scroll = app.total_lines.saturating_sub(area.height);
        assert!(
            app.scroll <= max_scroll,
            "scroll ran past the end: {} > {max_scroll}",
            app.scroll
        );
        // Scan up from the bottom for the last painted row: past the trailing
        // padding blank it sits within a couple of rows of the bottom edge.
        let buf = term.backend().buffer();
        let mut last_content = None;
        for y in (0..area.height).rev() {
            let blank = (0..area.width)
                .all(|x| buf[(area.x + x, area.y + y)].symbol() == " ");
            if !blank {
                last_content = Some(y);
                break;
            }
        }
        let row = last_content.expect("the last message should be on screen");
        assert!(
            row + 3 >= area.height,
            "the last message should sit at the bottom, not above a blank gap"
        );
    }

    #[test]
    fn gap_survives_cache_hit_frames() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.busy = false;
        let mut term = Terminal::new(TestBackend::new(60, 14)).unwrap();
        // First frame rebuilds the cache; the second reuses it through the
        // window gather — both must produce the same rows.
        term.draw(|f| {
            render(f, &mut app);
        })
        .unwrap();
        let first: Vec<String> = app.rendered_text().to_vec();
        term.draw(|f| {
            render(f, &mut app);
        })
        .unwrap();
        let second: Vec<String> = app.rendered_text().to_vec();
        assert_eq!(first, second, "cache-hit frame must render identically");
        // The blank gap between the art and the hint survives.
        let pos = first
            .iter()
            .position(|l| l.contains("Use /help"))
            .expect("hint line");
        assert!(
            first[pos - 1].trim().is_empty(),
            "gap before the hint is missing"
        );
    }

    #[test]
    fn adjacent_reasonings_share_one_separator() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.transcript.push(Item::Reasoning("first".to_string()));
        app.transcript.push(Item::Reasoning("second".to_string()));
        let mut term = Terminal::new(TestBackend::new(60, 20)).unwrap();
        let mut area = Rect::default();
        term.draw(|f| area = render(f, &mut app))
            .unwrap();
        let lines = app.rendered_text().to_vec();
        let a = lines.iter().position(|l| l.contains("first")).expect("first");
        let b = lines.iter().position(|l| l.contains("second")).expect("second");
        // One shared blank row between them, not bottom+top doubled.
        assert_eq!(
            stray_gap_rows(&term, area, a + 1, b).len(),
            1,
            "adjacent reasonings share a single separator"
        );
    }

    #[test]
    fn hidden_items_do_not_eat_reasoning_padding() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.transcript.push(Item::ToolCall {
            name: "read".to_string(),
            arguments: "{\"path\":\"x\"}".to_string(),
            collapsed: false,
        });
        // Hidden by the default result mode: must not consume padding.
        app.transcript.push(Item::ToolResult {
            name: "read".to_string(),
            output: "hi".to_string(),
            expanded: false,
        });
        app.transcript.push(Item::Reasoning("hmm".to_string()));
        app.transcript.push(Item::ToolCall {
            name: "grep".to_string(),
            arguments: "{\"pattern\":\"x\"}".to_string(),
            collapsed: false,
        });
        app.show_tool_results = false;
        let mut term = Terminal::new(TestBackend::new(60, 20)).unwrap();
        let mut area = Rect::default();
        term.draw(|f| area = render(f, &mut app))
            .unwrap();
        let lines = app.rendered_text().to_vec();
        let call1 = lines.iter().position(|l| l.contains("read")).expect("call");
        let think = lines.iter().position(|l| l.contains("hmm")).expect("reasoning");
        let call2 = lines.iter().position(|l| l.contains("grep")).expect("call2");
        assert_eq!(
            stray_gap_rows(&term, area, call1 + 1, think).len(),
            1,
            "one row above reasoning past a hidden result"
        );
        assert_eq!(
            stray_gap_rows(&term, area, think + 1, call2).len(),
            1,
            "one row below reasoning past a hidden result"
        );
    }

    #[test]
    fn wrapped_shell_commands_keep_their_indent() {
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "shell".to_string(),
                arguments:
                    "command: echo aaaa bbbb cccc dddd eeee ffff gggg".to_string(),
                collapsed: false,
            },
            30,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        // The command wraps on a narrow band; continuation rows hang under
        // the prompt with the indent intact. "eeee" only exists on the
        // wrapped row.
        let wrapped = texts
            .iter()
            .find(|t| t.contains("eeee"))
            .expect("wrapped row");
        assert!(
            wrapped.starts_with("    "),
            "continuation keeps the indent: {wrapped:?}"
        );
    }

    #[test]
    fn resize_leaves_no_stale_cells() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        for i in 0..40 {
            app.transcript
                .push(Item::Assistant(format!("line {i} of 10841 progress")));
        }
        app.busy = false;
        let mut term = Terminal::new(TestBackend::new(60, 20)).unwrap();
        let mut transcript = Rect::default();
        term.draw(|f| transcript = render(f, &mut app))
            .unwrap();
        // Shrink the viewport the way a monitor move does: every area
        // shifts, and the old frame's cells would leak into the editor
        // unless the draw resets the buffer.
        term.backend_mut().resize(60, 10);
        let mut transcript = Rect::default();
        term.draw(|f| transcript = render(f, &mut app))
            .unwrap();
        let editor_h = editor_height(&app, 60);
        let start = transcript.height;
        let end = (start + 2 + editor_h + 2).min(10);
        let buf = term.backend().buffer();
        for y in start..end {
            let row: String = (0..60u16)
                .map(|x| buf[(x, y)].symbol())
                .collect();
            assert!(
                !row.contains("10841"),
                "stale transcript cell leaked into the editor at row {y}"
            );
        }
    }

    #[test]
    fn tabs_never_reach_the_screen() {
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolResult {
                name: "shell".to_string(),
                output: "real\t0m7.485s\nuser\t0m34.095s\r\n".to_string(),
                expanded: false,
            },
            60,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert!(
            !texts.iter().any(|t| t.contains('\t') || t.contains('\r')),
            "control characters leaked to the render: {texts:?}"
        );
        assert!(texts.iter().any(|t| t.contains("0m7.485s")));
    }

    #[test]
    fn tool_results_toggle_with_ctrl_o() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.transcript.push(Item::ToolCall {
            name: "read".to_string(),
            arguments: "{\"path\":\"x\"}".to_string(),
            collapsed: false,
        });
        app.transcript.push(Item::ToolResult {
            name: "read".to_string(),
            output: "hi".to_string(),
            expanded: false,
        });
        let mut term = Terminal::new(TestBackend::new(60, 20)).unwrap();
        // Default: results are hidden.
        term.draw(|f| { render(f, &mut app); }).unwrap();
        assert!(
            !app.rendered_text().iter().any(|l| l.contains("result")),
            "results should be hidden by default"
        );
        // Ctrl+O reveals them, body included.
        app.show_tool_results = true;
        term.draw(|f| { render(f, &mut app); }).unwrap();
        assert!(
            app.rendered_text().iter().any(|l| l.contains("read result")),
            "the header should appear after ctrl+o"
        );
        assert!(
            app.rendered_text().iter().any(|l| l.contains("hi")),
            "the body should appear with the header"
        );
    }

    #[test]
    fn long_outputs_truncate_tail_with_a_notice() {
        let output: String = (0..250)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolResult {
                name: "shell".to_string(),
                output: output.clone(),
                expanded: false,
            },
            60,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        // 250 - 100 = 150 dropped, notice names them, tail survives.
        assert!(
            texts.iter().any(|t| t.contains("150 earlier lines")),
            "notice missing: {texts:?}"
        );
        assert!(
            texts.iter().any(|t| t.contains("line 249")),
            "tail missing"
        );
        assert!(
            !texts.iter().any(|t| t.trim() == "line 0"),
            "head should be dropped"
        );
        // Expanded shows everything and drops the notice.
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolResult {
                name: "shell".to_string(),
                output,
                expanded: true,
            },
            60,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert!(
            !texts.iter().any(|t| t.contains("earlier lines")),
            "notice should vanish when expanded"
        );
        assert!(
            texts.iter().any(|t| t.contains("line 0")),
            "expanded should show the head"
        );
    }

    #[test]
    fn shell_exchange_renders_command_and_output_together() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.transcript.push(Item::ToolCall {
            name: "shell".to_string(),
            arguments: "command: ls -la".to_string(),
            collapsed: false,
        });
        app.transcript.push(Item::ToolResult {
            name: "shell".to_string(),
            output: "total 0\nTook 0.0s".to_string(),
            expanded: false,
        });
        let mut term = Terminal::new(TestBackend::new(60, 20)).unwrap();
        term.draw(|f| {
            render(f, &mut app);
        })
        .unwrap();
        let joined = app.rendered_text().join("\n");
        assert!(joined.contains("$ ls -la"), "command line missing");
        assert!(joined.contains("total 0"), "output missing");
        // A blank band row separates command from output, like Pi.
        let cmd = app
            .rendered_text()
            .iter()
            .position(|l| l.contains("$ ls -la"))
            .unwrap();
        let out = app
            .rendered_text()
            .iter()
            .position(|l| l.contains("total 0"))
            .unwrap();
        assert_eq!(
            out, cmd + 2,
            "expected exactly one gap row between command and output"
        );
        assert!(app.rendered_text()[cmd + 1].trim().is_empty());
        // The result is consumed by the exchange, not rendered separately.
        assert!(
            !joined.contains("shell result"),
            "result rendered twice: {joined}"
        );
    }

    #[test]
    fn stored_path_labels_are_stripped_at_render_time() {
        // A session saved before the label drop still carries "path: …".
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "read".to_string(),
                arguments: "path: /tmp/x.txt".to_string(),
                collapsed: false,
            },
            60,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert!(
            texts.iter().any(|t| t.contains("/tmp/x.txt")),
            "the path should render"
        );
        assert!(
            !texts.iter().any(|t| t.contains("path: ")),
            "the stored label should be stripped"
        );
        // A stored shell call loses its "command: " label too.
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "shell".to_string(),
                arguments: "command: ls -la".to_string(),
                collapsed: false,
            },
            60,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert!(
            texts.iter().any(|t| t.contains('$') && t.contains("ls -la")),
            "shell should render as a $ command line"
        );
        assert!(
            !texts.iter().any(|t| t.contains("command: ")),
            "the stored command label should be stripped"
        );
    }

    #[test]
    fn small_argument_calls_have_no_collapse_affordance() {
        // A read call shows its path with no chevron at all…
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "read".to_string(),
                arguments: "path: /tmp/x.txt".to_string(),
                collapsed: false,
            },
            60,
            &mut lines,
        );
        let name: String = lines[1]
            .spans
            .iter()
            .map(|s| s.content.as_ref())
            .collect();
        assert!(name.contains("read") && name.contains("/tmp/x.txt"));
        assert!(!name.contains('▾') && !name.contains('▸'));
        // …and the click map skips it, so the result header is the only
        // collapse in the exchange.
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.transcript.push(Item::ToolCall {
            name: "read".to_string(),
            arguments: "path: /tmp/x.txt".to_string(),
            collapsed: false,
        });
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let mut term = Terminal::new(TestBackend::new(60, 20)).unwrap();
        term.draw(|f| {
            render(f, &mut app);
        })
        .unwrap();
        assert!(app.tool_call_lines.is_empty());
    }

    #[test]
    fn collapsed_small_calls_keep_their_arguments() {
        // A read call with a one-line path stays readable while collapsed…
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "read".to_string(),
                arguments: "path: /tmp/x.txt".to_string(),
                collapsed: true,
            },
            60,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert!(
            texts.iter().any(|t| t.contains("/tmp/x.txt")),
            "small arguments should survive the collapse"
        );
        // …while a multi-line script stays hidden behind the chevron.
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "run_lua".to_string(),
                arguments: "script: print(1)\nprint(2)".to_string(),
                collapsed: true,
            },
            60,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        assert!(
            !texts.iter().any(|t| t.contains("print")),
            "a script should stay hidden while collapsed"
        );
    }

    #[test]
    fn multi_key_calls_render_aligned_key_value_lines() {
        // Pi layout: the first argument rides the name line; later ones
        // align under it in their own column.
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "grep".to_string(),
                arguments: "path: /src\npattern: TODO".to_string(),
                collapsed: false,
            },
            60,
            &mut lines,
        );
        let texts: Vec<String> = lines
            .iter()
            .map(|l| l.spans.iter().map(|s| s.content.as_ref()).collect())
            .collect();
        let head = texts
            .iter()
            .find(|t| t.contains("grep") && t.contains("path: /src"))
            .expect("head line carries the first argument");
        let pattern_line = texts
            .iter()
            .find(|t| t.contains("pattern: TODO"))
            .expect("pattern argument line");
        // The later argument aligns under the first one on the name line
        // (counted in characters — the chevron glyph is wider in bytes).
        let first_col = head
            .find("path: /src")
            .map(|b| head[..b].chars().count())
            .expect("first arg on head");
        let indent = pattern_line.chars().count() - pattern_line.trim_start().chars().count();
        assert_eq!(indent, first_col, "arguments align under the first");
    }

    /// Rows between two rendered blocks that are blank with the default
    /// background — i.e. stray gaps. Band rows are blank too, but they
    /// carry the tool background, so they don't count.
    fn stray_gap_rows(
        term: &ratatui::Terminal<ratatui::backend::TestBackend>,
        area: Rect,
        from: usize,
        to: usize,
    ) -> Vec<usize> {
        let buf = term.backend().buffer();
        let tool = tool_bg().bg.unwrap();
        (from..to)
            .filter(|&y| {
                let cell = &buf[(area.x, area.y + y as u16)];
                let blank = (0..area.width)
                    .all(|x| buf[(area.x + x, area.y + y as u16)].symbol() == " ");
                blank && cell.bg != tool
            })
            .collect()
    }

    #[test]
    fn consecutive_tool_exchanges_are_separated_by_a_gap() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.transcript.push(Item::ToolCall {
            name: "read".to_string(),
            arguments: "{\"path\":\"x\"}".to_string(),
            collapsed: false,
        });
        app.transcript.push(Item::ToolResult {
            name: "read".to_string(),
            output: "hi".to_string(),
            expanded: false,
        });
        app.transcript.push(Item::ToolCall {
            name: "grep".to_string(),
            arguments: "{\"pattern\":\"x\"}".to_string(),
            collapsed: false,
        });
        let mut term = Terminal::new(TestBackend::new(60, 30)).unwrap();
        app.show_tool_results = true;
        let mut area = Rect::default();
        term.draw(|f| area = render(f, &mut app))
            .unwrap();
        let lines = app.rendered_text().to_vec();
        let result1 = lines
            .iter()
            .position(|l| l.contains("read result"))
            .expect("first result");
        let call2 = lines.iter().position(|l| l.contains("grep")).expect("second call");
        // Separate exchanges get one blank row between them, so their green
        // bands never fuse into a single block.
        assert_eq!(
            stray_gap_rows(&term, area, result1 + 1, call2).len(),
            1,
            "separate tool exchanges need a gap between them"
        );
    }

    #[test]
    fn parallel_tool_calls_are_separated_by_gaps() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        // Three calls announced together (the model's parallel tool calls),
        // then their results. Results stay hidden (the default), so only the
        // three call bands render — and each must read as its own card.
        for name in ["read", "grep", "fetch"] {
            app.transcript.push(Item::ToolCall {
                name: name.to_string(),
                arguments: "{\"q\":\"x\"}".to_string(),
                collapsed: false,
            });
        }
        for name in ["read", "grep", "fetch"] {
            app.transcript.push(Item::ToolResult {
                name: name.to_string(),
                output: "x".to_string(),
                expanded: false,
            });
        }
        app.busy = false;
        let mut term = Terminal::new(TestBackend::new(60, 30)).unwrap();
        let mut area = Rect::default();
        term.draw(|f| area = render(f, &mut app))
            .unwrap();
        let lines = app.rendered_text().to_vec();
        let read = lines.iter().position(|l| l.contains("read")).expect("read");
        let grep = lines.iter().position(|l| l.contains("grep")).expect("grep");
        let fetch = lines.iter().position(|l| l.contains("fetch")).expect("fetch");
        // Neighbouring calls are split by exactly one blank row, so the green
        // bands never fuse into a single giant block.
        assert_eq!(
            stray_gap_rows(&term, area, read + 1, grep).len(),
            1,
            "read and grep calls must be separated"
        );
        assert_eq!(
            stray_gap_rows(&term, area, grep + 1, fetch).len(),
            1,
            "grep and fetch calls must be separated"
        );
    }

    #[test]
    fn reasoning_gets_a_single_gap_line() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.transcript.push(Item::ToolCall {
            name: "read".to_string(),
            arguments: "{\"path\":\"x\"}".to_string(),
            collapsed: false,
        });
        app.transcript.push(Item::Reasoning("hmm".to_string()));
        app.transcript.push(Item::ToolCall {
            name: "grep".to_string(),
            arguments: "{\"pattern\":\"x\"}".to_string(),
            collapsed: false,
        });
        let mut term = Terminal::new(TestBackend::new(60, 30)).unwrap();
        let mut area = Rect::default();
        term.draw(|f| area = render(f, &mut app))
            .unwrap();
        let lines = app.rendered_text().to_vec();
        let call1 = lines.iter().position(|l| l.contains("read")).expect("first call");
        let think = lines.iter().position(|l| l.contains("hmm")).expect("reasoning");
        let call2 = lines.iter().position(|l| l.contains("grep")).expect("second call");
        // Exactly one blank row above and below the reasoning: not flush
        // against the bands, not padded twice.
        assert_eq!(
            stray_gap_rows(&term, area, call1 + 1, think).len(),
            1,
            "one gap line above the reasoning"
        );
        assert_eq!(
            stray_gap_rows(&term, area, think + 1, call2).len(),
            1,
            "one gap line below the reasoning"
        );
    }

    #[test]
    fn collapsed_tool_call_hides_its_result() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.transcript.push(Item::ToolCall {
            name: "run_lua".to_string(),
            arguments: "script: print(1)".to_string(),
            collapsed: true,
        });
        app.transcript.push(Item::ToolResult {
            name: "run_lua".to_string(),
            output: "1\n".to_string(),
            expanded: false,
        });
        let mut term = Terminal::new(TestBackend::new(60, 20)).unwrap();
        app.show_tool_results = true;
        let mut area = Rect::default();
        term.draw(|f| area = render(f, &mut app)).unwrap();
        // The result header is gone while the call is collapsed…
        assert!(
            !app.rendered_text().iter().any(|l| l.contains("result")),
            "collapsed call still shows its result"
        );
        // …and the call's own name line survives.
        assert!(app.rendered_text().iter().any(|l| l.contains("run_lua")));
        // Expanding the call brings the script's output back, inside the
        // band — no separate result header anymore.
        if let Some(Item::ToolCall { collapsed, .. }) = app.transcript.get_mut(0) {
            *collapsed = false;
        }
        term.draw(|f| area = render(f, &mut app)).unwrap();
        assert!(
            app.rendered_text()
                .iter()
                .any(|l| l.trim() == "1"),
            "expanded call should show its output"
        );
    }

    #[test]
    fn tool_call_click_map_points_at_the_name_line() {
        use ratatui::backend::TestBackend;
        use ratatui::Terminal;
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.transcript.push(Item::ToolCall {
            name: "run_lua".to_string(),
            arguments: "script: print(1)".to_string(),
            collapsed: false,
        });
        let mut term = Terminal::new(TestBackend::new(60, 20)).unwrap();
        let mut area = Rect::default();
        term.draw(|f| area = render(f, &mut app)).unwrap();
        // The mapped line is the name row itself, not the band edge above
        // it — clicking there must toggle the call.
        let (line, _) = app.tool_call_lines[0];
        assert_eq!(app.rendered_text()[line].trim(), "run_lua");
    }

    #[test]
    fn collapsed_tool_call_shows_only_its_name() {
        let mut lines = Vec::new();
        item_lines(
            &Item::ToolCall {
                name: "run_lua".to_string(),
                arguments: "script: print(1 + 1)".to_string(),
                collapsed: true,
            },
            40,
            &mut lines,
        );
        // Top band, bare name line, bottom band — and nothing of the
        // script. Like Pi, the name carries no chevron.
        assert_eq!(lines.len(), 3, "collapsed call should be three rows");
        let name: String = lines[1]
            .spans
            .iter()
            .map(|s| s.content.as_ref())
            .collect();
        assert!(name.contains("run_lua"), "got {name:?}");
        assert!(!name.contains('▸') && !name.contains('▾'), "got {name:?}");
        assert!(!name.contains("print"));
    }

    #[test]
    fn tinting_covers_only_the_selected_range() {
        let mut line = Line::from(vec![
            Span::raw("hello "),
            Span::styled("world", Style::new().fg(Color::Red)),
        ]);
        let bg = Color::Rgb(1, 2, 3);
        // Characters 2..7 of "hello world": "llo w".
        tint_selection(&mut line, 2, 7, bg);
        let styled: Vec<(String, bool)> = line
            .spans
            .iter()
            .map(|s| (s.content.to_string(), s.style.bg.is_some()))
            .collect();
        assert_eq!(
            styled,
            vec![
                ("he".to_string(), false),
                ("llo ".to_string(), true),
                ("w".to_string(), true),
                ("orld".to_string(), false),
            ]
        );
    }
}
