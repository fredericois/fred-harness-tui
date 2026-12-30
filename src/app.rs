//! Application state: the transcript, the input box, and the event plumbing
//! between the UI thread and the agent workers. Configuration lives on disk
//! and is changed through slash commands — there is no settings screen.

use crate::agent::{AgentConfig, start_turn};
use crate::config::{Config, Provider};
use crate::mcp::McpServerConfig;
use crate::sessions::{self, SessionFile, SessionMeta};
use crate::ui::{Item, ItemCache, TranscriptCache};
use crossterm::event::{KeyCode, KeyEvent, KeyModifiers, MouseButton, MouseEvent, MouseEventKind};
use openai_compatible_rs::{DetectedModel, ToolMessage};
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::{Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Instant;

/// Events flowing from workers (model detection, the agent loop) to the UI.
pub enum UiEvent {
    /// A piece of the model's reasoning.
    Reasoning(String),
    /// A piece of the model's answer.
    Delta(String),
    /// The model started a tool call with this name (arguments may stream).
    ToolCallStarted(String),
    /// A piece of a tool call's JSON arguments as it streams in.
    ToolCallDelta { index: usize, arguments: String },
    /// A tool call completed (its full JSON arguments).
    ToolCall { arguments: String },
    /// A tool finished; `name` is the tool, `output` what gets fed back.
    ToolResult { name: String, output: String },
    /// Something went wrong.
    Error(String),
    /// One streamed completion ended (may be followed by more turns).
    StreamDone,
    /// The whole agent loop for one user message ended.
    TurnFinished,
    /// The models provider `index` advertises.
    Models(usize, Vec<DetectedModel>),
    /// Token usage for one finished request: the context size the provider
    /// last reported, plus the input/output split the session counters add.
    Usage {
        context: usize,
        input: usize,
        output: usize,
    },
    /// A plain transcript note from a worker (e.g. compaction progress).
    Notice(String),
}

/// Which streaming item the current reply is filling in.
#[derive(Clone, Copy, PartialEq)]
enum StreamKind {
    Reasoning,
    Assistant,
}

/// An in-TUI page reached from a slash command.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum Page {
    Providers,
    Mcp,
    Sessions,
    Skills,
}

/// Which list the cursor is in on the providers page.
#[derive(Clone, Copy, PartialEq, Debug)]
pub enum PageSection {
    Providers,
    Models,
}

/// A modal dialog reached from a page's add action.
#[derive(Clone, Copy, PartialEq)]
pub enum ModalKind {
    AddProvider,
    AddMcp,
}

/// A modal dialog: labeled fields collected without touching the chatbox.
#[derive(Clone)]
pub struct Modal {
    pub kind: ModalKind,
    /// (label, value) pairs; only the focused one is being edited.
    pub fields: Vec<(&'static str, String)>,
    pub focus: usize,
}

/// The slash commands offered by the completion menu: name, short help.
pub const COMMANDS: [(&str, &str); 11] = [
    ("settings", "show current configuration"),
    ("provider", "provider page: add, activate, pick models"),
    ("model", "set active model <id>"),
    ("mcp", "mcp servers page"),
    ("effort", "set reasoning effort <level|off>"),
    ("compact", "set auto-compaction threshold <pct>"),
    ("session", "list sessions, open one"),
    ("skills", "list skills"),
    ("clear", "clear the transcript"),
    ("new", "clear transcript and history"),
    ("help", "list commands"),
];

pub struct App {
    pub config: Config,
    pub transcript: Vec<Item>,
    pub input: String,
    /// The cursor, as a byte index into `input`.
    pub cursor: usize,
    pub busy: bool,
    pub quit: bool,
    pub tick: u64,
    /// Whether the next frame must be redrawn. The event loop skips drawing
    /// otherwise, so idle frames cost nothing and a paste redraws once.
    pub dirty: bool,
    /// The last frame's rendered transcript, reused when its fingerprint
    /// still matches so drags and pastes don't rebuild markdown.
    pub transcript_cache: TranscriptCache,
    /// Per-transcript-entry render cache, indexed like `transcript`. `None`
    /// means the entry renders as part of a neighbour (a shell result is
    /// consumed by its call) or has not been rendered yet.
    pub item_cache: Vec<Option<ItemCache>>,
    /// Transcript scroll offset (in wrapped lines) from the top.
    pub scroll: u16,
    /// Whether the view sticks to the bottom as new content arrives.
    pub auto_scroll: bool,
    /// Total wrapped lines of the transcript, refreshed on each render.
    pub total_lines: u16,
    /// Whether reasoning blocks are rendered (Ctrl+T).
    pub show_reasoning: bool,
    /// Whether tool results are rendered (Ctrl+O). Off by default: tool
    /// output stays hidden until the user enables this view mode.
    pub show_tool_results: bool,
    /// Content line → transcript index for each tool call's clickable
    /// name line, rebuilt on every render.
    pub tool_call_lines: Vec<(usize, usize)>,
    /// Whether the keys overlay is showing (`?`).
    pub help_open: bool,
    /// The mouse selection, as (line, column) pairs in transcript content
    /// space, ordered start → end.
    pub selection: Option<((usize, usize), (usize, usize))>,
    /// The transcript lines as rendered last frame (text only), built on
    /// demand from the render cache so streaming frames never pay for it.
    pub(crate) rendered_text_cache: Option<Vec<String>>,
    /// A transient notification (e.g. "copied") with its expiry.
    pub toast: Option<String>,
    pub toast_until: Option<Instant>,
    /// When the last key arrived, so the caret stays lit while typing.
    pub last_key: Instant,
    /// Which slash-command candidate the completion menu highlights.
    pub cmd_selected: usize,
    /// The open page, if any (`/provider`, `/mcp`).
    pub page: Option<Page>,
    pub page_section: PageSection,
    pub cursor_providers: usize,
    pub cursor_models: usize,
    pub cursor_mcp: usize,
    /// Which session row the cursor is on (`/session` page).
    pub cursor_sessions: usize,
    /// Which skill row the cursor is on (`/skills` page).
    pub cursor_skills: usize,
    /// The available skills, as the `/skills` page lists them.
    pub skills: Vec<crate::skills::Skill>,
    /// The active session's id (its JSON file name, without extension).
    pub session_id: String,
    /// The saved sessions, as the `/session` page lists them.
    pub sessions: Vec<SessionMeta>,
    /// Models detected for the active provider.
    pub detected_models: Vec<String>,
    /// Context windows by model id, from the last detection.
    model_contexts: BTreeMap<String, Option<usize>>,
    /// Total tokens the provider last reported for the context.
    pub context_tokens: Option<usize>,
    /// The active model's context window in tokens, when known.
    pub context_window: Option<usize>,
    /// Input tokens across the session's finished requests, persisted with
    /// the session file so a resumed conversation keeps its totals.
    pub session_input_tokens: usize,
    /// Output tokens across the session's finished requests.
    pub session_output_tokens: usize,
    pub models_loading: bool,
    /// A modal dialog open over everything (add flows).
    pub modal: Option<Modal>,
    /// Previously sent messages, newest last (Up/Down recall).
    input_history: Vec<String>,
    /// Position within `input_history` while recalling, if any.
    history_index: Option<usize>,

    /// The conversation fed to the model (system + user + assistant + tool
    /// messages), shared with the agent worker.
    history: Arc<Mutex<Vec<ToolMessage>>>,
    /// Indices of transcript items for tool calls whose arguments are still
    /// streaming (filled in by the matching `ToolCall` event).
    pending_calls: Vec<usize>,
    stream_kind: Option<StreamKind>,
    /// Cached project file list for `@` tagging (walked lazily, once).
    files: Vec<String>,
    files_loaded: bool,
    /// The last frame's layout key (size, menu rows, busy row, editor
    /// height). When it changes, every area shifts and cells the new
    /// layout never writes would keep the old frame's glyphs, so the draw
    /// resets the buffer first.
    pub(crate) last_layout: [u16; 5],
    /// Set while the UI asks the running worker to stop; the worker checks
    /// it at every safe point and ends the turn.
    pub(crate) cancel: Arc<AtomicBool>,
    /// Messages the user injected mid-run (steering); the worker drains
    /// them between tool rounds.
    pub(crate) steer: Arc<Mutex<Vec<String>>>,
    tx: Sender<UiEvent>,
}

impl App {
    pub fn new(tx: Sender<UiEvent>) -> Self {
        let config = Config::load();
        let mut app = Self {
            config,
            transcript: Vec::new(),
            input: String::new(),
            cursor: 0,
            busy: false,
            quit: false,
            tick: 0,
            dirty: true,
            transcript_cache: TranscriptCache::default(),
            item_cache: Vec::new(),
            scroll: 0,
            auto_scroll: true,
            total_lines: 0,
            show_reasoning: true,
            // Results stay hidden until the user enables the view mode.
            show_tool_results: false,
            tool_call_lines: Vec::new(),
            help_open: false,
            selection: None,
            rendered_text_cache: None,
            toast: None,
            toast_until: None,
            last_key: Instant::now(),
            cmd_selected: 0,
            page: None,
            page_section: PageSection::Providers,
            cursor_providers: 0,
            cursor_models: 0,
            cursor_mcp: 0,
            cursor_sessions: 0,
            cursor_skills: 0,
            skills: Vec::new(),
            session_id: sessions::new_session_id(),
            sessions: Vec::new(),
            detected_models: Vec::new(),
            model_contexts: BTreeMap::new(),
            context_tokens: None,
            context_window: None,
            session_input_tokens: 0,
            session_output_tokens: 0,
            models_loading: false,
            modal: None,
            input_history: Vec::new(),
            history_index: None,
            history: Arc::new(Mutex::new(Vec::new())),
            pending_calls: Vec::new(),
            stream_kind: None,
            files: Vec::new(),
            files_loaded: false,
            last_layout: [0; 5],
            cancel: Arc::new(AtomicBool::new(false)),
            steer: Arc::new(Mutex::new(Vec::new())),
            tx,
        };
        app.push_history("system", SYSTEM_PROMPT.to_string());
        app.refresh_system_prompt();
        app.push_splash();
        if app.config.active_provider.is_some() {
            app.detect_models(app.config.active_provider.unwrap());
        }
        app
    }

    /// Build the app resuming the most recent saved session (`-r`), falling
    /// back to a fresh one when none exists.
    pub fn new_resuming_last(tx: Sender<UiEvent>) -> Self {
        let mut app = Self::new(tx);
        if let Some(path) = sessions::latest_session_path() {
            app.load_session(&path);
        }
        app
    }

    /// Persist the current session to its JSON file. Best-effort: a failed
    /// write never interrupts the UI.
    pub fn save_session(&mut self) {
        let Some(dir) = sessions::sessions_dir() else {
            return;
        };
        if std::fs::create_dir_all(&dir).is_err() {
            return;
        }
        // The splash/first-message ASCII art is decorative and lives only in
        // the live transcript; it is never written to disk, so a resumed
        // session starts clean without it.
        let transcript: Vec<Item> = self
            .transcript
            .iter()
            .filter(|item| !matches!(item, Item::Art(_)))
            .cloned()
            .collect();
        let file = SessionFile {
            id: self.session_id.clone(),
            transcript,
            history: self.history.lock().map(|h| h.clone()).unwrap_or_default(),
            input_history: self.input_history.clone(),
            context_tokens: self.context_tokens,
            context_window: self.context_window,
            input_tokens: self.session_input_tokens,
            output_tokens: self.session_output_tokens,
        };
        let path = dir.join(format!("{}.json", self.session_id));
        if let Ok(text) = serde_json::to_string_pretty(&file) {
            let _ = std::fs::write(path, text);
        }
    }

    /// Replace the current conversation with a saved session's. Returns
    /// false when the file is missing or unreadable.
    fn load_session(&mut self, path: &std::path::Path) -> bool {
        let Ok(text) = std::fs::read_to_string(path) else {
            return false;
        };
        let Ok(file) = serde_json::from_str::<SessionFile>(&text) else {
            return false;
        };
        self.session_id = file.id;
        self.transcript = file.transcript;
        self.item_cache.clear();
        if let Ok(mut history) = self.history.lock() {
            *history = file.history;
        }
        self.input_history = file.input_history;
        // Restore the context readout so a resumed session shows where the
        // conversation stood when it was last saved.
        self.context_tokens = file.context_tokens;
        self.context_window = file.context_window.or(self.context_window);
        self.session_input_tokens = file.input_tokens;
        self.session_output_tokens = file.output_tokens;
        self.history_index = None;
        self.pending_calls.clear();
        self.stream_kind = None;
        self.selection = None;
        self.scroll = 0;
        self.auto_scroll = true;
        true
    }

    /// `/new`: a fresh session — new id, empty transcript and history.
    fn start_new_session(&mut self) {
        self.session_id = sessions::new_session_id();
        self.clear();
        self.input_history.clear();
        self.history_index = None;
        self.save_session();
    }

    // ---- events from workers ----

    pub fn handle_event(&mut self, event: UiEvent) {
        self.dirty = true;
        match event {
            UiEvent::Reasoning(s) => self.append_streaming(StreamKind::Reasoning, &s, |buf, s| {
                if let Item::Reasoning(b) = buf {
                    b.push_str(s);
                }
            }),
            UiEvent::Delta(s) => self.append_streaming(StreamKind::Assistant, &s, |buf, s| {
                if let Item::Assistant(b) = buf {
                    b.push_str(s);
                }
            }),
            UiEvent::ToolCallStarted(name) => {
                self.transcript.push(Item::ToolCall {
                    name,
                    arguments: String::new(),
                    collapsed: false,
                });
                self.pending_calls.push(self.transcript.len() - 1);
            }
            UiEvent::ToolCallDelta { index, arguments } => {
                // Fragments are keyed by the call's stream index; pending
                // calls hold transcript indices in start order, so the
                // arguments grow on screen exactly as the provider sends
                // them.
                if let Some(&i) = self.pending_calls.get(index)
                    && let Some(Item::ToolCall { arguments: buf, .. }) =
                        self.transcript.get_mut(i)
                {
                    buf.push_str(&arguments);
                }
            }
            UiEvent::ToolCall { arguments: event_args } => {
                // Completed calls arrive in the order they were started.
                let index = if self.pending_calls.is_empty() {
                    self.transcript.iter().rposition(|item| {
                        matches!(item, Item::ToolCall { arguments, .. } if arguments.is_empty())
                    })
                } else {
                    Some(self.pending_calls.remove(0))
                };
                if let Some(Item::ToolCall { arguments, .. }) =
                    index.and_then(|i| self.transcript.get_mut(i))
                {
                    *arguments = arguments_text(&event_args);
                }
            }
            UiEvent::ToolResult { name, output } => {
                self.transcript.push(Item::ToolResult {
                    name,
                    output,
                    expanded: false,
                });
            }
            UiEvent::Error(e) => self.transcript.push(Item::Error(e)),
            UiEvent::StreamDone => {}
            UiEvent::TurnFinished => {
                self.busy = false;
                self.stream_kind = None;
                // The user's scroll position wins: if they scrolled away to
                // read, a finished turn must not snap them to the bottom.
                self.save_session();
            }
            UiEvent::Usage { context, input, output } => {
                self.context_tokens = Some(context);
                // The counters move once per finished request — never
                // mid-stream. They ride the session file like the rest of
                // the transcript: saved at send, at turn end, and on exit.
                self.session_input_tokens += input;
                self.session_output_tokens += output;
            }
            UiEvent::Notice(s) => self.info(s),
            UiEvent::Models(index, models) => {
                // Ignore results from a provider we've since switched away
                // from.
                if self.config.active_provider == Some(index) {
                    self.model_contexts = models
                        .iter()
                        .map(|m| (m.id.clone(), m.max_model_len.map(|v| v as usize)))
                        .collect();
                    self.detected_models = models.iter().map(|m| m.id.clone()).collect();
                    self.models_loading = false;
                    self.cursor_models = 0;
                    // There is always a model selected when one exists:
                    // fall back to the first model whenever nothing is
                    // picked or the pick is not in this catalog.
                    let stale = self.config.active_model.as_deref().is_none_or(
                        |m| !self.detected_models.iter().any(|d| d == m),
                    );
                    let auto = stale
                        .then(|| self.detected_models.first().cloned())
                        .flatten();
                    if let Some(model) = &auto {
                        self.config.active_model = Some(model.clone());
                        self.save_config();
                    }
                    self.sync_context_window();
                    if self.page.is_none() {
                        let name = self
                            .config
                            .active_provider()
                            .map(|p| p.name.clone())
                            .unwrap_or_default();
                        if self.detected_models.is_empty() {
                            self.transcript.push(Item::Error(format!(
                                "provider '{name}': no models detected"
                            )));
                        }
                    }
                }
            }
        }
    }

    /// Append a streamed piece: extend the item currently being streamed, or
    /// start a new one when the piece begins a new section.
    fn append_streaming(
        &mut self,
        kind: StreamKind,
        piece: &str,
        extend: impl Fn(&mut Item, &str),
    ) {
        let continues = self.stream_kind == Some(kind)
            && self.transcript.last().is_some_and(|item| {
                matches!(
                    (kind, item),
                    (StreamKind::Reasoning, Item::Reasoning(_))
                        | (StreamKind::Assistant, Item::Assistant(_))
                )
            });
        if continues {
            if let Some(last) = self.transcript.last_mut() {
                extend(last, piece);
            }
        } else {
            self.transcript.push(match kind {
                StreamKind::Reasoning => Item::Reasoning(piece.to_string()),
                StreamKind::Assistant => Item::Assistant(piece.to_string()),
            });
            self.stream_kind = Some(kind);
        }
    }

    // ---- keys ----

    pub fn handle_key(&mut self, key: KeyEvent) {
        self.last_key = Instant::now();
        self.dirty = true;
        let ctrl = key.modifiers.contains(KeyModifiers::CONTROL);
        let alt = key.modifiers.contains(KeyModifiers::ALT);

        if ctrl && key.code == KeyCode::Char('d') {
            self.quit = true;
            return;
        }
        // Ctrl+C stops the running request (Ctrl+D exits). Esc does the
        // same while busy and clears the box when idle.
        if ctrl && key.code == KeyCode::Char('c') && self.busy {
            self.interrupt();
            return;
        }
        // The help overlay swallows keys until dismissed.
        if self.help_open {
            if matches!(key.code, KeyCode::Esc | KeyCode::Enter | KeyCode::Char('?')) {
                self.help_open = false;
            }
            return;
        }

        // The completion menus own the navigation keys while a command or
        // an `@` tag is half-typed; editing keys fall through as usual.
        if self.cmd_menu_active() {
            match key.code {
                KeyCode::Up => {
                    let n = self.cmd_candidates().len();
                    if n > 0 {
                        self.cmd_selected = (self.cmd_selected + n - 1) % n;
                    }
                }
                KeyCode::Down => {
                    let n = self.cmd_candidates().len();
                    if n > 0 {
                        self.cmd_selected = (self.cmd_selected + 1) % n;
                    }
                }
                KeyCode::Tab => {
                    self.complete_command();
                    return;
                }
                KeyCode::Enter => {
                    // A fully-typed command name runs on Enter; a partial
                    // one completes instead.
                    let selected = self
                        .cmd_candidates()
                        .get(self.cmd_selected)
                        .map(|(name, _)| *name);
                    if selected == Some(self.slash_token().as_str()) {
                        // Fall through: send() runs the command.
                    } else {
                        self.complete_command();
                        return;
                    }
                }
                _ => {}
            }
        } else if self.file_menu_active() {
            match key.code {
                KeyCode::Up => {
                    let n = self.file_candidates().len();
                    if n > 0 {
                        self.cmd_selected = (self.cmd_selected + n - 1) % n;
                    }
                }
                KeyCode::Down => {
                    let n = self.file_candidates().len();
                    if n > 0 {
                        self.cmd_selected = (self.cmd_selected + 1) % n;
                    }
                }
                KeyCode::Tab => {
                    self.complete_file();
                    return;
                }
                KeyCode::Enter => {
                    self.complete_file();
                    return;
                }
                _ => {}
            }
        }

        // A modal owns every key while open; the chatbox stays untouched.
        if self.modal.is_some() {
            match key.code {
                KeyCode::Esc => self.modal = None,
                KeyCode::Tab => {
                    if let Some(modal) = self.modal.as_mut() {
                        modal.focus = (modal.focus + 1) % modal.fields.len();
                    }
                }
                KeyCode::Up | KeyCode::Down => {
                    // Arrow keys move between fields too.
                    if let Some(modal) = self.modal.as_mut() {
                        let n = modal.fields.len() as isize;
                        let step = if key.code == KeyCode::Up { -1 } else { 1 };
                        modal.focus = (modal.focus as isize + step).rem_euclid(n) as usize;
                    }
                }
                KeyCode::Enter => self.modal_confirm(),
                KeyCode::Backspace => {
                    if let Some(modal) = self.modal.as_mut()
                        && let Some((_, value)) = modal.fields.get_mut(modal.focus)
                    {
                        value.pop();
                    }
                }
                KeyCode::Char(c) if !ctrl && !alt => {
                    if let Some(modal) = self.modal.as_mut()
                        && let Some((_, value)) = modal.fields.get_mut(modal.focus)
                    {
                        value.push(c);
                    }
                }
                _ => {}
            }
            return;
        }
        if let Some(page) = self.page {
            self.handle_page_key(key, page);
            return;
        }

        match key.code {
            KeyCode::Char('l') if ctrl => self.clear(),
            KeyCode::Char('t') if ctrl => self.show_reasoning = !self.show_reasoning,
            KeyCode::Char('o') if ctrl => {
                // Expand every collapsed truncation first; only when none
                // remain does Ctrl+O toggle the global result view.
                let truncated = |item: &Item| match item {
                    Item::ToolResult { output, expanded, .. } =>
                        output.lines().count() > crate::ui::MAX_OUTPUT_LINES && !*expanded,
                    _ => false,
                };
                if self.transcript.iter().any(&truncated) {
                    for item in &mut self.transcript {
                        if truncated(item)
                            && let Item::ToolResult { expanded, .. } = item
                        {
                            *expanded = true;
                        }
                    }
                } else {
                    self.show_tool_results = !self.show_tool_results;
                }
            }
            // F1 opens the keys menu; '?' stays a plain input character
            // (it only closes the menu while the menu is open).
            KeyCode::F(1) => self.help_open = true,
            KeyCode::Enter if alt => self.insert_char('\n'),
            KeyCode::Enter => self.send(),
            KeyCode::Esc => {
                if self.busy {
                    self.interrupt();
                } else {
                    self.input.clear();
                    self.cursor = 0;
                }
            }
            KeyCode::Up if self.input.is_empty() && !self.busy => self.recall_history(-1),
            KeyCode::Down if self.input.is_empty() && !self.busy => self.recall_history(1),
            KeyCode::Char(c) if !ctrl && !alt => self.insert_char(c),
            KeyCode::Backspace => self.delete_before_cursor(),
            KeyCode::Delete => {
                // Drop the char at the cursor; the cursor stays put.
                if self.cursor < self.input.len() {
                    self.input.remove(self.cursor);
                }
            }
            KeyCode::Left => self.move_cursor_left(),
            KeyCode::Right => self.move_cursor_right(),
            KeyCode::Home if ctrl => self.scroll = 0,
            KeyCode::End if ctrl => {
                self.scroll = u16::MAX;
                self.auto_scroll = true;
            }
            KeyCode::PageUp => {
                self.scroll = self.scroll.saturating_sub(5);
                self.auto_scroll = false;
            }
            KeyCode::PageDown => {
                // Re-sticking to the bottom is decided at render time, where
                // the viewport height (and thus the true end) is known.
                self.scroll = self.scroll.saturating_add(5);
            }
            _ => {}
        }
    }

    /// Stop the running request: the worker checks the flag at every safe
    /// point (stream reads, between tool calls) and ends the turn.
    fn interrupt(&mut self) {
        self.cancel.store(true, Ordering::Relaxed);
        self.flash("interrupting…");
        self.dirty = true;
    }

    fn insert_char(&mut self, c: char) {
        self.input.insert(self.cursor, c);
        self.cursor += c.len_utf8();
        self.cmd_selected = 0;
    }

    // ---- slash-command completion ----

    /// The token typed after the slash (menu filtering key).
    fn slash_token(&self) -> String {
        let text: String = self.input.chars().take(self.cursor).collect();
        text.strip_prefix('/')
            .map(|rest| rest.split(' ').next().unwrap_or(""))
            .unwrap_or("")
            .to_string()
    }

    /// Whether the input is mid-way through a slash command (menu shows).
    pub fn cmd_menu_active(&self) -> bool {
        if self.busy {
            return false;
        }
        let text: String = self.input.chars().take(self.cursor).collect();
        text.starts_with('/') && !text[1..].contains(' ')
    }

    /// The commands matching what has been typed after the slash.
    pub fn cmd_candidates(&self) -> Vec<(&'static str, &'static str)> {
        let text: String = self.input.chars().take(self.cursor).collect();
        let token = text
            .strip_prefix('/')
            .map(|rest| rest.split(' ').next().unwrap_or(""))
            .unwrap_or("");
        COMMANDS
            .iter()
            .copied()
            .filter(|(name, _)| name.starts_with(token))
            .collect()
    }

    /// Tab/Enter with the menu open: put the selected command in the input.
    fn complete_command(&mut self) {
        let candidates = self.cmd_candidates();
        if let Some((name, _)) = candidates.get(self.cmd_selected) {
            self.input = format!("/{name} ");
            self.cursor = self.input.len();
            self.cmd_selected = 0;
        }
    }

    // ---- @ file tagging ----

    /// The `@`-token immediately before the cursor, if one is being typed.
    /// A trailing space ends the tag (like the slash menu closing after a
    /// space), so a completed tag never keeps the menu open.
    fn file_token(&self) -> Option<String> {
        let text: String = self.input.chars().take(self.cursor).collect();
        if text.ends_with(char::is_whitespace) {
            return None;
        }
        let last = text.split_whitespace().next_back()?;
        last.starts_with('@').then(|| last.to_string())
    }

    /// Whether an `@` tag is half-typed (the file menu shows).
    pub fn file_menu_active(&self) -> bool {
        !self.busy && self.file_token().is_some()
    }

    /// Project files under the working directory, walked once and cached.
    fn project_files(&mut self) -> Vec<String> {
        if !self.files_loaded {
            self.files = walk_project(&std::env::current_dir().unwrap_or_default());
            self.files_loaded = true;
        }
        self.files.clone()
    }

    /// Candidates matching the typed `@` token: a case-insensitive substring
    /// of the relative path, capped for the menu.
    pub fn file_candidates(&mut self) -> Vec<String> {
        let Some(token) = self.file_token() else {
            return Vec::new();
        };
        let query = token[1..].to_lowercase();
        self.project_files()
            .iter()
            .filter(|p| p.to_lowercase().contains(&query))
            .take(8)
            .cloned()
            .collect()
    }

    /// Tab/Enter with the file menu open: replace the typed token with the
    /// selected path, ready for more tagging.
    fn complete_file(&mut self) {
        let Some(token) = self.file_token() else { return };
        let candidates = self.file_candidates();
        let Some(sel) = candidates.get(self.cmd_selected) else {
            return;
        };
        let start = self.cursor - token.len();
        let mut next = self.input[..start].to_string();
        next.push_str(&format!("@{sel} "));
        next.push_str(&self.input[self.cursor..]);
        self.input = next;
        self.cursor = start + 1 + sel.len() + 1; // '@' + path bytes + space
        self.cmd_selected = 0;
    }

    fn delete_before_cursor(&mut self) {
        if self.cursor > 0 {
            let prev = self.input[..self.cursor]
                .chars()
                .next_back()
                .unwrap();
            let index = self.cursor - prev.len_utf8();
            self.input.remove(index);
            self.cursor = index;
        }
    }

    fn move_cursor_left(&mut self) {
        if self.cursor > 0 {
            let prev = self.input[..self.cursor]
                .chars()
                .next_back()
                .map(|c| c.len_utf8())
                .unwrap_or(1);
            self.cursor -= prev;
        }
    }

    fn move_cursor_right(&mut self) {
        if self.cursor < self.input.len() {
            let next = self.input[self.cursor..]
                .chars()
                .next()
                .map(|c| c.len_utf8())
                .unwrap_or(1);
            self.cursor += next;
        }
    }

    /// Recall an earlier message into the (empty) input box, Pi-style:
    /// `delta` of -1 goes older, +1 goes newer.
    fn recall_history(&mut self, delta: isize) {
        if self.input_history().is_empty() {
            return;
        }
        let len = self.input_history().len() as isize;
        let index = match self.history_index {
            Some(i) => (i as isize + delta).clamp(0, len - 1),
            None if delta < 0 => len - 1,
            None => return,
        };
        if index >= len {
            // Stepped past the newest entry: back to an empty box.
            self.history_index = None;
            return;
        }
        self.history_index = Some(index as usize);
        let history = self.input_history();
        self.input = history[index as usize].clone();
        self.cursor = self.input.len();
    }

    // ---- transcript maintenance ----

    fn clear(&mut self) {
        self.transcript.clear();
        self.item_cache.clear();
        // A fresh conversation has no context behind it yet; the window
        // stays, since it describes the model, not the conversation.
        self.context_tokens = None;
        self.session_input_tokens = 0;
        self.session_output_tokens = 0;
        if let Ok(mut history) = self.history.lock() {
            history.clear();
            history.push(ToolMessage {
                role: "system".to_string(),
                content: SYSTEM_PROMPT.to_string(),
                tool_calls: None,
                tool_call_id: None,
            });
        }
        self.pending_calls.clear();
        self.stream_kind = None;
        self.push_splash();
        self.refresh_system_prompt();
    }

    /// The splash art and its hint, shown at the top of a new chat. The
    /// transcript's own gap logic separates the art from the hint, so no
    /// blank `Info` spacers are needed — they would double up into stray
    /// empty rows.
    fn push_splash(&mut self) {
        // A one-line top margin above the art. An empty Art item keeps it
        // tight: same kind as the lines below, so the gap logic does not
        // double it into a stray blank row.
        self.transcript.push(Item::Art(String::new()));
        for line in SPLASH.lines() {
            self.transcript.push(Item::Art(format!("  {line}")));
        }
        self.transcript
            .push(Item::Info("  Use /help to view commands".to_string()));
    }

    fn info(&mut self, text: String) {
        self.transcript.push(Item::Info(text));
    }

    // ---- config ----

    fn save_config(&mut self) {
        if let Err(e) = self.config.save() {
            self.transcript.push(Item::Error(format!("could not save config: {e}")));
        }
    }

    /// Reload the configuration from disk (it changes behind our back when
    /// the model edits it through the harness-settings skill).
    fn sync_config_from_disk(&mut self) {
        self.config = Config::load();
    }

    /// Rebuild the system message so the skills listing stays current.
    fn refresh_system_prompt(&mut self) {
        let skills = crate::skills::scan_skills();
        let mut prompt = SYSTEM_PROMPT.to_string();
        if !skills.is_empty() {
            prompt.push_str(
                "\n\n## Skills\nThe following skills are available. When a task matches a \
                 skill, `read` its SKILL.md (path given) and follow its instructions.",
            );
            for skill in &skills {
                prompt.push_str(&format!(
                    "\n- {}: {} — {}",
                    skill.name, skill.description, skill.path.display()
                ));
            }
        }
        if let Ok(mut history) = self.history.lock()
            && let Some(system) = history.first_mut().filter(|m| m.role == "system")
        {
            system.content = prompt;
        }
    }

    /// Ask a worker for the models one provider advertises.
    fn detect_models(&mut self, index: usize) {
        let Some(provider) = self.config.providers.get(index) else {
            return;
        };
        let (base_url, api_key) = (provider.base_url.clone(), provider.api_key.clone());
        let tx = self.tx.clone();
        std::thread::spawn(move || {
            let models =
                openai_compatible_rs::list_models(&base_url, api_key.as_deref().unwrap_or(""))
                    .unwrap_or_default();
            let _ = tx.send(UiEvent::Models(index, models));
        });
    }

    // ---- sending ----

    fn send(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return;
        }

        // While a run is in flight the message steers it: it joins the
        // conversation at the worker's next safe point instead of spawning
        // a second worker.
        if self.busy {
            self.steer.lock().unwrap().push(text.clone());
            self.transcript.push(Item::User(text));
            self.input.clear();
            self.cursor = 0;
            self.dirty = true;
            return;
        }

        // `!cmd` runs a shell command and feeds its output to the model;
        // `!!cmd` runs it without sending anything (Pi-style shortcuts).
        if let Some(rest) = text.strip_prefix('!') {
            let send_to_model = !rest.starts_with('!');
            let command = rest.trim_start_matches('!').trim().to_string();
            if command.is_empty() {
                return;
            }
            self.input.clear();
            self.cursor = 0;
            self.run_inline_shell(&command, send_to_model);
            return;
        }

        // `/command` — configuration and maintenance commands.
        if let Some(command) = text.strip_prefix('/') {
            self.input.clear();
            self.cursor = 0;
            self.handle_slash_command(command);
            return;
        }

        // The config file is the source of truth: pick up changes made
        // elsewhere (including by the model itself, via the
        // harness-settings skill).
        self.sync_config_from_disk();
        self.refresh_system_prompt();

        let Some(provider) = self.config.active_provider().cloned() else {
            self.info("no provider — configure with /provider add <name> <base-url>".to_string());
            return;
        };
        let Some(model) = self.config.active_model.clone() else {
            self.info("no model — pick one with /model <id> (see /models)".to_string());
            return;
        };

        // The first message retires the whole splash: the leading block of
        // blank/info/art lines is dropped and the conversation's own art
        // takes its place.
        let first_message = !self
            .transcript
            .iter()
            .any(|item| matches!(item, Item::User(_)));
        if first_message {
            let end = self
                .transcript
                .iter()
                .position(|item| !matches!(item, Item::Info(_) | Item::Art(_)))
                .unwrap_or(self.transcript.len());
            self.transcript.drain(..end);
            for line in FIRST_MESSAGE_ART.lines() {
                self.transcript.push(Item::Art(format!("  {line}")));
            }
        }
        self.transcript.push(Item::User(text.clone()));
        // The model sees the tagged files' contents; the transcript keeps
        // the raw `@path` text.
        self.push_history("user", expand_tags(&text));
        self.push_input_history(text);
        self.input.clear();
        self.cursor = 0;
        self.busy = true;
        self.stream_kind = None;
        self.auto_scroll = true;
        self.scroll = u16::MAX;
        // The user message is on disk before the worker even starts.
        self.save_session();

        let cfg = AgentConfig {
            base_url: provider.base_url,
            api_key: provider.api_key,
            model,
            reasoning_effort: self.config.reasoning_effort.clone(),
            tools_path: Config::tools_path(),
            mcp_servers: self.config.mcp_servers.clone(),
            context_window: self.context_window,
            compact_threshold: self.config.compaction_threshold.unwrap_or(85),
        };
        let history = self.history.clone();
        let tx = self.tx.clone();
        let cancel = self.cancel.clone();
        let steer = self.steer.clone();
        // A fresh run starts with no pending interrupt.
        cancel.store(false, Ordering::Relaxed);
        std::thread::spawn(move || start_turn(cfg, history, tx, cancel, steer));
    }

    fn push_history(&mut self, role: &str, content: String) {
        if let Ok(mut history) = self.history.lock() {
            history.push(ToolMessage {
                role: role.to_string(),
                content,
                tool_calls: None,
                tool_call_id: None,
            });
        }
    }

    fn push_input_history(&mut self, text: String) {
        self.input_history.push(text);
        self.history_index = None;
    }

    fn input_history(&self) -> &Vec<String> {
        &self.input_history
    }

    /// Run `!cmd` / `!!cmd`: show the command and its output; when allowed,
    /// also hand the output to the model as a user message.
    fn run_inline_shell(&mut self, command: &str, send_to_model: bool) {
        self.transcript.push(Item::Info(format!("$ {command}")));
        let output = crate::lua_tools::run_shell(command);
        self.transcript.push(Item::ToolResult {
            name: "shell".to_string(),
            output: output.clone(),
            expanded: false,
        });
        if send_to_model {
            self.push_history(
                "user",
                format!("Output of `{command}` (run locally, not by you):\n{output}"),
            );
        }
    }

    /// Drain pending worker events (call once per frame).
    pub fn drain_events(&mut self, rx: &Receiver<UiEvent>) {
        while let Ok(event) = rx.try_recv() {
            self.handle_event(event);
        }
    }

    // ---- mouse selection ----

    /// Handle a mouse event: the wheel scrolls the transcript; a drag
    /// inside it builds a selection; releasing copies it and flashes a
    /// toast, like Pi.
    pub fn handle_mouse(&mut self, event: MouseEvent, transcript: ratatui::layout::Rect) {
        self.dirty = true;
        // The wheel only scrolls when it is over the transcript.
        if matches!(
            event.kind,
            MouseEventKind::ScrollUp | MouseEventKind::ScrollDown
        ) {
            if event.row < transcript.y || event.row >= transcript.y + transcript.height {
                return;
            }
            match event.kind {
                MouseEventKind::ScrollUp => {
                    self.scroll = self.scroll.saturating_sub(3);
                    self.auto_scroll = false;
                }
                MouseEventKind::ScrollDown => {
                    // Re-sticking is decided at render time (see render).
                    self.scroll = self.scroll.saturating_add(3);
                }
                _ => {}
            }
            return;
        }
        match event.kind {
            MouseEventKind::Down(MouseButton::Left) => {
                let cell = self.transcript_cell(transcript, event);
                // Clicking a collapsible call's name line toggles it,
                // instead of starting a text selection.
                if let Some(&(_, item_idx)) = self
                    .tool_call_lines
                    .iter()
                    .find(|(line, _)| *line == cell.0)
                {
                    if let Some(Item::ToolCall { collapsed, .. }) =
                        self.transcript.get_mut(item_idx)
                    {
                        *collapsed = !*collapsed;
                    }
                    self.selection = None;
                    return;
                }
                self.selection = Some((cell, cell));
            }
            MouseEventKind::Drag(MouseButton::Left) => {
                let cell = self.transcript_cell(transcript, event);
                if let Some((_, end)) = self.selection.as_mut() {
                    *end = cell;
                }
            }
            MouseEventKind::Up(MouseButton::Left) => self.copy_selection(),
            _ => {}
        }
    }

    /// Map a mouse position to a transcript (line, column) in content space.
    fn transcript_cell(
        &self,
        transcript: ratatui::layout::Rect,
        event: MouseEvent,
    ) -> (usize, usize) {
        let line = event
            .row
            .saturating_sub(transcript.y)
            .saturating_add(self.scroll) as usize;
        let line = line.min(self.total_lines as usize);
        (line, event.column as usize)
    }

    /// The transcript as plain text lines, built on demand from the per-entry
    /// render cache. Streaming frames never pay for this; selection copy and
    /// tests call it instead of a maintained field.
    pub fn rendered_text(&mut self) -> &[String] {
        if self.rendered_text_cache.is_none() {
            let mut out: Vec<String> = Vec::new();
            if self.transcript.is_empty() {
                out.push("message?  (!cmd runs a shell command)".to_string());
            } else {
                let offsets = self.transcript_cache.offsets.clone();
                for i in 0..offsets.len().saturating_sub(1) {
                    let count = offsets[i + 1].saturating_sub(offsets[i]);
                    let entry = self.item_cache.get(i).and_then(|e| e.as_ref());
                    // Positional order, like the draw gather: cached lines
                    // where present, blank where the range overhangs the
                    // cache (gap rows added after the cache slice).
                    for local in 0..count {
                        match entry.and_then(|e| e.lines.get(local)) {
                            Some(line) => out.push(
                                line.spans
                                    .iter()
                                    .map(|s| s.content.as_ref())
                                    .collect(),
                            ),
                            None => out.push(String::new()),
                        }
                    }
                }
                // The tail segment (hidden-thinking notice, trailing padding).
                for line in self.transcript_cache.tail.iter() {
                    out.push(line.spans.iter().map(|s| s.content.as_ref()).collect());
                }
            }
            self.rendered_text_cache = Some(out);
        }
        self.rendered_text_cache.as_ref().unwrap()
    }

    /// Copy the current selection and flash the toast.
    fn copy_selection(&mut self) {
        let Some(selection) = self.selection else {
            return;
        };
        // Releasing the mouse always ends the selection, so a plain click
        // never leaves a whole line stuck highlighted.
        self.selection = None;
        let text = selection_text(self.rendered_text(), selection);
        if text.trim().is_empty() {
            return;
        }
        if crate::clipboard::copy(&text) {
            self.flash("copied");
        } else {
            self.flash("clipboard unavailable");
        }
    }

    /// Show a toast for two seconds.
    fn flash(&mut self, message: &str) {
        self.toast = Some(message.to_string());
        self.toast_until = Some(Instant::now() + std::time::Duration::from_secs(2));
    }

    // ---- slash commands ----

    fn handle_slash_command(&mut self, body: &str) {
        let mut parts = body.split_whitespace();
        let cmd = parts.next().unwrap_or("");
        let args: Vec<String> = parts.map(String::from).collect();
        match cmd {
            "help" => self.info(
                "/settings · /provider · /model · /mcp · /effort · /compact · /session · /skills"
                    .to_string(),
            ),
            "settings" => self.cmd_settings(),
            "provider" => {
                self.page = Some(Page::Providers);
                self.page_section = PageSection::Providers;
                if let Some(index) = self.config.active_provider {
                    self.detected_models.clear();
                    self.models_loading = true;
                    self.detect_models(index);
                }
            }
            "model" => self.cmd_model(&args),
            "mcp" => {
                self.page = Some(Page::Mcp);
            }
            "effort" => self.cmd_effort(&args),
            "compact" => self.cmd_compact(&args),
            "session" => {
                self.sessions = sessions::list_sessions();
                self.cursor_sessions = 0;
                self.page = Some(Page::Sessions);
            }
            "clear" => {
                self.clear();
                self.save_session();
            }
            "new" => self.start_new_session(),
            "skills" => {
                self.skills = crate::skills::scan_skills();
                self.cursor_skills = 0;
                self.page = Some(Page::Skills);
            }
            other => self.info(format!("unknown command /{other} — try /help")),
        }
    }

    fn cmd_settings(&mut self) {
        self.info(format!(
            "provider: {}  ·  model: {}  ·  effort: {}",
            self.config
                .active_provider()
                .map(|p| p.name.clone())
                .unwrap_or_else(|| "(none)".to_string()),
            self.config
                .active_model
                .clone()
                .unwrap_or_else(|| "(none)".to_string()),
            self.config
                .reasoning_effort
                .clone()
                .unwrap_or_else(|| "default".to_string()),
        ));
        if let Some(provider) = self.config.active_provider() {
            self.info(format!("base_url: {}", provider.base_url));
        }
        if !self.config.mcp_servers.is_empty() {
            let servers: Vec<String> = self
                .config
                .mcp_servers
                .iter()
                .map(|s| format!("{} ({})", s.name, if s.enabled { "on" } else { "off" }))
                .collect();
            self.info(format!("mcp: {}", servers.join(", ")));
        }
        self.info(format!(
            "config: {}",
            Config::path()
                .map(|p| p.display().to_string())
                .unwrap_or_else(|| "(unknown)".to_string())
        ));
    }

    // ---- pages ----

    /// Keys while a page is open (no add-flow prompt running).
    fn handle_page_key(&mut self, key: KeyEvent, page: Page) {
        match key.code {
            KeyCode::Esc => self.page = None,
            KeyCode::Tab => {
                if page == Page::Providers {
                    self.page_section = match self.page_section {
                        PageSection::Providers => PageSection::Models,
                        PageSection::Models => PageSection::Providers,
                    };
                }
            }
            KeyCode::Up => self.move_page_cursor(-1),
            KeyCode::Down => self.move_page_cursor(1),
            KeyCode::Enter => self.page_activate(),
            KeyCode::Char('a') => match page {
                Page::Providers => self.open_modal(ModalKind::AddProvider),
                Page::Mcp => self.open_modal(ModalKind::AddMcp),
                Page::Sessions => {}
                Page::Skills => {}
            },
            KeyCode::Char('d') => match page {
                Page::Providers => self.delete_provider(),
                Page::Mcp => self.delete_mcp(),
                Page::Sessions => {}
                Page::Skills => {}
            },
            KeyCode::Char('m') if page == Page::Providers => {
                if let Some(index) = self.config.active_provider {
                    self.models_loading = true;
                    self.detect_models(index);
                }
            }
            _ => {}
        }
    }

    fn move_page_cursor(&mut self, delta: isize) {
        let len = match (self.page, self.page_section) {
            (Some(Page::Providers), PageSection::Providers) => self.config.providers.len(),
            (Some(Page::Providers), PageSection::Models) => self.detected_models.len(),
            (Some(Page::Mcp), _) => self.config.mcp_servers.len(),
            (Some(Page::Sessions), _) => self.sessions.len(),
            (Some(Page::Skills), _) => self.skills.len(),
            _ => return,
        };
        if len == 0 {
            return;
        }
        let cursor = match (self.page, self.page_section) {
            (Some(Page::Providers), PageSection::Providers) => &mut self.cursor_providers,
            (Some(Page::Providers), PageSection::Models) => &mut self.cursor_models,
            (Some(Page::Sessions), _) => &mut self.cursor_sessions,
            (Some(Page::Skills), _) => &mut self.cursor_skills,
            _ => &mut self.cursor_mcp,
        };
        let next = (*cursor as isize + delta).clamp(0, len as isize - 1);
        *cursor = next as usize;
    }

    /// Enter on the page: activate a provider, pick a model, toggle MCP.
    fn page_activate(&mut self) {
        match (self.page, self.page_section) {
            (Some(Page::Providers), PageSection::Providers) => {
                if let Some(name) = self
                    .config
                    .providers
                    .get(self.cursor_providers)
                    .map(|p| p.name.clone())
                    && let Some(index) =
                        self.config.providers.iter().position(|p| p.name == name)
                {
                    self.config.active_provider = Some(index);
                    self.save_config();
                    self.detected_models.clear();
                    self.models_loading = true;
                    self.detect_models(index);
                }
            }
            (Some(Page::Providers), PageSection::Models) => {
                if let Some(model) = self.detected_models.get(self.cursor_models).cloned() {
                    self.config.active_model = Some(model);
                    self.save_config();
                    self.sync_context_window();
                }
            }
            (Some(Page::Mcp), _) => {
                if let Some(server) = self.config.mcp_servers.get_mut(self.cursor_mcp) {
                    server.enabled = !server.enabled;
                    self.save_config();
                }
            }
            (Some(Page::Sessions), _) => {
                if self.busy {
                    return;
                }
                if let Some(meta) = self.sessions.get(self.cursor_sessions).cloned() {
                    if self.load_session(&meta.path) {
                        self.page = None;
                        self.info(format!("opened session {}", meta.id));
                    } else {
                        self.info(format!("could not open session {}", meta.id));
                    }
                }
            }
            _ => {}
        }
    }

    fn open_modal(&mut self, kind: ModalKind) {
        let fields: Vec<(&'static str, String)> = match kind {
            ModalKind::AddProvider => vec![
                ("name", String::new()),
                ("base url", String::new()),
                ("api key", String::new()),
            ],
            ModalKind::AddMcp => vec![
                ("name", String::new()),
                ("cmd/url", String::new()),
                ("args", String::new()),
            ],
        };
        self.modal = Some(Modal {
            kind,
            fields,
            focus: 0,
        });
    }

    /// Enter in the modal: create whatever the fields describe.
    fn modal_confirm(&mut self) {
        let Some(modal) = self.modal.clone() else {
            return;
        };
        let value = |i: usize| {
            modal
                .fields
                .get(i)
                .map(|(_, v)| v.trim().to_string())
                .unwrap_or_default()
        };
        match modal.kind {
            ModalKind::AddProvider => {
                let (name, url, key) = (value(0), value(1), value(2));
                if name.is_empty() || url.is_empty() {
                    return; // incomplete: the modal stays open
                }
                self.config.providers.push(Provider {
                    name: name.clone(),
                    base_url: url,
                    api_key: (!key.is_empty()).then_some(key),
                });
                self.config.active_provider = Some(self.config.providers.len() - 1);
                self.cursor_providers = self.config.providers.len() - 1;
                self.save_config();
                self.modal = None;
                self.detected_models.clear();
                self.models_loading = true;
                self.detect_models(self.config.providers.len() - 1);
            }
            ModalKind::AddMcp => {
                let (name, target, args) = (value(0), value(1), value(2));
                if name.is_empty() || target.is_empty() {
                    return;
                }
                // A value that looks like a URL is an HTTP endpoint; anything
                // else is a stdio command. The args field only applies to the
                // stdio kind and is ignored for URLs.
                let lower = target.to_ascii_lowercase();
                let (command, url) = if lower.starts_with("http://") || lower.starts_with("https://")
                {
                    (None, Some(target))
                } else {
                    (Some(target), None)
                };
                self.config.mcp_servers.push(McpServerConfig {
                    name: name.clone(),
                    command,
                    args: if url.is_some() {
                        Vec::new()
                    } else {
                        args.split_whitespace().map(String::from).collect()
                    },
                    env: BTreeMap::new(),
                    url,
                    headers: BTreeMap::new(),
                    enabled: true,
                });
                self.cursor_mcp = self.config.mcp_servers.len() - 1;
                self.save_config();
                self.modal = None;
            }
        }
    }

    fn delete_provider(&mut self) {
        let index = self.cursor_providers;
        if index < self.config.providers.len() {
            self.config.providers.remove(index);
            if self.config.providers.is_empty() {
                self.config.active_provider = None;
                self.config.active_model = None;
                self.detected_models.clear();
            } else {
                let active = self
                    .config
                    .active_provider
                    .filter(|i| *i < self.config.providers.len())
                    .unwrap_or(0);
                self.config.active_provider = Some(active);
                self.detected_models.clear();
                self.models_loading = true;
                self.detect_models(active);
            }
            self.cursor_providers =
                self.cursor_providers.min(self.config.providers.len().saturating_sub(1));
            self.save_config();
        }
    }

    fn delete_mcp(&mut self) {
        if self.cursor_mcp < self.config.mcp_servers.len() {
            self.config.mcp_servers.remove(self.cursor_mcp);
            self.cursor_mcp = self.cursor_mcp.min(self.config.mcp_servers.len().saturating_sub(1));
            self.save_config();
        }
    }

    fn cmd_model(&mut self, args: &[String]) {
        match args.first() {
            Some(id) => {
                self.config.active_model = Some(id.clone());
                self.save_config();
                self.sync_context_window();
                self.info(format!("model: {id}"));
            }
            None => self.info("usage: /model <id>  (see /provider)".to_string()),
        }
    }

    /// Point the context-window readout at the active model's known window,
    /// when the last detection reported one for it.
    fn sync_context_window(&mut self) {
        if let Some(window) = self
            .config
            .active_model
            .as_ref()
            .and_then(|m| self.model_contexts.get(m))
            .copied()
            .flatten()
        {
            self.context_window = Some(window);
        }
    }

    fn cmd_effort(&mut self, args: &[String]) {
        match args.first() {
            Some(level) => {
                self.config.reasoning_effort =
                    (!level.is_empty() && level != "off").then(|| level.clone());
                self.save_config();
                self.info(format!(
                    "effort: {}",
                    self.config
                        .reasoning_effort
                        .clone()
                        .unwrap_or_else(|| "default".to_string())
                ));
            }
            None => self.info("usage: /effort <low|medium|high|off>".to_string()),
        }
    }

    /// `/compact [pct]`: show or set the context-usage percent at which the
    /// history is auto-summarized (default 85).
    fn cmd_compact(&mut self, args: &[String]) {
        match args.first() {
            Some(level) => match parse_threshold(level) {
                Some(pct) => {
                    self.config.compaction_threshold = Some(pct);
                    self.save_config();
                    self.info(format!("compaction threshold: {pct}%"));
                }
                None => self.info(
                    "usage: /compact <1-100>  (context percent at which history is summarized)"
                        .to_string(),
                ),
            },
            None => {
                let current = self.config.compaction_threshold.unwrap_or(85);
                let suffix = if self.config.compaction_threshold.is_none() {
                    " (default)"
                } else {
                    ""
                };
                self.info(format!("compaction threshold: {current}%{suffix}"));
            }
        }
    }
}

/// Render tool-call arguments compactly for the transcript. A single-key
/// shape like `{"path": "..."}` or `{"command": "..."}` reads better as the
/// bare value — the tool name already says what it is — so the key label is
/// dropped for every single-key call.
fn arguments_text(arguments: &str) -> String {
    let arguments = arguments.trim();
    if arguments.is_empty() {
        return String::new();
    }
    match serde_json::from_str::<serde_json::Value>(arguments) {
        Ok(serde_json::Value::Object(map)) if map.len() == 1 => {
            let (_, value) = map.iter().next().unwrap();
            match value {
                serde_json::Value::String(s) => s.clone(),
                other => other.to_string(),
            }
        }
        // Multi-key calls render one `key: value` per line, aligned under
        // the tool name, instead of a raw JSON blob.
        Ok(serde_json::Value::Object(map)) => map
            .iter()
            .map(|(k, v)| match v {
                serde_json::Value::String(s) => format!("{k}: {s}"),
                other => format!("{k}: {other}"),
            })
            .collect::<Vec<_>>()
            .join("\n"),
        Ok(value) => value.to_string(),
        Err(_) => arguments.to_string(),
    }
}

const SYSTEM_PROMPT: &str = "You are a helpful assistant running inside a \
terminal harness. You may call tools: `read`, `write`, `edit`, `ls`, and \
`find` work on files; `shell` runs a shell command (use `rg`/`grep` through \
it to search file contents); `codemode` executes a \
LuaJIT script (its printed output and return value come back to you); and any \
custom tools defined in tools.lua are also available. Use tools when they \
help; answer directly when they don't. Be concise.";

/// Parse a `/compact <pct>` argument: 1–100 inclusive.
fn parse_threshold(arg: &str) -> Option<u32> {
    arg.parse::<u32>().ok().filter(|p| (1..=100).contains(p))
}

/// The splash shown at the top of a new chat.
const SPLASH: &str = "\
███████ ██████  ███████ ██████       █████  ██
██      ██   ██ ██      ██   ██     ██   ██ ██
█████   ██████  █████   ██   ██     ███████ ██
██      ██   ██ ██      ██   ██     ██   ██ ██
██      ██   ██ ███████ ██████      ██   ██ ██";

/// The art shown when the first message of a conversation is sent.
const FIRST_MESSAGE_ART: &str = "\
▗▄▄▄▖▗▄▄▖ ▗▄▄▄▖▗▄▄▄      ▗▄▖ ▗▄▄▄▖
▐▌   ▐▌ ▐▌▐▌   ▐▌  █    ▐▌ ▐▌  █
▐▛▀▀▘▐▛▀▚▖▐▛▀▀▘▐▌  █    ▐▛▀▜▌  █
▐▌   ▐▌ ▐▌▐▙▄▄▖▐▙▄▄▀    ▐▌ ▐▌▗▄█▄▖";

/// The text a (line, column) selection covers: whole lines between the
/// endpoints, the selected column slices of the first and last lines.
fn selection_text(
    lines: &[String],
    ((a_line, a_col), (b_line, b_col)): ((usize, usize), (usize, usize)),
) -> String {
    let (a_line, b_line) = (a_line.min(b_line), a_line.max(b_line));
    let mut out = Vec::new();
    for line in a_line..=b_line {
        let Some(text) = lines.get(line) else { continue };
        let chars: Vec<char> = text.chars().collect();
        let slice = if a_line == b_line {
            let start = a_col.min(chars.len());
            let end = b_col.max(start).min(chars.len());
            chars[start..end].iter().collect::<String>()
        } else if line == a_line {
            chars[a_col.min(chars.len())..].iter().collect::<String>()
        } else if line == b_line {
            chars[..b_col.min(chars.len())].iter().collect::<String>()
        } else {
            text.clone()
        };
        out.push(slice);
    }
    out.join("\n")
}

/// Walk `root`, collecting relative paths; directories carry a trailing
/// '/'. Hidden entries and common build directories are skipped so the
/// list stays useful on real projects. Capped so a huge tree can't hang
/// the input.
pub fn walk_project(root: &std::path::Path) -> Vec<String> {
    const SKIP: [&str; 4] = [".git", "target", "node_modules", ".cache"];
    const CAP: usize = 5000;
    let mut out = Vec::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        let mut entries: Vec<_> = entries.flatten().collect();
        entries.sort_by_key(|e| e.file_name());
        for entry in entries {
            if out.len() >= CAP {
                return out;
            }
            let name = entry.file_name().to_string_lossy().to_string();
            if name.starts_with('.') || SKIP.contains(&name.as_str()) {
                continue;
            }
            let path = entry.path();
            let rel = path
                .strip_prefix(root)
                .map(|p| p.to_string_lossy().to_string())
                .unwrap_or(name);
            if path.is_dir() {
                out.push(format!("{rel}/"));
                stack.push(path);
            } else {
                out.push(rel);
            }
        }
    }
    out.sort();
    out
}

/// Replace `@path` tokens with the file's contents (or a folder listing)
/// for the model; oversized files are capped. Unknown paths stay literal.
fn expand_tags(text: &str) -> String {
    const MAX_FILE_CHARS: usize = 100_000;
    const MAX_LISTING: usize = 200;
    let mut out = String::new();
    for token in text.split_whitespace() {
        let Some(rel) = token.strip_prefix('@') else {
            out.push_str(token);
            out.push(' ');
            continue;
        };
        let path = std::path::Path::new(rel);
        if path.is_file() {
            let content = std::fs::read_to_string(path).unwrap_or_default();
            let content: String = content.chars().take(MAX_FILE_CHARS).collect();
            out.push_str(&format!("@{rel}:\n{content}\n"));
        } else if path.is_dir() {
            let listing = walk_project(path);
            let listing: Vec<&str> = listing.iter().take(MAX_LISTING).map(|s| s.as_str()).collect();
            out.push_str(&format!("@{rel}/:\n{}\n", listing.join("\n")));
        } else {
            // Not on disk: leave the token for the model to read as-is.
            out.push_str(token);
            out.push(' ');
            continue;
        }
        out.push(' ');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn usage_event_updates_the_context_readout() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.handle_event(UiEvent::Usage {
            context: 55_000,
            input: 50_000,
            output: 5_000,
        });
        assert_eq!(app.context_tokens, Some(55_000));
        // The window comes from detection; nothing reported yet.
        assert_eq!(app.context_window, None);
        // The session counters accumulate one request's split per event.
        assert_eq!(app.session_input_tokens, 50_000);
        assert_eq!(app.session_output_tokens, 5_000);
        app.handle_event(UiEvent::Usage {
            context: 60_000,
            input: 55_000,
            output: 5_000,
        });
        assert_eq!(app.context_tokens, Some(60_000));
        assert_eq!(app.session_input_tokens, 105_000);
        assert_eq!(app.session_output_tokens, 10_000);
    }

    #[test]
    fn compact_threshold_parsing() {
        assert_eq!(parse_threshold("90"), Some(90));
        assert_eq!(parse_threshold("100"), Some(100));
        assert_eq!(parse_threshold("0"), None);
        assert_eq!(parse_threshold("101"), None);
        assert_eq!(parse_threshold("abc"), None);
    }

    #[test]
    fn notice_events_land_in_the_transcript() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.handle_event(UiEvent::Notice("history compacted".to_string()));
        assert!(app.transcript.iter().any(
            |item| matches!(item, Item::Info(text) if text == "history compacted")
        ));
    }

    #[test]
    fn space_inserts_and_advances_the_cursor() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.handle_key(KeyEvent::new(KeyCode::Char('a'), KeyModifiers::NONE));
        app.handle_key(KeyEvent::new(KeyCode::Char(' '), KeyModifiers::NONE));
        app.handle_key(KeyEvent::new(KeyCode::Char('b'), KeyModifiers::NONE));
        assert_eq!(app.input, "a b");
        assert_eq!(app.cursor, 3);
    }

    #[test]
    fn a_plain_click_does_not_keep_a_selection() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        let area = ratatui::layout::Rect::new(0, 0, 20, 5);
        let mouse = |kind| MouseEvent {
            kind,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        };
        // A click: press then release at the same spot.
        app.handle_mouse(mouse(MouseEventKind::Down(MouseButton::Left)), area);
        assert!(app.selection.is_some(), "press should start a selection");
        app.handle_mouse(mouse(MouseEventKind::Up(MouseButton::Left)), area);
        // Releasing clears it, so a click never leaves a line stuck.
        assert!(app.selection.is_none(), "release should end the selection");
    }

    #[test]
    fn clicking_a_tool_call_name_toggles_collapse() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.transcript.push(Item::ToolCall {
            name: "run_lua".to_string(),
            arguments: "script: print(1)".to_string(),
            collapsed: false,
        });
        // Stand in for the render pass: line 0 is this call's name line.
        app.tool_call_lines = vec![(0, 0)];
        let area = ratatui::layout::Rect::new(0, 0, 20, 5);
        let mouse = |kind| MouseEvent {
            kind,
            column: 0,
            row: 0,
            modifiers: KeyModifiers::NONE,
        };
        app.handle_mouse(mouse(MouseEventKind::Down(MouseButton::Left)), area);
        assert!(matches!(
            &app.transcript[0],
            Item::ToolCall { collapsed: true, .. }
        ));
        // Toggling does not also start a selection.
        assert!(app.selection.is_none());
        app.handle_mouse(mouse(MouseEventKind::Down(MouseButton::Left)), area);
        assert!(matches!(
            &app.transcript[0],
            Item::ToolCall { collapsed: false, .. }
        ));
    }

    #[test]
    fn new_chat_starts_with_the_splash() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let app = App::new(tx);
        // The art leads the transcript behind a one-line top margin, then
        // the hint follows.
        assert!(matches!(
            app.transcript.first(),
            Some(Item::Art(text)) if text.is_empty()
        ));
        assert!(matches!(
            app.transcript.get(1),
            Some(Item::Art(text)) if *text == format!("  {}", SPLASH.lines().next().unwrap())
        ));
        assert!(app.transcript.iter().any(
            |item| matches!(item, Item::Info(text) if text == "  Use /help to view commands")
        ));
    }

    #[test]
    fn slash_completion_filters_commands() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.input = "/mo".to_string();
        app.cursor = app.input.len();
        let names: Vec<&str> = app.cmd_candidates().iter().map(|(n, _)| *n).collect();
        assert_eq!(names, vec!["model"]);
        assert!(app.cmd_menu_active());
        // Once a space is typed, the menu closes and the token is an arg.
        app.input = "/settings ".to_string();
        app.cursor = app.input.len();
        assert!(!app.cmd_menu_active());
    }

    #[test]
    fn tab_completes_command_keeping_the_slash() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.input = "/mo".to_string();
        app.cursor = app.input.len();
        app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.input, "/model ");
        // The menu closes once the space is typed.
        assert!(!app.cmd_menu_active());
    }

    #[test]
    fn enter_runs_a_typed_command_but_completes_a_partial_one() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let enter = KeyEvent::new(KeyCode::Enter, KeyModifiers::NONE);

        // A complete command name runs on Enter.
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.input = "/provider".to_string();
        app.cursor = app.input.len();
        app.handle_key(enter);
        assert_eq!(app.page, Some(Page::Providers));
        assert!(app.input.is_empty());

        // A partial one completes instead of running.
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.input = "/prov".to_string();
        app.cursor = app.input.len();
        app.handle_key(enter);
        assert_eq!(app.input, "/provider ");
        assert_eq!(app.page, None);
    }

    #[test]
    fn selection_text_slices_endpoints() {
        let lines = vec![
            "hello world".to_string(),
            "second line".to_string(),
            "third".to_string(),
        ];
        // Whole middle lines, sliced endpoints.
        assert_eq!(
            selection_text(&lines, ((0, 6), (2, 2))),
            "world\nsecond line\nth"
        );
        // Single line.
        assert_eq!(selection_text(&lines, ((1, 0), (1, 6))), "second");
    }

    #[test]
    fn ctrl_d_exits_and_ctrl_c_interrupts_a_busy_run() {
        use crossterm::event::{KeyCode, KeyEvent, KeyModifiers};
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        // Ctrl+D quits whenever.
        app.handle_key(KeyEvent::new(KeyCode::Char('d'), KeyModifiers::CONTROL));
        assert!(app.quit);
        // Ctrl+C while busy interrupts instead of quitting.
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.busy = true;
        app.handle_key(KeyEvent::new(KeyCode::Char('c'), KeyModifiers::CONTROL));
        assert!(!app.quit);
        assert!(app.cancel.load(Ordering::Relaxed));
        // Esc while idle clears the input; while busy it interrupts.
        app.busy = false;
        app.input = "x".to_string();
        app.cursor = 1;
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(app.input.is_empty());
        app.busy = true;
        app.cancel.store(false, Ordering::Relaxed);
        app.handle_key(KeyEvent::new(KeyCode::Esc, KeyModifiers::NONE));
        assert!(app.cancel.load(Ordering::Relaxed));
    }

    #[test]
    fn enter_while_busy_steers_instead_of_spawning() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.busy = true;
        app.input = "look at the tests".to_string();
        app.cursor = app.input.len();
        app.send();
        assert_eq!(
            app.steer.lock().unwrap().as_slice(),
            ["look at the tests"]
        );
        assert!(app
            .transcript
            .iter()
            .any(|item| matches!(item, Item::User(t) if t == "look at the tests")));
        assert!(app.input.is_empty());
        // Steering does not end the run or spawn a second worker.
        assert!(app.busy);
    }

    #[test]
    fn tool_call_arguments_stream_into_the_item() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        app.handle_event(UiEvent::ToolCallStarted("grep".to_string()));
        app.handle_event(UiEvent::ToolCallDelta {
            index: 0,
            arguments: "{\"pat".to_string(),
        });
        app.handle_event(UiEvent::ToolCallDelta {
            index: 0,
            arguments: "tern\":\"x\"}".to_string(),
        });
        // Fragments accumulate on the item as they arrive.
        assert!(matches!(
            &app.transcript[0],
            Item::ToolCall { arguments, .. } if arguments == "{\"pattern\":\"x\"}"
        ));
        // The completion event overwrites with the canonical form (a
        // single-key call shows the bare value).
        app.handle_event(UiEvent::ToolCall {
            arguments: "{\"pattern\":\"x\"}".to_string(),
        });
        assert!(matches!(
            &app.transcript[0],
            Item::ToolCall { arguments, .. } if arguments == "x"
        ));
    }

    #[test]
    fn walk_project_skips_hidden_and_build_dirs() {
        let dir = std::env::temp_dir().join("fred-harness-tui-walk");
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::create_dir_all(dir.join(".git")).unwrap();
        std::fs::create_dir_all(dir.join("target")).unwrap();
        std::fs::write(dir.join("src/a.rs"), "x").unwrap();
        std::fs::write(dir.join(".hidden"), "x").unwrap();
        std::fs::write(dir.join("target/b"), "x").unwrap();
        let files = walk_project(&dir);
        assert!(files.contains(&"src/a.rs".to_string()));
        assert!(files.contains(&"src/".to_string()));
        assert!(!files.iter().any(|f| f.contains(".git")));
        assert!(!files.iter().any(|f| f.contains("target")));
        assert!(!files.iter().any(|f| f.contains(".hidden")));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn at_tag_completes_a_path() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.input = "@src/app".to_string();
        app.cursor = app.input.len();
        assert!(app.file_menu_active());
        let candidates = app.file_candidates();
        assert!(
            candidates.contains(&"src/app.rs".to_string()),
            "{candidates:?}"
        );
        // Pick the file explicitly, then complete with Tab.
        app.cmd_selected = candidates
            .iter()
            .position(|c| c == "src/app.rs")
            .unwrap();
        app.handle_key(KeyEvent::new(KeyCode::Tab, KeyModifiers::NONE));
        assert_eq!(app.input, "@src/app.rs ");
        assert!(!app.file_menu_active(), "a completed tag closes the menu");
    }

    #[test]
    fn expand_tags_includes_file_contents() {
        let dir = std::env::temp_dir().join("fred-harness-tui-tags");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("note.txt"), "hello world").unwrap();
        let text = format!("@{} hi", dir.join("note.txt").display());
        let expanded = expand_tags(&text);
        assert!(expanded.contains("hello world"), "{expanded}");
        assert!(expanded.contains("note.txt"), "{expanded}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn arguments_text_drops_single_key_labels() {
        // A single-key call shows the bare value, whatever the key.
        assert_eq!(arguments_text(r#"{"path":"/tmp/x"}"#), "/tmp/x");
        assert_eq!(arguments_text(r#"{"command":"ls -la"}"#), "ls -la");
        assert_eq!(
            arguments_text(r#"{"script":"print(1)"}"#),
            "print(1)"
        );
        // Multi-key calls render one `key: value` per line instead of raw JSON.
        assert_eq!(arguments_text(r#"{"a":1,"b":2}"#), "a: 1\nb: 2");
    }

    #[test]
    fn ctrl_o_expands_truncations_before_toggling_results() {
        let (tx, _rx) = std::sync::mpsc::channel();
        let mut app = App::new(tx);
        app.transcript.clear();
        let output: String = (0..250)
            .map(|i| format!("line {i}"))
            .collect::<Vec<_>>()
            .join("\n");
        app.transcript.push(Item::ToolResult {
            name: "x".to_string(),
            output,
            expanded: false,
        });
        let key = KeyEvent::new(KeyCode::Char('o'), KeyModifiers::CONTROL);
        // First press expands the truncated result.
        app.handle_key(key);
        assert!(matches!(
            app.transcript[0],
            Item::ToolResult { expanded: true, .. }
        ));
        // A second press toggles the global view instead (off by default,
        // so it turns on).
        app.handle_key(key);
        assert!(app.show_tool_results);
    }
}
