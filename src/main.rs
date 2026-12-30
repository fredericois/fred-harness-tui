mod agent;
mod app;
#[cfg(test)]
mod bench;
mod builtins;
mod clipboard;
mod config;
mod lua_tools;
mod markdown;
mod mcp;
mod sessions;
mod skills;
mod ui;

use app::{App, UiEvent};
use crossterm::event::{
    self, DisableMouseCapture, EnableMouseCapture, Event, KeyEventKind,
};
use ratatui::{Terminal, backend::CrosstermBackend, layout::Rect};
use std::io::{self, Stdout};
use std::sync::mpsc;
use std::time::Duration;

fn main() {
    if let Err(e) = run() {
        eprintln!("{e}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    // Make sure the bundled harness-settings skill exists (first run).
    let _ = skills::seed_default_skills();

    crossterm::terminal::enable_raw_mode().map_err(|e| e.to_string())?;
    let mut stdout = io::stdout();
    crossterm::execute!(stdout, crossterm::terminal::EnterAlternateScreen)
        .map_err(|e| e.to_string())?;
    // The harness draws its own selection, so it takes the mouse.
    crossterm::execute!(stdout, EnableMouseCapture)
        .map_err(|e| e.to_string())?;
    let mut terminal = Terminal::new(CrosstermBackend::new(stdout)).map_err(|e| e.to_string())?;
    // The editor draws its own caret; the hardware cursor stays hidden.
    terminal.hide_cursor().map_err(|e| e.to_string())?;

    let (tx, rx) = mpsc::channel();
    // `-r` reopens the most recent saved session.
    let resume = std::env::args()
        .skip(1)
        .any(|arg| arg == "-r" || arg == "--resume");
    let mut app = if resume {
        App::new_resuming_last(tx)
    } else {
        App::new(tx)
    };
    let result = event_loop(&mut terminal, &mut app, &rx);
    // Persist whatever is on screen before leaving.
    app.save_session();

    crossterm::terminal::disable_raw_mode().map_err(|e| e.to_string())?;
    crossterm::execute!(
        terminal.backend_mut(),
        DisableMouseCapture,
        crossterm::terminal::LeaveAlternateScreen
    )
    .map_err(|e| e.to_string())?;
    terminal.show_cursor().map_err(|e| e.to_string())?;
    result
}

fn event_loop(
    terminal: &mut Terminal<CrosstermBackend<Stdout>>,
    app: &mut App,
    rx: &mpsc::Receiver<UiEvent>,
) -> Result<(), String> {
    let mut last_phase = u128::MAX;
    loop {
        if app.quit {
            break;
        }
        let size = terminal.size().map_err(|e| e.to_string())?;
        let menu_len = if app.cmd_menu_active() {
            app.cmd_candidates().len().min(8) as u16
        } else {
            0
        };
        let editor_h = ui::editor_height(app, size.width);
        let transcript_area =
            ui::transcript_rect(Rect::new(0, 0, size.width, size.height), app.busy, menu_len, editor_h);
        // Draw only when something changed: input, worker events, the caret
        // blink phase, or an animating spinner. Idle frames cost nothing.
        let phase = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() / ui::CARET_BLINK_MS as u128)
            .unwrap_or(0);
        let should_draw =
            app.dirty || phase != last_phase || app.busy || app.toast.is_some();
        let mut transcript_area = transcript_area;
        if should_draw {
            terminal
                .draw(|f| transcript_area = ui::render(f, app))
                .map_err(|e| e.to_string())?;
            app.dirty = false;
            last_phase = phase;
        }

        if event::poll(Duration::from_millis(100)).map_err(|e| e.to_string())? {
            // Drain every pending event before drawing once — a paste can
            // deliver hundreds of keys, and redrawing per key is what makes
            // it crawl.
            loop {
                match event::read().map_err(|e| e.to_string())? {
                    Event::Key(key) if key.kind == KeyEventKind::Press => {
                        app.handle_key(key);
                    }
                    Event::Mouse(mouse) => app.handle_mouse(mouse, transcript_area),
                    Event::Resize(_, _) => app.dirty = true,
                    _ => {}
                }
                if !event::poll(Duration::ZERO).map_err(|e| e.to_string())? {
                    break;
                }
            }
        }
        app.tick += 1;
        app.drain_events(rx);
    }
    Ok(())
}
