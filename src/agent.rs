//! The agent worker: one chat turn (or a whole tool-call loop) runs here,
//! off the UI thread, streaming its events back over a channel.

use crate::app::UiEvent;
use crate::lua_tools::{LuaRuntime, McpDispatcher, McpToolInfo};
use crate::mcp::{McpClient, McpServerConfig, qualified_name};
use openai_compatible_rs::{ReasoningControl, ToolMessage};
use std::cell::RefCell;
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc::Sender;
use std::sync::{Arc, Mutex};

/// Cap on a tool result fed back to the model, so one huge `cat` doesn't
/// blow up the context.
const MAX_RESULT_CHARS: usize = 12_000;

/// Everything the worker needs, owned so the thread is self-contained.
#[derive(Clone)]
pub struct AgentConfig {
    pub base_url: String,
    pub api_key: Option<String>,
    pub model: String,
    pub reasoning_effort: Option<String>,
    pub tools_path: Option<PathBuf>,
    pub mcp_servers: Vec<McpServerConfig>,
    /// The active model's context window in tokens, when known; compaction
    /// only runs when it is.
    pub context_window: Option<usize>,
    /// Context-usage percent (1–100) at which the history is auto-compacted.
    pub compact_threshold: u32,
}

/// Run the agentic loop for one user message: stream a completion, execute
/// any tool calls it made (in LuaJIT), feed the results back, and repeat
/// until the model answers without calling tools.
pub fn start_turn(
    cfg: AgentConfig,
    history: Arc<Mutex<Vec<ToolMessage>>>,
    tx: Sender<UiEvent>,
    cancel: Arc<AtomicBool>,
    steer: Arc<Mutex<Vec<String>>>,
) {
    let mut runtime = match LuaRuntime::new(cfg.tools_path.as_deref()) {
        Ok(rt) => rt,
        Err(e) => {
            let _ = tx.send(UiEvent::Error(format!("failed to start the Lua runtime: {e}")));
            let _ = tx.send(UiEvent::TurnFinished);
            return;
        }
    };

    // Connect the configured MCP servers once per run; their tools join the
    // built-ins and `tools.lua` ones. A server that fails to start is
    // reported but never fatal. The clients live behind an Rc so the
    // dispatcher closure — which `harness.call` inside a script uses — can
    // reach them from the same thread.
    let mcp_clients: Rc<RefCell<Vec<McpClient>>> = Rc::new(RefCell::new(Vec::new()));
    let mut mcp_tools: Vec<McpToolInfo> = Vec::new();
    for server in cfg.mcp_servers.iter().filter(|s| s.enabled) {
        match McpClient::spawn(server.clone()) {
            Ok(mut client) => {
                let server_name = client.server_name().to_string();
                match client.list_tools() {
                    Ok(tools) => {
                        for tool in tools {
                            mcp_tools.push(McpToolInfo {
                                name: qualified_name(&server_name, &tool.name),
                                description: format!("[mcp {server_name}] {}", tool.description),
                                parameters: tool.input_schema,
                            });
                        }
                        mcp_clients.borrow_mut().push(client);
                    }
                    Err(e) => {
                        let _ = tx.send(UiEvent::Error(e));
                    }
                }
            }
            Err(e) => {
                let _ = tx.send(UiEvent::Error(e));
            }
        }
    }
    let dispatcher: McpDispatcher = {
        let clients = mcp_clients.clone();
        Rc::new(move |name: String, args: serde_json::Value| -> String {
            let (server, tool) = match name.split_once("__") {
                Some(pair) => pair,
                None => return format!("'{name}' is not an mcp tool name"),
            };
            let mut clients = clients.borrow_mut();
            match clients.iter_mut().find(|c| c.server_name() == server) {
                Some(client) => client
                    .call_tool(tool, args)
                    .unwrap_or_else(|e| format!("mcp tool '{name}' failed: {e}")),
                None => format!("unknown mcp server '{server}'"),
            }
        })
    };
    runtime.attach_mcp(mcp_tools, dispatcher);

    // No turn cap: the model may call as many tools as it likes. The loop
    // ends when it answers without tools, on a stream error, or when the
    // user interrupts.
    loop {
        // An interrupt ends the run before the next request.
        if cancel.load(Ordering::Relaxed) {
            break;
        }
        // Steering messages injected mid-run join the conversation before
        // the next request, after the previous round's tool results — the
        // ordering providers require.
        let injected: Vec<String> = std::mem::take(&mut *steer.lock().unwrap());
        if !injected.is_empty() {
            let mut history = history.lock().unwrap();
            for text in injected {
                history.push(ToolMessage {
                    role: "user".to_string(),
                    content: text,
                    tool_calls: None,
                    tool_call_id: None,
                });
            }
        }
        let messages = history.lock().map(|h| h.clone()).unwrap_or_default();
        // Built-ins, `tools.lua` customs, and MCP tools in one list.
        let tools = runtime.tool_specs();
        let event_tx = tx.clone();

        // The client reports stream failures through `on_event` (and returns
        // the same error), so on `Err` we only stop — no duplicate send.
        let outcome = openai_compatible_rs::chat_completion_tools_turn(
            &cfg.base_url,
            cfg.api_key.as_deref().unwrap_or(""),
            &cfg.model,
            &messages,
            &tools,
            cfg.reasoning_effort
                .as_deref()
                .map(|e| ReasoningControl::Effort(e.to_string())),
            move |event| {
                let _ = event_tx.send(UiEvent::from(event));
            },
            &cancel,
        );

        let (content, calls, usage) = match outcome {
            Ok(turn) => turn,
            Err(_) => break,
        };

        // The provider's token report for this request: the context is now
        // this big. Prefer the provider's own total when it sends one; when
        // the server never sends a usage chunk (many self-hosted ones don't)
        // fall back to a rough character-count estimate, so the readout and
        // auto-compaction still have a number.
        let reported = usage
            .map(|u| {
                if u.total_tokens > 0 {
                    u.total_tokens
                } else {
                    u.prompt_tokens + u.completion_tokens
                }
            })
            .filter(|t| *t > 0);
        let total = reported.unwrap_or_else(|| {
            estimate_tokens(&messages) + content.chars().count() / 4 + 4
        });
        // The input/output split for the session counters: the provider's
        // own report when it breaks the usage down, else the same rough
        // character estimate the context total falls back to, per side.
        let (input, output) =
            match usage.filter(|u| u.prompt_tokens + u.completion_tokens > 0) {
                Some(u) => (u.prompt_tokens, u.completion_tokens),
                None => (
                    estimate_tokens(&messages),
                    content.chars().count() / 4 + 4,
                ),
            };
        let _ = tx.send(UiEvent::Usage { context: total, input, output });
        // Auto-compaction: once the context crosses the user's
        // threshold, replace the history with a model-written summary.
        if let Some(window) = cfg.context_window.filter(|w| *w > 0) {
            let pct = total.saturating_mul(100) / window;
            if pct >= cfg.compact_threshold as usize {
                let _ = tx.send(UiEvent::Notice(format!(
                    "context at {pct}% (threshold {}%) — compacting history…",
                    cfg.compact_threshold
                )));
                match compact_history(&cfg, &history) {
                    Ok(()) => {
                        let _ = tx.send(UiEvent::Notice("history compacted".to_string()));
                    }
                    Err(e) => {
                        let _ = tx.send(UiEvent::Error(format!("compaction failed: {e}")));
                    }
                }
            }
        }

        {
            let mut history = history.lock().unwrap();
            history.push(ToolMessage {
                role: "assistant".to_string(),
                content,
                tool_calls: (!calls.is_empty()).then(|| calls.clone()),
                tool_call_id: None,
            });
        }

        if calls.is_empty() {
            break; // The model answered without tools — the turn is done.
        }

        for call in calls {
            // An interrupt stops executing tools, but the history must stay
            // valid: every announced call needs a tool result, so the rest
            // are answered with a cancellation marker.
            if cancel.load(Ordering::Relaxed) {
                let mut history = history.lock().unwrap();
                history.push(ToolMessage {
                    role: "tool".to_string(),
                    content: "(cancelled by user)".to_string(),
                    tool_calls: None,
                    tool_call_id: Some(call.id),
                });
                continue;
            }
            // One dispatch path for everything: the runtime resolves
            // built-ins, customs, and MCP tools alike — the same route a
            // script's `harness.call` takes.
            let raw = runtime.run_tool(&call.name, &call.arguments);
            let result = truncate(&raw, MAX_RESULT_CHARS);
            let _ = tx.send(UiEvent::ToolResult {
                name: call.name.clone(),
                output: result.clone(),
            });
            let mut history = history.lock().unwrap();
            history.push(ToolMessage {
                role: "tool".to_string(),
                content: result,
                tool_calls: None,
                tool_call_id: Some(call.id),
            });
        }
    }

    let _ = tx.send(UiEvent::TurnFinished);
}

/// Keep the head and the tail of a long tool result, marking what was cut.
/// Cut points snap to character boundaries, so multi-byte UTF-8 output (a
/// real possibility in file contents) never panics the slice.
fn truncate(text: &str, max: usize) -> String {
    if text.len() <= max {
        return text.to_string();
    }
    let head = max * 2 / 3;
    let tail = max - head;
    let head = text.floor_char_boundary(head);
    let tail_start = text.ceil_char_boundary(text.len() - tail);
    format!(
        "{}\n\n[... {} characters trimmed ...]\n\n{}",
        &text[..head],
        text.len() - max,
        &text[tail_start..]
    )
}

/// What the model is asked to produce when compacting the history.
const COMPACT_PROMPT: &str = "Summarize the conversation so far so the work can continue without it. Include: the user's goals and requests, decisions made, files created or modified and their purposes, key facts, values, and paths discovered, commands run and their outcomes, and anything pending or promised. Be thorough but concise; output only the summary, no preamble.";

/// Rough token count for when the provider reports no usage: about four
/// characters per token, plus a small fixed overhead per message and per
/// tool call. Good enough for a readout and a compaction trigger.
fn estimate_tokens(messages: &[ToolMessage]) -> usize {
    let mut chars = 0usize;
    for m in messages {
        chars += m.content.chars().count() + 8;
        if let Some(calls) = &m.tool_calls {
            for c in calls {
                chars += c.name.chars().count() + c.arguments.chars().count() + 8;
            }
        }
    }
    chars / 4
}

/// Replace the conversation with a model-written summary of it, keeping the
/// system messages. Runs on the worker thread between agent turns, when the
/// context has crossed the compaction threshold.
fn compact_history(
    cfg: &AgentConfig,
    history: &Arc<Mutex<Vec<ToolMessage>>>,
) -> Result<(), String> {
    // A history this short is not worth summarizing.
    let msgs = {
        let guard = history.lock().map_err(|_| "history lock poisoned")?;
        if guard.len() < 4 {
            return Ok(());
        }
        guard.clone()
    };

    // One plain completion over the whole history, ending with the
    // summarization instruction; no tools are offered.
    let mut request = msgs;
    request.push(ToolMessage {
        role: "user".to_string(),
        content: COMPACT_PROMPT.to_string(),
        tool_calls: None,
        tool_call_id: None,
    });
    let (summary, _calls, _usage) = openai_compatible_rs::chat_completion_tools_turn(
        &cfg.base_url,
        cfg.api_key.as_deref().unwrap_or(""),
        &cfg.model,
        &request,
        &[],
        None,
        |_| {},
        &AtomicBool::new(false),
    )?;
    if summary.trim().is_empty() {
        return Err("the model returned an empty summary".to_string());
    }

    // The new history: the system messages, then the summary as one user
    // message. Dropping everything else also removes any dangling tool
    // calls, so the conversation stays well-formed.
    let mut compacted: Vec<ToolMessage> = request
        .iter()
        .filter(|m| m.role == "system")
        .cloned()
        .collect();
    compacted.push(ToolMessage {
        role: "user".to_string(),
        content: format!(
            "[The conversation was compacted to save context. \n\
             Summary of everything before this point:]\n{summary}"
        ),
        tool_calls: None,
        tool_call_id: None,
    });
    let mut guard = history.lock().map_err(|_| "history lock poisoned")?;
    *guard = compacted;
    Ok(())
}

impl From<openai_compatible_rs::StreamEvent> for UiEvent {
    fn from(event: openai_compatible_rs::StreamEvent) -> Self {
        match event {
            openai_compatible_rs::StreamEvent::Reasoning(s) => UiEvent::Reasoning(s),
            openai_compatible_rs::StreamEvent::Delta(s) => UiEvent::Delta(s),
            openai_compatible_rs::StreamEvent::ToolCallStarted(name) => UiEvent::ToolCallStarted(name),
            openai_compatible_rs::StreamEvent::ToolCallDelta { index, arguments } => {
                UiEvent::ToolCallDelta { index, arguments }
            }
            openai_compatible_rs::StreamEvent::ToolCall(call) => UiEvent::ToolCall {
                arguments: call.arguments,
            },
            openai_compatible_rs::StreamEvent::Done => UiEvent::StreamDone,
            openai_compatible_rs::StreamEvent::Error(e) => UiEvent::Error(e),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use openai_compatible_rs::ToolCall;

    #[test]
    fn estimate_tokens_counts_content_and_calls() {
        let messages = vec![
            ToolMessage {
                role: "user".to_string(),
                content: "a".repeat(40),
                tool_calls: None,
                tool_call_id: None,
            },
            ToolMessage {
                role: "assistant".to_string(),
                content: String::new(),
                tool_calls: Some(vec![ToolCall {
                    id: "1".to_string(),
                    name: "run_lua".to_string(),
                    arguments: "{}".to_string(),
                }]),
                tool_call_id: None,
            },
        ];
        // (40 + 8) + (0 + 8) + (7 + 2 + 8) = 73 chars → 73 / 4 = 18.
        assert_eq!(estimate_tokens(&messages), 18);
        // An empty history estimates to nothing.
        assert_eq!(estimate_tokens(&[]), 0);
    }

    #[test]
    fn truncate_leaves_short_text_alone() {
        assert_eq!(truncate("hello", 100), "hello");
    }

    #[test]
    fn truncate_keeps_head_and_tail_with_a_marker() {
        let text = "a".repeat(100);
        let out = truncate(&text, 30);
        // head = 20, tail = 10, trimmed = 100 - 30 = 70.
        assert!(out.contains("70 characters trimmed"), "{out}");
        assert!(out.starts_with(&"a".repeat(20)));
        assert!(out.ends_with(&"a".repeat(10)));
    }

    #[test]
    fn truncate_snaps_multibyte_cuts_to_char_boundaries() {
        // 'é' is two bytes; with max = 11 the old byte-slicing panicked
        // because head = 7 landed mid-character. It must not now.
        let text = "é".repeat(20); // 40 bytes
        let out = truncate(&text, 11);
        assert!(out.contains("characters trimmed"), "{out}");
        assert!(!out.is_empty());
    }

    #[test]
    fn truncate_handles_cjk_near_both_cuts() {
        // CJK characters are three bytes; exercise head and tail cuts.
        let text = "你".repeat(30); // 90 bytes
        let out = truncate(&text, 40);
        assert!(out.contains("characters trimmed"), "{out}");
    }
}
