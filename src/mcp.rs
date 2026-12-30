//! A minimal MCP (Model Context Protocol) client — stdio and Streamable HTTP
//! transports.
//!
//! Speaks JSON-RPC 2.0: `initialize`, `notifications/initialized`,
//! `tools/list`, and `tools/call`. That is the whole slice of the protocol a
//! harness needs; anything else (resources, prompts, sampling) is out of
//! scope.
//!
//! Two transports are supported, chosen by the server config:
//! - **stdio** (`command`): spawn the server process and talk JSON-RPC over
//!   its stdin/stdout, one message per line.
//! - **Streamable HTTP** (`url`): POST JSON-RPC to the endpoint. The server
//!   may answer with a single `application/json` body or a `text/event-stream`
//!   stream; both are handled. A session id returned by `initialize` is echoed
//!   back on later requests.
//!
//! Clients are created per agent run on the worker thread. stdio servers are
//! killed on drop; blocking reads have no timeout, so a badly behaved server
//! can stall a run (the harness kills it when the run ends).

use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

/// One MCP server the harness can talk to, as stored in `config.json`.
///
/// A server is either a stdio program (`command`) or an HTTP endpoint
/// (`url`); whichever is set decides the transport. `command` stays optional
/// so old configs keep deserializing.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct McpServerConfig {
    pub name: String,
    /// stdio: the program to spawn. Mutually exclusive with `url`.
    #[serde(default)]
    pub command: Option<String>,
    #[serde(default)]
    pub args: Vec<String>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    /// http: the Streamable HTTP endpoint URL. Mutually exclusive with
    /// `command`.
    #[serde(default)]
    pub url: Option<String>,
    /// http: extra headers sent with every request (e.g. an auth token).
    #[serde(default)]
    pub headers: BTreeMap<String, String>,
    #[serde(default = "default_true")]
    pub enabled: bool,
}

impl McpServerConfig {
    /// Whether this server talks over Streamable HTTP rather than stdio.
    pub fn is_http(&self) -> bool {
        self.url.is_some()
    }
}

fn default_true() -> bool {
    true
}

/// One tool a connected MCP server advertises.
pub struct McpTool {
    pub name: String,
    pub description: String,
    /// The server's JSON schema for the tool's arguments.
    pub input_schema: Value,
}

/// A tool name as the model sees it: `{server}__{tool}`, sanitized and
/// capped to the 64 characters providers allow.
pub fn qualified_name(server: &str, tool: &str) -> String {
    let raw = format!("{server}__{tool}");
    let sanitized: String = raw
        .chars()
        .map(|c| if c.is_ascii_alphanumeric() || c == '_' || c == '-' { c } else { '_' })
        .take(64)
        .collect();
    sanitized
}

/// The wire mechanism a connected server uses. Both speak the same
/// JSON-RPC requests; only the bytes on the wire differ.
enum Transport {
    /// A spawned child process, its stdin pipe, and a buffered stdout reader.
    Stdio {
        child: Child,
        stdin: ChildStdin,
        stdout: BufReader<ChildStdout>,
    },
    /// An HTTP endpoint plus the session id the server handed us (if any).
    Http {
        client: reqwest::blocking::Client,
        url: String,
        headers: BTreeMap<String, String>,
        session: Option<String>,
    },
}

/// A connected MCP server: its config plus the live transport.
pub struct McpClient {
    cfg: McpServerConfig,
    transport: Transport,
    next_id: i64,
}

impl McpClient {
    /// Connect to the server (spawn it, or open its HTTP endpoint) and
    /// complete the `initialize` handshake.
    pub fn spawn(cfg: McpServerConfig) -> Result<Self, String> {
        let transport = if let Some(url) = cfg.url.clone() {
            Transport::http(&cfg, url)?
        } else if let Some(command) = cfg.command.clone() {
            Transport::stdio(&cfg, command)?
        } else {
            return Err(format!(
                "mcp '{}': needs either a command (stdio) or a url (http)",
                cfg.name
            ));
        };
        let mut client = Self {
            cfg,
            transport,
            next_id: 1,
        };
        client.initialize()?;
        Ok(client)
    }

    /// The server's configured name (tool names are namespaced with it).
    pub fn server_name(&self) -> &str {
        &self.cfg.name
    }

    /// Send a request and wait for the response with the same id, skipping
    /// notifications and log lines the server emits meanwhile.
    fn request(&mut self, method: &str, params: Value) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        self.transport.request(&self.cfg.name, method, params, id)
    }

    fn initialize(&mut self) -> Result<(), String> {
        let result = self.request(
            "initialize",
            json!({
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "fred-harness-tui", "version": env!("CARGO_PKG_VERSION")}
            }),
        )?;
        // Some servers hand a session id back inside the result; remember it
        // so later requests join the same session. (The header path is handled
        // in the HTTP transport itself.)
        if let Transport::Http { session, .. } = &mut self.transport
            && let Some(id) = result.get("_session_id").and_then(Value::as_str)
        {
            *session = Some(id.to_string());
        }
        self.transport
            .notify(&self.cfg.name, "notifications/initialized")?;
        Ok(())
    }

    /// The tools this server advertises.
    pub fn list_tools(&mut self) -> Result<Vec<McpTool>, String> {
        let result = self.request("tools/list", json!({}))?;
        let mut tools = Vec::new();
        if let Some(list) = result.get("tools").and_then(Value::as_array) {
            for tool in list {
                tools.push(McpTool {
                    name: tool
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    description: tool
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .to_string(),
                    input_schema: tool
                        .get("inputSchema")
                        .cloned()
                        .unwrap_or(json!({"type": "object"})),
                });
            }
        }
        Ok(tools)
    }

    /// Call a tool; its text content comes back as the result string.
    /// A tool-level error (`isError`) is returned as text so the model can
    /// see and react to it.
    pub fn call_tool(&mut self, tool: &str, arguments: Value) -> Result<String, String> {
        let result = self.request(
            "tools/call",
            json!({"name": tool, "arguments": arguments}),
        )?;
        let mut text = String::new();
        if let Some(content) = result.get("content").and_then(Value::as_array) {
            for part in content {
                if part.get("type").and_then(Value::as_str) == Some("text")
                    && let Some(part_text) = part.get("text").and_then(Value::as_str)
                {
                    if !text.is_empty() {
                        text.push('\n');
                    }
                    text.push_str(part_text);
                }
            }
        }
        if result.get("isError").and_then(Value::as_bool) == Some(true) {
            return Ok(format!("[mcp tool error] {text}"));
        }
        if text.is_empty() {
            Ok("(no output)".to_string())
        } else {
            Ok(text)
        }
    }
}

impl Transport {
    fn stdio(cfg: &McpServerConfig, command: String) -> Result<Self, String> {
        let mut cmd = Command::new(&command);
        cmd.args(&cfg.args)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());
        for (key, value) in &cfg.env {
            cmd.env(key, value);
        }
        let mut child = cmd.spawn().map_err(|e| {
            format!("mcp '{}': failed to start '{}': {e}", cfg.name, command)
        })?;
        let stdin = child.stdin.take().ok_or("mcp: server has no stdin")?;
        let stdout = BufReader::new(child.stdout.take().ok_or("mcp: server has no stdout")?);
        Ok(Self::Stdio {
            child,
            stdin,
            stdout,
        })
    }

    fn http(cfg: &McpServerConfig, url: String) -> Result<Self, String> {
        let client = reqwest::blocking::Client::builder()
            .connect_timeout(std::time::Duration::from_secs(15))
            .timeout(std::time::Duration::from_secs(120))
            .build()
            .map_err(|e| format!("mcp '{}': http client: {e}", cfg.name))?;
        Ok(Self::Http {
            client,
            url,
            headers: cfg.headers.clone(),
            session: None,
        })
    }

    /// Send a JSON-RPC request and return the matching response's `result`.
    fn request(
        &mut self,
        name: &str,
        method: &str,
        params: Value,
        id: i64,
    ) -> Result<Value, String> {
        let message = json!({"jsonrpc": "2.0", "id": id, "method": method, "params": params});
        match self {
            Self::Stdio {
                stdin, stdout, ..
            } => {
                let line = serde_json::to_string(&message).map_err(|e| format!("mcp '{name}': {e}"))?;
                writeln!(stdin, "{line}")
                    .map_err(|e| format!("mcp '{name}': write failed: {e}"))?;
                stdin
                    .flush()
                    .map_err(|e| format!("mcp '{name}': flush failed: {e}"))?;
                loop {
                    let mut buf = String::new();
                    let read = stdout
                        .read_line(&mut buf)
                        .map_err(|e| format!("mcp '{name}': read failed: {e}"))?;
                    if read == 0 {
                        return Err(format!("mcp '{name}': server closed the connection"));
                    }
                    // Servers may write non-JSON (logs) to stdout; skip those.
                    let Ok(reply) = serde_json::from_str::<Value>(&buf) else {
                        continue;
                    };
                    if reply.get("id").and_then(Value::as_i64) != Some(id) {
                        continue; // a notification or someone else's response
                    }
                    if let Some(error) = reply.get("error") {
                        return Err(format!("mcp '{name}': {error}"));
                    }
                    return Ok(reply.get("result").cloned().unwrap_or(Value::Null));
                }
            }
            Self::Http {
                client,
                url,
                headers,
                session,
            } => {
                let response = Self::http_post(client, url, headers, session, &message)
                    .map_err(|e| format!("mcp '{name}': {e}"))?;
                let status = response.status();
                if !status.is_success() {
                    let body = response.text().unwrap_or_default();
                    return Err(format!("mcp '{name}': http {status}: {body}"));
                }
                // Capture a session id the server hands back.
                if session.is_none()
                    && let Some(id) = response
                        .headers()
                        .get("mcp-session-id")
                        .and_then(|v| v.to_str().ok())
                {
                    *session = Some(id.to_string());
                }
                let content_type = response
                    .headers()
                    .get(reqwest::header::CONTENT_TYPE)
                    .and_then(|v| v.to_str().ok())
                    .unwrap_or("")
                    .to_string();
                if content_type.contains("text/event-stream") {
                    // Read events as they arrive and stop at the first match:
                    // some servers keep the stream open after answering.
                    let mut reader = BufReader::new(response);
                    return read_sse_response(&mut reader, id)
                        .map_err(|e| format!("mcp '{name}': {e}"));
                }
                let body = response
                    .text()
                    .map_err(|e| format!("mcp '{name}': read failed: {e}"))?;
                let reply: Value = serde_json::from_str(&body)
                    .map_err(|e| format!("mcp '{name}': bad response: {e}"))?;
                if let Some(error) = reply.get("error") {
                    return Err(format!("mcp '{name}': {error}"));
                }
                Ok(reply.get("result").cloned().unwrap_or(Value::Null))
            }
        }
    }

    /// Fire a JSON-RPC notification (no response expected).
    fn notify(&mut self, name: &str, method: &str) -> Result<(), String> {
        let message = json!({"jsonrpc": "2.0", "method": method});
        match self {
            Self::Stdio { stdin, .. } => {
                let line = serde_json::to_string(&message).map_err(|e| format!("mcp '{name}': {e}"))?;
                writeln!(stdin, "{line}")
                    .map_err(|e| format!("mcp '{name}': write failed: {e}"))?;
                stdin
                    .flush()
                    .map_err(|e| format!("mcp '{name}': flush failed: {e}"))?;
                Ok(())
            }
            Self::Http {
                client,
                url,
                headers,
                session,
            } => {
                let response = Self::http_post(client, url, headers, session, &message)
                    .map_err(|e| format!("mcp '{name}': {e}"))?;
                if !response.status().is_success() {
                    let status = response.status();
                    return Err(format!("mcp '{name}': notify http {status}"));
                }
                Ok(())
            }
        }
    }

    /// Build and send an HTTP POST carrying one JSON-RPC message, with the
    /// shared headers and session id applied.
    fn http_post(
        client: &reqwest::blocking::Client,
        url: &str,
        headers: &BTreeMap<String, String>,
        session: &Option<String>,
        message: &Value,
    ) -> Result<reqwest::blocking::Response, String> {
        let mut builder = client
            .post(url)
            .header("Content-Type", "application/json")
            .header("Accept", "application/json, text/event-stream")
            .json(message);
        for (key, value) in headers {
            builder = builder.header(key, value);
        }
        if let Some(id) = session {
            builder = builder.header("Mcp-Session-Id", id);
        }
        builder.send().map_err(|e| format!("request failed: {e}"))
    }
}

/// Read an SSE stream until the JSON-RPC response with `id` arrives. Events
/// are `data: {...}` lines grouped by blank lines; we accumulate each event's
/// data and stop at the first one whose `id` matches, so a server that keeps
/// the stream open after answering does not stall us.
fn read_sse_response<R: std::io::Read>(
    reader: &mut BufReader<R>,
    id: i64,
) -> Result<Value, String> {
    let mut line = String::new();
    let mut data = String::new();
    loop {
        line.clear();
        let read = reader.read_line(&mut line).map_err(|e| format!("read failed: {e}"))?;
        let eof = read == 0;
        let trimmed = line.trim_end_matches(['\r', '\n']);

        if trimmed.is_empty() {
            // A blank line ends the current event (and EOF ends the stream).
            if let Some(result) = match_sse_event(&data, id)? {
                return Ok(result);
            }
            data.clear();
            if eof {
                return Err("no matching response in event stream".to_string());
            }
            continue;
        }

        // Accumulate `data:` fields; other SSE fields (event:, id:, retry:)
        // are ignored. A multi-line event joins its data lines with newlines.
        if let Some(value) = trimmed.strip_prefix("data:") {
            if !data.is_empty() {
                data.push('\n');
            }
            data.push_str(value.trim());
        }
        if eof {
            // The stream ended on a data line with no trailing blank line.
            if let Some(result) = match_sse_event(&data, id)? {
                return Ok(result);
            }
            return Err("no matching response in event stream".to_string());
        }
    }
}

/// If `data` holds the JSON-RPC response with `id`, return its result (or
/// surface its error). `Ok(None)` means "not this event — keep reading".
fn match_sse_event(data: &str, id: i64) -> Result<Option<Value>, String> {
    if data.is_empty() || data == "[DONE]" {
        return Ok(None);
    }
    let Ok(value) = serde_json::from_str::<Value>(data) else {
        return Ok(None);
    };
    if value.get("id").and_then(Value::as_i64) != Some(id) {
        return Ok(None);
    }
    if let Some(error) = value.get("error") {
        return Err(format!("{error}"));
    }
    Ok(Some(value.get("result").cloned().unwrap_or(Value::Null)))
}

impl Drop for McpClient {
    fn drop(&mut self) {
        if let Transport::Stdio { child, .. } = &mut self.transport {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn qualified_names_are_sanitized_and_capped() {
        assert_eq!(qualified_name("fs", "read_file"), "fs__read_file");
        assert_eq!(qualified_name("my server", "a/b"), "my_server__a_b");
        let long = qualified_name(&"s".repeat(60), "tool");
        assert_eq!(long.chars().count(), 64);
    }

    #[test]
    fn server_config_defaults() {
        let cfg: McpServerConfig = serde_json::from_str(
            r#"{"name": "fs", "command": "npx", "args": ["-y", "server"]}"#
        )
        .unwrap();
        assert!(cfg.enabled, "servers are enabled by default");
        assert_eq!(cfg.args, vec!["-y", "server"]);
        assert!(cfg.env.is_empty());
        assert!(!cfg.is_http());
        assert_eq!(cfg.command.as_deref(), Some("npx"));
    }

    #[test]
    fn http_config_parses_and_is_detected() {
        let cfg: McpServerConfig = serde_json::from_str(
            r#"{"name": "web", "url": "http://localhost:3000/mcp"}"#
        )
        .unwrap();
        assert!(cfg.is_http());
        assert_eq!(cfg.url.as_deref(), Some("http://localhost:3000/mcp"));
        assert!(cfg.command.is_none());
        assert!(cfg.headers.is_empty());
    }

    #[test]
    fn sse_response_finds_the_matching_id() {
        // A progress notification precedes the real response; the reader must
        // skip it and stop at the matching id.
        let body = "event: message\ndata: {\"jsonrpc\":\"2.0\",\"method\":\"notifications/progress\",\"params\":{}}\n\n\
                    data: {\"jsonrpc\":\"2.0\",\"id\":7,\"result\":{\"tools\":[]}}\n\n";
        let mut reader = BufReader::new(body.as_bytes());
        let result = read_sse_response(&mut reader, 7).unwrap();
        assert_eq!(result.get("tools").and_then(Value::as_array).unwrap().len(), 0);
        // A missing id is an error, not a silent pass.
        let mut reader = BufReader::new(body.as_bytes());
        assert!(read_sse_response(&mut reader, 99).is_err());
    }

    /// A tiny mock MCP server: answers `initialize`, `tools/list`, and
    /// `tools/call` over stdio, ignoring everything else.
    const MOCK_SERVER: &str = r#"#!/bin/sh
while IFS= read -r line; do
  case "$line" in
    *'"method":"initialize"'*)
      echo '{"jsonrpc":"2.0","id":1,"result":{"protocolVersion":"2024-11-05","serverInfo":{"name":"mock"}}}';;
    *'"method":"tools/list"'*)
      echo '{"jsonrpc":"2.0","id":2,"result":{"tools":[{"name":"echo","description":"Echo the message","inputSchema":{"type":"object","properties":{"msg":{"type":"string"}},"required":["msg"]}}]}}';;
    *'"method":"tools/call"'*)
      echo '{"jsonrpc":"2.0","id":3,"result":{"content":[{"type":"text","text":"mock result"}]}}';;
  esac
done
"#;

    #[test]
    fn client_talks_to_a_mock_server() {
        let dir = std::env::temp_dir().join("fred-harness-tui-mcp-test");
        std::fs::create_dir_all(&dir).unwrap();
        let script = dir.join("mock-mcp-server.sh");
        std::fs::write(&script, MOCK_SERVER).unwrap();
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&script, std::fs::Permissions::from_mode(0o755)).unwrap();

        let mut client = McpClient::spawn(McpServerConfig {
            name: "mock".to_string(),
            command: Some(script.display().to_string()),
            args: Vec::new(),
            env: BTreeMap::new(),
            url: None,
            headers: BTreeMap::new(),
            enabled: true,
        })
        .expect("mock server should start and complete the handshake");

        let tools = client.list_tools().expect("tools/list");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "echo");
        assert_eq!(qualified_name("mock", &tools[0].name), "mock__echo");

        let result = client
            .call_tool("echo", json!({"msg": "hi"}))
            .expect("tools/call");
        assert_eq!(result, "mock result");
        // Drop kills the child; nothing else to clean up.
    }

    /// The session id a mock HTTP server hands out on `initialize`. Later
    /// requests must echo it back in an `Mcp-Session-Id` header.
    const HTTP_SESSION: &str = "mock-session";

    #[test]
    fn client_talks_to_a_mock_http_server() {
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;

        let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind");
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).expect("nonblocking");
        let shutdown = Arc::new(AtomicBool::new(false));

        // Serve requests until told to stop, so the test thread can finish
        // cleanly instead of leaving a blocked accept behind.
        let server = {
            let shutdown = shutdown.clone();
            std::thread::spawn(move || {
                while !shutdown.load(Ordering::Relaxed) {
                    let mut stream = match listener.accept() {
                        Ok((s, _)) => s,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            std::thread::sleep(std::time::Duration::from_millis(5));
                            continue;
                        }
                        Err(_) => break,
                    };
                    let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                    if let Some(reply) = handle_http_request(&mut stream) {
                        let _ = std::io::Write::write_all(&mut stream, reply.as_bytes());
                    }
                }
            })
        };

        let mut client = McpClient::spawn(McpServerConfig {
            name: "mock-http".to_string(),
            command: None,
            args: Vec::new(),
            env: BTreeMap::new(),
            url: Some(format!("http://{addr}/mcp")),
            headers: BTreeMap::new(),
            enabled: true,
        })
        .expect("http mock server should connect and initialize");

        let tools = client.list_tools().expect("tools/list over http");
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "echo");

        let result = client
            .call_tool("echo", json!({"msg": "hi"}))
            .expect("tools/call over http");
        assert_eq!(result, "http result");

        shutdown.store(true, Ordering::Relaxed);
        let _ = server.join();
    }

    /// Read one HTTP request off `stream`, dispatch on the JSON-RPC method,
    /// and build the response. The session id is only handed out on
    /// `initialize`; every later request must echo it back.
    fn handle_http_request(stream: &mut std::net::TcpStream) -> Option<String> {
        use std::io::Read;
        let mut buf: Vec<u8> = Vec::new();
        let mut tmp = [0u8; 4096];
        // Read until the header block plus its Content-Length body is whole.
        loop {
            let complete = header_end(&buf).map(|end| {
                let headers = String::from_utf8_lossy(&buf[..end - 4]).to_lowercase();
                content_length(&headers).is_some_and(|len| buf.len() >= end + len)
            });
            if complete == Some(true) {
                break;
            }
            match stream.read(&mut tmp) {
                Ok(0) => break,
                Ok(n) => buf.extend_from_slice(&tmp[..n]),
                Err(_) => break,
            }
        }
        let end = header_end(&buf)?;
        let headers = String::from_utf8_lossy(&buf[..end - 4]).to_lowercase();
        let len = content_length(&headers).unwrap_or(0).min(buf.len() - end);
        let request: Value = serde_json::from_slice(&buf[end..end + len]).ok()?;

        let method = request.get("method").and_then(Value::as_str).unwrap_or("");
        let id = request.get("id").cloned().unwrap_or(Value::Null);

        let reply = if method == "initialize" {
            http_json(
                &json!({"jsonrpc":"2.0","id":id,"result":{"protocolVersion":"2024-11-05","serverInfo":{"name":"mock-http"}}}),
                Some(HTTP_SESSION),
            )
        } else if method.starts_with("notifications/") {
            "HTTP/1.1 202 Accepted\r\nContent-Length: 0\r\nConnection: close\r\n\r\n".to_string()
        } else if !headers
            .lines()
            .any(|l| l.starts_with("mcp-session-id:") && l.contains(HTTP_SESSION))
        {
            // A request without the echoed session id is rejected.
            http_json(
                &json!({"jsonrpc":"2.0","id":id,"error":{"code":-32000,"message":"missing session"}}),
                None,
            )
        } else if method == "tools/list" {
            http_json(
                &json!({"jsonrpc":"2.0","id":id,"result":{"tools":[{"name":"echo","description":"Echo","inputSchema":{"type":"object"}}]}}),
                None,
            )
        } else if method == "tools/call" {
            http_json(
                &json!({"jsonrpc":"2.0","id":id,"result":{"content":[{"type":"text","text":"http result"}]}}),
                None,
            )
        } else {
            http_json(
                &json!({"jsonrpc":"2.0","id":id,"error":{"code":-32601,"message":"unknown method"}}),
                None,
            )
        };
        Some(reply)
    }

    /// Index just past the `\r\n\r\n` that ends the header block.
    fn header_end(buf: &[u8]) -> Option<usize> {
        buf.windows(4)
            .position(|w| w[0] == b'\r' && w[1] == b'\n' && w[2] == b'\r' && w[3] == b'\n')
            .map(|p| p + 4)
    }

    fn content_length(headers_lower: &str) -> Option<usize> {
        headers_lower
            .lines()
            .find_map(|l| l.strip_prefix("content-length:"))
            .and_then(|v| v.trim().parse().ok())
    }

    /// A 200 JSON reply, optionally carrying a session id header.
    fn http_json(body: &Value, session: Option<&str>) -> String {
        let body = serde_json::to_string(body).unwrap();
        let mut out = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
            body.len()
        );
        if let Some(session) = session {
            out.push_str(&format!("Mcp-Session-Id: {session}\r\n"));
        }
        out.push_str("\r\n");
        out.push_str(&body);
        out
    }
}
