//! The LuaJIT tool runtime: the harness's answer to "run JS" harnesses —
//! the model writes LuaJIT instead.
//!
//! Two kinds of tools exist:
//!
//! * built-ins (`codemode`, `shell`), implemented here in Rust and always
//!   offered to the model;
//! * custom tools defined in a `tools.lua` script, which registers them with
//!   `harness.tool { name, description, parameters, run }`.
//!
//! A fresh [`LuaRuntime`] (and thus a fresh Lua state) is created per agent
//! run, on the worker thread — `mlua::Lua` is neither `Send` nor `Sync`, so
//! it never leaves the thread that created it.

use mlua::{Function, Lua, Table, Value};
use serde_json::{Map, Value as Json, json};
use std::cell::RefCell;
use std::process::Command;
use std::rc::Rc;

/// The always-available tools, in the order they are offered.
const BUILTIN_NAMES: [&str; 7] = [
    "codemode", "shell", "read", "write", "edit", "ls", "find",
];

/// One MCP tool, as the model (and `harness.call`) sees it.
#[derive(Clone)]
pub struct McpToolInfo {
    /// The qualified name the tool is offered under (`server__tool`).
    pub name: String,
    pub description: String,
    /// The server's JSON schema for the tool's arguments.
    pub parameters: Json,
}

/// Calls an MCP tool by qualified name with JSON arguments, returning its
/// output as the string the model sees. Installed by the agent worker.
pub type McpDispatcher = Rc<dyn Fn(String, Json) -> String>;

/// One custom tool registered from `tools.lua`.
#[derive(Clone)]
pub struct LuaTool {
    pub name: String,
    pub description: String,
    /// The tool's parameter schema, as the JSON schema the model sees.
    pub parameters: Json,
    pub func: Function,
}

/// A Lua state plus everything registered into it.
pub struct LuaRuntime {
    lua: Lua,
    tools: Rc<RefCell<Vec<LuaTool>>>,
    /// The connected MCP servers' tools, offered alongside the built-ins.
    mcp_tools: Rc<RefCell<Vec<McpToolInfo>>>,
    /// The dispatcher that reaches the live MCP clients, once attached.
    mcp_call: Rc<RefCell<Option<McpDispatcher>>>,
}

impl LuaRuntime {
    /// Create a runtime, wire up the `print` capture and the `harness.tool`
    /// registration function, and — when `tools_path` exists — load it.
    pub fn new(tools_path: Option<&std::path::Path>) -> Result<Self, String> {
        let lua = Lua::new();

        // Capture `print` output into a Lua table (mlua closures can't take
        // varargs in 0.10, so the capture lives on the Lua side).
        lua.load(
            r#"_harness_print = {}
               print = function(...) table.insert(_harness_print, table.concat({...}, "\t")) end"#,
        )
        .set_name("print capture")
        .exec()
        .map_err(|e| format!("failed to install the print capture: {e}"))?;

        let tools: Rc<RefCell<Vec<LuaTool>>> = Rc::new(RefCell::new(Vec::new()));
        let mcp_tools: Rc<RefCell<Vec<McpToolInfo>>> = Rc::new(RefCell::new(Vec::new()));
        let mcp_call: Rc<RefCell<Option<McpDispatcher>>> = Rc::new(RefCell::new(None));
        let harness = lua.create_table().map_err(|e| e.to_string())?;
        let tools_reg = tools.clone();
        harness
            .set(
                "tool",
                lua.create_function(move |lua, def: Table| {
                    let name: String = def.get("name").unwrap_or_default();
                    if name.is_empty() {
                        return Err(mlua::Error::runtime("harness.tool: missing 'name'"));
                    }
                    let description: String =
                        def.get("description").unwrap_or_else(|_| String::new());
                    let parameters: Table =
                        def.get("parameters").unwrap_or_else(|_| lua.create_table().unwrap());
                    let func: Function = match def.get("run") {
                        Ok(func) => func,
                        Err(_) => {
                            return Err(mlua::Error::runtime(format!(
                                "harness.tool('{name}'): missing 'run'"
                            )))
                        }
                    };
                    let parameters = table_to_json(&parameters);
                    tools_reg
                        .borrow_mut()
                        .push(LuaTool { name, description, parameters, func });
                    Ok(())
                })
                .map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;
        lua.globals()
            .set("harness", harness.clone())
            .map_err(|e| e.to_string())?;

        // harness.call(name, args): run any tool — built-in, custom, or MCP
        // — programmatically from inside a script. `codemode` itself is
        // excluded so scripts can't recurse into new Lua states.
        let call_tools = tools.clone();
        let call_mcp_tools = mcp_tools.clone();
        let call_mcp = mcp_call.clone();
        harness
            .set(
                "call",
                lua.create_function(
                    move |lua, (name, args): (String, Table)| -> Result<String, mlua::Error> {
                        if name == "codemode" || name == "run_lua" {
                            return Err(mlua::Error::runtime(
                                "harness.call: 'codemode' cannot be called from within a script",
                            ));
                        }
                        let args_json = table_to_json(&args);
                        if let Some(out) = dispatch_builtin(&name, &args_json) {
                            return Ok(out);
                        }
                        // Custom tools: clone out of the registry so the
                        // borrow is released before the Lua call runs.
                        let tool = call_tools
                            .borrow()
                            .iter()
                            .find(|t| t.name == name)
                            .cloned();
                        if let Some(tool) = tool {
                            let table = json_to_lua(lua, &args_json)?;
                            let value = tool.func.call(table).map_err(|e| {
                                mlua::Error::runtime(format!("tool '{name}' failed: {e}"))
                            })?;
                            return Ok(format_value(&value));
                        }
                        let known = call_mcp_tools
                            .borrow()
                            .iter()
                            .any(|t| t.name == name);
                        if known {
                            if let Some(dispatcher) = call_mcp.borrow().clone() {
                                return Ok(dispatcher(name, args_json));
                            }
                            return Err(mlua::Error::runtime(format!(
                                "harness.call: mcp tool '{name}' is not connected"
                            )));
                        }
                        Err(mlua::Error::runtime(format!(
                            "harness.call: unknown tool '{name}'"
                        )))
                    },
                )
                .map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;

        // harness.list_tools(): the names of everything callable.
        let list_tools = tools.clone();
        let list_mcp_tools = mcp_tools.clone();
        harness
            .set(
                "list_tools",
                lua.create_function(move |lua, (): ()| {
                    let table = lua.create_table()?;
                    let mut names: Vec<String> =
                        BUILTIN_NAMES.iter().map(|n| n.to_string()).collect();
                    names.extend(list_tools.borrow().iter().map(|t| t.name.clone()));
                    names.extend(list_mcp_tools.borrow().iter().map(|t| t.name.clone()));
                    for (i, name) in names.into_iter().enumerate() {
                        table.set(i + 1, name)?;
                    }
                    Ok(table)
                })
                .map_err(|e| e.to_string())?,
            )
            .map_err(|e| e.to_string())?;

        let rt = Self { lua, tools, mcp_tools, mcp_call };

        if let Some(path) = tools_path.filter(|path| path.exists()) {
            let src = std::fs::read_to_string(path)
                .map_err(|e| format!("failed to read {}: {e}", path.display()))?;
            rt.lua
                .load(&src)
                .set_name(path.display().to_string())
                .exec()
                .map_err(|e| format!("{}: {e}", path.display()))?;
        }
        Ok(rt)
    }

    /// Install the MCP side: the tools to offer the model, and the
    /// dispatcher that reaches the live server processes.
    pub fn attach_mcp(&mut self, tools: Vec<McpToolInfo>, dispatcher: McpDispatcher) {
        *self.mcp_tools.borrow_mut() = tools;
        *self.mcp_call.borrow_mut() = Some(dispatcher);
    }

    /// The tools offered to the model: the built-ins plus everything
    /// registered from `tools.lua` and the connected MCP servers.
    pub fn tool_specs(&self) -> Vec<openai_compatible_rs::ToolSpec> {
        let mut specs = vec![
            tool_spec(
                "codemode",
                "Run a LuaJIT script and return its printed output and return \
                 value. Use this to do computation, transform data, or anything \
                 else that is easier expressed as a short Lua program. Inside a \
                 script, harness.call(name, args) runs any other tool (built-in, \
                 custom, or MCP) and harness.list_tools() names them all.",
                json!({
                    "type": "object",
                    "properties": {
                        "script": {
                            "type": "string",
                            "description": "The LuaJIT source to run. Its return \
                             value (or the last printed line) is the result."
                        }
                    },
                    "required": ["script"]
                }),
            ),
            tool_spec(
                "shell",
                "Run a shell command and return its stdout and stderr. Use this \
                 to interact with the system (ls, git, curl, ...).",
                json!({
                    "type": "object",
                    "properties": {
                        "command": { "type": "string", "description": "The command line to run via sh -c." }
                    },
                    "required": ["command"]
                }),
            ),
            tool_spec(
                "read",
                "Read a text file, returned with 1-based line numbers. Use \
                 offset/limit for large files.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "The file to read." },
                        "offset": { "type": "integer", "description": "1-based first line to return (default 1)." },
                        "limit": { "type": "integer", "description": "Maximum number of lines to return (default 2000)." }
                    },
                    "required": ["path"]
                }),
            ),
            tool_spec(
                "write",
                "Write content to a file, overwriting it if it exists and \
                 creating parent directories as needed.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "The file to write." },
                        "content": { "type": "string", "description": "The full file content." }
                    },
                    "required": ["path", "content"]
                }),
            ),
            tool_spec(
                "edit",
                "Replace the first exact occurrence of old_text with new_text \
                 in a file. old_text must match the file content exactly, \
                 including whitespace.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "The file to edit." },
                        "old_text": { "type": "string", "description": "The exact text to replace (must occur in the file)." },
                        "new_text": { "type": "string", "description": "The replacement text." }
                    },
                    "required": ["path", "old_text", "new_text"]
                }),
            ),
            tool_spec(
                "ls",
                "List a directory: one entry per line, directories end with '/'.",
                json!({
                    "type": "object",
                    "properties": {
                        "path": { "type": "string", "description": "The directory to list (default '.')." }
                    }
                }),
            ),
            tool_spec(
                "find",
                "Find paths matching a glob pattern, e.g. '*.rs' or \
                 'src/**/*.lua'. Skips .git, target, and node_modules.",
                json!({
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string", "description": "The glob pattern to match against file paths." },
                        "path": { "type": "string", "description": "Directory to search from (default '.')." }
                    },
                    "required": ["pattern"]
                }),
            ),
        ];
        for tool in self.tools.borrow().iter() {
            specs.push(tool_spec(
                &tool.name,
                &tool.description,
                tool.parameters.clone(),
            ));
        }
        for tool in self.mcp_tools.borrow().iter() {
            specs.push(tool_spec(&tool.name, &tool.description, tool.parameters.clone()));
        }
        specs
    }

    /// Execute one tool call by name, with its JSON arguments, and return
    /// the result as a string (what gets fed back to the model). Built-ins,
    /// `tools.lua` custom tools, and attached MCP tools all resolve here —
    /// the same path `harness.call` uses inside a script.
    pub fn run_tool(&mut self, name: &str, arguments: &str) -> String {
        let args: Json = serde_json::from_str(arguments).unwrap_or(Json::Object(Map::new()));
        // `run_lua` is the pre-rename name, still accepted so old sessions
        // and habits keep working.
        if name == "codemode" || name == "run_lua" {
            let script = args.get("script").and_then(Json::as_str).unwrap_or("");
            let started = std::time::Instant::now();
            let mut out = self.exec_script(script);
            // Pi-style footer: how long the script took. Too fast to be
            // worth saying (under a tenth of a second) and it stays out of
            // the script's own output.
            let elapsed = started.elapsed().as_secs_f64();
            if elapsed >= 0.1 {
                push_section(&mut out, &format!("Took {elapsed:.1}s"));
            }
            return out;
        }
        if let Some(out) = dispatch_builtin(name, &args) {
            return out;
        }
        let tool = self
            .tools
            .borrow()
            .iter()
            .find(|t| t.name == name)
            .cloned();
        if let Some(tool) = tool {
            return match json_to_lua(&self.lua, &args) {
                Ok(table) => match tool.func.call(table) {
                    Ok(value) => format_value(&value),
                    Err(e) => format!("tool '{name}' failed: {e}"),
                },
                Err(e) => format!("tool '{name}': bad arguments: {e}"),
            };
        }
        if let Some(dispatcher) = self.mcp_call.borrow().clone() {
            return dispatcher(name.to_string(), args);
        }
        format!("unknown tool '{name}'")
    }

    /// Run a Lua script in this state, capturing `print` output and the
    /// script's return value.
    fn exec_script(&mut self, script: &str) -> String {
        // A fresh capture buffer per script.
        if let Err(e) = self.lua.load("_harness_print = {}").exec() {
            return format!("lua error: {e}");
        }
        let result = self
            .lua
            .load(script)
            .set_name("codemode")
            .eval::<Value>();
        let printed = self.drain_print();
        match result {
            Ok(Value::Nil) => {
                if printed.is_empty() {
                    "(no output)".to_string()
                } else {
                    printed
                }
            }
            Ok(value) => {
                let returned = format_value(&value);
                if printed.is_empty() {
                    returned
                } else {
                    format!("{printed}\n=> {returned}")
                }
            }
            Err(e) => format!("lua error: {e}"),
        }
    }

    /// Collect (and clear) everything `print` recorded during the last run.
    fn drain_print(&mut self) -> String {
        let buffer: Table = match self.lua.globals().get("_harness_print") {
            Ok(buffer) => buffer,
            Err(_) => return String::new(),
        };
        let mut lines = Vec::new();
        for value in buffer.sequence_values::<String>().flatten() {
            lines.push(value);
        }
        if lines.is_empty() {
            String::new()
        } else {
            let mut text = lines.join("\n");
            text.push('\n');
            text
        }
    }
}

fn tool_spec(
    name: &str,
    description: &str,
    parameters: Json,
) -> openai_compatible_rs::ToolSpec {
    openai_compatible_rs::ToolSpec {
        function: openai_compatible_rs::FunctionSpec {
            name: name.to_string(),
            description: description.to_string(),
            parameters,
        },
    }
}

/// Dispatch one of the always-available file/shell tools. `codemode` is not
/// here: it needs the runtime itself, and scripts may not recurse into it.
fn dispatch_builtin(name: &str, args: &Json) -> Option<String> {
    match name {
        "shell" => Some(run_shell(
            args.get("command").and_then(Json::as_str).unwrap_or(""),
        )),
        "read" => Some(crate::builtins::read(args)),
        "write" => Some(crate::builtins::write(args)),
        "edit" => Some(crate::builtins::edit(args)),
        "ls" => Some(crate::builtins::ls(args)),
        "find" => Some(crate::builtins::find(args)),
        _ => None,
    }
}

pub(crate) fn run_shell(command: &str) -> String {
    let started = std::time::Instant::now();
    let mut text = match Command::new("sh").arg("-c").arg(command).output() {
        Ok(out) => {
            let mut text = String::from_utf8_lossy(&out.stdout).into_owned();
            let stderr = String::from_utf8_lossy(&out.stderr);
            if !stderr.trim().is_empty() {
                push_section(&mut text, &format!("[stderr]\n{}", stderr.trim_end()));
            }
            if !out.status.success() {
                push_section(&mut text, &format!("[exit status: {}]", out.status));
            }
            if text.trim().is_empty() {
                "(no output)".to_string()
            } else {
                text
            }
        }
        Err(e) => format!("shell failed: {e}"),
    };
    // Pi-style footer: how long the command took. Too fast to be worth
    // saying (under a tenth of a second) and it stays out of the output.
    let elapsed = started.elapsed().as_secs_f64();
    if elapsed >= 0.1 {
        push_section(&mut text, &format!("Took {elapsed:.1}s"));
    }
    text
}

/// Append a section to shell output on its own line, never sharing one with
/// whatever came before — stderr frequently lacks a trailing newline, and
/// without this the footer bleeds onto its last line.
fn push_section(text: &mut String, section: &str) {
    if !text.is_empty() && !text.ends_with('\n') {
        text.push('\n');
    }
    text.push_str(section);
}

/// Format a Lua value the way tool results are shown to the model.
fn format_value(value: &Value) -> String {
    match value {
        Value::Nil => "(nil)".to_string(),
        Value::Boolean(b) => b.to_string(),
        Value::Integer(i) => i.to_string(),
        Value::Number(n) => {
            if n.fract() == 0.0 && n.abs() < 9e15 {
                format!("{}", *n as i64)
            } else {
                format!("{n}")
            }
        }
        Value::String(s) => string_of(s),
        Value::Table(t) => serde_json::to_string_pretty(&table_to_json(t))
            .unwrap_or_else(|_| "<table>".to_string()),
        _ => "<lua value>".to_string(),
    }
}

/// A Lua string as Rust text (Lua strings may not be valid UTF-8).
fn string_of(s: &mlua::String) -> String {
    String::from_utf8_lossy(&s.as_bytes()).into_owned()
}

/// Convert a JSON value into a Lua table (tool arguments arrive as JSON).
fn json_to_lua(lua: &Lua, value: &Json) -> mlua::Result<Table> {
    let table = lua.create_table()?;
    match value {
        Json::Object(map) => {
            for (key, val) in map {
                table.set(key.as_str(), json_to_lua_value(lua, val)?)?;
            }
        }
        Json::Array(items) => {
            for (i, val) in items.iter().enumerate() {
                table.set(i + 1, json_to_lua_value(lua, val)?)?;
            }
        }
        other => return Err(mlua::Error::FromLuaConversionError {
            from: "value",
            to: "table".to_string(),
            message: Some(format!("expected object or array, got {other}")),
        }),
    }
    Ok(table)
}

fn json_to_lua_value(lua: &Lua, value: &Json) -> mlua::Result<Value> {
    match value {
        Json::Null => Ok(Value::Nil),
        Json::Bool(b) => Ok(Value::Boolean(*b)),
        Json::Number(n) => Ok(Value::Number(n.as_f64().unwrap_or(0.0))),
        Json::String(s) => Ok(Value::String(lua.create_string(s)?)),
        Json::Array(_) | Json::Object(_) => Ok(Value::Table(json_to_lua(lua, value)?)),
    }
}

/// Convert a Lua table into JSON (for a custom tool's `parameters` schema).
fn table_to_json(table: &Table) -> Json {
    let mut entries: Vec<(Value, Value)> = Vec::new();
    for pair in table.clone().pairs::<Value, Value>().filter_map(Result::ok) {
        entries.push(pair);
    }
    // An array when every key is an integer 1..=n; an object otherwise.
    let is_array = !entries.is_empty()
        && entries.iter().enumerate().all(|(i, (k, _))| {
            matches!(k, Value::Integer(n) if *n == i as i64 + 1)
        });
    if is_array {
        Json::Array(entries.iter().map(|(_, v)| lua_to_json(v)).collect())
    } else {
        let mut map = Map::new();
        for (k, v) in entries {
            let key = match &k {
                Value::String(s) => string_of(s),
                _ => format_value(&k),
            };
            map.insert(key, lua_to_json(&v));
        }
        Json::Object(map)
    }
}

fn lua_to_json(value: &Value) -> Json {
    match value {
        Value::Nil => Json::Null,
        Value::Boolean(b) => Json::Bool(*b),
        Value::Integer(i) => Json::Number(serde_json::Number::from(*i)),
        Value::Number(n) => serde_json::Number::from_f64(*n)
            .map(Json::Number)
            .unwrap_or(Json::Null),
        Value::String(s) => Json::String(string_of(s)),
        Value::Table(t) => table_to_json(t),
        _ => Json::String("<lua value>".to_string()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builtin_codemode_returns_print_and_return_value() {
        let mut rt = LuaRuntime::new(None).unwrap();
        let out = rt.run_tool("codemode", r#"{"script":"print(1 + 1); return 'ok'"}"#);
        assert!(out.contains('2'), "printed output missing: {out}");
        assert!(out.contains("=> ok"), "return value missing: {out}");
        // The pre-rename name still runs the same script.
        let out = rt.run_tool("run_lua", r#"{"script":"return 40 + 2"}"#);
        assert!(out.contains("42"), "run_lua alias broken: {out}");
    }

    #[test]
    fn builtin_codemode_reports_errors() {
        let mut rt = LuaRuntime::new(None).unwrap();
        let out = rt.run_tool("codemode", r#"{"script":"this is not lua"}"#);
        assert!(out.contains("lua error"), "expected an error: {out}");
    }

    #[test]
    fn codemode_reports_its_duration() {
        // A slow script gets the Pi-style Took footer; a fast one does not.
        let mut rt = LuaRuntime::new(None).unwrap();
        let out = rt.run_tool("codemode", r#"{"script":"os.execute('sleep 0.2')"}"#);
        assert!(out.contains("Took "), "slow script missing footer: {out}");
        let out = rt.run_tool("codemode", r#"{"script":"return 1"}"#);
        assert!(!out.contains("Took "), "fast script got a footer: {out}");
    }

    #[test]
    fn custom_tools_lua_registers_and_runs() {
        let dir = std::env::temp_dir().join("fred-harness-tui-tests");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("tools.lua");
        std::fs::write(
            &path,
            r#"
            harness.tool({
              name = "greet",
              description = "Greet someone",
              parameters = {
                type = "object",
                properties = { name = { type = "string" } },
                required = { "name" },
              },
              run = function(args) return "hello " .. (args.name or "world") end,
            })
            "#,
        )
        .unwrap();

        let mut rt = LuaRuntime::new(Some(&path)).unwrap();
        let specs = rt.tool_specs();
        assert!(specs.iter().any(|s| s.function.name == "greet"));
        assert_eq!(rt.run_tool("greet", r#"{"name":"fred"}"#), "hello fred");
        assert_eq!(rt.run_tool("greet", "{}"), "hello world");
    }

    #[test]
    fn unknown_tool_is_reported() {
        let mut rt = LuaRuntime::new(None).unwrap();
        assert_eq!(rt.run_tool("nope", "{}"), "unknown tool 'nope'");
    }

    #[test]
    fn harness_call_reaches_builtin_tools() {
        let mut rt = LuaRuntime::new(None).unwrap();
        let dir = std::env::temp_dir().join("fred-harness-tui-harness-call");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("inner.txt");
        let script = json!({
            "script": format!(
                "harness.call('write', {{ path = '{}', content = 'via lua' }})\nreturn harness.call('read', {{ path = '{}' }})",
                path.display(),
                path.display()
            )
        })
        .to_string();
        let out = rt.run_tool("codemode", &script);
        assert!(out.contains("via lua"), "harness.call did not reach the file tools: {out}");
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn harness_call_rejects_codemode_recursion() {
        let mut rt = LuaRuntime::new(None).unwrap();
        // Neither the current name nor the old alias may recurse.
        for alias in ["codemode", "run_lua"] {
            let out = rt.run_tool(
                "codemode",
                &format!(
                    "{{\"script\":\"return harness.call('{alias}', {{ script = 'print(1)' }})\"}}"
                ),
            );
            assert!(out.contains("cannot be called from within a script"), "{out}");
        }
    }

    #[test]
    fn harness_call_reaches_mcp_tools() {
        let mut rt = LuaRuntime::new(None).unwrap();
        rt.attach_mcp(
            vec![McpToolInfo {
                name: "srv__echo".to_string(),
                description: "Echo".to_string(),
                parameters: json!({}),
            }],
            Rc::new(|name: String, args: Json| {
                format!("{name}:{}", args.get("x").and_then(Json::as_str).unwrap_or(""))
            }),
        );
        // Offered to the model alongside the built-ins.
        let specs = rt.tool_specs();
        assert!(specs.iter().any(|s| s.function.name == "srv__echo"));
        // Callable through the normal tool path.
        assert_eq!(rt.run_tool("srv__echo", r#"{"x":"y"}"#), "srv__echo:y");
        // And from inside a script.
        let out = rt.run_tool(
            "codemode",
            r#"{"script":"return harness.call('srv__echo', { x = 'z' })"}"#,
        );
        assert!(out.contains("srv__echo:z"), "{out}");
    }

    #[test]
    fn harness_call_reports_unknown_tools() {
        let mut rt = LuaRuntime::new(None).unwrap();
        let out = rt.run_tool(
            "codemode",
            r#"{"script":"return harness.call('nope', {})"}"#,
        );
        assert!(out.contains("unknown tool 'nope'"), "{out}");
        // list_tools names the built-ins.
        let out = rt.run_tool(
            "codemode",
            r#"{"script":"local t = harness.list_tools() return t[1] .. '/' .. #t"}"#,
        );
        assert!(out.contains("codemode/7"), "{out}");
    }

    #[test]
    fn builtin_file_tools_are_offered_and_dispatched() {
        let rt = LuaRuntime::new(None).unwrap();
        let specs = rt.tool_specs();
        let names: Vec<&str> = specs
            .iter()
            .map(|s| s.function.name.as_str())
            .collect();
        for expected in ["codemode", "shell", "read", "write", "edit", "ls", "find"] {
            assert!(names.contains(&expected), "missing tool: {expected}");
        }

        let mut rt = LuaRuntime::new(None).unwrap();
        let dir = std::env::temp_dir().join("fred-harness-tui-dispatch");
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("f.txt");
        let path_str = path.display().to_string();
        assert!(rt
            .run_tool("write", &json!({"path": path_str, "content": "hello"}).to_string())
            .starts_with("wrote"));
        assert!(rt.run_tool("read", &json!({"path": path_str}).to_string()).contains("hello"));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn shell_sections_never_share_a_line() {
        // stderr without a trailing newline must not swallow what follows.
        let out = run_shell("printf 'abc' >&2");
        assert_eq!(out, "[stderr]\nabc", "{out:?}");
        // With a slow command the footer lands on its own line.
        let out = run_shell("printf 'abc' >&2; sleep 0.2");
        assert!(out.contains("abc\nTook "), "{out:?}");
    }
}
