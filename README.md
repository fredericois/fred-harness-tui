# fred-harness-tui

A terminal LLM harness inspired by [Pi](https://github.com/badlogic/pi-mono),
built with [ratatui](https://ratatui.rs) but instead of running JS, the
model's tools run **LuaJIT**.

Talks to any OpenAI-compatible endpoint through the
[`openai-compatible-rs`](https://crates.io/crates/openai-compatible-rs)
crate (streaming chat completions with tool calling, model detection).

## Install

From crates.io:

```sh
cargo install fred-harness-tui
```

Or download a prebuilt binary from [GitHub releases](https://github.com/fredericois/fred-harness-tui/releases).

## Run

```sh
fred-harness-tui
```

Or for development:

```sh
cargo run
```

There are no CLI flags or endpoint environment variables: the harness keeps
its configuration on disk and you manage it inside the TUI. On first run
(no config yet) the settings view opens automatically.

### Configuration

Everything lives in `~/.fred-harness-tui/config.json`, written on every
change:

```json
{
  "providers": [
    { "name": "local", "base_url": "http://localhost:8000/v1" },
    { "name": "openai", "base_url": "https://api.openai.com/v1", "api_key": "sk-..." }
  ],
  "active_provider": 0,
  "active_model": "NemoChonk-Nano-95B-A7B-Preview",
  "reasoning_effort": null
}
```

Multiple providers are supported; each has its own base URL and optional
API key. Selecting a provider detects its models (`/models`); selecting a
model pins it. `reasoning_effort` is sent for reasoning models when set.

Custom Lua tools go in `~/.fred-harness-tui/tools.lua` (reloaded every
turn).

### MCP servers

The settings view (third section, `Tab` to reach it) manages MCP servers
name, on/off, and either a stdio command or an HTTP endpoint. Their tools
reach the model namespaced as `server__tool` (e.g. `filesystem__read_file`),
with the server's own JSON schema passed through untouched. Servers connect
per agent run; stdio servers are killed when it ends, and a server that fails
to connect is reported in the transcript but never fatal.

Two transports, picked by which field is set:

- **stdio** (`command` + `args`): the server is spawned and spoken to over
  its stdin/stdout, one JSON-RPC message per line.
- **Streamable HTTP** (`url`): JSON-RPC is POSTed to the endpoint. Both a
  single `application/json` reply and a `text/event-stream` reply are handled,
  and a session id returned by `initialize` is echoed on later requests. Add
  `headers` (e.g. an auth token) for servers that need them.

In the add dialog, a value starting with `http://` or `https://` is treated as
an HTTP endpoint; anything else is a stdio command (the `args` field applies
to stdio only).

```json
"mcp_servers": [
  { "name": "fs", "command": "npx", "args": ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"], "enabled": true },
  { "name": "web", "url": "http://localhost:3000/mcp", "headers": { "Authorization": "Bearer …" }, "enabled": true }
]
```

### Skills

Pi-style skills live in `~/.fred-harness-tui/skills/<name>/SKILL.md` with
`name`/`description` frontmatter. Available skills are listed in the
system prompt; the model loads one on demand with the `read` tool when a
task matches.

A bundled **`harness-settings`** skill is seeded on first run: it teaches
the model the config file's schema and how to change it with its own
`read`/`edit`/`write` tools. The harness reloads `config.json` from disk
before every turn and whenever settings are opened, so edits the model
makes take effect immediately. Edit or delete the skill like any other.

## Tools

The model always gets these built-in tools (the Pi equivalents, plus the
Lua one):

- `read` - read a file with line numbers (`offset`/`limit` for big files).
- `write` - write/overwrite a file (creates parent directories).
- `edit` - replace the first exact occurrence of `old_text`.
- `ls` - list a directory.
- `find` - find paths by glob (skips `.git`, `target`, `node_modules`).
- `shell` - run a command via `sh -c` (content search: `rg`/`grep`).
- `codemode` - run a LuaJIT script; its `print` output and return value come
  back as the result.

Add your own by registering them from `tools.lua` (reloaded on every turn):

```lua
harness.tool({
  name = "greet",
  description = "Greet someone by name",
  parameters = {
    type = "object",
    properties = { name = { type = "string" } },
    required = { "name" },
  },
  run = function(args)
    return "hello " .. (args.name or "world")
  end,
})
```

`parameters` is the JSON schema the model sees; `run` receives the parsed
arguments as a Lua table and returns a string, number, boolean, or table
(tables are serialized back as JSON).