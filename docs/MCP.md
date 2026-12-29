# MCP servers on your machine (`vic mcp`)

VicLLM speaks the [Model Context Protocol](https://modelcontextprotocol.io) so an
agent you already use - Claude Desktop, Claude Code, an IDE, your own script -
can list the models installed on this machine, chat with one, or convert a
checkpoint, without a server, a port, a key or a network hop.

```
$ ./build/vic mcp                 # JSON-RPC 2.0 on stdin/stdout, one message per line
```

An MCP server is a *command*, not a daemon: the client starts the process, says
hello, and both sides exchange JSON-RPC messages over stdio until the process
exits. That is why there is nothing to keep running in the background.

## Wire it into a client

`vic ui` -> **MCP Servers** shows the absolute path of your binary and a **Copy
config** button per server. Paste that into a client that reads
`claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "vic-tools": {
      "command": "/usr/local/bin/vic",
      "args": ["mcp"]
    }
  }
}
```

Claude Code takes the same thing from the shell:

```
claude mcp add vic-tools -- /usr/local/bin/vic mcp
```

Options, all optional:

| Flag | Meaning |
| --- | --- |
| `--home DIR` | Studio state directory. Default: `$VIC_STUDIO_HOME`, else `~/.vic/studio`. The active model is read from here. |
| `--models DIR` | Where `vic_models` looks for `.vic` files. Default: the studio's `models/` directory. |

Both match what `vic ui` uses, so the server reports the same model the studio
has loaded.

## The tools

| Tool | Arguments | What it does |
| --- | --- | --- |
| `vic_version` | - | Build, studio home, models directory, active model. |
| `vic_models` | `dir` (optional) | Lists `.vic` files with name, size and path. Reads the registry and the directory; opens no weights. |
| `vic_chat` | `prompt`, `max_tokens` (default 128), `temp` (0 = greedy), `top_k`, `top_p`, `model` (optional) | Runs a local model on this machine's CPU and returns the text plus tokens/second. |
| `vic_convert` | `source`, `output`, `name` (optional) | Converts a Hugging Face folder or a `.gguf` file into a `.vic` container. Writes only to `output`. |

`vic_chat` loads the model on first use and keeps it warm for the next call. If
nothing is active and `model` is omitted, the tool answers with the list of what
is installed instead of guessing.

A tool that fails returns `isError: true` with a sentence a client can show a
person ("no model is active", "cannot read ..."). Protocol errors - unknown
method, malformed JSON - come back as JSON-RPC errors with the usual codes
(`-32700` parse, `-32601` method not found).

## Protocol details

- JSON-RPC 2.0, one message per line, newline-delimited, UTF-8.
- `initialize` echoes the client's `protocolVersion` when it is one we know
  (`2025-06-18`, `2025-03-26`, `2024-11-05`) and our own otherwise; reports
  `capabilities.tools` and `serverInfo`.
- Notifications (anything without an `id`) are read and never answered.
- `ping` returns `{}`. `tools/list` and `tools/call` are the only other methods.
- Every tool declares an `inputSchema`; `tools/list` sets no `nextCursor`.

## The MCP page in the studio

The **MCP Servers** page lists the commands a client would run. It is a
registry, not a runtime:

- The first run writes `~/.vic/studio/mcp.json` with one entry: this binary's own
  `vic mcp`, marked *built in*. It cannot be removed; the page can copy its
  client config.
- **Add server** records any command and its arguments, so a client config for
  another MCP server on the machine lives next to the models, the agents and the
  keys. **Remove** deletes an entry you added.
- **Test** spawns the command, sends `initialize`, `notifications/initialized`
  and `tools/list` with a deadline, and shows the protocol version, the server
  name, the round-trip time and the tools it announced. If the command is
  missing, exits early or does not answer, the card says so - it does not hang.

Endpoints (same auth rules as the rest of the studio API):

| Method | Path | Body / result |
| --- | --- | --- |
| `GET` | `/api/mcp` | `{servers, registry, client}` |
| `POST` | `/api/mcp` | `{name, command, args}` -> `{servers}` |
| `DELETE` | `/api/mcp/<id>` | `{servers}`; `400` for the built-in entry |
| `POST` | `/api/mcp/<id>/probe` | `{ok, protocol, server, tools, elapsed_ms, error?}` |

The probe runs the command for real, so its cost is whatever a client's first
call costs. It never runs a shell: the command and each argument are passed to
`exec` as separate words, and on Windows the same words are quoted for `cmd`.

## Where this lives in the code

- `src/mcp.cpp` - the stdio server (`run_mcp_stdio`, `McpSession`), the tool
  implementations, the registry (`McpServerStore`) and `probe_mcp_server`.
- `src/plat.cpp` - `run_process_input`, the child process with a deadline that
  the probe uses; `executable_path`, so the page can name the binary.
- `src/studio_mcp.cpp` - the `/api/mcp` endpoints.
- `web/mcp.js`, `web/index.html`, `web/app.css` - the page.
