# Vic Studio (`vic ui`)

Vic Studio is a local UI for VicLLM. The `vic` binary serves it itself: no Python,
no Node, no CDN, no fonts, no network calls. The HTML/CSS/JS is compiled into the
executable, so `vic ui` works from a single file on an offline machine.

![Agent page](ui/agent.png)

## Start it

```bash
make
./build/vic ui --open                    # http://127.0.0.1:12000, opens a browser
./build/vic ui --port 8080 --home ~/.vic/studio
./build/vic ui --host 0.0.0.0 --models .models   # reachable from other machines
```

| Option | Default | Meaning |
| --- | --- | --- |
| `--port N` | `12000` | listen port (`0` picks a free one) |
| `--host ADDR` | `127.0.0.1` | bind address |
| `--home DIR` | `~/.vic/studio` | where `models.json`, chats and the last-run marker live |
| `--models DIR` | `models` | output folder for converted `.vic` files |
| `--quant q8\|q4` | `q8` | weight scheme used when converting a Hugging Face folder |
| `--kv-quant`, `--kv-group` | `f32`, `32` | KV-cache precision for UI chats |
| `--ctx N` | model maximum | context window |
| `--no-autoload` | off | do not reload the model that ran last time |
| `--open` | off | open the UI in the default browser |

There is no authentication, so the default bind is loopback only and, while
bound to loopback, the server rejects any request whose `Host` header is not a
loopback name (that closes the DNS-rebinding hole where a website points its own
hostname at 127.0.0.1). `--host 0.0.0.0` lets anyone who can reach the port drive
your model; put it behind a reverse proxy with auth if you need that.

## What is in it

**Sidebar.** Collapses to an icon rail with the chevron in the header (or `Ctrl/Cmd-B`); hovering the rail peeks the full panel, and the choice
is remembered in `localStorage`. It lists chats with rename/delete actions and
shows the engine line at the bottom (`isa · precision · threads`).

**Agent page.** The hero with the animated logo sits above an OpenAI-style
composer: the orange send button, a model picker, `Enter` to send, `Shift+Enter`
for a newline, and `Stop` while tokens stream. Replies stream token by token over
server-sent events and the thread is saved as you go.

![Chat](ui/chat.png)

**Models is its own window.** The rail's `Models` button opens `/?view=models&app=1`
in a separate window: no rail, a `← Studio` link back, and the whole page is the
model list. It is a page you open, not a tab you switch to.

Every `.vic` in the registry is a card with its quantiser, size, parameter count
and dimensions. `Run` loads it (progress in the corner toast, then the card is
highlighted as the active model) and `Remove` drops it from the registry without
touching the file. `Add model` takes a `.vic`, a `.gguf`, a single weight file, or
a checkpoint folder; anything that is not already a `.vic` starts converting the
moment it is added, because a checkpoint you cannot run is not much use. A
`.gguf` card says how many tensors it holds and which architecture, and the file
is converted in place with its own quantisation (Q4_0 through Q6_K) dequantised
on the way through.

**The hub, live.** Below the curated gallery, `Search` asks
`huggingface.co/api/models` for the most-downloaded text-generation models and
lists what comes back with its download count, likes, licence and tags. `Get`
downloads the repo, registers it and converts it. Entries whose architecture this
build cannot run are greyed out and stay unclickable; when the hub cannot be
reached the search says so and the curated gallery still works offline.

![Models](ui/models.png)

The rail is the workspace: **New chat** at the top, then Agents, Models, MCP
Servers, API Keys and Sandbox, then the recent chats (each row renames or deletes through the
same `/api/chats/:id` calls), and a moon/sun switch at the foot that flips the
whole studio between the light and dark palette. The choice is remembered in
`localStorage` as `vic.theme`, and a first visit follows the system setting. A
65px bar over every page carries the current page, the open chat's title and
the connection pill; chat titles ride along as the breadcrumb.

**MCP Servers page.** The inverse of the API page: instead of your model going
out to a client, an agent you already run comes to your models. Each card is an
MCP server as a command - `vic mcp` for this binary, or anything else on the
machine - with **Test** (start it, say hello, list its tools), **Copy config**
(the `mcpServers` JSON a client reads) and **Remove**. The first run seeds the
built-in entry in `~/.vic/studio/mcp.json`; see [MCP.md](MCP.md).

![MCP](ui/mcp.png)

**Chat page.** A wireframe orb, "What's on your mind?", the composer, and three
suggestion cards (write, explore, build) that put a starter prompt in the box.
You ask, the answer streams back in place.

**Agents page.** One page for every conversation, model chat and agent alike:
it opens here, with **New chat** at the top to start a fresh one. Below the
heading are the agents themselves, each a persona (a system
prompt), a private workspace directory, and — if you grant it — its own `vic
box` container. The left column lists them with what they are allowed to do
(`reads others`, `container`, `net`, `asks first`); a card opens a direct chat,
and the Mika tab is the shared room where every agent answers in turn.

An agent that wants to run a command cannot do it silently. The reply carries a
tool request, the transcript gets a card with the exact command, and nothing
runs until you press **Allow**. The shell line above the composer stages a
command yourself when the model is too small to ask for one, and `Run on all`
runs one command on every agent that has a container. Every decision — allowed,
denied, no permission, rate limited, file written, file fetched — is appended to
`~/.vic/studio/audit.jsonl` and shown by **Audit log**.

The container part needs `sudo vic ui`: the sandbox is the same engine as
[docs/BOX.md](BOX.md), and without root the crew still talks, writes files and
keeps transcripts, and says so in the note line.

**API page.** The OpenAI-compatible endpoint for the loaded model, with the
base URL to copy and the API keys: create one (shown once, stored as a hash),
rename it in place, disable it, revoke it. The key button next to the logo opens
the same page from anywhere. See [API.md](API.md) for the routes.

![API](ui/api.png)

**Add a model.** `+ Add model` takes a path:

* `.../model.vic` — validated and registered immediately.
* `.../SmolLM-135M-Instruct` — a Hugging Face folder; VicLLM converts it in a
  background job (q8/q4, per-tensor progress) and registers the result from
  `--models`.

**Gallery.** Below the model cards is a short list of real Hub repos this build
can convert (SmolLM2, Qwen2.5, TinyLlama, Phi-3.5, Mistral, Mixtral...). `Import`
downloads `config.json`, a tokenizer and the weight shards straight from
huggingface.co with `curl`, registers the folder and runs the same conversion
job, so the progress bar and the resulting card behave exactly like a model you
added by hand. Nothing is pre-cached: the download happens on your machine, at
your bandwidth, and a gated repo (Gemma) needs `HF_TOKEN` in the studio's
environment and a licence accepted on the Hub. The base URL can be pointed at a
mirror or a local stub with `VIC_HF_BASE`.

## HTTP API

The UI is a thin client over a small JSON API, so scripts can use it too.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/state` | models, chats, jobs, active model, engine info |
| `GET` / `POST` | `/api/models` | list models / add one (`{"path": "..."}`, auto-converts non-`.vic`) |
| `POST` | `/api/models/{id}/activate` | load a model (`202`, job progress in `/api/state`) |
| `POST` | `/api/models/{id}/remove` | unregister (file stays on disk) |
| `GET` | `/api/gallery` | the curated Hub list, with `base` and `downloaded` |
| `POST` | `/api/gallery` | import one (`{"id": "qwen2.5-0.5b"}` or `{"repo": "org/name"}`): download, register, convert |
| `GET` | `/api/gallery/search?q=&limit=` | live hub search; `error` set when the hub is unreachable |
| `GET` / `POST` | `/api/chats` | list chats / create one |
| `GET` / `PATCH` / `DELETE` | `/api/chats/{id}` | read, rename, delete a chat |
| `POST` | `/api/chat` | stream a reply as server-sent events |
| `POST` | `/api/chat/stop` | stop the generation in flight |
| `GET` / `POST` | `/api/agents` | list the crew / create one (`name` required) |
| `GET` / `PATCH` / `DELETE` | `/api/agents/{id}` | read, edit or delete an agent |
| `GET` / `DELETE` | `/api/agents/{id}/transcript` | read or clear a direct chat |
| `POST` | `/api/agents/{id}/chat` | stream that agent's answer (SSE) |
| `POST` | `/api/agents/{id}/run` | run a command in the agent's container |
| `GET` / `PUT` | `/api/agents/{id}/files` | list or write files in its workspace |
| `POST` | `/api/agents/{id}/fetch` | copy a file out of another agent's workspace |
| `POST` | `/api/agents/parallel` | one command, every agent that may run it |
| `GET` | `/api/agents/audit` | the last 200 audit entries |
| `GET` / `POST` / `DELETE` | `/api/mika` | the shared room's transcript |
| `POST` | `/api/mika/chat` | stream the whole crew answering in turn |
| `GET` / `POST` | `/api/keys` | list keys / create one (returns the secret once) |
| `PATCH` / `DELETE` | `/api/keys/{id}` | rename or enable/disable, revoke |
| `GET` / `POST` | `/api/mcp` | MCP servers on this machine / add one (`{"name", "command", "args"}`) |
| `DELETE` | `/api/mcp/{id}` | remove an added server; the built-in one answers `400` |
| `POST` | `/api/mcp/{id}/probe` | start the server, handshake, list its tools |
| `GET` | `/v1/models` | OpenAI-compatible model list (needs a key) |
| `POST` | `/v1/chat/completions` | OpenAI-compatible chat, `stream` supported |
| `POST` | `/v1/completions` | OpenAI-compatible completion |

The `/v1/*` routes authenticate with `Authorization: Bearer sk-vic-...` or
`x-api-key`; see [API.md](API.md).

`POST /api/chat` takes `{"messages": [{"role": "user", "content": "..."}],
"chat_id": "optional", "max_tokens": 128, "temperature": 0.8}` and answers with
`start`, `token`, `done` (or `error`) frames:

```bash
curl -N -X POST http://127.0.0.1:12000/api/chat \
     -H 'content-type: application/json' \
     -d '{"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16}'

data: {"type":"start","model":"smollm-135m-q8","prompt_tokens":12,"chatml":true}
data: {"type":"token","text":"Hello"}
...
data: {"type":"done","text":"Hello! How can I help?","chat_id":"c1a2...","stopped":false,
       "stats":{"prompt_tokens":12,"generated_tokens":16,"tokens_per_second":55.0,...}}
```

When the file's tokenizer carries `<|im_start|>`/`<|im_end|>`, prompts are wrapped
in that ChatML template (`chatml: true`); otherwise the plain
`User: ...\n\nAssistant:` transcript is used, so byte-tokenizer demo models work
too. A `chat_id` continues an existing thread; a reply without one creates a new
chat titled from the first user message.

## State on disk

```
~/.vic/studio/models.json     registered models (id, name, path, added)
~/.vic/studio/chats/*.json    one file per chat, atomic write-replace
~/.vic/studio/active.json     model to reload on the next start
~/.vic/studio/keys.json       API keys: SHA-256 hashes and metadata only
~/.vic/studio/agents.json     the crew: personas and permissions
~/.vic/studio/agents/*.json   one transcript per agent (and "mika" for the room)
~/.vic/studio/<id>/workspace  each agent's private directory
~/.vic/studio/audit.jsonl     append-only log of every capability decision
~/.vic/studio/mcp.json        MCP servers on this machine (seeded with `vic mcp`)
```

Delete the folder to reset the UI. `--home` moves it.

## How the UI is built

`web/index.html`, `web/app.css`, `web/app.js`, `web/crew.js`, `web/gallery.js`
and `web/logo.svg` are the source of truth. `tools/embed_assets.py` (run by `make assets`) turns them into raw string
literals in `src/ui_assets.cpp`, which is committed so a normal `make` never
needs Python. The test suite compares the embedded copy with the files on disk,
so editing `web/` without running `make assets` fails `make test` instead of
silently serving an old UI.

There is no framework and no build step. The look is ink on paper: white and
near-white paper, flat cards with a one-pixel hairline edge, black ink for text
and for the one primary action on a screen. There is no glass anywhere — no
`backdrop-filter`, no blur, no translucency, no drop shadows — and no colour
outside the running-status dot. The logo is a black ring around an ink V. The
pages are built for `color-scheme: light`.

Agents are drawn, not emoji: `faceSVG` in `web/app.js` builds a geometric face
from a seed (circle, squircle, hex, capsule, diamond, triangle, arch, pentagon,
plus a per-seed tilt, eye gap and eye size), filled ink or paper with two eyes.
The seed is the agent's own `#n` face if one was picked in the agent dialog,
otherwise its name and id, so every agent keeps one stable face across the crew
list, the chat bubbles and the Mika room. The gallery cards use the same idea
with the model's initial.

## Platform notes

The UI layer is portable by construction: `src/http.cpp` speaks BSD sockets and
`select`, with a `winsock2`/`ws2_32` shim under `#ifdef _WIN32`, and `studio.cpp`
picks `HOME` or `USERPROFILE` for the state directory. Nothing in `web/` is
platform specific.

The rest of the runtime is not ported yet: `src/vic.cpp` and `src/convert.cpp`
`mmap` the file, `ax_gpu.cpp`/`ax_npu.cpp` `dlopen` plugins, and `ax.cpp`/`main.cpp`
read `/proc`. So today the binary builds and runs on Linux and macOS; a Windows
build needs those shims first (tracked in the roadmap). The test suite runs the
server end-to-end on an ephemeral port, so the API is exercised on every
`make test`.
