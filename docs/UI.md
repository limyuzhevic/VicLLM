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

**Models page.** Every `.vic` in the registry is a card with its quantiser, size,
parameter count and dimensions. `Run` loads it (progress in the corner toast,
then the card is highlighted as the active model) and `Remove` drops it from the
registry without touching the file.

![Models](ui/models.png)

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

## HTTP API

The UI is a thin client over a small JSON API, so scripts can use it too.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | `/api/state` | models, chats, jobs, active model, engine info |
| `GET` / `POST` | `/api/models` | list models / add one (`{"path": "..."}`) |
| `POST` | `/api/models/{id}/activate` | load a model (`202`, job progress in `/api/state`) |
| `POST` | `/api/models/{id}/remove` | unregister (file stays on disk) |
| `GET` / `POST` | `/api/chats` | list chats / create one |
| `GET` / `PATCH` / `DELETE` | `/api/chats/{id}` | read, rename, delete a chat |
| `POST` | `/api/chat` | stream a reply as server-sent events |
| `POST` | `/api/chat/stop` | stop the generation in flight |
| `GET` / `POST` | `/api/keys` | list keys / create one (returns the secret once) |
| `PATCH` / `DELETE` | `/api/keys/{id}` | rename or enable/disable, revoke |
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
```

Delete the folder to reset the UI. `--home` moves it.

## How the UI is built

`web/index.html`, `web/app.css`, `web/app.js` and `web/logo.svg` are the source of
truth. `tools/embed_assets.py` (run by `make assets`) turns them into raw string
literals in `src/ui_assets.cpp`, which is committed so a normal `make` never
needs Python. The test suite compares the embedded copy with the files on disk,
so editing `web/` without running `make assets` fails `make test` instead of
silently serving an old UI.

There is no framework and no build step. The look is "liquid glass": backdrop
blurred surfaces with specular edges over a slow-drifting aurora, an orange
accent on the agent page, and the logo as a floating lit orb with an orbiting
ring. Everything degrades to opaque panels when `backdrop-filter` is missing.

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
