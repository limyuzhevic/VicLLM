# Vic Studio: the OpenAI-compatible API

Vic Studio serves the model you loaded over an API that OpenAI clients already
know. Anything that takes a `base_url` and an `api_key` works: the `openai`
Python and Node SDKs, LangChain, LlamaIndex, the `llm` CLI, `curl`.

The base URL is `http://127.0.0.1:<port>/v1`. The port is the one `vic ui`
printed, 12000 by default. Every request needs a key.

![API tab](ui/api.png)

## Keys

Open the **API** tab in Studio, or press the key button in the sidebar. The tab
shows the base URL, the keys on this machine, and a `curl` example.

* **Create key** asks for a name and returns the full secret once. It looks like
  `sk-vic-4f7c0a1e...`. Copy it then: the server keeps only its SHA-256.
* Each row can be **renamed** (edit the name in place), **disabled** (kept, but
  every call fails with 401), and **revoked** (deleted).
* The list shows the prefix, the number of calls and when the key was last used.

Keys live in `<studio home>/keys.json`, `~/.vic/studio/keys.json` by default.
The file holds `sha256(secret)` and metadata, never the secret itself, so a copy
of it does not let anyone call the API. Delete the file to start over.

Requests authenticate with either header:

```
Authorization: Bearer sk-vic-...
x-api-key: sk-vic-...
```

Keys are per-machine, not per-conversation. Any key works for every route.

## Routes

| Route | Method | What it does |
| --- | --- | --- |
| `/v1/models` | GET | the loaded model as `{"object":"list","data":[{"id":...}]}` |
| `/v1/chat/completions` | POST | chat completion, `stream: true` for SSE |
| `/v1/completions` | POST | raw prompt completion |

Fields honoured on a completion request: `model` (the id from `/v1/models`, or
`vic`), `messages` (`role` + `content`, string or multipart text), `prompt` for
`/v1/completions`, `max_tokens` / `max_completion_tokens`, `temperature`,
`top_p`, `stop` (first entry), `stream`.

Ignored, accepted for compatibility: `n` (always 1), `presence_penalty`,
`frequency_penalty`, `logprobs`, `user`, `response_format`. `seed` is not
honoured: the sampler is seeded per request.

Errors use the OpenAI shape, so existing client error handling keeps working:

```json
{"error": {"message": "...", "type": "invalid_request_error", "param": null, "code": "model_not_found"}}
```

| Status | `code` | When |
| --- | --- | --- |
| 400 | `context_length_exceeded` | the prompt fills the context window |
| 400 | | bad JSON, empty `messages`, empty `prompt` |
| 401 | `invalid_api_key` | missing, unknown, disabled or revoked key |
| 404 | `model_not_found` | `model` is not the loaded one |
| 503 | `model_not_loaded` | no model is running in Studio |

Generation is serialised: one model, one request at a time, like the chat page.

## Examples

```bash
export VIC_API_KEY=sk-vic-...            # the key Studio showed once

curl http://127.0.0.1:12000/v1/models \
  -H "Authorization: Bearer $VIC_API_KEY"

curl http://127.0.0.1:12000/v1/chat/completions \
  -H "Authorization: Bearer $VIC_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{"model":"vic","messages":[{"role":"user","content":"hi"}],"max_tokens":64}'
```

Python, with the official SDK:

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:12000/v1", api_key="sk-vic-...")

stream = client.chat.completions.create(
    model="vic",
    messages=[{"role": "user", "content": "Explain RoPE in one paragraph."}],
    max_tokens=256,
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

Streaming uses server-sent events: `data: {...}` frames with a
`chat.completion.chunk` payload, then `data: [DONE]`.

## Notes

* The server binds to 127.0.0.1 by default. `--host 0.0.0.0` exposes it on the
  network; the keys are then the only thing between callers and the model, so
  use TLS in front (a reverse proxy) if the network is not trusted.
* While bound to loopback, requests carry a host check that rejects foreign
  `Host` headers, which blocks DNS-rebinding pages from calling the API.
* The key list is part of the local API (`GET/POST /api/keys`,
  `PATCH/DELETE /api/keys/<id>`). It is not itself protected by a key: it is the
  admin surface, and it is bound to the same loopback interface as the UI.
