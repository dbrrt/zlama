# Contract: `zlama serve`

A part of the OpenAI chat API. The server listens on 127.0.0.1 unless `--host` says otherwise. It has no password
and no HTTPS. Every connection is closed after one response.

| Address | Answer |
|---------|--------|
| `GET /health` | `{"status":"ok"}`, also while an answer is being calculated |
| `GET /v1/models` | The model that is loaded, named after its file |
| `POST /v1/chat/completions` | An answer, whole or streamed |

## Fields of a request

| Field | Meaning |
|-------|---------|
| `messages` | Required. Roles `system`, `developer` (the same as `system`), `user` and `assistant`. `content` is a text or a list of text parts. The last message must not be from the assistant |
| `stream` | Sends the answer in parts, as server-sent events that end with `[DONE]` |
| `stream_options.include_usage` | Adds the token counts to a streamed answer |
| `max_tokens`, `max_completion_tokens` | Token limit. Without one, the context is the limit |
| `stop` | A text or up to 4 texts that end the answer and are left out of it |
| `temperature`, `top_p`, `top_k`, `min_p`, `seed` | As the options of `generate`, which also set the defaults |

`tools`, `functions`, `response_format` other than text, `logprobs`, `audio`, images, and `n` above 1 are refused.
Other fields, such as `model`, are ignored.

`usage.prompt_tokens_details.cached_tokens` is the part of the prompt that did not have to be processed.
`finish_reason` is `stop` at the end marker or a stop text, and `length` at the token limit or a full context.

## Errors

The body is `{"error":{"message":"…","type":"…"}}`.

| Status | Reason |
|-------:|--------|
| 400 | A field is wrong or not supported, or the messages do not fit in the context |
| 404, 405 | Another address or method |
| 413 | The request is larger than 16 MiB |
| 415 | The `Content-Type` is not `application/json`. This keeps other web sites from using the server |
| 500 | The calculation failed, or there is not enough memory |

The server closes a connection without an answer when 64 are open already.

## Behaviour

- Requests are answered one after the other, in the order in which they arrive.
- An answer stops when its client leaves, which the server notices when it next sends text to it. A whole answer
  that is not streamed is calculated to its end.
- A client that is more than 64 KiB of text behind is given up.
- `--slots <n>` keeps `n` conversations in memory. A request continues the one that shares the longest beginning with
  it. If most of that conversation would be lost, it takes the one that was not used for longest, and copies the
  shared beginning there (on the CPU only).
