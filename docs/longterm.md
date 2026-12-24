# `ovos-memory-plugin-longterm`: rolling summary

<!-- agent-hint
covers: the keys, the summary step and the storage of LongTermMemory
source: ovos_memory_plugins/longterm.py, ovos_memory_plugins/_llm.py
generated: no
verify: python3 docs/check_examples.py
see: overview.md, entity.md
-->

`LongTermMemory` keeps a summary of each session and the last exchanges word for word.
Use it when the gist of a long conversation is enough. A summary can lose details.

## Persona block

```json
{
  "memory_module": "ovos-memory-plugin-longterm",
  "ovos-memory-plugin-longterm": {
    "api_url": "http://localhost:8000/v1",
    "summarize_every": 8,
    "recent_window": 4,
    "backend": "sqlite",
    "system_prompt": "You are a helpful assistant."
  }
}
```

## Keys

| Key | Default | Effect |
|---|---|---|
| `api_url` | `http://localhost:8000/v1` | The base URL of an OpenAI-compatible server |
| `model` | `""` | The model name. When empty, the plugin takes the first model of `/models` |
| `summarize_every` | `6` | The number of exchanges before a summary step |
| `recent_window` | `4` | The number of exchanges kept word for word after a summary step |
| `max_summary_tokens` | `256` | The `max_tokens` value of the summary request |
| `request_timeout` | `30` | The HTTP timeout of the summary request, in seconds |
| `backend` | `json` | `sqlite` uses SQLite. All other values use a JSON file |
| `db_path` | `$XDG_DATA_HOME/ovos/longterm_memory.json` | The storage file. With `sqlite`, the default name ends in `.db` |
| `system_prompt` | `""` | The system prompt of the persona |

The plugin sends no API key, so the server must accept requests without one.

## The summary step

The plugin counts one exchange for each assistant message.
When the count reaches `summarize_every`, it sends the previous summary and the older messages to the server.
The last `recent_window` exchanges do not go. The reply replaces the summary, and the count starts again.
When there are no older messages, the count starts again without a request.

The summary step runs inside `update_history`, so a slow server delays the end of the turn.
When the request fails, the plugin logs an error and keeps the messages. The next exchange sends the request again.

## What the context holds

The context holds a `system` message, the recent messages and the current user message.
The `system` message holds the system prompt and the summary, after the heading `[Conversation summary so far]`.
With no system prompt and no summary, the context has no `system` message.

The plugin compares the last stored message with the first message of each update.
When both are user messages, it drops the stored one, because it has no answer.
When both are assistant messages, it joins them.

The file keeps the summary, the recent messages and the count for each session.

---
[← Local RAG](local-rag.md) · [Home](index.md) · [Entity →](entity.md)
