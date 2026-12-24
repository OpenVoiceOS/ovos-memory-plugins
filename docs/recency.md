# `ovos-memory-plugin-recency`: the last messages

<!-- agent-hint
covers: the keys, the window and the persistence of RecencyMemory
source: ovos_memory_plugins/recency.py
generated: no
verify: python3 docs/check_examples.py
see: overview.md, composite.md
-->

`RecencyMemory` keeps the last messages of each session.
It uses no model and no server. Use it for plain short-term context, or for the history of a [composite](composite.md).

## Persona block

```json
{
  "memory_module": "ovos-memory-plugin-recency",
  "ovos-memory-plugin-recency": {
    "max_history": 8,
    "max_age": 1800,
    "system_prompt": "You are a helpful assistant."
  }
}
```

## Keys

| Key | Default | Effect |
|---|---|---|
| `max_history` | `10` | The number of messages kept for each session. `0` keeps all |
| `max_age` | `null` | When set, drop messages that are older than this number of seconds |
| `db_path` | `null` | A JSON file. When set, the messages stay after a restart |
| `system_prompt` | `""` | The system prompt of the persona |

One exchange is two messages.

## What the context holds

The context holds the system prompt, the messages of the window, and the current user message.
The plugin removes user messages at the end of the window that have no answer.

The JSON file keeps the time, the role and the text of each message. It does not keep tool call data.

---
[← Overview](overview.md) · [Home](index.md) · [Lexical →](lexical.md)
