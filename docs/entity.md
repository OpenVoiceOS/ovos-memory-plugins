# `ovos-memory-plugin-entity`: facts about the user

<!-- agent-hint
covers: the keys, the extraction step and the fact store of EntityMemory
source: ovos_memory_plugins/entity.py, ovos_memory_plugins/_llm.py
generated: no
verify: python3 docs/check_examples.py
see: overview.md, composite.md
-->

`EntityMemory` keeps facts about the user, such as a name or a preference, and adds them to each turn.
After each exchange, it asks an OpenAI-compatible server for the facts that the user stated.

## Persona block

```json
{
  "memory_module": "ovos-memory-plugin-entity",
  "ovos-memory-plugin-entity": {
    "api_url": "http://localhost:8000/v1",
    "max_facts": 40,
    "system_prompt": "You are a helpful assistant."
  }
}
```

## Keys

| Key | Default | Effect |
|---|---|---|
| `api_url` | `http://localhost:8000/v1` | The base URL of an OpenAI-compatible server |
| `model` | `""` | The model name. When empty, the plugin takes the first model of `/models` |
| `max_facts` | `50` | The number of facts for each session. The oldest go first. `0` sets no limit |
| `max_extract_tokens` | `128` | The `max_tokens` value of the extraction request |
| `request_timeout` | `10` | The HTTP timeout of the extraction request, in seconds |
| `backend` | `json` | `json` writes a file. All other values keep the facts in RAM only |
| `db_path` | `$XDG_DATA_HOME/ovos/entity_memory.json` | The fact file |
| `extraction_prompt` | see below | The prompt of the extraction request |
| `facts_header` | `Known facts about the user:` | The line before the facts |
| `system_prompt` | `""` | The system prompt of the persona |

The plugin sends no API key, so the server must accept requests without one.

## The extraction step

The default `extraction_prompt`, with `\n` for a line break:

```text
Exchange:\n{exchange}\n\nList the durable facts the USER stated about themselves (name, preferences, relationships, location, constraints, goals), as a JSON array of short strings in the user's language, for example ["Name is Bob", "Likes jazz"]. Output only the array. Use [] when the user stated no such fact.
```

Your own prompt must hold `{exchange}` and ask for a JSON array of strings.
Write a literal brace as `{{` or `}}`.

The plugin reads the JSON arrays in the first 16384 characters of the reply and ignores other text.
A reply with no array stores nothing. The plugin does not store the same fact twice, and ignores letter case for this check.

The step runs inside `update_history`, so a slow server delays the end of the turn.
`request_timeout` limits each read, so a server that sends data slowly can take longer.
When `model` is empty, model detection can add up to 10 seconds.
When the request fails, the plugin logs a warning and stores no fact from that exchange.
On a host with no GPU, increase `request_timeout`.

## The fact file

The file is one JSON object. Each key is a session id, and each value holds a `facts` list.
To remove a fact, stop the persona first, then edit the file.

## Facts and history together

The context holds the system prompt, the facts and the current user message. The plugin keeps no conversation history.
To keep the last messages too, use a [composite](composite.md) with `recency` as the `primary` member:

```json
{
  "memory_module": "ovos-memory-plugin-composite",
  "ovos-memory-plugin-composite": {
    "members": [
      {"module": "ovos-memory-plugin-recency"},
      {"module": "ovos-memory-plugin-entity", "config": {"api_url": "http://localhost:8000/v1"}}
    ],
    "primary": "ovos-memory-plugin-recency"
  }
}
```

---
[← Long-term](longterm.md) · [Home](index.md) · [Composite →](composite.md)
