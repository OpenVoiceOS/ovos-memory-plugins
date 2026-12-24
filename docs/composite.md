# `ovos-memory-plugin-composite`: several backends together

<!-- agent-hint
covers: the keys, the member handling and the fusion modes of CompositeMemory
source: ovos_memory_plugins/composite.py, ovos_memory_plugins/common.py
generated: no
verify: python3 docs/check_examples.py
see: overview.md, writing-a-backend.md
-->

`CompositeMemory` loads several memory plugins and builds one context from them.
It stores nothing itself.

```mermaid
flowchart LR
    U[Utterance] --> R[Members with search]
    U --> P[Other members]
    U --> H[History of the primary member]
    R --> F[Fusion] --> C[Context]
    P -->|system messages| C
    H --> C
```

## What each member gives

- A member with a `search()` method, such as `lexical` or `local-rag`, gives hits.
  The composite merges the hits of these members into one list. Its own `inject_mode` sets where the list goes.
- A member without `search()`, such as `longterm`, `entity` or `recency`, gives its first `system` or
  `developer` messages. A `recency` member gives one only when its `system_prompt` is set.
- The `primary` member gives the history. An `entity` member as `primary` gives no history.
- `update_history` goes to all members.

The composite skips a member that does not load, and logs a member call that fails.
With no member, the context holds only the system prompt of the composite and the user message.

## Persona block

```json
{
  "memory_module": "ovos-memory-plugin-composite",
  "ovos-memory-plugin-composite": {
    "members": [
      {"module": "ovos-memory-plugin-local-rag", "weight": 1.0,
       "config": {"embeddings_db_config": {"path": "/home/me/.local/share/ovos/local_rag_db"}}},
      {"module": "ovos-memory-plugin-lexical", "weight": 1.0,
       "config": {"db_path": "~/.local/share/ovos/lexical_memory.db"}},
      {"module": "ovos-memory-plugin-entity",
       "config": {"api_url": "http://localhost:8000/v1"}}
    ],
    "primary": "ovos-memory-plugin-local-rag",
    "fusion": "rrf",
    "max_num_results": 5,
    "system_prompt": "You are a helpful assistant."
  }
}
```

A member is an object with `module`, `config` and `weight`, or only the plugin name as a string.
Each member gets only its own `config` block.
Give each member its own file or collection.

## Keys

| Key | Default | Effect |
|---|---|---|
| `members` | `[]` | The list of members, in order |
| `primary` | `null` | The plugin name of the member that gives the history. With `null`, the first member |
| `fusion` | `rrf` | The fusion mode |
| `rrf_k` | `60` | The constant of the `rrf` mode |
| `max_num_results` | `retrieval.max_num_results`, so `5` | The number of hits after fusion |
| `member_fetch_k` | `2 * max_num_results` | The number of hits that each member returns before fusion |
| `dedup` | `true` | Remove equal passages in the `merge` and `interleave` modes |

The composite also reads `inject_mode`, `context`, the templates, `system_prompt`,
`retrieval.query_mode`, `retrieval.query_history_turns` and `scope`.
The [overview](overview.md#retrieval-backends) describes them.

- A `scope` on the composite applies to each member that sets no `scope`.
- `retrieval.min_score` on the composite has no effect. Set it in the `config` block of a member.
- `inject_mode` moves only the merged hits. The messages of the other members stay `system` messages.

## Fusion modes

| Mode | Order of the merged list |
|---|---|
| `rrf` | By the sum of `weight / (rrf_k + rank)` over the members |
| `weighted` | By the sum of `weight` times the score, after each list is scaled to the range 0 to 1 |
| `merge` | By raw score |
| `priority` | The hits of the first member that has hits |
| `interleave` | The first hit of each member, then the second hit of each member, and so on |

The `rrf` mode uses the rank of a hit and not its score.
The scores of two backends have different scales, so `rrf` is the default.
The `merge` mode compares the raw scores, so use it only for members with the same scale.

The `rrf` and `weighted` modes join equal passages. The `weight` key has an effect only in these two modes.

The script [`examples/demo_composite.py`](../examples/demo_composite.py) prints the result of each mode.

---
[← Entity](entity.md) · [Home](index.md) · [Write a backend →](writing-a-backend.md)
