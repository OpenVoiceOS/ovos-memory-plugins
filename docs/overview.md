# Memory plugins overview

<!-- agent-hint
covers: the memory contract, the choice of a backend, the keys and inject modes of the retrieval backends, recall scope, storage
source: ovos_memory_plugins/base.py, ovos_memory_plugins/persistence.py
generated: no
verify: python3 docs/check_examples.py
see: set-up-memory.md, composite.md
-->

This page explains what a memory plugin does and how to choose one.
It also lists the keys that the retrieval backends share.

## The contract

A memory plugin is an `AgentContextManager` from `ovos-plugin-manager`.
The persona owns the chat engine. The plugin owns the conversation state and builds the messages for the chat engine.
Each backend has these three methods:

```python
get_history(session_id) -> List[AgentMessage]
update_history(new_messages, session_id) -> None
build_conversation_context(utterance, session_id) -> List[AgentMessage]
```

```mermaid
flowchart LR
    U[Utterance and session id] --> B[build_conversation_context]
    B --> C[Chat engine]
    C --> A[Answer]
    A --> R[update_history]
    R -->|used by the next turn| B
```

The last message of the context is the current user utterance.
The messages before it hold the system prompt, the recalled context and the history, as the backend provides them.

A persona with no `memory_module` uses the default plugin of `ovos-persona`, `ovos-agents-short-term-memory-plugin`.
A persona selects one backend. The [composite](composite.md) backend combines several.

## Choose a backend

| Backend | It recalls | Server it calls | Where it keeps data |
|---|---|---|---|
| [recency](recency.md) | the last messages | none | RAM, or a JSON file |
| [lexical](lexical.md) | exchanges that share words with the utterance | none | a SQLite file |
| [local-rag](local-rag.md) | exchanges close in meaning to the utterance | none | a vector store |
| [longterm](longterm.md) | a summary and the last exchanges | a chat server | a JSON or SQLite file |
| [entity](entity.md) | facts about the user | a chat server | a JSON file, or RAM |
| [composite](composite.md) | what its members recall | what its members call | what its members keep |

The `local-rag` backend downloads an embeddings model on its first use.

## Retrieval backends

The `lexical` and `local-rag` backends are retrieval backends. They store each exchange as one `Q: ... A: ...` passage.
Before each answer, they search the passages and add the hits to the context.
The `composite` backend uses the same keys to present the hits of its members.

| Key | Default | Effect |
|---|---|---|
| `retrieval.max_num_results` | `5` | The maximum number of passages for each answer |
| `retrieval.min_score` | `null` | Drop hits with a lower score. `null` keeps all hits |
| `retrieval.query_mode` | `utterance` | `history` adds earlier user messages to the search query |
| `retrieval.query_history_turns` | `3` | The number of earlier user messages that `history` adds |
| `context.header` | see below | The text before the passages |
| `context.chunk_prefix` | `- ` | The text before each passage |
| `context.chunk_separator` | `\n\n` | The text between two passages |
| `context.include_sources` | `false` | Write the id of each passage in front of it |
| `context.tool_name` | `search_memory` | The tool name in the `tool` inject mode |
| `inject_mode` | `system` | Where the passages go in the messages |
| `system_prompt` | `""` | The system prompt of the persona |
| `system_prompt_template` | see below | The template of the `system_prompt` inject mode |
| `user_template` | see below | The template of the `user` inject mode |
| `max_history` | `10` | The number of messages kept for each session. `0` keeps all |
| `scope` | `global` | Which sessions a search reads |

The default `context.header`:

```text
Use the following recalled context to answer the user's question. If the answer is not in the context, rely on the conversation instead.
```

The default `system_prompt_template`, with `\n` for a line break:

```text
{system}\n\n{header}\n\nContext:\n{context}
```

The default `user_template`:

```text
{header}\n\nContext:\n{context}\n\nQuestion: {utterance}
```

In your own template, write a literal brace as `{{` or `}}`.

The history of a retrieval backend is in RAM, so it is empty after a restart. The stored passages are on disk.

## Inject modes

| `inject_mode` | Where the passages go |
|---|---|
| `system` | A separate `system` message, after the system prompt |
| `developer` | A separate `developer` message |
| `system_prompt` | One `system` message that holds the system prompt and the passages |
| `user` | The last user message, together with the utterance |
| `tool` | An assistant tool call and its `tool` result, before the user message |

An unknown value raises `ValueError`. Then `ovos-persona` does not load the persona.
The `tool` mode needs a chat engine that reads tool messages.

## Recall scope

The retrieval backends store the passages of all sessions in one index.

| `scope` | A search returns | Use it when |
|---|---|---|
| `global` | passages from all sessions | one person uses the memory, or all sessions read the same documents |
| `session` | only passages of the session that asks | several people share the memory |

With `global`, one user can receive the past exchanges of another user as context.
With `session`, the backend asks the store for four times the number of results and keeps those of the caller.
As a result, a search can return fewer passages than `max_num_results`.

The `recency`, `longterm` and `entity` backends keep their data for each session, and do not read `scope`.

A retrieval backend also stores the conversation of each user. It has no read-only mode.
For shared documents that users must not add to, use the `ovos-openai-rag-memory-plugin` of `ovos-openai-plugin`.
It searches a vector store on `ovos-persona-server`.

## Storage

The default files of `lexical`, `longterm` and `entity` are in `$XDG_DATA_HOME/ovos/`.
Without `XDG_DATA_HOME`, the base is `~/.local/share`.
The [local RAG](local-rag.md) store has its own default path.
No default path depends on the persona name.
When two personas use the same backend, give each one its own path or collection.

## Chat engine and system messages

Summaries and facts arrive as `system` messages. Recalled passages arrive as a `system` message in the default mode.
`ovos-chat-openai-plugin` removes system messages unless `allow_system_prompts` is `true`, and logs a warning that starts like this:

```text
dropped 1 system message(s) before the request: 'allow_system_prompts' is off.
```

Set `allow_system_prompts` to `true` in the chat engine block.
For a retrieval memory, you can set `inject_mode` to `user` as an alternative.
Then move the `system_prompt` of the memory block to the chat engine block.

## Language of the built-in prompts

The built-in headers and prompts are in English. The package has no locale files.
You can change the retrieval templates, `context.header`, `facts_header` and `extraction_prompt`.
The summary prompt and the summary heading of `longterm` are fixed.

---
[← Set up memory](set-up-memory.md) · [Home](index.md) · [Recency →](recency.md)
