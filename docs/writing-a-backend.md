# Write a memory backend

<!-- agent-hint
covers: how to subclass BaseRetrievalMemory or AgentContextManager, register the class and test it
source: ovos_memory_plugins/base.py, ovos_memory_plugins/common.py, ovos_memory_plugins/composite.py
generated: no
verify: python3 docs/check_examples.py
see: overview.md, composite.md
-->

This page shows the two ways to write a memory backend:

- For a backend that stores items and searches them, subclass `BaseRetrievalMemory`.
- For any other backend, subclass `AgentContextManager` from `ovos-plugin-manager`.

The [overview](overview.md#the-contract) describes the three methods that each backend has.

## A retrieval backend

Implement `_store_document` and `_query_backend`.

```python
from typing import Any, Dict, List

from ovos_memory_plugins.base import BaseRetrievalMemory
from ovos_memory_plugins.common import MemoryHit


class WordMemory(BaseRetrievalMemory):
    """Toy retriever: ranks past exchanges by the number of shared words."""

    def __init__(self, config=None):
        super().__init__(config)
        self._docs: Dict[str, tuple] = {}

    def _store_document(self, doc_id: str, text: str, session_id: str,
                        metadata: Dict[str, Any]) -> None:
        self._docs[doc_id] = (session_id, text)

    def _query_backend(self, query: str, top_k: int) -> List[MemoryHit]:
        words = set(query.lower().split())
        hits = [MemoryHit(content=text, source=doc_id,
                          score=float(len(words & set(text.lower().split()))),
                          metadata={"session_id": session_id})
                for doc_id, (session_id, text) in self._docs.items()]
        hits = [h for h in hits if h.score > 0]
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]
```

Set `session_id` in the metadata of each hit. The `scope: session` filter reads it.

The base class gives you the rest:

- `update_history` pairs each assistant message with the user message before it, and stores the pair.
- `search(query, session_id, top_k)` calls `_query_backend`, then applies `scope`, `min_score` and the limit.
  It applies `scope` only when the caller gives a `session_id`.
- `build_conversation_context` runs the search and places the hits as `inject_mode` says.
- A storage error or a search error goes to the log and does not stop the turn.

Read your own keys from `self.config` in `__init__`.
A backend with `search()` can be a member of the [composite](composite.md).

## Another backend

Implement the three methods.

```python
from ovos_plugin_manager.templates.agents import (
    AgentContextManager, AgentMessage, MessageRole,
)


class StickyNoteMemory(AgentContextManager):
    """Keeps each user message that holds the word 'remember'."""

    def __init__(self, config=None):
        super().__init__(config)
        self._notes: dict = {}

    def get_history(self, session_id):
        return []

    def update_history(self, new_messages, session_id):
        for m in new_messages:
            if m.role == MessageRole.USER and "remember" in m.content.lower():
                self._notes.setdefault(session_id, []).append(m.content)

    def build_conversation_context(self, utterance, session_id):
        messages = []
        if self.system_prompt:
            messages.append(AgentMessage(MessageRole.SYSTEM, self.system_prompt))
        notes = self._notes.get(session_id, [])
        if notes:
            messages.append(AgentMessage(
                MessageRole.SYSTEM, "Notes:\n" + "\n".join(f"- {n}" for n in notes)))
        messages.append(AgentMessage(MessageRole.USER, utterance))
        return messages
```

In a composite, the `system` messages of this backend go into the context.

## The `MemoryHit` type

```python
from ovos_memory_plugins.common import MemoryHit

hit = MemoryHit(content="...", source="doc-42", score=0.87, metadata={"session_id": "s1"})
```

`content` is the recalled text and `source` is its id. `score` has the scale of your backend.
`metadata` is a free dictionary.

## Register the class

Add the class to the `opm.agents.memory` entry point group in your `pyproject.toml`:

```toml
[project.entry-points."opm.agents.memory"]
my-word-memory = "my_package.memory:WordMemory"
```

After you install the package, select the backend in a persona:

```json
{
  "memory_module": "my-word-memory",
  "my-word-memory": {"system_prompt": "You are a helpful assistant."}
}
```

## Test it

Make an instance, record an exchange and check the context of another session, which has no history:

```python
from ovos_plugin_manager.templates.agents import AgentMessage, MessageRole


def test_recall():
    mem = WordMemory(config={"retrieval": {"max_num_results": 3}})
    mem.update_history([
        AgentMessage(MessageRole.USER, "my favourite colour is teal"),
        AgentMessage(MessageRole.ASSISTANT, "noted"),
    ], "s1")
    context = mem.build_conversation_context("what colour did I like", "s2")
    assert context[-1].role == MessageRole.USER
    assert any("teal" in m.content for m in context)
```

For tests without a model or a disk store, `LocalRAGMemory` accepts stub objects in the `_embedder`
and `_db` keys. `LexicalMemory` accepts in `_con` an open SQLite connection that has the FTS5 table.

---
[← Composite](composite.md) · [Home](index.md)
