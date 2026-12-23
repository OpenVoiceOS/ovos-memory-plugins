# OVOS memory plugins: documentation

<!-- agent-hint
covers: the reading order of the documentation pages
source: docs/
generated: no
verify: python3 docs/check_examples.py
see: ../README.md
-->

Give a persona one of six memory backends, from a window of recent messages to recall by meaning.

The [README](../README.md#install) gives the install commands and a first persona file.

| Page | What you get there |
|---|---|
| [Set up persona memory](set-up-memory.md) | Three tasks with the persona file and the commands for each |
| [Overview](overview.md) | How memory works, how to choose a backend, the shared keys |
| [Recency](recency.md) | The sliding window of messages and its keys |
| [Lexical](lexical.md) | Keyword recall in SQLite, its keys and its ranking |
| [Local RAG](local-rag.md) | Recall by meaning, the model, the store and its limits |
| [Long-term](longterm.md) | When the plugin summarizes, and what it keeps |
| [Entity](entity.md) | How the plugin extracts and stores facts about the user |
| [Composite](composite.md) | Several backends in one slot, and the fusion modes |
| [Write a backend](writing-a-backend.md) | A retrieval backend, another kind of backend, and how to register it |

The [`examples/`](../examples/) folder has persona files and demo scripts.
