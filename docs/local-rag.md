# `ovos-memory-plugin-local-rag`: recall by meaning

<!-- agent-hint
covers: the keys, the default stack, the storage and the limits of LocalRAGMemory
source: ovos_memory_plugins/local_rag.py, ovos_memory_plugins/base.py
generated: no
verify: python3 docs/check_examples.py
see: overview.md, composite.md
-->

`LocalRAGMemory` recalls past exchanges with a meaning close to the utterance.
It loads a text embeddings plugin and a vector store plugin into the process of the persona.

```bash
uv pip install --prerelease=allow "ovos-memory-plugins[local-rag]"
```

All releases of this package on PyPI are prereleases.
It also needs prereleases of `ovos-plugin-manager` and of `ovos-chromadb-embeddings-plugin`.
The flag lets uv select prereleases for all packages.

The extra installs `ovos-gguf-plugin` and `ovos-chromadb-embeddings-plugin`.
On first use, the default embeddings plugin downloads the `labse` GGUF model from Hugging Face.

## How it works

```mermaid
flowchart LR
    E[Exchange] --> V1[Embedding] --> S[(Vector store)]
    U[Utterance] --> V2[Embedding] --> S
    S -->|closest passages| C[Context for the chat engine]
```

## Persona block

```json
{
  "memory_module": "ovos-memory-plugin-local-rag",
  "ovos-memory-plugin-local-rag": {
    "embeddings_db_config": {"path": "/home/me/.local/share/ovos/local_rag_db"},
    "retrieval": {"max_num_results": 4},
    "system_prompt": "You are a helpful assistant."
  }
}
```

Set `embeddings_db_config.path`, and write it as an absolute path.
The plugin gives the block to the vector store unchanged, and does not expand `~`.
Without `path` or `host`, `ovos-chromadb-embeddings-plugin` uses `./chromadb_storage` in the working directory.

## Keys

| Key | Default | Effect |
|---|---|---|
| `embeddings_plugin` | `ovos-gguf-embeddings-plugin` | A plugin of the `opm.embeddings.text` group |
| `embeddings_config` | `{}` | The config of the embeddings plugin |
| `embeddings_db_plugin` | `ovos-chromadb-embeddings-plugin` | A plugin of the `opm.embeddings` group |
| `embeddings_db_config` | `{}` | The config of the vector store plugin |
| `collection` | `ovos_local_rag` | The collection in the vector store |

The plugin also reads the [keys of the retrieval backends](overview.md#retrieval-backends).

## Limit: a restart replaces old passages

The id of a passage is the session id and a counter. The counter starts at 0 in each process.
The default vector store replaces a passage that has the same id.
As a result, after a restart, the next exchanges of a session replace its stored exchanges, the oldest first.
See [pull request #22](https://github.com/OpenVoiceOS/ovos-memory-plugins/pull/22).

Use [lexical](lexical.md) when all exchanges must stay after a restart.

## Score

The plugin reads the number from the vector store as a distance, and sets `score` to `1 - distance`.
With the default store, the score is a cosine similarity, and a higher value is a closer match.
`ovos-qdrant-embeddings-plugin` gives the Qdrant score in that place.
Set `retrieval.min_score` only with a store that returns a distance.

## A different store

You can name another pair of plugins in `embeddings_plugin` and `embeddings_db_plugin`.
`ovos-qdrant-embeddings-plugin` needs `vector_size` in `embeddings_db_config`.

## When a plugin is missing

The plugin loads the two backends on first use. When one does not load, the persona answers without recalled context.
The log then holds `LocalRAGMemory: failed to store document` or `LocalRAGMemory: search failed`.

---
[← Lexical](lexical.md) · [Home](index.md) · [Long-term →](longterm.md)
