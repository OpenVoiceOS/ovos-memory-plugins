# `ovos-memory-plugin-lexical`: keyword recall

<!-- agent-hint
covers: the keys, the search and the storage of LexicalMemory
source: ovos_memory_plugins/lexical.py
generated: no
verify: python3 docs/check_examples.py
see: overview.md, composite.md
-->

`LexicalMemory` recalls past exchanges that share words with the utterance.
It stores them in one SQLite file with an FTS5 full-text index.

It needs no extra Python package and no model. The SQLite of your Python must include FTS5.
Without FTS5, the plugin logs an error and recalls nothing.

## Persona block

```json
{
  "memory_module": "ovos-memory-plugin-lexical",
  "ovos-memory-plugin-lexical": {
    "db_path": "~/.local/share/ovos/lexical_memory.db",
    "retrieval": {"max_num_results": 3}
  }
}
```

## Keys

| Key | Default | Effect |
|---|---|---|
| `db_path` | `$XDG_DATA_HOME/ovos/lexical_memory.db` | The SQLite file. `:memory:` keeps the data in RAM only |
| `table` | `lexical_memory` | The FTS5 table. A character outside `A-Z`, `a-z`, `0-9` and `_` becomes `_`. A name that starts with a digit gets the prefix `t_` |

The plugin also reads the [keys of the retrieval backends](overview.md#retrieval-backends).

## Search

The plugin splits the query into words of letters and digits. A passage matches when it holds one of the words or more.
Common words count too. SQLite ranks the matches with BM25.

The score of a hit is the BM25 value with its sign changed, so a higher score is a better match.
This score is not on the scale of a cosine similarity. Set `retrieval.min_score` for this scale.

Keyword recall finds exact terms such as names and codes.
[Local RAG](local-rag.md) finds text with a related meaning. The [composite](composite.md) combines the two.

---
[← Recency](recency.md) · [Home](index.md) · [Local RAG →](local-rag.md)
