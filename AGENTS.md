# AGENTS.md

`ovos-memory-plugins` is a set of six conversation memory plugins for OVOS personas.
Each one is an `AgentContextManager` in the `opm.agents.memory` entry point group.

## Map

| Path | Content |
|---|---|
| `ovos_memory_plugins/base.py` | `BaseRetrievalMemory`: history, search, scope, inject modes |
| `ovos_memory_plugins/common.py` | `MemoryHit` and the fusion functions |
| `ovos_memory_plugins/persistence.py` | `JsonStore` and `SqliteStore` |
| `ovos_memory_plugins/_llm.py` | The chat client of `longterm` and `entity` |
| `ovos_memory_plugins/recency.py` | `RecencyMemory` |
| `ovos_memory_plugins/lexical.py` | `LexicalMemory` |
| `ovos_memory_plugins/local_rag.py` | `LocalRAGMemory` |
| `ovos_memory_plugins/longterm.py` | `LongTermMemory` |
| `ovos_memory_plugins/entity.py` | `EntityMemory` |
| `ovos_memory_plugins/composite.py` | `CompositeMemory` |
| `tests/` | Unit, contract and end to end tests |
| `examples/` | Persona files and demo scripts |
| `docs/` | User and developer pages, with `index.md` as the start |

## Setup and tests

```bash
uv venv
uv pip install --python .venv/bin/python --prerelease=allow -e ".[test]"
.venv/bin/pytest tests
.venv/bin/mypy ovos_memory_plugins
uvx ruff check
python3 docs/check_examples.py
```

| Command | CI workflow file |
|---|---|
| `pytest tests` with the `test` extra | `.github/workflows/build-tests.yml` |
| coverage of `ovos_memory_plugins` | `.github/workflows/coverage.yml` |
| `mypy ovos_memory_plugins` | `.github/workflows/type-check.yml` |
| `ruff check` | `.github/workflows/lint.yml` |
| plugin entry point check | `.github/workflows/opm-check.yml` |
| license and dependency audit | `.github/workflows/license_check.yml`, `pip_audit.yml` |

No workflow runs `docs/check_examples.py`. Run it after a change to a key, a default or an entry point.
`tests/test_e2e_local_rag.py` downloads an embeddings model.

## Rules that the tests enforce

- The package registers six entry points. `tests/test_contract.py` lists them.
- The last message of a context is the current user utterance, one time.
- History is separate for each session. `entity` returns an empty history.
- Retrieval backends recall across sessions unless `scope` is `session`.
- An unknown `inject_mode`, `scope` or `fusion` value raises `ValueError`.
- A storage error or a search error does not stop the turn.
- The composite does not load itself, and skips a member that does not load.
- Default storage paths follow `XDG_DATA_HOME`, then `~/.local/share`.
- `JsonStore` writes atomically and renames a corrupt file to `<name>.corrupt`.
- Dependency ranges accept `ovos-plugin-manager` 3 (`tests/test_requirements.py`).

## Releases

`.github/workflows/release_workflow.yml` publishes an alpha after a merge to `dev`.
Do not edit `ovos_memory_plugins/version.py`.
