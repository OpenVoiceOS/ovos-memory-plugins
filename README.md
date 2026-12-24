# ovos-memory-plugins

<!-- agent-hint
covers: what the package does, install, persona configuration, one Python example and the page table
source: pyproject.toml, ovos_memory_plugins/
generated: no
verify: python3 docs/check_examples.py
see: docs/index.md
-->

[![License: Apache 2.0](https://img.shields.io/badge/License-Apache%202.0-blue.svg)](https://opensource.org/licenses/Apache-2.0)
[![PyPI](https://img.shields.io/pypi/v/ovos-memory-plugins.svg)](https://pypi.org/project/ovos-memory-plugins/)
[![Build](https://github.com/OpenVoiceOS/ovos-memory-plugins/actions/workflows/build-tests.yml/badge.svg)](https://github.com/OpenVoiceOS/ovos-memory-plugins/actions/workflows/build-tests.yml)

This [OpenVoiceOS](https://openvoiceos.org) plugin package gives a persona a memory.
A memory plugin receives each exchange after the answer. Before the next answer, it builds the messages that the chat model reads.
The package has six backends in the `opm.agents.memory` entry point group.

| Backend (`memory_module`) | What it keeps | What it needs |
|---|---|---|
| [`ovos-memory-plugin-recency`](docs/recency.md) | the last messages of each session | nothing more |
| [`ovos-memory-plugin-lexical`](docs/lexical.md) | past exchanges, found by keyword (SQLite FTS5) | nothing more |
| [`ovos-memory-plugin-local-rag`](docs/local-rag.md) | past exchanges, found by meaning (embeddings) | the `local-rag` extra |
| [`ovos-memory-plugin-longterm`](docs/longterm.md) | a summary of each session and the last exchanges | a chat server |
| [`ovos-memory-plugin-entity`](docs/entity.md) | facts about the user | a chat server |
| [`ovos-memory-plugin-composite`](docs/composite.md) | several of the backends above together | what its members need |

The `longterm` and `entity` backends send conversation text to the server in their `api_url`.
The default is `http://localhost:8000/v1`.

## Install

```bash
uv pip install --prerelease=allow ovos-memory-plugins
```

All releases of this package on PyPI are prereleases.
The package also needs a prerelease of `ovos-plugin-manager`.
The flag lets uv select prereleases for all packages.

Install the package in the environment that runs the persona.
`ovos-persona` gives the persona config block to the memory plugin from version `0.9.0a6`, which is a prerelease:

```bash
uv pip install --prerelease=allow "ovos-persona>=0.9.0a6" ovos-memory-plugins
```

The `local-rag` backend needs an embeddings plugin and a vector store. The extra installs both:

```bash
uv pip install --prerelease=allow "ovos-memory-plugins[local-rag]"
```

## Configuration

The memory settings are in the persona file, not in `mycroft.conf`.
Save this file as `~/.config/ovos_persona/MyAssistant.json`. Then restart OpenVoiceOS.

```json
{
  "name": "MyAssistant",
  "handlers": ["ovos-chat-openai-plugin"],
  "ovos-chat-openai-plugin": {
    "api_url": "http://localhost:8080/v1",
    "allow_system_prompts": true
  },
  "memory_module": "ovos-memory-plugin-recency",
  "ovos-memory-plugin-recency": {
    "max_history": 10,
    "system_prompt": "You are a helpful assistant."
  }
}
```

| Persona key | Effect |
|---|---|
| `memory_module` | Selects the backend by its entry point name |
| the block with the same name | Configures the backend. Each backend page lists its keys |

Change `api_url` to the address of your chat server.
Without a `model` value, the chat plugin asks for `gpt-4o-mini`, so add the value that your server needs.
Keep `allow_system_prompts` set to `true`.
Without it, `ovos-chat-openai-plugin` removes system messages.
Summaries, facts and recalled passages arrive as system messages.

## Example

This script uses a backend without a persona and without a chat server:

```python
from ovos_plugin_manager.templates.agents import AgentMessage, MessageRole
from ovos_memory_plugins.lexical import LexicalMemory

mem = LexicalMemory(config={"db_path": ":memory:"})
mem.update_history([AgentMessage(MessageRole.USER, "the secret word is marmalade"),
                    AgentMessage(MessageRole.ASSISTANT, "noted")], "monday")

for message in mem.build_conversation_context("what is the secret word", "tuesday"):
    print(message.role.value, message.content)
```

The context has a `system` message with the stored exchange, then the current user message.
The session `tuesday` receives the exchange of the session `monday`, because the default `scope` is `global`.
Set [`scope`](docs/overview.md#recall-scope) to `session` when several people share the memory.

The [`examples/`](examples/) folder has persona files and demo scripts.

## Documentation

| Page | What you get there |
|---|---|
| [Set up persona memory](docs/set-up-memory.md) | Three tasks: keep facts after a restart, separate the users, answer from your documents |
| [Overview](docs/overview.md) | How to choose a backend, and the keys that the retrieval backends share |
| [Recency](docs/recency.md) | The sliding window of messages |
| [Lexical](docs/lexical.md) | Keyword recall in SQLite |
| [Local RAG](docs/local-rag.md) | Recall by meaning with local embeddings |
| [Long-term](docs/longterm.md) | The rolling summary |
| [Entity](docs/entity.md) | Facts about the user |
| [Composite](docs/composite.md) | Several backends together, and the fusion modes |
| [Write a backend](docs/writing-a-backend.md) | The class to subclass and how to register it |
| [OVOS technical manual: persona memory](https://openvoiceos.github.io/beta-technical-manual/persona-memory/) | How memory plugins fit into OpenVoiceOS personas |

## Credits

Developed by [TigreGótico](https://tigregotico.pt) for
[OpenVoiceOS](https://openvoiceos.org).

[![NGI0 Commons Fund](./ngi.png)](https://nlnet.nl/project/OpenVoiceOS)

This project was funded through the [NGI0 Commons Fund](https://nlnet.nl/commonsfund),
a fund established by [NLnet](https://nlnet.nl) with financial support from the
European Commission's [Next Generation Internet](https://ngi.eu) programme, under
the aegis of [DG Communications Networks, Content and Technology](https://commission.europa.eu/about-european-commission/departments-and-executive-agencies/communications-networks-content-and-technology_en)
under grant agreement No [101135429](https://cordis.europa.eu/project/id/101135429).

## License

Apache License 2.0. See [LICENSE](./LICENSE).
