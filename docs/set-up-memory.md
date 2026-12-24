# Set up persona memory

<!-- agent-hint
covers: three setup tasks with persona files, commands and fixes for common problems
source: ovos_memory_plugins/entity.py, ovos_memory_plugins/lexical.py, ovos_memory_plugins/local_rag.py, ovos_memory_plugins/base.py
generated: no
verify: python3 docs/check_examples.py
see: overview.md, entity.md, lexical.md
-->

This page gives the setup for three tasks:

- [Keep facts about the user after a restart](#keep-facts-about-the-user-after-a-restart)
- [Give each person a separate memory](#give-each-person-a-separate-memory)
- [Answer from your own documents](#answer-from-your-own-documents)

The tasks use `ovos-persona-server` and an OpenAI-compatible chat server.
The examples use `http://localhost:8080/v1` and `YOUR_MODEL`. Change both to your own values.

```bash
uv pip install --prerelease=allow "ovos-persona-server>=0.13.0a1" "ovos-openai-plugin>=2.0.12a1" ovos-memory-plugins
```

These features are in prereleases of the three packages.
The flag lets uv select prereleases for all packages.

The server uses the memory plugin only when `CHAT_MEMORY` is `transparent`. The default is `off`.
The `user` field of a request is then the session id. A request without `user` uses the session `default`.
The server does not check the `user` value, so use this setup only with clients that you trust.

---

## Keep facts about the user after a restart

The `entity` backend asks the chat model for facts about the user after each exchange.
It writes the facts to a JSON file.

1. Save the persona as `assistant.json`:

    ```json
    {
      "name": "assistant",
      "handlers": ["ovos-chat-openai-plugin"],
      "ovos-chat-openai-plugin": {
        "api_url": "http://localhost:8080/v1",
        "model": "YOUR_MODEL",
        "allow_system_prompts": true
      },
      "memory_module": "ovos-memory-plugin-entity",
      "ovos-memory-plugin-entity": {
        "api_url": "http://localhost:8080/v1",
        "model": "YOUR_MODEL",
        "db_path": "~/.local/share/ovos/assistant_facts.json"
      }
    }
    ```

2. Start the server:

    ```bash
    CHAT_MEMORY=transparent ovos-persona-server --persona assistant.json --host 127.0.0.1 --port 8337
    ```

3. In a second terminal, define a command that sends one message as one user:

    ```bash
    ask() {
      curl -s localhost:8337/openai/v1/chat/completions \
        -H 'content-type: application/json' \
        -d "{\"model\":\"assistant\",\"user\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"$2\"}]}" |
        python3 -c 'import sys,json; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
    }
    ask alice "My cat is called Pixel and I live in Lisbon."
    ```

4. Stop the server and start it again with the command of step 2.

The file `assistant_facts.json` is one JSON object. Each key is a session id, and each value holds a `facts` list.
To see the context that a user gets, run this script:

```python
from ovos_memory_plugins.entity import EntityMemory

mem = EntityMemory(config={"db_path": "~/.local/share/ovos/assistant_facts.json"})
for user in ("alice", "bob"):
    context = mem.build_conversation_context("What is my cat called?", user)
    print(user, [(m.role.value, m.content) for m in context])
```

The context of `alice` has a `system` message with the facts that the model extracted for her.
The context of `bob` has none of them. The result changes with the chat model.

The `entity` backend keeps no conversation history. To keep the last messages too, use it in a
[composite](entity.md#facts-and-history-together).

| Problem | Cause | Fix |
|---|---|---|
| The persona forgets after a restart | `CHAT_MEMORY` is not `transparent` | Start the server with `CHAT_MEMORY=transparent` |
| The log says `dropped 1 system message(s)` | `allow_system_prompts` is off | Set it to `true` |
| The log says that extraction was skipped | The request took longer than `request_timeout`, or the server refused it | Increase `request_timeout`, or check the server |
| The log says that the reply holds no JSON array | The model did not answer with an array | Use another model, or set `extraction_prompt` |

---

## Give each person a separate memory

Each backend keeps its history for each session. The retrieval backends also search past exchanges,
and by default they search all sessions. Set `scope` to `session` to stop that.

```json
{
  "name": "home",
  "handlers": ["ovos-chat-openai-plugin"],
  "ovos-chat-openai-plugin": {
    "api_url": "http://localhost:8080/v1",
    "model": "YOUR_MODEL",
    "allow_system_prompts": true
  },
  "memory_module": "ovos-memory-plugin-lexical",
  "ovos-memory-plugin-lexical": {
    "db_path": "~/.local/share/ovos/home_memory.db",
    "scope": "session"
  }
}
```

Start the server with `CHAT_MEMORY=transparent`, and send a different `user` value for each person.

This script shows the two scopes without a chat server:

```python
from ovos_plugin_manager.templates.agents import AgentMessage, MessageRole
from ovos_memory_plugins.lexical import LexicalMemory

for scope in ("global", "session"):
    mem = LexicalMemory(config={"db_path": ":memory:", "scope": scope})
    mem.update_history([AgentMessage(MessageRole.USER, "my door code is 4711"),
                        AgentMessage(MessageRole.ASSISTANT, "noted")], "alice")
    print(scope, "bob:", [h.content for h in mem.search("door code", session_id="bob")])
    print(scope, "alice:", [h.content for h in mem.search("door code", session_id="alice")])
    mem.close()
```

With `global`, the search of Bob returns the exchange of Alice. With `session`, it returns an empty list.
The search of Alice returns her exchange in the two cases.

| Problem | Cause | Fix |
|---|---|---|
| One person gets the exchanges of another | `scope` is `global` | Set `scope` to `session` |
| All people share one history | The client sends no `user` value | Send one `user` value for each person |

---

## Answer from your own documents

The `lexical` backend can index your files. It then adds the passages that match each question.

1. Save this script as `index_docs.py`:

    ```python
    import sys
    from ovos_memory_plugins.lexical import LexicalMemory

    mem = LexicalMemory(config={"db_path": sys.argv[1]})
    for path in sys.argv[2:]:
        with open(path, encoding="utf-8") as f:
            mem.store(f.read(), session_id="docs")
    mem.close()
    ```

2. Index your files:

    ```bash
    python3 index_docs.py ~/docs.db bakery.md
    ```

3. Save the persona as `librarian.json`:

    ```json
    {
      "name": "librarian",
      "handlers": ["ovos-chat-openai-plugin"],
      "ovos-chat-openai-plugin": {
        "api_url": "http://localhost:8080/v1",
        "model": "YOUR_MODEL",
        "allow_system_prompts": true
      },
      "memory_module": "ovos-memory-plugin-lexical",
      "ovos-memory-plugin-lexical": {
        "db_path": "~/docs.db",
        "retrieval": {"max_num_results": 3}
      }
    }
    ```

4. Start the server:

    ```bash
    CHAT_MEMORY=transparent ovos-persona-server --persona librarian.json --host 127.0.0.1 --port 8337
    ```

5. Ask a question with words that the document uses. Use the `ask` command of the first task.
   With one persona on the server, the `model` value of the request has no effect.

The script stores each file as one passage, so split a large file before you index it.
A second run adds the same files again.
The persona also stores each exchange in `docs.db`.
Keep the default `scope: global`. With `scope: session`, a user does not find passages of the session `docs`.

| Problem | Cause | Fix |
|---|---|---|
| The answer ignores the document | `allow_system_prompts` is off | Set it to `true` |
| No passage is found | The search matches words, not meaning | Use the words of the document, or [also search by meaning](#also-search-by-meaning) |

### Also search by meaning

A `local-rag` member of a [composite](composite.md) reads only its own vector store.
The files in `docs.db` are not in that store, so index them there too.

1. Install the [`local-rag` extra](local-rag.md).

2. Save this script as `index_docs_rag.py`. `LocalRAGMemory` has no `close` method.

    ```python
    import sys
    from ovos_memory_plugins.local_rag import LocalRAGMemory

    mem = LocalRAGMemory(config={"embeddings_db_config": {"path": sys.argv[1]}})
    for path in sys.argv[2:]:
        with open(path, encoding="utf-8") as f:
            mem.store(f.read(), session_id="docs")
    ```

3. Index all your files in one run. A second run [replaces stored passages](local-rag.md#limit-a-restart-replaces-old-passages).

    ```bash
    python3 index_docs_rag.py ~/docs_rag_db bakery.md
    ```

4. In `librarian.json`, use a [composite](composite.md#persona-block) with a `lexical` member and a `local-rag` member.
   Give the `lexical` member the `db_path` `~/docs.db`.
   Give the `local-rag` member an `embeddings_db_config` with the absolute `path` of `docs_rag_db`.

---
[Home](index.md) · [Overview →](overview.md)
