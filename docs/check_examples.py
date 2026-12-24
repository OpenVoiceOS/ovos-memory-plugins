#!/usr/bin/env python3
"""Compare the tables and code blocks of README.md and docs/ with the source.

Reads the source files as text and AST. It imports no module of the package.
Exits 1 on a difference.
"""
import ast
import json
import re
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PKG = ROOT / "ovos_memory_plugins"
PREFIX = "ovos-memory-plugin-"
# AgentContextManager (ovos-plugin-manager) defines this key, not this package.
INHERITED = {"system_prompt": ""}

errors: list = []
counts = {"key rows": 0, "set rows": 0, "json blocks": 0, "python blocks": 0, "constants": 0}


def parse(module):
    return ast.parse((PKG / f"{module}.py").read_text(encoding="utf-8"))


def constants(tree):
    out = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


def config_keys(module):
    """{key: default} for each `.get()` on the config in one module."""
    tree = parse(module)
    consts = constants(tree)
    local = {n.targets[0].id: n.value for n in ast.walk(tree)
             if isinstance(n, ast.Assign) and isinstance(n.targets[0], ast.Name)}
    prefixes = {"self.config": "", "retrieval": "retrieval.", "ctx": "context."}
    keys = {}
    for node in ast.walk(tree):
        if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute)
                and node.func.attr == "get" and node.args):
            continue
        owner = ast.unparse(node.func.value)
        if owner not in prefixes or not isinstance(node.args[0], ast.Constant):
            continue
        key = node.args[0].value
        if key.startswith("_") or (owner == "self.config" and key in ("retrieval", "context")):
            continue
        default = node.args[1] if len(node.args) > 1 else ast.Constant(None)
        if isinstance(default, ast.Name):
            default = (ast.Constant(consts[default.id]) if default.id in consts
                       else local.get(default.id, default))
        keys[prefixes[owner] + key] = default
    return keys


def cells(line):
    return [c.strip() for c in line.strip().strip("|").split("|")]


def tables(text):
    block = []
    for line in text.splitlines() + [""]:
        if line.startswith("|"):
            block.append(cells(line))
        elif block:
            yield block[0], block[2:]
            block = []


def shown(value):
    if isinstance(value, bool) or value is None:
        return json.dumps(value)
    if value == "":
        return '""'
    if isinstance(value, str):
        return value.replace("\n", "\\n")
    return str(value)


def check_default(page, text, key, default, cell, base):
    where = f"{page}: `{key}`"
    code = re.findall(r"`([^`]*)`", cell)
    try:
        value = ast.literal_eval(default)
    except ValueError:
        value = default
    if isinstance(value, ast.AST):
        source = ast.unparse(value)
        if source.startswith("self.") and source[5:] in ("max_num_results",):
            fallback = shown(ast.literal_eval(base[f"retrieval.{source[5:]}"]))
            if fallback not in code:
                errors.append(f"{where}: default cell {cell!r} lacks `{fallback}`")
            return
        parts = [str(n.value) for n in ast.walk(value) if isinstance(n, ast.Constant)]
        missing = [p for p in parts if p.strip("._") and p not in cell and p != ".json"]
        if missing:
            errors.append(f"{where}: default cell {cell!r} lacks {missing} of {source}")
        return
    if cell == "see below":
        counts["constants"] += 1
        if shown(value) not in text:
            errors.append(f"{where}: the page does not hold the default text of the source")
        return
    expected = shown(value)
    if expected not in code:
        errors.append(f"{where}: default is `{expected}`, the cell says {cell!r}")


def check_keys(page, module, extra, base):
    text = (ROOT / page).read_text(encoding="utf-8")
    keys = config_keys(module)
    for key in extra:
        keys.setdefault(key, ast.Constant(INHERITED[key]))
    seen = set()
    for header, rows in tables(text):
        if header[:2] != ["Key", "Default"]:
            continue
        for row in rows:
            key = row[0].strip("`")
            counts["key rows"] += 1
            seen.add(key)
            if key not in keys:
                errors.append(f"{page}: `{key}` is not a key of {module}.py")
                continue
            check_default(page, text, key, keys[key], row[1], base)
    return keys, seen


def check_set(page, column, expected):
    text = (ROOT / page).read_text(encoding="utf-8")
    for header, rows in tables(text):
        if header[0] == column:
            found = {re.findall(r"`([^`]*)`", r[0])[0] for r in rows}
            counts["set rows"] += len(rows)
            if found != set(expected):
                errors.append(f"{page}: `{column}` table has {sorted(found)}, "
                              f"the source has {sorted(expected)}")
            return
    errors.append(f"{page}: no table with the first column {column}")


def source_set(module, name):
    return constants(parse(module))[name]


def blocks(language):
    for path in [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]:
        text = path.read_text(encoding="utf-8")
        for match in re.finditer(rf"^( *)```{language}\n(.*?)^ *```", text, re.S | re.M):
            indent = len(match.group(1))
            body = "".join(line[indent:] for line in match.group(2).splitlines(True))
            yield path.relative_to(ROOT), body


def check_block(page, name, block, allowed):
    for key, value in block.items():
        if key in ("retrieval", "context"):
            bad = [f"{key}.{k}" for k in value if f"{key}.{k}" not in allowed["base"]]
        else:
            bad = [] if key in allowed[name] else [key]
        errors.extend(f"{page}: `{k}` is not a key of {name}" for k in bad)
    for member in block.get("members", []):
        if member["module"] in allowed:
            check_block(page, member["module"], member.get("config", {}), allowed)


def main():
    with open(ROOT / "pyproject.toml", "rb") as f:
        entry_points = tomllib.load(f)["project"]["entry-points"]["opm.agents.memory"]

    base = config_keys("base")
    base["system_prompt"] = ast.Constant("")
    keyed = {
        "docs/overview.md": ("base", ["system_prompt"]),
        "docs/recency.md": ("recency", ["system_prompt"]),
        "docs/lexical.md": ("lexical", []),
        "docs/local-rag.md": ("local_rag", []),
        "docs/longterm.md": ("longterm", ["system_prompt"]),
        "docs/entity.md": ("entity", ["system_prompt"]),
        "docs/composite.md": ("composite", []),
    }
    allowed = {"base": set(base)}
    for page, (module, extra) in keyed.items():
        keys, seen = check_keys(page, module, extra, base)
        # `module` and `config` belong to a member entry, not to the composite block
        own = set(keys) if module != "composite" else set(keys) - {"module", "config", "weight"}
        if own - seen:
            errors.append(f"{page}: keys without a row: {sorted(own - seen)}")
        if module == "base":
            continue
        name = PREFIX + module.replace("_", "-")
        shared = set(base) if module in ("lexical", "local_rag", "composite") else {"system_prompt"}
        allowed[name] = {k for k in set(keys) | shared if "." not in k}

    for column, module, const in (("`inject_mode`", "base", "_VALID_MODES"),
                                  ("`scope`", "base", "_VALID_SCOPES")):
        check_set("docs/overview.md", column, source_set(module, const))
    check_set("docs/composite.md", "Mode", source_set("common", "FUSION_MODES"))

    text = (ROOT / "README.md").read_text(encoding="utf-8")
    listed = set(re.findall(rf"^\| \[`({PREFIX}[a-z-]+)`\]", text, re.M))
    counts["set rows"] += len(listed)
    if listed != set(entry_points):
        errors.append(f"README.md: backend table {sorted(listed)}, pyproject {sorted(entry_points)}")

    for page, body in blocks("json"):
        counts["json blocks"] += 1
        data = json.loads(body)
        module = data.get("memory_module")
        if module in allowed:
            check_block(page, module, data.get(module, {}), allowed)

    for page, body in blocks("python"):
        counts["python blocks"] += 1
        if "->" in body and "def " not in body:
            continue  # a signature list, not code
        for node in ast.walk(ast.parse(body)):
            if isinstance(node, ast.ImportFrom) and node.module.startswith("ovos_memory_plugins."):
                tree = parse(node.module.split(".", 1)[1])
                defined = {getattr(n, "name", None) for n in tree.body}
                errors.extend(f"{page}: {node.module} has no {a.name}"
                              for a in node.names if a.name not in defined)

    print("compared: " + ", ".join(f"{v} {k}" for k, v in counts.items()))
    for error in errors:
        print(error)
    print(f"differences: {len(errors)}")
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
