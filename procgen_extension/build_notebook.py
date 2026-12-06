"""Builds SimPLe_Procgen.ipynb, the notebook to upload to Colab.

The notebook is the team's Pong notebook (teammates/RL_Final_Project_v2.ipynb, "v2") with
Procgen in place of Pong. To keep the team's code exactly as they wrote it, nobody retypes
it: this script copies their cells out of v2 by cell id, and takes every new cell from
cells.py. The team notebook is only read, never changed.

cells.py is plain Python split into cells by "# %%" lines (the format VS Code and jupytext
use), so it can be read, diffed and linted like any other file:

    # %% markdown
    # ## A heading                 markdown text, each line behind "# "

    # %% code name=<name> tags=<tag>[,<tag>]
    <python>                       a new code cell. Tags: define (classes, functions and
                                   settings), check (tests that run inside the notebook),
                                   run (experiments and results), install

    # %% team <cell id>            a v2 code cell, copied byte for byte

    # %% team <cell id> patched    the same, after the replacements listed below it
    # replace: <old text> => <new text>

Usage (from the repo root):
    .venv/bin/python procgen_extension/build_notebook.py

It needs only the standard library. It stops with an error if a team cell id is missing
from v2, if a replacement does not apply exactly once, if a new cell does not compile, or
if the result is not a well-formed notebook.
"""

import hashlib
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
TEAM_NOTEBOOK = os.path.join(HERE, "..", "teammates", "RL_Final_Project_v2.ipynb")
CELLS_FILE = os.path.join(HERE, "cells.py")
OUTPUT = os.path.join(HERE, "SimPLe_Procgen.ipynb")

CELL_MARKER = "# %% "
REPLACE_MARKER = "# replace: "
KNOWN_TAGS = {"define", "check", "run", "install"}
# Filled in by the build, so a run can record exactly which notebook produced it.
BUILD_HASH_PLACEHOLDER = "@NOTEBOOK_BUILD_HASH@"
TEAM_HASH_PLACEHOLDER = "@TEAM_NOTEBOOK_SHA256@"


def parse_cells_file(path):
    """Splits cells.py into a list of cell descriptions, in file order."""
    with open(path) as f:
        lines = f.read().split("\n")
    cells, current = [], None
    for number, line in enumerate(lines, start=1):
        if line.startswith(CELL_MARKER):
            words = line[len(CELL_MARKER):].split()
            assert words and words[0] in ("markdown", "code", "team"), f"cells.py line {number}: bad cell header {line!r}"
            current = {"kind": words[0], "header": words[1:], "lines": [], "line": number}
            cells.append(current)
        elif current is not None:                                # lines before the first cell are the file's own docstring
            current["lines"].append(line)
    for cell in cells:
        while cell["lines"] and not cell["lines"][-1].strip():
            cell["lines"].pop()                                  # blank lines between cells
    return cells


def markdown_source(cell):
    """Markdown cells are written as comments; this takes the "# " back off."""
    text = []
    for line in cell["lines"]:
        assert line.startswith("#"), f"cells.py line {cell['line']}: markdown lines must start with '#', got {line!r}"
        text.append(line[2:] if line.startswith("# ") else line[1:])
    return "\n".join(text)


def code_header(cell):
    """Reads `name=` and `tags=` from a code cell's header."""
    fields = dict(word.split("=", 1) for word in cell["header"])
    assert set(fields) == {"name", "tags"}, f"cells.py line {cell['line']}: a code cell needs name= and tags="
    tags = fields["tags"].split(",")
    assert set(tags) <= KNOWN_TAGS, f"cells.py line {cell['line']}: unknown tag in {tags}"
    assert re.fullmatch(r"[a-z0-9_]+", fields["name"]), f"cells.py line {cell['line']}: bad name {fields['name']!r}"
    return fields["name"], tags


def team_source(cell, team_cells):
    """Returns (cell id, source, patched) for a team cell, applying any declared replacements."""
    cell_id = cell["header"][0]
    patched = cell["header"][1:] == ["patched"]
    assert cell_id in team_cells, f"cells.py line {cell['line']}: v2 has no cell with id {cell_id}"
    team_cell = team_cells[cell_id]
    assert team_cell["cell_type"] == "code", f"v2 cell {cell_id} is not a code cell"
    original = "".join(team_cell["source"])
    source = original
    replacements = [line[len(REPLACE_MARKER):] for line in cell["lines"] if line.startswith(REPLACE_MARKER)]
    assert bool(replacements) == patched, \
        f"cells.py line {cell['line']}: a team cell has replacements if and only if it is marked 'patched'"
    for replacement in replacements:
        old, new = replacement.split(" => ")
        assert source.count(old) == 1, \
            f"v2 cell {cell_id}: {old!r} should appear exactly once, found {source.count(old)} times"
        source = source.replace(old, new)
    if not patched:
        assert source == original                                # copied byte for byte
    return cell_id, source, patched


def notebook_cell(cell_type, cell_id, source, tags=None):
    """One cell in nbformat 4.5 layout."""
    lines = source.split("\n")
    cell = {"cell_type": cell_type, "id": cell_id, "metadata": {"tags": tags} if tags else {},
            "source": [line + "\n" for line in lines[:-1]] + [lines[-1]]}
    if cell_type == "code":
        cell["execution_count"] = None
        cell["outputs"] = []
    return cell


def check_notebook(notebook):
    """Structural checks, standing in for nbformat's validator (not installed locally)."""
    assert notebook["nbformat"] == 4 and notebook["nbformat_minor"] == 5
    ids = [cell["id"] for cell in notebook["cells"]]
    assert len(ids) == len(set(ids)), "cell ids must be unique"
    for cell in notebook["cells"]:
        assert re.fullmatch(r"[a-zA-Z0-9_-]{1,64}", cell["id"]), f"bad cell id {cell['id']!r}"
        assert cell["cell_type"] in ("code", "markdown")
        assert isinstance(cell["source"], list) and all(isinstance(line, str) for line in cell["source"])
        expected = {"cell_type", "id", "metadata", "source"} | ({"execution_count", "outputs"} if cell["cell_type"] == "code" else set())
        assert set(cell) == expected, f"cell {cell['id']} has keys {sorted(cell)}"
        if cell["cell_type"] == "code":
            compile("".join(cell["source"]), f"<cell {cell['id']}>", "exec")     # a syntax error stops the build
    assert json.loads(json.dumps(notebook)) == notebook


def build(write=True, verbose=True):
    """Assembles the notebook and returns it as a dict. Writes it to OUTPUT unless write=False."""
    with open(TEAM_NOTEBOOK, "rb") as f:
        team_bytes = f.read()
    team = json.loads(team_bytes)
    team_cells = {cell["id"]: cell for cell in team["cells"]}

    cells, names, used_team, markdown_count = [], set(), [], 0
    for cell in parse_cells_file(CELLS_FILE):
        if cell["kind"] == "markdown":
            markdown_count += 1
            cells.append(notebook_cell("markdown", f"pg-text-{markdown_count:02d}", markdown_source(cell)))
        elif cell["kind"] == "code":
            name, tags = code_header(cell)
            assert name not in names, f"cells.py line {cell['line']}: two cells are named {name!r}"
            names.add(name)
            cells.append(notebook_cell("code", f"pg-{name.replace('_', '-')}", "\n".join(cell["lines"]), tags))
        else:
            cell_id, source, patched = team_source(cell, team_cells)
            assert cell_id not in used_team, f"team cell {cell_id} is used twice"
            used_team.append(cell_id)
            cells.append(notebook_cell("code", cell_id, source, ["define", "team-patched" if patched else "team"]))

    # Stamp the notebook with a hash of its own code and of the team notebook it was built from.
    code = "\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    stamps = {BUILD_HASH_PLACEHOLDER: hashlib.sha256(code.encode()).hexdigest()[:16],
              TEAM_HASH_PLACEHOLDER: hashlib.sha256(team_bytes).hexdigest()[:16]}
    for cell in cells:
        cell["source"] = [line.replace(BUILD_HASH_PLACEHOLDER, stamps[BUILD_HASH_PLACEHOLDER])
                              .replace(TEAM_HASH_PLACEHOLDER, stamps[TEAM_HASH_PLACEHOLDER]) for line in cell["source"]]

    notebook = {"cells": cells, "metadata": team["metadata"], "nbformat": 4, "nbformat_minor": 5}
    check_notebook(notebook)
    if write:
        with open(OUTPUT, "w") as f:
            json.dump(notebook, f, indent=1, ensure_ascii=False)
            f.write("\n")
    if verbose:
        n_code = sum(cell["cell_type"] == "code" for cell in cells)
        patched = [c["id"] for c in cells if "team-patched" in c["metadata"].get("tags", [])]
        print(f"{len(cells)} cells: {n_code} code ({len(used_team)} copied from the team notebook, "
              f"{len(patched)} of them patched: {patched}; {n_code - len(used_team)} new), {len(cells) - n_code} markdown")
        print(f"build {stamps[BUILD_HASH_PLACEHOLDER]}, team notebook {stamps[TEAM_HASH_PLACEHOLDER]}")
        if write:
            print("wrote", os.path.relpath(OUTPUT))
    return notebook


if __name__ == "__main__":
    build(write="--check" not in sys.argv)
