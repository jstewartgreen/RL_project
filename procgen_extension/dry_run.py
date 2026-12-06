"""Runs every code cell of the notebook, in order, in smoke mode, against the fake Procgen.

This is the local stand-in for "Runtime > Run all" on Colab. It builds the notebook in memory
from cells.py and the team notebook (so it always tests the current sources), replaces
Procgen, gymnasium and matplotlib with the stand-ins in testing_stubs.py, and executes the
cells in a scratch folder. It prints which cells ran and where the first failure was.

What it cannot show: anything about the real Procgen library. By default matplotlib is a
stand-in too, so figure code runs but nothing is drawn. With --figures the installed
matplotlib draws them (off screen) and they are copied to the folder given, each with a strip
underneath saying that it shows the stand-in game. Their text is also checked for being cut
off or printed over other text (testing_stubs.layout_problems).

Usage (from the repo root):
    .venv/bin/python procgen_extension/dry_run.py                 # as on Colab, full-width model (a few minutes)
    .venv/bin/python procgen_extension/dry_run.py --fast          # narrow model, for a quick check
    .venv/bin/python procgen_extension/dry_run.py --keep          # keep the scratch folder and print its path
    .venv/bin/python procgen_extension/dry_run.py --figures OUT   # also draw the figures and copy them to OUT
"""

import os
import shutil
import sys
import tempfile
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import build_notebook                                             # noqa: E402
from testing_stubs import add_caption_strip, install_stubs, layout_problems, load_cells, run_cells    # noqa: E402

FAST_WIDTH_SCALE = 1 / 12        # 96 -> 8, 768 -> 64: the narrow widths the unit tests use
SMOKE_FIGURE_NOTE = ("Smoke run on the stand-in game of testing_stubs.py, whatever game the title names. "
                     "Not Procgen and not a result.")


def dry_run(fast=False, settings=None, workdir=None, verbose=True, draw_figures=False, on_show=None):
    """Executes the notebook. `settings` overrides names from the settings cell (0.1) right
    after it runs. `draw_figures` uses the installed matplotlib instead of the stand-in, and
    `on_show` is then called with every figure the notebook shows.
    Returns (rows, namespace); see testing_stubs.run_cells for the rows."""
    notebook = build_notebook.build(write=False, verbose=False)
    overrides = dict(settings or {})
    if fast:
        overrides.setdefault("WIDTH_SCALE", FAST_WIDTH_SCALE)
    start_dir = os.getcwd()
    os.chdir(workdir or tempfile.mkdtemp(prefix="procgen_dry_run_"))
    try:
        install_stubs(real_matplotlib=draw_figures, on_show=on_show)
        namespace = {"__name__": "__main__"}
        hooks = {"pg-settings": lambda ns: ns.update(overrides)}
        rows = run_cells(load_cells(notebook), namespace, hooks=hooks, verbose=verbose)
    finally:
        os.chdir(start_dir)
    return rows, namespace


def copy_figures(figures_dir, out_dir, note):
    """Copies the figures a run saved to `out_dir`, adding the caption strip to each image.
    Returns the paths written."""
    os.makedirs(out_dir, exist_ok=True)
    written = []
    for name in sorted(os.listdir(figures_dir)):
        written.append(shutil.copy(os.path.join(figures_dir, name), os.path.join(out_dir, name)))
        if name.endswith(".png"):
            add_caption_strip(written[-1], note)
    return written


def main():
    figures_to = None
    if "--figures" in sys.argv:
        position = sys.argv.index("--figures") + 1
        if position == len(sys.argv) or sys.argv[position].startswith("--"):
            sys.exit("--figures needs a folder to copy the figures to")
        figures_to = os.path.abspath(sys.argv[position])
    workdir = tempfile.mkdtemp(prefix="procgen_dry_run_")
    start = time.time()
    problems = []
    rows, namespace = dry_run(fast="--fast" in sys.argv, workdir=workdir, draw_figures=figures_to is not None,
                              on_show=lambda fig: problems.extend(layout_problems(fig)))
    print("\n" + "=" * 100 + "\nSUMMARY\n" + "=" * 100)
    for index, cell_id, tags, status, seconds, detail in rows:
        print(f"cell {index:3d}  {status:6s}  {seconds:7.1f}s  {cell_id:28s} {','.join(tags)}")
        if detail:
            print(f"      {detail}")
    n_code = len(load_cells(build_notebook.build(write=False, verbose=False)))
    failed = [row for row in rows if row[3] != "ran"]
    print(f"\n{len(rows) - len(failed)} of {n_code} code cells ran in {time.time() - start:.0f}s"
          + ("" if not failed else f"; stopped at cell {failed[0][0]} ({failed[0][1]})"))
    if figures_to and "STORE" in namespace:       # the store's paths are relative to the scratch folder
        for path in copy_figures(os.path.join(workdir, namespace["STORE"].figures_dir), figures_to, SMOKE_FIGURE_NOTE):
            print("figure:", path)
        print("\n".join(f"layout problem: {p}" for p in problems) or "no cut-off or overlapping text found in the figures")
    if "--keep" in sys.argv:
        print("scratch folder:", workdir)
    else:
        shutil.rmtree(workdir, ignore_errors=True)
    sys.exit(1 if failed or problems else 0)


if __name__ == "__main__":
    main()
