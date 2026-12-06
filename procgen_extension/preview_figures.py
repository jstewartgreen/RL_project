"""Draws the notebook's result figures (7.2) from invented numbers, to check how they look.

The figures of a real run can only be seen after hours of training on Colab, and the smoke
run has two points per curve. This script makes up run datasets of the real size (the same
files, columns, step counts and episode counts as a full run) and draws them with the
notebook's own plotting functions, so spacing, labels and colours can be checked in seconds.

The numbers are invented and say nothing about SimPLe or PPO. Every image gets a strip
underneath that says so. Each figure's text is also checked for being cut off or printed
over other text (testing_stubs.layout_problems); the script exits with 1 if anything is
found. One folder is written per case:

    default       the notebook's default: 1 game, 3 PPO seeds, 1 SimPLe seed, 15 iterations
    four_games    4 games with different score ranges, 2 SimPLe seeds; SimPLe ends above PPO,
                  close to it, and below it
    level_finish  both methods end on the same score, where names at the line ends would collide
    pilot         STOP_AFTER_ITERATION = 1: PPO finished, SimPLe has one point and no final score
    ppo_only      the baselines are done and no SimPLe run has started

The rollout-frames figure needs a trained world model, so it is not drawn here; the smoke run
of dry_run.py --figures draws it.

Usage (from the repo root, needs matplotlib in the venv):
    .venv/bin/python procgen_extension/preview_figures.py OUT_FOLDER
"""

import contextlib
import io
import os
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import build_notebook                                                               # noqa: E402
from testing_stubs import add_caption_strip, install_stubs, layout_problems, load_cells, run_cells    # noqa: E402

INVENTED_NOTE = "Layout preview drawn from invented numbers. Not a result."

N_ITERATIONS, STEPS_PER_ITERATION = 15, 6_400          # the full run of the notebook (5.3)
PPO_STEPS_PER_UPDATE = 1_024                           # 8 envs x 128 steps (v2's PPO_CFG)
CURVE_EPISODES, FINAL_EPISODES = 64, 200               # EVAL_EPISODES, FINAL_EVAL_EPISODES
ROLLOUT_LEN = 25

# Per game: (random policy's mean score, PPO's final mean, SimPLe's final mean). The sizes
# follow the score ranges of the Procgen paper (App C); the outcomes are made up so that the
# cases cover SimPLe ahead, level with PPO, and behind.
GAME_SCORES = {"bigfish": (1.0, 2.2, 5.5), "starpilot": (2.5, 9.0, 8.8), "bossfight": (0.5, 1.6, 0.7),
               "plunder": (4.5, 5.5, 9.0)}
RUN_SPREAD = 0.2                 # a run's final score is its game's figure above, give or take this share


def ppo_save_points() -> list:
    """The real-step counts at which BaselineRun saves a policy: the first update at or past
    each multiple of 6,400, and the last update."""
    budget = N_ITERATIONS * STEPS_PER_ITERATION
    last = budget // PPO_STEPS_PER_UPDATE * PPO_STEPS_PER_UPDATE
    points = [-(-k * STEPS_PER_ITERATION // PPO_STEPS_PER_UPDATE) * PPO_STEPS_PER_UPDATE for k in range(1, N_ITERATIONS)]
    return sorted({p for p in points if p < last} | {last})


def invented_episodes(rng, game, method, run, run_seed, real_steps, kind, temperature, mean, n) -> list:
    """`n` evaluation episodes with scores drawn around `mean`. Level seeds depend only on the
    kind of evaluation, as in the notebook (4.9), so every policy plays the same levels."""
    first_level = 1_000_000 if kind == "curve" else 2_000_000
    return [{"game": game, "method": method, "run": run, "model_type": "deterministic" if method == "simple" else "",
             "width_scale": 1.0 if method == "simple" else "", "run_seed": run_seed, "real_steps": real_steps,
             "iteration": real_steps // STEPS_PER_ITERATION if method == "simple" else "", "kind": kind,
             "temperature": temperature, "episode": episode, "level_seed": first_level + episode,
             "raw_return": float(rng.poisson(max(mean, 0.05))), "training_return": 0.0, "length": 100, "solved": False}
            for episode in range(n)]


def invented_dataset(games, ppo_seeds, simple_seeds, simple_iterations=N_ITERATIONS, level_finish=False, seed=0) -> tuple:
    """Returns (episode rows, model-quality rows, run records) shaped like RunDataset.build()'s.
    With `level_finish` every run of both methods ends on PPO's score for the game."""
    rng = np.random.default_rng(seed)
    episodes, quality, runs = [], [], []
    spread = 0.0 if level_finish else RUN_SPREAD
    for game in games:
        random_mean, ppo_end, simple_end = GAME_SCORES[game]
        simple_end = ppo_end if level_finish else simple_end
        episodes += invented_episodes(rng, game, "random", "random_policy", "", 0, "curve", 1.0, random_mean, CURVE_EPISODES)
        episodes += invented_episodes(rng, game, "random", "random_policy", "", 0, "final", 1.0, random_mean, FINAL_EPISODES)

        for run_seed in ppo_seeds:
            run, points = f"ppo_baseline_seed{run_seed}", ppo_save_points()
            end = ppo_end * rng.uniform(1 - spread, 1 + spread)
            for steps in points:
                mean = random_mean + (end - random_mean) * (steps / points[-1]) ** 0.7 + rng.normal(0, 0.15)
                episodes += invented_episodes(rng, game, "ppo", run, run_seed, steps, "curve", 1.0, mean, CURVE_EPISODES)
            for temperature in (1.0, 0.5):
                episodes += invented_episodes(rng, game, "ppo", run, run_seed, points[-1], "final", temperature, end, FINAL_EPISODES)
            runs.append({"game": game, "method": "ppo", "run": run, "seed": run_seed, "finished": True,
                         "real_steps": points[-1], "seconds": 300.0, "settings": {}, "folder": ""})

        for run_seed in simple_seeds:
            run = f"simple_deterministic_w1.0_N{ROLLOUT_LEN}_seed{run_seed}"
            end = simple_end * rng.uniform(1 - spread, 1 + spread)
            for iteration in range(1, simple_iterations + 1):
                steps, progress = iteration * STEPS_PER_ITERATION, iteration / N_ITERATIONS
                mean = random_mean + (end - random_mean) * (1 - np.exp(-3 * progress)) / (1 - np.exp(-3)) + rng.normal(0, 0.2)
                episodes += invented_episodes(rng, game, "simple", run, run_seed, steps, "curve", 1.0, mean, CURVE_EPISODES)
                learned = 1 - np.exp(-4 * progress)                    # the world model improves quickly, then levels off
                wobble = [float(w) for w in rng.normal(0, 0.02, size=5)]        # so that the lines are not perfectly smooth
                quality.append({"game": game, "run": run, "run_seed": run_seed, "iteration": iteration, "real_steps": steps,
                                "rollout_len": ROLLOUT_LEN, "edge_score": 0.15 + 0.7 * learned + wobble[0],
                                "overlap_step10": 0.3 + 0.5 * learned + wobble[1], "overlap_frozen_step10": 0.45 + wobble[2],
                                "overlap_stepN": 0.2 + 0.4 * learned + wobble[3], "overlap_frozen_stepN": 0.3 + wobble[4]})
            finished = simple_iterations >= N_ITERATIONS
            if finished:
                for temperature in (1.0, 0.5):
                    episodes += invented_episodes(rng, game, "simple", run, run_seed, N_ITERATIONS * STEPS_PER_ITERATION,
                                                  "final", temperature, end, FINAL_EPISODES)
            runs.append({"game": game, "method": "simple", "run": run, "seed": run_seed, "finished": finished,
                         "iterations_done": simple_iterations, "real_steps": simple_iterations * STEPS_PER_ITERATION,
                         "seconds": 3_600.0 * simple_iterations, "settings": {}, "folder": ""})
    return episodes, quality, runs


CASES = {
    "default": dict(games=["bigfish"], ppo_seeds=[0, 1, 2], simple_seeds=[0]),
    "four_games": dict(games=["bigfish", "starpilot", "bossfight", "plunder"], ppo_seeds=[0, 1, 2], simple_seeds=[0, 1]),
    "level_finish": dict(games=["bigfish", "starpilot"], ppo_seeds=[0], simple_seeds=[0], level_finish=True),
    "pilot": dict(games=["bigfish"], ppo_seeds=[0, 1, 2], simple_seeds=[0], simple_iterations=1),
    "ppo_only": dict(games=["bigfish"], ppo_seeds=[0, 1, 2], simple_seeds=[]),
}


def notebook_namespace(problems: list, change: tuple = None) -> dict:
    """Runs the notebook's definitions (no checks, no runs) with the real matplotlib. Every
    figure drawn from then on has its text layout checked, and what is found is added to
    `problems`.

    `change`, a pair (old, new), replaces one piece of the figure code (cell 7.2) before it
    runs. The unit tests use it to draw a deliberately broken figure."""
    install_stubs(real_matplotlib=True, on_show=lambda fig: problems.extend(layout_problems(fig)))
    cells = load_cells(build_notebook.build(write=False, verbose=False))
    if change is not None:
        figures_cell = next(cell for cell in cells if cell["id"] == "pg-figures")
        assert figures_cell["source"].count(change[0]) == 1, f"{change[0]!r} should appear exactly once in the figure code"
        figures_cell["source"] = figures_cell["source"].replace(*change)
    namespace = {"__name__": "__main__"}
    start_dir = os.getcwd()
    with tempfile.TemporaryDirectory(prefix="procgen_preview_") as scratch:
        os.chdir(scratch)           # cell 0.2 creates the notebook's save folder in the working directory
        try:
            with contextlib.redirect_stdout(io.StringIO()):         # ... and prints where it is
                rows = run_cells(cells, namespace, tags=("define", "install"), verbose=False)
        finally:
            os.chdir(start_dir)
    assert all(row[3] == "ran" for row in rows), rows[-1]
    return namespace


def draw_case(namespace: dict, name: str, case: dict, out_folder: str, problems: list) -> list:
    """Writes one case's dataset files, reads them back as the notebook does, and draws from
    them. `problems` is the list given to notebook_namespace. Returns one pair per figure:
    (path of the image, the layout problems found in it)."""
    folder = os.path.join(out_folder, name)
    os.makedirs(folder, exist_ok=True)
    games = case["games"]
    episodes, quality, runs = invented_dataset(**case)
    # Through the notebook's own CSV writer and reader, so the plotting functions get exactly
    # the value types they get on Colab.
    namespace["write_csv"](f"{folder}/episodes.csv", namespace["EPISODE_COLUMNS"], episodes)
    namespace["write_csv"](f"{folder}/model_quality.csv", list(quality[0]) if quality else ["game"], quality)
    episodes, quality = namespace["read_csv"](f"{folder}/episodes.csv"), namespace["read_csv"](f"{folder}/model_quality.csv")

    figures = [("learning_curves", "plot_learning_curves", episodes), ("final_scores", "plot_final_scores", episodes)]
    if quality:                                         # as in the notebook's drawing cell (7.2)
        figures.append(("model_quality", "plot_model_quality", quality))
    drawn = []
    for file_name, function, rows in figures:
        image, already_found = f"{folder}/{file_name}.png", len(problems)
        namespace[function](rows, games, image)
        add_caption_strip(image, INVENTED_NOTE)
        drawn.append((image, problems[already_found:]))
    with open(f"{folder}/results_table.md", "w") as f:
        f.write(INVENTED_NOTE + "\n\n" + namespace["results_table"](episodes, runs, games) + "\n")
    return drawn


def draw_all(out_folder: str, change: tuple = None) -> list:
    """Draws every case into `out_folder`. Returns (image, layout problems) pairs; for `change`
    see notebook_namespace."""
    problems = []
    namespace = notebook_namespace(problems, change)
    return [pair for name, case in CASES.items() for pair in draw_case(namespace, name, case, out_folder, problems)]


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    drawn = draw_all(os.path.abspath(sys.argv[1]))
    for image, problems in drawn:
        print(image)
        for problem in problems:
            print(f"    {problem}")
    n_problems = sum(len(problems) for _, problems in drawn)
    print(f"{n_problems} layout problem(s) found" if n_problems else "no cut-off or overlapping text found")
    sys.exit(1 if n_problems else 0)


if __name__ == "__main__":
    main()
