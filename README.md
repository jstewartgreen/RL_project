# SimPLe on Pong, with a Procgen extension

A class project for a reinforcement learning course: a PyTorch reproduction of SimPLe (Kaiser et al., 2019, "Model-Based Reinforcement Learning for Atari") on Pong, and an extension that runs the same pipeline on OpenAI's Procgen games.

This page is for someone who wants to run the Procgen extension. There are three ways to do that:

| Where | What you can do | Instructions |
|---|---|---|
| Google Colab | Everything | [procgen_extension/COLAB.md](procgen_extension/COLAB.md) |
| A Linux machine with an NVIDIA GPU | Everything | [Running on a Linux GPU machine](#running-on-a-linux-gpu-machine) |
| Any machine with Python | The unit tests and a dry run on a fake game | [Without a GPU or Procgen](#without-a-gpu-or-procgen) |

Procgen itself only runs on Linux x86-64, so a Mac or a Windows machine can run the tests but not the experiments.

## What the extension does

The extension is one notebook, [procgen_extension/SimPLe_Procgen.ipynb](procgen_extension/SimPLe_Procgen.ipynb). For each game it is given, it:

1. trains a model-free PPO baseline on the real game,
2. trains SimPLe (a world model, and PPO inside that world model) with the same budget of 96,000 real steps,
3. scores both by raw game score on levels neither has trained on, and
4. draws figures and a table comparing the two.

The data, PPO and world-model code is the team's, copied unchanged from the Pong notebook ([teammates/RL_Final_Project_v2.ipynb](teammates/RL_Final_Project_v2.ipynb), "v2"). The notebook's header lists everything that is new, and its Section 8 lists our own choices and the limitations.

## The three stages of a run

Every run goes through the same three stages. All the switches are in the notebook's first code cell (0.1, "What to run"), and nothing else needs editing.

| Stage | Settings | What it does |
|---|---|---|
| 1. Smoke test | `SMOKE_TEST = True` (the default) | Runs a tiny version of every cell, in minutes. It only shows that nothing crashes: its scores and checks mean nothing. |
| 2. Pilot | `SMOKE_TEST = False`, `STOP_AFTER_ITERATION = 1` | Runs the PPO baselines in full. Each SimPLe run stops after the first of its 15 iterations and prints a report, which includes an estimate of the time a full run will take. |
| 3. Full run | `SMOKE_TEST = False`, `STOP_AFTER_ITERATION = None` | Runs everything. It continues from where the pilot stopped. |

A run can be interrupted at any point. Run the notebook again with the same settings and it skips what is finished and continues the rest.

`SMOKE_TEST` has to be `False` for a real run. Any other value that Python counts as true, such as `1`, gives a smoke test.

### The main settings

| Setting | Default | Meaning |
|---|---|---|
| `GAMES` | `["bigfish"]` | The Procgen games to run. See [Choosing a game](#choosing-a-game). |
| `SIMPLE_SEEDS` | `[0]` | One SimPLe run per game and seed. Each takes hours. |
| `PPO_SEEDS` | `[0, 1, 2]` | One PPO baseline per game and seed. |
| `WIDTH_SCALE` | `1.0` | `1.0` is the world model of the paper's Appendix C. `0.5` is a half-width model, to save time. |
| `ROLLOUT_LEN` | `25` | The length of the imagined rollouts, as in our final Pong runs. |
| `EVAL_EPISODES`, `FINAL_EVAL_EPISODES` | `64`, `200` | Episodes behind each point of a learning curve, and behind each final score. |

## Running on a Linux GPU machine

This was checked in December 2026 on Ubuntu (x86-64) with Python 3.14 and an NVIDIA RTX A2000 with 6 GB of memory. The machine needs internet access the first time, because the notebook downloads Procgen.

**1. Get the code and make a working folder.** Git ignores the folder `simple_procgen`, so nothing in it is committed by accident.

```sh
git clone <this repository's URL>
cd RL_project
mkdir -p simple_procgen
cd simple_procgen
cp ../procgen_extension/SimPLe_Procgen.ipynb .
```

**2. Make a Python environment.** It is large, because PyTorch comes with its GPU libraries, so check your disk quota first if you have one.

```sh
python3 -m venv env
env/bin/pip install torch numpy gymnasium matplotlib jupyter
```

Procgen is not in that list on purpose. `pip install procgen` fails on any Python newer than 3.10, and the notebook's cell 1.1 fetches and unpacks it in a way that works.

**3. Turn the notebook into a script.** No cell needs Jupyter, and a script can be left running.

```sh
env/bin/jupyter nbconvert --to python SimPLe_Procgen.ipynb
```

Use `--to python`. With `--to script` the output is a `.txt` file.

**4. Run the smoke test.**

```sh
MPLBACKEND=Agg env/bin/python -u SimPLe_Procgen.py 2>&1 | tee smoke.log
```

It took a few minutes on the A2000. It has passed if the log ends with a results table and contains no Python error. These lines in the log are expected and harmless:

- `the old gym package does not import here ...; using a stand-in for its registry`
- `UserWarning: FigureCanvasAgg is non-interactive, and thus cannot be shown`
- the `TRITON_DEFAULT_FP_FUSION` warning

**5. Run the pilot.** Open `SimPLe_Procgen.py`, find the settings near the top, and set `SMOKE_TEST = False`, `STOP_AFTER_ITERATION = 1` and the game you want in `GAMES`. Converting the notebook again resets these. Then start the run inside `tmux`, so that it survives logging out:

```sh
tmux new -s simple
MPLBACKEND=Agg env/bin/python -u SimPLe_Procgen.py 2>&1 | tee pilot.log
```

Detach with Ctrl-b then d, and come back with `tmux attach -t simple` on the same machine. A real run is under way if the log says `world model steps 1-5,000 of 45,000` and its paths have no `smoke/` in them.

**6. Run the rest.** Set `STOP_AFTER_ITERATION = None` and run the same command again.

Runs are saved in `simple_runs_procgen_local`, in the folder the script is run from. Each smoke test leaves about 0.5 GB under `simple_runs_procgen_local/smoke`, which can be deleted.

## What a run saves

On Colab the root folder is `MyDrive/simple_runs_procgen`. Elsewhere it is `simple_runs_procgen_local`. A smoke test uses the same layout under `smoke/<time it started>/`.

```
<root>/
  manifest.json                    the settings of the last run
  <game>/
    random_policy.eval.json        the random policy, for reference
    ppo_baseline/seed<k>/          one PPO baseline
    simple_<settings>_seed<k>/     one SimPLe run: its state, log and a policy per iteration
  dataset/
    episodes.csv                   one row per evaluation episode
    model_quality.csv              one row per SimPLe iteration
    runs.json                      one record per run
  figures/
    learning_curves.png            score against real steps, both methods
    final_scores.png               final scores, and the difference SimPLe - PPO
    model_quality.png              the world-model checks per iteration
    rollout_frames_<game>.png      real frames above imagined ones
    results_table.md
```

The figures and the table are drawn from `dataset/` only, so they can be redrawn without rerunning anything.

## Reading the report after each iteration

After every SimPLe iteration the log has a block that starts `===== <game>, iteration <n>: promising? =====`. It marks five checks as passed (`[ok]`) or not (`[--]`):

| Check | What it asks |
|---|---|
| World model moves the objects one step ahead | Does the predicted next frame put objects where they really go? A model that draws nothing, or repeats the last frame, scores 0. |
| Imagined frames beat a frozen frame at step 10 | Along an imagined rollout, is the model closer to the real future than simply showing the start frame? |
| Reward head sees rewards and deaths coming | On steps the model did not train on, what probability does it give to a real reward or death? |
| PPO's imagined reward went up | Did the policy improve inside the world model? |
| Real play beats the random policy | Is the policy's real score at least two standard errors above random play? |

The lines below the checks give the numbers behind them, and the last line gives the time each phase took and the estimate for the whole run.

## Time and disk

A full SimPLe run trains the world model for 255,000 steps and PPO inside it for 19,000 updates. What we have measured, at full width:

| GPU | Per world-model step | Per PPO update | Full run |
|---|---|---|---|
| Colab L4 | 0.100 s | 0.58 s | about 10 hours (the notebook's estimate after one iteration; bigfish) |
| RTX A2000 | 0.13 s (first 1,000 steps; starpilot) | not yet measured | not yet measured |

A PPO baseline takes minutes per seed.

A SimPLe run takes about 0.5 GB of disk at full width, nearly all of it one state file. The file is saved through a temporary copy, so allow twice that while it saves.

## Choosing a game

The notebook's cell 6.2 surveys four games with a fixed camera and per-event rewards: bigfish, starpilot, bossfight and plunder. `GAMES` defaults to bigfish, which we chose before the results below. We would now start with starpilot.

What we know as of 6 December 2026:

- **The policy network matters more than we expected.** The team's policy network is the small "Nature-CNN" from Atari work. The Procgen paper (Cobbe et al., 2020, Section 4) reports that this network "almost completely fails to train" on Procgen. Its per-game curves show it flat on bigfish, fruitbot and bossfight, and learning on starpilot and plunder.
- **Our PPO baselines agree.** After 95,232 real steps, three seeds each, mean score with its standard error:

  | Game | Random play | PPO |
  |---|---|---|
  | bigfish | about 1.1 | no better than random play |
  | fruitbot | -2.51 ± 0.27 | -2.27 ± 0.21 |
  | starpilot | 1.60 ± 0.14 | 3.04 ± 0.14 |

- **No SimPLe run has finished yet.** One bigfish run was stopped after 3 of its 15 iterations. Its world model learned to move the objects, but its reward head predicted none of the rewards or deaths on steps it had not trained on, and the policy's score stayed at the level of random play. This is one seed of one game.

## Without a GPU or Procgen

The tests and the dry run use a small fake game in place of Procgen, so they need only `torch`, `numpy` and, for drawing figures, `matplotlib`. They show that the code runs. They say nothing about Procgen results.

```sh
python3 -m venv .venv
.venv/bin/pip install torch numpy matplotlib

.venv/bin/python procgen_extension/test_procgen_extension.py -v    # unit tests, about 5 minutes on a CPU
.venv/bin/python procgen_extension/dry_run.py --fast               # every notebook cell in smoke mode, on the fake game
.venv/bin/python procgen_extension/dry_run.py --fast --figures OUT # the same, with its figures drawn into the folder OUT
.venv/bin/python procgen_extension/preview_figures.py OUT          # full-size figures, drawn from invented numbers into OUT
```

Every figure these commands draw carries a strip saying that it comes from the fake game or from invented numbers. They are for checking the layout and are not results.

## Changing the notebook

The notebook is generated, so edit its source and rebuild:

1. Edit [procgen_extension/cells.py](procgen_extension/cells.py), which holds every new cell. The team's cells are copied from v2 by `build_notebook.py` and are not edited here.
2. Run `.venv/bin/python procgen_extension/build_notebook.py`.
3. Run the unit tests.

A change made directly in Colab is lost at the next rebuild unless it is carried back into `cells.py`.

## What else is in this repository

| Path | What it is |
|---|---|
| `world_model.py`, `test_world_model.py` | The deterministic world model for Pong and its unit tests |
| `SPEC.md` | The specification of that world model |
| `teammates/` | The team's Pong notebooks; `RL_Final_Project_v2.ipynb` is the one the extension builds on |
| `procgen_extension/` | The Procgen extension: the notebook, its source, its tests |
| `docs/` | The SimPLe paper and the Procgen paper |
| `old/` | A superseded specification and plan |
| `CLAUDE.md` | Instructions for the AI coding assistant used on this project |
