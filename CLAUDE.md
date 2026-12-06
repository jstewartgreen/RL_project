# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

Deterministic world model for a PyTorch reproduction of SimPLe on Pong, for a reinforcement learning class final project. Legibility and informative comments matter as much as function, because the code is graded and read by teammates.

`SPEC.md` is authoritative and read-only. It changes as the project progresses, so re-read it at the start of each task rather than relying on anything here or remembered from earlier. Build only what it currently covers. Where the spec is silent, follow the paper. Where the paper and T2T differ, the paper wins for now.

## Where things live

- `SPEC.md`: what to build.
- `world_model.py`: the model. `test_world_model.py`: its unit tests.
- `teammates/`: teammates' env and data code, for reference. `RL_Final_Project.ipynb` is a local copy of that work and `rl_final_project.py` is its Colab `.py` export, with the same code. The `.py` is easier to read and grep.
- `docs/paper.md`: the paper. Appendix C is the architecture source. `docs/arXiv-1903.00374v5/` is the LaTeX source.
- `reference/tensor2tensor/`: the authors' TF1 code, for reference only. Start at `tensor2tensor/models/video/basic_deterministic.py`. The closest hyperparameters are `next_frame_basic_stochastic_discrete` in `basic_stochastic.py`, which match Appendix C (`hidden_size=96`, `filter_double_steps=3`, `dropout=0.15`). It is a bare gitlink with no `.gitmodules`, so a fresh clone will not contain it.
- `old/`: the superseded spec, plan, and rules from before the scope was pared back. Commands and files named there (`train_wm.py`, `configs/`, `tests/`, `DEVIATIONS.md`, phases P0-P4) do not exist. It is still useful for its paper section citations.

## Delivering code

The final destination is a shared Colab notebook that this repo cannot reach. New work goes in a Python file or notebook of its own outside `teammates/`, and the user pastes it into Colab by hand. To check that pasted cells work, run the files concatenated from a directory where `world_model` can't be imported. So:

- Keep the code self-contained and easy to paste, with the model class and its unit tests separable into different cells, as the spec requires.
- Write object-oriented code, per the spec.
- Assume teammates' names (`EnvConfig`, `make_env`, `ReplayBuffer`, `to_torch`) are already defined in the Colab, and don't copy them into new files.

## Commands

There is no build or lint tooling, and no requirements file. Local work uses `.venv`, which is gitignored and has `torch`, `numpy` and, since 2026-11-28, `matplotlib`. Only drawing the Procgen extension's figures needs `matplotlib`. Create the venv with `python3 -m venv .venv` and `.venv/bin/pip install torch numpy matplotlib` if it's missing.

```sh
.venv/bin/python test_world_model.py -v                                 # all tests, about 100s on CPU
.venv/bin/python -m unittest test_world_model.TestSmoke                 # one class
.venv/bin/python -m unittest test_world_model.TestSmoke.test_output_shapes  # one test
```

In Colab, the notebook's first code cell installs `gymnasium[atari]` and `opencv-python-headless`, and PyTorch comes from the runtime. Paste `world_model.py` into a cell and `test_world_model.py` into a cell below it, and running the test cell runs the tests.

## Testing

Every piece of model code gets basic, relevant unit tests, and they should be run before the work is called done. Say so plainly if they could not be run. At a minimum:

- **Smoke tests:** a forward and backward pass run, and output shapes are correct for the frame and reward heads.
- **Overfitting:** the model overfits a small synthetic batch, with loss falling close to zero, to show that it can learn.

Use synthetic tensors shaped like the buffer's output, so that the tests need only `torch` and not the Atari env or a collected dataset.

When judging an overfit, don't rely on overall pixel accuracy or loss. Frames are mostly black, so a model that draws nothing still scores about 0.988 pixel accuracy, and a model with its skips removed still got loss under 0.05. Measure accuracy on the moving object itself. New tests should be shown to fail on a deliberately broken model.

## Architecture

Teammates' code is a pipeline that feeds the world model:

`EnvConfig` -> `make_env` (`SimPLeEnv`, `FrameStack`) -> `collect(env, policy, n, buffer)` -> `ReplayBuffer` -> world model

Shapes flow from the env rather than from constants: `ReplayBuffer.from_env` reads them from `make_env(ENV_CFG, stack=True)`. Do the same in the model where practical, and don't change `EnvConfig` values, because saved buffers are rejected on a config mismatch.

### Buffer-to-model interface

`buffer.sample_batch(B, rng)` returns NumPy `(stack, action, next_frame, reward)`:

| Item | Shape | Note |
| --- | --- | --- |
| `stack` | `(B, 4, 3, 105, 80)` uint8 | Oldest frame first. Flatten to 12 channels for the model. |
| `action` | `(B,)` int64 | `Discrete(6)` |
| `next_frame` | `(B, 3, 105, 80)` uint8 | |
| `reward` | `(B,)` float32 | Values in {-1, 0, 1}. Add 1 to get a class index. |

`to_torch` scales `next_frame` to float [0, 1], but the 256-way per-pixel output needs integer targets in 0-255, so take frame targets before that scaling. Never train on `split="holdout"`.

### Model wiring

Appendix C gives layer sizes and Fig 2 (`docs/arXiv-1903.00374v5/figures/model_basic_disc.png`) gives the wiring. `world_model.py` implements these, and each choice is commented there:

- **Spatial sizes:** the encoder goes 105x80 -> 53x40 -> 27x20 -> 14x10 -> 7x5 -> 4x3 -> 2x2. `DownBlock` pads odd sizes first, because kernel 4, stride 2, padding 1 alone would give 52 from 105. Decoder outputs then overshoot, so `UpBlock` crops to the skip's shape before adding.
- **Residuals:** additive, followed by layer norm. Upscale `i` adds the output of downscale `6 - i`, where downscale 0 is the input dense layer. This is the pairing that makes the widths in the spec's table match (768, 768, 768, 384, 192, 96).
- **Action:** one 768-d embedding, projected to each decoder layer's width and multiplied into its output (Fig 2, §4).
- **Reward:** spatial means of the bottleneck (conv 6 output) and final decoder features are concatenated, then dense 128, then dense 3. Fig 2 shows both inputs. The pooling is our choice.
- **Output:** "Output frame dense 768" is 3 channels x 256 values per pixel. `forward` returns logits as `(B, 256, 3, 105, 80)`, the shape `F.cross_entropy` expects.
- **Unspecified by the paper:** input in [0, 1], matching `to_torch`, and layer norm over the channels of each pixel.

The default config has 82,130,723 parameters, against the paper's "around 74M" for the whole model including latent parts. The widths are as specified, so don't change them to close this gap.

T2T notes, not adopted for now but kept in case they're needed later. `NextFrameBasicDeterministic.next_frame` differs from the paper in these ways, so don't adopt one without asking:

- **Action injection:** T2T defaults to `multi_additive` (sigmoid multiply plus add) rather than a plain multiply, injects before each deconv rather than after, and also injects once at the bottleneck.
- **Reward head:** T2T takes its bottleneck mean after action injection, before the middle convs.
- **Input and extras:** T2T standardizes each image rather than scaling to [0, 1], and adds timing signals that the paper doesn't mention.
- **Middle convs:** T2T uses `residual_dropout` (0.5) here rather than 0.15, with a residual around the second conv.

## Procgen extension

`procgen_extension/` is outside `SPEC.md`: an extension the user asked for on 2026-11-28, which runs the v2 pipeline on OpenAI Procgen and compares SimPLe with PPO. The rules below still hold for it, with one exception the user agreed to: its notebook contains copies of the team's cells, so that it runs on Colab by itself.

- `cells.py`: every new notebook cell, in `# %%` format. Edit this, not the notebook.
- `build_notebook.py`: builds `SimPLe_Procgen.ipynb`. It copies team cells out of `teammates/RL_Final_Project_v2.ipynb` by cell id, so team code is never retyped, and adds the cells from `cells.py`.
- `testing_stubs.py`: a fake Procgen engine and stand-ins for `gymnasium` and `matplotlib`, so the tests need only `torch` and `numpy`. It also holds `layout_problems`, which checks a drawn figure for text that is cut off or overlapping.
- `test_procgen_extension.py`: unit tests. They execute the built notebook's own cells.
- `dry_run.py`: runs every notebook cell in smoke mode against the fake engine. With `--figures OUT` it draws the figures with the real `matplotlib`.
- `preview_figures.py`: draws the result figures from invented datasets the size of a full run, to check their layout without hours of training.

```sh
.venv/bin/python procgen_extension/build_notebook.py                         # after any edit to cells.py
.venv/bin/python procgen_extension/test_procgen_extension.py -v              # about 5 min on CPU
SLOW_TESTS=1 .venv/bin/python procgen_extension/test_procgen_extension.py    # adds two slow comparisons
.venv/bin/python procgen_extension/dry_run.py --fast                         # every cell, smoke mode, narrow model
.venv/bin/python procgen_extension/dry_run.py --fast --figures OUT           # the same, and the figures really drawn into OUT
.venv/bin/python procgen_extension/preview_figures.py OUT                    # full-size figures from invented numbers, a few seconds
```

Procgen has no build for this machine, so nothing here runs the real library. The user checks that on Colab, starting with the notebook's own check cells (1.5 and 4.12).

Figures can be drawn here, but only from the fake game or from invented numbers, never from Procgen. Both scripts add a strip under each image saying which, and write to the folder given. Keep those images out of the repo and never present them as results. After changing figure code, run `preview_figures.py`, then open the images and look at them: `layout_problems` only catches cut-off text, overlapping text and a legend on the data.

`SimPLeRun` must keep producing the same policy as v2's `run_simple` (`TestFidelityToV2`). The order in which it builds the world model and `PPO`, the 5,000-step model chunks and its seeds all feed torch's random stream, so don't reorder or tidy them.

## Rules

- Treat `SPEC.md`, `reference/`, `teammates/`, and `docs/` as read-only. Raise problems in teammates' code with the owning teammate instead of patching it.
- Don't depart from a value in `SPEC.md` without asking.
- If the spec is ambiguous, stop and ask rather than guess.
- Cite the paper section in a comment for every non-obvious design choice.
- Never edit tests to make them pass.
